// Copyright 2026 bong-water-water-bong
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

// gpt-oss MoE router for one decode token, one workgroup of 1024 threads:
//
//   s       = a + b                               (flags bit 0; the residual ADD, written to sum)
//   xn      = (s * (1 / sqrt(mean(s^2) + eps))) * norm_w     (RMS_NORM + MUL, written to xn)
//   logit_e = (W_router[e] . xn) + b_router[e]    (MUL_MAT f32 + ADD)
//   order   = argsort(logit, descending)          (ARGSORT, all experts; ties: lower index first)
//   weights = softmax(logit[order[0 .. used)])    (GET_ROWS + SOFT_MAX)
//
// Same operation order as ggml-cpu, with float sums (ggml-cpu accumulates the sum of squares and the
// softmax sum in double; double arithmetic cost about 3 us of this kernel's 12 on gfx1151).
// The kernel is latency-bound, so every global load that does not depend on the norm (the inputs,
// the norm weight, the bias, and each wave's first router row) is issued at the start.
// Limits (the matcher's): k <= kMaxK, k % 4 == 0, experts <= kMaxE, used <= kMaxUsed.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace gptoss_router {

constexpr uint32_t kThreads = 1024;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kMaxK    = 3072;
constexpr uint32_t kPerThr  = kMaxK / kThreads;    // input elements per thread
constexpr uint32_t kPre     = kMaxK / 4 / 32;      // float4 per lane of one router row
constexpr uint32_t kMaxE    = 1024;
constexpr uint32_t kMaxUsed = 32;

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, 32);
    }
    return v;
}

__device__ __forceinline__ float row_dot(const float4 (&w)[kPre], const float * s_x, uint32_t lane, uint32_t k4) {
    float acc = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kPre; ++i) {
        const uint32_t j = min(lane + 32 * i, k4 - 1);  // w is zero past k4
        acc += w[i].x * s_x[4 * j] + w[i].y * s_x[4 * j + 1] + w[i].z * s_x[4 * j + 2] + w[i].w * s_x[4 * j + 3];
    }
    return acc;
}

__device__ __forceinline__ void load_row(const float * __restrict__ router_w, uint32_t e, uint32_t k, uint32_t lane,
                                         float4 (&w)[kPre]) {
    const float4 * w4 = reinterpret_cast<const float4 *>(router_w + (size_t) e * k);
    const uint32_t k4 = k / 4;
#pragma unroll
    for (uint32_t i = 0; i < kPre; ++i) {
        const uint32_t j = lane + 32 * i;
        w[i]             = j < k4 ? w4[j] : float4{ 0.0f, 0.0f, 0.0f, 0.0f };
    }
}

}  // namespace gptoss_router

extern "C" __global__ void __launch_bounds__(gptoss_router::kThreads)
HRX_SYM(gptoss_router_f32)(const float * __restrict__ a, const float * __restrict__ b, const float * __restrict__ norm_w,
                  const float * __restrict__ router_w, const float * __restrict__ router_b, float * __restrict__ sum,
                  float * __restrict__ xn, int32_t * __restrict__ order, float * __restrict__ weights, uint32_t k,
                  uint32_t experts, uint32_t used, uint32_t flags, uint32_t eps_bits) {
    using namespace gptoss_router;
    __shared__ float  s_x[kMaxK];
    __shared__ float  s_logit[kMaxE];
    __shared__ float  s_part[kWaves];
    __shared__ int    s_sel[kMaxUsed];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t k4   = k / 4;

    // independent loads first
    float4 w[kPre];
    load_row(router_w, min(wave, experts - 1), k, lane, w);
    float av[kPerThr], bv[kPerThr], gv[kPerThr];
#pragma unroll
    for (uint32_t j = 0; j < kPerThr; ++j) {
        const uint32_t i = tid + kThreads * j;
        av[j]            = i < k ? a[i] : 0.0f;
        bv[j]            = (i < k && (flags & 1u)) ? b[i] : 0.0f;
        gv[j]            = i < k ? norm_w[i] : 0.0f;
    }
    const float rb = tid < experts ? router_b[tid] : 0.0f;

    // residual add + sum of squares
    float sq = 0.0f;
#pragma unroll
    for (uint32_t j = 0; j < kPerThr; ++j) {
        const uint32_t i = tid + kThreads * j;
        if (i < k) {
            float v = av[j];
            if (flags & 1u) {
                v      = v + bv[j];
                sum[i] = v;
            }
            av[j] = v;
            sq += v * v;
        }
    }
    sq = wave_sum(sq);
    if (lane == 0) {
        s_part[wave] = sq;
    }
    if (tid < experts) {
        s_logit[tid] = rb;  // bias, the dot is added below
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll 8
    for (uint32_t i = 0; i < kWaves; ++i) {
        total += s_part[i];
    }
    const float mean  = total / (float) k;
    const float scale = 1.0f / sqrtf(mean + __builtin_bit_cast(float, eps_bits));
#pragma unroll
    for (uint32_t j = 0; j < kPerThr; ++j) {
        const uint32_t i = tid + kThreads * j;
        if (i < k) {
            const float v = (av[j] * scale) * gv[j];
            s_x[i]        = v;
            xn[i]         = v;
        }
    }
    __syncthreads();

    // router logits: one wave per expert row (MUL_MAT, then + bias)
    for (uint32_t e = wave; e < experts; e += kWaves) {
        if (e != wave) {
            load_row(router_w, e, k, lane, w);
        }
        const float acc = wave_sum(row_dot(w, s_x, lane, k4));
        if (lane == 0) {
            s_logit[e] = acc + s_logit[e];
        }
    }
    __syncthreads();

    // full descending argsort by rank; ties keep the lower index first
    if (tid < experts) {
        const float v    = s_logit[tid];
        uint32_t    rank = 0;
        for (uint32_t j = 0; j < experts; ++j) {
            const float u = s_logit[j];
            rank += (u > v || (u == v && j < tid)) ? 1u : 0u;
        }
        order[rank] = (int32_t) tid;
        if (rank < used) {
            s_sel[rank] = (int) tid;
        }
    }
    __syncthreads();

    // softmax over the selected logits (ggml-cpu soft_max order)
    if (tid == 0) {
        float mx = -INFINITY;
        for (uint32_t r = 0; r < used; ++r) {
            mx = fmaxf(mx, s_logit[s_sel[r]]);
        }
        float  ex[kMaxUsed];
        float  s = 0.0f;
        for (uint32_t r = 0; r < used; ++r) {
            ex[r] = expf(s_logit[s_sel[r]] - mx);
            s += ex[r];
        }
        const float inv = 1.0f / s;
        for (uint32_t r = 0; r < used; ++r) {
            weights[r] = ex[r] * inv;
        }
    }
}
