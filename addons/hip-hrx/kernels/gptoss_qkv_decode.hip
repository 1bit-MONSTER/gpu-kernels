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

// Attention input projections of one decode token in one dispatch (gpt-oss: separate Q/K/V Q8_0
// weights with biases, after an RMS norm):
//
//   xn = (x * (1 / sqrt(mean(x^2) + eps))) * norm_w     (RMS_NORM + MUL; flags bit 0, else xn = x)
//   q  = Wq . xn + bq,  k = Wk . xn + bk,  v = Wv . xn + bv   (3 MUL_MAT + 3 ADD)
//
// Rows of the three matrices are one index space [0, nq + nk + nv) of 16-row tiles (nq, nk, nv
// multiples of 16). Every workgroup computes the RMS scale itself (ggml-cpu order, float sum of
// squares), keeps the normalized row in LDS, and loops over its tiles. The matrix-vector product follows q36_q8_0_gemv.hip: a row
// of K values is K/64 pairs of Q8_0 blocks (68 bytes = 17 dwords); a wave loads 32 pairs of each
// of its 2 rows with coalesced dword loads, stages them in LDS, and every lane dots its own pair
// with its 64 activations (f32).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace gptoss_qkv {

constexpr uint32_t kPairWords = 17;
constexpr uint32_t kWaves     = 8;
constexpr uint32_t kRows      = 2;
constexpr uint32_t kThreads   = kWaves * 32;
constexpr uint32_t kGroupRows = kWaves * kRows;
constexpr uint32_t kMaxK      = 4096;  // activation row staged in LDS

__device__ inline float wave_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ inline float half_lo(uint32_t w) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(w & 0xffffu)));
}

__device__ inline float half_hi(uint32_t w) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(w >> 16)));
}

__device__ inline float byte_f(uint32_t w, int i) {
    return static_cast<float>(static_cast<int8_t>((w >> (8 * i)) & 0xffu));
}

// dot of one 68-byte block pair with 64 activations
__device__ inline float pair_dot(const uint32_t (&w)[kPairWords], const float (&x)[64]) {
    float se = byte_f(w[0], 2) * x[0] + byte_f(w[0], 3) * x[1];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            se += byte_f(w[i], b) * x[4 * i - 2 + b];
        }
    }
    se += byte_f(w[8], 0) * x[30] + byte_f(w[8], 1) * x[31];
    float so = 0.0f;
#pragma unroll
    for (int i = 9; i < 17; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            so += byte_f(w[i], b) * x[32 + 4 * (i - 9) + b];
        }
    }
    return half_lo(w[0]) * se + half_hi(w[8]) * so;
}

}  // namespace gptoss_qkv

// flags bit 0: RMS-normalize x with norm_w. Grid: groups workgroups, each taking 16-row tiles
// blockIdx.x, blockIdx.x + groups, ... of the [0, nq + nk + nv) row space.
extern "C" __global__ void __launch_bounds__(gptoss_qkv::kThreads)
HRX_SYM(gptoss_qkv_q8_0_f32)(const uint32_t * __restrict__ wq, const uint32_t * __restrict__ wk,
                    const uint32_t * __restrict__ wv, const float * __restrict__ bq, const float * __restrict__ bk,
                    const float * __restrict__ bv, const float * __restrict__ x, const float * __restrict__ norm_w,
                    float * __restrict__ yq, float * __restrict__ yk, float * __restrict__ yv, uint32_t k, uint32_t nq,
                    uint32_t nk, uint32_t nv, uint32_t flags, uint32_t eps_bits) {
    using namespace gptoss_qkv;
    __shared__ uint32_t stage[kWaves][kRows][32 * kPairWords];
    __shared__ float    s_x[kMaxK];
    __shared__ float    s_part[kWaves];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;

    // normalized activation in LDS
    float sq = 0.0f;
    for (uint32_t i = threadIdx.x; i < k; i += kThreads) {
        const float v = x[i];
        s_x[i]        = v;
        sq += v * v;
    }
    if (flags & 1u) {
        sq = wave_sum(sq);
        if (lane == 0) {
            s_part[wave] = sq;
        }
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (uint32_t w = 0; w < kWaves; ++w) {
            total += s_part[w];
        }
        const float mean  = total / (float) k;
        const float scale = 1.0f / sqrtf(mean + __builtin_bit_cast(float, eps_bits));
        for (uint32_t i = threadIdx.x; i < k; i += kThreads) {
            s_x[i] = (s_x[i] * scale) * norm_w[i];
        }
    }
    __syncthreads();

    const uint32_t pairs     = k / 64u;
    const uint32_t row_words = pairs * kPairWords;
    const uint32_t tiles     = (nq + nk + nv) / kGroupRows;
    for (uint32_t tile = blockIdx.x; tile < tiles; tile += gridDim.x) {
        // which matrix this tile's rows belong to
        uint32_t         grow = tile * kGroupRows;
        const uint32_t * weight;
        const float *    bias;
        float *          y;
        if (grow < nq) {
            weight = wq; bias = bq; y = yq;
        } else if (grow < nq + nk) {
            weight = wk; bias = bk; y = yk; grow -= nq;
        } else {
            weight = wv; bias = bv; y = yv; grow -= nq + nk;
        }
        const uint32_t row0 = grow + wave * kRows;

        float acc[kRows];
#pragma unroll
        for (uint32_t i = 0; i < kRows; ++i) {
            acc[i] = 0.0f;
        }
        for (uint32_t chunk = 0; chunk < pairs; chunk += 32u) {
            const uint32_t chunk_words = min(32u, pairs - chunk) * kPairWords;
            uint32_t       raw[kRows][kPairWords];
#pragma unroll
            for (uint32_t i = 0; i < kRows; ++i) {
                const uint32_t * src = weight + static_cast<size_t>(row0 + i) * row_words + chunk * kPairWords;
#pragma unroll
                for (uint32_t j = 0; j < kPairWords; ++j) {
                    const uint32_t idx = j * 32u + lane;
                    raw[i][j]          = idx < chunk_words ? src[idx] : 0u;
                }
            }
            const uint32_t p = chunk + lane;
            float          xs[64];
            const float4 * x4 = reinterpret_cast<const float4 *>(s_x + min(p, pairs - 1u) * 64u);
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                const float4 v = p < pairs ? x4[i] : float4{ 0.0f, 0.0f, 0.0f, 0.0f };
                xs[4 * i]      = v.x;
                xs[4 * i + 1]  = v.y;
                xs[4 * i + 2]  = v.z;
                xs[4 * i + 3]  = v.w;
            }
#pragma unroll
            for (uint32_t i = 0; i < kRows; ++i) {
#pragma unroll
                for (uint32_t j = 0; j < kPairWords; ++j) {
                    stage[wave][i][j * 32u + lane] = raw[i][j];
                }
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
            for (uint32_t i = 0; i < kRows; ++i) {
                uint32_t w[kPairWords];
#pragma unroll
                for (uint32_t j = 0; j < kPairWords; ++j) {
                    w[j] = stage[wave][i][lane * kPairWords + j];
                }
                acc[i] += pair_dot(w, xs);
            }
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
            __builtin_amdgcn_wave_barrier();
            __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        }
#pragma unroll
        for (uint32_t i = 0; i < kRows; ++i) {
            const float    sum = wave_sum(acc[i]);
            const uint32_t row = row0 + i;
            if (lane == 0) {
                y[row] = sum + bias[row];
            }
        }
    }
}
