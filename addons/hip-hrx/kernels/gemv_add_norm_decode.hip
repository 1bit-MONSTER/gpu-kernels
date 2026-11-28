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

// One-token projection + residual + the next RMS norm, in one dispatch:
//
//   y      = W x + residual                        (f32 [N], the new residual stream)
//   normed = y / sqrt(mean(y^2) + eps) * norm_w     (f32 [N])
//   q8     = block_q8_1_x4(normed)                  (the activation the next projections read)
//
// W: unmodified GGUF Q4_K, Q6_K or Q4_1 rows [N][K/256 groups]; x: block_q8_1_x4 (kq_dot.h). Each workgroup
// computes ROWS rows of y; the last workgroup to finish (one completion counter, zeroed by the
// runtime before every program execution) normalizes the whole vector and quantizes it.
// A thread reads residual[r] before it writes y[r], so y may be the residual buffer itself.

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

using namespace kqd;

template <int WAVES, int RPW, int U, bool UA = true>
__device__ __forceinline__ void gemv_add_norm(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w,
                                              const float * residual, float * y, const float * __restrict__ norm_w,
                                              float * normed, uint8_t * __restrict__ q8, uint32_t * counter,
                                              uint32_t K, uint32_t N, uint32_t fmt, uint32_t eps_bits) {
    constexpr uint32_t ROWS = WAVES * RPW;
    __shared__ float    result[ROWS];
    __shared__ float    partial[WAVES];
    __shared__ float    total;
    __shared__ uint32_t last;

    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t row0      = blockIdx.x * ROWS;
    const uint32_t nb        = K >> 8;
    const uint32_t row_bytes = nb * group_bytes(fmt);
    const uint8_t * w_rows   = w + (size_t) (row0 + wave * RPW) * row_bytes;

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    if (fmt == kQ6K) {
        rows_dot<kQ6K, RPW, U, UA>(act, w_rows, row_bytes, nb, lane, acc);
    } else if (fmt == kQ41) {
        rows_dot<kQ41, RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    } else {
        rows_dot<kQ4K, RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float s = wave_sum(acc[r]);
        if (lane == (uint32_t) r) {
            result[wave * RPW + r] = s;
        }
    }
    __syncthreads();
    if (threadIdx.x < ROWS) {
        const uint32_t r = row0 + threadIdx.x;
        y[r]             = result[threadIdx.x] + residual[r];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        const uint32_t old = __hip_atomic_fetch_add(counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last               = old == gridDim.x - 1u ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < N; i += 32u * WAVES) {
        const float v = y[i];
        ss += v * v;
    }
    ss = wave_sum(ss);
    if (lane == 0) {
        partial[wave] = ss;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = 0.0f;
        for (int i = 0; i < WAVES; ++i) {
            t += partial[i];
        }
        total = t;
    }
    __syncthreads();
    const float eps   = __builtin_bit_cast(float, eps_bits);
    const float scale = 1.0f / sqrtf(total / (float) N + eps);
    for (uint32_t g = wave; g < N / 32u; g += WAVES) {
        const uint32_t i = g * 32u + lane;
        const float    v = (y[i] * scale) * norm_w[i];
        normed[i]        = v;
        store_q8_1_group(q8, g, lane, v);
    }
}

}  // namespace

// Bindings: q8_1_x4 activation (K values), W, residual (f32 [N]), y (f32 [N]), norm_w (f32 [N]),
// normed (f32 [N]), q8 output (block_q8_1_x4 of N values), counter (u32, zero at entry).
// Parameters: K (multiple of 256), N (multiple of ROWS and of 128), fmt (0 Q4_K, 1 Q6_K, 2 Q4_1), rms eps
// (f32 bit pattern). Grid: N / (WAVES RPW) workgroups of 32 WAVES threads.
#define GEMV_ADD_NORM(NAME, WAVES, RPW, U)                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * WAVES) HRX_SYM(NAME)(                                              \
        const uint8_t * __restrict__ act, const uint8_t * __restrict__ w, const float * residual, float * y,    \
        const float * __restrict__ norm_w, float * normed, uint8_t * __restrict__ q8, uint32_t * counter,       \
        uint32_t K, uint32_t N, uint32_t fmt, uint32_t eps_bits) {                                              \
        gemv_add_norm<WAVES, RPW, U>(act, w, residual, y, norm_w, normed, q8, counter, K, N, fmt, eps_bits);    \
    }

GEMV_ADD_NORM(gemv_add_norm_w32r1, 32, 1, 3)   // 32 rows per workgroup
GEMV_ADD_NORM(gemv_add_norm_w8r1, 8, 1, 3)     // 8 rows
GEMV_ADD_NORM(gemv_add_norm_w8r2, 8, 2, 2)     // 16 rows
GEMV_ADD_NORM(gemv_add_norm_w16r2, 16, 2, 2)   // 32 rows
GEMV_ADD_NORM(gemv_add_norm_w4r2, 4, 2, 3)     // 8 rows, 128 threads

