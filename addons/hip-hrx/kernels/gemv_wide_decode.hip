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

// One-token GEMV for wide or ragged outputs (HRX backend), e.g. ZAYA1's lm_head (Q6_K, 262147 rows):
//
//   out[r] = W[r] . x        W: unmodified GGUF Q4_K / Q6_K / Q8_0 rows [N][K/256 superblocks]
//                            x: the block_q8_1_x4 copy of the f32 input (kq_dot.h layout)
//
// N need not be a multiple of the rows per workgroup: a wave whose rows run past N computes the last RPW
// rows instead (weight reads stay inside the tensor) and stores only the rows it owns.
// 8 lanes share a 256-value block, a wave covers 4 blocks per step (kq_dot.h); RPW rows per wave.

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace gemv_wide {

using namespace kqd;

constexpr uint32_t kQ80 = 2;

// Q8_0 rows: lane j of a 256-value block takes Q8_0 block j (34 bytes: f16 d, 32 int8, 2-byte aligned)
// against q8_1 group j of the activation (groups of 32 values, 4 per 144-byte x4 record).
template <int RPW, int U>
__device__ __forceinline__ void rows_dot_q80(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w_rows,
                                             size_t row_bytes, uint32_t nb, uint32_t lane, float (&acc)[RPW]) {
    const uint32_t j = lane & 7u;
    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += 4u * U) {
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b = b0 + 4u * k;
            if (k > 0 && b >= nb) {
                break;
            }
            const uint8_t * ag  = act + (size_t) (2u * b + (j >> 2)) * 144u;
            const uint32_t  sub = j & 3u;
            const float     da  = half_lo(*(const uint32_t *) (ag + 4u * sub));
            const uint4     a0  = *(const uint4 *) (ag + 16u + 32u * sub);
            const uint4     a1  = *(const uint4 *) (ag + 16u + 32u * sub + 16u);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint8_t * blk = w_rows + r * row_bytes + (size_t) (8u * b + j) * 34u;
                const uint16_t  dw  = *(const uint16_t *) blk;
                const uint2     q0  = load_u64_a2(blk + 2);
                const uint2     q1  = load_u64_a2(blk + 10);
                const uint2     q2  = load_u64_a2(blk + 18);
                const uint2     q3  = load_u64_a2(blk + 26);
                int             d   = 0;
                d = __builtin_amdgcn_sudot4(true, (int) a0.x, true, (int) q0.x, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a0.y, true, (int) q0.y, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a0.z, true, (int) q1.x, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a0.w, true, (int) q1.y, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a1.x, true, (int) q2.x, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a1.y, true, (int) q2.y, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a1.z, true, (int) q3.x, d, false);
                d = __builtin_amdgcn_sudot4(true, (int) a1.w, true, (int) q3.y, d, false);
                acc[r] += (float) __builtin_bit_cast(_Float16, dw) * da * (float) d;
            }
        }
    }
}

template <uint32_t F, int RPW, int WAVES, int U>
__device__ __forceinline__ void gemv(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w,
                                     float * __restrict__ out, uint32_t K, uint32_t N) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t row0 = (blockIdx.x * WAVES + wave) * RPW;
    if (row0 >= N) {
        return;
    }
    // the last rows: compute rows [N - RPW, N) (N >= RPW, checked by the matcher), keep the ones >= row0
    const uint32_t base = row0 + RPW <= N ? row0 : N - RPW;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * (F == kQ6K ? 210u : F == kQ4K ? 144u : 272u);
    const uint8_t * w_rows   = w + (size_t) base * row_bytes;
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    if constexpr (F == kQ80) {
        rows_dot_q80<RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    } else {
        rows_dot<F, RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float s = wave_sum(acc[r]);
        if (lane == (uint32_t) r && base + r >= row0) {
            out[base + r] = s;
        }
    }
}

}  // namespace gemv_wide

// Bindings: q8_1_x4 activation (K values), W, f32 output [N]. Parameters: K (multiple of 256), N (>= RPW).
// Grid: ceil(N / (RPW * WAVES)) workgroups of 32 * WAVES threads.
#define GEMV_WIDE(NAME, F, RPW, WAVES, U)                                                                      \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                   \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w, float * __restrict__ out, uint32_t K, \
         uint32_t N) {                                                                                         \
        gemv_wide::gemv<F, RPW, WAVES, U>(act, w, out, K, N);                                                  \
    }

// variants: rows per wave, waves, blocks per lane per step (r<RPW>w<WAVES>u<U>)
GEMV_WIDE(gemv_wide_q6k_r2w8u2, kqd::kQ6K, 2, 8, 2)
GEMV_WIDE(gemv_wide_q6k_r1w8u2, kqd::kQ6K, 1, 8, 2)
GEMV_WIDE(gemv_wide_q6k_r4w4u2, kqd::kQ6K, 4, 4, 2)
GEMV_WIDE(gemv_wide_q6k_r2w4u1, kqd::kQ6K, 2, 4, 1)
GEMV_WIDE(gemv_wide_q4k_r2w8u2, kqd::kQ4K, 2, 8, 2)
GEMV_WIDE(gemv_wide_q4k_r1w8u2, kqd::kQ4K, 1, 8, 2)
GEMV_WIDE(gemv_wide_q4k_r4w4u2, kqd::kQ4K, 4, 4, 2)
GEMV_WIDE(gemv_wide_q4k_r2w4u1, kqd::kQ4K, 2, 4, 1)
GEMV_WIDE(gemv_wide_q80_r2w8u2, gemv_wide::kQ80, 2, 8, 2)
GEMV_WIDE(gemv_wide_q80_r1w8u2, gemv_wide::kQ80, 1, 8, 2)
GEMV_WIDE(gemv_wide_q80_r4w4u2, gemv_wide::kQ80, 4, 4, 2)
GEMV_WIDE(gemv_wide_q80_r2w4u1, gemv_wide::kQ80, 2, 4, 1)
