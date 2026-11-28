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

// One-token (decode) GEMV and gate/up + SwiGLU on GGUF Q4_1 weights, for the HRX backend:
//
//   q41_gemv_*:    y[r]   = W[r] . x (+ addend[r])                       r in [0, N)
//   q41_swiglu_*:  out[r] = silu(G[r] . x) * (U[r] . x)                  r in [0, N)
//
// Weights: unmodified GGUF Q4_1 rows (20-byte blocks of 32 values: f16 d, f16 m, 16 bytes of nibbles), no
// repacking. Activation: block_q8_1_x4 (kq_dot.h), the copy ggml-hrx's rmsnorm_binary_q8_1_x4, the HIP
// gemv_add_norm kernels or a standalone quantize publish. Per 32-value block the dot is
// d_w d_a sum(q a) + m_w s_a, where s_a (the q8_1 s half) carries sum(x) of the block, computed once per input
// by whoever quantized it, so the zero point costs one multiply-add per block and row (the same algebra as
// ggml's CPU vec_dot_q4_1_q8_1). Lane mapping: kq_dot.h q41_step (eight lanes per 256 values, one Q4_1 block
// and one q8_1 group per lane; a wave covers four consecutive 256-value groups per step and U steps per loop).
//
// q41_swiglu also re-quantizes its 32 outputs per workgroup as one q8_1 block of a block_q8_1_x4 output when
// publish_q8 is set (the input of the down projection).

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

using namespace kqd;

// GEMV: WAVES waves of RPW rows each; rows past N are computed on row N - 1 and not stored.
template <int WAVES, int RPW, int U>
__device__ __forceinline__ void q41_gemv(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w,
                                         const float * addend, float * y, uint32_t K, uint32_t N, uint32_t flags) {
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t nb        = K >> 8;
    const size_t   row_bytes = (size_t) nb * 160u;
    const uint32_t row0      = (blockIdx.x * WAVES + wave) * RPW;
    if (row0 >= N) {
        return;
    }
    float acc[1][RPW];
    const uint8_t * rows[1];
    // a ragged last wave: its rows past N read row N - RPW.. (N >= RPW), results discarded
    const uint32_t first = row0 + RPW <= N ? row0 : N - RPW;
    rows[0]              = w + (size_t) first * row_bytes;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[0][r] = 0.0f;
    }
    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += 4u * U) {
        q41_step<1, RPW, U>(act, rows, row_bytes, nb, b0, lane & 7u, acc);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float s = wave_sum(acc[0][r]);
        const uint32_t row = first + r;
        if (lane == (uint32_t) r && row >= row0) {
            y[row] = (flags & 1u) ? s + addend[row] : s;
        }
    }
}

// SwiGLU: 32 output rows per workgroup (WAVES * RPW == 32, one q8_1 block of outputs).
template <int WAVES, int RPW, int U>
__device__ __forceinline__ void q41_swiglu(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                           const uint8_t * __restrict__ up, float * __restrict__ out,
                                           uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                           uint32_t publish_q8) {
    static_assert(WAVES * RPW == 32, "a workgroup owns one q8_1 block of outputs");
    __shared__ float result[32];
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t nb        = K >> 8;
    const size_t   row_bytes = (size_t) nb * 160u;
    const uint32_t row0      = blockIdx.x * 32u + wave * RPW;
    const uint8_t * rows[2]  = { gate + (size_t) row0 * row_bytes, up + (size_t) row0 * row_bytes };
    float           acc[2][RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[0][r] = 0.0f;
        acc[1][r] = 0.0f;
    }
    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += 4u * U) {
        q41_step<2, RPW, U>(act, rows, row_bytes, nb, b0, lane & 7u, acc);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float g = wave_sum(acc[0][r]);
        const float u = wave_sum(acc[1][r]);
        if (lane == (uint32_t) r) {
            result[wave * RPW + r] = g / (1.0f + __expf(-g)) * u;
        }
    }
    __syncthreads();
    if (wave != 0) {
        return;
    }
    const float y = result[lane];
    out[blockIdx.x * 32u + lane] = y;
    if (publish_q8 != 0u) {
        store_q8_1_group(out_q8, blockIdx.x, lane, y);
    }
}

}  // namespace

// Bindings: q8_1_x4 activation (K values), W (Q4_1 [N][K/32]), addend (f32 [N], read when flags bit 0), y (f32 [N]).
// Parameters: K (multiple of 256), N (>= RPW), flags. Grid: ceil(N / (WAVES RPW)) workgroups of 32 WAVES threads.
#define Q41_GEMV(NAME, WAVES, RPW, U)                                                                              \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                       \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w, const float * addend,            \
         float * y,                                                                                                   \
         uint32_t K, uint32_t N, uint32_t flags) {                                                                \
        q41_gemv<WAVES, RPW, U>(act, w, addend, y, K, N, flags);                                                  \
    }

// Bindings: q8_1_x4 activation, gate weight, up weight (Q4_1 [N][K/32]), f32 output, q8_1_x4 output (unused when
// publish_q8 == 0). Parameters: K (multiple of 256), N (multiple of 32; of 128 when publish_q8), publish_q8.
// Grid: N / 32 workgroups of 32 WAVES threads.
#define Q41_SWIGLU(NAME, WAVES, RPW, U)                                                                            \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                       \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,                            \
         const uint8_t * __restrict__ up,                                                                            \
         float * __restrict__ out, uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N, uint32_t publish_q8) {   \
        q41_swiglu<WAVES, RPW, U>(act, gate, up, out, out_q8, K, N, publish_q8);                                  \
    }

// q41_gemv_w<waves>r<rows per wave>u<groups per lane per loop>
Q41_GEMV(q41_gemv_w8r1u2, 8, 1, 2)
Q41_GEMV(q41_gemv_w8r2u1, 8, 2, 1)
Q41_GEMV(q41_gemv_w8r4u1, 8, 4, 1)
Q41_GEMV(q41_gemv_w4r4u1, 4, 4, 1)
Q41_GEMV(q41_gemv_w8r2u2, 8, 2, 2)

Q41_SWIGLU(q41_swiglu_w32r1u1, 32, 1, 1)
Q41_SWIGLU(q41_swiglu_w32r1u3, 32, 1, 3)
Q41_SWIGLU(q41_swiglu_w16r2u1, 16, 2, 1)
Q41_SWIGLU(q41_swiglu_w8r4u1, 8, 4, 1)
