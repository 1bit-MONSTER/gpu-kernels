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
// Amortised ternary mul_mat for M<=8 prefill tiles, PTQ1_0 (ggml type 143). Same ABI as the kqt_* family in
// kernels/kquant_tokens_q8.hip -- act is T rows of block_q8_1_x4, one 144-byte group per 128 values, row t at
// t * (K/128) * 144 -- but ONE THREAD PER OUTPUT ROW: the row's 128 trits are decoded once into int8 code words and
// dotted with every token's activation, so the base-3 unpack happens once per weight instead of once per
// (weight, token).
//
// Why (measured on strixhalo 2026-11-01, ~/wt/hrx-probe/tq2_tile on HRX0, 2 warmup + 5 timed dispatches):
// the engine's Loom path (loom_libs:ggml_kquant_mul_mat_decode_tokens_f32) takes 466.76 us at K=5120 / M=17408 / n=8
// (191 G weights/s) and 180.02 us at n=1 for the same weights -- decode is reused across the tile, but only ~3x of
// the available 8x. The owner's Loom kernel that keeps one row per thread and 8 token accumulators: 273.5 us
// (326 G w/s). Baseline 466.76 us, bar 273.5 us.
//
// Block layout, ggml/src/ggml-prism.h (PrismML PTQ1_0, 28 B / 128 values, 1.75 bpw):
//   qs[24] (5 base-3 trits per byte -> values 0..119), qh[2] (4 trits per byte -> 120..127), d (fp16).
//   trit n of a byte: ((b * 3^n) * 3) >> 8, minus 1. Value order:
//     j <  80: byte qs[m],        trit n,  j = n*16 + m
//     j < 120: byte qs[16 + m],   trit n,  j = 80 + n*8 + m
//     j >=120: byte qh[h],        trit n,  j = 120 + n*2 + h
// Dot form, copied from the family's unsigned-code path (kQ2_0 / t2 / pq2 in kquant_tokens_q8.hip): gfx1151 has
// sudot4 (V_DOT4_I32_IU8) but not sdot4 (needs dot1-insts), so the trits are carried as the unsigned codes 0..2 and
// the "-1 per weight" is folded out with the activation's own s half: block_q8_1_x4 carries s = d * sum(q), so
//   sum_j (code_j - 1) * q_j * dw * da  =  dw * da * sum_j code_j q_j  -  dw * s.
// The trit arithmetic was proven against the fork's own reference (ggml_ptq1_0_trits + dequantize_row_ptq1_0) over
// 2000 random blocks, 0 mismatches (~/wt/hrx-probe/ptq1_decode.cpp), this kernel's decode+dot+scale loop against a
// float reference at tokens 1..8 (~/wt/attn-port/ptq1_kernel_check.cpp), and on the device against a double
// reference at three shapes: 0 mismatches over 3 interleaved rounds (2026-11-01, ~/wt/attn-port/ptq1_tile_bench,
// gpu-hold -l attn, 0 new gfxhub faults). Registered by dispatch-hip-ptq1.cpp.
//
// Geometry contract (kernels/kqt_geometry.h states it for the family): the grid a caller launches must match the
// geometry the kernel was compiled with, or rows outside the tensor are read/written. This kernel is 1 row per
// thread, so a caller must launch ceil(N / threads) workgroups of `threads` threads and no row stride other than
// `threads`.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr int kValuesPerBlock = 128;  // PTQ1_0 block
constexpr int kBytesPerBlock  = 28;   // qs[24] + qh[2] + d(2)
constexpr int kTokensMax      = 8;    // the M<=8 prefill tile this kernel claims
constexpr int kActGroupBytes  = 144;  // block_q8_1_x4: 8 halves (d0 s0 d1 s1 d2 s2 d3 s3) + 128 int8

// Base-3 trit n of one packed byte, as {-1, 0, +1}.
__device__ __forceinline__ int trit(uint32_t byte, int n) {
    const uint32_t p = (n == 0) ? 1u : (n == 1) ? 3u : (n == 2) ? 9u : (n == 3) ? 27u : 81u;
    return (int) ((((byte * p) & 0xffu) * 3u) >> 8) - 1;
}

__device__ __forceinline__ float half_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

// The block's 128 values as 32 words of four unsigned codes (0..2) each, in value order.
__device__ __forceinline__ void decode_codes(const uint8_t * __restrict__ blk, int32_t * __restrict__ code) {
    uint8_t trits[kValuesPerBlock];
#pragma unroll
    for (int m = 0; m < 16; ++m) {
        const uint32_t byte = blk[m];
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            trits[n * 16 + m] = (uint8_t) (trit(byte, n) + 1);
        }
    }
#pragma unroll
    for (int m = 0; m < 8; ++m) {
        const uint32_t byte = blk[16 + m];
#pragma unroll
        for (int n = 0; n < 5; ++n) {
            trits[80 + n * 8 + m] = (uint8_t) (trit(byte, n) + 1);
        }
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const uint32_t byte = blk[24 + h];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            trits[120 + n * 2 + h] = (uint8_t) (trit(byte, n) + 1);
        }
    }
#pragma unroll
    for (int w = 0; w < kValuesPerBlock / 4; ++w) {
        const uint8_t * t = trits + 4 * w;
        code[w] = (int32_t) ((uint32_t) t[0] | ((uint32_t) t[1] << 8) | ((uint32_t) t[2] << 16) |
                            ((uint32_t) t[3] << 24));
    }
}

} // namespace

// out[t][row] = sum_k w[row][k] * x[k][t] (+ addend[t][row] when has_add), t in [0, T).
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(kqt_mm_ptq1)(const uint8_t * __restrict__ act,
                                                              const uint8_t * __restrict__ w,
                                                              const float * __restrict__ addend,
                                                              float * __restrict__ out, uint32_t K, uint32_t N,
                                                              uint32_t T, uint32_t has_add) {
    const uint32_t row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= N || T < 1u || T > (uint32_t) kTokensMax || K % (uint32_t) kValuesPerBlock != 0u) {
        return;
    }

    const uint32_t nblk = K / (uint32_t) kValuesPerBlock;
    const uint8_t * wrow = w + (size_t) row * nblk * kBytesPerBlock;

    float acc[kTokensMax];
#pragma unroll
    for (int t = 0; t < kTokensMax; ++t) {
        acc[t] = 0.0f;
    }

    for (uint32_t b = 0; b < nblk; ++b) {
        const uint8_t * blk = wrow + (size_t) b * kBytesPerBlock;
        int32_t         code[kValuesPerBlock / 4];
        decode_codes(blk, code);
        const float dw = half_lo((uint32_t) blk[26] | ((uint32_t) blk[27] << 8));  // block_ptq1_0: qs[24], qh[2], d

#pragma unroll
        for (int ti = 0; ti < kTokensMax; ++ti) {
            if (ti >= (int) T) {
                break;
            }
            const uint32_t  t   = (uint32_t) ti;
            const uint8_t * grp = act + ((size_t) t * nblk + b) * kActGroupBytes;
            float           v   = acc[ti];
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const uint32_t ds = ((const uint32_t *) grp)[s];  // d = half_lo (scale), s = half_hi (d * sum q)
                const uint32_t * q = (const uint32_t *) (grp + 16 + 32 * s);
                int             i  = 0;
#pragma unroll
                for (int w = 0; w < 8; ++w) {
                    i = __builtin_amdgcn_sudot4(true, (int) q[w], false, code[8 * s + w], i, false);
                }
                v = __builtin_fmaf(dw * half_lo(ds), (float) i, v);
                v = __builtin_fmaf(-dw, half_hi(ds), v);  // the -1 per trit
            }
            acc[ti] = v;
        }
    }

#pragma unroll
    for (int ti = 0; ti < kTokensMax; ++ti) {
        if (ti >= (int) T) {
            break;
        }
        const size_t o = (size_t) ti * N + row;
        // has_add = 1: the matcher folded this projection's only consumer, a residual ADD, into the store.
        out[o] = has_add != 0u ? addend[o] + acc[ti] : acc[ti];
    }
}
