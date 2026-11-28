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

// Dense prompt-batch GEMMs on quantized GGUF weights for the HRX backend (gfx11 wave32 WMMA), for any
// token count (no 256-token tiling):
//
//   out[t][n] = sum_k W[n][k] * x[t][k]          (hrx_dp_mm_*:     + optional bias[n] and residual[t][n])
//   out[t][n] = silu(G x)[t][n] * (U x)[t][n]    (hrx_dp_swiglu_*: gate and up weights of one format; also
//                                                  writes an f16 copy of the result for the next matmul)
//
// x is f16 [T][K] (row stride in_nb_t elements), holding the activation * 2^-xs_log2: hrx_dp_f32_to_f16 and the
// swiglu f16 copy store it at 2^-6 (kXs), an F16 alternate another kernel published unscaled is read with
// xs_log2 = 0. The f32 sums are multiplied by 2^xs_log2 before the epilogue (bias, residual, SwiGLU), which is
// exact. Without the prescale an activation above 65504 became inf in the narrowing and the result NaN (engine
// #2293: test-backend-ops MUL_MAT magnitude=91000 on q8_0 / iq4_xs / q5_K / q6_K). Weights stay unscaled (below). Weights are unmodified GGUF rows (w_nb_n bytes per row),
// or for Q4_K optionally HRX's resident "q4k-packed-k256-row64" layout (16-byte fields of 64 rows
// (Q4_1: 20-byte blocks of 32, w = code * d + m, rows 4-byte aligned for K a multiple of 64), or for Q4_K optionally HRX's resident "q4k-packed-k256-row64" layout (16-byte fields of 64 rows
// interleaved: field f of block b of row n at ((((n / 64) * blocks + b) * 9 + f) * 64 + n % 64) * 16).
//
// Numerics: each lane dequantizes its weight row to f16, one rounding per weight: the code byte becomes
// the f16 1024 + code (v_perm), and (1024 + code) * scale + (min - (1024 + bias) * scale) is evaluated in
// f32 by v_fma_mix and rounded to f16 (no prescale: Qwen3-8B has weights with |w| > 255, so a 2^8
// prescale overflowed f16). The WMMA accumulates the f16 x f16 products in f32 over the full K.
//
// Tile: a workgroup of NW waves covers MT token rows x 16 * NF * NW weight rows (swiglu: 16 * NW output
// columns, each wave one gate and one up fragment). x is staged through LDS in K steps of 64 (double
// buffered, one barrier per step); weights go straight from global memory into registers, one K step
// ahead. Grid: x = row tiles (consecutive workgroups share weight columns), y = column tiles; group_m re-maps
// the order into groups of row tiles for large batches (see dense_gemm).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

#include "nvfp4_decode.h"

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef _Float16 half2v __attribute__((ext_vector_type(2)));
typedef float    float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define DP_Q4_K    0
#define DP_Q4_K_R64 1
#define DP_Q5_K    2
#define DP_Q6_K    3
#define DP_Q8_0    4
#define DP_IQ4_XS  5
#define DP_IQ4_NL  6
#define DP_Q3_K    7
#define DP_IQ3_S   8
#define DP_NVFP4   9   // 36-byte 64-value super blocks: d[4] UE4M3 (one per 16 values), qs[32] e2m1 nibbles
#define DP_Q2_0    10  // 18-byte 64-value blocks: f16 d, qs[16] 2-bit codes (value = code - 1)
#define DP_PQ2_0   11  // PrismML PQ2_0: 34-byte 128-value blocks, f16 d, qs[32], the Q2_0 code layout (value = code - 1)
#define DP_Q4_0    13  // 18-byte 32-value blocks, f16 d + 16 nibble codes, value = (code - 8) * d: IQ4_NL's layout with a
                        // linear code map (12 is Q4_1, gpu-kernels#76)
#define DP_Q4_1    12  // 40-byte step = two 20-byte blocks (d|m, 16 nibble codes each; w = code*d + m)

#define KS     64            // K per step
#define KS_PAD 8             // f16 padding per LDS row


struct DpParams {
    uint32_t K, N, T, in_nb_t, out_nb_t, w_nb_n;
    uint32_t group_m;  // row tiles per raster group (0: one group, the plain x = row tile order)
    float    xs;       // 2^xs_log2: the f32 sums times this are the products with the unscaled activation
};

// The f16 activation copies this file writes (hrx_dp_f32_to_f16, the swiglu f16 output) hold value * 2^-6: the
// window of a normal f16 moves from [6.1e-5, 6.55e4] to [3.9e-3, 4.19e6]. The same constant as the fork's
// kCommonF16ActivationScaleLog2 (engine #1962), so the dispatch publishes them with scale_log2 = 6.
static constexpr float kXs = 0.015625f;

// 2^e as an f32 (e in 0..127), exact.
static __device__ __forceinline__ float pow2f(uint32_t e) {
    return __builtin_bit_cast(float, (127u + e) << 23);
}

static __device__ __forceinline__ float f16_lo(uint32_t bits) {
    return (float) __builtin_bit_cast(half2v, bits)[0];
}

static __device__ __forceinline__ float f16_hi(uint32_t bits) {
    return (float) __builtin_bit_cast(half2v, bits)[1];
}

// IQ4 code nibbles (one per byte, 0..15) -> kvalues_iq4nl + 128 as unsigned bytes
static __device__ __forceinline__ uint32_t iq4_lut(uint32_t c) {
    // {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113} + 128
    constexpr uint32_t t0 = 0x3F2D1801u, t1 = 0x766A5D4Fu, t2 = 0xA6998D81u, t3 = 0xF1D9C5B5u;
    const uint32_t sel  = c & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(t1, t0, sel);
    const uint32_t hi   = __builtin_amdgcn_perm(t3, t2, sel);
    const uint32_t mask = ((c >> 3) & 0x01010101u) * 0xFFu;
    return (hi & mask) | (lo & ~mask);
}

// Raw bytes of one K step (64 values) of one weight row, fetched one step ahead.
template <int FMT> struct Raw;
template <> struct Raw<DP_Q4_K>     { uint4 hd, q0, q1; };
template <> struct Raw<DP_Q4_K_R64> { uint4 hd, q0, q1; };
template <> struct Raw<DP_Q5_K>     { uint4 hd, q0, q1, h0, h1; };
template <> struct Raw<DP_Q6_K>     { uint32_t l[16], h[8], sc, d; };  // 2-byte aligned fields re-aligned
template <> struct Raw<DP_Q8_0>     { uint32_t w[17]; };               // two blocks: a 4-aligned, b 2 mod 4
template <> struct Raw<DP_IQ4_XS>   { uint4 q0, q1; uint32_t d_sh, sl; };
template <> struct Raw<DP_IQ4_NL>   { uint32_t w[9]; };                // two blocks: a 4-aligned, b 2 mod 4
template <> struct Raw<DP_Q4_0>     { uint32_t w[9]; };                // as IQ4_NL: two 18-byte blocks per 64-value step
template <> struct Raw<DP_Q3_K>     { uint32_t hm[8], q[8], sc[3], d; };  // 2-byte aligned fields re-aligned
template <> struct Raw<DP_IQ3_S>    { uint32_t q[4], sg[2], qh, sc, d; };  // qs, signs re-aligned; qh u16, sc u8, d f16
template <> struct Raw<DP_NVFP4>    { uint32_t w[9]; };                // one super block (4-byte aligned)
template <> struct Raw<DP_Q2_0>     { uint32_t q[4], d; };             // qs re-aligned to dwords, d f16 in bits 0..15
template <> struct Raw<DP_PQ2_0>    { uint32_t q[4], d; };             // the half block of one step, as Q2_0
template <> struct Raw<DP_Q4_1>     { uint32_t w[10]; };               // two 20-byte blocks (4-aligned)

template <int ND>
static __device__ __forceinline__ void ld_dw_aligned(const uint8_t * p, uint32_t (&d)[ND]) {
    const uint32_t * w = reinterpret_cast<const uint32_t *>(p);
    #pragma unroll
    for (int i = 0; i < ND; ++i) {
        d[i] = w[i];
    }
}

// ND dwords starting 2 bytes past a 4-byte aligned address q (q + 2 is where the field starts).
template <int ND>
static __device__ __forceinline__ void ld_dw_off2(const uint8_t * q, uint32_t (&d)[ND]) {
    const uint32_t * w    = reinterpret_cast<const uint32_t *>(q);
    uint32_t         prev = w[0];
    #pragma unroll
    for (int i = 0; i < ND; ++i) {
        const uint32_t next = w[i + 1];
        d[i]                = __builtin_amdgcn_alignbit(next, prev, 16);
        prev                = next;
    }
}

// Q6_K step: superblock base sb (4-aligned when ODD is false, 2 mod 4 when true), step p in it.
template <bool ODD>
static __device__ __forceinline__ void fetch_q6(const uint8_t * sb, uint32_t p, Raw<DP_Q6_K> & r) {
    const uint32_t H = p >> 1;
    if constexpr (!ODD) {
        ld_dw_aligned(sb + 64 * H, r.l);
        ld_dw_aligned(sb + 128 + 32 * H, r.h);
        r.sc = *(const uint32_t *) (sb + 192 + 8 * H + 4 * (p & 1));
        r.d  = *(const uint32_t *) (sb + 208);
    } else {
        ld_dw_off2(sb + 64 * H - 2, r.l);
        ld_dw_off2(sb + 128 + 32 * H - 2, r.h);
        uint32_t t[1];
        ld_dw_off2(sb + 192 + 8 * H + 4 * (p & 1) - 2, t);
        r.sc = t[0];
        r.d  = *(const uint32_t *) (sb + 206) >> 16;
    }
}

// Q3_K step (110-byte superblock: hmask[32], qs[64], scales[12], d), base sb 4-aligned (ODD false) or
// 2 mod 4 (ODD true), step p.
template <bool ODD>
static __device__ __forceinline__ void fetch_q3(const uint8_t * sb, uint32_t p, Raw<DP_Q3_K> & r) {
    const uint32_t H = p >> 1;
    if constexpr (!ODD) {
        ld_dw_aligned(sb, r.hm);
        ld_dw_aligned(sb + 32 + 32 * H, r.q);
        ld_dw_aligned(sb + 96, r.sc);
        r.d = *(const uint32_t *) (sb + 108);
    } else {
        ld_dw_off2(sb - 2, r.hm);
        ld_dw_off2(sb + 32 + 32 * H - 2, r.q);
        ld_dw_off2(sb + 96 - 2, r.sc);
        r.d = *(const uint32_t *) (sb + 106) >> 16;
    }
}

// IQ3_S grid (512 entries of four odd magnitudes 1..15, one per byte). These values are part of the GGUF
// IQ3_S format definition and are taken from ggml's ggml-common.h (iq3s_grid).
// Copyright (c) 2023-2026 The ggml authors. MIT License (see ../NOTICE).
__constant__ uint32_t dp_iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

// IQ3_S step (110-byte superblock: d, qs[64], qh[8], signs[32], scales[4]); step p covers 32-value
// sub-blocks 2p, 2p+1: qs bytes 16p.., qh bytes 2p, 2p+1, signs bytes 8p.., scales byte p (low nibble
// sub-block 2p, high 2p+1). Superblocks alternate 4-aligned (ODD false) and 2 mod 4 (ODD true).
template <bool ODD>
static __device__ __forceinline__ void fetch_iq3s(const uint8_t * sb, uint32_t p, Raw<DP_IQ3_S> & r) {
    if constexpr (!ODD) {
        ld_dw_off2(sb + 16 * p, r.q);        // field at sb + 2 + 16p (2 mod 4)
        ld_dw_off2(sb + 72 + 8 * p, r.sg);   // field at sb + 74 + 8p (2 mod 4)
    } else {
        ld_dw_aligned(sb + 2 + 16 * p, r.q);
        ld_dw_aligned(sb + 74 + 8 * p, r.sg);
    }
    r.qh = *(const uint16_t *) (sb + 66 + 2 * p);
    r.sc = sb[106 + p];
    r.d  = *(const uint16_t *) sb;
}

// row: start of the lane's weight row (raw layouts; rows of Q6_K / Q8_0 / IQ4_NL 4-byte aligned) or its
// R64 lane slot; s: K step index.
template <int FMT>
static __device__ __forceinline__ Raw<FMT> fetch(const uint8_t * row, uint32_t s) {
    Raw<FMT> r;
    if constexpr (FMT == DP_Q4_K) {
        const uint8_t * sb = row + (size_t) (s >> 2) * 144;
        const uint32_t  p  = s & 3;
        r.hd               = *(const uint4 *) sb;
        r.q0               = *(const uint4 *) (sb + 16 + 32 * p);
        r.q1               = *(const uint4 *) (sb + 32 + 32 * p);
    } else if constexpr (FMT == DP_Q4_K_R64) {
        // one field = 64 rows * 16 bytes
        const uint8_t * sb = row + (size_t) (s >> 2) * (9 * 1024);
        const uint32_t  p  = s & 3;
        r.hd               = *(const uint4 *) sb;
        r.q0               = *(const uint4 *) (sb + (1 + 2 * p) * 1024);
        r.q1               = *(const uint4 *) (sb + (2 + 2 * p) * 1024);
    } else if constexpr (FMT == DP_Q5_K) {
        const uint8_t * sb = row + (size_t) (s >> 2) * 176;
        const uint32_t  p  = s & 3;
        r.hd               = *(const uint4 *) sb;
        r.h0               = *(const uint4 *) (sb + 16);
        r.h1               = *(const uint4 *) (sb + 32);
        r.q0               = *(const uint4 *) (sb + 48 + 32 * p);
        r.q1               = *(const uint4 *) (sb + 64 + 32 * p);
    } else if constexpr (FMT == DP_Q6_K) {
        // superblocks alternate between 4-aligned and 2 mod 4; s is uniform, so this is a scalar branch
        const uint8_t * sb = row + (size_t) (s >> 2) * 210;
        if ((s >> 2) & 1) {
            fetch_q6<true>(sb, s & 3, r);
        } else {
            fetch_q6<false>(sb, s & 3, r);
        }
    } else if constexpr (FMT == DP_Q3_K) {
        const uint8_t * sb = row + (size_t) (s >> 2) * 110;
        if ((s >> 2) & 1) {
            fetch_q3<true>(sb, s & 3, r);
        } else {
            fetch_q3<false>(sb, s & 3, r);
        }
    } else if constexpr (FMT == DP_IQ3_S) {
        const uint8_t * sb = row + (size_t) (s >> 2) * 110;
        if ((s >> 2) & 1) {
            fetch_iq3s<true>(sb, s & 3, r);
        } else {
            fetch_iq3s<false>(sb, s & 3, r);
        }
    } else if constexpr (FMT == DP_Q8_0) {
        ld_dw_aligned(row + (size_t) s * 68, r.w);
    } else if constexpr (FMT == DP_NVFP4) {
        ld_dw_aligned(row + (size_t) s * 36, r.w);
    } else if constexpr (FMT == DP_Q2_0) {
        // one 18-byte block per step; rows start 4-byte aligned (the matcher asks for K % 128 == 0, an even
        // block count per row), so even steps start 4-aligned and odd steps 2 mod 4 (s is uniform: a scalar
        // branch). Even: d is the low half of the first dword and qs starts 2 mod 4 (5 dwords, the last
        // half of the fifth belongs to the next block of the same row: an even block is never a row's last);
        // odd: d is the high half of the dword before the block and qs is 4-aligned.
        const uint8_t * b = row + (size_t) s * 18;
        if (s & 1) {
            r.d = *(const uint32_t *) (b - 2) >> 16;
            ld_dw_aligned(b + 2, r.q);
        } else {
            r.d = *(const uint32_t *) b & 0xFFFFu;
            ld_dw_off2(b, r.q);
        }
    } else if constexpr (FMT == DP_PQ2_0) {
        // step s is half s%2 of block s/2 (34 B). Rows start 4-byte aligned (the matcher asks for K % 256 == 0, an
        // even block count per row), so even blocks start 4-aligned and odd blocks 2 mod 4 (s is uniform: a scalar
        // branch). Even block: d is the low half of its first dword and the half's 16 code bytes start 2 mod 4
        // (5 dwords: the last half of the fifth is the next block's d, and an even block is never a row's last);
        // odd block: d is the high half of the dword before it and the code bytes are 4-aligned.
        const uint8_t * b = row + (size_t) (s >> 1) * 34;
        const uint32_t  h = 16u * (s & 1u);
        if ((s >> 1) & 1) {
            r.d = *(const uint32_t *) (b - 2) >> 16;
            ld_dw_aligned(b + 2 + h, r.q);
        } else {
            r.d = *(const uint32_t *) b & 0xFFFFu;
            ld_dw_off2(b + h, r.q);
        }
    } else if constexpr (FMT == DP_Q4_1) {
        ld_dw_aligned(row + (size_t) s * 40, r.w);
    } else if constexpr (FMT == DP_IQ4_XS) {
        const uint8_t * sb = row + (size_t) (s >> 2) * 136;
        const uint32_t  p  = s & 3;
        r.d_sh             = *(const uint32_t *) sb;        // d, scales_h
        r.sl               = *(const uint32_t *) (sb + 4);  // scales_l[4]
        const uint2 * q    = (const uint2 *) (sb + 8 + 32 * p);
        const uint2   a = q[0], b = q[1], c = q[2], d = q[3];
        r.q0               = make_uint4(a.x, a.y, b.x, b.y);
        r.q1               = make_uint4(c.x, c.y, d.x, d.y);
    } else {  // IQ4_NL, Q4_0 (same 18-byte block layout)
        ld_dw_aligned(row + (size_t) s * 36, r.w);
    }
    return r;
}

// Q4_K / Q5_K 6-bit scale and min of sub-blocks 2p and 2p+1 (scales bytes as dwords s0, s1, s2)
static __device__ __forceinline__ void kscales(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t p, uint32_t & sc_a,
                                               uint32_t & sc_b, uint32_t & m_a, uint32_t & m_b) {
    const uint32_t sh = 16u * (p & 1u);
    if (p < 2u) {
        sc_a = (s0 >> sh) & 63u;
        sc_b = (s0 >> (sh + 8u)) & 63u;
        m_a  = (s1 >> sh) & 63u;
        m_b  = (s1 >> (sh + 8u)) & 63u;
    } else {
        sc_a = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4);
        sc_b = ((s2 >> (sh + 8u)) & 15u) | (((s0 >> (sh + 14u)) & 3u) << 4);
        m_a  = ((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4);
        m_b  = ((s2 >> (sh + 12u)) & 15u) | (((s1 >> (sh + 14u)) & 3u) << 4);
    }
}

static __device__ __forceinline__ half2v h2(float v) {
    const _Float16 h = (_Float16) v;
    return half2v{ h, h };
}

// One step of one weight row, ready for the four 16-wide slices: codes plus per-slice scale (sc) and
// offset (mn), both f32.
struct Prep {
    uint32_t c[16];     // 4 dwords of byte codes per slice (unsigned, already biased)
    float    sc[4], mn[4];
    float    bias;      // value of a zero weight in code units (subtracted with the 1024 magic)
};

template <int FMT>
static __device__ __forceinline__ void prepare(const Raw<FMT> & r, uint32_t s, Prep & o) {
    const uint32_t M = 0x0F0F0F0Fu;
    if constexpr (FMT == DP_Q4_K || FMT == DP_Q4_K_R64 || FMT == DP_Q5_K) {
        // slices 0, 1: sub-block 2p (low nibbles of q0, q1); 2, 3: sub-block 2p+1 (high nibbles)
        const uint32_t p  = s & 3;
        const float    d  = f16_lo(r.hd.x);
        const float    dm = f16_hi(r.hd.x);
        uint32_t       sa, sb, ma, mb;
        kscales(r.hd.y, r.hd.z, r.hd.w, p, sa, sb, ma, mb);
        o.sc[0] = o.sc[1] = d * (float) sa;
        o.sc[2] = o.sc[3] = d * (float) sb;
        o.mn[0] = o.mn[1] = -dm * (float) ma;
        o.mn[2] = o.mn[3] = -dm * (float) mb;
        o.bias  = 0.0f;
        const uint32_t q[8] = { r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w };
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o.c[i]     = q[i] & M;
            o.c[8 + i] = (q[i] >> 4) & M;
        }
        if constexpr (FMT == DP_Q5_K) {
            const uint32_t B    = 0x01010101u;
            const uint32_t hq[8] = { r.h0.x, r.h0.y, r.h0.z, r.h0.w, r.h1.x, r.h1.y, r.h1.z, r.h1.w };
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                o.c[i] |= ((hq[i] >> (2 * p)) & B) << 4;
                o.c[8 + i] |= ((hq[i] >> (2 * p + 1)) & B) << 4;
            }
        }
    } else if constexpr (FMT == DP_Q6_K) {
        // slices 0, 1: block 2p (ql bytes 0..31, qh shift 2Q0); 2, 3: block 2p+1 (ql 32..63, qh shift 2Q1)
        const uint32_t p   = s & 3;
        const uint32_t lsh = (p & 1) * 4;
        const float    d   = f16_lo(r.d);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t q  = 2 * (p & 1) + (i >> 3);
            const uint32_t hb = r.h[i & 7] >> (2 * q);
            o.c[i] = ((r.l[i] >> lsh) & M) | ((hb << 4) & 0x30303030u);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o.sc[k] = d * (float) (int8_t) ((r.sc >> (8 * k)) & 0xFF);
            o.mn[k] = 0.0f;
        }
        o.bias = 32.0f;
    } else if constexpr (FMT == DP_Q3_K) {
        // step p covers sub-blocks 2p, 2p+1 = (H, j) with H = p / 2, j = 2 (p % 2) + {0, 1}; slice kk: j = 2 (p % 2)
        // + kk / 2, half h = kk % 2 (bytes 16h.. of qs[32H..] and hmask). Code = 2 bits of qs at 2j plus hmask
        // bit 4H + j as bit 2 (0..7, zero at 4); 6-bit scales 4p..4p+3 (minus 32).
        const uint32_t p   = s & 3;
        const uint32_t H   = p >> 1;
        const float    d   = f16_lo(r.d);
        const uint32_t lo4 = ((p & 1) ? r.sc[1] : r.sc[0]) >> (4 * H);
        const uint32_t aux = (lo4 & 0x0F0F0F0Fu) | (((r.sc[2] >> (2 * p)) & 0x03030303u) << 4);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t j = 2 * (p & 1) + (kk >> 1);
            const uint32_t h = kk & 1;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                o.c[4 * kk + i] = ((r.q[4 * h + i] >> (2 * j)) & 0x03030303u) |
                                  (((r.hm[4 * h + i] >> (4 * H + j)) & 0x01010101u) << 2);
            }
            o.sc[kk] = d * (float) ((int) ((aux >> (8 * kk)) & 0xFF) - 32);
            o.mn[kk] = 0.0f;
        }
        o.bias = 4.0f;
    } else if constexpr (FMT == DP_IQ3_S) {
        // slice kk: sub-block j = kk / 2 (scale nibble j of r.sc), half h = kk % 2 = qs bytes 8j + 4h.. (dword
        // 2j + h of r.q), qh bit (4h + i) of byte j, signs bytes 4j + 2h, 4j + 2h + 1 (dword j, half h). Each qs
        // byte with its qh bit indexes a grid entry of four magnitudes; code byte = 128 +- magnitude (no
        // carries: magnitudes <= 15), bias 128.
        const float d = f16_lo(r.d);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t j  = kk >> 1, h = kk & 1;
            const uint32_t qd = r.q[2 * j + h];
            const uint32_t hb = (r.qh >> (8 * j + 4 * h)) & 0xFu;
            const uint32_t sg = (r.sg[j] >> (16 * h)) & 0xFFFFu;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t idx  = ((qd >> (8 * i)) & 0xFFu) | (((hb >> i) & 1u) << 8);
                const uint32_t g    = dp_iq3s_grid[idx];
                const uint32_t bits = (sg >> (4 * i)) & 0xFu;
                const uint32_t m    = ((bits * 0x00204081u) & 0x01010101u) * 0xFFu;
                o.c[4 * kk + i]     = ((0x80808080u + g) & ~m) | ((0x80808080u - g) & m);
            }
            o.sc[kk] = d * (float) (1 + 2 * (int) ((r.sc >> (4 * j)) & 0xFu));
            o.mn[kk] = 0.0f;
        }
        o.bias = 128.0f;
    } else if constexpr (FMT == DP_Q8_0) {
        // block a at byte 0 (scale in w[0] low half, codes from byte 2), block b at byte 34 (scale in w[8]
        // high half, codes w[9..16])
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            o.c[i]     = __builtin_amdgcn_alignbit(r.w[i + 1], r.w[i], 16) ^ 0x80808080u;
            o.c[8 + i] = r.w[9 + i] ^ 0x80808080u;
        }
        o.sc[0] = o.sc[1] = f16_lo(r.w[0]);
        o.sc[2] = o.sc[3] = f16_hi(r.w[8]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o.mn[k] = 0.0f;
        }
        o.bias = 128.0f;
    } else if constexpr (FMT == DP_NVFP4) {
        // slice kk = 16-value group kk with its own UE4M3 scale (no min). Group kk's 8 code bytes are
        // w[1 + 2kk], w[2 + 2kk]: elements 0..7 the low nibbles in byte order, 8..15 the high nibbles.
        // Codes are the e2m1 table x2 (kvalues_fp4, -12..12) biased by 128; ue4m3_scale already halves.
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const uint32_t a = r.w[1 + 2 * kk], b = r.w[2 + 2 * kk];
            o.c[4 * kk + 0] = nvfp4_code_bytes(a & M) ^ 0x80808080u;
            o.c[4 * kk + 1] = nvfp4_code_bytes(b & M) ^ 0x80808080u;
            o.c[4 * kk + 2] = nvfp4_code_bytes((a >> 4) & M) ^ 0x80808080u;
            o.c[4 * kk + 3] = nvfp4_code_bytes((b >> 4) & M) ^ 0x80808080u;
            o.sc[kk]        = ue4m3_scale((r.w[0] >> (8 * kk)) & 0xFFu);
            o.mn[kk]        = 0.0f;
        }
        o.bias = 128.0f;
    } else if constexpr (FMT == DP_Q2_0 || FMT == DP_PQ2_0) {
        // element j of the block is bits 2(j % 4) of qs[j / 4]: slice kk = qs dword kk, byte i of it holds
        // elements 4i..4i+3 of the slice. Codes 0..3 (value code - 1: bias 1), one f16 scale for all four.
        const float d = f16_lo(r.d);
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t x = (r.q[kk] >> (8 * i)) & 0xFFu;
                o.c[4 * kk + i]  = (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
            }
            o.sc[kk] = d;
            o.mn[kk] = 0.0f;
        }
        o.bias = 1.0f;
    } else if constexpr (FMT == DP_Q4_1) {
        // block a: w[0] = d | m, codes w[1..4] (slice 0 low nibbles, 1 high); block b: w[5], w[6..9] (slices 2, 3);
        // weight = code * d + m
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o.c[i]      = r.w[1 + i] & M;
            o.c[4 + i]  = (r.w[1 + i] >> 4) & M;
            o.c[8 + i]  = r.w[6 + i] & M;
            o.c[12 + i] = (r.w[6 + i] >> 4) & M;
        }
        o.sc[0] = o.sc[1] = f16_lo(r.w[0]);
        o.mn[0] = o.mn[1] = f16_hi(r.w[0]);
        o.sc[2] = o.sc[3] = f16_lo(r.w[5]);
        o.mn[2] = o.mn[3] = f16_hi(r.w[5]);
        o.bias  = 0.0f;
    } else if constexpr (FMT == DP_IQ4_XS) {
        // block 2p: q0 (slice 0 low nibbles, 1 high); block 2p+1: q1 (slices 2, 3)
        const uint32_t p   = s & 3;
        const float    d   = f16_lo(r.d_sh);
        const uint32_t shh = r.d_sh >> 16;
        const uint32_t sl  = (r.sl >> (8 * p)) & 0xFF;
        const int      la  = (int) ((sl & 0xF) | (((shh >> (4 * p)) & 3) << 4)) - 32;
        const int      lb  = (int) ((sl >> 4) | (((shh >> (4 * p + 2)) & 3) << 4)) - 32;
        o.sc[0] = o.sc[1] = d * (float) la;
        o.sc[2] = o.sc[3] = d * (float) lb;
        const uint32_t q[8] = { r.q0.x, r.q0.y, r.q0.z, r.q0.w, r.q1.x, r.q1.y, r.q1.z, r.q1.w };
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            o.c[i]      = iq4_lut(q[i] & M);
            o.c[4 + i]  = iq4_lut((q[i] >> 4) & M);
            o.c[8 + i]  = iq4_lut(q[4 + i] & M);
            o.c[12 + i] = iq4_lut((q[4 + i] >> 4) & M);
        }
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o.mn[k] = 0.0f;
        }
        o.bias = 128.0f;
    } else if constexpr (FMT == DP_Q4_0) {
        // IQ4_NL's layout (block a at byte 0, scale w[0] low; b at byte 18, scale w[4] high) with the linear map:
        // the raw nibble is the code and bias 8 gives (code - 8) * d, ggml's dequantize_row_q4_0
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t qa = __builtin_amdgcn_alignbit(r.w[i + 1], r.w[i], 16);
            const uint32_t qb = r.w[5 + i];
            o.c[i]      = qa & M;
            o.c[4 + i]  = (qa >> 4) & M;
            o.c[8 + i]  = qb & M;
            o.c[12 + i] = (qb >> 4) & M;
        }
        o.sc[0] = o.sc[1] = f16_lo(r.w[0]);
        o.sc[2] = o.sc[3] = f16_hi(r.w[4]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o.mn[k] = 0.0f;
        }
        o.bias = 8.0f;
    } else {  // IQ4_NL: block a at byte 0 (scale w[0] low, codes from byte 2), b at byte 18 (w[4] high, w[5..8])
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t qa = __builtin_amdgcn_alignbit(r.w[i + 1], r.w[i], 16);
            const uint32_t qb = r.w[5 + i];
            o.c[i]      = iq4_lut(qa & M);
            o.c[4 + i]  = iq4_lut((qa >> 4) & M);
            o.c[8 + i]  = iq4_lut(qb & M);
            o.c[12 + i] = iq4_lut((qb >> 4) & M);
        }
        o.sc[0] = o.sc[1] = f16_lo(r.w[0]);
        o.sc[2] = o.sc[3] = f16_hi(r.w[4]);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            o.mn[k] = 0.0f;
        }
        o.bias = 128.0f;
    }
}

// Slice kk of a prepared step as f16 weights: (code - bias) * sc + mn.
// The f16 magic 0x64XX = 1024 + XX; the weight (XX - bias) * sc + mn = (1024 + XX) * sc + c with
// c = mn - (1024 + bias) * sc, evaluated in f32 by v_fma_mix and rounded to f16 once per weight.
static __device__ __forceinline__ void dq4x(uint32_t v, float s, float c, uint32_t & lo, uint32_t & hi) {
    const half2v l = __builtin_bit_cast(half2v, __builtin_amdgcn_perm(0x64646464u, v, 0x04010400u));
    const half2v h = __builtin_bit_cast(half2v, __builtin_amdgcn_perm(0x64646464u, v, 0x04030402u));
    const half2v a = { (_Float16) __builtin_fmaf((float) l[0], s, c), (_Float16) __builtin_fmaf((float) l[1], s, c) };
    const half2v b = { (_Float16) __builtin_fmaf((float) h[0], s, c), (_Float16) __builtin_fmaf((float) h[1], s, c) };
    lo = __builtin_bit_cast(uint32_t, a);
    hi = __builtin_bit_cast(uint32_t, b);
}

static __device__ __forceinline__ half16 slice(const Prep & o, int kk) {
    const float c = o.mn[kk] - (1024.0f + o.bias) * o.sc[kk];
    uint32_t    h[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        dq4x(o.c[4 * kk + i], o.sc[kk], c, h[2 * i], h[2 * i + 1]);
    }
    const u32x8 v = { h[0], h[1], h[2], h[3], h[4], h[5], h[6], h[7] };
    return __builtin_bit_cast(half16, v);
}

// Byte address of weight row n (raw) or of its R64 lane slot.
template <int FMT>
static __device__ __forceinline__ const uint8_t * row_ptr(const uint8_t * w, uint32_t n, const DpParams & p) {
    if constexpr (FMT == DP_Q4_K_R64) {
        const uint32_t blocks = p.K / 256;
        return w + (size_t) (n >> 6) * blocks * (9 * 1024) + (size_t) (n & 63) * 16;
    } else {
        return w + (size_t) n * p.w_nb_n;
    }
}

template <int MT, int THREADS, int PER_THR>
static __device__ __forceinline__ void load_stage(uint4 (&stage)[PER_THR], const _Float16 * __restrict__ x, uint32_t m0,
                                                  uint32_t s, uint32_t tid, const DpParams & p) {
    constexpr int CHUNKS = MT * (KS / 8);
    #pragma unroll
    for (int q = 0; q < PER_THR; ++q) {
        const uint32_t c = tid + q * THREADS;
        if (CHUNKS % THREADS == 0 || c < CHUNKS) {
            const uint32_t r = c >> 3;
            const uint32_t m = m0 + r < p.T ? m0 + r : p.T - 1;
            stage[q]         = *(const uint4 *) (x + (size_t) m * p.in_nb_t + s * KS + (c & 7) * 8);
        }
    }
}

template <int MT, int THREADS, int PER_THR>
static __device__ __forceinline__ void store_stage(const uint4 (&stage)[PER_THR], _Float16 (*lds)[KS + KS_PAD],
                                                   uint32_t tid) {
    constexpr int CHUNKS = MT * (KS / 8);
    #pragma unroll
    for (int q = 0; q < PER_THR; ++q) {
        const uint32_t c = tid + q * THREADS;
        if (CHUNKS % THREADS == 0 || c < CHUNKS) {
            *(uint4 *) &lds[c >> 3][(c & 7) * 8] = stage[q];
        }
    }
}

static __device__ __forceinline__ half16 swap_halves(half16 v) {
    u32x8 u = __builtin_bit_cast(u32x8, v), r;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        r[i] = __builtin_amdgcn_permlanex16(__builtin_nondeterministic_value(u[i]), u[i], 0x76543210u, 0xfedcba98u, true, false);
    }
    return __builtin_bit_cast(half16, r);
}

// gfx11 wave32 WMMA lane use, measured on gfx1151 with a probe kernel (B operand zeroed or replaced in
// lanes 16..31 only): lanes 0..15 of the result (the even output rows) use the B columns held by lanes
// 0..15, lanes 16..31 (the odd rows) the B columns held by lanes 16..31. So with SB, lanes 0..15
// dequantize weight fragment fa, lanes 16..31 fragment fb (X), Y = X with the lane halves swapped
// (permlanex16): WMMA(A, X) holds the even rows of fa and the odd rows of fb, WMMA(A, Y) the other two,
// and the epilogue picks per lane half. Each lane dequantizes one fragment instead of two.
// SB: B fragments in lane-half pairs (needs an even fragment count).
// RF: 0 fetches the next step's raw weights right after decoding this step's (most tiles); RF > 0 fetches
// them after K slice RF - 1, when the decoded codes of the earlier slices are dead, so the two do not peak
// together. That is what keeps the m128_w8_f2 tiles (128 accumulator VGPRs) out of scratch; see dp_rf_m128.
template <int FMT, int MT, int NW, int NF, bool SWIGLU, bool SB, int RF = 0>
static __device__ __forceinline__ void dense_gemm(const _Float16 * __restrict__ x, const uint8_t * __restrict__ w,
                                                  const uint8_t * __restrict__ w_up, const float * bias,
                                                  const float * residual, float * out, _Float16 * out16,
                                                  const DpParams & p) {
    constexpr int MF      = MT / 16;
    constexpr int NB      = SWIGLU ? 2 * NF : NF;       // weight fragments per wave (swiglu: NF gate, NF up)
    constexpr int NU      = SB ? NB / 2 : NB;           // fragments (or lane-half pairs) each lane decodes
    constexpr int NT      = 16 * NF * NW;               // output columns per workgroup
    constexpr int THREADS = 32 * NW;
    constexpr int CHUNKS  = MT * (KS / 8);               // b128 pieces of one staged step
    constexpr int PER_THR = (CHUNKS + THREADS - 1) / THREADS;
    static_assert(!SB || NB % 2 == 0, "lane-half pairs need an even fragment count");
    __shared__ _Float16 a_lds[2][MT][KS + KS_PAD];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31;
    const uint32_t wave  = tid >> 5;
    const bool     lower = lane < 16;
    // Raster order (engine #390, large ubatches). Workgroups start in linear order x + gx * y. With
    // group_m = G < gx the linear id is re-mapped so that the workgroups running together cover G row tiles
    // by consecutive column tiles (row tile fastest inside a group): each weight fragment is read from
    // memory about once per G row tiles, and the G * MT token rows of x stay cached while the group walks
    // the columns. With group_m = 0 (or >= gx) the order is the plain one: row tile = x, column tile = y.
    uint32_t       tile_m = blockIdx.x, tile_n = blockIdx.y;
    {
        const uint32_t gx = (p.T + MT - 1) / MT;
        const uint32_t G  = p.group_m;
        if (G != 0 && G < gx) {
            const uint32_t gy  = (p.N + NT - 1) / NT;
            const uint32_t lin = tile_n * gx + tile_m;
            const uint32_t per = G * gy;
            const uint32_t g   = lin / per;
            const uint32_t r   = lin - g * per;
            const uint32_t gm  = gx - g * G < G ? gx - g * G : G;
            tile_m             = g * G + r % gm;
            tile_n             = r / gm;
        }
    }
    const uint32_t m0    = tile_m * MT;
    const uint32_t n0    = tile_n * NT;
    const uint32_t steps = p.K / KS;
    const uint32_t col0  = n0 + wave * 16 * NF + (lane & 15);

    // Fragment f covers columns col0 + blk(f) * 16 of the gate (f < NF) or up (f >= NF) weight for swiglu,
    // of the weight for mm (blk(f) = f % NF for swiglu, f for mm). Unit u: fragment u, or with SB the pair
    // (fa, fb) = swiglu (u, u + NF) / mm (2u, 2u + 1) with fa in the lower and fb in the upper lane half.
    const uint8_t * wrow[NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        const int      f   = SB ? (SWIGLU ? (lower ? u : u + NF) : 2 * u + (lower ? 0 : 1)) : u;
        const uint32_t blk = SWIGLU ? f % NF : f;
        const uint32_t n   = col0 + blk * 16;
        const uint32_t nn  = n < p.N ? n : p.N - 1;
        wrow[u]            = row_ptr<FMT>(SWIGLU && f >= NF ? w_up : w, nn, p);
    }

    uint4  stage[PER_THR];
    float8 accx[MF][NU], accy[MF][SB ? NU : 1];
    #pragma unroll
    for (int i = 0; i < MF; ++i) {
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
            accx[i][u] = (float8) 0.0f;
            if constexpr (SB) {
                accy[i][u] = (float8) 0.0f;
            }
        }
    }

    Raw<FMT> raw[NU];
    #pragma unroll
    for (int u = 0; u < NU; ++u) {
        raw[u] = fetch<FMT>(wrow[u], 0);
    }
    load_stage<MT, THREADS, PER_THR>(stage, x, m0, 0, tid, p);
    store_stage<MT, THREADS, PER_THR>(stage, a_lds[0], tid);
    __syncthreads();

    for (uint32_t s = 0; s < steps; ++s) {
        const uint32_t buf = s & 1;
        // the last step reloads itself (no branch keeps the staging registers out of scratch)
        const uint32_t sn  = s + 1 < steps ? s + 1 : s;
        load_stage<MT, THREADS, PER_THR>(stage, x, m0, sn, tid, p);
        Prep cur[NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
            prepare<FMT>(raw[u], s, cur[u]);
            if constexpr (RF == 0) {
                raw[u] = fetch<FMT>(wrow[u], sn);
            }
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            half16 bx[NU], by[SB ? NU : 1];
            #pragma unroll
            for (int u = 0; u < NU; ++u) {
                bx[u] = slice(cur[u], kk);
                if constexpr (SB) {
                    by[u] = swap_halves(bx[u]);
                }
            }
            #pragma unroll
            for (int i = 0; i < MF; ++i) {
                const half16 a = *(const half16 *) &a_lds[buf][i * 16 + (lane & 15)][16 * kk];
                #pragma unroll
                for (int u = 0; u < NU; ++u) {
                    accx[i][u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bx[u], accx[i][u]);
                    if constexpr (SB) {
                        accy[i][u] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, by[u], accy[i][u]);
                    }
                }
            }
            if constexpr (RF > 0) {
                if (kk == RF - 1) {
                    #pragma unroll
                    for (int u = 0; u < NU; ++u) {
                        raw[u] = fetch<FMT>(wrow[u], sn);
                    }
                }
            }
        }
        store_stage<MT, THREADS, PER_THR>(stage, a_lds[buf ^ 1], tid);
        __syncthreads();
    }

    // lane holds column (lane & 15), rows 2e + (lane >> 4) of each fragment. With SB, fa of pair u is accx
    // in the lower half and accy in the upper half, fb the other way round.
    auto frag = [&](int i, int f, int e) -> float {
        if constexpr (SB) {
            const int  u     = SWIGLU ? f % NF : f / 2;
            const bool is_fa = SWIGLU ? f < NF : (f & 1) == 0;
            // select the values, not the arrays: a select of the two array addresses kept the
            // accumulators in a stack object (576 B scratch in m128, 320 B in m64, every K step loaded and stored)
            const float ax = accx[i][u][e];
            const float ay = accy[i][u][e];
            return is_fa == lower ? ax : ay;
        } else {
            return accx[i][f][e];
        }
    };
    #pragma unroll
    for (int i = 0; i < MF; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m = m0 + i * 16 + 2 * e + (lane >> 4);
            if (m >= p.T) {
                continue;
            }
            #pragma unroll
            for (int c = 0; c < NF; ++c) {
                const uint32_t n = col0 + c * 16;
                if (n >= p.N) {
                    continue;
                }
                const size_t o = (size_t) m * p.out_nb_t + n;
                if constexpr (SWIGLU) {
                    const float g = frag(i, c, e) * p.xs;
                    const float v = g / (1.0f + __expf(-g)) * (frag(i, NF + c, e) * p.xs);
                    out[o]        = v;
                    out16[o]      = (_Float16) __builtin_fminf(__builtin_fmaxf(v * kXs, -65504.0f), 65504.0f);
                } else {
                    float v = frag(i, c, e) * p.xs;
                    if (bias != nullptr) {
                        v += bias[n];
                    }
                    if (residual != nullptr) {
                        v += residual[o];
                    }
                    out[o] = v;
                }
            }
        }
    }
}

// Arguments: bindings (pointers) first, then the uint32 launch parameters, as HRX packs them.
#define DP_ARGS uint32_t K, uint32_t N, uint32_t T, uint32_t in_nb_t, uint32_t out_nb_t, uint32_t w_nb_n
// xs_log2 (last launch parameter): x holds the activation * 2^-xs_log2 (0 or 6)

// out = W x (+ bias[n]) (+ residual laid out like out); bias / residual are bound in every dispatch and
// read only when has_bias / has_residual. x is the activation * 2^-xs_log2.
#define DP_MM_RF(NAME, FMT, MT, NW, NF, SB, RF)                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                    \
    HRX_SYM(NAME)(const _Float16 * __restrict__ x, const uint8_t * __restrict__ w, const float * bias,                \
         const float * residual, float * out, DP_ARGS, uint32_t has_bias, uint32_t has_residual,            \
         uint32_t group_m, uint32_t xs_log2) {                                                               \
        const DpParams p = { K, N, T, in_nb_t, out_nb_t, w_nb_n, group_m, pow2f(xs_log2) };                  \
        dense_gemm<FMT, MT, NW, NF, false, SB, RF>(x, w, nullptr, has_bias ? bias : nullptr,                     \
                                               has_residual ? residual : nullptr, out, nullptr, p);         \
    }
#define DP_MM(NAME, FMT, MT, NW, NF, SB) DP_MM_RF(NAME, FMT, MT, NW, NF, SB, 0)

// Weight prefetch slot (RF) of the m128_w8_f2 tiles per format: the slot that compiles without scratch in the
// K loop at the best occupancy (gfx1151, -Rpass-analysis=kernel-resource-usage + the loop's ISA, 2026-10-18).
// IQ3_S spills in every slot; the matcher keeps it on the m64 tiles.
static constexpr int dp_rf_m128(int fmt) {
    return fmt == DP_Q5_K ? 1 : fmt == DP_Q6_K ? 3 : fmt == DP_Q8_0 ? 2 : fmt == DP_IQ4_XS ? 1 : fmt == DP_Q3_K ? 1 : 0;
}

// Prefetch slot of the m128_w8_f2_sb tiles (B lane-half pairs: each lane decodes one fragment of the pair), chosen
// the same way (2026-10-20): Q4_K 238 VGPRs, Q5_K 240, Q6_K 244, no scratch. dense-prefill-bench on Qwen3.8-27B
// UD-Q4_K_XL tensors against m128_w8_f2 (gfx1151, performance mode): Q5_K K = 5120 N = 10240 1.516 -> 1.390 ms at
// 512 tokens and 6.380 -> 5.591 ms at 2048, Q5_K K = 17408 N = 5120 2.535 -> 2.330 / 10.348 -> 10.015 ms, Q6_K
// K = 6144 N = 5120 1.010 -> 0.860 / 3.999 -> 3.758 ms, Q4_K K = 5120 N = 10240 1.466 -> 1.277 / 5.812 -> 5.390 ms.
// IQ4_XS measured no faster (2.982 -> 3.170 ms at 512 tokens), so it keeps m128_w8_f2.
static constexpr int dp_rf_m128_sb(int fmt) {
    return fmt == DP_Q4_K || fmt == DP_Q4_K_R64 ? 1 : fmt == DP_Q5_K ? 2 : 0;
}

#define DP_SWIGLU(NAME, FMT, MT, NW, NF, SB)                                                                        \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                    \
    HRX_SYM(NAME)(const _Float16 * __restrict__ x, const uint8_t * __restrict__ w_gate,                               \
         const uint8_t * __restrict__ w_up, float * __restrict__ out, _Float16 * __restrict__ out16, DP_ARGS, \
         uint32_t group_m, uint32_t xs_log2) {                                                               \
        const DpParams p = { K, N, T, in_nb_t, out_nb_t, w_nb_n, group_m, pow2f(xs_log2) };                  \
        dense_gemm<FMT, MT, NW, NF, true, SB>(x, w_gate, w_up, nullptr, nullptr, out, out16, p);                 \
    }

#define DP_FORMATS(X)                \
    X(q4_k, DP_Q4_K)                 \
    X(q4_k_r64, DP_Q4_K_R64)         \
    X(q5_k, DP_Q5_K)                 \
    X(q6_k, DP_Q6_K)                 \
    X(q8_0, DP_Q8_0)                 \
    X(iq4_xs, DP_IQ4_XS)             \
    X(iq4_nl, DP_IQ4_NL)             \
    X(q4_0, DP_Q4_0)                 \
    X(q3_k, DP_Q3_K)                 \
    X(iq3_s, DP_IQ3_S)               \
    X(nvfp4, DP_NVFP4)               \
    X(q2_0, DP_Q2_0)                 \
    X(pq2_0, DP_PQ2_0)               \
    X(q4_1, DP_Q4_1)

// <fmt>_m<rows>_w<waves>_f<column fragments per wave>[_sb: B lane-half pairs]
#define DP_INST(fname, FMT)                                                         \
    DP_MM(hrx_dp_mm_##fname##_m64_w4_f2, FMT, 64, 4, 2, false)               \
    DP_MM(hrx_dp_mm_##fname##_m64_w8_f2_sb, FMT, 64, 8, 2, true)             \
    DP_MM(hrx_dp_mm_##fname##_m128_w4_f1, FMT, 128, 4, 1, false)             \
    DP_MM(hrx_dp_mm_##fname##_m128_w8_f1, FMT, 128, 8, 1, false)             \
    DP_MM(hrx_dp_mm_##fname##_m32_w2_f1, FMT, 32, 2, 1, false)               \
    DP_MM(hrx_dp_mm_##fname##_m16_w2_f1, FMT, 16, 2, 1, false)               \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m128_w8_f1, FMT, 128, 8, 1, FMT == DP_Q4_K) \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m128_w8_f1_sb, FMT, 128, 8, 1, true)   \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m64_w8_f1, FMT, 64, 8, 1, false)     \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m64_w8_f1_sb, FMT, 64, 8, 1, true)

DP_FORMATS(DP_INST)

// m128_w8_f2 (GGML_HRX_HIP_DENSE_PREFILL_M128): every format but IQ3_S, which spills in this tile
// Q4_K: the m128 swiglu f1 / mm f2 exports decode B in lane-half pairs (SB) as well: half the dequant per WMMA
#define DP_INST_M128(fname, FMT) DP_MM_RF(hrx_dp_mm_##fname##_m128_w8_f2, FMT, 128, 8, 2, FMT == DP_Q4_K, \
                                          FMT == DP_Q4_K ? dp_rf_m128_sb(FMT) : dp_rf_m128(FMT))
DP_INST_M128(q4_k, DP_Q4_K)
DP_INST_M128(q4_k_r64, DP_Q4_K_R64)
DP_INST_M128(q5_k, DP_Q5_K)
DP_INST_M128(q6_k, DP_Q6_K)
DP_INST_M128(q8_0, DP_Q8_0)
DP_INST_M128(iq4_xs, DP_IQ4_XS)
DP_INST_M128(iq4_nl, DP_IQ4_NL)
DP_INST_M128(q4_0, DP_Q4_0)
DP_INST_M128(q3_k, DP_Q3_K)
DP_INST_M128(nvfp4, DP_NVFP4)
DP_INST_M128(q2_0, DP_Q2_0)
DP_INST_M128(pq2_0, DP_PQ2_0)
DP_INST_M128(q4_1, DP_Q4_1)

// m128_w8_f2_sb: Q4_K, Q5_K, Q6_K (see dp_rf_m128_sb)
#define DP_INST_M128_SB(fname, FMT) \
    DP_MM_RF(hrx_dp_mm_##fname##_m128_w8_f2_sb, FMT, 128, 8, 2, true, dp_rf_m128_sb(FMT))
DP_INST_M128_SB(q4_k, DP_Q4_K)
DP_INST_M128_SB(q4_k_r64, DP_Q4_K_R64)
DP_INST_M128_SB(q5_k, DP_Q5_K)
DP_INST_M128_SB(q6_k, DP_Q6_K)
DP_INST_M128_SB(q4_1, DP_Q4_1)

// x (f32, n elements) -> f16 x * 2^-6 (kXs), for the matmuls' shared f16 activation copy (published with
// scale_log2 = 6). Four elements per thread; any n.
extern "C" __global__ void __launch_bounds__(256) HRX_SYM(hrx_dp_f32_to_f16)(const float * __restrict__ x, _Float16 * __restrict__ y,
                                                                    uint32_t n) {
    const uint32_t i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i + 4 <= n) {
        const float4 v = *(const float4 *) (x + i);
        const half2v a = { (_Float16) (v.x * kXs), (_Float16) (v.y * kXs) },
                     b = { (_Float16) (v.z * kXs), (_Float16) (v.w * kXs) };
        *(uint2 *) (y + i) = make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
    } else {
        for (uint32_t k = i; k < n; ++k) {
            y[k] = (_Float16) (x[k] * kXs);
        }
    }
}
