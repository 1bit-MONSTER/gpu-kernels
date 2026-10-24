// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// Prefill GEMMs on quantized GGUF weights for the HRX backend (gfx11 wave32 WMMA).
//
//   out[g][row][n] = sum_k W[g][n][k] * x[g][row][k]
//
// Three entry families share one core:
//   hrx_prefill_mmid[_swiglu]_<fmt>_m<MT>: MUL_MAT_ID. Group g is an expert; its rows are the routed
//     (token, route) assignments listed in the MoE expert table (counts[E] then
//     assignments[E][token_count], assignment = token * route_count + route).
//   hrx_prefill_bmm_<fmt>_m<MT>: batched MUL_MAT with 3-D weights (MLA k_b / v_b). Group g is
//     the head; rows are tokens; input and output strides are free.
//   hrx_prefill_mm_<fmt>_m<MT>: MUL_MAT with 2-D weights (one group) plus an optional bias row and
//     residual added in the epilogue.
//
// Numerics: the weight codes go into the WMMA as exact small integers in f16 (Q8_0 -128..127,
// Q4_K 0..15, Q6_K -32..31, MXFP4 e2m1 values x2 = -12..12) and the per-block scale is applied
// to the f32 WMMA result of that block, per lane (each lane of the f32 result owns one weight
// row). Q4_K's "- dmin * m" term uses per-row block sums of the f16 activations. Activations
// are rounded to f16 once; every sum is f32.
//
// Workgroup: NW wave32 (_w<NW>). Tile: MT rows x 32 * NW weight rows; wave w owns weight rows
// [32w, 32w + 32) as two 16-wide WMMA columns and all MT/16 row fragments (with _swiglu: 16 gate
// rows and the same 16 up rows).

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "hrx_build_metadata.h"
#include "nvfp4_decode.h"
#include "q2_0_decode.h"

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef _Float16 half8 __attribute__((ext_vector_type(8)));
typedef float    float8 __attribute__((ext_vector_type(8)));

#define HRX_FMT_Q8_0  0
#define HRX_FMT_Q4_K  1
#define HRX_FMT_Q6_K  2
#define HRX_FMT_MXFP4 3
#define HRX_FMT_Q5_1  4  // Qwen3.8-Flash-Next routed ffn_down
#define HRX_FMT_Q5_K  5
#define HRX_FMT_IQ4_NL 6  // Qwen3.8-Flash-Next UD-IQ4_XS routed ffn_down
#define HRX_FMT_IQ3_S  7  // Qwen3.8-Flash-Next UD-IQ4_XS routed ffn_gate / ffn_up
#define HRX_FMT_NVFP4  8  // Qwen3.8-27B-QUASAR-NVFP4 linears (e4m3 group scales)
#define HRX_FMT_Q2_0   9  // 18-byte 64-value blocks, f16 d, 2-bit codes (value code - 1)

// formats with a per-block min term (Q4_K/Q5_K: - dmin * m, Q5_1: + m), applied through activation block sums
#define HRX_FMT_HAS_MIN(F) ((F) == HRX_FMT_Q4_K || (F) == HRX_FMT_Q5_1 || (F) == HRX_FMT_Q5_K)

#define KC      256          // K chunk staged in LDS per step
#define KC_PAD  8            // f16 padding per LDS row

struct PrefillGemmParams {
    uint32_t K;              // reduction size (multiple of 32; Q4_K/Q6_K: of 256)
    uint32_t N;              // weight rows (multiple of 16)
    uint32_t T;              // tokens (mmid: expert-table stride; bmm: rows)
    uint32_t R;              // mmid: routes per token
    uint32_t in_route_count; // mmid: 1 = all routes share the token's input row
    uint32_t E;              // mmid: experts (expert table length)
    uint32_t in_nb_g;        // input element stride per group (bmm)
    uint32_t in_nb_r;        // input element stride per route (mmid)
    uint32_t in_nb_t;        // input element stride per token
    uint32_t out_nb_g;       // output element stride per group (bmm)
    uint32_t out_nb_r;       // output element stride per route (mmid)
    uint32_t out_nb_t;       // output element stride per token
    uint32_t w_nb_g;         // weight bytes per group
    uint32_t w_nb_n;         // weight bytes per row
};

typedef _Float16 half2v __attribute__((ext_vector_type(2)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

static __device__ __forceinline__ uint32_t ld_u16(const uint8_t * p) { return *(const uint16_t *) p; }

// The dwords covering [p, p + n) from 4-byte aligned loads; returns the byte offset of p in d[0].
// Never reads past the aligned dword that holds p[n - 1].
template <int ND>
static __device__ __forceinline__ uint32_t ld_dwords(const uint8_t * p, uint32_t (&d)[ND]) {
    const uintptr_t  addr = reinterpret_cast<uintptr_t>(p);
    const uint32_t * base = reinterpret_cast<const uint32_t *>(p - (addr & 3));
    #pragma unroll
    for (int i = 0; i < ND; ++i) {
        d[i] = base[i];
    }
    return (uint32_t) (addr & 3);
}

// 32 bits starting at byte o (0..4) of the dword pair (lo, hi).
static __device__ __forceinline__ uint32_t take32(uint32_t lo, uint32_t hi, uint32_t o) {
    return o >= 4 ? hi : __builtin_amdgcn_alignbyte(hi, lo, o);
}

// Four unsigned bytes u -> two f16 pairs (u - bias), exact for u < 1024 - ... (bytes only here).
static __device__ __forceinline__ void bytes_to_half(uint32_t v, _Float16 bias, uint32_t & lo, uint32_t & hi) {
    const half2v b = { (_Float16) (1024.0f) + bias, (_Float16) (1024.0f) + bias };
    lo = __builtin_bit_cast(uint32_t, __builtin_bit_cast(half2v, __builtin_amdgcn_perm(0x64646464u, v, 0x04010400u)) - b);
    hi = __builtin_bit_cast(uint32_t, __builtin_bit_cast(half2v, __builtin_amdgcn_perm(0x64646464u, v, 0x04030402u)) - b);
}

// 16 byte codes (four dwords, already reduced to unsigned bytes) -> half16
static __device__ __forceinline__ half16 codes_to_half16(const uint32_t (&c)[4], _Float16 bias) {
    u32x8 h;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t lo, hi;
        bytes_to_half(c[i], bias, lo, hi);
        h[2 * i]     = lo;
        h[2 * i + 1] = hi;
    }
    return __builtin_bit_cast(half16, h);
}

// One 32-wide K block of one weight row: two 16-element f16 fragments of exact integer codes,
// their scales (s0 for elements 0..15, s1 for 16..31) and the Q4_K min term.
// MXFP4: the scale is folded into b0/b1 (exact) and the WMMAs accumulate straight into the f32
// result; lanes whose scale cannot be folded get zero codes there and are flagged in unfolded
// (wave-uniform: any lane), then handled by a separate scaled pass from q / s0 (rare).
// NVFP4: one e4m3 group scale per 16 values, so s0 scales the first fragment's WMMA result and s1
// the second's (neither scale is a power of two, so nothing can be folded into the codes).
struct WeightBlock {
    half16 b0, b1;
    float  s0, s1, mn;
    bool   unfolded;
    uint4  q;
    bool   ok;
};

// MXFP4 e2m1 codes x2 -> f16 halves: byte LUT of the f16 high bytes (0 1 2 3 | 4 6 8 12 at lut_lo |
// lut_hi), sign ORed into bit 7 under sgn_mask. Low nibbles -> h0 (elements 0..15), high -> h1.
static __device__ __forceinline__ void mxfp4_codes(const uint4 & qv, uint32_t lut_lo, uint32_t lut_hi,
                                                   uint32_t sgn_mask, half16 & o0, half16 & o1) {
    const uint32_t q[4] = { qv.x, qv.y, qv.z, qv.w };
    u32x8 h0, h1;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t w  = q[i];
        const uint32_t b0 = __builtin_amdgcn_perm(lut_hi, lut_lo, w & 0x07070707u) | ((w << 4) & sgn_mask);
        const uint32_t b1 = __builtin_amdgcn_perm(lut_hi, lut_lo, (w >> 4) & 0x07070707u) | (w & sgn_mask);
        h0[2 * i]     = __builtin_amdgcn_perm(0u, b0, 0x010C000Cu);
        h0[2 * i + 1] = __builtin_amdgcn_perm(0u, b0, 0x030C020Cu);
        h1[2 * i]     = __builtin_amdgcn_perm(0u, b1, 0x010C000Cu);
        h1[2 * i + 1] = __builtin_amdgcn_perm(0u, b1, 0x030C020Cu);
    }
    o0 = __builtin_bit_cast(half16, h0);
    o1 = __builtin_bit_cast(half16, h1);
}

// NVFP4's code decode, group scale and raw unit fetch live in nvfp4_decode.h, shared with the unit
// test (tools/test-nvfp4-blocks.hip).
static __device__ __forceinline__ float f16_lo(uint32_t bits) {
    return (float) __builtin_bit_cast(half2v, bits)[0];
}

// Raw bytes of one 32-wide K block of one weight row, fetched ahead of use (fetch_weight_block)
// and turned into WMMA operands later (decode_weight_block).
// Q6_K / MXFP4 blocks are only 2- / 1-byte aligned: they are fetched with unaligned dword loads
// (gfx11 HSA runs in unaligned access mode; the compiler emits global_load_b128 at byte offsets),
// which saves the extra dword per run and the alignbyte shuffles.
typedef uint4    uint4_u __attribute__((aligned(1)));
typedef uint32_t u32_u   __attribute__((aligned(1)));
typedef uint16_t u16_u   __attribute__((aligned(1)));

template <int FMT> struct WeightRaw;
template <> struct WeightRaw<HRX_FMT_Q8_0>  { uint32_t d[9]; uint32_t o; };
template <> struct WeightRaw<HRX_FMT_Q4_K>  { uint4 hd, lo, hi; };
template <> struct WeightRaw<HRX_FMT_Q6_K>  { uint4 l0, l1, h0, h1; uint32_t sc, dbits; };
template <> struct WeightRaw<HRX_FMT_MXFP4> { uint4 q; uint32_t e; };
template <> struct WeightRaw<HRX_FMT_Q5_1>  { uint32_t dm, qh, q[4]; };
template <> struct WeightRaw<HRX_FMT_Q5_K>  { uint4 hd, lo, hi, hlo, hhi; };
template <> struct WeightRaw<HRX_FMT_IQ4_NL> { uint32_t d[5]; uint32_t o; };
template <> struct WeightRaw<HRX_FMT_IQ3_S>  { uint32_t q0, q1, signs, dbits, qh, sc; };
template <> struct WeightRaw<HRX_FMT_NVFP4> : Nvfp4Raw {};  // nvfp4_decode.h
template <> struct WeightRaw<HRX_FMT_Q2_0>  { uint32_t dbits, q0, q1; };

// IQ3_S grid (512 entries of four odd magnitudes 1..15, one per byte). These values are part of the GGUF
// IQ3_S format definition and are taken from ggml's ggml-common.h (iq3s_grid).
// Copyright (c) 2023-2026 The ggml authors. MIT License (see ../NOTICE).
__constant__ uint32_t pg_iq3s_grid[512] = {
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

// IQ4_NL code book (ggml kvalues_iq4nl) as signed bytes, four per word
#define HRX_IQ4_T0 0xBFAD9881u  // -127 -104  -83  -65
#define HRX_IQ4_T1 0xF6EADDCFu  //  -49  -35  -22  -10
#define HRX_IQ4_T2 0x26190D01u  //    1   13   25   38
#define HRX_IQ4_T3 0x71594535u  //   53   69   89  113

// four 4-bit indices (one per byte) -> four code-book bytes; bit 3 picks the half of the table
static __device__ __forceinline__ uint32_t iq4nl_lookup(uint32_t idx) {
    const uint32_t sel  = idx & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(HRX_IQ4_T1, HRX_IQ4_T0, sel);
    const uint32_t hi   = __builtin_amdgcn_perm(HRX_IQ4_T3, HRX_IQ4_T2, sel);
    const uint32_t mask = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (hi & mask) | (lo & ~mask);
}

// IQ3_S: grid entry g (bytes 1..15) with the 4 sign bits s4 applied, per-byte two's complement (no carries)
static __device__ __forceinline__ uint32_t iq3s_signed(uint32_t g, uint32_t s4) {
    const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;
    return (g ^ (ones * 0xFFu)) + ones;
}

template <int FMT>
static __device__ __forceinline__ WeightRaw<FMT> fetch_weight_block(const uint8_t * row, uint32_t kb) {
    WeightRaw<FMT> r;
    if constexpr (FMT == HRX_FMT_Q8_0) {
        r.o = ld_dwords(row + (size_t) kb * 34, r.d);  // o is 0 or 2
    } else if constexpr (FMT == HRX_FMT_Q4_K) {
        const uint8_t * sb = row + (size_t) (kb >> 3) * 144;
        const uint32_t  j  = kb & 7;
        r.hd = *(const uint4 *) sb;  // d, dmin, scales[0..11]
        const uint4 * q = (const uint4 *) (sb + 16 + 32 * (j >> 1));
        r.lo = q[0];
        r.hi = q[1];
    } else if constexpr (FMT == HRX_FMT_Q6_K) {
        const uint8_t * sb  = row + (size_t) (kb >> 3) * 210;
        const uint32_t  idx = kb & 7;
        const uint32_t  H = idx >> 2, Q = idx & 3;
        const uint4_u * l = (const uint4_u *) (sb + 64 * H + 32 * (Q & 1));
        const uint4_u * h = (const uint4_u *) (sb + 128 + 32 * H);
        r.l0    = l[0];
        r.l1    = l[1];
        r.h0    = h[0];
        r.h1    = h[1];
        r.sc    = *(const u16_u *) (sb + 192 + 8 * H + 2 * Q);
        r.dbits = *(const u16_u *) (sb + 208);
    } else if constexpr (FMT == HRX_FMT_Q5_1) {
        // 24-byte blocks: f16 d, f16 m, u32 qh, qs[16]; 4-byte aligned when the row is
        const uint32_t * b = (const uint32_t *) (row + (size_t) kb * 24);
        r.dm = b[0];
        r.qh = b[1];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            r.q[i] = b[2 + i];
        }
    } else if constexpr (FMT == HRX_FMT_Q5_K) {
        // 176-byte super blocks: d, dmin, scales[12], qh[32], qs[128]
        const uint8_t * sb = row + (size_t) (kb >> 3) * 176;
        const uint32_t  j  = kb & 7;
        r.hd = *(const uint4 *) sb;
        r.hlo = *(const uint4 *) (sb + 16);
        r.hhi = *(const uint4 *) (sb + 32);
        const uint4 * q = (const uint4 *) (sb + 48 + 32 * (j >> 1));
        r.lo = q[0];
        r.hi = q[1];
    } else if constexpr (FMT == HRX_FMT_IQ4_NL) {
        // 18-byte blocks (f16 d, 16 bytes of nibble pairs), 2-byte aligned: o is 0 or 2, and 5 dwords
        // cover [o, o + 18) without reading past the dword holding the block's last byte
        r.o = ld_dwords(row + (size_t) kb * 18, r.d);
    } else if constexpr (FMT == HRX_FMT_IQ3_S) {
        // 110-byte super blocks, 2-byte aligned: d | qs[64] | qh[8] | signs[32] | scales[4];
        // 32-wide block j = kb & 7 reads qs[8j .. 8j + 8), qh[j], signs[4j .. 4j + 4), scales[j / 2]
        const uint8_t * sb = row + (size_t) (kb >> 3) * 110;
        const uint32_t  j  = kb & 7;
        r.dbits = *(const u16_u *) sb;
        r.q0    = *(const u32_u *) (sb + 2 + 8 * j);
        r.q1    = *(const u32_u *) (sb + 6 + 8 * j);
        r.qh    = sb[66 + j];
        r.signs = *(const u32_u *) (sb + 74 + 4 * j);
        r.sc    = (sb[106 + (j >> 1)] >> (4 * (j & 1))) & 0xFu;
    } else if constexpr (FMT == HRX_FMT_NVFP4) {
        // 36-byte super blocks (d[4] e4m3 group scales, qs[32]); the 32-wide unit kb & 1 covers groups
        // 2u and 2u + 1, whose 16 code bytes are qs[16u .. 16u + 16). 36 bytes keep it 4-byte aligned.
        nvfp4_load_unit(row, kb, r);
    } else if constexpr (FMT == HRX_FMT_Q2_0) {
        // 18-byte blocks (f16 d, qs[16]), 2-byte aligned; the 32-wide block kb is half kb & 1 of block kb / 2:
        // the 8 code bytes at block + 2 + 8 (kb & 1) (unaligned dword loads, as for Q6_K)
        const uint8_t * b = row + (size_t) (kb >> 1) * 18;
        r.dbits = *(const u16_u *) b;
        r.q0    = *(const u32_u *) (b + 2 + 8 * (kb & 1));
        r.q1    = *(const u32_u *) (b + 6 + 8 * (kb & 1));
    } else {
        const uint8_t * b = row + (size_t) kb * 17;
        r.e = *(const u32_u *) b;  // scale byte in bits 0..7 (a full dword: no 16-bit register halves)
        r.q = *(const uint4_u *) (b + 1);
    }
    return r;
}

template <int FMT>
static __device__ __forceinline__ WeightBlock decode_weight_block(const WeightRaw<FMT> & r, uint32_t kb) {
    WeightBlock wb;
    wb.mn       = 0.0f;
    wb.unfolded = false;
    if constexpr (FMT == HRX_FMT_Q8_0) {
        const float sd = f16_lo(r.o ? r.d[0] >> 16 : r.d[0]);
        uint32_t    c0[4], c1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c0[i] = take32(r.d[i], r.d[i + 1], r.o + 2) ^ 0x80808080u;
            c1[i] = take32(r.d[i + 4], r.d[i + 5], r.o + 2) ^ 0x80808080u;
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 128.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 128.0f);
        wb.s0 = sd;
        wb.s1 = sd;
    } else if constexpr (FMT == HRX_FMT_Q4_K) {
        const uint32_t j  = kb & 7;
        const float    d  = f16_lo(r.hd.x);
        const float    dm = f16_lo(r.hd.x >> 16);
        const uint32_t sc[3] = { r.hd.y, r.hd.z, r.hd.w };
        auto scb = [&](uint32_t i) { return (sc[i >> 2] >> (8 * (i & 3))) & 0xFF; };
        uint32_t s, m;
        if (j < 4) {
            s = scb(j) & 63;
            m = scb(j + 4) & 63;
        } else {
            s = (scb(j + 4) & 0xF) | ((scb(j - 4) >> 6) << 4);
            m = (scb(j + 4) >> 4) | ((scb(j) >> 6) << 4);
        }
        const uint32_t sh = (j & 1) * 4;
        const uint32_t c0[4] = { (r.lo.x >> sh) & 0x0F0F0F0Fu, (r.lo.y >> sh) & 0x0F0F0F0Fu,
                                 (r.lo.z >> sh) & 0x0F0F0F0Fu, (r.lo.w >> sh) & 0x0F0F0F0Fu };
        const uint32_t c1[4] = { (r.hi.x >> sh) & 0x0F0F0F0Fu, (r.hi.y >> sh) & 0x0F0F0F0Fu,
                                 (r.hi.z >> sh) & 0x0F0F0F0Fu, (r.hi.w >> sh) & 0x0F0F0F0Fu };
        wb.b0 = codes_to_half16(c0, (_Float16) 0.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 0.0f);
        wb.s0 = d * (float) s;
        wb.s1 = wb.s0;
        wb.mn = dm * (float) m;
    } else if constexpr (FMT == HRX_FMT_Q6_K) {
        const uint32_t Q   = kb & 3;
        const uint32_t lsh = (Q >> 1) * 4;
        const uint32_t hrot = (2 * Q - 4) & 31;  // rotate the 2 high bits of each byte to bits 4..5
        const float    d   = f16_lo(r.dbits);
        const uint32_t l[8] = { r.l0.x, r.l0.y, r.l0.z, r.l0.w, r.l1.x, r.l1.y, r.l1.z, r.l1.w };
        const uint32_t h[8] = { r.h0.x, r.h0.y, r.h0.z, r.h0.w, r.h1.x, r.h1.y, r.h1.z, r.h1.w };
        uint32_t       c0[4], c1[4];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t v = ((l[i] >> lsh) & 0x0F0F0F0Fu) | (__builtin_amdgcn_alignbit(h[i], h[i], hrot) & 0x30303030u);
            if (i < 4) {
                c0[i] = v;
            } else {
                c1[i - 4] = v;
            }
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 32.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 32.0f);
        wb.s0 = d * (float) (int8_t) (r.sc & 0xFF);
        wb.s1 = d * (float) (int8_t) (r.sc >> 8);
    } else if constexpr (FMT == HRX_FMT_Q5_1) {
        // value = d * q + m, q = low nibble | qh bit << 4; elements 0..15 low nibbles, 16..31 high
        auto high4 = [](uint32_t qh, uint32_t i) {
            const uint32_t b = (qh >> i) & 0xFu;
            return ((b & 1u) | ((b & 2u) << 7) | ((b & 4u) << 14) | ((b & 8u) << 21)) << 4;
        };
        uint32_t c0[4], c1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c0[i] = (r.q[i] & 0x0F0F0F0Fu) | high4(r.qh, 4 * i);
            c1[i] = ((r.q[i] >> 4) & 0x0F0F0F0Fu) | high4(r.qh, 16 + 4 * i);
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 0.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 0.0f);
        wb.s0 = f16_lo(r.dm);
        wb.s1 = wb.s0;
        wb.mn = -f16_lo(r.dm >> 16);
    } else if constexpr (FMT == HRX_FMT_Q5_K) {
        // the Q4_K layout plus a fifth bit: element l of sub-block j takes bit j of qh[l]
        const uint32_t j  = kb & 7;
        const float    d  = f16_lo(r.hd.x);
        const float    dm = f16_lo(r.hd.x >> 16);
        const uint32_t sc[3] = { r.hd.y, r.hd.z, r.hd.w };
        auto scb = [&](uint32_t i) { return (sc[i >> 2] >> (8 * (i & 3))) & 0xFF; };
        uint32_t s, m;
        if (j < 4) {
            s = scb(j) & 63;
            m = scb(j + 4) & 63;
        } else {
            s = (scb(j + 4) & 0xF) | ((scb(j - 4) >> 6) << 4);
            m = (scb(j + 4) >> 4) | ((scb(j) >> 6) << 4);
        }
        const uint32_t sh = (j & 1) * 4;
        const uint32_t lo[4] = { r.lo.x, r.lo.y, r.lo.z, r.lo.w }, hi[4] = { r.hi.x, r.hi.y, r.hi.z, r.hi.w };
        const uint32_t hl[4] = { r.hlo.x, r.hlo.y, r.hlo.z, r.hlo.w }, hh[4] = { r.hhi.x, r.hhi.y, r.hhi.z, r.hhi.w };
        uint32_t c0[4], c1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c0[i] = ((lo[i] >> sh) & 0x0F0F0F0Fu) | (((hl[i] >> j) & 0x01010101u) << 4);
            c1[i] = ((hi[i] >> sh) & 0x0F0F0F0Fu) | (((hh[i] >> j) & 0x01010101u) << 4);
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 0.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 0.0f);
        wb.s0 = d * (float) s;
        wb.s1 = wb.s0;
        wb.mn = dm * (float) m;
    } else if constexpr (FMT == HRX_FMT_IQ4_NL) {
        // code-book values -127..113 as exact f16 integers (stored biased by 128); elements 0..15 are
        // the low nibbles, 16..31 the high nibbles
        const float sd = f16_lo(r.o ? r.d[0] >> 16 : r.d[0]);
        uint32_t    c0[4], c1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = take32(r.d[i], r.d[i + 1], r.o + 2);
            c0[i] = iq4nl_lookup(q & 0x0F0F0F0Fu) ^ 0x80808080u;
            c1[i] = iq4nl_lookup((q >> 4) & 0x0F0F0F0Fu) ^ 0x80808080u;
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 128.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 128.0f);
        wb.s0 = sd;
        wb.s1 = sd;
    } else if constexpr (FMT == HRX_FMT_IQ3_S) {
        // signed grid values -15..15 as exact f16 integers (stored biased by 128); grid m (0..7) gives
        // elements 4m .. 4m + 3, index qs[m] | bit m of qh << 8, signs bits 4m .. 4m + 3
        const uint32_t q[2] = { r.q0, r.q1 };
        uint32_t       c0[4], c1[4];
        #pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t idx = ((q[m >> 2] >> (8 * (m & 3))) & 0xFFu) | (((r.qh >> m) & 1u) << 8);
            const uint32_t v   = iq3s_signed(pg_iq3s_grid[idx], (r.signs >> (4 * m)) & 0xFu) ^ 0x80808080u;
            if (m < 4) {
                c0[m] = v;
            } else {
                c1[m - 4] = v;
            }
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 128.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 128.0f);
        wb.s0 = f16_lo(r.dbits) * (float) (1 + 2 * r.sc);
        wb.s1 = wb.s0;
    } else if constexpr (FMT == HRX_FMT_NVFP4) {
        // one e4m3 scale per 16-value group: s0 for elements 0..15, s1 for 16..31 (unlike every other
        // format here but Q6_K these differ, so the WMMA result is scaled per fragment)
        const uint32_t u = kb & 1;
        nvfp4_codes(r.q, wb.b0, wb.b1);
        wb.s0 = ue4m3_scale((r.d >> (16 * u)) & 0xFFu);
        wb.s1 = ue4m3_scale((r.d >> (16 * u + 8)) & 0xFFu);
    } else if constexpr (FMT == HRX_FMT_Q2_0) {
        // codes 0..3 as exact f16 integers minus 1 (bias 1): byte i of q0 = elements 4i..4i+3 (0..15), q1 16..31
        uint32_t c0[4], c1[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            c0[i] = q2_0_spread(r.q0 >> (8 * i));
            c1[i] = q2_0_spread(r.q1 >> (8 * i));
        }
        wb.b0 = codes_to_half16(c0, (_Float16) 1.0f);
        wb.b1 = codes_to_half16(c1, (_Float16) 1.0f);
        wb.s0 = f16_lo(r.dbits);
        wb.s1 = wb.s0;
    } else {  // MXFP4: e8m0 scale byte + 16 bytes of e2m1 code pairs
        // value = (e2m1 x2) * 2^(e - 128). e2m1 x2 (0 1 2 3 4 6 8 12) are f16 with a zero low byte; for
        // e in [114, 140] the power of two is added to the exponents of the nonzero LUT entries (they
        // stay normal f16), so the codes go into the WMMA already scaled, exactly.
        const uint32_t e    = r.e & 0xFFu;
        const bool     ok   = e - 114u <= 26u;
        const uint32_t adj  = (e - 128u) << 2;  // exponent step per LUT byte (mod 2^32)
        const uint32_t lo   = ok ? 0x42403C00u + adj * 0x01010100u : 0u;
        const uint32_t hi   = ok ? 0x4A484644u + adj * 0x01010101u : 0u;
        mxfp4_codes(r.q, lo, hi, ok ? 0x80808080u : 0u, wb.b0, wb.b1);
        const uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1) << 23);
        wb.s0       = __builtin_bit_cast(float, bits);
        wb.s1       = wb.s0;
        wb.unfolded = __builtin_amdgcn_ballot_w32(!ok) != 0;
        wb.q        = r.q;
        wb.ok       = ok;
    }
    return wb;
}

// SWIGLU: w is the gate weight and w_up the up weight (same layout); each wave then owns 16
// output columns, takes one fragment from each and writes silu(gate) * up.
// PF: fetch the next K block's weight bytes while the current one is in the WMMAs.
// NF: 16-wide weight-row fragments per wave (2, or 1 with twice the row fragments for big MT); KCT: K chunk.
template <int FMT, int MT, int NW, bool GATHER, bool SWIGLU, bool PF, int NF = 2, int KCT = KC>
static __device__ __forceinline__ void prefill_gemm(const float * __restrict__ x, const int32_t * __restrict__ table,
                                                    const uint8_t * __restrict__ w, const uint8_t * __restrict__ w_up,
                                                    float * out, const PrefillGemmParams & p,
                                                    const float * bias = nullptr, const float * residual = nullptr) {
    // out is not __restrict__: the residual may share its storage (an in-place ADD); each lane reads its
    // residual element before it writes the same output element.
    constexpr int MF      = MT / 16;               // row fragments per wave
    constexpr int NT      = (SWIGLU ? 16 : 16 * NF) * NW;  // output columns per workgroup
    static_assert(!SWIGLU || NF == 2, "swiglu pairs one gate and one up fragment");
    constexpr int THREADS = 32 * NW;
    __shared__ _Float16 a_lds[MT][KCT + KC_PAD];
    __shared__ float    sum_lds[MT][KCT / 32];      // Q4_K: block sums of the f16 activations
    __shared__ uint32_t row_in[MT];                // input element offset of each tile row
    __shared__ uint32_t row_out[MT];               // output element offset, ~0u = no row

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31;
    const uint32_t wave = tid >> 5;
    const uint32_t g    = blockIdx.y;
    const uint32_t n0   = blockIdx.x * NT;

    uint32_t row_count;
    if constexpr (GATHER) {
        row_count = (uint32_t) table[g];
    } else {
        row_count = p.T;
    }
    const uint8_t * wg = w + (size_t) g * p.w_nb_g;
    // weight rows of this lane for the two column fragments (lanes 16..31 mirror 0..15)
    uint32_t        wn[2];
    const uint8_t * wrow[2];
    #pragma unroll
    for (int j = 0; j < NF; ++j) {
        wn[j]   = SWIGLU ? n0 + wave * 16 + (lane & 15) : n0 + wave * 16 * NF + j * 16 + (lane & 15);
        const uint32_t nn = wn[j] < p.N ? wn[j] : p.N - 1;
        wrow[j] = (SWIGLU && j == 1 ? w_up + (size_t) g * p.w_nb_g : wg) + (size_t) nn * p.w_nb_n;
    }

    const uint32_t m_begin = GATHER ? 0 : blockIdx.z * MT;
    const uint32_t m_step  = GATHER ? MT : row_count;   // bmm: one tile per workgroup
    for (uint32_t m0 = m_begin; m0 < row_count; m0 += m_step) {
        __syncthreads();
        for (uint32_t r = tid; r < MT; r += THREADS) {
            const uint32_t m = m0 + r;
            uint32_t in_off = 0, out_off = ~0u;
            if (m < row_count) {
                if constexpr (GATHER) {
                    const uint32_t a  = (uint32_t) table[p.E + (size_t) g * p.T + m];
                    const uint32_t t  = a / p.R;
                    const uint32_t rt = a - t * p.R;
                    in_off  = t * p.in_nb_t + (rt % p.in_route_count) * p.in_nb_r;
                    out_off = t * p.out_nb_t + rt * p.out_nb_r;
                } else {
                    in_off  = g * p.in_nb_g + m * p.in_nb_t;
                    out_off = g * p.out_nb_g + m * p.out_nb_t;
                }
            }
            row_in[r]  = in_off;
            row_out[r] = out_off;
        }

        float8 acc[MF][2];
        #pragma unroll
        for (int i = 0; i < MF; ++i) {
            acc[i][0] = (float8) 0.0f;
            acc[i][1] = (float8) 0.0f;
        }

        for (uint32_t k0 = 0; k0 < p.K; k0 += KCT) {
            const uint32_t kc     = p.K - k0 < KCT ? p.K - k0 : KCT;
            const uint32_t blocks = kc / 32;
            WeightRaw<FMT> raw[2];
            #pragma unroll
            for (int j = 0; j < NF; ++j) {
                if constexpr (PF) {
                    raw[j] = fetch_weight_block<FMT>(wrow[j], k0 >> 5);
                }
            }
            __syncthreads();
            // stage x[rows][k0 .. k0 + kc) as f16, one 32-wide block per task
            for (uint32_t task = tid; task < MT * (KCT / 32); task += THREADS) {
                const uint32_t r = task / (KCT / 32);
                const uint32_t b = task % (KCT / 32);
                float          s = 0.0f;
                half8          h[4];
                if (b < blocks && row_out[r] != ~0u) {
                    const float4 * src = (const float4 *) (x + (size_t) row_in[r] + k0 + 32 * b);
                    #pragma unroll
                    for (int q = 0; q < 8; ++q) {
                        const float4 v = src[q];
                        const _Float16 h0 = (_Float16) v.x, h1 = (_Float16) v.y, h2 = (_Float16) v.z, h3 = (_Float16) v.w;
                        h[q >> 1][(q & 1) * 4 + 0] = h0;
                        h[q >> 1][(q & 1) * 4 + 1] = h1;
                        h[q >> 1][(q & 1) * 4 + 2] = h2;
                        h[q >> 1][(q & 1) * 4 + 3] = h3;
                        s += ((float) h0 + (float) h1) + ((float) h2 + (float) h3);
                    }
                } else {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        h[q] = (half8) (_Float16) 0.0f;
                    }
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    *(half8 *) &a_lds[r][32 * b + 8 * q] = h[q];
                }
                if constexpr (HRX_FMT_HAS_MIN(FMT)) {
                    sum_lds[r][b] = s;
                }
            }
            __syncthreads();

            for (uint32_t b = 0; b < blocks; ++b) {
                const uint32_t kb = (k0 >> 5) + b;
                if constexpr (PF && FMT == HRX_FMT_MXFP4 && NF == 1) {
                    // the whole chunk at once (b == 0 here): every remaining weight block of the chunk is
                    // fetched up front so their loads are in flight together, then consumed in order
                    constexpr int NB = KCT / 32;
                    WeightRaw<FMT> rq[NB];
                    rq[0] = raw[0];
                    #pragma unroll
                    for (int bb = 1; bb < NB; ++bb) {
                        // unconditional (clamped to the chunk's last block) so the loads are counted exactly
                        rq[bb] = fetch_weight_block<FMT>(wrow[0], kb + (bb < (int) blocks ? bb : blocks - 1));
                    }
                    #pragma unroll
                    for (int bb = 0; bb < NB; ++bb) {
                        if (bb >= (int) blocks) {
                            break;
                        }
                        const WeightBlock wb = decode_weight_block<FMT>(rq[bb], kb + bb);
                        #pragma unroll
                        for (int i = 0; i < MF; ++i) {
                            if (m0 + i * 16 >= row_count) {
                                break;  // wave-uniform: the rest of the tile has no rows
                            }
                            const _Float16 * src = &a_lds[i * 16 + (lane & 15)][32 * bb];
                            acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const half16 *) src, wb.b0, acc[i][0]);
                            acc[i][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const half16 *) (src + 16), wb.b1, acc[i][0]);
                        }
                        if (__builtin_expect(wb.unfolded, 0)) {
                            // lanes whose scale is outside the foldable range: unscaled codes, f32 scale
                            half16 c0, c1;
                            mxfp4_codes(wb.q, wb.ok ? 0u : 0x42403C00u, wb.ok ? 0u : 0x4A484644u,
                                        wb.ok ? 0u : 0x80808080u, c0, c1);
                            #pragma unroll
                            for (int i = 0; i < MF; ++i) {
                                if (m0 + i * 16 >= row_count) {
                                    break;
                                }
                                const _Float16 * src = &a_lds[i * 16 + (lane & 15)][32 * bb];
                                float8 t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const half16 *) src, c0, (float8) 0.0f);
                                t        = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const half16 *) (src + 16), c1, t);
                                acc[i][0] += wb.s0 * t;
                            }
                        }
                    }
                    break;
                }
                if constexpr (PF && FMT == HRX_FMT_Q6_K) {
                    // one weight fragment at a time: only the prefetched raw bytes of both fragments
                    // and one decoded fragment are live (fits the VGPR budget without spilling)
                    #pragma unroll
                    for (int j = 0; j < NF; ++j) {
                        const WeightBlock wb = decode_weight_block<FMT>(raw[j], kb);
                        if (b + 1 < blocks) {
                            raw[j] = fetch_weight_block<FMT>(wrow[j], kb + 1);
                        }
                        #pragma unroll
                        for (int i = 0; i < MF; ++i) {
                            if (m0 + i * 16 >= row_count) {
                                break;  // wave-uniform: the rest of the tile has no rows
                            }
                            const _Float16 * src = &a_lds[i * 16 + (lane & 15)][32 * b];
                            const half16     a0  = *(const half16 *) src;
                            const half16     a1  = *(const half16 *) (src + 16);
                            const float8 t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, wb.b0, (float8) 0.0f);
                            acc[i][j] += wb.s0 * t0;
                            const float8 t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, wb.b1, (float8) 0.0f);
                            acc[i][j] += wb.s1 * t1;
                        }
                    }
                    continue;
                }
                WeightBlock wbs[2];
                #pragma unroll
                for (int j = 0; j < NF; ++j) {
                    if constexpr (PF) {
                        wbs[j] = decode_weight_block<FMT>(raw[j], kb);
                        if (b + 1 < blocks) {
                            raw[j] = fetch_weight_block<FMT>(wrow[j], kb + 1);
                        }
                    } else {
                        wbs[j] = decode_weight_block<FMT>(fetch_weight_block<FMT>(wrow[j], kb), kb);
                    }
                }
                #pragma unroll
                for (int i = 0; i < MF; ++i) {
                    if (m0 + i * 16 >= row_count) {
                        break;  // wave-uniform: the rest of the tile has no rows
                    }
                    const _Float16 * src = &a_lds[i * 16 + (lane & 15)][32 * b];
                    const half16     a0  = *(const half16 *) src;
                    const half16     a1  = *(const half16 *) (src + 16);
                    float8           xs;
                    if constexpr (HRX_FMT_HAS_MIN(FMT)) {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            xs[e] = sum_lds[i * 16 + 2 * e + (lane >> 4)][b];
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < NF; ++j) {
                        const WeightBlock & wb = wbs[j];
                        if constexpr (FMT == HRX_FMT_Q6_K || FMT == HRX_FMT_NVFP4) {
                            const float8 t0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, wb.b0, (float8) 0.0f);
                            acc[i][j] += wb.s0 * t0;
                            const float8 t1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, wb.b1, (float8) 0.0f);
                            acc[i][j] += wb.s1 * t1;
                        } else if constexpr (FMT == HRX_FMT_MXFP4) {
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, wb.b0, acc[i][j]);
                            acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, wb.b1, acc[i][j]);
                        } else {
                            float8 t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, wb.b0, (float8) 0.0f);
                            t        = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, wb.b1, t);
                            acc[i][j] += wb.s0 * t;
                            if constexpr (HRX_FMT_HAS_MIN(FMT)) {
                                acc[i][j] -= wb.mn * xs;
                            }
                        }
                    }
                }
                if constexpr (FMT == HRX_FMT_MXFP4) {
                    #pragma unroll
                    for (int j = 0; j < NF; ++j) {
                        if (__builtin_expect(wbs[j].unfolded, 0)) {
                            // lanes whose scale is outside the foldable range: unscaled codes, f32 scale
                            half16 c0, c1;
                            mxfp4_codes(wbs[j].q, wbs[j].ok ? 0u : 0x42403C00u, wbs[j].ok ? 0u : 0x4A484644u,
                                        wbs[j].ok ? 0u : 0x80808080u, c0, c1);
                            #pragma unroll
                            for (int i = 0; i < MF; ++i) {
                                if (m0 + i * 16 >= row_count) {
                                    break;
                                }
                                const _Float16 * src = &a_lds[i * 16 + (lane & 15)][32 * b];
                                float8 t = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const half16 *) src, c0, (float8) 0.0f);
                                t        = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(*(const half16 *) (src + 16), c1, t);
                                acc[i][j] += wbs[j].s0 * t;
                            }
                        }
                    }
                }
            }
        }

        // result layout: lane holds column (lane & 15), rows 2e + (lane >> 4) of each fragment
        #pragma unroll
        for (int i = 0; i < MF; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r   = i * 16 + 2 * e + (lane >> 4);
                const uint32_t off = row_out[r];
                if (SWIGLU && off != ~0u && wn[0] < p.N) {
                    const float gt = acc[i][0][e];
                    out[(size_t) off + wn[0]] = gt / (1.0f + __expf(-gt)) * acc[i][1][e];
                } else if (!SWIGLU && off != ~0u) {
                    #pragma unroll
                    for (int j = 0; j < NF; ++j) {
                        if (wn[j] < p.N) {
                            float v = acc[i][j][e];
                            if (bias != nullptr) {
                                v += bias[wn[j]];
                            }
                            if (residual != nullptr) {
                                v += residual[(size_t) off + wn[j]];
                            }
                            out[(size_t) off + wn[j]] = v;
                        }
                    }
                }
            }
        }
    }
}

#define HRX_PREFILL_ARGS                                                                                       \
    uint32_t K, uint32_t N, uint32_t T, uint32_t R, uint32_t in_route_count, uint32_t E, uint32_t in_nb_g,     \
        uint32_t in_nb_r, uint32_t in_nb_t, uint32_t out_nb_g, uint32_t out_nb_r, uint32_t out_nb_t,           \
        uint32_t w_nb_g, uint32_t w_nb_n
#define HRX_PREFILL_PARAMS \
    { K, N, T, R, in_route_count, E, in_nb_g, in_nb_r, in_nb_t, out_nb_g, out_nb_r, out_nb_t, w_nb_g, w_nb_n }

// Arguments: bindings (pointers) first, then the uint32 launch parameters, as HRX packs them.
#define HRX_PREFILL_MMID(NAME, FMT, MT, NW, PF, ...)                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    NAME(const float * __restrict__ x, const int32_t * __restrict__ table, const uint8_t * __restrict__ w,     \
         float * __restrict__ out, HRX_PREFILL_ARGS) {                                                          \
        const PrefillGemmParams p = HRX_PREFILL_PARAMS;                                                        \
        prefill_gemm<FMT, MT, NW, true, false, PF __VA_OPT__(,) __VA_ARGS__>(x, table, w, nullptr, out, p);                              \
    }

#define HRX_PREFILL_MMID_SWIGLU(NAME, FMT, MT, NW, PF)                                                          \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    NAME(const float * __restrict__ x, const int32_t * __restrict__ table, const uint8_t * __restrict__ w_gate, \
         const uint8_t * __restrict__ w_up, float * __restrict__ out, HRX_PREFILL_ARGS) {                      \
        const PrefillGemmParams p = HRX_PREFILL_PARAMS;                                                        \
        prefill_gemm<FMT, MT, NW, true, true, PF>(x, table, w_gate, w_up, out, p);                             \
    }

#define HRX_PREFILL_BMM(NAME, FMT, MT, NW, PF)                                                                  \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    NAME(const float * __restrict__ x, const uint8_t * __restrict__ w, float * __restrict__ out,              \
         HRX_PREFILL_ARGS) {                                                                                   \
        const PrefillGemmParams p = HRX_PREFILL_PARAMS;                                                        \
        prefill_gemm<FMT, MT, NW, false, false, PF>(x, nullptr, w, nullptr, out, p);                           \
    }

// Dense MUL_MAT with optional post-adds: out = W x (+ bias[n]) (+ residual, laid out like out). bias and
// residual are bound in every dispatch; has_bias / has_residual say whether to read them.
#define HRX_PREFILL_MM(NAME, FMT, MT, NW, PF)                                                                   \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    NAME(const float * __restrict__ x, const uint8_t * __restrict__ w, const float * bias, const float * residual, \
         float * out, HRX_PREFILL_ARGS, uint32_t has_bias, uint32_t has_residual) {                             \
        const PrefillGemmParams p = HRX_PREFILL_PARAMS;                                                        \
        prefill_gemm<FMT, MT, NW, false, false, PF>(x, nullptr, w, nullptr, out, p, has_bias ? bias : nullptr,   \
                                                    has_residual ? residual : nullptr);                       \
    }

// <fmt>_m<rows per tile>_w<waves>: a workgroup covers 32 * waves weight rows (16 * waves outputs for swiglu)
HRX_PREFILL_MMID(hrx_prefill_mmid_q4_k_m64_w4, HRX_FMT_Q4_K, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_q6_k_m64_w4, HRX_FMT_Q6_K, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_q8_0_m64_w4, HRX_FMT_Q8_0, 64, 4, true)
HRX_PREFILL_MMID_SWIGLU(hrx_prefill_mmid_swiglu_q4_k_m64_w4, HRX_FMT_Q4_K, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_q5_1_m64_w4, HRX_FMT_Q5_1, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_q5_k_m64_w4, HRX_FMT_Q5_K, 64, 4, true)
HRX_PREFILL_MMID_SWIGLU(hrx_prefill_mmid_swiglu_q5_k_m64_w4, HRX_FMT_Q5_K, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_iq4_nl_m64_w4, HRX_FMT_IQ4_NL, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_iq3_s_m64_w4, HRX_FMT_IQ3_S, 64, 4, true)
HRX_PREFILL_MMID_SWIGLU(hrx_prefill_mmid_swiglu_iq3_s_m64_w4, HRX_FMT_IQ3_S, 64, 4, true)
// 128-row tiles: one 16-row weight fragment per wave (16 * waves weight rows), K chunks of 128
HRX_PREFILL_MMID(hrx_prefill_mmid_mxfp4_m128_w8, HRX_FMT_MXFP4, 128, 8, true, 1, 128)
HRX_PREFILL_MMID(hrx_prefill_mmid_nvfp4_m128_w8, HRX_FMT_NVFP4, 128, 8, true, 1, 128)
HRX_PREFILL_MM(hrx_prefill_mm_nvfp4_m64_w4, HRX_FMT_NVFP4, 64, 4, true)
HRX_PREFILL_MMID(hrx_prefill_mmid_q2_0_m64_w4, HRX_FMT_Q2_0, 64, 4, true)
HRX_PREFILL_BMM(hrx_prefill_bmm_q8_0_m64_w4, HRX_FMT_Q8_0, 64, 4, true)
HRX_PREFILL_MM(hrx_prefill_mm_q8_0_m64_w4, HRX_FMT_Q8_0, 64, 4, true)
