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

// 2..16-token K-quant / IQ4 / Q8_0 projections for speculative-verify batches (MTP, DFlash and other draft
// models), HRX backend. Two builds of the same body: up to 8 tokens (kqt_*) and 9..16 tokens (kqt_*_t16, e.g.
// MTP with --spec-draft-n-max 8..15); they differ only in the length of the per-token accumulator arrays and in
// how the token loop issues its loads.
//
//   mm:     out[t][r] = W[r] . x[t] (+ addend[t][r])                       r in [0, N), t in [0, T)
//   swiglu: out[t][r] = silu(Wg[r] . x[t]) * (Wu[r] . x[t])
//
// Weights: unmodified GGUF rows, one of Q4_K (144 B per 256 values), Q5_K (176 B), Q6_K (210 B, 2-byte
// aligned), IQ4_XS (136 B), IQ4_NL (8 blocks of 18 B per 256 values), Q3_K (110 B, 2-byte aligned), Q8_0 (8 blocks
// of 34 B per 256 values, plain projection only), NVFP4 (4 super blocks of 36 B = 144 B), Q2_0 (4 blocks of 18 B = 72 B, 2-byte aligned). Gate and up may
// differ; NVFP4 and Q2_0 pair only with themselves. Ternary 2-bit rows, also only self-paired: t2 is the format-90
// copy ggml-hrx makes of an exact-ternary Q4_0 file at upload (68 B per 256 values: d0, d1 for the two 128-value
// groups, then 64 code bytes, value i at bits 2 (i % 4) of code byte i / 4), pq2 the PrismML PQ2_0 GGUF rows as they
// are (two 34-byte blocks d, qs[32] per 256 values, the same code bytes); both decode as Q2_0 does, value code - 1.
// Activation: T rows of block_q8_1_x4 (per 128 values: halves d0 s0 d1 s1 d2 s2 d3 s3, then 128 int8),
// the layout ggml-hrx's quantize_q8_1_x4 / rmsnorm_binary_q8_1_x4 write; row t starts at t * K/128 * 144.
// The Q4_K/Q5_K min term reads s = d * sum(q), which the producer narrows to f16: a 32-value block whose sum
// passes 65504 (activations of ~2.9e3 and up) stores inf, and the result was NaN (engine #2293, MUL_MAT
// magnitude=91000 at 8 tokens). The token loop (kq_tokens) uses s as before and only notes a non-finite one; a wave
// that met one stores nothing and runs the loop again with every s formed from the int8 values (d * sum(q): an
// integer sum, then d in f32). The 9..16-token WMMA swiglu bodies switch the same way per 32-value block, over the
// wave (a uniform branch; the WMMA needs every lane). A finite activation range therefore computes exactly what it
// did, at the cost of one class test per s.
//
// Each weight block is read and unpacked to int8 code words once per lane and then dotted (v_dot4) with
// every token's activation: the weight stream, which bounds decode, is read once for all T tokens. The
// Loom kernels this replaces (kquant_*_decode_tokens_f32) dequantize to f32 and take one FMA per weight and
// token; a 4-token verify step cost 1.46x a one-token step on Qwen3.8-27B (HRX dispatch profile
// 2026-10-21: 121.5 ms against 84.4 ms of device time).
//
// Lane mapping: eight lanes share one 256-value block, so a wave covers four consecutive blocks per step.
// A lane owns two 16-value segments of the block ("lo" and "hi"), each with one weight scale:
//   Q4_K/Q5_K  j = s/2, p = s%2: values 64j+16p (low nibbles) and 64j+32+16p (high nibbles); each segment
//              is half of a 32-value sub-block, so the lane takes half of that sub-block's min term
//   Q6_K       n = s/4, q = (s/2)%2, h = s%2: values 128n+32q+16h (low nibbles, qh bits 2q) and
//              128n+32q+64+16h (high nibbles, qh bits 2q+4): one 16-byte ql read serves both
//   IQ4_XS/NL  sub-block s: values 32s (low nibbles) and 32s+16 (high nibbles)
//   Q8_0       block s (32 values): values 32s..32s+15 and 32s+16..32s+31, one scale
//   NVFP4      lane s owns groups 2(s%2), 2(s%2)+1 of super block s/2: values 32s (low nibbles of 8 bytes) and
//              32s+16 (high nibbles of the same 8 bytes), each with its own UE4M3 group scale
//   Q2_0       lane s owns half s%2 of block s/2: values 32s..32s+15 (code bytes 0..3) and 32s+16..32s+31
//              (bytes 4..7), one f16 scale, value code - 1
//   t2 / pq2   values 32s..32s+15 and 32s+16..32s+31 (code bytes 8s..8s+7 of the block's codes), the f16 scale of
//              128-value group s/4, value code - 1
//   Q3_K       h = s/4, k = (s/2)%2, p = s%2: values 128h+64k+16p (qs bits 4k, hmask bit 4h+2k) and
//              128h+64k+32+16p (qs bits 4k+2, hmask bit 4h+2k+1)
// Both segments of a lane lie in the same 128-value activation group.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include <type_traits>
#include <utility>

#include "kqt_geometry.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include "nvfp4_decode.h"
#include "q2_0_decode.h"

#ifndef KQT_TERN_TG
#define KQT_TERN_TG 4
#endif
#ifndef KQT_TERN_U4
#define KQT_TERN_U4 1
#endif
#ifndef KQT_TERN_U8
#define KQT_TERN_U8 1
#endif

#ifndef KQT16_TOKEN_GROUP
#define KQT16_TOKEN_GROUP 4
#endif

namespace {

constexpr int      kQ4K       = 0;
constexpr int      kQ5K       = 1;
constexpr int      kQ6K       = 2;
constexpr int      kIQ4XS     = 3;
constexpr int      kIQ4NL     = 4;
constexpr int      kQ3K       = 5;
constexpr int      kQ80       = 6;
constexpr int      kNVFP4     = 7;
constexpr int      kQ2_0      = 8;
constexpr int      kT2        = 9;   // format 90: packed exact-ternary Q4_0 (ggml-hrx dispatch/ternary-q4-0.h)
constexpr int      kPQ2       = 10;  // PrismML PQ2_0 (ggml type 142), two 34-byte blocks per 256 values
constexpr int      kIQ1S      = 11;  // IQ1_S (engine#2832): 50-byte block, grid + 1-bit delta per 32 values

template <int F> constexpr uint32_t block_bytes() {
    return F == kQ4K ? 144u : F == kQ5K ? 176u : F == kQ6K ? 210u : F == kIQ4XS ? 136u : F == kQ3K ? 110u :
           F == kQ80 ? 272u : F == kQ2_0 ? 72u : F == kT2 || F == kPQ2 ? 68u : F == kIQ1S ? 50u :
           144u;  // NVFP4: four 36-byte super blocks
}

template <int F> constexpr bool is_ternary() {
    return F == kT2 || F == kPQ2;
}

#include "iq1s_grid.inc"   // ggml's iq1s_grid, 2048 x 8 signed bytes (generated, see tools/gen-iq1s-grid.py)

template <int F> constexpr bool is_signed() {
    return F == kQ6K || F == kIQ4XS || F == kIQ4NL || F == kQ3K || F == kQ80 || F == kNVFP4 || F == kQ2_0 || F == kT2 ||
           F == kPQ2 || F == kIQ1S;
}

__device__ __forceinline__ float half_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// 9..16-token epilogue only: v from lane (lane ^ M) of the wave, via DPP (M < 16, row_xmask) or
// v_permlanex16 (M = 16). Same values as __shfl_xor(v, M, 32), without the LDS round trip.
template <int M> __device__ __forceinline__ float t16_xor(float v) {
    const int x = __builtin_bit_cast(int, v);
    int       y;
    if constexpr (M == 16) {
        y = __builtin_amdgcn_permlanex16(x, x, 0x76543210u, 0xFEDCBA98u, false, false);
    } else {
        y = __builtin_amdgcn_update_dpp(x, x, 0x160 | M, 0xF, 0xF, false);
    }
    return __builtin_bit_cast(float, y);
}

// 9..16-token epilogue only: transposed butterfly over the wave. x[0..N) are N independent per-lane partial
// sums. A stage with lane mask M that has more than G live values keeps the lower half on lanes with bit M
// clear and the upper half on lanes with bit M set, adding the partner lane's copy of the same half, so the
// live count halves (base records which half was kept); with G or fewer live values a stage is a plain xor
// all-reduce (owner then drops the lanes with bit M set, which hold duplicates). After the five stages
// x[0..n) hold the complete wave sums of the values base .. base + n - 1. The order of the adds is fixed.
template <int N, int G, int M>
__device__ __forceinline__ void t16_bfly(float * x, uint32_t lane, uint32_t & base, bool & owner) {
    if constexpr (M > 0) {
        if constexpr (N > G) {
            constexpr int H  = N / 2;
            const bool    hi = (lane & (uint32_t) M) != 0u;
#pragma unroll
            for (int k = 0; k < H; ++k) {
                const float keep = hi ? x[k + H] : x[k];
                const float send = hi ? x[k] : x[k + H];
                x[k]             = keep + t16_xor<M>(send);
            }
            base += hi ? (uint32_t) H : 0u;
            t16_bfly<H, G, M / 2>(x, lane, base, owner);
        } else {
#pragma unroll
            for (int k = 0; k < N; ++k) {
                x[k] += t16_xor<M>(x[k]);
            }
            owner = owner && (lane & (uint32_t) M) == 0u;
            t16_bfly<N, G, M / 2>(x, lane, base, owner);
        }
    }
}

template <int N, int G, int M> constexpr int t16_bfly_live() {
    if constexpr (M == 0) {
        return N;
    } else if constexpr (N > G) {
        return t16_bfly_live<N / 2, G, M / 2>();
    } else {
        return t16_bfly_live<N, G, M / 2>();
    }
}

// Ternary-only epilogue (kT2 / kPQ2): a multi-value reduce-scatter over the wave instead of one wave_sum per
// output. Step M (16, 8, 4, 2, 1) pairs lane L with lane L ^ M exactly like wave_sum does, and every value is
// still summed as self + partner, so each output is the same float tree as wave_sum(acc) (bit-identical).
// While a lane holds more than one item it sends half of them and keeps the other half (by bit M of its lane
// id); once one item is left the remaining steps are plain all-reduce steps. Cross-lane moves use
// v_permlanex16 (M = 16) and DPP (row_xmask 8/4, quad_perm 2/1), no LDS round trip.
template <uint32_t M> __device__ __forceinline__ float tern_xor(float v) {
    const int x = __builtin_bit_cast(int, v);
    int       y;
    if constexpr (M == 16u) {
        y = (int) __builtin_amdgcn_permlanex16((unsigned) x, (unsigned) x, 0x76543210u, 0xFEDCBA98u, false, false);
    } else if constexpr (M == 8u) {
        y = __builtin_amdgcn_update_dpp(0, x, 0x168, 0xF, 0xF, false);  // row_xmask:8
    } else if constexpr (M == 4u) {
        y = __builtin_amdgcn_update_dpp(0, x, 0x164, 0xF, 0xF, false);  // row_xmask:4
    } else if constexpr (M == 2u) {
        y = __builtin_amdgcn_update_dpp(0, x, 0x4E, 0xF, 0xF, false);   // quad_perm:[2,3,0,1]
    } else {
        y = __builtin_amdgcn_update_dpp(0, x, 0xB1, 0xF, 0xF, false);   // quad_perm:[1,0,3,2]
    }
    return __builtin_bit_cast(float, y);
}

// v[0..NI) items of G floats each; after the call item (lane >> (5 - S)) * R + i (S = min(log2 NI, 5),
// R = NI >> S, i < R) is complete in v[i] on every lane of its group of 2^(5-S) lanes.
template <uint32_t M, int NI, int G, int CAP>
__device__ __forceinline__ void tern_reduce_scatter(float (&v)[CAP][G], uint32_t lane) {
    if constexpr (NI > 1) {
        constexpr int H  = NI / 2;
        const bool    hi = (lane & M) != 0u;
#pragma unroll
        for (int i = 0; i < H; ++i) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                const float keep = hi ? v[i + H][g] : v[i][g];
                const float send = hi ? v[i][g] : v[i + H][g];
                v[i][g]          = keep + tern_xor<M>(send);
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            v[0][g] = v[0][g] + tern_xor<M>(v[0][g]);
        }
    }
    if constexpr (M > 1u) {
        tern_reduce_scatter<M / 2u, (NI > 1 ? NI / 2 : 1), G, CAP>(v, lane);
    }
}

template <int NI> constexpr int tern_splits() {
    int s = 0;
    while ((1 << s) < NI && s < 5) {
        ++s;
    }
    return s;
}

// Item it = t * RPW + r of a ternary wave (token t, row r): reduce NI items and store the ones with t < T.
template <int NI, int G, int RPW, int CAP>
__device__ __forceinline__ void tern_epilogue(float (&v)[CAP][G], uint32_t lane, uint32_t row0, uint32_t N,
                                              uint32_t T, const float * __restrict__ addend,
                                              float * __restrict__ out, uint32_t has_add) {
    tern_reduce_scatter<16u, NI, G, CAP>(v, lane);
    constexpr int S = tern_splits<NI>();
    constexpr int R = NI >> S;
    if ((lane & ((1u << (5 - S)) - 1u)) == 0u) {
#pragma unroll
        for (int i = 0; i < R; ++i) {
            const uint32_t it = (lane >> (5 - S)) * (uint32_t) R + (uint32_t) i;
            const uint32_t t  = it / (uint32_t) RPW;
            const uint32_t r  = it % (uint32_t) RPW;
            if (t < T) {
                const size_t idx = (size_t) t * N + row0 + r;
                const float  x   = v[i][0];
                if constexpr (G == 2) {
                    out[idx] = x / (1.0f + __expf(-x)) * v[i][1];
                } else {
                    out[idx] = has_add ? x + addend[idx] : x;
                }
            }
        }
    }
}
// 8 bytes at a 2-byte aligned address (Q6_K, IQ4_NL). gfx1151 under KFD runs with unaligned access on;
// kq_dot.h measured direct loads there equal to the aligned path.
__device__ __forceinline__ uint2 load8(const uint8_t * p) {
    return *(const uint2 *) p;
}

__device__ __forceinline__ uint4 load16_a2(const uint8_t * p) {
    const uint2 a = load8(p), b = load8(p + 8);
    return make_uint4(a.x, a.y, b.x, b.y);
}

// IQ4_NL / IQ4_XS code book (ggml kvalues_iq4nl) as signed bytes, four per word.
constexpr uint32_t kIQ4T0 = 0xBFAD9881u;  // -127 -104  -83  -65
constexpr uint32_t kIQ4T1 = 0xF6EADDCFu;  //  -49  -35  -22  -10
constexpr uint32_t kIQ4T2 = 0x26190D01u;  //    1   13   25   38
constexpr uint32_t kIQ4T3 = 0x71594535u;  //   53   69   89  113

// Four 4-bit indices (one per byte) to four code-book bytes: v_perm picks within each half of the table,
// bit 3 of the index picks the half.
__device__ __forceinline__ uint32_t iq4_lookup(uint32_t idx) {
    const uint32_t sel  = idx & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(kIQ4T1, kIQ4T0, sel);
    const uint32_t hi   = __builtin_amdgcn_perm(kIQ4T3, kIQ4T2, sel);
    const uint32_t mask = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (hi & mask) | (lo & ~mask);
}

// Q6_K codes (0..63) to signed bytes (code - 32), four per word.
__device__ __forceinline__ uint32_t q6_signed(uint32_t lo4, uint32_t hi2) {
    const uint32_t raw = lo4 | (hi2 << 4);
    return (raw ^ 0x20202020u) | (((~raw) & 0x20202020u) * 6u);
}

// Q3_K codes (0..7, the low two bits from qs and the third from hmask) to signed bytes (code - 4).
__device__ __forceinline__ uint32_t q3_signed(uint32_t u) {
    return (u ^ 0x04040404u) | (((~u) & 0x04040404u) * 0x3Eu);
}

// Q4_K / Q5_K scale and min of sub-block `sb` (0..7) from the 12 packed bytes (s0..s2).
__device__ __forceinline__ void kq_scale_min(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t sb, float & sc,
                                             float & m) {
    const uint32_t sh = 8u * (sb & 3u);
    if (sb < 4u) {
        sc = (float) ((s0 >> sh) & 63u);
        m  = (float) ((s1 >> sh) & 63u);
    } else {
        sc = (float) (((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4));
        m  = (float) (((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4));
    }
}

// Branchless copy of kq_scale_min (the same values): the lane-varying sb < 4 test as a select, so that no
// divergent branch splits a block step (the batched Q4_K path keeps its loads in one basic block).
__device__ __forceinline__ void kq_scale_min_sel(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t sb, float & sc,
                                                 float & m) {
    const uint32_t sh  = 8u * (sb & 3u);
    const uint32_t sc0 = (s0 >> sh) & 63u;
    const uint32_t m0  = (s1 >> sh) & 63u;
    const uint32_t sc1 = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4);
    const uint32_t m1  = ((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4);
    sc                 = (float) (sb < 4u ? sc0 : sc1);
    m                  = (float) (sb < 4u ? m0 : m1);
}

// The raw bytes one lane reads from one weight block.
struct Raw {
    uint4 a;  // Q4_K/Q5_K: header (d, dmin, scales); Q6_K: ql; IQ4_XS: x = d | scales_h, y = scales_l; IQ4_NL: x = d
    uint4 b;  // codes (Q4_K/Q5_K/IQ4), qh (Q6_K)
    uint4 c;  // Q5_K: qh; Q6_K: x = d, y = sc_lo, z = sc_hi
};

// The lane's two unpacked segments.
struct Lane {
    uint32_t lo[4], hi[4];
    float    slo, shi;  // weight scale of each segment (d * sub-block scale)
    float    mlo, mhi;  // dmin * sub-block min (Q4_K/Q5_K only)
};

template <int F> __device__ __forceinline__ Raw load_raw(const uint8_t * blk, uint32_t s) {
    Raw r = {};
    if constexpr (F == kQ4K) {
        r.a = *(const uint4 *) blk;
        r.b = *(const uint4 *) (blk + 16u + 32u * (s >> 1) + 16u * (s & 1u));
    } else if constexpr (F == kQ5K) {
        r.a = *(const uint4 *) blk;
        r.b = *(const uint4 *) (blk + 48u + 32u * (s >> 1) + 16u * (s & 1u));
        r.c = *(const uint4 *) (blk + 16u + 16u * (s & 1u));
    } else if constexpr (F == kQ6K) {
        const uint32_t n = s >> 2, q = (s >> 1) & 1u, h = s & 1u;
        r.a              = load16_a2(blk + 64u * n + 32u * q + 16u * h);
        r.b              = load16_a2(blk + 128u + 32u * n + 16u * h);
        r.c.x            = *(const uint16_t *) (blk + 208u);
        r.c.y            = (uint32_t) (int32_t) * (const int8_t *) (blk + 192u + 8u * n + 2u * q + h);
        r.c.z            = (uint32_t) (int32_t) * (const int8_t *) (blk + 192u + 8u * n + 2u * q + h + 4u);
    } else if constexpr (F == kQ3K) {
        // 110-byte blocks (2-byte aligned): hmask[32], qs[64], scales[12], d
        const uint32_t h = s >> 2, jj = (s >> 1) & 1u, lh = s & 1u, grp = 2u * h + jj;
        r.a              = load16_a2(blk + 16u * lh);
        r.b              = load16_a2(blk + 32u + 32u * h + 16u * lh);
        r.c.x            = *(const uint16_t *) (blk + 108u);
        const uint8_t * sc = blk + 96u;
        r.c.y = (uint32_t) sc[4u * (grp & 1u) + lh] | ((uint32_t) sc[4u * (grp & 1u) + lh + 2u] << 8) |
                ((uint32_t) sc[8u + lh] << 16) | ((uint32_t) sc[10u + lh] << 24);
    } else if constexpr (F == kQ80) {
        // eight 34-byte blocks (2-byte aligned): d, then 32 int8
        const uint8_t * q8 = blk + 34u * s;
        r.a.x              = *(const uint16_t *) q8;
        r.b                = load16_a2(q8 + 2u);
        r.c                = load16_a2(q8 + 18u);
    } else if constexpr (F == kNVFP4) {
        // super block s/2 (36 B, 4-byte aligned): its two group scales plus the 16 code bytes of groups
        // 2(s%2) and 2(s%2)+1, contiguous. nvfp4_decode.h holds the layout.
        Nvfp4Raw v;
        nvfp4_load_unit(blk + 36u * (s >> 1), s & 1u, v);
        r.a.x = v.d;
        r.b   = v.q;
    } else if constexpr (F == kT2) {
        // d0, d1, then the code bytes (68-byte blocks: 4-byte aligned)
        r.a.x         = *(const uint16_t *) (blk + 2u * (s >> 2));
        const uint2 q = *(const uint2 *) (blk + 4u + 8u * s);
        r.b.x         = q.x;
        r.b.y         = q.y;
    } else if constexpr (F == kPQ2) {
        // block s/4 of the pair (34 B, 2-byte aligned): f16 d, then qs
        const uint8_t * pb = blk + 34u * (s >> 2);
        r.a.x              = *(const uint16_t *) pb;
        const uint2 q      = load8(pb + 2u + 8u * (s & 3u));
        r.b.x              = q.x;
        r.b.y              = q.y;
    } else if constexpr (F == kQ2_0) {
        // block s/2 (18 B, 2-byte aligned): f16 d, then the 8 code bytes of half s%2 (values 32s..32s+31)
        const uint8_t * b = blk + 18u * (s >> 1);
        r.a.x             = *(const uint16_t *) b;
        const uint2 q     = load8(b + 2u + 8u * (s & 1u));
        r.b.x             = q.x;
        r.b.y             = q.y;
    } else if constexpr (F == kIQ1S) {
        // 50-byte block (f16 d, qs[32], qh[16]) holds 256 values in eight 32-value groups; group s is d, the four
        // qs bytes of that group and its little-endian qh halfword. 50 is even, so every group load is 2-byte aligned.
        const uint8_t * b = blk + 50u * (s >> 3);
        r.a.x             = *(const uint16_t *) b;
        r.b.x             = *(const uint32_t *) (b + 2u + 4u * (s & 7u));
        r.b.y             = *(const uint16_t *) (b + 34u + 2u * (s & 7u));
    } else if constexpr (F == kIQ4XS) {
        const uint2 hdr = *(const uint2 *) blk;
        r.a.x           = hdr.x;
        r.a.y           = hdr.y;
        r.b             = *(const uint4 *) (blk + 8u + 16u * s);
    } else {
        const uint8_t * nl = blk + 18u * s;
        r.a.x              = *(const uint16_t *) nl;
        r.b                = load16_a2(nl + 2u);
    }
    return r;
}

template <int F, bool SEL = false> __device__ __forceinline__ Lane unpack(const Raw & r, uint32_t s) {
    Lane           l;
    const uint32_t q[4] = { r.b.x, r.b.y, r.b.z, r.b.w };
    if constexpr (F == kIQ1S) {
        // One 32-value group: four grid lookups of eight values. dl and the +-0.125 delta are the group's, so both
        // segments share the scale and the lane carries the delta for lane_dot's second (integer-sum) term.
        const uint32_t h     = r.b.y;
        const float    dl    = half_lo(r.a.x) * (float) (2u * ((h >> 12) & 7u) + 1u);
        const float    delta = (h & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t index = ((r.b.x >> (8u * g)) & 0xFFu) | (((h >> (3u * g)) & 7u) << 8);
            const uint64_t grid  = kIQ1SGrid[index];          // eight signed bytes: values 8g .. 8g + 7
            const uint32_t w0    = (uint32_t) grid, w1 = (uint32_t) (grid >> 32);
            if (g < 2) {
                l.lo[2 * g + 0] = w0;
                l.lo[2 * g + 1] = w1;
            } else {
                l.hi[2 * (g - 2) + 0] = w0;
                l.hi[2 * (g - 2) + 1] = w1;
            }
        }
        l.slo = l.shi = dl;
        l.mlo = l.mhi = delta;
    } else if constexpr (F == kQ4K || F == kQ5K) {
        const uint32_t j     = s >> 1;
        const uint32_t qh[4] = { r.c.x, r.c.y, r.c.z, r.c.w };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q[w] & 0x0F0F0F0Fu;
            l.hi[w] = (q[w] >> 4) & 0x0F0F0F0Fu;
            if constexpr (F == kQ5K) {
                l.lo[w] |= ((qh[w] >> (2u * j)) & 0x01010101u) << 4;
                l.hi[w] |= ((qh[w] >> (2u * j + 1u)) & 0x01010101u) << 4;
            }
        }
        float sc_lo, m_lo, sc_hi, m_hi;
        if constexpr (SEL) {
            kq_scale_min_sel(r.a.y, r.a.z, r.a.w, 2u * j, sc_lo, m_lo);
            kq_scale_min_sel(r.a.y, r.a.z, r.a.w, 2u * j + 1u, sc_hi, m_hi);
        } else {
            kq_scale_min(r.a.y, r.a.z, r.a.w, 2u * j, sc_lo, m_lo);
            kq_scale_min(r.a.y, r.a.z, r.a.w, 2u * j + 1u, sc_hi, m_hi);
        }
        const float d    = half_lo(r.a.x);
        const float dmin = half_hi(r.a.x);
        l.slo            = d * sc_lo;
        l.shi            = d * sc_hi;
        l.mlo            = dmin * m_lo;
        l.mhi            = dmin * m_hi;
    } else if constexpr (F == kQ6K) {
        const uint32_t qq    = (s >> 1) & 1u;
        const uint32_t ql[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q6_signed(ql[w] & 0x0F0F0F0Fu, (q[w] >> (2u * qq)) & 0x03030303u);
            l.hi[w] = q6_signed((ql[w] >> 4) & 0x0F0F0F0Fu, (q[w] >> (2u * qq + 4u)) & 0x03030303u);
        }
        const float d = half_lo(r.c.x);
        l.slo         = d * (float) (int32_t) r.c.y;
        l.shi         = d * (float) (int32_t) r.c.z;
        l.mlo = l.mhi = 0.0f;
    } else if constexpr (F == kQ3K) {
        // lane s: half h = s/4, sub-block pair j = 2jj, 2jj+1 (jj = (s/2)%2), positions l = 16lh .. 16lh+15
        const uint32_t h = s >> 2, jj = (s >> 1) & 1u, grp = 2u * h + jj;
        const uint32_t hm[4] = { r.a.x, r.a.y, r.a.z, r.a.w };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q3_signed(((q[w] >> (4u * jj)) & 0x03030303u) | (((hm[w] >> (4u * h + 2u * jj)) & 0x01010101u) << 2));
            l.hi[w] = q3_signed(((q[w] >> (4u * jj + 2u)) & 0x03030303u) |
                                (((hm[w] >> (4u * h + 2u * jj + 1u)) & 0x01010101u) << 2));
        }
        // 6-bit scales of sub-blocks 8h + 4jj + lh (lo) and + 2 (hi): low four bits from byte 4(grp%2) + k,
        // nibble grp/2; high two bits from byte 8 + k, bits 2grp
        const uint32_t nib = 4u * (grp >> 1), hsh = 2u * grp;
        const int32_t  sc_lo = (int32_t) ((((r.c.y >> nib) & 15u) | (((r.c.y >> (16u + hsh)) & 3u) << 4))) - 32;
        const int32_t  sc_hi = (int32_t) ((((r.c.y >> (8u + nib)) & 15u) | (((r.c.y >> (24u + hsh)) & 3u) << 4))) - 32;
        const float    d     = half_lo(r.c.x);
        l.slo                = d * (float) sc_lo;
        l.shi                = d * (float) sc_hi;
        l.mlo = l.mhi = 0.0f;
    } else if constexpr (F == kQ80) {
        const uint32_t h[4] = { r.c.x, r.c.y, r.c.z, r.c.w };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q[w];
            l.hi[w] = h[w];
        }
        l.slo = l.shi = half_lo(r.a.x);
        l.mlo = l.mhi = 0.0f;
    } else if constexpr (F == kNVFP4) {
        // one 8-byte group is 16 values: elements 0..7 are the low nibbles in order, 8..15 the high nibbles
#pragma unroll
        for (int w = 0; w < 2; ++w) {
            l.lo[w]     = nvfp4_code_bytes(q[w]);
            l.lo[2 + w] = nvfp4_code_bytes((q[w] >> 4) & 0x0F0F0F0Fu);
            l.hi[w]     = nvfp4_code_bytes(q[2 + w]);
            l.hi[2 + w] = nvfp4_code_bytes((q[2 + w] >> 4) & 0x0F0F0F0Fu);
        }
        // one UE4M3 group scale per segment, d[2u] and d[2u + 1] of the super block
        const uint32_t u = s & 1u;
        l.slo = ue4m3_scale((r.a.x >> (16u * u)) & 0xFFu);
        l.shi = ue4m3_scale((r.a.x >> (16u * u + 8u)) & 0xFFu);
        l.mlo = l.mhi = 0.0f;
    } else if constexpr (F == kT2 || F == kPQ2) {
        // ternary rows: the same values as the Q2_0 decode below, fewer VALU (q2_0_decode.h tq2_decode16)
        tq2_decode16(r.b.x, l.lo);
        tq2_decode16(r.b.y, l.hi);
        l.slo = l.shi = half_lo(r.a.x);
        l.mlo = l.mhi = 0.0f;
    } else if constexpr (F == kQ2_0) {
        // code byte w of a segment holds its elements 4w..4w+3; values code - 1 (-1..2), one f16 scale per block
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q2_0_signed_byte(r.b.x, w);
            l.hi[w] = q2_0_signed_byte(r.b.y, w);
        }
        l.slo = l.shi = half_lo(r.a.x);
        l.mlo = l.mhi = 0.0f;
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = iq4_lookup(q[w] & 0x0F0F0F0Fu);
            l.hi[w] = iq4_lookup((q[w] >> 4) & 0x0F0F0F0Fu);
        }
        float dl;
        if constexpr (F == kIQ4XS) {
            const uint32_t sh = r.a.x >> 16;                          // scales_h
            const uint32_t sl = (r.a.y >> (8u * (s >> 1))) & 0xFFu;  // scales_l[s / 2]
            const int32_t  ls = (int32_t) (((sl >> (4u * (s & 1u))) & 15u) | (((sh >> (2u * s)) & 3u) << 4));
            dl                = half_lo(r.a.x) * (float) (ls - 32);
        } else {
            dl = half_lo(r.a.x);
        }
        l.slo = l.shi = dl;
        l.mlo = l.mhi = 0.0f;
    }
    return l;
}

// Value offset of the lane's lo segment inside its 256-value block (the hi segment is in the same
// 128-value activation group).
template <int F> __device__ __forceinline__ uint32_t seg_lo(uint32_t s) {
    if constexpr (F == kQ4K || F == kQ5K) {
        return 64u * (s >> 1) + 16u * (s & 1u);
    } else if constexpr (F == kQ6K) {
        return 128u * (s >> 2) + 32u * ((s >> 1) & 1u) + 16u * (s & 1u);
    } else if constexpr (F == kQ3K) {
        return 128u * (s >> 2) + 64u * ((s >> 1) & 1u) + 16u * (s & 1u);
    } else {
        return 32u * s;
    }
}

template <int F> __device__ __forceinline__ uint32_t seg_hi(uint32_t s) {
    if constexpr (F == kQ4K || F == kQ5K) {
        return seg_lo<F>(s) + 32u;
    } else if constexpr (F == kQ6K) {
        return seg_lo<F>(s) + 64u;
    } else if constexpr (F == kQ3K) {
        return seg_lo<F>(s) + 32u;
    } else {
        return seg_lo<F>(s) + 16u;
    }
}

// Formats with the same lane-to-segment map (gate and up then share one activation load).
template <int F> constexpr int seg_class() {
    return F == kQ4K || F == kQ5K ? 0 : F == kQ6K ? 1 : F == kQ3K ? 3 : 2;
}

#ifndef KQT_Q4K_PIPE
#define KQT_Q4K_PIPE(G) ((G) == 1)
#endif
// the pipelined loop unrolled by two (buffers swapped, no copy): mm yes; swiglu no (130+ VGPRs, 10 waves)
#ifndef KQT_Q4K_UNROLL2
#define KQT_Q4K_UNROLL2(G) ((G) == 1)
#endif
#ifndef KQT_Q4K_DS64
#define KQT_Q4K_DS64(G) ((G) == 2)
#endif
#ifndef KQT_Q4K_PBAR
#define KQT_Q4K_PBAR 1
#endif
#ifndef KQT_Q4K_BAR
#define KQT_Q4K_BAR 1
#endif

// One token's activation for one lane and one block.
struct Act {
    uint4    lo, hi;
    uint32_t ds_lo, ds_hi;  // (d, s) halves of the q8_1 block holding each segment
};

__device__ __forceinline__ Act load_act(const uint8_t * grp, uint32_t vlo, uint32_t vhi) {
    Act a;
    a.lo    = *(const uint4 *) (grp + 16u + vlo);
    a.hi    = *(const uint4 *) (grp + 16u + vhi);
    a.ds_lo = *(const uint32_t *) (grp + 4u * (vlo >> 5));
    a.ds_hi = *(const uint32_t *) (grp + 4u * (vhi >> 5));
    return a;
}

// 9..16-token copy of load_act: raw buffer loads with the token row offset in soffset (an SGPR) and the lane's
// offset in voffset, so a token's loads take no per-token 64-bit address VALU.
__device__ __forceinline__ Act load_act_t16(__amdgpu_buffer_rsrc_t rsrc, uint32_t row, uint32_t off, uint32_t vlo,
                                            uint32_t vhi) {
    Act            a;
    const auto     lo = __builtin_amdgcn_raw_buffer_load_b128(rsrc, (int) (off + 16u + vlo), (int) row, 0);
    const auto     hi = __builtin_amdgcn_raw_buffer_load_b128(rsrc, (int) (off + 16u + vhi), (int) row, 0);
    a.lo    = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    a.hi    = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    a.ds_lo = __builtin_amdgcn_raw_buffer_load_b32(rsrc, (int) (off + 4u * (vlo >> 5)), (int) row, 0);
    a.ds_hi = __builtin_amdgcn_raw_buffer_load_b32(rsrc, (int) (off + 4u * (vhi >> 5)), (int) row, 0);
    return a;
}

// Q4_K/Q5_K copy of load_act_t16: the two segments' (d, s) words are adjacent (q8_1 blocks 2m and 2m + 1 of the
// 128-value group, m = (s / 2) % 2), so one 8-byte load fetches both.
__device__ __forceinline__ Act load_act_q4k(__amdgpu_buffer_rsrc_t rsrc, uint32_t row, uint32_t off, uint32_t vlo,
                                            uint32_t vhi) {
    Act        a;
    const auto lo = __builtin_amdgcn_raw_buffer_load_b128(rsrc, (int) (off + 16u + vlo), (int) row, 0);
    const auto hi = __builtin_amdgcn_raw_buffer_load_b128(rsrc, (int) (off + 16u + vhi), (int) row, 0);
    const auto ds = __builtin_amdgcn_raw_buffer_load_b64(rsrc, (int) (off + 4u * (vlo >> 5)), (int) row, 0);
    a.lo          = make_uint4(lo[0], lo[1], lo[2], lo[3]);
    a.hi          = make_uint4(hi[0], hi[1], hi[2], hi[3]);
    a.ds_lo       = ds[0];
    a.ds_hi       = ds[1];
    return a;
}

// Sum of the 16 int8 activation values of one segment (exact; |sum| <= 2032).
__device__ __forceinline__ int act_sum16(const uint32_t (&a)[4]) {
    int s = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        s = __builtin_amdgcn_sudot4(true, (int) a[w], false, 0x01010101, s, false);
    }
    return s;
}

// The min-term s of the two segments' q8_1 blocks. EXACT = false: the f16 s, and bad is set where one is not
// finite. EXACT = true: the s of a 32-value block formed from this segment's 16 int8 values, 2 * d * sum(q); the
// lane pair sharing the block covers its two halves, so the pair's halved min terms add to d * sum(q) of the block.
template <bool EXACT>
__device__ __forceinline__ void min_s(const Act & a, const uint32_t (&alo)[4], const uint32_t (&ahi)[4], float & s_lo,
                                      float & s_hi, bool & bad) {
    if constexpr (EXACT) {
        s_lo = 2.0f * half_lo(a.ds_lo) * (float) act_sum16(alo);
        s_hi = 2.0f * half_lo(a.ds_hi) * (float) act_sum16(ahi);
    } else {
        s_lo = half_hi(a.ds_lo);
        s_hi = half_hi(a.ds_hi);
        bad  = bad || !__builtin_isfinite(s_lo) || !__builtin_isfinite(s_hi);
    }
}

template <int F, bool EXACT = false> __device__ __forceinline__ float lane_dot(const Lane & l, const Act & a, bool & bad) {
    const uint32_t alo[4] = { a.lo.x, a.lo.y, a.lo.z, a.lo.w };
    const uint32_t ahi[4] = { a.hi.x, a.hi.y, a.hi.z, a.hi.w };
    if constexpr (F == kT2 || F == kPQ2) {
        // ternary rows: both segments lie in q8_1 sub-block s (ds_lo == ds_hi) and share the 128-value group
        // scale (slo == shi), so one exact integer sum over the 32 values and one scale product per token
        int i = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            i = __builtin_amdgcn_sudot4(true, (int) alo[w], true, (int) l.lo[w], i, false);
            i = __builtin_amdgcn_sudot4(true, (int) ahi[w], true, (int) l.hi[w], i, false);
        }
        return l.slo * half_lo(a.ds_lo) * (float) i;
    }
    if constexpr (F == kIQ1S) {
        // w = dl*(grid + delta): the grid part is the integer dot, the delta part is dl*delta*sum(q) and q8_1 already
        // stores d*sum(q) as the block's `s` half, so both terms are one fma each (no extra reduction).
        static_assert(!EXACT, "IQ1_S has no exact-activation path: the t16 variant is not instantiated for it");
        int i_lo = 0, i_hi = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            i_lo = __builtin_amdgcn_sudot4(true, (int) alo[w], true, (int) l.lo[w], i_lo, false);
            i_hi = __builtin_amdgcn_sudot4(true, (int) ahi[w], true, (int) l.hi[w], i_hi, false);
        }
        // The delta term needs the activation sum of THIS SEGMENT, not of the 32-value q8_1 block: `half_hi(a.ds_*)`
        // is d*sum over the whole block, so using it added the same delta contribution to both halves (measured on the
        // 27B: NMSE 0.0531 against the bench's own dequant reference). Sum the 16 values per segment instead, with the
        // dot instruction against a vector of ones - four more dots, no extra reduction.
        int s_lo = 0, s_hi = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            s_lo = __builtin_amdgcn_sudot4(true, (int) alo[w], false, 0x01010101, s_lo, false);
            s_hi = __builtin_amdgcn_sudot4(true, (int) ahi[w], false, 0x01010101, s_hi, false);
        }
        const float dl_lo = l.slo * half_lo(a.ds_lo);
        const float dl_hi = l.shi * half_lo(a.ds_hi);
        return dl_lo * ((float) i_lo + l.mlo * (float) s_lo) + dl_hi * ((float) i_hi + l.mhi * (float) s_hi);
    }
    int i_lo = 0, i_hi = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        i_lo = __builtin_amdgcn_sudot4(true, (int) alo[w], is_signed<F>(), (int) l.lo[w], i_lo, false);
        i_hi = __builtin_amdgcn_sudot4(true, (int) ahi[w], is_signed<F>(), (int) l.hi[w], i_hi, false);
    }
    float v = l.slo * half_lo(a.ds_lo) * (float) i_lo + l.shi * half_lo(a.ds_hi) * (float) i_hi;
    if constexpr (!is_signed<F>()) {
        // each lane holds half of a 32-value sub-block: half of its min term (s = d * sum(q) of the block)
        float s_lo, s_hi;
        min_s<EXACT>(a, alo, ahi, s_lo, s_hi, bad);
        v -= 0.5f * (l.mlo * s_lo + l.mhi * s_hi);
    }
    return v;
}

template <int F> __device__ __forceinline__ float lane_dot(const Lane & l, const Act & a) {
    bool bad = false;
    return lane_dot<F>(l, a, bad);
}

// 9..16-token copy of lane_dot: accumulates into acc as one fma chain. lane_t16 has already folded -0.5 into
// mlo/mhi. Formats whose two segments share one weight scale and one q8_1 block (IQ4_XS/NL, Q8_0, Q2_0) add
// the two integer dot products before the single conversion.
template <int F> constexpr bool t16_one_scale() {
    return F == kIQ4XS || F == kIQ4NL || F == kQ80 || F == kQ2_0 || F == kT2 || F == kPQ2;
}

template <int F> __device__ __forceinline__ Lane lane_t16(Lane l) {
    if constexpr (!is_signed<F>()) {
        l.mlo *= -0.5f;
        l.mhi *= -0.5f;
    }
    return l;
}

template <int F, bool EXACT>
__device__ __forceinline__ float lane_dot_t16(const Lane & l, const Act & a, float acc, bool & bad) {
    const uint32_t alo[4] = { a.lo.x, a.lo.y, a.lo.z, a.lo.w };
    const uint32_t ahi[4] = { a.hi.x, a.hi.y, a.hi.z, a.hi.w };
    if constexpr (t16_one_scale<F>()) {
        int i = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            i = __builtin_amdgcn_sudot4(true, (int) alo[w], is_signed<F>(), (int) l.lo[w], i, false);
        }
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            i = __builtin_amdgcn_sudot4(true, (int) ahi[w], is_signed<F>(), (int) l.hi[w], i, false);
        }
        return __builtin_fmaf(l.slo * half_lo(a.ds_lo), (float) i, acc);
    } else {
        int i_lo = 0, i_hi = 0;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            i_lo = __builtin_amdgcn_sudot4(true, (int) alo[w], is_signed<F>(), (int) l.lo[w], i_lo, false);
            i_hi = __builtin_amdgcn_sudot4(true, (int) ahi[w], is_signed<F>(), (int) l.hi[w], i_hi, false);
        }
        acc = __builtin_fmaf(l.slo * half_lo(a.ds_lo), (float) i_lo, acc);
        acc = __builtin_fmaf(l.shi * half_lo(a.ds_hi), (float) i_hi, acc);
        if constexpr (!is_signed<F>()) {
            float s_lo, s_hi;
            min_s<EXACT>(a, alo, ahi, s_lo, s_hi, bad);
            acc = __builtin_fmaf(l.mlo, s_lo, acc);
            acc = __builtin_fmaf(l.mhi, s_hi, acc);
        }
        return acc;
    }
}

// Ternary rows (t2 / pq2, self-paired), up to 8 tokens per wave: RPW rows starting at row0, tokens [0, T), results
// to out / addend. Same loop as the generic body's ternary branch, with the reduce-scatter epilogue.
template <int F, int UF, int G, int RPW, uint32_t TM>
__device__ __forceinline__ void kq_tern(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                        const uint8_t * __restrict__ w1, const float * __restrict__ addend,
                                        float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T,
                                        uint32_t has_add, uint32_t row0) {
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t s          = lane & 7u;
    const uint32_t nb         = K >> 8;
    const size_t   row_bytes0 = (size_t) nb * block_bytes<F>();
    const size_t   row_bytes1 = (size_t) nb * block_bytes<UF>();
    const size_t   act_row    = (size_t) (K >> 7) * 144u;
    const uint32_t vlo0 = seg_lo<F>(s), vhi0 = seg_hi<F>(s);

    const uint8_t * rows0 = w0 + (size_t) row0 * row_bytes0;
    const uint8_t * rows1 = w1 + (size_t) row0 * row_bytes1;

    float acc0[RPW][TM] = {};
    float acc1[RPW][TM] = {};
    {
    // Ternary rows (t2 / pq2, self-paired), up to 8 tokens. Per step: the first token group's activation is
    // requested first (a token past T reads the last token's activation; its sums are never stored), then
    // the next step's weight blocks (software prefetch, one step ahead: issued after the activation so that
    // the in-order vmcnt waits of this step's dots do not wait for them), then this step's codes are unpacked
    // and dotted. The body has no per-token branch. Each accumulator sums the blocks in
    // the same order as the generic loop below, so t2 and pq2 stay byte-identical.
    static_assert(seg_class<F>() == seg_class<UF>(), "ternary rows pair only with themselves");
    // blocks per lane per step of the ternary loop (independent of the launch geometry; the accumulators sum
    // the blocks in the same order whatever UT is)
    constexpr int UT = TM <= 4 ? KQT_TERN_U4 : KQT_TERN_U8;
    uint32_t b0 = lane >> 3;
    Raw      raw0[UT][RPW], raw1[UT][RPW];
    {
        const uint32_t bp = b0 < nb ? b0 : 0u;
#pragma unroll
        for (int k = 0; k < UT; ++k) {
            const uint32_t b = bp + 4u * k < nb ? bp + 4u * k : bp;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                raw0[k][r] = load_raw<F>(rows0 + r * row_bytes0 + (size_t) b * block_bytes<F>(), s);
                if constexpr (G == 2) {
                    raw1[k][r] = load_raw<UF>(rows1 + r * row_bytes1 + (size_t) b * block_bytes<UF>(), s);
                }
            }
        }
    }
    for (; b0 < nb; b0 += 4u * UT) {
        bool     valid[UT];
        uint32_t bs[UT];
        Raw      cur0[UT][RPW], cur1[UT][RPW];
#pragma unroll
        for (int k = 0; k < UT; ++k) {
            const uint32_t b = b0 + 4u * k;
            valid[k]         = k == 0 || b < nb;
            bs[k]            = valid[k] ? b : b0;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                cur0[k][r] = raw0[k][r];
                if constexpr (G == 2) {
                    cur1[k][r] = raw1[k][r];
                }
            }
        }
        // The same bytes load_act reads, addressed as a wave-uniform token row (SGPRs) plus one 32-bit lane
        // offset per load, so the token loop keeps no 64-bit VGPR address per token.
        uint32_t o_lo[UT], o_hi[UT], o_dlo[UT], o_dhi[UT];
#pragma unroll
        for (int k = 0; k < UT; ++k) {
            const uint32_t g = 2u * bs[k] * 144u + (vlo0 >> 7) * 144u;
            o_lo[k]          = g + 16u + (vlo0 & 127u);
            o_hi[k]          = g + 16u + (vhi0 & 127u);
            o_dlo[k]         = g + 4u * ((vlo0 & 127u) >> 5);
            o_dhi[k]         = g + 4u * ((vhi0 & 127u) >> 5);
        }
        // 8-token body: two groups of KQT_TERN_TG tokens, each group's loads issued before its dots (all 8
        // tokens in flight at once held 141 VGPRs, occupancy 10; groups of 4: 116, occupancy 12, faster)
        typedef const __attribute__((address_space(1))) uint8_t  g_u8;
        typedef const __attribute__((address_space(1))) uint4    g_u4;
        typedef const __attribute__((address_space(1))) uint32_t g_u32;
        constexpr uint32_t TG = TM > 4 ? KQT_TERN_TG : TM;
        Lane l0[UT][RPW], l1[UT][RPW];
#pragma unroll
        for (uint32_t g0 = 0; g0 < TM; g0 += TG) {
            Act a[TG][UT];
#pragma unroll
            for (uint32_t j = 0; j < TG; ++j) {
                const uint32_t  t     = g0 + j;
                const uint32_t  tt    = t < T ? t : T - 1u;
                // the token row is wave-uniform: readfirstlane pins it to SGPRs and keeps the optimizer from
                // reassociating it into the lane offsets (a 64-bit VGPR address per token)
                const uint64_t  pt    = (uint64_t) (uintptr_t) (act + (size_t) tt * act_row);
                const uint32_t  pt_lo = __builtin_amdgcn_readfirstlane((uint32_t) pt);
                const uint32_t  pt_hi = __builtin_amdgcn_readfirstlane((uint32_t) (pt >> 32));
                g_u8 * act_t = (g_u8 *) (((uint64_t) pt_hi << 32) | pt_lo);
#pragma unroll
                for (int k = 0; k < UT; ++k) {
                    a[j][k].lo    = *(g_u4 *) (act_t + o_lo[k]);
                    a[j][k].hi    = *(g_u4 *) (act_t + o_hi[k]);
                    a[j][k].ds_lo = *(g_u32 *) (act_t + o_dlo[k]);
                    a[j][k].ds_hi = *(g_u32 *) (act_t + o_dhi[k]);
                }
            }
            if (g0 == 0) {
                // next step's weights, one step ahead
                const uint32_t bn = b0 + 4u * UT;
#pragma unroll
                for (int k = 0; k < UT; ++k) {
                    const uint32_t b = bn + 4u * k < nb ? bn + 4u * k : b0;
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        raw0[k][r] = load_raw<F>(rows0 + r * row_bytes0 + (size_t) b * block_bytes<F>(), s);
                        if constexpr (G == 2) {
                            raw1[k][r] = load_raw<UF>(rows1 + r * row_bytes1 + (size_t) b * block_bytes<UF>(), s);
                        }
                    }
                }
            }
            if constexpr (TM > 4) {
                // keep the scheduler from sinking the group's loads back between its dot products (without
                // it the 8-token cases lose 4-17%); the 4-token body is faster left to the scheduler
                __builtin_amdgcn_sched_barrier(0);
            }
            if (g0 == 0) {
#pragma unroll
                for (int k = 0; k < UT; ++k) {
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        l0[k][r] = unpack<F>(cur0[k][r], s);
                        if constexpr (G == 2) {
                            l1[k][r] = unpack<UF>(cur1[k][r], s);
                        }
                    }
                }
            }
#pragma unroll
            for (uint32_t j = 0; j < TG; ++j) {
                const uint32_t t = g0 + j;
#pragma unroll
                for (int k = 0; k < UT; ++k) {
                    if (!valid[k]) {
                        continue;
                    }
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        acc0[r][t] += lane_dot<F>(l0[k][r], a[j][k]);
                    }
                    if constexpr (G == 2) {
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc1[r][t] += lane_dot<UF>(l1[k][r], a[j][k]);
                        }
                    }
                }
            }
        }
    }
    }

    {
        // reduce-scatter epilogue (DPP / permlanex16, no LDS round trip); every output is the same float tree
        // as wave_sum
        constexpr int NI = RPW * (int) TM;
        float         v[NI][G];
#pragma unroll
        for (uint32_t t = 0; t < TM; ++t) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                v[t * RPW + r][0] = acc0[r][t];
                if constexpr (G == 2) {
                    v[t * RPW + r][G - 1] = acc1[r][t];
                }
            }
        }
        if (T <= TM / 2u) {
            tern_epilogue<NI / 2, G, RPW, NI>(v, lane, row0, N, T, addend, out, has_add);
        } else {
            tern_epilogue<NI, G, RPW, NI>(v, lane, row0, N, T, addend, out, has_add);
        }
        return;
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (uint32_t t = 0; t < TM; ++t) {
            if (t >= T) {
                break;
            }
            const float  v   = wave_sum(acc0[r][t]);
            const size_t idx = (size_t) t * N + row0 + r;
            if constexpr (G == 2) {
                const float u = wave_sum(acc1[r][t]);
                if (lane == 0) {
                    out[idx] = v / (1.0f + __expf(-v)) * u;
                }
            } else if (lane == 0) {
                out[idx] = has_add ? v + addend[idx] : v;
            }
        }
    }
}

// ---- Ternary one-token body (T == 1) ----
// The same lane map and the same per-lane block order as kq_tern (lane s = lane % 8 of block lane / 8 + 4n at
// step n), one accumulator per row, so every row sums its blocks in the same order and t2 == pq2 stays
// byte-identical. The weight stream is a D-stage register ring: stage j holds step n's weight codes, scales and
// activation; loads for step n + D are issued right after step n is consumed, so D - 1 steps of loads stay in
// flight across every vmcnt wait (vmcnt counts in issue order, so the activation rides in the ring too).
#ifndef KQT_T1_DEPTH
#define KQT_T1_DEPTH 5
#endif
// keeps the scheduler from merging the ring's stages (it otherwise waits for every stage at vmcnt(0) and
// then issues all the next loads together)
#ifndef KQT_T1_FENCE
#define KQT_T1_FENCE() __builtin_amdgcn_sched_barrier(0)
#endif

template <class Fn, int... I> __device__ __forceinline__ void t1_static_for(std::integer_sequence<int, I...>, Fn && f) {
    (f(std::integral_constant<int, I>{}), ...);
}

// An undefined value of type V (no instruction: the register allocator may give it any register).
template <class V> __device__ __forceinline__ V t1_undef() {
    V v;
    return v;
}

// TQ2_T1_WIDE: one 12-byte weight load per row (codes + the scale lane's f16 scale, q2_0_decode.h) instead of
// an 8-byte code load plus a scale load.
#ifndef TQ2_T1_WIDE
#define TQ2_T1_WIDE 1
#endif

template <int G, int RPW> struct T1Stage {
#if TQ2_T1_WIDE
    uint3    w[G][RPW];
#else
    uint32_t sc[G][RPW];
    uint2    q[G][RPW];
#endif
    uint4    alo, ahi;
    uint32_t ds;
};

template <int F, int UF, int G, int RPW, int D>
__device__ __forceinline__ void kq_tern1(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                         const uint8_t * __restrict__ w1, const float * __restrict__ addend,
                                         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t has_add,
                                         uint32_t row0) {
    static_assert(seg_class<F>() == seg_class<UF>() && F == UF, "ternary rows pair only with themselves");
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t s    = lane & 7u;
    const uint32_t bl   = lane >> 3;
    const uint32_t nb   = K >> 8;
    const uint32_t ns   = nb >> 2;  // wave-uniform step count (the caller guarantees nb % 4 == 0, ns >= D)
    const uint32_t row_bytes = nb * 68u;

    // one resource per matrix at row row0; row r of the wave is r * row_bytes further (soffset)
    __amdgpu_buffer_rsrc_t wr[G];
    wr[0] = tq2_rsrc(w0 + (size_t) row0 * row_bytes);
    if constexpr (G == 2) {
        wr[1] = tq2_rsrc(w1 + (size_t) row0 * row_bytes);
    }
    const __amdgpu_buffer_rsrc_t ar = tq2_rsrc(act);

    // lane offsets (fixed, voffset); the step's offset is wave-uniform (soffset): 4 blocks per step = 272 weight
    // bytes and 8 q8_1_x4 groups = 1152 activation bytes
    const uint32_t sc_off = bl * 68u + (F == kT2 ? tq2_t2_scale_off(s) : tq2_pq2_scale_off(s));
    const uint32_t c_off  = bl * 68u + (F == kT2 ? tq2_t2_code_off(s) : tq2_pq2_code_off(s));
    const uint32_t w_off  = bl * 68u + (F == kT2 ? tq2_t2_wide_off(s) : tq2_pq2_wide_off(s));
    // activation: q8_1_x4 group 2b + s/4 (144 B), int8 values 32(s%4) .. +31 at +16, (d, s) half s%4 at +4(s%4)
    const uint32_t a_lo = bl * 288u + (s >> 2) * 144u + 16u + 32u * (s & 3u);
    const uint32_t a_ds = bl * 288u + (s >> 2) * 144u + 4u * (s & 3u);

    auto load = [&](T1Stage<G, RPW> & st, uint32_t n) {
        // one fixed issue order everywhere (prologue, loop, tail), so the waitcnt merge at the loop header
        // sees the same per-register position on every path and keeps vmcnt at D - 1 stages
        KQT_T1_FENCE();
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t so = n * 272u + (uint32_t) r * row_bytes;
#if TQ2_T1_WIDE
                st.w[g][r] = tq2_ld_w96(wr[g], w_off, so);
                KQT_T1_FENCE();
#else
                st.q[g][r] = tq2_ld_w64(wr[g], c_off, so);
                KQT_T1_FENCE();
                st.sc[g][r] = tq2_ld_w32(wr[g], sc_off, so);
                KQT_T1_FENCE();
#endif
            }
        }
        st.alo = tq2_ld_a128(ar, a_lo, n * 1152u);
        KQT_T1_FENCE();
        st.ahi = tq2_ld_a128(ar, a_lo + 16u, n * 1152u);
        KQT_T1_FENCE();
        st.ds = tq2_ld_a32(ar, a_ds, n * 1152u);
        KQT_T1_FENCE();
    };

    float acc[G][RPW] = {};
    auto  consume     = [&](const T1Stage<G, RPW> & st, uint32_t n) {
        Act a;
        a.lo    = st.alo;
        a.hi    = st.ahi;
        a.ds_lo = a.ds_hi = st.ds;
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                Raw rw = {};
#if TQ2_T1_WIDE
                uint2    q;
                uint32_t d;
                if constexpr (F == kT2) {
                    tq2_t2_wide_split(st.w[g][r], s, q, d);
                } else {
                    tq2_pq2_wide_split(st.w[g][r], q, d);
                }
                rw.a.x = d;
                rw.b.x = q.x;
                rw.b.y = q.y;
#else
                rw.a.x = st.sc[g][r];
                rw.b.x = st.q[g][r].x;
                rw.b.y = st.q[g][r].y;
#endif
                const Lane  l = unpack<F>(rw, s);
                acc[g][r] += lane_dot<F>(l, a);
                // finish this step's sum here: left to itself the compiler sinks the scale products of all D
                // stages to the end of the iteration, which keeps every stage's scales live and copies them
                // out of the ring (about 2x the ring's VGPRs)
                asm volatile("" : "+v"(acc[g][r]));
            }
        }
    };

    T1Stage<G, RPW> st[D];
    {
#pragma unroll
        for (int j = 0; j < D; ++j) {
            load(st[j], (uint32_t) j);
        }
        uint32_t n0 = 0;
        for (; n0 + 2u * D <= ns; n0 += D) {
#pragma unroll
            for (int j = 0; j < D; ++j) {
                consume(st[j], n0 + j);
                KQT_T1_FENCE();
                load(st[j], n0 + j + D);
                KQT_T1_FENCE();
            }
        }
        // tail: ns - n0 in [D, 2D) steps left, D of them already in the ring. A stage that takes no new load is
        // set to an undefined value rather than kept: kept, every stage would be a phi of its old and new
        // registers (a copy of the ring); the stages consumed after this are exactly the ones loaded here.
        t1_static_for(std::make_integer_sequence<int, D>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            consume(st[j], n0 + j);
            KQT_T1_FENCE();
            if (n0 + j + D < ns) {
                load(st[j], n0 + j + D);
            } else {
                st[j] = t1_undef<T1Stage<G, RPW>>();
            }
            KQT_T1_FENCE();
        });
        t1_static_for(std::make_integer_sequence<int, D - 1>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            if (n0 + D + j < ns) {
                consume(st[j], n0 + D + j);
                KQT_T1_FENCE();
            }
        });
    }

    float v[RPW][G];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
            v[r][g] = acc[g][r];
        }
    }
    tern_epilogue<RPW, G, RPW, RPW>(v, lane, row0, N, 1u, addend, out, has_add);
}

// RPW rows of format F per wave (and, for swiglu, RPW rows of format UF of the up weight), WAVES waves
// per workgroup, U blocks per lane per loop step, up to TM tokens. G = 1: plain projection; G = 2: gate/up +
// SwiGLU. Each token has its own accumulator and the same operation order whatever TM is.
// One pass of the token loop. EXACT = false: the min terms from the f16 s; a wave that meets a non-finite one
// returns true before it stores anything. EXACT = true: the min terms from the int8 values (see top).
template <int F, int UF, int G, int RPW, int WAVES, int U, uint32_t TM, bool EXACT, bool CL = false>
__device__ __forceinline__ bool kq_tokens_pass(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                          const uint8_t * __restrict__ w1, const float * __restrict__ addend,
                                          float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T,
                                          uint32_t has_add) {
    if constexpr (is_ternary<F>() && TM == 8u) {
        // Ternary 8-token builds: a wave-uniform split at entry so that T <= 4 (MTP verify) runs a 4-token body
        // (4 accumulators per row, 4 tokens' clamped loads) inside the same symbol and launch geometry.
        const uint32_t wave = threadIdx.x >> 5;
        const uint32_t row0 = (blockIdx.x * WAVES + wave) * RPW;
        if (T == 1u && (K & 1023u) == 0u && (K >> 10) >= (uint32_t) KQT_T1_DEPTH) {
            kq_tern1<F, UF, G, RPW, KQT_T1_DEPTH>(act, w0, w1, addend, out, K, N, has_add, row0);
        } else if (T <= 4u) {
            kq_tern<F, UF, G, RPW, 4u>(act, w0, w1, addend, out, K, N, T, has_add, row0);
        } else {
            kq_tern<F, UF, G, RPW, 8u>(act, w0, w1, addend, out, K, N, T < 8u ? T : 8u, has_add, row0);
        }
        return false;
    }
    const uint32_t lane       = threadIdx.x & 31u;
    const uint32_t wave       = threadIdx.x >> 5;
    const uint32_t s          = lane & 7u;
    const uint32_t nb         = K >> 8;
    const uint32_t row0       = (blockIdx.x * WAVES + wave) * RPW;
    const size_t   row_bytes0 = (size_t) nb * block_bytes<F>();
    const size_t   row_bytes1 = (size_t) nb * block_bytes<UF>();
    const size_t   act_row    = (size_t) (K >> 7) * 144u;
    const uint32_t vlo0 = seg_lo<F>(s), vhi0 = seg_hi<F>(s);
    const uint32_t vlo1 = seg_lo<UF>(s), vhi1 = seg_hi<UF>(s);

    const uint8_t * rows0 = w0 + (size_t) row0 * row_bytes0;
    const uint8_t * rows1 = w1 + (size_t) row0 * row_bytes1;

    float acc0[RPW][TM] = {};
    float acc1[RPW][TM] = {};

    bool bad = false;  // a non-finite f16 s met (EXACT = false)
    if constexpr (CL && KQT_Q4K_PIPE(G) && U == 1) {
        // Batched Q4_K body with the weight stream software-pipelined: block b + 4's raw bytes are loaded
        // before block b is dotted (double buffer in registers). The last step re-reads its own block (never
        // used). The activation of all TM tokens is loaded with the next block's weights.
        const __amdgpu_buffer_rsrc_t act_rsrc =
            __builtin_amdgcn_make_buffer_rsrc((void *) act, (short) 0, (int) (T * (uint32_t) act_row), 0x31004000);
        uint32_t trow[TM];
#pragma unroll
        for (uint32_t t = 0; t < TM; ++t) {
            trow[t] = __builtin_amdgcn_readfirstlane((t < T ? t : T - 1u) * (uint32_t) act_row);
        }
        uint32_t b = lane >> 3;
        Raw      c0[RPW], c1[RPW];
        {
            const uint32_t bf = b < nb ? b : 0u;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                c0[r] = load_raw<F>(rows0 + r * row_bytes0 + (size_t) bf * block_bytes<F>(), s);
                if constexpr (G == 2) {
                    c1[r] = load_raw<UF>(rows1 + r * row_bytes1 + (size_t) bf * block_bytes<UF>(), s);
                }
            }
        }
        // one block step: dot block b from (cr0, cr1) while loading block b + 4 into (nx0, nx1). Unrolled by
        // two with the buffers swapped, so that no register copy (and no wait for the prefetch) sits at the
        // top of the loop.
        auto step = [&](const Raw (&cr0)[RPW], const Raw (&cr1)[RPW], Raw (&nx0)[RPW], Raw (&nx1)[RPW],
                        uint32_t bb) __attribute__((always_inline)) {
            Act            a[TM];
            const uint32_t off = 2u * bb * 144u + (vlo0 >> 7) * 144u;
#pragma unroll
            for (uint32_t t = 0; t < TM; ++t) {
                if constexpr (KQT_Q4K_DS64(G)) {
                    a[t] = load_act_q4k(act_rsrc, trow[t], off, vlo0 & 127u, vhi0 & 127u);
                } else {
                    a[t] = load_act_t16(act_rsrc, trow[t], off, vlo0 & 127u, vhi0 & 127u);
                }
            }
            const uint32_t bn = bb + 4u < nb ? bb + 4u : bb;
            if constexpr (KQT_Q4K_PBAR) {
                __builtin_amdgcn_sched_barrier(0);  // the prefetch issues after this step's activation
            }
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                nx0[r] = load_raw<F>(rows0 + r * row_bytes0 + (size_t) bn * block_bytes<F>(), s);
                if constexpr (G == 2) {
                    nx1[r] = load_raw<UF>(rows1 + r * row_bytes1 + (size_t) bn * block_bytes<UF>(), s);
                }
            }
            if constexpr (KQT_Q4K_PBAR) {
                __builtin_amdgcn_sched_barrier(0);
            }
            Lane l0[RPW], l1[RPW];
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                l0[r] = unpack<F, true>(cr0[r], s);
                if constexpr (G == 2) {
                    l1[r] = unpack<UF, true>(cr1[r], s);
                }
            }
#pragma unroll
            for (uint32_t t = 0; t < TM; ++t) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    acc0[r][t] += lane_dot<F, EXACT>(l0[r], a[t], bad);
                }
                if constexpr (G == 2) {
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        acc1[r][t] += lane_dot<UF, EXACT>(l1[r], a[t], bad);
                    }
                }
            }
        };
        Raw d0[RPW], d1[RPW];
        if constexpr (!KQT_Q4K_UNROLL2(G)) {
            // a rolled loop: the prefetch is copied into the current buffer at the end of each step
            for (; b < nb; b += 4u) {
                step(c0, c1, d0, d1, b);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    c0[r] = d0[r];
                    if constexpr (G == 2) {
                        c1[r] = d1[r];
                    }
                }
            }
        } else {
        // an odd step count: one step first (its prefetch copied back), then whole pairs, so that the second
        // step of a pair always runs and the compiler cannot sink the first step's prefetch below a break
        if (b < nb && (((nb - b + 3u) >> 2) & 1u)) {
            step(c0, c1, d0, d1, b);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                c0[r] = d0[r];
                if constexpr (G == 2) {
                    c1[r] = d1[r];
                }
            }
            b += 4u;
        }
        for (; b < nb; b += 8u) {
            step(c0, c1, d0, d1, b);
            step(d0, d1, c0, c1, b + 4u);
        }
        }
    } else {
    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += 4u * U) {
        Raw  raw0[U][RPW], raw1[U][RPW];
        bool valid[U];
        uint32_t bs[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b = b0 + 4u * k;
            valid[k]         = k == 0 || b < nb;
            bs[k]            = valid[k] ? b : b0;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                raw0[k][r] = load_raw<F>(rows0 + r * row_bytes0 + (size_t) bs[k] * block_bytes<F>(), s);
                if constexpr (G == 2) {
                    raw1[k][r] = load_raw<UF>(rows1 + r * row_bytes1 + (size_t) bs[k] * block_bytes<UF>(), s);
                }
            }
        }
        // CL (Q4_K/Q4_K, T <= TM): every token's activation is loaded in the same batch as the weights, a
        // token past T reads the last token's row (its sums are never stored), so the block step has no
        // per-token branch and one memory round trip. Each accumulator sums the blocks in the same order.
        Act ca[CL ? TM : 1][U];
        if constexpr (CL) {
            static_assert(seg_class<F>() == seg_class<UF>(), "CL path shares one activation load per token");
            // the T activation rows as one raw buffer: the token row offset is an SGPR (soffset) and the lane's
            // offset (voffset) is shared by all tokens
            const __amdgpu_buffer_rsrc_t act_rsrc =
                __builtin_amdgcn_make_buffer_rsrc((void *) act, (short) 0, (int) (T * (uint32_t) act_row), 0x31004000);
#pragma unroll
            for (uint32_t t = 0; t < TM; ++t) {
                const uint32_t tt  = t < T ? t : T - 1u;
                const uint32_t row = __builtin_amdgcn_readfirstlane(tt * (uint32_t) act_row);
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    const uint32_t off = 2u * bs[k] * 144u + (vlo0 >> 7) * 144u;
                    if constexpr (KQT_Q4K_DS64(G)) {
                        ca[t][k] = load_act_q4k(act_rsrc, row, off, vlo0 & 127u, vhi0 & 127u);
                    } else {
                        ca[t][k] = load_act_t16(act_rsrc, row, off, vlo0 & 127u, vhi0 & 127u);
                    }
                }
            }
        }
        if constexpr (CL && KQT_Q4K_BAR) {
            __builtin_amdgcn_sched_barrier(0);
        }
        Lane l0[U][RPW], l1[U][RPW];
#pragma unroll
        for (int k = 0; k < U; ++k) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                l0[k][r] = unpack<F, CL>(raw0[k][r], s);
                if constexpr (G == 2) {
                    l1[k][r] = unpack<UF, CL>(raw1[k][r], s);
                }
            }
        }
        if constexpr (CL) {
#pragma unroll
            for (uint32_t t = 0; t < TM; ++t) {
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    if (!valid[k]) {
                        continue;
                    }
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        acc0[r][t] += lane_dot<F, EXACT>(l0[k][r], ca[t][k], bad);
                    }
                    if constexpr (G == 2) {
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc1[r][t] += lane_dot<UF, EXACT>(l1[k][r], ca[t][k], bad);
                        }
                    }
                }
            }
        } else if constexpr (TM <= 8) {
#pragma unroll
            for (uint32_t t = 0; t < TM; ++t) {
                if (t >= T) {
                    break;
                }
                const uint8_t * act_t = act + t * act_row;
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    if (!valid[k]) {
                        continue;
                    }
                    const uint8_t * grp = act_t + (size_t) (2u * bs[k]) * 144u;
                    const Act       a0  = load_act(grp + (vlo0 >> 7) * 144u, vlo0 & 127u, vhi0 & 127u);
#pragma unroll
                    for (int r = 0; r < RPW; ++r) {
                        acc0[r][t] += lane_dot<F, EXACT>(l0[k][r], a0, bad);
                    }
                    if constexpr (G == 2) {
                        Act a1 = a0;
                        if constexpr (seg_class<F>() != seg_class<UF>()) {
                            a1 = load_act(grp + (vlo1 >> 7) * 144u, vlo1 & 127u, vhi1 & 127u);
                        }
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc1[r][t] += lane_dot<UF, EXACT>(l1[k][r], a1, bad);
                        }
                    }
                }
            }
        } else {
            // Tokens in groups of KQT16_TOKEN_GROUP: all activation loads of a group are issued before its dot
            // products, and a token past T reads the last token's activation (its sums are never stored), so a
            // group has no branch inside. Each accumulator still sums the blocks in the same order as the <= 8
            // loop. Measured on Qwen3.8-27B ffn_down Q5_K, 16 tokens (kquant-tokens-bench, 2026-10-24): one
            // token per step under an `if (t < T)` guard, 470 us (8 tokens: 307 us; each token's loads waited
            // behind the previous token's dot products); a break instead of the guard left the loop rolled with
            // dynamic register indexing of the accumulators. Kept apart from the <= 8 loop so that the 8-token
            // kernels compile to the code they had before the 16-token build was added.
            constexpr uint32_t TG = KQT16_TOKEN_GROUP;
            // the T activation rows as one raw buffer (gfx11 resource word 3); every access is in range
            const __amdgpu_buffer_rsrc_t act_rsrc =
                __builtin_amdgcn_make_buffer_rsrc((void *) act, (short) 0, (int) (T * (uint32_t) act_row), 0x31004000);
            static_assert(TM % TG == 0, "token groups must tile TM");
            Lane m0[U][RPW], m1[U][RPW];
#pragma unroll
            for (int k = 0; k < U; ++k) {
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    m0[k][r] = lane_t16<F>(l0[k][r]);
                    if constexpr (G == 2) {
                        m1[k][r] = lane_t16<UF>(l1[k][r]);
                    }
                }
            }
#pragma unroll
            for (uint32_t t0 = 0; t0 < TM; t0 += TG) {
                if (t0 >= T) {
                    continue;
                }
#pragma unroll
                for (int k = 0; k < U; ++k) {
                    if (!valid[k]) {
                        continue;
                    }
                    Act a0[TG], a1[TG];
                    // the token row base is wave-uniform (SGPR) and the lane's offset inside the row fits 32
                    // bits, so each load is one saddr + voffset access with no per-token 64-bit address VALU
                    const uint32_t off0 = 2u * bs[k] * 144u + (vlo0 >> 7) * 144u;
                    const uint32_t off1 = 2u * bs[k] * 144u + (vlo1 >> 7) * 144u;
#pragma unroll
                    for (uint32_t j = 0; j < TG; ++j) {
                        const uint32_t  t     = t0 + j < T ? t0 + j : T - 1u;
                        const uint32_t  row   = __builtin_amdgcn_readfirstlane(t * (uint32_t) act_row);
                        a0[j]                 = load_act_t16(act_rsrc, row, off0, vlo0 & 127u, vhi0 & 127u);
                        if constexpr (G == 2 && seg_class<F>() != seg_class<UF>()) {
                            a1[j] = load_act_t16(act_rsrc, row, off1, vlo1 & 127u, vhi1 & 127u);
                        }
                    }
#pragma unroll
                    for (uint32_t j = 0; j < TG; ++j) {
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc0[r][t0 + j] = lane_dot_t16<F, EXACT>(m0[k][r], a0[j], acc0[r][t0 + j], bad);
                        }
                        if constexpr (G == 2) {
                            const Act & b = seg_class<F>() != seg_class<UF>() ? a1[j] : a0[j];
#pragma unroll
                            for (int r = 0; r < RPW; ++r) {
                                acc1[r][t0 + j] = lane_dot_t16<UF, EXACT>(m1[k][r], b, acc1[r][t0 + j], bad);
                            }
                        }
                    }
                }
            }
        }
    }
    }
    if constexpr (!EXACT && (!is_signed<F>() || !is_signed<UF>())) {
        if (__builtin_amdgcn_ballot_w32(bad) != 0u) {
            return true;  // nothing stored: the caller runs the EXACT pass
        }
    }

    if constexpr (TM > 8) {
        // 9..16 tokens: one transposed butterfly over all RPW * TM * G sums (value (t * RPW + r) * G + g)
        // instead of a five-step wave_sum per sum, then each owning lane stores its own outputs.
        constexpr int V = (int) TM * RPW * G;
        static_assert((V & (V - 1)) == 0, "t16 butterfly needs a power-of-two value count");
        float x[V];
#pragma unroll
        for (uint32_t t = 0; t < TM; ++t) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                x[((int) t * RPW + r) * G] = acc0[r][t];
                if constexpr (G == 2) {
                    x[((int) t * RPW + r) * G + 1] = acc1[r][t];
                }
            }
        }
        uint32_t base  = 0u;
        bool     owner = true;
        t16_bfly<V, G, 16>(x, lane, base, owner);
        constexpr int NL = t16_bfly_live<V, G, 16>();
        static_assert(NL % G == 0, "gate and up of one output must end in the same lane");
#pragma unroll
        for (int e = 0; e < NL; e += G) {
            const uint32_t tr = (base + (uint32_t) e) / (uint32_t) G;
            const uint32_t t  = tr / (uint32_t) RPW;
            const uint32_t r  = tr % (uint32_t) RPW;
            if (owner && t < T) {
                const size_t idx = (size_t) t * N + row0 + r;
                if constexpr (G == 2) {
                    const float v = x[e], u = x[e + 1];
                    out[idx]      = v / (1.0f + __expf(-v)) * u;
                } else {
                    out[idx] = has_add ? x[e] + addend[idx] : x[e];
                }
            }
        }
        return false;
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
#pragma unroll
        for (uint32_t t = 0; t < TM; ++t) {
            if (t >= T) {
                if constexpr (TM <= 8) {
                    break;
                } else {
                    continue;  // a guard, not an exit, so that the 16-token loop unrolls (see above)
                }
            }
            const float  v   = wave_sum(acc0[r][t]);
            const size_t idx = (size_t) t * N + row0 + r;
            if constexpr (G == 2) {
                const float u = wave_sum(acc1[r][t]);
                if (lane == 0) {
                    out[idx] = v / (1.0f + __expf(-v)) * u;
                }
            } else if (lane == 0) {
                out[idx] = has_add ? v + addend[idx] : v;
            }
        }
    }
    return false;
}

// The token loop: the f16-s pass, and in a wave that met a non-finite s the int8-sum pass (waves are independent
// here: no LDS, no barrier).
template <int F, int UF, int G, int RPW, int WAVES, int U, uint32_t TM>
__device__ __forceinline__ void kq_tokens(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                          const uint8_t * __restrict__ w1, const float * __restrict__ addend,
                                          float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T,
                                          uint32_t has_add) {
    if constexpr ((F == kQ4K || (F == kQ6K && G == 1)) && UF == F && TM == 8u) {
        // Q4_K/Q4_K and the Q6_K/Q6_K mm shape: a wave-uniform split so that T <= 4 runs the 4-token batched
        // body (CL). The body is format-generic (load_raw/unpack/lane_dot); the gk#97 scheduling rule (prefetch
        // b + 4, unroll x2 over swapped buffers, no loop-top copy) applies to the Q6_K body unchanged, and Q6_K's
        // unpack has no sb < 4 scale/min branch for the branchless select to replace.
        // G == 1 keeps Q6_K/Q6_K swiglu (G == 2, no format of this model) on the 8-token loop: it is not one of
        // the shapes this change was measured on.
        if (T <= 4u) {
            if (kq_tokens_pass<F, UF, G, RPW, WAVES, U, 4u, false, true>(act, w0, w1, addend, out, K, N, T, has_add)) {
                // the rare int8-sum pass: the 8-token loop (T <= 4 is in its range), at its own register count
                kq_tokens_pass<F, UF, G, RPW, WAVES, U, TM, true>(act, w0, w1, addend, out, K, N, T, has_add);
            }
            return;
        }
        // hide T > 4 from the 8-token loop below, so that it compiles to the loop it had before this split
        // (known T > 4 lets the compiler hoist five tokens' loads into one block: 146 VGPRs)
        __asm__ volatile("" : "+s"(T));
    }
    if (kq_tokens_pass<F, UF, G, RPW, WAVES, U, TM, false>(act, w0, w1, addend, out, K, N, T, has_add)) {
        if constexpr (!is_signed<F>() || !is_signed<UF>()) {
            kq_tokens_pass<F, UF, G, RPW, WAVES, U, TM, true>(act, w0, w1, addend, out, K, N, T, has_add);
        }
    }
}

// ---- 9..16-token gate/up + SwiGLU on WMMA (v_wmma_i32_16x16x16_iu8, gfx11 wave32) -----------------------------
//
// A workgroup owns 16 weight rows (RPW * WAVES == 16); its waves split K into 128-value half blocks (one
// block_q8_1_x4 group each, sub-blocks 4h..4h+3), so every wave computes a 16-token x 16-row tile of partial
// sums. Per 32-value sub-block: two chained WMMAs (A = 16 tokens x 16 int8 activations, B = 16 rows x 16 int8
// weight codes, both in natural value order) give the exact integer dot of every (token, row); the f32
// accumulator then takes i32 * (weight scale * activation d) minus the min term (Q4_K/Q5_K: dmin * m * s).
// gfx11 rule: lanes 16..31 carry copies of the A/B operands of lanes 0..15. D layout: lane l, VGPR i holds
// token 2i + l/16, row l%16. The waves' tiles are summed through LDS in wave order (deterministic) and the
// SwiGLU is applied once per output. Formats: Q4_K, Q5_K, IQ4_XS, IQ4_NL (32-value sub-blocks with one scale);
// other pairs keep kq_tokens.
typedef int kqt_v4i __attribute__((ext_vector_type(4)));
typedef int kqt_v8i __attribute__((ext_vector_type(8)));

template <int F> constexpr bool wmma16_ok() {
    return F == kQ4K || F == kQ5K || F == kIQ4XS || F == kIQ4NL;
}

// One row's half block in WMMA operand order: b[q][p] = values 32q + 16p .. +15 of the half block.
struct WHalf {
    uint4 b[4][2];
    float ws[4];  // weight scale per sub-block
    float wm[4];  // dmin * min per sub-block (Q4_K/Q5_K)
};

template <int F> __device__ __forceinline__ void load_whalf(const uint8_t * blk, uint32_t hh, WHalf & w) {
    if constexpr (F == kQ4K || F == kQ5K) {
        constexpr uint32_t qoff = F == kQ4K ? 16u : 48u;
        const uint4        hdr  = *(const uint4 *) blk;
        uint4              qs[2][2], qh[2];
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                qs[jj][p] = *(const uint4 *) (blk + qoff + 32u * (2u * hh + jj) + 16u * p);
            }
        }
        if constexpr (F == kQ5K) {
            qh[0] = *(const uint4 *) (blk + 16u);
            qh[1] = *(const uint4 *) (blk + 32u);
        }
        const float d = half_lo(hdr.x), dmin = half_hi(hdr.x);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const uint32_t j = 2u * hh + jj;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t q[4] = { qs[jj][p].x, qs[jj][p].y, qs[jj][p].z, qs[jj][p].w };
                uint32_t       lo[4], hi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    lo[k] = q[k] & 0x0F0F0F0Fu;
                    hi[k] = (q[k] >> 4) & 0x0F0F0F0Fu;
                    if constexpr (F == kQ5K) {
                        const uint32_t h[4] = { qh[p].x, qh[p].y, qh[p].z, qh[p].w };
                        lo[k] |= ((h[k] >> (2u * j)) & 0x01010101u) << 4;
                        hi[k] |= ((h[k] >> (2u * j + 1u)) & 0x01010101u) << 4;
                    }
                }
                w.b[2 * jj][p]     = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                w.b[2 * jj + 1][p] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            }
            float sc0, m0, sc1, m1;
            kq_scale_min(hdr.y, hdr.z, hdr.w, 2u * j, sc0, m0);
            kq_scale_min(hdr.y, hdr.z, hdr.w, 2u * j + 1u, sc1, m1);
            w.ws[2 * jj]     = d * sc0;
            w.ws[2 * jj + 1] = d * sc1;
            w.wm[2 * jj]     = dmin * m0;
            w.wm[2 * jj + 1] = dmin * m1;
        }
    } else if constexpr (F == kIQ4XS) {
        const uint2 hdr = *(const uint2 *) blk;
        const float d   = half_lo(hdr.x);
        const uint32_t sh = hdr.x >> 16;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t s  = 4u * hh + q;
            const uint4    v  = *(const uint4 *) (blk + 8u + 16u * s);
            const uint32_t c[4] = { v.x, v.y, v.z, v.w };
            uint32_t       lo[4], hi[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lo[k] = iq4_lookup(c[k] & 0x0F0F0F0Fu);
                hi[k] = iq4_lookup((c[k] >> 4) & 0x0F0F0F0Fu);
            }
            w.b[q][0]         = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            w.b[q][1]         = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            const uint32_t sl = (hdr.y >> (8u * (s >> 1))) & 0xFFu;
            const int32_t  ls = (int32_t) (((sl >> (4u * (s & 1u))) & 15u) | (((sh >> (2u * s)) & 3u) << 4));
            w.ws[q]           = d * (float) (ls - 32);
            w.wm[q]           = 0.0f;
        }
    } else {  // IQ4_NL: eight 18-byte blocks per 256 values
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint8_t * nl = blk + 18u * (4u * hh + q);
            const uint4     v  = load16_a2(nl + 2u);
            const uint32_t  c[4] = { v.x, v.y, v.z, v.w };
            uint32_t        lo[4], hi[4];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                lo[k] = iq4_lookup(c[k] & 0x0F0F0F0Fu);
                hi[k] = iq4_lookup((c[k] >> 4) & 0x0F0F0F0Fu);
            }
            w.b[q][0] = make_uint4(lo[0], lo[1], lo[2], lo[3]);
            w.b[q][1] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            w.ws[q]   = half_lo(*(const uint16_t *) nl);
            w.wm[q]   = 0.0f;
        }
    }
}

// 9..16-token WMMA path only (the shared iq4_lookup above stays as it is for the <= 8-token kernels): four
// 4-bit indices, taken from the low nibble of each byte of t (the high nibble is ignored), to four code-book
// bytes with no integer multiply: two v_perm read both table halves with the low three index bits, a third
// picks per byte between them with bit 3 (selector i or i + 4).
__device__ __forceinline__ uint32_t iq4_lookup_t16(uint32_t t) {
    const uint32_t sel  = t & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(kIQ4T1, kIQ4T0, sel);
    const uint32_t hi   = __builtin_amdgcn_perm(kIQ4T3, kIQ4T2, sel);
    const uint32_t sel2 = ((t >> 1) & 0x04040404u) | 0x03020100u;
    return __builtin_amdgcn_perm(hi, lo, sel2);
}

// The other half-wave's copy of v (lane l gets lane l ^ 16).
__device__ __forceinline__ uint32_t t16_xchg(uint32_t v) {
    return (uint32_t) __builtin_amdgcn_permlanex16((int) v, (int) v, 0x76543210u, 0xFEDCBA98u, false, false);
}
__device__ __forceinline__ uint4 t16_xchg(uint4 v) {
    return make_uint4(t16_xchg(v.x), t16_xchg(v.y), t16_xchg(v.z), t16_xchg(v.w));
}

// Weight-byte sources for load_whalf_t16: v = the lane's (divergent) byte offset, s = a wave-uniform offset.
// WBuf issues raw buffer loads with s in soffset (an SGPR) and constant parts folded into the immediate offset,
// so the per-step weight addressing costs no 64-bit VALU; WPtr is a plain global pointer (2-byte aligned IQ4_NL).
struct WBuf {
    __amdgpu_buffer_rsrc_t rsrc;
    uint32_t               vrow;  // lane row base inside the workgroup's 16-row weight slab
    __device__ __forceinline__ uint4 ld16(uint32_t v, uint32_t s) const {
        const auto x = __builtin_amdgcn_raw_buffer_load_b128(rsrc, (int) (vrow + v), (int) s, 0);
        return make_uint4(x[0], x[1], x[2], x[3]);
    }
    __device__ __forceinline__ uint2 ld8(uint32_t v, uint32_t s) const {
        const auto x = __builtin_amdgcn_raw_buffer_load_b64(rsrc, (int) (vrow + v), (int) s, 0);
        return make_uint2(x[0], x[1]);
    }
};
struct WPtr {
    const uint8_t * p;
    __device__ __forceinline__ uint4 ld16(uint32_t v, uint32_t s) const { return *(const uint4 *) (p + s + v); }
    __device__ __forceinline__ uint2 ld8(uint32_t v, uint32_t s) const { return *(const uint2 *) (p + s + v); }
};

// De-duplicated half block for the WMMA kernel. Each sub-block of 32 values is two 16-value WMMA slices p = 0, 1.
// Lane half h (lane / 16) loads and decodes only slice p = h of every sub-block into b[q][0], and receives
// slice 1 - h from the other half-wave into b[q][1] (v_permlanex16), so every weight byte is decoded once per
// wave. The upper half-wave therefore sees the two slices of each sub-block swapped; its A operand is loaded
// with the same swap (a[q][p] = slice p ^ h), so each half-wave's 32-value integer dot is unchanged (exact).
// src + sblk addresses the block (sblk wave-uniform).
// IQ4_XS raw half block (header + the four 16-byte code runs of sub-blocks 4 hh .. 4 hh + 3), kept in vector
// registers so the next half block can be fetched while the current one is decoded (a struct of uint4 arrays went
// to scratch here before).
typedef uint32_t kqt_v2u __attribute__((ext_vector_type(2)));
typedef uint32_t kqt_v16u __attribute__((ext_vector_type(16)));
struct IQ4Raw {
    kqt_v2u  hdr;
    kqt_v16u c;
};

template <class L> __device__ __forceinline__ IQ4Raw load_iq4raw_t16(const L & src, uint32_t sblk, uint32_t hh) {
    IQ4Raw         x;
    const uint2    hd = src.ld8(0u, sblk);
    x.hdr.x           = hd.x;
    x.hdr.y           = hd.y;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint4 v = src.ld16(8u + 16u * q, sblk + 64u * hh);
        x.c[4 * q]     = v.x;
        x.c[4 * q + 1] = v.y;
        x.c[4 * q + 2] = v.z;
        x.c[4 * q + 3] = v.w;
    }
    return x;
}

__device__ __forceinline__ void decode_iq4raw_t16(const IQ4Raw & x, uint32_t hh, uint32_t h, WHalf & w) {
    const float    d  = half_lo(x.hdr.x);
    const uint32_t sh = x.hdr.x >> 16;
    const uint32_t ns = 4u * h;
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        const uint32_t s = 4u * hh + q;
        w.b[q][0]        = make_uint4(iq4_lookup_t16(x.c[4 * q] >> ns), iq4_lookup_t16(x.c[4 * q + 1] >> ns),
                                      iq4_lookup_t16(x.c[4 * q + 2] >> ns), iq4_lookup_t16(x.c[4 * q + 3] >> ns));
        w.b[q][1]         = t16_xchg(w.b[q][0]);
        const uint32_t sl = (x.hdr.y >> (8u * (s >> 1))) & 0xFFu;
        const int32_t  ls = (int32_t) (((sl >> (4u * (s & 1u))) & 15u) | (((sh >> (2u * s)) & 3u) << 4));
        w.ws[q]           = d * (float) (ls - 32);
        w.wm[q]           = 0.0f;
    }
}

// SW = false (pairs of K-quants only): natural slice order in both half-waves, h is ignored.
template <int F, bool SW, class L>
__device__ __forceinline__ void load_whalf_t16(const L & src, uint32_t sblk, uint32_t hh, uint32_t h_, WHalf & w) {
    const uint32_t h = SW ? h_ : 0u;
    if constexpr (F == kQ4K || F == kQ5K) {
        // K-quants are bandwidth-bound and their unpack is cheap: both half-waves decode both slices (no
        // exchange latency on the critical path), only the slice order follows the lane half.
        constexpr uint32_t qoff = F == kQ4K ? 16u : 48u;
        const uint4        hdr  = src.ld16(0u, sblk);
        uint4              qs[2][2], qh[2] = {};
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t vp = p == 0 ? 16u * h : 16u - 16u * h;
                qs[jj][p]         = src.ld16(vp + qoff + 32u * jj, sblk + 64u * hh);
            }
        }
        if constexpr (F == kQ5K) {
            qh[0] = src.ld16(16u * h + 16u, sblk);
            qh[1] = src.ld16(32u - 16u * h, sblk);
        }
        const float d = half_lo(hdr.x), dmin = half_hi(hdr.x);
#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const uint32_t j = 2u * hh + jj;
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                const uint32_t q[4]  = { qs[jj][p].x, qs[jj][p].y, qs[jj][p].z, qs[jj][p].w };
                const uint32_t hb[4] = { qh[p].x, qh[p].y, qh[p].z, qh[p].w };
                uint32_t       lo[4], hi[4];
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    lo[k] = q[k] & 0x0F0F0F0Fu;
                    hi[k] = (q[k] >> 4) & 0x0F0F0F0Fu;
                    if constexpr (F == kQ5K) {
                        lo[k] |= ((hb[k] >> (2u * j)) & 0x01010101u) << 4;
                        hi[k] |= ((hb[k] >> (2u * j + 1u)) & 0x01010101u) << 4;
                    }
                }
                w.b[2 * jj][p]     = make_uint4(lo[0], lo[1], lo[2], lo[3]);
                w.b[2 * jj + 1][p] = make_uint4(hi[0], hi[1], hi[2], hi[3]);
            }
            float sc0, m0, sc1, m1;
            kq_scale_min(hdr.y, hdr.z, hdr.w, 2u * j, sc0, m0);
            kq_scale_min(hdr.y, hdr.z, hdr.w, 2u * j + 1u, sc1, m1);
            w.ws[2 * jj]     = d * sc0;
            w.ws[2 * jj + 1] = d * sc1;
            w.wm[2 * jj]     = dmin * m0;
            w.wm[2 * jj + 1] = dmin * m1;
        }
    } else if constexpr (F == kIQ4XS) {
        const uint2    hdr = src.ld8(0u, sblk);
        const float    d   = half_lo(hdr.x);
        const uint32_t sh  = hdr.x >> 16;
        const uint32_t ns  = 4u * h;  // slice 0 = low nibbles, slice 1 = high nibbles
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint32_t s = 4u * hh + q;
            const uint4    v = src.ld16(8u + 16u * q, sblk + 64u * hh);
            w.b[q][0]        = make_uint4(iq4_lookup_t16(v.x >> ns), iq4_lookup_t16(v.y >> ns),
                                          iq4_lookup_t16(v.z >> ns), iq4_lookup_t16(v.w >> ns));
            w.b[q][1]        = t16_xchg(w.b[q][0]);
            const uint32_t sl = (hdr.y >> (8u * (s >> 1))) & 0xFFu;
            const int32_t  ls = (int32_t) (((sl >> (4u * (s & 1u))) & 15u) | (((sh >> (2u * s)) & 3u) << 4));
            w.ws[q]           = d * (float) (ls - 32);
            w.wm[q]           = 0.0f;
        }
    } else {  // IQ4_NL: eight 18-byte blocks per 256 values
        const uint32_t ns = 4u * h;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const uint8_t * nl = src.p + sblk + 18u * (4u * hh + q);
            const uint4     v  = load16_a2(nl + 2u);
            w.b[q][0]          = make_uint4(iq4_lookup_t16(v.x >> ns), iq4_lookup_t16(v.y >> ns),
                                            iq4_lookup_t16(v.z >> ns), iq4_lookup_t16(v.w >> ns));
            w.b[q][1]          = t16_xchg(w.b[q][0]);
            w.ws[q]            = half_lo(*(const uint16_t *) nl);
            w.wm[q]            = 0.0f;
        }
    }
}

__device__ __forceinline__ kqt_v4i as_v4i(uint4 v) {
    kqt_v4i r;
    r.x = (int) v.x;
    r.y = (int) v.y;
    r.z = (int) v.z;
    r.w = (int) v.w;
    return r;
}

template <int F> __device__ __forceinline__ kqt_v8i wmma_sb(const uint4 (&a)[2], const uint4 (&b)[2]) {
    const kqt_v8i z = {};
    kqt_v8i       d = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, as_v4i(a[0]), is_signed<F>(), as_v4i(b[0]), z,
                                                                 false);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, as_v4i(a[1]), is_signed<F>(), as_v4i(b[1]), d, false);
}

// D[i] = sum of the 32 int8 values of A row (token) 2i + h, from a B operand of all ones (exact in i32).
__device__ __forceinline__ kqt_v8i wmma_row_sums(const uint4 (&a)[2]) {
    const uint4 ones = make_uint4(0x01010101u, 0x01010101u, 0x01010101u, 0x01010101u);
    const kqt_v8i z  = {};
    kqt_v8i       d  = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, as_v4i(a[0]), false, as_v4i(ones), z, false);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, as_v4i(a[1]), false, as_v4i(ones), d, false);
}

template <int F> __device__ __forceinline__ void wmma_scale(float (&acc)[8], const kqt_v8i & D, float ws, float wm,
                                                            const float (&ad)[8], const float (&as)[8]) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        acc[i] += (float) D[i] * (ws * ad[i]);
        if constexpr (!is_signed<F>()) {
            acc[i] -= wm * as[i];
        }
    }
}

template <int GF, int UF, int RPW, int WAVES>
__device__ __forceinline__ void kq16_swiglu_wmma_x(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                                 const uint8_t * __restrict__ w1, float * __restrict__ out, uint32_t K,
                                                 uint32_t N, uint32_t T) {
    static_assert(RPW * WAVES == 16, "the WMMA t16 swiglu kernel owns one 16-row tile per workgroup");
    __shared__ float red[WAVES][2][256];

    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave    = threadIdx.x >> 5;
    const uint32_t h       = lane >> 4;
    const uint32_t r       = lane & 15u;
    const uint32_t nb      = K >> 8;
    const uint32_t row0    = blockIdx.x * 16u;
    const uint32_t act_row = (K >> 7) * 144u;

    // Weights: one buffer resource per workgroup slab of 16 rows (IQ4_NL keeps 64-bit pointers: 2-byte aligned).
    constexpr uint32_t kRsrcFlags = 0x31004000u;
    const uint32_t     gslab = nb * block_bytes<GF>(), uslab = nb * block_bytes<UF>();
    using GL = typename std::conditional<GF == kIQ4NL, WPtr, WBuf>::type;
    using UL = typename std::conditional<UF == kIQ4NL, WPtr, WBuf>::type;
    GL gsrc;
    UL usrc;
    if constexpr (GF == kIQ4NL) {
        gsrc.p = w0 + (size_t) (row0 + r) * gslab;
    } else {
        gsrc.rsrc = __builtin_amdgcn_make_buffer_rsrc((void *) (w0 + (size_t) row0 * gslab), (short) 0,
                                                      (int) (16u * gslab), kRsrcFlags);
        gsrc.vrow = r * gslab;
    }
    if constexpr (UF == kIQ4NL) {
        usrc.p = w1 + (size_t) (row0 + r) * uslab;
    } else {
        usrc.rsrc = __builtin_amdgcn_make_buffer_rsrc((void *) (w1 + (size_t) row0 * uslab), (short) 0,
                                                      (int) (16u * uslab), kRsrcFlags);
        usrc.vrow = r * uslab;
    }
    // Activations: one buffer resource; the half block's group offset hb * 144 goes in soffset.
    const __amdgpu_buffer_rsrc_t ars =
        __builtin_amdgcn_make_buffer_rsrc((void *) act, (short) 0, (int) (T * act_row), kRsrcFlags);
    // A operand: token r (tokens past T read the last token; their sums are never stored)
    constexpr bool SW    = !(GF == kQ4K || GF == kQ5K) || !(UF == kQ4K || UF == kQ5K);
    const uint32_t hs    = SW ? h : 0u;
    const uint32_t a_off = (r < T ? r : T - 1u) * act_row + 16u + 16u * hs;
    // D layout tokens of this lane: 2i + h
    uint32_t        ds_off[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t t = 2u * i + h;
        ds_off[i]        = (t < T ? t : T - 1u) * act_row;
    }

    float accg[8] = {}, accu[8] = {};

    const uint32_t wave_u = __builtin_amdgcn_readfirstlane(wave);
    // IQ4_XS sides are software-pipelined: the next half block's raw bytes are fetched before this one is decoded.
    constexpr bool PG = GF == kIQ4XS, PU = false;
    IQ4Raw         rg = {}, ru = {};
    if (wave_u < 2u * nb) {
        if constexpr (PG) {
            rg = load_iq4raw_t16(gsrc, (wave_u >> 1) * block_bytes<GF>(), wave_u & 1u);
        }
        if constexpr (PU) {
            ru = load_iq4raw_t16(usrc, (wave_u >> 1) * block_bytes<UF>(), wave_u & 1u);
        }
    }
    for (uint32_t hb = wave_u; hb < 2u * nb; hb += WAVES) {
        const uint32_t b = hb >> 1, hh = hb & 1u;
        WHalf          wg, wu;
        if constexpr (!PG) {
            load_whalf_t16<GF, SW>(gsrc, b * block_bytes<GF>(), hh, h, wg);
        }
        if constexpr (!PU) {
            load_whalf_t16<UF, SW>(usrc, b * block_bytes<UF>(), hh, h, wu);
        }
        const uint32_t sa = hb * 144u;
        uint4          a[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                // slice p ^ h of sub-block q (a_off already holds 16 h)
                const uint32_t v = p == 0 ? a_off + 32u * q : a_off + 32u * q + 16u - 32u * hs;
                const auto     x = __builtin_amdgcn_raw_buffer_load_b128(ars, (int) v, (int) sa, 0);
                a[q][p] = make_uint4(x[0], x[1], x[2], x[3]);
            }
        }
        uint4 ds[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const auto x = __builtin_amdgcn_raw_buffer_load_b128(ars, (int) ds_off[i], (int) sa, 0);
            ds[i]        = make_uint4(x[0], x[1], x[2], x[3]);
        }
        if constexpr (PG || PU) {
            const IQ4Raw   cg = rg, cu = ru;
            const uint32_t nx = hb + WAVES;
            if (nx < 2u * nb) {
                if constexpr (PG) {
                    rg = load_iq4raw_t16(gsrc, (nx >> 1) * block_bytes<GF>(), nx & 1u);
                }
                if constexpr (PU) {
                    ru = load_iq4raw_t16(usrc, (nx >> 1) * block_bytes<UF>(), nx & 1u);
                }
            }
            if constexpr (PG) {
                decode_iq4raw_t16(cg, hh, h, wg);
            }
            if constexpr (PU) {
                decode_iq4raw_t16(cu, hh, h, wu);
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float ad[8], as[8];
            bool  bad = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t v = q == 0 ? ds[i].x : q == 1 ? ds[i].y : q == 2 ? ds[i].z : ds[i].w;
                ad[i]            = half_lo(v);
                as[i]            = half_hi(v);
                bad              = bad || !__builtin_isfinite(as[i]);
            }
            if constexpr (!is_signed<GF>() || !is_signed<UF>()) {
                // a non-finite f16 s anywhere in the wave (see top): every s of this sub-block from the int8 values
                // (wave-uniform branch, the WMMA needs every lane)
                if (__builtin_amdgcn_ballot_w32(bad) != 0u) {
                    const kqt_v8i qs = wmma_row_sums(a[q]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        as[i] = ad[i] * (float) qs[i];
                    }
                }
            }
            const kqt_v8i Dg = wmma_sb<GF>(a[q], wg.b[q]);
            const kqt_v8i Du = wmma_sb<UF>(a[q], wu.b[q]);
            wmma_scale<GF>(accg, Dg, wg.ws[q], wg.wm[q], ad, as);
            wmma_scale<UF>(accu, Du, wu.ws[q], wu.wm[q], ad, as);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        red[wave][0][(2u * i + h) * 16u + r] = accg[i];
        red[wave][1][(2u * i + h) * 16u + r] = accu[i];
    }
    __syncthreads();
    for (uint32_t o = threadIdx.x; o < 256u; o += 32u * WAVES) {
        const uint32_t t = o >> 4;
        float          v = 0.0f, u = 0.0f;
#pragma unroll
        for (int wv = 0; wv < WAVES; ++wv) {
            v += red[wv][0][o];
            u += red[wv][1][o];
        }
        if (t < T) {
            out[(size_t) t * N + row0 + (o & 15u)] = v / (1.0f + __expf(-v)) * u;
        }
    }
}

template <int GF, int UF, int RPW, int WAVES>
__device__ __forceinline__ void kq16_swiglu_wmma(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                                 const uint8_t * __restrict__ w1, float * __restrict__ out, uint32_t K,
                                                 uint32_t N, uint32_t T) {
    static_assert(RPW * WAVES == 16, "the WMMA t16 swiglu kernel owns one 16-row tile per workgroup");
    __shared__ float red[WAVES][2][256];

    const uint32_t lane    = threadIdx.x & 31u;
    const uint32_t wave    = threadIdx.x >> 5;
    const uint32_t h       = lane >> 4;
    const uint32_t r       = lane & 15u;
    const uint32_t nb      = K >> 8;
    const uint32_t row0    = blockIdx.x * 16u;
    const uint32_t act_row = (K >> 7) * 144u;

    const uint8_t * grow = w0 + (size_t) (row0 + r) * nb * block_bytes<GF>();
    const uint8_t * urow = w1 + (size_t) (row0 + r) * nb * block_bytes<UF>();
    // A operand: token r (tokens past T read the last token; their sums are never stored)
    const uint8_t * act_a = act + (size_t) (r < T ? r : T - 1u) * act_row;
    // D layout tokens of this lane: 2i + h
    uint32_t        ds_off[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t t = 2u * i + h;
        ds_off[i]        = (t < T ? t : T - 1u) * act_row;
    }

    float accg[8] = {}, accu[8] = {};

    for (uint32_t hb = wave; hb < 2u * nb; hb += WAVES) {
        const uint32_t b = hb >> 1, hh = hb & 1u;
        WHalf          wg, wu;
        load_whalf<GF>(grow + (size_t) b * block_bytes<GF>(), hh, wg);
        load_whalf<UF>(urow + (size_t) b * block_bytes<UF>(), hh, wu);
        const uint8_t * ga = act_a + (size_t) hb * 144u;
        uint4           a[4][2];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
#pragma unroll
            for (int p = 0; p < 2; ++p) {
                a[q][p] = *(const uint4 *) (ga + 16u + 32u * q + 16u * p);
            }
        }
        uint4 ds[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ds[i] = *(const uint4 *) (act + ds_off[i] + (size_t) hb * 144u);
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            float ad[8], as[8];
            bool  bad = false;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const uint32_t v = q == 0 ? ds[i].x : q == 1 ? ds[i].y : q == 2 ? ds[i].z : ds[i].w;
                ad[i]            = half_lo(v);
                as[i]            = half_hi(v);
                bad              = bad || !__builtin_isfinite(as[i]);
            }
            if constexpr (!is_signed<GF>() || !is_signed<UF>()) {
                // a non-finite f16 s anywhere in the wave (see top): every s of this sub-block from the int8 values
                // (wave-uniform branch, the WMMA needs every lane)
                if (__builtin_amdgcn_ballot_w32(bad) != 0u) {
                    const kqt_v8i qs = wmma_row_sums(a[q]);
#pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        as[i] = ad[i] * (float) qs[i];
                    }
                }
            }
            const kqt_v8i Dg = wmma_sb<GF>(a[q], wg.b[q]);
            const kqt_v8i Du = wmma_sb<UF>(a[q], wu.b[q]);
            wmma_scale<GF>(accg, Dg, wg.ws[q], wg.wm[q], ad, as);
            wmma_scale<UF>(accu, Du, wu.ws[q], wu.wm[q], ad, as);
        }
    }

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        red[wave][0][(2u * i + h) * 16u + r] = accg[i];
        red[wave][1][(2u * i + h) * 16u + r] = accu[i];
    }
    __syncthreads();
    for (uint32_t o = threadIdx.x; o < 256u; o += 32u * WAVES) {
        const uint32_t t = o >> 4;
        float          v = 0.0f, u = 0.0f;
#pragma unroll
        for (int wv = 0; wv < WAVES; ++wv) {
            v += red[wv][0][o];
            u += red[wv][1][o];
        }
        if (t < T) {
            out[(size_t) t * N + row0 + (o & 15u)] = v / (1.0f + __expf(-v)) * u;
        }
    }
}

// Pairs with an IQ4 side take the de-duplicated / buffer-load kernel; K-quant-only pairs keep kq16_swiglu_wmma.
template <int GF, int UF> constexpr bool wmma16_t2() {
    return !(GF == kQ4K || GF == kQ5K) || !(UF == kQ4K || UF == kQ5K);
}

#include "kqt_tern1_f16.h"

}  // namespace

// Rows per workgroup = RPW * WAVES; N must be a multiple of it. Grid: N / (RPW * WAVES) workgroups of
// 32 * WAVES threads.
//
// mm bindings: q8_1_x4 activation (T rows), weight, addend (f32 [T][N]; any buffer when has_add == 0),
// f32 output [T][N]. Parameters: input size K (multiple of 256), output size N, token count T (1..TM),
// has_add (0/1).
#define KQT_MM_T(NAME, F, TM, RPW, WAVES, U)                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                    \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w, const float * __restrict__ addend,   \
         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T, uint32_t has_add) {                      \
        kq_tokens<F, F, 1, RPW, WAVES, U, TM>(act, w, w, addend, out, K, N, T, has_add);                        \
    }
#define KQT_MM(NAME, F, RPW, WAVES, U) KQT_MM_T(NAME, F, 8u, RPW, WAVES, U)

// swiglu bindings: q8_1_x4 activation (T rows), gate weight, up weight, f32 output [T][N].
// Parameters: K, N, T.
#define KQT_SWIGLU_T(NAME, GF, UF, TM, RPW, WAVES, U)                                                           \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                    \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,  \
         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T) {                                        \
        kq_tokens<GF, UF, 2, RPW, WAVES, U, TM>(act, gate, up, nullptr, out, K, N, T, 0u);                      \
    }
#define KQT_SWIGLU(NAME, GF, UF, RPW, WAVES, U) KQT_SWIGLU_T(NAME, GF, UF, 8u, RPW, WAVES, U)

// Production geometry (rows per wave, waves per workgroup, blocks per lane per step) lives in
// kqt_geometry.h so that this file, the matcher (dispatch-hip-kquant-tokens.cpp) and the bench
// (tools/kquant-tokens-bench.cpp) cannot disagree about the grid a launch has to use.
//
// Swept on Qwen3.8-27B at T=4 with tools/kquant-tokens-bench.cpp, three interleaved rounds per variant, the
// weight stream read once per dispatch (2026-10-21):
//   mm ffn_down Q5_K, 61.3 MB per layer: 211.1 GB/s at 2,8,1 (290.13/290.32/291.19 us), 218.0 GB/s at
//   1,32,1 (280.97/281.10/282.71 us); 2,8,3 291, 2,16,2 304, 1,8,2 316, 4,8,2 320, 1,8,3 336, 1,32,2 360 us.
//   The small-N shape (attn_k Q6_K, N=1024) does not regress at 1,32,1.
//   swiglu iq4xs/iq4xs, 94.7 MB per layer: 203.6 GB/s at 1,8,1 (465.09/465.16/468.03 us), 210.9 GB/s at
//   1,8,2 (447.53/449.08/449.14 us); 1,8,3 463, 2,8,2 470, 2,8,3 471, 1,32,1 479, 2,16,2 490, 1,32,2 501,
//   4,8,2 538 us.
// The two faster variants were then served: llama-server --spec-type draft-mtp, Qwen3.8-27B 4-token verify,
// 3 interleaved rounds of 256-token greedy chats, medians of 3 requests per cell. Both are SLOWER inside the
// real graph, so production stays 2,8,1 / 1,8,1 and the bench numbers above are not a speed-up:
//   mm 1,32,1 + swiglu 1,8,2   code 34.74 -> 33.88, prose 26.86 -> 26.27, short 29.63 -> 28.85 tok/s
//   swiglu 1,8,2 alone         code 34.74 -> 33.98, prose 26.86 -> 26.36, short 29.64 -> 28.96 tok/s
// (output identical to the 2,8,1 / 1,8,1 build in every cell). A back-to-back bench of one kernel does not
// predict these kernels inside a ~1045-dispatch verify graph: 32 rows per workgroup halve the workgroups per
// dispatch and two blocks per lane double the per-lane register arrays, and both cost more when the kernel is
// one of a thousand queued dispatches than the steady-state bandwidth they buy. Sweep in the server, not only
// in the bench.
// The sweep moves only the workgroup shape and the blocks a lane reads per step; the lane-to-weight mapping
// inside a block is unchanged.
#define KQT_MM_GEOMETRY KQT_MM_RPW, KQT_MM_WAVES, KQT_MM_BLOCKS
#define KQT_SW_GEOMETRY KQT_SW_RPW, KQT_SW_WAVES, KQT_SW_BLOCKS
#define KQT16_MM_GEOMETRY KQT16_MM_RPW, KQT16_MM_WAVES, KQT16_MM_BLOCKS
#define KQT16_SW_GEOMETRY KQT16_SW_RPW, KQT16_SW_WAVES, KQT16_SW_BLOCKS
#define KQT_MM_(NAME, F, G) KQT_MM(NAME, F, G)
#define KQT_SWIGLU_(NAME, GF, UF, G) KQT_SWIGLU(NAME, GF, UF, G)
#define KQT16_MM_(NAME, F, G) KQT_MM_T(NAME, F, 16u, G)
// 9..16-token swiglu: the WMMA tile kernel when both formats have one scale per 32-value sub-block, else
// kq_tokens at the same geometry.
#define KQT16_SWIGLU_W(NAME, GF, UF, RPW, WAVES, U)                                                             \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                    \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,  \
         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T) {                                        \
        if constexpr (wmma16_ok<GF>() && wmma16_ok<UF>() && RPW * WAVES == 16) {                                \
            if constexpr (wmma16_t2<GF, UF>()) {                                                              \
                kq16_swiglu_wmma_x<GF, UF, RPW, WAVES>(act, gate, up, out, K, N, T);                            \
            } else {                                                                                            \
                kq16_swiglu_wmma<GF, UF, RPW, WAVES>(act, gate, up, out, K, N, T);                              \
            }                                                                                                   \
        } else {                                                                                                \
            kq_tokens<GF, UF, 2, RPW, WAVES, U, 16u>(act, gate, up, nullptr, out, K, N, T, 0u);                 \
        }                                                                                                       \
    }
#define KQT16_SWIGLU_(NAME, GF, UF, G) KQT16_SWIGLU_W(NAME, GF, UF, G)

KQT_MM_(kqt_mm_q4k, kQ4K, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_q5k, kQ5K, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_q6k, kQ6K, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_iq4xs, kIQ4XS, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_iq4nl, kIQ4NL, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_q3k, kQ3K, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_q80, kQ80, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_nvfp4, kNVFP4, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_q2_0, kQ2_0, KQT_MM_GEOMETRY)

#define KQT_SWIGLU_ROW(G, GN)                                                \
    KQT_SWIGLU_(kqt_swiglu_##GN##_q4k, G, kQ4K, KQT_SW_GEOMETRY)                   \
    KQT_SWIGLU_(kqt_swiglu_##GN##_q5k, G, kQ5K, KQT_SW_GEOMETRY)                   \
    KQT_SWIGLU_(kqt_swiglu_##GN##_q6k, G, kQ6K, KQT_SW_GEOMETRY)                   \
    KQT_SWIGLU_(kqt_swiglu_##GN##_iq4xs, G, kIQ4XS, KQT_SW_GEOMETRY)               \
    KQT_SWIGLU_(kqt_swiglu_##GN##_iq4nl, G, kIQ4NL, KQT_SW_GEOMETRY)              \
    KQT_SWIGLU_(kqt_swiglu_##GN##_q3k, G, kQ3K, KQT_SW_GEOMETRY)

KQT_SWIGLU_ROW(kQ4K, q4k)
KQT_SWIGLU_ROW(kQ5K, q5k)
KQT_SWIGLU_ROW(kQ6K, q6k)
KQT_SWIGLU_ROW(kIQ4XS, iq4xs)
KQT_SWIGLU_ROW(kIQ4NL, iq4nl)
KQT_SWIGLU_ROW(kQ3K, q3k)
// NVFP4 and Q2_0 gate/up pair only with themselves (dispatch-hip-kquant-tokens.cpp self_paired_only)
KQT_SWIGLU_(kqt_swiglu_nvfp4_nvfp4, kNVFP4, kNVFP4, KQT_SW_GEOMETRY)
KQT_SWIGLU_(kqt_swiglu_q2_0_q2_0, kQ2_0, kQ2_0, KQT_SW_GEOMETRY)
// Ternary 2-bit rows (Ternary-Bonsai-2-27B: the exact-ternary Q4_0 file's format-90 copy, PrismML PQ2_0)
KQT_MM_(kqt_mm_t2, kT2, KQT_MM_GEOMETRY)
KQT_MM_(kqt_mm_pq2, kPQ2, KQT_MM_GEOMETRY)
// IQ1_S (engine#2832): plain projections and the gate/up pair, both 1-bit 27B shapes. No t16 variant: the
// exact-activation path is a different (q8_1 `s` as d*sum) contract and IQ1_S has only been proven on the main one.
KQT_MM_(kqt_mm_iq1s, kIQ1S, KQT_MM_GEOMETRY)
KQT_SWIGLU_(kqt_swiglu_iq1s_iq1s, kIQ1S, kIQ1S, KQT_SW_GEOMETRY)
KQT_SWIGLU_(kqt_swiglu_t2_t2, kT2, kT2, KQT_SW_GEOMETRY)
KQT_SWIGLU_(kqt_swiglu_pq2_pq2, kPQ2, kPQ2, KQT_SW_GEOMETRY)

// 9..16 tokens (DFlash2 verify blocks): the same kernels with 16 accumulators per row, geometry KQT16_* in
// kqt_geometry.h.
KQT16_MM_(kqt_mm_q4k_t16, kQ4K, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_q5k_t16, kQ5K, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_q6k_t16, kQ6K, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_iq4xs_t16, kIQ4XS, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_iq4nl_t16, kIQ4NL, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_q3k_t16, kQ3K, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_q80_t16, kQ80, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_nvfp4_t16, kNVFP4, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_q2_0_t16, kQ2_0, KQT16_MM_GEOMETRY)

#define KQT16_SWIGLU_ROW(G, GN)                                                 \
    KQT16_SWIGLU_(kqt_swiglu_##GN##_q4k_t16, G, kQ4K, KQT16_SW_GEOMETRY)       \
    KQT16_SWIGLU_(kqt_swiglu_##GN##_q5k_t16, G, kQ5K, KQT16_SW_GEOMETRY)       \
    KQT16_SWIGLU_(kqt_swiglu_##GN##_q6k_t16, G, kQ6K, KQT16_SW_GEOMETRY)       \
    KQT16_SWIGLU_(kqt_swiglu_##GN##_iq4xs_t16, G, kIQ4XS, KQT16_SW_GEOMETRY)   \
    KQT16_SWIGLU_(kqt_swiglu_##GN##_iq4nl_t16, G, kIQ4NL, KQT16_SW_GEOMETRY)   \
    KQT16_SWIGLU_(kqt_swiglu_##GN##_q3k_t16, G, kQ3K, KQT16_SW_GEOMETRY)

KQT16_SWIGLU_ROW(kQ4K, q4k)
KQT16_SWIGLU_ROW(kQ5K, q5k)
KQT16_SWIGLU_ROW(kQ6K, q6k)
KQT16_SWIGLU_ROW(kIQ4XS, iq4xs)
KQT16_SWIGLU_ROW(kIQ4NL, iq4nl)
KQT16_SWIGLU_ROW(kQ3K, q3k)
KQT16_SWIGLU_(kqt_swiglu_nvfp4_nvfp4_t16, kNVFP4, kNVFP4, KQT16_SW_GEOMETRY)
KQT16_SWIGLU_(kqt_swiglu_q2_0_q2_0_t16, kQ2_0, kQ2_0, KQT16_SW_GEOMETRY)
KQT16_MM_(kqt_mm_t2_t16, kT2, KQT16_MM_GEOMETRY)
KQT16_MM_(kqt_mm_pq2_t16, kPQ2, KQT16_MM_GEOMETRY)
KQT16_SWIGLU_(kqt_swiglu_t2_t2_t16, kT2, kT2, KQT16_SW_GEOMETRY)
KQT16_SWIGLU_(kqt_swiglu_pq2_pq2_t16, kPQ2, kPQ2, KQT16_SW_GEOMETRY)

// One-token ternary rows with an f16 activation read from the f32 input (kernels/kqt_tern1_f16.h): K <= 8192, and
// _k20 K <= 20480 (the LDS size class).
KQT1H_MM(kqt1h_mm_t2, kT2, KQT1H_KMAX_S)
KQT1H_MM(kqt1h_mm_pq2, kPQ2, KQT1H_KMAX_S)
KQT1H_MM(kqt1h_mm_t2_k20, kT2, KQT1H_KMAX_L)
KQT1H_MM(kqt1h_mm_pq2_k20, kPQ2, KQT1H_KMAX_L)
KQT1H_SWIGLU(kqt1h_swiglu_t2_t2, kT2, KQT1H_KMAX_S)
KQT1H_SWIGLU(kqt1h_swiglu_pq2_pq2, kPQ2, KQT1H_KMAX_S)
KQT1H_SWIGLU(kqt1h_swiglu_t2_t2_k20, kT2, KQT1H_KMAX_L)
KQT1H_SWIGLU(kqt1h_swiglu_pq2_pq2_k20, kPQ2, KQT1H_KMAX_L)

#ifdef KQT_SWEEP
// Geometry sweep variants (tools/kquant-tokens-bench.cpp): rows per wave, waves, blocks per lane per step.
KQT_MM(kqt_mm_q5k_r1w8u1, kQ5K, 1, 8, 1)
KQT_MM(kqt_mm_q5k_r1w8u2, kQ5K, 1, 8, 2)
KQT_MM(kqt_mm_q5k_r2w8u1, kQ5K, 2, 8, 1)
KQT_MM(kqt_mm_q5k_r2w8u2, kQ5K, 2, 8, 2)
KQT_MM(kqt_mm_q5k_r4w8u1, kQ5K, 4, 8, 1)
KQT_MM(kqt_mm_q5k_r1w16u2, kQ5K, 1, 16, 2)
KQT_MM(kqt_mm_q5k_r2w4u1, kQ5K, 2, 4, 1)
KQT_MM(kqt_mm_q5k_r1w4u2, kQ5K, 1, 4, 2)
KQT_SWIGLU(kqt_swiglu_q5k_q5k_r1w8u1, kQ5K, kQ5K, 1, 8, 1)
KQT_SWIGLU(kqt_swiglu_q5k_q5k_r1w8u2, kQ5K, kQ5K, 1, 8, 2)
KQT_SWIGLU(kqt_swiglu_q5k_q5k_r2w8u1, kQ5K, kQ5K, 2, 8, 1)
KQT_SWIGLU(kqt_swiglu_q5k_q5k_r1w16u1, kQ5K, kQ5K, 1, 16, 1)
KQT_SWIGLU(kqt_swiglu_q5k_q5k_r1w4u1, kQ5K, kQ5K, 1, 4, 1)
// 16-token variants (symbol suffix _t16_r<RPW>w<WAVES>u<U>)
KQT_MM_T(kqt_mm_q5k_t16_r1w8u1, kQ5K, 16u, 1, 8, 1)
KQT_MM_T(kqt_mm_q5k_t16_r2w8u1, kQ5K, 16u, 2, 8, 1)
KQT_MM_T(kqt_mm_q5k_t16_r4w8u1, kQ5K, 16u, 4, 8, 1)
KQT_MM_T(kqt_mm_q5k_t16_r2w4u1, kQ5K, 16u, 2, 4, 1)
KQT_MM_T(kqt_mm_q5k_t16_r4w4u1, kQ5K, 16u, 4, 4, 1)
KQT_MM_T(kqt_mm_q5k_t16_r1w32u1, kQ5K, 16u, 1, 32, 1)
KQT_SWIGLU_T(kqt_swiglu_q5k_q5k_t16_r1w8u1, kQ5K, kQ5K, 16u, 1, 8, 1)
KQT_SWIGLU_T(kqt_swiglu_q5k_q5k_t16_r2w8u1, kQ5K, kQ5K, 16u, 2, 8, 1)
KQT_SWIGLU_T(kqt_swiglu_q5k_q5k_t16_r2w4u1, kQ5K, kQ5K, 16u, 2, 4, 1)
KQT_SWIGLU_T(kqt_swiglu_q5k_q5k_t16_r1w4u1, kQ5K, kQ5K, 16u, 1, 4, 1)
KQT_SWIGLU_T(kqt_swiglu_iq4xs_iq4xs_t16_r1w8u1, kIQ4XS, kIQ4XS, 16u, 1, 8, 1)
KQT_SWIGLU_T(kqt_swiglu_iq4xs_iq4xs_t16_r2w8u1, kIQ4XS, kIQ4XS, 16u, 2, 8, 1)
#endif
