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
// x is f16 [T][K] (row stride in_nb_t elements). Weights are unmodified GGUF rows (w_nb_n bytes per row),
// or for Q4_K optionally HRX's resident "q4k-packed-k256-row64" layout (16-byte fields of 64 rows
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
// ahead. Grid: x = row tiles (consecutive workgroups share weight columns), y = column tiles.

#include <hip/hip_runtime.h>
#include <stdint.h>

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

#define KS     64            // K per step
#define KS_PAD 8             // f16 padding per LDS row


struct DpParams {
    uint32_t K, N, T, in_nb_t, out_nb_t, w_nb_n;
};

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
template <> struct Raw<DP_Q3_K>     { uint32_t hm[8], q[8], sc[3], d; };  // 2-byte aligned fields re-aligned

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
    } else if constexpr (FMT == DP_Q8_0) {
        ld_dw_aligned(row + (size_t) s * 68, r.w);
    } else if constexpr (FMT == DP_IQ4_XS) {
        const uint8_t * sb = row + (size_t) (s >> 2) * 136;
        const uint32_t  p  = s & 3;
        r.d_sh             = *(const uint32_t *) sb;        // d, scales_h
        r.sl               = *(const uint32_t *) (sb + 4);  // scales_l[4]
        const uint2 * q    = (const uint2 *) (sb + 8 + 32 * p);
        const uint2   a = q[0], b = q[1], c = q[2], d = q[3];
        r.q0               = make_uint4(a.x, a.y, b.x, b.y);
        r.q1               = make_uint4(c.x, c.y, d.x, d.y);
    } else {  // IQ4_NL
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
template <int FMT, int MT, int NW, int NF, bool SWIGLU, bool SB>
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
    const uint32_t m0    = blockIdx.x * MT;
    const uint32_t n0    = blockIdx.y * NT;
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
        load_stage<MT, THREADS, PER_THR>(stage, x, m0, s + 1 < steps ? s + 1 : s, tid, p);
        Prep cur[NU];
        #pragma unroll
        for (int u = 0; u < NU; ++u) {
            prepare<FMT>(raw[u], s, cur[u]);
            raw[u] = fetch<FMT>(wrow[u], s + 1 < steps ? s + 1 : s);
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
            return (is_fa == lower ? accx[i][u][e] : accy[i][u][e]);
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
                    const float g = frag(i, c, e);
                    const float v = g / (1.0f + __expf(-g)) * frag(i, NF + c, e);
                    out[o]        = v;
                    out16[o]      = (_Float16) __builtin_fminf(__builtin_fmaxf(v, -65504.0f), 65504.0f);
                } else {
                    float v = frag(i, c, e);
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

// out = W x (+ bias[n]) (+ residual laid out like out); bias / residual are bound in every dispatch and
// read only when has_bias / has_residual.
#define DP_MM(NAME, FMT, MT, NW, NF, SB)                                                                          \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                    \
    NAME(const _Float16 * __restrict__ x, const uint8_t * __restrict__ w, const float * bias,                \
         const float * residual, float * out, DP_ARGS, uint32_t has_bias, uint32_t has_residual) {          \
        const DpParams p = { K, N, T, in_nb_t, out_nb_t, w_nb_n };                                           \
        dense_gemm<FMT, MT, NW, NF, false, SB>(x, w, nullptr, has_bias ? bias : nullptr,                         \
                                           has_residual ? residual : nullptr, out, nullptr, p);             \
    }

#define DP_SWIGLU(NAME, FMT, MT, NW, NF, SB)                                                                        \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                    \
    NAME(const _Float16 * __restrict__ x, const uint8_t * __restrict__ w_gate,                               \
         const uint8_t * __restrict__ w_up, float * __restrict__ out, _Float16 * __restrict__ out16, DP_ARGS) { \
        const DpParams p = { K, N, T, in_nb_t, out_nb_t, w_nb_n };                                           \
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
    X(q3_k, DP_Q3_K)

// <fmt>_m<rows>_w<waves>_f<column fragments per wave>[_sb: B lane-half pairs]
#define DP_INST(fname, FMT)                                                         \
    DP_MM(hrx_dp_mm_##fname##_m64_w4_f2, FMT, 64, 4, 2, false)               \
    DP_MM(hrx_dp_mm_##fname##_m64_w8_f2_sb, FMT, 64, 8, 2, true)             \
    DP_MM(hrx_dp_mm_##fname##_m128_w4_f1, FMT, 128, 4, 1, false)             \
    DP_MM(hrx_dp_mm_##fname##_m128_w8_f1, FMT, 128, 8, 1, false)             \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m128_w8_f1, FMT, 128, 8, 1, false)     \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m128_w8_f1_sb, FMT, 128, 8, 1, true)   \
    DP_SWIGLU(hrx_dp_swiglu_##fname##_m64_w8_f1_sb, FMT, 64, 8, 1, true)

DP_FORMATS(DP_INST)

// x (f32, n elements) -> f16, for the matmuls' shared f16 activation copy. Four elements per thread; any n.
extern "C" __global__ void __launch_bounds__(256) hrx_dp_f32_to_f16(const float * __restrict__ x, _Float16 * __restrict__ y,
                                                                    uint32_t n) {
    const uint32_t i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i + 4 <= n) {
        const float4 v = *(const float4 *) (x + i);
        const half2v a = { (_Float16) v.x, (_Float16) v.y }, b = { (_Float16) v.z, (_Float16) v.w };
        *(uint2 *) (y + i) = make_uint2(__builtin_bit_cast(uint32_t, a), __builtin_bit_cast(uint32_t, b));
    } else {
        for (uint32_t k = i; k < n; ++k) {
            y[k] = (_Float16) x[k];
        }
    }
}
