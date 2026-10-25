// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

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

#include "kqt_geometry.h"
#include "hrx_build_metadata.h"
#include "nvfp4_decode.h"
#include "q2_0_decode.h"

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

template <int F> constexpr uint32_t block_bytes() {
    return F == kQ4K ? 144u : F == kQ5K ? 176u : F == kQ6K ? 210u : F == kIQ4XS ? 136u : F == kQ3K ? 110u :
           F == kQ80 ? 272u : F == kQ2_0 ? 72u : F == kT2 || F == kPQ2 ? 68u : 144u;  // NVFP4: four 36-byte super blocks
}

template <int F> constexpr bool is_signed() {
    return F == kQ6K || F == kIQ4XS || F == kIQ4NL || F == kQ3K || F == kQ80 || F == kNVFP4 || F == kQ2_0 || F == kT2 ||
           F == kPQ2;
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

template <int F> __device__ __forceinline__ Lane unpack(const Raw & r, uint32_t s) {
    Lane           l;
    const uint32_t q[4] = { r.b.x, r.b.y, r.b.z, r.b.w };
    if constexpr (F == kQ4K || F == kQ5K) {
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
        kq_scale_min(r.a.y, r.a.z, r.a.w, 2u * j, sc_lo, m_lo);
        kq_scale_min(r.a.y, r.a.z, r.a.w, 2u * j + 1u, sc_hi, m_hi);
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
    } else if constexpr (F == kQ2_0 || F == kT2 || F == kPQ2) {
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

template <int F> __device__ __forceinline__ float lane_dot(const Lane & l, const Act & a) {
    const uint32_t alo[4] = { a.lo.x, a.lo.y, a.lo.z, a.lo.w };
    const uint32_t ahi[4] = { a.hi.x, a.hi.y, a.hi.z, a.hi.w };
    int            i_lo = 0, i_hi = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        i_lo = __builtin_amdgcn_sudot4(true, (int) alo[w], is_signed<F>(), (int) l.lo[w], i_lo, false);
        i_hi = __builtin_amdgcn_sudot4(true, (int) ahi[w], is_signed<F>(), (int) l.hi[w], i_hi, false);
    }
    float v = l.slo * half_lo(a.ds_lo) * (float) i_lo + l.shi * half_lo(a.ds_hi) * (float) i_hi;
    if constexpr (!is_signed<F>()) {
        // each lane holds half of a 32-value sub-block: half of its min term (s = d * sum(q) of the block)
        v -= 0.5f * (l.mlo * half_hi(a.ds_lo) + l.mhi * half_hi(a.ds_hi));
    }
    return v;
}

// RPW rows of format F per wave (and, for swiglu, RPW rows of format UF of the up weight), WAVES waves
// per workgroup, U blocks per lane per loop step, up to TM tokens. G = 1: plain projection; G = 2: gate/up +
// SwiGLU. Each token has its own accumulator and the same operation order whatever TM is.
template <int F, int UF, int G, int RPW, int WAVES, int U, uint32_t TM>
__device__ __forceinline__ void kq_tokens(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w0,
                                          const uint8_t * __restrict__ w1, const float * __restrict__ addend,
                                          float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T,
                                          uint32_t has_add) {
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
        Lane l0[U][RPW], l1[U][RPW];
#pragma unroll
        for (int k = 0; k < U; ++k) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                l0[k][r] = unpack<F>(raw0[k][r], s);
                if constexpr (G == 2) {
                    l1[k][r] = unpack<UF>(raw1[k][r], s);
                }
            }
        }
        if constexpr (TM <= 8) {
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
                        acc0[r][t] += lane_dot<F>(l0[k][r], a0);
                    }
                    if constexpr (G == 2) {
                        Act a1 = a0;
                        if constexpr (seg_class<F>() != seg_class<UF>()) {
                            a1 = load_act(grp + (vlo1 >> 7) * 144u, vlo1 & 127u, vhi1 & 127u);
                        }
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc1[r][t] += lane_dot<UF>(l1[k][r], a1);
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
            static_assert(TM % TG == 0, "token groups must tile TM");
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
#pragma unroll
                    for (uint32_t j = 0; j < TG; ++j) {
                        const uint32_t  t   = t0 + j < T ? t0 + j : T - 1u;
                        const uint8_t * grp = act + t * act_row + (size_t) (2u * bs[k]) * 144u;
                        a0[j]               = load_act(grp + (vlo0 >> 7) * 144u, vlo0 & 127u, vhi0 & 127u);
                        if constexpr (G == 2 && seg_class<F>() != seg_class<UF>()) {
                            a1[j] = load_act(grp + (vlo1 >> 7) * 144u, vlo1 & 127u, vhi1 & 127u);
                        }
                    }
#pragma unroll
                    for (uint32_t j = 0; j < TG; ++j) {
#pragma unroll
                        for (int r = 0; r < RPW; ++r) {
                            acc0[r][t0 + j] += lane_dot<F>(l0[k][r], a0[j]);
                        }
                        if constexpr (G == 2) {
                            const Act & b = seg_class<F>() != seg_class<UF>() ? a1[j] : a0[j];
#pragma unroll
                            for (int r = 0; r < RPW; ++r) {
                                acc1[r][t0 + j] += lane_dot<UF>(l1[k][r], b);
                            }
                        }
                    }
                }
            }
        }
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
}

}  // namespace

// Rows per workgroup = RPW * WAVES; N must be a multiple of it. Grid: N / (RPW * WAVES) workgroups of
// 32 * WAVES threads.
//
// mm bindings: q8_1_x4 activation (T rows), weight, addend (f32 [T][N]; any buffer when has_add == 0),
// f32 output [T][N]. Parameters: input size K (multiple of 256), output size N, token count T (1..TM),
// has_add (0/1).
#define KQT_MM_T(NAME, F, TM, RPW, WAVES, U)                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                    \
    NAME(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w, const float * __restrict__ addend,   \
         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T, uint32_t has_add) {                      \
        kq_tokens<F, F, 1, RPW, WAVES, U, TM>(act, w, w, addend, out, K, N, T, has_add);                        \
    }
#define KQT_MM(NAME, F, RPW, WAVES, U) KQT_MM_T(NAME, F, 8u, RPW, WAVES, U)

// swiglu bindings: q8_1_x4 activation (T rows), gate weight, up weight, f32 output [T][N].
// Parameters: K, N, T.
#define KQT_SWIGLU_T(NAME, GF, UF, TM, RPW, WAVES, U)                                                           \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                    \
    NAME(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,  \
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
#define KQT16_SWIGLU_(NAME, GF, UF, G) KQT_SWIGLU_T(NAME, GF, UF, 16u, G)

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
