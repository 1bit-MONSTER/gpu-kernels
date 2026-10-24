// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// Routed-expert matrix-vector product (GGML_OP_MUL_MAT_ID) for decode: a few tokens, each routed to
// route_count experts, native GGUF expert weights (Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, MXFP4, IQ4_NL, IQ3_S), f32 activations and
// output (and NVFP4 / Q2_0). Also a fused gate/up + SwiGLU variant: out = silu(gate . x) * (up . x).
//
// Layouts (ggml):
//   w      [expert_count][output_size][input_size / block_elems] blocks, rows contiguous
//   x      f32 [token_count][input_rows][input_size]; input_rows is 1 (shared) or route_count
//   ids    i32, ids[token * route_stride + route] = expert
//   dst    f32 [token_count][route_count][output_size]
//
// Grid (ceil(output_size / rows_per_workgroup), route_count, token_count), 128 threads (4 wave32).
// Each workgroup quantizes its activation row once into LDS as int8 with one f32 scale per 32
// values (amax / 127), then every lane takes 32-weight units of a row and dots them against the
// staged activation with v_dot4 (int8 x int8 / uint8 x int8). A unit is one Q8_0 / MXFP4 block,
// or one eighth of a Q4_K / Q6_K superblock. 2^lanes_per_row_log2 lanes (16 or 32) share a row; a
// lane group owns R rows at a time so their loads are in flight together. Rows per workgroup =
// 4 waves * (32 / lanes_per_row) * R.
//
// Launch parameters are uint32 (HRX); no gridDim / blockDim use, so the code object needs no
// hidden kernel arguments.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"

namespace moe_decode {

constexpr uint32_t kWaves   = 4;
constexpr uint32_t kThreads = kWaves * 32;
constexpr uint32_t kMaxK    = 8192;  // longest activation row staged in LDS

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint32_t ld32(const uint8_t * p) {
    uint32_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), 4);
    return v;
}

__device__ __forceinline__ u32x2 ld64(const uint8_t * p) {
    u32x2 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), 8);
    return v;
}

__device__ __forceinline__ u32x4 ld128(const uint8_t * p) {
    u32x4 v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), 16);
    return v;
}

__device__ __forceinline__ uint16_t ld16(const uint8_t * p) {
    uint16_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 2), 2);
    return v;
}

__device__ __forceinline__ float f16_to_f32(uint16_t bits) {
    return (float) __builtin_bit_cast(_Float16, bits);
}

// bytes [shift, shift + 4) of the little-endian pair (lo, hi)
__device__ __forceinline__ uint32_t realign(uint32_t lo, uint32_t hi, uint32_t shift) {
    return __builtin_amdgcn_alignbyte(hi, lo, shift);
}

// signed int8x4 . signed int8x4 + c
__device__ __forceinline__ int dot_ss(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, c, false);
}

// unsigned int8x4 . signed int8x4 + c
__device__ __forceinline__ int dot_us(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(false, (int) a, true, (int) b, c, false);
}

// ---- weight formats: unit(row, u) = sum over weights [32u, 32u + 32) of w * x_q8 ----------

struct Q8_0 {
    static constexpr uint32_t kBlockElems = 32;
    static constexpr uint32_t kBlockBytes = 34;  // f16 d, int8 q[32]

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk   = row + u * kBlockBytes;
        const uint8_t * qs    = blk + 2;
        const uint32_t  shift = (uint32_t) (uintptr_t) qs & 3u;
        const uint8_t * a     = qs - shift;
        const u32x4     w0    = ld128(a);
        const u32x4     w1    = ld128(a + 16);
        const uint32_t  w8    = shift ? ld32(a + 32) : 0u;  // stays inside the dword holding the block end
        const uint32_t  dw[9] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w8 };
        const uint32_t * aq   = s_q + u * 8;
        int acc = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc = dot_ss(realign(dw[i], dw[i + 1], shift), aq[i], acc);
        }
        return f16_to_f32(ld16(blk)) * s_d[u] * (float) acc;
    }
};

struct MXFP4 {
    static constexpr uint32_t kBlockElems = 32;
    static constexpr uint32_t kBlockBytes = 17;  // e8m0 exponent, 16 bytes of e2m1 nibble pairs

    // e2m1 code -> 2 * value as int8, via two 8-entry byte permutes and a sign select
    __device__ __forceinline__ static uint32_t lookup(uint32_t codes) {
        const uint32_t mag  = codes & 0x07070707u;
        const uint32_t pos  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);  // 0 1 2 3 4 6 8 12
        const uint32_t neg  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);  // negated
        const uint32_t mask = ((codes >> 3) & 0x01010101u) * 0xFFu;
        return (neg & mask) | (pos & ~mask);
    }

    // 2^(e - 128): the e8m0 scale halved, because the lookup doubled the e2m1 values
    __device__ __forceinline__ static float scale(uint32_t e) {
        const uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1) << 23);
        return __builtin_bit_cast(float, bits);
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk   = row + u * kBlockBytes;
        const uint8_t * qs    = blk + 1;
        const uint32_t  shift = (uint32_t) (uintptr_t) qs & 3u;
        const uint8_t * a     = qs - shift;
        const u32x4     w0    = ld128(a);
        const uint32_t  w4    = shift ? ld32(a + 16) : 0u;
        const uint32_t  dw[5] = { w0.x, w0.y, w0.z, w0.w, w4 };
        const uint32_t * aq   = s_q + u * 8;
        int acc = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = realign(dw[i], dw[i + 1], shift);
            acc = dot_ss(lookup(q), aq[i], acc);             // low nibbles: weights 4i..4i+3
            acc = dot_ss(lookup(q >> 4), aq[4 + i], acc);    // high nibbles: weights 16+4i..
        }
        return scale(blk[0]) * s_d[u] * (float) acc;
    }
};

// NVFP4 (ggml type 40): a 64-value super-block of four 16-value groups, one UE4M3 scale per group
// (ggml_ue4m3_to_fp32, i.e. halved because lookup() returns 2 x the e2m1 value) and 32 bytes of packed
// e2m1 nibbles, one byte per position pair: low nibble = position j, high nibble = position j + 8 within
// the group, groups laid out back to back. 36-byte blocks keep every row and every block 4-byte
// aligned, so unlike MXFP4 the loads need no realign.
struct NVFP4 {
    static constexpr uint32_t kBlockElems = 64;
    static constexpr uint32_t kBlockBytes = 36;  // UE4M3 d[4], then qs[32]

    // ggml_ue4m3_to_fp32: unsigned e4m3, subnormal at exp 0, 0 and 0x7F map to zero, halved for the LUT
    __device__ __forceinline__ static float group_scale(uint8_t x) {
        if (x == 0 || x == 0x7F) {
            return 0.0f;
        }
        const int exp = (x >> 3) & 0xF;
        const int man = x & 0x7;
        // ldexpf(man, -9) for the subnormal range, ldexpf(1 + man/8, exp - 7) otherwise: both are exact
        // for these magnitudes, so the scale is bit-identical to ggml_ue4m3_to_fp32
        if (exp == 0) {
            return (float) man * (1.0f / 1024.0f);   // ldexpf(man, -9) then the LUT halving
        }
        const float pow2 = __builtin_bit_cast(float, static_cast<uint32_t>(exp + 120) << 23);
        return (1.0f + (float) man * 0.125f) * pow2 * 0.5f;
    }

    // 32 values = half a super-block: groups 2 * (u & 1) and 2 * (u & 1) + 1, each with its own scale
    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk = row + (u >> 1) * kBlockBytes;
        const uint32_t  g   = 2u * (u & 1u);
        const uint8_t * qs  = blk + 4 + 8u * g;
        const uint32_t  q0  = ld32(qs), q1 = ld32(qs + 4), q2 = ld32(qs + 8), q3 = ld32(qs + 12);
        const uint32_t * aq = s_q + u * 8;
        int lo = 0, hi = 0;
        lo = dot_ss(MXFP4::lookup(q0), aq[0], lo);        // positions 0..3
        lo = dot_ss(MXFP4::lookup(q1), aq[1], lo);        // 4..7
        lo = dot_ss(MXFP4::lookup(q0 >> 4), aq[2], lo);   // 8..11
        lo = dot_ss(MXFP4::lookup(q1 >> 4), aq[3], lo);   // 12..15
        hi = dot_ss(MXFP4::lookup(q2), aq[4], hi);        // 16..19
        hi = dot_ss(MXFP4::lookup(q3), aq[5], hi);        // 20..23
        hi = dot_ss(MXFP4::lookup(q2 >> 4), aq[6], hi);   // 24..27
        hi = dot_ss(MXFP4::lookup(q3 >> 4), aq[7], hi);   // 28..31
        return (group_scale(blk[g]) * (float) lo + group_scale(blk[g + 1]) * (float) hi) * s_d[u];
    }
};

// Q2_0 (ggml GGML_TYPE_Q2_0): 64-value blocks of 18 bytes, f16 d then qs[16]; element j is bits 2 (j % 4) of
// qs[j / 4] and its value d * (code - 1). The 32-value unit u is half u & 1 of block u >> 1: the 8 code bytes
// at block + 2 + 8 (u & 1). Blocks are 2-byte aligned, so the code bytes are re-aligned from the aligned
// dwords around them (never past the dword holding the unit's last byte).
struct Q2_0 {
    static constexpr uint32_t kBlockElems = 64;
    static constexpr uint32_t kBlockBytes = 18;

    __device__ __forceinline__ static uint32_t spread(uint32_t x) {
        x &= 0xFFu;
        return (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
    }

    // one code byte (four elements) -> four int8 values code - 1
    __device__ __forceinline__ static uint32_t values(uint32_t q, uint32_t i) {
        return __builtin_amdgcn_perm(0u, 0x020100FFu, spread(q >> (8u * i)));
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk   = row + (u >> 1) * kBlockBytes;
        const uint8_t * qs    = blk + 2 + 8u * (u & 1u);
        const uint32_t  shift = (uint32_t) (uintptr_t) qs & 3u;
        const uint8_t * a     = qs - shift;
        const u32x2     w01   = ld64(a);
        const uint32_t  w2    = shift ? ld32(a + 8) : 0u;
        const uint32_t  q0    = realign(w01.x, w01.y, shift);
        const uint32_t  q1    = realign(w01.y, w2, shift);
        const uint32_t * aq   = s_q + u * 8;
        int acc = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            acc = dot_ss(values(q0, i), aq[i], acc);      // elements 4i..4i+3
            acc = dot_ss(values(q1, i), aq[4 + i], acc);  // elements 16+4i..
        }
        return f16_to_f32(ld16(blk)) * s_d[u] * (float) acc;
    }
};

struct Q4_K {
    static constexpr uint32_t kBlockElems = 256;
    static constexpr uint32_t kBlockBytes = 144;  // f16 d, f16 dmin, 12 bytes 6-bit scales/mins, qs[128]

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk = row + (u >> 3) * kBlockBytes;
        const uint32_t  j   = u & 7;
        const uint32_t  c   = j >> 1;  // 64-weight chunk: low nibbles = sub-block 2c, high = 2c + 1
        const uint32_t  h   = j & 1;   // which 16 bytes of the chunk's 32
        const uint32_t  dm  = ld32(blk);
        const u32x2     s01 = ld64(blk + 4);
        const uint32_t  s2  = ld32(blk + 12);
        const u32x4     q   = ld128(blk + 16 + 32 * c + 16 * h);

        // 6-bit scales and mins, four sub-blocks per word
        const uint32_t sc_lo = s01.x & 0x3F3F3F3Fu;
        const uint32_t m_lo  = s01.y & 0x3F3F3F3Fu;
        const uint32_t sc_hi = (s2 & 0x0F0F0F0Fu) | ((s01.x >> 2) & 0x30303030u);
        const uint32_t m_hi  = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s01.y >> 2) & 0x30303030u);
        const uint32_t scw   = c < 2 ? sc_lo : sc_hi;
        const uint32_t mw    = c < 2 ? m_lo : m_hi;
        const uint32_t sh    = 16 * (c & 1);
        const float    sc0 = (float) ((scw >> sh) & 0xFF), sc1 = (float) ((scw >> (sh + 8)) & 0xFF);
        const float    m0 = (float) ((mw >> sh) & 0xFF), m1 = (float) ((mw >> (sh + 8)) & 0xFF);

        const uint32_t   ab0 = (u >> 3) * 8 + 2 * c;
        const uint32_t * a0  = s_q + ab0 * 8 + 4 * h;
        const uint32_t * a1  = a0 + 8;
        const uint32_t   qw[4] = { q.x, q.y, q.z, q.w };
        int dot0 = 0, dot1 = 0, sum0 = 0, sum1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot0 = dot_us(qw[i] & 0x0F0F0F0Fu, a0[i], dot0);
            dot1 = dot_us((qw[i] >> 4) & 0x0F0F0F0Fu, a1[i], dot1);
            sum0 = dot_ss(0x01010101u, a0[i], sum0);
            sum1 = dot_ss(0x01010101u, a1[i], sum1);
        }
        const float d    = f16_to_f32((uint16_t) dm);
        const float dmin = f16_to_f32((uint16_t) (dm >> 16));
        return s_d[ab0] * (d * sc0 * (float) dot0 - dmin * m0 * (float) sum0) +
               s_d[ab0 + 1] * (d * sc1 * (float) dot1 - dmin * m1 * (float) sum1);
    }
};

struct Q6_K {
    static constexpr uint32_t kBlockElems = 256;
    static constexpr uint32_t kBlockBytes = 210;  // ql[128], qh[64], int8 scales[16], f16 d

    __device__ __forceinline__ static u32x2 ld64_shifted(const uint8_t * a, uint32_t shift) {
        const u32x2    w  = ld64(a);
        const uint32_t w2 = shift ? ld32(a + 8) : 0u;
        return u32x2{ realign(w.x, w.y, shift), realign(w.y, w2, shift) };
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk   = row + (u >> 3) * kBlockBytes;
        const uint32_t  j     = u & 7;
        const uint32_t  n     = j >> 2;        // 128-weight half
        const uint32_t  l0    = 8 * (j & 3);   // 8 positions l0..l0+7 of the half's 32
        const uint32_t  shift = (uint32_t) (uintptr_t) blk & 3u;
        const uint8_t * a     = blk - shift;
        const u32x2     qla   = ld64_shifted(a + 64 * n + l0, shift);        // ql[l]      (groups 0, 2)
        const u32x2     qlb   = ld64_shifted(a + 64 * n + l0 + 32, shift);   // ql[l + 32] (groups 1, 3)
        const u32x2     qh    = ld64_shifted(a + 128 + 32 * n + l0, shift);
        const u32x2     scw   = ld64_shifted(a + 192 + 8 * n, shift);        // scales[8n .. 8n + 7]
        const uint32_t  is    = l0 >> 4;
        const uint32_t   ab = (u >> 3) * 8 + 4 * n;  // activation block of group 0
        const uint32_t * aq = s_q + ab * 8 + (l0 >> 2);
        float acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const u32x2 l     = (k & 1) ? qlb : qla;
            const uint32_t nb = 4 * (k >> 1);
            int dot = 0, sum = 0;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const uint32_t lw = i ? l.y : l.x;
                const uint32_t hw = i ? qh.y : qh.x;
                const uint32_t qv = ((lw >> nb) & 0x0F0F0F0Fu) | (((hw >> (2 * k)) & 0x03030303u) << 4);
                dot = dot_us(qv, aq[k * 8 + i], dot);
                sum = dot_ss(0x01010101u, aq[k * 8 + i], sum);
            }
            const uint32_t sidx = is + 2 * k;  // 0..7
            const uint32_t sw   = sidx < 4 ? scw.x : scw.y;
            const float    sc   = (float) (int8_t) (sw >> (8 * (sidx & 3)));
            acc += s_d[ab + k] * sc * (float) (dot - 32 * sum);
        }
        return f16_to_f32(ld16(blk + 208)) * acc;
    }
};

// ---- activation staging -----------------------------------------------------------------

// Q5_1 (Flash-Next routed ffn_down): value = d * q + m, q = 4 low bits | 1 high bit from qh
struct Q5_1 {
    static constexpr uint32_t kBlockElems = 32;
    static constexpr uint32_t kBlockBytes = 24;  // f16 d, f16 m, u32 qh, qs[16]

    // bits i..i+3 of qh -> bit 4 of four bytes
    __device__ __forceinline__ static uint32_t high4(uint32_t qh, uint32_t i) {
        const uint32_t b = (qh >> i) & 0xFu;
        return ((b & 1u) | ((b & 2u) << 7) | ((b & 4u) << 14) | ((b & 8u) << 21)) << 4;
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t *  blk = row + u * kBlockBytes;
        const uint32_t   dm  = ld32(blk);
        const uint32_t   qh  = ld32(blk + 4);
        const u32x4      q   = ld128(blk + 8);
        const uint32_t   qw[4] = { q.x, q.y, q.z, q.w };
        const uint32_t * aq  = s_q + u * 8;
        int dot = 0, sum = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            dot = dot_us((qw[i] & 0x0F0F0F0Fu) | high4(qh, 4 * i), aq[i], dot);             // weights 4i..
            dot = dot_us(((qw[i] >> 4) & 0x0F0F0F0Fu) | high4(qh, 16 + 4 * i), aq[4 + i], dot);  // 16 + 4i..
            sum = dot_ss(0x01010101u, aq[i], sum);
            sum = dot_ss(0x01010101u, aq[4 + i], sum);
        }
        return s_d[u] * (f16_to_f32((uint16_t) dm) * (float) dot + f16_to_f32((uint16_t) (dm >> 16)) * (float) sum);
    }
};

// Q5_K: the Q4_K layout plus qh[32]; bit 2c of qh[l] tops sub-block 2c, bit 2c + 1 sub-block 2c + 1
struct Q5_K {
    static constexpr uint32_t kBlockElems = 256;
    static constexpr uint32_t kBlockBytes = 176;  // f16 d, f16 dmin, scales[12], qh[32], qs[128]

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk = row + (u >> 3) * kBlockBytes;
        const uint32_t  j   = u & 7;
        const uint32_t  c   = j >> 1;
        const uint32_t  h   = j & 1;
        const uint32_t  dm  = ld32(blk);
        const u32x2     s01 = ld64(blk + 4);
        const uint32_t  s2  = ld32(blk + 12);
        const u32x4     qhv = ld128(blk + 16 + 16 * h);
        const u32x4     q   = ld128(blk + 48 + 32 * c + 16 * h);

        const uint32_t sc_lo = s01.x & 0x3F3F3F3Fu;
        const uint32_t m_lo  = s01.y & 0x3F3F3F3Fu;
        const uint32_t sc_hi = (s2 & 0x0F0F0F0Fu) | ((s01.x >> 2) & 0x30303030u);
        const uint32_t m_hi  = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s01.y >> 2) & 0x30303030u);
        const uint32_t scw   = c < 2 ? sc_lo : sc_hi;
        const uint32_t mw    = c < 2 ? m_lo : m_hi;
        const uint32_t sh    = 16 * (c & 1);
        const float    sc0 = (float) ((scw >> sh) & 0xFF), sc1 = (float) ((scw >> (sh + 8)) & 0xFF);
        const float    m0 = (float) ((mw >> sh) & 0xFF), m1 = (float) ((mw >> (sh + 8)) & 0xFF);

        const uint32_t   ab0 = (u >> 3) * 8 + 2 * c;
        const uint32_t * a0  = s_q + ab0 * 8 + 4 * h;
        const uint32_t * a1  = a0 + 8;
        const uint32_t   qw[4]  = { q.x, q.y, q.z, q.w };
        const uint32_t   qhw[4] = { qhv.x, qhv.y, qhv.z, qhv.w };
        int dot0 = 0, dot1 = 0, sum0 = 0, sum1 = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t lo = (qw[i] & 0x0F0F0F0Fu) | (((qhw[i] >> (2 * c)) & 0x01010101u) << 4);
            const uint32_t hi = ((qw[i] >> 4) & 0x0F0F0F0Fu) | (((qhw[i] >> (2 * c + 1)) & 0x01010101u) << 4);
            dot0 = dot_us(lo, a0[i], dot0);
            dot1 = dot_us(hi, a1[i], dot1);
            sum0 = dot_ss(0x01010101u, a0[i], sum0);
            sum1 = dot_ss(0x01010101u, a1[i], sum1);
        }
        const float d    = f16_to_f32((uint16_t) dm);
        const float dmin = f16_to_f32((uint16_t) (dm >> 16));
        return s_d[ab0] * (d * sc0 * (float) dot0 - dmin * m0 * (float) sum0) +
               s_d[ab0 + 1] * (d * sc1 * (float) dot1 - dmin * m1 * (float) sum1);
    }
};

// IQ4_NL (Qwen3.8-Flash-Next routed ffn_down): 32 values per 18-byte block, f16 d then 16 bytes of
// nibble pairs (value j low nibble, value 16 + j high nibble), each nibble an index into the ggml
// IQ4_NL code book. Blocks are 2-byte aligned: the codes are read from the dword-aligned address below
// them and realigned, as in Q8_0.
struct IQ4_NL {
    static constexpr uint32_t kBlockElems = 32;
    static constexpr uint32_t kBlockBytes = 18;

    // code book (ggml kvalues_iq4nl) as signed bytes, four per word
    static constexpr uint32_t kT0 = 0xBFAD9881u;  // -127 -104  -83  -65
    static constexpr uint32_t kT1 = 0xF6EADDCFu;  //  -49  -35  -22  -10
    static constexpr uint32_t kT2 = 0x26190D01u;  //    1   13   25   38
    static constexpr uint32_t kT3 = 0x71594535u;  //   53   69   89  113

    // four 4-bit indices (one per byte) -> four code-book bytes; bit 3 picks the half of the table
    __device__ __forceinline__ static uint32_t lookup(uint32_t idx) {
        const uint32_t sel  = idx & 0x07070707u;
        const uint32_t lo   = __builtin_amdgcn_perm(kT1, kT0, sel);
        const uint32_t hi   = __builtin_amdgcn_perm(kT3, kT2, sel);
        const uint32_t mask = ((idx >> 3) & 0x01010101u) * 0xFFu;
        return (hi & mask) | (lo & ~mask);
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        const uint8_t * blk   = row + u * kBlockBytes;
        const uint8_t * qs    = blk + 2;
        const uint32_t  shift = (uint32_t) (uintptr_t) qs & 3u;
        const uint8_t * a     = qs - shift;
        const u32x4     w0    = ld128(a);
        const uint32_t  w4    = shift ? ld32(a + 16) : 0u;  // the dword holding the block's last code byte
        const uint32_t  dw[5] = { w0.x, w0.y, w0.z, w0.w, w4 };
        const uint32_t * aq   = s_q + u * 8;
        int acc = 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t q = realign(dw[i], dw[i + 1], shift);
            acc = dot_ss(lookup(q & 0x0F0F0F0Fu), aq[i], acc);              // values 4i .. 4i + 3
            acc = dot_ss(lookup((q >> 4) & 0x0F0F0F0Fu), aq[4 + i], acc);   // values 16 + 4i ..
        }
        return f16_to_f32(ld16(blk)) * s_d[u] * (float) acc;
    }
};

// IQ3_S grid (512 entries of four odd magnitudes 1..15, one per byte). These values are part of the GGUF
// IQ3_S format definition and are taken from ggml's ggml-common.h (iq3s_grid).
// Copyright (c) 2023-2026 The ggml authors. MIT License (see ../NOTICE).
__constant__ uint32_t md_iq3s_grid[512] = {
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

// IQ3_S (Qwen3.8-Flash-Next routed ffn_gate / ffn_up): 256 values per 110-byte block, 2-byte aligned:
//   d f16 [0, 2) | qs[64] [2, 66) | qh[8] [66, 74) | signs[32] [74, 106) | scales[4] [106, 110)
// Unit u covers sub-block ib = u & 7 (32 values): grid indices qs[8 ib + m] | bit m of qh[ib] << 8
// (m = 0..7, four values each), the sign of value v is bit v of the 32-bit word signs[4 ib .. 4 ib + 3],
// and the scale is d * (1 + 2 * nibble ib & 1 of scales[ib / 2]). The grid is staged in LDS (s_grid).
struct IQ3_S {
    static constexpr uint32_t kBlockElems = 256;
    static constexpr uint32_t kBlockBytes = 110;
    static constexpr bool     kGrid       = true;

    // per-byte two's-complement negate where the matching bit of the 4-bit sign nibble is set;
    // grid bytes are 1..15, so ~g + 1 never carries into the next byte
    __device__ __forceinline__ static uint32_t apply_signs(uint32_t g, uint32_t s4) {
        const uint32_t ones = (s4 * 0x00204081u) & 0x01010101u;  // bit j -> bit 0 of byte j
        return (g ^ (ones * 0xFFu)) + ones;
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d, const uint32_t * s_grid) {
        const uint8_t * blk = row + (u >> 3) * kBlockBytes;
        const uint32_t  ib  = u & 7;
        // 2-byte aligned 8- and 4-byte reads: gfx1151 under KFD runs with unaligned access enabled
        // (kquant_tokens_q8.hip reads Q6_K / IQ4_NL the same way)
        const u32x2    qs    = *(const u32x2 *) (blk + 2 + 8 * ib);
        const uint32_t qh    = blk[66 + ib];
        const uint32_t signs = (uint32_t) ld16(blk + 74 + 4 * ib) | ((uint32_t) ld16(blk + 76 + 4 * ib) << 16);
        const uint32_t sc    = (blk[106 + (ib >> 1)] >> (4 * (ib & 1))) & 0xFu;
        const uint32_t qw[2] = { qs.x, qs.y };
        const uint32_t * aq  = s_q + u * 8;
        int acc = 0;
#pragma unroll
        for (int m = 0; m < 8; ++m) {
            const uint32_t idx = ((qw[m >> 2] >> (8 * (m & 3))) & 0xFFu) | (((qh >> m) & 1u) << 8);
            const uint32_t g   = s_grid[idx];
            acc = dot_ss(apply_signs(g, (signs >> (4 * m)) & 0xFu), aq[m], acc);
        }
        return f16_to_f32(ld16(blk)) * (float) (1 + 2 * sc) * s_d[u] * (float) acc;
    }
};

template <class F> struct UsesGrid { static constexpr bool value = false; };
template <> struct UsesGrid<IQ3_S> { static constexpr bool value = true; };

// unit() for every format: the grid formats also take the LDS grid
template <class F>
__device__ __forceinline__ float unit_of(const uint8_t * row, uint32_t u, const uint32_t * s_q, const float * s_d,
                                         const uint32_t * s_grid) {
    if constexpr (UsesGrid<F>::value) {
        return F::unit(row, u, s_q, s_d, s_grid);
    } else {
        return F::unit(row, u, s_q, s_d);
    }
}

__device__ __forceinline__ void stage_activation(const float * __restrict__ x, uint32_t k, uint32_t * s_q,
                                                 float * s_d) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = threadIdx.x >> 5;
    int8_t *       qb   = reinterpret_cast<int8_t *>(s_q);
    for (uint32_t b = wave; b < k / 32; b += kWaves) {
        const float v = x[b * 32 + lane];
        float       a = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            a = fmaxf(a, __shfl_xor(a, o, 32));
        }
        const float d  = a / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        qb[b * 32 + lane] = (int8_t) __builtin_roundf(v * id);
        if (lane == 0) {
            s_d[b] = d;
        }
    }
    __syncthreads();
}

template <class F, int R, bool kSwiGLU>
__device__ __forceinline__ void mmid_decode(const uint8_t * __restrict__ w, const uint8_t * __restrict__ w_up,
                                            const float * __restrict__ x, const int32_t * __restrict__ ids,
                                            float * __restrict__ dst, uint32_t k, uint32_t n, uint32_t expert_count,
                                            uint32_t route_count, uint32_t route_stride, uint32_t input_rows,
                                            uint32_t lanes_per_row_log2) {
    __shared__ uint32_t s_q[kMaxK / 4];
    __shared__ float    s_d[kMaxK / 32];
    __shared__ uint32_t s_grid[UsesGrid<F>::value ? 512 : 1];

    const uint32_t route = blockIdx.y;
    const uint32_t token = blockIdx.z;
    int32_t        e     = ids[token * route_stride + route];
    e                    = e < 0 ? 0 : (e >= (int32_t) expert_count ? (int32_t) expert_count - 1 : e);

    if constexpr (UsesGrid<F>::value) {
        for (uint32_t i = threadIdx.x; i < 512; i += kThreads) {
            s_grid[i] = md_iq3s_grid[i];
        }
    }
    // stage_activation ends with __syncthreads(), which also publishes s_grid
    stage_activation(x + ((size_t) token * input_rows + (input_rows == 1 ? 0 : route)) * k, k, s_q, s_d);

    const uint32_t lane   = threadIdx.x & 31;
    const uint32_t wave   = threadIdx.x >> 5;
    const uint32_t lpr    = 1u << lanes_per_row_log2;
    const uint32_t sub    = lane & (lpr - 1);
    const uint32_t groups = 32u >> lanes_per_row_log2;
    const uint32_t row0   = (blockIdx.x * kWaves * groups + wave * groups + (lane >> lanes_per_row_log2)) * R;

    const size_t    row_bytes    = (size_t) (k / F::kBlockElems) * F::kBlockBytes;
    const size_t    expert_bytes = (size_t) n * row_bytes;
    const uint8_t * rows[R];
    const uint8_t * rows_up[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const uint32_t row = row0 + r < n ? row0 + r : n - 1;
        rows[r]            = w + e * expert_bytes + row * row_bytes;
        rows_up[r]         = kSwiGLU ? w_up + e * expert_bytes + row * row_bytes : nullptr;
    }

    float          acc[R];
    float          acc_up[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r]    = 0.0f;
        acc_up[r] = 0.0f;
    }
    const uint32_t units = k / 32;
    for (uint32_t u = sub; u < units; u += lpr) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] += unit_of<F>(rows[r], u, s_q, s_d, s_grid);
            if constexpr (kSwiGLU) {
                acc_up[r] += unit_of<F>(rows_up[r], u, s_q, s_d, s_grid);
            }
        }
    }
#pragma unroll
    for (int r = 0; r < R; ++r) {
        for (uint32_t o = lpr >> 1; o > 0; o >>= 1) {
            acc[r] += __shfl_xor(acc[r], o, 32);
            if constexpr (kSwiGLU) {
                acc_up[r] += __shfl_xor(acc_up[r], o, 32);
            }
        }
    }
    if (sub == 0) {
        float * out = dst + ((size_t) token * route_count + route) * n;
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (row0 + r < n) {
                float v = acc[r];
                if constexpr (kSwiGLU) {
                    v = v / (1.0f + __expf(-v)) * acc_up[r];
                }
                out[row0 + r] = v;
            }
        }
    }
}

}  // namespace moe_decode

// Rows per lane group, picked by a sweep on gfx1151 with 16 lanes per row (real GGUF experts,
// GLM-4.7-Flash / gpt-oss-20b / Qwen3.6-35B-A3B shapes).
#define MOE_DECODE_ENTRIES(tag, fmt, rows)                                                                         \
    extern "C" __global__ void __launch_bounds__(moe_decode::kThreads)                                              \
        moe_decode_mmid_##tag(const uint8_t * w, const float * x, const int32_t * ids, float * dst, uint32_t k,     \
                              uint32_t n, uint32_t expert_count, uint32_t route_count, uint32_t route_stride,       \
                              uint32_t input_rows, uint32_t lanes_per_row_log2) {                                   \
        moe_decode::mmid_decode<moe_decode::fmt, rows, false>(w, nullptr, x, ids, dst, k, n, expert_count,          \
                                                              route_count, route_stride, input_rows,                \
                                                              lanes_per_row_log2);                                  \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(moe_decode::kThreads)                                              \
        moe_decode_swiglu_##tag(const uint8_t * w_gate, const uint8_t * w_up, const float * x, const int32_t * ids,  \
                                float * dst, uint32_t k, uint32_t n, uint32_t expert_count, uint32_t route_count,   \
                                uint32_t route_stride, uint32_t input_rows, uint32_t lanes_per_row_log2) {          \
        moe_decode::mmid_decode<moe_decode::fmt, rows, true>(w_gate, w_up, x, ids, dst, k, n, expert_count,         \
                                                             route_count, route_stride, input_rows,                 \
                                                             lanes_per_row_log2);                                   \
    }

MOE_DECODE_ENTRIES(q4_k, Q4_K, 2)
MOE_DECODE_ENTRIES(q6_k, Q6_K, 4)
MOE_DECODE_ENTRIES(q8_0, Q8_0, 4)
MOE_DECODE_ENTRIES(mxfp4, MXFP4, 4)
MOE_DECODE_ENTRIES(nvfp4, NVFP4, 4)
MOE_DECODE_ENTRIES(q2_0, Q2_0, 4)
MOE_DECODE_ENTRIES(q5_1, Q5_1, 4)
MOE_DECODE_ENTRIES(q5_k, Q5_K, 2)
MOE_DECODE_ENTRIES(iq4_nl, IQ4_NL, 4)
MOE_DECODE_ENTRIES(iq3_s, IQ3_S, 2)
