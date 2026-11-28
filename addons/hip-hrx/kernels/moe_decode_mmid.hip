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

// Routed-expert matrix-vector product (GGML_OP_MUL_MAT_ID) for decode: a few tokens, each routed to
// route_count experts, native GGUF expert weights (Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, MXFP4, IQ4_NL, IQ3_S, IQ2_S), f32 activations and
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
#include "hrx_kernel_ids.h"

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

// IQ2_S grid (1024 entries of eight magnitudes {8, 25, 43}, one per byte), stored as (low, high) dword
// pairs. These values are part of the GGUF IQ2_S format definition and are taken from ggml's ggml-common.h
// (iq2s_grid). Copyright (c) 2023-2026 The ggml authors. MIT License (see ../NOTICE).
__constant__ uint32_t md_iq2s_grid[2048] = {
    0x08080808, 0x08080808, 0x0808082b, 0x08080808, 0x08081919, 0x08080808, 0x08082b08, 0x08080808,
    0x08082b2b, 0x08080808, 0x08190819, 0x08080808, 0x08191908, 0x08080808, 0x0819192b, 0x08080808,
    0x08192b19, 0x08080808, 0x082b0808, 0x08080808, 0x082b082b, 0x08080808, 0x082b1919, 0x08080808,
    0x082b2b08, 0x08080808, 0x19080819, 0x08080808, 0x19081908, 0x08080808, 0x1908192b, 0x08080808,
    0x19082b19, 0x08080808, 0x19190808, 0x08080808, 0x1919082b, 0x08080808, 0x19191919, 0x08080808,
    0x19192b08, 0x08080808, 0x192b0819, 0x08080808, 0x192b1908, 0x08080808, 0x192b192b, 0x08080808,
    0x192b2b19, 0x08080808, 0x2b080808, 0x08080808, 0x2b08082b, 0x08080808, 0x2b081919, 0x08080808,
    0x2b082b08, 0x08080808, 0x2b190819, 0x08080808, 0x2b191908, 0x08080808, 0x2b2b0808, 0x08080808,
    0x2b2b1919, 0x08080808, 0x2b2b2b2b, 0x08080808, 0x08080819, 0x08080819, 0x08081908, 0x08080819,
    0x0808192b, 0x08080819, 0x08082b19, 0x08080819, 0x08190808, 0x08080819, 0x0819082b, 0x08080819,
    0x08191919, 0x08080819, 0x08192b08, 0x08080819, 0x082b0819, 0x08080819, 0x082b1908, 0x08080819,
    0x19080808, 0x08080819, 0x1908082b, 0x08080819, 0x19081919, 0x08080819, 0x19082b08, 0x08080819,
    0x19190819, 0x08080819, 0x19191908, 0x08080819, 0x1919192b, 0x08080819, 0x19192b19, 0x08080819,
    0x192b0808, 0x08080819, 0x192b1919, 0x08080819, 0x192b2b08, 0x08080819, 0x2b080819, 0x08080819,
    0x2b081908, 0x08080819, 0x2b190808, 0x08080819, 0x2b19082b, 0x08080819, 0x2b191919, 0x08080819,
    0x2b2b0819, 0x08080819, 0x2b2b1908, 0x08080819, 0x08080808, 0x0808082b, 0x0808082b, 0x0808082b,
    0x08081919, 0x0808082b, 0x08082b08, 0x0808082b, 0x08190819, 0x0808082b, 0x08191908, 0x0808082b,
    0x082b0808, 0x0808082b, 0x082b2b2b, 0x0808082b, 0x19080819, 0x0808082b, 0x19081908, 0x0808082b,
    0x1908192b, 0x0808082b, 0x19082b19, 0x0808082b, 0x19190808, 0x0808082b, 0x19191919, 0x0808082b,
    0x2b080808, 0x0808082b, 0x2b081919, 0x0808082b, 0x2b082b2b, 0x0808082b, 0x2b191908, 0x0808082b,
    0x2b2b082b, 0x0808082b, 0x08080819, 0x08081908, 0x08081908, 0x08081908, 0x0808192b, 0x08081908,
    0x08082b19, 0x08081908, 0x08190808, 0x08081908, 0x0819082b, 0x08081908, 0x08191919, 0x08081908,
    0x08192b08, 0x08081908, 0x082b0819, 0x08081908, 0x082b1908, 0x08081908, 0x082b192b, 0x08081908,
    0x082b2b19, 0x08081908, 0x19080808, 0x08081908, 0x1908082b, 0x08081908, 0x19081919, 0x08081908,
    0x19082b08, 0x08081908, 0x19082b2b, 0x08081908, 0x19190819, 0x08081908, 0x19191908, 0x08081908,
    0x1919192b, 0x08081908, 0x19192b19, 0x08081908, 0x192b0808, 0x08081908, 0x192b082b, 0x08081908,
    0x192b1919, 0x08081908, 0x2b080819, 0x08081908, 0x2b081908, 0x08081908, 0x2b08192b, 0x08081908,
    0x2b082b19, 0x08081908, 0x2b190808, 0x08081908, 0x2b191919, 0x08081908, 0x2b192b08, 0x08081908,
    0x2b2b0819, 0x08081908, 0x2b2b1908, 0x08081908, 0x08080808, 0x08081919, 0x0808082b, 0x08081919,
    0x08081919, 0x08081919, 0x08082b08, 0x08081919, 0x08082b2b, 0x08081919, 0x08190819, 0x08081919,
    0x08191908, 0x08081919, 0x0819192b, 0x08081919, 0x08192b19, 0x08081919, 0x082b0808, 0x08081919,
    0x082b1919, 0x08081919, 0x082b2b08, 0x08081919, 0x19080819, 0x08081919, 0x19081908, 0x08081919,
    0x1908192b, 0x08081919, 0x19082b19, 0x08081919, 0x19190808, 0x08081919, 0x1919082b, 0x08081919,
    0x19191919, 0x08081919, 0x19192b08, 0x08081919, 0x192b0819, 0x08081919, 0x192b1908, 0x08081919,
    0x2b080808, 0x08081919, 0x2b08082b, 0x08081919, 0x2b081919, 0x08081919, 0x2b082b08, 0x08081919,
    0x2b190819, 0x08081919, 0x2b191908, 0x08081919, 0x2b2b0808, 0x08081919, 0x08080819, 0x0808192b,
    0x08081908, 0x0808192b, 0x0808192b, 0x0808192b, 0x08082b19, 0x0808192b, 0x08190808, 0x0808192b,
    0x08191919, 0x0808192b, 0x19080808, 0x0808192b, 0x19081919, 0x0808192b, 0x19082b08, 0x0808192b,
    0x19190819, 0x0808192b, 0x19191908, 0x0808192b, 0x192b0808, 0x0808192b, 0x2b080819, 0x0808192b,
    0x2b081908, 0x0808192b, 0x2b190808, 0x0808192b, 0x08080808, 0x08082b08, 0x0808082b, 0x08082b08,
    0x08081919, 0x08082b08, 0x08082b08, 0x08082b08, 0x08190819, 0x08082b08, 0x08191908, 0x08082b08,
    0x0819192b, 0x08082b08, 0x08192b19, 0x08082b08, 0x082b0808, 0x08082b08, 0x082b1919, 0x08082b08,
    0x082b2b2b, 0x08082b08, 0x19080819, 0x08082b08, 0x19081908, 0x08082b08, 0x1908192b, 0x08082b08,
    0x19082b19, 0x08082b08, 0x19190808, 0x08082b08, 0x1919082b, 0x08082b08, 0x19191919, 0x08082b08,
    0x19192b08, 0x08082b08, 0x192b0819, 0x08082b08, 0x192b1908, 0x08082b08, 0x2b080808, 0x08082b08,
    0x2b081919, 0x08082b08, 0x2b191908, 0x08082b08, 0x2b2b2b2b, 0x08082b08, 0x08080819, 0x08082b19,
    0x08081908, 0x08082b19, 0x08190808, 0x08082b19, 0x0819082b, 0x08082b19, 0x08191919, 0x08082b19,
    0x08192b08, 0x08082b19, 0x082b0819, 0x08082b19, 0x19080808, 0x08082b19, 0x19081919, 0x08082b19,
    0x19082b08, 0x08082b19, 0x19190819, 0x08082b19, 0x19191908, 0x08082b19, 0x192b0808, 0x08082b19,
    0x2b080819, 0x08082b19, 0x2b190808, 0x08082b19, 0x08080808, 0x08082b2b, 0x08190819, 0x08082b2b,
    0x08191908, 0x08082b2b, 0x082b082b, 0x08082b2b, 0x082b2b08, 0x08082b2b, 0x082b2b2b, 0x08082b2b,
    0x19190808, 0x08082b2b, 0x2b192b19, 0x08082b2b, 0x08080819, 0x08190808, 0x08081908, 0x08190808,
    0x0808192b, 0x08190808, 0x08082b19, 0x08190808, 0x08190808, 0x08190808, 0x0819082b, 0x08190808,
    0x08191919, 0x08190808, 0x08192b08, 0x08190808, 0x082b0819, 0x08190808, 0x082b1908, 0x08190808,
    0x082b192b, 0x08190808, 0x19080808, 0x08190808, 0x1908082b, 0x08190808, 0x19081919, 0x08190808,
    0x19082b08, 0x08190808, 0x19190819, 0x08190808, 0x19191908, 0x08190808, 0x1919192b, 0x08190808,
    0x19192b19, 0x08190808, 0x192b0808, 0x08190808, 0x192b082b, 0x08190808, 0x192b1919, 0x08190808,
    0x192b2b08, 0x08190808, 0x2b080819, 0x08190808, 0x2b081908, 0x08190808, 0x2b08192b, 0x08190808,
    0x2b190808, 0x08190808, 0x2b191919, 0x08190808, 0x2b192b08, 0x08190808, 0x2b2b0819, 0x08190808,
    0x2b2b1908, 0x08190808, 0x08080808, 0x08190819, 0x0808082b, 0x08190819, 0x08081919, 0x08190819,
    0x08082b08, 0x08190819, 0x08082b2b, 0x08190819, 0x08190819, 0x08190819, 0x08191908, 0x08190819,
    0x0819192b, 0x08190819, 0x08192b19, 0x08190819, 0x082b0808, 0x08190819, 0x082b082b, 0x08190819,
    0x082b1919, 0x08190819, 0x082b2b08, 0x08190819, 0x19080819, 0x08190819, 0x19081908, 0x08190819,
    0x1908192b, 0x08190819, 0x19082b19, 0x08190819, 0x19190808, 0x08190819, 0x1919082b, 0x08190819,
    0x19191919, 0x08190819, 0x19192b08, 0x08190819, 0x192b0819, 0x08190819, 0x192b1908, 0x08190819,
    0x2b080808, 0x08190819, 0x2b08082b, 0x08190819, 0x2b081919, 0x08190819, 0x2b082b08, 0x08190819,
    0x2b190819, 0x08190819, 0x2b191908, 0x08190819, 0x08080819, 0x0819082b, 0x08081908, 0x0819082b,
    0x08082b19, 0x0819082b, 0x08190808, 0x0819082b, 0x08191919, 0x0819082b, 0x082b0819, 0x0819082b,
    0x082b1908, 0x0819082b, 0x19080808, 0x0819082b, 0x19081919, 0x0819082b, 0x19190819, 0x0819082b,
    0x19191908, 0x0819082b, 0x2b080819, 0x0819082b, 0x2b081908, 0x0819082b, 0x2b190808, 0x0819082b,
    0x08080808, 0x08191908, 0x0808082b, 0x08191908, 0x08081919, 0x08191908, 0x08082b08, 0x08191908,
    0x08190819, 0x08191908, 0x08191908, 0x08191908, 0x0819192b, 0x08191908, 0x08192b19, 0x08191908,
    0x082b0808, 0x08191908, 0x082b1919, 0x08191908, 0x082b2b08, 0x08191908, 0x19080819, 0x08191908,
    0x19081908, 0x08191908, 0x1908192b, 0x08191908, 0x19082b19, 0x08191908, 0x19190808, 0x08191908,
    0x1919082b, 0x08191908, 0x19191919, 0x08191908, 0x19192b08, 0x08191908, 0x192b0819, 0x08191908,
    0x192b1908, 0x08191908, 0x2b080808, 0x08191908, 0x2b08082b, 0x08191908, 0x2b081919, 0x08191908,
    0x2b082b08, 0x08191908, 0x2b190819, 0x08191908, 0x2b191908, 0x08191908, 0x2b2b0808, 0x08191908,
    0x08080819, 0x08191919, 0x08081908, 0x08191919, 0x0808192b, 0x08191919, 0x08082b19, 0x08191919,
    0x08190808, 0x08191919, 0x0819082b, 0x08191919, 0x08191919, 0x08191919, 0x08192b08, 0x08191919,
    0x082b0819, 0x08191919, 0x082b1908, 0x08191919, 0x19080808, 0x08191919, 0x1908082b, 0x08191919,
    0x19081919, 0x08191919, 0x19082b08, 0x08191919, 0x19190819, 0x08191919, 0x19191908, 0x08191919,
    0x192b0808, 0x08191919, 0x2b080819, 0x08191919, 0x2b081908, 0x08191919, 0x2b190808, 0x08191919,
    0x08080808, 0x0819192b, 0x08081919, 0x0819192b, 0x08082b08, 0x0819192b, 0x08190819, 0x0819192b,
    0x08191908, 0x0819192b, 0x082b0808, 0x0819192b, 0x19080819, 0x0819192b, 0x19081908, 0x0819192b,
    0x19190808, 0x0819192b, 0x2b080808, 0x0819192b, 0x2b2b2b2b, 0x0819192b, 0x08080819, 0x08192b08,
    0x08081908, 0x08192b08, 0x0808192b, 0x08192b08, 0x08082b19, 0x08192b08, 0x08190808, 0x08192b08,
    0x08191919, 0x08192b08, 0x08192b08, 0x08192b08, 0x082b0819, 0x08192b08, 0x19080808, 0x08192b08,
    0x1908082b, 0x08192b08, 0x19081919, 0x08192b08, 0x19082b08, 0x08192b08, 0x19190819, 0x08192b08,
    0x19191908, 0x08192b08, 0x192b0808, 0x08192b08, 0x2b080819, 0x08192b08, 0x2b081908, 0x08192b08,
    0x08080808, 0x08192b19, 0x0808082b, 0x08192b19, 0x08081919, 0x08192b19, 0x08082b08, 0x08192b19,
    0x08190819, 0x08192b19, 0x08191908, 0x08192b19, 0x082b0808, 0x08192b19, 0x19080819, 0x08192b19,
    0x19081908, 0x08192b19, 0x19190808, 0x08192b19, 0x192b2b19, 0x08192b19, 0x2b2b082b, 0x08192b19,
    0x08081908, 0x08192b2b, 0x08190808, 0x08192b2b, 0x19080808, 0x08192b2b, 0x1919192b, 0x08192b2b,
    0x08080808, 0x082b0808, 0x0808082b, 0x082b0808, 0x08081919, 0x082b0808, 0x08082b08, 0x082b0808,
    0x08190819, 0x082b0808, 0x08191908, 0x082b0808, 0x0819192b, 0x082b0808, 0x08192b19, 0x082b0808,
    0x082b0808, 0x082b0808, 0x082b1919, 0x082b0808, 0x082b2b2b, 0x082b0808, 0x19080819, 0x082b0808,
    0x19081908, 0x082b0808, 0x19190808, 0x082b0808, 0x1919082b, 0x082b0808, 0x19191919, 0x082b0808,
    0x192b1908, 0x082b0808, 0x2b080808, 0x082b0808, 0x2b082b2b, 0x082b0808, 0x2b191908, 0x082b0808,
    0x2b2b2b2b, 0x082b0808, 0x08080819, 0x082b0819, 0x08081908, 0x082b0819, 0x08190808, 0x082b0819,
    0x0819082b, 0x082b0819, 0x08191919, 0x082b0819, 0x082b0819, 0x082b0819, 0x19080808, 0x082b0819,
    0x1908082b, 0x082b0819, 0x19081919, 0x082b0819, 0x19190819, 0x082b0819, 0x19191908, 0x082b0819,
    0x192b0808, 0x082b0819, 0x2b080819, 0x082b0819, 0x2b081908, 0x082b0819, 0x2b190808, 0x082b0819,
    0x08080808, 0x082b082b, 0x08082b2b, 0x082b082b, 0x082b082b, 0x082b082b, 0x082b2b08, 0x082b082b,
    0x082b2b2b, 0x082b082b, 0x19081908, 0x082b082b, 0x19190808, 0x082b082b, 0x2b082b08, 0x082b082b,
    0x2b082b2b, 0x082b082b, 0x2b2b2b08, 0x082b082b, 0x08080819, 0x082b1908, 0x08081908, 0x082b1908,
    0x0808192b, 0x082b1908, 0x08082b19, 0x082b1908, 0x08190808, 0x082b1908, 0x08191919, 0x082b1908,
    0x08192b08, 0x082b1908, 0x082b0819, 0x082b1908, 0x082b1908, 0x082b1908, 0x19080808, 0x082b1908,
    0x1908082b, 0x082b1908, 0x19081919, 0x082b1908, 0x19082b08, 0x082b1908, 0x19190819, 0x082b1908,
    0x19191908, 0x082b1908, 0x192b0808, 0x082b1908, 0x2b080819, 0x082b1908, 0x2b081908, 0x082b1908,
    0x2b190808, 0x082b1908, 0x08080808, 0x082b1919, 0x08081919, 0x082b1919, 0x08082b08, 0x082b1919,
    0x08190819, 0x082b1919, 0x08191908, 0x082b1919, 0x082b0808, 0x082b1919, 0x19080819, 0x082b1919,
    0x19081908, 0x082b1919, 0x19190808, 0x082b1919, 0x192b192b, 0x082b1919, 0x2b080808, 0x082b1919,
    0x08080819, 0x082b192b, 0x08081908, 0x082b192b, 0x08190808, 0x082b192b, 0x19080808, 0x082b192b,
    0x19192b19, 0x082b192b, 0x08080808, 0x082b2b08, 0x08081919, 0x082b2b08, 0x08190819, 0x082b2b08,
    0x08191908, 0x082b2b08, 0x19080819, 0x082b2b08, 0x19081908, 0x082b2b08, 0x19190808, 0x082b2b08,
    0x2b082b2b, 0x082b2b08, 0x2b2b2b2b, 0x082b2b08, 0x08080819, 0x082b2b19, 0x08081908, 0x082b2b19,
    0x08190808, 0x082b2b19, 0x2b191919, 0x082b2b19, 0x08082b2b, 0x082b2b2b, 0x082b082b, 0x082b2b2b,
    0x192b1908, 0x082b2b2b, 0x2b082b08, 0x082b2b2b, 0x2b082b2b, 0x082b2b2b, 0x08080819, 0x19080808,
    0x08081908, 0x19080808, 0x0808192b, 0x19080808, 0x08082b19, 0x19080808, 0x08190808, 0x19080808,
    0x0819082b, 0x19080808, 0x08191919, 0x19080808, 0x08192b08, 0x19080808, 0x08192b2b, 0x19080808,
    0x082b0819, 0x19080808, 0x082b1908, 0x19080808, 0x082b192b, 0x19080808, 0x19080808, 0x19080808,
    0x1908082b, 0x19080808, 0x19081919, 0x19080808, 0x19082b08, 0x19080808, 0x19082b2b, 0x19080808,
    0x19190819, 0x19080808, 0x19191908, 0x19080808, 0x1919192b, 0x19080808, 0x19192b19, 0x19080808,
    0x192b0808, 0x19080808, 0x192b082b, 0x19080808, 0x192b1919, 0x19080808, 0x2b080819, 0x19080808,
    0x2b081908, 0x19080808, 0x2b190808, 0x19080808, 0x2b191919, 0x19080808, 0x2b192b08, 0x19080808,
    0x2b2b0819, 0x19080808, 0x2b2b1908, 0x19080808, 0x08080808, 0x19080819, 0x0808082b, 0x19080819,
    0x08081919, 0x19080819, 0x08082b08, 0x19080819, 0x08190819, 0x19080819, 0x08191908, 0x19080819,
    0x0819192b, 0x19080819, 0x08192b19, 0x19080819, 0x082b0808, 0x19080819, 0x082b082b, 0x19080819,
    0x082b1919, 0x19080819, 0x19080819, 0x19080819, 0x19081908, 0x19080819, 0x1908192b, 0x19080819,
    0x19082b19, 0x19080819, 0x19190808, 0x19080819, 0x1919082b, 0x19080819, 0x19191919, 0x19080819,
    0x19192b08, 0x19080819, 0x192b0819, 0x19080819, 0x192b1908, 0x19080819, 0x2b080808, 0x19080819,
    0x2b08082b, 0x19080819, 0x2b081919, 0x19080819, 0x2b082b08, 0x19080819, 0x2b190819, 0x19080819,
    0x2b191908, 0x19080819, 0x2b2b0808, 0x19080819, 0x08080819, 0x1908082b, 0x08081908, 0x1908082b,
    0x08190808, 0x1908082b, 0x0819082b, 0x1908082b, 0x08191919, 0x1908082b, 0x08192b08, 0x1908082b,
    0x082b1908, 0x1908082b, 0x19080808, 0x1908082b, 0x19081919, 0x1908082b, 0x19082b08, 0x1908082b,
    0x19190819, 0x1908082b, 0x19191908, 0x1908082b, 0x192b0808, 0x1908082b, 0x2b080819, 0x1908082b,
    0x2b081908, 0x1908082b, 0x08080808, 0x19081908, 0x0808082b, 0x19081908, 0x08081919, 0x19081908,
    0x08082b08, 0x19081908, 0x08082b2b, 0x19081908, 0x08190819, 0x19081908, 0x08191908, 0x19081908,
    0x0819192b, 0x19081908, 0x08192b19, 0x19081908, 0x082b0808, 0x19081908, 0x082b082b, 0x19081908,
    0x082b1919, 0x19081908, 0x082b2b08, 0x19081908, 0x19080819, 0x19081908, 0x19081908, 0x19081908,
    0x1908192b, 0x19081908, 0x19082b19, 0x19081908, 0x19190808, 0x19081908, 0x1919082b, 0x19081908,
    0x19191919, 0x19081908, 0x19192b08, 0x19081908, 0x192b0819, 0x19081908, 0x192b1908, 0x19081908,
    0x2b080808, 0x19081908, 0x2b08082b, 0x19081908, 0x2b081919, 0x19081908, 0x2b082b08, 0x19081908,
    0x2b190819, 0x19081908, 0x2b191908, 0x19081908, 0x2b2b0808, 0x19081908, 0x08080819, 0x19081919,
    0x08081908, 0x19081919, 0x0808192b, 0x19081919, 0x08082b19, 0x19081919, 0x08190808, 0x19081919,
    0x0819082b, 0x19081919, 0x08191919, 0x19081919, 0x08192b08, 0x19081919, 0x082b0819, 0x19081919,
    0x082b1908, 0x19081919, 0x19080808, 0x19081919, 0x1908082b, 0x19081919, 0x19081919, 0x19081919,
    0x19082b08, 0x19081919, 0x19190819, 0x19081919, 0x19191908, 0x19081919, 0x192b0808, 0x19081919,
    0x192b2b2b, 0x19081919, 0x2b080819, 0x19081919, 0x2b081908, 0x19081919, 0x2b190808, 0x19081919,
    0x08080808, 0x1908192b, 0x0808082b, 0x1908192b, 0x08081919, 0x1908192b, 0x08082b08, 0x1908192b,
    0x08190819, 0x1908192b, 0x08191908, 0x1908192b, 0x082b0808, 0x1908192b, 0x19080819, 0x1908192b,
    0x19081908, 0x1908192b, 0x19190808, 0x1908192b, 0x2b080808, 0x1908192b, 0x2b2b1919, 0x1908192b,
    0x08080819, 0x19082b08, 0x08081908, 0x19082b08, 0x08082b19, 0x19082b08, 0x08190808, 0x19082b08,
    0x0819082b, 0x19082b08, 0x08191919, 0x19082b08, 0x08192b08, 0x19082b08, 0x082b0819, 0x19082b08,
    0x082b1908, 0x19082b08, 0x19080808, 0x19082b08, 0x1908082b, 0x19082b08, 0x19081919, 0x19082b08,
    0x19082b08, 0x19082b08, 0x19190819, 0x19082b08, 0x19191908, 0x19082b08, 0x192b0808, 0x19082b08,
    0x2b081908, 0x19082b08, 0x2b190808, 0x19082b08, 0x08080808, 0x19082b19, 0x0808082b, 0x19082b19,
    0x08081919, 0x19082b19, 0x08082b08, 0x19082b19, 0x08190819, 0x19082b19, 0x08191908, 0x19082b19,
    0x082b0808, 0x19082b19, 0x19080819, 0x19082b19, 0x19081908, 0x19082b19, 0x19190808, 0x19082b19,
    0x2b080808, 0x19082b19, 0x2b19192b, 0x19082b19, 0x08080819, 0x19082b2b, 0x08081908, 0x19082b2b,
    0x08190808, 0x19082b2b, 0x19080808, 0x19082b2b, 0x08080808, 0x19190808, 0x0808082b, 0x19190808,
    0x08081919, 0x19190808, 0x08082b08, 0x19190808, 0x08190819, 0x19190808, 0x08191908, 0x19190808,
    0x0819192b, 0x19190808, 0x08192b19, 0x19190808, 0x082b0808, 0x19190808, 0x082b082b, 0x19190808,
    0x082b1919, 0x19190808, 0x082b2b08, 0x19190808, 0x19080819, 0x19190808, 0x19081908, 0x19190808,
    0x1908192b, 0x19190808, 0x19082b19, 0x19190808, 0x19190808, 0x19190808, 0x1919082b, 0x19190808,
    0x19191919, 0x19190808, 0x19192b08, 0x19190808, 0x192b0819, 0x19190808, 0x192b1908, 0x19190808,
    0x2b080808, 0x19190808, 0x2b08082b, 0x19190808, 0x2b081919, 0x19190808, 0x2b082b08, 0x19190808,
    0x2b190819, 0x19190808, 0x2b191908, 0x19190808, 0x08080819, 0x19190819, 0x08081908, 0x19190819,
    0x0808192b, 0x19190819, 0x08082b19, 0x19190819, 0x08190808, 0x19190819, 0x0819082b, 0x19190819,
    0x08191919, 0x19190819, 0x08192b08, 0x19190819, 0x082b0819, 0x19190819, 0x082b1908, 0x19190819,
    0x19080808, 0x19190819, 0x1908082b, 0x19190819, 0x19081919, 0x19190819, 0x19082b08, 0x19190819,
    0x19190819, 0x19190819, 0x19191908, 0x19190819, 0x192b0808, 0x19190819, 0x2b080819, 0x19190819,
    0x2b081908, 0x19190819, 0x2b190808, 0x19190819, 0x08080808, 0x1919082b, 0x08081919, 0x1919082b,
    0x08082b08, 0x1919082b, 0x08190819, 0x1919082b, 0x08191908, 0x1919082b, 0x082b0808, 0x1919082b,
    0x19080819, 0x1919082b, 0x19081908, 0x1919082b, 0x19190808, 0x1919082b, 0x192b2b19, 0x1919082b,
    0x2b080808, 0x1919082b, 0x08080819, 0x19191908, 0x08081908, 0x19191908, 0x0808192b, 0x19191908,
    0x08082b19, 0x19191908, 0x08190808, 0x19191908, 0x0819082b, 0x19191908, 0x08191919, 0x19191908,
    0x08192b08, 0x19191908, 0x082b0819, 0x19191908, 0x082b1908, 0x19191908, 0x19080808, 0x19191908,
    0x1908082b, 0x19191908, 0x19081919, 0x19191908, 0x19082b08, 0x19191908, 0x19190819, 0x19191908,
    0x19191908, 0x19191908, 0x192b0808, 0x19191908, 0x2b080819, 0x19191908, 0x2b081908, 0x19191908,
    0x2b190808, 0x19191908, 0x08080808, 0x19191919, 0x0808082b, 0x19191919, 0x08081919, 0x19191919,
    0x08082b08, 0x19191919, 0x08190819, 0x19191919, 0x08191908, 0x19191919, 0x082b0808, 0x19191919,
    0x19080819, 0x19191919, 0x19081908, 0x19191919, 0x19190808, 0x19191919, 0x2b080808, 0x19191919,
    0x08080819, 0x1919192b, 0x08081908, 0x1919192b, 0x08190808, 0x1919192b, 0x082b192b, 0x1919192b,
    0x19080808, 0x1919192b, 0x08080808, 0x19192b08, 0x0808082b, 0x19192b08, 0x08081919, 0x19192b08,
    0x08082b08, 0x19192b08, 0x08190819, 0x19192b08, 0x08191908, 0x19192b08, 0x082b0808, 0x19192b08,
    0x19080819, 0x19192b08, 0x19081908, 0x19192b08, 0x19190808, 0x19192b08, 0x19192b2b, 0x19192b08,
    0x2b080808, 0x19192b08, 0x08080819, 0x19192b19, 0x08081908, 0x19192b19, 0x08190808, 0x19192b19,
    0x19080808, 0x19192b19, 0x08080808, 0x19192b2b, 0x08192b19, 0x19192b2b, 0x2b081919, 0x19192b2b,
    0x2b2b2b08, 0x19192b2b, 0x08080819, 0x192b0808, 0x08081908, 0x192b0808, 0x0808192b, 0x192b0808,
    0x08190808, 0x192b0808, 0x0819082b, 0x192b0808, 0x08191919, 0x192b0808, 0x08192b08, 0x192b0808,
    0x082b0819, 0x192b0808, 0x082b1908, 0x192b0808, 0x19080808, 0x192b0808, 0x19081919, 0x192b0808,
    0x19082b08, 0x192b0808, 0x19190819, 0x192b0808, 0x19191908, 0x192b0808, 0x192b0808, 0x192b0808,
    0x2b081908, 0x192b0808, 0x2b190808, 0x192b0808, 0x08080808, 0x192b0819, 0x0808082b, 0x192b0819,
    0x08081919, 0x192b0819, 0x08082b08, 0x192b0819, 0x08190819, 0x192b0819, 0x08191908, 0x192b0819,
    0x082b0808, 0x192b0819, 0x19080819, 0x192b0819, 0x19081908, 0x192b0819, 0x19190808, 0x192b0819,
    0x2b080808, 0x192b0819, 0x2b192b19, 0x192b0819, 0x08081908, 0x192b082b, 0x08190808, 0x192b082b,
    0x19080808, 0x192b082b, 0x1919192b, 0x192b082b, 0x2b2b0819, 0x192b082b, 0x08080808, 0x192b1908,
    0x08081919, 0x192b1908, 0x08082b08, 0x192b1908, 0x08190819, 0x192b1908, 0x08191908, 0x192b1908,
    0x082b0808, 0x192b1908, 0x19080819, 0x192b1908, 0x19081908, 0x192b1908, 0x19190808, 0x192b1908,
    0x2b080808, 0x192b1908, 0x08080819, 0x192b1919, 0x08081908, 0x192b1919, 0x08190808, 0x192b1919,
    0x19080808, 0x192b1919, 0x19082b2b, 0x192b1919, 0x192b2b08, 0x192b1919, 0x2b19082b, 0x192b1919,
    0x08080808, 0x192b192b, 0x2b191908, 0x192b192b, 0x08080819, 0x192b2b08, 0x08081908, 0x192b2b08,
    0x08190808, 0x192b2b08, 0x192b1919, 0x192b2b08, 0x2b192b08, 0x192b2b08, 0x08080808, 0x192b2b19,
    0x082b2b2b, 0x192b2b19, 0x1908082b, 0x192b2b2b, 0x2b2b0819, 0x192b2b2b, 0x08080808, 0x2b080808,
    0x0808082b, 0x2b080808, 0x08081919, 0x2b080808, 0x08082b08, 0x2b080808, 0x08190819, 0x2b080808,
    0x08191908, 0x2b080808, 0x08192b19, 0x2b080808, 0x082b0808, 0x2b080808, 0x082b1919, 0x2b080808,
    0x19080819, 0x2b080808, 0x19081908, 0x2b080808, 0x19190808, 0x2b080808, 0x1919082b, 0x2b080808,
    0x19191919, 0x2b080808, 0x19192b08, 0x2b080808, 0x192b0819, 0x2b080808, 0x2b080808, 0x2b080808,
    0x2b081919, 0x2b080808, 0x2b190819, 0x2b080808, 0x2b191908, 0x2b080808, 0x08080819, 0x2b080819,
    0x08081908, 0x2b080819, 0x08082b19, 0x2b080819, 0x08190808, 0x2b080819, 0x0819082b, 0x2b080819,
    0x08191919, 0x2b080819, 0x08192b08, 0x2b080819, 0x082b0819, 0x2b080819, 0x082b1908, 0x2b080819,
    0x19080808, 0x2b080819, 0x1908082b, 0x2b080819, 0x19081919, 0x2b080819, 0x19082b08, 0x2b080819,
    0x19190819, 0x2b080819, 0x19191908, 0x2b080819, 0x2b080819, 0x2b080819, 0x2b081908, 0x2b080819,
    0x2b190808, 0x2b080819, 0x2b2b2b19, 0x2b080819, 0x08080808, 0x2b08082b, 0x08081919, 0x2b08082b,
    0x08082b2b, 0x2b08082b, 0x08190819, 0x2b08082b, 0x08191908, 0x2b08082b, 0x19080819, 0x2b08082b,
    0x19081908, 0x2b08082b, 0x19190808, 0x2b08082b, 0x08080819, 0x2b081908, 0x08081908, 0x2b081908,
    0x0808192b, 0x2b081908, 0x08082b19, 0x2b081908, 0x08190808, 0x2b081908, 0x0819082b, 0x2b081908,
    0x08191919, 0x2b081908, 0x08192b08, 0x2b081908, 0x082b0819, 0x2b081908, 0x19080808, 0x2b081908,
    0x1908082b, 0x2b081908, 0x19081919, 0x2b081908, 0x19082b08, 0x2b081908, 0x19190819, 0x2b081908,
    0x19191908, 0x2b081908, 0x192b0808, 0x2b081908, 0x2b080819, 0x2b081908, 0x2b081908, 0x2b081908,
    0x2b190808, 0x2b081908, 0x08080808, 0x2b081919, 0x0808082b, 0x2b081919, 0x08081919, 0x2b081919,
    0x08082b08, 0x2b081919, 0x08190819, 0x2b081919, 0x08191908, 0x2b081919, 0x082b0808, 0x2b081919,
    0x19080819, 0x2b081919, 0x19081908, 0x2b081919, 0x19190808, 0x2b081919, 0x2b080808, 0x2b081919,
    0x2b082b2b, 0x2b081919, 0x08080819, 0x2b08192b, 0x08081908, 0x2b08192b, 0x08190808, 0x2b08192b,
    0x082b2b19, 0x2b08192b, 0x19080808, 0x2b08192b, 0x08080808, 0x2b082b08, 0x08081919, 0x2b082b08,
    0x08190819, 0x2b082b08, 0x08191908, 0x2b082b08, 0x19080819, 0x2b082b08, 0x19081908, 0x2b082b08,
    0x19190808, 0x2b082b08, 0x2b2b082b, 0x2b082b08, 0x08080819, 0x2b082b19, 0x08081908, 0x2b082b19,
    0x19080808, 0x2b082b19, 0x192b1919, 0x2b082b19, 0x082b082b, 0x2b082b2b, 0x19192b08, 0x2b082b2b,
    0x19192b2b, 0x2b082b2b, 0x2b08082b, 0x2b082b2b, 0x2b2b082b, 0x2b082b2b, 0x08080819, 0x2b190808,
    0x08081908, 0x2b190808, 0x08082b19, 0x2b190808, 0x08190808, 0x2b190808, 0x0819082b, 0x2b190808,
    0x08191919, 0x2b190808, 0x08192b08, 0x2b190808, 0x082b1908, 0x2b190808, 0x19080808, 0x2b190808,
    0x1908082b, 0x2b190808, 0x19081919, 0x2b190808, 0x19082b08, 0x2b190808, 0x19190819, 0x2b190808,
    0x19191908, 0x2b190808, 0x192b0808, 0x2b190808, 0x2b080819, 0x2b190808, 0x2b081908, 0x2b190808,
    0x2b190808, 0x2b190808, 0x08080808, 0x2b190819, 0x08081919, 0x2b190819, 0x08190819, 0x2b190819,
    0x08191908, 0x2b190819, 0x19080819, 0x2b190819, 0x19081908, 0x2b190819, 0x19190808, 0x2b190819,
    0x19192b2b, 0x2b190819, 0x08080819, 0x2b19082b, 0x08081908, 0x2b19082b, 0x08190808, 0x2b19082b,
    0x19080808, 0x2b19082b, 0x2b2b192b, 0x2b19082b, 0x08080808, 0x2b191908, 0x0808082b, 0x2b191908,
    0x08081919, 0x2b191908, 0x08082b08, 0x2b191908, 0x08190819, 0x2b191908, 0x08191908, 0x2b191908,
    0x082b0808, 0x2b191908, 0x19080819, 0x2b191908, 0x19081908, 0x2b191908, 0x19190808, 0x2b191908,
    0x2b080808, 0x2b191908, 0x2b19192b, 0x2b191908, 0x08080819, 0x2b191919, 0x08081908, 0x2b191919,
    0x08190808, 0x2b191919, 0x19080808, 0x2b191919, 0x2b192b08, 0x2b191919, 0x2b2b0819, 0x2b191919,
    0x08080808, 0x2b19192b, 0x1908192b, 0x2b19192b, 0x192b1908, 0x2b19192b, 0x08080819, 0x2b192b08,
    0x08081908, 0x2b192b08, 0x08190808, 0x2b192b08, 0x082b192b, 0x2b192b08, 0x19080808, 0x2b192b08,
    0x2b2b2b19, 0x2b192b08, 0x08080808, 0x2b192b19, 0x19082b19, 0x2b192b19, 0x1919082b, 0x2b192b19,
    0x2b190808, 0x2b192b2b, 0x08080808, 0x2b2b0808, 0x08081919, 0x2b2b0808, 0x08082b2b, 0x2b2b0808,
    0x08191908, 0x2b2b0808, 0x082b082b, 0x2b2b0808, 0x082b2b2b, 0x2b2b0808, 0x19080819, 0x2b2b0808,
    0x19081908, 0x2b2b0808, 0x19190808, 0x2b2b0808, 0x2b2b082b, 0x2b2b0808, 0x2b2b2b2b, 0x2b2b0808,
    0x19080808, 0x2b2b0819, 0x192b1919, 0x2b2b0819, 0x0808082b, 0x2b2b082b, 0x08082b2b, 0x2b2b082b,
    0x082b082b, 0x2b2b082b, 0x082b2b08, 0x2b2b082b, 0x082b2b2b, 0x2b2b082b, 0x2b08082b, 0x2b2b082b,
    0x2b082b08, 0x2b2b082b, 0x2b082b2b, 0x2b2b082b, 0x2b2b2b08, 0x2b2b082b, 0x08080819, 0x2b2b1908,
    0x08081908, 0x2b2b1908, 0x08190808, 0x2b2b1908, 0x19080808, 0x2b2b1908, 0x2b082b19, 0x2b2b1908,
    0x2b2b1908, 0x2b2b1908, 0x08080808, 0x2b2b1919, 0x08192b19, 0x2b2b1919, 0x19190819, 0x2b2b192b,
    0x08082b2b, 0x2b2b2b08, 0x082b2b08, 0x2b2b2b08, 0x2b2b082b, 0x2b2b2b08, 0x19191908, 0x2b2b2b19,
    0x2b08192b, 0x2b2b2b19, 0x08082b08, 0x2b2b2b2b, 0x08082b2b, 0x2b2b2b2b, 0x082b0808, 0x2b2b2b2b,
    0x082b082b, 0x2b2b2b2b, 0x082b2b08, 0x2b2b2b2b, 0x2b082b08, 0x2b2b2b2b, 0x2b2b2b2b, 0x2b2b2b2b,
};

// The same IQ2_S grid as 2-bit codes (0, 1, 2 for 8, 25, 43), 16 bits per entry, two entries per dword
// (entry 2 i in the low half), read straight from global memory. Code of value j sits at bit {0, 8, 4, 12, 2, 10, 6, 14}[j], so with
// z = c | c << 12 the codes of values 0..3 are the bytes of z & 0x03030303 and those of values 4..7 the
// bytes of (z >> 2) & 0x03030303 (expanded with v_perm_b32). Generated from md_iq2s_grid above.
__constant__ uint32_t md_iq2s_grid_c[512] = {
    0x00020000, 0x02000101, 0x00110202, 0x01120110, 0x00200211, 0x01210022, 0x10010220, 0x11021100,
    0x10101201, 0x11111012, 0x10211210, 0x11221120, 0x20001221, 0x21012002, 0x20112200, 0x20202110,
    0x22222121, 0x01040005, 0x02050106, 0x00160014, 0x02140115, 0x01240025, 0x10061004, 0x12041105,
    0x11141015, 0x12151116, 0x11251024, 0x20051224, 0x20142104, 0x21152016, 0x21242025, 0x000a0008,
    0x02080109, 0x01180019, 0x022a0028, 0x11081009, 0x1209110a, 0x11191018, 0x21092008, 0x2118220a,
    0x0401202a, 0x05020500, 0x04100601, 0x05110412, 0x04210610, 0x05220520, 0x14000621, 0x15011402,
    0x16021600, 0x15101411, 0x16111512, 0x14221420, 0x24011521, 0x25022500, 0x24102601, 0x26102511,
    0x25202421, 0x04060404, 0x06040505, 0x04150606, 0x05160514, 0x04240615, 0x06240525, 0x15041405,
    0x16051506, 0x14161414, 0x16141515, 0x15241425, 0x24062404, 0x26042505, 0x25142415, 0x04092424,
    0x050a0508, 0x04180609, 0x14080519, 0x16081509, 0x15181419, 0x24091428, 0x24182508, 0x08020800,
    0x0a000901, 0x09100811, 0x0a110912, 0x09210820, 0x18010a22, 0x19021900, 0x18101a01, 0x19111812,
    0x18211a10, 0x28001920, 0x29102901, 0x08052a22, 0x08140904, 0x09150816, 0x08250a14, 0x19051804,
    0x18151a04, 0x18241914, 0x28142805, 0x08190808, 0x082a0918, 0x0a2a0a28, 0x2a191818, 0x01400041,
    0x02410142, 0x00520050, 0x02500151, 0x01600061, 0x10400162, 0x11411042, 0x10511240, 0x11521150,
    0x10601251, 0x11611062, 0x20411260, 0x21422140, 0x21512050, 0x20612250, 0x00442160, 0x01450046,
    0x02460244, 0x01540055, 0x02550156, 0x00660064, 0x02640165, 0x11441045, 0x12451146, 0x10561054,
    0x12541155, 0x11641065, 0x20462044, 0x22442145, 0x21542055, 0x01480049, 0x00580249, 0x00690159,
    0x10480168, 0x10591149, 0x20491158, 0x20582148, 0x04420440, 0x06400541, 0x05500451, 0x06510552,
    0x05610460, 0x14410660, 0x15421540, 0x14501641, 0x15511452, 0x14611650, 0x24401560, 0x25412442,
    0x24512640, 0x24602550, 0x05440445, 0x06450546, 0x04560454, 0x06540555, 0x05640465, 0x14461444,
    0x16441545, 0x15541455, 0x24451464, 0x24542544, 0x05490448, 0x04590648, 0x04680558, 0x15481449,
    0x24481458, 0x0841266a, 0x09420940, 0x08500a41, 0x0a500951, 0x18400861, 0x19411842, 0x18511a40,
    0x18601950, 0x29402841, 0x08460844, 0x0a440945, 0x09540855, 0x18450864, 0x18541944, 0x28661a65,
    0x08580948, 0x195a1848, 0x00820080, 0x02800181, 0x01900091, 0x02910192, 0x01a100a0, 0x108102a2,
    0x10901180, 0x11911092, 0x208011a0, 0x21902282, 0x008522a2, 0x00940184, 0x01950096, 0x108400a5,
    0x11851086, 0x11941095, 0x208510a4, 0x20942184, 0x028a0088, 0x02a800aa, 0x118802aa, 0x22881098,
    0x22a8228a, 0x05800481, 0x06810582, 0x05910490, 0x04a10690, 0x148005a0, 0x15811482, 0x14911680,
    0x14a01590, 0x25802481, 0x04842490, 0x06840585, 0x05940495, 0x148504a4, 0x14941584, 0x248415a6,
    0x05880489, 0x14880498, 0x08801699, 0x08910981, 0x18810990, 0x18901980, 0x2aa22a82, 0x09840885,
    0x29950894, 0x08aa0a8a, 0x2a8819a8, 0x40012a8a, 0x41024100, 0x40104201, 0x41114012, 0x42124210,
    0x41204021, 0x50004122, 0x51015002, 0x52025200, 0x51105011, 0x52115112, 0x50225020, 0x60015121,
    0x60106100, 0x62106111, 0x61206021, 0x40064004, 0x42044105, 0x41144015, 0x42154116, 0x40264024,
    0x50054125, 0x51065104, 0x50145205, 0x51155016, 0x50255214, 0x60045124, 0x61056006, 0x60156204,
    0x60246114, 0x41084009, 0x401a4018, 0x42184119, 0x50084128, 0x52085109, 0x51185019, 0x60095028,
    0x44006108, 0x45014402, 0x46024600, 0x45104411, 0x46114512, 0x44224420, 0x46204521, 0x55005401,
    0x56015502, 0x54125410, 0x56105511, 0x55205421, 0x64026400, 0x66006501, 0x65106411, 0x44056420,
    0x45064504, 0x44144605, 0x45154416, 0x44254614, 0x54044524, 0x55055406, 0x54155604, 0x54245514,
    0x64055626, 0x64146504, 0x440a4408, 0x46084509, 0x45184419, 0x54094428, 0x54185508, 0x65296408,
    0x49004801, 0x48104a01, 0x49114812, 0x48214a10, 0x58004920, 0x59015802, 0x58115a00, 0x58205910,
    0x68106900, 0x48064804, 0x4a044905, 0x49144815, 0x58054824, 0x58145904, 0x69166804, 0x49084809,
    0x58084818, 0x40424040, 0x42404141, 0x41504051, 0x42514152, 0x40624060, 0x42604161, 0x51405041,
    0x52415142, 0x50525050, 0x52505151, 0x51605061, 0x60426040, 0x62406141, 0x61506051, 0x41444045,
    0x42454146, 0x40564054, 0x42544155, 0x41644065, 0x50465044, 0x52445145, 0x51545055, 0x60455064,
    0x60546144, 0x41494048, 0x40594248, 0x40684158, 0x51485049, 0x52695058, 0x44416048, 0x45424540,
    0x44504641, 0x45514452, 0x44614650, 0x54404560, 0x55415442, 0x54515640, 0x54605550, 0x65406441,
    0x44446450, 0x45454446, 0x44554644, 0x44644554, 0x55445445, 0x64445454, 0x45484449, 0x456a4458,
    0x48405448, 0x49414842, 0x48514a40, 0x48604950, 0x59405841, 0x5a525850, 0x48456840, 0x48544944,
    0x48485844, 0x69494a59, 0x40816a68, 0x41824180, 0x40924090, 0x42904191, 0x41a040a1, 0x51815080,
    0x50915280, 0x50a05190, 0x60906180, 0x40864084, 0x42844185, 0x41944095, 0x508540a4, 0x50945184,
    0x62956084, 0x40984188, 0x519a5088, 0x448060a9, 0x46804581, 0x45904491, 0x548144a0, 0x54905580,
    0x44856480, 0x44944584, 0x56865484, 0x649656a4, 0x65984488, 0x49804881, 0x59a14890, 0x48846a90,
    0x588a4aa6, 0x800068a9, 0x81018002, 0x80118200, 0x82118110, 0x81218020, 0x91009001, 0x90129010,
    0x92109111, 0xa0009021, 0xa011a101, 0x8005a110, 0x82058104, 0x80168014, 0x82148115, 0x81248025,
    0x90069004, 0x92049105, 0x91149015, 0xa104a005, 0xa225a014, 0x81098008, 0x8019820a, 0x90098118,
    0x90189108, 0x85008401, 0x86018502, 0x84128410, 0x86108511, 0x94008421, 0x95019402, 0x94119600,
    0x94209510, 0xa500a401, 0x8404a410, 0x85058406, 0x84158604, 0x84248514, 0x95049405, 0xa4049414,
    0x8409a606, 0x84188508, 0x94088629, 0x89018800, 0x89108811, 0x99009801, 0xa8229810, 0x89048805,
    0x99259804, 0x9a18882a, 0xa80a9a1a, 0x8041a82a, 0x82418140, 0x80528050, 0x82508151, 0x90408160,
    0x91419042, 0x90519240, 0x90609150, 0xa140a041, 0x8044a050, 0x80558145, 0x90458154, 0x90549144,
    0x80499256, 0x80588148, 0xa16a9048, 0x84428440, 0x86408541, 0x85508451, 0x94418460, 0x94509540,
    0xa552a440, 0x85448445, 0x94448454, 0xa465a654, 0x954a8448, 0x88419568, 0x88508940, 0x98408962,
    0x8844aa61, 0x98569a45, 0x8080a858, 0x82828181, 0x80a28190, 0x908182a2, 0x90909180, 0xa2a2a0a2,
    0x91a59084, 0x828a808a, 0x82a880aa, 0xa08a82aa, 0xa28aa288, 0x8481a2a8, 0x84908580, 0xa6819480,
    0x8484a5a0, 0x94998695, 0x8aa08a82, 0x9994a8a2, 0x8a88a986, 0x88a88a8a, 0x8aa888aa, 0xaaaaaa88,
};

// IQ2_S (Qwen3.8-Flash-Next UD-IQ3_XXS routed ffn_gate / ffn_up): 256 values per 82-byte block, 2-byte aligned:
//   d f16 [0, 2) | qs[32] [2, 34) | signs[32] [34, 66) | qh[8] [66, 74) | scales[8] [74, 82)
// Unit u covers sub-block ib = u & 7 (32 values) as four groups l = 0..3 of eight values: grid index
// qs[4 ib + l] | ((qh[ib] >> 2 l) & 3) << 8, the sign of value j is bit j of signs[4 ib + l], and the scale of
// groups 0, 1 (2, 3) is d * (0.5 + nibble) / 4 = d * (2 * nibble + 1) / 8 with the low (high) nibble of
// scales[ib]. The grid is looked up as 2-bit codes in md_iq2s_grid_c (global, not staged in LDS).
struct IQ2_S {
    static constexpr uint32_t kBlockElems = 256;
    static constexpr uint32_t kBlockBytes = 82;

    // raw per-unit fields, loaded separately from the math so the first unit can be issued before the prologue
    struct Raw {
        uint32_t qs, signs, qh, sc, d;
    };

    __device__ __forceinline__ static Raw load(const uint8_t * row, uint32_t u) {
        const uint8_t * blk = row + (u >> 3) * kBlockBytes;
        const uint32_t  ib  = u & 7;
        Raw             w;
        w.qs    = (uint32_t) ld16(blk + 2 + 4 * ib) | ((uint32_t) ld16(blk + 4 + 4 * ib) << 16);
        w.signs = (uint32_t) ld16(blk + 34 + 4 * ib) | ((uint32_t) ld16(blk + 36 + 4 * ib) << 16);
        w.qh    = blk[66 + ib];
        w.sc    = blk[74 + ib];
        w.d     = ld16(blk);
        return w;
    }

    // signed grid bytes for four values: perm selector byte j = code_j | sign_j << 2 picks from
    // {8, 25, 43, 0} (bytes 0..3) or their negations (bytes 4..7)
    __device__ __forceinline__ static uint32_t expand4(uint32_t codes, uint32_t s4) {
        const uint32_t sel = (codes & 0x03030303u) | ((s4 * 0x00810204u) & 0x04040404u);
        return __builtin_amdgcn_perm(0x00D5E7F8u, 0x002B1908u, sel);
    }

    // no LDS grid: the 2 KB code table is read through the (L0 / L2 resident) constant global table
    __device__ __forceinline__ static float compute(const Raw & w, uint32_t u, const uint32_t * s_q,
                                                    const float * s_d) {
        const uint32_t * aq   = s_q + u * 8;
        const uint16_t * grid = reinterpret_cast<const uint16_t *>(md_iq2s_grid_c);
        int acc[2] = { 0, 0 };
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t idx = ((w.qs >> (8 * l)) & 0xFFu) | (((w.qh >> (2 * l)) & 3u) << 8);
            const uint32_t s8  = (w.signs >> (8 * l)) & 0xFFu;
            const uint32_t c   = grid[idx];
            const uint32_t z   = c | (c << 12);
            int a = acc[l >> 1];
            a = dot_ss(expand4(z, s8 & 0xFu), aq[2 * l], a);
            a = dot_ss(expand4(z >> 2, s8 >> 4), aq[2 * l + 1], a);
            acc[l >> 1] = a;
        }
        const int isum = (int) (2 * (w.sc & 0xFu) + 1) * acc[0] + (int) (2 * (w.sc >> 4) + 1) * acc[1];
        return f16_to_f32((uint16_t) w.d) * 0.125f * s_d[u] * (float) isum;
    }

    __device__ __forceinline__ static float unit(const uint8_t * row, uint32_t u, const uint32_t * s_q,
                                                 const float * s_d) {
        return compute(load(row, u), u, s_q, s_d);
    }
};

// formats whose prologue overlaps the first unit's weight loads and stages the activation with float4 loads
template <class F> struct FastPrologue { static constexpr bool value = false; };
template <> struct FastPrologue<IQ2_S> { static constexpr bool value = true; };

// grid formats: the code book staged into LDS (GridWords dwords from GridOf::table)
template <class F> struct GridOf { static constexpr uint32_t kWords = 0; };
template <> struct GridOf<IQ3_S> {
    static constexpr uint32_t kWords = 512;
    __device__ __forceinline__ static const uint32_t * table() { return md_iq3s_grid; }
};
template <class F> struct UsesGrid { static constexpr bool value = GridOf<F>::kWords != 0; };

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

// float4 variant of stage_activation: each lane quantizes kV4 * 4 consecutive values, 8 / kV4 lanes share a
// q8_1 block. Same rounding as stage_activation (amax is order-independent), so the staged bytes and scales
// are bit-identical. k is a multiple of 256, so every active lane group is complete. No barrier: the caller
// issues it.
template <int kV4>
__device__ __forceinline__ void stage_activation_x4(const float * __restrict__ x, uint32_t k, uint32_t * s_q,
                                                    float * s_d) {
    constexpr uint32_t kLanesPerBlock = 8 / kV4;
    const float4 *     x4             = reinterpret_cast<const float4 *>(x);
    for (uint32_t i = threadIdx.x; i < k / (4 * kV4); i += kThreads) {
        float4 v[kV4];
#pragma unroll
        for (int j = 0; j < kV4; ++j) {
            v[j] = x4[i * kV4 + j];
        }
        float a = 0.0f;
#pragma unroll
        for (int j = 0; j < kV4; ++j) {
            a = fmaxf(a, fmaxf(fmaxf(fabsf(v[j].x), fabsf(v[j].y)), fmaxf(fabsf(v[j].z), fabsf(v[j].w))));
        }
#pragma unroll
        for (uint32_t o = kLanesPerBlock / 2; o > 0; o >>= 1) {
            a = fmaxf(a, __shfl_xor(a, o, 32));
        }
        const float d  = a / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
#pragma unroll
        for (int j = 0; j < kV4; ++j) {
            const uint32_t q0 = (uint8_t) (int8_t) __builtin_roundf(v[j].x * id);
            const uint32_t q1 = (uint8_t) (int8_t) __builtin_roundf(v[j].y * id);
            const uint32_t q2 = (uint8_t) (int8_t) __builtin_roundf(v[j].z * id);
            const uint32_t q3 = (uint8_t) (int8_t) __builtin_roundf(v[j].w * id);
            s_q[i * kV4 + j]  = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        }
        if ((i & (kLanesPerBlock - 1)) == 0) {
            s_d[i / kLanesPerBlock] = d;
        }
    }
}

// IQ2_S prologue knobs (gfx1151 sweep: 16 values per lane beat 4 / 8; prefetching 2 units did not help)
#ifndef MD_IQ2S_V4
#define MD_IQ2S_V4 4  // float4s per lane in stage_activation_x4
#endif
#ifndef MD_IQ2S_PRE
#define MD_IQ2S_PRE 1  // units per row whose weights are loaded before the barrier
#endif

// lane-group reduction + store, shared by the FastPrologue path (same code as the generic tail)
template <int R, bool kSwiGLU>
__device__ __forceinline__ void finish_rows(float * acc, float * acc_up, float * __restrict__ dst, uint32_t token,
                                            uint32_t route, uint32_t route_count, uint32_t n, uint32_t row0,
                                            uint32_t sub, uint32_t lpr) {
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

// IQ2_S decode: the first unit's raw weights are issued before the grid / activation staging and the barrier,
// the grid copy issues all its loads before one wait, and the activation is staged with float4 loads.
template <class F, int R, bool kSwiGLU>
__device__ __forceinline__ void mmid_decode_fast(const uint8_t * __restrict__ w, const uint8_t * __restrict__ w_up,
                                                 const float * __restrict__ x, const int32_t * __restrict__ ids,
                                                 float * __restrict__ dst, uint32_t k, uint32_t n,
                                                 uint32_t expert_count, uint32_t route_count, uint32_t route_stride,
                                                 uint32_t input_rows, uint32_t lanes_per_row_log2, uint32_t * s_q,
                                                 float * s_d, uint32_t * s_grid) {
    const uint32_t route = blockIdx.y;
    const uint32_t token = blockIdx.z;
    int32_t        e     = ids[token * route_stride + route];
    e                    = e < 0 ? 0 : (e >= (int32_t) expert_count ? (int32_t) expert_count - 1 : e);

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
    const uint32_t units = k / 32;

    // first unit: issue its weight loads before the barrier so DRAM latency overlaps the prologue
    // (a lane with no such unit reads unit 0, so the load stays inside the row)
    constexpr int   kPre = MD_IQ2S_PRE;
    typename F::Raw pre[kPre][R];
    typename F::Raw pre_up[kPre][R];
    auto load_first = [&]() {
#pragma unroll
        for (int p = 0; p < kPre; ++p) {
            const uint32_t up = sub + p * lpr;
            const uint32_t uc = up < units ? up : 0;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                pre[p][r] = F::load(rows[r], uc);
                if constexpr (kSwiGLU) {
                    pre_up[p][r] = F::load(rows_up[r], uc);
                }
            }
        }
    };
    load_first();
    // no grid staging: IQ2_S reads its compact grid from the global constant table
    stage_activation_x4<MD_IQ2S_V4>(x + ((size_t) token * input_rows + (input_rows == 1 ? 0 : route)) * k, k, s_q, s_d);
    __syncthreads();

    float acc[R];
    float acc_up[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        acc[r]    = 0.0f;
        acc_up[r] = 0.0f;
    }
#pragma unroll
    for (int p = 0; p < kPre; ++p) {
        const uint32_t up = sub + p * lpr;
        if (up < units) {
#pragma unroll
            for (int r = 0; r < R; ++r) {
                acc[r] += F::compute(pre[p][r], up, s_q, s_d);
                if constexpr (kSwiGLU) {
                    acc_up[r] += F::compute(pre_up[p][r], up, s_q, s_d);
                }
            }
        }
    }
    for (uint32_t u = sub + kPre * lpr; u < units; u += lpr) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            acc[r] += F::unit(rows[r], u, s_q, s_d);
            if constexpr (kSwiGLU) {
                acc_up[r] += F::unit(rows_up[r], u, s_q, s_d);
            }
        }
    }
    finish_rows<R, kSwiGLU>(acc, acc_up, dst, token, route, route_count, n, row0, sub, lpr);
}

template <class F, int R, bool kSwiGLU>
__device__ __forceinline__ void mmid_decode(const uint8_t * __restrict__ w, const uint8_t * __restrict__ w_up,
                                            const float * __restrict__ x, const int32_t * __restrict__ ids,
                                            float * __restrict__ dst, uint32_t k, uint32_t n, uint32_t expert_count,
                                            uint32_t route_count, uint32_t route_stride, uint32_t input_rows,
                                            uint32_t lanes_per_row_log2) {
    __shared__ uint32_t s_q[kMaxK / 4];
    __shared__ float    s_d[kMaxK / 32];
    __shared__ uint32_t s_grid[UsesGrid<F>::value ? GridOf<F>::kWords : 1];
    if constexpr (FastPrologue<F>::value) {
        mmid_decode_fast<F, R, kSwiGLU>(w, w_up, x, ids, dst, k, n, expert_count, route_count, route_stride,
                                        input_rows, lanes_per_row_log2, s_q, s_d, s_grid);
        return;
    } else {

    const uint32_t route = blockIdx.y;
    const uint32_t token = blockIdx.z;
    int32_t        e     = ids[token * route_stride + route];
    e                    = e < 0 ? 0 : (e >= (int32_t) expert_count ? (int32_t) expert_count - 1 : e);

    if constexpr (UsesGrid<F>::value) {
        const uint32_t * table = GridOf<F>::table();
        for (uint32_t i = threadIdx.x; i < GridOf<F>::kWords; i += kThreads) {
            s_grid[i] = table[i];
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
}

}  // namespace moe_decode

// Rows per lane group, picked by a sweep on gfx1151 with 16 lanes per row (real GGUF experts,
// GLM-4.7-Flash / gpt-oss-20b / Qwen3.6-35B-A3B shapes).
#define MOE_DECODE_ENTRIES(tag, fmt, rows)                                                                         \
    extern "C" __global__ void __launch_bounds__(moe_decode::kThreads)                                              \
        HRX_SYM(moe_decode_mmid_##tag)(const uint8_t * w, const float * x, const int32_t * ids, float * dst, uint32_t k,     \
                              uint32_t n, uint32_t expert_count, uint32_t route_count, uint32_t route_stride,       \
                              uint32_t input_rows, uint32_t lanes_per_row_log2) {                                   \
        moe_decode::mmid_decode<moe_decode::fmt, rows, false>(w, nullptr, x, ids, dst, k, n, expert_count,          \
                                                              route_count, route_stride, input_rows,                \
                                                              lanes_per_row_log2);                                  \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(moe_decode::kThreads)                                              \
        HRX_SYM(moe_decode_swiglu_##tag)(const uint8_t * w_gate, const uint8_t * w_up, const float * x, const int32_t * ids,  \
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
MOE_DECODE_ENTRIES(iq2_s, IQ2_S, 2)
