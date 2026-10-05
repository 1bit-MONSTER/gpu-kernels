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
// route_count experts, native GGUF expert weights (Q4_K, Q5_K, Q5_1, Q6_K, Q8_0, MXFP4), f32 activations and
// output. Also a fused gate/up + SwiGLU variant: out = silu(gate . x) * (up . x).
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

    const uint32_t route = blockIdx.y;
    const uint32_t token = blockIdx.z;
    int32_t        e     = ids[token * route_stride + route];
    e                    = e < 0 ? 0 : (e >= (int32_t) expert_count ? (int32_t) expert_count - 1 : e);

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
            acc[r] += F::unit(rows[r], u, s_q, s_d);
            if constexpr (kSwiGLU) {
                acc_up[r] += F::unit(rows_up[r], u, s_q, s_d);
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
MOE_DECODE_ENTRIES(q5_1, Q5_1, 4)
MOE_DECODE_ENTRIES(q5_k, Q5_K, 2)
