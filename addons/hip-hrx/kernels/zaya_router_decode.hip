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

// ZAYA1 MoE router after its down projection, for one token, in one workgroup (HRX backend).
// Clean-room from the ZayaRouter math (Zyphra modeling_zaya.py, Apache-2.0) as llama.cpp's
// src/models/zaya.cpp builds it:
//
//   v      = down + eda                                  (eda optional; v is written when has_eda)
//   eda'   = v * eda_scale'                              (optional: the next layer's EDA input)
//   h      = rms_norm(v, eps) * norm_w
//   a      = gelu(W0 h + b0)          W0 [D x D] Q4_K
//   b      = gelu(W2 a + b2)          W2 [D x D] Q4_K
//   p      = softmax(W4 b)            W4 [(E + 1) x D] Q4_K; slot E is the skip expert
//   q      = p[0..E) + bias[0..E)
//   order  = argsort(q, descending)   written whole; order[0] routes the token
//   weight = p[order[0]]
//   keep   = step(q[order[0]] - (p[E] + bias[E]))       0 when the skip slot wins
//
// D = 256 (one Q4_K block per row), E + 1 <= 128. One workgroup of 1024 threads (32 wave32). A
// 256-wide Q4_K row is one block; 8 lanes share it (32 weights each, against the activation
// quantized to block_q8_1_x4 in LDS, int8 dot products, as ggml's CPU Q4_K x q8_K dot does), 128
// lane groups take two rows each. Every weight load is issued at the start, before the norm.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include "zaya_fmt.h"


namespace zaya_router {

constexpr uint32_t kD       = 256;
constexpr uint32_t kThreads = 1024;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kGroups  = kThreads / 8;  // 8-lane groups
constexpr int      kRowsPerGroup = kD / kGroups;

__device__ __forceinline__ float half_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

// gelu with the tanh form, tanh(z) = 2 / (1 + exp(-2 z)) - 1 (as ggml-hrx's unary kernel)
__device__ __forceinline__ float gelu(float x) {
    const float z = 0.79788456080286544f * x * (1.0f + 0.044715f * x * x);
    const float t = 2.0f / (1.0f + __expf(-2.0f * z)) - 1.0f;
    return 0.5f * x * (1.0f + t);
}

__device__ __forceinline__ int dot_su(uint32_t a_signed, uint32_t b_unsigned, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a_signed, false, (int) b_unsigned, c, false);
}

// Lane j (0..7) of a Q4_K block (header hdr, codes q = bytes 16 + 16 j) against the block_q8_1_x4
// activation act (256 values): codes hold values 64 c + 16 h + i (low nibbles, sub-block 2c) and
// 64 c + 32 + 16 h + i (high, 2c + 1), c = j >> 1, h = j & 1.
__device__ __forceinline__ float q8_lane_dot(const uint4 hdr, const uint4 q, const uint8_t * act, uint32_t j) {
    const uint32_t  c   = j >> 1;
    const uint32_t  h   = j & 1u;
    const uint8_t * grp = act + (c >> 1) * 144u;
    const uint32_t  sub = 2u * (c & 1u);
    const uint2     ds  = *(const uint2 *) (grp + 4u * sub);
    const uint4     alo = *(const uint4 *) (grp + 16u + 32u * sub + 16u * h);
    const uint4     ahi = *(const uint4 *) (grp + 16u + 32u * (sub + 1u) + 16u * h);
    const uint32_t  qw[4] = { q.x, q.y, q.z, q.w };
    const uint32_t  al[4] = { alo.x, alo.y, alo.z, alo.w };
    const uint32_t  ah[4] = { ahi.x, ahi.y, ahi.z, ahi.w };
    int             i_lo = 0, i_hi = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        i_lo = dot_su(al[w], qw[w] & 0x0F0F0F0Fu, i_lo);
        i_hi = dot_su(ah[w], (qw[w] >> 4) & 0x0F0F0F0Fu, i_hi);
    }
    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    const uint32_t sh = 16u * (c & 1u);
    uint32_t       sc_lo, sc_hi, m_lo, m_hi;
    if (c < 2) {
        sc_lo = (s0 >> sh) & 63u;
        sc_hi = (s0 >> (sh + 8u)) & 63u;
        m_lo  = (s1 >> sh) & 63u;
        m_hi  = (s1 >> (sh + 8u)) & 63u;
    } else {
        sc_lo = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4);
        sc_hi = ((s2 >> (sh + 8u)) & 15u) | (((s0 >> (sh + 14u)) & 3u) << 4);
        m_lo  = ((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4);
        m_hi  = ((s2 >> (sh + 12u)) & 15u) | (((s1 >> (sh + 14u)) & 3u) << 4);
    }
    const float d    = half_lo(hdr.x);
    const float dmin = half_hi(hdr.x);
    const float dot  = (float) sc_lo * half_lo(ds.x) * (float) i_lo + (float) sc_hi * half_lo(ds.y) * (float) i_hi;
    const float mins = (float) m_lo * half_hi(ds.x) + (float) m_hi * half_hi(ds.y);
    return d * dot - 0.5f * dmin * mins;
}

// x (f32, 256 values in LDS) -> block_q8_1_x4 in LDS (2 groups of 128: halves d0 s0 .. d3 s3, then
// 128 int8), one wave per 32-value block
__device__ __forceinline__ void quantize_q8(const float * s_x, uint8_t * s_q) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    if (wave < kD / 32u) {
        const uint32_t blk  = wave;
        const float    y    = s_x[blk * 32u + lane];
        float          amax = fabsf(y);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor(amax, o, 32));
        }
        const float d   = amax / 127.0f;
        const float inv = d != 0.0f ? 1.0f / d : 0.0f;
        const float q   = roundf(y * inv);
        float       sum = q;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            sum += __shfl_xor(sum, o, 32);
        }
        uint8_t * grp = s_q + (blk >> 2) * 144u;
        grp[16u + 32u * (blk & 3u) + lane] = (uint8_t) (int8_t) q;
        if (lane == 0) {
            _Float16 * hds            = (_Float16 *) grp;
            hds[2u * (blk & 3u)]      = (_Float16) d;
            hds[2u * (blk & 3u) + 1u] = (_Float16) (sum * d);
        }
    }
}

// R rows of a [n x 256] matrix for this lane's 8-lane group: rows group + k * kGroups. F < 0: Q4_K;
// otherwise a zaya_fmt.h format (Q8_0 / Q4_0 / IQ4_XS).
template <int R, int F = -1> struct Rows {
    uint4 hdr[R], q[R];
};

template <int R, int F> struct RowsF {
    zfmt::Raw raw[R];
};

template <int R>
__device__ __forceinline__ Rows<R> load_rows(const uint8_t * __restrict__ w, uint32_t n) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t group = threadIdx.x >> 3;
    Rows<R>        rows;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const uint32_t r   = group + k * kGroups;
        const uint8_t * blk = w + (size_t) (r < n ? r : 0) * 144u;
        rows.hdr[k]        = *(const uint4 *) blk;
        rows.q[k]          = *(const uint4 *) (blk + 16u + 16u * (lane & 7u));
    }
    return rows;
}

template <int R, int F>
__device__ __forceinline__ RowsF<R, F> load_rows_f(const uint8_t * __restrict__ w, uint32_t n) {
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t group = threadIdx.x >> 3;
    RowsF<R, F>    rows;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const uint32_t r = group + k * kGroups;
        rows.raw[k]      = zfmt::load_raw<F>(w + (size_t) (r < n ? r : 0) * zfmt::superblock_bytes<F>(), lane & 7u);
    }
    return rows;
}

// the bias of each of this group's rows (read early, with the weights)
template <int R>
__device__ __forceinline__ void load_bias(const float * __restrict__ bias, uint32_t n, float (&b)[R]) {
    const uint32_t group = threadIdx.x >> 3;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const uint32_t r = group + k * kGroups;
        b[k]             = bias != nullptr && r < n ? bias[r] : 0.0f;
    }
}

template <int R, bool GELU>
__device__ __forceinline__ void gemv_rows(const Rows<R> & rows, const float (&bias)[R], uint32_t n,
                                          const uint8_t * s_q, float * s_y) {
    const uint32_t j     = threadIdx.x & 7u;
    const uint32_t group = threadIdx.x >> 3;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const uint32_t r = group + k * kGroups;
        float          v = q8_lane_dot(rows.hdr[k], rows.q[k], s_q, j);
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (j == 0 && r < n) {
            v      = v + bias[k];
            s_y[r] = GELU ? gelu(v) : v;
        }
    }
}

template <int R, bool GELU, int F>
__device__ __forceinline__ void gemv_rows(const RowsF<R, F> & rows, const float (&bias)[R], uint32_t n,
                                          const uint8_t * s_q, float * s_y) {
    const uint32_t j     = threadIdx.x & 7u;
    const uint32_t group = threadIdx.x >> 3;
#pragma unroll
    for (int k = 0; k < R; ++k) {
        const uint32_t r = group + k * kGroups;
        float          v = zfmt::dot_q8<F>(rows.raw[k], s_q, j);
        v += __shfl_xor(v, 4, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 1, 32);
        if (j == 0 && r < n) {
            v      = v + bias[k];
            s_y[r] = GELU ? gelu(v) : v;
        }
    }
}

__device__ __forceinline__ float block_sum(float v, float * s_red) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    if ((threadIdx.x & 31u) == 0) {
        s_red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float s = 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < kWaves; ++i) {
        s += s_red[i];
    }
    return s;
}

}  // namespace zaya_router

namespace zaya_router {
template <int R, int F> __device__ __forceinline__ auto load(const uint8_t * __restrict__ w, uint32_t n) {
    if constexpr (F < 0) {
        return load_rows<R>(w, n);
    } else {
        return load_rows_f<R, F>(w, n);
    }
}
}  // namespace zaya_router

// Bindings: down [D], eda [D] (read when has_eda), norm_w [D], W0, b0, W2, b2, W4, bias [E + 1],
// v_out [D] (written when has_eda), order [E] i32, weight [1], keep [1], next_scale [D], next_eda [D]
// (when has_next). Parameters: expert_count E, has_eda, has_next, eps (f32 bits). One workgroup of
// 1024 threads.
namespace zaya_router {

template <int F = -1>
__device__ __forceinline__ void router_body(const float * __restrict__ down, const float * __restrict__ eda, const float * __restrict__ norm_w,
                       const uint8_t * __restrict__ w0, const float * __restrict__ b0, const uint8_t * __restrict__ w2,
                       const float * __restrict__ b2, const uint8_t * __restrict__ w4, const float * __restrict__ bias,
                       float * __restrict__ v_out, int32_t * __restrict__ order, float * __restrict__ weight,
                       float * __restrict__ keep, const float * __restrict__ next_scale, float * __restrict__ next_eda,
                       uint32_t expert_count, uint32_t has_eda, uint32_t has_next, uint32_t eps_bits) {
    __shared__ float s_v[kD];
    __shared__ float s_a[kD];
    __shared__ float s_red[kWaves];
    __shared__ __attribute__((aligned(16))) uint8_t s_q[2 * 144];
    const uint32_t t = threadIdx.x;

    // all weights in flight first: they do not depend on anything computed here
    const auto r0 = load<kRowsPerGroup, F>(w0, kD);
    const auto r2 = load<kRowsPerGroup, F>(w2, kD);
    const auto r4 = load<1, F>(w4, expert_count + 1);
    float bias0[kRowsPerGroup], bias2[kRowsPerGroup], bias4[1];
    load_bias<kRowsPerGroup>(b0, kD, bias0);
    load_bias<kRowsPerGroup>(b2, kD, bias2);
    load_bias<1>(nullptr, 0, bias4);
    const float sel_bias = t < expert_count + 1 ? bias[t] : 0.0f;

    float v = 0.0f;
    if (t < kD) {
        v = down[t];
        if (has_eda) {
            v += eda[t];
            v_out[t] = v;
        }
        if (has_next) {
            next_eda[t] = v * next_scale[t];
        }
    }
    const float ss    = block_sum(v * v, s_red);
    const float scale = rsqrtf(ss / (float) kD + __builtin_bit_cast(float, eps_bits));
    if (t < kD) {
        s_v[t] = v * scale * norm_w[t];
    }
    __syncthreads();
    quantize_q8(s_v, s_q);
    __syncthreads();
    gemv_rows<kRowsPerGroup, true>(r0, bias0, kD, s_q, s_a);
    __syncthreads();
    quantize_q8(s_a, s_q);
    __syncthreads();
    gemv_rows<kRowsPerGroup, true>(r2, bias2, kD, s_q, s_v);
    __syncthreads();
    quantize_q8(s_v, s_q);
    __syncthreads();
    gemv_rows<1, false>(r4, bias4, expert_count + 1, s_q, s_a);
    __syncthreads();
    if (t >= 32) {
        return;
    }
    // softmax over E + 1 logits, one per lane
    const uint32_t n     = expert_count + 1;
    const float    logit = t < n ? s_a[t] : -INFINITY;
    float          m     = logit;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m = fmaxf(m, __shfl_xor(m, o, 32));
    }
    const float e   = t < n ? expf(logit - m) : 0.0f;
    float       sum = e;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        sum += __shfl_xor(sum, o, 32);
    }
    const float p      = e / sum;
    const float q      = t < n ? p + sel_bias : -INFINITY;
    const float q_skip = __shfl(q, (int) expert_count, 32);
    // descending rank among the E routed experts; ties keep the lower index first
    uint32_t rank = 0;
    for (uint32_t i = 0; i < expert_count; ++i) {
        const float qi = __shfl(q, (int) i, 32);
        rank += (qi > q || (qi == q && i < t)) ? 1u : 0u;
    }
    if (t < expert_count) {
        order[rank] = (int32_t) t;
        if (rank == 0) {
            weight[0] = p;
            keep[0]   = (q - q_skip) > 0.0f ? 1.0f : 0.0f;
        }
    }
}

}  // namespace zaya_router

extern "C" __global__ void __launch_bounds__(1024)
HRX_SYM(zaya_router_decode_q4k)(const float * __restrict__ down, const float * __restrict__ eda, const float * __restrict__ norm_w,
                       const uint8_t * __restrict__ w0, const float * __restrict__ b0, const uint8_t * __restrict__ w2,
                       const float * __restrict__ b2, const uint8_t * __restrict__ w4, const float * __restrict__ bias,
                       float * __restrict__ v_out, int32_t * __restrict__ order, float * __restrict__ weight,
                       float * __restrict__ keep, const float * __restrict__ next_scale, float * __restrict__ next_eda,
                       uint32_t expert_count, uint32_t has_eda, uint32_t has_next, uint32_t eps_bits) {
    zaya_router::router_body(down, eda, norm_w, w0, b0, w2, b2, w4, bias, v_out, order, weight, keep, next_scale, next_eda, expert_count, has_eda, has_next, eps_bits);
}

// The same router with W0, W2, W4 in a zaya_fmt.h format.
#define ZAYA_ROUTER_FMT(NAME, F)                                                                                    \
    extern "C" __global__ void __launch_bounds__(1024)                                                             \
    HRX_SYM(NAME)(const float * __restrict__ down, const float * __restrict__ eda, const float * __restrict__ norm_w,       \
         const uint8_t * __restrict__ w0, const float * __restrict__ b0, const uint8_t * __restrict__ w2,          \
         const float * __restrict__ b2, const uint8_t * __restrict__ w4, const float * __restrict__ bias,          \
         float * __restrict__ v_out, int32_t * __restrict__ order, float * __restrict__ weight,                    \
         float * __restrict__ keep, const float * __restrict__ next_scale, float * __restrict__ next_eda,          \
         uint32_t expert_count, uint32_t has_eda, uint32_t has_next, uint32_t eps_bits) {                          \
        zaya_router::router_body<F>(down, eda, norm_w, w0, b0, w2, b2, w4, bias, v_out, order, weight, keep,       \
                                    next_scale, next_eda, expert_count, has_eda, has_next, eps_bits);             \
    }

ZAYA_ROUTER_FMT(zaya_router_decode_q80, zfmt::kQ80)
ZAYA_ROUTER_FMT(zaya_router_decode_q40, zfmt::kQ40)
ZAYA_ROUTER_FMT(zaya_router_decode_iq4xs, zfmt::kIQ4XS)
