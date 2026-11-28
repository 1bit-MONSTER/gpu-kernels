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

// One-token attention over a short f16 KV cache (HRX backend), one workgroup per query head:
//
//   s[k]   = scale * (q . K[k]) + mask[k]          k < n_keys (the KV view), head dim 128
//   out    = sum_k softmax(s)[k] V[k]
//
// K and V are strided f16 views of the cache (row stride, head stride in elements); the query
// head h reads KV head h / (n_head / n_kv). 256 threads: a thread per key for the scores (in
// LDS, n_keys <= 1024), then 32 waves split the keys for V, each lane 4 of the 128 dims, and the
// 32 partial sums are added in LDS.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace zaya_attn {

constexpr uint32_t kD       = 128;
constexpr uint32_t kThreads = 1024;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kMaxKeys = 1024;

__device__ __forceinline__ float block_max(float v, float * s_red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor(v, o, 32));
    }
    __syncthreads();
    if ((threadIdx.x & 31u) == 0) {
        s_red[threadIdx.x >> 5] = v;
    }
    __syncthreads();
    float m = s_red[0];
#pragma unroll
    for (uint32_t i = 1; i < kWaves; ++i) {
        m = fmaxf(m, s_red[i]);
    }
    return m;
}

__device__ __forceinline__ float block_sum(float v, float * s_red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, 32);
    }
    __syncthreads();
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

}  // namespace zaya_attn

// Bindings: q (f32 [n_head][128]), K, V (f16 views), mask (f16 [n_keys]), out (f32 [n_head][128]).
// Parameters: n_keys (<= 1024), n_head, n_kv, k_row, k_head, v_row, v_head (element strides),
// scale (f32 bits). Grid n_head workgroups of 1024 threads.
extern "C" __global__ void __launch_bounds__(1024)
HRX_SYM(zaya_attn_decode_f16)(const float * __restrict__ q, const _Float16 * __restrict__ k, const _Float16 * __restrict__ v,
                     const _Float16 * __restrict__ mask, float * __restrict__ out, uint32_t n_keys, uint32_t n_head,
                     uint32_t n_kv, uint32_t k_row, uint32_t k_head, uint32_t v_row, uint32_t v_head,
                     uint32_t scale_bits) {
    using namespace zaya_attn;
    __shared__ float4 s_q[kD / 4];
    __shared__ float  s_s[kMaxKeys];
    __shared__ float  s_red[kWaves];
    __shared__ float4 s_part[kWaves][kD / 4];

    const uint32_t h    = blockIdx.x;
    const uint32_t kvh  = h / (n_head / n_kv);
    const uint32_t t    = threadIdx.x;
    const uint32_t lane = t & 31u;
    const uint32_t wave = t >> 5;
    const float    scale = __builtin_bit_cast(float, scale_bits);
    if (t < kD / 4) {
        const float4 x = ((const float4 *) (q + (size_t) h * kD))[t];
        s_q[t]         = make_float4(x.x * scale, x.y * scale, x.z * scale, x.w * scale);
    }
    __syncthreads();
    // scores: a thread per key
    float m_local = -INFINITY;
    for (uint32_t key = t; key < n_keys; key += kThreads) {
        const uint4 * kr = (const uint4 *) (k + (size_t) key * k_row + (size_t) kvh * k_head);
        float         acc = 0.0f;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint4    w   = kr[i];
            const uint32_t ws[4] = { w.x, w.y, w.z, w.w };
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float4 qq = s_q[2 * i + j / 2];
                const float  a  = (float) __builtin_bit_cast(_Float16, (uint16_t) (ws[j] & 0xFFFFu));
                const float  b  = (float) __builtin_bit_cast(_Float16, (uint16_t) (ws[j] >> 16));
                acc += (j & 1) ? a * qq.z + b * qq.w : a * qq.x + b * qq.y;
            }
        }
        const float s = acc + (float) mask[key];
        s_s[key]      = s;
        m_local       = fmaxf(m_local, s);
    }
    const float m = block_max(m_local, s_red);
    float       l_local = 0.0f;
    for (uint32_t key = t; key < n_keys; key += kThreads) {
        const float p = m == -INFINITY ? 0.0f : __expf(s_s[key] - m);
        s_s[key]      = p;
        l_local += p;
    }
    const float l = block_sum(l_local, s_red);  // its barriers also publish s_s
    // V: wave w takes keys w, w + 8, ...; lane takes dims 4 lane .. 4 lane + 3
    float4 acc = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    constexpr uint32_t kUnroll = 8;  // V rows in flight per wave
    for (uint32_t key0 = wave; key0 < n_keys; key0 += kWaves * kUnroll) {
        uint2 w[kUnroll];
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
            const uint32_t key = key0 + u * kWaves;
            w[u] = key < n_keys ? ((const uint2 *) (v + (size_t) key * v_row + (size_t) kvh * v_head))[lane]
                                : make_uint2(0u, 0u);
        }
#pragma unroll
        for (uint32_t u = 0; u < kUnroll; ++u) {
            const uint32_t key = key0 + u * kWaves;
            const float    p   = key < n_keys ? s_s[key] : 0.0f;
            acc.x += p * (float) __builtin_bit_cast(_Float16, (uint16_t) (w[u].x & 0xFFFFu));
            acc.y += p * (float) __builtin_bit_cast(_Float16, (uint16_t) (w[u].x >> 16));
            acc.z += p * (float) __builtin_bit_cast(_Float16, (uint16_t) (w[u].y & 0xFFFFu));
            acc.w += p * (float) __builtin_bit_cast(_Float16, (uint16_t) (w[u].y >> 16));
        }
    }
    s_part[wave][lane] = acc;
    __syncthreads();
    if (t < kD / 4) {
        float4 r = s_part[0][t];
#pragma unroll
        for (uint32_t i = 1; i < kWaves; ++i) {
            const float4 p = s_part[i][t];
            r.x += p.x;
            r.y += p.y;
            r.z += p.z;
            r.w += p.w;
        }
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
        ((float4 *) (out + (size_t) h * kD))[t] = make_float4(r.x * inv, r.y * inv, r.z * inv, r.w * inv);
    }
}
