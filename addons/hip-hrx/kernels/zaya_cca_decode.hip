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

// ZAYA1 CCA for one token of one sequence after the Q/K/V projections, in one dispatch (HRX).
// Clean-room from the CCA math (Zyphra cca.py / modeling_zaya.py, Apache-2.0) as llama.cpp's
// src/models/zaya.cpp builds it. Channels c = [q heads | k heads], 128 per head; one workgroup
// per head (the grouped conv's groups are the heads):
//
//   d0[c]  = s0[c] w0[c] + s1[c] w1[c] + b[c],  d1[c] = s1[c] w0[c] + x[c] w1[c] + b[c]   depthwise
//   new state of c = (s1[c], x[c])                                     x = the Q or K projection
//   y[o]   = sum_ic W[ic, o, 0] d0[128 g + ic] + W[ic, o, 1] d1[128 g + ic] + gb[o]   grouped (F16 W)
//   q head h:  y + (Qraw[h] + Kraw[h / gqa]) / 2 -> rms_norm -> rope -> q_out
//   k head j:  y + (mean_{h in group j} Qraw[h] + Kraw[j]) / 2 -> rms_norm -> * k_scale[j] -> rope
//              -> f16 K cache row
//
// RoPE: NEOX or NORMAL on the first n_dims of each head, frequency_i = freq_scale * theta_scale^i
// (as a running product, like ggml's table), angle = pos * frequency_i, times mscale.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace zaya_cca {

constexpr uint32_t kHead    = 128;
constexpr uint32_t kThreads = 512;  // 4 threads per output channel
constexpr uint32_t kWaves   = kThreads / 32;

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

__device__ __forceinline__ float h2f(uint32_t w, int hi) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (hi ? (w >> 16) : (w & 0xFFFFu)));
}

}  // namespace zaya_cca

// Bindings: qraw [nq], kraw [nk], state [2 C] (s0 s1 per channel), dw [2 C], dw_bias [C],
// W (F16 [128][C][2]), grp_bias [C], k_scale [n_kv], pos (i32 [1]), k_idx (i64 [1]),
// new_state [2 C], q_out [nq], k_cache (F16 rows of k_row elements).
// Parameters: n_head, n_kv, n_dims, mode (0 normal, 2 neox), k_row, theta_scale, freq_scale,
// mscale, eps (f32 bits). Grid n_head + n_kv workgroups of 512 threads.
extern "C" __global__ void __launch_bounds__(512)
HRX_SYM(zaya_cca_decode_f32)(const float * __restrict__ qraw, const float * __restrict__ kraw, const float * __restrict__ state,
                    const float * __restrict__ dw, const float * __restrict__ dw_bias, const uint32_t * __restrict__ wgrp,
                    const float * __restrict__ grp_bias, const float * __restrict__ k_scale, const int32_t * __restrict__ pos,
                    const int64_t * __restrict__ k_idx, float * __restrict__ new_state, float * __restrict__ q_out,
                    _Float16 * __restrict__ k_cache, uint32_t n_head, uint32_t n_kv, uint32_t n_dims, uint32_t mode,
                    uint32_t k_row, uint32_t theta_scale_bits, uint32_t freq_scale_bits, uint32_t mscale_bits,
                    uint32_t eps_bits) {
    using namespace zaya_cca;
    __shared__ float s_d0[kHead];
    __shared__ float s_d1[kHead];
    __shared__ float s_y[kHead];
    __shared__ float s_red[kWaves];

    const uint32_t g      = blockIdx.x;  // head: q heads first, then k heads
    const uint32_t t      = threadIdx.x;
    const uint32_t nq     = n_head * kHead;
    const uint32_t C      = (n_head + n_kv) * kHead;
    const bool     is_k   = g >= n_head;
    const uint32_t o      = t >> 2;      // output channel within the head
    const uint32_t part   = t & 3u;      // 32 input channels each
    const uint32_t oc     = g * kHead + o;

    // grouped-conv weights of (oc, ic in [32 part, 32 part + 32)) for both taps, in flight first:
    // W[ic, oc, tap] at ((tap * C + oc) * 128 + ic) halves
    uint4 w0[4], w1[4];
    {
        const uint4 * p0 = (const uint4 *) (wgrp + ((size_t) oc * kHead + 32u * part) / 2u);
        const uint4 * p1 = (const uint4 *) (wgrp + ((size_t) (C + oc) * kHead + 32u * part) / 2u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            w0[i] = p0[i];
            w1[i] = p1[i];
        }
    }
    // everything the epilogue needs, read early: bias, the Q/K mean term, k_scale, the position
    float mix = 0.0f, gb = 0.0f, ks = 1.0f;
    const float position = (float) pos[0];
    if (part == 0) {
        const uint32_t gqa = n_head / n_kv;
        gb = grp_bias[oc];
        if (!is_k) {
            mix = 0.5f * (qraw[g * kHead + o] + kraw[(g / gqa) * kHead + o]);
        } else {
            const uint32_t j = g - n_head;
            float          m = 0.0f;
            for (uint32_t h = 0; h < gqa; ++h) {
                m += qraw[(j * gqa + h) * kHead + o];
            }
            mix = 0.5f * (m / (float) gqa + kraw[j * kHead + o]);
            ks  = k_scale[j];
        }
    }
    // depthwise conv of the head's 128 channels; the new conv state
    if (t < kHead) {
        const uint32_t c  = g * kHead + t;
        const float    x  = c < nq ? qraw[c] : kraw[c - nq];
        const float    s0 = state[2u * c], s1 = state[2u * c + 1u];
        const float    a0 = dw[2u * c], a1 = dw[2u * c + 1u];
        const float    b  = dw_bias[c];
        s_d0[t]           = s0 * a0 + s1 * a1 + b;
        s_d1[t]           = s1 * a0 + x * a1 + b;
        new_state[2u * c]      = s1;
        new_state[2u * c + 1u] = x;
    }
    __syncthreads();
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t a[4] = { w0[i].x, w0[i].y, w0[i].z, w0[i].w };
        const uint32_t b[4] = { w1[i].x, w1[i].y, w1[i].z, w1[i].w };
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint32_t ic = 32u * part + 8u * i + 2u * k;
            acc += h2f(a[k], 0) * s_d0[ic] + h2f(a[k], 1) * s_d0[ic + 1u];
            acc += h2f(b[k], 0) * s_d1[ic] + h2f(b[k], 1) * s_d1[ic + 1u];
        }
    }
    acc += __shfl_xor(acc, 1, 32);
    acc += __shfl_xor(acc, 2, 32);

    // + bias + the Q/K mean, then the head's RMS norm
    const float v = part == 0 ? acc + gb + mix : 0.0f;
    const float ss    = block_sum(part == 0 ? v * v : 0.0f, s_red);
    const float scale = rsqrtf(ss / (float) kHead + __builtin_bit_cast(float, eps_bits));
    if (part == 0) {
        s_y[o] = is_k ? v * scale * ks : v * scale;
    }
    __syncthreads();
    // RoPE on the first n_dims, one thread per output channel
    if (t < kHead) {
        float          y    = s_y[t];
        const uint32_t half = n_dims / 2u;
        if (t < n_dims) {
            uint32_t i, partner;
            bool     first;
            if (mode == 2u) {  // NEOX: pairs (i, i + n_dims / 2)
                first   = t < half;
                i       = first ? t : t - half;
                partner = first ? t + half : t - half;
            } else {           // NORMAL: pairs (2 i, 2 i + 1)
                first   = (t & 1u) == 0;
                i       = t >> 1;
                partner = t ^ 1u;
            }
            const float theta_scale = __builtin_bit_cast(float, theta_scale_bits);
            float       theta       = 1.0f;
            for (uint32_t k = 0; k < i; ++k) {
                theta *= theta_scale;
            }
            const float freq   = __builtin_bit_cast(float, freq_scale_bits) * theta;
            const float angle  = position * freq;
            const float mscale = __builtin_bit_cast(float, mscale_bits);
            const float cs = cosf(angle) * mscale, sn = sinf(angle) * mscale;
            const float p  = s_y[partner];
            y = first ? y * cs - p * sn : p * sn + y * cs;
        }
        if (!is_k) {
            q_out[g * kHead + t] = y;
        } else {
            const uint32_t j = g - n_head;
            k_cache[(size_t) k_idx[0] * k_row + j * kHead + t] = (_Float16) y;
        }
    }
}
