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

// ZAYA1 CCA, prompt shapes (T tokens per sequence, S sequences): the q/k convolutions, the
// q/k means, the per-head RMS norm and the k scale as one dispatch. It replaces the graph from
// QKraw to Qcur_pre_rope / Kcur_pre_rope in src/models/zaya.cpp (SSM_CONV, the two grouped-conv
// MUL_MATs, their permutes/copies, the bias adds, the q/k mean chain and both RMS norms) and also
// writes the new conv state (the last two raw q|k columns), so the conv_input concat/transpose is
// not needed for the state either.
//
// Math per sequence, channel c of n_qk = (n_head + n_head_kv) * 128, token t:
//   xp(i)      = i < 2 ? state[c][i] : raw[c][t = i - 2]            (raw = Qraw | Kraw)
//   dw(j)      = w_dw[c][0] * xp(j) + w_dw[c][1] * xp(j + 1) + b_dw[c]       j = 0..T
//   grp[o][t]  = sum_{tap, i} W[tap][g*128 + o][i] * f16(dw[g*128 + i](t + tap)) + b_grp[g*128 + o]
//   q head h   : grp + 0.5 * (Qraw[h] + Kraw[h / gqa])
//   k head kv  : grp + 0.5 * (mean_j Qraw[kv*gqa + j] + Kraw[kv])
//   rms norm over the 128 channels of the head (eps), k heads times k_scale[kv].
// Group g of the grouped conv is head g (q heads, then k heads); 128 channels per group.
//
// Launch: grid (n_head + n_head_kv, ceil(T / kTile), S), kTile = 16 (fastest of 16/32/48/64 measured), 256 threads = 8 wave32 waves. The workgroup
// builds the depthwise output for its kTile + 1 time steps in LDS as f16; wave w owns output channels
// [16w, 16w + 16) of the group and runs kTile / 16 WMMA tiles (16 channels x 16 tokens) over K = 2 x 128.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr int kHead    = 128;            // channels per group (= head dim)
#ifndef ZAYA_CCA_PREFILL_TILE
#define ZAYA_CCA_PREFILL_TILE 16
#endif
constexpr int kTile    = ZAYA_CCA_PREFILL_TILE;  // tokens per workgroup (multiple of 16)
constexpr int kDwRows  = kTile + 1;      // depthwise time steps a tile reads
constexpr int kDwPitch = kHead + 16;     // f16 per LDS row (padding against bank conflicts)
constexpr int kOutPitch = kHead + 4;     // f32 per LDS row of the epilogue

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float    float8 __attribute__((ext_vector_type(8)));

}  // namespace

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(zaya_cca_prefill_qk_f32)(const float * __restrict__ qraw,       // [T*S rows] x q_stride, 128*n_head used
                        const float * __restrict__ kraw,       // [T*S rows] x k_stride, 128*n_head_kv used
                        const float * __restrict__ state,      // [S][n_qk][2]
                        const float * __restrict__ w_dw,       // [n_qk][2]
                        const float * __restrict__ b_dw,       // [n_qk]
                        const _Float16 * __restrict__ w_grp,   // [2][n_qk][128]
                        const float * __restrict__ b_grp,      // [n_qk]
                        const float * __restrict__ k_scale,    // [n_head_kv]
                        float * __restrict__ q_out,            // [T*S][n_head][128]
                        float * __restrict__ k_out,            // [T*S][n_head_kv][128]
                        float * __restrict__ state_out,        // [S][n_qk][2]
                        uint32_t T, uint32_t n_head, uint32_t n_head_kv, uint32_t q_stride,
                        uint32_t k_stride, uint32_t eps_bits) {
    __shared__ _Float16 dws[kDwRows * kDwPitch];
    __shared__ float    outs[kTile * kOutPitch];

    const uint32_t g    = blockIdx.x;
    const uint32_t t0   = blockIdx.y * kTile;
    const uint32_t s    = blockIdx.z;
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31;
    const uint32_t wave = tid >> 5;
    const uint32_t n_qk = (n_head + n_head_kv) * kHead;
    const bool     is_q = g < n_head;
    const uint32_t row0 = s * T;  // first token row of this sequence

    // ---- depthwise conv into LDS: thread = channel c, half of the time steps ----
    {
        const uint32_t c   = tid & (kHead - 1);
        const uint32_t ch  = g * kHead + c;
        const float *  src = is_q ? qraw + g * kHead + c : kraw + (g - n_head) * kHead + c;
        const uint32_t stride = is_q ? q_stride : k_stride;
        const float    w0  = w_dw[2 * ch + 0];
        const float    w1  = w_dw[2 * ch + 1];
        const float    bb  = b_dw[ch];
        const float *  st  = state + (size_t) s * n_qk * 2 + 2 * ch;
        auto xp = [&](uint32_t i) -> float {  // i = global padded time index, 0 .. T + 1
            return i < 2 ? st[i] : src[(size_t) (row0 + i - 2) * stride];
        };
        constexpr uint32_t kHalf = (kDwRows + 1) / 2;
        const uint32_t j_begin = (tid >> 7) ? kHalf : 0u;
        const uint32_t j_end   = (tid >> 7) ? (uint32_t) kDwRows : kHalf;
        float prev = 0.0f;
        bool  have = false;
        for (uint32_t j = j_begin; j < j_end; ++j) {
            const uint32_t jg = t0 + j;
            float v = 0.0f;
            if (jg <= T) {
                const float a = have ? prev : xp(jg);
                const float b = xp(jg + 1);
                v    = w0 * a + w1 * b + bb;
                prev = b;
                have = true;
            }
            dws[j * kDwPitch + c] = (_Float16) v;
        }
        // new conv state: the last two padded columns, xp(T) and xp(T + 1)
        if (state_out != nullptr && (tid >> 7) == 0 && t0 + kTile >= T) {
            float * so = state_out + (size_t) s * n_qk * 2 + 2 * ch;
            const float a = xp(T);
            const float b = xp(T + 1);
            so[0] = a;
            so[1] = b;
        }
    }
    __syncthreads();

    // ---- grouped conv: wave owns channels [16*wave, 16*wave + 16), 4 token tiles ----
    float8 acc[kTile / 16];
#pragma unroll
    for (int n = 0; n < kTile / 16; ++n) {
        acc[n] = (float8) 0.0f;
    }
    const uint32_t m  = lane & 15;
    const uint32_t hi = lane >> 4;
#pragma unroll
    for (int tap = 0; tap < 2; ++tap) {
        const _Float16 * wrow = w_grp + ((size_t) tap * n_qk + g * kHead + wave * 16 + m) * kHead;
#pragma unroll 2
        for (int kc = 0; kc < kHead / 16; ++kc) {
            const half16 a = *(const half16 *) (wrow + kc * 16);
#pragma unroll
            for (int n = 0; n < kTile / 16; ++n) {
                const _Float16 * brow = dws + (n * 16 + m + tap) * kDwPitch + kc * 16;
                const half16     b    = *(const half16 *) brow;
                acc[n] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[n]);
            }
        }
    }
    // D layout (wave32): element i of lane -> row 2*i + hi, column lane & 15
#pragma unroll
    for (int n = 0; n < kTile / 16; ++n) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            outs[(n * 16 + m) * kOutPitch + wave * 16 + 2 * i + hi] = acc[n][i];
        }
    }
    __syncthreads();

    // ---- epilogue: wave per token, lane per 4 channels: bias, q/k mean, rms norm, k scale ----
    const float    eps = __builtin_bit_cast(float, eps_bits);
    const uint32_t gqa = n_head / n_head_kv;
    const uint32_t c4  = lane * 4;
    const float4   bg  = *(const float4 *) (b_grp + g * kHead + c4);
    for (uint32_t tt = wave; tt < (uint32_t) kTile; tt += 8) {
        const uint32_t t = t0 + tt;
        if (t >= T) {
            break;
        }
        const size_t r  = row0 + t;
        const float * qr = qraw + r * q_stride;
        const float * kr = kraw + r * k_stride;
        float4 mean;
        if (is_q) {
            const float4 qv = *(const float4 *) (qr + g * kHead + c4);
            const float4 kv = *(const float4 *) (kr + (g / gqa) * kHead + c4);
            mean = 0.5f * (qv + kv);
        } else {
            const uint32_t kvh = g - n_head;
            float4 qs = *(const float4 *) (qr + (kvh * gqa) * kHead + c4);
            for (uint32_t j = 1; j < gqa; ++j) {
                qs += *(const float4 *) (qr + (kvh * gqa + j) * kHead + c4);
            }
            const float4 kv = *(const float4 *) (kr + kvh * kHead + c4);
            mean = 0.5f * (qs * (1.0f / (float) gqa) + kv);
        }
        const float * o = outs + tt * kOutPitch + c4;
        float4 v = make_float4(o[0], o[1], o[2], o[3]) + bg + mean;
        float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            ss += __shfl_xor(ss, off, 32);
        }
        float scale = 1.0f / sqrtf(ss * (1.0f / kHead) + eps);
        if (is_q) {
            *(float4 *) (q_out + r * (size_t) (n_head * kHead) + g * kHead + c4) = v * scale;
        } else {
            const uint32_t kvh = g - n_head;
            scale *= k_scale[kvh];
            *(float4 *) (k_out + r * (size_t) (n_head_kv * kHead) + kvh * kHead + c4) = v * scale;
        }
    }
}
