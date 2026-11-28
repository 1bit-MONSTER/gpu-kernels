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

// Attention-sink correction after FlashAttention (gpt-oss), on gfx11 wave32 WMMA:
//
//   M, S = max and sum of exp(scale * q.k + mask - M) over the unmasked keys of (token, head)
//   out[token][head][:] *= S / (S + exp(sink[head] - M))      (0 when no key is unmasked)
//
// Same contract as the Loom ggml_attention_sink_f32 (dispatch-attention-sink.cpp): query
// [tokens][heads][D] f32, key [capacity][kv_heads][D] f16, mask [tokens][key_count] f16, sinks
// [heads] f32, output [tokens][heads][DV] f32 rewritten in place. Keys whose mask is <= -1e30 are
// skipped.
//
// q.k uses two f16 WMMAs, q = hi + lo with hi = f16(q), lo = f16(q - hi), so the scores keep about
// 22 bits of q. Workgroup = 4 waves, 64 tokens of one head; each wave owns 16 tokens and walks the
// keys 16 at a time, skipping 16x16 tiles that the mask removes entirely (sliding-window layers).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float    float8 __attribute__((ext_vector_type(8)));

namespace {

constexpr float kMaskedBelow = -1e30f;

template <int D>
__device__ __forceinline__ void attention_sink(const float * __restrict__ query, const _Float16 * __restrict__ key,
                                               const _Float16 * __restrict__ mask, const float * __restrict__ sinks,
                                               float * __restrict__ output, uint32_t tokens, uint32_t key_count,
                                               uint32_t heads, uint32_t kv_heads, uint32_t dv, float scale) {
    constexpr int STEPS = D / 16;
    __shared__ float factor_lds[64];

    const uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t head = blockIdx.x;
    const uint32_t kvh  = head / (heads / kv_heads);
    const uint32_t t0   = blockIdx.y * 64 + wave * 16;  // first token of this wave

    // A operand: row (lane & 15) = token t0 + (lane & 15); 16 channels per step
    half16         qh[STEPS], ql[STEPS];
    const uint32_t qt = t0 + (lane & 15);
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        if (qt < tokens) {
            const float4 * q = (const float4 *) (query + ((size_t) qt * heads + head) * D + 16 * s);
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                const float4 f = q[v];
                const float  x[4] = { f.x, f.y, f.z, f.w };
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const _Float16 h = (_Float16) x[c];
                    qh[s][4 * v + c] = h;
                    ql[s][4 * v + c] = (_Float16) (x[c] - (float) h);
                }
            }
        } else {
            qh[s] = (half16) (_Float16) 0.0f;
            ql[s] = (half16) (_Float16) 0.0f;
        }
    }

    // result layout: lane holds key column (lane & 15), token rows 2e + (lane >> 4)
    float run_max[8], run_sum[8];
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        run_max[e] = kMaskedBelow;
        run_sum[e] = 0.0f;
    }

    for (uint32_t k0 = 0; k0 < key_count; k0 += 16) {
        const uint32_t kk = k0 + (lane & 15);
        float          mval[8];
        bool           any = false;
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t t = t0 + 2 * e + (lane >> 4);
            mval[e]          = (t < tokens && kk < key_count) ? (float) mask[(size_t) t * key_count + kk] : -INFINITY;
            any |= mval[e] > kMaskedBelow;
        }
        if (__builtin_amdgcn_ballot_w32(any) == 0) {
            continue;  // the whole 16x16 tile is masked
        }
        float8 acc = (float8) 0.0f;
        const _Float16 * krow = key + ((size_t) (kk < key_count ? kk : 0) * kv_heads + kvh) * D;
        #pragma unroll
        for (int s = 0; s < STEPS; ++s) {
            const half16 b = *(const half16 *) (krow + 16 * s);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh[s], b, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ql[s], b, acc);
        }
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            if (mval[e] > kMaskedBelow) {
                const float score = acc[e] * scale + mval[e];
                const float m     = fmaxf(run_max[e], score);
                run_sum[e]        = run_sum[e] * __expf(run_max[e] - m) + __expf(score - m);
                run_max[e]        = m;
            }
        }
    }

    // combine the 16 key lanes of each token row
    #pragma unroll
    for (int e = 0; e < 8; ++e) {
        float m = run_max[e];
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            m = fmaxf(m, __shfl_xor(m, o, 32));
        }
        float s = run_sum[e] * __expf(run_max[e] - m);
        #pragma unroll
        for (int o = 1; o < 16; o <<= 1) {
            s += __shfl_xor(s, o, 32);
        }
        if ((lane & 15) == 0) {
            const float sink = sinks[head];
            const float den  = s + __expf(sink - m);
            factor_lds[wave * 16 + 2 * e + (lane >> 4)] = s > 0.0f ? s / den : 0.0f;
        }
    }
    __syncthreads();

    // scale this workgroup's 64 output rows
    const uint32_t tb = blockIdx.y * 64;
    for (uint32_t i = threadIdx.x; i < 64 * dv; i += blockDim.x) {
        const uint32_t r = i / dv, c = i - r * dv, t = tb + r;
        if (t < tokens) {
            float * o = output + ((size_t) t * heads + head) * dv + c;
            *o        = *o * factor_lds[r];
        }
    }
}

}  // namespace

// Arguments: query, key, mask, sinks, output; then tokens, key_count, heads, kv_heads, dv, scale (f32 bits).
#define HRX_ATTENTION_SINK(NAME, D)                                                                             \
    extern "C" __global__ void __launch_bounds__(128)                                                          \
    HRX_SYM(NAME)(const float * __restrict__ query, const _Float16 * __restrict__ key, const _Float16 * __restrict__ mask, \
         const float * __restrict__ sinks, float * __restrict__ output, uint32_t tokens, uint32_t key_count,     \
         uint32_t heads, uint32_t kv_heads, uint32_t dv, uint32_t scale_bits) {                                 \
        attention_sink<D>(query, key, mask, sinks, output, tokens, key_count, heads, kv_heads, dv,               \
                          __builtin_bit_cast(float, scale_bits));                                              \
    }

HRX_ATTENTION_SINK(hrx_attention_sink_d64, 64)
HRX_ATTENTION_SINK(hrx_attention_sink_d128, 128)
