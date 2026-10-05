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

// Hyper-connection stream ops (GGML_OP_DSV4_HC_PRE gated, GGML_OP_DSV4_HC_POST without comb), as the
// ggml CPU reference defines them:
//   hc_pre_gated: out[i, t]    = scale * sum_h x[i, h, t] * sigmoid(g[i, h, t])
//   hc_post:      out[i, h, t] = x[i, t] * post[h, t] + residual[i, h, t]
// post_inject variant: post[h, t] = post_mul * sigmoid(post_scale * inject[h, t]) computed in the
// kernel from the raw inject projection (the scale -> sigmoid -> scale chain of the graph).
// Strides are in floats; element 0 of every row is contiguous.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace hyperconn {
constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + __expf(-v)); }
}  // namespace hyperconn

extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
hrx_hc_pre_gated(const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ out,
                 uint32_t n_embd, uint32_t hc, uint32_t x_s1, uint32_t x_s2, uint32_t g_s1, uint32_t g_s2,
                 uint32_t out_s1, uint32_t scale_bits) {
    const uint32_t i = blockIdx.x * hyperconn::kThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= n_embd) {
        return;
    }
    const float * xr = x + (size_t) t * x_s2 + i;
    const float * gr = g + (size_t) t * g_s2 + i;
    float         s  = 0.0f;
    for (uint32_t h = 0; h < hc; ++h) {
        s += xr[(size_t) h * x_s1] * hyperconn::sigmoid(gr[(size_t) h * g_s1]);
    }
    out[(size_t) t * out_s1 + i] = __builtin_bit_cast(float, scale_bits) * s;
}

template <bool kInject>
__device__ __forceinline__ void hc_post(const float * __restrict__ x, const float * __restrict__ residual,
                                        const float * __restrict__ post, float * __restrict__ out, uint32_t n_embd,
                                        uint32_t hc, uint32_t x_s1, uint32_t r_s1, uint32_t r_s2, uint32_t p_s1,
                                        uint32_t out_s1, uint32_t out_s2, float post_scale, float post_mul) {
    const uint32_t i = blockIdx.x * hyperconn::kThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= n_embd) {
        return;
    }
    const float xv = x[(size_t) t * x_s1 + i];
    for (uint32_t h = 0; h < hc; ++h) {
        float p = post[(size_t) t * p_s1 + h];
        if constexpr (kInject) {
            p = post_mul * hyperconn::sigmoid(post_scale * p);
        }
        out[(size_t) t * out_s2 + (size_t) h * out_s1 + i] = xv * p + residual[(size_t) t * r_s2 + (size_t) h * r_s1 + i];
    }
}

extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
hrx_hc_post(const float * x, const float * residual, const float * post, float * out, uint32_t n_embd, uint32_t hc,
            uint32_t x_s1, uint32_t r_s1, uint32_t r_s2, uint32_t p_s1, uint32_t out_s1, uint32_t out_s2) {
    hc_post<false>(x, residual, post, out, n_embd, hc, x_s1, r_s1, r_s2, p_s1, out_s1, out_s2, 1.0f, 1.0f);
}

extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
hrx_hc_post_inject(const float * x, const float * residual, const float * inject, float * out, uint32_t n_embd,
                   uint32_t hc, uint32_t x_s1, uint32_t r_s1, uint32_t r_s2, uint32_t p_s1, uint32_t out_s1,
                   uint32_t out_s2, uint32_t post_scale_bits, uint32_t post_mul_bits) {
    hc_post<true>(x, residual, inject, out, n_embd, hc, x_s1, r_s1, r_s2, p_s1, out_s1, out_s2,
                  __builtin_bit_cast(float, post_scale_bits), __builtin_bit_cast(float, post_mul_bits));
}
