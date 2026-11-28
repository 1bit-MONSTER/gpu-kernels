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
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace hyperconn {
constexpr uint32_t kThreads = 256;

__device__ __forceinline__ float sigmoid(float v) { return 1.0f / (1.0f + __expf(-v)); }
}  // namespace hyperconn

extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
HRX_SYM(hrx_hc_pre_gated)(const float * __restrict__ x, const float * __restrict__ g, float * __restrict__ out,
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
HRX_SYM(hrx_hc_post)(const float * x, const float * residual, const float * post, float * out, uint32_t n_embd, uint32_t hc,
            uint32_t x_s1, uint32_t r_s1, uint32_t r_s2, uint32_t p_s1, uint32_t out_s1, uint32_t out_s2) {
    hc_post<false>(x, residual, post, out, n_embd, hc, x_s1, r_s1, r_s2, p_s1, out_s1, out_s2, 1.0f, 1.0f);
}

// DeepSeek V4.1 non-gated hyper-connection pre-mix (ggml_compute_forward_dsv4_hc_pre_f32, gated = false):
//   out[i, t] = scale * sum_h x[i, h, t] * w[h, t]
// w is [hc, n_tokens] (the gated form, already served by hrx_hc_pre_gated, indexes w by (i, h, t)).
extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
HRX_SYM(hrx_hc_pre_w)(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
             uint32_t n_embd, uint32_t hc, uint32_t x_s1, uint32_t x_s2, uint32_t w_s1, uint32_t out_s1,
             uint32_t scale_bits) {
    const uint32_t i = blockIdx.x * hyperconn::kThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= n_embd) {
        return;
    }
    const float * xr = x + (size_t) t * x_s2 + i;
    const float * wr = w + (size_t) t * w_s1;
    float s = 0.0f;
    for (uint32_t h = 0; h < hc; ++h) {
        s += xr[(size_t) h * x_s1] * wr[h];
    }
    out[(size_t) t * out_s1 + i] = __builtin_bit_cast(float, scale_bits) * s;
}

// DeepSeek V4.1 hyper-connection post-mix WITH comb (ggml_compute_forward_dsv4_hc_post_f32, comb != NULL):
//   out[i, h, t] = x[i, t] * post[h, t] + sum_h' residual[i, h', t] * comb[h, h', t]
// comb is [hc, hc, n_tokens]. hc is 4 by construction of the op (GGML_ASSERT in the CPU path).
extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
HRX_SYM(hrx_hc_post_comb)(const float * __restrict__ x, const float * __restrict__ residual, const float * __restrict__ post,
                 const float * __restrict__ comb, float * __restrict__ out,
                 uint32_t n_embd, uint32_t hc, uint32_t x_s1, uint32_t r_s1, uint32_t r_s2, uint32_t p_s1,
                 uint32_t c_s1, uint32_t c_s2, uint32_t out_s1, uint32_t out_s2) {
    const uint32_t i = blockIdx.x * hyperconn::kThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= n_embd) {
        return;
    }
    const float xv = x[(size_t) t * x_s1 + i];
    const float * rr = residual + (size_t) t * r_s2 + i;
    for (uint32_t dst = 0; dst < hc; ++dst) {
        // ggml/CPU layout of comb [hc, hc, n_tokens] is dst + hc*src (+ t*hc*hc), not dst*hc + src
        const float * cr = comb + (size_t) t * c_s2 + dst;
        float sum = xv * post[(size_t) t * p_s1 + dst];
        for (uint32_t src = 0; src < hc; ++src) {
            sum += rr[(size_t) src * r_s1] * cr[(size_t) src * c_s1];
        }
        out[(size_t) t * out_s2 + (size_t) dst * out_s1 + i] = sum;
    }
}

// DeepSeek V4.1 hyper-connection COMB (ggml CPU reference: ggml_compute_forward_dsv4_hc_comb_f32).
// One thread per token: 4x4 mixes -> row softmax(+eps) -> sinkhorn (n_iter x {col, row} normalisation).
// mixes is [hc_mix_dim=(2+hc)*hc, n_tokens] f32, the comb block starts at 2*hc; scale[2] scales it, base holds the bias.
// out is [hc, hc, n_tokens] f32, element (idst, isrc, t) = comb[idst + hc*isrc] as the CPU op writes it.
extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
HRX_SYM(hrx_hc_comb)(const float * __restrict__ mixes, const float * __restrict__ scale, const float * __restrict__ base,
            float * __restrict__ out, uint32_t n_tokens, uint32_t mix_s1, uint32_t n_iter, uint32_t eps_bits) {
    constexpr int hc         = 4;
    constexpr int comb_off   = 2*hc;
    constexpr int mix_dim    = (2 + hc)*hc;

    const uint32_t t = blockIdx.x * hyperconn::kThreads + threadIdx.x;
    if (t >= n_tokens) {
        return;
    }
    const float eps        = __builtin_bit_cast(float, eps_bits);
    const float scale_comb = scale[2];

    float comb[hc*hc];

    for (int isrc = 0; isrc < hc; ++isrc) {
        float max = -INFINITY;
        for (int idst = 0; idst < hc; ++idst) {
            const int   idx = idst + hc*isrc;
            const float v   = mixes[(size_t) t*mix_s1 + comb_off + idx]*scale_comb + base[comb_off + idx];
            comb[idx] = v;
            max = fmaxf(max, v);
        }
        float sum = 0.0f;
        for (int idst = 0; idst < hc; ++idst) {
            const int   idx = idst + hc*isrc;
            const float v   = expf(comb[idx] - max);   // expf, not __expf: the reference is libm expf
            comb[idx] = v;
            sum += v;
        }
        const float inv_sum = 1.0f/sum;
        for (int idst = 0; idst < hc; ++idst) {
            const int idx = idst + hc*isrc;
            comb[idx] = comb[idx]*inv_sum + eps;
        }
    }

    const auto norm_cols = [&]() {
        for (int idst = 0; idst < hc; ++idst) {
            float sum = eps;
            for (int isrc = 0; isrc < hc; ++isrc) sum += comb[idst + hc*isrc];
            const float inv_sum = 1.0f/sum;
            for (int isrc = 0; isrc < hc; ++isrc) comb[idst + hc*isrc] *= inv_sum;
        }
    };
    const auto norm_rows = [&]() {
        for (int isrc = 0; isrc < hc; ++isrc) {
            float sum = eps;
            for (int idst = 0; idst < hc; ++idst) sum += comb[idst + hc*isrc];
            const float inv_sum = 1.0f/sum;
            for (int idst = 0; idst < hc; ++idst) comb[idst + hc*isrc] *= inv_sum;
        }
    };

    norm_cols();
    for (uint32_t i = 1; i < n_iter; ++i) {
        norm_rows();
        norm_cols();
    }

    for (int isrc = 0; isrc < hc; ++isrc) {
        for (int idst = 0; idst < hc; ++idst) {
            out[(size_t) t*hc*hc + isrc*hc + idst] = comb[idst + hc*isrc];
        }
    }
}

extern "C" __global__ void __launch_bounds__(hyperconn::kThreads)
HRX_SYM(hrx_hc_post_inject)(const float * x, const float * residual, const float * inject, float * out, uint32_t n_embd,
                   uint32_t hc, uint32_t x_s1, uint32_t r_s1, uint32_t r_s2, uint32_t p_s1, uint32_t out_s1,
                   uint32_t out_s2, uint32_t post_scale_bits, uint32_t post_mul_bits) {
    hc_post<true>(x, residual, inject, out, n_embd, hc, x_s1, r_s1, r_s2, p_s1, out_s1, out_s2,
                  __builtin_bit_cast(float, post_scale_bits), __builtin_bit_cast(float, post_mul_bits));
}
