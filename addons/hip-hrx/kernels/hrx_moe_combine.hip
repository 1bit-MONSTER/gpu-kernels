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

// MoE output combine, replacing llama.cpp's elementwise tail of build_moe_ffn and of a gated
// shared expert:
//   hrx_moe_weighted_sum: out[i, t] = sum_r y[i, r, t] * w[r, t]   (r in order, products rounded
//                         before each add, as the MUL + ADD chain computes it)
//   hrx_shexp_gate_add:   out[i, t] = moe[i, t] + shexp[i, t] * sigmoid(g[t])
// Strides are in floats; element 0 of every row is contiguous.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace moe_combine {
constexpr uint32_t kThreads = 256;
}

extern "C" __global__ void __launch_bounds__(moe_combine::kThreads)
HRX_SYM(hrx_moe_weighted_sum)(const float * __restrict__ y, const float * __restrict__ w, float * __restrict__ out,
                     uint32_t n, uint32_t routes, uint32_t y_s1, uint32_t y_s2, uint32_t w_s1, uint32_t w_s2,
                     uint32_t out_s1) {
    const uint32_t i = blockIdx.x * moe_combine::kThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= n) {
        return;
    }
    const float * yr = y + (size_t) t * y_s2 + i;
    const float * wr = w + (size_t) t * w_s2;
    float         s  = __fmul_rn(yr[0], wr[0]);
    for (uint32_t r = 1; r < routes; ++r) {
        s = __fadd_rn(s, __fmul_rn(yr[(size_t) r * y_s1], wr[(size_t) r * w_s1]));
    }
    out[(size_t) t * out_s1 + i] = s;
}

extern "C" __global__ void __launch_bounds__(moe_combine::kThreads)
HRX_SYM(hrx_shexp_gate_add)(const float * __restrict__ moe, const float * __restrict__ shexp, const float * __restrict__ g,
                   float * __restrict__ out, uint32_t n, uint32_t moe_s1, uint32_t shexp_s1, uint32_t g_s1,
                   uint32_t out_s1) {
    const uint32_t i = blockIdx.x * moe_combine::kThreads + threadIdx.x;
    const uint32_t t = blockIdx.y;
    if (i >= n) {
        return;
    }
    const float gate = 1.0f / (1.0f + __expf(-g[(size_t) t * g_s1]));
    out[(size_t) t * out_s1 + i] =
        __fadd_rn(moe[(size_t) t * moe_s1 + i], __fmul_rn(shexp[(size_t) t * shexp_s1 + i], gate));
}
