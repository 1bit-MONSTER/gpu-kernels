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

// softmax over f32 rows with an f32 mask and a scale: ggml_soft_max_ext, the op a non-flash attention uses.
//
//   y[r][c] = exp(v - max_c v) / sum_c exp(v - max_c v),   v = x[r][c]*scale + mask[r][c]
//
// ggml-hrx's only softmax matcher (`common.softmax_rows_f32`) takes a single input - no mask - and requires
// scale == 1, so jina-bert-reranker's attention, which is not flash attention and passes both, ran four
// SOFT_MAX nodes per graph on the CPU (placement census 2026-10-20, gap 10).
//
// One wave32 per row, three passes over the row (max, exp sum, normalized store). The row is short in this
// use and the op runs once per layer, so re-reading beats staging it in LDS behind two barriers. The mask may
// broadcast: its dim-2 and dim-3 strides are 0 when the mask has extent 1 there.
//
// Bindings: x (f32), mask (f32, same shape or broadcast on dims 2/3), y (f32).
// Parameters: cols (ne0), rows (ne1*ne2*ne3), the row strides of x/mask/y in elements, ne1, ne2, the mask's
// dim-2 and dim-3 strides, and scale as f32 bits.
// Grid: ceil(rows / 8) workgroups of 256 threads.

#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr float    kNegInf = -__builtin_huge_valf();

// ggml_soft_max_ext: with max_bias > 0 the mask holds positions and is scaled by a per-head slope
// (ggml-cpu/ops.cpp:5510), otherwise it is the additive bias this kernel already handled.
__device__ __forceinline__ float value_at(const float * __restrict__ x, const float * __restrict__ m,
                                          uint32_t c, uint32_t x_rs, float scale, uint32_t row, float slope) {
    return x[(size_t) row * x_rs + c] * scale + slope * m[c];
}

// slope = h < n_head_log2 ? m0^(h+1) : m1^(2*(h - n_head_log2) + 1), m0 = 2^(-mb/nhl), m1 = 2^(-mb/2/nhl)
__device__ __forceinline__ float alibi_slope(uint32_t h, uint32_t n_head_log2, float max_bias) {
    if (!(max_bias > 0.0f) || n_head_log2 == 0u) {
        return 1.0f;
    }
    const float mb = max_bias;
    if (h < n_head_log2) {
        return exp2f(-(mb / (float) n_head_log2) * (float) (h + 1));
    }
    return exp2f(-(mb / 2.0f / (float) n_head_log2) * (float) (2 * (h - n_head_log2) + 1));
}
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(softmax_mask_f32)(const float * __restrict__ x, const float * __restrict__ mask, float * __restrict__ y,
                 uint32_t cols, uint32_t rows, uint32_t x_rs, uint32_t m_rs, uint32_t y_rs, uint32_t ne1,
                 uint32_t ne2, uint32_t m_rs2, uint32_t m_rs3, uint32_t scale_bits, uint32_t max_bias_bits,
                 uint32_t n_head) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * kWaves + wave;
    if (row >= rows) {
        return;
    }
    const float    scale    = __builtin_bit_cast(float, scale_bits);
    const float    max_bias = __builtin_bit_cast(float, max_bias_bits);
    // n_head_log2 = largest power of two <= n_head (ggml-cpu/ops.cpp:5489)
    uint32_t n_head_log2 = 1u;
    while ((n_head_log2 << 1) <= n_head) {
        n_head_log2 <<= 1;
    }
    // rows are (i1, i2, i3) flattened with i1 fastest; the mask broadcast dims contribute a zero stride
    const uint32_t i1 = row % ne1;
    const uint32_t i2 = (row / ne1) % ne2;
    const uint32_t i3 = row / (ne1 * ne2);
    const float *  pm    = mask + (size_t) i1 * m_rs + (size_t) i2 * m_rs2 + (size_t) i3 * m_rs3;
    const float    slope = alibi_slope(i2, n_head_log2, max_bias);

    float mx = kNegInf;
    for (uint32_t c = lane; c < cols; c += 32u) {
        mx = fmaxf(mx, value_at(x, pm, c, x_rs, scale, row, slope));
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        mx = fmaxf(mx, __shfl_xor(mx, offset, 32));
    }

    float sum = 0.0f;
    for (uint32_t c = lane; c < cols; c += 32u) {
        sum += __expf(value_at(x, pm, c, x_rs, scale, row, slope) - mx);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor(sum, offset, 32);
    }
    const float inv = sum > 0.0f ? 1.0f / sum : 0.0f;

    float * py = y + (size_t) row * y_rs;
    for (uint32_t c = lane; c < cols; c += 32u) {
        py[c] = __expf(value_at(x, pm, c, x_rs, scale, row, slope) - mx) * inv;
    }
}
