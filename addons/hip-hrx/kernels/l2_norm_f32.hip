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

// Standalone L2_NORM over f32 rows, the ggml definition:
//
//   y[r][c] = x[r][c] / max(sqrt(sum_c x[r][c]^2), eps)
//
// ggml-hrx has no L2_NORM matcher of its own - the op only ran inside the gated-delta-net patterns - so a
// graph that normalizes before a GATED_DELTA_NET different from those patterns was refused outright
// ("unsupported HRX node 51: L2_NORM", Qwen3.8-27B --dflash target graph, placement census 2026-10-20,
// gap 11).
//
// One wave32 per row, four elements per lane per pass (hidden a multiple of 4, 16-byte aligned rows), a
// wave reduction of the sum of squares, then a second pass that scales and stores. Rows longer than 128
// elements loop; nothing is staged in LDS.
//
// Bindings: x (f32 rows of `hidden`), y (f32 rows of `hidden`).
// Parameters: hidden, rows, x_row_stride and y_row_stride (elements per row), eps (f32 bits).
// Grid: ceil(rows / 8) workgroups of 256 threads (8 waves).

#include <hip/hip_runtime.h>

namespace {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kUnroll  = 4;   // floats per lane per pass
constexpr uint32_t kPass    = 32 * kUnroll;
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
l2_norm_f32(const float * __restrict__ x, float * __restrict__ y, uint32_t hidden, uint32_t rows,
            uint32_t x_row_stride, uint32_t y_row_stride, uint32_t eps_bits) {
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * kWaves + wave;
    if (row >= rows) {
        return;
    }
    const float * px = x + (size_t) row * x_row_stride;
    float *       py = y + (size_t) row * y_row_stride;

    float sum = 0.0f;
    for (uint32_t c = lane * kUnroll; c < hidden; c += kPass) {
        const float4 v = *reinterpret_cast<const float4 *>(px + c);
        sum = fmaf(v.x, v.x, sum);
        sum = fmaf(v.y, v.y, sum);
        sum = fmaf(v.z, v.z, sum);
        sum = fmaf(v.w, v.w, sum);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor(sum, offset, 32);
    }

    const float eps   = __builtin_bit_cast(float, eps_bits);
    const float scale = 1.0f / fmaxf(sqrtf(sum), eps);
    for (uint32_t c = lane * kUnroll; c < hidden; c += kPass) {
        const float4 v = *reinterpret_cast<const float4 *>(px + c);
        *reinterpret_cast<float4 *>(py + c) = make_float4(v.x * scale, v.y * scale, v.z * scale, v.w * scale);
    }
}
