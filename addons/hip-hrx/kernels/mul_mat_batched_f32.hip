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

// Batched f32 x f32 matrix product where BOTH operands carry the batch on dim 2:
//
//   y[r][c][b] = sum_i w[i][r][b] * x[i][c][b]
//
// This is ggml_mul_mat's shape when a non-flash attention multiplies per-head projections, as
// jina-bert-reranker does (kq and kqv, "MUL_MAT f32 <- f32 x f32 [n,n,12]" in the placement census
// 2026-10-20, gap 10). The public matchers require a 2-D activation, so those nodes ran on the CPU.
//
// Layouts are the contiguous ones ggml gives these tensors: w [k, n, nb], x [k, t, nb], y [n, t, nb], all with
// ne[3] == 1. One wave32 per (batch, output row, 32-column block): the lane takes one column, the weight row
// element is the same for every lane, and the reduction is over i.
//
// Bindings: w, x, y.
// Parameters: k, n, t, nb and the column-block count.
// Grid: nb * n * ceil(t / 32) workgroups of 32 threads.

#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kLanes = 32;
}  // namespace

extern "C" __global__ void __launch_bounds__(kLanes)
HRX_SYM(mul_mat_batched_f32)(const float * __restrict__ w, const float * __restrict__ x, float * __restrict__ y,
                    uint32_t k, uint32_t n, uint32_t t, uint32_t nb, uint32_t column_blocks, uint32_t w_r,
                    uint32_t w_b, uint32_t x_c, uint32_t x_b, uint32_t y_r, uint32_t y_c, uint32_t y_b) {
    const uint32_t gid  = blockIdx.x;
    const uint32_t lane = threadIdx.x;

    const uint32_t block = gid % column_blocks;
    const uint32_t rest  = gid / column_blocks;
    const uint32_t row   = rest % n;
    const uint32_t batch = rest / n;

    const uint32_t col = block * kLanes + lane;
    if (col >= t) {
        return;
    }
    // jina-bert's attention hands permuted views: walk nb[] instead of assuming packed rows
    const float * pw = w + (size_t) row * w_r + (size_t) batch * w_b;
    const float * px = x + (size_t) col * x_c + (size_t) batch * x_b;
    float         sum = 0.0f;
    for (uint32_t i = 0; i < k; ++i) {
        sum = fmaf(pw[i], px[i], sum);
    }
    y[(size_t) row * y_r + (size_t) col * y_c + (size_t) batch * y_b] = sum;
}
