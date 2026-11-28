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

// f16 -> f32 cast for the sparse-attention KQ mask (engine #679).
//
// The qwen4exp indexer scores keys in f32 and adds the token visibility mask to them, so the f16 mask the attention
// consumes has to be widened:

//   mask_f32 = ggml_cast(kq_mask, GGML_TYPE_F32)     // f16 [n_kv, n_batch, 1, 1] -> f32
//   expanded = ggml_add(expanded, mask_f32)          // indexer scores + visibility
//
// That cast is the last CPU node on the sparse-attention path: the placement census reads `CPY x 12` (one per
// full-attention layer) beside `GET_ROWS x 2`, against the dense path's 2 nodes / 2 splits. The fork has the reverse
// dispatch (`common.copy_strided_f32_f16`, f32 source -> packed f16 destination) but nothing for a packed f16 source
// widened to f32, and GGML_OP_CAST has no registration in either the fork or this add-on.
//
// Both tensors are flat here: a packed f16 source of n elements and a packed f32 destination of the same n, which is
// what ggml_cast produces. Anything with an unusual stride declines and keeps the CPU placement.
//
// Bindings: x (f16, n elements), y (f32, n elements). Parameter: n.
// Grid: ceil(n / (kThreads * kPerThread)) workgroups of kThreads.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads   = 256;
constexpr uint32_t kPerThread = 8;  // 8 elements per thread per pass
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(cast_f16_f32)(const __half * __restrict__ x, float * __restrict__ y, uint32_t n) {
    const uint32_t start = (blockIdx.x * blockDim.x + threadIdx.x) * kPerThread;
    if (start >= n) {
        return;
    }
    const uint32_t end = start + kPerThread < n ? start + kPerThread : n;
    for (uint32_t i = start; i < end; ++i) {
        y[i] = __half2float(x[i]);
    }
}
