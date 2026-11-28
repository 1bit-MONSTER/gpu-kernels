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

// f16 elementwise kernels for the sparse-attention KQ mask (engine #679).
//
// The qwen4exp full-attention layer builds its mask as
//   kq_mask_all  = fill(kq_mask, -INFINITY)                 // f16 [1, n_kv, n_batch, n_stream]
//   kq_mask_topk = set_rows(kq_mask_all, zeros, top_k_3d)    // f16 dst, on the device already
//   kq_mask_topk = add(kq_mask_topk, kq_mask)                // f16
// and until these kernels existed every one of those f16 fill/add/cpy nodes ran on the CPU: the placement
// census reads 52 nodes off HRX and 101 graph splits on the path every context above 2,051 tokens takes,
// against 2/2 on the dense path. The Loom corpus has f32-only binary/scale/copy ops and the add-on's
// match_fill/match_copy require GGML_TYPE_F32, so nothing claimed f16.
//
// Both kernels are flat elementwise over a contiguous tensor, so a mask view with nb[0] == 2 and packed
// rows is all they assume.
//
// Bindings and parameters:
//   fill_f16: y (f16, n elements), parameters n and the f32 bits of the value (converted here, so -INFINITY
//             becomes 0xFC00 exactly rather than through a host f16 conversion).
//   add_f16 : a, b, y (f16, n elements), parameter n.
// Grid: ceil(n / (kThreads * kPerThread)) workgroups of kThreads.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads    = 256;
constexpr uint32_t kPerThread  = 8;  // 8 halves = 16 bytes per thread per pass
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(fill_f16)(__half * __restrict__ y, uint32_t n, uint32_t value_bits) {
    const uint32_t start = (blockIdx.x * blockDim.x + threadIdx.x) * kPerThread;
    if (start >= n) {
        return;
    }
    const __half value = __float2half_rn(__int_as_float(static_cast<int>(value_bits)));
    const uint32_t end = start + kPerThread < n ? start + kPerThread : n;
    for (uint32_t i = start; i < end; ++i) {
        y[i] = value;
    }
}

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(add_f16)(const __half * __restrict__ a, const __half * __restrict__ b, __half * __restrict__ y, uint32_t n) {
    const uint32_t start = (blockIdx.x * blockDim.x + threadIdx.x) * kPerThread;
    if (start >= n) {
        return;
    }
    const uint32_t end = start + kPerThread < n ? start + kPerThread : n;
    for (uint32_t i = start; i < end; ++i) {
        y[i] = __hadd(a[i], b[i]);
    }
}
