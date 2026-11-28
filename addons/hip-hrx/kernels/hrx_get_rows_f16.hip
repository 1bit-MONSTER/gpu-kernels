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

// GET_ROWS of f16 rows into f32 rows, from a source with any whole-element strides (engine#679), as the ggml CPU
// reference defines it (ggml_compute_forward_get_rows_f16):
//
//   dst[c, i10, i11, i12] = (float) src[c, ids[i10, i11, i12], i11, i12]
//
// The f16 -> f32 conversion is exact, so the result is bit-identical to the CPU's. A row index outside [0, ne01)
// reads nothing and writes zeros (ggml-cpu asserts instead). One workgroup per destination row (grid.x = rows, so
// the row count is not bound by grid.y); the threads stride over the row, coalesced on both sides.
//
// Bindings: x (f16 source view), ids (i32), y (f32, contiguous [ne0, ne10, ne11, ne12]). Parameters (u32): ne0,
// ne01 (source rows), snb1..snb3 (source element strides), ne10, ne11 (ids extents), inb0..inb2 (ids element strides).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include <stdint.h>

namespace grf16 {
constexpr uint32_t kThreads = 128;
}  // namespace grf16

extern "C" __global__ void __launch_bounds__(grf16::kThreads)
HRX_SYM(hrx_get_rows_f16_f32)(const __half * __restrict__ x, const int32_t * __restrict__ ids, float * __restrict__ y,
                              uint32_t ne0, uint32_t ne01, uint32_t snb1, uint32_t snb2, uint32_t snb3, uint32_t ne10,
                              uint32_t ne11, uint32_t inb0, uint32_t inb1, uint32_t inb2) {
    const uint32_t r   = blockIdx.x;
    const uint32_t i10 = r % ne10;
    const uint32_t i11 = (r / ne10) % ne11;
    const uint32_t i12 = r / (ne10 * ne11);
    const int32_t  id  = ids[(size_t) i10 * inb0 + (size_t) i11 * inb1 + (size_t) i12 * inb2];
    const bool     ok  = id >= 0 && static_cast<uint32_t>(id) < ne01;
    const __half * row = x + (size_t) (ok ? id : 0) * snb1 + (size_t) i11 * snb2 + (size_t) i12 * snb3;
    float *        out = y + (size_t) r * ne0;
    for (uint32_t c = threadIdx.x; c < ne0; c += grf16::kThreads) {
        out[c] = ok ? __half2float(row[c]) : 0.0f;
    }
}
