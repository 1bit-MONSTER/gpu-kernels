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

// SET_ROWS into a q4_0 cache: the KV-cache write `-ctv q4_0` needs (engine #679 item 3a). The same contract as
// set_rows_q8.hip (bindings rows / indices / cache, parameters hidden / n_rows / rows_stride / idx_bytes); only the
// block format differs, so it has its own code object and its own profile name.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads    = 256u;
constexpr uint32_t kBlockElems = 32u;
}  // namespace

// q4_0 (engine #679 item 3a, `-ctv q4_0`): one thread per (row, block), as ggml_quantize_row_q4_0_ref writes it:
// the element of largest magnitude m (sign kept), d = m / -8, q = min(15, (int8_t)(x/d + 8.5)), low nibbles
// hold elements 0..15 and high nibbles 16..31; the 18-byte block is the half scale then 16 bytes.
extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(set_rows_q4_0)(const float * __restrict__ rows, const void * __restrict__ indices, uint8_t * __restrict__ cache,
            uint32_t hidden, uint32_t n_rows, uint32_t rows_stride, uint32_t idx_bytes) {
    constexpr uint32_t kQ4BlockBytes = 18u;  // half scale + 16 bytes of nibbles
    const uint32_t blocks = hidden / kBlockElems;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x; gid < n_rows * blocks; gid += stride) {
        const uint32_t r   = gid / blocks;
        const uint32_t b   = gid % blocks;
        const float *  src = rows + (size_t) r * rows_stride + (size_t) b * kBlockElems;
        const int64_t  row = idx_bytes == 8u ? ((const int64_t *) indices)[r] : (int64_t) ((const int32_t *) indices)[r];

        float amax = 0.0f, vmax = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kBlockElems; ++i) {
            const float v = src[i];
            if (amax < fabsf(v)) {
                amax = fabsf(v);
                vmax = v;
            }
        }
        const float d  = vmax / -8.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;

        uint8_t * dst = cache + ((size_t) row * blocks + b) * kQ4BlockBytes;
        *reinterpret_cast<uint16_t *>(dst) = __half_as_ushort(__float2half_rn(d));
        uint8_t * qs = dst + 2;
#pragma unroll
        for (uint32_t j = 0; j < kBlockElems / 2; ++j) {
            const uint8_t x0 = (uint8_t) min(15, (int) (int8_t) (src[j] * id + 8.5f));
            const uint8_t x1 = (uint8_t) min(15, (int) (int8_t) (src[j + kBlockElems / 2] * id + 8.5f));
            qs[j]            = (uint8_t) (x0 | (x1 << 4));
        }
    }
}
