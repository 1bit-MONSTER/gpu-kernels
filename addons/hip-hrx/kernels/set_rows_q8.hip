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

// SET_ROWS into a q8_0 cache: the KV-cache write that `-ctk q8_0 -ctv q8_0` needs (q4_0: set_rows_q4_0.hip). Without it the node cannot
// be claimed by any backend, an unclaimed node fails the whole graph, and every chat model answers HTTP 500
// with a quantized KV cache (placement census 2026-10-20, gap 2).
//
//   cache[index[r], b] = q8_0(rows[r, b*32 .. b*32+31])     for every row r and block b
//
// One thread per (row, block): amax over the 32 floats, d = amax/127, round to int8, store the 34-byte block
// (half scale, then 32 int8). A KV write is memory-bound, so no reduction or staging is needed. Block layout
// and rounding match ggml_quantize_row_q8_0, so the cache reads back exactly as the CPU reference writes it.
//
// Bindings: rows (f32, row r at r * rows_stride elements), indices (I64 or I32 [n_rows]), cache (q8_0 blocks,
// 34 bytes per 32 elements, written in place).
// Parameters: hidden (elements per row, a multiple of 32), n_rows, rows_stride (elements between rows),
// idx_bytes (8 for the I64 row indices llama.cpp's KV cache uses, 4 for the I32 ones test-backend-ops uses).

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads    = 256u;
constexpr uint32_t kBlockElems = 32u;
constexpr uint32_t kBlockBytes = 34u;  // half scale + 32 int8
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(set_rows_q8)(const float * __restrict__ rows, const void * __restrict__ indices, uint8_t * __restrict__ cache,
            uint32_t hidden, uint32_t n_rows, uint32_t rows_stride, uint32_t idx_bytes) {
    const uint32_t blocks = hidden / kBlockElems;
    const uint32_t stride = gridDim.x * blockDim.x;
    for (uint32_t gid = blockIdx.x * blockDim.x + threadIdx.x; gid < n_rows * blocks; gid += stride) {
        const uint32_t r   = gid / blocks;
        const uint32_t b   = gid % blocks;
        const float *  src = rows + (size_t) r * rows_stride + (size_t) b * kBlockElems;
        const int64_t  row = idx_bytes == 8u ? ((const int64_t *) indices)[r] : (int64_t) ((const int32_t *) indices)[r];

        float amax = 0.0f;
#pragma unroll
        for (uint32_t i = 0; i < kBlockElems; ++i) {
            amax = fmaxf(amax, fabsf(src[i]));
        }
        const float d   = amax / 127.0f;
        const float inv = d > 0.0f ? 1.0f / d : 0.0f;

        uint8_t * dst = cache + ((size_t) row * blocks + b) * kBlockBytes;
        *reinterpret_cast<uint16_t *>(dst) = __half_as_ushort(__float2half_rn(d));
        int8_t * qs = reinterpret_cast<int8_t *>(dst + 2);
#pragma unroll
        for (uint32_t i = 0; i < kBlockElems; ++i) {
            const float v = rintf(src[i] * inv);
            qs[i]         = static_cast<int8_t>(fminf(127.0f, fmaxf(-127.0f, v)));
        }
    }
}

