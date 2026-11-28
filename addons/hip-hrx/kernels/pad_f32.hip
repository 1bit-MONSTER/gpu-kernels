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

// ggml_pad for f32 (non-circular): the source sits at the left pad of the output and every other element is
// zero, which is ggml's definition (ggml-cpu/ops.cpp, ggml_compute_forward_pad_f32). ggml-hrx has no PAD
// matcher at all - the op is not even in its capability list - so the Qwen3.8-27B MTP head's
// PAD f32 [248320, n] node ran on the CPU in warmup, prompt, verify and decode (placement census
// 2026-10-20, gap 5).
//
// Workgroup (x, y) writes columns [kColumns * x, kColumns * (x + 1)) of output row y: a row either lies
// inside the source block (copy its [lp0, ne0-rp0) span, zero the two pad ends) or is entirely pad (all
// zero). Rows and column chunks are independent, so no LDS and no reduction. The first version gave each
// row one wave: the MTP drafter's [248320, 1] pad then ran as a single wave, 2.3 ms per draft step
// (Qwen3.8-27B, HRX dispatch profile 2026-10-21).
//
// Bindings: x (f32 rows of ne0 - lp0 - rp0), y (f32 rows of ne0).
// Parameters: ne0..ne3 of the output and the eight pad amounts in ggml's order (lp0, rp0, ... lp3, rp3).
// Grid: (ceil(ne0 / kColumns), rows) workgroups of 256 threads.

#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads = 256;
constexpr uint32_t kColumns = 1024;  // four per thread
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(pad_f32)(const float * __restrict__ x, float * __restrict__ y, uint32_t ne0, uint32_t ne1, uint32_t ne2,
        uint32_t ne3, uint32_t lp0, uint32_t lp1, uint32_t lp2, uint32_t lp3, uint32_t rp0, uint32_t rp1,
        uint32_t rp2, uint32_t rp3) {
    const uint32_t row  = blockIdx.y;
    const uint32_t rows = ne1 * ne2 * ne3;
    if (row >= rows) {
        return;
    }
    const uint32_t i1 = row % ne1;
    const uint32_t t  = row / ne1;
    const uint32_t i2 = t % ne2;
    const uint32_t i3 = t / ne2;

    float * dst = y + (size_t) row * ne0;
    const bool inside = i1 >= lp1 && i1 < ne1 - rp1 && i2 >= lp2 && i2 < ne2 - rp2 && i3 >= lp3 && i3 < ne3 - rp3;
    // the source is the unpadded input: its row width and its row strides are the OUTPUT dims minus the
    // padding on each dim, not the output dims themselves
    const uint32_t src_width = ne0 - lp0 - rp0;
    const uint32_t src_ne1   = ne1 - lp1 - rp1;
    const uint32_t src_ne2   = ne2 - lp2 - rp2;
    const float *  src       = inside ? x + (((size_t) (i3 - lp3) * src_ne2 + (i2 - lp2)) * src_ne1 + (i1 - lp1)) * src_width :
                                        nullptr;
    const uint32_t c_end = min(ne0, (blockIdx.x + 1u) * kColumns);
    for (uint32_t c = blockIdx.x * kColumns + threadIdx.x; c < c_end; c += kThreads) {
        float v = 0.0f;
        if (inside && c >= lp0 && c < lp0 + src_width) {
            v = src[c - lp0];
        }
        dst[c] = v;
    }
}
