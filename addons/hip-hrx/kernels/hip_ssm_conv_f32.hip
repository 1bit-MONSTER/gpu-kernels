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

// GGML_OP_SSM_CONV, f32, any token count: out[c][t][s] = sum_k x[t + k][c][s] * w[k][c].
// x is [T + d_conv - 1, C, S] with element strides x_nb1 / x_nb2 (time contiguous), w is
// [d_conv, C] packed, out is [C, T, S] packed. A fallback for shapes the Loom kernel declines
// (token_count > 512, S > 4); ZAYA's prompt shape is T + 1 = 513 conv outputs.
// Launch: grid (ceil(C / 256), T, S), 256 threads.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(hip_ssm_conv_f32)(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ out,
                 uint32_t channels, uint32_t tokens, uint32_t d_conv, uint32_t x_nb1, uint32_t x_nb2) {
    const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t t = blockIdx.y;
    const uint32_t s = blockIdx.z;
    if (c >= channels) {
        return;
    }
    const float * xr = x + (size_t) s * x_nb2 + (size_t) c * x_nb1 + t;
    const float * wr = w + (size_t) c * d_conv;
    float         acc = 0.0f;
    for (uint32_t k = 0; k < d_conv; ++k) {
        acc += xr[k] * wr[k];
    }
    out[((size_t) s * tokens + t) * channels + c] = acc;
}
