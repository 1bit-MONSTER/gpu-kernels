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

// MUL_MAT with few output rows and F32 / F16 weights (MoE routers such as gpt-oss's 2880 x 32 F32
// ffn_gate_inp): one wave32 per (row, token), lanes stride the K dimension so loads coalesce, then
// a wave reduction. out[t * n + r] = sum_k w[r * w_s1 + k] * x[t * x_s1 + k] (strides in elements).
// Grid (ceil(n * t_count / 4)), 128 threads.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

template <typename W>
__device__ __forceinline__ void rows_gemv(const W * __restrict__ w, const float * __restrict__ x,
                                          float * __restrict__ out, uint32_t k, uint32_t n, uint32_t t_count,
                                          uint32_t w_s1, uint32_t x_s1) {
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t o    = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (o >= n * t_count) {
        return;
    }
    const uint32_t r  = o % n;
    const uint32_t t  = o / n;
    const W *      wr = w + (size_t) r * w_s1;
    const float *  xr = x + (size_t) t * x_s1;
    float          a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    uint32_t       i  = lane;
    for (; i + 96 < k; i += 128) {
        a0 += (float) wr[i] * xr[i];
        a1 += (float) wr[i + 32] * xr[i + 32];
        a2 += (float) wr[i + 64] * xr[i + 64];
        a3 += (float) wr[i + 96] * xr[i + 96];
    }
    for (; i < k; i += 32) {
        a0 += (float) wr[i] * xr[i];
    }
    float s = (a0 + a1) + (a2 + a3);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        s += __shfl_xor(s, off, 32);
    }
    if (lane == 0) {
        out[o] = s;
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(128)
HRX_SYM(hip_mul_mat_rows_f32_f32)(const float * w, const float * x, float * out, uint32_t k, uint32_t n, uint32_t t_count,
                         uint32_t w_s1, uint32_t x_s1) {
    rows_gemv<float>(w, x, out, k, n, t_count, w_s1, x_s1);
}

extern "C" __global__ void __launch_bounds__(128)
HRX_SYM(hip_mul_mat_rows_f16_f32)(const _Float16 * w, const float * x, float * out, uint32_t k, uint32_t n, uint32_t t_count,
                         uint32_t w_s1, uint32_t x_s1) {
    rows_gemv<_Float16>(w, x, out, k, n, t_count, w_s1, x_s1);
}
