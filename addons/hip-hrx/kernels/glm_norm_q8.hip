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

// One-token RMS norm times weight, f32 output plus a block_q8_1_x4 copy (per 128 values: halves
// d0 s0 d1 s1 d2 s2 d3 s3 with s = d * sum(q), then 128 int8; q8_1 rounding as ggml's reference:
// d = amax / 127, q = round(y / d)). One workgroup of 256 threads, hidden size n <= 4096, n % 128 == 0.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_norm_q8_f32)(const float * __restrict__ x, const float * __restrict__ w, float * __restrict__ y,
                uint8_t * __restrict__ q8, uint32_t n, uint32_t eps_bits) {
    __shared__ float red[8];
    const uint32_t   tid = threadIdx.x;
    // thread t owns values [8t, 8t + 8) (and [2048 + 8t, ...) when n > 2048)
    constexpr int    kMax = 2;
    float            v[kMax][8];
    float            ss = 0.0f;
#pragma unroll
    for (int r = 0; r < kMax; ++r) {
        const uint32_t base = (r * 256u + tid) * 8u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[r][i] = base < n ? x[base + i] : 0.0f;
            ss += v[r][i] * v[r][i];
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor(ss, o, 32);
    }
    if ((tid & 31u) == 0) {
        red[tid >> 5] = ss;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        total += red[i];
    }
    const float scale = 1.0f / sqrtf(total / static_cast<float>(n) + __builtin_bit_cast(float, eps_bits));
#pragma unroll
    for (int r = 0; r < kMax; ++r) {
        const uint32_t base = (r * 256u + tid) * 8u;
        if (base >= n) {
            continue;  // uniform per group of 4 lanes (n % 128 == 0)
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[r][i] = (v[r][i] * scale) * w[base + i];
            y[base + i] = v[r][i];
            amax = fmaxf(amax, fabsf(v[r][i]));
        }
        // 4 lanes (32 values) per q8_1 block
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        int         sum = 0;
        uint32_t    packed[2] = { 0u, 0u };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>(roundf(v[r][i] * id));
            sum += q;
            packed[i >> 2] |= (static_cast<uint32_t>(q) & 0xffu) << (8 * (i & 3));
        }
        sum += __shfl_xor(sum, 1, 32);
        sum += __shfl_xor(sum, 2, 32);
        const uint32_t block  = base / 32u;   // q8_1 block index
        const uint32_t x4     = block / 4u;   // 128-value group
        const uint32_t sub    = block % 4u;
        uint8_t *      g      = q8 + static_cast<size_t>(x4) * 144u;
        if ((tid & 3u) == 0) {
            const _Float16 dh = static_cast<_Float16>(d);
            const _Float16 sh = static_cast<_Float16>(d * static_cast<float>(sum));
            reinterpret_cast<_Float16 *>(g)[2 * sub]     = dh;
            reinterpret_cast<_Float16 *>(g)[2 * sub + 1] = sh;
        }
        uint32_t * codes = reinterpret_cast<uint32_t *>(g + 16u + sub * 32u + (base % 32u));
        codes[0]         = packed[0];
        codes[1]         = packed[1];
    }
}
