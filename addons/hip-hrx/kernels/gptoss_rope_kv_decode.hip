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

// One decode token's RoPE (NEOX, YaRN, head size 64) of Q and K plus the KV-cache writes, in one
// workgroup:
//   q_out[h]               = rope(q[h])                       (ROPE)
//   k_cache[k_idx][h][:]   = f16(rope(k[h]))                  (ROPE + SET_ROWS)
//   v_cache[v_idx][:]      = f16(v)                           (SET_ROWS)
// The per-pair angle follows ggml-cpu (ggml_rope_cache_init / rope_yarn): theta_i = pos * ts^i by
// repeated multiplication, YaRN ramp mix, cos/sin times mscale (host-computed attn_factor and
// YaRN magnitude). corr0/corr1 are ggml_rope_yarn_corr_dims.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace gptoss_rope {
constexpr uint32_t kD     = 64;
constexpr uint32_t kPairs = kD / 2;
}  // namespace gptoss_rope

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(gptoss_rope_kv_decode_d64)(const int32_t * __restrict__ pos, const int64_t * __restrict__ k_idx,
                          const int64_t * __restrict__ v_idx, const float * __restrict__ q, const float * __restrict__ k,
                          const float * __restrict__ v, float * __restrict__ q_out, _Float16 * __restrict__ k_cache,
                          _Float16 * __restrict__ v_cache, uint32_t hq, uint32_t hkv, uint32_t k_row_stride,
                          uint32_t v_row_stride, uint32_t theta_scale_bits, uint32_t freq_scale_bits,
                          uint32_t ext_factor_bits, uint32_t mscale_bits, uint32_t corr0_bits, uint32_t corr1_bits) {
    using namespace gptoss_rope;
    __shared__ float s_cos[kPairs], s_sin[kPairs];
    const uint32_t tid = threadIdx.x;
    if (tid < kPairs) {
        const float ts         = __builtin_bit_cast(float, theta_scale_bits);
        const float freq_scale = __builtin_bit_cast(float, freq_scale_bits);
        const float ext_factor = __builtin_bit_cast(float, ext_factor_bits);
        const float mscale     = __builtin_bit_cast(float, mscale_bits);
        const float corr0      = __builtin_bit_cast(float, corr0_bits);
        const float corr1      = __builtin_bit_cast(float, corr1_bits);
        float       theta_extrap = (float) pos[0];
        for (uint32_t i = 0; i < tid; ++i) {
            theta_extrap *= ts;
        }
        const float theta_interp = freq_scale * theta_extrap;
        float       theta        = theta_interp;
        if (ext_factor != 0.0f) {
            const float y        = ((float) tid - corr0) / fmaxf(0.001f, corr1 - corr0);  // i0 / 2 == tid
            const float ramp_mix = (1.0f - fminf(1.0f, fmaxf(0.0f, y))) * ext_factor;
            theta                = theta_interp * (1.0f - ramp_mix) + theta_extrap * ramp_mix;
        }
        s_cos[tid] = cosf(theta) * mscale;
        s_sin[tid] = sinf(theta) * mscale;
    }
    __syncthreads();
    const uint32_t q_pairs = hq * kPairs, k_pairs = hkv * kPairs;
    const int64_t  krow = k_idx[0], vrow = v_idx[0];
    for (uint32_t i = tid; i < q_pairs + k_pairs; i += blockDim.x) {
        const bool     is_q = i < q_pairs;
        const uint32_t j    = is_q ? i : i - q_pairs;
        const uint32_t h = j / kPairs, p = j % kPairs;
        const float *  src = (is_q ? q : k) + h * kD;
        const float    x0 = src[p], x1 = src[p + kPairs];
        const float    c = s_cos[p], s = s_sin[p];
        const float    y0 = x0 * c - x1 * s, y1 = x0 * s + x1 * c;
        if (is_q) {
            q_out[h * kD + p]          = y0;
            q_out[h * kD + p + kPairs] = y1;
        } else {
            _Float16 * dst      = k_cache + (size_t) krow * k_row_stride + h * kD;
            dst[p]              = (_Float16) y0;
            dst[p + kPairs]     = (_Float16) y1;
        }
    }
    for (uint32_t i = tid; i < hkv * kD; i += blockDim.x) {
        v_cache[(size_t) vrow * v_row_stride + i] = (_Float16) v[i];
    }
}
