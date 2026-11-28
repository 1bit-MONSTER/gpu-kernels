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

// One-token gated delta net step for qwen35moe / qwen3next linear-attention layers, with the
// pieces around it that otherwise run as separate dispatches:
//
//   qn = l2norm(q), kn = l2norm(k)                      (per 128-wide head)
//   g  = softplus(alpha + dt_bias) * ssm_a, b = sigmoid(beta_raw)   (per value head)
//   S  = exp(g) * S;  delta = (v - S^T kn) * b;  S += kn delta^T;  o = (S^T qn) / sqrt(128)
//   out = rmsnorm(o) * norm_w * silu(z)                 (per value head)
//
// The state is stored as in ggml: row j (128 contiguous floats) holds column j of S. The new state
// is written straight into the recurrent-state cache (replacing the GDN output state rows and the
// CPY into the cache). Each row is independent given qn and kn, so one wave32 owns a row: a lane
// holds 4 floats, two wave reductions per row. One 256-thread workgroup per value head
// (8 waves x 16 rows), so the RMS norm over the head's 128 outputs stays in the workgroup.
// Value head h reads query/key head h % q_heads (ggml_gated_delta_net broadcast rule).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr int kWidth        = 128;
constexpr int kWaves        = 8;
constexpr int kRowsPerWave  = kWidth / kWaves;

__device__ inline float wave_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ inline float dot4(const float4 a, const float4 b) {
    return a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
}

}  // namespace

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(q36_gdn_decode_f32)(const float * __restrict__ q, const float * __restrict__ k, const float * __restrict__ v,
                   const float * __restrict__ alpha, const float * __restrict__ dt_bias,
                   const float * __restrict__ ssm_a, const float * __restrict__ beta_raw,
                   const float * __restrict__ state_in, float * __restrict__ state_out,
                   const float * __restrict__ norm_w, const float * __restrict__ z, float * __restrict__ out,
                   uint32_t q_heads, uint32_t l2_eps_bits, uint32_t rms_eps_bits) {
    __shared__ float o_lds[kWidth];
    __shared__ float inv_lds;

    const uint32_t h    = blockIdx.x;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const float    l2_eps  = __builtin_bit_cast(float, l2_eps_bits);
    const float    rms_eps = __builtin_bit_cast(float, rms_eps_bits);

    const size_t   head_state = static_cast<size_t>(h) * kWidth * kWidth;
    const float4 * s_in       = reinterpret_cast<const float4 *>(state_in + head_state);
    float4 *       s_out      = reinterpret_cast<float4 *>(state_out + head_state);

    // issue the state loads first: 16 rows x 512 B per wave
    float4 s[kRowsPerWave];
#pragma unroll
    for (int r = 0; r < kRowsPerWave; ++r) {
        s[r] = s_in[(wave * kRowsPerWave + r) * (kWidth / 4) + lane];
    }

    const uint32_t kh = h % q_heads;
    float4         qv = reinterpret_cast<const float4 *>(q + kh * kWidth)[lane];
    float4         kv = reinterpret_cast<const float4 *>(k + kh * kWidth)[lane];
    const float    qs = 1.0f / fmaxf(sqrtf(wave_sum(dot4(qv, qv))), l2_eps);
    const float    ks = 1.0f / fmaxf(sqrtf(wave_sum(dot4(kv, kv))), l2_eps);
    qv.x *= qs; qv.y *= qs; qv.z *= qs; qv.w *= qs;
    kv.x *= ks; kv.y *= ks; kv.z *= ks; kv.w *= ks;

    const float x     = alpha[h] + dt_bias[h];
    const float sp    = x > 20.0f ? x : logf(1.0f + expf(x));
    const float decay = expf(sp * ssm_a[h]);
    const float beta  = 1.0f / (1.0f + expf(-beta_raw[h]));
    const float scale = 1.0f / sqrtf(static_cast<float>(kWidth));

#pragma unroll
    for (int r = 0; r < kRowsPerWave; ++r) {
        const int j = wave * kRowsPerWave + r;
        float4    t = s[r];
        t.x *= decay; t.y *= decay; t.z *= decay; t.w *= decay;
        const float delta = (v[h * kWidth + j] - wave_sum(dot4(t, kv))) * beta;
        t.x += kv.x * delta; t.y += kv.y * delta; t.z += kv.z * delta; t.w += kv.w * delta;
        s_out[j * (kWidth / 4) + lane] = t;
        const float o = wave_sum(dot4(t, qv)) * scale;
        if (lane == 0) {
            o_lds[j] = o;
        }
    }
    __syncthreads();
    if (wave == 0) {
        const float4 o4 = reinterpret_cast<const float4 *>(o_lds)[lane];
        const float  ss = wave_sum(dot4(o4, o4));
        if (lane == 0) {
            inv_lds = 1.0f / sqrtf(ss / static_cast<float>(kWidth) + rms_eps);
        }
    }
    __syncthreads();
    if (threadIdx.x < kWidth) {
        const uint32_t j  = threadIdx.x;
        const float    zv = z[h * kWidth + j];
        const float    n  = (o_lds[j] * inv_lds) * norm_w[j];
        out[h * kWidth + j] = n * (zv / (1.0f + expf(-zv)));
    }
}
