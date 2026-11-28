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

// One-token Q8_0 matrix-vector product with f32 activations: y[r] = dot(W[r, :], x) (+ addend[r]).
// W is native GGUF Q8_0 (34-byte blocks: f16 scale + 32 int8). A row of K values is K/64 block
// pairs of 68 bytes = 17 dwords, and a pair is 4-byte aligned whenever the row is (row bytes =
// 17 K / 16), so a lane loads one pair as 17 aligned dwords:
//   w0 = scale_e | q_e[0..1], w1..w7 = q_e[2..29], w8 = q_e[30..31] | scale_o, w9..w16 = q_o[0..31].
// One wave32 per row, a lane per pair, the lane's 64 activations kept in registers across the
// wave's rows. Lanes loading their own 68-byte pair straight from memory reached 163 GB/s on the
// 2048 x 8192 projection; staging coalesced dword loads through LDS reaches 220 GB/s (q36-bench).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr uint32_t kPairWords  = 17;

__device__ inline float wave_sum(float v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        v += __shfl_xor(v, offset, 32);
    }
    return v;
}

__device__ inline float half_lo(uint32_t w) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(w & 0xffffu)));
}

__device__ inline float half_hi(uint32_t w) {
    return static_cast<float>(__builtin_bit_cast(_Float16, static_cast<uint16_t>(w >> 16)));
}

__device__ inline float byte_f(uint32_t w, int i) {
    return static_cast<float>(static_cast<int8_t>((w >> (8 * i)) & 0xffu));
}

// dot of one 68-byte block pair with 64 activations
__device__ inline float pair_dot(const uint32_t (&w)[kPairWords], const float (&x)[64]) {
    float se = byte_f(w[0], 2) * x[0] + byte_f(w[0], 3) * x[1];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            se += byte_f(w[i], b) * x[4 * i - 2 + b];
        }
    }
    se += byte_f(w[8], 0) * x[30] + byte_f(w[8], 1) * x[31];
    float so = 0.0f;
#pragma unroll
    for (int i = 9; i < 17; ++i) {
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            so += byte_f(w[i], b) * x[32 + 4 * (i - 9) + b];
        }
    }
    return half_lo(w[0]) * se + half_hi(w[8]) * so;
}

}  // namespace

// Each wave loads a row chunk of 32 block pairs (544 dwords) with fully coalesced dword
// loads, stages it in LDS, and every lane reads back its own pair (stride 17 dwords: no bank
// conflicts).
template <uint32_t kWaves, uint32_t kRows>
__device__ inline void gemv_lds(const uint32_t * __restrict__ weight, const float * __restrict__ x,
                                const float * __restrict__ addend, float * __restrict__ y, uint32_t k, uint32_t n,
                                uint32_t flags) {
    __shared__ uint32_t stage[kWaves][kRows][32 * kPairWords];
    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t row0      = (blockIdx.x * kWaves + wave) * kRows;
    const uint32_t pairs     = k / 64u;
    const uint32_t row_words = pairs * kPairWords;

    float acc[kRows];
#pragma unroll
    for (uint32_t i = 0; i < kRows; ++i) {
        acc[i] = 0.0f;
    }
    for (uint32_t chunk = 0; chunk < pairs; chunk += 32u) {
        const uint32_t chunk_words = min(32u, pairs - chunk) * kPairWords;
        uint32_t       raw[kRows][kPairWords];
#pragma unroll
        for (uint32_t i = 0; i < kRows; ++i) {
            const uint32_t   row = min(row0 + i, n - 1u);
            const uint32_t * src = weight + static_cast<size_t>(row) * row_words + chunk * kPairWords;
#pragma unroll
            for (uint32_t j = 0; j < kPairWords; ++j) {
                const uint32_t idx = j * 32u + lane;
                raw[i][j]          = idx < chunk_words ? src[idx] : 0u;
            }
        }
        const uint32_t p = chunk + lane;
        float          xs[64];
        const float4 * x4 = reinterpret_cast<const float4 *>(x + min(p, pairs - 1u) * 64u);
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const float4 v = p < pairs ? x4[i] : float4{ 0.0f, 0.0f, 0.0f, 0.0f };
            xs[4 * i]      = v.x;
            xs[4 * i + 1]  = v.y;
            xs[4 * i + 2]  = v.z;
            xs[4 * i + 3]  = v.w;
        }
#pragma unroll
        for (uint32_t i = 0; i < kRows; ++i) {
#pragma unroll
            for (uint32_t j = 0; j < kPairWords; ++j) {
                stage[wave][i][j * 32u + lane] = raw[i][j];
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
        for (uint32_t i = 0; i < kRows; ++i) {
            uint32_t w[kPairWords];
#pragma unroll
            for (uint32_t j = 0; j < kPairWords; ++j) {
                w[j] = stage[wave][i][lane * kPairWords + j];
            }
            acc[i] += pair_dot(w, xs);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }
#pragma unroll
    for (uint32_t i = 0; i < kRows; ++i) {
        const float    s   = wave_sum(acc[i]);
        const uint32_t row = row0 + i;
        if (lane == 0 && row < n) {
            y[row] = (flags & 1u) != 0 ? s + addend[row] : s;
        }
    }
}

// flags bit 0: add addend[r]
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(q36_q8_0_gemv_f32)(const uint32_t * __restrict__ weight, const float * __restrict__ x,
                  const float * __restrict__ addend, float * __restrict__ y, uint32_t k, uint32_t n,
                  uint32_t flags) {
    gemv_lds<8, 2>(weight, x, addend, y, k, n, flags);
}
