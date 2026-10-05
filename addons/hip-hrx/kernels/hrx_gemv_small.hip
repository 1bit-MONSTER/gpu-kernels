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

// Decode GEMV (GGML_OP_MUL_MAT, 1..8 tokens) for the shapes the wide decode kernels leave
// latency-bound: few output rows (router, gate, inject, alpha/beta projections) or a short
// reduction (K = 320 hyper-connection up-projections). Weights F32, F16, BF16 or Q8_0, f32
// activations and output, optional fused ADD of a same-shape residual.
//
// A group of 2^group_log2 lanes (4..256) owns one output row and splits K: lane `sub` reads
// units sub, sub + G, ... (4 elements for the float formats, one 32-weight block for Q8_0).
// A 256-thread workgroup holds 256 / G rows. Groups wider than a wave reduce through LDS.
//
// Layouts (ggml): weight rows of K elements, w_s1 bytes apart; activation [K, T] with rows
// x_s1 floats apart; output [N, T] packed; residual (add variant) [N, T] packed.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace gemv_small {

constexpr uint32_t kThreads   = 256;
constexpr uint32_t kMaxTokens = 8;

typedef float    f32x4 __attribute__((ext_vector_type(4)));
typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));
typedef uint32_t u32x4 __attribute__((ext_vector_type(4)));

__device__ __forceinline__ float bf16_lo(uint32_t v) { return __builtin_bit_cast(float, v << 16); }
__device__ __forceinline__ float bf16_hi(uint32_t v) { return __builtin_bit_cast(float, v & 0xFFFF0000u); }
__device__ __forceinline__ float f16_lo(uint32_t v) { return (float) __builtin_bit_cast(_Float16, (uint16_t) v); }
__device__ __forceinline__ float f16_hi(uint32_t v) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (v >> 16));
}

// 4 weights of unit u (elements 4u .. 4u + 3)
struct F32 {
    static constexpr uint32_t kUnit = 4;
    __device__ __forceinline__ static void load(const uint8_t * row, uint32_t u, float * w) {
        const f32x4 v = *reinterpret_cast<const f32x4 *>(row + 16 * (size_t) u);
        w[0] = v.x; w[1] = v.y; w[2] = v.z; w[3] = v.w;
    }
};
struct F16 {
    static constexpr uint32_t kUnit = 4;
    __device__ __forceinline__ static void load(const uint8_t * row, uint32_t u, float * w) {
        const u32x2 v = *reinterpret_cast<const u32x2 *>(row + 8 * (size_t) u);
        w[0] = f16_lo(v.x); w[1] = f16_hi(v.x); w[2] = f16_lo(v.y); w[3] = f16_hi(v.y);
    }
};
struct BF16 {
    static constexpr uint32_t kUnit = 4;
    __device__ __forceinline__ static void load(const uint8_t * row, uint32_t u, float * w) {
        const u32x2 v = *reinterpret_cast<const u32x2 *>(row + 8 * (size_t) u);
        w[0] = bf16_lo(v.x); w[1] = bf16_hi(v.x); w[2] = bf16_lo(v.y); w[3] = bf16_hi(v.y);
    }
};

template <class W>
__device__ __forceinline__ void dot_float_unit(const uint8_t * row, uint32_t u, const float * x, uint32_t x_s1,
                                               uint32_t t_count, float * acc) {
    float w[4];
    W::load(row, u, w);
#pragma unroll
    for (uint32_t t = 0; t < kMaxTokens; ++t) {
        if (t < t_count) {
            const f32x4 xv = *reinterpret_cast<const f32x4 *>(x + (size_t) t * x_s1 + 4 * u);
            acc[t] += w[0] * xv.x + w[1] * xv.y + w[2] * xv.z + w[3] * xv.w;
        }
    }
}

// one Q8_0 block (f16 d, int8 q[32]; 34 bytes, 2-byte aligned)
__device__ __forceinline__ void dot_q8_0_unit(const uint8_t * row, uint32_t b, const float * x, uint32_t x_s1,
                                              uint32_t t_count, float * acc) {
    const uint8_t * blk = row + 34 * (size_t) b;
    const uint16_t * h  = reinterpret_cast<const uint16_t *>(blk);
    const float      d  = (float) __builtin_bit_cast(_Float16, h[0]);
    float            w[32];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const uint16_t q = h[1 + i];
        w[2 * i]     = (float) (int8_t) (q & 0xFF);
        w[2 * i + 1] = (float) (int8_t) (q >> 8);
    }
#pragma unroll
    for (uint32_t t = 0; t < kMaxTokens; ++t) {
        if (t < t_count) {
            const f32x4 * xv = reinterpret_cast<const f32x4 *>(x + (size_t) t * x_s1 + 32 * b);
            float         s  = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const f32x4 v = xv[i];
                s += w[4 * i] * v.x + w[4 * i + 1] * v.y + w[4 * i + 2] * v.z + w[4 * i + 3] * v.w;
            }
            acc[t] += d * s;
        }
    }
}

template <int kFormat, bool kAdd>
__device__ __forceinline__ void gemv(const uint8_t * __restrict__ w, const float * __restrict__ x,
                                     const float * __restrict__ residual, float * __restrict__ out, uint32_t k,
                                     uint32_t n, uint32_t t_count, uint32_t w_s1, uint32_t x_s1,
                                     uint32_t group_log2) {
    __shared__ float s_red[kThreads / 32][kMaxTokens];

    const uint32_t g     = 1u << group_log2;
    const uint32_t sub   = threadIdx.x & (g - 1);
    const uint32_t row   = blockIdx.x * (kThreads >> group_log2) + (threadIdx.x >> group_log2);
    const bool     valid = row < n;
    const uint8_t * wr   = w + (size_t) (valid ? row : 0) * w_s1;

    float acc[kMaxTokens];
#pragma unroll
    for (uint32_t t = 0; t < kMaxTokens; ++t) {
        acc[t] = 0.0f;
    }
    if (valid) {
        if constexpr (kFormat == 3) {
            const uint32_t units = k / 32;
            for (uint32_t u = sub; u < units; u += g) {
                dot_q8_0_unit(wr, u, x, x_s1, t_count, acc);
            }
        } else {
            const uint32_t units = k / 4;
            for (uint32_t u = sub; u < units; u += g) {
                if constexpr (kFormat == 0) {
                    dot_float_unit<F32>(wr, u, x, x_s1, t_count, acc);
                } else if constexpr (kFormat == 1) {
                    dot_float_unit<F16>(wr, u, x, x_s1, t_count, acc);
                } else {
                    dot_float_unit<BF16>(wr, u, x, x_s1, t_count, acc);
                }
            }
        }
    }

    // reduce inside the wave (the group or its 32-lane part)
    const uint32_t width = g < 32 ? g : 32;
#pragma unroll
    for (uint32_t t = 0; t < kMaxTokens; ++t) {
        if (t < t_count) {
            for (uint32_t o = width >> 1; o > 0; o >>= 1) {
                acc[t] += __shfl_xor(acc[t], o, 32);
            }
        }
    }
    if (g > 32) {
        const uint32_t lane = threadIdx.x & 31;
        const uint32_t wave = threadIdx.x >> 5;
        if (lane == 0) {
#pragma unroll
            for (uint32_t t = 0; t < kMaxTokens; ++t) {
                s_red[wave][t] = acc[t];
            }
        }
        __syncthreads();
        if (sub == 0) {
            const uint32_t waves = g >> 5;
            for (uint32_t i = 1; i < waves; ++i) {
#pragma unroll
                for (uint32_t t = 0; t < kMaxTokens; ++t) {
                    acc[t] += s_red[wave + i][t];
                }
            }
        }
    }
    if (valid && sub == 0) {
        for (uint32_t t = 0; t < t_count; ++t) {
            float v = acc[t];
            if constexpr (kAdd) {
                v += residual[(size_t) t * n + row];
            }
            out[(size_t) t * n + row] = v;
        }
    }
}

}  // namespace gemv_small

#define GEMV_SMALL_ENTRIES(tag, fmt)                                                                               \
    extern "C" __global__ void __launch_bounds__(gemv_small::kThreads)                                              \
        hrx_gemv_small_##tag(const uint8_t * w, const float * x, float * out, uint32_t k, uint32_t n,               \
                             uint32_t t_count, uint32_t w_s1, uint32_t x_s1, uint32_t group_log2) {                 \
        gemv_small::gemv<fmt, false>(w, x, nullptr, out, k, n, t_count, w_s1, x_s1, group_log2);                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(gemv_small::kThreads)                                              \
        hrx_gemv_small_add_##tag(const uint8_t * w, const float * x, const float * residual, float * out,           \
                                 uint32_t k, uint32_t n, uint32_t t_count, uint32_t w_s1, uint32_t x_s1,            \
                                 uint32_t group_log2) {                                                             \
        gemv_small::gemv<fmt, true>(w, x, residual, out, k, n, t_count, w_s1, x_s1, group_log2);                    \
    }

GEMV_SMALL_ENTRIES(f32, 0)
GEMV_SMALL_ENTRIES(f16, 1)
GEMV_SMALL_ENTRIES(bf16, 2)
GEMV_SMALL_ENTRIES(q8_0, 3)
