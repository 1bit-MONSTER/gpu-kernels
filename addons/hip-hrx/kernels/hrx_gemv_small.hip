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
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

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
        HRX_SYM(hrx_gemv_small_##tag)(const uint8_t * w, const float * x, float * out, uint32_t k, uint32_t n,               \
                             uint32_t t_count, uint32_t w_s1, uint32_t x_s1, uint32_t group_log2) {                 \
        gemv_small::gemv<fmt, false>(w, x, nullptr, out, k, n, t_count, w_s1, x_s1, group_log2);                    \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(gemv_small::kThreads)                                              \
        HRX_SYM(hrx_gemv_small_add_##tag)(const uint8_t * w, const float * x, const float * residual, float * out,           \
                                 uint32_t k, uint32_t n, uint32_t t_count, uint32_t w_s1, uint32_t x_s1,            \
                                 uint32_t group_log2) {                                                             \
        gemv_small::gemv<fmt, true>(w, x, residual, out, k, n, t_count, w_s1, x_s1, group_log2);                    \
    }

GEMV_SMALL_ENTRIES(f32, 0)
GEMV_SMALL_ENTRIES(f16, 1)
GEMV_SMALL_ENTRIES(bf16, 2)
GEMV_SMALL_ENTRIES(q8_0, 3)

// Prefill GEMV for few output rows (GGML_OP_MUL_MAT, tokens > 8) with F32 weights: the GDN alpha / beta
// projections (Qwen3.8-27B: K 5120, N 48, one each per GDN layer), routers, gates. The generic f32 WMMA tile
// spends ~0.67 ms on a 5120 x 48 x 512 product (~0.4 TFLOP/s): 48 rows fill a fraction of its tile.
//
// A 256-thread workgroup owns a tile of kTok tokens (blockIdx.y). K is walked in kChunk-float chunks: the
// tile's activations for the chunk are staged in LDS once, then each of the 8 waves walks rows wave,
// wave + 8, ... and each lane strides the chunk in float4 units, keeping kTok accumulators per row; a wave
// reduce writes the row. The weight (<= 2.5 MB at N 128) streams from L2; the activations are read once.
namespace gemv_small_prefill {

using gemv_small::f32x4;

constexpr uint32_t kThreads = gemv_small::kThreads;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kTok     = 8;     // tokens per workgroup
constexpr uint32_t kChunk   = 1024;  // floats of K per LDS stage (kTok * kChunk * 4 = 32 KB)

template <uint32_t kRows>
__device__ __forceinline__ void run(const float * __restrict__ w, const float * __restrict__ x,
                                   float * __restrict__ out, uint32_t k, uint32_t n, uint32_t t_count,
                                   uint32_t w_s1f, uint32_t x_s1) {
    __shared__ f32x4 s_x[kTok][kChunk / 4];

    const uint32_t t0   = blockIdx.y * kTok;
    const uint32_t lane = threadIdx.x & 31;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t tn   = t_count - t0 < kTok ? t_count - t0 : kTok;

    // kRows rows per wave (row = wave + r * 8): a compile-time count with predicated rows, so the
    // accumulators stay in registers (a runtime `break` here made the compiler keep acc[][] in a 528 B
    // stack object)
    float acc[kRows][kTok];
#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
#pragma unroll
        for (uint32_t t = 0; t < kTok; ++t) acc[r][t] = 0.0f;
    }

    for (uint32_t c0 = 0; c0 < k; c0 += kChunk) {
        const uint32_t cl = k - c0 < kChunk ? k - c0 : kChunk;  // multiple of 4
        __syncthreads();
        for (uint32_t i = threadIdx.x; i < kTok * (kChunk / 4); i += kThreads) {
            const uint32_t t = i / (kChunk / 4), u = i % (kChunk / 4);
            f32x4 v = { 0.0f, 0.0f, 0.0f, 0.0f };
            if (t < tn && 4 * u < cl) v = *reinterpret_cast<const f32x4 *>(x + (size_t) (t0 + t) * x_s1 + c0 + 4 * u);
            s_x[t][u] = v;
        }
        __syncthreads();
        // u outer (kChunk/4/32 compile-time float4 steps per lane per chunk), rows inner: x for a step is read from LDS
        // once into registers and reused by every row; the kG weight float4s of a step are issued together and the next
        // step's are prefetched before this step's FMAs. Rows past n are clamped to row n - 1 (loads stay uniform and in
        // bounds; those accumulators are never written), and a partial chunk clamps the float4 index to the chunk's last
        // one, where s_x is zero, so the finite weight adds 0. Measured on the 27B GDN alpha/beta shapes: 1759 vs 2993
        // weighted_us against the row-outer body this replaces (1.70x), 14/14 correctness cases bad 0.
        constexpr uint32_t kSteps = kChunk / 4 / 32;
        constexpr uint32_t kG     = kRows <= 6 ? kRows : (kRows <= 8 ? 4 : 2);  // rows per register group (VGPR cap)
        const uint32_t ulast = cl / 4 - 1;
#pragma unroll
        for (uint32_t g = 0; g < kRows; g += kG) {
            const float * wr[kG];
#pragma unroll
            for (uint32_t r = 0; r < kG; ++r) {
                const uint32_t row = wave + (g + r) * kWaves;
                wr[r] = w + (size_t) (row < n ? row : n - 1) * w_s1f + c0;
            }
            f32x4 wv[kG];
            {
                const uint32_t u = lane < ulast ? lane : ulast;
#pragma unroll
                for (uint32_t r = 0; r < kG; ++r) wv[r] = *reinterpret_cast<const f32x4 *>(wr[r] + 4 * u);
            }
#pragma unroll
            for (uint32_t s = 0; s < kSteps; ++s) {
                f32x4 wn[kG];
                if (s + 1 < kSteps) {
                    const uint32_t un = lane + 32 * (s + 1);
                    const uint32_t u  = un < ulast ? un : ulast;
#pragma unroll
                    for (uint32_t r = 0; r < kG; ++r) wn[r] = *reinterpret_cast<const f32x4 *>(wr[r] + 4 * u);
                }
                f32x4 xv[kTok];
#pragma unroll
                for (uint32_t t = 0; t < kTok; ++t) xv[t] = s_x[t][lane + 32 * s];
#pragma unroll
                for (uint32_t r = 0; r < kG; ++r) {
#pragma unroll
                    for (uint32_t t = 0; t < kTok; ++t) {
                        float a = acc[g + r][t];
                        a = fmaf(wv[r].x, xv[t].x, a);
                        a = fmaf(wv[r].y, xv[t].y, a);
                        a = fmaf(wv[r].z, xv[t].z, a);
                        a = fmaf(wv[r].w, xv[t].w, a);
                        acc[g + r][t] = a;
                    }
                }
                if (s + 1 < kSteps) {
#pragma unroll
                    for (uint32_t r = 0; r < kG; ++r) wv[r] = wn[r];
                }
                // keep the scheduler from hoisting later steps' loads into this one (VGPR blow-up at r8/r16)
                if (kRows > 6) __builtin_amdgcn_sched_barrier(0);
            }
        }
    }

#pragma unroll
    for (uint32_t r = 0; r < kRows; ++r) {
        const uint32_t row = wave + r * kWaves;
        if (row >= n) continue;
#pragma unroll
        for (uint32_t t = 0; t < kTok; ++t) {
            float v = acc[r][t];
            for (uint32_t o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
            if (lane == 0 && t < tn) out[(size_t) (t0 + t) * n + row] = v;
        }
    }
}

}  // namespace gemv_small_prefill

// grid (1, ceil(T / 8)), block 256; weight row stride in floats. _r<R>: R rows per wave, N <= 8 * R (the host
// picks the smallest R that covers N).
#define GEMV_SMALL_PREFILL_ENTRY(R)                                                                                  \
    extern "C" __global__ void __launch_bounds__(gemv_small_prefill::kThreads)                                     \
        HRX_SYM(hrx_gemv_small_prefill_f32_r##R)(const float * w, const float * x, float * out, uint32_t k,         \
                                                 uint32_t n, uint32_t t_count, uint32_t w_s1f, uint32_t x_s1) {     \
        gemv_small_prefill::run<R>(w, x, out, k, n, t_count, w_s1f, x_s1);                                         \
    }
GEMV_SMALL_PREFILL_ENTRY(1)
GEMV_SMALL_PREFILL_ENTRY(2)
GEMV_SMALL_PREFILL_ENTRY(4)
GEMV_SMALL_PREFILL_ENTRY(6)
GEMV_SMALL_PREFILL_ENTRY(8)
GEMV_SMALL_PREFILL_ENTRY(16)
