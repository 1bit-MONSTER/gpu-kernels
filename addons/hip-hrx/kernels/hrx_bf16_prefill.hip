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

// Prompt-batch dense GEMMs on BF16 GGUF weights for the HRX backend, on the gfx11 wave32 bf16 WMMA
// (v_wmma_f32_16x16x16_bf16):
//
//   out[t][n] = sum_k W[n][k] * x[t][k]          (hrx_bf16_mm_*:     + optional bias[n] and residual[t][n])
//   out[t][n] = silu(G x)[t][n] * (U x)[t][n]    (hrx_bf16_swiglu_*: gate and up weights; also writes a bf16
//                                                  copy of the result for the down projection)
//
// x is a bf16 copy [T][K] of the f32 activation (row stride in_nb_t elements), written by hrx_bf16_from_f32 with
// round-to-nearest-even, the rounding ggml-cpu's GGML_FP32_TO_BF16 applies when its BF16 vec_dot quantizes the
// activation. bf16 keeps the f32 exponent range, so the copy needs no prescale and cannot overflow below FLT_MAX.
// The weights are fed to the WMMA as stored: no per-element conversion at all. The path the BF16 weights
// took before (the Loom ggml_mul_mat_f32_f32_wmma, ggml_bf16_f16_vector4) widened every weight to f32 and narrowed
// it to f16 in every token tile, which also flushed weights below 6.1e-5 into f16 subnormals.
// Sums are f32 over the full K.
//
// Tile: a workgroup of NW waves covers MT token rows x 16 * NF * NW weight rows (swiglu: 16 * NW output
// columns, each wave one gate and one up fragment). x is staged through LDS in K steps of 64 (double
// buffered, one barrier per step); each lane reads its weight row straight from global memory, one 16-value
// slice of the next step after it consumed the same slice of this one. Grid: x = row tiles, y = column tiles;
// group_m re-maps the order into groups of row tiles for large batches (as hrx_dense_prefill.hip).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

typedef __bf16   bf16x16 __attribute__((ext_vector_type(16)));
typedef float    float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x8 __attribute__((ext_vector_type(8)));

#define BF_KS     64   // K per step
#define BF_KS_PAD 8    // bf16 padding per LDS row

struct BfParams {
    uint32_t K, N, T, in_nb_t, out_nb_t, w_nb_n;  // w_nb_n: weight row stride in bf16 elements
    uint32_t group_m;
};

// f32 -> bf16, round to nearest even; a NaN stays a quiet NaN (GGML_FP32_TO_BF16).
static __device__ __forceinline__ uint32_t bf16_bits(float f) {
    const uint32_t u = __builtin_bit_cast(uint32_t, f);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (u >> 16) | 64u;
    }
    return (u + (0x7fffu + ((u >> 16) & 1u))) >> 16;
}

// The lo half of a two-plane bf16 value: bf16(v - hi), exact in f32; 0 when hi is inf or NaN (no inf - inf).
static __device__ __forceinline__ uint32_t bf16_lo_bits(float v, uint32_t hi_bits) {
    if ((hi_bits & 0x7f80u) == 0x7f80u) {
        return 0;
    }
    return bf16_bits(v - __builtin_bit_cast(float, hi_bits << 16));
}

template <int MT, int THREADS, int PER_THR>
static __device__ __forceinline__ void bf_load_stage(uint4 (&stage)[PER_THR], const uint16_t * __restrict__ x,
                                                     uint32_t m0, uint32_t s, uint32_t tid, const BfParams & p) {
    constexpr int CHUNKS = MT * (BF_KS / 8);
    #pragma unroll
    for (int q = 0; q < PER_THR; ++q) {
        const uint32_t c = tid + q * THREADS;
        if (CHUNKS % THREADS == 0 || c < CHUNKS) {
            const uint32_t r = c >> 3;
            const uint32_t m = m0 + r < p.T ? m0 + r : p.T - 1;
            stage[q]         = *(const uint4 *) (x + (size_t) m * p.in_nb_t + s * BF_KS + (c & 7) * 8);
        }
    }
}

template <int MT, int THREADS, int PER_THR>
static __device__ __forceinline__ void bf_store_stage(const uint4 (&stage)[PER_THR], uint16_t (*lds)[BF_KS + BF_KS_PAD],
                                                      uint32_t tid) {
    constexpr int CHUNKS = MT * (BF_KS / 8);
    #pragma unroll
    for (int q = 0; q < PER_THR; ++q) {
        const uint32_t c = tid + q * THREADS;
        if (CHUNKS % THREADS == 0 || c < CHUNKS) {
            *(uint4 *) &lds[c >> 3][(c & 7) * 8] = stage[q];
        }
    }
}

// The 16 bf16 weights of K slice kk of step s of a weight row (two 16-byte loads).
struct BfSlice {
    uint4 a, b;
};

static __device__ __forceinline__ BfSlice bf_fetch(const uint16_t * row, uint32_t s, uint32_t kk) {
    const uint16_t * q = row + (size_t) s * BF_KS + kk * 16;
    return { *(const uint4 *) q, *(const uint4 *) (q + 8) };
}

static __device__ __forceinline__ bf16x16 bf_frag(const BfSlice & v) {
    const u32x8 u = { v.a.x, v.a.y, v.a.z, v.a.w, v.b.x, v.b.y, v.b.z, v.b.w };
    return __builtin_bit_cast(bf16x16, u);
}

// gfx11 wave32 WMMA operand use (as hrx_dense_prefill.hip measured): the A row of lane l is token row l & 15,
// the B column of lane l is weight row l & 15 for both lane halves (lanes 16..31 feed the odd output rows),
// and the result lane holds column l & 15, rows 2e + (l >> 4).
// X2: x holds two bf16 planes, hi = bf16(v) and lo = bf16(v - hi) (lo plane T * in_nb_t elements after hi), and each
// product is hi * w + lo * w: about 16 significant activation bits instead of 8. The swiglu bf16 copy is written the
// same way (lo plane T * out_nb_t after hi).
template <int MT, int NW, int NF, bool SWIGLU, int PF, bool X2 = false>
static __device__ __forceinline__ void bf16_gemm(const uint16_t * __restrict__ x, const uint16_t * __restrict__ w,
                                                 const uint16_t * __restrict__ w_up, const float * bias,
                                                 const float * residual, float * out, uint16_t * out_bf16,
                                                 const BfParams & p) {
    constexpr int MF      = MT / 16;
    constexpr int NB      = SWIGLU ? 2 * NF : NF;   // weight fragments per wave (swiglu: NF gate, NF up)
    constexpr int NT      = 16 * NF * NW;           // output columns per workgroup
    constexpr int THREADS = 32 * NW;
    constexpr int CHUNKS  = MT * (BF_KS / 8);
    constexpr int PER_THR = (CHUNKS + THREADS - 1) / THREADS;
    static_assert(PF == 1 || PF == 2 || PF == 4, "weight look-ahead must divide the 4 slices of a step");
    constexpr int XP      = X2 ? 2 : 1;             // activation planes
    static_assert(!X2 || MT <= 64, "two planes double the LDS stage: 64-row tiles only");
    __shared__ uint16_t a_lds[2][XP][MT][BF_KS + BF_KS_PAD];
    const size_t x_plane = (size_t) p.T * p.in_nb_t;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31;
    const uint32_t wave = tid >> 5;
    uint32_t       tile_m = blockIdx.x, tile_n = blockIdx.y;
    {
        const uint32_t gx = (p.T + MT - 1) / MT;
        const uint32_t G  = p.group_m;
        if (G != 0 && G < gx) {
            const uint32_t gy  = (p.N + NT - 1) / NT;
            const uint32_t lin = tile_n * gx + tile_m;
            const uint32_t per = G * gy;
            const uint32_t g   = lin / per;
            const uint32_t r   = lin - g * per;
            const uint32_t gm  = gx - g * G < G ? gx - g * G : G;
            tile_m             = g * G + r % gm;
            tile_n             = r / gm;
        }
    }
    const uint32_t m0    = tile_m * MT;
    const uint32_t n0    = tile_n * NT;
    const uint32_t steps = p.K / BF_KS;
    const uint32_t col0  = n0 + wave * 16 * NF + (lane & 15);

    const uint16_t * wrow[NB];
    #pragma unroll
    for (int f = 0; f < NB; ++f) {
        const uint32_t blk = SWIGLU ? f % NF : f;
        const uint32_t n   = col0 + blk * 16;
        const uint32_t nn  = n < p.N ? n : p.N - 1;
        wrow[f]            = (SWIGLU && f >= NF ? w_up : w) + (size_t) nn * p.w_nb_n;
    }

    uint4  stage[XP][PER_THR];
    float8 acc[MF][NB];
    #pragma unroll
    for (int i = 0; i < MF; ++i) {
        #pragma unroll
        for (int f = 0; f < NB; ++f) {
            acc[i][f] = (float8) 0.0f;
        }
    }

    // ring of the next PF weight slices: slice g = 4 * s + kk sits in raw[kk % PF]
    BfSlice raw[PF][NB];
    #pragma unroll
    for (int kk = 0; kk < PF; ++kk) {
        #pragma unroll
        for (int f = 0; f < NB; ++f) {
            raw[kk][f] = bf_fetch(wrow[f], 0, kk);
        }
    }
    #pragma unroll
    for (int h = 0; h < XP; ++h) {
        bf_load_stage<MT, THREADS, PER_THR>(stage[h], x + h * x_plane, m0, 0, tid, p);
        bf_store_stage<MT, THREADS, PER_THR>(stage[h], a_lds[0][h], tid);
    }
    __syncthreads();

    for (uint32_t s = 0; s < steps; ++s) {
        const uint32_t buf = s & 1;
        const uint32_t sn  = s + 1 < steps ? s + 1 : s;  // the last step reloads itself (no branch)
        #pragma unroll
        for (int h = 0; h < XP; ++h) {
            bf_load_stage<MT, THREADS, PER_THR>(stage[h], x + h * x_plane, m0, sn, tid, p);
        }
        #pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            bf16x16 b[NB];
            #pragma unroll
            for (int f = 0; f < NB; ++f) {
                b[f] = bf_frag(raw[kk % PF][f]);
            }
            {
                // refill with slice g + PF (the last step reloads its own slices: no branch)
                const int      ka = (kk + PF) % 4;
                const uint32_t sa = kk + PF >= 4 ? sn : s;
                #pragma unroll
                for (int f = 0; f < NB; ++f) {
                    raw[kk % PF][f] = bf_fetch(wrow[f], sa, ka);
                }
            }
            #pragma unroll
            for (int i = 0; i < MF; ++i) {
                #pragma unroll
                for (int h = 0; h < XP; ++h) {
                    const bf16x16 a = *(const bf16x16 *) &a_lds[buf][h][i * 16 + (lane & 15)][16 * kk];
                    #pragma unroll
                    for (int f = 0; f < NB; ++f) {
                        acc[i][f] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b[f], acc[i][f]);
                    }
                }
            }
        }
        #pragma unroll
        for (int h = 0; h < XP; ++h) {
            bf_store_stage<MT, THREADS, PER_THR>(stage[h], a_lds[buf ^ 1][h], tid);
        }
        __syncthreads();
    }

    #pragma unroll
    for (int i = 0; i < MF; ++i) {
        #pragma unroll
        for (int e = 0; e < 8; ++e) {
            const uint32_t m = m0 + i * 16 + 2 * e + (lane >> 4);
            if (m >= p.T) {
                continue;
            }
            #pragma unroll
            for (int c = 0; c < NF; ++c) {
                const uint32_t n = col0 + c * 16;
                if (n >= p.N) {
                    continue;
                }
                const size_t o = (size_t) m * p.out_nb_t + n;
                if constexpr (SWIGLU) {
                    const float g = acc[i][c][e];
                    const float v = g / (1.0f + __expf(-g)) * acc[i][NF + c][e];
                    out[o]        = v;
                    const uint32_t hb = bf16_bits(v);
                    out_bf16[o]       = (uint16_t) hb;
                    if constexpr (X2) {
                        out_bf16[(size_t) p.T * p.out_nb_t + o] = (uint16_t) bf16_lo_bits(v, hb);
                    }
                } else {
                    float v = acc[i][c][e];
                    if (bias != nullptr) {
                        v += bias[n];
                    }
                    if (residual != nullptr) {
                        v += residual[o];
                    }
                    out[o] = v;
                }
            }
        }
    }
}

#define BF_ARGS uint32_t K, uint32_t N, uint32_t T, uint32_t in_nb_t, uint32_t out_nb_t, uint32_t w_nb_n

#define BF_MM_X(NAME, MT, NW, NF, PF, X2)                                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                         \
    HRX_SYM(NAME)(const uint16_t * __restrict__ x, const uint16_t * __restrict__ w, const float * bias,           \
                  const float * residual, float * out, BF_ARGS, uint32_t has_bias, uint32_t has_residual,         \
                  uint32_t group_m) {                                                                             \
        const BfParams p = { K, N, T, in_nb_t, out_nb_t, w_nb_n, group_m };                                       \
        bf16_gemm<MT, NW, NF, false, PF, X2>(x, w, nullptr, has_bias ? bias : nullptr, has_residual ? residual : nullptr, \
                                     out, nullptr, p);                                                            \
    }

#define BF_SWIGLU_X(NAME, MT, NW, NF, PF, X2)                                                                             \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                         \
    HRX_SYM(NAME)(const uint16_t * __restrict__ x, const uint16_t * __restrict__ w_gate,                          \
                  const uint16_t * __restrict__ w_up, float * __restrict__ out, uint16_t * __restrict__ out_bf16, \
                  BF_ARGS, uint32_t group_m) {                                                                    \
        const BfParams p = { K, N, T, in_nb_t, out_nb_t, w_nb_n, group_m };                                       \
        bf16_gemm<MT, NW, NF, true, PF, X2>(x, w_gate, w_up, nullptr, nullptr, out, out_bf16, p);                        \
    }

#define BF_MM(NAME, MT, NW, NF, PF) BF_MM_X(NAME, MT, NW, NF, PF, false)
#define BF_SWIGLU(NAME, MT, NW, NF, PF) BF_SWIGLU_X(NAME, MT, NW, NF, PF, false)

// <m rows>_<w waves>_<f column fragments per wave>; the last argument is the weight look-ahead in 16-value slices
BF_MM(hrx_bf16_mm_m128_w8_f2, 128, 8, 2, 1)
BF_MM(hrx_bf16_mm_m64_w4_f2, 64, 4, 2, 2)
BF_SWIGLU(hrx_bf16_swiglu_m128_w8_f1, 128, 8, 1, 1)
BF_SWIGLU(hrx_bf16_swiglu_m64_w8_f1, 64, 8, 1, 2)
// two-plane (hi + lo) activation: 64-row tiles only (LDS)
BF_MM_X(hrx_bf16x2_mm_m64_w4_f2, 64, 4, 2, 2, true)
BF_SWIGLU_X(hrx_bf16x2_swiglu_m64_w8_f1, 64, 8, 1, 2, true)

// x (f32, n elements) -> bf16 (round to nearest even), the matmuls' shared bf16 activation copy. Four elements
// per thread; any n.
extern "C" __global__ void __launch_bounds__(256) HRX_SYM(hrx_bf16_from_f32)(const float * __restrict__ x,
                                                                             uint16_t * __restrict__ y, uint32_t n) {
    const uint32_t i = (blockIdx.x * 256 + threadIdx.x) * 4;
    if (i + 4 <= n) {
        const float4 v = *(const float4 *) (x + i);
        *(uint2 *) (y + i) = make_uint2(bf16_bits(v.x) | (bf16_bits(v.y) << 16), bf16_bits(v.z) | (bf16_bits(v.w) << 16));
    } else {
        for (uint32_t k = i; k < n; ++k) {
            y[k] = (uint16_t) bf16_bits(x[k]);
        }
    }
}

// x (f32, n elements) -> two bf16 planes: y[i] = bf16(x), y[n + i] = bf16(x - hi), both round to nearest even.
extern "C" __global__ void __launch_bounds__(256) HRX_SYM(hrx_bf16x2_from_f32)(const float * __restrict__ x,
                                                                               uint16_t * __restrict__ y, uint32_t n) {
    const uint32_t i0 = (blockIdx.x * 256 + threadIdx.x) * 4;
    #pragma unroll
    for (uint32_t k = i0; k < i0 + 4; ++k) {
        if (k < n) {
            const float    v  = x[k];
            const uint32_t hb = bf16_bits(v);
            y[k]              = (uint16_t) hb;
            y[(size_t) n + k] = (uint16_t) bf16_lo_bits(v, hb);
        }
    }
}
