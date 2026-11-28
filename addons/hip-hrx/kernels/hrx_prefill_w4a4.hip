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

// W4A4 prompt-batch GEMMs for the HRX backend (gfx11 wave32): 4-bit weights AND 4-bit activations
// through v_wmma_i32_16x16x16_iu4, which runs at 2048 ops/WGP/cycle on this box against 1024 for
// the 16x16x16 f16 WMMA that kernels/hrx_prefill_gemm.hip uses - half the matrix time per K.
//
//   out[g][row][n] = sum_k W[g][n][k] * x[g][row][k]
//
// Activations arrive already quantized by hrx_w4a4_quantize_qs (a first dispatch over the same input,
// so the pass runs once per input instead of once per output tile):
//   qs[token][k/32]: 16 bytes of signed nibbles, element 2i in the low nibble of byte i and 2i+1 in
//                    the high one - the operand order v_wmma_i32_16x16x16_iu4 wants
//                    (A[i][k] in lane i, nibble 4*(k%8) of GPR k/8);
//   ds[token][k/32]: f32 dequantization scale of that block (amax/7, the quantizer's 7/amax).
// Weights are read in their GGUF Q4_0 layout (f16 d, 16 bytes of nibbles: byte j holds element j in
// the low nibble and element j+16 in the high one) and repacked into the same iu4 words. The codes
// are xor'd with 8 so that the instruction's signed reading of a nibble is code - 8.
//
// Numerics: one 32-wide K block is two iu4 WMMAs that accumulate into one i32 fragment; the block's
// scales (activation block scale, weight block d) are applied to that f32 result, per lane (each
// lane of the D fragment owns one output row). Every sum of >2 terms is f32. 4-bit activations are
// only safe on weights that are already Hadamard-rotated (engine tools/hadamard_q4_0.py, stamp
// onebit.hadamard_q4_0=32): llama.cpp inserts the matching rotation MUL_MAT for those files, so x
// arrives here in the rotated basis. Off unless GGML_HRX_HIP_W4A4=1; per model the KLD gate in
// notes/w4a4-prefill.md decides.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

typedef int      int2v  __attribute__((ext_vector_type(2)));
typedef int      int8v  __attribute__((ext_vector_type(8)));
typedef float    float8 __attribute__((ext_vector_type(8)));
typedef uint32_t u32x2  __attribute__((ext_vector_type(2)));
typedef uint16_t u16_u  __attribute__((aligned(1)));
typedef uint4    uint4_u __attribute__((aligned(1)));

#define QK4     32   // one iu4 WMMA pair: 2 x 16 K elements
#define KC      256  // K chunk staged in LDS per step
#define KC_PAD  16   // byte padding per LDS row
#define W4A4_QUANT_THREADS 128

// The launch parameters shared with the dispatch (names must match
// dispatch-hip-w4a4-prefill.cpp's launch_parameter_names()).
struct W4a4Params {
    uint32_t K;              // reduction size (multiple of 32)
    uint32_t N;              // weight rows (multiple of 16)
    uint32_t T;              // tokens (mmid: expert-table stride)
    uint32_t R;              // mmid: routes per token
    uint32_t in_route_count; // mmid: routes sharing one input row (1 here)
    uint32_t E;              // mmid: experts (expert table length)
    uint32_t in_nb_g;        // input element stride per group (unused: dense only)
    uint32_t in_nb_r;        // input element stride per route
    uint32_t in_nb_t;        // input element stride per token
    uint32_t out_nb_g;       // output element stride per group
    uint32_t out_nb_r;       // output element stride per route
    uint32_t out_nb_t;       // output element stride per token
    uint32_t w_nb_g;         // weight bytes per group
    uint32_t w_nb_n;         // weight bytes per row
};

// ---------------------------------------------------------------- activation quantizer -----------

// One thread per (token, 32-element block): x[token][block] -> signed-nibble payload + f32 scale.
// qs gets 16 bytes per block (element 2i low nibble, 2i+1 high nibble), ds one f32.
extern "C" __global__ void __launch_bounds__(W4A4_QUANT_THREADS)
HRX_SYM(hrx_w4a4_quantize_qs)(const float * __restrict__ x, uint8_t * __restrict__ qs, float * __restrict__ ds,
                     uint32_t T, uint32_t x_nb_t, uint32_t qs_nb_t, uint32_t ds_nb_t, uint32_t groups) {
    const uint32_t gidx = blockIdx.x * (uint32_t) W4A4_QUANT_THREADS + threadIdx.x;
    if (gidx >= T * groups) {
        return;
    }
    const uint32_t t = gidx / groups;
    const uint32_t g = gidx - t * groups;
    const float *  src = x + (size_t) t * x_nb_t + (size_t) g * QK4;

    float4 v[8];
    float  amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        v[i] = *(const float4 *) (src + 4 * i);
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[i].x), fabsf(v[i].y)), fmaxf(fabsf(v[i].z), fabsf(v[i].w))));
    }
    const float rscale = amax > 0.0f ? 7.0f / amax : 0.0f;

    uint32_t packed[4];
    #pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float * e = &v[2 * w].x;  // 8 values: element 8w .. 8w+7
        uint32_t      dword = 0;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int qv = (int) __builtin_rintf(e[i] * rscale);
            qv     = qv < -8 ? -8 : (qv > 7 ? 7 : qv);
            dword |= ((uint32_t) qv & 0xFu) << (4 * i);
        }
        packed[w] = dword;
    }
    *(uint4 *) (qs + (size_t) t * qs_nb_t + (size_t) g * 16) = *(const uint4 *) packed;
    ds[(size_t) t * ds_nb_t + g] = amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f;
}

// ---------------------------------------------------------------- weight blocks -------------------

// Two iu4 words per 16 K elements, and the block's f16 scale as f32.
struct WeightW4 {
    int2v q0;  // elements 0..15
    int2v q1;  // elements 16..31
    float d;
};

// four code bytes (one per element, in order) -> the two nibble pairs they pack into, in bits 0..15
static __device__ __forceinline__ uint32_t pack16(uint32_t v) {
    const uint32_t lo = v & 0x000F000Fu;  // elements 0 and 2
    const uint32_t hi = v & 0x0F000F00u;  // elements 1 and 3
    const uint32_t t  = lo | (hi >> 4);   // pairs in bytes 0 and 2
    return (t | (t >> 8)) & 0x0000FFFFu;  // byte 0 = e0 | e1 << 4, byte 1 = e2 | e3 << 4
}

static __device__ __forceinline__ uint32_t pack_pair(uint32_t a, uint32_t b) {
    return pack16(a) | (pack16(b) << 16);
}

// Q4_0 row block: { f16 d, uint8 qs[16] }, value = (nibble - 8) * d, byte j carries elements j and
// j + 16. codes are xor'd with 8 -> the signed nibble the iu4 WMMA reads is code - 8.
static __device__ __forceinline__ WeightW4 fetch_weight_block(const uint8_t * row, uint32_t kb) {
    const uint8_t * b = row + (size_t) kb * (QK4 / 2 + 2);
    WeightW4        r;
    r.d        = (float) *(const _Float16 *) b;
    const uint4 v = *(const uint4_u *) (b + 2);
    const uint32_t w[4] = { v.x, v.y, v.z, v.w };
    uint32_t       lo[4], hi[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        lo[i] = w[i] & 0x0F0F0F0Fu;
        hi[i] = (w[i] >> 4) & 0x0F0F0F0Fu;
    }
    r.q0[0] = pack_pair(lo[0], lo[1]) ^ 0x88888888u;
    r.q0[1] = pack_pair(lo[2], lo[3]) ^ 0x88888888u;
    r.q1[0] = pack_pair(hi[0], hi[1]) ^ 0x88888888u;
    r.q1[1] = pack_pair(hi[2], hi[3]) ^ 0x88888888u;
    return r;
}

// One 32-wide K block: two signed iu4 WMMAs into one i32 fragment (A: 16 rows from LDS, B: 16 weight
// rows in this lane's registers).
static __device__ __forceinline__ int8v iu4_block(const int2v a0, const int2v a1, const WeightW4 & w) {
    int8v c = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a0, true, w.q0, (int8v) 0, false);
    return __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(true, a1, true, w.q1, c, false);
}

// ---------------------------------------------------------------- the GEMM ------------------------

// MT rows x (16 * NF) * NW weight rows per workgroup; wave w owns the weight rows [16 * NF * w, ...).
// PF: fetch the next K block's weight bytes while the current one is in the WMMAs.
template <int MT, int NW, bool GATHER, bool SWIGLU, bool PF, int NF = 2, int KCT = KC>
static __device__ __forceinline__ void prefill_w4a4(const uint8_t * __restrict__ qs,
                                                    const float * __restrict__ ds,
                                                    const int32_t * __restrict__ table,
                                                    const uint8_t * __restrict__ w,
                                                    const uint8_t * __restrict__ w_up, float * out,
                                                    const W4a4Params & p, const float * bias = nullptr,
                                                    const float * residual = nullptr) {
    constexpr int MF      = MT / 16;                       // row fragments per wave
    constexpr int NT      = (SWIGLU ? 16 : 16 * NF) * NW;  // output columns per workgroup
    constexpr int THREADS = 32 * NW;
    constexpr int GROUPS  = KCT / QK4;
    static_assert(!SWIGLU || NF == 2, "swiglu pairs one gate and one up fragment");
    // Static bounds: one 32-wide K block is 16 payload bytes and the LDS rows are padded by
    // KC_PAD, so block b lives in [16b, 16b + 16) and the reads below never leave the row; the
    // scale array is one f32 per (row, 32-element block). Everything the kernel touches is sized
    // from MT/KCT/GROUPS, which are compile-time constants.
    static_assert(KCT % QK4 == 0, "K chunk is a whole number of 32-element blocks");
    static_assert(GROUPS * 16 <= KCT / 2, "staged payload fits the LDS row");
    static_assert(KCT / 2 + KC_PAD >= GROUPS * 16, "LDS row padding covers the last block");
    static_assert(MT % 16 == 0 && MF * 16 == MT, "row fragments are whole 16-row WMMA tiles");
    static_assert(16 * NF * NW <= 256, "column tile stays a whole number of 16-wide fragments");
    static_assert(MT * (KCT / 2 + KC_PAD) + GROUPS * 2 * (MT / 2) * 4 + 2 * MT * 4 <= 64 * 1024,
                  "workgroup LDS fits the 64 KiB per-workgroup budget");
    __shared__ uint8_t  a4_lds[MT][KCT / 2 + KC_PAD];
    __shared__ __attribute__((aligned(32))) float d_lds[GROUPS][2][MT / 2];  // [group][row & 1][row >> 1]: a lane reads 8 in a row
    __shared__ uint32_t row_tok[MT];               // token index in the quantized activation
    __shared__ uint32_t row_out[MT];               // output element offset, ~0u = no row

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31;
    const uint32_t wave = tid >> 5;
    const uint32_t g    = blockIdx.y;
    const uint32_t n0   = blockIdx.x * NT;
    const uint32_t qs_nb_t = p.K / 2;   // payload bytes per token
    const uint32_t ds_nb_t = p.K / 32;  // scale count per token

    uint32_t row_count;
    if constexpr (GATHER) {
        row_count = (uint32_t) table[g];
    } else {
        row_count = p.T;
    }
    const uint8_t * wg = w + (size_t) g * p.w_nb_g;
    uint32_t        wn[2];
    const uint8_t * wrow[2];
    #pragma unroll
    for (int j = 0; j < NF; ++j) {
        wn[j]   = SWIGLU ? n0 + wave * 16 + (lane & 15) : n0 + wave * 16 * NF + j * 16 + (lane & 15);
        const uint32_t nn = wn[j] < p.N ? wn[j] : p.N - 1;
        wrow[j] = (SWIGLU && j == 1 ? w_up + (size_t) g * p.w_nb_g : wg) + (size_t) nn * p.w_nb_n;
    }

    const uint32_t m_begin = GATHER ? 0 : blockIdx.z * MT;
    const uint32_t m_step  = GATHER ? MT : row_count;
    for (uint32_t m0 = m_begin; m0 < row_count; m0 += m_step) {
        __syncthreads();
        for (uint32_t r = tid; r < MT; r += THREADS) {
            const uint32_t m = m0 + r;
            uint32_t       tok = 0, out_off = ~0u;
            if (m < row_count) {
                if constexpr (GATHER) {
                    const uint32_t a  = (uint32_t) table[p.E + (size_t) g * p.T + m];
                    tok               = a / p.R;
                    const uint32_t rt = a - tok * p.R;
                    out_off           = tok * p.out_nb_t + rt * p.out_nb_r;
                } else {
                    tok     = m;
                    out_off = g * p.out_nb_g + m * p.out_nb_t;
                }
            }
            row_tok[r] = tok;
            row_out[r] = out_off;
        }

        float8 acc[MF][2];
        #pragma unroll
        for (int i = 0; i < MF; ++i) {
            acc[i][0] = (float8) 0.0f;
            acc[i][1] = (float8) 0.0f;
        }

        for (uint32_t k0 = 0; k0 < p.K; k0 += KCT) {
            const uint32_t kc     = p.K - k0 < KCT ? p.K - k0 : KCT;
            const uint32_t blocks = kc / QK4 < (uint32_t) GROUPS ? kc / QK4 : (uint32_t) GROUPS;
            const uint32_t kb0    = k0 / QK4;

            WeightW4 raw[2];
            #pragma unroll
            for (int j = 0; j < NF; ++j) {
                if constexpr (PF) {
                    raw[j] = fetch_weight_block(wrow[j], kb0);
                }
            }
            __syncthreads();
            // stage this chunk's quantized activations (16 bytes per block) and their scales
            for (uint32_t task = tid; task < MT * GROUPS; task += THREADS) {
                const uint32_t r = task / GROUPS;
                const uint32_t b = task - r * GROUPS;
                uint4          v = make_uint4(0u, 0u, 0u, 0u);
                if (b < blocks && row_out[r] != ~0u) {
                    v = *(const uint4_u *) (qs + (size_t) row_tok[r] * qs_nb_t + (size_t) (kb0 + b) * 16);
                }
                *(uint4 *) &a4_lds[r][b * 16] = v;
            }
            for (uint32_t task = tid; task < MT * GROUPS; task += THREADS) {
                const uint32_t r = task / GROUPS;
                const uint32_t b = task - r * GROUPS;
                float          s = 0.0f;
                if (b < blocks && row_out[r] != ~0u) {
                    s = ds[(size_t) row_tok[r] * ds_nb_t + kb0 + b];
                }
                d_lds[b][r & 1][r >> 1] = s;
            }
            __syncthreads();

            for (uint32_t b = 0; b < blocks; ++b) {
                WeightW4 wbs[2];
                #pragma unroll
                for (int j = 0; j < NF; ++j) {
                    if constexpr (PF) {
                        wbs[j] = raw[j];
                        if (b + 1 < blocks) {
                            raw[j] = fetch_weight_block(wrow[j], kb0 + b + 1);
                        }
                    } else {
                        wbs[j] = fetch_weight_block(wrow[j], kb0 + b);
                    }
                }
                #pragma unroll
                for (int i = 0; i < MF; ++i) {
                    if (m0 + i * 16 >= row_count) {
                        break;  // wave-uniform: the rest of the tile has no rows
                    }
                    const float8 dact = *(const float8 *) &d_lds[b][lane >> 4][i * 8];
                    const int2v  a0   = *(const int2v *) &a4_lds[i * 16 + (lane & 15)][16 * b];
                    const int2v  a1   = *(const int2v *) &a4_lds[i * 16 + (lane & 15)][16 * b + 8];
                    #pragma unroll
                    for (int j = 0; j < NF; ++j) {
                        const int8v  c = iu4_block(a0, a1, wbs[j]);
                        const float  s = wbs[j].d;
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            acc[i][j][e] += (dact[e] * s) * (float) c[e];
                        }
                    }
                }
            }
        }

        // result layout: lane holds column (lane & 15), rows 2e + (lane >> 4) of each fragment
        #pragma unroll
        for (int i = 0; i < MF; ++i) {
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t r   = i * 16 + 2 * e + (lane >> 4);
                const uint32_t off = row_out[r];
                if (SWIGLU && off != ~0u && wn[0] < p.N) {
                    const float gt = acc[i][0][e];
                    out[(size_t) off + wn[0]] = gt / (1.0f + __expf(-gt)) * acc[i][1][e];
                } else if (!SWIGLU && off != ~0u) {
                    #pragma unroll
                    for (int j = 0; j < NF; ++j) {
                        if (wn[j] < p.N) {
                            float v = acc[i][j][e];
                            if (bias != nullptr) {
                                v += bias[wn[j]];
                            }
                            if (residual != nullptr) {
                                v += residual[(size_t) off + wn[j]];
                            }
                            out[(size_t) off + wn[j]] = v;
                        }
                    }
                }
            }
        }
    }
}

#define HRX_W4A4_ARGS                                                                                          \
    uint32_t K, uint32_t N, uint32_t T, uint32_t R, uint32_t in_route_count, uint32_t E, uint32_t in_nb_g,     \
        uint32_t in_nb_r, uint32_t in_nb_t, uint32_t out_nb_g, uint32_t out_nb_r, uint32_t out_nb_t,           \
        uint32_t w_nb_g, uint32_t w_nb_n
#define HRX_W4A4_PARAMS \
    { K, N, T, R, in_route_count, E, in_nb_g, in_nb_r, in_nb_t, out_nb_g, out_nb_r, out_nb_t, w_nb_g, w_nb_n }

#define HRX_W4A4_MMID(NAME, MT, NW, PF)                                                                        \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    HRX_SYM(NAME)(const uint8_t * __restrict__ qact, const float * __restrict__ dact, const int32_t * __restrict__ table, \
         const uint8_t * __restrict__ w, float * __restrict__ out, HRX_W4A4_ARGS) {                            \
        const W4a4Params p = HRX_W4A4_PARAMS;                                                                  \
        prefill_w4a4<MT, NW, true, false, PF>(qact, dact, table, w, nullptr, out, p);                          \
    }

#define HRX_W4A4_MMID_SWIGLU(NAME, MT, NW, PF)                                                                 \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    HRX_SYM(NAME)(const uint8_t * __restrict__ qact, const float * __restrict__ dact, const int32_t * __restrict__ table, \
         const uint8_t * __restrict__ w_gate, const uint8_t * __restrict__ w_up, float * __restrict__ out,     \
         HRX_W4A4_ARGS) {                                                                                      \
        const W4a4Params p = HRX_W4A4_PARAMS;                                                                  \
        prefill_w4a4<MT, NW, true, true, PF>(qact, dact, table, w_gate, w_up, out, p);                         \
    }

#define HRX_W4A4_MM(NAME, MT, NW, PF)                                                                          \
    extern "C" __global__ void __launch_bounds__(32 * NW)                                                      \
    HRX_SYM(NAME)(const uint8_t * __restrict__ qact, const float * __restrict__ dact, const uint8_t * __restrict__ w,   \
         const float * bias, const float * residual, float * out, HRX_W4A4_ARGS, uint32_t has_bias,            \
         uint32_t has_residual) {                                                                              \
        const W4a4Params p = HRX_W4A4_PARAMS;                                                                  \
        prefill_w4a4<MT, NW, false, false, PF>(qact, dact, nullptr, w, nullptr, out, p,                        \
                                               has_bias ? bias : nullptr, has_residual ? residual : nullptr);   \
    }

// <kind>_q4_0_m<rows>_w<waves>: a workgroup covers 16 * NF * waves weight rows (16 * waves outputs
// for swiglu)
HRX_W4A4_MMID(hrx_prefill_w4a4_mmid_q4_0_m64_w4, 64, 4, true)
HRX_W4A4_MMID_SWIGLU(hrx_prefill_w4a4_mmid_swiglu_q4_0_m64_w4, 64, 4, true)
HRX_W4A4_MM(hrx_prefill_w4a4_mm_q4_0_m64_w4, 64, 4, true)
