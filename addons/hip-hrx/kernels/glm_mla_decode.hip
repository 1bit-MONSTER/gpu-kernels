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

// One-token absorbed-MLA attention (deepseek2 graph with attn_k_b / attn_v_b, e.g. GLM-4.7-Flash:
// 20 heads, kv_lora 512, nope 192, rope 64), three kernels:
//
//  glm_mla_prep_f32       Qcur[h] = concat(W_kb[h] . q_nope[h], rope(q_pe[h]))      (heads x 576 f32)
//                         cache[row] = f16(concat(rmsnorm(kv[0:512]) * w, rope(kv[512:576])))
//  glm_mla_attn_partial   split-K flash attention of the 20 query heads against the shared
//                         576-wide f16 K rows (V = the first 512 columns of the same rows);
//                         per chunk: unnormalised O[h][512], running max m[h] and sum l[h]
//  glm_mla_vb_combine     merges the chunks of one head, o = sum_c e^(m_c-M) O_c / sum_c e^(m_c-M) l_c,
//                         then out[h][r] = W_vb[h][r] . o (or writes o itself without W_vb)
//
// Q8_0 weights are native GGUF (34-byte blocks); a 64-value block pair is 68 bytes = 17 dwords,
// 4-byte aligned whenever the row is (the rows here are 3 and 8 pairs long).
// gfx11 wave32 WMMA layout (v_wmma_f32_16x16x16_f16): A row = lane & 15 with 16 k values,
// B column = lane & 15 with 16 k values, C element e = row 2e + (lane >> 4), column lane & 15.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float    float8 __attribute__((ext_vector_type(8)));

#ifdef GLM_MLA_PROF
__device__ unsigned long long glm_prof[16];
#define GLM_PROF(n) do { if (threadIdx.x == 0 && blockIdx.x == 0) glm_prof[n] = wall_clock64(); } while (0)
#else
#define GLM_PROF(n) do { } while (0)
#endif

namespace {

constexpr uint32_t kPairWords = 17;
constexpr uint32_t kNope      = 192;  // q_nope / W_kb columns
constexpr uint32_t kLora      = 512;  // kv_lora rank = W_kb rows = V width
constexpr uint32_t kRope      = 64;   // rope dims
constexpr uint32_t kQk        = kLora + kRope;  // 576
constexpr uint32_t kVbRows    = 256;  // W_vb rows per head
constexpr uint32_t kMaxHeads  = 32;

__device__ inline float as_f(uint32_t bits) {
    return __builtin_bit_cast(float, bits);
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

// dot of one 68-byte Q8_0 block pair (in LDS) with 64 activations (in LDS)
__device__ inline float pair_dot_lds(const uint32_t * w, const float * x) {
    const uint32_t w0 = w[0];
    const uint32_t w8 = w[8];
    float          se = byte_f(w0, 2) * x[0] + byte_f(w0, 3) * x[1];
#pragma unroll
    for (int i = 1; i < 8; ++i) {
        const uint32_t wi = w[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            se += byte_f(wi, b) * x[4 * i - 2 + b];
        }
    }
    se += byte_f(w8, 0) * x[30] + byte_f(w8, 1) * x[31];
    float so = 0.0f;
#pragma unroll
    for (int i = 9; i < 17; ++i) {
        const uint32_t wi = w[i];
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            so += byte_f(wi, b) * x[32 + 4 * (i - 9) + b];
        }
    }
    return half_lo(w0) * se + half_hi(w8) * so;
}

__device__ inline float wave_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, 32);
    }
    return v;
}

__device__ inline float wave_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor(v, o, 32));
    }
    return v;
}

// ggml rope on one pair: (x0, x1) -> (x0 c - x1 s, x0 s + x1 c), c/s = cos/sin(pos * freq) * mscale
__device__ inline void rope_pair(float x0, float x1, float pos, float freq, float mscale, float & y0, float & y1) {
    float s, c;
    sincosf(pos * freq, &s, &c);
    c *= mscale;
    s *= mscale;
    y0 = x0 * c - x1 * s;
    y1 = x0 * s + x1 * c;
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// glm_mla_prep_f32. Grid: heads * (kLora / 64) absorb workgroups + 1 rope / K-row workgroup.
//   q       f32, head h: q_nope at q[h * q_head_stride + 0..191], q_pe at q[h * q_head_stride + 192..255]
//   kv      f32 [576]: kv_cmpr (512) then k_pe (64)
//   w_kb    Q8_0 [heads][512 rows][192]
//   kv_norm f32 [512]; positions i32 [1]; freq f32 [32] (per rope pair); row_index i64 [1]
//   qcur    f32 [heads][576] out; cache f16 [cache_rows][576] (row row_index written)
// flags bit 0: NEOX rope (pairs i, i + 32), else NORMAL (pairs 2i, 2i + 1)
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_mla_prep_f32)(const float * __restrict__ q, const float * __restrict__ kv, const uint32_t * __restrict__ w_kb,
                 const float * __restrict__ kv_norm, const int32_t * __restrict__ positions,
                 const float * __restrict__ freq, const int64_t * __restrict__ row_index, float * __restrict__ qcur,
                 _Float16 * __restrict__ cache, uint32_t heads, uint32_t q_head_stride, uint32_t eps_bits,
                 uint32_t mscale_bits, uint32_t cache_rows, uint32_t flags) {
    constexpr uint32_t kRowsPerGroup = 64;
    constexpr uint32_t kRowWords     = 3 * kPairWords;  // 192 values = 3 block pairs
    constexpr uint32_t kGroupWords   = kRowsPerGroup * kRowWords;
    __shared__ uint32_t stage[kGroupWords];
    __shared__ float    xs[3 * 65];
    __shared__ float    part[3 * kRowsPerGroup];

    const uint32_t tid          = threadIdx.x;
    const uint32_t absorb_count = heads * (kLora / kRowsPerGroup);
    if (blockIdx.x < absorb_count) {
        const uint32_t h  = blockIdx.x / (kLora / kRowsPerGroup);
        const uint32_t r0 = (blockIdx.x % (kLora / kRowsPerGroup)) * kRowsPerGroup;
        const uint32_t * src = w_kb + (static_cast<size_t>(h) * kLora + r0) * kRowWords;
        for (uint32_t i = tid; i < kGroupWords; i += 256u) {
            stage[i] = src[i];
        }
        if (tid < kNope) {
            xs[(tid / 64u) * 65u + (tid % 64u)] = q[static_cast<size_t>(h) * q_head_stride + tid];
        }
        __syncthreads();
        if (tid < 3u * kRowsPerGroup) {
            const uint32_t pair = tid % 3u;
            part[tid]           = pair_dot_lds(stage + tid * kPairWords, xs + pair * 65u);
        }
        __syncthreads();
        if (tid < kRowsPerGroup) {
            const float s = part[3 * tid] + part[3 * tid + 1] + part[3 * tid + 2];
            qcur[static_cast<size_t>(h) * kQk + r0 + tid] = s;
        }
        return;
    }

    // rope of q_pe for every head, then the K row: rmsnorm(kv_cmpr) * w, rope(k_pe)
    const float    pos    = static_cast<float>(positions[0]);
    const float    mscale = as_f(mscale_bits);
    const bool     neox   = (flags & 1u) != 0;
    const uint32_t half   = kRope / 2;
    for (uint32_t t = tid; t < heads * half; t += 256u) {
        const uint32_t h  = t / half;
        const uint32_t i  = t % half;
        const float *  pe = q + static_cast<size_t>(h) * q_head_stride + kNope;
        const uint32_t i0 = neox ? i : 2 * i;
        const uint32_t i1 = neox ? i + half : 2 * i + 1;
        float          y0, y1;
        rope_pair(pe[i0], pe[i1], pos, freq[i], mscale, y0, y1);
        qcur[static_cast<size_t>(h) * kQk + kLora + i0] = y0;
        qcur[static_cast<size_t>(h) * kQk + kLora + i1] = y1;
    }

    const int64_t row = row_index[0];
    if (row < 0 || row >= static_cast<int64_t>(cache_rows)) {
        return;
    }
    _Float16 * dst = cache + static_cast<size_t>(row) * kQk;
    // rmsnorm over 512 values, 2 per thread
    const float a  = kv[tid];
    const float b  = kv[tid + 256u];
    float       ss = wave_sum(a * a + b * b);
    __shared__ float red[8];
    if ((tid & 31u) == 0) {
        red[tid >> 5] = ss;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        total += red[w];
    }
    const float scale = 1.0f / sqrtf(total / static_cast<float>(kLora) + as_f(eps_bits));
    dst[tid]         = static_cast<_Float16>(a * scale * kv_norm[tid]);
    dst[tid + 256u]  = static_cast<_Float16>(b * scale * kv_norm[tid + 256u]);
    if (tid < half) {
        const float *  pe = kv + kLora;
        const uint32_t i0 = neox ? tid : 2 * tid;
        const uint32_t i1 = neox ? tid + half : 2 * tid + 1;
        float          y0, y1;
        rope_pair(pe[i0], pe[i1], pos, freq[tid], mscale, y0, y1);
        dst[kLora + i0] = static_cast<_Float16>(y0);
        dst[kLora + i1] = static_cast<_Float16>(y1);
    }
}


// ---------------------------------------------------------------------------------------------
// glm_mla_attn_partial_f32. Grid: chunk_count workgroups of 256 threads (8 waves); chunk c owns
// key tiles [c * tiles_per_chunk, (c + 1) * tiles_per_chunk) of 32 keys.
//   qcur f32 [heads][576]; key f16 rows of 576 (row stride key_stride halves); mask f16 [key_count]
//   part_o f32 [chunk][heads][512] (unnormalised), part_ml f32 [chunk][heads][2] = (max, sum)
// Keys whose mask is -inf are skipped (a fully masked 32-key tile costs one mask read).
namespace {
constexpr uint32_t kTile    = 32;
constexpr uint32_t kRowPad  = kQk + 8;  // LDS row stride in halves
constexpr uint32_t kQHeads  = 20;       // query rows kept in LDS (heads <= 20)
constexpr uint32_t kSp      = kTile + 1;  // score row stride (floats)

// 16 halves from a 16-byte aligned LDS address
__device__ inline half16 load_half16(const _Float16 * p) {
    const uint4 lo = *reinterpret_cast<const uint4 *>(p);
    const uint4 hi = *reinterpret_cast<const uint4 *>(p + 8);
    struct {
        uint4 a, b;
    } raw = { lo, hi };
    return __builtin_bit_cast(half16, raw);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_mla_attn_partial_f32)(const float * __restrict__ qcur, const _Float16 * __restrict__ key,
                         const _Float16 * __restrict__ mask, float * __restrict__ part_o,
                         float * __restrict__ part_ml, uint32_t heads, uint32_t key_count, uint32_t key_stride,
                         uint32_t tiles_per_chunk, uint32_t scale_bits) {
    __shared__ _Float16 qs[kQHeads * kRowPad];
    __shared__ _Float16 ks[kTile * kRowPad];
    __shared__ float    sp[32 * kSp];  // scores, then probabilities, rows = heads (32 padded)
    __shared__ float    m_run[32];
    __shared__ float    l_run[32];
    __shared__ float    alpha[32];

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t chunk = blockIdx.x;
    const float    scale = as_f(scale_bits);
    GLM_PROF(0);

    GLM_PROF(1);
    if (tid < 32u) {
        m_run[tid] = -INFINITY;
        l_run[tid] = 0.0f;
    }

    // PV accumulators: wave owns dv columns [64 wave, 64 wave + 64): 4 n-tiles x 2 m-tiles
    float8 acc[2][4];
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            acc[mt][nt] = (float8) 0.0f;
        }
    }

    const uint32_t tile_begin = chunk * tiles_per_chunk;
    const uint32_t tile_count = (key_count + kTile - 1) / kTile;
    const uint32_t tile_end   = min(tile_begin + tiles_per_chunk, tile_count);
    bool           q_ready    = false;
    for (uint32_t tile = tile_begin; tile < tile_end; ++tile) {
        const uint32_t k0 = tile * kTile;
        // skip a tile whose 32 mask values are all -inf (uniform: every wave reads the same values)
        const uint32_t kk   = k0 + lane;
        const float    mval = kk < key_count ? static_cast<float>(mask[kk]) : -INFINITY;
        if (__builtin_amdgcn_ballot_w32(mval != -INFINITY) == 0) {
            continue;
        }
        // stage 32 key rows (576 halves = 72 x 16 bytes each): loads first, stores after the barrier
        constexpr uint32_t kKPerThread = kTile * (kQk / 8) / 256;  // 9
        uint4              kv[kKPerThread];
#pragma unroll
        for (uint32_t j = 0; j < kKPerThread; ++j) {
            const uint32_t i  = tid + j * 256u;
            const uint32_t r  = i / (kQk / 8);
            const uint32_t c  = (i % (kQk / 8)) * 8;
            const uint32_t kr = k0 + r;
            kv[j]             = uint4{ 0u, 0u, 0u, 0u };
            if (kr < key_count) {
                kv[j] = *reinterpret_cast<const uint4 *>(key + static_cast<size_t>(kr) * key_stride + c);
            }
        }
        if (!q_ready) {  // the Q staging overlaps the first tile's key loads
        {  // Q f32 -> f16 rows in LDS; all loads issued before the stores
            constexpr uint32_t kPerThread = (kQHeads * kQk / 4 + 255) / 256;  // float4 per thread
            const uint32_t     n4         = heads * kQk / 4;
            const float4 *     q4         = reinterpret_cast<const float4 *>(qcur);
            float4             v[kPerThread];
    #pragma unroll
            for (uint32_t j = 0; j < kPerThread; ++j) {
                const uint32_t i = tid + j * 256u;
                v[j]             = i < n4 ? q4[i] : float4{ 0.0f, 0.0f, 0.0f, 0.0f };
            }
    #pragma unroll
            for (uint32_t j = 0; j < kPerThread; ++j) {
                const uint32_t i = tid + j * 256u;
                if (i < n4) {
                    const uint32_t h = (4u * i) / kQk;
                    const uint32_t c = (4u * i) % kQk;
                    _Float16 *     d = qs + h * kRowPad + c;
                    d[0]             = static_cast<_Float16>(v[j].x);
                    d[1]             = static_cast<_Float16>(v[j].y);
                    d[2]             = static_cast<_Float16>(v[j].z);
                    d[3]             = static_cast<_Float16>(v[j].w);
                }
            }
        }
            q_ready = true;
        }
        __syncthreads();  // previous tile's readers of ks / sp are done
        // masked keys are stored as zero: P = 0 for them, but the PV WMMA result was measured to
        // change (~1e-6) with their V values, which made decode depend on stale cache rows
#pragma unroll
        for (uint32_t j = 0; j < kKPerThread; ++j) {
            const uint32_t i = tid + j * 256u;
            const uint32_t r = i / (kQk / 8);
            const uint32_t c = (i % (kQk / 8)) * 8;
            const float    mr = __shfl(mval, static_cast<int>(r), 32);  // lane r holds key k0 + r
            *reinterpret_cast<uint4 *>(ks + r * kRowPad + c) = mr == -INFINITY ? uint4{ 0u, 0u, 0u, 0u } : kv[j];
        }
        for (uint32_t i = tid; i < 32u * kSp; i += 256u) {
            sp[i] = 0.0f;
        }
        __syncthreads();
        GLM_PROF(2);

        // S = Q K^T: wave -> (m-tile, n-tile, k-half), 18 k-steps each, halves summed in LDS
        {
            const uint32_t mt    = wave & 1u;
            const uint32_t nt    = (wave >> 1) & 1u;
            const uint32_t khalf = wave >> 2;
            const uint32_t arow  = mt * 16u + (lane & 15u);
            const uint32_t bcol  = nt * 16u + (lane & 15u);
            float8         s     = (float8) 0.0f;
#pragma unroll 6
            for (uint32_t step = 0; step < 18; ++step) {
                const uint32_t kc = (khalf * 18u + step) * 16u;
                half16         a  = (half16) (_Float16) 0.0f;
                if (arow < heads) {
                    a = load_half16(qs + arow * kRowPad + kc);
                }
                const half16 b = load_half16(ks + bcol * kRowPad + kc);
                s              = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, s);
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t row = mt * 16u + 2u * e + (lane >> 4);
                atomicAdd(&sp[row * kSp + bcol], s[e]);
            }
        }
        __syncthreads();
        GLM_PROF(3);

        // online softmax per head row: wave handles rows wave, wave + 8, wave + 16; lane = key
        for (uint32_t row = wave; row < heads; row += 8u) {
            const float sc    = mval == -INFINITY ? -INFINITY : sp[row * kSp + lane] * scale + mval;
            const float tmax  = wave_max(sc);
            const float m_old = m_run[row];
            const float m_new = fmaxf(m_old, tmax);
            const float p     = sc == -INFINITY ? 0.0f : __expf(sc - m_new);
            const float psum  = wave_sum(p);
            sp[row * kSp + lane] = p;
            if (lane == 0) {
                const float a = m_old == -INFINITY ? 0.0f : __expf(m_old - m_new);
                alpha[row]    = a;
                l_run[row]    = l_run[row] * a + psum;
                m_run[row]    = m_new;
            }
        }
        __syncthreads();
        GLM_PROF(4);

        // O = alpha O + P V
#pragma unroll
        for (int mt = 0; mt < 2; ++mt) {
            float a8[8];
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t row = mt * 16u + 2u * e + (lane >> 4);
                a8[e]              = row < heads ? alpha[row] : 0.0f;
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    acc[mt][nt][e] *= a8[e];
                }
            }
        }
#pragma unroll
        for (uint32_t ks_step = 0; ks_step < kTile / 16; ++ks_step) {
            half16 pa[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint32_t row = mt * 16u + (lane & 15u);
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    pa[mt][j] = static_cast<_Float16>(sp[row * kSp + ks_step * 16u + j]);
                }
            }
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint32_t col = wave * 64u + nt * 16u + (lane & 15u);
                half16         vb;
#pragma unroll
                for (int j = 0; j < 16; ++j) {
                    vb[j] = ks[(ks_step * 16u + j) * kRowPad + col];
                }
#pragma unroll
                for (int mt = 0; mt < 2; ++mt) {
                    acc[mt][nt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa[mt], vb, acc[mt][nt]);
                }
            }
        }
    }
    __syncthreads();
    GLM_PROF(5);

    float * o = part_o + static_cast<size_t>(chunk) * heads * kLora;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const uint32_t col = wave * 64u + nt * 16u + (lane & 15u);
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const uint32_t row = mt * 16u + 2u * e + (lane >> 4);
                if (row < heads) {
                    o[row * kLora + col] = acc[mt][nt][e];
                }
            }
        }
    }
    if (tid < heads) {
        part_ml[(static_cast<size_t>(chunk) * heads + tid) * 2]     = m_run[tid];
        part_ml[(static_cast<size_t>(chunk) * heads + tid) * 2 + 1] = l_run[tid];
    }
    GLM_PROF(6);
}

// ---------------------------------------------------------------------------------------------
// glm_mla_vb_combine_f32. Grid: heads * (256 / 32) workgroups with W_vb (flags bit 0), else heads.
//   out f32: with W_vb, out[h * 256 + r] = W_vb[h][r] . o_h; without, out[h * 512 + d] = o_h[d]
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_mla_vb_combine_f32)(const float * __restrict__ part_o, const float * __restrict__ part_ml,
                       const uint32_t * __restrict__ w_vb, float * __restrict__ out, uint32_t heads,
                       uint32_t chunk_count, uint32_t flags) {
    constexpr uint32_t kRowsPerGroup = 32;
    constexpr uint32_t kRowWords     = 8 * kPairWords;  // 512 values = 8 block pairs
    constexpr uint32_t kGroupWords   = kRowsPerGroup * kRowWords;
    __shared__ uint32_t stage[kGroupWords];
    __shared__ float    xs[8 * 65];
    __shared__ float    wc[64];

    const uint32_t tid    = threadIdx.x;
    const bool     use_vb = (flags & 1u) != 0;
    const uint32_t groups = use_vb ? kVbRows / kRowsPerGroup : 1u;
    const uint32_t h      = blockIdx.x / groups;
    const uint32_t r0     = (blockIdx.x % groups) * kRowsPerGroup;
    GLM_PROF(8);

    // weight rows into registers first (kGroupWords = 17 * 256): the loads overlap the merge below
    uint32_t wreg[kPairWords];
    if (use_vb) {
        const uint32_t * src = w_vb + (static_cast<size_t>(h) * kVbRows + r0) * kRowWords;
#pragma unroll
        for (uint32_t j = 0; j < kPairWords; ++j) {
            wreg[j] = src[j * 256u + tid];
        }
    }

    // partial outputs of up to 8 chunks for this thread's two values, issued with the weights
    constexpr uint32_t kPre = 8;
    float              pre[2][kPre];
#pragma unroll
    for (uint32_t c = 0; c < kPre; ++c) {
#pragma unroll
        for (uint32_t i = 0; i < 2; ++i) {
            pre[i][c] = c < chunk_count ? part_o[(static_cast<size_t>(c) * heads + h) * kLora + tid + 256u * i] : 0.0f;
        }
    }

    // chunk weights e^(m_c - M) and the denominator (chunk_count <= 64)
    __shared__ float ml[2 * 64];
    if (tid < 2u * chunk_count) {
        ml[tid] = part_ml[(static_cast<size_t>(tid >> 1) * heads + h) * 2 + (tid & 1u)];
    }
    __syncthreads();
    float m_max = -INFINITY;
    for (uint32_t c = 0; c < chunk_count; ++c) {
        m_max = fmaxf(m_max, ml[2 * c]);
    }
    float denom = 0.0f;
    for (uint32_t c = 0; c < chunk_count; ++c) {
        const float m = ml[2 * c];
        const float w = m == -INFINITY ? 0.0f : __expf(m - m_max);
        if (tid == 0) {
            wc[c] = w;
        }
        denom += w * ml[2 * c + 1];
    }
    __syncthreads();
    const float inv = denom > 0.0f ? 1.0f / denom : 0.0f;
#pragma unroll
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t d = tid + 256u * i;
        float          s = 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < kPre; ++c) {
            s += c < chunk_count ? wc[c] * pre[i][c] : 0.0f;
        }
        for (uint32_t c = kPre; c < chunk_count; ++c) {
            s += wc[c] * part_o[(static_cast<size_t>(c) * heads + h) * kLora + d];
        }
        s *= inv;
        if (use_vb) {
            xs[(d / 64u) * 65u + (d % 64u)] = s;
        } else {
            out[static_cast<size_t>(h) * kLora + d] = s;
        }
    }
    if (!use_vb) {
        return;
    }
#pragma unroll
    for (uint32_t j = 0; j < kPairWords; ++j) {
        stage[j * 256u + tid] = wreg[j];
    }
    __syncthreads();
    GLM_PROF(9);
    const uint32_t row  = tid / 8u;
    const uint32_t pair = tid % 8u;
    float          v    = pair_dot_lds(stage + tid * kPairWords, xs + pair * 65u);
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    if (pair == 0) {
        out[static_cast<size_t>(h) * kVbRows + r0 + row] = v;
    }
    GLM_PROF(10);
}

// ---------------------------------------------------------------------------------------------
// glm_mla_qkv_a_q8: the two projections of the attention input in one dispatch, with the
// block_q8_1_x4 activation (k = 2048; per 128 values: halves d0 s0 .. d3 s3, then 128 int8):
//   qa  = W_qa  . x   (GGUF Q4_K, qa_rows rows)   workgroups [0, qa_groups): 16 rows, 2 per wave
//   kva = W_kva . x   (GGUF Q8_0, kv_rows rows)   workgroups [qa_groups, ...): 8 rows, 1 per wave
// Q4_K: a lane takes two 16-byte code chunks per row (chunk c = lane + 32 i: block c / 8,
// p = (c % 8) / 2, half h = c % 2). Q8_0: a lane takes one 68-byte block pair. int8 v_dot4.
namespace {
constexpr uint32_t kQkvK       = 2048;
constexpr uint32_t kQkvActSize = kQkvK / 128u * 144u;

__device__ inline int dot_ss4(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, static_cast<int>(a), true, static_cast<int>(b), c, false);
}

__device__ inline int dot_us4(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(false, static_cast<int>(a), true, static_cast<int>(b), c, false);
}

struct Q4kChunk {
    uint4    codes;
    uint32_t hdr[4];
};

__device__ inline void q4k_chunk_load(const uint8_t * row, uint32_t c, Q4kChunk & k) {
    const uint8_t *  blk = row + (c >> 3) * 144u;
    const uint32_t * h   = reinterpret_cast<const uint32_t *>(blk);
    k.hdr[0] = h[0];
    k.hdr[1] = h[1];
    k.hdr[2] = h[2];
    k.hdr[3] = h[3];
    k.codes  = *reinterpret_cast<const uint4 *>(blk + 16u + 16u * (c & 7u));
}

__device__ inline float q4k_chunk_dot(const Q4kChunk & k, uint32_t c, const uint8_t * act) {
    const uint32_t b = c >> 3, cc = c & 7u, p = cc >> 1, h = cc & 1u;
    const uint32_t s0 = k.hdr[1], s1 = k.hdr[2], s2 = k.hdr[3];
    const uint8_t  sb[12] = { uint8_t(s0), uint8_t(s0 >> 8), uint8_t(s0 >> 16), uint8_t(s0 >> 24),
                              uint8_t(s1), uint8_t(s1 >> 8), uint8_t(s1 >> 16), uint8_t(s1 >> 24),
                              uint8_t(s2), uint8_t(s2 >> 8), uint8_t(s2 >> 16), uint8_t(s2 >> 24) };
    float sc[2], mn[2];
#pragma unroll
    for (int t = 0; t < 2; ++t) {
        const uint32_t j = 2u * p + t;
        uint32_t       s, m;
        if (j < 4u) {
            s = sb[j] & 63u;
            m = sb[j + 4] & 63u;
        } else {
            s = (sb[j + 4] & 0xFu) | ((sb[j - 4] >> 6) << 4);
            m = (sb[j + 4] >> 4) | ((sb[j] >> 6) << 4);
        }
        sc[t] = static_cast<float>(s);
        mn[t] = static_cast<float>(m);
    }
    const uint32_t   sub = (2u * p) & 3u;
    const uint8_t *  g   = act + (2u * b + (p >> 1)) * 144u;
    const uint32_t   dsl = reinterpret_cast<const uint32_t *>(g)[sub];
    const uint32_t   dsh = reinterpret_cast<const uint32_t *>(g)[sub + 1u];
    const uint32_t * alo = reinterpret_cast<const uint32_t *>(g + 16u + sub * 32u + 16u * h);
    const uint32_t * ahi = alo + 8;
    const uint32_t   w[4] = { k.codes.x, k.codes.y, k.codes.z, k.codes.w };
    int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        dl = dot_us4(w[i] & 0x0F0F0F0Fu, alo[i], dl);
        dh = dot_us4((w[i] >> 4) & 0x0F0F0F0Fu, ahi[i], dh);
        sl = dot_us4(0x01010101u, alo[i], sl);
        sh = dot_us4(0x01010101u, ahi[i], sh);
    }
    const float d = half_lo(k.hdr[0]), dmin = half_hi(k.hdr[0]);
    const float d8l = half_lo(dsl), d8h = half_lo(dsh);
    return d * (sc[0] * d8l * static_cast<float>(dl) + sc[1] * d8h * static_cast<float>(dh)) -
           dmin * (mn[0] * d8l * static_cast<float>(sl) + mn[1] * d8h * static_cast<float>(sh));
}

// one Q8_0 block pair (17 dwords: w0 = d_e | q_e[0..1], w1..w7 = q_e[2..29], w8 = q_e[30..31] | d_o,
// w9..w16 = q_o) against activation blocks 2 pair and 2 pair + 1
__device__ inline float q8_pair_dot_q8(const uint32_t (&w)[kPairWords], uint32_t pair, const uint8_t * act) {
    const uint32_t   be = 2u * pair, bo = be + 1u;
    const uint8_t *  g  = act + (be >> 2) * 144u;  // both blocks in the same 128-value group
    const uint32_t   se = be & 3u, so = bo & 3u;
    const uint32_t * ae = reinterpret_cast<const uint32_t *>(g + 16u + se * 32u);
    const uint32_t * ao = reinterpret_cast<const uint32_t *>(g + 16u + so * 32u);
    int ie = 0, io = 0;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        ie = dot_ss4(__builtin_amdgcn_alignbyte(w[i + 1], w[i], 2), ae[i], ie);
        io = dot_ss4(w[9 + i], ao[i], io);
    }
    const float de = half_lo(w[0]) * half_lo(reinterpret_cast<const uint32_t *>(g)[se]);
    const float d_o = half_hi(w[8]) * half_lo(reinterpret_cast<const uint32_t *>(g)[so]);
    return de * static_cast<float>(ie) + d_o * static_cast<float>(io);
}
}  // namespace

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_mla_qkv_a_q8)(const uint8_t * __restrict__ act_q8, const uint8_t * __restrict__ w_qa,
                 const uint32_t * __restrict__ w_kva, const float * __restrict__ w_qn, uint32_t * __restrict__ counter,
                 float * __restrict__ qa, float * __restrict__ kva, float * __restrict__ qn,
                 uint8_t * __restrict__ qn_q8, uint32_t qa_rows, uint32_t kv_rows, uint32_t qa_groups,
                 uint32_t eps_bits, uint32_t flags) {
    __shared__ uint4 act4[kQkvActSize / 16u];
    __shared__ uint32_t is_last;
    __shared__ float    red[8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const bool     is_q = blockIdx.x < qa_groups;
    // weights first
    Q4kChunk q[2][2];
    uint32_t w8[kPairWords];
    uint32_t r0;
    if (is_q) {
        r0 = blockIdx.x * 16u + wave * 2u;
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            const uint8_t * row = w_qa + static_cast<size_t>(min(r0 + rr, qa_rows - 1u)) * (kQkvK / 256u) * 144u;
#pragma unroll
            for (int i = 0; i < 2; ++i) {
                q4k_chunk_load(row, lane + 32u * i, q[rr][i]);
            }
        }
    } else {
        r0 = (blockIdx.x - qa_groups) * 8u + wave;
        const uint32_t * row = w_kva + static_cast<size_t>(min(r0, kv_rows - 1u)) * (kQkvK / 64u) * kPairWords;
#pragma unroll
        for (uint32_t j = 0; j < kPairWords; ++j) {
            w8[j] = row[lane * kPairWords + j];
        }
    }
    for (uint32_t i = tid; i < kQkvActSize / 16u; i += 256u) {
        act4[i] = reinterpret_cast<const uint4 *>(act_q8)[i];
    }
    __syncthreads();
    const uint8_t * act = reinterpret_cast<const uint8_t *>(act4);
    if (is_q) {
#pragma unroll
        for (int rr = 0; rr < 2; ++rr) {
            float v = q4k_chunk_dot(q[rr][0], lane, act) + q4k_chunk_dot(q[rr][1], lane + 32u, act);
            v       = wave_sum(v);
            if (lane == 0 && r0 + rr < qa_rows) {
                qa[r0 + rr] = v;
            }
        }
    } else {
        const float v = wave_sum(q8_pair_dot_q8(w8, lane, act));
        if (lane == 0 && r0 < kv_rows) {
            kva[r0] = v;
        }
    }
    if ((flags & 1u) == 0) {
        return;
    }
    // flags bit 0: the last workgroup to finish also writes qn = rmsnorm(qa) * w_qn and its
    // block_q8_1_x4 copy (qa_rows <= 1024, qa_rows % 128 == 0)
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last = atomicAdd(counter, 1u) == qa_groups + kv_rows / 8u - 1u ? 1u : 0u;  // grid size
    }
    __syncthreads();
    if (is_last == 0u) {
        return;
    }
    __threadfence();
    float v[4];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t k = tid * 4u + i;
        v[i] = k < qa_rows ? qa[k] : 0.0f;
        ss += v[i] * v[i];
    }
    ss = wave_sum(ss);
    if (lane == 0) {
        red[wave] = ss;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        total += red[i];
    }
    const float    scale = 1.0f / sqrtf(total / static_cast<float>(qa_rows) + as_f(eps_bits));
    const uint32_t base  = tid * 4u;
    if (tid == 0) {
        atomicExch(counter, 0u);
    }
    if (base >= qa_rows) {
        return;  // uniform per 8 lanes (qa_rows % 32 == 0)
    }
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        v[i]            = (v[i] * scale) * w_qn[base + i];
        qn[base + i]    = v[i];
        amax            = fmaxf(amax, fabsf(v[i]));
    }
    // 8 lanes (32 values) per q8_1 block
    amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax = fmaxf(amax, __shfl_xor(amax, 4, 32));
    const float d   = amax / 127.0f;
    const float id  = d != 0.0f ? 1.0f / d : 0.0f;
    int         sum = 0;
    uint32_t    packed = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int q = static_cast<int>(roundf(v[i] * id));
        sum += q;
        packed |= (static_cast<uint32_t>(q) & 0xffu) << (8 * i);
    }
    sum += __shfl_xor(sum, 1, 32);
    sum += __shfl_xor(sum, 2, 32);
    sum += __shfl_xor(sum, 4, 32);
    const uint32_t block = base / 32u, sub = block % 4u;
    uint8_t *      g     = qn_q8 + static_cast<size_t>(block / 4u) * 144u;
    if ((tid & 7u) == 0) {
        reinterpret_cast<_Float16 *>(g)[2 * sub]     = static_cast<_Float16>(d);
        reinterpret_cast<_Float16 *>(g)[2 * sub + 1] = static_cast<_Float16>(d * static_cast<float>(sum));
    }
    *reinterpret_cast<uint32_t *>(g + 16u + sub * 32u + (base % 32u)) = packed;
}


