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

// One-token (decode) dense kernels around ZAYA1's attention output and MoE router, HRX backend.
//
// zaya_attn_out_res_q4k: the attention output projection with ZAYA's learned residual scaling
//   y[r]    = Wo[r] . x                                   Wo Q4_K [N][K], x f32 [K]
//   res[r]  = (y[r] + b_hs[r]) * s_hs[r] + rr[r]          rr = the residual side, computed before
//   rr2[r]  = (res[r] + b2[r]) * s2[r]                    the post-MoE residual side (when wanted)
// 8 lanes share a 256-value Q4_K block (32 values each) against x staged in LDS as f32;
// RPW rows per wave, WAVES waves.
//
// zaya_norm_gemv_f32: RMS norm of the attention residual, then the F32 router down projection
//   h       = res * rsqrt(mean(res^2) + eps) * norm_w     (every workgroup computes it; workgroup 0
//                                                         also writes h as f32 and as block_q8_1_x4)
//   down[r] = W[r] . h + bias[r]                          W f32 [N][K]; WAVES / ROWS waves per row

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include "zaya_fmt.h"

namespace zaya_dense {

constexpr uint32_t kMaxK = 4096;

__device__ __forceinline__ float half_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Lane j (0..7) of one Q4_K block against f32 x of that block (256 values): codes 16 j .. 16 j + 15
// hold values 64 c + 16 h + i (low nibbles) and 64 c + 32 + 16 h + i (high), c = j >> 1, h = j & 1.
__device__ __forceinline__ float q4k_lane_dot_f32(const uint4 hdr, const uint4 q, const float * x, uint32_t j) {
    const uint32_t c  = j >> 1;
    const uint32_t h  = j & 1u;
    const uint32_t s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    const uint32_t sh = 16u * (c & 1u);
    uint32_t       sc_lo, sc_hi, m_lo, m_hi;
    if (c < 2) {
        sc_lo = (s0 >> sh) & 63u;
        sc_hi = (s0 >> (sh + 8u)) & 63u;
        m_lo  = (s1 >> sh) & 63u;
        m_hi  = (s1 >> (sh + 8u)) & 63u;
    } else {
        sc_lo = ((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4);
        sc_hi = ((s2 >> (sh + 8u)) & 15u) | (((s0 >> (sh + 14u)) & 3u) << 4);
        m_lo  = ((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4);
        m_hi  = ((s2 >> (sh + 12u)) & 15u) | (((s1 >> (sh + 14u)) & 3u) << 4);
    }
    const float4 * xl4 = (const float4 *) (x + 64u * c + 16u * h);
    const float4 * xh4 = (const float4 *) (x + 64u * c + 32u + 16u * h);
    const uint32_t qw[4] = { q.x, q.y, q.z, q.w };
    float          dl = 0.0f, dh = 0.0f, sl = 0.0f, shs = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float4   a = xl4[w];
        const float4   e = xh4[w];
        const uint32_t b = qw[w];
        dl += (float) (b & 15u) * a.x + (float) ((b >> 8) & 15u) * a.y + (float) ((b >> 16) & 15u) * a.z +
              (float) ((b >> 24) & 15u) * a.w;
        dh += (float) ((b >> 4) & 15u) * e.x + (float) ((b >> 12) & 15u) * e.y + (float) ((b >> 20) & 15u) * e.z +
              (float) (b >> 28) * e.w;
        sl  += (a.x + a.y) + (a.z + a.w);
        shs += (e.x + e.y) + (e.z + e.w);
    }
    const float d    = half_lo(hdr.x);
    const float dmin = half_hi(hdr.x);
    return d * ((float) sc_lo * dl + (float) sc_hi * dh) - dmin * ((float) m_lo * sl + (float) m_hi * shs);
}

template <int RPW, int WAVES>
__device__ __forceinline__ void attn_out_res(const float * __restrict__ x, const uint8_t * __restrict__ w,
                                             const float * __restrict__ b_hs, const float * __restrict__ s_hs,
                                             const float * __restrict__ rr, const float * __restrict__ b2,
                                             const float * __restrict__ s2, float * __restrict__ res,
                                             float * __restrict__ rr2, uint32_t K, uint32_t N, uint32_t with_rr2) {
    __shared__ float s_x[kMaxK];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t j    = lane & 7u;
    const uint32_t bl   = lane >> 3;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * 144u;
    const uint32_t row0 = (blockIdx.x * WAVES + wave) * RPW;
    // the epilogue operands of row row0 + lane, read early
    const uint32_t er = row0 + (lane < (uint32_t) RPW ? lane : 0u);
    const float e_b = b_hs[er], e_s = s_hs[er], e_rr = rr[er];
    const float e_b2 = with_rr2 ? b2[er] : 0.0f, e_s2 = with_rr2 ? s2[er] : 0.0f;
    for (uint32_t i = threadIdx.x; i < K; i += 32u * WAVES) {
        s_x[i] = x[i];
    }
    __syncthreads();
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    for (uint32_t b = bl; b < nb; b += 4u) {
        uint4 hdr[RPW], q[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            const uint8_t * blk = w + (size_t) (row0 + r) * row_bytes + (size_t) b * 144u;
            hdr[r] = *(const uint4 *) blk;
            q[r]   = *(const uint4 *) (blk + 16u + 16u * j);
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            acc[r] += q4k_lane_dot_f32(hdr[r], q[r], s_x + 256u * b, j);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = wave_sum(acc[r]);
        if (lane == (uint32_t) r) {
            const uint32_t row = row0 + r;
            const float    o   = (v + e_b) * e_s + e_rr;
            res[row]           = o;
            if (with_rr2) {
                rr2[row] = (o + e_b2) * e_s2;
            }
        }
    }
}

template <int F, int RPW, int WAVES>
__device__ __forceinline__ void attn_out_res_f(const float * __restrict__ x, const uint8_t * __restrict__ w,
                                             const float * __restrict__ b_hs, const float * __restrict__ s_hs,
                                             const float * __restrict__ rr, const float * __restrict__ b2,
                                             const float * __restrict__ s2, float * __restrict__ res,
                                             float * __restrict__ rr2, uint32_t K, uint32_t N, uint32_t with_rr2) {
    __shared__ float s_x[kMaxK];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t j    = lane & 7u;
    const uint32_t bl   = lane >> 3;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * zfmt::superblock_bytes<F>();
    const uint32_t row0 = (blockIdx.x * WAVES + wave) * RPW;
    // the epilogue operands of row row0 + lane, read early
    const uint32_t er = row0 + (lane < (uint32_t) RPW ? lane : 0u);
    const float e_b = b_hs[er], e_s = s_hs[er], e_rr = rr[er];
    const float e_b2 = with_rr2 ? b2[er] : 0.0f, e_s2 = with_rr2 ? s2[er] : 0.0f;
    for (uint32_t i = threadIdx.x; i < K; i += 32u * WAVES) {
        s_x[i] = x[i];
    }
    __syncthreads();
    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    for (uint32_t b = bl; b < nb; b += 4u) {
        zfmt::Raw raw[RPW];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            raw[r] = zfmt::load_raw<F>(w + (size_t) (row0 + r) * row_bytes + (size_t) b * zfmt::superblock_bytes<F>(), j);
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            acc[r] += zfmt::dot_f32<F>(raw[r], s_x + 256u * b, j);
        }
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = wave_sum(acc[r]);
        if (lane == (uint32_t) r) {
            const uint32_t row = row0 + r;
            const float    o   = (v + e_b) * e_s + e_rr;
            res[row]           = o;
            if (with_rr2) {
                rr2[row] = (o + e_b2) * e_s2;
            }
        }
    }
}

// WAVES waves, ROWS rows per workgroup, WAVES / ROWS waves split each row's K. The weight loads
// are issued before the norm so that they overlap it.
template <int WAVES, int ROWS>
__device__ __forceinline__ void norm_gemv(const float * __restrict__ res, const float * __restrict__ norm_w,
                                          const float * __restrict__ w, const float * __restrict__ bias,
                                          float * __restrict__ h_out, uint8_t * __restrict__ h_q8,
                                          float * __restrict__ down, uint32_t K, uint32_t N, uint32_t eps_bits) {
    constexpr int kSplit = WAVES / ROWS;           // waves per row
    constexpr int kMaxPerLane = kMaxK / 4 / 32 / kSplit;
    __shared__ float s_h[kMaxK];
    __shared__ float s_red[WAVES];
    __shared__ float s_part[WAVES];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t row  = blockIdx.x * ROWS + wave / kSplit;
    const uint32_t part = wave % kSplit;
    const uint32_t per_lane = K / 4u / 32u / kSplit;  // float4 per lane
    const float4 * wr = (const float4 *) (w + (size_t) (row < N ? row : 0) * K) + part * per_lane * 32u;
    const float row_bias = row < N ? bias[row] : 0.0f;
    float4 wv[kMaxPerLane];
#pragma unroll
    for (int i = 0; i < kMaxPerLane; ++i) {
        if ((uint32_t) i < per_lane) {
            wv[i] = wr[i * 32u + lane];
        }
    }
    float ss = 0.0f;
    for (uint32_t i = threadIdx.x; i < K; i += 32u * WAVES) {
        const float v = res[i];
        s_h[i]        = v;
        ss += v * v;
    }
    ss = wave_sum(ss);
    if (lane == 0) {
        s_red[wave] = ss;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) {
        total += s_red[i];
    }
    const float scale = rsqrtf(total / (float) K + __builtin_bit_cast(float, eps_bits));
    for (uint32_t i = threadIdx.x; i < K; i += 32u * WAVES) {
        s_h[i] = s_h[i] * scale * norm_w[i];
    }
    __syncthreads();
    if (blockIdx.x == 0) {
        // h as f32 and as block_q8_1_x4 (per 32 values: d = amax / 127, q = round(h / d), s = d * sum q)
        for (uint32_t blk = wave; blk < K / 32u; blk += WAVES) {
            const float y = s_h[blk * 32u + lane];
            h_out[blk * 32u + lane] = y;
            float amax = fabsf(y);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor(amax, o, 32));
            }
            const float d   = amax / 127.0f;
            const float inv = d != 0.0f ? 1.0f / d : 0.0f;
            const float q   = roundf(y * inv);
            const float s   = wave_sum(q) * d;
            uint8_t *   grp = h_q8 + (size_t) (blk >> 2) * 144u;
            grp[16u + 32u * (blk & 3u) + lane] = (uint8_t) (int8_t) q;
            if (lane == 0) {
                _Float16 * hds            = (_Float16 *) grp;
                hds[2u * (blk & 3u)]      = (_Float16) d;
                hds[2u * (blk & 3u) + 1u] = (_Float16) s;
            }
        }
    }
    const float4 * h4 = (const float4 *) s_h + part * per_lane * 32u;
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < kMaxPerLane; ++i) {
        if ((uint32_t) i < per_lane) {
            const float4 x = h4[i * 32u + lane];
            a += (wv[i].x * x.x + wv[i].y * x.y) + (wv[i].z * x.z + wv[i].w * x.w);
        }
    }
    a = wave_sum(a);
    if (lane == 0) {
        s_part[wave] = a;
    }
    __syncthreads();
    if (part == 0 && lane == 0 && row < N) {
        float v = 0.0f;
#pragma unroll
        for (int i = 0; i < kSplit; ++i) {
            v += s_part[wave + i];
        }
        down[row] = v + row_bias;
    }
}

}  // namespace zaya_dense

// Bindings: x [K], Wo (Q4_K [N][K]), b_hs, s_hs, rr, b2, s2 [N], res [N], rr2 [N].
// Parameters: K (multiple of 256, <= 4096), N (multiple of RPW * WAVES), with_rr2.
#define ZAYA_ATTN_OUT_RES(NAME, RPW, WAVES)                                                                          \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                       \
    HRX_SYM(NAME)(const float * x, const uint8_t * w, const float * b_hs, const float * s_hs, const float * rr,             \
         const float * b2, const float * s2, float * res, float * rr2, uint32_t K, uint32_t N, uint32_t with_rr2) { \
        zaya_dense::attn_out_res<RPW, WAVES>(x, w, b_hs, s_hs, rr, b2, s2, res, rr2, K, N, with_rr2);             \
    }

// Bindings: res [K], norm_w [K], W f32 [N][K], bias [N], h [K], h_q8 (block_q8_1_x4 of K), down [N].
// Parameters: K (multiple of 128 * WAVES / ROWS, <= 4096), N, eps (f32 bits). Grid ceil(N / ROWS).
#define ZAYA_NORM_GEMV(NAME, WAVES, ROWS)                                                                            \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                       \
    HRX_SYM(NAME)(const float * res, const float * norm_w, const float * w, const float * bias, float * h, uint8_t * h_q8,  \
         float * down, uint32_t K, uint32_t N, uint32_t eps_bits) {                                                \
        zaya_dense::norm_gemv<WAVES, ROWS>(res, norm_w, w, bias, h, h_q8, down, K, N, eps_bits);                  \
    }

// The attention output projection with Wo in a zaya_fmt.h format (Q8_0 / Q4_0 / IQ4_XS).
#define ZAYA_ATTN_OUT_RES_FMT(NAME, F, RPW, WAVES)                                                                   \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                       \
    HRX_SYM(NAME)(const float * x, const uint8_t * w, const float * b_hs, const float * s_hs, const float * rr,             \
         const float * b2, const float * s2, float * res, float * rr2, uint32_t K, uint32_t N, uint32_t with_rr2) { \
        zaya_dense::attn_out_res_f<F, RPW, WAVES>(x, w, b_hs, s_hs, rr, b2, s2, res, rr2, K, N, with_rr2);        \
    }

#ifndef ZAYA_DENSE_SWEEP
ZAYA_ATTN_OUT_RES_FMT(zaya_attn_out_res_q80, zfmt::kQ80, 2, 8)
ZAYA_ATTN_OUT_RES_FMT(zaya_attn_out_res_q40, zfmt::kQ40, 2, 8)
ZAYA_ATTN_OUT_RES_FMT(zaya_attn_out_res_iq4xs, zfmt::kIQ4XS, 2, 8)
ZAYA_ATTN_OUT_RES(zaya_attn_out_res_q4k, 2, 8)
ZAYA_NORM_GEMV(zaya_norm_gemv_f32, 16, 2)
#else
#include "zaya_dense_sweep.inc"
#endif
