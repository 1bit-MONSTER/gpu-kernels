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

// ZAYA1 CCA input projections for one token in one dispatch (HRX backend):
//
//   x      = rms_norm(h) * norm_w            written to x_out and to the recurrent state slot
//   q      = Wq x,  k = Wk x                 (written; the CCA convolution reads them)
//   v[0:]  = Wv1 x, v[n1:] = Wv2 prev        (the value input: this token and the previous one),
//                                             also as f16 into the V cache row when v_row > 0
//
// All weights Q4_K (zaya_qkv_q4k) or one zaya_fmt.h format (zaya_qkv_q80 / _q40 / _iq4xs), with the same K.
// Rows are stacked q | k | v1 | v2; ROWS rows per workgroup
// must divide every boundary. Every workgroup computes the norm itself and stages x (and prev) in
// LDS as f32; 8 lanes share a 256-value block (32 values each), RPW rows per wave.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include "zaya_fmt.h"

namespace zaya_qkv {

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

// Barrier that orders LDS only: the global weight loads stay in flight across it (a plain
// __syncthreads also waits vmcnt(0)). Only s_x / s_red are shared through it.
__device__ __forceinline__ void lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

typedef float f32x4 __attribute__((ext_vector_type(4)));

// Each thread owns float4 slots t + 32 WAVES m. hv = h (or prev), nv = norm_w.
template <int N4, int WAVES>
__device__ __forceinline__ void norm_load(const float * __restrict__ hin, const float * __restrict__ norm_w,
                                          const float * __restrict__ prev, bool from_prev, f32x4 (&hv)[N4],
                                          f32x4 (&nv)[N4]) {
    constexpr uint32_t kStride4 = 32u * WAVES;
    const uint32_t     t        = threadIdx.x;
    // branch-free: the Wv2 workgroups also fetch norm_w (unused, an L2 hit) so the loads stay in registers
    const f32x4 * src = (const f32x4 *) (from_prev ? prev : hin);
#pragma unroll
    for (int m = 0; m < N4; ++m) {
        hv[m] = src[t + kStride4 * m];
        nv[m] = ((const f32x4 *) norm_w)[t + kStride4 * m];
    }
}

// dot(W, h * nw * scale) = scale * dot(W, h * nw) (the Q4_K min term is linear in x too), so
// u = h * nw is staged in LDS without waiting for the reduction and scale is applied to the row
// sums. x_out / state_out keep the exact (h * scale) * nw from registers. One barrier.
template <int N4, int WAVES>
__device__ __forceinline__ void norm_finish(const f32x4 (&hv)[N4], const f32x4 (&nv)[N4], float * __restrict__ x_out,
                                            float * __restrict__ state_out, float * s_x, float * s_red,
                                            bool from_prev, uint32_t K, uint32_t eps_bits, float & scale) {
    constexpr uint32_t kStride4 = 32u * WAVES;
    const uint32_t     t        = threadIdx.x;
    f32x4 *            s_x4     = (f32x4 *) s_x;
    if (from_prev) {
#pragma unroll
        for (int m = 0; m < N4; ++m) {
            s_x4[t + kStride4 * m] = hv[m];
        }
    } else {
        float ss = 0.0f;
#pragma unroll
        for (int m = 0; m < N4; ++m) {
            ss += hv[m].x * hv[m].x;
            ss += hv[m].y * hv[m].y;
            ss += hv[m].z * hv[m].z;
            ss += hv[m].w * hv[m].w;
        }
        ss = wave_sum(ss);
        if ((t & 31u) == 0) {
            s_red[t >> 5] = ss;
        }
#pragma unroll
        for (int m = 0; m < N4; ++m) {
            s_x4[t + kStride4 * m] = hv[m] * nv[m];
        }
    }
    lds_barrier();  // the only barrier: covers s_x and s_red
    if (from_prev) {
        return;  // scale stays 1: the Wv2 rows read prev directly
    }
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) {
        total += s_red[i];
    }
    scale = rsqrtf(total / (float) K + __builtin_bit_cast(float, eps_bits));
    if (blockIdx.x == 0) {
#pragma unroll
        for (int m = 0; m < N4; ++m) {
            const f32x4 v                           = (hv[m] * scale) * nv[m];
            ((f32x4 *) x_out)[t + kStride4 * m]     = v;
            ((f32x4 *) state_out)[t + kStride4 * m] = v;
        }
    }
}

// Fast-path finish for K = 256 WAVES: u = h * nw (or prev) and the thread's sum of squares were
// formed in straight-line code right after the weight issue (so the norm loads cannot sink behind it).
template <int WAVES>
__device__ __forceinline__ void norm_finish2(f32x4 u0, f32x4 u1, float ss, f32x4 h0, f32x4 h1, f32x4 n0, f32x4 n1,
                                             float * __restrict__ x_out, float * __restrict__ state_out, float * s_x,
                                             float * s_red, bool from_prev, uint32_t K, uint32_t eps_bits,
                                             float & scale) {
    constexpr uint32_t kStride4 = 32u * WAVES;
    const uint32_t     t        = threadIdx.x;
    f32x4 *            s_x4     = (f32x4 *) s_x;
    s_x4[t]            = u0;
    s_x4[t + kStride4] = u1;
    if (!from_prev) {
        ss = wave_sum(ss);
        if ((t & 31u) == 0) {
            s_red[t >> 5] = ss;
        }
    }
    lds_barrier();  // the only barrier: covers s_x and s_red
    if (from_prev) {
        return;  // scale stays 1: the Wv2 rows read prev directly
    }
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) {
        total += s_red[i];
    }
    scale = rsqrtf(total / (float) K + __builtin_bit_cast(float, eps_bits));
    if (blockIdx.x == 0) {
        const f32x4 v0 = (h0 * scale) * n0, v1 = (h1 * scale) * n1;
        ((f32x4 *) x_out)[t]                = v0;
        ((f32x4 *) state_out)[t]            = v0;
        ((f32x4 *) x_out)[t + kStride4]     = v1;
        ((f32x4 *) state_out)[t + kStride4] = v1;
    }
}

template <int N4, int WAVES>
__device__ __forceinline__ void norm_prologue(const float * __restrict__ hin, const float * __restrict__ norm_w,
                                              const float * __restrict__ prev, float * __restrict__ x_out,
                                              float * __restrict__ state_out, float * s_x, float * s_red,
                                              bool from_prev, uint32_t K, uint32_t eps_bits, float & scale) {
    f32x4 hv[N4], nv[N4];
    norm_load<N4, WAVES>(hin, norm_w, prev, from_prev, hv, nv);
    norm_finish<N4, WAVES>(hv, nv, x_out, state_out, s_x, s_red, from_prev, K, eps_bits, scale);
}

// Generic prologue (any K <= kMaxK, any WAVES): same algebra, scalar strided loop, one barrier.
template <int WAVES>
__device__ __forceinline__ void norm_prologue_any(const float * __restrict__ hin, const float * __restrict__ norm_w,
                                                  const float * __restrict__ prev, float * __restrict__ x_out,
                                                  float * __restrict__ state_out, float * s_x, float * s_red,
                                                  bool from_prev, uint32_t K, uint32_t eps_bits, float & scale) {
    const uint32_t t = threadIdx.x;
    float          ss = 0.0f;
    for (uint32_t i = t; i < K; i += 32u * WAVES) {
        if (from_prev) {
            s_x[i] = prev[i];
        } else {
            const float v = hin[i];
            s_x[i]        = v * norm_w[i];
            ss += v * v;
        }
    }
    if (!from_prev) {
        ss = wave_sum(ss);
        if ((t & 31u) == 0) {
            s_red[t >> 5] = ss;
        }
    }
    lds_barrier();
    if (from_prev) {
        return;
    }
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < WAVES; ++i) {
        total += s_red[i];
    }
    scale = rsqrtf(total / (float) K + __builtin_bit_cast(float, eps_bits));
    if (blockIdx.x == 0) {
        for (uint32_t i = t; i < K; i += 32u * WAVES) {
            const float v = hin[i] * scale * norm_w[i];
            x_out[i]      = v;
            state_out[i]  = v;
        }
    }
}

template <int RPW, int WAVES>
__device__ __forceinline__ void qkv(const float * __restrict__ hin, const float * __restrict__ norm_w,
                                    const float * __restrict__ prev, const uint8_t * __restrict__ wq,
                                    const uint8_t * __restrict__ wk, const uint8_t * __restrict__ wv1,
                                    const uint8_t * __restrict__ wv2, float * __restrict__ x_out,
                                    float * __restrict__ state_out, float * __restrict__ q_out,
                                    float * __restrict__ k_out, float * __restrict__ v_out,
                                    const int64_t * __restrict__ v_idx, _Float16 * __restrict__ v_cache, uint32_t K,
                                    uint32_t nq, uint32_t nk, uint32_t nv1, uint32_t nv2, uint32_t eps_bits,
                                    uint32_t v_row) {
    constexpr uint32_t kRows = RPW * WAVES;
    __shared__ float   s_x[kMaxK];
    __shared__ float   s_red[WAVES];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t j    = lane & 7u;
    const uint32_t bl   = lane >> 3;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * 144u;

    // which matrix this workgroup's rows belong to
    uint32_t        row0 = blockIdx.x * kRows;
    const uint8_t * w;
    float *         out;
    bool            from_prev = false;
    _Float16 *      vc        = nullptr;  // the value rows also go to the f16 V cache row (v_row > 0)
    if (row0 < nq) {
        w   = wq;
        out = q_out;
    } else if ((row0 -= nq) < nk) {
        w   = wk;
        out = k_out;
    } else if ((row0 -= nk) < nv1) {
        w   = wv1;
        out = v_out;
        vc  = v_row ? v_cache + (size_t) v_idx[0] * v_row : nullptr;
    } else {
        row0 -= nv1;
        w         = wv2;
        out       = v_out + nv1;
        from_prev = true;
        vc        = v_row ? v_cache + (size_t) v_idx[0] * v_row + nv1 : nullptr;
    }
    row0 += wave * RPW;

    // K = 256 WAVES (2 float4 per thread): norm inputs issued ahead of the weights, so their L2
    // trip and the norm prologue overlap the weights' DRAM trip.
    constexpr uint32_t kSpan = 128u * WAVES;  // values per float4 pass of the workgroup
    const bool         fast2 = (K == 2u * kSpan);
    // Issued unconditionally (straight-line, so the first use waits only for these and not for the
    // weights behind them); the second slot is clamped to the first when K is smaller.
    f32x4 h_pre0, h_pre1, n_pre0, n_pre1;
    {
        const f32x4 *  src = (const f32x4 *) (from_prev ? prev : hin);
        const uint32_t i0  = threadIdx.x;
        const uint32_t i1  = fast2 ? threadIdx.x + 32u * WAVES : threadIdx.x;
        h_pre0             = src[i0];
        n_pre0             = ((const f32x4 *) norm_w)[i0];
        h_pre1             = src[i1];
        n_pre1             = ((const f32x4 *) norm_w)[i1];
    }

    // weights of the first blocks in flight before the norm
    uint4 hdr[RPW], q[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint8_t * blk = w + (size_t) (row0 + r) * row_bytes + (size_t) bl * 144u;
        hdr[r] = *(const uint4 *) blk;
        q[r]   = *(const uint4 *) (blk + 16u + 16u * j);
    }

    // Pin the hoisted norm loads here, behind the weight issue, so the compiler cannot sink them into
    // the fast-path block (where they would queue behind the weights and wait vmcnt(0)).
    asm volatile("" ::"v"(h_pre0), "v"(h_pre1), "v"(n_pre0), "v"(n_pre1));
    const f32x4 u_pre0 = from_prev ? h_pre0 : h_pre0 * n_pre0;
    const f32x4 u_pre1 = from_prev ? h_pre1 : h_pre1 * n_pre1;
    float       ss_pre = 0.0f;
    ss_pre += h_pre0.x * h_pre0.x;
    ss_pre += h_pre0.y * h_pre0.y;
    ss_pre += h_pre0.z * h_pre0.z;
    ss_pre += h_pre0.w * h_pre0.w;
    ss_pre += h_pre1.x * h_pre1.x;
    ss_pre += h_pre1.y * h_pre1.y;
    ss_pre += h_pre1.z * h_pre1.z;
    ss_pre += h_pre1.w * h_pre1.w;

    // Norm prologue: one barrier. Each thread owns float4 slots t + 256 m (K / 1024 of them).
    // dot(W, h * nw * scale) = scale * dot(W, h * nw) (the Q4_K min term is linear in x too), so
    // u = h * nw is staged in LDS without waiting for the reduction and scale is applied to the row
    // sums. x_out / state_out keep the exact (h * scale) * nw from registers.
    float scale = 1.0f;
    const uint32_t n4 = K / kSpan;
    if (fast2) {
        norm_finish2<WAVES>(u_pre0, u_pre1, ss_pre, h_pre0, h_pre1, n_pre0, n_pre1, x_out, state_out, s_x, s_red,
                            from_prev, K, eps_bits, scale);
    } else if (n4 * kSpan != K || n4 > 4u) {
        norm_prologue_any<WAVES>(hin, norm_w, prev, x_out, state_out, s_x, s_red, from_prev, K, eps_bits, scale);
    } else if (n4 == 4u) {
        norm_prologue<4, WAVES>(hin, norm_w, prev, x_out, state_out, s_x, s_red, from_prev, K, eps_bits, scale);
    } else if (n4 == 1u) {
        norm_prologue<1, WAVES>(hin, norm_w, prev, x_out, state_out, s_x, s_red, from_prev, K, eps_bits, scale);
    } else {
        norm_prologue<3, WAVES>(hin, norm_w, prev, x_out, state_out, s_x, s_red, from_prev, K, eps_bits, scale);
    }

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = q4k_lane_dot_f32(hdr[r], q[r], s_x + 256u * bl, j);
    }
    for (uint32_t b = bl + 4u; b < nb; b += 4u) {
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
        const float v = wave_sum(acc[r]) * scale;
        if (lane == (uint32_t) r) {
            out[row0 + r] = v;
            if (vc != nullptr) {
                vc[row0 + r] = (_Float16) v;
            }
        }
    }
}

template <int F, int RPW, int WAVES>
__device__ __forceinline__ void qkv_f(const float * __restrict__ hin, const float * __restrict__ norm_w,
                                    const float * __restrict__ prev, const uint8_t * __restrict__ wq,
                                    const uint8_t * __restrict__ wk, const uint8_t * __restrict__ wv1,
                                    const uint8_t * __restrict__ wv2, float * __restrict__ x_out,
                                    float * __restrict__ state_out, float * __restrict__ q_out,
                                    float * __restrict__ k_out, float * __restrict__ v_out,
                                    const int64_t * __restrict__ v_idx, _Float16 * __restrict__ v_cache, uint32_t K,
                                    uint32_t nq, uint32_t nk, uint32_t nv1, uint32_t nv2, uint32_t eps_bits,
                                    uint32_t v_row) {
    constexpr uint32_t kRows = RPW * WAVES;
    __shared__ float   s_x[kMaxK];
    __shared__ float   s_red[WAVES];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t j    = lane & 7u;
    const uint32_t bl   = lane >> 3;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * zfmt::superblock_bytes<F>();

    // which matrix this workgroup's rows belong to
    uint32_t        row0 = blockIdx.x * kRows;
    const uint8_t * w;
    float *         out;
    bool            from_prev = false;
    _Float16 *      vc        = nullptr;  // the value rows also go to the f16 V cache row (v_row > 0)
    if (row0 < nq) {
        w   = wq;
        out = q_out;
    } else if ((row0 -= nq) < nk) {
        w   = wk;
        out = k_out;
    } else if ((row0 -= nk) < nv1) {
        w   = wv1;
        out = v_out;
        vc  = v_row ? v_cache + (size_t) v_idx[0] * v_row : nullptr;
    } else {
        row0 -= nv1;
        w         = wv2;
        out       = v_out + nv1;
        from_prev = true;
        vc        = v_row ? v_cache + (size_t) v_idx[0] * v_row + nv1 : nullptr;
    }
    row0 += wave * RPW;

    // weights of the first blocks in flight before the norm
    zfmt::Raw raw[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        raw[r] = zfmt::load_raw<F>(w + (size_t) (row0 + r) * row_bytes + (size_t) bl * zfmt::superblock_bytes<F>(), j);
    }

    if (from_prev) {
        for (uint32_t i = threadIdx.x; i < K; i += 32u * WAVES) {
            s_x[i] = prev[i];
        }
    } else {
        float ss = 0.0f;
        for (uint32_t i = threadIdx.x; i < K; i += 32u * WAVES) {
            const float v = hin[i];
            s_x[i]        = v;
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
            const float v = s_x[i] * scale * norm_w[i];
            s_x[i]        = v;
            if (blockIdx.x == 0) {
                x_out[i]     = v;
                state_out[i] = v;
            }
        }
    }
    __syncthreads();

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = zfmt::dot_f32<F>(raw[r], s_x + 256u * bl, j);
    }
    for (uint32_t b = bl + 4u; b < nb; b += 4u) {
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
            out[row0 + r] = v;
            if (vc != nullptr) {
                vc[row0 + r] = (_Float16) v;
            }
        }
    }
}

}  // namespace zaya_qkv

// Bindings: h [K], norm_w [K], prev [K], Wq, Wk, Wv1, Wv2 (Q4_K, K columns), x_out [K], state_out [K],
// q [nq], k [nk], v [nv1 + nv2], v_idx (i64 [1]), v_cache (f16). Parameters: K (multiple of 1024,
// <= 4096), nq, nk, nv1, nv2 (multiples of RPW * WAVES), eps (f32 bits), v_row (elements per V
// cache row; 0: no cache write). Grid (nq + nk + nv1 + nv2) / (RPW * WAVES).
#define ZAYA_QKV(NAME, RPW, WAVES)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                        \
    HRX_SYM(NAME)(const float * h, const float * norm_w, const float * prev, const uint8_t * wq, const uint8_t * wk,         \
         const uint8_t * wv1, const uint8_t * wv2, float * x_out, float * state_out, float * q, float * k, float * v, \
         const int64_t * v_idx, _Float16 * v_cache, uint32_t K, uint32_t nq, uint32_t nk, uint32_t nv1, uint32_t nv2, \
         uint32_t eps_bits, uint32_t v_row) {                                                                       \
        zaya_qkv::qkv<RPW, WAVES>(h, norm_w, prev, wq, wk, wv1, wv2, x_out, state_out, q, k, v, v_idx, v_cache, K,   \
                                  nq, nk, nv1, nv2, eps_bits, v_row);                                               \
    }

// The same projections with Wq, Wk, Wv1, Wv2 in a zaya_fmt.h format (Q8_0 / Q4_0 / IQ4_XS).
#define ZAYA_QKV_FMT(NAME, F, RPW, WAVES)                                                                             \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                        \
    HRX_SYM(NAME)(const float * h, const float * norm_w, const float * prev, const uint8_t * wq, const uint8_t * wk,         \
         const uint8_t * wv1, const uint8_t * wv2, float * x_out, float * state_out, float * q, float * k, float * v, \
         const int64_t * v_idx, _Float16 * v_cache, uint32_t K, uint32_t nq, uint32_t nk, uint32_t nv1, uint32_t nv2, \
         uint32_t eps_bits, uint32_t v_row) {                                                                       \
        zaya_qkv::qkv_f<F, RPW, WAVES>(h, norm_w, prev, wq, wk, wv1, wv2, x_out, state_out, q, k, v, v_idx, v_cache, \
                                       K, nq, nk, nv1, nv2, eps_bits, v_row);                                       \
    }

#ifndef ZAYA_QKV_SWEEP
ZAYA_QKV_FMT(zaya_qkv_q80, zfmt::kQ80, 2, 8)
ZAYA_QKV_FMT(zaya_qkv_q40, zfmt::kQ40, 2, 8)
ZAYA_QKV_FMT(zaya_qkv_iq4xs, zfmt::kIQ4XS, 2, 8)
ZAYA_QKV(zaya_qkv_q4k, 2, 8)
#else
#include "zaya_qkv_sweep.inc"
#endif
