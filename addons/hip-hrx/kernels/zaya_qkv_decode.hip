// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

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

    // weights of the first blocks in flight before the norm
    uint4 hdr[RPW], q[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const uint8_t * blk = w + (size_t) (row0 + r) * row_bytes + (size_t) bl * 144u;
        hdr[r] = *(const uint4 *) blk;
        q[r]   = *(const uint4 *) (blk + 16u + 16u * j);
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
        const float v = wave_sum(acc[r]);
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
    NAME(const float * h, const float * norm_w, const float * prev, const uint8_t * wq, const uint8_t * wk,         \
         const uint8_t * wv1, const uint8_t * wv2, float * x_out, float * state_out, float * q, float * k, float * v, \
         const int64_t * v_idx, _Float16 * v_cache, uint32_t K, uint32_t nq, uint32_t nk, uint32_t nv1, uint32_t nv2, \
         uint32_t eps_bits, uint32_t v_row) {                                                                       \
        zaya_qkv::qkv<RPW, WAVES>(h, norm_w, prev, wq, wk, wv1, wv2, x_out, state_out, q, k, v, v_idx, v_cache, K,   \
                                  nq, nk, nv1, nv2, eps_bits, v_row);                                               \
    }

// The same projections with Wq, Wk, Wv1, Wv2 in a zaya_fmt.h format (Q8_0 / Q4_0 / IQ4_XS).
#define ZAYA_QKV_FMT(NAME, F, RPW, WAVES)                                                                             \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                        \
    NAME(const float * h, const float * norm_w, const float * prev, const uint8_t * wq, const uint8_t * wk,         \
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
