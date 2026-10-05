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

// One-token (decode) Q4_K/Q5_K gate/up projection with SwiGLU, for the HRX backend.
//
//   out[r] = silu(gate[r] . x) * (up[r] . x)        r in [0, N)
//
// Weights: unmodified GGUF rows, [N][K/256][block]. Q4_K block = 144 bytes (f16 d, f16 dmin,
// 12 bytes of packed 6-bit scales/mins, 128 bytes of 4-bit codes); Q5_K block = 176 bytes (the same
// plus 32 bytes of fifth code bits before the codes). Gate and up may differ. No repacking.
// Activation: block_q8_1_x4, the layout ggml-hrx's rmsnorm_binary_q8_1_x4 and quantize_q8_1_x4
// produce: per 128 values, 8 halves (d0 s0 d1 s1 d2 s2 d3 s3, s = d * sum(q)) then 128 int8.
// Optional second output: the result re-quantized to block_q8_1_x4 (for the down projection).
//
// Geometry: 32 output rows per workgroup (one q8_1 block of outputs, so the workgroup can publish
// its q8 copy alone). Eight lanes share one 256-value block; each lane reads 16 bytes of codes
// (32 values: 16 of sub-block 2j, 16 of sub-block 2j+1) and the 32 matching int8 activations, so a
// wave covers 4 consecutive blocks per step and its loads are contiguous. The activation words
// are loaded once per step and reused for the wave's gate and up rows.

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace {

__device__ __forceinline__ float half_lo(uint32_t w) {
    return __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

// Scales and mins of sub-blocks 2j and 2j+1 (j = 0..3) from the 12 packed scale bytes s0..s2.
__device__ __forceinline__ void q4k_pair_scales(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t j, float & sc_lo,
                                                float & sc_hi, float & m_lo, float & m_hi) {
    const uint32_t sh_low  = 16u * (j & 1u);
    // j < 2: plain 6-bit fields in bytes 2j, 2j+1 of s0 (scales) and s1 (mins).
    const uint32_t a_sc_lo = (s0 >> sh_low) & 63u;
    const uint32_t a_sc_hi = (s0 >> (sh_low + 8u)) & 63u;
    const uint32_t a_m_lo  = (s1 >> sh_low) & 63u;
    const uint32_t a_m_hi  = (s1 >> (sh_low + 8u)) & 63u;
    // j >= 2: low 4 bits from s2, high 2 bits from the top of s0 (scales) / s1 (mins).
    const uint32_t b_sc_lo = ((s2 >> sh_low) & 15u) | (((s0 >> (sh_low + 6u)) & 3u) << 4);
    const uint32_t b_sc_hi = ((s2 >> (sh_low + 8u)) & 15u) | (((s0 >> (sh_low + 14u)) & 3u) << 4);
    const uint32_t b_m_lo  = ((s2 >> (sh_low + 4u)) & 15u) | (((s1 >> (sh_low + 6u)) & 3u) << 4);
    const uint32_t b_m_hi  = ((s2 >> (sh_low + 12u)) & 15u) | (((s1 >> (sh_low + 14u)) & 3u) << 4);
    const bool     hi      = j >= 2u;
    sc_lo                  = (float) (hi ? b_sc_lo : a_sc_lo);
    sc_hi                  = (float) (hi ? b_sc_hi : a_sc_hi);
    m_lo                   = (float) (hi ? b_m_lo : a_m_lo);
    m_hi                   = (float) (hi ? b_m_hi : a_m_hi);
}

constexpr int kQ4K = 0;  // GGUF Q4_K: d, dmin, scales[12], qs[128]           = 144 bytes
constexpr int kQ5K = 1;  // GGUF Q5_K: d, dmin, scales[12], qh[32], qs[128]   = 176 bytes

template <int F> constexpr uint32_t block_bytes() { return F == kQ5K ? 176u : 144u; }
template <int F> constexpr uint32_t codes_offset() { return F == kQ5K ? 48u : 16u; }

// W 32-bit words of codes / activations per lane: 4 (16 bytes, 8 lanes per block) or
// 2 (8 bytes, 16 lanes per block).
template <int W> struct Words {
    uint32_t v[W];
};

template <int W> __device__ __forceinline__ Words<W> load_words(const uint8_t * p) {
    Words<W> r;
    if constexpr (W == 4) {
        const uint4 t = *(const uint4 *) p;
        r.v[0] = t.x; r.v[1] = t.y; r.v[2] = t.z; r.v[3] = t.w;
    } else {
        const uint2 t = *(const uint2 *) p;
        r.v[0] = t.x; r.v[1] = t.y;
    }
    return r;
}

// Partial dot of one lane's 2*4W weights of one Q4_K block against its activations.
// F = kQ4K or kQ5K (Q5_K adds the fifth bit of every code from qh).
template <int F, int W>
__device__ __forceinline__ float kq_lane_dot(const uint4 hdr, const Words<W> q, const Words<W> qh, const Words<W> a_lo,
                                             const Words<W> a_hi, const float d_lo, const float s_lo,
                                             const float d_hi, const float s_hi, const uint32_t j) {
    int i_lo = 0;
    int i_hi = 0;
#pragma unroll
    for (int w = 0; w < W; ++w) {
        uint32_t lo = q.v[w] & 0x0F0F0F0Fu;
        uint32_t hi = (q.v[w] >> 4) & 0x0F0F0F0Fu;
        if constexpr (F == kQ5K) {
            lo |= ((qh.v[w] >> (2u * j)) & 0x01010101u) << 4;
            hi |= ((qh.v[w] >> (2u * j + 1u)) & 0x01010101u) << 4;
        }
        i_lo = __builtin_amdgcn_sudot4(true, (int) a_lo.v[w], false, (int) lo, i_lo, false);
        i_hi = __builtin_amdgcn_sudot4(true, (int) a_hi.v[w], false, (int) hi, i_hi, false);
    }
    float sc_lo, sc_hi, m_lo, m_hi;
    q4k_pair_scales(hdr.y, hdr.z, hdr.w, j, sc_lo, sc_hi, m_lo, m_hi);
    const float d    = half_lo(hdr.x);
    const float dmin = half_hi(hdr.x);
    // 8 / W lanes share each 32-value sub-block, so each takes W / 8 of its min term.
    const float dot  = sc_lo * d_lo * (float) i_lo + sc_hi * d_hi * (float) i_hi;
    const float mins = m_lo * s_lo + m_hi * s_hi;
    return d * dot - (0.125f * W) * dmin * mins;
}

__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// RPW rows of gate and of up per wave, WAVES waves per workgroup (RPW * WAVES == 32 rows, one
// q8_1 block of outputs), W code words per lane (lanes per block LPB = 32 / W), U blocks per lane
// per loop step.
template <int GF, int UF, int RPW, int WAVES, int W, int U>
__device__ __forceinline__ void kq_swiglu_q8_decode(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                                     const uint8_t * __restrict__ up, float * __restrict__ out,
                                                     uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                                     uint32_t publish_q8) {
    static_assert(RPW * WAVES == 32, "a workgroup owns one q8_1 block of outputs");
    constexpr uint32_t LPB  = 32u / W;        // lanes per Q4_K block
    constexpr uint32_t BPW  = 32u / LPB;      // blocks per wave per step
    constexpr uint32_t BPL  = 4u * W;         // code bytes per lane
    constexpr uint32_t LPP  = LPB / 4u;       // lanes per sub-block pair
    __shared__ float   result[32];

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wave     = threadIdx.x >> 5;
    const uint32_t sub      = lane % LPB;
    const uint32_t j        = sub / LPP;
    const uint32_t part     = sub % LPP;
    const uint32_t nb       = K >> 8;
    const uint32_t row0     = blockIdx.x * 32u + wave * RPW;
    const size_t   g_row_size = (size_t) nb * block_bytes<GF>();
    const size_t   u_row_size = (size_t) nb * block_bytes<UF>();

    const uint8_t * g_rows = gate + (size_t) row0 * g_row_size;
    const uint8_t * u_rows = up + (size_t) row0 * u_row_size;
    // codes of this lane: bytes BPL*sub of qs; Q5_K high bits: the qh bytes of the same positions.
    const uint32_t  g_qs   = codes_offset<GF>() + BPL * sub;
    const uint32_t  u_qs   = codes_offset<UF>() + BPL * sub;
    const uint32_t  w_qh   = 16u + BPL * part;
    const uint32_t  a_qs   = 16u + 64u * (j & 1u) + BPL * part;
    const uint32_t  a_ds   = 8u * (j & 1u);

    float acc_g[RPW] = {};
    float acc_u[RPW] = {};

    for (uint32_t b0 = lane / LPB; b0 < nb; b0 += BPW * U) {
        uint4    gh[U][RPW], uh[U][RPW];
        Words<W> gq[U][RPW], uq[U][RPW], gqh[U][RPW], uqh[U][RPW], alo[U], ahi[U];
        uint2    ds[U];
        bool     valid[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b = b0 + k * BPW;
            valid[k]         = k == 0 || b < nb;
            const uint32_t bs = valid[k] ? b : b0;
            const uint8_t * ag = act + (size_t) (2u * bs + (j >> 1)) * 144u;
            ds[k]              = *(const uint2 *) (ag + a_ds);
            alo[k]             = load_words<W>(ag + a_qs);
            ahi[k]             = load_words<W>(ag + a_qs + 32u);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint8_t * gb = g_rows + r * g_row_size + (size_t) bs * block_bytes<GF>();
                const uint8_t * ub = u_rows + r * u_row_size + (size_t) bs * block_bytes<UF>();
                gh[k][r]           = *(const uint4 *) gb;
                gq[k][r]           = load_words<W>(gb + g_qs);
                uh[k][r]           = *(const uint4 *) ub;
                uq[k][r]           = load_words<W>(ub + u_qs);
                if constexpr (GF == kQ5K) {
                    gqh[k][r] = load_words<W>(gb + w_qh);
                }
                if constexpr (UF == kQ5K) {
                    uqh[k][r] = load_words<W>(ub + w_qh);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < U; ++k) {
            if (!valid[k]) {
                continue;
            }
            const float dlo = half_lo(ds[k].x), slo = half_hi(ds[k].x);
            const float dhi = half_lo(ds[k].y), shi = half_hi(ds[k].y);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                acc_g[r] += kq_lane_dot<GF, W>(gh[k][r], gq[k][r], gqh[k][r], alo[k], ahi[k], dlo, slo, dhi, shi, j);
                acc_u[r] += kq_lane_dot<UF, W>(uh[k][r], uq[k][r], uqh[k][r], alo[k], ahi[k], dlo, slo, dhi, shi, j);
            }
        }
    }

#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float g = wave_sum(acc_g[r]);
        const float u = wave_sum(acc_u[r]);
        if (lane == (uint32_t) r) {
            result[wave * RPW + r] = g / (1.0f + __expf(-g)) * u;
        }
    }
    __syncthreads();
    if (wave != 0) {
        return;
    }
    const uint32_t row = blockIdx.x * 32u + lane;
    const float    y   = result[lane];
    out[row]           = y;
    if (publish_q8 == 0u) {
        return;
    }
    // Re-quantize the 32 outputs as one q8_1 block: d = amax / 127, q = round(y / d), s = d * sum(q).
    float amax = fabsf(y);
    amax       = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d   = amax / 127.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    const float q   = roundf(y * inv);
    const float s   = wave_sum(q) * d;
    uint8_t *   grp = out_q8 + (size_t) (blockIdx.x >> 2) * 144u;
    grp[16u + 32u * (blockIdx.x & 3u) + lane] = (uint8_t) (int8_t) q;
    if (lane == 0) {
        _Float16 * hds = (_Float16 *) grp;
        hds[2u * (blockIdx.x & 3u)]      = (_Float16) d;
        hds[2u * (blockIdx.x & 3u) + 1u] = (_Float16) s;
    }
}

}  // namespace

// Bindings: q8_1_x4 activation, gate weight, up weight, f32 output, q8_1_x4 output (unused when
// publish_q8 == 0). Parameters: input size K (multiple of 256), output size N (multiple of 32;
// of 128 when publish_q8), publish_q8 (0/1). Grid: N / 32 workgroups of 32 * WAVES threads.
#define DENSE_KQ_SWIGLU(NAME, GF, UF, RPW, WAVES, W, U)                                                             \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                \
    NAME(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up, \
         float * __restrict__ out, uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N, uint32_t publish_q8) { \
        kq_swiglu_q8_decode<GF, UF, RPW, WAVES, W, U>(act, gate, up, out, out_q8, K, N, publish_q8);               \
    }

// Chosen by a sweep on Qwen3 0.6B/4B/8B gate/up shapes (rows per wave 1..8, 8 or 16 lanes per
// block, 1..3 blocks per lane per step): one row of gate and up per wave, 32 waves, 3 blocks per
// step was fastest on all three (gfx1151).
DENSE_KQ_SWIGLU(dense_q4k_swiglu_q8_decode, kQ4K, kQ4K, 1, 32, 4, 3)
DENSE_KQ_SWIGLU(dense_q5k_swiglu_q8_decode, kQ5K, kQ5K, 1, 32, 4, 3)
DENSE_KQ_SWIGLU(dense_q4k_q5k_swiglu_q8_decode, kQ4K, kQ5K, 1, 32, 4, 3)
DENSE_KQ_SWIGLU(dense_q5k_q4k_swiglu_q8_decode, kQ5K, kQ4K, 1, 32, 4, 3)
