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

// Shared device code for the one-token K-quant GEMV kernels (qkv_rope_decode.hip,
// gemv_add_norm_decode.hip): Q4_K / Q6_K rows (unmodified GGUF blocks) dotted with a block_q8_1_x4
// activation (per 128 values: halves d0 s0 d1 s1 d2 s2 d3 s3, then 128 int8), and the q8_1_x4
// re-quantization of a 32-value group.
//
// Lane mapping: eight lanes share one 256-value block, so a wave covers four consecutive blocks
// per step. Q4_K: a lane reads 16 code bytes (two sub-blocks' halves) and the matching 32 int8
// activations; Q6_K: a lane reads 8 l-positions of one 128-value half (8 + 8 bytes of ql, 8 of qh:
// 32 values in four sub-blocks). Q6_K blocks (210 bytes) are only 2-byte aligned (see rows_dot's UA).
// Q4_1 (20-byte blocks of 32 values: f16 d, f16 m, 16 bytes of nibbles, w = d q + m): lane `sub` of the
// eight takes Q4_1 block 8b + sub of the 256-value group b, i.e. one q8_1 group of the activation:
// d_w d_a sum(q a) + m_w s_a with s_a = d_a sum(a), the q8_1 s half, so x is summed once per input.

#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace kqd {
constexpr uint32_t kQ4K  = 0;
constexpr uint32_t kQ6K  = 1;
constexpr uint32_t kQ41  = 2;

// Bytes per 256 weights of a format code.
__device__ __forceinline__ uint32_t group_bytes(uint32_t fmt) {
    return fmt == kQ6K ? 210u : fmt == kQ41 ? 160u : 144u;
}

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

// 8 bytes at a 2-byte aligned address.
__device__ __forceinline__ uint2 load_u64_a2(const uint8_t * p) {
    const uintptr_t  a  = (uintptr_t) p;
    const uint32_t * w  = (const uint32_t *) (a & ~(uintptr_t) 3);
    const uint32_t   w0 = w[0], w1 = w[1];
    if ((a & 2u) == 0) {
        return make_uint2(w0, w1);
    }
    const uint32_t w2 = w[2];
    return make_uint2(__builtin_amdgcn_alignbit(w1, w0, 16), __builtin_amdgcn_alignbit(w2, w1, 16));
}

// Q4_K scales and mins of sub-blocks 2j and 2j+1 from the 12 packed scale bytes (s0..s2).
__device__ __forceinline__ void q4k_scales(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t j, float & sc_lo,
                                           float & sc_hi, float & m_lo, float & m_hi) {
    const uint32_t sh = 16u * (j & 1u);
    if (j < 2u) {
        sc_lo = (float) ((s0 >> sh) & 63u);
        sc_hi = (float) ((s0 >> (sh + 8u)) & 63u);
        m_lo  = (float) ((s1 >> sh) & 63u);
        m_hi  = (float) ((s1 >> (sh + 8u)) & 63u);
    } else {
        sc_lo = (float) (((s2 >> sh) & 15u) | (((s0 >> (sh + 6u)) & 3u) << 4));
        sc_hi = (float) (((s2 >> (sh + 8u)) & 15u) | (((s0 >> (sh + 14u)) & 3u) << 4));
        m_lo  = (float) (((s2 >> (sh + 4u)) & 15u) | (((s1 >> (sh + 6u)) & 3u) << 4));
        m_hi  = (float) (((s2 >> (sh + 12u)) & 15u) | (((s1 >> (sh + 14u)) & 3u) << 4));
    }
}

// Q6_K codes (0..63) to signed bytes (code - 32), four per word.
__device__ __forceinline__ uint32_t q6_signed(uint32_t lo4, uint32_t hi2) {
    const uint32_t raw = lo4 | (hi2 << 4);                                // bytes 0..63
    return (raw ^ 0x20202020u) | (((~raw) & 0x20202020u) * 6u);          // bytes raw - 32 (two's complement)
}

// One loop step of the Q4_1 dot (see the header): NM matrices (e.g. gate and up) of RPW rows each, rows[m]
// the first row of matrix m (row stride row_bytes), sharing one load of the activation; U groups of 256
// values per lane (b0, b0 + 4, ...), groups past nb skipped.
template <int NM, int RPW, int U>
__device__ __forceinline__ void q41_step(const uint8_t * __restrict__ act, const uint8_t * const (&rows)[NM],
                                         size_t row_bytes, uint32_t nb, uint32_t b0, uint32_t sub,
                                         float (&acc)[NM][RPW]) {
    uint4    wq[U][NM][RPW];   // d|m, codes 0..11
    uint32_t wt[U][NM][RPW];   // codes 12..15
    uint4    alo[U], ahi[U];
    uint32_t ds[U];
    bool     valid[U];
#pragma unroll
    for (int k = 0; k < U; ++k) {
        const uint32_t b  = b0 + 4u * k;
        valid[k]          = k == 0 || b < nb;
        const uint32_t bs = valid[k] ? b : b0;
        const uint8_t * ag = act + (size_t) (2u * bs + (sub >> 2)) * 144u;
        ds[k]              = *(const uint32_t *) (ag + 4u * (sub & 3u));
        alo[k]             = *(const uint4 *) (ag + 16u + 32u * (sub & 3u));
        ahi[k]             = *(const uint4 *) (ag + 32u + 32u * (sub & 3u));
#pragma unroll
        for (int m = 0; m < NM; ++m) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                // 20-byte blocks are 4-byte aligned; gfx1151 runs with unaligned access enabled (see UA below)
                const uint8_t * blk = rows[m] + r * row_bytes + (size_t) (8u * bs + sub) * 20u;
                wq[k][m][r]         = *(const uint4 *) blk;
                wt[k][m][r]         = *(const uint32_t *) (blk + 16u);
            }
        }
    }
#pragma unroll
    for (int k = 0; k < U; ++k) {
        if (!valid[k]) {
            continue;
        }
        const float    da      = half_lo(ds[k]), sa = half_hi(ds[k]);
        const uint32_t a_lo[4] = { alo[k].x, alo[k].y, alo[k].z, alo[k].w };
        const uint32_t a_hi[4] = { ahi[k].x, ahi[k].y, ahi[k].z, ahi[k].w };
#pragma unroll
        for (int m = 0; m < NM; ++m) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint32_t q[4] = { wq[k][m][r].y, wq[k][m][r].z, wq[k][m][r].w, wt[k][m][r] };
                int            iq   = 0;
#pragma unroll
                for (int w = 0; w < 4; ++w) {
                    iq = __builtin_amdgcn_sudot4(true, (int) a_lo[w], false, (int) (q[w] & 0x0F0F0F0Fu), iq, false);
                    iq = __builtin_amdgcn_sudot4(true, (int) a_hi[w], false, (int) ((q[w] >> 4) & 0x0F0F0F0Fu), iq,
                                                 false);
                }
                acc[m][r] += half_lo(wq[k][m][r].x) * da * (float) iq + half_hi(wq[k][m][r].x) * sa;
            }
        }
    }
}

// RPW rows of format F, starting at w_rows (row stride row_bytes), dotted with the q8_1_x4
// activation; this lane's partial sums go to acc. U blocks per lane per loop step.
// UA (default): Q6_K fields read with direct 8-byte loads at 2-byte aligned addresses. gfx1151 under
// KFD runs with unaligned access enabled: same results as the aligned path in tools/gemv-add-norm-bench
// and 1.5-7% faster (Qwen3-0.6B/4B ffn_down). UA = false: aligned dwords + funnel shift.
template <uint32_t F, int RPW, int U, bool UA = true>
__device__ __forceinline__ void rows_dot(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w_rows,
                                         size_t row_bytes, uint32_t nb, uint32_t lane, float (&acc)[RPW]) {
    const uint32_t sub = lane & 7u;
    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += 4u * U) {
        if constexpr (F == kQ4K) {
            const uint32_t j    = sub >> 1;
            const uint32_t part = sub & 1u;
            uint4 hdr[U][RPW], codes[U][RPW], alo[U], ahi[U];
            uint2 ds[U];
            bool  valid[U];
#pragma unroll
            for (int k = 0; k < U; ++k) {
                const uint32_t b  = b0 + 4u * k;
                valid[k]          = k == 0 || b < nb;
                const uint32_t bs = valid[k] ? b : b0;
                const uint8_t * ag = act + (size_t) (2u * bs + (j >> 1)) * 144u;
                ds[k]              = *(const uint2 *) (ag + 8u * (j & 1u));
                alo[k]             = *(const uint4 *) (ag + 16u + 64u * (j & 1u) + 16u * part);
                ahi[k]             = *(const uint4 *) (ag + 16u + 64u * (j & 1u) + 16u * part + 32u);
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint8_t * blk = w_rows + r * row_bytes + (size_t) bs * 144u;
                    hdr[k][r]           = *(const uint4 *) blk;
                    codes[k][r]         = *(const uint4 *) (blk + 16u + 16u * sub);
                }
            }
#pragma unroll
            for (int k = 0; k < U; ++k) {
                if (!valid[k]) {
                    continue;
                }
                const float dlo = half_lo(ds[k].x), slo = half_hi(ds[k].x);
                const float dhi = half_lo(ds[k].y), shi = half_hi(ds[k].y);
                const uint32_t a_lo[4] = { alo[k].x, alo[k].y, alo[k].z, alo[k].w };
                const uint32_t a_hi[4] = { ahi[k].x, ahi[k].y, ahi[k].z, ahi[k].w };
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t q[4] = { codes[k][r].x, codes[k][r].y, codes[k][r].z, codes[k][r].w };
                    int            i_lo = 0, i_hi = 0;
#pragma unroll
                    for (int w = 0; w < 4; ++w) {
                        i_lo = __builtin_amdgcn_sudot4(true, (int) a_lo[w], false, (int) (q[w] & 0x0F0F0F0Fu), i_lo,
                                                       false);
                        i_hi = __builtin_amdgcn_sudot4(true, (int) a_hi[w], false,
                                                       (int) ((q[w] >> 4) & 0x0F0F0F0Fu), i_hi, false);
                    }
                    float sc_lo, sc_hi, m_lo, m_hi;
                    q4k_scales(hdr[k][r].y, hdr[k][r].z, hdr[k][r].w, j, sc_lo, sc_hi, m_lo, m_hi);
                    const float d    = half_lo(hdr[k][r].x);
                    const float dmin = half_hi(hdr[k][r].x);
                    // two lanes share each 32-value sub-block: each takes half of its min term
                    acc[r] += d * (sc_lo * dlo * (float) i_lo + sc_hi * dhi * (float) i_hi) -
                              0.5f * dmin * (m_lo * slo + m_hi * shi);
                }
            }
        } else if constexpr (F == kQ41) {
            const uint8_t * rows[1] = { w_rows };
            float(&acc1)[1][RPW]    = reinterpret_cast<float(&)[1][RPW]>(acc);
            q41_step<1, RPW, U>(act, rows, row_bytes, nb, b0, sub, acc1);
        } else {
            const uint32_t n  = sub >> 2;   // 128-value half of the block
            const uint32_t t  = sub & 3u;   // l = 8t .. 8t+7
            uint2 qla[U][RPW], qlb[U][RPW], qh[U][RPW], sc[U][RPW];
            uint16_t dw[U][RPW];
            uint4 ads[U];
            uint2 a[U][4];
            bool  valid[U];
#pragma unroll
            for (int k = 0; k < U; ++k) {
                const uint32_t b  = b0 + 4u * k;
                valid[k]          = k == 0 || b < nb;
                const uint32_t bs = valid[k] ? b : b0;
                const uint8_t * ag = act + (size_t) (2u * bs + n) * 144u;
                ads[k]             = *(const uint4 *) ag;
#pragma unroll
                for (int m = 0; m < 4; ++m) {
                    a[k][m] = *(const uint2 *) (ag + 16u + 32u * m + 8u * t);
                }
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint8_t * blk = w_rows + r * row_bytes + (size_t) bs * 210u;
                    qla[k][r]           = UA ? *(const uint2 *) (blk + 64u * n + 8u * t) : load_u64_a2(blk + 64u * n + 8u * t);
                    qlb[k][r]           = UA ? *(const uint2 *) (blk + 64u * n + 32u + 8u * t) : load_u64_a2(blk + 64u * n + 32u + 8u * t);
                    qh[k][r]            = UA ? *(const uint2 *) (blk + 128u + 32u * n + 8u * t) : load_u64_a2(blk + 128u + 32u * n + 8u * t);
                    sc[k][r]            = UA ? *(const uint2 *) (blk + 192u + 8u * n) : load_u64_a2(blk + 192u + 8u * n);
                    dw[k][r]            = *(const uint16_t *) (blk + 208u);
                }
            }
#pragma unroll
            for (int k = 0; k < U; ++k) {
                if (!valid[k]) {
                    continue;
                }
                const float da[4] = { half_lo(ads[k].x), half_lo(ads[k].y), half_lo(ads[k].z), half_lo(ads[k].w) };
#pragma unroll
                for (int r = 0; r < RPW; ++r) {
                    const uint32_t la[2] = { qla[k][r].x, qla[k][r].y };
                    const uint32_t lb[2] = { qlb[k][r].x, qlb[k][r].y };
                    const uint32_t h[2]  = { qh[k][r].x, qh[k][r].y };
                    int            is[4] = { 0, 0, 0, 0 };
#pragma unroll
                    for (int w = 0; w < 2; ++w) {
                        const uint32_t q1 = q6_signed(la[w] & 0x0F0F0F0Fu, h[w] & 0x03030303u);
                        const uint32_t q2 = q6_signed(lb[w] & 0x0F0F0F0Fu, (h[w] >> 2) & 0x03030303u);
                        const uint32_t q3 = q6_signed((la[w] >> 4) & 0x0F0F0F0Fu, (h[w] >> 4) & 0x03030303u);
                        const uint32_t q4 = q6_signed((lb[w] >> 4) & 0x0F0F0F0Fu, (h[w] >> 6) & 0x03030303u);
                        const uint32_t aw[4] = { w == 0 ? a[k][0].x : a[k][0].y, w == 0 ? a[k][1].x : a[k][1].y,
                                                 w == 0 ? a[k][2].x : a[k][2].y, w == 0 ? a[k][3].x : a[k][3].y };
                        is[0] = __builtin_amdgcn_sudot4(true, (int) aw[0], true, (int) q1, is[0], false);
                        is[1] = __builtin_amdgcn_sudot4(true, (int) aw[1], true, (int) q2, is[1], false);
                        is[2] = __builtin_amdgcn_sudot4(true, (int) aw[2], true, (int) q3, is[2], false);
                        is[3] = __builtin_amdgcn_sudot4(true, (int) aw[3], true, (int) q4, is[3], false);
                    }
                    // scales sc[8n + t/2 + 2m], m = 0..3: bytes (t/2) + 2m of the 8 loaded
                    const uint32_t s_lo = (t >> 1) ? (sc[k][r].x >> 8) : sc[k][r].x;   // bytes 0,2 -> m 0,1
                    const uint32_t s_hi = (t >> 1) ? (sc[k][r].y >> 8) : sc[k][r].y;   // bytes 4,6 -> m 2,3
                    const float    s0   = (float) (int8_t) (s_lo & 0xFFu);
                    const float    s1   = (float) (int8_t) ((s_lo >> 16) & 0xFFu);
                    const float    s2   = (float) (int8_t) (s_hi & 0xFFu);
                    const float    s3   = (float) (int8_t) ((s_hi >> 16) & 0xFFu);
                    const float    d    = (float) __builtin_bit_cast(_Float16, dw[k][r]);
                    acc[r] += d * (s0 * da[0] * (float) is[0] + s1 * da[1] * (float) is[1] +
                                   s2 * da[2] * (float) is[2] + s3 * da[3] * (float) is[3]);
                }
            }
        }
    }
}


// Quantize 32 values (one per lane) as one q8_1 block of a block_q8_1_x4 buffer: group `g` of 32
// values (d = amax / 127, q = round(y / d), s = d * sum(q)).
__device__ __forceinline__ void store_q8_1_group(uint8_t * __restrict__ q8, uint32_t g, uint32_t lane, float y) {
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
    uint8_t *   grp = q8 + (size_t) (g >> 2) * 144u;
    grp[16u + 32u * (g & 3u) + lane] = (uint8_t) (int8_t) q;
    if (lane == 0) {
        _Float16 * hds              = (_Float16 *) grp;
        hds[2u * (g & 3u)]          = (_Float16) d;
        hds[2u * (g & 3u) + 1u]     = (_Float16) s;
    }
}

}  // namespace kqd
