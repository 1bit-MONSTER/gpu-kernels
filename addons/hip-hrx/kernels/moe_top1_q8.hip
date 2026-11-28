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

// One-token MUL_MAT_ID with a single routed expert (top-1 MoE, e.g. ZAYA1), for the HRX backend.
//
//   swiglu: out[r] = silu(gate_e[r] . x) * (up_e[r] . x)   gate and up rows of one stacked tensor
//   down:   out[r] = scale * (w_e[r] . x)                    scale = the routing weight (optional)
//
// e = ids[0], clamped to [0, expert_count). Weights are unmodified GGUF expert tensors
// [expert][rows][K/256 blocks] (Q4_K 144-byte or Q6_K 210-byte blocks). The activation is the
// block_q8_1_x4 copy of x (per 128 values: halves d0 s0 d1 s1 d2 s2 d3 s3, then 128 int8), read
// straight from global memory by every workgroup, so there is no per-workgroup staging.
//
// Lanes: 8 lanes share a 256-weight block, each lane takes 32 weights; a wave covers 4 blocks
// per step and RPW rows at a time; WAVES waves per workgroup, RPW * WAVES rows per workgroup.
// The swiglu kernel can also publish its output as block_q8_1_x4 (for the down projection); it
// then needs rows per workgroup to be a multiple of 32.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include "zaya_fmt.h"

namespace moe_top1 {

__device__ __forceinline__ float half_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

__device__ __forceinline__ int dot_su(uint32_t a_signed, uint32_t b_unsigned, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a_signed, false, (int) b_unsigned, c, false);
}

__device__ __forceinline__ int dot_ss(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, c, false);
}

__device__ __forceinline__ uint32_t ld32(const uint8_t * p) {
    uint32_t v;
    __builtin_memcpy(&v, __builtin_assume_aligned(p, 4), 4);
    return v;
}

// 8 bytes at a 2-byte aligned address: three aligned dword loads and a byte realign.
__device__ __forceinline__ uint2 ld64_a2(const uint8_t * p) {
    const uint32_t  shift = (uint32_t) (uintptr_t) p & 3u;
    const uint8_t * a     = p - shift;
    const uint32_t  w0 = ld32(a), w1 = ld32(a + 4), w2 = ld32(a + 8);
    return make_uint2(__builtin_amdgcn_alignbyte(w1, w0, shift), __builtin_amdgcn_alignbyte(w2, w1, shift));
}

__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// ---- formats: lane_dot(block, act group base for this block, lane index j in 0..7) -------------

struct Q4K {
    static constexpr uint32_t kBlockBytes = 144;  // f16 d, f16 dmin, scales[12], qs[128]

    // Lane j: 16 code bytes at 16 + 16 j: sub-blocks 2c (low nibbles) and 2c + 1 (high nibbles),
    // c = j >> 1, positions 16 (j & 1) .. + 15 of each. The 64 values live in q8 group c >> 1.
    __device__ __forceinline__ static float lane_dot(const uint8_t * blk, const uint8_t * act, uint32_t j) {
        const uint4    hdr = *(const uint4 *) blk;
        const uint4    q   = *(const uint4 *) (blk + 16 + 16 * j);
        const uint32_t c   = j >> 1;
        const uint32_t h   = j & 1u;
        const uint8_t * grp = act + (c >> 1) * 144u;              // q8 group of these 64 values
        const uint32_t  sub = 2u * (c & 1u);                      // sub-block index within the group
        const uint2     ds  = *(const uint2 *) (grp + 4u * sub);  // d_lo s_lo d_hi s_hi
        const uint4     alo = *(const uint4 *) (grp + 16u + 32u * sub + 16u * h);
        const uint4     ahi = *(const uint4 *) (grp + 16u + 32u * (sub + 1u) + 16u * h);
        const uint32_t  qw[4] = { q.x, q.y, q.z, q.w };
        const uint32_t  al[4] = { alo.x, alo.y, alo.z, alo.w };
        const uint32_t  ah[4] = { ahi.x, ahi.y, ahi.z, ahi.w };
        int             i_lo = 0, i_hi = 0;
        int             a_lo = 0, a_hi = 0;  // this lane's 16 activation codes per sub-block, summed (gpu-kernels#125)
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            i_lo = dot_su(al[w], qw[w] & 0x0F0F0F0Fu, i_lo);
            i_hi = dot_su(ah[w], (qw[w] >> 4) & 0x0F0F0F0Fu, i_hi);
            a_lo = dot_ss(al[w], 0x01010101u, a_lo);
            a_hi = dot_ss(ah[w], 0x01010101u, a_hi);
        }
        // 6-bit scales / mins of sub-blocks 2c, 2c + 1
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
        const float d    = half_lo(hdr.x);
        const float dmin = half_hi(hdr.x);
        const float dot  = (float) sc_lo * half_lo(ds.x) * (float) i_lo + (float) sc_hi * half_lo(ds.y) * (float) i_hi;
        // the min term needs d_act * sum(q) of the sub-block. The block_q8_1 header carries it as an f16 s, which is inf
        // once a block sums past 65504 (gpu-kernels#125: SwiGLU outputs ~3e5); each lane instead sums its own 16 codes
        // exactly and scales them by the f16 d, which holds up to amax 8.3e6. Two lanes still cover each sub-block.
        const float mins = (float) m_lo * half_lo(ds.x) * (float) a_lo + (float) m_hi * half_lo(ds.y) * (float) a_hi;
        return d * dot - dmin * mins;
    }
};

struct Q6K {
    static constexpr uint32_t kBlockBytes = 210;  // ql[128], qh[64], int8 scales[16], f16 d

    // Lane j: half n = j >> 2 (values 128 n ..), positions l0 = 8 (j & 3) .. + 7 of its four 32-value
    // groups k (values 128 n + 32 k + l). Half n is exactly q8 group n of the block.
    __device__ __forceinline__ static float lane_dot(const uint8_t * blk, const uint8_t * act, uint32_t j) {
        const uint32_t  n   = j >> 2;
        const uint32_t  l0  = 8u * (j & 3u);
        const uint2     qla = ld64_a2(blk + 64u * n + l0);
        const uint2     qlb = ld64_a2(blk + 64u * n + 32u + l0);
        const uint2     qh  = ld64_a2(blk + 128u + 32u * n + l0);
        const uint2     scw = ld64_a2(blk + 192u + 8u * n);
        const uint32_t  dw  = ld32((const uint8_t *) ((uintptr_t) (blk + 208) & ~(uintptr_t) 3));
        const float     d   = ((uintptr_t) (blk + 208) & 2) ? half_hi(dw) : half_lo(dw);
        const uint8_t * grp = act + n * 144u;
        const uint4     ds  = *(const uint4 *) grp;
        const uint32_t  dsw[4] = { ds.x, ds.y, ds.z, ds.w };
        const uint32_t  is  = l0 >> 4;
        float           acc = 0.0f;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint2    a  = *(const uint2 *) (grp + 16u + 32u * k + l0);
            const uint2    l  = (k & 1) ? qlb : qla;
            const uint32_t nb = 4u * (k >> 1);
            const uint32_t q0 = ((l.x >> nb) & 0x0F0F0F0Fu) | (((qh.x >> (2 * k)) & 0x03030303u) << 4);
            const uint32_t q1 = ((l.y >> nb) & 0x0F0F0F0Fu) | (((qh.y >> (2 * k)) & 0x03030303u) << 4);
            int dot = dot_su(a.x, q0, 0);
            dot     = dot_su(a.y, q1, dot);
            int sum = dot_ss(a.x, 0x01010101u, 0);
            sum     = dot_ss(a.y, 0x01010101u, sum);
            const uint32_t sidx = is + 2u * k;  // 0..7 within scales[8 n ..]
            const uint32_t sw   = sidx < 4 ? scw.x : scw.y;
            const float    sc   = (float) (int8_t) (sw >> (8u * (sidx & 3u)));
            acc += sc * half_lo(dsw[k]) * (float) (dot - 32 * sum);
        }
        return d * acc;
    }
};

// Q8_0 / Q4_0 / IQ4_XS (zaya_fmt.h): lane j takes values 32 j .. 32 j + 31 of the superblock.
template <int ZF> struct ZFmt {
    static constexpr uint32_t kBlockBytes = zfmt::superblock_bytes<ZF>();
    __device__ __forceinline__ static float lane_dot(const uint8_t * blk, const uint8_t * act, uint32_t j) {
        return zfmt::dot_q8<ZF>(zfmt::load_raw<ZF>(blk, j), act, j);
    }
};
using Q80   = ZFmt<zfmt::kQ80>;
using Q40   = ZFmt<zfmt::kQ40>;
using IQ4XS = ZFmt<zfmt::kIQ4XS>;

// ---- kernels ------------------------------------------------------------------------------

__device__ __forceinline__ uint32_t pick_expert(const int32_t * ids, uint32_t expert_count) {
    int32_t e = ids[0];
    e         = e < 0 ? 0 : (e >= (int32_t) expert_count ? (int32_t) expert_count - 1 : e);
    return (uint32_t) e;
}

// Rows [row0, row0 + RPW) of one expert matrix (and of a second one at up_offset rows, when SWIGLU).
template <class F, int RPW, int U, bool SWIGLU>
__device__ __forceinline__ void rows_dot(const uint8_t * __restrict__ base, size_t row_bytes, size_t up_offset_bytes,
                                         const uint8_t * __restrict__ act, uint32_t nb, uint32_t lane,
                                         float (&acc_g)[RPW], float (&acc_u)[RPW]) {
    const uint32_t j  = lane & 7u;
    const uint32_t bl = lane >> 3;  // block slot of this lane in the wave's step (0..3)
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc_g[r] = 0.0f;
        acc_u[r] = 0.0f;
    }
    for (uint32_t b0 = bl; b0 < nb; b0 += 4u * U) {
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b = b0 + 4u * k;
            if (k > 0 && b >= nb) {
                break;
            }
            const uint8_t * a = act + (size_t) b * 288u;  // two q8 groups per 256 values
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint8_t * blk = base + r * row_bytes + (size_t) b * F::kBlockBytes;
                acc_g[r] += F::lane_dot(blk, a, j);
                if constexpr (SWIGLU) {
                    acc_u[r] += F::lane_dot(blk + up_offset_bytes, a, j);
                }
            }
        }
    }
}

template <class F, int RPW, int WAVES, int U>
__device__ __forceinline__ void top1_swiglu(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w,
                                            const int32_t * __restrict__ ids, float * __restrict__ out,
                                            uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                            uint32_t expert_count, uint32_t up_offset_rows, uint32_t expert_rows,
                                            uint32_t publish_q8) {
    constexpr uint32_t kRows = RPW * WAVES;
    __shared__ float   result[kRows];
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * F::kBlockBytes;
    const uint32_t e    = pick_expert(ids, expert_count);
    const uint32_t row0 = blockIdx.x * kRows + wave * RPW;
    const uint8_t * base = w + ((size_t) e * expert_rows + row0) * row_bytes;
    float acc_g[RPW], acc_u[RPW];
    rows_dot<F, RPW, U, true>(base, row_bytes, (size_t) up_offset_rows * row_bytes, act, nb, lane, acc_g, acc_u);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float g = wave_sum(acc_g[r]);
        const float u = wave_sum(acc_u[r]);
        if (lane == (uint32_t) r) {
            result[wave * RPW + r] = g / (1.0f + __expf(-g)) * u;
        }
    }
    __syncthreads();
    if (wave >= kRows / 32u) {
        return;
    }
    const uint32_t row = blockIdx.x * kRows + wave * 32u + lane;
    const float    y   = result[wave * 32u + lane];
    out[row]           = y;
    if (publish_q8 == 0u) {
        return;
    }
    // 32 outputs = one q8_1 block: d = amax / 127, q = round(y / d), s = d * sum(q)
    float amax = fabsf(y);
    amax       = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float    d   = amax / 127.0f;
    const float    inv = d != 0.0f ? 1.0f / d : 0.0f;
    const float    q   = roundf(y * inv);
    const float    s   = wave_sum(q) * d;
    const uint32_t blk = row >> 5;
    uint8_t *      grp = out_q8 + (size_t) (blk >> 2) * 144u;
    grp[16u + 32u * (blk & 3u) + lane] = (uint8_t) (int8_t) q;
    if (lane == 0) {
        _Float16 * hds              = (_Float16 *) grp;
        hds[2u * (blk & 3u)]        = (_Float16) d;
        hds[2u * (blk & 3u) + 1u]   = (_Float16) s;
    }
}

template <class F, int RPW, int WAVES, int U>
__device__ __forceinline__ void top1_down(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w,
                                          const int32_t * __restrict__ ids, const float * __restrict__ scale,
                                          float * __restrict__ out, uint32_t K, uint32_t N, uint32_t expert_count,
                                          uint32_t use_scale) {
    constexpr uint32_t kRows = RPW * WAVES;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * F::kBlockBytes;
    const uint32_t e    = pick_expert(ids, expert_count);
    const uint32_t row0 = blockIdx.x * kRows + wave * RPW;
    const uint8_t * base = w + ((size_t) e * N + row0) * row_bytes;
    float acc[RPW], unused[RPW];
    rows_dot<F, RPW, U, false>(base, row_bytes, 0, act, nb, lane, acc, unused);
    const float sc = use_scale ? scale[0] : 1.0f;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = wave_sum(acc[r]);
        if (lane == (uint32_t) r) {
            out[row0 + r] = v * sc;
        }
    }
}

// The down projection with ZAYA's post-MoE residual scaling folded in (one output row each):
//   out[r] = (y[r] * scale * keep + b1[r]) * s1[r] + (res[r] + b2[r]) * s2[r]    (or + res[r], rr_ready)
//   rr3[r] = (out[r] + b3[r]) * s3[r]       the next layer's attention residual side (with_next)
template <class F, int RPW, int WAVES, int U>
__device__ __forceinline__ void top1_down_res(const uint8_t * __restrict__ act, const uint8_t * __restrict__ w,
                                              const int32_t * __restrict__ ids, const float * __restrict__ scale,
                                              const float * __restrict__ keep, const float * __restrict__ b1,
                                              const float * __restrict__ s1, const float * __restrict__ res,
                                              const float * __restrict__ b2, const float * __restrict__ s2,
                                              float * __restrict__ out, const float * __restrict__ b3,
                                              const float * __restrict__ s3, float * __restrict__ rr3, uint32_t K,
                                              uint32_t N, uint32_t expert_count, uint32_t rr_ready, uint32_t with_next) {
    constexpr uint32_t kRows = RPW * WAVES;
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
    const uint32_t nb   = K >> 8;
    const size_t   row_bytes = (size_t) nb * F::kBlockBytes;
    const uint32_t e    = pick_expert(ids, expert_count);
    const uint32_t row0 = blockIdx.x * kRows + wave * RPW;
    const uint8_t * base = w + ((size_t) e * N + row0) * row_bytes;
    // the epilogue operands of row row0 + lane, read early
    const uint32_t er = row0 + (lane < (uint32_t) RPW ? lane : 0u);
    const float e_b1 = b1[er], e_s1 = s1[er], e_res = res[er];
    const float e_b2 = rr_ready ? 0.0f : b2[er], e_s2 = rr_ready ? 0.0f : s2[er];
    const float e_b3 = with_next ? b3[er] : 0.0f, e_s3 = with_next ? s3[er] : 0.0f;
    const float sc = scale[0];
    const float kp = keep[0];
    float acc[RPW], unused[RPW];
    rows_dot<F, RPW, U, false>(base, row_bytes, 0, act, nb, lane, acc, unused);
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float v = wave_sum(acc[r]);
        if (lane == (uint32_t) r) {
            const uint32_t row = row0 + r;
            const float    hs  = (v * sc * kp + e_b1) * e_s1;
            const float    rr  = rr_ready ? e_res : (e_res + e_b2) * e_s2;
            const float    o   = hs + rr;
            out[row]           = o;
            if (with_next) {
                rr3[row] = (o + e_b3) * e_s3;
            }
        }
    }
}

}  // namespace moe_top1

// Bindings: q8_1_x4 activation, stacked gate_up weight, ids, f32 output, q8_1_x4 output.
// Parameters: K, N (rows of gate = rows of up), expert_count, up_offset_rows (N for a stacked
// [gate; up] tensor), expert_rows (rows per expert = 2 N), publish_q8. Grid N / (RPW * WAVES).
#define MOE_TOP1_SWIGLU(NAME, F, RPW, WAVES, U)                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                      \
    HRX_SYM(NAME)(const uint8_t * act, const uint8_t * w, const int32_t * ids, float * out, uint8_t * out_q8, uint32_t K,  \
         uint32_t N, uint32_t expert_count, uint32_t up_offset_rows, uint32_t expert_rows, uint32_t publish_q8) {  \
        moe_top1::top1_swiglu<moe_top1::F, RPW, WAVES, U>(act, w, ids, out, out_q8, K, N, expert_count,          \
                                                          up_offset_rows, expert_rows, publish_q8);               \
    }

// Bindings: q8_1_x4 activation, expert weight, ids, routing weight (f32, element 0), f32 output.
// Parameters: K, N, expert_count, use_scale. Grid N / (RPW * WAVES).
#define MOE_TOP1_DOWN(NAME, F, RPW, WAVES, U)                                                                       \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                      \
    HRX_SYM(NAME)(const uint8_t * act, const uint8_t * w, const int32_t * ids, const float * scale, float * out,          \
         uint32_t K, uint32_t N, uint32_t expert_count, uint32_t use_scale) {                                     \
        moe_top1::top1_down<moe_top1::F, RPW, WAVES, U>(act, w, ids, scale, out, K, N, expert_count, use_scale);  \
    }

// Bindings: q8_1_x4 activation, expert weight, ids, routing weight [1], keep [1], b1, s1, res, b2,
// s2 (f32 [N] each), f32 output, b3, s3, rr3 [N]. Parameters: K, N, expert_count, rr_ready (res
// already holds (res + b2) * s2; b2, s2 unread), with_next (write rr3). Grid N / (RPW * WAVES).
#define MOE_TOP1_DOWN_RES(NAME, F, RPW, WAVES, U)                                                                   \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                      \
    HRX_SYM(NAME)(const uint8_t * act, const uint8_t * w, const int32_t * ids, const float * scale, const float * keep,    \
         const float * b1, const float * s1, const float * res, const float * b2, const float * s2, float * out,  \
         const float * b3, const float * s3, float * rr3, uint32_t K, uint32_t N, uint32_t expert_count,          \
         uint32_t rr_ready, uint32_t with_next) {                                                                 \
        moe_top1::top1_down_res<moe_top1::F, RPW, WAVES, U>(act, w, ids, scale, keep, b1, s1, res, b2, s2, out,   \
                                                            b3, s3, rr3, K, N, expert_count, rr_ready, with_next); \
    }

#ifndef MOE_TOP1_SWEEP
// (rows per wave, waves, blocks per lane per step) picked by a sweep of 36 variants on ZAYA1-8B
// experts (gfx1151); the matcher mirrors rows per workgroup and threads.
MOE_TOP1_SWIGLU(moe_top1_swiglu_q4k, Q4K, 2, 16, 1)
MOE_TOP1_DOWN(moe_top1_down_q4k, Q4K, 2, 8, 2)
MOE_TOP1_DOWN(moe_top1_down_q6k, Q6K, 2, 16, 2)
MOE_TOP1_DOWN_RES(moe_top1_down_res_q4k, Q4K, 2, 8, 2)
MOE_TOP1_DOWN_RES(moe_top1_down_res_q6k, Q6K, 2, 16, 2)
// Q8_0 / Q4_0 / IQ4_XS experts (ZAYA1 Q8_0, Q4_0, IQ4_XS files) at the Q4_K geometry.
MOE_TOP1_SWIGLU(moe_top1_swiglu_q80, Q80, 2, 16, 1)
MOE_TOP1_SWIGLU(moe_top1_swiglu_q40, Q40, 2, 16, 1)
MOE_TOP1_SWIGLU(moe_top1_swiglu_iq4xs, IQ4XS, 2, 16, 1)
MOE_TOP1_DOWN(moe_top1_down_q80, Q80, 2, 8, 2)
MOE_TOP1_DOWN(moe_top1_down_q40, Q40, 2, 8, 2)
MOE_TOP1_DOWN(moe_top1_down_iq4xs, IQ4XS, 2, 8, 2)
MOE_TOP1_DOWN_RES(moe_top1_down_res_q80, Q80, 2, 8, 2)
MOE_TOP1_DOWN_RES(moe_top1_down_res_q40, Q40, 2, 8, 2)
MOE_TOP1_DOWN_RES(moe_top1_down_res_iq4xs, IQ4XS, 2, 8, 2)
#else
#include "moe_top1_sweep.inc"
#endif
