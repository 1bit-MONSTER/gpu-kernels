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

// Sparse (index-list) decode flash attention for head size 256, f16 K/V cache: instead of attending over the whole
// cache with a mask, it attends over exactly the `n_sel` cells named by an index list, which for the QSA layers of
// Qwen3.8-Flash-Next (qwen4exp) is what the mask already says:
//
//   out[h] = softmax(scale * q[h] . K[idx[u]]^T + mask[idx[u]]) V[idx[u]]        u in [0, n_sel),  kvh = h / G_all
//
// src/models/qwen4exp.cpp:1024-1051 builds the QSA mask as fill(-inf) + set_rows(0 at the top_k selection) + the
// causal mask kq_mask, i.e. the effective mask of a selected cell u is exactly kq_mask[idx[u]] and every unselected
// cell is -inf. Reading the original kq_mask per selected cell is therefore the same function for ANY mask (a
// padding or window mask stays honoured), not only for the all-zero causal mask of a single-token decode, which is
// what makes this safe to claim on a pattern rather than on a value assumption. The equivalence is proved in
// ~/wt/hrx-probe/qsa_attn_check.cpp (dense-with-mask vs list-only: 3e-15 relative, 9 shapes), including cases whose
// selected cells are masked out.
//
// Why it exists: the dense path reads the WHOLE cache for 2051 finite cells. At 18,816 tokens that is 38.5 MB of
// K+V per layer per step measured at 807 us (common.flash_attention_decode_split_next_q8, TATTN-STATE
// 2026-11-02T17:52); this kernel reads 4.2 MB per KV head and is the reason the QSA decode step can be cheaper than
// the cache length. Head-grouped because Flash-Next's GQA is 24 query / 2 KV heads = G 12, which no other kernel in
// this add-on accepts (fa_decode_d256 is limited to G in {1,2,4,6,8} by its score tile): G heads share one workgroup,
// so a KV row is read once per group instead of once per head.
//
// Split-K: grid (hkv * groups, S) where groups = (Hq / Hkv) / G, workgroup (group, s) covers selection entries
// [s C, s C + C). With S > 1
// every workgroup stores its partial (max, sum, unnormalized output) into the head-major arrays; the last of the S
// workgroups of a group (per-group completion counter, zeroed by the runtime before every program execution) merges
// them in a fixed order, so the result is deterministic run to run. Agent-scope fences around the counter, not a
// workgroup barrier (the decode-split pack-barrier race, 2026-09-27).
//
// 128 threads (4 waves), <= 16 KB LDS:
//  - scores: 16 lanes per selection entry (two 16-byte K loads per lane, 16 dims), q of all G heads in registers as
//    f16 pairs (v_dot2_f32_f16, f32 accumulate - ggml's CPU flash attention rounds q to f16 as well), 4 DPP steps per
//    head to sum the 16 lanes;
//  - values: wave w owns dims [64 w, 64 w + 64), 8 lanes x 16 bytes per V row, 4 entries per wave step, accumulated
//    into G x 8 floats; the 4 entry slots are summed with one DPP and one permlanex16 step, no cross-wave reduction.
//
// Bounds (the matcher checks each before dispatch; the kernel additionally clamps every gathered row to n_kv - 1 so a
// malformed index list cannot read outside the cache view and fault the device):
//  - idx: n_sel words, every value < n_kv (clamped anyway); k: kvh * k_head_stride + (n_kv-1) * k_row_stride + 256
//    halves inside the K view, v likewise; mask: mask_row * mask_row_stride + n_kv halves inside the mask view;
//    q: (h0 + G - 1) * q_head_stride + 256 floats; out: G_all * 256 floats;
//  - partial_ml: G_all * S * 2 floats, partial_o: G_all * S * 256 floats, counters: hkv * (G_all / G) words;
//  - LDS: scores C * GP <= 4096 floats (C <= 512 with GP = G), merge weights G * S <= 4096 floats.

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

using namespace kqd;

constexpr uint32_t kD       = 256;
constexpr uint32_t kThreads = 128;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kBufF    = 4096;

typedef _Float16 half2_t __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float h2f(uint32_t w, int hi) {
    return hi ? half_hi(w) : half_lo(w);
}

__device__ __forceinline__ uint32_t pack_h2(float a, float b) {
    const half2_t h = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, h);
}

__device__ __forceinline__ float dot2(uint32_t a, uint32_t b, float c) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(half2_t, a), __builtin_bit_cast(half2_t, b), c, false);
}

template <int M> __device__ __forceinline__ float xor_lane(float v) {
    if constexpr (M == 16) {
        return __builtin_bit_cast(float, __builtin_amdgcn_permlanex16(__builtin_bit_cast(int, v), __builtin_bit_cast(int, v),
                                                                      0x76543210, 0xfedcba98, false, false));
    } else {
        return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | M, 0xF, 0xF, false));
    }
}

// One workgroup of the split: G query heads of one KV head, selection entries [s C, s C + C).
template <uint32_t G>
__device__ __forceinline__ void qsa_attn(const float * __restrict__ q, const uint16_t * __restrict__ k,
                                         const uint16_t * __restrict__ v, const float * __restrict__ mask,
                                         const uint32_t * __restrict__ idx, float * out, float * partial_ml,
                                         float * partial_o, uint32_t * counters, uint32_t n_sel, uint32_t n_kv,
                                         uint32_t hkv, uint32_t g_per_kv, uint32_t scale_bits,
                                         uint32_t q_head_stride, uint32_t k_row_stride, uint32_t k_head_stride,
                                         uint32_t v_row_stride, uint32_t v_head_stride, uint32_t mask_row_stride,
                                         uint32_t C, uint32_t S, uint32_t mask_row) {
    constexpr uint32_t GP = G;  // score tile stride: G heads written as one float4 per entry
    static_assert(GP == 4, "the score tile is a float4 per selection entry, so G is instantiated at 4 only");

    __shared__ __attribute__((aligned(16))) float buf[kBufF];
    __shared__ float    stat_m[8], stat_l[8];
    __shared__ uint32_t last;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t groups = g_per_kv / G;  // head-groups per KV head (g_per_kv = Hq / Hkv = groups * G)
    const uint32_t gid    = blockIdx.x;    // head-group: kvh = gid / groups, head chunk = gid % groups
    const uint32_t s      = blockIdx.y;    // split over the selection list
    const uint32_t kvh   = gid / groups;
    const uint32_t h0    = kvh * g_per_kv + (gid % groups) * G;
    const uint32_t t0    = s * C;
    const uint32_t tn    = min(C, n_sel - t0);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    // ---- scores: 16 lanes per selection entry, lane j holds dims 16 j .. 16 j + 15
    const uint32_t j  = lane & 15u;
    const uint32_t to = lane >> 4;  // entry within the wave step (0..1)
    uint32_t       qh[G][8];
#pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
        const float * qp = q + (size_t) (h0 + g) * q_head_stride + 16u * j;
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const float4 x  = *(const float4 *) (qp + 4u * i);
            qh[g][2 * i]     = pack_h2(x.x, x.y);
            qh[g][2 * i + 1] = pack_h2(x.z, x.w);
        }
    }
    float *            sc    = buf;  // [C][GP]
    const uint16_t *   kbase = k + (size_t) kvh * k_head_stride + 16u * j;
    constexpr uint32_t U     = 4;
    constexpr uint32_t STEP  = kWaves * 2u;
    const float * mbase = mask + (size_t) mask_row * mask_row_stride;
    for (uint32_t tb = 0; tb < tn; tb += STEP * U) {
        uint4    kr[U][2];
        uint32_t rr[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t tt  = tb + u * STEP + wave * 2u + to;
            // clamp both the entry and the gathered row: a malformed list must not read outside the cache
            const uint32_t row = min(idx[t0 + min(tt, tn - 1u)], n_kv - 1u);
            const uint4 *  p   = (const uint4 *) (kbase + (size_t) row * k_row_stride);
            kr[u][0]           = p[0];
            kr[u][1]           = p[1];
            rr[u]              = row;
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t tt   = tb + u * STEP + wave * 2u + to;
            const uint32_t w[8] = { kr[u][0].x, kr[u][0].y, kr[u][0].z, kr[u][0].w,
                                    kr[u][1].x, kr[u][1].y, kr[u][1].z, kr[u][1].w };
            float          d[G];
#pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                float a = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    a = dot2(qh[g][i], w[i], a);
                }
                a += xor_lane<8>(a);
                a += xor_lane<4>(a);
                a += xor_lane<2>(a);
                a += xor_lane<1>(a);
                d[g] = a;
            }
            if (tt < tn && j < G) {
                float x = d[0];
#pragma unroll
                for (uint32_t g = 1; g < G; ++g) {
                    x = j == g ? d[g] : x;
                }
                // the dense path's rebuilt mask is (selected ? 0 : -inf) + kq_mask, so a selected cell's mask
                // value is kq_mask[row] and that is exactly what the score must add
                sc[tt * GP + j] = x * scale + mbase[rr[u]];
            }
        }
    }
    __syncthreads();

    // ---- softmax statistics of this chunk: wave w takes heads w, w + 4
    for (uint32_t g = wave; g < G; g += kWaves) {
        float m = -INFINITY;
        for (uint32_t tt = lane; tt < tn; tt += 32u) {
            m = fmaxf(m, sc[tt * GP + g]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor(m, o, 32));
        }
        float l = 0.0f;
        for (uint32_t tt = lane; tt < tn; tt += 32u) {
            const float p = m == -INFINITY ? 0.0f : __expf(sc[tt * GP + g] - m);
            sc[tt * GP + g] = p;
            l += p;
        }
        l = wave_sum(l);
        if (lane == 0) {
            stat_m[g] = m;
            stat_l[g] = l;
        }
    }
    __syncthreads();

    // ---- values: wave w owns dims 64 w .. 64 w + 63; lane dl holds 8 of them, ts is the entry slot
    const uint32_t dl  = lane & 7u;
    const uint32_t ts  = lane >> 3;
    const uint32_t dim = 64u * wave + 8u * dl;
    float          acc[G][8];
#pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[g][i] = 0.0f;
        }
    }
    const uint16_t *   vbase = v + (size_t) kvh * v_head_stride + dim;
    constexpr uint32_t UV    = 8;
    for (uint32_t tb = 0; tb < tn; tb += 4u * UV) {
        uint4 vr[UV];
#pragma unroll
        for (uint32_t u = 0; u < UV; ++u) {
            const uint32_t tt  = tb + 4u * u + ts;
            const uint32_t row = min(idx[t0 + min(tt, tn - 1u)], n_kv - 1u);
            vr[u] = *(const uint4 *) (vbase + (size_t) row * v_row_stride);
        }
#pragma unroll
        for (uint32_t u = 0; u < UV; ++u) {
            const uint32_t tt = tb + 4u * u + ts;
            float          p[GP];
            if (tt < tn) {
                const float4 x = *(const float4 *) &sc[tt * GP];
#pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    p[g] = g == 0 ? x.x : g == 1 ? x.y : g == 2 ? x.z : x.w;
                }
            } else {
#pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    p[g] = 0.0f;
                }
            }
            const uint32_t w[4] = { vr[u].x, vr[u].y, vr[u].z, vr[u].w };
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float vv = h2f(w[i >> 1], i & 1);
#pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    acc[g][i] = fmaf(p[g], vv, acc[g][i]);
                }
            }
        }
    }
    // sum the four entry slots (lanes dl, dl + 8, dl + 16, dl + 24)
#pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[g][i] += xor_lane<8>(acc[g][i]);
            acc[g][i] += xor_lane<16>(acc[g][i]);
        }
    }

    if (S == 1u) {
        if (ts == 0u) {
#pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                const float inv = stat_l[g] > 0.0f ? 1.0f / stat_l[g] : 0.0f;
                float       r[8];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    r[i] = acc[g][i] * inv;
                }
                float4 * dst = (float4 *) &out[(size_t) (h0 + g) * kD + dim];
                dst[0]       = make_float4(r[0], r[1], r[2], r[3]);
                dst[1]       = make_float4(r[4], r[5], r[6], r[7]);
            }
        }
        return;
    }

    if (ts == 0u) {
#pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float4 * dst = (float4 *) &partial_o[((size_t) (h0 + g) * S + s) * kD + dim];
            dst[0]       = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            dst[1]       = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
        }
    }
    if (tid < G) {
        partial_ml[((size_t) (h0 + tid) * S + s) * 2u]      = stat_m[tid];
        partial_ml[((size_t) (h0 + tid) * S + s) * 2u + 1u] = stat_l[tid];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0) {
        const uint32_t old = __hip_atomic_fetch_add(&counters[gid], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last               = old == S - 1u ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // ---- merge (last workgroup of this head-group): weights exp(m_s - max) per head in LDS, then every thread sums
    // 8 dims of one head over all S partials in order
    float * wts = buf;  // [G][S]; the score tile is dead (every wave passed the barrier above)
    for (uint32_t g = wave; g < G; g += kWaves) {
        const float * ml = partial_ml + (size_t) (h0 + g) * S * 2u;
        float         mm = -INFINITY;
        for (uint32_t jj = lane; jj < S; jj += 32u) {
            mm = fmaxf(mm, ml[jj * 2u]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            mm = fmaxf(mm, __shfl_xor(mm, o, 32));
        }
        float ll = 0.0f;
        for (uint32_t jj = lane; jj < S; jj += 32u) {
            const float mj = ml[jj * 2u];
            const float wj = mj == -INFINITY ? 0.0f : __expf(mj - mm);
            wts[g * S + jj] = wj;
            ll += wj * ml[jj * 2u + 1u];
        }
        ll = wave_sum(ll);
        if (lane == 0) {
            stat_l[g] = ll;
        }
    }
    __syncthreads();
    for (uint32_t item = tid; item < G * 32u; item += kThreads) {
        const uint32_t g  = item >> 5;
        const uint32_t d0 = 8u * (item & 31u);
        const float *  po = partial_o + (size_t) (h0 + g) * S * kD + d0;
        const float *  wg = wts + g * S;
        float          a[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        uint32_t       jj   = 0;
        for (; jj + 4u <= S; jj += 4u) {
            float4 x[4][2];
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                x[u][0] = *(const float4 *) (po + (size_t) (jj + u) * kD);
                x[u][1] = *(const float4 *) (po + (size_t) (jj + u) * kD + 4);
            }
#pragma unroll
            for (uint32_t u = 0; u < 4; ++u) {
                const float wj = wg[jj + u];
                a[0] += wj * x[u][0].x; a[1] += wj * x[u][0].y; a[2] += wj * x[u][0].z; a[3] += wj * x[u][0].w;
                a[4] += wj * x[u][1].x; a[5] += wj * x[u][1].y; a[6] += wj * x[u][1].z; a[7] += wj * x[u][1].w;
            }
        }
        for (; jj < S; ++jj) {
            const float4 x0 = *(const float4 *) (po + (size_t) jj * kD);
            const float4 x1 = *(const float4 *) (po + (size_t) jj * kD + 4);
            const float  wj = wg[jj];
            a[0] += wj * x0.x; a[1] += wj * x0.y; a[2] += wj * x0.z; a[3] += wj * x0.w;
            a[4] += wj * x1.x; a[5] += wj * x1.y; a[6] += wj * x1.z; a[7] += wj * x1.w;
        }
        const float inv = stat_l[g] > 0.0f ? 1.0f / stat_l[g] : 0.0f;
        float       r[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r[i] = a[i] * inv;
        }
        float4 * dst = (float4 *) &out[(size_t) (h0 + g) * kD + d0];
        dst[0]       = make_float4(r[0], r[1], r[2], r[3]);
        dst[1]       = make_float4(r[4], r[5], r[6], r[7]);
    }
}

}  // namespace

// Bindings: q (f32 [D, Hq]), k / v cache views (f16 [D, n_kv, Hkv]), mask (f32 [n_kv, n_batch] - the ORIGINAL
// kq_mask, read per selected cell, row `mask_row`), idx (u32 [n_sel], values < n_kv), out (f32 [D, Hq]), partial_ml
// (f32 [Hq][S][2]), partial_o (f32 [Hq][S][256]), counters (u32 [Hkv][G_all/G], zero at entry). Parameters:
// n_sel, n_kv, Hkv, heads per KV head (G_all = Hq / Hkv), scale (f32 bits), then strides in elements: q head, K row,
// K head, V row, V head, mask row; chunk C (multiple of 32, <= 512), splits S = ceil(n_sel / C), and mask_row (which
// query token's mask row this dispatch applies; 0 for a T=1 decode).
// The mask is f32: qwen4exp's kq_mask is F32 in the runnable configuration (and build_attn_qsa itself casts an f16
// mask up to F32 before the rebuild), so the matcher requires f32 and declines anything else.
#define QSA_ATTN(NAME, G)                                                                                          \
    extern "C" __global__ void __launch_bounds__(kThreads) HRX_SYM(NAME)(                                      \
         const float * __restrict__ q, const uint16_t * __restrict__ k, const uint16_t * __restrict__ v,           \
         const float * __restrict__ mask, const uint32_t * __restrict__ idx, float * out, float * partial_ml,      \
         float * partial_o, uint32_t * counters, uint32_t n_sel, uint32_t n_kv, uint32_t hkv, uint32_t g_per_kv,   \
         uint32_t scale_bits, uint32_t q_head_stride, uint32_t k_row_stride, uint32_t k_head_stride,               \
         uint32_t v_row_stride, uint32_t v_head_stride, uint32_t mask_row_stride, uint32_t C, uint32_t S,          \
         uint32_t mask_row) {                                                                                      \
        qsa_attn<G>(q, k, v, mask, idx, out, partial_ml, partial_o, counters, n_sel, n_kv, hkv, g_per_kv,           \
                    scale_bits, q_head_stride, k_row_stride, k_head_stride, v_row_stride, v_head_stride,            \
                    mask_row_stride, C, S, mask_row);                                                             \
    }

// G = 4 only: it is what Flash-Next's geometry needs (12 heads per KV head -> three groups of 4), and the score tile
// is one float4 per selection entry, so a G of 2/6/8 would need a padded or two-float4 tile for no user.
QSA_ATTN(qsa_attn_select_g4, 4)
