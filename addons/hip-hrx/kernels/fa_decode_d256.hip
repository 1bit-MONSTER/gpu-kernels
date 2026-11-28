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

// Decode flash attention (1..8 query tokens) for head size 256 with long f16 KV caches, grouped-query
// attention with G = Hq / Hkv query heads per KV head (template: 1, 2, 4, 6, 8, 12), optionally followed
// by the output gate of Qwen3.5 / Qwen3.8 gated attention:
//
//   out[h] = softmax(scale * q[h] . K[kvh]^T + mask) V[kvh]          kvh = h / G
//   out[h] *= sigmoid(gate[h])                                         (GATE variants)
//
// Split-K: grid T x Hkv x S (T = query tokens, 1 for plain decode, 2..8 for a speculative-decoding verify
// batch, each with its own mask row), workgroup (t, kvh, s) covers KV tokens [s C, s C + C) for all G query
// heads of KV head kvh, so each K/V row is read once per query token for the whole group; t is the fastest
// grid index, so the T workgroups of one chunk run back to back and share it through the caches. With S > 1 every workgroup stores
// its partial (max, sum, unnormalized output); the last of the S workgroups of a KV head (per-KV-head
// completion counter, zeroed by the runtime before every program execution) merges them in a fixed
// order (deterministic). Release fence + agent-scope acq_rel counter + acquire fence in the merging
// workgroup: the partials are global memory, so the ordering is done with agent-scope fences, not a
// workgroup barrier (see the decode-split pack-barrier race, 2026-09-27).
//
// 128 threads (4 waves), 16 KB LDS:
//  - scores: 16 lanes per token (two 16-byte K loads per lane, 16 dims), q of all G heads in
//    registers as f16 pairs (v_dot2_f32_f16, f32 accumulation; ggml's CPU flash attention also rounds
//    q to f16 before the K dot), 4 DPP steps per head to sum the 16 lanes;
//  - values: wave w owns dims [64 w, 64 w + 64), 8 lanes x 16 bytes per V row slice, 4 tokens per
//    wave step; the 4 token slots are summed with one DPP and one permlanex16 step, no cross-wave
//    reduction through LDS.
//
// Bounds (the matcher checks each before dispatch):
//  - K: kvh * k_head_stride + j * k_row_stride + 256 halves, j < n_kv (tail tokens clamp to the last
//    valid one), inside the K view; V likewise; mask: (T-1) * mask_row_stride + n_kv halves;
//    q: (T-1) * q_tok_stride + (Hq-1) * q_head_stride + 256 floats; gate: (T-1) * gate_tok_stride +
//    (Hq-1) * gate_head_stride + 256 floats; out: T * Hq * 256 floats;
//  - partial_ml: T * Hq * S * 2 floats, partial_o: T * Hq * S * 256 floats, counters: T * Hkv words;
//  - LDS: scores C * GP <= 4096 floats (C <= 512; C <= 320 at G = 12, GP = 12), merge weights G * S <= 4096 floats.
//  - G <= 16: the score loop gives query head g to lane g of each 16-lane token group.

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
        // DPP row_xmask:M (lanes within a row of 16)
        return __builtin_bit_cast(float, __builtin_amdgcn_update_dpp(0, __builtin_bit_cast(int, v), 0x160 | M, 0xF, 0xF, false));
    }
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

template <uint32_t G, bool GATE>
__device__ __forceinline__ void fa_d256(const float * __restrict__ q, const uint16_t * __restrict__ k,
                                        const uint16_t * __restrict__ v, const uint16_t * __restrict__ mask,
                                        const float * __restrict__ gate, float * out, float * partial_ml,
                                        float * partial_o, uint32_t * counters, uint32_t n_kv, uint32_t Hkv,
                                        uint32_t scale_bits, uint32_t q_head_stride, uint32_t k_row_stride,
                                        uint32_t k_head_stride, uint32_t v_row_stride, uint32_t v_head_stride,
                                        uint32_t gate_head_stride, uint32_t C, uint32_t S, uint32_t block,
                                        uint32_t skip) {
    static_assert(G >= 1 && G <= 16, "one score lane per query head of the group");
    constexpr uint32_t GP = (G + 3u) / 4u * 4u;  // score row stride: float4 reads in the value loop (4, 8, 12)
    __shared__ __attribute__((aligned(16))) float buf[kBufF];
    __shared__ float    stat_m[16], stat_l[16];
    __shared__ uint32_t last;
    __shared__ uint8_t  live[512];  // live[tt]: the token's mask is not -inf (C <= 512)

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t kvh   = block % Hkv;
    const uint32_t s     = block / Hkv;
    const uint32_t h0    = kvh * G;
    const uint32_t t0    = s * C;
    const uint32_t tn    = min(C, n_kv - t0);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    // ---- scores: 16 lanes per token, lane j holds dims 16 j .. 16 j + 15
    const uint32_t j  = lane & 15u;
    const uint32_t to = lane >> 4;  // token within the wave step (0..1)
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
    float *                sc    = buf;  // [C][GP]
    const uint16_t *       kbase = k + (size_t) kvh * k_head_stride + 16u * j;
    constexpr uint32_t     U     = 4;
    constexpr uint32_t     STEP  = kWaves * 2u;
    for (uint32_t tb = 0; tb < tn; tb += STEP * U) {
        uint4 kr[U][2];
        float mk[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t tt = tb + u * STEP + wave * 2u + to;
            const uint32_t t  = t0 + min(tt, tn - 1u);
            mk[u]             = half_lo(mask[t]);
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            // a -inf mask cell scores -inf whatever K holds: with skip set its K row is not read (zeros instead), so
            // the cost follows the live cells of a sparse (QSA) mask; the scores are the same either way
            const uint32_t tt = tb + u * STEP + wave * 2u + to;
            const uint32_t t  = t0 + min(tt, tn - 1u);
            if (skip == 0u || mk[u] != -INFINITY) {
                const uint4 * p = (const uint4 *) (kbase + (size_t) t * k_row_stride);
                kr[u][0]        = p[0];
                kr[u][1]        = p[1];
            } else {
                kr[u][0] = make_uint4(0u, 0u, 0u, 0u);
                kr[u][1] = make_uint4(0u, 0u, 0u, 0u);
            }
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
                sc[tt * GP + j] = x * scale + mk[u];
            }
            if (tt < tn && j == 0u) {
                live[tt] = mk[u] != -INFINITY ? 1u : 0u;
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

    // ---- values: wave w owns dims 64 w .. 64 w + 63; lane dl holds 8 of them, ts is the token slot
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
            const uint32_t tt = tb + 4u * u + ts;
            // a -inf cell has p = exp(-inf - m) = 0 for every head, so its V row adds exactly 0: with skip set it is
            // not read (zeros), and neither is the clamped row past the chunk end, whose p is 0 too
            if (tt < tn && (skip == 0u || live[tt] != 0u)) {
                vr[u] = *(const uint4 *) (vbase + (size_t) (t0 + tt) * v_row_stride);
            } else if (skip == 0u) {
                vr[u] = *(const uint4 *) (vbase + (size_t) (t0 + tn - 1u) * v_row_stride);
            } else {
                vr[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
#pragma unroll
        for (uint32_t u = 0; u < UV; ++u) {
            const uint32_t tt = tb + 4u * u + ts;
            float          p[GP];
            if (tt < tn) {
#pragma unroll
                for (uint32_t g = 0; g < GP; g += 4) {
                    const float4 x = *(const float4 *) &sc[tt * GP + g];
                    p[g] = x.x; p[g + 1] = x.y; p[g + 2] = x.z; p[g + 3] = x.w;
                }
            } else {
#pragma unroll
                for (uint32_t g = 0; g < GP; ++g) {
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
    // sum the four token slots (lanes dl, dl + 8, dl + 16, dl + 24)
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
                    float x = acc[g][i] * inv;
                    if constexpr (GATE) {
                        x *= sigmoidf(gate[(size_t) (h0 + g) * gate_head_stride + dim + i]);
                    }
                    r[i] = x;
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
        partial_ml[((h0 + tid) * S + s) * 2u]      = stat_m[tid];
        partial_ml[((h0 + tid) * S + s) * 2u + 1u] = stat_l[tid];
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (tid == 0) {
        const uint32_t old = __hip_atomic_fetch_add(&counters[kvh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        last               = old == S - 1u ? 1u : 0u;
    }
    __syncthreads();
    if (last == 0u) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    // ---- merge (last workgroup of this KV head): weights exp(m_s - max) per head in LDS, then
    // every thread sums 8 dims of one head over all S partials in order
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
            float x = a[i] * inv;
            if constexpr (GATE) {
                x *= sigmoidf(gate[(size_t) (h0 + g) * gate_head_stride + d0 + i]);
            }
            r[i] = x;
        }
        float4 * dst = (float4 *) &out[(size_t) (h0 + g) * kD + d0];
        dst[0]       = make_float4(r[0], r[1], r[2], r[3]);
        dst[1]       = make_float4(r[4], r[5], r[6], r[7]);
    }
}

}  // namespace

// Bindings: q (f32), k / v cache views (f16), mask (f16 [n_kv, >= T]), gate (f32, read by the _gate kernels only;
// the plain ones are given q there), out (f32 [256, Hq, T]), partial_ml (f32 [T][Hq][S][2]), partial_o (f32
// [T][Hq][S][256]), counters (u32 [T][Hkv], zero at entry). Parameters: n_kv, Hq, Hkv, scale (f32 bits), then strides
// in elements: q head, K token, K head, V token, V head, gate head; chunk C (multiple of 32, <= 512), splits
// S = ceil(n_kv / C); T and the per-query-token strides of q, mask and gate.
#define FA_D256(NAME, G, GATE)                                                                                      \
    extern "C" __global__ void __launch_bounds__(kThreads)                                                          \
    HRX_SYM(NAME)(const float * __restrict__ q, const uint16_t * __restrict__ k, const uint16_t * __restrict__ v,            \
         const uint16_t * __restrict__ mask, const float * __restrict__ gate, float * out, float * partial_ml,      \
         float * partial_o, uint32_t * counters, uint32_t n_kv, uint32_t Hq, uint32_t Hkv, uint32_t scale_bits,     \
         uint32_t q_head_stride, uint32_t k_row_stride, uint32_t k_head_stride, uint32_t v_row_stride,              \
         uint32_t v_head_stride, uint32_t gate_head_stride, uint32_t C, uint32_t S, uint32_t T,                     \
         uint32_t q_tok_stride, uint32_t mask_row_stride, uint32_t gate_tok_stride, uint32_t skip) {                \
        const uint32_t t = blockIdx.x % T;                                                                          \
        fa_d256<G, GATE>(q + (size_t) t * q_tok_stride, k, v, mask + (size_t) t * mask_row_stride,                  \
                         gate + (size_t) t * gate_tok_stride, out + (size_t) t * Hq * kD,                           \
                         partial_ml + (size_t) t * Hq * S * 2u, partial_o + (size_t) t * Hq * S * kD,               \
                         counters + (size_t) t * Hkv, n_kv, Hkv, scale_bits, q_head_stride, k_row_stride,           \
                         k_head_stride, v_row_stride, v_head_stride, gate_head_stride, C, S, blockIdx.x / T, skip); \
    }

FA_D256(fa_decode_d256_g1, 1, false)
FA_D256(fa_decode_d256_g2, 2, false)
FA_D256(fa_decode_d256_g4, 4, false)
FA_D256(fa_decode_d256_g6, 6, false)
FA_D256(fa_decode_d256_g8, 8, false)
FA_D256(fa_decode_d256_g12, 12, false)
FA_D256(fa_decode_d256_g1_gate, 1, true)
FA_D256(fa_decode_d256_g2_gate, 2, true)
FA_D256(fa_decode_d256_g4_gate, 4, true)
FA_D256(fa_decode_d256_g6_gate, 6, true)
FA_D256(fa_decode_d256_g8_gate, 8, true)
FA_D256(fa_decode_d256_g12_gate, 12, true)
