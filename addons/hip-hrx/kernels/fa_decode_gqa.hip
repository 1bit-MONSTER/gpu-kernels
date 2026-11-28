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

// One-token flash attention (decode) for grouped-query attention with long KV caches, head size 128,
// f16 K/V cache, f16 mask, G = Hq / Hkv query heads per KV head (template, 2..8):
//
//   out[h] = softmax(scale * q[h] . K[kvh]^T + mask) V[kvh]      kvh = h / G
//
// plus the block_q8_1_x4 copy of out. Same bindings, parameters and partial/merge contract as
// fa_decode_d128 (fa_decode.hip): grid Hkv x S, workgroup (kvh, s) covers KV tokens [s C, s C + C),
// the last of the S workgroups of a KV head (per-KV-head completion counter, zeroed by the runtime
// before every program execution) merges the partials in a fixed order.
//
// Written for Qwen3-Coder-30B-A3B decode at 30K tokens (32 query / 4 KV heads), where the existing
// kernels read K/V at 51 GB/s (Loom decode split) and 116 GB/s (fa_decode_d128). Differences:
//  - 128 threads (4 waves); q of all G heads lives in registers (16 dims per lane), so the score loop
//    reads no LDS; eight lanes share a token (two 16-byte K loads each) and the G = 8 partial dots are
//    reduce-scattered over the eight lanes (7 DPP moves instead of 24 shuffles);
//  - K and V rows for several tokens are loaded before they are used (U steps unrolled);
//  - values: half a wave per token, 16-byte V loads, p for all G heads read as float4 from a
//    token-major score tile;
//  - 16 KB of LDS (scores, then the cross-wave reduction, share one buffer).

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

using namespace kqd;

constexpr uint32_t kD       = 128;
constexpr uint32_t kThreads = 128;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kMaxC    = 512;
constexpr uint32_t kBufF    = 4096;  // floats: max(kMaxC * 8, kWaves * 8 * kD)

__device__ __forceinline__ float h2f(uint32_t w, int hi) {
    return hi ? half_hi(w) : half_lo(w);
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

template <uint32_t G, uint32_t U>
__device__ __forceinline__ void fa_gqa(const float * __restrict__ q, const uint16_t * __restrict__ k,
                                       const uint16_t * __restrict__ v, const uint16_t * __restrict__ mask, float * out,
                                       uint8_t * __restrict__ q8, float * partial_ml, float * partial_o,
                                       uint32_t * counters, uint32_t n_kv, uint32_t Hq, uint32_t Hkv,
                                       uint32_t scale_bits, uint32_t k_row_stride, uint32_t v_row_stride, uint32_t C,
                                       uint32_t S) {
    __shared__ __attribute__((aligned(16))) float buf[kBufF];
    __shared__ float    stat_m[G], stat_l[G];
    __shared__ uint32_t last;
    (void) Hq;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t kvh   = blockIdx.x % Hkv;
    const uint32_t s     = blockIdx.x / Hkv;
    const uint32_t h0    = kvh * G;
    const uint32_t t0    = s * C;
    const uint32_t tn    = min(C, n_kv - t0);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    // ---- scores: eight lanes per token, lane j of the octet holds dims 16 j .. 16 j + 15
    const uint32_t j  = lane & 7u;
    const uint32_t to = lane >> 3;  // token within the wave step (0..3)
    float          qv[G][16];
#pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
#pragma unroll
        for (uint32_t i = 0; i < 4; ++i) {
            const float4 x = *(const float4 *) (q + (h0 + g) * kD + 16u * j + 4u * i);
            qv[g][4 * i] = x.x * scale; qv[g][4 * i + 1] = x.y * scale; qv[g][4 * i + 2] = x.z * scale; qv[g][4 * i + 3] = x.w * scale;
        }
    }
    float * sc = buf;  // [C][G]
    const uint16_t * kbase = k + (size_t) kvh * kD + 16u * j;
    // a workgroup step covers kWaves * 4 tokens
    for (uint32_t tb = 0; tb < tn; tb += kWaves * 4u * U) {
        uint4 kr[U][2];
        float mk[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t tt = tb + u * kWaves * 4u + wave * 4u + to;
            const uint32_t t  = t0 + min(tt, tn - 1u);
            const uint4 * p   = (const uint4 *) (kbase + (size_t) t * k_row_stride);
            kr[u][0] = p[0];
            kr[u][1] = p[1];
            mk[u]    = half_lo(mask[t]);
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t tt = tb + u * kWaves * 4u + wave * 4u + to;
            const uint32_t w[8] = { kr[u][0].x, kr[u][0].y, kr[u][0].z, kr[u][0].w,
                                    kr[u][1].x, kr[u][1].y, kr[u][1].z, kr[u][1].w };
            float d[G];
#pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                float a = 0.0f;
#pragma unroll
                for (uint32_t i = 0; i < 16; ++i) {
                    a = fmaf(qv[g][i], h2f(w[i >> 1], i & 1), a);
                }
                d[g] = a;
            }
            float r;
            if constexpr (G == 8) {
                // reduce-scatter over the octet: lane j ends with head j
                float e[4], f[2];
                const bool b4 = (j & 4u) != 0, b2 = (j & 2u) != 0, b1 = (j & 1u) != 0;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const float send = b4 ? d[i] : d[i + 4];
                    const float keep = b4 ? d[i + 4] : d[i];
                    e[i] = keep + xor_lane<4>(send);
                }
#pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const float send = b2 ? e[i] : e[i + 2];
                    const float keep = b2 ? e[i + 2] : e[i];
                    f[i] = keep + xor_lane<2>(send);
                }
                {
                    const float send = b1 ? f[0] : f[1];
                    const float keep = b1 ? f[1] : f[0];
                    r = keep + xor_lane<1>(send);
                }
                if (tt < tn) {
                    sc[tt * G + j] = r + mk[u];
                }
            } else {
#pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    float a = d[g];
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
                    sc[tt * G + j] = x + mk[u];
                }
            }
        }
    }
    __syncthreads();

    // ---- softmax statistics: wave w takes heads w, w + 4, ...
    for (uint32_t g = wave; g < G; g += kWaves) {
        float m = -INFINITY;
        for (uint32_t tt = lane; tt < tn; tt += 32u) {
            m = fmaxf(m, sc[tt * G + g]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor(m, o, 32));
        }
        float l = 0.0f;
        for (uint32_t tt = lane; tt < tn; tt += 32u) {
            const float p = m == -INFINITY ? 0.0f : __expf(sc[tt * G + g] - m);
            sc[tt * G + g] = p;
            l += p;
        }
        l = wave_sum(l);
        if (lane == 0) {
            stat_m[g] = m;
            stat_l[g] = l;
        }
    }
    __syncthreads();

    // ---- values: half a wave per token, lane l16 holds dims 8 l16 .. 8 l16 + 7
    const uint32_t half = lane >> 4, l16 = lane & 15u;
    float          acc[G][8];
#pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[g][i] = 0.0f;
        }
    }
    const uint16_t * vbase = v + (size_t) kvh * kD + 8u * l16;
    constexpr uint32_t UV = 2u * U;
    for (uint32_t tb = 0; tb < tn; tb += kWaves * 2u * UV) {
        uint4 vr[UV];
#pragma unroll
        for (uint32_t u = 0; u < UV; ++u) {
            const uint32_t tt = tb + u * kWaves * 2u + wave * 2u + half;
            vr[u] = *(const uint4 *) (vbase + (size_t) (t0 + min(tt, tn - 1u)) * v_row_stride);
        }
#pragma unroll
        for (uint32_t u = 0; u < UV; ++u) {
            const uint32_t tt = tb + u * kWaves * 2u + wave * 2u + half;
            float p[G];
            if (tt < tn) {
#pragma unroll
                for (uint32_t g = 0; g < G; g += 4) {
                    if constexpr (G >= 4) {
                        const float4 x = *(const float4 *) &sc[tt * G + g];
                        p[g] = x.x; p[g + 1] = x.y; p[g + 2] = x.z; p[g + 3] = x.w;
                    } else {
#pragma unroll
                        for (uint32_t gg = 0; gg < G; ++gg) {
                            p[gg] = sc[tt * G + gg];
                        }
                    }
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
    // combine the two halves of the wave
#pragma unroll
    for (uint32_t g = 0; g < G; ++g) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[g][i] += xor_lane<16>(acc[g][i]);
        }
    }
    __syncthreads();  // scores no longer read: buf becomes red[kWaves][G][kD]
    float * red = buf;
    if (half == 0) {
#pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            float4 * dst = (float4 *) &red[(wave * G + g) * kD + 8u * l16];
            dst[0] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
            dst[1] = make_float4(acc[g][4], acc[g][5], acc[g][6], acc[g][7]);
        }
    }
    __syncthreads();

    // ---- workgroup result: thread t takes (head t / 16, dims 8 (t % 16) ..), G * 16 <= 128 threads
    const uint32_t og = tid >> 4, od = 8u * (tid & 15u);
    float          o[8];
    if (og < G) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            o[i] = 0.0f;
        }
#pragma unroll
        for (uint32_t w = 0; w < kWaves; ++w) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                o[i] += red[(w * G + og) * kD + od + i];
            }
        }
    }

    float * stage = buf;  // [G][kD] final rows for the q8 pass
    auto publish = [&](const float * vals /* 8 per thread, normalized */) {
        __syncthreads();
        if (og < G) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                stage[og * kD + od + i] = vals[i];
            }
        }
        __syncthreads();
        for (uint32_t row = wave; row < G * 4u; row += kWaves) {
            const float r = stage[row * 32u + lane];
            out[h0 * kD + row * 32u + lane] = r;
            store_q8_1_group(q8, h0 * 4u + row, lane, r);
        }
    };

    if (S == 1u) {
        float r[8];
        if (og < G) {
            const float inv = stat_l[og] > 0.0f ? 1.0f / stat_l[og] : 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                r[i] = o[i] * inv;
            }
        }
        publish(r);
        return;
    }

    if (og < G) {
        float4 * dst = (float4 *) &partial_o[((size_t) (h0 + og) * S + s) * kD + od];
        dst[0] = make_float4(o[0], o[1], o[2], o[3]);
        dst[1] = make_float4(o[4], o[5], o[6], o[7]);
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

    // ---- merge (last workgroup of this KV head): the 16 threads of head og split the S maxima, then
    // every thread sums its 8 dims over all S partials in order (loads unrolled by 8)
    float r[8];
    if (og < G) {
        const uint32_t h  = h0 + og;
        const float *  ml = partial_ml + (size_t) h * S * 2u;
        float          mm = -INFINITY;
        for (uint32_t jj = tid & 15u; jj < S; jj += 16u) {
            mm = fmaxf(mm, ml[jj * 2u]);
        }
        mm = fmaxf(mm, xor_lane<8>(mm));
        mm = fmaxf(mm, xor_lane<4>(mm));
        mm = fmaxf(mm, xor_lane<2>(mm));
        mm = fmaxf(mm, xor_lane<1>(mm));
        float ll = 0.0f, a[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        const float * po = partial_o + (size_t) h * S * kD + od;
        uint32_t      jj = 0;
        for (; jj + 8u <= S; jj += 8u) {
            float4 x[8][2];
            float  mj[8], lj[8];
#pragma unroll
            for (uint32_t u = 0; u < 8; ++u) {
                x[u][0] = *(const float4 *) (po + (size_t) (jj + u) * kD);
                x[u][1] = *(const float4 *) (po + (size_t) (jj + u) * kD + 4);
                mj[u]   = ml[(jj + u) * 2u];
                lj[u]   = ml[(jj + u) * 2u + 1u];
            }
#pragma unroll
            for (uint32_t u = 0; u < 8; ++u) {
                const float wj = mj[u] == -INFINITY ? 0.0f : __expf(mj[u] - mm);
                ll += wj * lj[u];
                a[0] += wj * x[u][0].x; a[1] += wj * x[u][0].y; a[2] += wj * x[u][0].z; a[3] += wj * x[u][0].w;
                a[4] += wj * x[u][1].x; a[5] += wj * x[u][1].y; a[6] += wj * x[u][1].z; a[7] += wj * x[u][1].w;
            }
        }
        for (; jj < S; ++jj) {
            const float4 x0 = *(const float4 *) (po + (size_t) jj * kD);
            const float4 x1 = *(const float4 *) (po + (size_t) jj * kD + 4);
            const float  mj = ml[jj * 2u];
            const float  wj = mj == -INFINITY ? 0.0f : __expf(mj - mm);
            ll += wj * ml[jj * 2u + 1u];
            a[0] += wj * x0.x; a[1] += wj * x0.y; a[2] += wj * x0.z; a[3] += wj * x0.w;
            a[4] += wj * x1.x; a[5] += wj * x1.y; a[6] += wj * x1.z; a[7] += wj * x1.w;
        }
        const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            r[i] = a[i] * inv;
        }
    }
    publish(r);
}

}  // namespace

#define FA_GQA(NAME, G, U)                                                                                          \
    extern "C" __global__ void __launch_bounds__(kThreads)                                                          \
    HRX_SYM(NAME)(const float * __restrict__ q, const uint16_t * __restrict__ k, const uint16_t * __restrict__ v,            \
         const uint16_t * __restrict__ mask, float * out, uint8_t * __restrict__ q8, float * partial_ml,            \
         float * partial_o, uint32_t * counters, uint32_t n_kv, uint32_t Hq, uint32_t Hkv, uint32_t scale_bits,     \
         uint32_t k_row_stride, uint32_t v_row_stride, uint32_t C, uint32_t S) {                                    \
        fa_gqa<G, U>(q, k, v, mask, out, q8, partial_ml, partial_o, counters, n_kv, Hq, Hkv, scale_bits,            \
                     k_row_stride, v_row_stride, C, S);                                                             \
    }

FA_GQA(fa_decode_gqa_g8_u2, 8, 2)
FA_GQA(fa_decode_gqa_g8_u4, 8, 4)
FA_GQA(fa_decode_gqa_g4_u4, 4, 4)
FA_GQA(fa_decode_gqa_g2_u4, 2, 4)
