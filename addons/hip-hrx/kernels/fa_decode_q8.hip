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

// One-token flash attention (decode), head size 128, f16 K/V cache, f16 mask, GQA:
//
//   out[h] = softmax(scale * q[h] . K[kvh]^T + mask) V[kvh]      kvh = h / (Hq / Hkv)
//
// plus the block_q8_1_x4 copy of out (the activation the attention output projection reads).
// Grid: Hkv x S workgroups; workgroup (kvh, s) takes the G = Hq / Hkv query heads of KV head kvh
// over KV tokens [s C, s C + C). With S > 1 each workgroup stores its partial (max, sum, unnormalized
// output) and the last of the S workgroups of a KV head (per-KV-head completion counter, zeroed by
// the runtime before every program execution) merges them in a fixed order.
//
// Scores: four threads per token, 32 dims each (four 16-byte loads of the K row), q from LDS.
// Values: a wave per token stride, a lane per four dims (8-byte loads, one 256-byte V row per wave).

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

using namespace kqd;

constexpr uint32_t kD       = 128;
constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / 32;
constexpr uint32_t kMaxG    = 8;
constexpr uint32_t kMaxC    = 256;

__device__ __forceinline__ float h2f(uint16_t h) {
    return (float) __builtin_bit_cast(_Float16, h);
}

}  // namespace

// Bindings: q (f32, head h at h*128), k cache view (q8_0 blocks: k_row_stride is in *elements*, so the
// block count per row is k_row_stride/32; 34 bytes per 32 elements), v cache view (same), mask (f16
// [n_kv]), out (f32 [128 Hq]), q8 out (block_q8_1_x4 of 128 Hq values), partial_ml (f32 [Hq][S][2]),
// partial_o (f32 [Hq][S][128]), counters (u32 [Hkv], zero at entry).
// Parameters: n_kv, Hq, Hkv, scale (f32 bits), k row stride and v row stride (elements between
// tokens; heads are 128 elements apart), chunk C (multiple of 64, <= 256), splits S = ceil(n_kv / C).
extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(fa_decode_q8_d128)(const float * __restrict__ q, const uint8_t * __restrict__ k, const uint8_t * __restrict__ v,
               const uint16_t * __restrict__ mask, float * out, uint8_t * __restrict__ q8, float * partial_ml,
               float * partial_o, uint32_t * counters, uint32_t n_kv, uint32_t Hq, uint32_t Hkv,
               uint32_t scale_bits, uint32_t k_row_stride, uint32_t v_row_stride, uint32_t C, uint32_t S,
               uint32_t v_f16) {
    __shared__ float    qs[kMaxG][kD];
    __shared__ float    sc[kMaxG][kMaxC];
    __shared__ float    red[kWaves][kMaxG][kD];
    __shared__ float    stat_m[kMaxG], stat_l[kMaxG];
    __shared__ uint32_t last;

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t kvh  = blockIdx.x % Hkv;
    const uint32_t s    = blockIdx.x / Hkv;
    const uint32_t G    = Hq / Hkv;
    const uint32_t h0   = kvh * G;
    const uint32_t t0   = s * C;
    const uint32_t tn   = min(C, n_kv - t0);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    for (uint32_t i = tid; i < G * kD; i += kThreads) {
        qs[i / kD][i % kD] = q[(h0 + i / kD) * kD + i % kD] * scale;
    }
    __syncthreads();

    // scores: 4 threads per token, 64 tokens per pass
    const uint32_t part = tid & 3u;
    for (uint32_t tt = tid >> 2; tt < tn; tt += kThreads / 4) {
        const uint32_t t = t0 + tt;
        // q8_0 K: one 34-byte block per 32 elements, so `part` indexes the block inside the head
        const uint8_t * kr = k + ((size_t) t * (k_row_stride / 32u) + (size_t) kvh * (kD / 32u) + part) * 34u;
        float          kv[32];
        {
            const float   dk   = h2f(*(const uint16_t *) kr);
            const int8_t * qs8 = (const int8_t *) (kr + 2);
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                kv[i] = dk * (float) qs8[i];
            }
        }
        const float mk = h2f(mask[t]);
        for (uint32_t g = 0; g < G; ++g) {
            float d = 0.0f;
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                d += qs[g][part * 32u + i] * kv[i];
            }
            d += __shfl_xor(d, 1, 32);
            d += __shfl_xor(d, 2, 32);
            if (part == 0) {
                sc[g][tt] = d + mk;
            }
        }
    }
    __syncthreads();

    // softmax statistics per head: wave g
    for (uint32_t g = wave; g < G; g += kWaves) {
        float m = -INFINITY;
        for (uint32_t tt = lane; tt < tn; tt += 32u) {
            m = fmaxf(m, sc[g][tt]);
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            m = fmaxf(m, __shfl_xor(m, o, 32));
        }
        float l = 0.0f;
        for (uint32_t tt = lane; tt < tn; tt += 32u) {
            const float p = m == -INFINITY ? 0.0f : __expf(sc[g][tt] - m);
            sc[g][tt]     = p;
            l += p;
        }
        l = wave_sum(l);
        if (lane == 0) {
            stat_m[g] = m;
            stat_l[g] = l;
        }
    }
    __syncthreads();

    // values: wave w takes tokens w, w + 8, ...; lane takes dims 4 lane .. 4 lane + 3
    float acc[kMaxG][4];
#pragma unroll
    for (uint32_t g = 0; g < kMaxG; ++g) {
        acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    }
    for (uint32_t tt = wave; tt < tn; tt += kWaves) {
        // q8_0 V: the lane's four dims sit inside one 34-byte block, eight lanes share a block. With
        // -ctk q8_0 alone V stays f16 (census gap 9): v_row_stride then counts elements, not blocks.
        float v0, v1, v2, v3;
        if (v_f16 != 0u) {
            const uint16_t * vr16 = reinterpret_cast<const uint16_t *>(v) + (size_t) (t0 + tt) * v_row_stride +
                                    (size_t) kvh * kD + 4u * lane;  // dims 4 lane .. 4 lane + 3, as the q8_0 path
            v0 = h2f(vr16[0]); v1 = h2f(vr16[1]); v2 = h2f(vr16[2]); v3 = h2f(vr16[3]);
        } else {
            const uint8_t * vr  = v + ((size_t) (t0 + tt) * (v_row_stride / 32u) + (size_t) kvh * (kD / 32u) +
                                      (uint32_t) (lane >> 3)) * 34u;
            const float   dv    = h2f(*(const uint16_t *) vr);
            const int8_t * vs8  = (const int8_t *) (vr + 2) + 4u * (uint32_t) (lane & 7u);
            v0 = dv * (float) vs8[0]; v1 = dv * (float) vs8[1];
            v2 = dv * (float) vs8[2]; v3 = dv * (float) vs8[3];
        }
#pragma unroll
        for (uint32_t g = 0; g < kMaxG; ++g) {
            if (g < G) {
                const float p = sc[g][tt];
                acc[g][0] += p * v0;
                acc[g][1] += p * v1;
                acc[g][2] += p * v2;
                acc[g][3] += p * v3;
            }
        }
    }
#pragma unroll
    for (uint32_t g = 0; g < kMaxG; ++g) {
        if (g < G) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                red[wave][g][4u * lane + j] = acc[g][j];
            }
        }
    }
    __syncthreads();

    if (S == 1u) {
        // final: wave g writes head g (normalized) and its four q8_1 groups
        for (uint32_t g = wave; g < G; g += kWaves) {
            const float inv = stat_l[g] > 0.0f ? 1.0f / stat_l[g] : 0.0f;
            for (uint32_t c = 0; c < 4u; ++c) {
                const uint32_t d = 32u * c + lane;
                float          o = 0.0f;
                for (uint32_t w = 0; w < kWaves; ++w) {
                    o += red[w][g][d];
                }
                o *= inv;
                out[(h0 + g) * kD + d] = o;
                store_q8_1_group(q8, (h0 + g) * 4u + c, lane, o);
            }
        }
        return;
    }

    // partial: (m, l) and the unnormalized output of each head
    for (uint32_t i = tid; i < G * kD; i += kThreads) {
        const uint32_t g = i / kD, d = i % kD;
        float          o = 0.0f;
        for (uint32_t w = 0; w < kWaves; ++w) {
            o += red[w][g][d];
        }
        partial_o[((size_t) (h0 + g) * S + s) * kD + d] = o;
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
    // merge: wave g takes head g
    for (uint32_t g = wave; g < G; g += kWaves) {
        const uint32_t h = h0 + g;
        float          m = -INFINITY;
        for (uint32_t j = 0; j < S; ++j) {
            m = fmaxf(m, partial_ml[(h * S + j) * 2u]);
        }
        float l = 0.0f;
        float o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t j = 0; j < S; ++j) {
            const float mj = partial_ml[(h * S + j) * 2u];
            const float wj = mj == -INFINITY ? 0.0f : __expf(mj - m);
            l += wj * partial_ml[(h * S + j) * 2u + 1u];
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                o[c] += wj * partial_o[((size_t) h * S + j) * kD + 32u * c + lane];
            }
        }
        const float inv = l > 0.0f ? 1.0f / l : 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const float r            = o[c] * inv;
            out[h * kD + 32u * c + lane] = r;
            store_q8_1_group(q8, h * 4u + c, lane, r);
        }
    }
}

// v2: each wave runs an online softmax over its tokens (tokens wave, wave + 8, ... of the chunk, U at a
// time with their K rows, V rows and mask loaded together), lane l holding dims 4l..4l+3 of q, K, V and
// the output; waves merge in LDS, workgroups as in fa_decode_d128.
template <uint32_t U>
__device__ __forceinline__ void fa_v2(const float * __restrict__ q, const uint16_t * __restrict__ k,
                                      const uint16_t * __restrict__ v, const uint16_t * __restrict__ mask, float * out,
                                      uint8_t * __restrict__ q8, float * partial_ml, float * partial_o,
                                      uint32_t * counters, uint32_t n_kv, uint32_t Hq, uint32_t Hkv,
                                      uint32_t scale_bits, uint32_t k_row_stride, uint32_t v_row_stride, uint32_t C,
                                      uint32_t S) {
    __shared__ float    wm[kWaves][kMaxG], wl[kWaves][kMaxG];
    __shared__ float    wo[kWaves][kMaxG][kD];
    __shared__ uint32_t last;

    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t kvh   = blockIdx.x % Hkv;
    const uint32_t s     = blockIdx.x / Hkv;
    const uint32_t G     = Hq / Hkv;
    const uint32_t h0    = kvh * G;
    const uint32_t t0    = s * C;
    const uint32_t tn    = min(C, n_kv - t0);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    float qv[kMaxG][4];
#pragma unroll
    for (uint32_t g = 0; g < kMaxG; ++g) {
        if (g < G) {
            const float4 x = *(const float4 *) (q + (h0 + g) * kD + 4u * lane);
            qv[g][0] = x.x * scale; qv[g][1] = x.y * scale; qv[g][2] = x.z * scale; qv[g][3] = x.w * scale;
        }
    }
    float m[kMaxG], l[kMaxG], acc[kMaxG][4];
#pragma unroll
    for (uint32_t g = 0; g < kMaxG; ++g) {
        m[g] = -INFINITY; l[g] = 0.0f; acc[g][0] = acc[g][1] = acc[g][2] = acc[g][3] = 0.0f;
    }
    for (uint32_t tb = wave; tb < tn; tb += kWaves * U) {
        uint2 kr[U], vr[U];
        float mk[U];
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t tt = tb + u * kWaves;
            const uint32_t t  = t0 + min(tt, tn - 1u);
            kr[u] = *(const uint2 *) (k + (size_t) t * k_row_stride + (size_t) kvh * kD + 4u * lane);
            vr[u] = *(const uint2 *) (v + (size_t) t * v_row_stride + (size_t) kvh * kD + 4u * lane);
            mk[u] = tt < tn ? h2f(mask[t]) : -INFINITY;
        }
#pragma unroll
        for (uint32_t u = 0; u < U; ++u) {
            const float k0 = h2f((uint16_t) (kr[u].x & 0xFFFFu)), k1 = h2f((uint16_t) (kr[u].x >> 16));
            const float k2 = h2f((uint16_t) (kr[u].y & 0xFFFFu)), k3 = h2f((uint16_t) (kr[u].y >> 16));
            const float v0 = h2f((uint16_t) (vr[u].x & 0xFFFFu)), v1 = h2f((uint16_t) (vr[u].x >> 16));
            const float v2 = h2f((uint16_t) (vr[u].y & 0xFFFFu)), v3 = h2f((uint16_t) (vr[u].y >> 16));
#pragma unroll
            for (uint32_t g = 0; g < kMaxG; ++g) {
                if (g < G) {
                    const float sc = wave_sum(qv[g][0] * k0 + qv[g][1] * k1 + qv[g][2] * k2 + qv[g][3] * k3) + mk[u];
                    if (sc != -INFINITY) {
                        const float mn = fmaxf(m[g], sc);
                        const float a  = __expf(m[g] - mn);   // 0 when m was -inf
                        const float p  = __expf(sc - mn);
                        l[g]      = l[g] * a + p;
                        acc[g][0] = acc[g][0] * a + p * v0;
                        acc[g][1] = acc[g][1] * a + p * v1;
                        acc[g][2] = acc[g][2] * a + p * v2;
                        acc[g][3] = acc[g][3] * a + p * v3;
                        m[g]      = mn;
                    }
                }
            }
        }
    }
#pragma unroll
    for (uint32_t g = 0; g < kMaxG; ++g) {
        if (g < G) {
            if (lane == 0) {
                wm[wave][g] = m[g];
                wl[wave][g] = l[g];
            }
            *(float4 *) &wo[wave][g][4u * lane] = make_float4(acc[g][0], acc[g][1], acc[g][2], acc[g][3]);
        }
    }
    __syncthreads();
    // merge waves: wave g takes head g, lane l dims 32c + l
    float hm = -INFINITY, hl = 0.0f, ho[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    if (wave < G) {
        const uint32_t g = wave;
        for (uint32_t w = 0; w < kWaves; ++w) {
            hm = fmaxf(hm, wm[w][g]);
        }
        for (uint32_t w = 0; w < kWaves; ++w) {
            const float a = wm[w][g] == -INFINITY ? 0.0f : __expf(wm[w][g] - hm);
            hl += a * wl[w][g];
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                ho[c] += a * wo[w][g][32u * c + lane];
            }
        }
    }
    if (S == 1u) {
        if (wave < G) {
            const uint32_t h   = h0 + wave;
            const float    inv = hl > 0.0f ? 1.0f / hl : 0.0f;
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                const float r                = ho[c] * inv;
                out[h * kD + 32u * c + lane] = r;
                store_q8_1_group(q8, h * 4u + c, lane, r);
            }
        }
        return;
    }
    if (wave < G) {
        const uint32_t h = h0 + wave;
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            partial_o[((size_t) h * S + s) * kD + 32u * c + lane] = ho[c];
        }
        if (lane == 0) {
            partial_ml[(h * S + s) * 2u]      = hm;
            partial_ml[(h * S + s) * 2u + 1u] = hl;
        }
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
    if (wave < G) {
        const uint32_t h  = h0 + wave;
        float          mm = -INFINITY;
        for (uint32_t j = 0; j < S; ++j) {
            mm = fmaxf(mm, partial_ml[(h * S + j) * 2u]);
        }
        float ll = 0.0f, o[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint32_t j = 0; j < S; ++j) {
            const float mj = partial_ml[(h * S + j) * 2u];
            const float wj = mj == -INFINITY ? 0.0f : __expf(mj - mm);
            ll += wj * partial_ml[(h * S + j) * 2u + 1u];
#pragma unroll
            for (uint32_t c = 0; c < 4u; ++c) {
                o[c] += wj * partial_o[((size_t) h * S + j) * kD + 32u * c + lane];
            }
        }
        const float inv = ll > 0.0f ? 1.0f / ll : 0.0f;
#pragma unroll
        for (uint32_t c = 0; c < 4u; ++c) {
            const float r                = o[c] * inv;
            out[h * kD + 32u * c + lane] = r;
            store_q8_1_group(q8, h * 4u + c, lane, r);
        }
    }
}

#define FA_V2(NAME, U)                                                                                              \
    extern "C" __global__ void __launch_bounds__(kThreads)                                                          \
    HRX_SYM(NAME)(const float * __restrict__ q, const uint16_t * __restrict__ k, const uint16_t * __restrict__ v,            \
         const uint16_t * __restrict__ mask, float * out, uint8_t * __restrict__ q8, float * partial_ml,            \
         float * partial_o, uint32_t * counters, uint32_t n_kv, uint32_t Hq, uint32_t Hkv, uint32_t scale_bits,     \
         uint32_t k_row_stride, uint32_t v_row_stride, uint32_t C, uint32_t S) {                                    \
        fa_v2<U>(q, k, v, mask, out, q8, partial_ml, partial_o, counters, n_kv, Hq, Hkv, scale_bits, k_row_stride,  \
                 v_row_stride, C, S);                                                                               \
    }

// No FA_V2 instantiation here on purpose: fa_v2 is the f16 body (uint16_t K/V). Exporting it under a q8_0
// name is how the q8_0 decode path came to walk the cache as f16 halves, which reads past the cache at long
// contexts (gfxhub page fault, strixhalo 07:20). The q8_0 entry is fa_decode_q8_d128 above.
FA_V2(fa_decode_d128_v2u8, 8)
