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

// FLASH_ATTN_EXT with attention sinks for one decode token, head size 64, f16 K/V cache, f32 Q and
// output (gpt-oss). For query head h (kv head h / G, G = heads / kv_heads <= 8):
//
//   s_t = scale * (q_h . K[t]) + mask[t]
//   M = max_t s_t,  S = sum_t exp(s_t - M),  O = sum_t exp(s_t - M) V[t]
//   out_h = O / (S + exp(sink_h - M))        (ggml-cpu sink handling: if sink_h > M, rescale to it)
//
// Grid (kv_heads, splits), 8 waves. Workgroup (kv, split) takes logical positions
// [split * span, + span) (logical position j = the j-th cell before the current token's, see
// below); wave w takes the 16-key tiles w, w + 8, ... of that range. Per tile, with gfx11 wave32 f16 WMMA
// (f32 accumulate): scores = Q (G heads padded to 16 rows; q split into f16 hi + lo) x K^T, an
// online softmax per head, then O += P x V with P split into f16 hi + lo (V tile transposed
// through LDS). The waves are
// then combined through LDS. With splits > 1 each
// workgroup writes (M, S, O) per head to partial[] and the last workgroup of a kv head to arrive
// (counter[kv], zeroed by HRX at program start and reset here) combines the splits.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace gptoss_fa {

constexpr uint32_t kD        = 64;
constexpr uint32_t kTile     = 16;
constexpr uint32_t kWaves    = 8;
constexpr uint32_t kThreads  = kWaves * 32;
constexpr uint32_t kMaxGroup = 8;          // query heads per kv head
constexpr uint32_t kPartial  = kD + 2;     // floats per (head, split): M, S, O[64]

typedef _Float16 half16 __attribute__((ext_vector_type(16)));
typedef float    float8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float half_max(float v) {  // over the 16 lanes of a half wave
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        v = fmaxf(v, __shfl_xor(v, o, 32));
    }
    return v;
}

__device__ __forceinline__ float half_sum(float v) {
#pragma unroll
    for (int o = 1; o < 16; o <<= 1) {
        v += __shfl_xor(v, o, 32);
    }
    return v;
}

}  // namespace gptoss_fa

extern "C" __global__ void __launch_bounds__(gptoss_fa::kThreads)
HRX_SYM(gptoss_attn_sink_decode_d64)(const float * __restrict__ q, const _Float16 * __restrict__ k,
                            const _Float16 * __restrict__ v, const _Float16 * __restrict__ mask,
                            const float * __restrict__ sinks, float * __restrict__ out, float * __restrict__ partial,
                            uint32_t * __restrict__ counter, const int64_t * __restrict__ anchor,
                            uint32_t key_count, uint32_t heads, uint32_t kv_heads,
                            uint32_t splits, uint32_t span, uint32_t q_head_stride, uint32_t k_pos_stride, uint32_t k_head_stride,
                            uint32_t v_pos_stride, uint32_t v_head_stride, uint32_t scale_bits) {
    using namespace gptoss_fa;
    __shared__ _Float16 s_vt[kWaves][kTile][kD];          // V tile rows (key-major)
    __shared__ _Float16 s_p[kWaves][16][kTile];           // P rows (head-major), f16 high part
    __shared__ _Float16 s_pl[kWaves][16][kTile];          // P - f16(P), low part
    __shared__ float    s_comb[kWaves][kMaxGroup][kPartial];
    __shared__ uint32_t s_last;

    const uint32_t group = heads / kv_heads;
    const uint32_t tid   = threadIdx.x;
    const uint32_t lane  = tid & 31u;
    const uint32_t wave  = tid >> 5;
    const uint32_t col   = lane & 15u;   // B / result column
    const uint32_t hi    = lane >> 4;    // result rows 2e + hi
    const uint32_t kv    = blockIdx.x;
    const uint32_t split = blockIdx.y;
    const float    scale = __builtin_bit_cast(float, scale_bits);

    // positions are walked in logical order j = 0, 1, ... from the current token's cell backwards
    // (cell = anchor - j, wrapping at key_count): the grouping of a sequence's keys into tiles,
    // waves and splits, and so the rounding, does not depend on where the KV cache placed them.
    const uint32_t cur   = (uint32_t) min((int64_t) key_count - 1, max((int64_t) 0, anchor[0]));
    const uint32_t begin = split * span;
    const uint32_t end   = min(begin + span, key_count);

    // A operand of the scores: row (lane & 15) = head kv * G + row (zero past G), q = hi + lo
    half16 qh[4], ql[4];
#pragma unroll
    for (int st = 0; st < 4; ++st) {
        if (col < group) {
            const float4 * q4 = reinterpret_cast<const float4 *>(q + (size_t) (kv * group + col) * q_head_stride + 16 * st);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float4 f    = q4[i];
                const float  x[4] = { f.x, f.y, f.z, f.w };
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    const _Float16 h = (_Float16) x[c];
                    qh[st][4 * i + c] = h;
                    ql[st][4 * i + c] = (_Float16) (x[c] - (float) h);
                }
            }
        } else {
            qh[st] = (half16) (_Float16) 0.0f;
            ql[st] = (half16) (_Float16) 0.0f;
        }
    }

    // running stats of rows 2e + hi (e < 4 covers the 8 heads), output columns col + 16 b
    float  m[4], l[4];
    float8 o[4];
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        m[e] = -INFINITY;
        l[e] = 0.0f;
        o[e] = (float8) 0.0f;
    }

    // K and V of a tile into registers: B columns of the scores, and the lane's half V row
    auto fetch = [&](uint32_t t0, half16 (&kb)[4], uint4 (&vb)[4], float & mvv) {
        const uint32_t j     = t0 + col;
        const bool     valid = j < end;
        const uint32_t key   = j <= cur ? cur - j : cur + key_count - j;
        const uint32_t kk    = valid ? key : cur;
        const _Float16 * krow = k + (size_t) kk * k_pos_stride + (size_t) kv * k_head_stride;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            kb[st] = *reinterpret_cast<const half16 *>(krow + 16 * st);
        }
        const uint4 * vp = reinterpret_cast<const uint4 *>(v + (size_t) kk * v_pos_stride + (size_t) kv * v_head_stride + 32 * hi);
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            vb[c] = vp[c];
        }
        mvv = valid ? (float) mask[key] : -INFINITY;
    };
    half16   kb[4];
    uint4    vb[4];
    float    mv_next = -INFINITY;
    uint32_t t0      = begin + wave * kTile;
    if (t0 < end) {
        fetch(t0, kb, vb, mv_next);
    }
    for (; t0 < end; t0 += kWaves * kTile) {
        // this tile's V row into LDS (lanes 0..15 dims 0..31, lanes 16..31 dims 32..63). A masked or
        // out-of-range key's row goes in as zeros: its P is 0, but the gfx11 f16 WMMA result still
        // depends on the B values that a zero A weight multiplies (measured on gfx1151), so stale V in
        // masked KV cells changed the rounding from request to request.
        {
            const bool live = mv_next != -INFINITY;
            uint4 *    vd   = reinterpret_cast<uint4 *>(&s_vt[wave][col][32 * hi]);
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                vd[c] = live ? vb[c] : uint4{ 0u, 0u, 0u, 0u };
            }
        }
        float8 sc = (float8) 0.0f;
#pragma unroll
        for (int st = 0; st < 4; ++st) {
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qh[st], kb[st], sc);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ql[st], kb[st], sc);
        }
        const float mv = mv_next;
        if (t0 + kWaves * kTile < end) {
            fetch(t0 + kWaves * kTile, kb, vb, mv_next);  // next tile in flight during this one
        }
        float       alpha[4];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const float s     = mv == -INFINITY ? -INFINITY : sc[e] * scale + mv;
            const float m_new = fmaxf(m[e], half_max(s));
            float       p     = 0.0f;
            alpha[e]          = 1.0f;
            if (m_new != -INFINITY) {
                alpha[e] = expf(m[e] - m_new);
                p        = expf(s - m_new);
                l[e]     = l[e] * alpha[e] + half_sum(p);
                m[e]     = m_new;
            }
            const _Float16 ph = (_Float16) p;
            s_p[wave][2 * e + hi][col]  = ph;
            s_pl[wave][2 * e + hi][col] = (_Float16) (p - (float) ph);
        }
        if (hi == 0) {
#pragma unroll
            for (int e = 4; e < 8; ++e) {
                s_p[wave][2 * e][col]      = (_Float16) 0.0f;
                s_p[wave][2 * e + 1][col]  = (_Float16) 0.0f;
                s_pl[wave][2 * e][col]     = (_Float16) 0.0f;
                s_pl[wave][2 * e + 1][col] = (_Float16) 0.0f;
            }
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        // O = O * alpha + P x V: A row (lane & 15) = P row, B column = dim col + 16 b over the 16 keys
        const half16 a  = *reinterpret_cast<const half16 *>(&s_p[wave][col][0]);
        const half16 al = *reinterpret_cast<const half16 *>(&s_pl[wave][col][0]);
#pragma unroll
        for (int b = 0; b < 4; ++b) {
            half16 bv;
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                bv[j] = s_vt[wave][j][16 * b + col];
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                o[b][e] *= alpha[e];
            }
            o[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, bv, o[b]);
            o[b] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(al, bv, o[b]);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    }

    // per-wave (M, S, O) of heads 2e + hi into LDS, then combine the waves: wave g = head g
#pragma unroll
    for (int e = 0; e < 4; ++e) {
        const uint32_t g = 2 * e + hi;
        if (g < group) {
            if (col == 0) {
                s_comb[wave][g][0] = m[e];
                s_comb[wave][g][1] = l[e];
            }
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                s_comb[wave][g][2 + 16 * b + col] = o[b][e];
            }
        }
    }
    __syncthreads();
    const uint32_t g = wave;
    float          M = -INFINITY, S = 0.0f, O0 = 0.0f, O1 = 0.0f;
    if (g < group) {
        for (uint32_t w = 0; w < kWaves; ++w) {
            M = fmaxf(M, s_comb[w][g][0]);
        }
        if (M != -INFINITY) {
            for (uint32_t w = 0; w < kWaves; ++w) {
                const float mw = s_comb[w][g][0];
                if (mw == -INFINITY) {
                    continue;
                }
                const float a = expf(mw - M);
                S += a * s_comb[w][g][1];
                O0 += a * s_comb[w][g][2 + 2 * lane];
                O1 += a * s_comb[w][g][3 + 2 * lane];
            }
        }
    }
    const uint32_t h = kv * group + g;

    auto finish = [&](float Mf, float Sf, float A, float B) {
        const float sink = sinks[h];
        if (sink > Mf) {
            const float ms = expf(Mf - sink);
            A *= ms;
            B *= ms;
            Sf = Sf * ms + 1.0f;
        } else {
            Sf = Sf + expf(sink - Mf);
        }
        const float inv = Sf == 0.0f ? 0.0f : 1.0f / Sf;
        reinterpret_cast<float2 *>(out + (size_t) h * kD)[lane] = float2{ A * inv, B * inv };
    };

    if (splits == 1) {
        if (g < group) {
            finish(M, S, O0, O1);
        }
        return;
    }

    // publish this split's (M, S, O) and count arrivals per kv head
    if (g < group) {
        float * pw = partial + ((size_t) h * splits + split) * kPartial;
        if (lane == 0) {
            pw[0] = M;
            pw[1] = S;
        }
        reinterpret_cast<float2 *>(pw + 2)[lane] = float2{ O0, O1 };
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = __hip_atomic_fetch_add(counter + kv, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        s_last              = prev == splits - 1 ? 1u : 0u;
        if (s_last) {
            __hip_atomic_store(counter + kv, 0u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);  // ready for the next run
        }
    }
    __syncthreads();
    if (!s_last || g >= group) {
        return;
    }
    __threadfence();
    const float * all = partial + (size_t) h * splits * kPartial;
    M = -INFINITY;
    for (uint32_t s = 0; s < splits; ++s) {
        M = fmaxf(M, all[s * kPartial]);
    }
    S = 0.0f; O0 = 0.0f; O1 = 0.0f;
    if (M != -INFINITY) {
        for (uint32_t s = 0; s < splits; ++s) {
            const float * ps = all + s * kPartial;
            if (ps[0] == -INFINITY) {
                continue;
            }
            const float  a  = expf(ps[0] - M);
            const float2 os = reinterpret_cast<const float2 *>(ps + 2)[lane];
            S += a * ps[1];
            O0 += a * os.x;
            O1 += a * os.y;
        }
    }
    finish(M, S, O0, O1);
}
