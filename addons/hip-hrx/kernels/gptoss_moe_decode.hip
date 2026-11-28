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

// gpt-oss routed-expert FFN for one decode token, MXFP4 expert weights (GGUF blocks: e8m0
// exponent byte + 16 bytes of e2m1 nibble pairs = 17 bytes per 32 weights), f32 activations.
//
//   gptoss_moe_gate_up_oai_*: for each route r (expert e = ids[r]) and row i
//       g = (W_gate[e][i] . x) + b_gate[e][i]          (MUL_MAT_ID + ADD_ID)
//       u = (W_up[e][i]   . x) + b_up[e][i]            (MUL_MAT_ID + ADD_ID)
//       dst[r][i] = swiglu_oai(g, u)                    (GLU SWIGLU_OAI, ggml-cpu order)
//   gptoss_moe_down_sum_*: for each row i
//       v_r = ((W_down[e_r][i] . h[r]) + b_down[e_r][i]) * weight[r]   (MUL_MAT_ID + ADD_ID + MUL)
//       dst[i] = ((v_0 + v_1) + v_2) + v_3 (+ residual[i])             (the ADD chain over routes)
//
// One wave per route (workgroup = 32 * route_count threads). Every lane keeps its share of the
// activation row in registers, quantized to int8 with one f32 scale per 32 values (amax / 127,
// the same rounding as moe_decode_mmid.hip): blocks lane, lane + 32, ... of the row. A wave
// streams 4-row chunks of its expert's matrix (4 * 17 K / 32 bytes, 8-byte aligned when
// K % 64 == 0): coalesced 8-byte loads, staged through a wave-private LDS buffer, then each lane
// reads its blocks back (aligned dwords + v_alignbyte) and dots them with v_dot4. Each
// workgroup owns chunks_per_group consecutive chunks of rows for all routes.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace gptoss_moe {

constexpr uint32_t kMaxRoutes   = 4;
constexpr uint32_t kChunkRows   = 4;
constexpr uint32_t kBlockBytes  = 17;

typedef uint32_t u32x2 __attribute__((ext_vector_type(2)));

template <uint32_t K> struct Shape {
    static_assert(K % 64 == 0, "4-row chunks must be 8-byte aligned");
    static constexpr uint32_t kBlocks      = K / 32;
    static constexpr uint32_t kRowBytes    = kBlocks * kBlockBytes;
    static constexpr uint32_t kChunkBytes  = kChunkRows * kRowBytes;
    static constexpr uint32_t kChunkQwords = kChunkBytes / 8;
    static constexpr uint32_t kLoads       = (kChunkQwords + 31) / 32;
    static constexpr uint32_t kLanesBlocks = (kBlocks + 31) / 32;  // blocks per lane
    static constexpr uint32_t kStageWords  = kChunkBytes / 4 + 2;  // + the over-read of the last block
};

__device__ __forceinline__ int dot_ss(uint32_t a, uint32_t b, int c) {
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, c, false);
}

// e2m1 code -> 2 * value as int8 (two 8-entry byte permutes and a sign select)
__device__ __forceinline__ uint32_t mxfp4_lookup(uint32_t codes) {
    const uint32_t mag  = codes & 0x07070707u;
    const uint32_t pos  = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, mag);  // 0 1 2 3 4 6 8 12
    const uint32_t neg  = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, mag);  // negated
    const uint32_t mask = ((codes >> 3) & 0x01010101u) * 0xFFu;
    return (neg & mask) | (pos & ~mask);
}

// 2^(e - 128): the e8m0 scale halved, because the lookup doubled the e2m1 values
__device__ __forceinline__ float mxfp4_scale(uint32_t e) {
    const uint32_t bits = e < 2 ? (0x00200000u << e) : ((e - 1) << 23);
    return __builtin_bit_cast(float, bits);
}

template <uint32_t K> struct Activation {
    uint32_t q[Shape<K>::kLanesBlocks][8];
    float    d[Shape<K>::kLanesBlocks];
};

// lane's blocks lane + 32 j of x[0..K): int8 codes and scale, the moe_decode_mmid rounding
template <uint32_t K> __device__ __forceinline__ void quantize_lane(const float * __restrict__ x, Activation<K> & a) {
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t j = 0; j < Shape<K>::kLanesBlocks; ++j) {
        const uint32_t b = lane + 32u * j;
        float          v[32];
        if (b < Shape<K>::kBlocks) {
            const float4 * src = reinterpret_cast<const float4 *>(x + b * 32u);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float4 t = src[i];
                v[4 * i] = t.x; v[4 * i + 1] = t.y; v[4 * i + 2] = t.z; v[4 * i + 3] = t.w;
            }
        } else {
#pragma unroll
            for (int i = 0; i < 32; ++i) {
                v[i] = 0.0f;
            }
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            amax = fmaxf(amax, fabsf(v[i]));
        }
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t packed = 0;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int qv = (int) __builtin_roundf(v[4 * w + i] * id);
                packed |= ((uint32_t) qv & 0xFFu) << (8 * i);
            }
            a.q[j][w] = packed;
        }
        a.d[j] = d;
    }
}

// one 17-byte block at byte offset off of the staged chunk . the lane's activation block
__device__ __forceinline__ float block_dot(const uint32_t * stage, uint32_t off, const uint32_t (&xq)[8], float xd) {
    const uint32_t e = (stage[off >> 2] >> (8u * (off & 3u))) & 0xFFu;
    const uint32_t p = off + 1u;
    const uint32_t a = p >> 2;
    const uint32_t s = p & 3u;
    uint32_t       dw[5];
#pragma unroll
    for (int i = 0; i < 5; ++i) {
        dw[i] = stage[a + i];
    }
    int acc = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q = __builtin_amdgcn_alignbyte(dw[i + 1], dw[i], s);
        acc = dot_ss(mxfp4_lookup(q), xq[i], acc);           // low nibbles: weights 4i .. 4i + 3
        acc = dot_ss(mxfp4_lookup(q >> 4), xq[4 + i], acc);  // high nibbles: weights 16 + 4i ..
    }
    return mxfp4_scale(e) * xd * (float) acc;
}

__device__ __forceinline__ void wave_sync() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
}

// NV chunks (slabs) of 4 rows, already loaded into registers, staged one at a time through the
// wave's LDS buffer: acc[4 v + r] += row r of slab v . activation
template <uint32_t K, uint32_t NV>
__device__ __forceinline__ void dot_slabs(const u32x2 (&raw)[NV][Shape<K>::kLoads], uint32_t * stage,
                                          const Activation<K> & act, float (&acc)[NV * kChunkRows]) {
    using S             = Shape<K>;
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t v = 0; v < NV; ++v) {
        u32x2 * st = reinterpret_cast<u32x2 *>(stage);
#pragma unroll
        for (uint32_t i = 0; i < S::kLoads; ++i) {
            const uint32_t idx = lane + 32u * i;
            if (idx < S::kChunkQwords) {
                st[idx] = raw[v][i];
            }
        }
        wave_sync();
#pragma unroll
        for (uint32_t r = 0; r < kChunkRows; ++r) {
            float sum = 0.0f;
#pragma unroll
            for (uint32_t j = 0; j < S::kLanesBlocks; ++j) {
                const uint32_t b = lane + 32u * j;
                if (b < S::kBlocks) {
                    sum += block_dot(stage, r * S::kRowBytes + b * kBlockBytes, act.q[j], act.d[j]);
                }
            }
            acc[v * kChunkRows + r] = sum;
        }
        wave_sync();
    }
}

template <uint32_t K, uint32_t NV>
__device__ __forceinline__ void load_slabs(const uint8_t * const (&src)[NV], u32x2 (&raw)[NV][Shape<K>::kLoads]) {
    using S             = Shape<K>;
    const uint32_t lane = threadIdx.x & 31u;
#pragma unroll
    for (uint32_t v = 0; v < NV; ++v) {
        const u32x2 * p = reinterpret_cast<const u32x2 *>(src[v]);
#pragma unroll
        for (uint32_t i = 0; i < S::kLoads; ++i) {
            const uint32_t idx = lane + 32u * i;
            raw[v][i]          = idx < S::kChunkQwords ? __builtin_nontemporal_load(p + idx) : u32x2{ 0u, 0u };
        }
    }
}

// sum of 8 values over the wave, transposed: returns the total of value
// ((lane >> 4) & 1) * 4 + ((lane >> 3) & 1) * 2 + ((lane >> 2) & 1)
__device__ __forceinline__ float wave_reduce8(float (&v)[8]) {
    const uint32_t lane = threadIdx.x & 31u;
    float          a[4], b[2];
    const bool     h16 = (lane & 16u) != 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float keep = h16 ? v[i + 4] : v[i];
        const float send = h16 ? v[i] : v[i + 4];
        a[i]             = keep + __shfl_xor(send, 16, 32);
    }
    const bool h8 = (lane & 8u) != 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const float keep = h8 ? a[i + 2] : a[i];
        const float send = h8 ? a[i] : a[i + 2];
        b[i]             = keep + __shfl_xor(send, 8, 32);
    }
    const bool  h4   = (lane & 4u) != 0;
    const float keep = h4 ? b[1] : b[0];
    const float send = h4 ? b[0] : b[1];
    float       s    = keep + __shfl_xor(send, 4, 32);
    s += __shfl_xor(s, 2, 32);
    s += __shfl_xor(s, 1, 32);
    return s;
}

__device__ __forceinline__ uint32_t clamp_expert(int32_t e, uint32_t expert_count) {
    return e < 0 ? 0u : ((uint32_t) e >= expert_count ? expert_count - 1u : (uint32_t) e);
}

// ggml-cpu ggml_compute_forward_swiglu_oai_f32, element k
__device__ __forceinline__ float swiglu_oai(float g, float u, float alpha, float limit) {
    const float x       = fminf(g, limit);
    const float y       = fminf(fmaxf(u, -limit), limit);
    const float out_glu = x / (1.0f + expf(alpha * (-x)));
    return out_glu * (y + 1.0f);
}

template <uint32_t K>
__device__ __forceinline__ void gate_up_oai(const uint8_t * __restrict__ gate_w, const uint8_t * __restrict__ up_w,
                                            const float * __restrict__ gate_b, const float * __restrict__ up_b,
                                            const float * __restrict__ x, const int32_t * __restrict__ ids,
                                            float * __restrict__ dst, uint32_t n, uint32_t expert_count,
                                            uint32_t chunks_per_group, float alpha, float limit) {
    using S = Shape<K>;
    __shared__ uint32_t stage_all[kMaxRoutes][S::kStageWords];
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t route = threadIdx.x >> 5;
    uint32_t *     stage = stage_all[route];
    const uint32_t e     = clamp_expert(ids[route], expert_count);

    Activation<K> act;
    quantize_lane<K>(x, act);

    const size_t    expert_bytes = (size_t) n * S::kRowBytes;
    const uint8_t * g_base       = gate_w + e * expert_bytes;
    const uint8_t * u_base       = up_w + e * expert_bytes;
    const uint32_t  chunks       = n / kChunkRows;
    const uint32_t  c0           = blockIdx.x * chunks_per_group;
    const uint32_t  c1           = min(c0 + chunks_per_group, chunks);
    float *         out          = dst + (size_t) route * n;
    for (uint32_t c = c0; c < c1; ++c) {
        const uint8_t * src[2] = { g_base + (size_t) c * S::kChunkBytes, u_base + (size_t) c * S::kChunkBytes };
        u32x2           raw[2][S::kLoads];
        load_slabs<K, 2>(src, raw);
        float acc[8];
        dot_slabs<K, 2>(raw, stage, act, acc);
        const float s = wave_reduce8(acc);  // lanes with bit 4 clear: gate row (lane >> 2) & 3
        const float u = __shfl_xor(s, 16, 32);
        if ((lane & 0x13u) == 0) {
            const uint32_t row = c * kChunkRows + ((lane >> 2) & 3u);
            const float    gb  = s + gate_b[(size_t) e * n + row];
            const float    ub  = u + up_b[(size_t) e * n + row];
            out[row]           = swiglu_oai(gb, ub, alpha, limit);
        }
    }
}

template <uint32_t K>
__device__ __forceinline__ void down_sum(const uint8_t * __restrict__ w, const float * __restrict__ bias,
                                         const float * __restrict__ h, const int32_t * __restrict__ ids,
                                         const float * __restrict__ weights, const float * __restrict__ residual,
                                         float * __restrict__ dst, uint32_t n, uint32_t expert_count,
                                         uint32_t route_count, uint32_t chunks_per_group, uint32_t flags) {
    using S = Shape<K>;
    __shared__ uint32_t stage_all[kMaxRoutes][S::kStageWords];
    __shared__ float    part[2][kMaxRoutes][2 * kChunkRows];
    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t route = threadIdx.x >> 5;
    uint32_t *     stage = stage_all[route];
    const uint32_t e     = clamp_expert(ids[route], expert_count);
    const float    wr    = weights[route];

    Activation<K> act;
    quantize_lane<K>(h + (size_t) route * K, act);

    const size_t    expert_bytes = (size_t) n * S::kRowBytes;
    const uint8_t * base         = w + e * expert_bytes;
    const uint32_t  units        = n / (2 * kChunkRows);  // 8-row units: two chunks per pass
    const uint32_t  u0           = blockIdx.x * chunks_per_group;
    const uint32_t  u1           = min(u0 + chunks_per_group, units);
    uint32_t        parity       = 0;
    for (uint32_t u = u0; u < u1; ++u, parity ^= 1u) {
        const uint8_t * src[2] = { base + (size_t) (2 * u) * S::kChunkBytes,
                                   base + (size_t) (2 * u + 1) * S::kChunkBytes };
        u32x2           raw[2][S::kLoads];
        load_slabs<K, 2>(src, raw);
        float acc[8];
        dot_slabs<K, 2>(raw, stage, act, acc);
        const float s = wave_reduce8(acc);  // lanes 4 i hold row i of the unit
        if ((lane & 3u) == 0) {
            const uint32_t i   = lane >> 2;
            const uint32_t row = u * 2 * kChunkRows + i;
            part[parity][route][i] = (s + bias[(size_t) e * n + row]) * wr;
        }
        __syncthreads();
        if (threadIdx.x < 2 * kChunkRows) {
            const uint32_t row = u * 2 * kChunkRows + threadIdx.x;
            float          sum = part[parity][0][threadIdx.x];
            for (uint32_t r = 1; r < route_count; ++r) {
                sum += part[parity][r][threadIdx.x];
            }
            if (flags & 1u) {
                sum += residual[row];
            }
            dst[row] = sum;
        }
    }
}

}  // namespace gptoss_moe

#define GPTOSS_MOE_ENTRIES(K)                                                                                       \
    extern "C" __global__ void __launch_bounds__(128)                                                               \
        HRX_SYM(gptoss_moe_gate_up_oai_mxfp4_k##K)(const uint8_t * gate_w, const uint8_t * up_w, const float * gate_b,       \
                                          const float * up_b, const float * x, const int32_t * ids, float * dst,    \
                                          uint32_t n, uint32_t expert_count, uint32_t chunks_per_group,             \
                                          uint32_t alpha_bits, uint32_t limit_bits) {                               \
        gptoss_moe::gate_up_oai<K>(gate_w, up_w, gate_b, up_b, x, ids, dst, n, expert_count, chunks_per_group,      \
                                   __builtin_bit_cast(float, alpha_bits), __builtin_bit_cast(float, limit_bits));   \
    }                                                                                                               \
    extern "C" __global__ void __launch_bounds__(128)                                                               \
        HRX_SYM(gptoss_moe_down_sum_mxfp4_k##K)(const uint8_t * w, const float * bias, const float * h, const int32_t * ids, \
                                       const float * weights, const float * residual, float * dst, uint32_t n,      \
                                       uint32_t expert_count, uint32_t route_count, uint32_t chunks_per_group,      \
                                       uint32_t flags) {                                                            \
        gptoss_moe::down_sum<K>(w, bias, h, ids, weights, residual, dst, n, expert_count, route_count,              \
                                chunks_per_group, flags);                                                           \
    }

GPTOSS_MOE_ENTRIES(2880)
