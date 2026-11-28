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

// One-token MoE glue for sigmoid-gated routers with a selection bias and a plain shared expert
// (deepseek2 graph, GLM-4.7-Flash):
//
//  glm_moe_router_f32   logits = W_r . x (f32 router weight), then in the last workgroup to finish:
//                       p = sigmoid(logits); order = argsort(p + bias, desc); w = p[order[0..k)];
//                       w = w / clamp(sum w) * scale + bias_s. Writes logits, order (all experts), w.
//  glm_moe_tail_q6_k    out[r] = (((w0 e0 + w1 e1) + w2 e2) + ...) + W_d[r] . a) + residual[r]
//                       (routed expert outputs e from MUL_MAT_ID, optionally already weighted; shared
//                       expert down W_d in GGUF Q6_K; the routed sum keeps ggml's order and rounding).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

__device__ inline float as_f(uint32_t bits) {
    return __builtin_bit_cast(float, bits);
}

}  // namespace

// ---------------------------------------------------------------------------------------------
// Grid: ceil(n_expert / 2) workgroups of 256 threads; 4 waves per router row.
//   x f32 [k]; w_r f32 [n_expert][k]; bias f32 [n_expert]; counter u32 (0 between calls)
//   logits f32 [n_expert]; order i32 [n_expert]; weights f32 [n_used]
// clamp_lo / clamp_hi / scale / scale_bias are f32 bit patterns.
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_moe_router_f32)(const float * __restrict__ x, const float * __restrict__ w_r, const float * __restrict__ bias,
                   uint32_t * __restrict__ counter, float * __restrict__ logits, int32_t * __restrict__ order,
                   float * __restrict__ weights, uint32_t k, uint32_t n_expert, uint32_t n_used, uint32_t clamp_lo,
                   uint32_t clamp_hi, uint32_t scale_bits, uint32_t scale_bias_bits) {
    __shared__ float    part[8];
    __shared__ uint32_t is_last;
    __shared__ float    probs[256];
    __shared__ float    biased[256];
    __shared__ uint32_t sel[16];

    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    const uint32_t row  = blockIdx.x * 2u + (wave >> 2);
    float          acc  = 0.0f;
    if (row < n_expert) {
        const float4 * w4 = reinterpret_cast<const float4 *>(w_r + static_cast<size_t>(row) * k);
        const float4 * x4 = reinterpret_cast<const float4 *>(x);
        for (uint32_t i = (wave & 3u) * 32u + lane; i < k / 4u; i += 128u) {
            const float4 a = w4[i];
            const float4 b = x4[i];
            acc += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        acc += __shfl_xor(acc, o, 32);
    }
    if (lane == 0) {
        part[wave] = acc;
    }
    __syncthreads();
    if (tid < 2u && blockIdx.x * 2u + tid < n_expert) {
        const float s = (part[4 * tid] + part[4 * tid + 1]) + (part[4 * tid + 2] + part[4 * tid + 3]);
        __hip_atomic_store(logits + blockIdx.x * 2u + tid, s, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const uint32_t prev = atomicAdd(counter, 1u);
        is_last             = prev == (n_expert + 1u) / 2u - 1u ? 1u : 0u;  // grid size
    }
    __syncthreads();
    if (is_last == 0u) {
        return;
    }
    __threadfence();

    // last workgroup: routing
    for (uint32_t e = tid; e < n_expert; e += 256u) {
        const float l = __hip_atomic_load(logits + e, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        const float p = 1.0f / (1.0f + expf(-l));
        probs[e]      = p;
        biased[e]     = p + bias[e];
    }
    __syncthreads();
    // rank = experts that sort before e (descending, ties by index)
    for (uint32_t e = tid; e < n_expert; e += 256u) {
        const float v    = biased[e];
        uint32_t    rank = 0;
        for (uint32_t j = 0; j < n_expert; ++j) {
            const float u = biased[j];
            rank += (u > v || (u == v && j < e)) ? 1u : 0u;
        }
        order[rank] = static_cast<int32_t>(e);
        if (rank < n_used) {
            sel[rank] = e;
        }
    }
    __syncthreads();
    if (tid == 0) {
        float w[16];
        float sum = 0.0f;
        for (uint32_t i = 0; i < n_used; ++i) {
            w[i] = probs[sel[i]];
            sum += w[i];
        }
        sum = fminf(fmaxf(sum, as_f(clamp_lo)), as_f(clamp_hi));
        for (uint32_t i = 0; i < n_used; ++i) {
            weights[i] = (w[i] / sum) * as_f(scale_bits) + as_f(scale_bias_bits);
        }
        atomicExch(counter, 0u);
    }
}


// One workgroup (256 threads): y = (src * rsqrt(mean(src^2) + eps)) * w, plus its block_q8_1_x4 copy
// (q8_1 as ggml's reference: d = amax / 127, q = round(y / d)); n <= 4096, n % 128 == 0. src was written by
// other workgroups of the same dispatch: the caller runs an agent-scope acquire fence first.
__device__ inline void norm_q8_rows(const float * src, const float * __restrict__ w, float * __restrict__ y,
                                    uint8_t * __restrict__ q8, uint32_t n, uint32_t eps_bits, float * red_lds) {
    const uint32_t tid = threadIdx.x;
    float          v[2][8];
    float          ss = 0.0f;
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint32_t base = (r * 256u + tid) * 8u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[r][i] = base < n ? src[base + i] : 0.0f;
            ss += v[r][i] * v[r][i];
        }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        ss += __shfl_xor(ss, o, 32);
    }
    __syncthreads();
    if ((tid & 31u) == 0) {
        red_lds[tid >> 5] = ss;
    }
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        total += red_lds[i];
    }
    const float scale = 1.0f / sqrtf(total / static_cast<float>(n) + as_f(eps_bits));
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        const uint32_t base = (r * 256u + tid) * 8u;
        if (base >= n) {
            continue;  // uniform per 4 lanes
        }
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            v[r][i]     = (v[r][i] * scale) * w[base + i];
            y[base + i] = v[r][i];
            amax        = fmaxf(amax, fabsf(v[r][i]));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 1, 32));
        amax = fmaxf(amax, __shfl_xor(amax, 2, 32));
        const float d   = amax / 127.0f;
        const float id  = d != 0.0f ? 1.0f / d : 0.0f;
        int         sum = 0;
        uint32_t    packed[2] = { 0u, 0u };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = static_cast<int>(roundf(v[r][i] * id));
            sum += q;
            packed[i >> 2] |= (static_cast<uint32_t>(q) & 0xffu) << (8 * (i & 3));
        }
        sum += __shfl_xor(sum, 1, 32);
        sum += __shfl_xor(sum, 2, 32);
        const uint32_t block = base / 32u, sub = block % 4u;
        uint8_t *      g     = q8 + static_cast<size_t>(block / 4u) * 144u;
        if ((tid & 3u) == 0) {
            reinterpret_cast<_Float16 *>(g)[2 * sub]     = static_cast<_Float16>(d);
            reinterpret_cast<_Float16 *>(g)[2 * sub + 1] = static_cast<_Float16>(d * static_cast<float>(sum));
        }
        uint32_t * codes = reinterpret_cast<uint32_t *>(g + 16u + sub * 32u + (base % 32u));
        codes[0]         = packed[0];
        codes[1]         = packed[1];
    }
}

// ---------------------------------------------------------------------------------------------
// Q6_K block (256 values, 210 bytes): ql[128], qh[64], scales[16] (int8), d (f16).
// Grid: n_embd / 16 workgroups of 256 threads, half a wave per output row.
//   experts f32 [n_used][n_embd]; route_w f32 [n_used]; act f32 [k_shared]; w_d Q6_K rows of k_shared;
//   residual f32 [n_embd]; out f32 [n_embd]
// flags bit 0: multiply experts by route_w; bit 1: add residual; bit 2: see the end of the kernel.
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_moe_tail_q6_k)(const float * __restrict__ experts, const float * __restrict__ route_w,
                  const float * __restrict__ act, const uint8_t * __restrict__ w_d,
                  const float * __restrict__ residual, float * __restrict__ out, const float * __restrict__ w_norm,
                  uint32_t * __restrict__ counter, float * __restrict__ y, uint8_t * __restrict__ y_q8, uint32_t n_embd,
                  uint32_t n_used, uint32_t k_shared, uint32_t flags, uint32_t eps_bits) {
    __shared__ float xs[4096];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t wave = tid >> 5;
    for (uint32_t i = tid; i < k_shared; i += 256u) {
        xs[i] = act[i];
    }
    __syncthreads();
    // half a wave per output row, 16 rows per workgroup; lane -> half n = l / 8, values l = 4j..4j+3
    const uint32_t hl = lane & 15u;
    const uint32_t r  = blockIdx.x * 16u + wave * 2u + (lane >> 4);
    const uint32_t rr = r < n_embd ? r : n_embd - 1u;
    const uint32_t blocks = k_shared / 256u;
    const uint8_t * row   = w_d + static_cast<size_t>(rr) * blocks * 210u;
    const uint32_t n = hl >> 3;
    const uint32_t j = hl & 7u;
    float          acc = 0.0f;
#pragma unroll 2
    for (uint32_t b = 0; b < blocks; ++b) {
        const uint8_t *  blk = row + b * 210u;
        const uint16_t * pa  = reinterpret_cast<const uint16_t *>(blk + 64u * n + 4u * j);
        const uint16_t * pc  = reinterpret_cast<const uint16_t *>(blk + 64u * n + 32u + 4u * j);
        const uint16_t * ph  = reinterpret_cast<const uint16_t *>(blk + 128u + 32u * n + 4u * j);
        const uint32_t   qa  = pa[0] | (static_cast<uint32_t>(pa[1]) << 16);
        const uint32_t   qc  = pc[0] | (static_cast<uint32_t>(pc[1]) << 16);
        const uint32_t   qh  = ph[0] | (static_cast<uint32_t>(ph[1]) << 16);
        const int8_t *   sc  = reinterpret_cast<const int8_t *>(blk + 192u) + 8u * n + (j >> 2);
        const float      d   = static_cast<float>(__builtin_bit_cast(_Float16, *reinterpret_cast<const uint16_t *>(blk + 208u)));
        const float *    y   = xs + b * 256u + 128u * n + 4u * j;
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            const uint32_t a  = (qa >> (8 * t)) & 0xffu;
            const uint32_t c  = (qc >> (8 * t)) & 0xffu;
            const uint32_t h  = (qh >> (8 * t)) & 0xffu;
            const int      q1 = static_cast<int>((a & 0xFu) | ((h & 3u) << 4)) - 32;
            const int      q2 = static_cast<int>((c & 0xFu) | (((h >> 2) & 3u) << 4)) - 32;
            const int      q3 = static_cast<int>((a >> 4) | (((h >> 4) & 3u) << 4)) - 32;
            const int      q4 = static_cast<int>((c >> 4) | (((h >> 6) & 3u) << 4)) - 32;
            s0 += static_cast<float>(q1) * y[t];
            s1 += static_cast<float>(q2) * y[t + 32];
            s2 += static_cast<float>(q3) * y[t + 64];
            s3 += static_cast<float>(q4) * y[t + 96];
        }
        acc += d * (static_cast<float>(sc[0]) * s0 + static_cast<float>(sc[2]) * s1 + static_cast<float>(sc[4]) * s2 +
                    static_cast<float>(sc[6]) * s3);
    }
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        acc += __shfl_xor(acc, o, 32);
    }
    if (hl == 0 && r < n_embd) {
        float moe = 0.0f;
        for (uint32_t e = 0; e < n_used; ++e) {
            float v = experts[static_cast<size_t>(e) * n_embd + r];
            if ((flags & 1u) != 0) {
                v = __fmul_rn(v, route_w[e]);
            }
            moe = e == 0 ? v : __fadd_rn(moe, v);
        }
        float o = __fadd_rn(moe, acc);
        if ((flags & 2u) != 0) {
            o = __fadd_rn(o, residual[r]);
        }
        out[r] = o;
    }
    if ((flags & 4u) == 0) {
        return;
    }
    // flags bit 2: the last workgroup to finish writes y = rmsnorm(out) * w_norm and its block_q8_1_x4
    // copy (the next block's input norm; n_embd <= 4096, n_embd % 128 == 0)
    __shared__ uint32_t is_last;
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last = atomicAdd(counter, 1u) == (n_embd + 15u) / 16u - 1u ? 1u : 0u;  // grid size
    }
    __syncthreads();
    if (is_last == 0u) {
        return;
    }
    __threadfence();
    if (tid == 0) {
        atomicExch(counter, 0u);
    }
    norm_q8_rows(out, w_norm, y, y_q8, n_embd, eps_bits, xs);
}

// ---------------------------------------------------------------------------------------------
// glm_moe_sum_f32: out[r] = (((w0 e0 + w1 e1) + ...) + shared[r]) + residual[r] (ggml order and
// rounding of the unfused graph). Grid ceil(n / 256), one row per thread. flags bit 0: residual;
// bit 2: the last workgroup also writes y = rmsnorm(out) * w_norm and its block_q8_1_x4 copy.
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(glm_moe_sum_f32)(const float * __restrict__ experts, const float * __restrict__ route_w,
                const float * __restrict__ shared, const float * __restrict__ residual, float * __restrict__ out,
                const float * __restrict__ w_norm, uint32_t * __restrict__ counter, float * __restrict__ y,
                uint8_t * __restrict__ y_q8, uint32_t n_embd, uint32_t n_used, uint32_t flags, uint32_t eps_bits) {
    __shared__ float    red[8];
    __shared__ uint32_t is_last;
    const uint32_t      tid = threadIdx.x;
    const uint32_t      r   = blockIdx.x * 256u + tid;
    if (r < n_embd) {
        float moe = 0.0f;
        for (uint32_t e = 0; e < n_used; ++e) {
            const float v = __fmul_rn(experts[static_cast<size_t>(e) * n_embd + r], route_w[e]);
            moe           = e == 0 ? v : __fadd_rn(moe, v);
        }
        float o = __fadd_rn(moe, shared[r]);
        if ((flags & 1u) != 0) {
            o = __fadd_rn(o, residual[r]);
        }
        out[r] = o;
    }
    if ((flags & 4u) == 0) {
        return;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        is_last = atomicAdd(counter, 1u) == (n_embd + 255u) / 256u - 1u ? 1u : 0u;  // grid size
    }
    __syncthreads();
    if (is_last == 0u) {
        return;
    }
    __threadfence();
    if (tid == 0) {
        atomicExch(counter, 0u);
    }
    norm_q8_rows(out, w_norm, y, y_q8, n_embd, eps_bits, red);
}
