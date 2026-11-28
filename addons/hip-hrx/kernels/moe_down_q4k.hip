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

// From task geak-tasks/moe-down-q4k-decode (src/moe_down_q4k.hip, the task's baseline geometry): standalone
// 38.9 us/launch median (38.7 / 39.3 / 38.9, 182.9 GB/s of weight traffic, performance mode) on Coder's 8 routes
// 768 -> 2048 with experts rotating over all 128; the 4 correctness cases pass. Dispatched by
// dispatch-hip-moe-down-q6k.cpp through the fork's routed-down hook; the binding order is the Loom kernel's
// (llm.routed_ffn.decode_down_next_q8). eps arrives as its f32 bit pattern (launch constants are u32).

// Fused MoE decode "down" projection for Qwen3-MoE on HRX (one token), Q4_K expert weights, the HIP counterpart
// of the Loom export qwen3_moe_routed_down_q4k_q8_1_x4_next_q8 (kernel-corpus/kernels/qwen_moe/qwen3_moe/
// routed_down_q4k.loom, its row contraction qwen3_moe_q4k_q8_1_x4_paired_block_lane in routed_gate_up_swiglu_q4k.loom,
// routed_down_next_q8.loom + attention_prepare_quantized.loom for the completion epilogue).
//
//   out[c] += sum_r w[r] * sum_g [ (d8[r][g] * d*sc[c][g]) * isum(q4[c][g], q8[r][g]) - dmin*m[c][g] * s8[r][g] ]
//   then, once every output tile of this launch has stored its channels:
//   next_q8 = q8_1_x4( rmsnorm(out) * norm_weight )               (eps given by the caller, 1e-6 for Qwen3)
//
// g runs over the 32-value groups of a row (input_size/32 of them), isum is the exact integer dot of the 32
// unsigned 4-bit codes with the 32 int8 activation codes. s8 is the activation block's STORED f16 sum
// (d8 * sum q8, written by the producer); when the stored s8 is not finite (|s8| > 65504, a block of large
// same-signed activations, engine #2186) it is rebuilt from the codes as d8 * sum(q8). This is the Loom kernel's
// rule and is part of the contract.
//
// Buffers (the HRX binding order of the Loom export; the matcher binds the q8_1_x4 alternate of the SwiGLU output
// for Q4_K down weights, dispatch-routed-ffn.cpp input_is_q8):
//   input_q8        block_q8_1_x4 [route_count][input_size/128], 144 bytes each (route-major, 864 B per route at K=768):
//                   f16 ds[4][2] (d0 s0 d1 s1 d2 s2 d3 s3), then i8 qs[4][32]; block b of the group holds values
//                   32b..32b+31 of the route's row in order
//   route_ids       i32  [route_id_stride]                 only the first route_count entries are read
//   route_weights   f32  [route_count]                     normalised top-k weights
//   weight          Q4_K GGUF raw [expert_count][output_size][input_size/256][144 bytes]
//                   block_q4_K = { f16 d; f16 dmin; u8 scales[12]; u8 qs[128]; }
//                   qs[32p + l]: low nibble = value 64p + l (group 2p), high nibble = value 64p + 32 + l (group 2p+1)
//   output          f32  [output_size]                     residual on entry, updated in place
//   norm_weight     f32  [output_size]                     next layer's RMSNorm weight
//   completion_counter u32 [1]                             0 on entry, restored to 0 by the last workgroup
//   next_q8         block_q8_1_x4 [output_size/128] = 144 bytes each, same layout as input_q8;
//                   d = amax/127, q = roundf(v / d), s = d * sum(q)
//
// Baseline geometry (taken from the Q6_K task's GEAK result where the format allows): wave32, 2 output channels per
// wave (channels gw and gw + output_size/2), 8 waves per workgroup, so output_size/16 workgroups in one resident pass;
// release-only fences with one acquire in the last workgroup. Lane l = 8p + g of a wave reads dword l of a Q4_K
// block's 128 code bytes (both nibbles: groups 2p and 2p+1, values 4g..4g+3 of each) and the matching activation
// dwords, so one integer dot4 per group per lane. Sums are f32: per lane over blocks, a butterfly across the wave,
// routes in order 0..route_count-1 (weighted by fmaf), then the residual. Plain global loads, no prefetch pipeline.

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr uint32_t kWave          = 32;
constexpr uint32_t kChanPerWave   = 2;
constexpr uint32_t kWavesPerWg    = 8;
constexpr uint32_t kChannelsPerWg = kChanPerWave * kWavesPerWg;
constexpr uint32_t kThreads       = kWave * kWavesPerWg;
constexpr uint32_t kQ4KBlockBytes = 144;
constexpr uint32_t kQ8GroupBytes  = 144;

__device__ __forceinline__ float wave_sum(float v) {
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) {
        v += __shfl_xor(v, o, kWave);
    }
    return v;
}

__device__ __forceinline__ float wave_max(float v) {
#pragma unroll
    for (int o = kWave / 2; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor(v, o, kWave));
    }
    return v;
}

__device__ __forceinline__ float f16_bits_to_f32(uint32_t bits) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) bits);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    return __builtin_bit_cast(uint16_t, (_Float16) v);  // round to nearest even
}

// Signed 8-bit dot4 (v_dot4_i32_iu8 on gfx11): the Q4_K codes are 0..15, so a signed read of them is exact.
__device__ __forceinline__ int dot4_i8(uint32_t a, uint32_t b) {
    return __builtin_amdgcn_sudot4(true, (int) a, true, (int) b, 0, false);
}

// get_scale_min_k4 of ggml-quants.c for group j (0..7) of a 12-byte scale header held as three dwords.
__device__ __forceinline__ void q4k_scale_min(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t j, uint32_t & sc,
                                              uint32_t & m) {
    const uint32_t sh = 8u * (j & 3u);
    if (j < 4u) {
        sc = (s0 >> sh) & 63u;
        m  = (s1 >> sh) & 63u;
    } else {
        sc = ((s2 >> sh) & 0x0Fu) | (((s0 >> sh) >> 6) & 3u) << 4;
        m  = ((s2 >> sh) >> 4 & 0x0Fu) | (((s1 >> sh) >> 6) & 3u) << 4;
    }
}

// This lane's 1/8 share of a group's minimum term: s8 / 8 when the stored f16 sum is finite, otherwise the lane's
// own four codes times d8 (the eight lanes of a group rebuild d8 * sum(q8) between them).
__device__ __forceinline__ float q8_sum_share(float s8, float d8, uint32_t codes) {
    if (fabsf(s8) <= 65504.0f) {
        return s8 * 0.125f;
    }
    return d8 * (float) dot4_i8(codes, 0x01010101u);
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(moe_down_q4k_q8_next_q8)(const uint8_t * __restrict__ input_q8, const int32_t * __restrict__ route_ids,
                                 const float * __restrict__ route_weights, const uint8_t * __restrict__ weight,
                                 float * output, const float * __restrict__ norm_weight,
                                 uint32_t * completion_counter, uint8_t * __restrict__ next_q8,
                                 uint32_t input_size, uint32_t route_count, uint32_t route_id_stride,
                                 uint32_t expert_count, uint32_t output_size, uint32_t eps_bits) {
    const float eps = __builtin_bit_cast(float, eps_bits);
    (void) route_id_stride;  // one token: only row 0 of route_ids is read
    (void) expert_count;     // ids are trusted to be < expert_count (the graph's argsort guarantees it)

    __shared__ float    red[kThreads / kWave];
    __shared__ uint32_t arrival;

    const uint32_t lane      = threadIdx.x % kWave;
    const uint32_t wave      = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
    const uint32_t nblocks   = input_size / 256u;
    const size_t   row_bytes = (size_t) nblocks * kQ4KBlockBytes;
    const size_t   q8_row_bytes = (size_t) (input_size / 128u) * kQ8GroupBytes;
    const uint32_t p = lane >> 3;  // group pair 0..3 of a Q4_K block: groups 2p (low nibbles) and 2p+1 (high)
    const uint32_t g = lane & 7u;  // values 4g..4g+3 of each of the two groups

    const uint32_t nw = (output_size + kChanPerWave - 1u) / kChanPerWave;  // waves needed
    const uint32_t gw = blockIdx.x * kWavesPerWg + wave;
    if (gw < nw) {
        uint32_t ch[kChanPerWave], cc[kChanPerWave];
#pragma unroll
        for (uint32_t k = 0; k < kChanPerWave; ++k) {
            ch[k] = gw + k * nw;
            cc[k] = ch[k] < output_size ? ch[k] : output_size - 1u;  // branch-free: clamp the load row
        }
        float tot[kChanPerWave];
#pragma unroll
        for (uint32_t k = 0; k < kChanPerWave; ++k) tot[k] = 0.0f;

        for (uint32_t r = 0; r < route_count; ++r) {
            const uint32_t  expert = (uint32_t) route_ids[r];
            const float     rw     = route_weights[r];
            const uint8_t * xrow   = input_q8 + (size_t) r * q8_row_bytes;
            const uint8_t * wexp   = weight + (size_t) expert * output_size * row_bytes;
            float ra[kChanPerWave];
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) ra[k] = 0.0f;
            for (uint32_t b = 0; b < nblocks; ++b) {
                // activation blocks kb = 8b + 2p (low) and kb + 1 (high): same q8_1_x4 group, inner blocks 2(p&1), +1
                const uint8_t * grp = xrow + (size_t) (2u * b + (p >> 1)) * kQ8GroupBytes;
                const uint32_t  bi  = 2u * (p & 1u);
                const uint2     ds  = *reinterpret_cast<const uint2 *>(grp + 4u * bi);
                const uint32_t  xlo = *reinterpret_cast<const uint32_t *>(grp + 16u + 32u * bi + 4u * g);
                const uint32_t  xhi = *reinterpret_cast<const uint32_t *>(grp + 16u + 32u * (bi + 1u) + 4u * g);
                const float d8lo = f16_bits_to_f32(ds.x & 0xFFFFu), s8lo = f16_bits_to_f32(ds.x >> 16);
                const float d8hi = f16_bits_to_f32(ds.y & 0xFFFFu), s8hi = f16_bits_to_f32(ds.y >> 16);
                const float mslo = q8_sum_share(s8lo, d8lo, xlo);
                const float mshi = q8_sum_share(s8hi, d8hi, xhi);
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) {
                    const uint8_t * blk = wexp + (size_t) cc[k] * row_bytes + (size_t) b * kQ4KBlockBytes;
                    const uint4     hdr = *reinterpret_cast<const uint4 *>(blk);  // d, dmin, scales[12]
                    const uint32_t  qs  = *reinterpret_cast<const uint32_t *>(blk + 16u + 4u * lane);
                    const float d    = f16_bits_to_f32(hdr.x & 0xFFFFu);
                    const float dmin = f16_bits_to_f32(hdr.x >> 16);
                    uint32_t sc0, m0, sc1, m1;
                    q4k_scale_min(hdr.y, hdr.z, hdr.w, 2u * p, sc0, m0);
                    q4k_scale_min(hdr.y, hdr.z, hdr.w, 2u * p + 1u, sc1, m1);
                    const int ilo = dot4_i8(qs & 0x0F0F0F0Fu, xlo);
                    const int ihi = dot4_i8((qs >> 4) & 0x0F0F0F0Fu, xhi);
                    float c = (d8lo * (d * (float) sc0)) * (float) ilo;
                    c       = fmaf(-(dmin * (float) m0), mslo, c);
                    c       = fmaf(d8hi * (d * (float) sc1), (float) ihi, c);
                    c       = fmaf(-(dmin * (float) m1), mshi, c);
                    ra[k] += c;
                }
            }
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) tot[k] = fmaf(ra[k], rw, tot[k]);
        }
        float routed[kChanPerWave];
#pragma unroll
        for (uint32_t k = 0; k < kChanPerWave; ++k) routed[k] = wave_sum(tot[k]);
        if (lane == 0) {
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) {
                if (ch[k] < output_size) output[ch[k]] = output[ch[k]] + routed[k];
            }
            // Release at agent scope: this wave's output stores are visible before its workgroup's arrival.
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        }
    }

    // Completion: one release-ordered arrival per workgroup; the last of gridDim.x normalises the row.
    __syncthreads();
    if (threadIdx.x == 0) {
        arrival = __hip_atomic_fetch_add(completion_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
    __syncthreads();
    if (arrival != gridDim.x - 1u) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (output_size == kThreads * 8u) {
        // Fast path (Qwen3 hidden 2048): thread t owns values 8t..8t+7, so a 32-value q8 block is 4 lanes.
        const uint32_t t  = threadIdx.x;
        const float4 * o4 = reinterpret_cast<const float4 *>(output) + 2u * t;
        const float4 * n4 = reinterpret_cast<const float4 *>(norm_weight) + 2u * t;
        const float4 a0 = o4[0], a1 = o4[1];
        const float4 w0 = n4[0], w1 = n4[1];
        const float v[8] = { a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w };
        const float w[8] = { w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w };
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            ss = fmaf(v[i], v[i], ss);
        }
        ss = wave_sum(ss);
        if (lane == 0) {
            red[wave] = ss;
        }
        __syncthreads();
        float total = 0.0f;
#pragma unroll
        for (uint32_t k = 0; k < kThreads / kWave; ++k) {
            total += red[k];
        }
        const float scale = 1.0f / sqrtf(total / (float) output_size + eps);

        float nv[8];
        float amax = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            nv[i] = (v[i] * scale) * w[i];
            amax  = fmaxf(amax, fabsf(nv[i]));
        }
        amax = fmaxf(amax, __shfl_xor(amax, 1, kWave));
        amax = fmaxf(amax, __shfl_xor(amax, 2, kWave));
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        float    qsum = 0.0f;
        uint32_t lo = 0, hi = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float    qf = roundf(nv[i] * id);
            const uint32_t qb = (uint32_t) (uint8_t) (int8_t) qf;
            qsum += qf;
            if (i < 4) {
                lo |= qb << (8 * i);
            } else {
                hi |= qb << (8 * (i - 4));
            }
        }
        qsum += __shfl_xor(qsum, 1, kWave);
        qsum += __shfl_xor(qsum, 2, kWave);
        const uint32_t qblk  = t >> 2;  // q8 block 0..63
        const uint32_t sub   = t & 3u;  // 8-value slice inside the block
        uint8_t *      group = next_q8 + (size_t) (qblk >> 2) * kQ8GroupBytes;
        const uint32_t bi    = qblk & 3u;
        *reinterpret_cast<uint2 *>(group + 16u + bi * 32u + sub * 8u) = make_uint2(lo, hi);
        if (sub == 0u) {
            const uint32_t dsw = (uint32_t) f32_to_f16_bits(d) | ((uint32_t) f32_to_f16_bits(qsum * d) << 16);
            *reinterpret_cast<uint32_t *>(group + bi * 4u) = dsw;
        }
    } else {
        // Generic path: RMS over the complete updated row, one q8_1 block (32 values) per wave iteration.
        float ss = 0.0f;
        for (uint32_t c = threadIdx.x; c < output_size; c += kThreads) {
            const float v = output[c];
            ss = fmaf(v, v, ss);
        }
        ss = wave_sum(ss);
        if (lane == 0) {
            red[wave] = ss;
        }
        __syncthreads();
        float total = 0.0f;
        for (uint32_t k = 0; k < kThreads / kWave; ++k) {
            total += red[k];
        }
        const float scale = 1.0f / sqrtf(total / (float) output_size + eps);
        const uint32_t q8_blocks = output_size / 32u;
        for (uint32_t qb = wave; qb < q8_blocks; qb += kThreads / kWave) {
            const uint32_t c    = qb * 32u + lane;
            const float    v    = output[c];
            const float    nv   = (v * scale) * norm_weight[c];
            const float    amax = wave_max(fabsf(nv));
            const float    d    = amax / 127.0f;
            const float    id   = d != 0.0f ? 1.0f / d : 0.0f;
            const float    qf   = roundf(nv * id);
            const float    qsum = wave_sum(qf);
            uint8_t *      group = next_q8 + (size_t) (qb / 4u) * kQ8GroupBytes;
            const uint32_t bi    = qb % 4u;
            group[16u + bi * 32u + lane] = (uint8_t) (int8_t) qf;
            if (lane == 0) {
                uint16_t * ds    = (uint16_t *) group;
                ds[2u * bi]      = f32_to_f16_bits(d);
                ds[2u * bi + 1u] = f32_to_f16_bits(qsum * d);
            }
        }
    }

    // Every q8 store lands before the counter is reset for the next launch.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(completion_counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
