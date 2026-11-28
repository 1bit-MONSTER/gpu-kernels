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

// GEAK-optimised (kernel_workflow run wf_0672a2ce-b37, task geak-tasks/moe-down-q6k-decode): standalone
// 50.82 us/launch on Coder's 8 routes 768 -> 2048 with experts rotating over all 128 (baseline 59.88 us).
// Dispatched by dispatch-hip-moe-down-q6k.cpp through the fork's routed-down hook; the binding order is the
// Loom kernel's (llm.routed_ffn.decode_down_next_q8). eps arrives as its f32 bit pattern (launch constants are u32).

// Fused MoE decode "down" projection for Qwen3-MoE on HRX (one token), the HIP counterpart of the Loom
// export qwen3_moe_routed_down_q6k_f32_wave64_next_q8 (kernel-corpus/kernels/qwen_moe/qwen3_moe/
// routed_down_q6k.loom + routed_down_next_q8.loom + attention_prepare_quantized.loom).
//
//   out[c] += sum_r w[r] * dot(W[id[r]][c][:], x[r][:])          c in [0, output_size), r in [0, route_count)
//   then, once every output tile of this launch has stored its channels:
//   next_q8 = q8_1_x4( rmsnorm(out) * norm_weight )               (eps given by the caller, 1e-6 for Qwen3)
//
// Buffers (the HRX binding order of the Loom export):
//   input           f32  [route_count][input_size]        SwiGLU output per routed expert, route-major
//   route_ids       i32  [route_id_stride]                 only the first route_count entries are read
//   route_weights   f32  [route_count]                     normalised top-k weights
//   weight          Q6_K GGUF raw [expert_count][output_size][input_size/256][210 bytes]
//                   block_q6_K = { u8 ql[128]; u8 qh[64]; i8 scales[16]; f16 d; }
//   output          f32  [output_size]                     residual on entry, updated in place
//   norm_weight     f32  [output_size]                     next layer's RMSNorm weight
//   completion_counter u32 [1]                             0 on entry, restored to 0 by the last workgroup
//   next_q8         block_q8_1_x4 [output_size/128] = 144 bytes each:
//                   f16 ds[4][2] (d0 s0 d1 s1 d2 s2 d3 s3), then i8 qs[4][32]; block b of the group holds
//                   values 32b..32b+31 in order; d = amax/127, q = roundf(v / d), s = d * sum(q)
//
// Baseline geometry (correct first, not fast): one wave32 per output channel, 8 waves per workgroup,
// output_size/8 workgroups. Lane l of a wave handles element 32*i + l of each 256-value Q6_K block
// (i = 0..7), so a wave reads a block's ql/qh bytes contiguously. Sums are f32: per lane over blocks and
// elements, a butterfly reduction across the wave, then routes in order 0..route_count-1, then the
// residual. The last workgroup to arrive (device-scope atomic on completion_counter) normalises the whole
// row and writes next_q8.

#include <hip/hip_runtime.h>
#include <stdint.h>

#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

#ifndef MD_CPW
#define MD_CPW 2   // output channels per wave (interleaved independent accumulators)
#endif
#ifndef MD_WPG
#define MD_WPG 8   // waves per workgroup
#endif
#ifndef MD_STRIDED
#define MD_STRIDED 1  // 1: wave gw owns channels gw + k*nwaves (rows far apart) instead of adjacent rows
#endif
#ifndef MD_PERSIST
#define MD_PERSIST 0  // 0: one wave-slot per CPW channels; N > 0: grid of N workgroups, waves stride over channels
#endif

constexpr uint32_t kWave            = 32;
constexpr uint32_t kChanPerWave     = MD_CPW;
constexpr uint32_t kWavesPerWg      = MD_WPG;
constexpr uint32_t kChannelsPerWg   = kChanPerWave * kWavesPerWg;
constexpr uint32_t kThreads         = kWave * kWavesPerWg;
constexpr uint32_t kQ6KBlockBytes   = 210;
constexpr uint32_t kQ8GroupBytes    = 144;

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

__device__ __forceinline__ float f16_bits_to_f32(uint16_t bits) {
    return (float) __builtin_bit_cast(_Float16, bits);
}

__device__ __forceinline__ uint16_t f32_to_f16_bits(float v) {
    return __builtin_bit_cast(uint16_t, (_Float16) v);  // round to nearest even
}

// Element j (0..255) of one Q6_K block, decoded the way ggml's dequantize_row_q6_K does: (d * sc) * q.
__device__ __forceinline__ float q6k_value(const uint8_t * __restrict__ blk, uint32_t j) {
    const uint32_t half    = j >> 7;         // 0/1: which 128-value half
    const uint32_t jj      = j & 127u;
    const uint32_t quarter = jj >> 5;        // 0..3 within the half
    const uint32_t l       = jj & 31u;
    const uint8_t  ql      = blk[half * 64u + l + (quarter & 1u) * 32u];
    const uint8_t  qh      = blk[128u + half * 32u + l];
    const int8_t   sc      = (int8_t) blk[192u + half * 8u + (l >> 4) + 2u * quarter];
    const uint16_t dbits   = (uint16_t) blk[208] | ((uint16_t) blk[209] << 8);
    const uint32_t lo      = (quarter >= 2u) ? (uint32_t) (ql >> 4) : (uint32_t) (ql & 0x0Fu);
    const uint32_t hi      = ((uint32_t) qh >> (2u * quarter)) & 3u;
    const int      q       = (int) (lo | (hi << 4)) - 32;
    const float    d       = f16_bits_to_f32(dbits);
    return (d * (float) sc) * (float) q;
}


#ifndef MD_COMBO
#define MD_COMBO 1    // 1: release-only fences + one acquire in the last workgroup (r1_d1)
#endif
#ifndef MD_WIDE
#define MD_WIDE 1     // 1: K == 768 fast path with dword lane loads (one dword = 4 adjacent ql/qh bytes)
#endif
#ifndef MD_PREFETCH
#define MD_PREFETCH 1 // 1: software pipeline, route r+1's three blocks are in flight while route r is computed
#endif

// Unaligned dword loads: a Q6_K block starts on a 2-byte boundary (210 B), and gfx11 global loads
// run in unaligned mode under KFD, so a plain dword/qword load at a 2-aligned address is legal.
__device__ __forceinline__ uint32_t ld_u32(const uint8_t * p) {
    return *reinterpret_cast<const uint32_t *>(__builtin_assume_aligned(p, 1));
}
__device__ __forceinline__ uint2 ld_u64(const uint8_t * p) {
    return *reinterpret_cast<const uint2 *>(__builtin_assume_aligned(p, 1));
}

// Wide-load lane mapping for one 256-value Q6_K block (16 values per lane and channel ... 8 here):
//   lane = 16*h + 8*qp + g   (h: 128-value half, qp: quarter pair {qp, qp+2}, g: 4-byte group, l = 4g..4g+3)
//   ql dword at h*64 + 32*qp + 4g (low nibbles -> quarter qp, high nibbles -> quarter qp+2) = 4*lane
//   qh dword at 128 + h*32 + 4g   (bits 2qp / 2qp+4)
//   scales: 8 bytes at 192 + h*8; byte (g>>2) + 2qp of the low dword (quarter qp) / high dword (qp+2)
//   x: float4 at h*128 + 32*qp + 4g (quarter qp) and +64 (quarter qp+2)
struct Q6Slot {
    float4   xa, xb;
    uint32_t ql[kChanPerWave];
    uint32_t qh[kChanPerWave];
    uint2    sc[kChanPerWave];
    uint32_t d[kChanPerWave];
};

#ifndef MD_SB
#define MD_SB 1       // 1: sched_barrier around the refill loads so the scheduler cannot sink them below the FMAs
#endif
#if MD_SB
#define MD_SCHED_FENCE() do { __builtin_amdgcn_sched_barrier(0); asm volatile("" ::: "memory"); } while (0)
#else
#define MD_SCHED_FENCE() do { } while (0)
#endif

#ifndef MD_AUX
#define MD_AUX 2      // cache-policy bits of the weight loads (gfx11: 1 glc, 2 slc, 4 dlc); slc measured best (glc, dlc lose)
#endif

// Buffer loads keep the per-route/per-channel base in SGPRs (soffset) and only three constant lane
// offsets in VGPRs, instead of a 64-bit VGPR address pair per load.
__device__ __forceinline__ __amdgpu_buffer_rsrc_t make_rsrc(const void * p) {
    return __builtin_amdgcn_make_buffer_rsrc(const_cast<void *>(p), (short) 0, 0x7FFFFFFF, 0x31004000);
}

__device__ __forceinline__ void q6_load(Q6Slot & s, const uint8_t * __restrict__ weight, __amdgpu_buffer_rsrc_t xr,
                                        uint32_t expert, uint32_t r, uint32_t b,
                                        const uint32_t (&cc)[kChanPerWave], uint32_t output_size, uint32_t lane) {
    const __amdgpu_buffer_rsrc_t wr = make_rsrc(weight + (size_t) expert * output_size * (3u * kQ6KBlockBytes));
    const uint32_t h = lane >> 4, qp = (lane >> 3) & 1u, g = lane & 7u;
    const uint32_t xo = 4u * (h * 128u + qp * 32u + g * 4u);
    const uint32_t xs = 4u * (r * 768u + b * 256u);
    s.xa = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(xr, xo, xs, 0));
    s.xb = __builtin_bit_cast(float4, __builtin_amdgcn_raw_buffer_load_b128(xr, xo + 256u, xs, 0));
    const uint32_t qho = 128u + h * 32u + g * 4u;
    const uint32_t sco = 192u + h * 8u;
#pragma unroll
    for (uint32_t k = 0; k < kChanPerWave; ++k) {
        const uint32_t so = cc[k] * (3u * kQ6KBlockBytes) + b * kQ6KBlockBytes;
        s.ql[k] = __builtin_amdgcn_raw_buffer_load_b32(wr, 4u * lane, so, MD_AUX);
        s.qh[k] = __builtin_amdgcn_raw_buffer_load_b32(wr, qho, so, MD_AUX);
        s.sc[k] = __builtin_bit_cast(uint2, __builtin_amdgcn_raw_buffer_load_b64(wr, sco, so, MD_AUX));
        s.d[k]  = __builtin_amdgcn_raw_buffer_load_b16(wr, 0u, so + 208u, MD_AUX);
    }
}

#ifndef MD_F16DQ
#define MD_F16DQ 1    // 1: bytes -> f16 (1024 + q) magic, packed subtract, f16 operand folded into v_fma_mix_f32
#endif
typedef _Float16 md_h2 __attribute__((ext_vector_type(2)));

__device__ __forceinline__ float q6_dot4(uint32_t v, float4 x) {
    // v holds four 6-bit quants (one per byte, 0..63); (q - 32) is exact in f16 and in f32
#if MD_F16DQ
    const md_h2 off = {(_Float16) 1056.0f, (_Float16) 1056.0f};
    const md_h2 e = __builtin_bit_cast(md_h2, (v & 0x00FF00FFu) | 0x64006400u) - off;         // q0, q2
    const md_h2 o = __builtin_bit_cast(md_h2, ((v >> 8) & 0x00FF00FFu) | 0x64006400u) - off;  // q1, q3
    float p = (float) e.x * x.x;
    p = fmaf((float) o.x, x.y, p);
    p = fmaf((float) e.y, x.z, p);
    p = fmaf((float) o.y, x.w, p);
    return p;
#else
    float p = ((float) (v & 0xFFu) - 32.0f) * x.x;
    p = fmaf((float) ((v >> 8) & 0xFFu) - 32.0f, x.y, p);
    p = fmaf((float) ((v >> 16) & 0xFFu) - 32.0f, x.z, p);
    p = fmaf((float) (v >> 24) - 32.0f, x.w, p);
    return p;
#endif
}

__device__ __forceinline__ void q6_compute(const Q6Slot & s, float (&acc)[kChanPerWave], uint32_t lane) {
    const uint32_t qp = (lane >> 3) & 1u, g = lane & 7u;
    const uint32_t hshift  = 2u * qp;
    const uint32_t scshift = 8u * ((g >> 2) + 2u * qp);
#pragma unroll
    for (uint32_t k = 0; k < kChanPerWave; ++k) {
        const uint32_t hb  = s.qh[k] >> hshift;
        const uint32_t vlo = (s.ql[k] & 0x0F0F0F0Fu) | ((hb & 0x03030303u) << 4);
        const uint32_t vhi = ((s.ql[k] >> 4) & 0x0F0F0F0Fu) | (((hb >> 4) & 0x03030303u) << 4);
        const float d   = f16_bits_to_f32((uint16_t) s.d[k]);
        const float sc0 = (float) (int8_t) (s.sc[k].x >> scshift);
        const float sc1 = (float) (int8_t) (s.sc[k].y >> scshift);
        acc[k] = fmaf(d * sc0, q6_dot4(vlo, s.xa), acc[k]);
        acc[k] = fmaf(d * sc1, q6_dot4(vhi, s.xb), acc[k]);
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(moe_down_q6k_f32_next_q8)(const float * __restrict__ input, const int32_t * __restrict__ route_ids,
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

    const uint32_t lane    = threadIdx.x % kWave;
    const uint32_t wave    = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);  // wave-uniform: channel math in SGPRs
    const uint32_t nblocks = input_size / 256u;
    const size_t   row_bytes = (size_t) nblocks * kQ6KBlockBytes;

    // Wave gw owns kChanPerWave channels (adjacent rows, or gw + k*nw when MD_STRIDED); a persistent grid strides gw.
    const uint32_t wave_stride = gridDim.x * kWavesPerWg;
    for (uint32_t gw = blockIdx.x * kWavesPerWg + wave; gw * kChanPerWave < output_size;
         gw += (MD_PERSIST ? wave_stride : output_size)) {
        const uint32_t c0 = gw * kChanPerWave;
        const uint32_t nw = (output_size + kChanPerWave - 1u) / kChanPerWave;
        uint32_t ch[kChanPerWave];  // channel of slot k, clamped for loads
#pragma unroll
        for (uint32_t k = 0; k < kChanPerWave; ++k) ch[k] = MD_STRIDED ? gw + k * nw : c0 + k;
        float routed[kChanPerWave];
#pragma unroll
        for (uint32_t k = 0; k < kChanPerWave; ++k) routed[k] = 0.0f;
        if (MD_WIDE && input_size == 768u && route_count > 0u) {
            uint32_t cc[kChanPerWave];
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) cc[k] = ch[k] < output_size ? ch[k] : output_size - 1u;
            const __amdgpu_buffer_rsrc_t xr = make_rsrc(input);
            float tot[kChanPerWave];
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) tot[k] = 0.0f;
#if MD_PREFETCH
            // Software pipeline: slot b holds route r's block b; once it is consumed it is refilled with
            // route r+1's block b (clamped to the last route, branch-free), so three blocks per channel
            // are always in flight and each wait is a partial vmcnt.
            Q6Slot s0, s1, s2;
            uint32_t e_cur = (uint32_t) route_ids[0];
            q6_load(s0, weight, xr, e_cur, 0, 0, cc, output_size, lane);
            MD_SCHED_FENCE();
            q6_load(s1, weight, xr, e_cur, 0, 1, cc, output_size, lane);
            MD_SCHED_FENCE();
            q6_load(s2, weight, xr, e_cur, 0, 2, cc, output_size, lane);
            MD_SCHED_FENCE();
            // Routes 0..route_count-2 refill their slots with the next route; the last route only drains.
            for (uint32_t r = 0; r + 1u < route_count; ++r) {
                const uint32_t e_n = (uint32_t) route_ids[r + 1u];
                const float    rw  = route_weights[r];
                float ra[kChanPerWave];
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) ra[k] = 0.0f;
                q6_compute(s0, ra, lane);
                MD_SCHED_FENCE();
                q6_load(s0, weight, xr, e_n, r + 1u, 0, cc, output_size, lane);
                MD_SCHED_FENCE();
                q6_compute(s1, ra, lane);
                MD_SCHED_FENCE();
                q6_load(s1, weight, xr, e_n, r + 1u, 1, cc, output_size, lane);
                MD_SCHED_FENCE();
                q6_compute(s2, ra, lane);
                MD_SCHED_FENCE();
                q6_load(s2, weight, xr, e_n, r + 1u, 2, cc, output_size, lane);
                MD_SCHED_FENCE();
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) tot[k] = fmaf(ra[k], rw, tot[k]);
            }
            {
                const float rw = route_weights[route_count - 1u];
                float ra[kChanPerWave];
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) ra[k] = 0.0f;
                q6_compute(s0, ra, lane);
                q6_compute(s1, ra, lane);
                q6_compute(s2, ra, lane);
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) tot[k] = fmaf(ra[k], rw, tot[k]);
            }
#else
            for (uint32_t r = 0; r < route_count; ++r) {
                float ra[kChanPerWave];
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) ra[k] = 0.0f;
#pragma unroll
                for (uint32_t b = 0; b < 3u; ++b) {
                    Q6Slot s;
                    q6_load(s, weight, xr, (uint32_t) route_ids[r], r, b, cc, output_size, lane);
                    q6_compute(s, ra, lane);
                }
                const float rw = route_weights[r];
#pragma unroll
                for (uint32_t k = 0; k < kChanPerWave; ++k) tot[k] = fmaf(ra[k], rw, tot[k]);
            }
#endif
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) routed[k] = wave_sum(tot[k]);
        } else
        for (uint32_t r = 0; r < route_count; ++r) {
            const uint32_t expert = (uint32_t) route_ids[r];
            const float    rw     = route_weights[r];
            const uint8_t * row   = weight + (size_t) expert * output_size * row_bytes;
            const float *   x     = input + (size_t) r * input_size;
            float lane_sum[kChanPerWave];
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) lane_sum[k] = 0.0f;
            for (uint32_t b = 0; b < nblocks; ++b) {
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t j  = i * kWave + lane;
                    const float    xv = x[b * 256u + j];
#pragma unroll
                    for (uint32_t k = 0; k < kChanPerWave; ++k) {
                        // branch-free: a channel past the end re-reads the last row, its sum is never stored
                        const uint32_t cc  = ch[k] < output_size ? ch[k] : output_size - 1u;
                        const uint8_t * blk = row + (size_t) cc * row_bytes + (size_t) b * kQ6KBlockBytes;
                        lane_sum[k] = fmaf(q6k_value(blk, j), xv, lane_sum[k]);
                    }
                }
            }
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) {
                const float route_sum = wave_sum(lane_sum[k]);
                routed[k] = fmaf(route_sum, rw, routed[k]);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (uint32_t k = 0; k < kChanPerWave; ++k) {
                if (ch[k] < output_size) output[ch[k]] = output[ch[k]] + routed[k];
            }
#if MD_COMBO
            // Release at agent scope: on gfx11 this is only s_waitcnt vscnt(0) (L0/L1 are write-through),
            // no cache invalidate, unlike __threadfence (seq_cst = release + acquire invalidates).
            __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
#else
            __threadfence();
#endif
        }
    }

    // Completion: one release-ordered arrival per workgroup; the last of gridDim.x normalises the row.
    __syncthreads();
    if (threadIdx.x == 0) {
#if MD_COMBO
        arrival = __hip_atomic_fetch_add(completion_counter, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#else
        __threadfence();
        arrival = __hip_atomic_fetch_add(completion_counter, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
#endif
    }
    __syncthreads();
    if (arrival != gridDim.x - 1u) {
        return;
    }
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (output_size == kThreads * 8u) {
        // Fast path (Qwen3 hidden 2048): thread t owns values 8t..8t+7, so a 32-value q8 block is 4 lanes
        // and all 64 blocks are done in one pass with 2-round quad reductions.
        const uint32_t t = threadIdx.x;
        const float4 * o4 = reinterpret_cast<const float4 *>(output) + 2u * t;
        const float4 * n4 = reinterpret_cast<const float4 *>(norm_weight) + 2u * t;
        const float4 a0 = o4[0], a1 = o4[1];
        const float4 w0 = n4[0], w1 = n4[1];
        const float v[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
        const float w[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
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
        const uint32_t qblk = t >> 2;          // q8 block 0..63
        const uint32_t sub  = t & 3u;          // 8-value slice inside the block
        uint8_t * group = next_q8 + (size_t) (qblk >> 2) * kQ8GroupBytes;
        const uint32_t bi = qblk & 3u;
        *reinterpret_cast<uint2 *>(group + 16u + bi * 32u + sub * 8u) = make_uint2(lo, hi);
        if (sub == 0u) {
            const uint32_t dsw = (uint32_t) f32_to_f16_bits(d) | ((uint32_t) f32_to_f16_bits(qsum * d) << 16);
            *reinterpret_cast<uint32_t *>(group + bi * 4u) = dsw;
        }
    } else {
        // Generic path: RMS over the complete updated row.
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

        // One q8_1 block (32 values) per wave iteration: lane l owns value 32*blk + l.
        const uint32_t q8_blocks = output_size / 32u;
        for (uint32_t qb = wave; qb < q8_blocks; qb += kThreads / kWave) {
            const uint32_t c  = qb * 32u + lane;
            const float    v  = output[c];
            const float    nv = (v * scale) * norm_weight[c];
            const float    amax = wave_max(fabsf(nv));
            const float    d    = amax / 127.0f;
            const float    id   = d != 0.0f ? 1.0f / d : 0.0f;
            const float    qf   = roundf(nv * id);
            const float    qsum = wave_sum(qf);
            uint8_t * group = next_q8 + (size_t) (qb / 4u) * kQ8GroupBytes;
            const uint32_t bi = qb % 4u;
            group[16u + bi * 32u + lane] = (uint8_t) (int8_t) qf;
            if (lane == 0) {
                uint16_t * ds = (uint16_t *) group;
                ds[2u * bi]      = f32_to_f16_bits(d);
                ds[2u * bi + 1u] = f32_to_f16_bits(qsum * d);
            }
        }
    }

    // Every q8 store lands (vscnt wait per wave) before the counter is reset for the next launch.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    if (threadIdx.x == 0) {
        __hip_atomic_store(completion_counter, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
    }
}
