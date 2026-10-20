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

// Prompt/prefill flash attention, head size 128, q8_0 K/V cache, f16 mask, GQA:
//
//   out[h][t] = softmax(scale * q[h][t] . K[kvh]^T + mask) V[kvh]      kvh = h / (Hq / Hkv)
//
// fa_decode_q8.hip is one token wide; a prompt graph needs the whole batch (placement census 2026-10-20,
// gap 1: FLASH_ATTN_EXT f32 <- Q f32, K q8_0, V q8_0, mask f16 in every kvq8 prompt graph).
//
// One workgroup per (query head, tile of kTQ query tokens); it walks the KV cache in chunks of kC tokens,
// dequantizing the chunk into LDS once and running an online softmax over the chunk. K and V share the LDS
// buffer: the K chunk is dead once the scores are in, so the V chunk is loaded over it.
//
// Chunk step: dequantize K -> scores (both from LDS) -> per-row max/sum update -> dequantize V over K ->
// out = out * correction + P V. acc, rowm and rowl stay in LDS because a row's output is spread over the
// workgroup; rowc carries the online-softmax rescale of the row's running output.
//
// Bindings: q (f32, head h at h*128, token stride q_row_stride), k and v (q8_0 blocks: 34 bytes per 32
// elements, block b of a row at 34*b, head stride k_head_blocks * 34 bytes, token stride k_row_blocks * 34
// bytes), mask (f16 [n_kv, n_q], stride mask_row_stride elements), out (f32 [128, Hq, n_q] contiguous).
// Parameters: n_kv, n_q, Hq, Hkv, scale (f32 bits), q_row_stride, k_row_blocks, k_head_blocks,
// v_row_blocks, v_head_blocks, mask_row_stride.
//
// Grid: Hq * ceil(n_q / kTQ) workgroups of 256 threads.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

namespace {

constexpr uint32_t kD       = 128;
constexpr uint32_t kTQ      = 32;  // query tokens per workgroup
constexpr uint32_t kC       = 32;  // KV tokens per chunk
constexpr uint32_t kThreads = 256;
constexpr uint32_t kBlocks  = kD / 32;  // q8_0 blocks per head
constexpr uint32_t kBlockBytes = 34;

__device__ __forceinline__ float h2f(uint16_t h) {
    return (float) __builtin_bit_cast(_Float16, h);
}

// Dequantize block b of one q8_0 head row into dst[0 .. 31].
__device__ __forceinline__ void dequant_block(const uint8_t * __restrict__ base, uint32_t token_blocks,
                                              uint32_t head_blocks, uint32_t j, uint32_t kvh, uint32_t b,
                                              float * dst) {
    const uint8_t * row = base + ((size_t) j * token_blocks + (size_t) kvh * head_blocks) * kBlockBytes;
    const uint8_t * blk = row + b * kBlockBytes;
    const float     s   = h2f(*(const uint16_t *) blk);
    const int8_t *  qs  = (const int8_t *) (blk + 2);
#pragma unroll
    for (uint32_t i = 0; i < 32; ++i) {
        dst[i] = s * (float) qs[i];
    }
}

}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
fa_prompt_q8_d128(const float * __restrict__ q, const uint8_t * __restrict__ k, const uint8_t * __restrict__ v,
                  const uint16_t * __restrict__ mask, float * __restrict__ out, uint32_t n_kv, uint32_t n_q,
                  uint32_t Hq, uint32_t Hkv, uint32_t scale_bits, uint32_t q_row_stride, uint32_t k_row_blocks,
                  uint32_t k_head_blocks, uint32_t v_row_blocks, uint32_t v_head_blocks, uint32_t mask_row_stride) {
    __shared__ __attribute__((aligned(16))) float qs[kTQ][kD];
    __shared__ __attribute__((aligned(16))) float kv[kC][kD];
    __shared__ __attribute__((aligned(16))) float sp[kTQ][kC];
    __shared__ __attribute__((aligned(16))) float acc[kTQ][kD];
    __shared__ float rowm[kTQ], rowl[kTQ], rowc[kTQ];

    const uint32_t tid  = threadIdx.x;
    const uint32_t h    = blockIdx.x % Hq;
    const uint32_t tile = blockIdx.x / Hq;
    const uint32_t t0   = tile * kTQ;
    const uint32_t tn   = min(kTQ, n_q - t0);
    const uint32_t kvh  = h / (Hq / Hkv);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    for (uint32_t i = tid; i < tn * kD; i += kThreads) {
        const uint32_t t   = i >> 7, d = i & (kD - 1);
        qs[t][d] = q[(size_t) (t0 + t) * q_row_stride + (size_t) h * kD + d] * scale;
        acc[t][d] = 0.0f;
    }
    if (tid < kTQ) {
        rowm[tid] = -INFINITY;
        rowl[tid] = 0.0f;
        rowc[tid] = 1.0f;
    }
    __syncthreads();

    for (uint32_t j0 = 0; j0 < n_kv; j0 += kC) {
        const uint32_t jn = min(kC, n_kv - j0);
        // one thread per (chunk token, q8_0 block): jn * 4 <= 128 threads, 32 elements each
        if (tid < jn * kBlocks) {
            dequant_block(k, k_row_blocks, k_head_blocks, j0 + tid / kBlocks, kvh, tid % kBlocks,
                          &kv[tid / kBlocks][(tid % kBlocks) * 32u]);
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < tn * jn; idx += kThreads) {
            const uint32_t t = idx / jn, j = idx % jn;
            float          s = 0.0f;
#pragma unroll
            for (uint32_t p = 0; p < kD; p += 4) {
                const float4 a = *(const float4 *) &qs[t][p];
                const float4 b = *(const float4 *) &kv[j][p];
                s = fmaf(a.x, b.x, s);
                s = fmaf(a.y, b.y, s);
                s = fmaf(a.z, b.z, s);
                s = fmaf(a.w, b.w, s);
            }
            sp[t][j] = s + h2f(mask[(size_t) t * mask_row_stride + j0 + j]);
        }
        __syncthreads();

        if (tid < tn) {
            float mx = -INFINITY;
            for (uint32_t j = 0; j < jn; ++j) {
                mx = fmaxf(mx, sp[tid][j]);
            }
            const float m_new = fmaxf(rowm[tid], mx);
            float       corr  = 0.0f, l = 0.0f;
            const bool  live  = m_new != -INFINITY;
            if (live) {
                corr = rowm[tid] == -INFINITY ? 0.0f : __expf(rowm[tid] - m_new);
            }
            for (uint32_t j = 0; j < jn; ++j) {
                const float p = live && sp[tid][j] != -INFINITY ? __expf(sp[tid][j] - m_new) : 0.0f;
                sp[tid][j]    = p;
                l += p;
            }
            rowc[tid] = corr;
            rowl[tid] = rowl[tid] * corr + l;
            rowm[tid] = m_new;
        }
        __syncthreads();

        if (tid < jn * kBlocks) {
            dequant_block(v, v_row_blocks, v_head_blocks, j0 + tid / kBlocks, kvh, tid % kBlocks,
                          &kv[tid / kBlocks][(tid % kBlocks) * 32u]);
        }
        __syncthreads();

        for (uint32_t i = tid; i < tn * kD; i += kThreads) {
            const uint32_t t = i >> 7, d = i & (kD - 1);
            float          s = 0.0f;
            for (uint32_t j = 0; j < jn; ++j) {
                s = fmaf(sp[t][j], kv[j][d], s);
            }
            acc[t][d] = acc[t][d] * rowc[t] + s;
        }
        __syncthreads();
    }

    for (uint32_t i = tid; i < tn * kD; i += kThreads) {
        const uint32_t t = i >> 7, d = i & (kD - 1);
        const float    l = rowl[t];
        out[((size_t) (t0 + t) * Hq + h) * kD + d] = l > 0.0f ? acc[t][d] / l : 0.0f;
    }
}
