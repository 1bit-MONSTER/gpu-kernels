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

// Prompt/prefill flash attention, head size 64 or 128, q8_0 K/V cache, f16 mask, GQA:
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
// Bindings: q (f32, query token t at t*q_row_stride, head h at h*q_head_stride), k and v (q8_0 blocks: 34 bytes per 32
// elements, block b of a row at 34*b, head stride k_head_blocks * 34 bytes, token stride k_row_blocks * 34
// bytes), mask (f16 [n_kv, n_q], stride mask_row_stride elements), out (f32 [head, Hq, n_q] contiguous).
// Parameters: n_kv, n_q, Hq, Hkv, scale (f32 bits), q_row_stride, q_head_stride, k_row_blocks, k_head_blocks,
// v_row_blocks, v_head_blocks, mask_row_stride.
//
// Grid: Hq * ceil(n_q / kTQ) workgroups of 256 threads.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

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

// One instantiation per head size: LFM2 (head 64) and the Qwen/Llama family (head 128) both run a q8_0 KV
// cache, and the kernel's LDS footprint and block count follow the head size.
// FA_TQ query tokens and FA_C KV tokens per workgroup step, FA_T threads. The LDS footprint is
// FA_TQ*FA_D + FA_C*FA_D + FA_TQ*FA_C + FA_TQ*FA_D floats, so a 256-wide head needs smaller tiles.
#define FA_KERNEL_NAME fa_prompt_q8_d64
#define FA_D 64u
#define FA_KVD 64u
#define FA_TQ 32u
#define FA_C 32u
#define FA_T 256u
#include "fa_prompt_q8_body.inc"
#undef FA_T
#undef FA_C
#undef FA_TQ
#undef FA_KVD
#undef FA_D
#undef FA_KERNEL_NAME

// Head 128 (Qwen/Llama family) is back on the scalar body (engine#2502). The WMMA schedule (fa_prompt_q8_wmma.inc, #58)
// is 17x faster here, but in a live llama-server its logits depend on what earlier requests did (fresh server -1.1446,
// after any request -1.1470 at the same token; it flips a gate KAT answer), while this body is invariant in every state
// and passes the gate goldens. Every isolated test-backend-ops case passes on the WMMA body too, so the state it reads is
// outside one call and not found yet. Re-enable it with that found and the gate's kq8/kvq8 rows green.
#define FA_KERNEL_NAME fa_prompt_q8_d128
#define FA_D 128u
#define FA_KVD 128u
#define FA_TQ 32u
#define FA_C 32u
#define FA_T 256u
#include "fa_prompt_q8_body.inc"
#undef FA_T
#undef FA_C
#undef FA_TQ
#undef FA_KVD
#undef FA_D
#undef FA_KERNEL_NAME

#define FA_KERNEL_NAME fa_prompt_q8_d256
#define FA_D 256u
#define FA_KVD 256u
#define FA_TQ 8u
#define FA_C 8u
#define FA_T 128u
#include "fa_prompt_q8_body.inc"
#undef FA_T
#undef FA_C
#undef FA_TQ
#undef FA_KVD
#undef FA_D
#undef FA_KERNEL_NAME

// MLA attention (GLM-4.7-Flash, DeepSeek-style): q and K are 576 wide (512 latent + 64 rope), V and the
// output 512, one KV head. The shared KV buffer holds a 576-wide K row and then the 512-wide V row.
#define FA_KERNEL_NAME fa_prompt_q8_mla
#define FA_D 576u
#define FA_KVD 512u
#define FA_TQ 8u
#define FA_C 8u
#define FA_T 256u
#include "fa_prompt_q8_body.inc"
#undef FA_T
#undef FA_C
#undef FA_TQ
#undef FA_KVD
#undef FA_D
#undef FA_KERNEL_NAME
