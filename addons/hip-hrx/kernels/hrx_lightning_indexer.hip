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

// GGML_OP_LIGHTNING_INDEXER, as the ggml CPU reference defines it (ggml_compute_forward_lightning_indexer):
//
//   for every stream s, query token t and cache row ik:
//     score = sum_h max(q[:, h, t, s] . k[:, 0, ik, s], 0) * w[h, t, s]      h = 0 .. n_head-1
//     dst[ik, t, 0, s] = score + mask[ik, t, 0, s % mask_ne3]
//
// This is the DeepSeek-V4.1 "lightning indexer": a GEMV-style reduction over the compressed-KV rows with a
// 32-wide head loop, ReLU and a pre-scaled weight per head, plus the block mask. For this model n_embd = 128,
// n_head = 32, n_kv = the layer's compressed rows.
//
// Grid (row chunks, stream, token): workgroup x covers cache rows [x row_chunk, x row_chunk + row_chunk), its
// threads stride over them. q for one token is n_embd * n_head floats and is staged in LDS by every workgroup
// (16 KiB at 128 x 32). The dispatcher uses one chunk (row_chunk >= n_kv) when there are enough (stream, token)
// workgroups already (prefill) and splits the rows for decode, where one workgroup would walk the whole cache.
// Each row is computed by one thread in the same order whatever the split, so the output does not depend on it.
// K is read straight from the cache: f32 and f16 are served here (the default DSV4 cache is f16); a quantized
// cache is declined by the matcher so this kernel never has to reimplement the type traits.
//
// layout (element strides in floats/halfs, from ggml ne/nb):
//   q       [n_embd, n_head, n_tokens, n_stream]
//   k       [n_embd, 1, n_kv, n_stream]
//   w       [n_head, n_tokens, 1, n_stream]
//   mask    [n_kv, n_tokens, 1, mask_ne3]
//   dst     [n_kv, n_tokens, 1, n_stream]

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include <stdint.h>

namespace lid {
constexpr uint32_t kThreads  = 128;
constexpr uint32_t kMaxEmbd  = 256;   // LDS staging bound for q: 256 * 32 * 4 B = 32 KiB + the weights row
constexpr uint32_t kMaxHeads = 32;    // DeepSeek-V4.1's indexer has exactly 32 heads (RDNA LDS is 64 KiB/block)
constexpr uint32_t kMaxMaskStreams = 64;
}  // namespace lid

extern "C" __global__ void __launch_bounds__(lid::kThreads)
HRX_SYM(hrx_lightning_indexer)(const float * __restrict__ q, const void * __restrict__ k, const float * __restrict__ w,
                      const uint16_t * __restrict__ mask, float * __restrict__ dst,
                      uint32_t n_embd, uint32_t n_head, uint32_t n_kv, uint32_t n_stream, uint32_t k_is_f16,
                      uint32_t q_sh, uint32_t q_st, uint32_t q_ss,
                      uint32_t k_sk, uint32_t k_ss,
                      uint32_t w_st, uint32_t w_ss,
                      uint32_t m_st, uint32_t m_ss, uint32_t mask_ne3,
                      uint32_t d_st, uint32_t d_ss, uint32_t row_chunk) {
    __shared__ float qs[lid::kMaxEmbd * lid::kMaxHeads];
    __shared__ float ws[lid::kMaxHeads];

    const uint32_t s = blockIdx.y;   // stream
    const uint32_t t = blockIdx.z;   // token
    if (s >= n_stream || n_embd > lid::kMaxEmbd || n_head > lid::kMaxHeads) {
        return;
    }

    // stage q[:, :, t, s] (element stride 1) and w[:, t, s]
    for (uint32_t idx = threadIdx.x; idx < n_embd*n_head; idx += lid::kThreads) {
        const uint32_t h = idx / n_embd;
        const uint32_t i = idx % n_embd;
        qs[idx] = q[i + h*q_sh + t*q_st + s*q_ss];
    }
    for (uint32_t h = threadIdx.x; h < n_head; h += lid::kThreads) {
        ws[h] = w[h + t*w_st + s*w_ss];
    }
    __syncthreads();

    const uint32_t m_off = (s % mask_ne3)*m_ss;

    const uint32_t row0   = blockIdx.x * row_chunk;
    const uint32_t row_end = row0 + row_chunk < n_kv ? row0 + row_chunk : n_kv;
    for (uint32_t ik = row0 + threadIdx.x; ik < row_end; ik += lid::kThreads) {
        float score = 0.0f;
        if (k_is_f16 != 0) {
            const __half * krow = (const __half *) k + (size_t) ik*k_sk + (size_t) s*k_ss;
            for (uint32_t h = 0; h < n_head; ++h) {
                const float * qh = qs + h*n_embd;
                float qk = 0.0f;
                for (uint32_t i = 0; i < n_embd; ++i) {
                    qk = fmaf(qh[i], __half2float(krow[i]), qk);
                }
                score = fmaf(fmaxf(qk, 0.0f), ws[h], score);
            }
        } else {
            const float * krow = (const float *) k + (size_t) ik*k_sk + (size_t) s*k_ss;
            for (uint32_t h = 0; h < n_head; ++h) {
                const float * qh = qs + h*n_embd;
                float qk = 0.0f;
                for (uint32_t i = 0; i < n_embd; ++i) {
                    qk = fmaf(qh[i], krow[i], qk);
                }
                score = fmaf(fmaxf(qk, 0.0f), ws[h], score);
            }
        }
        // the mask is f16: reinterpret the 16-bit element, do not integer-convert it (uint16_t -> __half through
        // __half2float would turn -65504 = 0xE000 into +65504-ish and quietly shift every masked row)
        const __half * mrow = (const __half *) mask + (size_t) t*m_st + m_off;
        const float m = __half2float(mrow[ik]);
        dst[(size_t) ik + (size_t) t*d_st + (size_t) s*d_ss] = score + m;
    }
}
