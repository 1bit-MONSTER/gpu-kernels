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
// Included once per head size by fa_prompt_q8.hip. The includer defines FA_D (query/key width), FA_KVD
// (value/output width, equal to FA_D except for MLA attention), FA_TQ, FA_C, FA_T and
// FA_KERNEL_NAME (the exported symbol). Everything else, including the helper functions, lives in the
// .hip so it is compiled once.
extern "C" __global__ void __launch_bounds__(FA_T)
HRX_SYM(FA_KERNEL_NAME)(const float * __restrict__ q, const uint8_t * __restrict__ k, const uint8_t * __restrict__ v,
                  const uint16_t * __restrict__ mask, float * __restrict__ out, uint32_t n_kv, uint32_t n_q,
                  uint32_t Hq, uint32_t Hkv, uint32_t scale_bits, uint32_t q_row_stride, uint32_t q_head_stride, uint32_t k_row_blocks,
                  uint32_t k_head_blocks, uint32_t v_row_blocks, uint32_t v_head_blocks, uint32_t mask_row_stride,
                  uint32_t v_f16) {
    __shared__ __attribute__((aligned(16))) float qs[FA_TQ][FA_D];
    static_assert(FA_KVD <= FA_D, "the shared KV buffer is as wide as the key row");
    __shared__ __attribute__((aligned(16))) float kv[FA_C][FA_D];  // K rows, then V rows (narrower or equal)
    __shared__ __attribute__((aligned(16))) float sp[FA_TQ][FA_C];
    __shared__ __attribute__((aligned(16))) float acc[FA_TQ][FA_D];
    __shared__ float rowm[FA_TQ], rowl[FA_TQ], rowc[FA_TQ];

    const uint32_t tid  = threadIdx.x;
    const uint32_t h    = blockIdx.x % Hq;
    const uint32_t tile = blockIdx.x / Hq;
    const uint32_t t0   = tile * FA_TQ;
    const uint32_t tn   = min(FA_TQ, n_q - t0);
    const uint32_t kvh  = h / (Hq / Hkv);
    const float    scale = __builtin_bit_cast(float, scale_bits);

    for (uint32_t i = tid; i < tn * FA_D; i += FA_T) {
        const uint32_t t   = i / FA_D, d = i % FA_D;
        qs[t][d] = q[(size_t) (t0 + t) * q_row_stride + (size_t) h * q_head_stride + d] * scale;
        acc[t][d] = 0.0f;
    }
    if (tid < FA_TQ) {
        rowm[tid] = -INFINITY;
        rowl[tid] = 0.0f;
        rowc[tid] = 1.0f;
    }
    __syncthreads();

    for (uint32_t j0 = 0; j0 < n_kv; j0 += FA_C) {
        const uint32_t jn = min(FA_C, n_kv - j0);
        // one thread per (chunk token, q8_0 block): jn * 4 <= 128 threads, 32 elements each
        if (tid < jn * (FA_D / 32u)) {
            dequant_block(k, k_row_blocks, k_head_blocks, j0 + tid / (FA_D / 32u), kvh, tid % (FA_D / 32u),
                          &kv[tid / (FA_D / 32u)][(tid % (FA_D / 32u)) * 32u]);
        }
        __syncthreads();

        for (uint32_t idx = tid; idx < tn * jn; idx += FA_T) {
            const uint32_t t = idx / jn, j = idx % jn;
            float          s = 0.0f;
#pragma unroll
            for (uint32_t p = 0; p < FA_D; p += 4) {
                const float4 a = *(const float4 *) &qs[t][p];
                const float4 b = *(const float4 *) &kv[j][p];
                s = fmaf(a.x, b.x, s);
                s = fmaf(a.y, b.y, s);
                s = fmaf(a.z, b.z, s);
                s = fmaf(a.w, b.w, s);
            }
            sp[t][j] = s + h2f(mask[(size_t) (t0 + t) * mask_row_stride + j0 + j]);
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

        if (v_f16 != 0u) {
            // V stayed f16 (-ctk q8_0 alone, census gap 9): one thread per token copies the head row, and
            // v_row_blocks/v_head_blocks carry element strides instead of block counts
            if (tid < jn) {
                const uint16_t * row = reinterpret_cast<const uint16_t *>(v) +
                                       (size_t) (j0 + tid) * v_row_blocks + (size_t) kvh * v_head_blocks;
                for (uint32_t d = 0; d < FA_KVD; ++d) {
                    kv[tid][d] = h2f(row[d]);
                }
            }
        } else if (tid < jn * (FA_KVD / 32u)) {
            dequant_block(v, v_row_blocks, v_head_blocks, j0 + tid / (FA_KVD / 32u), kvh, tid % (FA_KVD / 32u),
                          &kv[tid / (FA_KVD / 32u)][(tid % (FA_KVD / 32u)) * 32u]);
        }
        __syncthreads();

        for (uint32_t i = tid; i < tn * FA_KVD; i += FA_T) {
            const uint32_t t = i / FA_KVD, d = i % FA_KVD;
            float          s = 0.0f;
            for (uint32_t j = 0; j < jn; ++j) {
                s = fmaf(sp[t][j], kv[j][d], s);
            }
            acc[t][d] = acc[t][d] * rowc[t] + s;
        }
        __syncthreads();
    }

    for (uint32_t i = tid; i < tn * FA_KVD; i += FA_T) {
        const uint32_t t = i / FA_KVD, d = i % FA_KVD;
        const float    l = rowl[t];
        out[((size_t) (t0 + t) * Hq + h) * FA_KVD + d] = l > 0.0f ? acc[t][d] / l : 0.0f;
    }
}
