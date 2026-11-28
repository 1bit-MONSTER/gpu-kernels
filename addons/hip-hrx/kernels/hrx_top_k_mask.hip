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

// GGML_OP_TOP_K_MASK on HRX (engine#679), as the ggml CPU reference defines it (ggml_compute_forward_top_k_mask):
//
//   res[c, i] = mask[c, i % m] when c is a cell of a live pick of row i or an extra cell of row i, else -inf
//   a pick p = top_k[j, i] is live when 0 <= p < n_pick and (no score, or score[p, i] > -inf); its cells are
//   blocks[0 .. n_blk-1, p] (or p itself without blocks); cells outside [0, n_kv) are skipped.
//
// One workgroup per row i. The kept cells are first collected as a bitmap in LDS (atomic OR, n_kv <= kMaxCells),
// then every cell of the row is written exactly once, coalesced: mask[c] when its bit is set, -inf otherwise.
// So no global cell is written twice (the CPU and CUDA versions fill and then overwrite), the result does not depend
// on the order of the picks, and the mask is read only at kept cells.
//
// Bindings: mask, top_k, score, blocks, extra, dst. An absent score/blocks/extra is bound to top_k and not read
// (has_score / n_blk = 0 / n_extra = 0). Parameters (u32, element strides): see HRX_TOP_K_MASK below.

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"
#include <stdint.h>

namespace tkm {
constexpr uint32_t kThreads  = 256;
constexpr uint32_t kMaxCells = 262144;          // 8192 bitmap words = 32 KiB of LDS
constexpr uint32_t kWords    = kMaxCells / 32;

template <typename T> __device__ __forceinline__ T ninf();
template <> __device__ __forceinline__ __half ninf<__half>() { return __ushort_as_half((unsigned short) 0xFC00u); }
template <> __device__ __forceinline__ float  ninf<float>()  { return -INFINITY; }

template <typename T>
__device__ __forceinline__ void top_k_mask_row(
        const T * __restrict__ mask, const int32_t * __restrict__ top_k, const float * __restrict__ score,
        const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra, T * __restrict__ dst,
        uint32_t n_kv, uint32_t ne1, uint32_t ne2, uint32_t m1, uint32_t m2, uint32_t m3,
        uint32_t n_top, uint32_t n_pick, uint32_t n_blk, uint32_t n_extra, uint32_t has_score,
        uint32_t sm1, uint32_t sm2, uint32_t sm3, uint32_t sd1, uint32_t sd2, uint32_t sd3,
        uint32_t sk1, uint32_t sk2, uint32_t sk3, uint32_t ss1, uint32_t ss2, uint32_t ss3,
        uint32_t sb1, uint32_t se1, uint32_t se2, uint32_t se3) {
    __shared__ uint32_t bits[kWords];

    const uint32_t ir = blockIdx.x;
    const uint32_t i1 = ir % ne1;
    const uint32_t i2 = (ir / ne1) % ne2;
    const uint32_t i3 = ir / (ne1 * ne2);
    if (n_kv > kMaxCells) {
        return;  // the matcher declines this; never index past the bitmap
    }
    const uint32_t n_words = (n_kv + 31u) / 32u;
    for (uint32_t w = threadIdx.x; w < n_words; w += kThreads) {
        bits[w] = 0u;
    }
    __syncthreads();

    const auto keep = [&](int32_t c) {
        if (c >= 0 && (uint32_t) c < n_kv) {
            atomicOr(&bits[(uint32_t) c >> 5], 1u << ((uint32_t) c & 31u));
        }
    };
    const int32_t * top_k_row = top_k + (size_t) i1 * sk1 + (size_t) i2 * sk2 + (size_t) i3 * sk3;
    const float *   score_row = score + (size_t) i1 * ss1 + (size_t) i2 * ss2 + (size_t) i3 * ss3;
    for (uint32_t j = threadIdx.x; j < n_top; j += kThreads) {
        const int32_t p = top_k_row[j];
        if (p < 0 || (uint32_t) p >= n_pick) {
            continue;
        }
        if (has_score != 0u && !(score_row[p] > -INFINITY)) {
            continue;
        }
        if (n_blk == 0u) {
            keep(p);
            continue;
        }
        const int32_t * cells = blocks + (size_t) p * sb1;
        for (uint32_t k = 0; k < n_blk; ++k) {
            keep(cells[k]);
        }
    }
    const int32_t * extra_row = extra + (size_t) i1 * se1 + (size_t) i2 * se2 + (size_t) i3 * se3;
    for (uint32_t j = threadIdx.x; j < n_extra; j += kThreads) {
        keep(extra_row[j]);
    }
    __syncthreads();

    const T * mask_row = mask + (size_t) (i1 % m1) * sm1 + (size_t) (i2 % m2) * sm2 + (size_t) (i3 % m3) * sm3;
    T *       dst_row  = dst + (size_t) i1 * sd1 + (size_t) i2 * sd2 + (size_t) i3 * sd3;
    const T   minus    = ninf<T>();
    for (uint32_t c = threadIdx.x; c < n_kv; c += kThreads) {
        const bool kept = (bits[c >> 5] >> (c & 31u)) & 1u;
        dst_row[c]      = kept ? mask_row[c] : minus;
    }
}
}  // namespace tkm

#define HRX_TOP_K_MASK(NAME, T)                                                                                       \
    extern "C" __global__ void __launch_bounds__(tkm::kThreads)                                                       \
    HRX_SYM(NAME)(const T * __restrict__ mask, const int32_t * __restrict__ top_k, const float * __restrict__ score,     \
                  const int32_t * __restrict__ blocks, const int32_t * __restrict__ extra, T * __restrict__ dst,       \
                  uint32_t n_kv, uint32_t ne1, uint32_t ne2, uint32_t m1, uint32_t m2, uint32_t m3, uint32_t n_top,    \
                  uint32_t n_pick, uint32_t n_blk, uint32_t n_extra, uint32_t has_score, uint32_t sm1, uint32_t sm2,  \
                  uint32_t sm3, uint32_t sd1, uint32_t sd2, uint32_t sd3, uint32_t sk1, uint32_t sk2, uint32_t sk3,   \
                  uint32_t ss1, uint32_t ss2, uint32_t ss3, uint32_t sb1, uint32_t se1, uint32_t se2, uint32_t se3) { \
        tkm::top_k_mask_row<T>(mask, top_k, score, blocks, extra, dst, n_kv, ne1, ne2, m1, m2, m3, n_top, n_pick,     \
                               n_blk, n_extra, has_score, sm1, sm2, sm3, sd1, sd2, sd3, sk1, sk2, sk3, ss1, ss2, ss3,  \
                               sb1, se1, se2, se3);                                                                   \
    }

HRX_TOP_K_MASK(hrx_top_k_mask_f16, __half)
HRX_TOP_K_MASK(hrx_top_k_mask_f32, float)
