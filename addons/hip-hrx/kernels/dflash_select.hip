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

// The DFlash2 candidate selector's ops that ggml-hrx had no kernel for (drafter graph of Qwen3.8-27B
// DFlash2, 6 of 765 nodes on the CPU, 7 splits): TOP_K over the vocabulary, FILL, and the I32 plumbing
// (strided I32 copies, the I32 -> F32 cast, GET_ROWS of one-wide f32 rows).
//
// TOP_K (ggml_compute_forward_top_k_f32): the k largest of each row, as I32 column indices. Every element
// becomes one 64-bit key, (order-preserving bits of the value) << 32 | ~index, so the largest key is the
// largest value and, among equal values, the lowest index; unused list slots hold key 0, which is below
// every real key (-inf maps to 0x007fffff........). The CPU's std::partial_sort orders ties arbitrarily;
// on tie-free rows the output here equals the CPU's byte for byte: descending, then entries 0 and 1
// swapped, as ggml-cpu does ("emphasize that the order is not important"). +0.0 ranks above -0.0.
//
//   topk_f32_chunks: grid (chunks, rows), 256 threads. Workgroup (c, r) reads columns
//     [c * chunk, (c + 1) * chunk) of row r; each thread keeps its own sorted list of KMAX keys, then k
//     rounds of a workgroup max pick the chunk's k best. final == 1 (one chunk per row): the indices are
//     written to dst; otherwise the k keys go to the scratch at (r * chunks + c) * k.
//   topk_merge: grid (rows), 256 threads: the same selection over the chunks * k scratch keys of a row.
//
// Parameters are 32-bit element counts and element strides (ggml's byte strides / 4).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr uint32_t kThreads = 256;
constexpr uint32_t kWaves   = kThreads / 32;

__device__ __forceinline__ uint64_t topk_key(float v, uint32_t index) {
    uint32_t u = __float_as_uint(v);
    u          = (u & 0x80000000u) ? ~u : (u | 0x80000000u);
    return (static_cast<uint64_t>(u) << 32) | static_cast<uint32_t>(~index);
}

__device__ __forceinline__ uint32_t topk_index(uint64_t key) {
    return ~static_cast<uint32_t>(key);
}

template <int K> __device__ __forceinline__ void topk_insert(uint64_t (&list)[K], uint64_t key) {
    if (key <= list[K - 1]) {
        return;
    }
    list[K - 1] = key;
#pragma unroll
    for (int j = K - 1; j > 0; --j) {
        const uint64_t a = list[j - 1], b = list[j];
        const bool     s = b > a;
        list[j - 1]      = s ? b : a;
        list[j]          = s ? a : b;
    }
}

__device__ __forceinline__ uint64_t wave_max_u64(uint64_t v) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const uint32_t lo = __shfl_xor(static_cast<uint32_t>(v), offset, 32);
        const uint32_t hi = __shfl_xor(static_cast<uint32_t>(v >> 32), offset, 32);
        const uint64_t o  = (static_cast<uint64_t>(hi) << 32) | lo;
        v                 = o > v ? o : v;
    }
    return v;
}

// k rounds of a workgroup max over the heads of the per-thread lists; the owner of the winner pops it.
// Every key except the sentinel 0 is unique (the index is part of it), so exactly one thread pops a real key.
template <int K>
__device__ __forceinline__ void topk_select(uint64_t (&list)[K], uint32_t k, uint64_t * out_keys, int32_t * out_idx,
                                            uint64_t * wave_best) {
    const uint32_t lane = threadIdx.x & 31u, wave = threadIdx.x >> 5;
    uint64_t       first = 0, second = 0;
    for (uint32_t r = 0; r < k; ++r) {
        const uint64_t m = wave_max_u64(list[0]);
        if (lane == 0) {
            wave_best[wave] = m;
        }
        __syncthreads();
        uint64_t best = wave_best[0];
#pragma unroll
        for (uint32_t w = 1; w < kWaves; ++w) {
            best = wave_best[w] > best ? wave_best[w] : best;
        }
        __syncthreads();
        if (list[0] == best) {
#pragma unroll
            for (int j = 0; j < K - 1; ++j) {
                list[j] = list[j + 1];
            }
            list[K - 1] = 0;
        }
        if (threadIdx.x == 0) {
            if (out_keys != nullptr) {
                out_keys[r] = best;
            } else if (r == 0) {
                first = best;
            } else if (r == 1) {
                second = best;
                out_idx[0] = static_cast<int32_t>(topk_index(second));
                out_idx[1] = static_cast<int32_t>(topk_index(first));
            } else {
                out_idx[r] = static_cast<int32_t>(topk_index(best));
            }
        }
    }
    if (threadIdx.x == 0 && out_keys == nullptr && k == 1) {
        out_idx[0] = static_cast<int32_t>(topk_index(first));
    }
}

template <int K>
__device__ __forceinline__ void topk_chunks(const float * __restrict__ x, int32_t * __restrict__ dst,
                                            uint64_t * __restrict__ scratch, uint32_t ne0, uint32_t ne1,
                                            uint32_t ne2, uint32_t nb1, uint32_t nb2, uint32_t nb3, uint32_t k,
                                            uint32_t chunk, uint32_t final_pass) {
    __shared__ uint64_t wave_best[kWaves];
    const uint32_t      row  = blockIdx.y;
    const uint32_t      i1   = row % ne1;
    const uint32_t      i2   = (row / ne1) % ne2;
    const uint32_t      i3   = row / (ne1 * ne2);
    const float *       src  = x + (size_t) i1 * nb1 + (size_t) i2 * nb2 + (size_t) i3 * nb3;
    const uint32_t      beg  = blockIdx.x * chunk;
    const uint32_t      end  = min(ne0, beg + chunk);

    uint64_t list[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        list[j] = 0;
    }
    for (uint32_t c = beg + threadIdx.x; c < end; c += kThreads) {
        topk_insert<K>(list, topk_key(src[c], c));
    }
    if (final_pass) {
        topk_select<K>(list, k, nullptr, dst + (size_t) row * k, wave_best);
    } else {
        topk_select<K>(list, k, scratch + ((size_t) row * gridDim.x + blockIdx.x) * k, nullptr, wave_best);
    }
}

template <int K>
__device__ __forceinline__ void topk_merge(const uint64_t * __restrict__ scratch, int32_t * __restrict__ dst,
                                           uint32_t chunks, uint32_t k) {
    __shared__ uint64_t wave_best[kWaves];
    const uint32_t      row  = blockIdx.x;
    const uint64_t *    keys = scratch + (size_t) row * chunks * k;
    uint64_t            list[K];
#pragma unroll
    for (int j = 0; j < K; ++j) {
        list[j] = 0;
    }
    for (uint32_t c = threadIdx.x; c < chunks * k; c += kThreads) {
        topk_insert<K>(list, keys[c]);
    }
    topk_select<K>(list, k, nullptr, dst + (size_t) row * k, wave_best);
}

}  // namespace

// x: f32 rows (element strides nb1..nb3, unit column stride), dst: I32 [k, rows] contiguous, scratch: u64 keys
// (rows * chunks * k; unused when final_pass). k <= 8 / k <= 16.
extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(topk_f32_chunks_k8)(const float * __restrict__ x, int32_t * __restrict__ dst, uint64_t * __restrict__ scratch,
                   uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t nb1, uint32_t nb2, uint32_t nb3, uint32_t k,
                   uint32_t chunk, uint32_t final_pass) {
    topk_chunks<8>(x, dst, scratch, ne0, ne1, ne2, nb1, nb2, nb3, k, chunk, final_pass);
}

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(topk_f32_chunks_k16)(const float * __restrict__ x, int32_t * __restrict__ dst, uint64_t * __restrict__ scratch,
                    uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t nb1, uint32_t nb2, uint32_t nb3, uint32_t k,
                    uint32_t chunk, uint32_t final_pass) {
    topk_chunks<16>(x, dst, scratch, ne0, ne1, ne2, nb1, nb2, nb3, k, chunk, final_pass);
}

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(topk_merge_k8)(const uint64_t * __restrict__ scratch, int32_t * __restrict__ dst, uint32_t chunks, uint32_t k) {
    topk_merge<8>(scratch, dst, chunks, k);
}

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(topk_merge_k16)(const uint64_t * __restrict__ scratch, int32_t * __restrict__ dst, uint32_t chunks, uint32_t k) {
    topk_merge<16>(scratch, dst, chunks, k);
}

// FILL (ggml_compute_forward_fill_f32): every element of a contiguous f32 tensor of n elements = the bits
// `value` (the op's f32 parameter). One element per thread, grid ceil(n / 256).
extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(fill_f32)(float * __restrict__ y, uint32_t n, uint32_t value) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i < n) {
        y[i] = __uint_as_float(value);
    }
}

// CPY / CONT of 4-byte elements in ggml's flat (row-major) order: element i of the source, unflattened over
// the source shape and read through its element strides, goes to element i of the destination, unflattened
// over the destination shape. mode 0 = bit copy (I32 -> I32, F32 -> F32), 1 = I32 -> F32 (the int value
// converted, as ggml-cpu's i32 -> f32 copy). Grid ceil(n / 256).
extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(copy4_strided)(const uint32_t * __restrict__ x, uint32_t * __restrict__ y, uint32_t n, uint32_t sne0,
              uint32_t sne1, uint32_t sne2, uint32_t snb0, uint32_t snb1, uint32_t snb2, uint32_t snb3,
              uint32_t dne0, uint32_t dne1, uint32_t dne2, uint32_t dnb0, uint32_t dnb1, uint32_t dnb2,
              uint32_t dnb3, uint32_t mode) {
    const uint32_t i = blockIdx.x * kThreads + threadIdx.x;
    if (i >= n) {
        return;
    }
    uint32_t       t  = i;
    const uint32_t s0 = t % sne0;
    t /= sne0;
    const uint32_t s1 = t % sne1;
    t /= sne1;
    const uint32_t s2 = t % sne2;
    const uint32_t s3 = t / sne2;
    t                 = i;
    const uint32_t d0 = t % dne0;
    t /= dne0;
    const uint32_t d1 = t % dne1;
    t /= dne1;
    const uint32_t d2 = t % dne2;
    const uint32_t d3 = t / dne2;
    uint32_t       v  = x[(size_t) s0 * snb0 + (size_t) s1 * snb1 + (size_t) s2 * snb2 + (size_t) s3 * snb3];
    if (mode == 1) {
        v = __float_as_uint(static_cast<float>(static_cast<int32_t>(v)));
    }
    y[(size_t) d0 * dnb0 + (size_t) d1 * dnb1 + (size_t) d2 * dnb2 + (size_t) d3 * dnb3] = v;
}

// GET_ROWS of 4-byte rows (ggml_compute_forward_get_rows_f32 / _i32 without conversion): dst[:, i10, i11, i12]
// = src[:, ids[i10, i11, i12], i11, i12]. src element strides snb1..snb3 (unit column stride), ids element
// strides inb0..inb2, dst contiguous [ne0, ne10, ne11, ne12]. A row index outside [0, ne01) reads nothing and
// writes zeros (ggml-cpu asserts instead). Grid (ceil(ne0 / 256), ne10 * ne11 * ne12).
extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(get_rows4)(const uint32_t * __restrict__ x, const int32_t * __restrict__ ids, uint32_t * __restrict__ y,
          uint32_t ne0, uint32_t ne01, uint32_t snb1, uint32_t snb2, uint32_t snb3, uint32_t ne10, uint32_t ne11,
          uint32_t inb0, uint32_t inb1, uint32_t inb2) {
    const uint32_t r   = blockIdx.y;
    const uint32_t i10 = r % ne10;
    const uint32_t i11 = (r / ne10) % ne11;
    const uint32_t i12 = r / (ne10 * ne11);
    const int32_t  id  = ids[(size_t) i10 * inb0 + (size_t) i11 * inb1 + (size_t) i12 * inb2];
    const uint32_t c   = blockIdx.x * kThreads + threadIdx.x;
    if (c >= ne0) {
        return;
    }
    uint32_t v = 0;
    if (id >= 0 && static_cast<uint32_t>(id) < ne01) {
        v = x[(size_t) c + (size_t) id * snb1 + (size_t) i11 * snb2 + (size_t) i12 * snb3];
    }
    y[(size_t) r * ne0 + c] = v;
}
