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

// Block-mean pooling of the QSA indexer cache, one dispatch instead of the 8-node chain that does it today.
//
// What it replaces. src/models/qwen4exp.cpp:883-908 builds the indexer's pooled keys as
//   members = GET_ROWS(k_all[idx_dim, n_kv], blk_cells[r*n_blocks])      // the WHOLE cache, in block order
//   members = RESHAPE(members, idx_dim, r, n_blocks, n_stream)
//   pooled  = (CONT(member 0) + CONT(member 1) + ... + CONT(member r-1)) * (1/r)
// i.e. a 9.63 MB gather + 9.63 MB write, then r strided copies (2.4 MB each way) and r-1 adds, to produce a 2.4 MB
// block mean. At n_kv 18,816 / r 4 that is ~40 MB of traffic and 8 dispatches per layer per decode step.
//
// What this does. out[:, b, s] = (1/r) * sum_{i<r} cache[:, cells[b*r + i], s], read straight through the cell list
// in one pass: ~9.63 MB read + 2.4 MB written, one dispatch, no intermediate. The cache is the raw indexer cache, f16
// or f32 as type_k makes it (qsa_pool_blocks_f16 / _f32), and `cells` is the same blk_cells the gather used, so the result
// is the same block mean for any cell mapping, including a wrapped ring buffer.
//
// Arithmetic order is the graph's own, not a re-associated one: the members are summed in ascending i, starting from
// member 0 (not from +0.0f, so a -0.0 member stays -0.0), and the 1/r multiply is applied once at the end - the same
// ((c0 + c1) + c2) + c3 then SCALE(x, 1/r) the CPU backend evaluates, so the kernel is bit-identical rather than
// merely close.
//
// Launch: grid (n_blocks, n_stream), workgroup (idx_dim threads, one lane per feature). At Flash-Next's real shape
// that is 4,704 workgroups of 128 threads reading four 512 B rows each. The cache row for a member is contiguous, so
// a workgroup's read of one member is one coalesced 512 B transaction.
//
// Bounds: every cell is clamped to n_kv - 1 before the read, so a malformed cell list cannot read outside the cache
// view and fault the device (same rule as qsa_attn_select).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr uint32_t kMaxDim = 256;  // launch bounds; the matcher declines a wider indexer head than this

}  // namespace

// The members are read as f32, whatever the cache stores. llama_memory_hybrid_idx builds the indexer cache with the
// context's type_k (llama-memory-hybrid-idx.cpp: `type_k, type_v, ...` into llama_kv_cache), so with the default
// `-ctk f16` it is f16, and only `-ctk f32` makes it f32. The graph's own GET_ROWS converts f16 -> f32 per element
// before the adds, and f16 -> f32 is exact, so loading the f16 value and widening it here gives the same floats in the
// same order: the f16 arm is as bit-identical to the chain as the f32 one (engine #679).
template <typename T> __device__ __forceinline__ float load_member(const T * p);
template <> __device__ __forceinline__ float load_member<float>(const float * p) { return *p; }
template <> __device__ __forceinline__ float load_member<_Float16>(const _Float16 * p) { return (float) *p; }

template <typename T>
__device__ __forceinline__ void qsa_pool_blocks_body(
        const T * __restrict__ cache, const int32_t * __restrict__ cells, float * __restrict__ out,
        uint32_t dim, uint32_t r, uint32_t n_blocks, uint32_t n_kv,
        uint32_t cache_tok, uint32_t cache_stream, uint32_t cells_block, uint32_t cells_stream,
        uint32_t out_block, uint32_t out_stream, uint32_t n_stream) {
    const uint32_t d = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (d >= dim || b >= n_blocks || s >= n_stream || r == 0) {
        return;
    }

    const int32_t * idx = cells + (size_t) s * cells_stream + (size_t) b * cells_block;
    const T *       cs  = cache + (size_t) s * cache_stream;

    float acc = 0.0f;
    for (uint32_t i = 0; i < r; ++i) {
        uint32_t cell = (uint32_t) idx[i];
        if (cell >= n_kv) {
            cell = n_kv - 1;
        }
        const float v = load_member(cs + (size_t) cell * cache_tok + d);
        acc = i == 0 ? v : acc + v;  // member 0 is the seed, so no 0.0f + (-0.0f) can change a sign
    }
    out[(size_t) s * out_stream + (size_t) b * out_block + d] = acc * (1.0f / (float) r);
}

// HRX_SYM: the code object ships an opaque id, not the readable name (kernels/hrx_kernel_names.txt is the source of
// truth for the id; the dispatcher still refers to the kernel by name through addon_kernel_id()).
// Strides are in elements of the cache's own type.
#define QSA_POOL_BLOCKS_ENTRY(NAME, T)                                                                              \
    extern "C" __global__ void __launch_bounds__(kMaxDim) HRX_SYM(NAME)(                                            \
            const T * __restrict__ cache, const int32_t * __restrict__ cells, float * __restrict__ out,             \
            uint32_t dim, uint32_t r, uint32_t n_blocks, uint32_t n_kv, uint32_t cache_tok, uint32_t cache_stream,  \
            uint32_t cells_block, uint32_t cells_stream, uint32_t out_block, uint32_t out_stream,                   \
            uint32_t n_stream) {                                                                                    \
        qsa_pool_blocks_body<T>(cache, cells, out, dim, r, n_blocks, n_kv, cache_tok, cache_stream, cells_block,    \
                                cells_stream, out_block, out_stream, n_stream);                                     \
    }

QSA_POOL_BLOCKS_ENTRY(qsa_pool_blocks_f32, float)
QSA_POOL_BLOCKS_ENTRY(qsa_pool_blocks_f16, _Float16)
