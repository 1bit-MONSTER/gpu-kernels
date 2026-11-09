// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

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
// in one pass: ~9.63 MB read + 2.4 MB written, one dispatch, no intermediate. The cache is the raw f32 indexer cache
// (llama-model.cpp maps the indexer cache to F32), and `cells` is the same blk_cells the gather used, so the result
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

// HRX_SYM: the code object ships an opaque id, not the readable name (kernels/hrx_kernel_names.txt is the source of
// truth for the id; the dispatcher still refers to the kernel by name through addon_kernel_id()).
extern "C" __global__ void __launch_bounds__(kMaxDim)
HRX_SYM(qsa_pool_blocks_f32)(
        const float * __restrict__ cache,   // [idx_dim, n_kv, n_stream], the indexer cache view
        const int32_t * __restrict__ cells, // [r * n_blocks, n_stream], blk_cells: (block, member) -> cache cell
        float * __restrict__ out,           // [idx_dim, n_blocks, n_stream]
        uint32_t dim, uint32_t r, uint32_t n_blocks, uint32_t n_kv,
        uint32_t cache_tok, uint32_t cache_stream,   // strides in elements
        uint32_t cells_block, uint32_t cells_stream, // strides in elements
        uint32_t out_block, uint32_t out_stream,     // strides in elements
        uint32_t n_stream) {                         // grid.y: streams in this ubatch
    const uint32_t d = threadIdx.x;
    const uint32_t b = blockIdx.x;
    const uint32_t s = blockIdx.y;
    if (d >= dim || b >= n_blocks || s >= n_stream || r == 0) {
        return;
    }

    const int32_t * idx = cells + (size_t) s * cells_stream + (size_t) b * cells_block;
    const float *   cs  = cache + (size_t) s * cache_stream;

    float acc = 0.0f;
    for (uint32_t i = 0; i < r; ++i) {
        uint32_t cell = (uint32_t) idx[i];
        if (cell >= n_kv) {
            cell = n_kv - 1;
        }
        const float v = cs[(size_t) cell * cache_tok + d];
        acc = i == 0 ? v : acc + v;  // member 0 is the seed, so no 0.0f + (-0.0f) can change a sign
    }
    out[(size_t) s * out_stream + (size_t) b * out_block + d] = acc * (1.0f / (float) r);
}
