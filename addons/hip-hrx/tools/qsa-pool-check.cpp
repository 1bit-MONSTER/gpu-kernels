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

// qsa-pool-check: the QSA indexer's block mean (hip.qsa_pool_blocks) against the CPU backend, bit for bit.
//
// The graph is the chain src/models/qwen4exp.cpp build_qsa_top_k() emits, node for node: the indexer cache as a
// [dim, 1, kv_size, n_stream] tensor viewed to [dim, n_kv, n_stream] (get_k + view_3d), GET_ROWS by blk_cells, RESHAPE
// to [dim, r, n_blocks, n_stream], one VIEW + CONT per member, ((c0 + c1) + c2) + ... and SCALE(1/r). The cache type is
// the argument: f16 is what llama_memory_hybrid_idx builds by default (it takes the context's type_k), f32 is -ctk f32.
// Engine #679: before the f16 arm, the default graph's gather ran on the CPU in every QSA layer.
//
//   qsa-pool-check TYPE(f16|f32) DIM R N_BLOCKS KV_SIZE [N_STREAM=1] [SEED=1] [BAD=none|odd-stride|odd-offset]
//
// Exit 0 when the HRX result is bit-identical to the CPU result, 1 when it differs, 2 on a usage or compute failure.
// BAD arms are refusal checks: the cache view gets an odd token stride (nb[1] = row bytes + 1) or an odd byte offset, a
// layout the kernel cannot index (its strides are in cache elements: an odd nb[1] / 2 would truncate and read a
// neighbouring cell's mean). hip.qsa_pool_blocks must decline (GGML_HRX_QSA_POOL_DEBUG=1 names the rejecting line).
// Whatever HRX does instead has to be safe: exit 0 when the HRX compute refuses, or when it runs and is bit-identical to
// the CPU backend on the same misaligned view (another GET_ROWS dispatch may legitimately take it), 1 when it runs and
// differs - which is what a matcher that took this layout and indexed it in truncated elements would produce.
// GGML_HRX_QSA_POOL_DEBUG=1 prints "qsa_pool_blocks MATCHED cache=..." when the fused arm takes the chain, and
// GGML_HRX_HIP_QSA_POOL=0 turns the arm off: then the f16 gather has no HRX dispatch and the HRX compute refuses.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s f16|f32 DIM R N_BLOCKS KV_SIZE [N_STREAM] [SEED] [none|odd-stride|odd-offset]\n",
                     argv[0]);
        return 2;
    }
    const std::string type_s   = argv[1];
    const int64_t     dim      = std::atoll(argv[2]);
    const int64_t     r        = std::atoll(argv[3]);
    const int64_t     n_blocks = std::atoll(argv[4]);
    const int64_t     kv_size  = std::atoll(argv[5]);
    const int64_t     n_stream = argc > 6 ? std::atoll(argv[6]) : 1;
    const uint32_t    seed     = argc > 7 ? (uint32_t) std::atoll(argv[7]) : 1u;
    const std::string bad      = argc > 8 ? argv[8] : "none";
    const int64_t     n_kv     = r * n_blocks;  // the model pads n_kv to whole blocks
    if ((type_s != "f16" && type_s != "f32") || dim < 1 || r < 1 || n_blocks < 1 || n_kv > kv_size || n_stream < 1 ||
        (bad != "none" && bad != "odd-stride" && bad != "odd-offset") || (bad != "none" && n_kv + 2 > kv_size)) {
        std::fprintf(stderr, "bad arguments (need f16|f32, r*n_blocks <= kv_size)\n");
        return 2;
    }
    const ggml_type type = type_s == "f16" ? GGML_TYPE_F16 : GGML_TYPE_F32;

    // Cache contents: random, with every cell outside the view poisoned so a read past n_kv shows up as a mismatch.
    // Cells: each stream's own permutation of its n_kv cells (a wrapped ring buffer maps blocks to cells in any order).
    std::mt19937                       rng(seed);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<float>   cache_f((size_t) (dim * kv_size * n_stream));
    for (int64_t s = 0; s < n_stream; ++s) {
        for (int64_t t = 0; t < kv_size; ++t) {
            for (int64_t d = 0; d < dim; ++d) {
                cache_f[(size_t) ((s * kv_size + t) * dim + d)] = t < n_kv ? u(rng) : 65504.0f;
            }
        }
    }
    std::vector<ggml_fp16_t> cache_h(cache_f.size());
    for (size_t i = 0; i < cache_f.size(); ++i) {
        cache_h[i] = ggml_fp32_to_fp16(cache_f[i]);
    }
    std::vector<int32_t> cells((size_t) (n_kv * n_stream));
    for (int64_t s = 0; s < n_stream; ++s) {
        std::vector<int32_t> p((size_t) n_kv);
        for (int64_t i = 0; i < n_kv; ++i) {
            p[(size_t) i] = (int32_t) i;
        }
        std::shuffle(p.begin(), p.end(), rng);
        std::memcpy(cells.data() + s * n_kv, p.data(), p.size() * sizeof(int32_t));
    }

    struct Built {
        ggml_context *        ctx   = nullptr;
        ggml_cgraph *         gf    = nullptr;
        ggml_tensor *         cache = nullptr;
        ggml_tensor *         cellt = nullptr;
        ggml_tensor *         out   = nullptr;
        ggml_backend_buffer_t buf   = nullptr;
    };
    auto build = [&](ggml_backend_t be) {
        Built            b;
        ggml_init_params ip = { ggml_tensor_overhead() * 64 + ggml_graph_overhead(), nullptr, true };
        b.ctx               = ggml_init(ip);
        b.cache             = ggml_new_tensor_4d(b.ctx, type, dim, 1, kv_size, n_stream);
        b.cellt             = ggml_new_tensor_2d(b.ctx, GGML_TYPE_I32, n_kv, n_stream);
        ggml_set_input(b.cellt);
        // BAD arms: one byte more per token, or one byte in; kv_size >= n_kv + 2 keeps either view inside the cache.
        // The cache is [dim, 1, kv_size, n_stream] (get_k's shape), so its token stride is nb[2], one row of dim
        // elements; the stream stride is nb[3]. odd-stride is that row plus one byte (257 B for f16 dim 128).
        const size_t  row   = ggml_row_size(type, dim);
        GGML_ASSERT(b.cache->nb[2] == row);
        const size_t  nb1   = row + (bad == "odd-stride" ? 1 : 0);
        const size_t  off   = bad == "odd-offset" ? 1 : 0;
        ggml_tensor * k_all = ggml_view_3d(b.ctx, b.cache, dim, n_kv, n_stream, nb1, b.cache->nb[3], off);
        ggml_tensor * members = ggml_get_rows(b.ctx, k_all, b.cellt);
        members               = ggml_reshape_4d(b.ctx, members, dim, r, n_blocks, n_stream);
        ggml_tensor * pooled  = nullptr;
        for (int64_t i = 0; i < r; ++i) {
            ggml_tensor * slice = ggml_cont(b.ctx, ggml_view_3d(b.ctx, members, dim, n_blocks, n_stream, members->nb[2],
                                                                members->nb[3], i * members->nb[1]));
            pooled              = pooled ? ggml_add(b.ctx, pooled, slice) : slice;
        }
        pooled = ggml_scale(b.ctx, pooled, 1.0f / (float) r);
        ggml_set_output(pooled);
        b.out = pooled;
        b.gf  = ggml_new_graph(b.ctx);
        ggml_build_forward_expand(b.gf, b.out);
        b.buf = ggml_backend_alloc_ctx_tensors(b.ctx, be);
        return b;
    };
    auto run = [&](ggml_backend_t be, Built & b, std::vector<float> & o) {
        if (type == GGML_TYPE_F16) {
            ggml_backend_tensor_set(b.cache, cache_h.data(), 0, ggml_nbytes(b.cache));
        } else {
            ggml_backend_tensor_set(b.cache, cache_f.data(), 0, ggml_nbytes(b.cache));
        }
        ggml_backend_tensor_set(b.cellt, cells.data(), 0, ggml_nbytes(b.cellt));
        if (ggml_backend_graph_compute(be, b.gf) != GGML_STATUS_SUCCESS) {
            return false;
        }
        o.resize((size_t) ggml_nelements(b.out));
        ggml_backend_tensor_get(b.out, o.data(), 0, o.size() * sizeof(float));
        return true;
    };

    ggml_backend_load_all();
    ggml_backend_t hrx = ggml_backend_init_by_name("HRX0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (hrx == nullptr || cpu == nullptr) {
        std::fprintf(stderr, "no HRX0 or CPU backend\n");
        return 2;
    }
    if (bad != "none") {
        Built              bh = build(hrx);
        std::vector<float> oh;
        if (!run(hrx, bh, oh)) {
            std::printf("qsa-pool-check %s %s dim=%lld r=%lld n_blocks=%lld kv_size=%lld: HRX refused\n", type_s.c_str(),
                        bad.c_str(), (long long) dim, (long long) r, (long long) n_blocks, (long long) kv_size);
            return 0;
        }
        // it ran: then it must have computed the same thing the CPU computes from the same view
        ggml_backend_buffer_free(bh.buf);
        ggml_free(bh.ctx);
    }
    Built              bc = build(cpu);
    Built              bh = build(hrx);
    std::vector<float> oc, oh;
    if (!run(cpu, bc, oc)) {
        std::fprintf(stderr, "CPU compute failed\n");
        return 2;
    }
    if (!run(hrx, bh, oh)) {
        std::printf("qsa-pool-check %s dim=%lld r=%lld n_blocks=%lld kv_size=%lld n_stream=%lld: HRX compute failed\n",
                    type_s.c_str(), (long long) dim, (long long) r, (long long) n_blocks, (long long) kv_size,
                    (long long) n_stream);
        return 2;
    }
    size_t diff = 0, first = SIZE_MAX;
    for (size_t i = 0; i < oc.size(); ++i) {
        if (std::memcmp(&oc[i], &oh[i], sizeof(float)) != 0) {
            if (first == SIZE_MAX) {
                first = i;
            }
            ++diff;
        }
    }
    std::printf("qsa-pool-check %s%s%s dim=%lld r=%lld n_blocks=%lld kv_size=%lld n_stream=%lld seed=%u: %zu of %zu differ",
                type_s.c_str(), bad == "none" ? "" : " ", bad == "none" ? "" : bad.c_str(), (long long) dim, (long long) r, (long long) n_blocks, (long long) kv_size,
                (long long) n_stream, seed, diff, oc.size());
    if (diff != 0) {
        std::printf(" (first at %zu: cpu %.9g hrx %.9g)", first, oc[first], oh[first]);
    }
    std::printf("\n");

    ggml_backend_buffer_free(bc.buf);
    ggml_backend_buffer_free(bh.buf);
    ggml_free(bc.ctx);
    ggml_free(bh.ctx);
    ggml_backend_free(hrx);
    ggml_backend_free(cpu);
    return diff == 0 ? 0 : 1;
}
