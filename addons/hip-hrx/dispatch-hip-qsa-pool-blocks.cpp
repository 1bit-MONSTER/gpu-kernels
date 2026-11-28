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

// The QSA indexer's block mean on HRX (kernels/qsa_pool_blocks.hip) -> hip.qsa_pool_blocks.
//
// What it replaces. src/models/qwen4exp.cpp:883-908:
//   members = GET_ROWS(k_all[idx_dim, n_kv], blk_cells[r*n_blocks])       // the whole cache, in block order
//   members = RESHAPE(members, idx_dim, r, n_blocks, n_stream)
//   pooled  = (CONT(VIEW(members, 0)) + CONT(VIEW(members, 1)) + ...) * (1/r)
// i.e. a 9.63 MB gather + 9.63 MB write followed by r strided 2.4 MB copies and r-1 adds, 8 dispatches, to produce a
// 2.4 MB block mean (measurements in TATTN-STATE 2026-11-04).
//
// Why the root is the GET_ROWS and not the SCALE. HRX's scheduler walks the graph producer-first and marks **every**
// matched root covered (dispatch-scheduler.cpp: covered_nodes[root] = true, and a match may not cover a node another
// match already covers). A fusion rooted at the SCALE - the end of the chain - is therefore reached only after the
// gather, the conts and the adds have each been matched and covered on their own, and it can never claim them: the
// first version of this matcher did exactly that and was refused at the cover step on every site
// (GGML_HRX_QSA_POOL_DEBUG=1, TATTN-STATE 2026-11-04T21:43). Rooting at the first node of the chain instead means the
// gather, the copies and the adds are still unclaimed when this matcher runs, and the SCALE is reached by walking
// forward. Priority 1100 clears every other GET_ROWS matcher (common.gather_add_f32 at 1000, gated-delta-net at 250,
// common.get_rows.f32_next at 150, common.get_rows.f32 at 100, hip.get_rows4 at -20), so this matcher is never
// pre-empted on the one chain it does claim. Taking first refusal costs nothing elsewhere: it declines unless the whole
// chain matches structurally, and then the matcher that would have taken the gather gets its turn.
//
// Matching rules, and why each one is here. The dispatch only claims the *exact* chain qwen4exp emits, node by node:
//   - root: GET_ROWS(cache, cells) - f32 cache with nb[0] = 4, i32 cells;
//   - its single consumer: RESHAPE to [idx_dim, r, n_blocks, n_stream], contiguous, r in [2, 8];
//   - the reshape's consumers: exactly r VIEWs, one per member, at offset i * nb[1] and with the members' own
//     [nb[2], nb[3]] strides, each with a single CONT consumer;
//   - the fold: member 0's CONT, then add(acc, cont_i) for i ascending, each ADD consumed exactly once - the graph's
//     own ((c0 + c1) + c2) + c3 order, which is the order the kernel sums in. A balanced add tree sums the same values
//     in a different order and is declined here rather than quietly returned one ulp off;
//   - the scale: single consumer of the last ADD, one input, bias 0, scale exactly 1/r;
//   - nothing aliases: the pooled output must not share storage with the cache or the cell list;
//   - every covered node's output has no consumer outside the chain (checked node by node through the walk above): the
//     chain is dead work only because its single reader is the value this dispatch writes. A node consumed elsewhere
//     would be silently dropped from the graph otherwise, which is the one way a fusion can produce a wrong model.
// A decline is silent by construction (the chain then runs as 8 dispatches, which is correct), so GGML_HRX_QSA_POOL_DEBUG=1
// prints the rejecting line - the same lesson as hip.qsa_attn_select, where a silent decline cost a claim.
//
// GGML_HRX_HIP_QSA_POOL=0 turns it off entirely (it is on by default, on the measurement above).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr int64_t kMaxDim  = 256;  // kMaxDim in kernels/qsa_pool_blocks.hip (launch bounds)
constexpr int64_t kMinR    = 2;
constexpr int64_t kMaxR    = 8;

// ON by default, measured before it was turned on: the fused arm is bit-identical to the chain (indexer stage output
// compared over 7 interleaved rounds) and saves 253.8 us per layer at n_kv 18,816 (min of 6 clean rounds, warm-up pair
// uncounted, 540.1 -> 286.3 us; an earlier 3-round run without warm-up control read 214 us). At 12 full-attention layers
// that is ~3.0 ms of a 78.9 ms decode step, and it grows with context (~6.5 ns per KV token per layer).
// GGML_HRX_HIP_QSA_POOL=0 turns it off; anything else leaves it on.
bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_QSA_POOL");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

bool debug() {
    return std::getenv("GGML_HRX_QSA_POOL_DEBUG") != nullptr;
}

[[maybe_unused]] inline bool pool_reject(int line) {
    if (debug()) {
        std::fprintf(stderr, "qsa_pool_blocks matcher rejected at line %d\n", line);
    }
    return false;
}

struct Pool {
    const Value * cache = nullptr;
    const Value * cells = nullptr;
    const Value * out   = nullptr;
    int64_t       dim = 0, r = 0, n_blocks = 0, n_kv = 0, n_stream = 0;
    int64_t       cache_tok = 0, cache_stream = 0, cells_block = 0, cells_stream = 0, out_block = 0, out_stream = 0;
    size_t        cache_elem = 0;  // bytes per cache element: 2 (f16, the default type_k) or 4 (f32)
};

const GraphNode * producer(const Graph & graph, ValueId id) {
    return graph.index().producer(id);
}

// Exactly one consumer, with the given op, taking `input` at position `slot`.
const GraphNode * single_consumer(const Graph & graph, ValueId id, ggml_op op, size_t slot) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
    if (consumers.size() != 1 || consumers.front() == nullptr || consumers.front()->op != op ||
        consumers.front()->inputs.size() <= slot || consumers.front()->inputs[slot] != id) {
        return nullptr;
    }
    return consumers.front();
}

// Walks root (GET_ROWS) forward, filling Pool and appending every node this dispatch replaces to `chain` (root, the
// conts, the adds, the scale - layout aliases included so the caller can check them, then skipped by the cover loop).
bool match_chain_forward(const Graph & graph, const GraphNode * root, Pool & c, std::vector<const GraphNode *> & chain) {
    // --- the gather
    c.cache = graph.values().find(root->inputs[0]);
    c.cells = graph.values().find(root->inputs[1]);
    if (c.cache == nullptr || c.cells == nullptr) {
        return pool_reject(__LINE__);
    }
    // The indexer cache takes the context's type_k (llama-memory-hybrid-idx.cpp), so f16 unless -ctk f32. Until
    // engine #679 this arm took f32 only, which is why it never claimed a default-config graph: the f16 gather then
    // ran on the CPU in every QSA layer, with a 4.85 MB copy out and a 9.7 MB copy back per layer per decode step.
    if (c.cache->type == GGML_TYPE_F32) {
        c.cache_elem = sizeof(float);
    } else if (c.cache->type == GGML_TYPE_F16) {
        c.cache_elem = sizeof(ggml_fp16_t);
    } else {
        return pool_reject(__LINE__);
    }
    if (c.cache->nb[0] != c.cache_elem || c.cache->storage_offset % c.cache_elem != 0) {
        return pool_reject(__LINE__);
    }
    if (c.cells->type != GGML_TYPE_I32 || c.cells->nb[0] != sizeof(int32_t) ||
        c.cells->storage_offset % sizeof(int32_t) != 0) {
        return pool_reject(__LINE__);
    }

    // --- the reshape to [dim, r, n_blocks, n_stream]
    const GraphNode * reshape = single_consumer(graph, root->output, GGML_OP_RESHAPE, 0);
    if (reshape == nullptr || reshape->inputs.size() != 1) {
        return pool_reject(__LINE__);
    }
    const Value * members = graph.values().find(reshape->output);
    if (members == nullptr || members->type != GGML_TYPE_F32 || members->nb[0] != sizeof(float)) {
        return pool_reject(__LINE__);
    }
    const int64_t dim      = members->ne[0];
    const int64_t r        = members->ne[1];
    const int64_t n_blocks = members->ne[2];
    const int64_t n_stream = members->ne[3];
    if (dim < 1 || dim > kMaxDim || r < kMinR || r > kMaxR || n_blocks < 1 || n_stream < 1) {
        return pool_reject(__LINE__);
    }
    // contiguous [dim, r, n_blocks, n_stream] is what makes member i sit exactly i*nb[1] into a block
    if (members->nb[1] != (size_t) dim * sizeof(float) || members->nb[2] != (size_t) r * members->nb[1] ||
        members->nb[3] != (size_t) n_blocks * members->nb[2]) {
        return pool_reject(__LINE__);
    }
    const Value * gathered = graph.values().find(root->output);
    if (gathered == nullptr || gathered->ne[0] != dim || gathered->ne[1] != r * n_blocks ||
        gathered->ne[2] != n_stream || gathered->ne[3] != 1) {
        return pool_reject(__LINE__);
    }
    if (c.cells->ne[0] != r * n_blocks || c.cells->ne[1] != n_stream) {
        return pool_reject(__LINE__);
    }
    if (c.cache->ne[0] != dim || c.cache->ne[1] < 1 || c.cache->ne[3] != 1 ||
        (n_stream > 1 && c.cache->ne[2] != n_stream)) {
        return pool_reject(__LINE__);
    }
    c.dim      = dim;
    c.r        = r;
    c.n_blocks = n_blocks;
    c.n_stream = n_stream;
    c.n_kv     = c.cache->ne[1];

    // --- the r members: VIEW at i*nb[1], then CONT
    const std::vector<const GraphNode *> & reshape_consumers = graph.index().consumers(reshape->output);
    if ((int64_t) reshape_consumers.size() != r) {
        return pool_reject(__LINE__);
    }
    std::vector<const GraphNode *> conts((size_t) r, nullptr);   // member i's term in the fold: its CONT, or its VIEW
    for (const GraphNode * view : reshape_consumers) {
        if (view == nullptr || view->op != GGML_OP_VIEW || view->inputs.size() != 1 ||
            view->inputs[0] != reshape->output) {
            return pool_reject(__LINE__);
        }
        const Value * vv = graph.values().find(view->output);
        if (vv == nullptr || vv->type != GGML_TYPE_F32 || vv->nb[0] != sizeof(float) ||
            vv->ne[0] != dim || vv->ne[1] != n_blocks || vv->ne[2] != n_stream || vv->ne[3] != 1 ||
            vv->nb[1] != members->nb[2] || vv->nb[2] != members->nb[3]) {
            return pool_reject(__LINE__);
        }
        // which member this is: the view's own offset must be an exact member offset
        if (vv->storage_offset % members->nb[1] != 0) {
            return pool_reject(__LINE__);
        }
        const int64_t member = (int64_t) (vv->storage_offset / members->nb[1]);
        if (member < 0 || member >= r || conts[(size_t) member] != nullptr) {
            return pool_reject(__LINE__);
        }
        // A member reaches the fold through a CONT of its view, or - for members 1..r-1 - as the raw view itself, the
        // ADD's second operand: src/models/qwen4exp.cpp now builds cont(v0) + v1 + v2 + ... (engine #2639), where
        // qsa-pool-check's chain has a CONT on every member. Both fold the same values in the same order (a CONT is
        // a copy, and the ADD reads the view's elements), so the kernel's sum is bit-identical to either. The raw
        // form is admitted only where the fold below then finds that ADD taking this view at slot 1.
        const GraphNode * term = single_consumer(graph, view->output, GGML_OP_CONT, 0);
        if (term == nullptr && member > 0) {
            term = single_consumer(graph, view->output, GGML_OP_ADD, 1);
            if (term != nullptr) {
                conts[(size_t) member] = view;
                chain.push_back(view);
                continue;
            }
        }
        if (term == nullptr || term->inputs.size() != 1) {
            return pool_reject(__LINE__);
        }
        const Value * cv = graph.values().find(term->output);
        if (cv == nullptr || cv->type != GGML_TYPE_F32 || cv->ne[0] != dim || cv->ne[1] != n_blocks ||
            cv->ne[2] != n_stream || cv->ne[3] != 1) {
            return pool_reject(__LINE__);
        }
        conts[(size_t) member] = term;
        chain.push_back(view);
        chain.push_back(term);
    }
    for (const GraphNode * cont : conts) {
        if (cont == nullptr) {
            return pool_reject(__LINE__);  // a member is missing: not the chain the kernel knows how to sum
        }
    }

    // --- the fold, in the graph's own order: acc = c0, then acc = ADD(acc, c_i) for i ascending
    const GraphNode * acc = conts[0];
    for (int64_t i = 1; i < r; ++i) {
        const GraphNode * add = single_consumer(graph, acc->output, GGML_OP_ADD, 0);
        if (add == nullptr || add->inputs.size() != 2 || add->inputs[1] != conts[(size_t) i]->output) {
            return pool_reject(__LINE__);
        }
        acc = add;
        chain.push_back(add);
    }

    // --- the 1/r scale
    const GraphNode * scale = single_consumer(graph, acc->output, GGML_OP_SCALE, 0);
    if (scale == nullptr || scale->inputs.size() != 1) {
        return pool_reject(__LINE__);
    }
    const ScaleParams * sp = op_params_as<ScaleParams>(scale->params);
    if (sp == nullptr || sp->bias != 0.0f || !std::isfinite(sp->scale) || !(sp->scale > 0.0f) || sp->scale >= 1.0f) {
        return pool_reject(__LINE__);
    }
    if (sp->scale != 1.0f / (float) r) {  // bit-for-bit: the kernel multiplies by this same constant
        return pool_reject(__LINE__);
    }
    c.out = graph.values().find(scale->output);
    if (c.out == nullptr || c.out->type != GGML_TYPE_F32 || c.out->nb[0] != sizeof(float) ||
        c.out->storage_offset % sizeof(float) != 0) {
        return pool_reject(__LINE__);
    }
    if (c.out->ne[0] != dim || c.out->ne[1] != n_blocks || c.out->ne[2] != n_stream || c.out->ne[3] != 1) {
        return pool_reject(__LINE__);
    }
    chain.push_back(scale);

    // --- strides in elements, all of which become uint32_t in the kernel
    const auto elem_stride = [](size_t bytes, int64_t limit) {
        return bytes % sizeof(float) == 0 && bytes / sizeof(float) <= (size_t) limit;
    };
    const auto cache_stride = [&c](size_t bytes) {
        return bytes % c.cache_elem == 0 && bytes / c.cache_elem <= (size_t) UINT32_MAX;
    };
    if (!cache_stride(c.cache->nb[1]) || !cache_stride(c.cache->nb[2]) ||
        !elem_stride(c.cells->nb[1], UINT32_MAX) || !elem_stride(c.out->nb[1], UINT32_MAX) ||
        !elem_stride(c.out->nb[2], UINT32_MAX)) {
        return pool_reject(__LINE__);
    }
    c.cache_tok    = (int64_t) (c.cache->nb[1] / c.cache_elem);  // in cache elements, as the kernel indexes them
    c.cache_stream = (int64_t) (c.cache->nb[2] / c.cache_elem);
    // the cell list is flat along ne0 (llama-memory-hybrid-idx.cpp writes cur_blk_cells[block*r + member]), so a block
    // starts r ELEMENTS in and only the stream stride comes from nb[1]: using nb[1] here read n_kv cells past the block
    c.cells_block  = c.r;
    c.cells_stream = (int64_t) (c.cells->nb[1] / sizeof(int32_t));
    c.out_block    = (int64_t) (c.out->nb[1] / sizeof(float));
    c.out_stream   = (int64_t) (c.out->nb[2] / sizeof(float));

    // --- bounds inside the views: the last cell read, the last feature written
    const size_t cache_extent = (size_t) (c.n_kv - 1) * c.cache->nb[1] +
                                (size_t) (c.n_stream - 1) * c.cache->nb[2] + (size_t) dim * c.cache_elem;
    if (cache_extent > c.cache->byte_count) {
        return pool_reject(__LINE__);
    }
    // cells is [r*n_blocks (ne0, stride nb[0]), n_stream (ne1, stride nb[1])]: the cell list itself is the fast
    // dimension here, so the extent has to be built from nb[0], not nb[1] (the first version of this check used nb[1]
    // and rejected every real graph - GGML_HRX_QSA_POOL_DEBUG=1 named the line in one run)
    const size_t cells_extent = (size_t) (r * n_blocks - 1) * c.cells->nb[0] +
                                (size_t) (n_stream - 1) * c.cells->nb[1] + c.cells->nb[0];
    if (cells_extent > c.cells->byte_count) {
        return pool_reject(__LINE__);
    }
    const size_t out_extent = (size_t) (n_blocks - 1) * c.out->nb[1] +
                              (size_t) (n_stream - 1) * c.out->nb[2] + (size_t) dim * sizeof(float);
    if (out_extent > c.out->byte_count) {
        return pool_reject(__LINE__);
    }
    // nothing aliases the output
    if (c.out->storage_root == c.cache->storage_root || c.out->storage_root == c.cells->storage_root) {
        return pool_reject(__LINE__);
    }
    return true;
}

bool match_qsa_pool_blocks(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (debug()) {
        std::fprintf(stderr, "qsa_pool_blocks matcher tried on %s enabled=%d has_index=%d\n",
                     context.root_node != nullptr ? ggml_op_name(context.root_node->op) : "(no root)",
                     (int) enabled(), (int) context.graph.has_index());
    }
    if (!enabled() || !graph.has_index() || context.root_node == nullptr ||
        context.root_node->op != GGML_OP_GET_ROWS || context.root_node->inputs.size() != 2) {
        return false;
    }

    Pool                          c;
    std::vector<const GraphNode *> chain;
    chain.push_back(context.root_node);
    if (!match_chain_forward(graph, context.root_node, c, chain)) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(
        hip_kernel_ref(c.cache_elem == sizeof(ggml_fp16_t) ? "qsa_pool_blocks_f16" : "qsa_pool_blocks_f32"));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("dim", c.dim);
    ip.emplace("r", c.r);
    ip.emplace("n_blocks", c.n_blocks);
    ip.emplace("n_kv", c.n_kv);
    ip.emplace("cache_tok", c.cache_tok);
    ip.emplace("cache_stream", c.cache_stream);
    ip.emplace("cells_block", c.cells_block);
    ip.emplace("cells_stream", c.cells_stream);
    ip.emplace("out_block", c.out_block);
    ip.emplace("out_stream", c.out_stream);
    ip.emplace("n_stream", c.n_stream);
    dispatch.bindings.push_back({ c.cache->storage_root, c.cache->storage_offset, c.cache->byte_count });
    dispatch.bindings.push_back({ c.cells->storage_root, c.cells->storage_offset, c.cells->byte_count });
    dispatch.bindings.push_back({ c.out->id, 0, c.out->byte_count });
    match.dispatches.push_back(std::move(dispatch));

    for (const GraphNode * n : chain) {
        // A pure layout alias moves no bytes: it is either not a plan node at all or already folded into its consumer,
        // so covering it is neither possible nor needed. The scheduler elides it once its producer is covered.
        if (n->op == GGML_OP_VIEW || n->op == GGML_OP_RESHAPE || n->op == GGML_OP_PERMUTE ||
            n->op == GGML_OP_TRANSPOSE) {
            continue;
        }
        size_t     index    = 0;
        const bool in_index = graph.index().node_index(n, index);
        if (!in_index || index >= context.covered_nodes.size() || context.covered_nodes[index]) {
            if (debug()) {
                std::fprintf(stderr, "qsa_pool_blocks cannot cover %s: in_index=%d index=%zu covered_n=%zu covered=%d\n",
                             ggml_op_name(n->op), (int) in_index, index, context.covered_nodes.size(),
                             (int) (in_index && index < context.covered_nodes.size() && context.covered_nodes[index]));
            }
            return pool_reject(__LINE__);
        }
        if (!append_covered_node_index_once(graph, context.covered_nodes, n, match.covered_nodes)) {
            return pool_reject(__LINE__);
        }
    }
    // the root itself is replaced by this dispatch
    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node, match.covered_nodes)) {
        return pool_reject(__LINE__);
    }
    if (debug()) {
        std::fprintf(stderr,
                     "qsa_pool_blocks MATCHED cache=%s dim=%lld r=%lld n_blocks=%lld n_stream=%lld n_kv=%lld covered=%zu\n",
                     c.cache_elem == sizeof(ggml_fp16_t) ? "f16" : "f32", (long long) c.dim, (long long) c.r,
                     (long long) c.n_blocks, (long long) c.n_stream, (long long) c.n_kv, match.covered_nodes.size());
    }
    return true;
}

// The scheduler's question, asked of the gather alone before any graph exists. HRX's supports_op cannot run an f16
// GET_ROWS of this shape standalone, so without this claim the scheduler put the gather on the CPU and this matcher
// never saw it in a model graph - only in a single-backend graph like tools/qsa-pool-check.cpp (engine #679: the
// fused arm reported MATCHED in the check and 0 times in Flash-Next decode). The claim is the matcher's own root
// conditions, plus the one thing that makes the node the QSA indexer's gather: its source is a view of the indexer
// cache, which llama_kv_cache names "cache_idx_k_l<layer>" (llama_memory_hybrid_idx, prefix "idx_"). Nothing else in a
// graph reads that cache, so a claim cannot reach a GET_ROWS this matcher would refuse for not being the chain. That
// stopped being true (engine #2639): qwen4exp also gathers the pooled half of the same rows, so the claim now takes only
// a view at offset 0, and tools/qsa-claim-check.cpp runs both gathers through the scheduler.
bool qsa_pool_gather_claim(const ggml_tensor * op) {
    if (!enabled() || op == nullptr || op->op != GGML_OP_GET_ROWS || op->type != GGML_TYPE_F32) {
        return false;
    }
    const ggml_tensor * cache = op->src[0];
    const ggml_tensor * cells = op->src[1];
    if (cache == nullptr || cells == nullptr || cells->type != GGML_TYPE_I32 || cells->nb[0] != sizeof(int32_t)) {
        return false;
    }
    if (cache->type != GGML_TYPE_F16 && cache->type != GGML_TYPE_F32) {
        return false;
    }
    const size_t elem = ggml_type_size(cache->type);
    if (cache->nb[0] != elem || cache->nb[1] % elem != 0 || cache->nb[2] % elem != 0 || cache->view_offs % elem != 0) {
        return false;
    }
    if (op->ne[0] < 1 || op->ne[0] > kMaxDim || cache->ne[0] != op->ne[0] || cache->ne[3] != 1 || op->ne[3] != 1) {
        return false;
    }
    const ggml_tensor * root = cache->view_src != nullptr ? cache->view_src : cache;
    if (std::strncmp(root->name, "cache_idx_k_l", 13) != 0) {
        return false;
    }
    // engine #2639: the cache is read by a second GET_ROWS, kpool_access::gather_pooled - the pooled half of each row,
    // a view at n_tok elements in, gathered for the lightning indexer (r = 1, not a pool chain). The matcher refuses it,
    // so a claim would leave that node with no dispatch and fail the graph. The pool chain's gather reads the key half,
    // which starts each row (kpool_access::key_gate, offset 0); claim only that.
    return cache->view_src == nullptr || cache->view_offs == 0;
}

bool launch_qsa_pool_blocks(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto dim = parameters.find("dim");
    const auto nb  = parameters.find("n_blocks");
    const auto ns  = parameters.find("n_stream");
    if (dim == parameters.end() || nb == parameters.end() || ns == parameters.end() || dim->second < 1 ||
        dim->second > kMaxDim || nb->second < 1 || ns->second < 1) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(nb->second), static_cast<uint32_t>(ns->second), 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(dim->second), 1, 1 };
    return true;
}

}  // namespace

void register_hip_qsa_pool_blocks_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("qsa_pool_blocks")) {
        return;
    }
    for (const char * name : { "qsa_pool_blocks_f32", "qsa_pool_blocks_f16" }) {
        register_checked_hip_kernel({
            name,
            "qsa_pool_blocks",
            { { "cache", ResourceAccess::Read },
              { "cells", ResourceAccess::Read },
              { "out", ResourceAccess::Write } },
            { "dim", "r", "n_blocks", "n_kv", "cache_tok", "cache_stream", "cells_block", "cells_stream", "out_block",
              "out_stream", "n_stream" },
            { "dim", "n_blocks", "n_stream" },  // the launch geometry is read from these three
            launch_qsa_pool_blocks,
        });
    }
    // Priority 1100: this fusion is rooted at the gather and has to be tried before any other GET_ROWS matcher claims
    // the root (common.gather_add_f32 sits at 1000, gated-delta-net at 250, common.get_rows.f32_next at 150,
    // common.get_rows.f32 at 100). The claim is bounded by the structural walk above (every consumer is checked node by
    // node) - a wrong match would be a wrong model, not a slow one, which is why the arm is the model's exact fold and
    // anything else declines.
#ifdef GGML_HRX_HIP_TENSOR_CLAIM
    hip_declare_tensor_claim(qsa_pool_gather_claim);
#endif
    registry.add({ "hip.qsa_pool_blocks", GGML_OP_GET_ROWS, DispatchMatchKind::Fused, 1100, DispatchSource::Common,
                   match_qsa_pool_blocks });
}

}  // namespace ggml::hrx
