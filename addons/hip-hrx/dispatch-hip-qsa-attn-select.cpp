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

// Sparse (index-list) decode FLASH_ATTN_EXT for the QSA layers of Qwen3.8-Flash-Next (qwen4exp) ->
// qsa_attn_select_g4 (kernels/qsa_attn_select.hip).
//
// What it replaces. src/models/qwen4exp.cpp:1024-1051 builds the QSA mask as
//   mask = CPY?( VIEW(SET_ROWS( VIEW(FILL(kq_mask, -inf)), FILL(0), VIEW(RESHAPE(CONT(TOP_K))) )) + kq_mask )
// i.e. "every cell -inf, the top_k selection zeroed, plus the causal mask", and then runs a dense FLASH_ATTN_EXT over
// the WHOLE cache with it. At 18,816 tokens that reads 38.5 MB of K+V per layer per step for 2051 finite cells and
// measured 807 us (common.flash_attention_decode_split_next_q8, TATTN-STATE 2026-11-02T17:52, re-measured in the same
// claim as the kernel: 26.6 us for the selection, 242 us when every cell is selected).
//
// What it does instead. It binds the TOP_K output as an index list and the ORIGINAL kq_mask, and computes
//   out[h] = softmax(scale * q[h] . K[idx[u]]^T + kq_mask[idx[u]]) V[idx[u]]
// which is the same function for any mask values (the rebuilt mask's finite cells are exactly the selection, and a
// selected cell's value there is kq_mask[idx[u]]), so this does not rely on the causal mask being all-zero. The
// equivalence is proved on the host (~/wt/hrx-probe/qsa_attn_check.cpp: dense-with-mask vs list-only, 3e-15 relative,
// 9 shapes, including selections whose cells a padding mask hides).
//
// Deliberately only the FLASH_ATTN_EXT node is covered: the mask chain above keeps running (~70 us per layer, measured
// 2026-11-02T20:19) and its output is bound but unread. Folding that chain into this dispatch is a separate change -
// it needs the covered-node bookkeeping and the consumer checks, and it buys the last ~8 % of a term this dispatch
// already removes 94 % of.
//
// Bounds checked here before every dispatch (the kernel indexes nothing else):
//   q: (Hq-1) * q_head_stride + 256 floats inside the q view; k/v: kvh * head + (n_kv-1) * row + 256 halves inside
//   their views, 16-byte aligned strides and views (uint4 loads); mask: n_kv floats inside its view; idx: n_sel words;
//   out: Hq * 256 floats; partial_ml Hq * S * 2 floats, partial_o Hq * S * 256 floats, counters Hkv * (Hq/Hkv/G) words.
// Every value of the index list is clamped to n_kv - 1 in the kernel, so a list that disagrees with the cache cannot
// read outside the view and fault the device.
//
// GGML_HRX_DISABLE_DISPATCH=hip.qsa_attn_select turns it off; GGML_HRX_HIP_QSA_CHUNK=<32..512, multiple of 32> fixes
// the selection entries per workgroup, GGML_HRX_HIP_QSA_MIN_SEL sets the smallest selection it claims, and
// GGML_HRX_HIP_QSA_FORCE=1 also claims selections that cover half the cache or more (measured slower there).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <cstring>

namespace ggml::hrx {
namespace {

constexpr int64_t kD         = 256;
constexpr int64_t kG         = 4;    // query heads per workgroup (the kernel's instantiated template)
constexpr int64_t kLdsFloats = 4096;

int64_t env_int(const char * name, int64_t fallback) {
    const char * env = std::getenv(name);
    return env != nullptr && *env != '\0' ? static_cast<int64_t>(std::atoll(env)) : fallback;
}

// Selection entries per workgroup: 128 measured best at the QSA shape (22.4 us vs 26.6 at 256 and 37.7 at 512,
// tools/qsa-attn-select-bench.cpp, n_kv 18816 / n_sel 2051), which is also the range where the splits keep the 40 CUs
// busy at 6 head-groups. Longer lists take 256 so the split count stays bounded.
int64_t chunk_for(int64_t n_sel) {
    const int64_t env = env_int("GGML_HRX_HIP_QSA_CHUNK", 0);
    if (env >= 32 && env <= 512 && env % 32 == 0) {
        return env;
    }
    return n_sel <= 4096 ? 128 : 256;
}

DispatchBinding view(const Value * v) {
    return { v->storage_root, v->storage_offset, v->byte_count };
}

bool is_layout_alias(ggml_op op) {
    return op == GGML_OP_VIEW || op == GGML_OP_RESHAPE || op == GGML_OP_PERMUTE || op == GGML_OP_TRANSPOSE;
}

// Walks back through pure layout aliases (and an optional CONT) from `id` until `op`, collecting what it passed.
const GraphNode * producer_through_aliases(const Graph & graph, ValueId id, ggml_op op,
                                           std::vector<const GraphNode *> & passed) {
    for (int guard = 0; guard < 8; ++guard) {
        const GraphNode * node = graph.index().producer(id);
        if (std::getenv("GGML_HRX_QSA_DEBUG") != nullptr) {
            std::fprintf(stderr, "  walk id=%d -> %s (%zu inputs)\n", id.value,
                         node != nullptr ? ggml_op_name(node->op) : "(no producer)", node != nullptr ? node->inputs.size() : 0);
        }
        if (node == nullptr) {
            return nullptr;
        }
        if (node->op == op) {
            return node;  // the target op itself (SET_ROWS has three inputs, so it must be tested first)
        }
        if (node->inputs.size() != 1) {
            return nullptr;
        }
        if (!is_layout_alias(node->op) && node->op != GGML_OP_CONT) {
            return nullptr;
        }
        passed.push_back(node);
        id = node->inputs[0];
    }
    return nullptr;
}

// The whole QSA pattern behind one FLASH_ATTN_EXT node.
struct Qsa {
    const Value * q = nullptr, * k = nullptr, * v = nullptr, * out = nullptr;
    const Value * mask = nullptr;     // the original kq_mask (f32), read per selected cell
    const Value * idx  = nullptr;     // the TOP_K output (i32), the selection
    int64_t       Hq = 0, Hkv = 0, g_per_kv = 0, n_kv = 0, n_sel = 0;
    size_t        k_tok = 0, k_head = 0, v_tok = 0, v_head = 0;
    float         scale = 0.0f;
};

// Which of nb[1] and nb[2] strides over KV tokens (llama.cpp's cache view: nb[1]; test-backend-ops: nb[2]).
bool kv_strides(const Value & kv, int64_t n_kv, int64_t hkv, size_t & tok_bytes, size_t & head_bytes) {
    if (kv.ne[1] >= n_kv && kv.ne[2] == hkv) {
        tok_bytes  = kv.nb[1];
        head_bytes = kv.nb[2];
        return true;
    }
    if (kv.ne[2] >= n_kv && kv.ne[1] == hkv && hkv != n_kv) {
        tok_bytes  = kv.nb[2];
        head_bytes = kv.nb[1];
        return true;
    }
    return false;
}

// Every "return false" in match_qsa goes through here: a decline names its line, so the reason for a silent
// non-match is readable in the graph log instead of guessed (the SET_ROWS/ROPE matchers of the fork do the same).
[[maybe_unused]] inline bool qsa_reject(Status * status, int line) {
    if (status != nullptr) {
        status->log("qsa attn select matcher rejected at line %d", line);
    }
    // The scheduler only prints a matcher's reasons when the graph FAILS, and a QSA attention node that this declines
    // is taken by the Loom decode split without failing, so a decline here is otherwise invisible. One env var, one
    // line, no effect on any run that does not set it.
    if (std::getenv("GGML_HRX_QSA_DEBUG") != nullptr) {
        std::fprintf(stderr, "qsa_attn_select matcher rejected at line %d\n", line);
    }
    return false;
}

bool match_qsa(const Graph & graph, const GraphNode * node, Qsa & c, Status * st) {
    if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !node_sources_end_at(graph, *node, 4)) {
        return qsa_reject(st, __LINE__);
    }
    const FlashAttnExtParams * fp = op_params_as<FlashAttnExtParams>(node->params);
    if (fp == nullptr || fp->max_bias != 0.0f || fp->logit_softcap != 0.0f || !std::isfinite(fp->scale)) {
        return qsa_reject(st, __LINE__);
    }
    // qwen4exp's QSA attention is a one-token decode (the mask rebuild is built for n_tps query tokens, one per ubatch
    // row; this dispatch takes the T = 1 row so the mask row it reads is the node's own row 0)
    if (node_source(graph, *node, 0) == nullptr || node_source(graph, *node, 4) != nullptr) {
        return qsa_reject(st, __LINE__);
    }
    c.q    = node_source(graph, *node, 0);
    c.k    = node_source(graph, *node, 1);
    c.v    = node_source(graph, *node, 2);
    c.out  = graph.values().find(node->output);
    const Value * fa_mask = node_source(graph, *node, 3);  // f16, the rebuilt mask
    if (c.q == nullptr || c.k == nullptr || c.v == nullptr || fa_mask == nullptr || c.out == nullptr ||
        c.q->type != GGML_TYPE_F32 || c.k->type != GGML_TYPE_F16 || c.v->type != GGML_TYPE_F16 ||
        fa_mask->type != GGML_TYPE_F16 || c.out->type != GGML_TYPE_F32) {
        return qsa_reject(st, __LINE__);
    }
    c.Hq  = c.q->ne[2];
    c.Hkv = c.k->ne[2];
    c.n_kv = c.k->ne[1];
    if (c.q->ne[0] != kD || c.q->ne[1] != 1 || c.q->ne[3] != 1 || c.k->ne[0] != kD || c.v->ne[0] != kD ||
        c.k->ne[3] != 1 || c.v->ne[3] != 1 || c.v->ne[2] != c.Hkv || c.Hkv < 1 || c.Hq % c.Hkv != 0 ||
        c.out->ne[0] != kD || c.out->ne[1] != c.Hq || c.out->ne[2] != 1 || c.out->ne[3] != 1 || c.n_kv < 1) {
        return qsa_reject(st, __LINE__);
    }
    c.g_per_kv = c.Hq / c.Hkv;
    if (c.g_per_kv % kG != 0 || c.g_per_kv < kG) {
        return qsa_reject(st, __LINE__);
    }
    // q: f32 rows, 16-byte aligned head rows (float4 loads)
    if (c.q->nb[0] != sizeof(float) || c.q->nb[2] % 16 != 0 || c.q->storage_offset % 16 != 0 ||
        static_cast<size_t>(c.Hq - 1) * c.q->nb[2] + kD * sizeof(float) > c.q->byte_count ||
        c.q->nb[2] / sizeof(float) > UINT32_MAX) {
        return qsa_reject(st, __LINE__);
    }
    // K/V: f16 rows, 16-byte aligned token and head strides and views, extents inside the views
    if (!kv_strides(*c.k, c.n_kv, c.Hkv, c.k_tok, c.k_head) || !kv_strides(*c.v, c.n_kv, c.Hkv, c.v_tok, c.v_head)) {
        return qsa_reject(st, __LINE__);
    }
    if (c.k->nb[0] != 2 || c.v->nb[0] != 2 || c.k_tok % 16 != 0 || c.k_head % 16 != 0 || c.v_tok % 16 != 0 ||
        c.v_head % 16 != 0 || c.k->storage_offset % 16 != 0 || c.v->storage_offset % 16 != 0 ||
        c.k_tok / 2 > UINT32_MAX || c.k_head / 2 > UINT32_MAX || c.v_tok / 2 > UINT32_MAX ||
        c.v_head / 2 > UINT32_MAX) {
        return qsa_reject(st, __LINE__);
    }
    const auto kv_extent = [&](const Value & kv, size_t tok, size_t head) {
        return static_cast<size_t>(c.n_kv - 1) * tok + static_cast<size_t>(c.Hkv - 1) * head + kD * 2;
    };
    if (kv_extent(*c.k, c.k_tok, c.k_head) > c.k->byte_count || kv_extent(*c.v, c.v_tok, c.v_head) > c.v->byte_count) {
        return qsa_reject(st, __LINE__);
    }

    // --- the QSA mask chain: CAST? -> ADD( view(SET_ROWS(...)), kq_mask )
    std::vector<const GraphNode *> chain;  // nodes the walk passed (informational only: they stay in the graph)
    const GraphNode * mask_node = graph.index().producer(fa_mask->id);
    // ggml_cast is a CPY (src, dst): step over it to the rebuilt f32 mask
    if (mask_node != nullptr && mask_node->op == GGML_OP_CPY && mask_node->inputs.size() == 2) {
        mask_node = graph.index().producer(mask_node->inputs[0]);
    }
    if (mask_node == nullptr || mask_node->op != GGML_OP_ADD || mask_node->inputs.size() != 2) {
        return qsa_reject(st, __LINE__);
    }
    std::vector<const GraphNode *> passed0, passed1;
    const GraphNode * sr0 = producer_through_aliases(graph, mask_node->inputs[0], GGML_OP_SET_ROWS, passed0);
    const GraphNode * sr1 = producer_through_aliases(graph, mask_node->inputs[1], GGML_OP_SET_ROWS, passed1);
    if ((sr0 != nullptr) == (sr1 != nullptr)) {
        return qsa_reject(st, __LINE__);  // neither side is a SET_ROWS, or both are: not the QSA mask
    }
    const GraphNode * set_rows = sr0 != nullptr ? sr0 : sr1;
    const Value *     kq_mask  = graph.values().find(sr0 != nullptr ? mask_node->inputs[1] : mask_node->inputs[0]);
    if (kq_mask == nullptr || kq_mask->type != GGML_TYPE_F32 || kq_mask->nb[0] != sizeof(float) ||
        kq_mask->ne[0] != c.n_kv || kq_mask->ne[1] < 1 || static_cast<size_t>(c.n_kv) * sizeof(float) > kq_mask->byte_count ||
        kq_mask->nb[1] % sizeof(float) != 0 || kq_mask->nb[1] / sizeof(float) > UINT32_MAX) {
        return qsa_reject(st, __LINE__);
    }
    // the selection: SET_ROWS' indices -> VIEW/RESHAPE/CONT -> TOP_K. The indices are **src[1]**: ggml_set_rows
    // stores them in the order rows, indices, cache ("order is weird due to legacy reasons", ggml.c ggml_set_rows),
    // so src[2] is the cache, not the selection.
    const Value * idx_view = node_source(graph, *set_rows, 1);
    if (idx_view == nullptr && set_rows->inputs.size() >= 2) {
        idx_view = graph.values().find(set_rows->inputs[1]);
    }
    if (idx_view == nullptr) {
        return qsa_reject(st, __LINE__);
    }
    std::vector<const GraphNode *> passed_idx;
    const GraphNode * top_k = producer_through_aliases(graph, idx_view->id, GGML_OP_TOP_K, passed_idx);
    if (top_k == nullptr || top_k->inputs.size() < 1) {
        return qsa_reject(st, __LINE__);
    }
    c.idx = graph.values().find(top_k->output);
    if (c.idx == nullptr || c.idx->type != GGML_TYPE_I32 || c.idx->ne[0] < 1 || c.idx->ne[0] > c.n_kv ||
        c.idx->byte_count < static_cast<size_t>(c.idx->ne[0]) * sizeof(int32_t)) {
        return qsa_reject(st, __LINE__);
    }
    c.n_sel = c.idx->ne[0];
    if (c.n_sel < env_int("GGML_HRX_HIP_QSA_MIN_SEL", 64)) {
        return qsa_reject(st, __LINE__);
    }
    // Decline when the selection is most of the cache: this kernel's win is the cells it does NOT read, and where
    // there are almost none it loses to the dense path's better-shaped launch. Measured on a 12-layer QSA graph
    // (TATTN-STATE 2026-11-03T02:22): at n_kv 2048 (n_sel 2048, every cell selected) 9.74 ms with this dispatch and
    // 8.02 ms on the Loom decode split; at n_kv 18,816 (n_sel 2051 of 18,816) 9.97 against 13.00. The half-cache rule
    // keeps the small-cache end on the Loom path.
    if (c.n_sel * 2 >= c.n_kv && env_int("GGML_HRX_HIP_QSA_FORCE", 0) == 0) {
        return qsa_reject(st, __LINE__);
    }
    // the output must not share storage with anything the kernel reads
    for (const Value * in : { c.q, c.k, c.v, kq_mask, c.idx }) {
        if (c.out->storage_root == in->storage_root) {
            return qsa_reject(st, __LINE__);
        }
    }
    c.mask  = kq_mask;
    c.scale = fp->scale;
    (void) chain;
    return true;
}

bool match_qsa_attn_select(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    Qsa           c;
    if (std::getenv("GGML_HRX_QSA_DEBUG") != nullptr) {
        std::fprintf(stderr, "qsa_attn_select matcher tried\n");
    }
    if (!graph.has_index() || !match_qsa(graph, context.root_node, c, &match.status)) {
        return false;
    }
    const int64_t C = chunk_for(c.n_sel);
    const int64_t S = (c.n_sel + C - 1) / C;
    const int64_t groups = c.Hkv * (c.g_per_kv / kG);
    if (C % 32 != 0 || C > 512 || C * kG > kLdsFloats || S * kG > kLdsFloats || S < 1 ||
        groups < 1 || groups > UINT32_MAX) {
        return false;
    }
    if (c.out->byte_count < static_cast<size_t>(c.Hq * kD) * sizeof(float)) {
        return false;
    }
    const auto next_value = [&]() {
        return ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                       static_cast<int32_t>(match.completion_counter_requests.size()));
    };
    const size_t  ml_bytes = static_cast<size_t>(c.Hq * S * 2) * sizeof(float);
    const ValueId ml       = next_value();
    match.transients.push_back({ ml, "hip.qsa_attn_select.partial_ml", ml_bytes, 256 });
    const size_t  po_bytes = static_cast<size_t>(c.Hq * S * kD) * sizeof(float);
    const ValueId po       = next_value();
    match.transients.push_back({ po, "hip.qsa_attn_select.partial_o", po_bytes, 256 });
    const ValueId counters = next_value();
    match.completion_counter_requests.push_back(
        { counters, "hip.qsa_attn_select.completion_counters", static_cast<uint32_t>(groups) });

    uint32_t scale_bits;
    std::memcpy(&scale_bits, &c.scale, 4);
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("qsa_attn_select_g4"));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("n_sel", c.n_sel);
    ip.emplace("n_kv", c.n_kv);
    ip.emplace("Hkv", c.Hkv);
    ip.emplace("g_per_kv", c.g_per_kv);
    ip.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    ip.emplace("q_head_stride", static_cast<int64_t>(c.q->nb[2] / sizeof(float)));
    ip.emplace("k_row_stride", static_cast<int64_t>(c.k_tok / 2));
    ip.emplace("k_head_stride", static_cast<int64_t>(c.k_head / 2));
    ip.emplace("v_row_stride", static_cast<int64_t>(c.v_tok / 2));
    ip.emplace("v_head_stride", static_cast<int64_t>(c.v_head / 2));
    ip.emplace("mask_row_stride", static_cast<int64_t>(c.mask->nb[1] / sizeof(float)));
    ip.emplace("C", C);
    ip.emplace("S", S);
    ip.emplace("mask_row", 0);
    dispatch.bindings.push_back(view(c.q));
    dispatch.bindings.push_back(view(c.k));
    dispatch.bindings.push_back(view(c.v));
    dispatch.bindings.push_back(view(c.mask));
    dispatch.bindings.push_back(view(c.idx));
    dispatch.bindings.push_back({ c.out->id, 0, c.out->byte_count });
    dispatch.bindings.push_back({ ml, 0, ml_bytes });
    dispatch.bindings.push_back({ po, 0, po_bytes });
    dispatch.bindings.push_back({ counters, 0, static_cast<size_t>(groups) * sizeof(uint32_t) });
    match.dispatches.push_back(std::move(dispatch));

    match.covered_nodes.push_back(context.root_index);
    if (const GraphNode * layout = find_single_layout_alias_consumer(graph, c.out->id)) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, layout, match.covered_nodes)) {
            return false;
        }
    }
    return true;
}

bool launch_qsa_attn_select(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto hkv  = parameters.find("Hkv");
    const auto gpk  = parameters.find("g_per_kv");
    const auto s    = parameters.find("S");
    if (hkv == parameters.end() || gpk == parameters.end() || s == parameters.end() || hkv->second <= 0 ||
        gpk->second <= 0 || s->second <= 0 || gpk->second / kG <= 0) {
        return false;
    }
    const int64_t groups = hkv->second * (gpk->second / kG);
    if (groups > UINT32_MAX || s->second > UINT32_MAX) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(groups), static_cast<uint32_t>(s->second), 1 };
    geometry.workgroup_size  = { 128, 1, 1 };
    return true;
}

}  // namespace

void register_hip_qsa_attn_select_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("qsa_attn_select")) {
        return;
    }
    register_checked_hip_kernel({
        "qsa_attn_select_g4",
        "qsa_attn_select",
        { { "q", ResourceAccess::Read },
          { "k", ResourceAccess::Read },
          { "v", ResourceAccess::Read },
          { "mask", ResourceAccess::Read },
          { "idx", ResourceAccess::Read },
          { "out", ResourceAccess::Write },
          { "partial_ml", ResourceAccess::ReadWrite },
          { "partial_o", ResourceAccess::ReadWrite },
          { "counters", ResourceAccess::ReadWrite } },
        { "n_sel", "n_kv", "Hkv", "g_per_kv", "scale_bits", "q_head_stride", "k_row_stride", "k_head_stride",
          "v_row_stride", "v_head_stride", "mask_row_stride", "C", "S", "mask_row" },
        { "Hkv", "g_per_kv", "S" },
        launch_qsa_attn_select,
    });
    // priority 95: below the Qwen gated head-256 matcher (105) and common.flash_attention_f32_f16_gate (100), above
    // every Loom decode-split/wmma fallback (75/50), so nothing that runs on the device today changes backend.
    registry.add({ "hip.qsa_attn_select", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 95,
                   DispatchSource::Common, match_qsa_attn_select });
}

}  // namespace ggml::hrx
