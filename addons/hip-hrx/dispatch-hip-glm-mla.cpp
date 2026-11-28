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

// One-token absorbed-MLA attention (deepseek2 graph with attn_k_b / attn_v_b; GLM-4.7-Flash:
// kv_lora 512, nope 192, rope 64, up to 20 heads) on kernels/glm_mla_decode.hip:
//
//  hip.glm_mla.prep   rooted at the k_b MUL_MAT. Covers k_b, q_pe rope, the Qcur concat and the K
//                     side (kv_cmpr rmsnorm * w, k_pe rope, Kcur concat, SET_ROWS into the K cache):
//                     8 dispatches -> 1. Writes Qcur (f32) and the cache row.
//  hip.glm_mla.qkv_a  q_a (Q4_K) and kv_a (Q8_0) MUL_MATs of the same normed input in one dispatch,
//                     reading the q8_1_x4 copy of that input (2 -> 1).
//  hip.glm_mla.attn   rooted at FLASH_ATTN_EXT (one query token, 576-wide f16 K with V = its first 512
//                     columns, no sinks / alibi / softcap). Split-K partials + a merge that also
//                     applies attn_v_b and writes the CONT after it when that chain follows (FA,
//                     v_b MUL_MAT, CONT: 3 dispatches -> 2), else writes the FA output.
// GGML_HRX_DISABLE_DISPATCH=hip.glm_mla turns both off.

#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-rope-utils.h"
#include "graph/graph-matcher.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kPrepKernel    = hip_kernel_ref("glm_mla_prep_f32");
constexpr KernelCatalogRef kAttnKernel    = hip_kernel_ref("glm_mla_attn_partial_f32");
constexpr KernelCatalogRef kCombineKernel = hip_kernel_ref("glm_mla_vb_combine_f32");
constexpr KernelCatalogRef kQkvAKernel    = hip_kernel_ref("glm_mla_qkv_a_q8");

constexpr int64_t kNope      = 192;
constexpr int64_t kLora      = 512;
constexpr int64_t kRope      = 64;
constexpr int64_t kQk        = kLora + kRope;
constexpr int64_t kVbRows    = 256;
constexpr int64_t kMaxHeads  = 20;  // query rows the attention kernel keeps in LDS
constexpr int64_t kTile      = 32;
constexpr int64_t kMaxChunks = 32;

const Value * value_of(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

const GraphNode * producer_of(const Graph & graph, ValueId id) {
    return graph.index().producer(id);
}

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const auto & consumers = graph.index().consumers(id);
    return consumers.size() == 1 ? consumers.front() : nullptr;
}

bool index_of(const DispatchMatchContext & context, const GraphNode * node, size_t & index) {
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size();
}

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return index_of(context, node, index) && context.covered_nodes[index];
}

// Produced before the root: no producer, or the producer (through layout aliases) already covered.
bool ready(const DispatchMatchContext & context, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = producer_of(context.graph, id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(context.graph, *producer)) {
            return covered(context, producer);
        }
        if (producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

bool has_shape(const Value * v, int64_t n0, int64_t n1, int64_t n2, int64_t n3) {
    return v != nullptr && v->ne[0] == n0 && v->ne[1] == n1 && v->ne[2] == n2 && v->ne[3] == n3;
}

// Node set of one fused match: compute nodes must still be uncovered; layout aliases are added
// only when still uncovered (they may have been elided already).
struct Cover {
    std::vector<size_t> nodes;
    bool                ok = true;

    void compute(const DispatchMatchContext & context, const GraphNode * node) {
        size_t index = 0;
        if (!index_of(context, node, index) || context.covered_nodes[index]) {
            ok = false;
            return;
        }
        add(index);
    }

    void alias(const DispatchMatchContext & context, const GraphNode * node) {
        size_t index = 0;
        if (!index_of(context, node, index) || !is_layout_alias_node(context.graph, *node)) {
            ok = false;
            return;
        }
        if (!context.covered_nodes[index]) {
            add(index);
        }
    }

    bool has(const DispatchMatchContext & context, const GraphNode * node) const {
        size_t index = 0;
        return index_of(context, node, index) && std::find(nodes.begin(), nodes.end(), index) != nodes.end();
    }

    void add(size_t index) {
        if (std::find(nodes.begin(), nodes.end(), index) == nodes.end()) {
            nodes.push_back(index);
        }
    }
};

// Every consumer of `id` is in the cover (the value is internal to the fused kernel).
bool consumed_inside(const DispatchMatchContext & context, const Cover & cover, ValueId id) {
    for (const GraphNode * consumer : context.graph.index().consumers(id)) {
        if (!cover.has(context, consumer)) {
            return false;
        }
    }
    return true;
}

bool same_rope(const RopeParams & a, const RopeParams & b) {
    return a.n_dims == b.n_dims && a.mode == b.mode && a.n_ctx_orig == b.n_ctx_orig && a.freq_base == b.freq_base &&
           a.freq_scale == b.freq_scale && a.ext_factor == b.ext_factor && a.attn_factor == b.attn_factor &&
           a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow;
}

const RopeParams * mla_rope_params(const GraphNode * rope) {
    if (rope == nullptr || rope->op != GGML_OP_ROPE || rope->inputs.size() != 2) {
        return nullptr;
    }
    const RopeParams * p = op_params_as<RopeParams>(rope->params);
    if (p == nullptr || p->n_dims != kRope || (p->mode != GGML_ROPE_TYPE_NORMAL && p->mode != GGML_ROPE_TYPE_NEOX)) {
        return nullptr;
    }
    return p;
}

// First FLASH_ATTN_EXT reached from `id` through layout aliases (Qcur -> VIEW -> PERMUTE -> FA).
const GraphNode * find_attention(const Graph & graph, ValueId id, int depth = 0) {
    if (depth > 4) {
        return nullptr;
    }
    for (const GraphNode * consumer : graph.index().consumers(id)) {
        if (consumer->op == GGML_OP_FLASH_ATTN_EXT && !consumer->inputs.empty() && consumer->inputs[0] == id) {
            return consumer;
        }
        if (is_layout_alias_node(graph, *consumer)) {
            if (const GraphNode * fa = find_attention(graph, consumer->output, depth + 1)) {
                return fa;
            }
        }
    }
    return nullptr;
}

ValueId add_transient(const DispatchMatchContext & context, DispatchMatch & match, const char * name, size_t bytes) {
    const ValueId id(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    match.transients.push_back({ id, name, bytes, 256 });
    return id;
}

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}


// ready(), or produced (through layout aliases) by a node of the match itself
bool ready_in(const DispatchMatchContext & context, const Cover & cover, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = producer_of(context.graph, id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(context.graph, *producer)) {
            return covered(context, producer) || cover.has(context, producer);
        }
        if (producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

struct KSide {
    const GraphNode *     krope       = nullptr;
    const Value *         kv          = nullptr;
    const Value *         knw         = nullptr;
    const RmsNormParams * norm_params = nullptr;
};

// The K row of the attention: SET_ROWS(cache, idx, [VIEW] CONCAT([RESHAPE] MUL(RMS_NORM(VIEW(kv)), w),
// ROPE(VIEW(kv, +512), positions))), with the rope of the query side.
bool match_k_side(const DispatchMatchContext & context, Cover & cover, const GraphNode * set_rows, const Value * cache,
                  ValueId cache_root, const GraphNode * qrope, const RopeParams * qrp, KSide & out) {
    const Graph & graph = context.graph;
    cover.compute(context, set_rows);
    const Value * set_out   = value_of(graph, set_rows->output);
    const Value * row_index = value_of(graph, set_rows->inputs[1]);
    if (row_index == nullptr || row_index->type != GGML_TYPE_I64 || row_index->element_count != 1 ||
        !ready_in(context, cover, row_index->id) || set_out == nullptr || set_out->storage_root != cache_root ||
        set_out->storage_offset != cache->storage_offset) {
        return false;
    }
    // rows: [VIEW of] Kcur [576, 1]
    const GraphNode * kcat  = producer_of(graph, set_rows->inputs[0]);
    if (kcat != nullptr && kcat->op != GGML_OP_CONCAT && is_layout_alias_node(graph, *kcat)) {
        const Value * rows = value_of(graph, set_rows->inputs[0]);
        if (!has_shape(rows, kQk, 1, 1, 1) || !rows->contiguous) {
            return false;
        }
        cover.alias(context, kcat);
        kcat = producer_of(graph, kcat->inputs[0]);
    }
    if (kcat == nullptr || kcat->op != GGML_OP_CONCAT || kcat->inputs.size() != 2) {
        return false;
    }
    cover.compute(context, kcat);
    if (!has_shape(value_of(graph, kcat->output), kQk, 1, 1, 1)) {
        return false;
    }
    // kv_cmpr: [RESHAPE] MUL(RMS_NORM(VIEW(kv, 0, 512)), w)
    const GraphNode * kmul = producer_of(graph, kcat->inputs[0]);
    if (kmul != nullptr && kmul->op == GGML_OP_RESHAPE) {
        cover.alias(context, kmul);
        kmul = producer_of(graph, kmul->inputs[0]);
    }
    if (kmul == nullptr || kmul->op != GGML_OP_MUL || kmul->inputs.size() != 2) {
        return false;
    }
    cover.compute(context, kmul);
    const GraphNode * knorm = producer_of(graph, kmul->inputs[0]);
    const Value *     knw   = value_of(graph, kmul->inputs[1]);
    if (knorm == nullptr || knorm->op != GGML_OP_RMS_NORM || knorm->inputs.size() != 1 || knw == nullptr ||
        knw->type != GGML_TYPE_F32 || !knw->contiguous || knw->element_count != kLora || !ready_in(context, cover, knw->id) ||
        !has_shape(value_of(graph, kmul->output), kLora, 1, 1, 1)) {
        return false;
    }
    cover.compute(context, knorm);
    const RmsNormParams * norm_params = op_params_as<RmsNormParams>(knorm->params);
    const Value *         kvc         = value_of(graph, knorm->inputs[0]);
    if (norm_params == nullptr || !has_shape(kvc, kLora, 1, 1, 1) || kvc->type != GGML_TYPE_F32 ||
        !kvc->contiguous) {
        return false;
    }
    const Value * kv = value_of(graph, kvc->storage_root);
    if (kv == nullptr || kv->type != GGML_TYPE_F32 || !kv->contiguous || kv->element_count != kQk ||
        kvc->storage_offset != kv->storage_offset || !ready_in(context, cover, kvc->id)) {
        return false;
    }
    if (const GraphNode * view = producer_of(graph, kvc->id); view != nullptr && view->op != GGML_OP_MUL_MAT) {
        cover.alias(context, view);
    }
    // k_pe: ROPE(VIEW(kv, +512 floats, 64), positions), same rope as q_pe
    const GraphNode *  krope = producer_of(graph, kcat->inputs[1]);
    const RopeParams * krp   = mla_rope_params(krope);
    if (krp == nullptr || (qrope != nullptr && (!same_rope(*krp, *qrp) || krope->inputs[1] != qrope->inputs[1]))) {
        return false;
    }
    cover.compute(context, krope);
    const Value * kpe = value_of(graph, krope->inputs[0]);
    if (!has_shape(kpe, kRope, 1, 1, 1) || kpe->type != GGML_TYPE_F32 || !kpe->contiguous ||
        kpe->storage_root != kv->id || kpe->storage_offset != kv->storage_offset + kLora * 4) {
        return false;
    }
    if (const GraphNode * view = producer_of(graph, kpe->id); view != nullptr && view->op != GGML_OP_MUL_MAT) {
        cover.alias(context, view);
    }
    if (!cover.ok) {
        return false;
    }
    for (const GraphNode * n : { kcat, kmul, knorm, krope }) {
        if (!consumed_inside(context, cover, n->output)) {
            return false;
        }
    }
    if (const GraphNode * rows_view = producer_of(graph, set_rows->inputs[0]);
        rows_view != kcat && !consumed_inside(context, cover, rows_view->output)) {
        return false;
    }
    if (const GraphNode * reshape = producer_of(graph, kcat->inputs[0]);
        reshape != kmul && !consumed_inside(context, cover, reshape->output)) {
        return false;
    }
    out.krope       = krope;
    out.kv          = kv;
    out.knw         = knw;
    out.norm_params = norm_params;
    return true;
}

// ---------------------------------------------------------------------------------------------
bool match_prep(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    // k_b: Q8_0 [192, 512, H]; q_nope: permuted view [192, 1, H] of q [H * 256]
    const Value * w_kb  = value_of(graph, root->inputs[0]);
    const Value * qnope = value_of(graph, root->inputs[1]);
    if (w_kb == nullptr || w_kb->type != GGML_TYPE_Q8_0 || !w_kb->contiguous || w_kb->alias_source.value >= 0 ||
        w_kb->ne[0] != kNope || w_kb->ne[1] != kLora || w_kb->ne[2] < 1 || w_kb->ne[2] > 64 || w_kb->ne[3] != 1) {
        return false;
    }
    const int64_t heads = w_kb->ne[2];
    if (!has_shape(qnope, kNope, 1, heads, 1) || qnope->type != GGML_TYPE_F32 || qnope->nb[0] != 4 ||
        qnope->nb[2] != 256 * 4) {
        return false;
    }
    const Value * q = value_of(graph, qnope->storage_root);
    if (q == nullptr || q->type != GGML_TYPE_F32 || !q->contiguous || q->element_count != heads * 256 ||
        qnope->storage_offset != q->storage_offset || !ready(context, qnope->id)) {
        return false;
    }

    Cover cover;
    cover.compute(context, root);
    const Value * absorbed = value_of(graph, root->output);
    if (!has_shape(absorbed, kLora, 1, heads, 1) || !absorbed->contiguous) {
        return false;
    }
    const GraphNode * perm = only_consumer(graph, root->output);
    if (perm == nullptr || perm->op != GGML_OP_PERMUTE) {
        return false;
    }
    cover.alias(context, perm);
    const GraphNode * qcat = only_consumer(graph, perm->output);
    if (qcat == nullptr || qcat->op != GGML_OP_CONCAT || qcat->inputs.size() != 2 || qcat->inputs[0] != perm->output) {
        return false;
    }
    cover.compute(context, qcat);
    const Value * qcur = value_of(graph, qcat->output);
    if (!has_shape(qcur, kQk, heads, 1, 1) || qcur->type != GGML_TYPE_F32 || !qcur->contiguous ||
        qcur->alias_source.value >= 0) {
        return false;
    }
    // q_pe rope: ROPE(VIEW(q, +192 floats, [64, H] stride 256), positions)
    const GraphNode *  qrope = producer_of(graph, qcat->inputs[1]);
    const RopeParams * qrp   = mla_rope_params(qrope);
    if (qrp == nullptr) {
        return false;
    }
    cover.compute(context, qrope);
    const Value * qpe       = value_of(graph, qrope->inputs[0]);
    const Value * positions = value_of(graph, qrope->inputs[1]);
    if (!has_shape(qpe, kRope, heads, 1, 1) || qpe->type != GGML_TYPE_F32 || qpe->nb[0] != 4 ||
        qpe->nb[1] != 256 * 4 || qpe->storage_root != q->id || qpe->storage_offset != q->storage_offset + kNope * 4 ||
        positions == nullptr || positions->type != GGML_TYPE_I32 || positions->element_count != 1 ||
        !ready(context, positions->id)) {
        return false;
    }
    if (const GraphNode * view = producer_of(graph, qpe->id)) {
        cover.alias(context, view);
    }

    // K side, found through the attention that reads Qcur: its K is a view of the cache that a
    // SET_ROWS (rows = Kcur = concat(rmsnorm(kv[0:512]) * w, rope(kv[512:576]))) writes.
    const GraphNode * fa = find_attention(graph, qcat->output);
    if (fa == nullptr || fa->inputs.size() < 2) {
        return false;
    }
    const Value * kview = value_of(graph, fa->inputs[1]);
    if (kview == nullptr) {
        return false;
    }
    const ValueId     cache_root = kview->storage_root;
    const Value *     cache      = value_of(graph, cache_root);
    const GraphNode * set_rows   = nullptr;
    for (const GraphNode * consumer : graph.index().consumers(cache_root)) {
        if (consumer->op == GGML_OP_SET_ROWS && consumer->inputs.size() == 3 && consumer->inputs[2] == cache_root) {
            if (set_rows != nullptr) {
                return false;
            }
            set_rows = consumer;
        }
    }
    if (set_rows == nullptr || cache == nullptr || cache->type != GGML_TYPE_F16 || !cache->contiguous ||
        cache->ne[0] != kQk || cache->ne[2] != 1 || cache->ne[3] != 1 || cache->ne[1] < 1) {
        return false;
    }
    const Value * row_index = value_of(graph, set_rows->inputs[1]);
    KSide         ks;
    if (!match_k_side(context, cover, set_rows, cache, cache_root, qrope, qrp, ks)) {
        return false;
    }
    if (!cover.ok || row_index == nullptr) {
        return false;
    }
    for (const GraphNode * n : { root, perm, qrope }) {
        if (!consumed_inside(context, cover, n->output)) {
            return false;
        }
    }

    RopeFrequencyTable table;
    if (!build_rope_frequency_table(*qrp, kRope, table)) {
        return false;
    }
    const ValueId freq = add_transient(context, match, "hip.glm_mla.rope_freq", table.data.size());
    match.constant_initializations.push_back({ freq, "hip.glm_mla.rope_freq", 0, table.data });

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kPrepKernel);
    dispatch.kernel.integer_parameters.emplace("heads", heads);
    dispatch.kernel.integer_parameters.emplace("q_head_stride", 256);
    dispatch.kernel.integer_parameters.emplace("eps", float_bits(ks.norm_params->eps));
    dispatch.kernel.integer_parameters.emplace("mscale", float_bits(table.mscale));
    dispatch.kernel.integer_parameters.emplace("cache_rows", cache->ne[1]);
    dispatch.kernel.integer_parameters.emplace("flags", qrp->mode == GGML_ROPE_TYPE_NEOX ? 1 : 0);
    const Value * kv  = ks.kv;
    const Value * knw = ks.knw;
    dispatch.bindings.push_back({ q->id, 0, q->byte_count });
    dispatch.bindings.push_back({ kv->id, 0, kv->byte_count });
    dispatch.bindings.push_back({ w_kb->id, 0, w_kb->byte_count });
    dispatch.bindings.push_back({ knw->id, 0, knw->byte_count });
    dispatch.bindings.push_back({ positions->id, 0, positions->byte_count });
    dispatch.bindings.push_back({ freq, 0, table.data.size() });
    dispatch.bindings.push_back({ row_index->id, 0, row_index->byte_count });
    dispatch.bindings.push_back({ qcur->id, 0, qcur->byte_count });
    dispatch.bindings.push_back({ cache->id, 0, cache->byte_count });
    match.covered_nodes = std::move(cover.nodes);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool launch_prep(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto heads = parameters.find("heads");
    if (heads == parameters.end() || heads->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(heads->second * (kLora / 64) + 1), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}



// ---------------------------------------------------------------------------------------------
bool match_qkv_a(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const Value * y = value_of(graph, root->inputs[1]);
    if (!has_shape(y, 2048, 1, 1, 1) || y->type != GGML_TYPE_F32 || !y->contiguous || !ready(context, y->id)) {
        return false;
    }
    const auto & yc = graph.index().consumers(y->id);
    if (yc.size() != 2) {
        return false;
    }
    const GraphNode * mq = nullptr;
    const GraphNode * mk = nullptr;
    for (const GraphNode * c : yc) {
        if (c->op != GGML_OP_MUL_MAT || c->inputs.size() != 2 || c->inputs[1] != y->id) {
            return false;
        }
        const MulMatParams * mp = op_params_as<MulMatParams>(c->params);
        const Value *        w  = value_of(graph, c->inputs[0]);
        const Value *        o  = value_of(graph, c->output);
        if ((mp != nullptr && mp->hint != 0) || w == nullptr || !w->contiguous || w->alias_source.value >= 0 ||
            w->ne[0] != 2048 || w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] < 8 || w->ne[1] % 8 != 0 ||
            !has_shape(o, w->ne[1], 1, 1, 1) || o->type != GGML_TYPE_F32 || !o->contiguous ||
            o->alias_source.value >= 0) {
            return false;
        }
        if (w->type == GGML_TYPE_Q4_K && w->ne[1] % 16 == 0 && mq == nullptr) {
            mq = c;
        } else if (w->type == GGML_TYPE_Q8_0 && mk == nullptr) {
            mk = c;
        } else {
            return false;
        }
    }
    if (mq == nullptr || mk == nullptr || (root != mq && root != mk)) {
        return false;
    }
    const size_t                      q8_bytes = 2048 / 128 * 144;
    const CommandPlanAlternateValue * alt      = find_alternate_value(graph, context.plan, y->id, GGML_TYPE_Q8_1, q8_bytes);
    if (alt == nullptr) {
        return false;
    }
    Cover cover;
    cover.compute(context, mq);
    cover.compute(context, mk);
    if (!cover.ok) {
        return false;
    }
    const Value * w_qa  = value_of(graph, mq->inputs[0]);
    const Value * w_kva = value_of(graph, mk->inputs[0]);
    const Value * qa    = value_of(graph, mq->output);
    const Value * kva   = value_of(graph, mk->output);
    const int64_t qa_groups = w_qa->ne[1] / 16;
    // optional: qn = MUL(RMS_NORM(qa), w_qn) done by the last workgroup, with its q8_1_x4 copy
    const GraphNode *     qnorm = only_consumer(graph, qa->id);
    const GraphNode *     qmul  = qnorm != nullptr && qnorm->op == GGML_OP_RMS_NORM ? only_consumer(graph, qnorm->output) : nullptr;
    const RmsNormParams * q_np  = qnorm != nullptr ? op_params_as<RmsNormParams>(qnorm->params) : nullptr;
    const Value *         w_qn  = nullptr;
    const Value *         qn    = nullptr;
    if (qmul != nullptr && qmul->op == GGML_OP_MUL && qmul->inputs.size() == 2 && qmul->inputs[0] == qnorm->output &&
        q_np != nullptr && w_qa->ne[1] <= 1024 && w_qa->ne[1] % 128 == 0) {
        const Value * w  = value_of(graph, qmul->inputs[1]);
        const Value * qv = value_of(graph, qmul->output);
        if (has_shape(w, w_qa->ne[1], 1, 1, 1) && w->type == GGML_TYPE_F32 && ready(context, w->id) &&
            has_shape(qv, w_qa->ne[1], 1, 1, 1) && qv->type == GGML_TYPE_F32 && qv->contiguous &&
            qv->alias_source.value < 0) {
            Cover with = cover;
            with.compute(context, qnorm);
            with.compute(context, qmul);
            if (with.ok && consumed_inside(context, with, qa->id) && consumed_inside(context, with, qnorm->output)) {
                cover = std::move(with);
                w_qn  = w;
                qn    = qv;
            }
        }
    }
    const size_t qn8_bytes = static_cast<size_t>(w_qa->ne[1] / 128) * 144;
    ValueId      counter, qn8;
    if (qn != nullptr) {
        qn8 = add_transient(context, match, "hip.glm_mla.qn_q8_1_x4", qn8_bytes);
        Status status;
        if (!match.metadata.append_alternate_value({ qn->id, qn8, GGML_TYPE_Q8_1, qn8_bytes, "hip.glm_mla.qn_q8_1_x4" },
                                                   status)) {
            match.status.append(status);
            return false;
        }
        counter = ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                          static_cast<int32_t>(match.completion_counter_requests.size()));
        match.completion_counter_requests.push_back({ counter, "hip.glm_mla.qkv_a_counter", 1 });
    }
    Dispatch      dispatch;
    dispatch.kernel = make_kernel_specialization(kQkvAKernel);
    dispatch.kernel.integer_parameters.emplace("qa_rows", w_qa->ne[1]);
    dispatch.kernel.integer_parameters.emplace("kv_rows", w_kva->ne[1]);
    dispatch.kernel.integer_parameters.emplace("qa_groups", qa_groups);
    dispatch.kernel.integer_parameters.emplace("eps", qn != nullptr ? float_bits(q_np->eps) : 0);
    dispatch.kernel.integer_parameters.emplace("flags", qn != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("groups", qa_groups + w_kva->ne[1] / 8);
    dispatch.bindings.push_back({ alt->alternate_value, 0, q8_bytes });
    dispatch.bindings.push_back({ w_qa->id, 0, w_qa->byte_count });
    dispatch.bindings.push_back({ w_kva->id, 0, w_kva->byte_count });
    if (qn != nullptr) {  // without flag 1 these four are unread
        dispatch.bindings.push_back({ w_qn->id, 0, w_qn->byte_count });
        dispatch.bindings.push_back({ counter, 0, sizeof(uint32_t) });
    } else {
        dispatch.bindings.push_back({ qa->id, 0, qa->byte_count });
        dispatch.bindings.push_back({ qa->id, 0, qa->byte_count });
    }
    dispatch.bindings.push_back({ qa->id, 0, qa->byte_count });
    dispatch.bindings.push_back({ kva->id, 0, kva->byte_count });
    if (qn != nullptr) {
        dispatch.bindings.push_back({ qn->id, 0, qn->byte_count });
        dispatch.bindings.push_back({ qn8, 0, qn8_bytes });
    } else {
        dispatch.bindings.push_back({ kva->id, 0, kva->byte_count });
        dispatch.bindings.push_back({ kva->id, 0, kva->byte_count });
    }
    match.covered_nodes = std::move(cover.nodes);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool launch_qkv_a(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto groups = parameters.find("groups");
    if (groups == parameters.end() || groups->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(groups->second), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}


// ---------------------------------------------------------------------------------------------
bool match_attn(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    // q, k, v and the mask in src[0..3], no sinks (src[4]): node->inputs drops null sources (hip-node-sources.h)
    if (root == nullptr || root->op != GGML_OP_FLASH_ATTN_EXT || !node_sources_end_at(graph, *root, 4)) {
        return false;
    }
    const FlashAttnExtParams * params = op_params_as<FlashAttnExtParams>(root->params);
    if (params == nullptr || params->max_bias != 0.0f || params->logit_softcap != 0.0f) {
        return false;
    }
    const Value * q    = node_source(graph, *root, 0);
    const Value * k    = node_source(graph, *root, 1);
    const Value * v    = node_source(graph, *root, 2);
    const Value * mask = node_source(graph, *root, 3);
    const Value * out  = value_of(graph, root->output);
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || out == nullptr) {
        return false;
    }
    const int64_t heads     = q->ne[2];
    const int64_t key_count = k->ne[1];
    if (q->type != GGML_TYPE_F32 || q->ne[0] != kQk || q->ne[1] != 1 || q->ne[3] != 1 || heads < 1 ||
        heads > kMaxHeads || q->nb[0] != 4 || q->nb[2] != kQk * 4) {
        return false;
    }
    if (k->type != GGML_TYPE_F16 || k->ne[0] != kQk || k->ne[2] != 1 || k->ne[3] != 1 || key_count < 1 ||
        key_count > (1 << 22) || k->nb[0] != 2 || k->nb[1] < kQk * 2 || k->nb[1] % 16 != 0 ||
        k->storage_offset % 16 != 0) {
        return false;
    }
    if (v->type != GGML_TYPE_F16 || v->ne[0] != kLora || v->ne[1] != key_count || v->ne[2] != 1 || v->ne[3] != 1 ||
        v->nb[1] != k->nb[1] || v->storage_root != k->storage_root || v->storage_offset != k->storage_offset) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || mask->ne[0] < key_count || mask->nb[0] != 2 || mask->ne[2] != 1 ||
        mask->ne[3] != 1) {
        return false;
    }
    if (!has_shape(out, kLora, heads, 1, 1) || out->type != GGML_TYPE_F32 || !out->contiguous ||
        out->alias_source.value >= 0) {
        return false;
    }

    Cover cover;
    cover.compute(context, root);
    // optional attn_v_b chain: PERMUTE -> MUL_MAT(W_vb Q8_0 [512, 256, H]) -> PERMUTE -> CONT
    const Value *     w_vb   = nullptr;
    const Value *     result = out;
    const GraphNode * pa     = only_consumer(graph, root->output);
    const GraphNode * mv     = pa != nullptr && pa->op == GGML_OP_PERMUTE ? only_consumer(graph, pa->output) : nullptr;
    const GraphNode * pb     = mv != nullptr && mv->op == GGML_OP_MUL_MAT && mv->inputs.size() == 2 &&
                               mv->inputs[1] == pa->output ?
                                   only_consumer(graph, mv->output) :
                                   nullptr;
    const GraphNode * ct     = pb != nullptr && pb->op == GGML_OP_PERMUTE ? only_consumer(graph, pb->output) : nullptr;
    if (ct != nullptr && ct->op == GGML_OP_CONT) {
        const Value * w  = value_of(graph, mv->inputs[0]);
        const Value * co = value_of(graph, ct->output);
        if (w != nullptr && w->type == GGML_TYPE_Q8_0 && w->contiguous && w->alias_source.value < 0 &&
            w->ne[0] == kLora && w->ne[1] == kVbRows && w->ne[2] == heads && w->ne[3] == 1 &&
            has_shape(value_of(graph, mv->output), kVbRows, 1, heads, 1) && has_shape(co, kVbRows, heads, 1, 1) &&
            co->type == GGML_TYPE_F32 && co->contiguous && co->alias_source.value < 0) {
            Cover with = cover;
            with.alias(context, pa);
            with.compute(context, mv);
            with.alias(context, pb);
            with.compute(context, ct);
            if (with.ok) {
                cover  = std::move(with);
                w_vb   = w;
                result = co;
            }
        }
    }
    if (!cover.ok) {
        return false;
    }

    const int64_t tiles          = (key_count + kTile - 1) / kTile;
    const int64_t target         = std::min<int64_t>(tiles, kMaxChunks);
    const int64_t tiles_per_chunk = (tiles + target - 1) / target;
    const int64_t chunks         = (tiles + tiles_per_chunk - 1) / tiles_per_chunk;
    const size_t  o_bytes        = static_cast<size_t>(chunks * heads * kLora) * sizeof(float);
    const size_t  ml_bytes       = static_cast<size_t>(chunks * heads * 2) * sizeof(float);
    const ValueId part_o         = add_transient(context, match, "hip.glm_mla.part_o", o_bytes);
    const ValueId part_ml        = add_transient(context, match, "hip.glm_mla.part_ml", ml_bytes);
    const size_t  key_span       = static_cast<size_t>(key_count - 1) * k->nb[1] + kQk * 2;

    Dispatch attn;
    attn.kernel = make_kernel_specialization(kAttnKernel);
    attn.kernel.integer_parameters.emplace("heads", heads);
    attn.kernel.integer_parameters.emplace("key_count", key_count);
    attn.kernel.integer_parameters.emplace("key_stride", static_cast<int64_t>(k->nb[1] / 2));
    attn.kernel.integer_parameters.emplace("tiles_per_chunk", tiles_per_chunk);
    attn.kernel.integer_parameters.emplace("scale", float_bits(params->scale));
    attn.kernel.integer_parameters.emplace("chunks", chunks);
    attn.bindings.push_back({ q->storage_root, q->storage_offset, static_cast<size_t>(heads * kQk * 4) });
    attn.bindings.push_back({ k->storage_root, k->storage_offset, key_span });
    attn.bindings.push_back({ mask->storage_root, mask->storage_offset, static_cast<size_t>(key_count * 2) });
    attn.bindings.push_back({ part_o, 0, o_bytes });
    attn.bindings.push_back({ part_ml, 0, ml_bytes });

    Dispatch combine;
    combine.kernel = make_kernel_specialization(kCombineKernel);
    combine.kernel.integer_parameters.emplace("heads", heads);
    combine.kernel.integer_parameters.emplace("chunks", chunks);
    combine.kernel.integer_parameters.emplace("flags", w_vb != nullptr ? 1 : 0);
    combine.bindings.push_back({ part_o, 0, o_bytes });
    combine.bindings.push_back({ part_ml, 0, ml_bytes });
    if (w_vb != nullptr) {
        combine.bindings.push_back({ w_vb->id, 0, w_vb->byte_count });
    } else {
        combine.bindings.push_back({ part_o, 0, o_bytes });  // unread without flag 1
    }
    combine.bindings.push_back({ result->id, 0, result->byte_count });

    match.covered_nodes = std::move(cover.nodes);
    match.dispatches.push_back(std::move(attn));
    match.dispatches.push_back(std::move(combine));
    return true;
}

bool launch_attn(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto chunks = parameters.find("chunks");
    if (chunks == parameters.end() || chunks->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(chunks->second), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool launch_combine(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto heads = parameters.find("heads");
    const auto flags = parameters.find("flags");
    if (heads == parameters.end() || flags == parameters.end() || heads->second <= 0) {
        return false;
    }
    const int64_t groups     = (flags->second & 1) != 0 ? kVbRows / 32 : 1;
    geometry.workgroup_count = { static_cast<uint32_t>(heads->second * groups), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

}  // namespace

void register_hip_glm_mla_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("glm_mla_decode")) {
        return;
    }
    register_checked_hip_kernel({
        "glm_mla_prep_f32",
        "glm_mla_decode",
        { { "q", ResourceAccess::Read },
          { "kv", ResourceAccess::Read },
          { "w_kb", ResourceAccess::Read },
          { "kv_norm", ResourceAccess::Read },
          { "positions", ResourceAccess::Read },
          { "freq", ResourceAccess::Read },
          { "row_index", ResourceAccess::Read },
          { "qcur", ResourceAccess::Write },
          { "cache", ResourceAccess::ReadWrite } },
        { "heads", "q_head_stride", "eps", "mscale", "cache_rows", "flags" },
        { "heads" },
        launch_prep,
    });
    register_checked_hip_kernel({
        "glm_mla_attn_partial_f32",
        "glm_mla_decode",
        { { "qcur", ResourceAccess::Read },
          { "key", ResourceAccess::Read },
          { "mask", ResourceAccess::Read },
          { "part_o", ResourceAccess::Write },
          { "part_ml", ResourceAccess::Write } },
        { "heads", "key_count", "key_stride", "tiles_per_chunk", "scale" },
        { "chunks" },
        launch_attn,
    });
    register_checked_hip_kernel({
        "glm_mla_vb_combine_f32",
        "glm_mla_decode",
        { { "part_o", ResourceAccess::Read },
          { "part_ml", ResourceAccess::Read },
          { "w_vb", ResourceAccess::Read },
          { "out", ResourceAccess::Write } },
        { "heads", "chunks", "flags" },
        { "heads", "flags" },
        launch_combine,
    });
    register_checked_hip_kernel({
        "glm_mla_qkv_a_q8",
        "glm_mla_decode",
        { { "act_q8", ResourceAccess::Read },
          { "w_qa", ResourceAccess::Read },
          { "w_kva", ResourceAccess::Read },
          { "w_qn", ResourceAccess::Read },
          { "counter", ResourceAccess::ReadWrite },
          { "qa", ResourceAccess::ReadWrite },
          { "kva", ResourceAccess::Write },
          { "qn", ResourceAccess::Write },
          { "qn_q8", ResourceAccess::Write } },
        { "qa_rows", "kv_rows", "qa_groups", "eps", "flags" },
        { "groups" },
        launch_qkv_a,
    });
    registry.add({ "hip.glm_mla.qkv_a", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 690, DispatchSource::Common,
                   match_qkv_a });
    registry.add({ "hip.glm_mla.prep", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 700, DispatchSource::Common,
                   match_prep });
    registry.add({ "hip.glm_mla.attn", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 700,
                   DispatchSource::Common, match_attn });
}

}  // namespace ggml::hrx
