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

// hip.zaya_cca: ZAYA1's CCA after the projections, one token of one sequence, as one dispatch
// (kernels/zaya_cca_decode.hip): the 2-tap depthwise conv and its state update, the grouped
// conv, the Q/K mean mixing, the per-head RMS norms and key scale, RoPE on Q and K, and the K
// cache row. Matched from CONCAT(Qraw, Kraw); the conv and Q/K norm subgraphs are the ones the
// Loom matchers zaya.cca_conv.decode_f32 and zaya.cca_qk_norm.decode_f32 take (same walks), then
//   Qcur = ROPE(q_norm, pos)                       written f32
//   K    = ROPE(k_norm * k_scale, pos) -> VIEW -> SET_ROWS(K cache, row)
// GGML_HRX_DISABLE_DISPATCH=hip.zaya_cca turns it off (the Loom matchers then take over).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "dispatch_registration/common/dispatch-rope-utils.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"
#include "zaya-decode-dispatches.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kCcaKernel = "zaya_cca_decode_f32";

bool decline(const char * why) {
    static const bool trace = std::getenv("GGML_HRX_ZAYA_DECODE_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "hip.zaya_cca: no match: %s\n", why);
    }
    return false;
}

constexpr int64_t kGroupSize = 128;

struct ConvWalk {
    const Graph &                  graph;
    std::vector<const GraphNode *> nodes;

    const Value * value(ValueId id) const { return common_graph_value(graph, id); }

    // The only consumer of |id|, when there is exactly one.
    const GraphNode * only_consumer(ValueId id) const {
        const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
        return consumers.size() == 1 ? consumers.front() : nullptr;
    }

    // Follow single-consumer layout aliases (reshape/view/permute) from |id|; returns the last value.
    ValueId skip_aliases(ValueId id) {
        for (;;) {
            const GraphNode * next = only_consumer(id);
            if (next == nullptr || !is_layout_alias_node(graph, *next)) {
                return id;
            }
            nodes.push_back(next);
            id = next->output;
        }
    }

    // |id|'s only consumer, which must be |op| with |id| as input |slot|.
    const GraphNode * expect(ValueId id, ggml_op op, size_t slot) {
        const GraphNode * next = only_consumer(id);
        if (next == nullptr || next->op != op || next->inputs.size() <= slot || next->inputs[slot] != id) {
            return nullptr;
        }
        nodes.push_back(next);
        return next;
    }
};

bool is_f32(const Value * v, int64_t ne0, int64_t ne1) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->ne[0] == ne0 && v->ne[1] == ne1 &&
           v->ne[2] == 1 && v->ne[3] == 1;
}

// One tap: QK_dw -> VIEW -> PERMUTE -> CONT -> RESHAPE -> MUL_MAT(W view, .). Returns the MUL_MAT
// and its weight view, and the step the view reads (its byte offset over QK_dw's row stride).
const GraphNode * match_tap(ConvWalk & walk, const GraphNode * view, const Value & qk_dw, int64_t channels,
                            int64_t & step, const Value *& weight_view) {
    const Value * v = walk.value(view->output);
    if (v == nullptr || !is_layout_alias_node(walk.graph, *view) || v->ne[0] != kGroupSize ||
        v->ne[1] != channels / kGroupSize || v->storage_offset < qk_dw.storage_offset ||
        (v->storage_offset - qk_dw.storage_offset) % qk_dw.nb[1] != 0) {
        return nullptr;
    }
    step = static_cast<int64_t>((v->storage_offset - qk_dw.storage_offset) / qk_dw.nb[1]);
    walk.nodes.push_back(view);
    const GraphNode * permute = walk.expect(view->output, GGML_OP_PERMUTE, 0);
    const GraphNode * cont    = permute != nullptr ? walk.expect(permute->output, GGML_OP_CONT, 0) : nullptr;
    if (cont == nullptr) {
        return nullptr;
    }
    const ValueId     x   = walk.skip_aliases(cont->output);
    const GraphNode * mul = walk.expect(x, GGML_OP_MUL_MAT, 1);
    if (mul == nullptr) {
        return nullptr;
    }
    weight_view = walk.value(mul->inputs[0]);
    return mul;
}


struct ConvOut {
    std::vector<const GraphNode *> nodes;
    const Value * q = nullptr, * k = nullptr, * state = nullptr, * dw = nullptr, * dw_bias = nullptr;
    const Value * weight = nullptr, * grp_bias = nullptr, * output = nullptr, * new_state = nullptr;
    int64_t       channels = 0;
};

bool conv_part(const Graph & graph, const GraphNode * root, ConvOut & out) {
    if (root->inputs.size() != 2) {
        return false;
    }
    ConvWalk      walk{ graph, { root } };
    const Value * q  = walk.value(root->inputs[0]);
    const Value * k  = walk.value(root->inputs[1]);
    const Value * qk = walk.value(root->output);
    if (q == nullptr || k == nullptr || !is_f32(q, q->ne[0], 1) || !is_f32(k, k->ne[0], 1)) {
        return false;
    }
    const int64_t channels = q->ne[0] + k->ne[0];
    if (!is_f32(qk, channels, 1) || channels % kGroupSize != 0 || channels < kGroupSize || channels > 8192) {
        return false;
    }

    // conv_input = CONCAT(conv_state, QKraw reshaped to [1, C]): [3, C].
    const ValueId     qk_col = walk.skip_aliases(root->output);
    const GraphNode * cat    = walk.expect(qk_col, GGML_OP_CONCAT, 1);
    if (cat == nullptr) {
        return false;
    }
    const Value * state = walk.value(cat->inputs[0]);
    const Value * input = walk.value(cat->output);
    if (state == nullptr || state->type != GGML_TYPE_F32 || !state->contiguous || state->ne[0] != 2 ||
        state->ne[1] != channels || state->element_count != 2 * channels || input == nullptr ||
        input->ne[0] != 3 || input->ne[1] != channels || input->ne[2] != 1 || input->ne[3] != 1) {
        return false;
    }

    // Its two consumers: the state-update view and the depthwise conv.
    const std::vector<const GraphNode *> & input_users = graph.index().consumers(cat->output);
    if (input_users.size() != 2) {
        return false;
    }
    const GraphNode * state_view = nullptr;
    const GraphNode * conv       = nullptr;
    for (const GraphNode * user : input_users) {
        if (user->op == GGML_OP_SSM_CONV && user->inputs.size() == 2 && user->inputs[0] == cat->output) {
            conv = user;
        } else if (is_layout_alias_node(graph, *user)) {
            state_view = user;
        }
    }
    if (conv == nullptr || state_view == nullptr) {
        return false;
    }

    // State update: VIEW (steps 1..2) -> CONT -> RESHAPE -> CPY into the cache.
    const Value * last_states = walk.value(state_view->output);
    if (last_states == nullptr || last_states->ne[0] != 2 || last_states->ne[1] != channels ||
        last_states->storage_offset != input->storage_offset + input->nb[0]) {
        return false;
    }
    walk.nodes.push_back(state_view);
    const GraphNode * state_cont = walk.expect(state_view->output, GGML_OP_CONT, 0);
    if (state_cont == nullptr) {
        return false;
    }
    const GraphNode * state_copy = walk.expect(walk.skip_aliases(state_cont->output), GGML_OP_CPY, 0);
    const Value *     new_state  = state_copy != nullptr ? walk.value(state_copy->output) : nullptr;
    if (new_state == nullptr || new_state->type != GGML_TYPE_F32 || !new_state->contiguous ||
        new_state->element_count != 2 * channels) {
        return false;
    }

    // Depthwise conv + bias.
    walk.nodes.push_back(conv);
    const Value *     dw       = walk.value(conv->inputs[1]);
    const GraphNode * dw_add   = walk.expect(conv->output, GGML_OP_ADD, 0);
    if (dw == nullptr || dw->type != GGML_TYPE_F32 || !dw->contiguous || dw->ne[0] != 2 || dw->ne[1] != channels ||
        dw_add == nullptr || !common_binary_node_is_add(*dw_add)) {
        return false;
    }
    const Value * dw_bias = walk.value(dw_add->inputs[1]);
    const Value * qk_dw   = walk.value(dw_add->output);
    if (dw_bias == nullptr || dw_bias->type != GGML_TYPE_F32 || !dw_bias->contiguous ||
        dw_bias->element_count != channels || !is_f32(qk_dw, channels, 2)) {
        return false;
    }

    // Two taps, one per step, each into one grouped matmul.
    const std::vector<const GraphNode *> & tap_views = graph.index().consumers(dw_add->output);
    if (tap_views.size() != 2) {
        return false;
    }
    const GraphNode * tap_mul[2]    = { nullptr, nullptr };
    const Value *     tap_weight[2] = { nullptr, nullptr };
    for (const GraphNode * view : tap_views) {
        int64_t           step        = -1;
        const Value *     weight_view = nullptr;
        const GraphNode * mul         = match_tap(walk, view, *qk_dw, channels, step, weight_view);
        if (mul == nullptr || step < 0 || step > 1 || tap_mul[step] != nullptr) {
            return false;
        }
        tap_mul[step]    = mul;
        tap_weight[step] = weight_view;
    }

    // Both weight views are slices of one F16 [128, C, 2] tensor: tap t at t * nb[2].
    const Value * weight = tap_weight[0] != nullptr ? walk.value(tap_weight[0]->storage_root) : nullptr;
    if (weight == nullptr || tap_weight[1] == nullptr || weight->type != GGML_TYPE_F16 || !weight->contiguous ||
        weight->ne[0] != kGroupSize || weight->ne[1] != channels || weight->ne[2] != 2 || weight->ne[3] != 1 ||
        tap_weight[1]->storage_root != tap_weight[0]->storage_root ||
        tap_weight[0]->storage_offset != weight->storage_offset ||
        tap_weight[1]->storage_offset != weight->storage_offset + weight->nb[2] ||
        tap_weight[0]->ne[0] != kGroupSize || tap_weight[0]->ne[1] != kGroupSize ||
        tap_weight[0]->ne[2] != channels / kGroupSize) {
        return false;
    }

    // ADD(tap 0, tap 1) -> RESHAPE -> PERMUTE -> CONT -> RESHAPE -> ADD(grp bias).
    const GraphNode * sum = walk.only_consumer(tap_mul[0]->output);
    if (sum == nullptr || !common_binary_node_is_add(*sum) || sum->inputs[0] != tap_mul[0]->output ||
        sum->inputs[1] != tap_mul[1]->output || walk.only_consumer(tap_mul[1]->output) != sum) {
        return false;
    }
    walk.nodes.push_back(sum);
    const ValueId     sum_view = walk.skip_aliases(sum->output);
    const GraphNode * sum_cont = walk.expect(sum_view, GGML_OP_CONT, 0);
    if (sum_cont == nullptr) {
        return false;
    }
    const GraphNode * bias_add = walk.expect(walk.skip_aliases(sum_cont->output), GGML_OP_ADD, 0);
    if (bias_add == nullptr || !common_binary_node_is_add(*bias_add)) {
        return false;
    }
    const Value * grp_bias = walk.value(bias_add->inputs[1]);
    const Value * output   = walk.value(bias_add->output);
    if (grp_bias == nullptr || grp_bias->type != GGML_TYPE_F32 || !grp_bias->contiguous ||
        grp_bias->element_count != channels || !is_f32(output, channels, 1) || output->alias_source.value >= 0) {
        return false;
    }

    out.nodes     = walk.nodes;
    out.q         = q;
    out.k         = k;
    out.state     = state;
    out.dw        = dw;
    out.dw_bias   = dw_bias;
    out.weight    = weight;
    out.grp_bias  = grp_bias;
    out.output    = output;
    out.new_state = new_state;
    out.channels  = channels;
    return true;
}

struct Chain {
    const Graph &                  graph;
    std::vector<const GraphNode *> nodes;

    const Value * value(ValueId id) const { return common_graph_value(graph, id); }

    const GraphNode * only_consumer(ValueId id) const {
        const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
        return consumers.size() == 1 ? consumers.front() : nullptr;
    }

    // Forward through single-consumer layout aliases.
    ValueId skip_aliases(ValueId id) {
        for (;;) {
            const GraphNode * next = only_consumer(id);
            if (next == nullptr || !is_layout_alias_node(graph, *next)) {
                return id;
            }
            nodes.push_back(next);
            id = next->output;
        }
    }

    // Backward through layout aliases to the value they view.
    ValueId source(ValueId id) {
        for (;;) {
            const GraphNode * producer = graph.index().producer(id);
            if (producer == nullptr || !is_layout_alias_node(graph, *producer)) {
                return id;
            }
            nodes.push_back(producer);
            id = producer->inputs[0];
        }
    }

    // The non-alias producer of |id| (after skipping aliases), which must be |op| and consumed only
    // along this chain.
    const GraphNode * producer(ValueId id, ggml_op op) {
        const ValueId     base = source(id);
        const GraphNode * p    = graph.index().producer(base);
        if (p == nullptr || p->op != op || only_consumer(base) == nullptr) {
            return nullptr;
        }
        nodes.push_back(p);
        return p;
    }
};

bool scale_is(const GraphNode * node, float value) {
    const ScaleParams * params = node != nullptr ? op_params_as<ScaleParams>(node->params) : nullptr;
    return params != nullptr && params->bias == 0.0f && std::fabs(params->scale - value) <= 1e-7f * std::fabs(value);
}

bool is_rows(const Value * v, int64_t ne0, int64_t ne1) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->ne[0] == ne0 && v->ne[1] == ne1 &&
           v->ne[2] == 1 && v->ne[3] == 1;
}

// |add| = ADD(conv slice, SCALE(mean, 0.5)); returns the SCALE's input (the mean's sum).
const GraphNode * mean_sum(Chain & chain, const GraphNode * add, ValueId conv_slice) {
    if (add == nullptr || !common_binary_node_is_add(*add) || add->inputs[0] != conv_slice) {
        return nullptr;
    }
    const GraphNode * half = chain.producer(add->inputs[1], GGML_OP_SCALE);
    if (!scale_is(half, 0.5f)) {
        return nullptr;
    }
    const GraphNode * sum = chain.producer(half->inputs[0], GGML_OP_ADD);
    return sum != nullptr && common_binary_node_is_add(*sum) ? sum : nullptr;
}


struct QkOut {
    std::vector<const GraphNode *> nodes;
    const GraphNode * norm_q = nullptr, * mul_k = nullptr;
    const Value * qraw = nullptr, * kraw = nullptr, * scale = nullptr;
    float         eps = 0.0f;
    int64_t       head_dim = 0, n_head = 0, n_head_kv = 0;
};

bool qk_part(const Graph & graph, const GraphNode * root, QkOut & out) {
    if (root->op != GGML_OP_CONT || root->inputs.size() != 1) {
        return false;
    }
    Chain chain{ graph, { root } };

    // The convolution output C and its two slices: query [0, q_size), key [q_size, q_size + k_size).
    const GraphNode * q_slice = graph.index().producer(root->inputs[0]);
    if (q_slice == nullptr || !is_layout_alias_node(graph, *q_slice)) {
        return false;
    }
    const ValueId conv_id = q_slice->inputs[0];
    const Value * conv    = chain.value(conv_id);
    const Value * q_view  = chain.value(root->inputs[0]);
    if (conv == nullptr || q_view == nullptr || conv->type != GGML_TYPE_F32 || !conv->contiguous ||
        conv->ne[1] != 1 || conv->ne[2] != 1 || conv->ne[3] != 1 || q_view->storage_offset != conv->storage_offset) {
        return false;
    }
    const std::vector<const GraphNode *> & slices = graph.index().consumers(conv_id);
    if (slices.size() != 2) {
        return false;
    }
    const GraphNode * k_slice = slices[0] == q_slice ? slices[1] : slices[0];
    const Value *     k_view  = chain.value(k_slice->output);
    if (!is_layout_alias_node(graph, *k_slice) || k_view == nullptr ||
        k_view->storage_offset != conv->storage_offset + q_view->byte_count ||
        q_view->element_count + k_view->element_count != conv->element_count) {
        return false;
    }

    // Query side: CONT -> reshape [D, n_head] -> ADD(., mean) -> RMS_NORM.
    const ValueId     cq     = chain.skip_aliases(root->output);
    const Value *     cq_val = chain.value(cq);
    const GraphNode * add_q  = chain.only_consumer(cq);
    if (cq_val == nullptr || cq_val->ne[2] != 1 || cq_val->ne[3] != 1 || add_q == nullptr) {
        return false;
    }
    const int64_t head_dim = cq_val->ne[0];
    const int64_t n_head   = cq_val->ne[1];
    chain.nodes.push_back(add_q);
    const GraphNode * q_sum = mean_sum(chain, add_q, cq);
    const GraphNode * norm_q = chain.only_consumer(add_q->output);
    if (q_sum == nullptr || norm_q == nullptr || norm_q->op != GGML_OP_RMS_NORM) {
        return false;
    }
    chain.nodes.push_back(norm_q);
    // Qpre + reshape(REPEAT(Kpre)).
    const ValueId     qraw_id  = chain.source(q_sum->inputs[0]);
    const GraphNode * repeat   = chain.producer(q_sum->inputs[1], GGML_OP_REPEAT);
    const ValueId     kraw_id  = repeat != nullptr ? chain.source(repeat->inputs[0]) : ValueId{};
    const Value *     qraw     = chain.value(qraw_id);
    const Value *     kraw     = chain.value(kraw_id);
    if (repeat == nullptr || !is_rows(qraw, head_dim * n_head, 1) || kraw == nullptr || kraw->ne[0] % head_dim != 0 ||
        !is_rows(kraw, kraw->ne[0], 1)) {
        return false;
    }
    const int64_t n_head_kv = kraw->ne[0] / head_dim;
    if (n_head_kv < 1 || n_head % n_head_kv != 0 || k_view->element_count != kraw->ne[0]) {
        return false;
    }
    const int64_t gqa = n_head / n_head_kv;

    // Key side: slice -> CONT -> reshape [D, n_head_kv] -> ADD(., mean) -> RMS_NORM -> MUL(k_scale).
    chain.nodes.push_back(k_slice);
    const GraphNode * cont_k = chain.only_consumer(k_slice->output);
    if (cont_k == nullptr || cont_k->op != GGML_OP_CONT) {
        return false;
    }
    chain.nodes.push_back(cont_k);
    const ValueId     ck    = chain.skip_aliases(cont_k->output);
    const GraphNode * add_k = chain.only_consumer(ck);
    if (add_k == nullptr) {
        return false;
    }
    chain.nodes.push_back(add_k);
    const GraphNode * k_sum  = mean_sum(chain, add_k, ck);
    const GraphNode * norm_k = chain.only_consumer(add_k->output);
    const GraphNode * mul_k  = norm_k != nullptr ? chain.only_consumer(norm_k->output) : nullptr;
    if (k_sum == nullptr || norm_k == nullptr || norm_k->op != GGML_OP_RMS_NORM || mul_k == nullptr ||
        !common_binary_node_is_mul(*mul_k) || mul_k->inputs[0] != norm_k->output ||
        chain.source(k_sum->inputs[1]) != kraw_id) {
        return false;
    }
    chain.nodes.push_back(norm_k);
    chain.nodes.push_back(mul_k);
    // SCALE(SUM_ROWS(CONT(PERMUTE(reshape(Qpre)))), 1/gqa).
    const GraphNode * inv_gqa  = chain.producer(k_sum->inputs[0], GGML_OP_SCALE);
    const GraphNode * sum_rows = inv_gqa != nullptr ? chain.producer(inv_gqa->inputs[0], GGML_OP_SUM_ROWS) : nullptr;
    const GraphNode * cont_q   = sum_rows != nullptr ? chain.producer(sum_rows->inputs[0], GGML_OP_CONT) : nullptr;
    if (!scale_is(inv_gqa, 1.0f / static_cast<float>(gqa)) || cont_q == nullptr ||
        chain.source(cont_q->inputs[0]) != qraw_id) {
        return false;
    }

    const RmsNormParams * eps_q = op_params_as<RmsNormParams>(norm_q->params);
    const RmsNormParams * eps_k = op_params_as<RmsNormParams>(norm_k->params);
    const Value *         scale = chain.value(chain.source(mul_k->inputs[1]));
    const Value *         q_out = chain.value(norm_q->output);
    const Value *         k_out = chain.value(mul_k->output);
    if (eps_q == nullptr || eps_k == nullptr || eps_q->eps != eps_k->eps || scale == nullptr ||
        scale->type != GGML_TYPE_F32 || !scale->contiguous || scale->element_count != n_head_kv ||
        q_out == nullptr || k_out == nullptr || q_out->element_count != head_dim * n_head ||
        k_out->element_count != head_dim * n_head_kv || !q_out->contiguous || !k_out->contiguous ||
        q_out->alias_source.value >= 0 || k_out->alias_source.value >= 0 || head_dim % 64 != 0 || head_dim > 256 ||
        n_head > 128 || n_head_kv > 128) {
        return false;
    }

    out.nodes     = chain.nodes;
    out.norm_q    = norm_q;
    out.mul_k     = mul_k;
    out.qraw      = qraw;
    out.kraw      = kraw;
    out.scale     = scale;
    out.eps       = eps_q->eps;
    out.head_dim  = head_dim;
    out.n_head    = n_head;
    out.n_head_kv = n_head_kv;
    return true;
}

const GraphNode * sole_consumer(const Graph & graph, ValueId id) {
    const auto & c = graph.index().consumers(id);
    return c.size() == 1 ? c.front() : nullptr;
}

bool rope_ok(const Graph & graph, const GraphNode * rope, ValueId input, const Value *& pos, const RopeParams *& params) {
    if (rope == nullptr || rope->op != GGML_OP_ROPE || rope->inputs.size() < 2 || rope->inputs[0] != input) {
        return false;
    }
    if (rope->inputs.size() > 2 && rope->inputs[2].value >= 0 && common_graph_value(graph, rope->inputs[2]) != nullptr) {
        return false;  // frequency factors
    }
    pos    = common_graph_value(graph, rope->inputs[1]);
    params = op_params_as<RopeParams>(rope->params);
    return pos != nullptr && pos->type == GGML_TYPE_I32 && pos->element_count == 1 && params != nullptr &&
           (params->mode == GGML_ROPE_TYPE_NEOX || params->mode == GGML_ROPE_TYPE_NORMAL) && params->n_dims >= 2 &&
           params->n_dims <= 128 && params->n_dims % 2 == 0 && params->ext_factor == 0.0f &&
           std::isfinite(params->freq_base) && params->freq_base > 0.0f && params->freq_scale > 0.0f;
}

bool same_rope(const RopeParams & a, const RopeParams & b) {
    return a.n_dims == b.n_dims && a.mode == b.mode && a.freq_base == b.freq_base && a.freq_scale == b.freq_scale &&
           a.attn_factor == b.attn_factor && a.ext_factor == b.ext_factor;
}

bool launch_cca(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto heads = parameters.find("head_total");
    if (heads == parameters.end() || heads->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(heads->second), 1, 1 };
    geometry.workgroup_size  = { 512, 1, 1 };
    return true;
}

bool match_cca(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (context.root_node == nullptr || !graph.has_index() || context.root_node->op != GGML_OP_CONCAT) {
        return false;
    }
    ConvOut cv;
    if (!conv_part(graph, context.root_node, cv)) {
        return false;
    }
    // the query slice's CONT roots the Q/K norm walk
    const GraphNode * qroot = nullptr;
    for (const GraphNode * view : graph.index().consumers(cv.output->id)) {
        const Value * vv = view != nullptr ? common_graph_value(graph, view->output) : nullptr;
        if (vv != nullptr && is_layout_alias_node(graph, *view) && vv->storage_offset == cv.output->storage_offset) {
            const GraphNode * c = sole_consumer(graph, view->output);
            if (c != nullptr && c->op == GGML_OP_CONT) {
                qroot = c;
            }
        }
    }
    QkOut qk;
    if (qroot == nullptr || !qk_part(graph, qroot, qk)) {
        return decline("q/k norm walk");
    }
    if (qk.head_dim != 128 || qk.qraw->id != cv.q->id || qk.kraw->id != cv.k->id ||
        cv.channels != (qk.n_head + qk.n_head_kv) * 128 || qk.n_head % qk.n_head_kv != 0) {
        return decline("q/k shapes");
    }
    // RoPE Q (written) and K -> VIEW -> SET_ROWS into the K cache
    const GraphNode *  rope_q = sole_consumer(graph, qk.norm_q->output);
    const GraphNode *  rope_k = sole_consumer(graph, qk.mul_k->output);
    const Value *      pos_q = nullptr, * pos_k = nullptr;
    const RopeParams * pq = nullptr, * pk = nullptr;
    if (!rope_ok(graph, rope_q, qk.norm_q->output, pos_q, pq) || !rope_ok(graph, rope_k, qk.mul_k->output, pos_k, pk) ||
        pos_q->id != pos_k->id || !same_rope(*pq, *pk)) {
        return decline("rope");
    }
    const Value * q_out = common_graph_value(graph, rope_q->output);
    if (q_out == nullptr || q_out->type != GGML_TYPE_F32 || !q_out->contiguous ||
        q_out->element_count != qk.n_head * 128 || q_out->alias_source.value >= 0) {
        return decline("q out");
    }
    const GraphNode * kview = sole_consumer(graph, rope_k->output);
    const GraphNode * kset  = kview != nullptr && is_layout_alias_node(graph, *kview) ?
                                  sole_consumer(graph, kview->output) : nullptr;
    if (kset == nullptr || kset->op != GGML_OP_SET_ROWS || kset->inputs.size() != 3 || kset->inputs[0] != kview->output) {
        return decline("k set_rows");
    }
    const Value * k_idx   = common_graph_value(graph, kset->inputs[1]);
    const Value * k_cache = common_graph_value(graph, kset->output);
    const Value * k_rows  = common_graph_value(graph, kset->inputs[0]);
    if (k_idx == nullptr || k_idx->type != GGML_TYPE_I64 || k_idx->element_count != 1 || k_cache == nullptr ||
        k_cache->type != GGML_TYPE_F16 || !k_cache->contiguous || k_cache->ne[0] != qk.n_head_kv * 128 ||
        k_rows == nullptr || k_rows->element_count != qk.n_head_kv * 128) {
        return decline("k cache");
    }
    std::vector<const GraphNode *> nodes = cv.nodes;
    nodes.insert(nodes.end(), qk.nodes.begin(), qk.nodes.end());
    for (const GraphNode * n : { rope_q, rope_k, kview, kset }) {
        nodes.push_back(n);
    }
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return decline("covered");
        }
    }
    RopeFrequencyTable table;
    if (!build_rope_frequency_table(*pq, pq->n_dims, table)) {
        match.covered_nodes.clear();
        return decline("rope table");
    }
    const float theta_scale = std::pow(pq->freq_base, -2.0f / static_cast<float>(pq->n_dims));
    const auto  bits = [](float f) {
        uint32_t b = 0;
        std::memcpy(&b, &f, sizeof(b));
        return static_cast<int64_t>(b);
    };
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kCcaKernel));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("n_head", qk.n_head);
    p.emplace("n_kv", qk.n_head_kv);
    p.emplace("n_dims", pq->n_dims);
    p.emplace("mode", pq->mode == GGML_ROPE_TYPE_NEOX ? 2 : 0);
    p.emplace("k_row", k_cache->ne[0]);
    p.emplace("theta_scale_bits", bits(theta_scale));
    p.emplace("freq_scale_bits", bits(pq->freq_scale));
    p.emplace("mscale_bits", bits(table.mscale));
    p.emplace("eps_bits", bits(qk.eps));
    p.emplace("head_total", qk.n_head + qk.n_head_kv);
    const auto source = [](const Value * v) {
        return DispatchBinding{ v->storage_root, v->storage_offset, v->byte_count };
    };
    dispatch.bindings.push_back(source(cv.q));
    dispatch.bindings.push_back(source(cv.k));
    dispatch.bindings.push_back(source(cv.state));
    dispatch.bindings.push_back(source(cv.dw));
    dispatch.bindings.push_back(source(cv.dw_bias));
    dispatch.bindings.push_back({ cv.weight->storage_root, cv.weight->storage_offset, cv.weight->byte_count });
    dispatch.bindings.push_back(source(cv.grp_bias));
    dispatch.bindings.push_back(source(qk.scale));
    dispatch.bindings.push_back({ pos_q->id, 0, pos_q->byte_count });
    dispatch.bindings.push_back({ k_idx->id, 0, k_idx->byte_count });
    dispatch.bindings.push_back({ cv.new_state->id, 0, cv.new_state->byte_count });
    dispatch.bindings.push_back({ q_out->id, 0, q_out->byte_count });
    dispatch.bindings.push_back({ k_cache->id, 0, k_cache->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_zaya_cca_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("zaya_cca_decode")) {
        return;
    }
    register_hip_kernel({ kCcaKernel,
                          "zaya_cca_decode",
                          { { "qraw", ResourceAccess::Read },
                            { "kraw", ResourceAccess::Read },
                            { "state", ResourceAccess::Read },
                            { "dw", ResourceAccess::Read },
                            { "dw_bias", ResourceAccess::Read },
                            { "weight", ResourceAccess::Read },
                            { "grp_bias", ResourceAccess::Read },
                            { "k_scale", ResourceAccess::Read },
                            { "positions", ResourceAccess::Read },
                            { "k_index", ResourceAccess::Read },
                            { "new_state", ResourceAccess::Write },
                            { "q_out", ResourceAccess::Write },
                            { "k_cache", ResourceAccess::Write } },
                          { "n_head", "n_kv", "n_dims", "mode", "k_row", "theta_scale_bits", "freq_scale_bits",
                            "mscale_bits", "eps_bits" },
                          { "head_total" },
                          launch_cca });
    // Above zaya.cca_conv.decode_f32 (500) and the HIP prompt kernel (490), which declines T = 1.
    registry.add({ "hip.zaya_cca", GGML_OP_CONCAT, DispatchMatchKind::Fused, 600, DispatchSource::Common, match_cca });
}

}  // namespace ggml::hrx
