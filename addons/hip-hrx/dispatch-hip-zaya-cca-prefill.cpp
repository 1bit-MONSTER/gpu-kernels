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

// ZAYA's CCA from the raw q/k projections to Qcur_pre_rope / Kcur_pre_rope at prompt shapes, as
// one HIP dispatch (kernels/zaya_cca_prefill_qk_f32.hip). Matched from the Q/K concat and
// following the graph of src/models/zaya.cpp:
//
//   QKraw = CONCAT(Qraw, Kraw) -> reshape -> TRANSPOSE -> CONT -> conv_input = CONCAT(state, .)   [T+2, C, S]
//   conv_input -> VIEW (last 2 steps) -> CONT -> RESHAPE -> CPY into the conv-state cache
//   conv_input -> SSM_CONV(dw) -> ADD(dw bias) = QK_dw                                            [C, T+1, S]
//   per tap t: QK_dw -> VIEW(step t) -> PERMUTE -> CONT -> RESHAPE -> MUL_MAT(W_t, .)
//   ADD(tap 0, tap 1) -> RESHAPE -> PERMUTE -> CONT -> RESHAPE -> ADD(grp bias) = QK_grp          [C, N]
//   Q: VIEW -> CONT -> RESHAPE -> ADD(qk_mean_q) -> RMS_NORM                         = Qcur_pre_rope
//   K: VIEW -> CONT -> RESHAPE -> ADD(qk_mean_k) -> RMS_NORM -> MUL(k_scale)         = Kcur_pre_rope
//   qk_mean_q = SCALE_0.5(ADD(Qraw, REPEAT(Kraw)))
//   qk_mean_k = SCALE_0.5(ADD(SCALE_1/gqa(SUM_ROWS(CONT(PERMUTE(Qraw)))), Kraw))
//
// Every covered node's result must stay inside the dispatch except the two outputs and the cache
// write. Decode (T = 1, S = 1) keeps zaya.cca_conv.decode_f32 (priority 500 > 490).

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <unordered_set>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kZayaCcaPrefillKernel = hip_kernel_ref("zaya_cca_prefill_qk_f32");
constexpr int64_t          kHead                 = 128;
constexpr int64_t          kTile                 = 16;  // ZAYA_CCA_PREFILL_TILE in the kernel

bool trace_enabled() {
    static const bool on = std::getenv("GGML_HRX_ZAYA_CCA_TRACE") != nullptr;
    return on;
}

#define REJECT(why)                                                       \
    do {                                                                  \
        if (trace_enabled()) {                                            \
            fprintf(stderr, "hip.zaya_cca_prefill: reject %s\n", (why)); \
        }                                                                 \
        return false;                                                     \
    } while (0)

struct Walk {
    const Graph &                  graph;
    std::vector<const GraphNode *> nodes;

    const Value * value(ValueId id) const { return common_graph_value(graph, id); }

    const GraphNode * only_consumer(ValueId id) const {
        const std::vector<const GraphNode *> & c = graph.index().consumers(id);
        return c.size() == 1 ? c.front() : nullptr;
    }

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

    const GraphNode * expect(ValueId id, ggml_op op, size_t slot) {
        const GraphNode * next = only_consumer(id);
        if (next == nullptr || next->op != op || next->inputs.size() <= slot || next->inputs[slot] != id) {
            return nullptr;
        }
        nodes.push_back(next);
        return next;
    }

    // Walk producers back through layout aliases (covering them); returns the first non-alias value.
    ValueId strip_alias_producers(ValueId id) {
        for (;;) {
            const GraphNode * p = graph.index().producer(id);
            if (p == nullptr || !is_layout_alias_node(graph, *p)) {
                return id;
            }
            nodes.push_back(p);
            id = p->inputs[0];
        }
    }

    // The producer of |id| (after aliases) when it is |op|; covers it.
    const GraphNode * producer_op(ValueId id, ggml_op op) {
        const ValueId     v = strip_alias_producers(id);
        const GraphNode * p = graph.index().producer(v);
        if (p == nullptr || p->op != op) {
            return nullptr;
        }
        nodes.push_back(p);
        return p;
    }
};

bool f32_contiguous(const Value * v) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous;
}

bool scale_is(const GraphNode * n, float s) {
    const ScaleParams * p = n != nullptr ? op_params_as<ScaleParams>(n->params) : nullptr;
    return p != nullptr && p->bias == 0.0f && std::fabs(p->scale - s) <= 1e-7f * std::fabs(s);
}

bool launch_zaya_cca_prefill(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const auto t  = p.find("T");
    const auto s  = p.find("sequence_count");
    const auto h  = p.find("n_head");
    const auto kv = p.find("n_head_kv");
    if (t == p.end() || s == p.end() || h == p.end() || kv == p.end() || t->second <= 0 || s->second <= 0 ||
        h->second <= 0 || kv->second <= 0 || s->second > 65535 || (t->second + kTile - 1) / kTile > 65535) {
        return false;
    }
    g.workgroup_count = { static_cast<uint32_t>(h->second + kv->second),
                          static_cast<uint32_t>((t->second + kTile - 1) / kTile), static_cast<uint32_t>(s->second) };
    g.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_zaya_cca_prefill(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || !graph.has_index() || root->op != GGML_OP_CONCAT || root->inputs.size() != 2) {
        return false;
    }
    Walk          walk{ graph, { root } };
    const Value * q  = walk.value(root->inputs[0]);
    const Value * k  = walk.value(root->inputs[1]);
    const Value * qk = walk.value(root->output);
    if (!f32_contiguous(q) || !f32_contiguous(k) || !f32_contiguous(qk) || q->ne[2] != 1 || q->ne[3] != 1 ||
        k->ne[1] != q->ne[1] || k->ne[2] != 1 || k->ne[3] != 1 || q->ne[0] % kHead != 0 || k->ne[0] % kHead != 0 ||
        qk->ne[0] != q->ne[0] + k->ne[0] || qk->ne[1] != q->ne[1]) {
        return false;
    }
    const int64_t n_head    = q->ne[0] / kHead;
    const int64_t n_head_kv = k->ne[0] / kHead;
    const int64_t channels  = q->ne[0] + k->ne[0];
    const int64_t n_tokens  = q->ne[1];
    if (n_head_kv < 1 || n_head % n_head_kv != 0 || n_head + n_head_kv > 64) {
        REJECT("heads");
    }
    const int64_t gqa = n_head / n_head_kv;

    // QKraw -> (reshape, transpose) -> CONT -> (reshape) -> conv_input CONCAT, slot 1.
    ValueId           cursor = walk.skip_aliases(root->output);
    const GraphNode * next   = walk.only_consumer(cursor);
    if (next != nullptr && next->op == GGML_OP_CONT) {
        walk.nodes.push_back(next);
        cursor = walk.skip_aliases(next->output);
    }
    const GraphNode * cat = walk.expect(cursor, GGML_OP_CONCAT, 1);
    if (cat == nullptr) {
        REJECT("conv_input concat");
    }
    const Value * state = walk.value(cat->inputs[0]);
    const Value * input = walk.value(cat->output);
    if (input == nullptr || input->ne[1] != channels || input->ne[3] != 1 || input->ne[0] < 3) {
        REJECT("conv_input shape");
    }
    const int64_t T = input->ne[0] - 2;
    const int64_t S = input->ne[2];
    if (T * S != n_tokens || !f32_contiguous(state) || state->ne[0] != 2 || state->ne[1] != channels ||
        state->element_count != 2 * channels * S) {
        REJECT("state");
    }
    if (T == 1 && S == 1) {
        return false;  // the decode kernel's shape
    }

    const std::vector<const GraphNode *> & input_users = graph.index().consumers(cat->output);
    if (input_users.size() != 2) {
        REJECT("conv_input users");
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
        REJECT("conv_input consumers");
    }
    const Value * last_states = walk.value(state_view->output);
    if (last_states == nullptr || last_states->ne[0] != 2 || last_states->ne[1] != channels ||
        last_states->ne[2] != S || last_states->storage_offset != input->storage_offset + T * input->nb[0]) {
        REJECT("state view");
    }
    walk.nodes.push_back(state_view);
    const GraphNode * state_cont = walk.expect(state_view->output, GGML_OP_CONT, 0);
    const GraphNode * state_copy =
        state_cont != nullptr ? walk.expect(walk.skip_aliases(state_cont->output), GGML_OP_CPY, 0) : nullptr;
    const Value * new_state = state_copy != nullptr ? walk.value(state_copy->output) : nullptr;
    if (new_state == nullptr || new_state->type != GGML_TYPE_F32 || !new_state->contiguous ||
        new_state->element_count != 2 * channels * S) {
        REJECT("state copy");
    }

    // Depthwise conv + bias.
    walk.nodes.push_back(conv);
    const Value *     dw     = walk.value(conv->inputs[1]);
    const GraphNode * dw_add = walk.expect(conv->output, GGML_OP_ADD, 0);
    if (!f32_contiguous(dw) || dw->ne[0] != 2 || dw->ne[1] != channels || dw_add == nullptr ||
        !common_binary_node_is_add(*dw_add)) {
        REJECT("dw conv");
    }
    const Value * dw_bias = walk.value(dw_add->inputs[1]);
    const Value * qk_dw   = walk.value(dw_add->output);
    if (!f32_contiguous(dw_bias) || dw_bias->element_count != channels || !f32_contiguous(qk_dw) ||
        qk_dw->ne[0] != channels || qk_dw->ne[1] != T + 1 || qk_dw->ne[2] != S) {
        REJECT("dw bias");
    }

    // Two taps.
    const std::vector<const GraphNode *> & tap_views = graph.index().consumers(dw_add->output);
    if (tap_views.size() != 2) {
        REJECT("tap count");
    }
    const GraphNode * tap_mul[2]    = { nullptr, nullptr };
    const Value *     tap_weight[2] = { nullptr, nullptr };
    for (const GraphNode * view : tap_views) {
        const Value * v = walk.value(view->output);
        if (v == nullptr || !is_layout_alias_node(graph, *view) || v->ne[0] != kHead ||
            v->ne[1] != channels / kHead || v->storage_offset < qk_dw->storage_offset ||
            (v->storage_offset - qk_dw->storage_offset) % qk_dw->nb[1] != 0) {
            REJECT("tap view");
        }
        const int64_t step = static_cast<int64_t>((v->storage_offset - qk_dw->storage_offset) / qk_dw->nb[1]);
        if (step < 0 || step > 1 || tap_mul[step] != nullptr) {
            REJECT("tap step");
        }
        walk.nodes.push_back(view);
        const GraphNode * permute = walk.expect(view->output, GGML_OP_PERMUTE, 0);
        const GraphNode * cont    = permute != nullptr ? walk.expect(permute->output, GGML_OP_CONT, 0) : nullptr;
        const GraphNode * mul =
            cont != nullptr ? walk.expect(walk.skip_aliases(cont->output), GGML_OP_MUL_MAT, 1) : nullptr;
        if (mul == nullptr) {
            REJECT("tap chain");
        }
        tap_mul[step]    = mul;
        tap_weight[step] = walk.value(mul->inputs[0]);
    }
    const Value * weight = tap_weight[0] != nullptr ? walk.value(tap_weight[0]->storage_root) : nullptr;
    if (weight == nullptr || tap_weight[1] == nullptr || weight->type != GGML_TYPE_F16 || !weight->contiguous ||
        weight->ne[0] != kHead || weight->ne[1] != channels || weight->ne[2] != 2 || weight->ne[3] != 1 ||
        tap_weight[1]->storage_root != tap_weight[0]->storage_root ||
        tap_weight[0]->storage_offset != weight->storage_offset ||
        tap_weight[1]->storage_offset != weight->storage_offset + weight->nb[2] || tap_weight[0]->ne[0] != kHead ||
        tap_weight[0]->ne[1] != kHead || tap_weight[0]->ne[2] != channels / kHead) {
        REJECT("grouped weight");
    }

    const GraphNode * sum = walk.only_consumer(tap_mul[0]->output);
    if (sum == nullptr || !common_binary_node_is_add(*sum) || sum->inputs[0] != tap_mul[0]->output ||
        sum->inputs[1] != tap_mul[1]->output || walk.only_consumer(tap_mul[1]->output) != sum) {
        REJECT("tap sum");
    }
    walk.nodes.push_back(sum);
    const GraphNode * sum_cont = walk.expect(walk.skip_aliases(sum->output), GGML_OP_CONT, 0);
    const GraphNode * bias_add =
        sum_cont != nullptr ? walk.expect(walk.skip_aliases(sum_cont->output), GGML_OP_ADD, 0) : nullptr;
    if (bias_add == nullptr || !common_binary_node_is_add(*bias_add)) {
        REJECT("grp bias add");
    }
    const Value * grp_bias = walk.value(bias_add->inputs[1]);
    const Value * qk_grp   = walk.value(bias_add->output);
    if (!f32_contiguous(grp_bias) || grp_bias->element_count != channels || !f32_contiguous(qk_grp) ||
        qk_grp->ne[0] != channels || qk_grp->ne[1] != n_tokens) {
        REJECT("grp bias");
    }

    // Q and K views of QK_grp, each: CONT -> RESHAPE -> ADD(mean) -> RMS_NORM (-> MUL k_scale).
    const std::vector<const GraphNode *> & grp_users = graph.index().consumers(bias_add->output);
    if (grp_users.size() != 2) {
        REJECT("grp users");
    }
    const GraphNode * mean_add[2] = { nullptr, nullptr };
    const GraphNode * norm[2]     = { nullptr, nullptr };
    for (const GraphNode * view : grp_users) {
        const Value * v = walk.value(view->output);
        if (v == nullptr || !is_layout_alias_node(graph, *view)) {
            REJECT("grp view");
        }
        int side;
        if (v->storage_offset == qk_grp->storage_offset && v->ne[0] == q->ne[0]) {
            side = 0;
        } else if (v->storage_offset == qk_grp->storage_offset + q->ne[0] * sizeof(float) && v->ne[0] == k->ne[0]) {
            side = 1;
        } else {
            REJECT("grp view offset");
        }
        if (norm[side] != nullptr) {
            REJECT("grp view twice");
        }
        walk.nodes.push_back(view);
        const GraphNode * cont = walk.expect(view->output, GGML_OP_CONT, 0);
        const GraphNode * add  = cont != nullptr ? walk.expect(walk.skip_aliases(cont->output), GGML_OP_ADD, 0) : nullptr;
        const GraphNode * rms  = add != nullptr ? walk.expect(add->output, GGML_OP_RMS_NORM, 0) : nullptr;
        if (rms == nullptr || !common_binary_node_is_add(*add)) {
            REJECT("q/k norm chain");
        }
        mean_add[side] = add;
        norm[side]     = rms;
    }
    const RmsNormParams * q_rms = op_params_as<RmsNormParams>(norm[0]->params);
    const RmsNormParams * k_rms = op_params_as<RmsNormParams>(norm[1]->params);
    if (q_rms == nullptr || k_rms == nullptr || q_rms->eps != k_rms->eps) {
        REJECT("rms eps");
    }
    const GraphNode * k_mul = walk.expect(norm[1]->output, GGML_OP_MUL, 0);
    if (k_mul == nullptr || !common_binary_node_is_mul(*k_mul)) {
        REJECT("k scale");
    }
    const Value * k_scale = walk.value(k_mul->inputs[1]);
    const Value * q_out   = walk.value(norm[0]->output);
    const Value * k_out   = walk.value(k_mul->output);
    if (!f32_contiguous(k_scale) || k_scale->element_count != n_head_kv || k_scale->ne[1] != n_head_kv ||
        !f32_contiguous(q_out) || q_out->ne[0] != kHead || q_out->ne[1] != n_head || q_out->ne[2] != n_tokens ||
        !f32_contiguous(k_out) || k_out->ne[0] != kHead || k_out->ne[1] != n_head_kv || k_out->ne[2] != n_tokens ||
        q_out->alias_source.value >= 0 || k_out->alias_source.value >= 0) {
        REJECT("outputs");
    }

    // qk_mean_q = SCALE_0.5(ADD(Qraw, REPEAT(Kraw)))
    {
        const GraphNode * scale = walk.producer_op(mean_add[0]->inputs[1], GGML_OP_SCALE);
        const GraphNode * add   = scale != nullptr ? walk.producer_op(scale->inputs[0], GGML_OP_ADD) : nullptr;
        if (add == nullptr || !scale_is(scale, 0.5f) || !common_binary_node_is_add(*add) ||
            walk.strip_alias_producers(add->inputs[0]) != q->id) {
            REJECT("qk_mean_q");
        }
        const GraphNode * rep = walk.producer_op(add->inputs[1], GGML_OP_REPEAT);
        if (rep == nullptr || walk.strip_alias_producers(rep->inputs[0]) != k->id) {
            REJECT("qk_mean_q repeat");
        }
    }
    // qk_mean_k = SCALE_0.5(ADD(SCALE_1/gqa(SUM_ROWS(CONT(PERMUTE(Qraw)))), Kraw))
    {
        const GraphNode * scale = walk.producer_op(mean_add[1]->inputs[1], GGML_OP_SCALE);
        const GraphNode * add   = scale != nullptr ? walk.producer_op(scale->inputs[0], GGML_OP_ADD) : nullptr;
        if (add == nullptr || !scale_is(scale, 0.5f) || !common_binary_node_is_add(*add) ||
            walk.strip_alias_producers(add->inputs[1]) != k->id) {
            REJECT("qk_mean_k");
        }
        const GraphNode * mean = walk.producer_op(add->inputs[0], GGML_OP_SCALE);
        const GraphNode * sr   = mean != nullptr ? walk.producer_op(mean->inputs[0], GGML_OP_SUM_ROWS) : nullptr;
        const GraphNode * cont = sr != nullptr ? walk.producer_op(sr->inputs[0], GGML_OP_CONT) : nullptr;
        if (cont == nullptr || !scale_is(mean, 1.0f / static_cast<float>(gqa))) {
            REJECT("qk_mean_k mean");
        }
        // CONT(PERMUTE(reshape(Qraw))): the permute is a layout alias too
        if (walk.strip_alias_producers(cont->inputs[0]) != q->id) {
            REJECT("qk_mean_k source");
        }
        const Value * grouped = walk.value(cont->output);
        if (grouped == nullptr || grouped->ne[0] != gqa) {
            REJECT("qk_mean_k group");
        }
    }

    // aliases reached from two paths (the Qraw / Kraw reshapes) are listed once
    {
        std::vector<const GraphNode *> unique;
        std::unordered_set<const GraphNode *> seen;
        for (const GraphNode * n : walk.nodes) {
            if (seen.insert(n).second) {
                unique.push_back(n);
            }
        }
        walk.nodes = std::move(unique);
    }

    // Closed set: every covered node's result is consumed only inside the set, except the outputs.
    std::unordered_set<const GraphNode *> set(walk.nodes.begin(), walk.nodes.end());
    for (const GraphNode * n : walk.nodes) {
        if (n == norm[0] || n == k_mul || n == state_copy) {
            continue;
        }
        for (const GraphNode * user : graph.index().consumers(n->output)) {
            if (set.count(user) == 0) {
                REJECT("value escapes");
            }
        }
    }
    if (q->storage == q_out->storage || q->storage == k_out->storage || k->storage == q_out->storage ||
        k->storage == k_out->storage || state->storage == new_state->storage) {
        REJECT("aliasing");
    }

    for (const GraphNode * node : walk.nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, dispatch_match.covered_nodes)) {
            dispatch_match.covered_nodes.clear();
            REJECT("covered");
        }
    }

    const auto source = [](const Value * v) {
        return DispatchBinding{ v->storage_root, v->storage_offset, v->byte_count };
    };
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &q_rms->eps, sizeof(eps_bits));
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kZayaCcaPrefillKernel);
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("T", T);
    ip.emplace("sequence_count", S);
    ip.emplace("n_head", n_head);
    ip.emplace("n_head_kv", n_head_kv);
    ip.emplace("q_stride", static_cast<int64_t>(q->nb[1] / sizeof(float)));
    ip.emplace("k_stride", static_cast<int64_t>(k->nb[1] / sizeof(float)));
    ip.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    dispatch.bindings.push_back(source(q));
    dispatch.bindings.push_back(source(k));
    dispatch.bindings.push_back(source(state));
    dispatch.bindings.push_back(source(dw));
    dispatch.bindings.push_back(source(dw_bias));
    dispatch.bindings.push_back({ weight->storage_root, weight->storage_offset, weight->byte_count });
    dispatch.bindings.push_back(source(grp_bias));
    dispatch.bindings.push_back(source(k_scale));
    dispatch.bindings.push_back({ q_out->id, 0, q_out->byte_count });
    dispatch.bindings.push_back({ k_out->id, 0, k_out->byte_count });
    dispatch.bindings.push_back({ new_state->id, 0, new_state->byte_count });
    dispatch_match.dispatches.push_back(std::move(dispatch));
    if (trace_enabled()) {
        fprintf(stderr, "hip.zaya_cca_prefill: matched T=%lld S=%lld nodes=%zu\n", (long long) T, (long long) S,
                walk.nodes.size());
    }
    return true;
}

}  // namespace

void register_hip_zaya_cca_prefill_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("zaya_cca_prefill_qk_f32")) {
        return;
    }
    register_checked_hip_kernel({
        "zaya_cca_prefill_qk_f32",
        "zaya_cca_prefill_qk_f32",
        { { "qraw", ResourceAccess::Read },
          { "kraw", ResourceAccess::Read },
          { "state", ResourceAccess::Read },
          { "w_dw", ResourceAccess::Read },
          { "b_dw", ResourceAccess::Read },
          { "w_grp", ResourceAccess::Read },
          { "b_grp", ResourceAccess::Read },
          { "k_scale", ResourceAccess::Read },
          { "q_out", ResourceAccess::Write },
          { "k_out", ResourceAccess::Write },
          { "state_out", ResourceAccess::Write } },
        { "T", "n_head", "n_head_kv", "q_stride", "k_stride", "eps_bits" },
        { "T", "sequence_count", "n_head", "n_head_kv" },
        launch_zaya_cca_prefill,
    });
    registry.add({ "hip.zaya_cca_prefill", GGML_OP_CONCAT, DispatchMatchKind::Fused, 490, DispatchSource::Common,
                   match_zaya_cca_prefill });
}

}  // namespace ggml::hrx
