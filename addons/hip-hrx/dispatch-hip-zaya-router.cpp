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

// hip.zaya_router: ZAYA1's MoE router after its down projection, one token, as one dispatch
// (kernels/zaya_router_decode.hip). Matched on the graph src/models/zaya.cpp builds:
//
//   v      = ADD(router_down, eda)                     root when present (written: next layer's EDA)
//   h      = MUL(RMS_NORM(v), ffn_norm)               root otherwise (layer 0)
//   p      = SOFT_MAX(W4 GELU(ADD(W2 GELU(ADD(W0 h, b0)), b2)))
//   probs  = CONT(VIEW(p, E))
//   order  = ARGSORT(ADD(probs, VIEW(bias, E)), desc)  -> VIEW(order, 1) routes the MUL_MAT_IDs
//   weight = GET_ROWS(RESHAPE(probs), VIEW(order, 1))
//   keep   = STEP(GET_ROWS(.., ARGSORT(CONT(VIEW(ADD(p, bias), E)))[0]) - CONT(VIEW(ADD(p, bias), 1 @ E)))
//
// The keep chain sits after the experts in graph order; its inputs are ready at the root, and its
// one consumer (the MUL of the expert output) comes later, so the dispatch covers it as well.
// Every covered node's output is consumed only inside the match, except v, the route view,
// weight and keep. It also takes the next layer's EDA, MUL(v, scale), when that is still free.
// GGML_HRX_DISABLE_DISPATCH=hip.zaya_router turns it off.
//
// Weights: Q4_K, and since 2026-10-24 Q8_0 / Q4_0 / IQ4_XS (kernels/zaya_fmt.h; ZAYA1-8B Q8_0, Q4_0 and IQ4_XS
// files): before that those files ran their one-token layers on ~47 generic dispatches per layer instead of ~9.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"
#include "zaya-decode-dispatches.h"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kRouterKernels[] = { "zaya_router_decode_q4k", "zaya_router_decode_q80", "zaya_router_decode_q40",
                                            "zaya_router_decode_iq4xs" };  // zaya_weight_index order
constexpr int64_t      kDim          = 256;

bool trace_enabled() {
    static const bool enabled = std::getenv("GGML_HRX_ZAYA_DECODE_TRACE") != nullptr;
    return enabled;
}

bool decline(const char * why) {
    if (trace_enabled()) {
        std::fprintf(stderr, "hip.zaya_router: no match: %s\n", why);
    }
    return false;
}

bool launch_router(const std::map<std::string, int64_t> &, HipLaunchGeometry & geometry) {
    geometry.workgroup_count = { 1, 1, 1 };
    geometry.workgroup_size  = { 1024, 1, 1 };
    return true;
}

struct Walk {
    const Graph &                  graph;
    std::vector<const GraphNode *> nodes;

    const Value * value(ValueId id) const { return common_graph_value(graph, id); }

    const std::vector<const GraphNode *> & consumers(ValueId id) const { return graph.index().consumers(id); }

    const GraphNode * only(ValueId id) const {
        const auto & c = consumers(id);
        return c.size() == 1 ? c.front() : nullptr;
    }

    // the single consumer of |id|, which must be |op|; recorded
    const GraphNode * next(ValueId id, ggml_op op) {
        const GraphNode * n = only(id);
        if (n == nullptr || n->op != op) {
            return nullptr;
        }
        nodes.push_back(n);
        return n;
    }

    // the consumer of |id| with op |op| (among several); recorded
    const GraphNode * find(ValueId id, ggml_op op, const GraphNode * other = nullptr) {
        for (const GraphNode * n : consumers(id)) {
            if (n != nullptr && n != other && n->op == op) {
                nodes.push_back(n);
                return n;
            }
        }
        return nullptr;
    }

    // forward through a single-consumer chain of layout aliases
    ValueId skip_aliases(ValueId id) {
        for (;;) {
            const GraphNode * n = only(id);
            if (n == nullptr || !is_layout_alias_node(graph, *n)) {
                return id;
            }
            nodes.push_back(n);
            id = n->output;
        }
    }
};

bool is_f32_vec(const Value * v, int64_t n) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n;
}

bool is_q4k_matrix(const Value * w, int64_t k, int64_t n) {
    return w != nullptr && zaya_weight_index(w->type) >= 0 && w->contiguous && w->ne[0] == k && w->ne[1] == n &&
           w->ne[2] == 1 && w->ne[3] == 1;
}

bool is_unary(const GraphNode * n, UnaryKind kind) {
    if (n == nullptr || n->op != GGML_OP_UNARY) {
        return false;
    }
    const UnaryParams * p = op_params_as<UnaryParams>(n->params);
    return p != nullptr && p->op == kind;
}

bool is_argsort_desc(const GraphNode * n) {
    if (n == nullptr || n->op != GGML_OP_ARGSORT) {
        return false;
    }
    const ArgsortParams * p = op_params_as<ArgsortParams>(n->params);
    return p != nullptr && p->order == GGML_SORT_ORDER_DESC;
}

// MUL_MAT(w, x) -> [ADD(., bias)] -> [GELU]; returns the last node's output
struct Layer {
    const Value * weight = nullptr;
    const Value * bias   = nullptr;
    ValueId       out;
};

bool layer(Walk & w, ValueId x, int64_t n_out, bool with_bias_gelu, Layer & l) {
    const GraphNode * mm = w.next(x, GGML_OP_MUL_MAT);
    if (mm == nullptr || mm->inputs.size() != 2 || mm->inputs[1] != x) {
        return false;
    }
    l.weight = w.value(mm->inputs[0]);
    if (!is_q4k_matrix(l.weight, kDim, n_out) || !is_f32_vec(w.value(mm->output), n_out)) {
        return false;
    }
    l.out = mm->output;
    if (!with_bias_gelu) {
        return true;
    }
    const GraphNode * add = w.next(mm->output, GGML_OP_ADD);
    if (add == nullptr || !common_binary_node_is_add(*add) || add->inputs[0] != mm->output) {
        return false;
    }
    l.bias = w.value(add->inputs[1]);
    const GraphNode * g = w.next(add->output, GGML_OP_UNARY);
    if (!is_f32_vec(l.bias, n_out) || !is_unary(g, UnaryKind::Gelu)) {
        return false;
    }
    l.out = g->output;
    return true;
}

bool router_walk(const DispatchMatchContext & context, const GraphNode * root, DispatchMatch & match,
                 ZayaRouterParts & parts) {
    const Graph & graph = context.graph;
    if (root == nullptr || !graph.has_index()) {
        return false;
    }
    Walk w{ graph, {} };
    const GraphNode * norm   = nullptr;
    const Value *     down   = nullptr;
    const Value *     eda    = nullptr;
    const Value *     v_out  = nullptr;
    if (root->op == GGML_OP_ADD) {
        if (!common_binary_node_is_add(*root) || root->inputs.size() != 2) {
            return false;
        }
        down  = w.value(root->inputs[0]);
        eda   = w.value(root->inputs[1]);
        v_out = w.value(root->output);
        if (!is_f32_vec(down, kDim) || !is_f32_vec(eda, kDim) || !is_f32_vec(v_out, kDim) ||
            v_out->alias_source.value >= 0) {
            return false;
        }
        w.nodes.push_back(root);
        norm = w.find(root->output, GGML_OP_RMS_NORM);
        if (norm == nullptr) {
            return false;
        }
    } else if (root->op == GGML_OP_RMS_NORM) {
        norm = root;
        down = w.value(root->inputs[0]);
        if (!is_f32_vec(down, kDim)) {
            return false;
        }
        w.nodes.push_back(root);
    } else {
        return false;
    }
    if (!zaya_value_ready(context, down) || (eda != nullptr && !zaya_value_ready(context, eda))) {
        return decline("inputs not ready");
    }
    if (trace_enabled()) {
        std::fprintf(stderr, "hip.zaya_router: candidate root %zu (%s)\n", context.root_index, ggml_op_name(root->op));
    }
    const RmsNormParams * eps = op_params_as<RmsNormParams>(norm->params);
    const GraphNode *     nmul = w.next(norm->output, GGML_OP_MUL);
    if (eps == nullptr || nmul == nullptr || !common_binary_node_is_mul(*nmul) || nmul->inputs[0] != norm->output) {
        return decline("norm * weight");
    }
    const Value * norm_w = w.value(nmul->inputs[1]);
    if (!is_f32_vec(norm_w, kDim)) {
        return decline("norm weight");
    }
    Layer l0, l2, l4;
    if (!layer(w, nmul->output, kDim, true, l0) || !layer(w, l0.out, kDim, true, l2)) {
        return decline("mlp0 / mlp2");
    }
    const GraphNode * mm4 = w.next(l2.out, GGML_OP_MUL_MAT);
    if (mm4 == nullptr || mm4->inputs[1] != l2.out) {
        return decline("mlp4");
    }
    const Value * w4 = w.value(mm4->inputs[0]);
    const int64_t slots = w4 != nullptr ? w4->ne[1] : 0;
    const int64_t experts = slots - 1;
    if (!is_q4k_matrix(w4, kDim, slots) || experts < 2 || slots > 32 || !is_f32_vec(w.value(mm4->output), slots)) {
        return decline("mlp4 shape");
    }
    if (l0.weight->type != w4->type || l2.weight->type != w4->type) {
        return decline("mixed weight formats");
    }
    const GraphNode * sm = w.next(mm4->output, GGML_OP_SOFT_MAX);
    const SoftMaxParams * smp = sm != nullptr ? op_params_as<SoftMaxParams>(sm->params) : nullptr;
    if (sm == nullptr || sm->inputs.size() != 1 || smp == nullptr || smp->scale != 1.0f || smp->max_bias != 0.0f) {
        return decline("softmax");
    }
    // p -> VIEW(E) -> CONT (probs) and p -> ADD(p, bias)
    const ValueId p = sm->output;
    if (w.consumers(p).size() != 2) {
        return decline("softmax consumers");
    }
    const GraphNode * kadd = w.find(p, GGML_OP_ADD);
    const GraphNode * pview = nullptr;
    for (const GraphNode * n : w.consumers(p)) {
        if (n != nullptr && n != kadd && is_layout_alias_node(graph, *n)) {
            pview = n;
        }
    }
    if (kadd == nullptr || pview == nullptr || !common_binary_node_is_add(*kadd) || kadd->inputs[0] != p) {
        return decline("softmax split");
    }
    w.nodes.push_back(pview);
    const Value * bias = w.value(kadd->inputs[1]);
    if (!is_f32_vec(bias, slots) || bias->alias_source.value >= 0) {
        return decline("router bias");
    }
    const GraphNode * pcont = w.next(pview->output, GGML_OP_CONT);
    if (pcont == nullptr || !is_f32_vec(w.value(pcont->output), experts)) {
        return decline("probs cont");
    }
    // probs -> RESHAPE -> GET_ROWS (weight), probs -> ADD(., VIEW(bias)) -> ARGSORT -> VIEW (route)
    const GraphNode * sel_add = w.find(pcont->output, GGML_OP_ADD);
    const GraphNode * reshape = nullptr;
    for (const GraphNode * n : w.consumers(pcont->output)) {
        if (n != nullptr && n != sel_add && is_layout_alias_node(graph, *n)) {
            reshape = n;
        }
    }
    if (sel_add == nullptr || reshape == nullptr || w.consumers(pcont->output).size() != 2 ||
        !common_binary_node_is_add(*sel_add) || sel_add->inputs[0] != pcont->output) {
        return decline("probs split");
    }
    w.nodes.push_back(reshape);
    const Value * bias_e = w.value(sel_add->inputs[1]);
    if (bias_e == nullptr || bias_e->storage_root != bias->storage_root || bias_e->storage_offset != bias->storage_offset ||
        bias_e->element_count != experts) {
        return decline("selection bias view");
    }
    const GraphNode * order = w.next(sel_add->output, GGML_OP_ARGSORT);
    if (!is_argsort_desc(order)) {
        return decline("selection argsort");
    }
    const Value * order_v = w.value(order->output);
    const GraphNode * route = w.only(order->output);
    if (order_v == nullptr || order_v->type != GGML_TYPE_I32 || order_v->element_count != experts || route == nullptr ||
        !is_layout_alias_node(graph, *route)) {
        return decline("route view");
    }
    w.nodes.push_back(route);
    const Value * route_v = w.value(route->output);
    if (route_v == nullptr || route_v->element_count != 1 || route_v->storage_offset != order_v->storage_offset) {
        return decline("route view shape");
    }
    const GraphNode * wrows = w.next(reshape->output, GGML_OP_GET_ROWS);
    if (wrows == nullptr || wrows->inputs.size() != 2 || wrows->inputs[1] != route->output ||
        !is_f32_vec(w.value(wrows->output), 1)) {
        return decline("weight get_rows");
    }
    // keep chain: ADD(p, bias) -> VIEW(E) -> CONT -> {RESHAPE -> GET_ROWS, ARGSORT -> VIEW -> GET_ROWS}
    //             ADD(p, bias) -> VIEW(1 @ E) -> CONT;  STEP(SUB(RESHAPE(GET_ROWS), CONT))
    const auto & kc = w.consumers(kadd->output);
    if (kc.size() != 2 || kc[0] == nullptr || kc[1] == nullptr || !is_layout_alias_node(graph, *kc[0]) ||
        !is_layout_alias_node(graph, *kc[1])) {
        return decline("keep views");
    }
    const Value * kadd_v = w.value(kadd->output);
    const GraphNode * kview_e = nullptr;
    const GraphNode * kview_s = nullptr;
    for (const GraphNode * n : kc) {
        const Value * v = w.value(n->output);
        if (v != nullptr && v->element_count == experts && v->storage_offset == kadd_v->storage_offset) {
            kview_e = n;
        } else if (v != nullptr && v->element_count == 1 &&
                   v->storage_offset == kadd_v->storage_offset + static_cast<size_t>(experts) * sizeof(float)) {
            kview_s = n;
        }
    }
    if (kview_e == nullptr || kview_s == nullptr) {
        return decline("keep view offsets");
    }
    w.nodes.push_back(kview_e);
    w.nodes.push_back(kview_s);
    const GraphNode * kcont_e = w.next(kview_e->output, GGML_OP_CONT);
    const GraphNode * kcont_s = w.next(kview_s->output, GGML_OP_CONT);
    if (kcont_e == nullptr || kcont_s == nullptr || w.consumers(kcont_e->output).size() != 2) {
        return decline("keep conts");
    }
    const GraphNode * korder = w.find(kcont_e->output, GGML_OP_ARGSORT);
    const GraphNode * kreshape = nullptr;
    for (const GraphNode * n : w.consumers(kcont_e->output)) {
        if (n != nullptr && n != korder && is_layout_alias_node(graph, *n)) {
            kreshape = n;
        }
    }
    if (!is_argsort_desc(korder) || kreshape == nullptr) {
        return decline("keep argsort");
    }
    w.nodes.push_back(kreshape);
    const GraphNode * kbest = w.next(korder->output, GGML_OP_VIEW);
    if (kbest == nullptr) {
        kbest = w.only(korder->output);
        if (kbest == nullptr || !is_layout_alias_node(graph, *kbest)) {
            return decline("keep best view");
        }
        w.nodes.push_back(kbest);
    }
    const GraphNode * kget = w.next(kreshape->output, GGML_OP_GET_ROWS);
    if (kget == nullptr || kget->inputs.size() != 2 || kget->inputs[1] != kbest->output) {
        return decline("keep get_rows");
    }
    const ValueId     kbest_v = w.skip_aliases(kget->output);
    const GraphNode * sub     = w.next(kbest_v, GGML_OP_SUB);
    const GraphNode * step    = sub != nullptr ? w.next(sub->output, GGML_OP_UNARY) : nullptr;
    if (sub == nullptr || sub->inputs.size() != 2 || sub->inputs[0] != kbest_v || sub->inputs[1] != kcont_s->output ||
        !is_unary(step, UnaryKind::Step) || !is_f32_vec(w.value(step->output), 1)) {
        return decline("keep step");
    }
    // the next layer's EDA, MUL(v, scale), when nothing else has taken it
    const ValueId     v_id     = v_out != nullptr ? root->output : down->id;
    const GraphNode * eda_next = nullptr;
    for (const GraphNode * n : w.consumers(v_id)) {
        if (n != nullptr && n != norm && common_binary_node_is_mul(*n) && n->inputs.size() == 2 && n->inputs[0] == v_id &&
            is_f32_vec(w.value(n->inputs[1]), kDim) && is_f32_vec(w.value(n->output), kDim) &&
            w.value(n->output)->alias_source.value < 0) {
            size_t index = 0;
            if (graph.index().node_index(n, index) && index < context.covered_nodes.size() &&
                !context.covered_nodes[index]) {
                eda_next = n;
            }
        }
    }
    if (eda_next != nullptr) {
        w.nodes.push_back(eda_next);
    }
    const Value * weight_v = w.value(wrows->output);
    const Value * keep_v   = w.value(step->output);

    // every covered output is read only inside the match, apart from the exports
    std::set<const GraphNode *> covered(w.nodes.begin(), w.nodes.end());
    if (covered.size() != w.nodes.size()) {
        return decline("node visited twice");
    }
    for (const GraphNode * n : w.nodes) {
        if (n->output == route->output || n->output == wrows->output || n->output == step->output ||
            (v_out != nullptr && n->output == root->output) || (eda_next != nullptr && n == eda_next)) {
            continue;
        }
        for (const GraphNode * c : w.consumers(n->output)) {
            if (covered.count(c) == 0) {
                if (trace_enabled()) {
                    std::fprintf(stderr, "hip.zaya_router: %s output read by uncovered %s\n", ggml_op_name(n->op),
                                 c != nullptr ? ggml_op_name(c->op) : "?");
                }
                return false;
            }
        }
    }
    for (const GraphNode * n : w.nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, n, match.covered_nodes)) {
            match.covered_nodes.clear();
            return decline("node already covered");
        }
    }

    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps->eps, sizeof(eps_bits));
    parts.expert_count = experts;
    parts.has_eda      = v_out != nullptr ? 1 : 0;
    parts.has_next     = eda_next != nullptr ? 1 : 0;
    parts.eps_bits     = eps_bits;
    parts.weight_index = zaya_weight_index(w4->type);
    parts.bindings.clear();
    const auto bind = [&](const Value * v) { parts.bindings.push_back({ v->id, 0, v->byte_count }); };
    bind(down);
    bind(eda != nullptr ? eda : down);
    bind(norm_w);
    bind(l0.weight);
    bind(l0.bias);
    bind(l2.weight);
    bind(l2.bias);
    bind(w4);
    bind(bias);
    if (v_out != nullptr) {
        bind(v_out);
    } else {  // never written without EDA: a private scratch
        const ValueId scratch(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
        match.transients.push_back({ scratch, "hip.zaya_router.v_unused", kDim * sizeof(float), 256 });
        parts.bindings.push_back({ scratch, 0, kDim * sizeof(float) });
    }
    bind(order_v);
    bind(weight_v);
    bind(keep_v);
    if (eda_next != nullptr) {
        bind(w.value(eda_next->inputs[1]));
        bind(w.value(eda_next->output));
    } else {  // never touched without a next layer
        bind(norm_w);
        const ValueId scratch(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
        match.transients.push_back({ scratch, "hip.zaya_router.eda_unused", kDim * sizeof(float), 256 });
        parts.bindings.push_back({ scratch, 0, kDim * sizeof(float) });
    }
    if (trace_enabled()) {
        std::fprintf(stderr, "hip.zaya_router: matched %zu nodes, %lld experts, eda %d\n", w.nodes.size(),
                     static_cast<long long>(experts), v_out != nullptr ? 1 : 0);
    }
    return true;
}

bool match_router(const DispatchMatchContext & context, DispatchMatch & match) {
    ZayaRouterParts parts;
    if (!router_walk(context, context.root_node, match, parts)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kRouterKernels[parts.weight_index]));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("expert_count", parts.expert_count);
    p.emplace("has_eda", parts.has_eda);
    p.emplace("has_next", parts.has_next);
    p.emplace("eps_bits", parts.eps_bits);
    dispatch.bindings = parts.bindings;
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

bool zaya_router_parts(const DispatchMatchContext & context, const GraphNode * root, DispatchMatch & match,
                       ZayaRouterParts & parts) {
    return context.graph.has_index() && root != nullptr && router_walk(context, root, match, parts);
}

void register_hip_zaya_router_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("zaya_router_decode")) {
        return;
    }
    for (const char * kRouterKernel : kRouterKernels) {
    register_checked_hip_kernel({ kRouterKernel,
                          "zaya_router_decode",
                          { { "down", ResourceAccess::Read },
                            { "eda", ResourceAccess::Read },
                            { "norm_weight", ResourceAccess::Read },
                            { "w0", ResourceAccess::Read },
                            { "b0", ResourceAccess::Read },
                            { "w2", ResourceAccess::Read },
                            { "b2", ResourceAccess::Read },
                            { "w4", ResourceAccess::Read },
                            { "bias", ResourceAccess::Read },
                            { "v_out", ResourceAccess::Write },
                            { "order", ResourceAccess::Write },
                            { "weight", ResourceAccess::Write },
                            { "keep", ResourceAccess::Write },
                            { "next_scale", ResourceAccess::Read },
                            { "next_eda", ResourceAccess::Write } },
                          { "expert_count", "has_eda", "has_next", "eps_bits" },
                          {},
                          launch_router });
    }
    registry.add({ "hip.zaya_router.eda", GGML_OP_ADD, DispatchMatchKind::Fused, 800, DispatchSource::Common,
                   match_router });
    registry.add({ "hip.zaya_router.norm", GGML_OP_RMS_NORM, DispatchMatchKind::Fused, 800, DispatchSource::Common,
                   match_router });
}

}  // namespace ggml::hrx
