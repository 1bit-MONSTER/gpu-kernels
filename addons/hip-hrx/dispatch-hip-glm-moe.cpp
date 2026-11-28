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

// One-token MoE glue on kernels/glm_moe_decode.hip (deepseek2 graph, GLM-4.7-Flash):
//
//  hip.glm_moe.router  rooted at the router MUL_MAT (f32 weight). Covers
//                      logits -> SIGMOID -> ADD(bias) -> ARGSORT -> topk VIEW -> GET_ROWS -> SUM_ROWS
//                      -> CLAMP -> DIV -> SCALE (9 dispatches -> 1).
//  hip.glm_moe.norm    the ffn RMS_NORM * weight of such a block (its output feeds the f32 router, the
//                      expert MUL_MAT_IDs and the shared-expert gate/up): f32 output plus the q8_1_x4
//                      copy the shared-expert gate/up kernel reads, so no separate quantize runs.
//  hip.glm_moe.tail    rooted at the route-weight MUL. Covers the weighted expert sum, the shared
//                      expert down MUL_MAT (Q6_K), the shared ADD and the residual ADD (6 -> 1).
// GGML_HRX_DISABLE_DISPATCH=hip.glm_moe turns both off.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "graph/graph-matcher.h"
#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kRouterKernel = hip_kernel_ref("glm_moe_router_f32");
constexpr KernelCatalogRef kTailKernel   = hip_kernel_ref("glm_moe_tail_q6_k");
constexpr KernelCatalogRef kSumKernel    = hip_kernel_ref("glm_moe_sum_f32");
constexpr KernelCatalogRef kNormKernel   = hip_kernel_ref("glm_norm_q8_f32");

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

bool consumed_inside(const DispatchMatchContext & context, const Cover & cover, ValueId id) {
    for (const GraphNode * consumer : context.graph.index().consumers(id)) {
        if (!cover.has(context, consumer)) {
            return false;
        }
    }
    return true;
}

// the single consumer of `id` with op `op`, skipping (and covering) layout aliases
const GraphNode * next_compute(const DispatchMatchContext & context, Cover & cover, ValueId id, ggml_op op) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 4; ++depth) {
        const auto & consumers = graph.index().consumers(id);
        if (consumers.size() != 1) {
            return nullptr;
        }
        const GraphNode * c = consumers.front();
        if (c->op == op) {
            return c;
        }
        if (!is_layout_alias_node(graph, *c)) {
            return nullptr;
        }
        cover.alias(context, c);
        id = c->output;
    }
    return nullptr;
}

// the producer of `id`, skipping (and covering) layout aliases
const GraphNode * prev_compute(const DispatchMatchContext & context, Cover * cover, ValueId id) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 4; ++depth) {
        const GraphNode * p = producer_of(graph, id);
        if (p == nullptr || !is_layout_alias_node(graph, *p)) {
            return p;
        }
        if (cover != nullptr) {
            cover->alias(context, p);
        }
        id = p->inputs[0];
    }
    return nullptr;
}

uint32_t float_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

bool is_f32_vector(const Value * v, int64_t n) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n;
}

// ---------------------------------------------------------------------------------------------
bool match_router(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const Value * w  = value_of(graph, root->inputs[0]);
    const Value * x  = value_of(graph, root->inputs[1]);
    const Value * lg = value_of(graph, root->output);
    if (w == nullptr || w->type != GGML_TYPE_F32 || !w->contiguous || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->ne[0] % 4 != 0 || w->ne[0] > 65536 || w->ne[1] < 2 || w->ne[1] > 256) {
        return false;
    }
    const int64_t k = w->ne[0], n_expert = w->ne[1];
    if (!is_f32_vector(x, k) || x->storage_offset % 16 != 0 || !is_f32_vector(lg, n_expert) ||
        lg->alias_source.value >= 0 || !ready(context, x->id)) {
        return false;
    }
    Cover cover;
    cover.compute(context, root);
    // probs = SIGMOID(logits)
    const auto & lc = graph.index().consumers(root->output);
    if (lc.size() != 1 || lc.front()->op != GGML_OP_UNARY) {
        return false;
    }
    const GraphNode *   sig = lc.front();
    const UnaryParams * up  = op_params_as<UnaryParams>(sig->params);
    if (up == nullptr || up->op != UnaryKind::Sigmoid || !is_f32_vector(value_of(graph, sig->output), n_expert)) {
        return false;
    }
    cover.compute(context, sig);
    // consumers of probs: ADD(probs, bias) and [RESHAPE ->] GET_ROWS
    const GraphNode * add_bias = nullptr;
    const GraphNode * get_rows = nullptr;
    for (const GraphNode * c : graph.index().consumers(sig->output)) {
        if (c->op == GGML_OP_ADD && c->inputs.size() == 2 && c->inputs[0] == sig->output && add_bias == nullptr) {
            add_bias = c;
        } else if (is_layout_alias_node(graph, *c) && get_rows == nullptr) {
            cover.alias(context, c);
            get_rows = next_compute(context, cover, c->output, GGML_OP_GET_ROWS);
        } else if (c->op == GGML_OP_GET_ROWS && get_rows == nullptr) {
            get_rows = c;
        } else {
            return false;
        }
    }
    if (add_bias == nullptr || get_rows == nullptr) {
        return false;
    }
    const Value * bias = value_of(graph, add_bias->inputs[1]);
    if (!is_f32_vector(bias, n_expert) || !ready(context, bias->id) ||
        !is_f32_vector(value_of(graph, add_bias->output), n_expert)) {
        return false;
    }
    cover.compute(context, add_bias);
    const GraphNode * argsort = next_compute(context, cover, add_bias->output, GGML_OP_ARGSORT);
    if (argsort == nullptr) {
        return false;
    }
    const ArgsortParams * ap    = op_params_as<ArgsortParams>(argsort->params);
    const Value *         order = value_of(graph, argsort->output);
    if (ap == nullptr || ap->order != GGML_SORT_ORDER_DESC || order == nullptr || order->type != GGML_TYPE_I32 ||
        !order->contiguous || order->element_count != n_expert || order->alias_source.value >= 0) {
        return false;
    }
    cover.compute(context, argsort);
    // GET_ROWS(probs as [1, n_expert], topk = VIEW(order, n_used))
    cover.compute(context, get_rows);
    if (get_rows->inputs.size() != 2) {
        return false;
    }
    const Value * topk = value_of(graph, get_rows->inputs[1]);
    if (topk == nullptr || topk->storage_root != order->id || topk->storage_offset != order->storage_offset ||
        topk->type != GGML_TYPE_I32 || !topk->contiguous) {
        return false;
    }
    const int64_t n_used = topk->element_count;
    if (n_used < 1 || n_used > 16 || n_used > n_expert) {
        return false;
    }
    if (const GraphNode * view = producer_of(graph, topk->id); view != nullptr && view != argsort) {
        cover.alias(context, view);
    }
    if (prev_compute(context, nullptr, get_rows->inputs[0]) != sig) {
        return false;
    }
    // weights [RESHAPE] -> SUM_ROWS -> CLAMP -> DIV(weights, clamped) -> [RESHAPE] -> SCALE
    const GraphNode * div = nullptr;
    const GraphNode * sum = nullptr;
    ValueId           wid = get_rows->output;
    {
        const auto & gc = graph.index().consumers(wid);
        if (gc.size() == 1 && is_layout_alias_node(graph, *gc.front())) {
            cover.alias(context, gc.front());
            wid = gc.front()->output;
        }
    }
    for (const GraphNode * c : graph.index().consumers(wid)) {
        if (c->op == GGML_OP_SUM_ROWS && sum == nullptr) {
            sum = c;
        } else if (c->op == GGML_OP_DIV && c->inputs.size() == 2 && c->inputs[0] == wid && div == nullptr) {
            div = c;
        } else {
            return false;
        }
    }
    if (sum == nullptr || div == nullptr) {
        return false;
    }
    cover.compute(context, sum);
    const GraphNode * clamp = next_compute(context, cover, sum->output, GGML_OP_CLAMP);
    if (clamp == nullptr || prev_compute(context, nullptr, div->inputs[1]) != clamp) {
        return false;
    }
    const ClampParams * cp = op_params_as<ClampParams>(clamp->params);
    if (cp == nullptr) {
        return false;
    }
    cover.compute(context, clamp);
    cover.compute(context, div);
    const GraphNode * scale = next_compute(context, cover, div->output, GGML_OP_SCALE);
    if (scale == nullptr) {
        return false;
    }
    const ScaleParams * sp  = op_params_as<ScaleParams>(scale->params);
    const Value *       out = value_of(graph, scale->output);
    if (sp == nullptr || out == nullptr || out->type != GGML_TYPE_F32 || !out->contiguous ||
        out->element_count != n_used || out->alias_source.value >= 0) {
        return false;
    }
    cover.compute(context, scale);
    if (!cover.ok) {
        return false;
    }
    // everything but the order and the scaled weights stays inside
    for (const GraphNode * n : { root, sig, add_bias, get_rows, sum, clamp, div }) {
        if (!consumed_inside(context, cover, n->output)) {
            return false;
        }
    }

    // zeroed by the runtime before each run (the kernel also resets it)
    const ValueId counter(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                          static_cast<int32_t>(match.completion_counter_requests.size()));
    match.completion_counter_requests.push_back({ counter, "hip.glm_moe.router_counter", 1 });

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kRouterKernel);
    dispatch.kernel.integer_parameters.emplace("k", k);
    dispatch.kernel.integer_parameters.emplace("n_expert", n_expert);
    dispatch.kernel.integer_parameters.emplace("n_used", n_used);
    dispatch.kernel.integer_parameters.emplace("clamp_lo", float_bits(cp->min));
    dispatch.kernel.integer_parameters.emplace("clamp_hi", float_bits(cp->max));
    dispatch.kernel.integer_parameters.emplace("scale", float_bits(sp->scale));
    dispatch.kernel.integer_parameters.emplace("scale_bias", float_bits(sp->bias));
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, x->byte_count });
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back({ bias->id, 0, bias->byte_count });
    dispatch.bindings.push_back({ counter, 0, sizeof(uint32_t) });
    dispatch.bindings.push_back({ lg->id, 0, lg->byte_count });
    dispatch.bindings.push_back({ order->id, 0, order->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes = std::move(cover.nodes);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool launch_router(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_expert");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + 1) / 2), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

// ---------------------------------------------------------------------------------------------
// weighted = MUL(E [n, u], w [1, u]); moe = ADD(..ADD(view0, view1).., view u-1);
// sh = MUL_MAT(W_d Q6_K [k, n], a); ffn_out = ADD(moe, sh); l_out = ADD(ffn_out, residual)
bool match_tail_impl(const DispatchMatchContext & context, DispatchMatch & match, bool split) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || root->op != GGML_OP_MUL || root->inputs.size() != 2) {
        return false;
    }
    const Value * experts = value_of(graph, root->inputs[0]);
    const Value * route_w = value_of(graph, root->inputs[1]);
    const Value * weighted = value_of(graph, root->output);
    if (experts == nullptr || route_w == nullptr || weighted == nullptr || experts->type != GGML_TYPE_F32 ||
        !experts->contiguous || experts->ne[2] != 1 || experts->ne[3] != 1 || route_w->type != GGML_TYPE_F32 ||
        !route_w->contiguous || route_w->ne[0] != 1 || route_w->ne[1] != experts->ne[1] ||
        weighted->type != GGML_TYPE_F32 || !weighted->contiguous || weighted->element_count != experts->element_count ||
        !ready(context, experts->id) || !ready(context, route_w->id)) {
        return false;
    }
    const int64_t n_embd = experts->ne[0], n_used = experts->ne[1];
    if (n_used < 2 || n_used > 16 || n_embd % 8 != 0) {
        return false;
    }
    Cover cover;
    cover.compute(context, root);
    // u views of weighted, summed left to right
    std::vector<ValueId> views(static_cast<size_t>(n_used));
    std::vector<bool>    seen(static_cast<size_t>(n_used), false);
    for (const GraphNode * c : graph.index().consumers(root->output)) {
        const Value * v = value_of(graph, c->output);
        if (!is_layout_alias_node(graph, *c) || v == nullptr || v->element_count != n_embd || !v->contiguous ||
            v->storage_root != weighted->id) {
            return false;
        }
        const size_t off = v->storage_offset - weighted->storage_offset;
        if (off % (n_embd * 4) != 0 || off / (n_embd * 4) >= static_cast<size_t>(n_used) || seen[off / (n_embd * 4)]) {
            return false;
        }
        seen[off / (n_embd * 4)]  = true;
        views[off / (n_embd * 4)] = c->output;
        cover.alias(context, c);
    }
    if (std::find(seen.begin(), seen.end(), false) != seen.end()) {
        return false;
    }
    const GraphNode *              sum = nullptr;
    std::vector<const GraphNode *> adds;
    ValueId                        acc = views[0];
    for (int64_t e = 1; e < n_used; ++e) {
        const auto & cs = graph.index().consumers(views[e]);
        if (cs.size() != 1 || cs.front()->op != GGML_OP_ADD || cs.front()->inputs.size() != 2 ||
            cs.front()->inputs[0] != acc || cs.front()->inputs[1] != views[e]) {
            return false;
        }
        sum = cs.front();
        adds.push_back(sum);
        cover.compute(context, sum);
        acc = sum->output;
    }
    // ffn_out = ADD(moe, MUL_MAT(W_d, a))
    const auto & mc = graph.index().consumers(acc);
    if (mc.size() != 1 || mc.front()->op != GGML_OP_ADD || mc.front()->inputs.size() != 2 ||
        mc.front()->inputs[0] != acc) {
        return false;
    }
    const GraphNode * add_sh = mc.front();
    const GraphNode * down   = producer_of(graph, add_sh->inputs[1]);
    if (down == nullptr || down->op != GGML_OP_MUL_MAT || down->inputs.size() != 2) {
        return false;
    }
    const Value * w_d = value_of(graph, down->inputs[0]);
    const Value * act = value_of(graph, down->inputs[1]);
    if (w_d == nullptr || w_d->type != GGML_TYPE_Q6_K || !w_d->contiguous || w_d->alias_source.value >= 0 ||
        w_d->ne[1] != n_embd || w_d->ne[2] != 1 || w_d->ne[3] != 1 || w_d->ne[0] % 256 != 0 || w_d->ne[0] > 4096 ||
        !is_f32_vector(act, w_d->ne[0]) || !ready(context, act->id) ||
        !is_f32_vector(value_of(graph, down->output), n_embd)) {
        return false;
    }
    cover.compute(context, down);
    cover.compute(context, add_sh);
    // optional residual ADD
    const Value * residual = nullptr;
    const Value * result   = value_of(graph, add_sh->output);
    const auto &  fc       = graph.index().consumers(add_sh->output);
    if (fc.size() == 1 && fc.front()->op == GGML_OP_ADD && fc.front()->inputs.size() == 2 &&
        fc.front()->inputs[0] == add_sh->output) {
        const Value * r   = value_of(graph, fc.front()->inputs[1]);
        const Value * out = value_of(graph, fc.front()->output);
        if (is_f32_vector(r, n_embd) && ready(context, r->id) && is_f32_vector(out, n_embd) &&
            out->alias_source.value < 0) {
            cover.compute(context, fc.front());
            residual = r;
            result   = out;
        }
    }
    if (!cover.ok || !is_f32_vector(result, n_embd) || result->alias_source.value >= 0) {
        return false;
    }
    std::vector<const GraphNode *> internal = { root, down };
    if (residual != nullptr) {
        internal.push_back(add_sh);
    }
    internal.insert(internal.end(), adds.begin(), adds.end());
    for (const GraphNode * n : internal) {
        if (n == nullptr || !consumed_inside(context, cover, n->output)) {
            return false;
        }
    }

    // optional: the next block's input norm y = MUL(RMS_NORM(result), w) by the last workgroup,
    // with the block_q8_1_x4 copy of y published for its projections
    const GraphNode *     nnorm = nullptr;
    const GraphNode *     nmul  = nullptr;
    const Value *         w_n   = nullptr;
    const Value *         y     = nullptr;
    const RmsNormParams * n_np  = nullptr;
    if (n_embd <= 4096 && n_embd % 128 == 0) {
        for (const GraphNode * c : graph.index().consumers(result->id)) {
            if (c->op == GGML_OP_RMS_NORM && c->inputs.size() == 1) {
                nnorm = c;
            }
        }
        nmul = nnorm != nullptr ? only_consumer(graph, nnorm->output) : nullptr;
        n_np = nnorm != nullptr ? op_params_as<RmsNormParams>(nnorm->params) : nullptr;
        if (nmul != nullptr && nmul->op == GGML_OP_MUL && nmul->inputs.size() == 2 && nmul->inputs[0] == nnorm->output &&
            n_np != nullptr) {
            w_n = value_of(graph, nmul->inputs[1]);
            y   = value_of(graph, nmul->output);
            Cover with = cover;
            with.compute(context, nnorm);
            with.compute(context, nmul);
            if (is_f32_vector(w_n, n_embd) && ready(context, w_n->id) && is_f32_vector(y, n_embd) &&
                y->alias_source.value < 0 && with.ok && consumed_inside(context, with, nnorm->output)) {
                cover = std::move(with);
            } else {
                y = nullptr;
            }
        }
    }
    const size_t y8_bytes = static_cast<size_t>(n_embd / 128) * 144;
    ValueId      counter, y8;
    if (y != nullptr) {
        y8 = ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
        match.transients.push_back({ y8, "hip.glm_moe.next_norm_q8_1_x4", y8_bytes, 256 });
        Status status;
        if (!match.metadata.append_alternate_value({ y->id, y8, GGML_TYPE_Q8_1, y8_bytes, "hip.glm_moe.next_norm_q8_1_x4" },
                                                   status)) {
            match.status.append(status);
            return false;
        }
        counter = ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                          static_cast<int32_t>(match.completion_counter_requests.size()));
        match.completion_counter_requests.push_back({ counter, "hip.glm_moe.tail_counter", 1 });
    }

    const Value * shexp = value_of(graph, down->output);
    if (split) {
        // shared-expert down projection on its own (no dependency on the routed experts, so the
        // graph can run it next to them), then the sums + norm
        Dispatch sh;
        sh.kernel = make_kernel_specialization(kTailKernel);
        sh.kernel.integer_parameters.emplace("n_embd", n_embd);
        sh.kernel.integer_parameters.emplace("n_used", 0);
        sh.kernel.integer_parameters.emplace("k_shared", w_d->ne[0]);
        sh.kernel.integer_parameters.emplace("flags", 0);
        sh.kernel.integer_parameters.emplace("eps", 0);
        sh.bindings.push_back({ act->storage_root, act->storage_offset, act->byte_count });  // unread (no routes)
        sh.bindings.push_back({ act->storage_root, act->storage_offset, act->byte_count });  // unread
        sh.bindings.push_back({ act->storage_root, act->storage_offset, act->byte_count });
        sh.bindings.push_back({ w_d->id, 0, w_d->byte_count });
        sh.bindings.push_back({ act->storage_root, act->storage_offset, act->byte_count });  // unread
        sh.bindings.push_back({ shexp->id, 0, shexp->byte_count });
        sh.bindings.push_back({ act->storage_root, act->storage_offset, act->byte_count });  // unread without flag 4
        for (int i = 0; i < 3; ++i) {                                                          // unread without flag 4
            sh.bindings.push_back({ shexp->id, 0, shexp->byte_count });
        }
        Dispatch sum;
        sum.kernel = make_kernel_specialization(kSumKernel);
        sum.kernel.integer_parameters.emplace("n_embd", n_embd);
        sum.kernel.integer_parameters.emplace("n_used", n_used);
        sum.kernel.integer_parameters.emplace("flags", (residual != nullptr ? 1 : 0) | (y != nullptr ? 4 : 0));
        sum.kernel.integer_parameters.emplace("eps", y != nullptr ? float_bits(n_np->eps) : 0);
        sum.bindings.push_back({ experts->storage_root, experts->storage_offset, experts->byte_count });
        sum.bindings.push_back({ route_w->storage_root, route_w->storage_offset, route_w->byte_count });
        sum.bindings.push_back({ shexp->id, 0, shexp->byte_count });
        const Value * rb = residual != nullptr ? residual : shexp;  // unread without flag 1
        sum.bindings.push_back({ rb->storage_root, rb->storage_offset, rb->byte_count });
        sum.bindings.push_back({ result->id, 0, result->byte_count });
        if (y != nullptr) {
            sum.bindings.push_back({ w_n->id, 0, w_n->byte_count });
            sum.bindings.push_back({ counter, 0, sizeof(uint32_t) });
            sum.bindings.push_back({ y->id, 0, y->byte_count });
            sum.bindings.push_back({ y8, 0, y8_bytes });
        } else {
            for (int i = 0; i < 4; ++i) {
                sum.bindings.push_back({ result->id, 0, result->byte_count });
            }
        }
        match.covered_nodes = std::move(cover.nodes);
        match.dispatches.push_back(std::move(sh));
        match.dispatches.push_back(std::move(sum));
        return true;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kTailKernel);
    dispatch.kernel.integer_parameters.emplace("n_embd", n_embd);
    dispatch.kernel.integer_parameters.emplace("n_used", n_used);
    dispatch.kernel.integer_parameters.emplace("k_shared", w_d->ne[0]);
    dispatch.kernel.integer_parameters.emplace("flags", 1 | (residual != nullptr ? 2 : 0) | (y != nullptr ? 4 : 0));
    dispatch.kernel.integer_parameters.emplace("eps", y != nullptr ? float_bits(n_np->eps) : 0);
    dispatch.bindings.push_back({ experts->storage_root, experts->storage_offset, experts->byte_count });
    dispatch.bindings.push_back({ route_w->storage_root, route_w->storage_offset, route_w->byte_count });
    dispatch.bindings.push_back({ act->storage_root, act->storage_offset, act->byte_count });
    dispatch.bindings.push_back({ w_d->id, 0, w_d->byte_count });
    const Value * residual_binding = residual != nullptr ? residual : act;  // unread without flag 2
    dispatch.bindings.push_back(
        { residual_binding->storage_root, residual_binding->storage_offset, residual_binding->byte_count });
    dispatch.bindings.push_back({ result->id, 0, result->byte_count });
    if (y != nullptr) {
        dispatch.bindings.push_back({ w_n->id, 0, w_n->byte_count });
        dispatch.bindings.push_back({ counter, 0, sizeof(uint32_t) });
        dispatch.bindings.push_back({ y->id, 0, y->byte_count });
        dispatch.bindings.push_back({ y8, 0, y8_bytes });
    } else {  // unread without flag 4
        for (int i = 0; i < 4; ++i) {
            dispatch.bindings.push_back({ result->id, 0, result->byte_count });
        }
    }
    match.covered_nodes = std::move(cover.nodes);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_tail(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_tail_impl(context, match, false);
}

bool match_tail_split(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_tail_impl(context, match, true);
}

bool launch_sum(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_embd");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + 255) / 256), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool launch_tail(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_embd");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + 15) / 16), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

// ---------------------------------------------------------------------------------------------
bool match_norm(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || root->op != GGML_OP_RMS_NORM || root->inputs.size() != 1) {
        return false;
    }
    const RmsNormParams * rp = op_params_as<RmsNormParams>(root->params);
    const Value *         x  = value_of(graph, root->inputs[0]);
    if (rp == nullptr || x == nullptr || x->type != GGML_TYPE_F32 || !x->contiguous || x->ne[1] != 1 ||
        x->ne[2] != 1 || x->ne[3] != 1 || x->ne[0] % 128 != 0 || x->ne[0] > 4096 || !ready(context, x->id)) {
        return false;
    }
    const int64_t n  = x->ne[0];
    const auto &  rc = graph.index().consumers(root->output);
    if (rc.size() != 1 || rc.front()->op != GGML_OP_MUL || rc.front()->inputs.size() != 2 ||
        rc.front()->inputs[0] != root->output) {
        return false;
    }
    const GraphNode * mul = rc.front();
    const Value *     w   = value_of(graph, mul->inputs[1]);
    const Value *     y   = value_of(graph, mul->output);
    if (!is_f32_vector(w, n) || !ready(context, w->id) || !is_f32_vector(y, n) || y->alias_source.value >= 0) {
        return false;
    }
    // consumers: an f32 router MUL_MAT feeding SIGMOID, and at least one Q4_K / Q5_K MUL_MAT
    bool router = false, kquant = false;
    for (const GraphNode * c : graph.index().consumers(y->id)) {
        if (c->op != GGML_OP_MUL_MAT || c->inputs.size() != 2 || c->inputs[1] != y->id) {
            continue;
        }
        const Value * cw = value_of(graph, c->inputs[0]);
        if (cw == nullptr) {
            continue;
        }
        if (cw->type == GGML_TYPE_F32) {
            const auto & cc = graph.index().consumers(c->output);
            const UnaryParams * up = cc.size() == 1 && cc.front()->op == GGML_OP_UNARY ?
                                         op_params_as<UnaryParams>(cc.front()->params) :
                                         nullptr;
            router |= up != nullptr && up->op == UnaryKind::Sigmoid;
        } else if (cw->type == GGML_TYPE_Q4_K || cw->type == GGML_TYPE_Q5_K) {
            kquant = true;
        }
    }
    if (!router || !kquant) {
        return false;
    }
    Cover cover;
    cover.compute(context, root);
    cover.compute(context, mul);
    if (!cover.ok || !consumed_inside(context, cover, root->output)) {
        return false;
    }
    const size_t  q8_bytes = static_cast<size_t>(n / 128) * 144;
    const ValueId q8(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                     static_cast<int32_t>(match.completion_counter_requests.size()));
    match.transients.push_back({ q8, "hip.glm_moe.norm_q8_1_x4", q8_bytes, 256 });
    Status status;
    if (!match.metadata.append_alternate_value({ y->id, q8, GGML_TYPE_Q8_1, q8_bytes, "hip.glm_moe.norm_q8_1_x4" },
                                               status)) {
        match.status.append(status);
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kNormKernel);
    dispatch.kernel.integer_parameters.emplace("n", n);
    dispatch.kernel.integer_parameters.emplace("eps", float_bits(rp->eps));
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, x->byte_count });
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back({ y->id, 0, y->byte_count });
    dispatch.bindings.push_back({ q8, 0, q8_bytes });
    match.covered_nodes = std::move(cover.nodes);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool launch_norm(const std::map<std::string, int64_t> &, HipLaunchGeometry & geometry) {
    geometry.workgroup_count = { 1, 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

}  // namespace

void register_hip_glm_moe_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("glm_moe_decode")) {
        return;
    }
    register_checked_hip_kernel({
        "glm_moe_router_f32",
        "glm_moe_decode",
        { { "x", ResourceAccess::Read },
          { "w_r", ResourceAccess::Read },
          { "bias", ResourceAccess::Read },
          { "counter", ResourceAccess::ReadWrite },
          { "logits", ResourceAccess::ReadWrite },
          { "order", ResourceAccess::Write },
          { "weights", ResourceAccess::Write } },
        { "k", "n_expert", "n_used", "clamp_lo", "clamp_hi", "scale", "scale_bias" },
        { "n_expert" },
        launch_router,
    });
    register_checked_hip_kernel({
        "glm_moe_tail_q6_k",
        "glm_moe_decode",
        { { "experts", ResourceAccess::Read },
          { "route_w", ResourceAccess::Read },
          { "act", ResourceAccess::Read },
          { "w_d", ResourceAccess::Read },
          { "residual", ResourceAccess::Read },
          { "out", ResourceAccess::ReadWrite },
          { "w_norm", ResourceAccess::Read },
          { "counter", ResourceAccess::ReadWrite },
          { "y", ResourceAccess::Write },
          { "y_q8", ResourceAccess::Write } },
        { "n_embd", "n_used", "k_shared", "flags", "eps" },
        { "n_embd" },
        launch_tail,
    });
    if (hip_code_object_embedded("glm_norm_q8")) {
        register_checked_hip_kernel({
            "glm_norm_q8_f32",
            "glm_norm_q8",
            { { "x", ResourceAccess::Read },
              { "w", ResourceAccess::Read },
              { "y", ResourceAccess::Write },
              { "q8", ResourceAccess::Write } },
            { "n", "eps" },
            {},
            launch_norm,
        });
        registry.add({ "hip.glm_moe.norm", GGML_OP_RMS_NORM, DispatchMatchKind::Fused, 360, DispatchSource::Common,
                       match_norm });
    }
    registry.add({ "hip.glm_moe.router", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 650, DispatchSource::Common,
                   match_router });
    register_checked_hip_kernel({
        "glm_moe_sum_f32",
        "glm_moe_decode",
        { { "experts", ResourceAccess::Read },
          { "route_w", ResourceAccess::Read },
          { "shared", ResourceAccess::Read },
          { "residual", ResourceAccess::Read },
          { "out", ResourceAccess::ReadWrite },
          { "w_norm", ResourceAccess::Read },
          { "counter", ResourceAccess::ReadWrite },
          { "y", ResourceAccess::Write },
          { "y_q8", ResourceAccess::Write } },
        { "n_embd", "n_used", "flags", "eps" },
        { "n_embd" },
        launch_sum,
    });
    registry.add({ "hip.glm_moe.tail_split", GGML_OP_MUL, DispatchMatchKind::Fused, 651, DispatchSource::Common,
                   match_tail_split });
    registry.add({ "hip.glm_moe.tail", GGML_OP_MUL, DispatchMatchKind::Fused, 650, DispatchSource::Common,
                   match_tail });
}

}  // namespace ggml::hrx
