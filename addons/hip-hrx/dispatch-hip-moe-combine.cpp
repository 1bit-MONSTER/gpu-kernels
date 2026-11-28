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

// MoE output combine on HRX (kernels/hrx_moe_combine.hip):
//   hip.moe_weighted_sum  root MUL(experts [n, R, T], weights [1, R, T]) whose output is read only
//                         through R row views summed by an ADD chain (llama.cpp build_moe_ffn):
//                         one dispatch for the MUL and the R - 1 ADDs.
//   hip.shexp_gate_add    root UNARY sigmoid(g [1, T]) -> MUL(shexp [n, T], .) -> ADD(moe, .): the
//                         gated shared expert of qwen3next / qwen35moe / qwen4exp.
// Both are rooted at the first node of the pattern; every other input is produced before it.
// GGML_HRX_HIP_MOE_COMBINE=0 turns them off.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "fn-graph.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr int64_t kThreads = 256;

bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_MOE_COMBINE");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

bool f32_rows(const Value & v) {
    if (v.type != GGML_TYPE_F32 || v.nb[0] != sizeof(float) || v.storage_offset % sizeof(float) != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.nb[i] % sizeof(float) != 0 || v.nb[i] / sizeof(float) > 0xFFFFFFFFu) {
            return false;
        }
    }
    return true;
}

int64_t s(const Value & v, int i) {
    return static_cast<int64_t>(v.nb[i] / sizeof(float));
}

bool launch_rows_tokens(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_size");
    const auto t = parameters.find("n_tokens");
    if (n == parameters.end() || t == parameters.end() || n->second <= 0 || t->second <= 0 || t->second > 65535) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kThreads - 1) / kThreads),
                                 static_cast<uint32_t>(t->second), 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

bool produced_before(const Graph & graph, ValueId v, size_t root_index) {
    const GraphNode * producer = graph.index().producer(v);
    size_t            idx      = 0;
    return producer == nullptr || (graph.index().node_index(producer, idx) && idx < root_index);
}

const GraphNode * only_consumer(const Graph & graph, ValueId v) {
    const std::vector<const GraphNode *> & c = graph.index().consumers(v);
    return c.size() == 1 ? c.front() : nullptr;
}

bool is_add(const GraphNode * n) {
    return n != nullptr && n->op == GGML_OP_ADD && n->inputs.size() == 2 && common_binary_node_is_add(*n);
}

bool is_mul(const GraphNode * n) {
    const BinaryParams * p = n ? op_params_as<BinaryParams>(n->params) : nullptr;
    return n != nullptr && n->op == GGML_OP_MUL && n->inputs.size() == 2 && (p == nullptr || p->op == BinaryKind::Mul);
}

bool match_moe_weighted_sum(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * mul   = context.root_node;
    if (!enabled() || !graph.has_index() || !is_mul(mul)) {
        return false;
    }
    const Value * y   = graph.values().find(mul->inputs[0]);
    const Value * w   = graph.values().find(mul->inputs[1]);
    const Value * yw  = graph.values().find(mul->output);
    if (y == nullptr || w == nullptr || yw == nullptr || !f32_rows(*y) || !f32_rows(*w) || !f32_rows(*yw)) {
        return false;
    }
    // Flash-Next only (fn-graph.h). Qwen3-Coder-30B-A3B also matched (dispatches 350 -> 343, tg128
    // 84.5 -> 89.1 on 2026-10-05): a candidate for its own, separately verified registration.
    if (!graph_has_hyperconnections(graph)) {
        return false;
    }
    const int64_t n = y->ne[0], routes = y->ne[1], nt = y->ne[2];
    if (routes < 2 || routes > 64 || y->ne[3] != 1 || w->ne[0] != 1 || w->ne[1] != routes || w->ne[2] != nt ||
        w->ne[3] != 1 || yw->ne != y->ne || nt > 65535) {
        return false;
    }
    const GraphNode * producer = graph.index().producer(y->id);
    if (producer == nullptr || producer->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    // every consumer of the weighted experts is a row view [n, T] of route r
    const std::vector<const GraphNode *> & views = graph.index().consumers(yw->id);
    if (views.size() != static_cast<size_t>(routes)) {
        return false;
    }
    std::vector<ValueId> view_of(routes, ValueId{});
    std::vector<bool>    seen(routes, false);
    for (const GraphNode * v : views) {
        if (v == nullptr || v->op != GGML_OP_VIEW || v->inputs.size() != 1) {
            return false;
        }
        const Value * vv = graph.values().find(v->output);
        if (vv == nullptr || vv->storage_root != yw->storage_root || vv->ne[0] != n || vv->ne[1] != nt ||
            vv->ne[2] != 1 || vv->ne[3] != 1 || vv->nb[0] != sizeof(float) || vv->nb[1] != yw->nb[2] ||
            vv->storage_offset < yw->storage_offset || (vv->storage_offset - yw->storage_offset) % yw->nb[1] != 0) {
            return false;
        }
        const size_t r = (vv->storage_offset - yw->storage_offset) / yw->nb[1];
        if (r >= static_cast<size_t>(routes) || seen[r]) {
            return false;
        }
        seen[r]    = true;
        view_of[r] = vv->id;
    }
    // ADD chain: a1 = v0 + v1, a_r = a_{r-1} + v_r
    std::vector<const GraphNode *> adds;
    ValueId                        acc = view_of[0];
    for (int64_t r = 1; r < routes; ++r) {
        const std::vector<const GraphNode *> & c = graph.index().consumers(acc);
        const GraphNode *                      a = nullptr;
        for (const GraphNode * cand : c) {
            if (is_add(cand) && ((cand->inputs[0] == acc && cand->inputs[1] == view_of[r]) ||
                                 (cand->inputs[1] == acc && cand->inputs[0] == view_of[r]))) {
                a = cand;
            }
        }
        if (a == nullptr || (r > 1 && c.size() != 1)) {
            return false;
        }
        adds.push_back(a);
        acc = a->output;
    }
    const Value * out = graph.values().find(acc);
    if (out == nullptr || !f32_rows(*out) || out->ne[0] != n || out->ne[1] != nt || out->storage_root == y->storage_root ||
        out->storage_root == w->storage_root) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_moe_weighted_sum"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_size", n);
    p.emplace("routes", routes);
    p.emplace("y_s1", s(*y, 1));
    p.emplace("y_s2", s(*y, 2));
    p.emplace("w_s1", s(*w, 1));
    p.emplace("w_s2", s(*w, 2));
    p.emplace("out_s1", s(*out, 1));
    p.emplace("n_tokens", nt);
    for (const Value * b : { y, w, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    if (!append_covered_node_index_once(graph, context.covered_nodes, mul, match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * a : adds) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, a, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_shexp_gate_add(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &       graph = context.graph;
    const GraphNode *   sig   = context.root_node;
    const UnaryParams * up    = sig ? op_params_as<UnaryParams>(sig->params) : nullptr;
    if (!enabled() || !graph.has_index() || sig == nullptr || sig->op != GGML_OP_UNARY || up == nullptr ||
        up->op != UnaryKind::Sigmoid || sig->inputs.size() != 1) {
        return false;
    }
    const GraphNode * mul = only_consumer(graph, sig->output);
    if (!is_mul(mul) || !graph_has_hyperconnections(graph)) {  // Flash-Next only (fn-graph.h)
        return false;
    }
    const ValueId     shexp_id = mul->inputs[0] == sig->output ? mul->inputs[1] : mul->inputs[0];
    const GraphNode * add      = only_consumer(graph, mul->output);
    if (!is_add(add)) {
        return false;
    }
    const ValueId moe_id = add->inputs[0] == mul->output ? add->inputs[1] : add->inputs[0];
    const Value * g      = graph.values().find(sig->inputs[0]);
    const Value * shexp  = graph.values().find(shexp_id);
    const Value * moe    = graph.values().find(moe_id);
    const Value * out    = graph.values().find(add->output);
    if (g == nullptr || shexp == nullptr || moe == nullptr || out == nullptr || !f32_rows(*g) || !f32_rows(*shexp) ||
        !f32_rows(*moe) || !f32_rows(*out)) {
        return false;
    }
    const int64_t n = shexp->ne[0], nt = shexp->ne[1];
    if (g->ne[0] != 1 || g->ne[1] != nt || g->ne[2] != 1 || g->ne[3] != 1 || shexp->ne[2] != 1 || shexp->ne[3] != 1 ||
        moe->ne != shexp->ne || out->ne != shexp->ne || nt > 65535 ||
        !produced_before(graph, shexp_id, context.root_index) || !produced_before(graph, moe_id, context.root_index)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_shexp_gate_add"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_size", n);
    p.emplace("moe_s1", s(*moe, 1));
    p.emplace("shexp_s1", s(*shexp, 1));
    p.emplace("g_s1", s(*g, 1));
    p.emplace("out_s1", s(*out, 1));
    p.emplace("n_tokens", nt);
    for (const Value * b : { moe, shexp, g, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    for (const GraphNode * nd : { sig, mul, add }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, nd, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_moe_combine_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_moe_combine")) {
        return;
    }
    static const std::vector<const char *> kWorkload = { "n_size", "n_tokens" };
    register_checked_hip_kernel({ "hrx_moe_weighted_sum",
                          "hrx_moe_combine",
                          { { "experts", ResourceAccess::Read }, { "weights", ResourceAccess::Read }, { "output", ResourceAccess::Write } },
                          { "n_size", "routes", "y_s1", "y_s2", "w_s1", "w_s2", "out_s1" },
                          kWorkload,
                          launch_rows_tokens });
    register_checked_hip_kernel({ "hrx_shexp_gate_add",
                          "hrx_moe_combine",
                          { { "moe", ResourceAccess::Read },
                            { "shexp", ResourceAccess::Read },
                            { "gate", ResourceAccess::Read },
                            { "output", ResourceAccess::Write } },
                          { "n_size", "moe_s1", "shexp_s1", "g_s1", "out_s1" },
                          kWorkload,
                          launch_rows_tokens });
    registry.add({ "hip.moe_weighted_sum", GGML_OP_MUL, DispatchMatchKind::Fused, 400, DispatchSource::Common,
                   match_moe_weighted_sum });
    registry.add({ "hip.shexp_gate_add", GGML_OP_UNARY, DispatchMatchKind::Fused, 400, DispatchSource::Common,
                   match_shexp_gate_add });
}

}  // namespace ggml::hrx
