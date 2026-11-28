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

// One-token MUL_MAT_ID with one routed expert (top-1 MoE: ZAYA1) on the HIP kernels in
// kernels/moe_top1_q8.hip, with block_q8_1_x4 activations:
//
//   hip.moe_top1.swiglu  MUL_MAT_ID(stacked gate_up, x) -> views gate | up -> SWIGLU   (Q4_K, Q8_0, Q4_0, IQ4_XS)
//                        one dispatch; publishes the SWIGLU output as a q8_1_x4 alternate when a
//                        Q4_K / Q6_K MUL_MAT_ID reads it
//   hip.moe_top1.down    MUL_MAT_ID(w, x) [-> MUL(., routing weight [1])]               (Q4_K, Q6_K, Q8_0, Q4_0, IQ4_XS)
//                        [-> ZAYA's skip-slot keep and post-MoE residual scale, see ResidualEpilogue,
//                            and the next layer's attention residual side]
//
// The activation comes from common_prepare_q8_1_x4_input (a published alternate or a standalone
// quantize). GGML_HRX_DISABLE_DISPATCH=hip.moe_top1 turns both off.
//
// Weights: Q4_K, and since 2026-10-24 Q8_0 / Q4_0 / IQ4_XS (kernels/zaya_fmt.h; ZAYA1-8B Q8_0, Q4_0 and IQ4_XS
// files): before that those files ran their one-token layers on ~47 generic dispatches per layer instead of ~9.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"
#include "zaya-decode-dispatches.h"

#include "ggml.h"

#include <cstdint>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kSwiGLUQ4K = "moe_top1_swiglu_q4k";
constexpr const char * kDownQ4K   = "moe_top1_down_q4k";
constexpr const char * kDownQ6K   = "moe_top1_down_q6k";
constexpr const char * kDownResQ4K = "moe_top1_down_res_q4k";
constexpr const char * kDownResQ6K = "moe_top1_down_res_q6k";
// Q8_0 / Q4_0 / IQ4_XS experts (kernels/zaya_fmt.h), at the Q4_K geometry; zaya_weight_index order (1..3)
constexpr const char * kSwiGLUFmt[]  = { kSwiGLUQ4K, "moe_top1_swiglu_q80", "moe_top1_swiglu_q40", "moe_top1_swiglu_iq4xs" };
constexpr const char * kDownFmt[]    = { kDownQ4K, "moe_top1_down_q80", "moe_top1_down_q40", "moe_top1_down_iq4xs" };
constexpr const char * kDownResFmt[] = { kDownResQ4K, "moe_top1_down_res_q80", "moe_top1_down_res_q40",
                                         "moe_top1_down_res_iq4xs" };

// Rows per workgroup and threads, as compiled in moe_top1_q8.hip (RPW * WAVES, 32 * WAVES).
constexpr int64_t kSwiGLURows = 32, kSwiGLUThreads = 512;
constexpr int64_t kDownQ4KRows = 16, kDownQ4KThreads = 256;
constexpr int64_t kDownQ6KRows = 32, kDownQ6KThreads = 512;

bool launch_top1(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n       = parameters.find("output_size");
    const auto rows    = parameters.find("rows_per_workgroup");
    const auto threads = parameters.find("threads");
    if (n == parameters.end() || rows == parameters.end() || threads == parameters.end() || rows->second <= 0 ||
        n->second <= 0 || n->second % rows->second != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(n->second / rows->second), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(threads->second), 1, 1 };
    return true;
}

bool distinct(const Value & a, const Value & b) {
    return a.id != b.id && a.storage != b.storage;
}

// One token, one route, a K-quant weight whose rows split into whole 256-value blocks.
bool admit(const CommonMulMatIdMatch & m) {
    return m.matched() && m.token_count == 1 && m.route_count == 1 && m.input_route_count == 1 &&
           m.input_size % 256 == 0 && m.input_size <= (1 << 20) && m.route_ids->nb[0] == sizeof(int32_t) &&
           m.weight->alias_source.value < 0 && distinct(*m.weight, *m.output) && distinct(*m.input, *m.output);
}

const char * down_symbol(ggml_type type, int64_t & rows, int64_t & threads) {
    if (type == GGML_TYPE_Q4_K) {
        rows    = kDownQ4KRows;
        threads = kDownQ4KThreads;
        return kDownQ4K;
    }
    if (type == GGML_TYPE_Q6_K) {
        rows    = kDownQ6KRows;
        threads = kDownQ6KThreads;
        return kDownQ6K;
    }
    const int f = zaya_weight_index(type);
    if (f > 0) {
        rows    = kDownQ4KRows;
        threads = kDownQ4KThreads;
        return kDownFmt[f];
    }
    return nullptr;
}

bool has_top1_q8_consumer(const Graph & graph, const Value & output) {
    for (const GraphNode * consumer : graph.index().consumers(output.id)) {
        if (consumer == nullptr || consumer->op != GGML_OP_MUL_MAT_ID || consumer->inputs.size() != 3 ||
            consumer->inputs[1] != output.id) {
            continue;
        }
        const Value * weight = common_graph_value(graph, consumer->inputs[0]);
        if (weight != nullptr && (weight->type == GGML_TYPE_Q6_K || zaya_weight_index(weight->type) >= 0)) {
            return true;
        }
    }
    return false;
}

bool match_top1_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch m = common_match_mul_mat_id_any_format(graph, context.root_node, context.plan);
    if (!admit(m) || zaya_weight_index(m.weight->type) < 0 || m.output_size % 2 != 0) {
        return false;
    }
    const int64_t n = m.output_size / 2;
    if (n % kSwiGLURows != 0 || n % 128 != 0) {
        return false;
    }
    // MUL_MAT_ID -> two views (gate = first half, up = second half) -> one SWIGLU
    const std::vector<const GraphNode *> & views = graph.index().consumers(m.output->id);
    if (views.size() != 2) {
        return false;
    }
    const GraphNode * glu = nullptr;
    const GraphNode * gate_view = nullptr;
    const GraphNode * up_view   = nullptr;
    for (const GraphNode * v : views) {
        if (v == nullptr || !is_layout_alias_node(graph, *v)) {
            return false;
        }
        const Value * vv = common_graph_value(graph, v->output);
        const std::vector<const GraphNode *> & c = graph.index().consumers(v->output);
        if (vv == nullptr || vv->ne[0] != n || vv->ne[1] != 1 || vv->ne[2] != 1 || vv->ne[3] != 1 || c.size() != 1 ||
            c.front() == nullptr) {
            return false;
        }
        if (glu != nullptr && c.front() != glu) {
            return false;
        }
        glu = c.front();
        if (vv->storage_offset == m.output->storage_offset) {
            gate_view = v;
        } else if (vv->storage_offset == m.output->storage_offset + static_cast<size_t>(n) * sizeof(float)) {
            up_view = v;
        }
    }
    if (glu == nullptr || gate_view == nullptr || up_view == nullptr || glu->op != GGML_OP_GLU ||
        glu->inputs.size() != 2 || !common_mul_mat_id_is_swiglu_params(glu->params) ||
        glu->inputs[0] != gate_view->output || glu->inputs[1] != up_view->output) {
        return false;
    }
    if (const GluParams * params = op_params_as<GluParams>(glu->params); params != nullptr && params->swapped) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous || output->element_count != n ||
        output->alias_source.value >= 0 || !distinct(*output, *m.input) || !distinct(*output, *m.weight)) {
        return false;
    }
    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *m.input, m.input_size, 1, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    const bool   publish_q8 = has_top1_q8_consumer(graph, *output);
    const size_t q8_bytes   = ggml_row_size(GGML_TYPE_Q8_1, n);

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kSwiGLUFmt[zaya_weight_index(m.weight->type)]));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("input_size", m.input_size);
    p.emplace("output_size", n);
    p.emplace("expert_count", m.expert_count);
    p.emplace("up_offset_rows", n);
    p.emplace("expert_rows", m.output_size);
    p.emplace("publish_q8", publish_q8 ? 1 : 0);
    p.emplace("rows_per_workgroup", kSwiGLURows);
    p.emplace("threads", kSwiGLUThreads);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
    dispatch.bindings.push_back({ m.route_ids->id, 0, sizeof(int32_t) });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    const ValueId q8_output(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    const char *  q8_name = publish_q8 ? "hip.moe_top1.swiglu.q8_1_x4" : "hip.moe_top1.swiglu.q8_unused";
    if (publish_q8) {
        Status status;
        if (!match.metadata.append_alternate_value({ output->id, q8_output, GGML_TYPE_Q8_1, q8_bytes, q8_name },
                                                   status)) {
            match.status.append(status);
            return false;
        }
    }
    match.transients.push_back({ q8_output, q8_name, q8_bytes, 256 });
    dispatch.bindings.push_back({ q8_output, 0, q8_bytes });
    for (const GraphNode * node : { context.root_node, gate_view, up_view, glu }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// ZAYA's post-MoE residual scaling after the routing-weight MUL (src/models/zaya.cpp):
//   out = ADD(MUL(ADD(MUL(CONT(VIEW(weighted)), keep), b1), s1), MUL(ADD(res, b2), s2))
// keep is one f32; b1, s1, b2, s2, res are f32 [N]. Every intermediate is read only inside.
struct ResidualEpilogue {
    std::vector<const GraphNode *> nodes;
    const Value * keep = nullptr;
    const Value * b1 = nullptr;
    const Value * s1 = nullptr;
    const Value * res = nullptr;
    const Value * b2 = nullptr;
    const Value * s2 = nullptr;
    const Value * out = nullptr;
    bool          rr_ready = false;  // (res + b2) * s2 already computed elsewhere: res is that value
    // the next layer's attention residual side, MUL(ADD(out, b3), s3), when still free
    std::vector<const GraphNode *> next_nodes;
    const Value * b3 = nullptr;
    const Value * s3 = nullptr;
    const Value * rr3 = nullptr;
};

void match_next_residual(const Graph & graph, const std::vector<bool> & covered, ResidualEpilogue & e, int64_t n) {
    const auto free_node = [&](const GraphNode * node) {
        size_t index = 0;
        return node != nullptr && graph.index().node_index(node, index) && index < covered.size() && !covered[index];
    };
    const auto vec = [&](ValueId id) -> const Value * {
        const Value * v = common_graph_value(graph, id);
        return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n ? v : nullptr;
    };
    for (const GraphNode * add : graph.index().consumers(e.out->id)) {
        if (!free_node(add) || !common_binary_node_is_add(*add) || add->inputs.size() != 2 || add->inputs[0] != e.out->id ||
            vec(add->inputs[1]) == nullptr) {
            continue;
        }
        const auto & c = graph.index().consumers(add->output);
        const GraphNode * mul = c.size() == 1 ? c.front() : nullptr;
        if (!free_node(mul) || !common_binary_node_is_mul(*mul) || mul->inputs[0] != add->output ||
            vec(mul->inputs[1]) == nullptr || vec(mul->output) == nullptr || vec(mul->output)->alias_source.value >= 0) {
            continue;
        }
        e.b3 = vec(add->inputs[1]);
        e.s3 = vec(mul->inputs[1]);
        e.rr3 = vec(mul->output);
        e.next_nodes = { add, mul };
        return;
    }
}

bool match_residual_epilogue(const Graph & graph, const std::vector<bool> & covered, ValueId weighted, int64_t n,
                             ResidualEpilogue & e) {
    const auto is_covered = [&](const GraphNode * node) {
        size_t index = 0;
        return graph.index().node_index(node, index) && index < covered.size() && covered[index];
    };
    const auto only = [&](ValueId id) -> const GraphNode * {
        const auto & c = graph.index().consumers(id);
        return c.size() == 1 ? c.front() : nullptr;
    };
    const auto vec = [&](ValueId id, int64_t count) -> const Value * {
        const Value * v = common_graph_value(graph, id);
        return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == count ? v : nullptr;
    };
    const GraphNode * view = only(weighted);
    if (view == nullptr || !is_layout_alias_node(graph, *view)) {
        return false;
    }
    const GraphNode * cont = only(view->output);
    if (cont == nullptr || cont->op != GGML_OP_CONT) {
        return false;
    }
    const GraphNode * mk = only(cont->output);
    if (mk == nullptr || !common_binary_node_is_mul(*mk) || mk->inputs[0] != cont->output ||
        (e.keep = vec(mk->inputs[1], 1)) == nullptr) {
        return false;
    }
    const GraphNode * a1 = only(mk->output);
    if (a1 == nullptr || !common_binary_node_is_add(*a1) || a1->inputs[0] != mk->output ||
        (e.b1 = vec(a1->inputs[1], n)) == nullptr) {
        return false;
    }
    const GraphNode * m1 = only(a1->output);
    if (m1 == nullptr || !common_binary_node_is_mul(*m1) || m1->inputs[0] != a1->output ||
        (e.s1 = vec(m1->inputs[1], n)) == nullptr) {
        return false;
    }
    const GraphNode * sum = only(m1->output);
    if (sum == nullptr || !common_binary_node_is_add(*sum) || sum->inputs[0] != m1->output) {
        return false;
    }
    const GraphNode * m2 = graph.index().producer(sum->inputs[1]);
    if (m2 == nullptr || !common_binary_node_is_mul(*m2) || only(m2->output) != sum ||
        (e.s2 = vec(m2->inputs[1], n)) == nullptr) {
        return false;
    }
    e.out = vec(sum->output, n);
    if (e.out == nullptr || e.out->alias_source.value >= 0) {
        return false;
    }
    // The residual side is ready as soon as the attention residual is, so the graph traversal
    // often reaches it (and another matcher takes it) before the experts: then read its result.
    if (is_covered(m2)) {
        e.rr_ready = true;
        e.res = vec(m2->output, n);
        e.b2 = e.s2 = e.res;
        e.nodes = { view, cont, mk, a1, m1, sum };
        return e.res != nullptr;
    }
    const GraphNode * a2 = graph.index().producer(m2->inputs[0]);
    if (a2 == nullptr || !common_binary_node_is_add(*a2) || only(a2->output) != m2 || is_covered(a2) ||
        (e.res = vec(a2->inputs[0], n)) == nullptr || (e.b2 = vec(a2->inputs[1], n)) == nullptr) {
        return false;
    }
    e.nodes = { view, cont, mk, a1, m1, a2, m2, sum };
    return true;
}

bool match_top1_down(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch m = common_match_mul_mat_id_any_format(graph, context.root_node, context.plan);
    int64_t rows = 0, threads = 0;
    const char * symbol = admit(m) ? down_symbol(m.weight->type, rows, threads) : nullptr;
    if (symbol == nullptr || m.output_size % rows != 0) {
        return false;
    }
    // Optional MUL by the routing weight (a single f32), which the kernel applies to its output.
    const GraphNode * mul    = nullptr;
    const Value *     scale  = nullptr;
    const Value *     output = m.output;
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(m.output->id);
    if (consumers.size() == 1 && consumers.front() != nullptr && common_binary_node_is_mul(*consumers.front()) &&
        consumers.front()->inputs.size() == 2 && consumers.front()->inputs[0] == m.output->id) {
        const Value * s = common_graph_value(graph, consumers.front()->inputs[1]);
        const Value * o = common_graph_value(graph, consumers.front()->output);
        if (s != nullptr && s->type == GGML_TYPE_F32 && s->element_count == 1 && o != nullptr &&
            o->type == GGML_TYPE_F32 && o->contiguous && o->element_count == m.output_size &&
            o->alias_source.value < 0 && distinct(*o, *m.input) && distinct(*o, *m.weight)) {
            if (zaya_value_ready(context, s)) {
                mul    = consumers.front();
                scale  = s;
                output = o;
            }
        }
    }
    ResidualEpilogue epi;
    // the epilogue reads keep and the residual: both must be computed before this dispatch
    const bool with_epilogue = mul != nullptr &&
                               match_residual_epilogue(graph, context.covered_nodes, mul->output, m.output_size, epi) &&
                               zaya_value_ready(context, epi.keep) && zaya_value_ready(context, epi.res);
    if (with_epilogue) {
        match_next_residual(graph, context.covered_nodes, epi, m.output_size);
    }
    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *m.input, m.input_size, 1, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    if (with_epilogue) {
        Dispatch dispatch;
        dispatch.kernel = make_kernel_specialization(
            hip_kernel_ref(m.weight->type == GGML_TYPE_Q6_K ? kDownResQ6K : kDownResFmt[zaya_weight_index(m.weight->type)]));
        auto & p = dispatch.kernel.integer_parameters;
        p.emplace("input_size", m.input_size);
        p.emplace("output_size", m.output_size);
        p.emplace("expert_count", m.expert_count);
        p.emplace("rr_ready", epi.rr_ready ? 1 : 0);
        p.emplace("with_next", epi.rr3 != nullptr ? 1 : 0);
        p.emplace("rows_per_workgroup", rows);
        p.emplace("threads", threads);
        dispatch.bindings.push_back(activation);
        dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
        dispatch.bindings.push_back({ m.route_ids->id, 0, sizeof(int32_t) });
        for (const Value * v : { scale, epi.keep, epi.b1, epi.s1, epi.res, epi.b2, epi.s2, epi.out }) {
            dispatch.bindings.push_back({ v->id, 0, v->byte_count });
        }
        if (epi.rr3 != nullptr) {
            for (const Value * v : { epi.b3, epi.s3, epi.rr3 }) {
                dispatch.bindings.push_back({ v->id, 0, v->byte_count });
            }
        } else {  // never touched: b1, s1 for the reads, a scratch for the write
            dispatch.bindings.push_back({ epi.b1->id, 0, epi.b1->byte_count });
            dispatch.bindings.push_back({ epi.s1->id, 0, epi.s1->byte_count });
            const ValueId scratch(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
            const size_t  bytes = static_cast<size_t>(m.output_size) * sizeof(float);
            match.transients.push_back({ scratch, "hip.moe_top1.rr3_unused", bytes, 256 });
            dispatch.bindings.push_back({ scratch, 0, bytes });
        }
        std::vector<const GraphNode *> nodes = { context.root_node, mul };
        nodes.insert(nodes.end(), epi.nodes.begin(), epi.nodes.end());
        nodes.insert(nodes.end(), epi.next_nodes.begin(), epi.next_nodes.end());
        for (const GraphNode * node : nodes) {
            if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
                return false;
            }
        }
        match.dispatches.push_back(std::move(dispatch));
        return true;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("input_size", m.input_size);
    p.emplace("output_size", m.output_size);
    p.emplace("expert_count", m.expert_count);
    p.emplace("use_scale", mul != nullptr ? 1 : 0);
    p.emplace("rows_per_workgroup", rows);
    p.emplace("threads", threads);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
    dispatch.bindings.push_back({ m.route_ids->id, 0, sizeof(int32_t) });
    // without a MUL the kernel never reads its scale binding; give it the ids then
    dispatch.bindings.push_back(scale != nullptr ? DispatchBinding{ scale->id, 0, sizeof(float) } :
                                                   DispatchBinding{ m.route_ids->id, 0, sizeof(int32_t) });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node, match.covered_nodes) ||
        (mul != nullptr && !append_covered_node_index_once(graph, context.covered_nodes, mul, match.covered_nodes))) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_moe_top1_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("moe_top1_q8")) {
        return;
    }
    for (const char * symbol : kSwiGLUFmt) {
    register_checked_hip_kernel({ symbol,
                          "moe_top1_q8",
                          { { "activation", ResourceAccess::Read },
                            { "weight", ResourceAccess::Read },
                            { "route_ids", ResourceAccess::Read },
                            { "output", ResourceAccess::Write },
                            { "q8_output", ResourceAccess::Write } },
                          { "input_size", "output_size", "expert_count", "up_offset_rows", "expert_rows", "publish_q8" },
                          { "output_size", "rows_per_workgroup", "threads" },
                          launch_top1 });
    }
    for (const char * symbol : { kDownQ4K, kDownQ6K, kDownFmt[1], kDownFmt[2], kDownFmt[3] }) {
        register_checked_hip_kernel({ symbol,
                              "moe_top1_q8",
                              { { "activation", ResourceAccess::Read },
                                { "weight", ResourceAccess::Read },
                                { "route_ids", ResourceAccess::Read },
                                { "scale", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "input_size", "output_size", "expert_count", "use_scale" },
                              { "output_size", "rows_per_workgroup", "threads" },
                              launch_top1 });
    }
    for (const char * symbol : { kDownResQ4K, kDownResQ6K, kDownResFmt[1], kDownResFmt[2], kDownResFmt[3] }) {
        register_checked_hip_kernel({ symbol,
                              "moe_top1_q8",
                              { { "activation", ResourceAccess::Read },
                                { "weight", ResourceAccess::Read },
                                { "route_ids", ResourceAccess::Read },
                                { "scale", ResourceAccess::Read },
                                { "keep", ResourceAccess::Read },
                                { "b1", ResourceAccess::Read },
                                { "s1", ResourceAccess::Read },
                                { "residual", ResourceAccess::Read },
                                { "b2", ResourceAccess::Read },
                                { "s2", ResourceAccess::Read },
                                { "output", ResourceAccess::Write },
                                { "b3", ResourceAccess::Read },
                                { "s3", ResourceAccess::Read },
                                { "rr3", ResourceAccess::Write } },
                              { "input_size", "output_size", "expert_count", "rr_ready", "with_next" },
                              { "output_size", "rows_per_workgroup", "threads" },
                              launch_top1 });
    }
    // Above hip.moe_decode (220 / 160, which declines one route) and the Loom decode GEMV (150).
    registry.add({ "hip.moe_top1.swiglu", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 700, DispatchSource::Common,
                   match_top1_swiglu });
    registry.add({ "hip.moe_top1.down", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 690, DispatchSource::Common,
                   match_top1_down });
}

}  // namespace ggml::hrx
