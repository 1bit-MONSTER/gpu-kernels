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

// Matcher for kernels/q36_gdn_decode.hip: one decode token of a gated-delta-net layer
// (qwen35moe / qwen3next linear attention), rooted at the query L2_NORM:
//
//   qn = L2_NORM(q), kn = L2_NORM(k)
//   gate = RESHAPE(MUL(SOFTPLUS(ADD(RESHAPE(alpha_raw), dt_bias)), ssm_a))
//   beta = SIGMOID(RESHAPE(beta_raw))
//   y = GATED_DELTA_NET(qn, kn, v, gate, beta, state)            one token, one sequence, K = 1
//   CPY(VIEW(y, new state), cache view)
//   out = MUL(MUL(RMS_NORM(VIEW(y, attention)), norm_w), SILU(RESHAPE(z)))
//
// The kernel writes the new state into the cache view and `out`, at the root's position, so
// every input must already be computed (producer covered) and nothing scheduled between the
// root and the last covered node may touch the cache or `out`. GGML_HRX_DISABLE_DISPATCH=hip.q36
// turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "ggml.h"

#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kGdnDecodeKernel = hip_kernel_ref("q36_gdn_decode_f32");
constexpr int64_t          kWidth           = 128;

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           context.covered_nodes[index];
}

bool ready(const DispatchMatchContext & context, ValueId id) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(graph, *producer)) {
            return covered(context, producer);
        }
        if (producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
    return consumers.size() == 1 ? consumers.front() : nullptr;
}

const GraphNode * producer_op(const Graph & graph, ValueId id, ggml_op op) {
    const GraphNode * producer = graph.index().producer(id);
    return producer != nullptr && producer->op == op ? producer : nullptr;
}

bool is_unary(const GraphNode * node, UnaryKind kind) {
    if (node == nullptr || node->op != GGML_OP_UNARY || node->inputs.size() != 1) {
        return false;
    }
    const UnaryParams * params = op_params_as<UnaryParams>(node->params);
    return params != nullptr && params->op == kind;
}

bool packed_f32(const Value * v, int64_t elements) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == elements;
}

bool overlaps(const Value & a, const Value & b) {
    if (a.byte_count == 0 || b.byte_count == 0 || a.storage != b.storage) {
        return false;
    }
    return a.storage_offset < b.storage_offset + b.byte_count && b.storage_offset < a.storage_offset + a.byte_count;
}

uint32_t float_bits(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

bool launch_gdn_decode(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto heads = parameters.find("head_count");
    if (heads == parameters.end() || heads->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(heads->second), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_gdn_decode(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || !graph.has_index() || root->op != GGML_OP_L2_NORM || root->inputs.size() != 1) {
        return false;
    }
    const GraphNode * gdn = only_consumer(graph, root->output);
    if (gdn == nullptr || gdn->op != GGML_OP_GATED_DELTA_NET || gdn->inputs.size() != 6 ||
        gdn->inputs[0] != root->output) {
        return false;
    }
    const Value * q     = common_graph_value(graph, root->inputs[0]);
    const Value * qn    = common_graph_value(graph, root->output);
    const Value * kn    = common_graph_value(graph, gdn->inputs[1]);
    const Value * v     = common_graph_value(graph, gdn->inputs[2]);
    const Value * state = common_graph_value(graph, gdn->inputs[5]);
    const Value * y     = common_graph_value(graph, gdn->output);
    if (q == nullptr || qn == nullptr || kn == nullptr || v == nullptr || state == nullptr || y == nullptr) {
        return false;
    }
    const int64_t heads   = v->ne[1];
    const int64_t q_heads = q->ne[1];
    // one token, one sequence, 128-wide heads, packed rows
    if (v->type != GGML_TYPE_F32 || v->ne[0] != kWidth || v->ne[2] != 1 || v->ne[3] != 1 || v->nb[0] != 4 ||
        v->nb[1] != kWidth * 4 || q->type != GGML_TYPE_F32 || q->ne[0] != kWidth || q->ne[2] != 1 ||
        q->ne[3] != 1 || q->nb[0] != 4 || q->nb[1] != kWidth * 4 || q_heads < 1 || heads < 1 || heads > 1024 ||
        heads % q_heads != 0 || !common_same_shape(*q, *kn) || !packed_f32(state, kWidth * kWidth * heads) ||
        y->type != GGML_TYPE_F32 || y->ne[0] != kWidth * heads || y->ne[1] != 1 + kWidth || y->ne[2] != 1 ||
        y->ne[3] != 1) {
        return false;
    }
    const GraphNode * k_norm = producer_op(graph, gdn->inputs[1], GGML_OP_L2_NORM);
    if (k_norm == nullptr || k_norm->inputs.size() != 1 || only_consumer(graph, kn->id) != gdn) {
        return false;
    }
    const Value *       k        = common_graph_value(graph, k_norm->inputs[0]);
    const RmsNormParams * q_eps  = op_params_as<RmsNormParams>(root->params);
    const RmsNormParams * k_eps  = op_params_as<RmsNormParams>(k_norm->params);
    if (k == nullptr || !common_same_shape(*k, *q) || k->nb[0] != 4 || k->nb[1] != kWidth * 4 || q_eps == nullptr ||
        k_eps == nullptr || q_eps->eps != k_eps->eps) {
        return false;
    }
    // gate = RESHAPE(MUL(SOFTPLUS(ADD(RESHAPE(alpha_raw), dt_bias)), ssm_a))
    const GraphNode * gate_reshape = producer_op(graph, gdn->inputs[3], GGML_OP_RESHAPE);
    const GraphNode * gate_mul = gate_reshape ? producer_op(graph, gate_reshape->inputs[0], GGML_OP_MUL) : nullptr;
    if (gate_mul == nullptr || !common_binary_node_is_mul(*gate_mul)) {
        return false;
    }
    const GraphNode * softplus = graph.index().producer(gate_mul->inputs[0]);
    if (!is_unary(softplus, UnaryKind::SoftPlus)) {
        return false;
    }
    const GraphNode * add_bias = producer_op(graph, softplus->inputs[0], GGML_OP_ADD);
    if (add_bias == nullptr || !common_binary_node_is_add(*add_bias)) {
        return false;
    }
    const Value * alpha   = common_graph_value(graph, add_bias->inputs[0]);
    const Value * dt_bias = common_graph_value(graph, add_bias->inputs[1]);
    const Value * ssm_a   = common_graph_value(graph, gate_mul->inputs[1]);
    // beta = SIGMOID(RESHAPE(beta_raw))
    const GraphNode * sigmoid = graph.index().producer(gdn->inputs[4]);
    if (!is_unary(sigmoid, UnaryKind::Sigmoid)) {
        return false;
    }
    const Value * beta_raw = common_graph_value(graph, sigmoid->inputs[0]);
    if (!packed_f32(alpha, heads) || !packed_f32(dt_bias, heads) || !packed_f32(ssm_a, heads) ||
        !packed_f32(beta_raw, heads)) {
        return false;
    }
    for (const GraphNode * node : { softplus, add_bias, gate_mul, gate_reshape, sigmoid }) {
        if (only_consumer(graph, node->output) == nullptr) {
            return false;
        }
    }
    // outputs: VIEW(y) -> CPY into the cache, VIEW(y) -> RMS_NORM
    const std::vector<const GraphNode *> & y_consumers = graph.index().consumers(y->id);
    if (y_consumers.size() != 2) {
        return false;
    }
    const GraphNode * state_view = nullptr;
    const GraphNode * attn_view  = nullptr;
    for (const GraphNode * view : y_consumers) {
        const Value * out = view != nullptr && view->op == GGML_OP_VIEW ? common_graph_value(graph, view->output) : nullptr;
        if (out == nullptr || out->storage != y->storage) {
            return false;
        }
        if (out->storage_offset == y->storage_offset + kWidth * heads * 4 && packed_f32(out, kWidth * kWidth * heads)) {
            state_view = view;
        } else if (out->storage_offset == y->storage_offset && packed_f32(out, kWidth * heads)) {
            attn_view = view;
        }
    }
    if (state_view == nullptr || attn_view == nullptr) {
        return false;
    }
    const GraphNode * cpy = only_consumer(graph, state_view->output);
    if (cpy == nullptr || cpy->op != GGML_OP_CPY || cpy->inputs.size() != 2 || cpy->inputs[0] != state_view->output) {
        return false;
    }
    const Value * cache = common_graph_value(graph, cpy->inputs[1]);
    if (!packed_f32(cache, kWidth * kWidth * heads) || !graph.index().consumers(cpy->output).empty()) {
        return false;
    }
    const GraphNode * rms = only_consumer(graph, attn_view->output);
    if (rms == nullptr || rms->op != GGML_OP_RMS_NORM) {
        return false;
    }
    const RmsNormParams * rms_eps = op_params_as<RmsNormParams>(rms->params);
    const GraphNode *     mul_w   = only_consumer(graph, rms->output);
    if (rms_eps == nullptr || mul_w == nullptr || !common_binary_node_is_mul(*mul_w) || mul_w->inputs[0] != rms->output) {
        return false;
    }
    const Value *     norm_w = common_graph_value(graph, mul_w->inputs[1]);
    const GraphNode * mul_z  = only_consumer(graph, mul_w->output);
    if (!packed_f32(norm_w, kWidth) || mul_z == nullptr || !common_binary_node_is_mul(*mul_z) ||
        mul_z->inputs[0] != mul_w->output) {
        return false;
    }
    const GraphNode * silu = graph.index().producer(mul_z->inputs[1]);
    if (!is_unary(silu, UnaryKind::Silu) || only_consumer(graph, silu->output) != mul_z) {
        return false;
    }
    const Value * z   = common_graph_value(graph, silu->inputs[0]);
    const Value * out = common_graph_value(graph, mul_z->output);
    if (!packed_f32(z, kWidth * heads) || !packed_f32(out, kWidth * heads) || out->alias_source.value >= 0) {
        return false;
    }
    // inputs computed before the root
    for (const Value * input : { q, k, v, alpha, dt_bias, ssm_a, beta_raw, state, norm_w, z }) {
        if (!ready(context, input->id)) {
            return false;
        }
    }
    // the cache and `out` are written at the root: no input overlaps them (z may be `out` in place:
    // each element is read and written by the same thread)
    for (const Value * input : { q, k, v, alpha, dt_bias, ssm_a, beta_raw, state, norm_w }) {
        if (overlaps(*input, *out) || overlaps(*input, *cache)) {
            return false;
        }
    }
    if ((overlaps(*z, *out) && z->storage_offset != out->storage_offset) || overlaps(*z, *cache) ||
        overlaps(*out, *cache)) {
        return false;
    }
    std::vector<const GraphNode *> nodes = { root,   k_norm,     add_bias,  softplus, gate_mul, gate_reshape,
                                             sigmoid, gdn,       state_view, cpy,     attn_view, rms,
                                             mul_w,  silu,       mul_z };
    size_t last = context.root_index;
    for (const GraphNode * node : nodes) {
        size_t index = 0;
        if (!graph.index().node_index(node, index) || index < context.root_index) {
            return false;
        }
        last = index > last ? index : last;
    }
    // nothing else between the root and the last covered node touches what the kernel writes early
    const auto internal = [&](const GraphNode * node) {
        for (const GraphNode * n : nodes) {
            if (n == node) {
                return true;
            }
        }
        return false;
    };
    for (size_t index = context.root_index + 1; index <= last; ++index) {
        const GraphNode & node = graph.nodes()[index];
        if (internal(&node) || is_layout_alias_node(graph, node) ||
            (index < context.covered_nodes.size() && context.covered_nodes[index])) {
            continue;
        }
        const Value * node_out = common_graph_value(graph, node.output);
        if (node_out != nullptr && (overlaps(*node_out, *out) || overlaps(*node_out, *cache))) {
            return false;
        }
        for (ValueId input : node.inputs) {
            const Value * in = common_graph_value(graph, input);
            if (in != nullptr && (overlaps(*in, *out) || overlaps(*in, *cache))) {
                return false;
            }
        }
    }
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    const auto source = [](const Value * value) {
        return DispatchBinding{ value->storage_root, value->storage_offset, value->byte_count };
    };
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kGdnDecodeKernel);
    dispatch.kernel.integer_parameters.emplace("q_heads", q_heads);
    dispatch.kernel.integer_parameters.emplace("l2_eps_bits", float_bits(q_eps->eps));
    dispatch.kernel.integer_parameters.emplace("rms_eps_bits", float_bits(rms_eps->eps));
    dispatch.kernel.integer_parameters.emplace("head_count", heads);
    for (const Value * input : { q, k, v, alpha, dt_bias, ssm_a, beta_raw, state }) {
        dispatch.bindings.push_back(source(input));
    }
    dispatch.bindings.push_back(source(cache));
    dispatch.bindings.push_back(source(norm_w));
    dispatch.bindings.push_back(source(z));
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_q36_gdn_decode_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("q36_gdn_decode")) {
        return;
    }
    register_checked_hip_kernel({
        "q36_gdn_decode_f32",
        "q36_gdn_decode",
        { { "q", ResourceAccess::Read },
          { "k", ResourceAccess::Read },
          { "v", ResourceAccess::Read },
          { "alpha", ResourceAccess::Read },
          { "dt_bias", ResourceAccess::Read },
          { "ssm_a", ResourceAccess::Read },
          { "beta_raw", ResourceAccess::Read },
          { "state_in", ResourceAccess::Read },
          { "state_out", ResourceAccess::Write },
          { "norm_w", ResourceAccess::Read },
          { "z", ResourceAccess::Read },
          { "output", ResourceAccess::Write } },
        { "q_heads", "l2_eps_bits", "rms_eps_bits" },
        { "head_count" },
        launch_gdn_decode,
    });
    registry.add({ "hip.q36.gdn_decode", GGML_OP_L2_NORM, DispatchMatchKind::Fused, 400, DispatchSource::Common,
                   match_gdn_decode });
}

}  // namespace ggml::hrx
