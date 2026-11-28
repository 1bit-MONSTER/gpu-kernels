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

// Matchers for kernels/gptoss_moe_decode.hip: gpt-oss's routed-expert FFN for one decode
// token with MXFP4 experts (llm_graph_context::build_moe_ffn, LLM_FFN_SWIGLU_OAI_MOE):
//
//   hip.gptoss_moe.gate_up   up = ADD_ID(MUL_MAT_ID(W_up, x), b_up)
//                            gate = ADD_ID(MUL_MAT_ID(W_gate, x), b_gate)
//                            h = GLU(SWIGLU_OAI)(gate, up)                    5 nodes -> 1 dispatch
//   hip.gptoss_moe.down_sum  d = MUL(ADD_ID(MUL_MAT_ID(W_down, h), b_down), w)
//                            out = ADD(...ADD(view0(d), view1(d))..., view_{u-1}(d))
//                            (+ ADD(out, residual))                           up to 7 nodes -> 1 dispatch
//
// Both are rooted at their first MUL_MAT_ID (the dispatch runs at the root's position, and every
// other input - x, route ids, route weights, residual - is produced before it). Fused, so they
// are tried before the SingleOp hip.moe_decode.mmid. GGML_HRX_DISABLE_DISPATCH=hip.gptoss turns
// both off.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

// K values with an entry point in gptoss_moe_decode.hip (gpt-oss-20b / -120b: 2880)
constexpr int64_t kSupportedK[]      = { 2880 };
constexpr int64_t kMaxRoutes         = 4;   // one wave per route, kMaxRoutes in the kernel
constexpr int64_t kGateUpChunksPerWg = 45;  // 4-row chunks per workgroup: 16 groups (in-model gpt-oss-20b, 169 vs 174 us at 60)
constexpr int64_t kDownUnitsPerWg    = 18;  // 8-row units per workgroup: 20 groups (in-model gpt-oss-20b, 89.1 vs 90.5 us at 60)

// tuning overrides: GGML_HRX_GPTOSS_MOE_GU_CPG / GGML_HRX_GPTOSS_MOE_DN_CPG
int64_t env_or(const char * name, int64_t fallback) {
    const char * env = std::getenv(name);
    const long   v   = env != nullptr ? std::strtol(env, nullptr, 10) : 0;
    return v > 0 ? static_cast<int64_t>(v) : fallback;
}

const char * gate_up_kernel(int64_t k) {
    return k == 2880 ? "gptoss_moe_gate_up_oai_mxfp4_k2880" : nullptr;
}

const char * down_kernel(int64_t k) {
    return k == 2880 ? "gptoss_moe_down_sum_mxfp4_k2880" : nullptr;
}

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           context.covered_nodes[index];
}

// Produced before the root: a leaf/weight or a producer already covered (through layout aliases).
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

bool disjoint(const Value & a, const Value & b) {
    if (a.storage != b.storage) {
        return true;
    }
    return a.storage_offset + a.byte_count <= b.storage_offset || b.storage_offset + b.byte_count <= a.storage_offset;
}

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
    return consumers.size() == 1 ? consumers.front() : nullptr;
}

// Bind a graph value by its own id: transient views resolve to their root + offset, and external
// values (KV cache views, graph inputs) keep the identity HRX tracks their writes under.
DispatchBinding source(const Value * value) {
    return DispatchBinding{ value->id, 0, value->byte_count };
}

bool supported_k(int64_t k) {
    for (int64_t s : kSupportedK) {
        if (s == k) {
            return true;
        }
    }
    return false;
}

// One-token MXFP4 MUL_MAT_ID the kernels handle.
bool admit(const CommonMulMatIdMatch & m, int64_t input_rows) {
    return m.matched() && m.weight_format == CommonMulMatWeightFormat::MXFP4 && m.token_count == 1 &&
           m.route_count >= 1 && m.route_count <= kMaxRoutes && m.input_route_count == input_rows &&
           supported_k(m.input_size) && m.output_size >= 8 && m.output_size % 8 == 0 && m.output_size <= (1 << 20) &&
           m.expert_count >= 1 && m.expert_count <= 4096 && m.route_ids->nb[0] == sizeof(int32_t) &&
           m.weight->alias_source.value < 0 && m.weight->contiguous && m.output->type == GGML_TYPE_F32 &&
           m.input->type == GGML_TYPE_F32 && m.input->contiguous;
}

// ADD_ID(mmid output, bias [n, experts], the mmid's route ids), the mmid output's only consumer
const GraphNode * bias_add(const Graph & graph, const CommonMulMatIdMatch & m, const Value ** bias) {
    const GraphNode * add = only_consumer(graph, m.output->id);
    if (add == nullptr || add->op != GGML_OP_ADD_ID || add->inputs.size() != 3 || add->inputs[0] != m.output->id ||
        add->inputs[2] != m.route_ids->id) {
        return nullptr;
    }
    const Value * b   = common_graph_value(graph, add->inputs[1]);
    const Value * out = common_graph_value(graph, add->output);
    if (b == nullptr || out == nullptr || b->type != GGML_TYPE_F32 || !b->contiguous || b->ne[0] != m.output_size ||
        b->ne[1] != m.expert_count || b->ne[2] != 1 || b->ne[3] != 1 || graph.index().producer(b->id) != nullptr ||
        out->type != GGML_TYPE_F32 || !common_mul_mat_id_same_shape(*out, *m.output)) {
        return nullptr;
    }
    *bias = b;
    return add;
}

uint32_t float_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

bool launch_gate_up(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n      = parameters.find("n");
    const auto routes = parameters.find("route_count");
    const auto cpg    = parameters.find("chunks_per_group");
    if (n == parameters.end() || routes == parameters.end() || cpg == parameters.end() || n->second < 4 ||
        routes->second < 1 || routes->second > kMaxRoutes || cpg->second < 1) {
        return false;
    }
    const int64_t chunks     = n->second / 4;
    geometry.workgroup_count = { static_cast<uint32_t>((chunks + cpg->second - 1) / cpg->second), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(32 * routes->second), 1, 1 };
    return true;
}

bool launch_down(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n      = parameters.find("n");
    const auto routes = parameters.find("route_count");
    const auto cpg    = parameters.find("chunks_per_group");
    if (n == parameters.end() || routes == parameters.end() || cpg == parameters.end() || n->second < 8 ||
        routes->second < 1 || routes->second > kMaxRoutes || cpg->second < 1) {
        return false;
    }
    const int64_t units      = n->second / 8;
    geometry.workgroup_count = { static_cast<uint32_t>((units + cpg->second - 1) / cpg->second), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(32 * routes->second), 1, 1 };
    return true;
}

bool match_gate_up(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(graph, context.root_node, context.plan);
    if (!admit(root, 1)) {
        return false;
    }
    const Value *     root_bias = nullptr;
    const GraphNode * root_add  = bias_add(graph, root, &root_bias);
    if (root_add == nullptr) {
        return false;
    }
    const GraphNode * glu = only_consumer(graph, root_add->output);
    if (glu == nullptr || glu->op != GGML_OP_GLU || glu->inputs.size() != 2) {
        return false;
    }
    const GluParams * params = op_params_as<GluParams>(glu->params);
    if (params == nullptr || params->op != GGML_GLU_OP_SWIGLU_OAI) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == root_add->output;
    if (!root_is_gate && glu->inputs[1] != root_add->output) {
        return false;
    }
    const GraphNode * peer_add = graph.index().producer(root_is_gate ? glu->inputs[1] : glu->inputs[0]);
    if (peer_add == nullptr || peer_add == root_add || peer_add->op != GGML_OP_ADD_ID || peer_add->inputs.size() != 3) {
        return false;
    }
    const GraphNode * peer_node = graph.index().producer(peer_add->inputs[0]);
    if (peer_node == nullptr || peer_node == context.root_node || peer_node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const CommonMulMatIdMatch peer = common_match_mul_mat_id_any_format(graph, peer_node, context.plan);
    const Value *             peer_bias = nullptr;
    if (!admit(peer, 1) || bias_add(graph, peer, &peer_bias) != peer_add || only_consumer(graph, peer_add->output) != glu ||
        peer.input->id != root.input->id || peer.route_ids->id != root.route_ids->id ||
        peer.input_size != root.input_size || peer.output_size != root.output_size ||
        peer.route_count != root.route_count || peer.expert_count != root.expert_count ||
        peer.weight->byte_count != root.weight->byte_count) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous || output->alias_source.value >= 0 ||
        !common_mul_mat_id_same_shape(*output, *root.output)) {
        return false;
    }
    // inputs ready at the root; the output must not overlap what other workgroups still read
    if (!ready(context, root.input->id) || !ready(context, root.route_ids->id) || !disjoint(*output, *root.input) ||
        !disjoint(*output, *root.route_ids)) {
        return false;
    }
    const CommonMulMatIdMatch & gate   = root_is_gate ? root : peer;
    const CommonMulMatIdMatch & up     = root_is_gate ? peer : root;
    const Value *               gate_b = root_is_gate ? root_bias : peer_bias;
    const Value *               up_b   = root_is_gate ? peer_bias : root_bias;
    const char *                symbol = gate_up_kernel(root.input_size);
    if (symbol == nullptr) {
        return false;
    }
    for (const GraphNode * node : { context.root_node, root_add, peer_node, peer_add, glu }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("n", root.output_size);
    p.emplace("expert_count", root.expert_count);
    p.emplace("chunks_per_group", env_or("GGML_HRX_GPTOSS_MOE_GU_CPG", kGateUpChunksPerWg));
    p.emplace("alpha_bits", float_bits(params->alpha));
    p.emplace("limit_bits", float_bits(params->limit));
    p.emplace("route_count", root.route_count);
    dispatch.bindings.push_back({ gate.weight->id, 0, gate.weight->byte_count });
    dispatch.bindings.push_back({ up.weight->id, 0, up.weight->byte_count });
    dispatch.bindings.push_back({ gate_b->id, 0, gate_b->byte_count });
    dispatch.bindings.push_back({ up_b->id, 0, up_b->byte_count });
    dispatch.bindings.push_back(source(root.input));
    dispatch.bindings.push_back(
        { root.route_ids->id, 0, static_cast<size_t>(root.route_count) * 4 });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// view index of `id` as an [n] row of d (element offset k * n), or -1
int route_view_index(const Graph & graph, ValueId id, const Value & d) {
    const Value *     view     = common_graph_value(graph, id);
    const GraphNode * producer = graph.index().producer(id);
    if (view == nullptr || producer == nullptr || producer->op != GGML_OP_VIEW || producer->inputs.size() != 1 ||
        producer->inputs[0] != d.id || view->type != GGML_TYPE_F32 || view->ne[0] != d.ne[0] ||
        view->element_count != d.ne[0] || view->storage != d.storage) {
        return -1;
    }
    const size_t row_bytes = static_cast<size_t>(d.ne[0]) * sizeof(float);
    if (view->storage_offset < d.storage_offset || (view->storage_offset - d.storage_offset) % row_bytes) {
        return -1;
    }
    const size_t k = (view->storage_offset - d.storage_offset) / row_bytes;
    return k < static_cast<size_t>(d.ne[1]) ? static_cast<int>(k) : -1;
}

bool match_down_sum(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch m = common_match_mul_mat_id_any_format(graph, context.root_node, context.plan);
    if (!admit(m, m.route_count) || m.route_count < 2) {
        return false;
    }
    const Value *     bias = nullptr;
    const GraphNode * add  = bias_add(graph, m, &bias);
    if (add == nullptr) {
        return false;
    }
    const GraphNode * mul = only_consumer(graph, add->output);
    if (mul == nullptr || !common_binary_node_is_mul(*mul) || mul->inputs[0] != add->output) {
        return false;
    }
    const Value * weights = common_graph_value(graph, mul->inputs[1]);
    const Value * d       = common_graph_value(graph, mul->output);
    if (weights == nullptr || d == nullptr || weights->type != GGML_TYPE_F32 || !weights->contiguous ||
        weights->ne[0] != 1 || weights->ne[1] != m.route_count || weights->ne[2] != 1 || weights->ne[3] != 1 ||
        d->type != GGML_TYPE_F32 || !d->contiguous || !common_mul_mat_id_same_shape(*d, *m.output)) {
        return false;
    }
    const int64_t n    = m.output_size;
    const int64_t used = m.route_count;
    // every consumer of d is an [n] row view read once by the ADD chain
    const std::vector<const GraphNode *> & views = graph.index().consumers(d->id);
    if (views.size() != static_cast<size_t>(used)) {
        return false;
    }
    for (const GraphNode * view : views) {
        if (view == nullptr || view->op != GGML_OP_VIEW || graph.index().consumers(view->output).size() != 1) {
            return false;
        }
    }
    const GraphNode * first = nullptr;
    for (const GraphNode * view : views) {
        const GraphNode * a = only_consumer(graph, view->output);
        if (a != nullptr && common_binary_node_is_add(*a) && route_view_index(graph, a->inputs[0], *d) == 0 &&
            route_view_index(graph, a->inputs[1], *d) == 1) {
            first = a;
            break;
        }
    }
    if (first == nullptr) {
        return false;
    }
    std::vector<const GraphNode *> nodes = { context.root_node, add, mul };
    const GraphNode *              last  = first;
    for (int64_t k = 2;; ++k) {
        nodes.push_back(last);
        if (k == used) {
            break;
        }
        const GraphNode * next = only_consumer(graph, last->output);
        if (next == nullptr || !common_binary_node_is_add(*next) || next->inputs[0] != last->output ||
            route_view_index(graph, next->inputs[1], *d) != k) {
            return false;
        }
        last = next;
    }
    const Value * output   = common_graph_value(graph, last->output);
    const Value * residual = nullptr;
    if (const GraphNode * res_add = only_consumer(graph, last->output);
        res_add != nullptr && common_binary_node_is_add(*res_add) && res_add->inputs[0] == last->output) {
        const Value * r   = common_graph_value(graph, res_add->inputs[1]);
        const Value * out = common_graph_value(graph, res_add->output);
        if (r != nullptr && out != nullptr && r->type == GGML_TYPE_F32 && r->contiguous && r->element_count == n &&
            r->ne[0] == n && out->type == GGML_TYPE_F32 && out->contiguous && out->element_count == n &&
            out->alias_source.value < 0 && ready(context, r->id) &&
            (disjoint(*r, *out) || r->storage_offset == out->storage_offset)) {
            residual = r;
            output   = out;
            nodes.push_back(res_add);
        }
    }
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous || output->element_count != n ||
        output->alias_source.value >= 0) {
        return false;
    }
    if (!ready(context, m.input->id) || !ready(context, m.route_ids->id) || !ready(context, weights->id) ||
        !disjoint(*output, *m.input) || !disjoint(*output, *m.route_ids) || !disjoint(*output, *weights)) {
        return false;
    }
    const char * symbol = down_kernel(m.input_size);
    if (symbol == nullptr) {
        return false;
    }
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("n", n);
    p.emplace("expert_count", m.expert_count);
    p.emplace("route_count", used);
    p.emplace("chunks_per_group", env_or("GGML_HRX_GPTOSS_MOE_DN_CPG", kDownUnitsPerWg));
    p.emplace("flags", residual != nullptr ? 1 : 0);
    dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
    dispatch.bindings.push_back({ bias->id, 0, bias->byte_count });
    dispatch.bindings.push_back(source(m.input));
    dispatch.bindings.push_back(
        { m.route_ids->id, 0, static_cast<size_t>(used) * 4 });
    dispatch.bindings.push_back(source(weights));
    dispatch.bindings.push_back(source(residual != nullptr ? residual : weights));  // unread without flag 1
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_gptoss_moe_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("gptoss_moe_decode")) {
        return;
    }
    for (int64_t k : kSupportedK) {
        register_checked_hip_kernel({ gate_up_kernel(k),
                              "gptoss_moe_decode",
                              { { "gate_weight", ResourceAccess::Read },
                                { "up_weight", ResourceAccess::Read },
                                { "gate_bias", ResourceAccess::Read },
                                { "up_bias", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "route_ids", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "n", "expert_count", "chunks_per_group", "alpha_bits", "limit_bits" },
                              { "n", "route_count", "chunks_per_group" },
                              launch_gate_up });
        register_checked_hip_kernel({ down_kernel(k),
                              "gptoss_moe_decode",
                              { { "weight", ResourceAccess::Read },
                                { "bias", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "route_ids", ResourceAccess::Read },
                                { "route_weights", ResourceAccess::Read },
                                { "residual", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "n", "expert_count", "route_count", "chunks_per_group", "flags" },
                              { "n", "route_count", "chunks_per_group" },
                              launch_down });
    }
    registry.add({ "hip.gptoss_moe.gate_up", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 240, DispatchSource::Common,
                   match_gate_up });
    registry.add({ "hip.gptoss_moe.down_sum", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 239,
                   DispatchSource::Common, match_down_sum });
}

}  // namespace ggml::hrx
