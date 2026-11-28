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

// Matcher for kernels/q36_moe_tail.hip: the one-token tail of a MoE block with a sigmoid-gated
// shared expert (qwen35moe, qwen3next), from the route-weight MUL (or the first expert ADD when the
// MUL is already covered) to the residual ADD:
//
//   weighted = MUL(E, w)                      E [n, u] from MUL_MAT_ID, w [1, u]
//   moe      = ADD(...ADD(view0, view1)..., view u-1)
//   sh       = MUL_MAT(Wd (Q8_0), a)          a = shared SwiGLU output, already computed
//   gated    = MUL(sh, SIGMOID(g))            g = shared gate logit, already computed
//   ffn_out  = ADD(moe, gated)
//   l_out    = ADD(ffn_out, residual)         optional
//
// Every input must already be produced when the root runs (its producer covered), because the
// dispatch is emitted at the root. GGML_HRX_DISABLE_DISPATCH=hip.q36 turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "ggml.h"

#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kMoeTailKernel = hip_kernel_ref("q36_moe_tail_q8_0_f32");

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           context.covered_nodes[index];
}

// Produced before the root: a leaf/weight (no producer) or a producer already covered by an
// earlier match. Layout aliases are followed to their source.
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

bool f32_vector(const Value * v, int64_t n) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n && v->ne[0] == n;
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

ValueId other_input(const GraphNode & node, ValueId id) {
    return node.inputs[0] == id ? node.inputs[1] : node.inputs[0];
}

// view index of `id` as a [n] slice of E (element offset k * n), or -1.
int expert_view_index(const Graph & graph, ValueId id, const Value & experts) {
    const Value *     view     = common_graph_value(graph, id);
    const GraphNode * producer = graph.index().producer(id);
    if (view == nullptr || producer == nullptr || producer->op != GGML_OP_VIEW || producer->inputs.size() != 1 ||
        producer->inputs[0] != experts.id || view->type != GGML_TYPE_F32 || view->ne[0] != experts.ne[0] ||
        view->element_count != experts.ne[0] || view->storage != experts.storage) {
        return -1;
    }
    const size_t row_bytes = static_cast<size_t>(experts.ne[0]) * sizeof(float);
    if (view->storage_offset < experts.storage_offset || (view->storage_offset - experts.storage_offset) % row_bytes) {
        return -1;
    }
    const size_t k = (view->storage_offset - experts.storage_offset) / row_bytes;
    return k < static_cast<size_t>(experts.ne[1]) ? static_cast<int>(k) : -1;
}

bool launch_moe_tail(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_embd");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + 7) / 8), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

// chain: the [n, u] value whose views the ADD chain reads (the MUL output, or E itself);
// experts: E as read by the kernel (weighted already when weights == nullptr);
// first_add: ADD(view0, view1).
bool match_tail(const DispatchMatchContext & context, DispatchMatch & match, const GraphNode * weight_mul,
                const Value * chain, const Value * experts, const Value * weights, const GraphNode * first_add) {
    const Graph & graph = context.graph;
    if (chain == nullptr || experts == nullptr || !common_same_shape(*chain, *experts)) {
        return false;
    }
    const int64_t n     = experts->ne[0];
    const int64_t used  = experts->ne[1];
    if (experts->type != GGML_TYPE_F32 || !experts->contiguous || experts->ne[2] != 1 || experts->ne[3] != 1 ||
        used < 2 || used > 32 || n < 32 || n > 65536 || first_add == nullptr || !common_binary_node_is_add(*first_add)) {
        return false;
    }
    // every consumer of E is a [n] view feeding the chain
    if (graph.index().consumers(chain->id).size() != static_cast<size_t>(used)) {
        return false;
    }
    std::vector<const GraphNode *> nodes;
    if (weight_mul != nullptr) {
        nodes.push_back(weight_mul);
    }
    const int v0 = expert_view_index(graph, first_add->inputs[0], *chain);
    const int v1 = expert_view_index(graph, first_add->inputs[1], *chain);
    if (v0 != 0 || v1 != 1) {
        return false;
    }
    const GraphNode * add = first_add;
    for (int64_t k = 2;; ++k) {
        nodes.push_back(add);
        if (k == used) {
            break;
        }
        const GraphNode * next = only_consumer(graph, add->output);
        if (next == nullptr || !common_binary_node_is_add(*next) || next->inputs[0] != add->output ||
            expert_view_index(graph, next->inputs[1], *chain) != k) {
            return false;
        }
        add = next;
    }
    for (int64_t k = 0; k < used; ++k) {  // views have exactly one consumer each (an ADD in the chain)
        const GraphNode * view = graph.index().consumers(chain->id)[static_cast<size_t>(k)];
        if (view == nullptr || view->op != GGML_OP_VIEW || graph.index().consumers(view->output).size() != 1) {
            return false;
        }
    }
    const ValueId     moe_out = add->output;
    const GraphNode * ffn_add = only_consumer(graph, moe_out);
    if (ffn_add == nullptr || !common_binary_node_is_add(*ffn_add)) {
        return false;
    }
    const ValueId     gated_id  = other_input(*ffn_add, moe_out);
    const GraphNode * gated_mul = graph.index().producer(gated_id);
    if (gated_mul == nullptr || !common_binary_node_is_mul(*gated_mul) || only_consumer(graph, gated_id) != ffn_add) {
        return false;
    }
    // MUL(sh, sigmoid(g)) in either operand order
    const GraphNode * sh_mm = nullptr;
    const GraphNode * sig   = nullptr;
    for (int side = 0; side < 2; ++side) {
        const GraphNode * a = graph.index().producer(gated_mul->inputs[side]);
        const GraphNode * b = graph.index().producer(gated_mul->inputs[1 - side]);
        if (a != nullptr && b != nullptr && a->op == GGML_OP_MUL_MAT && b->op == GGML_OP_UNARY) {
            sh_mm = a;
            sig   = b;
        }
    }
    if (sh_mm == nullptr || sig == nullptr || sh_mm->inputs.size() != 2 || sig->inputs.size() != 1) {
        return false;
    }
    const UnaryParams * up = op_params_as<UnaryParams>(sig->params);
    if (up == nullptr || up->op != UnaryKind::Sigmoid || only_consumer(graph, sig->output) != gated_mul ||
        only_consumer(graph, sh_mm->output) != gated_mul) {
        return false;
    }
    const Value * gate_logit = common_graph_value(graph, sig->inputs[0]);
    const Value * wd         = common_graph_value(graph, sh_mm->inputs[0]);
    const Value * act        = common_graph_value(graph, sh_mm->inputs[1]);
    const Value * sh_out     = common_graph_value(graph, sh_mm->output);
    if (!f32_vector(gate_logit, 1) || wd == nullptr || wd->type != GGML_TYPE_Q8_0 || wd->alias_source.value >= 0 ||
        !wd->contiguous || wd->ne[1] != n || wd->ne[2] != 1 || wd->ne[3] != 1 || wd->ne[0] % 32 != 0 ||
        wd->ne[0] < 32 || wd->ne[0] > 16384 || !f32_vector(act, wd->ne[0]) || !f32_vector(sh_out, n)) {
        return false;
    }
    nodes.push_back(sh_mm);
    nodes.push_back(sig);
    nodes.push_back(gated_mul);
    nodes.push_back(ffn_add);

    const Value * output   = common_graph_value(graph, ffn_add->output);
    const Value * residual = nullptr;
    if (const GraphNode * res_add = only_consumer(graph, ffn_add->output);
        res_add != nullptr && common_binary_node_is_add(*res_add)) {
        const Value * r   = common_graph_value(graph, other_input(*res_add, ffn_add->output));
        const Value * out = common_graph_value(graph, res_add->output);
        if (f32_vector(r, n) && f32_vector(out, n) && out->alias_source.value < 0 &&
            ready(context, r->id) && (disjoint(*r, *out) || r->storage_offset == out->storage_offset)) {
            residual = r;
            output   = out;
            nodes.push_back(res_add);
        }
    }
    if (!f32_vector(output, n) || output->alias_source.value >= 0) {
        return false;
    }
    // inputs produced before the root; output does not overlap anything read by other rows
    if (!ready(context, experts->id) || (weights != nullptr && !ready(context, weights->id)) ||
        !ready(context, act->id) || !ready(context, gate_logit->id) || !disjoint(*experts, *output) ||
        !disjoint(*act, *output) || !disjoint(*gate_logit, *output) ||
        (weights != nullptr && !disjoint(*weights, *output))) {
        return false;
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
    dispatch.kernel = make_kernel_specialization(kMoeTailKernel);
    dispatch.kernel.integer_parameters.emplace("n_embd", n);
    dispatch.kernel.integer_parameters.emplace("n_used", used);
    dispatch.kernel.integer_parameters.emplace("k_shared", wd->ne[0]);
    dispatch.kernel.integer_parameters.emplace("flags", (weights != nullptr ? 1 : 0) | (residual != nullptr ? 2 : 0));
    dispatch.bindings.push_back(source(experts));
    dispatch.bindings.push_back(source(weights != nullptr ? weights : experts));  // unread without flag 1
    dispatch.bindings.push_back(source(act));
    dispatch.bindings.push_back({ wd->id, 0, wd->byte_count });
    dispatch.bindings.push_back(source(gate_logit));
    dispatch.bindings.push_back(source(residual != nullptr ? residual : experts));  // unread without flag 2
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// Root MUL(E, w): w is [1, u] broadcast over rows.
bool match_moe_tail_mul_root(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || !graph.has_index() || !common_binary_node_is_mul(*root)) {
        return false;
    }
    const Value * experts = common_graph_value(graph, root->inputs[0]);
    const Value * weights = common_graph_value(graph, root->inputs[1]);
    const Value * out     = common_graph_value(graph, root->output);
    if (experts == nullptr || weights == nullptr || out == nullptr || weights->type != GGML_TYPE_F32 ||
        !weights->contiguous || weights->ne[0] != 1 || weights->ne[1] != experts->ne[1] || weights->ne[2] != 1 ||
        weights->ne[3] != 1 || !common_same_shape(*experts, *out) || out->alias_source.value >= 0) {
        return false;
    }
    // the chain reads views of the MUL output; find ADD(view0, view1)
    const GraphNode * first_add = nullptr;
    for (const GraphNode * view : graph.index().consumers(root->output)) {
        if (view != nullptr && view->op == GGML_OP_VIEW) {
            const GraphNode * add = only_consumer(graph, view->output);
            if (add != nullptr && common_binary_node_is_add(*add) &&
                expert_view_index(graph, add->inputs[0], *out) == 0) {
                first_add = add;
                break;
            }
        }
    }
    return match_tail(context, match, root, out, experts, weights, first_add);
}

// Root ADD(view0, view1) of an already weighted E.
bool match_moe_tail_add_root(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || !graph.has_index() || !common_binary_node_is_add(*root)) {
        return false;
    }
    const GraphNode * view = graph.index().producer(root->inputs[0]);
    if (view == nullptr || view->op != GGML_OP_VIEW || view->inputs.size() != 1) {
        return false;
    }
    const Value * experts = common_graph_value(graph, view->inputs[0]);
    return experts != nullptr && match_tail(context, match, nullptr, experts, experts, nullptr, root);
}

}  // namespace

void register_hip_q36_moe_tail_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("q36_moe_tail")) {
        return;
    }
    register_checked_hip_kernel({
        "q36_moe_tail_q8_0_f32",
        "q36_moe_tail",
        { { "experts", ResourceAccess::Read },
          { "weights", ResourceAccess::Read },
          { "shared_act", ResourceAccess::Read },
          { "shared_down", ResourceAccess::Read },
          { "shared_gate", ResourceAccess::Read },
          { "residual", ResourceAccess::Read },
          { "output", ResourceAccess::Write } },
        { "n_embd", "n_used", "k_shared", "flags" },
        { "n_embd" },
        launch_moe_tail,
    });
    registry.add({ "hip.q36.moe_tail.mul_root", GGML_OP_MUL, DispatchMatchKind::Fused, 400, DispatchSource::Common,
                   match_moe_tail_mul_root });
    registry.add({ "hip.q36.moe_tail.add_root", GGML_OP_ADD, DispatchMatchKind::Fused, 400, DispatchSource::Common,
                   match_moe_tail_add_root });
}

}  // namespace ggml::hrx
