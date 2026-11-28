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

// Matchers for kernels/q36_q8_0_gemv.hip, one token, native Q8_0 weights, f32 activations:
//  - hip.q36.q8_0_gemv: MUL_MAT (+ a following residual ADD) (qwen35moe attention / gated-delta-net
//    projections, LM head);
// hip.q36.q8_0_gemv: Priority 90: above
// the generic decode kernels (common.mul_mat.f32_f32_decode 60, kquant.mul_mat.decode 85), below
// the fused projection matchers (projection + ADD, attention postprocess), which keep their roots.
// Registered as Fused: the registry tries every Fused registration before any SingleOp one.
// GGML_HRX_DISABLE_DISPATCH=hip.q36 turns it off.

#include "fn-graph.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "ggml.h"

#include <limits>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kGemvKernel   = hip_kernel_ref("q36_q8_0_gemv_f32");
constexpr uint32_t         kRowsPerGroup = 16;  // 8 waves x 2 rows

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           context.covered_nodes[index];
}

// Produced before the root: no producer, or the producer (through layout aliases) already covered.
bool ready(const DispatchMatchContext & context, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = context.graph.index().producer(id);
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

bool overlaps(const Value & a, const Value & b) {
    if (a.byte_count == 0 || b.byte_count == 0 || a.storage != b.storage) {
        return false;
    }
    return a.storage_offset < b.storage_offset + b.byte_count && b.storage_offset < a.storage_offset + a.byte_count;
}

// Q8_0 weight [k, n] usable by the kernels.
bool q8_weight(const Value * weight) {
    return weight != nullptr && weight->type == GGML_TYPE_Q8_0 && weight->alias_source.value < 0 &&
           weight->contiguous && weight->ne[2] == 1 && weight->ne[3] == 1 && weight->ne[0] >= 64 &&
           weight->ne[0] % 64 == 0 && weight->ne[0] <= 65536 && weight->ne[1] >= 1 &&
           weight->ne[1] <= std::numeric_limits<int32_t>::max() / 2;
}

bool launch_gemv(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kRowsPerGroup - 1) / kRowsPerGroup), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_q8_gemv(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const MulMatParams * params = op_params_as<MulMatParams>(root->params);
    if (params != nullptr && params->hint != 0) {
        return false;
    }
    const Value * weight = common_graph_value(graph, root->inputs[0]);
    const Value * input  = common_graph_value(graph, root->inputs[1]);
    const Value * output = common_graph_value(graph, root->output);
    if (!q8_weight(weight) || input == nullptr || output == nullptr) {
        return false;
    }
    // not on Qwen3.8-Flash-Next (fn-graph.h): its one-token Q8_0 GEMVs (K 320..10240, N 320..10240)
    // measured faster on hip.gemv_small + the Loom decode kernels (tg128 24.9 vs 23.9, 2026-10-05)
    if (graph_has_hyperconnections(graph)) {
        return false;
    }
    const int64_t k = weight->ne[0];
    const int64_t n = weight->ne[1];
    if (input->type != GGML_TYPE_F32 || !input->contiguous || input->element_count != k || input->ne[0] != k ||
        output->type != GGML_TYPE_F32 || !output->contiguous || output->element_count != n || output->ne[0] != n ||
        output->alias_source.value >= 0) {
        return false;
    }
    // Fold a following residual ADD when its other operand is already computed.
    const Value * addend = nullptr;
    const Value * result = output;
    // (through one RESHAPE of the whole output, as qwen35moe's linear_attn_out has)
    const GraphNode * reshape = nullptr;
    ValueId           sum_in  = root->output;
    const GraphNode * next    = nullptr;
    if (const auto & consumers = graph.index().consumers(output->id); consumers.size() == 1) {
        next = consumers.front();
    }
    if (next != nullptr && next->op == GGML_OP_RESHAPE && next->inputs.size() == 1) {
        const auto & after = graph.index().consumers(next->output);
        reshape            = next;
        sum_in             = next->output;
        next               = after.size() == 1 ? after.front() : nullptr;
    }
    if (next != nullptr && common_binary_node_is_add(*next) && (next->inputs[0] == sum_in) != (next->inputs[1] == sum_in)) {
        const GraphNode * add   = next;
        const ValueId     other = add->inputs[0] == sum_in ? add->inputs[1] : add->inputs[0];
        const Value *     a     = common_graph_value(graph, other);
        const Value *     sum   = common_graph_value(graph, add->output);
        if (a != nullptr && sum != nullptr && a->type == GGML_TYPE_F32 && a->contiguous &&
            a->element_count == n && a->ne[0] == n && sum->type == GGML_TYPE_F32 && sum->contiguous &&
            sum->element_count == n && sum->alias_source.value < 0 && ready(context, other) &&
            graph.index().producer(other) != nullptr &&  // a computed residual, not a bias weight
                                                         // (the GDN matchers own alpha + dt_bias)
            (!overlaps(*a, *sum) || a->storage_offset == sum->storage_offset) && !overlaps(*input, *sum)) {
            size_t add_index = 0;
            size_t reshape_index = 0;
            if (graph.index().node_index(add, add_index) && add_index < context.covered_nodes.size() &&
                !context.covered_nodes[add_index] &&
                (reshape == nullptr || (graph.index().node_index(reshape, reshape_index) &&
                                        reshape_index < context.covered_nodes.size() &&
                                        !context.covered_nodes[reshape_index]))) {
                addend = a;
                result = sum;
                match.covered_nodes.push_back(add_index);
                if (reshape != nullptr) {
                    match.covered_nodes.push_back(reshape_index);
                }
            }
        }
    }
    const Value * addend_binding = addend != nullptr ? addend : input;  // unread without flag 1
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kGemvKernel);
    dispatch.kernel.integer_parameters.emplace("k", k);
    dispatch.kernel.integer_parameters.emplace("n", n);
    dispatch.kernel.integer_parameters.emplace("flags", addend != nullptr ? 1 : 0);
    dispatch.bindings.push_back({ weight->id, 0, weight->byte_count });
    dispatch.bindings.push_back({ input->storage_root, input->storage_offset, input->byte_count });
    dispatch.bindings.push_back(
        { addend_binding->storage_root, addend_binding->storage_offset, addend_binding->byte_count });
    dispatch.bindings.push_back({ result->id, 0, result->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}


}  // namespace

void register_hip_q36_q8_gemv_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("q36_q8_0_gemv")) {
        return;
    }
    register_checked_hip_kernel({
        "q36_q8_0_gemv_f32",
        "q36_q8_0_gemv",
        { { "weight", ResourceAccess::Read },
          { "x", ResourceAccess::Read },
          { "addend", ResourceAccess::Read },
          { "y", ResourceAccess::Write } },
        { "k", "n", "flags" },
        { "n" },
        launch_gemv,
    });
    registry.add({ "hip.q36.q8_0_gemv", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 90, DispatchSource::Common,
                   match_q8_gemv });
}

}  // namespace ggml::hrx
