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

// PTQ1_0 (PrismML ternary, ggml type 143) projections at 1..8 tokens -> kernels/kqt_mm_ptq1.hip.
//
//   hip.kquant_ptq1.mm_add  (Fused MUL_MAT, 195): MUL_MAT(W, x) + its only consumer, a residual ADD
//   hip.kquant_ptq1.mm      (Fused MUL_MAT, 90):  the plain projection
//
// Both sit just above the Loom kquant decode matchers this format runs on today (mul_mat_add 185,
// mul_mat 85): kqt_mm_ptq1 keeps one thread per output row, decodes the row's 128-value block once and dots
// it with all T tokens, so the base-3 unpack happens once per weight instead of once per (weight, token).
// Measured at the Ternary-Bonsai-2-27B ffn_gate tile (K 5120, M 17408, n 8, one thread per row, 256
// threads): 207.75 us median of 3 interleaved rounds against the Loom path's 466.76 us (2.25x) and 116.88 us
// at n=1 against 180.02 (1.54x). 4.5x amortisation of the 8x the token count offers.
//
// Only PTQ1_0 is claimed here (no other format reaches this file: the Loom kquant matchers keep every
// K-quant, IQ4, Q8_0, NVFP4 and the Q2_0/PQ2_0 pair), one token included -- unlike the kqt_* family, whose
// one-token path was left on Loom to keep every model's one-token numerics unchanged. For PTQ1_0 the target
// is decode, so the known answer is checked against the CPU backend before anything ships.
// x: f32 [K, T] read as block_q8_1_x4 (the input's Q8_1 alternate when a producer published one, else one
// standalone quantize that every projection of the same input shares), K a multiple of 128.
// GGML_HRX_DISABLE_DISPATCH=hip.kquant_ptq1 turns both off; GGML_HRX_HIP_PTQ1=0 does the same by env.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "kqt_mm_ptq1";
constexpr const char * kSymbol     = "kqt_mm_ptq1";
constexpr uint32_t     kThreads    = 256;  // one thread per output row, __launch_bounds__(256)
constexpr int64_t      kMinTokens  = 1;
constexpr int64_t      kMaxTokens  = 8;
constexpr int64_t      kMaxInput   = 1 << 20;

bool enabled() {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_HIP_PTQ1");
        return env == nullptr || *env == '\0' || *env != '0';
    }();
    return on;
}

bool launch_rows(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("output_size");
    if (n == parameters.end() || n->second <= 0 ||
        static_cast<uint64_t>((n->second + kThreads - 1) / kThreads) > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kThreads - 1) / kThreads), 1, 1 };
    geometry.workgroup_size  = { kThreads, 1, 1 };
    return true;
}

// Two values are distinct when they share neither an id nor an allocation. This is the kqt family's test
// (dispatch-hip-kquant-tokens.cpp): comparing ids alone would let a graph where the residual ADD's sum or addend
// aliases the weight's storage be claimed, and the kernel would then read and write one buffer.
bool distinct(const Value & a, const Value & b) {
    return a.id != b.id && a.storage != b.storage;
}

bool uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// A value is ready at this root when its producer (looking through layout aliases) is a graph input or an
// already-claimed node: a dispatch is emitted at its root's position.
bool value_ready(const DispatchMatchContext & context, ValueId id) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 16; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        size_t index = 0;
        if (!graph.index().node_index(producer, index) || index >= context.covered_nodes.size()) {
            return false;
        }
        if (context.covered_nodes[index]) {
            return true;
        }
        if (!is_layout_alias_node(graph, *producer) || producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

bool match_ptq1_mul_mat_impl(const DispatchMatchContext & context, DispatchMatch & match, bool require_add) {
    const Graph & graph = context.graph;
    if (!graph.has_index() || !enabled()) {
        return false;
    }
    const GraphNode * node = context.root_node;
    if (node == nullptr) {
        return false;
    }
    // One token is the decode form of the match, so both forms are asked for here.
    CommonMulMatMatch root = common_match_mul_mat_any_format(graph, node, hip_kernel_ref(kSymbol), false);
    if (!root.matched()) {
        root = common_match_mul_mat_any_format(graph, node, hip_kernel_ref(kSymbol), true);
    }
    if (!root.matched() || root.weight->type != GGML_TYPE_PTQ1_0 || root.token_count < kMinTokens ||
        root.token_count > kMaxTokens || root.input_size % 128 != 0 || root.input_size > kMaxInput ||
        root.output_size > std::numeric_limits<int32_t>::max() || root.weight->alias_source.value >= 0 ||
        root.output->alias_source.value >= 0 || !distinct(*root.input, *root.weight) ||
        !distinct(*root.output, *root.weight) || !distinct(*root.input, *root.output) ||
        !value_ready(context, root.input->id)) {
        return false;
    }
    // Fold a following residual ADD (the projection's only consumer) into the store.
    const Value *     addend = nullptr;
    const Value *     output = root.output;
    const GraphNode * add    = common_find_only_consumer_with_op(graph, root.output->id, GGML_OP_ADD);
    if (add != nullptr && common_binary_node_is_add(*add) && uncovered(context, add)) {
        const bool    root_is_lhs = add->inputs[0] == root.output->id;
        const Value * other       = common_graph_value(graph, root_is_lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum         = common_graph_value(graph, add->output);
        if (other != nullptr && sum != nullptr && other->type == GGML_TYPE_F32 && sum->type == GGML_TYPE_F32 &&
            other->contiguous && sum->contiguous && common_same_shape(*root.output, *other) &&
            common_same_shape(*root.output, *sum) && sum->alias_source.value < 0 && distinct(*sum, *root.weight) &&
            distinct(*sum, *root.input) && distinct(*sum, *root.output) && distinct(*sum, *other) &&
            value_ready(context, other->id)) {
            addend = other;
            output = sum;
        } else {
            add = nullptr;
        }
    } else {
        add = nullptr;
    }
    if (require_add != (add != nullptr)) {
        return false;
    }

    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *root.input, root.input_size, root.token_count, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes) ||
        (add != nullptr && !append_covered_node_index_once(graph, context.covered_nodes, add, match.covered_nodes))) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kSymbol));
    dispatch.kernel.integer_parameters.emplace("input_size", root.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", root.output_size);
    dispatch.kernel.integer_parameters.emplace("token_count", root.token_count);
    dispatch.kernel.integer_parameters.emplace("has_add", addend != nullptr ? 1 : 0);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ root.weight->id, 0, root.weight->byte_count });
    // Without an ADD the kernel never reads the addend; the (read-only) weight stands in.
    dispatch.bindings.push_back(addend != nullptr ? DispatchBinding{ addend->id, 0, addend->byte_count }
                                                 : DispatchBinding{ root.weight->id, 0, root.weight->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_mm(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_ptq1_mul_mat_impl(context, match, false);
}

bool match_mm_add(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_ptq1_mul_mat_impl(context, match, true);
}

}  // namespace

void register_hip_ptq1_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({ kSymbol,
                                  kCodeObject,
                                  { { "activation", ResourceAccess::Read },
                                    { "weight", ResourceAccess::Read },
                                    { "addend", ResourceAccess::Read },
                                    { "output", ResourceAccess::Write } },
                                  { "input_size", "output_size", "token_count", "has_add" },
                                  { "output_size" },
                                  launch_rows });
    registry.add({ "hip.kquant_ptq1.mm_add", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 195, DispatchSource::Common,
                   match_mm_add });
    registry.add({ "hip.kquant_ptq1.mm", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 90, DispatchSource::Common,
                   match_mm });
}

}  // namespace ggml::hrx
