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

// One-token GEMV on GGUF Q4_1 weights -> q41_gemv_* (kernels/q41_decode.hip):
//
//   y = MUL_MAT(W, x) [+ residual]          W unmodified Q4_1 [K, N], x one token (f32), y f32
//
// x is read as its block_q8_1_x4 copy (an existing Q8_1 alternate, e.g. the one hip.gemv_add_norm publishes
// for output_norm, else one standalone quantize published as that alternate). A following ADD is folded
// when its other operand is a computed f32 vector of N already produced before the root. On Qwen3 this takes
// the LM head; the other Q4_1 projections go to hip.qkv_rope, hip.gemv_add_norm and hip.dense_kquant_swiglu.
//
// Priority 190 (Fused, MUL_MAT root): above the Loom projection + ADD matchers (kquant.mul_mat_add.decode_f32
// 185, common.mul_mat_postops 180) and the generic quantized decode GEMVs (60..90), below the fused HIP
// projection matchers (hip.gemv_add_norm 255, hip.qkv_rope 250, hip.dense_kquant_swiglu 330), which claim their
// roots first. GGML_HRX_DISABLE_DISPATCH=hip.q41 turns it (and nothing else) off; GGML_HRX_HIP_Q41_GEMV=<symbol>
// picks a kernel variant.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "q41_decode";

struct Variant {
    const char * symbol;
    uint32_t     waves;
    uint32_t     rows_per_wave;
};

constexpr Variant kVariants[] = {
    { "q41_gemv_w8r1u2", 8, 1 }, { "q41_gemv_w8r2u1", 8, 2 }, { "q41_gemv_w8r4u1", 8, 4 },
    { "q41_gemv_w4r4u1", 4, 4 }, { "q41_gemv_w8r2u2", 8, 2 },
};
constexpr size_t kVariantCount = sizeof(kVariants) / sizeof(kVariants[0]);
constexpr size_t kDefault      = 0;  // w8r1u2: LM head 412 us vs 417 (w8r2u1), 425 (w8r4u1) in tools/q41-decode-bench, Qwen3-0.6B Q4NX

const Variant & chosen_variant() {
    static const Variant * v = [] {
        const char * env = std::getenv("GGML_HRX_HIP_Q41_GEMV");
        for (const Variant & c : kVariants) {
            if (env != nullptr && std::strcmp(env, c.symbol) == 0) {
                return &c;
            }
        }
        return &kVariants[kDefault];
    }();
    return *v;
}

template <size_t I> bool launch(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto     n    = parameters.find("N");
    const uint32_t rows = kVariants[I].waves * kVariants[I].rows_per_wave;
    if (n == parameters.end() || n->second < kVariants[I].rows_per_wave) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + rows - 1) / rows), 1, 1 };
    geometry.workgroup_size  = { 32u * kVariants[I].waves, 1, 1 };
    return true;
}

constexpr HipLaunchFunction kLaunches[] = { launch<0>, launch<1>, launch<2>, launch<3>, launch<4> };
static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kVariantCount);

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           context.covered_nodes[index];
}

bool uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// Produced before the root: the producer (through layout aliases) already covered.
bool computed_before(const DispatchMatchContext & context, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = context.graph.index().producer(id);
        if (producer == nullptr) {
            return false;  // a weight or graph input: a bias, which the Loom bias matchers own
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

bool f32_vector(const Value * v, int64_t n) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n && v->ne[0] == n;
}

bool match_q41_gemv(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (!graph.has_index() || root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const MulMatParams * mp = op_params_as<MulMatParams>(root->params);
    if (mp != nullptr && mp->hint != 0) {
        return false;
    }
    const Value * w = common_graph_value(graph, root->inputs[0]);
    const Value * x = common_graph_value(graph, root->inputs[1]);
    const Value * o = common_graph_value(graph, root->output);
    if (w == nullptr || x == nullptr || o == nullptr || w->type != GGML_TYPE_Q4_1 || !w->contiguous ||
        w->alias_source.value >= 0 || w->ne[2] != 1 || w->ne[3] != 1 || w->storage_offset % 4 != 0) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1];
    if (K < 256 || K % 256 != 0 || K > 65536 || N < 4 || N > std::numeric_limits<int32_t>::max() / 2 ||
        w->nb[1] != ggml_row_size(GGML_TYPE_Q4_1, K) || !f32_vector(x, K) || !f32_vector(o, N) ||
        o->alias_source.value >= 0 || overlaps(*x, *o)) {
        return false;
    }
    // optional residual ADD
    const Value *     addend = nullptr;
    const Value *     result = o;
    const GraphNode * add    = nullptr;
    if (const auto & consumers = graph.index().consumers(o->id); consumers.size() == 1) {
        const GraphNode * next = consumers.front();
        if (next != nullptr && common_binary_node_is_add(*next) && next->inputs.size() == 2 &&
            (next->inputs[0] == o->id) != (next->inputs[1] == o->id) && uncovered(context, next)) {
            const ValueId other = next->inputs[0] == o->id ? next->inputs[1] : next->inputs[0];
            const Value * a     = common_graph_value(graph, other);
            const Value * sum   = common_graph_value(graph, next->output);
            if (f32_vector(a, N) && f32_vector(sum, N) && sum->alias_source.value < 0 && computed_before(context, other) &&
                (!overlaps(*a, *sum) || a->storage_offset == sum->storage_offset) && !overlaps(*x, *sum)) {
                addend = a;
                result = sum;
                add    = next;
            }
        }
    }
    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *x, K, 1, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    if (!append_covered_node_index_once(graph, context.covered_nodes, root, match.covered_nodes) ||
        (add != nullptr && !append_covered_node_index_once(graph, context.covered_nodes, add, match.covered_nodes))) {
        return false;
    }
    const Value * a = addend != nullptr ? addend : x;  // unread without flag 1
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(chosen_variant().symbol));
    dispatch.kernel.integer_parameters.emplace("K", K);
    dispatch.kernel.integer_parameters.emplace("N", N);
    dispatch.kernel.integer_parameters.emplace("flags", addend != nullptr ? 1 : 0);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back({ a->storage_root, a->storage_offset, a->byte_count });
    dispatch.bindings.push_back({ result->id, 0, result->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_q41_gemv_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    for (size_t i = 0; i < kVariantCount; ++i) {
        register_checked_hip_kernel({
            kVariants[i].symbol,
            kCodeObject,
            { { "activation", ResourceAccess::Read },
              { "weight", ResourceAccess::Read },
              { "addend", ResourceAccess::Read },
              { "y", ResourceAccess::Write } },
            { "K", "N", "flags" },
            { "N" },
            kLaunches[i],
        });
    }
    registry.add({ "hip.q41.gemv", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 190, DispatchSource::Common,
                   match_q41_gemv });
}

}  // namespace ggml::hrx
