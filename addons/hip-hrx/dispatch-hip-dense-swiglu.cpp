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

// One-token K-quant / NVFP4 / Q2_0 gate/up + SwiGLU -> dense_{q4k,q5k,q4k_q5k,q5k_q4k,nvfp4,q2_0}_swiglu_q8_decode
// (kernels/dense_decode_kquant.hip).
//
// Pattern: gate = MUL_MAT(Wg, x), up = MUL_MAT(Wu, x), out = SWIGLU(gate, up) (split GLU), with
// Wg and Wu unmodified GGUF Q4_K, Q5_K or NVFP4 / Q2_0, or both Q4_1, one token. The activation is
// the shared block_q8_1_x4
// (the one rmsnorm_binary_q8_1_x4 publishes, or a standalone quantize). The kernel can also publish
// its output as a block_q8_1_x4 alternate for a Q4_K/Q6_K/Q4_1 down projection, but by default it
// does NOT (gpu-kernels#125, engine#3411): the block's scaled sum s = d * sum(q) is an f16, so once a
// 32-row block of SwiGLU outputs sums past 65504 (gated values ~3e5 give |s| ~1e7) the copy holds inf
// and every reader of it returns inf. The f32 output is always finite; without the copy the down
// projection reads it (measured: 1024/1024 non-finite -> 0, nmse 8.3e-5; decode on MiniCPM4-8B Q4_K_M
// 41.0 -> 41.0 tok/s). GGML_HRX_HIP_DENSE_SWIGLU_Q8=1 turns the copy back on for an A/B.
// Registered as hip.dense_kquant_swiglu; GGML_HRX_DISABLE_DISPATCH=hip.dense_kquant_swiglu turns it off.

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
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kQ4Q4 = "dense_q4k_swiglu_q8_decode";
constexpr const char * kQ5Q5 = "dense_q5k_swiglu_q8_decode";
constexpr const char * kQ4Q5 = "dense_q4k_q5k_swiglu_q8_decode";
constexpr const char * kQ5Q4 = "dense_q5k_q4k_swiglu_q8_decode";
constexpr const char * kNV   = "dense_nvfp4_swiglu_q8_decode";
constexpr const char * kQ2   = "dense_q2_0_swiglu_q8_decode";
// Q4_1 gate/up (kernels/q41_decode.hip): 32 rows per workgroup, 32 / 16 / 8 waves. GGML_HRX_HIP_Q41_SWIGLU=<symbol>
// picks one; default by K (see q41_variant).
struct Q41Variant {
    const char * symbol;
    uint32_t     waves;
};
constexpr Q41Variant kQ41Variants[] = {
    { "q41_swiglu_w32r1u1", 32 }, { "q41_swiglu_w32r1u3", 32 }, { "q41_swiglu_w16r2u1", 16 }, { "q41_swiglu_w8r4u1", 8 },
};
constexpr const char * kQ41CodeObject = "q41_decode";

const Q41Variant & q41_variant(int64_t K) {
    static const Q41Variant * forced = [] {
        const char * env = std::getenv("GGML_HRX_HIP_Q41_SWIGLU");
        for (const Q41Variant & v : kQ41Variants) {
            if (env != nullptr && std::strcmp(env, v.symbol) == 0) {
                return &v;
            }
        }
        return static_cast<const Q41Variant *>(nullptr);
    }();
    if (forced != nullptr) {
        return *forced;
    }
    return K <= 1024 ? kQ41Variants[0] : kQ41Variants[1];
}

// Only used to fill CommonMulMatMatch::kernel; the match itself does not depend on it.
constexpr KernelCatalogRef kAnyMulMatKernel = hip_kernel_ref(kQ4Q4);

bool supported_type(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_NVFP4 ||
           type == GGML_TYPE_Q2_0 ||
           (type == GGML_TYPE_Q4_1 && hip_code_object_embedded(kQ41CodeObject));
}

// Q4_1 pairs only with Q4_1 (one kernel family) and only when its code object is embedded;
// NVFP4 and Q2_0 only pair with themselves (no kernel mixes them); Q4_K / Q5_K mix freely.
bool supported_pair(ggml_type gate, ggml_type up) {
    const bool g41 = gate == GGML_TYPE_Q4_1, u41 = up == GGML_TYPE_Q4_1;
    if (g41 || u41) {
        return g41 && u41 && hip_code_object_embedded(kQ41CodeObject);
    }
    for (ggml_type t : { GGML_TYPE_NVFP4, GGML_TYPE_Q2_0 }) {
        if (gate == t || up == t) {
            return gate == t && up == t;
        }
    }
    return true;
}

KernelCatalogRef kernel_for(ggml_type gate, ggml_type up) {
    if (gate == GGML_TYPE_NVFP4) {
        return hip_kernel_ref(kNV);
    }
    if (gate == GGML_TYPE_Q2_0) {
        return hip_kernel_ref(kQ2);
    }
    if (gate == GGML_TYPE_Q4_K) {
        return up == GGML_TYPE_Q4_K ? hip_kernel_ref(kQ4Q4) : hip_kernel_ref(kQ4Q5);
    }
    return up == GGML_TYPE_Q4_K ? hip_kernel_ref(kQ5Q4) : hip_kernel_ref(kQ5Q5);
}

constexpr uint32_t kRowsPerWorkgroup    = 32;
constexpr uint32_t kThreadsPerWorkgroup = 1024;

template <uint32_t WAVES>
bool launch_q41_swiglu(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("output_size");
    if (n == parameters.end() || n->second <= 0 || n->second % kRowsPerWorkgroup != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(n->second / kRowsPerWorkgroup), 1, 1 };
    geometry.workgroup_size  = { 32u * WAVES, 1, 1 };
    return true;
}

HipLaunchFunction q41_launch(uint32_t waves) {
    return waves == 32 ? launch_q41_swiglu<32> : waves == 16 ? launch_q41_swiglu<16> : launch_q41_swiglu<8>;
}

bool launch_dense_kquant_swiglu(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("output_size");
    if (n == parameters.end() || n->second <= 0 || n->second % kRowsPerWorkgroup != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(n->second / kRowsPerWorkgroup), 1, 1 };
    geometry.workgroup_size  = { kThreadsPerWorkgroup, 1, 1 };
    return true;
}

bool distinct(const Value & a, const Value & b) {
    return a.id != b.id && a.storage != b.storage;
}

struct SwiGLUPair {
    const Value *     input       = nullptr;
    const Value *     gate_weight = nullptr;
    const Value *     up_weight   = nullptr;
    const Value *     output      = nullptr;
    const GraphNode * gate_node   = nullptr;
    const GraphNode * up_node     = nullptr;
    const GraphNode * glu_node    = nullptr;
    int64_t           input_size  = 0;
    int64_t           output_size = 0;
};

// Root is either projection; the other one must feed the same SWIGLU node and read the same x.
bool match_pair(const DispatchMatchContext & context, SwiGLUPair & pair) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatMatch root = common_match_mul_mat_any_format(graph, context.root_node, kAnyMulMatKernel, true);
    if (!root.matched() || root.token_count != 1 || !supported_type(root.weight->type)) {
        return false;
    }
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr) {
        return false;
    }
    const GraphNode * glu = consumers.front();
    BinaryKind        op;
    if (glu->inputs.size() != 2 || !common_fused_binary_kind_from_params(glu->params, op) ||
        op != BinaryKind::SwiGLU) {
        return false;
    }
    size_t glu_index = 0;
    if (!graph.index().node_index(glu, glu_index) || glu_index >= context.covered_nodes.size() ||
        context.covered_nodes[glu_index]) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    const bool root_is_up   = glu->inputs[1] == context.root_node->output;
    if (root_is_gate == root_is_up) {
        return false;
    }
    const ValueId     peer_id = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer    = graph.index().producer(peer_id);
    size_t            peer_index = 0;
    if (peer == nullptr || peer == context.root_node || peer->op != GGML_OP_MUL_MAT ||
        !graph.index().node_index(peer, peer_index) || peer_index >= context.covered_nodes.size() ||
        context.covered_nodes[peer_index]) {
        return false;
    }
    const std::vector<const GraphNode *> & peer_consumers = graph.index().consumers(peer_id);
    if (peer_consumers.size() != 1 || peer_consumers.front() != glu) {
        return false;
    }
    const CommonMulMatMatch other = common_match_mul_mat_any_format(graph, peer, kAnyMulMatKernel, true);
    if (!other.matched() || !supported_type(other.weight->type) ||
        !supported_pair(root.weight->type, other.weight->type) || other.input->id != root.input->id ||
        other.input_size != root.input_size || other.output_size != root.output_size || other.token_count != 1) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_same_shape(*output, *root.output) || output->alias_source.value >= 0) {
        return false;
    }
    pair.input       = root.input;
    pair.gate_weight = root_is_gate ? root.weight : other.weight;
    pair.up_weight   = root_is_gate ? other.weight : root.weight;
    pair.output      = output;
    pair.gate_node   = root_is_gate ? context.root_node : peer;
    pair.up_node     = root_is_gate ? peer : context.root_node;
    pair.glu_node    = glu;
    pair.input_size  = root.input_size;
    pair.output_size = root.output_size;
    return pair.input_size % 256 == 0 && pair.input_size <= (1 << 20) && pair.output_size % 128 == 0 &&
           pair.output_size <= std::numeric_limits<int32_t>::max() && pair.gate_weight->alias_source.value < 0 &&
           pair.up_weight->alias_source.value < 0 && distinct(*pair.input, *pair.output) &&
           distinct(*pair.gate_weight, *pair.up_weight) && distinct(*pair.input, *pair.gate_weight) &&
           distinct(*pair.input, *pair.up_weight) && distinct(*pair.output, *pair.gate_weight) &&
           distinct(*pair.output, *pair.up_weight);
}

// The q8 copy of the output pays off when a Q4_K/Q6_K/Q4_1 projection reads it (the ffn down matmul).
bool has_q8_projection_consumer(const Graph & graph, const Value & output) {
    for (const GraphNode * consumer : graph.index().consumers(output.id)) {
        if (consumer == nullptr || consumer->op != GGML_OP_MUL_MAT || consumer->inputs.size() != 2 ||
            consumer->inputs[1] != output.id) {
            continue;
        }
        const Value * weight = common_graph_value(graph, consumer->inputs[0]);
        if (weight != nullptr &&
            (weight->type == GGML_TYPE_Q4_K || weight->type == GGML_TYPE_Q6_K || weight->type == GGML_TYPE_Q4_1)) {
            return true;
        }
    }
    return false;
}

bool match_dense_kquant_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    SwiGLUPair pair;
    if (!match_pair(context, pair)) {
        return false;
    }
    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *pair.input, pair.input_size, 1, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    // gpu-kernels#125: the q8 copy's f16 block sum overflows on large activations; off unless asked for.
    static const bool q8_opt_in = [] {
        const char * env = std::getenv("GGML_HRX_HIP_DENSE_SWIGLU_Q8");
        return env != nullptr && env[0] == '1';
    }();
    const bool publish_q8 = q8_opt_in && has_q8_projection_consumer(context.graph, *pair.output);
    const size_t q8_bytes = ggml_row_size(GGML_TYPE_Q8_1, pair.output_size);

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(pair.gate_weight->type == GGML_TYPE_Q4_1 ?
                                                     hip_kernel_ref(q41_variant(pair.input_size).symbol) :
                                                     kernel_for(pair.gate_weight->type, pair.up_weight->type));
    dispatch.kernel.integer_parameters.emplace("input_size", pair.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", pair.output_size);
    dispatch.kernel.integer_parameters.emplace("publish_q8", publish_q8 ? 1 : 0);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ pair.gate_weight->id, 0, pair.gate_weight->byte_count });
    dispatch.bindings.push_back({ pair.up_weight->id, 0, pair.up_weight->byte_count });
    dispatch.bindings.push_back({ pair.output->id, 0, pair.output->byte_count });
    // With publish_q8 == 0 the kernel never touches its q8 binding; it gets a private scratch then.
    const ValueId q8_output(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    const char *  q8_name = publish_q8 ? "hip.dense_kquant_swiglu.q8_1_x4" : "hip.dense_kquant_swiglu.q8_unused";
    if (publish_q8) {
        Status status;
        if (!match.metadata.append_alternate_value({ pair.output->id, q8_output, GGML_TYPE_Q8_1, q8_bytes, q8_name },
                                                   status)) {
            match.status.append(status);
            return false;
        }
    }
    match.transients.push_back({ q8_output, q8_name, q8_bytes, 256 });
    dispatch.bindings.push_back({ q8_output, 0, q8_bytes });
    if (!append_covered_node_index_once(context.graph, context.covered_nodes, pair.gate_node, match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, pair.up_node, match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, pair.glu_node, match.covered_nodes)) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_dense_kquant_swiglu_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("dense_decode_kquant")) {
        return;
    }
    for (const char * symbol : { kQ4Q4, kQ5Q5, kQ4Q5, kQ5Q4, kNV, kQ2 }) {
        register_checked_hip_kernel({
            symbol,
            "dense_decode_kquant",
            { { "activation", ResourceAccess::Read },
              { "gate_weight", ResourceAccess::Read },
              { "up_weight", ResourceAccess::Read },
              { "output", ResourceAccess::Write },
              { "q8_output", ResourceAccess::Write } },
            { "input_size", "output_size", "publish_q8" },
            { "output_size" },
            launch_dense_kquant_swiglu,
        });
    }
    if (hip_code_object_embedded(kQ41CodeObject)) {
        for (const Q41Variant & v : kQ41Variants) {
            register_checked_hip_kernel({
                v.symbol,
                kQ41CodeObject,
                { { "activation", ResourceAccess::Read },
                  { "gate_weight", ResourceAccess::Read },
                  { "up_weight", ResourceAccess::Read },
                  { "output", ResourceAccess::Write },
                  { "q8_output", ResourceAccess::Write } },
                { "input_size", "output_size", "publish_q8" },
                { "output_size" },
                q41_launch(v.waves),
            });
        }
    }
    // Above the Loom gate/up matchers (common.mul_mat_swiglu.* 290..310, kquant swiglu 315).
    registry.add({ "hip.dense_kquant_swiglu", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 330, DispatchSource::Common,
                   match_dense_kquant_swiglu });
}

}  // namespace ggml::hrx
