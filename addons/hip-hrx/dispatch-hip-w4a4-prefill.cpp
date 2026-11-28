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

// Matchers for the W4A4 prompt-batch GEMMs in kernels/hrx_prefill_w4a4.hip (4-bit weights x 4-bit
// activations on v_wmma_i32_16x16x16_iu4, which is twice the f16 WMMA rate on gfx1151):
//
//   hip.mul_mat_id_w4a4_prefill          MUL_MAT_ID, Q4_0 experts, >= 32 tokens
//   hip.mul_mat_id_swiglu_w4a4_prefill   MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU swiglu, Q4_0, >= 32 tokens
//   hip.mul_mat_q4_0_w4a4_prefill        MUL_MAT with 2-D Q4_0 weights, >= 32 tokens, plus up to two
//                                        following ADDs (a [N] bias and / or a residual)
//
// Each of them first dispatches hrx_w4a4_quantize_qs over the same input (one transient holding the
// nibble payload and, at its scales offset, the f32 block scales), so the quantization runs once per
// input instead of once per output tile.
//
// Q4_0 in a file stamped onebit.hadamard_q4_0 has Hadamard-rotated weights, and llama.cpp puts the
// matching rotation MUL_MAT in front of every one of them, so the activations arriving here are in
// the rotated basis - which is what makes 4-bit activations safe. A Q4_0 file that is NOT rotated is
// not covered by the KLD gate: GGML_HRX_HIP_W4A4_SKIP_HADAMARD_REQUIRED=1 lifts the file check for
// experiments only.
//
// GGML_HRX_HIP_W4A4=1 opts in (default off: the gate in notes/w4a4-prefill.md is per model).

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "ggml.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "hrx_prefill_w4a4";

// Smallest prompt batch these kernels take; smaller batches stay on the decode paths.
constexpr int64_t kMinPrefillTokens = 32;

bool w4a4_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_HRX_HIP_W4A4");
        return env != nullptr && *env != '\0' && std::atoi(env) != 0;
    }();
    return enabled;
}

// The quantized activation: nibble payload first, then one f32 per 32-element block.
struct ActivationLayout {
    size_t payload_bytes  = 0;
    size_t scales_offset  = 0;
    size_t scales_bytes   = 0;
    size_t total_bytes    = 0;
};

ActivationLayout activation_layout(int64_t K, int64_t T) {
    const size_t payload = static_cast<size_t>(K) / 2 * static_cast<size_t>(T);
    const size_t scales  = static_cast<size_t>(T) * static_cast<size_t>(K / 32) * sizeof(float);
    const size_t offset  = (payload + 255) / 256 * 256;
    return { payload, offset, scales, (offset + scales + 255) / 256 * 256 };
}

const std::vector<const char *> & gemm_parameter_names() {
    static const std::vector<const char *> names = { "K",        "N",        "T",        "R",        "in_route_count",
                                                     "E",        "in_nb_g",  "in_nb_r",  "in_nb_t",  "out_nb_g",
                                                     "out_nb_r", "out_nb_t", "w_nb_g",   "w_nb_n" };
    return names;
}

const std::vector<const char *> & quantize_parameter_names() {
    static const std::vector<const char *> names = { "T", "x_nb_t", "qs_nb_t", "ds_nb_t", "groups" };
    return names;
}

int64_t param(const std::map<std::string, int64_t> & p, const char * name) {
    const auto it = p.find(name);
    return it == p.end() ? -1 : it->second;
}

bool launch_quantize(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const int64_t t = param(p, "T"), groups = param(p, "groups");
    if (t <= 0 || groups <= 0 || groups > (int64_t) 1 << 20) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((t * groups + 127) / 128), 1, 1 };
    geometry.workgroup_size  = { 128, 1, 1 };
    return true;
}

// grid x = output column tiles, y = groups (experts), z = row tiles of ROW_TILE rows (mm only)
template <int COLUMNS, int ROW_TILE, uint32_t THREADS>
bool launch_prefill(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const int64_t n = param(p, "N"), e = param(p, "E"), t = param(p, "T");
    if (n <= 0 || e <= 0 || t <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n + COLUMNS - 1) / COLUMNS), static_cast<uint32_t>(e),
                                 ROW_TILE > 0 ? static_cast<uint32_t>((t + ROW_TILE - 1) / ROW_TILE) : 1u };
    geometry.workgroup_size  = { THREADS, 1, 1 };
    return true;
}

struct W4a4Kernel {
    const char *      symbol;
    HipLaunchFunction launch;
    bool              swiglu;
    bool              mmid;
};

// columns per workgroup: 16 * NF * waves (32 * waves for the mm tile)
const W4a4Kernel kMmidQ4_0   = { "hrx_prefill_w4a4_mmid_q4_0_m64_w4", launch_prefill<128, 0, 128>, false, true };
const W4a4Kernel kSwigluQ4_0 = { "hrx_prefill_w4a4_mmid_swiglu_q4_0_m64_w4", launch_prefill<64, 0, 128>, true, true };
const char * const kMmQ4_0   = "hrx_prefill_w4a4_mm_q4_0_m64_w4";

void register_w4a4_kernel(const W4a4Kernel & k) {
    std::vector<KernelBindingDefinition> bindings;
    bindings.push_back({ "qact", ResourceAccess::Read });
    bindings.push_back({ "dact", ResourceAccess::Read });
    if (k.mmid) {
        bindings.push_back({ "expert_table", ResourceAccess::Read });
    }
    bindings.push_back({ k.swiglu ? "gate_weight" : "weight", ResourceAccess::Read });
    if (k.swiglu) {
        bindings.push_back({ "up_weight", ResourceAccess::Read });
    }
    bindings.push_back({ "output", ResourceAccess::Write });
    register_checked_hip_kernel({ k.symbol, kCodeObject, bindings, gemm_parameter_names(), { "N", "E", "T" }, k.launch });
}

bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

bool aligned16(const Value & v) {
    return v.storage_offset % 16 == 0;
}

struct GemmShape {
    int64_t K = 0, N = 0, T = 0, R = 1, in_route_count = 1, E = 0;
    int64_t in_nb_g = 0, in_nb_r = 0, in_nb_t = 0, out_nb_g = 0, out_nb_r = 0, out_nb_t = 0, w_nb_g = 0, w_nb_n = 0;
};

bool put_shape(Dispatch & dispatch, const GemmShape & s) {
    const int64_t values[] = { s.K,       s.N,        s.T,        s.R,        s.in_route_count, s.E,      s.in_nb_g,
                               s.in_nb_r, s.in_nb_t,  s.out_nb_g, s.out_nb_r, s.out_nb_t,       s.w_nb_g, s.w_nb_n };
    const auto & names = gemm_parameter_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (!fits_u32(values[i])) {
            return false;
        }
        dispatch.kernel.integer_parameters.emplace(names[i], values[i]);
    }
    return true;
}

// Q4_0 blocks are 32 wide; the last K chunk may be a partial one (kc % 32 == 0 holds for any such K).
// The bounds here are what the kernels index with: everything else (rows, columns, tokens) is a
// graph shape below.
bool q4_0_supported(int64_t k) {
    return k >= 32 && k % 32 == 0 && k <= (1 << 20);
}

bool token_count_supported(int64_t t) {
    return t >= kMinPrefillTokens && t <= (1 << 16);
}

// A contiguous Q4_0 weight of [K, N] (optionally [K, N, E] experts): every byte the kernels read is
// row n * nb[1] + block * 18 for n < N and block < K / 32, plus the expert stride nb[2].
bool weight_layout_supported(const Value & w, int64_t k, int64_t n, int64_t experts) {
    const size_t row_bytes = static_cast<size_t>(ggml_row_size(GGML_TYPE_Q4_0, k));
    return w.nb[0] == ggml_type_size(GGML_TYPE_Q4_0) && w.nb[1] == row_bytes && w.nb[2] >= row_bytes * n &&
           w.byte_count >= w.nb[2] * experts && w.ne[2] >= experts;
}

// The activation quantization of one input: transient + the quantizer dispatch that fills it.
bool append_activation(const DispatchMatchContext & context, const Value & x, const ActivationLayout & layout,
                       ValueId & activation, DispatchMatch & match) {
    activation = ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    match.transients.push_back({ activation, "common.w4a4.activation", layout.total_bytes, 256 });
    Dispatch quantize;
    quantize.kernel = make_kernel_specialization(hip_kernel_ref("hrx_w4a4_quantize_qs"));
    if (!token_count_supported(x.ne[1]) || x.nb[1] < static_cast<size_t>(x.ne[0]) * sizeof(float)) {
        return false;
    }
    quantize.kernel.integer_parameters.emplace("T", x.ne[1]);
    quantize.kernel.integer_parameters.emplace("x_nb_t", static_cast<int64_t>(x.nb[1] / sizeof(float)));
    quantize.kernel.integer_parameters.emplace("qs_nb_t", x.ne[0] / 2);
    quantize.kernel.integer_parameters.emplace("ds_nb_t", x.ne[0] / 32);
    quantize.kernel.integer_parameters.emplace("groups", x.ne[0] / 32);
    for (const auto & [name, value] : quantize.kernel.integer_parameters) {
        (void) name;
        if (!fits_u32(value)) {
            return false;
        }
    }
    quantize.bindings.push_back({ x.id, 0, x.byte_count });
    quantize.bindings.push_back({ activation, 0, layout.payload_bytes });
    quantize.bindings.push_back({ activation, layout.scales_offset, layout.scales_bytes });
    match.dispatches.push_back(std::move(quantize));
    return true;
}

bool mmid_shape(const CommonMulMatIdMatch & m, GemmShape & s) {
    const Value & w = *m.weight;
    if (!q4_0_supported(m.input_size) || !token_count_supported(m.token_count) || m.input_route_count != 1 ||
        m.expert_count < 1 || m.route_count < 1 || !aligned16(*m.input) || !aligned16(w) ||
        !weight_layout_supported(w, m.input_size, m.output_size, m.expert_count)) {
        return false;
    }
    s.K              = m.input_size;
    s.N              = m.output_size;
    s.T              = m.token_count;
    s.R              = m.route_count;
    s.in_route_count = m.input_route_count;
    s.E              = m.expert_count;
    s.in_nb_r        = m.input_size;
    s.in_nb_t        = m.input_size * m.input_route_count;
    s.out_nb_r       = m.output_size;
    s.out_nb_t       = m.output_size * m.route_count;
    s.w_nb_n         = static_cast<int64_t>(w.nb[1]);
    s.w_nb_g         = static_cast<int64_t>(w.nb[2]);
    return true;
}

bool node_uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

bool match_mmid_w4a4(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    if (!w4a4_enabled() || !context.graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch match = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!match.matched() || match.weight->type != GGML_TYPE_Q4_0) {
        return false;
    }
    GemmShape shape;
    if (!mmid_shape(match, shape)) {
        return false;
    }
    const ActivationLayout layout = activation_layout(shape.K, shape.T);
    ValueId                activation;
    if (!append_activation(context, *match.input, layout, activation, dispatch_match)) {
        return false;
    }
    CommandPlanMoeRoutingBundle routing;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match, dispatch_match, routing)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kMmidQ4_0.symbol));
    if (!put_shape(dispatch, shape)) {
        return false;
    }
    dispatch.bindings.push_back({ activation, 0, layout.payload_bytes });
    dispatch.bindings.push_back({ activation, layout.scales_offset, layout.scales_bytes });
    dispatch.bindings.push_back({ routing.expert_table, 0, routing.expert_table_byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

// gate = MUL_MAT_ID(gate_exps, x), up = MUL_MAT_ID(up_exps, x), out = GLU swiglu(gate, up); the root is
// either projection.
bool match_mmid_swiglu_w4a4(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    if (!w4a4_enabled() || !context.graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched() || root.weight->type != GGML_TYPE_Q4_0 || root.input_route_count != 1) {
        return false;
    }
    const auto & consumers = context.graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr || consumers.front()->op != GGML_OP_GLU) {
        return false;
    }
    const GraphNode * glu         = consumers.front();
    const GluParams * glu_params   = op_params_as<GluParams>(glu->params);
    if (glu->inputs.size() != 2 || !common_mul_mat_id_is_swiglu_params(glu->params) ||
        (glu_params != nullptr && glu_params->swapped) || !node_uncovered(context, glu)) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    if (!root_is_gate && glu->inputs[1] != context.root_node->output) {
        return false;
    }
    const ValueId     peer_id   = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer_node = context.graph.index().producer(peer_id);
    if (peer_node == nullptr || peer_node == context.root_node || peer_node->op != GGML_OP_MUL_MAT_ID ||
        !node_uncovered(context, peer_node)) {
        return false;
    }
    const auto & peer_consumers = context.graph.index().consumers(peer_id);
    if (peer_consumers.size() != 1 || peer_consumers.front() != glu) {
        return false;
    }
    const CommonMulMatIdMatch peer = common_match_mul_mat_id_any_format(context.graph, peer_node, context.plan);
    if (!peer.matched() || peer.weight->type != root.weight->type || peer.input->id != root.input->id ||
        peer.route_ids->id != root.route_ids->id || peer.input_size != root.input_size ||
        peer.output_size != root.output_size || peer.token_count != root.token_count ||
        peer.route_count != root.route_count || peer.input_route_count != root.input_route_count ||
        peer.expert_count != root.expert_count || peer.weight->nb[1] != root.weight->nb[1] ||
        peer.weight->nb[2] != root.weight->nb[2] || !aligned16(*peer.weight)) {
        return false;
    }
    const Value * output = context.graph.values().find(glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_mul_mat_id_same_shape(*output, *root.output)) {
        return false;
    }
    const CommonMulMatIdMatch & gate = root_is_gate ? root : peer;
    const CommonMulMatIdMatch & up   = root_is_gate ? peer : root;
    GemmShape                   shape;
    if (!mmid_shape(gate, shape)) {
        return false;
    }
    const ActivationLayout layout = activation_layout(shape.K, shape.T);
    ValueId                activation;
    if (!append_activation(context, *gate.input, layout, activation, dispatch_match)) {
        return false;
    }
    CommandPlanMoeRoutingBundle routing;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, gate, dispatch_match, routing)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kSwigluQ4_0.symbol));
    if (!put_shape(dispatch, shape)) {
        return false;
    }
    dispatch.bindings.push_back({ activation, 0, layout.payload_bytes });
    dispatch.bindings.push_back({ activation, layout.scales_offset, layout.scales_bytes });
    dispatch.bindings.push_back({ routing.expert_table, 0, routing.expert_table_byte_count });
    dispatch.bindings.push_back({ gate.weight->id, 0, gate.weight->byte_count });
    dispatch.bindings.push_back({ up.weight->id, 0, up.weight->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    const GraphNode * gate_node = root_is_gate ? context.root_node : peer_node;
    const GraphNode * up_node   = root_is_gate ? peer_node : context.root_node;
    if (!append_covered_node_index_once(context.graph, context.covered_nodes, gate_node, dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, up_node, dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, glu, dispatch_match.covered_nodes)) {
        return false;
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool is_bias_of(const Value & v, int64_t n) {
    if (v.type != GGML_TYPE_F32 || !v.contiguous || v.ne[0] != n || v.storage_offset % 4 != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

// out = W x (+ bias) (+ residual): weight [K, N] Q4_0 packed, input [K, T] f32 packed, T >= 32.
bool match_dense_q4_0_w4a4(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const GraphNode * node = context.root_node;
    if (!w4a4_enabled() || node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2 ||
        !context.graph.has_index()) {
        return false;
    }
    const Value * w   = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (w == nullptr || x == nullptr || out == nullptr || w->type != GGML_TYPE_Q4_0 || x->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1], T = x->ne[1];
    if (!q4_0_supported(K) || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 ||
        out->ne[0] != N || out->ne[1] != T || out->ne[2] != 1 || out->ne[3] != 1 || !token_count_supported(T) ||
        N < 1 || !weight_layout_supported(*w, K, N, 1)) {
        return false;
    }
    if (!x->contiguous || !out->contiguous || !aligned16(*x) || x->storage == out->storage) {
        return false;
    }
    const Value *                  current  = out;
    const Value *                  bias     = nullptr;
    const Value *                  residual = nullptr;
    std::vector<const GraphNode *> adds;
    for (int i = 0; i < 2; ++i) {
        const GraphNode * add = common_mul_mat_id_find_only_consumer_with_op(context.graph, current->id, GGML_OP_ADD);
        if (add == nullptr || !common_mul_mat_id_binary_node_is_add(*add) || add->inputs.size() != 2) {
            break;
        }
        const bool    lhs   = add->inputs[0] == current->id;
        const Value * other = context.graph.values().find(lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum   = context.graph.values().find(add->output);
        if (other == nullptr || sum == nullptr || sum->type != GGML_TYPE_F32 || !sum->contiguous ||
            !common_mul_mat_id_same_shape(*sum, *out) || (!lhs && add->inputs[1] != current->id)) {
            break;
        }
        if (const GraphNode * producer = context.graph.index().producer(other->id)) {
            size_t producer_index = 0;
            if (!context.graph.index().node_index(producer, producer_index) || producer_index >= context.root_index) {
                break;
            }
        }
        if (bias == nullptr && is_bias_of(*other, N)) {
            bias = other;
        } else if (residual == nullptr && other->type == GGML_TYPE_F32 && other->contiguous &&
                   common_mul_mat_id_same_shape(*other, *out) && other->storage_offset % 4 == 0) {
            residual = other;
        } else {
            break;
        }
        adds.push_back(add);
        current = sum;
    }
    if (current->storage == x->storage || (bias != nullptr && current->storage == bias->storage)) {
        return false;
    }
    GemmShape s;
    s.K        = K;
    s.N        = N;
    s.T        = T;
    s.E        = 1;
    s.in_nb_t  = K;
    s.out_nb_t = N;
    s.w_nb_g   = static_cast<int64_t>(w->nb[1]) * N;
    s.w_nb_n   = static_cast<int64_t>(w->nb[1]);
    const ActivationLayout layout = activation_layout(K, T);
    ValueId                activation;
    if (!append_activation(context, *x, layout, activation, dispatch_match)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kMmQ4_0));
    if (!put_shape(dispatch, s)) {
        return false;
    }
    dispatch.kernel.integer_parameters.emplace("has_bias", bias != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("has_residual", residual != nullptr ? 1 : 0);
    dispatch.bindings.push_back({ activation, 0, layout.payload_bytes });
    dispatch.bindings.push_back({ activation, layout.scales_offset, layout.scales_bytes });
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    // an unused bias / residual slot binds the input (already written; the kernel does not read it)
    const Value * b = bias != nullptr ? bias : x;
    const Value * r = residual != nullptr ? residual : x;
    dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    dispatch.bindings.push_back({ r->id, 0, r->byte_count });
    dispatch.bindings.push_back({ current->id, 0, current->byte_count });
    if (!append_covered_node_index_once(context.graph, context.covered_nodes, node, dispatch_match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add : adds) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, add, dispatch_match.covered_nodes)) {
            return false;
        }
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_w4a4_prefill_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({ "hrx_w4a4_quantize_qs",
                                  kCodeObject,
                                  { { "input", ResourceAccess::Read },
                                    { "payload", ResourceAccess::Write },
                                    { "scales", ResourceAccess::Write } },
                                  quantize_parameter_names(),
                                  { "T", "groups" },
                                  launch_quantize });
    for (const W4a4Kernel * k : { &kMmidQ4_0, &kSwigluQ4_0 }) {
        register_w4a4_kernel(*k);
    }
    std::vector<const char *> mm_parameters = gemm_parameter_names();
    mm_parameters.push_back("has_bias");
    mm_parameters.push_back("has_residual");
    register_checked_hip_kernel({ kMmQ4_0,
                                  kCodeObject,
                                  { { "qact", ResourceAccess::Read },
                                    { "dact", ResourceAccess::Read },
                                    { "weight", ResourceAccess::Read },
                                    { "bias", ResourceAccess::Read },
                                    { "residual", ResourceAccess::Read },
                                    { "output", ResourceAccess::ReadWrite } },
                                  mm_parameters,
                                  { "N", "E", "T" },
                                  launch_prefill<128, 64, 128> });
    // above every f16 prefill matcher (hip.mul_mat_id_swiglu_prefill 210, hip.mul_mat_id_prefill 120,
    // hip.mul_mat_q8_0_prefill 185): the point of the opt-in is to take those batches
    registry.add({ "hip.mul_mat_id_swiglu_w4a4_prefill", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 220,
                   DispatchSource::Common, match_mmid_swiglu_w4a4 });
    registry.add({ "hip.mul_mat_id_w4a4_prefill", GGML_OP_MUL_MAT_ID, DispatchMatchKind::SingleOp, 130,
                   DispatchSource::Common, match_mmid_w4a4 });
    registry.add({ "hip.mul_mat_q4_0_w4a4_prefill", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 190,
                   DispatchSource::Common, match_dense_q4_0_w4a4 });
}

}  // namespace ggml::hrx
