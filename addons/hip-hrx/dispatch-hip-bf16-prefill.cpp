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

// Prompt-batch dense matmuls on BF16 weights through the bf16 WMMA (kernels/hrx_bf16_prefill.hip):
//
//   hip.bf16_prefill.swiglu  gate = MUL_MAT(Wg, x), up = MUL_MAT(Wu, x), out = SWIGLU(gate, up), both weights BF16;
//                            also publishes a bf16 copy of out (a BF16 alternate) for the down projection
//   hip.bf16_prefill.mm      MUL_MAT(W, x) plus up to two following ADDs (a [N] bias and / or a residual shaped
//                            like the output)
//
// Both read x as a bf16 copy of the f32 input: an existing BF16 alternate (another matmul of the same input, or the
// swiglu output copy), or one hrx_bf16_from_f32 dispatch published as that alternate. The copy rounds to nearest
// even, as ggml-cpu's BF16 vec_dot does to its activation, and keeps the f32 exponent range: no prescale and no
// overflow below FLT_MAX. The weights go to the WMMA as stored. Before this, BF16 weights took the Loom
// ggml_mul_mat_f32_f32_wmma family, which narrows every weight to f16 per token tile (ggml_bf16_f16_vector4) and the
// activation to a 2^-6-prescaled f16.
//
// Admitted: W BF16 [K, N] packed rows (nb[1] = 2K, 16-byte aligned), K a multiple of 64, N >= 16 (a ragged last
// column tile is clamped on read and guarded on store), x and out f32, packed 2-D, at least kMinTokens rows (the
// few-token paths keep smaller batches).
//
// GGML_HRX_HIP_BF16_PREFILL_ACT: 2 (the default) keeps about 16 activation bits: x is two bf16 planes, hi = bf16(v) and
// lo = bf16(v - hi), each product hi * w + lo * w (twice the WMMAs, 64-row tiles); the swiglu copy is written the same
// way. 1 = one bf16 plane, the rounding ggml-cpu applies (fastest). Measured 2026-11-21 (gfx1151, performance mode,
// wiki.test.raw 8 x 512, KLD against an f32 reference = the F32 copy of the model on the CPU):
//   ZR1-1.5B-bf16      Loom 0.000002 / act=1 0.000073 / act=2 0.000001   pp512 Loom 2688, act=1 7389-7493, act=2 4400-4441
//   Sarashina2.2-3B    Loom 0.000001 / act=1 0.000053 / act=2 0.000000   pp512 Loom 496,  act=1 766-784,   act=2 691-706
// act=1 is as far from f32 as the CPU BF16 matmul itself (0.000079 / 0.000051), which is why its KLD against the CPU rose
// (two independent bf16 roundings); act=2 is closer to f32 than the Loom f16 path.
// GGML_HRX_HIP_BF16_PREFILL=1 turns both matchers on; unset or 0 = off (the default while it is measured).
// GGML_HRX_DISABLE_DISPATCH=hip.bf16_prefill turns them off as well.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject     = "hrx_bf16_prefill";
constexpr const char * kConvertKernel  = "hrx_bf16_from_f32";
constexpr const char * kConvertX2Kernel = "hrx_bf16x2_from_f32";
constexpr int64_t      kMinTokens      = 32;

bool enabled() {
    static const bool value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_BF16_PREFILL");
        return env != nullptr && *env != '\0' && std::atoi(env) != 0;
    }();
    return value;
}

// 1: one bf16 activation plane, 2 (default): hi + lo planes
int act_planes() {
    static const int value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_BF16_PREFILL_ACT");
        return env != nullptr && std::atoi(env) == 1 ? 1 : 2;
    }();
    return value;
}

struct Tile {
    int mt, nw, nf;
};

// m128 for batches of >= 256 tokens with enough workgroups to fill the 40 CUs, else the 64-row tile.
Tile mm_tile(int64_t N, int64_t T) {
    if (act_planes() == 2) {
        return { 64, 4, 2 };
    }
    const int64_t workgroups = ((T + 127) / 128) * ((N + 255) / 256);
    if (T >= 256 && workgroups >= 32) {
        return { 128, 8, 2 };
    }
    return { 64, 4, 2 };
}

Tile swiglu_tile(int64_t T) {
    return T >= 256 && act_planes() == 1 ? Tile{ 128, 8, 1 } : Tile{ 64, 8, 1 };
}

const char * symbol(bool swiglu, const Tile & t) {
    if (act_planes() == 2) {
        return swiglu ? "hrx_bf16x2_swiglu_m64_w8_f1" : "hrx_bf16x2_mm_m64_w4_f2";
    }
    if (swiglu) {
        return t.mt == 128 ? "hrx_bf16_swiglu_m128_w8_f1" : "hrx_bf16_swiglu_m64_w8_f1";
    }
    return t.mt == 128 ? "hrx_bf16_mm_m128_w8_f2" : "hrx_bf16_mm_m64_w4_f2";
}

int64_t param(const std::map<std::string, int64_t> & p, const char * name) {
    const auto it = p.find(name);
    return it == p.end() ? -1 : it->second;
}

template <int MT, int NW, int NF> bool launch_tile(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const int64_t n = param(p, "N"), t = param(p, "T");
    if (n <= 0 || t <= 0) {
        return false;
    }
    constexpr int64_t cols = 16 * NF * NW;
    g.workgroup_count = { static_cast<uint32_t>((t + MT - 1) / MT), static_cast<uint32_t>((n + cols - 1) / cols), 1 };
    g.workgroup_size  = { 32u * NW, 1, 1 };
    return true;
}

bool launch_convert(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const int64_t n = param(p, "n");
    if (n <= 0) {
        return false;
    }
    g.workgroup_count = { static_cast<uint32_t>((n + 1023) / 1024), 1, 1 };
    g.workgroup_size  = { 256, 1, 1 };
    return true;
}

const std::vector<const char *> & shape_parameter_names() {
    static const std::vector<const char *> names = { "K", "N", "T", "in_nb_t", "out_nb_t", "w_nb_n" };
    return names;
}

void register_kernels() {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    register_checked_hip_kernel({ kConvertX2Kernel,
                                  kCodeObject,
                                  { { "input", ResourceAccess::Read }, { "output", ResourceAccess::Write } },
                                  { "n" },
                                  { "n" },
                                  launch_convert });
    register_checked_hip_kernel({ kConvertKernel,
                                  kCodeObject,
                                  { { "input", ResourceAccess::Read }, { "output", ResourceAccess::Write } },
                                  { "n" },
                                  { "n" },
                                  launch_convert });
    std::vector<const char *> mm_params = shape_parameter_names();
    mm_params.push_back("has_bias");
    mm_params.push_back("has_residual");
    mm_params.push_back("group_m");
    const struct {
        const char *      name;
        HipLaunchFunction launch;
    } mm[] = { { "hrx_bf16_mm_m128_w8_f2", launch_tile<128, 8, 2> }, { "hrx_bf16_mm_m64_w4_f2", launch_tile<64, 4, 2> },
               { "hrx_bf16x2_mm_m64_w4_f2", launch_tile<64, 4, 2> } };
    for (const auto & k : mm) {
        register_checked_hip_kernel({ k.name,
                                      kCodeObject,
                                      { { "input", ResourceAccess::Read },
                                        { "weight", ResourceAccess::Read },
                                        { "bias", ResourceAccess::Read },
                                        { "residual", ResourceAccess::Read },
                                        { "output", ResourceAccess::ReadWrite } },
                                      mm_params,
                                      { "N", "T" },
                                      k.launch });
    }
    std::vector<const char *> sw_params = shape_parameter_names();
    sw_params.push_back("group_m");
    const struct {
        const char *      name;
        HipLaunchFunction launch;
    } sw[] = { { "hrx_bf16_swiglu_m128_w8_f1", launch_tile<128, 8, 1> },
               { "hrx_bf16_swiglu_m64_w8_f1", launch_tile<64, 8, 1> },
               { "hrx_bf16x2_swiglu_m64_w8_f1", launch_tile<64, 8, 1> } };
    for (const auto & k : sw) {
        register_checked_hip_kernel({ k.name,
                                      kCodeObject,
                                      { { "input", ResourceAccess::Read },
                                        { "gate_weight", ResourceAccess::Read },
                                        { "up_weight", ResourceAccess::Read },
                                        { "output", ResourceAccess::Write },
                                        { "bf16_output", ResourceAccess::Write } },
                                      sw_params,
                                      { "N", "T" },
                                      k.launch });
    }
}

bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) - 4;
}

// The bf16 copy of x shared by the matmuls that read it (scale 0: bf16 needs none).
bool prepare_bf16_input(const DispatchMatchContext & context, const Value & input, int64_t K, int64_t T,
                        DispatchMatch & match, DispatchBinding & binding) {
    const size_t bytes = static_cast<size_t>(T * K) * sizeof(ggml_bf16_t) * act_planes();
    if (const CommandPlanAlternateValue * alternate =
            find_alternate_value(context.graph, context.plan, input.id, GGML_TYPE_BF16, bytes, 0)) {
        binding = { alternate->alternate_value, 0, bytes };
        return true;
    }
    if (!fits_u32(T * K)) {
        return false;
    }
    constexpr const char * name = "hip.bf16_prefill.bf16";
    const ValueId activation(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    match.transients.push_back({ activation, name, bytes, 256 });
    Dispatch convert;
    convert.kernel = make_kernel_specialization(hip_kernel_ref(act_planes() == 2 ? kConvertX2Kernel : kConvertKernel));
    convert.kernel.integer_parameters.emplace("n", T * K);
    convert.bindings.push_back({ input.id, 0, input.byte_count });
    convert.bindings.push_back({ activation, 0, bytes });
    match.dispatches.push_back(std::move(convert));
    Status status;
    if (!match.metadata.append_alternate_value({ input.id, activation, GGML_TYPE_BF16, bytes, name, 0 }, status)) {
        match.status.append(status);
        return false;
    }
    binding = { activation, 0, bytes };
    return true;
}

// w_nb_n is in bf16 elements (the kernel indexes the weight as uint16_t)
bool put_shape(Dispatch & d, int64_t K, int64_t N, int64_t T, const Value & w) {
    const int64_t values[] = { K, N, T, K, N, static_cast<int64_t>(w.nb[1] / sizeof(ggml_bf16_t)) };
    const auto &  names    = shape_parameter_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (!fits_u32(values[i])) {
            return false;
        }
        d.kernel.integer_parameters.emplace(names[i], values[i]);
    }
    return true;
}

// Raster groups of 256 tokens when the bf16 x is larger than 32 MiB (hip.dense_prefill's rule), else the plain order.
int64_t group_m(const Tile & t, int64_t K, int64_t T) {
    constexpr int64_t kGroupedInputBytes = int64_t{ 32 } << 20;
    if (T * K * static_cast<int64_t>(sizeof(ggml_bf16_t)) <= kGroupedInputBytes) {
        return 0;
    }
    const int64_t row_tiles = (T + t.mt - 1) / t.mt;
    const int64_t m         = 256 / t.mt > 0 ? 256 / t.mt : 1;
    return m < row_tiles ? m : 0;
}

bool node_uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

struct Bf16MatMul {
    const Value * input  = nullptr;
    const Value * weight = nullptr;
    const Value * output = nullptr;
    int64_t       K = 0, N = 0, T = 0;
};

bool match_bf16(const Graph & graph, const GraphNode * node, Bf16MatMul & m) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * w   = common_graph_value(graph, node->inputs[0]);
    const Value * x   = common_graph_value(graph, node->inputs[1]);
    const Value * out = common_graph_value(graph, node->output);
    if (w == nullptr || x == nullptr || out == nullptr || w->type != GGML_TYPE_BF16 || x->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32 || !common_is_2d(*w) || !common_is_2d(*x) || !common_is_2d(*out) ||
        !w->contiguous || !x->contiguous || !out->contiguous) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1], T = x->ne[1];
    if (K <= 0 || K % 64 != 0 || K > (1 << 20) || x->ne[0] != K || out->ne[0] != N || out->ne[1] != T || N < 16 ||
        T < kMinTokens || w->nb[1] != static_cast<size_t>(K) * sizeof(ggml_bf16_t) || w->alias_source.value >= 0 ||
        w->storage_offset % 16 != 0 || x->storage == out->storage || w->storage == out->storage) {
        return false;
    }
    m = { x, w, out, K, N, T };
    return true;
}

bool match_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    Bf16MatMul    root;
    if (!enabled() || !graph.has_index() || !match_bf16(graph, context.root_node, root)) {
        return false;
    }
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr) {
        return false;
    }
    const GraphNode * glu = consumers.front();
    BinaryKind        op;
    if (glu->inputs.size() != 2 || !common_fused_binary_kind_from_params(glu->params, op) ||
        op != BinaryKind::SwiGLU || !node_uncovered(context, glu)) {
        return false;
    }
    const GluParams * glu_params = op_params_as<GluParams>(glu->params);
    if (glu_params != nullptr && glu_params->swapped) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    const bool root_is_up   = glu->inputs[1] == context.root_node->output;
    if (root_is_gate == root_is_up) {
        return false;
    }
    const ValueId     peer_id = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer    = graph.index().producer(peer_id);
    Bf16MatMul        other;
    if (peer == nullptr || peer == context.root_node || !node_uncovered(context, peer) ||
        !match_bf16(graph, peer, other)) {
        return false;
    }
    const std::vector<const GraphNode *> & peer_consumers = graph.index().consumers(peer_id);
    if (peer_consumers.size() != 1 || peer_consumers.front() != glu) {
        return false;
    }
    if (other.input->id != root.input->id || other.K != root.K || other.N != root.N || other.T != root.T ||
        other.weight->nb[1] != root.weight->nb[1] || other.weight->storage == root.weight->storage) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_same_shape(*output, *root.output) || output->alias_source.value >= 0 ||
        output->storage == root.input->storage) {
        return false;
    }
    const Bf16MatMul & gate = root_is_gate ? root : other;
    const Bf16MatMul & up   = root_is_gate ? other : root;

    DispatchBinding activation;
    if (!prepare_bf16_input(context, *root.input, root.K, root.T, match, activation)) {
        return false;
    }
    const Tile tile = swiglu_tile(root.T);
    Dispatch   dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol(true, tile)));
    if (!put_shape(dispatch, root.K, root.N, root.T, *root.weight)) {
        return false;
    }
    dispatch.kernel.integer_parameters.emplace("group_m", group_m(tile, root.K, root.T));
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ gate.weight->id, 0, gate.weight->byte_count });
    dispatch.bindings.push_back({ up.weight->id, 0, up.weight->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    const size_t           bf16_bytes = static_cast<size_t>(root.T * root.N) * sizeof(ggml_bf16_t) * act_planes();
    const ValueId          bf16_output(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    constexpr const char * bf16_name = "hip.bf16_prefill.swiglu_bf16";
    match.transients.push_back({ bf16_output, bf16_name, bf16_bytes, 256 });
    dispatch.bindings.push_back({ bf16_output, 0, bf16_bytes });
    Status status;
    if (!match.metadata.append_alternate_value({ output->id, bf16_output, GGML_TYPE_BF16, bf16_bytes, bf16_name, 0 },
                                               status)) {
        match.status.append(status);
        return false;
    }
    const GraphNode * gate_node = root_is_gate ? context.root_node : peer;
    const GraphNode * up_node   = root_is_gate ? peer : context.root_node;
    if (!append_covered_node_index_once(graph, context.covered_nodes, gate_node, match.covered_nodes) ||
        !append_covered_node_index_once(graph, context.covered_nodes, up_node, match.covered_nodes) ||
        !append_covered_node_index_once(graph, context.covered_nodes, glu, match.covered_nodes)) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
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

bool match_mm(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    Bf16MatMul    m;
    if (!enabled() || !graph.has_index() || !match_bf16(graph, context.root_node, m)) {
        return false;
    }
    // up to two single-consumer ADDs: a bias row and / or a residual of the output's shape
    const Value *                  current  = m.output;
    const Value *                  bias     = nullptr;
    const Value *                  residual = nullptr;
    std::vector<const GraphNode *> adds;
    for (int i = 0; i < 2; ++i) {
        const GraphNode * add = common_mul_mat_id_find_only_consumer_with_op(graph, current->id, GGML_OP_ADD);
        if (add == nullptr || !common_mul_mat_id_binary_node_is_add(*add) || add->inputs.size() != 2 ||
            !node_uncovered(context, add)) {
            break;
        }
        const bool    lhs   = add->inputs[0] == current->id;
        const Value * other = common_graph_value(graph, lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum   = common_graph_value(graph, add->output);
        if (other == nullptr || sum == nullptr || sum->type != GGML_TYPE_F32 || !sum->contiguous ||
            !common_mul_mat_id_same_shape(*sum, *m.output) || (!lhs && add->inputs[1] != current->id)) {
            break;
        }
        // the fused dispatch runs at the MUL_MAT's place, so the addend must be ready by then
        if (const GraphNode * producer = graph.index().producer(other->id)) {
            size_t producer_index = 0;
            if (!graph.index().node_index(producer, producer_index) || producer_index >= context.root_index) {
                break;
            }
        }
        if (bias == nullptr && is_bias_of(*other, m.N)) {
            bias = other;
        } else if (residual == nullptr && other->type == GGML_TYPE_F32 && other->contiguous &&
                   common_mul_mat_id_same_shape(*other, *m.output) && other->storage_offset % 4 == 0) {
            residual = other;
        } else {
            break;
        }
        adds.push_back(add);
        current = sum;
    }
    if (current->storage == m.input->storage || current->storage == m.weight->storage ||
        (bias != nullptr && current->storage == bias->storage)) {
        return false;
    }
    DispatchBinding activation;
    if (!prepare_bf16_input(context, *m.input, m.K, m.T, match, activation)) {
        return false;
    }
    const Tile tile = mm_tile(m.N, m.T);
    Dispatch   dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol(false, tile)));
    if (!put_shape(dispatch, m.K, m.N, m.T, *m.weight)) {
        return false;
    }
    dispatch.kernel.integer_parameters.emplace("has_bias", bias != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("has_residual", residual != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("group_m", group_m(tile, m.K, m.T));
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
    // an unused bias / residual slot binds the weight (read-only; the kernel does not read it)
    const Value * b = bias != nullptr ? bias : m.weight;
    const Value * r = residual != nullptr ? residual : m.weight;
    dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    dispatch.bindings.push_back({ r->id, 0, r->byte_count });
    dispatch.bindings.push_back({ current->id, 0, current->byte_count });
    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node, match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add : adds) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, add, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_bf16_prefill_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject) || !enabled()) {
        return;
    }
    register_kernels();
    // the same slots as hip.dense_prefill (which takes no BF16 weight): swiglu above the Loom gate/up prefill
    // matchers (285..310), mm above the generic f32 WMMA matmuls (unary 290, postops 180, plain 80)
    registry.add({ "hip.bf16_prefill.swiglu", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 312, DispatchSource::Common,
                   match_swiglu });
    registry.add({ "hip.bf16_prefill.mm", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 299, DispatchSource::Common,
                   match_mm });
}

}  // namespace ggml::hrx
