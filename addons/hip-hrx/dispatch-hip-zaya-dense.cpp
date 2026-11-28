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

// ZAYA1 one-token matchers on kernels/zaya_decode_dense.hip:
//
//   hip.zaya_attn_out  res = ADD(MUL(ADD(MUL_MAT(Wo, x), b_hs), s_hs), rr)     (Wo Q4_K, Q8_0, Q4_0, IQ4_XS)
//                      [+ rr2 = MUL(ADD(res, b2), s2), the post-MoE residual side, when still free]
//   hip.zaya_norm_gemv h = MUL(RMS_NORM(res), w); down = ADD(MUL_MAT(W, h), bias)   (W F32)
//                      h is also published as a block_q8_1_x4 alternate (the expert GEMVs read it)
//
// following src/models/zaya.cpp. GGML_HRX_DISABLE_DISPATCH=hip.zaya_attn_out / hip.zaya_norm_gemv.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"
#include "zaya-decode-dispatches.h"

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kAttnOutKernels[] = { "zaya_attn_out_res_q4k", "zaya_attn_out_res_q80", "zaya_attn_out_res_q40",
                                             "zaya_attn_out_res_iq4xs" };  // zaya_weight_index order
constexpr const char * kNormGemvKernel = "zaya_norm_gemv_f32";
constexpr int64_t      kAttnOutRows    = 16;   // RPW * WAVES
constexpr int64_t      kAttnOutThreads = 256;
constexpr int64_t      kNormGemvRows   = 2;    // ROWS (8 waves per row)
constexpr int64_t      kNormGemvThreads = 512;
constexpr int64_t      kMaxK           = 4096;

bool launch_rows(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n       = parameters.find("output_size");
    const auto rows    = parameters.find("rows_per_workgroup");
    const auto threads = parameters.find("threads");
    if (n == parameters.end() || rows == parameters.end() || threads == parameters.end() || rows->second <= 0 ||
        n->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + rows->second - 1) / rows->second), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(threads->second), 1, 1 };
    return true;
}

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const auto & c = graph.index().consumers(id);
    return c.size() == 1 ? c.front() : nullptr;
}

bool is_free(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

const Value * f32_vec(const Graph & graph, ValueId id, int64_t n) {
    const Value * v = common_graph_value(graph, id);
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n ? v : nullptr;
}

bool cover(const DispatchMatchContext & context, DispatchMatch & match, const std::vector<const GraphNode *> & nodes) {
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    return true;
}

bool match_attn_out(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * mm    = context.root_node;
    if (mm == nullptr || !graph.has_index() || mm->op != GGML_OP_MUL_MAT || mm->inputs.size() != 2) {
        return false;
    }
    const Value * w = common_graph_value(graph, mm->inputs[0]);
    if (w == nullptr || zaya_weight_index(w->type) < 0 || !w->contiguous || w->ne[2] != 1 || w->ne[3] != 1 ||
        w->alias_source.value >= 0) {
        return false;
    }
    const int64_t k = w->ne[0], n = w->ne[1];
    const Value * x = f32_vec(graph, mm->inputs[1], k);
    if (x == nullptr || x->ne[0] != k || k % 256 != 0 || k > kMaxK || n % kAttnOutRows != 0 ||
        f32_vec(graph, mm->output, n) == nullptr) {
        return false;
    }
    const GraphNode * add_b = only_consumer(graph, mm->output);
    if (add_b == nullptr || !common_binary_node_is_add(*add_b) || add_b->inputs[0] != mm->output) {
        return false;
    }
    const Value *     b_hs  = f32_vec(graph, add_b->inputs[1], n);
    const GraphNode * mul_s = only_consumer(graph, add_b->output);
    if (b_hs == nullptr || mul_s == nullptr || !common_binary_node_is_mul(*mul_s) || mul_s->inputs[0] != add_b->output) {
        return false;
    }
    const Value *     s_hs = f32_vec(graph, mul_s->inputs[1], n);
    const GraphNode * sum  = only_consumer(graph, mul_s->output);
    if (s_hs == nullptr || sum == nullptr || !common_binary_node_is_add(*sum) || sum->inputs[0] != mul_s->output) {
        return false;
    }
    const Value * rr  = f32_vec(graph, sum->inputs[1], n);
    const Value * res = f32_vec(graph, sum->output, n);
    if (rr == nullptr || res == nullptr || res->alias_source.value >= 0 || res->storage == x->storage ||
        res->storage == rr->storage || !zaya_value_ready(context, rr)) {
        return false;
    }
    // the post-MoE residual side, MUL(ADD(res, b2), s2), if nothing has taken it yet
    std::vector<const GraphNode *> nodes = { mm, add_b, mul_s, sum };
    const Value * b2 = nullptr;
    const Value * s2 = nullptr;
    const Value * rr2 = nullptr;
    for (const GraphNode * a2 : graph.index().consumers(res->id)) {
        if (!is_free(context, a2) || !common_binary_node_is_add(*a2) || a2->inputs[0] != res->id) {
            continue;
        }
        const GraphNode * m2 = only_consumer(graph, a2->output);
        if (!is_free(context, m2) || !common_binary_node_is_mul(*m2) || m2->inputs[0] != a2->output) {
            continue;
        }
        b2  = f32_vec(graph, a2->inputs[1], n);
        s2  = f32_vec(graph, m2->inputs[1], n);
        rr2 = f32_vec(graph, m2->output, n);
        if (b2 != nullptr && s2 != nullptr && rr2 != nullptr && rr2->alias_source.value < 0) {
            nodes.push_back(a2);
            nodes.push_back(m2);
            break;
        }
        b2 = s2 = rr2 = nullptr;
    }
    if (!cover(context, match, nodes)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kAttnOutKernels[zaya_weight_index(w->type)]));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("input_size", k);
    p.emplace("output_size", n);
    p.emplace("with_rr2", rr2 != nullptr ? 1 : 0);
    p.emplace("rows_per_workgroup", kAttnOutRows);
    p.emplace("threads", kAttnOutThreads);
    const auto bind = [&](const Value * v) { dispatch.bindings.push_back({ v->id, 0, v->byte_count }); };
    bind(x);
    bind(w);
    bind(b_hs);
    bind(s_hs);
    bind(rr);
    bind(b2 != nullptr ? b2 : b_hs);
    bind(s2 != nullptr ? s2 : s_hs);
    bind(res);
    if (rr2 != nullptr) {
        bind(rr2);
    } else {
        const ValueId scratch(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
        match.transients.push_back({ scratch, "hip.zaya_attn_out.rr2_unused", res->byte_count, 256 });
        dispatch.bindings.push_back({ scratch, 0, res->byte_count });
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_norm_gemv(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * norm  = context.root_node;
    if (norm == nullptr || !graph.has_index() || norm->op != GGML_OP_RMS_NORM || norm->inputs.size() != 1) {
        return false;
    }
    const Value * res = common_graph_value(graph, norm->inputs[0]);
    if (res == nullptr || res->type != GGML_TYPE_F32 || !res->contiguous || res->ne[1] != 1 || res->ne[2] != 1 ||
        res->ne[3] != 1) {
        return false;
    }
    const int64_t k = res->ne[0];
    const RmsNormParams * eps = op_params_as<RmsNormParams>(norm->params);
    const GraphNode *     mul = only_consumer(graph, norm->output);
    if (k % 1024 != 0 || k > kMaxK || eps == nullptr || mul == nullptr || !common_binary_node_is_mul(*mul) ||
        mul->inputs[0] != norm->output) {
        return false;
    }
    const Value * norm_w = f32_vec(graph, mul->inputs[1], k);
    const Value * h      = f32_vec(graph, mul->output, k);
    if (norm_w == nullptr || h == nullptr || h->alias_source.value >= 0) {
        return false;
    }
    // the F32 projection of h (the router down projection) and its bias
    const GraphNode * mm = nullptr;
    for (const GraphNode * c : graph.index().consumers(h->id)) {
        if (c != nullptr && c->op == GGML_OP_MUL_MAT && c->inputs.size() == 2 && c->inputs[1] == h->id) {
            const Value * w = common_graph_value(graph, c->inputs[0]);
            if (w != nullptr && w->type == GGML_TYPE_F32 && w->contiguous && w->ne[0] == k && w->ne[2] == 1 &&
                w->ne[3] == 1 && w->ne[1] <= 1024) {
                mm = c;
            }
        }
    }
    if (mm == nullptr || !is_free(context, mm)) {
        return false;
    }
    const Value *     w   = common_graph_value(graph, mm->inputs[0]);
    const int64_t     n   = w->ne[1];
    const GraphNode * add = only_consumer(graph, mm->output);
    if (add == nullptr || !common_binary_node_is_add(*add) || add->inputs[0] != mm->output) {
        return false;
    }
    const Value * bias = f32_vec(graph, add->inputs[1], n);
    const Value * down = f32_vec(graph, add->output, n);
    if (bias == nullptr || down == nullptr || down->alias_source.value >= 0 || down->storage == res->storage ||
        h->storage == res->storage) {
        return false;
    }
    if (!cover(context, match, { norm, mul, mm, add })) {
        return false;
    }
    const auto next_id = [&]() {
        return ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                       static_cast<int32_t>(match.completion_counter_requests.size()));
    };
    const size_t  q8_bytes = ggml_row_size(GGML_TYPE_Q8_1, k);
    const ValueId q8 = next_id();
    const char *  q8_name = "hip.zaya_norm_gemv.q8_1_x4";
    Status        status;
    if (!match.metadata.append_alternate_value({ h->id, q8, GGML_TYPE_Q8_1, q8_bytes, q8_name }, status)) {
        match.status.append(status);
        match.covered_nodes.clear();
        return false;
    }
    match.transients.push_back({ q8, q8_name, q8_bytes, 256 });
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps->eps, sizeof(eps_bits));
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kNormGemvKernel));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("input_size", k);
    p.emplace("output_size", n);
    p.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    p.emplace("rows_per_workgroup", kNormGemvRows);
    p.emplace("threads", kNormGemvThreads);
    const auto bind = [&](const Value * v) { dispatch.bindings.push_back({ v->id, 0, v->byte_count }); };
    bind(res);
    bind(norm_w);
    bind(w);
    bind(bias);
    bind(h);
    dispatch.bindings.push_back({ q8, 0, q8_bytes });
    bind(down);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_zaya_dense_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("zaya_decode_dense")) {
        return;
    }
    for (const char * kAttnOutKernel : kAttnOutKernels) {
    register_checked_hip_kernel({ kAttnOutKernel,
                          "zaya_decode_dense",
                          { { "x", ResourceAccess::Read },
                            { "weight", ResourceAccess::Read },
                            { "b_hs", ResourceAccess::Read },
                            { "s_hs", ResourceAccess::Read },
                            { "rr", ResourceAccess::Read },
                            { "b2", ResourceAccess::Read },
                            { "s2", ResourceAccess::Read },
                            { "res", ResourceAccess::Write },
                            { "rr2", ResourceAccess::Write } },
                          { "input_size", "output_size", "with_rr2" },
                          { "output_size", "rows_per_workgroup", "threads" },
                          launch_rows });
    }
    register_checked_hip_kernel({ kNormGemvKernel,
                          "zaya_decode_dense",
                          { { "res", ResourceAccess::Read },
                            { "norm_weight", ResourceAccess::Read },
                            { "weight", ResourceAccess::Read },
                            { "bias", ResourceAccess::Read },
                            { "h", ResourceAccess::Write },
                            { "h_q8", ResourceAccess::Write },
                            { "down", ResourceAccess::Write } },
                          { "input_size", "output_size", "eps_bits" },
                          { "output_size", "rows_per_workgroup", "threads" },
                          launch_rows });
    // Above the Loom postops / mul_mat_add / rmsnorm matchers on these roots (<= 330).
    registry.add({ "hip.zaya_attn_out", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 700, DispatchSource::Common,
                   match_attn_out });
    registry.add({ "hip.zaya_norm_gemv", GGML_OP_RMS_NORM, DispatchMatchKind::Fused, 790, DispatchSource::Common,
                   match_norm_gemv });
}

}  // namespace ggml::hrx
