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

// One-token projection + residual ADD + the RMS norm that follows -> gemv_add_norm_*
// (kernels/gemv_add_norm_decode.hip):
//
//   y = ADD(MUL_MAT(W, x), residual);  n = MUL(RMS_NORM(y), norm_w)
//
// with W unmodified GGUF Q4_K, Q6_K or Q4_1, x one token. One dispatch writes y, n and the
// block_q8_1_x4 copy of n, published as n's Q8_1 alternate so the next projections (the HIP QKV
// and gate/up kernels, the Loom q8 matmuls) read it without their own quantize. On Qwen3 this
// takes the attention output projection with ffn_norm, and the ffn down projection with the next
// layer's attn_norm: two dispatches fewer per layer. Not in absorbed-MLA layers (deepseek2 / GLM-4.7-Flash:
// from_mla_v_b, after_mla_attention): there the Loom projections, hip.glm_moe.norm and the GLM MLA input
// matcher keep those norms, as the GLM decode path was measured.
//
// Priority 255 (Fused, MUL_MAT root): above the Loom projection + ADD matchers
// (kquant.mul_mat_add.decode_f32 185, common.mul_mat_postops 180). GGML_HRX_DISABLE_DISPATCH=hip.gemv_add_norm
// turns it off; GGML_HRX_HIP_GAN_VARIANT=<symbol> picks a kernel variant.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

struct Variant {
    const char * symbol;
    uint32_t     waves;
    uint32_t     rows_per_wave;
};

constexpr Variant kVariants[] = {
    { "gemv_add_norm_w32r1", 32, 1 }, { "gemv_add_norm_w8r1", 8, 1 }, { "gemv_add_norm_w8r2", 8, 2 },
    { "gemv_add_norm_w16r2", 16, 2 }, { "gemv_add_norm_w4r2", 4, 2 },
};
constexpr size_t kVariantCount = sizeof(kVariants) / sizeof(kVariants[0]);
constexpr size_t kDefault      = 0;

const Variant & chosen_variant() {
    static const Variant * v = [] {
        const char * env = std::getenv("GGML_HRX_HIP_GAN_VARIANT");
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
    const auto n = parameters.find("N");
    const uint32_t rows = kVariants[I].waves * kVariants[I].rows_per_wave;
    if (n == parameters.end() || n->second <= 0 || n->second % rows != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(n->second / rows), 1, 1 };
    geometry.workgroup_size  = { 32u * kVariants[I].waves, 1, 1 };
    return true;
}

constexpr HipLaunchFunction kLaunches[] = { launch<0>, launch<1>, launch<2>, launch<3>, launch<4> };
static_assert(sizeof(kLaunches) / sizeof(kLaunches[0]) == kVariantCount);

const Value * value_of(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

bool available(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
    return consumers.size() == 1 ? consumers.front() : nullptr;
}

bool ready(const DispatchMatchContext & context, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = context.graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(context.graph, *producer)) {
            return !available(context, producer);
        }
        if (producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

// True when |id| is the absorbed-MLA attention output (deepseek2, GLM-4.7-Flash): through layout aliases and
// CONT back to a MUL_MAT with a per-head (3D) weight, attn_v_b. That output projection and the ffn norm after
// it stay with the Loom projection and hip.glm_moe.norm, as the GLM decode path was measured (tg128 66.0 vs
// 65.2 tok/s with this matcher taking them).
bool from_mla_v_b(const Graph & graph, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr || producer->inputs.empty()) {
            return false;
        }
        if (producer->op == GGML_OP_MUL_MAT) {
            const Value * w = value_of(graph, producer->inputs[0]);
            return w != nullptr && w->ne[2] > 1;
        }
        if (producer->op != GGML_OP_CONT && !is_layout_alias_node(graph, *producer)) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

// True when |res_id| is the residual after an absorbed-MLA attention block, ADD(MUL_MAT(wo, MLA output), inpL):
// the ffn down projection of a dense deepseek2 layer, whose next-layer attn_norm the GLM path also keeps on Loom.
bool after_mla_attention(const Graph & graph, ValueId res_id) {
    const GraphNode * add = graph.index().producer(res_id);
    if (add == nullptr || !common_binary_node_is_add(*add)) {
        return false;
    }
    for (ValueId in : add->inputs) {
        const GraphNode * mm = graph.index().producer(in);
        if (mm != nullptr && mm->op == GGML_OP_MUL_MAT && mm->inputs.size() == 2 && from_mla_v_b(graph, mm->inputs[1])) {
            return true;
        }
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

DispatchBinding view(const Value * v) {
    return { v->storage_root, v->storage_offset, v->byte_count };
}

bool match_gemv_add_norm(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (!graph.has_index() || root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const MulMatParams * mp = op_params_as<MulMatParams>(root->params);
    if (mp != nullptr && mp->hint != 0) {
        return false;
    }
    const Value * w  = value_of(graph, root->inputs[0]);
    const Value * x  = value_of(graph, root->inputs[1]);
    const Value * mo = value_of(graph, root->output);
    if (w == nullptr || x == nullptr || mo == nullptr ||
        (w->type != GGML_TYPE_Q4_K && w->type != GGML_TYPE_Q6_K && w->type != GGML_TYPE_Q4_1) || !w->contiguous ||
        w->alias_source.value >= 0 ||
        w->ne[2] != 1 || w->ne[3] != 1) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1];
    // N <= 4096: the shapes measured faster (Qwen3 0.6B/4B/8B, hidden 1024/2560/4096). On Qwen3.8-27B
    // (hidden 5120) it was slower than the Loom projection + norm it replaced (tg64 12.38 -> 12.22).
    if (K < 256 || K % 256 != 0 || K > 65536 || N < 128 || N % 128 != 0 || N > 4096 || !f32_vector(x, K) ||
        !f32_vector(mo, N) || from_mla_v_b(graph, root->inputs[1])) {
        return false;
    }
    // ADD(mm, residual)
    const GraphNode * add = only_consumer(graph, root->output);
    if (add == nullptr || !common_binary_node_is_add(*add) || add->inputs.size() != 2 ||
        (add->inputs[0] == root->output) == (add->inputs[1] == root->output) || !available(context, add)) {
        return false;
    }
    const ValueId res_id = add->inputs[0] == root->output ? add->inputs[1] : add->inputs[0];
    const Value * res    = value_of(graph, res_id);
    const Value * y      = value_of(graph, add->output);
    if (!f32_vector(res, N) || !f32_vector(y, N) || y->alias_source.value >= 0 || !ready(context, res_id) ||
        graph.index().producer(res_id) == nullptr || after_mla_attention(graph, res_id)) {
        return false;
    }
    // y may be the residual buffer itself (same element per thread), not a shifted overlap
    if (overlaps(*res, *y) && res->storage_offset != y->storage_offset) {
        return false;
    }
    // RMS_NORM(y) -> MUL(norm_w): exactly one RMS_NORM among y's consumers
    const GraphNode * rms = nullptr;
    for (const GraphNode * c : graph.index().consumers(y->id)) {
        if (c != nullptr && c->op == GGML_OP_RMS_NORM) {
            if (rms != nullptr) {
                return false;
            }
            rms = c;
        }
    }
    if (rms == nullptr || rms->inputs.size() != 1 || !available(context, rms)) {
        return false;
    }
    const RmsNormParams * rp = op_params_as<RmsNormParams>(rms->params);
    if (rp == nullptr || !(rp->eps > 0.0f) || !std::isfinite(rp->eps)) {
        return false;
    }
    const GraphNode * mul = only_consumer(graph, rms->output);
    if (mul == nullptr || mul->op != GGML_OP_MUL || mul->inputs.size() != 2 || !available(context, mul) ||
        (mul->inputs[0] == rms->output) == (mul->inputs[1] == rms->output)) {
        return false;
    }
    const ValueId nw_id = mul->inputs[0] == rms->output ? mul->inputs[1] : mul->inputs[0];
    const Value * nw    = value_of(graph, nw_id);
    const Value * n     = value_of(graph, mul->output);
    if (!f32_vector(nw, N) || !f32_vector(n, N) || n->alias_source.value >= 0 || !ready(context, nw_id)) {
        return false;
    }
    if (overlaps(*n, *y) || overlaps(*n, *nw) || overlaps(*y, *x)) {
        return false;
    }

    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *x, K, 1, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    for (const GraphNode * node : { root, add, rms, mul }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            return false;
        }
    }
    const auto next_value = [&]() {
        return ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                       static_cast<int32_t>(match.completion_counter_requests.size()));
    };
    const size_t  q8_bytes = ggml_row_size(GGML_TYPE_Q8_1, N);
    const ValueId q8       = next_value();
    Status        status;
    if (!match.metadata.append_alternate_value({ n->id, q8, GGML_TYPE_Q8_1, q8_bytes, "hip.gemv_add_norm.q8_1_x4" },
                                               status)) {
        match.status.append(status);
        return false;
    }
    match.transients.push_back({ q8, "hip.gemv_add_norm.q8_1_x4", q8_bytes, 256 });
    const ValueId counter = next_value();
    match.completion_counter_requests.push_back({ counter, "hip.gemv_add_norm.completion_counter", 1 });

    uint32_t eps_bits;
    std::memcpy(&eps_bits, &rp->eps, 4);
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(chosen_variant().symbol));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("K", K);
    ip.emplace("N", N);
    ip.emplace("fmt", w->type == GGML_TYPE_Q6_K ? 1 : w->type == GGML_TYPE_Q4_1 ? 2 : 0);
    ip.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back(view(res));
    dispatch.bindings.push_back({ y->id, 0, y->byte_count });
    dispatch.bindings.push_back(view(nw));
    dispatch.bindings.push_back({ n->id, 0, n->byte_count });
    dispatch.bindings.push_back({ q8, 0, q8_bytes });
    dispatch.bindings.push_back({ counter, 0, sizeof(uint32_t) });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_gemv_add_norm_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("gemv_add_norm_decode")) {
        return;
    }
    for (size_t i = 0; i < kVariantCount; ++i) {
        register_checked_hip_kernel({
            kVariants[i].symbol,
            "gemv_add_norm_decode",
            { { "activation", ResourceAccess::Read },
              { "weight", ResourceAccess::Read },
              { "residual", ResourceAccess::Read },
              { "y", ResourceAccess::ReadWrite },
              { "norm_w", ResourceAccess::Read },
              { "normed", ResourceAccess::Write },
              { "q8_output", ResourceAccess::Write },
              { "counter", ResourceAccess::ReadWrite } },
            { "K", "N", "fmt", "eps_bits" },
            { "N" },
            kLaunches[i],
        });
    }
    registry.add({ "hip.gemv_add_norm", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 255, DispatchSource::Common,
                   match_gemv_add_norm });
}

}  // namespace ggml::hrx
