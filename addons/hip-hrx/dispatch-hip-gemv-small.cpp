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

// hip.gemv_small: decode MUL_MAT (1..8 tokens) for latency-bound shapes, optionally with the
// following same-shape ADD (kernels/hrx_gemv_small.hip). Admitted:
//   - F32 / F16 / BF16 weights with at most kMaxRowsFloat output rows (routers, gates, the
//     hyper-connection inject, GDN alpha/beta, indexer projections);
//   - Q8_0 weights whose K is not a multiple of 256 (the K-quant decode GEMV needs that), e.g. the
//     Qwen3.8-Flash-Next hyper-connection up-projections (K = 320).
// Registered as Fused, so it is tried before the SingleOp Loom decode GEMV: one token at 75 (fused
// matchers above it keep their shapes), 2..8 tokens at 300, above the Loom f32 WMMA matmul +
// unary/postops fusions (290/180) that took verify batches (Flash-Next MTP: 409 dispatches, 16 ms
// per step).
// GGML_HRX_HIP_GEMV_SMALL=0 turns it off.
//
// hip.gemv_small_prefill: the same shape family at prefill token counts (9+): F32 weights with at
// most kPrefillMaxRows output rows, e.g. the GDN alpha / beta projections (Qwen3.8-27B: K 5120,
// N 48, one each per GDN layer, 96 dispatches per 512-token ubatch). The generic f32 WMMA tile
// spends ~0.67 ms on one of those (~0.4 TFLOP/s) because 48 rows fill a fraction of its tile;
// the prefill body stages the token tile's activations in LDS once and walks every row from it.
// Registered as SingleOp just above common.mul_mat.f32_f32_wmma (80), so the post-op fusions
// (180) keep their batches.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "fn-graph.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kMaxTokens        = 8;
constexpr int64_t kMaxRowsFloat     = 4096;
constexpr int64_t kPrefillMinTokens = kMaxTokens + 1;
constexpr int64_t kPrefillMaxRows   = 128;  // 8 waves x 16 rows (hrx_gemv_small_prefill_f32_r16)
constexpr int64_t kPrefillTile      = 8;    // tokens per workgroup (kTok in the prefill body)
constexpr int64_t kThreads          = 256;

// smallest rows-per-wave variant that covers n (the body's _r<R> is R x 8 waves)
const char * prefill_symbol(int64_t n) {
    if (n <= 8) {
        return "hrx_gemv_small_prefill_f32_r1";
    }
    if (n <= 16) {
        return "hrx_gemv_small_prefill_f32_r2";
    }
    if (n <= 32) {
        return "hrx_gemv_small_prefill_f32_r4";
    }
    if (n <= 48) {
        return "hrx_gemv_small_prefill_f32_r6";
    }
    if (n <= 64) {
        return "hrx_gemv_small_prefill_f32_r8";
    }
    return "hrx_gemv_small_prefill_f32_r16";
}

struct Format {
    ggml_type    type;
    const char * plain;
    const char * add;
    int64_t      unit;  // elements per lane step
};

constexpr Format kFormats[] = {
    { GGML_TYPE_F32, "hrx_gemv_small_f32", "hrx_gemv_small_add_f32", 4 },
    { GGML_TYPE_F16, "hrx_gemv_small_f16", "hrx_gemv_small_add_f16", 4 },
    { GGML_TYPE_BF16, "hrx_gemv_small_bf16", "hrx_gemv_small_add_bf16", 4 },
    { GGML_TYPE_Q8_0, "hrx_gemv_small_q8_0", "hrx_gemv_small_add_q8_0", 32 },
};

const Format * find_format(ggml_type type) {
    for (const Format & f : kFormats) {
        if (f.type == type) {
            return &f;
        }
    }
    return nullptr;
}

bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_GEMV_SMALL");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

bool packed_f32(const Value & v) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] <= 0 || v.nb[i] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(v.ne[i]);
    }
    return v.type == GGML_TYPE_F32;
}

// lanes per row: enough that each lane has about 4 units, between 4 and 256
int64_t group_log2_for(int64_t units) {
    int64_t log2 = 2;
    while (log2 < 8 && (int64_t{ 1 } << log2) * 4 < units) {
        ++log2;
    }
    return log2;
}

bool launch_gemv_small(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_size");
    const auto g = parameters.find("group_log2");
    if (n == parameters.end() || g == parameters.end() || n->second <= 0 || g->second < 2 || g->second > 8) {
        return false;
    }
    const int64_t rows = kThreads >> g->second;
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + rows - 1) / rows), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

struct Admitted {
    const Format * format = nullptr;
    const Value *  w      = nullptr;
    const Value *  x      = nullptr;
    const Value *  out    = nullptr;
    int64_t        k = 0, n = 0, t = 0;
};

Admitted admit(const Graph & graph, const GraphNode * node, int64_t max_tokens = kMaxTokens,
               int64_t max_rows = kMaxRowsFloat) {
    Admitted a;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return a;
    }
    const Value * w   = graph.values().find(node->inputs[0]);
    const Value * x   = graph.values().find(node->inputs[1]);
    const Value * out = graph.values().find(node->output);
    if (w == nullptr || x == nullptr || out == nullptr || x->type != GGML_TYPE_F32 || !packed_f32(*out)) {
        return a;
    }
    const Format * f = find_format(w->type);
    if (f == nullptr) {
        return a;
    }
    const int64_t k = w->ne[0], n = w->ne[1], t = x->ne[1];
    if (k <= 0 || k % f->unit != 0 || x->ne[0] != k || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 ||
        x->ne[3] != 1 || out->ne[0] != n || out->ne[1] != t || t < 1 || t > max_tokens || n > (1 << 24) ||
        k > (1 << 20)) {
        return a;
    }
    // where the kernel pays: few rows for the float formats, K % 256 != 0 for Q8_0
    if (f->type == GGML_TYPE_Q8_0 ? (k % 256 == 0) : (n > max_rows)) {
        return a;
    }
    const size_t row_bytes = ggml_row_size(w->type, k);
    // vector loads: 16-byte f32 rows and activations, 8-byte f16/bf16 rows, 2-byte Q8_0 blocks
    const size_t w_align = f->type == GGML_TYPE_F32 ? 16 : (f->type == GGML_TYPE_Q8_0 ? 2 : 8);
    if (w->nb[1] < row_bytes || w->nb[1] % w_align != 0 || w->storage_offset % w_align != 0 ||
        x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->storage_offset % 16 != 0 ||
        w->nb[1] > std::numeric_limits<uint32_t>::max() ||
        x->nb[1] / sizeof(float) > std::numeric_limits<uint32_t>::max()) {
        return a;
    }
    a.format = f;
    a.w      = w;
    a.x      = x;
    a.out    = out;
    a.k      = k;
    a.n      = n;
    a.t      = t;
    return a;
}

bool match_hip_gemv_small_impl(const DispatchMatchContext & context, DispatchMatch & match, bool multi_token) {
    if (!enabled()) {
        return false;
    }
    const Admitted a = admit(context.graph, context.root_node);
    if (a.format == nullptr || (a.t > 1) != multi_token || !graph_has_hyperconnections(context.graph)) {
        return false;  // Flash-Next only (fn-graph.h)
    }

    // optional ADD of a same-shape packed residual
    const GraphNode * add_node = nullptr;
    const Value *     residual = nullptr;
    const Value *     output   = a.out;
    if (context.graph.has_index()) {
        const GraphNode * cand = common_find_only_consumer_with_op(context.graph, a.out->id, GGML_OP_ADD);
        if (cand != nullptr && common_binary_node_is_add(*cand) && cand->inputs.size() == 2) {
            const ValueId other_id = cand->inputs[0] == a.out->id ? cand->inputs[1] : cand->inputs[0];
            const Value * other    = context.graph.values().find(other_id);
            const Value * sum      = context.graph.values().find(cand->output);
            size_t        add_index = 0;
            // one token, float weights: leave matmul + residual ADD to the Loom decode fusion (ZAYA1-8B
            // tg128 measured 92.8 -> 91.0 with this kernel taking them)
            if (!multi_token && a.format->type != GGML_TYPE_Q8_0) {
                return false;
            }
            if (other != nullptr && sum != nullptr && other_id != a.out->id && packed_f32(*other) &&
                packed_f32(*sum) && other->ne == a.out->ne && sum->ne == a.out->ne &&
                context.graph.index().node_index(cand, add_index) && add_index < context.covered_nodes.size() &&
                !context.covered_nodes[add_index]) {
                // the residual must already exist when this dispatch runs at the MUL_MAT's position
                const GraphNode * producer = context.graph.index().producer(other_id);
                size_t            producer_index = 0;
                const bool ready = producer == nullptr ||
                                   (context.graph.index().node_index(producer, producer_index) &&
                                    producer_index < context.root_index);
                if (ready) {
                    add_node = cand;
                    residual = other;
                    output   = sum;
                }
            }
        }
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(add_node ? a.format->add : a.format->plain));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("k_size", a.k);
    p.emplace("n_size", a.n);
    p.emplace("t_count", a.t);
    p.emplace("w_s1", static_cast<int64_t>(a.w->nb[1]));
    p.emplace("x_s1", static_cast<int64_t>(a.x->nb[1] / sizeof(float)));
    p.emplace("group_log2", group_log2_for(a.k / a.format->unit));
    dispatch.bindings.push_back({ a.w->id, 0, a.w->byte_count });
    dispatch.bindings.push_back({ a.x->id, 0, a.x->byte_count });
    if (residual != nullptr) {
        dispatch.bindings.push_back({ residual->id, 0, residual->byte_count });
    }
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, context.root_node,
                                        match.covered_nodes)) {
        return false;
    }
    if (add_node != nullptr &&
        !append_covered_node_index_once(context.graph, context.covered_nodes, add_node, match.covered_nodes)) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_hip_gemv_small_one(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_hip_gemv_small_impl(context, match, false);
}

bool match_hip_gemv_small_tokens(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_hip_gemv_small_impl(context, match, true);
}

bool launch_gemv_small_prefill(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto t = parameters.find("t_count");
    if (t == parameters.end() || t->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { 1, static_cast<uint32_t>((t->second + kPrefillTile - 1) / kPrefillTile), 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

// F32 few-row weights at prefill token counts (no fusion, no hyper-connection gate: this is the GDN
// alpha / beta shape in every hybrid model, not a Flash-Next speciality)
bool match_hip_gemv_small_prefill(const DispatchMatchContext & context, DispatchMatch & match) {
    if (!enabled()) {
        return false;
    }
    const Admitted a = admit(context.graph, context.root_node, std::numeric_limits<int64_t>::max(), kPrefillMaxRows);
    if (a.format == nullptr || a.format->type != GGML_TYPE_F32 || a.t < kPrefillMinTokens) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(prefill_symbol(a.n)));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("k_size", a.k);
    p.emplace("n_size", a.n);
    p.emplace("t_count", a.t);
    // the prefill body indexes the weight and the activations as float4 through float pointers, so both strides are in
    // floats (the decode matchers above pass w_s1 in bytes because their kernels walk uint8_t rows)
    p.emplace("w_s1", static_cast<int64_t>(a.w->nb[1] / sizeof(float)));
    p.emplace("x_s1", static_cast<int64_t>(a.x->nb[1] / sizeof(float)));
    dispatch.bindings.push_back({ a.w->id, 0, a.w->byte_count });
    dispatch.bindings.push_back({ a.x->id, 0, a.x->byte_count });
    dispatch.bindings.push_back({ a.out->id, 0, a.out->byte_count });

    if (!append_covered_node_index_once(context.graph, context.covered_nodes, context.root_node,
                                        match.covered_nodes)) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_gemv_small_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_gemv_small")) {
        return;
    }
    static const std::vector<const char *> kLaunch   = { "k_size", "n_size", "t_count", "w_s1", "x_s1", "group_log2" };
    static const std::vector<const char *> kWorkload = { "n_size", "group_log2" };
    for (const Format & f : kFormats) {
        register_checked_hip_kernel({ f.plain,
                              "hrx_gemv_small",
                              { { "weight", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              kLaunch,
                              kWorkload,
                              launch_gemv_small });
        register_checked_hip_kernel({ f.add,
                              "hrx_gemv_small",
                              { { "weight", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "residual", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              kLaunch,
                              kWorkload,
                              launch_gemv_small });
    }
    // one token: just above the Loom f32 decode matchers (70 / 60); 2..8 tokens: above the Loom f32 WMMA
    // unary / postops fusions (290 / 180) that otherwise take verify batches
    registry.add({ "hip.gemv_small", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 75, DispatchSource::Common,
                   match_hip_gemv_small_one });
    registry.add({ "hip.gemv_small_tokens", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 300, DispatchSource::Common,
                   match_hip_gemv_small_tokens });
    // prefill: FUSED, 85. The kind decides the pass, not the number: DispatchRegistryBuilder::build() orders a root
    // op's registrations as `group.ordered = group.fused` then appends `group.single_op`
    // (dispatch-registration/dispatch-registry.cpp), and common.mul_mat.f32_f32_wmma is Fused/80 - a SingleOp
    // registration at any priority is only reached after every fused matcher has declined. Below the post-op
    // fusions (180) and above common.mul_mat.f32_f32_wmma_batched (82) / f32_f32_wmma (80); the batched shapes
    // this would otherwise take are declined by admit() anyway (ne[2] != 1).
    for (const char * symbol : { "hrx_gemv_small_prefill_f32_r1", "hrx_gemv_small_prefill_f32_r2",
                                 "hrx_gemv_small_prefill_f32_r4", "hrx_gemv_small_prefill_f32_r6",
                                 "hrx_gemv_small_prefill_f32_r8", "hrx_gemv_small_prefill_f32_r16" }) {
        register_checked_hip_kernel({ symbol,
                              "hrx_gemv_small",
                              { { "weight", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "k_size", "n_size", "t_count", "w_s1", "x_s1" },
                              { "n_size", "t_count" },
                              launch_gemv_small_prefill });
    }
    registry.add({ "hip.gemv_small_prefill", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 85, DispatchSource::Common,
                   match_hip_gemv_small_prefill });
}

}  // namespace ggml::hrx
