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

// GGML_OP_TOP_K_MASK on HRX (kernels/hrx_top_k_mask.hip) -> hip.top_k_mask (engine#679).
//
// Why it exists. Qwen3.8-Flash-Next (qwen4exp) builds its QSA selection mask with one fused TOP_K_MASK node when the
// layer's backend supports it (src/models/qwen4exp.cpp build_qsa_sel, cparams.fused_top_k_mask, resolved per context
// by llama_context::resolve_fused_ops). HRX had no TOP_K_MASK, so the context fell back to the unfused chain, whose
// CONCAT (i32), CUMSUM and CAST (f32 <-> i32) nodes have no HRX dispatch: they ran on the CPU and cut every decode step
// into separate HRX programs around them (profile 2026-11-20 at a 19,031-token prompt: 85 submissions per step,
// 39.4 ms of 143 ms with the GPU idle between them). Declaring the op here makes the fused node claimable, so the
// whole selection stays on the GPU.
//
// The matcher admits what the kernel serves (the CPU reference's semantics, ggml.h ggml_top_k_mask): f16 or f32
// mask/dst of the same type; i32 top_k, blocks, extra and f32 score with contiguous element 0; n_kv <= 262144 (the
// kernel's LDS bitmap); every count and element stride within u32. Optional sources are read by ggml slot
// (hip-node-sources.h), never by position. GGML_HRX_DISABLE_DISPATCH=hip.top_k_mask declines it (the claim follows).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kThreads  = 256;
constexpr int64_t kMaxCells = 262144;
constexpr int64_t kU32      = 0xFFFFFFFFll;

bool launch_top_k_mask(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto r = parameters.find("n_rows");
    if (r == parameters.end() || r->second <= 0 || r->second > kU32) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(r->second), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

// element 0 contiguous, element strides of dims 1..3 within u32 and whole elements
bool rows_ok(const Value & v, size_t elem) {
    if (v.nb[0] != elem || v.storage_offset % elem != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.nb[i] % elem != 0 || static_cast<int64_t>(v.nb[i] / elem) > kU32) {
            return false;
        }
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] < 1 || v.ne[i] > kU32 / 2) {
            return false;
        }
    }
    return true;
}

int64_t es(const Value & v, int i) {
    return static_cast<int64_t>(v.nb[i] / ggml_type_size(v.type));
}

bool match_top_k_mask(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * node  = context.root_node;
    if (node == nullptr || node->op != GGML_OP_TOP_K_MASK || dispatch_name_disabled("hip.top_k_mask") ||
        !node_sources_end_at(graph, *node, 5)) {
        return false;
    }
    const Value * mask   = node_source(graph, *node, 0);
    const Value * top_k  = node_source(graph, *node, 1);
    const Value * score  = node_source(graph, *node, 2);
    const Value * blocks = node_source(graph, *node, 3);
    const Value * extra  = node_source(graph, *node, 4);
    const Value * out    = graph.values().find(node->output);
    if (mask == nullptr || top_k == nullptr || out == nullptr) {
        return false;
    }
    if ((mask->type != GGML_TYPE_F16 && mask->type != GGML_TYPE_F32) || out->type != mask->type ||
        top_k->type != GGML_TYPE_I32 || (score != nullptr && score->type != GGML_TYPE_F32) ||
        (blocks != nullptr && blocks->type != GGML_TYPE_I32) || (extra != nullptr && extra->type != GGML_TYPE_I32)) {
        return false;
    }
    const size_t ts = ggml_type_size(mask->type);
    if (!rows_ok(*mask, ts) || !rows_ok(*out, ts) || !rows_ok(*top_k, 4) || (score && !rows_ok(*score, 4)) ||
        (blocks && !rows_ok(*blocks, 4)) || (extra && !rows_ok(*extra, 4))) {
        return false;
    }
    const int64_t n_kv = mask->ne[0];
    const int64_t ne1 = out->ne[1], ne2 = out->ne[2], ne3 = out->ne[3];
    const int64_t n_rows = ne1 * ne2 * ne3;
    // the constructor's shapes, re-checked: the matcher is the last gate before the kernel indexes them
    if (n_kv > kMaxCells || out->ne[0] != n_kv || top_k->ne[1] != ne1 || top_k->ne[2] != ne2 || top_k->ne[3] != ne3 ||
        ne1 % mask->ne[1] != 0 || ne2 % mask->ne[2] != 0 || ne3 % mask->ne[3] != 0 || n_rows > kU32 / 2) {
        return false;
    }
    if (score != nullptr && (score->ne[1] != ne1 || score->ne[2] != ne2 || score->ne[3] != ne3)) {
        return false;
    }
    if (blocks != nullptr && (blocks->ne[2] != 1 || blocks->ne[3] != 1 || (score && blocks->ne[1] != score->ne[0]))) {
        return false;
    }
    if (extra != nullptr && (extra->ne[1] != ne1 || extra->ne[2] != ne2 || extra->ne[3] != ne3)) {
        return false;
    }
    // the output is written while the inputs are read: no shared storage
    for (const Value * in : { mask, top_k, score, blocks, extra }) {
        if (in != nullptr && in->storage_root == out->storage_root) {
            return false;
        }
    }
    const int64_t n_pick = blocks ? blocks->ne[1] : score ? score->ne[0] : n_kv;

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(
        hip_kernel_ref(mask->type == GGML_TYPE_F16 ? "hrx_top_k_mask_f16" : "hrx_top_k_mask_f32"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_kv", n_kv);
    p.emplace("ne1", ne1);
    p.emplace("ne2", ne2);
    p.emplace("m1", mask->ne[1]);
    p.emplace("m2", mask->ne[2]);
    p.emplace("m3", mask->ne[3]);
    p.emplace("n_top", top_k->ne[0]);
    p.emplace("n_pick", n_pick);
    p.emplace("n_blk", blocks ? blocks->ne[0] : int64_t{ 0 });
    p.emplace("n_extra", extra ? extra->ne[0] : int64_t{ 0 });
    p.emplace("has_score", score ? int64_t{ 1 } : int64_t{ 0 });
    p.emplace("sm1", es(*mask, 1));
    p.emplace("sm2", es(*mask, 2));
    p.emplace("sm3", es(*mask, 3));
    p.emplace("sd1", es(*out, 1));
    p.emplace("sd2", es(*out, 2));
    p.emplace("sd3", es(*out, 3));
    p.emplace("sk1", es(*top_k, 1));
    p.emplace("sk2", es(*top_k, 2));
    p.emplace("sk3", es(*top_k, 3));
    p.emplace("ss1", score ? es(*score, 1) : int64_t{ 0 });
    p.emplace("ss2", score ? es(*score, 2) : int64_t{ 0 });
    p.emplace("ss3", score ? es(*score, 3) : int64_t{ 0 });
    p.emplace("sb1", blocks ? es(*blocks, 1) : int64_t{ 0 });
    p.emplace("se1", extra ? es(*extra, 1) : int64_t{ 0 });
    p.emplace("se2", extra ? es(*extra, 2) : int64_t{ 0 });
    p.emplace("se3", extra ? es(*extra, 3) : int64_t{ 0 });
    p.emplace("n_rows", n_rows);
    const auto bind = [&](const Value * v) {
        dispatch.bindings.push_back({ v->id, 0, v->byte_count });
    };
    bind(mask);
    bind(top_k);
    bind(score ? score : top_k);    // unread without a score
    bind(blocks ? blocks : top_k);  // unread with n_blk = 0
    bind(extra ? extra : top_k);    // unread with n_extra = 0
    bind(out);
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_top_k_mask_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_top_k_mask")) {
        return;
    }
    hip_declare_eager_op(GGML_OP_TOP_K_MASK);
    for (const char * name : { "hrx_top_k_mask_f16", "hrx_top_k_mask_f32" }) {
        register_checked_hip_kernel({ name,
                                      "hrx_top_k_mask",
                                      { { "mask", ResourceAccess::Read },
                                        { "top_k", ResourceAccess::Read },
                                        { "score", ResourceAccess::Read },
                                        { "blocks", ResourceAccess::Read },
                                        { "extra", ResourceAccess::Read },
                                        { "dst", ResourceAccess::Write } },
                                      { "n_kv", "ne1", "ne2", "m1", "m2", "m3", "n_top", "n_pick", "n_blk", "n_extra",
                                        "has_score", "sm1", "sm2", "sm3", "sd1", "sd2", "sd3", "sk1", "sk2", "sk3",
                                        "ss1", "ss2", "ss3", "sb1", "se1", "se2", "se3" },
                                      // every integer launch_top_k_mask reads: the executable cache key
                                      { "n_rows" },
                                      launch_top_k_mask });
    }
    registry.add({ "hip.top_k_mask", GGML_OP_TOP_K_MASK, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_top_k_mask });
}

}  // namespace ggml::hrx
