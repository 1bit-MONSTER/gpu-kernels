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

// hip.zaya_attn: one-token FLASH_ATTN_EXT over a short f16 KV cache view (<= 1024 cells, head
// dim 128, <= 4 KV heads, <= 4 query heads per KV head, no ALiBi / softcap / sinks) on
// kernels/zaya_attn_decode.hip, one workgroup per query head. Longer caches stay on the Loom
// decode-split kernel.
// GGML_HRX_DISABLE_DISPATCH=hip.zaya_attn turns it off.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-kernel-registry.h"
#include "zaya-decode-dispatches.h"

#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr const char * kAttnKernel = "zaya_attn_decode_f16";
constexpr int64_t      kHead       = 128;
constexpr int64_t      kMaxKeys    = 1024;
// Measured faster only on ZAYA1's shapes (8 query / 2 KV heads); with 8 KV heads (Qwen3-4B) it
// was 0.4 % slower than the Loom kernel, so other layouts keep the Loom path.
constexpr int64_t      kMaxKvHeads = 4;
// A workgroup per query head reads its KV head again for every query head of the group. With 8 query
// heads per KV head (Qwen3-Coder-30B-A3B, 32 / 4) the model was slower with this kernel than with the
// Loom decode path (llama-bench, performance mode, medians of 3: tg128 88.42 vs 90.46 tok/s, tg64 at
// depth 768 79.14 vs 86.43), so it takes groups of at most 4 (ZAYA1: 8 / 2).
constexpr int64_t      kMaxGroup   = 4;

bool launch_attn(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto heads = parameters.find("n_head");
    if (heads == parameters.end() || heads->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(heads->second), 1, 1 };
    geometry.workgroup_size  = { 1024, 1, 1 };
    return true;
}

// [128, cells, heads] f16 view; element strides through |row|, |head|; byte span
bool kv_view(const Value * v, int64_t cells, int64_t heads, size_t align, int64_t & row, int64_t & head, size_t & span) {
    if (v == nullptr || v->type != GGML_TYPE_F16 || v->ne[0] != kHead || v->ne[1] != cells || v->ne[2] != heads ||
        v->ne[3] != 1 || v->nb[0] != 2 || v->nb[1] % align != 0 || v->nb[2] % align != 0 ||
        v->storage_offset % align != 0) {
        return false;
    }
    row  = static_cast<int64_t>(v->nb[1] / 2);
    head = static_cast<int64_t>(v->nb[2] / 2);
    span = static_cast<size_t>(cells - 1) * v->nb[1] + static_cast<size_t>(heads - 1) * v->nb[2] + kHead * 2;
    return row >= kHead && row <= (1 << 20) && head <= (1 << 20);
}

bool match_attn(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * fa    = context.root_node;
    // q, k, v and the mask in src[0..3], no sinks (src[4]): node->inputs drops null sources (hip-node-sources.h)
    if (fa == nullptr || !graph.has_index() || fa->op != GGML_OP_FLASH_ATTN_EXT ||
        !node_sources_end_at(graph, *fa, 4)) {
        return false;
    }
    const Value * q    = node_source(graph, *fa, 0);
    const Value * k    = node_source(graph, *fa, 1);
    const Value * v    = node_source(graph, *fa, 2);
    const Value * mask = node_source(graph, *fa, 3);
    const Value * out  = common_graph_value(graph, fa->output);
    const FlashAttnExtParams * params = op_params_as<FlashAttnExtParams>(fa->params);
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || out == nullptr || params == nullptr ||
        params->max_bias != 0.0f || params->logit_softcap != 0.0f || q->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t n_head = q->ne[2], cells = k->ne[1], n_kv = k->ne[2];
    if (q->ne[0] != kHead || q->ne[1] != 1 || q->ne[3] != 1 || q->nb[0] != 4 || q->nb[2] != kHead * 4 ||
        q->storage_offset % 16 != 0 || cells < 1 || cells > kMaxKeys || n_kv < 1 || n_kv > kMaxKvHeads ||
        n_head % n_kv != 0 || n_head / n_kv > kMaxGroup || n_head > 256) {
        return false;
    }
    int64_t k_row = 0, k_head = 0, v_row = 0, v_head = 0;
    size_t  k_span = 0, v_span = 0;
    if (!kv_view(k, cells, n_kv, 16, k_row, k_head, k_span) || !kv_view(v, cells, n_kv, 8, v_row, v_head, v_span)) {
        return false;
    }
    if (mask->type != GGML_TYPE_F16 || !mask->contiguous || mask->ne[0] != cells || mask->ne[1] != 1 ||
        mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (!out->contiguous || out->element_count != n_head * kHead || out->alias_source.value >= 0) {
        return false;
    }
    if (!append_covered_node_index_once(graph, context.covered_nodes, fa, match.covered_nodes)) {
        return false;
    }
    // the output's single layout alias (kqv_out), as the Loom attention matchers take it
    const auto & consumers = graph.index().consumers(out->id);
    if (consumers.size() == 1 && consumers.front() != nullptr && is_layout_alias_node(graph, *consumers.front())) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, consumers.front(), match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &params->scale, sizeof(scale_bits));
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kAttnKernel));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("n_keys", cells);
    p.emplace("n_head", n_head);
    p.emplace("n_kv", n_kv);
    p.emplace("k_row", k_row);
    p.emplace("k_head", k_head);
    p.emplace("v_row", v_row);
    p.emplace("v_head", v_head);
    p.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    dispatch.bindings.push_back({ q->storage_root, q->storage_offset, static_cast<size_t>(n_head * kHead * 4) });
    dispatch.bindings.push_back({ k->storage_root, k->storage_offset, k_span });
    dispatch.bindings.push_back({ v->storage_root, v->storage_offset, v_span });
    dispatch.bindings.push_back({ mask->id, 0, mask->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_zaya_attn_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("zaya_attn_decode")) {
        return;
    }
    register_checked_hip_kernel({ kAttnKernel,
                          "zaya_attn_decode",
                          { { "q", ResourceAccess::Read },
                            { "k", ResourceAccess::Read },
                            { "v", ResourceAccess::Read },
                            { "mask", ResourceAccess::Read },
                            { "out", ResourceAccess::Write } },
                          { "n_keys", "n_head", "n_kv", "k_row", "k_head", "v_row", "v_head", "scale_bits" },
                          { "n_head" },
                          launch_attn });
    registry.add({ "hip.zaya_attn", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 600, DispatchSource::Common,
                   match_attn });
}

}  // namespace ggml::hrx
