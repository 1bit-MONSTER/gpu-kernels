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

// Prompt FLASH_ATTN_EXT over an f16 K/V cache -> fa_prompt_f16_d128 (kernels/fa_prompt_f16.hip): q f32 [128, n_q, Hq]
// (either stride order, see below), K/V f16 cache views [128, n_kv, Hkv], mask f16 [n_kv, n_q], no ALiBi / softcap /
// sinks, Hq % Hkv == 0, output f32 [128, Hq, n_q]. Any n_q from kMinQ (no 2048-row launch limit), so a 4096-token
// ubatch runs as one dispatch; KV blocks whose mask is -inf for every row of a query tile are skipped.
//
// Fused, priority 88 (below common.flash_attention_f32_f16_gate 100, which takes the gated form, and hip.fa_prompt_q8
// 89, which takes a q8_0 cache); every Fused registration is tried before the Loom SingleOp prompt kernel (wmma 50).
// GGML_HRX_HIP_FA_PROMPT_F16=0 turns it off (as does GGML_HRX_DISABLE_DISPATCH=hip.fa_prompt_f16);
// GGML_HRX_HIP_FA_PROMPT_MIN_Q sets the smallest query batch it takes (default kMinQ).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-abi-check.h"
#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ggml::hrx {
namespace {

constexpr int64_t kHead   = 128;
constexpr int64_t kTileQ  = 128;  // query rows per workgroup (fa_prompt_f16_d128: 8 waves x 16)
constexpr int64_t kThreads = 256;
constexpr int64_t kMinQ   = 32;

int mode() {
    static const int v = [] {
        const char * env = std::getenv("GGML_HRX_HIP_FA_PROMPT_F16");
        return env != nullptr && *env != '\0' ? std::atoi(env) : 1;
    }();
    return v;
}

int64_t min_q() {
    static const int64_t v = [] {
        const char * env = std::getenv("GGML_HRX_HIP_FA_PROMPT_MIN_Q");
        return env != nullptr && *env != '\0' ? static_cast<int64_t>(std::atoll(env)) : kMinQ;
    }();
    return v < 2 ? 2 : v;
}

bool launch_fa_prompt_f16(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n_q = parameters.find("n_q");
    const auto hq  = parameters.find("Hq");
    if (n_q == parameters.end() || hq == parameters.end() || n_q->second <= 0 || hq->second <= 0) {
        return false;
    }
    const int64_t tiles = (n_q->second + kTileQ - 1) / kTileQ;
    if (hq->second * tiles > INT32_MAX) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(hq->second * tiles), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

DispatchBinding view(const Value * v) {
    return { v->storage_root, v->storage_offset, v->byte_count };
}

// Which of nb[1] / nb[2] strides over KV tokens (llama.cpp's cache view: nb[1]; test-backend-ops: nb[2]).
bool kv_token_axis(const Value & kv, int64_t n_kv, int64_t kv_heads, bool & tokens_are_dim1) {
    if (kv.ne[1] == n_kv && kv.ne[2] == kv_heads) {
        tokens_are_dim1 = true;
        return true;
    }
    if (kv.ne[2] == n_kv && kv.ne[1] == kv_heads) {
        tokens_are_dim1 = false;
        return true;
    }
    return false;
}

// Host-side bounds proof for the kernel's loads, all in bytes against the bound view:
//   q:    (n_q-1)*q_row + (Hq-1)*q_head + 128*4  <= q bytes      (the kernel reads row 0 for rows past n_q)
//   k, v: (n_kv-1)*row + (Hkv-1)*head + 128*2    <= bytes        (tokens past n_kv are not read)
//   mask: (n_q-1)*mask_row + n_kv*2              <= mask bytes   (rows past n_q / columns past n_kv not read)
//   out:  n_q*Hq*128*4                           <= out bytes
// 16-byte loads need the k/v/mask view offsets and their row/head strides to be multiples of 16 bytes (q is
// read as scalar floats).
bool fits(size_t end, const Value & value) {
    return end <= value.byte_count;
}

bool match_fa_prompt_f16(const DispatchMatchContext & context, DispatchMatch & match) {
    if (mode() == 0) {
        return false;
    }
    const Graph &     graph = context.graph;
    const GraphNode * node  = context.root_node;
    if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !node_sources_end_at(graph, *node, 4)) {
        return false;
    }
    const FlashAttnExtParams * fp = op_params_as<FlashAttnExtParams>(node->params);
    if (fp == nullptr || fp->max_bias != 0.0f || fp->logit_softcap != 0.0f || !std::isfinite(fp->scale)) {
        return false;
    }
    const Value * q    = node_source(graph, *node, 0);
    const Value * k    = node_source(graph, *node, 1);
    const Value * v    = node_source(graph, *node, 2);
    const Value * mask = node_source(graph, *node, 3);
    const Value * out  = graph.values().find(node->output);
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || out == nullptr) {
        return false;
    }
    if (q->type != GGML_TYPE_F32 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 ||
        mask->type != GGML_TYPE_F16 || out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t Hq = q->ne[2], Hkv = k->ne[2], n_kv = mask->ne[0], n_q = q->ne[1];
    if (q->ne[0] != kHead || k->ne[0] != kHead || v->ne[0] != kHead) {
        return false;
    }
    if (q->ne[3] != 1 || k->ne[3] != 1 || v->ne[3] != 1 || v->ne[2] != Hkv || Hkv < 1 || Hq % Hkv != 0 || Hq > 256) {
        return false;
    }
    if (n_q < min_q() || n_q > (int64_t{ 1 } << 20) || n_kv < 1 || n_kv > (int64_t{ 1 } << 22)) {
        return false;
    }
    if (mask->ne[1] != n_q || mask->ne[2] != 1 || mask->ne[3] != 1) {
        return false;
    }
    if (out->ne[0] != kHead || out->ne[1] != Hq || out->ne[2] != n_q || out->ne[3] != 1 || !out->contiguous ||
        out->alias_source.value >= 0) {
        return false;
    }
    // q: token stride nb[1], head stride nb[2] (llama.cpp permutes q to [D, n_q, Hq]; test-backend-ops builds it
    // contiguous with the same dims), one head row of contiguous floats
    if (q->nb[0] != sizeof(float) || q->nb[1] % sizeof(float) != 0 || q->nb[2] % sizeof(float) != 0) {
        return false;
    }
    if (!fits(static_cast<size_t>(n_q - 1) * q->nb[1] + static_cast<size_t>(Hq - 1) * q->nb[2] + kHead * sizeof(float),
              *q)) {
        return false;
    }
    bool k_dim1 = true, v_dim1 = true;
    if (!kv_token_axis(*k, n_kv, Hkv, k_dim1) || !kv_token_axis(*v, n_kv, Hkv, v_dim1)) {
        return false;
    }
    const size_t k_row = k_dim1 ? k->nb[1] : k->nb[2], k_head = k_dim1 ? k->nb[2] : k->nb[1];
    const size_t v_row = v_dim1 ? v->nb[1] : v->nb[2], v_head = v_dim1 ? v->nb[2] : v->nb[1];
    if (k->nb[0] != sizeof(uint16_t) || v->nb[0] != sizeof(uint16_t) || mask->nb[0] != sizeof(uint16_t)) {
        return false;
    }
    if (k_row % 16 != 0 || k_head % 16 != 0 || v_row % 16 != 0 || v_head % 16 != 0 || mask->nb[1] % 16 != 0 ||
        k->storage_offset % 16 != 0 || v->storage_offset % 16 != 0 || mask->storage_offset % 16 != 0) {
        return false;
    }
    if (!fits(static_cast<size_t>(n_kv - 1) * k_row + static_cast<size_t>(Hkv - 1) * k_head + kHead * 2, *k) ||
        !fits(static_cast<size_t>(n_kv - 1) * v_row + static_cast<size_t>(Hkv - 1) * v_head + kHead * 2, *v) ||
        !fits(static_cast<size_t>(n_q - 1) * mask->nb[1] + static_cast<size_t>(n_kv) * 2, *mask) ||
        !fits(static_cast<size_t>(n_q) * static_cast<size_t>(Hq) * kHead * sizeof(float), *out)) {
        return false;
    }
    // every launch parameter travels as a uint32 (element strides)
    const size_t limits[] = { q->nb[1] / 4, q->nb[2] / 4, k_row / 2, k_head / 2, v_row / 2, v_head / 2, mask->nb[1] / 2 };
    for (size_t s : limits) {
        if (s > UINT32_MAX) {
            return false;
        }
    }
    uint32_t scale_bits;
    std::memcpy(&scale_bits, &fp->scale, sizeof(scale_bits));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("fa_prompt_f16_d128"));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("n_kv", n_kv);
    ip.emplace("n_q", n_q);
    ip.emplace("Hq", Hq);
    ip.emplace("Hkv", Hkv);
    ip.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    ip.emplace("q_row_stride", static_cast<int64_t>(q->nb[1] / 4));
    ip.emplace("q_head_stride", static_cast<int64_t>(q->nb[2] / 4));
    ip.emplace("k_row_stride", static_cast<int64_t>(k_row / 2));
    ip.emplace("k_head_stride", static_cast<int64_t>(k_head / 2));
    ip.emplace("v_row_stride", static_cast<int64_t>(v_row / 2));
    ip.emplace("v_head_stride", static_cast<int64_t>(v_head / 2));
    ip.emplace("mask_row_stride", static_cast<int64_t>(mask->nb[1] / 2));
    dispatch.bindings.push_back(view(q));
    dispatch.bindings.push_back(view(k));
    dispatch.bindings.push_back(view(v));
    dispatch.bindings.push_back(view(mask));
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    if (const GraphNode * layout = find_single_layout_alias_consumer(graph, out->id)) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, layout, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_fa_prompt_f16_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("fa_prompt_f16")) {
        return;
    }
    register_checked_hip_kernel({ "fa_prompt_f16_d128",
                                  "fa_prompt_f16",
                                  { { "q", ResourceAccess::Read },
                                    { "k", ResourceAccess::Read },
                                    { "v", ResourceAccess::Read },
                                    { "mask", ResourceAccess::Read },
                                    { "out", ResourceAccess::Write } },
                                  { "n_kv", "n_q", "Hq", "Hkv", "scale_bits", "q_row_stride", "q_head_stride",
                                    "k_row_stride", "k_head_stride", "v_row_stride", "v_head_stride",
                                    "mask_row_stride" },
                                  { "n_q", "Hq" },
                                  launch_fa_prompt_f16 });
    registry.add({ "hip.fa_prompt_f16", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 88, DispatchSource::Common,
                   match_fa_prompt_f16 });
    registry.add({ "hip.fa_prompt_f16.standalone", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::SingleOp, 88,
                   DispatchSource::Common, match_fa_prompt_f16 });
}

}  // namespace ggml::hrx
