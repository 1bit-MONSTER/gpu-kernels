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

// One-token FLASH_ATTN_EXT with n_kv >= 1024 -> fa_decode_d128_v2u4 (kernels/fa_decode.hip): q f32 [128, 1, Hq], K/V f16
// cache views [128, n_kv, Hkv] (token stride Hkv*128), mask f16 [n_kv, 1], no ALiBi / softcap / sinks,
// G = Hq / Hkv <= 8, Hkv > 4 or G = 8 (other shapes with fewer KV heads stay on the Loom decode split), output f32 [128, Hq, 1]. Publishes the block_q8_1_x4 copy of the output as its
// Q8_1 alternate (the attention output projection reads it), as the Loom decode-split kernel does.
//
// Fused, priority 90 (below common.flash_attention_f32_f16_gate 100, which takes the gated form);
// every Fused registration is tried before the Loom SingleOp ones (decode split 75, wmma 50).
// GGML_HRX_DISABLE_DISPATCH=hip.fa_decode turns it off; GGML_HRX_HIP_FA_MIN_KV sets the threshold; GGML_HRX_HIP_FA_CHUNK=<32|64|128|256> fixes the
// KV chunk per workgroup.
//
// G = 8 (any Hkv, e.g. Qwen3-Coder-30B-A3B: 32 query / 4 KV heads) -> fa_decode_gqa_g8_u2 (kernels/fa_decode_gqa.hip,
// 128 threads, q in registers). fa-decode-bench Hq 32 Hkv 4: n_kv 30720 297 us (212 GB/s of K+V) vs fa_decode_d128 541 us and
// the Loom decode split 1205 us in-model; n_kv 4096 45 vs 93 us; n_kv 1024 18 vs 36 us. GGML_HRX_HIP_FA_GQA=0 keeps G = 8 on the
// previous routing (Loom decode split for Hkv <= 4); =2 sends G = 8 to fa_decode_d128_v2u4 (accuracy reference).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kD = 128;


bool launch_fa(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto hkv = parameters.find("Hkv");
    const auto s   = parameters.find("S");
    if (hkv == parameters.end() || s == parameters.end() || hkv->second <= 0 || s->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(hkv->second * s->second), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

const Value * value_of(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

// The kernel walks (n_kv-1) token strides plus (kv_heads-1) head strides and reads one head row: that has to
// fit inside the cache view it was given, or the load faults on a page the process does not own.
bool kv_extent_fits(const Value & kv, int64_t n_kv, int64_t kv_heads, int64_t token_bytes, int64_t head_bytes,
                    int64_t head_row_bytes) {
    const size_t end = static_cast<size_t>(n_kv - 1) * static_cast<size_t>(token_bytes) +
                       static_cast<size_t>(kv_heads - 1) * static_cast<size_t>(head_bytes) +
                       static_cast<size_t>(head_row_bytes);
    return end <= kv.byte_count;
}


// Which of nb[1] and nb[2] strides over KV tokens: llama.cpp's cache view is built [head, n_kv, Hkv] by a
// permute (nb[1] over tokens) while test-backend-ops' tensors are [head, n_kv, Hkv] laid out token-major
// inside a head (nb[2] over tokens). Match by dimension size rather than assuming an order: reading the
// strides swapped gives attention over the wrong cache cells and a garbage answer.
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

// Below this KV length the Loom decode-split kernel is as fast or faster for an f16 cache (in-model
// profile, Qwen3-0.6B, n_kv 256: Loom 12.2 us, fa_decode_d128 12.5 us); from it the HIP kernel takes over.
// A q8_0 cache has no such fallback: below the threshold the node went to the scalar prompt kernel, which
// measured 27% slower at depth 512 (Qwen3-4B q8_0 54.9 vs 75.3 tok/s f16), so q8_0 uses its own floor.
int64_t min_kv_q8() {
    static const int64_t v = [] {
        const char * env = std::getenv("GGML_HRX_HIP_FA_MIN_KV_Q8");
        return env != nullptr ? static_cast<int64_t>(std::atoll(env)) : static_cast<int64_t>(1);
    }();
    return v;
}

int64_t min_kv() {
    static const int64_t v = [] {
        const char * env = std::getenv("GGML_HRX_HIP_FA_MIN_KV");
        return env != nullptr ? static_cast<int64_t>(std::atoll(env)) : static_cast<int64_t>(1024);
    }();
    return v;
}

bool launch_fa_gqa(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    if (!launch_fa(parameters, geometry)) {
        return false;
    }
    geometry.workgroup_size = { 128, 1, 1 };
    return true;
}

// Prompt path: one workgroup per (query head, tile of 32 query tokens).
constexpr int64_t kPromptTQ = 32;

static bool launch_fa_prompt_tiled(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry,
                                   int64_t tile, uint32_t threads) {
    const auto n_q = parameters.find("n_q");
    const auto hq  = parameters.find("Hq");
    if (n_q == parameters.end() || hq == parameters.end() || n_q->second <= 0 || hq->second <= 0 || tile <= 0) {
        return false;
    }
    const int64_t tiles = (n_q->second + tile - 1) / tile;
    geometry.workgroup_count = { static_cast<uint32_t>(hq->second * tiles), 1, 1 };
    geometry.workgroup_size  = { threads, 1, 1 };
    return true;
}

// head 64 and 128 use 32 query tokens per workgroup, head 256 only 8 (its LDS rows are twice as wide) with
// 128 threads, matching each kernel s __launch_bounds__.
static bool launch_fa_prompt(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_fa_prompt_tiled(parameters, geometry, kPromptTQ, 256);
}

// The WMMA q8 prompt body (kernels/fa_prompt_q8_wmma.inc) keeps the f16 prompt kernel's 8 waves = 128 query rows per
// workgroup with 256 threads. It is NOT the scalar body's 32/256 tiling: with the old tile the grid is 4x too wide, the
// body's inverted tile index (tiles - 1 - blockIdx.x/Hq) underflows for the extra workgroups and they index well past the
// quantised cache and the output. That mismatch is what the 2026-11-05T09:35 reset ran into.
[[maybe_unused]] static bool launch_fa_prompt_wide(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_fa_prompt_tiled(parameters, geometry, 128, 256);
}

static bool launch_fa_prompt_small(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_fa_prompt_tiled(parameters, geometry, 8, 128);
}

// MLA keeps 256 threads: its query rows are 576 wide, so the tile is small but each row is long.
static bool launch_fa_prompt_mla(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_fa_prompt_tiled(parameters, geometry, 8, 256);
}

// GGML_HRX_HIP_FA_GQA: unset or 1 = G = 8 -> fa_decode_gqa_g8_u2; 0 = previous routing; 2 = G = 8 -> fa_decode_d128_v2u4
// (the f32 reference kernel, for A/B accuracy checks).
int gqa_mode() {
    static const int v = [] {
        const char * env  = std::getenv("GGML_HRX_HIP_FA_GQA");
        const int    mode = env != nullptr ? std::atoi(env) : 1;
        return mode == 1 && !hip_code_object_embedded("fa_decode_gqa") ? 0 : mode;
    }();
    return v;
}

// fa-decode-bench, fa_decode_gqa_g8_u2, Hq 32 Hkv 4: n_kv 1024 C 64 18.2 us (128: 18.8); 4096 C 128 45.1 (64: 47.1, 256: 47.1);
// 16384 C 256 162.7 (512: 160.2); 30720 C 256 299.3 (512: 297.3, 128: 307.9). Scores tile [C][8] f32 must fit 16 KB: C <= 512.
int64_t gqa_chunk_for(int64_t n_kv) {
    if (const char * env = std::getenv("GGML_HRX_HIP_FA_CHUNK")) {
        const int64_t c = std::atoi(env);
        if (c == 64 || c == 128 || c == 256 || c == 512) {
            return c;
        }
    }
    return n_kv <= 1024 ? 64 : n_kv <= 4096 ? 128 : 256;
}

int64_t chunk_for(int64_t n_kv, int64_t hkv) {
    if (const char * env = std::getenv("GGML_HRX_HIP_FA_CHUNK")) {
        const int64_t c = std::atoi(env);
        if (c == 32 || c == 64 || c == 128 || c == 256) {
            return c;
        }
    }
    (void) hkv;
    // tools/fa-decode-bench, fa_decode_d128_v2u4 (Hq 16/32, Hkv 8): 64 fastest at n_kv 256, 128 at 4096
    return n_kv <= 512 ? 64 : 128;
}

DispatchBinding view(const Value * v) {
    return { v->storage_root, v->storage_offset, v->byte_count };
}

bool match_fa_decode(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * node  = context.root_node;
    // q, k, v and the mask in src[0..3], no sinks (src[4]): node->inputs drops null sources (hip-node-sources.h)
    if (!graph.has_index() || node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT ||
        !node_sources_end_at(graph, *node, 4)) {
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
    const Value * out  = value_of(graph, node->output);
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || out == nullptr || q->type != GGML_TYPE_F32 ||
        !((k->type == GGML_TYPE_F16 && v->type == GGML_TYPE_F16) ||
          (k->type == GGML_TYPE_Q8_0 && (v->type == GGML_TYPE_Q8_0 || v->type == GGML_TYPE_F16))) ||
        mask->type != GGML_TYPE_F16 || out->type != GGML_TYPE_F32) {
        return false;
    }
    const bool kv_q8 = k->type == GGML_TYPE_Q8_0;
    // V may stay f16 when only K is quantized (-ctk q8_0 alone, census gap 9)
    const bool v_q8 = v->type == GGML_TYPE_Q8_0;
    const int64_t Hq = q->ne[2], Hkv = k->ne[2], n_kv = mask->ne[0];
    if (q->ne[0] != kD || q->ne[1] != 1 || q->ne[3] != 1 || k->ne[0] != kD || v->ne[0] != kD || k->ne[3] != 1 ||
        v->ne[3] != 1 || v->ne[2] != Hkv || Hkv < 1 || Hq % Hkv != 0 || Hq / Hkv > 8 || Hq > 256 || n_kv < 1 ||
        k->ne[1] < n_kv || v->ne[1] < n_kv || mask->ne[1] < 1 || mask->ne[2] != 1 || mask->ne[3] != 1 ||
        out->ne[0] != kD || out->ne[1] != Hq || out->ne[2] != 1 || out->ne[3] != 1 || n_kv > (1 << 22)) {
        return false;
    }
    // layouts: q head h at h*128 floats; K/V token stride Hkv*128 halves, head stride 128; mask row
    // contiguous; out contiguous
    if (q->nb[0] != 4 || q->nb[2] != kD * 4 || mask->nb[0] != 2 || !out->contiguous ||
        out->alias_source.value >= 0) {
        return false;
    }
    if (kv_q8) {
        // q8_0 caches are 34-byte blocks of 32 elements: head and token strides are block-aligned
        const size_t head_bytes = static_cast<size_t>(kD / 32) * 34u;
        if ((k->nb[1] % 34u) != 0 || k->nb[2] != head_bytes || k->nb[1] != static_cast<size_t>(Hkv) * head_bytes) {
            return false;
        }
        if (v_q8) {
            if ((v->nb[1] % 34u) != 0 || v->nb[2] != head_bytes ||
                v->nb[1] != static_cast<size_t>(Hkv) * head_bytes) {
                return false;
            }
        } else if (v->nb[0] != 2 || v->nb[2] != static_cast<size_t>(kD) * 2u ||
                   v->nb[1] != static_cast<size_t>(Hkv * kD) * 2u) {
            return false;
        }
    } else if (k->nb[0] != 2 || k->nb[2] != kD * 2 || k->nb[1] != static_cast<size_t>(Hkv * kD * 2) ||
               v->nb[0] != 2 || v->nb[2] != kD * 2 || v->nb[1] != static_cast<size_t>(Hkv * kD * 2)) {
        return false;
    }
    if (n_kv < (kv_q8 ? min_kv_q8() : min_kv())) {
        return false;
    }
    const int  mode = (!kv_q8 && Hq / Hkv == 8) ? gqa_mode() : 0;
    const bool gqa8 = mode == 1;
    // <= 4 KV heads (ZAYA1: 8 query / 2 KV heads): the Loom decode split measured faster above 1024
    // cells (ZAYA1-8B tg64 -d 2048: 138 vs 132 t/s; -d 4096: 123 vs 116), so leave those to it.
    if (Hkv <= 4 && mode == 0) {
        return false;
    }
    const int64_t C = gqa8 ? gqa_chunk_for(n_kv) : chunk_for(n_kv, Hkv);
    const int64_t S = (n_kv + C - 1) / C;

    const auto next_value = [&]() {
        return ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                       static_cast<int32_t>(match.completion_counter_requests.size()));
    };
    const size_t  q8_bytes = ggml_row_size(GGML_TYPE_Q8_1, Hq * kD);
    const ValueId q8       = next_value();
    Status        status;
    if (!match.metadata.append_alternate_value({ out->id, q8, GGML_TYPE_Q8_1, q8_bytes, "hip.fa_decode.q8_1_x4" },
                                               status)) {
        match.status.append(status);
        return false;
    }
    match.transients.push_back({ q8, "hip.fa_decode.q8_1_x4", q8_bytes, 256 });
    const size_t  ml_bytes = static_cast<size_t>(Hq * S * 2) * sizeof(float);
    const ValueId ml       = next_value();
    match.transients.push_back({ ml, "hip.fa_decode.partial_ml", ml_bytes, 256 });
    const size_t  po_bytes = static_cast<size_t>(Hq * S * kD) * sizeof(float);
    const ValueId po       = next_value();
    match.transients.push_back({ po, "hip.fa_decode.partial_o", po_bytes, 256 });
    const ValueId counters = next_value();
    match.completion_counter_requests.push_back(
        { counters, "hip.fa_decode.completion_counters", static_cast<uint32_t>(Hkv) });

    match.covered_nodes.push_back(context.root_index);
    if (const GraphNode * layout = find_single_layout_alias_consumer(graph, out->id)) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, layout, match.covered_nodes)) {
            return false;
        }
    }
    uint32_t scale_bits;
    std::memcpy(&scale_bits, &fp->scale, 4);
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(
        hip_kernel_ref(kv_q8 ? "fa_decode_q8_d128" : (gqa8 ? "fa_decode_gqa_g8_u2" : "fa_decode_d128_v2u4")));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("n_kv", n_kv);
    ip.emplace("Hq", Hq);
    ip.emplace("Hkv", Hkv);
    ip.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    bool k_tokens_dim1 = true, v_tokens_dim1 = true;
    if (!kv_token_axis(*k, n_kv, Hkv, k_tokens_dim1) || !kv_token_axis(*v, n_kv, Hkv, v_tokens_dim1)) {
        return false;
    }
    const size_t k_tok = k_tokens_dim1 ? k->nb[1] : k->nb[2];
    const size_t v_tok = v_tokens_dim1 ? v->nb[1] : v->nb[2];
    if (kv_q8) {
        const size_t k_head = k_tokens_dim1 ? k->nb[2] : k->nb[1];
        const size_t v_head = v_tokens_dim1 ? v->nb[2] : v->nb[1];
        const int64_t head_row_bytes = static_cast<int64_t>(kD / 32) * 34;
        const int64_t v_row_bytes    = v_q8 ? head_row_bytes : static_cast<int64_t>(kD) * 2;
        if (!kv_extent_fits(*k, n_kv, Hkv, static_cast<int64_t>(k_tok), static_cast<int64_t>(k_head), head_row_bytes) ||
            !kv_extent_fits(*v, n_kv, Hkv, static_cast<int64_t>(v_tok), static_cast<int64_t>(v_head), v_row_bytes)) {
            return false;
        }
    }
    ip.emplace("k_row_stride", static_cast<int64_t>(kv_q8 ? k_tok / 34 * 32 : k_tok / 2));
    ip.emplace("v_row_stride", static_cast<int64_t>(v_q8 ? v_tok / 34 * 32 : v_tok / 2));
    if (kv_q8) {
        // only fa_decode_q8_d128 takes v_f16; the f16 kernels (fa_decode_d128_v2u4, fa_decode_gqa_g8_u2) do not
        ip.emplace("v_f16", static_cast<int64_t>(v_q8 ? 0 : 1));
    }
    ip.emplace("C", C);
    ip.emplace("S", S);
    dispatch.bindings.push_back(view(q));
    dispatch.bindings.push_back(view(k));
    dispatch.bindings.push_back(view(v));
    dispatch.bindings.push_back(view(mask));
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    dispatch.bindings.push_back({ q8, 0, q8_bytes });
    dispatch.bindings.push_back({ ml, 0, ml_bytes });
    dispatch.bindings.push_back({ po, 0, po_bytes });
    dispatch.bindings.push_back({ counters, 0, static_cast<size_t>(Hkv) * sizeof(uint32_t) });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// Prompt path (kernels/fa_prompt_q8.hip): FLASH_ATTN_EXT over more than one query token with a q8_0 K/V
// cache. head 128, any head count and GQA ratio, f16 mask [n_kv, n_q], no ALiBi / softcap / sinks. Also
// takes n_q = 1 when hip.fa_decode declined the node (few KV heads or a KV cache shorter than its
// threshold). GGML_HRX_DISABLE_DISPATCH=hip.fa_prompt_q8 turns it off.
// engine#679 item 3b: fa_prompt_q8w is fa_prompt_f16's body over a q8_0 tile, so it launches with THAT kernel's
// geometry -- 128 query rows per workgroup (8 waves x 16) and 256 threads -- not the scalar q8 kernel's 32/256.
// Defined here rather than reusing dispatch-hip-fa-prompt-f16.cpp's, which sits in an anonymous namespace.
bool launch_fa_prompt_q8w(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n_q = parameters.find("n_q");
    const auto hq  = parameters.find("Hq");
    if (n_q == parameters.end() || hq == parameters.end() || n_q->second <= 0 || hq->second <= 0) {
        return false;
    }
    constexpr int64_t kTileQ = 128, kThreads = 256;
    const int64_t     tiles   = (n_q->second + kTileQ - 1) / kTileQ;
    if (hq->second * tiles > static_cast<int64_t>(UINT32_MAX)) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(hq->second * tiles), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

static bool match_fa_prompt_q8_impl(const DispatchMatchContext & context, DispatchMatch & match, bool q8w) {
    const Graph &     graph = context.graph;
    const GraphNode * node  = context.root_node;
    // q, k, v and the mask in src[0..3], no sinks (src[4]): node->inputs drops null sources (hip-node-sources.h)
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
    const Value * out  = value_of(graph, node->output);
    if (q == nullptr || k == nullptr || v == nullptr || mask == nullptr || out == nullptr) { return false; }  // null
    if (q->type != GGML_TYPE_F32) { return false; }           // q-ne0
    if (k->type != GGML_TYPE_Q8_0) { return false; }          // k-type
    // V may stay f16 when only K is quantized (-ctk q8_0 alone, census gap 9)
    const bool v_q8 = v->type == GGML_TYPE_Q8_0;
    if (v->type != GGML_TYPE_Q8_0 && v->type != GGML_TYPE_F16) { return false; }  // v-type
    if (mask->type != GGML_TYPE_F16) { return false; }        // mask-type
    if (out->type != GGML_TYPE_F32) { return false; }         // out-type
    const int64_t Hq = q->ne[2], Hkv = k->ne[2], n_kv = mask->ne[0], n_q = q->ne[1];
    // head 128 is the Qwen/Llama family, 64 is LFM2, 256 is Qwen3.8-27B's full-attention layers; the kernel
    // is instantiated once per head size, with tiles small enough for the 64 KB LDS budget.
    const int64_t head_size = q->ne[0];
    // 576 is MLA: the query/key are 512 latent + 64 rope wide, the value and the output only the 512 latent
    if (head_size != 64 && head_size != kD && head_size != 256 && head_size != 576) { return false; }  // head-size
    const int64_t value_size = v->ne[0];
    if (head_size == 576 ? value_size != 512 : value_size != head_size) { return false; }  // v-head-size
    if (q->ne[3] != 1) { return false; }                      // q-seq
    if (k->ne[0] != head_size) { return false; }              // k-head-size
    if (k->ne[3] != 1) { return false; }                      // k-seq
    if (v->ne[3] != 1) { return false; }                       // v-seq
    if (v->ne[2] != Hkv) { return false; }                    // v-kv-heads
    if (Hkv < 1) { return false; }                            // kv-heads
    if (Hq % Hkv != 0) { return false; }                      // gqa-ratio
    if (Hq > 256) { return false; }                           // query-heads
    if (n_kv < 1) { return false; }                           // n-kv
    if (n_q < 1) { return false; }                            // n-q
    if (k->ne[1] < n_kv) { return false; }                    // k-tokens
    if (v->ne[1] < n_kv) { return false; }                    // v-tokens
    if (mask->ne[1] != n_q) { return false; }                 // mask-tokens
    if (mask->ne[2] != 1) { return false; }                   // mask-heads
    if (mask->ne[3] != 1) { return false; }                   // mask-seq
    if (out->ne[0] != value_size) { return false; }           // out-head-size
    if (out->ne[1] != Hq) { return false; }                   // out-heads
    if (out->ne[2] != n_q) { return false; }                  // out-tokens
    if (out->ne[3] != 1) { return false; }                    // out-seq
    if (n_kv > (1 << 22)) { return false; }                   // n-kv-cap
    // q is head-major whichever way ggml hands it over: llama.cpp's FA q is a permute to [D,Hq,n_q] (head stride
    // nb[1], token stride nb[2]), test-backend-ops builds a contiguous [D,n_q,Hq] (the other way round). In both
    // consecutive tokens inside one head are kD floats apart, so the head stride is the larger of the two and the
    // smaller must be exactly one head row. n_q == 1 makes them equal and either reading is right.
    // ggml_flash_attn_ext builds its result as [v->ne[0], q->ne[2], q->ne[1]], so dim1 of the query is the
    // query tokens and dim2 the query heads, whichever way the caller stored them (llama.cpp permutes q to
    // [D, n_q, Hq]; test-backend-ops builds a contiguous tensor with the same dims).
    const size_t q_row_bytes  = q->nb[1];   // query tokens
    const size_t q_head_bytes = q->nb[2];   // query heads
    if (q->nb[0] != sizeof(float)) { return false; }                                        // q-row
    if (q_row_bytes % sizeof(float) != 0 || q_head_bytes % sizeof(float) != 0) { return false; }  // q-stride-align
    if (static_cast<size_t>(n_q - 1) * q_row_bytes + static_cast<size_t>(Hq - 1) * q_head_bytes +
            static_cast<size_t>(head_size) * sizeof(float) > q->byte_count) { return false; }  // q-extent
    if (mask->nb[0] != sizeof(uint16_t)) { return false; }                                  // mask-row
    if (!out->contiguous) { return false; }                                                 // out-contiguous
    if (out->alias_source.value >= 0) { return false; }                                     // out-alias
    if (k->nb[0] != 34) { return false; }                                                   // k-block-bytes
    if (k->nb[1] % 34 != 0 || k->nb[2] % 34 != 0) { return false; }                         // k-stride-blocks
    if (v_q8) {
        if (v->nb[0] != 34 || v->nb[1] % 34 != 0 || v->nb[2] % 34 != 0) { return false; }    // v-stride-blocks
    } else if (v->nb[0] != sizeof(uint16_t)) { return false; }                               // v-f16-row
    uint32_t scale_bits;
    std::memcpy(&scale_bits, &fp->scale, 4);
    Dispatch dispatch;
    // engine#679 item 3b: the scalar q8 kernel does the QK dot product with fmaf; fa_prompt_q8w runs the WMMA
    // body over the same q8_0 blocks, dequantised into the f16 LDS tile it already stages. head 128 only --
    // the other head sizes keep their scalar kernels.
    const char * prompt_kernel = q8w && head_size == kD ? "fa_prompt_q8w_d128"
                                 : head_size == 576   ? "fa_prompt_q8_mla"
                                 : head_size == 256 ? "fa_prompt_q8_d256"
                                 : head_size == kD  ? "fa_prompt_q8_d128"
                                                    : "fa_prompt_q8_d64";
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(prompt_kernel));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("n_kv", n_kv);
    ip.emplace("n_q", n_q);
    ip.emplace("Hq", Hq);
    ip.emplace("Hkv", Hkv);
    ip.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    ip.emplace("q_row_stride", static_cast<int64_t>(q_row_bytes / sizeof(float)));
    ip.emplace("q_head_stride", static_cast<int64_t>(q_head_bytes / sizeof(float)));
    bool k_tokens_dim1 = true, v_tokens_dim1 = true;
    if (!kv_token_axis(*k, n_kv, Hkv, k_tokens_dim1) || !kv_token_axis(*v, n_kv, Hkv, v_tokens_dim1)) {
        return false;
    }
    const int64_t k_tok_bytes = static_cast<int64_t>(k_tokens_dim1 ? k->nb[1] : k->nb[2]);
    const int64_t k_head_bytes = static_cast<int64_t>(k_tokens_dim1 ? k->nb[2] : k->nb[1]);
    const int64_t v_tok_bytes = static_cast<int64_t>(v_tokens_dim1 ? v->nb[1] : v->nb[2]);
    const int64_t v_head_bytes = static_cast<int64_t>(v_tokens_dim1 ? v->nb[2] : v->nb[1]);
    const int64_t k_row_bytes = static_cast<int64_t>(head_size / 32) * 34;
    const int64_t v_row_bytes = v_q8 ? static_cast<int64_t>(value_size / 32) * 34
                                     : static_cast<int64_t>(value_size) * 2;
    if (!kv_extent_fits(*k, n_kv, Hkv, k_tok_bytes, k_head_bytes, k_row_bytes) ||
        !kv_extent_fits(*v, n_kv, Hkv, v_tok_bytes, v_head_bytes, v_row_bytes)) {
        return false;
    }
    ip.emplace("k_row_blocks", static_cast<int64_t>((k_tokens_dim1 ? k->nb[1] : k->nb[2]) / 34));
    ip.emplace("k_head_blocks", static_cast<int64_t>((k_tokens_dim1 ? k->nb[2] : k->nb[1]) / 34));
    // q8_0 V: block counts; f16 V: element strides (the body branches on v_f16)
    ip.emplace("v_row_blocks", static_cast<int64_t>(v_q8 ? (v_tokens_dim1 ? v->nb[1] : v->nb[2]) / 34
                                                        : (v_tokens_dim1 ? v->nb[1] : v->nb[2]) / sizeof(uint16_t)));
    ip.emplace("v_head_blocks", static_cast<int64_t>(v_q8 ? (v_tokens_dim1 ? v->nb[2] : v->nb[1]) / 34
                                                         : (v_tokens_dim1 ? v->nb[2] : v->nb[1]) / sizeof(uint16_t)));
    ip.emplace("mask_row_stride", static_cast<int64_t>(mask->nb[1] / sizeof(uint16_t)));
    ip.emplace("v_f16", static_cast<int64_t>(v_q8 ? 0 : 1));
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

bool match_fa_prompt_q8(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_fa_prompt_q8_impl(context, match, /*q8w=*/false);
}

[[maybe_unused]] bool match_fa_prompt_q8w(const DispatchMatchContext & context, DispatchMatch & match) {
    const Value * k = context.root_node == nullptr ? nullptr : node_source(context.graph, *context.root_node, 1);
    if (k == nullptr || k->ne[0] != kD) { return false; }
    return match_fa_prompt_q8_impl(context, match, /*q8w=*/true);
}

}  // namespace


void register_hip_fa_decode_dispatch(DispatchRegistryBuilder & registry) {
    const bool fa_decode = hip_code_object_embedded("fa_decode");
    if (fa_decode) {
        register_checked_hip_kernel({
            "fa_decode_d128_v2u4",
        "fa_decode",
        { { "q", ResourceAccess::Read },
          { "k", ResourceAccess::Read },
          { "v", ResourceAccess::Read },
          { "mask", ResourceAccess::Read },
          { "out", ResourceAccess::Write },
          { "q8_output", ResourceAccess::Write },
          { "partial_ml", ResourceAccess::ReadWrite },
          { "partial_o", ResourceAccess::ReadWrite },
          { "counters", ResourceAccess::ReadWrite } },
        { "n_kv", "Hq", "Hkv", "scale_bits", "k_row_stride", "v_row_stride", "C", "S" },
        { "Hkv", "S" },
        launch_fa,
        });
    }
    if (fa_decode && hip_code_object_embedded("fa_decode_gqa")) {
        register_checked_hip_kernel({
            "fa_decode_gqa_g8_u2",
            "fa_decode_gqa",
            { { "q", ResourceAccess::Read },
              { "k", ResourceAccess::Read },
              { "v", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "out", ResourceAccess::Write },
              { "q8_output", ResourceAccess::Write },
              { "partial_ml", ResourceAccess::ReadWrite },
              { "partial_o", ResourceAccess::ReadWrite },
              { "counters", ResourceAccess::ReadWrite } },
            { "n_kv", "Hq", "Hkv", "scale_bits", "k_row_stride", "v_row_stride", "C", "S" },
            { "Hkv", "S" },
            launch_fa_gqa,
        });
    }
    if (hip_code_object_embedded("fa_decode_q8")) {
        register_checked_hip_kernel({
            "fa_decode_q8_d128",   // block-wise q8_0 loads; fa_decode_q8_d128_v2u4 is the f16 v2 body
            "fa_decode_q8",
            { { "q", ResourceAccess::Read },
              { "k", ResourceAccess::Read },
              { "v", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "out", ResourceAccess::Write },
              { "q8_output", ResourceAccess::Write },
              { "partial_ml", ResourceAccess::ReadWrite },
              { "partial_o", ResourceAccess::ReadWrite },
              { "counters", ResourceAccess::ReadWrite } },
            { "n_kv", "Hq", "Hkv", "scale_bits", "k_row_stride", "v_row_stride", "C", "S", "v_f16" },
            { "Hkv", "S" },
            launch_fa,
        });
    }
    if (fa_decode) {
        registry.add({ "hip.fa_decode", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 90, DispatchSource::Common,
                       match_fa_decode });
    }

    if (hip_code_object_embedded("fa_prompt_q8")) {
        register_checked_hip_kernel({
            "fa_prompt_q8_d64",
            "fa_prompt_q8",
            { { "q", ResourceAccess::Read },
              { "k", ResourceAccess::Read },
              { "v", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "out", ResourceAccess::Write } },
            { "n_kv", "n_q", "Hq", "Hkv", "scale_bits", "q_row_stride", "q_head_stride", "k_row_blocks", "k_head_blocks",
              "v_row_blocks", "v_head_blocks", "mask_row_stride", "v_f16" },
            { "n_q", "Hq" },
            launch_fa_prompt,
        });
        register_checked_hip_kernel({
            "fa_prompt_q8_mla",
            "fa_prompt_q8",
            { { "q", ResourceAccess::Read },
              { "k", ResourceAccess::Read },
              { "v", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "out", ResourceAccess::Write } },
            { "n_kv", "n_q", "Hq", "Hkv", "scale_bits", "q_row_stride", "q_head_stride", "k_row_blocks", "k_head_blocks",
              "v_row_blocks", "v_head_blocks", "mask_row_stride", "v_f16" },
            { "n_q", "Hq" },
            launch_fa_prompt_mla,
        });
        register_checked_hip_kernel({
            "fa_prompt_q8_d256",
            "fa_prompt_q8",
            { { "q", ResourceAccess::Read },
              { "k", ResourceAccess::Read },
              { "v", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "out", ResourceAccess::Write } },
            { "n_kv", "n_q", "Hq", "Hkv", "scale_bits", "q_row_stride", "q_head_stride", "k_row_blocks", "k_head_blocks",
              "v_row_blocks", "v_head_blocks", "mask_row_stride", "v_f16" },
            { "n_q", "Hq" },
            launch_fa_prompt_small,
        });
        register_checked_hip_kernel({
            "fa_prompt_q8_d128",
            "fa_prompt_q8",
            { { "q", ResourceAccess::Read },
              { "k", ResourceAccess::Read },
              { "v", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "out", ResourceAccess::Write } },
            { "n_kv", "n_q", "Hq", "Hkv", "scale_bits", "q_row_stride", "q_head_stride", "k_row_blocks", "k_head_blocks",
              "v_row_blocks", "v_head_blocks", "mask_row_stride", "v_f16" },
            { "n_q", "Hq" },
            launch_fa_prompt,        // scalar body (32 query rows per workgroup) again, engine#2502
        });
        // engine#679 item 3b. Registering the kernel is what makes the plan resolvable: a dispatch naming an id
        // with no definition here is rejected as "kernel not resolvable" before it ever reaches the loader.
        if (hip_code_object_embedded("fa_prompt_q8w")) {
            register_checked_hip_kernel({ "fa_prompt_q8w_d128",
                                          "fa_prompt_q8w",
                                          { { "q", ResourceAccess::Read },
                                            { "k", ResourceAccess::Read },
                                            { "v", ResourceAccess::Read },
                                            { "mask", ResourceAccess::Read },
                                            { "out", ResourceAccess::Write } },
                                          { "n_kv", "n_q", "Hq", "Hkv", "scale_bits", "q_row_stride", "q_head_stride",
                                            "k_row_blocks", "k_head_blocks", "v_row_blocks", "v_head_blocks",
                                            "mask_row_stride", "v_f16" },
                                          { "n_q", "Hq" },
                                          launch_fa_prompt_q8w });
        }
        // engine#2502: the q8w matcher (the WMMA body over a q8_0 K tile, #74) is not registered; its kernel stays
        // registered above so a plan naming it still resolves. Its logits depend on earlier requests in a live server.
        // Re-add this line with that found and the gate's kq8/kvq8 rows green:
        //   registry.add({ "hip.fa_prompt_q8w", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 90,
        //                  DispatchSource::Common, match_fa_prompt_q8w });
        registry.add({ "hip.fa_prompt_q8", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 89,
                       DispatchSource::Common, match_fa_prompt_q8 });
        // The same kernel also has to claim a FLASH_ATTN_EXT node outside a fused chain: a model graph whose
        // attention is not part of a fused pattern, and test-backend-ops, which asks about one node in
        // isolation (the Loom decode split is registered the same way, as SingleOp).
        registry.add({ "hip.fa_prompt_q8.standalone", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::SingleOp, 89,
                       DispatchSource::Common, match_fa_prompt_q8 });
    }
}

}  // namespace ggml::hrx
