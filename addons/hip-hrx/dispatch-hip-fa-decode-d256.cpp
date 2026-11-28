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

// Decode FLASH_ATTN_EXT (1..8 query tokens: one-token decode and speculative-decoding verify batches), head size 256, f16 K/V cache -> fa_decode_d256_g<G>[_gate] (kernels/fa_decode_d256.hip):
// split-K over the KV cache with Hkv x S workgroups, each K/V row read once for the G = Hq / Hkv query heads of its
// KV head (G in {1, 2, 4, 6, 8, 12}; 12 = Qwen3.8-Flash-Next, 24 query / 2 KV heads). q f32 [256, T, Hq], K/V f16 cache views [256, n_kv, Hkv] (either token/head
// stride order), mask f16 [n_kv, >= T], no ALiBi / softcap / sinks.
//
// hip.fa_decode_d256.gate (Fused FLASH_ATTN_EXT, priority 105, above common.flash_attention_f32_f16_gate 100): the
// gated attention of Qwen3.5 / Qwen3.6 / Qwen3.8 (qwen35, qwen35moe) - FLASH_ATTN_EXT -> RESHAPE -> MUL by
// SIGMOID(CONT(VIEW gate)) - as one dispatch writing the MUL output. That Loom kernel runs one workgroup per
// query head over the whole cache, so its decode time grows with the KV length on 16-24 workgroups
// (Qwen3.8-27B, 24 query / 4 KV heads: see the commit message for the profile).
// The plain (ungated) kernels are checked by tools/fa-decode-d256-bench only and are not registered: the fork's
// test-backend-ops has no one-token FLASH_ATTN_EXT case, and plain head-256 decode stays on the Loom decode split.
//
// From n_kv >= GGML_HRX_HIP_FA256_MIN_KV (default kDefaultMinKv) up to n_kv <= kMaxKv; with two or more query rows from
// n_kv >= GGML_HRX_HIP_FA256_MIN_KV_ROWS (default kDefaultMinKvMultiRow).
// GGML_HRX_DISABLE_DISPATCH=hip.fa_decode_d256 turns it off; GGML_HRX_HIP_FA256_CHUNK=<32..512, multiple of 32>
// fixes the KV chunk per workgroup. GGML_HRX_HIP_FA256_SKIP=0 makes the kernel read the K/V rows of -inf mask cells too
// (default 1: they are skipped, which leaves every output bit the same for finite K/V and makes a sparse mask such as
// Qwen3.8-Flash-Next's QSA selection, ~2k live cells of 19k, read only its live rows).
//
// Bounds checked here before every dispatch (the kernel indexes nothing else):
//   q:    (T-1)*q_tok + (Hq-1)*q_head + 256 floats <= q view    k: (n_kv-1)*k_tok + (Hkv-1)*k_head + 256 halves <= k view
//   mask: (T-1)*mask_row + n_kv halves <= mask view             v: same as k with the V strides
//   gate: (T-1)*gate_tok + (Hq-1)*gate_head + 256 floats <= gate view
//   out:  T*Hq*256 floats (contiguous output)
//   partial_ml T*Hq*S*2 floats, partial_o T*Hq*S*256 floats, counters T*Hkv words (transients sized here)
//   LDS: C*GP <= 4096 (C <= 512), G*S <= 4096 (S <= 512 for G = 8) -> n_kv <= kMaxKv.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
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

constexpr int64_t kD           = 256;
constexpr int64_t kDefaultMinKv = 1024;
// Several query rows (llama-server -np N -kvu: one row per stream over one shared cache, or a speculative-decoding verify
// batch): the Loom gate kernel this matcher replaces runs one workgroup per query head regardless of the row count, and
// n_kv is the shared cache of every stream. Qwen3.8-27B x 4 streams: it measured 132.6 us per call (16-24 workgroups,
// 0 % overlapped), the split-K kernel engages from 128 (engine C4-STREAMS).
constexpr int64_t kDefaultMinKvMultiRow = 128;
constexpr int64_t kMaxKv       = 262144;
constexpr int64_t kLdsFloats   = 4096;
constexpr int64_t kMaxQ        = 8;

int64_t env_int(const char * name, int64_t fallback) {
    const char * env = std::getenv(name);
    return env != nullptr && *env != '\0' ? static_cast<int64_t>(std::atoll(env)) : fallback;
}

int64_t skip_masked() {
    static const int64_t v = env_int("GGML_HRX_HIP_FA256_SKIP", 1) != 0 ? 1 : 0;
    return v;
}

int64_t min_kv() {
    static const int64_t v = env_int("GGML_HRX_HIP_FA256_MIN_KV", kDefaultMinKv);
    return v;
}

// One-token decode keeps min_kv(); two or more query rows take GGML_HRX_HIP_FA256_MIN_KV_ROWS (default 128).
// The two thresholds differ on purpose - do not unify them: with one row the Loom kernel already reads each K/V row once
// for its query head and the split-K merge is pure overhead below ~1024 cached tokens, while with several rows the
// Loom kernel keeps one workgroup per query head whatever the row count (16-24 workgroups on 40 CUs), so splitting the
// cache pays from a short n_kv. Measured at T = 4 (C4-STREAMS) and benched at T = 2 and T = 8 (kMaxQ).
int64_t min_kv_for(int64_t rows) {
    static const int64_t multi = env_int("GGML_HRX_HIP_FA256_MIN_KV_ROWS", kDefaultMinKvMultiRow);
    return rows > 1 ? multi : min_kv();
}

// Chunk per workgroup: enough workgroups to cover the 40 CUs several times (Hkv * S >= ~256) without making
// the merge (one workgroup per KV head reading S partials) long. Tuned with tools/fa-decode-d256-bench.cpp.
// Score tile row stride of the kernel (GP in kernels/fa_decode_d256.hip): G rounded up to a multiple of 4.
int64_t score_stride(int64_t g) {
    return (g + 3) / 4 * 4;
}

int64_t chunk_for(int64_t n_kv, int64_t hkv, int64_t g) {
    const int64_t env = env_int("GGML_HRX_HIP_FA256_CHUNK", 0);
    int64_t       c   = env;
    if (c <= 0 || c % 32 != 0 || c > 512) {
        // fa-decode-d256-bench, Hq 16/24, Hkv 4 (gated): n_kv 4096 C 128/256/512 84/84/83 us (G 4), 87/85/85 (G 6);
        // 16384: 322/311/304, 342/320/307; 32768: 660/628/618 (214-218 GB/s of K+V at 512), 697/646/616
        c = n_kv <= 2048 ? 64 : n_kv <= 8192 ? 256 : 512;
        (void) hkv;
    }
    const int64_t gp = score_stride(g);
    while (c < 512 && ((n_kv + c - 1) / c) * g > kLdsFloats) {
        c *= 2;
    }
    if (c * gp > kLdsFloats) {
        c = kLdsFloats / gp / 32 * 32;  // the kernel steps 32 tokens: 320 at G = 12
    }
    return c;
}

bool launch_fa_d256(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto hkv = parameters.find("Hkv");
    const auto s   = parameters.find("S");
    const auto t   = parameters.find("T");
    if (hkv == parameters.end() || s == parameters.end() || t == parameters.end() || hkv->second <= 0 ||
        s->second <= 0 || t->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(t->second * hkv->second * s->second), 1, 1 };
    geometry.workgroup_size  = { 128, 1, 1 };
    return true;
}

DispatchBinding view(const Value * v) {
    return { v->storage_root, v->storage_offset, v->byte_count };
}

const Value * value_of(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

const GraphNode * single_consumer(const Graph & graph, ValueId value, ggml_op op) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(value);
    return consumers.size() == 1 && consumers.front() != nullptr && consumers.front()->op == op ? consumers.front()
                                                                                                : nullptr;
}

// Which of nb[1] and nb[2] strides over KV tokens (llama.cpp's cache view: nb[1]; test-backend-ops: nb[2]).
bool kv_strides(const Value & kv, int64_t n_kv, int64_t hkv, size_t & tok_bytes, size_t & head_bytes) {
    if (kv.ne[1] >= n_kv && kv.ne[2] == hkv) {
        tok_bytes  = kv.nb[1];
        head_bytes = kv.nb[2];
        return true;
    }
    if (kv.ne[2] >= n_kv && kv.ne[1] == hkv && hkv != n_kv) {
        tok_bytes  = kv.nb[2];
        head_bytes = kv.nb[1];
        return true;
    }
    return false;
}

struct Core {
    const Value * q = nullptr, * k = nullptr, * v = nullptr, * mask = nullptr, * out = nullptr;
    int64_t       Hq = 0, Hkv = 0, G = 0, n_kv = 0, T = 0;
    size_t        k_tok = 0, k_head = 0, v_tok = 0, v_head = 0;
    float         scale = 0.0f;
};

// The attention core (the gated matcher adds the gate pattern); every bound in the header comment except the gate's.
bool match_core(const Graph & graph, const GraphNode * node, Core & c) {
    if (node == nullptr || node->op != GGML_OP_FLASH_ATTN_EXT || !node_sources_end_at(graph, *node, 4)) {
        return false;
    }
    const FlashAttnExtParams * fp = op_params_as<FlashAttnExtParams>(node->params);
    if (fp == nullptr || fp->max_bias != 0.0f || fp->logit_softcap != 0.0f || !std::isfinite(fp->scale)) {
        return false;
    }
    c.q    = node_source(graph, *node, 0);
    c.k    = node_source(graph, *node, 1);
    c.v    = node_source(graph, *node, 2);
    c.mask = node_source(graph, *node, 3);
    c.out  = value_of(graph, node->output);
    if (c.q == nullptr || c.k == nullptr || c.v == nullptr || c.mask == nullptr || c.out == nullptr ||
        c.q->type != GGML_TYPE_F32 || c.k->type != GGML_TYPE_F16 || c.v->type != GGML_TYPE_F16 ||
        c.mask->type != GGML_TYPE_F16 || c.out->type != GGML_TYPE_F32) {
        return false;
    }
    c.Hq   = c.q->ne[2];
    c.Hkv  = c.k->ne[2];
    c.n_kv = c.mask->ne[0];
    c.T    = c.q->ne[1];
    if (c.q->ne[0] != kD || c.T < 1 || c.T > kMaxQ || c.q->ne[3] != 1 || c.k->ne[0] != kD || c.v->ne[0] != kD ||
        c.k->ne[3] != 1 || c.v->ne[3] != 1 || c.Hkv < 1 || c.v->ne[2] != c.Hkv || c.Hq % c.Hkv != 0 ||
        c.mask->ne[2] != 1 || c.mask->ne[3] != 1 || c.mask->ne[1] < c.T || c.out->ne[0] != kD ||
        c.out->ne[1] != c.Hq || c.out->ne[2] != c.T || c.out->ne[3] != 1) {
        return false;
    }
    c.G = c.Hq / c.Hkv;
    if (c.G != 1 && c.G != 2 && c.G != 4 && c.G != 6 && c.G != 8 && c.G != 12) {
        return false;
    }
    if (c.n_kv < 1 || c.n_kv < min_kv_for(c.T) || c.n_kv > kMaxKv) {
        return false;
    }
    // q: f32 rows, 16-byte aligned head rows (float4 loads)
    if (c.q->nb[0] != sizeof(float) || c.q->nb[1] % 16 != 0 || c.q->nb[2] % 16 != 0 || c.q->storage_offset % 16 != 0 ||
        static_cast<size_t>(c.T - 1) * c.q->nb[1] + static_cast<size_t>(c.Hq - 1) * c.q->nb[2] + kD * sizeof(float) >
            c.q->byte_count) {
        return false;
    }
    // K/V: f16 rows, 16-byte aligned token and head strides and views (uint4 loads), extents inside the views
    if (!kv_strides(*c.k, c.n_kv, c.Hkv, c.k_tok, c.k_head) || !kv_strides(*c.v, c.n_kv, c.Hkv, c.v_tok, c.v_head)) {
        return false;
    }
    if (c.k->nb[0] != 2 || c.v->nb[0] != 2 || c.k_tok % 16 != 0 || c.k_head % 16 != 0 || c.v_tok % 16 != 0 ||
        c.v_head % 16 != 0 || c.k->storage_offset % 16 != 0 || c.v->storage_offset % 16 != 0) {
        return false;
    }
    const auto extent = [&](size_t tok, size_t head) {
        return static_cast<size_t>(c.n_kv - 1) * tok + static_cast<size_t>(c.Hkv - 1) * head + kD * 2;
    };
    if (extent(c.k_tok, c.k_head) > c.k->byte_count || extent(c.v_tok, c.v_head) > c.v->byte_count) {
        return false;
    }
    if (c.mask->nb[0] != 2 || c.mask->nb[1] % 2 != 0 ||
        static_cast<size_t>(c.T - 1) * c.mask->nb[1] + static_cast<size_t>(c.n_kv) * 2 > c.mask->byte_count) {
        return false;
    }
    // element strides fit the kernel's u32 parameters
    if (c.k_tok / 2 > UINT32_MAX || c.k_head / 2 > UINT32_MAX || c.v_tok / 2 > UINT32_MAX ||
        c.v_head / 2 > UINT32_MAX || c.q->nb[2] / 4 > UINT32_MAX || c.q->nb[1] / 4 > UINT32_MAX ||
        c.mask->nb[1] / 2 > UINT32_MAX) {
        return false;
    }
    c.scale = fp->scale;
    return true;
}

// Symbol names are string literals: the HIP registry and the catalog reference keep the pointers.
const char * kernel_name(int64_t g, bool gate) {
    switch (g) {
        case 1: return gate ? "fa_decode_d256_g1_gate" : "fa_decode_d256_g1";
        case 2: return gate ? "fa_decode_d256_g2_gate" : "fa_decode_d256_g2";
        case 4: return gate ? "fa_decode_d256_g4_gate" : "fa_decode_d256_g4";
        case 6: return gate ? "fa_decode_d256_g6_gate" : "fa_decode_d256_g6";
        case 8: return gate ? "fa_decode_d256_g8_gate" : "fa_decode_d256_g8";
        case 12: return gate ? "fa_decode_d256_g12_gate" : "fa_decode_d256_g12";
        default: return nullptr;
    }
}

// Transients, bindings and parameters; `gate` == nullptr for the plain kernel (q is bound in its slot, unread).
bool emit(const DispatchMatchContext & context, DispatchMatch & match, const Core & c, const Value * gate,
          int64_t gate_head, int64_t gate_tok, const Value * final_out) {
    const int64_t C = chunk_for(c.n_kv, c.Hkv, c.G);
    const int64_t S = (c.n_kv + C - 1) / C;
    const int64_t gp = score_stride(c.G);
    if (C % 32 != 0 || C * gp > kLdsFloats || S * c.G > kLdsFloats || S < 1) {
        return false;
    }
    if (final_out->byte_count < static_cast<size_t>(c.T * c.Hq * kD) * sizeof(float)) {
        return false;
    }
    const auto next_value = [&]() {
        return ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                       static_cast<int32_t>(match.completion_counter_requests.size()));
    };
    const size_t  ml_bytes = static_cast<size_t>(c.T * c.Hq * S * 2) * sizeof(float);
    const ValueId ml       = next_value();
    match.transients.push_back({ ml, "hip.fa_decode_d256.partial_ml", ml_bytes, 256 });
    const size_t  po_bytes = static_cast<size_t>(c.T * c.Hq * S * kD) * sizeof(float);
    const ValueId po       = next_value();
    match.transients.push_back({ po, "hip.fa_decode_d256.partial_o", po_bytes, 256 });
    const ValueId counters = next_value();
    match.completion_counter_requests.push_back(
        { counters, "hip.fa_decode_d256.completion_counters", static_cast<uint32_t>(c.T * c.Hkv) });

    uint32_t scale_bits;
    std::memcpy(&scale_bits, &c.scale, 4);
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kernel_name(c.G, gate != nullptr)));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("n_kv", c.n_kv);
    ip.emplace("Hq", c.Hq);
    ip.emplace("Hkv", c.Hkv);
    ip.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    ip.emplace("q_head_stride", static_cast<int64_t>(c.q->nb[2] / sizeof(float)));
    ip.emplace("k_row_stride", static_cast<int64_t>(c.k_tok / 2));
    ip.emplace("k_head_stride", static_cast<int64_t>(c.k_head / 2));
    ip.emplace("v_row_stride", static_cast<int64_t>(c.v_tok / 2));
    ip.emplace("v_head_stride", static_cast<int64_t>(c.v_head / 2));
    ip.emplace("gate_head_stride", gate_head);
    ip.emplace("C", C);
    ip.emplace("S", S);
    ip.emplace("T", c.T);
    ip.emplace("q_tok_stride", static_cast<int64_t>(c.q->nb[1] / sizeof(float)));
    ip.emplace("mask_row_stride", static_cast<int64_t>(c.mask->nb[1] / 2));
    ip.emplace("gate_tok_stride", gate_tok);
    ip.emplace("skip", skip_masked());
    dispatch.bindings.push_back(view(c.q));
    dispatch.bindings.push_back(view(c.k));
    dispatch.bindings.push_back(view(c.v));
    dispatch.bindings.push_back(view(c.mask));
    dispatch.bindings.push_back(view(gate != nullptr ? gate : c.q));
    dispatch.bindings.push_back({ final_out->id, 0, final_out->byte_count });
    dispatch.bindings.push_back({ ml, 0, ml_bytes });
    dispatch.bindings.push_back({ po, 0, po_bytes });
    dispatch.bindings.push_back({ counters, 0, static_cast<size_t>(c.T * c.Hkv) * sizeof(uint32_t) });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_fa_d256_gate(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    Core          c;
    if (!graph.has_index() || !match_core(graph, context.root_node, c)) {
        return false;
    }
    // FLASH_ATTN_EXT -> RESHAPE [256 Hq, T] -> MUL(., SIGMOID(CONT(VIEW gate)))
    if (graph.index().consumers(c.out->id).size() != 1) {
        return false;
    }
    const GraphNode * reshape = find_single_layout_alias_consumer(graph, c.out->id);
    if (reshape == nullptr || reshape->op != GGML_OP_RESHAPE || reshape->inputs.size() != 1) {
        return false;
    }
    const Value * reshaped = value_of(graph, reshape->output);
    if (reshaped == nullptr || reshaped->type != GGML_TYPE_F32 || !reshaped->contiguous ||
        reshaped->ne[0] != kD * c.Hq || reshaped->ne[1] != c.T || reshaped->ne[2] != 1 || reshaped->ne[3] != 1) {
        return false;
    }
    const GraphNode * mul = single_consumer(graph, reshaped->id, GGML_OP_MUL);
    if (mul == nullptr || mul->inputs.size() != 2) {
        return false;
    }
    const ValueId gate_id = mul->inputs[0] == reshape->output ? mul->inputs[1]
                            : mul->inputs[1] == reshape->output ? mul->inputs[0]
                                                                : ValueId();
    if (gate_id.value < 0) {
        return false;
    }
    const GraphNode *   sigmoid = graph.index().producer(gate_id);
    const UnaryParams * up      = sigmoid != nullptr ? op_params_as<UnaryParams>(sigmoid->params) : nullptr;
    if (sigmoid == nullptr || sigmoid->op != GGML_OP_UNARY || sigmoid->inputs.size() != 1 || up == nullptr ||
        up->op != UnaryKind::Sigmoid || single_consumer(graph, sigmoid->output, GGML_OP_MUL) != mul) {
        return false;
    }
    const GraphNode * cont = graph.index().producer(sigmoid->inputs[0]);
    if (cont == nullptr || cont->op != GGML_OP_CONT || cont->inputs.size() != 1 ||
        single_consumer(graph, cont->output, GGML_OP_UNARY) != sigmoid) {
        return false;
    }
    const GraphNode * gate_view = graph.index().producer(cont->inputs[0]);
    const Value *     raw_gate  = gate_view != nullptr ? value_of(graph, gate_view->output) : nullptr;
    const Value *     out       = value_of(graph, mul->output);
    if (gate_view == nullptr || gate_view->op != GGML_OP_VIEW || gate_view->inputs.size() != 1 || raw_gate == nullptr ||
        out == nullptr || raw_gate->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || raw_gate->ne[0] != kD ||
        raw_gate->ne[1] != c.Hq || raw_gate->ne[2] != c.T || raw_gate->ne[3] != 1 || raw_gate->nb[0] != sizeof(float) ||
        raw_gate->nb[1] % sizeof(float) != 0 || raw_gate->nb[2] % sizeof(float) != 0 ||
        raw_gate->nb[1] / sizeof(float) > UINT32_MAX || raw_gate->nb[2] / sizeof(float) > UINT32_MAX ||
        static_cast<size_t>(c.T - 1) * raw_gate->nb[2] + static_cast<size_t>(c.Hq - 1) * raw_gate->nb[1] +
                kD * sizeof(float) > raw_gate->byte_count ||
        out->ne != reshaped->ne || !out->contiguous || out->alias_source.value >= 0 ||
        single_consumer(graph, gate_view->output, GGML_OP_CONT) != cont) {
        return false;
    }
    // the output must not share storage with anything the kernel reads
    for (const Value * in : { c.q, c.k, c.v, c.mask, raw_gate }) {
        if (out->storage_root == in->storage_root) {
            return false;
        }
    }
    match.covered_nodes.push_back(context.root_index);
    for (const GraphNode * covered : { reshape, gate_view, cont, sigmoid, mul }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, covered, match.covered_nodes)) {
            return false;
        }
    }
    return emit(context, match, c, raw_gate, static_cast<int64_t>(raw_gate->nb[1] / sizeof(float)),
                static_cast<int64_t>(raw_gate->nb[2] / sizeof(float)), out);
}

}  // namespace

void register_hip_fa_decode_d256_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("fa_decode_d256")) {
        return;
    }
    for (int g : { 1, 2, 4, 6, 8, 12 }) {
        {
            const bool gate = true;  // the plain kernels are only run by tools/fa-decode-d256-bench (gate=0)
            register_checked_hip_kernel({
                kernel_name(g, gate),
                "fa_decode_d256",
                { { "q", ResourceAccess::Read },
                  { "k", ResourceAccess::Read },
                  { "v", ResourceAccess::Read },
                  { "mask", ResourceAccess::Read },
                  { "gate", ResourceAccess::Read },
                  { "out", ResourceAccess::Write },
                  { "partial_ml", ResourceAccess::ReadWrite },
                  { "partial_o", ResourceAccess::ReadWrite },
                  { "counters", ResourceAccess::ReadWrite } },
                { "n_kv", "Hq", "Hkv", "scale_bits", "q_head_stride", "k_row_stride", "k_head_stride", "v_row_stride",
                  "v_head_stride", "gate_head_stride", "C", "S", "T", "q_tok_stride", "mask_row_stride",
                  "gate_tok_stride", "skip" },
                { "Hkv", "S", "T" },
                launch_fa_d256,
            });
        }
    }
    registry.add({ "hip.fa_decode_d256.gate", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 105,
                   DispatchSource::Common, match_fa_d256_gate });
}

}  // namespace ggml::hrx
