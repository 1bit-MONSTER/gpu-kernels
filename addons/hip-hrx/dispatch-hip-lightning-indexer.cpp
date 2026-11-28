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

// GGML_OP_LIGHTNING_INDEXER on HRX (kernels/hrx_lightning_indexer.hip): the DeepSeek-V4.1 indexer, i.e. the
// per-(token, stream) reduction over compressed-KV rows
//   dst[ik,t,0,s] = sum_h max(q[:,h,t,s] . k[:,0,ik,s], 0) * w[h,t,s] + mask[ik,t,0,s % mask_ne3]
// The CPU reference is ggml_compute_forward_lightning_indexer; this matcher admits only what the kernel serves:
// f32 q/w/dst, f32 or f16 k (the default DSV4 cache type), f16 mask, n_embd <= 256, n_head <= 64, contiguous
// element 0, and the exact 4-D shapes the constructor asserts. A quantized cache declines (the type traits stay
// in ggml, the kernel does not reimplement them). GGML_HRX_HIP_LID=0 turns it off; GGML_HRX_HIP_LID_SPLIT=0 keeps
// the one-workgroup-per-token launch.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kThreads  = 128;
constexpr int64_t kMaxEmbd  = 256;
constexpr int64_t kMaxHeads = 32;   // keeps the q staging inside 64 KiB of LDS
// Row split: aim for about this many workgroups in all (4 per CU on a 40-CU gfx1151), never fewer than kThreads
// rows per workgroup. Decode (one token) at 19,031 cached rows: 149 workgroups of 128 rows instead of one
// workgroup walking all of them; a prefill ubatch already has n_tokens workgroups and keeps one chunk.
constexpr int64_t kTargetWorkgroups = 160;

// GGML_HRX_HIP_LID_SPLIT=0 keeps one workgroup per (stream, token), the launch before the split (A/B and fallback).
bool split_enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_LID_SPLIT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

int64_t row_chunk_for(int64_t n_kv, int64_t n_tokens, int64_t n_stream) {
    if (!split_enabled()) {
        return n_kv;
    }
    const int64_t per_row_group = n_tokens * n_stream;
    int64_t       chunks        = per_row_group >= kTargetWorkgroups ? 1 : (kTargetWorkgroups + per_row_group - 1) / per_row_group;
    chunks                      = std::min(chunks, (n_kv + kThreads - 1) / kThreads);
    chunks                      = std::max<int64_t>(chunks, 1);
    int64_t chunk               = (n_kv + chunks - 1) / chunks;
    chunk                       = (chunk + kThreads - 1) / kThreads * kThreads;
    return chunk;
}

bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_LID");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

const Value * value_of(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

bool f32_rows(const Value & v) {
    if (v.type != GGML_TYPE_F32 || v.nb[0] != sizeof(float) || v.storage_offset % sizeof(float) != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.nb[i] % sizeof(float) != 0 || v.nb[i] / sizeof(float) > 0xFFFFFFFFu) {
            return false;
        }
    }
    return true;
}

uint32_t s32(const Value & v, int i) {
    return static_cast<uint32_t>(v.nb[i] / sizeof(float));
}

bool launch_lid(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_kv");
    const auto t = parameters.find("n_tokens");
    const auto st = parameters.find("n_stream");
    const auto rc = parameters.find("row_chunk");
    if (n == parameters.end() || t == parameters.end() || st == parameters.end() || rc == parameters.end() ||
            n->second <= 0 || t->second <= 0 || st->second <= 0 || rc->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + rc->second - 1) / rc->second),
                                 static_cast<uint32_t>(st->second), static_cast<uint32_t>(t->second) };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

bool match_lightning_indexer(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!enabled() || node == nullptr || node->op != GGML_OP_LIGHTNING_INDEXER || node->inputs.size() != 4) {
        return false;
    }
    const Value * q   = value_of(context.graph, node->inputs[0]);
    const Value * k   = value_of(context.graph, node->inputs[1]);
    const Value * w   = value_of(context.graph, node->inputs[2]);
    const Value * m   = value_of(context.graph, node->inputs[3]);
    const Value * out = value_of(context.graph, node->output);
    if (q == nullptr || k == nullptr || w == nullptr || m == nullptr || out == nullptr) {
        return false;
    }
    if (!f32_rows(*q) || !f32_rows(*w) || !f32_rows(*out) || m->type != GGML_TYPE_F16 ||
            (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16)) {
        return false;
    }
    if (k->nb[0] != ggml_type_size(k->type) || m->nb[0] != ggml_type_size(m->type)) {
        return false;   // element 0 contiguous, as the kernel reads it
    }

    const int64_t n_embd = q->ne[0], n_head = q->ne[1], n_tokens = q->ne[2], n_stream = q->ne[3];
    const int64_t n_kv   = k->ne[2];
    if (n_embd < 1 || n_embd > kMaxEmbd || n_head < 1 || n_head > kMaxHeads || n_tokens < 1 || n_stream < 1 ||
            n_kv < 1) {
        return false;
    }
    // shapes the op's own constructor guarantees; re-checked here because the matcher is the last gate
    if (k->ne[0] != n_embd || k->ne[1] != 1 || k->ne[3] != n_stream ||
            m->ne[0] != n_kv || m->ne[1] != n_tokens || m->ne[2] != 1 ||
            w->ne[0] != n_head || w->ne[1] != n_tokens || w->ne[2] != 1 || w->ne[3] != n_stream ||
            out->ne[0] != n_kv || out->ne[1] != n_tokens || out->ne[2] != 1 || out->ne[3] != n_stream) {
        return false;
    }
    const int64_t mask_ne3 = m->ne[3];
    if (mask_ne3 < 1 || n_stream % mask_ne3 != 0 || mask_ne3 > 64) {
        return false;
    }
    // strides must fit the u32 the kernel takes
    for (int i = 1; i < 4; ++i) {
        if (q->nb[i] / sizeof(float) > 0xFFFFFFFFu || w->nb[i] / sizeof(float) > 0xFFFFFFFFu ||
                out->nb[i] / sizeof(float) > 0xFFFFFFFFu || m->nb[i] / sizeof(uint16_t) > 0xFFFFFFFFu ||
                k->nb[i] / ggml_type_size(k->type) > 0xFFFFFFFFu) {
            return false;
        }
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_lightning_indexer"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_embd", n_embd);
    p.emplace("n_head", n_head);
    p.emplace("n_kv", n_kv);
    p.emplace("n_tokens", n_tokens);
    p.emplace("n_stream", n_stream);
    p.emplace("k_is_f16", k->type == GGML_TYPE_F16 ? int64_t{1} : int64_t{0});
    // element stride is 1 in every one of these (checked above), so only nb[1..3] are passed, in elements
    p.emplace("q_sh", static_cast<uint32_t>(q->nb[1] / sizeof(float)));
    p.emplace("q_st", static_cast<uint32_t>(q->nb[2] / sizeof(float)));
    p.emplace("q_ss", static_cast<uint32_t>(q->nb[3] / sizeof(float)));
    p.emplace("k_sk", static_cast<uint32_t>(k->nb[2] / ggml_type_size(k->type)));
    p.emplace("k_ss", static_cast<uint32_t>(k->nb[3] / ggml_type_size(k->type)));
    p.emplace("w_st", static_cast<uint32_t>(w->nb[1] / sizeof(float)));
    p.emplace("w_ss", static_cast<uint32_t>(w->nb[3] / sizeof(float)));
    p.emplace("m_st", static_cast<uint32_t>(m->nb[1] / sizeof(uint16_t)));
    p.emplace("m_ss", static_cast<uint32_t>(m->nb[3] / sizeof(uint16_t)));
    p.emplace("mask_ne3", mask_ne3);
    p.emplace("d_st", static_cast<uint32_t>(out->nb[1] / sizeof(float)));
    p.emplace("d_ss", static_cast<uint32_t>(out->nb[3] / sizeof(float)));
    p.emplace("row_chunk", row_chunk_for(n_kv, n_tokens, n_stream));
    for (const Value * b : { q, k, w, m, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_lightning_indexer_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_lightning_indexer")) {
        return;
    }
    hip_declare_eager_op(GGML_OP_LIGHTNING_INDEXER);
    register_checked_hip_kernel({ "hrx_lightning_indexer",
                          "hrx_lightning_indexer",
                          { { "q", ResourceAccess::Read },
                            { "k", ResourceAccess::Read },
                            { "w", ResourceAccess::Read },
                            { "mask", ResourceAccess::Read },
                            { "output", ResourceAccess::Write } },
                          { "n_embd", "n_head", "n_kv", "n_stream", "k_is_f16",
                            "q_sh", "q_st", "q_ss", "k_sk", "k_ss", "w_st", "w_ss",
                            "m_st", "m_ss", "mask_ne3", "d_st", "d_ss", "row_chunk" },
                          // every integer launch_lid reads: they are the executable cache key, and a missing one
                          // reuses the first case's grid (n_stream left out made 4-stream cases run a 1-stream grid:
                          // only stream 0 written, the rest of dst left as it was)
                          { "n_kv", "n_tokens", "n_stream", "row_chunk" },
                          launch_lid });
    registry.add({ "hip.lid", GGML_OP_LIGHTNING_INDEXER, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_lightning_indexer });
}

}  // namespace ggml::hrx
