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

// hip.gptoss.rope_kv: one decode token's ROPE(Q), ROPE(K) -> SET_ROWS(K cache) and SET_ROWS(V cache)
// in one dispatch (kernels/gptoss_rope_kv_decode.hip). NEOX RoPE, head size = n_dims = 64,
// f32 Q/K/V rows, f16 caches. Rooted at the Q ROPE; the K ROPE is the other ROPE of the same
// positions, the V SET_ROWS is the next SET_ROWS after the K one. GGML_HRX_DISABLE_DISPATCH=hip.gptoss
// turns it off. The kernel takes always-truncated YaRN correction dims (the six-argument helper at the bottom
// of this file), so a ROPE asking for truncate=false is declined rather than fused with wrong corr dims.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cmath>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kRopeKvKernel = hip_kernel_ref("gptoss_rope_kv_decode_d64");

bool covered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           context.covered_nodes[index];
}

bool ready(const DispatchMatchContext & context, ValueId id) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(graph, *producer)) {
            return covered(context, producer);
        }
        if (producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

bool disjoint(const Value & a, const Value & b) {
    if (a.storage != b.storage) {
        return true;
    }
    return a.storage_offset + a.byte_count <= b.storage_offset || b.storage_offset + b.byte_count <= a.storage_offset;
}

// Bind a graph value by its own id: transient views resolve to their root + offset, and external
// values (KV cache views, graph inputs) keep the identity HRX tracks their writes under.
DispatchBinding source(const Value * value) {
    return DispatchBinding{ value->id, 0, value->byte_count };
}

uint32_t float_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

bool rope_truncate_supported(const RopeParams & params) {
    // The kernel's corr0/corr1 come from ggml_rope_yarn_corr_dims_truncated (the six-argument compatibility
    // helper); one day the kernel can carry the flag, but until then a non-truncating ROPE has no fused path.
    return params.truncate;
}

bool same_rope(const RopeParams & a, const RopeParams & b) {
    return a.n_dims == b.n_dims && a.mode == b.mode && a.n_ctx_orig == b.n_ctx_orig && a.freq_base == b.freq_base &&
           a.freq_scale == b.freq_scale && a.ext_factor == b.ext_factor && a.attn_factor == b.attn_factor &&
           a.beta_fast == b.beta_fast && a.beta_slow == b.beta_slow && a.truncate == b.truncate;
}

// f32 rows [64 * heads] of one token, contiguous
bool head_rows(const Value * v, int64_t heads) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == 64 * heads &&
           v->storage_offset % 4 == 0;
}

// ROPE(input [64, heads, 1], positions) with the kernel's parameters
bool rope_node(const Graph & graph, const GraphNode * n, int64_t * heads) {
    if (n == nullptr || n->op != GGML_OP_ROPE || n->inputs.size() != 2) {
        return false;
    }
    const RopeParams * p   = op_params_as<RopeParams>(n->params);
    const Value *      in  = common_graph_value(graph, n->inputs[0]);
    const Value *      out = common_graph_value(graph, n->output);
    if (p == nullptr || !rope_truncate_supported(*p) || p->mode != GGML_ROPE_TYPE_NEOX || p->n_dims != 64 ||
        in == nullptr || out == nullptr ||
        in->ne[0] != 64 || in->ne[2] != 1 || in->ne[3] != 1 || !head_rows(in, in->ne[1]) ||
        !head_rows(out, in->ne[1]) || out->ne[0] != 64 || out->ne[1] != in->ne[1] ||
        !std::isfinite(p->freq_base) || p->freq_base <= 0.0f || !std::isfinite(p->freq_scale) || p->freq_scale <= 0.0f) {
        return false;
    }
    *heads = in->ne[1];
    return true;
}

// SET_ROWS(rows [k, 1] f32, indices [1] i64, cache [k, n] f16) and its rows source through aliases
struct SetRows {
    const GraphNode * node  = nullptr;
    const Value *     idx   = nullptr;
    const Value *     out   = nullptr;
};

bool set_rows_node(const Graph & graph, const GraphNode * n, int64_t k, SetRows & s) {
    if (n == nullptr || n->op != GGML_OP_SET_ROWS || n->inputs.size() != 3) {
        return false;
    }
    const Value * rows  = common_graph_value(graph, n->inputs[0]);
    const Value * idx   = common_graph_value(graph, n->inputs[1]);
    const Value * cache = common_graph_value(graph, n->inputs[2]);
    const Value * out   = common_graph_value(graph, n->output);
    if (rows == nullptr || idx == nullptr || cache == nullptr || out == nullptr || rows->type != GGML_TYPE_F32 ||
        rows->ne[0] != k || rows->element_count != k || idx->type != GGML_TYPE_I64 || idx->element_count != 1 ||
        cache->type != GGML_TYPE_F16 || out->type != GGML_TYPE_F16 || cache->ne[0] != k || cache->nb[0] != 2 ||
        cache->nb[1] % 2 != 0 || cache->ne[2] != 1 || cache->ne[3] != 1 || out->ne[0] != k || out->ne[1] != cache->ne[1] ||
        out->nb[1] != cache->nb[1] || !graph.values().same_storage(cache->id, out->id)) {
        return false;
    }
    s = { n, idx, out };
    return true;
}

// the producer value of id through layout aliases
ValueId alias_root(const Graph & graph, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr || !is_layout_alias_node(graph, *producer) || producer->inputs.empty()) {
            return id;
        }
        id = producer->inputs[0];
    }
    return id;
}

// the single SET_ROWS reached from value id through layout aliases
const GraphNode * set_rows_of(const Graph & graph, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const std::vector<const GraphNode *> & users = graph.index().consumers(id);
        if (users.size() != 1 || users.front() == nullptr) {
            return nullptr;
        }
        const GraphNode * u = users.front();
        if (u->op == GGML_OP_SET_ROWS) {
            return u->inputs[0] == id ? u : nullptr;
        }
        if (!is_layout_alias_node(graph, *u)) {
            return nullptr;
        }
        id = u->output;
    }
    return nullptr;
}

bool launch_rope_kv(const std::map<std::string, int64_t> &, HipLaunchGeometry & geometry) {
    geometry.workgroup_count = { 1, 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_rope_kv(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * qr    = context.root_node;
    int64_t           hq = 0, hkv = 0;
    if (!graph.has_index() || !rope_node(graph, qr, &hq)) {
        return false;
    }
    const RopeParams * params = op_params_as<RopeParams>(qr->params);
    const Value *      pos    = common_graph_value(graph, qr->inputs[1]);
    if (pos == nullptr || pos->type != GGML_TYPE_I32 || pos->element_count != 1) {
        return false;
    }
    size_t root_index = 0;
    graph.index().node_index(qr, root_index);
    // the K ROPE: the next ROPE of these positions in graph order (the ROPEs of every layer share them)
    const GraphNode * kr       = nullptr;
    size_t            kr_index = 0;
    for (const GraphNode * c : graph.index().consumers(pos->id)) {
        size_t ci = 0;
        if (c != nullptr && c != qr && c->op == GGML_OP_ROPE && graph.index().node_index(c, ci) && ci > root_index &&
            (kr == nullptr || ci < kr_index)) {
            kr       = c;
            kr_index = ci;
        }
    }
    if (kr == nullptr || !rope_node(graph, kr, &hkv) || kr->inputs[1] != pos->id ||
        !same_rope(*op_params_as<RopeParams>(kr->params), *params)) {
        return false;
    }
    if (kr == nullptr || hkv < 1 || hq % hkv != 0 || hq > 256) {
        return false;
    }
    SetRows ks, vs;
    if (!set_rows_node(graph, set_rows_of(graph, kr->output), 64 * hkv, ks)) {
        return false;
    }
    // Q ROPE output read only by the attention (not by another ROPE / SET_ROWS)
    // the V SET_ROWS: the next SET_ROWS after the K one, with an f32 row from an already computed value
    size_t ks_index = 0;
    graph.index().node_index(ks.node, ks_index);
    const std::vector<GraphNode> & nodes = graph.nodes();
    const GraphNode *              vn    = nullptr;
    for (size_t i = ks_index + 1; i < nodes.size() && i < ks_index + 16; ++i) {
        if (nodes[i].op == GGML_OP_SET_ROWS) {
            vn = &nodes[i];
            break;
        }
        if (nodes[i].op == GGML_OP_FLASH_ATTN_EXT) {
            break;
        }
    }
    if (vn == nullptr || !set_rows_node(graph, vn, 64 * hkv, vs) || vs.out->nb[1] % 2 != 0) {
        return false;
    }
    const Value * q_in  = common_graph_value(graph, qr->inputs[0]);
    const Value * k_in  = common_graph_value(graph, kr->inputs[0]);
    const Value * v_in  = common_graph_value(graph, alias_root(graph, vn->inputs[0]));
    const Value * q_out = common_graph_value(graph, qr->output);
    if (!head_rows(v_in, hkv) || !ready(context, q_in->id) || !ready(context, k_in->id) || !ready(context, v_in->id) ||
        !ready(context, ks.idx->id) || !ready(context, vs.idx->id)) {
        return false;
    }
    for (const Value * in : { q_in, k_in, v_in }) {
        for (const Value * out : { q_out, ks.out, vs.out }) {
            if (!disjoint(*in, *out)) {
                return false;
            }
        }
    }
    if (!disjoint(*q_out, *ks.out) || !disjoint(*q_out, *vs.out) || !disjoint(*ks.out, *vs.out)) {
        return false;
    }
    for (const GraphNode * node : { qr, kr, ks.node, vs.node }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    float corr[2] = { 0.0f, 0.0f };
    ggml_rope_yarn_corr_dims(params->n_dims, params->n_ctx_orig, params->freq_base, params->beta_fast,
                             params->beta_slow, corr);
    float mscale = params->attn_factor;
    if (params->ext_factor != 0.0f) {
        mscale *= 1.0f + 0.1f * logf(1.0f / params->freq_scale);
    }
    const float theta_scale = powf(params->freq_base, -2.0f / static_cast<float>(params->n_dims));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kRopeKvKernel);
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("hq", hq);
    p.emplace("hkv", hkv);
    p.emplace("k_row_stride", static_cast<int64_t>(ks.out->nb[1] / 2));
    p.emplace("v_row_stride", static_cast<int64_t>(vs.out->nb[1] / 2));
    p.emplace("theta_scale_bits", float_bits(theta_scale));
    p.emplace("freq_scale_bits", float_bits(params->freq_scale));
    p.emplace("ext_factor_bits", float_bits(params->ext_factor));
    p.emplace("mscale_bits", float_bits(mscale));
    p.emplace("corr0_bits", float_bits(corr[0]));
    p.emplace("corr1_bits", float_bits(corr[1]));
    dispatch.bindings.push_back(source(pos));
    dispatch.bindings.push_back(source(ks.idx));
    dispatch.bindings.push_back(source(vs.idx));
    dispatch.bindings.push_back(source(q_in));
    dispatch.bindings.push_back(source(k_in));
    dispatch.bindings.push_back(source(v_in));
    dispatch.bindings.push_back({ q_out->id, 0, q_out->byte_count });
    dispatch.bindings.push_back(source(ks.out));
    dispatch.bindings.push_back(source(vs.out));
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_gptoss_rope_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("gptoss_rope_kv_decode")) {
        return;
    }
    register_checked_hip_kernel({ "gptoss_rope_kv_decode_d64",
                          "gptoss_rope_kv_decode",
                          { { "pos", ResourceAccess::Read },
                            { "k_idx", ResourceAccess::Read },
                            { "v_idx", ResourceAccess::Read },
                            { "q", ResourceAccess::Read },
                            { "k", ResourceAccess::Read },
                            { "v", ResourceAccess::Read },
                            { "q_out", ResourceAccess::Write },
                            { "k_cache", ResourceAccess::ReadWrite },
                            { "v_cache", ResourceAccess::ReadWrite } },
                          { "hq", "hkv", "k_row_stride", "v_row_stride", "theta_scale_bits", "freq_scale_bits",
                            "ext_factor_bits", "mscale_bits", "corr0_bits", "corr1_bits" },
                          {},
                          launch_rope_kv });
    registry.add({ "hip.gptoss.rope_kv", GGML_OP_ROPE, DispatchMatchKind::Fused, 260, DispatchSource::Common,
                   match_rope_kv });
}

}  // namespace ggml::hrx
