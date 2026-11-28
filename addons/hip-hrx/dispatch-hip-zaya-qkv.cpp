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

// hip.zaya_qkv: ZAYA1's CCA input projections for one token as one dispatch
// (kernels/zaya_qkv_decode.hip), matched from the layer's input RMS norm (src/models/zaya.cpp):
//
//   x     = MUL(RMS_NORM(h), w)                  also copied into the recurrent state slot (CPY)
//   Qraw  = MUL_MAT(Wq, x), Kraw = MUL_MAT(Wk, x)
//   Vcur  = CONCAT(MUL_MAT(Wv1, x), MUL_MAT(Wv2, CONT(prev_hs)))  [-> SET_ROWS(V cache, row)]
//
// GGML_HRX_DISABLE_DISPATCH=hip.zaya_qkv turns it off.
//
// Weights: Q4_K, and since 2026-10-24 Q8_0 / Q4_0 / IQ4_XS (kernels/zaya_fmt.h; ZAYA1-8B Q8_0, Q4_0 and IQ4_XS
// files): before that those files ran their one-token layers on ~47 generic dispatches per layer instead of ~9.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"
#include "zaya-decode-dispatches.h"

#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

// one kernel per weight format (all four projections share it): zaya_qkv_<suffix>
constexpr const char * kQkvKernels[] = { "zaya_qkv_q4k", "zaya_qkv_q80", "zaya_qkv_q40", "zaya_qkv_iq4xs" };
constexpr int64_t      kRows      = 16;  // RPW * WAVES
constexpr int64_t      kThreads   = 256;

bool decline(const char * why) {
    static const bool trace = std::getenv("GGML_HRX_ZAYA_DECODE_TRACE") != nullptr;
    if (trace) {
        std::fprintf(stderr, "hip.zaya_qkv: no match: %s\n", why);
    }
    return false;
}

bool launch_qkv(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto rows = parameters.find("total_rows");
    if (rows == parameters.end() || rows->second <= 0 || rows->second % kRows != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(rows->second / kRows), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

const Value * f32_vec(const Graph & graph, ValueId id, int64_t n) {
    const Value * v = common_graph_value(graph, id);
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n ? v : nullptr;
}

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const auto & c = graph.index().consumers(id);
    return c.size() == 1 ? c.front() : nullptr;
}

// backward through layout aliases
ValueId alias_source(const Graph & graph, ValueId id) {
    for (int i = 0; i < 16; ++i) {
        const GraphNode * p = graph.index().producer(id);
        if (p == nullptr || !is_layout_alias_node(graph, *p)) {
            return id;
        }
        id = p->inputs[0];
    }
    return id;
}

// forward through single-consumer layout aliases
ValueId alias_sink(const Graph & graph, ValueId id) {
    for (int i = 0; i < 16; ++i) {
        const GraphNode * c = only_consumer(graph, id);
        if (c == nullptr || !is_layout_alias_node(graph, *c)) {
            return id;
        }
        id = c->output;
    }
    return id;
}

const Value * q4k_weight(const Graph & graph, const GraphNode * mm, int64_t k) {
    const Value * w = common_graph_value(graph, mm->inputs[0]);
    return w != nullptr && zaya_weight_suffix(w->type) != nullptr && w->contiguous && w->ne[0] == k && w->ne[2] == 1 &&
                   w->ne[3] == 1 && w->ne[1] % kRows == 0 && w->alias_source.value < 0 ?
               w :
               nullptr;
}

bool match_qkv(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * norm  = context.root_node;
    if (norm == nullptr || !graph.has_index() || norm->op != GGML_OP_RMS_NORM || norm->inputs.size() != 1) {
        return false;
    }
    const Value * h = common_graph_value(graph, norm->inputs[0]);
    if (h == nullptr || h->type != GGML_TYPE_F32 || !h->contiguous || h->ne[1] != 1 || h->ne[2] != 1 || h->ne[3] != 1) {
        return false;
    }
    const int64_t         k   = h->ne[0];
    const RmsNormParams * eps = op_params_as<RmsNormParams>(norm->params);
    const GraphNode *     mul = only_consumer(graph, norm->output);
    if (k % 1024 != 0 || k > 4096 || eps == nullptr || mul == nullptr || !common_binary_node_is_mul(*mul) ||
        mul->inputs[0] != norm->output) {
        return false;
    }
    const Value * norm_w = f32_vec(graph, mul->inputs[1], k);
    const Value * x      = f32_vec(graph, mul->output, k);
    if (norm_w == nullptr || x == nullptr || x->alias_source.value >= 0) {
        return false;
    }
    // consumers of x: three Q4_K MUL_MATs and a layout-alias chain to CONT -> CPY (the state)
    std::vector<const GraphNode *> mms;
    const GraphNode *              state_cont = nullptr;
    for (const GraphNode * c : graph.index().consumers(x->id)) {
        if (c == nullptr) {
            return false;
        }
        if (c->op == GGML_OP_MUL_MAT && c->inputs.size() == 2 && c->inputs[1] == x->id) {
            mms.push_back(c);
        } else if (is_layout_alias_node(graph, *c)) {
            const GraphNode * cont = only_consumer(graph, alias_sink(graph, c->output));
            if (cont == nullptr || cont->op != GGML_OP_CONT || state_cont != nullptr) {
                return decline("x alias consumer");
            }
            state_cont = cont;
        } else {
            return decline("x consumer");
        }
    }
    if (mms.size() != 3 || state_cont == nullptr) {
        return decline("x consumers");
    }
    const GraphNode * cpy = only_consumer(graph, state_cont->output);
    if (cpy == nullptr || cpy->op != GGML_OP_CPY || cpy->inputs.size() != 2 || cpy->inputs[0] != state_cont->output) {
        return decline("state cpy");
    }
    const Value * state = common_graph_value(graph, cpy->output);
    if (state == nullptr || state->type != GGML_TYPE_F32 || state->element_count != k || !state->contiguous) {
        return decline("state slot");
    }
    // Q and K feed one CONCAT (q first); V1 feeds the value CONCAT (first)
    const GraphNode * q = nullptr;
    const GraphNode * kk = nullptr;
    const GraphNode * v1 = nullptr;
    const GraphNode * vcat = nullptr;
    for (const GraphNode * mm : mms) {
        for (const GraphNode * c : graph.index().consumers(mm->output)) {
            if (c != nullptr && c->op == GGML_OP_CONCAT && c->inputs.size() == 2) {
                const GraphNode * other = graph.index().producer(c->inputs[c->inputs[0] == mm->output ? 1 : 0]);
                const bool        first = c->inputs[0] == mm->output;
                if (other != nullptr && other->op == GGML_OP_MUL_MAT && other->inputs[1] == x->id) {
                    (first ? q : kk) = mm;
                } else if (first && graph.index().consumers(mm->output).size() == 1) {
                    v1   = mm;
                    vcat = c;
                }
            }
        }
    }
    if (q == nullptr || kk == nullptr || v1 == nullptr || vcat == nullptr) {
        return decline("q / k / v1 roles");
    }
    const GraphNode * v2 = graph.index().producer(vcat->inputs[1]);
    if (v2 == nullptr || v2->op != GGML_OP_MUL_MAT || only_consumer(graph, v2->output) != vcat) {
        return decline("v2");
    }
    const GraphNode * prev_cont = graph.index().producer(alias_source(graph, v2->inputs[1]));
    if (prev_cont == nullptr || prev_cont->op != GGML_OP_CONT) {
        return decline("prev cont");
    }
    const Value * prev = f32_vec(graph, alias_source(graph, prev_cont->inputs[0]), k);
    const Value * wq = q4k_weight(graph, q, k), * wk = q4k_weight(graph, kk, k), * wv1 = q4k_weight(graph, v1, k),
                * wv2 = q4k_weight(graph, v2, k);
    if (prev == nullptr || wq == nullptr || wk == nullptr || wv1 == nullptr || wv2 == nullptr ||
        wk->type != wq->type || wv1->type != wq->type || wv2->type != wq->type ||
        prev->storage == state->storage || !zaya_value_ready(context, prev)) {
        return decline("weights / prev");
    }
    const Value * qv = f32_vec(graph, q->output, wq->ne[1]);
    const Value * kv = f32_vec(graph, kk->output, wk->ne[1]);
    const Value * vv = f32_vec(graph, vcat->output, wv1->ne[1] + wv2->ne[1]);
    if (qv == nullptr || kv == nullptr || vv == nullptr || f32_vec(graph, v1->output, wv1->ne[1]) == nullptr ||
        vv->alias_source.value >= 0) {
        return decline("outputs");
    }
    // CONT(prev) must be read only by the V2 chain
    for (const GraphNode * c : graph.index().consumers(prev_cont->output)) {
        if (c == nullptr || (c != v2 && !is_layout_alias_node(graph, *c))) {
            return decline("prev cont consumers");
        }
    }
    // Vcur -> layout aliases -> SET_ROWS(V cache, row): write the f16 cache row too
    std::vector<const GraphNode *> v_nodes;
    const GraphNode *              vset = nullptr;
    {
        ValueId id = vcat->output;
        for (int i = 0; i < 8; ++i) {
            const GraphNode * c = only_consumer(graph, id);
            if (c == nullptr) {
                break;
            }
            if (c->op == GGML_OP_SET_ROWS) {
                vset = c->inputs.size() == 3 && c->inputs[0] == id ? c : nullptr;
                break;
            }
            if (!is_layout_alias_node(graph, *c)) {
                break;
            }
            v_nodes.push_back(c);
            id = c->output;
        }
    }
    const Value * v_idx   = vset != nullptr ? common_graph_value(graph, vset->inputs[1]) : nullptr;
    const Value * v_cache = vset != nullptr ? common_graph_value(graph, vset->output) : nullptr;
    const Value * v_rows  = vset != nullptr ? common_graph_value(graph, vset->inputs[0]) : nullptr;
    if (vset == nullptr || v_idx == nullptr || v_idx->type != GGML_TYPE_I64 || v_idx->element_count != 1 ||
        v_cache == nullptr || v_cache->type != GGML_TYPE_F16 || !v_cache->contiguous ||
        v_cache->ne[0] != vv->element_count || v_rows == nullptr || v_rows->element_count != vv->element_count ||
        v_rows->storage_offset != vv->storage_offset) {
        vset = nullptr;
        v_nodes.clear();
    } else {
        v_nodes.push_back(vset);
    }
    std::vector<const GraphNode *> nodes = { norm, mul, q, kk, v1, v2, vcat, state_cont, cpy, prev_cont };
    nodes.insert(nodes.end(), v_nodes.begin(), v_nodes.end());
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return decline("covered");
        }
    }
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &eps->eps, sizeof(eps_bits));
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kQkvKernels[zaya_weight_index(wq->type)]));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("input_size", k);
    p.emplace("q_rows", wq->ne[1]);
    p.emplace("k_rows", wk->ne[1]);
    p.emplace("v1_rows", wv1->ne[1]);
    p.emplace("v2_rows", wv2->ne[1]);
    p.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    p.emplace("total_rows", wq->ne[1] + wk->ne[1] + wv1->ne[1] + wv2->ne[1]);
    p.emplace("v_row", vset != nullptr ? v_cache->ne[0] : 0);
    for (const Value * v : { h, norm_w, prev, wq, wk, wv1, wv2, x, state, qv, kv, vv }) {
        dispatch.bindings.push_back({ v->id, 0, v->byte_count });
    }
    if (vset != nullptr) {
        dispatch.bindings.push_back({ v_idx->id, 0, v_idx->byte_count });
        dispatch.bindings.push_back({ v_cache->id, 0, v_cache->byte_count });
    } else {  // never read or written with v_row 0
        dispatch.bindings.push_back({ h->id, 0, h->byte_count });
        const ValueId scratch(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
        match.transients.push_back({ scratch, "hip.zaya_qkv.vcache_unused", 256, 256 });
        dispatch.bindings.push_back({ scratch, 0, 256 });
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_zaya_qkv_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("zaya_qkv_decode")) {
        return;
    }
    for (const char * kQkvKernel : kQkvKernels) {
    register_checked_hip_kernel({ kQkvKernel,
                          "zaya_qkv_decode",
                          { { "h", ResourceAccess::Read },
                            { "norm_weight", ResourceAccess::Read },
                            { "prev", ResourceAccess::Read },
                            { "wq", ResourceAccess::Read },
                            { "wk", ResourceAccess::Read },
                            { "wv1", ResourceAccess::Read },
                            { "wv2", ResourceAccess::Read },
                            { "x", ResourceAccess::Write },
                            { "state", ResourceAccess::Write },
                            { "q", ResourceAccess::Write },
                            { "k", ResourceAccess::Write },
                            { "v", ResourceAccess::Write },
                            { "v_index", ResourceAccess::Read },
                            { "v_cache", ResourceAccess::Write } },
                          { "input_size", "q_rows", "k_rows", "v1_rows", "v2_rows", "eps_bits", "v_row" },
                          { "total_rows" },
                          launch_qkv });
    }
    registry.add({ "hip.zaya_qkv", GGML_OP_RMS_NORM, DispatchMatchKind::Fused, 780, DispatchSource::Common,
                   match_qkv });
}

}  // namespace ggml::hrx
