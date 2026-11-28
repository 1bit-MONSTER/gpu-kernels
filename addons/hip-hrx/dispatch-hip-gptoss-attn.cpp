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

// One-token gpt-oss matchers around the attention and the MoE router:
//
//   hip.gptoss.qkv     RMS_NORM -> MUL(norm_w) -> 3 x (MUL_MAT Q8_0 + ADD bias)        8 nodes -> 1
//                      (kernels/gptoss_qkv_decode.hip)
//   hip.gptoss.router  [ADD residual] -> RMS_NORM -> MUL(norm_w) -> MUL_MAT f32 router -> ADD bias
//                      -> ARGSORT desc -> GET_ROWS(top used) -> SOFT_MAX              up to 8 nodes -> 1
//                      (kernels/gptoss_router_decode.hip)
//   hip.gptoss.attn_sink  FLASH_ATTN_EXT with sinks, one token, head size 64, f16 K/V
//                      (kernels/gptoss_attn_sink_decode.hip; replaces FlashAttention + the sink
//                      rescale dispatch)
//
// Rooted at the first node of each chain, so every input is produced before the dispatch.
// GGML_HRX_DISABLE_DISPATCH=hip.gptoss turns them off (with hip.gptoss_moe).

#include "hip-hrx-addon.h"
#include "hip-node-sources.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kQkvKernel    = hip_kernel_ref("gptoss_qkv_q8_0_f32");
constexpr KernelCatalogRef kRouterKernel = hip_kernel_ref("gptoss_router_f32");
constexpr int64_t          kQkvGroupRows = 16;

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

const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
    return consumers.size() == 1 ? consumers.front() : nullptr;
}

// Bind a graph value by its own id: transient views resolve to their root + offset, and external
// values (KV cache views, graph inputs) keep the identity HRX tracks their writes under.
DispatchBinding source(const Value * value) {
    return DispatchBinding{ value->id, 0, value->byte_count };
}

bool f32_vector(const Value * v, int64_t n) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n && v->ne[0] == n;
}

bool is_weight(const Graph & graph, const Value * v) {
    return v != nullptr && graph.index().producer(v->id) == nullptr;
}

uint32_t float_bits(float v) {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

// RMS_NORM(x) -> MUL(., norm_w [k]); returns the MUL node
const GraphNode * norm_mul(const Graph & graph, const GraphNode * rms, int64_t k, const Value ** norm_w, float * eps) {
    if (rms == nullptr || rms->op != GGML_OP_RMS_NORM || rms->inputs.size() != 1) {
        return nullptr;
    }
    const RmsNormParams * params = op_params_as<RmsNormParams>(rms->params);
    const GraphNode *     mul    = only_consumer(graph, rms->output);
    if (params == nullptr || mul == nullptr || !common_binary_node_is_mul(*mul) || mul->inputs[0] != rms->output) {
        return nullptr;
    }
    const Value * w = common_graph_value(graph, mul->inputs[1]);
    if (!f32_vector(w, k) || !is_weight(graph, w) || !f32_vector(common_graph_value(graph, rms->output), k) ||
        !f32_vector(common_graph_value(graph, mul->output), k)) {
        return nullptr;
    }
    *norm_w = w;
    *eps    = params->eps;
    return mul;
}

// ---- QKV --------------------------------------------------------------------------------

struct Projection {
    const GraphNode * mm   = nullptr;
    const GraphNode * add  = nullptr;
    const Value *     w    = nullptr;
    const Value *     bias = nullptr;
    const Value *     out  = nullptr;
};

bool projection(const Graph & graph, const GraphNode * mm, ValueId xn, int64_t k, Projection & p) {
    if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->inputs.size() != 2 || mm->inputs[1] != xn) {
        return false;
    }
    const MulMatParams * params = op_params_as<MulMatParams>(mm->params);
    if (params != nullptr && params->hint != 0) {
        return false;
    }
    const Value * w = common_graph_value(graph, mm->inputs[0]);
    if (w == nullptr || w->type != GGML_TYPE_Q8_0 || w->alias_source.value >= 0 || !w->contiguous || w->ne[0] != k ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->ne[1] < kQkvGroupRows || w->ne[1] % kQkvGroupRows != 0 ||
        w->ne[1] > (1 << 20)) {
        return false;
    }
    const int64_t     n   = w->ne[1];
    const GraphNode * add = only_consumer(graph, mm->output);
    if (!f32_vector(common_graph_value(graph, mm->output), n) || add == nullptr || !common_binary_node_is_add(*add) ||
        add->inputs[0] != mm->output) {
        return false;
    }
    const Value * bias = common_graph_value(graph, add->inputs[1]);
    const Value * out  = common_graph_value(graph, add->output);
    if (!f32_vector(bias, n) || !is_weight(graph, bias) || !f32_vector(out, n) || out->alias_source.value >= 0) {
        return false;
    }
    p = { mm, add, w, bias, out };
    return true;
}

// workgroups of the QKV kernel (each loops over 16-row tiles); GGML_HRX_GPTOSS_QKV_GROUPS overrides
int64_t qkv_groups() {
    static const int64_t groups = [] {
        const char * env = std::getenv("GGML_HRX_GPTOSS_QKV_GROUPS");
        const long   v   = env != nullptr ? std::strtol(env, nullptr, 10) : 0;
        return v > 0 ? static_cast<int64_t>(v) : int64_t{ 40 };
    }();
    return groups;
}

bool launch_qkv(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto rows   = parameters.find("rows");
    const auto groups = parameters.find("groups");
    if (rows == parameters.end() || groups == parameters.end() || rows->second <= 0 || groups->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(std::min(rows->second / kQkvGroupRows, groups->second)), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_qkv(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * rms   = context.root_node;
    if (!graph.has_index() || rms == nullptr || rms->op != GGML_OP_RMS_NORM || rms->inputs.size() != 1) {
        return false;
    }
    const Value * x = common_graph_value(graph, rms->inputs[0]);
    if (x == nullptr || x->type != GGML_TYPE_F32 || !x->contiguous || x->element_count != x->ne[0]) {
        return false;
    }
    const int64_t k = x->ne[0];
    if (k < 64 || k % 64 != 0 || k > 4096) {  // kMaxK of the kernel's LDS row
        return false;
    }
    const Value *     norm_w = nullptr;
    float             eps    = 0.0f;
    const GraphNode * mul    = norm_mul(graph, rms, k, &norm_w, &eps);
    if (mul == nullptr) {
        return false;
    }
    const std::vector<const GraphNode *> & users = graph.index().consumers(mul->output);
    if (users.size() != 3) {
        return false;
    }
    Projection p[3];
    for (int i = 0; i < 3; ++i) {
        if (!projection(graph, users[i], mul->output, k, p[i])) {
            return false;
        }
    }
    // q / k / v in graph order (build_qkv adds Q, K, V)
    size_t idx[3];
    for (int i = 0; i < 3; ++i) {
        if (!graph.index().node_index(p[i].mm, idx[i])) {
            return false;
        }
    }
    for (int i = 0; i < 3; ++i) {
        for (int j = i + 1; j < 3; ++j) {
            if (idx[j] < idx[i]) {
                std::swap(idx[i], idx[j]);
                std::swap(p[i], p[j]);
            }
        }
    }
    if (!ready(context, x->id)) {
        return false;
    }
    for (int i = 0; i < 3; ++i) {
        if (!disjoint(*p[i].out, *x)) {
            return false;
        }
        for (int j = i + 1; j < 3; ++j) {
            if (!disjoint(*p[i].out, *p[j].out)) {
                return false;
            }
        }
    }
    std::vector<const GraphNode *> nodes = { rms, mul };
    for (int i = 0; i < 3; ++i) {
        nodes.push_back(p[i].mm);
        nodes.push_back(p[i].add);
    }
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kQkvKernel);
    auto & params   = dispatch.kernel.integer_parameters;
    params.emplace("k", k);
    params.emplace("nq", p[0].w->ne[1]);
    params.emplace("nk", p[1].w->ne[1]);
    params.emplace("nv", p[2].w->ne[1]);
    params.emplace("flags", 1);
    params.emplace("eps_bits", float_bits(eps));
    params.emplace("rows", p[0].w->ne[1] + p[1].w->ne[1] + p[2].w->ne[1]);
    params.emplace("groups", qkv_groups());
    for (int i = 0; i < 3; ++i) {
        dispatch.bindings.push_back({ p[i].w->id, 0, p[i].w->byte_count });
    }
    for (int i = 0; i < 3; ++i) {
        dispatch.bindings.push_back({ p[i].bias->id, 0, p[i].bias->byte_count });
    }
    dispatch.bindings.push_back(source(x));
    dispatch.bindings.push_back({ norm_w->id, 0, norm_w->byte_count });
    for (int i = 0; i < 3; ++i) {
        dispatch.bindings.push_back({ p[i].out->id, 0, p[i].out->byte_count });
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// ---- router -----------------------------------------------------------------------------

// follow layout aliases (RESHAPE / VIEW at offset 0) back to their source value
ValueId alias_source_of(const Graph & graph, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr || !is_layout_alias_node(graph, *producer) || producer->inputs.empty()) {
            return id;
        }
        const Value * v   = common_graph_value(graph, id);
        const Value * src = common_graph_value(graph, producer->inputs[0]);
        if (v == nullptr || src == nullptr || v->storage_offset != src->storage_offset) {
            return id;
        }
        id = producer->inputs[0];
    }
    return id;
}

bool launch_router(const std::map<std::string, int64_t> &, HipLaunchGeometry & geometry) {
    geometry.workgroup_count = { 1, 1, 1 };
    geometry.workgroup_size  = { 1024, 1, 1 };
    return true;
}

bool match_router(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (!graph.has_index() || root == nullptr) {
        return false;
    }
    const GraphNode * add = nullptr;
    const GraphNode * rms = nullptr;
    if (root->op == GGML_OP_ADD) {
        if (!common_binary_node_is_add(*root)) {
            return false;
        }
        add = root;
        for (const GraphNode * c : graph.index().consumers(root->output)) {
            if (c != nullptr && c->op == GGML_OP_RMS_NORM) {
                rms = c;
            }
        }
    } else if (root->op == GGML_OP_RMS_NORM) {
        rms = root;
    }
    if (rms == nullptr || rms->inputs.size() != 1) {
        return false;
    }
    const Value * x = common_graph_value(graph, rms->inputs[0]);
    if (x == nullptr || x->type != GGML_TYPE_F32 || !x->contiguous || x->element_count != x->ne[0]) {
        return false;
    }
    const int64_t k = x->ne[0];
    if (k < 4 || k % 4 != 0 || k > 4096) {
        return false;
    }
    const Value * a = x;
    const Value * b = x;
    if (add != nullptr) {
        a = common_graph_value(graph, add->inputs[0]);
        b = common_graph_value(graph, add->inputs[1]);
        if (!f32_vector(a, k) || !f32_vector(b, k) || add->output != x->id) {
            return false;
        }
    }
    const Value *     norm_w = nullptr;
    float             eps    = 0.0f;
    const GraphNode * mul    = norm_mul(graph, rms, k, &norm_w, &eps);
    if (mul == nullptr) {
        return false;
    }
    const Value * xn = common_graph_value(graph, mul->output);
    // the router MUL_MAT among xn's consumers (the expert MUL_MAT_IDs read it through a reshape)
    const GraphNode * mm = nullptr;
    for (const GraphNode * c : graph.index().consumers(xn->id)) {
        if (c != nullptr && c->op == GGML_OP_MUL_MAT && c->inputs.size() == 2 && c->inputs[1] == xn->id) {
            const Value * w = common_graph_value(graph, c->inputs[0]);
            if (w != nullptr && w->type == GGML_TYPE_F32 && is_weight(graph, w)) {
                mm = c;
            }
        }
    }
    if (mm == nullptr) {
        return false;
    }
    const Value * rw = common_graph_value(graph, mm->inputs[0]);
    const int64_t e  = rw->ne[1];
    if (!rw->contiguous || rw->ne[0] != k || rw->ne[2] != 1 || rw->ne[3] != 1 || e < 2 || e > 1024 ||
        !f32_vector(common_graph_value(graph, mm->output), e)) {
        return false;
    }
    const GraphNode * badd = only_consumer(graph, mm->output);
    if (badd == nullptr || !common_binary_node_is_add(*badd) || badd->inputs[0] != mm->output) {
        return false;
    }
    const Value * rb    = common_graph_value(graph, badd->inputs[1]);
    const Value * probs = common_graph_value(graph, badd->output);
    if (!f32_vector(rb, e) || !is_weight(graph, rb) || !f32_vector(probs, e)) {
        return false;
    }
    // probs -> ARGSORT (desc) and -> RESHAPE -> GET_ROWS(., top-k view of the argsort)
    const GraphNode * argsort  = nullptr;
    const GraphNode * get_rows = nullptr;
    for (const GraphNode * c : graph.index().consumers(probs->id)) {
        if (c == nullptr) {
            return false;
        }
        if (c->op == GGML_OP_ARGSORT) {
            argsort = c;
        } else if (is_layout_alias_node(graph, *c)) {
            for (const GraphNode * g : graph.index().consumers(c->output)) {
                if (g != nullptr && g->op == GGML_OP_GET_ROWS) {
                    get_rows = g;
                }
            }
        } else {
            return false;
        }
    }
    if (argsort == nullptr || get_rows == nullptr || argsort->inputs.size() != 1 || get_rows->inputs.size() != 2) {
        return false;
    }
    const ArgsortParams * ap    = op_params_as<ArgsortParams>(argsort->params);
    const Value *         order = common_graph_value(graph, argsort->output);
    if (ap == nullptr || ap->order != GGML_SORT_ORDER_DESC || order == nullptr || order->type != GGML_TYPE_I32 ||
        !order->contiguous || order->element_count != e || alias_source_of(graph, get_rows->inputs[0]) != probs->id ||
        alias_source_of(graph, get_rows->inputs[1]) != order->id) {
        return false;
    }
    const Value * selected = common_graph_value(graph, get_rows->inputs[1]);
    const int64_t used     = selected != nullptr ? selected->ne[0] : 0;
    if (used < 1 || used > 32 || used > e || selected->element_count != used) {
        return false;
    }
    // GET_ROWS -> RESHAPE -> SOFT_MAX (no mask, scale 1)
    const GraphNode * sm = nullptr;
    ValueId           cur = get_rows->output;
    for (int depth = 0; depth < 4 && sm == nullptr; ++depth) {
        const GraphNode * c = only_consumer(graph, cur);
        if (c == nullptr) {
            return false;
        }
        if (c->op == GGML_OP_SOFT_MAX) {
            sm = c;
        } else if (is_layout_alias_node(graph, *c)) {
            cur = c->output;
        } else {
            return false;
        }
    }
    if (sm == nullptr || sm->inputs.size() != 1) {
        return false;
    }
    const SoftMaxParams * sp      = op_params_as<SoftMaxParams>(sm->params);
    const Value *         weights = common_graph_value(graph, sm->output);
    if (sp == nullptr || sp->scale != 1.0f || sp->max_bias != 0.0f || weights == nullptr ||
        weights->type != GGML_TYPE_F32 || !weights->contiguous || weights->element_count != used) {
        return false;
    }
    if (!ready(context, a->id) || !ready(context, b->id)) {
        return false;
    }
    const Value * sum = add != nullptr ? common_graph_value(graph, add->output) : nullptr;
    if (sum != nullptr && ((!disjoint(*sum, *a) && sum->storage_offset != a->storage_offset) ||
                           (!disjoint(*sum, *b) && sum->storage_offset != b->storage_offset))) {
        return false;
    }
    for (const Value * out : { xn, order, weights }) {
        if (!disjoint(*out, *a) || !disjoint(*out, *b) || (sum != nullptr && !disjoint(*out, *sum))) {
            return false;
        }
    }
    if (!disjoint(*xn, *order) || !disjoint(*xn, *weights) || !disjoint(*order, *weights)) {
        return false;
    }
    std::vector<const GraphNode *> nodes;
    if (add != nullptr) {
        nodes.push_back(add);
    }
    for (const GraphNode * n : { rms, mul, mm, badd, argsort, get_rows, sm }) {
        nodes.push_back(n);
    }
    for (const GraphNode * node : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            match.covered_nodes.clear();
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kRouterKernel);
    auto & params   = dispatch.kernel.integer_parameters;
    params.emplace("k", k);
    params.emplace("experts", e);
    params.emplace("used", used);
    params.emplace("flags", add != nullptr ? 1 : 0);
    params.emplace("eps_bits", float_bits(eps));
    dispatch.bindings.push_back(source(a));
    dispatch.bindings.push_back(source(b));
    dispatch.bindings.push_back({ norm_w->id, 0, norm_w->byte_count });
    dispatch.bindings.push_back({ rw->id, 0, rw->byte_count });
    dispatch.bindings.push_back({ rb->id, 0, rb->byte_count });
    dispatch.bindings.push_back(sum != nullptr ? DispatchBinding{ sum->id, 0, sum->byte_count }
                                               : DispatchBinding{ xn->id, 0, xn->byte_count });  // unwritten w/o flag
    dispatch.bindings.push_back({ xn->id, 0, xn->byte_count });
    dispatch.bindings.push_back({ order->id, 0, order->byte_count });
    dispatch.bindings.push_back({ weights->id, 0, weights->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// ---- attention with sinks -------------------------------------------------------------

constexpr KernelCatalogRef kAttnSinkKernel = hip_kernel_ref("gptoss_attn_sink_decode_d64");
constexpr int64_t          kAttnMaxSplits  = 128;
constexpr int64_t          kAttnPartial    = 66;  // floats per (head, split)

// positions per split; GGML_HRX_GPTOSS_FA_SPAN overrides
int64_t attn_span() {
    static const int64_t span = [] {
        const char * env = std::getenv("GGML_HRX_GPTOSS_FA_SPAN");
        const long   v   = env != nullptr ? std::strtol(env, nullptr, 10) : 0;
        return v >= 32 ? static_cast<int64_t>(v) : int64_t{ 1024 };
    }();
    return span;
}

bool launch_attn_sink(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto kv     = parameters.find("kv_heads");
    const auto group  = parameters.find("group");
    const auto splits = parameters.find("splits");
    if (kv == parameters.end() || group == parameters.end() || splits == parameters.end() || kv->second <= 0 ||
        group->second <= 0 || group->second > 8 || splits->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(kv->second), static_cast<uint32_t>(splits->second), 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_attn_sink(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * fa    = context.root_node;
    // q, k, v, mask and sinks in src[0..4] (hip-node-sources.h)
    if (!graph.has_index() || fa == nullptr || fa->op != GGML_OP_FLASH_ATTN_EXT ||
        !node_sources_end_at(graph, *fa, 5)) {
        return false;
    }
    const FlashAttnExtParams * params = op_params_as<FlashAttnExtParams>(fa->params);
    const Value *              q      = node_source(graph, *fa, 0);
    const Value *              k      = node_source(graph, *fa, 1);
    const Value *              v      = node_source(graph, *fa, 2);
    const Value *              mask   = node_source(graph, *fa, 3);
    const Value *              sinks  = node_source(graph, *fa, 4);
    const Value *              out    = common_graph_value(graph, fa->output);
    if (params == nullptr || q == nullptr || k == nullptr || v == nullptr || mask == nullptr || sinks == nullptr ||
        out == nullptr || params->max_bias != 0.0f || params->logit_softcap != 0.0f) {
        return false;
    }
    const int64_t heads    = q->ne[2];
    const int64_t kv_heads = k->ne[2];
    if (q->type != GGML_TYPE_F32 || q->ne[0] != 64 || q->ne[1] != 1 || q->ne[3] != 1 || q->nb[0] != 4 ||
        k->type != GGML_TYPE_F16 || k->ne[0] != 64 || k->nb[0] != 2 || k->ne[3] != 1 || v->type != GGML_TYPE_F16 ||
        v->ne[0] != 64 || v->nb[0] != 2 || v->ne[2] != kv_heads || v->ne[1] != k->ne[1] || v->ne[3] != 1 ||
        kv_heads < 1 || heads % kv_heads != 0 || heads / kv_heads > 8 || mask->type != GGML_TYPE_F16 ||
        mask->nb[0] != 2 || sinks->type != GGML_TYPE_F32 || !sinks->contiguous || sinks->element_count != heads ||
        out->type != GGML_TYPE_F32 || !out->contiguous || out->ne[0] != 64 || out->ne[1] != heads ||
        out->element_count != 64 * heads || out->alias_source.value >= 0) {
        return false;
    }
    const int64_t key_count = mask->ne[0];
    if (key_count < 1 || key_count > k->ne[1]) {
        return false;
    }
    // 16-byte loads of Q rows and K / V pieces
    if (q->nb[2] % 16 != 0 || q->storage_offset % 16 != 0 || k->nb[1] % 16 != 0 || k->nb[2] % 16 != 0 ||
        k->storage_offset % 16 != 0 || v->nb[1] % 16 != 0 || v->nb[2] % 16 != 0 || v->storage_offset % 16 != 0 ||
        out->storage_offset % 16 != 0) {
        return false;
    }
    for (const Value * in : { q, k, v, mask, sinks }) {
        if (!disjoint(*in, *out)) {
            return false;
        }
    }
    for (ValueId id : fa->inputs) {
        if (!ready(context, id)) {
            return false;
        }
    }
    // the current token's K cell: the indices of the SET_ROWS that wrote this K cache before the attention
    const Value * anchor = nullptr;
    {
        size_t fa_index = 0;
        graph.index().node_index(fa, fa_index);
        const std::vector<GraphNode> & nodes = graph.nodes();
        for (size_t i = fa_index; i-- > 0 && i + 64 > fa_index;) {
            const GraphNode & n = nodes[i];
            if (n.op == GGML_OP_SET_ROWS && n.inputs.size() == 3 && graph.values().same_storage(n.output, k->id)) {
                anchor = common_graph_value(graph, n.inputs[1]);
                break;
            }
        }
    }
    if (anchor == nullptr || anchor->type != GGML_TYPE_I64 || anchor->element_count != 1) {
        return false;
    }
    const int64_t splits = std::min<int64_t>(kAttnMaxSplits, std::max<int64_t>(1, (key_count + attn_span() - 1) / attn_span()));
    if (attn_span() % 128 != 0) {
        return false;
    }
    uint32_t      scale_bits = float_bits(params->scale);

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kAttnSinkKernel);
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("key_count", key_count);
    p.emplace("heads", heads);
    p.emplace("kv_heads", kv_heads);
    p.emplace("splits", splits);
    // fixed logical span per split (a multiple of 8 waves x 16 keys) unless the split count is capped
    const int64_t span = std::max<int64_t>(attn_span(), (key_count + kAttnMaxSplits - 1) / kAttnMaxSplits + 127) / 128 * 128;
    p.emplace("span", span);
    p.emplace("q_head_stride", static_cast<int64_t>(q->nb[2] / 4));
    p.emplace("k_pos_stride", static_cast<int64_t>(k->nb[1] / 2));
    p.emplace("k_head_stride", static_cast<int64_t>(k->nb[2] / 2));
    p.emplace("v_pos_stride", static_cast<int64_t>(v->nb[1] / 2));
    p.emplace("v_head_stride", static_cast<int64_t>(v->nb[2] / 2));
    p.emplace("scale_bits", scale_bits);
    p.emplace("group", heads / kv_heads);
    // split-K scratch only when there is more than one split (unused, and not requested, otherwise)
    ValueId partial = out->id;
    ValueId counter = out->id;
    size_t  partial_bytes = out->byte_count;
    size_t  counter_bytes = out->byte_count;
    if (splits > 1) {
        partial = ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                          static_cast<int32_t>(match.completion_counter_requests.size()));
        partial_bytes = static_cast<size_t>(heads * kAttnMaxSplits * kAttnPartial) * sizeof(float);
        match.transients.push_back({ partial, "gptoss.attn_sink.partial", partial_bytes, 256 });
        counter = ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                          static_cast<int32_t>(match.completion_counter_requests.size()));
        counter_bytes = static_cast<size_t>(kv_heads) * sizeof(uint32_t);
        match.completion_counter_requests.push_back(
            { counter, "gptoss.attn_sink.completion_counter", static_cast<uint32_t>(kv_heads) });
    }
    dispatch.bindings.push_back(source(q));
    dispatch.bindings.push_back(source(k));
    dispatch.bindings.push_back(source(v));
    dispatch.bindings.push_back(source(mask));
    dispatch.bindings.push_back({ sinks->id, 0, sinks->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    dispatch.bindings.push_back({ partial, 0, partial_bytes });
    dispatch.bindings.push_back({ counter, 0, counter_bytes });
    dispatch.bindings.push_back(source(anchor));
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_gptoss_attn_dispatch(DispatchRegistryBuilder & registry) {
    if (hip_code_object_embedded("gptoss_qkv_decode")) {
        register_checked_hip_kernel({ "gptoss_qkv_q8_0_f32",
                              "gptoss_qkv_decode",
                              { { "wq", ResourceAccess::Read },
                                { "wk", ResourceAccess::Read },
                                { "wv", ResourceAccess::Read },
                                { "bq", ResourceAccess::Read },
                                { "bk", ResourceAccess::Read },
                                { "bv", ResourceAccess::Read },
                                { "x", ResourceAccess::Read },
                                { "norm_w", ResourceAccess::Read },
                                { "yq", ResourceAccess::Write },
                                { "yk", ResourceAccess::Write },
                                { "yv", ResourceAccess::Write } },
                              { "k", "nq", "nk", "nv", "flags", "eps_bits" },
                              { "rows", "groups" },
                              launch_qkv });
        registry.add({ "hip.gptoss.qkv", GGML_OP_RMS_NORM, DispatchMatchKind::Fused, 260, DispatchSource::Common,
                       match_qkv });
    }
    if (hip_code_object_embedded("gptoss_router_decode")) {
        register_checked_hip_kernel({ "gptoss_router_f32",
                              "gptoss_router_decode",
                              { { "a", ResourceAccess::Read },
                                { "b", ResourceAccess::Read },
                                { "norm_w", ResourceAccess::Read },
                                { "router_w", ResourceAccess::Read },
                                { "router_b", ResourceAccess::Read },
                                { "sum", ResourceAccess::Write },
                                { "xn", ResourceAccess::Write },
                                { "order", ResourceAccess::Write },
                                { "weights", ResourceAccess::Write } },
                              { "k", "experts", "used", "flags", "eps_bits" },
                              {},
                              launch_router });
        registry.add({ "hip.gptoss.router.add", GGML_OP_ADD, DispatchMatchKind::Fused, 260, DispatchSource::Common,
                       match_router });
        registry.add({ "hip.gptoss.router.norm", GGML_OP_RMS_NORM, DispatchMatchKind::Fused, 259,
                       DispatchSource::Common, match_router });
    }
    if (hip_code_object_embedded("gptoss_attn_sink_decode")) {
        register_checked_hip_kernel({ "gptoss_attn_sink_decode_d64",
                              "gptoss_attn_sink_decode",
                              { { "q", ResourceAccess::Read },
                                { "k", ResourceAccess::Read },
                                { "v", ResourceAccess::Read },
                                { "mask", ResourceAccess::Read },
                                { "sinks", ResourceAccess::Read },
                                { "out", ResourceAccess::Write },
                                { "partial", ResourceAccess::ReadWrite },
                                { "counter", ResourceAccess::ReadWrite },
                                { "anchor", ResourceAccess::Read } },
                              { "key_count", "heads", "kv_heads", "splits", "span", "q_head_stride", "k_pos_stride",
                                "k_head_stride", "v_pos_stride", "v_head_stride", "scale_bits" },
                              { "kv_heads", "group", "splits" },
                              launch_attn_sink });
        registry.add({ "hip.gptoss.attn_sink", GGML_OP_FLASH_ATTN_EXT, DispatchMatchKind::Fused, 260,
                       DispatchSource::Common, match_attn_sink });
    }
}

}  // namespace ggml::hrx
