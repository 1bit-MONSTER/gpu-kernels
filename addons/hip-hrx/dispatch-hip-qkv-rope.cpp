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

// One-token Qwen3-style attention input block -> qkv_rope_decode_* (kernels/qkv_rope_decode.hip):
//
//   Q: MUL_MAT(Wq, x) -> RESHAPE [128, Hq, 1] -> RMS_NORM -> MUL(q_norm) -> ROPE(NEOX, 128 dims)
//   K: MUL_MAT(Wk, x) -> RESHAPE [128, Hkv, 1] -> RMS_NORM -> MUL(k_norm) -> ROPE -> layout* -> SET_ROWS(k cache)
//   V: MUL_MAT(Wv, x) -> layout* -> SET_ROWS(v cache)
//
// all reading the same x, with Wq/Wk/Wv unmodified GGUF Q4_K, Q6_K or Q4_1, f16 caches, one token. The
// whole block becomes one dispatch (it was eight on Qwen3-0.6B: three projections, two norms, two
// ropes and the V cache write). Root: whichever of the three projections comes first in the
// graph; every other node of the block comes after it, and their inputs (positions, cache indices,
// norm weights, caches) are graph inputs or weights. The activation is the block_q8_1_x4 copy of x
// (the rmsnorm_binary_q8_1_x4 alternate, or a standalone quantize).
//
// Priority 250: above llm.attention_qkv_matmul_postprocess (210), below the Loom Qwen3-MoE fused
// decode (qwen.attention_qkv_postprocess_fused_decode, 300, hidden 2048 / 32 + 4 heads only).
// GGML_HRX_DISABLE_DISPATCH=hip.qkv_rope turns it off; GGML_HRX_HIP_QKV_VARIANT=<symbol> picks a
// kernel variant (default: by shape, see chosen_variant).

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr int64_t kHead = 128;

struct Variant {
    const char * symbol;
    uint32_t     waves;
    uint32_t     rows_per_wave;
};

constexpr Variant kVariants[] = {
    { "qkv_rope_decode_w32r1", 32, 1 }, { "qkv_rope_decode_w8r1", 8, 1 },  { "qkv_rope_decode_w8r2", 8, 2 },
    { "qkv_rope_decode_w32r4", 32, 4 }, { "qkv_rope_decode_w16r2", 16, 2 },
};

// GGML_HRX_HIP_QKV_VARIANT, else by shape: one workgroup per head (w32r4) for K <= 1024 (Qwen3-0.6B,
// 18.1 vs 19.7 us DRAM-bound in tools/qkv-rope-bench), 32 rows per workgroup (w32r1) above it (Qwen3-4B
// 47.2 vs 54.7 us, 8B 70.8 vs 77.9 us).
const Variant & chosen_variant(int64_t K) {
    static const Variant * forced = [] {
        const char * env = std::getenv("GGML_HRX_HIP_QKV_VARIANT");
        for (const Variant & c : kVariants) {
            if (env != nullptr && std::strcmp(env, c.symbol) == 0) {
                return &c;
            }
        }
        return static_cast<const Variant *>(nullptr);
    }();
    if (forced != nullptr) {
        return *forced;
    }
    return K <= 1024 ? kVariants[3] : kVariants[0];
}

bool launch_qkv(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry, const Variant & v) {
    const auto hq  = parameters.find("Hq");
    const auto hkv = parameters.find("Hkv");
    if (hq == parameters.end() || hkv == parameters.end() || hq->second <= 0 || hkv->second <= 0) {
        return false;
    }
    const int64_t rows = (hq->second + 2 * hkv->second) * kHead;
    const int64_t per  = static_cast<int64_t>(v.waves * v.rows_per_wave);
    geometry.workgroup_count = { static_cast<uint32_t>(rows / per), 1, 1 };
    geometry.workgroup_size  = { 32u * v.waves, 1, 1 };
    return true;
}

bool launch_w32r1(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) { return launch_qkv(p, g, kVariants[0]); }
bool launch_w8r1(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) { return launch_qkv(p, g, kVariants[1]); }
bool launch_w8r2(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) { return launch_qkv(p, g, kVariants[2]); }
bool launch_w32r4(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) { return launch_qkv(p, g, kVariants[3]); }
bool launch_w16r2(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) { return launch_qkv(p, g, kVariants[4]); }

const Value * value_of(const Graph & graph, ValueId id) {
    return graph.values().find(id);
}

bool available(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// The only consumer of `id`, or nullptr.
const GraphNode * only_consumer(const Graph & graph, ValueId id) {
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(id);
    return consumers.size() == 1 ? consumers.front() : nullptr;
}

// No producer, or a producer (through layout aliases) that is already covered.
bool ready(const DispatchMatchContext & context, ValueId id) {
    for (int depth = 0; depth < 8; ++depth) {
        const GraphNode * producer = context.graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(context.graph, *producer)) {
            return !available(context, producer);
        }
        if (producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

bool weight_ok(const Value * w, int64_t k, int64_t n) {
    return w != nullptr && (w->type == GGML_TYPE_Q4_K || w->type == GGML_TYPE_Q6_K || w->type == GGML_TYPE_Q4_1) &&
           w->contiguous &&
           w->alias_source.value < 0 && w->ne[0] == k && w->ne[1] == n && w->ne[2] == 1 && w->ne[3] == 1;
}

struct Projection {
    const GraphNode * mm      = nullptr;
    const Value *     weight  = nullptr;
    int64_t           heads   = 0;
    // Q/K: reshape, rms, mul, rope; V: the layout chain to SET_ROWS
    const GraphNode * reshape = nullptr;
    const GraphNode * rms     = nullptr;
    const GraphNode * mul     = nullptr;
    const GraphNode * rope    = nullptr;
    const Value *     norm_w  = nullptr;
    const Value *     rope_out = nullptr;
    std::vector<const GraphNode *> layouts;  // rope (or mm) -> SET_ROWS
    const GraphNode * set_rows = nullptr;
    const Value *     index    = nullptr;
    const Value *     cache    = nullptr;
    float             eps      = 0.0f;
};

// Layout aliases from `id` to a SET_ROWS (single consumers all along).
bool match_publish(const Graph & graph, ValueId id, int64_t heads, Projection & p) {
    for (int depth = 0; depth < 4; ++depth) {
        const GraphNode * next = only_consumer(graph, id);
        if (next == nullptr) {
            return false;
        }
        if (next->op == GGML_OP_SET_ROWS) {
            if (next->inputs.size() != 3 || next->inputs[0] != id) {
                return false;
            }
            const Value * src   = value_of(graph, id);
            const Value * index = value_of(graph, next->inputs[1]);
            const Value * cache = value_of(graph, next->inputs[2]);
            if (src == nullptr || index == nullptr || cache == nullptr || src->type != GGML_TYPE_F32 ||
                src->element_count != heads * kHead || src->ne[0] != heads * kHead ||
                (index->type != GGML_TYPE_I64 && index->type != GGML_TYPE_I32) || index->element_count != 1 ||
                cache->type != GGML_TYPE_F16 || cache->nb[0] != 2) {
                return false;
            }
            // [128 heads, rows] or [128, rows, heads]
            const bool flat  = cache->ne[0] == heads * kHead && cache->ne[2] == 1 && cache->ne[3] == 1;
            const bool split = cache->ne[0] == kHead && cache->ne[2] == heads && cache->ne[3] == 1;
            if ((!flat && !split) || cache->ne[1] < 1 || cache->nb[1] % 2 != 0 || (split && cache->nb[2] % 2 != 0)) {
                return false;
            }
            p.set_rows = next;
            p.index    = index;
            p.cache    = cache;
            return true;
        }
        if (!is_layout_alias_node(graph, *next)) {
            return false;
        }
        p.layouts.push_back(next);
        id = next->output;
    }
    return false;
}

// MUL_MAT -> RESHAPE -> RMS_NORM -> MUL(norm weight) -> ROPE; `heads` from the reshape.
bool match_norm_rope(const Graph & graph, const GraphNode * mm, Projection & p) {
    const GraphNode * reshape = only_consumer(graph, mm->output);
    if (reshape == nullptr || reshape->op != GGML_OP_RESHAPE || reshape->inputs.size() != 1) {
        return false;
    }
    const Value * shaped = value_of(graph, reshape->output);
    if (shaped == nullptr || shaped->type != GGML_TYPE_F32 || shaped->ne[0] != kHead || shaped->ne[2] != 1 ||
        shaped->ne[3] != 1 || !shaped->contiguous) {
        return false;
    }
    const GraphNode * rms = only_consumer(graph, reshape->output);
    if (rms == nullptr || rms->op != GGML_OP_RMS_NORM || rms->inputs.size() != 1) {
        return false;
    }
    const RmsNormParams * rp = op_params_as<RmsNormParams>(rms->params);
    if (rp == nullptr || !(rp->eps > 0.0f) || !std::isfinite(rp->eps)) {
        return false;
    }
    const GraphNode * mul = only_consumer(graph, rms->output);
    if (mul == nullptr || mul->op != GGML_OP_MUL || mul->inputs.size() != 2) {
        return false;
    }
    const ValueId wid = mul->inputs[0] == rms->output ? mul->inputs[1] : mul->inputs[0];
    if ((mul->inputs[0] == rms->output) == (mul->inputs[1] == rms->output)) {
        return false;
    }
    const Value * nw = value_of(graph, wid);
    if (nw == nullptr || nw->type != GGML_TYPE_F32 || nw->element_count != kHead || nw->ne[0] != kHead ||
        !nw->contiguous) {
        return false;
    }
    const Value * mul_out = value_of(graph, mul->output);
    if (mul_out == nullptr || mul_out->type != GGML_TYPE_F32 || mul_out->ne[0] != kHead ||
        mul_out->ne[1] != shaped->ne[1] || mul_out->ne[2] != 1) {
        return false;
    }
    const GraphNode * rope = only_consumer(graph, mul->output);
    if (rope == nullptr || rope->op != GGML_OP_ROPE || rope->inputs.size() != 2 || rope->inputs[0] != mul->output) {
        return false;
    }
    const RopeParams * ro = op_params_as<RopeParams>(rope->params);
    if (ro == nullptr || ro->n_dims != kHead || ro->mode != GGML_ROPE_TYPE_NEOX || !std::isfinite(ro->freq_base) ||
        !(ro->freq_base > 0.0f) || !std::isfinite(ro->freq_scale) || !(ro->freq_scale > 0.0f) ||
        ro->ext_factor != 0.0f || ro->attn_factor != 1.0f) {
        return false;
    }
    const Value * pos = value_of(graph, rope->inputs[1]);
    const Value * out = value_of(graph, rope->output);
    if (pos == nullptr || pos->type != GGML_TYPE_I32 || pos->element_count != 1 || out == nullptr ||
        out->type != GGML_TYPE_F32 || !out->contiguous || out->alias_source.value >= 0 || out->ne[0] != kHead ||
        out->ne[1] != shaped->ne[1] || out->ne[2] != 1 || out->ne[3] != 1) {
        return false;
    }
    p.reshape  = reshape;
    p.rms      = rms;
    p.mul      = mul;
    p.rope     = rope;
    p.norm_w   = nw;
    p.rope_out = out;
    p.heads    = shaped->ne[1];
    p.eps      = rp->eps;
    return true;
}

bool same_rope(const GraphNode & a, const GraphNode & b) {
    const RopeParams * x = op_params_as<RopeParams>(a.params);
    const RopeParams * y = op_params_as<RopeParams>(b.params);
    return x != nullptr && y != nullptr && x->freq_base == y->freq_base && x->freq_scale == y->freq_scale &&
           a.inputs[1] == b.inputs[1];
}

void cache_strides(const Value & cache, uint32_t & row_stride, uint32_t & head_stride) {
    row_stride  = static_cast<uint32_t>(cache.nb[1] / 2);
    head_stride = cache.ne[0] == kHead ? static_cast<uint32_t>(cache.nb[2] / 2) : static_cast<uint32_t>(kHead);
}

bool match_qkv_rope(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (!graph.has_index() || root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const Value * x = value_of(graph, root->inputs[1]);
    if (x == nullptr || x->type != GGML_TYPE_F32 || !x->contiguous || x->ne[1] != 1 || x->ne[2] != 1 ||
        x->ne[3] != 1) {
        return false;
    }
    const int64_t K = x->ne[0];
    if (K < 256 || K % 256 != 0 || K > 65536) {
        return false;
    }
    // Classify every MUL_MAT reading x.
    Projection q, k, v;
    int        found = 0;
    for (const GraphNode * mm : graph.index().consumers(x->id)) {
        if (mm == nullptr || mm->op != GGML_OP_MUL_MAT || mm->inputs.size() != 2 || mm->inputs[1] != x->id) {
            continue;
        }
        const MulMatParams * mp = op_params_as<MulMatParams>(mm->params);
        if (mp != nullptr && mp->hint != 0) {
            return false;
        }
        if (!available(context, mm)) {
            return false;
        }
        Projection p;
        p.mm     = mm;
        p.weight = value_of(graph, mm->inputs[0]);
        const Value * out = value_of(graph, mm->output);
        if (p.weight == nullptr || out == nullptr || out->type != GGML_TYPE_F32 || !out->contiguous ||
            out->ne[1] != 1 || out->ne[0] % kHead != 0) {
            return false;
        }
        if (match_norm_rope(graph, mm, p)) {
            Projection pub = p;
            if (match_publish(graph, p.rope->output, p.heads, pub)) {
                if (k.mm != nullptr) {
                    return false;
                }
                k = std::move(pub);
            } else {
                if (q.mm != nullptr) {
                    return false;
                }
                q = std::move(p);
            }
        } else {
            p.heads = out->ne[0] / kHead;
            if (!match_publish(graph, mm->output, p.heads, p)) {
                return false;  // some other projection of x (not this block)
            }
            if (v.mm != nullptr) {
                return false;
            }
            v = std::move(p);
        }
        ++found;
    }
    if (found != 3 || q.mm == nullptr || k.mm == nullptr || v.mm == nullptr) {
        return false;
    }
    const int64_t Hq = q.heads, Hkv = k.heads;
    if (v.heads != Hkv || Hq < 1 || Hkv < 1 || Hq > 256 || Hkv > 256 || !weight_ok(q.weight, K, Hq * kHead) ||
        !weight_ok(k.weight, K, Hkv * kHead) || !weight_ok(v.weight, K, Hkv * kHead) || q.eps != k.eps ||
        !same_rope(*q.rope, *k.rope)) {
        return false;
    }
    // Caches: same row count; V cache distinct from K cache.
    if (k.cache->ne[1] != v.cache->ne[1] || k.cache->storage == v.cache->storage &&
        k.cache->storage_offset == v.cache->storage_offset) {
        return false;
    }
    for (ValueId id : { q.norm_w->id, k.norm_w->id, q.rope->inputs[1], k.index->id, v.index->id, k.cache->id,
                        v.cache->id }) {
        if (!ready(context, id)) {
            return false;
        }
    }
    if (k.index->type != v.index->type) {
        return false;
    }
    const RopeParams * ro = op_params_as<RopeParams>(q.rope->params);
    // Every node of the block must still be free.
    std::vector<const GraphNode *> nodes = { q.mm, q.reshape, q.rms, q.mul, q.rope, k.mm, k.reshape, k.rms,
                                             k.mul, k.rope, k.set_rows, v.mm, v.set_rows };
    nodes.insert(nodes.end(), k.layouts.begin(), k.layouts.end());
    nodes.insert(nodes.end(), v.layouts.begin(), v.layouts.end());
    for (const GraphNode * n : nodes) {
        if (!available(context, n)) {
            return false;
        }
    }

    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *x, K, 1, match, activation,
                                      CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    for (const GraphNode * n : nodes) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, n, match.covered_nodes)) {
            return false;
        }
    }

    const auto next_value = [&]() {
        return ValueId(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()) +
                       static_cast<int32_t>(match.completion_counter_requests.size()));
    };
    const size_t  k_scratch_bytes = static_cast<size_t>(Hkv * kHead) * sizeof(float);
    const ValueId k_scratch       = next_value();
    match.transients.push_back({ k_scratch, "hip.qkv_rope.k_scratch", k_scratch_bytes, 256 });
    const uint32_t counter_count = static_cast<uint32_t>(Hq + Hkv);
    const ValueId  counters      = next_value();
    match.completion_counter_requests.push_back({ counters, "hip.qkv_rope.completion_counters", counter_count });

    auto fmt = [](const Value * w) { return w->type == GGML_TYPE_Q6_K ? 1 : w->type == GGML_TYPE_Q4_1 ? 2 : 0; };
    auto bits = [](float f) {
        uint32_t u;
        std::memcpy(&u, &f, 4);
        return static_cast<int64_t>(u);
    };
    uint32_t krs, khs, vrs, vhs;
    cache_strides(*k.cache, krs, khs);
    cache_strides(*v.cache, vrs, vhs);
    const float theta_scale = std::pow(ro->freq_base, -2.0f / static_cast<float>(kHead));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(chosen_variant(K).symbol));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("K", K);
    ip.emplace("Hq", Hq);
    ip.emplace("Hkv", Hkv);
    ip.emplace("formats", fmt(q.weight) | (fmt(k.weight) << 4) | (fmt(v.weight) << 8));
    ip.emplace("eps_bits", bits(q.eps));
    ip.emplace("theta_scale_bits", bits(theta_scale));
    ip.emplace("freq_scale_bits", bits(ro->freq_scale));
    ip.emplace("k_row_stride", krs);
    ip.emplace("k_head_stride", khs);
    ip.emplace("v_row_stride", vrs);
    ip.emplace("v_head_stride", vhs);
    ip.emplace("flags", k.index->type == GGML_TYPE_I64 ? 1 : 0);
    const Value * pos = value_of(graph, q.rope->inputs[1]);
    auto view = [](const Value * val) { return DispatchBinding{ val->storage_root, val->storage_offset, val->byte_count }; };
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ q.weight->id, 0, q.weight->byte_count });
    dispatch.bindings.push_back({ k.weight->id, 0, k.weight->byte_count });
    dispatch.bindings.push_back({ v.weight->id, 0, v.weight->byte_count });
    dispatch.bindings.push_back(view(q.norm_w));
    dispatch.bindings.push_back(view(k.norm_w));
    dispatch.bindings.push_back(view(pos));
    dispatch.bindings.push_back(view(k.index));
    dispatch.bindings.push_back(view(v.index));
    dispatch.bindings.push_back({ q.rope_out->id, 0, q.rope_out->byte_count });
    dispatch.bindings.push_back({ k_scratch, 0, k_scratch_bytes });
    dispatch.bindings.push_back(view(k.cache));
    dispatch.bindings.push_back(view(v.cache));
    dispatch.bindings.push_back({ counters, 0, counter_count * sizeof(uint32_t) });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_qkv_rope_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("qkv_rope_decode")) {
        return;
    }
    const HipLaunchFunction launches[] = { launch_w32r1, launch_w8r1, launch_w8r2, launch_w32r4, launch_w16r2 };
    for (size_t i = 0; i < sizeof(kVariants) / sizeof(kVariants[0]); ++i) {
        register_checked_hip_kernel({
            kVariants[i].symbol,
            "qkv_rope_decode",
            { { "activation", ResourceAccess::Read },
              { "wq", ResourceAccess::Read },
              { "wk", ResourceAccess::Read },
              { "wv", ResourceAccess::Read },
              { "q_norm", ResourceAccess::Read },
              { "k_norm", ResourceAccess::Read },
              { "positions", ResourceAccess::Read },
              { "k_index", ResourceAccess::Read },
              { "v_index", ResourceAccess::Read },
              { "q_out", ResourceAccess::ReadWrite },
              { "k_scratch", ResourceAccess::ReadWrite },
              { "k_cache", ResourceAccess::ReadWrite },
              { "v_cache", ResourceAccess::ReadWrite },
              { "counters", ResourceAccess::ReadWrite } },
            { "K", "Hq", "Hkv", "formats", "eps_bits", "theta_scale_bits", "freq_scale_bits", "k_row_stride",
              "k_head_stride", "v_row_stride", "v_head_stride", "flags" },
            { "Hq", "Hkv" },
            launches[i],
        });
    }
    registry.add({ "hip.qkv_rope", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 250, DispatchSource::Common,
                   match_qkv_rope });
}

}  // namespace ggml::hrx
