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

// hip.gemv_wide (Fused MUL_MAT, 329): one-token projection out = MUL_MAT(W, x) whose output is ragged (N not a
// multiple of 16) or wider than the 262144 rows the Loom one-token matchers bound themselves to, with W
// unmodified GGUF Q4_K / Q6_K / Q8_0 -> gemv_wide_* (kernels/gemv_wide_decode.hip), x read as block_q8_1_x4.
// Also any width of a Q4_K weight whose q8_1 input already exists (no standalone quantize; see match_gemv_wide).
// 329, one below hip.dense_kquant_swiglu (330): since #86 this matcher accepts an ordinary-width Q4_K gate or up
// projection, so at a tied priority the fused pair stayed fused only because hip-hrx-addon.cpp registers the swiglu
// matcher first (the registry's stable_sort keeps registration order within a priority). Below it, gemv_wide only
// sees the projections the fused matcher declines, whatever the order. It must also stay ABOVE hip.dense_prefill.mm,
// which it has to beat on ragged outputs; that matcher's priority is dynamic (policy() >= 2 ? 320 : 299), so it is
// 320 under policy 2. The usable band is therefore 321..329: at 320 or below, the prefill mm takes the one-token
// path back. No literal-priority MUL_MAT matcher sits in 321..329 (add-on or fork).
//
// That is ZAYA1's lm_head (Q6_K or Q8_0, 262147 x 2048). Before this matcher it ran on the dense prefill
// 16-column tile (hip.dense_prefill.mm takes ragged outputs at any token count): one 1-column tile of 2049
// workgroups, 2.85 ms of a 7.7 ms ZAYA1-8B Q4_K_M decode step (HRX dispatch profile, 2026-10-24).
// Above hip.dense_prefill.mm (299 / 320). GGML_HRX_DISABLE_DISPATCH=hip.gemv_wide turns it off;
// GGML_HRX_HIP_GW_VARIANT=<symbol> picks a kernel variant of the weight's format.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <array>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

struct Variant {
    const char * symbol;
    ggml_type    type;
    uint32_t     rows_per_wave;
    uint32_t     waves;
};

// The first variant of each format is its default.
constexpr Variant kVariants[] = {
    { "gemv_wide_q6k_r2w8u2", GGML_TYPE_Q6_K, 2, 8 }, { "gemv_wide_q6k_r1w8u2", GGML_TYPE_Q6_K, 1, 8 },
    { "gemv_wide_q6k_r4w4u2", GGML_TYPE_Q6_K, 4, 4 }, { "gemv_wide_q6k_r2w4u1", GGML_TYPE_Q6_K, 2, 4 },
    { "gemv_wide_q4k_r2w8u2", GGML_TYPE_Q4_K, 2, 8 }, { "gemv_wide_q4k_r1w8u2", GGML_TYPE_Q4_K, 1, 8 },
    { "gemv_wide_q4k_r4w4u2", GGML_TYPE_Q4_K, 4, 4 }, { "gemv_wide_q4k_r2w4u1", GGML_TYPE_Q4_K, 2, 4 },
    { "gemv_wide_q80_r2w8u2", GGML_TYPE_Q8_0, 2, 8 }, { "gemv_wide_q80_r1w8u2", GGML_TYPE_Q8_0, 1, 8 },
    { "gemv_wide_q80_r4w4u2", GGML_TYPE_Q8_0, 4, 4 }, { "gemv_wide_q80_r2w4u1", GGML_TYPE_Q8_0, 2, 4 },
};
constexpr size_t kVariantCount = sizeof(kVariants) / sizeof(kVariants[0]);

const Variant * variant_for(ggml_type type) {
    static const char * env = std::getenv("GGML_HRX_HIP_GW_VARIANT");
    const Variant *     first = nullptr;
    for (const Variant & v : kVariants) {
        if (v.type != type) {
            continue;
        }
        if (env != nullptr && std::strcmp(env, v.symbol) == 0) {
            return &v;
        }
        if (first == nullptr) {
            first = &v;
        }
    }
    return first;
}

template <size_t I> bool launch(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto     n    = parameters.find("N");
    const uint32_t rows = kVariants[I].rows_per_wave * kVariants[I].waves;
    if (n == parameters.end() || n->second < kVariants[I].rows_per_wave) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + rows - 1) / rows), 1, 1 };
    geometry.workgroup_size  = { 32u * kVariants[I].waves, 1, 1 };
    return true;
}

template <size_t... I> constexpr auto make_launches(std::index_sequence<I...>) {
    return std::array<HipLaunchFunction, sizeof...(I)>{ launch<I>... };
}
constexpr auto kLaunches = make_launches(std::make_index_sequence<kVariantCount>{});

bool f32_vector(const Value * v, int64_t n) {
    return v != nullptr && v->type == GGML_TYPE_F32 && v->contiguous && v->element_count == n && v->ne[0] == n;
}

bool match_gemv_wide(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * root  = context.root_node;
    if (!graph.has_index() || root == nullptr || root->op != GGML_OP_MUL_MAT || root->inputs.size() != 2) {
        return false;
    }
    const MulMatParams * mp = op_params_as<MulMatParams>(root->params);
    if (mp != nullptr && mp->hint != 0) {
        return false;
    }
    const Value * w   = common_graph_value(graph, root->inputs[0]);
    const Value * x   = common_graph_value(graph, root->inputs[1]);
    const Value * out = common_graph_value(graph, root->output);
    if (w == nullptr || x == nullptr || out == nullptr || !w->contiguous || w->alias_source.value >= 0 ||
        w->ne[2] != 1 || w->ne[3] != 1 || w->storage_offset % 4 != 0) {
        return false;
    }
    const Variant * variant = variant_for(w->type);
    const int64_t   K = w->ne[0], N = w->ne[1];
    if (variant == nullptr || K < 256 || K % 256 != 0 || K > 65536 || w->nb[1] != ggml_row_size(w->type, K) ||
        N < 16 || N >= (int64_t(1) << 31) || !f32_vector(x, K) ||
        !f32_vector(out, N) || out->storage == x->storage || out->storage == w->storage) {
        return false;
    }
    // A ragged or very wide output (the original case) takes any weight format and quantizes the input if it must. Below
    // that, only Q4_K, and only when the q8_1 input already exists: on Qwen3.8-27B Q4_K_M the Loom one-token Q4_K GEMVs read
    // 140-212 GB/s and these 186-222 (ffn_down, the mixed layers' gate, attn q/gate), +1.0-1.2 % decode; the same width for
    // Q6_K was 2-12 % slower, and a standalone quantize for every input added 188 dispatches per token (DECODE-BW 11-14).
    const bool ragged_or_wide = !(N % 16 == 0 && N <= 262144);
    if (!ragged_or_wide && w->type != GGML_TYPE_Q4_K) {
        return false;
    }
    DispatchBinding activation;
    if (!common_prepare_q8_1_x4_input(context, *x, K, 1, match, activation,
                                      ragged_or_wide ? CommonQ8ActivationPolicy::AllowStandaloneQuantize
                                                     : CommonQ8ActivationPolicy::ExistingAlternateOnly)) {
        return false;
    }
    if (!append_covered_node_index_once(graph, context.covered_nodes, root, match.covered_nodes)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(variant->symbol));
    dispatch.kernel.integer_parameters.emplace("K", K);
    dispatch.kernel.integer_parameters.emplace("N", N);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_gemv_wide_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("gemv_wide_decode")) {
        return;
    }
    for (size_t i = 0; i < kVariantCount; ++i) {
        register_checked_hip_kernel({
            kVariants[i].symbol,
            "gemv_wide_decode",
            { { "activation", ResourceAccess::Read }, { "weight", ResourceAccess::Read },
              { "output", ResourceAccess::Write } },
            { "K", "N" },
            { "N" },
            kLaunches[i],
        });
    }
    registry.add({ "hip.gemv_wide", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 329, DispatchSource::Common,
                   match_gemv_wide });
}

}  // namespace ggml::hrx
