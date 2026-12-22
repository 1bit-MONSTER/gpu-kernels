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

// Decode MUL_MAT_ID (1..4 tokens) on HIP kernels (kernels/moe_decode_mmid.hip), native GGUF
// Q4_K / Q5_K / Q5_1 / Q6_K / Q8_0 / MXFP4 / NVFP4 / Q2_0 / IQ4_NL / IQ3_S / IQ2_S expert weights:
//   hip.moe_decode.swiglu  gate MUL_MAT_ID + up MUL_MAT_ID + GLU(swiglu) -> one dispatch
//   hip.moe_decode.mmid    a single MUL_MAT_ID
// Both read the route ids directly (no routing tables). Priorities sit above the Loom decode /
// WMMA MUL_MAT_ID matchers (150 / 200) and below the model-specific qwen3_moe routed-FFN
// kernels (900+), which already run at about the same speed on their shapes.
// GGML_HRX_DISABLE_DISPATCH=hip.moe_decode turns both off.
//
// Batched decode (llama-server --parallel, 2..8 sequences in one step): the same kernels are also
// registered as hip.moe_tokens.swiglu / hip.moe_tokens.mmid for token_count 2..8 only, above the
// qwen3_moe routed-FFN WMMA matchers (gate_up 1000, down 900), which took those steps with
// prompt-shaped f16 WMMA tiles. Qwen3-Coder-30B-A3B --parallel 4 (HRX dispatch profile 2026-10-22):
// the two WMMA MUL_MAT_ID kernels were 18.5 of 26.8 ms per step. One-token decode keeps the
// qwen3_moe decode kernels (1200 / 1150); prompts (> 8 tokens) keep the WMMA path.
// Both registration names resolve the same kernels; token_count only enters the grid z / per-token
// row, so T=1 and T=2..8 are bit-identical per token (test-hrx-addon-batch-invariance).
// GGML_HRX_DISABLE_DISPATCH=hip.moe_tokens turns the batched pair off.

#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kMaxTokens        = 4;
constexpr int64_t kMinBatchedTokens = 2;     // hip.moe_tokens.*: batched decode steps only
constexpr int64_t kMaxBatchedTokens = 8;     // grid z = token_count
// Top-1 models (ZAYA1-8B) on the batched kernels: 08-token steps gain ~36 % (152.8 -> 207.4 aggdec),
// but 2- and 4-token steps lose 2-3 % (136.5 -> 133.5, 199.4 -> 193.5) because this kernel stages the
// activation per workgroup and there is too little work per dispatch to pay for it - the same trade the
// one-token path already declines. So route_count 1 is admitted from 5 tokens up only.
constexpr int64_t kMinTop1BatchedTokens = 5;
constexpr int64_t kMaxInputSize     = 8192;  // kMaxK of the kernel's LDS staging
constexpr int64_t kLanesPerRowLog2  = 4;     // 16 lanes per row
constexpr int64_t kThreadsPerGroup  = 128;

struct FormatKernels {
    CommonMulMatWeightFormat format;
    const char *             mmid;
    const char *             swiglu;
    int64_t                  rows_per_lane_group;  // R in the kernel
    int64_t                  block_elems;
};

constexpr FormatKernels kFormats[] = {
    { CommonMulMatWeightFormat::Q4K, "moe_decode_mmid_q4_k", "moe_decode_swiglu_q4_k", 2, 256 },
    { CommonMulMatWeightFormat::Q6K, "moe_decode_mmid_q6_k", "moe_decode_swiglu_q6_k", 4, 256 },
    { CommonMulMatWeightFormat::Q8_0, "moe_decode_mmid_q8_0", "moe_decode_swiglu_q8_0", 4, 32 },
    { CommonMulMatWeightFormat::MXFP4, "moe_decode_mmid_mxfp4", "moe_decode_swiglu_mxfp4", 4, 32 },
    // NVFP4: 64-value super-blocks (four 16-value groups); the unit is the same 32 values as the other
    // 4-bit formats, so the same R applies
    { CommonMulMatWeightFormat::NVFP4, "moe_decode_mmid_nvfp4", "moe_decode_swiglu_nvfp4", 4, 64 },
    // Q2_0: 64-value 18-byte blocks, the same 32-value unit
    { CommonMulMatWeightFormat::Q2_0, "moe_decode_mmid_q2_0", "moe_decode_swiglu_q2_0", 4, 64 },
    { CommonMulMatWeightFormat::Q5_1, "moe_decode_mmid_q5_1", "moe_decode_swiglu_q5_1", 4, 32 },
    { CommonMulMatWeightFormat::Q5K, "moe_decode_mmid_q5_k", "moe_decode_swiglu_q5_k", 2, 256 },
    { CommonMulMatWeightFormat::IQ4_NL, "moe_decode_mmid_iq4_nl", "moe_decode_swiglu_iq4_nl", 4, 32 },
    { CommonMulMatWeightFormat::IQ3_S, "moe_decode_mmid_iq3_s", "moe_decode_swiglu_iq3_s", 2, 256 },
    // IQ2_S (Qwen3.8-Flash-Next UD-IQ3_XXS routed gate / up): GEAK-authored, the IQ3_S geometry
    { CommonMulMatWeightFormat::IQ2_S, "moe_decode_mmid_iq2_s", "moe_decode_swiglu_iq2_s", 2, 256 },
};

// IQ2_S decode on these kernels (default) or on the IQ2_S prefill GEMM, which takes every IQ2_S batch from one
// token (GGML_HRX_HIP_IQ2S_DECODE=0). Qwen3.8-Flash-Next UD-IQ3_XXS on gfx1151 (performance mode, 2026-10-25),
// llama-bench tg128 x3 interleaved, these kernels / the GEMM: 26.53 26.93 27.02 / 25.97 26.03 24.63 tok/s;
// llama-server code / prose / short 25.41 / 26.79 / 48.46 vs 25.17 / 25.75 / 45.56; PPL 1.9514 either way.
bool iq2s_decode_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_HRX_HIP_IQ2S_DECODE");
        return env == nullptr || *env == '\0' || std::atoi(env) != 0;
    }();
    return enabled;
}

const FormatKernels * find_format(CommonMulMatWeightFormat format) {
    for (const FormatKernels & f : kFormats) {
        if (f.format == format) {
            return &f;
        }
    }
    return nullptr;
}

int64_t rows_per_workgroup(const FormatKernels & f) {
    return (kThreadsPerGroup / 32) * (32 >> kLanesPerRowLog2) * f.rows_per_lane_group;
}

bool launch_moe_decode(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n      = parameters.find("output_size");
    const auto routes = parameters.find("route_count");
    const auto tokens = parameters.find("token_count");
    const auto rows   = parameters.find("rows_per_workgroup");
    if (n == parameters.end() || routes == parameters.end() || tokens == parameters.end() ||
        rows == parameters.end() || n->second <= 0 || routes->second <= 0 || tokens->second <= 0 ||
        rows->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + rows->second - 1) / rows->second),
                                 static_cast<uint32_t>(routes->second), static_cast<uint32_t>(tokens->second) };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreadsPerGroup), 1, 1 };
    return true;
}

// Shapes the kernel handles: the routed ids are read at route_stride; the input row is shared
// (input_rows 1) or per route. One expert per token (ZAYA1-8B) stays on the Loom decode GEMV: it
// already streams at ~186 GB/s there, and this kernel measured 28.3 vs 25.3 us per gate_up
// dispatch (ZAYA tg128 93.0 -> 91.5 tok/s) from its per-workgroup activation staging.
// Batched steps (min_tokens >= 2) also take one route per token (top-1: ZAYA1-8B, whose 2..8-token steps
// otherwise ran the f32 WMMA MUL_MAT_ID, 9.7 of 33 ms per --parallel 4 step).
const FormatKernels * admit(const CommonMulMatIdMatch & m, int64_t min_tokens = 1, int64_t max_tokens = kMaxTokens) {
    const bool    batched    = min_tokens >= kMinBatchedTokens;
    const int64_t min_routes = batched ? (m.token_count >= kMinTop1BatchedTokens ? 1 : 2) : 2;
    if (!m.matched() || m.token_count < min_tokens || m.token_count > max_tokens || m.route_count < min_routes ||
        m.input_size > kMaxInputSize ||
        m.input_size % 32 != 0 || m.output_size < 1 || m.route_stride < m.route_count ||
        (m.input_route_count != 1 && m.input_route_count != m.route_count) ||
        m.route_ids->nb[0] != sizeof(int32_t)) {
        return nullptr;
    }
    const FormatKernels * f = find_format(m.weight_format);
    if (f == nullptr || m.input_size % f->block_elems != 0) {
        return nullptr;
    }
    // IQ2_S: GGML_HRX_HIP_IQ2S_DECODE=0 leaves its decode batches to the IQ2_S prefill GEMM (dispatch-hip-prefill-gemm.cpp)
    if (m.weight_format == CommonMulMatWeightFormat::IQ2_S && !iq2s_decode_enabled()) {
        return nullptr;
    }
    // MXFP4 experts (gpt-oss) keep hip.gptoss_moe (240 / 239) on batched steps: not measured here
    if (min_tokens >= kMinBatchedTokens && m.weight_format == CommonMulMatWeightFormat::MXFP4) {
        return nullptr;
    }
    return f;
}

void add_parameters(Dispatch & dispatch, const CommonMulMatIdMatch & m, const FormatKernels & f) {
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("input_size", m.input_size);
    p.emplace("output_size", m.output_size);
    p.emplace("expert_count", m.expert_count);
    p.emplace("route_count", m.route_count);
    p.emplace("route_stride", m.route_stride);
    p.emplace("input_rows", m.input_route_count);
    p.emplace("lanes_per_row_log2", kLanesPerRowLog2);
    p.emplace("token_count", m.token_count);
    p.emplace("rows_per_workgroup", rows_per_workgroup(f));
}

size_t route_ids_bytes(const CommonMulMatIdMatch & m) {
    return static_cast<size_t>((m.token_count - 1) * m.route_stride + m.route_count) * sizeof(int32_t);
}

bool match_moe_mmid(const DispatchMatchContext & context, DispatchMatch & match, int64_t min_tokens,
                    int64_t max_tokens) {
    const CommonMulMatIdMatch m = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    const FormatKernels *     f = admit(m, min_tokens, max_tokens);
    if (f == nullptr) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(f->mmid));
    add_parameters(dispatch, m, *f);
    dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
    dispatch.bindings.push_back({ m.input->id, 0, m.input->byte_count });
    dispatch.bindings.push_back({ m.route_ids->id, 0, route_ids_bytes(m) });
    dispatch.bindings.push_back({ m.output->id, 0, m.output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool glu_is_plain_swiglu(const GraphNode & glu) {
    if (glu.op != GGML_OP_GLU || glu.inputs.size() != 2 || !common_mul_mat_id_is_swiglu_params(glu.params)) {
        return false;
    }
    const GluParams * params = op_params_as<GluParams>(glu.params);
    return params == nullptr || !params->swapped;
}

bool match_moe_swiglu(const DispatchMatchContext & context, DispatchMatch & match, int64_t min_tokens,
                      int64_t max_tokens) {
    const Graph &             graph = context.graph;
    const CommonMulMatIdMatch root  = common_match_mul_mat_id_any_format(graph, context.root_node, context.plan);
    const FormatKernels *     f     = admit(root, min_tokens, max_tokens);
    if (f == nullptr) {
        return false;
    }
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr || !glu_is_plain_swiglu(*consumers.front())) {
        return false;
    }
    const GraphNode * glu          = consumers.front();
    const bool        root_is_gate = glu->inputs[0] == context.root_node->output;
    if (!root_is_gate && glu->inputs[1] != context.root_node->output) {
        return false;
    }
    const ValueId     peer_value = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer_node  = graph.index().producer(peer_value);
    if (peer_node == nullptr || peer_node == context.root_node || peer_node->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    const std::vector<const GraphNode *> & peer_consumers = graph.index().consumers(peer_value);
    if (peer_consumers.size() != 1 || peer_consumers.front() != glu) {
        return false;
    }
    const CommonMulMatIdMatch peer = common_match_mul_mat_id_any_format(graph, peer_node, context.plan);
    if (!peer.matched() || peer.weight_format != root.weight_format || peer.input->id != root.input->id ||
        peer.route_ids->id != root.route_ids->id || peer.input_size != root.input_size ||
        peer.output_size != root.output_size || peer.token_count != root.token_count ||
        peer.route_count != root.route_count || peer.route_stride != root.route_stride ||
        peer.input_route_count != root.input_route_count || peer.expert_count != root.expert_count ||
        peer.weight->byte_count != root.weight->byte_count) {
        return false;
    }
    const Value * output = graph.values().find(glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_mul_mat_id_same_shape(*output, *root.output)) {
        return false;
    }
    const CommonMulMatIdMatch & gate = root_is_gate ? root : peer;
    const CommonMulMatIdMatch & up   = root_is_gate ? peer : root;

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(f->swiglu));
    add_parameters(dispatch, root, *f);
    dispatch.bindings.push_back({ gate.weight->id, 0, gate.weight->byte_count });
    dispatch.bindings.push_back({ up.weight->id, 0, up.weight->byte_count });
    dispatch.bindings.push_back({ root.input->id, 0, root.input->byte_count });
    dispatch.bindings.push_back({ root.route_ids->id, 0, route_ids_bytes(root) });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });

    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node, match.covered_nodes) ||
        !append_covered_node_index_once(graph, context.covered_nodes, peer_node, match.covered_nodes) ||
        !append_covered_node_index_once(graph, context.covered_nodes, glu, match.covered_nodes)) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_moe_decode_mmid(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_moe_mmid(context, match, 1, kMaxTokens);
}

bool match_moe_decode_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_moe_swiglu(context, match, 1, kMaxTokens);
}

bool match_moe_tokens_mmid(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_moe_mmid(context, match, kMinBatchedTokens, kMaxBatchedTokens);
}

bool match_moe_tokens_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_moe_swiglu(context, match, kMinBatchedTokens, kMaxBatchedTokens);
}

}  // namespace

void register_hip_moe_decode_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("moe_decode_mmid")) {
        return;
    }
    static const std::vector<const char *> kLaunch = { "input_size",   "output_size", "expert_count",
                                                       "route_count",  "route_stride", "input_rows",
                                                       "lanes_per_row_log2" };
    static const std::vector<const char *> kWorkload = { "output_size", "route_count", "token_count",
                                                         "rows_per_workgroup" };
    for (const FormatKernels & f : kFormats) {
        register_checked_hip_kernel({ f.mmid,
                              "moe_decode_mmid",
                              { { "weight", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "route_ids", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              kLaunch,
                              kWorkload,
                              launch_moe_decode });
        register_checked_hip_kernel({ f.swiglu,
                              "moe_decode_mmid",
                              { { "gate_weight", ResourceAccess::Read },
                                { "up_weight", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "route_ids", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              kLaunch,
                              kWorkload,
                              launch_moe_decode });
    }
    registry.add({ "hip.moe_decode.swiglu", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 220,
                   DispatchSource::Common, match_moe_decode_swiglu });
    registry.add({ "hip.moe_decode.mmid", GGML_OP_MUL_MAT_ID, DispatchMatchKind::SingleOp, 160,
                   DispatchSource::Common, match_moe_decode_mmid });
    // Fused so they are tried with (and above) the routed-FFN WMMA matchers, which are Fused too
    registry.add({ "hip.moe_tokens.swiglu", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 1250,
                   DispatchSource::Common, match_moe_tokens_swiglu });
    registry.add({ "hip.moe_tokens.mmid", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 1160,
                   DispatchSource::Common, match_moe_tokens_mmid });
}

}  // namespace ggml::hrx
