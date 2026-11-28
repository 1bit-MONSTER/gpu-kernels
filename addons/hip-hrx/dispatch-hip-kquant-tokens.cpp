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

// 2..16-token K-quant / IQ4 / Q8_0 projections (speculative-verify batches: MTP, DFlash and other draft models) ->
// kernels/kquant_tokens_q8.hip: 2..8 tokens take kqt_*, 9..16 tokens (DFlash2's 16-token verify blocks) the
// 16-accumulator build kqt_*_t16.
//
//   hip.kquant_tokens.swiglu   (Fused MUL_MAT, 335): gate = MUL_MAT(Wg, x), up = MUL_MAT(Wu, x),
//                              out = SWIGLU(gate, up) -> kqt_swiglu_<gate>_<up>[_t16]
//   hip.kquant_tokens.mm_add   (Fused MUL_MAT, 190): MUL_MAT(W, x) + its only consumer, a residual ADD
//                              -> kqt_mm_<fmt>[_t16] with has_add = 1
//   hip.kquant_tokens.mm       (Fused MUL_MAT, 86):  the plain projection -> kqt_mm_<fmt>[_t16]
//
// Weights: unmodified GGUF Q3_K, Q4_K, Q5_K, Q6_K, IQ4_XS, IQ4_NL, NVFP4 or Q2_0 rows; gate and up may differ
// (NVFP4 and Q2_0 only pair with themselves). Q8_0 rows take
// the plain projection only (mm / mm_add): on Qwen3.8-27B these are the [5120 -> 48] ssm_alpha / ssm_beta
// projections of the 48 delta-net layers (and attn_v, attn_k, one ssm_out), which at 8 and 16 tokens otherwise ran
// as one-workgroup f32 WMMA dispatches: 96 x 190 us = 18.1 ms of a 120 ms DFlash2 8-token verify step (HRX
// dispatch profile, 2026-10-24). x: f32
// [K, T] with T = 2..16 tokens, K a multiple of 256. The kernels read x as block_q8_1_x4: the input's Q8_1
// alternate when a producer published one, else one standalone quantize that every projection of the same
// input then shares. They take over from the Loom kquant_*_decode_tokens_f32 matchers (swiglu 315,
// mul_mat_add 185, mul_mat 85), which dequantize to f32 and take one FMA per weight and token: on
// Qwen3.8-27B a 4-token verify step cost 1.46x a one-token step (HRX dispatch profile 2026-10-21).
// One-token decode keeps its own kernels (token_count 1 is declined here). Routing it here as well
// (measured 2026-10-21) left Qwen3.8-27B decode at the same speed (12.20 tok/s) and did not make --mtp
// output equal to plain decode on every prompt (other one-token kernels still differ in rounding), so it
// was left out rather than change every model's one-token numerics.
// Also used without a drafter: llama-server runs the last 4 prompt tokens of a recurrent (gated delta net)
// or SWA model as their own batch, to checkpoint before them.
// 9..16-token batches had no K-quant token kernel before (Loom's kquant_*_decode_tokens_f32 stop at 8): they
// went to the generic f32 WMMA matmuls (hip.dense_prefill starts at 32 tokens).
// Ternary 2-bit weights (Ternary-Bonsai-2-27B): an exact-ternary Q4_0 file under GGML_HRX_TERNARY_Q4_0 binds the
// same format-90 copy the one-token Loom decode reads (dispatch/ternary-q4-0.h, kqt_*_t2), and PrismML PQ2_0 rows
// bind as they are (kqt_*_pq2); both pair only with themselves. Before, their 2..8-token batches took Loom's
// kquant_*_decode_tokens_f32 and their 9..16-token batches the f32 WMMA matmuls.
// GGML_HRX_DISABLE_DISPATCH=hip.kquant_tokens turns all three off; GGML_HRX_KQT_MAX_TOKENS=8 keeps the
// 9..16-token batches off these kernels (the routing before the _t16 build, for A/B).
// One-token ternary rows (GGML_HRX_KQT_TERNARY_ONE, see one_token_ternary): mode 1 runs kq_tern1 on the q8_1_x4
// activation, mode 2 the kqt1h_* kernels (kernels/kqt_tern1_f16.h), which bind the f32 input itself and take it
// as f16: no quantize dispatch, and no q8_1 rounding of the activation.

#include "dispatch/ternary-q4-0.h"
#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/graph-matcher.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "kernels/kqt_geometry.h"
#include "kernels/kqt_t1h_geometry.h"

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "kquant_tokens_q8";
// Rows per workgroup and threads, from the geometry the kernels are compiled with (kernels/kqt_geometry.h).
constexpr uint32_t     kMmRows      = KQT_MM_RPW * KQT_MM_WAVES;
constexpr uint32_t     kMmThreads   = 32 * KQT_MM_WAVES;
constexpr uint32_t     kSwRows      = KQT_SW_RPW * KQT_SW_WAVES;
constexpr uint32_t     kSwThreads   = 32 * KQT_SW_WAVES;
constexpr uint32_t     kMm16Rows    = KQT16_MM_RPW * KQT16_MM_WAVES;
constexpr uint32_t     kMm16Threads = 32 * KQT16_MM_WAVES;
constexpr uint32_t     kSw16Rows    = KQT16_SW_RPW * KQT16_SW_WAVES;
constexpr uint32_t     kSw16Threads = 32 * KQT16_SW_WAVES;
constexpr uint32_t     kMm1hRows    = KQT1H_MM_RPW * KQT1H_MM_WAVES;
constexpr uint32_t     kMm1hThreads = 32 * KQT1H_MM_WAVES;
constexpr uint32_t     kSw1hRows    = KQT1H_SW_RPW * KQT1H_SW_WAVES;
constexpr uint32_t     kSw1hThreads = 32 * KQT1H_SW_WAVES;
constexpr int64_t      kMinTokens   = 2;
constexpr int64_t      kMaxTokens8  = 8;   // kqt_*
constexpr int64_t      kMaxTokens   = 16;  // kqt_*_t16
constexpr int64_t      kMaxInput    = 1 << 20;
// Only fills CommonMulMatMatch::kernel; the match itself does not depend on it.
constexpr KernelCatalogRef kAnyKernel = hip_kernel_ref("kqt_mm_q4k");

const char * format_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return "q4k";
        case GGML_TYPE_Q5_K: return "q5k";
        case GGML_TYPE_Q6_K: return "q6k";
        case GGML_TYPE_IQ4_XS: return "iq4xs";
        case GGML_TYPE_IQ1_S: return "iq1s";   // engine#2832: 1-bit 27B prefill (was declining -> Q4_K dequant fallback)
        case GGML_TYPE_IQ4_NL: return "iq4nl";
        case GGML_TYPE_Q3_K: return "q3k";
        case GGML_TYPE_Q8_0: return "q80";
        case GGML_TYPE_NVFP4: return "nvfp4";
        case GGML_TYPE_Q2_0: return "q2_0";
        case GGML_TYPE_PQ2_0: return "pq2";
        // exact-ternary Q4_0 only through its format-90 copy (the upload verifies every value)
        case GGML_TYPE_Q4_0: return ternary_q4_0_enabled() ? "t2" : nullptr;
        default: return nullptr;
    }
}

constexpr const char * kFormats[] = { "q4k", "q5k", "q6k", "iq4xs", "iq4nl", "q3k", "nvfp4", "q2_0", "t2", "pq2", "iq1s" };
// Plain projections also take Q8_0 (no Q8_0 gate/up kernels: swiglu_symbol finds none and declines).
constexpr const char * kMmFormats[] = { "q4k", "q5k", "q6k", "iq4xs", "iq4nl", "q3k", "q80", "nvfp4", "q2_0", "t2", "pq2", "iq1s" };

// Formats built only as a gate/up pair with themselves (kernels/kquant_tokens_q8.hip has no mixed kernel).
bool self_paired_only(const std::string & f) {
    return f == "nvfp4" || f == "q2_0" || f == "t2" || f == "pq2" || f == "iq1s";
}

// Formats with no 9..16-token kernel: the t16 list is otherwise exhaustive, and every name in it is looked up in the
// code object by check_hip_kernel_abis(), so a name with no kernel aborts the backend at load for every model
// (engine#2832: kqt_mm_iq1s_t16 did exactly that after IQ1_S was added to kMmFormats).
bool no_t16(const std::string & f) {
    return f == "iq1s";
}

// Largest batch taken: 16, or GGML_HRX_KQT_MAX_TOKENS (2..16).
int64_t max_tokens() {
    static const int64_t value = [] {
        const char * env = std::getenv("GGML_HRX_KQT_MAX_TOKENS");
        const int64_t v  = env == nullptr || *env == '\0' ? kMaxTokens : std::atoll(env);
        return v < kMinTokens ? kMinTokens : v > kMaxTokens ? kMaxTokens : v;
    }();
    return value;
}

// One-token NVFP4 / Q2_0 projections also run here (token_count 1, these two formats only): the fork's one-token
// kquant decode was the alternative. Interleaved llama-bench tg128 x3 on gfx1151 (performance mode, 2026-10-24),
// fork decode / this with the SwiGLU too (1) / mm + mm_add only (2): Qwen3.8-27B NVFP4 (cdiamond) 10.38-10.49 /
// 12.74-12.75 / 12.67; Q2_0 QAT 21.89-21.93 / 23.04-23.06 / 22.90-22.92; KLD vs CPU at batch 1 unchanged (NVFP4
// 0.001464 -> 0.001456, Q2_0 0.000569 -> 0.000576). The K-quants keep the fork's one-token kernels.
// GGML_HRX_HIP_KQT_ONE: 1 (default) mm + mm_add + swiglu, 2 mm + mm_add only (the one-token SwiGLU stays on
// hip.dense_kquant_swiglu), 0 off.
int one_token_mode() {
    static const int mode = [] {
        const char * env = std::getenv("GGML_HRX_HIP_KQT_ONE");
        return env == nullptr || *env == '\0' ? 1 : std::atoi(env);
    }();
    return mode;
}

// GGML_HRX_KQT_TERNARY_ONE also takes one-token PQ2_0 / ternary Q4_0 projections: 0 off, the fork's
// Loom kquant decode runs them; 1 kq_tern1 on the q8_1_x4 activation (Ternary-Bonsai-2-27B PQ2_0 tg128 23.2-23.6 vs
// Loom 20.1-21.2, but KLD at -ub 1 vs the Bonsai F16 reference 0.000078 from the q8_1 rounding); 2 (the default)
// the kqt1h_* kernels on the f32 activation taken as f16 (no quantize dispatch): tg128 24.26-24.29 (Q4_0-exact t2
// 23.77-24.14 vs Loom 20.01-20.31), KLD at -ub 1 0.000000 (max 0.000049, same top 100%), greedy serve text identical
// to Loom (2026-10-25, performance mode). Unset or empty means 2; any other non-empty value means 1.
int one_token_ternary() {
    static const int mode = [] {
        const char * env = std::getenv("GGML_HRX_KQT_TERNARY_ONE");
        if (env == nullptr || *env == '\0') {
            return 2;
        }
        if (*env == '0') {
            return 0;
        }
        return std::atoi(env) == 2 ? 2 : 1;
    }();
    return mode;
}

bool is_ternary_type(ggml_type type) {
    return type == GGML_TYPE_PQ2_0 || (type == GGML_TYPE_Q4_0 && ternary_q4_0_enabled());
}

// The kqt1h_* path (one token, ternary rows, mode 2) for this shape: K a multiple of 1024 of at least the ring's
// depth and at most the large LDS class. Shapes outside it are declined (the Loom decode keeps them).
bool t1h_route(const CommonMulMatMatch & m) {
    return m.token_count == 1 && one_token_ternary() == 2 && is_ternary_type(m.weight->type);
}

bool t1h_shape_ok(int64_t input_size) {
    return input_size % 1024 == 0 && input_size >= 1024 * KQT1H_DEPTH && input_size <= KQT1H_KMAX_L;
}

const char * t1h_suffix(int64_t input_size) {
    return input_size <= KQT1H_KMAX_S ? "" : "_k20";
}

bool one_token_narrow(ggml_type type) {
    return one_token_mode() != 0 &&
           (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0 ||
            (one_token_ternary() != 0 && is_ternary_type(type)));
}

bool wide(int64_t tokens) {
    return tokens > kMaxTokens8;
}

const char * suffix(bool t16) {
    return t16 ? "_t16" : "";
}

// Kernel names live for the process (catalog refs keep the pointer).
const std::vector<std::string> & t1h_mm_names() {
    static const std::vector<std::string> names = { "kqt1h_mm_t2", "kqt1h_mm_pq2", "kqt1h_mm_t2_k20",
                                                    "kqt1h_mm_pq2_k20" };
    return names;
}

const std::vector<std::string> & t1h_swiglu_names() {
    static const std::vector<std::string> names = { "kqt1h_swiglu_t2_t2", "kqt1h_swiglu_pq2_pq2",
                                                    "kqt1h_swiglu_t2_t2_k20", "kqt1h_swiglu_pq2_pq2_k20" };
    return names;
}

const char * find_name(const std::vector<std::string> & names, const std::string & want) {
    for (const std::string & n : names) {
        if (n == want) {
            return n.c_str();
        }
    }
    return nullptr;
}

const std::vector<std::string> & mm_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const bool t16 : { false, true }) {
            for (const char * f : kMmFormats) {
                if (t16 && no_t16(f)) {
                    continue;
                }
                v.push_back(std::string("kqt_mm_") + f + suffix(t16));
            }
        }
        return v;
    }();
    return names;
}

const std::vector<std::string> & swiglu_names() {
    static const std::vector<std::string> names = [] {
        std::vector<std::string> v;
        for (const bool t16 : { false, true }) {
            for (const char * g : kFormats) {
                for (const char * u : kFormats) {
                    if (t16 && (no_t16(g) || no_t16(u))) {
                        continue;
                    }
                    if (std::string(g) != u && (self_paired_only(g) || self_paired_only(u))) {
                        continue;
                    }
                    v.push_back(std::string("kqt_swiglu_") + g + "_" + u + suffix(t16));
                }
            }
        }
        return v;
    }();
    return names;
}

const char * mm_symbol(ggml_type type, bool t16) {
    const char * f = format_name(type);
    if (f == nullptr) {
        return nullptr;
    }
    const std::string want = std::string("kqt_mm_") + f + suffix(t16);
    for (const std::string & n : mm_names()) {
        if (n == want) {
            return n.c_str();
        }
    }
    return nullptr;
}

const char * swiglu_symbol(ggml_type gate, ggml_type up, bool t16) {
    const char * g = format_name(gate);
    const char * u = format_name(up);
    if (g == nullptr || u == nullptr) {
        return nullptr;
    }
    const std::string want = std::string("kqt_swiglu_") + g + "_" + u + suffix(t16);
    for (const std::string & n : swiglu_names()) {
        if (n == want) {
            return n.c_str();
        }
    }
    return nullptr;
}

// The weight as the kernels read it: GGUF rows, or for exact-ternary Q4_0 the format-90 copy (the binding the
// Loom kquant decode matcher makes for the same weight, so both read one materialized copy).
DispatchBinding weight_binding(const CommonMulMatMatch & m) {
    if (m.weight->type == GGML_TYPE_Q4_0) {
        return { m.weight->id,
                 0,
                 ternary_q4_0_k128_bytes(m.input_size, m.output_size),
                 kTernaryQ40K128Layout,
                 m.weight->type,
                 m.input_size,
                 m.output_size,
                 m.weight->byte_count };
    }
    return { m.weight->id, 0, m.weight->byte_count };
}

bool launch_rows(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry, uint32_t rows,
                 uint32_t threads) {
    const auto n = parameters.find("output_size");
    if (n == parameters.end() || n->second <= 0 || n->second % rows != 0 ||
        n->second / rows > std::numeric_limits<int32_t>::max()) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(n->second / rows), 1, 1 };
    geometry.workgroup_size  = { threads, 1, 1 };
    return true;
}

bool launch_mm(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_rows(parameters, geometry, kMmRows, kMmThreads);
}

bool launch_swiglu(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_rows(parameters, geometry, kSwRows, kSwThreads);
}

bool launch_mm16(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_rows(parameters, geometry, kMm16Rows, kMm16Threads);
}

bool launch_swiglu16(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_rows(parameters, geometry, kSw16Rows, kSw16Threads);
}

// kqt1h_*: at most KQT1H_GRID_CAP workgroups, each taking the same number of row blocks (grid stride)
bool launch_rows_capped(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry,
                        uint32_t rows, uint32_t threads) {
    if (!launch_rows(parameters, geometry, rows, threads)) {
        return false;
    }
    const uint32_t blocks = geometry.workgroup_count[0];
    const uint32_t per    = (blocks + KQT1H_GRID_CAP - 1) / KQT1H_GRID_CAP;
    geometry.workgroup_count[0] = (blocks + per - 1) / per;
    return true;
}

bool launch_mm1h(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_rows_capped(parameters, geometry, kMm1hRows, kMm1hThreads);
}

bool launch_swiglu1h(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_rows_capped(parameters, geometry, kSw1hRows, kSw1hThreads);
}

bool is_t16_symbol(const std::string & name) {
    return name.size() > 4 && name.compare(name.size() - 4, 4, "_t16") == 0;
}

bool distinct(const Value & a, const Value & b) {
    return a.id != b.id && a.storage != b.storage;
}

bool uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// A value is ready at this root when its producer (looking through layout aliases) is a graph input or an
// already-claimed node: a dispatch is emitted at its root's position.
bool value_ready(const DispatchMatchContext & context, ValueId id) {
    const Graph & graph = context.graph;
    for (int depth = 0; depth < 16; ++depth) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        size_t index = 0;
        if (!graph.index().node_index(producer, index) || index >= context.covered_nodes.size()) {
            return false;
        }
        if (context.covered_nodes[index]) {
            return true;
        }
        if (!is_layout_alias_node(graph, *producer) || producer->inputs.empty()) {
            return false;
        }
        id = producer->inputs[0];
    }
    return false;
}

// A 2..16-token MUL_MAT of a supported format.
CommonMulMatMatch match_tokens_mul_mat(const DispatchMatchContext & context, const GraphNode * node) {
    CommonMulMatMatch m = common_match_mul_mat_any_format(context.graph, node, kAnyKernel, false);
    if (!m.matched()) {
        // one token (the decode form of the match), taken only for the formats one_token_narrow admits
        m = common_match_mul_mat_any_format(context.graph, node, kAnyKernel, true);
        if (!m.matched() || !one_token_narrow(m.weight->type)) {
            return {};
        }
    }
    if (!m.matched() || m.token_count < (one_token_narrow(m.weight->type) ? 1 : kMinTokens) ||
        m.token_count > max_tokens() || format_name(m.weight->type) == nullptr ||
        m.input_size % 256 != 0 || m.input_size > kMaxInput || m.output_size > std::numeric_limits<int32_t>::max() ||
        m.weight->alias_source.value >= 0 || m.output->alias_source.value >= 0 || !distinct(*m.input, *m.weight) ||
        !distinct(*m.output, *m.weight) || !distinct(*m.input, *m.output) || !value_ready(context, m.input->id)) {
        return {};
    }
    return m;
}

bool match_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatMatch root = match_tokens_mul_mat(context, context.root_node);
    if (!root.matched() || (root.token_count == 1 && one_token_mode() == 2)) {
        return false;
    }
    const bool t1h = t1h_route(root);
    if (root.output_size % (t1h ? kSw1hRows : wide(root.token_count) ? kSw16Rows : kSwRows) != 0 ||
        (t1h && !t1h_shape_ok(root.input_size))) {
        return false;
    }
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(context.root_node->output);
    const GraphNode * glu = consumers.size() == 1 ? consumers.front() : nullptr;
    BinaryKind        op;
    if (glu == nullptr || glu->inputs.size() != 2 || !common_fused_binary_kind_from_params(glu->params, op) ||
        op != BinaryKind::SwiGLU || !uncovered(context, glu)) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    if (!root_is_gate && glu->inputs[1] != context.root_node->output) {
        return false;
    }
    const ValueId     peer_id = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer    = graph.index().producer(peer_id);
    if (peer == nullptr || peer == context.root_node || !uncovered(context, peer) ||
        graph.index().consumers(peer_id).size() != 1) {
        return false;
    }
    const CommonMulMatMatch other = match_tokens_mul_mat(context, peer);
    if (!other.matched() || other.input->id != root.input->id || other.input_size != root.input_size ||
        other.output_size != root.output_size || other.token_count != root.token_count) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_same_shape(*output, *root.output) || output->alias_source.value >= 0 ||
        !distinct(*output, *root.input) || !distinct(*output, *root.weight) || !distinct(*output, *other.weight)) {
        return false;
    }
    const CommonMulMatMatch & gate   = root_is_gate ? root : other;
    const CommonMulMatMatch & up     = root_is_gate ? other : root;
    const char *              symbol =
        t1h ? (gate.weight->type == up.weight->type ?
                   find_name(t1h_swiglu_names(), std::string("kqt1h_swiglu_") + format_name(gate.weight->type) + "_" +
                                                     format_name(up.weight->type) + t1h_suffix(root.input_size)) :
                   nullptr) :
              swiglu_symbol(gate.weight->type, up.weight->type, wide(root.token_count));
    if (symbol == nullptr) {
        return false;
    }

    DispatchBinding activation;
    if (t1h) {
        // the f32 input as it is: the kernel converts it to f16 itself
        activation = { root.input->id, 0, root.input->byte_count };
    } else if (!common_prepare_q8_1_x4_input(context, *root.input, root.input_size, root.token_count, match, activation,
                                             CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    for (const GraphNode * node : { context.root_node, peer, glu }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, node, match.covered_nodes)) {
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol));
    dispatch.kernel.integer_parameters.emplace("input_size", root.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", root.output_size);
    dispatch.kernel.integer_parameters.emplace("token_count", root.token_count);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back(weight_binding(gate));
    dispatch.bindings.push_back(weight_binding(up));
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_mm_impl(const DispatchMatchContext & context, DispatchMatch & match, bool require_add) {
    const Graph & graph = context.graph;
    if (!graph.has_index()) {
        return false;
    }
    const CommonMulMatMatch root = match_tokens_mul_mat(context, context.root_node);
    if (!root.matched()) {
        return false;
    }
    const bool t1h = t1h_route(root);
    if (root.output_size % (t1h ? kMm1hRows : wide(root.token_count) ? kMm16Rows : kMmRows) != 0 ||
        (t1h && !t1h_shape_ok(root.input_size))) {
        return false;
    }
    const char * symbol =
        t1h ? find_name(t1h_mm_names(),
                        std::string("kqt1h_mm_") + format_name(root.weight->type) + t1h_suffix(root.input_size)) :
              mm_symbol(root.weight->type, wide(root.token_count));
    if (symbol == nullptr) {
        return false;
    }
    // Fold a following residual ADD (the projection's only consumer) into the store.
    const Value *     addend = nullptr;
    const Value *     output = root.output;
    const GraphNode * add    = common_find_only_consumer_with_op(graph, root.output->id, GGML_OP_ADD);
    if (add != nullptr && common_binary_node_is_add(*add) && uncovered(context, add)) {
        const bool    root_is_lhs = add->inputs[0] == root.output->id;
        const Value * other       = common_graph_value(graph, root_is_lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum         = common_graph_value(graph, add->output);
        if ((root_is_lhs || add->inputs[1] == root.output->id) && other != nullptr && sum != nullptr &&
            other->type == GGML_TYPE_F32 && sum->type == GGML_TYPE_F32 && other->contiguous && sum->contiguous &&
            common_same_shape(*root.output, *other) && common_same_shape(*root.output, *sum) &&
            sum->alias_source.value < 0 && distinct(*sum, *root.weight) && distinct(*sum, *root.input) &&
            value_ready(context, other->id)) {
            addend = other;
            output = sum;
        } else {
            add = nullptr;
        }
    } else {
        add = nullptr;
    }
    if (require_add != (add != nullptr)) {
        return false;
    }

    DispatchBinding activation;
    if (t1h) {
        activation = { root.input->id, 0, root.input->byte_count };
    } else if (!common_prepare_q8_1_x4_input(context, *root.input, root.input_size, root.token_count, match, activation,
                                             CommonQ8ActivationPolicy::AllowStandaloneQuantize)) {
        return false;
    }
    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node, match.covered_nodes) ||
        (add != nullptr && !append_covered_node_index_once(graph, context.covered_nodes, add, match.covered_nodes))) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(symbol));
    dispatch.kernel.integer_parameters.emplace("input_size", root.input_size);
    dispatch.kernel.integer_parameters.emplace("output_size", root.output_size);
    dispatch.kernel.integer_parameters.emplace("token_count", root.token_count);
    dispatch.kernel.integer_parameters.emplace("has_add", addend != nullptr ? 1 : 0);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back(weight_binding(root));
    // Without an ADD the kernel never reads the addend; the weight (read-only) stands in.
    // (the weight binding itself: a second binding of the same weight in another layout would conflict with the
    // format-90 copy a ternary Q4_0 weight is bound as)
    dispatch.bindings.push_back(addend != nullptr ? DispatchBinding{ addend->id, 0, addend->byte_count } : weight_binding(root));
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_mm(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_mm_impl(context, match, false);
}

bool match_mm_add(const DispatchMatchContext & context, DispatchMatch & match) {
    return match_mm_impl(context, match, true);
}

}  // namespace

void register_hip_kquant_tokens_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    for (const std::string & name : mm_names()) {
        register_checked_hip_kernel({
            name.c_str(),
            kCodeObject,
            { { "activation", ResourceAccess::Read },
              { "weight", ResourceAccess::Read },
              { "addend", ResourceAccess::Read },
              { "output", ResourceAccess::Write } },
            { "input_size", "output_size", "token_count", "has_add" },
            { "output_size" },
            is_t16_symbol(name) ? launch_mm16 : launch_mm,
        });
    }
    for (const std::string & name : swiglu_names()) {
        register_checked_hip_kernel({
            name.c_str(),
            kCodeObject,
            { { "activation", ResourceAccess::Read },
              { "gate_weight", ResourceAccess::Read },
              { "up_weight", ResourceAccess::Read },
              { "output", ResourceAccess::Write } },
            { "input_size", "output_size", "token_count" },
            { "output_size" },
            is_t16_symbol(name) ? launch_swiglu16 : launch_swiglu,
        });
    }
    for (const std::string & name : t1h_mm_names()) {
        register_checked_hip_kernel({
            name.c_str(),
            kCodeObject,
            { { "activation", ResourceAccess::Read },
              { "weight", ResourceAccess::Read },
              { "addend", ResourceAccess::Read },
              { "output", ResourceAccess::Write } },
            { "input_size", "output_size", "token_count", "has_add" },
            { "output_size" },
            launch_mm1h,
        });
    }
    for (const std::string & name : t1h_swiglu_names()) {
        register_checked_hip_kernel({
            name.c_str(),
            kCodeObject,
            { { "activation", ResourceAccess::Read },
              { "gate_weight", ResourceAccess::Read },
              { "up_weight", ResourceAccess::Read },
              { "output", ResourceAccess::Write } },
            { "input_size", "output_size", "token_count" },
            { "output_size" },
            launch_swiglu1h,
        });
    }
    // Above kquant.swiglu.decode_f32 (315) and the one-token hip.dense_kquant_swiglu (330, token_count 1 only).
    registry.add({ "hip.kquant_tokens.swiglu", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 335, DispatchSource::Common,
                   match_swiglu });
    // Above kquant.mul_mat_add.decode_f32 (185) and common.mul_mat_postops.f32_f32_wmma (180).
    registry.add({ "hip.kquant_tokens.mm_add", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 190, DispatchSource::Common,
                   match_mm_add });
    // Above kquant.mul_mat.decode_f32 (85), below every specialized projection matcher.
    registry.add({ "hip.kquant_tokens.mm", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 86, DispatchSource::Common,
                   match_mm });
}

}  // namespace ggml::hrx
