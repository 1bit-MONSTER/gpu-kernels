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

// Matchers for the prompt-batch GEMMs in kernels/hrx_prefill_gemm.hip:
//
//   hip.mul_mat_id_prefill          MUL_MAT_ID, Q4_K / Q5_K / Q5_0 / Q5_1 / Q6_K / MXFP4 / Q8_0 / IQ4_XS experts,
//                                   >= 32 tokens;
//                                   NVFP4 / Q2_0 experts, >= 9 tokens;
//                                   IQ4_NL / IQ3_S experts, >= 5 tokens
//   hip.mul_mat_id_swiglu_prefill   MUL_MAT_ID(gate) + MUL_MAT_ID(up) + GLU swiglu, Q4_K / Q5_K (>= 32 tokens),
//                                   IQ4_XS (>= 32 tokens), IQ3_S (>= 5 tokens), IQ2_S (every batch, one token included)
//   hip.mul_mat_batched_q8_0        MUL_MAT with 3-D Q8_0 weights (MLA k_b / v_b), strided f32 input
//   hip.mul_mat_q8_0_prefill        MUL_MAT with 2-D Q8_0 / NVFP4 weights (NVFP4 from 9 tokens), plus up to two
//                                   following ADDs (a [N] bias and / or a residual shaped like the output)
//
// Batch floors: 32 tokens for every format, except IQ3_S / IQ4_NL from 5 (no other fast path above the
// decode kernels' 4) and NVFP4 from 9 (the add-on's token kernels stop at 8, and below 32 Loom's WMMA
// dequant path is the only other claimant for any format).
//
// The MUL_MAT_ID kernels read the expert table of the HRX MoE router bundle (counts[E], then
// assignments[E][token_count]); they do not use the partition table.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "ggml.h"
#include "graph/op-params.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "hrx_prefill_gemm";

// Smallest prompt batch the MUL_MAT_ID matchers take; smaller batches stay on the decode paths.
constexpr int64_t kMinPrefillTokens = 32;
// IQ3_S / IQ4_NL experts have no other fast path above the decode kernels' 4 tokens: the Loom WMMA
// MUL_MAT_ID took 5.4 ms per IQ3_S gate/up dispatch on Qwen3.8-Flash-Next (HRX profile, 2026-10-21),
// so these take every batch from 5 tokens.
constexpr int64_t kMinPrefillTokensIQ = 5;
// NVFP4 has no add-on path between the token kernels (2..8) and this GEMM, and the fork's own kquant
// decode stops at 8 tokens, so this format takes over from 9. The other formats keep 32 because Loom's
// WMMA dequant path is the measured-incumbent there; this floor is unmeasured against it (draft).
constexpr int64_t kMinPrefillTokensNVFP4 = 9;

// IQ2_S experts (Qwen3.8-Flash-Next UD-IQ3_XXS gate / up) have no add-on decode kernel, and once the fork lets
// their prompt batches run here the loader places the expert weights in HRX memory, where a CPU decode is far
// slower (UD-IQ3_XXS tg128 12.82 -> 0.64 tok/s with decode left on the CPU). So this GEMM takes every IQ2_S batch,
// one token included. GGML_HRX_HIP_IQ2S_MIN_TOKENS overrides the floor; the fork reads the same variable
// (qwen4exp-hrx-support.h) so both sides agree.
int64_t iq2s_min_tokens() {
    static const int64_t value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_IQ2S_MIN_TOKENS");
        const int64_t v  = env == nullptr || *env == '\0' ? 1 : std::atoll(env);
        return v < 1 ? int64_t{ 1 } : v;
    }();
    return value;
}

int64_t min_prefill_tokens(ggml_type type) {
    if (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ4_NL) {
        return kMinPrefillTokensIQ;
    }
    if (type == GGML_TYPE_IQ2_S) {
        return iq2s_min_tokens();
    }
    return type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0 ? kMinPrefillTokensNVFP4 : kMinPrefillTokens;
}

const std::vector<const char *> & launch_parameter_names() {
    static const std::vector<const char *> names = { "K",        "N",        "T",        "R",        "in_route_count",
                                                     "E",        "in_nb_g",  "in_nb_r",  "in_nb_t",  "out_nb_g",
                                                     "out_nb_r", "out_nb_t", "w_nb_g",   "w_nb_n" };
    return names;
}

int64_t param(const std::map<std::string, int64_t> & p, const char * name) {
    const auto it = p.find(name);
    return it == p.end() ? -1 : it->second;
}

// grid x = output column tiles, y = groups (experts / heads), z = row tiles of ROW_TILE rows (bmm only)
template <int COLUMNS, int ROW_TILE, uint32_t THREADS> bool launch_prefill(const std::map<std::string, int64_t> & p,
                                                           HipLaunchGeometry &                   geometry) {
    const int64_t n = param(p, "N"), e = param(p, "E"), t = param(p, "T");
    if (n <= 0 || e <= 0 || t <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n + COLUMNS - 1) / COLUMNS), static_cast<uint32_t>(e),
                                 ROW_TILE > 0 ? static_cast<uint32_t>((t + ROW_TILE - 1) / ROW_TILE) : 1u };
    geometry.workgroup_size  = { THREADS, 1, 1 };
    return true;
}

struct PrefillKernel {
    const char *      symbol;
    HipLaunchFunction launch;
    bool              swiglu;
    bool              mmid;
};

// <fmt>_m<rows>_w<waves>; columns per workgroup: 32 * waves, 16 * waves for swiglu and the m128 tiles
const PrefillKernel kMmidQ4K    = { "hrx_prefill_mmid_q4_k_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kMmidQ6K    = { "hrx_prefill_mmid_q6_k_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kMmidMxfp4  = { "hrx_prefill_mmid_mxfp4_m128_w8", launch_prefill<128, 0, 256>, false, true };
const PrefillKernel kMmidQ8_0   = { "hrx_prefill_mmid_q8_0_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kSwigluQ4K  = { "hrx_prefill_mmid_swiglu_q4_k_m64_w4", launch_prefill<64, 0, 128>, true, true };
const PrefillKernel kMmidQ5_1   = { "hrx_prefill_mmid_q5_1_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kMmidQ5K    = { "hrx_prefill_mmid_q5_k_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kSwigluQ5K  = { "hrx_prefill_mmid_swiglu_q5_k_m64_w4", launch_prefill<64, 0, 128>, true, true };
const PrefillKernel kMmidIQ4NL  = { "hrx_prefill_mmid_iq4_nl_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kMmidIQ3S   = { "hrx_prefill_mmid_iq3_s_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kSwigluIQ3S = { "hrx_prefill_mmid_swiglu_iq3_s_m64_w4", launch_prefill<64, 0, 128>, true, true };
// IQ2_S (Qwen3.8-Flash-Next UD-IQ3_XXS routed gate / up): GEAK-authored kernels, same tile geometry as IQ3_S
const PrefillKernel kMmidIQ2S   = { "hrx_prefill_mmid_iq2_s_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kSwigluIQ2S = { "hrx_prefill_mmid_swiglu_iq2_s_m64_w4", launch_prefill<64, 0, 128>, true, true };
const PrefillKernel kSwigluIQ2SW8 = { "hrx_prefill_mmid_swiglu_iq2_s_m64_w8", launch_prefill<128, 0, 256>, true, true };
// IQ4_XS (Qwen3.8-Flash-Next UD-IQ4_XS routed gate / up, 17 of 48 blocks): the IQ4_NL code book with 6-bit block scales
const PrefillKernel kMmidIQ4XS   = { "hrx_prefill_mmid_iq4_xs_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kSwigluIQ4XS = { "hrx_prefill_mmid_swiglu_iq4_xs_m64_w4", launch_prefill<64, 0, 128>, true, true };
// Q5_0 (Qwen3.8-Flash-Next UD-IQ4_XS routed down, 33 of 48 blocks)
const PrefillKernel kMmidQ5_0    = { "hrx_prefill_mmid_q5_0_m64_w4", launch_prefill<128, 0, 128>, false, true };
// 8-wave widths of the same 64-row tile (256 weight rows per workgroup), for the routed down shape (see mmid_fitted)
const PrefillKernel kMmidIQ4NLW8 = { "hrx_prefill_mmid_iq4_nl_m64_w8", launch_prefill<256, 0, 256>, false, true };
const PrefillKernel kMmidQ5_0W8  = { "hrx_prefill_mmid_q5_0_m64_w8", launch_prefill<256, 0, 256>, false, true };
const PrefillKernel kMmidNvfp4  = { "hrx_prefill_mmid_nvfp4_m128_w8", launch_prefill<128, 0, 256>, false, true };
const PrefillKernel kMmidQ2_0   = { "hrx_prefill_mmid_q2_0_m64_w4", launch_prefill<128, 0, 128>, false, true };
const PrefillKernel kBmmQ8_0    = { "hrx_prefill_bmm_q8_0_m64_w4", launch_prefill<128, 64, 128>, false, false };
const char * const  kMmQ8_0     = "hrx_prefill_mm_q8_0_m64_w4";
const char * const  kMmNvfp4    = "hrx_prefill_mm_nvfp4_m64_w4";

void register_prefill_kernel(const PrefillKernel & k) {
    std::vector<KernelBindingDefinition> bindings;
    bindings.push_back({ "input", ResourceAccess::Read });
    if (k.mmid) {
        bindings.push_back({ "expert_table", ResourceAccess::Read });
    }
    bindings.push_back({ k.swiglu ? "gate_weight" : "weight", ResourceAccess::Read });
    if (k.swiglu) {
        bindings.push_back({ "up_weight", ResourceAccess::Read });
    }
    bindings.push_back({ "output", ResourceAccess::Write });
    register_checked_hip_kernel({ k.symbol, kCodeObject, bindings, launch_parameter_names(), { "N", "E", "T" }, k.launch });
}

const PrefillKernel * mmid_kernel_for(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return &kMmidQ4K;
        case GGML_TYPE_Q6_K: return &kMmidQ6K;
        case GGML_TYPE_MXFP4: return &kMmidMxfp4;
        case GGML_TYPE_Q8_0: return &kMmidQ8_0;
        case GGML_TYPE_Q5_1: return &kMmidQ5_1;
        case GGML_TYPE_Q5_K: return &kMmidQ5K;
        case GGML_TYPE_IQ4_NL: return &kMmidIQ4NL;
        case GGML_TYPE_IQ3_S: return &kMmidIQ3S;
        case GGML_TYPE_IQ2_S: return &kMmidIQ2S;
        case GGML_TYPE_IQ4_XS: return &kMmidIQ4XS;
        case GGML_TYPE_Q5_0: return &kMmidQ5_0;
        case GGML_TYPE_NVFP4: return &kMmidNvfp4;
        case GGML_TYPE_Q2_0: return &kMmidQ2_0;
        default: return nullptr;
    }
}

// Routed-expert fit for Qwen3.8-Flash-Next (engine #572), both GGUF files: 512 experts, 10 routes per token, so an
// 80 / 512 / 2048-token prompt batch gives each expert ~1.6 / ~10 / ~40 routed rows. The 64-row tile is LDS-bound at
// 3 waves per SIMD with 4 waves per workgroup; the same tile at 8 waves (twice the weight rows per workgroup, same
// LDS) runs 6. Measured with tools/test-hrx-prefill-gemm on the files' own expert tensors (skewed routing, 4 paired
// A/B rounds, medians, 2026-11-12, performance mode), the 8-wave width is bit-identical (each output column keeps
// its accumulation order) and:
//   down 640 -> 2560, IQ4_NL: 1.775 -> 1.595 ms (80 tokens), 3.451 -> 3.153 (512), 5.772 -> 5.271 (2048)
//   down 640 -> 2560, Q5_0:   1.904 -> 1.701 ms (80),        3.589 -> 3.214 (512), 5.814 -> 5.226 (2048)
//   gate/up 2560 -> 640 + swiglu, IQ2_S (6 pairs): 3.98 -> 3.90 ms (256 tokens), 4.985 -> 4.900 (512),
//     9.736 -> 9.080 (2048); uniform routing 4.361 -> 4.171 (512), 9.54 -> 9.08 (2048); slower at 80 tokens
//     (2.33 -> 2.9-3.2 ms, 2 clean pairs); see iq2s_swiglu_wide
//   gate/up + swiglu, IQ4_XS: slower at 80 tokens (3.31 -> 4.05 ms), so it keeps 4 waves
// GGML_HRX_HIP_MMID_TILE_FIT=0 restores the 4-wave tile everywhere.
bool env_flag(const char * name, bool fallback) {
    const char * env = std::getenv(name);
    return env == nullptr || *env == '\0' ? fallback : std::atoi(env) != 0;
}

bool mmid_tile_fit_enabled() {
    static const bool value = env_flag("GGML_HRX_HIP_MMID_TILE_FIT", true);
    return value;
}

// IQ4_XS gate/up and Q5_0 down (UD-IQ4_XS) ran on the Loom WMMA MUL_MAT_ID before; GGML_HRX_HIP_MMID_IQ4XS_Q5_0=0 sends
// them back there (the A/B arm, and the way out).
bool mmid_iq4xs_q5_0_enabled() {
    static const bool value = env_flag("GGML_HRX_HIP_MMID_IQ4XS_Q5_0", true);
    return value;
}

bool mmid_format_enabled(ggml_type type) {
    return (type != GGML_TYPE_IQ4_XS && type != GGML_TYPE_Q5_0) || mmid_iq4xs_q5_0_enabled();
}

// the down-projection class the 8-wave width was measured on: a wide output from a short reduction
const PrefillKernel * mmid_fitted(const PrefillKernel * k, const CommonMulMatIdMatch & m) {
    if (k == nullptr || !mmid_tile_fit_enabled() || m.output_size < 2048 || m.input_size > 1024) {
        return k;
    }
    if (k == &kMmidIQ4NL) {
        return &kMmidIQ4NLW8;
    }
    if (k == &kMmidQ5_0) {
        return &kMmidQ5_0W8;
    }
    return k;
}

// IQ2_S gate/up (UD-IQ3_XXS): the 8-wave width measured faster at ~10 and ~40 routed rows per expert (512 / 2048
// tokens), within the spread at ~5 (256 tokens) and slower at ~1.6 (80 tokens). The switch point, 8 rows per expert
// on average, is a choice between those measured densities.
bool iq2s_swiglu_wide(const CommonMulMatIdMatch & m) {
    return mmid_tile_fit_enabled() && m.token_count * m.route_count >= 8 * m.expert_count;
}

bool k_supported(ggml_type type, int64_t k) {
    if (type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K || type == GGML_TYPE_IQ3_S ||
        type == GGML_TYPE_IQ2_S || type == GGML_TYPE_IQ4_XS) {
        return k % 256 == 0;
    }
    if (type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0) {
        return k % 64 == 0;  // 64-value (super) blocks
    }
    return k % 32 == 0;
}

bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

// The kernels read f32 rows as float4 and Q4_K blocks as 16-byte vectors.
bool aligned16(const Value & v) {
    return v.storage_offset % 16 == 0;
}

struct GemmShape {
    int64_t K = 0, N = 0, T = 0, R = 1, in_route_count = 1, E = 0;
    int64_t in_nb_g = 0, in_nb_r = 0, in_nb_t = 0, out_nb_g = 0, out_nb_r = 0, out_nb_t = 0, w_nb_g = 0, w_nb_n = 0;
};

// The prefill_gemm tile family resolves 16 output columns per lane group and has no representation for a partial
// fragment, so a shape is only admissible when N is a whole number of tiles. A partial tail aliases whole lanes onto
// row N-1 and returns garbage; measured on the generated shapes, every N not a multiple of 16 case failed (N = 17 as well as
// N = 1), while N = 16 passed. One definition, used by every matcher that feeds these tiles.
constexpr int64_t kTileColumns = 16;

bool tile_n_ok(int64_t N) {
    return N >= kTileColumns && N % kTileColumns == 0;
}

// Declining sends the shape to the generic matmul, which is correct but slower, so say which shape fell off and why
// when GGML_HRX_LOG_DISPATCH is set. Silent otherwise: a healthy run must not print anything new.
bool decline_width(int64_t N, const char * path, int64_t K, int64_t T) {
    static const bool log = std::getenv("GGML_HRX_LOG_DISPATCH") != nullptr;
    if (log) {
        std::fprintf(stderr,
                     "ggml_hrx dispatch: %s declined N=%lld (%s) K=%lld T=%lld\n", path, (long long) N,
                     N % kTileColumns != 0 ? "not a multiple of the 16-column tile" : "shorter than one 16-column tile",
                     (long long) K, (long long) T);
    }
    return false;
}

bool put_shape(Dispatch & dispatch, const GemmShape & s) {
    const int64_t values[] = { s.K,       s.N,        s.T,        s.R,        s.in_route_count, s.E,      s.in_nb_g,
                               s.in_nb_r, s.in_nb_t,  s.out_nb_g, s.out_nb_r, s.out_nb_t,       s.w_nb_g, s.w_nb_n };
    const auto & names = launch_parameter_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (!fits_u32(values[i])) {
            return false;
        }
        dispatch.kernel.integer_parameters.emplace(names[i], values[i]);
    }
    return true;
}

bool mmid_shape(const CommonMulMatIdMatch & m, GemmShape & s, const char * path) {
    const Value & w = *m.weight;
    // the same tile feeds both MoE entry points, so the caller says which one declined
    if (!tile_n_ok(m.output_size)) {
        return decline_width(m.output_size, path, m.input_size, m.token_count);
    }
    if (!k_supported(w.type, m.input_size) || m.token_count < min_prefill_tokens(w.type) || !aligned16(*m.input) ||
        !aligned16(w) || w.nb[0] != ggml_type_size(w.type) || w.nb[1] != ggml_row_size(w.type, m.input_size)) {
        return false;
    }
    s.K              = m.input_size;
    s.N              = m.output_size;
    s.T              = m.token_count;
    s.R              = m.route_count;
    s.in_route_count = m.input_route_count;
    s.E              = m.expert_count;
    s.in_nb_r        = m.input_size;
    s.in_nb_t        = m.input_size * m.input_route_count;
    s.out_nb_r       = m.output_size;
    s.out_nb_t       = m.output_size * m.route_count;
    s.w_nb_n         = static_cast<int64_t>(w.nb[1]);
    s.w_nb_g         = static_cast<int64_t>(w.nb[2]);
    return true;
}

bool match_mmid_prefill(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    const CommonMulMatIdMatch match = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!match.matched()) {
        return false;
    }
    if (!mmid_format_enabled(match.weight->type)) {
        return false;
    }
    const PrefillKernel * kernel = mmid_fitted(mmid_kernel_for(match.weight->type), match);
    GemmShape             shape;
    if (kernel == nullptr || !mmid_shape(match, shape, "hip.mul_mat_id_prefill")) {
        return false;
    }
    CommandPlanMoeRoutingBundle routing;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, match, dispatch_match, routing)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kernel->symbol));
    if (!put_shape(dispatch, shape)) {
        return false;
    }
    dispatch.bindings.push_back({ match.input->id, 0, match.input->byte_count });
    dispatch.bindings.push_back({ routing.expert_table, 0, routing.expert_table_byte_count });
    dispatch.bindings.push_back({ match.weight->id, 0, match.weight->byte_count });
    dispatch.bindings.push_back({ match.output->id, 0, match.output->byte_count });
    dispatch_match.covered_nodes.push_back(context.root_index);
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool node_uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// gate = MUL_MAT_ID(gate_exps, x), up = MUL_MAT_ID(up_exps, x), out = GLU swiglu(gate, up); the root is
// either projection.
bool match_mmid_swiglu_prefill(const DispatchMatchContext & context, DispatchMatch & dispatch_match) {
    if (!context.graph.has_index()) {
        return false;
    }
    const CommonMulMatIdMatch root = common_match_mul_mat_id_any_format(context.graph, context.root_node, context.plan);
    if (!root.matched() || (root.weight->type != GGML_TYPE_Q4_K && root.weight->type != GGML_TYPE_Q5_K &&
                            root.weight->type != GGML_TYPE_IQ3_S && root.weight->type != GGML_TYPE_IQ2_S &&
                            root.weight->type != GGML_TYPE_IQ4_XS) ||
        !mmid_format_enabled(root.weight->type)) {
        return false;
    }
    const auto & consumers = context.graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr || consumers.front()->op != GGML_OP_GLU) {
        return false;
    }
    const GraphNode * glu    = consumers.front();
    const GluParams * glu_params = op_params_as<GluParams>(glu->params);
    if (glu->inputs.size() != 2 || !common_mul_mat_id_is_swiglu_params(glu->params) ||
        (glu_params != nullptr && glu_params->swapped) || !node_uncovered(context, glu)) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    if (!root_is_gate && glu->inputs[1] != context.root_node->output) {
        return false;
    }
    const ValueId     peer_id   = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer_node = context.graph.index().producer(peer_id);
    if (peer_node == nullptr || peer_node == context.root_node || peer_node->op != GGML_OP_MUL_MAT_ID ||
        !node_uncovered(context, peer_node)) {
        return false;
    }
    const auto & peer_consumers = context.graph.index().consumers(peer_id);
    if (peer_consumers.size() != 1 || peer_consumers.front() != glu) {
        return false;
    }
    const CommonMulMatIdMatch peer = common_match_mul_mat_id_any_format(context.graph, peer_node, context.plan);
    if (!peer.matched() || peer.weight->type != root.weight->type || peer.input->id != root.input->id ||
        peer.route_ids->id != root.route_ids->id || peer.input_size != root.input_size ||
        peer.output_size != root.output_size || peer.token_count != root.token_count ||
        peer.route_count != root.route_count || peer.input_route_count != root.input_route_count ||
        peer.expert_count != root.expert_count || peer.weight->nb[1] != root.weight->nb[1] ||
        peer.weight->nb[2] != root.weight->nb[2] || !aligned16(*peer.weight)) {
        return false;
    }
    const Value * output = context.graph.values().find(glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_mul_mat_id_same_shape(*output, *root.output)) {
        return false;
    }
    const CommonMulMatIdMatch & gate = root_is_gate ? root : peer;
    const CommonMulMatIdMatch & up   = root_is_gate ? peer : root;
    GemmShape                   shape;
    if (!mmid_shape(gate, shape, "hip.mul_mat_id_swiglu_prefill")) {
        return false;
    }
    CommandPlanMoeRoutingBundle routing;
    if (!common_mul_mat_id_ensure_moe_routing_bundle(context, gate, dispatch_match, routing)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(
        root.weight->type == GGML_TYPE_Q5_K  ? kSwigluQ5K.symbol :
        root.weight->type == GGML_TYPE_IQ3_S ? kSwigluIQ3S.symbol :
        root.weight->type == GGML_TYPE_IQ2_S ? (iq2s_swiglu_wide(gate) ? kSwigluIQ2SW8.symbol : kSwigluIQ2S.symbol) :
        root.weight->type == GGML_TYPE_IQ4_XS ? kSwigluIQ4XS.symbol :
                                               kSwigluQ4K.symbol));
    if (!put_shape(dispatch, shape)) {
        return false;
    }
    dispatch.bindings.push_back({ gate.input->id, 0, gate.input->byte_count });
    dispatch.bindings.push_back({ routing.expert_table, 0, routing.expert_table_byte_count });
    dispatch.bindings.push_back({ gate.weight->id, 0, gate.weight->byte_count });
    dispatch.bindings.push_back({ up.weight->id, 0, up.weight->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    const GraphNode * gate_node = root_is_gate ? context.root_node : peer_node;
    const GraphNode * up_node   = root_is_gate ? peer_node : context.root_node;
    if (!append_covered_node_index_once(context.graph, context.covered_nodes, gate_node, dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, up_node, dispatch_match.covered_nodes) ||
        !append_covered_node_index_once(context.graph, context.covered_nodes, glu, dispatch_match.covered_nodes)) {
        return false;
    }
    dispatch_match.dispatches.push_back(std::move(dispatch));
    return true;
}

// out[g][t][n] = sum_k W[g][n][k] * x[g][t][k]: weight [K, N, G] Q8_0 packed, input [K, T, G] f32 with
// unit element stride and any 16-byte multiple row/group strides, output [N, T, G] f32 packed.
bool match_batched_q8_0(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * w   = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (w == nullptr || x == nullptr || out == nullptr || w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 ||
        out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1], G = w->ne[2], T = x->ne[1];
    if (!tile_n_ok(N)) {
        return decline_width(N, "hip.mul_mat_batched_q8_0", K, T);
    }
    if (G < 2 || K % 32 != 0 || w->ne[3] != 1 || x->ne[0] != K || x->ne[2] != G || x->ne[3] != 1 ||
        out->ne[0] != N || out->ne[1] != T || out->ne[2] != G || out->ne[3] != 1 || T < 1) {
        return false;
    }
    if (w->nb[1] != ggml_row_size(GGML_TYPE_Q8_0, K) || w->nb[2] != w->nb[1] * static_cast<size_t>(N) ||
        x->nb[0] != sizeof(float) || x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || !aligned16(*x) ||
        out->nb[0] != sizeof(float) || out->nb[1] != sizeof(float) * static_cast<size_t>(N) ||
        out->nb[2] != out->nb[1] * static_cast<size_t>(T) || out->alias_source.value >= 0 ||
        x->storage == out->storage || w->storage == out->storage) {
        return false;
    }
    GemmShape s;
    s.K        = K;
    s.N        = N;
    s.T        = T;
    s.E        = G;
    s.in_nb_g  = static_cast<int64_t>(x->nb[2] / sizeof(float));
    s.in_nb_t  = static_cast<int64_t>(x->nb[1] / sizeof(float));
    s.out_nb_g = N * T;
    s.out_nb_t = N;
    s.w_nb_g   = static_cast<int64_t>(w->nb[2]);
    s.w_nb_n   = static_cast<int64_t>(w->nb[1]);
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kBmmQ8_0.symbol));
    if (!put_shape(dispatch, s)) {
        return false;
    }
    dispatch.bindings.push_back({ x->id, 0, x->byte_count });
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}


bool is_bias_of(const Value & v, int64_t n) {
    if (v.type != GGML_TYPE_F32 || !v.contiguous || v.ne[0] != n || v.storage_offset % 4 != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

// out = W x (+ bias) (+ residual): weight [K, N] Q8_0 or NVFP4 packed, input [K, T] f32 packed, T >= 32.
bool match_dense_prefill_mm(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2 || !context.graph.has_index()) {
        return false;
    }
    const Value * w   = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (w == nullptr || x == nullptr || out == nullptr || (w->type != GGML_TYPE_Q8_0 && w->type != GGML_TYPE_NVFP4) ||
        x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32) {
        return false;
    }
    const int64_t K = w->ne[0], N = w->ne[1], T = x->ne[1];
    if (!tile_n_ok(N)) {
        return decline_width(N, "hip.mul_mat_q8_0_prefill", K, T);
    }
    if (!k_supported(w->type, K) || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[0] != K || x->ne[2] != 1 || x->ne[3] != 1 ||
        out->ne[0] != N || out->ne[1] != T || out->ne[2] != 1 || out->ne[3] != 1 ||
        T < min_prefill_tokens(w->type)) {
        return false;
    }
    if (w->nb[1] != ggml_row_size(w->type, K) || !x->contiguous || !out->contiguous || !aligned16(*x) ||
        x->storage == out->storage) {
        return false;
    }
    // up to two single-consumer ADDs: a bias row and / or a residual of the output's shape
    const Value *                  current  = out;
    const Value *                  bias     = nullptr;
    const Value *                  residual = nullptr;
    std::vector<const GraphNode *> adds;
    for (int i = 0; i < 2; ++i) {
        const GraphNode * add = common_mul_mat_id_find_only_consumer_with_op(context.graph, current->id, GGML_OP_ADD);
        if (add == nullptr || !common_mul_mat_id_binary_node_is_add(*add) || add->inputs.size() != 2) {
            break;
        }
        const bool    lhs   = add->inputs[0] == current->id;
        const Value * other = context.graph.values().find(lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum   = context.graph.values().find(add->output);
        if (other == nullptr || sum == nullptr || sum->type != GGML_TYPE_F32 || !sum->contiguous ||
            !common_mul_mat_id_same_shape(*sum, *out) || (!lhs && add->inputs[1] != current->id)) {
            break;
        }
        // the fused dispatch runs at the MUL_MAT's place, so the addend must be ready by then
        if (const GraphNode * producer = context.graph.index().producer(other->id)) {
            size_t producer_index = 0;
            if (!context.graph.index().node_index(producer, producer_index) ||
                producer_index >= context.root_index) {
                break;
            }
        }
        if (bias == nullptr && is_bias_of(*other, N)) {
            bias = other;
        } else if (residual == nullptr && other->type == GGML_TYPE_F32 && other->contiguous &&
                   common_mul_mat_id_same_shape(*other, *out) && other->storage_offset % 4 == 0) {
            residual = other;
        } else {
            break;
        }
        adds.push_back(add);
        current = sum;
    }
    if (current->storage == x->storage || (bias != nullptr && current->storage == bias->storage)) {
        return false;
    }
    GemmShape s;
    s.K       = K;
    s.N       = N;
    s.T       = T;
    s.E       = 1;
    s.in_nb_t = K;
    s.out_nb_t = N;
    s.w_nb_g  = static_cast<int64_t>(w->nb[1]) * N;
    s.w_nb_n  = static_cast<int64_t>(w->nb[1]);
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(w->type == GGML_TYPE_NVFP4 ? kMmNvfp4 : kMmQ8_0));
    if (!put_shape(dispatch, s)) {
        return false;
    }
    dispatch.kernel.integer_parameters.emplace("has_bias", bias != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("has_residual", residual != nullptr ? 1 : 0);
    dispatch.bindings.push_back({ x->id, 0, x->byte_count });
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    // an unused bias / residual slot binds the input (already written; the kernel does not read it)
    const Value * b = bias != nullptr ? bias : x;
    const Value * r = residual != nullptr ? residual : x;
    dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    dispatch.bindings.push_back({ r->id, 0, r->byte_count });
    dispatch.bindings.push_back({ current->id, 0, current->byte_count });
    if (!append_covered_node_index_once(context.graph, context.covered_nodes, node, match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add : adds) {
        if (!append_covered_node_index_once(context.graph, context.covered_nodes, add, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_prefill_gemm_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    for (const PrefillKernel * k : { &kMmidQ4K, &kMmidQ6K, &kMmidMxfp4, &kMmidQ8_0, &kSwigluQ4K, &kBmmQ8_0, &kMmidQ5_1, &kMmidQ5K,
                                     &kSwigluQ5K, &kMmidIQ4NL, &kMmidIQ3S, &kSwigluIQ3S, &kMmidNvfp4, &kMmidQ2_0,
                                     &kMmidIQ2S, &kSwigluIQ2S, &kMmidIQ4XS, &kSwigluIQ4XS, &kMmidQ5_0, &kMmidIQ4NLW8,
                                     &kMmidQ5_0W8, &kSwigluIQ2SW8 }) {
        register_prefill_kernel(*k);
    }
    std::vector<const char *> mm_parameters = launch_parameter_names();
    mm_parameters.push_back("has_bias");
    mm_parameters.push_back("has_residual");
    for (const char * mm_symbol : { kMmQ8_0, kMmNvfp4 }) {
        register_checked_hip_kernel({ mm_symbol,
                              kCodeObject,
                              { { "input", ResourceAccess::Read },
                                { "weight", ResourceAccess::Read },
                                { "bias", ResourceAccess::Read },
                                { "residual", ResourceAccess::Read },
                                { "output", ResourceAccess::ReadWrite } },
                              mm_parameters,
                              { "N", "E", "T" },
                              launch_prefill<128, 64, 128> });
    }
    // above common.mul_mat_id_swiglu.f32_f32_wmma (200) and common.mul_mat_id.f32_f32_wmma (100); the
    // post-op (180) and decode (150, <= 4 tokens) matchers keep their batches
    registry.add({ "hip.mul_mat_id_swiglu_prefill", GGML_OP_MUL_MAT_ID, DispatchMatchKind::Fused, 210,
                   DispatchSource::Common, match_mmid_swiglu_prefill });
    registry.add({ "hip.mul_mat_id_prefill", GGML_OP_MUL_MAT_ID, DispatchMatchKind::SingleOp, 120,
                   DispatchSource::Common, match_mmid_prefill });
    registry.add({ "hip.mul_mat_batched_q8_0", GGML_OP_MUL_MAT, DispatchMatchKind::SingleOp, 50, DispatchSource::Common,
                   match_batched_q8_0 });
    // above common.mul_mat_postops.f32_f32_wmma (180) and common.mul_mat.f32_f32_wmma (80)
    registry.add({ "hip.mul_mat_q8_0_prefill", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 185, DispatchSource::Common,
                   match_dense_prefill_mm });
}

}  // namespace ggml::hrx
