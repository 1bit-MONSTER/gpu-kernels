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

// One-token routed MoE down projection on Q6_K experts -> moe_down_q6k_f32_next_q8 (kernels/moe_down_q6k.hip) and
// on Q4_K experts -> moe_down_q4k_q8_next_q8 (kernels/moe_down_q4k.hip):
//
//   out += sum_r w[r] * W[id[r]] x[r];  next_q8 = block_q8_1_x4(rmsnorm(out) * norm_w)
//
// There is no matcher here: ggml-hrx's llm.routed_ffn.decode_down_next_q8 (dispatch-routed-ffn.cpp) matches the
// MUL_MAT_ID + weighted reduce + residual ADD + next RMS_NORM x weight itself, builds the Loom dispatch, and offers
// it to the hook installed below (set_hip_routed_down_hook). The hook only swaps the kernel: the bindings, the
// in-place residual alias, the completion counter and the q8 alternate stay the matcher's.
//
// The fork has one routed-down hook, so this file installs one hook that serves both formats, each behind its own
// gate and only when its code object is embedded:
//   GGML_HRX_HIP_MOE_DOWN=1      Q6_K experts with f32 input (Qwen3-Coder-30B-A3B's Q6_K down layers); unset or 0
//                                keeps the Loom kernel qwen3_moe_routed_down_q6k_f32_wave64_next_q8.
//   GGML_HRX_HIP_MOE_DOWN_Q4K=1  Q4_K experts with the q8_1_x4 input alternate (the Q4_K down layers); unset or 0
//                                keeps the Loom kernel qwen3_moe_routed_down_q4k_q8_1_x4_next_q8.
// The gates are independent: GGML_HRX_HIP_MOE_DOWN=1 alone leaves Q4_K on Loom.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace ggml::hrx {
#ifdef GGML_HRX_HIP_ROUTED_DOWN_HOOK
namespace {

// Both kernels: 2 channels per wave x 8 waves of 32 per workgroup (moe_down_q6k.hip MD_CPW / MD_WPG,
// moe_down_q4k.hip kChanPerWave / kWavesPerWg), so output_size/16 workgroups of 256 work-items.
constexpr uint32_t kChannelsPerWorkgroup = 16;
constexpr uint32_t kThreads              = 256;

bool g_q6k_embedded = false;
bool g_q4k_embedded = false;

bool enabled() {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_HIP_MOE_DOWN");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return on;
}

bool q4k_enabled() {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_HIP_MOE_DOWN_Q4K");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return on;
}

bool launch_moe_down(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const auto n = p.find("output_size");
    if (n == p.end() || n->second <= 0 || n->second % 128 != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kChannelsPerWorkgroup - 1) / kChannelsPerWorkgroup),
                                 1, 1 };
    geometry.workgroup_size  = { kThreads, 1, 1 };
    return true;
}

bool set_kernel(const HipRoutedDownArgs & a, Dispatch & dispatch, const char * kernel) {
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &a.eps, sizeof(eps_bits));
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kernel));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("input_size", a.input_size);
    ip.emplace("route_count", a.route_count);
    ip.emplace("route_id_stride", a.route_id_stride);
    ip.emplace("expert_count", a.expert_count);
    ip.emplace("output_size", a.output_size);
    ip.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    return true;
}

bool hip_routed_down_q6k(const HipRoutedDownArgs & a, Dispatch & dispatch) {
    if (!enabled() || a.weight_type != GGML_TYPE_Q6_K || a.input_is_q8 || a.token_count != 1 ||
        a.input_size <= 0 || a.input_size % 256 != 0 || a.output_size <= 0 || a.output_size % 128 != 0 ||
        a.route_count < 1 || a.route_count > a.route_id_stride || a.expert_count < 1 || dispatch.bindings.size() != 8) {
        return false;
    }
    return set_kernel(a, dispatch, "moe_down_q6k_f32_next_q8");
}

// The q8_1_x4 input is [route_count][input_size/128] groups of 144 B; the kernel walks it in 256-value Q4_K blocks.
bool hip_routed_down_q4k(const HipRoutedDownArgs & a, Dispatch & dispatch) {
    if (!q4k_enabled() || a.weight_type != GGML_TYPE_Q4_K || !a.input_is_q8 || a.token_count != 1 ||
        a.input_size <= 0 || a.input_size % 256 != 0 || a.output_size <= 0 || a.output_size % 128 != 0 ||
        a.route_count < 1 || a.route_count > a.route_id_stride || a.expert_count < 1 || dispatch.bindings.size() != 8) {
        return false;
    }
    return set_kernel(a, dispatch, "moe_down_q4k_q8_next_q8");
}

bool hip_routed_down(const HipRoutedDownArgs & a, Dispatch & dispatch) {
    return (g_q6k_embedded && hip_routed_down_q6k(a, dispatch)) ||
           (g_q4k_embedded && hip_routed_down_q4k(a, dispatch));
}

}  // namespace

// Registers each kernel whose code object this build embeds, and installs the hook when either is.
void register_hip_moe_down_q6k_dispatch(DispatchRegistryBuilder &) {
    g_q6k_embedded = hip_code_object_embedded("moe_down_q6k");
    g_q4k_embedded = hip_code_object_embedded("moe_down_q4k");
    if (g_q6k_embedded) {
        register_checked_hip_kernel({
            "moe_down_q6k_f32_next_q8",
            "moe_down_q6k",
            { { "input", ResourceAccess::Read },
              { "route_ids", ResourceAccess::Read },
              { "route_weights", ResourceAccess::Read },
              { "weight", ResourceAccess::Read },
              { "output", ResourceAccess::ReadWrite },
              { "norm_weight", ResourceAccess::Read },
              { "completion_counter", ResourceAccess::ReadWrite },
              { "next_q8", ResourceAccess::Write } },
            { "input_size", "route_count", "route_id_stride", "expert_count", "output_size", "eps_bits" },
            { "output_size" },
            launch_moe_down,
        });
    }
    if (g_q4k_embedded) {
        register_checked_hip_kernel({
            "moe_down_q4k_q8_next_q8",
            "moe_down_q4k",
            { { "input_q8", ResourceAccess::Read },
              { "route_ids", ResourceAccess::Read },
              { "route_weights", ResourceAccess::Read },
              { "weight", ResourceAccess::Read },
              { "output", ResourceAccess::ReadWrite },
              { "norm_weight", ResourceAccess::Read },
              { "completion_counter", ResourceAccess::ReadWrite },
              { "next_q8", ResourceAccess::Write } },
            { "input_size", "route_count", "route_id_stride", "expert_count", "output_size", "eps_bits" },
            { "output_size" },
            launch_moe_down,
        });
    }
    if (g_q6k_embedded || g_q4k_embedded) {
        set_hip_routed_down_hook(hip_routed_down);
    }
}
#else
// A fork without the routed-down hook: nothing to install, the Loom kernel keeps the op.
void register_hip_moe_down_q6k_dispatch(DispatchRegistryBuilder &) {}
#endif

}  // namespace ggml::hrx
