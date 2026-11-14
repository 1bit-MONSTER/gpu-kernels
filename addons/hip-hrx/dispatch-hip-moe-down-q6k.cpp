// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// One-token routed MoE down projection on Q6_K experts -> moe_down_q6k_f32_next_q8 (kernels/moe_down_q6k.hip):
//
//   out += sum_r w[r] * W[id[r]] x[r];  next_q8 = block_q8_1_x4(rmsnorm(out) * norm_w)
//
// There is no matcher here: ggml-hrx's llm.routed_ffn.decode_down_next_q8 (dispatch-routed-ffn.cpp) matches the
// MUL_MAT_ID + weighted reduce + residual ADD + next RMS_NORM x weight itself, builds the Loom dispatch, and offers
// it to the hook installed below (set_hip_routed_down_hook). The hook only swaps the kernel: the bindings, the
// in-place residual alias, the completion counter and the q8 alternate stay the matcher's.
//
// Opt-in: GGML_HRX_HIP_MOE_DOWN=1 takes Q6_K experts with f32 input (Qwen3-Coder-30B-A3B's Q6_K down layers);
// unset or 0 keeps the Loom kernel qwen3_moe_routed_down_q6k_f32_wave64_next_q8.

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

constexpr uint32_t kChannelsPerWorkgroup = 16;   // MD_CPW 2 x MD_WPG 8 in the kernel
constexpr uint32_t kThreads              = 256;  // MD_WPG 8 waves of 32

bool enabled() {
    static const bool on = [] {
        const char * env = std::getenv("GGML_HRX_HIP_MOE_DOWN");
        return env != nullptr && std::atoi(env) != 0;
    }();
    return on;
}

bool launch_moe_down_q6k(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const auto n = p.find("output_size");
    if (n == p.end() || n->second <= 0 || n->second % 128 != 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kChannelsPerWorkgroup - 1) / kChannelsPerWorkgroup),
                                 1, 1 };
    geometry.workgroup_size  = { kThreads, 1, 1 };
    return true;
}

bool hip_routed_down(const HipRoutedDownArgs & a, Dispatch & dispatch) {
    if (!enabled() || a.weight_type != GGML_TYPE_Q6_K || a.input_is_q8 || a.token_count != 1 ||
        a.input_size <= 0 || a.input_size % 256 != 0 || a.output_size <= 0 || a.output_size % 128 != 0 ||
        a.route_count < 1 || a.route_count > a.route_id_stride || a.expert_count < 1 || dispatch.bindings.size() != 8) {
        return false;
    }
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &a.eps, sizeof(eps_bits));
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("moe_down_q6k_f32_next_q8"));
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("input_size", a.input_size);
    ip.emplace("route_count", a.route_count);
    ip.emplace("route_id_stride", a.route_id_stride);
    ip.emplace("expert_count", a.expert_count);
    ip.emplace("output_size", a.output_size);
    ip.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    return true;
}

}  // namespace

void register_hip_moe_down_q6k_dispatch(DispatchRegistryBuilder &) {
    if (!hip_code_object_embedded("moe_down_q6k")) {
        return;
    }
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
        launch_moe_down_q6k,
    });
    set_hip_routed_down_hook(hip_routed_down);
}
#else
// A fork without the routed-down hook: nothing to install, the Loom kernel keeps the op.
void register_hip_moe_down_q6k_dispatch(DispatchRegistryBuilder &) {}
#endif

}  // namespace ggml::hrx
