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

// HIP kernels of the attention-sink rescale (kernels/hrx_attention_sink.hip). There is no matcher here:
// ggml-hrx's dispatch-attention-sink.cpp appends the sink dispatch after FlashAttention and calls the hook
// installed by register_hip_attention_sink_kernels (set_hip_attention_sink_hook), which takes head sizes 64
// and 128. GGML_HRX_HIP_ATTENTION_SINK=0 keeps the Loom kernel.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include <cstdlib>
#include <cstring>
#include <map>
#include <string>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "hrx_attention_sink";
bool                   g_registered = false;

bool launch_attention_sink(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const auto heads = p.find("heads"), tokens = p.find("tokens");
    if (heads == p.end() || tokens == p.end() || heads->second <= 0 || tokens->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(heads->second), static_cast<uint32_t>((tokens->second + 63) / 64),
                                 1 };
    geometry.workgroup_size  = { 128, 1, 1 };
    return true;
}

KernelCatalogRef hip_attention_sink_kernel(int64_t qk_head_size) {
    if (!g_registered) {
        return {};
    }
    if (qk_head_size == 64) {
        return hip_kernel_ref("hrx_attention_sink_d64");
    }
    if (qk_head_size == 128) {
        return hip_kernel_ref("hrx_attention_sink_d128");
    }
    return {};
}

bool hip_attention_sink(const HipAttentionSinkArgs & a, Dispatch & dispatch) {
    const char *           hip_env = std::getenv("GGML_HRX_HIP_ATTENTION_SINK");
    const KernelCatalogRef hip_kernel =
        hip_env != nullptr && std::strcmp(hip_env, "0") == 0 ? KernelCatalogRef{} : hip_attention_sink_kernel(a.qk_head_size);
    if (!hip_kernel.valid() || a.heads % a.kv_heads != 0 || a.query->storage_offset % 16 != 0 ||
        a.key->storage_offset % 16 != 0 || a.tokens > 65535) {
        return false;
    }
    uint32_t scale_bits = 0;
    std::memcpy(&scale_bits, &a.scale, sizeof(scale_bits));
    dispatch.kernel = make_kernel_specialization(hip_kernel);
    dispatch.kernel.integer_parameters.emplace("tokens", a.tokens);
    dispatch.kernel.integer_parameters.emplace("key_count", a.key_count);
    dispatch.kernel.integer_parameters.emplace("heads", a.heads);
    dispatch.kernel.integer_parameters.emplace("kv_heads", a.kv_heads);
    dispatch.kernel.integer_parameters.emplace("dv", a.value_head_size);
    dispatch.kernel.integer_parameters.emplace("scale_bits", scale_bits);
    dispatch.bindings.push_back({ a.query->id, 0, a.query->byte_count });
    dispatch.bindings.push_back({ a.key->id, 0, a.key->byte_count });
    dispatch.bindings.push_back({ a.mask->id, 0, a.mask->byte_count });
    dispatch.bindings.push_back({ a.sinks->id, 0, a.sinks->byte_count });
    dispatch.bindings.push_back({ a.output->id, 0, a.output->byte_count });
    return true;
}

}  // namespace

void register_hip_attention_sink_kernels(DispatchRegistryBuilder &) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    for (const char * symbol : { "hrx_attention_sink_d64", "hrx_attention_sink_d128" }) {
        register_checked_hip_kernel({
            symbol,
            kCodeObject,
            { { "query", ResourceAccess::Read },
              { "key", ResourceAccess::Read },
              { "mask", ResourceAccess::Read },
              { "sinks", ResourceAccess::Read },
              { "output", ResourceAccess::ReadWrite } },
            { "tokens", "key_count", "heads", "kv_heads", "dv", "scale_bits" },
            { "heads", "tokens" },
            launch_attention_sink,
        });
    }
    g_registered = true;
    set_hip_attention_sink_hook(hip_attention_sink);
}

}  // namespace ggml::hrx
