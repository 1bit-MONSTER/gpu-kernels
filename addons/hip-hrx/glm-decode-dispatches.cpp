// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// GLM-4.7-Flash (deepseek2 graph) one-token decode matchers, registered with one call from
// hip-hrx-addon.cpp. MLA attention first, then the MoE glue, as in the source build.

#include "hip-hrx-addon.h"

namespace ggml::hrx {

void register_hip_glm_decode_dispatches(DispatchRegistryBuilder & registry) {
    register_hip_glm_mla_dispatch(registry);
    register_hip_glm_moe_dispatch(registry);
}

}  // namespace ggml::hrx
