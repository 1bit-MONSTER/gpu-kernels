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

// One-token decode HIP matchers for top-1 MoE models (ZAYA1), registered from hip-hrx-addon.cpp.

#pragma once

#include "hip-hrx-addon.h"

#include <cstdint>
#include <vector>

namespace ggml::hrx {

// ZAYA1's router tail rooted at |root| (the EDA ADD or the router RMS_NORM): on success the covered
// nodes and any scratch transients are in |match|, and |parts| holds the kernel arguments
// (dispatch-hip-zaya-router.cpp; zaya_router_decode_q4k binding order).
struct ZayaRouterParts {
    std::vector<DispatchBinding> bindings;
    int64_t                      expert_count = 0;
    int64_t                      has_eda      = 0;
    int64_t                      has_next     = 0;
    int64_t                      eps_bits     = 0;
};

// True when |value| is a graph input / weight, or its producer (through layout aliases) is already
// covered by an earlier match, so a dispatch emitted at the current root may read it.
bool zaya_value_ready(const DispatchMatchContext & context, const Value * value);

bool zaya_router_parts(const DispatchMatchContext & context, const GraphNode * root, DispatchMatch & match,
                       ZayaRouterParts & parts);

void register_hip_moe_top1_dispatch(DispatchRegistryBuilder & registry);
void register_hip_zaya_router_dispatch(DispatchRegistryBuilder & registry);
void register_hip_zaya_dense_dispatch(DispatchRegistryBuilder & registry);
void register_hip_zaya_qkv_dispatch(DispatchRegistryBuilder & registry);
void register_hip_zaya_cca_dispatch(DispatchRegistryBuilder & registry);
void register_hip_zaya_attn_dispatch(DispatchRegistryBuilder & registry);

}  // namespace ggml::hrx
