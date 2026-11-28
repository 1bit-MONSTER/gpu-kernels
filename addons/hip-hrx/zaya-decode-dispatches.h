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
    int                          weight_index = 0;  // zaya_weight_index of W0, W2, W4 (one format)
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

// Index of a weight format in the ZAYA1 one-token kernel tables { q4k, q80, q40, iq4xs }, or -1.
inline int zaya_weight_index(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return 0;
        case GGML_TYPE_Q8_0: return 1;
        case GGML_TYPE_Q4_0: return 2;
        case GGML_TYPE_IQ4_XS: return 3;
        default: return -1;
    }
}

// Weight format suffix of the ZAYA1 one-token kernels (Q4_K and the zaya_fmt.h formats), or nullptr.
inline const char * zaya_weight_suffix(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return "q4k";
        case GGML_TYPE_Q8_0: return "q80";
        case GGML_TYPE_Q4_0: return "q40";
        case GGML_TYPE_IQ4_XS: return "iq4xs";
        default: return nullptr;
    }
}

}  // namespace ggml::hrx
