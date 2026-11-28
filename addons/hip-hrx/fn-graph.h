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

// Qwen3.8-Flash-Next graphs are the ones with hyper-connection nodes (DSV4_HC_PRE/POST). The
// Flash-Next matchers (gemv_small, moe_combine, conv_window) match only there: on qwen35's graphs
// (Qwen3.8-27B, Qwen3.6-35B) they broke the existing fused paths (2026-10-05: 27B dispatches
// 1786 -> 1882, tg128 -0.7%; 35B 1648 -> 1948, tg128 -2.4%), and hip.q36.q8_0_gemv stays off
// Flash-Next, where the small GEMV + Loom path measured faster (tg128 24.9 vs 23.9).

#pragma once

#include "graph/graph.h"

#include "ggml.h"

namespace ggml::hrx {

// Call after the cheap per-node checks: this scans every node of the graph.
inline bool graph_has_hyperconnections(const Graph & graph) {
    for (const GraphNode & node : graph.nodes()) {
        if (node.op == GGML_OP_DSV4_HC_PRE || node.op == GGML_OP_DSV4_HC_POST) {
            return true;
        }
    }
    return false;
}

}  // namespace ggml::hrx
