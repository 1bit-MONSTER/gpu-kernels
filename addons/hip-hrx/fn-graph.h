// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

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
