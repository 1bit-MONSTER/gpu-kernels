// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

#include "zaya-decode-dispatches.h"

namespace ggml::hrx {

bool zaya_value_ready(const DispatchMatchContext & context, const Value * value) {
    if (value == nullptr) {
        return false;
    }
    const Graph & graph = context.graph;
    ValueId       id    = value->id;
    for (int i = 0; i < 32; ++i) {
        const GraphNode * producer = graph.index().producer(id);
        if (producer == nullptr) {
            return true;
        }
        if (!is_layout_alias_node(graph, *producer)) {
            size_t index = 0;
            return graph.index().node_index(producer, index) && index < context.covered_nodes.size() &&
                   context.covered_nodes[index];
        }
        id = producer->inputs[0];
    }
    return false;
}

void register_hip_zaya_decode_dispatches(DispatchRegistryBuilder & registry) {
    register_hip_moe_top1_dispatch(registry);
    register_hip_zaya_router_dispatch(registry);
    register_hip_zaya_dense_dispatch(registry);
    register_hip_zaya_qkv_dispatch(registry);
    register_hip_zaya_cca_dispatch(registry);
    register_hip_zaya_attn_dispatch(registry);
}

}  // namespace ggml::hrx
