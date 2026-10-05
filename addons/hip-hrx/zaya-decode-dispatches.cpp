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
