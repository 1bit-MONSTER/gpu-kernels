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

// hip-node-sources: a node's inputs by ggml source slot.
//
// ggml-hrx's graph import (graph/graph.cpp) drops null sources from GraphNode::inputs, so inputs[i] is src[i]
// only while every earlier slot is set. On an op with optional sources the position is ambiguous:
//   SOFT_MAX        src[1] mask, src[2] sinks       (no mask + sinks also gives two inputs; gpu-kernels #15)
//   FLASH_ATTN_EXT  src[3] mask, src[4] sinks       (no mask + sinks also gives four inputs)
//   ROPE            src[2] frequency factors        (inputs[2] is src[2]: src[0] and src[1] are required)
// Matchers on these ops read the node's own tensor's src[] slots through node_source instead.

#pragma once

#include "graph/graph.h"

#include "ggml.h"

namespace ggml::hrx {

// The Value of the node's src[slot], or nullptr when that slot is empty. Also nullptr when the node's output
// has no ggml tensor (a graph rebuilt from a snapshot): a matcher then declines rather than guess a slot.
inline const Value * node_source(const Graph & graph, const GraphNode & node, int slot) {
    const Value * out = graph.values().find(node.output);
    if (out == nullptr || out->tensor == nullptr || slot < 0 || slot >= GGML_MAX_SRC) {
        return nullptr;
    }
    const ggml_tensor * src = out->tensor->src[slot];
    return src != nullptr ? graph.values().find_tensor(src) : nullptr;
}

// True when the node's output has its ggml tensor and src[slot] is empty for every slot >= |first_empty|:
// "no source past these". With node_source for the slots below it, a matcher pins down exactly which
// sources the node has.
inline bool node_sources_end_at(const Graph & graph, const GraphNode & node, int first_empty) {
    const Value * out = graph.values().find(node.output);
    if (out == nullptr || out->tensor == nullptr) {
        return false;
    }
    for (int slot = first_empty < 0 ? 0 : first_empty; slot < GGML_MAX_SRC; ++slot) {
        if (out->tensor->src[slot] != nullptr) {
            return false;
        }
    }
    return true;
}

}  // namespace ggml::hrx
