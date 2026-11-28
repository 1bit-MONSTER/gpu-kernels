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

// hip.conv_window_silu: rooted at CONCAT(state, x^T) along dim 0, the gated-delta-net conv window,
// whose consumers are one SSM_CONV (followed by a single SILU) and the conv-state cache updates.
// One dispatch writes the window (still read by the cache updates) and silu(conv) (kernels/
// hrx_conv_window.hip). One sequence only. GGML_HRX_HIP_CONV_WINDOW=0 turns it off.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "fn-graph.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml-impl.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr int64_t kTileC = 64, kTileT = 64, kThreads = 256, kMaxTaps = 8;

bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_CONV_WINDOW");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

bool packed_f32(const Value & v) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] <= 0 || v.nb[i] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(v.ne[i]);
    }
    return v.type == GGML_TYPE_F32;
}

bool launch_conv(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto c = parameters.find("channels");
    const auto t = parameters.find("tokens");
    if (c == parameters.end() || t == parameters.end() || c->second <= 0 || t->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((c->second + kTileC - 1) / kTileC),
                                 static_cast<uint32_t>((t->second + kTileT - 1) / kTileT), 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

// true when v (through layout views) is produced by a node that already has a dispatch, or is a leaf
bool emitted(const Graph & graph, const std::vector<bool> & covered, ValueId v) {
    for (int depth = 0; depth < 16; ++depth) {
        const GraphNode * producer = graph.index().producer(v);
        if (producer == nullptr) {
            return true;
        }
        size_t idx = 0;
        if (!graph.index().node_index(producer, idx) || idx >= covered.size()) {
            return false;
        }
        if (covered[idx]) {
            return true;
        }
        const bool layout = producer->op == GGML_OP_VIEW || producer->op == GGML_OP_RESHAPE ||
                            producer->op == GGML_OP_TRANSPOSE || producer->op == GGML_OP_PERMUTE;
        if (!layout || producer->inputs.empty()) {
            return false;
        }
        v = producer->inputs[0];
    }
    return false;
}

// a transient storage root counts as written only when an earlier planned dispatch binds it (a fused
// Loom conv path can cover the producing MUL_MAT without ever materializing its output)
bool root_written(const Graph & graph, const CommandPlan & plan, const Value & v) {
    const Value * root = graph.values().find(v.storage_root);
    if (root == nullptr || root->kind != ValueKind::Transient) {
        return true;
    }
    for (const Dispatch & d : plan.dispatches) {
        for (const DispatchBinding & b : d.bindings) {
            const Value * bv = graph.values().find(b.value);
            if (bv != nullptr && bv->storage_root == v.storage_root) {
                return true;
            }
        }
    }
    return false;
}

bool match_conv_window(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph  = context.graph;
    const GraphNode * concat = context.root_node;
    if (!enabled() || !graph.has_index() || concat == nullptr || concat->op != GGML_OP_CONCAT ||
        concat->inputs.size() != 2) {
        return false;
    }
    const Value * state  = graph.values().find(concat->inputs[0]);
    const Value * x      = graph.values().find(concat->inputs[1]);
    const Value * window = graph.values().find(concat->output);
    if (state == nullptr || x == nullptr || window == nullptr || window->tensor == nullptr ||
        ggml_get_op_params_i32(window->tensor, 0) != 0 || state->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 ||
        !packed_f32(*window)) {
        return false;
    }
    if (!graph_has_hyperconnections(graph)) {  // Flash-Next only (fn-graph.h)
        return false;
    }
    const int64_t P = state->ne[0], C = state->ne[1], T = x->ne[0];
    if (P < 1 || P + 1 > kMaxTaps || x->ne[1] != C || state->ne[2] != 1 || state->ne[3] != 1 || x->ne[2] != 1 ||
        x->ne[3] != 1 || window->ne[0] != P + T || window->ne[1] != C || T < 1 || T > 65535 * kTileT ||
        state->nb[0] != sizeof(float) || state->nb[1] % sizeof(float) != 0 || x->nb[0] % sizeof(float) != 0 ||
        x->nb[1] % sizeof(float) != 0 || state->storage_offset % 4 != 0 || x->storage_offset % 4 != 0) {
        return false;
    }
    // state and x must already be written when this dispatch runs (a later fused dispatch may produce x)
    if (!emitted(graph, context.covered_nodes, state->id) || !emitted(graph, context.covered_nodes, x->id) ||
        !root_written(graph, context.plan, *state) || !root_written(graph, context.plan, *x)) {
        return false;
    }
    // the window's SSM_CONV consumer, then its single SILU
    const GraphNode * conv = nullptr;
    for (const GraphNode * n : graph.index().consumers(window->id)) {
        if (n != nullptr && n->op == GGML_OP_SSM_CONV) {
            if (conv != nullptr) {
                return false;
            }
            conv = n;
        }
    }
    if (conv == nullptr || conv->inputs.size() != 2 || conv->inputs[0] != window->id) {
        return false;
    }
    const Value * wv = graph.values().find(conv->inputs[1]);
    const Value * y  = graph.values().find(conv->output);
    if (wv == nullptr || y == nullptr || !packed_f32(*wv) || wv->ne[0] != P + 1 || wv->ne[1] != C ||
        y->ne[0] != C || y->ne[1] != T || y->ne[2] != 1) {
        return false;
    }
    const std::vector<const GraphNode *> & yc = graph.index().consumers(y->id);
    const UnaryParams * up = yc.size() == 1 && yc.front() ? op_params_as<UnaryParams>(yc.front()->params) : nullptr;
    if (up == nullptr || yc.front()->op != GGML_OP_UNARY || up->op != UnaryKind::Silu) {
        return false;
    }
    const GraphNode * silu = yc.front();
    const Value *     out  = graph.values().find(silu->output);
    if (out == nullptr || !packed_f32(*out) || out->ne != y->ne || !emitted(graph, context.covered_nodes, wv->id) ||
        out->storage_root == window->storage_root) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_conv_window_silu"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("channels", C);
    p.emplace("tokens", T);
    p.emplace("taps", P + 1);
    p.emplace("s_c", static_cast<int64_t>(state->nb[1] / sizeof(float)));
    p.emplace("x_t", static_cast<int64_t>(x->nb[0] / sizeof(float)));
    p.emplace("x_c", static_cast<int64_t>(x->nb[1] / sizeof(float)));
    for (const Value * b : { state, x, wv, window, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    for (const GraphNode * n : { concat, conv, silu }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, n, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_conv_window_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_conv_window")) {
        return;
    }
    register_checked_hip_kernel({ "hrx_conv_window_silu",
                          "hrx_conv_window",
                          { { "state", ResourceAccess::Read },
                            { "x", ResourceAccess::Read },
                            { "weight", ResourceAccess::Read },
                            { "window", ResourceAccess::Write },
                            { "output", ResourceAccess::Write } },
                          { "channels", "tokens", "taps", "s_c", "x_t", "x_c" },
                          { "channels", "tokens" },
                          launch_conv });
    registry.add({ "hip.conv_window_silu", GGML_OP_CONCAT, DispatchMatchKind::Fused, 500, DispatchSource::Common,
                   match_conv_window });
}

}  // namespace ggml::hrx
