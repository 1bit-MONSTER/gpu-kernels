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

// hip.pad_f32: ggml_pad for f32 (kernels/pad_f32.hip). GGML_OP_PAD is not in ggml-hrx's capability list
// and has no matcher at all, so the Qwen3.8-27B MTP head's PAD f32 [248320, n] ran on the CPU in every
// phase - warmup, prompt, verify and decode (placement census 2026-10-20, gap 5). The op is declared from
// here with hip_declare_eager_op, which is the hook for an op ggml-hrx does not list by itself.
//
// Admitted: x and y f32, contiguous, output dims = source dims + the two pads of each axis, pads >= 0, and
// the eight amounts the op carries (PadParams). Only the non-circular form: circular padding wraps on a
// torus and is a different op (ggml_pad_circular).
// GGML_HRX_DISABLE_DISPATCH=hip.pad_f32 turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>
#include <limits>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "pad_f32";
bool                   g_registered = false;

bool launch_pad(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto ne0 = parameters.find("ne0"), ne1 = parameters.find("ne1"), ne2 = parameters.find("ne2"),
               ne3 = parameters.find("ne3");
    if (ne0 == parameters.end() || ne1 == parameters.end() || ne2 == parameters.end() || ne3 == parameters.end()) {
        return false;
    }
    const int64_t rows = ne1->second * ne2->second * ne3->second;
    if (rows <= 0 || rows > (1 << 24) || ne0->second <= 0 || ne0->second > (1 << 20)) {
        return false;
    }
    // kernels/pad_f32.hip: one workgroup per 1024 columns of one output row
    geometry.workgroup_count = { static_cast<uint32_t>((ne0->second + 1023) / 1024), static_cast<uint32_t>(rows), 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_pad(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_PAD || node->inputs.size() != 1) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * out = context.graph.values().find(node->output);
    if (x == nullptr || out == nullptr || x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
        !x->contiguous || !out->contiguous || x->nb[0] != sizeof(float)) {
        return false;
    }
    const PadParams * pads = op_params_as<PadParams>(node->params);
    if (pads == nullptr) {
        return false;
    }
    // A circular pad wraps the rows instead of filling with zero, which this kernel does not implement:
    // claiming it would compute wrong values (it failed every circular case in test-backend-ops).
    if (pads->circular != 0) {
        return false;
    }
    const int32_t p[8] = { pads->lp0, pads->rp0, pads->lp1, pads->rp1,
                           pads->lp2, pads->rp2, pads->lp3, pads->rp3 };
    for (int32_t v : p) {
        if (v < 0 || v > (1 << 20)) {
            return false;
        }
    }
    const int64_t ne[4] = { x->ne[0] + p[0] + p[1], x->ne[1] + p[2] + p[3], x->ne[2] + p[4] + p[5],
                            x->ne[3] + p[6] + p[7] };
    if (ne[0] != out->ne[0] || ne[1] != out->ne[1] || ne[2] != out->ne[2] || ne[3] != out->ne[3] ||
        ne[0] < 1 || ne[1] < 1 || ne[0] > (1 << 20) || ne[1] * ne[2] * ne[3] > (1 << 24) ||
        out->nb[1] != static_cast<size_t>(ne[0]) * sizeof(float)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("pad_f32"));
    dispatch.kernel.integer_parameters.emplace("ne0", ne[0]);
    dispatch.kernel.integer_parameters.emplace("ne1", ne[1]);
    dispatch.kernel.integer_parameters.emplace("ne2", ne[2]);
    dispatch.kernel.integer_parameters.emplace("ne3", ne[3]);
    dispatch.kernel.integer_parameters.emplace("lp0", p[0]);
    dispatch.kernel.integer_parameters.emplace("lp1", p[2]);
    dispatch.kernel.integer_parameters.emplace("lp2", p[4]);
    dispatch.kernel.integer_parameters.emplace("lp3", p[6]);
    dispatch.kernel.integer_parameters.emplace("rp0", p[1]);
    dispatch.kernel.integer_parameters.emplace("rp1", p[3]);
    dispatch.kernel.integer_parameters.emplace("rp2", p[5]);
    dispatch.kernel.integer_parameters.emplace("rp3", p[7]);
    // An empty source (the MTP drafter pads [248320,0] to [248320,1] on its first step) has a zero-length
    // binding, which the dispatcher rejects before launch. Every row is outside the source in that case, so
    // the kernel reads nothing: bind the output as the source placeholder and let the guard write zeros.
    const bool src_empty = x->ne[0] * x->ne[1] * x->ne[2] * x->ne[3] == 0;
    if (src_empty) {
        dispatch.bindings.push_back({ out->storage_root, out->storage_offset, out->byte_count });
    } else {
        dispatch.bindings.push_back({ x->storage_root, x->storage_offset, x->byte_count });
    }
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_pad_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({
        "pad_f32",
        kCodeObject,
        { { "x", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "ne0", "ne1", "ne2", "ne3", "lp0", "lp1", "lp2", "lp3", "rp0", "rp1", "rp2", "rp3" },
        { "ne0", "ne1", "ne2", "ne3" },
        launch_pad,
    });
    g_registered = true;
    hip_declare_eager_op(GGML_OP_PAD);
    registry.add({ "hip.pad_f32", GGML_OP_PAD, DispatchMatchKind::SingleOp, 100, DispatchSource::Common, match_pad });
}

}  // namespace ggml::hrx
