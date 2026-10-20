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

// hip.l2_norm_f32: standalone L2_NORM over f32 rows (kernels/l2_norm_f32.hip). ggml-hrx has no L2_NORM
// matcher outside the gated-delta-net patterns, so every other graph that normalizes by the L2 norm was
// refused with "unsupported HRX node: L2_NORM" (Qwen3.8-27B --dflash target graph, placement census
// 2026-10-20, gap 11: f32 [128,16,2] -> GATED_DELTA_NET).
//
// SingleOp at priority 100: the fused registrations are tried first whatever the priority, so the
// gated-delta-net matchers (Fused) keep the nodes they cover and only the rest lands here.
// GGML_HRX_DISABLE_DISPATCH=hip.l2_norm_f32 turns it off.
//
// Admitted: x and y f32, same shape, nb[0] == 4, rows packed or strided in whole floats, hidden a
// multiple of 4 and at most 8192 (the kernel's float4 passes), 16-byte aligned rows, and the eps the op
// carries.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>
#include <limits>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "l2_norm_f32";
bool                   g_registered = false;

bool launch_l2_norm(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto rows = parameters.find("rows");
    if (rows == parameters.end() || rows->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((rows->second + 7) / 8), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_l2_norm(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_L2_NORM || node->inputs.size() != 1) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * out = context.graph.values().find(node->output);
    if (x == nullptr || out == nullptr || x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
        !common_same_shape(*x, *out) || x->nb[0] != sizeof(float) || out->nb[0] != sizeof(float) ||
        x->storage_offset % 16 != 0 || out->storage_offset % 16 != 0 || x->storage == out->storage) {
        return false;
    }
    const int64_t hidden = x->ne[0];
    const int64_t rows   = x->ne[1] * x->ne[2] * x->ne[3];
    if (hidden < 4 || hidden % 4 != 0 || hidden > 8192 || rows < 1 || rows > (1 << 20) ||
        // the kernel reads and writes float4, so a padded view whose row stride is not a multiple of four
        // floats would start every row on an unaligned address (test-backend-ops catches exactly this:
        // v=0 passes, every v=1 case fails)
        // contiguous rows only: a view with padded or offset rows was computed wrongly (test-backend-ops
        // passes every v=0 case and fails every v=1 one), and the model path is always contiguous
        x->nb[1] != static_cast<size_t>(hidden) * sizeof(float) ||
        out->nb[1] != static_cast<size_t>(hidden) * sizeof(float) || x->storage_offset != 0 ||
        out->storage_offset != 0 ||
        x->nb[1] < static_cast<size_t>(hidden) * sizeof(float) ||
        out->nb[1] < static_cast<size_t>(hidden) * sizeof(float) ||
        x->nb[1] / sizeof(float) > std::numeric_limits<uint32_t>::max() ||
        out->nb[1] / sizeof(float) > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const RmsNormParams * params = op_params_as<RmsNormParams>(node->params);
    if (params == nullptr || !(params->eps >= 0.0f)) {
        return false;
    }
    uint32_t eps_bits = 0;
    std::memcpy(&eps_bits, &params->eps, sizeof(eps_bits));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("l2_norm_f32"));
    dispatch.kernel.integer_parameters.emplace("hidden", hidden);
    dispatch.kernel.integer_parameters.emplace("rows", rows);
    dispatch.kernel.integer_parameters.emplace("x_row_stride", static_cast<int64_t>(x->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("y_row_stride", static_cast<int64_t>(out->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, x->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_l2_norm_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_hip_kernel({
        "l2_norm_f32",
        kCodeObject,
        { { "x", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "hidden", "rows", "x_row_stride", "y_row_stride", "eps_bits" },
        { "rows" },
        launch_l2_norm,
    });
    g_registered = true;
    registry.add({ "hip.l2_norm_f32", GGML_OP_L2_NORM, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_l2_norm });
}

}  // namespace ggml::hrx
