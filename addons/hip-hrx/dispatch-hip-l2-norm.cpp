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
// Admitted: x and y f32, same shape, nb[0] == 4, rows may sit anywhere the tensor's own strides put them,
// hidden a multiple of 4 and at most 8192 (the kernel's float4 passes), 16-byte aligned row starts, and the
// eps the op carries.
//
// Strided and offset views are admitted. Qwen3.8-27B --mtp --spec-draft-n-max 7 under GGML_HRX_STRICT=1
// refused an L2_NORM whose input is a ggml_view_4d [128,16,2,1] of one conv output: its token step (nb[2])
// is the whole conv width, so the rows are not packed at nb[1]*ne[1]. The kernel now walks the
// (ne1, ne2, ne3) grid with the binding's own strides for both sides, and the matcher proves the bounds:
// with off = storage_offset, every float4 the kernel touches lies in
//   [off + (ne1-1)*nb1 + (ne2-1)*nb2 + (ne3-1)*nb3, that + hidden*4]
// which the matcher requires to end at or before storage_byte_count, and every stride and the offset to be a
// multiple of 16 bytes so each row start is 16-byte aligned for the float4 loads and stores.
//
// The output used to be bound as out->id with offset 0 - the storage root, not the view - which is why
// test-backend-ops' v=1 (offset-view) cases were computed wrongly and the matcher had refused them.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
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

// ONEBIT_L2_DEBUG=1 prints why a node was declined: a refused L2_NORM aborts a strict-placement load, so the
// reason has to be visible without a debugger.
static bool l2_debug() {
    static const bool on = getenv("ONEBIT_L2_DEBUG") != nullptr;
    return on;
}

static void l2_why(const Value * x, const Value * out, const char * why) {
    if (!l2_debug()) {
        return;
    }
    std::fprintf(stderr, "hip.l2_norm_f32: declined (%s)", why);
    if (x != nullptr) {
        std::fprintf(stderr, " x ne=[%lld,%lld,%lld,%lld] nb=[%zu,%zu,%zu,%zu] off=%zu storage=%zu type=%d",
                     (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) x->ne[3],
                     x->nb[0], x->nb[1], x->nb[2], x->nb[3], x->storage_offset, x->storage_byte_count,
                     (int) x->type);
    }
    if (out != nullptr) {
        std::fprintf(stderr, " y nb=[%zu,%zu,%zu,%zu] off=%zu storage=%zu type=%d", out->nb[0], out->nb[1],
                     out->nb[2], out->nb[3], out->storage_offset, out->storage_byte_count, (int) out->type);
    }
    std::fprintf(stderr, "\n");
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
    // Leave a norm that feeds a gated delta net to the fused GDN matcher: that matcher covers the norms
    // itself and its pattern needs them uncovered. Claiming them here first made the GDN node unmatchable -
    // Qwen3.8-27B --mtp --spec-draft-n-max 5 and 7 then refused GATED_DELTA_NET [6144,1026,1,1] whose inputs
    // are two of these L2_NORM views (2026-10-21). Only the norms the GDN path does not fuse land here.
    if (context.graph.has_index()) {
        for (const GraphNode * consumer : context.graph.index().consumers(node->output)) {
            if (consumer != nullptr && consumer->op == GGML_OP_GATED_DELTA_NET) {
                l2_why(x, out, "consumer is GATED_DELTA_NET (left to the fused matcher)");
                return false;
            }
        }
    }
    const int64_t hidden = x->ne[0];
    const int64_t rows   = x->ne[1] * x->ne[2] * x->ne[3];
    const size_t  row_bytes = static_cast<size_t>(hidden) * sizeof(float);
    // element strides of a row's first element: i1*nb1 + i2*nb2 + i3*nb3
    const auto stride4 = [](size_t nb) { return static_cast<uint32_t>(nb / sizeof(float)); };
    // the last element the kernel touches, relative to the side's view offset
    const auto last_byte = [&](const Value & v) {
        return static_cast<size_t>(v.ne[1] - 1) * v.nb[1] + static_cast<size_t>(v.ne[2] - 1) * v.nb[2] +
               static_cast<size_t>(v.ne[3] - 1) * v.nb[3] + row_bytes;
    };
    if (hidden < 4 || hidden % 4 != 0 || hidden > 8192) {
        l2_why(x, out, "hidden");
        return false;
    }
    if (rows < 1 || rows > (1 << 20) || x->ne[1] < 1 || x->ne[2] < 1 || x->ne[3] < 1) {
        l2_why(x, out, "rows");
        return false;
    }
    if (x->nb[1] % 16 != 0 || x->nb[2] % 16 != 0 || x->nb[3] % 16 != 0 || out->nb[1] % 16 != 0 ||
        out->nb[2] % 16 != 0 || out->nb[3] % 16 != 0) {
        l2_why(x, out, "row start not 16-byte aligned");
        return false;
    }
    // a row must hold the values the op normalizes, and the strides must fit the kernel's u32 arithmetic
    if (x->nb[1] < row_bytes || out->nb[1] < row_bytes || stride4(x->nb[1]) > std::numeric_limits<uint32_t>::max() ||
        stride4(x->nb[2]) > std::numeric_limits<uint32_t>::max() ||
        stride4(x->nb[3]) > std::numeric_limits<uint32_t>::max() ||
        stride4(out->nb[1]) > std::numeric_limits<uint32_t>::max() ||
        stride4(out->nb[2]) > std::numeric_limits<uint32_t>::max() ||
        stride4(out->nb[3]) > std::numeric_limits<uint32_t>::max()) {
        l2_why(x, out, "row stride");
        return false;
    }
    // bounds: the last float4 read and written is inside the storage the view belongs to
    if (x->storage_offset + last_byte(*x) > x->storage_byte_count ||
        out->storage_offset + last_byte(*out) > out->storage_byte_count) {
        l2_why(x, out, "span past the storage");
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
    dispatch.kernel.integer_parameters.emplace("ne1", x->ne[1]);
    dispatch.kernel.integer_parameters.emplace("ne2", static_cast<int64_t>(x->ne[2]));
    dispatch.kernel.integer_parameters.emplace("x_nb1", static_cast<int64_t>(stride4(x->nb[1])));
    dispatch.kernel.integer_parameters.emplace("x_nb2", static_cast<int64_t>(stride4(x->nb[2])));
    dispatch.kernel.integer_parameters.emplace("x_nb3", static_cast<int64_t>(stride4(x->nb[3])));
    dispatch.kernel.integer_parameters.emplace("y_nb1", static_cast<int64_t>(stride4(out->nb[1])));
    dispatch.kernel.integer_parameters.emplace("y_nb2", static_cast<int64_t>(stride4(out->nb[2])));
    dispatch.kernel.integer_parameters.emplace("y_nb3", static_cast<int64_t>(stride4(out->nb[3])));
    dispatch.kernel.integer_parameters.emplace("eps_bits", static_cast<int64_t>(eps_bits));
    // storage root plus the view's own offset on both sides, with the span the kernel touches as the length
    // (byte_count is the packed size, shorter than the span of a strided view)
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, last_byte(*x) });
    dispatch.bindings.push_back({ out->storage_root, out->storage_offset, last_byte(*out) });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_l2_norm_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({
        "l2_norm_f32",
        kCodeObject,
        { { "x", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "hidden", "rows", "ne1", "ne2", "x_nb1", "x_nb2", "x_nb3", "y_nb1", "y_nb2", "y_nb3", "eps_bits" },
        { "rows" },
        launch_l2_norm,
    });
    g_registered = true;
    registry.add({ "hip.l2_norm_f32", GGML_OP_L2_NORM, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_l2_norm });
}

}  // namespace ggml::hrx
