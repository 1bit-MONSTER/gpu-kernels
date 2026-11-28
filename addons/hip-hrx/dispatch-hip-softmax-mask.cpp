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

// hip.softmax_mask_f32: SOFT_MAX with an f32 mask and a scale (kernels/softmax_mask_f32.hip).
//
// The public matcher `common.softmax_rows_f32` takes a single input and requires scale == 1 and
// max_bias == 0, so a masked, scaled softmax had no dispatch: jina-bert-reranker's attention is not flash
// attention and passes both, and four SOFT_MAX nodes per graph ran on the CPU (placement census 2026-10-20,
// gap 10).
//
// SingleOp at 50, above `common.softmax_rows_f32` (0): the two never both accept a node (that one needs one
// input, this one needs two), but the order keeps the masked form ahead of any future single-input match.
// GGML_HRX_DISABLE_DISPATCH=hip.softmax_mask_f32 turns it off.
//
// Admitted: x/out f32 and the same shape with rows packed across dims 1-3 (the kernel flattens them), a mask
// (src[1]) f32 with x's ne0 and ne1 and broadcastable on dims 2 and 3 (extent 1 => zero stride), every row in
// whole floats, scale finite and nonzero, max_bias >= 0 (the kernel applies the ALiBi slopes), ne0 <= 8192.
//
// Declined: attention sinks (src[2]); the kernel has no sink term. The graph drops null sources from
// node->inputs, so a softmax with sinks and no mask also has two inputs, the second being the sinks vector:
// claiming it computed a wrong softmax (engine #481 hw-gate, SOFT_MAX mask=0 sinks=1, 17 cases).

#include "hip-hrx-addon.h"

#include <cstdio>
#include <cstdlib>
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "softmax_mask_f32";
bool                   g_registered = false;

bool launch_softmax_mask(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto rows = parameters.find("rows");
    if (rows == parameters.end() || rows->second <= 0 || rows->second > (1 << 28)) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((rows->second + 7) / 8), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

// extent 1 broadcasts: the kernel then reads that dim at stride 0
uint32_t broadcast_stride(const Value & mask, int dim, int64_t x_extent) {
    return mask.ne[dim] == 1 ? 0u : static_cast<uint32_t>(mask.nb[dim] / sizeof(float));
}

bool match_softmax_mask(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_SOFT_MAX || node->inputs.size() != 2) {
        return false;
    }
    const Value * x    = context.graph.values().find(node->inputs[0]);
    const Value * mask = context.graph.values().find(node->inputs[1]);
    const Value * out  = context.graph.values().find(node->output);
    if (x == nullptr || mask == nullptr || out == nullptr || x->type != GGML_TYPE_F32 ||
        mask->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || !common_same_shape(*x, *out) ||
        x->nb[0] != sizeof(float) || out->nb[0] != sizeof(float) || mask->nb[0] != sizeof(float) ||
        x->storage == out->storage) {
        return false;
    }
    // inputs[1] must be the mask (src[1]), and there must be no sinks (src[2]): see the header
    const ggml_tensor * t = out->tensor;
    if (t == nullptr || t->src[1] == nullptr || t->src[2] != nullptr || mask->ne[0] != x->ne[0] ||
        mask->ne[1] != x->ne[1]) {
        return false;
    }
    // the kernel addresses x and y as row * row_stride over the flattened (i1, i2, i3)
    size_t x_packed = x->nb[1], y_packed = out->nb[1];
    for (int dim = 2; dim < GGML_MAX_DIMS; ++dim) {
        x_packed *= static_cast<size_t>(x->ne[dim - 1]);
        y_packed *= static_cast<size_t>(out->ne[dim - 1]);
        if ((x->ne[dim] > 1 && x->nb[dim] != x_packed) || (out->ne[dim] > 1 && out->nb[dim] != y_packed)) {
            return false;
        }
    }
    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
        if (x->ne[dim] != out->ne[dim] || (mask->ne[dim] != 1 && mask->ne[dim] != x->ne[dim]) ||
            x->nb[dim] % sizeof(float) != 0 || out->nb[dim] % sizeof(float) != 0 ||
            mask->nb[dim] % sizeof(float) != 0) {
            return false;
        }
    }
    if (const char * e = std::getenv("GGML_HRX_SOFTMAX_DEBUG"); e && std::atoi(e)) {
        const SoftMaxParams * dbg = op_params_as<SoftMaxParams>(node->params);
        std::fprintf(stderr, "hrx-softmax-debug: x ne=[%lld,%lld,%lld] nb=[%zu,%zu,%zu] mask ne=[%lld,%lld,%lld] nb=[%zu,%zu,%zu] scale=%g max_bias=%g\n",
                     (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], x->nb[0], x->nb[1], x->nb[2],
                     (long long) mask->ne[0], (long long) mask->ne[1], (long long) mask->ne[2], mask->nb[0], mask->nb[1], mask->nb[2],
                     dbg ? (double) dbg->scale : -1.0, dbg ? (double) dbg->max_bias : -1.0);
    }
    const int64_t cols = x->ne[0];
    const int64_t rows = x->ne[1] * x->ne[2] * x->ne[3];
    if (cols < 1 || cols > 8192 || rows < 1 || rows > (1 << 24) ||
        x->nb[1] / sizeof(float) > std::numeric_limits<uint32_t>::max() ||
        mask->nb[1] / sizeof(float) > std::numeric_limits<uint32_t>::max() ||
        out->nb[1] / sizeof(float) > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    const SoftMaxParams * params = op_params_as<SoftMaxParams>(node->params);
    if (params == nullptr || !std::isfinite(params->scale) || params->scale == 0.0f ||
        !std::isfinite(params->max_bias) || params->max_bias < 0.0f) {
        return false;
    }
    uint32_t scale_bits = 0, max_bias_bits = 0;
    std::memcpy(&scale_bits, &params->scale, sizeof(scale_bits));
    std::memcpy(&max_bias_bits, &params->max_bias, sizeof(max_bias_bits));

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("softmax_mask_f32"));
    dispatch.kernel.integer_parameters.emplace("cols", cols);
    dispatch.kernel.integer_parameters.emplace("rows", rows);
    dispatch.kernel.integer_parameters.emplace("x_rs", static_cast<int64_t>(x->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("m_rs", static_cast<int64_t>(mask->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("y_rs", static_cast<int64_t>(out->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("ne1", x->ne[1]);
    dispatch.kernel.integer_parameters.emplace("ne2", x->ne[2]);
    dispatch.kernel.integer_parameters.emplace("m_rs2", static_cast<int64_t>(broadcast_stride(*mask, 2, x->ne[2])));
    dispatch.kernel.integer_parameters.emplace("m_rs3", static_cast<int64_t>(broadcast_stride(*mask, 3, x->ne[3])));
    dispatch.kernel.integer_parameters.emplace("scale_bits", static_cast<int64_t>(scale_bits));
    dispatch.kernel.integer_parameters.emplace("max_bias_bits", static_cast<int64_t>(max_bias_bits));
    dispatch.kernel.integer_parameters.emplace("n_head", static_cast<int64_t>(x->ne[2]));
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, x->byte_count });
    dispatch.bindings.push_back({ mask->storage_root, mask->storage_offset, mask->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_softmax_mask_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({
        "softmax_mask_f32",
        kCodeObject,
        { { "x", ResourceAccess::Read }, { "mask", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "cols", "rows", "x_rs", "m_rs", "y_rs", "ne1", "ne2", "m_rs2", "m_rs3", "scale_bits",
              "max_bias_bits", "n_head" },
        { "rows" },
        launch_softmax_mask,
    });
    g_registered = true;
    registry.add({ "hip.softmax_mask_f32", GGML_OP_SOFT_MAX, DispatchMatchKind::SingleOp, 50,
                   DispatchSource::Common, match_softmax_mask });
}

}  // namespace ggml::hrx
