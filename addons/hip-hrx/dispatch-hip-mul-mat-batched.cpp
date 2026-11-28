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

// hip.mul_mat_batched_f32: MUL_MAT where both the weight and the activation carry a batch on dim 2, which no
// public matcher takes (they require a 2-D activation). This is how a non-flash attention multiplies per-head
// projections: jina-bert-reranker's kq and kqv, "MUL_MAT f32 <- f32 x f32 [n,n,12]" (placement census
// 2026-10-20, gap 10).
//
// Admitted: w/x/y f32 and contiguous, w [k, n, nb], x [k, t, nb], y [n, t, nb], nb > 1, ne[3] == 1, no bias.
// SingleOp at 40, above common.mul_mat_small_f32 (-10), which requires a 2-D activation and so never accepts
// this shape. GGML_HRX_DISABLE_DISPATCH=hip.mul_mat_batched_f32 turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <limits>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "mul_mat_batched_f32";
bool                   g_registered = false;

bool packed_f32(const Value & value) {
    size_t stride = sizeof(float);
    for (int dim = 0; dim < GGML_MAX_DIMS; ++dim) {
        if (value.ne[dim] <= 0 || value.nb[dim] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(value.ne[dim]);
    }
    return value.type == GGML_TYPE_F32;
}

bool launch_batched(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n"), t = parameters.find("t"), nb = parameters.find("nb");
    if (n == parameters.end() || t == parameters.end() || nb == parameters.end() || n->second <= 0 ||
        t->second <= 0 || nb->second <= 0) {
        return false;
    }
    const int64_t column_blocks = (t->second + 31) / 32;
    const int64_t workgroups = nb->second * n->second * column_blocks;
    if (workgroups <= 0 || workgroups > (1 << 30)) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(workgroups), 1, 1 };
    geometry.workgroup_size  = { 32, 1, 1 };
    return true;
}

bool match_batched(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * w   = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (w == nullptr || x == nullptr || out == nullptr || w->ne[3] != 1 || x->ne[3] != 1 || out->ne[3] != 1 ||
        w->ne[2] <= 1 || x->ne[2] != w->ne[2] || out->ne[2] != w->ne[2] ||
        // permuted views are fine as long as the reduction axis is the packed one; strides go to the kernel
        w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
        w->nb[0] != sizeof(float) || x->nb[0] != sizeof(float) || out->nb[0] != sizeof(float) ||
        w->nb[1] % sizeof(float) != 0 || w->nb[2] % sizeof(float) != 0 ||
        x->nb[1] % sizeof(float) != 0 || x->nb[2] % sizeof(float) != 0 ||
        out->nb[1] % sizeof(float) != 0 || out->nb[2] % sizeof(float) != 0) {
        return false;
    }
    const int64_t k = w->ne[0], n = w->ne[1], t = x->ne[1], nb = w->ne[2];
    if (x->ne[0] != k || out->ne[0] != n || out->ne[1] != t || k < 1 || k > 4096 || n < 1 || n > 65536 ||
        t < 1 || t > 8192 || nb < 2 || nb > 256 || w->storage == out->storage || x->storage == out->storage) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("mul_mat_batched_f32"));
    dispatch.kernel.integer_parameters.emplace("k", k);
    dispatch.kernel.integer_parameters.emplace("n", n);
    dispatch.kernel.integer_parameters.emplace("t", t);
    dispatch.kernel.integer_parameters.emplace("nb", nb);
    dispatch.kernel.integer_parameters.emplace("column_blocks", (t + 31) / 32);
    // strides in floats: w[row][i][batch], x[col][i][batch], y[row][col][batch]
    dispatch.kernel.integer_parameters.emplace("w_r", static_cast<int64_t>(w->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("w_b", static_cast<int64_t>(w->nb[2] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("x_c", static_cast<int64_t>(x->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("x_b", static_cast<int64_t>(x->nb[2] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("y_r", static_cast<int64_t>(out->nb[0] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("y_c", static_cast<int64_t>(out->nb[1] / sizeof(float)));
    dispatch.kernel.integer_parameters.emplace("y_b", static_cast<int64_t>(out->nb[2] / sizeof(float)));
    dispatch.bindings.push_back({ w->storage_root, w->storage_offset, w->byte_count });
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, x->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_mul_mat_batched_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({
        "mul_mat_batched_f32",
        kCodeObject,
        { { "w", ResourceAccess::Read }, { "x", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "k", "n", "t", "nb", "column_blocks", "w_r", "w_b", "x_c", "x_b", "y_r", "y_c", "y_b" },
        { "n", "t", "nb" },
        launch_batched,
    });
    g_registered = true;
    registry.add({ "hip.mul_mat_batched_f32", GGML_OP_MUL_MAT, DispatchMatchKind::SingleOp, 40,
                   DispatchSource::Common, match_batched });
}

}  // namespace ggml::hrx
