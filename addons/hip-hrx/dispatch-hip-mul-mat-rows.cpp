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

// hip.mul_mat_rows: MUL_MAT with F32 / F16 weights that no other matcher takes (it sits just above
// common.mul_mat_small_f32 at -10, whose Loom kernel walks K serially in one lane per output: the
// gpt-oss-20b router, 2880 x 32 F32, took 180 us per token per layer there). One wave32 per output
// (kernels/hip_mul_mat_rows_f32.hip). GGML_HRX_DISABLE_DISPATCH=hip.mul_mat_rows turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <limits>
#include <utility>

namespace ggml::hrx {
namespace {

bool packed_f32(const Value & value) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] != stride) {
            return false;
        }
        stride *= static_cast<size_t>(value.ne[i]);
    }
    return value.type == GGML_TYPE_F32;
}

bool launch_rows(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto outputs = parameters.find("output_count");
    if (outputs == parameters.end() || outputs->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((outputs->second + 3) / 4), 1, 1 };
    geometry.workgroup_size  = { 128, 1, 1 };
    return true;
}

bool match_hip_mul_mat_rows(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * w   = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (w == nullptr || x == nullptr || out == nullptr || (w->type != GGML_TYPE_F32 && w->type != GGML_TYPE_F16) ||
        x->type != GGML_TYPE_F32 || !packed_f32(*out)) {
        return false;
    }
    const size_t  wsz = ggml_type_size(w->type);
    const int64_t k = w->ne[0], n = w->ne[1], t = x->ne[1];
    if (x->ne[0] != k || w->ne[2] != 1 || w->ne[3] != 1 || x->ne[2] != 1 || x->ne[3] != 1 || out->ne[0] != n ||
        out->ne[1] != t || w->nb[0] != wsz || w->nb[1] % wsz != 0 || x->nb[0] != sizeof(float) ||
        x->nb[1] % sizeof(float) != 0 || n * t > (1 << 22) || k > (1 << 24) ||
        static_cast<uint64_t>(w->nb[1] / wsz) > std::numeric_limits<uint32_t>::max() ||
        static_cast<uint64_t>(x->nb[1] / sizeof(float)) > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(
        hip_kernel_ref(w->type == GGML_TYPE_F32 ? "hip_mul_mat_rows_f32_f32" : "hip_mul_mat_rows_f16_f32"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("k_size", k);
    p.emplace("n_size", n);
    p.emplace("t_count", t);
    p.emplace("w_s1", static_cast<int64_t>(w->nb[1] / wsz));
    p.emplace("x_s1", static_cast<int64_t>(x->nb[1] / sizeof(float)));
    p.emplace("output_count", n * t);
    for (const Value * b : { w, x, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_mul_mat_rows_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hip_mul_mat_rows_f32")) {
        return;
    }
    for (const char * name : { "hip_mul_mat_rows_f32_f32", "hip_mul_mat_rows_f16_f32" }) {
        register_checked_hip_kernel({ name,
                              "hip_mul_mat_rows_f32",
                              { { "weight", ResourceAccess::Read },
                                { "input", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "k_size", "n_size", "t_count", "w_s1", "x_s1" },
                              { "output_count" },
                              launch_rows });
    }
    registry.add({ "hip.mul_mat_rows", GGML_OP_MUL_MAT, DispatchMatchKind::SingleOp, -5, DispatchSource::Common,
                   match_hip_mul_mat_rows });
}

}  // namespace ggml::hrx
