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

// hip.cast_f16_f32: the f16 -> f32 cast of the qwen4exp KQ mask (kernels/mask_cast_f16_f32.hip, engine #679).
//
// build_qsa_top_k widens the f16 mask to f32 so the indexer can add token visibility to its scores:
//   mask_f32 = ggml_cast(kq_mask, GGML_TYPE_F32)
// and that cast is the last node still on the CPU on the sparse-attention path - the placement census reads
// `CPY x 12` (one per full-attention layer) beside `GET_ROWS x 2`, against 2 nodes / 2 splits on the dense path that
// every shorter context takes. This add-on has the reverse shape (`hip.copy4_cont`, `common.copy_strided_f32_f16` is
// f32 -> packed f16 in the fork) and GGML_OP_CAST has no registration anywhere, so a packed f16 source widened to f32
// had nothing to claim it.
//
// Admitted: a packed f16 source and a packed f32 destination with the same element count - what ggml_cast produces.
// Any stride layout, any type pair other than f16 -> f32, or a larger-than-2^30 element count declines and keeps
// today's placement, so a cast this kernel cannot express is never computed by it.
// GGML_HRX_DISABLE_DISPATCH=hip.cast_f16_f32 turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "mask_cast_f16_f32";
constexpr const char * kSymbol     = "cast_f16_f32";
constexpr int64_t      kMaxElements = int64_t{ 1 } << 30;

bool g_registered = false;

bool packed_typed(const Value & value, ggml_type type) {
    size_t expected = ggml_type_size(type);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] > 1 && value.nb[i] != expected) {
            return false;
        }
        expected *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

bool launch_cast(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    const int64_t threads = 256;  // must match kThreads in kernels/mask_cast_f16_f32.hip
    const int64_t per     = 8;    // and kPerThread
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + threads * per - 1) / (threads * per)), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(threads), 1, 1 };
    return true;
}

// ggml_cpy(src, dst) returns a view of dst, so the node's output aliases the second input and only the output carries
// the destination's layout: bind the source and the output, as the fork's f32 -> f16 matcher does.
bool match_cast_f16_f32(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2) {
        return false;
    }
    const Value * input  = context.graph.values().find(node->inputs[0]);
    const Value * output = context.graph.values().find(node->output);
    if (input == nullptr || output == nullptr || input->type != GGML_TYPE_F16 || output->type != GGML_TYPE_F32 ||
        !packed_typed(*input, GGML_TYPE_F16) || !packed_typed(*output, GGML_TYPE_F32) ||
        input->storage == output->storage || input->element_count != output->element_count ||
        input->element_count <= 0 || input->element_count > kMaxElements) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (input->ne[i] != output->ne[i]) {
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kSymbol));
    dispatch.kernel.integer_parameters.emplace("n", input->element_count);
    dispatch.bindings.push_back({ input->id, 0, input->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_mask_cast_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({ kSymbol,
                                  kCodeObject,
                                  { { "x", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
                                  { "n" },
                                  { "n" },
                                  launch_cast });
    registry.add({ "hip.cast_f16_f32", GGML_OP_CPY, DispatchMatchKind::SingleOp, 10, DispatchSource::Common,
                   match_cast_f16_f32 });
    hip_declare_eager_op(GGML_OP_CPY);
    g_registered = true;
}

}  // namespace ggml::hrx
