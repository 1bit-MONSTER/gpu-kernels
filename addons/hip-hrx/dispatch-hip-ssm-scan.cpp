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

// hip.ssm_scan_f32: GGML_OP_SSM_SCAN for f32 (kernels/hip_ssm_scan_f32.hip). The op is in ggml-hrx's
// capability list only for zero-output elision - there is no matcher in the corpus or here - so every
// Zyphra SSM arch (Zamba2, Zamba v1, BlackMamba) and every hybrid already in the fork (Jamba,
// granite-hybrid, Falcon-H1, Nemotron-H) split the graph once per layer and ran the scan on the CPU.
// The op is declared from here with hip_declare_eager_op, the hook for an op ggml-hrx does not serve itself.
//
// Admitted: all sources and the output f32, nb[0] = 4 on every source, a state row set addressed by the
// ids tensor, d_state <= 256 (one lane per state element up to 32, up to eight per lane above), n_head % n_group == 0, and both the scalar-A form (Mamba-2, A {1, n_head}) and the element-wise
// form (Mamba-1, A {d_state, n_head}). Ids are graph data: like ggml-cpu the kernel trusts them to index
// rows inside the state binding, which is the full cache tensor.
// GGML_HRX_DISABLE_DISPATCH=hip.ssm_scan_f32 turns it off.

#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"
#include "ssm-scan-bounds.h"

#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>
#include <limits>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kHipSsmScanKernel = hip_kernel_ref("hip_ssm_scan_f32");
constexpr const char *     kKernel           = "hip_ssm_scan_f32";

constexpr uint32_t kWave            = 32;   // gfx11 wavefront: wave32
constexpr uint32_t kWavesPerWg      = 8;    // 256-thread workgroup
constexpr uint32_t kMaxStatePerLane = 8;    // d_state <= 256

bool g_registered = false;

bool launch_ssm_scan(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const auto d_state = p.find("d_state"), dim = p.find("dim"), n_head = p.find("n_head");
    if (d_state == p.end() || dim == p.end() || n_head == p.end()) {
        return false;
    }
    const int64_t hdim = n_head->second * dim->second;
    if (hdim <= 0 || hdim > (1 << 28) || d_state->second <= 0) {
        return false;
    }
    const auto n_seqs = p.find("n_seqs");
    if (n_seqs == p.end() || n_seqs->second <= 0 || n_seqs->second > 65535) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((hdim + kWavesPerWg - 1) / kWavesPerWg),
                                 static_cast<uint32_t>(n_seqs->second), 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

// element stride of an axis, or 0 when the source is not element aligned
bool stride_of(const Value & v, int axis, uint32_t & out) {
    if (v.nb[axis] % sizeof(float) != 0) {
        return false;
    }
    const size_t s = v.nb[axis] / sizeof(float);
    if (s > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(s);
    return true;
}

bool match_ssm_scan(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_SSM_SCAN || node->inputs.size() != 7) {
        return false;
    }

    const Value * s0  = context.graph.values().find(node->inputs[0]);
    const Value * x   = context.graph.values().find(node->inputs[1]);
    const Value * dt  = context.graph.values().find(node->inputs[2]);
    const Value * A   = context.graph.values().find(node->inputs[3]);
    const Value * B   = context.graph.values().find(node->inputs[4]);
    const Value * C   = context.graph.values().find(node->inputs[5]);
    const Value * ids = context.graph.values().find(node->inputs[6]);
    const Value * out = context.graph.values().find(node->output);
    if (s0 == nullptr || x == nullptr || dt == nullptr || A == nullptr || B == nullptr || C == nullptr ||
        ids == nullptr || out == nullptr) {
        return false;
    }
    for (const Value * v : { s0, x, dt, A, B, C, out }) {
        if (v->type != GGML_TYPE_F32 || v->nb[0] != sizeof(float)) {
            return false;
        }
    }
    if (ids->type != GGML_TYPE_I32 || ids->nb[0] != sizeof(int32_t) || !out->contiguous) {
        return false;
    }

    // shapes, as ggml_compute_forward_ssm_scan_f32 reads them
    const int64_t d_state = s0->ne[0];
    const int64_t dim     = s0->ne[1];
    const int64_t n_head  = x->ne[1];
    const int64_t n_group = B->ne[1];
    const int64_t n_tok   = x->ne[2];
    const int64_t n_seqs  = x->ne[3];
    if (d_state <= 0 || dim <= 0 || n_head <= 0 || n_group <= 0 || n_tok <= 0 || n_seqs <= 0 ||
        n_head % n_group != 0 || d_state > (int64_t) kWave * kMaxStatePerLane ||
        s0->ne[2] != n_head || A->ne[1] != n_head || ids->ne[0] != n_seqs || B->ne[2] != n_tok || C->ne[2] != n_tok) {
        return false;
    }

    uint32_t s_nb1, s_nb2, s_nb3, x_nb1, x_nb2, x_nb3, dt_nb1, dt_nb2, a_nb1;
    uint32_t b_nb1, b_nb2, b_nb3, c_nb1, c_nb2, c_nb3;
    if (!stride_of(*s0, 1, s_nb1) || !stride_of(*s0, 2, s_nb2) || !stride_of(*s0, 3, s_nb3) ||
        !stride_of(*x, 1, x_nb1) || !stride_of(*x, 2, x_nb2) || !stride_of(*x, 3, x_nb3) ||
        !stride_of(*dt, 1, dt_nb1) || !stride_of(*dt, 2, dt_nb2) || !stride_of(*A, 1, a_nb1) ||
        !stride_of(*B, 1, b_nb1) || !stride_of(*B, 2, b_nb2) || !stride_of(*B, 3, b_nb3) ||
        !stride_of(*C, 1, c_nb1) || !stride_of(*C, 2, c_nb2) || !stride_of(*C, 3, c_nb3)) {
        return false;
    }

    // The op appends the new state behind its own y tile in ONE flat tensor (ggml.c, "concatenated y +
    // ssm_states"), and the state half is addressed with the *state tensor's* strides, so the extent the op
    // allocates and the highest index the kernel writes are the same number only while those strides are the
    // dense ones. ssm-scan-bounds.h holds that arithmetic so a host program asserts it without a device
    // (tools/ssm-scan-bounds-check.cpp); anything else is not this op's output and keeps its CPU fallback.
    const hip::SsmScanBounds bounds = hip::ssm_scan_bounds({ d_state, dim, n_head, n_group, n_tok, n_seqs },
                                                           { s_nb1, s_nb2, s_nb3 });
    if (!hip::ssm_scan_writes_in_bounds(bounds, { out->ne[0], out->ne[1], out->ne[2], out->ne[3] })) {
        return false;
    }
    const uint64_t s_off = bounds.s_off;

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kHipSsmScanKernel);
    dispatch.kernel.integer_parameters = {
        { "d_state", d_state }, { "dim", dim }, { "n_head", n_head }, { "n_group", n_group }, { "n_tok", n_tok },
        { "s_nb1", s_nb1 }, { "s_nb2", s_nb2 }, { "s_nb3", s_nb3 },
        { "x_nb1", x_nb1 }, { "x_nb2", x_nb2 }, { "x_nb3", x_nb3 },
        { "dt_nb1", dt_nb1 }, { "dt_nb2", dt_nb2 }, { "a_nb1", a_nb1 },
        { "b_nb1", b_nb1 }, { "b_nb2", b_nb2 }, { "b_nb3", b_nb3 },
        { "c_nb1", c_nb1 }, { "c_nb2", c_nb2 }, { "c_nb3", c_nb3 },
        { "s_off", static_cast<int64_t>(s_off) }, { "a_per_state", A->ne[0] > 1 ? 1 : 0 },
        { "n_seqs", n_seqs },   // workload parameter: read by the launch, not passed to the kernel
    };
    dispatch.bindings.push_back({ s0->id, 0, s0->byte_count });
    dispatch.bindings.push_back({ x->id, 0, x->byte_count });
    dispatch.bindings.push_back({ dt->id, 0, dt->byte_count });
    dispatch.bindings.push_back({ A->id, 0, A->byte_count });
    dispatch.bindings.push_back({ B->id, 0, B->byte_count });
    dispatch.bindings.push_back({ C->id, 0, C->byte_count });
    dispatch.bindings.push_back({ ids->id, 0, ids->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_ssm_scan_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hip_ssm_scan_f32")) {
        return;
    }
    register_checked_hip_kernel({
        kKernel,
        "hip_ssm_scan_f32",
        { { "s0", ResourceAccess::Read }, { "x", ResourceAccess::Read }, { "dt", ResourceAccess::Read },
          { "A", ResourceAccess::Read }, { "B", ResourceAccess::Read }, { "C", ResourceAccess::Read },
          { "ids", ResourceAccess::Read }, { "dst", ResourceAccess::Write } },
        { "d_state", "dim", "n_head", "n_group", "n_tok", "s_nb1", "s_nb2", "s_nb3", "x_nb1", "x_nb2", "x_nb3",
          "dt_nb1", "dt_nb2", "a_nb1", "b_nb1", "b_nb2", "b_nb3", "c_nb1", "c_nb2", "c_nb3", "s_off", "a_per_state" },
        { "d_state", "dim", "n_head", "n_seqs" },
        launch_ssm_scan,
    });
    g_registered = true;
    hip_declare_eager_op(GGML_OP_SSM_SCAN);
    registry.add({ "hip.ssm_scan_f32", GGML_OP_SSM_SCAN, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_ssm_scan });
}

}  // namespace ggml::hrx
