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

// hip.fill_f16 / hip.add_f16: the f16 KQ-mask chain of the qwen4exp full-attention layer (kernels/f16_mask.hip,
// engine #679). The mask is qwen4exp's sparse-attention mask:
//   fill(-INFINITY) -> set_rows(zeros, top_k) -> add(kq_mask)
// on f16 [1, n_kv, n_batch, n_stream]. `hip.set_rows` is on the device (engine #1251), but the fill and the add
// had no matcher at all: the Loom corpus carries f32-only binary/scale/copy ops and the add-on's own fill/copy
// matchers require GGML_TYPE_F32, so with the QSA path on (every context > 2,051 tokens) the census read 38-52
// nodes off HRX and 74-101 graph splits against 2/2 on the dense path.
//
// Admitted: contiguous, packed f16 tensors with one flat element count; `add` needs both sources the same shape
// as the output (the mask add is same-shape, not broadcast). Everything else declines and keeps today's
// placement, so a f16 op with an unusual stride layout cannot be computed wrongly by these kernels.
// GGML_HRX_DISABLE_DISPATCH=hip.fill_f16 / hip.add_f16 turn them off.

#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <cstring>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "f16_mask";
constexpr const char * kFillSymbol = "fill_f16";
constexpr const char * kAddSymbol  = "add_f16";
constexpr int64_t      kMaxElements = int64_t{ 1 } << 30;

bool g_registered = false;

// flat elementwise: every stride packs the elements in order
bool packed_f16(const Value & value) {
    size_t expected = sizeof(ggml_fp16_t);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] > 1 && value.nb[i] != expected) {
            return false;
        }
        expected *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

bool flat_f16(const Value & value) {
    return value.type == GGML_TYPE_F16 && value.contiguous && packed_f16(value) && value.element_count > 0 &&
           value.element_count <= kMaxElements;
}

bool same_shape(const Value & lhs, const Value & rhs) {
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (lhs.ne[i] != rhs.ne[i]) {
            return false;
        }
    }
    return true;
}

bool launch_flat(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n");
    if (n == parameters.end() || n->second <= 0) {
        return false;
    }
    const int64_t threads = 256;   // must match kThreads in kernels/f16_mask.hip
    const int64_t per     = 8;     // and kPerThread
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + threads * per - 1) / (threads * per)), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(threads), 1, 1 };
    return true;
}

bool match_fill_f16(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_FILL || node->inputs.size() != 1) {
        return false;
    }
    const Value * out    = context.graph.values().find(node->output);
    const FillParams * params = op_params_as<FillParams>(node->params);
    if (out == nullptr || params == nullptr || !flat_f16(*out)) {
        return false;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &params->value, sizeof(bits));
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kFillSymbol));
    dispatch.kernel.integer_parameters.emplace("n", out->element_count);
    dispatch.kernel.integer_parameters.emplace("value_bits", static_cast<int64_t>(bits));
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_add_f16(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_ADD || node->inputs.size() != 2) {
        return false;
    }
    const Value * a   = context.graph.values().find(node->inputs[0]);
    const Value * b   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (a == nullptr || b == nullptr || out == nullptr || !flat_f16(*a) || !flat_f16(*b) || !flat_f16(*out) ||
        !same_shape(*a, *out) || !same_shape(*b, *out)) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(kAddSymbol));
    dispatch.kernel.integer_parameters.emplace("n", out->element_count);
    dispatch.bindings.push_back({ a->id, 0, a->byte_count });
    dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_f16_mask_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_checked_hip_kernel({ kFillSymbol,
                                  kCodeObject,
                                  // Write, not ReadWrite: a fill does not read its destination, and the extra
                                  // read makes the executor stage an upload of the whole mask on every program that
                                  // contains it (runtime/command-program-executor.cpp:745 decides upload from the
                                  // aggregated read).
                                  { { "y", ResourceAccess::Write } },
                                  { "n", "value_bits" },
                                  { "n" },
                                  launch_flat });
    register_checked_hip_kernel({ kAddSymbol,
                                  kCodeObject,
                                  { { "a", ResourceAccess::Read }, { "b", ResourceAccess::Read },
                                    { "y", ResourceAccess::Write } },
                                  { "n" },
                                  { "n" },
                                  launch_flat });
    // Both kernels are opt-in until the model-level comparison exists. The op suite proves the arithmetic on real f16
    // shapes (fill 6/6, add 48/48 against the CPU) and the census proves the placement (26 vs 52 nodes off HRX), but
    // neither proves the mask that reaches attention is the same one the CPU path would produce, and a finite-but-wrong
    // mask changes every attention score without failing any non-finite check. The comparison is one greedy-text arm on
    // a quiet box (same prompt, kernel on vs GGML_HRX_DISABLE_DISPATCH, texts diffed); three attempts were lost to other
    // tenants holding the pool (MemAvailable 1-5 GiB, GTT 90-98 GiB at every gate sample), so the flag stays until it
    // runs rather than the default resting on a sanity check.
    static const bool fill_enabled = [] { const char * e = getenv("GGML_HRX_HIP_F16_FILL"); return e != nullptr && atoi(e) != 0; }();
    if (fill_enabled) {
        registry.add({ "hip.fill_f16", GGML_OP_FILL, DispatchMatchKind::SingleOp, 10, DispatchSource::Common,
                       match_fill_f16 });
    }
    // hip.add_f16 is registered only on request: with it active the 18.8k prefill completes and the first sample
    // returns all-NaN logits (248320 of 248320), and with it declined the same arm is clean, so this kernel's
    // precondition at prefill widths is NOT established. The 216-token sparse arm is clean either way, which is why
    // it took a 18.8k run to see it - the lesson from the owner's prefill-GEMM N%16 study: a tile that gives wrong
    // output means its matcher's preconditions are unproven, and shipping it is worse than the CPU path it replaces.
    // GGML_HRX_HIP_F16_ADD=1 turns it on for whoever audits it.
    static const bool add_enabled = [] { const char * e = getenv("GGML_HRX_HIP_F16_ADD"); return e != nullptr && atoi(e) != 0; }();
    if (add_enabled) {
        registry.add({ "hip.add_f16", GGML_OP_ADD, DispatchMatchKind::SingleOp, 10, DispatchSource::Common,
                       match_add_f16 });
    }
    g_registered = true;
}

}  // namespace ggml::hrx
