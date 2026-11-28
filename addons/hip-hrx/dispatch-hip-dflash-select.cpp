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

// The DFlash2 candidate selector on HRX (kernels/dflash_select.hip). The drafter graph of Qwen3.8-27B
// DFlash2 (llama.cpp src/models/dflash.cpp, build_dflash2_selector) had 9 nodes with no HRX dispatch in its
// 8-token graph (FILL, TOP_K, GET_ROWS, 2 I32 -> F32 CPY, 4 I32 CONT; placement probe 2026-10-24), so
// `1bit serve --dflash` (strict placement) refused it. Each op here is a SingleOp fallback at a low priority:
// every node a Loom or HIP matcher already takes keeps its route; these only claim what had none.
//
//   hip.topk_f32 (TOP_K, 10): f32 rows (unit column stride), k <= 16, I32 [k, rows] contiguous output.
//     ne0 <= 4096: one dispatch (one workgroup per row); longer rows: one workgroup per 4096 columns writes
//     its k best keys to a transient, a second dispatch merges them per row (the 248320-entry vocabulary:
//     61 x 8 workgroups, then 8). Ties go to the lower index; on tie-free rows the output equals ggml-cpu's
//     byte for byte (its order: descending with entries 0 and 1 swapped).
//   hip.fill_f32 (FILL, 10): contiguous f32 output; the constant is the node's FillParams (op-params.h), so
//     it is part of the program-cache key.
//   hip.copy4_cpy / hip.copy4_cont (CPY / CONT, -20, below every other copy): 4-byte elements with an I32
//     source: I32 -> I32 and I32 -> F32 (converted), any source and destination strides in whole elements,
//     ggml's flat order. F32 -> F32 stays with the Loom copies.
//   hip.get_rows4 (GET_ROWS, -20, below common.get_rows_small_f32 at 0): F32 / I32 rows of any width with
//     unit column stride and whole-element strides, I32 ids of any strides, contiguous output of the source
//     type - the batched one-wide gather the selector does on the logits ([1, 248320, T] by [k, T]).
//
// GGML_HRX_DISABLE_DISPATCH=hip.topk_f32 / hip.fill_f32 / hip.copy4 / hip.get_rows4 turn them off.

#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "graph/op-params.h"
#include "ggml.h"

#include <cstdint>
#include <cstring>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject   = "dflash_select";
constexpr int64_t      kTopkChunk    = 4096;
constexpr int64_t      kTopkMaxK     = 16;
constexpr int64_t      kMaxElements  = int64_t{ 1 } << 30;
bool                   g_registered  = false;

int64_t param(const std::map<std::string, int64_t> & parameters, const char * name) {
    const auto it = parameters.find(name);
    return it == parameters.end() ? -1 : it->second;
}

bool launch_topk_chunks(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const int64_t chunks = param(parameters, "chunks"), rows = param(parameters, "rows");
    if (chunks <= 0 || chunks > (1 << 20) || rows <= 0 || rows > 65535) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(chunks), static_cast<uint32_t>(rows), 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool launch_topk_merge(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const int64_t rows = param(parameters, "rows");
    if (rows <= 0 || rows > (1 << 24)) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(rows), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool launch_elements(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const int64_t n = param(parameters, "n");
    if (n <= 0 || n > kMaxElements) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n + 255) / 256), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool launch_get_rows(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const int64_t ne0 = param(parameters, "ne0"), rows = param(parameters, "rows");
    if (ne0 <= 0 || ne0 > (1 << 24) || rows <= 0 || rows > 65535) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((ne0 + 255) / 256), static_cast<uint32_t>(rows), 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool four_byte_type(ggml_type type) {
    return type == GGML_TYPE_F32 || type == GGML_TYPE_I32;
}

// every stride a whole number of 4-byte elements that fits the kernels' 32-bit strides; the span the
// value's elements reach, in bytes
bool element_strides(const Value & value, uint64_t & span_bytes) {
    uint64_t last = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] <= 0 || value.nb[i] % 4 != 0 || value.nb[i] / 4 > UINT32_MAX) {
            return false;
        }
        last += static_cast<uint64_t>(value.ne[i] - 1) * value.nb[i];
    }
    span_bytes = last + 4;
    return span_bytes <= (uint64_t{ 1 } << 32);
}

bool packed(const Value & value) {
    size_t expected = 4;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (value.ne[i] > 1 && value.nb[i] != expected) {
            return false;
        }
        expected *= static_cast<size_t>(value.ne[i]);
    }
    return true;
}

ValueId add_transient(const DispatchMatchContext & context, DispatchMatch & match, const char * name, size_t bytes) {
    const ValueId id(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    match.transients.push_back({ id, name, bytes, 256 });
    return id;
}

bool match_topk(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_TOP_K || node->inputs.size() != 1) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * out = context.graph.values().find(node->output);
    uint64_t      span = 0;
    if (x == nullptr || out == nullptr || x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_I32 ||
        x->nb[0] != sizeof(float) || !element_strides(*x, span) || !out->contiguous || !packed(*out)) {
        return false;
    }
    const int64_t k = out->ne[0], ne0 = x->ne[0];
    const int64_t rows = x->ne[1] * x->ne[2] * x->ne[3];
    if (k < 1 || k > kTopkMaxK || ne0 < k || ne0 > (int64_t{ 1 } << 31) - 1 || out->ne[1] != x->ne[1] ||
        out->ne[2] != x->ne[2] || out->ne[3] != x->ne[3] || rows < 1 || rows > 65535) {
        return false;
    }
    const int64_t chunks     = (ne0 + kTopkChunk - 1) / kTopkChunk;
    const bool    final_pass = chunks == 1;
    const char *  chunk_name = k <= 8 ? "topk_f32_chunks_k8" : "topk_f32_chunks_k16";
    const char *  merge_name = k <= 8 ? "topk_merge_k8" : "topk_merge_k16";
    // one key per (row, chunk, rank); a one-chunk TOP_K never touches it but the binding needs storage
    const size_t  key_bytes     = static_cast<size_t>(final_pass ? 1 : rows * chunks * k) * sizeof(uint64_t);
    const size_t  scratch_bytes = key_bytes < 256 ? 256 : key_bytes;
    const ValueId scratch       = add_transient(context, match, "hip.topk_f32.keys", scratch_bytes);

    Dispatch chunk;
    chunk.kernel = make_kernel_specialization(hip_kernel_ref(chunk_name));
    chunk.kernel.integer_parameters.emplace("ne0", ne0);
    chunk.kernel.integer_parameters.emplace("ne1", x->ne[1]);
    chunk.kernel.integer_parameters.emplace("ne2", x->ne[2]);
    chunk.kernel.integer_parameters.emplace("nb1", static_cast<int64_t>(x->nb[1] / 4));
    chunk.kernel.integer_parameters.emplace("nb2", static_cast<int64_t>(x->nb[2] / 4));
    chunk.kernel.integer_parameters.emplace("nb3", static_cast<int64_t>(x->nb[3] / 4));
    chunk.kernel.integer_parameters.emplace("k", k);
    chunk.kernel.integer_parameters.emplace("chunk", kTopkChunk);
    chunk.kernel.integer_parameters.emplace("final_pass", final_pass ? 1 : 0);
    chunk.kernel.integer_parameters.emplace("chunks", chunks);
    chunk.kernel.integer_parameters.emplace("rows", rows);
    chunk.bindings.push_back({ x->storage_root, x->storage_offset, static_cast<size_t>(span) });
    chunk.bindings.push_back({ out->id, 0, out->byte_count });
    chunk.bindings.push_back({ scratch, 0, scratch_bytes });
    match.dispatches.push_back(std::move(chunk));
    if (!final_pass) {
        Dispatch merge;
        merge.kernel = make_kernel_specialization(hip_kernel_ref(merge_name));
        merge.kernel.integer_parameters.emplace("chunks", chunks);
        merge.kernel.integer_parameters.emplace("k", k);
        merge.kernel.integer_parameters.emplace("rows", rows);
        merge.bindings.push_back({ scratch, 0, scratch_bytes });
        merge.bindings.push_back({ out->id, 0, out->byte_count });
        match.dispatches.push_back(std::move(merge));
    }
    match.covered_nodes.push_back(context.root_index);
    return true;
}

bool match_fill(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_FILL) {
        return false;
    }
    const Value *      out    = context.graph.values().find(node->output);
    const FillParams * params = op_params_as<FillParams>(node->params);
    if (out == nullptr || params == nullptr || out->type != GGML_TYPE_F32 || !out->contiguous || !packed(*out) ||
        out->element_count <= 0 || out->element_count > kMaxElements) {
        return false;
    }
    uint32_t bits = 0;
    std::memcpy(&bits, &params->value, sizeof(bits));
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("fill_f32"));
    dispatch.kernel.integer_parameters.emplace("n", out->element_count);
    dispatch.kernel.integer_parameters.emplace("value", static_cast<int64_t>(bits));
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool make_copy4(const Value & source, const Value & output, DispatchMatch & match, size_t root_index) {
    uint64_t source_span = 0, output_span = 0;
    if (source.type != GGML_TYPE_I32 || !four_byte_type(output.type) || source.element_count <= 0 ||
        source.element_count != output.element_count || source.element_count > kMaxElements ||
        !element_strides(source, source_span) || !element_strides(output, output_span) ||
        source.storage == output.storage) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("copy4_strided"));
    dispatch.kernel.integer_parameters.emplace("n", source.element_count);
    dispatch.kernel.integer_parameters.emplace("sne0", source.ne[0]);
    dispatch.kernel.integer_parameters.emplace("sne1", source.ne[1]);
    dispatch.kernel.integer_parameters.emplace("sne2", source.ne[2]);
    dispatch.kernel.integer_parameters.emplace("dne0", output.ne[0]);
    dispatch.kernel.integer_parameters.emplace("dne1", output.ne[1]);
    dispatch.kernel.integer_parameters.emplace("dne2", output.ne[2]);
    const char * snb[4] = { "snb0", "snb1", "snb2", "snb3" };
    const char * dnb[4] = { "dnb0", "dnb1", "dnb2", "dnb3" };
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        dispatch.kernel.integer_parameters.emplace(snb[i], static_cast<int64_t>(source.nb[i] / 4));
        dispatch.kernel.integer_parameters.emplace(dnb[i], static_cast<int64_t>(output.nb[i] / 4));
    }
    dispatch.kernel.integer_parameters.emplace("mode", output.type == GGML_TYPE_F32 ? 1 : 0);
    dispatch.bindings.push_back({ source.storage_root, source.storage_offset, static_cast<size_t>(source_span) });
    if (output.contiguous) {
        dispatch.bindings.push_back({ output.id, 0, output.byte_count });
    } else {
        dispatch.bindings.push_back({ output.storage_root, output.storage_offset, static_cast<size_t>(output_span) });
    }
    match.covered_nodes.push_back(root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool match_copy4_cpy(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_CPY || node->inputs.size() != 2) {
        return false;
    }
    const Value * source = context.graph.values().find(node->inputs[0]);
    const Value * target = context.graph.values().find(node->inputs[1]);
    const Value * output = context.graph.values().find(node->output);
    if (source == nullptr || target == nullptr || output == nullptr || target->type != output->type ||
        target->element_count != output->element_count || source->storage == target->storage) {
        return false;
    }
    return make_copy4(*source, *output, match, context.root_index);
}

bool match_copy4_cont(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_CONT || node->inputs.size() != 1) {
        return false;
    }
    const Value * source = context.graph.values().find(node->inputs[0]);
    const Value * output = context.graph.values().find(node->output);
    if (source == nullptr || output == nullptr || source->type != output->type) {
        return false;
    }
    return make_copy4(*source, *output, match, context.root_index);
}

bool match_get_rows4(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_GET_ROWS || node->inputs.size() != 2) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * ids = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    uint64_t      x_span = 0, ids_span = 0;
    if (x == nullptr || ids == nullptr || out == nullptr || !four_byte_type(x->type) || out->type != x->type ||
        ids->type != GGML_TYPE_I32 || x->nb[0] != 4 || !element_strides(*x, x_span) ||
        !element_strides(*ids, ids_span) || !out->contiguous || !packed(*out)) {
        return false;
    }
    const int64_t rows = ids->ne[0] * ids->ne[1] * ids->ne[2];
    if (ids->ne[3] != 1 || x->ne[2] != ids->ne[1] || x->ne[3] != ids->ne[2] || out->ne[0] != x->ne[0] ||
        out->ne[1] != ids->ne[0] || out->ne[2] != ids->ne[1] || out->ne[3] != ids->ne[2] || rows < 1 ||
        rows > 65535 || x->ne[0] > (1 << 24) || x->ne[1] > INT32_MAX) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("get_rows4"));
    dispatch.kernel.integer_parameters.emplace("ne0", x->ne[0]);
    dispatch.kernel.integer_parameters.emplace("ne01", x->ne[1]);
    dispatch.kernel.integer_parameters.emplace("snb1", static_cast<int64_t>(x->nb[1] / 4));
    dispatch.kernel.integer_parameters.emplace("snb2", static_cast<int64_t>(x->nb[2] / 4));
    dispatch.kernel.integer_parameters.emplace("snb3", static_cast<int64_t>(x->nb[3] / 4));
    dispatch.kernel.integer_parameters.emplace("ne10", ids->ne[0]);
    dispatch.kernel.integer_parameters.emplace("ne11", ids->ne[1]);
    dispatch.kernel.integer_parameters.emplace("inb0", static_cast<int64_t>(ids->nb[0] / 4));
    dispatch.kernel.integer_parameters.emplace("inb1", static_cast<int64_t>(ids->nb[1] / 4));
    dispatch.kernel.integer_parameters.emplace("inb2", static_cast<int64_t>(ids->nb[2] / 4));
    dispatch.kernel.integer_parameters.emplace("rows", rows);
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, static_cast<size_t>(x_span) });
    dispatch.bindings.push_back({ ids->storage_root, ids->storage_offset, static_cast<size_t>(ids_span) });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_dflash_select_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    const std::vector<const char *> topk_args = { "ne0", "ne1", "ne2", "nb1", "nb2", "nb3", "k", "chunk", "final_pass" };
    for (const char * name : { "topk_f32_chunks_k8", "topk_f32_chunks_k16" }) {
        register_checked_hip_kernel({
            name,
            kCodeObject,
            { { "x", ResourceAccess::Read }, { "dst", ResourceAccess::Write }, { "scratch", ResourceAccess::Write } },
            topk_args,
            { "chunks", "rows" },
            launch_topk_chunks,
        });
    }
    for (const char * name : { "topk_merge_k8", "topk_merge_k16" }) {
        register_checked_hip_kernel({
            name,
            kCodeObject,
            { { "scratch", ResourceAccess::Read }, { "dst", ResourceAccess::Write } },
            { "chunks", "k" },
            { "rows" },
            launch_topk_merge,
        });
    }
    register_checked_hip_kernel({
        "fill_f32",
        kCodeObject,
        { { "y", ResourceAccess::Write } },
        { "n", "value" },
        { "n" },
        launch_elements,
    });
    register_checked_hip_kernel({
        "copy4_strided",
        kCodeObject,
        { { "x", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "n", "sne0", "sne1", "sne2", "snb0", "snb1", "snb2", "snb3", "dne0", "dne1", "dne2", "dnb0", "dnb1",
          "dnb2", "dnb3", "mode" },
        { "n" },
        launch_elements,
    });
    register_checked_hip_kernel({
        "get_rows4",
        kCodeObject,
        { { "x", ResourceAccess::Read }, { "ids", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "ne0", "ne01", "snb1", "snb2", "snb3", "ne10", "ne11", "inb0", "inb1", "inb2" },
        { "ne0", "rows" },
        launch_get_rows,
    });
    g_registered = true;
    hip_declare_eager_op(GGML_OP_TOP_K);
    hip_declare_eager_op(GGML_OP_FILL);
    registry.add({ "hip.topk_f32", GGML_OP_TOP_K, DispatchMatchKind::SingleOp, 10, DispatchSource::Common, match_topk });
    registry.add({ "hip.fill_f32", GGML_OP_FILL, DispatchMatchKind::SingleOp, 10, DispatchSource::Common, match_fill });
    registry.add({ "hip.copy4_cpy", GGML_OP_CPY, DispatchMatchKind::SingleOp, -20, DispatchSource::Common, match_copy4_cpy });
    registry.add({ "hip.copy4_cont", GGML_OP_CONT, DispatchMatchKind::SingleOp, -20, DispatchSource::Common, match_copy4_cont });
    registry.add({ "hip.get_rows4", GGML_OP_GET_ROWS, DispatchMatchKind::SingleOp, -20, DispatchSource::Common, match_get_rows4 });
}

}  // namespace ggml::hrx
