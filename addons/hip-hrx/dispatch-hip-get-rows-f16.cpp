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

// GET_ROWS of f16 rows from a strided source into f32 (kernels/hrx_get_rows_f16.hip) -> hip.get_rows_f16 (engine#679).
//
// Why it exists. Qwen3.8-Flash-Next (qwen4exp) reads its QSA indexer cache with two GET_ROWS per QSA layer
// (llama-memory-hybrid-idx.cpp kpool_access): the key half of each row for the block mean, and the pooled half (a view
// at idx_dim elements into each row) for the lightning indexer. The cache takes the context's type_k, f16 by default,
// and both sources are row-strided views, so no fork GET_ROWS form takes them (dispatch-get-rows-support.h: every fork
// form needs a contiguous source) and the scheduler put both on the CPU: two host round trips per QSA layer, 24 per
// decode step (profile 2026-11-21 at a 19,031-token prompt: 1.0-1.1 ms of GPU idle before each, 30.8 of 95 ms/step).
// The key-half gather is taken by hip.qsa_pool_blocks (its own claim); this matcher executes the pooled-half gather
// and any other f16 -> f32 GET_ROWS of that layout.
//
// The matcher admits what the kernel serves: f16 source with unit column stride and whole-element strides within u32,
// i32 ids with whole-element strides, a contiguous packed f32 destination [ne0, ne10, ne11, ne12] that shares no
// storage with either input, the ggml shape rules of GET_ROWS (src ne2 = ids ne1, src ne3 = ids ne2, ids ne3 = 1).
// Priority -30, below every other GET_ROWS matcher, so it only runs where none of them matches.
//
// The tensor claim (hip_declare_tensor_claim) is the same predicate on the ggml tensors, restricted to a
// non-contiguous source: that is the case the fork's placement declines and the only one this file has to answer.
// GGML_HRX_DISABLE_DISPATCH=hip.get_rows_f16 declines the matcher, and the claim follows.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kThreads = 128;
constexpr int64_t kU32     = 0xFFFFFFFFll;
constexpr char    kName[]  = "hip.get_rows_f16";

bool g_registered = false;

bool launch_get_rows_f16(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto r = parameters.find("rows");
    if (r == parameters.end() || r->second < 1 || r->second > kU32 / 2) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>(r->second), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

// The layout facts both callers check, from ggml tensors (the claim) or graph values (the matcher).
struct Layout {
    ggml_type                          src_type, ids_type, out_type;
    std::array<int64_t, GGML_MAX_DIMS> sne, ine, one;
    std::array<size_t, GGML_MAX_DIMS>  snb, inb;
    bool                               out_packed;
    bool                               out_shares_storage;
};

// every stride a whole number of `elem`-byte elements within u32; the byte span the elements reach
bool element_span(const std::array<int64_t, GGML_MAX_DIMS> & ne, const std::array<size_t, GGML_MAX_DIMS> & nb,
                  size_t elem, uint64_t & span) {
    uint64_t last = 0;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (ne[i] < 1 || nb[i] % elem != 0 || static_cast<int64_t>(nb[i] / elem) > kU32) {
            return false;
        }
        last += static_cast<uint64_t>(ne[i] - 1) * nb[i];
    }
    span = last + elem;
    return span <= (uint64_t{ 1 } << 32);
}

bool layout_ok(const Layout & l, uint64_t & src_span, uint64_t & ids_span, int64_t & rows) {
    if (l.src_type != GGML_TYPE_F16 || l.ids_type != GGML_TYPE_I32 || l.out_type != GGML_TYPE_F32 ||
        l.snb[0] != sizeof(ggml_fp16_t) || !l.out_packed || l.out_shares_storage) {
        return false;
    }
    if (!element_span(l.sne, l.snb, sizeof(ggml_fp16_t), src_span) || !element_span(l.ine, l.inb, 4, ids_span)) {
        return false;
    }
    rows = l.ine[0] * l.ine[1] * l.ine[2];
    return l.ine[3] == 1 && l.sne[2] == l.ine[1] && l.sne[3] == l.ine[2] && l.one[0] == l.sne[0] &&
           l.one[1] == l.ine[0] && l.one[2] == l.ine[1] && l.one[3] == l.ine[2] && rows >= 1 && rows <= kU32 / 2 &&
           l.sne[0] <= (int64_t{ 1 } << 24) && l.sne[1] <= INT32_MAX && l.ine[0] * l.ine[1] <= kU32;
}

bool packed_f32(const std::array<int64_t, GGML_MAX_DIMS> & ne, const std::array<size_t, GGML_MAX_DIMS> & nb) {
    size_t expected = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (ne[i] > 1 && nb[i] != expected) {
            return false;
        }
        expected *= static_cast<size_t>(ne[i]);
    }
    return true;
}

template <typename T> std::array<int64_t, GGML_MAX_DIMS> ne_of(const T & t) {
    return { t.ne[0], t.ne[1], t.ne[2], t.ne[3] };
}
template <typename T> std::array<size_t, GGML_MAX_DIMS> nb_of(const T & t) {
    return { t.nb[0], t.nb[1], t.nb[2], t.nb[3] };
}

const ggml_tensor * storage_of(const ggml_tensor * t) {
    return t->view_src != nullptr ? t->view_src : t;
}

bool get_rows_f16_claim(const ggml_tensor * op) {
    if (!g_registered || op == nullptr || op->op != GGML_OP_GET_ROWS || op->src[0] == nullptr ||
        op->src[1] == nullptr || ggml_is_contiguous(op->src[0]) || dispatch_name_disabled(kName)) {
        return false;
    }
    const ggml_tensor * x = op->src[0];
    const ggml_tensor * ids = op->src[1];
    Layout              l{ x->type,    ids->type,  op->type,  ne_of(*x), ne_of(*ids), ne_of(*op), nb_of(*x),
              nb_of(*ids), packed_f32(ne_of(*op), nb_of(*op)) && op->type == GGML_TYPE_F32,
              storage_of(op) == storage_of(x) || storage_of(op) == storage_of(ids) };
    uint64_t            src_span = 0, ids_span = 0;
    int64_t             rows = 0;
    return layout_ok(l, src_span, ids_span, rows);
}

bool match_get_rows_f16(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!g_registered || node == nullptr || node->op != GGML_OP_GET_ROWS || node->inputs.size() != 2 ||
        dispatch_name_disabled(kName)) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * ids = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (x == nullptr || ids == nullptr || out == nullptr) {
        return false;
    }
    Layout   l{ x->type,    ids->type,  out->type, ne_of(*x), ne_of(*ids), ne_of(*out), nb_of(*x),
              nb_of(*ids), out->contiguous && packed_f32(ne_of(*out), nb_of(*out)),
              out->storage_root == x->storage_root || out->storage_root == ids->storage_root };
    uint64_t src_span = 0, ids_span = 0;
    int64_t  rows = 0;
    if (!layout_ok(l, src_span, ids_span, rows) || x->storage_offset % sizeof(ggml_fp16_t) != 0 ||
        ids->storage_offset % 4 != 0) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_get_rows_f16_f32"));
    auto & p        = dispatch.kernel.integer_parameters;
    p.emplace("ne0", x->ne[0]);
    p.emplace("ne01", x->ne[1]);
    p.emplace("snb1", static_cast<int64_t>(x->nb[1] / sizeof(ggml_fp16_t)));
    p.emplace("snb2", static_cast<int64_t>(x->nb[2] / sizeof(ggml_fp16_t)));
    p.emplace("snb3", static_cast<int64_t>(x->nb[3] / sizeof(ggml_fp16_t)));
    p.emplace("ne10", ids->ne[0]);
    p.emplace("ne11", ids->ne[1]);
    p.emplace("inb0", static_cast<int64_t>(ids->nb[0] / 4));
    p.emplace("inb1", static_cast<int64_t>(ids->nb[1] / 4));
    p.emplace("inb2", static_cast<int64_t>(ids->nb[2] / 4));
    p.emplace("rows", rows);
    dispatch.bindings.push_back({ x->storage_root, x->storage_offset, static_cast<size_t>(src_span) });
    dispatch.bindings.push_back({ ids->storage_root, ids->storage_offset, static_cast<size_t>(ids_span) });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_get_rows_f16_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_get_rows_f16")) {
        return;
    }
    register_checked_hip_kernel({
        "hrx_get_rows_f16_f32",
        "hrx_get_rows_f16",
        { { "x", ResourceAccess::Read }, { "ids", ResourceAccess::Read }, { "y", ResourceAccess::Write } },
        { "ne0", "ne01", "snb1", "snb2", "snb3", "ne10", "ne11", "inb0", "inb1", "inb2" },
        // every integer launch_get_rows_f16 reads: the executable cache key
        { "rows" },
        launch_get_rows_f16,
    });
    g_registered = true;
#if GGML_HRX_HIP_TENSOR_CLAIM
    hip_declare_tensor_claim(get_rows_f16_claim);
#endif
    registry.add({ kName, GGML_OP_GET_ROWS, DispatchMatchKind::SingleOp, -30, DispatchSource::Common,
                   match_get_rows_f16 });
}

}  // namespace ggml::hrx
