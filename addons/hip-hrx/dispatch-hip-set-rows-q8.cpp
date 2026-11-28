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

// SET_ROWS with a q8_0 or q4_0 cache (kernels/set_rows_q8.hip): the quantized-KV write (q4_0: engine #679, `-ctv q4_0`). There is no matcher here:
// ggml-hrx's dispatch-rope-set-rows.cpp matches F16/F32 caches itself and offers a cache format outside that
// table to the hook installed by register_hip_set_rows_q8_dispatch (set_hip_set_rows_hook). Its node contract
// (indices contiguous I64, cache contiguous, output->type == cache->type, same storage, rows [hidden][tokens])
// has already been checked when the hook runs; this file adds what the kernel needs on top of it: hidden a
// multiple of 32 (one q8_0 / q4_0 block), and at most 2^31 elements per row stride.
//
// GGML_HRX_HIP_SET_ROWS=0 keeps the kernels installed but refuses every node (the Loom table has no q8_0 or q4_0).

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include <cstdlib>
#include <map>
#include <string>

namespace ggml::hrx {
namespace {

bool g_registered = false;

// The cache formats this hook writes: the kernel, its code object (kernels/<stem>.hip), the bytes of one
// 32-element block, and whether that code object is in this build (a format whose kernel is absent is declined).
struct SetRowsFormat {
    const char * kernel;
    const char * code_object;
    size_t       block_bytes;
    bool         registered;
};

SetRowsFormat g_formats[] = {
    { "set_rows_q8", "set_rows_q8", 34u, false },      // half scale + 32 int8
    { "set_rows_q4_0", "set_rows_q4_0", 18u, false },  // half scale + 16 bytes of nibbles
};

const SetRowsFormat * set_rows_format(ggml_type type) {
    const SetRowsFormat * f = type == GGML_TYPE_Q8_0 ? &g_formats[0] : type == GGML_TYPE_Q4_0 ? &g_formats[1] : nullptr;
    return f != nullptr && f->registered ? f : nullptr;
}

bool launch_set_rows_q8(const std::map<std::string, int64_t> & p, HipLaunchGeometry & geometry) {
    const auto hidden = p.find("hidden"), rows = p.find("n_rows");
    if (hidden == p.end() || rows == p.end() || hidden->second <= 0 || rows->second <= 0 ||
        hidden->second % 32 != 0) {
        return false;
    }
    const int64_t blocks = rows->second * (hidden->second / 32);
    geometry.workgroup_count = { static_cast<uint32_t>((blocks + 255) / 256), 1, 1 };
    geometry.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool hip_set_rows_q8(const HipSetRowsArgs & a, DispatchMatch & match) {
    const char * env = std::getenv("GGML_HRX_HIP_SET_ROWS");
    if (!g_registered || (env != nullptr && std::atoi(env) == 0)) {
        return false;
    }
    if (a.rows == nullptr || a.indices == nullptr || a.cache == nullptr || a.output == nullptr ||
        a.rows->type != GGML_TYPE_F32 || set_rows_format(a.output->type) == nullptr ||
        (a.indices->type != GGML_TYPE_I64 && a.indices->type != GGML_TYPE_I32) || a.hidden_size % 32 != 0 ||
        a.hidden_size > (1 << 20) || a.token_count < 1 || a.token_count > (1 << 20) || a.rows_stride < a.hidden_size ||
        a.rows_stride > (1 << 26)) {
        return false;
    }
    const Value & rows     = *a.rows;
    const Value & indices  = *a.indices;
    const Value & output   = *a.output;
    const int64_t idx_size = indices.type == GGML_TYPE_I64 ? 8 : 4;
    const SetRowsFormat & format = *set_rows_format(a.output->type);
    const size_t  row_bytes   = static_cast<size_t>(a.hidden_size) / 32u * format.block_bytes;   // one cache row
    const size_t  slice_rows  = static_cast<size_t>(a.token_count) * static_cast<size_t>(a.rows_stride) * sizeof(float);
    const size_t  slice_idx   = static_cast<size_t>(a.token_count) * static_cast<size_t>(idx_size);
    const size_t  slice_cache = static_cast<size_t>(a.cache_row_count) * row_bytes;
    // One dispatch per (dim 2, dim 3) slice: llama.cpp writes a 2-D KV cache (one slice), test-backend-ops'
    // cases are 4-D. A slice's rows start at its own base and its indices index its own cache slice.
    // ggml_set_rows' indices are 3-D [rows, dim2, dim3] while rows and the cache are 4-D, so dim2 of the
    // indices pairs with dim2 of the cache and dim3 with dim3 (llama.cpp writes one slice: 1-D indices,
    // 2-D rows). test-backend-ops' cases batch over both.
    const int64_t slices = rows.ne[2] * rows.ne[3];
    if (slices < 1 || slices > 64 || indices.ne[0] != a.token_count || indices.ne[1] != rows.ne[2] ||
        indices.ne[2] != rows.ne[3] || indices.ne[3] != 1 || output.ne[2] != rows.ne[2] ||
        output.ne[3] != rows.ne[3] || output.ne[1] != a.cache_row_count) {
        return false;
    }
    for (int64_t i2 = 0; i2 < rows.ne[2]; ++i2) {
        for (int64_t i3 = 0; i3 < rows.ne[3]; ++i3) {
            const size_t off = static_cast<size_t>(i2) * rows.nb[2] + static_cast<size_t>(i3) * rows.nb[3];
            const size_t off_idx =
                static_cast<size_t>(i2) * indices.nb[1] + static_cast<size_t>(i3) * indices.nb[2];
            const size_t off_out =
                static_cast<size_t>(i2) * output.nb[2] + static_cast<size_t>(i3) * output.nb[3];
            Dispatch dispatch;
            dispatch.kernel = make_kernel_specialization(hip_kernel_ref(format.kernel));
            dispatch.kernel.integer_parameters.emplace("hidden", a.hidden_size);
            dispatch.kernel.integer_parameters.emplace("n_rows", a.token_count);
            dispatch.kernel.integer_parameters.emplace("rows_stride", a.rows_stride);
            dispatch.kernel.integer_parameters.emplace("idx_bytes", idx_size);
            dispatch.bindings.push_back({ rows.storage_root, rows.storage_offset + off, slice_rows });
            dispatch.bindings.push_back({ indices.id, off_idx, slice_idx });
            dispatch.bindings.push_back({ output.id, off_out, slice_cache });
            match.dispatches.push_back(std::move(dispatch));
        }
    }
    return true;
}

}  // namespace

void register_hip_set_rows_q8_dispatch(DispatchRegistryBuilder &) {
    for (SetRowsFormat & format : g_formats) {
        if (!hip_code_object_embedded(format.code_object)) {
            continue;
        }
        register_checked_hip_kernel({
            format.kernel,
            format.code_object,
            { { "rows", ResourceAccess::Read },
              { "indices", ResourceAccess::Read },
              { "cache", ResourceAccess::ReadWrite } },
            { "hidden", "n_rows", "rows_stride", "idx_bytes" },
            { "hidden", "n_rows" },
            launch_set_rows_q8,
        });
        format.registered = true;
        g_registered      = true;
    }
    if (!g_registered) {
        return;
    }
    set_hip_set_rows_hook(hip_set_rows_q8);
}

}  // namespace ggml::hrx
