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

// SET_ROWS with a q8_0 cache (kernels/set_rows_q8.hip): the quantized-KV write. There is no matcher here:
// ggml-hrx's dispatch-rope-set-rows.cpp matches F16/F32 caches itself and offers a cache format outside that
// table to the hook installed by register_hip_set_rows_q8_dispatch (set_hip_set_rows_hook). Its node contract
// (indices contiguous I64, cache contiguous, output->type == cache->type, same storage, rows [hidden][tokens])
// has already been checked when the hook runs; this file adds what the kernel needs on top of it: hidden a
// multiple of 32 (one q8_0 block), and at most 2^31 elements per row stride.
//
// GGML_HRX_HIP_SET_ROWS=0 keeps the kernel installed but refuses every node (the Loom table has no q8_0).

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include <cstdlib>
#include <map>
#include <string>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "set_rows_q8";
bool                   g_registered = false;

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

bool hip_set_rows_q8(const HipSetRowsArgs & a, Dispatch & dispatch) {
    const char * env = std::getenv("GGML_HRX_HIP_SET_ROWS");
    if (!g_registered || (env != nullptr && std::atoi(env) == 0)) {
        return false;
    }
    if (a.rows == nullptr || a.indices == nullptr || a.cache == nullptr || a.output == nullptr ||
        a.rows->type != GGML_TYPE_F32 || a.output->type != GGML_TYPE_Q8_0 || a.hidden_size % 32 != 0 ||
        (a.indices->type != GGML_TYPE_I64 && a.indices->type != GGML_TYPE_I32) || a.hidden_size > (1 << 20) ||
        a.token_count < 1 || a.token_count > (1 << 20) || a.rows_stride < a.hidden_size || a.rows_stride > (1 << 26)) {
        return false;
    }
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("set_rows_q8"));
    dispatch.kernel.integer_parameters.emplace("hidden", a.hidden_size);
    dispatch.kernel.integer_parameters.emplace("n_rows", a.token_count);
    dispatch.kernel.integer_parameters.emplace("rows_stride", a.rows_stride);
    // llama.cpp's KV cache writes use I64 row indices; test-backend-ops' q8_0 SET_ROWS case uses I32
    dispatch.kernel.integer_parameters.emplace("idx_bytes", a.indices->type == GGML_TYPE_I64 ? 8 : 4);
    dispatch.bindings.push_back({ a.rows->storage_root, a.rows->storage_offset, a.rows_span_bytes });
    dispatch.bindings.push_back({ a.indices->id, 0, a.indices->byte_count });
    dispatch.bindings.push_back({ a.output->id, 0, a.output->byte_count });
    return true;
}

}  // namespace

void register_hip_set_rows_q8_dispatch(DispatchRegistryBuilder &) {
    if (!hip_code_object_embedded(kCodeObject)) {
        return;
    }
    register_hip_kernel({
        "set_rows_q8",
        kCodeObject,
        { { "rows", ResourceAccess::Read },
          { "indices", ResourceAccess::Read },
          { "cache", ResourceAccess::ReadWrite } },
        { "hidden", "n_rows", "rows_stride", "idx_bytes" },
        { "hidden", "n_rows" },
        launch_set_rows_q8,
    });
    g_registered = true;
    set_hip_set_rows_hook(hip_set_rows_q8);
}

}  // namespace ggml::hrx
