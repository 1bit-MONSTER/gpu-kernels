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

// Fallback HIP matchers for two ops the Loom corpus covers only in part, below the Loom matchers
// so those keep every shape they take:
//   hip.concat_f32   GGML_OP_CONCAT f32 along any dim with strided sources (Loom: dim 0 only)
//                    -> kernels/hip_concat_f32.hip
//   hip.ssm_conv_f32 GGML_OP_SSM_CONV f32, any token / sequence count (Loom: <= 512 outputs, S <= 4)
//                    -> kernels/hip_ssm_conv_f32.hip
// Without them ZAYA's prompt graph put both ops on the CPU in every layer (161 graph splits at
// a 512-token ubatch).

#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <limits>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr KernelCatalogRef kHipConcatKernel  = hip_kernel_ref("hip_concat_f32");
constexpr KernelCatalogRef kHipSsmConvKernel = hip_kernel_ref("hip_ssm_conv_f32");

constexpr uint64_t kU32Max = std::numeric_limits<uint32_t>::max();

bool packed_f32(const Value & v) {
    size_t stride = sizeof(float);
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] <= 0 || (v.ne[i] > 1 && v.nb[i] != stride)) {
            return false;
        }
        stride *= static_cast<size_t>(v.ne[i]);
    }
    return v.type == GGML_TYPE_F32;
}

// f32 with element-aligned strides that fit in uint32 elements; |unit_rows| also wants nb0 = 4.
bool f32_rows(const Value & v, bool unit_rows = true) {
    if (v.type != GGML_TYPE_F32 || (unit_rows && v.nb[0] != sizeof(float))) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] <= 0 || v.nb[i] % sizeof(float) != 0 || v.nb[i] / sizeof(float) > kU32Max) {
            return false;
        }
    }
    return true;
}

bool launch_hip_concat(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const auto n = p.find("element_count");
    const auto v = p.find("vec4");
    if (n == p.end() || v == p.end() || n->second <= 0 || (v->second != 0 && n->second % 4 != 0)) {
        return false;
    }
    const int64_t threads = v->second != 0 ? n->second / 4 : n->second;
    if ((threads + 255) / 256 > 0x7fffffff) {
        return false;
    }
    g.workgroup_count = { static_cast<uint32_t>((threads + 255) / 256), 1, 1 };
    g.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_hip_concat(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_CONCAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * a   = context.graph.values().find(node->inputs[0]);
    const Value * b   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (a == nullptr || b == nullptr || out == nullptr || out->tensor == nullptr || !packed_f32(*out) ||
        !f32_rows(*a, false) || !f32_rows(*b, false) ||
        static_cast<uint64_t>(out->element_count) > kU32Max || a->storage == out->storage ||
        b->storage == out->storage) {
        return false;
    }
    const int32_t dim = out->tensor->op_params[0];
    if (dim < 0 || dim >= GGML_MAX_DIMS) {
        return false;
    }
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        const int64_t want = i == dim ? out->ne[i] - a->ne[i] : out->ne[i];
        if ((i != dim && a->ne[i] != out->ne[i]) || b->ne[i] != want) {
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kHipConcatKernel);
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("element_count", out->element_count);
    ip.emplace("ne0", out->ne[0]);
    ip.emplace("ne1", out->ne[1]);
    ip.emplace("ne2", out->ne[2]);
    ip.emplace("ne3", out->ne[3]);
    ip.emplace("dim", dim);
    ip.emplace("a_ne_dim", a->ne[dim]);
    ip.emplace("a_nb0", static_cast<int64_t>(a->nb[0] / sizeof(float)));
    ip.emplace("a_nb1", static_cast<int64_t>(a->nb[1] / sizeof(float)));
    ip.emplace("a_nb2", static_cast<int64_t>(a->nb[2] / sizeof(float)));
    ip.emplace("a_nb3", static_cast<int64_t>(a->nb[3] / sizeof(float)));
    ip.emplace("b_nb0", static_cast<int64_t>(b->nb[0] / sizeof(float)));
    ip.emplace("b_nb1", static_cast<int64_t>(b->nb[1] / sizeof(float)));
    ip.emplace("b_nb2", static_cast<int64_t>(b->nb[2] / sizeof(float)));
    ip.emplace("b_nb3", static_cast<int64_t>(b->nb[3] / sizeof(float)));
    ip.emplace("vec4", out->ne[0] % 4 == 0 && a->nb[0] == sizeof(float) && b->nb[0] == sizeof(float) ? 1 : 0);
    dispatch.bindings.push_back({ a->id, 0, a->byte_count });
    dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool launch_hip_ssm_conv(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const auto c = p.find("channels");
    const auto t = p.find("tokens");
    const auto s = p.find("sequences");
    if (c == p.end() || t == p.end() || s == p.end() || c->second <= 0 || t->second <= 0 || s->second <= 0 ||
        t->second > 65535 || s->second > 65535) {
        return false;
    }
    g.workgroup_count = { static_cast<uint32_t>((c->second + 255) / 256), static_cast<uint32_t>(t->second),
                          static_cast<uint32_t>(s->second) };
    g.workgroup_size  = { 256, 1, 1 };
    return true;
}

bool match_hip_ssm_conv(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (node == nullptr || node->op != GGML_OP_SSM_CONV || node->inputs.size() != 2) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * w   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (x == nullptr || w == nullptr || out == nullptr || !f32_rows(*x) || !packed_f32(*w) || !packed_f32(*out)) {
        return false;
    }
    const int64_t d_conv = w->ne[0];
    const int64_t c      = w->ne[1];
    const int64_t t      = x->ne[0] - d_conv + 1;
    const int64_t s      = x->ne[2];
    if (d_conv < 1 || d_conv > 64 || t < 1 || x->ne[1] != c || x->ne[3] != 1 || w->ne[2] != 1 || w->ne[3] != 1 ||
        out->ne[0] != c || out->ne[1] != t || out->ne[2] != s || out->ne[3] != 1 || t > 65535 || s > 65535 ||
        static_cast<uint64_t>(out->element_count) > kU32Max || x->storage == out->storage ||
        w->storage == out->storage) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(kHipSsmConvKernel);
    auto & ip       = dispatch.kernel.integer_parameters;
    ip.emplace("channels", c);
    ip.emplace("tokens", t);
    ip.emplace("sequences", s);
    ip.emplace("d_conv", d_conv);
    ip.emplace("x_nb1", static_cast<int64_t>(x->nb[1] / sizeof(float)));
    ip.emplace("x_nb2", static_cast<int64_t>(x->nb[2] / sizeof(float)));
    dispatch.bindings.push_back({ x->id, 0, x->byte_count });
    dispatch.bindings.push_back({ w->id, 0, w->byte_count });
    dispatch.bindings.push_back({ out->id, 0, out->byte_count });
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

void register_hip_generic_dispatches(DispatchRegistryBuilder & registry) {
    if (hip_code_object_embedded("hip_concat_f32")) {
        register_checked_hip_kernel({
            "hip_concat_f32",
            "hip_concat_f32",
            { { "a", ResourceAccess::Read }, { "b", ResourceAccess::Read }, { "dst", ResourceAccess::Write } },
            { "ne0", "ne1", "ne2", "ne3", "dim", "a_ne_dim", "a_nb0", "a_nb1", "a_nb2", "a_nb3", "b_nb0", "b_nb1", "b_nb2",
              "b_nb3", "vec4" },
            { "element_count", "vec4" },
            launch_hip_concat,
        });
        // below common.concat_dim0_f32 (0)
        registry.add({ "hip.concat_f32", GGML_OP_CONCAT, DispatchMatchKind::SingleOp, -10, DispatchSource::Common,
                       match_hip_concat });
    }
    if (hip_code_object_embedded("hip_ssm_conv_f32")) {
        register_checked_hip_kernel({
            "hip_ssm_conv_f32",
            "hip_ssm_conv_f32",
            { { "x", ResourceAccess::Read }, { "w", ResourceAccess::Read }, { "out", ResourceAccess::Write } },
            { "channels", "tokens", "d_conv", "x_nb1", "x_nb2" },
            { "channels", "tokens", "sequences" },
            launch_hip_ssm_conv,
        });
        // below llm.ssm_conv.generic_f32 (50)
        registry.add({ "hip.ssm_conv_f32", GGML_OP_SSM_CONV, DispatchMatchKind::SingleOp, 40, DispatchSource::Common,
                       match_hip_ssm_conv });
    }
}

}  // namespace ggml::hrx
