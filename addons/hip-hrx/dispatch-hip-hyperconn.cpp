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

// Hyper-connection stream ops on HRX (kernels/hrx_hyperconn.hip):
//   hip.hc_pre_gated      GGML_OP_DSV4_HC_PRE with the gated flag (SingleOp)
//   hip.hc_post           GGML_OP_DSV4_HC_POST without comb (SingleOp)
//   hip.hc_post_inject    SCALE(a) -> sigmoid -> SCALE(b) -> DSV4_HC_POST.post, rooted at the first SCALE
//                         (the graph orders that chain after the block output, so every input exists)
// With these, llama.cpp's qwen4exp graph keeps its fused hyper-connection nodes on HRX instead of
// ~10 elementwise nodes per mix/combine. GGML_HRX_HIP_HYPERCONN=0 turns them off.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "hip-hrx-addon.h"
#include "hip/hip-capabilities.h"
#include "hip/hip-kernel-registry.h"

#include "ggml-impl.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

namespace ggml::hrx {
namespace {

constexpr int64_t kThreads = 256;

bool enabled() {
    static const bool on = [] {
        const char * e = std::getenv("GGML_HRX_HIP_HYPERCONN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    return on;
}

int64_t bits_of(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    return static_cast<int64_t>(u);
}

// f32, element 0 contiguous, strides in floats that fit u32
bool f32_rows(const Value & v) {
    if (v.type != GGML_TYPE_F32 || v.nb[0] != sizeof(float) || v.storage_offset % sizeof(float) != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.nb[i] % sizeof(float) != 0 || v.nb[i] / sizeof(float) > 0xFFFFFFFFu) {
            return false;
        }
    }
    return true;
}

uint32_t s(const Value & v, int i) {
    return static_cast<uint32_t>(v.nb[i] / sizeof(float));
}

bool launch_hc(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_embd");
    const auto t = parameters.find("n_tokens");
    if (n == parameters.end() || t == parameters.end() || n->second <= 0 || t->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kThreads - 1) / kThreads),
                                 static_cast<uint32_t>(t->second), 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

bool match_hc_pre_gated(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!enabled() || node == nullptr || node->op != GGML_OP_DSV4_HC_PRE || node->inputs.size() != 2) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * g   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (x == nullptr || g == nullptr || out == nullptr || out->tensor == nullptr || !f32_rows(*x) || !f32_rows(*g) ||
        !f32_rows(*out)) {
        return false;
    }
    const float scale = ggml_get_op_params_f32(out->tensor, 0);
    const bool  gated = ggml_get_op_params_i32(out->tensor, 1) != 0;
    const int64_t n_embd = x->ne[0], hc = x->ne[1], nt = x->ne[2];
    if (!gated || !std::isfinite(scale) || x->ne[3] != 1 || g->ne[0] != n_embd || g->ne[1] != hc ||
        g->ne[2] != nt || g->ne[3] != 1 || out->ne[0] != n_embd || out->ne[1] != nt || out->ne[2] != 1 ||
        out->ne[3] != 1 || hc < 1 || hc > 64 || nt > 65535) {
        return false;
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_hc_pre_gated"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_embd", n_embd);
    p.emplace("hc", hc);
    p.emplace("x_s1", s(*x, 1));
    p.emplace("x_s2", s(*x, 2));
    p.emplace("g_s1", s(*g, 1));
    p.emplace("g_s2", s(*g, 2));
    p.emplace("out_s1", s(*out, 1));
    p.emplace("scale_bits", bits_of(scale));
    p.emplace("n_tokens", nt);
    for (const Value * b : { x, g, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

struct PostShape {
    const Value * x = nullptr, * residual = nullptr, * post = nullptr, * out = nullptr;
    int64_t       n_embd = 0, hc = 0, nt = 0;
};

bool admit_post(const Graph & graph, const GraphNode * node, PostShape & ps) {
    if (node == nullptr || node->op != GGML_OP_DSV4_HC_POST || node->inputs.size() != 3) {
        return false;  // comb present (4 inputs) is not handled
    }
    ps.x        = graph.values().find(node->inputs[0]);
    ps.residual = graph.values().find(node->inputs[1]);
    ps.post     = graph.values().find(node->inputs[2]);
    ps.out      = graph.values().find(node->output);
    if (ps.x == nullptr || ps.residual == nullptr || ps.post == nullptr || ps.out == nullptr || !f32_rows(*ps.x) ||
        !f32_rows(*ps.residual) || !f32_rows(*ps.post) || !f32_rows(*ps.out)) {
        return false;
    }
    ps.n_embd = ps.x->ne[0];
    ps.nt     = ps.x->ne[1];
    ps.hc     = ps.residual->ne[1];
    return ps.x->ne[2] == 1 && ps.x->ne[3] == 1 && ps.residual->ne[0] == ps.n_embd && ps.residual->ne[2] == ps.nt &&
           ps.post->ne[0] == ps.hc && ps.post->ne[1] == ps.nt && ps.out->ne[0] == ps.n_embd &&
           ps.out->ne[1] == ps.hc && ps.out->ne[2] == ps.nt && ps.hc >= 1 && ps.hc <= 64 && ps.nt <= 65535 &&
           ps.out->storage_root != ps.x->storage_root && ps.out->storage_root != ps.post->storage_root;
}

void post_parameters(Dispatch & dispatch, const PostShape & ps, const Value & post) {
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_embd", ps.n_embd);
    p.emplace("hc", ps.hc);
    p.emplace("x_s1", s(*ps.x, 1));
    p.emplace("r_s1", s(*ps.residual, 1));
    p.emplace("r_s2", s(*ps.residual, 2));
    p.emplace("p_s1", s(post, 1));
    p.emplace("out_s1", s(*ps.out, 1));
    p.emplace("out_s2", s(*ps.out, 2));
    p.emplace("n_tokens", ps.nt);
}

bool match_hc_post(const DispatchMatchContext & context, DispatchMatch & match) {
    PostShape ps;
    if (!enabled() || !admit_post(context.graph, context.root_node, ps)) {
        return false;
    }
    // in place on the residual (same storage) is fine element-wise: each element is read then written once
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_hc_post"));
    post_parameters(dispatch, ps, *ps.post);
    for (const Value * b : { ps.x, ps.residual, ps.post, ps.out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

const GraphNode * only_consumer(const Graph & graph, ValueId v) {
    const std::vector<const GraphNode *> & c = graph.index().consumers(v);
    return c.size() == 1 ? c.front() : nullptr;
}

bool plain_scale(const GraphNode & n, float & s) {
    const ScaleParams * p = op_params_as<ScaleParams>(n.params);
    if (n.op != GGML_OP_SCALE || n.inputs.size() != 1 || p == nullptr || p->bias != 0.0f || !std::isfinite(p->scale)) {
        return false;
    }
    s = p->scale;
    return true;
}

bool match_hc_post_inject(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph &     graph = context.graph;
    const GraphNode * sc1   = context.root_node;
    float             a = 0.0f, b = 0.0f;
    if (!enabled() || sc1 == nullptr || !graph.has_index() || !plain_scale(*sc1, a)) {
        return false;
    }
    const GraphNode * sig = only_consumer(graph, sc1->output);
    const UnaryParams * up = sig ? op_params_as<UnaryParams>(sig->params) : nullptr;
    if (sig == nullptr || up == nullptr || up->op != UnaryKind::Sigmoid || sig->inputs.size() != 1) {
        return false;
    }
    const GraphNode * sc2 = only_consumer(graph, sig->output);
    if (sc2 == nullptr || !plain_scale(*sc2, b)) {
        return false;
    }
    const GraphNode * post_node = only_consumer(graph, sc2->output);
    PostShape         ps;
    if (post_node == nullptr || !admit_post(graph, post_node, ps) || post_node->inputs[2] != sc2->output) {
        return false;
    }
    const Value * inject = graph.values().find(sc1->inputs[0]);
    if (inject == nullptr || !f32_rows(*inject) || inject->ne != ps.post->ne ||
        ps.out->storage_root == inject->storage_root) {
        return false;
    }
    // x and residual must exist when the dispatch runs at the first SCALE's position
    for (ValueId v : { post_node->inputs[0], post_node->inputs[1] }) {
        const GraphNode * producer = graph.index().producer(v);
        size_t            idx      = 0;
        if (producer != nullptr && (!graph.index().node_index(producer, idx) || idx >= context.root_index)) {
            return false;
        }
    }
    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_hc_post_inject"));
    post_parameters(dispatch, ps, *inject);
    dispatch.kernel.integer_parameters.emplace("post_scale_bits", bits_of(a));
    dispatch.kernel.integer_parameters.emplace("post_mul_bits", bits_of(b));
    for (const Value * v : { ps.x, ps.residual, inject, ps.out }) {
        dispatch.bindings.push_back({ v->id, 0, v->byte_count });
    }
    for (const GraphNode * n : { sc1, sig, sc2, post_node }) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, n, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

}  // namespace

// GGML_OP_DSV4_HC_COMB (DeepSeek V4.1): one thread per token, 4x4 sinkhorn (op_params: f32 eps, i32 n_iter).
bool launch_hc_comb(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto t = parameters.find("n_tokens");
    if (t == parameters.end() || t->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((t->second + kThreads - 1) / kThreads), 1, 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

bool match_hc_comb(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!enabled() || node == nullptr || node->op != GGML_OP_DSV4_HC_COMB || node->inputs.size() != 3) {
        return false;
    }
    const Value * mixes = context.graph.values().find(node->inputs[0]);
    const Value * scale = context.graph.values().find(node->inputs[1]);
    const Value * base  = context.graph.values().find(node->inputs[2]);
    const Value * out   = context.graph.values().find(node->output);
    if (mixes == nullptr || scale == nullptr || base == nullptr || out == nullptr || out->tensor == nullptr ||
            !f32_rows(*mixes) || !f32_rows(*out) || scale->type != GGML_TYPE_F32 || base->type != GGML_TYPE_F32) {
        return false;
    }
    constexpr int64_t hc     = 4;
    const float       eps    = ggml_get_op_params_f32(out->tensor, 0);
    const int32_t     n_iter = ggml_get_op_params_i32(out->tensor, 1);
    if (!(eps > 0.0f) || n_iter <= 0 || n_iter > 64) {
        return false;
    }
    const int64_t nt = mixes->ne[1];
    if (mixes->ne[0] != (2 + hc)*hc || mixes->ne[2] != 1 || mixes->ne[3] != 1 || scale->ne[0] < 3 ||
            base->ne[0] != (2 + hc)*hc) {
        return false;
    }
    if (out->ne[0] != hc || out->ne[1] != hc || out->ne[2] != nt || out->ne[3] != 1 ||
            out->nb[0] != sizeof(float) || out->nb[1] != hc*sizeof(float) || out->nb[2] != hc*hc*sizeof(float) ||
            nt == 0 || nt > 65535) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_hc_comb"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_tokens", nt);
    p.emplace("mix_s1", s(*mixes, 1));
    p.emplace("n_iter", static_cast<int64_t>(n_iter));
    p.emplace("eps_bits", bits_of(eps));
    for (const Value * b : { mixes, scale, base, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// GGML_OP_DSV4_HC_PRE, non-gated form (DeepSeek V4.1): out[i,t] = scale * sum_h x[i,h,t]*w[h,t], w = [hc, nt].
bool launch_hc_pre_w(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    const auto n = parameters.find("n_embd");
    const auto t = parameters.find("n_tokens");
    if (n == parameters.end() || t == parameters.end() || n->second <= 0 || t->second <= 0) {
        return false;
    }
    geometry.workgroup_count = { static_cast<uint32_t>((n->second + kThreads - 1) / kThreads),
                                 static_cast<uint32_t>(t->second), 1 };
    geometry.workgroup_size  = { static_cast<uint32_t>(kThreads), 1, 1 };
    return true;
}

bool match_hc_pre_w(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!enabled() || node == nullptr || node->op != GGML_OP_DSV4_HC_PRE || node->inputs.size() != 2) {
        return false;
    }
    const Value * x   = context.graph.values().find(node->inputs[0]);
    const Value * w   = context.graph.values().find(node->inputs[1]);
    const Value * out = context.graph.values().find(node->output);
    if (x == nullptr || w == nullptr || out == nullptr || out->tensor == nullptr || !f32_rows(*x) || !f32_rows(*w) ||
            !f32_rows(*out)) {
        return false;
    }
    const float scale = ggml_get_op_params_f32(out->tensor, 0);
    const bool  gated = ggml_get_op_params_i32(out->tensor, 1) != 0;
    if (gated || !std::isfinite(scale)) {
        return false;   // the gated form is hip.hc_pre_gated
    }
    const int64_t hc = x->ne[1], nt = x->ne[2];
    if (hc < 1 || hc > 64 || nt == 0 || nt > 65535 || x->ne[3] != 1 || w->ne[0] != hc || w->ne[1] != nt ||
            w->ne[2] != 1 || w->ne[3] != 1 || out->ne[0] != x->ne[0] || out->ne[1] != nt || out->ne[2] != 1 ||
            out->ne[3] != 1) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_hc_pre_w"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_embd", x->ne[0]);
    p.emplace("hc", hc);
    p.emplace("x_s1", s(*x, 1));
    p.emplace("x_s2", s(*x, 2));
    p.emplace("w_s1", s(*w, 1));
    p.emplace("out_s1", s(*out, 1));
    p.emplace("scale_bits", bits_of(scale));
    p.emplace("n_tokens", nt);
    for (const Value * b : { x, w, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool launch_hc_post_comb(const std::map<std::string, int64_t> & parameters, HipLaunchGeometry & geometry) {
    return launch_hc_pre_w(parameters, geometry);   // same grid: n_embd x n_tokens
}

bool match_hc_post_comb(const DispatchMatchContext & context, DispatchMatch & match) {
    const GraphNode * node = context.root_node;
    if (!enabled() || node == nullptr || node->op != GGML_OP_DSV4_HC_POST || node->inputs.size() != 4) {
        return false;   // 3 inputs = the no-comb form, served by hip.hc_post
    }
    const Value * x    = context.graph.values().find(node->inputs[0]);
    const Value * res  = context.graph.values().find(node->inputs[1]);
    const Value * post = context.graph.values().find(node->inputs[2]);
    const Value * comb = context.graph.values().find(node->inputs[3]);
    const Value * out  = context.graph.values().find(node->output);
    if (x == nullptr || res == nullptr || post == nullptr || comb == nullptr || out == nullptr || !f32_rows(*x) ||
            !f32_rows(*res) || !f32_rows(*post) || !f32_rows(*comb) || !f32_rows(*out)) {
        return false;
    }
    const int64_t hc = res->ne[1], nt = res->ne[2];
    if (hc != 4 || nt == 0 || nt > 65535 || res->ne[3] != 1 || x->ne[0] != res->ne[0] || x->ne[1] != nt ||
            x->ne[2] != 1 || comb->ne[0] != hc || comb->ne[1] != hc || comb->ne[2] != nt || comb->ne[3] != 1 ||
            post->ne[0] != hc || post->ne[1] != nt || out->ne[0] != res->ne[0] || out->ne[1] != hc ||
            out->ne[2] != nt || out->ne[3] != 1) {
        return false;
    }

    Dispatch dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref("hrx_hc_post_comb"));
    auto & p = dispatch.kernel.integer_parameters;
    p.emplace("n_embd", res->ne[0]);
    p.emplace("hc", hc);
    p.emplace("x_s1", s(*x, 1));
    p.emplace("r_s1", s(*res, 1));
    p.emplace("r_s2", s(*res, 2));
    p.emplace("p_s1", s(*post, 1));
    p.emplace("c_s1", s(*comb, 1));
    p.emplace("c_s2", s(*comb, 2));
    p.emplace("out_s1", s(*out, 1));
    p.emplace("out_s2", s(*out, 2));
    p.emplace("n_tokens", nt);
    for (const Value * b : { x, res, post, comb, out }) {
        dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    }
    match.covered_nodes.push_back(context.root_index);
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

void register_hip_hyperconn_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded("hrx_hyperconn")) {
        return;
    }
    // ggml-hrx's supports_op does not list the hyper-connection ops itself (hip/hip-capabilities.h)
    hip_declare_eager_op(GGML_OP_DSV4_HC_PRE);
    hip_declare_eager_op(GGML_OP_DSV4_HC_POST);
    // V4.1 comb: ggml-hrx does not list it either (hip/hip-capabilities.h)
    hip_declare_eager_op(GGML_OP_DSV4_HC_COMB);
    static const std::vector<const char *> kWorkload = { "n_embd", "n_tokens" };
    register_checked_hip_kernel({ "hrx_hc_pre_gated",
                          "hrx_hyperconn",
                          { { "x", ResourceAccess::Read }, { "gate", ResourceAccess::Read }, { "output", ResourceAccess::Write } },
                          { "n_embd", "hc", "x_s1", "x_s2", "g_s1", "g_s2", "out_s1", "scale_bits" },
                          kWorkload,
                          launch_hc });
    const std::vector<const char *> post_launch = { "n_embd", "hc", "x_s1", "r_s1", "r_s2", "p_s1", "out_s1", "out_s2" };
    register_checked_hip_kernel({ "hrx_hc_post",
                          "hrx_hyperconn",
                          { { "x", ResourceAccess::Read },
                            { "residual", ResourceAccess::Read },
                            { "post", ResourceAccess::Read },
                            { "output", ResourceAccess::Write } },
                          post_launch,
                          kWorkload,
                          launch_hc });
    std::vector<const char *> inject_launch = post_launch;
    inject_launch.push_back("post_scale_bits");
    inject_launch.push_back("post_mul_bits");
    register_checked_hip_kernel({ "hrx_hc_post_inject",
                          "hrx_hyperconn",
                          { { "x", ResourceAccess::Read },
                            { "residual", ResourceAccess::Read },
                            { "inject", ResourceAccess::Read },
                            { "output", ResourceAccess::Write } },
                          inject_launch,
                          kWorkload,
                          launch_hc });
    registry.add({ "hip.hc_post_inject", GGML_OP_SCALE, DispatchMatchKind::Fused, 400, DispatchSource::Common,
                   match_hc_post_inject });
    registry.add({ "hip.hc_pre_gated", GGML_OP_DSV4_HC_PRE, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_hc_pre_gated });
    registry.add({ "hip.hc_post", GGML_OP_DSV4_HC_POST, DispatchMatchKind::SingleOp, 100, DispatchSource::Common,
                   match_hc_post });

    // DeepSeek V4.1 sinkhorn comb: one thread per token, 4x4 matrix, mixes/scale/base -> [4,4,n_tokens]
    if (hip_code_object_embedded("hrx_hyperconn")) {
        register_checked_hip_kernel({ "hrx_hc_comb",
                              "hrx_hyperconn",
                              { { "mixes", ResourceAccess::Read },
                                { "scale", ResourceAccess::Read },
                                { "base",  ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "n_tokens", "mix_s1", "n_iter", "eps_bits" },
                              kWorkload,
                              launch_hc_comb });
        registry.add({ "hip.hc_comb", GGML_OP_DSV4_HC_COMB, DispatchMatchKind::SingleOp, 100,
                       DispatchSource::Common, match_hc_comb });

        // V4.1 forms of pre/post: non-gated pre-mix, post with comb
        register_checked_hip_kernel({ "hrx_hc_pre_w",
                              "hrx_hyperconn",
                              { { "x", ResourceAccess::Read }, { "w", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "n_embd", "hc", "x_s1", "x_s2", "w_s1", "out_s1", "scale_bits" },
                              kWorkload,
                              launch_hc_pre_w });
        registry.add({ "hip.hc_pre_w", GGML_OP_DSV4_HC_PRE, DispatchMatchKind::SingleOp, 100,
                       DispatchSource::Common, match_hc_pre_w });

        register_checked_hip_kernel({ "hrx_hc_post_comb",
                              "hrx_hyperconn",
                              { { "x", ResourceAccess::Read }, { "residual", ResourceAccess::Read },
                                { "post", ResourceAccess::Read }, { "comb", ResourceAccess::Read },
                                { "output", ResourceAccess::Write } },
                              { "n_embd", "hc", "x_s1", "r_s1", "r_s2", "p_s1", "c_s1", "c_s2",
                                "out_s1", "out_s2" },
                              kWorkload,
                              launch_hc_post_comb });
        registry.add({ "hip.hc_post_comb", GGML_OP_DSV4_HC_POST, DispatchMatchKind::SingleOp, 100,
                       DispatchSource::Common, match_hc_post_comb });
    }
}

}  // namespace ggml::hrx
