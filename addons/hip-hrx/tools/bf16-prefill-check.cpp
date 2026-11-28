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

// bf16-prefill-check: BF16-weight prompt matmuls through the HRX0 backend against the CPU backend, on the graph shapes
// hip.bf16_prefill admits (dispatch-hip-bf16-prefill.cpp): MUL_MAT, MUL_MAT + bias ADD + residual ADD, and the
// gate/up pair + SWIGLU followed by the down MUL_MAT. Each HRX graph runs 3 times (outputs must repeat byte for byte);
// the result is the NMSE against the CPU. Which kernel ran is whatever the dispatcher picks: run one case per process
// with GGML_HRX_LOG_DISPATCH=1 to see it (hip.bf16_prefill.* with GGML_HRX_HIP_BF16_PREFILL=1).
//
//   ggml-hrx-bf16-prefill-check [case]     no case: list the cases; "all": every case in this process
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

struct Case {
    std::string name;
    bool        swiglu;
    int64_t     K, N, T;   // swiglu: N = ffn width, the down projection maps back to K
    bool        bias_residual;
    float       act_scale, weight_scale;
};

std::vector<Case> cases() {
    return {
        { "mm.k1536.n1536.t32", false, 1536, 1536, 32, false, 1.0f, 0.02f },
        { "mm.k1536.n1536.t77", false, 1536, 1536, 77, false, 1.0f, 0.02f },
        { "mm.k1536.n1000.t333", false, 1536, 1000, 333, false, 1.0f, 0.02f },
        { "mm.k2560.n2560.t512", false, 2560, 2560, 512, false, 1.0f, 0.02f },
        { "mm.k2560.n2560.t2048", false, 2560, 2560, 2048, false, 1.0f, 0.02f },
        { "mm_bias_residual.k1536.n1536.t512", false, 1536, 1536, 512, true, 1.0f, 0.02f },
        { "swiglu_down.k1536.f8960.t64", true, 1536, 8960, 64, false, 1.0f, 0.02f },
        { "swiglu_down.k1536.f8960.t512", true, 1536, 8960, 512, false, 1.0f, 0.02f },
        { "mm.large_activation.9.1e4.t512", false, 4096, 2048, 512, false, 9.1e4f, 0.02f },
        { "swiglu_down.large_activation.640.t512", true, 1024, 4096, 512, false, 640.0f, 0.02f },
        // weights around 1e-5: below f16's normal range (6.1e-5), exact in bf16
        { "mm.small_weights.1e-5.t512", false, 2048, 2048, 512, false, 1.0f, 1e-5f },
    };
}

uint16_t to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) {
        return (uint16_t) ((u >> 16) | 64u);
    }
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}

struct Data {
    std::vector<uint16_t> w, wu, wd;
    std::vector<float>    x, bias, res;
};

Data make_data(const Case & c) {
    std::mt19937                    rng(7 + (uint32_t) c.K + (uint32_t) c.N + (uint32_t) c.T);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Data                            d;
    d.w.resize((size_t) c.K * c.N);
    for (auto & v : d.w) v = to_bf16(nd(rng) * c.weight_scale);
    if (c.swiglu) {
        d.wu.resize((size_t) c.K * c.N);
        d.wd.resize((size_t) c.N * c.K);
        for (auto & v : d.wu) v = to_bf16(nd(rng) * c.weight_scale);
        for (auto & v : d.wd) v = to_bf16(nd(rng) * c.weight_scale);
    }
    d.x.resize((size_t) c.K * c.T);
    for (auto & v : d.x) v = nd(rng) * c.act_scale;
    if (c.bias_residual) {
        d.bias.resize((size_t) c.N);
        d.res.resize((size_t) c.N * c.T);
        for (auto & v : d.bias) v = nd(rng);
        for (auto & v : d.res) v = nd(rng);
    }
    return d;
}

// builds the case graph on `backend`, runs it `reps` times, returns the output of the last run (empty on failure)
std::vector<float> run(ggml_backend_t backend, const Case & c, const Data & d, int reps, bool & repeat_ok) {
    ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx    = ggml_init(params);
    ggml_tensor *    w      = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.K, c.N);
    ggml_tensor *    x      = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.K, c.T);
    ggml_tensor *    wu = nullptr, *wd = nullptr, *bias = nullptr, *res = nullptr, *out = nullptr;
    if (c.swiglu) {
        wu              = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.K, c.N);
        wd              = ggml_new_tensor_2d(ctx, GGML_TYPE_BF16, c.N, c.K);
        ggml_tensor * h = ggml_swiglu_split(ctx, ggml_mul_mat(ctx, w, x), ggml_mul_mat(ctx, wu, x));
        out             = ggml_mul_mat(ctx, wd, h);
    } else {
        out = ggml_mul_mat(ctx, w, x);
        if (c.bias_residual) {
            bias = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, c.N);
            res  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, c.N, c.T);
            out  = ggml_add(ctx, ggml_add(ctx, out, bias), res);
        }
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    std::vector<float>    result;
    if (buf == nullptr) {
        ggml_free(ctx);
        return result;
    }
    ggml_backend_tensor_set(w, d.w.data(), 0, d.w.size() * 2);
    ggml_backend_tensor_set(x, d.x.data(), 0, d.x.size() * 4);
    if (wu) ggml_backend_tensor_set(wu, d.wu.data(), 0, d.wu.size() * 2);
    if (wd) ggml_backend_tensor_set(wd, d.wd.data(), 0, d.wd.size() * 2);
    if (bias) ggml_backend_tensor_set(bias, d.bias.data(), 0, d.bias.size() * 4);
    if (res) ggml_backend_tensor_set(res, d.res.data(), 0, d.res.size() * 4);
    repeat_ok = true;
    std::vector<float> prev;
    for (int r = 0; r < reps; ++r) {
        if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
            result.clear();
            break;
        }
        result.resize((size_t) ggml_nelements(out));
        ggml_backend_tensor_get(out, result.data(), 0, result.size() * 4);
        if (r > 0 && std::memcmp(prev.data(), result.data(), result.size() * 4) != 0) {
            repeat_ok = false;
        }
        prev = result;
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return result;
}

bool check(ggml_backend_t hrx, ggml_backend_t cpu, const Case & c) {
    const Data         d = make_data(c);
    bool               rep_hrx = true, rep_cpu = true;
    std::vector<float> a = run(hrx, c, d, 3, rep_hrx);
    std::vector<float> b = run(cpu, c, d, 1, rep_cpu);
    if (a.empty() || a.size() != b.size()) {
        std::printf("%-40s FAIL (HRX compute failed)\n", c.name.c_str());
        return false;
    }
    double num = 0, den = 0, max_abs = 0;
    size_t nonfinite = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i])) {
            ++nonfinite;
            continue;
        }
        const double e = (double) a[i] - b[i];
        num += e * e;
        den += (double) b[i] * b[i];
        max_abs = std::max(max_abs, std::fabs(e));
    }
    const double nmse = den > 0 ? num / den : num;
    const bool   ok   = nonfinite == 0 && rep_hrx && nmse < 5e-4;
    std::printf("%-40s %s nmse=%.3e max_abs=%.3e nonfinite=%zu repeat=%s\n", c.name.c_str(), ok ? "OK" : "FAIL", nmse,
                max_abs, nonfinite, rep_hrx ? "identical" : "DIFFERS");
    return ok;
}

}  // namespace

int main(int argc, char ** argv) {
    const std::vector<Case> all = cases();
    if (argc < 2) {
        for (const Case & c : all) std::printf("%s\n", c.name.c_str());
        return 0;
    }
    ggml_backend_dev_t dev = ggml_backend_dev_by_name("HRX0");
    if (dev == nullptr) {
        std::fprintf(stderr, "no HRX0 device\n");
        return 2;
    }
    ggml_backend_t hrx = ggml_backend_dev_init(dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    int            bad = 0, ran = 0;
    for (const Case & c : all) {
        if (std::string(argv[1]) == "all" || c.name == argv[1]) {
            bad += check(hrx, cpu, c) ? 0 : 1;
            ++ran;
        }
    }
    ggml_backend_free(hrx);
    ggml_backend_free(cpu);
    if (ran == 0) {
        std::fprintf(stderr, "no case %s\n", argv[1]);
        return 2;
    }
    return bad ? 1 : 0;
}
