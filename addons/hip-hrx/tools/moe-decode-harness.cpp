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

// Standalone check + timing of moe_decode_mmid.hip on real GGUF expert tensors (dumped by
// moe_decode_dump.py). Loads the raw code object with the HIP module API (test tool only; the
// backend dispatches the same code object through HRX).
//
// usage: moe-decode-harness <code object> <kernel> <dump prefix> [<up dump prefix> | -] route_count
//                           input_rows lanes_per_row_log2 rows_per_lane_group(R of the kernel) [iters]
// Correctness: experts 0..n_ref-1 against (a) the gguf-py dequantized weights times the q8 round
// trip of x (same activation quantization as the kernel; checks layout) and (b) times f32 x.
// Timing: every launch takes a different random expert set, so the weights stream from DRAM.
#include <hip/hip_runtime.h>
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

struct Dump {
    std::string type; uint32_t k = 0, rows = 0, experts = 0, n_ref = 0;
    std::vector<uint8_t> raw; std::vector<float> ref;
};

static Dump load(const std::string & p) {
    Dump d;
    std::ifstream t(p + ".txt"); t >> d.type >> d.k >> d.rows >> d.experts >> d.n_ref;
    std::ifstream r(p + ".raw", std::ios::binary | std::ios::ate); size_t n = r.tellg(); r.seekg(0);
    d.raw.resize(n); r.read((char *) d.raw.data(), n);
    std::ifstream f(p + ".ref", std::ios::binary);
    d.ref.resize((size_t) d.n_ref * d.rows * d.k); f.read((char *) d.ref.data(), d.ref.size() * 4);
    return d;
}

// same activation quantization as the kernel: per 32 values d = amax / 127, q = round(x / d)
static std::vector<float> q8_round_trip(const float * x, uint32_t k) {
    std::vector<float> y(k);
    for (uint32_t b = 0; b < k / 32; ++b) {
        float a = 0; for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(x[b * 32 + i]));
        float d = a / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int i = 0; i < 32; ++i) y[b * 32 + i] = d * std::round(x[b * 32 + i] * id);
    }
    return y;
}

int main(int argc, char ** argv) {
    if (argc < 9) { fprintf(stderr, "usage: see source\n"); return 2; }
    const std::string co = argv[1], kname = argv[2];
    Dump g = load(argv[3]);
    const bool swiglu = std::string(argv[4]) != "-";
    Dump up; if (swiglu) up = load(argv[4]);
    const uint32_t route_count = atoi(argv[5]), input_rows = atoi(argv[6]), lpr_log2 = atoi(argv[7]), R = atoi(argv[8]);
    const int iters = argc > 9 ? atoi(argv[9]) : 400;
    const uint32_t k = g.k, n = g.rows, E = g.experts;
    if (route_count > g.n_ref) { fprintf(stderr, "route_count > n_ref\n"); return 2; }

    hipModule_t mod; hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, co.c_str()));
    CHECK(hipModuleGetFunction(&fn, mod, ::ggml::hrx::addon_kernel_id(kname.c_str())));

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x((size_t) input_rows * k);
    for (auto & v : x) v = nd(rng);
    for (size_t i = 0; i < x.size(); i += 97) x[i] *= 8.0f;  // some outliers

    uint8_t *dw, *dwu = nullptr; float *dx, *dy; int32_t * dids;
    CHECK(hipMalloc(&dw, g.raw.size())); CHECK(hipMemcpy(dw, g.raw.data(), g.raw.size(), hipMemcpyHostToDevice));
    if (swiglu) { CHECK(hipMalloc(&dwu, up.raw.size())); CHECK(hipMemcpy(dwu, up.raw.data(), up.raw.size(), hipMemcpyHostToDevice)); }
    CHECK(hipMalloc(&dx, x.size() * 4)); CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dy, (size_t) route_count * n * 4));
    const int nsets = 256;
    std::vector<int32_t> ids((size_t) nsets * route_count);
    for (uint32_t r = 0; r < route_count; ++r) ids[r] = (int32_t) (g.n_ref - 1 - r);  // set 0: reference experts
    for (int s = 1; s < nsets; ++s) {
        std::vector<int32_t> p(E); for (uint32_t i = 0; i < E; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (uint32_t r = 0; r < route_count; ++r) ids[(size_t) s * route_count + r] = p[r];
    }
    CHECK(hipMalloc(&dids, ids.size() * 4)); CHECK(hipMemcpy(dids, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));

    const uint32_t groups = 32u >> lpr_log2, rows_per_wg = 4 * groups * R;
    const uint32_t grid_x = (n + rows_per_wg - 1) / rows_per_wg;
    uint32_t one = 1;
    auto launch = [&](int set) {
        int32_t * idp = dids + (size_t) set * route_count;
        uint32_t stride = route_count;
        void * args_sw[] = { &dw, &dwu, &dx, &idp, &dy, (void *) &k, (void *) &n, (void *) &E, (void *) &route_count,
                             &stride, (void *) &input_rows, (void *) &lpr_log2 };
        void * args_mm[] = { &dw, &dx, &idp, &dy, (void *) &k, (void *) &n, (void *) &E, (void *) &route_count,
                             &stride, (void *) &input_rows, (void *) &lpr_log2 };
        void ** args = swiglu ? args_sw : args_mm;
        CHECK(hipModuleLaunchKernel(fn, grid_x, route_count, one, 128, 1, 1, 0, nullptr, args, nullptr));
    };

    // correctness (repeat 3x: identical output each time)
    std::vector<float> y((size_t) route_count * n), y0;
    bool repeat_ok = true;
    for (int rep = 0; rep < 3; ++rep) {
        CHECK(hipMemset(dy, 0xFF, y.size() * 4));
        launch(0); CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
        if (rep == 0) y0 = y; else repeat_ok &= memcmp(y.data(), y0.data(), y.size() * 4) == 0;
    }
    double max_ref = 0, err_q = 0, err_f = 0, ss_ref = 0, ss_q = 0, ss_f = 0; int bad = 0;
    for (uint32_t r = 0; r < route_count; ++r) {
        const uint32_t e = ids[r];
        const float * xr = x.data() + (size_t) (input_rows == 1 ? 0 : r) * k;
        std::vector<float> xq = q8_round_trip(xr, k);
        for (uint32_t i = 0; i < n; ++i) {
            auto dot = [&](const Dump & d, const float * v) { double s = 0; const float * wr = d.ref.data() + ((size_t) e * n + i) * k; for (uint32_t j = 0; j < k; ++j) s += (double) wr[j] * v[j]; return s; };
            double rq = dot(g, xq.data()), rf = dot(g, xr);
            if (swiglu) { double uq = dot(up, xq.data()), uf = dot(up, xr); rq = rq / (1 + std::exp(-rq)) * uq; rf = rf / (1 + std::exp(-rf)) * uf; }
            const double v = y[(size_t) r * n + i];
            if (!std::isfinite(v)) ++bad;
            max_ref = std::max(max_ref, std::fabs(rf));
            err_q = std::max(err_q, std::fabs(v - rq)); err_f = std::max(err_f, std::fabs(v - rf));
            ss_ref += rf * rf; ss_q += (v - rq) * (v - rq); ss_f += (v - rf) * (v - rf);
        }
    }
    printf("%s %s k=%u n=%u E=%u routes=%u in_rows=%u lpr=%u R=%u | nonfinite=%d repeat_identical=%d | "
           "vs q8-x ref: max %.2e rel_rms %.2e | vs f32-x ref: max %.2e rel_rms %.2e (max|ref| %.3g)\n",
           kname.c_str(), g.type.c_str(), k, n, E, route_count, input_rows, 1u << lpr_log2, R, bad, (int) repeat_ok,
           err_q / max_ref, std::sqrt(ss_q / ss_ref), err_f / max_ref, std::sqrt(ss_f / ss_ref), max_ref);

    // timing
    hipEvent_t t0, t1; CHECK(hipEventCreate(&t0)); CHECK(hipEventCreate(&t1));
    for (int i = 0; i < 20; ++i) launch(1 + i % (nsets - 1));
    CHECK(hipEventRecord(t0));
    for (int i = 0; i < iters; ++i) launch(1 + i % (nsets - 1));
    CHECK(hipEventRecord(t1)); CHECK(hipEventSynchronize(t1));
    float ms; CHECK(hipEventElapsedTime(&ms, t0, t1));
    const double us = ms * 1e3 / iters;
    const double bytes = (double) route_count * (g.raw.size() / E) * (swiglu ? 2 : 1);
    printf("TIME %s: %.1f us/launch, %.1f MB weights, %.0f GB/s\n", kname.c_str(), us, bytes / 1e6, bytes / us / 1e3);
    return 0;
}
