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

// Standalone check + timing of hrx_gemv_small.hip (f32 and Q8_0 weights) against a CPU reference.
// Loads the raw code object with the HIP module API (test tool only; the backend dispatches the
// same code object through HRX).
// usage: gemv-harness <code object> <f32|q8_0> K N T group_log2 [iters] [copies]
#include <hip/hip_runtime.h>
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <algorithm>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

static uint16_t f2h(float f) { _Float16 h = (_Float16) f; uint16_t u; memcpy(&u, &h, 2); return u; }
static float h2f(uint16_t u) { _Float16 h; memcpy(&h, &u, 2); return (float) h; }

int main(int argc, char ** argv) {
    if (argc < 7) { fprintf(stderr, "usage: see source\n"); return 2; }
    const std::string co = argv[1], fmt = argv[2];
    uint32_t k = atoi(argv[3]), n = atoi(argv[4]), t = atoi(argv[5]), g = atoi(argv[6]);
    const int iters = argc > 7 ? atoi(argv[7]) : 400;
    const int copies = argc > 8 ? atoi(argv[8]) : 64;  // distinct weight copies, so timing streams from DRAM
    const size_t spacing_mb = argc > 9 ? atoi(argv[9]) : 0;  // place copies this far apart (TLB-cold reads)
    const bool q8 = fmt == "q8_0";
    std::mt19937 rng(7); std::normal_distribution<float> nd(0, 1);
    std::vector<float> wf((size_t) n * k), x((size_t) t * k);
    for (auto & v : wf) v = nd(rng) * 0.05f;
    for (auto & v : x) v = nd(rng);
    std::vector<uint8_t> raw;
    uint32_t w_s1;
    if (q8) {
        w_s1 = k / 32 * 34; raw.resize((size_t) n * w_s1);
        for (uint32_t r = 0; r < n; ++r) for (uint32_t b = 0; b < k / 32; ++b) {
            float a = 0; for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(wf[(size_t) r * k + b * 32 + i]));
            float d = a / 127; uint8_t * blk = raw.data() + (size_t) r * w_s1 + b * 34; uint16_t dh = f2h(d); memcpy(blk, &dh, 2);
            float dd = h2f(dh);
            for (int i = 0; i < 32; ++i) { int q = d ? (int) std::round(wf[(size_t) r * k + b * 32 + i] / d) : 0; q = std::max(-127, std::min(127, q)); blk[2 + i] = (uint8_t) (int8_t) q; wf[(size_t) r * k + b * 32 + i] = dd * q; }
        }
    } else {
        w_s1 = k * 4; raw.resize((size_t) n * w_s1); memcpy(raw.data(), wf.data(), raw.size());
    }
    hipModule_t mod; hipFunction_t fn;
    CHECK(hipModuleLoad(&mod, co.c_str()));
    CHECK(hipModuleGetFunction(&fn, mod, ::ggml::hrx::addon_kernel_id((std::string("hrx_gemv_small_") + fmt).c_str())));
    uint8_t * dw; float *dx, *dy;
    const size_t pitch = std::max(raw.size(), spacing_mb << 20);
    CHECK(hipMalloc(&dw, pitch * copies));
    for (int c = 0; c < copies; ++c) CHECK(hipMemcpy(dw + pitch * c, raw.data(), raw.size(), hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dx, x.size() * 4)); CHECK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dy, (size_t) n * t * 4));
    uint32_t x_s1 = k;
    const uint32_t rows = 256 >> g, grid = (n + rows - 1) / rows;
    auto launch = [&](int c) {
        uint8_t * wp = dw + pitch * c;
        void * args[] = { &wp, &dx, &dy, &k, &n, &t, &w_s1, &x_s1, &g };
        CHECK(hipModuleLaunchKernel(fn, grid, 1, 1, 256, 1, 1, 0, nullptr, args, nullptr));
    };
    launch(0); CHECK(hipDeviceSynchronize());
    std::vector<float> y((size_t) n * t); CHECK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
    double maxe = 0, maxr = 0;
    for (uint32_t tt = 0; tt < t; ++tt) for (uint32_t r = 0; r < n; ++r) {
        double s = 0; for (uint32_t j = 0; j < k; ++j) s += (double) wf[(size_t) r * k + j] * x[(size_t) tt * k + j];
        maxe = std::max(maxe, std::fabs(s - y[(size_t) tt * n + r])); maxr = std::max(maxr, std::fabs(s));
    }
    hipEvent_t e0, e1; CHECK(hipEventCreate(&e0)); CHECK(hipEventCreate(&e1));
    for (int i = 0; i < 20; ++i) launch(i % copies);
    CHECK(hipEventRecord(e0));
    for (int i = 0; i < iters; ++i) launch(i % copies);
    CHECK(hipEventRecord(e1)); CHECK(hipEventSynchronize(e1));
    float ms; CHECK(hipEventElapsedTime(&ms, e0, e1));
    const double us = ms * 1e3 / iters;
    printf("%s K=%u N=%u T=%u G=%u: max err %.2e (max|ref| %.3g) | %.2f us/launch, %.0f GB/s\n", fmt.c_str(), k, n, t,
           1u << g, maxe / maxr, maxr, us, raw.size() / us / 1e3);
    return 0;
}
