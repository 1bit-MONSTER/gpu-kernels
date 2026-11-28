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

// Standalone check + timing of gptoss_router_decode.hip and gptoss_qkv_decode.hip (gpt-oss-20b
// shapes, random data; HIP module API, test tool only).
// usage: gptoss-attn-harness <router hsaco> <qkv hsaco> <qkv groups> [iters]
#include <hip/hip_runtime.h>
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

template <class T> T * dev(const std::vector<T> & h) { T * p; CHECK(hipMalloc(&p, h.size() * sizeof(T))); CHECK(hipMemcpy(p, h.data(), h.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> std::vector<T> host(const T * d, size_t n) { std::vector<T> h(n); CHECK(hipMemcpy(h.data(), d, n * sizeof(T), hipMemcpyDeviceToHost)); return h; }

static float f16_to_f32(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float) v; }
static uint16_t f32_to_f16(float f) { _Float16 v = (_Float16) f; uint16_t h; memcpy(&h, &v, 2); return h; }

int main(int argc, char ** argv) {
    if (argc < 4) { fprintf(stderr, "usage: see source\n"); return 2; }
    const uint32_t groups = atoi(argv[3]); const int iters = argc > 4 ? atoi(argv[4]) : 200;
    const uint32_t K = 2880, E = 32, U = 4, NQ = 4096, NK = 512, NV = 512;
    const float eps = 1e-5f; uint32_t eps_bits; memcpy(&eps_bits, &eps, 4);
    std::mt19937 rng(7); std::normal_distribution<float> nd(0, 1);
    auto randv = [&](size_t n, float s) { std::vector<float> v(n); for (auto & x : v) x = nd(rng) * s; return v; };
    std::vector<float> a = randv(K, 3), b = randv(K, 3), nw = randv(K, 0.3f), rw = randv((size_t) E * K, 0.05f), rb = randv(E, 0.5f);
    for (auto & x : nw) x += 1.0f;
    hipModule_t mr, mq; hipFunction_t fr, fq;
    CHECK(hipModuleLoad(&mr, argv[1])); CHECK(hipModuleGetFunction(&fr, mr, ::ggml::hrx::addon_kernel_id("gptoss_router_f32")));
    CHECK(hipModuleLoad(&mq, argv[2])); CHECK(hipModuleGetFunction(&fq, mq, ::ggml::hrx::addon_kernel_id("gptoss_qkv_q8_0_f32")));

    // ---- router
    float *da = dev(a), *db = dev(b), *dnw = dev(nw), *drw = dev(rw), *drb = dev(rb), *dsum, *dxn, *dwt; int32_t * dord;
    CHECK(hipMalloc(&dsum, K * 4)); CHECK(hipMalloc(&dxn, K * 4)); CHECK(hipMalloc(&dwt, U * 4)); CHECK(hipMalloc(&dord, E * 4));
    uint32_t k = K, e = E, u = U, flags = 1;
    void * ra[] = { &da, &db, &dnw, &drw, &drb, &dsum, &dxn, &dord, &dwt, &k, &e, &u, &flags, &eps_bits };
    CHECK(hipModuleLaunchKernel(fr, 1, 1, 1, 1024, 1, 1, 0, nullptr, ra, nullptr)); CHECK(hipDeviceSynchronize());
    auto hxn = host(dxn, K); auto hord = host(dord, E); auto hwt = host(dwt, U); auto hsum = host(dsum, K);
    // reference (ggml order)
    std::vector<float> s(K), xn(K); double sq = 0; for (uint32_t i = 0; i < K; ++i) { s[i] = a[i] + b[i]; sq += (double) (s[i] * s[i]); }
    const float mean = sq / K, scale = 1.0f / sqrtf(mean + eps);
    double exn = 0, esum = 0; for (uint32_t i = 0; i < K; ++i) { xn[i] = (s[i] * scale) * nw[i]; exn = std::max(exn, (double) std::fabs(xn[i] - hxn[i])); esum = std::max(esum, (double) std::fabs(s[i] - hsum[i])); }
    std::vector<double> lg(E); for (uint32_t r = 0; r < E; ++r) { double d = 0; for (uint32_t i = 0; i < K; ++i) d += (double) rw[(size_t) r * K + i] * xn[i]; lg[r] = (float) d + rb[r]; }
    std::vector<int> ord(E); std::iota(ord.begin(), ord.end(), 0); std::stable_sort(ord.begin(), ord.end(), [&](int x, int y) { return lg[x] > lg[y]; });
    int ord_ok = 1; for (uint32_t r = 0; r < E; ++r) ord_ok &= ord[r] == hord[r];
    double mx = -1e30; for (uint32_t r = 0; r < U; ++r) mx = std::max(mx, lg[ord[r]]); double ssum = 0; std::vector<double> ex(U); for (uint32_t r = 0; r < U; ++r) { ex[r] = std::exp(lg[ord[r]] - mx); ssum += ex[r]; }
    double ewt = 0; for (uint32_t r = 0; r < U; ++r) ewt = std::max(ewt, std::fabs(ex[r] / ssum - hwt[r]));
    printf("router: sum err %.2e, xn err %.2e, order match %d, weights err %.2e\n", esum, exn, ord_ok, ewt);

    // ---- qkv (random Q8_0 weights)
    auto q8 = [&](uint32_t n) { std::vector<uint8_t> w((size_t) n * (K / 32) * 34); std::uniform_int_distribution<int> di(-127, 127);
        for (size_t blk = 0; blk < w.size() / 34; ++blk) { uint16_t d = f32_to_f16(0.002f + 0.001f * (blk % 7)); memcpy(&w[blk * 34], &d, 2); for (int j = 0; j < 32; ++j) w[blk * 34 + 2 + j] = (uint8_t) (int8_t) di(rng); } return w; };
    std::vector<uint8_t> wq = q8(NQ), wk = q8(NK), wv = q8(NV);
    std::vector<float> bq = randv(NQ, 1), bk = randv(NK, 1), bv = randv(NV, 1);
    uint8_t *dwq = dev(wq), *dwk = dev(wk), *dwv = dev(wv); float *dbq = dev(bq), *dbk = dev(bk), *dbv = dev(bv), *dyq, *dyk, *dyv;
    CHECK(hipMalloc(&dyq, NQ * 4)); CHECK(hipMalloc(&dyk, NK * 4)); CHECK(hipMalloc(&dyv, NV * 4));
    uint32_t nq = NQ, nk = NK, nv = NV, qflags = 1;
    void * qa[] = { &dwq, &dwk, &dwv, &dbq, &dbk, &dbv, &dsum, &dnw, &dyq, &dyk, &dyv, &k, &nq, &nk, &nv, &qflags, &eps_bits };
    const uint32_t tiles = (NQ + NK + NV) / 16, grid = std::min(tiles, groups);
    CHECK(hipModuleLaunchKernel(fq, grid, 1, 1, 256, 1, 1, 0, nullptr, qa, nullptr)); CHECK(hipDeviceSynchronize());
    auto hq = host(dyq, NQ), hk = host(dyk, NK), hv = host(dyv, NV);
    double eq = 0, mref = 0;
    auto chk = [&](const std::vector<uint8_t> & w, const std::vector<float> & bias, const std::vector<float> & y, uint32_t n) {
        for (uint32_t r = 0; r < n; ++r) { double d = 0; for (uint32_t blk = 0; blk < K / 32; ++blk) { const uint8_t * p = &w[((size_t) r * (K / 32) + blk) * 34]; uint16_t h; memcpy(&h, p, 2); double sc = f16_to_f32(h); for (int j = 0; j < 32; ++j) d += sc * (int8_t) p[2 + j] * xn[blk * 32 + j]; }
            d += bias[r]; eq = std::max(eq, std::fabs(d - y[r])); mref = std::max(mref, std::fabs(d)); } };
    chk(wq, bq, hq, NQ); chk(wk, bk, hk, NK); chk(wv, bv, hv, NV);
    printf("qkv: max err %.2e (max|ref| %.3g)\n", eq, mref);

    hipEvent_t t0, t1; CHECK(hipEventCreate(&t0)); CHECK(hipEventCreate(&t1)); float ms;
    for (int i = 0; i < 20; ++i) CHECK(hipModuleLaunchKernel(fr, 1, 1, 1, 1024, 1, 1, 0, nullptr, ra, nullptr));
    CHECK(hipEventRecord(t0)); for (int i = 0; i < iters; ++i) CHECK(hipModuleLaunchKernel(fr, 1, 1, 1, 1024, 1, 1, 0, nullptr, ra, nullptr));
    CHECK(hipEventRecord(t1)); CHECK(hipEventSynchronize(t1)); CHECK(hipEventElapsedTime(&ms, t0, t1));
    printf("TIME router: %.2f us\n", ms * 1e3 / iters);
    for (int i = 0; i < 20; ++i) CHECK(hipModuleLaunchKernel(fq, grid, 1, 1, 256, 1, 1, 0, nullptr, qa, nullptr));
    CHECK(hipEventRecord(t0)); for (int i = 0; i < iters; ++i) CHECK(hipModuleLaunchKernel(fq, grid, 1, 1, 256, 1, 1, 0, nullptr, qa, nullptr));
    CHECK(hipEventRecord(t1)); CHECK(hipEventSynchronize(t1)); CHECK(hipEventElapsedTime(&ms, t0, t1));
    const double bytes = (double) (wq.size() + wk.size() + wv.size());
    printf("TIME qkv groups=%u: %.2f us, %.0f GB/s\n", grid, ms * 1e3 / iters, bytes / (ms * 1e3 / iters) / 1e3);
    return 0;
}
