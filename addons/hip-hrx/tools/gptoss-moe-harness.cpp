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

// Standalone check + timing of gptoss_moe_decode.hip on one gpt-oss layer's real MXFP4 experts
// (dumped by gptoss_moe_dump.py). Loads the raw code object with the HIP module API (test tool
// only; the backend dispatches the same code object through HRX).
//
// usage: gptoss-moe-harness <code object> <dump dir> <gate_up chunks/group> <down units/group> [iters]
// Reference: MXFP4 dequantized here (ggml's doubled e2m1 table times 2^(e - 128)) times the q8
// round trip of the activation (the kernel's activation quantization) in double, then ADD_ID,
// SWIGLU_OAI, weighting and the route sum in ggml order; also reported against f32 activations.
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

static std::vector<uint8_t> read_all(const std::string & p) {
    std::ifstream f(p, std::ios::binary | std::ios::ate);
    if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(1); }
    size_t n = f.tellg(); f.seekg(0);
    std::vector<uint8_t> v(n); f.read((char *) v.data(), n);
    return v;
}

static const int kTable[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static double e8m0_half(uint8_t e) { return std::ldexp(1.0, (int) e - 128); }

// row i of expert e dotted with v (double)
static double row_dot(const std::vector<uint8_t> & w, uint32_t k, uint32_t n, uint32_t e, uint32_t i, const float * v) {
    const size_t row_bytes = (size_t) k / 32 * 17;
    const uint8_t * row = w.data() + ((size_t) e * n + i) * row_bytes;
    double s = 0;
    for (uint32_t b = 0; b < k / 32; ++b) {
        const uint8_t * blk = row + b * 17;
        const double d = e8m0_half(blk[0]);
        for (int j = 0; j < 16; ++j) {
            s += d * kTable[blk[1 + j] & 15] * v[b * 32 + j];
            s += d * kTable[blk[1 + j] >> 4] * v[b * 32 + 16 + j];
        }
    }
    return s;
}

static std::vector<float> q8_round_trip(const float * x, uint32_t k) {
    std::vector<float> y(k);
    for (uint32_t b = 0; b < k / 32; ++b) {
        float a = 0; for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(x[b * 32 + i]));
        float d = a / 127.0f, id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int i = 0; i < 32; ++i) y[b * 32 + i] = d * std::round(x[b * 32 + i] * id);
    }
    return y;
}

static double swiglu_oai(double g, double u, float alpha, float limit) {
    const float x = std::min((float) g, limit);
    const float y = std::clamp((float) u, -limit, limit);
    const float out_glu = x / (1.f + expf(alpha * (-x)));
    return out_glu * (y + 1.f);
}

struct Err { double max_ref = 0, max_err = 0, ss_ref = 0, ss_err = 0; int bad = 0;
    void add(double v, double r) { if (!std::isfinite(v)) ++bad; max_ref = std::max(max_ref, std::fabs(r)); max_err = std::max(max_err, std::fabs(v - r)); ss_ref += r * r; ss_err += (v - r) * (v - r); }
    void print(const char * tag) const { printf("  %-22s max %.2e rel_rms %.2e (max|ref| %.3g) nonfinite %d\n", tag, max_err / max_ref, std::sqrt(ss_err / ss_ref), max_ref, bad); } };

int main(int argc, char ** argv) {
    if (argc < 5) { fprintf(stderr, "usage: see source\n"); return 2; }
    const std::string co = argv[1], dir = argv[2];
    const uint32_t cpg_gu = atoi(argv[3]), cpg_dn = atoi(argv[4]);
    const int iters = argc > 5 ? atoi(argv[5]) : 400;
    uint32_t k, n, E;
    { std::ifstream s(dir + "/shape.txt"); s >> k >> n >> E; }
    const uint32_t R = 4;
    auto wg = read_all(dir + "/gate.raw"), wu = read_all(dir + "/up.raw"), wd = read_all(dir + "/down.raw");
    auto bg8 = read_all(dir + "/gate.bias"), bu8 = read_all(dir + "/up.bias"), bd8 = read_all(dir + "/down.bias");
    const float * bg = (const float *) bg8.data(); const float * bu = (const float *) bu8.data(); const float * bd = (const float *) bd8.data();

    hipModule_t mod; hipFunction_t f_gu, f_dn;
    CHECK(hipModuleLoad(&mod, co.c_str()));
    const std::string sfx = "_k" + std::to_string(k);
    CHECK(hipModuleGetFunction(&f_gu, mod, ::ggml::hrx::addon_kernel_id(("gptoss_moe_gate_up_oai_mxfp4" + sfx).c_str())));
    CHECK(hipModuleGetFunction(&f_dn, mod, ::ggml::hrx::addon_kernel_id(("gptoss_moe_down_sum_mxfp4" + sfx).c_str())));

    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(k);
    for (auto & v : x) v = nd(rng);
    for (size_t i = 0; i < x.size(); i += 97) x[i] *= 8.0f;
    std::vector<float> res(n); for (auto & v : res) v = nd(rng) * 4.0f;
    std::vector<float> wts(R); { float m = 0; for (auto & v : wts) { v = nd(rng); } float s = 0; for (auto & v : wts) { v = std::exp(v); s += v; } for (auto & v : wts) v /= s; (void) m; }

    const int nsets = 256;
    std::vector<int32_t> ids((size_t) nsets * R);
    for (int s = 0; s < nsets; ++s) {
        std::vector<int32_t> p(E); for (uint32_t i = 0; i < E; ++i) p[i] = i;
        std::shuffle(p.begin(), p.end(), rng);
        for (uint32_t r = 0; r < R; ++r) ids[(size_t) s * R + r] = p[r];
    }
    uint8_t *dwg, *dwu, *dwd; float *dbg, *dbu, *dbd, *dx, *dh, *dres, *dw, *dy; int32_t * dids;
    auto up_ = [](void ** p, const void * h, size_t b) { CHECK(hipMalloc(p, b)); CHECK(hipMemcpy(*p, h, b, hipMemcpyHostToDevice)); };
    up_((void **) &dwg, wg.data(), wg.size()); up_((void **) &dwu, wu.data(), wu.size()); up_((void **) &dwd, wd.data(), wd.size());
    up_((void **) &dbg, bg8.data(), bg8.size()); up_((void **) &dbu, bu8.data(), bu8.size()); up_((void **) &dbd, bd8.data(), bd8.size());
    up_((void **) &dx, x.data(), x.size() * 4); up_((void **) &dres, res.data(), res.size() * 4); up_((void **) &dw, wts.data(), wts.size() * 4);
    up_((void **) &dids, ids.data(), ids.size() * 4);
    CHECK(hipMalloc(&dh, (size_t) R * n * 4)); CHECK(hipMalloc(&dy, (size_t) n * 4));

    const float alpha = 1.702f, limit = 7.0f;
    uint32_t alpha_bits, limit_bits; memcpy(&alpha_bits, &alpha, 4); memcpy(&limit_bits, &limit, 4);
    const uint32_t chunks = n / 4, units = n / 8;
    const uint32_t grid_gu = (chunks + cpg_gu - 1) / cpg_gu, grid_dn = (units + cpg_dn - 1) / cpg_dn;
    uint32_t flags = 1, rc = R;
    auto launch_gu = [&](int set) {
        int32_t * idp = dids + (size_t) set * R;
        void * a[] = { &dwg, &dwu, &dbg, &dbu, &dx, &idp, &dh, &n, &E, (void *) &cpg_gu, &alpha_bits, &limit_bits };
        CHECK(hipModuleLaunchKernel(f_gu, grid_gu, 1, 1, 32 * R, 1, 1, 0, nullptr, a, nullptr));
    };
    auto launch_dn = [&](int set) {
        int32_t * idp = dids + (size_t) set * R;
        void * a[] = { &dwd, &dbd, &dh, &idp, &dw, &dres, &dy, &n, &E, &rc, (void *) &cpg_dn, &flags };
        CHECK(hipModuleLaunchKernel(f_dn, grid_dn, 1, 1, 32 * R, 1, 1, 0, nullptr, a, nullptr));
    };

    // correctness, set 0, 3 repeats bit-identical
    std::vector<float> h((size_t) R * n), y(n), h0, y0;
    bool rep_ok = true;
    for (int rep = 0; rep < 3; ++rep) {
        CHECK(hipMemset(dh, 0xFF, h.size() * 4)); CHECK(hipMemset(dy, 0xFF, y.size() * 4));
        launch_gu(0); launch_dn(0); CHECK(hipDeviceSynchronize());
        CHECK(hipMemcpy(h.data(), dh, h.size() * 4, hipMemcpyDeviceToHost));
        CHECK(hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost));
        if (rep == 0) { h0 = h; y0 = y; } else rep_ok &= !memcmp(h.data(), h0.data(), h.size() * 4) && !memcmp(y.data(), y0.data(), y.size() * 4);
    }
    Err egq, egf, edq, edf;
    std::vector<float> xq = q8_round_trip(x.data(), k);
    std::vector<double> part_q((size_t) R * n), part_f((size_t) R * n);
    for (uint32_t r = 0; r < (getenv("NOREF") ? 0u : R); ++r) {
        const uint32_t e = ids[r];
        // down reference uses the kernel's own gate_up output as its input (isolates each stage)
        std::vector<float> hq = q8_round_trip(h.data() + (size_t) r * n, n);
        for (uint32_t i = 0; i < n; ++i) {
            const double gq = row_dot(wg, k, n, e, i, xq.data()) + bg[(size_t) e * n + i];
            const double uq = row_dot(wu, k, n, e, i, xq.data()) + bu[(size_t) e * n + i];
            const double gf = row_dot(wg, k, n, e, i, x.data()) + bg[(size_t) e * n + i];
            const double uf = row_dot(wu, k, n, e, i, x.data()) + bu[(size_t) e * n + i];
            egq.add(h[(size_t) r * n + i], swiglu_oai(gq, uq, alpha, limit));
            egf.add(h[(size_t) r * n + i], swiglu_oai(gf, uf, alpha, limit));
            part_q[(size_t) r * n + i] = (row_dot(wd, n, n, e, i, hq.data()) + bd[(size_t) e * n + i]) * wts[r];
            part_f[(size_t) r * n + i] = (row_dot(wd, n, n, e, i, h.data() + (size_t) r * n) + bd[(size_t) e * n + i]) * wts[r];
        }
    }
    for (uint32_t i = 0; i < n; ++i) {
        double sq = part_q[i], sf = part_f[i];
        for (uint32_t r = 1; r < R; ++r) { sq += part_q[(size_t) r * n + i]; sf += part_f[(size_t) r * n + i]; }
        edq.add(y[i], sq + res[i]); edf.add(y[i], sf + res[i]);
    }
    printf("k=%u n=%u E=%u routes=%u gate_up cpg=%u grid=%u, down cpg=%u grid=%u | repeat_identical=%d\n", k, n, E, R, cpg_gu, grid_gu, cpg_dn, grid_dn, (int) rep_ok);
    egq.print("gate_up vs q8-x ref"); egf.print("gate_up vs f32-x ref"); edq.print("down vs q8-h ref"); edf.print("down vs f32-h ref");

    hipEvent_t t0, t1; CHECK(hipEventCreate(&t0)); CHECK(hipEventCreate(&t1));
    const double expert_bytes = (double) wg.size() / E;
    for (int which = 0; which < 2; ++which) {
        for (int i = 0; i < 20; ++i) { if (which) launch_dn(1 + i % (nsets - 1)); else launch_gu(1 + i % (nsets - 1)); }
        CHECK(hipEventRecord(t0));
        for (int i = 0; i < iters; ++i) { if (which) launch_dn(1 + i % (nsets - 1)); else launch_gu(1 + i % (nsets - 1)); }
        CHECK(hipEventRecord(t1)); CHECK(hipEventSynchronize(t1));
        float ms; CHECK(hipEventElapsedTime(&ms, t0, t1));
        const double us = ms * 1e3 / iters, bytes = R * expert_bytes * (which ? 1 : 2);
        printf("TIME %s: %.1f us/launch, %.1f MB weights, %.0f GB/s\n", which ? "down_sum" : "gate_up_oai", us, bytes / 1e6, bytes / us / 1e3);
    }
    return 0;
}
