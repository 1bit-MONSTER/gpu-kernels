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

// Standalone check + timing of gptoss_attn_sink_decode.hip (gpt-oss-20b shapes: 64 heads, 8 kv heads,
// head size 64, llama KV-cache layout), random data, CPU reference in double.
// usage: gptoss-fa-harness <hsaco> <key_count> <splits> [iters] [shift]
// shift > 0: also run with the same keys placed shift cells later, with shift masked cells of random
// (stale) K/V before them and shift % 37 more after them, and with random K/V written into the masked
// hole; report whether each output is bitwise identical to the first (independent of KV-cell
// placement and of what masked cells hold).
#include <hip/hip_runtime.h>
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); exit(1); } } while (0)

int main(int argc, char ** argv) {
    const uint32_t n = atoi(argv[2]), splits = atoi(argv[3]); const int iters = argc > 4 ? atoi(argv[4]) : 400;
    const uint32_t H = 64, KV = 8, D = 64, CAP = std::max(n, 256u);
    std::mt19937 rng(3); std::normal_distribution<float> nd(0, 1);
    std::vector<float> q(H * D), sinks(H); for (auto & x : q) x = nd(rng); for (auto & x : sinks) x = nd(rng) * 2;
    std::vector<_Float16> k((size_t) CAP * KV * D), v((size_t) CAP * KV * D), mask(CAP);
    for (auto & x : k) x = (_Float16) nd(rng); for (auto & x : v) x = (_Float16) nd(rng);
    for (uint32_t t = 0; t < CAP; ++t) mask[t] = (_Float16) (t < n - n / 3 || t + 7 > n ? 0.0f : -INFINITY);  // a masked hole
    const float scale = 0.125f; uint32_t sb; memcpy(&sb, &scale, 4);
    hipModule_t m; hipFunction_t f; CHECK(hipModuleLoad(&m, argv[1])); CHECK(hipModuleGetFunction(&f, m, ::ggml::hrx::addon_kernel_id("gptoss_attn_sink_decode_d64")));
    float *dq, *ds, *dout, *dpart; _Float16 *dk, *dv, *dm; uint32_t * dc; int64_t * danc; int64_t anc = n - 1;
    CHECK(hipMalloc(&dq, q.size() * 4)); CHECK(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&ds, H * 4)); CHECK(hipMemcpy(ds, sinks.data(), H * 4, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dk, k.size() * 2)); CHECK(hipMemcpy(dk, k.data(), k.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dv, v.size() * 2)); CHECK(hipMemcpy(dv, v.data(), v.size() * 2, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dm, CAP * 2)); CHECK(hipMemcpy(dm, mask.data(), CAP * 2, hipMemcpyHostToDevice));
    CHECK(hipMalloc(&dout, H * D * 4)); CHECK(hipMalloc(&dpart, (size_t) H * 32 * 66 * 4)); CHECK(hipMalloc(&dc, KV * 4)); CHECK(hipMemset(dc, 0, KV * 4)); CHECK(hipMalloc(&danc, 8)); CHECK(hipMemcpy(danc, &anc, 8, hipMemcpyHostToDevice));
    uint32_t key_count = n, heads = H, kvh = KV, sp = splits, spn = (std::max(1024u, (n + splits - 1) / splits) + 127) / 128 * 128, qs = D, kps = KV * D, khs = D, vps = KV * D, vhs = D;
    void * a[] = { &dq, &dk, &dv, &dm, &ds, &dout, &dpart, &dc, &danc, &key_count, &heads, &kvh, &sp, &spn, &qs, &kps, &khs, &vps, &vhs, &sb };
    auto launch = [&] { CHECK(hipModuleLaunchKernel(f, KV, splits, 1, 256, 1, 1, 0, nullptr, a, nullptr)); };
    std::vector<float> o0;
    bool rep = true;
    for (int r = 0; r < 3; ++r) { launch(); CHECK(hipDeviceSynchronize()); std::vector<float> o(H * D); CHECK(hipMemcpy(o.data(), dout, o.size() * 4, hipMemcpyDeviceToHost)); if (r == 0) o0 = o; else rep &= !memcmp(o.data(), o0.data(), o.size() * 4); }
    double err = 0, mref = 0;
    for (uint32_t h = 0; h < H; ++h) {
        const uint32_t kv = h / (H / KV); std::vector<double> s(n); double M = -INFINITY;
        for (uint32_t t = 0; t < n; ++t) { double d = 0; for (uint32_t i = 0; i < D; ++i) d += q[h * D + i] * (double) k[((size_t) t * KV + kv) * D + i]; s[t] = d * scale + (double) mask[t]; M = std::max(M, s[t]); }
        M = std::max(M, (double) sinks[h]); double S = std::exp(sinks[h] - M); std::vector<double> O(D, 0);
        for (uint32_t t = 0; t < n; ++t) { if (std::isinf(s[t])) continue; double p = std::exp(s[t] - M); S += p; for (uint32_t i = 0; i < D; ++i) O[i] += p * (double) v[((size_t) t * KV + kv) * D + i]; }
        for (uint32_t i = 0; i < D; ++i) { err = std::max(err, std::fabs(O[i] / S - o0[h * D + i])); mref = std::max(mref, std::fabs(O[i] / S)); }
    }
    hipEvent_t t0, t1; CHECK(hipEventCreate(&t0)); CHECK(hipEventCreate(&t1));
    for (int i = 0; i < 20; ++i) launch();
    CHECK(hipEventRecord(t0)); for (int i = 0; i < iters; ++i) launch(); CHECK(hipEventRecord(t1)); CHECK(hipEventSynchronize(t1));
    float ms; CHECK(hipEventElapsedTime(&ms, t0, t1));
    if (argc > 5 && atoi(argv[5]) > 0) {
        const uint32_t sh = atoi(argv[5]), tail = sh % 37, n2 = sh + n + tail;
        std::mt19937 rs(sh); std::normal_distribution<float> ns(0, 4);
        auto run2 = [&](const std::vector<_Float16> & k2, const std::vector<_Float16> & v2, const std::vector<_Float16> & m2, uint32_t kc2, int64_t anc2) {
            _Float16 *dk2, *dv2, *dm2; int64_t * danc2;
            CHECK(hipMalloc(&dk2, k2.size() * 2)); CHECK(hipMalloc(&dv2, v2.size() * 2)); CHECK(hipMalloc(&dm2, m2.size() * 2)); CHECK(hipMalloc(&danc2, 8));
            CHECK(hipMemcpy(dk2, k2.data(), k2.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(dv2, v2.data(), v2.size() * 2, hipMemcpyHostToDevice));
            CHECK(hipMemcpy(dm2, m2.data(), m2.size() * 2, hipMemcpyHostToDevice)); CHECK(hipMemcpy(danc2, &anc2, 8, hipMemcpyHostToDevice));
            uint32_t sp2 = std::min(32u, std::max(splits, (kc2 + spn - 1) / spn));  // the matcher's split count for kc2 keys
            void * a2[] = { &dq, &dk2, &dv2, &dm2, &ds, &dout, &dpart, &dc, &danc2, &kc2, &heads, &kvh, &sp2, &spn, &qs, &kps, &khs, &vps, &vhs, &sb };
            CHECK(hipModuleLaunchKernel(f, KV, sp2, 1, 256, 1, 1, 0, nullptr, a2, nullptr)); CHECK(hipDeviceSynchronize());
            std::vector<float> o2(H * D); CHECK(hipMemcpy(o2.data(), dout, o2.size() * 4, hipMemcpyDeviceToHost));
            CHECK(hipFree(dk2)); CHECK(hipFree(dv2)); CHECK(hipFree(dm2)); CHECK(hipFree(danc2));
            double md = 0; for (size_t i = 0; i < o2.size(); ++i) md = std::max(md, (double) std::fabs(o2[i] - o0[i]));
            return std::make_pair((int) !memcmp(o2.data(), o0.data(), o2.size() * 4), md);
        };
        // placed at cells [sh, sh + n), stale masked cells before and after
        std::vector<_Float16> k2((size_t) n2 * KV * D), v2((size_t) n2 * KV * D), m2(n2);
        for (auto & x : k2) x = (_Float16) ns(rs); for (auto & x : v2) x = (_Float16) ns(rs);
        for (uint32_t t = 0; t < n2; ++t) m2[t] = (_Float16) -INFINITY;
        memcpy(&k2[(size_t) sh * KV * D], k.data(), (size_t) n * KV * D * 2); memcpy(&v2[(size_t) sh * KV * D], v.data(), (size_t) n * KV * D * 2); memcpy(&m2[sh], mask.data(), n * 2);
        const auto r1 = run2(k2, v2, m2, n2, sh + n - 1);
        // original placement, random K/V in the masked hole
        std::vector<_Float16> k3(k.begin(), k.begin() + (size_t) n * KV * D), v3(v.begin(), v.begin() + (size_t) n * KV * D), m3(mask.begin(), mask.begin() + n);
        for (uint32_t t = 0; t < n; ++t) if (std::isinf((float) mask[t])) for (uint32_t i = 0; i < KV * D; ++i) { k3[(size_t) t * KV * D + i] = (_Float16) ns(rs); v3[(size_t) t * KV * D + i] = (_Float16) ns(rs); }
        const auto r2 = run2(k3, v3, m3, n, n - 1);
        printf("shift %u (+%u after): bitwise identical %d, max diff %.3e | stale masked hole: bitwise identical %d, max diff %.3e\n", sh, tail, r1.first, r1.second, r2.first, r2.second);
    }
    printf("n=%u splits=%u: max err %.2e (max|ref| %.3g) repeat_identical %d | %.2f us\n", n, splits, err, mref, (int) rep, ms * 1e3 / iters);
}
