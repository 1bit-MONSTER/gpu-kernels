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

// ggml-hrx-qsa-attn-select-bench: standalone check + timing of kernels/qsa_attn_select.hip (sparse / index-list
// decode flash attention, head size 256) dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-qsa-attn-select-bench Hq Hkv n_kv [n_sel=2051] [chunk=256] [iters=500] [seed=1]
//
// Random q and f16 K/V caches laid out like llama.cpp's (token stride Hkv*256, head stride 256) and a random
// n_sel-cell selection in random (top-k) order. Checks against a double-precision reference that rounds q to f16 (as
// the kernel and ggml's CPU flash attention do) and sums only the selected cells - the equivalence of that with the
// dense path's -inf mask is proved separately in ~/wt/hrx-probe/qsa_attn_check.cpp. Requires 5 repeats bit-identical,
// then times back-to-back dispatches over copies of the caches (>= 256 MB, DRAM-bound) so the number is cache-state
// independent.
//
// The dense comparison for this shape is the Loom matcher the model actually runs (807 us at n_kv 18816,
// common.flash_attention_decode_split_next_q8, TATTN-STATE 2026-11-02T17:52); pass n_sel = n_kv to measure the
// "every cell selected" end of this kernel for scale.
#include "ggml.h"
#include "hip/hip-code-objects.h"
#include "hrx-tool-device.h"  // hrx_runtime.h + the owned-group SDK mapping

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CHECK(expr)                                                                 \
    do {                                                                            \
        hrx_status_t _s = (expr);                                                   \
        if (!hrx_status_is_ok(_s)) {                                                \
            char * _m = nullptr;                                                    \
            size_t _n = 0;                                                          \
            hrx_status_to_string(_s, &_m, &_n);                                     \
            std::fprintf(stderr, "FAIL %s: %.*s\n", #expr, (int) _n, _m ? _m : ""); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {
hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s Hq Hkv n_kv [n_sel=2051] [chunk=256] [iters=500] [seed=1]\n", argv[0]);
        return 2;
    }
    const uint32_t Hq    = std::atoi(argv[1]), Hkv = std::atoi(argv[2]), n_kv = std::atoi(argv[3]);
    const uint32_t n_sel = argc > 4 ? std::atoi(argv[4]) : 2051;
    const uint32_t C     = argc > 5 ? std::atoi(argv[5]) : 256;
    const int      iters = argc > 6 ? std::atoi(argv[6]) : 500;
    const unsigned seed  = argc > 7 ? std::atoi(argv[7]) : 1;
    const uint32_t D = 256, G = 4, G_all = Hq / Hkv, groups_per_kv = G_all / G;
    if (G_all % G != 0) { std::fprintf(stderr, "Hq/Hkv = %u is not a multiple of %u\n", G_all, G); return 2; }
    if (n_sel > n_kv || C < 32 || C > 512 || C % 32 != 0) { std::fprintf(stderr, "bad n_sel/chunk\n"); return 2; }
    const uint32_t S = (n_sel + C - 1) / C, k_groups = Hkv * groups_per_kv;
    const std::string sym = "qsa_attn_select_g" + std::to_string(G);
    const float    scale = 1.0f / std::sqrt((float) D);

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>    q((size_t) Hq * D);
    for (auto & x : q) x = nd(rng) * 2.0f;
    const size_t          row = (size_t) Hkv * D;
    std::vector<uint16_t> kc((size_t) n_kv * row), vc((size_t) n_kv * row);
    for (auto & x : kc) x = ggml_fp32_to_fp16(nd(rng));
    for (auto & x : vc) x = ggml_fp32_to_fp16(nd(rng));
    // the original kq_mask row: zero where the cell is visible, -inf where a padding/window mask hides it. A handful
    // of cells are hidden (some of them inside the selection) so the mask path is exercised, not assumed.
    std::vector<float> mask((size_t) n_kv, 0.0f);
    for (uint32_t i = 7; i < n_kv; i += 997) mask[i] = -INFINITY;
    std::vector<uint32_t> idx((size_t) n_kv);
    for (uint32_t i = 0; i < n_kv; ++i) idx[i] = i;
    std::shuffle(idx.begin(), idx.end(), rng);
    idx.resize(n_sel);  // a top-k list: a set without duplicates, in an order the kernel must not depend on

    std::vector<double> ref((size_t) Hq * D);
    for (uint32_t h = 0; h < Hq; ++h) {
        const uint32_t kvh = h / G_all;
        std::vector<double> sc(n_sel);
        double m = -INFINITY;
        for (uint32_t u = 0; u < n_sel; ++u) {
            const uint32_t t = idx[u];
            double d = 0;
            for (uint32_t i = 0; i < D; ++i)
                d += (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(q[(size_t) h * D + i])) *
                     ggml_fp16_to_fp32(kc[(size_t) t * row + kvh * D + i]);
            sc[u] = d * scale + mask[t];
            m = std::max(m, sc[u]);
        }
        double l = 0;
        for (uint32_t u = 0; u < n_sel; ++u) { sc[u] = std::exp(sc[u] - m); l += sc[u]; }
        for (uint32_t i = 0; i < D; ++i) {
            double o = 0;
            for (uint32_t u = 0; u < n_sel; ++u)
                o += sc[u] * ggml_fp16_to_fp32(vc[(size_t) idx[u] * row + kvh * D + i]);
            ref[(size_t) h * D + i] = o / l;
        }
    }

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t co_size = 0;
    const void * co = ggml::hrx::hip_code_object_data("qsa_attn_select", gpu, &co_size);
    if (co == nullptr) { std::fprintf(stderr, "no qsa_attn_select code object for %s\n", gpu); return 1; }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, sym.c_str(), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    const size_t cbytes = kc.size() * 2;
    const int copies = std::max(1, (int) ((256u << 20) / (2 * cbytes)) + 1);
    std::vector<hrx_buffer_t> kb(copies), vb(copies);
    for (int j = 0; j < copies; ++j) {
        kb[j] = device_buffer(device, cbytes); vb[j] = device_buffer(device, cbytes);
        CHECK(hrx_synchronous_h2d(device, kc.data(), kb[j], 0, cbytes));
        CHECK(hrx_synchronous_h2d(device, vc.data(), vb[j], 0, cbytes));
    }
    hrx_buffer_t qb = device_buffer(device, q.size() * 4), ob = device_buffer(device, q.size() * 4);
    hrx_buffer_t xb = device_buffer(device, idx.size() * 4);
    hrx_buffer_t mb = device_buffer(device, mask.size() * 4);
    const size_t mlb = (size_t) Hq * S * 2 * 4, pob = (size_t) Hq * S * D * 4;
    hrx_buffer_t mlbuf = device_buffer(device, mlb), pobuf = device_buffer(device, pob);
    const int slots = iters + 64;
    hrx_buffer_t cb = device_buffer(device, (size_t) slots * k_groups * 4);
    std::vector<uint32_t> zeros((size_t) slots * k_groups, 0);
    CHECK(hrx_synchronous_h2d(device, q.data(), qb, 0, q.size() * 4));
    CHECK(hrx_synchronous_h2d(device, idx.data(), xb, 0, idx.size() * 4));
    CHECK(hrx_synchronous_h2d(device, mask.data(), mb, 0, mask.size() * 4));

    struct { uint32_t n_sel, n_kv, Hkv, g_per_kv, scale_bits, qhs, krs, khs, vrs, vhs, mrs, C, S, mrow; } c =
        { n_sel, n_kv, Hkv, G_all, 0, D, (uint32_t) row, D, (uint32_t) row, D, n_kv, C, S, 0 };
    std::memcpy(&c.scale_bits, &scale, 4);
    const hrx_dispatch_config_t config = { { k_groups, S, 1 }, { 128, 1, 1 }, 32 };
    auto dispatch = [&](int j, int slot) {
        hrx_buffer_ref_t refs[9] = {
            { qb, 0, q.size() * 4 }, { kb[j], 0, cbytes }, { vb[j], 0, cbytes }, { mb, 0, mask.size() * 4 },
            { xb, 0, idx.size() * 4 }, { ob, 0, q.size() * 4 }, { mlbuf, 0, mlb }, { pobuf, 0, pob },
            { cb, (size_t) slot * k_groups * 4, k_groups * 4 },
        };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 9, 0));
    };

    std::vector<float> o(q.size()), o0;
    bool identical = true;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
        dispatch(0, 0);
        CHECK(hrx_stream_synchronize(stream));
        CHECK(hrx_synchronous_d2h(device, ob, 0, o.data(), o.size() * 4));
        if (rep == 0) { o0 = o; } else if (o != o0) identical = false;
    }
    if (std::getenv("QSA_DEBUG") != nullptr) {
        std::printf("h0 out:");
        for (int i = 0; i < 8; ++i) std::printf(" %10.6f", o[(size_t) i]);
        std::printf("\nh0 ref:");
        for (int i = 0; i < 8; ++i) std::printf(" %10.6f", ref[(size_t) i]);
        std::printf("\nh1 out:");
        for (int i = 0; i < 8; ++i) std::printf(" %10.6f", o[(size_t) D + i]);
        std::printf("\nh1 ref:");
        for (int i = 0; i < 8; ++i) std::printf(" %10.6f", ref[(size_t) D + i]);
        std::printf("\nh12 out:");
        for (int i = 0; i < 8; ++i) std::printf(" %10.6f", o[(size_t) 12 * D + i]);
        std::printf("\nh12 ref:");
        for (int i = 0; i < 8; ++i) std::printf(" %10.6f", ref[(size_t) 12 * D + i]);
        std::printf("\n");
    }
    double e2 = 0, r2 = 0, emax = 0, rmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = o[i] - ref[i];
        e2 += e * e; r2 += ref[i] * ref[i]; emax = std::max(emax, std::fabs(e)); rmax = std::max(rmax, std::fabs(ref[i]));
    }
    const double traffic = 2.0 * (double) n_sel * row * 2.0;  // K + V of the selected cells, both KV heads
    std::printf("%s Hq=%u Hkv=%u G=%u n_kv=%u n_sel=%u C=%u S=%u grid=%u: NMSE %.3g max|err|/max|ref| %.3g, "
                "5 repeats bit-identical: %s\n",
                sym.c_str(), Hq, Hkv, G, n_kv, n_sel, C, S, config.workgroup_count[0] * S, e2 / r2, emax / rmax,
                identical ? "yes" : "NO");
    const bool pass = e2 / r2 < 1e-9 && emax / rmax < 1e-4 && identical;

    for (int i = 0; i < 20; ++i) dispatch(i % copies, iters + (i % 64));
    CHECK(hrx_stream_synchronize(stream));
    CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) dispatch(i % copies, i);
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall (back-to-back over %d cache copies), %.1f GB/s of selected K+V, "
                "%.1f ns per selected cell\n",
                us, copies, traffic / (us * 1e3), us * 1000.0 / (double) n_sel);

    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
