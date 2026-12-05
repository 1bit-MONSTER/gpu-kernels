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

// ggml-hrx-fa-decode-d256-bench: standalone check + timing of kernels/fa_decode_d256.hip (one-token flash
// attention, head size 256, split-K, optional output gate) dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-fa-decode-d256-bench Hq Hkv n_kv [chunk=128] [iters=500] [masked_tail=7] [seed=1] [gate=1] [T=1]
//
// Random q, gate and f16 K/V caches laid out like llama.cpp's (token stride Hkv*256, head stride 256; the gate
// rows interleaved with q rows as in Qwen3.5's joint q/gate projection: head stride 512). The last
// `masked_tail` cells are masked with -inf as in a padded KV cache; with T query tokens, token t also masks
// the T-1-t cells before that tail (causal verify batch). Checks against a double-precision
// reference that rounds q to f16 (as the kernel and ggml's CPU flash attention do), requires 5 repeats
// bit-identical, then times back-to-back dispatches over copies of the caches (>= 256 MB, DRAM-bound).

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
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
#include <string>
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
        std::fprintf(stderr, "usage: %s Hq Hkv n_kv [chunk=128] [iters=500] [masked_tail=7] [seed=1] [gate=1] [T=1] [skip=1] [sparse=0: keep every 4-cell block; N: keep 1 block in N]\n", argv[0]);
        return 2;
    }
    const uint32_t Hq = std::atoi(argv[1]), Hkv = std::atoi(argv[2]), n_kv = std::atoi(argv[3]);
    const uint32_t C     = argc > 4 ? std::atoi(argv[4]) : 128;
    const int      iters = argc > 5 ? std::atoi(argv[5]) : 500;
    const uint32_t tail  = argc > 6 ? std::atoi(argv[6]) : 7;
    const unsigned seed  = argc > 7 ? std::atoi(argv[7]) : 1;
    const bool     gate  = argc > 8 ? std::atoi(argv[8]) != 0 : true;
    const uint32_t T     = argc > 9 ? std::atoi(argv[9]) : 1;
    const uint32_t skip   = argc > 10 ? std::atoi(argv[10]) != 0 : 1;
    const uint32_t sparse = argc > 11 ? std::atoi(argv[11]) : 0;
    const uint32_t D = 256, S = (n_kv + C - 1) / C, G = Hq / Hkv, GS = 2 * D;
    const std::string sym = "fa_decode_d256_g" + std::to_string(G) + (gate ? "_gate" : "");
    const float    scale = 1.0f / std::sqrt((float) D);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q(T * Hq * D), gt(T * Hq * GS);
    for (auto & x : q) x = nd(rng) * 2.0f;
    for (auto & x : gt) x = nd(rng) * 2.0f;
    const size_t row = (size_t) Hkv * D;
    std::vector<uint16_t> kc(n_kv * row), vc(n_kv * row), mask(T * n_kv);
    for (auto & x : kc) x = ggml_fp32_to_fp16(nd(rng));
    for (auto & x : vc) x = ggml_fp32_to_fp16(nd(rng));
    for (uint32_t r = 0; r < T; ++r)
        for (uint32_t t = 0; t < n_kv; ++t) mask[r * n_kv + t] = ggml_fp32_to_fp16(t + tail + (T - 1 - r) < n_kv &&
                                                                       (sparse == 0 || (t / 4) % sparse == 0 || t + 64 >= n_kv) ? 0.0f : -INFINITY);
    std::vector<double> ref(T * Hq * D);
    for (uint32_t r = 0; r < T; ++r)
    for (uint32_t h = 0; h < Hq; ++h) {
        const uint32_t kvh = h / G;
        std::vector<double> sc(n_kv);
        double m = -INFINITY;
        for (uint32_t t = 0; t < n_kv; ++t) {
            double d = 0;
            for (uint32_t i = 0; i < D; ++i)
                d += (double) ggml_fp16_to_fp32(ggml_fp32_to_fp16(q[(r * Hq + h) * D + i])) * ggml_fp16_to_fp32(kc[t * row + kvh * D + i]);
            sc[t] = d * scale + ggml_fp16_to_fp32(mask[r * n_kv + t]);
            m = std::max(m, sc[t]);
        }
        double l = 0;
        for (uint32_t t = 0; t < n_kv; ++t) { sc[t] = std::exp(sc[t] - m); l += sc[t]; }
        for (uint32_t i = 0; i < D; ++i) {
            double o = 0;
            for (uint32_t t = 0; t < n_kv; ++t) o += sc[t] * ggml_fp16_to_fp32(vc[t * row + kvh * D + i]);
            o /= l;
            if (gate) o *= 1.0 / (1.0 + std::exp(-(double) gt[(r * Hq + h) * GS + D + i]));
            ref[(r * Hq + h) * D + i] = o;
        }
    }
    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t co_size = 0;
    const void * co = ggml::hrx::hip_code_object_data("fa_decode_d256", gpu, &co_size);
    if (co == nullptr) { std::fprintf(stderr, "no fa_decode_d256 code object\n"); return 1; }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(sym.c_str()), &fn));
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
    hrx_buffer_t qb = device_buffer(device, q.size() * 4), mb = device_buffer(device, mask.size() * 2);
    hrx_buffer_t gb = device_buffer(device, gt.size() * 4), ob = device_buffer(device, q.size() * 4);
    const size_t mlb = (size_t) T * Hq * S * 2 * 4, pob = (size_t) T * Hq * S * D * 4;
    hrx_buffer_t mlbuf = device_buffer(device, mlb), pobuf = device_buffer(device, pob);
    const int slots = iters + 64;
    hrx_buffer_t cb = device_buffer(device, (size_t) slots * T * Hkv * 4);
    std::vector<uint32_t> zeros((size_t) slots * T * Hkv, 0);
    CHECK(hrx_synchronous_h2d(device, q.data(), qb, 0, q.size() * 4));
    CHECK(hrx_synchronous_h2d(device, gt.data(), gb, 0, gt.size() * 4));
    CHECK(hrx_synchronous_h2d(device, mask.data(), mb, 0, mask.size() * 2));
    struct { uint32_t n_kv, Hq, Hkv, scale_bits, qhs, krs, khs, vrs, vhs, ghs, C, S, T, qts, mrs, gts, skip; } c =
        { n_kv, Hq, Hkv, 0, D, (uint32_t) row, D, (uint32_t) row, D, GS, C, S, T, Hq * D, n_kv, Hq * GS, skip };
    std::memcpy(&c.scale_bits, &scale, 4);
    const hrx_dispatch_config_t config = { { T * Hkv * S, 1, 1 }, { 128, 1, 1 }, 32 };
    auto dispatch = [&](int j, int slot) {
        // the gate view starts D floats into the joint q/gate rows
        hrx_buffer_ref_t refs[9] = {
            { qb, 0, q.size() * 4 }, { kb[j], 0, cbytes }, { vb[j], 0, cbytes }, { mb, 0, mask.size() * 2 },
            { gb, D * 4, gt.size() * 4 - D * 4 }, { ob, 0, q.size() * 4 }, { mlbuf, 0, mlb }, { pobuf, 0, pob },
            { cb, (size_t) slot * T * Hkv * 4, T * Hkv * 4 },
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
    double e2 = 0, r2 = 0, emax = 0, rmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = o[i] - ref[i];
        e2 += e * e; r2 += ref[i] * ref[i]; emax = std::max(emax, std::fabs(e)); rmax = std::max(rmax, std::fabs(ref[i]));
    }
    std::printf("%s T=%u Hq=%u Hkv=%u n_kv=%u C=%u S=%u skip=%u sparse=%u: NMSE %.3g max|err|/max|ref| %.3g, 5 repeats bit-identical: %s\n",
                sym.c_str(), T, Hq, Hkv, n_kv, C, S, skip, sparse, e2 / r2, emax / rmax, identical ? "yes" : "NO");
    uint64_t h = 1469598103934665603ull;  // FNV-1a of the output bits: compare runs (e.g. skip=0 vs skip=1)
    for (float x : o) { uint32_t u; std::memcpy(&u, &x, 4); for (int i = 0; i < 4; ++i) { h ^= (u >> (8 * i)) & 0xffu; h *= 1099511628211ull; } }
    std::printf("output hash %016llx\n", (unsigned long long) h);
    const bool pass = e2 / r2 < 1e-9 && emax / rmax < 1e-4 && identical;
    for (int i = 0; i < 20; ++i) dispatch(i % copies, iters + (i % 64));
    CHECK(hrx_stream_synchronize(stream));
    CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) dispatch(i % copies, i);
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall (back-to-back over %d cache copies), %.1f GB/s of K+V\n", us, copies, 2 * cbytes / (us * 1e3));
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
