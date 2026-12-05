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

// test-hrx-attention-sink: runs hrx_attention_sink_d<D> through libhrx on random inputs with a causal
// (optionally sliding-window) mask and checks it against a double-precision CPU reference.
//
//   test-hrx-attention-sink <code-object> <tokens> <key_count> <heads> <kv_heads> <D> <window (0 = none)> [iters]
//
// Not part of the CMake build. Build from the source tree root:
//   amdclang++ -O2 -std=c++17 <gpu-kernels>/addons/hip-hrx/tools/test-hrx-attention-sink.cpp -I ggml/include -I <hrx-system>/libhrx/include
//     -L build/bin -lggml-base -L <dir of libhrx.so> -lhrx -lpthread -o test-hrx-attention-sink
// The code object is build/ggml/src/ggml-hrx/hip-code-objects/hrx_attention_sink.gfx1151.hsaco. Run with
// IREE_HAL_AMDGPU_LIBHSA_PATH pointing at the TheRock libhsa-runtime64.so.1.

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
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

int main(int argc, char ** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: see header\n");
        return 2;
    }
    const uint32_t T = atoi(argv[2]), NK = atoi(argv[3]), H = atoi(argv[4]), KVH = atoi(argv[5]), D = atoi(argv[6]);
    const uint32_t W = atoi(argv[7]);
    const int      iters = argc > 8 ? atoi(argv[8]) : 20;
    const uint32_t DV = D;
    const float    scale = 1.0f / std::sqrt((float) D);
    std::mt19937   rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>       q((size_t) T * H * D), sinks(H), out((size_t) T * H * DV);
    std::vector<ggml_fp16_t> k((size_t) NK * KVH * D), mask((size_t) T * NK);
    for (auto & v : q) v = 2.0f * nd(rng);
    for (auto & v : k) v = ggml_fp32_to_fp16(2.0f * nd(rng));
    for (auto & v : sinks) v = 2.0f * nd(rng);
    for (auto & v : out) v = nd(rng);
    // the prompt's tokens sit at positions NK - T .. NK - 1
    for (uint32_t t = 0; t < T; ++t) {
        const uint32_t pos = NK - T + t;
        for (uint32_t j = 0; j < NK; ++j) {
            const bool on = j <= pos && (W == 0 || pos - j < W);
            mask[(size_t) t * NK + j] = ggml_fp32_to_fp16(on ? 0.0f : -INFINITY);
        }
    }
    std::vector<float> ref(out);
    for (uint32_t t = 0; t < T; ++t) {
        for (uint32_t h = 0; h < H; ++h) {
            const uint32_t kh = h / (H / KVH);
            double m = -1e300, s = 0;
            std::vector<double> sc(NK, -INFINITY);
            for (uint32_t j = 0; j < NK; ++j) {
                const float mv = ggml_fp16_to_fp32(mask[(size_t) t * NK + j]);
                if (!(mv > -1e30f)) continue;
                double dot = 0;
                for (uint32_t c = 0; c < D; ++c) dot += (double) q[((size_t) t * H + h) * D + c] * ggml_fp16_to_fp32(k[((size_t) j * KVH + kh) * D + c]);
                sc[j] = dot * scale + mv;
                m = std::max(m, sc[j]);
            }
            for (uint32_t j = 0; j < NK; ++j) if (sc[j] > -INFINITY) s += std::exp(sc[j] - m);
            const double f = s > 0 ? s / (s + std::exp(sinks[h] - m)) : 0.0;
            for (uint32_t c = 0; c < DV; ++c) ref[((size_t) t * H + h) * DV + c] = (float) (out[((size_t) t * H + h) * DV + c] * f);
        }
    }

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t dev = nullptr;
    CHECK(hrx_gpu_device_get(0, &dev));
    char arch[64] = {};
    CHECK(hrx_device_get_property(dev, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_file(dev, argv[1], "amdgpu", arch, &exe));
    char kname[64];
    snprintf(kname, sizeof(kname), "hrx_attention_sink_d%u", D);
    uint32_t ord = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(kname), &ord));
    hrx_stream_t st = nullptr;
    CHECK(hrx_stream_create(dev, 0, &st));
    auto alloc = [&](size_t bytes) {
        hrx_buffer_t b = nullptr;
        CHECK(hrx_buffer_allocate(st, bytes, HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_BUFFER_USAGE_DEFAULT, &b));
        return b;
    };
    hrx_buffer_t bq = alloc(q.size() * 4), bk = alloc(k.size() * 2), bm = alloc(mask.size() * 2), bs = alloc(H * 4),
                 bo = alloc(out.size() * 4);
    CHECK(hrx_stream_synchronize(st));
    CHECK(hrx_synchronous_h2d(dev, q.data(), bq, 0, q.size() * 4));
    CHECK(hrx_synchronous_h2d(dev, k.data(), bk, 0, k.size() * 2));
    CHECK(hrx_synchronous_h2d(dev, mask.data(), bm, 0, mask.size() * 2));
    CHECK(hrx_synchronous_h2d(dev, sinks.data(), bs, 0, H * 4));
    CHECK(hrx_synchronous_h2d(dev, out.data(), bo, 0, out.size() * 4));
    uint32_t sbits;
    std::memcpy(&sbits, &scale, 4);
    const uint32_t c[6] = { T, NK, H, KVH, DV, sbits };
    hrx_dispatch_config_t cfg = { { H, (T + 63) / 64, 1 }, { 128, 1, 1 }, 32 };
    hrx_buffer_ref_t refs[5] = { { bq, 0, q.size() * 4 }, { bk, 0, k.size() * 2 }, { bm, 0, mask.size() * 2 },
                                 { bs, 0, H * 4 }, { bo, 0, out.size() * 4 } };
    CHECK(hrx_stream_dispatch(st, exe, ord, &cfg, c, sizeof(c), refs, 5, 0));
    CHECK(hrx_stream_synchronize(st));
    std::vector<float> got(out.size());
    CHECK(hrx_synchronous_d2h(dev, bo, 0, got.data(), got.size() * 4));
    double max_rel = 0;
    size_t bad = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        const double e = std::fabs((double) got[i] - ref[i]) / std::max(1e-3, (double) std::fabs(out[i]));
        if (!(e <= 1e-4)) ++bad;
        max_rel = std::max(max_rel, std::isnan(e) ? 1e30 : e);
    }
    // timing (the kernel rewrites out in place each run; the values do not matter for timing)
    std::vector<double> per;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(hrx_stream_synchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) CHECK(hrx_stream_dispatch(st, exe, ord, &cfg, c, sizeof(c), refs, 5, 0));
        CHECK(hrx_stream_synchronize(st));
        per.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters);
    }
    std::sort(per.begin(), per.end());
    std::printf("%s T=%u keys=%u H=%u KVH=%u D=%u window=%u: max factor rel err %.2e bad=%zu/%zu | %.3f ms\n", kname, T, NK,
                H, KVH, D, W, max_rel, bad, got.size(), per[2]);
    return bad == 0 ? 0 : 3;
}
