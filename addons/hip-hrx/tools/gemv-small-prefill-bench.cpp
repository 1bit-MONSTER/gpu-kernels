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

// gemv-small-prefill-bench: runs the kernels/hrx_gemv_small.hip prefill GEMV (`hrx_gemv_small_prefill_f32_r<R>`,
// the entry hip.gemv_small_prefill selects for a few-row F32 weight at 9+ tokens) on REAL GGUF weight tensors,
// checks it against a CPU reference and times it. Same shape as dense-prefill-bench.cpp: libhrx, real tensors,
// median of back-to-back dispatches.
//
//   ggml-hrx-gemv-small-prefill-bench <code-object> <model.gguf> <tensor> <tokens>[,<tokens>...] [iters]
//
//   <tensor> defaults to the 27B GDN projections, e.g. blk.0.ssm_alpha.weight (K 5120, N 48, F32).
// Environment:
//   KERNEL   export name to run (default: hrx_gemv_small_prefill_f32_r<R>, the smallest R with N <= 8 * R)
//   SEED     reference/activation seed (default 1)
//   TOL      per-element bar on |gpu - ref| / (||w_row|| * ||x_t||) (default 1e-6)
//
// The bar is the Cauchy-Schwarz scale of the dot product, NOT the row's largest reference value: for one output row
// that maximum can be a single cancellation-prone sum far below the tensor's scale, and a kernel that is correct to
// f32 precision then measures 1e-4 of it. That mistake is why an N = 1 arm once read as a failure on a body that was
// fine (gpu-kernels#109 / #113), so the honest denominator is baked in here.
//
// Exit 0 when every shape is within TOL, 1 on a mismatch, 2 on usage, 3 when nothing was measured.

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
#include "gguf.h"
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

constexpr uint32_t kTok = 8;    // tokens per workgroup (kTok in the kernel)
constexpr uint32_t kRows = 8;   // waves per workgroup

// the host picks the smallest _r<R> with N <= 8 * R, as dispatch-hip-gemv-small.cpp does
const char * default_kernel(uint32_t n) {
    if (n <= 8) return "hrx_gemv_small_prefill_f32_r1";
    if (n <= 16) return "hrx_gemv_small_prefill_f32_r2";
    if (n <= 32) return "hrx_gemv_small_prefill_f32_r4";
    if (n <= 48) return "hrx_gemv_small_prefill_f32_r6";
    if (n <= 64) return "hrx_gemv_small_prefill_f32_r8";
    return "hrx_gemv_small_prefill_f32_r16";
}

std::vector<uint8_t> read_tensor(const char * path, gguf_context * gg, int64_t ti, size_t bytes) {
    std::vector<uint8_t> d(bytes);
    FILE * f = fopen(path, "rb");
    if (f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", path);
        std::exit(1);
    }
    fseeko(f, (off_t) (gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, ti)), SEEK_SET);
    if (fread(d.data(), 1, bytes, f) != bytes) {
        std::fprintf(stderr, "short read on %s\n", path);
        std::exit(1);
    }
    fclose(f);
    return d;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s <code-object> <model.gguf> <tensor> <tokens>[,<tokens>...] [iters]\n"
                     "  e.g. %s build/hrx_gemv_small.hsaco Qwen3.8-27B-Q4_K_M.gguf blk.0.ssm_alpha.weight 512,1024,2048\n",
                     argv[0], argv[0]);
        return 2;
    }
    const char * co_path = argv[1];
    std::vector<uint32_t> shapes;
    for (const char * p = argv[4]; *p;) {
        shapes.push_back((uint32_t) strtoul(p, (char **) &p, 10));
        if (*p == ',') ++p;
    }
    const int      iters = argc > 5 ? atoi(argv[5]) : 200;
    const uint32_t seed  = getenv("SEED") ? (uint32_t) atoi(getenv("SEED")) : 1;
    const double   tol   = getenv("TOL") ? atof(getenv("TOL")) : 1e-6;
    if (shapes.empty()) {
        std::fprintf(stderr, "%s: no shape to measure (empty token list); nothing was run\n", argv[0]);
        return 3;
    }

    ggml_context *  meta = nullptr;
    gguf_init_params gp  = { true, &meta };
    gguf_context *  gg   = gguf_init_from_file(argv[2], gp);
    if (gg == nullptr) {
        std::fprintf(stderr, "cannot read %s\n", argv[2]);
        return 1;
    }
    const int64_t ti = gguf_find_tensor(gg, argv[3]);
    if (ti < 0) {
        std::fprintf(stderr, "no tensor %s\n", argv[3]);
        return 1;
    }
    ggml_tensor * wt = ggml_get_tensor(meta, argv[3]);
    if (wt->type != GGML_TYPE_F32 || wt->ne[2] != 1 || wt->ne[3] != 1) {
        std::fprintf(stderr, "%s: the prefill GEMV takes a 2-D F32 weight (got %s)\n", argv[3], ggml_type_name(wt->type));
        return 1;
    }
    const uint32_t K = (uint32_t) wt->ne[0], N = (uint32_t) wt->ne[1];
    const uint32_t w_nb_n = (uint32_t) wt->nb[1];
    const size_t   wbytes = ggml_nbytes(wt);
    std::vector<uint8_t> wdata = read_tensor(argv[2], gg, ti, wbytes);

    // the weight as f32 [N][K] (rows are w_nb_n apart, which for F32 is K * 4)
    std::vector<float> wf((size_t) N * K);
    for (uint32_t n = 0; n < N; ++n) {
        std::memcpy(wf.data() + (size_t) n * K, wdata.data() + (size_t) n * w_nb_n, (size_t) K * 4);
    }

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t dev = nullptr;
    CHECK(hrx_gpu_device_get(0, &dev));
    char arch[64] = {};
    CHECK(hrx_device_get_property(dev, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_file(dev, co_path, "amdgpu", arch, &exe));
    const char * kname = getenv("KERNEL") ? getenv("KERNEL") : default_kernel(N);
    uint32_t     ord   = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(kname), &ord));
    hrx_stream_t st = nullptr;
    CHECK(hrx_stream_create(dev, 0, &st));
    auto alloc = [&](size_t bytes) {
        hrx_buffer_t b = nullptr;
        CHECK(hrx_buffer_allocate(st, std::max(bytes, (size_t) 4), HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_BUFFER_USAGE_DEFAULT, &b));
        return b;
    };

    const uint32_t Tmax = *std::max_element(shapes.begin(), shapes.end());
    hrx_buffer_t   bw = alloc(wbytes), bx = alloc((size_t) Tmax * K * 4), bo = alloc((size_t) Tmax * N * 4);
    CHECK(hrx_synchronous_h2d(dev, wdata.data(), bw, 0, wbytes));

    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int                             fails = 0, measured = 0;
    double                          weighted = 0.0;

    std::printf("%s: K %u N %u (weight stride %u B), kernel %s, tol %.1e of ||w_row||*||x_t||\n", argv[3], K, N, w_nb_n,
                kname, tol);
    for (const uint32_t T : shapes) {
        std::vector<float> x((size_t) T * K);
        for (auto & v : x) v = nd(rng);
        std::vector<hrx_buffer_ref_t> refs = { { bw, 0, wbytes }, { bx, 0, (size_t) T * K * 4 }, { bo, 0, (size_t) T * N * 4 } };
        std::vector<uint32_t>         args = { K, N, T, K, K };  // k, n, t_count, w_s1f, x_s1 (both strides in floats)
        hrx_dispatch_config_t         cfg  = { { 1, (T + kTok - 1) / kTok, 1 }, { 256, 1, 1 }, 32 };
        auto run = [&] {
            CHECK(hrx_stream_dispatch(st, exe, ord, &cfg, args.data(), args.size() * sizeof(uint32_t), refs.data(),
                                      refs.size(), 0));
        };
        CHECK(hrx_synchronous_h2d(dev, x.data(), bx, 0, (size_t) T * K * 4));
        std::vector<float> nanfill((size_t) T * N, NAN);
        CHECK(hrx_synchronous_h2d(dev, nanfill.data(), bo, 0, (size_t) T * N * 4));
        run();
        CHECK(hrx_stream_synchronize(st));
        std::vector<float> out((size_t) T * N);
        CHECK(hrx_synchronous_d2h(dev, bo, 0, out.data(), out.size() * 4));

        // reference: double dot products, and the Cauchy-Schwarz denominator per (row, token)
        std::vector<double> wn(N, 0.0), xn(T, 0.0);
        for (uint32_t n = 0; n < N; ++n) {
            double s = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const double v = wf[(size_t) n * K + k];
                s += v * v;
            }
            wn[n] = std::sqrt(s);
        }
        for (uint32_t t = 0; t < T; ++t) {
            double s = 0;
            for (uint32_t k = 0; k < K; ++k) {
                const double v = x[(size_t) t * K + k];
                s += v * v;
            }
            xn[t] = std::sqrt(s);
        }
        double max_err = 0.0;
        size_t bad = 0;
        for (uint32_t t = 0; t < T; ++t) {
            for (uint32_t n = 0; n < N; ++n) {
                double s = 0;
                for (uint32_t k = 0; k < K; ++k) s += (double) wf[(size_t) n * K + k] * x[(size_t) t * K + k];
                const double denom = wn[n] * xn[t];
                const double e     = std::fabs((double) out[(size_t) t * N + n] - s) / (denom > 0 ? denom : 1.0);
                if (!(e <= tol)) ++bad;
                max_err = std::max(max_err, std::isnan(e) ? 1e30 : e);
            }
        }
        // timing: median of 5 rounds of `iters` back-to-back launches
        std::vector<double> per;
        for (int rep = 0; rep < 5; ++rep) {
            CHECK(hrx_stream_synchronize(st));
            const auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) run();
            CHECK(hrx_stream_synchronize(st));
            const auto t1 = std::chrono::steady_clock::now();
            per.push_back(std::chrono::duration<double, std::micro>(t1 - t0).count() / iters);
        }
        std::sort(per.begin(), per.end());
        const double us = per[per.size() / 2];
        std::printf("T %6u: max_err %.2e bad %zu | %8.2f us/launch%s\n", T, max_err, bad, us, bad ? "  <- FAIL" : "");
        fails += bad != 0;
        weighted += us;
        ++measured;
    }
    if (measured == 0) return 3;
    std::printf("total %.2f us over %d shape(s); %s\n", weighted, measured, fails ? "FAILED" : "ok");
    return fails ? 1 : 0;
}
