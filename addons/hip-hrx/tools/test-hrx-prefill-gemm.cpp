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

// test-hrx-prefill-gemm: runs the hrx_prefill_gemm HIP kernels through libhrx (no HIP runtime) on a
// real GGUF weight tensor, checks them against a CPU reference built from ggml's own dequantizer
// (to_float), and times them (wall clock around back-to-back dispatches).
//
//   test-hrx-prefill-gemm <code-object> <model.gguf> <tensor> mmid <tokens> <routes> <input_routes> <m_tile> [iters]
//   test-hrx-prefill-gemm <code-object> <model.gguf> <gate tensor> mmid_swiglu <tokens> <routes> 1 <m_tile> [iters]
//   test-hrx-prefill-gemm <code-object> <model.gguf> <tensor> bmm  <tokens> <in_nb_g> <in_nb_t> <m_tile> [iters]
//
// mmid: weight [K, N, E]; random top-<routes> routing; input [K, input_routes, tokens].
// bmm:  weight [K, N, G]; input element (k, t, g) at g * in_nb_g + t * in_nb_t + k; output [N, T, G].
// Exit 0 when the result matches the reference with f16-rounded activations to 2e-3 of the row scale.
// Environment: KERNEL (export name; default hrx_prefill_<mode>_<fmt>_m<m_tile>_w<NW>), NW (waves, default 4),
// COLS (output columns per workgroup), SKEW (routing popularity 1 / (1 + rank / SKEW), 0 = uniform), SEED.
// ASCALE=<s>: multiply every activation by s (default 1). ASCALE=1e5 puts activations above f16's 65504, the
// regime the kernels' 2^-6 prescale (kXs) is for: a tile that rounds activations straight to f16 gives inf -> NaN
// and fails. The f16 reference rounds x * 2^-6 to f16 and scales back, as the kernels stage it.
// REF_CACHE=<dir>: keep the CPU reference in <dir> (keyed by file, tensor, mode, shape, seed, skew) and
// reuse it. GPU_LOCK=<file>: flock it after the CPU reference and hold it for every GPU step (shared box).
// TCTL_MAX=<C>: refuse the GPU part (exit 4) when k10temp Tctl is at or above it. REF_ONLY=1: stop after the
// (cached) reference, before touching the GPU. DUMP=<file>: write the raw f32 output (bitwise compare of two tiles).
//
// Not part of the CMake build. Build from the source tree root:
//   amdclang++ -O2 -std=c++17 <gpu-kernels>/addons/hip-hrx/tools/test-hrx-prefill-gemm.cpp -I ggml/include -I <hrx-system>/libhrx/include
//     -L build/bin -lggml-base -L <dir of libhrx.so> -lhrx -lpthread -o test-hrx-prefill-gemm
// The code object is build/ggml/src/ggml-hrx/hip-code-objects/hrx_prefill_gemm.gfx1151.hsaco. Run with
// IREE_HAL_AMDGPU_LIBHSA_PATH pointing at the TheRock libhsa-runtime64.so.1.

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
#include <thread>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>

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

static const char * fmt_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_Q4_K: return "q4_k";
        case GGML_TYPE_Q6_K: return "q6_k";
        case GGML_TYPE_MXFP4: return "mxfp4";
        case GGML_TYPE_NVFP4: return "nvfp4";
        case GGML_TYPE_Q2_0: return "q2_0";
        case GGML_TYPE_Q5_1: return "q5_1";
        case GGML_TYPE_Q5_K: return "q5_k";
        case GGML_TYPE_IQ2_S: return "iq2_s";
        case GGML_TYPE_IQ3_S: return "iq3_s";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        case GGML_TYPE_IQ4_XS: return "iq4_xs";
        case GGML_TYPE_Q5_0: return "q5_0";
        default: return nullptr;
    }
}

static float round_f16(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }
// the kernels' activation staging: f16 of x * 2^-6, undone in f32 (power-of-two scaling, exact for normals)
static float stage_f16(float v) { return round_f16(v * 0.015625f) * 64.0f; }

template <typename F> static void parallel_for(size_t n, F f) {
    const unsigned nt = std::max(1u, std::min(16u, std::thread::hardware_concurrency()));
    std::vector<std::thread> th;
    for (unsigned i = 0; i < nt; ++i) {
        th.emplace_back([&, i] {
            for (size_t j = i; j < n; j += nt) f(j);
        });
    }
    for (auto & t : th) t.join();
}

// k10temp Tctl in C, or -1 when not found
static int read_tctl() {
    DIR * d = opendir("/sys/class/hwmon");
    if (!d) return -1;
    int t = -1;
    while (dirent * e = readdir(d)) {
        const std::string base = std::string("/sys/class/hwmon/") + e->d_name;
        FILE * f = fopen((base + "/name").c_str(), "r");
        if (!f) continue;
        char name[64] = {};
        const bool ok = fgets(name, sizeof(name), f) != nullptr;
        fclose(f);
        if (!ok || strncmp(name, "k10temp", 7) != 0) continue;
        FILE * tf = fopen((base + "/temp1_input").c_str(), "r");
        if (tf) {
            long v = 0;
            if (fscanf(tf, "%ld", &v) == 1) t = (int) (v / 1000);
            fclose(tf);
        }
        break;
    }
    closedir(d);
    return t;
}

int main(int argc, char ** argv) {
    if (argc < 9) {
        std::fprintf(stderr, "usage: see header\n");
        return 2;
    }
    const char *      co_path = argv[1];
    const std::string mode    = argv[4];
    const bool        swiglu  = mode == "mmid_swiglu";
    const bool        mmid    = mode == "mmid" || swiglu;
    const uint32_t    T       = (uint32_t) atoi(argv[5]);
    const uint32_t    A6      = (uint32_t) atoi(argv[6]);
    const uint32_t    A7      = (uint32_t) atoi(argv[7]);
    const uint32_t    MT      = (uint32_t) atoi(argv[8]);
    const int         iters   = argc > 9 ? atoi(argv[9]) : 20;
    const uint32_t    seed    = getenv("SEED") ? (uint32_t) atoi(getenv("SEED")) : 1;

    // weight tensor
    ggml_context *   meta = nullptr;
    gguf_init_params gp   = { true, &meta };
    gguf_context *   gg   = gguf_init_from_file(argv[2], gp);
    if (!gg) return 1;
    const int64_t ti = gguf_find_tensor(gg, argv[3]);
    if (ti < 0) {
        std::fprintf(stderr, "no tensor %s\n", argv[3]);
        return 1;
    }
    ggml_tensor * wt   = ggml_get_tensor(meta, argv[3]);
    const char *  fmt  = fmt_name(wt->type);
    if (!fmt) {
        std::fprintf(stderr, "unsupported type %s\n", ggml_type_name(wt->type));
        return 1;
    }
    const uint32_t K = (uint32_t) wt->ne[0], N = (uint32_t) wt->ne[1], G = (uint32_t) wt->ne[2];
    const size_t   wbytes = ggml_nbytes(wt);
    std::vector<uint8_t> wdata(wbytes);
    {
        FILE * f = fopen(argv[2], "rb");
        fseeko(f, (off_t) (gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, ti)), SEEK_SET);
        if (fread(wdata.data(), 1, wbytes, f) != wbytes) return 1;
        fclose(f);
    }
    const uint32_t w_nb_n = (uint32_t) wt->nb[1], w_nb_g = (uint32_t) wt->nb[2];
    std::vector<uint8_t> wup;
    if (swiglu) {  // the up weight: same name with "gate" -> "up"
        std::string up = argv[3];
        up.replace(up.find("gate"), 4, "up");
        const int64_t ui = gguf_find_tensor(gg, up.c_str());
        ggml_tensor * ut = ggml_get_tensor(meta, up.c_str());
        if (ui < 0 || ut->type != wt->type || ggml_nbytes(ut) != wbytes) {
            std::fprintf(stderr, "no matching %s\n", up.c_str());
            return 1;
        }
        wup.resize(wbytes);
        FILE * f = fopen(argv[2], "rb");
        fseeko(f, (off_t) (gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, ui)), SEEK_SET);
        if (fread(wup.data(), 1, wbytes, f) != wbytes) return 1;
        fclose(f);
    }

    // problem
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    uint32_t R = 1, IRC = 1, in_nb_g = 0, in_nb_r = 0, in_nb_t = 0, out_nb_g = 0, out_nb_r = 0, out_nb_t = 0;
    size_t   x_elems, out_elems;
    std::vector<int32_t> table;
    std::vector<std::vector<uint32_t>> rows_of(G);  // mmid: assignments per expert
    if (mmid) {
        R = A6; IRC = A7;
        in_nb_r = K; in_nb_t = K * IRC;
        out_nb_r = N; out_nb_t = N * R;
        x_elems = (size_t) K * IRC * T;
        out_elems = (size_t) N * R * T;
        // skewed routing: expert popularity ~ 1 / (1 + rank / 4)
        std::vector<double> wexp(G);
        const double skew = getenv("SKEW") ? atof(getenv("SKEW")) : 4.0;  // 0 = uniform
        for (uint32_t e = 0; e < G; ++e) wexp[e] = skew > 0 ? 1.0 / (1.0 + ((e * 7919u) % G) / skew) : 1.0;
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<double> wk = wexp;
            for (uint32_t r = 0; r < R; ++r) {
                std::discrete_distribution<uint32_t> dd(wk.begin(), wk.end());
                const uint32_t e = dd(rng);
                wk[e] = 0;
                rows_of[e].push_back(t * R + r);
            }
        }
        table.assign(G + (size_t) G * T, 0);
        for (uint32_t e = 0; e < G; ++e) {
            std::sort(rows_of[e].begin(), rows_of[e].end());
            table[e] = (int32_t) rows_of[e].size();
            for (size_t i = 0; i < rows_of[e].size(); ++i) table[G + (size_t) e * T + i] = (int32_t) rows_of[e][i];
        }
    } else {
        in_nb_g = A6; in_nb_t = A7;
        out_nb_t = N; out_nb_g = N * T;
        x_elems = std::max((size_t) (G - 1) * in_nb_g + (size_t) (T - 1) * in_nb_t + K, (size_t) 1);
        out_elems = (size_t) N * T * G;
    }
    std::vector<float> x(x_elems);
    const float ascale = getenv("ASCALE") ? (float) atof(getenv("ASCALE")) : 1.0f;
    for (auto & v : x) v = nd(rng) * ascale;

    // reference (f32 activations and f16-rounded activations)
    std::vector<float> ref(out_elems, 0.0f), ref16(out_elems, 0.0f);
    std::string cache_path;
    if (const char * rc = getenv("REF_CACHE")) {
        struct stat sb = {};
        stat(argv[2], &sb);
        std::string key = std::string(argv[2]) + "|" + argv[3] + "|" + mode + "|" + std::to_string(T) + "|" + std::to_string(A6) +
                          "|" + std::to_string(A7) + "|" + std::to_string(seed) + "|" + (getenv("SKEW") ? getenv("SKEW") : "4") + "|" + std::to_string(ascale) + "|stage" +
                          "|" + std::to_string((long long) sb.st_size) + "|" + std::to_string((long long) sb.st_mtime);
        cache_path = std::string(rc) + "/ref-" + std::to_string(std::hash<std::string>{}(key)) + ".bin";
    }
    bool have_ref = false;
    if (!cache_path.empty()) {
        if (FILE * f = fopen(cache_path.c_str(), "rb")) {
            have_ref = fread(ref.data(), 4, out_elems, f) == out_elems && fread(ref16.data(), 4, out_elems, f) == out_elems;
            fclose(f);
        }
    }
    const auto * tr = ggml_get_type_traits(wt->type);
    if (!have_ref) parallel_for(G, [&](size_t g) {
        std::vector<float> wf((size_t) N * K), wu(swiglu ? (size_t) N * K : 0);
        for (uint32_t n = 0; n < N; ++n) tr->to_float(wdata.data() + g * w_nb_g + (size_t) n * w_nb_n, wf.data() + (size_t) n * K, K);
        if (swiglu) for (uint32_t n = 0; n < N; ++n) tr->to_float(wup.data() + g * w_nb_g + (size_t) n * w_nb_n, wu.data() + (size_t) n * K, K);
        std::vector<std::pair<size_t, size_t>> rows;  // (input offset, output offset)
        if (mmid) {
            for (uint32_t a : rows_of[g]) {
                const uint32_t t = a / R, r = a % R;
                rows.push_back({ (size_t) t * in_nb_t + (size_t) (r % IRC) * in_nb_r, (size_t) t * out_nb_t + (size_t) r * out_nb_r });
            }
        } else {
            for (uint32_t t = 0; t < T; ++t) rows.push_back({ (size_t) g * in_nb_g + (size_t) t * in_nb_t, (size_t) g * out_nb_g + (size_t) t * out_nb_t });
        }
        std::vector<float> xh(K);
        for (auto [io, oo] : rows) {
            for (uint32_t k = 0; k < K; ++k) xh[k] = stage_f16(x[io + k]);
            for (uint32_t n = 0; n < N; ++n) {
                const float * wr = wf.data() + (size_t) n * K;
                double s = 0, s16 = 0;
                for (uint32_t k = 0; k < K; ++k) { s += (double) wr[k] * x[io + k]; s16 += (double) wr[k] * xh[k]; }
                if (swiglu) {
                    const float * ur = wu.data() + (size_t) n * K;
                    double u = 0, u16 = 0;
                    for (uint32_t k = 0; k < K; ++k) { u += (double) ur[k] * x[io + k]; u16 += (double) ur[k] * xh[k]; }
                    s = s / (1.0 + std::exp(-s)) * u; s16 = s16 / (1.0 + std::exp(-s16)) * u16;
                }
                ref[oo + n] = (float) s; ref16[oo + n] = (float) s16;
            }
        }
    });
    if (!have_ref && !cache_path.empty()) {
        const std::string tmp = cache_path + "." + std::to_string(getpid());
        if (FILE * f = fopen(tmp.c_str(), "wb")) {
            const bool ok = fwrite(ref.data(), 4, out_elems, f) == out_elems && fwrite(ref16.data(), 4, out_elems, f) == out_elems;
            fclose(f);
            if (ok) rename(tmp.c_str(), cache_path.c_str()); else unlink(tmp.c_str());
        }
    }

    if (getenv("REF_ONLY")) {
        return 0;
    }

    // GPU part: optional box lock (held until exit) and thermal refusal
    if (const char * lp = getenv("GPU_LOCK")) {
        const int fd = open(lp, O_RDWR | O_CREAT, 0644);
        if (fd < 0 || flock(fd, LOCK_EX) != 0) {
            std::fprintf(stderr, "FAIL: cannot lock %s\n", lp);
            return 1;
        }
    }
    if (const char * tm = getenv("TCTL_MAX")) {
        const int t = read_tctl();
        if (t >= atoi(tm)) {
            std::fprintf(stderr, "FAIL: Tctl %d C >= %s C, GPU part refused\n", t, tm);
            return 4;
        }
    }

    // device
    CHECK(hrx_gpu_initialize(0));
    hrx_device_t dev = nullptr;
    CHECK(hrx_gpu_device_get(0, &dev));
    char arch[64] = {};
    CHECK(hrx_device_get_property(dev, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_file(dev, co_path, "amdgpu", arch, &exe));
    char kname[96];
    const uint32_t NW = getenv("NW") ? (uint32_t) atoi(getenv("NW")) : 4;
    snprintf(kname, sizeof(kname), "hrx_prefill_%s_%s_m%u_w%u", swiglu ? "mmid_swiglu" : mmid ? "mmid" : "bmm", fmt, MT, NW);
    if (getenv("KERNEL")) snprintf(kname, sizeof(kname), "%s", getenv("KERNEL"));
    uint32_t ord = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(kname), &ord));
    hrx_stream_t st = nullptr;
    CHECK(hrx_stream_create(dev, 0, &st));
    auto alloc = [&](size_t bytes) {
        hrx_buffer_t b = nullptr;
        CHECK(hrx_buffer_allocate(st, std::max(bytes, (size_t) 4), HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_BUFFER_USAGE_DEFAULT, &b));
        return b;
    };
    hrx_buffer_t bx = alloc(x_elems * 4), bw = alloc(wbytes), bu = alloc(swiglu ? wbytes : 4), bo = alloc(out_elems * 4), bt = alloc(table.size() * 4);
    CHECK(hrx_stream_synchronize(st));
    CHECK(hrx_synchronous_h2d(dev, x.data(), bx, 0, x_elems * 4));
    CHECK(hrx_synchronous_h2d(dev, wdata.data(), bw, 0, wbytes));
    if (swiglu) CHECK(hrx_synchronous_h2d(dev, wup.data(), bu, 0, wbytes));
    if (!table.empty()) CHECK(hrx_synchronous_h2d(dev, table.data(), bt, 0, table.size() * 4));
    std::vector<float> nanfill(out_elems, NAN);
    CHECK(hrx_synchronous_h2d(dev, nanfill.data(), bo, 0, out_elems * 4));

    const uint32_t c[14] = { K, N, T, R, IRC, G, in_nb_g, in_nb_r, in_nb_t, out_nb_g, out_nb_r, out_nb_t, w_nb_g, w_nb_n };
    const uint32_t COLS = getenv("COLS") ? (uint32_t) atoi(getenv("COLS")) : (swiglu ? 16 : 32) * NW;  // columns per workgroup
    hrx_dispatch_config_t cfg = { { (N + COLS - 1) / COLS, G, mmid ? 1u : (T + MT - 1) / MT }, { 32 * NW, 1, 1 }, 32 };
    std::vector<hrx_buffer_ref_t> refs;
    refs.push_back({ bx, 0, x_elems * 4 });
    if (mmid) refs.push_back({ bt, 0, table.size() * 4 });
    refs.push_back({ bw, 0, wbytes });
    if (swiglu) refs.push_back({ bu, 0, wbytes });
    refs.push_back({ bo, 0, out_elems * 4 });
    auto run = [&] { CHECK(hrx_stream_dispatch(st, exe, ord, &cfg, c, sizeof(c), refs.data(), refs.size(), 0)); };
    run();
    CHECK(hrx_stream_synchronize(st));
    std::vector<float> out(out_elems);
    CHECK(hrx_synchronous_d2h(dev, bo, 0, out.data(), out_elems * 4));
    if (const char * dp = getenv("DUMP")) {  // raw f32 output, for a bitwise compare of two kernels
        if (FILE * f = fopen(dp, "wb")) {
            fwrite(out.data(), 4, out_elems, f);
            fclose(f);
        }
    }

    // compare per output row against the row's largest reference magnitude
    double max_err16 = 0, max_err32 = 0;
    size_t bad = 0, checked = 0;
    for (size_t r0 = 0; r0 < out_elems; r0 += N) {
        double scale = 1e-30;
        for (uint32_t n = 0; n < N; ++n) scale = std::max(scale, (double) std::fabs(ref[r0 + n]));
        for (uint32_t n = 0; n < N; ++n) {
            const double e16 = std::fabs((double) out[r0 + n] - ref16[r0 + n]) / scale;
            const double e32 = std::fabs((double) out[r0 + n] - ref[r0 + n]) / scale;
            if (!(e16 <= 2e-3)) ++bad;
            max_err16 = std::max(max_err16, std::isnan(e16) ? 1e30 : e16);
            max_err32 = std::max(max_err32, std::isnan(e32) ? 1e30 : e32);
            ++checked;
        }
    }

    // timing: wall clock over iters back-to-back dispatches, repeated 5 times, median
    std::vector<float> per;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(hrx_stream_synchronize(st));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) run();
        CHECK(hrx_stream_synchronize(st));
        const auto t1 = std::chrono::steady_clock::now();
        per.push_back((float) (std::chrono::duration<double, std::milli>(t1 - t0).count() / iters));
    }
    std::sort(per.begin(), per.end());
    const double ms   = per[per.size() / 2];
    const double rows = mmid ? (double) T * R : (double) T * G;
    const double flop = (swiglu ? 4.0 : 2.0) * rows * N * K;
    size_t used_w = 0;
    for (uint32_t g = 0; g < G; ++g) used_w += (!mmid || !rows_of[g].empty()) ? (swiglu ? 2 : 1) * (size_t) w_nb_g : 0;
    std::printf("%s %s K=%u N=%u G=%u T=%u R=%u: max_err(f16 act)=%.2e max_err(f32 act)=%.2e bad=%zu/%zu | %.3f ms "
                "(min %.3f) %.2f TFLOPS, weights %.1f GB/s\n",
                kname, argv[3], K, N, G, T, R, max_err16, max_err32, bad, checked, ms, per[0], flop / ms / 1e9,
                used_w / ms / 1e6);
    return bad == 0 ? 0 : 3;
}
