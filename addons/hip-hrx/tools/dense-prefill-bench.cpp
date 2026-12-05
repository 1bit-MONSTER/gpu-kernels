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

// dense-prefill-bench: runs the kernels/hrx_dense_prefill.hip GEMMs through libhrx on real GGUF weight
// tensors, checks them against a CPU reference built from ggml's own dequantizer (to_float, f16-rounded
// activations, double sums) and times them (wall clock around back-to-back dispatches, median of 5).
//
//   ggml-hrx-dense-prefill-bench <code-object> <model.gguf> <tensor> mm|swiglu <tokens>[,<tokens>...] [m_tile] [waves] [fragments] [iters]
//
// swiglu: <tensor> is the gate weight; the up weight is the same name with "gate" -> "up".
// Environment: R64=1 (Q4_K in the resident q4k-packed-k256-row64 layout), BIAS=1 / RESID=1 (mm epilogue),
// KERNEL (export name; default hrx_dp_<mode>_<fmt>[_r64]_m<m_tile>_w<waves>_f<fragments>), SEED, TOL (default 3e-3 of the
// row's largest reference magnitude), GROUP (comma list of group_m values = row tiles per raster group, timed interleaved; default 0 = plain order),
// REFSTRIDE (check every REFSTRIDE-th token plus the last 2 * m_tile tokens against the CPU reference; default 1 =
// all; the reference is O(T N K) on the CPU). Exit 0 when every token count matches.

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
        case GGML_TYPE_Q4_K: return "q4_k";
        case GGML_TYPE_Q5_K: return "q5_k";
        case GGML_TYPE_Q6_K: return "q6_k";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_IQ4_XS: return "iq4_xs";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        case GGML_TYPE_Q3_K: return "q3_k";
        case GGML_TYPE_IQ3_S: return "iq3_s";
        case GGML_TYPE_NVFP4: return "nvfp4";
        case GGML_TYPE_Q2_0: return "q2_0";
        case GGML_TYPE_PQ2_0: return "pq2_0";
        case GGML_TYPE_Q4_1: return "q4_1";
        case GGML_TYPE_Q4_0: return "q4_0";
        default: return nullptr;
    }
}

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

static std::vector<uint8_t> read_tensor(const char * path, gguf_context * gg, int64_t ti, size_t bytes) {
    std::vector<uint8_t> d(bytes);
    FILE * f = fopen(path, "rb");
    fseeko(f, (off_t) (gguf_get_data_offset(gg) + gguf_get_tensor_offset(gg, ti)), SEEK_SET);
    if (fread(d.data(), 1, bytes, f) != bytes) {
        std::fprintf(stderr, "short read\n");
        std::exit(1);
    }
    fclose(f);
    return d;
}

// HRX's q4k-packed-k256-row64 layout (runtime/host-memory.cpp materialize_q4_k_packed_k256_row64)
static std::vector<uint8_t> to_r64(const std::vector<uint8_t> & in, size_t rows, size_t K) {
    const size_t blocks = K / 256, fields = 9;
    std::vector<uint8_t> out(in.size());
    for (size_t g = 0; g < rows / 64; ++g)
        for (size_t b = 0; b < blocks; ++b)
            for (size_t f = 0; f < fields; ++f)
                for (size_t l = 0; l < 64; ++l)
                    std::memcpy(out.data() + (((g * blocks + b) * fields + f) * 64 + l) * 16,
                                in.data() + (((g * 64 + l) * blocks + b) * fields + f) * 16, 16);
    return out;
}

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: see header\n");
        return 2;
    }
    const char *      co_path = argv[1];
    const std::string mode    = argv[4];
    const bool        swiglu  = mode == "swiglu";
    std::vector<uint32_t> Ts;
    for (const char * p = argv[5]; *p;) {
        Ts.push_back((uint32_t) strtoul(p, (char **) &p, 10));
        if (*p == ',') ++p;
    }
    uint32_t       MT    = argc > 6 ? (uint32_t) atoi(argv[6]) : 64;
    uint32_t       NW    = argc > 7 ? (uint32_t) atoi(argv[7]) : 4;
    uint32_t       NFW   = argc > 8 ? (uint32_t) atoi(argv[8]) : 2;
    if (const char * kn = getenv("KERNEL")) {  // the tile comes from the name: ..._m<MT>_w<NW>_f<NF>...
        const char * t = strstr(kn, "_m");
        while (t && sscanf(t, "_m%u_w%u_f%u", &MT, &NW, &NFW) != 3) t = strstr(t + 1, "_m");
    }
    const int      iters = argc > 9 ? atoi(argv[9]) : 20;
    const uint32_t seed  = getenv("SEED") ? (uint32_t) atoi(getenv("SEED")) : 1;
    const bool     r64   = getenv("R64") && atoi(getenv("R64"));
    const bool     use_bias  = getenv("BIAS") && atoi(getenv("BIAS"));
    const bool     use_resid = getenv("RESID") && atoi(getenv("RESID"));
    const double   tol   = getenv("TOL") ? atof(getenv("TOL")) : 3e-3;
    std::vector<uint32_t> groups;  // GROUP=a,b,...: group_m values, timed interleaved
    for (const char * g = getenv("GROUP") ? getenv("GROUP") : "0"; *g;) {
        groups.push_back((uint32_t) strtoul(g, (char **) &g, 10));
        if (*g == ',') ++g; else if (*g) break;
    }
    const uint32_t refstride = getenv("REFSTRIDE") ? std::max(1, atoi(getenv("REFSTRIDE"))) : 1;

    ggml_context *   meta = nullptr;
    gguf_init_params gp   = { true, &meta };
    gguf_context *   gg   = gguf_init_from_file(argv[2], gp);
    if (!gg) return 1;
    const int64_t ti = gguf_find_tensor(gg, argv[3]);
    if (ti < 0) {
        std::fprintf(stderr, "no tensor %s\n", argv[3]);
        return 1;
    }
    ggml_tensor * wt  = ggml_get_tensor(meta, argv[3]);
    const char *  fmt = fmt_name(wt->type);
    if (!fmt || wt->ne[2] != 1) {
        std::fprintf(stderr, "unsupported tensor type %s / shape\n", ggml_type_name(wt->type));
        return 1;
    }
    const uint32_t K = (uint32_t) wt->ne[0], N = (uint32_t) wt->ne[1];
    const size_t   wbytes = ggml_nbytes(wt);
    const uint32_t w_nb_n = (uint32_t) wt->nb[1];
    std::vector<uint8_t> wdata = read_tensor(argv[2], gg, ti, wbytes), wup;
    if (swiglu) {
        std::string up = argv[3];
        up.replace(up.find("gate"), 4, "up");
        const int64_t ui = gguf_find_tensor(gg, up.c_str());
        ggml_tensor * ut = ui >= 0 ? ggml_get_tensor(meta, up.c_str()) : nullptr;
        if (!ut || ut->type != wt->type || ggml_nbytes(ut) != wbytes) {
            std::fprintf(stderr, "no matching %s of the same type\n", up.c_str());
            return 1;
        }
        wup = read_tensor(argv[2], gg, ui, wbytes);
    }
    if (r64 && wt->type != GGML_TYPE_Q4_K) {
        std::fprintf(stderr, "R64 needs Q4_K\n");
        return 1;
    }

    // dequantized weights (f32) for the reference
    const auto * tr = ggml_get_type_traits(wt->type);
    std::vector<float> wf((size_t) N * K), wu(swiglu ? (size_t) N * K : 0);
    parallel_for(N, [&](size_t n) {
        tr->to_float(wdata.data() + n * w_nb_n, wf.data() + n * K, K);
        if (swiglu) tr->to_float(wup.data() + n * w_nb_n, wu.data() + n * K, K);
    });
    if (getenv("REF16W") && atoi(getenv("REF16W"))) {  // reference with f16-rounded weights
        for (auto & v : wf) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
        for (auto & v : wu) v = ggml_fp16_to_fp32(ggml_fp32_to_fp16(v));
    }
    std::vector<uint8_t> wdev = r64 ? to_r64(wdata, N, K) : wdata;
    std::vector<uint8_t> udev = swiglu ? (r64 ? to_r64(wup, N, K) : wup) : std::vector<uint8_t>();

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t dev = nullptr;
    CHECK(hrx_gpu_device_get(0, &dev));
    char arch[64] = {};
    CHECK(hrx_device_get_property(dev, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_file(dev, co_path, "amdgpu", arch, &exe));
    char kname[128];
    snprintf(kname, sizeof(kname), "hrx_dp_%s_%s%s_m%u_w%u_f%u", swiglu ? "swiglu" : "mm", fmt, r64 ? "_r64" : "", MT, NW, NFW);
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
    // Timing lines emitted across all shapes. A run that emits none measured nothing; the check
    // after the loop turns that into a failure instead of an empty but successful report.
    size_t printed = 0;

    // An empty shape list is the plainest "nothing to measure" there is, and it used to SEGFAULT here:
    // dereferencing max_element of an empty vector is undefined, and it happened before any timing
    // line could be emitted -- so #94's "a run that prints no timing fails" guard was unreachable for
    // this input (measured 2026-11-15: `mm "" 64 4 2` -> rc 139). Return the same code the guard uses.
    if (Ts.empty()) {
        std::fprintf(stderr, "%s: no shape to measure (empty token list); nothing was run\n", argv[0]);
        return 4;
    }
    const uint32_t Tmax = *std::max_element(Ts.begin(), Ts.end());
    hrx_buffer_t bw = alloc(wbytes), bu = alloc(swiglu ? wbytes : 4);
    hrx_buffer_t bx = alloc((size_t) Tmax * K * 2), bo = alloc((size_t) Tmax * N * 4), bo16 = alloc((size_t) Tmax * N * 2);
    hrx_buffer_t bb = alloc((size_t) N * 4), br = alloc((size_t) Tmax * N * 4);
    CHECK(hrx_stream_synchronize(st));
    CHECK(hrx_synchronous_h2d(dev, wdev.data(), bw, 0, wbytes));
    if (swiglu) CHECK(hrx_synchronous_h2d(dev, udev.data(), bu, 0, wbytes));

    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> bias(N), resid((size_t) Tmax * N);
    for (auto & v : bias) v = nd(rng);
    for (auto & v : resid) v = nd(rng);
    CHECK(hrx_synchronous_h2d(dev, bias.data(), bb, 0, (size_t) N * 4));

    const uint32_t COLS = 16 * NFW * NW;
    int fails = 0;
    for (const uint32_t T : Ts) {
        std::vector<ggml_fp16_t> xh((size_t) T * K);
        std::vector<float>       xr((size_t) T * K);
        for (size_t i = 0; i < xh.size(); ++i) {
            xh[i] = ggml_fp32_to_fp16(nd(rng));
            xr[i] = ggml_fp16_to_fp32(xh[i]);
        }
        std::vector<float> ref((size_t) T * N);
        auto checked = [&](uint32_t t) { return t % refstride == 0 || t + 2 * MT >= T; };
        parallel_for(T, [&](size_t t) {
            if (!checked((uint32_t) t)) return;
            const float * xx = xr.data() + t * K;
            for (uint32_t n = 0; n < N; ++n) {
                const float * wr = wf.data() + (size_t) n * K;
                double s = 0;
                for (uint32_t k = 0; k < K; ++k) s += (double) wr[k] * xx[k];
                if (swiglu) {
                    const float * ur = wu.data() + (size_t) n * K;
                    double u = 0;
                    for (uint32_t k = 0; k < K; ++k) u += (double) ur[k] * xx[k];
                    s = s / (1.0 + std::exp(-s)) * u;
                } else {
                    if (use_bias) s += bias[n];
                    if (use_resid) s += resid[t * N + n];
                }
                ref[t * N + n] = (float) s;
            }
        });
        CHECK(hrx_synchronous_h2d(dev, xh.data(), bx, 0, (size_t) T * K * 2));
        CHECK(hrx_synchronous_h2d(dev, resid.data(), br, 0, (size_t) T * N * 4));
        hrx_dispatch_config_t cfg = { { (T + MT - 1) / MT, (N + COLS - 1) / COLS, 1 }, { 32 * NW, 1, 1 }, 32 };
        std::vector<hrx_buffer_ref_t> refs;
        std::vector<uint32_t>         c0 = { K, N, T, K, N, w_nb_n };
        if (swiglu) {
            refs = { { bx, 0, (size_t) T * K * 2 }, { bw, 0, wbytes }, { bu, 0, wbytes }, { bo, 0, (size_t) T * N * 4 },
                     { bo16, 0, (size_t) T * N * 2 } };
        } else {
            refs = { { bx, 0, (size_t) T * K * 2 }, { bw, 0, wbytes }, { bb, 0, (size_t) N * 4 }, { br, 0, (size_t) T * N * 4 },
                     { bo, 0, (size_t) T * N * 4 } };
            c0.push_back(use_bias ? 1 : 0);
            c0.push_back(use_resid ? 1 : 0);
        }
        auto run = [&](uint32_t group_m) {
            std::vector<uint32_t> c = c0;
            c.push_back(group_m);
            c.push_back(0);  // xs_log2: x is uploaded unscaled
            CHECK(hrx_stream_dispatch(st, exe, ord, &cfg, c.data(), c.size() * 4, refs.data(), refs.size(), 0));
        };
        std::vector<double> errs(groups.size());
        std::vector<size_t> bads(groups.size()), bad16s(groups.size());
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            std::vector<float> nanfill((size_t) T * N, NAN);
            CHECK(hrx_synchronous_h2d(dev, nanfill.data(), bo, 0, (size_t) T * N * 4));
            run(groups[gi]);
            CHECK(hrx_stream_synchronize(st));
            std::vector<float> out((size_t) T * N);
            CHECK(hrx_synchronous_d2h(dev, bo, 0, out.data(), out.size() * 4));
            std::vector<ggml_fp16_t> out16;
            if (swiglu) {
                out16.resize((size_t) T * N);
                CHECK(hrx_synchronous_d2h(dev, bo16, 0, out16.data(), out16.size() * 2));
            }
            double max_err = 0;
            size_t bad = 0, bad16 = 0;
            for (uint32_t t = 0; t < T; ++t) {
                if (!checked(t)) continue;
                double scale = 1e-30;
                for (uint32_t n = 0; n < N; ++n) scale = std::max(scale, (double) std::fabs(ref[(size_t) t * N + n]));
                for (uint32_t n = 0; n < N; ++n) {
                    const size_t i = (size_t) t * N + n;
                    const double e = std::fabs((double) out[i] - ref[i]) / scale;
                    if (!(e <= tol)) ++bad;
                    max_err = std::max(max_err, std::isnan(e) ? 1e30 : e);
                    // the f16 copy holds out * 2^-6 (kXs in the kernel); only swiglu writes one, so mm never reads
                    // out16 (it is empty there: reading it was the SIGSEGV every mm run of this bench hit)
                    if (swiglu) {
                        const float o16 = ggml_fp16_to_fp32(out16[i]) * 64.0f;
                        if (!(std::fabs(o16 - out[i]) <= std::fabs(out[i]) * 1e-3f + 64e-7f)) {
                            if (bad16++ == 0) std::printf("  f16 copy mismatch t=%u n=%u: %g vs %g\n", t, n, o16, out[i]);
                        }
                    }
                }
            }
            errs[gi] = max_err;
            bads[gi] = bad;
            bad16s[gi] = bad16;
        }
        // timing: the groups interleaved per repetition, median of 5
        std::vector<std::vector<float>> per(groups.size());
        for (int rep = 0; rep < 5; ++rep) {
            for (size_t gi = 0; gi < groups.size(); ++gi) {
                CHECK(hrx_stream_synchronize(st));
                const auto t0 = std::chrono::steady_clock::now();
                for (int i = 0; i < iters; ++i) run(groups[gi]);
                CHECK(hrx_stream_synchronize(st));
                const auto t1 = std::chrono::steady_clock::now();
                per[gi].push_back((float) (std::chrono::duration<double, std::milli>(t1 - t0).count() / iters));
            }
        }
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            std::sort(per[gi].begin(), per[gi].end());
            const double ms   = per[gi][per[gi].size() / 2];
            const double flop = (swiglu ? 4.0 : 2.0) * T * (double) N * K;
            std::printf("%s G%u %s K=%u N=%u T=%u: max_err=%.2e bad=%zu%s | %.3f ms %.2f TFLOPS\n", kname, groups[gi], argv[3], K,
                        N, T, errs[gi], bads[gi], swiglu ? (bad16s[gi] ? " BAD_F16_COPY" : " f16ok") : "", ms, flop / ms / 1e9);
            ++printed;
            if (bads[gi] || bad16s[gi]) ++fails;
        }
    }
    // A run that printed no timing line measured nothing. It used to exit 0, so a script that
    // checks exit codes read an absent measurement as a pass -- and a requested tile that the
    // bench could not produce looked exactly like a fast one (addons/hip-hrx/README.md, item 3).
    if (printed == 0) {
        std::fprintf(stderr, "%s: no measurement produced (kernel %s): the requested tile/shape ran nothing\n",
                     argv[0], kname);
        return 4;
    }
    return fails == 0 ? 0 : 3;
}
