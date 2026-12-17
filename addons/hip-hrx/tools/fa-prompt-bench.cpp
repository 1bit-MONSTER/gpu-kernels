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

// ggml-hrx-fa-prompt-bench: standalone check + timing of the prompt flash-attention kernels dispatched through HRX
// (no HIP runtime): kernels/fa_prompt_f16.hip (f16 K/V cache, head size 128) and kernels/fa_prompt_q8.hip (q8_0
// K/V cache, or q8_0 K with f16 V; head size 64, 128 or 256).
//
//   ggml-hrx-fa-prompt-bench Hq Hkv n_q n_kv [mask=causal|random|none] [iters=20] [seed=1] [refstride=0]
//   env FA_BENCH_SYM=<kernel, default fa_prompt_f16_d128>   FA_BENCH_OBJ=<code object, default: the kernel's own>
//       FA_BENCH_TQ=<query rows per workgroup>  FA_BENCH_WG=<threads>  (defaults: the kernel's registered tiling)
//       FA_BENCH_VF16=1 (q8 kernels: V stays f16, the -ctk q8_0-only cache)
//
// The kernel is looked up by name in the generated id table, which also names the code object that defines it: the
// q8 family shares one object (fa_prompt_q8: _d64, _d128, _d256, _mla), so the f16 object cannot provide it. A
// fa_prompt_q8* kernel gets q8_0 K/V (ggml's block layout: f16 scale + 32 int8, 34 bytes per 32 elements) and the
// q8 parameter block (strides in blocks, plus v_f16); the head size is the _d<N> suffix (128 when there is none).
// The reference reads the DEQUANTISED cache, so it checks the kernel's arithmetic, not the quantisation error.
//
// Layouts as llama.cpp hands them over: q f32 [D, n_q, Hq] permuted from [D, Hq, n_q] (token stride Hq*D,
// head stride D), K/V caches [D, Hkv, n_kv] (token stride Hkv*D elements), mask f16 [n_kv, n_q] (row stride
// n_kv, n_kv a multiple of 8), out f32 [D, Hq, n_q]. causal: query t sees cache cells <= n_kv - n_q + t (the
// ubatch is the tail of the cache), the rest -inf; random: N(0,1) entries with 25% -inf; none: all zero.
// Checks against a double-precision reference on every refstride-th query row (0: about 64 rows per head plus
// the last 64) for every head, requires 3 repeats bit-identical, then times back-to-back dispatches.

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
#include "hip/hip-code-objects.h"
#include "hrx-tool-device.h"  // hrx_runtime.h + the owned-group SDK mapping

#include <algorithm>
#include <cctype>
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
// ggml's q8_0 block for 32 floats: amax / 127 as the f16 scale, round-to-nearest int8 (ggml_quantize_row_q8_0).
void quantize_q8_0(const float * x, uint8_t * blk) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[i]));
    const float       d  = amax / 127.0f;
    const float       id = d != 0.0f ? 1.0f / d : 0.0f;
    const ggml_fp16_t dh = ggml_fp32_to_fp16(d);
    std::memcpy(blk, &dh, 2);
    for (int i = 0; i < 32; ++i) blk[2 + i] = (uint8_t) (int8_t) std::lround(x[i] * id);
}

hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr, "usage: %s Hq Hkv n_q n_kv [mask=causal|random|none] [iters=20] [seed=1] [refstride=0]\n",
                     argv[0]);
        return 2;
    }
    const uint32_t    Hq = std::atoi(argv[1]), Hkv = std::atoi(argv[2]), n_q = std::atoi(argv[3]), n_kv = std::atoi(argv[4]);
    const std::string mode   = argc > 5 ? argv[5] : "causal";
    const int         iters  = argc > 6 ? std::atoi(argv[6]) : 20;
    const unsigned    seed   = argc > 7 ? std::atoi(argv[7]) : 1;
    uint32_t          stride = argc > 8 ? std::atoi(argv[8]) : 0;
    const char *      sym    = std::getenv("FA_BENCH_SYM") ? std::getenv("FA_BENCH_SYM") : "fa_prompt_f16_d128";
    const std::string name   = sym;
    const bool        q8     = name.rfind("fa_prompt_q8", 0) == 0;
    const bool        q8w    = name.rfind("fa_prompt_q8w", 0) == 0;
    const bool        v_f16  = q8 && std::getenv("FA_BENCH_VF16") && std::atoi(std::getenv("FA_BENCH_VF16")) != 0;
    // head size from the _d<N> suffix; the f16 kernel is head 128 only
    uint32_t D = 128;
    if (const size_t at = name.rfind("_d"); at != std::string::npos && at + 2 < name.size() &&
                                           std::isdigit((unsigned char) name[at + 2])) {
        D = std::atoi(name.c_str() + at + 2);
    }
    if (name.find("_mla") != std::string::npos) {
        std::fprintf(stderr, "%s: MLA (576-wide q/k, 512-wide v) is not benchable here\n", sym);
        return 2;
    }
    if ((D != 64 && D != 128 && D != 256) || (!q8 && D != 128)) {
        std::fprintf(stderr, "%s: head size %u is not benchable here (f16: 128; q8: 64, 128, 256)\n", sym, D);
        return 2;
    }
    // the registered tiling (dispatch-hip-fa-decode.cpp, dispatch-hip-fa-prompt-f16.cpp): the f16 kernel and the
    // WMMA q8w d128 body take 128 query rows on 256 threads; the scalar q8 bodies take 32/256 for d64 and d128
    // (engine#2502 moved d128 back to the scalar body) and 8/128 for d256
    const uint32_t tq_def = !q8 || q8w ? 128 : D == 64 || D == 128 ? 32 : 8;
    const uint32_t wg_def = !q8 || D != 256 ? 256 : 128;
    const uint32_t TQ     = std::getenv("FA_BENCH_TQ") ? std::atoi(std::getenv("FA_BENCH_TQ")) : tq_def;
    const uint32_t WG     = std::getenv("FA_BENCH_WG") ? std::atoi(std::getenv("FA_BENCH_WG")) : wg_def;
    const char *   obj    = std::getenv("FA_BENCH_OBJ") ? std::getenv("FA_BENCH_OBJ") : ggml::hrx::addon_kernel_code_object(sym);
    if (obj == nullptr) {
        std::fprintf(stderr, "FA_BENCH_SYM=%s is not an add-on kernel (kernels/hrx_kernel_names.txt); set FA_BENCH_OBJ\n", sym);
        return 2;
    }
    if (Hkv == 0 || Hq % Hkv != 0 || n_kv % 8 != 0 || n_q == 0 || n_kv < n_q) {
        std::fprintf(stderr, "need Hq %% Hkv == 0, n_kv %% 8 == 0, 1 <= n_q <= n_kv\n");
        return 2;
    }
    if (stride == 0) {
        stride = std::max(1u, n_q / 64);
    }
    const uint32_t G     = Hq / Hkv;
    const float    scale = 1.0f / std::sqrt((float) D);
    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(0.0f, 1.0f);
    std::vector<float> q((size_t) n_q * Hq * D);
    for (auto & x : q) x = nd(rng) * 2.0f;
    const size_t          row = (size_t) Hkv * D;
    // kf / vf: the cache values the kernel reads (after the f16 or q8_0 round trip), which the reference uses
    std::vector<float>    kf((size_t) n_kv * row), vf((size_t) n_kv * row);
    std::vector<uint16_t> kc, vc, mask((size_t) n_q * n_kv);
    std::vector<uint8_t>  kq, vq;  // q8_0 blocks, 34 bytes per 32 elements, the same [D, Hkv, n_kv] order
    auto make_cache = [&](std::vector<float> & f, std::vector<uint16_t> & h, std::vector<uint8_t> & qb, bool as_q8) {
        for (auto & x : f) x = nd(rng);
        if (as_q8) {
            qb.resize(f.size() / 32 * 34);
            for (size_t b = 0; b < f.size() / 32; ++b) {
                quantize_q8_0(&f[b * 32], &qb[b * 34]);
                ggml_fp16_t s;
                std::memcpy(&s, &qb[b * 34], 2);
                const float d = ggml_fp16_to_fp32(s);
                for (int i = 0; i < 32; ++i) f[b * 32 + i] = d * (float) (int8_t) qb[b * 34 + 2 + i];
            }
        } else {
            h.resize(f.size());
            for (size_t i = 0; i < f.size(); ++i) {
                h[i] = ggml_fp32_to_fp16(f[i]);
                f[i] = ggml_fp16_to_fp32(h[i]);
            }
        }
    };
    make_cache(kf, kc, kq, q8);
    make_cache(vf, vc, vq, q8 && !v_f16);
    const uint32_t past = n_kv - n_q;
    for (uint32_t t = 0; t < n_q; ++t) {
        for (uint32_t j = 0; j < n_kv; ++j) {
            float m = 0.0f;
            if (mode == "causal") {
                m = j <= past + t ? 0.0f : -INFINITY;
            } else if (mode == "random") {
                m = ud(rng) < 0.25f ? -INFINITY : nd(rng);
            }
            mask[(size_t) t * n_kv + j] = ggml_fp32_to_fp16(m);
        }
    }

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t co_size = 0;
    // FA_BENCH_SYM names any add-on kernel, so load the code object that DEFINES that symbol (resolved above, before
    // the device is touched) instead of a hard-coded stem: with the stem fixed to fa_prompt_f16, every other name (the
    // whole q8 family included) failed hrx_executable_lookup_export_by_name and read as a missing kernel.
    const void * co = ggml::hrx::hip_code_object_data(obj, gpu, &co_size);
    if (co == nullptr) {
        std::fprintf(stderr, "no %s code object for %s\n", obj, gpu);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(sym), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    const void * kdata = q8 ? (const void *) kq.data() : (const void *) kc.data();
    const void * vdata = q8 && !v_f16 ? (const void *) vq.data() : (const void *) vc.data();
    const size_t kbytes = q8 ? kq.size() : kc.size() * 2, vbytes = q8 && !v_f16 ? vq.size() : vc.size() * 2;
    const size_t qbytes = q.size() * 4, mbytes = mask.size() * 2, obytes = q.size() * 4;
    hrx_buffer_t qb = device_buffer(device, qbytes), kb = device_buffer(device, kbytes), vb = device_buffer(device, vbytes);
    hrx_buffer_t mb = device_buffer(device, mbytes), ob = device_buffer(device, obytes);
    CHECK(hrx_synchronous_h2d(device, q.data(), qb, 0, qbytes));
    CHECK(hrx_synchronous_h2d(device, kdata, kb, 0, kbytes));
    CHECK(hrx_synchronous_h2d(device, vdata, vb, 0, vbytes));
    CHECK(hrx_synchronous_h2d(device, mask.data(), mb, 0, mbytes));

    // f16 kernel: strides in elements (12 parameters). q8 kernels: K (and q8 V) strides in 34-byte blocks, f16 V in
    // elements, then v_f16 (13 parameters), as match_fa_prompt_q8 hands them over.
    const uint32_t kblk = D / 32;
    struct {
        uint32_t n_kv, n_q, Hq, Hkv, scale_bits, q_row, q_head, k_row, k_head, v_row, v_head, mask_row, v_f16;
    } c = { n_kv, n_q, Hq, Hkv, 0, Hq * D, D, (uint32_t) row, D, (uint32_t) row, D, n_kv, v_f16 ? 1u : 0u };
    if (q8) {
        c.k_row  = Hkv * kblk;
        c.k_head = kblk;
        if (!v_f16) {
            c.v_row  = Hkv * kblk;
            c.v_head = kblk;
        }
    }
    const size_t param_bytes = q8 ? sizeof(c) : sizeof(c) - sizeof(uint32_t);
    std::memcpy(&c.scale_bits, &scale, 4);
    const uint32_t              tiles  = (n_q + TQ - 1) / TQ;
    const hrx_dispatch_config_t config = { { Hq * tiles, 1, 1 }, { WG, 1, 1 }, 32 };
    auto                        dispatch = [&]() {
        hrx_buffer_ref_t refs[5] = { { qb, 0, qbytes }, { kb, 0, kbytes }, { vb, 0, vbytes }, { mb, 0, mbytes }, { ob, 0, obytes } };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, param_bytes, refs, 5, 0));
    };

    std::vector<float> o(q.size()), o0;
    bool               identical = true;
    for (int rep = 0; rep < 3; ++rep) {
        std::vector<float> poison(q.size(), std::nanf(""));
        CHECK(hrx_synchronous_h2d(device, poison.data(), ob, 0, obytes));
        dispatch();
        CHECK(hrx_stream_synchronize(stream));
        CHECK(hrx_synchronous_d2h(device, ob, 0, o.data(), obytes));
        if (rep == 0) {
            o0 = o;
        } else if (std::memcmp(o.data(), o0.data(), obytes) != 0) {
            identical = false;
        }
    }

    // reference on the sampled rows (every head), plus the last 64 rows
    double   e2 = 0, r2 = 0, emax = 0, rmax = 0;
    size_t   rows_checked = 0, nonfinite = 0;
    std::vector<double> sc(n_kv);
    for (uint32_t t = 0; t < n_q; ++t) {
        if (t % stride != 0 && t + 64 < n_q) {
            continue;
        }
        ++rows_checked;
        for (uint32_t h = 0; h < Hq; ++h) {
            const uint32_t kvh = h / G;
            const float *  qr  = &q[((size_t) t * Hq + h) * D];
            double         m   = -INFINITY;
            for (uint32_t j = 0; j < n_kv; ++j) {
                const float mv = ggml_fp16_to_fp32(mask[(size_t) t * n_kv + j]);
                if (mv == -INFINITY) {
                    sc[j] = -INFINITY;
                    continue;
                }
                double d = 0;
                for (uint32_t i = 0; i < D; ++i) d += (double) qr[i] * kf[j * row + kvh * D + i];
                sc[j] = d * scale + mv;
                m     = std::max(m, sc[j]);
            }
            double l = 0;
            for (uint32_t j = 0; j < n_kv; ++j) {
                sc[j] = sc[j] == -INFINITY ? 0.0 : std::exp(sc[j] - m);
                l += sc[j];
            }
            for (uint32_t i = 0; i < D; ++i) {
                double acc = 0;
                for (uint32_t j = 0; j < n_kv; ++j) {
                    if (sc[j] != 0.0) acc += sc[j] * vf[j * row + kvh * D + i];
                }
                const double ref = l > 0 ? acc / l : 0.0;
                const float  got = o[((size_t) t * Hq + h) * D + i];
                if (!std::isfinite(got)) {
                    ++nonfinite;
                    continue;
                }
                const double e = got - ref;
                e2 += e * e;
                r2 += ref * ref;
                emax = std::max(emax, std::fabs(e));
                rmax = std::max(rmax, std::fabs(ref));
            }
        }
    }
    const double nmse = r2 > 0 ? e2 / r2 : e2;
    std::printf("%s (%s, D=%u, %s K/%s V, TQ=%u WG=%u) Hq=%u Hkv=%u n_q=%u n_kv=%u mask=%s: rows checked %zu/%u, NMSE %.3g, max|err|/max|ref| %.3g, "
                "non-finite %zu, 3 repeats bit-identical: %s\n",
                sym, obj, D, q8 ? "q8_0" : "f16", q8 && !v_f16 ? "q8_0" : "f16", TQ, WG, Hq, Hkv, n_q, n_kv, mode.c_str(), rows_checked, n_q, nmse, rmax > 0 ? emax / rmax : emax, nonfinite,
                identical ? "yes" : "NO");
    // f16 q and f16 P in the products: NMSE ~1e-6 measured on random data
    const bool pass = nmse < 2e-5 && (rmax > 0 ? emax / rmax : emax) < 2e-2 && nonfinite == 0 && identical;

    for (int i = 0; i < 3; ++i) dispatch();
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) dispatch();
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    // useful work: causal counts the unmasked (q, kv) pairs only
    double pairs = (double) n_q * n_kv;
    if (mode == "causal") pairs = (double) n_q * past + (double) n_q * (n_q + 1) / 2.0;
    const double tflops = 4.0 * pairs * D * Hq / (us * 1e-6) / 1e12;
    std::printf("timing: %.1f us/dispatch wall (median-free mean of %d back-to-back), %.2f TFLOPS of unmasked work\n", us,
                iters, tflops);
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
