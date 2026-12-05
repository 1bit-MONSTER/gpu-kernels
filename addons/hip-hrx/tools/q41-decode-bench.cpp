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

// ggml-hrx-q41-decode-bench: standalone check + timing of kernels/q41_decode.hip on real GGUF Q4_1 tensors,
// dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-q41-decode-bench MODEL.gguf gemv   TENSOR [symbol=q41_gemv_w8r1u2]   [iters=400] [seed=1]
//   ggml-hrx-q41-decode-bench MODEL.gguf swiglu LAYER  [symbol=q41_swiglu_w32r1u1] [iters=400] [seed=1]
//
// The activation is a random f32 vector (normal, eight outliers x12) quantized on the host to block_q8_1_x4.
// References: (1) ggml's CPU vec_dot for Q4_1 x Q8_1 (ggml-cpu, the CPU backend's own kernel) on the same
// q8_1 blocks, in f32; (2) ggml's Q4_1 dequantizer x the dequantized activation in double, plus the f16
// rounding of each block's s term (the kernel, like the CPU, uses s_a = f16(d_a sum q)). Reports the
// distance to (1) in units in the last place of the CPU result and NMSE / max error against (2), requires
// 5 repeats bit-identical, checks the published q8_1_x4 output (swiglu), then times back-to-back dispatches
// cycling over copies of the weights (>= 160 MB in all, so they come from DRAM as in a model run).

#include "ggml-cpu.h"
#include "ggml.h"
#include "gguf.h"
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

struct Tensor {
    ggml_type            type = GGML_TYPE_COUNT;
    int64_t              ne0 = 0, ne1 = 0;
    std::vector<uint8_t> bytes;
};

bool read_tensor(gguf_context * g, ggml_context * meta, FILE * f, const std::string & name, Tensor & t) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    const ggml_tensor * mt = ggml_get_tensor(meta, name.c_str());
    if (id < 0 || mt == nullptr) {
        return false;
    }
    t.type = gguf_get_tensor_type(g, id);
    t.ne0  = mt->ne[0];
    t.ne1  = mt->ne[1];
    t.bytes.resize(gguf_get_tensor_size(g, id));
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    return std::fseek(f, (long) off, SEEK_SET) == 0 && std::fread(t.bytes.data(), 1, t.bytes.size(), f) == t.bytes.size();
}

// block_q8_1_x4 (per 128 values: halves d0 s0 .. d3 s3, then 128 int8) and the same values as block_q8_1
// (36 bytes per 32: d, s, 32 int8) for the CPU vec_dot. dequant: d * q per value; sdelta: s - d sum(q) per block.
void quantize(const std::vector<float> & x, std::vector<uint8_t> & x4, std::vector<uint8_t> & q81,
              std::vector<float> & dequant, std::vector<double> & sdelta) {
    const size_t k = x.size();
    x4.assign((k / 128) * 144, 0);
    q81.assign((k / 32) * 36, 0);
    dequant.resize(k);
    sdelta.resize(k / 32);
    for (size_t blk = 0; blk < k / 32; ++blk) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(x[blk * 32 + i]));
        }
        const float d   = amax / 127.0f;
        const float inv = d != 0 ? 1.0f / d : 0.0f;
        uint8_t *   grp = x4.data() + (blk / 4) * 144;
        uint8_t *   b   = q81.data() + blk * 36;
        float       sum = 0;
        for (int i = 0; i < 32; ++i) {
            const float v                = std::round(x[blk * 32 + i] * inv);
            grp[16 + 32 * (blk % 4) + i] = (uint8_t) (int8_t) v;
            b[4 + i]                     = (uint8_t) (int8_t) v;
            sum                         += v;
        }
        const ggml_fp16_t dh = ggml_fp32_to_fp16(d);
        const ggml_fp16_t sh = ggml_fp32_to_fp16(sum * d);
        std::memcpy(grp + 4 * (blk % 4), &dh, 2);
        std::memcpy(grp + 4 * (blk % 4) + 2, &sh, 2);
        std::memcpy(b, &dh, 2);
        std::memcpy(b + 2, &sh, 2);
        const float dd = ggml_fp16_to_fp32(dh);
        for (int i = 0; i < 32; ++i) {
            dequant[blk * 32 + i] = dd * (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
        }
        sdelta[blk] = (double) ggml_fp16_to_fp32(sh) - (double) dd * (double) sum;
    }
}

hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}

// Distance in f32 units in the last place of `ref` (the spacing at |ref|).
double ulps(float got, float ref) {
    const float spacing = std::nextafter(std::fabs(ref), INFINITY) - std::fabs(ref);
    return std::fabs((double) got - (double) ref) / spacing;
}

struct RowRef {
    std::vector<float>  cpu;    // ggml-cpu vec_dot
    std::vector<double> exact;  // double
};

// One Q4_1 matrix [N][K] dotted with the activation, both references.
RowRef reference(const Tensor & w, const std::vector<uint8_t> & q81, const std::vector<float> & xq,
                 const std::vector<double> & sdelta) {
    const int64_t K = w.ne0, N = w.ne1;
    const size_t  rbytes = ggml_row_size(GGML_TYPE_Q4_1, K);
    const auto *  cpu    = ggml_get_type_traits_cpu(GGML_TYPE_Q4_1);
    const auto *  tr     = ggml_get_type_traits(GGML_TYPE_Q4_1);
    RowRef        r;
    r.cpu.resize(N);
    r.exact.resize(N);
    std::vector<float> row(K);
    for (int64_t n = 0; n < N; ++n) {
        const uint8_t * src = w.bytes.data() + n * rbytes;
        cpu->vec_dot((int) K, &r.cpu[n], 0, src, 0, q81.data(), 0, 1);
        tr->to_float(src, row.data(), K);
        double a = 0;
        for (int64_t i = 0; i < K; ++i) {
            a += (double) row[i] * xq[i];
        }
        for (int64_t b = 0; b < K / 32; ++b) {
            ggml_fp16_t mh;
            std::memcpy(&mh, src + b * 20 + 2, 2);
            a += (double) ggml_fp16_to_fp32(mh) * sdelta[b];
        }
        r.exact[n] = a;
    }
    return r;
}

bool compare(const char * name, const std::vector<float> & got, const std::vector<float> & cpu,
             const std::vector<double> & exact) {
    double e2 = 0, r2 = 0, rmax = 0, emax = 0, umax = 0, csum = 0;
    size_t u0 = 0, u1 = 0, u4 = 0, ubig = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        rmax = std::fmax(rmax, std::fabs(exact[i]));
        const double e = got[i] - exact[i];
        e2 += e * e;
        r2 += exact[i] * exact[i];
        emax = std::fmax(emax, std::fabs(e));
        const double u = ulps(got[i], cpu[i]);
        umax           = std::fmax(umax, u);
        (u == 0 ? u0 : u <= 1 ? u1 : u <= 4 ? u4 : ubig)++;
        const double c = cpu[i] - exact[i];
        csum += c * c;
    }
    std::printf("  %s: vs double NMSE %.3g, max|err|/max|ref| %.3g (CPU vec_dot vs double NMSE %.3g)\n", name, e2 / r2,
                emax / rmax, csum / r2);
    std::printf("  %s: vs CPU vec_dot ulps: equal %zu, <=1 %zu, <=4 %zu, >4 %zu (max %.1f) of %zu\n", name, u0, u1, u4,
                ubig, umax, got.size());
    return e2 / r2 < 1e-10 && emax / rmax < 1e-5;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s MODEL.gguf gemv TENSOR|swiglu LAYER [symbol|-] [iters=400] [seed=1]\n", argv[0]);
        return 2;
    }
    const std::string mode   = argv[2];
    const std::string what   = argv[3];
    const bool        swiglu = mode == "swiglu";
    const std::string symbol = argc > 4 && std::strcmp(argv[4], "-") != 0 ? argv[4] :
                               swiglu                                     ? "q41_swiglu_w32r1u1" :
                                                                            "q41_gemv_w8r1u2";
    const int         iters  = argc > 5 ? std::atoi(argv[5]) : 400;
    const unsigned    seed   = argc > 6 ? (unsigned) std::atoi(argv[6]) : 1u;

    ggml_cpu_init();
    ggml_context *   meta = nullptr;
    gguf_init_params gp   = { true, &meta };
    gguf_context *   g    = gguf_init_from_file(argv[1], gp);
    FILE *           f    = std::fopen(argv[1], "rb");
    if (g == nullptr || f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    std::vector<Tensor> mats(swiglu ? 2 : 1);
    bool                ok = swiglu ? read_tensor(g, meta, f, "blk." + what + ".ffn_gate.weight", mats[0]) &&
                                          read_tensor(g, meta, f, "blk." + what + ".ffn_up.weight", mats[1]) :
                                      read_tensor(g, meta, f, what, mats[0]);
    std::fclose(f);
    gguf_free(g);
    if (!ok) {
        std::fprintf(stderr, "missing tensor(s) for %s\n", what.c_str());
        return 1;
    }
    for (const Tensor & t : mats) {
        if (t.type != GGML_TYPE_Q4_1 || t.ne0 % 256 != 0) {
            std::fprintf(stderr, "need Q4_1 with K %% 256 == 0 (got %s K=%lld)\n", ggml_type_name(t.type), (long long) t.ne0);
            return 1;
        }
    }
    const uint32_t K = (uint32_t) mats[0].ne0, N = (uint32_t) mats[0].ne1;
    std::printf("%s %s: Q4_1 K=%u N=%u (%.1f MB per matrix); symbol %s\n", mode.c_str(), what.c_str(), K, N,
                mats[0].bytes.size() / 1e6, symbol.c_str());

    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              x(K), addend(N);
    for (auto & v : x) {
        v = nd(rng);
    }
    for (int i = 0; i < 8; ++i) {
        x[rng() % K] *= 12.0f;
    }
    for (auto & v : addend) {
        v = 0.5f * nd(rng);
    }
    std::vector<uint8_t> x4, q81;
    std::vector<float>   xq;
    std::vector<double>  sdelta;
    quantize(x, x4, q81, xq, sdelta);

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t       co_size = 0;
    const void * co      = ggml::hrx::hip_code_object_data("q41_decode", gpu, &co_size);
    if (co == nullptr) {
        std::fprintf(stderr, "no q41_decode code object for %s\n", gpu);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, symbol.c_str(), &fn));
    const uint32_t waves = (uint32_t) std::atoi(symbol.c_str() + symbol.rfind("_w") + 2);
    const uint32_t rpw   = (uint32_t) std::atoi(symbol.c_str() + symbol.rfind('r') + 1);
    hrx_stream_t   stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    const size_t wbytes = mats[0].bytes.size();
    const int    copies = std::max(1, (int) ((160u << 20) / (mats.size() * wbytes)) + 1);
    std::vector<std::vector<hrx_buffer_t>> bw(copies, std::vector<hrx_buffer_t>(mats.size()));
    for (int c = 0; c < copies; ++c) {
        for (size_t m = 0; m < mats.size(); ++m) {
            bw[c][m] = device_buffer(device, wbytes);
            CHECK(hrx_synchronous_h2d(device, mats[m].bytes.data(), bw[c][m], 0, wbytes));
        }
    }
    const size_t vbytes = (size_t) N * 4, q8bytes = (size_t) (N + 127) / 128 * 144;
    hrx_buffer_t ab = device_buffer(device, x4.size());
    hrx_buffer_t rb = device_buffer(device, vbytes);
    hrx_buffer_t yb = device_buffer(device, vbytes);
    hrx_buffer_t qb = device_buffer(device, q8bytes);
    CHECK(hrx_synchronous_h2d(device, x4.data(), ab, 0, x4.size()));
    CHECK(hrx_synchronous_h2d(device, addend.data(), rb, 0, vbytes));

    struct {
        uint32_t K, N, flags;
    } c = { K, N, 0 };
    const uint32_t rows = swiglu ? 32u : waves * rpw;
    const hrx_dispatch_config_t config = { { (N + rows - 1) / rows, 1, 1 }, { 32 * waves, 1, 1 }, 32 };
    auto dispatch = [&](int copy, uint32_t flags) {
        c.flags = flags;
        if (swiglu) {
            hrx_buffer_ref_t refs[5] = { { ab, 0, x4.size() }, { bw[copy][0], 0, wbytes }, { bw[copy][1], 0, wbytes },
                                         { yb, 0, vbytes }, { qb, 0, q8bytes } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 5, 0));
        } else {
            hrx_buffer_ref_t refs[4] = { { ab, 0, x4.size() }, { bw[copy][0], 0, wbytes }, { rb, 0, vbytes },
                                         { yb, 0, vbytes } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 4, 0));
        }
    };

    std::vector<RowRef> refs;
    for (const Tensor & t : mats) {
        refs.push_back(reference(t, q81, xq, sdelta));
    }
    std::vector<float>  ref_cpu(N);
    std::vector<double> ref_exact(N);
    for (uint32_t n = 0; n < N; ++n) {
        if (swiglu) {
            const float  gc = refs[0].cpu[n], uc = refs[1].cpu[n];
            const double ge = refs[0].exact[n], ue = refs[1].exact[n];
            ref_cpu[n]      = gc / (1.0f + std::exp(-gc)) * uc;
            ref_exact[n]    = ge / (1.0 + std::exp(-ge)) * ue;
        } else {
            ref_cpu[n]   = refs[0].cpu[n];
            ref_exact[n] = refs[0].exact[n];
        }
    }

    bool                 pass = true;
    std::vector<float>   y(N), y0;
    std::vector<uint8_t> q8(q8bytes), q80;
    for (uint32_t flags : { 0u, 1u }) {
        if (swiglu && flags == 1u) {
            break;
        }
        bool identical = true;
        for (int rep = 0; rep < 5; ++rep) {
            dispatch(0, swiglu ? 1u : flags);   // swiglu: flags = publish_q8
            CHECK(hrx_stream_synchronize(stream));
            CHECK(hrx_synchronous_d2h(device, yb, 0, y.data(), vbytes));
            CHECK(hrx_synchronous_d2h(device, qb, 0, q8.data(), q8bytes));
            if (rep == 0) {
                y0 = y; q80 = q8;
            } else if (y != y0 || (swiglu && q8 != q80)) {
                identical = false;
            }
        }
        std::vector<float>  rc = ref_cpu;
        std::vector<double> re = ref_exact;
        if (flags == 1u) {
            for (uint32_t n = 0; n < N; ++n) {
                rc[n] += addend[n];
                re[n] += addend[n];
            }
        }
        pass = compare(swiglu ? "silu(Gx) * Ux" : flags ? "Wx + addend" : "Wx", y, rc, re) && pass;
        std::printf("  5 repeats bit-identical: %s\n", identical ? "yes" : "NO");
        pass = pass && identical;
    }
    if (swiglu) {
        size_t q8_bad = 0;
        for (uint32_t blk = 0; blk < N / 32; ++blk) {
            const uint8_t * grp = q8.data() + (blk / 4) * 144;
            ggml_fp16_t     dh, sh;
            std::memcpy(&dh, grp + 4 * (blk % 4), 2);
            std::memcpy(&sh, grp + 4 * (blk % 4) + 2, 2);
            const float d = ggml_fp16_to_fp32(dh);
            float amax = 0, qsum = 0;
            for (int i = 0; i < 32; ++i) {
                amax = std::fmax(amax, std::fabs(y[blk * 32 + i]));
            }
            for (int i = 0; i < 32; ++i) {
                const float q = (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
                qsum += q;
                if (std::fabs(q * d - y[blk * 32 + i]) > 0.5f * amax / 127.0f * 1.01f + amax * 2e-3f) {
                    ++q8_bad;
                }
            }
            if (std::fabs(ggml_fp16_to_fp32(sh) - qsum * d) > 1e-3f * std::fmax(1.0f, std::fabs(qsum * d))) {
                ++q8_bad;
            }
        }
        std::printf("  q8 output mismatches %zu\n", q8_bad);
        pass = pass && q8_bad == 0;
    }

    for (int i = 0; i < 20; ++i) {
        dispatch(i % copies, swiglu ? 1u : 0u);
    }
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        dispatch(i % copies, swiglu ? 1u : 0u);
    }
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall (back-to-back, %d iters over %d copies), %.1f GB/s of weights\n", us,
                iters, copies, mats.size() * wbytes / (us * 1e3));
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
