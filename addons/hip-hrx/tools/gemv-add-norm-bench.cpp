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

// ggml-hrx-gemv-add-norm-bench: standalone check + timing of kernels/gemv_add_norm_decode.hip on
// real GGUF tensors, dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-gemv-add-norm-bench MODEL.gguf [o|down] [layer=0] [iters=2000] [symbol=gemv_add_norm_w32r1] [seed=1]
//
// o: attn_output (K = 128 Hq) followed by ffn_norm; down: ffn_down followed by the next layer's
// attn_norm. Checks against a CPU reference in double (ggml's dequantizer x the dequantized q8_1
// activation, with the q8_1 s term for Q4_K mins; + residual; RMS norm x weight), checks the
// q8_1_x4 output against the f32 output, requires 5 repeats bit-identical, then times
// back-to-back dispatches cycling over copies of 8 layers' weights (>= 128 MB).

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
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
    std::vector<uint8_t> bytes;
};

bool read_tensor(gguf_context * g, FILE * f, const std::string & name, Tensor & t) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        return false;
    }
    t.type = gguf_get_tensor_type(g, id);
    t.bytes.resize(gguf_get_tensor_size(g, id));
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    return std::fseek(f, (long) off, SEEK_SET) == 0 && std::fread(t.bytes.data(), 1, t.bytes.size(), f) == t.bytes.size();
}

std::vector<uint8_t> quantize_q8_1_x4(const std::vector<float> & x, std::vector<float> & dequant) {
    const size_t         k = x.size();
    std::vector<uint8_t> q((k / 128) * 144);
    dequant.resize(k);
    for (size_t blk = 0; blk < k / 32; ++blk) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(x[blk * 32 + i]));
        }
        const float d   = amax / 127.0f;
        const float inv = d != 0 ? 1.0f / d : 0.0f;
        uint8_t *   grp = q.data() + (blk / 4) * 144;
        float       sum = 0;
        for (int i = 0; i < 32; ++i) {
            const float v                = std::round(x[blk * 32 + i] * inv);
            grp[16 + 32 * (blk % 4) + i] = (uint8_t) (int8_t) v;
            sum                         += v;
        }
        const ggml_fp16_t dh = ggml_fp32_to_fp16(d);
        const ggml_fp16_t sh = ggml_fp32_to_fp16(sum * d);
        std::memcpy(grp + 4 * (blk % 4), &dh, 2);
        std::memcpy(grp + 4 * (blk % 4) + 2, &sh, 2);
        const float dd = ggml_fp16_to_fp32(dh);
        for (int i = 0; i < 32; ++i) {
            dequant[blk * 32 + i] = dd * (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
        }
    }
    return q;
}

hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}

uint32_t format_code(ggml_type t) {
    return t == GGML_TYPE_Q6_K ? 1u : t == GGML_TYPE_Q4_1 ? 2u : 0u;
}

}  // namespace


int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [o|down] [layer=0] [iters=2000] [symbol] [seed=1]\n", argv[0]);
        return 2;
    }
    const std::string which  = argc > 2 ? argv[2] : "o";
    const int         layer  = argc > 3 ? std::atoi(argv[3]) : 0;
    const int         iters  = argc > 4 ? std::atoi(argv[4]) : 2000;
    const std::string symbol = argc > 5 && std::strcmp(argv[5], "-") != 0 ? argv[5] : "gemv_add_norm_w32r1";
    const unsigned    seed   = argc > 6 ? (unsigned) std::atoi(argv[6]) : 1u;
    // noepi: timing with the completion counters preset so that no workgroup runs the norm epilogue
    const bool        noepi  = argc > 7 && std::strcmp(argv[7], "noepi") == 0;

    gguf_init_params gp = { true, nullptr };
    gguf_context *   g  = gguf_init_from_file(argv[1], gp);
    FILE *           f  = std::fopen(argv[1], "rb");
    if (g == nullptr || f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    const std::string arch = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
    auto u32 = [&](const char * k) { return gguf_get_val_u32(g, gguf_find_key(g, (arch + k).c_str())); };
    auto f32 = [&](const char * k) { return gguf_get_val_f32(g, gguf_find_key(g, (arch + k).c_str())); };
    const uint32_t N       = u32(".embedding_length");
    const float    eps     = f32(".attention.layer_norm_rms_epsilon");
    const uint32_t n_layer = u32(".block_count");
    std::vector<int> layers = { layer };
    for (int l = 0; (int) layers.size() < 8 && l + 1 < (int) n_layer; ++l) {
        if (l != layer) {
            layers.push_back(l);
        }
    }
    const int L = (int) layers.size();
    std::vector<Tensor> wt(L), nw(L);
    for (int i = 0; i < L; ++i) {
        const std::string p  = "blk." + std::to_string(layers[i]) + ".";
        const std::string pn = "blk." + std::to_string(layers[i] + 1) + ".";
        const bool ok = which == "o" ? read_tensor(g, f, p + "attn_output.weight", wt[i]) &&
                                           read_tensor(g, f, p + "ffn_norm.weight", nw[i]) :
                                       read_tensor(g, f, p + "ffn_down.weight", wt[i]) &&
                                           read_tensor(g, f, pn + "attn_norm.weight", nw[i]);
        if (!ok) {
            std::fprintf(stderr, "missing tensors for layer %d\n", layers[i]);
            return 1;
        }
    }
    std::fclose(f);
    gguf_free(g);
    const uint32_t K = (uint32_t) (wt[0].bytes.size() / N / ggml_type_size(wt[0].type) * ggml_blck_size(wt[0].type));
    std::printf("%s %s layer %d: %s K=%u N=%u eps=%g; symbol %s\n", arch.c_str(), which.c_str(), layer,
                ggml_type_name(wt[0].type), K, N, eps, symbol.c_str());

    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              x(K), res(N);
    for (auto & v : x) {
        v = nd(rng);
    }
    for (int i = 0; i < 8; ++i) {
        x[rng() % K] *= 12.0f;
    }
    for (auto & v : res) {
        v = 0.5f * nd(rng);
    }
    std::vector<float>   xq;
    std::vector<uint8_t> act = quantize_q8_1_x4(x, xq);

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t       co_size = 0;
    const void * co      = ggml::hrx::hip_code_object_data("gemv_add_norm_decode", gpu, &co_size);
    if (co == nullptr) {
        std::fprintf(stderr, "no gemv_add_norm_decode code object for %s\n", gpu);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol.c_str()), &fn));
    const uint32_t waves = (uint32_t) std::atoi(symbol.c_str() + symbol.find("_w") + 2);
    const uint32_t rpw   = (uint32_t) std::atoi(symbol.c_str() + symbol.rfind('r') + 1);
    hrx_stream_t   stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    // Timing cycles over copies of the layers' weights, >= 128 MB in all, so they come from DRAM as
    // in a model run (the 32 MB MALL would hold a few layers).
    const int copies = std::max(1, (int) ((128u << 20) / (L * wt[0].bytes.size())) + 1);
    const int LC     = L * copies;
    std::vector<hrx_buffer_t> bw(LC), bn(LC);
    for (int j = 0; j < LC; ++j) {
        const int i = j % L;
        bw[j] = device_buffer(device, wt[i].bytes.size());
        bn[j] = device_buffer(device, nw[i].bytes.size());
        CHECK(hrx_synchronous_h2d(device, wt[i].bytes.data(), bw[j], 0, wt[i].bytes.size()));
        CHECK(hrx_synchronous_h2d(device, nw[i].bytes.data(), bn[j], 0, nw[i].bytes.size()));
    }
    const size_t vbytes = (size_t) N * 4, q8bytes = (size_t) N / 128 * 144;
    hrx_buffer_t ab = device_buffer(device, act.size());
    hrx_buffer_t rb = device_buffer(device, vbytes);
    hrx_buffer_t yb = device_buffer(device, vbytes);
    hrx_buffer_t nb = device_buffer(device, vbytes);
    hrx_buffer_t qb = device_buffer(device, q8bytes);
    const int    slots = iters + 64;
    hrx_buffer_t cb    = device_buffer(device, (size_t) slots * 4);
    std::vector<uint32_t> zeros(slots, 0);
    CHECK(hrx_synchronous_h2d(device, act.data(), ab, 0, act.size()));
    CHECK(hrx_synchronous_h2d(device, res.data(), rb, 0, vbytes));

    struct {
        uint32_t K, N, fmt, eps_bits;
    } c = { K, N, 0, 0 };
    std::memcpy(&c.eps_bits, &eps, 4);
    const hrx_dispatch_config_t config = { { N / (waves * rpw), 1, 1 }, { 32 * waves, 1, 1 }, 32 };
    auto dispatch = [&](int j, int slot) {
        const int i = j % L;
        c.fmt = format_code(wt[i].type);
        hrx_buffer_ref_t refs[8] = {
            { ab, 0, act.size() }, { bw[j], 0, wt[i].bytes.size() }, { rb, 0, vbytes }, { yb, 0, vbytes },
            { bn[j], 0, nw[i].bytes.size() }, { nb, 0, vbytes }, { qb, 0, q8bytes }, { cb, (size_t) slot * 4, 4 },
        };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 8, 0));
    };

    // reference
    const auto *        tr = ggml_get_type_traits(wt[0].type);
    const size_t        rbytes = ggml_row_size(wt[0].type, K);
    std::vector<float>  row(K), wz(K);
    std::vector<uint8_t> zrow(rbytes);
    std::vector<double> sdelta(K / 32), ry(N), rn(N);
    for (uint32_t blk = 0; blk < K / 32; ++blk) {
        ggml_fp16_t sh;
        std::memcpy(&sh, act.data() + (blk / 4) * 144 + 4 * (blk % 4) + 2, 2);
        double sx = 0;
        for (int i = 0; i < 32; ++i) {
            sx += xq[blk * 32 + i];
        }
        sdelta[blk] = ggml_fp16_to_fp32(sh) - sx;
    }
    for (uint32_t r = 0; r < N; ++r) {
        const uint8_t * src = wt[0].bytes.data() + r * rbytes;
        tr->to_float(src, row.data(), K);
        double a = 0;
        for (uint32_t i = 0; i < K; ++i) {
            a += (double) row[i] * xq[i];
        }
        if (wt[0].type == GGML_TYPE_Q4_K || wt[0].type == GGML_TYPE_Q4_1) {
            // codes zeroed: the dequantized value of each 32-value block is its min / offset term
            std::memcpy(zrow.data(), src, rbytes);
            if (wt[0].type == GGML_TYPE_Q4_1) {
                for (uint32_t b = 0; b < K / 32; ++b) {
                    std::memset(zrow.data() + b * 20 + 4, 0, 16);
                }
            } else {
                for (uint32_t b = 0; b < K / 256; ++b) {
                    std::memset(zrow.data() + b * 144 + 16, 0, 128);
                }
            }
            tr->to_float(zrow.data(), wz.data(), K);
            for (uint32_t blk = 0; blk < K / 32; ++blk) {
                a += (double) wz[blk * 32] * sdelta[blk];
            }
        }
        ry[r] = a + res[r];
    }
    double ss = 0;
    for (double v : ry) {
        ss += v * v;
    }
    const double sc = 1.0 / std::sqrt(ss / N + eps);
    const float * w = (const float *) nw[0].bytes.data();
    for (uint32_t i = 0; i < N; ++i) {
        rn[i] = ry[i] * sc * w[i];
    }

    std::vector<float>   y(N), nrm(N), y0, n0;
    std::vector<uint8_t> q8(q8bytes), q80;
    bool identical = true;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
        dispatch(0, 0);
        CHECK(hrx_stream_synchronize(stream));
        CHECK(hrx_synchronous_d2h(device, yb, 0, y.data(), vbytes));
        CHECK(hrx_synchronous_d2h(device, nb, 0, nrm.data(), vbytes));
        CHECK(hrx_synchronous_d2h(device, qb, 0, q8.data(), q8bytes));
        if (rep == 0) {
            y0 = y; n0 = nrm; q80 = q8;
        } else if (y != y0 || nrm != n0 || q8 != q80) {
            identical = false;
        }
    }
    auto cmp = [&](const char * name, const std::vector<double> & ref, const std::vector<float> & got) {
        double e2 = 0, r2 = 0, rmax = 0, emax = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            rmax = std::fmax(rmax, std::fabs(ref[i]));
            const double e = got[i] - ref[i];
            e2 += e * e;
            r2 += ref[i] * ref[i];
            emax = std::fmax(emax, std::fabs(e));
        }
        std::printf("  %s: NMSE %.3g, max|err|/max|ref| %.3g\n", name, e2 / r2, emax / rmax);
        return e2 / r2 < 1e-10 && emax / rmax < 1e-5;
    };
    const bool ok_y = cmp("y = Wx + residual", ry, y);
    const bool ok_n = cmp("normed", rn, nrm);
    size_t q8_bad = 0;
    for (uint32_t blk = 0; blk < N / 32; ++blk) {
        const uint8_t * grp = q8.data() + (blk / 4) * 144;
        ggml_fp16_t dh, sh;
        std::memcpy(&dh, grp + 4 * (blk % 4), 2);
        std::memcpy(&sh, grp + 4 * (blk % 4) + 2, 2);
        const float d = ggml_fp16_to_fp32(dh);
        float amax = 0, qsum = 0;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(nrm[blk * 32 + i]));
        }
        for (int i = 0; i < 32; ++i) {
            const float q = (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
            qsum += q;
            if (std::fabs(q * d - nrm[blk * 32 + i]) > 0.5f * amax / 127.0f * 1.01f + amax * 2e-3f) {
                ++q8_bad;
            }
        }
        if (std::fabs(ggml_fp16_to_fp32(sh) - qsum * d) > 1e-3f * std::fmax(1.0f, std::fabs(qsum * d))) {
            ++q8_bad;
        }
    }
    std::printf("  q8 output mismatches %zu; 5 repeats bit-identical: %s\n", q8_bad, identical ? "yes" : "NO");
    const bool pass = ok_y && ok_n && q8_bad == 0 && identical;

    for (int i = 0; i < 20; ++i) {
        dispatch(i % LC, iters + (i % 64));
    }
    CHECK(hrx_stream_synchronize(stream));
    std::vector<uint32_t> preset(zeros.size(), noepi ? 0x40000000u : 0u);
    CHECK(hrx_synchronous_h2d(device, preset.data(), cb, 0, preset.size() * 4));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        dispatch(i % LC, i);
    }
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing%s: %.2f us/dispatch wall (back-to-back, %d iters over %d layers), %.1f GB/s of weights\n", noepi ? " (no epilogue)" : "", us,
                iters, LC, wt[0].bytes.size() / (us * 1e3));
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
