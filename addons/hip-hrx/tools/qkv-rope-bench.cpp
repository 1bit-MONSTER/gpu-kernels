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

// ggml-hrx-qkv-rope-bench: standalone check + timing of kernels/qkv_rope_decode.hip on real GGUF
// tensors, dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-qkv-rope-bench MODEL.gguf [layer=0] [iters=400] [symbol=qkv_rope_decode_w32r1] [pos=37] [seed=1]
//
// Checks layer `layer` against a CPU reference in double: ggml's dequantizer for Wq/Wk/Wv times the
// dequantized q8_1 activation (with the q8_1 s term the Q4_K kernel uses for its min term), RMS
// norm per head, NEOX rope with the CPU's running-product theta. Checks q_out, the written K and V
// cache rows and that no other cache row changed. Repeats the dispatch 5 times and requires
// bit-identical outputs. Then times back-to-back dispatches cycling over copies of 8 layers' weights (>= 128 MB).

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
        std::fprintf(stderr, "usage: %s MODEL.gguf [layer=0] [iters=400] [symbol] [pos=37] [seed=1]\n", argv[0]);
        return 2;
    }
    const int          layer  = argc > 2 ? std::atoi(argv[2]) : 0;
    const int          iters  = argc > 3 ? std::atoi(argv[3]) : 400;
    const std::string  symbol = argc > 4 && std::strcmp(argv[4], "-") != 0 ? argv[4] : "qkv_rope_decode_w32r1";
    const int32_t      pos    = argc > 5 ? std::atoi(argv[5]) : 37;
    const unsigned     seed   = argc > 6 ? (unsigned) std::atoi(argv[6]) : 1u;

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
    const uint32_t K   = u32(".embedding_length");
    const uint32_t Hq  = u32(".attention.head_count");
    const uint32_t Hkv = u32(".attention.head_count_kv");
    const float    eps = f32(".attention.layer_norm_rms_epsilon");
    const float    base = f32(".rope.freq_base");
    const uint32_t D   = 128;
    const uint32_t n_layer = u32(".block_count");

    // Layers: `layer` first (checked), then up to 7 more for timing.
    std::vector<int> layers = { layer };
    for (int l = 0; (int) layers.size() < 8 && l < (int) n_layer; ++l) {
        if (l != layer) {
            layers.push_back(l);
        }
    }
    const int L = (int) layers.size();
    std::vector<Tensor> wq(L), wk(L), wv(L), qn(L), kn(L);
    for (int i = 0; i < L; ++i) {
        const std::string p = "blk." + std::to_string(layers[i]) + ".";
        if (!read_tensor(g, f, p + "attn_q.weight", wq[i]) || !read_tensor(g, f, p + "attn_k.weight", wk[i]) ||
            !read_tensor(g, f, p + "attn_v.weight", wv[i]) || !read_tensor(g, f, p + "attn_q_norm.weight", qn[i]) ||
            !read_tensor(g, f, p + "attn_k_norm.weight", kn[i])) {
            std::fprintf(stderr, "missing tensors in layer %d\n", layers[i]);
            return 1;
        }
    }
    std::fclose(f);
    gguf_free(g);
    std::printf("%s K=%u Hq=%u Hkv=%u eps=%g base=%g layer %d: q %s k %s v %s; symbol %s pos %d\n", arch.c_str(), K, Hq,
                Hkv, eps, base, layer, ggml_type_name(wq[0].type), ggml_type_name(wk[0].type),
                ggml_type_name(wv[0].type), symbol.c_str(), pos);

    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              x(K);
    for (auto & v : x) {
        v = nd(rng);
    }
    for (int i = 0; i < 8; ++i) {
        x[rng() % K] *= 12.0f;
    }
    std::vector<float>   xq;
    std::vector<uint8_t> act = quantize_q8_1_x4(x, xq);

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t       co_size = 0;
    const void * co      = ggml::hrx::hip_code_object_data("qkv_rope_decode", gpu, &co_size);
    if (co == nullptr) {
        std::fprintf(stderr, "no qkv_rope_decode code object for %s\n", gpu);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol.c_str()), &fn));
    // qkv_rope_decode_w<WAVES>r<RPW>
    const uint32_t waves = (uint32_t) std::atoi(symbol.c_str() + symbol.find("_w") + 2);
    const uint32_t rpw   = (uint32_t) std::atoi(symbol.c_str() + symbol.rfind('r') + 1);
    const uint32_t rows_per_wg = waves * rpw;
    hrx_stream_t   stream      = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    // Timing cycles over copies of the layers' weights, >= 128 MB in all (DRAM-bound, as in a model).
    const size_t per_layer = wq[0].bytes.size() + wk[0].bytes.size() + wv[0].bytes.size();
    const int    copies    = std::max(1, (int) ((128u << 20) / (L * per_layer)) + 1);
    const int    LC        = L * copies;
    std::vector<hrx_buffer_t> bq(LC), bk(LC), bv(LC), bqn(LC), bkn(LC);
    for (int j = 0; j < LC; ++j) {
        const int i = j % L;
        auto up = [&](Tensor & t) {
            hrx_buffer_t b = device_buffer(device, t.bytes.size());
            CHECK(hrx_synchronous_h2d(device, t.bytes.data(), b, 0, t.bytes.size()));
            return b;
        };
        bq[j] = up(wq[i]); bk[j] = up(wk[i]); bv[j] = up(wv[i]); bqn[j] = up(qn[i]); bkn[j] = up(kn[i]);
    }
    const uint32_t cache_rows = 64;
    const int64_t  kidx = 5, vidx = 5;
    const size_t   row_elems  = (size_t) Hkv * D;
    const size_t   cache_bytes = cache_rows * row_elems * 2;
    hrx_buffer_t   ab  = device_buffer(device, act.size());
    hrx_buffer_t   pb  = device_buffer(device, 4);
    hrx_buffer_t   kib = device_buffer(device, 8);
    hrx_buffer_t   vib = device_buffer(device, 8);
    hrx_buffer_t   qob = device_buffer(device, (size_t) Hq * D * 4);
    hrx_buffer_t   ksb = device_buffer(device, row_elems * 4);
    hrx_buffer_t   kcb = device_buffer(device, cache_bytes);
    hrx_buffer_t   vcb = device_buffer(device, cache_bytes);
    const uint32_t n_counters = Hq + Hkv;
    const int      slots      = iters + 64;
    hrx_buffer_t   cb         = device_buffer(device, (size_t) slots * n_counters * 4);
    CHECK(hrx_synchronous_h2d(device, act.data(), ab, 0, act.size()));
    CHECK(hrx_synchronous_h2d(device, &pos, pb, 0, 4));
    CHECK(hrx_synchronous_h2d(device, &kidx, kib, 0, 8));
    CHECK(hrx_synchronous_h2d(device, &vidx, vib, 0, 8));
    std::vector<uint16_t> sentinel(cache_rows * row_elems, 0x3C00);  // f16 1.0
    std::vector<uint32_t> zeros((size_t) slots * n_counters, 0);
    auto reset = [&]() {
        CHECK(hrx_synchronous_h2d(device, sentinel.data(), kcb, 0, cache_bytes));
        CHECK(hrx_synchronous_h2d(device, sentinel.data(), vcb, 0, cache_bytes));
        CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
    };

    struct {
        uint32_t K, Hq, Hkv, formats, eps_bits, ts_bits, fs_bits, krs, khs, vrs, vhs, flags;
    } c;
    const float ts = std::pow(base, -2.0f / (float) D);
    const float fs = 1.0f;
    auto set_constants = [&](int i) {
        c = { K, Hq, Hkv,
              format_code(wq[i].type) | (format_code(wk[i].type) << 4) | (format_code(wv[i].type) << 8),
              0, 0, 0, (uint32_t) row_elems, D, (uint32_t) row_elems, D, 1u };
        std::memcpy(&c.eps_bits, &eps, 4);
        std::memcpy(&c.ts_bits, &ts, 4);
        std::memcpy(&c.fs_bits, &fs, 4);
    };
    const uint32_t groups = (Hq + 2 * Hkv) * D / rows_per_wg;
    const hrx_dispatch_config_t config = { { groups, 1, 1 }, { 32 * waves, 1, 1 }, 32 };
    auto dispatch = [&](int j, int slot) {
        const int i = j % L;
        set_constants(i);
        hrx_buffer_ref_t refs[14] = {
            { ab, 0, act.size() },
            { bq[j], 0, wq[i].bytes.size() }, { bk[j], 0, wk[i].bytes.size() }, { bv[j], 0, wv[i].bytes.size() },
            { bqn[j], 0, qn[i].bytes.size() }, { bkn[j], 0, kn[i].bytes.size() },
            { pb, 0, 4 }, { kib, 0, 8 }, { vib, 0, 8 },
            { qob, 0, (size_t) Hq * D * 4 }, { ksb, 0, row_elems * 4 },
            { kcb, 0, cache_bytes }, { vcb, 0, cache_bytes },
            { cb, (size_t) slot * n_counters * 4, n_counters * 4 },
        };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 14, 0));
    };

    // ---- reference (layer index 0 of `layers`)
    auto proj_ref = [&](const Tensor & w, uint32_t rows, std::vector<double> & out) {
        const auto * tr     = ggml_get_type_traits(w.type);
        const size_t rb     = ggml_row_size(w.type, K);
        std::vector<float> row(K), wz(K);
        std::vector<uint8_t> zrow(rb);
        // q8_1 s term (see dense-decode-bench): the Q4_K kernel takes its min term from s.
        std::vector<double> sdelta(K / 32);
        for (uint32_t blk = 0; blk < K / 32; ++blk) {
            ggml_fp16_t sh;
            std::memcpy(&sh, act.data() + (blk / 4) * 144 + 4 * (blk % 4) + 2, 2);
            double sx = 0;
            for (int i = 0; i < 32; ++i) {
                sx += xq[blk * 32 + i];
            }
            sdelta[blk] = ggml_fp16_to_fp32(sh) - sx;
        }
        out.assign(rows, 0.0);
        for (uint32_t r = 0; r < rows; ++r) {
            const uint8_t * src = w.bytes.data() + r * rb;
            tr->to_float(src, row.data(), K);
            double acc = 0;
            for (uint32_t i = 0; i < K; ++i) {
                acc += (double) row[i] * xq[i];
            }
            if (w.type == GGML_TYPE_Q4_K || w.type == GGML_TYPE_Q4_1) {
                // codes zeroed: the dequantized value of each 32-value block is its min / offset term
                std::memcpy(zrow.data(), src, rb);
                if (w.type == GGML_TYPE_Q4_1) {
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
                    acc += (double) wz[blk * 32] * sdelta[blk];
                }
            }
            out[r] = acc;
        }
    };
    std::vector<double> rq, rk, rv;
    proj_ref(wq[0], Hq * D, rq);
    proj_ref(wk[0], Hkv * D, rk);
    proj_ref(wv[0], Hkv * D, rv);
    auto norm_rope = [&](std::vector<double> & v, uint32_t heads, const Tensor & nw) {
        const float * w = (const float *) nw.bytes.data();
        for (uint32_t h = 0; h < heads; ++h) {
            double * x = v.data() + h * D;
            double   ss = 0;
            for (uint32_t i = 0; i < D; ++i) {
                ss += x[i] * x[i];
            }
            const double sc = 1.0 / std::sqrt(ss / D + eps);
            for (uint32_t i = 0; i < D; ++i) {
                x[i] = x[i] * sc * w[i];
            }
            float theta = (float) pos;
            for (uint32_t i = 0; i < D / 2; ++i) {
                const double cth = std::cos((double) theta), sth = std::sin((double) theta);
                const double x0 = x[i], x1 = x[i + D / 2];
                x[i]         = x0 * cth - x1 * sth;
                x[i + D / 2] = x0 * sth + x1 * cth;
                theta *= ts;
            }
        }
    };
    norm_rope(rq, Hq, qn[0]);
    norm_rope(rk, Hkv, kn[0]);

    // ---- run 5 times, require identical bits
    std::vector<float>    q_out(Hq * D), q_first;
    std::vector<uint16_t> kc(cache_rows * row_elems), vc(cache_rows * row_elems), kc_first, vc_first;
    bool                  identical = true;
    for (int rep = 0; rep < 5; ++rep) {
        reset();
        dispatch(0, 0);
        CHECK(hrx_stream_synchronize(stream));
        CHECK(hrx_synchronous_d2h(device, qob, 0, q_out.data(), q_out.size() * 4));
        CHECK(hrx_synchronous_d2h(device, kcb, 0, kc.data(), cache_bytes));
        CHECK(hrx_synchronous_d2h(device, vcb, 0, vc.data(), cache_bytes));
        if (rep == 0) {
            q_first = q_out; kc_first = kc; vc_first = vc;
        } else if (q_out != q_first || kc != kc_first || vc != vc_first) {
            identical = false;
        }
    }
    auto cmp = [&](const char * name, const std::vector<double> & ref, auto get) {
        double e2 = 0, r2 = 0, rmax = 0, emax = 0;
        for (size_t i = 0; i < ref.size(); ++i) {
            rmax = std::fmax(rmax, std::fabs(ref[i]));
        }
        for (size_t i = 0; i < ref.size(); ++i) {
            const double e = (double) get(i) - ref[i];
            e2 += e * e;
            r2 += ref[i] * ref[i];
            emax = std::fmax(emax, std::fabs(e));
        }
        std::printf("  %s: NMSE %.3g, max|err|/max|ref| %.3g\n", name, e2 / r2, emax / rmax);
        return std::make_pair(e2 / r2, emax / rmax);
    };
    auto f16 = [](uint16_t h) { return ggml_fp16_to_fp32(h); };
    const auto eq = cmp("q (f32)", rq, [&](size_t i) { return q_out[i]; });
    const auto ek = cmp("k cache row (f16)", rk, [&](size_t i) { return f16(kc[kidx * row_elems + i]); });
    const auto ev = cmp("v cache row (f16)", rv, [&](size_t i) { return f16(vc[vidx * row_elems + i]); });
    size_t untouched_bad = 0;
    for (uint32_t r = 0; r < cache_rows; ++r) {
        if ((int64_t) r == kidx) {
            continue;
        }
        for (size_t i = 0; i < row_elems; ++i) {
            untouched_bad += kc[r * row_elems + i] != 0x3C00;
            untouched_bad += vc[r * row_elems + i] != 0x3C00;
        }
    }
    std::printf("  other cache rows changed: %zu; 5 repeats bit-identical: %s\n", untouched_bad, identical ? "yes" : "NO");
    const bool pass = eq.first < 1e-10 && eq.second < 1e-5 && ek.first < 1e-6 && ek.second < 2e-3 &&
                      ev.first < 1e-6 && ev.second < 2e-3 && untouched_bad == 0 && identical;

    // ---- timing
    for (int i = 0; i < 20; ++i) {
        dispatch(i % LC, iters + (i % 64));
    }
    CHECK(hrx_stream_synchronize(stream));
    CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        dispatch(i % LC, i);
    }
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    const size_t wbytes = wq[0].bytes.size() + wk[0].bytes.size() + wv[0].bytes.size();
    std::printf("timing: %.2f us/dispatch wall (back-to-back, %d iters over %d layers), %.1f GB/s of q+k+v weights\n",
                us, iters, LC, wbytes / (us * 1e3));
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
