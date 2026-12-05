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

// ggml-hrx-zaya-dense-bench: check + timing of ZAYA1 one-token dense HIP kernels on real GGUF
// tensors through HRX.
//
//   ggml-hrx-zaya-dense-bench MODEL.gguf norm_gemv|attn_out [iters] [symbol] [threads] [rows_per_wg] [hsaco]
//
// norm_gemv: blk.L.post_attention_norm + blk.L.ffn_gate_inp (+ bias); attn_out: blk.L.attn_output with
// the attention residual scale tensors. Layer 0 is checked against a CPU reference in double;
// timing cycles over all layers.

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
#include "gguf.h"
#include "hip/hip-code-objects.h"
#include "hrx-tool-device.h"  // hrx_runtime.h + the owned-group SDK mapping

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

const float * fp(const Tensor & t) {
    return (const float *) t.bytes.data();
}

hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}


// router mode: blk.L ffn_norm, ffn_gate (+bias), zaya_router_mlp2 (+bias), zaya_router_mlp4,
// zaya_router_biases; random down / eda; checks the order, weight and keep against a CPU reference.
int run_router(int argc, char ** argv, bool fused) {
    const int    iters   = argc > 3 ? std::atoi(argv[3]) : 400;
    std::string  symbol  = argc > 4 ? argv[4] : (fused ? "zaya_norm_router_q4k" : "zaya_router_decode_q4k");
    uint32_t     threads = argc > 5 ? (uint32_t) std::atoi(argv[5]) : 1024;
    const char * hsaco   = argc > 7 ? argv[7] : nullptr;
    gguf_init_params gp = { true, nullptr };
    gguf_context *   g  = gguf_init_from_file(argv[1], gp);
    FILE *           f  = std::fopen(argv[1], "rb");
    std::vector<std::vector<Tensor>> L;
    const char * names[] = { "ffn_norm.weight", "ffn_gate.weight", "ffn_gate.bias", "zaya_router_mlp2.weight",
                             "zaya_router_mlp2.bias", "zaya_router_mlp4.weight", "zaya_router_biases.weight",
                             "post_attention_norm.weight", "ffn_gate_inp.weight", "ffn_gate_inp.bias" };
    for (int l = 0; l < 256; ++l) {
        std::vector<Tensor> t(10);
        bool ok = true;
        for (int i = 0; i < 10 && ok; ++i) {
            ok = read_tensor(g, f, "blk." + std::to_string(l) + "." + names[i], t[i]);
        }
        if (!ok) break;
        L.push_back(std::move(t));
    }
    std::fclose(f);
    gguf_free(g);
    const int D = 256, S = (int) L[0][6].bytes.size() / 4, E = S - 1;
    std::mt19937 rng(5);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> down(D), eda(D), next_scale(D, 0.5f);
    for (auto & v : down) v = nd(rng);
    for (auto & v : eda) v = 0.3f * nd(rng);
    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t co_size = 0;
    const void * co = nullptr;
    std::vector<uint8_t> co_file;
    if (hsaco) {
        FILE * cf = std::fopen(hsaco, "rb");
        std::fseek(cf, 0, SEEK_END);
        co_file.resize((size_t) std::ftell(cf));
        std::fseek(cf, 0, SEEK_SET);
        co_size = std::fread(co_file.data(), 1, co_file.size(), cf);
        std::fclose(cf);
        co = co_file.data();
    } else {
        co = ggml::hrx::hip_code_object_data("zaya_router_decode", gpu, &co_size);
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol.c_str()), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));
    const int nl = (int) L.size();
    std::vector<std::vector<hrx_buffer_t>> B(nl, std::vector<hrx_buffer_t>(10));
    for (int l = 0; l < nl; ++l)
        for (int i = 0; i < 10; ++i) {
            B[l][i] = device_buffer(device, L[l][i].bytes.size());
            CHECK(hrx_synchronous_h2d(device, L[l][i].bytes.data(), B[l][i], 0, L[l][i].bytes.size()));
        }
    auto upload = [&](const std::vector<float> & v) {
        hrx_buffer_t b = device_buffer(device, v.size() * 4);
        CHECK(hrx_synchronous_h2d(device, v.data(), b, 0, v.size() * 4));
        return b;
    };
    const int K = (int) L[0][7].bytes.size() / 4;
    std::vector<float> res(K);
    for (auto & v : res) v = nd(rng);
    hrx_buffer_t db = upload(down), eb = upload(eda), nsb = upload(next_scale), rb = upload(res);
    hrx_buffer_t hb = device_buffer(device, K * 4), hq = device_buffer(device, K), cnt = device_buffer(device, 64);
    {
        std::vector<uint32_t> z(16, 0);
        CHECK(hrx_synchronous_h2d(device, z.data(), cnt, 0, 64));
    }
    hrx_buffer_t vout = device_buffer(device, D * 4), order = device_buffer(device, 64 * 4), wt = device_buffer(device, 4),
                 kp = device_buffer(device, 4), ne = device_buffer(device, D * 4);
    const float eps = 1e-5f;
    uint32_t eps_bits;
    std::memcpy(&eps_bits, &eps, 4);
    struct { uint32_t e, has_eda, has_next, eps; } c = { (uint32_t) E, 1u, 1u, eps_bits };
    struct { uint32_t k, n, peps, e, has_eda, has_next, eps; } cf = { (uint32_t) K, (uint32_t) D, eps_bits, (uint32_t) E, 1u, 1u, eps_bits };
    const hrx_dispatch_config_t config = { { fused ? (uint32_t) D / 4 : 1u, 1, 1 }, { threads, 1, 1 }, 32 };
    auto dispatch = [&](int l) {
        if (fused) {
            hrx_buffer_ref_t refs[22] = { { rb, 0, (size_t) K * 4 }, { B[l][7], 0, (size_t) K * 4 }, { B[l][8], 0, L[l][8].bytes.size() },
                                          { B[l][9], 0, D * 4 }, { hb, 0, (size_t) K * 4 }, { hq, 0, (size_t) K }, { db, 0, D * 4 },
                                          { eb, 0, D * 4 }, { B[l][0], 0, D * 4 }, { B[l][1], 0, L[l][1].bytes.size() },
                                          { B[l][2], 0, D * 4 }, { B[l][3], 0, L[l][3].bytes.size() }, { B[l][4], 0, D * 4 },
                                          { B[l][5], 0, L[l][5].bytes.size() }, { B[l][6], 0, (size_t) S * 4 }, { vout, 0, D * 4 },
                                          { order, 0, (size_t) E * 4 }, { wt, 0, 4 }, { kp, 0, 4 }, { nsb, 0, D * 4 }, { ne, 0, D * 4 },
                                          { cnt, 0, 4 } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &cf, sizeof(cf), refs, 22, 0));
            return;
        }
        hrx_buffer_ref_t refs[15] = { { db, 0, D * 4 }, { eb, 0, D * 4 }, { B[l][0], 0, D * 4 }, { B[l][1], 0, L[l][1].bytes.size() },
                                      { B[l][2], 0, D * 4 }, { B[l][3], 0, L[l][3].bytes.size() }, { B[l][4], 0, D * 4 },
                                      { B[l][5], 0, L[l][5].bytes.size() }, { B[l][6], 0, (size_t) S * 4 }, { vout, 0, D * 4 },
                                      { order, 0, (size_t) E * 4 }, { wt, 0, 4 }, { kp, 0, 4 }, { nsb, 0, D * 4 }, { ne, 0, D * 4 } };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 15, 0));
    };
    dispatch(0);
    CHECK(hrx_stream_synchronize(stream));
    std::vector<int32_t> ord(E);
    float w_gpu = 0, k_gpu = 0;
    CHECK(hrx_synchronous_d2h(device, order, 0, ord.data(), E * 4));
    CHECK(hrx_synchronous_d2h(device, wt, 0, &w_gpu, 4));
    CHECK(hrx_synchronous_d2h(device, kp, 0, &k_gpu, 4));
    // CPU reference
    auto gemv = [&](const Tensor & w, const std::vector<double> & x, int rows) {
        const auto * tr = ggml_get_type_traits(w.type);
        std::vector<float> wr(D);
        std::vector<double> y(rows);
        for (int r = 0; r < rows; ++r) {
            tr->to_float(w.bytes.data() + (size_t) r * 144, wr.data(), D);
            double a = 0;
            for (int i = 0; i < D; ++i) a += wr[i] * x[i];
            y[r] = a;
        }
        return y;
    };
    auto gelu = [](double x) { return 0.5 * x * (1 + std::tanh(0.7978845608 * x * (1 + 0.044715 * x * x))); };
    if (fused) {
        double s2 = 0;
        for (float x : res) s2 += (double) x * x;
        const double scl = 1 / std::sqrt(s2 / K + eps);
        std::vector<float> dn(D);
        for (int r = 0; r < D; ++r) {
            double acc = fp(L[0][9])[r];
            for (int i = 0; i < K; ++i) acc += (double) fp(L[0][8])[(size_t) r * K + i] * res[i] * scl * fp(L[0][7])[i];
            dn[r] = (float) acc;
        }
        std::vector<float> dg(D);
        CHECK(hrx_synchronous_d2h(device, db, 0, dg.data(), D * 4));
        double e2 = 0, r2 = 0;
        for (int r = 0; r < D; ++r) { e2 += (dg[r] - dn[r]) * (dg[r] - dn[r]); r2 += dn[r] * dn[r]; }
        std::printf("down NMSE %.3g\n", e2 / r2);
        down = dn;
    }
    std::vector<double> v(D), h(D);
    double ss = 0;
    for (int i = 0; i < D; ++i) { v[i] = (double) down[i] + eda[i]; ss += v[i] * v[i]; }
    const double sc = 1 / std::sqrt(ss / D + eps);
    for (int i = 0; i < D; ++i) h[i] = v[i] * sc * fp(L[0][0])[i];
    auto a = gemv(L[0][1], h, D);
    for (int i = 0; i < D; ++i) a[i] = gelu(a[i] + fp(L[0][2])[i]);
    auto b = gemv(L[0][3], a, D);
    for (int i = 0; i < D; ++i) b[i] = gelu(b[i] + fp(L[0][4])[i]);
    auto lg = gemv(L[0][5], b, S);
    double m = -1e30, sum = 0;
    for (double x : lg) m = std::max(m, x);
    std::vector<double> p(S);
    for (int i = 0; i < S; ++i) { p[i] = std::exp(lg[i] - m); sum += p[i]; }
    int best = 0;
    for (int i = 0; i < S; ++i) p[i] /= sum;
    for (int i = 1; i < E; ++i) if (p[i] + fp(L[0][6])[i] > p[best] + fp(L[0][6])[best]) best = i;
    const double keep = (p[best] + fp(L[0][6])[best] - p[E] - fp(L[0][6])[E]) > 0 ? 1 : 0;
    std::printf("check: expert gpu %d cpu %d, weight gpu %.6f cpu %.6f, keep gpu %.0f cpu %.0f\n", ord[0], best, w_gpu, p[best], k_gpu, keep);
    const bool pass = ord[0] == best && std::fabs(w_gpu - p[best]) < 1e-2 && k_gpu == keep;
    for (int i = 0; i < 20; ++i) dispatch(i % nl);
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) dispatch(i % nl);
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall\n%s\n", us, pass ? "PASS" : "FAIL");
    CHECK(hrx_gpu_shutdown());
    return pass ? 0 : 1;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf norm_gemv|attn_out [iters] [symbol] [threads] [rows] [hsaco]\n", argv[0]);
        return 2;
    }
    const std::string mode    = argv[2];
    const bool        norm    = mode == "norm_gemv";
    if (mode == "router") {
        return run_router(argc, argv, false);
    }
    const int         iters   = argc > 3 ? std::atoi(argv[3]) : 400;
    std::string       symbol  = argc > 4 ? argv[4] : (norm ? "zaya_norm_gemv_f32" : "zaya_attn_out_res_q4k");
    uint32_t          threads = argc > 5 ? (uint32_t) std::atoi(argv[5]) : 256;
    uint32_t          rows    = argc > 6 ? (uint32_t) std::atoi(argv[6]) : (norm ? 4 : 16);
    const char *      hsaco   = argc > 7 ? argv[7] : nullptr;

    gguf_init_params gp = { true, nullptr };
    gguf_context *   g  = gguf_init_from_file(argv[1], gp);
    FILE *           f  = std::fopen(argv[1], "rb");
    if (g == nullptr || f == nullptr) {
        return 1;
    }
    // per layer: 0 weight, 1 bias/b_hs, 2 norm_w/s_hs
    std::vector<std::vector<Tensor>> L;
    for (int l = 0; l < 256; ++l) {
        const std::string p = "blk." + std::to_string(l) + ".";
        std::vector<Tensor> t(3);
        bool ok = norm ? read_tensor(g, f, p + "ffn_gate_inp.weight", t[0]) && read_tensor(g, f, p + "ffn_gate_inp.bias", t[1]) &&
                             read_tensor(g, f, p + "post_attention_norm.weight", t[2])
                       : read_tensor(g, f, p + "attn_output.weight", t[0]) && read_tensor(g, f, p + "res_scale_hs.bias", t[1]) &&
                             read_tensor(g, f, p + "res_scale_hs.weight", t[2]);
        if (!ok) {
            break;
        }
        L.push_back(std::move(t));
    }
    std::fclose(f);
    gguf_free(g);
    if (L.empty()) {
        return 1;
    }
    const int64_t n = (int64_t) L[0][1].bytes.size() / 4;
    const int64_t k = norm ? (int64_t) L[0][2].bytes.size() / 4 : (int64_t) (L[0][0].bytes.size() / n / 144 * 256);
    std::printf("%s K=%lld N=%lld layers=%zu weight MB=%.2f symbol=%s threads=%u rows/wg=%u\n", mode.c_str(),
                (long long) k, (long long) n, L.size(), L[0][0].bytes.size() / 1e6, symbol.c_str(), threads, rows);

    std::mt19937                    rng(3);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> x(k), rr(n, 0.0f), b2(n), s2(n);
    for (auto & v : x) v = nd(rng);
    for (auto & v : rr) v = nd(rng);
    for (auto & v : b2) v = 0.1f * nd(rng);
    for (auto & v : s2) v = 1.0f + 0.1f * nd(rng);

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t               co_size = 0;
    const void *         co      = nullptr;
    std::vector<uint8_t> co_file;
    if (hsaco != nullptr) {
        FILE * cf = std::fopen(hsaco, "rb");
        if (cf == nullptr) {
            return 1;
        }
        std::fseek(cf, 0, SEEK_END);
        co_file.resize((size_t) std::ftell(cf));
        std::fseek(cf, 0, SEEK_SET);
        co_size = std::fread(co_file.data(), 1, co_file.size(), cf);
        std::fclose(cf);
        co = co_file.data();
    } else {
        co = ggml::hrx::hip_code_object_data("zaya_decode_dense", gpu, &co_size);
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol.c_str()), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    const int nl = (int) L.size();
    std::vector<std::vector<hrx_buffer_t>> B(nl, std::vector<hrx_buffer_t>(3));
    for (int l = 0; l < nl; ++l) {
        for (int i = 0; i < 3; ++i) {
            B[l][i] = device_buffer(device, L[l][i].bytes.size());
            CHECK(hrx_synchronous_h2d(device, L[l][i].bytes.data(), B[l][i], 0, L[l][i].bytes.size()));
        }
    }
    auto upload = [&](const std::vector<float> & v) {
        hrx_buffer_t b = device_buffer(device, v.size() * 4);
        CHECK(hrx_synchronous_h2d(device, v.data(), b, 0, v.size() * 4));
        return b;
    };
    hrx_buffer_t xb = upload(x), rrb = upload(rr), b2b = upload(b2), s2b = upload(s2);
    hrx_buffer_t o1 = device_buffer(device, k * 4 + n * 4), o2 = device_buffer(device, k * 4 + n * 4),
                 o3 = device_buffer(device, n * 4 + k);
    const float eps = 1e-5f;
    uint32_t    eps_bits;
    std::memcpy(&eps_bits, &eps, 4);
    struct { uint32_t k, n, e; } cn = { (uint32_t) k, (uint32_t) n, eps_bits };
    struct { uint32_t k, n, w; } ca = { (uint32_t) k, (uint32_t) n, 1u };
    const hrx_dispatch_config_t config = { { (uint32_t) ((n + rows - 1) / rows), 1, 1 }, { threads, 1, 1 }, 32 };
    auto dispatch = [&](int l) {
        if (norm) {  // res, norm_w, W, bias, h, h_q8, down
            hrx_buffer_ref_t refs[7] = { { xb, 0, (size_t) k * 4 }, { B[l][2], 0, L[l][2].bytes.size() }, { B[l][0], 0, L[l][0].bytes.size() },
                                         { B[l][1], 0, L[l][1].bytes.size() }, { o1, 0, (size_t) k * 4 }, { o3, 0, (size_t) k }, { o2, 0, (size_t) n * 4 } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &cn, sizeof(cn), refs, 7, 0));
        } else {  // x, Wo, b_hs, s_hs, rr, b2, s2, res, rr2
            hrx_buffer_ref_t refs[9] = { { xb, 0, (size_t) k * 4 }, { B[l][0], 0, L[l][0].bytes.size() }, { B[l][1], 0, (size_t) n * 4 },
                                         { B[l][2], 0, (size_t) n * 4 }, { rrb, 0, (size_t) n * 4 }, { b2b, 0, (size_t) n * 4 },
                                         { s2b, 0, (size_t) n * 4 }, { o1, 0, (size_t) n * 4 }, { o2, 0, (size_t) n * 4 } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &ca, sizeof(ca), refs, 9, 0));
        }
    };
    dispatch(0);
    CHECK(hrx_stream_synchronize(stream));
    std::vector<float> y1(norm ? k : n), y2(n);
    CHECK(hrx_synchronous_d2h(device, o1, 0, y1.data(), y1.size() * 4));
    CHECK(hrx_synchronous_d2h(device, o2, 0, y2.data(), n * 4));
    double e2 = 0, r2 = 0, e2b = 0, r2b = 0;
    if (norm) {
        double ss = 0;
        for (float v : x) ss += (double) v * v;
        const double sc = 1.0 / std::sqrt(ss / k + eps);
        std::vector<double> h(k);
        for (int64_t i = 0; i < k; ++i) {
            h[i] = x[i] * sc * fp(L[0][2])[i];
            e2b += (y1[i] - h[i]) * (y1[i] - h[i]);
            r2b += h[i] * h[i];
        }
        for (int64_t r = 0; r < n; ++r) {
            double d = fp(L[0][1])[r];
            for (int64_t i = 0; i < k; ++i) d += (double) fp(L[0][0])[r * k + i] * h[i];
            e2 += (y2[r] - d) * (y2[r] - d);
            r2 += d * d;
        }
    } else {
        const auto * tr = ggml_get_type_traits(L[0][0].type);
        std::vector<float> wr(k);
        for (int64_t r = 0; r < n; ++r) {
            tr->to_float(L[0][0].bytes.data() + r * (k / 256) * 144, wr.data(), k);
            double d = 0;
            for (int64_t i = 0; i < k; ++i) d += (double) wr[i] * x[i];
            const double o  = (d + fp(L[0][1])[r]) * fp(L[0][2])[r] + rr[r];
            const double o2 = (o + b2[r]) * s2[r];
            e2 += (y1[r] - o) * (y1[r] - o);
            r2 += o * o;
            e2b += (y2[r] - o2) * (y2[r] - o2);
            r2b += o2 * o2;
        }
    }
    const double nm = e2 / r2, nm2 = e2b / r2b;
    std::printf("check layer0: NMSE %.3g, second output %.3g\n", nm, nm2);
    const bool pass = nm < 1e-10 && nm2 < 1e-10;
    for (int i = 0; i < 20; ++i) dispatch(i % nl);
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) dispatch(i % nl);
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall, %.1f GB/s of weights\n", us, L[0][0].bytes.size() / (us * 1e3));
    CHECK(hrx_stream_synchronize(stream));
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
