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

// ggml-hrx-moe-top1-bench: check + timing of the top-1 MoE decode HIP kernels
// (kernels/moe_top1_q8.hip) on real GGUF expert tensors, dispatched through HRX.
//
//   ggml-hrx-moe-top1-bench MODEL.gguf swiglu|down [layers=16] [iters=400] [symbol] [threads] [rows_per_wg] [stem]
//
// swiglu: blk.L.ffn_gate_up_exps (stacked [gate; up] rows), down: blk.L.ffn_down_exps of the
// type of the first layer that has one. Each layer gets its own expert id. Layer 0's output is
// checked against a CPU reference in double (ggml dequantizer x the dequantized q8_1 activation),
// then `iters` back-to-back dispatches cycle over the layers.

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
    int64_t              ne[3] = { 0, 0, 0 };
    std::vector<uint8_t> bytes;
};

bool read_tensor(gguf_context * g, FILE * f, const std::string & name, Tensor & t, ggml_type want) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        return false;
    }
    t.type = gguf_get_tensor_type(g, id);
    if (want != GGML_TYPE_COUNT && t.type != want) {
        return false;
    }
    t.bytes.resize(gguf_get_tensor_size(g, id));
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    return std::fseek(f, (long) off, SEEK_SET) == 0 && std::fread(t.bytes.data(), 1, t.bytes.size(), f) == t.bytes.size();
}

std::vector<uint8_t> quantize_q8_1_x4(const std::vector<float> & x, std::vector<float> & dequant, std::vector<float> & sdelta) {
    const size_t         k = x.size();
    std::vector<uint8_t> q((k / 128) * 144);
    dequant.resize(k);
    sdelta.resize(k / 32);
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
        double      sx = 0;
        for (int i = 0; i < 32; ++i) {
            dequant[blk * 32 + i] = dd * (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
            sx                   += dequant[blk * 32 + i];
        }
        sdelta[blk] = (float) (ggml_fp16_to_fp32(sh) - sx);
    }
    return q;
}

hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) {
        std::fprintf(stderr, "usage: %s MODEL.gguf swiglu|down [layers] [iters] [symbol] [threads] [rows_per_wg] [stem]\n", argv[0]);
        return 2;
    }
    const bool   swiglu  = std::strcmp(argv[2], "swiglu") == 0;
    const int    layers  = argc > 3 ? std::atoi(argv[3]) : 16;
    const int    iters   = argc > 4 ? std::atoi(argv[4]) : 400;
    std::string  symbol  = argc > 5 ? argv[5] : "";
    uint32_t     threads = argc > 6 ? (uint32_t) std::atoi(argv[6]) : 0;
    uint32_t     rpwg    = argc > 7 ? (uint32_t) std::atoi(argv[7]) : 0;
    const char * stem    = argc > 8 ? argv[8] : "moe_top1_q8";

    gguf_init_params gp = { true, nullptr };
    gguf_context *   g  = gguf_init_from_file(argv[1], gp);
    FILE *           f  = std::fopen(argv[1], "rb");
    if (g == nullptr || f == nullptr) {
        return 1;
    }
    const char *        role = swiglu ? "ffn_gate_up_exps" : "ffn_down_exps";
    std::vector<Tensor> w;
    ggml_type           type = GGML_TYPE_COUNT;
    if (const char * t = std::getenv("MOE_TOP1_TYPE")) {  // e.g. q4_K: only layers of that type
        type = std::strcmp(t, "q4_K") == 0 ? GGML_TYPE_Q4_K : GGML_TYPE_Q6_K;
    }
    for (int l = 0; l < 256 && (int) w.size() < layers; ++l) {
        Tensor t;
        if (gguf_find_tensor(g, ("blk." + std::to_string(l) + "." + role + ".weight").c_str()) < 0) {
            break;
        }
        if (!read_tensor(g, f, "blk." + std::to_string(l) + "." + role + ".weight", t, type)) {
            continue;
        }
        type = t.type;
        w.push_back(std::move(t));
    }
    std::fclose(f);
    const char * arch = gguf_get_val_str(g, gguf_find_key(g, "general.architecture"));
    const int64_t n_embd   = gguf_get_val_u32(g, gguf_find_key(g, (std::string(arch) + ".embedding_length").c_str()));
    const int64_t n_expert = gguf_get_val_u32(g, gguf_find_key(g, (std::string(arch) + ".expert_count").c_str()));
    gguf_free(g);
    if (w.empty() || (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q6_K)) {
        std::fprintf(stderr, "no Q4_K/Q6_K %s\n", role);
        return 1;
    }
    const size_t  blk_bytes   = ggml_type_size(type);
    const size_t  expert_bytes = w[0].bytes.size() / n_expert;
    // swiglu: K = n_embd, rows per expert = 2 N; down: N = n_embd, K from the size
    int64_t K, rows;
    if (swiglu) {
        K    = n_embd;
        rows = (int64_t) (expert_bytes / ((K / 256) * blk_bytes));
    } else {
        rows = n_embd;
        K    = (int64_t) (expert_bytes / rows / blk_bytes) * 256;
    }
    const int64_t N         = swiglu ? rows / 2 : rows;
    const size_t  row_bytes = (K / 256) * blk_bytes;
    const int     L         = (int) w.size();
    if (symbol.empty()) {
        symbol = swiglu ? "moe_top1_swiglu_q4k" : (type == GGML_TYPE_Q6_K ? "moe_top1_down_q6k" : "moe_top1_down_q4k");
    }
    if (threads == 0) {
        threads = swiglu ? 512 : 256;
    }
    if (rpwg == 0) {
        rpwg = threads / 32 * 2;
    }
    std::printf("%s %s K=%lld N=%lld experts=%lld layers=%d expert bytes read/dispatch=%.2f MB symbol=%s threads=%u rows/wg=%u\n",
                role, ggml_type_name(type), (long long) K, (long long) N, (long long) n_expert, L,
                (swiglu ? 2 : 1) * N * row_bytes / 1e6, symbol.c_str(), threads, rpwg);

    std::mt19937                    rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              x(K);
    for (auto & v : x) {
        v = nd(rng);
    }
    for (int i = 0; i < 8; ++i) {
        x[rng() % K] *= 12.0f;
    }
    std::vector<float>   xq, sdelta;
    std::vector<uint8_t> act = quantize_q8_1_x4(x, xq, sdelta);
    std::vector<int32_t> ids(L);
    for (int l = 0; l < L; ++l) {
        ids[l] = (int32_t) (rng() % n_expert);
    }
    const float route_scale = 0.37f;

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t               co_size = 0;
    const void *         co      = nullptr;
    std::vector<uint8_t> co_file;
    if (std::strstr(stem, ".hsaco") != nullptr) {  // a code object on disk (variant sweeps)
        FILE * cf = std::fopen(stem, "rb");
        if (cf != nullptr) {
            std::fseek(cf, 0, SEEK_END);
            co_file.resize((size_t) std::ftell(cf));
            std::fseek(cf, 0, SEEK_SET);
            co_size = std::fread(co_file.data(), 1, co_file.size(), cf);
            std::fclose(cf);
            co = co_file.data();
        }
    } else {
        co = ggml::hrx::hip_code_object_data(stem, gpu, &co_size);
    }
    if (co == nullptr) {
        std::fprintf(stderr, "no %s code object for %s\n", stem, gpu);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol.c_str()), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    const size_t              wbytes = w[0].bytes.size();
    std::vector<hrx_buffer_t> wb(L), ib(L);
    for (int l = 0; l < L; ++l) {
        wb[l] = device_buffer(device, wbytes);
        CHECK(hrx_synchronous_h2d(device, w[l].bytes.data(), wb[l], 0, wbytes));
        ib[l] = device_buffer(device, 64);
        CHECK(hrx_synchronous_h2d(device, &ids[l], ib[l], 0, sizeof(int32_t)));
    }
    hrx_buffer_t ab = device_buffer(device, act.size());
    CHECK(hrx_synchronous_h2d(device, act.data(), ab, 0, act.size()));
    hrx_buffer_t sb = device_buffer(device, 64);
    CHECK(hrx_synchronous_h2d(device, &route_scale, sb, 0, sizeof(float)));
    const size_t out_bytes = N * sizeof(float);
    const size_t q8_bytes  = (N / 128) * 144;
    hrx_buffer_t ob        = device_buffer(device, out_bytes);
    hrx_buffer_t qb        = device_buffer(device, q8_bytes);

    struct {
        uint32_t k, n, e, up_offset, expert_rows, publish;
    } c_sw = { (uint32_t) K, (uint32_t) N, (uint32_t) n_expert, (uint32_t) N, (uint32_t) rows, 1u };
    struct {
        uint32_t k, n, e, use_scale;
    } c_dn = { (uint32_t) K, (uint32_t) N, (uint32_t) n_expert, 1u };
    const hrx_dispatch_config_t config = { { (uint32_t) (N / rpwg), 1, 1 }, { threads, 1, 1 }, 32 };
    auto dispatch = [&](int l) {
        if (swiglu) {
            hrx_buffer_ref_t refs[5] = { { ab, 0, act.size() }, { wb[l], 0, wbytes }, { ib[l], 0, 4 }, { ob, 0, out_bytes }, { qb, 0, q8_bytes } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c_sw, sizeof(c_sw), refs, 5, 0));
        } else {
            hrx_buffer_ref_t refs[5] = { { ab, 0, act.size() }, { wb[l], 0, wbytes }, { ib[l], 0, 4 }, { sb, 0, 4 }, { ob, 0, out_bytes } };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c_dn, sizeof(c_dn), refs, 5, 0));
        }
    };

    dispatch(0);
    CHECK(hrx_stream_synchronize(stream));
    std::vector<float> y(N);
    CHECK(hrx_synchronous_d2h(device, ob, 0, y.data(), out_bytes));

    const auto *       tr = ggml_get_type_traits(type);
    std::vector<float> wr(K), wz(K);
    std::vector<uint8_t> zrow(row_bytes);
    auto row_dot = [&](int64_t row, double & q8ref, double & f32ref) {
        const uint8_t * p = w[0].bytes.data() + (size_t) ids[0] * expert_bytes + row * row_bytes;
        tr->to_float(p, wr.data(), K);
        q8ref = 0;
        f32ref = 0;
        for (int64_t i = 0; i < K; ++i) {
            q8ref  += (double) wr[i] * xq[i];
            f32ref += (double) wr[i] * x[i];
        }
        if (type == GGML_TYPE_Q4_K) {  // the kernel takes the min term from the q8_1 s
            std::memcpy(zrow.data(), p, row_bytes);
            for (int64_t b = 0; b < K / 256; ++b) {
                std::memset(zrow.data() + b * blk_bytes + 16, 0, blk_bytes - 16);
            }
            tr->to_float(zrow.data(), wz.data(), K);
            for (int64_t b = 0; b < K / 32; ++b) {
                q8ref += (double) wz[b * 32] * sdelta[b];
            }
        }
    };
    double err2 = 0, ref2 = 0, e32 = 0, r32 = 0, maxe = 0, refmax = 0;
    std::vector<double> ref(N), ref32(N);
    for (int64_t r = 0; r < N; ++r) {
        double gq, g32;
        row_dot(r, gq, g32);
        if (swiglu) {
            double uq, u32;
            row_dot(r + N, uq, u32);
            ref[r]   = gq / (1.0 + std::exp(-gq)) * uq;
            ref32[r] = g32 / (1.0 + std::exp(-g32)) * u32;
        } else {
            ref[r]   = gq * route_scale;
            ref32[r] = g32 * route_scale;
        }
        refmax = std::fmax(refmax, std::fabs(ref[r]));
    }
    for (int64_t r = 0; r < N; ++r) {
        err2 += (y[r] - ref[r]) * (y[r] - ref[r]);
        ref2 += ref[r] * ref[r];
        e32  += (y[r] - ref32[r]) * (y[r] - ref32[r]);
        r32  += ref32[r] * ref32[r];
        maxe  = std::fmax(maxe, std::fabs(y[r] - ref[r]) / refmax);
    }
    const double nmse = err2 / ref2, nmse32 = e32 / r32;
    std::printf("check layer0 expert %d: NMSE vs q8 reference %.3g (max %.3g), vs f32 activation %.3g\n", ids[0], nmse,
                maxe, nmse32);
    const bool pass = nmse < 1e-10 && maxe < 1e-5 && nmse32 < 5e-4;

    for (int i = 0; i < 20; ++i) {
        dispatch(i % L);
    }
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        dispatch(i % L);
    }
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    const double mb = (swiglu ? 2 : 1) * N * row_bytes / 1e6;
    std::printf("timing: %.2f us/dispatch wall, %.1f GB/s of expert weights\n", us, mb * 1e3 / us);
    for (int l = 0; l < L; ++l) {
        hrx_buffer_release(wb[l]);
        hrx_buffer_release(ib[l]);
    }
    hrx_buffer_release(ab);
    hrx_buffer_release(sb);
    hrx_buffer_release(ob);
    hrx_buffer_release(qb);
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
