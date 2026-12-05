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

// ggml-hrx-dense-decode-bench: standalone check + timing of the HIP dense decode kernels on real
// GGUF tensors, dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-dense-decode-bench MODEL.gguf [layers=4] [iters=400] [seed=1] [symbol|-] [gate,up types]
//
// For `layers` blocks with the same Q4_K/Q5_K ffn_gate/ffn_up types it runs the matching
// dense_*_swiglu_q8_decode kernel, checks layer 0 against a CPU reference (ggml's Q4_K dequantizer x the dequantized
// q8_1 activation, in double) and against the f32 activation, checks the q8_1_x4 output, then
// times `iters` back-to-back dispatches cycling over the layers (weights larger than the GPU's
// caches). Run with HRX_PROFILE_MODE=dispatch HRX_PROFILE_FILE=x.prof for per-dispatch times.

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
    std::string          name;
    ggml_type            type = GGML_TYPE_COUNT;
    int64_t              ne0 = 0, ne1 = 0;
    std::vector<uint8_t> bytes;
};

bool read_tensor(gguf_context * g, FILE * f, const std::string & name, Tensor & t) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        return false;
    }
    t.name = name;
    t.type = gguf_get_tensor_type(g, id);
    t.bytes.resize(gguf_get_tensor_size(g, id));
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    if (std::fseek(f, (long) off, SEEK_SET) != 0 || std::fread(t.bytes.data(), 1, t.bytes.size(), f) != t.bytes.size()) {
        return false;
    }
    return true;
}

// block_q8_1_x4: per 128 values, halves d0 s0 d1 s1 d2 s2 d3 s3, then 128 int8.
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
            const float v                      = std::round(x[blk * 32 + i] * inv);
            grp[16 + 32 * (blk % 4) + i]       = (uint8_t) (int8_t) v;
            sum                               += v;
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

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s MODEL.gguf [layers=4] [iters=400] [seed=1] [symbol|-] [gate,up types]\n", argv[0]);
        return 2;
    }
    const int      layers = argc > 2 ? std::atoi(argv[2]) : 4;
    const int      iters  = argc > 3 ? std::atoi(argv[3]) : 400;
    const unsigned seed   = argc > 4 ? (unsigned) std::atoi(argv[4]) : 1u;
    const char *   symbol_arg = argc > 5 && std::strcmp(argv[5], "-") != 0 ? argv[5] : nullptr;

    gguf_init_params gp = { true, nullptr };
    gguf_context *   g  = gguf_init_from_file(argv[1], gp);
    FILE *           f  = std::fopen(argv[1], "rb");
    if (g == nullptr || f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    // The first `layers` blocks whose ffn_gate/ffn_up types are Q4_K or Q5_K and match block 0's
    // pair (or the pair named by argv[6], e.g. "q5_K,q5_K").
    std::string want = argc > 6 ? argv[6] : "";
    std::vector<Tensor> gate, up;
    const int64_t n_blocks_total = 256;
    for (int l = 0; l < n_blocks_total && (int) gate.size() < layers; ++l) {
        Tensor tg, tu;
        if (!read_tensor(g, f, "blk." + std::to_string(l) + ".ffn_gate.weight", tg) ||
            !read_tensor(g, f, "blk." + std::to_string(l) + ".ffn_up.weight", tu)) {
            break;
        }
        const std::string pair = std::string(ggml_type_name(tg.type)) + "," + ggml_type_name(tu.type);
        if (want.empty()) {
            want = pair;
        }
        if (pair != want || (tg.type != GGML_TYPE_Q4_K && tg.type != GGML_TYPE_Q5_K) ||
            (tu.type != GGML_TYPE_Q4_K && tu.type != GGML_TYPE_Q5_K)) {
            continue;
        }
        gate.push_back(std::move(tg));
        up.push_back(std::move(tu));
    }
    if (gate.empty()) {
        std::fprintf(stderr, "no ffn_gate/ffn_up pair of type %s\n", want.c_str());
        return 1;
    }
    if ((int) gate.size() < layers) {
        std::printf("only %zu blocks with %s\n", gate.size(), want.c_str());
    }
    const int layer_count = (int) gate.size();
    std::fclose(f);
    // K from the embedding length; N from the tensor size (rows of K/256 blocks of 144 bytes).
    int64_t       k_in = 0;
    {
        const int64_t kv = gguf_find_key(g, (std::string(gguf_get_val_str(g, gguf_find_key(g, "general.architecture"))) +
                                             ".embedding_length").c_str());
        k_in             = (int64_t) gguf_get_val_u32(g, kv);
    }
    const size_t  g_block = ggml_type_size(gate[0].type), u_block = ggml_type_size(up[0].type);
    const int64_t n_out   = (int64_t) gate[0].bytes.size() / ((k_in / 256) * g_block);
    gguf_free(g);
    std::printf("%s K=%lld N=%lld layers=%d gate+up bytes/layer=%.2f MB\n", want.c_str(), (long long) k_in,
                (long long) n_out, layer_count, (gate[0].bytes.size() + up[0].bytes.size()) / 1e6);

    // Activation: a normal vector with a few large channels, like a post-norm hidden state.
    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              x(k_in);
    for (auto & v : x) {
        v = nd(rng);
    }
    for (int i = 0; i < 8; ++i) {
        x[rng() % k_in] *= 12.0f;
    }
    std::vector<float>   xq;
    std::vector<uint8_t> act = quantize_q8_1_x4(x, xq);

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char arch[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    size_t       co_size = 0;
    const void * co      = ggml::hrx::hip_code_object_data("dense_decode_kquant", arch, &co_size);
    if (co == nullptr) {
        std::fprintf(stderr, "no dense_decode_kquant code object for %s\n", arch);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", arch, &exe));
    uint32_t fn = 0;
    const bool  g5     = gate[0].type == GGML_TYPE_Q5_K, u5 = up[0].type == GGML_TYPE_Q5_K;
    const char * symbol = symbol_arg ? symbol_arg :
                          g5 ? (u5 ? "dense_q5k_swiglu_q8_decode" : "dense_q5k_q4k_swiglu_q8_decode") :
                               (u5 ? "dense_q4k_q5k_swiglu_q8_decode" : "dense_q4k_swiglu_q8_decode");
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol), &fn));
    // Workgroup size from the variant name: rows per wave rN -> 32 / N waves.
    uint32_t threads = 1024;  // dense_q4k_swiglu_q8_decode: 32 waves
    if (const char * r = std::strstr(symbol, "_r")) {
        threads = 32u * (32u / (uint32_t) std::atoi(r + 2));
    }
    std::printf("variant %s, %u threads per workgroup\n", symbol, threads);
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    const size_t              gbytes = gate[0].bytes.size(), ubytes = up[0].bytes.size();
    std::vector<hrx_buffer_t> gb(layer_count), ub(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        gb[l] = device_buffer(device, gbytes);
        ub[l] = device_buffer(device, ubytes);
        CHECK(hrx_synchronous_h2d(device, gate[l].bytes.data(), gb[l], 0, gbytes));
        CHECK(hrx_synchronous_h2d(device, up[l].bytes.data(), ub[l], 0, ubytes));
    }
    hrx_buffer_t ab = device_buffer(device, act.size());
    CHECK(hrx_synchronous_h2d(device, act.data(), ab, 0, act.size()));
    const size_t out_bytes = n_out * sizeof(float);
    const size_t q8_bytes  = (n_out / 128) * 144;
    hrx_buffer_t ob        = device_buffer(device, out_bytes);
    hrx_buffer_t qb        = device_buffer(device, q8_bytes);

    struct {
        uint32_t k, n, publish_q8;
    } constants = { (uint32_t) k_in, (uint32_t) n_out, 1u };
    const hrx_dispatch_config_t config = { { (uint32_t) (n_out / 32), 1, 1 }, { threads, 1, 1 }, 32 };
    auto dispatch = [&](int l) {
        hrx_buffer_ref_t refs[5] = {
            { ab, 0, act.size() }, { gb[l], 0, gbytes }, { ub[l], 0, ubytes }, { ob, 0, out_bytes }, { qb, 0, q8_bytes },
        };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &constants, sizeof(constants), refs, 5, 0));
    };

    // Correctness on layer 0.
    dispatch(0);
    CHECK(hrx_stream_synchronize(stream));
    std::vector<float>   y(n_out);
    std::vector<uint8_t> yq(q8_bytes);
    CHECK(hrx_synchronous_d2h(device, ob, 0, y.data(), out_bytes));
    CHECK(hrx_synchronous_d2h(device, qb, 0, yq.data(), q8_bytes));

    const auto *       trg = ggml_get_type_traits(gate[0].type);
    const auto *       tru = ggml_get_type_traits(up[0].type);
    std::vector<float> wg(k_in), wu(k_in);
    const size_t       g_row_bytes = (k_in / 256) * g_block, u_row_bytes = (k_in / 256) * u_block;
    double             err2 = 0, ref2 = 0, err2_f32 = 0, max_rel = 0, ref_max = 0;
    std::vector<double> ref(n_out), ref32(n_out);
    // q8_1 carries s = f16(d * sum(q)) per 32 values, and the kernel takes the min term from it.
    // The exact reference uses the same s: sum(w * xq) + sum_blocks(minval * (s - sum(xq))), where
    // minval = -dmin * m is what the dequantizer gives for a block with zeroed codes.
    std::vector<double> sdelta(k_in / 32);
    for (int64_t blk = 0; blk < k_in / 32; ++blk) {
        ggml_fp16_t sh;
        std::memcpy(&sh, act.data() + (blk / 4) * 144 + 4 * (blk % 4) + 2, 2);
        double sx = 0;
        for (int i = 0; i < 32; ++i) {
            sx += xq[blk * 32 + i];
        }
        sdelta[blk] = ggml_fp16_to_fp32(sh) - sx;
    }
    std::vector<uint8_t> zrow(std::max(g_row_bytes, u_row_bytes));
    std::vector<float>   wz(k_in);
    auto min_correction = [&](const uint8_t * row, size_t row_bytes, size_t block, const ggml_type_traits * tr) {
        std::memcpy(zrow.data(), row, row_bytes);
        for (int64_t b = 0; b < k_in / 256; ++b) {
            std::memset(zrow.data() + b * block + 16, 0, block - 16);  // all codes (qs, and qh for Q5_K) zero
        }
        tr->to_float(zrow.data(), wz.data(), k_in);
        double c = 0;
        for (int64_t blk = 0; blk < k_in / 32; ++blk) {
            c += (double) wz[blk * 32] * sdelta[blk];
        }
        return c;
    };
    for (int64_t r = 0; r < n_out; ++r) {
        trg->to_float(gate[0].bytes.data() + r * g_row_bytes, wg.data(), k_in);
        tru->to_float(up[0].bytes.data() + r * u_row_bytes, wu.data(), k_in);
        double gq = min_correction(gate[0].bytes.data() + r * g_row_bytes, g_row_bytes, g_block, trg);
        double uq = min_correction(up[0].bytes.data() + r * u_row_bytes, u_row_bytes, u_block, tru);
        double g32 = 0, u32 = 0;
        for (int64_t i = 0; i < k_in; ++i) {
            gq  += (double) wg[i] * xq[i];
            uq  += (double) wu[i] * xq[i];
            g32 += (double) wg[i] * x[i];
            u32 += (double) wu[i] * x[i];
        }
        ref[r]   = gq / (1.0 + std::exp(-gq)) * uq;
        ref32[r] = g32 / (1.0 + std::exp(-g32)) * u32;
        ref_max  = std::fmax(ref_max, std::fabs(ref[r]));
    }
    for (int64_t r = 0; r < n_out; ++r) {
        const double e = y[r] - ref[r];
        err2          += e * e;
        ref2          += ref[r] * ref[r];
        err2_f32      += (y[r] - ref32[r]) * (y[r] - ref32[r]);
        max_rel        = std::fmax(max_rel, std::fabs(e) / ref_max);
    }
    double ref32_2 = 0;
    for (double v : ref32) {
        ref32_2 += v * v;
    }
    // q8 output: each value within half a quantization step (plus f16 rounding of d) of the f32 output.
    size_t q8_bad = 0;
    for (int64_t blk = 0; blk < n_out / 32; ++blk) {
        const uint8_t * grp = yq.data() + (blk / 4) * 144;
        ggml_fp16_t     dh, sh;
        std::memcpy(&dh, grp + 4 * (blk % 4), 2);
        std::memcpy(&sh, grp + 4 * (blk % 4) + 2, 2);
        const float d = ggml_fp16_to_fp32(dh);
        float       amax = 0, qsum = 0;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(y[blk * 32 + i]));
        }
        for (int i = 0; i < 32; ++i) {
            const float q = (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
            qsum         += q;
            if (std::fabs(q * d - y[blk * 32 + i]) > 0.5f * amax / 127.0f * 1.01f + amax * 2e-3f) {
                ++q8_bad;
            }
        }
        if (std::fabs(ggml_fp16_to_fp32(sh) - qsum * d) > 1e-3f * std::fmax(1.0f, std::fabs(qsum * d))) {
            ++q8_bad;
        }
    }
    const double nmse     = err2 / ref2;
    const double nmse_f32 = err2_f32 / ref32_2;
    std::printf("check layer0: NMSE vs q8-activation reference %.3g (max |err|/max|ref| %.3g), NMSE vs f32 "
                "activation %.3g, q8 output mismatches %zu/%lld\n",
                nmse, max_rel, nmse_f32, q8_bad, (long long) n_out);
    const bool pass = nmse < 1e-10 && max_rel < 1e-5 && nmse_f32 < 5e-4 && q8_bad == 0;

    // Timing: back-to-back dispatches cycling over the layers.
    for (int i = 0; i < 20; ++i) {
        dispatch(i % layer_count);
    }
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        dispatch(i % layer_count);
    }
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall (back-to-back, %d iters over %d layers), %.1f GB/s of gate+up weights\n",
                us, iters, layer_count, (gbytes + ubytes) / (us * 1e3));

    for (int l = 0; l < layer_count; ++l) {
        hrx_buffer_release(gb[l]);
        hrx_buffer_release(ub[l]);
    }
    hrx_buffer_release(ab);
    hrx_buffer_release(ob);
    hrx_buffer_release(qb);
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());  // also flushes an HRX_PROFILE_FILE
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
