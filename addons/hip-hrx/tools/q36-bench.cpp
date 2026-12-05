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

// q36-bench: standalone libhrx harness for the kernels/q36_*.hip code objects, on real GGUF
// tensors, checked against a CPU reference. No ggml backend involved.
//
//   q36-bench gemv <model.gguf> <name-format> <layer>...   e.g. "blk.%d.attn_qkv.weight" 0 1 2
//
// Weights of every listed layer are uploaded (so the timed loop cycles through more bytes than the
// 32 MB last-level cache), x is random. Prints max relative error vs a double-precision dot of the
// dequantized row and the time per dispatch (stream of back-to-back dispatches, one sync).

#include "hip/hip-code-objects.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
#include "hrx-tool-device.h"  // hrx_runtime.h + the owned-group SDK mapping

#include "ggml.h"
#include "gguf.h"

#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr)                                                                   \
    do {                                                                              \
        hrx_status_t _s = (expr);                                                     \
        if (!hrx_status_is_ok(_s)) {                                                  \
            char * _m = nullptr;                                                      \
            size_t _n = 0;                                                            \
            hrx_status_to_string(_s, &_m, &_n);                                       \
            std::fprintf(stderr, "FAIL %s: %.*s\n", #expr, (int) _n, _m ? _m : "");   \
            std::exit(1);                                                             \
        }                                                                             \
    } while (0)

namespace {

hrx_device_t device = nullptr;
hrx_stream_t stream = nullptr;

hrx_buffer_t upload(const void * data, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        buffer = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &buffer));
    if (data != nullptr) {
        CHECK(hrx_synchronous_h2d(device, data, buffer, 0, size));
    }
    return buffer;
}

struct Tensor {
    ggml_type            type;
    int64_t              ne0, ne1;
    std::vector<uint8_t> bytes;
};

Tensor read_tensor(const char * path, gguf_context * gguf, ggml_context * meta, const std::string & name) {
    const int64_t id = gguf_find_tensor(gguf, name.c_str());
    if (id < 0) {
        std::fprintf(stderr, "no tensor %s\n", name.c_str());
        std::exit(1);
    }
    const ggml_tensor * t = ggml_get_tensor(meta, name.c_str());
    Tensor              out{ t->type, t->ne[0], t->ne[1], std::vector<uint8_t>(ggml_nbytes(t)) };
    FILE *              f = std::fopen(path, "rb");
    std::fseek(f, (long) (gguf_get_data_offset(gguf) + gguf_get_tensor_offset(gguf, id)), SEEK_SET);
    if (std::fread(out.bytes.data(), 1, out.bytes.size(), f) != out.bytes.size()) {
        std::exit(1);
    }
    std::fclose(f);
    return out;
}

int gemv(int argc, char ** argv) {
    const char *  path = argv[2];
    const char *  fmt  = argv[3];
    ggml_context * meta = nullptr;
    gguf_init_params gp = { true, &meta };
    gguf_context *   gguf = gguf_init_from_file(path, gp);
    if (gguf == nullptr) {
        return 1;
    }
    std::vector<Tensor> weights;
    for (int i = 4; i < argc; ++i) {
        char name[256];
        std::snprintf(name, sizeof(name), fmt, std::atoi(argv[i]));
        weights.push_back(read_tensor(path, gguf, meta, name));
        if (weights.back().type != GGML_TYPE_Q8_0) {
            std::fprintf(stderr, "%s is not Q8_0\n", name);
            return 1;
        }
    }
    const uint32_t k = (uint32_t) weights[0].ne0, n = (uint32_t) weights[0].ne1;
    std::mt19937   rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    std::vector<float> x(k), addend(n);
    for (float & v : x) v = dist(rng);
    for (float & v : addend) v = dist(rng);

    char arch[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    size_t       size = 0;
    const void * code = ggml::hrx::hip_code_object_data("q36_q8_0_gemv", arch, &size);
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, code, size, "amdgpu", arch, &exe));
    uint32_t fn = 0;
    const char * sym = std::getenv("Q36_SYM") ? std::getenv("Q36_SYM") : "q36_q8_0_gemv_f32";
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(sym), &fn));

    std::vector<hrx_buffer_t> wbuf;
    for (const Tensor & t : weights) wbuf.push_back(upload(t.bytes.data(), t.bytes.size()));
    hrx_buffer_t xbuf = upload(x.data(), k * 4), abuf = upload(addend.data(), n * 4), ybuf = upload(nullptr, n * 4);

    const uint32_t        waves = std::getenv("Q36_W") ? std::atoi(std::getenv("Q36_W")) : 8;
    const uint32_t        rows_per_group = waves * (std::getenv("Q36_R") ? std::atoi(std::getenv("Q36_R")) : 2);
    hrx_dispatch_config_t config = { { (n + rows_per_group - 1) / rows_per_group, 1, 1 }, { waves * 32, 1, 1 }, 32 };
    struct { uint32_t k, n, flags; } c = { k, n, 1 };
    auto dispatch = [&](size_t l) {
        hrx_buffer_ref_t refs[4] = { { wbuf[l], 0, weights[l].bytes.size() }, { xbuf, 0, k * 4u }, { abuf, 0, n * 4u },
                                     { ybuf, 0, n * 4u } };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, sizeof(c), refs, 4, 0));
    };
    // correctness for every layer
    double worst = 0;
    std::vector<float> y(n), deq(k);
    const auto * traits = ggml_get_type_traits(GGML_TYPE_Q8_0);
    for (size_t l = 0; l < weights.size(); ++l) {
        dispatch(l);
        CHECK(hrx_stream_synchronize(stream));
        CHECK(hrx_synchronous_d2h(device, ybuf, 0, y.data(), n * 4));
        const size_t row_bytes = weights[l].bytes.size() / n;
        for (uint32_t r = 0; r < n; ++r) {
            traits->to_float(weights[l].bytes.data() + r * row_bytes, deq.data(), k);
            double want = addend[r], mag = std::fabs(addend[r]);
            for (uint32_t i = 0; i < k; ++i) {
                want += (double) deq[i] * x[i];
                mag += std::fabs((double) deq[i] * x[i]);
            }
            worst = std::fmax(worst, std::fabs(want - y[r]) / std::fmax(mag, 1e-6));
        }
    }
    // timing
    const int iters = 50;
    for (size_t l = 0; l < weights.size(); ++l) dispatch(l);
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int it = 0; it < iters; ++it)
        for (size_t l = 0; l < weights.size(); ++l) dispatch(l);
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() /
                      (iters * weights.size());
    const double bytes = (double) weights[0].bytes.size();
    std::printf("%s %s k=%u n=%u layers=%zu: max err/|terms| %.3g, %.1f us/dispatch, %.1f GB/s\n", sym, fmt, k, n,
                weights.size(), worst, us, bytes / us / 1e3);
    return worst < 1e-5 ? 0 : 2;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 5 || std::strcmp(argv[1], "gemv") != 0) {
        std::fprintf(stderr, "usage: q36-bench gemv <model.gguf> <name-format> <layer>...\n");
        return 1;
    }
    CHECK(hrx_gpu_initialize(0));
    CHECK(hrx_gpu_device_get(0, &device));
    CHECK(hrx_stream_create(device, 0, &stream));
    return gemv(argc, argv);
}
