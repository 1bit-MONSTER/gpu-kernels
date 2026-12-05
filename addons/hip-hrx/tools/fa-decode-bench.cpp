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

// ggml-hrx-fa-decode-bench: standalone check + timing of kernels/fa_decode.hip (one-token flash
// attention, head size 128) dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-fa-decode-bench Hq Hkv n_kv [chunk=64] [iters=2000] [masked_tail=7] [seed=1] [symbol=fa_decode_d128]
//   env FA_BENCH_CO=<code object, default fa_decode> FA_BENCH_WG=<workgroup size, default 256>
//   env FA_BENCH_KQ8=1: K as a q8_0 cache (34-byte blocks) for fa_decode_q8_d128 (FA_BENCH_CO=fa_decode_q8),
//       which takes a ninth parameter v_f16; FA_BENCH_VQ8=1 makes V q8_0 too (v_f16 = 0), otherwise V stays
//       f16 (v_f16 = 1, -ctk q8_0 alone). The reference reads the dequantized caches.
//
// Random q and f16 K/V caches (n_kv tokens, the last `masked_tail` cells masked with -inf as in a
// padded KV cache). Checks out against a double-precision reference and the q8_1_x4 copy against
// out, requires 5 repeats bit-identical, then times back-to-back dispatches over copies of the
// caches (>= 128 MB, DRAM-bound).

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
hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}
}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: %s Hq Hkv n_kv [chunk=64] [iters=2000] [masked_tail=7] [seed=1]\n", argv[0]);
        return 2;
    }
    const uint32_t Hq = std::atoi(argv[1]), Hkv = std::atoi(argv[2]), n_kv = std::atoi(argv[3]);
    const uint32_t C     = argc > 4 ? std::atoi(argv[4]) : 64;
    const int      iters = argc > 5 ? std::atoi(argv[5]) : 2000;
    const uint32_t tail  = argc > 6 ? std::atoi(argv[6]) : 7;
    const unsigned seed  = argc > 7 ? std::atoi(argv[7]) : 1;
    const char *   sym   = argc > 8 ? argv[8] : "fa_decode_d128";
    const uint32_t D = 128, S = (n_kv + C - 1) / C, G = Hq / Hkv;
    const float    scale = 1.0f / std::sqrt((float) D);
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> q(Hq * D);
    for (auto & x : q) x = nd(rng) * 2.0f;
    const size_t row = (size_t) Hkv * D;
    std::vector<uint16_t> kc(n_kv * row), vc(n_kv * row), mask(n_kv);
    for (auto & x : kc) x = ggml_fp32_to_fp16(nd(rng));
    for (auto & x : vc) x = ggml_fp32_to_fp16(nd(rng));
    for (uint32_t t = 0; t < n_kv; ++t) mask[t] = ggml_fp32_to_fp16(t + tail < n_kv ? 0.0f : -INFINITY);
    // q8_0 caches: quantize the f16 values, then the reference reads them dequantized
    const bool kq8 = std::getenv("FA_BENCH_KQ8") && std::atoi(std::getenv("FA_BENCH_KQ8")) != 0;
    const bool vq8 = kq8 && std::getenv("FA_BENCH_VQ8") && std::atoi(std::getenv("FA_BENCH_VQ8")) != 0;
    auto quantize_q8_0 = [](const std::vector<uint16_t> & cache, std::vector<uint8_t> & blocks) {
        blocks.assign(cache.size() / 32 * 34, 0);
        for (size_t b = 0; b < cache.size() / 32; ++b) {
            float amax = 0;
            for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(ggml_fp16_to_fp32(cache[b * 32 + i])));
            const ggml_fp16_t dh = ggml_fp32_to_fp16(amax / 127.0f);
            const float       d  = ggml_fp16_to_fp32(dh);
            std::memcpy(&blocks[b * 34], &dh, 2);
            for (int i = 0; i < 32; ++i) {
                const int8_t v = d > 0 ? (int8_t) std::lround(ggml_fp16_to_fp32(cache[b * 32 + i]) / d) : 0;
                blocks[b * 34 + 2 + i] = (uint8_t) v;
            }
        }
    };
    std::vector<uint8_t> kq, vq;
    std::vector<float>   kdq, vdq;  // dequantized values the reference reads (q8_0) or the f16 values
    auto dequant = [](const std::vector<uint8_t> & blocks, std::vector<float> & out) {
        out.resize(blocks.size() / 34 * 32);
        for (size_t b = 0; b < blocks.size() / 34; ++b) {
            ggml_fp16_t dh; std::memcpy(&dh, &blocks[b * 34], 2);
            const float d = ggml_fp16_to_fp32(dh);
            for (int i = 0; i < 32; ++i) out[b * 32 + i] = d * (float) (int8_t) blocks[b * 34 + 2 + i];
        }
    };
    auto widen = [](const std::vector<uint16_t> & cache, std::vector<float> & out) {
        out.resize(cache.size());
        for (size_t i = 0; i < cache.size(); ++i) out[i] = ggml_fp16_to_fp32(cache[i]);
    };
    if (kq8) { quantize_q8_0(kc, kq); dequant(kq, kdq); } else { widen(kc, kdq); }
    if (vq8) { quantize_q8_0(vc, vq); dequant(vq, vdq); } else { widen(vc, vdq); }
    // reference
    std::vector<double> ref(Hq * D);
    for (uint32_t h = 0; h < Hq; ++h) {
        const uint32_t kvh = h / G;
        std::vector<double> sc(n_kv);
        double m = -INFINITY;
        for (uint32_t t = 0; t < n_kv; ++t) {
            double d = 0;
            for (uint32_t i = 0; i < D; ++i) d += (double) (q[h * D + i] * scale) * kdq[t * row + kvh * D + i];
            sc[t] = d + ggml_fp16_to_fp32(mask[t]);
            m = std::max(m, sc[t]);
        }
        double l = 0;
        for (uint32_t t = 0; t < n_kv; ++t) { sc[t] = std::exp(sc[t] - m); l += sc[t]; }
        for (uint32_t i = 0; i < D; ++i) {
            double o = 0;
            for (uint32_t t = 0; t < n_kv; ++t) o += sc[t] * vdq[t * row + kvh * D + i];
            ref[h * D + i] = o / l;
        }
    }
    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char gpu[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, gpu, sizeof(gpu)));
    size_t co_size = 0;
    const char * co_name = std::getenv("FA_BENCH_CO") ? std::getenv("FA_BENCH_CO") : "fa_decode";
    const void * co = ggml::hrx::hip_code_object_data(co_name, gpu, &co_size);
    if (co == nullptr) { std::fprintf(stderr, "no fa_decode code object\n"); return 1; }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", gpu, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(sym), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));
    const size_t kbytes = kq8 ? kq.size() : kc.size() * 2, vbytes = vq8 ? vq.size() : vc.size() * 2;
    const void * khost = kq8 ? (const void *) kq.data() : (const void *) kc.data();
    const void * vhost = vq8 ? (const void *) vq.data() : (const void *) vc.data();
    const size_t cbytes = (kbytes + vbytes) / 2;
    const int copies = std::max(1, (int) ((128u << 20) / (2 * cbytes)) + 1);
    std::vector<hrx_buffer_t> kb(copies), vb(copies);
    for (int j = 0; j < copies; ++j) {
        kb[j] = device_buffer(device, kbytes); vb[j] = device_buffer(device, vbytes);
        CHECK(hrx_synchronous_h2d(device, khost, kb[j], 0, kbytes));
        CHECK(hrx_synchronous_h2d(device, vhost, vb[j], 0, vbytes));
    }
    hrx_buffer_t qb = device_buffer(device, q.size() * 4), mb = device_buffer(device, n_kv * 2);
    hrx_buffer_t ob = device_buffer(device, q.size() * 4);
    const size_t q8b = (size_t) Hq * D / 128 * 144;
    hrx_buffer_t q8 = device_buffer(device, q8b);
    const size_t mlb = (size_t) Hq * S * 2 * 4, pob = (size_t) Hq * S * D * 4;
    hrx_buffer_t mlbuf = device_buffer(device, mlb), pobuf = device_buffer(device, pob);
    const int slots = iters + 64;
    hrx_buffer_t cb = device_buffer(device, (size_t) slots * Hkv * 4);
    std::vector<uint32_t> zeros((size_t) slots * Hkv, 0);
    CHECK(hrx_synchronous_h2d(device, q.data(), qb, 0, q.size() * 4));
    CHECK(hrx_synchronous_h2d(device, mask.data(), mb, 0, n_kv * 2));
    // row strides count elements for f16 and q8_0 caches alike; fa_decode_q8_d128 takes v_f16 ninth
    struct { uint32_t n_kv, Hq, Hkv, scale_bits, krs, vrs, C, S, v_f16; } c = { n_kv, Hq, Hkv, 0, (uint32_t) row, (uint32_t) row, C, S, vq8 ? 0u : 1u };
    const size_t c_size = kq8 ? sizeof(c) : sizeof(c) - sizeof(uint32_t);
    std::memcpy(&c.scale_bits, &scale, 4);
    const hrx_dispatch_config_t config = { { Hkv * S, 1, 1 }, { (uint32_t) (std::getenv("FA_BENCH_WG") ? std::atoi(std::getenv("FA_BENCH_WG")) : 256), 1, 1 }, 32 };
    auto dispatch = [&](int j, int slot) {
        hrx_buffer_ref_t refs[9] = {
            { qb, 0, q.size() * 4 }, { kb[j], 0, kbytes }, { vb[j], 0, vbytes }, { mb, 0, n_kv * 2 },
            { ob, 0, q.size() * 4 }, { q8, 0, q8b }, { mlbuf, 0, mlb }, { pobuf, 0, pob },
            { cb, (size_t) slot * Hkv * 4, Hkv * 4 },
        };
        CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &c, c_size, refs, 9, 0));
    };
    std::vector<float> o(q.size()), o0; std::vector<uint8_t> qq(q8b), qq0;
    bool identical = true;
    for (int rep = 0; rep < 5; ++rep) {
        CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
        dispatch(0, 0);
        CHECK(hrx_stream_synchronize(stream));
        CHECK(hrx_synchronous_d2h(device, ob, 0, o.data(), o.size() * 4));
        CHECK(hrx_synchronous_d2h(device, q8, 0, qq.data(), q8b));
        if (rep == 0) { o0 = o; qq0 = qq; } else if (o != o0 || qq != qq0) identical = false;
    }
    double e2 = 0, r2 = 0, emax = 0, rmax = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = o[i] - ref[i];
        e2 += e * e; r2 += ref[i] * ref[i]; emax = std::max(emax, std::fabs(e)); rmax = std::max(rmax, std::fabs(ref[i]));
    }
    size_t q8_bad = 0;
    for (uint32_t blk = 0; blk < Hq * D / 32; ++blk) {
        const uint8_t * grp = qq.data() + (blk / 4) * 144;
        ggml_fp16_t dh; std::memcpy(&dh, grp + 4 * (blk % 4), 2);
        const float d = ggml_fp16_to_fp32(dh);
        float amax = 0;
        for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(o[blk * 32 + i]));
        for (int i = 0; i < 32; ++i)
            if (std::fabs((int8_t) grp[16 + 32 * (blk % 4) + i] * d - o[blk * 32 + i]) > 0.5f * amax / 127.0f * 1.01f + amax * 2e-3f) ++q8_bad;
    }
    std::printf("%s Hq=%u Hkv=%u n_kv=%u C=%u S=%u: NMSE %.3g max|err|/max|ref| %.3g, q8 mismatches %zu, 5 repeats bit-identical: %s\n",
                sym, Hq, Hkv, n_kv, C, S, e2 / r2, emax / rmax, q8_bad, identical ? "yes" : "NO");
    const bool pass = e2 / r2 < 1e-9 && emax / rmax < 1e-4 && q8_bad == 0 && identical;
    for (int i = 0; i < 20; ++i) dispatch(i % copies, iters + (i % 64));
    CHECK(hrx_stream_synchronize(stream));
    CHECK(hrx_synchronous_h2d(device, zeros.data(), cb, 0, zeros.size() * 4));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) dispatch(i % copies, i);
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    std::printf("timing: %.2f us/dispatch wall (back-to-back over %d cache copies), %.1f GB/s of K+V\n", us, copies, 2 * cbytes / (us * 1e3));
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
