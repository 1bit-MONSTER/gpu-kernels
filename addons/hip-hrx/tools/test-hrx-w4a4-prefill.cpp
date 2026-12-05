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

// test-hrx-w4a4-prefill: exact-reference check of kernels/hrx_prefill_w4a4.hip through libhrx (no
// HIP runtime), on generated Q4_0 weights and f32 activations.
//
//   test-hrx-w4a4-prefill <code-object> quant  <K> <T>
//   test-hrx-w4a4-prefill <code-object> mm     <K> <N> <T> [bias 0|1] [residual 0|1]
//   test-hrx-w4a4-prefill <code-object> mmid   <K> <N> <T> <routes> <experts>
//   test-hrx-w4a4-prefill <code-object> swiglu <K> <N> <T> <routes> <experts>
//
// Unlike test-backend-ops, the CPU reference here applies the *same* 4-bit activation quantization
// the kernel does (32-element blocks, scale amax/7, round-to-nearest, clamp to [-8,7], codes in the
// iu4 operand order), so a comparison against it isolates the kernel itself: nibble packing, the
// WMMA fragment layout, the per-block scale indexing, the expert-table gather, column masking and
// the tails. The tolerance is 2e-4 of an output row's largest reference magnitude, i.e. f32
// accumulation order only; a packing or layout bug lands at O(1).
//
// `mmid` and `swiglu` build the routing a real MoE graph has: every route of a token reads that
// token's activation row (in_route_count = 1), the expert table is counts[E] then
// assignments[E][T] with assignment = token * routes + route, and each token picks `routes`
// distinct experts.
//
// `quant` compares the kernel's hrx_w4a4_quantize_qs output (payload and scales) against the CPU
// quantizer byte for byte.
//
// Environment: SEED (default 1), GPU_LOCK=<file> (flock it for the GPU part), TCTL_MAX=<C> (refuse
// the GPU part at or above it, exit 4). Exit 0 = all checks pass, 3 = mismatch, 1 = setup failure.
//
// Not part of the CMake build. Build from a llama.cpp source root:
//   amdclang++ -O2 -std=c++17 <gpu-kernels>/addons/hip-hrx/tools/test-hrx-w4a4-prefill.cpp \
//     -I ggml/include -I <hrx-system>/libhrx/include -L build/bin -lggml-base \
//     -L <dir of libhrx.so> -lhrx -lpthread -o test-hrx-w4a4-prefill
// The code object is build/ggml/src/ggml-hrx/hip-code-objects/hrx_prefill_w4a4.gfx1151.hsaco. Run
// with IREE_HAL_AMDGPU_LIBHSA_PATH pointing at the TheRock libhsa-runtime64.so.1.

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
#include "hrx-tool-device.h"  // hrx_runtime.h + the owned-group SDK mapping

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/file.h>
#include <unistd.h>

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

constexpr uint32_t QK4 = 32;   // one 32-wide K block, like the kernel
constexpr uint32_t MT  = 64;   // rows per tile
constexpr uint32_t NW = 4;     // waves
constexpr uint32_t QTHREADS = 128;

struct BlockQ4_0 {
    ggml_fp16_t d;
    uint8_t     qs[16];
};
static_assert(sizeof(BlockQ4_0) == 18, "Q4_0 block is 18 bytes");

// the quantizer's arithmetic, in f32, exactly as the kernel writes it
float act_rscale(float amax) { return amax > 0.0f ? 7.0f / amax : 0.0f; }
float act_scale(float amax) { return amax > 0.0f ? amax * (1.0f / 7.0f) : 0.0f; }

// payload + scales for one token row, mirroring hrx_w4a4_quantize_qs
void quantize_row(const float * x, uint32_t k, uint8_t * qs, float * ds) {
    for (uint32_t g = 0; g < k / QK4; ++g) {
        const float * src = x + g * QK4;
        float         amax = 0.0f;
        for (uint32_t i = 0; i < QK4; ++i) {
            amax = std::fmax(amax, std::fabs(src[i]));
        }
        const float rscale = act_rscale(amax);
        uint32_t    packed[4] = { 0, 0, 0, 0 };
        for (uint32_t w = 0; w < 4; ++w) {
            uint32_t dword = 0;
            for (uint32_t i = 0; i < 8; ++i) {
                int qv = (int) rintf(src[8 * w + i] * rscale);
                qv     = qv < -8 ? -8 : (qv > 7 ? 7 : qv);
                dword |= ((uint32_t) qv & 0xFu) << (4 * i);
            }
            packed[w] = dword;
        }
        std::memcpy(qs + (size_t) g * 16, packed, 16);
        ds[g] = act_scale(amax);
    }
}

int code_of(const BlockQ4_0 & b, uint32_t k) {  // element k of a block: low nibble byte k, high nibble byte k-16
    const uint8_t byte = b.qs[k & 15];
    return (k < 16 ? (byte & 0xF) : (byte >> 4)) - 8;
}

float round_f16(float v) { return ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)); }

int read_tctl() {
    DIR * d = opendir("/sys/class/hwmon");
    if (!d) return -1;
    int t = -1;
    while (dirent * e = readdir(d)) {
        const std::string base = std::string("/sys/class/hwmon/") + e->d_name;
        FILE * f = fopen((base + "/name").c_str(), "r");
        if (!f) continue;
        char name[64] = {};
        const bool ok = fgets(name, sizeof(name), f) != nullptr;
        fclose(f);
        if (!ok || strncmp(name, "k10temp", 7) != 0) continue;
        FILE * tf = fopen((base + "/temp1_input").c_str(), "r");
        if (tf) {
            long v = 0;
            if (fscanf(tf, "%ld", &v) == 1) t = (int) (v / 1000);
            fclose(tf);
        }
        break;
    }
    closedir(d);
    return t;
}

struct Buffers {
    hrx_stream_t st = nullptr;
    hrx_buffer_t alloc(size_t bytes) {
        hrx_buffer_t b = nullptr;
        CHECK(hrx_buffer_allocate(st, std::max(bytes, (size_t) 4), HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_BUFFER_USAGE_DEFAULT, &b));
        return b;
    }
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 4) {
        std::fprintf(stderr, "usage: see header\n");
        return 2;
    }
    const char * co_path = argv[1];
    const std::string mode = argv[2];
    const uint32_t    K    = (uint32_t) atoi(argv[3]);
    const bool        quant_only = mode == "quant";

    std::mt19937                    rng(getenv("SEED") ? (uint32_t) atoi(getenv("SEED")) : 1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> nd4(0, 15);
    std::uniform_real_distribution<float> ud(0.005f, 0.05f);

    // ---------------------------------------------------------------- quantizer check --------
    if (quant_only) {
        const uint32_t T = (uint32_t) atoi(argv[4]);
        std::vector<float>    x((size_t) K * T);
        for (auto & v : x) v = nd(rng);
        std::vector<uint8_t> qs_cpu((size_t) T * K / 2);
        std::vector<float>   ds_cpu((size_t) T * K / 32);
        for (uint32_t t = 0; t < T; ++t) {
            quantize_row(x.data() + (size_t) t * K, K, qs_cpu.data() + (size_t) t * K / 2, ds_cpu.data() + (size_t) t * K / 32);
        }

        if (const char * tm = getenv("TCTL_MAX")) {
            const int t = read_tctl();
            if (t >= atoi(tm)) {
                std::fprintf(stderr, "FAIL: Tctl %d C >= %s C, GPU part refused\n", t, tm);
                return 4;
            }
        }
        if (const char * lp = getenv("GPU_LOCK")) {
            const int fd = open(lp, O_RDWR | O_CREAT, 0644);
            if (fd < 0 || flock(fd, LOCK_EX) != 0) {
                std::fprintf(stderr, "FAIL: cannot lock %s\n", lp);
                return 1;
            }
        }
        CHECK(hrx_gpu_initialize(0));
        hrx_device_t dev = nullptr;
        CHECK(hrx_gpu_device_get(0, &dev));
        char arch[64] = {};
        CHECK(hrx_device_get_property(dev, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
        hrx_executable_t exe = nullptr;
        CHECK(hrx_executable_load_file(dev, co_path, "amdgpu", arch, &exe));
        uint32_t ord = 0;
        CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id("hrx_w4a4_quantize_qs"), &ord));
        Buffers b;
        CHECK(hrx_stream_create(dev, 0, &b.st));
        hrx_buffer_t bx  = b.alloc(x.size() * 4);
        hrx_buffer_t bqs = b.alloc(qs_cpu.size());
        hrx_buffer_t bds = b.alloc(ds_cpu.size() * 4);
        CHECK(hrx_stream_synchronize(b.st));
        CHECK(hrx_synchronous_h2d(dev, x.data(), bx, 0, x.size() * 4));
        // poison the outputs so a missing store shows up
        std::vector<uint8_t> qs_gpu(qs_cpu.size(), 0xAA);
        std::vector<float>   ds_gpu(ds_cpu.size(), -1234.5f);
        CHECK(hrx_synchronous_h2d(dev, qs_gpu.data(), bqs, 0, qs_gpu.size()));
        CHECK(hrx_synchronous_h2d(dev, ds_gpu.data(), bds, 0, ds_gpu.size() * 4));

        const uint32_t cq[5] = { T, K, K / 2, K / 32, K / 32 };
        hrx_dispatch_config_t cfgq = { { (T * (K / 32) + QTHREADS - 1) / QTHREADS, 1, 1 }, { QTHREADS, 1, 1 }, 32 };
        std::vector<hrx_buffer_ref_t> rq = { { bx, 0, x.size() * 4 }, { bqs, 0, qs_cpu.size() }, { bds, 0, ds_cpu.size() * 4 } };
        CHECK(hrx_stream_dispatch(b.st, exe, ord, &cfgq, cq, sizeof(cq), rq.data(), rq.size(), 0));
        CHECK(hrx_stream_synchronize(b.st));
        CHECK(hrx_synchronous_d2h(dev, bqs, 0, qs_gpu.data(), qs_gpu.size()));
        CHECK(hrx_synchronous_d2h(dev, bds, 0, ds_gpu.data(), ds_gpu.size() * 4));

        size_t bad_payload = 0, bad_scale = 0;
        for (size_t i = 0; i < qs_cpu.size(); ++i) {
            if (qs_gpu[i] != qs_cpu[i]) ++bad_payload;
        }
        for (size_t i = 0; i < ds_cpu.size(); ++i) {
            if (ds_gpu[i] != ds_cpu[i]) ++bad_scale;
        }
        std::printf("quantize_qs K=%u T=%u: payload mismatches %zu/%zu, scale mismatches %zu/%zu\n", K, T, bad_payload,
                    qs_cpu.size(), bad_scale, ds_cpu.size());
        return (bad_payload == 0 && bad_scale == 0) ? 0 : 3;
    }

    // ---------------------------------------------------------------- GEMM check -------------
    const bool     mmid   = mode == "mmid" || mode == "swiglu";
    const bool     swiglu = mode == "swiglu";
    const uint32_t N      = (uint32_t) atoi(argv[4]);
    const uint32_t T      = (uint32_t) atoi(argv[5]);
    uint32_t       R = 1, E = 1;
    bool           has_bias = false, has_residual = false;
    if (mmid) {
        R = (uint32_t) atoi(argv[6]);
        E = (uint32_t) atoi(argv[7]);
    } else {
        has_bias     = argc > 6 && atoi(argv[6]) != 0;
        has_residual = argc > 7 && atoi(argv[7]) != 0;
    }
    if (K % QK4 != 0 || K < QK4 || N < 1 || T < 1 || (mmid && (R < 1 || E < 1))) {
        std::fprintf(stderr, "bad shapes\n");
        return 2;
    }

    const uint32_t kb_count = K / QK4;
    const size_t   w_nb_n   = (size_t) kb_count * 18;         // Q4_0 row bytes
    const uint32_t w_nb_g   = (uint32_t) (w_nb_n * N);        // expert stride (contiguous)
    const size_t   w_bytes  = (size_t) E * w_nb_g;
    const size_t   pay_bytes = (size_t) T * K / 2;
    const size_t   scl_bytes = (size_t) T * (K / 32) * 4;

    // weights (Q4_0 blocks, random codes and scales)
    std::vector<uint8_t> w(w_bytes);
    for (size_t blk = 0; blk < w_bytes / 18; ++blk) {
        BlockQ4_0 b{};
        b.d = ggml_fp32_to_fp16(ud(rng));
        for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) (nd4(rng) | (nd4(rng) << 4));
        std::memcpy(w.data() + blk * 18, &b, 18);
    }
    std::vector<uint8_t> w_up(swiglu ? w_bytes : 4);
    if (swiglu) {  // a second, independent Q4_0 matrix for the up projection
        for (size_t blk = 0; blk < w_bytes / 18; ++blk) {
            BlockQ4_0 b{};
            b.d = ggml_fp32_to_fp16(ud(rng));
            for (int i = 0; i < 16; ++i) b.qs[i] = (uint8_t) (nd4(rng) | (nd4(rng) << 4));
            std::memcpy(w_up.data() + blk * 18, &b, 18);
        }
    }

    // activations: one row per token, every route of a token reads that row (in_route_count = 1)
    std::vector<float> x((size_t) K * T);
    for (auto & v : x) v = nd(rng);
    std::vector<uint8_t> qs((size_t) T * K / 2);
    std::vector<float>   ds((size_t) T * K / 32);
    for (uint32_t t = 0; t < T; ++t) {
        quantize_row(x.data() + (size_t) t * K, K, qs.data() + (size_t) t * K / 2, ds.data() + (size_t) t * K / 32);
    }

    // routing: each token picks R distinct experts; the table is counts[E] then assignments[E][T]
    std::vector<int32_t>                table;
    std::vector<std::vector<uint32_t>>  rows_of(E);
    if (mmid) {
        for (uint32_t t = 0; t < T; ++t) {
            std::vector<uint32_t> perm(E);
            for (uint32_t e = 0; e < E; ++e) perm[e] = e;
            std::shuffle(perm.begin(), perm.end(), rng);
            for (uint32_t r = 0; r < R && r < E; ++r) rows_of[perm[r]].push_back(t * R + r);
        }
        table.assign((size_t) E + (size_t) E * T, 0);
        for (uint32_t e = 0; e < E; ++e) {
            std::sort(rows_of[e].begin(), rows_of[e].end());
            table[e] = (int32_t) rows_of[e].size();
            for (size_t i = 0; i < rows_of[e].size(); ++i) table[(size_t) E + (size_t) e * T + i] = (int32_t) rows_of[e][i];
        }
    }

    const uint32_t out_nb_r = N;
    const uint32_t out_nb_t = mmid ? N * R : N;
    const size_t   out_elems = mmid ? (size_t) N * R * T : (size_t) N * T;
    std::vector<float> biasv(has_bias ? N : 4, 0.25f);
    std::vector<float> resid(has_residual ? out_elems : 4, 0.5f);
    for (size_t i = 0; i < resid.size(); ++i) resid[i] = 0.5f * (float) (i % 7) - 1.0f;
    for (uint32_t i = 0; i < biasv.size(); ++i) biasv[i] = 0.25f * (float) (i % 5) - 0.5f;

    // ---------------------------------------------------------------- CPU reference ---------
    std::vector<float> ref(out_elems, 0.0f);
    auto row_ref = [&](uint32_t g, const uint8_t * gate_w, const uint8_t * up_w, size_t x_row, size_t out_row) {
        // Σ_blocks d_a * d_w * Σ_k a_int * (code - 8), accumulated in double, from the same int4
        // activations the kernel reads
        std::vector<double> acc(N, 0.0), accu(swiglu ? N : 0, 0.0);
        for (uint32_t nb = 0; nb < kb_count; ++nb) {
            const float die = ds[x_row / K * (K / 32) + nb];
            const uint8_t * apay = qs.data() + (x_row / K) * (K / 2) + (size_t) nb * 16;
            int a_int[32];
            for (int i = 0; i < 32; ++i) {
                const uint8_t byte = apay[i / 2];
                const int     qv = (i & 1) ? (byte >> 4) : (byte & 0xF);
                a_int[i] = qv >= 8 ? qv - 16 : qv;
            }
            for (uint32_t n = 0; n < N; ++n) {
                BlockQ4_0 b{};
                std::memcpy(&b, gate_w + (size_t) n * w_nb_n + (size_t) nb * 18, 18);
                const double dw = (double) ggml_fp16_to_fp32(b.d);
                int          isum = 0;
                for (int i = 0; i < 32; ++i) isum += a_int[i] * code_of(b, (uint32_t) i);
                acc[n] += (double) die * dw * (double) isum;
                if (swiglu) {
                    BlockQ4_0 bu{};
                    std::memcpy(&bu, up_w + (size_t) n * w_nb_n + (size_t) nb * 18, 18);
                    const double dwu = (double) ggml_fp16_to_fp32(bu.d);
                    int          iu  = 0;
                    for (int i = 0; i < 32; ++i) iu += a_int[i] * code_of(bu, (uint32_t) i);
                    accu[n] += (double) die * dwu * (double) iu;
                }
            }
        }
        for (uint32_t n = 0; n < N; ++n) {
            if (swiglu) {
                ref[out_row + n] = (float) (acc[n] / (1.0 + std::exp(-acc[n])) * accu[n]);
            } else {
                double v = acc[n];
                if (has_bias) v += (double) biasv[n];
                if (has_residual) v += (double) resid[out_row + n];
                ref[out_row + n] = (float) v;
            }
        }
    };
    if (mmid) {
        for (uint32_t g = 0; g < E; ++g) {
            const uint8_t * gw = w.data() + (size_t) g * w_nb_g;
            const uint8_t * uw = w_up.data() + (size_t) g * w_nb_g;
            for (uint32_t a : rows_of[g]) {
                const uint32_t t = a / R, r = a % R;
                row_ref(g, gw, uw, (size_t) t * K, (size_t) t * out_nb_t + (size_t) r * out_nb_r);
            }
        }
    } else {
        for (uint32_t t = 0; t < T; ++t) row_ref(0, w.data(), w_up.data(), (size_t) t * K, (size_t) t * out_nb_t);
    }

    if (const char * rd = getenv("REF_DUMP")) {  // dump every input and the reference for an independent check
        auto wr = [&](const char * nm, const void * p, size_t bytes) {
            FILE * f = fopen((std::string(rd) + "/" + nm).c_str(), "wb");
            if (!f || fwrite(p, 1, bytes, f) != bytes) { std::fprintf(stderr, "cannot write %s\n", nm); std::exit(1); }
            fclose(f);
        };
        const int32_t params[7] = { (int32_t) K, (int32_t) N, (int32_t) T, (int32_t) R, (int32_t) E,
                                    mmid ? 1 : 0, swiglu ? 1 : 0 };
        wr("params.i32", params, sizeof(params));
        wr("x.f32", x.data(), x.size() * 4);
        wr("w.bin", w.data(), w_bytes);
        if (swiglu) wr("wup.bin", w_up.data(), w_bytes);
        wr("qs.bin", qs.data(), qs.size());
        wr("ds.f32", ds.data(), ds.size() * 4);
        if (!table.empty()) wr("table.i32", table.data(), table.size() * 4);
        if (has_bias) wr("bias.f32", biasv.data(), (size_t) N * 4);
        if (has_residual) wr("resid.f32", resid.data(), out_elems * 4);
        wr("ref.f32", ref.data(), out_elems * 4);
        return 0;
    }

    if (getenv("REF_ONLY")) return 0;

    // ---------------------------------------------------------------- GPU -------------------
    if (const char * tm = getenv("TCTL_MAX")) {
        const int t = read_tctl();
        if (t >= atoi(tm)) {
            std::fprintf(stderr, "FAIL: Tctl %d C >= %s C, GPU part refused\n", t, tm);
            return 4;
        }
    }
    if (const char * lp = getenv("GPU_LOCK")) {
        const int fd = open(lp, O_RDWR | O_CREAT, 0644);
        if (fd < 0 || flock(fd, LOCK_EX) != 0) {
            std::fprintf(stderr, "FAIL: cannot lock %s\n", lp);
            return 1;
        }
    }
    CHECK(hrx_gpu_initialize(0));
    hrx_device_t dev = nullptr;
    CHECK(hrx_gpu_device_get(0, &dev));
    char arch[64] = {};
    CHECK(hrx_device_get_property(dev, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_file(dev, co_path, "amdgpu", arch, &exe));
    Buffers b;
    CHECK(hrx_stream_create(dev, 0, &b.st));

    hrx_buffer_t bq = b.alloc(qs.size()), bd = b.alloc(ds.size() * 4), bw = b.alloc(w_bytes);
    hrx_buffer_t bu = b.alloc(swiglu ? w_bytes : 4), bt = b.alloc(table.size() * 4);
    hrx_buffer_t bb = b.alloc(has_bias ? N * 4 : 4), br = b.alloc(has_residual ? out_elems * 4 : 4);
    hrx_buffer_t bo = b.alloc(out_elems * 4);
    CHECK(hrx_stream_synchronize(b.st));
    CHECK(hrx_synchronous_h2d(dev, qs.data(), bq, 0, qs.size()));
    CHECK(hrx_synchronous_h2d(dev, ds.data(), bd, 0, ds.size() * 4));
    CHECK(hrx_synchronous_h2d(dev, w.data(), bw, 0, w_bytes));
    if (swiglu) CHECK(hrx_synchronous_h2d(dev, w_up.data(), bu, 0, w_bytes));
    if (!table.empty()) CHECK(hrx_synchronous_h2d(dev, table.data(), bt, 0, table.size() * 4));
    if (has_bias) CHECK(hrx_synchronous_h2d(dev, biasv.data(), bb, 0, N * 4));
    if (has_residual) CHECK(hrx_synchronous_h2d(dev, resid.data(), br, 0, out_elems * 4));
    std::vector<float> nanfill(out_elems, NAN);
    CHECK(hrx_synchronous_h2d(dev, nanfill.data(), bo, 0, out_elems * 4));

    const uint32_t c14[14] = { K, N, T, R, 1 /*in_route_count*/, E, 0 /*in_nb_g*/, K /*in_nb_r*/, K /*in_nb_t*/,
                               0 /*out_nb_g*/, out_nb_r, out_nb_t, w_nb_g, (uint32_t) w_nb_n };
    const uint32_t c16[16] = { K, N, T, R, 1, E, 0, K, K, 0, out_nb_r, out_nb_t, w_nb_g, (uint32_t) w_nb_n,
                               has_bias ? 1u : 0u, has_residual ? 1u : 0u };

    char kname[96];
    const uint32_t COLS = swiglu ? 16 * NW : 32 * NW;
    if (swiglu) {
        snprintf(kname, sizeof(kname), "hrx_prefill_w4a4_mmid_swiglu_q4_0_m%u_w%u", MT, NW);
    } else if (mmid) {
        snprintf(kname, sizeof(kname), "hrx_prefill_w4a4_mmid_q4_0_m%u_w%u", MT, NW);
    } else {
        snprintf(kname, sizeof(kname), "hrx_prefill_w4a4_mm_q4_0_m%u_w%u", MT, NW);
    }
    uint32_t ord = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(kname), &ord));

    hrx_dispatch_config_t cfg = { { (N + COLS - 1) / COLS, mmid ? E : 1u, mmid ? 1u : (T + MT - 1) / MT },
                                  { 32 * NW, 1, 1 }, 32 };
    std::vector<hrx_buffer_ref_t> refs;
    refs.push_back({ bq, 0, qs.size() });
    refs.push_back({ bd, 0, ds.size() * 4 });
    if (mmid) refs.push_back({ bt, 0, table.size() * 4 });
    refs.push_back({ bw, 0, w_bytes });
    if (swiglu) refs.push_back({ bu, 0, w_bytes });
    if (!mmid) {
        refs.push_back({ bb, 0, has_bias ? N * 4 : 4 });
        refs.push_back({ br, 0, has_residual ? out_elems * 4 : 4 });
    }
    refs.push_back({ bo, 0, out_elems * 4 });
    CHECK(hrx_stream_dispatch(b.st, exe, ord, &cfg, mmid ? c14 : c16, mmid ? sizeof(c14) : sizeof(c16), refs.data(),
                              refs.size(), 0));
    CHECK(hrx_stream_synchronize(b.st));
    std::vector<float> out(out_elems);
    CHECK(hrx_synchronous_d2h(dev, bo, 0, out.data(), out_elems * 4));

    // Compare per output row against that row's largest reference magnitude. A row whose reference is
    // all but zero (cancellation, or N == 1) would turn f32 noise into a huge relative error, so the
    // row scale is floored at 1e-3 of the whole output's largest magnitude: that still catches any
    // packing/layout bug (those land at O(1) of the full scale) without failing on rounding noise.
    double global_max = 1e-30;
    for (size_t i = 0; i < out_elems; ++i) global_max = std::max(global_max, (double) std::fabs(ref[i]));
    double max_err = 0, worst_diff = 0, worst_ref = 0;
    size_t bad = 0, checked = 0;
    for (size_t r0 = 0; r0 < out_elems; r0 += N) {
        double scale = 0.0;
        for (uint32_t n = 0; n < N; ++n) scale = std::max(scale, (double) std::fabs(ref[r0 + n]));
        scale = std::max(scale, 1e-3 * global_max);
        for (uint32_t n = 0; n < N; ++n) {
            const double diff = std::fabs((double) out[r0 + n] - ref[r0 + n]);
            const double e    = diff / scale;
            if (!(e <= 2e-4)) ++bad;
            if (diff > worst_diff) { worst_diff = diff; worst_ref = (double) ref[r0 + n]; }
            max_err = std::max(max_err, std::isnan(e) ? 1e30 : e);
            ++checked;
        }
    }
    std::printf("  (global max |ref| %.3e, worst |diff| %.3e at ref %.3e)\n", global_max, worst_diff, worst_ref);
    char shape[96];
    if (mmid) {
        snprintf(shape, sizeof(shape), "K=%u N=%u T=%u R=%u E=%u", K, N, T, R, E);
    } else {
        snprintf(shape, sizeof(shape), "K=%u N=%u T=%u bias=%d residual=%d", K, N, T, (int) has_bias, (int) has_residual);
    }
    std::printf("%-44s %-34s max_err=%.2e bad=%zu/%zu %s\n", kname, shape, max_err, bad, checked,
                bad == 0 ? "PASS" : "FAIL");
    return bad == 0 ? 0 : 3;
}
