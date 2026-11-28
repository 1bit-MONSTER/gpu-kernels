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

// test-iq2s-decode: the IQ2_S MoE decode kernels (kernels/moe_decode_mmid.hip moe_decode_mmid_iq2_s /
// moe_decode_swiglu_iq2_s) on the device, over the one-token route and the batched 2..8-token route, against a
// CPU reference built from ggml itself: weights quantized by ggml_quantize_chunk and dequantized by ggml's IQ2_S
// to_float, activations quantized the way the kernel stages them (per 32 values, d = amax / 127, q = round(x / d)),
// dot products in double. PASS: every output within 2e-3 of its row's largest reference magnitude, and NMSE
// reported per case.
//
//   test-iq2s-decode [K=2560] [N=640] [E=32] [seed=1]
//
// Build (from the add-on directory; <ggml> = a llama.cpp build with libggml-base):
//   amdclang++ -x hip -std=c++17 --offload-arch=gfx1151 -O2 -fgpu-rdc -I kernels -I . -I <llama.cpp>/ggml/include
//       tools/test-iq2s-decode.hip kernels/moe_decode_mmid.hip -L <ggml>/bin -lggml-base -Wl,-rpath,<ggml>/bin

#include "ggml.h"

// The kernels are compiled under opaque ids (kernels/hrx_kernel_ids.h): the aliases map the readable names used
// below onto them.
#include "hrx_kernel_aliases.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define HIP_OK(x)                                                                                                   \
    do {                                                                                                            \
        hipError_t e_ = (x);                                                                                        \
        if (e_ != hipSuccess) {                                                                                     \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));                  \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)

extern "C" __global__ void moe_decode_mmid_iq2_s(const uint8_t *, const float *, const int32_t *, float *, uint32_t,
                                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void moe_decode_swiglu_iq2_s(const uint8_t *, const uint8_t *, const float *, const int32_t *,
                                                   float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                   uint32_t);

// the kernel's activation staging: per 32 values d = amax / 127 (f32), q = round(x / d)
static void quantize_like_kernel(const float * x, int64_t K, double * dq) {
    for (int64_t b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(x[b * 32 + j]));
        }
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
            dq[b * 32 + j] = (double) std::round(x[b * 32 + j] * id) * d;
        }
    }
}

int main(int argc, char ** argv) {
    const int64_t  K    = argc > 1 ? atoll(argv[1]) : 2560;
    const int64_t  N    = argc > 2 ? atoll(argv[2]) : 640;
    const int64_t  E    = argc > 3 ? atoll(argv[3]) : 32;
    const uint32_t seed = argc > 4 ? (uint32_t) atoll(argv[4]) : 1;
    if (K % 256 != 0 || K > 8192) {
        std::fprintf(stderr, "K must be a multiple of 256 and at most 8192\n");
        return 2;
    }
    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 0.02f), nx(0.0f, 1.0f);
    const ggml_type                 type = GGML_TYPE_IQ2_S;
    const size_t                    row  = ggml_row_size(type, K);
    ggml_quantize_init(type);
    std::vector<uint8_t> wg((size_t) (E * N) * row), wu((size_t) (E * N) * row);
    std::vector<float>   gf((size_t) (E * N * K)), uf((size_t) (E * N * K));
    {
        std::vector<float> src((size_t) (E * N * K));
        for (std::vector<uint8_t> * w : { &wg, &wu }) {
            for (auto & v : src) {
                v = nd(rng);
            }
            ggml_quantize_chunk(type, src.data(), w->data(), 0, E * N, K, nullptr);
        }
        const auto * tr = ggml_get_type_traits(type);
        tr->to_float(wg.data(), gf.data(), E * N * K);
        tr->to_float(wu.data(), uf.data(), E * N * K);
    }
    uint8_t * wg_d = nullptr, * wu_d = nullptr;
    HIP_OK(hipMalloc(&wg_d, wg.size()));
    HIP_OK(hipMalloc(&wu_d, wu.size()));
    HIP_OK(hipMemcpy(wg_d, wg.data(), wg.size(), hipMemcpyHostToDevice));
    HIP_OK(hipMemcpy(wu_d, wu.data(), wu.size(), hipMemcpyHostToDevice));

    struct Case {
        uint32_t tokens, routes, input_rows;
    };
    size_t bad_total = 0, checks = 0;
    for (const Case c : { Case{ 1, 10, 1 }, Case{ 1, 8, 8 }, Case{ 2, 10, 1 }, Case{ 4, 10, 1 }, Case{ 5, 1, 1 },
                          Case{ 8, 10, 1 }, Case{ 8, 4, 4 } }) {
        const uint32_t     stride = c.routes + 1;
        std::vector<float> x((size_t) (c.tokens * c.input_rows * K));
        for (auto & v : x) {
            v = nx(rng);
        }
        std::vector<int32_t> ids((size_t) (c.tokens * stride), -3);
        for (uint32_t t = 0; t < c.tokens; ++t) {
            for (uint32_t r = 0; r < c.routes; ++r) {
                ids[t * stride + r] = (int32_t) ((t * 7 + r * 3 + seed) % E);
            }
        }
        std::vector<double> mref((size_t) (c.tokens * c.routes * N)), sref(mref.size()), xq((size_t) K);
        for (uint32_t t = 0; t < c.tokens; ++t) {
            for (uint32_t r = 0; r < c.routes; ++r) {
                quantize_like_kernel(x.data() + ((size_t) t * c.input_rows + (c.input_rows == 1 ? 0 : r)) * K, K,
                                     xq.data());
                const int64_t e = ids[t * stride + r];
                for (int64_t n = 0; n < N; ++n) {
                    double a = 0.0, b = 0.0;
                    for (int64_t k = 0; k < K; ++k) {
                        a += (double) gf[(size_t) ((e * N + n) * K + k)] * xq[k];
                        b += (double) uf[(size_t) ((e * N + n) * K + k)] * xq[k];
                    }
                    mref[(size_t) ((t * c.routes + r) * N + n)] = a;
                    sref[(size_t) ((t * c.routes + r) * N + n)] = a / (1.0 + std::exp(-a)) * b;
                }
            }
        }
        float *   x_d = nullptr, * out_d = nullptr;
        int32_t * ids_d = nullptr;
        HIP_OK(hipMalloc(&x_d, x.size() * 4));
        HIP_OK(hipMalloc(&ids_d, ids.size() * 4));
        HIP_OK(hipMalloc(&out_d, mref.size() * 4));
        HIP_OK(hipMemcpy(x_d, x.data(), x.size() * 4, hipMemcpyHostToDevice));
        HIP_OK(hipMemcpy(ids_d, ids.data(), ids.size() * 4, hipMemcpyHostToDevice));
        // R = 2 rows per lane group, 16 lanes per row: 4 waves * 2 * 2 = 16 rows per workgroup
        const dim3 grid((uint32_t) ((N + 15) / 16), c.routes, c.tokens);
        for (int pass = 0; pass < 2; ++pass) {
            const bool sw = pass == 1;
            if (sw) {
                moe_decode_swiglu_iq2_s<<<grid, 128>>>(wg_d, wu_d, x_d, ids_d, out_d, (uint32_t) K, (uint32_t) N,
                                                       (uint32_t) E, c.routes, stride, c.input_rows, 4u);
            } else {
                moe_decode_mmid_iq2_s<<<grid, 128>>>(wg_d, x_d, ids_d, out_d, (uint32_t) K, (uint32_t) N, (uint32_t) E,
                                                     c.routes, stride, c.input_rows, 4u);
            }
            std::vector<float> got(mref.size());
            HIP_OK(hipDeviceSynchronize());
            HIP_OK(hipMemcpy(got.data(), out_d, got.size() * 4, hipMemcpyDeviceToHost));
            const std::vector<double> & ref = sw ? sref : mref;
            size_t                      bad = 0;
            double                      worst = 0.0, se = 0.0, sr = 0.0;
            for (size_t rw = 0; rw < got.size() / (size_t) N; ++rw) {
                double scale = 1e-30;
                for (int64_t n = 0; n < N; ++n) {
                    scale = std::max(scale, std::fabs(ref[rw * N + n]));
                }
                for (int64_t n = 0; n < N; ++n) {
                    const double d = (double) got[rw * N + n] - ref[rw * N + n];
                    se += d * d;
                    sr += ref[rw * N + n] * ref[rw * N + n];
                    const double rel = std::fabs(d) / scale;
                    worst            = std::max(worst, std::isfinite(rel) ? rel : 1e30);
                    bad += !(rel <= 2e-3);
                }
            }
            std::printf("%-24s T=%u R=%u in_rows=%u: %zu values, %zu out of tolerance, worst rel %.3e, NMSE %.3e\n",
                        sw ? "moe_decode_swiglu_iq2_s" : "moe_decode_mmid_iq2_s", c.tokens, c.routes, c.input_rows,
                        got.size(), bad, worst, sr > 0 ? se / sr : 0.0);
            bad_total += bad;
            checks += got.size();
        }
        hipFree(x_d);
        hipFree(ids_d);
        hipFree(out_d);
    }
    std::printf("IQ2_S decode kernels vs ggml reference: %zu values, %zu out of tolerance -> %s\n", checks, bad_total,
                bad_total == 0 ? "PASS" : "FAIL");
    return bad_total == 0 ? 0 : 3;
}
