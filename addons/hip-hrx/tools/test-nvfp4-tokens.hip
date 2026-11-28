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

// test-nvfp4-tokens: the NVFP4 paths of the dense decode kernels - the 2..8-token projections
// (kernels/kquant_tokens_q8.hip) and the one-token gate/up + SwiGLU (kernels/dense_decode_kquant.hip) -
// against a CPU reference built from ggml's own NVFP4 dequantizer.
//
//   amdclang++ -x hip -std=c++17 --offload-arch=<arch> -O2 tools/test-nvfp4-tokens.hip \
//       kernels/kquant_tokens_q8.hip kernels/dense_decode_kquant.hip -I kernels -o test-nvfp4-tokens
//
// The kernel sources are compiled as their own translation unit, so this runs the shipped kernels
// (their geometry comes from kernels/kqt_geometry.h, which the grid below is derived from).
// Reference: dequantize_row_nvfp4 (ggml_ue4m3_to_fp32 and kvalues_fp4 reproduced verbatim) over the same
// random weights, dotted with the q8_1_x4 activations the kernels read - one (d, s) per 32 values and
// 128 int8 per group, exactly the layout ggml-hrx's quantize_q8_1_x4 writes.

#include "kqt_geometry.h"
// The kernels are compiled under opaque ids (kernels/hrx_kernel_ids.h): the aliases map the readable names used
// below onto them.
#include "hrx_kernel_aliases.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

extern "C" __global__ void kqt_mm_nvfp4(const uint8_t * act, const uint8_t * w, const float * addend, float * out,
                                        uint32_t K, uint32_t N, uint32_t T, uint32_t has_add);
extern "C" __global__ void kqt_swiglu_nvfp4_nvfp4(const uint8_t * act, const uint8_t * gate, const uint8_t * up,
                                                  float * out, uint32_t K, uint32_t N, uint32_t T);
// kernels/dense_decode_kquant.hip: one token, 32 rows per workgroup of 1024 threads
extern "C" __global__ void dense_nvfp4_swiglu_q8_decode(const uint8_t * act, const uint8_t * gate, const uint8_t * up,
                                                         float * out, uint8_t * out_q8, uint32_t K, uint32_t N,
                                                         uint32_t publish_q8);

// ggml: kvalues_fp4 (2 x e2m1) and ggml_ue4m3_to_fp32. Copyright (c) 2023-2026 The ggml authors. MIT.
static const int kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static double ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0;
    }
    const int    exp = (x >> 3) & 0xF;
    const int    man = x & 0x7;
    const double raw = exp == 0 ? std::ldexp((double) man, -9) : std::ldexp(1.0 + man / 8.0, exp - 7);
    return raw * 0.5;
}

// One NVFP4 row of K values (K / 64 super blocks of 36 bytes) to f32.
static void row_to_float(const uint8_t * row, int64_t K, float * out) {
    for (int64_t sb = 0; sb < K / 64; ++sb) {
        const uint8_t * d  = row + sb * 36;
        const uint8_t * qs = d + 4;
        for (int s = 0; s < 4; ++s) {
            const double sd = ue4m3_to_fp32(d[s]);
            float *      y  = out + sb * 64 + s * 16;
            for (int j = 0; j < 8; ++j) {
                y[j]     = (float) (kvalues_fp4[qs[8 * s + j] & 0x0F] * sd);
                y[j + 8] = (float) (kvalues_fp4[qs[8 * s + j] >> 4] * sd);
            }
        }
    }
}

// x (T rows of K f32) to block_q8_1_x4: per 128 values, 8 halves (d0 s0 d1 s1 d2 s2 d3 s3) then 128 int8,
// d = amax / 127, q = round(x / d), s = d * sum(q).
static void quantize_q8_1_x4(const std::vector<float> & x, int64_t T, int64_t K, std::vector<uint8_t> & act,
                             std::vector<float> & dq) {
    act.assign((size_t) (T * (K / 128) * 144), 0);
    dq.assign((size_t) (T * K), 0.0f);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t g = 0; g < K / 128; ++g) {
            uint8_t * grp = act.data() + (size_t) (t * (K / 128) + g) * 144;
            for (int b = 0; b < 4; ++b) {
                const float * src = x.data() + t * K + g * 128 + b * 32;
                float         amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(src[j]));
                }
                // the kernels read d back as f16, so the reference has to use the same rounded value
                const float d   = (float) (_Float16) (amax / 127.0f);
                const float inv = d != 0.0f ? 1.0f / d : 0.0f;
                float       sum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float q = std::round(src[j] * inv);
                    sum += q;
                    grp[16 + b * 32 + j] = (uint8_t) (int8_t) q;
                    dq[(size_t) (t * K + g * 128 + b * 32 + j)] = q * d;
                }
                _Float16 * hds = (_Float16 *) grp;
                hds[2 * b]     = (_Float16) d;
                hds[2 * b + 1] = (_Float16) (sum * d);
            }
        }
    }
}

// Largest reference magnitude of one output row (one token's N outputs): the tolerance is relative to it,
// like tools/test-hrx-prefill-gemm.cpp, because an f32 sum's rounding grows with its magnitude.
static double row_scale(const std::vector<float> & v, size_t row, size_t n) {
    double m = 1e-30;
    for (size_t j = 0; j < n; ++j) {
        m = std::max(m, std::fabs((double) v[row * n + j]));
    }
    return m;
}

int main(int argc, char ** argv) {
    const int64_t  K = argc > 1 ? atoll(argv[1]) : 512;
    const int64_t  N = argc > 2 ? atoll(argv[2]) : 64;
    const uint32_t seed = argc > 3 ? (uint32_t) atoll(argv[3]) : 1;
    if (K % 256 != 0 || N % 16 != 0) {
        std::fprintf(stderr, "K must be a multiple of 256 and N of 16\n");
        return 2;
    }

    std::mt19937                      rng(seed);
    std::normal_distribution<float>   nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    static const uint8_t kScales[] = { 0x00, 0x7F, 0x01, 0x38, 0x40, 0x62, 0x78, 0x7E };

    std::vector<uint8_t> wgt((size_t) (N * (K / 64) * 36)), wup((size_t) (N * (K / 64) * 36));
    for (int64_t r = 0; r < N; ++r) {
        for (int64_t sb = 0; sb < K / 64; ++sb) {
            for (std::vector<uint8_t> * w : { &wgt, &wup }) {
                uint8_t * d = w->data() + (size_t) (r * (K / 64) + sb) * 36;
                for (int s = 0; s < 4; ++s) {
                    d[s] = (sb + s) % 3 == 0 ? kScales[(r + s) % (int) (sizeof(kScales))]
                                             : (uint8_t) byte_dist(rng);
                }
                for (int j = 0; j < 32; ++j) {
                    d[4 + j] = (uint8_t) byte_dist(rng);
                }
            }
        }
    }

    uint8_t * wg_d = nullptr, * wu_d = nullptr;
    float *   out_d = nullptr;
    if (hipMalloc(&wg_d, wgt.size()) < 0 || hipMalloc(&wu_d, wup.size()) < 0) {
        return 1;
    }
    if (hipMemcpy(wg_d, wgt.data(), wgt.size(), hipMemcpyHostToDevice) < 0 ||
        hipMemcpy(wu_d, wup.data(), wup.size(), hipMemcpyHostToDevice) < 0) {
        return 1;
    }

    size_t  bad_total = 0, checks_total = 0;
    double  worst_abs = 0, worst_rel = 0;
    for (uint32_t T : { 2u, 5u, 8u }) {
        std::vector<float> x((size_t) (T * K));
        for (auto & v : x) {
            v = nd(rng);
        }
        std::vector<uint8_t> act;
        std::vector<float>   xq;
        quantize_q8_1_x4(x, T, K, act, xq);
        uint8_t * act_dev = nullptr;
        if (hipMalloc(&act_dev, act.size()) < 0) {
            return 1;
        }
        if (hipMemcpy(act_dev, act.data(), act.size(), hipMemcpyHostToDevice) < 0) {
            return 1;
        }

        // reference: one row dequantized at a time
        std::vector<float> ref((size_t) (T * N)), gate_ref((size_t) (T * N)), wf((size_t) K), uf((size_t) K);
        for (int64_t r = 0; r < N; ++r) {
            row_to_float(wgt.data() + (size_t) r * (K / 64) * 36, K, wf.data());
            row_to_float(wup.data() + (size_t) r * (K / 64) * 36, K, uf.data());
            for (uint32_t t = 0; t < T; ++t) {
                double a = 0.0, b = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    a += (double) wf[k] * xq[(size_t) (t * K + k)];
                    b += (double) uf[k] * xq[(size_t) (t * K + k)];
                }
                gate_ref[(size_t) (t * N + r)] = (float) a;
                ref[(size_t) (t * N + r)]      = (float) (a / (1.0 + std::exp(-a)) * b);
            }
        }

        // kqt_mm_nvfp4: rows per workgroup = KQT_MM_RPW * KQT_MM_WAVES, 32 * KQT_MM_WAVES threads
        {
            const uint32_t wg = (uint32_t) (N / (KQT_MM_RPW * KQT_MM_WAVES));
            const uint32_t th = 32u * KQT_MM_WAVES;
            if (hipMalloc(&out_d, (size_t) (T * N) * 4) < 0) {
                return 1;
            }
            kqt_mm_nvfp4<<<wg, th>>>(act_dev, wg_d, (const float *) wg_d, out_d, (uint32_t) K, (uint32_t) N, T, 0u);
            std::vector<float> got((size_t) (T * N));
            if (hipDeviceSynchronize() < 0 || hipMemcpy(got.data(), out_d, got.size() * 4, hipMemcpyDeviceToHost) < 0) {
                std::fprintf(stderr, "FAIL: kqt_mm_nvfp4 run\n");
                return 1;
            }
            for (size_t i = 0; i < got.size(); ++i) {
                const size_t row = i / (size_t) N;
                const double a   = std::fabs((double) got[i] - gate_ref[i]);
                const double r   = a / row_scale(gate_ref, row, (size_t) N);
                worst_abs        = std::max(worst_abs, a);
                worst_rel        = std::max(worst_rel, r);
                ++checks_total;
                if (!(r <= 2e-3)) {
                    if (bad_total < 8) {
                        std::printf("mm mismatch T=%u %zu: got %g ref %g (rel %.2e)\n", T, i, (double) got[i],
                                    gate_ref[i], r);
                    }
                    ++bad_total;
                }
            }
            std::printf("kqt_mm_nvfp4          K=%lld N=%lld T=%u: max abs %.3e, max rel %.3e\n", (long long) K,
                        (long long) N, T, worst_abs, worst_rel);
            hipFree(out_d);
            out_d = nullptr;
        }

        // kqt_swiglu_nvfp4_nvfp4: rows per workgroup = KQT_SW_RPW * KQT_SW_WAVES
        {
            const uint32_t wg = (uint32_t) (N / (KQT_SW_RPW * KQT_SW_WAVES));
            const uint32_t th = 32u * KQT_SW_WAVES;
            if (hipMalloc(&out_d, (size_t) (T * N) * 4) < 0) {
                return 1;
            }
            kqt_swiglu_nvfp4_nvfp4<<<wg, th>>>(act_dev, wg_d, wu_d, out_d, (uint32_t) K, (uint32_t) N, T);
            std::vector<float> got((size_t) (T * N));
            if (hipDeviceSynchronize() < 0 || hipMemcpy(got.data(), out_d, got.size() * 4, hipMemcpyDeviceToHost) < 0) {
                std::fprintf(stderr, "FAIL: kqt_swiglu_nvfp4_nvfp4 run\n");
                return 1;
            }
            size_t bad_sw = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const size_t row = i / (size_t) N;
                const double a   = std::fabs((double) got[i] - ref[i]);
                const double r   = a / row_scale(ref, row, (size_t) N);
                ++checks_total;
                if (!(r <= 2e-3)) {
                    if (bad_sw < 8) {
                        std::printf("swiglu mismatch T=%u %zu: got %g ref %g\n", T, i, (double) got[i], ref[i]);
                    }
                    ++bad_sw;
                }
            }
            std::printf("kqt_swiglu_nvfp4_nvfp4 K=%lld N=%lld T=%u: %zu mismatches\n", (long long) K, (long long) N, T,
                        bad_sw);
            bad_total += bad_sw;
            hipFree(out_d);
            out_d = nullptr;
        }
        // one token, the gate/up + SwiGLU kernel: 32 rows per workgroup, 1024 threads, no q8 republish
        {
            const uint32_t wg = (uint32_t) (N / 32);
            uint8_t *      q8_d = nullptr;
            if (hipMalloc(&out_d, (size_t) N * 4) < 0 || hipMalloc(&q8_d, 256) < 0) {
                return 1;
            }
            dense_nvfp4_swiglu_q8_decode<<<wg, 1024>>>(act_dev, wg_d, wu_d, out_d, q8_d, (uint32_t) K, (uint32_t) N, 0u);
            std::vector<float> got((size_t) N);
            if (hipDeviceSynchronize() < 0 || hipMemcpy(got.data(), out_d, got.size() * 4, hipMemcpyDeviceToHost) < 0) {
                std::fprintf(stderr, "FAIL: dense_nvfp4_swiglu_q8_decode run\n");
                return 1;
            }
            size_t bad_nv = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const double a = std::fabs((double) got[i] - ref[i]);  // token 0 of the reference
                const double r = a / row_scale(ref, 0, (size_t) N);
                ++checks_total;
                if (!(r <= 2e-3)) {
                    if (bad_nv < 8) {
                        std::printf("dense1 mismatch %zu: got %g ref %g (rel %.2e)\n", i, (double) got[i], ref[i], r);
                    }
                    ++bad_nv;
                }
            }
            std::printf("dense_nvfp4_swiglu_q8_decode K=%lld N=%lld: %zu mismatches\n", (long long) K, (long long) N,
                        bad_nv);
            bad_total += bad_nv;
            hipFree(q8_d);
            hipFree(out_d);
            out_d = nullptr;
        }
        hipFree(act_dev);
    }

    std::printf("NVFP4 2..8-token kernels vs CPU reference: %zu values, %zu mismatches, worst abs %.3e, worst rel %.3e\n",
                checks_total, bad_total, worst_abs, worst_rel);
    return bad_total == 0 ? 0 : 3;
}
