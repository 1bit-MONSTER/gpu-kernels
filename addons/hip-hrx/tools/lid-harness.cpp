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

// Standalone check of hrx_lightning_indexer (kernels/hrx_lightning_indexer.hip) against a line-by-line copy of
// ggml_compute_forward_lightning_indexer, through the HIP module API on the same code object the backend dispatches.
//
// What "real" means here, stated honestly: q and k of the indexer are internal activations, not weights, so they
// cannot be lifted out of a GGUF. The inputs are therefore model-scaled synthetic (magnitudes taken from the
// DeepSeek-V4.1 indexer tensors by dump_lid.py: q from the q_b projection's output scale, k from attn_k, w from
// proj), with a real additive f16 block mask. That makes this a test of the *math* - head loop, ReLU, weight scaling,
// mask indexing, every stride - which is where a kernel bug would be. The end-to-end proof (KLD on 12 chunks,
// dispatch on vs off) is the CPU-oracle gate and needs the model to run on HRX, which engine #669 currently blocks.
//
// usage: lid-harness <code object> [tokens] [kv] [streams] [mask_ne3] [iters] [k_f16] [row_chunk=kv]
// row_chunk < kv splits the rows over grid.x workgroups, as the dispatcher does for decode.

#include <hip/hip_runtime.h>
#include "../kernels/hrx_kernel_ids.h"   // the code object exports the opaque id, not the readable name
#include <hip/hip_fp16.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

int64_t iE = 128, iH = 32;   // the model's indexer width and head count

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: lid-harness <code object> [tokens] [kv] [streams] [mask_ne3] [iters] [k_f16] [row_chunk]\n"); return 2; }
    const std::string co = argv[1];
    const int64_t T = argc > 2 ? std::atoll(argv[2]) : 4;
    const int64_t K = argc > 3 ? std::atoll(argv[3]) : 512;
    const int64_t S = argc > 4 ? std::atoll(argv[4]) : 2;
    const int64_t M = argc > 5 ? std::atoll(argv[5]) : 1;
    const int     iters = argc > 6 ? std::atoi(argv[6]) : 20;
    const int     k_f16 = argc > 7 ? std::atoi(argv[7]) : 0;   // 1 = an f16 K cache, the DSV4 default

    const int64_t E = iE, H = iH;
    std::mt19937 rng(12345);
    // scales taken from dump_lid.py (DeepSeek-V4.1 indexer tensors): q ~ N(0, 1.6), k ~ N(0, 0.9), w ~ [0, 2]
    std::normal_distribution<float> dq(0.0f, 1.6f), dk(0.0f, 0.9f);
    std::uniform_real_distribution<float> dw(0.0f, 2.0f);

    std::vector<float> q(E*H*T*S), k(E*1*K*S), w(H*T*S), dst(K*T*S), ref(K*T*S);
    std::vector<__half> k16(k.size());
    std::vector<__half> mask(K*T*M);
    for (auto & v : q) v = dq(rng);
    for (auto & v : k) v = dk(rng);
    for (auto & v : w) v = dw(rng);
    for (auto & v : mask) v = __float2half((rng() % 7 == 0) ? -65504.0f : 0.0f);   // a real additive block mask: -inf or 0
    if (k_f16) {
        // the device reads f16 K, so the reference must see the same rounded values or the diff is the rounding
        for (size_t i = 0; i < k.size(); ++i) { k16[i] = __float2half(k[i]); k[i] = __half2float(k16[i]); }
    }

    // CPU reference, written exactly like ggml_compute_forward_lightning_indexer
    for (int64_t s = 0; s < S; ++s) {
        for (int64_t t = 0; t < T; ++t) {
            for (int64_t ik = 0; ik < K; ++ik) {
                float score = 0.0f;
                for (int64_t h = 0; h < H; ++h) {
                    float qk = 0.0f;
                    const float * qv = q.data() + ((s*T + t)*H + h)*E;
                    const float * kv = k.data() + (s*K + ik)*E;
                    for (int64_t i = 0; i < E; ++i) qk += qv[i]*kv[i];
                    score += std::max(qk, 0.0f) * w[(s*T + t)*H + h];
                }
                ref[(s*T + t)*K + ik] = score + __half2float(mask[((s % M)*T + t)*K + ik]);
            }
        }
    }

    float * d_q = nullptr; float * d_k = nullptr; float * d_w = nullptr; __half * d_m = nullptr; float * d_o = nullptr;
    CHECK(hipMalloc(&d_q, q.size()*sizeof(float)));
    CHECK(hipMalloc(&d_k, k_f16 ? k16.size()*sizeof(__half) : k.size()*sizeof(float)));
    CHECK(hipMalloc(&d_w, w.size()*sizeof(float)));
    CHECK(hipMalloc(&d_m, mask.size()*sizeof(__half)));
    CHECK(hipMalloc(&d_o, dst.size()*sizeof(float)));
    CHECK(hipMemcpy(d_q, q.data(), q.size()*sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_k, k_f16 ? (const void *) k16.data() : (const void *) k.data(),
                    k_f16 ? k16.size()*sizeof(__half) : k.size()*sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_w, w.data(), w.size()*sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_m, mask.data(), mask.size()*sizeof(__half), hipMemcpyHostToDevice));

    hipModule_t module = nullptr; hipFunction_t fn = nullptr;
    CHECK(hipModuleLoad(&module, co.c_str()));
    CHECK(hipModuleGetFunction(&fn, module, ::ggml::hrx::addon_kernel_id("hrx_lightning_indexer")));

    // ggml layout: ne0 (E) innermost, so element stride is 1 and nb[1..3] are the head/token/stream strides
    uint32_t uE = E, uH = H, uK = K, uS = S, k_is_f16 = (uint32_t) k_f16;   // the kernel takes no n_tokens: grid.z is it
    uint32_t q_sh = E, q_st = E*H, q_ss = E*H*T;
    uint32_t k_sk = E, k_ss = E*K;
    uint32_t w_st = H, w_ss = H*T;
    uint32_t m_st = K, m_ss = K*T, mask_ne3 = M;
    uint32_t d_st = K, d_ss = K*T;
    uint32_t row_chunk = argc > 8 ? (uint32_t) std::atoi(argv[8]) : (uint32_t) K;
    if (row_chunk == 0 || row_chunk > (uint32_t) K) row_chunk = (uint32_t) K;
    const unsigned chunks = (unsigned) ((K + row_chunk - 1) / row_chunk);

    void * kargs[] = { &d_q, &d_k, &d_w, &d_m, &d_o, &uE, &uH, &uK, &uS, &k_is_f16,
                       &q_sh, &q_st, &q_ss, &k_sk, &k_ss, &w_st, &w_ss, &m_st, &m_ss, &mask_ne3, &d_st, &d_ss, &row_chunk };
    const unsigned threads = 128;
    CHECK(hipModuleLaunchKernel(fn, chunks, (unsigned) S, (unsigned) T, threads, 1, 1, 0, nullptr, kargs, nullptr));
    CHECK(hipDeviceSynchronize());
    CHECK(hipMemcpy(dst.data(), d_o, dst.size()*sizeof(float), hipMemcpyDeviceToHost));

    // separate score errors from mask-placement errors: only rows whose mask is 0
    double max_abs0 = 0.0; size_t n0 = 0, ndiff0 = 0;
    for (int64_t s = 0; s < S; ++s) for (int64_t t = 0; t < T; ++t) for (int64_t ik = 0; ik < K; ++ik) {
        const size_t i = (size_t)((s*T + t)*K + ik);
        const float m = __half2float(mask[((s % M)*T + t)*K + ik]);
        if (m != 0.0f) continue;
        ++n0;
        const double d = std::fabs((double) dst[i] - (double) ref[i]);
        if (d != 0.0) ++ndiff0;
        if (d > max_abs0) max_abs0 = d;
    }
    double max_abs = 0.0, sum_abs = 0.0; size_t ndiff = 0, nnan = 0;
    for (size_t i = 0; i < dst.size(); ++i) {
        if (std::isnan(dst[i])) { ++nnan; continue; }
        const double d = std::fabs((double) dst[i] - (double) ref[i]);
        max_abs = std::max(max_abs, d); sum_abs += d;
        if (d != 0.0) ++ndiff;
    }
    std::printf("lid: E=%ld H=%ld T=%ld K=%ld S=%ld M=%ld K_type=%s row_chunk=%u (%u workgroups per token)\n", (long)E, (long)H,
                (long)T, (long)K, (long)S, (long)M, k_f16 ? "f16" : "f32", row_chunk, chunks);
    std::printf("  bit-exact: %zu / %zu (%.3f%%), nan=%zu\n", dst.size() - ndiff - nnan, dst.size(),
                100.0*double(dst.size() - ndiff - nnan)/double(dst.size()), nnan);
    std::printf("  max |diff| = %.3e   mean |diff| = %.3e\n", max_abs, sum_abs/double(dst.size()));
    std::printf("  score only (mask == 0): %zu rows, %zu differ, max |diff| = %.3e\n", n0, ndiff0, max_abs0);

    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        CHECK(hipModuleLaunchKernel(fn, chunks, (unsigned) S, (unsigned) T, threads, 1, 1, 0, nullptr, kargs, nullptr));
    }
    CHECK(hipDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count()/iters;
    std::printf("  time: %.1f us per call (%ld x %ld rows, %.3f us/row)\n", us, (long)(S*T), (long)K, us/double(S*T*K));

    CHECK(hipFree(d_q)); CHECK(hipFree(d_k)); CHECK(hipFree(d_w)); CHECK(hipFree(d_m)); CHECK(hipFree(d_o));
    // fmaf vs the reference's plain multiply-add: allow a few ulp, no NaN
    return (max_abs < 1e-2 && nnan == 0) ? 0 : 1;
}
