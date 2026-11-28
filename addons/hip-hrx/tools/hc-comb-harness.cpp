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

// Standalone check + timing of hrx_hc_comb (kernels/hrx_hyperconn.hip) on REAL DeepSeek-V4.1 tensors.
// Loads the raw code object with the HIP module API (test tool only; the backend dispatches the same
// code object through HRX) and compares against a line-by-line copy of the ggml CPU reference
// (ggml_compute_forward_dsv4_hc_comb_f32 + ggml_dsv4_hc_comb_norm_{cols,rows}).
//
// The dumps come from ~/wt/dsv41-testdata/dump_hc_comb.py: mixes = hc_fn @ rms_norm(real embeddings),
// with the model's own hc_attn_{fn,base,scale} and hyper_connection.{epsilon,sinkhorn_iterations}.
//
// usage: hc-comb-harness <code object> <dump prefix> [iters]
#include <hip/hip_runtime.h>
#include "../kernels/hrx_kernel_ids.h"   // the code object exports the opaque id, not the readable name

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CHECK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
    std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_)); std::exit(1); } } while (0)

namespace {

constexpr int hc       = 4;
constexpr int comb_off = 2*hc;

std::vector<float> read_f32(const std::string & path) {
    std::FILE * f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) { std::fprintf(stderr, "cannot open %s\n", path.c_str()); std::exit(1); }
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::vector<float> v(static_cast<size_t>(n)/sizeof(float));
    if (std::fread(v.data(), sizeof(float), v.size(), f) != v.size()) { std::fprintf(stderr, "short read %s\n", path.c_str()); std::exit(1); }
    std::fclose(f);
    return v;
}

void norm_cols(float * c, float eps) {
    for (int idst = 0; idst < hc; ++idst) {
        float sum = eps;
        for (int isrc = 0; isrc < hc; ++isrc) sum += c[idst + hc*isrc];
        const float inv = 1.0f/sum;
        for (int isrc = 0; isrc < hc; ++isrc) c[idst + hc*isrc] *= inv;
    }
}
void norm_rows(float * c, float eps) {
    for (int isrc = 0; isrc < hc; ++isrc) {
        float sum = eps;
        for (int idst = 0; idst < hc; ++idst) sum += c[idst + hc*isrc];
        const float inv = 1.0f/sum;
        for (int idst = 0; idst < hc; ++idst) c[idst + hc*isrc] *= inv;
    }
}

// line-by-line copy of the CPU op
std::vector<float> reference(const float * mixes, const float * scale, const float * base, int64_t nt,
                             int32_t n_iter, float eps) {
    const float scale_comb = scale[2];
    std::vector<float> out(static_cast<size_t>(nt)*hc*hc);
    for (int64_t it = 0; it < nt; ++it) {
        float comb[hc*hc];
        for (int isrc = 0; isrc < hc; ++isrc) {
            float max = -INFINITY;
            for (int idst = 0; idst < hc; ++idst) {
                const int   idx = idst + hc*isrc;
                const float v   = mixes[it*24 + comb_off + idx]*scale_comb + base[comb_off + idx];
                comb[idx] = v;
                max = std::max(max, v);
            }
            float sum = 0.0f;
            for (int idst = 0; idst < hc; ++idst) {
                const int   idx = idst + hc*isrc;
                const float v   = std::exp(comb[idx] - max);
                comb[idx] = v;
                sum += v;
            }
            const float inv = 1.0f/sum;
            for (int idst = 0; idst < hc; ++idst) {
                const int idx = idst + hc*isrc;
                comb[idx] = comb[idx]*inv + eps;
            }
        }
        norm_cols(comb, eps);
        for (int32_t i = 1; i < n_iter; ++i) {
            norm_rows(comb, eps);
            norm_cols(comb, eps);
        }
        for (int isrc = 0; isrc < hc; ++isrc) {
            for (int idst = 0; idst < hc; ++idst) {
                out[static_cast<size_t>(it)*hc*hc + isrc*hc + idst] = comb[idst + hc*isrc];
            }
        }
    }
    return out;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 3) { std::fprintf(stderr, "usage: hc-comb-harness <code object> <dump prefix> [iters]\n"); return 2; }
    const std::string co = argv[1], prefix = argv[2];
    const int iters = argc > 3 ? std::atoi(argv[3]) : 20;

    int n_hc = 0; int64_t nt = 0; int32_t n_iter = 0; double eps_d = 0.0;
    {
        std::FILE * f = std::fopen((prefix + ".txt").c_str(), "r");
        if (f == nullptr) { std::fprintf(stderr, "cannot open %s.txt\n", prefix.c_str()); return 1; }
        if (std::fscanf(f, "%d %ld %d %lf", &n_hc, &nt, &n_iter, &eps_d) != 4) { std::fprintf(stderr, "bad .txt\n"); return 1; }
        std::fclose(f);
    }
    const float eps = static_cast<float>(eps_d);
    if (n_hc != hc) { std::fprintf(stderr, "hc=%d, this kernel is hc=%d\n", n_hc, hc); return 1; }

    const std::vector<float> mixes = read_f32(prefix + ".mixes.f32");
    const std::vector<float> scale = read_f32(prefix + ".scale.f32");
    const std::vector<float> base  = read_f32(prefix + ".base.f32");
    if (static_cast<int64_t>(mixes.size()) != nt*24) { std::fprintf(stderr, "mixes size %zu != %ld*24\n", mixes.size(), (long) nt); return 1; }

    const std::vector<float> ref = reference(mixes.data(), scale.data(), base.data(), nt, n_iter, eps);

    const size_t n_out = static_cast<size_t>(nt)*hc*hc;
    float * d_mixes = nullptr; float * d_scale = nullptr; float * d_base = nullptr; float * d_out = nullptr;
    CHECK(hipMalloc(&d_mixes, mixes.size()*sizeof(float)));
    CHECK(hipMalloc(&d_scale, scale.size()*sizeof(float)));
    CHECK(hipMalloc(&d_base,  base.size()*sizeof(float)));
    CHECK(hipMalloc(&d_out,   n_out*sizeof(float)));
    CHECK(hipMemcpy(d_mixes, mixes.data(), mixes.size()*sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_scale, scale.data(), scale.size()*sizeof(float), hipMemcpyHostToDevice));
    CHECK(hipMemcpy(d_base,  base.data(),  base.size()*sizeof(float),  hipMemcpyHostToDevice));

    hipModule_t   module = nullptr;
    hipFunction_t fn     = nullptr;
    CHECK(hipModuleLoad(&module, co.c_str()));
    CHECK(hipModuleGetFunction(&fn, module, ::ggml::hrx::addon_kernel_id("hrx_hc_comb")));

    const unsigned threads = 256;
    const unsigned blocks  = static_cast<unsigned>((nt + threads - 1)/threads);

    uint32_t eps_bits = 0; std::memcpy(&eps_bits, &eps, 4);
    void * args[] = { &d_mixes, &d_scale, &d_base, &d_out, (void *) &nt, (void *) &n_iter, &eps_bits };
    // kernel signature: (mixes, scale, base, out, n_tokens, mix_s1, n_iter, eps_bits) - mix_s1 = 24
    uint32_t mix_s1 = 24;
    void * kargs[] = { &d_mixes, &d_scale, &d_base, &d_out, (void *) &nt, &mix_s1, (void *) &n_iter, &eps_bits };
    (void) args;

    CHECK(hipModuleLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, nullptr, kargs, nullptr));
    CHECK(hipDeviceSynchronize());

    std::vector<float> got(n_out);
    CHECK(hipMemcpy(got.data(), d_out, n_out*sizeof(float), hipMemcpyDeviceToHost));

    double max_abs = 0.0, sum_abs = 0.0; size_t n_diff = 0, n_nan = 0;
    for (size_t i = 0; i < n_out; ++i) {
        if (std::isnan(got[i])) { ++n_nan; continue; }
        const double d = std::fabs(static_cast<double>(got[i]) - ref[i]);
        max_abs = std::max(max_abs, d);
        sum_abs += d;
        if (d != 0.0) ++n_diff;
    }
    std::printf("hc_comb: %ld tokens, %zu values\n", (long) nt, n_out);
    std::printf("  bit-exact: %zu / %zu values identical (%.4f%%), nan=%zu\n",
                n_out - n_diff - n_nan, n_out, 100.0*double(n_out - n_diff - n_nan)/double(n_out), n_nan);
    std::printf("  max |diff| = %.3e   mean |diff| = %.3e\n", max_abs, sum_abs/double(n_out));

    // timing: random token order so the reads are not all from one cache line
    auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        CHECK(hipModuleLaunchKernel(fn, blocks, 1, 1, threads, 1, 1, 0, nullptr, kargs, nullptr));
    }
    CHECK(hipDeviceSynchronize());
    auto t1 = std::chrono::steady_clock::now();
    const double us = std::chrono::duration<double, std::micro>(t1 - t0).count()/iters;
    std::printf("  time: %.1f us per call (%ld tokens, %.3f us/token)\n", us, (long) nt, us/double(nt));

    CHECK(hipFree(d_mixes)); CHECK(hipFree(d_scale)); CHECK(hipFree(d_base)); CHECK(hipFree(d_out));
    return (max_abs < 1e-6 && n_nan == 0) ? 0 : 1;
}
