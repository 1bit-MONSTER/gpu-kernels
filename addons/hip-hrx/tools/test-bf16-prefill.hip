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

// test-bf16-prefill: kernels/hrx_bf16_prefill.hip on the device against a CPU reference with the CPU backend's
// BF16 arithmetic (activation rounded to bf16 RNE, f32 sums in double here), random weights and activations,
// plus timing. Build (test tool only; hrx_kernel_aliases.h maps the readable names to the kernel ids):
//   hipcc -O3 --offload-arch=gfx1151 --rocm-device-lib-path=<bitcode> -I addons/hip-hrx/kernels \
//         -o test-bf16-prefill addons/hip-hrx/tools/test-bf16-prefill.hip
// Args: [K N T reps] (defaults 2048 2048 512 20); with no args runs a fixed shape list.
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>

#include "hrx_bf16_prefill.hip"
#include "hrx_kernel_aliases.h"  // readable names -> the ids the kernels above are compiled with

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(1);} } while (0)

static uint16_t h_bf16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 64u);
    return (uint16_t) ((u + (0x7fffu + ((u >> 16) & 1u))) >> 16);
}
static float h_f32(uint16_t b) { uint32_t u = (uint32_t) b << 16; float f; memcpy(&f, &u, 4); return f; }

struct Shape { int K, N, T; };

static int run(int K, int N, int T, int reps, float act_scale, bool swiglu) {
    std::mt19937 rng(1234 + K + N + T);
    std::normal_distribution<float> nd(0.f, 1.f);
    std::vector<float> x((size_t) T * K);
    std::vector<uint16_t> w((size_t) N * K), wu((size_t) N * K);
    for (auto & v : x) v = nd(rng) * act_scale;
    for (auto & v : w) v = h_bf16(nd(rng) * 0.02f);
    for (auto & v : wu) v = h_bf16(nd(rng) * 0.02f);
    float *dx, *dout; uint16_t *dxb, *dw, *dwu, *dob;
    CK(hipMalloc(&dx, x.size() * 4)); CK(hipMalloc(&dxb, x.size() * 2)); CK(hipMalloc(&dw, w.size() * 2)); CK(hipMalloc(&dwu, w.size() * 2));
    CK(hipMalloc(&dout, (size_t) T * N * 4)); CK(hipMalloc(&dob, (size_t) T * N * 2));
    CK(hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice));
    CK(hipMemcpy(dwu, wu.data(), wu.size() * 2, hipMemcpyHostToDevice));
    const uint32_t n = (uint32_t) (T * K);
    hipLaunchKernelGGL(hrx_bf16_from_f32, dim3((n + 1023) / 1024), dim3(256), 0, 0, dx, dxb, n);
    CK(hipDeviceSynchronize());
    std::vector<uint16_t> xb(x.size());
    CK(hipMemcpy(xb.data(), dxb, xb.size() * 2, hipMemcpyDeviceToHost));
    size_t conv_bad = 0;
    for (size_t i = 0; i < x.size(); ++i) conv_bad += xb[i] != h_bf16(x[i]);

    const bool m128 = T >= 256;
    auto launch = [&]() {
        if (!swiglu) {
            if (m128) hipLaunchKernelGGL(hrx_bf16_mm_m128_w8_f2, dim3((T + 127) / 128, (N + 255) / 256), dim3(256), 0, 0, dxb, dw, nullptr, nullptr, dout, K, N, T, K, N, K, 0u, 0u, 0u);
            else hipLaunchKernelGGL(hrx_bf16_mm_m64_w4_f2, dim3((T + 63) / 64, (N + 127) / 128), dim3(128), 0, 0, dxb, dw, nullptr, nullptr, dout, K, N, T, K, N, K, 0u, 0u, 0u);
        } else {
            if (m128) hipLaunchKernelGGL(hrx_bf16_swiglu_m128_w8_f1, dim3((T + 127) / 128, (N + 127) / 128), dim3(256), 0, 0, dxb, dw, dwu, dout, dob, K, N, T, K, N, K, 0u);
            else hipLaunchKernelGGL(hrx_bf16_swiglu_m64_w8_f1, dim3((T + 63) / 64, (N + 127) / 128), dim3(256), 0, 0, dxb, dw, dwu, dout, dob, K, N, T, K, N, K, 0u);
        }
    };
    launch(); CK(hipDeviceSynchronize());
    std::vector<float> out((size_t) T * N);
    CK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));
    // reference: bf16 activation (as ggml-cpu), double sums; check every column of a row sample
    double max_rel = 0, max_abs = 0; size_t bad = 0, checked = 0;
    for (int t = 0; t < T; t += (T > 64 ? 7 : 1)) {
        for (int c = 0; c < N; ++c) {
            double g = 0, u = 0, mag = 0;
            for (int k = 0; k < K; ++k) {
                const double xv = h_f32(xb[(size_t) t * K + k]);
                g += xv * h_f32(w[(size_t) c * K + k]);
                mag += std::fabs(xv * h_f32(w[(size_t) c * K + k]));
                if (swiglu) u += xv * h_f32(wu[(size_t) c * K + k]);
            }
            const double ref = swiglu ? g / (1.0 + std::exp(-g)) * u : g;
            const double got = out[(size_t) t * N + c];
            const double err = std::fabs(got - ref);
            const double tol = swiglu ? 1e-5 * (mag + 1e-30) * (std::fabs(u) + 1) + 1e-6 * std::fabs(ref) : 1e-5 * mag;
            max_abs = std::max(max_abs, err);
            if (mag > 0) max_rel = std::max(max_rel, err / mag);
            bad += !(err <= tol) || !std::isfinite(got);
            ++checked;
        }
    }
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<float> ts;
    for (int r = 0; r < reps; ++r) { CK(hipEventRecord(a)); launch(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms, a, b)); ts.push_back(ms); }
    std::sort(ts.begin(), ts.end());
    const double ms = ts.empty() ? 0 : ts[ts.size() / 2];
    const double flops = 2.0 * K * N * T * (swiglu ? 2 : 1);
    printf("%s K=%d N=%d T=%d scale=%g tile=%s  conv_bad=%zu  checked=%zu bad=%zu max_abs=%.3g max_err/sum|xw|=%.3g  median %.4f ms (min %.4f max %.4f)  %.2f TFLOP/s\n",
           swiglu ? "swiglu" : "mm", K, N, T, act_scale, m128 ? "m128" : "m64", conv_bad, checked, bad, max_abs, max_rel, ms, ts.empty() ? 0 : ts.front(), ts.empty() ? 0 : ts.back(), ms > 0 ? flops / (ms * 1e-3) / 1e12 : 0);
    hipFree(dx); hipFree(dxb); hipFree(dw); hipFree(dwu); hipFree(dout); hipFree(dob);
    return (bad || conv_bad) ? 1 : 0;
}

int main(int argc, char ** argv) {
    int fails = 0;
    if (argc >= 4) {
        fails += run(atoi(argv[1]), atoi(argv[2]), atoi(argv[3]), argc > 4 ? atoi(argv[4]) : 20, 1.0f, false);
        return fails;
    }
    // ZR1-1.5B (qwen2: hidden 1536, ffn 8960, kv 256), Sarashina2.2-3B (llama: hidden 2560, ffn 8960), odd T / N
    const Shape shapes[] = { { 1536, 1536, 512 }, { 1536, 256, 512 }, { 1536, 8960, 512 }, { 8960, 1536, 512 },
                             { 2560, 2560, 512 }, { 2560, 8960, 512 }, { 8960, 2560, 512 }, { 1536, 1536, 77 },
                             { 1536, 1000, 333 }, { 2560, 2560, 2048 } };
    for (const Shape & s : shapes) fails += run(s.K, s.N, s.T, 20, 1.0f, false);
    fails += run(1536, 8960, 512, 20, 1.0f, true);
    fails += run(2560, 8960, 512, 20, 1.0f, true);
    fails += run(1536, 8960, 100, 20, 1.0f, true);
    // large activations: 1e5 (f16 would need the 2^-6 prescale; 3e38 is close to bf16/f32 max)
    fails += run(1536, 1536, 512, 3, 1e5f, false);
    fails += run(1536, 1536, 512, 3, 1e30f, false);
    printf("%s (%d failing cases)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
