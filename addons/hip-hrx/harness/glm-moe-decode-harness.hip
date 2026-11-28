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

// Standalone check + timing of kernels/glm_moe_decode.hip and glm_norm_q8.hip against CPU
// references on random inputs. Development tool only (HIP runtime for allocation and events).
//   hipcc -O3 --offload-arch=gfx1151 glm-moe-decode-harness.hip -o glm-moe-harness

#include "../kernels/glm_moe_decode.hip"
#include "../kernels/glm_norm_q8.hip"
#include "../kernels/hrx_kernel_aliases.h"  // readable kernel names -> the ids they are compiled under

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

static float h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }
static uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16) f); }
template <class T> static T * dev(const std::vector<T> & v) { T * p; CK(hipMalloc(&p, v.size() * sizeof(T) + 16)); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> host(const T * p, size_t n) { std::vector<T> v(n); CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }

// ggml dequantize_row_q6_K
static void deq_q6k(const uint8_t * x, float * y, int k) {
    for (int b = 0; b < k / 256; ++b) {
        const uint8_t * ql = x + b * 210, * qh = ql + 128; const int8_t * sc = (const int8_t *) (ql + 192);
        const float d = h2f(*(const uint16_t *) (ql + 208));
        float * yy = y + b * 256;
        for (int n = 0; n < 2; ++n) {
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = (int) ((ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = (int) ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = (int) ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = (int) ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                yy[l] = d * sc[is] * q1; yy[l + 32] = d * sc[is + 2] * q2; yy[l + 64] = d * sc[is + 4] * q3; yy[l + 96] = d * sc[is + 6] * q4;
            }
            yy += 128; ql += 64; qh += 32; sc += 8;
        }
    }
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    std::mt19937 rng(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_int_distribution<int> bd(0, 255);
    int fails = 0;

    // ---- tail: n_embd 2048, k_shared 1536, 4 experts ----
    {
        const uint32_t N = 2048, K = 1536, U = 4;
        std::vector<uint8_t> wd((size_t) N * K / 256 * 210);
        for (size_t b = 0; b < wd.size() / 210; ++b) {
            for (int i = 0; i < 208; ++i) wd[b * 210 + i] = (uint8_t) bd(rng);
            for (int i = 192; i < 208; ++i) wd[b * 210 + i] = (uint8_t) (int8_t) (bd(rng) % 64 - 32);
            const uint16_t d = f2h(0.001f + 0.0005f * (bd(rng) / 255.0f)); memcpy(&wd[b * 210 + 208], &d, 2);
        }
        std::vector<float> e(U * N), rw(U), act(K), res(N);
        for (auto & v : e) v = nd(rng); for (auto & v : rw) v = fabsf(nd(rng)); for (auto & v : act) v = nd(rng); for (auto & v : res) v = nd(rng);
        float *de = dev(e), *drw = dev(rw), *dact = dev(act), *dres = dev(res), *dout; uint8_t * dwd = dev(wd);
        CK(hipMalloc(&dout, N * 4));
        std::vector<float> wn(N); for (auto & v : wn) v = 1 + 0.1f * nd(rng);
        float *dwn = dev(wn), *dy; uint8_t * dy8; uint32_t * dcnt; CK(hipMalloc(&dy, N * 4)); CK(hipMalloc(&dy8, N / 128 * 144)); CK(hipMalloc(&dcnt, 4)); CK(hipMemset(dcnt, 0, 4));
        hipLaunchKernelGGL(glm_moe_tail_q6_k, dim3(N / 16), dim3(256), 0, 0, de, drw, dact, dwd, dres, dout, dwn, dcnt, dy, dy8, N, U, K, 7u, __builtin_bit_cast(uint32_t, 1e-5f));
        CK(hipDeviceSynchronize());
        auto out = host(dout, N);
        std::vector<float> row(K); double num = 0, den = 0;
        for (uint32_t r = 0; r < N; ++r) {
            deq_q6k(&wd[(size_t) r * K / 256 * 210], row.data(), K);
            double sh = 0; for (uint32_t k = 0; k < K; ++k) sh += (double) row[k] * act[k];
            float moe = 0; for (uint32_t u = 0; u < U; ++u) { const float v = e[u * N + r] * rw[u]; moe = u ? moe + v : v; }
            const double ref = (double) moe + sh + res[r];
            num = std::max(num, fabs(out[r] - ref)); den = std::max(den, fabs(ref));
        }
        // next-block norm of out
        auto y = host(dy, N); auto y8 = host(dy8, N / 128 * 144); auto cnt = host(dcnt, 1);
        double ss = 0; for (float v : out) ss += (double) v * v; const float sc = 1.0f / sqrtf((float) (ss / N) + 1e-5f);
        double ey = 0; int qbad = 0;
        for (uint32_t i = 0; i < N; ++i) ey = std::max(ey, (double) fabs(y[i] - (out[i] * sc) * wn[i]) / (fabs((out[i] * sc) * wn[i]) + 1e-6));
        for (uint32_t blk = 0; blk < N / 32; ++blk) {
            float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, fabsf(y[blk * 32 + i]));
            const float d = amax / 127, id = d ? 1 / d : 0; const uint8_t * g = &y8[(blk / 4) * 144];
            for (int i = 0; i < 32; ++i) qbad += (int8_t) g[16 + (blk % 4) * 32 + i] != (int) roundf(y[blk * 32 + i] * id);
        }
        {   // split path: shared down alone (n_used 0) then glm_moe_sum: must match the fused tail bit for bit
            float *dsh, *dout2, *dy2; uint8_t * dy82; uint32_t * dcnt2;
            CK(hipMalloc(&dsh, N * 4)); CK(hipMalloc(&dout2, N * 4)); CK(hipMalloc(&dy2, N * 4)); CK(hipMalloc(&dy82, N / 128 * 144)); CK(hipMalloc(&dcnt2, 4)); CK(hipMemset(dcnt2, 0, 4));
            hipLaunchKernelGGL(glm_moe_tail_q6_k, dim3(N / 16), dim3(256), 0, 0, dact, dact, dact, dwd, dact, dsh, dsh, dcnt2, dsh, dy82, N, 0u, K, 0u, 0u);
            hipLaunchKernelGGL(glm_moe_sum_f32, dim3(N / 256), dim3(256), 0, 0, de, drw, dsh, dres, dout2, dwn, dcnt2, dy2, dy82, N, U, 5u, __builtin_bit_cast(uint32_t, 1e-5f));
            CK(hipDeviceSynchronize());
            auto o2 = host(dout2, N); auto y2 = host(dy2, N); auto q2 = host(dy82, N / 128 * 144);
            double eo2 = 0, ey2 = 0;
            for (uint32_t i = 0; i < N; ++i) { eo2 = std::max(eo2, (double) fabs(o2[i] - out[i]) / (fabs(out[i]) + 1e-6)); ey2 = std::max(ey2, (double) fabs(y2[i] - y[i]) / (fabs(y[i]) + 1e-6)); }
            const bool same = eo2 < 1e-5 && ey2 < 1e-5;  // measured 4.3e-6 between the two paths
            fails += !same;
            printf("  split vs fused: out max-rel %.3g, y max-rel %.3g\n", eo2, ey2);
            hipEvent_t a2, b2; CK(hipEventCreate(&a2)); CK(hipEventCreate(&b2)); CK(hipEventRecord(a2));
            for (int i = 0; i < iters; ++i) hipLaunchKernelGGL(glm_moe_sum_f32, dim3(N / 256), dim3(256), 0, 0, de, drw, dsh, dres, dout2, dwn, dcnt2, dy2, dy82, N, U, 5u, __builtin_bit_cast(uint32_t, 1e-5f));
            CK(hipEventRecord(b2)); CK(hipEventSynchronize(b2)); float ms2; CK(hipEventElapsedTime(&ms2, a2, b2));
            printf("tail split (shared down + sum): %s | sum %.2f us\n", same ? "ok" : "FAIL", ms2 * 1e3 / iters);
        }
        printf("tail next norm: y max-rel %.3g, q8 mismatches %d, counter %u\n", ey, qbad, cnt[0]);
        const bool ok = num / den < 1e-5 && ey < 1e-4 && qbad == 0 && cnt[0] == 0; fails += !ok;
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b)); CK(hipEventRecord(a));
        for (int i = 0; i < iters; ++i) hipLaunchKernelGGL(glm_moe_tail_q6_k, dim3(N / 16), dim3(256), 0, 0, de, drw, dact, dwd, dres, dout, dwn, dcnt, dy, dy8, N, U, K, 7u, __builtin_bit_cast(uint32_t, 1e-5f));
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms, a, b));
        printf("tail q6_k: max-rel %.3g %s | %.2f us, W %.2f MB\n", num / den, ok ? "ok" : "FAIL", ms * 1e3 / iters, wd.size() / 1e6);
    }
    // ---- router: k 2048, 64 experts, top 4 ----
    {
        const uint32_t K = 2048, E = 64, U = 4;
        std::vector<float> x(K), w((size_t) E * K), bias(E);
        for (auto & v : x) v = nd(rng); for (auto & v : w) v = 0.05f * nd(rng); for (auto & v : bias) v = 0.1f * nd(rng);
        float *dx = dev(x), *dw = dev(w), *db = dev(bias), *dl, *dws; int32_t * dord; uint32_t * dc;
        CK(hipMalloc(&dl, E * 4)); CK(hipMalloc(&dws, U * 4)); CK(hipMalloc(&dord, E * 4)); CK(hipMalloc(&dc, 4)); CK(hipMemset(dc, 0, 4));
        const float lo = 6.103515625e-5f, hi = INFINITY, sc = 1.8f, sb = 0.0f;
        auto run = [&]() { hipLaunchKernelGGL(glm_moe_router_f32, dim3((E + 1) / 2), dim3(256), 0, 0, dx, dw, db, dc, dl, dord, dws, K, E, U,
                                              __builtin_bit_cast(uint32_t, lo), __builtin_bit_cast(uint32_t, hi), __builtin_bit_cast(uint32_t, sc), __builtin_bit_cast(uint32_t, sb)); };
        bool ok = true;
        for (int rep = 0; rep < 3; ++rep) {
            run(); CK(hipDeviceSynchronize());
            auto ord = host(dord, E); auto ws = host(dws, U); auto cnt = host(dc, 1);
            std::vector<double> p(E), pb(E);
            for (uint32_t e = 0; e < E; ++e) { double l = 0; for (uint32_t k = 0; k < K; ++k) l += (double) w[e * K + k] * x[k]; p[e] = 1 / (1 + exp(-l)); pb[e] = p[e] + bias[e]; }
            std::vector<int> ref(E); std::iota(ref.begin(), ref.end(), 0);
            std::stable_sort(ref.begin(), ref.end(), [&](int a, int b) { return pb[a] > pb[b]; });
            double s = 0; for (uint32_t i = 0; i < U; ++i) s += p[ref[i]];
            for (uint32_t i = 0; i < U; ++i) {
                ok &= ord[i] == ref[i];
                ok &= fabs(ws[i] - p[ref[i]] / s * sc) < 1e-5;
            }
            ok &= cnt[0] == 0;
        }
        fails += !ok;
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b)); CK(hipEventRecord(a));
        for (int i = 0; i < iters; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms, a, b));
        printf("router: top-%u order + weights x3 %s | %.2f us\n", U, ok ? "ok" : "FAIL", ms * 1e3 / iters);
    }
    // ---- norm + q8_1_x4 ----
    {
        const uint32_t N = 2048; const float eps = 1e-5f;
        std::vector<float> x(N), w(N); for (auto & v : x) v = 2 * nd(rng); for (auto & v : w) v = 1 + 0.2f * nd(rng);
        float *dx = dev(x), *dw = dev(w), *dy; uint8_t * dq; CK(hipMalloc(&dy, N * 4)); CK(hipMalloc(&dq, N / 128 * 144));
        hipLaunchKernelGGL(glm_norm_q8_f32, dim3(1), dim3(256), 0, 0, dx, dw, dy, dq, N, __builtin_bit_cast(uint32_t, eps));
        CK(hipDeviceSynchronize());
        auto y = host(dy, N); auto q = host(dq, N / 128 * 144);
        double ss = 0; for (float v : x) ss += (double) v * v; const float scale = 1.0f / sqrtf((float) (ss / N) + eps);
        double ey = 0; int qbad = 0;
        for (uint32_t i = 0; i < N; ++i) ey = std::max(ey, (double) fabs(y[i] - (x[i] * scale) * w[i]) / fabs((x[i] * scale) * w[i] + 1e-9));
        for (uint32_t blk = 0; blk < N / 32; ++blk) {
            float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, fabsf(y[blk * 32 + i]));
            const float d = amax / 127, id = d ? 1 / d : 0; int sum = 0;
            const uint8_t * g = &q[(blk / 4) * 144];
            for (int i = 0; i < 32; ++i) { const int qq = (int) roundf(y[blk * 32 + i] * id); sum += qq; qbad += (int8_t) g[16 + (blk % 4) * 32 + i] != qq; }
            qbad += ((const uint16_t *) g)[2 * (blk % 4)] != f2h(d);
            qbad += ((const uint16_t *) g)[2 * (blk % 4) + 1] != f2h(d * sum);
        }
        const bool ok = ey < 1e-5 && qbad == 0; fails += !ok;
        printf("norm q8: f32 max-rel %.3g, q8 mismatches %d %s\n", ey, qbad, ok ? "ok" : "FAIL");
    }

    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
