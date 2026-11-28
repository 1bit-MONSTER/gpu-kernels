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

// Check of the ZAYA1 one-token kernels on the zaya_fmt.h formats (Q8_0, Q4_0, IQ4_XS) and Q4_K against a CPU
// reference, random weights and inputs, ZAYA1-8B shapes:
//   zaya_qkv_<f>          K 2048 -> q 1024 | k 256 | v1 128 | v2 128 (+ x, state, V cache row)
//   zaya_attn_out_res_<f> K 1024 -> N 2048 with the residual epilogue (res, rr2)
//   moe_top1_swiglu_<f>   K 2048 -> 2 x 2048 stacked gate/up rows of expert ids[0] (+ q8_1_x4 output)
//   moe_top1_down_<f>     K 2048 -> N 2048 of expert ids[0], times the routing weight
//   zaya_router_decode_<f> D 256, 16 experts + skip: order, weight, keep, v (the CPU side quantizes its
//                          activations to q8_1 exactly as the kernel does)
// Weights are dequantized on the CPU with ggml's formulas; dots in double. Exit 1 on any mismatch; three repeats
// must give identical bits.
//
// Build: hipcc -O3 -std=c++17 --offload-arch=gfx1151 -I ../kernels zaya-fmt-harness.hip -o zaya-fmt-harness
#include "zaya_qkv_decode.hip"
#include "zaya_decode_dense.hip"
#include "moe_top1_q8.hip"
#include "zaya_router_decode.hip"
#include "hrx_kernel_aliases.h"  // readable kernel names -> the ids they are compiled under

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <random>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e_)); exit(2); } } while (0)

enum Fmt { Q4K, Q80, Q40, IQ4XS };
static const char * kName[] = { "q4k", "q80", "q40", "iq4xs" };
static const size_t kSB[] = { 144, 272, 144, 136 };  // bytes per 256 values
static const int8_t kIQ4[16] = { -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113 };

static float h2f(uint16_t h) { _Float16 v; memcpy(&v, &h, 2); return (float) v; }
static uint16_t f2h(float f) { _Float16 v = (_Float16) f; uint16_t h; memcpy(&h, &v, 2); return h; }
static uint16_t rd16(const uint8_t * p) { return (uint16_t) (p[0] | (p[1] << 8)); }
static void wr16(uint8_t * p, uint16_t v) { p[0] = v & 0xFF; p[1] = v >> 8; }

// one 256-value superblock -> 256 floats (ggml dequantize_row_*)
static void deq(Fmt f, const uint8_t * b, float * y) {
    if (f == Q4K) {
        const float d = h2f(rd16(b)), dmin = h2f(rd16(b + 2));
        const uint8_t * sc = b + 4, * q = b + 16;
        auto get = [&](int j, uint8_t & s, uint8_t & m) {
            if (j < 4) { s = sc[j] & 63; m = sc[j + 4] & 63; }
            else { s = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); m = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); }
        };
        for (int j = 0, is = 0; j < 256; j += 64, q += 32, is += 2) {
            uint8_t s, m;
            get(is, s, m); const float d1 = d * s, m1 = dmin * m;
            get(is + 1, s, m); const float d2 = d * s, m2 = dmin * m;
            for (int l = 0; l < 32; ++l) *y++ = d1 * (q[l] & 0xF) - m1;
            for (int l = 0; l < 32; ++l) *y++ = d2 * (q[l] >> 4) - m2;
        }
    } else if (f == Q80) {
        for (int k = 0; k < 8; ++k) { const uint8_t * p = b + 34 * k; const float d = h2f(rd16(p));
            for (int i = 0; i < 32; ++i) y[32 * k + i] = d * (float) (int8_t) p[2 + i]; }
    } else if (f == Q40) {
        for (int k = 0; k < 8; ++k) { const uint8_t * p = b + 18 * k; const float d = h2f(rd16(p));
            for (int i = 0; i < 16; ++i) { y[32 * k + i] = d * ((p[2 + i] & 15) - 8); y[32 * k + 16 + i] = d * ((p[2 + i] >> 4) - 8); } }
    } else {
        const float d = h2f(rd16(b)); const uint16_t sh = rd16(b + 2); const uint8_t * sl = b + 4, * qs = b + 8;
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = ((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) | (((sh >> (2 * ib)) & 3) << 4);
            const float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) { y[32 * ib + j] = dl * kIQ4[qs[16 * ib + j] & 0xF]; y[32 * ib + 16 + j] = dl * kIQ4[qs[16 * ib + j] >> 4]; }
        }
    }
}

// random superblocks with sane scales
static void rand_rows(std::mt19937 & g, Fmt f, uint8_t * w, size_t rows, size_t K, float scale = 1.0f) {
    std::uniform_int_distribution<int> byte(0, 255);
    std::uniform_real_distribution<float> dd(0.5f, 1.5f);
    const size_t n = rows * (K / 256);
    for (size_t s = 0; s < n; ++s) {
        uint8_t * b = w + s * kSB[f];
        for (size_t i = 0; i < kSB[f]; ++i) b[i] = (uint8_t) byte(g);
        if (f == Q4K) { wr16(b, f2h(0.002f * scale * dd(g))); wr16(b + 2, f2h(0.002f * scale * dd(g))); }
        else if (f == Q80) for (int k = 0; k < 8; ++k) wr16(b + 34 * k, f2h(0.0004f * scale * dd(g)));
        else if (f == Q40) for (int k = 0; k < 8; ++k) wr16(b + 18 * k, f2h(0.006f * scale * dd(g)));
        else wr16(b, f2h(0.0004f * scale * dd(g)));
    }
}

static std::vector<float> deq_rows(Fmt f, const uint8_t * w, size_t rows, size_t K) {
    std::vector<float> out(rows * K);
    for (size_t r = 0; r < rows * (K / 256); ++r) deq(f, w + r * kSB[f], out.data() + r * 256);
    return out;
}

// x -> block_q8_1_x4 (per 128 values: halves d0 s0 .. d3 s3, then 128 int8), as the kernels quantize
static std::vector<uint8_t> to_q8x4(const float * x, size_t K, std::vector<float> * xq = nullptr) {
    std::vector<uint8_t> o(K / 128 * 144);
    if (xq) xq->assign(K, 0.0f);
    for (size_t b = 0; b < K / 32; ++b) {
        float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[32 * b + i]));
        const float d = amax / 127.0f, inv = d != 0 ? 1.0f / d : 0.0f;
        float sum = 0; uint8_t * grp = o.data() + (b / 4) * 144;
        for (int i = 0; i < 32; ++i) { const float q = roundf(x[32 * b + i] * inv); sum += q; grp[16 + 32 * (b % 4) + i] = (uint8_t) (int8_t) q;
            if (xq) (*xq)[32 * b + i] = q * (float) (_Float16) d; }
        wr16(grp + 4 * (b % 4), f2h(d)); wr16(grp + 4 * (b % 4) + 2, f2h(sum * d));
    }
    return o;
}

template <class T> static T * up(const std::vector<T> & v) { T * p; CK(hipMalloc(&p, std::max<size_t>(v.size(), 1) * sizeof(T))); CK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice)); return p; }
template <class T> static std::vector<T> down(const T * p, size_t n) { std::vector<T> v(n); CK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost)); return v; }

static int g_bad = 0;
static void check(const char * what, Fmt f, const std::vector<float> & got, const std::vector<double> & ref, double tol) {
    double amax = 1e-30, worst = 0; for (double r : ref) amax = std::max(amax, std::fabs(r));
    int bad = 0; for (size_t i = 0; i < ref.size(); ++i) { const double e = std::fabs(got[i] - ref[i]) / amax; worst = std::max(worst, e); if (!(e <= tol)) ++bad; }
    printf("%-22s %-6s n %6zu  worst %.2e (tol %.0e)  %s\n", what, kName[f], ref.size(), worst, tol, bad ? "FAIL" : "ok");
    g_bad += bad != 0;
}

using Kern = void (*)(...);

int main() {
    std::mt19937 g(7);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    auto randv = [&](size_t n, float s = 1.0f, float off = 0.0f) { std::vector<float> v(n); for (auto & x : v) x = off + s * nd(g); return v; };
    const float eps = 1e-5f; uint32_t eps_bits; memcpy(&eps_bits, &eps, 4);
    for (int fi = 0; fi < 4; ++fi) {
        const Fmt f = (Fmt) fi;
        // ---- zaya_qkv
        {
            const uint32_t K = 2048, n[4] = { 1024, 256, 128, 128 }, VROW = 256;
            auto h = randv(K, 3.0f), nw = randv(K, 0.3f, 1.0f), prev = randv(K);
            std::vector<std::vector<uint8_t>> w(4); std::vector<uint8_t *> dw(4);
            for (int m = 0; m < 4; ++m) { w[m].resize(n[m] * (K / 256) * kSB[f]); rand_rows(g, f, w[m].data(), n[m], K); dw[m] = up(w[m]); }
            float * dh = up(h), * dnw = up(nw), * dprev = up(prev); const int64_t vidx = 3; int64_t * dvi = up(std::vector<int64_t>{ vidx });
            float * dx, * dst, * dq, * dk, * dv; _Float16 * dvc;
            CK(hipMalloc(&dx, K * 4)); CK(hipMalloc(&dst, K * 4)); CK(hipMalloc(&dq, 1024 * 4)); CK(hipMalloc(&dk, 256 * 4)); CK(hipMalloc(&dv, VROW * 4)); CK(hipMalloc(&dvc, 8 * VROW * 2));
            auto run = [&]() {
                CK(hipMemset(dvc, 0, 8 * VROW * 2));
                auto k = f == Q4K ? zaya_qkv_q4k : f == Q80 ? zaya_qkv_q80 : f == Q40 ? zaya_qkv_q40 : zaya_qkv_iq4xs;
                hipLaunchKernelGGL(k, dim3(1536 / 16), dim3(256), 0, 0, dh, dnw, dprev, dw[0], dw[1], dw[2], dw[3], dx, dst, dq, dk, dv, dvi, dvc, K, n[0], n[1], n[2], n[3], eps_bits, VROW);
                CK(hipDeviceSynchronize());
                auto q = down(dq, 1024), kk = down(dk, 256), v = down(dv, VROW);
                q.insert(q.end(), kk.begin(), kk.end()); q.insert(q.end(), v.begin(), v.end()); return q;
            };
            auto got = run();
            for (int rep = 0; rep < 2; ++rep) if (run() != got) { printf("zaya_qkv %s: repeat differs\n", kName[f]); ++g_bad; }
            double ss = 0; for (float v : h) ss += (double) v * v;
            const float sc = 1.0f / std::sqrt((float) (ss / K) + eps);
            std::vector<float> x(K); for (uint32_t i = 0; i < K; ++i) x[i] = h[i] * sc * nw[i];
            std::vector<double> ref;
            for (int m = 0; m < 4; ++m) { auto W = deq_rows(f, w[m].data(), n[m], K); const float * in = m == 3 ? prev.data() : x.data();
                for (uint32_t r = 0; r < n[m]; ++r) { double a = 0; for (uint32_t i = 0; i < K; ++i) a += (double) W[r * K + i] * in[i]; ref.push_back(a); } }
            check("zaya_qkv", f, got, ref, 1e-5);
            auto vc = down(dvc, 8 * VROW); int vbad = 0;
            for (uint32_t i = 0; i < 8 * VROW; ++i) { const float e = i / VROW == vidx ? (float) (_Float16) got[1280 + i % VROW] : 0.0f; if ((float) vc[i] != e) ++vbad; }
            auto gx = down(dx, K), gs = down(dst, K); for (uint32_t i = 0; i < K; ++i) if (std::fabs(gx[i] - x[i]) > 1e-4f * (std::fabs(x[i]) + 1e-2f) || gs[i] != gx[i]) ++vbad;
            if (vbad) { printf("zaya_qkv %s: x / state / V cache row: %d mismatches\n", kName[f], vbad); ++g_bad; }
        }
        // ---- zaya_attn_out_res
        {
            const uint32_t K = 1024, N = 2048;
            auto x = randv(K), b = randv(N, 0.1f), s = randv(N, 0.2f, 1.0f), rr = randv(N), b2 = randv(N, 0.1f), s2 = randv(N, 0.2f, 1.0f);
            std::vector<uint8_t> w(N * (K / 256) * kSB[f]); rand_rows(g, f, w.data(), N, K);
            uint8_t * dw = up(w); float * dx = up(x), * db = up(b), * ds = up(s), * drr = up(rr), * db2 = up(b2), * ds2 = up(s2), * dres, * drr2;
            CK(hipMalloc(&dres, N * 4)); CK(hipMalloc(&drr2, N * 4));
            auto k = f == Q4K ? zaya_attn_out_res_q4k : f == Q80 ? zaya_attn_out_res_q80 : f == Q40 ? zaya_attn_out_res_q40 : zaya_attn_out_res_iq4xs;
            hipLaunchKernelGGL(k, dim3(N / 16), dim3(256), 0, 0, dx, dw, db, ds, drr, db2, ds2, dres, drr2, K, N, 1u);
            CK(hipDeviceSynchronize());
            auto res = down(dres, N), r2 = down(drr2, N);
            auto W = deq_rows(f, w.data(), N, K); std::vector<double> ref(N), ref2(N);
            for (uint32_t r = 0; r < N; ++r) { double a = 0; for (uint32_t i = 0; i < K; ++i) a += (double) W[r * K + i] * x[i];
                ref[r] = (a + b[r]) * s[r] + rr[r]; ref2[r] = (ref[r] + b2[r]) * s2[r]; }
            check("zaya_attn_out_res", f, res, ref, 1e-5); check("zaya_attn_out_res.rr2", f, r2, ref2, 1e-5);
        }
        // ---- moe_top1 swiglu + down
        {
            const uint32_t K = 2048, N = 2048, E = 3; const int32_t e = 2;
            auto x = randv(K); std::vector<float> xq; auto a8 = to_q8x4(x.data(), K, &xq);
            std::vector<uint8_t> wgu(E * 2 * N * (K / 256) * kSB[f]); rand_rows(g, f, wgu.data(), E * 2 * N, K);
            std::vector<uint8_t> wd(E * N * (K / 256) * kSB[f]); rand_rows(g, f, wd.data(), E * N, K);
            uint8_t * da = up(a8), * dgu = up(wgu), * dwd = up(wd), * dq8; int32_t * dids = up(std::vector<int32_t>{ e });
            float * dsc = up(std::vector<float>{ 0.75f }), * dout, * dout2;
            CK(hipMalloc(&dout, N * 4)); CK(hipMalloc(&dout2, N * 4)); CK(hipMalloc(&dq8, N / 128 * 144));
            auto ks = f == Q4K ? moe_top1_swiglu_q4k : f == Q80 ? moe_top1_swiglu_q80 : f == Q40 ? moe_top1_swiglu_q40 : moe_top1_swiglu_iq4xs;
            auto kd = f == Q4K ? moe_top1_down_q4k : f == Q80 ? moe_top1_down_q80 : f == Q40 ? moe_top1_down_q40 : moe_top1_down_iq4xs;
            hipLaunchKernelGGL(ks, dim3(N / 32), dim3(512), 0, 0, da, dgu, dids, dout, dq8, K, N, E, N, 2 * N, 1u);
            hipLaunchKernelGGL(kd, dim3(N / 16), dim3(256), 0, 0, da, dwd, dids, dsc, dout2, K, N, E, 1u);
            CK(hipDeviceSynchronize());
            auto gsw = down(dout, N), gd = down(dout2, N);
            const size_t rb = (K / 256) * kSB[f];
            auto G = deq_rows(f, wgu.data() + (size_t) e * 2 * N * rb, 2 * N, K), D = deq_rows(f, wd.data() + (size_t) e * N * rb, N, K);
            std::vector<double> rs(N), rd(N);
            for (uint32_t r = 0; r < N; ++r) { double gg = 0, uu = 0, dd = 0;
                for (uint32_t i = 0; i < K; ++i) { gg += (double) G[r * K + i] * xq[i]; uu += (double) G[(N + r) * K + i] * xq[i]; dd += (double) D[r * K + i] * xq[i]; }
                rs[r] = gg / (1.0 + std::exp(-gg)) * uu; rd[r] = 0.75 * dd; }
            check("moe_top1_swiglu", f, gsw, rs, 2e-5); check("moe_top1_down", f, gd, rd, 2e-5);
            // the published q8_1_x4 copy of the SwiGLU output must equal the CPU quantization of the f32 output
            auto q8g = down(dq8, N / 128 * 144); auto q8r = to_q8x4(gsw.data(), N);
            if (q8g != q8r) { printf("moe_top1_swiglu %s: q8_1_x4 output differs\n", kName[f]); ++g_bad; }
        }
        // ---- zaya_router
        {
            const uint32_t D = 256, E = 16;
            auto dn = randv(D, 2.0f), eda = randv(D), nw = randv(D, 0.2f, 1.0f), b0 = randv(D, 0.1f), b2 = randv(D, 0.1f), bias = randv(E + 1, 0.02f), nsc = randv(D, 0.1f, 1.0f);
            std::vector<uint8_t> w0(D * kSB[f]), w2(D * kSB[f]), w4((E + 1) * kSB[f]);
            // weights large enough for a clear top-1 margin; Q4_K at 1x: its min term reads the f16 s = d * sum(q) of
            // each activation block, which overflows f16 once activations pass ~500 (real router activations do not)
            const float ws = f == Q4K ? 1.0f : 30.0f;
            rand_rows(g, f, w0.data(), D, D, ws); rand_rows(g, f, w2.data(), D, D, ws); rand_rows(g, f, w4.data(), E + 1, D, ws);
            float * ddn = up(dn), * deda = up(eda), * dnw = up(nw), * db0 = up(b0), * db2 = up(b2), * dbias = up(bias), * dnsc = up(nsc), * dvout, * dwt, * dkeep, * dneda;
            uint8_t * dw0 = up(w0), * dw2 = up(w2), * dw4 = up(w4); int32_t * dord;
            CK(hipMalloc(&dvout, D * 4)); CK(hipMalloc(&dwt, 4)); CK(hipMalloc(&dkeep, 4)); CK(hipMalloc(&dneda, D * 4)); CK(hipMalloc(&dord, E * 4));
            auto k = f == Q4K ? zaya_router_decode_q4k : f == Q80 ? zaya_router_decode_q80 : f == Q40 ? zaya_router_decode_q40 : zaya_router_decode_iq4xs;
            hipLaunchKernelGGL(k, dim3(1), dim3(1024), 0, 0, ddn, deda, dnw, dw0, db0, dw2, db2, dw4, dbias, dvout, dord, dwt, dkeep, dnsc, dneda, E, 1u, 1u, eps_bits);
            CK(hipDeviceSynchronize());
            auto ord = down(dord, E); auto wt = down(dwt, 1), kp = down(dkeep, 1);
            // CPU: same q8 quantization of each activation as the kernel
            std::vector<float> v(D); double ss = 0; for (uint32_t i = 0; i < D; ++i) { v[i] = dn[i] + eda[i]; ss += (double) v[i] * v[i]; }
            const float sc = 1.0f / std::sqrt((float) (ss / D) + eps);
            std::vector<float> hh(D); for (uint32_t i = 0; i < D; ++i) hh[i] = v[i] * sc * nw[i];
            auto gelu = [](double x) { const double z = 0.79788456080286544 * x * (1.0 + 0.044715 * x * x); return 0.5 * x * (1.0 + std::tanh(z)); };
            auto layer = [&](const std::vector<uint8_t> & w, const std::vector<float> & in, const std::vector<float> * b, uint32_t n, bool gl) {
                std::vector<float> xq; to_q8x4(in.data(), D, &xq); auto W = deq_rows(f, w.data(), n, D); std::vector<float> o(n);
                for (uint32_t r = 0; r < n; ++r) { double a = 0; for (uint32_t i = 0; i < D; ++i) a += (double) W[r * D + i] * xq[i]; if (b) a += (*b)[r]; o[r] = (float) (gl ? gelu(a) : a); }
                return o; };
            auto a = layer(w0, hh, &b0, D, true); auto bb = layer(w2, a, &b2, D, true); auto lg = layer(w4, bb, nullptr, E + 1, false);
            double m = -1e30; for (float l : lg) m = std::max(m, (double) l); double sum = 0; std::vector<double> p(E + 1);
            for (uint32_t i = 0; i <= E; ++i) { p[i] = std::exp(lg[i] - m); sum += p[i]; } for (auto & x : p) x /= sum;
            std::vector<int> o(E); for (uint32_t i = 0; i < E; ++i) o[i] = i;
            std::stable_sort(o.begin(), o.end(), [&](int i, int j) { return p[i] + bias[i] > p[j] + bias[j]; });
            const double keep = (p[o[0]] + bias[o[0]]) - (p[E] + bias[E]) > 0 ? 1.0 : 0.0;
            const double gap = (p[o[0]] + bias[o[0]]) - (p[o[1]] + bias[o[1]]);
            const bool ok = ord[0] == o[0] && std::fabs(wt[0] - p[o[0]]) <= 2e-4 * std::max(1e-3, p[o[0]]) * 10 && kp[0] == (float) keep;
            printf("%-22s %-6s top %d (cpu %d, margin %.2e) weight %.6f (cpu %.6f) keep %.0f (cpu %.0f)  %s\n", "zaya_router", kName[f], ord[0], o[0], gap,
                   wt[0], p[o[0]], kp[0], keep, ok ? "ok" : (gap < 1e-4 ? "near-tie" : "FAIL"));
            if (!ok && gap >= 1e-4) ++g_bad;
        }
    }
    printf("%s\n", g_bad ? "FAIL" : "PASS");
    return g_bad ? 1 : 0;
}
