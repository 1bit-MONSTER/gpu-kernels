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

// Standalone check + timing of kernels/glm_mla_decode.hip against a float64 CPU reference on
// random inputs (random Q8_0 weights, random activations, random f16 K cache and masks).
// Development tool only (HIP runtime for allocation and events); the engine dispatches the same
// code objects through HRX.
//   hipcc -O3 --offload-arch=gfx1151 glm-mla-decode-harness.hip -o glm-mla-harness
//   glm-mla-harness [iters]

#include "../kernels/glm_mla_decode.hip"
#include "../kernels/glm_norm_q8.hip"
#include "../kernels/hrx_kernel_aliases.h"  // readable kernel names -> the ids they are compiled under

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

static float h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }
static uint16_t f2h(float f) { return __builtin_bit_cast(uint16_t, (_Float16) f); }

// random Q8_0 matrix: rows x k (k % 32 == 0), returns raw bytes and the dequantized values
static void make_q8(std::mt19937 & rng, size_t rows, size_t k, std::vector<uint8_t> & raw, std::vector<float> & deq) {
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.0005f, 0.004f);
    raw.assign(rows * k / 32 * 34, 0);
    deq.assign(rows * k, 0.0f);
    for (size_t b = 0; b < rows * k / 32; ++b) {
        const uint16_t d = f2h(sd(rng));
        memcpy(&raw[b * 34], &d, 2);
        for (int i = 0; i < 32; ++i) {
            const int8_t q = (int8_t) qd(rng);
            raw[b * 34 + 2 + i] = (uint8_t) q;
            deq[b * 32 + i]     = h2f(d) * q;
        }
    }
}

static double max_rel(const std::vector<float> & got, const std::vector<double> & ref, size_t n, size_t stride_g = 1, size_t stride_r = 1) {
    double num = 0, den = 0;
    for (size_t i = 0; i < n; ++i) {
        num = std::max(num, std::fabs(got[i * stride_g] - ref[i * stride_r]));
        den = std::max(den, std::fabs(ref[i * stride_r]));
    }
    return num / (den > 0 ? den : 1);
}


// time one launch of `f` with cold caches: a 256 MB memset before each timed launch
template <class F> static float cold_us(F f, int reps = 20) {
    static void * flush = nullptr;
    if (!flush) CK(hipMalloc(&flush, 256u << 20));
    hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
    std::vector<float> v;
    for (int i = 0; i < reps; ++i) {
        CK(hipMemsetAsync(flush, i, 256u << 20));
        CK(hipEventRecord(a)); f(); CK(hipEventRecord(b)); CK(hipEventSynchronize(b));
        float ms; CK(hipEventElapsedTime(&ms, a, b)); v.push_back(ms * 1e3f);
    }
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char ** argv) {
    const int iters = argc > 1 ? atoi(argv[1]) : 200;
    const uint32_t H = 20, QS = 256;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    int fails = 0;

    // ---------------- prep ----------------
    std::vector<uint8_t> kb_raw; std::vector<float> kb;
    make_q8(rng, (size_t) H * 512, 192, kb_raw, kb);
    std::vector<float> q(H * QS), kv(576), kvw(512), freq(32);
    for (auto & v : q) v = nd(rng);
    for (auto & v : kv) v = nd(rng) * 3.0f;
    for (auto & v : kvw) v = 0.5f + 0.1f * nd(rng);
    for (int i = 0; i < 32; ++i) freq[i] = powf(1e6f, -2.0f * i / 64.0f);
    const int32_t pos = 1234; const int64_t row = 77; const uint32_t cache_rows = 256;
    const float eps = 1e-5f, mscale = 1.0f;
    float *dq, *dkv, *dkvw, *dfreq, *dqcur; uint32_t * dkb; int32_t * dpos; int64_t * drow; _Float16 * dcache;
    CK(hipMalloc(&dq, q.size() * 4)); CK(hipMalloc(&dkv, 576 * 4)); CK(hipMalloc(&dkvw, 512 * 4)); CK(hipMalloc(&dfreq, 32 * 4));
    CK(hipMalloc(&dqcur, H * 576 * 4)); CK(hipMalloc(&dkb, kb_raw.size())); CK(hipMalloc(&dpos, 4)); CK(hipMalloc(&drow, 8));
    CK(hipMalloc(&dcache, cache_rows * 576 * 2)); CK(hipMemset(dcache, 0, cache_rows * 576 * 2));
    CK(hipMemcpy(dq, q.data(), q.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dkv, kv.data(), 576 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dkvw, kvw.data(), 512 * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dfreq, freq.data(), 32 * 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(dkb, kb_raw.data(), kb_raw.size(), hipMemcpyHostToDevice)); CK(hipMemcpy(dpos, &pos, 4, hipMemcpyHostToDevice));
    CK(hipMemcpy(drow, &row, 8, hipMemcpyHostToDevice));
    for (uint32_t mode = 0; mode < 2; ++mode) {
        hipLaunchKernelGGL(glm_mla_prep_f32, dim3(H * 8 + 1), dim3(256), 0, 0, dq, dkv, dkb, dkvw, dpos, dfreq, drow, dqcur, dcache,
                           H, QS, __builtin_bit_cast(uint32_t, eps), __builtin_bit_cast(uint32_t, mscale), cache_rows, mode);
        CK(hipDeviceSynchronize());
        std::vector<float> qcur(H * 576); std::vector<uint16_t> crow(576);
        CK(hipMemcpy(qcur.data(), dqcur, qcur.size() * 4, hipMemcpyDeviceToHost));
        CK(hipMemcpy(crow.data(), dcache + row * 576, 576 * 2, hipMemcpyDeviceToHost));
        std::vector<double> rq(H * 576), rk(576);
        for (uint32_t h = 0; h < H; ++h) {
            for (int r = 0; r < 512; ++r) {
                double s = 0; for (int k = 0; k < 192; ++k) s += (double) kb[((size_t) h * 512 + r) * 192 + k] * q[h * QS + k];
                rq[h * 576 + r] = s;
            }
            for (int i = 0; i < 32; ++i) {
                const int i0 = mode ? i : 2 * i, i1 = mode ? i + 32 : 2 * i + 1;
                const double a = (double) pos * freq[i], x0 = q[h * QS + 192 + i0], x1 = q[h * QS + 192 + i1];
                rq[h * 576 + 512 + i0] = x0 * cos(a) - x1 * sin(a);
                rq[h * 576 + 512 + i1] = x0 * sin(a) + x1 * cos(a);
            }
        }
        double ss = 0; for (int i = 0; i < 512; ++i) ss += (double) kv[i] * kv[i];
        const double sc = 1.0 / sqrt(ss / 512 + eps);
        for (int i = 0; i < 512; ++i) rk[i] = kv[i] * sc * kvw[i];
        for (int i = 0; i < 32; ++i) {
            const int i0 = mode ? i : 2 * i, i1 = mode ? i + 32 : 2 * i + 1;
            const double a = (double) pos * freq[i], x0 = kv[512 + i0], x1 = kv[512 + i1];
            rk[512 + i0] = x0 * cos(a) - x1 * sin(a);
            rk[512 + i1] = x0 * sin(a) + x1 * cos(a);
        }
        std::vector<float> kf(576); for (int i = 0; i < 576; ++i) kf[i] = h2f(crow[i]);
        const double eq = max_rel(qcur, rq, H * 576), ek = max_rel(kf, rk, 576);
        const bool ok = eq < 1e-4 && ek < 2e-3;
        fails += !ok;
        printf("prep mode %u: qcur max-rel %.3g, k row max-rel %.3g %s\n", mode, eq, ek, ok ? "ok" : "FAIL");
    }
    {
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
        CK(hipEventRecord(a));
        for (int i = 0; i < iters; ++i)
            hipLaunchKernelGGL(glm_mla_prep_f32, dim3(H * 8 + 1), dim3(256), 0, 0, dq, dkv, dkb, dkvw, dpos, dfreq, drow, dqcur, dcache,
                               H, QS, __builtin_bit_cast(uint32_t, eps), __builtin_bit_cast(uint32_t, mscale), cache_rows, 0u);
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms, a, b));
        const double us = ms * 1e3 / iters;
        printf("prep cold: %.2f us\n", cold_us([&] { hipLaunchKernelGGL(glm_mla_prep_f32, dim3(H * 8 + 1), dim3(256), 0, 0, dq, dkv, dkb, dkvw, dpos, dfreq, drow, dqcur, dcache,
                               H, QS, __builtin_bit_cast(uint32_t, eps), __builtin_bit_cast(uint32_t, mscale), cache_rows, 0u); }));
        printf("prep: %.2f us/call, W_kb %.2f MB -> %.0f GB/s\n", us, kb_raw.size() / 1e6, kb_raw.size() / us / 1e3);
    }



    // ---------------- q_a (Q4_K) + kv_a (Q8_0) with a q8_1_x4 activation ----------------
    {
        const uint32_t QA = 768, KF = 2048, KV = 576;
        std::uniform_int_distribution<int> bd(0, 255);
        std::vector<uint8_t> wqa((size_t) QA * KF / 256 * 144);
        for (size_t b = 0; b < wqa.size() / 144; ++b) {
            for (int i = 4; i < 144; ++i) wqa[b * 144 + i] = (uint8_t) bd(rng);
            const uint16_t d = f2h(0.002f + 0.001f * bd(rng) / 255.0f), dm = f2h(0.001f * bd(rng) / 255.0f);
            memcpy(&wqa[b * 144], &d, 2); memcpy(&wqa[b * 144 + 2], &dm, 2);
        }
        auto deq_q4k = [&](const uint8_t * x, float * y) {
            for (int b = 0; b < (int) KF / 256; ++b) {
                const uint8_t * blk = x + b * 144; const float d = h2f(*(const uint16_t *) blk), mn = h2f(*(const uint16_t *) (blk + 2));
                const uint8_t * sc = blk + 4; const uint8_t * q = blk + 16; int is = 0;
                auto gsm = [&](int j, int & dd, int & mm) { if (j < 4) { dd = sc[j] & 63; mm = sc[j + 4] & 63; } else { dd = (sc[j + 4] & 0xF) | ((sc[j - 4] >> 6) << 4); mm = (sc[j + 4] >> 4) | ((sc[j] >> 6) << 4); } };
                for (int j = 0; j < 256; j += 64) {
                    int s1, m1, s2, m2; gsm(is, s1, m1); gsm(is + 1, s2, m2);
                    for (int l = 0; l < 32; ++l) { y[b * 256 + j + l] = d * s1 * (q[l] & 0xF) - mn * m1; y[b * 256 + j + 32 + l] = d * s2 * (q[l] >> 4) - mn * m2; }
                    q += 32; is += 2;
                }
            }
        };
        std::vector<uint8_t> wkv_raw; std::vector<float> wkv; make_q8(rng, KV, KF, wkv_raw, wkv);
        std::vector<float> x(KF), ones(KF, 1.0f); for (auto & v : x) v = nd(rng);
        float *dx, *dw1, *dy, *dqa, *dkva; uint8_t *dq8, *dwqa; uint32_t * dwkv;
        CK(hipMalloc(&dx, KF * 4)); CK(hipMalloc(&dw1, KF * 4)); CK(hipMalloc(&dy, KF * 4)); CK(hipMalloc(&dq8, KF / 128 * 144));
        CK(hipMalloc(&dqa, QA * 4)); CK(hipMalloc(&dkva, KV * 4)); CK(hipMalloc(&dwqa, wqa.size())); CK(hipMalloc(&dwkv, wkv_raw.size()));
        CK(hipMemcpy(dx, x.data(), KF * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dw1, ones.data(), KF * 4, hipMemcpyHostToDevice));
        CK(hipMemcpy(dwqa, wqa.data(), wqa.size(), hipMemcpyHostToDevice)); CK(hipMemcpy(dwkv, wkv_raw.data(), wkv_raw.size(), hipMemcpyHostToDevice));
        hipLaunchKernelGGL(glm_norm_q8_f32, dim3(1), dim3(256), 0, 0, dx, dw1, dy, dq8, KF, __builtin_bit_cast(uint32_t, 1e-5f));
        const uint32_t qa_groups = QA / 16, groups = qa_groups + KV / 8;
        std::vector<float> wqn(QA); for (auto & v : wqn) v = 1 + 0.1f * nd(rng);
        float *dwqn, *dqn; uint8_t * dqn8; uint32_t * dcnt;
        CK(hipMalloc(&dwqn, QA * 4)); CK(hipMalloc(&dqn, QA * 4)); CK(hipMalloc(&dqn8, QA / 128 * 144)); CK(hipMalloc(&dcnt, 4)); CK(hipMemset(dcnt, 0, 4));
        CK(hipMemcpy(dwqn, wqn.data(), QA * 4, hipMemcpyHostToDevice));
        auto run = [&]() { hipLaunchKernelGGL(glm_mla_qkv_a_q8, dim3(groups), dim3(256), 0, 0, dq8, dwqa, dwkv, dwqn, dcnt, dqa, dkva, dqn, dqn8, QA, KV, qa_groups,
                                              __builtin_bit_cast(uint32_t, 1e-5f), 1u); };
        run(); CK(hipDeviceSynchronize());
        std::vector<uint8_t> q8(KF / 128 * 144); CK(hipMemcpy(q8.data(), dq8, q8.size(), hipMemcpyDeviceToHost));
        std::vector<double> xa(KF);
        for (uint32_t i = 0; i < KF; ++i) { const uint8_t * g = &q8[(i / 128) * 144]; xa[i] = h2f(((const uint16_t *) g)[2 * ((i % 128) / 32)]) * (int8_t) g[16 + i % 128]; }
        std::vector<float> qa(QA), kva(KV); CK(hipMemcpy(qa.data(), dqa, QA * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(kva.data(), dkva, KV * 4, hipMemcpyDeviceToHost));
        std::vector<float> rowv(KF); std::vector<double> rq(QA), rk(KV);
        for (uint32_t r = 0; r < QA; ++r) { deq_q4k(&wqa[(size_t) r * KF / 256 * 144], rowv.data()); double a = 0; for (uint32_t k = 0; k < KF; ++k) a += rowv[k] * xa[k]; rq[r] = a; }
        for (uint32_t r = 0; r < KV; ++r) { double a = 0; for (uint32_t k = 0; k < KF; ++k) a += wkv[(size_t) r * KF + k] * xa[k]; rk[r] = a; }
        const double eq = max_rel(qa, rq, QA), ek = max_rel(kva, rk, KV);
        // qn = rmsnorm(qa) * w and its q8 copy
        std::vector<float> qn(QA); std::vector<uint8_t> qn8(QA / 128 * 144); uint32_t cnt;
        CK(hipMemcpy(qn.data(), dqn, QA * 4, hipMemcpyDeviceToHost)); CK(hipMemcpy(qn8.data(), dqn8, qn8.size(), hipMemcpyDeviceToHost)); CK(hipMemcpy(&cnt, dcnt, 4, hipMemcpyDeviceToHost));
        double qs = 0; for (float v : qa) qs += (double) v * v; const float qsc = 1.0f / sqrtf((float) (qs / QA) + 1e-5f);
        std::vector<double> rqn(QA); for (uint32_t i = 0; i < QA; ++i) rqn[i] = (qa[i] * qsc) * wqn[i];
        const double en = max_rel(qn, rqn, QA);
        int qbad = 0;
        for (uint32_t blk = 0; blk < QA / 32; ++blk) {
            float amax = 0; for (int i = 0; i < 32; ++i) amax = std::max(amax, fabsf(qn[blk * 32 + i]));
            const float d = amax / 127, id = d ? 1 / d : 0; const uint8_t * g = &qn8[(blk / 4) * 144];
            for (int i = 0; i < 32; ++i) qbad += (int8_t) g[16 + (blk % 4) * 32 + i] != (int) roundf(qn[blk * 32 + i] * id);
            qbad += ((const uint16_t *) g)[2 * (blk % 4)] != f2h(d);
        }
        printf("qkv_a norm: qn max-rel %.3g, q8 mismatches %d, counter %u\n", en, qbad, cnt);
        const bool ok = eq < 1e-5 && ek < 1e-5 && en < 1e-5 && qbad == 0 && cnt == 0; fails += !ok;
        hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b)); CK(hipEventRecord(a));
        for (int i = 0; i < iters; ++i) run();
        CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms; CK(hipEventElapsedTime(&ms, a, b));
        printf("qkv_a: q_a max-rel %.3g, kv_a max-rel %.3g %s | %.2f us, W %.2f MB\n", eq, ek, ok ? "ok" : "FAIL", ms * 1e3 / iters, (wqa.size() + wkv_raw.size()) / 1e6);
    }


    // ---------------- attention + v_b ----------------
    std::vector<uint8_t> vb_raw; std::vector<float> vb;
    make_q8(rng, (size_t) H * 256, 512, vb_raw, vb);
    uint32_t * dvb; CK(hipMalloc(&dvb, vb_raw.size())); CK(hipMemcpy(dvb, vb_raw.data(), vb_raw.size(), hipMemcpyHostToDevice));
    const uint32_t key_counts[] = { 1, 7, 32, 33, 256, 1000, 4096, 32768 };
    for (uint32_t key_count : key_counts) {
        for (int masked = 0; masked < 2; ++masked) {
            const uint32_t tiles = (key_count + 31) / 32;
            const uint32_t chunks_target = std::min<uint32_t>(tiles, 32);
            const uint32_t tpc = (tiles + chunks_target - 1) / chunks_target;
            const uint32_t chunks = (tiles + tpc - 1) / tpc;
            std::vector<float> qc(H * 576); for (auto & v : qc) v = nd(rng);
            std::vector<uint16_t> kc((size_t) key_count * 576), mk(key_count);
            for (auto & v : kc) v = f2h(nd(rng));
            uint32_t valid = key_count;
            if (masked) valid = std::max<uint32_t>(1, key_count / 2 + 3 > key_count ? key_count : key_count / 2 + 3);
            for (uint32_t j = 0; j < key_count; ++j) mk[j] = f2h(j < valid ? 0.0f : -INFINITY);
            const float scale = 1.0f / sqrtf(256.0f) * 1.3f;
            float *dqc, *dpo, *dpml, *dout, *dout2; _Float16 *dk, *dm;
            CK(hipMalloc(&dqc, qc.size() * 4)); CK(hipMalloc(&dk, kc.size() * 2)); CK(hipMalloc(&dm, mk.size() * 2));
            CK(hipMalloc(&dpo, (size_t) chunks * H * 512 * 4)); CK(hipMalloc(&dpml, (size_t) chunks * H * 2 * 4));
            CK(hipMalloc(&dout, H * 256 * 4)); CK(hipMalloc(&dout2, H * 512 * 4));
            CK(hipMemcpy(dqc, qc.data(), qc.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice));
            CK(hipMemcpy(dm, mk.data(), mk.size() * 2, hipMemcpyHostToDevice));
            auto run = [&](bool with_vb) {
                hipLaunchKernelGGL(glm_mla_attn_partial_f32, dim3(chunks), dim3(256), 0, 0, dqc, dk, dm, dpo, dpml, H, key_count, 576u, tpc,
                                   __builtin_bit_cast(uint32_t, scale));
                if (with_vb)
                    hipLaunchKernelGGL(glm_mla_vb_combine_f32, dim3(H * 8), dim3(256), 0, 0, dpo, dpml, dvb, dout, H, chunks, 1u);
                else
                    hipLaunchKernelGGL(glm_mla_vb_combine_f32, dim3(H), dim3(256), 0, 0, dpo, dpml, dvb, dout2, H, chunks, 0u);
            };
            run(true); run(false); CK(hipDeviceSynchronize());
            std::vector<float> out(H * 256), out2(H * 512);
            CK(hipMemcpy(out.data(), dout, out.size() * 4, hipMemcpyDeviceToHost));
            CK(hipMemcpy(out2.data(), dout2, out2.size() * 4, hipMemcpyDeviceToHost));
            // reference
            std::vector<double> ro(H * 512), rv(H * 256);
            for (uint32_t h = 0; h < H; ++h) {
                std::vector<double> s(key_count); double mx = -INFINITY;
                for (uint32_t j = 0; j < valid; ++j) {
                    double d = 0; for (int c = 0; c < 576; ++c) d += (double) (float) (_Float16) qc[h * 576 + c] * h2f(kc[(size_t) j * 576 + c]);
                    s[j] = d * scale; mx = std::max(mx, s[j]);
                }
                double l = 0; std::vector<double> o(512, 0.0);
                for (uint32_t j = 0; j < valid; ++j) {
                    const double p = exp(s[j] - mx); l += p;
                    for (int d = 0; d < 512; ++d) o[d] += p * h2f(kc[(size_t) j * 576 + d]);
                }
                for (int d = 0; d < 512; ++d) ro[h * 512 + d] = o[d] / l;
                for (int r = 0; r < 256; ++r) {
                    double acc = 0; for (int d = 0; d < 512; ++d) acc += (double) vb[((size_t) h * 256 + r) * 512 + d] * ro[h * 512 + d];
                    rv[h * 256 + r] = acc;
                }
            }
            const double eo = max_rel(out2, ro, H * 512), ev = max_rel(out, rv, H * 256);

            const bool ok = eo < 5e-3 && ev < 5e-3;
            fails += !ok;
            // repeat determinism
            run(true); CK(hipDeviceSynchronize());
            std::vector<float> outb(H * 256); CK(hipMemcpy(outb.data(), dout, outb.size() * 4, hipMemcpyDeviceToHost));
            bool same = memcmp(out.data(), outb.data(), out.size() * 4) == 0;
            for (int rep = 0; rep < 200 && same; ++rep) {  // many repeats: races show up as differences
                run(true); CK(hipDeviceSynchronize());
                CK(hipMemcpy(outb.data(), dout, outb.size() * 4, hipMemcpyDeviceToHost));
                same = memcmp(out.data(), outb.data(), out.size() * 4) == 0;
            }
            fails += !same;
            hipEvent_t a, b; CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
            const int it = key_count >= 32768 ? 20 : iters;
            CK(hipEventRecord(a));
            for (int i = 0; i < it; ++i)
                hipLaunchKernelGGL(glm_mla_attn_partial_f32, dim3(chunks), dim3(256), 0, 0, dqc, dk, dm, dpo, dpml, H, key_count, 576u, tpc,
                                   __builtin_bit_cast(uint32_t, scale));
            CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms1; CK(hipEventElapsedTime(&ms1, a, b));
            CK(hipEventRecord(a));
            for (int i = 0; i < it; ++i)
                hipLaunchKernelGGL(glm_mla_vb_combine_f32, dim3(H * 8), dim3(256), 0, 0, dpo, dpml, dvb, dout, H, chunks, 1u);
            CK(hipEventRecord(b)); CK(hipEventSynchronize(b)); float ms2; CK(hipEventElapsedTime(&ms2, a, b));
#ifdef GLM_MLA_PROF
            {
                run(true); CK(hipDeviceSynchronize());
                unsigned long long t[16]; CK(hipMemcpyFromSymbol(t, HIP_SYMBOL(glm_prof), sizeof(t)));
                printf("  phases (us, block 0): q %.2f | k-stage %.2f | S %.2f | softmax %.2f | to-end-loop %.2f | write %.2f || combine merge %.2f | gemv %.2f\n",
                       (t[1]-t[0])/100.0, (t[2]-t[1])/100.0, (t[3]-t[2])/100.0, (t[4]-t[3])/100.0, (t[5]-t[4])/100.0, (t[6]-t[5])/100.0,
                       (t[9]-t[8])/100.0, (t[10]-t[9])/100.0);
            }
#endif
            if (masked) {  // masked keys must not matter: zero them and compare bit for bit
                std::vector<uint16_t> kz = kc;
                for (uint32_t j = valid; j < key_count; ++j) for (int c = 0; c < 576; ++c) kz[(size_t) j * 576 + c] = 0;
                CK(hipMemcpy(dk, kz.data(), kz.size() * 2, hipMemcpyHostToDevice));
                run(true); CK(hipDeviceSynchronize());
                std::vector<float> oz(H * 256); CK(hipMemcpy(oz.data(), dout, oz.size() * 4, hipMemcpyDeviceToHost));
                CK(hipMemcpy(dk, kc.data(), kc.size() * 2, hipMemcpyHostToDevice));
                const bool mz = memcmp(oz.data(), out.data(), oz.size() * 4) == 0;
                if (!mz) { double d = 0; for (size_t i = 0; i < oz.size(); ++i) d = std::max(d, (double) fabs(oz[i] - out[i])); printf("  masked keys change the output: max |diff| %.3g FAIL\n", d); fails++; }
            }
            if (key_count == 256 && !masked) {
                printf("partial cold: %.2f us, combine+v_b cold: %.2f us\n",
                       cold_us([&] { hipLaunchKernelGGL(glm_mla_attn_partial_f32, dim3(chunks), dim3(256), 0, 0, dqc, dk, dm, dpo, dpml, H, key_count, 576u, tpc, __builtin_bit_cast(uint32_t, scale)); }),
                       cold_us([&] { hipLaunchKernelGGL(glm_mla_vb_combine_f32, dim3(H * 8), dim3(256), 0, 0, dpo, dpml, dvb, dout, H, chunks, 1u); }));
            }
            printf("attn n_kv %5u valid %5u chunks %2u x %3u tiles: o max-rel %.3g, v_b max-rel %.3g, repeat %s %s | partial %.2f us, combine+v_b %.2f us\n",
                   key_count, valid, chunks, tpc, eo, ev, same ? "identical" : "DIFFERS", ok ? "ok" : "FAIL", ms1 * 1e3 / it, ms2 * 1e3 / it);
            CK(hipFree(dqc)); CK(hipFree(dk)); CK(hipFree(dm)); CK(hipFree(dpo)); CK(hipFree(dpml)); CK(hipFree(dout)); CK(hipFree(dout2));
        }
    }
    printf("%s (%d failures)\n", fails ? "FAIL" : "PASS", fails);
    return fails ? 1 : 0;
}
