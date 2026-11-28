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

// Standalone check + timing of the ZAYA CCA prefill kernels against zaya_cca_ref.py data.
// Development tool only (HIP runtime for allocation and events); the engine dispatches the
// same code objects through HRX.
//   hipcc -O3 --offload-arch=gfx1151 zaya-cca-prefill-harness.hip -o harness
//   harness <refdir> [iters]

#include "../kernels/zaya_cca_prefill_qk_f32.hip"
#include "../kernels/hip_concat_f32.hip"
#include "../kernels/hrx_kernel_aliases.h"  // readable kernel names -> the ids they are compiled under

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { fprintf(stderr, "%s:%d %s\n", __FILE__, __LINE__, hipGetErrorString(e_)); exit(2); } } while (0)

static std::vector<char> load(const std::string & p) {
    FILE * f = fopen(p.c_str(), "rb");
    if (!f) { fprintf(stderr, "missing %s\n", p.c_str()); exit(2); }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    std::vector<char> b(n); if (fread(b.data(), 1, n, f) != (size_t) n) exit(2); fclose(f);
    return b;
}
template <class T> static T * up(const std::vector<char> & b) {
    void * d; CK(hipMalloc(&d, b.size() ? b.size() : 4)); CK(hipMemcpy(d, b.data(), b.size(), hipMemcpyHostToDevice)); return (T *) d;
}
static int jint(const std::string & js, const char * key) {
    auto p = js.find(std::string("\"") + key + "\""); p = js.find(':', p); return atoi(js.c_str() + p + 1);
}

struct Cmp { double max_abs = 0, max_rel_norm = 0, rms = 0; size_t n = 0; };
static Cmp compare(const float * got, const float * ref, size_t n, size_t row) {
    Cmp c; double se = 0;
    for (size_t r = 0; r < n / row; ++r) {
        double nr = 0, ne = 0;
        for (size_t i = 0; i < row; ++i) {
            double d = (double) got[r * row + i] - ref[r * row + i];
            if (std::isnan(got[r * row + i])) d = 1e30;
            c.max_abs = std::max(c.max_abs, std::fabs(d)); se += d * d; nr += (double) ref[r * row + i] * ref[r * row + i]; ne += d * d;
        }
        c.max_rel_norm = std::max(c.max_rel_norm, std::sqrt(ne / std::max(nr, 1e-30)));
    }
    c.n = n; c.rms = std::sqrt(se / n); return c;
}

int main(int argc, char ** argv) {
    if (argc < 2) { fprintf(stderr, "usage: harness <refdir> [iters]\n"); return 2; }
    const std::string d = argv[1];
    const int iters = argc > 2 ? atoi(argv[2]) : 200;
    const std::string meta(load(d + "/meta.json").data(), load(d + "/meta.json").size());
    const uint32_t T = jint(meta, "T"), S = jint(meta, "S"), nh = jint(meta, "n_head"), nkv = jint(meta, "n_kv");
    const uint32_t n_qk = (nh + nkv) * 128;
    auto qraw = load(d + "/qraw.f32"), kraw = load(d + "/kraw.f32"), state = load(d + "/state.f32");
    auto qref = load(d + "/q_ref.f32"), kref = load(d + "/k_ref.f32"), sref = load(d + "/state_ref.f32");
    float * dq = up<float>(qraw); float * dk = up<float>(kraw); float * dst = up<float>(state);
    float * dwdw = up<float>(load(d + "/w_dw.f32")); float * dbdw = up<float>(load(d + "/b_dw.f32"));
    _Float16 * dwg = up<_Float16>(load(d + "/w_grp.f16")); float * dbg = up<float>(load(d + "/b_grp.f32"));
    float * dks = up<float>(load(d + "/k_scale.f32"));
    float *qo, *ko, *so;
    CK(hipMalloc(&qo, qref.size())); CK(hipMalloc(&ko, kref.size())); CK(hipMalloc(&so, sref.size()));
    const float eps = 1e-24f; uint32_t eps_bits; memcpy(&eps_bits, &eps, 4);
    dim3 grid(nh + nkv, (T + kTile - 1) / kTile, S);
    auto launch = [&] {
        hipLaunchKernelGGL(zaya_cca_prefill_qk_f32, grid, dim3(256), 0, 0, dq, dk, dst, dwdw, dbdw, dwg, dbg, dks, qo, ko, so,
                           T, nh, nkv, nh * 128, nkv * 128, eps_bits);
    };
    std::vector<float> hq(qref.size() / 4), hk(kref.size() / 4), hs(sref.size() / 4), hq0, hk0;
    int bad = 0;
    for (int rep = 0; rep < 3; ++rep) {
        CK(hipMemset(qo, 0xff, qref.size())); CK(hipMemset(ko, 0xff, kref.size())); CK(hipMemset(so, 0xff, sref.size()));
        launch(); CK(hipDeviceSynchronize());
        CK(hipMemcpy(hq.data(), qo, qref.size(), hipMemcpyDeviceToHost));
        CK(hipMemcpy(hk.data(), ko, kref.size(), hipMemcpyDeviceToHost));
        CK(hipMemcpy(hs.data(), so, sref.size(), hipMemcpyDeviceToHost));
        if (rep == 0) { hq0 = hq; hk0 = hk; }
        else if (memcmp(hq0.data(), hq.data(), qref.size()) || memcmp(hk0.data(), hk.data(), kref.size())) { printf("NONDETERMINISTIC rep %d\n", rep); bad = 1; }
    }
    Cmp cq = compare(hq.data(), (const float *) qref.data(), hq.size(), 128);
    Cmp ck = compare(hk.data(), (const float *) kref.data(), hk.size(), 128);
    Cmp cs = compare(hs.data(), (const float *) sref.data(), hs.size(), 2);
    printf("T=%u S=%u  Q max_abs %.3g rms %.3g max_rel_row %.3g | K max_abs %.3g rms %.3g max_rel_row %.3g | state max_abs %.3g\n",
           T, S, cq.max_abs, cq.rms, cq.max_rel_norm, ck.max_abs, ck.rms, ck.max_rel_norm, cs.max_abs);
    // tolerance: outputs are unit-RMS rows; f16 rounding of the conv activations is in the reference too
    if (!(cq.max_rel_norm < 2e-3 && ck.max_rel_norm < 2e-3 && cs.max_abs == 0.0)) { printf("FAIL tolerance\n"); bad = 1; }

    // shift-concat (the cca_hs_d CONCAT along tokens): out[t] = t == 0 ? prev : cur[t - 1], per sequence
    {
        const uint32_t E = 2048;
        std::vector<float> prev(E * S), cur((size_t) E * T * S), ref((size_t) E * T * S), got(ref.size());
        for (size_t i = 0; i < prev.size(); ++i) prev[i] = (float) ((i * 2654435761u) % 1000) * 0.001f - 0.5f;
        for (size_t i = 0; i < cur.size(); ++i) cur[i] = (float) ((i * 40503u) % 977) * 0.01f;
        for (uint32_t s = 0; s < S; ++s) for (uint32_t t = 0; t < T; ++t) for (uint32_t e = 0; e < E; ++e)
            ref[((size_t) s * T + t) * E + e] = t == 0 ? prev[s * E + e] : cur[((size_t) s * T + t - 1) * E + e];
        float *dp, *dc, *dout;
        CK(hipMalloc(&dp, prev.size() * 4)); CK(hipMalloc(&dc, cur.size() * 4)); CK(hipMalloc(&dout, ref.size() * 4));
        CK(hipMemcpy(dp, prev.data(), prev.size() * 4, hipMemcpyHostToDevice)); CK(hipMemcpy(dc, cur.data(), cur.size() * 4, hipMemcpyHostToDevice));
        // ggml view: a = prev [E, 1, S] (nb1 = E, nb2 = E), b = cur view [E, T-1, S] (nb1 = E, nb2 = T*E), dim 1
        auto cat = [&] {
            const uint32_t ne0 = E, ne1 = T, ne2 = S, ne3 = 1;
            const uint32_t n = ne0 * ne1 * ne2 * ne3;
            hipLaunchKernelGGL(hip_concat_f32, dim3((n / 4 + 255) / 256), dim3(256), 0, 0, dp, dc, dout,
                               ne0, ne1, ne2, ne3, 1u, 1u,
                               1u, E, E, 0u,           // a strides (elements) nb0 nb1 nb2 nb3
                               1u, E, T * E, 0u,       // b strides
                               1u);                    // vec4
        };
        CK(hipMemset(dout, 0xff, ref.size() * 4)); cat(); CK(hipDeviceSynchronize());
        CK(hipMemcpy(got.data(), dout, ref.size() * 4, hipMemcpyDeviceToHost));
        const bool ok = memcmp(got.data(), ref.data(), ref.size() * 4) == 0;
        printf("concat dim1 [%u x %u x %u]: %s\n", E, T, S, ok ? "exact" : "MISMATCH");
        if (!ok) bad = 1;
        hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
        std::vector<float> ts;
        for (int i = 0; i < iters; ++i) { CK(hipEventRecord(e0)); cat(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms); }
        std::sort(ts.begin(), ts.end());
        const double bytes = 2.0 * ref.size() * 4;
        printf("concat median %.1f us (%.0f GB/s)\n", ts[ts.size() / 2] * 1e3, bytes / (ts[ts.size() / 2] * 1e-3) / 1e9);
    }

    hipEvent_t e0, e1; CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));
    for (int i = 0; i < 20; ++i) launch();
    std::vector<float> ts;
    for (int i = 0; i < iters; ++i) { CK(hipEventRecord(e0)); launch(); CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1)); float ms; CK(hipEventElapsedTime(&ms, e0, e1)); ts.push_back(ms); }
    std::sort(ts.begin(), ts.end());
    const double med = ts[ts.size() / 2] * 1e3;
    const double bytes = (double) T * S * (nh + nkv) * 128 * 4 * 2   // raw in + out
                       + (double) T * S * nh * 128 * 4 * 0.25 * 2      // qk mean re-reads (k heads read q heads)
                       + 2.0 * n_qk * 128 * 2;                          // grouped conv weights
    const double flops = 2.0 * 2 * n_qk * 128 * (double) T * S;
    printf("cca_prefill_qk median %.1f us  min %.1f  (%.0f GB/s, %.2f TFLOP/s)\n", med, ts[0] * 1e3, bytes / (med * 1e-6) / 1e9, flops / (med * 1e-6) / 1e12);
    printf("%s\n", bad ? "RESULT FAIL" : "RESULT PASS");
    return bad;
}
