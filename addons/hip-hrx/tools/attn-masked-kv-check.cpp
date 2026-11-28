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

// attn-masked-kv-check: FLASH_ATTN_EXT on the HRX backend must not depend on what masked KV cells
// hold. A KV cache keeps whatever earlier requests wrote in cells that the current mask hides (past
// the sequence end, before a shifted sequence, a hole, outside a sliding window, and cells beyond the
// view), and on gfx1151 an f16 WMMA result depends on the B values that a zero A weight multiplies,
// so a P x V product over masked keys with stale V changes the output bits.
//
// One graph per process, built like llama.cpp builds it (K/V cache views [D, cells, Hkv] of a larger
// cache, Q [D, Hq, T] permuted, f16 mask [cells, T], f32 precision). Runs: masked and out-of-view
// cells zero; random (two seeds); the first random run repeated twice. All must be bit-identical.
// NMSE against the CPU backend is reported for the zero run. Set GGML_HRX_LOG_DISPATCH=1 to see the
// kernel that ran.
//
//   attn-masked-kv-check D DV Hq Hkv T cells visible [shift=0] [hole=0] [window=0] [sinks=0] [mla=0] [seed=1] [gate=0]
//
// Cells [shift, shift + visible) hold the sequence (positions 0..visible-1); the last T of them are
// the query tokens (causal). hole > 0 masks `hole` cells in the middle of the sequence for every row
// (another sequence's cells). window > 0: a key at position p is visible to the query at position q
// only if q - window < p <= q. mla = 1: V is the first DV channels of the K cache (Hkv must be 1).
// gate = 1: the output is multiplied by sigmoid of a gate view, as in Qwen3.5-style gated attention.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

int main(int argc, char ** argv) {
    if (argc < 8) {
        std::fprintf(stderr, "usage: %s D DV Hq Hkv T cells visible [shift] [hole] [window] [sinks] [mla] [seed]\n", argv[0]);
        return 2;
    }
    const int64_t D = std::atoll(argv[1]), DV = std::atoll(argv[2]), Hq = std::atoll(argv[3]), Hkv = std::atoll(argv[4]);
    const int64_t T = std::atoll(argv[5]), cells = std::atoll(argv[6]), visible = std::atoll(argv[7]);
    const int64_t shift  = argc > 8 ? std::atoll(argv[8]) : 0;
    const int64_t hole   = argc > 9 ? std::atoll(argv[9]) : 0;
    const int64_t window = argc > 10 ? std::atoll(argv[10]) : 0;
    const bool    sinks  = argc > 11 && std::atoi(argv[11]) != 0;
    const bool    mla    = argc > 12 && std::atoi(argv[12]) != 0;
    const int     seed   = argc > 13 ? std::atoi(argv[13]) : 1;
    const bool    gate   = argc > 14 && std::atoi(argv[14]) != 0;
    if (shift + visible > cells || T > visible || hole >= visible - T || (mla && (Hkv != 1 || DV > D))) {
        std::fprintf(stderr, "bad case\n");
        return 2;
    }
    const int64_t cap   = cells + 64;  // cells beyond the view, as in a larger cache
    const int64_t krow  = D * Hkv;
    const int64_t vrow  = mla ? 0 : DV * Hkv;
    const int64_t hole0 = shift + (visible - T - hole) / 2;  // hole cells [hole0, hole0 + hole), before the queries

    // cell -> position (-1: not part of the sequence)
    std::vector<int64_t> pos(cap, -1);
    for (int64_t c = shift, p = 0; c < shift + visible; ++c) {
        if (c >= hole0 && c < hole0 + hole) {
            continue;
        }
        pos[c] = p++;
    }
    const int64_t n_pos = visible - hole;
    std::vector<ggml_fp16_t> mask(cells * T);
    std::vector<bool>        live(cap, false);  // visible to some query row
    for (int64_t r = 0; r < T; ++r) {
        const int64_t qp = n_pos - T + r;
        for (int64_t c = 0; c < cells; ++c) {
            const bool vis = pos[c] >= 0 && pos[c] <= qp && (window == 0 || pos[c] > qp - window);
            mask[r * cells + c] = ggml_fp32_to_fp16(vis ? 0.0f : -INFINITY);
            if (vis) {
                live[c] = true;
            }
        }
    }

    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float>              q(D * Hq * T), sk(Hq);
    for (float & x : q) x = 2.0f * nd(rng);
    for (float & x : sk) x = 2.0f * nd(rng);
    std::vector<float> gw(2 * DV * Hq * T);
    for (float & x : gw) x = nd(rng);
    std::vector<ggml_fp16_t> k(krow * cap), v(vrow * cap);
    for (auto & x : k) x = ggml_fp32_to_fp16(nd(rng));
    for (auto & x : v) x = ggml_fp32_to_fp16(nd(rng));
    // fill: 0 = zero every non-live cell, else random stale values (seeded)
    auto variant = [&](int fill, std::vector<ggml_fp16_t> & k2, std::vector<ggml_fp16_t> & v2) {
        k2 = k;
        v2 = v;
        std::mt19937                    rs(1000 * fill + seed);
        std::normal_distribution<float> ns(0.0f, 3.0f);
        for (int64_t c = 0; c < cap; ++c) {
            if (live[c]) {
                continue;
            }
            for (int64_t i = 0; i < krow; ++i) k2[c * krow + i] = ggml_fp32_to_fp16(fill == 0 ? 0.0f : ns(rs));
            for (int64_t i = 0; i < vrow; ++i) v2[c * vrow + i] = ggml_fp32_to_fp16(fill == 0 ? 0.0f : ns(rs));
        }
    };

    ggml_backend_load_all();
    struct Built {
        ggml_context * ctx; ggml_cgraph * gf; ggml_tensor *tq, *tk, *tv, *tm, *ts, *tg, *out; ggml_backend_buffer_t buf;
    };
    auto build = [&](ggml_backend_t be) {
        Built            b{};
        ggml_init_params ip = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
        b.ctx               = ggml_init(ip);
        b.tq                = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F32, D, Hq, T);
        b.tk                = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F16, D, Hkv, cap);
        b.tv                = mla ? nullptr : ggml_new_tensor_3d(b.ctx, GGML_TYPE_F16, DV, Hkv, cap);
        b.tm                = ggml_new_tensor_2d(b.ctx, GGML_TYPE_F16, cells, T);
        ggml_tensor * kv    = ggml_view_3d(b.ctx, b.tk, D, cells, Hkv, b.tk->nb[2], b.tk->nb[1], 0);
        ggml_tensor * vv    = mla ? ggml_view_3d(b.ctx, b.tk, DV, cells, Hkv, b.tk->nb[2], b.tk->nb[1], 0)
                                  : ggml_view_3d(b.ctx, b.tv, DV, cells, Hkv, b.tv->nb[2], b.tv->nb[1], 0);
        ggml_tensor * qp    = ggml_permute(b.ctx, b.tq, 0, 2, 1, 3);
        ggml_tensor * fa    = ggml_flash_attn_ext(b.ctx, qp, kv, vv, b.tm, 1.0f / std::sqrt((float) D), 0.0f, 0.0f);
        ggml_flash_attn_ext_set_prec(fa, GGML_PREC_F32);
        if (sinks) {
            b.ts = ggml_new_tensor_1d(b.ctx, GGML_TYPE_F32, Hq);
            ggml_flash_attn_ext_add_sinks(fa, b.ts);
        }
        b.out = ggml_reshape_2d(b.ctx, fa, DV * Hq, T);
        if (gate) {
            b.tg              = ggml_new_tensor_3d(b.ctx, GGML_TYPE_F32, 2 * DV, Hq, T);
            ggml_tensor * gv  = ggml_view_3d(b.ctx, b.tg, DV, Hq, T, b.tg->nb[1], b.tg->nb[2], DV * sizeof(float));
            ggml_tensor * sig = ggml_sigmoid(b.ctx, ggml_cont_2d(b.ctx, gv, DV * Hq, T));
            b.out             = ggml_mul(b.ctx, b.out, sig);
        }
        b.gf  = ggml_new_graph(b.ctx);
        ggml_build_forward_expand(b.gf, b.out);
        b.buf = ggml_backend_alloc_ctx_tensors(b.ctx, be);
        if (b.buf == nullptr) {
            std::fprintf(stderr, "alloc failed\n");
            std::exit(1);
        }
        return b;
    };
    auto run = [&](ggml_backend_t be, Built & b, const std::vector<ggml_fp16_t> & k2, const std::vector<ggml_fp16_t> & v2) {
        ggml_backend_tensor_set(b.tq, q.data(), 0, ggml_nbytes(b.tq));
        ggml_backend_tensor_set(b.tk, k2.data(), 0, ggml_nbytes(b.tk));
        if (b.tv) ggml_backend_tensor_set(b.tv, v2.data(), 0, ggml_nbytes(b.tv));
        ggml_backend_tensor_set(b.tm, mask.data(), 0, ggml_nbytes(b.tm));
        if (b.ts) ggml_backend_tensor_set(b.ts, sk.data(), 0, ggml_nbytes(b.ts));
        if (b.tg) ggml_backend_tensor_set(b.tg, gw.data(), 0, ggml_nbytes(b.tg));
        if (ggml_backend_graph_compute(be, b.gf) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "compute failed\n");
            std::exit(1);
        }
        std::vector<float> o(ggml_nelements(b.out));
        ggml_backend_tensor_get(b.out, o.data(), 0, o.size() * 4);
        return o;
    };

    ggml_backend_t hrx = ggml_backend_init_by_name("HRX0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (hrx == nullptr || cpu == nullptr) {
        std::fprintf(stderr, "no HRX0 or CPU backend\n");
        return 1;
    }
    Built                    bh = build(hrx);
    std::vector<ggml_fp16_t> kz, vz, ka, va, kb, vb;
    variant(0, kz, vz);
    variant(1, ka, va);
    variant(2, kb, vb);
    const std::vector<float> oz  = run(hrx, bh, kz, vz);
    const std::vector<float> oa  = run(hrx, bh, ka, va);
    const std::vector<float> ob  = run(hrx, bh, kb, vb);
    const std::vector<float> oa2 = run(hrx, bh, ka, va);
    const std::vector<float> oz2 = run(hrx, bh, kz, vz);
    auto diff = [](const std::vector<float> & a, const std::vector<float> & b, double & md) {
        int n = 0;
        for (size_t i = 0; i < a.size(); ++i) {
            if (std::memcmp(&a[i], &b[i], 4) != 0) {
                ++n;
                md = std::fmax(md, std::fabs((double) a[i] - b[i]));
            }
        }
        return n;
    };
    double    md = 0.0;
    const int da = diff(oz, oa, md), db = diff(oz, ob, md), rep = diff(oa, oa2, md) + diff(oz, oz2, md);
    Built     bc = build(cpu);
    const std::vector<float> oc = run(cpu, bc, kz, vz);
    double e = 0, r = 0;
    for (size_t i = 0; i < oc.size(); ++i) {
        e += ((double) oz[i] - oc[i]) * ((double) oz[i] - oc[i]);
        r += (double) oc[i] * oc[i];
    }
    const bool nan = !std::isfinite(e);
    const bool ok  = da == 0 && db == 0 && rep == 0 && !nan && e / r < 5e-4;
    std::printf("%s D=%lld/%lld Hq=%lld Hkv=%lld T=%lld cells=%lld visible=%lld shift=%lld hole=%lld window=%lld sinks=%d mla=%d gate=%d: "
                "stale-vs-zero differing elements %d+%d of %zu (max |d| %.3g), repeats differing %d, nmse vs CPU %.3g\n",
                ok ? "ok  " : "FAIL", (long long) D, (long long) DV, (long long) Hq, (long long) Hkv, (long long) T,
                (long long) cells, (long long) visible, (long long) shift, (long long) hole, (long long) window, (int) sinks,
                (int) mla, (int) gate, da, db, oz.size(), md, rep, e / r);
    ggml_backend_buffer_free(bh.buf);
    ggml_backend_buffer_free(bc.buf);
    ggml_free(bh.ctx);
    ggml_free(bc.ctx);
    ggml_backend_free(hrx);
    ggml_backend_free(cpu);
    return ok ? 0 : 1;
}
