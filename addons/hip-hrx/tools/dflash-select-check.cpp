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

// dflash-select-check: known-answer and CPU-equality checks of the DFlash2 selector ops on HRX0
// (dispatch-hip-dflash-select.cpp): TOP_K (ties, -inf, chunk edges, k 1..16), FILL, I32 CONT/CPY (strided,
// I32 -> F32) and the one-wide batched GET_ROWS, each run `reps` times on HRX0 (outputs must repeat byte for
// byte) and once on the CPU backend. Usage: ggml-hrx-dflash-select-check [reps]. Exit 0 = every case PASS.

#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cpu.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

namespace {

struct Inputs {
    std::vector<std::vector<uint8_t>> data;  // one per input tensor, in creation order
};

// builds the graph in ctx: fills `ins` with the input tensors (in order) and returns the output
using Builder = std::function<ggml_tensor *(ggml_context *, std::vector<ggml_tensor *> &)>;

bool run(ggml_backend_t backend, const Builder & build, const Inputs & in, std::vector<uint8_t> & out_bytes,
         bool & supported) {
    ggml_init_params params = { 64 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx    = ggml_init(params);
    std::vector<ggml_tensor *> ins;
    ggml_tensor *    out = build(ctx, ins);
    // a graph result, as in a model graph: without the flag ggml-hrx keeps a ggml_cast result (its own src[1])
    // in a transient and the read below sees its uninitialized buffer
    ggml_set_output(out);
    supported            = ggml_backend_supports_op(backend, out);
    if (!supported) {
        ggml_free(ctx);
        return true;
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    for (size_t i = 0; i < ins.size(); ++i) {
        if (i < in.data.size() && !in.data[i].empty()) {
            ggml_backend_tensor_set(ins[i], in.data[i].data(), 0, in.data[i].size());
        }
    }
    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    out_bytes.resize(ggml_nbytes(out));
    ggml_backend_tensor_get(out, out_bytes.data(), 0, out_bytes.size());
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return st == GGML_STATUS_SUCCESS;
}

template <typename T> std::vector<uint8_t> bytes_of(const std::vector<T> & v) {
    std::vector<uint8_t> b(v.size() * sizeof(T));
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

// the reference order of the HRX TOP_K: value descending, ties to the lower index, then entries 0 and 1 swapped
std::vector<int32_t> topk_ref(const std::vector<float> & x, int64_t ne0, int64_t rows, int k) {
    std::vector<int32_t> out;
    std::vector<int32_t> idx(ne0);
    for (int64_t r = 0; r < rows; ++r) {
        const float * row = x.data() + r * ne0;
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [row](int32_t a, int32_t b) {
            return row[a] > row[b] || (row[a] == row[b] && a < b);
        });
        if (k > 1) {
            std::swap(idx[0], idx[1]);
        }
        out.insert(out.end(), idx.begin(), idx.begin() + k);
    }
    return out;
}

int g_fail = 0, g_pass = 0;

void report(const std::string & name, bool ok, const std::string & detail = "") {
    std::printf("%-58s %s %s\n", name.c_str(), ok ? "PASS" : "FAIL", detail.c_str());
    (ok ? g_pass : g_fail)++;
}

// HRX run `reps` times (byte-identical repeats), CPU once; optional expected bytes; cpu_equal: HRX == CPU bytes
void check(const std::string & name, ggml_backend_t hrx, ggml_backend_t cpu, int reps, const Builder & build,
           const Inputs & in, const std::vector<uint8_t> * expected, bool cpu_equal,
           const std::function<bool(const std::vector<uint8_t> &, const std::vector<uint8_t> &)> & cpu_cmp = nullptr) {
    if (const char * only = std::getenv("DSEL_ONLY"); only != nullptr && name.find(only) == std::string::npos) {
        return;
    }
    std::vector<uint8_t> first, cur, ref;
    bool                 supported = false;
    for (int r = 0; r < reps; ++r) {
        if (!run(hrx, build, in, cur, supported)) {
            report(name, false, "HRX compute failed");
            return;
        }
        if (!supported) {
            report(name, false, "not supported on HRX0");
            return;
        }
        if (r == 0) {
            first = cur;
        } else if (cur != first) {
            report(name, false, "repeat " + std::to_string(r) + " differs");
            return;
        }
    }
    if (expected != nullptr && first != *expected) {
        size_t i = 0;
        while (i < first.size() && first[i] == (*expected)[i]) ++i;
        report(name, false, "known answer differs at byte " + std::to_string(i));
        return;
    }
    if (cpu_equal || cpu_cmp) {
        bool cs = false;
        if (!run(cpu, build, in, ref, cs) || !cs) {
            report(name, false, "CPU run failed");
            return;
        }
        if (cpu_equal && first != ref) {
            if (std::getenv("DSEL_DUMP")) {
                const uint32_t * h = reinterpret_cast<const uint32_t *>(first.data());
                const uint32_t * c = reinterpret_cast<const uint32_t *>(ref.data());
                for (size_t i = 0; i < std::min<size_t>(16, first.size() / 4); ++i) {
                    float hf, cf;
                    std::memcpy(&hf, &h[i], 4);
                    std::memcpy(&cf, &c[i], 4);
                    std::printf("  [%zu] hrx %08x (%g / %d)  cpu %08x (%g / %d)\n", i, h[i], hf, (int32_t) h[i], c[i], cf, (int32_t) c[i]);
                }
            }
            report(name, false, "differs from CPU");
            return;
        }
        if (cpu_cmp && !cpu_cmp(first, ref)) {
            report(name, false, "CPU comparison failed");
            return;
        }
    }
    report(name, true, "x" + std::to_string(reps) + (expected ? " known-answer" : "") + (cpu_equal ? " ==CPU" : "") +
                           (cpu_cmp ? " CPU-values" : ""));
}

}  // namespace

int main(int argc, char ** argv) {
    const int reps = argc > 1 ? std::atoi(argv[1]) : 3;
    ggml_backend_load_all();
    ggml_backend_dev_t hrx_dev = ggml_backend_dev_by_name("HRX0");
    if (hrx_dev == nullptr) {
        std::fprintf(stderr, "no HRX0 device\n");
        return 2;
    }
    ggml_backend_t hrx = ggml_backend_dev_init(hrx_dev, nullptr);
    ggml_backend_t cpu = ggml_backend_cpu_init();
    std::mt19937   rng(1234);
    const float    ninf = -std::numeric_limits<float>::infinity();

    // ---- TOP_K
    auto topk_case = [&](const std::string & name, int64_t ne0, int64_t rows, int k, const std::vector<float> & x,
                         bool known, bool cpu_equal) {
        Builder b = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, ne0, rows);
            ins.push_back(a);
            return ggml_top_k(ctx, a, k);
        };
        Inputs in{ { bytes_of(x) } };
        const std::vector<uint8_t> expected = bytes_of(topk_ref(x, ne0, rows, k));
        // with ties the CPU may pick other indices: compare the picked values as a sorted multiset
        auto values = [=](const std::vector<uint8_t> & h, const std::vector<uint8_t> & c) {
            const int32_t * hi = reinterpret_cast<const int32_t *>(h.data());
            const int32_t * ci = reinterpret_cast<const int32_t *>(c.data());
            for (int64_t r = 0; r < rows; ++r) {
                std::vector<float> hv, cv;
                for (int j = 0; j < k; ++j) {
                    hv.push_back(x[r * ne0 + hi[r * k + j]]);
                    cv.push_back(x[r * ne0 + ci[r * k + j]]);
                }
                std::sort(hv.begin(), hv.end());
                std::sort(cv.begin(), cv.end());
                if (std::memcmp(hv.data(), cv.data(), hv.size() * sizeof(float)) != 0) {
                    return false;
                }
            }
            return true;
        };
        check(name, hrx, cpu, reps, b, in, known ? &expected : nullptr, cpu_equal,
              cpu_equal ? std::function<bool(const std::vector<uint8_t> &, const std::vector<uint8_t> &)>() : values);
    };
    std::normal_distribution<float> nd(0.0f, 4.0f);
    const int64_t V = 248320;
    {
        std::vector<float> x(V * 8);
        for (auto & v : x) v = nd(rng);
        topk_case("TOP_K [248320,8] k=7 random (DFlash2 shape)", V, 8, 7, x, true, true);
        topk_case("TOP_K [248320,8] k=1 random", V, 8, 1, x, true, true);
        topk_case("TOP_K [248320,8] k=16 random (DFlash2 selector_top_k)", V, 8, 16, x, true, true);
        topk_case("TOP_K [248320,2] k=16 random (2-token drafter graph)", V, 2, 16, std::vector<float>(x.begin(), x.begin() + 2 * V), true, true);
        topk_case("TOP_K [248320,8] k=8 random", V, 8, 8, x, true, true);
    }
    for (int k : { 1, 2, 3, 7, 9, 16 }) {
        for (int64_t ne0 : { 16, 100, 4096, 4097, 8192, 65537 }) {
            if (ne0 < k) continue;
            std::vector<float> x(ne0 * 5);
            for (auto & v : x) v = nd(rng);
            topk_case("TOP_K [" + std::to_string(ne0) + ",5] k=" + std::to_string(k) + " random", ne0, 5, k, x, true, true);
        }
    }
    {
        // ties: all equal rows (0, -inf, 1), small integer values (many ties), and -inf everywhere but 7 positions
        // at the chunk edges
        std::vector<float> x(V * 6, 0.0f);
        for (int64_t c = 0; c < V; ++c) x[1 * V + c] = ninf;
        for (int64_t c = 0; c < V; ++c) x[2 * V + c] = 1.0f;
        std::uniform_int_distribution<int> small(0, 3);
        for (int64_t c = 0; c < V; ++c) x[3 * V + c] = static_cast<float>(small(rng));
        const int64_t pos[7] = { 248319, 0, 4095, 4096, 8191, 123456, 248318 };
        for (int64_t c = 0; c < V; ++c) x[4 * V + c] = ninf;
        for (int j = 0; j < 7; ++j) x[4 * V + pos[j]] = static_cast<float>(7 - j);  // 248319 is the largest
        for (int64_t c = 0; c < V; ++c) x[5 * V + c] = (c % 3 == 0) ? ninf : -1.0e30f;
        topk_case("TOP_K [248320,6] k=7 ties / -inf / chunk edges", V, 6, 7, x, true, false);
        topk_case("TOP_K [248320,6] k=16 ties / -inf / chunk edges", V, 6, 16, x, true, false);
        // the -inf row with 7 finite values: the answer is fixed whatever the tie rule
        std::vector<int32_t> fixed = { 0, 248319, 4095, 4096, 8191, 123456, 248318 };
        std::vector<float>   row(x.begin() + 4 * V, x.begin() + 5 * V);
        Builder b = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, 1);
            ins.push_back(a);
            return ggml_top_k(ctx, a, 7);
        };
        std::vector<uint8_t> exp = bytes_of(fixed);
        check("TOP_K [248320,1] k=7 -inf + 7 finite (fixed answer)", hrx, cpu, reps, b, Inputs{ { bytes_of(row) } }, &exp, true);
    }
    {
        // strided rows: TOP_K of a [V, 4] view with a padded row stride
        const int64_t      pitch = V + 64;
        std::vector<float> x(pitch * 4);
        for (auto & v : x) v = nd(rng);
        Builder b = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * a = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, pitch, 4);
            ins.push_back(a);
            return ggml_top_k(ctx, ggml_view_2d(ctx, a, V, 4, a->nb[1], 0), 7);
        };
        check("TOP_K view [248320,4] row pitch 248384 k=7", hrx, cpu, reps, b, Inputs{ { bytes_of(x) } }, nullptr, true);
    }

    // ---- FILL
    for (float c : { 0.0f, 1.5f, -3.25f }) {
        Builder b = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * a = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 5120, 1, 1);
            ins.push_back(a);
            return ggml_fill(ctx, a, c);
        };
        std::vector<float> e(5120, c);
        std::vector<uint8_t> exp = bytes_of(e);
        check("FILL f32 [5120,1,1] c=" + std::to_string(c), hrx, cpu, reps, b, Inputs{ { std::vector<uint8_t>(5120 * 4, 0xAB) } }, &exp, true);
    }

    // ---- I32 CONT / CPY (the selector's candidate views) and GET_ROWS
    {
        const int k = 7, T = 8, nb = 1, tpb = 8;
        std::vector<int32_t> cand(k * T);
        std::uniform_int_distribution<int32_t> tok(0, 248319);
        for (auto & v : cand) v = tok(rng);
        // cand_run = cont(view_3d(cand_blk, k, n_pos, n_blocks, nb1, nb2, beg * nb1)), beg 2, n_pos 6
        for (int beg_pos : { 1, 2 }) {
            const int n_pos = beg_pos == 1 ? 1 : 6;
            Builder b = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
                ins.push_back(c);
                ggml_tensor * blk = ggml_reshape_3d(ctx, c, k, tpb, nb);
                return ggml_cont(ctx, ggml_view_3d(ctx, blk, k, n_pos, nb, blk->nb[1], blk->nb[2], beg_pos * blk->nb[1]));
            };
            std::vector<int32_t> e(cand.begin() + beg_pos * k, cand.begin() + (beg_pos + n_pos) * k);
            std::vector<uint8_t> exp = bytes_of(e);
            check("CONT i32 view [7," + std::to_string(n_pos) + ",1] at pos " + std::to_string(beg_pos), hrx, cpu, reps, b,
                  Inputs{ { bytes_of(cand) } }, &exp, true);
            Builder bc = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
                ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
                ins.push_back(c);
                ggml_tensor * blk = ggml_reshape_3d(ctx, c, k, tpb, nb);
                ggml_tensor * run = ggml_cont(ctx, ggml_view_3d(ctx, blk, k, n_pos, nb, blk->nb[1], blk->nb[2], beg_pos * blk->nb[1]));
                return ggml_cast(ctx, run, GGML_TYPE_F32);
            };
            std::vector<float> ef(e.begin(), e.end());
            std::vector<uint8_t> expf = bytes_of(ef);
            check("CPY i32->f32 [7," + std::to_string(n_pos) + ",1] at pos " + std::to_string(beg_pos), hrx, cpu, reps, bc,
                  Inputs{ { bytes_of(cand) } }, &expf, true);
        }
        // a transposed (non-unit column stride) I32 source, and an I32 -> F32 cast of it
        Builder bt = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
            ins.push_back(c);
            return ggml_cast(ctx, ggml_transpose(ctx, c), GGML_TYPE_F32);
        };
        check("CPY i32->f32 transposed [8,7]", hrx, cpu, reps, bt, Inputs{ { bytes_of(cand) } }, nullptr, true);
        Builder bti = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * c = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
            ins.push_back(c);
            return ggml_cpy(ctx, ggml_transpose(ctx, c), ggml_new_tensor_2d(ctx, GGML_TYPE_I32, T, k));
        };
        check("CPY i32->i32 transposed [8,7]", hrx, cpu, reps, bti, Inputs{ { bytes_of(cand) } }, nullptr, true);
        // anchor ids: cont_1d(view_2d(tokens, 1, n_blocks, tpb * 4, 0)) with 2 blocks
        Builder ba = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * t = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 16);
            ins.push_back(t);
            return ggml_cont_1d(ctx, ggml_view_2d(ctx, t, 1, 2, 8 * t->nb[0], 0), 2);
        };
        std::vector<int32_t> toks(16);
        for (auto & v : toks) v = tok(rng);
        std::vector<int32_t> ea = { toks[0], toks[8] };
        std::vector<uint8_t> expa = bytes_of(ea);
        check("CONT i32 strided anchors [1,2] -> [2]", hrx, cpu, reps, ba, Inputs{ { bytes_of(toks) } }, &expa, true);

        // GET_ROWS of the logits as one-wide rows: [1, V, T] by [k, T]
        std::vector<float> logits(V * T);
        for (auto & v : logits) v = nd(rng);
        Builder bg = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * l  = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
            ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, k, T);
            ins.push_back(l);
            ins.push_back(id);
            return ggml_get_rows(ctx, ggml_reshape_3d(ctx, l, 1, V, T), id);
        };
        std::vector<float> eg(k * T);
        for (int t = 0; t < T; ++t)
            for (int j = 0; j < k; ++j) eg[t * k + j] = logits[t * V + cand[t * k + j]];
        std::vector<uint8_t> expg = bytes_of(eg);
        check("GET_ROWS f32 [1,248320,8] by i32 [7,8]", hrx, cpu, reps, bg, Inputs{ { bytes_of(logits), bytes_of(cand) } }, &expg, true);
        // the same gather on TOP_K's own output (the selector's chain)
        Builder bgt = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * l = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, V, T);
            ins.push_back(l);
            ggml_tensor * c = ggml_top_k(ctx, l, k);
            return ggml_get_rows(ctx, ggml_reshape_3d(ctx, l, 1, V, T), c);
        };
        check("TOP_K -> GET_ROWS chain [248320,8] k=7", hrx, cpu, reps, bgt, Inputs{ { bytes_of(logits) } }, nullptr, true);
        // wider rows, I32 rows
        std::vector<int32_t> src(64 * 10 * 3);
        for (auto & v : src) v = tok(rng);
        std::uniform_int_distribution<int32_t> ri(0, 9);
        std::vector<int32_t> ids(5 * 3);
        for (auto & v : ids) v = ri(rng);
        Builder bi = [=](ggml_context * ctx, std::vector<ggml_tensor *> & ins) {
            ggml_tensor * s  = ggml_new_tensor_3d(ctx, GGML_TYPE_I32, 64, 10, 3);
            ggml_tensor * id = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, 5, 3);
            ins.push_back(s);
            ins.push_back(id);
            return ggml_get_rows(ctx, s, id);
        };
        check("GET_ROWS i32 [64,10,3] by [5,3]", hrx, cpu, reps, bi, Inputs{ { bytes_of(src), bytes_of(ids) } }, nullptr, true);
    }

    std::printf("dflash-select-check: %d PASS, %d FAIL\n", g_pass, g_fail);
    ggml_backend_free(hrx);
    ggml_backend_free(cpu);
    return g_fail == 0 ? 0 : 1;
}
