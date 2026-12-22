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

// HIP add-on batch invariance (twin of fork tests/test-hrx-batch-invariance.cpp): a token
// decoded in a batch of T rows must be bit-identical to the same token decoded alone (T=1)
// through the add-on's token-count pairs on Qwen4:
//   hip.gemv_small / hip.gemv_small_tokens   (MUL_MAT, F32/F16/BF16/Q8_0, with/without ADD;
//                                             Flash-Next matcher requires graph_has_hyperconnections)
//   hip.moe_decode.* / hip.moe_tokens.*      (MUL_MAT_ID mmid and fused gate/up+SwiGLU)
//   hip.fa_decode_d256.gate                  (head 256, G=8, n_kv 64 / 592 / 1536)
//   COMBINE                                  MUL_MAT_ID + MUL + per-route view/ADD chain
//                                            (hip.moe_weighted_sum), Qwen4 ffn 512 / hidden 2048 shapes
//
// Every row must be EXACT (ndiff == 0, no non-finite); exits non-zero otherwise.
// Run with GGML_HRX_LOG_DISPATCH=1 to see the add-on registration names that fired.
//
// Coverage:
//   GEMV_SMALL  F32/F16/BF16 K=2048 N=256 and Q8_0 K=320 N=512; plain and +residual ADD
//   MUL_MAT_ID  Q4_K/Q5_K/Q6_K/Q8_0, E=16, top-8, K=2048/N=512 and K=512/N=2048; mmid and swiglu
//   COMBINE     same types/shapes; MUL + view/ADD chain (hip.moe_weighted_sum)
//   FA_GATE     F16 KV, DK=256, Hq=16/Hkv=2 (G=8), n_kv=64, 592, 1536
//   T           1 column-by-column reference vs batched T in {2,3,4,5,6,7,8}

#include "ggml.h"
#include "ggml-backend.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>

namespace {

constexpr int kMaxT = 8;
constexpr int kTList[] = { 2, 3, 4, 5, 6, 7, 8 };

struct Diff {
    double max_abs   = 0.0;
    double max_rel   = 0.0;
    size_t ndiff     = 0;
    size_t nonfinite = 0;
};

void merge_diff(Diff & all, const Diff & d) {
    all.max_abs = std::max(all.max_abs, d.max_abs);
    all.max_rel = std::max(all.max_rel, d.max_rel);
    all.ndiff += d.ndiff;
    all.nonfinite += d.nonfinite;
}

Diff compare(const std::vector<float> & got, const std::vector<float> & ref) {
    Diff d;
    if (got.size() != ref.size()) {
        d.ndiff = std::max(got.size(), ref.size());
        d.nonfinite = 1;
        d.max_abs = INFINITY;
        d.max_rel = INFINITY;
        return d;
    }
    for (size_t i = 0; i < got.size(); ++i) {
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        if (!std::isfinite(g) || !std::isfinite(r)) {
            ++d.nonfinite;
            ++d.ndiff;
            d.max_abs = INFINITY;
            d.max_rel = INFINITY;
            continue;
        }
        const double a = std::fabs(g - r);
        if (std::memcmp(&got[i], &ref[i], sizeof(float)) != 0) {
            ++d.ndiff;
        }
        d.max_abs = std::max(d.max_abs, a);
        d.max_rel = std::max(d.max_rel, a / std::max(std::fabs(r), 1e-6));
    }
    return d;
}

int record_row(const char * op, const char * type, const char * shape, int T, const Diff & d) {
    const bool exact = d.ndiff == 0 && d.nonfinite == 0 && d.max_abs == 0.0;
    std::printf("%-14s %-6s %-30s %3d %12.6g %12.6g %8zu %4zu  %s\n", op, type, shape, T, d.max_abs, d.max_rel,
                d.ndiff, d.nonfinite, exact ? "EXACT" : (d.nonfinite ? "NON-FINITE" : "FAIL"));
    return exact ? 0 : 1;
}

void print_failed(const char * op, const char * type, const char * shape, int T, const char * why) {
    std::printf("%-14s %-6s %-30s %3d %12s %12s %8s %4s  %s\n", op, type, shape, T, "-", "-", "-", "-", why);
}

std::vector<uint8_t> quantize_weights(ggml_type type, const std::vector<float> & w, int64_t K, int64_t rows) {
    if (type == GGML_TYPE_F32) {
        std::vector<uint8_t> out(w.size() * sizeof(float));
        std::memcpy(out.data(), w.data(), out.size());
        return out;
    }
    if (type == GGML_TYPE_F16) {
        std::vector<uint8_t> out(static_cast<size_t>(rows * K) * sizeof(ggml_fp16_t));
        ggml_fp16_t * f16 = reinterpret_cast<ggml_fp16_t *>(out.data());
        for (size_t i = 0; i < w.size(); ++i) f16[i] = ggml_fp32_to_fp16(w[i]);
        return out;
    }
    if (type == GGML_TYPE_BF16) {
        std::vector<uint8_t> out(static_cast<size_t>(rows * K) * sizeof(ggml_bf16_t));
        ggml_bf16_t * bf = reinterpret_cast<ggml_bf16_t *>(out.data());
        for (size_t i = 0; i < w.size(); ++i) bf[i] = ggml_fp32_to_bf16(w[i]);
        return out;
    }
    std::vector<uint8_t> out(static_cast<size_t>(ggml_row_size(type, K) * rows));
    ggml_quantize_chunk(type, w.data(), out.data(), 0, rows, K, nullptr);
    return out;
}

int64_t K_for(ggml_type t, int variant) {
    if (t == GGML_TYPE_Q8_0) return 320;
    if (t == GGML_TYPE_Q4_K || t == GGML_TYPE_Q5_K || t == GGML_TYPE_Q6_K) return 2048;
    return variant == 0 ? 2048 : 320;
}
int64_t N_for(ggml_type t, int variant) {
    if (t == GGML_TYPE_Q8_0) return 512;
    return variant == 0 ? 256 : 512;
}

// ------------------------------ GEMV_SMALL (MUL_MAT [K,N] x [K,T], optional + residual ADD) --------------
struct GemvRun {
    ggml_backend_buffer_t buf = nullptr;
    ggml_context * ctx = nullptr;
    ggml_cgraph * gf = nullptr;
    ggml_tensor * w = nullptr, * x = nullptr, * r = nullptr, * out = nullptr, * hcx = nullptr, * hcg = nullptr, * hc = nullptr;
};

int test_gemv_small(ggml_backend_t backend) {
    const ggml_type types[] = { GGML_TYPE_F32, GGML_TYPE_F16, GGML_TYPE_BF16, GGML_TYPE_Q8_0 };
    int failures = 0;
    uint32_t seed = 11;
    for (int variant = 0; variant < 2; ++variant) {  // 0: K=2048/N=256 (or Q8_0 K=320/N=512); 1: K=320/N=512
        for (ggml_type type : types) {
            if (variant == 1 && type != GGML_TYPE_F32 && type != GGML_TYPE_F16 && type != GGML_TYPE_BF16) continue;
            const int64_t K = K_for(type, variant), N = N_for(type, variant);
            if (variant == 1 && type == GGML_TYPE_Q8_0) continue;
            std::mt19937 rng(seed++);
            std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
            std::vector<float> w(static_cast<size_t>(K * N));
            for (float & v : w) v = dist(rng);
            const std::vector<uint8_t> wq = quantize_weights(type, w, K, N);
            std::vector<float> x(static_cast<size_t>(K * kMaxT));
            for (float & v : x) v = dist(rng);
            std::vector<float> residual(static_cast<size_t>(N * kMaxT));
            for (float & v : residual) v = dist(rng);
            for (int with_add = 0; with_add < 2; ++with_add) {
                std::vector<std::vector<float>> refs(kMaxT);
                bool ok = true;
                for (int t = 0; t < kMaxT && ok; ++t) {
                    ggml_init_params ip = { 16 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                    ggml_context * ctx = ggml_init(ip);
                    ggml_tensor * tw = ggml_new_tensor_2d(ctx, type, K, N);
                    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 1);
                    ggml_tensor * tr = with_add ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, 1) : nullptr;
                    ggml_tensor * to = ggml_mul_mat(ctx, tw, tx);
                    if (with_add) to = ggml_add(ctx, to, tr);
                    ggml_tensor * hcx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, 1);
                    ggml_tensor * hcg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, 1);
                    ggml_tensor * hc  = ggml_dsv4_hc_pre_gated(ctx, hcx, hcg, 0.5f);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, to);
                    ggml_build_forward_expand(gf, hc);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    if (!buf) { ggml_free(ctx); ok = false; break; }
                    ggml_backend_tensor_set(tw, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(tx, x.data() + static_cast<size_t>(t * K), 0, K * sizeof(float));
                    if (with_add) ggml_backend_tensor_set(tr, residual.data() + static_cast<size_t>(t * N), 0, N * sizeof(float));
                    std::vector<float> zeros(256 * 2 * sizeof(float) / sizeof(float), 0.0f);
                    ggml_backend_tensor_set(hcx, zeros.data(), 0, zeros.size() * sizeof(float));
                    ggml_backend_tensor_set(hcg, zeros.data(), 0, zeros.size() * sizeof(float));
                    if (ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) { ggml_backend_buffer_free(buf); ggml_free(ctx); ok = false; break; }
                    refs[t].resize(static_cast<size_t>(N));
                    ggml_backend_tensor_get(to, refs[t].data(), 0, refs[t].size() * sizeof(float));
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
                char shape[64];
                std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld%s", (long long) K, (long long) N, with_add ? ",ADD" : "");
                for (int T : kTList) {
                    ggml_init_params ip = { 20 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
                    ggml_context * ctx = ggml_init(ip);
                    ggml_tensor * tw = ggml_new_tensor_2d(ctx, type, K, N);
                    ggml_tensor * tx = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, T);
                    ggml_tensor * tr = with_add ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, N, T) : nullptr;
                    ggml_tensor * to = ggml_mul_mat(ctx, tw, tx);
                    if (with_add) to = ggml_add(ctx, to, tr);
                    ggml_tensor * hcx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, T);
                    ggml_tensor * hcg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, T);
                    ggml_tensor * hc  = ggml_dsv4_hc_pre_gated(ctx, hcx, hcg, 0.5f);
                    ggml_cgraph * gf = ggml_new_graph(ctx);
                    ggml_build_forward_expand(gf, to);
                    ggml_build_forward_expand(gf, hc);
                    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    if (!buf) { print_failed("GEMV_SMALL", ggml_type_name(type), shape, T, "ALLOC_FAILED"); ++failures; ggml_free(ctx); continue; }
                    ggml_backend_tensor_set(tw, wq.data(), 0, wq.size());
                    ggml_backend_tensor_set(tx, x.data(), 0, static_cast<size_t>(K * T) * sizeof(float));
                    if (with_add) ggml_backend_tensor_set(tr, residual.data(), 0, static_cast<size_t>(N * T) * sizeof(float));
                    std::vector<float> zeros(256 * 2 * T, 0.0f);
                    ggml_backend_tensor_set(hcx, zeros.data(), 0, zeros.size() * sizeof(float));
                    ggml_backend_tensor_set(hcg, zeros.data(), 0, zeros.size() * sizeof(float));
                    if (!ok || ggml_backend_graph_compute(backend, gf) != GGML_STATUS_SUCCESS) {
                        print_failed("GEMV_SMALL", ggml_type_name(type), shape, T, ok ? "COMPUTE_FAILED" : "REF_FAILED");
                        ++failures;
                    } else {
                        std::vector<float> got(static_cast<size_t>(N * T));
                        ggml_backend_tensor_get(to, got.data(), 0, got.size() * sizeof(float));
                        Diff all;
                        for (int t = 0; t < T; ++t) {
                            std::vector<float> slice(got.begin() + static_cast<long>(t * N), got.begin() + static_cast<long>((t + 1) * N));
                            merge_diff(all, compare(slice, refs[t]));
                        }
                        failures += record_row("GEMV_SMALL", ggml_type_name(type), shape, T, all);
                    }
                    ggml_backend_buffer_free(buf);
                    ggml_free(ctx);
                }
            }
        }
    }
    return failures;
}

// ------------------------------ MUL_MAT_ID: mmid + fused swiglu --------------
struct MoeResult {
    bool ok = false;
    std::vector<float> out;
};

MoeResult run_moe(ggml_backend_t backend, ggml_type type, bool swiglu, int64_t K, int64_t N, int64_t NE, int64_t topk,
                  int T, const std::vector<uint8_t> & wq_gate, const std::vector<uint8_t> & wq_up,
                  const std::vector<float> & x, const std::vector<int32_t> & ids) {
    MoeResult res;
    ggml_init_params ip = { 20 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return res;
    ggml_tensor * wg = ggml_new_tensor_3d(ctx, type, K, N, NE);
    ggml_tensor * wu = swiglu ? ggml_new_tensor_3d(ctx, type, K, N, NE) : nullptr;
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, T);
    ggml_tensor * g = ggml_mul_mat_id(ctx, wg, b, ids_t);
    ggml_tensor * out = g;
    if (swiglu) {
        ggml_tensor * u = ggml_mul_mat_id(ctx, wu, b, ids_t);
        out = ggml_swiglu_split(ctx, g, u);
    }
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return res; }
    const size_t x_bytes = static_cast<size_t>(K * T) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(topk * T) * sizeof(int32_t);
    if (wq_gate.size() != ggml_nbytes(wg) || (swiglu && wq_up.size() != ggml_nbytes(wu)) ||
        x.size() * sizeof(float) < x_bytes || ids.size() * sizeof(int32_t) < ids_bytes) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    }
    ggml_backend_tensor_set(wg, wq_gate.data(), 0, wq_gate.size());
    if (swiglu) ggml_backend_tensor_set(wu, wq_up.data(), 0, wq_up.size());
    ggml_backend_tensor_set(b, x.data(), 0, x_bytes);
    ggml_backend_tensor_set(ids_t, ids.data(), 0, ids_bytes);
    res.ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (res.ok) {
        res.out.resize(static_cast<size_t>(ggml_nelements(out)));
        ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}


// ------------------------------ MUL_MAT_ID + weighted combine (hip.moe_weighted_sum) --------------
MoeResult run_moe_combine(ggml_backend_t backend, ggml_type type, int64_t K, int64_t N, int64_t NE, int64_t topk,
                          int T, const std::vector<uint8_t> & wq, const std::vector<float> & x,
                          const std::vector<int32_t> & ids, const std::vector<float> & rw) {
    MoeResult res;
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return res;
    ggml_tensor * wg = ggml_new_tensor_3d(ctx, type, K, N, NE);
    ggml_tensor * b = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, K, 1, T);
    ggml_tensor * ids_t = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, topk, T);
    ggml_tensor * w = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 1, topk, T);
    ggml_tensor * y = ggml_mul_mat_id(ctx, wg, b, ids_t);
    ggml_tensor * yw = ggml_mul(ctx, y, w);
    ggml_tensor * out = ggml_view_2d(ctx, yw, N, T, yw->nb[2], 0);
    for (int64_t r = 1; r < topk; ++r) {
        ggml_tensor * v = ggml_view_2d(ctx, yw, N, T, yw->nb[2], r * yw->nb[1]);
        out = ggml_add(ctx, out, v);
    }
    ggml_tensor * hcx = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, T);
    ggml_tensor * hcg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 256, 2, T);
    ggml_tensor * hc  = ggml_dsv4_hc_pre_gated(ctx, hcx, hcg, 0.5f);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_build_forward_expand(gf, hc);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return res; }
    const size_t x_bytes = static_cast<size_t>(K * T) * sizeof(float);
    const size_t ids_bytes = static_cast<size_t>(topk * T) * sizeof(int32_t);
    const size_t w_bytes = static_cast<size_t>(topk * T) * sizeof(float);
    if (wq.size() != ggml_nbytes(wg) || x.size() * sizeof(float) < x_bytes ||
        ids.size() * sizeof(int32_t) < ids_bytes || rw.size() * sizeof(float) < w_bytes) {
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return res;
    }
    ggml_backend_tensor_set(wg, wq.data(), 0, wq.size());
    ggml_backend_tensor_set(b, x.data(), 0, x_bytes);
    ggml_backend_tensor_set(ids_t, ids.data(), 0, ids_bytes);
    ggml_backend_tensor_set(w, rw.data(), 0, w_bytes);
    std::vector<float> zeros(256 * 2 * T, 0.0f);
    ggml_backend_tensor_set(hcx, zeros.data(), 0, zeros.size() * sizeof(float));
    ggml_backend_tensor_set(hcg, zeros.data(), 0, zeros.size() * sizeof(float));
    res.ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (res.ok) {
        res.out.resize(static_cast<size_t>(N * T));
        ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int test_combine(ggml_backend_t backend) {
    const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const int64_t shapes[2][2] = { { 2048, 512 }, { 512, 2048 } };  // Qwen4 exp: ffn 512, hidden 2048
    int failures = 0;
    uint32_t seed = 301;
    for (int sh = 0; sh < 2; ++sh)
    for (ggml_type type : types) {
        const int64_t K = shapes[sh][0], N = shapes[sh][1], NE = 16, TOPK = 8;
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> wf(static_cast<size_t>(K * N * NE));
        for (float & v : wf) v = dist(rng);
        const std::vector<uint8_t> wq = quantize_weights(type, wf, K, static_cast<int64_t>(N * NE));
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<int32_t> ids(static_cast<size_t>(TOPK * kMaxT));
        for (int64_t t = 0; t < kMaxT; ++t) {
            for (int64_t r = 0; r < TOPK; ++r) ids[t * TOPK + r] = static_cast<int32_t>((r * 5 + t * 3) % NE);
        }
        std::vector<float> rw(static_cast<size_t>(TOPK * kMaxT));
        for (float & v : rw) v = dist(rng);
        // T=1 reference for the last token column
        const int TR = kMaxT - 1;
        std::vector<float> x1(x.begin() + TR * K, x.begin() + (TR + 1) * K);
        std::vector<int32_t> id1(ids.begin() + TR * TOPK, ids.begin() + (TR + 1) * TOPK);
        std::vector<float> rw1(rw.begin() + TR * TOPK, rw.begin() + (TR + 1) * TOPK);
        MoeResult ref = run_moe_combine(backend, type, K, N, NE, TOPK, 1, wq, x1, id1, rw1);
        char shape[64];
        std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,E=%lld,top%lld,COMBINE", (long long) K, (long long) N, (long long) NE, (long long) TOPK);
        for (int T : kTList) {
            if (!ref.ok) { print_failed("COMBINE", ggml_type_name(type), shape, T, "REF_FAILED"); ++failures; continue; }
            // last column of the batch is the T=1 reference token; earlier columns are other tokens
            std::vector<float> xT(x.begin(), x.begin() + static_cast<long>(T * K));
            std::vector<int32_t> idsT(ids.begin(), ids.begin() + static_cast<long>(T * TOPK));
            std::vector<float> rwT(rw.begin(), rw.begin() + static_cast<long>(T * TOPK));
            std::copy(x1.begin(), x1.end(), xT.begin() + static_cast<long>((T - 1) * K));
            std::copy(id1.begin(), id1.end(), idsT.begin() + static_cast<long>((T - 1) * TOPK));
            std::copy(rw1.begin(), rw1.end(), rwT.begin() + static_cast<long>((T - 1) * TOPK));
            MoeResult got = run_moe_combine(backend, type, K, N, NE, TOPK, T, wq, xT, idsT, rwT);
            if (!got.ok) { print_failed("COMBINE", ggml_type_name(type), shape, T, "COMPUTE_FAILED"); ++failures; continue; }
            std::vector<float> slice(got.out.begin() + static_cast<long>((T - 1) * N),
                                     got.out.begin() + static_cast<long>(T * N));
            Diff all = compare(slice, ref.out);
            failures += record_row("COMBINE", ggml_type_name(type), shape, T, all);
        }
    }
    return failures;
}

int test_moe(ggml_backend_t backend) {
    const ggml_type types[] = { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0 };
    const int64_t shapes[2][2] = { { 2048, 512 }, { 512, 2048 } };  // Qwen4 exp: gate/up and down
    int failures = 0;
    uint32_t seed = 201;
    for (int sh = 0; sh < 2; ++sh)
    for (ggml_type type : types) {
        const int64_t K = shapes[sh][0], N = shapes[sh][1], NE = 16, TOPK = 8;
        std::mt19937 rng(seed++);
        std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
        std::vector<float> wg(static_cast<size_t>(K * N * NE)), wu(wg.size());
        for (float & v : wg) v = dist(rng);
        for (float & v : wu) v = dist(rng);
        const std::vector<uint8_t> wq_gate = quantize_weights(type, wg, K, N * NE);
        const std::vector<uint8_t> wq_up   = quantize_weights(type, wu, K, N * NE);
        std::vector<float> x(static_cast<size_t>(K * kMaxT));
        for (float & v : x) v = dist(rng);
        std::vector<int32_t> ids(static_cast<size_t>(TOPK * kMaxT));
        for (int t = 0; t < kMaxT; ++t) {
            for (int64_t r = 0; r < TOPK; ++r) ids[static_cast<size_t>(t * TOPK + r)] = static_cast<int32_t>((t * 3 + r * 2) % NE);
        }
        for (int sw = 0; sw < 2; ++sw) {
            std::vector<std::vector<float>> refs(kMaxT);
            bool ok = true;
            for (int t = 0; t < kMaxT && ok; ++t) {
                std::vector<float> xt(x.begin() + static_cast<long>(t * K), x.begin() + static_cast<long>((t + 1) * K));
                std::vector<int32_t> it(ids.begin() + static_cast<long>(t * TOPK), ids.begin() + static_cast<long>((t + 1) * TOPK));
                MoeResult rr = run_moe(backend, type, sw != 0, K, N, NE, TOPK, 1, wq_gate, wq_up, xt, it);
                if (!rr.ok) ok = false; else refs[t] = std::move(rr.out);
            }
            char shape[96];
            std::snprintf(shape, sizeof(shape), "K=%lld,N=%lld,E=%lld,top%lld%s", (long long) K, (long long) N,
                          (long long) NE, (long long) TOPK, sw ? ",SWIGLU" : ",MMID");
            for (int T : kTList) {
                MoeResult got = run_moe(backend, type, sw != 0, K, N, NE, TOPK, T, wq_gate, wq_up, x, ids);
                if (!ok || !got.ok) {
                    print_failed("MUL_MAT_ID", ggml_type_name(type), shape, T, got.ok ? "REF_FAILED" : "COMPUTE_FAILED");
                    ++failures;
                    continue;
                }
                const size_t per_tok = static_cast<size_t>(N * TOPK);
                if (got.out.size() != per_tok * static_cast<size_t>(T)) {
                    print_failed("MUL_MAT_ID", ggml_type_name(type), shape, T, "BAD_SHAPE");
                    ++failures;
                    continue;
                }
                Diff all;
                for (int t = 0; t < T; ++t) {
                    std::vector<float> slice(got.out.begin() + static_cast<long>(t * per_tok),
                                             got.out.begin() + static_cast<long>((t + 1) * per_tok));
                    merge_diff(all, compare(slice, refs[t]));
                }
                failures += record_row("MUL_MAT_ID", ggml_type_name(type), shape, T, all);
            }
        }
    }
    return failures;
}

// ------------------------------ FA_GATE (FLASH_ATTN_EXT -> reshape -> MUL by sigmoid(gate)) --------------
struct FaResult {
    bool ok = false;
    std::vector<float> out;
};

FaResult run_fa_gate(ggml_backend_t backend, int64_t n_kv, int T, int64_t token,
                     const std::vector<float> & q_tokens, const std::vector<ggml_fp16_t> & k, const std::vector<ggml_fp16_t> & v,
                     const std::vector<ggml_fp16_t> & mask_row, const std::vector<float> & gates) {
    constexpr int64_t D = 256, Hq = 16, Hkv = 2;
    FaResult res;
    ggml_init_params ip = { 32 * ggml_tensor_overhead() + ggml_graph_overhead(), nullptr, true };
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return res;
    ggml_tensor * q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, D, Hq, T);
    ggml_tensor * kt = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, Hkv);
    ggml_tensor * vt = ggml_new_tensor_3d(ctx, GGML_TYPE_F16, D, n_kv, Hkv);
    ggml_tensor * m = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, n_kv, T);
    ggml_tensor * tg = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 2 * D, Hq, T);
    ggml_tensor * qp = ggml_permute(ctx, q, 0, 2, 1, 3);
    ggml_tensor * fa = ggml_flash_attn_ext(ctx, qp, kt, vt, m, 1.0f / std::sqrt(static_cast<float>(D)), 0.0f, 0.0f);
    ggml_prec_set_acc(fa, GGML_PREC_F32);
    ggml_tensor * flat = ggml_reshape_2d(ctx, fa, D * Hq, T);
    ggml_tensor * gv = ggml_view_3d(ctx, tg, D, Hq, T, tg->nb[1], tg->nb[2], static_cast<size_t>(D) * sizeof(float));
    ggml_tensor * sig = ggml_sigmoid(ctx, ggml_cont_2d(ctx, gv, D * Hq, T));
    ggml_tensor * out = ggml_mul(ctx, flat, sig);
    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, out);
    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (!buf) { ggml_free(ctx); return res; }
    std::vector<float> qbuf(static_cast<size_t>(D * Hq * T));
    for (int r = 0; r < T; ++r) {
        const int64_t tok = token < 0 ? r : token;
        for (int64_t h = 0; h < Hq; ++h) {
            for (int64_t d = 0; d < D; ++d) {
                qbuf[static_cast<size_t>((r * Hq + h) * D + d)] = q_tokens[static_cast<size_t>((tok * Hq + h) * D + d)];
            }
        }
    }
    std::vector<float> tgbuf(static_cast<size_t>(2 * D * Hq * T), 0.0f);
    for (int r = 0; r < T; ++r) {
        const int64_t tok = token < 0 ? r : token;
        for (int64_t h = 0; h < Hq; ++h) {
            for (int64_t d = 0; d < D; ++d) {
                tgbuf[static_cast<size_t>((r * Hq + h) * (2 * D) + D + d)] = gates[static_cast<size_t>((tok * Hq + h) * D + d)];
            }
        }
    }
    ggml_backend_tensor_set(q, qbuf.data(), 0, qbuf.size() * sizeof(float));
    ggml_backend_tensor_set(kt, k.data(), 0, k.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(vt, v.data(), 0, v.size() * sizeof(ggml_fp16_t));
    std::vector<ggml_fp16_t> mbuf(static_cast<size_t>(n_kv * T));
    for (int r = 0; r < T; ++r) std::memcpy(mbuf.data() + static_cast<size_t>(r * n_kv), mask_row.data(), static_cast<size_t>(n_kv) * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(m, mbuf.data(), 0, mbuf.size() * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(tg, tgbuf.data(), 0, tgbuf.size() * sizeof(float));
    res.ok = ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS;
    if (res.ok) {
        res.out.resize(static_cast<size_t>(D * Hq * T));
        ggml_backend_tensor_get(out, res.out.data(), 0, res.out.size() * sizeof(float));
    }
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

int test_fa_gate(ggml_backend_t backend) {
    constexpr int64_t D = 256, Hq = 16, Hkv = 2;
    const int64_t n_kvs[] = { 64, 592, 1536 };
    int failures = 0;
    uint32_t seed = 301;
    for (int64_t n_kv : n_kvs) {
        std::mt19937 rng(seed++);
        std::normal_distribution<float> normal(0.0f, 1.0f);
        std::vector<ggml_fp16_t> k(static_cast<size_t>(D * n_kv * Hkv)), v(k.size());
        for (size_t i = 0; i < k.size(); ++i) {
            k[i] = ggml_fp32_to_fp16(normal(rng));
            v[i] = ggml_fp32_to_fp16(normal(rng));
        }
        std::vector<ggml_fp16_t> mask(static_cast<size_t>(n_kv), ggml_fp32_to_fp16(0.0f));
        std::vector<float> q(static_cast<size_t>(kMaxT * Hq * D)), gates(q.size());
        for (float & x : q) x = normal(rng);
        for (float & x : gates) x = normal(rng);
        std::vector<std::vector<float>> refs(kMaxT);
        bool ok = true;
        for (int t = 0; t < kMaxT && ok; ++t) {
            FaResult rr = run_fa_gate(backend, n_kv, 1, t, q, k, v, mask, gates);
            if (!rr.ok) ok = false; else refs[t] = std::move(rr.out);
        }
        char shape[64];
        std::snprintf(shape, sizeof(shape), "n_kv=%lld,DK=256,H=16/2", (long long) n_kv);
        for (int T : kTList) {
            FaResult got = run_fa_gate(backend, n_kv, T, -1, q, k, v, mask, gates);
            if (!ok || !got.ok) {
                print_failed("FA_GATE", "F16KV", shape, T, got.ok ? "REF_FAILED" : "COMPUTE_FAILED");
                ++failures;
                continue;
            }
            const size_t per_tok = static_cast<size_t>(D * Hq);
            Diff all;
            for (int t = 0; t < T; ++t) {
                std::vector<float> slice(got.out.begin() + static_cast<long>(t * per_tok), got.out.begin() + static_cast<long>((t + 1) * per_tok));
                merge_diff(all, compare(slice, refs[t]));
            }
            failures += record_row("FA_GATE", "F16KV", shape, T, all);
        }
    }
    return failures;
}

}  // namespace

int main(int argc, char ** argv) {
    const char * backend_name = argc > 1 ? argv[1] : "HRX0";
    // Capture GGML_HRX_LOG_DISPATCH=1 for the run and assert every expected add-on registration
    // actually matched at least once, so a fallback that silently replaces the add-on route cannot
    // make the table pass vacuously.
    setenv("GGML_HRX_LOG_DISPATCH", "1", 1);
    std::fflush(stderr);
    const int saved_stderr = dup(STDERR_FILENO);
    FILE * dispatch_log = saved_stderr >= 0 ? std::tmpfile() : nullptr;
    if (dispatch_log != nullptr) {
        dup2(fileno(dispatch_log), STDERR_FILENO);
    }
    ggml_backend_load_all();
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name);
    if (!dev) {
        if (dispatch_log != nullptr) {
            std::fflush(stderr); dup2(saved_stderr, STDERR_FILENO); close(saved_stderr);
            std::fclose(dispatch_log);
        }
        std::printf("test-hrx-addon-batch-invariance: skip: no backend device named \"%s\"\n", backend_name);
        return 77;
    }
    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (!backend) {
        if (dispatch_log != nullptr) {
            std::fflush(stderr); dup2(saved_stderr, STDERR_FILENO); close(saved_stderr);
            std::fclose(dispatch_log);
        }
        std::printf("test-hrx-addon-batch-invariance: cannot initialise backend \"%s\"\n", backend_name);
        return 1;
    }
    std::printf("backend: %s (device %s, backend %s)\n", backend_name, ggml_backend_dev_name(dev), ggml_backend_name(backend));
    std::printf("%-14s %-6s %-30s %3s %12s %12s %8s %4s  %s\n", "op", "type", "shape", "T", "max_abs", "max_rel", "ndiff", "nf", "status");
    int failures = 0;
    failures += test_gemv_small(backend);
    failures += test_moe(backend);
    failures += test_combine(backend);
    failures += test_fa_gate(backend);
    ggml_backend_free(backend);
    std::fflush(stderr);
    if (dispatch_log != nullptr) {
        dup2(saved_stderr, STDERR_FILENO);
        close(saved_stderr);
    }
    std::string log_text;
    if (dispatch_log != nullptr) {
        std::rewind(dispatch_log);
        char buf[4096];
        size_t n;
        while ((n = std::fread(buf, 1, sizeof(buf), dispatch_log)) > 0) {
            log_text.append(buf, n);
        }
        std::fclose(dispatch_log);
    }
    const char * required_dispatch[] = {
        "ggml_hrx dispatch: hip.gemv_small ",
        "ggml_hrx dispatch: hip.gemv_small_tokens ",
        "ggml_hrx dispatch: hip.moe_decode.mmid ",
        "ggml_hrx dispatch: hip.moe_decode.swiglu ",
        "ggml_hrx dispatch: hip.moe_tokens.mmid ",
        "ggml_hrx dispatch: hip.moe_tokens.swiglu ",
        "ggml_hrx dispatch: hip.fa_decode_d256.gate ",
        "ggml_hrx dispatch: hip.moe_weighted_sum ",
    };
    int missing_dispatch = 0;
    if (dispatch_log == nullptr) {
        std::printf("ROUTE_ASSERT                         FAIL  dispatch log capture unavailable\n");
        ++missing_dispatch;
    } else {
        for (const char * name : required_dispatch) {
            if (log_text.find(name) == std::string::npos) {
                std::printf("ROUTE_ASSERT %-24s FAIL  expected registration did not match\n",
                            std::strchr(name, ' ') + 1);
                ++missing_dispatch;
            }
        }
    }
    failures += missing_dispatch;
    std::printf("test-hrx-addon-batch-invariance: %s (%d row(s) failed; backend=%s, exact required)\n",
                failures == 0 ? "PASS" : "FAIL", failures, backend_name);
    return failures == 0 ? 0 : 1;
}
