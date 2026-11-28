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

// qsa-claim-check: the QSA indexer cache's two gathers through the SCHEDULER (HRX0 + CPU), against a CPU-only run,
// bit for bit (engine #2639).
//
// qsa-pool-check runs the pool chain on one backend, so it never asks supports_op and cannot see a claim that is
// broader than the matcher. Here the cache is a tensor named "cache_idx_k_l0" in an HRX buffer (where the KV cache
// lives), and the graph is the one src/models/qwen4exp.cpp:862-887 builds:
//   - gather 1: GET_ROWS(view(k, key half), new_pool_flat) -> RESHAPE [dim, r, n_new] -> CONT(member 0), then
//     ADD(acc, raw VIEW of member i) for i = 1..r-1 -> SCALE(1/r);
//   - gather 2: GET_ROWS(view(k, pooled half, offset dim elements), pool_cells) -> RESHAPE [dim, 1, n_pool].
// Engine #2639: hip.qsa_pool_blocks' tensor claim took both gathers, its matcher refused both (gather 1 wanted a CONT
// on every member, gather 2 has r = 1), and the graph failed with "unsupported HRX node", graph_compute -1.
//
//   qsa-claim-check DIM R N_NEW N_POOL KV_SIZE [SEED=1]
//
// Exit 0 when both outputs are bit-identical to the CPU-only run, 1 when they differ, 2 when the scheduled compute
// fails (the #2639 failure) or on a usage error. GGML_HRX_QSA_POOL_DEBUG=1 says whether the fused arm MATCHED gather 1.

#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

namespace {

struct Run {
    std::vector<float> pooled_new;
    std::vector<float> pooled;
    bool               ok = false;
};

// One run of the graph. `backends` is the scheduler's list (HRX0 first for the mixed run, CPU alone for the
// reference); the cache lives in a buffer of `cache_backend`, like the KV cache in a model.
Run run(const std::vector<ggml_backend_t> & backends, ggml_backend_t cache_backend, int64_t dim, int64_t r,
        int64_t n_new, int64_t n_pool, int64_t kv_size, const std::vector<ggml_fp16_t> & cache_h,
        const std::vector<int32_t> & new_flat, const std::vector<int32_t> & pool_cells) {
    Run out;

    ggml_init_params kp = { ggml_tensor_overhead() * 4, nullptr, true };
    ggml_context *   kctx = ggml_init(kp);
    ggml_tensor *    k    = ggml_new_tensor_2d(kctx, GGML_TYPE_F16, 2 * dim, kv_size);   // row = key | pooled
    ggml_set_name(k, "cache_idx_k_l0");
    ggml_backend_buffer_t kbuf = ggml_backend_alloc_ctx_tensors(kctx, cache_backend);
    ggml_backend_tensor_set(k, cache_h.data(), 0, ggml_nbytes(k));

    ggml_init_params gp  = { ggml_tensor_overhead() * 128 + ggml_graph_overhead(), nullptr, true };
    ggml_context *   ctx = ggml_init(gp);
    ggml_tensor *    ids_new  = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, r * n_new);
    ggml_tensor *    ids_pool = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, n_pool);
    ggml_set_input(ids_new);
    ggml_set_input(ids_pool);

    // gather 1, the pool chain as qwen4exp builds it now
    ggml_tensor * key  = ggml_view_2d(ctx, k, dim, kv_size, k->nb[1], 0);
    ggml_tensor * rows = ggml_get_rows(ctx, key, ids_new);
    rows               = ggml_reshape_3d(ctx, rows, dim, r, n_new);
    ggml_tensor * acc  = nullptr;
    for (int64_t i = 0; i < r; ++i) {
        ggml_tensor * slice = ggml_view_2d(ctx, rows, dim, n_new, rows->nb[2], i * rows->nb[1]);
        acc                 = acc ? ggml_add(ctx, acc, slice) : ggml_cont(ctx, slice);
    }
    ggml_tensor * pooled_new = ggml_scale(ctx, acc, 1.0f / (float) r);
    ggml_set_output(pooled_new);

    // gather 2, the pooled half
    ggml_tensor * pv     = ggml_view_2d(ctx, k, dim, kv_size, k->nb[1], ggml_row_size(GGML_TYPE_F16, dim));
    ggml_tensor * pooled = ggml_get_rows(ctx, pv, ids_pool);
    pooled               = ggml_cont(ctx, ggml_reshape_3d(ctx, pooled, dim, 1, n_pool));
    ggml_set_output(pooled);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, pooled_new);
    ggml_build_forward_expand(gf, pooled);

    std::vector<ggml_backend_t> be = backends;
    ggml_backend_sched_t sched = ggml_backend_sched_new(be.data(), nullptr, (int) be.size(), 256, false, true);
    if (ggml_backend_sched_alloc_graph(sched, gf)) {
        ggml_backend_tensor_set(ids_new, new_flat.data(), 0, ggml_nbytes(ids_new));
        ggml_backend_tensor_set(ids_pool, pool_cells.data(), 0, ggml_nbytes(ids_pool));
        if (ggml_backend_sched_graph_compute(sched, gf) == GGML_STATUS_SUCCESS) {
            out.pooled_new.resize((size_t) ggml_nelements(pooled_new));
            out.pooled.resize((size_t) ggml_nelements(pooled));
            ggml_backend_tensor_get(pooled_new, out.pooled_new.data(), 0, out.pooled_new.size() * sizeof(float));
            ggml_backend_tensor_get(pooled, out.pooled.data(), 0, out.pooled.size() * sizeof(float));
            out.ok = true;
        }
    }
    ggml_backend_sched_free(sched);
    ggml_free(ctx);
    ggml_backend_buffer_free(kbuf);
    ggml_free(kctx);
    return out;
}

size_t count_diff(const std::vector<float> & a, const std::vector<float> & b) {
    size_t d = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        d += std::memcmp(&a[i], &b[i], sizeof(float)) != 0;
    }
    return d;
}

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 6) {
        std::fprintf(stderr, "usage: %s DIM R N_NEW N_POOL KV_SIZE [SEED]\n", argv[0]);
        return 2;
    }
    const int64_t  dim     = std::atoll(argv[1]);
    const int64_t  r       = std::atoll(argv[2]);
    const int64_t  n_new   = std::atoll(argv[3]);
    const int64_t  n_pool  = std::atoll(argv[4]);
    const int64_t  kv_size = std::atoll(argv[5]);
    const uint32_t seed    = argc > 6 ? (uint32_t) std::atoll(argv[6]) : 1u;
    if (dim < 1 || r < 2 || n_new < 1 || n_pool < 1 || r * n_new > kv_size || n_pool > kv_size) {
        std::fprintf(stderr, "bad arguments (need r >= 2, r*n_new <= kv_size, n_pool <= kv_size)\n");
        return 2;
    }

    std::mt19937                          rng(seed);
    std::uniform_real_distribution<float> u(-4.0f, 4.0f);
    std::vector<ggml_fp16_t>              cache_h((size_t) (2 * dim * kv_size));
    for (auto & v : cache_h) {
        v = ggml_fp32_to_fp16(u(rng));
    }
    std::vector<int32_t> new_flat((size_t) (r * n_new)), pool_cells((size_t) n_pool);
    std::uniform_int_distribution<int32_t> cell(0, (int32_t) kv_size - 1);
    for (auto & c : new_flat) {
        c = cell(rng);
    }
    for (auto & c : pool_cells) {
        c = cell(rng);
    }

    ggml_backend_load_all();
    ggml_backend_t hrx = ggml_backend_init_by_name("HRX0", nullptr);
    ggml_backend_t cpu = ggml_backend_init_by_name("CPU", nullptr);
    if (hrx == nullptr || cpu == nullptr) {
        std::fprintf(stderr, "no HRX0 or CPU backend\n");
        return 2;
    }
    const Run ref = run({ cpu }, cpu, dim, r, n_new, n_pool, kv_size, cache_h, new_flat, pool_cells);
    const Run mix = run({ hrx, cpu }, hrx, dim, r, n_new, n_pool, kv_size, cache_h, new_flat, pool_cells);
    std::printf("qsa-claim-check dim=%lld r=%lld n_new=%lld n_pool=%lld kv_size=%lld seed=%u: ", (long long) dim,
                (long long) r, (long long) n_new, (long long) n_pool, (long long) kv_size, seed);
    int rc = 0;
    if (!ref.ok) {
        std::printf("CPU reference failed\n");
        rc = 2;
    } else if (!mix.ok) {
        std::printf("scheduled HRX0+CPU compute FAILED (the #2639 failure: a claimed node with no dispatch)\n");
        rc = 2;
    } else {
        const size_t d1 = count_diff(ref.pooled_new, mix.pooled_new), d2 = count_diff(ref.pooled, mix.pooled);
        std::printf("pool chain %zu of %zu differ, pooled gather %zu of %zu differ\n", d1, ref.pooled_new.size(), d2,
                    ref.pooled.size());
        rc = d1 == 0 && d2 == 0 ? 0 : 1;
    }
    ggml_backend_free(hrx);
    ggml_backend_free(cpu);
    return rc;
}
