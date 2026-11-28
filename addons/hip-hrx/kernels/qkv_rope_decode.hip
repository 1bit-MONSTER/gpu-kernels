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

// One-token (decode) attention input block for Qwen3-style layers, in one dispatch:
//
//   q = rope(rms_norm(Wq x) * q_norm)            -> q_out (f32, head-major [128][Hq])
//   k = rope(rms_norm(Wk x) * k_norm)            -> k_cache row k_index (f16)
//   v = Wv x                                     -> v_cache row v_index (f16)
//
// Head size 128, NEOX rope over all 128 dims (theta_i = freq_scale * pos * theta_scale^i, the same
// running product ggml's CPU rope cache uses), per-head RMS norm over 128 values.
// Weights: unmodified GGUF rows, Q4_K (144-byte blocks), Q6_K (210-byte blocks) or Q4_1 (20-byte blocks of 32), chosen per
// projection. Activation: block_q8_1_x4 (per 128 values: halves d0 s0 d1 s1 d2 s2 d3 s3, then 128 int8),
// as ggml-hrx's rmsnorm_binary_q8_1_x4 publishes it.
//
// Geometry: the rows of Wq, Wk and Wv are concatenated (Q heads, then K heads, then V heads); each
// workgroup computes ROWS consecutive rows (WAVES waves x RPW rows per wave), so a workgroup lies in
// one head. V workgroups convert and store their rows. A Q/K head spans 128 / ROWS workgroups: each
// stores its raw rows (Q into q_out, K into k_scratch), and the last of them to finish (per-head
// completion counter, zeroed by the runtime before every program execution) normalizes, rotates and
// publishes the whole head.
//
// GEMV inner loop: kq_dot.h.

#include "kq_dot.h"
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

using namespace kqd;
constexpr uint32_t kHead = 128;

template <int WAVES, int RPW, int U>
__device__ __forceinline__ void qkv_rope_decode(
    const uint8_t * __restrict__ act, const uint8_t * __restrict__ wq, const uint8_t * __restrict__ wk,
    const uint8_t * __restrict__ wv, const float * __restrict__ q_norm, const float * __restrict__ k_norm,
    const int32_t * __restrict__ positions, const int32_t * __restrict__ k_index, const int32_t * __restrict__ v_index,
    float * q_out, float * k_scratch, _Float16 * __restrict__ k_cache, _Float16 * __restrict__ v_cache,
    uint32_t * counters, uint32_t K, uint32_t Hq, uint32_t Hkv, uint32_t formats, uint32_t eps_bits,
    uint32_t theta_scale_bits, uint32_t freq_scale_bits, uint32_t k_row_stride, uint32_t k_head_stride,
    uint32_t v_row_stride, uint32_t v_head_stride, uint32_t flags) {
    constexpr uint32_t ROWS = WAVES * RPW;
    constexpr uint32_t PARTS = kHead / ROWS;  // workgroups per head
    static_assert(kHead % ROWS == 0, "a workgroup lies in one head");
    __shared__ float    result[ROWS];
    __shared__ float    vals[kHead];
    __shared__ float    partial[4];
    __shared__ uint32_t last;

    const uint32_t lane  = threadIdx.x & 31u;
    const uint32_t wave  = threadIdx.x >> 5;
    const uint32_t row0  = blockIdx.x * ROWS;   // in the concatenated [q | k | v] rows
    const uint32_t q_rows = Hq * kHead;
    const uint32_t kv_rows = Hkv * kHead;
    const uint32_t nb    = K >> 8;

    uint32_t        section;   // 0 q, 1 k, 2 v
    uint32_t        local0;    // first row within the section
    const uint8_t * w;
    uint32_t        fmt;
    if (row0 < q_rows) {
        section = 0; local0 = row0; w = wq; fmt = formats & 0xFu;
    } else if (row0 < q_rows + kv_rows) {
        section = 1; local0 = row0 - q_rows; w = wk; fmt = (formats >> 4) & 0xFu;
    } else {
        section = 2; local0 = row0 - q_rows - kv_rows; w = wv; fmt = (formats >> 8) & 0xFu;
    }
    const uint32_t row_bytes = nb * group_bytes(fmt);
    const uint8_t * w_rows   = w + (size_t) (local0 + wave * RPW) * row_bytes;

    float acc[RPW];
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        acc[r] = 0.0f;
    }
    if (fmt == kQ6K) {
        rows_dot<kQ6K, RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    } else if (fmt == kQ41) {
        rows_dot<kQ41, RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    } else {
        rows_dot<kQ4K, RPW, U>(act, w_rows, row_bytes, nb, lane, acc);
    }
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float s = wave_sum(acc[r]);
        if (lane == (uint32_t) r) {
            result[wave * RPW + r] = s;
        }
    }
    __syncthreads();

    const bool    idx64 = (flags & 1u) != 0;
    const int64_t kidx  = idx64 ? ((const int64_t *) k_index)[0] : (int64_t) k_index[0];
    const int64_t vidx  = idx64 ? ((const int64_t *) v_index)[0] : (int64_t) v_index[0];

    if (section == 2) {
        if (threadIdx.x < ROWS) {
            const uint32_t r    = local0 + threadIdx.x;
            const uint32_t head = r / kHead;
            v_cache[(size_t) vidx * v_row_stride + (size_t) head * v_head_stride + (r % kHead)] =
                (_Float16) result[threadIdx.x];
        }
        return;
    }

    const uint32_t head = local0 / kHead;
    float *        raw  = section == 0 ? q_out : k_scratch;
    if constexpr (PARTS == 1) {
        if (threadIdx.x < kHead) {
            vals[threadIdx.x] = result[threadIdx.x];
        }
    } else {
        // publish this part, the last part of the head to arrive finishes it
        if (threadIdx.x < ROWS) {
            raw[local0 + threadIdx.x] = result[threadIdx.x];
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();
        if (threadIdx.x == 0) {
            const uint32_t c = section == 0 ? head : Hq + head;
            const uint32_t old = __hip_atomic_fetch_add(&counters[c], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            last = old == PARTS - 1u ? 1u : 0u;
        }
        __syncthreads();
        if (last == 0u) {
            return;
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        if (threadIdx.x < kHead) {
            vals[threadIdx.x] = raw[head * kHead + threadIdx.x];
        }
    }
    __syncthreads();

    // RMS norm over the head, times the norm weight
    const uint32_t i = threadIdx.x;
    float          x = 0.0f;
    if (i < kHead) {
        x = vals[i];
        const float ss = wave_sum(x * x);
        if (lane == 0) {
            partial[wave] = ss;
        }
    }
    __syncthreads();
    if (i < kHead) {
        const float sum   = (partial[0] + partial[1]) + (partial[2] + partial[3]);
        const float eps   = __builtin_bit_cast(float, eps_bits);
        const float scale = 1.0f / sqrtf(sum / (float) kHead + eps);
        const float * nw  = section == 0 ? q_norm : k_norm;
        vals[i]   = (x * scale) * nw[i];
    }
    __syncthreads();
    if (i < kHead / 2) {
        // NEOX: dims (i, i + 64) rotate by theta_i
        const float ts    = __builtin_bit_cast(float, theta_scale_bits);
        const float fs    = __builtin_bit_cast(float, freq_scale_bits);
        float       theta = (float) positions[0];
        for (uint32_t s = 0; s < i; ++s) {
            theta *= ts;
        }
        theta *= fs;
        const float c  = cosf(theta);
        const float sn = sinf(theta);
        const float x0 = vals[i];
        const float x1 = vals[i + kHead / 2];
        const float y0 = x0 * c - x1 * sn;
        const float y1 = x0 * sn + x1 * c;
        if (section == 0) {
            q_out[head * kHead + i]             = y0;
            q_out[head * kHead + i + kHead / 2] = y1;
        } else {
            _Float16 * dst = k_cache + (size_t) kidx * k_row_stride + (size_t) head * k_head_stride;
            dst[i]             = (_Float16) y0;
            dst[i + kHead / 2] = (_Float16) y1;
        }
    }
}

}  // namespace

// Bindings: q8_1_x4 activation, Wq, Wk, Wv, q_norm (f32[128]), k_norm (f32[128]), positions (i32[1]),
// k cache index, v cache index (i32 or i64 by flags bit 0), q_out (f32[128 Hq]), k_scratch
// (f32[128 Hkv]), k cache (f16), v cache (f16), counters (u32[Hq + Hkv], zero at entry).
// Parameters: K (multiple of 256), Hq, Hkv, formats (q | k << 4 | v << 8; 0 Q4_K, 1 Q6_K, 2 Q4_1),
// rms eps, rope theta_scale, rope freq_scale (f32 bit patterns), k/v cache row and head strides in
// elements, flags. Grid: 128 (Hq + 2 Hkv) / (WAVES RPW) workgroups of 32 WAVES threads.
#define QKV_ROPE_DECODE(NAME, WAVES, RPW, U)                                                                     \
    extern "C" __global__ void __launch_bounds__(32 * WAVES) HRX_SYM(NAME)(                                               \
        const uint8_t * __restrict__ act, const uint8_t * __restrict__ wq, const uint8_t * __restrict__ wk,      \
        const uint8_t * __restrict__ wv, const float * __restrict__ q_norm, const float * __restrict__ k_norm,   \
        const int32_t * __restrict__ positions, const int32_t * __restrict__ k_index,                            \
        const int32_t * __restrict__ v_index, float * q_out, float * k_scratch, _Float16 * __restrict__ k_cache, \
        _Float16 * __restrict__ v_cache, uint32_t * counters, uint32_t K, uint32_t Hq, uint32_t Hkv,             \
        uint32_t formats, uint32_t eps_bits, uint32_t theta_scale_bits, uint32_t freq_scale_bits,                \
        uint32_t k_row_stride, uint32_t k_head_stride, uint32_t v_row_stride, uint32_t v_head_stride,            \
        uint32_t flags) {                                                                                        \
        qkv_rope_decode<WAVES, RPW, U>(act, wq, wk, wv, q_norm, k_norm, positions, k_index, v_index, q_out,      \
                                       k_scratch, k_cache, v_cache, counters, K, Hq, Hkv, formats, eps_bits,     \
                                       theta_scale_bits, freq_scale_bits, k_row_stride, k_head_stride,           \
                                       v_row_stride, v_head_stride, flags);                                      \
    }

QKV_ROPE_DECODE(qkv_rope_decode_w32r1, 32, 1, 3)   // 32 rows per workgroup, 4 per head
QKV_ROPE_DECODE(qkv_rope_decode_w8r1, 8, 1, 3)     // 8 rows, 16 per head
QKV_ROPE_DECODE(qkv_rope_decode_w8r2, 8, 2, 2)     // 16 rows, 8 per head
QKV_ROPE_DECODE(qkv_rope_decode_w32r4, 32, 4, 1)   // 128 rows: one workgroup per head, no counters
QKV_ROPE_DECODE(qkv_rope_decode_w16r2, 16, 2, 2)   // 32 rows, 4 per head
