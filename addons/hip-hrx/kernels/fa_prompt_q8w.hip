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

// Prompt/prefill flash attention over an f16 K/V cache, f16 mask, GQA, WMMA (gfx11 wave32):
//
//   out[t][h] = softmax(scale * q[h][t] . K[kvh]^T + mask[t]) V[kvh]      kvh = h / (Hq / Hkv)
//
// One workgroup of NW waves per (query head, tile of 16 * NW query tokens); each wave owns 16 query
// rows. The workgroup walks the KV cache in blocks of KB tokens. Before a block is loaded the workgroup
// reads the block's mask rows into LDS and skips the block when every entry of its own (valid) rows is -inf:
// a fully masked block contributes exp(-inf) = 0 to every row, so skipping it changes nothing, and a causal
// prompt mask then costs about half the blocks of the dense walk.
//
// Per block: K (row-major) and V (transposed, d-major) are staged in LDS as f16; S = Q K^T with
// v_wmma_f32_16x16x16_f16 (q in registers as A fragments, f16), scaled and masked in f32; online softmax per
// row (max across the 16 lanes of a lane half, per-lane partial sums reduced once at the end); P goes to LDS
// as f16 and comes back as A fragments for O += P V.
//
// fa_prompt_q8w: fa_prompt_f16's WMMA body with the q8_0 K tile (and optionally the V tile) dequantised into the
// same f16 LDS buffer it already stages. The KV-block loop is outermost and each workgroup walks every block once,
// so the conversion costs one pass per block -- the same shape as the f16 load it replaces -- while the bytes read
// from the cache drop 4x. Same parameter pack as fa_prompt_q8 (k/v are q8_0 rows in blocks, `v_f16` copies the V
// row as halves with element strides), so the matcher is the q8 one with a different kernel name.
//
// WMMA fragment layout (gfx11 wave32, as kernels/hrx_dense_prefill.hip uses it): an A fragment lane holds row
// (lane & 15) and 16 consecutive k; a B fragment lane holds column (lane & 15) and 16 consecutive k; the f32
// accumulator lane holds column (lane & 15), rows 2e + (lane >> 4), e = 0..7.
//
// Bindings: q (f32, token t at t*q_row_stride, head h at h*q_head_stride floats), k and v (f16, token j at
// j*k_row_stride, head at kvh*k_head_stride halves; same for v), mask (f16 [n_kv, n_q], row stride
// mask_row_stride halves), out (f32 [D, Hq, n_q] contiguous). Parameters: n_kv, n_q, Hq, Hkv, scale (f32 bits),
// q_row_stride, q_head_stride, k_row_stride, k_head_stride, v_row_stride, v_head_stride, mask_row_stride.
// The matcher guarantees: k/v/mask row and head strides and the k/v/mask binding offsets are multiples of 8 halves
// (16-byte loads), the extents fit the bindings, Hq % Hkv == 0.
//
// Grid: Hq * ceil(n_q / (16 * NW)) workgroups of 32 * NW threads (fa_prompt_f16_d128: NW = 8), the query tiles in descending order
// (the late tiles have the most unmasked blocks and start first).

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

typedef _Float16 fp_half16 __attribute__((ext_vector_type(16)));
typedef _Float16 fp_half8 __attribute__((ext_vector_type(8)));
typedef float    fp_float8 __attribute__((ext_vector_type(8)));

namespace {

constexpr uint16_t kNegInfF16 = 0xFC00u;

__device__ __forceinline__ float fp_xor_max16(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    return v;
}

__device__ __forceinline__ float fp_xor_sum16(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    return v;
}

__device__ __forceinline__ _Float16 fp_to_half(float x) {
    return (_Float16) __builtin_fminf(__builtin_fmaxf(x, -65504.0f), 65504.0f);
}

constexpr uint32_t kBlockBytes = 34;

__device__ __forceinline__ float q8w_h2f(uint16_t h) {
    const uint32_t bits = (uint32_t) h;
    const float    sign = (bits & 0x8000u) ? -1.0f : 1.0f;
    const uint32_t exp  = (bits >> 10) & 0x1Fu;
    const uint32_t man  = bits & 0x3FFu;
    if (exp == 0u) { return sign * (float) man * (1.0f / 16777216.0f); }
    if (exp == 31u) { return man == 0u ? sign * INFINITY : __builtin_nanf(""); }
    const float m = 1.0f + (float) man * (1.0f / 1024.0f);
    return sign * m * __builtin_exp2f((float) ((int) exp - 15));
}

// 8 elements starting at element offset `c` (a multiple of 8) from one q8_0 row/head. All 8 lie inside one block
// because a block is 32 elements wide and 8 divides 32.
__device__ __forceinline__ fp_half8 q8_dequant_8(const uint8_t * __restrict__ base, uint32_t token_blocks,
                                                uint32_t head_blocks, uint32_t j, uint32_t kvh, uint32_t c) {
    const uint32_t  b   = c >> 5;
    const uint32_t  e   = c & 31u;
    const uint8_t * blk = base + ((size_t) j * token_blocks + (size_t) kvh * head_blocks + b) * kBlockBytes;
    const float     s   = q8w_h2f(*(const uint16_t *) blk);
    const int8_t *  qs  = (const int8_t *) (blk + 2);
    fp_half8        r;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        r[i] = fp_to_half(s * (float) qs[e + i]);
    }
    return r;
}

template <uint32_t D, uint32_t NW, uint32_t KB>
__device__ __forceinline__ void fa_prompt_q8w_body(const float * __restrict__ q, const uint8_t * __restrict__ k,
                                                   const uint8_t * __restrict__ v,
                                                   const uint16_t * __restrict__ mask, float * __restrict__ out,
                                                   uint32_t n_kv, uint32_t n_q, uint32_t Hq, uint32_t Hkv,
                                                   uint32_t scale_bits, uint32_t q_row_stride,
                                                   uint32_t q_head_stride, uint32_t k_row_stride,
                                                   uint32_t k_head_stride, uint32_t v_row_stride,
                                                   uint32_t v_head_stride, uint32_t mask_row_stride,
                                                   uint32_t v_f16) {
    constexpr uint32_t QT      = 16 * NW;      // query rows per workgroup
    constexpr uint32_t THREADS = 32 * NW;
    constexpr uint32_t DT      = D / 16;       // output fragments per wave
    constexpr uint32_t KS      = D / 16;       // k steps of S = Q K^T
    constexpr uint32_t CT      = KB / 16;      // S fragments per wave per block
    constexpr uint32_t KPAD    = D + 8;        // LDS row strides (halves): 16-byte aligned, banks staggered
    constexpr uint32_t VPAD    = KB + 8;
    constexpr uint32_t MPAD    = KB + 8;
    static_assert(D % 16 == 0 && KB % 16 == 0, "fragment multiples");
    static_assert((QT * KB) % (8 * THREADS) == 0, "mask block = whole 8-half pieces per thread");
    static_assert((KB * D) % (8 * THREADS) == 0, "K/V block = whole 8-half pieces per thread");

    __shared__ __attribute__((aligned(16))) _Float16 ks[KB][KPAD];
    __shared__ __attribute__((aligned(16))) _Float16 vt[D][VPAD];
    __shared__ __attribute__((aligned(16))) _Float16 ps[NW][16][VPAD];
    __shared__ __attribute__((aligned(16))) uint16_t ms[QT][MPAD];

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31;
    const uint32_t wave   = tid >> 5;
    const uint32_t r16    = lane & 15;
    const uint32_t hi     = lane >> 4;
    const uint32_t h      = blockIdx.x % Hq;
    const uint32_t ntiles = (n_q + QT - 1) / QT;
    const uint32_t tile   = ntiles - 1 - blockIdx.x / Hq;
    const uint32_t t0     = tile * QT;
    const uint32_t kvh    = h / (Hq / Hkv);
    const float    scale  = __builtin_bit_cast(float, scale_bits);

    // k/v are q8_0 rows in blocks; when v_f16 is set the V row is halves and its "block" strides are element
    // strides (fa_prompt_q8 does the same, census gap 9: -ctk q8_0 alone leaves V at f16).

    // this lane's query row as KS A fragments (f16; rows past n_q are zero)
    fp_half16 qa[KS];
    {
        const uint32_t row = t0 + wave * 16 + r16;
        const float *  qr  = q + (size_t) (row < n_q ? row : 0) * q_row_stride + (size_t) h * q_head_stride;
#pragma unroll
        for (uint32_t s = 0; s < KS; ++s) {
#pragma unroll
            for (uint32_t i = 0; i < 16; ++i) {
                qa[s][i] = row < n_q ? fp_to_half(qr[16 * s + i]) : (_Float16) 0.0f;
            }
        }
    }

    fp_float8 acc[DT];
#pragma unroll
    for (uint32_t d = 0; d < DT; ++d) {
        acc[d] = fp_float8{ 0, 0, 0, 0, 0, 0, 0, 0 };
    }
    float rm[8], rl[8];  // per row 2e + hi: running max (all lanes of the half agree), this lane's partial sum
#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) {
        rm[e] = -INFINITY;
        rl[e] = 0.0f;
    }

    const uint32_t q_rows = n_q - t0 < QT ? n_q - t0 : QT;  // valid rows of this tile

    for (uint32_t j0 = 0; j0 < n_kv; j0 += KB) {
        const uint32_t jn = n_kv - j0 < KB ? n_kv - j0 : KB;

        // mask block -> LDS (rows past n_q and columns past n_kv read as -inf); live = any finite entry
        int live = 0;
#pragma unroll
        for (uint32_t p = 0; p < (QT * KB) / (8 * THREADS); ++p) {
            const uint32_t piece = tid + p * THREADS;
            const uint32_t r     = piece / (KB / 8);
            const uint32_t c     = (piece % (KB / 8)) * 8;
            uint16_t       mv[8];
            const uint16_t * src = mask + (size_t) (t0 + r) * mask_row_stride + j0 + c;
            if (r < q_rows && c + 8 <= jn) {
                const uint4 raw = *(const uint4 *) src;
                mv[0] = raw.x & 0xFFFFu; mv[1] = raw.x >> 16;
                mv[2] = raw.y & 0xFFFFu; mv[3] = raw.y >> 16;
                mv[4] = raw.z & 0xFFFFu; mv[5] = raw.z >> 16;
                mv[6] = raw.w & 0xFFFFu; mv[7] = raw.w >> 16;
            } else {
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    mv[i] = (r < q_rows && c + i < jn) ? src[i] : kNegInfF16;
                }
            }
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                ms[r][c + i] = mv[i];
                live |= mv[i] != kNegInfF16;
            }
        }
        if (!__syncthreads_or(live)) {
            continue;  // every row of this tile has -inf over the whole block
        }

        // K block (row-major) and V block (transposed) -> LDS; tokens past n_kv are zero
#pragma unroll
        for (uint32_t p = 0; p < (KB * D) / (8 * THREADS); ++p) {
            const uint32_t piece = tid + p * THREADS;
            {
                const uint32_t j = piece / (D / 8), c = (piece % (D / 8)) * 8;
                fp_half8 kv8 = fp_half8{ 0, 0, 0, 0, 0, 0, 0, 0 };
                if (j < jn) {
                    kv8 = q8_dequant_8(k, k_row_stride, k_head_stride, j0 + j, kvh, c);
                }
                *(fp_half8 *) &ks[j][c] = kv8;
            }
            {
                const uint32_t j = piece % KB, c = (piece / KB) * 8;
                fp_half8 vv8 = fp_half8{ 0, 0, 0, 0, 0, 0, 0, 0 };
                if (j < jn) {
                    vv8 = v_f16 != 0u
                              ? *(const fp_half8 *) (reinterpret_cast<const uint16_t *>(v) +
                                                     (size_t) (j0 + j) * v_row_stride + (size_t) kvh * v_head_stride + c)
                              : q8_dequant_8(v, v_row_stride, v_head_stride, j0 + j, kvh, c);
                }
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    vt[c + i][j] = vv8[i];
                }
            }
        }
        __syncthreads();

        // S = Q K^T for this wave's 16 rows x KB columns
        fp_float8 sc[CT];
#pragma unroll
        for (uint32_t c = 0; c < CT; ++c) {
            sc[c] = fp_float8{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (uint32_t s = 0; s < KS; ++s) {
                const fp_half16 b = *(const fp_half16 *) &ks[16 * c + r16][16 * s];
                sc[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[s], b, sc[c]);
            }
        }

        // scale + mask, online softmax, P -> LDS
#pragma unroll
        for (uint32_t e = 0; e < 8; ++e) {
            const uint32_t rloc = wave * 16 + 2 * e + hi;
            float          mx   = -INFINITY;
#pragma unroll
            for (uint32_t c = 0; c < CT; ++c) {
                const uint16_t mb = ms[rloc][16 * c + r16];
                const float    mf = (float) __builtin_bit_cast(_Float16, mb);
                const float    s  = sc[c][e] * scale + mf;
                sc[c][e]          = s;
                mx                = fmaxf(mx, s);
            }
            mx                = fp_xor_max16(mx);
            const float m_new = fmaxf(rm[e], mx);
            float       corr  = 1.0f;
            if (m_new != -INFINITY) {
                corr = rm[e] == -INFINITY ? 0.0f : __expf(rm[e] - m_new);
            }
            float l = 0.0f;
#pragma unroll
            for (uint32_t c = 0; c < CT; ++c) {
                const float s = sc[c][e];
                const float p = (m_new != -INFINITY && s != -INFINITY) ? __expf(s - m_new) : 0.0f;
                l += p;
                ps[wave][2 * e + hi][16 * c + r16] = (_Float16) p;
            }
            rl[e] = rl[e] * corr + l;
            rm[e] = m_new;
#pragma unroll
            for (uint32_t d = 0; d < DT; ++d) {
                acc[d][e] *= corr;
            }
        }
        // ps is this wave's own: a wave-level barrier orders its LDS writes before the reads below
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");

        // O += P V
#pragma unroll
        for (uint32_t s = 0; s < CT; ++s) {
            const fp_half16 a = *(const fp_half16 *) &ps[wave][r16][16 * s];
#pragma unroll
            for (uint32_t d = 0; d < DT; ++d) {
                const fp_half16 b = *(const fp_half16 *) &vt[16 * d + r16][16 * s];
                acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[d]);
            }
        }
        __syncthreads();  // ms / ks / vt / ps are rewritten by the next block (a double-buffered ms measured slower)
    }

#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) {
        const float    l   = fp_xor_sum16(rl[e]);
        const uint32_t row = t0 + wave * 16 + 2 * e + hi;
        if (row >= n_q) {
            continue;
        }
        float * o = out + ((size_t) row * Hq + h) * D;
#pragma unroll
        for (uint32_t d = 0; d < DT; ++d) {
            o[16 * d + r16] = l > 0.0f ? acc[d][e] / l : 0.0f;
        }
    }
}

}  // namespace

#define FP_ARGS                                                                                                 \
    const float * __restrict__ q, const uint8_t * __restrict__ k, const uint8_t * __restrict__ v,             \
        const uint16_t * __restrict__ mask, float * __restrict__ out, uint32_t n_kv, uint32_t n_q, uint32_t Hq, \
        uint32_t Hkv, uint32_t scale_bits, uint32_t q_row_stride, uint32_t q_head_stride,                      \
        uint32_t k_row_stride, uint32_t k_head_stride, uint32_t v_row_stride, uint32_t v_head_stride,          \
        uint32_t mask_row_stride, uint32_t v_f16
#define FP_PASS                                                                                                 \
    q, k, v, mask, out, n_kv, n_q, Hq, Hkv, scale_bits, q_row_stride, q_head_stride, k_row_stride,            \
        k_head_stride, v_row_stride, v_head_stride, mask_row_stride, v_f16

// head 128 (Qwen3 0.6B..32B, Llama): 8 waves = 128 query rows, 32-token KV blocks, mask staged single-buffered.
// LDS: ks 32*136*2 + vt 128*40*2 + ps 8*16*40*2 + ms 128*40*2 = 8704 + 10240 + 10240 + 10240 = 39424 bytes (+ the
// __syncthreads_or word); 223 VGPRs, no scratch (gfx1151, TheRock clang).
// fa-prompt-bench, Hq 32 Hkv 8, causal, gfx1151 performance mode, 2026-10-21 (us per dispatch; 4 waves / 8 waves with the
// mask double-buffered / 16 waves): n_q 2048 n_kv 4096: 8093 / 6370 / 6514 -> 5604 (this one); n_q 4096 n_kv 4096:
// 12056 / 9415 / 10199 -> 8147; n_q 512 n_kv 4096: 2606 / 2176 / 2071 -> 1944.
extern "C" __global__ void __launch_bounds__(256) HRX_SYM(fa_prompt_q8w_d128)(FP_ARGS) {
    fa_prompt_q8w_body<128, 8, 32>(FP_PASS);
}
