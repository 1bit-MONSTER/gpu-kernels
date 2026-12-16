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

// Prompt/prefill flash attention over a **q8_0** K/V cache on the WMMA schedule of kernels/fa_prompt_f16.hip.
//
// Included once per head size from fa_prompt_q8.hip; the includer defines FA_KERNEL_NAME (the exported symbol) and
// FA_D / FA_KVD / FA_NW / FA_KB (head width, value width, waves per workgroup, KV tokens per block).
//
//   out[t][h] = softmax(scale * q[h][t] . K[kvh]^T + mask[t]) V[kvh]      kvh = h / (Hq / Hkv)
//
// Why this file exists: the scalar body in fa_prompt_q8_body.inc runs the same math at 6.9 GFLOP/s (57.1 t/s of prefill
// at a 29,150-token prompt) because its score and P*V steps are one-thread-per-element `fmaf` loops over fp32 LDS and its
// softmax is one thread per row, while the f16 prompt kernel reaches 117 GFLOP/s on the same shape with WMMA. The schedule
// below is that kernel's, unchanged - same grid, same LDS tiles and padding, same mask block staging with the
// fully-masked-block skip, same online softmax with lane-half reductions, same P -> A fragment -> wmma(P,V) tail. **Only
// the K/V staging differs**: each 8-element piece dequantises its q8_0 block segment into the f16 LDS slot the MMA reads,
// so the barrier structure and every byte of MMA/softmax code are the proven ones.
//
// Bindings (unchanged from the scalar kernel, so the matcher and the code object are untouched): q f32 [D, n_q, Hq]
// (token t at t*q_row_stride, head h at h*q_head_stride floats), k q8_0 blocks (34 bytes per 32 elements: f16 scale then
// 32 int8; block b of a row at 34*b, head stride k_head_blocks*34 bytes, token stride k_row_blocks*34 bytes), v the same
// when v_f16 == 0 and f16 halves (token stride v_row_blocks, head stride v_head_blocks elements) when v_f16 != 0, mask
// f16 [n_kv, n_q] with row stride mask_row_stride halves, out f32 [D, Hq, n_q] contiguous.
//
// Grid: Hq * ceil(n_q / (16 * FA_NW)) workgroups of 32 * FA_NW threads, query tiles in descending order (the late tiles
// have the most unmasked blocks and start first).

#ifndef Q8W_HALF_DEFINED
#define Q8W_HALF_DEFINED
typedef _Float16 q8w_half16 __attribute__((ext_vector_type(16)));
typedef _Float16 q8w_half8 __attribute__((ext_vector_type(8)));
typedef float    q8w_float8 __attribute__((ext_vector_type(8)));
#endif

namespace {

constexpr uint16_t q8w_neg_inf = 0xFC00u;

__device__ __forceinline__ float q8w_xor_max16(float v) {
    v = fmaxf(v, __shfl_xor(v, 1, 32));
    v = fmaxf(v, __shfl_xor(v, 2, 32));
    v = fmaxf(v, __shfl_xor(v, 4, 32));
    v = fmaxf(v, __shfl_xor(v, 8, 32));
    return v;
}

__device__ __forceinline__ float q8w_xor_sum16(float v) {
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    return v;
}

__device__ __forceinline__ _Float16 q8w_to_half(float x) {
    return (_Float16) __builtin_fminf(__builtin_fmaxf(x, -65504.0f), 65504.0f);
}

// Dequantise 8 elements of one q8_0 head row starting at element c (a multiple of 8) into f16, the width an MMA
// fragment reads. The 32-element block header is re-read per piece rather than cached: 4 pieces per block, and the
// scale load is one scalar from the same 64-byte sector the 8 int8 come from.
__device__ __forceinline__ q8w_half8 q8w_load8_q8(const uint8_t * __restrict__ base, uint32_t token_blocks,
                                                  uint32_t head_blocks, uint32_t j, uint32_t kvh, uint32_t c) {
    const uint8_t * row = base + ((size_t) j * token_blocks + (size_t) kvh * head_blocks) * 34u;
    const uint8_t * blk = row + (size_t) (c >> 5) * 34u;
    const float     s   = (float) __builtin_bit_cast(_Float16, *(const uint16_t *) blk);
    const int8_t *  qs  = (const int8_t *) (blk + 2) + (c & 31u);
    q8w_half8       r;
#pragma unroll
    for (uint32_t i = 0; i < 8; ++i) {
        r[i] = q8w_to_half(s * (float) qs[i]);
    }
    return r;
}

__device__ __forceinline__ q8w_half8 q8w_load8_f16(const uint8_t * __restrict__ base, uint32_t token_stride,
                                                   uint32_t head_stride, uint32_t j, uint32_t kvh, uint32_t c) {
    const _Float16 * row = reinterpret_cast<const _Float16 *>(base) + (size_t) j * token_stride +
                           (size_t) kvh * head_stride + c;
    return *(const q8w_half8 *) row;
}

template <uint32_t D, uint32_t KVD, uint32_t NW, uint32_t KB>
__device__ __forceinline__ void fa_prompt_q8_wmma_body(
        const float * __restrict__ q, const uint8_t * __restrict__ k, const uint8_t * __restrict__ v,
        const uint16_t * __restrict__ mask, float * __restrict__ out, uint32_t n_kv, uint32_t n_q, uint32_t Hq,
        uint32_t Hkv, uint32_t scale_bits, uint32_t q_row_stride, uint32_t q_head_stride, uint32_t k_row_blocks,
        uint32_t k_head_blocks, uint32_t v_row_blocks, uint32_t v_head_blocks, uint32_t mask_row_stride,
        uint32_t v_f16) {
    static_assert(KVD == D, "the value width equals the key width on every q8_0 prompt shape");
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
    // per-KV-column liveness for this block (same reason as fa_prompt_f16.hip): dead columns go into
    // ks/vt as zeros so the f16 WMMA never multiplies a zero P by stale V.
    __shared__ uint32_t live_cols;

    const uint32_t tid    = threadIdx.x;
    const uint32_t lane   = tid & 31;
    const uint32_t wave   = tid >> 5;
    const uint32_t r16    = lane & 15;
    const uint32_t hi     = lane >> 4;
    const uint32_t h      = blockIdx.x % Hq;
    const uint32_t ntiles = (n_q + QT - 1) / QT;
    // Belt and braces on the one defect that actually happened (2026-11-05T09:35): the launcher's query tile and QT here
    // are two files apart, and a launcher that launches MORE workgroups than this body's tiling gives an inverted tile
    // index that underflows - i.e. reads and writes far outside q and out. A too-wide grid is now a no-op instead of a
    // GPU fault; test-backend-ops' per-row CPU reference is what catches any *narrow* mismatch.
    if (blockIdx.x / Hq >= ntiles) {
        return;
    }
    const uint32_t tile   = ntiles - 1 - blockIdx.x / Hq;
    const uint32_t t0     = tile * QT;
    const uint32_t kvh    = h / (Hq / Hkv);
    const float    scale  = __builtin_bit_cast(float, scale_bits);

    // this lane's query row as KS A fragments (f16; rows past n_q are zero)
    q8w_half16 qa[KS];
    {
        const uint32_t row = t0 + wave * 16 + r16;
        const float *  qr  = q + (size_t) (row < n_q ? row : 0) * q_row_stride + (size_t) h * q_head_stride;
#pragma unroll
        for (uint32_t s = 0; s < KS; ++s) {
#pragma unroll
            for (uint32_t i = 0; i < 16; ++i) {
                qa[s][i] = row < n_q ? q8w_to_half(qr[16 * s + i]) : (_Float16) 0.0f;
            }
        }
    }

    q8w_float8 acc[DT];
#pragma unroll
    for (uint32_t d = 0; d < DT; ++d) {
        acc[d] = q8w_float8{ 0, 0, 0, 0, 0, 0, 0, 0 };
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
        if (tid == 0) {
            live_cols = 0;
        }
        __syncthreads();
        uint32_t my_live_cols = 0;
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
                    mv[i] = (r < q_rows && c + i < jn) ? src[i] : q8w_neg_inf;
                }
            }
#pragma unroll
            for (uint32_t i = 0; i < 8; ++i) {
                ms[r][c + i] = mv[i];
                if (mv[i] != q8w_neg_inf) {
                    live          = 1;
                    my_live_cols |= 1u << (c + i);
                }
            }
        }
        if (my_live_cols != 0) {
            atomicOr(&live_cols, my_live_cols);
        }
        if (!__syncthreads_or(live)) {
            continue;  // every row of this tile has -inf over the whole block
        }

        // K block (row-major) and V block (transposed) -> LDS as f16; the dequantised tokens past n_kv are zero
#pragma unroll
        for (uint32_t p = 0; p < (KB * D) / (8 * THREADS); ++p) {
            const uint32_t piece = tid + p * THREADS;
            {
                const uint32_t j = piece / (D / 8), c = (piece % (D / 8)) * 8;
                q8w_half8      kv8 = q8w_half8{ 0, 0, 0, 0, 0, 0, 0, 0 };
                if (j < jn && ((live_cols >> j) & 1u) != 0) {
                    kv8 = q8w_load8_q8(k, k_row_blocks, k_head_blocks, j0 + j, kvh, c);
                }
                *(q8w_half8 *) &ks[j][c] = kv8;
            }
            {
                const uint32_t j = piece % KB, c = (piece / KB) * 8;
                q8w_half8      vv8 = q8w_half8{ 0, 0, 0, 0, 0, 0, 0, 0 };
                if (j < jn && ((live_cols >> j) & 1u) != 0) {
                    vv8 = v_f16 != 0u ? q8w_load8_f16(v, v_row_blocks, v_head_blocks, j0 + j, kvh, c)
                                      : q8w_load8_q8(v, v_row_blocks, v_head_blocks, j0 + j, kvh, c);
                }
#pragma unroll
                for (uint32_t i = 0; i < 8; ++i) {
                    vt[c + i][j] = vv8[i];
                }
            }
        }
        __syncthreads();

        // S = Q K^T for this wave's 16 rows x KB columns
        q8w_float8 sc[CT];
#pragma unroll
        for (uint32_t c = 0; c < CT; ++c) {
            sc[c] = q8w_float8{ 0, 0, 0, 0, 0, 0, 0, 0 };
#pragma unroll
            for (uint32_t s = 0; s < KS; ++s) {
                const q8w_half16 b = *(const q8w_half16 *) &ks[16 * c + r16][16 * s];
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
            mx                = q8w_xor_max16(mx);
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
            const q8w_half16 a = *(const q8w_half16 *) &ps[wave][r16][16 * s];
#pragma unroll
            for (uint32_t d = 0; d < DT; ++d) {
                const q8w_half16 b = *(const q8w_half16 *) &vt[16 * d + r16][16 * s];
                acc[d] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc[d]);
            }
        }
        __syncthreads();  // ms / ks / vt / ps are rewritten by the next block
    }

#pragma unroll
    for (uint32_t e = 0; e < 8; ++e) {
        const float    l   = q8w_xor_sum16(rl[e]);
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

#define Q8W_ARGS                                                                                                   \
    const float * __restrict__ q, const uint8_t * __restrict__ k, const uint8_t * __restrict__ v,                  \
        const uint16_t * __restrict__ mask, float * __restrict__ out, uint32_t n_kv, uint32_t n_q, uint32_t Hq,    \
        uint32_t Hkv, uint32_t scale_bits, uint32_t q_row_stride, uint32_t q_head_stride, uint32_t k_row_blocks,   \
        uint32_t k_head_blocks, uint32_t v_row_blocks, uint32_t v_head_blocks, uint32_t mask_row_stride,           \
        uint32_t v_f16
#define Q8W_PASS                                                                                                   \
    q, k, v, mask, out, n_kv, n_q, Hq, Hkv, scale_bits, q_row_stride, q_head_stride, k_row_blocks, k_head_blocks,  \
        v_row_blocks, v_head_blocks, mask_row_stride, v_f16

// Head 128 (Qwen/Llama family): 8 waves = 128 query rows per workgroup, 32-token KV blocks - the f16 prompt kernel's
// proven tiling. LDS: ks 32*136*2 + vt 128*40*2 + ps 8*16*40*2 + ms 128*40*2 = 39424 bytes.
extern "C" __global__ void __launch_bounds__(256) HRX_SYM(FA_KERNEL_NAME)(Q8W_ARGS) {
    fa_prompt_q8_wmma_body<FA_D, FA_KVD, 8, 32>(Q8W_PASS);
}
