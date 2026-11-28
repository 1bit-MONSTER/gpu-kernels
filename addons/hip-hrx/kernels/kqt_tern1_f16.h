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

// One-token (T == 1) ternary 2-bit projections (t2 / pq2 rows, kqt_tern1's formats) that read the f32 activation
// as it is and take it as f16, with no q8_1 quantization: kqt1h_mm_{t2,pq2}[_k20], kqt1h_swiglu_{t2_t2,pq2_pq2}[_k20].
//
// Why: kq_tern1 (the q8_1_x4 one-token body) beats the Loom f32 decode by 11-12% on Ternary-Bonsai-2-27B PQ2_0, but
// rounding the activation to q8_1 puts the model KLD at -ub 1 vs the Bonsai F16 reference at 0.000078 (Loom
// 0.000000). An f16 activation keeps 11 significant bits per value instead of ~7 relative to a 32-value block max.
//
// Layout and order: the lane map, the per-lane block order and the 5-stage weight ring are kq_tern1's (lane s =
// lane % 8 of block lane / 8 + 4n at step n, values 32s..32s+31, one 12-byte weight load per row and step), so
// every row sums its blocks in the same order and t2 == pq2 stays byte-identical. The workgroup first converts
// the K f32 activation values to f16 into LDS (RNE, one pass, while the ring's first loads are in flight); every
// wave then reads its 64 activation bytes per step from LDS. In LDS a 16-value segment is 8 dwords of f16 pairs
// (x_j, x_{j+8}), j = 0..7, matching the weight pairs one v_perm makes from a code dword, and each 16-byte quad sits
// at a XOR-swizzled address so that the 32 lanes' 16-byte reads spread over the banks.
//
// Arithmetic: per row and step, p = sum of 16 v_dot2_f32_f16 (32 values, exact f16 x f16 products, f32 sums in a
// fixed order), then acc += d * p with the 128-value group's f16 scale d, f32 accumulation. Weight value code - 1 in
// {-1, 0, 1, 2} is exact in f16.
//
// Included by kquant_tokens_q8.hip inside its anonymous namespace: uses kT2 / kPQ2, half_lo, tern_epilogue,
// t1_static_for, t1_undef, KQT_T1_FENCE and the tq2_* loads of q2_0_decode.h.

#ifndef KQT_TERN1_F16_H
#define KQT_TERN1_F16_H

#include "kqt_t1h_geometry.h"

// XOR-swizzle of the LDS quads (0: plain layout, for A/B)
#ifndef TQ2_T1H_SWZ
#define TQ2_T1H_SWZ 1
#endif
// 1: read step n + 1's activation from LDS before step n is dotted (0: read it at the step)
#ifndef TQ2_T1H_PF
#define TQ2_T1H_PF 1
#endif

typedef _Float16 t1h_half2 __attribute__((ext_vector_type(2)));

// code c (0..3) -> the high byte of f16(c - 1): c 0 -> 0xBC (-1), 1 -> 0x00, 2 -> 0x3C (1), 3 -> 0x40 (2)
constexpr uint32_t kT1hTable = 0x403C00BCu;

// LDS byte address of the 16-byte quad at logical byte address a (16-aligned): quad bits 4..5 ^= address bits 8..9.
// A lane's 64-byte step slice starts at 512 bl + 64 s (+ 2048 n), so its key 2 bl + s / 4 (mod 4) is fixed per lane.
__device__ __forceinline__ uint32_t t1h_swz(uint32_t a) {
#if TQ2_T1H_SWZ
    return a ^ (((a >> 8) & 3u) << 4);
#else
    return a;
#endif
}

__device__ __forceinline__ uint32_t t1h_pack(float a, float b) {
    const t1h_half2 h = { (_Float16) a, (_Float16) b };
    return __builtin_bit_cast(uint32_t, h);
}

// Pair J (0..7) of a code dword x (16 values, value e at bits 2e): the f16 pair (code_J - 1, code_{J+8} - 1).
// The shift puts code J at bits 8..9 and code J + 8 at bits 24..25, v_and_or keeps them and writes the zero
// selector 0x0C into bytes 0 and 2, and v_perm looks the codes up in kT1hTable: 3 VALU per two values.
template <int J> __device__ __forceinline__ uint32_t t1h_pair(uint32_t x) {
    uint32_t a;
    if constexpr (J < 4) {
        a = x << (8 - 2 * J);
    } else {
        a = x >> (2 * J - 8);
    }
    return __builtin_amdgcn_perm(0u, kT1hTable, (a & 0x03000300u) | 0x000C000Cu);
}

template <int J> __device__ __forceinline__ float t1h_dot2(uint32_t x, uint32_t a, float p) {
    return __builtin_amdgcn_fdot2(__builtin_bit_cast(t1h_half2, t1h_pair<J>(x)), __builtin_bit_cast(t1h_half2, a), p,
                                  false);
}

// 16 values: code dword x against the segment's 8 activation dwords (quads a0, a1), in order j = 0..7.
__device__ __forceinline__ float t1h_dot16(uint32_t x, const uint4 & a0, const uint4 & a1, float p) {
    p = t1h_dot2<0>(x, a0.x, p);
    p = t1h_dot2<1>(x, a0.y, p);
    p = t1h_dot2<2>(x, a0.z, p);
    p = t1h_dot2<3>(x, a0.w, p);
    p = t1h_dot2<4>(x, a1.x, p);
    p = t1h_dot2<5>(x, a1.y, p);
    p = t1h_dot2<6>(x, a1.z, p);
    p = t1h_dot2<7>(x, a1.w, p);
    return p;
}

template <int G, int RPW> struct T1hStage {
    uint3 w[G][RPW];
};

// RPW rows of format F per wave (G = 2: gate rows from w0, up rows from w1, SwiGLU), WAVES waves per workgroup,
// K <= KMAX (static LDS of KMAX f16), K % 1024 == 0 and K / 1024 >= D (the matcher only launches those shapes).
template <int F, int G, int RPW, int WAVES, uint32_t KMAX, int D>
__device__ __forceinline__ void kq_tern1h(const float * __restrict__ x, const uint8_t * __restrict__ w0,
                                          const uint8_t * __restrict__ w1, const float * __restrict__ addend,
                                          float * __restrict__ out, uint32_t K, uint32_t N, uint32_t has_add) {
    static_assert(F == kT2 || F == kPQ2, "ternary 2-bit rows only");
    __shared__ uint4 xs[KMAX / 8];
    const uint32_t tid  = threadIdx.x;
    const uint32_t lane = tid & 31u;
    const uint32_t s    = lane & 7u;
    const uint32_t bl   = lane >> 3;
    const uint32_t wave = tid >> 5;
    const uint32_t nb   = K >> 8;
    const uint32_t ns   = nb >> 2;
    if (K > KMAX || (K & 1023u) != 0u || ns < (uint32_t) D) {
        return;  // never launched (workgroup-uniform)
    }
    const uint32_t row_bytes = nb * 68u;

    // row blocks of RPW * WAVES rows: workgroup b takes blocks b, b + grid, ... (one block when the grid is N / rows,
    // several when the launch caps the grid, so that the activation is staged once per workgroup)
    const uint32_t nrb  = N / (uint32_t) (RPW * WAVES);
    uint32_t       rb   = blockIdx.x;
    uint32_t       row0 = 0;
    __amdgpu_buffer_rsrc_t wr[G];
    auto setup = [&](uint32_t b) {
        row0  = (b * WAVES + wave) * RPW;
        wr[0] = tq2_rsrc(w0 + (size_t) row0 * row_bytes);
        if constexpr (G == 2) {
            wr[1] = tq2_rsrc(w1 + (size_t) row0 * row_bytes);
        }
    };
    const uint32_t w_off = bl * 68u + (F == kT2 ? tq2_t2_wide_off(s) : tq2_pq2_wide_off(s));

    auto load = [&](T1hStage<G, RPW> & st, uint32_t n) {
        KQT_T1_FENCE();
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                st.w[g][r] = tq2_ld_w96(wr[g], w_off, n * 272u + (uint32_t) r * row_bytes);
                KQT_T1_FENCE();
            }
        }
    };

    // the ring's first D steps, then the activation (f32 -> f16 into LDS) while they are in flight
    T1hStage<G, RPW> st[D];
    auto prologue = [&]() {
#pragma unroll
        for (int j = 0; j < D; ++j) {
            load(st[j], (uint32_t) j);
        }
    };
    setup(rb);
    prologue();
    for (uint32_t u = tid; u < (K >> 3); u += 32u * WAVES) {
        // unit u: dwords 4h..4h+3 of segment g = u / 2 (h = u % 2), i.e. values 16g + 4h + i and 16g + 8 + 4h + i
        const uint32_t g  = u >> 1;
        const uint32_t h  = u & 1u;
        const float4   lo = *(const float4 *) (x + 16u * g + 4u * h);
        const float4   hi = *(const float4 *) (x + 16u * g + 8u + 4u * h);
        xs[t1h_swz(16u * u) >> 4] = make_uint4(t1h_pack(lo.x, hi.x), t1h_pack(lo.y, hi.y), t1h_pack(lo.z, hi.z),
                                               t1h_pack(lo.w, hi.w));
    }
    __syncthreads();

    // the lane's four quads (uint4 index) at step 0; step n adds 128 (2048 bytes)
    const uint32_t base = 512u * bl + 64u * s;
    const uint32_t q0 = t1h_swz(base) >> 4, q1 = t1h_swz(base + 16u) >> 4;
    const uint32_t q2 = t1h_swz(base + 32u) >> 4, q3 = t1h_swz(base + 48u) >> 4;
    auto lds = [&](uint4 (&a)[4], uint32_t n) {
        const uint32_t o = 128u * n;
        a[0]             = xs[q0 + o];
        a[1]             = xs[q1 + o];
        a[2]             = xs[q2 + o];
        a[3]             = xs[q3 + o];
    };

    float acc[G][RPW];
    auto  consume     = [&](const T1hStage<G, RPW> & stg, const uint4 (&a)[4]) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                uint2    q;
                uint32_t d;
                if constexpr (F == kT2) {
                    tq2_t2_wide_split(stg.w[g][r], s, q, d);
                } else {
                    tq2_pq2_wide_split(stg.w[g][r], q, d);
                }
                float p = t1h_dot16(q.x, a[0], a[1], 0.0f);
                p       = t1h_dot16(q.y, a[2], a[3], p);
                acc[g][r] += half_lo(d) * p;
                // as in kq_tern1: finish the step's sum here (keeps the ring's scales from staying live)
                asm volatile("" : "+v"(acc[g][r]));
            }
        }
    };

#if TQ2_T1H_PF
    // act[k] holds step n's activation for n % D == k; step n + 1's is read before step n is dotted
    uint4 act[D][4];
    auto step = [&](auto jc, uint32_t n) {
        constexpr int j = decltype(jc)::value;
        lds(act[(j + 1) % D], n + 1u < ns ? n + 1u : ns - 1u);
        consume(st[j], act[j]);
    };
#else
    auto step = [&](auto jc, uint32_t n) {
        constexpr int j = decltype(jc)::value;
        uint4         a[4];
        lds(a, n);
        consume(st[j], a);
    };
#endif

    for (;;) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                acc[g][r] = 0.0f;
            }
        }
#if TQ2_T1H_PF
        lds(act[0], 0u);
#endif
        uint32_t n0 = 0;
        for (; n0 + 2u * D <= ns; n0 += D) {
            t1_static_for(std::make_integer_sequence<int, D>{}, [&](auto jc) {
                constexpr int j = decltype(jc)::value;
                step(jc, n0 + j);
                KQT_T1_FENCE();
                load(st[j], n0 + j + D);
                KQT_T1_FENCE();
            });
        }
        // tail: ns - n0 in [D, 2D) steps left, D of them in the ring (kq_tern1's tail)
        t1_static_for(std::make_integer_sequence<int, D>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            step(jc, n0 + j);
            KQT_T1_FENCE();
            if (n0 + j + D < ns) {
                load(st[j], n0 + j + D);
            } else {
                st[j] = t1_undef<T1hStage<G, RPW>>();
            }
            KQT_T1_FENCE();
        });
        t1_static_for(std::make_integer_sequence<int, D - 1>{}, [&](auto jc) {
            constexpr int j = decltype(jc)::value;
            if (n0 + D + j < ns) {
                step(jc, n0 + D + j);
                KQT_T1_FENCE();
            }
        });

        float v[RPW][G];
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
#pragma unroll
            for (int g = 0; g < G; ++g) {
                v[r][g] = acc[g][r];
            }
        }
        tern_epilogue<RPW, G, RPW, RPW>(v, lane, row0, N, 1u, addend, out, has_add);
        rb += gridDim.x;
        if (rb >= nrb) {
            break;
        }
        setup(rb);
        prologue();
    }
}

// mm: f32 activation x [K] (one token), weight, addend (f32 [N]; any buffer when has_add == 0), f32 output [N];
// parameters K, N, T (always 1; kept so the ABI matches kqt_mm_*), has_add. swiglu: x, gate, up, f32 output [N];
// K, N, T. Grid: N / (RPW * WAVES) workgroups of 32 * WAVES threads (kqt_t1h_geometry.h).
#define KQT1H_MM(NAME, F, KMAX)                                                                                    \
    extern "C" __global__ void __launch_bounds__(32 * KQT1H_MM_WAVES)                                              \
    HRX_SYM(NAME)(const float * __restrict__ x, const uint8_t * __restrict__ w, const float * __restrict__ addend,          \
         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T, uint32_t has_add) {                         \
        (void) T;                                                                                                  \
        kq_tern1h<F, 1, KQT1H_MM_RPW, KQT1H_MM_WAVES, KMAX, KQT1H_DEPTH>(x, w, w, addend, out, K, N, has_add);    \
    }
#define KQT1H_SWIGLU(NAME, F, KMAX)                                                                                \
    extern "C" __global__ void __launch_bounds__(32 * KQT1H_SW_WAVES)                                              \
    HRX_SYM(NAME)(const float * __restrict__ x, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,         \
         float * __restrict__ out, uint32_t K, uint32_t N, uint32_t T) {                                           \
        (void) T;                                                                                                  \
        kq_tern1h<F, 2, KQT1H_SW_RPW, KQT1H_SW_WAVES, KMAX, KQT1H_DEPTH>(x, gate, up, nullptr, out, K, N, 0u);    \
    }

#endif  // KQT_TERN1_F16_H
