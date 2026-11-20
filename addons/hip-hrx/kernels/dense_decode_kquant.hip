// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

// One-token (decode) Q4_K/Q5_K/NVFP4 gate/up projection with SwiGLU, for the HRX backend.
//
//   out[r] = silu(gate[r] . x) * (up[r] . x)        r in [0, N)
//
// Weights: unmodified GGUF rows, [N][K/256][block]. Q4_K block = 144 bytes (f16 d, f16 dmin,
// 12 bytes of packed 6-bit scales/mins, 128 bytes of 4-bit codes); Q5_K block = 176 bytes (the same
// plus 32 bytes of fifth code bits before the codes); NVFP4 = four 36-byte super blocks per 256 values
// (four 16-value groups each, one UE4M3 group scale per group, e2m1 nibbles). Gate and up may differ. No
// repacking.
// Activation: block_q8_1_x4, the layout ggml-hrx's rmsnorm_binary_q8_1_x4 and quantize_q8_1_x4
// produce: per 128 values, 8 halves (d0 s0 d1 s1 d2 s2 d3 s3, s = d * sum(q)) then 128 int8.
// Optional second output: the result re-quantized to block_q8_1_x4 (for the down projection).
//
// Geometry: 32 output rows per workgroup (one q8_1 block of outputs, so the workgroup can publish
// its q8 copy alone). Eight lanes share one 256-value block; each lane reads 16 bytes of codes
// (32 values: 16 of sub-block 2j, 16 of sub-block 2j+1) and the 32 matching int8 activations, so a
// wave covers 4 consecutive blocks per step and its loads are contiguous. The activation words
// are loaded once per step and reused for the wave's gate and up rows.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

#include "nvfp4_decode.h"
#include "q2_0_decode.h"

namespace {

__device__ __forceinline__ float half_lo(uint32_t w) {
    return __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

__device__ __forceinline__ float half_hi(uint32_t w) {
    return __builtin_bit_cast(_Float16, (uint16_t) (w >> 16));
}

// Scales and mins of sub-blocks 2j and 2j+1 (j = 0..3) from the 12 packed scale bytes s0..s2.
__device__ __forceinline__ void q4k_pair_scales(uint32_t s0, uint32_t s1, uint32_t s2, uint32_t j, float & sc_lo,
                                                float & sc_hi, float & m_lo, float & m_hi) {
    const uint32_t sh_low  = 16u * (j & 1u);
    // j < 2: plain 6-bit fields in bytes 2j, 2j+1 of s0 (scales) and s1 (mins).
    const uint32_t a_sc_lo = (s0 >> sh_low) & 63u;
    const uint32_t a_sc_hi = (s0 >> (sh_low + 8u)) & 63u;
    const uint32_t a_m_lo  = (s1 >> sh_low) & 63u;
    const uint32_t a_m_hi  = (s1 >> (sh_low + 8u)) & 63u;
    // j >= 2: low 4 bits from s2, high 2 bits from the top of s0 (scales) / s1 (mins).
    const uint32_t b_sc_lo = ((s2 >> sh_low) & 15u) | (((s0 >> (sh_low + 6u)) & 3u) << 4);
    const uint32_t b_sc_hi = ((s2 >> (sh_low + 8u)) & 15u) | (((s0 >> (sh_low + 14u)) & 3u) << 4);
    const uint32_t b_m_lo  = ((s2 >> (sh_low + 4u)) & 15u) | (((s1 >> (sh_low + 6u)) & 3u) << 4);
    const uint32_t b_m_hi  = ((s2 >> (sh_low + 12u)) & 15u) | (((s1 >> (sh_low + 14u)) & 3u) << 4);
    const bool     hi      = j >= 2u;
    sc_lo                  = (float) (hi ? b_sc_lo : a_sc_lo);
    sc_hi                  = (float) (hi ? b_sc_hi : a_sc_hi);
    m_lo                   = (float) (hi ? b_m_lo : a_m_lo);
    m_hi                   = (float) (hi ? b_m_hi : a_m_hi);
}

constexpr int kQ4K = 0;  // GGUF Q4_K: d, dmin, scales[12], qs[128]           = 144 bytes
constexpr int kQ5K = 1;  // GGUF Q5_K: d, dmin, scales[12], qh[32], qs[128]   = 176 bytes

template <int F> constexpr uint32_t block_bytes() { return F == kQ5K ? 176u : 144u; }
template <int F> constexpr uint32_t codes_offset() { return F == kQ5K ? 48u : 16u; }

// W 32-bit words of codes / activations per lane: 4 (16 bytes, 8 lanes per block) or
// 2 (8 bytes, 16 lanes per block).
template <int W> struct Words {
    uint32_t v[W];
};

template <int W> __device__ __forceinline__ Words<W> load_words(const uint8_t * p) {
    Words<W> r;
    if constexpr (W == 4) {
        const uint4 t = *(const uint4 *) p;
        r.v[0] = t.x; r.v[1] = t.y; r.v[2] = t.z; r.v[3] = t.w;
    } else {
        const uint2 t = *(const uint2 *) p;
        r.v[0] = t.x; r.v[1] = t.y;
    }
    return r;
}

// Partial dot of one lane's 2*4W weights of one Q4_K block against its activations.
// F = kQ4K or kQ5K (Q5_K adds the fifth bit of every code from qh).
template <int F, int W>
__device__ __forceinline__ float kq_lane_dot(const uint4 hdr, const Words<W> q, const Words<W> qh, const Words<W> a_lo,
                                             const Words<W> a_hi, const float d_lo, const float s_lo,
                                             const float d_hi, const float s_hi, const uint32_t j) {
    int i_lo = 0;
    int i_hi = 0;
#pragma unroll
    for (int w = 0; w < W; ++w) {
        uint32_t lo = q.v[w] & 0x0F0F0F0Fu;
        uint32_t hi = (q.v[w] >> 4) & 0x0F0F0F0Fu;
        if constexpr (F == kQ5K) {
            lo |= ((qh.v[w] >> (2u * j)) & 0x01010101u) << 4;
            hi |= ((qh.v[w] >> (2u * j + 1u)) & 0x01010101u) << 4;
        }
        i_lo = __builtin_amdgcn_sudot4(true, (int) a_lo.v[w], false, (int) lo, i_lo, false);
        i_hi = __builtin_amdgcn_sudot4(true, (int) a_hi.v[w], false, (int) hi, i_hi, false);
    }
    float sc_lo, sc_hi, m_lo, m_hi;
    q4k_pair_scales(hdr.y, hdr.z, hdr.w, j, sc_lo, sc_hi, m_lo, m_hi);
    const float d    = half_lo(hdr.x);
    const float dmin = half_hi(hdr.x);
    // 8 / W lanes share each 32-value sub-block, so each takes W / 8 of its min term.
    const float dot  = sc_lo * d_lo * (float) i_lo + sc_hi * d_hi * (float) i_hi;
    const float mins = m_lo * s_lo + m_hi * s_hi;
    return d * dot - (0.125f * W) * dmin * mins;
}

__device__ __forceinline__ float wave_sum(float v) {
    v += __shfl_xor(v, 16, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Tail shared by the Q4_K/Q5_K and NVFP4 kernels: reduce each wave's rows into the workgroup's 32 results,
// store them, and re-quantize them as one block_q8_1 when the caller asked for the q8 copy.
template <int RPW>
__device__ __forceinline__ void kq_swiglu_store(float * __restrict__ result, const float (&acc_g)[RPW],
                                                const float (&acc_u)[RPW], float * __restrict__ out,
                                                uint8_t * __restrict__ out_q8, uint32_t publish_q8) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t wave = threadIdx.x >> 5;
#pragma unroll
    for (int r = 0; r < RPW; ++r) {
        const float g = wave_sum(acc_g[r]);
        const float u = wave_sum(acc_u[r]);
        if (lane == (uint32_t) r) {
            result[wave * RPW + r] = g / (1.0f + __expf(-g)) * u;
        }
    }
    __syncthreads();
    if (wave != 0) {
        return;
    }
    const uint32_t row = blockIdx.x * 32u + lane;
    const float    y   = result[lane];
    out[row]           = y;
    if (publish_q8 == 0u) {
        return;
    }
    // Re-quantize the 32 outputs as one q8_1 block: d = amax / 127, q = round(y / d), s = d * sum(q).
    float amax = fabsf(y);
    amax       = fmaxf(amax, __shfl_xor(amax, 16, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 8, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 4, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 2, 32));
    amax       = fmaxf(amax, __shfl_xor(amax, 1, 32));
    const float d   = amax / 127.0f;
    const float inv = d != 0.0f ? 1.0f / d : 0.0f;
    const float q   = roundf(y * inv);
    const float s   = wave_sum(q) * d;
    uint8_t *   grp = out_q8 + (size_t) (blockIdx.x >> 2) * 144u;
    grp[16u + 32u * (blockIdx.x & 3u) + lane] = (uint8_t) (int8_t) q;
    if (lane == 0) {
        _Float16 * hds = (_Float16 *) grp;
        hds[2u * (blockIdx.x & 3u)]      = (_Float16) d;
        hds[2u * (blockIdx.x & 3u) + 1u] = (_Float16) s;
    }
}

// RPW rows of gate and of up per wave, WAVES waves per workgroup (RPW * WAVES == 32 rows, one
// q8_1 block of outputs), W code words per lane (lanes per block LPB = 32 / W), U blocks per lane
// per loop step.
template <int GF, int UF, int RPW, int WAVES, int W, int U>
__device__ __forceinline__ void kq_swiglu_q8_decode(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                                     const uint8_t * __restrict__ up, float * __restrict__ out,
                                                     uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                                     uint32_t publish_q8) {
    static_assert(RPW * WAVES == 32, "a workgroup owns one q8_1 block of outputs");
    constexpr uint32_t LPB  = 32u / W;        // lanes per Q4_K block
    constexpr uint32_t BPW  = 32u / LPB;      // blocks per wave per step
    constexpr uint32_t BPL  = 4u * W;         // code bytes per lane
    constexpr uint32_t LPP  = LPB / 4u;       // lanes per sub-block pair
    __shared__ float   result[32];

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wave     = threadIdx.x >> 5;
    const uint32_t sub      = lane % LPB;
    const uint32_t j        = sub / LPP;
    const uint32_t part     = sub % LPP;
    const uint32_t nb       = K >> 8;
    const uint32_t row0     = blockIdx.x * 32u + wave * RPW;
    const size_t   g_row_size = (size_t) nb * block_bytes<GF>();
    const size_t   u_row_size = (size_t) nb * block_bytes<UF>();

    const uint8_t * g_rows = gate + (size_t) row0 * g_row_size;
    const uint8_t * u_rows = up + (size_t) row0 * u_row_size;
    // codes of this lane: bytes BPL*sub of qs; Q5_K high bits: the qh bytes of the same positions.
    const uint32_t  g_qs   = codes_offset<GF>() + BPL * sub;
    const uint32_t  u_qs   = codes_offset<UF>() + BPL * sub;
    const uint32_t  w_qh   = 16u + BPL * part;
    const uint32_t  a_qs   = 16u + 64u * (j & 1u) + BPL * part;
    const uint32_t  a_ds   = 8u * (j & 1u);

    float acc_g[RPW] = {};
    float acc_u[RPW] = {};

    for (uint32_t b0 = lane / LPB; b0 < nb; b0 += BPW * U) {
        uint4    gh[U][RPW], uh[U][RPW];
        Words<W> gq[U][RPW], uq[U][RPW], gqh[U][RPW], uqh[U][RPW], alo[U], ahi[U];
        uint2    ds[U];
        bool     valid[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b = b0 + k * BPW;
            valid[k]         = k == 0 || b < nb;
            const uint32_t bs = valid[k] ? b : b0;
            const uint8_t * ag = act + (size_t) (2u * bs + (j >> 1)) * 144u;
            ds[k]              = *(const uint2 *) (ag + a_ds);
            alo[k]             = load_words<W>(ag + a_qs);
            ahi[k]             = load_words<W>(ag + a_qs + 32u);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                const uint8_t * gb = g_rows + r * g_row_size + (size_t) bs * block_bytes<GF>();
                const uint8_t * ub = u_rows + r * u_row_size + (size_t) bs * block_bytes<UF>();
                gh[k][r]           = *(const uint4 *) gb;
                gq[k][r]           = load_words<W>(gb + g_qs);
                uh[k][r]           = *(const uint4 *) ub;
                uq[k][r]           = load_words<W>(ub + u_qs);
                if constexpr (GF == kQ5K) {
                    gqh[k][r] = load_words<W>(gb + w_qh);
                }
                if constexpr (UF == kQ5K) {
                    uqh[k][r] = load_words<W>(ub + w_qh);
                }
            }
        }
#pragma unroll
        for (int k = 0; k < U; ++k) {
            if (!valid[k]) {
                continue;
            }
            const float dlo = half_lo(ds[k].x), slo = half_hi(ds[k].x);
            const float dhi = half_lo(ds[k].y), shi = half_hi(ds[k].y);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                acc_g[r] += kq_lane_dot<GF, W>(gh[k][r], gq[k][r], gqh[k][r], alo[k], ahi[k], dlo, slo, dhi, shi, j);
                acc_u[r] += kq_lane_dot<UF, W>(uh[k][r], uq[k][r], uqh[k][r], alo[k], ahi[k], dlo, slo, dhi, shi, j);
            }
        }
    }

    kq_swiglu_store<RPW>(result, acc_g, acc_u, out, out_q8, publish_q8);
}

// SEQ: the wave walks its RPW rows one after the other (one row's loads in flight at a time), so the
// register cost is that of RPW = 1 while the workgroup is RPW times smaller. Each row's accumulation
// order is the same either way.
template <int GF, int UF, int RPW, int WAVES, int W, int U, bool SEQ>
__device__ __forceinline__ void kq_swiglu_q8_decode_rows(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                                          const uint8_t * __restrict__ up, float * __restrict__ out,
                                                          uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                                          uint32_t publish_q8) {
    static_assert(RPW * WAVES == 32, "a workgroup owns one q8_1 block of outputs");
    constexpr uint32_t LPB  = 32u / W;        // lanes per Q4_K block
    constexpr uint32_t BPW  = 32u / LPB;      // blocks per wave per step
    constexpr uint32_t BPL  = 4u * W;         // code bytes per lane
    constexpr uint32_t LPP  = LPB / 4u;       // lanes per sub-block pair
    __shared__ float   result[32];

    const uint32_t lane     = threadIdx.x & 31u;
    const uint32_t wave     = threadIdx.x >> 5;
    const uint32_t sub      = lane % LPB;
    const uint32_t j        = sub / LPP;
    const uint32_t part     = sub % LPP;
    const uint32_t nb       = K >> 8;
    const uint32_t row0     = blockIdx.x * 32u + wave * RPW;
    const size_t   g_row_size = (size_t) nb * block_bytes<GF>();
    const size_t   u_row_size = (size_t) nb * block_bytes<UF>();

    const uint8_t * g_rows = gate + (size_t) row0 * g_row_size;
    const uint8_t * u_rows = up + (size_t) row0 * u_row_size;
    // codes of this lane: bytes BPL*sub of qs; Q5_K high bits: the qh bytes of the same positions.
    const uint32_t  g_qs   = codes_offset<GF>() + BPL * sub;
    const uint32_t  u_qs   = codes_offset<UF>() + BPL * sub;
    const uint32_t  w_qh   = 16u + BPL * part;
    const uint32_t  a_qs   = 16u + 64u * (j & 1u) + BPL * part;
    const uint32_t  a_ds   = 8u * (j & 1u);

    float acc_g[RPW] = {};
    float acc_u[RPW] = {};
    constexpr int RI = SEQ ? 1 : RPW;   // rows in flight per pass
    constexpr int NS = SEQ ? RPW : 1;   // passes
#pragma unroll 1
    for (int s = 0; s < NS; ++s) {
        const uint8_t * g_rows_s = g_rows + (size_t) s * g_row_size;
        const uint8_t * u_rows_s = u_rows + (size_t) s * u_row_size;
        float pg[RI] = {};
        float pu[RI] = {};

        for (uint32_t b0 = lane / LPB; b0 < nb; b0 += BPW * U) {
            uint4    gh[U][RI], uh[U][RI];
            Words<W> gq[U][RI], uq[U][RI], gqh[U][RI], uqh[U][RI], alo[U], ahi[U];
            uint2    ds[U];
            bool     valid[U];
#pragma unroll
            for (int k = 0; k < U; ++k) {
                const uint32_t b = b0 + k * BPW;
                valid[k]         = k == 0 || b < nb;
                const uint32_t bs = valid[k] ? b : b0;
                const uint8_t * ag = act + (size_t) (2u * bs + (j >> 1)) * 144u;
                ds[k]              = *(const uint2 *) (ag + a_ds);
                alo[k]             = load_words<W>(ag + a_qs);
                ahi[k]             = load_words<W>(ag + a_qs + 32u);
#pragma unroll
                for (int r = 0; r < RI; ++r) {
                    const uint8_t * gb = g_rows_s + r * g_row_size + (size_t) bs * block_bytes<GF>();
                    const uint8_t * ub = u_rows_s + r * u_row_size + (size_t) bs * block_bytes<UF>();
                    gh[k][r]           = *(const uint4 *) gb;
                    gq[k][r]           = load_words<W>(gb + g_qs);
                    uh[k][r]           = *(const uint4 *) ub;
                    uq[k][r]           = load_words<W>(ub + u_qs);
                    if constexpr (GF == kQ5K) {
                        gqh[k][r] = load_words<W>(gb + w_qh);
                    }
                    if constexpr (UF == kQ5K) {
                        uqh[k][r] = load_words<W>(ub + w_qh);
                    }
                }
            }
#pragma unroll
            for (int k = 0; k < U; ++k) {
                if (!valid[k]) {
                    continue;
                }
                const float dlo = half_lo(ds[k].x), slo = half_hi(ds[k].x);
                const float dhi = half_lo(ds[k].y), shi = half_hi(ds[k].y);
#pragma unroll
                for (int r = 0; r < RI; ++r) {
                    pg[r] += kq_lane_dot<GF, W>(gh[k][r], gq[k][r], gqh[k][r], alo[k], ahi[k], dlo, slo, dhi, shi, j);
                    pu[r] += kq_lane_dot<UF, W>(uh[k][r], uq[k][r], uqh[k][r], alo[k], ahi[k], dlo, slo, dhi, shi, j);
                }
            }
        }
#pragma unroll
        for (int r = 0; r < RPW; ++r) {
            if (SEQ ? r == s : true) {
                acc_g[r] = pg[SEQ ? 0 : r];
                acc_u[r] = pu[SEQ ? 0 : r];
            }
        }
    }

    kq_swiglu_store<RPW>(result, acc_g, acc_u, out, out_q8, publish_q8);
}

// The lane's two 16-value groups against its 16 + 16 activations: the 16 codes of a group are int8 (the
// e2m1 table x2), it has its own UE4M3 group scale, and both groups sit in one 32-value q8_1 block whose
// d scales the whole lane. u = sub & 1 picks the pair of scale bytes out of the super block's dword.
__device__ __forceinline__ float nv_lane_dot(const Nvfp4Raw & w, const uint32_t (&alo)[4], const uint32_t (&ahi)[4],
                                             float da, uint32_t u) {
    const uint32_t q[4] = { w.q.x, w.q.y, w.q.z, w.q.w };
    int            i_lo = 0, i_hi = 0;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        i_lo = __builtin_amdgcn_sudot4(true, (int) alo[i], true, (int) nvfp4_code_bytes(q[i] & 0x0F0F0F0Fu), i_lo, false);
        i_hi = __builtin_amdgcn_sudot4(true, (int) ahi[i], true, (int) nvfp4_code_bytes(q[2 + i] & 0x0F0F0F0Fu), i_hi,
                                       false);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        i_lo = __builtin_amdgcn_sudot4(true, (int) alo[2 + i], true, (int) nvfp4_code_bytes((q[i] >> 4) & 0x0F0F0F0Fu),
                                       i_lo, false);
        i_hi = __builtin_amdgcn_sudot4(true, (int) ahi[2 + i], true,
                                       (int) nvfp4_code_bytes((q[2 + i] >> 4) & 0x0F0F0F0Fu), i_hi, false);
    }
    const float slo = ue4m3_scale((w.d >> (16u * u)) & 0xFFu);
    const float shi = ue4m3_scale((w.d >> (16u * u + 8u)) & 0xFFu);
    return da * (slo * (float) i_lo + shi * (float) i_hi);
}

// One-token NVFP4 gate/up: 8 lanes share one 256-value block (four 36-byte super blocks), so a lane owns
// 32 values = two 16-value groups of one super block, and a wave covers 4 consecutive blocks per step.
template <int RPW, int WAVES, int U>
__device__ __forceinline__ void kq_swiglu_nv_decode(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                                    const uint8_t * __restrict__ up, float * __restrict__ out,
                                                    uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                                    uint32_t publish_q8) {
    static_assert(RPW * WAVES == 32, "a workgroup owns one q8_1 block of outputs");
    constexpr uint32_t LPB = 8;   // lanes per 256-value weight block
    constexpr uint32_t BPW = 4;   // blocks per wave per step
    __shared__ float   result[32];

    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t sub       = lane & (LPB - 1u);
    const uint32_t nb        = K >> 8;
    const uint32_t row0      = blockIdx.x * 32u + wave * RPW;
    const size_t   row_bytes = (size_t) nb * 144u;  // 256 values = four 36-byte super blocks

    const uint8_t * g_rows = gate + (size_t) row0 * row_bytes;
    const uint8_t * u_rows = up + (size_t) row0 * row_bytes;
    const uint32_t  sb_off = 36u * (sub >> 1);        // this lane's super block inside a 256-value block
    const uint32_t  a_qs   = 16u + 32u * (sub & 3u);  // activations of values 32sub (lo) and 32sub+16 (hi)
    const uint32_t  a_ds   = 4u * (sub & 3u);         // (d, s) of the 32-value q8_1 block both groups sit in

    float acc_g[RPW] = {};
    float acc_u[RPW] = {};

    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += BPW * U) {
        Nvfp4Raw gw[U][RPW], uw[U][RPW];
        uint32_t alo[U][4], ahi[U][4], ads[U];
        bool     valid[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b  = b0 + k * BPW;
            valid[k]          = k == 0 || b < nb;
            const uint32_t bs = valid[k] ? b : b0;
            const uint8_t * ag = act + (size_t) (2u * bs + (sub >> 2)) * 144u;
            ads[k]             = *(const uint32_t *) (ag + a_ds);
            const uint4 al     = *(const uint4 *) (ag + a_qs);
            const uint4 ah     = *(const uint4 *) (ag + a_qs + 16u);
            alo[k][0] = al.x; alo[k][1] = al.y; alo[k][2] = al.z; alo[k][3] = al.w;
            ahi[k][0] = ah.x; ahi[k][1] = ah.y; ahi[k][2] = ah.z; ahi[k][3] = ah.w;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                nvfp4_load_unit(g_rows + r * row_bytes + (size_t) bs * 144u + sb_off, sub & 1u, gw[k][r]);
                nvfp4_load_unit(u_rows + r * row_bytes + (size_t) bs * 144u + sb_off, sub & 1u, uw[k][r]);
            }
        }
#pragma unroll
        for (int k = 0; k < U; ++k) {
            if (!valid[k]) {
                continue;
            }
            const float da = half_lo(ads[k]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                acc_g[r] += nv_lane_dot(gw[k][r], alo[k], ahi[k], da, sub & 1u);
                acc_u[r] += nv_lane_dot(uw[k][r], alo[k], ahi[k], da, sub & 1u);
            }
        }
    }

    kq_swiglu_store<RPW>(result, acc_g, acc_u, out, out_q8, publish_q8);
}

// Q2_0: one lane's 32 values = one half of an 18-byte block: the f16 block scale (bits 0..15 of d) and the
// 8 code bytes q (elements 0..15 in q.x, 16..31 in q.y).
struct Q2Lane {
    uint32_t d;
    uint2    q;
};

typedef uint2    q2_uint2_a2 __attribute__((aligned(2)));
typedef uint16_t q2_u16_a2 __attribute__((aligned(2)));

// blk: the 256-value group (four 18-byte blocks, 72 bytes); lane sub owns block sub / 2, half sub % 2. The
// blocks are only 2-byte aligned (gfx1151 under KFD runs with unaligned global access on).
__device__ __forceinline__ Q2Lane q2_lane_load(const uint8_t * blk, uint32_t sub) {
    const uint8_t * b = blk + 18u * (sub >> 1);
    Q2Lane          l;
    l.d = *(const q2_u16_a2 *) b;
    l.q = *(const q2_uint2_a2 *) (b + 2u + 8u * (sub & 1u));
    return l;
}

__device__ __forceinline__ float q2_lane_dot(const Q2Lane & w, const uint32_t (&alo)[4], const uint32_t (&ahi)[4],
                                             float da) {
    int i = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        i = __builtin_amdgcn_sudot4(true, (int) alo[k], true, (int) q2_0_signed_byte(w.q.x, k), i, false);
        i = __builtin_amdgcn_sudot4(true, (int) ahi[k], true, (int) q2_0_signed_byte(w.q.y, k), i, false);
    }
    return da * half_lo(w.d) * (float) i;
}

// One-token Q2_0 gate/up: the NVFP4 lane map (8 lanes per 256 values, a lane owns 32 values = one q8_1
// activation block), with 72-byte groups of four 18-byte blocks.
template <int RPW, int WAVES, int U>
__device__ __forceinline__ void kq_swiglu_q2_decode(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                                    const uint8_t * __restrict__ up, float * __restrict__ out,
                                                    uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N,
                                                    uint32_t publish_q8) {
    static_assert(RPW * WAVES == 32, "a workgroup owns one q8_1 block of outputs");
    constexpr uint32_t LPB = 8;   // lanes per 256-value weight group
    constexpr uint32_t BPW = 4;   // groups per wave per step
    __shared__ float   result[32];

    const uint32_t lane      = threadIdx.x & 31u;
    const uint32_t wave      = threadIdx.x >> 5;
    const uint32_t sub       = lane & (LPB - 1u);
    const uint32_t nb        = K >> 8;
    const uint32_t row0      = blockIdx.x * 32u + wave * RPW;
    const size_t   row_bytes = (size_t) nb * 72u;
    const uint32_t a_qs      = 16u + 32u * (sub & 3u);
    const uint32_t a_ds      = 4u * (sub & 3u);

    const uint8_t * g_rows = gate + (size_t) row0 * row_bytes;
    const uint8_t * u_rows = up + (size_t) row0 * row_bytes;

    float acc_g[RPW] = {};
    float acc_u[RPW] = {};

    for (uint32_t b0 = lane >> 3; b0 < nb; b0 += BPW * U) {
        Q2Lane   gw[U][RPW], uw[U][RPW];
        uint32_t alo[U][4], ahi[U][4], ads[U];
        bool     valid[U];
#pragma unroll
        for (int k = 0; k < U; ++k) {
            const uint32_t b  = b0 + k * BPW;
            valid[k]          = k == 0 || b < nb;
            const uint32_t bs = valid[k] ? b : b0;
            const uint8_t * ag = act + (size_t) (2u * bs + (sub >> 2)) * 144u;
            ads[k]             = *(const uint32_t *) (ag + a_ds);
            const uint4 al     = *(const uint4 *) (ag + a_qs);
            const uint4 ah     = *(const uint4 *) (ag + a_qs + 16u);
            alo[k][0] = al.x; alo[k][1] = al.y; alo[k][2] = al.z; alo[k][3] = al.w;
            ahi[k][0] = ah.x; ahi[k][1] = ah.y; ahi[k][2] = ah.z; ahi[k][3] = ah.w;
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                gw[k][r] = q2_lane_load(g_rows + r * row_bytes + (size_t) bs * 72u, sub);
                uw[k][r] = q2_lane_load(u_rows + r * row_bytes + (size_t) bs * 72u, sub);
            }
        }
#pragma unroll
        for (int k = 0; k < U; ++k) {
            if (!valid[k]) {
                continue;
            }
            const float da = half_lo(ads[k]);
#pragma unroll
            for (int r = 0; r < RPW; ++r) {
                acc_g[r] += q2_lane_dot(gw[k][r], alo[k], ahi[k], da);
                acc_u[r] += q2_lane_dot(uw[k][r], alo[k], ahi[k], da);
            }
        }
    }

    kq_swiglu_store<RPW>(result, acc_g, acc_u, out, out_q8, publish_q8);
}

}  // namespace

// Bindings: q8_1_x4 activation, gate weight, up weight, f32 output, q8_1_x4 output (unused when
// publish_q8 == 0). Parameters: input size K (multiple of 256), output size N (multiple of 32;
// of 128 when publish_q8), publish_q8 (0/1). Grid: N / 32 workgroups of 32 * WAVES threads.
#define DENSE_KQ_SWIGLU(NAME, GF, UF, RPW, WAVES, W, U)                                                             \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up, \
         float * __restrict__ out, uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N, uint32_t publish_q8) { \
        kq_swiglu_q8_decode<GF, UF, RPW, WAVES, W, U>(act, gate, up, out, out_q8, K, N, publish_q8);               \
    }

// NVFP4 (gate and up of the same model are both NVFP4): same shape as the K-quant kernels below.
#define DENSE_NV_SWIGLU(NAME, RPW, WAVES, U)                                                                        \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                        \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,        \
         float * __restrict__ out, uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N, uint32_t publish_q8) {     \
        kq_swiglu_nv_decode<RPW, WAVES, U>(act, gate, up, out, out_q8, K, N, publish_q8);                            \
    }

// Q2_0 (gate and up both Q2_0): the NVFP4 shape.
#define DENSE_Q2_SWIGLU(NAME, RPW, WAVES, U)                                                                        \
    extern "C" __global__ void __launch_bounds__(32 * WAVES)                                                        \
    HRX_SYM(NAME)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate, const uint8_t * __restrict__ up,        \
         float * __restrict__ out, uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N, uint32_t publish_q8) {     \
        kq_swiglu_q2_decode<RPW, WAVES, U>(act, gate, up, out, out_q8, K, N, publish_q8);                            \
    }

DENSE_Q2_SWIGLU(dense_q2_0_swiglu_q8_decode, 1, 32, 3)

// Chosen by a sweep on Qwen3 0.6B/4B/8B gate/up shapes (rows per wave 1..8, 8 or 16 lanes per
// block, 1..3 blocks per lane per step): one row of gate and up per wave, 32 waves, 3 blocks per
// step was fastest on all three (gfx1151).
DENSE_NV_SWIGLU(dense_nvfp4_swiglu_q8_decode, 1, 32, 3)
// Q4_K/Q4_K has its own geometry (launch_dense_q4k_swiglu in dispatch-hip-dense-swiglu.cpp must match
// Q44_WAVES): Q44_RPW rows per wave, Q44_WAVES waves, so several workgroups are resident per WGP and one
// workgroup's reduction/epilogue overlaps the next one's loads. When the row's block count is a multiple
// of BPW * Q44_U_WIDE (Qwen3.8 27B: K = 5120, nb = 20, U = 5) a lane issues all its blocks in one step
// with no idle slot. U, RPW and WAVES do not change the per-lane block order or the reduction order.
#ifndef Q44_RPW
#define Q44_RPW 2
#endif
#ifndef Q44_WAVES
#define Q44_WAVES 16
#endif
#ifndef Q44_U_WIDE
#define Q44_U_WIDE 5
#endif
#ifndef Q44_SEQ
#define Q44_SEQ 1
#endif
#ifndef Q44_U
#define Q44_U 3
#endif
#ifdef Q44_WPE
#define Q44_ATTR __attribute__((amdgpu_waves_per_eu(Q44_WPE)))
#else
#define Q44_ATTR
#endif
extern "C" __global__ void __launch_bounds__(32 * Q44_WAVES) Q44_ATTR
HRX_SYM(dense_q4k_swiglu_q8_decode)(const uint8_t * __restrict__ act, const uint8_t * __restrict__ gate,
                                    const uint8_t * __restrict__ up, float * __restrict__ out,
                                    uint8_t * __restrict__ out_q8, uint32_t K, uint32_t N, uint32_t publish_q8) {
    if ((K >> 8) % (4u * Q44_U_WIDE) == 0u) {
        kq_swiglu_q8_decode_rows<kQ4K, kQ4K, Q44_RPW, Q44_WAVES, 4, Q44_U_WIDE, Q44_SEQ != 0>(act, gate, up, out, out_q8, K, N, publish_q8);
    } else {
        kq_swiglu_q8_decode_rows<kQ4K, kQ4K, Q44_RPW, Q44_WAVES, 4, Q44_U, Q44_SEQ != 0>(act, gate, up, out, out_q8, K, N, publish_q8);
    }
}
DENSE_KQ_SWIGLU(dense_q5k_swiglu_q8_decode, kQ5K, kQ5K, 1, 32, 4, 3)
DENSE_KQ_SWIGLU(dense_q4k_q5k_swiglu_q8_decode, kQ4K, kQ5K, 1, 32, 4, 3)
DENSE_KQ_SWIGLU(dense_q5k_q4k_swiglu_q8_decode, kQ5K, kQ4K, 1, 32, 4, 3)
