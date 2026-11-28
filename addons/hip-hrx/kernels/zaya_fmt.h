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

// Weight formats for the ZAYA1 one-token kernels besides Q4_K / Q6_K (zaya_qkv_decode.hip,
// zaya_decode_dense.hip, zaya_router_decode.hip, moe_top1_q8.hip): Q8_0, Q4_0 and IQ4_XS rows, unmodified
// GGUF blocks. The kernels walk a row in 256-value superblocks with eight lanes per superblock; for these
// formats lane j takes values 32 j .. 32 j + 31:
//
//   Q8_0    272 bytes per 256 values: eight 34-byte blocks (f16 d, 32 int8), lane j = block j
//   Q4_0    144 bytes: eight 18-byte blocks (f16 d, 16 bytes: value i low nibble, value i + 16 high), code - 8
//   IQ4_XS  136 bytes: f16 d, u16 scales_h, 4 bytes scales_l, 128 code bytes (16 per 32-value sub-block,
//           value i low nibble, i + 16 high), kvalues_iq4nl[code] * d * (6-bit scale - 32)
//
// A lane's values come as 2 x 4 words of four signed bytes: lo = values 32 j + 0..15, hi = 32 j + 16..31,
// times one f32 scale. Q8_0 and Q4_0 blocks are only 2-byte aligned (read as aligned dwords + funnel shift).

#pragma once

#include <hip/hip_runtime.h>
#include <stdint.h>

namespace zfmt {

constexpr int kQ80   = 100;
constexpr int kQ40   = 101;
constexpr int kIQ4XS = 102;

template <int F> constexpr uint32_t superblock_bytes() {
    return F == kQ80 ? 272u : F == kQ40 ? 144u : 136u;
}

__device__ __forceinline__ float f16_lo(uint32_t w) {
    return (float) __builtin_bit_cast(_Float16, (uint16_t) (w & 0xFFFFu));
}

// 16 bytes at a 2-byte aligned address
__device__ __forceinline__ uint4 load16_a2(const uint8_t * p) {
    const uintptr_t  a = (uintptr_t) p;
    const uint32_t * w = (const uint32_t *) (a & ~(uintptr_t) 3);
    if ((a & 2u) == 0) {
        return make_uint4(w[0], w[1], w[2], w[3]);
    }
    const uint32_t w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3], w4 = w[4];
    return make_uint4(__builtin_amdgcn_alignbit(w1, w0, 16), __builtin_amdgcn_alignbit(w2, w1, 16),
                      __builtin_amdgcn_alignbit(w3, w2, 16), __builtin_amdgcn_alignbit(w4, w3, 16));
}

// kvalues_iq4nl as signed bytes, four per word; four 4-bit indices (one per byte) -> four code-book bytes
constexpr uint32_t kIQ4T0 = 0xBFAD9881u;  // -127 -104  -83  -65
constexpr uint32_t kIQ4T1 = 0xF6EADDCFu;  //  -49  -35  -22  -10
constexpr uint32_t kIQ4T2 = 0x26190D01u;  //    1   13   25   38
constexpr uint32_t kIQ4T3 = 0x71594535u;  //   53   69   89  113

__device__ __forceinline__ uint32_t iq4_lookup(uint32_t idx) {
    const uint32_t sel  = idx & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(kIQ4T1, kIQ4T0, sel);
    const uint32_t hi   = __builtin_amdgcn_perm(kIQ4T3, kIQ4T2, sel);
    const uint32_t mask = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (hi & mask) | (lo & ~mask);
}

// four nibbles 0..15 (one per byte) -> four signed bytes nibble - 8 (no carry between bytes)
__device__ __forceinline__ uint32_t q4_0_signed(uint32_t n) {
    return (n + 0x78787878u) ^ 0x80808080u;
}

// The raw bytes lane j reads from one superblock (issued early, decoded later).
struct Raw {
    uint4    q;    // Q8_0: values 0..15 / Q4_0, IQ4_XS: the 16 code bytes
    uint4    q2;   // Q8_0: values 16..31
    uint32_t h0;   // Q8_0 / Q4_0: d (low half); IQ4_XS: d | scales_h << 16
    uint32_t h1;   // IQ4_XS: scales_l
};

template <int F> __device__ __forceinline__ Raw load_raw(const uint8_t * sb, uint32_t j) {
    Raw r;
    if constexpr (F == kQ80) {
        const uint8_t * b = sb + 34u * j;
        r.h0              = *(const uint16_t *) b;
        r.q               = load16_a2(b + 2u);
        r.q2              = load16_a2(b + 18u);
        r.h1              = 0u;
    } else if constexpr (F == kQ40) {
        const uint8_t * b = sb + 18u * j;
        r.h0              = *(const uint16_t *) b;
        r.q               = load16_a2(b + 2u);
        r.q2              = make_uint4(0u, 0u, 0u, 0u);
        r.h1              = 0u;
    } else {
        const uint2 hdr = *(const uint2 *) sb;
        r.h0            = hdr.x;
        r.h1            = hdr.y;
        r.q             = *(const uint4 *) (sb + 8u + 16u * j);
        r.q2            = make_uint4(0u, 0u, 0u, 0u);
    }
    return r;
}

struct Lane {
    uint32_t lo[4], hi[4];  // signed bytes
    float    d;
};

template <int F> __device__ __forceinline__ Lane unpack(const Raw & r, uint32_t j) {
    Lane           l;
    const uint32_t q[4] = { r.q.x, r.q.y, r.q.z, r.q.w };
    if constexpr (F == kQ80) {
        const uint32_t h[4] = { r.q2.x, r.q2.y, r.q2.z, r.q2.w };
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q[w];
            l.hi[w] = h[w];
        }
        l.d = f16_lo(r.h0);
    } else if constexpr (F == kQ40) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = q4_0_signed(q[w] & 0x0F0F0F0Fu);
            l.hi[w] = q4_0_signed((q[w] >> 4) & 0x0F0F0F0Fu);
        }
        l.d = f16_lo(r.h0);
    } else {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            l.lo[w] = iq4_lookup(q[w] & 0x0F0F0F0Fu);
            l.hi[w] = iq4_lookup((q[w] >> 4) & 0x0F0F0F0Fu);
        }
        const uint32_t sh = r.h0 >> 16;                         // scales_h
        const uint32_t sl = (r.h1 >> (8u * (j >> 1))) & 0xFFu;  // scales_l[j / 2]
        const int32_t  ls = (int32_t) (((sl >> (4u * (j & 1u))) & 15u) | (((sh >> (2u * j)) & 3u) << 4));
        l.d               = f16_lo(r.h0) * (float) (ls - 32);
    }
    return l;
}

__device__ __forceinline__ float sbyte(uint32_t w, int k) {
    return (float) (int32_t) (int8_t) (uint8_t) (w >> (8 * k));
}

// Lane j's 32 values against f32 x of the superblock (x points at value 0 of the superblock).
template <int F> __device__ __forceinline__ float dot_f32(const Raw & r, const float * x, uint32_t j) {
    const Lane     l   = unpack<F>(r, j);
    const float4 * xl4 = (const float4 *) (x + 32u * j);
    const float4 * xh4 = (const float4 *) (x + 32u * j + 16u);
    float          s   = 0.0f;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        const float4 a = xl4[w];
        const float4 e = xh4[w];
        s += sbyte(l.lo[w], 0) * a.x + sbyte(l.lo[w], 1) * a.y + sbyte(l.lo[w], 2) * a.z + sbyte(l.lo[w], 3) * a.w;
        s += sbyte(l.hi[w], 0) * e.x + sbyte(l.hi[w], 1) * e.y + sbyte(l.hi[w], 2) * e.z + sbyte(l.hi[w], 3) * e.w;
    }
    return l.d * s;
}

// Lane j's 32 values against the block_q8_1_x4 activation of the superblock (act = its two 144-byte
// records: halves d0 s0 .. d3 s3, then 128 int8): q8_1 group j holds values 32 j .. 32 j + 31.
template <int F> __device__ __forceinline__ float dot_q8(const Raw & r, const uint8_t * act, uint32_t j) {
    const Lane      l   = unpack<F>(r, j);
    const uint8_t * grp = act + (j >> 2) * 144u;
    const uint32_t  sub = j & 3u;
    const float     da  = f16_lo(*(const uint32_t *) (grp + 4u * sub));
    const uint4     a0  = *(const uint4 *) (grp + 16u + 32u * sub);
    const uint4     a1  = *(const uint4 *) (grp + 16u + 32u * sub + 16u);
    const uint32_t  al[4] = { a0.x, a0.y, a0.z, a0.w };
    const uint32_t  ah[4] = { a1.x, a1.y, a1.z, a1.w };
    int             i = 0;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        i = __builtin_amdgcn_sudot4(true, (int) al[w], true, (int) l.lo[w], i, false);
        i = __builtin_amdgcn_sudot4(true, (int) ah[w], true, (int) l.hi[w], i, false);
    }
    return l.d * da * (float) i;
}

}  // namespace zfmt
