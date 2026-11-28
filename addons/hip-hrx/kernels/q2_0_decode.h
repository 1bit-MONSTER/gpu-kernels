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

// Q2_0 weight block codec, shared by the HIP kernels here that take Q2_0 weights and by their unit test
// (tools/test-q2_0.hip), so the test runs the shipped code.
//
// ggml type GGML_TYPE_Q2_0 / HRX weight-format id 42, `block_q2_0`: 18 bytes per 64 values - an f16 scale d,
// then qs[16] of 2-bit codes. Element j is bits 2 (j % 4) of qs[j / 4]; its value is d * (code - 1), i.e.
// one of -d, 0, d, 2d (signed, no offset term). 18-byte blocks are only 2-byte aligned: a row of an even
// block count starts 4-byte aligned, and inside it the blocks alternate 4-aligned / 2 mod 4.

#ifndef HRX_Q2_0_DECODE_H
#define HRX_Q2_0_DECODE_H

#include <hip/hip_runtime.h>
#include <stdint.h>

#define HRX_Q2_0_BLOCK_BYTES 18u  // one 64-value block
#define HRX_Q2_0_BLOCK       64u

// One code byte (four elements) -> its four 2-bit codes, one per byte (0..3), element order kept: byte b of
// the result is element 4i + b when x is qs[i].
static __device__ __forceinline__ uint32_t q2_0_spread(uint32_t x) {
    x &= 0xFFu;
    return (x | (x << 6) | (x << 12) | (x << 18)) & 0x03030303u;
}

// Four codes (one per byte, 0..3) -> the four signed values code - 1 as int8 (-1, 0, 1, 2), for the
// kernels that dot the codes as int8 (v_dot4).
static __device__ __forceinline__ uint32_t q2_0_signed(uint32_t codes) {
    return __builtin_amdgcn_perm(0u, 0x020100FFu, codes);
}

// Byte i of the dword q (one qs byte, four elements) -> four signed int8 values.
static __device__ __forceinline__ uint32_t q2_0_signed_byte(uint32_t q, uint32_t i) {
    return q2_0_signed(q2_0_spread(q >> (8u * i)));
}

// Ternary 2-bit rows (t2 / pq2) only; Q2_0 keeps q2_0_signed_byte above. One code dword x (16 elements,
// element 4w + k at bits 8w + 2k) -> out[w] = the signed values code - 1 of elements 4w..4w+3, byte k =
// element 4w + k (the same words as q2_0_signed_byte(x, w)). One v_perm puts code byte w in byte 0 and its
// high nibble (from x >> 4) in byte 2; y | y << 6 then lands element 4w + k in bits 8k..8k+1 (byte 0 and 2
// keep 4w, 4w+2, bits 6..7 of byte 0 and 2 take 4w+1, 4w+3 into bytes 1 and 3), the mask clears the rest,
// and the q2_0_signed table maps code -> code - 1: 4 VALU per word plus one shared shift (17 per 16 values,
// the generic spread + perm path takes ~30).
static __device__ __forceinline__ void tq2_decode16(uint32_t x, uint32_t out[4]) {
    const uint32_t x4 = x >> 4;
#pragma unroll
    for (uint32_t w = 0; w < 4; ++w) {
        // byte b of perm(hi, lo, sel) is byte sel.b of {hi, lo} (0..3: lo, 4..7: hi, 0x0C: zero)
        const uint32_t y = __builtin_amdgcn_perm(x4, x, 0x0C000C00u | (w << 0) | ((4u + w) << 16));
        out[w]           = q2_0_signed(((y << 6) | y) & 0x03030303u);
    }
}

// ---- Ternary 2-bit rows (t2 / pq2) only: one-token (T == 1) streaming load primitives. ----
// Raw buffer loads: a wave-uniform resource (SGPRs) per stream, the lane's fixed byte offset in voffset and the
// step's wave-uniform offset in soffset, so a step costs no address VALU and no per-lane 64-bit address.
// TQ2_W_AUX is the cache policy of the read-once weight stream only (bit 0 glc, bit 1 slc, bit 2 dlc); the
// activation, which every wave re-reads, always takes the default policy (0).
#ifndef TQ2_W_AUX
#define TQ2_W_AUX 0
#endif

// A buffer resource over [p, p + 4 GiB) (gfx11 raw buffer: stride 0, no swizzle, the flags the kqt t16 loads use).
// p must be the same on every lane of the wave: readfirstlane pins it to SGPRs (a resource the compiler cannot
// prove uniform turns every load into a waterfall loop).
static __device__ __forceinline__ __amdgpu_buffer_rsrc_t tq2_rsrc(const void * p) {
    const uint64_t v  = (uint64_t) (uintptr_t) p;
    const uint32_t lo = __builtin_amdgcn_readfirstlane((uint32_t) v);
    const uint32_t hi = __builtin_amdgcn_readfirstlane((uint32_t) (v >> 32));
    return __builtin_amdgcn_make_buffer_rsrc((void *) (((uint64_t) hi << 32) | lo), (short) 0, (int) 0xFFFFFFFF,
                                             0x31004000);
}

static __device__ __forceinline__ uint2 tq2_ld_w64(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    typedef uint32_t v2u __attribute__((ext_vector_type(2)));
    const v2u v = __builtin_bit_cast(v2u, __builtin_amdgcn_raw_buffer_load_b64(r, (int) voff, (int) soff, TQ2_W_AUX));
    return make_uint2(v.x, v.y);
}

// One dword at a 2-byte aligned weight address (the lane's f16 scale in its low half).
static __device__ __forceinline__ uint32_t tq2_ld_w32(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, (int) voff, (int) soff, TQ2_W_AUX);
}

// 12 bytes at a 2-byte aligned weight address.
static __device__ __forceinline__ uint3 tq2_ld_w96(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    typedef uint32_t v3u __attribute__((ext_vector_type(3)));
    const v3u v = __builtin_bit_cast(v3u, __builtin_amdgcn_raw_buffer_load_b96(r, (int) voff, (int) soff, TQ2_W_AUX));
    return make_uint3(v.x, v.y, v.z);
}

// Wide variant: lane s reads 12 bytes that hold its 8 code bytes, and lane 0 / lane 4 of each 8-lane block group
// also gets the group's f16 scale(s) in the same load, so each row costs one weight VMEM per lane and step
// (instead of the codes plus a scale load that 8 lanes repeat):
//   t2  (d0 d1 codes[64]):       load at 8s:            w.x = d0|d1 on lane s = 0, codes = w.y, w.z
//   pq2 (d qs[32] d qs[32]):     load at 34(s/4) + 8(s%4): w.x low half = d on lanes s%4 = 0, the codes start
//                                at byte 2 (two v_alignbit)
// The scale then comes from that lane with one v_permlane16 (lanes of a 16-lane row pick lane 0/8 for t2,
// 0/4/8/12 for pq2) and the lane's half of it.
static __device__ __forceinline__ uint32_t tq2_t2_wide_off(uint32_t s) { return 8u * s; }
static __device__ __forceinline__ uint32_t tq2_pq2_wide_off(uint32_t s) { return 34u * (s >> 2) + 8u * (s & 3u); }

static __device__ __forceinline__ void tq2_t2_wide_split(uint3 w, uint32_t s, uint2 & q, uint32_t & d) {
    q.x                  = w.y;
    q.y                  = w.z;
    const uint32_t dd    = __builtin_amdgcn_permlane16(w.x, w.x, 0x00000000u, 0x88888888u, false, false);
    d                    = (s & 4u) ? (dd >> 16) : dd;  // low half: the lane's f16 scale
}

static __device__ __forceinline__ void tq2_pq2_wide_split(uint3 w, uint2 & q, uint32_t & d) {
    q.x = __builtin_amdgcn_alignbit(w.y, w.x, 16);
    q.y = __builtin_amdgcn_alignbit(w.z, w.y, 16);
    d   = __builtin_amdgcn_permlane16(w.x, w.x, 0x44440000u, 0xCCCC8888u, false, false);  // low half: d
}

static __device__ __forceinline__ uint4 tq2_ld_a128(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    const auto v = __builtin_amdgcn_raw_buffer_load_b128(r, (int) voff, (int) soff, 0);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

static __device__ __forceinline__ uint32_t tq2_ld_a32(__amdgpu_buffer_rsrc_t r, uint32_t voff, uint32_t soff) {
    return __builtin_amdgcn_raw_buffer_load_b32(r, (int) voff, (int) soff, 0);
}

// Byte offsets of lane s's f16 group scale and 8 code bytes inside a 68-byte t2 block (d0, d1, codes[64]) or a
// 68-byte pq2 block pair (two of d, qs[32]).
static __device__ __forceinline__ uint32_t tq2_t2_scale_off(uint32_t s) { return 2u * (s >> 2); }
static __device__ __forceinline__ uint32_t tq2_t2_code_off(uint32_t s) { return 4u + 8u * s; }
static __device__ __forceinline__ uint32_t tq2_pq2_scale_off(uint32_t s) { return 34u * (s >> 2); }
static __device__ __forceinline__ uint32_t tq2_pq2_code_off(uint32_t s) { return 34u * (s >> 2) + 2u + 8u * (s & 3u); }

#endif  // HRX_Q2_0_DECODE_H
