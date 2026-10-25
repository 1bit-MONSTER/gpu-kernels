// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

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

#endif  // HRX_Q2_0_DECODE_H
