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

#endif  // HRX_Q2_0_DECODE_H
