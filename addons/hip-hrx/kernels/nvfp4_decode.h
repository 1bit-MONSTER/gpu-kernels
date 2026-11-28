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

// NVFP4 weight block codec, shared by every HIP kernel here that takes NVFP4 weights and by their
// unit tests (so a test runs the shipped code, not a copy of it).
//
// ggml type 40 / HRX weight-format id 43, `block_nvfp4`: 36 bytes per 64 values - d[4], one UE4M3 scale
// per 16-value group, then qs[32] of packed e2m1 nibbles. Group s (0..3) owns qs[8s .. 8s + 8) and
// element j (0..7) of the group is the LOW nibble of qs[8s + j], element j + 8 the HIGH nibble.
// 36 bytes = 9 dwords, so rows and blocks stay 4-byte aligned (unlike MXFP4's 17-byte blocks).
//
// Values are the shared e2m1 table kvalues_fp4 = 2 x e2m1 = {0,1,2,3,4,6,8,12} with sign, and
// ggml_ue4m3_to_fp32 returns HALF the decoded scale, which cancels that doubling - reproduce both or
// the result is out by 2x (see ue4m3_scale below).

#ifndef HRX_NVFP4_DECODE_H
#define HRX_NVFP4_DECODE_H

#include <hip/hip_runtime.h>
#include <stdint.h>

typedef _Float16 hrx_half16 __attribute__((ext_vector_type(16)));
typedef uint32_t hrx_u32x8 __attribute__((ext_vector_type(8)));

#define HRX_NVFP4_BLOCK_BYTES 36u  // one 64-value super block, 4-byte aligned
#define HRX_NVFP4_GROUP       16u  // values per group scale
#define HRX_NVFP4_SUPER       (4u * HRX_NVFP4_GROUP)

// One 32-value unit of one weight row, i.e. two adjacent 16-value groups: the unit a WMMA pair of
// 16-wide K fragments consumes. `kb` is the row's 32-wide block index, so u = kb & 1 picks the pair
// (groups 2u, 2u + 1) and the code bytes start at qs[16u]. `d` holds both scale bytes, d[2u] in bits
// 0..7 and d[2u + 1] in bits 8..15.
struct Nvfp4Raw {
    uint4    q;
    uint32_t d;
};

static __device__ __forceinline__ void nvfp4_load_unit(const uint8_t * row, uint32_t kb, Nvfp4Raw & r) {
    const uint8_t * sb = row + (size_t) (kb >> 1) * HRX_NVFP4_BLOCK_BYTES;
    r.d = *(const uint32_t *) sb;
    r.q = *(const uint4 *) (sb + 4 + HRX_NVFP4_GROUP * (kb & 1));
}

// 16 code bytes -> the two group fragments as exact f16 integers (the e2m1 table x2, -12..12): byte
// LUT of the f16 high bytes (0 1 2 3 | 4 6 8 12), the sign bit of each nibble ORed in as bit 7, low
// bytes zero. Elements 0..7 of a group are its low nibbles, 8..15 its high nibbles.
static __device__ __forceinline__ void nvfp4_codes(const uint4 & qv, hrx_half16 & o0, hrx_half16 & o1) {
    const uint32_t q[4] = { qv.x, qv.y, qv.z, qv.w };
    hrx_u32x8      h[2];
    #pragma unroll
    for (int g = 0; g < 2; ++g) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint32_t w  = q[2 * g + i];
            const uint32_t lo = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, w & 0x07070707u) | ((w << 4) & 0x80808080u);
            const uint32_t hi = __builtin_amdgcn_perm(0x4A484644u, 0x42403C00u, (w >> 4) & 0x07070707u) | (w & 0x80808080u);
            h[g][2 * i]         = __builtin_amdgcn_perm(0u, lo, 0x010C000Cu);
            h[g][2 * i + 1]     = __builtin_amdgcn_perm(0u, lo, 0x030C020Cu);
            h[g][4 + 2 * i]     = __builtin_amdgcn_perm(0u, hi, 0x010C000Cu);
            h[g][4 + 2 * i + 1] = __builtin_amdgcn_perm(0u, hi, 0x030C020Cu);
        }
    }
    o0 = __builtin_bit_cast(hrx_half16, h[0]);
    o1 = __builtin_bit_cast(hrx_half16, h[1]);
}

// Four 4-bit codes (one per byte) to four int8 values of the same table (kvalues_fp4 as signed bytes),
// for the kernels that dot the codes as int8 (v_dot4) instead of building f16 fragments. v_perm picks
// within each half of the 16-entry table, bit 3 of the code picks the half.
static __device__ __forceinline__ uint32_t nvfp4_code_bytes(uint32_t idx) {
    const uint32_t sel  = idx & 0x07070707u;
    const uint32_t lo   = __builtin_amdgcn_perm(0x0C080604u, 0x03020100u, sel);  // 0 1 2 3 | 4 6 8 12
    const uint32_t hi   = __builtin_amdgcn_perm(0xF4F8FAFCu, 0xFDFEFF00u, sel);  // 0 -1 -2 -3 | -4 -6 -8 -12
    const uint32_t mask = ((idx >> 3) & 0x01010101u) * 0xFFu;
    return (hi & mask) | (lo & ~mask);
}

// ggml_ue4m3_to_fp32: 0 for 0x00 and 0x7F, man/1024 for exp 0 (subnormal), else (1 + man/8) * 2^(exp-7)
// halved. A normal's halved value is just the f32 bit pattern of 1.man * 2^(exp-8).
static __device__ __forceinline__ float ue4m3_scale(uint32_t e) {
    const uint32_t exp = (e >> 3) & 0xFu;  // 4 bits: bit 7 of the byte is ignored, as in ggml
    const uint32_t man = e & 7u;
    const float    nrm = __builtin_bit_cast(float, ((exp + 119u) << 23) | (man << 20));
    const float    sbn = (float) man * 0.0009765625f;  // man / 1024
    return (e == 0x7Fu) ? 0.0f : (exp ? nrm : sbn);
}

#endif  // HRX_NVFP4_DECODE_H
