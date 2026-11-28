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

// Decode tail of a MoE block with a gated shared expert (qwen35moe / qwen3next), one token:
//
//   out[r] = ((sum_k w[k] * E[r, k]) + sigmoid(g) * dot(Wd[r, :], a)) + R[r]
//
// E: routed expert outputs [n_embd, n_used] (MUL_MAT_ID down), w: route weights [n_used],
// a: shared-expert SwiGLU activation [k_shared], Wd: shared-expert down weight (Q8_0 GGUF blocks,
// [n_embd rows of k_shared]), g: shared-expert gate logit (1 value), R: residual [n_embd].
// It replaces the weight MUL, the n_used-1 expert ADDs, the shared down MUL_MAT, the SIGMOID,
// the gate MUL and the two ADDs (13 dispatches per layer for 8 experts).
// The expert sum keeps ggml's order ((w0 e0 + w1 e1) + w2 e2) + ... with separate rounding
// (no contraction) so the routed part matches the unfused graph bit for bit.
//
// One wave32 per output row, 8 rows per 256-thread workgroup. A lane takes half a Q8_0 block
// (16 codes): k_shared / 16 units per row, strided over the 32 lanes.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {

constexpr uint32_t kRowsPerGroup = 8;
constexpr uint32_t kQ8BlockBytes = 34;  // f16 scale + 32 int8 codes

__device__ inline float q8_half_block_dot(const uint8_t * block, uint32_t half, const float * a) {
    const uint16_t * p     = reinterpret_cast<const uint16_t *>(block);  // 2-byte aligned
    const float      scale = static_cast<float>(__builtin_bit_cast(_Float16, p[0]));
    const uint16_t * codes = p + 1 + half * 8;
    float            sum   = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint16_t two = codes[i];
        sum += static_cast<float>(static_cast<int8_t>(two & 0xff)) * a[2 * i];
        sum += static_cast<float>(static_cast<int8_t>(two >> 8)) * a[2 * i + 1];
    }
    return sum * scale;
}

}  // namespace

// flags bit 0: E is unweighted (multiply by w); bit 1: add the residual R.
extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(q36_moe_tail_q8_0_f32)(const float * __restrict__ experts, const float * __restrict__ weights,
                      const float * __restrict__ shared_act, const uint8_t * __restrict__ shared_down,
                      const float * __restrict__ shared_gate, const float * __restrict__ residual,
                      float * __restrict__ out, uint32_t n_embd, uint32_t n_used, uint32_t k_shared,
                      uint32_t flags) {
    const uint32_t lane = threadIdx.x & 31u;
    const uint32_t row  = blockIdx.x * kRowsPerGroup + (threadIdx.x >> 5);
    if (row >= n_embd) {
        return;
    }
    const uint32_t  blocks = k_shared / 32u;
    const uint8_t * wrow   = shared_down + static_cast<size_t>(row) * blocks * kQ8BlockBytes;
    float           sum    = 0.0f;
    for (uint32_t unit = lane; unit < blocks * 2u; unit += 32u) {
        const uint32_t b    = unit >> 1;
        const uint32_t half = unit & 1u;
        float          a[16];
        const float4 * a4 = reinterpret_cast<const float4 *>(shared_act + b * 32u + half * 16u);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = a4[i];
            a[4 * i + 0]   = v.x;
            a[4 * i + 1]   = v.y;
            a[4 * i + 2]   = v.z;
            a[4 * i + 3]   = v.w;
        }
        sum += q8_half_block_dot(wrow + b * kQ8BlockBytes, half, a);
    }
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_xor(sum, offset, 32);
    }
    if (lane != 0) {
        return;
    }
    const bool weighted = (flags & 1u) != 0;
    float      moe      = weighted ? __fmul_rn(experts[row], weights[0]) : experts[row];
    for (uint32_t k = 1; k < n_used; ++k) {
        const float e = experts[static_cast<size_t>(k) * n_embd + row];
        moe           = __fadd_rn(moe, weighted ? __fmul_rn(e, weights[k]) : e);
    }
    const float gate   = 1.0f / (1.0f + expf(-shared_gate[0]));
    float       result = __fadd_rn(moe, __fmul_rn(sum, gate));
    if ((flags & 2u) != 0) {
        result = __fadd_rn(result, residual[row]);
    }
    out[row] = result;
}
