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

// NVFP4 arithmetic smoke test (ryzen, gfx1201). Compares the add-on's NVFP4 unit - the dequant + dot4
// path the MoE decode kernel uses - against the CPU backend's ggml_vec_dot_nvfp4_q8_0 arithmetic,
// reproduced verbatim from ggml/src/ggml-cpu/quants.c and ggml_ue4m3_to_fp32.
//
// Build: ~/therock-gfx1201/bin/amdclang++ -x hip --offload-arch=gfx1201 -O2 -std=c++17 test-nvfp4.hip -o test-nvfp4
// Run:   ./test-nvfp4
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "moe_decode_mmid.hip"   // moe_decode::NVFP4::unit(), MXFP4::lookup(), dot_ss(), ld32()

#define HIP_CHECK(x)                                                                                               \
    do {                                                                                                           \
        hipError_t e_ = (x);                                                                                       \
        if (e_ != hipSuccess) {                                                                                    \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));                 \
            std::exit(1);                                                                                          \
        }                                                                                                          \
    } while (0)

// ggml_ue4m3_to_fp32 (ggml/src/ggml-impl.h)
static float cpu_ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int   exp = (x >> 3) & 0xF;
    const int   man = x & 0x7;
    const float raw = exp == 0 ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

struct BlockNVFP4 {
    uint8_t d[4];    // UE4M3 per 16-value group
    uint8_t qs[32];  // e2m1 nibbles, 8 bytes per group
};
static_assert(sizeof(BlockNVFP4) == 36, "nvfp4 block is 36 bytes");

static const int8_t kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

// One 32-value unit of the reference dot, exactly as ggml_vec_dot_nvfp4_q8_0_generic accumulates it:
// sub-block s covers positions 16s..16s+15 of the unit, byte j of the group gives position j (low nibble)
// and position j + 8 (high nibble), and the q8_0 scale dy is unity here (the kernel takes s_d[u]).
static double ref_unit(const BlockNVFP4 & blk, const int8_t * yq, uint32_t u) {
    const uint32_t  g   = 2u * (u & 1u);
    const uint8_t * qs  = blk.qs + 8u * g;
    const int8_t *  row = yq + u * 32;
    double          sum = 0.0;
    for (uint32_t s = 0; s < 2; ++s) {
        const float d = cpu_ue4m3_to_fp32(blk.d[g + s]);
        int         acc = 0;
        for (uint32_t j = 0; j < 8; ++j) {
            const uint8_t qv = qs[8u * s + j];
            acc += (int) row[s * 16 + j] * (int) kvalues_fp4[qv & 0xF];
            acc += (int) row[s * 16 + 8 + j] * (int) kvalues_fp4[qv >> 4];
        }
        sum += (double) d * (double) acc;
    }
    return sum;
}

__global__ void kernel_units(const uint8_t * blk, const uint32_t * s_q, const float * s_d, float * out,
                             uint32_t units) {
    const uint32_t u = blockIdx.x * blockDim.x + threadIdx.x;
    if (u < units) {
        out[u] = moe_decode::NVFP4::unit(blk, u, s_q, s_d);
    }
}

int main() {
    std::mt19937 rng(12345);
    const uint32_t k = 64, units = k / 32;

    // scale bytes: both specials (0x00, 0x7F), a subnormal group (exp 0), and normals across the range
    const uint8_t scales[] = { 0x00, 0x7F, 0x01, 0x07, 0x38, 0x40, 0x48, 0x50, 0x60, 0x70 };

    int    cases = 0, bad = 0;
    double worst_abs = 0.0, worst_rel = 0.0;

    std::vector<int8_t>   yq(k);
    std::vector<uint32_t> dq(k / 4);
    std::vector<float>    dd(k / 32, 1.0f);

    for (uint8_t s0 : scales) {
        for (int trial = 0; trial < 4; ++trial) {
            BlockNVFP4 blk{};
            for (int i = 0; i < 4; ++i) {
                blk.d[i] = scales[rng() % (sizeof(scales))];
            }
            blk.d[0] = s0;
            for (int i = 0; i < 32; ++i) {
                blk.qs[i] = (uint8_t) (rng() & 0xFF);
            }
            for (uint32_t i = 0; i < k; ++i) {
                yq[i] = (int8_t) ((int) (rng() % 255) - 127);
            }
            std::memcpy(dq.data(), yq.data(), k);

            uint8_t *  dblk = nullptr;
            uint32_t * dsq  = nullptr;
            float *    dsd  = nullptr;
            float *    dout = nullptr;
            HIP_CHECK(hipMalloc(&dblk, sizeof(BlockNVFP4)));
            HIP_CHECK(hipMalloc(&dsq, dq.size() * sizeof(uint32_t)));
            HIP_CHECK(hipMalloc(&dsd, dd.size() * sizeof(float)));
            HIP_CHECK(hipMalloc(&dout, units * sizeof(float)));
            HIP_CHECK(hipMemcpy(dblk, &blk, sizeof(blk), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dsq, dq.data(), dq.size() * sizeof(uint32_t), hipMemcpyHostToDevice));
            HIP_CHECK(hipMemcpy(dsd, dd.data(), dd.size() * sizeof(float), hipMemcpyHostToDevice));
            kernel_units<<<1, units>>>(dblk, dsq, dsd, dout, units);
            HIP_CHECK(hipDeviceSynchronize());
            float got[2] = { 0.0f, 0.0f };
            HIP_CHECK(hipMemcpy(got, dout, units * sizeof(float), hipMemcpyDeviceToHost));
            HIP_CHECK(hipFree(dblk)); HIP_CHECK(hipFree(dsq)); HIP_CHECK(hipFree(dsd)); HIP_CHECK(hipFree(dout));

            for (uint32_t u = 0; u < units; ++u) {
                const double ref  = ref_unit(blk, yq.data(), u);
                const double diff = std::fabs((double) got[u] - ref);
                const double rel  = ref != 0.0 ? diff / std::fabs(ref) : diff;
                ++cases;
                worst_abs = std::max(worst_abs, diff);
                worst_rel = std::max(worst_rel, rel);
                if (diff > 1e-3 + 1e-3 * std::fabs(ref)) {
                    ++bad;
                    std::printf("MISMATCH d=0x%02x unit=%u got=%a ref=%a diff=%g\n", s0, u, got[u], ref, diff);
                }
            }
        }
    }
    std::printf("NVFP4 unit vs CPU reference: %d comparisons, %d mismatches, worst abs %.3e, worst rel %.3e\n",
                cases, bad, worst_abs, worst_rel);
    return bad == 0 ? 0 : 1;
}
