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

// test-nvfp4-blocks: the NVFP4 block decode of the prefill GEMM against ggml's own dequantizer.
//
//   amdclang++ -x hip -std=c++17 --offload-arch=<arch> -O2 test-nvfp4-blocks.hip -o test-nvfp4-blocks
//
// #includes kernels/nvfp4_decode.h, so it runs the shipped decode (nvfp4_load_unit, nvfp4_codes,
// ue4m3_scale) and not a copy of it. The kernel is fed random 64-value super blocks - scale bytes
// covering both specials (0x00, 0x7F), subnormal, smallest and largest normals, every nibble value
// 0..15, and random - and writes each decoded value; the host compares against dequantize_row_nvfp4
// reproduced from ggml (ggml_ue4m3_to_fp32, kvalues_fp4, group/element order) in double.

#include "kernels/nvfp4_decode.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

// ggml: kvalues_fp4 (2 x e2m1) and ggml_ue4m3_to_fp32, verbatim from the fork's ggml-common.h /
// ggml-impl.h. Copyright (c) 2023-2026 The ggml authors. MIT License.
static const int kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static double ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    const double raw = exp == 0 ? std::ldexp((double) man, -9) : std::ldexp(1.0 + man / 8.0, exp - 7);
    return raw * 0.5;
}

// One super block decoded into 64 f32 values, as ggml's dequantize_row_nvfp4 orders them.
static void cpu_dequant(const uint8_t * blk, int64_t n_super, float * out) {
    for (int64_t i = 0; i < n_super; ++i) {
        const uint8_t * d  = blk + i * HRX_NVFP4_BLOCK_BYTES;
        const uint8_t * qs = d + 4;
        for (int s = 0; s < 4; ++s) {
            const double sd = ue4m3_to_fp32(d[s]);
            float *      y  = out + i * HRX_NVFP4_SUPER + s * HRX_NVFP4_GROUP;
            for (int j = 0; j < 8; ++j) {
                y[j]     = (float) (kvalues_fp4[qs[8 * s + j] & 0x0F] * sd);
                y[j + 8] = (float) (kvalues_fp4[qs[8 * s + j] >> 4] * sd);
            }
        }
    }
}

// The 32-value unit dot the prefill GEMM's WMMA pair computes, in f32 from the same decoded codes:
// sum over the unit = s0 * sum(code * a) over elements 0..15 + s1 * sum(...) over 16..31, with the
// same f16 activation rounding the kernel does.
static double cpu_unit_dot(const uint8_t * blk, const float * a, int64_t u) {
    const uint8_t * d  = blk + (u / 2) * HRX_NVFP4_BLOCK_BYTES;
    const uint8_t * qs = d + 4 + 16 * (u & 1);
    double          acc = 0.0;
    for (int g = 0; g < 2; ++g) {
        const double sd = ue4m3_to_fp32(d[2 * (u & 1) + g]);
        double       s  = 0.0;
        for (int j = 0; j < 8; ++j) {
            s += kvalues_fp4[qs[8 * g + j] & 0x0F] * (double) (float) (_Float16) a[u * 32 + 16 * g + j];
            s += kvalues_fp4[qs[8 * g + j] >> 4] * (double) (float) (_Float16) a[u * 32 + 16 * g + j + 8];
        }
        acc += sd * s;
    }
    return acc;
}

// Decode through the shipped helpers: two 32-value units per super block, each unit's `q` holding the
// codes of groups 2u and 2u + 1 and `d` their two scale bytes.
__global__ void decode_kernel(const uint8_t * blk, int64_t n_super, float * out) {
    const int64_t sb = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (sb >= n_super) {
        return;
    }
    for (uint32_t u = 0; u < 2; ++u) {
        Nvfp4Raw r;
        nvfp4_load_unit(blk + sb * HRX_NVFP4_BLOCK_BYTES, u, r);
        hrx_half16     g0, g1;
        nvfp4_codes(r.q, g0, g1);
        const float s0 = ue4m3_scale((r.d >> (16 * u)) & 0xFFu);
        const float s1 = ue4m3_scale((r.d >> (16 * u + 8)) & 0xFFu);
        float *     y  = out + sb * HRX_NVFP4_SUPER + u * 2 * HRX_NVFP4_GROUP;
        for (int j = 0; j < 16; ++j) {
            y[j]      = (float) g0[j] * s0;
            y[16 + j] = (float) g1[j] * s1;
        }
    }
}

// One 32-value unit per thread, dot with f16-rounded activations, in the kernel's order.
__global__ void dot_kernel(const uint8_t * blk, int64_t n_unit, const float * a, float * out) {
    const int64_t u = blockIdx.x * (int64_t) blockDim.x + threadIdx.x;
    if (u >= n_unit) {
        return;
    }
    Nvfp4Raw   r;
    hrx_half16 g0, g1;
    nvfp4_load_unit(blk + (u / 2) * HRX_NVFP4_BLOCK_BYTES, (uint32_t) (u & 1), r);
    nvfp4_codes(r.q, g0, g1);
    const uint32_t uu = (uint32_t) (u & 1);
    const float    s0 = ue4m3_scale((r.d >> (16 * uu)) & 0xFFu);
    const float    s1 = ue4m3_scale((r.d >> (16 * uu + 8)) & 0xFFu);
    float          d0 = 0.0f, d1 = 0.0f;
    for (int j = 0; j < 16; ++j) {
        d0 += (float) g0[j] * (float) (_Float16) a[u * 32 + j];
        d1 += (float) g1[j] * (float) (_Float16) a[u * 32 + 16 + j];
    }
    out[u] = s0 * d0 + s1 * d1;
}

int main(int argc, char ** argv) {
    const int64_t n_super = argc > 1 ? atoll(argv[1]) : 4096;
    const uint32_t seed   = argc > 2 ? (uint32_t) atoll(argv[2]) : 1;

    // Random super blocks; a third of the groups get a scale byte from the interesting set.
    static const uint8_t kScales[] = { 0x00, 0x7F, 0x01, 0x07, 0x08, 0x0E, 0x0F, 0x38, 0x40, 0x60, 0x78, 0x7E };
    std::mt19937                      rng(seed);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_int_distribution<int> scale_dist(0, (int) (sizeof(kScales) - 1));
    std::vector<uint8_t> blk(n_super * HRX_NVFP4_BLOCK_BYTES);
    for (int64_t i = 0; i < n_super; ++i) {
        uint8_t * d = blk.data() + i * HRX_NVFP4_BLOCK_BYTES;
        for (int s = 0; s < 4; ++s) {
            d[s] = (i + s) % 3 == 0 ? kScales[scale_dist(rng)] : (uint8_t) byte_dist(rng);
        }
        for (int j = 0; j < 32; ++j) {
            d[4 + j] = (uint8_t) byte_dist(rng);
        }
        if (i == 0) {  // every nibble value once, plus every scale byte at least once below
            const uint8_t nibbles[16] = { 0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE,
                                          0x01, 0x23, 0x45, 0x67, 0x89, 0xAB, 0xCD, 0xEF };
            for (int j = 0; j < 16; ++j) {
                d[4 + j] = nibbles[j];
            }
        }
    }
    // all 256 scale bytes somewhere
    for (int e = 0; e < 256; ++e) {
        blk[(size_t) (e % n_super) * HRX_NVFP4_BLOCK_BYTES + (e / 64) % 4] = (uint8_t) e;
    }

    std::vector<float> ref(n_super * HRX_NVFP4_SUPER), got(ref.size());
    cpu_dequant(blk.data(), n_super, ref.data());

    uint8_t * db = nullptr;
    float *   dout = nullptr;
    if (hipMalloc(&db, blk.size()) != hipSuccess || hipMalloc(&dout, got.size() * 4) != hipSuccess) {
        std::fprintf(stderr, "FAIL: hipMalloc\n");
        return 1;
    }
    if (hipMemcpy(db, blk.data(), blk.size(), hipMemcpyHostToDevice) != hipSuccess) {
        return 1;
    }
    decode_kernel<<<(uint32_t) ((n_super + 63) / 64), 64>>>(db, n_super, dout);
    if (hipDeviceSynchronize() != hipSuccess || hipMemcpy(got.data(), dout, got.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "FAIL: kernel or copy\n");
        return 1;
    }

    size_t bad = 0;
    double worst_abs = 0, worst_rel = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const double a = std::fabs((double) got[i] - ref[i]);
        const double r = a / std::max(1e-30, std::fabs((double) ref[i]));
        worst_abs = std::max(worst_abs, a);
        worst_rel = std::max(worst_rel, r);
        if (!(a == 0.0 || r <= 1e-6)) {
            if (bad < 8) {
                std::printf("mismatch at %zu: got %g ref %g\n", i, (double) got[i], ref[i]);
            }
            ++bad;
        }
    }
    std::printf("NVFP4 block decode vs ggml dequantize_row_nvfp4: %lld super blocks, %zu values, %zu mismatches, "
                "worst abs %.3e, worst rel %.3e\n",
                (long long) n_super, ref.size(), bad, worst_abs, worst_rel);

    // the unit dot: fixed scaled activations (f16 rounds them cleanly), same blocks
    const int64_t      n_unit = n_super * 2;
    std::vector<float> act(n_unit * 32);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (auto & v : act) {
        v = nd(rng);
    }
    float * dact = nullptr;
    float * ddot = nullptr;
    std::vector<float> dot(n_unit);
    if (hipMalloc(&dact, act.size() * 4) != hipSuccess || hipMalloc(&ddot, dot.size() * 4) != hipSuccess ||
        hipMemcpy(dact, act.data(), act.size() * 4, hipMemcpyHostToDevice) != hipSuccess) {
        std::fprintf(stderr, "FAIL: dot buffers\n");
        return 1;
    }
    dot_kernel<<<(uint32_t) ((n_unit + 63) / 64), 64>>>(db, n_unit, dact, ddot);
    if (hipDeviceSynchronize() != hipSuccess || hipMemcpy(dot.data(), ddot, dot.size() * 4, hipMemcpyDeviceToHost) != hipSuccess) {
        std::fprintf(stderr, "FAIL: dot kernel\n");
        return 1;
    }
    size_t dot_bad = 0;
    double dot_abs = 0, dot_rel = 0, scale_worst = 0;
    for (int64_t u = 0; u < n_unit; ++u) {
        const double r0 = cpu_unit_dot(blk.data(), act.data(), u);
        const double a  = std::fabs((double) dot[u] - r0);
        scale_worst     = std::max(scale_worst, std::fabs(r0));
        dot_abs         = std::max(dot_abs, a);
        dot_rel         = std::max(dot_rel, a / std::max(1e-30, std::fabs(r0)));
        if (!(a <= 1e-4 * std::max(1.0, std::fabs(r0)))) {
            ++dot_bad;
        }
    }
    std::printf("NVFP4 32-value unit dot vs double reference (f16 activations): %lld units, %zu out of tolerance, "
                "worst abs %.3e, worst rel %.3e, row max %.3e\n",
                (long long) n_unit, dot_bad, dot_abs, dot_rel, scale_worst);
    return bad == 0 && dot_bad == 0 ? 0 : 3;
}
