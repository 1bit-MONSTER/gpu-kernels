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

// test-fp4q20-kernels: the NVFP4 and Q2_0 decode-side kernels on the device against a CPU reference built
// from ggml's own dequantizers (dequantize_row_nvfp4 / dequantize_row_q2_0 reproduced verbatim):
//
//   codec        q2_0_decode.h / nvfp4_decode.h code bytes on the device vs the CPU dequantizer: bit-exact
//   kqt_mm       kernels/kquant_tokens_q8.hip kqt_mm_<f>, T = 1, 2, 5, 8, and kqt_mm_<f>_t16, T = 9, 12, 16
//                (+ the has_add epilogue)
//   kqt_swiglu   kqt_swiglu_<f>_<f> (T = 1, 2, 5, 8) and kqt_swiglu_<f>_<f>_t16 (T = 9, 12, 16)
//   dense1       kernels/dense_decode_kquant.hip dense_<f>_swiglu_q8_decode, one token (+ the q8 republish)
//   moe          kernels/moe_decode_mmid.hip moe_decode_mmid_<f> / moe_decode_swiglu_<f>, tokens 1..8,
//                route_count 1..8, shared and per-route input rows
//
//   test-fp4q20-kernels <nvfp4|q2_0> [K] [N] [seed]
//
// Weights are random blocks with the format's special scales mixed in (NVFP4: 0x00, 0x7F, 0x80, 0xFF and
// subnormal UE4M3 bytes; Q2_0: f16 zero, +-subnormals, negative, 65504 and normal values) and every code
// byte value. The int8 kernels read activations the way the backend hands them over (block_q8_1_x4 for
// the dense kernels, f32 x quantized in LDS by the MoE kernel), and the reference dots the same quantized
// activations with the dequantized weights in double: the tolerance is 2e-3 of the output row's largest
// magnitude (f32 accumulation order).
//
// Build (from the add-on directory):
//   amdclang++ -x hip -std=c++17 --offload-arch=gfx1151 -O2 -fgpu-rdc -I kernels -I . tools/test-fp4q20-kernels.hip \
//       kernels/kquant_tokens_q8.hip kernels/dense_decode_kquant.hip kernels/moe_decode_mmid.hip -o test-fp4q20-kernels

#include "kqt_geometry.h"
#include "nvfp4_decode.h"
#include "q2_0_decode.h"
// The kernels are compiled under opaque ids (kernels/hrx_kernel_ids.h): the aliases map the readable names used
// below onto them.
#include "hrx_kernel_aliases.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define HIP_OK(x)                                                                                                   \
    do {                                                                                                            \
        hipError_t e_ = (x);                                                                                        \
        if (e_ != hipSuccess) {                                                                                     \
            std::fprintf(stderr, "%s:%d %s: %s\n", __FILE__, __LINE__, #x, hipGetErrorString(e_));                  \
            std::exit(1);                                                                                           \
        }                                                                                                           \
    } while (0)

typedef void (*KqtMm)(const uint8_t *, const uint8_t *, const float *, float *, uint32_t, uint32_t, uint32_t, uint32_t);
typedef void (*KqtSw)(const uint8_t *, const uint8_t *, const uint8_t *, float *, uint32_t, uint32_t, uint32_t);
typedef void (*Dense1)(const uint8_t *, const uint8_t *, const uint8_t *, float *, uint8_t *, uint32_t, uint32_t,
                       uint32_t);
typedef void (*MoeMm)(const uint8_t *, const float *, const int32_t *, float *, uint32_t, uint32_t, uint32_t, uint32_t,
                      uint32_t, uint32_t, uint32_t);
typedef void (*MoeSw)(const uint8_t *, const uint8_t *, const float *, const int32_t *, float *, uint32_t, uint32_t,
                      uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);

extern "C" __global__ void kqt_mm_nvfp4(const uint8_t *, const uint8_t *, const float *, float *, uint32_t, uint32_t,
                                        uint32_t, uint32_t);
extern "C" __global__ void kqt_mm_q2_0(const uint8_t *, const uint8_t *, const float *, float *, uint32_t, uint32_t,
                                       uint32_t, uint32_t);
extern "C" __global__ void kqt_swiglu_nvfp4_nvfp4(const uint8_t *, const uint8_t *, const uint8_t *, float *, uint32_t,
                                                  uint32_t, uint32_t);
extern "C" __global__ void kqt_swiglu_q2_0_q2_0(const uint8_t *, const uint8_t *, const uint8_t *, float *, uint32_t,
                                                uint32_t, uint32_t);
extern "C" __global__ void kqt_mm_nvfp4_t16(const uint8_t *, const uint8_t *, const float *, float *, uint32_t,
                                            uint32_t, uint32_t, uint32_t);
extern "C" __global__ void kqt_mm_q2_0_t16(const uint8_t *, const uint8_t *, const float *, float *, uint32_t, uint32_t,
                                           uint32_t, uint32_t);
extern "C" __global__ void kqt_swiglu_nvfp4_nvfp4_t16(const uint8_t *, const uint8_t *, const uint8_t *, float *,
                                                      uint32_t, uint32_t, uint32_t);
extern "C" __global__ void kqt_swiglu_q2_0_q2_0_t16(const uint8_t *, const uint8_t *, const uint8_t *, float *, uint32_t,
                                                    uint32_t, uint32_t);
extern "C" __global__ void dense_nvfp4_swiglu_q8_decode(const uint8_t *, const uint8_t *, const uint8_t *, float *,
                                                        uint8_t *, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void dense_q2_0_swiglu_q8_decode(const uint8_t *, const uint8_t *, const uint8_t *, float *,
                                                       uint8_t *, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void moe_decode_mmid_nvfp4(const uint8_t *, const float *, const int32_t *, float *, uint32_t,
                                                 uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void moe_decode_mmid_q2_0(const uint8_t *, const float *, const int32_t *, float *, uint32_t,
                                                uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t);
extern "C" __global__ void moe_decode_swiglu_nvfp4(const uint8_t *, const uint8_t *, const float *, const int32_t *,
                                                   float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                   uint32_t);
extern "C" __global__ void moe_decode_swiglu_q2_0(const uint8_t *, const uint8_t *, const float *, const int32_t *,
                                                  float *, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t,
                                                  uint32_t);

// ---- CPU reference: ggml's dequantizers. kvalues_fp4 / ggml_ue4m3_to_fp32 / dequantize_row_q2_0 are
// reproduced from ggml (Copyright (c) 2023-2026 The ggml authors, MIT).
static const int kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };

static float ue4m3_to_fp32(uint8_t x) {
    if (x == 0 || x == 0x7F) {
        return 0.0f;
    }
    const int exp = (x >> 3) & 0xF;
    const int man = x & 0x7;
    float     raw = exp == 0 ? std::ldexp((float) man, -9) : std::ldexp(1.0f + (float) man / 8.0f, exp - 7);
    return raw * 0.5f;
}

static float f16_to_f32(uint16_t h) {
    _Float16 v;
    std::memcpy(&v, &h, 2);
    return (float) v;
}

struct Format {
    std::string name;
    int64_t     block_elems, block_bytes;
};

static void row_to_float(const Format & f, const uint8_t * row, int64_t K, float * out) {
    if (f.name == "nvfp4") {
        for (int64_t sb = 0; sb < K / 64; ++sb) {
            const uint8_t * d  = row + sb * 36;
            const uint8_t * qs = d + 4;
            for (int s = 0; s < 4; ++s) {
                const float sd = ue4m3_to_fp32(d[s]);
                float *     y  = out + sb * 64 + s * 16;
                for (int j = 0; j < 8; ++j) {
                    y[j]     = (float) kvalues_fp4[qs[8 * s + j] & 0x0F] * sd;
                    y[j + 8] = (float) kvalues_fp4[qs[8 * s + j] >> 4] * sd;
                }
            }
        }
    } else {
        for (int64_t b = 0; b < K / 64; ++b) {
            const uint8_t * blk = row + b * 18;
            uint16_t        dh;
            std::memcpy(&dh, blk, 2);
            const float d = f16_to_f32(dh);
            for (int j = 0; j < 64; ++j) {
                const int q   = (blk[2 + j / 4] >> ((j % 4) * 2)) & 3;
                out[b * 64 + j] = (float) (q - 1) * d;
            }
        }
    }
}

// Random weights with the special scales mixed in; code bytes cycle through all 256 values.
static void fill_weights(const Format & f, std::vector<uint8_t> & w, int64_t rows, int64_t K, std::mt19937 & rng,
                         bool big_scales) {
    const int64_t blocks = K / 64;
    w.assign((size_t) (rows * blocks * f.block_bytes), 0);
    std::uniform_int_distribution<int> byte(0, 255);
    static const uint8_t  kNvSpecial[] = { 0x00, 0x7F, 0x80, 0xFF, 0x01, 0x03, 0x07, 0x08, 0x38, 0x40, 0x7E };
    // f16 bits: 0, +-min subnormal, max subnormal, -1.0, small normals, 65504 (only when big_scales)
    static const uint16_t kQ2Special[] = { 0x0000, 0x0001, 0x8001, 0x03FF, 0xBC00, 0x2000, 0x1C00, 0xA400, 0x7BFF };
    std::uniform_real_distribution<float> sd(0.002f, 0.05f);
    uint32_t                              cyc = 0;
    for (int64_t r = 0; r < rows; ++r) {
        for (int64_t b = 0; b < blocks; ++b) {
            uint8_t * blk = w.data() + (size_t) ((r * blocks + b) * f.block_bytes);
            if (f.name == "nvfp4") {
                for (int s = 0; s < 4; ++s) {
                    blk[s] = (b + s + r) % 3 == 0 ? kNvSpecial[(r * 7 + b + s) % (int) sizeof(kNvSpecial)]
                                                  : (uint8_t) byte(rng);
                }
                for (int j = 0; j < 32; ++j) {
                    blk[4 + j] = (uint8_t) (cyc++ & 0xFF) ^ (uint8_t) byte(rng) * ((b & 1) ? 1 : 0);
                }
            } else {
                uint16_t d;
                if ((b + r) % 4 == 0) {
                    const int n = big_scales ? (int) (sizeof(kQ2Special) / 2) : (int) (sizeof(kQ2Special) / 2) - 1;
                    d           = kQ2Special[(r * 5 + b) % n];
                } else {
                    _Float16 h = (_Float16) (sd(rng) * ((byte(rng) & 1) ? -1.0f : 1.0f));
                    std::memcpy(&d, &h, 2);
                }
                std::memcpy(blk, &d, 2);
                for (int j = 0; j < 16; ++j) {
                    blk[2 + j] = (uint8_t) (cyc++ & 0xFF) ^ (uint8_t) byte(rng) * ((b & 1) ? 1 : 0);
                }
            }
        }
    }
}

// x (T rows of K f32) to block_q8_1_x4 (the layout the dense kernels read) and the dequantized q8 copy.
static void quantize_q8_1_x4(const std::vector<float> & x, int64_t T, int64_t K, std::vector<uint8_t> & act,
                             std::vector<double> & dq) {
    act.assign((size_t) (T * (K / 128) * 144), 0);
    dq.assign((size_t) (T * K), 0.0);
    for (int64_t t = 0; t < T; ++t) {
        for (int64_t g = 0; g < K / 128; ++g) {
            uint8_t * grp = act.data() + (size_t) (t * (K / 128) + g) * 144;
            for (int b = 0; b < 4; ++b) {
                const float * src  = x.data() + t * K + g * 128 + b * 32;
                float         amax = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    amax = std::max(amax, std::fabs(src[j]));
                }
                const float d   = (float) (_Float16) (amax / 127.0f);
                const float inv = d != 0.0f ? 1.0f / d : 0.0f;
                float       sum = 0.0f;
                for (int j = 0; j < 32; ++j) {
                    const float q = std::round(src[j] * inv);
                    sum += q;
                    grp[16 + b * 32 + j]                       = (uint8_t) (int8_t) q;
                    dq[(size_t) (t * K + g * 128 + b * 32 + j)] = (double) q * d;
                }
                _Float16 * hds = (_Float16 *) grp;
                hds[2 * b]     = (_Float16) d;
                hds[2 * b + 1] = (_Float16) (sum * d);
            }
        }
    }
}

// The MoE kernel's own staging: d = amax / 127 (f32), q = round(x / d).
static void quantize_moe(const float * x, int64_t K, double * dq) {
    for (int64_t b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            amax = std::max(amax, std::fabs(x[b * 32 + j]));
        }
        const float d  = amax / 127.0f;
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        for (int j = 0; j < 32; ++j) {
            dq[b * 32 + j] = (double) std::round(x[b * 32 + j] * id) * d;
        }
    }
}

struct Tally {
    size_t checks = 0, bad = 0;
    double worst  = 0.0;
};

static void compare(const char * what, const std::vector<float> & got, const std::vector<double> & ref, size_t row_len,
                    Tally & t, double tol = 2e-3) {
    size_t bad = 0;
    double worst = 0.0;
    for (size_t row = 0; row < got.size() / row_len; ++row) {
        double scale = 1e-30;
        for (size_t j = 0; j < row_len; ++j) {
            scale = std::max(scale, std::fabs(ref[row * row_len + j]));
        }
        for (size_t j = 0; j < row_len; ++j) {
            const size_t i = row * row_len + j;
            const double r = std::fabs((double) got[i] - ref[i]) / scale;
            worst          = std::max(worst, std::isnan(r) ? 1e30 : r);
            if (!(r <= tol)) {
                if (bad < 4) {
                    std::printf("  %s mismatch row %zu col %zu: got %.6g ref %.6g (rel %.2e)\n", what, row, j,
                                (double) got[i], ref[i], r);
                }
                ++bad;
            }
        }
    }
    t.checks += got.size();
    t.bad += bad;
    t.worst = std::max(t.worst, worst);
    std::printf("%-44s %8zu values, %zu out of tolerance, worst rel %.3e\n", what, got.size(), bad, worst);
}

// device codec probe: one thread per 4 code bytes of a Q2_0 block (signed values) or per NVFP4 code word
__global__ void codec_q2_0(const uint8_t * blocks, int8_t * out, uint32_t n_blocks) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;  // qs byte index over all blocks
    if (i >= n_blocks * 16) {
        return;
    }
    const uint8_t * blk = blocks + (i / 16) * 18;
    const uint32_t  v   = q2_0_signed(q2_0_spread(blk[2 + i % 16]));
    std::memcpy(out + 4 * i, &v, 4);
}

__global__ void codec_nvfp4(const uint8_t * blocks, int8_t * out, uint32_t n_blocks) {
    const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;  // qs byte index over all blocks
    if (i >= n_blocks * 32) {
        return;
    }
    const uint8_t  b = blocks[(i / 32) * 36 + 4 + i % 32];
    const uint32_t lo = nvfp4_code_bytes(b & 0x0Fu), hi = nvfp4_code_bytes(b >> 4);
    out[2 * i]     = (int8_t) (lo & 0xFF);
    out[2 * i + 1] = (int8_t) (hi & 0xFF);
}

template <class T> static T * to_dev(const std::vector<T> & v) {
    T * p = nullptr;
    HIP_OK(hipMalloc(&p, std::max<size_t>(v.size() * sizeof(T), 4)));
    HIP_OK(hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice));
    return p;
}

template <class T> static std::vector<T> from_dev(const T * p, size_t n) {
    std::vector<T> v(n);
    HIP_OK(hipDeviceSynchronize());
    HIP_OK(hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost));
    return v;
}

int main(int argc, char ** argv) {
    if (argc < 2) {
        std::fprintf(stderr, "usage: %s <nvfp4|q2_0> [K] [N] [seed]\n", argv[0]);
        return 2;
    }
    const Format   f    = std::string(argv[1]) == "nvfp4" ? Format{ "nvfp4", 64, 36 } : Format{ "q2_0", 64, 18 };
    const int64_t  K    = argc > 2 ? atoll(argv[2]) : 2048;
    const int64_t  N    = argc > 3 ? atoll(argv[3]) : 256;
    const uint32_t seed = argc > 4 ? (uint32_t) atoll(argv[4]) : 1;
    if (K % 256 != 0 || N % 32 != 0 || K > 8192) {
        std::fprintf(stderr, "K must be a multiple of 256 (<= 8192, the MoE LDS limit), N of 32\n");
        return 2;
    }
    const bool nv = f.name == "nvfp4";
    std::mt19937                    rng(seed);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    Tally                           tally;

    // ---- codec: device code bytes vs the CPU dequantizer over blocks that hold every code byte value
    {
        std::vector<uint8_t> w;
        fill_weights(f, w, 1, 64 * 64, rng, true);
        const uint32_t       nb = 64;
        uint8_t *            wd = to_dev(w);
        const size_t         nv_out = (size_t) nb * 64;
        int8_t *             od = nullptr;
        HIP_OK(hipMalloc(&od, nv_out));
        if (nv) {
            codec_nvfp4<<<(nb * 32 + 63) / 64, 64>>>(wd, od, nb);
        } else {
            codec_q2_0<<<(nb * 16 + 63) / 64, 64>>>(wd, od, nb);
        }
        std::vector<int8_t> got = from_dev(od, nv_out);
        size_t              bad = 0;
        for (uint32_t b = 0; b < nb; ++b) {
            for (int j = 0; j < 64; ++j) {
                int want;
                int have;
                if (nv) {
                    // device order: byte i of the block -> (low, high) nibble values
                    const int     i  = j / 2;
                    const uint8_t qb = w[b * 36 + 4 + i];
                    want             = kvalues_fp4[(j & 1) ? qb >> 4 : qb & 0x0F];
                    have             = got[b * 64 + j];
                } else {
                    want = ((w[b * 18 + 2 + j / 4] >> ((j % 4) * 2)) & 3) - 1;
                    have = got[b * 64 + j];
                }
                bad += want != have;
            }
        }
        std::printf("%-44s %8u values, %zu mismatches (bit-exact required)\n", (f.name + " codec (device code bytes)").c_str(),
                    nb * 64, bad);
        tally.checks += (size_t) nb * 64;
        tally.bad += bad;
        hipFree(wd);
        hipFree(od);
    }

    // even seeds also put the f16 scale 65504 into Q2_0 blocks (it dominates the rows it lands in, so odd
    // seeds keep the rows on ordinary scales)
    const bool           big = seed % 2 == 0;
    std::vector<uint8_t> wg, wu;
    fill_weights(f, wg, N, K, rng, big);
    fill_weights(f, wu, N, K, rng, big);
    std::vector<float> gf((size_t) (N * K)), uf((size_t) (N * K));
    for (int64_t r = 0; r < N; ++r) {
        row_to_float(f, wg.data() + (size_t) (r * (K / 64) * f.block_bytes), K, gf.data() + r * K);
        row_to_float(f, wu.data() + (size_t) (r * (K / 64) * f.block_bytes), K, uf.data() + r * K);
    }
    uint8_t * wg_d = to_dev(wg);
    uint8_t * wu_d = to_dev(wu);

    KqtMm  mm     = nv ? kqt_mm_nvfp4 : kqt_mm_q2_0;
    KqtSw  sw     = nv ? kqt_swiglu_nvfp4_nvfp4 : kqt_swiglu_q2_0_q2_0;
    KqtMm  mm16   = nv ? kqt_mm_nvfp4_t16 : kqt_mm_q2_0_t16;
    KqtSw  sw16   = nv ? kqt_swiglu_nvfp4_nvfp4_t16 : kqt_swiglu_q2_0_q2_0_t16;
    Dense1 dense1 = nv ? dense_nvfp4_swiglu_q8_decode : dense_q2_0_swiglu_q8_decode;

    // ---- dense kernels: q8_1_x4 activations
    // T 1..8: kqt_* (T 1 is the default one-token path of these formats), 9..16: kqt_*_t16; T 1 also the
    // one-token SwiGLU kernel
    for (uint32_t T : { 1u, 2u, 5u, 8u, 9u, 12u, 16u }) {
        std::vector<float> x((size_t) (T * K));
        for (auto & v : x) {
            v = nd(rng);
        }
        std::vector<uint8_t> act;
        std::vector<double>  xq;
        quantize_q8_1_x4(x, T, K, act, xq);
        std::vector<double> gref((size_t) (T * N)), sref((size_t) (T * N));
        std::vector<float>  addend((size_t) (T * N));
        for (auto & v : addend) {
            v = nd(rng);
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (int64_t r = 0; r < N; ++r) {
                double a = 0.0, b = 0.0;
                for (int64_t k = 0; k < K; ++k) {
                    a += (double) gf[(size_t) (r * K + k)] * xq[(size_t) (t * K + k)];
                    b += (double) uf[(size_t) (r * K + k)] * xq[(size_t) (t * K + k)];
                }
                gref[(size_t) (t * N + r)] = a;
                sref[(size_t) (t * N + r)] = a / (1.0 + std::exp(-a)) * b;
            }
        }
        uint8_t * act_d = to_dev(act);
        float *   add_d = to_dev(addend);
        float *   out_d = nullptr;
        HIP_OK(hipMalloc(&out_d, (size_t) (T * N) * 4));
        char what[96];
        {
            const bool     t16 = T > 8;
            const KqtMm    m   = t16 ? mm16 : mm;
            const KqtSw    g   = t16 ? sw16 : sw;
            const uint32_t mrw = t16 ? KQT16_MM_RPW * KQT16_MM_WAVES : KQT_MM_RPW * KQT_MM_WAVES;
            const uint32_t mth = 32 * (t16 ? KQT16_MM_WAVES : KQT_MM_WAVES);
            const uint32_t srw = t16 ? KQT16_SW_RPW * KQT16_SW_WAVES : KQT_SW_RPW * KQT_SW_WAVES;
            const uint32_t sth = 32 * (t16 ? KQT16_SW_WAVES : KQT_SW_WAVES);
            const char *   sfx = t16 ? "_t16" : "";
            const uint32_t wgm = (uint32_t) (N / mrw);
            m<<<wgm, mth>>>(act_d, wg_d, add_d, out_d, (uint32_t) K, (uint32_t) N, T, 0u);
            snprintf(what, sizeof(what), "kqt_mm_%s%s K=%lld N=%lld T=%u", f.name.c_str(), sfx, (long long) K, (long long) N, T);
            compare(what, from_dev(out_d, (size_t) (T * N)), gref, (size_t) N, tally);
            m<<<wgm, mth>>>(act_d, wg_d, add_d, out_d, (uint32_t) K, (uint32_t) N, T, 1u);
            std::vector<double> aref(gref);
            for (size_t i = 0; i < aref.size(); ++i) {
                aref[i] += addend[i];
            }
            snprintf(what, sizeof(what), "kqt_mm_%s%s +add K=%lld N=%lld T=%u", f.name.c_str(), sfx, (long long) K, (long long) N, T);
            compare(what, from_dev(out_d, (size_t) (T * N)), aref, (size_t) N, tally);
            const uint32_t wgs = (uint32_t) (N / srw);
            g<<<wgs, sth>>>(act_d, wg_d, wu_d, out_d, (uint32_t) K, (uint32_t) N, T);
            snprintf(what, sizeof(what), "kqt_swiglu_%s_%s%s K=%lld N=%lld T=%u", f.name.c_str(), f.name.c_str(), sfx,
                     (long long) K, (long long) N, T);
            compare(what, from_dev(out_d, (size_t) (T * N)), sref, (size_t) N, tally);
        }
        if (T == 1) {
            uint8_t * q8_d = nullptr;
            HIP_OK(hipMalloc(&q8_d, (size_t) (N / 128 + 1) * 144));
            dense1<<<(uint32_t) (N / 32), 1024>>>(act_d, wg_d, wu_d, out_d, q8_d, (uint32_t) K, (uint32_t) N,
                                                   N % 128 == 0 ? 1u : 0u);
            snprintf(what, sizeof(what), "dense_%s_swiglu_q8_decode K=%lld N=%lld", f.name.c_str(), (long long) K,
                     (long long) N);
            compare(what, from_dev(out_d, (size_t) N), sref, (size_t) N, tally);
            hipFree(q8_d);
        }
        hipFree(act_d);
        hipFree(add_d);
        hipFree(out_d);
    }

    // ---- MoE decode: E experts of N rows (the first expert is wg, the rest random); f32 x
    {
        const int64_t        E = 8;
        std::vector<uint8_t> eg, eu;
        fill_weights(f, eg, E * N, K, rng, big);
        fill_weights(f, eu, E * N, K, rng, big);
        std::vector<float> egf((size_t) (E * N * K)), euf((size_t) (E * N * K));
        for (int64_t r = 0; r < E * N; ++r) {
            row_to_float(f, eg.data() + (size_t) (r * (K / 64) * f.block_bytes), K, egf.data() + r * K);
            row_to_float(f, eu.data() + (size_t) (r * (K / 64) * f.block_bytes), K, euf.data() + r * K);
        }
        uint8_t * eg_d = to_dev(eg);
        uint8_t * eu_d = to_dev(eu);
        MoeMm     mmid = nv ? moe_decode_mmid_nvfp4 : moe_decode_mmid_q2_0;
        MoeSw     msw  = nv ? moe_decode_swiglu_nvfp4 : moe_decode_swiglu_q2_0;
        struct Case {
            uint32_t tokens, routes, input_rows;
        };
        for (const Case c : { Case{ 1, 2, 1 }, Case{ 1, 8, 8 }, Case{ 2, 4, 1 }, Case{ 4, 8, 1 }, Case{ 5, 1, 1 },
                              Case{ 8, 4, 4 } }) {
            const uint32_t     stride = c.routes + 1;  // route_stride > route_count, like ggml's padded ids
            std::vector<float> x((size_t) (c.tokens * c.input_rows * K));
            for (auto & v : x) {
                v = nd(rng);
            }
            std::vector<int32_t> ids((size_t) (c.tokens * stride), -7);
            for (uint32_t t = 0; t < c.tokens; ++t) {
                for (uint32_t r = 0; r < c.routes; ++r) {
                    ids[t * stride + r] = (int32_t) ((t * 3 + r * 5 + seed) % E);
                }
            }
            std::vector<double> mref((size_t) (c.tokens * c.routes * N)), sref(mref.size()), xq((size_t) K);
            for (uint32_t t = 0; t < c.tokens; ++t) {
                for (uint32_t r = 0; r < c.routes; ++r) {
                    quantize_moe(x.data() + ((size_t) t * c.input_rows + (c.input_rows == 1 ? 0 : r)) * K, K, xq.data());
                    const int64_t e = ids[t * stride + r];
                    for (int64_t n = 0; n < N; ++n) {
                        double a = 0.0, b = 0.0;
                        for (int64_t k = 0; k < K; ++k) {
                            a += (double) egf[(size_t) ((e * N + n) * K + k)] * xq[k];
                            b += (double) euf[(size_t) ((e * N + n) * K + k)] * xq[k];
                        }
                        mref[(size_t) ((t * c.routes + r) * N + n)] = a;
                        sref[(size_t) ((t * c.routes + r) * N + n)] = a / (1.0 + std::exp(-a)) * b;
                    }
                }
            }
            float *   x_d   = to_dev(x);
            int32_t * ids_d = to_dev(ids);
            float *   out_d = nullptr;
            HIP_OK(hipMalloc(&out_d, mref.size() * 4));
            // rows per workgroup = 4 waves * (32 / 16 lanes per row) * R (4 for both formats)
            const dim3 grid((uint32_t) ((N + 31) / 32), c.routes, c.tokens);
            char       what[96];
            mmid<<<grid, 128>>>(eg_d, x_d, ids_d, out_d, (uint32_t) K, (uint32_t) N, (uint32_t) E, c.routes, stride,
                                c.input_rows, 4u);
            snprintf(what, sizeof(what), "moe_decode_mmid_%s T=%u R=%u in_rows=%u", f.name.c_str(), c.tokens, c.routes,
                     c.input_rows);
            compare(what, from_dev(out_d, mref.size()), mref, (size_t) N, tally);
            msw<<<grid, 128>>>(eg_d, eu_d, x_d, ids_d, out_d, (uint32_t) K, (uint32_t) N, (uint32_t) E, c.routes, stride,
                               c.input_rows, 4u);
            snprintf(what, sizeof(what), "moe_decode_swiglu_%s T=%u R=%u in_rows=%u", f.name.c_str(), c.tokens,
                     c.routes, c.input_rows);
            compare(what, from_dev(out_d, sref.size()), sref, (size_t) N, tally);
            hipFree(x_d);
            hipFree(ids_d);
            hipFree(out_d);
        }
        hipFree(eg_d);
        hipFree(eu_d);
    }
    hipFree(wg_d);
    hipFree(wu_d);
    std::printf("%s kernels vs CPU reference: %zu values, %zu out of tolerance, worst rel %.3e -> %s\n", f.name.c_str(),
                tally.checks, tally.bad, tally.worst, tally.bad == 0 ? "PASS" : "FAIL");
    return tally.bad == 0 ? 0 : 3;
}
