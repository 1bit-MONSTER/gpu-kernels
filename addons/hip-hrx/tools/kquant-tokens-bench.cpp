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

// ggml-hrx-kquant-tokens-bench: standalone check + timing of kernels/kquant_tokens_q8.hip on real GGUF
// tensors, dispatched through HRX (no HIP runtime).
//
//   ggml-hrx-kquant-tokens-bench MODEL.gguf mm ROLE TYPE|- T [layers=4] [iters=200] [symbol|-] [add=1]
//   ggml-hrx-kquant-tokens-bench MODEL.gguf swiglu GATE_TYPE,UP_TYPE|- T [layers=4] [iters=200] [symbol|-]
//
// mm: the first `layers` blocks whose blk.N.ROLE.weight has type TYPE (or block 0's type); swiglu: blocks
// whose ffn_gate/ffn_up pair has those types. Checks layer 0 for every token against a CPU reference
// (ggml's dequantizer x the dequantized q8_1 activation, in double, with the q8_1 s term the kernel uses
// for the Q4_K/Q5_K mins) and against the f32 activation, then times `iters` back-to-back dispatches
// cycling over the layers. Run with HRX_PROFILE_MODE=dispatch HRX_PROFILE_FILE=x.prof for device times.
// T is 1..16; above 8 the default symbol is the 16-token build (kqt_*_t16), and a _t16 symbol can also be
// given for T <= 8. KQT_DUMP=path writes the layer-0 output (f32 [T][N]) there, for bit-for-bit comparisons
// between builds and between the 8- and 16-token kernels. KQT_CODE_OBJECT=x.hsaco loads a hand-built code object
// instead of the embedded one; its symbols must name their geometry (_r<RPW>w<WAVES>u<U>) or KQT_GEOMETRY must.
// KQT_ACT_SCALE=s multiplies every activation by s: at s = 1e4 most q8_1 block sums pass the f16 range, where the
// kernels form the min term from the int8 values instead of the inf s (engine #2293); the reference does the same.
// Ternary rows: PQ2_0 tensors go up as they are (kqt_*_pq2); Q4_0 tensors are taken as exact ternary and go up as
// ggml-hrx's format-90 copy (kqt_*_t2), packed here the way the upload packs them; the reference stays the GGUF
// Q4_0 rows.
// kqt1h_* symbols (one-token ternary rows with an f16 activation, kernels/kqt_tern1_f16.h) take T = 1 and the f32
// activation as it is; their reference is the same dot in double on the f16-rounded activation (the kernel's
// arithmetic up to its f32 sums), and the NMSE vs the f32 activation is reported as for the q8 kernels.

#include "ggml.h"
#include "../kernels/hrx_kernel_ids.h"  // code objects ship opaque kernel ids
#include "gguf.h"
#include "hip/hip-code-objects.h"
#include "hrx-tool-device.h"  // hrx_runtime.h + the owned-group SDK mapping
#include "../kernels/kqt_geometry.h"
#include "../kernels/kqt_t1h_geometry.h"

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#define CHECK(expr)                                                                 \
    do {                                                                            \
        hrx_status_t _s = (expr);                                                   \
        if (!hrx_status_is_ok(_s)) {                                                \
            char * _m = nullptr;                                                    \
            size_t _n = 0;                                                          \
            hrx_status_to_string(_s, &_m, &_n);                                     \
            std::fprintf(stderr, "FAIL %s: %.*s\n", #expr, (int) _n, _m ? _m : ""); \
            std::exit(1);                                                           \
        }                                                                           \
    } while (0)

namespace {

struct Tensor {
    std::string          name;
    ggml_type            type = GGML_TYPE_COUNT;
    int64_t              ne0 = 0, ne1 = 0;
    std::vector<uint8_t> bytes;
};

bool read_tensor(gguf_context * g, ggml_context * meta, FILE * f, const std::string & name, Tensor & t) {
    const int64_t id = gguf_find_tensor(g, name.c_str());
    if (id < 0) {
        return false;
    }
    const ggml_tensor * mt = ggml_get_tensor(meta, name.c_str());
    t.name = name;
    t.type = gguf_get_tensor_type(g, id);
    t.ne0  = mt->ne[0];
    t.ne1  = mt->ne[1];
    t.bytes.resize(gguf_get_tensor_size(g, id));
    const size_t off = gguf_get_data_offset(g) + gguf_get_tensor_offset(g, id);
    return std::fseek(f, (long) off, SEEK_SET) == 0 && std::fread(t.bytes.data(), 1, t.bytes.size(), f) == t.bytes.size();
}

// block_q8_1_x4: per 128 values, halves d0 s0 d1 s1 d2 s2 d3 s3, then 128 int8.
std::vector<uint8_t> quantize_q8_1_x4(const float * x, size_t k, std::vector<float> & dequant, std::vector<double> & sdelta) {
    std::vector<uint8_t> q((k / 128) * 144);
    dequant.resize(k);
    sdelta.resize(k / 32);
    for (size_t blk = 0; blk < k / 32; ++blk) {
        float amax = 0;
        for (int i = 0; i < 32; ++i) {
            amax = std::fmax(amax, std::fabs(x[blk * 32 + i]));
        }
        const float d   = amax / 127.0f;
        const float inv = d != 0 ? 1.0f / d : 0.0f;
        uint8_t *   grp = q.data() + (blk / 4) * 144;
        float       sum = 0;
        for (int i = 0; i < 32; ++i) {
            const float v                = std::round(x[blk * 32 + i] * inv);
            grp[16 + 32 * (blk % 4) + i] = (uint8_t) (int8_t) v;
            sum                         += v;
        }
        const ggml_fp16_t dh = ggml_fp32_to_fp16(d);
        const ggml_fp16_t sh = ggml_fp32_to_fp16(sum * d);
        std::memcpy(grp + 4 * (blk % 4), &dh, 2);
        std::memcpy(grp + 4 * (blk % 4) + 2, &sh, 2);
        const float dd = ggml_fp16_to_fp32(dh);
        double      sx = 0;
        for (int i = 0; i < 32; ++i) {
            dequant[blk * 32 + i] = dd * (float) (int8_t) grp[16 + 32 * (blk % 4) + i];
            sx                   += dequant[blk * 32 + i];
        }
        sdelta[blk] = ggml_fp16_to_fp32(sh) - sx;
    }
    return q;
}

hrx_buffer_t device_buffer(hrx_device_t device, size_t size) {
    hrx_buffer_params_t params = { HRX_MEMORY_TYPE_DEVICE_LOCAL, HRX_MEMORY_ACCESS_ALL, HRX_BUFFER_USAGE_DEFAULT };
    hrx_buffer_t        b      = nullptr;
    CHECK(hrx_allocator_allocate_buffer(hrx_device_allocator(device), params, size, &b));
    return b;
}

const char * fmt_name(ggml_type t) {
    switch (t) {
        case GGML_TYPE_Q4_K: return "q4k";
        case GGML_TYPE_Q5_K: return "q5k";
        case GGML_TYPE_Q6_K: return "q6k";
        case GGML_TYPE_IQ4_XS: return "iq4xs";
        case GGML_TYPE_IQ4_NL: return "iq4nl";
        case GGML_TYPE_Q3_K: return "q3k";
        case GGML_TYPE_Q8_0: return "q80";
        case GGML_TYPE_PQ2_0: return "pq2";
        case GGML_TYPE_Q4_0: return "t2";
        case GGML_TYPE_IQ1_S: return "iq1s";   // engine#2832
        default: return nullptr;
    }
}

// Exact-ternary Q4_0 rows (K a multiple of 256) to format 90: per 256 values d0, d1 (the scales of the two
// 128-value groups) and 64 bytes of codes nibble - 7, value i at bits 2 (i % 4) of byte i / 4. Exits on a nibble
// outside 7..9 or on two nonzero blocks of a group with different scales (the upload refuses those too).
std::vector<uint8_t> pack_t2(const std::vector<uint8_t> & q40) {
    const size_t         units = q40.size() / (8 * 18);
    std::vector<uint8_t> out(units * 68, 0);
    for (size_t u = 0; u < units; ++u) {
        const uint8_t * in = q40.data() + u * 8 * 18;
        uint8_t *       o  = out.data() + u * 68;
        for (int g = 0; g < 2; ++g) {
            uint16_t d = 0;
            bool     have = false;
            for (int b = 0; b < 4; ++b) {
                const uint8_t * blk = in + (4 * g + b) * 18;
                bool            nz  = false;
                for (int j = 0; j < 16; ++j) {
                    const int lo = blk[2 + j] & 15, hi = blk[2 + j] >> 4;
                    if (lo < 7 || lo > 9 || hi < 7 || hi > 9) {
                        std::fprintf(stderr, "Q4_0 tensor is not exact ternary\n");
                        std::exit(1);
                    }
                    nz           = nz || lo != 8 || hi != 8;
                    const int il = 128 * g + 32 * b + j, ih = il + 16;
                    o[4 + il / 4] |= (uint8_t) ((lo - 7) << (2 * (il % 4)));
                    o[4 + ih / 4] |= (uint8_t) ((hi - 7) << (2 * (ih % 4)));
                }
                uint16_t bd;
                std::memcpy(&bd, blk, 2);
                if (nz && have && bd != d) {
                    std::fprintf(stderr, "Q4_0 tensor has differing scales in a 128-value group\n");
                    std::exit(1);
                }
                if (nz) {
                    d    = bd;
                    have = true;
                }
            }
            std::memcpy(o + 2 * g, &d, 2);
        }
    }
    return out;
}

// The bytes the kernel reads for a tensor.
std::vector<uint8_t> device_bytes(const Tensor & t) {
    return t.type == GGML_TYPE_Q4_0 ? pack_t2(t.bytes) : t.bytes;
}

// One row dotted with the dequantized q8 activation, plus the Q4_K/Q5_K min term taken from the q8_1 s
// value the way the kernel does: sum(w * xq) + sum_blocks(minval * (s - sum(xq))), where minval is the
// dequantizer's value for a code of zero.
struct RowRef {
    const ggml_type_traits * tr;
    ggml_type                type;
    int64_t                  k;
    std::vector<float>       w, wz;
    std::vector<uint8_t>     zrow;
    void dot(const uint8_t * row, size_t row_bytes, const std::vector<std::vector<float>> & xq,
             const std::vector<std::vector<double>> & sd, const std::vector<std::vector<float>> & x,
             std::vector<double> & out_q, std::vector<double> & out_f) {
        w.resize(k);
        tr->to_float(row, w.data(), k);
        const bool asym = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K;
        if (asym) {
            const size_t block = ggml_type_size(type);
            zrow.assign(row, row + row_bytes);
            for (int64_t b = 0; b < k / 256; ++b) {
                std::memset(zrow.data() + b * block + 16, 0, block - 16);
            }
            wz.resize(k);
            tr->to_float(zrow.data(), wz.data(), k);
        }
        for (size_t t = 0; t < xq.size(); ++t) {
            double q = 0, f = 0;
            for (int64_t i = 0; i < k; ++i) {
                q += (double) w[i] * xq[t][i];
                f += (double) w[i] * x[t][i];
            }
            if (asym) {
                for (int64_t blk = 0; blk < k / 32; ++blk) {
                    q += (double) wz[blk * 32] * sd[t][blk];
                }
            }
            out_q[t] = q;
            out_f[t] = f;
        }
    }
};

}  // namespace

int main(int argc, char ** argv) {
    if (argc < 5) {
        std::fprintf(stderr,
                     "usage: %s MODEL.gguf mm ROLE TYPE|- T(1..16) [layers] [iters] [symbol|-] [add]\n"
                     "       %s MODEL.gguf swiglu GATE,UP|- T [layers] [iters] [symbol|-]\n",
                     argv[0], argv[0]);
        return 2;
    }
    const std::string mode = argv[2];
    const bool        mm   = mode == "mm";
    int               a    = 3;
    const std::string role = mm ? argv[a++] : "";
    const std::string want_arg = argv[a++];
    const uint32_t    T        = (uint32_t) std::atoi(argv[a++]);
    const int         layers   = argc > a ? std::atoi(argv[a]) : 4;
    const int         iters    = argc > a + 1 ? std::atoi(argv[a + 1]) : 200;
    const char *      sym_arg  = argc > a + 2 && std::strcmp(argv[a + 2], "-") != 0 ? argv[a + 2] : nullptr;
    const bool        add      = mm && (argc > a + 3 ? std::atoi(argv[a + 3]) != 0 : true);
    if (T < 1 || T > 16) {
        std::fprintf(stderr, "T must be 1..16\n");
        return 2;
    }

    ggml_context *   meta = nullptr;
    gguf_init_params gp   = { true, &meta };
    gguf_context *   g    = gguf_init_from_file(argv[1], gp);
    FILE *           f    = std::fopen(argv[1], "rb");
    if (g == nullptr || f == nullptr) {
        std::fprintf(stderr, "cannot open %s\n", argv[1]);
        return 1;
    }
    // ggml type names are lower case ("q5_K" keeps its capital K): compare case-insensitively
    auto lower = [](std::string v) {
        for (char & c : v) {
            c = (char) std::tolower((unsigned char) c);
        }
        return v;
    };
    std::string         want = want_arg == "-" ? "" : lower(want_arg);
    std::vector<Tensor> w0, w1;
    for (int l = 0; l < 256 && (int) w0.size() < layers; ++l) {
        Tensor t0, t1;
        const std::string blk = "blk." + std::to_string(l) + ".";
        if (mm) {
            if (!read_tensor(g, meta, f, blk + role + ".weight", t0)) {
                continue;
            }
            const std::string ty = lower(ggml_type_name(t0.type));
            if (want.empty() && fmt_name(t0.type)) {
                want = ty;
            }
            if (ty != want) {
                continue;
            }
            w0.push_back(std::move(t0));
        } else {
            if (!read_tensor(g, meta, f, blk + "ffn_gate.weight", t0) || !read_tensor(g, meta, f, blk + "ffn_up.weight", t1)) {
                continue;
            }
            const std::string pair = lower(std::string(ggml_type_name(t0.type)) + "," + ggml_type_name(t1.type));
            if (want.empty() && fmt_name(t0.type) && fmt_name(t1.type)) {
                want = pair;
            }
            if (pair != want) {
                continue;
            }
            w0.push_back(std::move(t0));
            w1.push_back(std::move(t1));
        }
    }
    std::fclose(f);
    if (w0.empty() || !fmt_name(w0[0].type) || (!mm && !fmt_name(w1[0].type))) {
        std::fprintf(stderr, "no %s tensors of type %s\n", mm ? role.c_str() : "gate/up", want.c_str());
        return 1;
    }
    const int     layer_count = (int) w0.size();
    const int64_t K = w0[0].ne0, N = w0[0].ne1;
    const char *  t16_suffix = T > 8 ? "_t16" : "";
    std::string   symbol = sym_arg ? sym_arg :
                           mm ? std::string("kqt_mm_") + fmt_name(w0[0].type) + t16_suffix :
                                std::string("kqt_swiglu_") + fmt_name(w0[0].type) + "_" + fmt_name(w1[0].type) + t16_suffix;
    const bool    t16    = std::strstr(symbol.c_str(), "_t16") != nullptr;
    const bool    f16act = symbol.rfind("kqt1h_", 0) == 0;
    if (f16act && T != 1) {
        std::fprintf(stderr, "%s takes one token\n", symbol.c_str());
        return 2;
    }
    if (T > 8 && !t16) {
        std::fprintf(stderr, "%s takes at most 8 tokens (the 16-token build is kqt_*_t16)\n", symbol.c_str());
        return 2;
    }
    // Rows per workgroup from a sweep variant's name (_r<RPW>w<WAVES>u<U>), else the production geometry from
    // kernels/kqt_geometry.h. A code object built by hand must name its geometry: launching a kernel that was
    // compiled for another workgroup shape reads and writes rows outside the tensor (it faulted the device on
    // 2026-10-21), so a symbol without a readable triple is refused rather than guessed.
    uint32_t rpw    = t16 ? (mm ? KQT16_MM_RPW : KQT16_SW_RPW) : (mm ? KQT_MM_RPW : KQT_SW_RPW);
    uint32_t waves  = t16 ? (mm ? KQT16_MM_WAVES : KQT16_SW_WAVES) : (mm ? KQT_MM_WAVES : KQT_SW_WAVES);
    uint32_t blocks = t16 ? (mm ? KQT16_MM_BLOCKS : KQT16_SW_BLOCKS) : (mm ? KQT_MM_BLOCKS : KQT_SW_BLOCKS);
    if (f16act) {
        rpw    = mm ? KQT1H_MM_RPW : KQT1H_SW_RPW;
        waves  = mm ? KQT1H_MM_WAVES : KQT1H_SW_WAVES;
        blocks = 1;
    }
    const bool swept = std::strstr(symbol.c_str(), "_r") != nullptr;
    if (swept) {
        const char * r = std::strstr(symbol.c_str(), "_r");
        if (std::sscanf(r, "_r%uw%uu%u", &rpw, &waves, &blocks) != 3) {
            std::fprintf(stderr, "%s: cannot read the geometry of a sweep symbol (expected _r<RPW>w<WAVES>u<U>)\n",
                         symbol.c_str());
            return 1;
        }
    } else if (const char * g = std::getenv("KQT_GEOMETRY"); g != nullptr && *g != '\0') {
        // a hand-built code object of production symbols names its geometry here: "<RPW>,<WAVES>,<U>"
        if (std::sscanf(g, "%u,%u,%u", &rpw, &waves, &blocks) != 3) {
            std::fprintf(stderr, "KQT_GEOMETRY=%s: expected <RPW>,<WAVES>,<U>\n", g);
            return 1;
        }
    } else if (std::getenv("KQT_CODE_OBJECT") != nullptr) {
        std::fprintf(stderr, "%s: a hand-built code object must name its geometry (_r<RPW>w<WAVES>u<U> or KQT_GEOMETRY): the grid\n"
                             "would otherwise not match the geometry the kernel was compiled with\n", symbol.c_str());
        return 1;
    }
    const uint32_t rows_wg = rpw * waves;
    std::printf("%s %s K=%lld N=%lld T=%u layers=%d %s, %u rows x %u waves x %u blocks, weight MB/layer %.2f\n",
                mm ? role.c_str() : "ffn_gate/up", want.c_str(), (long long) K, (long long) N, T, layer_count,
                symbol.c_str(), rpw, waves, blocks, (w0[0].bytes.size() + (mm ? 0 : w1[0].bytes.size())) / 1e6);
    if (K % 256 != 0 || N % rows_wg != 0) {
        std::fprintf(stderr, "shape not supported (K %% 256, N %% %u)\n", rows_wg);
        return 1;
    }

    std::mt19937                    rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    const char *                    act_scale_env = std::getenv("KQT_ACT_SCALE");
    const float act_scale = act_scale_env != nullptr ? std::strtof(act_scale_env, nullptr) : 1.0f;
    std::vector<std::vector<float>>  x(T), xq(T);
    std::vector<std::vector<double>> sd(T);
    std::vector<uint8_t>             act;
    for (uint32_t t = 0; t < T; ++t) {
        x[t].resize(K);
        for (auto & v : x[t]) {
            v = nd(rng);
        }
        for (int i = 0; i < 8; ++i) {
            x[t][rng() % K] *= 12.0f;
        }
        for (auto & v : x[t]) {
            v *= act_scale;
        }
        if (f16act) {
            // the kernel reads the f32 values; the reference takes them rounded to f16 (RNE)
            xq[t].resize(K);
            sd[t].assign(K / 32, 0.0);
            for (int64_t i = 0; i < K; ++i) {
                xq[t][i] = ggml_fp16_to_fp32(ggml_fp32_to_fp16(x[t][i]));
            }
            const uint8_t * xb = (const uint8_t *) x[t].data();
            act.insert(act.end(), xb, xb + K * sizeof(float));
            continue;
        }
        std::vector<uint8_t> q = quantize_q8_1_x4(x[t].data(), K, xq[t], sd[t]);
        act.insert(act.end(), q.begin(), q.end());
    }
    // Where an f16 s is not finite the kernels take every min term from the int8 values instead, i.e. no s
    // correction: the token loop for the whole output (each wave reads every block of every token, and runs again
    // when it met one), the 9..16-token WMMA swiglu (RPW * WAVES == 16) for that 32-value block of every token.
    if (!f16act) {
        const bool        wmma16 = !mm && t16 && rows_wg == 16;
        std::vector<bool> exact(K / 32, false);
        bool              any = false;
        for (uint32_t t = 0; t < T; ++t) {
            for (int64_t b = 0; b < K / 32; ++b) {
                if (!std::isfinite(sd[t][b])) {
                    exact[b] = true;
                    any      = true;
                }
            }
        }
        for (uint32_t t = 0; t < T; ++t) {
            for (int64_t b = 0; b < K / 32; ++b) {
                if (wmma16 ? exact[b] : any) {
                    sd[t][b] = 0.0;
                }
            }
        }
    }
    std::vector<float> addend((size_t) T * N);
    for (auto & v : addend) {
        v = nd(rng);
    }

    CHECK(hrx_gpu_initialize(0));
    hrx_device_t device = nullptr;
    CHECK(hrx_gpu_device_get(0, &device));
    char arch[64] = {};
    CHECK(hrx_device_get_property(device, HRX_DEVICE_PROPERTY_ARCHITECTURE, arch, sizeof(arch)));
    size_t       co_size = 0;
    const char * co_name = std::getenv("KQT_CODE_OBJECT");
    const void * co      = nullptr;
    std::vector<char> co_file;
    if (co_name != nullptr) {  // a code object built by hand (geometry sweeps)
        FILE * cf = std::fopen(co_name, "rb");
        if (cf == nullptr) {
            std::fprintf(stderr, "cannot open %s\n", co_name);
            return 1;
        }
        std::fseek(cf, 0, SEEK_END);
        co_file.resize(std::ftell(cf));
        std::fseek(cf, 0, SEEK_SET);
        if (std::fread(co_file.data(), 1, co_file.size(), cf) != co_file.size()) {
            return 1;
        }
        std::fclose(cf);
        co      = co_file.data();
        co_size = co_file.size();
    } else {
        co = ggml::hrx::hip_code_object_data("kquant_tokens_q8", arch, &co_size);
    }
    if (co == nullptr) {
        std::fprintf(stderr, "no kquant_tokens_q8 code object for %s\n", arch);
        return 1;
    }
    hrx_executable_t exe = nullptr;
    CHECK(hrx_executable_load_data(device, co, co_size, "amdgpu", arch, &exe));
    uint32_t fn = 0;
    CHECK(hrx_executable_lookup_export_by_name(exe, ::ggml::hrx::addon_kernel_id(symbol.c_str()), &fn));
    hrx_stream_t stream = nullptr;
    CHECK(hrx_stream_create(device, 0, &stream));

    std::vector<hrx_buffer_t> b0(layer_count), b1(layer_count);
    std::vector<size_t>       n0(layer_count), n1(layer_count);
    for (int l = 0; l < layer_count; ++l) {
        const std::vector<uint8_t> d0 = device_bytes(w0[l]);
        n0[l]                         = d0.size();
        b0[l]                         = device_buffer(device, d0.size());
        CHECK(hrx_synchronous_h2d(device, d0.data(), b0[l], 0, d0.size()));
        if (!mm) {
            const std::vector<uint8_t> d1 = device_bytes(w1[l]);
            n1[l]                         = d1.size();
            b1[l]                         = device_buffer(device, d1.size());
            CHECK(hrx_synchronous_h2d(device, d1.data(), b1[l], 0, d1.size()));
        }
    }
    hrx_buffer_t ab = device_buffer(device, act.size());
    CHECK(hrx_synchronous_h2d(device, act.data(), ab, 0, act.size()));
    const size_t out_bytes = (size_t) T * N * sizeof(float);
    hrx_buffer_t eb        = device_buffer(device, out_bytes);
    CHECK(hrx_synchronous_h2d(device, addend.data(), eb, 0, out_bytes));
    hrx_buffer_t ob = device_buffer(device, out_bytes);

    struct {
        uint32_t k, n, t, has_add;
    } constants = { (uint32_t) K, (uint32_t) N, T, add ? 1u : 0u };
    // kqt1h_* loop over row blocks with a grid stride: the grid is capped at KQT1H_GRID_CAP as the matcher launches
    // it; KQT_GRID=n caps it at n instead (0: one workgroup per row block)
    uint32_t grid = (uint32_t) (N / rows_wg);
    if (f16act) {
        const char * gc  = std::getenv("KQT_GRID");
        const int    cap = gc != nullptr && *gc != '\0' ? std::atoi(gc) : KQT1H_GRID_CAP;
        if (cap > 0) {
            const uint32_t per = (grid + (uint32_t) cap - 1) / (uint32_t) cap;
            grid               = (grid + per - 1) / per;
        }
    }
    const hrx_dispatch_config_t config = { { grid, 1, 1 }, { 32u * waves, 1, 1 }, 32 };
    auto dispatch = [&](int l) {
        if (mm) {
            hrx_buffer_ref_t refs[4] = {
                { ab, 0, act.size() }, { b0[l], 0, n0[l] }, { eb, 0, out_bytes }, { ob, 0, out_bytes },
            };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &constants, sizeof(constants), refs, 4, 0));
        } else {
            hrx_buffer_ref_t refs[4] = {
                { ab, 0, act.size() }, { b0[l], 0, n0[l] }, { b1[l], 0, n1[l] }, { ob, 0, out_bytes },
            };
            CHECK(hrx_stream_dispatch(stream, exe, fn, &config, &constants, 3 * sizeof(uint32_t), refs, 4, 0));
        }
    };

    dispatch(0);
    CHECK(hrx_stream_synchronize(stream));
    std::vector<float> y((size_t) T * N);
    CHECK(hrx_synchronous_d2h(device, ob, 0, y.data(), out_bytes));
    if (const char * dump = std::getenv("KQT_DUMP"); dump != nullptr && *dump != '\0') {
        FILE * df = std::fopen(dump, "wb");
        if (df == nullptr || std::fwrite(y.data(), sizeof(float), y.size(), df) != y.size()) {
            std::fprintf(stderr, "cannot write %s\n", dump);
            return 1;
        }
        std::fclose(df);
    }

    RowRef r0{ ggml_get_type_traits(w0[0].type), w0[0].type, K, {}, {}, {} };
    RowRef r1{ mm ? nullptr : ggml_get_type_traits(w1[0].type), mm ? GGML_TYPE_COUNT : w1[0].type, K, {}, {}, {} };
    const size_t rb0 = w0[0].bytes.size() / N, rb1 = mm ? 0 : w1[0].bytes.size() / N;
    std::vector<double> gq(T), gf(T), uq(T), uf(T);
    double err2 = 0, ref2 = 0, err2_f = 0, ref2_f = 0, ref_max = 0, max_abs = 0;
    std::vector<double> ref((size_t) T * N), ref32((size_t) T * N);
    for (int64_t r = 0; r < N; ++r) {
        r0.dot(w0[0].bytes.data() + r * rb0, rb0, xq, sd, x, gq, gf);
        if (!mm) {
            r1.dot(w1[0].bytes.data() + r * rb1, rb1, xq, sd, x, uq, uf);
        }
        for (uint32_t t = 0; t < T; ++t) {
            const size_t i = (size_t) t * N + r;
            if (mm) {
                ref[i]   = gq[t] + (add ? addend[i] : 0.0);
                ref32[i] = gf[t] + (add ? addend[i] : 0.0);
            } else {
                ref[i]   = gq[t] / (1.0 + std::exp(-gq[t])) * uq[t];
                ref32[i] = gf[t] / (1.0 + std::exp(-gf[t])) * uf[t];
            }
            ref_max = std::fmax(ref_max, std::fabs(ref[i]));
        }
    }
    for (size_t i = 0; i < ref.size(); ++i) {
        const double e = y[i] - ref[i];
        err2          += e * e;
        ref2          += ref[i] * ref[i];
        err2_f        += (y[i] - ref32[i]) * (y[i] - ref32[i]);
        ref2_f        += ref32[i] * ref32[i];
        max_abs        = std::fmax(max_abs, std::fabs(e));
    }
    const double nmse = err2 / ref2, nmse_f = err2_f / ref2_f, max_rel = max_abs / ref_max;
    std::printf(f16act ? "check layer0 (%u tokens): NMSE vs f16-activation reference %.3g (max |err|/max|ref| %.3g), NMSE vs f32 "
                         "activation %.3g\n" :
                         "check layer0 (%u tokens): NMSE vs q8-activation reference %.3g (max |err|/max|ref| %.3g), NMSE vs f32 "
                "activation %.3g\n",
                T, nmse, max_rel, nmse_f);
    const bool pass = nmse < 1e-10 && max_rel < 2e-5 && nmse_f < 5e-4;

    for (int i = 0; i < 20; ++i) {
        dispatch(i % layer_count);
    }
    CHECK(hrx_stream_synchronize(stream));
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 0; i < iters; ++i) {
        dispatch(i % layer_count);
    }
    CHECK(hrx_stream_synchronize(stream));
    const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / iters;
    const double mb = (double) n0[0] + (mm ? 0 : n1[0]);  // bytes the kernel reads (format 90 for Q4_0)
    std::printf("timing: %.2f us/dispatch wall (back-to-back, %d iters over %d layers), %.1f GB/s of weights\n", us,
                iters, layer_count, mb / (us * 1e3));

    for (int l = 0; l < layer_count; ++l) {
        hrx_buffer_release(b0[l]);
        if (!mm) {
            hrx_buffer_release(b1[l]);
        }
    }
    hrx_buffer_release(ab);
    hrx_buffer_release(eb);
    hrx_buffer_release(ob);
    hrx_stream_release(stream);
    hrx_executable_release(exe);
    CHECK(hrx_gpu_shutdown());
    gguf_free(g);
    ggml_free(meta);
    std::printf("%s\n", pass ? "PASS" : "FAIL");
    return pass ? 0 : 1;
}
