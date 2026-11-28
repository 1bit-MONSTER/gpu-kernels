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

// swiglu-tile-probe: which dense-prefill tile does the fused FFN dispatch ask for? (engine#1064)
//
// The bench in this directory times kernels; it cannot say what the *dispatcher* selects, and the two are different
// claims. This includes the matcher implementation and prints the tile table it decides from, so one run answers "does
// GGML_HRX_HIP_DENSE_PREFILL_M128_SB reach the fused gate/up dispatch?" without a device.
//
// The knob is read once per process (static), so the two settings are two runs:
//
//   swiglu-tile-probe sb      # with GGML_HRX_HIP_DENSE_PREFILL_M128_SB unset or 1
//   swiglu-tile-probe plain   # with GGML_HRX_HIP_DENSE_PREFILL_M128_SB=0
//
// Invariants asserted in both runs (they must not depend on the knob):
//   * the <256-token (decode) branch is the 64-row tile, and its sb flag is the same as the >=256 branch's: it follows
//     the knob for the three formats the knob governs and is plain for the rest (gpu-kernels#79 built the plain
//     m64_w8_f1 for every format; before that the branch was _sb-only);
//   * every other admitted format takes the plain m128_w8_f1 tile at >=256 tokens, exactly as mm_tile() takes the plain
//     m128_w8_f2 tile for those formats (the plain swiglu tile is built for every format: DP_INST);
//   * the tile shapes chosen for mm are unchanged (only the sb flag follows the knob);
//   * every tile mm_tile() and swiglu_tile() can return is one register_kernels() registers (tile_registered).
#include "../dispatch-hip-dense-prefill.cpp"

#include <cstdio>
#include <cstring>
#include <string>
#include <utility>

using namespace ggml::hrx;

static int failures = 0;

static void expect(bool ok, const std::string & what) {
    std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "MISMATCH");
    if (!ok) {
        ++failures;
    }
}

static std::string describe(const Tile & t) {
    char buf[64];
    std::snprintf(buf, sizeof(buf), "m%u_w%u_f%u%s", t.mt, t.nw, t.nf, t.sb ? "_sb" : "");
    return buf;
}

int main(int argc, char ** argv) {
    if (argc != 2 || (std::strcmp(argv[1], "sb") != 0 && std::strcmp(argv[1], "plain") != 0)) {
        std::fprintf(stderr, "usage: %s sb|plain   (matching GGML_HRX_HIP_DENSE_PREFILL_M128_SB unset/1 vs 0)\n", argv[0]);
        return 2;
    }
    const bool want_sb = std::strcmp(argv[1], "sb") == 0;
    const char * env = std::getenv("GGML_HRX_HIP_DENSE_PREFILL_M128_SB");
    std::printf("mode=%s  GGML_HRX_HIP_DENSE_PREFILL_M128_SB=%s\n\n", argv[1], env ? env : "(unset)");

    // 1. the three formats the knob governs: the FFN tile follows it
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K }) {
        const Tile t = swiglu_tile(type, 4096);
        expect(t.mt == 128 && t.nw == 8 && t.nf == 1 && t.sb == want_sb,
               std::string("ffn ") + format_name(type) + " T=4096 -> " + describe(t) + " (want m128_w8_f1" +
                   (want_sb ? "_sb" : "") + ")");
    }

    // 2. every format the knob does not govern takes the plain tile at >=256 tokens, exactly as mm_tile() does
    for (ggml_type type : { GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS, GGML_TYPE_IQ4_NL, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S,
                            GGML_TYPE_NVFP4, GGML_TYPE_Q2_0, GGML_TYPE_PQ2_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0 }) {
        const Tile t = swiglu_tile(type, 4096);
        expect(t.mt == 128 && t.nw == 8 && t.nf == 1 && !t.sb,
               std::string("ffn ") + format_name(type) + " T=4096 -> " + describe(t) + " (want m128_w8_f1 plain, as mm)");
    }

    // 3. decode: the 64-row tile with the same sb rule as 1 and 2 -- the knob for the three governed formats, plain for
    //    the rest (both m64_w8_f1 builds exist since gpu-kernels#79, and both are registered since #84)
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS,
                            GGML_TYPE_IQ4_NL, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S, GGML_TYPE_NVFP4, GGML_TYPE_Q2_0,
                            GGML_TYPE_PQ2_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0 }) {
        const bool governed = type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
        const bool sb       = governed && want_sb;
        for (int64_t tokens : { int64_t{ 1 }, int64_t{ 128 }, int64_t{ 255 } }) {
            const Tile t = swiglu_tile(type, tokens);
            expect(t.mt == 64 && t.nw == 8 && t.nf == 1 && t.sb == sb,
                   std::string("ffn ") + format_name(type) + " T=" + std::to_string(tokens) + " -> " + describe(t) +
                       " (want m64_w8_f1" + (sb ? "_sb" : "") + ")");
        }
    }

    // 4. mm is the reference behaviour the FFN now matches: same knob, same formats
    const Tile mm = mm_tile(GGML_TYPE_Q5_K, 5120, 17408, 4096);
    expect(mm.mt == 128 && mm.nw == 8 && mm.nf == 2 && mm.sb == want_sb,
           std::string("mm q5_k K=5120 N=17408 T=4096 -> ") + describe(mm) + " (want m128_w8_f2" +
               (want_sb ? "_sb" : "") + ")");
    const Tile mm_q8 = mm_tile(GGML_TYPE_Q8_0, 5120, 5120, 4096);
    expect(mm_q8.sb == false, std::string("mm q8_0 K=5120 N=5120 T=4096 -> ") + describe(mm_q8) + " (want no _sb)");

    // 5. completeness: every tile the two helpers can return is registered for that format (gpu-kernels#84: #79's plain
    //    m64 swiglu tile was asked for and never registered, and every HIP swiglu batch under 256 tokens failed to
    //    resolve its kernel at run time). Token counts span both branches; the mm shapes span every mm_tile() branch.
    int checked = 0, missing = 0;
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS,
                            GGML_TYPE_IQ4_NL, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S, GGML_TYPE_NVFP4, GGML_TYPE_Q2_0,
                            GGML_TYPE_PQ2_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0 }) {
        for (int64_t tokens : { 1, 32, 128, 255, 256, 512, 1024, 2048, 4096 }) {
            const Tile sw = swiglu_tile(type, tokens);
            ++checked;
            if (!tile_registered(type, sw, true)) {
                ++missing;
                expect(false, std::string("registered: swiglu ") + format_name(type) + " T=" + std::to_string(tokens) +
                                  " -> " + describe(sw));
            }
            for (const auto & kn : { std::pair<int64_t, int64_t>{ 5120, 17408 }, { 17408, 5120 }, { 5120, 10240 },
                                     { 5120, 6144 }, { 8192, 1024 }, { 2048, 512 }, { 5120, 16 } }) {
                const Tile mm = mm_tile(type, kn.first, kn.second, tokens);
                ++checked;
                if (!tile_registered(type, mm, false)) {
                    ++missing;
                    expect(false, std::string("registered: mm ") + format_name(type) + " K=" + std::to_string(kn.first) +
                                      " N=" + std::to_string(kn.second) + " T=" + std::to_string(tokens) + " -> " +
                                      describe(mm));
                }
            }
        }
    }
    expect(missing == 0, "every tile mm_tile()/swiglu_tile() returns is registered (" + std::to_string(checked) +
                             " cases, " + std::to_string(missing) + " missing)");

    std::printf("\n%s (%d mismatch%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "es");
    return failures == 0 ? 0 : 1;
}
