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

// Prompt-batch dense matmuls on K-quant (Q3_K..Q6_K) / IQ4 / Q8_0 / NVFP4 / Q2_0 / Q4_1 / PrismML PQ2_0 weights for any token count
// (kernels/hrx_dense_prefill.hip):
//
//   hip.dense_prefill.swiglu  gate = MUL_MAT(Wg, x), up = MUL_MAT(Wu, x), out = SWIGLU(gate, up) with Wg and Wu
//                             of one format; also publishes an f16 copy of out for the down projection
//   hip.dense_prefill.mm      MUL_MAT(W, x) plus up to two following ADDs (a [N] bias and / or a residual
//                             shaped like the output)
//
// Both read x as the shared f16 copy of the input (an existing F16 alternate, or one hrx_dp_f32_to_f16
// dispatch published as the alternate for the other matmuls of the same input).
//
// f16 range (engine #2293): every f16 activation copy these matchers write -- the hrx_dp_f32_to_f16 copy and the
// swiglu f16 output -- holds value * 2^-6 and is published with scale_log2 = kF16ActivationScaleLog2 (the fork's
// kCommonF16ActivationScaleLog2, engine #1962), so a reader that does not ask for that scale never binds it. An F16
// alternate is looked up at 2^-6 first, then unscaled (another producer's copy, read as it is); the kernel gets
// the bound copy's scale as xs_log2 and multiplies its f32 sums by 2^xs_log2 before bias, residual and SwiGLU.
// Without it an activation above 65504 became inf in the narrowing and the result NaN.
//
// Which batches they take (GGML_HRX_HIP_DENSE_PREFILL), at least kMinTokens tokens:
//   unset (auto)  every batch, except where a Loom f16 prefill kernel is faster: 256-aligned batches of
//                 256..2048 tokens of Q4_K (mm, and gate/up pairs) and Q6_K (mm) weights. A Q4_K weight Loom
//                 reads stored (its 8-bit-block kernel, not the f16 one; see loom_fast) is taken here too. Measured, performance
//                 mode: Qwen3-8B pp512 Q4_K/Q6_K Loom f16 2394 tok/s vs these kernels ~2130 at pp507; Qwen3.8-27B
//                 UD-Q4_K_XL pp512 (Q5_K/IQ4_XS on the Loom q8_1 x4 path, mixed gate/up pairs on the f32 WMMA
//                 fallback) 360 tok/s Loom vs 498 with every batch here.
//   1             only the batches the Loom prefill kernels decline (not a multiple of 256, or outside 256..2048).
//   2             every batch.
//   0             off.
// GGML_HRX_DISABLE_DISPATCH=hip.dense_prefill turns both matchers off as well.
// GGML_HRX_HIP_DENSE_PREFILL_M128 (default 1): mm batches of >= 256 tokens use the 128-row, 8-wave,
// 256-column m128_w8_f2 tile (each weight fragment decoded once per 128 tokens instead of 64; engine #390),
// except IQ3_S, whose m128_w8_f2 build spills, and except where it measured slower (see m128_fits).
// Measured 2026-10-19 on gfx1151: Qwen3.8-27B UD-Q4_K_XL pp512/2048/4096 +4.1/+4.7/+4.4%, Qwen3-4B IQ4_XS and
// Q5_K_M +0.6..2.3%, outputs identical (KLD and greedy). =0 turns it off, =2 takes it for every such batch
// (the unconditional rule, for A/B).
// GGML_HRX_HIP_DENSE_PREFILL_GROUP: workgroup raster groups for large batches (see group_tokens).
// GGML_HRX_HIP_DENSE_PREFILL_M128_SB (default 1, =0 turns it off): Q4_K / Q5_K / Q6_K take the m128_w8_f2_sb variant of
// that tile (see m128_sb). It was the default until engine #782: those tiles were measured faster on AMD clang
// 23.0.0git, and on the clang 24.0.0git this box builds with today every _sb instantiation spills to scratch
// (320-576 B/lane vs 0), which cost 3.1x on a Q4_K M>2048 prefill (18.5 -> 65.5 ms at M 16384 / K 2560 / N 9728).
// It is the default again: every format's SB accumulator read now selects values, not the two arrays, so no m128 / m64
// _sb build spills (gpu-kernels#104 did Q4_K, whose default m128 exports are the SB body; this does the rest). Measured
// on gfx1151, Qwen3.8-27B UD-Q4_K_XL, llama-server, decode first, then 3 x 1,754-token prompts, -ub 512, A B A B:
// 515.0 -> 533.1 tok/s steady prefill (+3.5 %), greedy text and every top-5 logprob identical.

#include "dispatch_registration/common/dispatch-mul-mat-common.h"
#include "dispatch_registration/common/dispatch-mul-mat-id-common.h"
#include "dispatch_registration/common/dispatch-q4k-packed-tail.h"
#include "graph/graph-matcher.h"
#include "graph/op-params.h"
#include "hip-hrx-addon.h"
#include "hip/hip-kernel-registry.h"

#include "ggml.h"

#include <cstdint>
#include <cstdlib>
#include <iterator>
#include <limits>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace ggml::hrx {
namespace {

constexpr const char * kCodeObject = "hrx_dense_prefill";

// Scale of the f16 activation copies written here (kXs in kernels/hrx_dense_prefill.hip): value * 2^-6.
constexpr int kF16ActivationScaleLog2 = 6;

// Smaller batches stay on the decode / few-token paths.
constexpr int64_t kMinTokens = 32;
// NVFP4 / Q2_0: the decode paths (the fork's kquant decode, the add-on's token kernels) stop at 8 tokens and
// the only other claimant above that is the generic f32 WMMA matmul, so these take every batch from 9.
constexpr int64_t kMinTokensNarrow = 9;

bool narrow_format(ggml_type type) {
    return type == GGML_TYPE_NVFP4 || type == GGML_TYPE_Q2_0;
}

// PrismML PQ2_0 (Ternary-Bonsai-2-27B): its 2..16-token batches have the kqt_*_pq2 token kernels; from 17 tokens
// the only other claimants are the fork's Loom paths (pp512 188 tok/s on the 27B, 2026-10-24).
constexpr int64_t kMinTokensPQ2 = 17;

int64_t min_tokens(ggml_type type) {
    return type == GGML_TYPE_PQ2_0 ? kMinTokensPQ2 : narrow_format(type) ? kMinTokensNarrow : kMinTokens;
}

// -1 auto (unset), 0 off, 1 remainders only, 2 every batch
int policy() {
    static const int value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_DENSE_PREFILL");
        return env == nullptr || *env == '\0' ? -1 : std::atoi(env);
    }();
    return value;
}

// 256-aligned batches the Loom prefill kernels run
bool loom_aligned(int64_t tokens) {
    return tokens % 256 == 0 && tokens >= 256 && tokens <= 2048;
}

// Loom has a faster f16 prefill kernel for this format at aligned batches (see the policy note above). For Q4_K
// that kernel reads only the packed-rows copy (engine #2137): a weight Loom reads in the stored layout goes to its
// 8-bit-block q8_1_x4 kernel instead, which is slower than these kernels. On Qwen3.8-27B Q4_K_M (every Q4_K weight in
// the file mapping and read stored by decode) that kernel was 69 % of a 512-token ubatch; with these kernels
// instead the 2k-token prefill went 410 -> 489 tok/s at ubatch 512 (503 at 1024), KLD vs the q8_1_x4 path
// 0.000248 over 16 x 512 wikitext tokens (same top token 99.27 %), and no packed copy (Q4K-PREFILL, 2026-11-14).
// GGML_HRX_HIP_DENSE_PREFILL_Q4K_STORED=0 restores the routing before this rule (every 256-aligned Q4_K batch to Loom,
// including the stored-read weights its q8_1_x4 kernel takes): one variable to bisect a regression with. Default 1.
bool q4k_stored_enabled() {
    static const bool value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_DENSE_PREFILL_Q4K_STORED");
        return env == nullptr || *env == '\0' || std::atoi(env) != 0;
    }();
    return value;
}

bool loom_fast(const Value & weight, bool swiglu) {
    if (weight.type == GGML_TYPE_Q4_K) {
        return !q4k_stored_enabled() || !q4k_aligned_prefill_reads_stored(weight);
    }
    return !swiglu && weight.type == GGML_TYPE_Q6_K;
}

bool take(const Value & weight, int64_t tokens, bool swiglu) {
    const ggml_type type = weight.type;
    const int p = policy();
    if (p == 0 || tokens < min_tokens(type)) {
        return false;
    }
    if (p == 2) {
        return true;
    }
    if (p == 1) {
        return !loom_aligned(tokens);
    }
    return !loom_aligned(tokens) || !loom_fast(weight, swiglu);
}

const char * format_name(ggml_type type) {
    switch (type) {
        case GGML_TYPE_Q4_K: return "q4_k";
        case GGML_TYPE_Q5_K: return "q5_k";
        case GGML_TYPE_Q6_K: return "q6_k";
        case GGML_TYPE_Q8_0: return "q8_0";
        case GGML_TYPE_IQ4_XS: return "iq4_xs";
        case GGML_TYPE_IQ4_NL: return "iq4_nl";
        case GGML_TYPE_Q3_K: return "q3_k";
        case GGML_TYPE_IQ3_S: return "iq3_s";
        case GGML_TYPE_NVFP4: return "nvfp4";
        case GGML_TYPE_Q2_0: return "q2_0";
        case GGML_TYPE_PQ2_0: return "pq2_0";
        case GGML_TYPE_Q4_1: return "q4_1";
        case GGML_TYPE_Q4_0: return "q4_0";  // IQ4_NL's layout, linear code map (MTP heads, e.g. Qwen3.8-27B's)
        default: return nullptr;
    }
}

// K is consumed in steps of 64; the kernel reads Q3_K / Q6_K / Q8_0 / IQ4_NL / Q4_0 rows (110-, 210-, 34-, 18-byte
// blocks) with 4-byte loads, so their rows must start 4-byte aligned: an even number of Q3_K / Q6_K
// superblocks per row (K a multiple of 512), Q8_0 / IQ4_NL / Q4_0 K a multiple of 64.
bool k_supported(ggml_type type, int64_t k) {
    if (k <= 0 || k > (1 << 20)) {
        return false;
    }
    switch (type) {
        case GGML_TYPE_Q3_K:
        case GGML_TYPE_IQ3_S:
        case GGML_TYPE_Q6_K: return k % 512 == 0;
        case GGML_TYPE_Q4_K:
        case GGML_TYPE_Q5_K:
        case GGML_TYPE_IQ4_XS: return k % 256 == 0;
        // 18-byte blocks: an even block count keeps every row 4-byte aligned (the kernel's even/odd step loads)
        case GGML_TYPE_Q2_0: return k % 128 == 0;
        // 34-byte 128-value blocks: an even block count keeps every row 4-byte aligned
        case GGML_TYPE_PQ2_0: return k % 256 == 0;
        default: return k % 64 == 0;
    }
}

// Tile choices: rows per workgroup, waves, column fragments per wave, B lane-half pairs (the kernel names'
// _m<rows>_w<waves>_f<fragments>[_sb]). Measured on Qwen3-8B Q4_K_M shapes (tools/dense-prefill-bench.cpp).
struct Tile {
    int  mt, nw, nf;
    bool sb;
};

int m128_mode() {
    static const int value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_DENSE_PREFILL_M128");
        return env == nullptr ? 1 : std::atoi(env);
    }();
    return value;
}

// m128_w8_f2 against the default tiles, dense-prefill-bench on Qwen3.8-27B UD-Q4_K_XL tensors (gfx1151,
// 2026-10-19): slower with few workgroups (N = 1024 at 256 tokens: 8 workgroups, 0.177 vs 0.110 ms; N = 48
// at 256..2048 tokens: 0.156..0.176 vs 0.065..0.107 ms); 5..25% faster on the other measured shapes.
//
// The IQ4_XS at K >= 8192 exclusion in this function is GONE (gpu-kernels#55): its basis was "m128 6-8 % slower than
// m64_w8_f2_sb at 256/512 tokens" (1.50 vs 1.39 ms, 3.01 vs 2.79), a small-batch measurement that stopped being true
// when the _sb tile started spilling under clang 24. Measured on blk.0.ffn_down (IQ4_XS, K=17408, N=5120), A B C C B A
// with every run CPU-reference-checked, bad=0, in two clock states (2900 MHz and 2051 MHz):
//
//   tokens        m128_w8_f2            m64_w4_f2 (plain)     m64_w8_f2_sb (what this branch forced)
//   255/256       2.39 / 3.90 ms       2.54 / 4.39           4.95 / 6.57      <- _sb 1.55..2.07x slower
//   512           3.29 / 6.96          4.23 / 6.66           9.53 / 11.73     <- _sb 1.76..2.90x slower
//   1024          5.90 / 12.17         6.90 / 11.87          17.77 / 22.56    <- _sb 1.90..3.01x slower
//   4096          25.06 / -            33.82 / -             74.83 / -        <- _sb 2.99x slower
//
// Every one of those twelve rows has the _sb tile slowest, and m128 is best or within 4.5 % of best in eleven of them,
// so the exclusion is removed rather than re-tuned. Its own shape caveat stays true and is why the guard below is
// unchanged except for the workgroup bound: m128 still needs tokens >= 256 and N >= 1024, but >= 32 workgroups
// rather than 16 (gpu-kernels#112: 16 admitted it in the only band where it measured slower).
// Below 256 tokens the m64 tile wins on its own terms, not just on availability: at T=192 an m128 tile
// carries 256 rows of which 64 are padding, while three m64 tiles carry exactly 192 -- measured 0.679 ms
// (m64 plain) against 0.773 ms (m128), and 2.9x against the _sb tile that used to be the only m64 built.
bool m128_fits(ggml_type type, int64_t K, int64_t N, int64_t tokens) {
    if (tokens < 256 || type == GGML_TYPE_IQ3_S) {
        return false;
    }
    if (m128_mode() == 2) {
        return true;
    }
    // engine gpu-kernels#112: 16 admitted m128 in the one band where it loses. Measured on Qwen3-0.6B Q4_K
    // (K=1024), five repeats per point in a single ticket, medians, ranges non-overlapping on every non-tie row:
    //
    //   workgroups  16      24      32      36      40
    //   winner      tie     m64     m128    m128    m128        (max m128 deficit in the band: 30 % at wg 24)
    //
    // so 32 separates every measured point and 16 selects m128 for its only losing case. The twelve rows behind the
    // old bound are `blk.0.ffn_down` at N=5120 -> ceil(5120/256) = 20 columns, i.e. 40/80/160/640 workgroups at the
    // tokens measured there (255/256, 512, 1024, 4096), and the "few workgroups" case quoted above is N=1024 at 256
    // tokens = 8, excluded by the bound on both sides of this change. So no recorded row moves.
    const int64_t workgroups = ((tokens + 127) / 128) * ((N + 255) / 256);
    return m128_mode() == 1 && N >= 1024 && workgroups >= 32;
}

// Formats with an m128_w8_f2_sb build (B lane-half pairs). Measured faster than m128_w8_f2 on AMD clang 23.0.0git
// (kernels/hrx_dense_prefill.hip, dp_rf_m128_sb), but that tile's precondition - "compiles without scratch" - does not
// hold on clang 24.0.0git (ROCm/llvm-project e095f1b3): every _sb instantiation spills 320-576 B/lane there, in every
// prefetch slot, for every format, and a Q4_K M>2048 prefill runs 3.1x slower for it (engine #782: 65.5 -> 18.5 ms at
// M 16384 / K 2560 / N 9728, which is the rc-2026-10-31c number those tiles were tuned to). That is why it was off by
// default. It no longer holds: the SB accumulator read selects values for every format, so these builds carry no
// scratch, and the tile is on again (=0 turns it off).
bool sb_format(ggml_type type) {
    return type == GGML_TYPE_Q4_K || type == GGML_TYPE_Q5_K || type == GGML_TYPE_Q6_K;
}

bool sb_enabled() {
    static const bool enabled = [] {
        const char * env = std::getenv("GGML_HRX_HIP_DENSE_PREFILL_M128_SB");
        return env == nullptr || *env == '\0' || std::atoi(env) != 0;
    }();
    return enabled;
}

bool m128_sb(ggml_type type) {
    return sb_enabled() && sb_format(type);
}

Tile mm_tile(ggml_type type, int64_t K, int64_t N, int64_t tokens) {
    if (m128_fits(type, K, N, tokens)) {
        return { 128, 8, 2, m128_sb(type) };
    }
    if (type == GGML_TYPE_Q6_K && tokens >= 256) {
        return { 128, 4, 1, false };  // Q6_K decode is the expensive part: more row reuse per weight fragment
    }
    // K >= 8192 used to take m64_w8_f2_sb for every format but IQ4_XS. That tile spills to scratch on the clang 24 this
    // box builds with (see m128_sb), and it is the slowest m64 tile on every format measured: IQ4_XS in gpu-kernels#55
    // (1.55x at 255 tokens, 2.9x at 512, 3.0x at 1024), and on the Qwen3.8-27B ffn_down tensors (K = 17408, N = 5120),
    // the two passes of sb, plain, sb, plain at T = 127 / 192 / 308 / 400 (dense-prefill-bench, bad = 0 everywhere):
    //   q5_k  2.38 / 3.82 / 5.83 / 8.46 ms -> 0.92 / 1.44 / 2.19 / 2.83     q4_k  2.23 / 3.44 / 6.07 / 7.90 -> 0.91 / 1.27 / 2.12 / 2.75
    //   q6_k  2.69 / 3.86 / 6.47 / 9.01    -> 1.08 / 1.40 / 2.49 / 3.04     iq4_nl 2.17 / 3.41 / 5.82 / 7.90 -> 0.93 / 1.32 / 2.23 / 2.92
    //   q8_0  2.32 / 3.75 / 6.49 / 8.65    -> 0.86 / 1.23 / 1.89 / 2.70     q4_0  2.17 / 3.31 / 5.78 / 7.79 -> 0.82 / 1.22 / 2.00 / 2.56
    // (T = 64 is within the pass-to-pass scatter either way). So every format takes the plain tile. Only batches under
    // 256 tokens reach this branch (m128 takes the rest): a short prompt, or a prompt's last ubatch when it is short.
    // Qwen3.8-27B UD-Q4_K_XL llama-bench, A B B A A B B A: p64 312.7 -> 368.6, p96 266.6 -> 316.5, p128 350.6 -> 418.5,
    // p192 368.6 -> 457.4, p240 354.0 -> 453.8 tok/s (+18..+28 %).
    return { 64, 4, 2, false };
}

// Raster groups for large batches (engine #390, kernels/hrx_dense_prefill.hip dense_gemm): the workgroups of
// one dispatch run in groups of group_m row tiles, row tile fastest, so a weight fragment is fetched about once
// per group_m * MT tokens and the group's rows of x stay cached while it walks the columns.
// GGML_HRX_HIP_DENSE_PREFILL_GROUP: unset = 256-token groups when the f16 x is larger than 32 MiB, 0 = the plain
// order always, N > 0 = N-token groups (rounded down to whole tiles) for every batch.
// dense-prefill-bench, Qwen3.8-27B UD-Q4_K_XL tensors, gfx1151 performance mode, 2026-10-20 (plain -> 256-token
// groups): 4096 tokens Q5_K mm K = 5120 N = 10240 15.00 -> 12.48 ms, N = 17408 25.31 -> 21.32 ms, Q5_K swiglu
// 46.68 -> 38.69 ms, Q6_K mm K = 6144 10.74 -> 7.94 ms; Q5_K mm K = 17408 at 1024 tokens 5.52 -> 5.01 ms; within
// +-3% at up to 2048 tokens with x <= 32 MiB, where Q6_K K = 6144 at 1024 tokens measured 2.05 -> 2.27 ms
// (so those keep the plain order).
int64_t group_tokens(int64_t K, int64_t tokens) {
    static const int64_t value = [] {
        const char * env = std::getenv("GGML_HRX_HIP_DENSE_PREFILL_GROUP");
        return env == nullptr || *env == '\0' ? int64_t{ -1 } : static_cast<int64_t>(std::atoll(env));
    }();
    if (value >= 0) {
        return value;
    }
    constexpr int64_t kGroupedInputBytes = int64_t{ 32 } << 20;
    return tokens * K * static_cast<int64_t>(sizeof(ggml_fp16_t)) > kGroupedInputBytes ? 256 : 0;
}

int64_t group_m(const Tile & t, int64_t K, int64_t tokens) {
    const int64_t g = group_tokens(K, tokens);
    if (g <= 0) {
        return 0;
    }
    const int64_t row_tiles = (tokens + t.mt - 1) / t.mt;
    const int64_t m         = g / t.mt > 0 ? g / t.mt : 1;
    return m < row_tiles ? m : 0;  // one group = the plain order
}

// The fused gate/up pair is the largest GEMM in a block and it used to take the _sb tile unconditionally, so
// GGML_HRX_HIP_DENSE_PREFILL_M128_SB had no effect on an FFN at all (engine#1064). Under the clang 24 toolchain this box
// builds with, the _sb tile carries 320-576 B/lane of scratch where clang 23 needed none: measured on Qwen3.8-27B
// blk.24 gate+up (Q5_K, K=5120, N=17408, T=4096) 201.19 ms / 7.44 TFLOP-s against 70.34 ms / 20.76 TFLOP-s for the plain
// tile, max_err identical (4.44e-04) on both, so 2.86x for the same arithmetic.
//
// The fused dispatch now takes its sb flag from the same predicate as mm_tile(): the three formats the knob governs
// follow GGML_HRX_HIP_DENSE_PREFILL_M128_SB, and every other admitted format takes the plain m128_w8_f1 tile exactly as
// mm_tile() takes the plain m128_w8_f2 tile for those formats. The plain m128 swiglu tile is built for every format
// (kernels/hrx_dense_prefill.hip, DP_INST), and dense-prefill-bench was run per format on this box's real GGUF tensors
// (q4_k/q5_k/q6_k/iq4_xs/q8_0/iq4_nl/q3_k/iq3_s): plain bad=0 and byte-identical to _sb on every output value.
// The <256-token m64 branch follows the same sb rule: both m64_w8_f1 builds exist since gpu-kernels#79 (and both are
// registered since #84, see kSwigluTiles).
Tile swiglu_tile(ggml_type type, int64_t tokens) {
    const bool sb = m128_sb(type);
    // gpu-kernels#76: the <256-token branch used to hardcode `true` because DP_INST built m64_w8_f1 only
    // with _sb. The plain m64 tile is instantiated now (it was a build gap, not a choice), and the _sb
    // variant is measurably slower (the table above: 1.55-2.07x at 255/256), so the small branch takes the
    // plain tile for the formats the knob does not govern, and _sb only where the knob asks for it.
    return tokens >= 256 ? Tile{ 128, 8, 1, sb } : Tile{ 64, 8, 1, sb };
}

std::string symbol(bool swiglu, ggml_type type, const Tile & t) {
    return std::string("hrx_dp_") + (swiglu ? "swiglu_" : "mm_") + format_name(type) + "_m" + std::to_string(t.mt) +
           "_w" + std::to_string(t.nw) + "_f" + std::to_string(t.nf) + (t.sb ? "_sb" : "");
}

int64_t param(const std::map<std::string, int64_t> & p, const char * name) {
    const auto it = p.find(name);
    return it == p.end() ? -1 : it->second;
}

// grid x = row tiles of MT tokens, y = column tiles of 16 * NF * NW outputs
template <int MT, int NW, int NF> bool launch_dense(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const int64_t n = param(p, "N"), t = param(p, "T");
    if (n <= 0 || t <= 0) {
        return false;
    }
    constexpr int64_t cols  = 16 * NF * NW;
    g.workgroup_count = { static_cast<uint32_t>((t + MT - 1) / MT), static_cast<uint32_t>((n + cols - 1) / cols), 1 };
    g.workgroup_size  = { 32u * NW, 1, 1 };
    return true;
}

HipLaunchFunction launch_for(const Tile & t) {
    if (t.mt == 128 && t.nw == 8 && t.nf == 2) {
        return launch_dense<128, 8, 2>;
    }
    if (t.mt == 128 && t.nw == 8 && t.nf == 1) {
        return launch_dense<128, 8, 1>;
    }
    if (t.mt == 128 && t.nw == 4 && t.nf == 1) {
        return launch_dense<128, 4, 1>;
    }
    if (t.mt == 64 && t.nw == 8 && t.nf == 1) {
        return launch_dense<64, 8, 1>;
    }
    if (t.mt == 64 && t.nw == 8 && t.nf == 2) {
        return launch_dense<64, 8, 2>;
    }
    if (t.mt == 64 && t.nw == 4 && t.nf == 2) {
        return launch_dense<64, 4, 2>;
    }
    return nullptr;
}

constexpr const char * kConvertKernel = "hrx_dp_f32_to_f16";

bool launch_convert(const std::map<std::string, int64_t> & p, HipLaunchGeometry & g) {
    const int64_t n = param(p, "n");
    if (n <= 0) {
        return false;
    }
    g.workgroup_count = { static_cast<uint32_t>((n + 1023) / 1024), 1, 1 };
    g.workgroup_size  = { 256, 1, 1 };
    return true;
}

const std::vector<const char *> & shape_parameter_names() {
    static const std::vector<const char *> names = { "K", "N", "T", "in_nb_t", "out_nb_t", "w_nb_n" };
    return names;
}

// Symbols are built per (format, tile); the registry keeps them alive for the process.
bool fits_u32_n(int64_t v) {
    return v > 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max()) - 4;
}

const char * intern(const std::string & s) {
    static std::map<std::string, std::string> * strings = new std::map<std::string, std::string>();
    return strings->emplace(s, s).first->second.c_str();
}

// The tiles register_kernels() registers per format; swiglu-tile-probe asserts that every tile mm_tile() and
// swiglu_tile() can return is one of them (a tile the helpers ask for but nobody registered fails at run time with
// "cataloged kernel ... is not available in the active corpus": gpu-kernels#79's plain m64 swiglu tile, until #84).
// The plain 128-row swiglu tile is built for every format (kernels/hrx_dense_prefill.hip, DP_INST) but was never
// registered because nothing could ask for it: swiglu_tile() returned sb=true unconditionally (engine#1064). Both
// 64-row swiglu builds exist since #79.
constexpr Tile kMmTiles[]     = { { 64, 4, 2, false }, { 64, 8, 2, true }, { 128, 4, 1, false }, { 128, 8, 2, false },
                                  { 128, 8, 2, true } };
constexpr Tile kSwigluTiles[] = { { 128, 8, 1, true }, { 128, 8, 1, false }, { 64, 8, 1, true }, { 64, 8, 1, false } };

// Whether register_kernels() registers tile t of this format (the build exclusions of kernels/hrx_dense_prefill.hip).
bool tile_registered(ggml_type type, const Tile & t, bool swiglu) {
    const Tile * begin = swiglu ? std::begin(kSwigluTiles) : std::begin(kMmTiles);
    const Tile * end   = swiglu ? std::end(kSwigluTiles) : std::end(kMmTiles);
    bool         listed = false;
    for (const Tile * c = begin; c != end; ++c) {
        listed = listed || (c->mt == t.mt && c->nw == t.nw && c->nf == t.nf && c->sb == t.sb);
    }
    if (!listed) {
        return false;
    }
    if (!swiglu && type == GGML_TYPE_IQ3_S && t.mt == 128 && t.nf == 2) {
        return false;  // not built (see mm_tile)
    }
    if (!swiglu && t.mt == 128 && t.nf == 2 && t.sb && type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K &&
        type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q4_1) {
        return false;  // m128_w8_f2_sb is built for these four only
    }
    return true;
}

void register_kernels() {
    static bool done = false;
    if (done) {
        return;
    }
    done = true;
    register_checked_hip_kernel({ kConvertKernel,
                          kCodeObject,
                          { { "input", ResourceAccess::Read }, { "output", ResourceAccess::Write } },
                          { "n" },
                          { "n" },
                          launch_convert });
    const auto & mm_tiles = kMmTiles;
    const auto & swiglu_tiles = kSwigluTiles;
    for (ggml_type type : { GGML_TYPE_Q4_K, GGML_TYPE_Q5_K, GGML_TYPE_Q6_K, GGML_TYPE_Q8_0, GGML_TYPE_IQ4_XS,
                            GGML_TYPE_IQ4_NL, GGML_TYPE_Q3_K, GGML_TYPE_IQ3_S, GGML_TYPE_NVFP4, GGML_TYPE_Q2_0,
                            GGML_TYPE_PQ2_0, GGML_TYPE_Q4_1, GGML_TYPE_Q4_0 }) {
        for (const Tile & t : mm_tiles) {
            if (!tile_registered(type, t, false)) {
                continue;
            }
            std::vector<const char *> params = shape_parameter_names();
            params.push_back("has_bias");
            params.push_back("has_residual");
            params.push_back("group_m");
            params.push_back("xs_log2");
            register_checked_hip_kernel({ intern(symbol(false, type, t)),
                                  kCodeObject,
                                  { { "input", ResourceAccess::Read },
                                    { "weight", ResourceAccess::Read },
                                    { "bias", ResourceAccess::Read },
                                    { "residual", ResourceAccess::Read },
                                    { "output", ResourceAccess::ReadWrite } },
                                  params,
                                  { "N", "T" },
                                  launch_for(t) });
        }
        for (const Tile & t : swiglu_tiles) {
            if (!tile_registered(type, t, true)) {
                continue;
            }
            std::vector<const char *> params = shape_parameter_names();
            params.push_back("group_m");
            params.push_back("xs_log2");
            register_checked_hip_kernel({ intern(symbol(true, type, t)),
                                  kCodeObject,
                                  { { "input", ResourceAccess::Read },
                                    { "gate_weight", ResourceAccess::Read },
                                    { "up_weight", ResourceAccess::Read },
                                    { "output", ResourceAccess::Write },
                                    { "f16_output", ResourceAccess::Write } },
                                  params,
                                  { "N", "T" },
                                  launch_for(t) });
        }
    }
}

// The f16 copy of x shared by the matmuls that read it: an existing F16 alternate of the input (published
// by another matcher, e.g. the Loom prefill ones), or one hrx_dp_f32_to_f16 dispatch published as that
// alternate. (The Loom ggml_copy_f32_f16 behind common_prepare_f16_input fails to JIT when T * K is not a
// multiple of 1024: SUBRANGE/010 on Qwen3-4B, K = 2560, T = 507.) scale_log2 returns the bound copy's scale:
// the alternate's own, or kF16ActivationScaleLog2 for the copy made here.
bool prepare_f16_input(const DispatchMatchContext & context, const Value & input, int64_t K, int64_t T,
                       DispatchMatch & match, DispatchBinding & binding, int & scale_log2) {
    const size_t bytes = static_cast<size_t>(T * K) * sizeof(ggml_fp16_t);
    for (const int candidate : { kF16ActivationScaleLog2, 0 }) {
        if (const CommandPlanAlternateValue * alternate =
                find_alternate_value(context.graph, context.plan, input.id, GGML_TYPE_F16, bytes, candidate)) {
            binding    = { alternate->alternate_value, 0, bytes };
            scale_log2 = candidate;
            return true;
        }
    }
    if (!fits_u32_n(T * K)) {
        return false;
    }
    constexpr const char * name = "hip.dense_prefill.f16";
    const ValueId activation(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    match.transients.push_back({ activation, name, bytes, 256 });
    Dispatch convert;
    convert.kernel = make_kernel_specialization(hip_kernel_ref(kConvertKernel));
    convert.kernel.integer_parameters.emplace("n", T * K);
    convert.bindings.push_back({ input.id, 0, input.byte_count });
    convert.bindings.push_back({ activation, 0, bytes });
    match.dispatches.push_back(std::move(convert));
    Status status;
    if (!match.metadata.append_alternate_value(
            { input.id, activation, GGML_TYPE_F16, bytes, name, kF16ActivationScaleLog2 }, status)) {
        match.status.append(status);
        return false;
    }
    binding    = { activation, 0, bytes };
    scale_log2 = kF16ActivationScaleLog2;
    return true;
}

bool fits_u32(int64_t v) {
    return v >= 0 && v <= static_cast<int64_t>(std::numeric_limits<uint32_t>::max());
}

bool put_shape(Dispatch & d, int64_t K, int64_t N, int64_t T, const Value & w) {
    const int64_t values[] = { K, N, T, K, N, static_cast<int64_t>(w.nb[1]) };
    const auto &  names    = shape_parameter_names();
    for (size_t i = 0; i < names.size(); ++i) {
        if (!fits_u32(values[i])) {
            return false;
        }
        d.kernel.integer_parameters.emplace(names[i], values[i]);
    }
    return true;
}

bool node_uncovered(const DispatchMatchContext & context, const GraphNode * node) {
    size_t index = 0;
    return node != nullptr && context.graph.index().node_index(node, index) && index < context.covered_nodes.size() &&
           !context.covered_nodes[index];
}

// out = W x with W [K, N] (unmodified GGUF rows, supported format), x [K, T] f32 and out [N, T] f32, all
// packed 2-D. Also takes a multi-sequence batch [K, T, S] (S > 1, ne[3] == 1) whose S matrices are a
// contiguous stack of T rows: element (i, j, k) sits at i*4 + j*nb[1] + k*nb[2] and nb[2] == nb[1] * T, so
// the whole batch is layout-identical to [K, T*S] and the kernel's T becomes T*S rows. No matcher has a
// dispatch for that 3-D shape (LFM2's conv in/out projections under --parallel, census gap 5), so it is
// taken even below kMinTokens, where the tile is slower than Loom on 2-D shapes.
struct DenseMatMul {
    const Value * input  = nullptr;
    const Value * weight = nullptr;
    const Value * output = nullptr;
    int64_t       K = 0, N = 0, T = 0;
    bool          batched = false;   // x and out are a flattened multi-sequence batch
};

bool flat_batch_3d(const Value & value) {
    return value.ne[2] > 1 && value.ne[3] == 1 && value.ne[1] >= 1 &&
           value.nb[1] == static_cast<size_t>(value.ne[0]) * sizeof(float) &&
           value.nb[2] == value.nb[1] * static_cast<size_t>(value.ne[1]);
}

bool match_dense(const Graph & graph, const GraphNode * node, DenseMatMul & m) {
    if (node == nullptr || node->op != GGML_OP_MUL_MAT || node->inputs.size() != 2) {
        return false;
    }
    const Value * w   = common_graph_value(graph, node->inputs[0]);
    const Value * x   = common_graph_value(graph, node->inputs[1]);
    const Value * out = common_graph_value(graph, node->output);
    if (w == nullptr || x == nullptr || out == nullptr || format_name(w->type) == nullptr ||
        x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 || !common_is_2d(*w) ||
        !(common_is_2d(*x) || flat_batch_3d(*x)) || !(common_is_2d(*out) || flat_batch_3d(*out)) ||
        !w->contiguous || !x->contiguous || !out->contiguous) {
        return false;
    }
    const bool    batched = flat_batch_3d(*x);
    const int64_t K       = w->ne[0], N = w->ne[1], T = x->ne[1] * x->ne[2];
    if (!k_supported(w->type, K) || x->ne[0] != K || out->ne[0] != N ||
        // N need not be a multiple of the 16-column tile: the kernel clamps its weight reads to N-1 and
        // guards every store with n < p.N, so a ragged last tile computes and is discarded. ZAYA's lm_head
        // has 262147 outputs, three past the 262144 the q6_K matchers bound themselves to (census gap 6).
        out->ne[1] != x->ne[1] || out->ne[2] != x->ne[2] || N < 16 ||
        w->nb[1] != ggml_row_size(w->type, K) || w->alias_source.value >= 0 || w->storage_offset % 16 != 0 ||
        x->storage == out->storage || w->storage == out->storage) {
        return false;
    }
    m = { x, w, out, K, N, T, batched };
    return true;
}

bool match_swiglu(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    DenseMatMul   root;
    if (!graph.has_index() || !match_dense(graph, context.root_node, root) || root.batched ||
        !take(*root.weight, root.T, true)) {
        // a flattened multi-sequence batch stays on the mm path: the gate/up pair's own 3-D case is not
        // measured, and widening it would put an untested shape on the fused SwiGLU dispatch
        return false;
    }
    const std::vector<const GraphNode *> & consumers = graph.index().consumers(context.root_node->output);
    if (consumers.size() != 1 || consumers.front() == nullptr) {
        return false;
    }
    const GraphNode * glu = consumers.front();
    BinaryKind        op;
    if (glu->inputs.size() != 2 || !common_fused_binary_kind_from_params(glu->params, op) ||
        op != BinaryKind::SwiGLU || !node_uncovered(context, glu)) {
        return false;
    }
    const GluParams * glu_params = op_params_as<GluParams>(glu->params);
    if (glu_params != nullptr && glu_params->swapped) {
        return false;
    }
    const bool root_is_gate = glu->inputs[0] == context.root_node->output;
    const bool root_is_up   = glu->inputs[1] == context.root_node->output;
    if (root_is_gate == root_is_up) {
        return false;
    }
    const ValueId     peer_id = root_is_gate ? glu->inputs[1] : glu->inputs[0];
    const GraphNode * peer    = graph.index().producer(peer_id);
    DenseMatMul       other;
    if (peer == nullptr || peer == context.root_node || !node_uncovered(context, peer) ||
        !match_dense(graph, peer, other)) {
        return false;
    }
    const std::vector<const GraphNode *> & peer_consumers = graph.index().consumers(peer_id);
    if (peer_consumers.size() != 1 || peer_consumers.front() != glu) {
        return false;
    }
    if (other.weight->type != root.weight->type || other.input->id != root.input->id || other.K != root.K ||
        other.N != root.N || other.T != root.T || other.weight->nb[1] != root.weight->nb[1] ||
        other.weight->storage == root.weight->storage) {
        return false;
    }
    const Value * output = common_graph_value(graph, glu->output);
    if (output == nullptr || output->type != GGML_TYPE_F32 || !output->contiguous ||
        !common_same_shape(*output, *root.output) || output->alias_source.value >= 0 ||
        output->storage == root.input->storage) {
        return false;
    }
    const DenseMatMul & gate = root_is_gate ? root : other;
    const DenseMatMul & up   = root_is_gate ? other : root;

    DispatchBinding activation;
    int             xs_log2 = 0;
    if (!prepare_f16_input(context, *root.input, root.K, root.T, match, activation, xs_log2)) {
        return false;
    }
    const Tile tile = swiglu_tile(root.weight->type, root.T);
    Dispatch   dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(intern(symbol(true, root.weight->type, tile))));
    if (!put_shape(dispatch, root.K, root.N, root.T, *root.weight)) {
        return false;
    }
    dispatch.kernel.integer_parameters.emplace("group_m", group_m(tile, root.K, root.T));
    dispatch.kernel.integer_parameters.emplace("xs_log2", xs_log2);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ gate.weight->id, 0, gate.weight->byte_count });
    dispatch.bindings.push_back({ up.weight->id, 0, up.weight->byte_count });
    dispatch.bindings.push_back({ output->id, 0, output->byte_count });
    const size_t  f16_bytes = static_cast<size_t>(root.T * root.N) * sizeof(ggml_fp16_t);
    const ValueId f16_output(context.next_plan_value.value + static_cast<int32_t>(match.transients.size()));
    constexpr const char * f16_name = "hip.dense_prefill.swiglu_f16";
    match.transients.push_back({ f16_output, f16_name, f16_bytes, 256 });
    dispatch.bindings.push_back({ f16_output, 0, f16_bytes });
    Status status;
    // the kernel stores the f16 copy at 2^-6 (kXs)
    if (!match.metadata.append_alternate_value(
            { output->id, f16_output, GGML_TYPE_F16, f16_bytes, f16_name, kF16ActivationScaleLog2 }, status)) {
        match.status.append(status);
        return false;
    }
    const GraphNode * gate_node = root_is_gate ? context.root_node : peer;
    const GraphNode * up_node   = root_is_gate ? peer : context.root_node;
    if (!append_covered_node_index_once(graph, context.covered_nodes, gate_node, match.covered_nodes) ||
        !append_covered_node_index_once(graph, context.covered_nodes, up_node, match.covered_nodes) ||
        !append_covered_node_index_once(graph, context.covered_nodes, glu, match.covered_nodes)) {
        return false;
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

bool is_bias_of(const Value & v, int64_t n) {
    if (v.type != GGML_TYPE_F32 || !v.contiguous || v.ne[0] != n || v.storage_offset % 4 != 0) {
        return false;
    }
    for (int i = 1; i < GGML_MAX_DIMS; ++i) {
        if (v.ne[i] != 1) {
            return false;
        }
    }
    return true;
}

bool match_mm(const DispatchMatchContext & context, DispatchMatch & match) {
    const Graph & graph = context.graph;
    DenseMatMul   m;
    if (!graph.has_index() || !match_dense(graph, context.root_node, m)) {
        return false;
    }
    // A ragged output (N not a multiple of 16) is outside every Loom matcher's contract, so this tile takes
    // it at any token count: ZAYA's lm_head has 262147 outputs at 2-4 tokens, where hundreds of nodes would
    // otherwise run on the CPU for a matvec the 16-column tile runs in the ordinary way (census gap 6).
    const bool ragged_output = m.N % 16 != 0;
    if (!(take(*m.weight, m.T, false) || (m.batched && policy() != 0) ||
          (ragged_output && policy() != 0))) {
        return false;
    }
    // up to two single-consumer ADDs: a bias row and / or a residual of the output's shape
    const Value *                  current  = m.output;
    const Value *                  bias     = nullptr;
    const Value *                  residual = nullptr;
    std::vector<const GraphNode *> adds;
    for (int i = 0; i < 2; ++i) {
        const GraphNode * add = common_mul_mat_id_find_only_consumer_with_op(graph, current->id, GGML_OP_ADD);
        if (add == nullptr || !common_mul_mat_id_binary_node_is_add(*add) || add->inputs.size() != 2 ||
            !node_uncovered(context, add)) {
            break;
        }
        const bool    lhs   = add->inputs[0] == current->id;
        const Value * other = common_graph_value(graph, lhs ? add->inputs[1] : add->inputs[0]);
        const Value * sum   = common_graph_value(graph, add->output);
        if (other == nullptr || sum == nullptr || sum->type != GGML_TYPE_F32 || !sum->contiguous ||
            !common_mul_mat_id_same_shape(*sum, *m.output) || (!lhs && add->inputs[1] != current->id)) {
            break;
        }
        // the fused dispatch runs at the MUL_MAT's place, so the addend must be ready by then
        if (const GraphNode * producer = graph.index().producer(other->id)) {
            size_t producer_index = 0;
            if (!graph.index().node_index(producer, producer_index) || producer_index >= context.root_index) {
                break;
            }
        }
        if (bias == nullptr && is_bias_of(*other, m.N)) {
            bias = other;
        } else if (residual == nullptr && other->type == GGML_TYPE_F32 && other->contiguous &&
                   common_mul_mat_id_same_shape(*other, *m.output) && other->storage_offset % 4 == 0) {
            residual = other;
        } else {
            break;
        }
        adds.push_back(add);
        current = sum;
    }
    if (current->storage == m.input->storage || current->storage == m.weight->storage ||
        (bias != nullptr && current->storage == bias->storage)) {
        return false;
    }
    DispatchBinding activation;
    int             xs_log2 = 0;
    if (!prepare_f16_input(context, *m.input, m.K, m.T, match, activation, xs_log2)) {
        return false;
    }
    const Tile tile = mm_tile(m.weight->type, m.K, m.N, m.T);
    Dispatch   dispatch;
    dispatch.kernel = make_kernel_specialization(hip_kernel_ref(intern(symbol(false, m.weight->type, tile))));
    if (!put_shape(dispatch, m.K, m.N, m.T, *m.weight)) {
        return false;
    }
    dispatch.kernel.integer_parameters.emplace("has_bias", bias != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("has_residual", residual != nullptr ? 1 : 0);
    dispatch.kernel.integer_parameters.emplace("group_m", group_m(tile, m.K, m.T));
    dispatch.kernel.integer_parameters.emplace("xs_log2", xs_log2);
    dispatch.bindings.push_back(activation);
    dispatch.bindings.push_back({ m.weight->id, 0, m.weight->byte_count });
    // an unused bias / residual slot binds the weight (read-only; the kernel does not read it)
    const Value * b = bias != nullptr ? bias : m.weight;
    const Value * r = residual != nullptr ? residual : m.weight;
    dispatch.bindings.push_back({ b->id, 0, b->byte_count });
    dispatch.bindings.push_back({ r->id, 0, r->byte_count });
    dispatch.bindings.push_back({ current->id, 0, current->byte_count });
    if (!append_covered_node_index_once(graph, context.covered_nodes, context.root_node, match.covered_nodes)) {
        return false;
    }
    for (const GraphNode * add : adds) {
        if (!append_covered_node_index_once(graph, context.covered_nodes, add, match.covered_nodes)) {
            return false;
        }
    }
    match.dispatches.push_back(std::move(dispatch));
    return true;
}

// The 306 entry in register_hip_dense_prefill_dispatch: only what the 299 entry cannot win, a 256-aligned Q4_K
// batch on a weight Loom reads stored.
bool match_mm_q4k_stored(const DispatchMatchContext & context, DispatchMatch & match) {
    DenseMatMul m;
    if (!context.graph.has_index() || !match_dense(context.graph, context.root_node, m) ||
        m.weight->type != GGML_TYPE_Q4_K || !loom_aligned(m.T) || !q4k_aligned_prefill_reads_stored(*m.weight)) {
        return false;
    }
    return match_mm(context, match);
}

}  // namespace

void register_hip_dense_prefill_dispatch(DispatchRegistryBuilder & registry) {
    if (!hip_code_object_embedded(kCodeObject) || policy() == 0) {
        return;
    }
    register_kernels();
    // swiglu: above the Loom gate/up prefill matchers (common.mul_mat_swiglu.* 285..310); the one-token
    // matchers (kquant 315, hip.dense_kquant_swiglu 330) keep their batches (they take <= 8 tokens; the
    // hip.kquant_tokens matchers at 335 / 190 / 86 take 2..16), and kMinTokens (32) leaves 17..31 to the f32 WMMA path.
    registry.add({ "hip.dense_prefill.swiglu", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 312, DispatchSource::Common,
                   match_swiglu });
    // mm: above the generic f32 WMMA matmuls (common.mul_mat_unary 290, postops 180, plain 80) and below the
    // fused Loom patterns that also start at a MUL_MAT (projection pairs, attention output, SSM conv: 300+).
    // Policy 2 (every batch) goes above all of them.
    registry.add({ "hip.dense_prefill.mm", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, policy() >= 2 ? 320 : 299,
                   DispatchSource::Common, match_mm });
    // mm on a 256-aligned Q4_K batch whose weight Loom reads stored (see loom_fast): the claimant to beat is
    // common.mul_mat.q4_k_q8_1_x4_prefill (305, the 8-bit-block kernel). 306 is the SSM conv's fused projection,
    // which declines exactly these weights (it reads Q4_K only packed), and the 300-level projection pairs and
    // attention output already lost them to 305, so taking them at 306 changes only the kernel. Auto policy only:
    // policy 2 has the 320 entry above, 1 and 0 leave aligned batches to Loom.
    if (policy() == -1 && q4k_stored_enabled()) {
        registry.add({ "hip.dense_prefill.mm_q4k_stored", GGML_OP_MUL_MAT, DispatchMatchKind::Fused, 306,
                       DispatchSource::Common, match_mm_q4k_stored });
    }
}

}  // namespace ggml::hrx
