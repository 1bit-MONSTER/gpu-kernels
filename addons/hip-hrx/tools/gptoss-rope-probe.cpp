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

// gptoss-rope-probe: the hip.gptoss.rope_kv matcher must decline ROPE(truncate=false) and compare the truncate
// flag when pairing Q and K ROPE nodes (engine #4625 / gpu-kernels follow-up).
//
// The fused kernel carries corr0/corr1 computed by ggml_rope_yarn_corr_dims_truncated (the six-argument helper
// kept for the add-on), so a non-truncating ROPE cannot use it. This includes the matcher implementation and
// exercises the same predicate rope_node() calls plus same_rope(); no device, no HRX.
//
//   gptoss-rope-probe      # exit 0 when the matcher refuses truncate=false and distinguishes the flag
#include "../dispatch-hip-gptoss-rope.cpp"

#include <cstdio>
#include <string>

using namespace ggml::hrx;

static int failures = 0;

static void expect(bool ok, const std::string & what) {
    std::printf("%-72s %s\n", what.c_str(), ok ? "ok" : "MISMATCH");
    if (!ok) {
        ++failures;
    }
}

int main() {
    RopeParams base;
    base.n_dims      = 64;
    base.mode        = GGML_ROPE_TYPE_NEOX;
    base.n_ctx_orig  = 4096;
    base.freq_base   = 1000000.0f;
    base.freq_scale  = 0.75f;
    base.ext_factor  = 1.0f;
    base.attn_factor = 1.0f;
    base.beta_fast   = 32.0f;
    base.beta_slow   = 1.0f;
    base.truncate    = true;

    expect(rope_truncate_supported(base), "truncate=true is admitted by the matcher predicate");
    RopeParams no_truncate = base;
    no_truncate.truncate   = false;
    expect(!rope_truncate_supported(no_truncate), "truncate=false is declined by the matcher predicate");

    expect(same_rope(base, base), "same_rope accepts identical params");
    expect(same_rope(no_truncate, no_truncate), "same_rope accepts two identical truncate=false params");
    expect(!same_rope(base, no_truncate), "same_rope rejects Q truncate=true / K truncate=false");
    expect(!same_rope(no_truncate, base), "same_rope rejects Q truncate=false / K truncate=true");

    auto differs = [&](const char * name, const auto & mutate) {
        RopeParams other = base;
        mutate(other);
        expect(!same_rope(base, other), std::string("same_rope rejects changed ") + name);
    };
    differs("n_dims", [](RopeParams & p) { p.n_dims = 32; });
    differs("mode", [](RopeParams & p) { p.mode = GGML_ROPE_TYPE_NORMAL; });
    differs("n_ctx_orig", [](RopeParams & p) { p.n_ctx_orig = 8192; });
    differs("freq_base", [](RopeParams & p) { p.freq_base = 10000.0f; });
    differs("freq_scale", [](RopeParams & p) { p.freq_scale = 0.5f; });
    differs("ext_factor", [](RopeParams & p) { p.ext_factor = 0.0f; });
    differs("attn_factor", [](RopeParams & p) { p.attn_factor = 0.5f; });
    differs("beta_fast", [](RopeParams & p) { p.beta_fast = 16.0f; });
    differs("beta_slow", [](RopeParams & p) { p.beta_slow = 2.0f; });
    differs("truncate", [](RopeParams & p) { p.truncate = false; });

    std::printf("\n%s (%d mismatch%s)\n", failures == 0 ? "PASS" : "FAIL", failures, failures == 1 ? "" : "es");
    return failures == 0 ? 0 : 1;
}
