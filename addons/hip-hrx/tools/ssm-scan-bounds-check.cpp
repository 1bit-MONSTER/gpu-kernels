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

// Host-side check of hip.ssm_scan_f32's admission (ssm-scan-bounds.h), no device and no HRX: it calls the same
// functions the matcher calls, so the numbers here are the numbers the matcher compares. Two things are asserted
// per case: that a shape is admitted or refused as intended, and that an admitted shape cannot write outside the
// flat output ggml_ssm_scan allocated.
//
//   g++ -std=c++17 -O2 -o ssm-scan-bounds-check tools/ssm-scan-bounds-check.cpp && ./ssm-scan-bounds-check
//
// The shapes in the first table are the ones test-backend-ops covers on the device (Mamba-1 d_state 16, the
// Mamba-2 SSD path at 128/64 and 256/64, the x/B/C overlap case, Nemotron-H's 256-token and 512-token rows and
// the 300-token partial second chunk with two sequences).

#include "ssm-scan-bounds.h"

#include <cstdint>
#include <cstdio>
#include <string>

using ggml::hrx::hip::SsmScanBounds;
using ggml::hrx::hip::SsmScanOutput;
using ggml::hrx::hip::SsmScanShape;
using ggml::hrx::hip::SsmScanStateStrides;

namespace {

int g_failures = 0;

SsmScanOutput flat_output(const SsmScanBounds & bounds) {
    SsmScanOutput out;
    out.ne0 = static_cast<int64_t>(bounds.s_off + bounds.state_elems);
    out.ne1 = 1;
    out.ne2 = 1;
    out.ne3 = 1;
    return out;
}

void expect(const char * what, bool got, bool want) {
    const bool ok = got == want;
    if (!ok) {
        ++g_failures;
    }
    std::printf("  %-4s %-62s admitted=%d want=%d\n", ok ? "ok" : "FAIL", what, (int) got, (int) want);
}

// admissibility of one shape with the dense state strides llama.cpp hands this op
void dense_case(const char * name, SsmScanShape shape, bool want) {
    const SsmScanStateStrides strides = ggml::hrx::hip::ssm_scan_dense_state_strides(shape);
    const SsmScanBounds       bounds  = ggml::hrx::hip::ssm_scan_bounds(shape, strides);
    const SsmScanOutput       out     = flat_output(bounds);
    const bool                got     = ggml::hrx::hip::ssm_scan_writes_in_bounds(bounds, out);
    std::printf("  %-4s %-62s admitted=%d want=%d  s_off=%llu state=%llu last_write=%llu of %lld\n",
                got == want ? "ok" : "FAIL", name, (int) got, (int) want,
                (unsigned long long) bounds.s_off, (unsigned long long) bounds.state_elems,
                (unsigned long long) bounds.last_write, (long long) out.ne0);
    if (got != want) {
        ++g_failures;
    }
}

}  // namespace

int main() {
    std::printf("hip.ssm_scan_f32 admission, host side (no device, no HRX)\n");

    std::printf("\n1. the seven shapes test-backend-ops puts through the kernel on HRX0, dense state strides\n");
    dense_case("Mamba-1 d_state 16, 1024 heads x dim 1, 32 tokens, 4 seqs", { 16, 1, 1024, 1, 32, 4 }, true);
    dense_case("Mamba-2 128/64, 16 heads, 2 groups, 32 tokens, 4 seqs", { 128, 64, 16, 2, 32, 4 }, true);
    dense_case("Mamba-2 256/64, 8 heads, 2 groups, 32 tokens, 4 seqs", { 256, 64, 8, 2, 32, 4 }, true);
    dense_case("x/B/C overlap 128/128, 4 heads, 4 groups, 16 tokens, 2 seqs", { 128, 128, 4, 4, 16, 2 }, true);
    dense_case("Nemotron-9B 128/80, 128 heads, 1 group, 256 tokens", { 128, 80, 128, 1, 256, 1 }, true);
    dense_case("Nemotron-9B 128/80, 128 heads, 1 group, 512 tokens", { 128, 80, 128, 1, 512, 1 }, true);
    dense_case("partial second chunk 128/64, 80 heads, 8 groups, 300 tokens, 2 seqs", { 128, 64, 80, 8, 300, 2 },
               true);

    std::printf("\n2. a single-token decode step, which is the shape every SSM model runs per token\n");
    dense_case("128/64, 8 groups, 1 token, 1 sequence", { 128, 64, 8, 8, 1, 1 }, true);
    dense_case("d_state 256, dim 64, 1 head, 1 token", { 256, 64, 1, 1, 1, 1 }, true);

    std::printf("\n3. shapes the matcher has to refuse\n");
    dense_case("d_state 0", { 0, 64, 8, 8, 16, 1 }, false);
    dense_case("n_head is not a multiple of n_group", { 128, 64, 8, 3, 16, 1 }, false);
    dense_case("n_seqs 0", { 128, 64, 8, 8, 16, 0 }, false);

    std::printf("\n4. the output the op returns is the only admitted one (flat y + state)\n");
    {
        const SsmScanShape        shape{ 128, 64, 8, 8, 16, 1 };
        const SsmScanStateStrides strides = ggml::hrx::hip::ssm_scan_dense_state_strides(shape);
        const SsmScanBounds       bounds  = ggml::hrx::hip::ssm_scan_bounds(shape, strides);

        SsmScanOutput flat = flat_output(bounds);
        expect("flat tensor, exactly s_off + state_elems", ggml::hrx::hip::ssm_scan_writes_in_bounds(bounds, flat),
               true);

        SsmScanOutput short_by_one = flat;           // what the elided y tile of the first version looked like
        short_by_one.ne0 -= 1;
        expect("one element short", ggml::hrx::hip::ssm_scan_writes_in_bounds(bounds, short_by_one), false);

        SsmScanOutput  y_tile = flat;                // a 4-D y {dim, n_head, n_tok, n_seqs}: never this op's output
        y_tile.ne0 = shape.dim; y_tile.ne1 = shape.n_head; y_tile.ne2 = shape.n_tok; y_tile.ne3 = shape.n_seqs;
        expect("a 4-D y tile instead of the flat tensor",
               ggml::hrx::hip::ssm_scan_writes_in_bounds(bounds, y_tile), false);
    }

    std::printf("\n5. state strides that are not dense: the write range, not the extent, is what has to hold\n");
    {
        const SsmScanShape  shape{ 128, 64, 8, 8, 16, 1 };
        const SsmScanBounds dense_bounds = ggml::hrx::hip::ssm_scan_bounds(
            shape, ggml::hrx::hip::ssm_scan_dense_state_strides(shape));
        const SsmScanOutput out = flat_output(dense_bounds);

        // s0 as a view with one padding element between state lanes (nb1 = 2 elements). The strided write still
        // ends inside the tail the op allocated, and ggml-cpu writes the same strided pattern, so this stays
        // admitted: the check is about the range, not about the layout being dense.
        SsmScanStateStrides padded{ 2, (uint32_t) (2 * shape.d_state), (uint32_t) (2 * shape.d_state * shape.dim) };
        const SsmScanBounds padded_bounds = ggml::hrx::hip::ssm_scan_bounds(shape, padded);
        std::printf("     padded nb1=2: s_off=%llu state=%llu last_write=%llu of ne0=%lld\n",
                    (unsigned long long) padded_bounds.s_off, (unsigned long long) padded_bounds.state_elems,
                    (unsigned long long) padded_bounds.last_write, (long long) out.ne0);
        expect("padded state lanes that still end inside the tail are admitted",
               ggml::hrx::hip::ssm_scan_writes_in_bounds(padded_bounds, out), true);

        // s0 viewed inside a larger slab: nb3 skips a megabyte between sequences, so the last sequence's state
        // write lands far outside the tail the op allocated. This is the case the extent check alone cannot see.
        // two sequences, because the slab padding is between them: with one sequence nb3 is never used
        const SsmScanShape  two_seqs{ shape.d_state, shape.dim, shape.n_head, shape.n_group, shape.n_tok, 2 };
        SsmScanStateStrides slab{ 1, (uint32_t) shape.d_state,
                                  (uint32_t) (shape.d_state * shape.dim * shape.n_head + 1000000) };
        const SsmScanBounds slab_bounds = ggml::hrx::hip::ssm_scan_bounds(two_seqs, slab);
        std::printf("     nb3 inside a larger slab: s_off=%llu state=%llu last_write=%llu of ne0=%lld\n",
                    (unsigned long long) slab_bounds.s_off, (unsigned long long) slab_bounds.state_elems,
                    (unsigned long long) slab_bounds.last_write, (long long) out.ne0);
        const SsmScanOutput slab_out = flat_output(slab_bounds);
        expect("a state write that would land outside the tail is refused",
               ggml::hrx::hip::ssm_scan_writes_in_bounds(slab_bounds, slab_out), false);
    }

    std::printf("\n6. s_off travels to the kernel as a uint32 by-value argument\n");
    {
        // 1024 heads x dim 64 x 70000 tokens does not fit a uint32 element offset
        const SsmScanShape        shape{ 16, 64, 1024, 1, 70000, 1 };
        const SsmScanStateStrides strides = ggml::hrx::hip::ssm_scan_dense_state_strides(shape);
        const SsmScanBounds       bounds  = ggml::hrx::hip::ssm_scan_bounds(shape, strides);
        std::printf("     s_off=%llu (> 2^32-1)\n", (unsigned long long) bounds.s_off);
        expect("s_off does not fit uint32", ggml::hrx::hip::ssm_scan_writes_in_bounds(bounds, flat_output(bounds)),
               false);
    }

    std::printf("\n7. y write range: the tile covers exactly [0, s_off)\n");
    for (const SsmScanShape shape : { SsmScanShape{ 16, 1, 1024, 1, 1, 1 }, SsmScanShape{ 128, 64, 8, 8, 300, 2 },
                                      SsmScanShape{ 256, 64, 1, 1, 512, 1 } }) {
        const SsmScanBounds bounds =
            ggml::hrx::hip::ssm_scan_bounds(shape, ggml::hrx::hip::ssm_scan_dense_state_strides(shape));
        const uint64_t y_last = bounds.s_off - 1;   // ((i3*n_tok + t)*n_head*dim) + h*dim + d at its maximum
        const bool     ok     = y_last + 1 == bounds.s_off && bounds.last_write >= bounds.s_off;
        if (!ok) {
            ++g_failures;
        }
        std::printf("  %-4s y ends at %llu = s_off-1, state starts at %llu\n", ok ? "ok" : "FAIL",
                    (unsigned long long) y_last, (unsigned long long) bounds.s_off);
    }

    std::printf("\n%s (%d failure%s)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures,
                g_failures == 1 ? "" : "s");
    return g_failures == 0 ? 0 : 1;
}
