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

// The admission arithmetic of hip.ssm_scan_f32 as data rather than as a matcher body, so a host program can
// assert it without a device (tools/ssm-scan-bounds-check.cpp). The matcher and the check must call the same
// functions: a transcription on either side would drift.
//
// What the kernel writes (kernels/hip_ssm_scan_f32.hip):
//   y:     dst[((i3*n_tok + t)*n_head*dim) + h*dim + d]                     one float per (i3,t,h,d)
//   state: dst[s_off + i3*s_nb3 + h*s_nb2 + d*s_nb1 + 0 .. d_state-1]       d_state floats per (i3,h,d)
// i.e. the y tile covers exactly [0, s_off) and the new state is appended behind it, addressed with the *state
// tensor's* strides. ggml_ssm_scan allocates one flat output of nelements(x) + d_state*dim*n_head*n_seqs
// elements, so the two numbers the matcher compares are an extent (s_off + state_elems) and the highest index
// the strided write can reach. Those are the same thing only while the state strides are the dense ones.

#pragma once

#include <cstdint>
#include <limits>

namespace ggml::hrx::hip {

struct SsmScanShape {
    int64_t d_state = 0;
    int64_t dim     = 0;
    int64_t n_head  = 0;
    int64_t n_group = 0;
    int64_t n_tok   = 0;
    int64_t n_seqs  = 0;
};

// Element strides of the state tensor s0, in the unit the kernel takes them in. Zero means "not element
// aligned / does not fit the by-value uint32", which the matcher refuses before it gets here.
struct SsmScanStateStrides {
    uint32_t nb1 = 0;
    uint32_t nb2 = 0;
    uint32_t nb3 = 0;
};

// The flat output tensor ggml_ssm_scan returns ("concatenated y + ssm_states").
struct SsmScanOutput {
    int64_t ne0 = 0;
    int64_t ne1 = 0;
    int64_t ne2 = 0;
    int64_t ne3 = 0;
};

struct SsmScanBounds {
    uint64_t s_off       = 0;      // elements of y in front of the new state
    uint64_t state_elems = 0;      // elements of the new state
    uint64_t last_write  = 0;      // highest element index of dst the kernel writes
    bool     shape_ok    = false;  // the shape fields are usable at all
};

inline SsmScanBounds ssm_scan_bounds(const SsmScanShape & shape, const SsmScanStateStrides & strides) {
    SsmScanBounds bounds;
    if (shape.d_state <= 0 || shape.dim <= 0 || shape.n_head <= 0 || shape.n_group <= 0 || shape.n_tok <= 0 ||
        shape.n_seqs <= 0 || shape.n_head % shape.n_group != 0) {
        return bounds;
    }
    const uint64_t d_state = static_cast<uint64_t>(shape.d_state);
    const uint64_t dim     = static_cast<uint64_t>(shape.dim);
    const uint64_t n_head  = static_cast<uint64_t>(shape.n_head);
    const uint64_t n_tok   = static_cast<uint64_t>(shape.n_tok);
    const uint64_t n_seqs  = static_cast<uint64_t>(shape.n_seqs);

    bounds.s_off       = n_head * dim * n_tok * n_seqs;
    bounds.state_elems = d_state * dim * n_head * n_seqs;
    // Highest state index: last sequence, last head, last dim, last state element.
    const uint64_t tail = bounds.s_off + (n_seqs - 1) * strides.nb3 + (n_head - 1) * strides.nb2 +
                          (dim - 1) * strides.nb1;
    bounds.last_write = tail + d_state - 1;
    bounds.shape_ok   = true;
    return bounds;
}

// The output has to be the flat tensor the op returns, and nothing else.
inline bool ssm_scan_output_matches(const SsmScanBounds & bounds, const SsmScanOutput & out) {
    if (!bounds.shape_ok || bounds.state_elems > std::numeric_limits<uint64_t>::max() - bounds.s_off) {
        return false;
    }
    return out.ne0 == static_cast<int64_t>(bounds.s_off + bounds.state_elems) && out.ne1 == 1 && out.ne2 == 1 &&
           out.ne3 == 1;
}

// This is the check that stands between the kernel and an out-of-range write into dst. `s_off` also travels to
// the kernel as a by-value uint32, so it has to fit that first.
inline bool ssm_scan_writes_in_bounds(const SsmScanBounds & bounds, const SsmScanOutput & out) {
    if (!ssm_scan_output_matches(bounds, out)) {
        return false;
    }
    if (bounds.s_off > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    // The strided state write has to end inside the tail the op allocated. With the dense state strides this is
    // an equality-free "<=" by construction; with padded or otherwise larger strides it is the only thing that
    // notices the write would run past the tensor.
    return bounds.last_write < bounds.s_off + bounds.state_elems &&
           bounds.last_write < static_cast<uint64_t>(out.ne0);
}

// The dense strides of a {d_state, dim, n_head, n_seqs} tensor, in elements: what llama.cpp's recurrent memory
// hands this op. Anything else still has to pass ssm_scan_writes_in_bounds().
inline SsmScanStateStrides ssm_scan_dense_state_strides(const SsmScanShape & shape) {
    SsmScanStateStrides strides;
    if (shape.d_state > 0 && shape.dim > 0 &&
        static_cast<uint64_t>(shape.d_state) * static_cast<uint64_t>(shape.dim) <=
            std::numeric_limits<uint32_t>::max()) {
        strides.nb1 = 1;
        strides.nb2 = static_cast<uint32_t>(shape.d_state);
        strides.nb3 = static_cast<uint32_t>(static_cast<uint64_t>(shape.d_state) * static_cast<uint64_t>(shape.dim));
    }
    return strides;
}

}  // namespace ggml::hrx::hip
