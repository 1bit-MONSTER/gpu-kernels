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

// Short causal depthwise conv over a prompt, as the gated-delta-net layers build it:
//   window[j, c]  = j < P ? state[j, c] : x[j - P, c]           (CONCAT along dim 0, P = taps - 1)
//   out[c, t]     = silu(sum_k w[k, c] * window[t + k, c])     (SSM_CONV + SILU)
// One pass writes both: the window is still read by the conv-state cache updates.
// Tile: 64 channels x 64 time steps; x and out are channel-fastest, window is time-fastest, so the
// tile goes through LDS once and is written transposed.
// Strides in floats: state [P, C] (s_c per channel), x element (t, c) at t * x_t + c * x_c,
// window [P + T, C] packed, w [taps, C] packed, out [C, T] packed.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace convwin {
constexpr uint32_t kC       = 64;
constexpr uint32_t kT       = 64;
constexpr uint32_t kMaxP    = 7;
constexpr uint32_t kThreads = 256;
}  // namespace convwin

extern "C" __global__ void __launch_bounds__(convwin::kThreads)
HRX_SYM(hrx_conv_window_silu)(const float * __restrict__ state, const float * __restrict__ x, const float * __restrict__ w,
                     float * __restrict__ window, float * __restrict__ out, uint32_t channels, uint32_t tokens,
                     uint32_t taps, uint32_t s_c, uint32_t x_t, uint32_t x_c) {
    using namespace convwin;
    __shared__ float tile[kT + kMaxP][kC + 1];

    const uint32_t P  = taps - 1;
    const uint32_t c0 = blockIdx.x * kC;
    const uint32_t t0 = blockIdx.y * kT;
    const uint32_t tc = threadIdx.x & (kC - 1);  // channel within the tile
    const uint32_t tr = threadIdx.x / kC;        // 0..3
    const uint32_t c  = c0 + tc;

    // rows j = t0 .. t0 + kT + P - 1 of the window (window row j = x row j - P, or state row j)
    for (uint32_t r = tr; r < kT + P; r += kThreads / kC) {
        const uint32_t j = t0 + r;
        float          v = 0.0f;
        if (c < channels && j < P + tokens) {
            v = j < P ? state[(size_t) c * s_c + j] : x[(size_t) (j - P) * x_t + (size_t) c * x_c];
        }
        tile[r][tc] = v;
    }
    __syncthreads();

    // conv + silu, channel-fastest writes
    if (c < channels) {
        float wk[kMaxP + 1];
        for (uint32_t k = 0; k < taps; ++k) {
            wk[k] = w[(size_t) c * taps + k];
        }
        for (uint32_t r = tr; r < kT; r += kThreads / kC) {
            const uint32_t t = t0 + r;
            if (t < tokens) {
                float s = 0.0f;
                for (uint32_t k = 0; k < taps; ++k) {
                    s += wk[k] * tile[r + k][tc];
                }
                out[(size_t) t * channels + c] = s / (1.0f + __expf(-s));
            }
        }
    }

    // window, time-fastest: tile y owns window rows [t0 + P, t0 + P + kT); tile 0 also the P state rows
    const uint32_t rows_win = P + tokens;
    for (uint32_t i = threadIdx.x; i < kC * (kT + P); i += kThreads) {
        const uint32_t cc = i / (kT + P);
        const uint32_t r  = i - cc * (kT + P);
        const uint32_t j  = t0 + r;
        if ((r >= P || blockIdx.y == 0) && c0 + cc < channels && j < rows_win) {
            window[(size_t) (c0 + cc) * rows_win + j] = tile[r][cc];
        }
    }
}
