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

// GGML_OP_SSM_SCAN, f32: the Mamba scan, any token count, Mamba-1 and Mamba-2 alike.
//
// ggml-hrx has no SSM_SCAN matcher at all - the op is only listed in zero_output_elision_safe_op - so a
// Zamba2/Zamba/BlackMamba/Jamba/granite-hybrid/falcon-h1 graph splits and the scan runs on the CPU in
// every layer. The reference is ggml_compute_forward_ssm_scan_f32 (ggml-cpu/ops.cpp):
//
//   for each sequence i3, token t, head h, dim d:
//       dt_soft_plus = softplus(dt[h])
//       dA           = exp(dt_soft_plus * A[h])        Mamba-2, A is {1, n_head}
//                    = exp(dt_soft_plus * A[n, h])    Mamba-1, A is {d_state, n_head}
//       x_dt         = x[d, h] * dt_soft_plus
//       for n in d_state:
//           state[n] = state[n] * dA + B[n, g] * x_dt
//           sumf    += state[n] * C[n, g]
//       y[d, h, t, i3] = sumf
//   new state -> dst + s_off (the op appends the state behind its own output in the same tensor)
//
// One wave per (head, dim) pair of one sequence, lane = d_state element: d_state <= 32 keeps one register
// per lane, 128 two and 256 (Falcon-H1) eight. gfx11 (RDNA) runs wave32 - every other kernel in this add-on
// is written that way - so the wave here is 32 lanes and a 256-thread workgroup is 8 waves. Traffic is sequential in time
// inside the wave; the only cross-lane step is the C-weighted reduction of the d_state elements, so one
// wave shuffle is enough - no LDS, no barrier, and the token loop needs no sync because every wave owns
// its own state registers. Unlike the CUDA ssm_scan_f32_group this does not specialise on n_tok: the scan
// runs at every token count (there is no SSD matmul path here), because the token loop is already
// parallel over n_head * dim * n_seqs waves - Zamba2-2.7B has 80 heads x 64 dim = 5120 waves per token.
//
// Bindings: s0 (state rows, read), x, dt, A, B, C, ids (int32), dst (write; y, then the new state at s_off).
// Parameters: d_state, dim, n_head, n_group, n_tok, every source stride in elements, s_off in elements
// (uint32: the loader packs every by-value argument as one), and a_per_state (1 for Mamba-1's element-wise A).
// Grid: (ceil(n_head * dim / 8), n_seqs) workgroups of 256 threads = 8 wave32 waves.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

namespace {
constexpr uint32_t kThreads         = 256;
constexpr uint32_t kWave            = 32;  // gfx11 is wave32; the rest of this add-on is written the same way
constexpr uint32_t kWavesPerWg      = kThreads / kWave;
constexpr uint32_t kMaxStatePerLane = 8;   // d_state <= kWave * 8 = 256
}  // namespace

extern "C" __global__ void __launch_bounds__(kThreads)
HRX_SYM(hip_ssm_scan_f32)(const float * __restrict__ s0, const float * __restrict__ x,
                          const float * __restrict__ dt, const float * __restrict__ A,
                          const float * __restrict__ B, const float * __restrict__ C,
                          const int32_t * __restrict__ ids, float * __restrict__ dst,
                          uint32_t d_state, uint32_t dim, uint32_t n_head, uint32_t n_group, uint32_t n_tok,
                          uint32_t s_nb1, uint32_t s_nb2, uint32_t s_nb3,
                          uint32_t x_nb1, uint32_t x_nb2, uint32_t x_nb3,
                          uint32_t dt_nb1, uint32_t dt_nb2, uint32_t a_nb1,
                          uint32_t b_nb1, uint32_t b_nb2, uint32_t b_nb3,
                          uint32_t c_nb1, uint32_t c_nb2, uint32_t c_nb3,
                          uint32_t s_off, uint32_t a_per_state) {
    const uint32_t lane = threadIdx.x % kWave;
    const uint32_t wave = blockIdx.x * kWavesPerWg + threadIdx.x / kWave;
    const uint32_t hdim = n_head * dim;
    if (wave >= hdim) {
        return;
    }

    const uint32_t h  = wave / dim;
    const uint32_t d  = wave % dim;
    const uint32_t g  = h / (n_head / n_group);   // repeat_interleave over the groups
    const uint32_t i3 = blockIdx.y;

    // the state rows the gathered sequence reads: {d_state, dim, n_head, n_seqs} at ids[i3]
    const float * s_in  = s0 + (size_t) ids[i3] * s_nb3 + (size_t) h * s_nb2 + (size_t) d * s_nb1;
    float *       s_out = dst + s_off + (size_t) i3 * s_nb3 + (size_t) h * s_nb2 + (size_t) d * s_nb1;

    float state[kMaxStatePerLane];
    #pragma unroll
    for (uint32_t j = 0; j < kMaxStatePerLane; ++j) {
        const uint32_t n = kWave * j + lane;
        state[j] = n < d_state ? s_in[n] : 0.0f;
    }

    const float * Aw = A + (size_t) h * a_nb1;

    for (uint32_t t = 0; t < n_tok; ++t) {
        const float dt_raw = dt[(size_t) i3 * dt_nb2 + (size_t) t * dt_nb1 + h];
        // ggml_compute_softplus_f32: log1p(exp(v)) below 20, the identity above
        const float dt_soft_plus = dt_raw <= 20.0f ? log1pf(expf(dt_raw)) : dt_raw;
        const float x_dt = x[(size_t) i3 * x_nb3 + (size_t) t * x_nb2 + (size_t) h * x_nb1 + d] * dt_soft_plus;

        const size_t bc = (size_t) i3 * b_nb3 + (size_t) t * b_nb2 + (size_t) g * b_nb1;
        const size_t cc = (size_t) i3 * c_nb3 + (size_t) t * c_nb2 + (size_t) g * c_nb1;

        float sumf = 0.0f;
        #pragma unroll
        for (uint32_t j = 0; j < kMaxStatePerLane; ++j) {
            const uint32_t n = kWave * j + lane;
            if (n >= d_state) {
                break;
            }
            const float dA = expf(dt_soft_plus * (a_per_state ? Aw[n] : Aw[0]));
            state[j] = state[j] * dA + B[bc + n] * x_dt;
            sumf += state[j] * C[cc + n];
        }

        // the d_state reduction lives inside the wave (32 lanes on gfx11)
        #pragma unroll
        for (uint32_t off = kWave / 2; off > 0; off >>= 1) {
            sumf += __shfl_xor(sumf, off, kWave);
        }
        if (lane == 0) {
            dst[((size_t) i3 * n_tok + t) * hdim + (size_t) h * dim + d] = sumf;
        }
    }

    #pragma unroll
    for (uint32_t j = 0; j < kMaxStatePerLane; ++j) {
        const uint32_t n = kWave * j + lane;
        if (n < d_state) {
            s_out[n] = state[j];
        }
    }
}
