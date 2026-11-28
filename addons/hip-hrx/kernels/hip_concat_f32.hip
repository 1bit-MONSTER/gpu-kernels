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

// GGML_OP_CONCAT for f32 along any dim, with strided sources (any element-aligned strides)
// and a contiguous destination [ne0, ne1, ne2, ne3]. ggml-hrx's Loom path covers dim 0 only, so
// ZAYA's prompt-time cca_hs_d concat (dim 1, the previous hidden state then the shifted
// input_norm rows) ran on the CPU: one host round trip per layer.
//
// Source strides are in elements. With vec4 (ne0 % 4 == 0, unit nb0 on both sources) each thread writes 4 consecutive dst
// elements, else one. Launch: grid ceil(n / (vec4 ? 4 : 1) / 256), 256 threads, n = ne0*ne1*ne2*ne3.

#include <hip/hip_runtime.h>
#include <stdint.h>
#include "hrx_build_metadata.h"
#include "hrx_kernel_ids.h"

extern "C" __global__ void __launch_bounds__(256)
HRX_SYM(hip_concat_f32)(const float * __restrict__ a, const float * __restrict__ b, float * __restrict__ dst,
               uint32_t ne0, uint32_t ne1, uint32_t ne2, uint32_t ne3, uint32_t dim, uint32_t a_ne_dim,
               uint32_t a_nb0, uint32_t a_nb1, uint32_t a_nb2, uint32_t a_nb3, uint32_t b_nb0, uint32_t b_nb1,
               uint32_t b_nb2, uint32_t b_nb3, uint32_t vec4) {
    const uint32_t q     = blockIdx.x * blockDim.x + threadIdx.x;
    const uint32_t width = vec4 ? 4u : 1u;  // vec4 requires ne0 % 4 == 0
    const uint32_t per_row = ne0 / width;
    if (q >= per_row * ne1 * ne2 * ne3) {
        return;
    }
    uint32_t       r  = q;
    const uint32_t i0 = (r % per_row) * width;
    r /= per_row;
    const uint32_t i1 = r % ne1;
    r /= ne1;
    const uint32_t i2 = r % ne2;
    const uint32_t i3 = r / ne2;
    if (vec4) {
        // vec4: ne0 % 4 == 0 and both sources have unit nb0, so a float4 never crosses rows;
        // it reads one source with one vector load unless a dim-0 split falls inside it.
        uint32_t j[4] = { i0, i1, i2, i3 };
        const bool in_a  = j[dim] < a_ne_dim;
        const bool split = dim == 0 && in_a && i0 + 4 > a_ne_dim;
        float4 v;
        if (!split && ((in_a && (a_ne_dim & 3) == 0) || dim != 0 || (!in_a && ((i0 - a_ne_dim) & 3) == 0 && (a_ne_dim & 3) == 0))) {
            if (!in_a) {
                j[dim] -= a_ne_dim;
            }
            const float * p = in_a ? a + (size_t) j[0] + (size_t) j[1] * a_nb1 + (size_t) j[2] * a_nb2 + (size_t) j[3] * a_nb3
                                   : b + (size_t) j[0] + (size_t) j[1] * b_nb1 + (size_t) j[2] * b_nb2 + (size_t) j[3] * b_nb3;
            v = make_float4(p[0], p[1], p[2], p[3]);
        } else {
            float t[4];
            for (uint32_t k = 0; k < 4; ++k) {
                const uint32_t e = i0 + k;
                t[k] = e < a_ne_dim ? a[(size_t) e + (size_t) i1 * a_nb1 + (size_t) i2 * a_nb2 + (size_t) i3 * a_nb3]
                                    : b[(size_t) (e - a_ne_dim) + (size_t) i1 * b_nb1 + (size_t) i2 * b_nb2 + (size_t) i3 * b_nb3];
            }
            v = make_float4(t[0], t[1], t[2], t[3]);
        }
        *(float4 *) (dst + (size_t) q * 4) = v;
        return;
    }
    uint32_t j[4] = { i0, i1, i2, i3 };
    if (j[dim] < a_ne_dim) {
        dst[q] = a[(size_t) j[0] * a_nb0 + (size_t) j[1] * a_nb1 + (size_t) j[2] * a_nb2 + (size_t) j[3] * a_nb3];
    } else {
        j[dim] -= a_ne_dim;
        dst[q] = b[(size_t) j[0] * b_nb0 + (size_t) j[1] * b_nb1 + (size_t) j[2] * b_nb2 + (size_t) j[3] * b_nb3];
    }
}
