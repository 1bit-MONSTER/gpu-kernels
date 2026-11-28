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

// Production geometry of the kqt token kernels in kernels/kquant_tokens_q8.hip: rows per wave, waves per
// workgroup, blocks per lane per step, for the plain projection (MM) and for the gate/up pair (SW).
//
// The kernel file, the matcher (dispatch-hip-kquant-tokens.cpp) and the bench (tools/kquant-tokens-bench.cpp)
// all take the geometry from here, because the grid a caller launches has to match the geometry the kernel
// was compiled with: a silent disagreement reads and writes rows outside the tensor (one did, and faulted
// the device, 2026-10-21). A sweep variant passes an explicit r/w/u triple instead, which renames its
// symbols _r<RPW>w<WAVES>u<U>, and the bench refuses a code object whose symbol does not name one.
#define KQT_MM_RPW 2
#define KQT_MM_WAVES 8
#define KQT_MM_BLOCKS 1
#define KQT_SW_RPW 1
#define KQT_SW_WAVES 8
#define KQT_SW_BLOCKS 1
// 9..16-token builds (kqt_*_t16), with KQT16_TOKEN_GROUP 4 (kquant_tokens_q8.hip). Swept on Qwen3.8-27B at
// T=16 with tools/kquant-tokens-bench.cpp, three interleaved rounds, medians (2026-10-24, performance mode):
//   mm ffn_down Q5_K (K 17408, N 5120): 4,4,1 371 us; 4,8,1 399; 2,8,1 413; 1,32,1 471; 1,8,1 506
//   mm attn_qkv Q5_K (N 10240):         4,4,1 269 us; 2,8,1 292; 4,8,1 298; 1,8,1 333
//   swiglu Q5_K,Q5_K:                   2,8,1 777 us; 1,8,1 797; 1,4,1 800
//   swiglu IQ4_XS,IQ4_XS:               2,8,1 676 us; 1,8,1 684
// swiglu stays at 1,8,1: at 2,8,1 the Q4_K/Q5_K and Q5_K/Q4_K pairs (7 of the 64 layers of the 27B) spill 80 VGPRs.
#define KQT16_MM_RPW 4
#define KQT16_MM_WAVES 4
#define KQT16_MM_BLOCKS 1
#define KQT16_SW_RPW 2
#define KQT16_SW_WAVES 8
#define KQT16_SW_BLOCKS 1
