<!--
Copyright 2026 bong-water-water-bong
SPDX-License-Identifier: Apache-2.0

Licensed under the Apache License, Version 2.0 (the "License");
you may not use this file except in compliance with the License.
You may obtain a copy of the License at

    http://www.apache.org/licenses/LICENSE-2.0

Unless required by applicable law or agreed to in writing, software
distributed under the License is distributed on an "AS IS" BASIS,
WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
See the License for the specific language governing permissions and
limitations under the License.
-->
# addons/hip-hrx (private)

Our custom HIP kernels for the HRX backend of our llama.cpp fork (1bit-MONSTER/llama.cpp), and the
ggml-hrx matchers that dispatch them. Closed source (owner decision 2026-10-04: "plumbing public,
kernels private"). The public fork carries only the HIP-through-HRX plumbing (code-object build
and embedding, kernel registry, loader, the `hip_scale_f32` example, `ggml-hrx-hip-smoke`) in
`ggml/src/ggml-hrx/hip/`; this directory plugs into it at configure time.

Never copy anything from here into a public repository, wiki, site, blog, HF card or issue.
Released binaries that contain the compiled kernels are fine.

## Building with it

llama.cpp fork (branch with the plumbing, e.g. `1bit/hrx-hip-plumbing`):

    cmake -B build -G Ninja -DGGML_HRX=ON ... -DGGML_HRX_HIP_ADDON_DIR=<gpu-kernels>/addons/hip-hrx

Engine (1bit-MONSTER/engine): `-DONEBIT_GPU_PRIVATE=<gpu-kernels checkout>` forwards
`GGML_HRX_HIP_ADDON_DIR=<checkout>/addons/hip-hrx` to the HRX llama.cpp build.

What the fork does with this directory (ggml/src/ggml-hrx/hip/ggml-hrx-hip.cmake):

| path | build |
|---|---|
| `kernels/*.hip` | amdclang++ `--cuda-device-only` raw code object per `GGML_HRX_HIP_TARGETS` entry, embedded in libggml-hrx next to the public ones (looked up by file stem; stems must not repeat a public one) |
| `*.cpp`, `*.h` (top level only) | compiled into ggml-hrx with `GGML_HRX_HIP_ADDON` defined |
| `addon.cmake` | included last; builds `ggml-hrx-dense-decode-bench` and `q36-bench` |
| `tools/`, `harness/` | not globbed; standalone checks (see below) |

`register_hip_dispatches` (public) calls `ggml_hrx_hip_addon_register` (hip-hrx-addon.cpp) once per
registry build, after the public example matcher. Without the option the public build has only the
example.

## Contents

| matcher file | registrations | kernel |
|---|---|---|
| dispatch-hip-moe-decode.cpp | `hip.moe_decode.swiglu`, `hip.moe_decode.mmid` (MUL_MAT_ID, 1..4 tokens, Q4_K/Q6_K/Q8_0/MXFP4) | moe_decode_mmid.hip |
| dispatch-hip-mul-mat-rows.cpp | `hip.mul_mat_rows` (F32/F16 MUL_MAT few rows: MoE routers) | hip_mul_mat_rows_f32.hip |
| dispatch-hip-dense-swiglu.cpp | one-token Q4_K/Q5_K gate/up + SwiGLU | dense_decode_kquant.hip |
| dispatch-hip-q36-moe-tail.cpp | qwen35moe/qwen3next one-token MoE tail with gated shared expert | q36_moe_tail.hip |
| dispatch-hip-q36-gdn-decode.cpp | one-token gated-delta-net step (L2 norms, gate, beta, state update) | q36_gdn_decode.hip |
| dispatch-hip-q36-q8-gemv.cpp | `hip.q36.q8_0_gemv` one-token Q8_0 GEMV (+ residual ADD), Fused, priority 90 | q36_q8_0_gemv.hip |
| dispatch-hip-prefill-gemm.cpp | `hip.mul_mat_id_prefill`, `hip.mul_mat_id_swiglu_prefill`, `hip.mul_mat_batched_q8_0`, `hip.mul_mat_q8_0_prefill` | hrx_prefill_gemm.hip |
| dispatch-hip-attention-sink.cpp | no matcher: installs the attention-sink hook (head size 64/128 WMMA rescale; `GGML_HRX_HIP_ATTENTION_SINK=0` keeps Loom) | hrx_attention_sink.hip |
| dispatch-hip-generic.cpp | `hip.concat_f32`, `hip.ssm_conv_f32` fallbacks below Loom | hip_concat_f32.hip, hip_ssm_conv_f32.hip |
| dispatch-hip-zaya-cca-prefill.cpp | ZAYA CCA prompt q/k path as one dispatch | zaya_cca_prefill_qk_f32.hip |

Each matcher file's header comment has the pattern, priorities and switches. `GGML_HRX_DISABLE_DISPATCH=hip.`
turns every HIP matcher off; `GGML_HRX_LOG_DISPATCH=1` prints what matched.

Tools: `tools/dense-decode-bench.cpp` and `tools/q36-bench.cpp` (built by addon.cmake, real GGUF tensors
through libhrx), `tools/test-hrx-attention-sink.cpp` and `tools/test-hrx-prefill-gemm.cpp` (build line in
their headers), `tools/moe-decode-harness.cpp` + `tools/moe_decode_dump.py`, `harness/zaya-cca-prefill-harness.hip`
+ `harness/zaya_cca_ref.py`.

Source history: the hip-all integration branch on strixhalo (`~/wt/hip-all`, 1bit/hip-all 3a4fe8b;
commits 8fc4895..3a4fe8b on top of the plumbing commit d567c41), never pushed anywhere public.

## Adding a kernel

1. `kernels/<stem>.hip` (full Apache header; stem unique across the public `hip/kernels/` and here).
   ABI and conventions: the public `ggml/src/ggml-hrx/hip/README.md` ("Adding a kernel").
2. `dispatch-hip-<name>.cpp` at this directory's top level, `#include "hip-hrx-addon.h"` and
   `"hip/hip-kernel-registry.h"`, defining `register_hip_<name>_dispatch(DispatchRegistryBuilder &)`.
3. Declare it in `hip-hrx-addon.h` and add one line to `ggml_hrx_hip_addon_register` in
   `hip-hrx-addon.cpp`. Nothing in the fork changes; re-run cmake (the globs use CONFIGURE_DEPENDS,
   so a plain rebuild picks up new files too).
4. Harness/bench sources go in `tools/` or `harness/`; a tool that should be built goes in `addon.cmake`.
5. Third-party-derived code: keep its license header and add an entry to NOTICE.

A kernel written in a fork worktree under `ggml/src/ggml-hrx/hip/`: move `kernels/X.hip` to `kernels/`,
`dispatch-hip-X.cpp` to the top level (swap `#include "hip/hip-dispatches.h"` for `"hip-hrx-addon.h"`),
move its declaration from hip-dispatches.h to hip-hrx-addon.h and its registration line from
hip-dispatches.cpp to hip-hrx-addon.cpp, and drop its line from `target_sources` in ggml-hrx-hip.cmake.

Hooks in AMD files beyond the registry need a generic extension point in the public plumbing first
(like `set_hip_attention_sink_hook`): the public tree must never name a private kernel or matcher.

Trap: for a root op the registry tries every Fused registration before any SingleOp one, whatever the
priorities (priority orders only within a kind). Equal priorities keep registration order, so keep the
order in `ggml_hrx_hip_addon_register`.
