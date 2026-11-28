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
# addons/hip-hrx

Our custom HIP kernels for the HRX backend of our llama.cpp fork (1bit-MONSTER/llama.cpp), and the
ggml-hrx matchers that dispatch them. Apache-2.0 since 2026-11-28 (owner: the GPU kernels go
public; until then "plumbing public, kernels private", 2026-10-04). The public fork carries only the HIP-through-HRX plumbing (code-object build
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
| `addon.cmake` | included last; builds the bench/check tools under `tools/` |
| `tools/`, `harness/` | not globbed; standalone checks (see below) |

`register_hip_dispatches` (public) calls `ggml_hrx_hip_addon_register` (hip-hrx-addon.cpp) once per
registry build, after the public example matcher. Without the option the public build has only the
example.

## Contents

| matcher file | registrations | kernel |
|---|---|---|
| dispatch-hip-moe-decode.cpp | `hip.moe_decode.swiglu`, `hip.moe_decode.mmid` (MUL_MAT_ID, 1..4 tokens, Q4_K/Q6_K/Q8_0/MXFP4/NVFP4/Q2_0/Q5_1/Q5_K/IQ3_S/IQ2_S; IQ2_S GEAK-authored, `GGML_HRX_HIP_IQ2S_DECODE=0` leaves it to the prefill GEMM) | moe_decode_mmid.hip |
| dispatch-hip-mul-mat-rows.cpp | `hip.mul_mat_rows` (F32/F16 MUL_MAT few rows: MoE routers) | hip_mul_mat_rows_f32.hip |
| dispatch-hip-dense-swiglu.cpp | one-token Q4_K/Q5_K/NVFP4/Q2_0 gate/up + SwiGLU (NVFP4 and Q2_0 pair only with themselves) | dense_decode_kquant.hip |
| dispatch-hip-kquant-tokens.cpp | (NVFP4 / Q2_0 also at 1 token, `GGML_HRX_HIP_KQT_ONE=0` off) `hip.kquant_tokens.swiglu` (Fused MUL_MAT, 335: gate/up + SwiGLU), `hip.kquant_tokens.mm_add` (190: + residual ADD), `hip.kquant_tokens.mm` (86): 2..16-token (speculative-verify; 9..16 on the 16-accumulator kqt_*_t16 build) Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL/NVFP4/Q2_0 projections on q8_1_x4 (NVFP4 / Q2_0 gate/up only as self pairs) activations, each weight block read once for all tokens; `GGML_HRX_DISABLE_DISPATCH=hip.kquant_tokens` off, `GGML_HRX_KQT_MAX_TOKENS=8` the old 8-token bound | kquant_tokens_q8.hip |
| dispatch-hip-ptq1.cpp | `hip.kquant_ptq1.mm_add` (Fused MUL_MAT, 195), `hip.kquant_ptq1.mm` (90): 1..8-token PTQ1_0 (PrismML ternary) projections on q8_1_x4 activations, one thread per output row so the base-3 unpack happens once per weight for all tokens; measured at the Bonsai-2-27B ffn_gate tile (K 5120, M 17408, n 8) 207.75 us against the Loom kquant path's 466.76; `GGML_HRX_DISABLE_DISPATCH=hip.kquant_ptq1` or `GGML_HRX_HIP_PTQ1=0` off; check: tools/ptq1-bench.cpp | kqt_mm_ptq1.hip |
| dispatch-hip-dense-swiglu.cpp | one-token Q4_K/Q5_K gate/up + SwiGLU; Q4_1 gate/up pairs (`GGML_HRX_HIP_Q41_SWIGLU=<symbol>` picks a variant) | dense_decode_kquant.hip, q41_decode.hip |
| dispatch-hip-q41-gemv.cpp | `hip.q41.gemv` (Fused MUL_MAT, 190): one-token Q4_1 GEMV (+ residual ADD) on q8_1_x4 activations (LM head of Q4_1 GGUFs, e.g. the ones engine tools/q4nx_to_gguf.py writes); `GGML_HRX_HIP_Q41_GEMV=<symbol>` picks a variant | q41_decode.hip |
| dispatch-hip-kquant-tokens.cpp | `hip.kquant_tokens.swiglu` (Fused MUL_MAT, 335: gate/up + SwiGLU), `hip.kquant_tokens.mm_add` (190: + residual ADD), `hip.kquant_tokens.mm` (86): 2..8-token (speculative-verify) Q3_K/Q4_K/Q5_K/Q6_K/IQ4_XS/IQ4_NL projections on q8_1_x4 activations, each weight block read once for all tokens; `GGML_HRX_DISABLE_DISPATCH=hip.kquant_tokens` off | kquant_tokens_q8.hip |
| dispatch-hip-gemv-small.cpp | `hip.gemv_small` (Fused MUL_MAT, 75: one-token F32/Q8_0 small GEMV), `hip.gemv_small_tokens` (Fused MUL_MAT, 300: 2..8-token verify batches); Flash-Next graphs only (`fn-graph.h`: hyper-connection nodes present), like the two matchers below. `hip.gemv_small_prefill` (SingleOp MUL_MAT, 85: the same few-row F32 shapes at 9+ tokens, e.g. the GDN alpha/beta projections; any graph) | hrx_gemv_small.hip |
| dispatch-hip-hyperconn.cpp | `hip.hc_pre_gated` (DSV4_HC_PRE), `hip.hc_post` (DSV4_HC_POST), `hip.hc_post_inject` (Fused SCALE, 400): Qwen3.8-Flash-Next hyper-connection mix/combine; `GGML_HRX_HIP_HYPERCONN=0` off | hrx_hyperconn.hip |
| dispatch-hip-moe-combine.cpp | `hip.moe_weighted_sum` (Fused MUL, 400), `hip.shexp_gate_add` (Fused UNARY, 400): Flash-Next MoE expert weighted sum and gated shared-expert add | hrx_moe_combine.hip |
| dispatch-hip-conv-window.cpp | `hip.conv_window_silu` (Fused CONCAT, 500): gated-delta-net CONCAT + SSM_CONV + SILU as one dispatch | hrx_conv_window.hip |
| dispatch-hip-q36-moe-tail.cpp | qwen35moe/qwen3next one-token MoE tail with gated shared expert | q36_moe_tail.hip |
| dispatch-hip-q36-gdn-decode.cpp | one-token gated-delta-net step (L2 norms, gate, beta, state update) | q36_gdn_decode.hip |
| dispatch-hip-q36-q8-gemv.cpp | `hip.q36.q8_0_gemv` one-token Q8_0 GEMV (+ residual ADD), Fused, priority 90; not on Flash-Next graphs (`fn-graph.h`, slower there than gemv_small + Loom) | q36_q8_0_gemv.hip |
| dispatch-hip-prefill-gemm.cpp | `hip.mul_mat_id_prefill` (Q4_K/Q6_K/Q8_0/MXFP4/Q5_0/Q5_1/Q5_K/IQ4_XS; NVFP4/Q2_0/IQ2_S from 9 tokens), `hip.mul_mat_id_swiglu_prefill` (Q4_K/Q5_K/IQ3_S/IQ4_XS; IQ2_S from 9 tokens, GEAK-authored), `hip.mul_mat_batched_q8_0`, `hip.mul_mat_q8_0_prefill` (Q8_0 / NVFP4 from 9 tokens). Routed-expert tile fit (engine #572): 8-wave width for IQ4_NL / Q5_0 down (N >= 2048, K <= 1024) and IQ2_S gate/up from 8 routed rows per expert; `GGML_HRX_HIP_MMID_TILE_FIT=0` restores the 4-wave tile, `GGML_HRX_HIP_MMID_IQ4XS_Q5_0=0` sends IQ4_XS / Q5_0 experts back to Loom | hrx_prefill_gemm.hip |
| dispatch-hip-dense-prefill.cpp | `hip.dense_prefill.swiglu` (Fused MUL_MAT, 312: gate/up of one format + SwiGLU, publishes an f16 copy), `hip.dense_prefill.mm` (Fused MUL_MAT, 299: + bias / residual ADDs); Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL/NVFP4/Q2_0 weights, any token count >= 32 (NVFP4 / Q2_0 >= 9: no other fast path above the 8-token decode kernels) (own f32 to f16 activation copy, shared as the input's F16 alternate); by default every batch except 256-aligned Q4_K (mm and gate/up) and Q6_K (mm) ones, where the Loom f16 prefill kernels are faster; `GGML_HRX_HIP_DENSE_PREFILL=1` only the batches Loom declines (not a multiple of 256), `=2` every batch, `=0` off | hrx_dense_prefill.hip |
| dispatch-hip-prefill-gemm.cpp | `hip.mul_mat_id_prefill` (Q4_K/Q6_K/Q8_0/MXFP4/Q5_1/Q5_K), `hip.mul_mat_id_swiglu_prefill` (Q4_K/Q5_K), `hip.mul_mat_batched_q8_0`, `hip.mul_mat_q8_0_prefill` | hrx_prefill_gemm.hip |
| dispatch-hip-dense-prefill.cpp | `hip.dense_prefill.swiglu` (Fused MUL_MAT, 312: gate/up of one format + SwiGLU, publishes an f16 copy), `hip.dense_prefill.mm` (Fused MUL_MAT, 299: + bias / residual ADDs); Q3_K/Q4_K/Q5_K/Q6_K/Q8_0/IQ4_XS/IQ4_NL/Q4_1 weights, any token count >= 32 (own f32 to f16 activation copy, shared as the input's F16 alternate); by default every batch except 256-aligned Q4_K (mm and gate/up) and Q6_K (mm) ones, where the Loom f16 prefill kernels are faster; `GGML_HRX_HIP_DENSE_PREFILL=1` only the batches Loom declines (not a multiple of 256), `=2` every batch, `=0` off | hrx_dense_prefill.hip |
| dispatch-hip-bf16-prefill.cpp | `hip.bf16_prefill.swiglu` (Fused MUL_MAT, 312: BF16 gate/up + SwiGLU, publishes a bf16 copy as a BF16 alternate), `hip.bf16_prefill.mm` (Fused MUL_MAT, 299: + bias / residual ADDs); BF16 weights fed to the bf16 WMMA as stored, K a multiple of 64, >= 32 tokens, x as a shared bf16 copy, hi + lo planes by default (`GGML_HRX_HIP_BF16_PREFILL_ACT=1`: one plane, the CPU rounding), no prescale; `GGML_HRX_HIP_BF16_PREFILL=1` turns them on, default off | hrx_bf16_prefill.hip |
| dispatch-hip-w4a4-prefill.cpp | `hip.mul_mat_id_w4a4_prefill` (SingleOp, 130), `hip.mul_mat_id_swiglu_w4a4_prefill` (Fused, 220), `hip.mul_mat_q4_0_w4a4_prefill` (Fused, 190): Q4_0 weights and 4-bit activations through `v_wmma_i32_16x16x16_iu4` (2048 ops/WGP/cycle against 1024 for the f16 WMMA: half the matrix time per K), `>= 32` tokens, `K % 256 == 0`; the activation quantizer (`hrx_w4a4_quantize_qs`, signed nibbles plus one f32 scale per 32-element block) is its own dispatch into a transient, so it runs once per input; `GGML_HRX_HIP_W4A4=1` opts in (default off: per-model KLD gate in notes/w4a4-prefill.md) | hrx_prefill_w4a4.hip |
| dispatch-hip-dflash-select.cpp | `hip.topk_f32` (TOP_K, 10: f32 rows, k <= 16; rows over 4096 columns as 4096-column chunks + a per-row merge, ties to the lower index, == ggml-cpu on tie-free rows), `hip.fill_f32` (FILL, 10), `hip.copy4_cpy` / `hip.copy4_cont` (CPY / CONT, -20: I32 -> I32 and I32 -> F32, any strides), `hip.get_rows4` (GET_ROWS, -20: F32 / I32 rows, unit column stride): the DFlash2 candidate selector (drafter graph) on HRX, so `1bit serve --dflash` passes strict placement; check: tools/dflash-select-check.cpp | dflash_select.hip |
| dispatch-hip-attention-sink.cpp | no matcher: installs the attention-sink hook (head size 64/128 WMMA rescale; `GGML_HRX_HIP_ATTENTION_SINK=0` keeps Loom) | hrx_attention_sink.hip |
| dispatch-hip-generic.cpp | `hip.concat_f32`, `hip.ssm_conv_f32` fallbacks below Loom | hip_concat_f32.hip, hip_ssm_conv_f32.hip |
| dispatch-hip-ssm-scan.cpp | `hip.ssm_scan_f32` (SingleOp, 100): GGML_OP_SSM_SCAN f32, any token count, Mamba-1 (element-wise A) and Mamba-2 (scalar A), d_state 16..256, one wave per (head, dim) with the state in registers and the d_state reduction inside the wave; the op is declared with `hip_declare_eager_op` (ggml-hrx only elides it); `GGML_HRX_DISABLE_DISPATCH=hip.ssm_scan_f32` off | hip_ssm_scan_f32.hip |
| dispatch-hip-zaya-cca-prefill.cpp | ZAYA CCA prompt q/k path as one dispatch | zaya_cca_prefill_qk_f32.hip |
| dispatch-hip-qkv-rope.cpp | `hip.qkv_rope` (Fused MUL_MAT, 250): one-token Qwen3 attention input block (Q/K/V Q4_K/Q6_K/Q4_1 projections, q/k RMS norm, NEOX rope, K/V f16 cache writes) as one dispatch | qkv_rope_decode.hip |
| dispatch-hip-gemv-add-norm.cpp | `hip.gemv_add_norm` (Fused MUL_MAT, 255): one-token Q4_K/Q6_K/Q4_1 projection + residual ADD + the following RMS_NORM x weight + q8_1_x4 quantize; not in absorbed-MLA (deepseek2) layers, whose norms the GLM matchers below and Loom keep | gemv_add_norm_decode.hip |
| dispatch-hip-moe-down-q6k.cpp | no matcher: installs the fork's routed-down hook (`llm.routed_ffn.decode_down_next_q8`, hip/hip-dispatches.h) and swaps the Loom kernel for one-token Q6_K experts with f32 input (Qwen3-Coder-30B-A3B); same bindings, completion counter and q8_1_x4 publish; GEAK-optimised; `GGML_HRX_HIP_MOE_DOWN=1` opts in (default off: KLD gate pending) | moe_down_q6k.hip |
| dispatch-hip-qkv-rope.cpp | `hip.qkv_rope` (Fused MUL_MAT, 250): one-token Qwen3 attention input block (Q/K/V Q4_K/Q6_K projections, q/k RMS norm, NEOX rope, K/V f16 cache writes) as one dispatch | qkv_rope_decode.hip |
| dispatch-hip-gemv-add-norm.cpp | `hip.gemv_add_norm` (Fused MUL_MAT, 255): one-token Q4_K/Q6_K projection + residual ADD + the following RMS_NORM x weight + q8_1_x4 quantize; not in absorbed-MLA (deepseek2) layers, whose norms the GLM matchers below and Loom keep | gemv_add_norm_decode.hip |
| dispatch-hip-moe-down-q6k.cpp | no matcher: installs the fork's routed-down hook (`llm.routed_ffn.decode_down_next_q8`, hip/hip-dispatches.h) and swaps the Loom kernel for one-token experts of Qwen3-Coder-30B-A3B; same bindings, completion counter and q8_1_x4 publish. Q6_K experts with f32 input: GEAK-optimised, `GGML_HRX_HIP_MOE_DOWN=1` opts in. Q4_K experts with the q8_1_x4 input alternate: `GGML_HRX_HIP_MOE_DOWN_Q4K=1` opts in, independently (`GGML_HRX_HIP_MOE_DOWN=1` alone leaves Q4_K on Loom). One hook serves both, each format only when its code object is embedded; both default off (KLD gate pending) | moe_down_q6k.hip, moe_down_q4k.hip |
| dispatch-hip-fa-decode.cpp | `hip.fa_decode` (Fused FLASH_ATTN_EXT, 90): one-token attention, head 128, f16 KV, n_kv >= 1024, more than 4 KV heads, or 8 query heads per KV head at any KV head count (Qwen3-Coder-30B-A3B: fa_decode_gqa_g8_u2); Loom decode split below 1024 cells and for other shapes with <= 4 KV heads, e.g. ZAYA1, where it measured faster; GGML_HRX_HIP_FA_GQA=0 restores the old G = 8 routing | fa_decode.hip, fa_decode_gqa.hip |
| dispatch-hip-fa-decode-d256.cpp | `hip.fa_decode_d256.gate` (Fused FLASH_ATTN_EXT, 105, over the Loom gated kernel at 100): one-token gated attention of Qwen3.5/3.6/3.8 (FLASH_ATTN_EXT -> RESHAPE -> MUL by SIGMOID(CONT(VIEW gate))) as one dispatch, head 256, f16 KV, G = Hq/Hkv in {1,2,4,6,8}, n_kv >= 1024 (`GGML_HRX_HIP_FA256_MIN_KV`); split-K over Hkv x S workgroups, each K/V row read once per KV head; `GGML_HRX_HIP_FA256_CHUNK` fixes the chunk; check + timing: tools/fa-decode-d256-bench.cpp | fa_decode_d256.hip |
| zaya-decode-dispatches.cpp | `register_hip_zaya_decode_dispatches` (one call from hip-hrx-addon.cpp, right after the CCA prefill matcher) registers the six ZAYA1 one-token matchers below; shared helpers `zaya_value_ready`, `zaya_router_parts` (zaya-decode-dispatches.h) | |
| dispatch-hip-moe-top1.cpp | `hip.moe_top1.swiglu` (Fused MUL_MAT_ID, 700), `hip.moe_top1.down` (690): one-token top-1 MoE expert GEMVs, q8_1_x4 activations, Q4_K/Q6_K, with ZAYA's residual epilogue | moe_top1_q8.hip |
| dispatch-hip-zaya-router.cpp | `hip.zaya_router.eda` (Fused ADD, 800), `hip.zaya_router.norm` (Fused RMS_NORM, 800): ZAYA1 MoE router tail (norm, MLP, softmax, top-1 order/weight/keep) as one dispatch | zaya_router_decode.hip |
| dispatch-hip-zaya-dense.cpp | `hip.zaya_attn_out` (Fused MUL_MAT, 700): attention out projection + residual scales; `hip.zaya_norm_gemv` (Fused RMS_NORM, 790): norm + F32 router down GEMV, q8_1_x4 alternate | zaya_decode_dense.hip |
| dispatch-hip-zaya-qkv.cpp | `hip.zaya_qkv` (Fused RMS_NORM, 780): ZAYA1 CCA input projections + V cache row | zaya_qkv_decode.hip |
| dispatch-hip-zaya-cca.cpp | `hip.zaya_cca` (Fused CONCAT, 600): CCA conv + state, Q/K mixing, norms, RoPE, K cache row | zaya_cca_decode.hip |
| dispatch-hip-zaya-attn.cpp | `hip.zaya_attn` (Fused FLASH_ATTN_EXT, 600): one-token attention, head 128, <= 4 KV heads, n_kv <= 1024 (longer: Loom decode split) | zaya_attn_decode.hip |
| dispatch-hip-gptoss-moe.cpp | `hip.gptoss_moe.gate_up` (Fused MUL_MAT_ID, 240): one-token MXFP4 gate+up expert GEMVs + both ADD_ID biases + SWIGLU_OAI; `hip.gptoss_moe.down_sum` (239): MXFP4 down GEMV + ADD_ID bias + route weights + route sum (+ residual ADD) | gptoss_moe_decode.hip |
| dispatch-hip-gptoss-attn.cpp | `hip.gptoss.qkv` (Fused RMS_NORM, 260): norm x weight + Q/K/V Q8_0 GEMVs + biases; `hip.gptoss.router.add` (Fused ADD, 260) / `hip.gptoss.router.norm` (Fused RMS_NORM, 259): [residual ADD] + norm + f32 router + bias + top-k ARGSORT/GET_ROWS + SOFT_MAX; `hip.gptoss.attn_sink` (Fused FLASH_ATTN_EXT, 260): one-token attention with sinks, head 64, f16 K/V, split-K (prompts keep the attention-sink hook above) | gptoss_qkv_decode.hip, gptoss_router_decode.hip, gptoss_attn_sink_decode.hip |
| dispatch-hip-gptoss-rope.cpp | `hip.gptoss.rope_kv` (Fused ROPE, 260): one-token NEOX ROPE(Q), ROPE(K), K and V f16 cache SET_ROWS as one dispatch | gptoss_rope_kv_decode.hip |
| glm-decode-dispatches.cpp | `register_hip_glm_decode_dispatches` (one call from hip-hrx-addon.cpp, right after the gpt-oss matchers; MLA then MoE, as in the source build) registers the two GLM-4.7-Flash one-token matcher files below | |
| dispatch-hip-glm-mla.cpp | `hip.glm_mla.qkv_a` (Fused MUL_MAT, 690): q_a (Q4_K) + kv_a (Q8_0) of the same normed input in one dispatch; `hip.glm_mla.prep` (Fused MUL_MAT, 700): k_b, q_pe/k_pe rope, kv_cmpr norm, Qcur/Kcur concat, K cache SET_ROWS (8 -> 1); `hip.glm_mla.attn` (Fused FLASH_ATTN_EXT, 700): one-token absorbed-MLA attention (576-wide f16 K, V = first 512 columns), split-K + merge with attn_v_b and the CONT after it | glm_mla_decode.hip |
| dispatch-hip-glm-moe.cpp | `hip.glm_moe.router` (Fused MUL_MAT, 650): f32 router + sigmoid + bias + top-k + weight norm/scale (9 -> 1); `hip.glm_moe.norm` (Fused RMS_NORM, 360): ffn norm x weight with its q8_1_x4 copy; `hip.glm_moe.tail_split` (Fused MUL, 651) / `hip.glm_moe.tail` (650): weighted expert sum + shared-expert down (Q6_K) + shared and residual ADDs. `GGML_HRX_DISABLE_DISPATCH=hip.glm_` turns all GLM matchers off | glm_moe_decode.hip, glm_norm_q8.hip |

Each matcher file's header comment has the pattern, priorities and switches. `GGML_HRX_DISABLE_DISPATCH=hip.`
turns every HIP matcher off; `GGML_HRX_LOG_DISPATCH=1` prints what matched.

Kernel names: a code object does not ship the readable kernel name. Every `extern "C" __global__` in
`kernels/*.hip` is compiled as `HRX_SYM(<name>)`, which resolves through `kernels/hrx_kernel_ids.h` (generated by
`tools/gen-kernel-ids.py` from `kernels/hrx_kernel_names.txt`, one `<name> <code object stem>` line per kernel,
sorted) to an opaque `k_<12 hex>` id. A matcher keeps naming its kernel by the readable name and `hrx-kernel-ids.h`
translates it with `addon_kernel_id()` where the name enters the fork's registry (`hip_kernel_ref`,
`register_checked_hip_kernel`): at compile time for a literal in a constant expression, else a hash of the name
and a binary search when a graph program is built - never per recorded dispatch. The table is keyed by that hash,
so it does not list the readable names itself. The fork translates the few names it
looks up itself (the IQ2_S guard in `qwen4exp-hrx-support.h`) through `ggml_hrx_hip_addon_kernel_symbol`, which
`hip-hrx-addon.cpp` defines; the add-on refuses to compile against a fork without that hook
(`GGML_HRX_HIP_ADDON_KERNEL_SYMBOL_HOOK`), since such a fork would silently keep IQ2_S experts on the CPU.

Adding a kernel means adding its line to the manifest and running `tools/gen-kernel-ids.py` (the build fails
without it: no `HRX_ID_<name>`; `tools/check.sh` runs `gen-kernel-ids.py --check-dispatchers` first, which fails with
the offending `file:line` when a dispatcher names a kernel the manifest does not have — otherwise that name compiles to a
readable symbol and only the fingerprint check catches it, much later). Two checks hold the sides together: `tools/check.sh` (each built code object must
expose exactly its manifest ids and no readable kernel name), and at load `check_hip_kernel_abis()`, which resolves
every manifest row through `addon_kernel_id()` to a symbol of its embedded code object and aborts the process if
one is missing (log line `HIP add-on ABI check: ... kernel ids resolve`). Test tools that call kernels by their
readable names include `kernels/hrx_kernel_aliases.h` (after any kernel source they compile); tools that load a
code object by hand translate with `addon_kernel_id()`. The per-build name map (`KERNEL-IDS.map`, written by
`tools/check.sh`) is a build output, never shipped; `GGML_HRX_LOG_DISPATCH` and `iree-profile` show the ids.

Check: `tools/check.sh` (repo root; `FORK=<llama.cpp checkout> [CATALOG_DIR=<its build tree>] JOBS=8 tools/check.sh gfx1151`)
builds every `kernels/*.hip` code object and the add-on library objects into a scratch directory and verifies the
build metadata constant each of them must carry exactly once (`tools/fingerprint-check.py`) - the build and the
library header are the two halves, so a build that loses it fails here; the same run also fails if a code object
still exposes a readable kernel name or if the manifest and the built ids disagree.

Probes: `tools/check-probes.sh` (same `FORK`/`CATALOG_DIR`, plus `LIBHRX=<hrx-system checkout>`) builds and runs the
`tools/*-probe.cpp` checks, which assert what the **dispatcher decides** rather than what a kernel computes - a decision a
bench cannot test and that used to be reproduceable only by whoever worked out the include set. No device, and it exits
non-zero on a mismatch: `FORK=... LIBHRX=... tools/check-probes.sh` -> `== probes passed`.

Tools: `tools/dense-decode-bench.cpp`, `tools/kquant-tokens-bench.cpp`, `tools/q36-bench.cpp`, `tools/qkv-rope-bench.cpp`, `tools/gemv-add-norm-bench.cpp` and
Tools: `tools/dense-decode-bench.cpp`, `tools/q41-decode-bench.cpp` (Q4_1 GEMV/SwiGLU against ggml-cpu's vec_dot), `tools/kquant-tokens-bench.cpp`, `tools/q36-bench.cpp`, `tools/qkv-rope-bench.cpp`, `tools/gemv-add-norm-bench.cpp` and
`tools/fa-decode-bench.cpp`, `tools/moe-top1-bench.cpp`, `tools/zaya-dense-bench.cpp`, `tools/dense-prefill-bench.cpp` (built by addon.cmake; real GGUF tensors or random inputs, CPU reference, through libhrx), `tools/test-hrx-attention-sink.cpp` and `tools/test-hrx-prefill-gemm.cpp` (build line in
their headers), `tools/test-fp4q20-kernels.hip` (NVFP4 / Q2_0 decode-side kernels - kqt mm/swiglu, the one-token SwiGLU, the MoE decode pair - and the codecs against ggml's dequantizers on the device; build line in its header), `tools/test-fp4q20-kernels.hip` (NVFP4 / Q2_0 decode-side kernels - kqt mm/swiglu at 2..8 and 9..16 tokens, the one-token SwiGLU, the MoE decode pair - and the codecs against ggml's dequantizers on the device; build line in its header), `tools/test-fp4q20-kernels.hip` (NVFP4 / Q2_0 decode-side kernels - kqt mm/swiglu at 2..8 and 9..16 tokens, the one-token SwiGLU, the MoE decode pair - and the codecs against ggml's dequantizers on the device; build line in its header), `tools/test-nvfp4-blocks.hip` (NVFP4 block decode from `kernels/nvfp4_decode.h` against
ggml's dequantizer; `amdclang++ -x hip --offload-arch=<arch> -O2`), `tools/moe-decode-harness.cpp` + `tools/moe_decode_dump.py`, `harness/zaya-cca-prefill-harness.hip`
+ `harness/zaya_cca_ref.py`, `tools/gptoss-moe-harness.cpp` + `tools/gptoss_moe_dump.py`,
`tools/gptoss-attn-harness.cpp` (router + QKV), `tools/gptoss-fa-harness.cpp` (attention sinks; HIP module API on
the raw code objects, built by addon.cmake when the HIP CMake package is found, e.g.
`-Dhip_DIR=$(rocm-sdk path --cmake)/hip`), `harness/glm-mla-decode-harness.hip` and
`harness/glm-moe-decode-harness.hip` (GLM-4.7-Flash decode kernels against a CPU reference on random inputs; built
by addon.cmake as `ggml-hrx-glm-{mla,moe}-decode-harness` under the same condition, with a clang C++ compiler).
`tools/attn-masked-kv-check.cpp` (built by addon.cmake): one FLASH_ATTN_EXT graph through the HRX backend, whichever
kernel the dispatcher picks (GGML_HRX_LOG_DISPATCH=1 names it); random stale K/V in masked and out-of-view cells
must give the same bits as zeroed cells, repeats identical, NMSE vs CPU reported.

## Measuring a kernel change

Four things cost a full evening between them (gpu-kernels#76), so they are written down here beside the tools:

1. **Build a target that owns the code objects.** The `.hsaco` files belong to `ggml-hrx-hip-code-objects`, which `test-backend-ops`
   and the HRX library pull in, so build one of those after editing a kernel:

   ```
   ninja -C build test-backend-ops          # regenerates hip-code-objects  <- do this
   ninja -C build ggml-hrx-q41-decode-bench # did not, in my tree
   ```

   **Why the bench target did not, in my tree, is not established**, and that matters: a reader who tests the wrong cause
   stops trusting the rest of this page. The build graph *should* regenerate it — `ggml-hrx-hip.cmake:104` has the `.hsaco`
   rule `DEPENDS` on the `.hip` with a `DEPFILE`, the kernel list is `file(GLOB ... CONFIGURE_DEPENDS)` (`:39`, `:49`), and
   `add_dependencies(<bench> ggml-hrx-hip-code-objects)` (`addon.cmake:17,24,31,38`) is enough on its face. Three mechanisms
   produce the same symptom without any of that being at fault:

   - the edit was to a **header** reached through the DEPFILE rather than the `.hip`, and the header sat outside the globbed
     set (`:101` globs same-directory headers only, plus `_ggml_hrx_hip_shared_headers`);
   - the build's **configure** was stale enough that the new kernel was not in the list — `CONFIGURE_DEPENDS` re-runs the
     glob, but only for a build that evaluates it;
   - `KERNEL=<symbol>` (item 3) selected a *different* object than the one rebuilt.

   A fourth, found 2026-11-16 by deleting the object and watching it not come back: **the object may not be wired into the
   build you are running at all.** In a llama.cpp build tree configured with `-DGGML_HRX_HIP_ADDON_DIR`, the add-on's
   `hip-code-objects/*.hsaco` can be **hand-placed artefacts** that no rule produces — `grep '<object>' build.ninja` finds
   nothing, so no `DEPENDS`, no `CONFIGURE_DEPENDS` and no mtime comparison will ever rebuild them. That case reproduces the
   symptom exactly (edited `.hip`, stale measurements) with **no CMake defect to find**, which is why it was worth three
   failed explanations.

   So the rule is "verify which artifact you measured", not "the bench target does not rebuild". Four checks, cheapest first:
   `grep '<object>' build.ninja` (is it wired at all?), `stat` the `.hsaco` (did it move?), `strings` it for a symbol your
   change renamed, and `KERNEL=` (item 3) for whether the bench asked for the object you rebuilt.

2. **Check the artifact's mtime before believing a number.** The failure above is silent and flattering: the old kernel measures
   plausibly, `5 repeats bit-identical` passes (it *is* the old kernel), and the only symptom is that your change "made no
   difference". `stat` the `.hsaco`; if it did not move, nothing was measured.

3. **`KERNEL=<symbol>` overrides the tile the bench asks for** (`tools/dense-prefill-bench.cpp`), which is the only way to reach
   the `_sb` variants — the named-tile argument cannot express them. Asking for a tile that does not exist prints the symbol and
   then **no timing line**; since gpu-kernels#94 the bench returns **`rc 4`** in that case (before #94 it exited 0, so an absent
   measurement looked like a pass to a script that checked exit codes). `rc 3` still means *measured and wrong*, so a caller can
   separate "nothing ran" from "ran and was wrong".

4. **Compare ranges, not single samples.** Two runs of the same command on this box have differed by 35 % between sessions
   (`python3 tools/ci/medians.py --a … --b …` in the engine is the tool for this). Take at least three rounds per arm, interleaved.

Source history: the hip-all integration branch on strixhalo (`~/wt/hip-all`, 1bit/hip-all 3a4fe8b;
commits 8fc4895..3a4fe8b on top of the plumbing commit d567c41), never pushed anywhere public. The ZAYA1
decode kernels: strixhalo `~/wt/loom-zaya-decode`, 1bit/zaya-decode-hip bd9ea7c..143ff56 on hip-all 3a4fe8b. The gpt-oss
decode kernels: strixhalo `~/wt/loom-gptoss-decode`, 1bit/gptoss-decode-hip 41cb30e..3b099a1 on hip-all 3a4fe8b. The GLM-4.7-Flash
decode kernels: strixhalo `~/wt/loom-glm-decode`, 1bit/glm-decode-hip e23bdcf..b4ebcbf on hip-all 3a4fe8b.
The Flash-Next kernels (hrx_gemv_small, hrx_hyperconn, hrx_moe_combine, hrx_conv_window, the Q5_1/Q5_K
paths in moe_decode_mmid.hip and hrx_prefill_gemm.hip): strixhalo `~/wt/loom-flashnext`, 1bit/flashnext-hrx
3cfeee8..d641f74 on hip-all d342386; the hyper-connection matchers need the public `hip_declare_eager_op`
hook (fork branch 1bit/hrx-hip-plumbing 3527b56). The MXFP4/Q6_K prompt-GEMM changes in `kernels/hrx_prefill_gemm.hip` (MXFP4 e8m0 scale folded into the f16
code LUT with an exact fallback for out-of-range scales, permute-LUT decode, unaligned 128-bit Q6_K/MXFP4 loads,
Q6_K prefetch) came from a GEAK run (AMD-AGI/GEAK v4.1.0 + our gfx1151 backport, Apache-2.0) supervised by us
(strixhalo `~/wt/gpu-kernels-geak`, branch geak-pilot f248d92). Measured on gfx1151: gpt-oss-20b pp512 2407 ->
2725 tok/s (+13.2%), GLM-4.7-Flash / Qwen3.6-35B-A3B Q8_0 / Qwen3-Coder-30B-A3B / ZAYA1-8B pp512 +0.6..+1.1%,
decode unchanged; gpt-oss MXFP4 expert GEMM 1.89 -> 1.51 ms, GLM Q6_K down 1.50 -> 1.42 ms; gpt-oss KLD vs CPU
0.0266 -> 0.0260.

## Reading the device evidence

A tok/s row says nothing about *where* it ran. Two switches say that, and one host check covers the arithmetic:

| what | how |
|---|---|
| placement | `GGML_HRX_STRICT=1 <front-end>` aborts at the **first** node that is not on HRX and prints which node and the per-op totals ("`node_14` is MUL_MAT … 145 of 1179 nodes off HRX (MUL_MAT x 73, …), 146 splits"). **Exit 0 means every node of that graph ran on the device**; a non-zero exit is a placement report, not a crash. It is per process and per run, so it is the claim to quote next to tok/s — `llama-bench` without `-v` also discards ggml logging, so use `llama-server` at default verbosity when you need a log line rather than an abort. |
| placement summary | `GGML_HRX_REPORT=1` prints one line per process with the same counts instead of aborting (`=2` adds per-node detail); `GGML_HRX_REPORT=0` silences it. |
| what the dispatcher claimed | `GGML_HRX_LOG_DISPATCH=1` names each registration the first time it matches; `GGML_HRX_DISABLE_DISPATCH=<substring>` turns one off (e.g. `hip.ssm_scan_f32`) to measure the fallback it was hiding. |
| admission arithmetic | `ssm-scan-bounds-check` (built from `addon.cmake`, no device, no HRX) asserts `hip.ssm_scan_f32`'s shape/bounds rules against the same `ssm-scan-bounds.h` the matcher calls. |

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
(like `set_hip_attention_sink_hook`, or `hip_declare_eager_op` for an op that ggml-hrx's supports_op does not
list by itself, used by dispatch-hip-hyperconn.cpp): the public tree must never name a private kernel or matcher.

Trap: for a root op the registry tries every Fused registration before any SingleOp one, whatever the
priorities (priority orders only within a kind). Equal priorities keep registration order, so keep the
order in `ggml_hrx_hip_addon_register`.
