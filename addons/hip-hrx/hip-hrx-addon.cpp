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

// Entry point of the add-on: register_hip_dispatches (ggml-hrx hip/hip-dispatches.cpp) calls this after
// the public example matcher. Keep the order: registrations with equal priority are tried in the order
// they are added (and every Fused registration of a root op before any SingleOp one).

#include "hip-hrx-addon.h"

#include "hrx-build-metadata.h"

// The copyright and the license travel inside the built library (Apache-2.0, LICENSE): one readable
// string in its own section, so `strings -a <lib> | grep 1bit` shows it.
static const char onebit_notice[] __attribute__((used, section(".note.1bit"))) =
    "1bit · Copyright 2026 bong-water-water-bong · Apache-2.0";

namespace ggml::hrx {

// The library's build metadata constant (hrx-build-metadata.h): one definition, in .rodata, read once by the
// registration path below.
const uint8_t kBuildMetadata[16] = {
    0xf0, 0x21, 0xcc, 0x1c, 0xcb, 0x06, 0x57, 0xc9, 0x25, 0x48, 0xc2, 0x2c, 0x92, 0xa5, 0xf4, 0xc8,
};

void ggml_hrx_hip_addon_register(DispatchRegistryBuilder & registry) {
    touch_build_metadata();
    register_hip_moe_decode_dispatch(registry);
    register_hip_mul_mat_rows_dispatch(registry);
    register_hip_dense_kquant_swiglu_dispatch(registry);
    register_hip_gemv_small_dispatch(registry);
    register_hip_hyperconn_dispatch(registry);
    register_hip_lightning_indexer_dispatch(registry);
    register_hip_top_k_mask_dispatch(registry);
    register_hip_get_rows_f16_dispatch(registry);
    register_hip_moe_combine_dispatch(registry);
    register_hip_conv_window_dispatch(registry);
    register_hip_q36_moe_tail_dispatch(registry);
    register_hip_q36_gdn_decode_dispatch(registry);
    register_hip_q36_q8_gemv_dispatch(registry);
    register_hip_prefill_gemm_dispatch(registry);
    register_hip_w4a4_prefill_dispatch(registry);
    register_hip_dense_prefill_dispatch(registry);
    register_hip_bf16_prefill_dispatch(registry);
    register_hip_attention_sink_kernels(registry);
    register_hip_set_rows_q8_dispatch(registry);
    register_hip_generic_dispatches(registry);
    register_hip_ssm_scan_dispatch(registry);
    register_hip_zaya_cca_prefill_dispatch(registry);
    register_hip_zaya_decode_dispatches(registry);
    register_hip_gptoss_moe_dispatch(registry);
    register_hip_gptoss_attn_dispatch(registry);
    register_hip_gptoss_rope_dispatch(registry);
    register_hip_glm_decode_dispatches(registry);
    register_hip_qkv_rope_dispatch(registry);
    register_hip_gemv_add_norm_dispatch(registry);
    register_hip_moe_down_q6k_dispatch(registry);
    register_hip_gemv_wide_dispatch(registry);
    register_hip_fa_decode_dispatch(registry);
    register_hip_fa_decode_d256_dispatch(registry);
    register_hip_qsa_attn_select_dispatch(registry);
    register_hip_qsa_pool_blocks_dispatch(registry);
    register_hip_fa_prompt_f16_dispatch(registry);
    register_hip_l2_norm_dispatch(registry);
    register_hip_pad_dispatch(registry);
    register_hip_f16_mask_dispatch(registry);
    register_hip_mask_cast_dispatch(registry);
    register_hip_softmax_mask_dispatch(registry);
    register_hip_mul_mat_batched_dispatch(registry);
    register_hip_kquant_tokens_dispatch(registry);
    register_hip_ptq1_dispatch(registry);
    register_hip_dflash_select_dispatch(registry);
    register_hip_q41_gemv_dispatch(registry);
    // every registration above against its compiled code object, before any graph is scheduled
    check_hip_kernel_abis();
}

}  // namespace ggml::hrx

// The fork looks a few add-on kernels up by name in the embedded code objects itself (hip/hip-code-objects.h,
// weak ggml_hrx_hip_addon_kernel_symbol); the code objects carry opaque ids, so it asks here.
extern "C" const char * ggml_hrx_hip_addon_kernel_symbol(const char * name) {
    return name != nullptr ? ::ggml::hrx::addon_kernel_id(name) : name;
}
