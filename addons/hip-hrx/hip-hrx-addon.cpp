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

namespace ggml::hrx {

void ggml_hrx_hip_addon_register(DispatchRegistryBuilder & registry) {
    register_hip_moe_decode_dispatch(registry);
    register_hip_mul_mat_rows_dispatch(registry);
    register_hip_dense_kquant_swiglu_dispatch(registry);
    register_hip_gemv_small_dispatch(registry);
    register_hip_hyperconn_dispatch(registry);
    register_hip_moe_combine_dispatch(registry);
    register_hip_conv_window_dispatch(registry);
    register_hip_q36_moe_tail_dispatch(registry);
    register_hip_q36_gdn_decode_dispatch(registry);
    register_hip_q36_q8_gemv_dispatch(registry);
    register_hip_prefill_gemm_dispatch(registry);
    register_hip_dense_prefill_dispatch(registry);
    register_hip_attention_sink_kernels(registry);
    register_hip_set_rows_q8_dispatch(registry);
    register_hip_generic_dispatches(registry);
    register_hip_zaya_cca_prefill_dispatch(registry);
    register_hip_zaya_decode_dispatches(registry);
    register_hip_gptoss_moe_dispatch(registry);
    register_hip_gptoss_attn_dispatch(registry);
    register_hip_gptoss_rope_dispatch(registry);
    register_hip_glm_decode_dispatches(registry);
    register_hip_qkv_rope_dispatch(registry);
    register_hip_gemv_add_norm_dispatch(registry);
    register_hip_fa_decode_dispatch(registry);
}

}  // namespace ggml::hrx
