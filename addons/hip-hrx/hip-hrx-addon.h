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

// Private HIP kernel add-on for ggml-hrx (GGML_HRX_HIP_ADDON_DIR=<this directory>): the matchers
// registered by hip-hrx-addon.cpp, one function per dispatch-hip-*.cpp.

#pragma once

#include "hip/hip-dispatches.h"

#include <cstdint>

namespace ggml::hrx {

void register_hip_moe_decode_dispatch(DispatchRegistryBuilder & registry);
void register_hip_mul_mat_rows_dispatch(DispatchRegistryBuilder & registry);
void register_hip_dense_kquant_swiglu_dispatch(DispatchRegistryBuilder & registry);
void register_hip_gemv_small_dispatch(DispatchRegistryBuilder & registry);
void register_hip_hyperconn_dispatch(DispatchRegistryBuilder & registry);
void register_hip_moe_combine_dispatch(DispatchRegistryBuilder & registry);
void register_hip_conv_window_dispatch(DispatchRegistryBuilder & registry);
void register_hip_q36_moe_tail_dispatch(DispatchRegistryBuilder & registry);
void register_hip_q36_gdn_decode_dispatch(DispatchRegistryBuilder & registry);
void register_hip_q36_q8_gemv_dispatch(DispatchRegistryBuilder & registry);
void register_hip_prefill_gemm_dispatch(DispatchRegistryBuilder & registry);
void register_hip_dense_prefill_dispatch(DispatchRegistryBuilder & registry);
void register_hip_attention_sink_kernels(DispatchRegistryBuilder & registry);
void register_hip_set_rows_q8_dispatch(DispatchRegistryBuilder & registry);
void register_hip_generic_dispatches(DispatchRegistryBuilder & registry);
void register_hip_zaya_cca_prefill_dispatch(DispatchRegistryBuilder & registry);
void register_hip_qkv_rope_dispatch(DispatchRegistryBuilder & registry);
void register_hip_gemv_add_norm_dispatch(DispatchRegistryBuilder & registry);
void register_hip_fa_decode_dispatch(DispatchRegistryBuilder & registry);
void register_hip_zaya_decode_dispatches(DispatchRegistryBuilder & registry);  // zaya-decode-dispatches.cpp
void register_hip_gptoss_moe_dispatch(DispatchRegistryBuilder & registry);
void register_hip_gptoss_attn_dispatch(DispatchRegistryBuilder & registry);
void register_hip_gptoss_rope_dispatch(DispatchRegistryBuilder & registry);
void register_hip_glm_mla_dispatch(DispatchRegistryBuilder & registry);
void register_hip_glm_moe_dispatch(DispatchRegistryBuilder & registry);
void register_hip_glm_decode_dispatches(DispatchRegistryBuilder & registry);  // glm-decode-dispatches.cpp

}  // namespace ggml::hrx
