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

// hip-abi-check: a HIP kernel's registration (its bindings and launch_parameters) is the ABI manifest the
// loader holds the compiled code object to at its first dispatch (ggml-hrx runtime/kernel-executable-cache.cpp:
// binding_count, constant_byte_length and parameter_count, else "compiled ABI does not match manifest").
// gpu-kernels #11 registered a ninth launch parameter (v_f16) on fa_decode_d128_v2u4 instead of
// fa_decode_q8_d128, and nothing failed until the first long-context decode on a q8_0 KV cache (HTTP 500).
//
// Every add-on registration goes through register_checked_hip_kernel, which records it. When
// ggml_hrx_hip_addon_register has registered them all, check_hip_kernel_abis reads the AMDGPU metadata note
// of each kernel's embedded code object (every target the build embeds) and applies the loader's rules:
//   global_buffer arguments          == bindings
//   by_value arguments                == launch_parameters
//   sum of by_value argument bytes    == 4 * launch_parameters (the loader packs each one as a uint32)
// hidden_* arguments are ignored, as the loader ignores them. Any mismatch, a kernel missing from its code
// object, or an argument kind the loader cannot pass is logged, and the process aborts: the backend is set up
// while the model loads, so a mismatched add-on can never serve a request.

#pragma once

#include "hip/hip-kernel-registry.h"

#include <string>
#include <vector>

namespace ggml::hrx {

// register_hip_kernel, plus a record for check_hip_kernel_abis. Every add-on registration uses it.
void register_checked_hip_kernel(const HipKernel & kernel);

// One line per mismatch between a recorded registration and its code object(s); empty when all match.
std::vector<std::string> hip_kernel_abi_mismatches();

// One line per kernels/hrx_kernel_ids.h row whose id is missing from its embedded code object (any embedded
// target); empty when every manifest name resolves. check_hip_kernel_abis runs it first.
std::vector<std::string> hip_kernel_id_mismatches();

// Logs every mismatch and aborts if there is one. Checks once per process; later calls return at once.
void check_hip_kernel_abis();

}  // namespace ggml::hrx
