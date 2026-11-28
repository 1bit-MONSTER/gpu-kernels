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

// Kernel names in the dispatcher: the code objects ship opaque symbols (kernels/hrx_kernel_ids.h), so a matcher
// keeps naming its kernel by the readable name and the two shims below translate it where the name enters the
// fork's registry. addon_kernel_id() is the generated name -> id table (tools/gen-kernel-ids.py); a name it does
// not know - a public kernel - passes through unchanged.
//
// Every matcher file includes hip-hrx-addon.h, which includes this header after the fork's declarations, so no
// matcher needed an edit for this and no registration can bypass the translation.
//
// Cost: a literal name translates at compile time when the call is in a constant expression; otherwise (and for
// names built at run time from format tables) addon_kernel_id() hashes the name and binary-searches the table
// (16.8 ns per lookup measured on strixhalo). Both happen when a matcher builds a dispatch, i.e. when a graph
// program is built; a cached program replays its recorded dispatches without matching again.

#pragma once

#include "kernels/hrx_kernel_ids.h"

#include "hip/hip-kernel-registry.h"

// The fork looks some add-on kernels up by name itself (the IQ2_S guard in qwen4exp-hrx-support.h scans the
// embedded code object); it has to translate them through ggml_hrx_hip_addon_kernel_symbol (hip-hrx-addon.cpp).
// A fork without that hook would silently find no IQ2_S kernel and keep those experts on the CPU, so refuse it.
#ifndef GGML_HRX_HIP_ADDON_KERNEL_SYMBOL_HOOK
#    error "this add-on compiles its kernels under opaque ids: it needs a llama.cpp fork with ggml_hrx_hip_addon_kernel_symbol (hip/hip-code-objects.h)"
#endif

namespace ggml::hrx {

// register_checked_hip_kernel (hip-abi-check.h) with the code-object symbol translated: the ABI check then reads
// the code object the id belongs to, exactly as before.
inline void addon_checked_hip_kernel(const HipKernel & kernel) {
    HipKernel translated = kernel;
    translated.name      = addon_kernel_id(kernel.name);
    (register_checked_hip_kernel)(translated);  // parenthesised: the shim macro below does not expand here
}

}  // namespace ggml::hrx

// The shims. Both are called with a literal in most matchers and with a built std::string in the format tables
// (kqt_mm_<fmt>, moe_decode_<tag>...), so addon_kernel_id() has to work at run time as well as constexpr.
#define hip_kernel_ref(SYMBOL) (::ggml::hrx::hip_kernel_ref(::ggml::hrx::addon_kernel_id(SYMBOL)))
// Variadic: callers pass a braced initialiser, whose commas the preprocessor would otherwise split into arguments.
#define register_checked_hip_kernel(...) (::ggml::hrx::addon_checked_hip_kernel(__VA_ARGS__))
