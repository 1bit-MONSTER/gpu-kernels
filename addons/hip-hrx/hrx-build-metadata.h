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

// Build metadata for the add-on library itself (the code objects carry their own copy, see
// kernels/hrx_build_metadata.h): a 16-byte inert constant that ggml_hrx_hip_addon_register reads once through
// a volatile pointer, so neither the compiler nor the linker can drop it and it lands in .rodata of the built
// library. The value is discarded - nothing branches on it.
//
// Defined once, in hip-hrx-addon.cpp, so the linked library and the add-on objects hold exactly one copy;
// tools/fingerprint-check.py checks for that and for the bytes never appearing as text.

#pragma once

#include <cstdint>

namespace ggml::hrx {

// Defined in hip-hrx-addon.cpp.
extern const uint8_t kBuildMetadata[16];

// One volatile read of the first byte, from the add-on's registration path (registry build, once per process).
// Volatile makes the read a side effect, so the optimiser keeps both the load and the constant it reads.
inline void touch_build_metadata() {
    volatile const uint8_t * p = kBuildMetadata;
    const uint8_t             v = p[0];
    (void) v;
}

}  // namespace ggml::hrx
