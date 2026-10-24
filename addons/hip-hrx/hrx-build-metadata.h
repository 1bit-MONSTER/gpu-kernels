// Copyright 2026 bong-water-water-bong. All rights reserved.
// Proprietary and confidential. Distributed only as compiled binaries under the
// 1bit Binary License (LICENSE-BINARY).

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
