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

// Build metadata: a 16-byte inert constant emitted into .rodata of every code object, so a binary built from
// this tree can be told apart later. Nothing reads the value at run time - a device code object has no init
// hook, so `used` is what keeps LLVM and lld from dropping it (the constant is its own global with no other
// reference). Every kernels/*.hip includes this header, so every .hsaco carries one copy.
//
// tools/fingerprint-check.py checks the bytes are present exactly once in each built code object and that the
// value never shows up as text; tools/check.sh runs it after building. Do not inline the bytes anywhere else.

#ifndef HRX_BUILD_METADATA_H
#define HRX_BUILD_METADATA_H

#include <stdint.h>

__device__ __attribute__((used)) const uint8_t hrx_build_metadata[16] = {
    0x68, 0x06, 0x40, 0xc2, 0x56, 0x52, 0x98, 0xc3, 0x63, 0xe8, 0x16, 0x52, 0x27, 0x50, 0x1b, 0x42,
};

#endif  // HRX_BUILD_METADATA_H
