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
# gpu-kernels (private)

Closed-source GPU kernel work for the 1bit engine (1bit-MONSTER/engine): our
ggml-hrx fixes and Vulkan shader work on llama.cpp, ROCmI4 on Vulkan for
ROCmFPX, and (on `main`, `addons/hip-hrx/`) our custom HIP kernels for the HRX
backend. The public engine builds without it; see `addons/gpu` (branch
`addons/gpu`) for how a build uses this repository.

## Branches

- `archive/1bit-llama.cpp/<branch>`, `archive/bong-llama.cpp/<branch>`,
  `archive/bong-zinc/<branch>`: private copies of branches from the public forks
  (1bit-MONSTER/llama.cpp and others), kept before those branches are deleted.
- `archive/1bit-ROCmFPX/1bit/vulkan-rocmi4`: our ROCmI4-on-Vulkan commit on
  charlie12345/ROCmFPX.
- `addons/gpu`: the add-on the engine's `-DONEBIT_GPU_PRIVATE` option consumes.
- `main`, `addons/hip-hrx/`: our HIP kernels + ggml-hrx matchers for HRX, built into
  the llama.cpp fork with `-DGGML_HRX_HIP_ADDON_DIR=<checkout>/addons/hip-hrx` (engine:
  `-DONEBIT_GPU_PRIVATE=<checkout>`). See `addons/hip-hrx/README.md`.
