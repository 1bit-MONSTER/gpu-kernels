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
# gpu-kernels

GPU kernel work for the 1bit engine (Apache-2.0, see LICENSE and NOTICE) (1bit-MONSTER/engine): our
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

## Before you push a kernel change: run the check

**This repo has no CI.** `tools/check.sh` is the only thing that catches the failure modes that a
build cannot: a kernel with no entry in `kernels/hrx_kernel_names.txt` (it compiles, links and is
then unreachable by name), a kernel exported under a **readable** symbol instead of its
`k_<hash>` build id (the "internals private" rule), and a code object missing its build-metadata
stamp. It costs one CPU-only run and needs no device:

```sh
FORK=<llama.cpp checkout with ggml/src/ggml-hrx> [CATALOG_DIR=<its build dir>] tools/check.sh
```

Exit 0 means every object's ids match the manifest and no readable kernel name is present.
gpu-kernels#100 is what the absence of a scheduled run costs: `q41_decode` carried readable kernel
names through **four merges** because nothing ran this.
