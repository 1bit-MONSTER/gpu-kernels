# Copyright 2026 bong-water-water-bong
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Included at the end of ggml-hrx's hip/ggml-hrx-hip.cmake when GGML_HRX_HIP_ADDON_DIR points here.
# Relative source paths resolve against ggml/src/ggml-hrx; add-on files use CMAKE_CURRENT_LIST_DIR.

# Standalone check + timing of the dense decode HIP kernels on real GGUF tensors.
add_executable(ggml-hrx-dense-decode-bench "${CMAKE_CURRENT_LIST_DIR}/tools/dense-decode-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-dense-decode-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-dense-decode-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-dense-decode-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-dense-decode-bench ggml-hrx-hip-code-objects)

# q36-bench: standalone libhrx harness for the q36 HIP kernels.
add_executable(q36-bench "${CMAKE_CURRENT_LIST_DIR}/tools/q36-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(q36-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(q36-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}" ../../include)
target_compile_features(q36-bench PRIVATE cxx_std_17)
add_dependencies(q36-bench ggml-hrx-hip-code-objects)
