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

# hip-abi-check.cpp checks every registration against the code object of each embedded target.
string(REPLACE ";" "," _ggml_hrx_hip_addon_targets "${GGML_HRX_HIP_TARGETS}")
target_compile_definitions(ggml-hrx PRIVATE GGML_HRX_HIP_ADDON_TARGETS="${_ggml_hrx_hip_addon_targets}")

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

# ggml-hrx-qkv-rope-bench: standalone check + timing of kernels/qkv_rope_decode.hip on real GGUF tensors.
add_executable(ggml-hrx-qkv-rope-bench "${CMAKE_CURRENT_LIST_DIR}/tools/qkv-rope-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-qkv-rope-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-qkv-rope-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-qkv-rope-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-qkv-rope-bench ggml-hrx-hip-code-objects)

# ggml-hrx-gemv-add-norm-bench: standalone check + timing of kernels/gemv_add_norm_decode.hip on real GGUF tensors.
add_executable(ggml-hrx-gemv-add-norm-bench "${CMAKE_CURRENT_LIST_DIR}/tools/gemv-add-norm-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-gemv-add-norm-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-gemv-add-norm-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-gemv-add-norm-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-gemv-add-norm-bench ggml-hrx-hip-code-objects)

# ggml-hrx-fa-decode-bench: standalone check + timing of kernels/fa_decode.hip.
add_executable(ggml-hrx-fa-decode-bench "${CMAKE_CURRENT_LIST_DIR}/tools/fa-decode-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-fa-decode-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-fa-decode-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-fa-decode-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-fa-decode-bench ggml-hrx-hip-code-objects)

# ggml-hrx-fa-decode-d256-bench: standalone check + timing of kernels/fa_decode_d256.hip.
add_executable(ggml-hrx-fa-decode-d256-bench "${CMAKE_CURRENT_LIST_DIR}/tools/fa-decode-d256-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-fa-decode-d256-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-fa-decode-d256-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-fa-decode-d256-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-fa-decode-d256-bench ggml-hrx-hip-code-objects)

# ggml-hrx-moe-top1-bench: standalone check + timing of kernels/moe_top1_q8.hip on real GGUF expert tensors.
add_executable(ggml-hrx-moe-top1-bench "${CMAKE_CURRENT_LIST_DIR}/tools/moe-top1-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-moe-top1-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-moe-top1-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-moe-top1-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-moe-top1-bench ggml-hrx-hip-code-objects)

# ggml-hrx-zaya-dense-bench: standalone check + timing of kernels/zaya_decode_dense.hip on real GGUF tensors.
add_executable(ggml-hrx-zaya-dense-bench "${CMAKE_CURRENT_LIST_DIR}/tools/zaya-dense-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-zaya-dense-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-zaya-dense-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-zaya-dense-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-zaya-dense-bench ggml-hrx-hip-code-objects)

# ggml-hrx-kquant-tokens-bench: standalone check + timing of kernels/kquant_tokens_q8.hip on real GGUF tensors.
add_executable(ggml-hrx-kquant-tokens-bench "${CMAKE_CURRENT_LIST_DIR}/tools/kquant-tokens-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-kquant-tokens-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-kquant-tokens-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-kquant-tokens-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-kquant-tokens-bench ggml-hrx-hip-code-objects)

# ggml-hrx-dense-prefill-bench: standalone check + timing of kernels/hrx_dense_prefill.hip on real GGUF tensors.
add_executable(ggml-hrx-dense-prefill-bench "${CMAKE_CURRENT_LIST_DIR}/tools/dense-prefill-bench.cpp")
target_link_libraries(ggml-hrx-dense-prefill-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-dense-prefill-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-dense-prefill-bench PRIVATE cxx_std_17)

# ggml-hrx-gemv-small-prefill-bench: the prefill GEMV (hip.gemv_small_prefill) on real GGUF tensors, with the
# Cauchy-Schwarz error bar that gpu-kernels#109/#113 established.
add_executable(ggml-hrx-gemv-small-prefill-bench "${CMAKE_CURRENT_LIST_DIR}/tools/gemv-small-prefill-bench.cpp")
target_link_libraries(ggml-hrx-gemv-small-prefill-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-gemv-small-prefill-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-gemv-small-prefill-bench PRIVATE cxx_std_17)

# gpt-oss decode harnesses and gemv-harness (hrx_gemv_small.hip) (HIP module API on the raw code objects; test tools only). Built when the
# HIP CMake package is found, e.g. -Dhip_DIR=$(rocm-sdk path --cmake)/hip; skipped otherwise.
# GPU_TARGETS (hip::device's --offload-arch list) follows GGML_HRX_HIP_TARGETS unless set by the caller.
if(NOT DEFINED GPU_TARGETS)
    set(GPU_TARGETS ${GGML_HRX_HIP_TARGETS})
endif()
find_package(hip CONFIG QUIET)
if(hip_FOUND)
    # test-nvfp4: NVFP4 arithmetic smoke test - the add-on's NVFP4 unit (E2M1 LUT, UE4M3 group scale)
    # against the CPU backend's ggml_vec_dot_nvfp4_q8_0 arithmetic. Runs on any HIP device; the gfx1151
    # device proof is the model run.
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_executable(test-nvfp4 "${CMAKE_CURRENT_LIST_DIR}/tools/test-nvfp4.hip")
        set_source_files_properties("${CMAKE_CURRENT_LIST_DIR}/tools/test-nvfp4.hip" PROPERTIES LANGUAGE CXX)
        target_link_libraries(test-nvfp4 PRIVATE hip::device)
        set_target_properties(test-nvfp4 PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
        target_compile_options(test-nvfp4 PRIVATE -Wno-missing-prototypes -I "${CMAKE_CURRENT_LIST_DIR}/kernels")
    endif()
    foreach(_gptoss_tool gptoss-moe-harness gptoss-attn-harness gptoss-fa-harness gemv-harness)
        add_executable(ggml-hrx-${_gptoss_tool} "${CMAKE_CURRENT_LIST_DIR}/tools/${_gptoss_tool}.cpp")
        target_link_libraries(ggml-hrx-${_gptoss_tool} PRIVATE hip::host)
        target_compile_features(ggml-hrx-${_gptoss_tool} PRIVATE cxx_std_17)
    endforeach()
    # GLM-4.7-Flash decode harnesses: the kernel sources compiled as HIP next to a CPU reference, on random
    # inputs (test tools only). Need a clang C++ compiler that takes -x hip (amdclang++, as GGML_HRX builds use).
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        foreach(_glm_tool glm-mla-decode-harness glm-moe-decode-harness)
            set(_glm_source "${CMAKE_CURRENT_LIST_DIR}/harness/${_glm_tool}.hip")
            set_source_files_properties("${_glm_source}" PROPERTIES LANGUAGE CXX)
            add_executable(ggml-hrx-${_glm_tool} "${_glm_source}")
            target_link_libraries(ggml-hrx-${_glm_tool} PRIVATE hip::device)
            # C++23, not the fork default (26): libstdc++ 16 makes placement new/delete constexpr in
            # C++26 and clang 23 (TheRock) rejects its cuda_wrappers/new ("__device__ operator delete
            # cannot overload __host__ __device__") in HIP translation units.
            set_target_properties(ggml-hrx-${_glm_tool} PROPERTIES CXX_STANDARD 23 CXX_STANDARD_REQUIRED ON)
            target_compile_options(ggml-hrx-${_glm_tool} PRIVATE -Wno-missing-prototypes)  # kernels' __global__ functions
        endforeach()
    endif()
endif()

# ggml-hrx-attn-masked-kv-check: FLASH_ATTN_EXT through the HRX backend must give the same bits whatever
# masked KV cells hold (whichever kernel the dispatcher picks; GGML_HRX_LOG_DISPATCH=1 names it).
add_executable(ggml-hrx-attn-masked-kv-check "${CMAKE_CURRENT_LIST_DIR}/tools/attn-masked-kv-check.cpp")
target_link_libraries(ggml-hrx-attn-masked-kv-check PRIVATE ggml ggml-base)
target_compile_features(ggml-hrx-attn-masked-kv-check PRIVATE cxx_std_17)

# ggml-hrx-addon-batch-invariance: T=1 vs T=2..8 bit-exact check of the add-on token-count pairs
# (hip.gemv_small/_tokens, hip.moe_decode/moe_tokens, hip.fa_decode_d256.gate) plus the MoE
# weighted combine (hip.moe_weighted_sum). Run with GGML_HRX_LOG_DISPATCH=1 to see the names fired.
add_executable(ggml-hrx-addon-batch-invariance "${CMAKE_CURRENT_LIST_DIR}/tools/test-hrx-addon-batch-invariance.cpp")
target_link_libraries(ggml-hrx-addon-batch-invariance PRIVATE ggml ggml-base)
target_compile_features(ggml-hrx-addon-batch-invariance PRIVATE cxx_std_17)

# ggml-hrx-fa-prompt-bench: standalone check + timing of the prompt flash-attention kernels (fa_prompt_f16, fa_prompt_q8).
add_executable(ggml-hrx-fa-prompt-bench "${CMAKE_CURRENT_LIST_DIR}/tools/fa-prompt-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-fa-prompt-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-fa-prompt-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-fa-prompt-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-fa-prompt-bench ggml-hrx-hip-code-objects)

# ggml-cpu is a MODULE_LIBRARY in the dynamic-backend build (GGML_BACKEND_DL=ON, which the engine's ONEBIT_LLAMA_HRX_DL
# selects since engine#3848), and CMake refuses to link a module into an executable: "may not be linked into another
# target". The CPU-comparison tools below need a linkable ggml-cpu, so they are registered only when there is one --
# measured on a release-shaped tree (private add-on + the DL default): the configure died at :155/:162/:170/:192/:199 and
# the whole tree could not be configured. Same idiom as the hip_FOUND guard above: the tool is skipped, the build goes on.
set(_hrx_cpu_backend_linkable ON)
if (TARGET ggml-cpu)
    get_target_property(_hrx_cpu_backend_type ggml-cpu TYPE)
    if (_hrx_cpu_backend_type STREQUAL "MODULE_LIBRARY")
        set(_hrx_cpu_backend_linkable OFF)
        message(STATUS "hrx add-on: ggml-cpu is a MODULE_LIBRARY (dynamic backend build); the CPU-comparison check tools are not registered")
    endif()
endif()

if (_hrx_cpu_backend_linkable)
# ggml-hrx-dflash-select-check: known-answer + CPU-equality checks of the DFlash2 selector ops on HRX0
# (TOP_K, FILL, I32 CONT/CPY, one-wide GET_ROWS; dispatch-hip-dflash-select.cpp).
add_executable(ggml-hrx-dflash-select-check "${CMAKE_CURRENT_LIST_DIR}/tools/dflash-select-check.cpp")
target_link_libraries(ggml-hrx-dflash-select-check PRIVATE ggml ggml-base ggml-cpu)
target_include_directories(ggml-hrx-dflash-select-check PRIVATE ../../include)
target_compile_features(ggml-hrx-dflash-select-check PRIVATE cxx_std_17)

# ggml-hrx-qsa-pool-check: the QSA indexer's block mean (hip.qsa_pool_blocks) on an f16 or f32 indexer cache,
# bit-identical to the CPU backend (engine #679: the default f16 cache used to leave the gather on the CPU).
add_executable(ggml-hrx-qsa-pool-check "${CMAKE_CURRENT_LIST_DIR}/tools/qsa-pool-check.cpp")
target_link_libraries(ggml-hrx-qsa-pool-check PRIVATE ggml ggml-base ggml-cpu)
target_include_directories(ggml-hrx-qsa-pool-check PRIVATE ../../include)
target_compile_features(ggml-hrx-qsa-pool-check PRIVATE cxx_std_17)

# ggml-hrx-qsa-claim-check: the indexer cache's two qwen4exp gathers (the pool chain and the pooled half) through the
# scheduler on HRX0 + CPU, against a CPU-only run (engine #2639: a claim broader than hip.qsa_pool_blocks' matcher
# failed the graph with "unsupported HRX node"). qsa-pool-check runs on one backend and never asks supports_op.
add_executable(ggml-hrx-qsa-claim-check "${CMAKE_CURRENT_LIST_DIR}/tools/qsa-claim-check.cpp")
target_link_libraries(ggml-hrx-qsa-claim-check PRIVATE ggml ggml-base ggml-cpu)
target_include_directories(ggml-hrx-qsa-claim-check PRIVATE ../../include)
target_compile_features(ggml-hrx-qsa-claim-check PRIVATE cxx_std_17)
endif()  # _hrx_cpu_backend_linkable (dflash-select-check, qsa-pool-check, qsa-claim-check)

# ssm-scan-bounds-check: host-side assertion of hip.ssm_scan_f32's admission (ssm-scan-bounds.h, the same
# functions dispatch-hip-ssm-scan.cpp calls). No device, no HRX, no code objects: it only checks the arithmetic
# that decides whether the kernel can write inside the flat output ggml_ssm_scan allocates.
add_executable(ssm-scan-bounds-check "${CMAKE_CURRENT_LIST_DIR}/tools/ssm-scan-bounds-check.cpp")
# "." is the including directory (ggml/src/ggml-hrx), not this add-on: name the add-on too, where ssm-scan-bounds.h lives.
target_include_directories(ssm-scan-bounds-check PRIVATE . "${CMAKE_CURRENT_LIST_DIR}")
target_compile_features(ssm-scan-bounds-check PRIVATE cxx_std_17)

# ggml-hrx-qsa-attn-select-bench: standalone check + timing of kernels/qsa_attn_select.hip (sparse / index-list
# decode flash attention, head size 256, for the QSA layers of Qwen3.8-Flash-Next).
add_executable(ggml-hrx-qsa-attn-select-bench "${CMAKE_CURRENT_LIST_DIR}/tools/qsa-attn-select-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-qsa-attn-select-bench PRIVATE hrx::hrx ggml-base)
target_include_directories(ggml-hrx-qsa-attn-select-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-qsa-attn-select-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-qsa-attn-select-bench ggml-hrx-hip-code-objects)
# ggml-hrx-q41-decode-bench: standalone check + timing of kernels/q41_decode.hip on real GGUF Q4_1 tensors, against
# ggml-cpu's own Q4_1 x Q8_1 vec_dot.
if (_hrx_cpu_backend_linkable)
add_executable(ggml-hrx-q41-decode-bench "${CMAKE_CURRENT_LIST_DIR}/tools/q41-decode-bench.cpp" hip/hip-code-objects.cpp)
target_link_libraries(ggml-hrx-q41-decode-bench PRIVATE hrx::hrx ggml-base ggml-cpu)
target_include_directories(ggml-hrx-q41-decode-bench PRIVATE . "${CMAKE_CURRENT_BINARY_DIR}")
target_compile_features(ggml-hrx-q41-decode-bench PRIVATE cxx_std_17)
add_dependencies(ggml-hrx-q41-decode-bench ggml-hrx-hip-code-objects)
endif()  # _hrx_cpu_backend_linkable (q41-decode-bench)

# ggml-hrx-bf16-prefill-check: BF16-weight prompt matmuls (hip.bf16_prefill) through HRX0 against the CPU backend.
if (_hrx_cpu_backend_linkable)
add_executable(ggml-hrx-bf16-prefill-check "${CMAKE_CURRENT_LIST_DIR}/tools/bf16-prefill-check.cpp")
target_link_libraries(ggml-hrx-bf16-prefill-check PRIVATE ggml ggml-base ggml-cpu)
target_include_directories(ggml-hrx-bf16-prefill-check PRIVATE ../../include)
target_compile_features(ggml-hrx-bf16-prefill-check PRIVATE cxx_std_17)
endif()  # _hrx_cpu_backend_linkable (bf16-prefill-check)
