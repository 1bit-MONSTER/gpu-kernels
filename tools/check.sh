#!/bin/bash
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
#
# The repo's check script: builds every artifact class of the add-on (each HIP code object, the add-on library
# objects) into a scratch directory and runs tools/fingerprint-check.py over them, so a build cannot lose the
# build metadata silently.
#
#   FORK=<llama.cpp checkout with ggml/src/ggml-hrx> tools/check.sh [target]
#
# FORK supplies the ggml-hrx headers the add-on matchers compile against; when the checkout has no build tree
# of its own, generate `kernel-corpus-catalog.inc` with any configured llama.cpp build in it (the script looks
# for one under FORK/build*/, or set CATALOG_DIR to a configured build tree). TARGET defaults to gfx1151 (the shipped device). Knobs: HIP_CLANG, OUT, JOBS.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ADDON=$HERE/../addons/hip-hrx
TARGET=${1:-gfx1151}
FORK=${FORK:?set FORK to a llama.cpp checkout (ggml/src/ggml-hrx)}
OUT=${OUT:-${TMPDIR:-/tmp}/gpu-kernels-check/$TARGET}
JOBS=${JOBS:-8}
HIP_CLANG=${HIP_CLANG:-$HOME/.local/opt/rocm-therock/lib/python3.14/site-packages/_rocm_sdk_devel/lib/llvm/bin/clang++}
SDK=$(cd "$(dirname "$HIP_CLANG")/../../.." && pwd)       # .../_rocm_sdk_devel
HOST_CXX=${HOST_CXX:-g++}

[ -x "$HIP_CLANG" ] || { echo "FAIL: no clang at $HIP_CLANG (set HIP_CLANG)"; exit 2; }
[ -d "$ADDON/kernels" ] || { echo "FAIL: no $ADDON/kernels"; exit 2; }
[ -f "$FORK/ggml/src/ggml-hrx/hip/hip-dispatches.h" ] || { echo "FAIL: $FORK has no ggml/src/ggml-hrx (set FORK)"; exit 2; }

# a configured build tree of the fork generates it (or point CATALOG_DIR at one)
CATALOG_INC=$(find "${CATALOG_DIR:-$FORK}" -maxdepth 4 -name kernel-corpus-catalog.inc 2>/dev/null | head -1)
[ -n "$CATALOG_INC" ] || { echo "FAIL: no kernel-corpus-catalog.inc under ${CATALOG_DIR:-$FORK} (configure a llama.cpp build there, or set CATALOG_DIR)"; exit 2; }

mkdir -p "$OUT/kernels" "$OUT/addon"

echo "== kernel ids (manifest -> header + this build's map)"
python3 "$HERE/gen-kernel-ids.py" --check || exit 1
# A dispatcher that names an add-on kernel the manifest does not have still compiles (addon_kernel_id() passes unknown
# names through) and ships a readable symbol; this runs before any code object is built, so the error is a file and a
# line rather than eight fingerprint failures (gpu-kernels#52). The self-test runs first: the check cannot see two of
# its three outcomes on a clean tree, so the fixtures are what keep it from quietly passing everything (gpu-kernels#53).
python3 "$HERE/gen-kernel-ids.py" --self-test || exit 1
# Same reason, same place: check-kernel-ids.py's verdict logic has fixtures (rc 0 / 1 / 2, and the
# "no object carries an id" case) that need no build and no llvm-objdump. Without this line the
# self-test existed and nothing ever ran it - an arm that never runs is not an arm.
python3 "$HERE/check-kernel-ids.py" --self-test || exit 1
python3 "$HERE/gen-kernel-ids.py" --check-dispatchers || exit 1
python3 "$HERE/gen-kernel-ids.py" --map "$OUT/KERNEL-IDS.map" >/dev/null || exit 1

echo "== code objects ($TARGET, $(ls "$ADDON"/kernels/*.hip | wc -l) files)"
ls "$ADDON"/kernels/*.hip | xargs -P "$JOBS" -I{} sh -c '
  f={}; n=$(basename "$f" .hip)
  "$0" -x hip -std=c++17 --offload-arch="$1" --cuda-device-only --no-gpu-bundle-output -O3 \
      --rocm-device-lib-path="$2/lib/llvm/amdgcn/bitcode" --hip-path="$2" \
      -I "$3/kernels" -I "$3" -o "$4/kernels/$n.$1.hsaco" "$f"' "$HIP_CLANG" "$TARGET" "$SDK" "$ADDON" "$OUT" || exit 1

echo "== add-on library objects (matchers, host)"
ls "$ADDON"/*.cpp | xargs -P "$JOBS" -I{} sh -c '
  f={}; n=$(basename "$f" .cpp)
  "$0" -std=c++17 -O2 -c -DGGML_HRX_HIP_ADDON \
      -I "$1" -I "$2/ggml/include" -I "$2/ggml/src" -I "$2/ggml/src/ggml-hrx" -I "$2/ggml/src/ggml-hrx/hip" \
      -I "$2/ggml/src/ggml-hrx/kernel-corpus" -I "$3" -I "$4/include" -I "$5/src/libhrx/include" \
      -o "$6/addon/$n.o" "$f"' "$HOST_CXX" "$ADDON" "$FORK" "$(dirname "$CATALOG_INC")" "$SDK" "${LIBHRX:-$HOME/hrx-build}" "$OUT" || exit 1

echo "== fingerprint check"
python3 "$HERE/fingerprint-check.py" "$OUT/kernels" "$OUT/addon" || exit 1

# Every kernel in the objects just built must have a registry entry: the host can only dispatch an
# id it has, and an object can contain a kernel no matcher can select (three such gaps were fixed
# by hand before anything compared the two sets).
echo "== kernel id check"
python3 "$HERE/check-kernel-ids.py" --objects "$OUT/kernels" || exit 1
echo "== check passed"
