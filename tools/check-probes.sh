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
# check-probes.sh -- build and run the host-side probes under tools/ that assert what the *dispatcher decides*, with no
# device. `tools/check.sh` covers what the kernels compute and that their build metadata survives; it does not build the
# `*-probe.cpp` tools, and a probe that only its author can compile is not a check.
#
#   FORK=<llama.cpp checkout with ggml/src/ggml-hrx> tools/check-probes.sh
#   FORK=... CATALOG_DIR=<a configured build tree of that fork> LIBHRX=<hrx-system checkout> tools/check-probes.sh
#
# Same inputs as check.sh: FORK supplies the ggml-hrx headers the matchers compile against, CATALOG_DIR a configured
# build tree for the generated kernel-corpus-catalog.inc, LIBHRX the runtime headers. Knobs: HOST_CXX, OUT.
#
# How a probe is built (this is the part that is not obvious): each tools/<name>-probe.cpp #includes the matcher TU it
# tests, so the binary carries the matcher's own decision functions, and every other symbol the TU mentions has to be
# dropped rather than linked. Hence -ffunction-sections -fdata-sections and -Wl,--gc-sections: the probe calls only the
# pure decision helpers, so registration (register_checked_hip_kernel, hip_code_object_embedded) and the match functions
# fall out of the link. Without those flags the link stops on the registry symbols, which is what makes the include set
# look hairier than it is.
#
# Runs are declared per probe below, because the knob each probe tests is read once per process (static), so the two
# settings are two runs rather than two cases.
#
# MANUAL ONLY: no workflow runs this script (gpu-kernels has no CI of its own, and the engine's hrx_build builds the
# add-on but not these probes). Run it by hand after changing any tile or matcher decision in dispatch-hip-dense-prefill.cpp:
# gpu-kernels#84 found swiglu-tile-probe red since #79 (its decode section still asserted the _sb-only m64 tile), and
# the registration gap it now checks for had already shipped to main.
set -uo pipefail

HERE=$(cd "$(dirname "$0")" && pwd)
ADDON=$HERE/../addons/hip-hrx
OUT=${OUT:-${TMPDIR:-/tmp}/gpu-kernels-probes}
HOST_CXX=${HOST_CXX:-g++}
FORK=${FORK:?set FORK to a llama.cpp checkout (ggml/src/ggml-hrx)}
LIBHRX=${LIBHRX:-$HOME/hrx-build}

[ -d "$ADDON/tools" ] || { echo "FAIL: no $ADDON/tools"; exit 2; }
[ -f "$FORK/ggml/src/ggml-hrx/hip/hip-dispatches.h" ] || { echo "FAIL: $FORK has no ggml/src/ggml-hrx (set FORK)"; exit 2; }
CATALOG_INC=$(find "${CATALOG_DIR:-$FORK}" -maxdepth 4 -name kernel-corpus-catalog.inc 2>/dev/null | head -1)
[ -n "$CATALOG_INC" ] || { echo "FAIL: no kernel-corpus-catalog.inc under ${CATALOG_DIR:-$FORK} (configure a llama.cpp build there, or set CATALOG_DIR)"; exit 2; }
# check.sh's layout is $LIBHRX/src/libhrx/include; an hrx-system checkout on this box has $LIBHRX/libhrx/include.
for cand in "$LIBHRX/src/libhrx/include" "$LIBHRX/libhrx/include"; do
    [ -d "$cand" ] && HRX_INC=$cand && break
done
[ -n "${HRX_INC:-}" ] || { echo "FAIL: no libhrx include dir under $LIBHRX (set LIBHRX to an hrx-system checkout)"; exit 2; }

mkdir -p "$OUT" || exit 1

# the include set check.sh uses for the add-on objects, plus the probe's own cut-down link
common_flags() {
    printf '%s\n' -std=c++17 -O1 -ffunction-sections -fdata-sections -DGGML_HRX_HIP_ADDON \
        -I "$ADDON" \
        -I "$FORK/ggml/include" -I "$FORK/ggml/src" -I "$FORK/ggml/src/ggml-hrx" \
        -I "$FORK/ggml/src/ggml-hrx/hip" -I "$FORK/ggml/src/ggml-hrx/kernel-corpus" \
        -I "$(dirname "$CATALOG_INC")" -I "$HRX_INC"
}

echo "== building probes ($(ls "$ADDON"/tools/*-probe.cpp | wc -l) file(s))"
# shellcheck disable=SC2046
for src in "$ADDON"/tools/*-probe.cpp; do
    name=$(basename "$src" .cpp)
    # shellcheck disable=SC2046
    "$HOST_CXX" $(common_flags) -Wl,--gc-sections -o "$OUT/$name" "$src" || { echo "FAIL: $name did not build"; exit 1; }
    echo "   $name  ok"
done

echo "== running probes"
status=0

# gptoss-rope-probe: hip.gptoss.rope_kv's matcher declines ROPE(truncate=false) and same_rope() compares the flag.
if [ -x "$OUT/gptoss-rope-probe" ]; then
    "$OUT/gptoss-rope-probe" > "$OUT/gptoss-rope-probe.log" 2>&1
    rc=$?
    printf '   gptoss-rope-probe  %s\n' "$([ $rc = 0 ] && echo PASS || echo "FAIL (see $OUT/gptoss-rope-probe.log)")"
    [ $rc = 0 ] || status=1
fi

# swiglu-tile-probe: engine#1064. The knob is read once per process, so the two settings are two runs; each run asserts
# the whole decision table for its setting (the three governed formats, the eight ungoverned ones, decode, and mm).
if [ -x "$OUT/swiglu-tile-probe" ]; then
    for mode in sb plain; do
        case $mode in
            sb)    want=1 ;;
            plain) want=0 ;;
        esac
        GGML_HRX_HIP_DENSE_PREFILL_M128_SB=$want "$OUT/swiglu-tile-probe" "$mode" > "$OUT/swiglu-tile-probe.$mode.log" 2>&1
        rc=$?
        printf '   swiglu-tile-probe %-5s (M128_SB=%s)  %s\n' "$mode" "$want" "$([ $rc = 0 ] && echo PASS || echo "FAIL (see $OUT/swiglu-tile-probe.$mode.log)")"
        [ $rc = 0 ] || status=1
    done
fi

[ $status = 0 ] && echo "== probes passed" || echo "== PROBES FAILED"
exit $status
