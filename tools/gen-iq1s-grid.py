#!/usr/bin/env python3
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
"""Emit kernels/iq1s_grid.inc from ggml's own IQ1_S grid (engine#2832).

The table is ggml's, not ours: `iq1s_grid` in ggml-common.h is 2048 uint64 of eight signed bytes, and the kernel
must index it exactly as dequantize_row_iq1_s does or the weights come out permuted. Reading it from the pinned
tree keeps the copy honest and makes a regeneration a one-liner.

usage: gen-iq1s-grid.py <llama.cpp>/ggml/src/ggml-common.h > kernels/iq1s_grid.inc
"""
import re
import sys

EXPECTED = 2048


def main(argv):
    if len(argv) != 2:
        print(__doc__.strip().splitlines()[-1], file=sys.stderr)
        return 2
    text = open(argv[1]).read()
    try:
        begin = text.index('GGML_TABLE_BEGIN(uint64_t, iq1s_grid', )
        end = text.index('GGML_TABLE_END()', begin)
    except ValueError:
        print(f"{argv[1]}: no iq1s_grid table (is this ggml-common.h?)", file=sys.stderr)
        return 1
    values = re.findall(r'0x[0-9a-fA-F]{16}', text[begin:end])
    if len(values) != EXPECTED:
        print(f"{argv[1]}: {len(values)} grid entries, expected {EXPECTED}", file=sys.stderr)
        return 1
    out = sys.stdout
    out.write("__device__ __constant__ unsigned long long kIQ1SGrid[2048] = {\n")
    for i in range(0, len(values), 4):
        out.write('    ' + ', '.join(values[i:i + 4]) + ',\n')
    out.write("};\n")
    return 0


if __name__ == '__main__':
    sys.exit(main(sys.argv))
