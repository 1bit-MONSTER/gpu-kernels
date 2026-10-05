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

# Dumps one expert tensor of a GGUF for the MoE decode harness (moe-decode-harness.cpp):
#   <out>.raw   the tensor's bytes as stored (expert-major, rows of native GGUF blocks)
#   <out>.ref   f32 [n_ref][rows][k] of experts 0..n_ref-1, dequantized by gguf-py (the reference)
#   <out>.txt   "type k rows experts n_ref"
# usage: moe_decode_dump.py <model.gguf> <tensor name> <out prefix> [n_ref]
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
import numpy as np
from gguf import GGUFReader
from gguf.quants import dequantize

model, name, out = sys.argv[1], sys.argv[2], sys.argv[3]
n_ref = int(sys.argv[4]) if len(sys.argv) > 4 else 8
reader = GGUFReader(model)
tensor = next(t for t in reader.tensors if t.name == name)
k, rows, experts = (int(x) for x in tensor.shape[:3])
raw = np.ascontiguousarray(tensor.data)
raw.tofile(out + ".raw")
per_expert = raw.reshape(experts, -1)
ref = np.stack([dequantize(per_expert[e].reshape(rows, -1), tensor.tensor_type).reshape(rows, k) for e in range(n_ref)])
ref.astype(np.float32).tofile(out + ".ref")
Path(out + ".txt").write_text(f"{tensor.tensor_type.name} {k} {rows} {experts} {n_ref}\n")
print(tensor.tensor_type.name, k, rows, experts, raw.nbytes)
