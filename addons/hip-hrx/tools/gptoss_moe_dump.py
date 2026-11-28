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

# Dumps one gpt-oss layer's routed-expert tensors for gptoss-moe-harness.cpp:
#   <out>/{gate,up,down}.raw   MXFP4 expert weights as stored ([experts][rows][k/32] 17-byte blocks)
#   <out>/{gate,up,down}.bias  f32 [experts][rows]
#   <out>/shape.txt            "k rows experts"
# usage: gptoss_moe_dump.py <model.gguf> <layer> <out dir>
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "gguf-py"))
import numpy as np
from gguf import GGUFReader

model, layer, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)
tensors = {t.name: t for t in GGUFReader(model).tensors}
shape = None
for part in ("gate", "up", "down"):
    w = tensors[f"blk.{layer}.ffn_{part}_exps.weight"]
    b = tensors[f"blk.{layer}.ffn_{part}_exps.bias"]
    assert w.tensor_type.name == "MXFP4", w.tensor_type.name
    np.ascontiguousarray(w.data).tofile(out / f"{part}.raw")
    np.ascontiguousarray(b.data, dtype=np.float32).tofile(out / f"{part}.bias")
    k, rows, experts = (int(x) for x in w.shape[:3])
    assert shape in (None, (k, rows, experts))
    shape = (k, rows, experts)
(out / "shape.txt").write_text("%d %d %d\n" % shape)
print("k rows experts", shape)
