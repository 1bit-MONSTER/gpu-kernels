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

# Reference data for the ZAYA CCA prefill HIP kernel harness (zaya-cca-prefill-harness.hip).
# Real weights from a ZAYA GGUF; real layer-input activations: the first N prompt tokens through
# the embedding scale and attn_norm, then attn_q / attn_k (dequantized) give Qraw / Kraw.
# The reference follows the graph in src/models/zaya.cpp (float64, with the depthwise output
# rounded to f16 as ggml's f16 x f32 matmul does to its activations).
#
# usage: zaya_cca_ref.py <gguf> <tokenizer.json> <text> <layer> <T> <S> <outdir>
import sys, os, json
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../../../../../gguf-py"))
from gguf import GGUFReader
from gguf.quants import dequantize

gguf_path, tok_path, text_path, layer, T, S, out = sys.argv[1:8]
layer, T, S = int(layer), int(T), int(S)
os.makedirs(out, exist_ok=True)
r = GGUFReader(gguf_path)
tens = {t.name: t for t in r.tensors}

def deq(name, rows=None):
    t = tens[name]
    data = t.data
    if rows is not None:
        data = data[rows]
    return dequantize(data, t.tensor_type).astype(np.float64)

from tokenizers import Tokenizer
tk = Tokenizer.from_file(tok_path)
ids = tk.encode(open(text_path).read()).ids
N = T * S + 2  # two extra leading tokens become the conv state of every sequence's test
ids = ids[:N]
emb = deq("token_embd.weight", np.array(ids))
x = (emb + deq("input_hidden_states_scale.bias")) * deq("input_hidden_states_scale.weight")
p = f"blk.{layer}."
eps = 1e-5
xn = x / np.sqrt((x * x).mean(-1, keepdims=True) + eps) * deq(p + "attn_norm.weight")
Wq = deq(p + "attn_q.weight")  # [1024, 2048]
Wk = deq(p + "attn_k.weight")
qraw_all = (xn @ Wq.T).astype(np.float32)  # [N, 1024]
kraw_all = (xn @ Wk.T).astype(np.float32)
w_dw = deq(p + "ssm_conv1d.weight").reshape(-1, 2)   # [n_qk, 2]
b_dw = deq(p + "ssm_conv1d.bias")
wg = tens[p + "cca_conv_grp.weight"].data.reshape(2, 1280, 128)  # [tap][row][ic], f16
b_g = deq(p + "cca_conv_grp.bias")
ks = deq(p + "cca_k_scale.weight")

n_head, n_kv, hd = 8, 2, 128
gqa = n_head // n_kv
n_qk = (n_head + n_kv) * hd

# sequence s uses tokens [2 + s*T, 2 + (s+1)*T); its conv state holds the raw q|k of the two
# tokens before it (sequence 0: tokens 0, 1), as a previous ubatch would have left it.
qraw = qraw_all[2:].reshape(S * T, 1024)
kraw = kraw_all[2:].reshape(S * T, 256)
state = np.zeros((S, n_qk, 2), np.float32)
for s in range(S):
    t0 = 2 + s * T
    state[s, :, 0] = np.concatenate([qraw_all[t0 - 2], kraw_all[t0 - 2]])
    state[s, :, 1] = np.concatenate([qraw_all[t0 - 1], kraw_all[t0 - 1]])

def ref(q, k, st):
    """q [T,1024], k [T,256], st [n_qk,2] -> Qcur_pre_rope [T,8,128], Kcur_pre_rope [T,2,128], new state"""
    Tn = q.shape[0]
    raw = np.concatenate([q, k], 1).astype(np.float64).T          # [n_qk, T]
    xp = np.concatenate([st.astype(np.float64), raw], 1)            # [n_qk, T+2]
    dw = w_dw[:, 0:1] * xp[:, :-1] + w_dw[:, 1:2] * xp[:, 1:]       # [n_qk, T+1]
    dw = dw + b_dw[:, None]
    dw16 = dw.astype(np.float32).astype(np.float16).astype(np.float64)
    grp = np.zeros((n_qk, Tn))
    for tap in range(2):
        W = wg[tap].astype(np.float64)                              # [1280, 128]
        for g in range(n_head + n_kv):
            grp[g*hd:(g+1)*hd] += W[g*hd:(g+1)*hd] @ dw16[g*hd:(g+1)*hd, tap:tap+Tn]
    grp = (grp + b_g[:, None]).T                                    # [T, n_qk]
    qp = q.astype(np.float64).reshape(Tn, n_head, hd)
    kp = k.astype(np.float64).reshape(Tn, n_kv, hd)
    qmq = 0.5 * (qp + np.repeat(kp, gqa, axis=1))
    qmk = 0.5 * (qp.reshape(Tn, n_kv, gqa, hd).sum(2) * (1.0 / gqa) + kp)
    Q = grp[:, :1024].reshape(Tn, n_head, hd) + qmq
    K = grp[:, 1024:].reshape(Tn, n_kv, hd) + qmk
    Q = Q / np.sqrt((Q * Q).mean(-1, keepdims=True) + 1e-24)
    K = K / np.sqrt((K * K).mean(-1, keepdims=True) + 1e-24) * ks[None, :, None]
    new_state = xp[:, Tn:Tn + 2]
    return Q.astype(np.float32), K.astype(np.float32), new_state.astype(np.float32)

Qs, Ks, NS = [], [], []
for s in range(S):
    Q, K, ns = ref(qraw[s*T:(s+1)*T], kraw[s*T:(s+1)*T], state[s])
    Qs.append(Q); Ks.append(K); NS.append(ns)

def w(name, a):
    np.ascontiguousarray(a).tofile(os.path.join(out, name))

w("qraw.f32", qraw); w("kraw.f32", kraw); w("state.f32", state)
w("w_dw.f32", w_dw.astype(np.float32)); w("b_dw.f32", b_dw.astype(np.float32))
w("w_grp.f16", np.ascontiguousarray(wg)); w("b_grp.f32", b_g.astype(np.float32)); w("k_scale.f32", ks.astype(np.float32))
w("q_ref.f32", np.concatenate(Qs)); w("k_ref.f32", np.concatenate(Ks)); w("state_ref.f32", np.stack(NS))
json.dump({"T": T, "S": S, "layer": layer, "n_head": n_head, "n_kv": n_kv,
           "q_absmax": float(np.abs(qraw).max()), "k_absmax": float(np.abs(kraw).max())},
          open(os.path.join(out, "meta.json"), "w"))
print("ok", out, "T", T, "S", S, "layer", layer, "|q|max", float(np.abs(qraw).max()))
