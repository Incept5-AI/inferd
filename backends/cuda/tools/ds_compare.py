#!/usr/bin/env python3
"""Compare ds_check output with tools/ds_ref.py's npz. Runs anywhere numpy imports.
usage: ds_compare.py ref.npz <engine prefix> [--rows a:b]
  logits: <prefix>_logits.f32 [n][V] against ref logits (last n positions of each): top-1 agreement, KL(ref||eng),
          NLL of the true next token on both sides (judge by NLL: index top-k ties flip under any rounding change)
  streams: every <prefix>_h<L>.f32 ([rows][4][5120]) against ref h_L: overall cosine, worst row, relative L2
  --rows a:b selects which reference positions the engine rows correspond to (default: the last rows)."""
import glob
import os
import re
import sys

import numpy as np

V, D = 129280, 5120
a = sys.argv[1:]
ref = np.load(a[0])
pre = a[1]
rows = None
if "--rows" in a:
    s = a[a.index("--rows") + 1].split(":")
    rows = (int(s[0]), int(s[1]))
toks = ref["tokens"]
T = len(toks)

if os.path.exists(pre + "_logits.f32") and "logits" in ref:
    e = np.fromfile(pre + "_logits.f32", dtype=np.float32).reshape(-1, V).astype(np.float64)
    r = ref["logits"].astype(np.float64)
    n = min(len(e), len(r))
    e, r = e[-n:], r[-n:]
    first = T - n
    lr = r - r.max(1, keepdims=True)
    le = e - e.max(1, keepdims=True)
    lzr = np.log(np.exp(lr).sum(1, keepdims=True))
    lze = np.log(np.exp(le).sum(1, keepdims=True))
    pr = np.exp(lr - lzr)
    kl = (pr * ((lr - lzr) - (le - lze))).sum(1)
    top1 = (r.argmax(1) == e.argmax(1))
    nxt = toks[first + 1:]
    k = len(nxt)
    nll_r = -(lr - lzr)[np.arange(k), nxt].mean() if k else float("nan")
    nll_e = -(le - lze)[np.arange(k), nxt].mean() if k else float("nan")
    print(f"logits ({n} rows): top-1 ref==eng {top1.sum()}/{n}  KL mean {kl.mean():.5f} max {kl.max():.5f}  "
          f"NLL ref {nll_r:.4f} eng {nll_e:.4f}  next-token top-1 ref {(r.argmax(1)[:k] == nxt).mean():.3f} "
          f"eng {(e.argmax(1)[:k] == nxt).mean():.3f}")
for f in sorted(glob.glob(pre + "_h*.f32"), key=lambda s: int(re.findall(r"_h(\d+)\.f32$", s)[0])):
    L = int(re.findall(r"_h(\d+)\.f32$", f)[0])
    if f"h_{L}" not in ref:
        continue
    e = np.fromfile(f, dtype=np.float32).reshape(-1, 4 * D).astype(np.float64)
    r = ref[f"h_{L}"].reshape(-1, 4 * D).astype(np.float64)
    if rows:
        r = r[rows[0]:rows[1]]
    else:
        r = r[-len(e):]
    n = min(len(e), len(r))
    e, r = e[-n:], r[-n:]
    cos_rows = (e * r).sum(1) / np.sqrt((e * e).sum(1) * (r * r).sum(1) + 1e-30)
    cos = (e * r).sum() / np.sqrt((e * e).sum() * (r * r).sum())
    rel = np.sqrt(((e - r) ** 2).sum() / (r * r).sum())
    print(f"h_{L:2d}: cos {cos:.6f}  worst row {cos_rows.min():.6f} (row {cos_rows.argmin()})  rel L2 {rel:.2e}")
