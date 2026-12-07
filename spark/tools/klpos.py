#!/usr/bin/env python3
"""KL(ref || eng) and top-1 agreement over position ranges. usage: klpos.py ref.npz key eng.f32 [lo hi ...]"""
import sys, numpy as np
V = 248320
r = np.load(sys.argv[1])[sys.argv[2]].astype(np.float64)
e = np.fromfile(sys.argv[3], dtype=np.float32).reshape(-1, V).astype(np.float64)
T = min(len(r), len(e)); r, e = r[-T:], e[-T:]
def sm(x):
    x = x - x.max(1, keepdims=True); p = np.exp(x); return p / p.sum(1, keepdims=True)
cuts = list(map(int, sys.argv[4:])) or [0, 2052, T]
for lo, hi in zip(cuts[:-1], cuts[1:]):
    pr, pe = sm(r[lo:hi]), sm(e[lo:hi])
    kl = (pr * (np.log(pr + 1e-30) - np.log(pe + 1e-30))).sum(1)
    print(f"  [{lo},{hi}) KL mean {kl.mean():.4f}  top1 {(r[lo:hi].argmax(1) == e[lo:hi].argmax(1)).mean():.4f}")
