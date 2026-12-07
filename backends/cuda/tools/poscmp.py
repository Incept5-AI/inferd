#!/usr/bin/env python3
"""Per-position comparison. usage: poscmp.py a.npz|prefix b.npz|prefix seq"""
import sys, os, numpy as np
V = 248320
def get(src, i):
    if src.endswith(".npz"): return np.load(src)[f"logits_{i}"].astype(np.float64)
    return np.fromfile(f"{src}_{i}.f32", dtype=np.float32).reshape(-1, V).astype(np.float64)
i = int(sys.argv[3]); a = get(sys.argv[1], i); b = get(sys.argv[2], i)
toks = open("/w/tmp/toks.txt").read().split("\n")[i].split()
for t in range(len(a)):
    cos = (a[t]*b[t]).sum()/np.sqrt((a[t]**2).sum()*(b[t]**2).sum())
    ta, tb = a[t].argsort()[-3:][::-1], b[t].argsort()[-3:][::-1]
    print(f"{t:3d} tok={toks[t]:>7} cos={cos:.4f} top3 a={list(ta)} b={list(tb)} amax={a[t].max():.2f} bmax={b[t].max():.2f}")
