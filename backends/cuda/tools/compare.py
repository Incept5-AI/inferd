#!/usr/bin/env python3
"""Compare engine logits (<prefix>_<i>.f32, [T, V]) with reference npz (logits_<i>). Runs in the vLLM image.
usage: compare.py ref.npz prefix [prefix2 ...]"""
import sys, os
import numpy as np

V = 248320
class Pref(dict):  # engine output prefix used as the reference
    def __init__(self, pre): self.pre = pre
    def __contains__(self, k): return os.path.exists(f"{self.pre}_{k.split('_')[1]}.f32")
    def __getitem__(self, k): return np.fromfile(f"{self.pre}_{k.split('_')[1]}.f32", dtype=np.float32).reshape(-1, V)
toks = None
args = sys.argv[1:]
if args[0] == "--toks":
    toks = [list(map(int, l.split())) for l in open(args[1]) if l.strip()]
    args = args[2:]
ref = np.load(args[0]) if args[0].endswith(".npz") else Pref(args[0])
def nll(lg, seq):  # mean NLL of the true next token over the kept positions (last len(lg) positions)
    T = len(seq); P = len(lg); out = []
    for j in range(P - 1):
        pos = T - P + j
        row = lg[j] - lg[j].max(); lse = np.log(np.exp(row).sum())
        out.append(lse - row[seq[pos + 1]])
    return float(np.mean(out))
for pre in args[1:]:
    print(f"== {pre}")
    i = 0
    while f"logits_{i}" in ref and os.path.exists(f"{pre}_{i}.f32"):
        r = ref[f"logits_{i}"].astype(np.float64)
        e = np.fromfile(f"{pre}_{i}.f32", dtype=np.float32).reshape(-1, V).astype(np.float64)
        T = min(len(r), len(e))
        r, e = r[-T:], e[-T:]
        cos = (r * e).sum(1) / np.sqrt((r * r).sum(1) * (e * e).sum(1))
        top1 = (r.argmax(1) == e.argmax(1))
        lr = r - r.max(1, keepdims=True); pr = np.exp(lr); pr /= pr.sum(1, keepdims=True)
        le = e - e.max(1, keepdims=True); pe = np.exp(le); pe /= pe.sum(1, keepdims=True)
        kl = (pr * (np.log(pr + 1e-30) - np.log(pe + 1e-30))).sum(1)
        print(f"seq {i}: T={T} cos min {cos.min():.5f} mean {cos.mean():.5f}  top1 {top1.sum()}/{T}  "
              f"KL mean {kl.mean():.4f} max {kl.max():.4f}  maxabs {np.abs(r-e).max():.3f}"
              + (f"  NLL ref {nll(r, toks[i]):.4f} eng {nll(e, toks[i]):.4f}" if toks else ""))
        i += 1
