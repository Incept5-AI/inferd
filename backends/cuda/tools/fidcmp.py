#!/usr/bin/env python3
"""KL(ref || x), top-1 agreement and teacher-forced NLL for Flash-Next logits from any of our producers, aligned from
position 0 (row j predicts ids[j+1]). The first source is the reference.
Sources: <dir>/ref_<i>.npy (fnref --dir, fp16 [T-1, V]), <file>.npz:<key> (fnref --out, [T, V]), <prefix>_<i>.f32
(fn_check check, fp32 [T, V]).
usage: fidcmp.py --toks qwen38_6x2047.txt --seq 0 [--len 1024] REF X [X ...]   (toks: `label<TAB>ids` or plain ids)"""
import argparse, numpy as np

V = 248320
ap = argparse.ArgumentParser()
ap.add_argument("--toks", required=True)
ap.add_argument("--seq", type=int, default=0)
ap.add_argument("--len", type=int, default=0, help="tokens of the sequence to score (default all)")
ap.add_argument("srcs", nargs="+")
a = ap.parse_args()
lines = [l.rstrip("\n") for l in open(a.toks) if l.strip()]
ids = np.array(list(map(int, lines[a.seq].split("\t")[-1].split())))
if a.len:
    ids = ids[:a.len]
n = len(ids) - 1  # scored rows


def load(src):
    if ".npz:" in src:
        f, k = src.split(":")
        x = np.load(f)[k]
    elif src.endswith(".npy"):
        x = np.load(src, mmap_mode="r")
    else:
        x = np.memmap(src, dtype=np.float32, mode="r").reshape(-1, V)
    if len(x) < n:
        raise SystemExit(f"{src}: {len(x)} rows < {n}")
    return x


def stats(x):  # log-softmax rows in chunks (fp64)
    out = []
    for c in range(0, n, 256):
        r = np.asarray(x[c:min(c + 256, n)], dtype=np.float64)
        r = r - r.max(1, keepdims=True)
        out.append(r - np.log(np.exp(r).sum(1, keepdims=True)))
    return out


ref = stats(load(a.srcs[0]))
tg = ids[1:n + 1]


def nll(ls):
    return float(np.mean(np.concatenate([c[np.arange(len(c)), tg[i * 256:i * 256 + len(c)]] for i, c in enumerate(ls)])) * -1)


print(f"seq {a.seq}, {n} scored positions; ref {a.srcs[0]}: NLL {nll(ref):.4f}")
for s in a.srcs[1:]:
    x = stats(load(s))
    kl = np.concatenate([(np.exp(r) * (r - e)).sum(1) for r, e in zip(ref, x)])
    t1 = np.concatenate([r.argmax(1) == e.argmax(1) for r, e in zip(ref, x)])
    print(f"  {s}: KL mean {kl.mean():.4f} p50 {np.median(kl):.4f} p99 {np.percentile(kl, 99):.3f}  top1 {t1.mean():.4f}  "
          f"NLL {nll(x):.4f}", flush=True)
