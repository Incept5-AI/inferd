#!/usr/bin/env python3
"""ds_compare.py REF.npz FWD_PREFIX: ds_fwd's per-layer stream dumps (FWD_PREFIX.L<l>.bin, bf16 [T, 4, H], sequence 0)
and last-4-position logits (FWD_PREFIX.logits.bin, f32 [4, V]) against dsv41_ref.py --dump-layers --all-logits (row 0).
Per layer: min row cosine over the T x 4 stream rows, overall cosine, relative L2. Logits: cosine, top-1, top-5, KL."""
import os, sys
import numpy as np
ref, fp = np.load(sys.argv[1]), sys.argv[2]
T = ref["tokens"].shape[1]
def bf16(path, shape):
    u = np.fromfile(path, np.uint16).astype(np.uint32) << 16
    return u.view(np.float32).reshape(shape)
print(f"{'layer':>6} {'min-row cos':>12} {'cos':>10} {'rel L2':>9}")
l = 0
while os.path.exists(f"{fp}.L{l}.bin") and f"h_{l}" in ref:
    y = ref[f"h_{l}"][0].astype(np.float64)              # [T, 4, H]
    x = bf16(f"{fp}.L{l}.bin", y.shape).astype(np.float64)
    fx, fy = x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1])
    rc = (fx * fy).sum(-1) / (np.linalg.norm(fx, axis=-1) * np.linalg.norm(fy, axis=-1) + 1e-30)
    c = (x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)
    print(f"{l:>6} {rc.min():12.6f} {c:10.6f} {np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30):9.2e}")
    l += 1
if os.path.exists(fp + ".logits.bin") and "logits" in ref:
    R = ref["logits"][0].astype(np.float64)                # [T, V]
    TL = min(T, 4)
    E = np.fromfile(fp + ".logits.bin", np.float32).reshape(TL, -1).astype(np.float64)
    for i in range(TL):
        r, e = R[T - TL + i], E[i]
        cos = r @ e / (np.linalg.norm(r) * np.linalg.norm(e))
        pr = np.exp(r - r.max()); pr /= pr.sum(); pe = np.exp(e - e.max()); pe /= pe.sum()
        kl = float((pr * (np.log(pr + 1e-30) - np.log(pe + 1e-30))).sum())
        t5 = len(set(np.argsort(-r)[:5]) & set(np.argsort(-e)[:5]))
        print(f"logits pos {T - TL + i}: cos {cos:.6f} KL {kl:.5f} top-1 ref {r.argmax()} eng {e.argmax()} "
              f"{'ok' if r.argmax() == e.argmax() else 'DIFF'} top-5 overlap {t5}/5")
