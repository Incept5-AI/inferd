"""ink_compare.py: teacher-forced logits comparison for Inkling 2 Mini (22 Nov 2026).

  python ink_compare.py REF.bin ENG.bin V [LABEL]
REF/ENG: f32 rows of V logits each (ref_inkling.py's ALL.bin or OUT.bin, ink_test's). Prints per-file: rows, top-1
agreement, KL(ref || eng) mean / median / p99 / max, cosine min, and the rows whose top-1 differs with the reference's
margin between its top-1 and the engine's choice (a near-tie when the margin is small)."""
import sys
import numpy as np


def logsoftmax(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def main(a):
    V = int(a[3])
    r = np.fromfile(a[1], dtype=np.float32).reshape(-1, V).astype(np.float64)
    e = np.fromfile(a[2], dtype=np.float32).reshape(-1, V).astype(np.float64)
    assert r.shape == e.shape, (r.shape, e.shape)
    lr, le = logsoftmax(r), logsoftmax(e)
    kl = (np.exp(lr) * (lr - le)).sum(-1)
    t1r, t1e = r.argmax(-1), e.argmax(-1)
    cos = (r * e).sum(-1) / np.linalg.norm(r, axis=-1) / np.linalg.norm(e, axis=-1)
    agree = (t1r == t1e).mean()
    lab = a[4] if len(a) > 4 else ""
    print(f"{lab} rows {len(r)}: top-1 {agree * 100:.1f}%  KL mean {kl.mean():.2e} median {np.median(kl):.2e} "
          f"p99 {np.quantile(kl, 0.99):.2e} max {kl.max():.2e}  cos min {cos.min():.6f}  finite {np.isfinite(e).all()}")
    for i in np.nonzero(t1r != t1e)[0]:
        print(f"   row {i}: ref top-1 {t1r[i]} ({r[i, t1r[i]]:.3f}), eng top-1 {t1e[i]} (ref logit {r[i, t1e[i]]:.3f}, "
              f"margin {r[i, t1r[i]] - r[i, t1e[i]]:.3f}), KL {kl[i]:.2e}")


if __name__ == "__main__":
    main(sys.argv)
