"""ink_cmp.py: teacher-forced logits comparison for Inkling 2 Mini.

  python3 ink_cmp.py TOKS STRIDE REF.bin ENG.bin [LABEL]
REF / ENG: f32 rows of VU logits at positions STRIDE-1, 2 STRIDE-1, ... of every sequence of TOKS ([B][T/S][VU]: the
Mac engine's ref_inkling.py ALL.bin layout, ink_check logits). Prints rows, top-1 agreement, KL(ref || eng) mean / median /
p99 / max, cosine min, and the teacher-forced NLL of the true next token under each (positions whose next token exists),
plus the flips with the reference's margin (a near-tie when small)."""
import sys
import numpy as np

VU = 200058


def lsm(x):
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def main(a):
    lines = open(a[1]).read().split("\n")
    B, T = map(int, lines[0].split())
    toks = [list(map(int, l.split())) for l in lines[1:1 + B]]
    S = int(a[2])
    per = T // S
    r = np.fromfile(a[3], dtype=np.float32).reshape(-1, VU)
    e = np.fromfile(a[4], dtype=np.float32).reshape(-1, VU)
    assert r.shape == e.shape == (B * per, VU), (r.shape, e.shape, B * per)
    kl, t1r, t1e, cos, nr, ne, flips = [], [], [], [], [], [], []
    for i in range(0, len(r), 64):
        rr, ee = r[i:i + 64].astype(np.float64), e[i:i + 64].astype(np.float64)
        lr, le = lsm(rr), lsm(ee)
        kl.append((np.exp(lr) * (lr - le)).sum(-1))
        t1r.append(rr.argmax(-1)); t1e.append(ee.argmax(-1))
        cos.append((rr * ee).sum(-1) / np.linalg.norm(rr, axis=-1) / np.linalg.norm(ee, axis=-1))
        for j in range(len(rr)):
            row = i + j
            b, p = row // per, (row % per + 1) * S - 1
            if p + 1 < T:
                nxt = toks[b][p + 1]
                nr.append(-lr[j, nxt]); ne.append(-le[j, nxt])
            if t1r[-1][j] != t1e[-1][j]:
                flips.append((row, int(t1r[-1][j]), int(t1e[-1][j]), rr[j, t1r[-1][j]] - rr[j, t1e[-1][j]], kl[-1][j]))
    kl = np.concatenate(kl); t1r = np.concatenate(t1r); t1e = np.concatenate(t1e); cos = np.concatenate(cos)
    lab = a[5] if len(a) > 5 else ""
    print(f"{lab} rows {len(kl)}: top-1 {(t1r == t1e).mean() * 100:.1f}%  KL mean {kl.mean():.2e} median "
          f"{np.median(kl):.2e} p99 {np.quantile(kl, 0.99):.2e} max {kl.max():.2e}  cos min {cos.min():.6f}  "
          f"NLL ref {np.mean(nr):.4f} eng {np.mean(ne):.4f} ({len(nr)} pos)  finite {np.isfinite(e).all()}")
    for row, a1, b1, mg, k in flips:
        print(f"   row {row}: ref top-1 {a1}, eng {b1}, ref margin {mg:.3f}, KL {k:.2e}")


if __name__ == "__main__":
    main(sys.argv)
