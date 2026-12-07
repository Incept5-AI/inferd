"""criteria.py: the quality metrics of the gate (refactor step P4; 04-quality.md section 2.1).

Everything here is CPU-only numpy and works on two kinds of input:
  logits     teacher-forced logits of a tail window, one file per sequence: s<b>.f32 (a reference, float32) or
             s<b>.bf16 (the engine, raw bf16), rows = positions P .. T-1 (qdump / refs/ref_dump.py layout);
  positions  per-position metrics (an .npz written by score_dirs, the same columns as the 20 Nov quality baseline's
             score.py, so its stored files are inputs too).

Per position (fp64 log-softmax on both sides, vocabulary-wide):
  kl      KL(R0 || x) in nats
  top0    R0's argmax; topc the candidate's
  margin  R0's logit gap between its own top-1 and the candidate's top-1 (0 when they agree). A top-1 flip is
          "material" when margin > tau (tie-aware flips; tau below)
  nll0/nllc  NLL of the true next token (NaN on the last row)
  cos     cosine of the raw logits (continuity with ref_logits.py; never a gate)
Per run, against the band (R1 = the ecosystem reference, plus its perturbations, all scored against R0):
  tau     99th percentile of R0's margin where R1 flips top-1 (data-driven near-tie threshold)
  D       per-position KL(R0||x) - KL(R0||R1), paired; mean with a 95% block bootstrap over sequences (positions in a
          sequence are correlated), plus the median of D and the ratio of medians
  coarse KL over R0's top-K plus one tail bucket: a lower bound of the full KL (data processing), for references
          cached as top-K only (big models)
The exact-pass rule is `verdict()` (README "The exact-pass rule"; it replaces 04's 0.1 x KL(R1) bound, too tight at
12 sequences because a few end-of-turn positions dominate every mean).
"""
import json
import os

import numpy as np

COLS = ("seq", "pos", "kl", "top0", "topc", "margin", "nll0", "nllc", "cos")


# ----------------------------------------------------------------------------------------------------------------------
# logits files

def read_tokens(path):
    lines = open(path).read().split("\n")
    B, T = map(int, lines[0].split())
    return B, T, [list(map(int, l.split())) for l in lines[1:1 + B]]


def load_logits(d, b, rows):
    """Sequence b's tail logits from directory d as float32 [rows, V], or None. .f32 wins over .bf16."""
    f32, bf = os.path.join(d, f"s{b}.f32"), os.path.join(d, f"s{b}.bf16")
    if os.path.exists(f32):
        return np.fromfile(f32, dtype=np.float32).reshape(rows, -1)
    if os.path.exists(bf):
        u = np.fromfile(bf, dtype=np.uint16).astype(np.uint32) << 16
        return u.view(np.float32).reshape(rows, -1)
    return None


def logsm(x):
    x = x.astype(np.float64)
    m = x.max(axis=1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(axis=1, keepdims=True))


def score_block(x0, xc, nxt):
    """Per-position metrics of candidate rows xc against R0 rows x0 (same shape), next tokens nxt (-1 = none)."""
    l0, lc = logsm(x0), logsm(xc)
    p0 = np.exp(l0)
    kl = (p0 * (l0 - lc)).sum(axis=1)
    t0, tc = x0.argmax(axis=1), xc.argmax(axis=1)
    rows = np.arange(len(x0))
    margin = x0[rows, t0].astype(np.float64) - x0[rows, tc]
    ok = nxt >= 0
    nll0 = np.where(ok, -l0[rows, np.where(ok, nxt, 0)], np.nan)
    nllc = np.where(ok, -lc[rows, np.where(ok, nxt, 0)], np.nan)
    cos = (x0.astype(np.float64) * xc).sum(1) / np.linalg.norm(x0.astype(np.float64), axis=1) / np.linalg.norm(
        xc.astype(np.float64), axis=1)
    return dict(kl=kl, top0=t0, topc=tc, margin=margin, nll0=nll0, nllc=nllc, cos=cos)


def score_dirs(toks, r0_dir, cand_dir, out=None, P=2048, block=64):
    """Score every sequence of cand_dir against r0_dir (the 20 Nov score.py, row blocks of 64). -> dict (+ .npz)."""
    _, T, seqs = read_tokens(toks)
    N = T - P
    cols = {k: [] for k in COLS}
    missing = []
    for b in range(len(seqs)):
        r0, c = load_logits(r0_dir, b, N), load_logits(cand_dir, b, N)
        if r0 is None or c is None:
            missing.append(b)
            continue
        if r0.shape != c.shape:
            raise SystemExit(f"seq {b}: shape {c.shape} vs R0 {r0.shape}")
        nxt = np.array(seqs[b][P + 1:] + [-1])
        for a in range(0, N, block):
            m = score_block(r0[a:a + block], c[a:a + block], nxt[a:a + block])
            n = len(m["kl"])
            m["seq"], m["pos"] = np.full(n, b), P + a + np.arange(n)
            for k in COLS:
                cols[k].append(m[k])
    res = {k: np.concatenate(v) if v else np.array([]) for k, v in cols.items()}
    res["missing"] = np.array(missing)
    if out:
        np.savez_compressed(out, **res)
    return res


def load_positions(p):
    z = np.load(p)
    return {k: z[k] for k in z.files}


# ----------------------------------------------------------------------------------------------------------------------
# top-K references (big models: the refcache stores R0 as top-K + tail mass, 04 section 2.1)

def topk_pack(logits, K=1024):
    """float32 [N, V] logits -> (idx int32 [N, K] by descending logit, logp float32 [N, K], tail float64 [N]) where tail
    is log of the mass outside the top K."""
    lp = logsm(logits)
    idx = np.argsort(-logits, axis=1, kind="stable")[:, :K].astype(np.int32)
    top = np.take_along_axis(lp, idx, axis=1)
    rest = 1.0 - np.exp(top).sum(axis=1)
    tail = np.log(np.clip(rest, 1e-300, None))
    return idx, top.astype(np.float32), tail


def coarse_kl(idx, logp0, tail0, cand_logits):
    """KL(R0 || x) over the partition {each of R0's top-K tokens} + {everything else}: a lower bound of the full KL.
    idx/logp0/tail0 from topk_pack(R0); cand_logits float32 [N, V]."""
    lc = logsm(cand_logits)
    qc = np.take_along_axis(lc, idx.astype(np.int64), axis=1)
    p0 = np.exp(logp0.astype(np.float64))
    restc = np.log(np.clip(1.0 - np.exp(qc).sum(axis=1), 1e-300, None))
    kl = (p0 * (logp0 - qc)).sum(axis=1) + np.exp(tail0) * (tail0 - restc)
    return kl


# ----------------------------------------------------------------------------------------------------------------------
# statistics

def key(z):
    return z["seq"].astype(np.int64) * 100000 + z["pos"]


def pair(x, y, f):
    """per-position f(x) - f(y) on the positions both have -> (diff, seq ids)"""
    common, ix, iy = np.intersect1d(key(x), key(y), return_indices=True)
    return f(x)[ix] - f(y)[iy], x["seq"][ix]


def boot(d, s, rng, n=10000):
    """mean of d and its 95% interval, resampling whole sequences (block bootstrap)."""
    ok = np.isfinite(d)
    d, s = d[ok], s[ok]
    us = np.unique(s)
    sums = np.array([d[s == u].sum() for u in us])
    cnts = np.array([(s == u).sum() for u in us])
    idx = rng.integers(0, len(us), size=(n, len(us)))
    means = sums[idx].sum(1) / cnts[idx].sum(1)
    return d.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def boot_stat(z, ref, stat, rng, n=2000):
    """A statistic stat(x_vals, ref_vals) on paired positions, with a 95% block-bootstrap interval over sequences."""
    common, ix, iy = np.intersect1d(key(z), key(ref), return_indices=True)
    s = z["seq"][ix]
    us = np.unique(s)
    groups = [np.nonzero(s == u)[0] for u in us]
    point = stat(ix, iy)
    vals = []
    for _ in range(n):
        pick = np.concatenate([groups[i] for i in rng.integers(0, len(us), size=len(us))])
        vals.append(stat(ix[pick], iy[pick]))
    return point, np.percentile(vals, 2.5), np.percentile(vals, 97.5)


def tau_of(r1):
    flip1 = r1["top0"] != r1["topc"]
    return float(np.percentile(r1["margin"][flip1], 99)) if flip1.sum() >= 5 else float(r1["margin"][flip1].max(initial=0))


def flips(z, tau):
    f = z["top0"] != z["topc"]
    return int(f.sum()), int((f & (z["margin"] > tau)).sum())


# ----------------------------------------------------------------------------------------------------------------------
# the 20 Nov quality-baseline table, reproduced byte for byte (same RNG stream: one default_rng(0), consumed in row order)

def qb_table(meta, r1, bands, exact, runs, title=""):
    """meta: token-set .json (domains); r1: positions; bands: [(name, positions)]; exact: {path: positions};
    runs: [(name 'path:cfg', positions)]. -> markdown text, identical to results/quality-baseline-2026-11-20's
    summarize.py output for the same inputs."""
    dom = {m["seq"]: m["domain"] for m in meta["seqs"]}
    rng = np.random.default_rng(0)
    flip1 = r1["top0"] != r1["topc"]
    tau = tau_of(r1)
    kl_r1 = r1["kl"].mean()
    lines = [f"## {title}", "",
             f"R1 = mlx_lm bf16 (whole sequence). tau (99th pct of R0 margin where R1 flips) = {tau:.4f} "
             f"({int(flip1.sum())} R1 flips / {len(flip1)} positions). Exact-pass bound: 0.1 x KL(R1) = {0.1 * kl_r1:.6f}.", ""]

    def row(name, z, ex=None):
        kl = z["kl"]
        fl = z["top0"] != z["topc"]
        mat = fl & (z["margin"] > tau)
        dn = z["nllc"] - z["nll0"]
        D, Dlo, Dhi = boot(*pair(z, r1, lambda q: q["kl"]), rng)
        ns = len(set(z['seq'].tolist()))
        cells = [name, f"{ns}x{len(kl) // max(1, ns)}",
                 f"{kl.mean():.5f}", f"{np.median(kl):.6f}", f"{np.percentile(kl, 99):.4f}", f"{kl.max():.3f}",
                 f"{fl.mean() * 100:.2f}%", f"{mat.mean() * 100:.3f}%", f"{np.nanmean(dn):+.5f}",
                 f"{D:+.5f} [{Dlo:+.5f}, {Dhi:+.5f}]"]
        if ex is not None:
            k, klo, khi = boot(*pair(z, ex, lambda q: q["kl"]), rng)
            n, nlo, nhi = boot(*pair(z, ex, lambda q: q["nllc"]), rng)
            cells += [f"{k:+.5f} [{klo:+.5f}, {khi:+.5f}]", f"{n:+.5f} [{nlo:+.5f}, {nhi:+.5f}]"]
        else:
            cells += ["", ""]
        return "| " + " | ".join(cells) + " |"

    hdr = ("| run | seqs x pos | KL mean | KL median | KL p99 | KL max | top-1 flips | material flips | dNLL vs R0 | "
           "D = KL - KL(R1) [95%] | dKL vs exact [95%] | dNLL vs exact [95%] |")
    lines += [hdr, "|" + "---|" * 12]
    lines.append(row("R1 mlx_lm bf16", r1))
    for n, z in bands:
        lines.append(row(n, z))
    for n, z in runs:
        pth = n.split(":")[0]
        lines.append(row(n, z, exact.get(pth) if not n.endswith(":exact") else None))
    doms = sorted(set(dom.values()))
    lines += ["", "Per domain, KL mean (top-1 flip %):", "",
              "| run | " + " | ".join(doms) + " |", "|---|" + "---|" * len(doms)]
    for n, z in [("R1", r1)] + runs:
        cells = []
        for d in doms:
            m = np.isin(z["seq"], [s for s, dd in dom.items() if dd == d])
            cells.append(f"{z['kl'][m].mean():.5f} ({(z['top0'][m] != z['topc'][m]).mean() * 100:.1f}%)" if m.any() else "-")
        lines.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------------------------------------------------
# the exact-pass rule (P4 proposal for decision D10; numbers in README "The exact-pass rule")

RULE = dict(
    median_ratio_max=1.25,  # median KL(x) / median KL(R1), bootstrap upper bound
    median_floor=5e-5,      # ... or, below this median KL (nats, bootstrap upper bound), the point ratio <= median_ratio_max
    mean_ratio_max=1.0,     # upper bound of mean D <= this x mean KL(R1): never more than twice R1's mean distance
    p99_ratio_max=1.25,     # KL p99 <= this x the band's largest p99
    flip_q=0.99,            # material flips <= the 99% Poisson quantile at the band's largest material-flip count
)


def poisson_q(lam, q):
    """Smallest k with P(X <= k) >= q for X ~ Poisson(lam)."""
    k, p, c = 0, np.exp(-lam), np.exp(-lam)
    while c < q:
        k += 1
        p *= lam / k
        c += p
    return k


def band_stats(r1, members, tau):
    """The band: R1 and its perturbation members, each against R0."""
    zs = [("R1", r1)] + list(members)
    out = []
    for n, z in zs:
        f, m = flips(z, tau)
        out.append(dict(name=n, kl_mean=float(z["kl"].mean()), kl_median=float(np.median(z["kl"])),
                        kl_p99=float(np.percentile(z["kl"], 99)), flips=f, material=m, n=int(len(z["kl"]))))
    return out


def verdict(z, r1, band, tau, rule=RULE, seed=1):
    """Exact-pass verdict of one run against the band. Returns a dict with every statistic and 'pass'."""
    rng = np.random.default_rng(seed)
    D, Dlo, Dhi = boot(*pair(z, r1, lambda q: q["kl"]), rng)
    med = lambda ix, iy: float(np.median(z["kl"][ix]) / np.median(r1["kl"][iy]))
    mr, mrlo, mrhi = boot_stat(z, r1, med, rng)
    dmed = float(np.median(pair(z, r1, lambda q: q["kl"])[0]))
    f, m = flips(z, tau)
    bm = max(b["material"] for b in band)
    bp99 = max(b["kl_p99"] for b in band)
    p99 = float(np.percentile(z["kl"], 99))
    kl_r1 = float(r1["kl"].mean())
    flip_cap = poisson_q(max(bm, 1) * len(z["kl"]) / max(1, band[0]["n"]), rule["flip_q"])
    # Median floor (D10 amendment, 22 Nov): when the arm's median KL is below median_floor nats with 95% confidence, the
    # median leg asks only that the point ratio be <= median_ratio_max. Drawn after the statistics above, so their
    # resamples (and every pre-floor number) are unchanged.
    # The point test is median(x) <= 1.25 x median(R1), not mr <= 1.25: a degenerate R1 (R1 == R0, median <= 0) gives a
    # negative ratio, and must not pass.
    _, _, jy = np.intersect1d(key(z), key(r1), return_indices=True)
    km, kmlo, kmhi = boot_stat(z, r1, lambda ix, iy: float(np.median(z["kl"][ix])), rng)
    by_floor = bool(mrhi > rule["median_ratio_max"] and kmhi <= rule.get("median_floor", 0.0)
                    and km <= rule["median_ratio_max"] * float(np.median(r1["kl"][jy])))
    checks = {
        "median": mrhi <= rule["median_ratio_max"] or by_floor,
        "mean": Dhi <= rule["mean_ratio_max"] * kl_r1,
        "p99": p99 <= rule["p99_ratio_max"] * bp99,
        "material_flips": m <= flip_cap,
    }
    return dict(D=D, D_lo=Dlo, D_hi=Dhi, D_median=dmed, median_ratio=mr, median_ratio_lo=mrlo, median_ratio_hi=mrhi,
                kl_mean=float(z["kl"].mean()), kl_median=float(np.median(z["kl"])), kl_median_hi=kmhi,
                median_by_floor=bool(by_floor), kl_p99=p99, flips=f, material=m,
                flip_cap=flip_cap, band_p99=bp99, kl_r1=kl_r1, old_rule=bool(Dhi <= 0.1 * kl_r1),
                checks=checks, **{"pass": all(checks.values())})


def verdict_table(r1, members, runs, rule=RULE):
    """Markdown: the band, then one verdict row per run (medians, material flips and the rule beside the means)."""
    tau = tau_of(r1)
    band = band_stats(r1, members, tau)
    L = [f"tau = {tau:.4f}. Rule: median-ratio UB <= {rule['median_ratio_max']} (or point ratio <= that when the median "
         f"KL UB <= {rule.get('median_floor', 0.0):g}), mean D UB <= {rule['mean_ratio_max']} x "
         f"KL(R1), p99 <= {rule['p99_ratio_max']} x band p99, material flips <= Poisson {rule['flip_q']} quantile of "
         "the band's.", "",
         "| band member | KL mean | KL median | KL p99 | flips | material |", "|---|---|---|---|---|---|"]
    for b in band:
        L.append(f"| {b['name']} | {b['kl_mean']:.5f} | {b['kl_median']:.6f} | {b['kl_p99']:.4f} | {b['flips']} | {b['material']} |")
    L += ["", "| run | KL mean / median / p99 | median ratio vs R1 [95%] | median D | mean D [95%] | flips (material, cap) "
              "| 0.1xKL(R1) rule | proposed rule | failing |", "|---|---|---|---|---|---|---|---|---|"]
    out = []
    for n, z in runs:
        v = verdict(z, r1, band, tau, rule)
        out.append((n, v))
        L.append(f"| {n} | {v['kl_mean']:.5f} / {v['kl_median']:.6f} / {v['kl_p99']:.4f} | {v['median_ratio']:.3f} "
                 f"[{v['median_ratio_lo']:.3f}, {v['median_ratio_hi']:.3f}] | {v['D_median']:+.2e} | {v['D']:+.5f} "
                 f"[{v['D_lo']:+.5f}, {v['D_hi']:+.5f}] | {v['flips']} ({v['material']}, {v['flip_cap']}) | "
                 f"{'pass' if v['old_rule'] else 'FAIL'} | {'pass' if v['pass'] else 'FAIL'} | "
                 f"{', '.join(k for k, ok in v['checks'].items() if not ok) or '-'}"
                 f"{' (median by floor)' if v['median_by_floor'] else ''} |")
    return "\n".join(L) + "\n", out


def to_json(x):
    return json.loads(json.dumps(x, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
