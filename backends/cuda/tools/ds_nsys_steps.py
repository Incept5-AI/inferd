#!/usr/bin/env python3
"""Per-forward breakdown of an nsys sqlite export (ds_check / ds_inferd): forwards are delimited by k_embed launches.
usage: ds_nsys_steps.py <report.sqlite> [first:last forward range ...]
Prints, per range: mean forward wall (embed to next embed), GPU busy, idle gaps, NCCL kernel time, and the top kernels
(ms per forward). Also prints every forward's wall time so slow ones stand out."""
import sqlite3
import sys
from collections import defaultdict

db = sqlite3.connect(sys.argv[1])
names = dict(db.execute("select id, value from StringIds"))
ks = db.execute("select start, end, shortName from CUPTI_ACTIVITY_KIND_KERNEL order by start").fetchall()
ks = [(s, e, names[n]) for s, e, n in ks]
emb = [s for s, e, n in ks if n == "k_embed"]
print(f"{len(ks)} kernels, {len(emb)} forwards")
bounds = emb + [ks[-1][1]]
fw = [[] for _ in emb]
j = 0
for k in ks:
    while j + 1 < len(emb) and k[0] >= emb[j + 1]:
        j += 1
    if k[0] >= emb[0]:
        fw[j].append(k)
walls = [(bounds[i + 1] - bounds[i]) / 1e6 for i in range(len(emb))]
print("forward wall ms:", " ".join(f"{w:.0f}" for w in walls))


def busy(kl):
    t, end = 0, 0
    for s, e, n in kl:
        s = max(s, end)
        if e > s:
            t += e - s
            end = e
    return t


for rg in sys.argv[2:]:
    a, b = map(int, rg.split(":"))
    sel = range(a, min(b, len(emb)))
    n = len(sel)
    per = defaultdict(float)
    cnt = defaultdict(int)
    nccl = bz = 0
    for i in sel:
        bz += busy(fw[i])
        for s, e, nm in fw[i]:
            per[nm] += (e - s)
            cnt[nm] += 1
            if "nccl" in nm.lower():
                nccl += e - s
    w = sum(walls[i] for i in sel) / n
    print(f"\n== forwards {a}:{b} ({n}): wall {w:.1f} ms, GPU busy {bz / n / 1e6:.1f} ms, idle {w - bz / n / 1e6:.1f} ms, "
          f"NCCL kernels {nccl / n / 1e6:.1f} ms")
    for nm, t in sorted(per.items(), key=lambda x: -x[1])[:22]:
        print(f"  {t / n / 1e6:9.2f} ms  {cnt[nm] / n:7.1f}x  {nm[:80]}")
