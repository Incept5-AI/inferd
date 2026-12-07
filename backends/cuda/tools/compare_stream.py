#!/usr/bin/env python3
"""compare.py's numbers (cos, top-1, KL(ref || eng), max |diff|, teacher-forced NLL) streamed: the [T, V] fp32 logit
files are read BLOCK positions at a time (pread + POSIX_FADV_DONTNEED behind each block), so RSS stays near 1 GB
(compare.py holds ~35 GB for 3000-token sequences; a memmap still showed 6.6 GB of file pages). Same output format as compare.py. Plain numpy (host python works; no torch).
usage: compare_stream.py [--toks toks.txt] [--block 64] <ref prefix | ref.npz> <eng prefix> [eng prefix ...]"""
import os, sys
import numpy as np

V = 248320
args = sys.argv[1:]
toks, block = None, 32
while args and args[0].startswith("--"):
    if args[0] == "--toks":
        toks = [list(map(int, l.split())) for l in open(args[1]) if l.strip()]
    elif args[0] == "--block":
        block = int(args[1])
    args = args[2:]
ref_arg = args[0]
npz = np.load(ref_arg) if ref_arg.endswith(".npz") else None


def ref_rows(i):
    if npz is not None:
        k = f"logits_{i}"
        return Arr(npz[k]) if k in npz else None
    p = f"{ref_arg}_{i}.f32"
    return Rows(p) if os.path.exists(p) else None


class Rows:  # [T, V] fp32 file, read by row ranges, page cache dropped behind each read
    def __init__(self, p):
        self.fd = os.open(p, os.O_RDONLY)
        self.n = os.fstat(self.fd).st_size // (4 * V)
        self.lo = 0
    def __len__(self): return self.n - self.lo
    def last(self, T): self.lo = self.n - T; return self
    def rows(self, a, z):
        off, nb = (self.lo + a) * 4 * V, (z - a) * 4 * V
        x = np.frombuffer(os.pread(self.fd, nb, off), dtype=np.float32).reshape(z - a, V)
        os.posix_fadvise(self.fd, off, nb, os.POSIX_FADV_DONTNEED)
        return x


class Arr:  # an in-memory reference (npz) with the same interface
    def __init__(self, a): self.a = a; self.lo = 0
    def __len__(self): return len(self.a) - self.lo
    def last(self, T): self.lo = len(self.a) - T; return self
    def rows(self, a, z): return self.a[self.lo + a:self.lo + z]


def logsm(x):  # float64 log-softmax per row
    x = x - x.max(1, keepdims=True)
    return x - np.log(np.exp(x).sum(1, keepdims=True))


for pre in args[1:]:
    print(f"== {pre}", flush=True)
    i = 0
    while True:
        r_all = ref_rows(i)
        p = f"{pre}_{i}.f32"
        if r_all is None or not os.path.exists(p):
            break
        e_all = Rows(p)
        T = min(len(r_all), len(e_all))
        r_all, e_all = r_all.last(T), e_all.last(T)
        cos_min, cos_sum, top1, kl_sum, kl_max, maxabs = 1.0, 0.0, 0, 0.0, 0.0, 0.0
        nll_r, nll_e = [], []
        for a in range(0, T, block):
            z = min(T, a + block)
            r = r_all.rows(a, z).astype(np.float64)
            e = e_all.rows(a, z).astype(np.float64)
            cos = (r * e).sum(1) / np.sqrt((r * r).sum(1) * (e * e).sum(1))
            cos_min = min(cos_min, float(cos.min()))
            cos_sum += float(cos.sum())
            top1 += int((r.argmax(1) == e.argmax(1)).sum())
            maxabs = max(maxabs, float(np.abs(r - e).max()))
            lr, le = logsm(r), logsm(e)
            pr = np.exp(lr)
            kl = (pr * (lr - le)).sum(1)
            kl_sum += float(kl.sum())
            kl_max = max(kl_max, float(kl.max()))
            if toks:  # NLL of the true next token at kept positions (the last T positions of the sequence)
                seq = toks[i]
                for j in range(a, z):
                    pos = len(seq) - T + j
                    if j < T - 1:
                        nll_r.append(-lr[j - a, seq[pos + 1]])
                        nll_e.append(-le[j - a, seq[pos + 1]])
        line = (f"seq {i}: T={T} cos min {cos_min:.5f} mean {cos_sum / T:.5f}  top1 {top1}/{T}  "
                f"KL mean {kl_sum / T:.4f} max {kl_max:.4f}  maxabs {maxabs:.3f}")
        if toks:
            line += f"  NLL ref {np.mean(nll_r):.4f} eng {np.mean(nll_e):.4f}"
        print(line, flush=True)
        i += 1
import resource
print(f"max RSS {resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024:.0f} MiB", file=sys.stderr)
