# commit_check.py MODEL SPEC_OUT P [--rows 1,..] [--max-gap G] [--engine DIR] [--trace FILE] [--keep]
# Scores EVERY generated token of spec_test's speculative output against the engine's own plain decoding of the same
# text. tie_check.py judges the first position where the plain and speculative outputs differ; a wrong token the text
# comparison never reaches (the two texts have already parted at a near-tie) is not seen there. Here each chosen row
# of SPEC_OUT (prompt + generated tokens) is teacher-forced through `decode_test check ... 1` (single-row steps) with
# LOGITS_ALL, and each generated token is reported by how far below that position's top token it sits (0 = it is the
# top token). Plain decoding of its own output scores 0 nearly everywhere; verify paths that only differ by rounding
# stay within a fraction of a logit; a verify row scored on wrong inputs shows as tokens several logits down.
#
#   SPEC_OUT   spec_test's outputs file (its "outputs:" line, or SPEC_OUT): B plain rows, then B speculative rows
#   P          prompt tokens per row (the rows of one spec_test run share the prompt length)
#   --rows     rows of SPEC_OUT to score (default: the speculative half); a plain row is the control
#   --max-gap  a token further below the top than this fails the check (default 0.75; exit status 1)
#   --engine   the engine directory holding build/decode_test (default: two levels up from this file)
#   --trace    spec_test's SPEC_TRACE file (B = 1): names the cycle and row of each failing token
#   --keep     keep the logits file (float32 [tokens][vocab], about 1 MB per token on a 248k vocabulary)
import argparse, os, subprocess, sys
import numpy as np


def score(engine, model, toks, P, base, keep):
    T = len(toks)
    with open(base + ".txt", "w") as f:
        f.write(f"1 {T}\n" + " ".join(map(str, toks)) + "\n")
    env = dict(os.environ, LOGITS_ALL=base)
    r = subprocess.run(["./build/decode_test", "check", model, base + ".txt", base + ".last.bin", "1"],
                       cwd=engine, env=env, capture_output=True, text=True)
    lf = base + "_1.f32"
    if r.returncode != 0 or not os.path.exists(lf):
        sys.exit(f"commit_check: decode_test failed: {r.stdout[-300:]} {r.stderr[-300:]}")
    V = os.path.getsize(lf) // 4 // T
    L = np.memmap(lf, dtype=np.float32, mode="r", shape=(T, V))
    out = []
    for i in range(P, T):
        row = np.asarray(L[i - 1])
        out.append((float(row.max() - row[toks[i]]), int((row > row[toks[i]]).sum()), i))
    del L
    for p in (base + ".txt", base + ".last.bin") + (() if keep else (lf,)):
        if os.path.exists(p):
            os.remove(p)
    return out


def main(argv):
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("spec_out", nargs="?", default=os.environ.get("SPEC_OUT"))
    ap.add_argument("prompt_tokens", type=int)
    ap.add_argument("--rows", default="", help="comma-separated rows of SPEC_OUT (default: the speculative half)")
    ap.add_argument("--max-gap", type=float, default=0.75)
    ap.add_argument("--engine", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    ap.add_argument("--trace", help="spec_test's SPEC_TRACE file (B = 1)")
    ap.add_argument("--keep", action="store_true")
    args = ap.parse_args(argv)
    if not args.spec_out:
        sys.exit("commit_check: give spec_test's output file (its 'outputs:' line) or set SPEC_OUT")
    outf, P = os.path.abspath(args.spec_out), args.prompt_tokens
    rows = [list(map(int, l.split())) for l in open(outf) if l.strip()]
    pick = [int(x) for x in args.rows.split(",") if x.strip()] or list(range(len(rows) // 2, len(rows)))
    cyc = []  # (cycle, row in the cycle, tokens the cycle committed) per generated token, from SPEC_TRACE
    if args.trace:
        commits = list(map(int, open(args.trace).read().split(":")[1].split()))
        for ci, c in enumerate(commits):
            cyc += [(ci, o, c) for o in range(c)]
    bad = 0
    for ri in pick:
        toks = rows[ri]
        res = score(os.path.abspath(args.engine), os.path.abspath(args.model), toks, P, f"{outf}.row{ri}", args.keep)
        g = np.array([x[0] for x in res])
        over = [x for x in res if x[0] > args.max_gap]
        bad += len(over)
        print(f"row {ri}: {len(res)} generated tokens: top token {int((g == 0).sum())}, within 0.25 "
              f"{int(((g > 0) & (g <= 0.25)).sum())}, 0.25-{args.max_gap} {int(((g > 0.25) & (g <= args.max_gap)).sum())}, "
              f"above {args.max_gap}: {len(over)}; worst {g.max():.2f}")
        lead = len(res) - len(cyc)  # tokens committed before the first traced cycle
        for gap, rank, i in over:
            k = i - P - lead
            where = f" (cycle {cyc[k][0]}, row {cyc[k][1]} of {cyc[k][2]} committed)" if cyc and 0 <= k < len(cyc) else ""
            print(f"  generated #{i - P}: token {toks[i]} is {gap:.2f} below the plain top token, rank {rank}{where}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
