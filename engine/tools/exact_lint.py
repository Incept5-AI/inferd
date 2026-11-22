#!/usr/bin/env python3
"""exact_lint.py: the determinism rules for exact kernels, checked from build.sh (refactor C2, REPLAN-2026-11-22 (b) #5).

An exact kernel source is one build.sh compiles with -fno-fast-math. The rules (PLAN.md section 8, 21 Nov):
  1. Flags: an exact source is compiled with BOTH -fno-fast-math and -ffp-contract=off ("$EXACT" in build.sh).
     -fno-fast-math alone does not stop FMA contraction, so the bits can change with the compiler's choices.
  2. No cross-threadgroup handoff inside one launch: no device-scope atomics (`device atomic_*`, atomic ops on device
     pointers) and no device-scope fences (`thread_scope_device`, `atomic_thread_fence`). On the two-die M5 Ultra a
     last-threadgroup combine is nondeterministic (decodek, 21 Nov), and atomic-append order changes summation order.
  3. Threadgroup atomics are allowed only where their result does not depend on order (integer histograms / counts)
     and the line, or the line before it, says so: `exact-lint: ok <reason>`.
The same annotation on a line silences rules 2 and 3 for that line (state the reason). Sources in ALLOW_CONTRACT are
exact-intent sources that predate rule 1 (built -fno-fast-math only); changing their flags changes their bits, so each
moves to "$EXACT" in its own gated step and leaves the list.

  tools/exact_lint.py [engine_dir]        exit 1 on any violation; prints one line per finding
"""
import os
import re
import sys

ALLOW_CONTRACT = {
    "kernels/model/dsv41_mma.metal": "DeepSeek DSpark drafter tiles (DS_DSPARK_MMA, L4b): drafts only, never the output; the gated drafts (mm1) were built this way",
    "kernels/model/hy4.metal": "Hy4 (built -fno-fast-math since hy4flash); moves to $EXACT with a gated Hy4 step",
    "kernels/model/inkling.metal": "Inkling fp32 kernels (L6); moves to $EXACT with a gated Inkling step",
}
OK = re.compile(r"exact-lint:\s*ok\b")
DEV_ATOMIC = re.compile(r"\bdevice\s+(?:const\s+)?atomic_\w+|\bthread_scope_device\b|\batomic_thread_fence\b")
TG_ATOMIC = re.compile(r"\bthreadgroup\s+atomic_\w+|\batomic_(?:fetch_\w+|exchange|compare_exchange\w*|store|load)_explicit\b")
COMMENT = re.compile(r"//.*$")
METAL = re.compile(r"xcrun metal (.*?)-c (\S+\.metal)")


def exact_sources(build_sh):
    """{source: has -ffp-contract=off} for every .metal compiled with -fno-fast-math (or $EXACT)."""
    src = open(build_sh).read()
    exact_def = re.search(r"^EXACT=\((.*)\)", src, re.M)
    exact_flags = exact_def.group(1) if exact_def else ""
    out = {}
    for line in src.splitlines():
        if line.lstrip().startswith("#"):
            continue
        for flags, f in METAL.findall(line):
            flags = flags.replace("${EXACT[@]}", exact_flags).replace("$EXACT", exact_flags)
            if "-fno-fast-math" in flags:
                out[f] = "-ffp-contract=off" in flags
    return out


def includes(path, root, seen):
    """The source and every quoted include reachable from it (relative to the file, then to engine/src)."""
    if path in seen or not os.path.exists(path):
        return
    seen.add(path)
    for m in re.finditer(r'^\s*#\s*include\s+"([^"]+)"', open(path, errors="replace").read(), re.M):
        for base in (os.path.dirname(path), os.path.join(root, "src")):
            p = os.path.normpath(os.path.join(base, m.group(1)))
            if os.path.exists(p):
                includes(p, root, seen)
                break


def lint(root):
    bad = []
    srcs = exact_sources(os.path.join(root, "build.sh"))
    for f, contract in sorted(srcs.items()):
        if not contract and f not in ALLOW_CONTRACT:
            bad.append(f"{f}: built -fno-fast-math without -ffp-contract=off (use \"${{EXACT[@]}}\" in build.sh)")
    files = set()
    for f in srcs:
        includes(os.path.join(root, f), root, files)
    for p in sorted(files):
        lines = open(p, errors="replace").read().splitlines()
        rel = os.path.relpath(p, root)
        for n, raw in enumerate(lines):
            code = COMMENT.sub("", raw)
            if OK.search(raw) or (n and OK.search(lines[n - 1])):
                continue
            if DEV_ATOMIC.search(code):
                bad.append(f"{rel}:{n + 1}: device-scope atomic or fence in an exact kernel source "
                           f"(cross-threadgroup handoff): {raw.strip()[:100]}")
            elif TG_ATOMIC.search(code):
                bad.append(f"{rel}:{n + 1}: threadgroup atomic without `exact-lint: ok <why order does not matter>`: "
                           f"{raw.strip()[:100]}")
    return srcs, files, bad


def main(argv):
    root = os.path.abspath(argv[1] if len(argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    srcs, files, bad = lint(root)
    for b in bad:
        print("exact_lint: " + b)
    allowed = sorted(f for f, c in srcs.items() if not c and f in ALLOW_CONTRACT)
    print(f"exact_lint: {len(srcs)} exact sources ({len(files)} files with includes), {len(bad)} finding(s)"
          + (f"; contraction still allowed (listed) in {', '.join(allowed)}" if allowed else ""))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
