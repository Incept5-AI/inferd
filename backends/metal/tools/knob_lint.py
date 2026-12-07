#!/usr/bin/env python3
"""knob_lint.py: every environment knob the engine reads goes through the knob registry (knob registry Q1, 28 Nov).

Checks, over the C++ / Objective-C++ sources in src/, tools/ and gate/tools/ (not third_party/):
  1. No getenv outside src/core/config.h: a knob is read through knob::i / on / f / present / strict / raw / text,
     so `--knobs`, `--print-config` and the start-up block list it, and its value per preset is known.
  2. Every KN::NAME and every setenv / unsetenv("NAME") names a registered knob.
  3. gate/presets.py's EXACT names only registered knobs, each at the registry's `exact` value (the gate's copy of the
     preset cannot drift from the engine's).            [needs build/registry_test]
  4. docs/KNOBS.md is what `build/registry_test --markdown` prints (regenerate: build/registry_test --markdown >
     docs/KNOBS.md).                                    [needs build/registry_test]

  tools/knob_lint.py [engine_dir]     exit 1 on any finding; one line per finding
"""
import os
import re
import subprocess
import sys

SRC_DIRS = ("src", "tools", "gate/tools")
EXTS = (".h", ".hpp", ".cc", ".cpp", ".mm", ".m")
CONFIG = os.path.join("src", "core", "config.h")
GETENV = re.compile(r"\bgetenv\s*\(")
KN = re.compile(r"\bKN::([A-Z][A-Z0-9_]*)")
SETENV = re.compile(r"\b(?:setenv|unsetenv)\s*\(\s*\"([A-Z][A-Z0-9_]*)\"")
ROW = re.compile(r"\bX\(([A-Z][A-Z0-9_]*), (?:Correctness|Ops|Perf|Debug|Experiment|Tool|Frontend),")


def registered(engine):
    with open(os.path.join(engine, CONFIG)) as f:
        return set(ROW.findall(f.read()))


def sources(engine):
    for d in SRC_DIRS:
        for dp, dns, fns in os.walk(os.path.join(engine, d)):
            dns[:] = [x for x in dns if x not in ("third_party", "build")]
            for fn in sorted(fns):
                if fn.endswith(EXTS):
                    yield os.path.relpath(os.path.join(dp, fn), engine)


def strip_comments(line):
    i = line.find("//")
    return line if i < 0 else line[:i]


def lint(engine):
    names = registered(engine)
    bad = []
    for rel in sources(engine):
        with open(os.path.join(engine, rel), errors="replace") as f:
            for no, line in enumerate(f, 1):
                code = strip_comments(line)
                if rel != CONFIG and GETENV.search(code):
                    bad.append(f"{rel}:{no}: getenv outside the registry (use knob::i / on / raw ...): {line.strip()}")
                for n in KN.findall(code) + SETENV.findall(code):
                    if n not in names:
                        bad.append(f"{rel}:{no}: {n} is not a registered knob (src/core/config.h)")
    tool = os.path.join(engine, "build", "registry_test")
    if os.path.exists(tool):
        table = subprocess.run([tool, "--knobs"], capture_output=True, text=True, check=True).stdout
        exact = {}
        for line in table.splitlines():
            if line and not line.startswith("#"):
                c = line.split("\t")
                exact[c[0]] = c[5].rstrip("*")
        sys.path.insert(0, os.path.join(engine, "gate"))
        try:
            import presets
            for kv in presets.EXACT.split():
                k, v = kv.split("=", 1)
                if k not in exact:
                    bad.append(f"gate/presets.py: EXACT sets {k}, not a registered knob")
                elif exact[k] != v:
                    bad.append(f"gate/presets.py: EXACT sets {k}={v}, the registry's exact preset gives {exact[k]}")
        finally:
            sys.path.pop(0)
        md = subprocess.run([tool, "--markdown"], capture_output=True, text=True, check=True).stdout
        path = os.path.join(engine, "docs", "KNOBS.md")
        cur = open(path).read() if os.path.exists(path) else ""
        if cur != md:
            bad.append("docs/KNOBS.md is stale: build/registry_test --markdown > docs/KNOBS.md")
    return bad


def main():
    engine = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), ".."))
    bad = lint(engine)
    for b in bad:
        print(b)
    print(f"knob_lint: {len(registered(engine))} registered knobs: {'FAIL' if bad else 'ok'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
