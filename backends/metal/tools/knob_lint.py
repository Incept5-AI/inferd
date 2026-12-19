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
  5. Every environment name the front end (frontend/*.py, profiles/) reads, and every INFERD_* name run.sh / install.sh
     read, is registered when it shares a prefix with a registered knob: the engine's start-up check (warn_unknown)
     otherwise prints "not a known knob (ignored)" for a setting that works (19 Dec: INFERD_AUDIT_LOG and 16 more).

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


PY_ENV = re.compile(r"""(?:os\.environ\.get|os\.getenv|environ\.get|_env_num|_env_int|_env_float|_env_flag)\(\s*["']([A-Z][A-Z0-9_]*)["']"""
                    r"""|os\.environ\[\s*["']([A-Z][A-Z0-9_]*)["']\s*\]|["']([A-Z][A-Z0-9_]*)["']\s+(?:not\s+)?in\s+os\.environ""")
SH_ENV = re.compile(r"\$\{?(INFERD_[A-Z0-9_]*)")
SH_INTERNAL = {"INFERD_DRAFT_NAMES"}  # run.sh's own arrays, never read from the environment


def unregistered_env(engine, names):
    """Check 5: env names read by the front end / run scripts that warn_unknown would call unknown."""
    prefixes = {n.split("_")[0] for n in names if "_" in n and not n.startswith("_")} - {"NO"}
    bad, seen = [], set()
    py = []
    for d in ("frontend", os.path.join("frontend", "profiles")):
        p = os.path.join(engine, d)
        if os.path.isdir(p):
            py += [os.path.join(d, f) for f in sorted(os.listdir(p)) if f.endswith(".py") and not f.startswith("test_")]
    for rel, rx in [(r, PY_ENV) for r in py] + [(r, SH_ENV) for r in ("run.sh", "install.sh")]:
        path = os.path.join(engine, rel)
        if not os.path.exists(path):
            continue
        with open(path, errors="replace") as f:
            for no, line in enumerate(f, 1):
                for m in rx.finditer(line):
                    n = next(g for g in (m.groups() if m.groups() else (m.group(1),)) if g)
                    if n in names or n in seen or n in SH_INTERNAL or n.split("_")[0] not in prefixes:
                        continue
                    seen.add(n)
                    bad.append(f"{rel}:{no}: {n} is read here but not registered: the engine warns it is unknown "
                               f"(add an X({n}, Frontend, ...) row to src/core/config.h)")
    return bad


def lint(engine):
    names = registered(engine)
    bad = unregistered_env(engine, names)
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
