#!/usr/bin/env python3
"""pkg_check.py: a release staging directory carries every file its Python and its run scripts use.

Standard library only (it runs on the build host and on a DGX Spark). Called by backends/metal/tools/package.sh and
backends/cuda/package.sh after staging and before the tarball is written; also usable by hand on an unpacked release.

  pkg_check.py py STAGED_DIR SOURCE_DIR [--optional NAME ...]
      Every .py in STAGED_DIR (and its packages, e.g. profiles/) is parsed. A module it imports (top level or inside a
      function, `import x`, `from x import y`, `from pkg.mod import y`, importlib.import_module("x")) that exists in
      SOURCE_DIR as x.py or x/ must exist in STAGED_DIR too. So must a sibling file named by a string literal
      ("vision.py", "templates/x.jinja") that exists in SOURCE_DIR: the 0.8.0 Spark NemoChonk front end lacked
      vision.py, which vision_torch.py reads as text, and its image requests failed. An import inside a
      `try: ... except ImportError` (or in that handler: a fallback) is optional and only noted when missing; so is one named by --optional.
      Third-party modules (not in SOURCE_DIR) are not checked.
  pkg_check.py paths STAGE_ROOT SCRIPT [SCRIPT ...] [--allow REL ...]
      Every relative path of the form (build|tools|frontend|gate|data|engine)/... written literally in the staged
      SCRIPTs (shell, relative to STAGE_ROOT, e.g. run.sh) exists under STAGE_ROOT. Paths with a shell expansion in
      them are skipped. --allow takes paths that a script names but the release deliberately omits (a source-checkout
      branch, a file generated at first start).

Exit 0 when complete, 1 with one `pkg_check: missing ...` line per gap, 2 on a usage error.
"""
import ast
import os
import re
import sys

SIBLING = re.compile(r"^(?:[A-Za-z0-9_]+/)*[A-Za-z0-9_.-]+\.(?:py|jinja|json)$")


def _catches_import_error(handler):
    t = handler.type
    if t is None:
        return True  # a bare except
    names = [t] if not isinstance(t, ast.Tuple) else list(t.elts)
    return any(isinstance(n, ast.Name) and n.id in ("ImportError", "ModuleNotFoundError", "Exception") for n in names)


class _Uses(ast.NodeVisitor):
    """-> self.mods: [(dotted module, optional, line)], self.strings: [(literal, optional, line)]"""

    def __init__(self, pkg):
        self.pkg, self.mods, self.strings, self.opt = pkg, [], [], 0

    def visit_Try(self, node):
        guarded = any(_catches_import_error(h) for h in node.handlers)
        self.opt += guarded
        for n in node.body + node.handlers:  # the try and its fallback (except ImportError: import other)
            self.visit(n)
        self.opt -= guarded
        for n in node.orelse + node.finalbody:
            self.visit(n)

    visit_TryStar = visit_Try

    def visit_Import(self, node):
        for a in node.names:
            self.mods.append((a.name, self.opt > 0, node.lineno))

    def visit_ImportFrom(self, node):
        if node.level:  # relative: from . import x / from .x import y, inside a package
            base = self.pkg
            mod = ".".join(p for p in (base, node.module) if p)
            if node.module is None:
                for a in node.names:
                    self.mods.append((f"{base}.{a.name}" if base else a.name, self.opt > 0, node.lineno))
                return
        else:
            mod = node.module
            for a in node.names:  # from profiles import nemochonk: maybe a submodule
                self.mods.append((f"{mod}.{a.name}", True, node.lineno))
        self.mods.append((mod, self.opt > 0, node.lineno))

    def visit_Call(self, node):
        f = node.func
        name = f.attr if isinstance(f, ast.Attribute) else f.id if isinstance(f, ast.Name) else ""
        if name in ("import_module", "__import__") and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str):
            self.mods.append((node.args[0].value, self.opt > 0, node.lineno))
        self.generic_visit(node)

    def visit_Constant(self, node):
        if isinstance(node.value, str) and SIBLING.match(node.value):
            self.strings.append((node.value, self.opt > 0, node.lineno))


def _module_paths(src, dotted):
    """The SOURCE_DIR files a dotted module needs: x -> x.py or x/__init__.py; a.b -> a/__init__.py and a/b.py."""
    parts, need = dotted.split("."), []
    for i in range(1, len(parts) + 1):
        stem = os.path.join(*parts[:i])
        if os.path.isfile(os.path.join(src, stem + ".py")):
            need.append(stem + ".py")
            break  # a module, not a package: what follows is an attribute
        if os.path.isdir(os.path.join(src, stem)):
            init = os.path.join(stem, "__init__.py")
            if os.path.isfile(os.path.join(src, init)):
                need.append(init)
            continue
        break
    return need


def check_py(staged, src, optional):
    missing, notes, seen = [], [], set()
    for root, dirs, files in os.walk(staged):
        dirs[:] = [d for d in dirs if d != "__pycache__"]
        for fn in sorted(files):
            if not fn.endswith(".py"):
                continue
            path = os.path.join(root, fn)
            rel = os.path.relpath(path, staged)
            pkg = os.path.dirname(rel).replace(os.sep, ".")
            try:
                with open(path, encoding="utf-8") as f:
                    tree = ast.parse(f.read(), filename=rel)
            except SyntaxError as e:
                missing.append(f"{rel}:{e.lineno}: does not parse ({e.msg})")
                continue
            u = _Uses(pkg)
            u.visit(tree)
            wants = [(p, opt or mod.split(".")[0] in optional, line, f"import {mod}")
                     for mod, opt, line in u.mods for p in _module_paths(src, mod)]
            for s, opt, line in u.strings:  # a sibling file read by name: beside this file or at the top
                for base in (os.path.dirname(rel), ""):
                    cand = os.path.normpath(os.path.join(base, s))
                    if os.path.isfile(os.path.join(src, cand)):
                        wants.append((cand, opt, line, f'"{s}"'))
                        break
            for need, opt, line, why in sorted(wants, key=lambda w: (w[1], w[2])):  # required uses first
                if os.path.isfile(os.path.join(staged, need)) or (rel, need) in seen:
                    continue
                seen.add((rel, need))
                msg = f"{need} (needed by {rel}:{line}, {why})"
                (notes if opt else missing).append(msg)
    return missing, notes


PATH = re.compile(r"(?<![A-Za-z0-9_./$-])((?:build|tools|frontend|gate|data|engine)/[A-Za-z0-9_./-]*[A-Za-z0-9_])")


DOTDIR = re.compile(r"(?<![A-Za-z0-9_./-])\./")  # ./build/x
VARDIR = re.compile(r"\$(?:\{[^}]*\}|\([^)]*\)|[A-Za-z_][A-Za-z0-9_]*)/")


def check_paths(root, scripts, allow):
    missing = {}
    for s in scripts:
        p = os.path.join(root, s)
        if not os.path.isfile(p):
            missing[s] = f"{s} (the script itself)"
            continue
        with open(p, encoding="utf-8", errors="replace") as f:
            lines = f.readlines()
        for n, line in enumerate(lines, 1):
            code = line.split(" #", 1)[0] if not line.lstrip().startswith("#") else ""
            code = DOTDIR.sub(" ", VARDIR.sub(" ", code))  # "$E/build/x", "${0:A:h}/tools/x": relative to the release root
            for m in PATH.finditer(code):
                rel = m.group(1).rstrip(".")
                end = m.end(1)
                if end < len(code) and code[end] in "$*{":  # tools/x_$y.py, build/*.metallib: not a literal path
                    continue
                if rel in allow or os.path.exists(os.path.join(root, rel)):
                    continue
                if os.path.exists(os.path.join(root, os.path.dirname(s), rel)):  # relative to the script (engine/)
                    continue
                missing.setdefault(rel, f"{rel} (named by {s}:{n})")
    return [missing[k] for k in sorted(missing)]


def main(argv):
    def opt_list(flag):
        out = []
        while flag in argv:
            i = argv.index(flag)
            out.append(argv[i + 1])
            del argv[i:i + 2]
        return out
    if len(argv) < 3 or argv[0] not in ("py", "paths"):
        print(__doc__, file=sys.stderr)
        return 2
    if argv[0] == "py":
        optional = set(opt_list("--optional"))
        if len(argv) != 3:
            print(__doc__, file=sys.stderr)
            return 2
        missing, notes = check_py(argv[1], argv[2], optional)
        for m in notes:
            print(f"pkg_check: note: optional {m} is not staged")
    else:
        allow = set(opt_list("--allow"))
        missing = check_paths(argv[1], argv[2:], allow)
    for m in missing:
        print(f"pkg_check: missing {m}", file=sys.stderr)
    return 1 if missing else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
