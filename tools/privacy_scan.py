#!/usr/bin/env python3
"""privacy_scan.py: keep internal machine names, home paths, private addresses, keys and non-public commit identities
out of this public repository. Standard library only; run from anywhere inside the checkout.

  tools/privacy_scan.py                      tracked files of the working tree (contents and paths)
  tools/privacy_scan.py --rev REV            the files of commit REV instead of the working tree
  tools/privacy_scan.py --range A..B         what the commits A..B add: added lines, added paths, commit messages,
                                             and each commit's author and committer email
  tools/privacy_scan.py --range A..B --no-tree    only the range (the pre-push hook and CI scan both)
  (--range takes anything git rev-list does, e.g. "SHA --not --remotes" for a branch not pushed yet)
  tools/privacy_scan.py --list-rules         print the rules

Exit 1 with one `path:line: rule: text` (or `commit <sha>: ...`) line per finding, 0 when clean, 2 on a usage error.

Rules (generic shapes; see RULES below): the fleet's host names (Mac Studio, Mac mini and DGX Spark hosts, mDNS
`.local` / `.lan` names, ssh-alias paths), user home paths, Tailscale CGNAT addresses and tailnet names, addresses at
the company's domain, API-key and private-key shapes. Commit identities must be a GitHub noreply address
(`<id>+<login>@users.noreply.github.com`, or `noreply@github.com` as the committer of a web merge) unless listed.

The allow-list, tools/privacy_allow.txt, takes three kinds of line:
  allow <regex>      text the content rules ignore (a public role address, say); matched spans are blanked first
  skip <glob>        tracked paths the tree scan skips (the legacy results archive); added lines are still scanned
  identity <email>   a commit email accepted besides the noreply forms (an outside contributor's public address)

The rules below are written so that this file passes its own scan (no literal host name appears in it); keep it so.
"""
import argparse
import fnmatch
import os
import re
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ALLOW_FILE = os.path.join(HERE, "privacy_allow.txt")

# (rule, regex). Lookbehinds keep product names legal: "Mac mini M6" and the anchor "mac-mini-m6-..." pass, the host
# form "<mini>-m6-2" does not.
_W = r"(?<![\w-])"
RULES = [
    ("host-studio", re.compile(r"\bstudio-(?:256|512|m5u[\w-]*)\b", re.I)),
    ("host-mini", re.compile(_W + r"mini-m[4-9](?:-(?:pro|max))?(?:-\d+)?\b", re.I)),
    ("host-spark", re.compile(_W + r"spark\d{1,2}\b", re.I)),
    ("host-ssh-alias", re.compile(r"(?<![\w/.-])(?:studio|spark|mini)[\w-]*:~")),
    ("host-personal", re.compile(r"\bJohns-[\w-]+", re.I)),
    ("host-mdns", re.compile(r"\b[A-Za-z0-9][\w-]*\.(?:local|lan)\b(?![.\w-])")),
    ("user-path", re.compile(r"/(?:Users|home)/(?!Shared\b|runner\b|you\b|user\b|USER\b|ubuntu\b)[A-Za-z_][\w.-]*")),
    ("tailscale-ip", re.compile(r"(?<![\d.])100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d{1,3}\.\d{1,3}(?![\d.]*\d)")),
    ("tailnet-name", re.compile(r"\.ts\.net\b|\btail[0-9a-f]{4,}\b")),
    ("company-email", re.compile(r"[\w.+-]+@(?:[\w-]+\.)*incept5\.(?:com|ai|dev)\b", re.I)),
    ("key-openai-like", re.compile(r"\bsk-(?:ant-|proj-)?[A-Za-z0-9_-]{20,}")),
    ("key-private", re.compile(r"-----BEGIN (?:[A-Z]+ )*PRIVATE KEY-----")),
    ("key-aws", re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b")),
    ("key-github", re.compile(r"\b(?:gh[pousr]_[A-Za-z0-9]{36,}|github_pat_[A-Za-z0-9_]{40,})\b")),
    ("key-huggingface", re.compile(r"\bhf_[A-Za-z0-9]{30,}\b")),
    ("key-slack", re.compile(r"\bxox[abprs]-[A-Za-z0-9-]{10,}")),
    ("key-nostr", re.compile(r"\bnsec1[02-9ac-hj-np-z]{50,}\b")),
]
NOREPLY = re.compile(r"^(?:\d+\+)?[A-Za-z0-9-]+(?:\[bot\])?@users\.noreply\.github\.com$")
WEB_COMMITTER = "noreply@github.com"
MAX_BYTES = 8 << 20  # larger tracked files are data dumps; scanned only by path


def git(*args, text=True):
    r = subprocess.run(["git", *args], capture_output=True, text=text)
    if r.returncode:
        err = r.stderr if text else r.stderr.decode(errors="replace")
        sys.exit(f"privacy_scan: git {' '.join(args)} failed: {err.strip()}")
    return r.stdout


def load_allow(path):
    allow, skip, ident = [], [], set()
    if not os.path.exists(path):
        return allow, skip, ident
    with open(path, encoding="utf-8") as f:
        for no, line in enumerate(f, 1):
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            kind, _, val = line.partition(" ")
            val = val.strip()
            if kind == "allow":
                allow.append(re.compile(val))
            elif kind == "skip":
                skip.append(val)
            elif kind == "identity":
                ident.add(val.lower())
            else:
                sys.exit(f"privacy_scan: {path}:{no}: unknown kind {kind!r} (allow / skip / identity)")
    return allow, skip, ident


class Scanner:
    def __init__(self, allow, skip, ident):
        self.allow, self.skip, self.ident = allow, skip, ident
        self.hits = []

    def skipped(self, path):
        return any(fnmatch.fnmatchcase(path, g) for g in self.skip)

    def line(self, where, text):
        for a in self.allow:
            text = a.sub(lambda m: " " * len(m.group(0)), text)
        for rule, rx in RULES:
            m = rx.search(text)
            if m:
                self.hits.append(f"{where}: {rule}: {m.group(0)!r} in: {text.strip()[:160]}")

    def blob(self, path, data):
        if b"\0" in data[:8192] or len(data) > MAX_BYTES:
            return
        for no, text in enumerate(data.decode("utf-8", errors="replace").splitlines(), 1):
            self.line(f"{path}:{no}", text)

    def identity(self, sha, role, email):
        e = email.lower()
        if NOREPLY.match(email) or e in self.ident or (role == "committer" and e == WEB_COMMITTER):
            return
        self.hits.append(f"commit {sha[:12]}: identity: {role} email {email!r} is not a GitHub noreply address "
                         f"(git config user.email <id>+<login>@users.noreply.github.com; then rewrite the commit)")


def scan_tree(sc, rev):
    if rev:
        listing = git("ls-tree", "-r", "-z", "--full-tree", rev).split("\0")
        entries = []
        for ent in filter(None, listing):
            meta, path = ent.split("\t", 1)
            mode, kind, obj = meta.split()
            if kind == "blob" and mode != "160000":
                entries.append((path, obj))
    else:
        top = git("rev-parse", "--show-toplevel").strip()
        entries = [(p, None) for p in filter(None, git("ls-files", "-z", "--full-name", ":/").split("\0"))]
    n = 0
    for path, obj in entries:
        if sc.skipped(path):
            continue
        sc.line(f"{path} (path)", path)
        if obj is None:
            full = os.path.join(top, path)
            if not os.path.isfile(full) or os.path.islink(full):
                continue
            with open(full, "rb") as f:
                data = f.read(MAX_BYTES + 1)
        else:
            data = git("cat-file", "blob", obj, text=False)
        sc.blob(path, data)
        n += 1
    return n


HUNK = re.compile(r"^@@ -\S+ \+(\d+)(?:,\d+)? @@")


def scan_range(sc, rng):
    shas = [s for s in git("rev-list", "--reverse", *rng.split()).split() if s]
    for sha in shas:
        meta = git("show", "-s", "--format=%ae%x00%ce%x00%B", sha)
        ae, ce, msg = meta.split("\0", 2)
        sc.identity(sha, "author", ae)
        sc.identity(sha, "committer", ce)
        for no, text in enumerate(msg.splitlines(), 1):
            sc.line(f"commit {sha[:12]} message:{no}", text)
        # what this commit adds (first parent for merges: the lines the merge brings into the branch)
        parents = git("rev-list", "--parents", "-n", "1", sha).split()[1:]
        args = ["diff", "--no-color", "--no-ext-diff", "-U0", "-M", "--diff-filter=AMRC"]
        args += [parents[0], sha] if parents else ["4b825dc642cb6eb9a060e54bf8d69288fbee4904", sha]  # empty tree
        path, newno = None, 0
        for raw in git(*args, text=False).split(b"\n"):
            text = raw.decode("utf-8", errors="replace")
            if text.startswith("+++ "):
                path = text[6:] if text.startswith("+++ b/") else None
                if path and not sc.skipped(path):
                    sc.line(f"commit {sha[:12]} adds {path} (path)", path)
            elif text.startswith("@@"):
                m = HUNK.match(text)
                newno = int(m.group(1)) if m else 0
            elif text.startswith("+") and path:
                sc.line(f"{path}:{newno} (commit {sha[:12]})", text[1:])
                newno += 1
            elif text.startswith("Binary files"):
                continue
    return len(shas)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--range", help="commit range A..B: added lines, paths, messages and identities")
    ap.add_argument("--rev", help="scan the tree of this commit instead of the working tree")
    ap.add_argument("--no-tree", action="store_true", help="skip the tree scan (with --range)")
    ap.add_argument("--allow", default=ALLOW_FILE, help="allow-list file (default tools/privacy_allow.txt)")
    ap.add_argument("--list-rules", action="store_true")
    a = ap.parse_args()
    if a.list_rules:
        for rule, rx in RULES:
            print(f"{rule:18} {rx.pattern}")
        return 0
    os.chdir(git("rev-parse", "--show-toplevel").strip())
    sc = Scanner(*load_allow(a.allow))
    parts = []
    if not a.no_tree:
        parts.append(f"{scan_tree(sc, a.rev)} files of {a.rev or 'the working tree'}")
    if a.range:
        parts.append(f"{scan_range(sc, a.range)} commits in {a.range}")
    if not parts:
        print("privacy_scan: nothing to scan (--no-tree without --range)", file=sys.stderr)
        return 2
    for h in sc.hits:
        print(h)
    print(f"privacy_scan: {len(sc.hits)} finding(s) in {' and '.join(parts)}", file=sys.stderr)
    return 1 if sc.hits else 0


if __name__ == "__main__":
    sys.exit(main())
