#!/usr/bin/env python3
"""nc_port.py: regenerate the Spark (CUDA) NemoChonk tools from the Mac lane's sources, so the two stay in sync
(lane nc-spark, 18 Dec 2026). Run from backends/: python3 cuda/engine/tools/nc_port.py

  metal/tools/nc_test.mm   -> cuda/engine/tools/nc_check.cpp  (logits | gen | spec | bench | benchb; host C++20, g++)
  metal/tools/nc_server.mm -> cuda/engine/tools/nc_server.cpp (srv::serve from metal/src/core over src/nc_model.h)

  --check: write nothing; exit 1 when a committed file differs from what the Mac sources generate (CI: checks.yml)

Only the Metal plumbing changes: device setup, Metal-only experiments (NC_HEAT spinner, PROF_KERNELS, moecheck),
BufRef -> const bf16*, memory reporting. The request loop, MTP rounds, snapshots and test modes are the Mac's text. The
script stops with an error when it meets Metal code it does not know, so a Mac change cannot slip through silently."""
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BK = os.path.normpath(os.path.join(HERE, "..", "..", ".."))
MEM = ("static double gpu_used_gib() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return (t - f) / 1073741824.0; }\n"
       "static double gpu_total_gib() { size_t f = 0, t = 0; cudaMemGetInfo(&f, &t); return t / 1073741824.0; }\n")


def cut_block(s, start_marker, opener="{"):
    """Remove from the line holding start_marker to the end of the brace block that line opens."""
    i = s.find(start_marker)
    if i < 0:
        return s
    ls = s.rfind("\n", 0, i) + 1
    j = s.index(opener, i)
    depth = 0
    k = j
    while True:
        c = s[k]
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                break
        k += 1
    e = s.index("\n", k) + 1
    return s[:ls] + s[e:]


def cut_comment_then_block(s, comment_marker, block_marker):
    """Remove the comment paragraph starting at comment_marker (consecutive // lines) and the block opened by the next
    line holding block_marker."""
    i = s.find(comment_marker)
    if i < 0:
        return s
    ls = s.rfind("\n", 0, i) + 1
    e = ls
    while s[e:].lstrip(" ").startswith("//"):
        e = s.index("\n", e) + 1
    s = s[:ls] + s[e:]
    return cut_block(s, block_marker) if block_marker in s[ls:] else s


def common(s):
    s = s.replace('knob::init(argc, argv, "nc_test")', 'knob::init(argc, argv, "nc_check")')  # the registry: kept
    s = s.replace("BufRef ", "const bf16* ")
    s = re.sub(r"g\.dev\.currentAllocatedSize / 1073741824\.0,\s*g\.dev\.recommendedMaxWorkingSetSize / 1073741824\.0",
               "gpu_used_gib(), gpu_total_gib()", s)
    s = s.replace("g.dev.currentAllocatedSize / 1073741824.0", "gpu_used_gib()")
    s = s.replace("%.1f GiB allocated (budget %.1f)", "%.1f GiB device memory in use (of %.1f; unified)")
    s = s.replace("GPU allocated %.1f GiB", "device memory in use %.1f GiB")
    s = s.replace("nc::Model m(g, ", "nc::Model m(")
    s = s.replace("static double now()", MEM + "static double now()", 1)
    # Metal-only experiments
    for marker in ("if (heat > 0) {", "if (knob::present(KN::NC_HEAT)) {", 'if (getenv("NC_HEAT")) {'):
        if marker in s:
            s = cut_comment_then_block(s, "// NC_HEAT=n", marker)
            break
    s = re.sub(r"\n\s*const int heat = [^\n]*", "", s)
    s = re.sub(r"\n\s*std::atomic<double> heat_last\{0\.0\};[^\n]*", "", s)
    s = re.sub(r"\n\s*heat_last\.store\(now\(\)\);", "", s)
    s = re.sub(r"\n\s*if \(Enc::prof\) Enc::prof->clear\(\);[^\n]*", "", s)
    s = re.sub(r"\n\s*if \(Enc::prof && [^)]*\) Enc::prof->clear\(\);[^\n]*", "", s)  # pfprof's last-rep clear (pf082m)
    while "if (Enc::prof) {" in s:
        s = cut_block(s, "if (Enc::prof) {")
    s = cut_block(s, 'if (cmd == "moecheck") {')
    return s


def check(s, name):
    bad = [w for w in ("@autoreleasepool", "NSString", "Gpu ", "json::", "BufRef", "g.dev", "id<MTL", "Enc ", "Enc::",
                       "heat", "MTLSize", "NSProcessInfo") if w in s]
    if bad:
        sys.exit(f"nc_port: {name}: Metal code left over: {bad}")


CHECK = "--check" in sys.argv[1:]
STALE = []


def emit(rel, text):
    """Write a generated file, or under --check compare it with the committed one."""
    path = os.path.join(BK, rel)
    if CHECK:
        with open(path) as f:
            if f.read() != text:
                STALE.append(rel)
        return
    with open(path, "w") as f:
        f.write(text)


def port_test():
    src = open(os.path.join(BK, "metal/tools/nc_test.mm")).read()
    body = src[src.index("static double now()"):]
    body = common(body)
    body = body.replace("nc_test logits|gen|bench", "nc_check logits|gen|spec|bench")
    # BENCH_TOKS=<file> (Spark only; lane pf082s, 22 Dec; IDEAS #104): bench prefills real text instead of synthetic ids
    bt_at = "    for (int i = 0; i < L; i++) toks[i] = 1000 + (i * 7919) % 100000;\n"
    bi = body.find(bt_at, body.index('if (cmd == "bench")'))
    if bi < 0:
        sys.exit("nc_port: nc_test.mm: bench's synthetic prompt not found (BENCH_TOKS)")
    bi += len(bt_at)
    body = body[:bi] + (
        "    // BENCH_TOKS=<file> (lane pf082s, 22 Dec; IDEAS #104): the prompt is the first L ids of the file's longest line (real\n"
        "    // text: routing and the indexer's key selection depend on it), not the synthetic ids above. Empty = synthetic.\n"
        "    if (const char* bt = getenv(\"BENCH_TOKS\"); bt && *bt) {\n"
        "      std::ifstream f(bt);\n"
        "      std::string line, best;\n"
        "      while (std::getline(f, line)) if (line.size() > best.size()) best = line;\n"
        "      std::istringstream is(best);\n"
        "      std::vector<int> real;\n"
        "      for (int v; is >> v;) real.push_back(v);\n"
        "      if ((int)real.size() < L) { fprintf(stderr, \"BENCH_TOKS: %zu ids < %d\\n\", real.size(), L); return 1; }\n"
        "      std::copy(real.begin(), real.begin() + L, toks.begin());\n"
        "    }\n") + body[bi:]
    old = re.search(r"  const json::Value params = json::parse\(ps\.str\(\)\);\n  NSString\* exe = [^\n]*\n  std::string bdir = [^\n]*\n  Gpu g\([^\n]*\n", body)
    if not old:
        sys.exit("nc_port: nc_test.mm: device setup not found")
    body = body.replace(old.group(0), "  const std::string ptxt = ps.str();\n  const JVal params = JParse(ptxt).parse();\n")
    hdr = ("// nc_check: GENERATED by tools/nc_port.py from the Mac lane's backends/metal/tools/nc_test.mm (lane nc-spark): the same\n"
           "// modes, arguments and files on the Spark (CUDA). Edit nc_test.mm (or nc_port.py), not this file.\n"
           "#include <algorithm>\n#include <chrono>\n#include <cstdio>\n#include <cstring>\n#include <fstream>\n#include <sstream>\n"
           "#include <string>\n#include <vector>\n#include \"../../../metal/src/core/config.h\"\n#include \"../src/nc_model.h\"\n\n")
    check(body, "nc_check")
    emit("cuda/engine/tools/nc_check.cpp", hdr + body)  # host C++20 (the knob registry): g++


def port_server():
    s = open(os.path.join(BK, "metal/tools/nc_server.mm")).read()
    rep = [('#include <mach/mach.h>\n', ''),
           ('#include "../src/core/logits_proc.h"', '#include "../../../metal/src/core/config.h"\n#include "../../../metal/src/core/logits_proc.h"'),
           ('#include "../src/core/sampling.h"', '#include "../../../metal/src/core/sampling.h"'),
           ('#include "../src/core/srv_proto.h"', '#include "../../../metal/src/core/srv_proto.h"'),
           ('#include "../src/core/server_loop.h"', '#include "../../../metal/src/core/server_loop.h"'),
           ('#include "../src/models/nemochonk/model.h"', '#include "../src/nc_model.h"'),
           ('    const json::Value params = json::parse(ps.str());', '    const std::string ptxt = ps.str();\n    const JVal params = JParse(ptxt).parse();'),
           ('e.iter = [&](const std::function<void()>& body) { @autoreleasepool { body(); } };', 'e.iter = [&](const std::function<void()>& body) { body(); };'),
           # NC_PF_IDLE auto (pf082m): the machine's memory from sysconf (a Spark: 128 GB -> 2048; run_nc.sh sets 4096)
           ('[NSProcessInfo processInfo].physicalMemory', '(unsigned long long)sysconf(_SC_PHYS_PAGES) * (unsigned long long)sysconf(_SC_PAGE_SIZE)')]
    for a, b in rep:
        if a not in s:
            sys.exit(f"nc_port: nc_server.mm: not found: {a[:70]}")
        s = s.replace(a, b)
    i = s.index("  @autoreleasepool {\n    NSString* exe")
    j = s.index("\n", s.index("Gpu g(", i))
    s = s[:i] + "  {\n" + s[j + 1:]
    s = common(s)
    hdr = ("// nc_server: GENERATED by tools/nc_port.py from the Mac lane's backends/metal/tools/nc_server.mm (lane nc-spark): the\n"
           "// same request loop (srv::serve from backends/metal/src/core) over src/nc_model.h on the Spark. Edit nc_server.mm.\n")
    check(s, "nc_server")
    emit("cuda/engine/tools/nc_server.cpp", hdr + s)


if __name__ == "__main__":
    port_test()
    port_server()
    if CHECK:
        if STALE:
            sys.exit(f"nc_port: stale (run python3 cuda/engine/tools/nc_port.py from backends/ and commit): {' '.join(STALE)}")
        print("nc_port: nc_check.cpp and nc_server.cpp match the Mac sources")
    else:
        print("nc_port: nc_check.cpp and nc_server.cpp regenerated")
