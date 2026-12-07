#!/usr/bin/env python3
"""src/formats/gguf.h vs gguf-py (llama.cpp's reference dequantisers, MIT): for every ggml type in a GGUF file, up to
--per-type tensors, the first rows dequantised by build/gguf_test must equal gguf.quants.dequantize() float for float.

  gguf_test.py <file.gguf> --gguf-py <llama.cpp/gguf-py> [--build build] [--per-type 3] [--elems 4000000]
Exit 1 on any difference. Also checks the tensor list (names, types, shapes) against gguf-py's reader.
"""
import argparse, os, subprocess, sys, tempfile
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("file")
    ap.add_argument("--gguf-py", required=True)
    ap.add_argument("--build", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    ap.add_argument("--per-type", type=int, default=3)
    ap.add_argument("--elems", type=int, default=4_000_000)
    a = ap.parse_args()
    sys.path.insert(0, a.gguf_py)
    from gguf import GGUFReader
    from gguf.quants import dequantize
    r = GGUFReader(a.file)
    exe = os.path.join(a.build, "gguf_test")
    ours = {}
    for line in subprocess.run([exe, a.file, "list"], capture_output=True, text=True, check=True).stdout.splitlines():
        if line.startswith("gguf "):
            print(line)
            continue
        name, ty, shape, nbytes = line.split()
        ours[name] = (ty, [int(x) for x in shape.strip("[]").split(",")])
    bad = 0
    for t in r.tensors:
        o = ours.get(t.name)
        want = (t.tensor_type.name, [int(x) for x in reversed(t.shape)])
        if o != want:
            print(f"FAIL list {t.name}: ours {o}, gguf-py {want}")
            bad += 1
    if len(ours) != len(r.tensors):
        print(f"FAIL list: {len(ours)} tensors, gguf-py {len(r.tensors)}")
        bad += 1
    seen = {}
    with tempfile.TemporaryDirectory() as d:
        for t in r.tensors:
            ty = t.tensor_type.name
            if seen.get(ty, 0) >= a.per_type:
                continue
            seen[ty] = seen.get(ty, 0) + 1
            K = int(t.shape[0])
            total_rows = int(np.prod([int(x) for x in t.shape[1:]])) if len(t.shape) > 1 else 1
            rows = max(1, min(total_rows, a.elems // K))
            raw = np.asarray(t.data)
            raw = raw.reshape(total_rows, -1)[:rows]
            ref = np.asarray(dequantize(raw, t.tensor_type), dtype=np.float32).reshape(-1)
            out = os.path.join(d, "o.f32")
            p = subprocess.run([exe, a.file, "dump", t.name, str(rows), out], capture_output=True, text=True)
            if p.returncode:
                print(f"FAIL {ty:7s} {t.name}: gguf_test rc {p.returncode}: {p.stderr.strip()[:200]}")
                bad += 1
                continue
            got = np.fromfile(out, dtype=np.float32)
            same = got.shape == ref.shape and np.array_equal(got.view(np.uint32), ref.view(np.uint32))
            ndiff = int((got.view(np.uint32) != ref.view(np.uint32)).sum()) if got.shape == ref.shape else -1
            maxd = float(np.max(np.abs(got - ref))) if got.shape == ref.shape else float("nan")
            print(f"{'ok  ' if same else 'FAIL'} {ty:7s} {t.name}: {rows} x {K}, {ndiff} values differ (max |d| {maxd:.3g})")
            bad += not same
    print(f"gguf_test: types {sorted(seen)}: {'FAIL' if bad else 'all bit-identical to gguf-py'}")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
