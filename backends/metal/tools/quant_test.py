#!/usr/bin/env python3
"""Drive build/quant_test: src/formats/affine.h vs mx.quantize on the GPU (the rule mlx_lm convert uses).

  quant_test.py [--build build] [--ckpt DIR --tensors N]   # synthetic cases, plus N real bf16 linears from DIR
Cases: bits 2/3/4/5/6/8 x group 32/64/128 on normal, all-negative, all-positive, constant, zero, tiny / huge
magnitude, outlier and half-way groups; real tensors from a bf16 checkpoint when given. Needs mlx (~/.venvs/inferd).
"""
import argparse, json, os, struct, subprocess, sys, tempfile
import numpy as np
import mlx.core as mx


def write(d, name, w, bits, gs, cases):
    a = mx.array(w).astype(mx.bfloat16) if not isinstance(w, mx.array) else w
    q, s, b = mx.quantize(a, group_size=gs, bits=bits)
    mx.eval(q, s, b)
    raw = lambda x: np.array(x.view(mx.uint16) if x.dtype == mx.bfloat16 else x).tobytes()
    open(f"{d}/{name}.w.bin", "wb").write(raw(a))
    open(f"{d}/{name}.q.bin", "wb").write(np.array(q).tobytes())
    open(f"{d}/{name}.s.bin", "wb").write(raw(s))
    open(f"{d}/{name}.b.bin", "wb").write(raw(b))
    cases.append(f"{name} {a.shape[0]} {a.shape[1]} {bits} {gs}")


def synthetic(d, cases):
    rng = np.random.default_rng(1234)
    R, K = 64, 512
    gens = {
        "normal": lambda: rng.standard_normal((R, K)) * 0.02,
        "neg": lambda: -np.abs(rng.standard_normal((R, K))) * 0.05 - 1e-3,
        "pos": lambda: np.abs(rng.standard_normal((R, K))) * 0.05 + 1e-3,
        "const": lambda: np.full((R, K), 0.375),
        "zero": lambda: np.zeros((R, K)),
        "tiny": lambda: rng.standard_normal((R, K)) * 1e-9,
        "huge": lambda: rng.standard_normal((R, K)) * 1e4,
        "outlier": lambda: np.where(rng.random((R, K)) < 0.01, 3.0, 1.0) * rng.standard_normal((R, K)) * 0.02,
        "grid": lambda: np.round(rng.standard_normal((R, K)) * 8) / 16,  # many values on bin edges
        "mixed": lambda: np.concatenate([rng.standard_normal((R, K // 2)) * 0.02, -np.abs(rng.standard_normal((R, K // 2)))], 1),
    }
    for gname, gen in gens.items():
        w = gen().astype(np.float32)
        for bits in (2, 3, 4, 5, 6, 8):
            for gs in (32, 64, 128):
                write(d, f"{gname}_b{bits}_g{gs}", w, bits, gs, cases)


def real(d, cases, ckpt, n):
    from safetensors import safe_open
    idx = json.load(open(f"{ckpt}/model.safetensors.index.json"))["weight_map"]
    names = [k for k in sorted(idx) if k.endswith("proj.weight") and "visual" not in k and "vision" not in k][:: max(1, len(idx) // (4 * n))][:n]
    for k in names:
        with safe_open(f"{ckpt}/{idx[k]}", "mlx") as f:
            w = f.get_tensor(k)
        if w.ndim != 2 or w.dtype != mx.bfloat16:
            continue
        w = w[: min(w.shape[0], 1024)]  # first rows: enough groups, bounded time
        for bits, gs in ((4, 64), (8, 64), (4, 32), (8, 32)):
            write(d, f"real_{k.replace('.', '_')[-40:]}_b{bits}_g{gs}", w, bits, gs, cases)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--build", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build"))
    ap.add_argument("--ckpt")
    ap.add_argument("--tensors", type=int, default=6)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory() as d:
        cases = []
        synthetic(d, cases)
        if a.ckpt:
            real(d, cases, a.ckpt, a.tensors)
        open(f"{d}/cases.txt", "w").write("\n".join(cases) + "\n")
        sys.exit(subprocess.call([os.path.join(a.build, "quant_test"), d]))


if __name__ == "__main__":
    main()
