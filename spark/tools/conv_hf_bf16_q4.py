#!/usr/bin/env python3
"""conv_hf_bf16_q4.py SRC OUT [--procs N]: Qwen's bf16 original (Qwen/Qwen4-35B-A3B) converted once into the layout of its
official FP8 release (Qwen/Qwen4-35B-A3B-FP8), which MODEL=q4 loads unchanged (2026-12-04).

  routed experts (target layers and the MTP layer; stacked experts.gate_up_proj [E, 2I, H] / experts.down_proj [E, H, I]):
      per expert, e4m3 with fp32 128x128 block scales (weight = q * weight_scale_inv), as Qwen's FP8 release stores them
  n-gram table (128 bf16 shards): e4m3 with one global bf16 scale (ngram_embedding.weight_scale), as the FP8 release
  everything else (dense linears, norms, hyper-connections, vision tower, MTP dense): copied unchanged (bf16)
  non-weight files (config, generation config, tokenizer-compat/, processor configs): copied
Needs torch + safetensors (the vLLM image). Python code shipped with the checkpoint is copied, never run."""
import argparse, json, os, re, shutil, time
from concurrent.futures import ProcessPoolExecutor
import multiprocessing as mp


def fp8_blocks(x):  # [E, N, K] (torch, any float) -> (e4m3 [E, N, K], fp32 scale_inv [E, N/128, K/128])
    import torch
    x = x.float()
    E, N, K = x.shape
    b = x.view(E, N // 128, 128, K // 128, 128)
    s = b.abs().amax(dim=(2, 4)).clamp(min=1e-12) / 448.0
    q = (b / s[:, :, None, :, None]).clamp(-448, 448).to(torch.float8_e4m3fn).view(E, N, K)
    return q, s


def conv_file(args):
    src, fn, out, scale = args
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    T = {}
    with safe_open(os.path.join(src, fn), "pt") as f:
        for k in f.keys():
            x = f.get_tensor(k)
            m = re.match(r"^(.*\.mlp\.experts\.)(gate_up_proj|down_proj)$", k)
            if m:
                pre = m.group(1)
                if m.group(2) == "gate_up_proj":
                    I = x.shape[1] // 2
                    parts = (("gate_proj", x[:, :I]), ("up_proj", x[:, I:]))
                else:
                    parts = (("down_proj", x),)
                for name, w in parts:
                    q, s = fp8_blocks(w.contiguous())
                    for e in range(q.shape[0]):
                        T[f"{pre}{e}.{name}.weight"] = q[e].clone()
                        T[f"{pre}{e}.{name}.weight_scale_inv"] = s[e].clone()
            elif ".ngram_embedding.shard_" in k:
                T[k] = (x.float() / scale).clamp(-448, 448).to(torch.float8_e4m3fn)
            else:
                T[k] = x
    save_file(T, os.path.join(out, fn), metadata={"format": "pt"})
    return {k: fn for k in T}


def ple_amax(args):
    src, fn = args
    from safetensors import safe_open
    a = 0.0
    with safe_open(os.path.join(src, fn), "pt") as f:
        for k in f.keys():
            if ".ngram_embedding.shard_" in k:
                a = max(a, float(f.get_tensor(k).float().abs().max()))
    return a


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src"); ap.add_argument("out")
    ap.add_argument("--procs", type=int, default=6)
    a = ap.parse_args()
    t0 = time.time()
    idx = json.load(open(os.path.join(a.src, "model.safetensors.index.json")))
    wm = idx["weight_map"]
    if not any(k.endswith("mlp.experts.gate_up_proj") for k in wm):
        raise SystemExit(f"{a.src}: no stacked bf16 experts: not Qwen's bf16 Qwen4 release")
    files = sorted(set(wm.values()))
    os.makedirs(a.out, exist_ok=True)
    ctx = mp.get_context("spawn")
    ple_files = sorted({f for k, f in wm.items() if ".ngram_embedding.shard_" in k})
    with ProcessPoolExecutor(a.procs, mp_context=ctx) as ex:
        amax = max(ex.map(ple_amax, [(a.src, f) for f in ple_files]))
    import torch
    scale_t = torch.tensor([amax / 448.0], dtype=torch.bfloat16)
    scale = float(scale_t.float()[0])  # quantise against the scale as stored
    new = {}
    with ProcessPoolExecutor(a.procs, mp_context=ctx) as ex:
        for i, d in enumerate(ex.map(conv_file, [(a.src, f, a.out, scale) for f in files])):
            new.update(d)
            print(f"  {i + 1}/{len(files)} files ({time.time() - t0:.0f} s)", flush=True)
    from safetensors.torch import save_file
    pe = next(k for k in wm if ".ngram_embedding.shard_" in k).split("ngram_embedding.")[0]
    save_file({pe + "ngram_embedding.weight_scale": scale_t}, os.path.join(a.out, "model-ple-scale.safetensors"))
    new[pe + "ngram_embedding.weight_scale"] = "model-ple-scale.safetensors"
    json.dump({"metadata": {"source": os.path.basename(os.path.abspath(a.src)), "converter": "conv_hf_bf16_q4.py"},
               "weight_map": new}, open(os.path.join(a.out, "model.safetensors.index.json"), "w"), indent=1)
    for f in os.listdir(a.src):  # non-weight files (code is copied, never run)
        p = os.path.join(a.src, f)
        if f.endswith(".safetensors") or f == "model.safetensors.index.json":
            continue
        if os.path.isdir(p):
            shutil.copytree(p, os.path.join(a.out, f), dirs_exist_ok=True)
        else:
            shutil.copy(p, os.path.join(a.out, f))
    evict([a.src, a.out])
    print(f"converted {len(new)} tensors in {time.time() - t0:.0f} s -> {a.out} (n-gram scale {scale:.6g})", flush=True)


def evict(paths):  # GB10 unified memory: CUDA counts page cache as used, so drop what a conversion read and wrote
    for p in paths:
        for root, _, files in (os.walk(p) if os.path.isdir(p) else [(os.path.dirname(p), None, [os.path.basename(p)])]):
            for f in files:
                try:
                    fd = os.open(os.path.join(root, f), os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED); os.close(fd)
                except OSError:
                    pass


if __name__ == "__main__":
    main()
