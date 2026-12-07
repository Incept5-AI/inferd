"""ref_dump.py MODEL TOKS OUT_DIR MODE [CHUNK] [P]

Reference logits for the quality baseline (2026-11-20), teacher-forced, every position of the tail window [P, T).
  MODE r1: mlx_lm (or mlx-vlm's language model) as shipped: bf16 activations on the checkpoint's quantized weights.
  MODE r0: the oracle. Every quantized linear / embedding / switch (MoE) linear is dequantized to fp32 (scales and
           biases promoted to fp32 first, so w = s*q + b is exact), every other parameter cast to fp32, so activations,
           accumulation, softmax, router and recurrent state run in fp32. Run it with MLX_ENABLE_TF32=0 (the caller
           sets it) or M5's NAX runs fp32 matmuls as TF32.
  CHUNK: prefill chunk (default: the whole sequence in one call). Chunks go through mlx_lm's prompt cache.
Writes OUT_DIR/s<b>.f32: float32 logits [T - P, vocab], row j = position P + j. QD_SEQS="0,3" restricts sequences.
"""
import os, sys, time
import numpy as np
import mlx.core as mx
import mlx.nn as nn

model_dir, toks_path, out, mode = sys.argv[1:5]
chunk = int(sys.argv[5]) if len(sys.argv) > 5 and sys.argv[5] != "0" else 0
P = int(sys.argv[6]) if len(sys.argv) > 6 else 2048
os.makedirs(out, exist_ok=True)
lines = open(toks_path).read().split("\n")
B, T = map(int, lines[0].split())
seqs = [list(map(int, l.split())) for l in lines[1:1 + B]]
only = [int(s) for s in os.environ["QD_SEQS"].split(",")] if os.environ.get("QD_SEQS") else list(range(B))
t0 = time.time()

vlm = False
try:
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    model, _tok = load(model_dir)
    lm = model
except Exception as ex:  # architectures only mlx-vlm has (Flash-Next)
    print("mlx_lm load failed, trying mlx-vlm:", repr(ex)[:200])
    from mlx_vlm import load as vlm_load
    _m, _proc = vlm_load(model_dir)
    lm = _m.language_model
    vlm = True
    from mlx_lm.models.cache import make_prompt_cache
print(f"loaded in {time.time() - t0:.1f} s ({'mlx-vlm' if vlm else 'mlx_lm'})", flush=True)


def deq(m):
    w = mx.dequantize(m.weight, m.scales.astype(mx.float32),
                      None if getattr(m, "biases", None) is None else m.biases.astype(mx.float32),
                      group_size=m.group_size, bits=m.bits, mode=getattr(m, "mode", "affine"))
    return w.astype(mx.float32)


def fp32_module(m):
    """An fp32 replacement for a quantized module, or None."""
    from mlx_lm.models import switch_layers as sl
    if isinstance(m, nn.QuantizedLinear):
        w = deq(m)
        has_b = "bias" in m
        new = nn.Linear(w.shape[1], w.shape[0], bias=has_b)
        new.weight = w
        if has_b:
            new.bias = m.bias.astype(mx.float32)
        return new
    if isinstance(m, nn.QuantizedEmbedding):
        w = deq(m)
        new = nn.Embedding(w.shape[0], w.shape[1])
        new.weight = w
        return new
    if isinstance(m, sl.QuantizedSwitchLinear):
        w = deq(m)  # [E, out, in]
        has_b = "bias" in m
        new = sl.SwitchLinear(w.shape[2], w.shape[1], w.shape[0], bias=has_b)
        new.weight = w
        if has_b:
            new.bias = m.bias.astype(mx.float32)
        return new
    return None


def to_fp32(mod, path=""):
    n = 0
    for k, v in list(mod.items()):
        if isinstance(v, nn.Module):
            r = fp32_module(v)
            if r is not None:
                mod[k] = r
                mx.eval(r.parameters())
                n += 1
            else:
                n += to_fp32(v, path + k + ".")
        elif isinstance(v, list):
            for i, x in enumerate(v):
                if isinstance(x, nn.Module):
                    r = fp32_module(x)
                    if r is not None:
                        v[i] = r
                        mx.eval(r.parameters())
                        n += 1
                    else:
                        n += to_fp32(x, f"{path}{k}.{i}.")
    return n


if mode == "r0":
    assert os.environ.get("MLX_ENABLE_TF32") == "0", "r0 needs MLX_ENABLE_TF32=0"
    n = to_fp32(lm)
    lm.set_dtype(mx.float32)
    mx.eval(lm.parameters())
    from mlx.utils import tree_flatten
    dts = {}
    for k, v in tree_flatten(lm.parameters()):
        dts[str(v.dtype)] = dts.get(str(v.dtype), 0) + v.size
    print(f"r0: {n} quantized modules dequantized; parameter dtypes {dts}; "
          f"active memory {mx.get_active_memory() / 2**30:.1f} GiB", flush=True)
else:
    print(f"r1: as loaded; TF32 env {os.environ.get('MLX_ENABLE_TF32', '(default)')}", flush=True)


def forward(ids):
    """Logits [T, V] float32 for positions P..T-1, prefilled in chunks."""
    x = mx.array([ids])
    c = chunk or len(ids)
    cache = make_prompt_cache(lm)
    outs = []
    for a in range(0, len(ids), c):
        o = lm(x[:, a:a + c], cache=cache)
        o = getattr(o, "logits", o)
        lo, hi = max(a, P), min(a + c, len(ids))
        if hi > lo:
            outs.append(o[0, lo - a:hi - a].astype(mx.float32))
        mx.eval(outs, [cc.state for cc in cache if hasattr(cc, "state")])
    return mx.concatenate(outs, axis=0)


for b in only:
    t1 = time.time()
    lg = forward(seqs[b])
    mx.eval(lg)
    a = np.array(lg)
    assert a.shape[0] == T - P and np.isfinite(a).all(), (a.shape, np.isfinite(a).all())
    a.tofile(f"{out}/s{b}.f32")
    print(f"seq {b}: {time.time() - t1:.1f} s  peak {mx.get_peak_memory() / 2**30:.1f} GiB", flush=True)
print(f"done in {time.time() - t0:.1f} s", flush=True)
