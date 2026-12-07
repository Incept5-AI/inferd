#!/usr/bin/env python3
"""Reference logits for Qwen3.8-27B (unsloth NVFP4 mixed checkpoint) using stock transformers.

Runs inside the vLLM image (torch + transformers + safetensors), e.g. on a DGX Spark, from spark/:
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface \
     -v $PWD:/w --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/ref.py \
     --toks /w/tmp/toks.txt --out /w/tmp/ref.npz [--emulate-act] [--dump-layers]

Weights are dequantized to bf16 (FP8 per-channel: q*s; NVFP4: q*s_blk/G_w). With --emulate-act the inputs of every
quantized Linear are quantized the way vLLM does it at runtime (FP8 per-token dynamic, NVFP4 per-16 block with the
static input global scale), so the engine's quantized arithmetic can be checked tightly.

toks.txt: one sequence per line, space-separated token ids. Output npz: logits_<i> [T, V] float32 per sequence
(only the last --keep positions if given), and with --dump-layers hidden_<i> [L+1, T, H] float32.
"""
import argparse, json, glob, os, sys, time
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open

FP4_LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def snap_dir(repo="unsloth/Qwen3.8-27B-NVFP4", rev=None):
    base = os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/")
    if rev:
        return base + rev
    ds = sorted(glob.glob(base + "*"), key=os.path.getmtime)
    return ds[-1]


def unpack_fp4(packed):  # uint8 [N, K/2] -> float32 [N, K], low nibble first
    lo = (packed & 0xF).long()
    hi = (packed >> 4).long()
    lut = FP4_LUT.to(packed.device)
    return torch.stack([lut[lo], lut[hi]], dim=-1).reshape(packed.shape[0], -1)


def fp4_round(x):  # round to nearest e2m1 value (ties to even-ish; matches cvt.rn for our purposes)
    grid = FP4_LUT[:8].to(x.device)
    a = x.abs().clamp(max=6.0)
    idx = (a.unsqueeze(-1) - grid).abs().argmin(-1)
    return grid[idx] * x.sign()


class QLinear(nn.Module):
    def __init__(self, w_bf16, kind, in_gs=None):
        super().__init__()
        self.weight = nn.Parameter(w_bf16, requires_grad=False)
        self.kind = kind  # 'fp8' | 'nvfp4' | 'bf16'
        self.in_gs = in_gs
        self.emulate = False

    def forward(self, x):
        if self.emulate and self.kind == "fp8":
            xf = x.float()
            s = xf.abs().amax(-1, keepdim=True).clamp(min=1e-12) / 448.0
            x = ((xf / s).to(torch.float8_e4m3fn).float() * s).to(x.dtype)
        elif self.emulate and self.kind == "nvfp4":
            xf = x.float()
            sh = xf.shape
            xb = xf.reshape(*sh[:-1], -1, 16)
            amax = xb.abs().amax(-1, keepdim=True)
            sblk = (amax / 6.0 * self.in_gs).to(torch.float8_e4m3fn).float()
            q = fp4_round(torch.where(sblk > 0, xb * self.in_gs / sblk, torch.zeros_like(xb)))
            x = (q * sblk / self.in_gs).reshape(sh).to(x.dtype)
        return F.linear(x, self.weight)


def load(model, sd_dir, dev):
    files = sorted(glob.glob(sd_dir + "/model.safetensors"))
    handles = [safe_open(f, "pt", device="cpu") for f in files]
    keys = {}
    for h in handles:
        for k in h.keys():
            keys[k] = h
    get = lambda k: keys[k].get_tensor(k)
    pre = "model.language_model."
    stats = {}
    for name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        ck = (pre + name[len("model."):]) if name.startswith("model.") else name
        if ck + ".weight_packed" in keys:
            q = unpack_fp4(get(ck + ".weight_packed").to(dev))
            s = get(ck + ".weight_scale").to(dev).float()
            gw = get(ck + ".weight_global_scale").float().item()
            gi = get(ck + ".input_global_scale").float().item()
            w = (q.reshape(q.shape[0], -1, 16) * s.unsqueeze(-1) / gw).reshape(q.shape)
            kind, in_gs = "nvfp4", gi
            stats.setdefault("gs", {})[name] = (gw, gi)
        elif keys.get(ck + ".weight") and get(ck + ".weight").dtype == torch.float8_e4m3fn:
            w = get(ck + ".weight").to(dev).float() * get(ck + ".weight_scale").to(dev).float()
            kind, in_gs = "fp8", None
        else:
            w = get(ck + ".weight").to(dev).float()
            kind, in_gs = "bf16", None
        parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
        setattr(parent, name.rsplit(".", 1)[-1], QLinear(w.to(torch.bfloat16), kind, in_gs))
        stats[kind] = stats.get(kind, 0) + 1
    sd = model.state_dict()
    for k in sd:
        if k.endswith(".weight") and isinstance(model.get_submodule(k.rsplit(".", 1)[0]), QLinear):
            continue
        ck = (pre + k[len("model."):]) if k.startswith("model.") else k
        t = get(ck)
        with torch.no_grad():
            sd[k].copy_(t.to(sd[k].dtype))
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", default=None)
    ap.add_argument("--emulate-act", action="store_true")
    ap.add_argument("--dump-layers", action="store_true")
    ap.add_argument("--keep", type=int, default=0, help="keep logits for the last K positions only")
    ap.add_argument("--layers", type=int, default=0, help="truncate to the first L layers (debug)")
    a = ap.parse_args()
    from transformers import AutoConfig
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ForCausalLM
    sd_dir = a.snap or snap_dir()
    cfg = AutoConfig.from_pretrained(sd_dir).text_config
    if a.layers:
        cfg.num_hidden_layers = a.layers
        cfg.layer_types = cfg.layer_types[: a.layers]
    cfg._attn_implementation = "sdpa"
    dev = "cuda"
    torch.set_default_dtype(torch.bfloat16)
    t0 = time.time()
    with torch.device("meta"):
        model = Qwen3_5ForCausalLM(cfg)
    model = model.to_empty(device=dev)
    # rotary inv_freq buffers are non-persistent: recompute after to_empty
    for m in model.modules():
        if hasattr(m, "inv_freq") and hasattr(m, "compute_default_rope_parameters"):
            inv, _ = m.compute_default_rope_parameters(cfg)
            m.inv_freq = inv.to(dev)
            m.original_inv_freq = inv.to(dev)
    stats = load(model, sd_dir, dev)
    model.eval()
    for m in model.modules():
        if isinstance(m, QLinear):
            m.emulate = a.emulate_act
    print(f"loaded in {time.time()-t0:.0f}s", {k: v for k, v in stats.items() if k != 'gs'}, file=sys.stderr)
    gs = stats.get("gs", {})
    for n in list(gs)[:6]:
        print("global scales", n, gs[n], file=sys.stderr)
    out = {}
    seqs = [list(map(int, l.split())) for l in open(a.toks) if l.strip()]
    for i, s in enumerate(seqs):
        ids = torch.tensor([s], device=dev)
        with torch.no_grad():
            r = model(input_ids=ids, output_hidden_states=a.dump_layers, use_cache=False)
        lg = r.logits[0].float()
        if a.keep:
            lg = lg[-a.keep:]
        out[f"logits_{i}"] = lg.cpu().numpy()
        if a.dump_layers:
            out[f"hidden_{i}"] = torch.stack([h[0].float() for h in r.hidden_states]).cpu().numpy()
        print(f"seq {i}: T={len(s)} top1(last)={int(lg[-1].argmax())}", file=sys.stderr)
    import numpy as np
    np.savez(a.out, **out)


if __name__ == "__main__":
    main()
