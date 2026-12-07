#!/usr/bin/env python3
"""Reference logits for Qwen3.6-35B-A3B (unsloth/Qwen3.6-35B-A3B-NVFP4, compressed-tensors mixed) with the stock
transformers qwen3_5_moe decoder layers, layer by layer over whole sequences (no cache; bounded memory): each layer is
built on the meta device, filled with weights dequantized to bf16 (FP8 per channel q*s; NVFP4 q*s_blk/G_w), run over
every sequence, then freed. Activations bf16 as in transformers (the engine's `exact` preset computes the same).

Runs in the vLLM image, e.g. on a DGX Spark, from spark/:
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface -v $PWD:/w \
     --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/q36ref.py --toks /w/tmp/q36_long.txt --out /w/tmp/q36_ref.npz
Output npz: logits_<i> [T or --keep, vocab] fp32 (tools/compare.py reads it).
"""
import argparse, json, os, sys, time
import torch, torch.nn.functional as F
from safetensors import safe_open

SNAP = os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-NVFP4/snapshots/"
                          "739af1e7aac320af1682ed1e0cce369af4c5265d")
FP4_LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


class Store:
    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.map = {k: os.path.join(d, v) for k, v in idx.items()}
        self.h = {}

    def has(self, k):
        return k in self.map

    def get(self, k, dev="cuda"):
        f = self.map[k]
        if f not in self.h:
            self.h[f] = safe_open(f, "pt", device="cpu")
        return self.h[f].get_tensor(k).to(dev)


def deq(st, name, dev="cuda"):
    """bf16 weight of linear `name` (NVFP4, FP8 per channel or bf16 as stored)."""
    if st.has(name + ".weight_packed"):
        p = st.get(name + ".weight_packed", dev)
        lut = FP4_LUT.to(dev)
        q = torch.stack([lut[(p & 0xF).long()], lut[(p >> 4).long()]], -1).flatten(-2)
        s = st.get(name + ".weight_scale", dev).float()
        g = st.get(name + ".weight_global_scale", dev).float()
        return (q.reshape(q.shape[0], -1, 16) * s[:, :, None] / g).reshape(q.shape).to(torch.bfloat16)
    w = st.get(name + ".weight", dev)
    if w.dtype == torch.float8_e4m3fn:
        return (w.float() * st.get(name + ".weight_scale", dev).float()).to(torch.bfloat16)
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--toks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--snap", default=SNAP)
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0)
    a = ap.parse_args()
    import numpy as np
    from transformers.models.qwen3_5_moe import modeling_qwen3_5_moe as M
    from transformers.models.qwen3_5_moe.configuration_qwen3_5_moe import Qwen3_5MoeTextConfig
    torch.set_grad_enabled(False)
    st = Store(a.snap)
    tc = json.load(open(os.path.join(a.snap, "config.json")))["text_config"]
    cfg = Qwen3_5MoeTextConfig(**tc)
    cfg._attn_implementation = "eager"
    L = a.layers or cfg.num_hidden_layers
    seqs = [list(map(int, l.split())) for l in open(a.toks) if l.strip()]
    P = "model.language_model."
    emb = st.get(P + "embed_tokens.weight")
    hs = [emb[torch.tensor(s, device="cuda")][None] for s in seqs]
    del emb
    rot = M.Qwen3_5MoeTextRotaryEmbedding(cfg).cuda()
    pes, masks = [], []
    for s in seqs:
        T = len(s)
        pos = torch.arange(T, device="cuda").view(1, 1, T).expand(3, 1, T)
        pes.append(rot(hs[0], pos))
        m = torch.full((T, T), torch.finfo(torch.bfloat16).min, device="cuda", dtype=torch.bfloat16).triu(1)
        masks.append(m[None, None])
    E, I, H = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
    t0 = time.time()
    for li in range(L):
        with torch.device("meta"):
            layer = M.Qwen3_5MoeDecoderLayer(cfg, li)
        pre = f"{P}layers.{li}."
        sd = {}
        for k, _ in list(layer.named_parameters()) + list(layer.named_buffers()):
            if k.startswith("mlp.experts."):
                continue
            mod = k.rsplit(".", 1)[0]
            if k.endswith(".weight") and (st.has(pre + mod + ".weight_packed") or st.has(pre + mod + ".weight_scale")):
                sd[k] = deq(st, pre + mod)
            else:
                sd[k] = st.get(pre + k)
        gu = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device="cuda")
        dn = torch.empty(E, H, I, dtype=torch.bfloat16, device="cuda")
        for e in range(E):
            ep = f"{pre}mlp.experts.{e}."
            gu[e, :I] = deq(st, ep + "gate_proj")
            gu[e, I:] = deq(st, ep + "up_proj")
            dn[e] = deq(st, ep + "down_proj")
        sd["mlp.experts.gate_up_proj"] = gu
        sd["mlp.experts.down_proj"] = dn
        layer.load_state_dict(sd, strict=True, assign=True)
        layer.cuda()
        for i in range(len(seqs)):
            hs[i] = layer(hs[i], position_embeddings=pes[i],
                          attention_mask=masks[i] if layer.block_type == "full_attention" else None)
        del layer, sd, gu, dn
        torch.cuda.empty_cache()
        print(f"layer {li} done {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB",
              flush=True)
    with torch.device("meta"):
        norm = M.Qwen3_5MoeRMSNorm(H, eps=cfg.rms_norm_eps)
    norm.load_state_dict({"weight": st.get(P + "norm.weight")}, assign=True)
    lm = deq(st, "lm_head")
    out = {}
    for i, s in enumerate(seqs):
        lg = F.linear(norm(hs[i][0]), lm).float()
        if a.keep:
            lg = lg[-a.keep:]
        out[f"logits_{i}"] = lg.cpu().numpy()
        print(f"seq {i}: T={len(s)} top1(last)={int(lg[-1].argmax())}", flush=True)
    np.savez(a.out, **out)
    print("saved", a.out)


if __name__ == "__main__":
    main()
