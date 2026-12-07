"""ref_inkling.py: fp32 (R0) / bf16 (R1-style) CPU reference for Inkling 2 Mini (inkling2_loop), 22 Nov 2026.

Runs transformers' own Inkling2Loop modules (transformers >= 5.24.0, in-library) on CPU. Its loader would
dequantize all 24 layers of NVFP4/MXFP8 experts at load (98 GB in fp32), so the experts are replaced by a lazy module
that dequantizes the experts a step uses, per call, from the original checkpoint. It uses exactly the arithmetic of
transformers' Inkling2LoopDequantizeExperts: NVFP4 = E2M1 code x float(E4M3 block scale) x (amax / denominator);
MXFP8 = float(E4M3) x 2^(s - 127). Every other tensor goes through transformers' own loader and key renames, from a
stripped copy of the checkpoint without the experts (written once next to OUT, `<model>/../inkling-noexperts`).

  python ref_inkling.py make MODEL TOKS B T                    # B sequences of T tokens (ref_logits.py's texts)
  python ref_inkling.py logits MODEL TOKS OUT.bin [ALL.bin S]  # per sequence the last row's fp32 logits [B, V]
                                                               # (ref_logits.py compare-bin layout); ALL.bin: every
                                                               # S-th position's logits [B, T/S, V] (teacher-forced)
  python ref_inkling.py gen MODEL "prompt" N                   # greedy chat transcript (sanity)
INK_DTYPE=float32 (default, R0) | bfloat16 (transformers' bf16 path: weights rounded to bf16 as its loader does).
INK_REF_BATCH=N: N sequences per forward call (default 1).
"""
import json, os, sys, time
import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file

DTYPE = getattr(torch, os.environ.get("INK_DTYPE", "float32"))
E2M1 = torch.tensor((0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0))
BYTE2 = torch.stack((E2M1[torch.arange(256) & 0xF], E2M1[torch.arange(256) >> 4]), dim=-1)  # [256, 2]


class ExpertStore:
    """The original checkpoint's expert tensors, read through safetensors' mmap; dequantized per expert on demand."""

    def __init__(self, path):
        self.f = safe_open(os.path.join(path, "model-00001-of-00001.safetensors"), framework="pt")
        self.cache = {}

    def get(self, layer, which, e):
        p = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
        w = self.f.get_slice(p)[e]
        s = self.f.get_slice(p + "_scale")[e].float()
        keys = self.f.keys()
        if p + "_amax" in keys:  # NVFP4
            amax = self.f.get_slice(p + "_amax")[e].float()
            den = self.f.get_tensor(p + "_outer_scale_denominator").float().reshape(())
            codes = w.to(torch.uint8).long()
            v = BYTE2[codes].view(*s.shape, 16) * s[..., None]
            v = v * (amax / den).reshape(())
        else:  # MXFP8
            v = w.float().view(*s.shape, 32) * torch.exp2(s - 127)[..., None]
        rows = w.shape[0]
        return v.reshape(rows, -1).to(DTYPE)


STORE = None


class LazyExperts(torch.nn.Module):
    """Inkling2LoopExperts.forward with weights from ExpertStore (w13 rows interleaved gate/up, as stored)."""

    def __init__(self, config):
        super().__init__()
        self.num_experts = config.n_routed_experts
        self.layer = -1
        # empty stand-ins: transformers' _init_weights matches this class by name and initialises these
        self.gate_up_proj = torch.nn.Parameter(torch.empty(0))
        self.down_proj = torch.nn.Parameter(torch.empty(0))
        from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopSoftcappedSwiGLU
        self.act_fn = Inkling2LoopSoftcappedSwiGLU(config)

    def forward(self, hidden_states, top_k_index, top_k_weights):
        final = torch.zeros_like(hidden_states, dtype=torch.float32)
        mask = F.one_hot(top_k_index, num_classes=self.num_experts + 1).permute(2, 1, 0)
        hit = torch.greater(mask.sum(dim=(-1, -2)), 0).nonzero()
        for e in hit:
            e = int(e[0])
            if e == self.num_experts:
                continue
            pos, tok = torch.where(mask[e])
            w13 = STORE.get(self.layer, "w13", e)
            gate_up = w13.view(-1, 2, w13.shape[-1]).transpose(0, 1).reshape(w13.shape)  # Interleave(dim=1)
            x = hidden_states[tok]
            gu = F.linear(x, gate_up)
            g, u = gu.chunk(2, dim=-1)
            h = self.act_fn(g, u)
            h = F.linear(h, STORE.get(self.layer, "w2", e))
            h = h * top_k_weights[tok, pos, None]
            final.index_add_(0, tok, h.to(final.dtype))
        return final.to(hidden_states.dtype)


def stripped(model):
    """The checkpoint without expert tensors (and without the vision tower), written once."""
    out = os.path.join(os.path.dirname(os.path.abspath(model)), "inkling-noexperts")
    if os.path.exists(os.path.join(out, "model.safetensors")):
        return out
    os.makedirs(out, exist_ok=True)
    keep = {}
    with safe_open(os.path.join(model, "model-00001-of-00001.safetensors"), framework="pt") as f:
        for k in f.keys():
            if k.startswith("model.llm.") and ".mlp.experts." not in k:
                keep[k] = f.get_tensor(k).contiguous()
    save_file(keep, os.path.join(out, "model.safetensors"), metadata={"format": "pt"})
    cfg = json.load(open(os.path.join(model, "config.json")))
    cfg.pop("quantization_config", None)
    json.dump(cfg, open(os.path.join(out, "config.json"), "w"), indent=1)
    return out


def load(model):
    global STORE
    import transformers.models.inkling2_loop.modeling_inkling2_loop as mod
    from transformers import AutoConfig
    STORE = ExpertStore(model)
    mod.Inkling2LoopExperts = LazyExperts
    src = stripped(model)
    cfg = AutoConfig.from_pretrained(src).text_config
    m = mod.Inkling2LoopForCausalLM.from_pretrained(src, config=cfg, dtype=DTYPE)
    m.eval()
    for i, layer in enumerate(m.model.layers):
        layer.mlp.experts.layer = i
    return m


def read_tokens(path):
    lines = open(path).read().split("\n")
    B, T = map(int, lines[0].split())
    return B, T, [list(map(int, l.split())) for l in lines[1:1 + B]]


def main(argv):
    cmd, model = argv[1], argv[2]
    torch.set_grad_enabled(False)
    if cmd == "make":
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        import ref_logits
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model)

        class T:  # ref_logits.make_ids wants encode() without special tokens
            def encode(self, s):
                return tok.encode(s, add_special_tokens=False)
        B, Tn = int(argv[4]), int(argv[5])
        ids = ref_logits.make_ids(T(), B, Tn)
        with open(argv[3], "w") as f:
            f.write(f"{B} {Tn}\n")
            for r in ids:
                f.write(" ".join(map(str, r)) + "\n")
        return
    m = load(model)
    if cmd == "logits":
        B, Tn, seqs = read_tokens(argv[3])
        last, allrows = [], []
        S = int(argv[6]) if len(argv) > 6 else 0
        # INK_REF_BATCH=N (23 Nov, default 1 = one forward per sequence, as every earlier reference): N sequences per
        # forward call. The lazy experts are dequantized once per call, which is most of a short sequence's time.
        NB = int(os.environ.get("INK_REF_BATCH", "1"))
        for b0 in range(0, len(seqs), NB):
            t0 = time.time()
            grp = seqs[b0:b0 + NB]
            lgs = m(input_ids=torch.tensor(grp), use_cache=False).logits.float()
            for j, ids in enumerate(grp):
                lg = lgs[j]
                last.append(lg[-1].numpy())
                if S:
                    allrows.append(lg[S - 1::S].numpy())
                print(f"seq {b0 + j}: {len(ids)} tokens, {(time.time() - t0) / len(grp):.1f} s, top-1 {int(lg[-1].argmax())}", flush=True)
        np.stack(last).astype(np.float32).tofile(argv[4])
        if S:
            np.stack(allrows).astype(np.float32).tofile(argv[5])
        return
    if cmd == "gen":
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(model)
        msgs = [{"role": "user", "content": argv[3]}]
        x = tok.apply_chat_template(msgs, add_generation_prompt=True, return_tensors="pt", return_dict=True)
        n = int(argv[4]) if len(argv) > 4 else 64
        t0 = time.time()
        out = m.generate(**x, max_new_tokens=n, do_sample=False)
        ids = out[0, x["input_ids"].shape[1]:].tolist()
        print("PROMPT_IDS", x["input_ids"][0].tolist())
        print("OUT_IDS", ids)
        print(tok.decode(ids, skip_special_tokens=False))
        print(f"{len(ids)} tokens in {time.time() - t0:.1f} s")
        return
    sys.exit(__doc__)


if __name__ == "__main__":
    main(sys.argv)
