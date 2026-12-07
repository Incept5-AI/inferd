#!/usr/bin/env python3
"""Reference logits for Qwen3.8-Flash-Next (nvidia FP4-Local, or the unquantized Qwen bf16 release with --bf16) using
the stock transformers qwen4_exp modules.

The bf16 model is ~250 GB, so it runs layer by layer over whole sequences (no cache): each decoder layer is built on
the meta device, filled with weights dequantized from FP4-Local, run over every sequence, then freed. The 51B-row
n-gram table is never materialized; a lazy embedding dequantizes only the rows a sequence touches.

Runs in the vLLM image (transformers 5.19 has qwen4_exp), e.g. on a DGX Spark, from spark/:
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface -v $PWD:/w \
     --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/fnref.py --toks /w/tmp/fn_toks.txt --out /w/tmp/fn_ref.npz

Dequantization: MXFP8 linears q*2^(e-127) per 32 along K; NVFP4 experts q*s_blk*weight_scale_2 with the block scales
decoded from the nvfp4_csf_fixed/nvfp4_csf_exceptions planes (byte = row_base + nibble, exceptions override);
the n-gram table is NVFP4 per row (16-wide blocks) with one global weight_scale_2.
--emulate-act quantizes Linear inputs the way the engine does (MXFP8 per-32 for MXFP8 weights, NVFP4 per-16 with the
expert input_scale for experts); --emulate mx|fp4 does only one of the two (attribution, 2026-11-24).
--dumpx <npz>: for the first sequence, per layer: hs after the attention/GDN injection (`mid`) and after the layer
(`out`), as raw bf16 bits [L, T, 4*H] uint16, routed expert ids [L, T, 10] and router logits [L, T, 512] fp32
(the engine's FN_DUMP files hold the same; tools/fnlayers.py compares them).

--bf16 (or a --snap whose index has no weight_scale keys): Qwen/Qwen3.8-Flash-Next, the unquantized release. Every
tensor is used as stored: dense linears and norms are bf16, the experts are already fused per layer exactly as the
stock module holds them (gate_up_proj [E, 2I, H], gate rows first then up; down_proj [E, H, I]; checked against the
FP4-Local dequantization by tools/fnref_bf16_test.py), and the n-gram table shards are bf16 [2500012, 160] rows read
lazily. --emulate-act does not apply (there are no input scales).

--dir: qcompare.py's reference layout. --toks then holds `label<TAB>ids` lines; writes <dir>/ref_<i>.npy (fp16 logits
[T-1, vocab], row j predicts ids[j+1]) and <dir>/summary_<arm>.json (teacher-forced NLL per sequence and per label).
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/root/.cache/huggingface -v ~/fnref:/w \
     --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/fnref.py --bf16 --toks /w/data/fidelity/qwen38_6x2047.txt \
     --dir /w/results/fnref_bf16
"""
import argparse, json, glob, hashlib, os, struct, sys, time, math
import torch, torch.nn as nn, torch.nn.functional as F
from safetensors import safe_open

FP4_LUT = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6, -0., -.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)
EMULATE = False  # MXFP8 activation quantization on the MXFP8 linears
EMULATE_FP4 = False  # NVFP4 activation quantization on the routed experts


BF16_REPO = "Qwen/Qwen3.8-Flash-Next"


def snap_dir(repo="nvidia/Qwen3.8-Flash-Next-FP4-Local"):
    base = os.path.expanduser(f"~/.cache/huggingface/hub/models--{repo.replace('/', '--')}/snapshots/")
    return sorted(glob.glob(base + "*"), key=os.path.getmtime)[-1]


class Store:
    def __init__(self, d):
        idx = json.load(open(os.path.join(d, "model.safetensors.index.json")))["weight_map"]
        self.map = {k: os.path.join(d, v) for k, v in idx.items()}
        self.h = {}

    def has(self, k):
        return k in self.map

    def quantized(self):
        return any(".weight_scale" in k or k.endswith(".input_scale") for k in self.map)

    def release(self):
        """Close the shard handles and drop their pages from the page cache (unified memory: the bf16 release streams
        ~235 GiB through it, on a box that may be serving)."""
        for f in self.h:
            fd = os.open(f, os.O_RDONLY)
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            os.close(fd)
        self.h.clear()

    def check_complete(self):
        """Every shard present and as long as its header says (a partial download fails here, not hours in)."""
        bad = []
        for f in sorted(set(self.map.values())):
            if not os.path.exists(f):
                bad.append(f"{os.path.basename(f)}: missing")
                continue
            with open(f, "rb") as fh:
                n = struct.unpack("<Q", fh.read(8))[0]
                h = json.loads(fh.read(n))
            end = max(v["data_offsets"][1] for k, v in h.items() if k != "__metadata__")
            if os.path.getsize(f) != 8 + n + end:
                bad.append(f"{os.path.basename(f)}: size {os.path.getsize(f)} != {8 + n + end}")
        if bad:
            raise RuntimeError("incomplete checkpoint:\n  " + "\n  ".join(bad))

    def get(self, k, dev="cuda"):
        f = self.map[k]
        if f not in self.h:
            self.h[f] = safe_open(f, "pt", device="cpu")
        return self.h[f].get_tensor(k).to(dev)


def unpack_fp4(packed):  # uint8 [..., K/2] -> float32 [..., K], low nibble first
    lut = FP4_LUT.to(packed.device)
    lo, hi = lut[(packed & 0xF).long()], lut[(packed >> 4).long()]
    return torch.stack([lo, hi], dim=-1).flatten(-2)


def csf_decode(fixed, exc, rows, cols):
    """nvfp4_csf (codec 0): fixed [rows/16, 16*(1+cols/2)] -> e4m3 bytes [rows, cols]."""
    f = fixed.reshape(rows // 16, 16 * (1 + cols // 2))
    base = f[:, :16].reshape(rows).long()
    nib = f[:, 16:].reshape(rows // 16, 16, cols // 2).reshape(rows, cols // 2)
    codes = torch.stack([nib & 0xF, nib >> 4], dim=-1).reshape(rows, cols).long()
    out = (codes + base[:, None]).flatten()
    if exc.numel():
        w = exc.to(torch.int64) & 0xFFFFFFFF
        pos, val = w & 0xFFFFFF, w >> 24
        out[pos] = val
    return out.reshape(rows, cols).to(torch.uint8)


def e4m3(b):
    return b.view(torch.float8_e4m3fn).float()


def deq_mx(st, name, dev="cuda"):
    w = st.get(name + ".weight", dev)
    if w.dtype == torch.bfloat16:
        return w
    s = st.get(name + ".weight_scale", dev)  # uint8 e8m0 per 32 along K
    sc = torch.pow(2.0, s.float() - 127.0)
    return (w.float().reshape(w.shape[0], -1, 32) * sc[:, :, None]).reshape(w.shape).to(torch.bfloat16)


def deq_expert(st, name, rows, k, dev="cuda"):
    q = unpack_fp4(st.get(name + ".weight", dev))  # [rows, k]
    if st.has(name + ".weight_scale.nvfp4_csf_fixed"):
        sb = csf_decode(st.get(name + ".weight_scale.nvfp4_csf_fixed", dev),
                        st.get(name + ".weight_scale.nvfp4_csf_exceptions", dev).view(torch.int32), rows, k // 16)
    else:
        sb = st.get(name + ".weight_scale", dev).view(torch.uint8)
    g = st.get(name + ".weight_scale_2", dev).float()
    return (q.reshape(rows, -1, 16) * e4m3(sb)[:, :, None]).reshape(rows, k) * g


def mx_quant(x):  # emulate MXFP8 activation quantization per 32 (e8m0 = ceil-ish power of two of amax/448)
    xf = x.float()
    sh = xf.shape
    xb = xf.reshape(*sh[:-1], -1, 32)
    amax = xb.abs().amax(-1, keepdim=True).clamp(min=2.0 ** -126)
    e = torch.ceil(torch.log2(amax / 448.0))
    s = torch.pow(2.0, e)
    q = (xb / s).clamp(-448, 448).to(torch.float8_e4m3fn).float() * s
    return q.reshape(sh).to(x.dtype)


def fp4_round(x):
    grid = FP4_LUT[:8].to(x.device)
    a = x.abs().clamp(max=6.0)
    idx = (a.unsqueeze(-1) - grid).abs().argmin(-1)
    return grid[idx] * x.sign()


def nvfp4_quant(x, in_scale):  # in_scale = input_scale (amax/(6*448)); global G = 1/in_scale
    xf = x.float()
    sh = xf.shape
    xb = xf.reshape(*sh[:-1], -1, 16)
    amax = xb.abs().amax(-1, keepdim=True)
    sblk = (amax / 6.0 / in_scale).clamp(max=448).to(torch.float8_e4m3fn).float()  # e4m3 block scale (in G units)
    scale = sblk * in_scale
    q = torch.where(scale > 0, fp4_round(xb / torch.where(scale > 0, scale, 1.0)), torch.zeros_like(xb)) * scale
    return q.reshape(sh).to(x.dtype)


class MXLinear(nn.Module):
    def __init__(self, w):
        super().__init__()
        self.weight = w

    def forward(self, x):
        if EMULATE:
            x = mx_quant(x)
        return F.linear(x, self.weight)


class LazyNgram(nn.Module):
    """Stands in for the 320M x 160 n-gram nn.Embedding: dequantizes the requested rows only (row slices read from
    the mmapped shards, so the 24 GB table is never held in RAM)."""

    def __init__(self, st, prefix, nshards=128, rows=2500012, dev="cuda"):
        super().__init__()
        self.st, self.prefix, self.rows = st, prefix, rows
        self.bf16 = not st.has(prefix + ".weight_scale_2")  # the bf16 release: plain bf16 rows, no scales
        if self.bf16:
            sh = self._slice(f"{prefix}.shard_0.weight")
            if sh.get_dtype() != "BF16" or list(sh.get_shape()) != [rows, 160]:
                raise RuntimeError(f"n-gram shard_0: {sh.get_dtype()} {sh.get_shape()}, expected BF16 [{rows}, 160]")
            if not st.has(f"{prefix}.shard_{nshards - 1}.weight") or st.has(f"{prefix}.shard_{nshards}.weight"):
                raise RuntimeError(f"n-gram table is not {nshards} shards")
        else:
            self.g = st.get(prefix + ".weight_scale_2", "cpu").float().item()
        self.weight = torch.empty(0, device=dev)

    def _slice(self, name):
        f = self.st.map[name]
        if f not in self.st.h:
            self.st.h[f] = safe_open(f, "pt", device="cpu")
        return self.st.h[f].get_slice(name)

    def forward(self, ids):
        flat = ids.reshape(-1).cpu().tolist()
        out = torch.empty(len(flat), 160)
        for j, v in enumerate(flat):
            sh, r = v // self.rows, v % self.rows
            w = self._slice(f"{self.prefix}.shard_{sh}.weight")[r:r + 1]
            if self.bf16:
                out[j] = w[0].float()  # exact: bf16 -> fp32 -> bf16
                continue
            s = self._slice(f"{self.prefix}.shard_{sh}.weight_scale")[r:r + 1].view(torch.uint8)
            q = unpack_fp4(w)[0]
            out[j] = (q.reshape(10, 16) * e4m3(s[0])[:, None]).reshape(160) * self.g
        return out.reshape(*ids.shape, 160).to(torch.bfloat16).to(ids.device)


def layer_sd(layer, st, pre, dev="cuda"):
    """Every non-expert, non-n-gram tensor of one decoder layer: MXFP8 linears dequantized (FP4-Local), the rest as
    stored. The bf16 release has no weight_scale keys, so everything takes the as-stored branch."""
    sd = {}
    for k, _ in layer.named_parameters():
        sd[k] = None
    for k, _ in layer.named_buffers():
        sd[k] = None
    for k in list(sd):
        full = pre + k
        if k.startswith("mlp.experts."):
            continue
        if "ngram_embedding" in k:
            continue
        mod = k.rsplit(".", 1)[0]
        if k.endswith(".weight") and st.has(pre + mod + ".weight_scale") and not k.endswith("norm.weight"):
            sd[k] = deq_mx(st, pre + mod, dev)
        elif k.endswith("conv1d.weight") and not st.has(full):
            raise KeyError(full)
        else:
            sd[k] = st.get(full, dev)
    return sd


def load_experts(st, pre, E, I, H, bf16, dev="cuda"):
    """(gate_up [E, 2I, H], down [E, H, I], in13 [E], in2 [E]) in the stock Qwen4ExpTextExperts layout. bf16: the
    release stores exactly this layout (input scales are None); FP4-Local: per-expert NVFP4 dequantized."""
    if bf16:
        gu = st.get(pre + "mlp.experts.gate_up_proj", dev)
        dn = st.get(pre + "mlp.experts.down_proj", dev)
        if gu.dtype != torch.bfloat16 or tuple(gu.shape) != (E, 2 * I, H):
            raise RuntimeError(f"{pre}mlp.experts.gate_up_proj: {gu.dtype} {tuple(gu.shape)}, expected bf16 {(E, 2 * I, H)}")
        if dn.dtype != torch.bfloat16 or tuple(dn.shape) != (E, H, I):
            raise RuntimeError(f"{pre}mlp.experts.down_proj: {dn.dtype} {tuple(dn.shape)}, expected bf16 {(E, H, I)}")
        return gu, dn, None, None
    gu = torch.empty(E, 2 * I, H, dtype=torch.bfloat16, device=dev)
    dn = torch.empty(E, H, I, dtype=torch.bfloat16, device=dev)
    in13 = torch.empty(E, device=dev)
    in2 = torch.empty(E, device=dev)
    for e in range(E):
        ep = f"{pre}mlp.experts.{e}."
        gu[e, :I] = deq_expert(st, ep + "gate_proj", I, H, dev).to(torch.bfloat16)
        gu[e, I:] = deq_expert(st, ep + "up_proj", I, H, dev).to(torch.bfloat16)
        dn[e] = deq_expert(st, ep + "down_proj", H, I, dev).to(torch.bfloat16)
        in13[e] = torch.maximum(st.get(ep + "gate_proj.input_scale", dev).float(), st.get(ep + "up_proj.input_scale", dev).float())
        in2[e] = st.get(ep + "down_proj.input_scale", dev).float()
    return gu, dn, in13, in2


def main():
    global EMULATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--toks", required=True, help="one sequence of ids per line; with --dir, `label<TAB>ids` lines")
    ap.add_argument("--out", default="", help="npz of logits_<i> [T or --keep, vocab] fp32")
    ap.add_argument("--dir", default="", help="qcompare layout: ref_<i>.npy fp16 [T-1, vocab] + summary_<arm>.json")
    ap.add_argument("--snap", default="", help="checkpoint snapshot dir (default: newest FP4-Local, or bf16 with --bf16)")
    ap.add_argument("--bf16", action="store_true", help="the unquantized Qwen/Qwen3.8-Flash-Next release")
    ap.add_argument("--keep", type=int, default=0)
    ap.add_argument("--layers", type=int, default=0)
    ap.add_argument("--emulate-act", action="store_true")
    ap.add_argument("--emulate", default="", choices=["", "all", "mx", "fp4"], help="all = --emulate-act; mx / fp4 only one")
    ap.add_argument("--dumpx", default="", help="per-layer mid/out hs, expert ids, router logits of the first seq (npz)")
    ap.add_argument("--dump", default="", help="also save per-layer hidden states (first seq) to this npz")
    ap.add_argument("--hout", default="", help="write each sequence's final multi-stream hidden (pre final mixer, the MTP "
                    "head's input) as raw bf16 [T, 4*H] to <hout>_<i>.bin")
    a = ap.parse_args()
    if bool(a.out) == bool(a.dir):
        ap.error("give exactly one of --out and --dir")
    if a.dir and a.keep:
        ap.error("--keep does not apply to --dir (it writes all T-1 rows)")
    global EMULATE_FP4
    if a.emulate_act:
        a.emulate = "all"
    EMULATE = a.emulate in ("all", "mx")
    EMULATE_FP4 = a.emulate in ("all", "fp4")
    import numpy as np
    from transformers.models.qwen4_exp import modeling_qwen4_exp as M
    from transformers.models.qwen4_exp.configuration_qwen4_exp import Qwen4ExpTextConfig

    # eager attention in query chunks: identical per-row softmax, bounded memory at 16k+ tokens
    def chunked_eager(module, query, key, value, attention_mask, scaling, dropout=0.0, **kw):
        ks = M.repeat_kv(key, module.num_key_value_groups)
        vs = M.repeat_kv(value, module.num_key_value_groups)
        outs = []
        for c0 in range(0, query.shape[2], 1024):
            w = torch.matmul(query[:, :, c0:c0 + 1024], ks.transpose(2, 3)) * scaling
            if attention_mask is not None:
                w = w + attention_mask[:, :, c0:c0 + 1024]
            w = F.softmax(w, dim=-1, dtype=torch.float32).to(query.dtype)
            outs.append(torch.matmul(w, vs))
            del w
        return torch.cat(outs, 2).transpose(1, 2).contiguous(), None
    M.eager_attention_forward = chunked_eager

    d = a.snap or (snap_dir(BF16_REPO) if a.bf16 else snap_dir())
    st = Store(d)
    bf16 = not st.quantized()
    if a.bf16 and not bf16:
        sys.exit(f"--bf16 but {d} has weight_scale/input_scale keys")
    if bf16 and not a.bf16:
        print(f"{d}: no quantization scales, using the bf16 path", flush=True)
    if bf16 and (EMULATE or EMULATE_FP4):
        sys.exit("--emulate-act needs the FP4-Local scales; the bf16 release has none")
    if bf16:
        st.check_complete()
    print(f"checkpoint {d} ({'bf16' if bf16 else 'FP4-Local'})", flush=True)
    tc = json.load(open(os.path.join(d, "config.json")))["text_config"]
    cfg = Qwen4ExpTextConfig(**tc)
    cfg._attn_implementation = "eager"
    L = a.layers or cfg.num_hidden_layers
    torch.set_grad_enabled(False)
    if a.dir:
        rows = [l.rstrip("\n").split("\t") for l in open(a.toks) if l.strip()]
        labels = [r[0] for r in rows]
        seqs = [list(map(int, r[1].split())) for r in rows]
    else:
        seqs = [list(map(int, l.split())) for l in open(a.toks) if l.strip()]
    V = cfg.vocab_size
    if any(not 0 <= t < V for s in seqs for t in s):
        sys.exit(f"token id outside [0, {V})")
    P = "model.language_model."
    emb = st.get(P + "embed_tokens.weight")
    hs = [emb[torch.tensor(s, device="cuda")][None].repeat(1, 1, cfg.hc_count) for s in seqs]
    del emb
    if bf16:
        st.release()
    rot = M.Qwen4ExpTextRotaryEmbedding(cfg).cuda()
    pes, masks = [], []
    for s in seqs:
        T = len(s)
        pos = torch.arange(T, device="cuda").view(1, 1, T).expand(3, 1, T)
        cos, sin = rot(hs[0], pos)
        pes.append((cos, sin))
        m = torch.full((T, T), torch.finfo(torch.bfloat16).min, device="cuda", dtype=torch.bfloat16).triu(1)
        masks.append(m[None, None])
    dumps = [hs[0][0].float().cpu().numpy()] if a.dump else None
    dx = {"mid": [], "out": [], "ids": [], "rl": []} if a.dumpx else None
    bits = lambda t: t[0].contiguous().view(torch.int16).cpu().numpy().view(np.uint16)
    t0 = time.time()
    for li in range(L):
        with torch.device("meta"):
            layer = M.Qwen4ExpTextDecoderLayer(cfg, li)
        pre = f"{P}layers.{li}."
        sd = layer_sd(layer, st, pre)
        E, I, H = cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size
        gu, dn, in13, in2 = load_experts(st, pre, E, I, H, bf16)
        sd["mlp.experts.gate_up_proj"] = gu
        sd["mlp.experts.down_proj"] = dn
        if layer.ple is not None:
            for k in list(sd):
                if "ngram_embedding" in k:
                    del sd[k]
            layer.ple.ple_embedding.ngram_embedding = LazyNgram(st, pre + "ple.ple_embedding.ngram_embedding")
        missing = [k for k, v in sd.items() if v is None]
        if missing:
            raise RuntimeError(f"layer {li}: no weights for {missing}")
        layer.load_state_dict(sd, strict=False, assign=True)
        # MXFP8 linears: emulate activation quantization if requested
        if EMULATE:
            for name, mod in list(layer.named_modules()):
                for cn, child in list(mod.named_children()):
                    full = f"{pre}{name + '.' if name else ''}{cn}"
                    if isinstance(child, nn.Linear) and st.has(full + ".weight_scale"):
                        setattr(mod, cn, MXLinear(child.weight))
        if EMULATE_FP4:
            ex = layer.mlp.experts
            orig = ex.forward

            def fwd(hidden, idx, wts, ex=ex):
                out = torch.zeros_like(hidden)
                for e in idx.unique().tolist():
                    tok, kpos = torch.where(idx == e)
                    x = nvfp4_quant(hidden[tok], in13[e])
                    g, u = F.linear(x, ex.gate_up_proj[e]).chunk(2, -1)
                    h = nvfp4_quant(F.silu(g) * u, in2[e])
                    out.index_add_(0, tok, (F.linear(h, ex.down_proj[e]) * wts[tok, kpos, None]).to(out.dtype))
                return out
            ex.forward = fwd
        layer.cuda()
        hooks = []
        if dx is not None:
            cur = {"i": -1}

            def h_mid(mod, args, cur=cur):
                if cur["i"] == 0:
                    dx["mid"].append(bits(args[0]))

            def h_gate(mod, args, out, cur=cur):
                if cur["i"] == 0:
                    dx["rl"].append(out[0][:, :cfg.num_experts].float().cpu().numpy())
                    dx["ids"].append(out[2].to(torch.int16).cpu().numpy())
            hooks = [layer.mlp_hyper_connection.register_forward_pre_hook(h_mid),
                     layer.mlp.gate.register_forward_hook(h_gate)]
        for i, s in enumerate(seqs):
            if dx is not None:
                cur["i"] = i
            ids = torch.tensor(s, device="cuda")[None]
            hs[i] = layer(hs[i], position_embeddings=pes[i], attention_mask=masks[i], conv_mask=None,
                          past_key_values=None, ple_input_ids=ids)
        if dumps is not None:
            dumps.append(hs[0][0].float().cpu().numpy())
        if dx is not None:
            dx["out"].append(bits(hs[0]))
            for hk in hooks:
                hk.remove()
        if EMULATE_FP4:  # the patched forward closes over the module (a cycle): break it or every layer stays resident
            del layer.mlp.experts.forward
        del layer, sd, gu, dn
        torch.cuda.empty_cache()
        if bf16:
            st.release()
        print(f"layer {li} done {time.time() - t0:.0f}s, peak {torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
    if a.hout:
        for i in range(len(seqs)):
            hs[i][0].contiguous().view(torch.int16).cpu().numpy().tofile(f"{a.hout}_{i}.bin")
        print("saved", a.hout, flush=True)
    with torch.device("meta"):
        mixer = M.Qwen4ExpTextGatedResidual(cfg, use_combine=False)
    msd = {k: st.get(P + "hyper_connection_mixer." + k) for k, _ in mixer.named_parameters()}
    mixer.load_state_dict(msd, assign=True)
    lm = st.get("lm_head.weight")
    if dx is not None:
        np.savez(a.dumpx, **{k: np.stack(v) for k, v in dx.items()})
        print("saved", a.dumpx, flush=True)
    if a.dir:
        write_dir(a, d, bf16, seqs, labels, hs, mixer, lm, V)
        if dumps is not None:
            np.savez(a.dump, *dumps)
        return
    out = {}
    for i, s in enumerate(seqs):
        x = mixer(hs[i])[0]
        lg = F.linear(x, lm).float()
        if a.keep:
            lg = lg[-a.keep:]
        out[f"logits_{i}"] = lg.cpu().numpy()
        print(f"seq {i}: T={len(s)} argmax tail {lg[-5:].argmax(-1).tolist()}")
    np.savez(a.out, **out)
    if dumps is not None:
        np.savez(a.dump, *dumps)
    print("saved", a.out)


def write_dir(a, d, bf16, seqs, labels, hs, mixer, lm, V):
    """qcompare.py's reference layout: logits[:-1] as fp16 (row j predicts ids[j+1]), NLL from the fp32 logits."""
    import numpy as np
    os.makedirs(a.dir, exist_ok=True)
    arm = "fnbf16" if bf16 else "fnfp4local"
    res = []
    for i, s in enumerate(seqs):
        x = mixer(hs[i])[0]
        lg = F.linear(x, lm).float()
        if tuple(lg.shape) != (len(s), V):
            raise RuntimeError(f"seq {i}: logits {tuple(lg.shape)}, expected {(len(s), V)}")
        lg = lg[:-1]
        tgt = torch.tensor(s[1:], device=lg.device)
        nll = -F.log_softmax(lg, -1).gather(1, tgt[:, None])[:, 0]
        h = lg.half()
        if not torch.isfinite(h).all():
            raise RuntimeError(f"seq {i}: logits overflow fp16")
        np.save(os.path.join(a.dir, f"ref_{i}.npy"), h.cpu().numpy())
        row = {"seq": i, "label": labels[i], "T": int(tgt.numel()), "nll": float(nll.mean())}
        res.append(row)
        print(json.dumps(row), flush=True)
        del lg, h, nll
    summ = {"arm": arm, "nll": float(np.mean([r["nll"] for r in res]))}
    for lab in sorted({r["label"] for r in res}):
        summ[lab] = {"nll": float(np.mean([r["nll"] for r in res if r["label"] == lab]))}
    meta = {"snapshot": d, "toks": os.path.abspath(a.toks),
            "toks_sha256": hashlib.sha256(open(a.toks, "rb").read()).hexdigest(), "layers": a.layers or "all",
            "logits": "fp16 [T-1, vocab], row j predicts ids[j+1]", "date": time.strftime("%Y-%m-%d %H:%M")}
    print(json.dumps(summ))
    with open(os.path.join(a.dir, f"summary_{arm}.json"), "w") as f:
        json.dump({"summary": summ, "seqs": res, "meta": meta}, f, indent=1)
    print("saved", a.dir)


if __name__ == "__main__":
    main()
