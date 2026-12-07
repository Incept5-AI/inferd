#!/usr/bin/env python3
"""DeepSeek V4.1 Flash reference for the Spark engine: logits and per-layer streams for a prompt,
from the Mia-AiLab EXL3 pack, one layer resident at a time.

Math: a torch port of mlx-vlm's models/deepseek_v41 (PR 2569) with plain bf16 activations (no QAT fake-quant), i.e.
the convention of the Mac engine's dsv41_ref.py --fakequant off. bf16 rounding at the same points as mlx: every linear's
output, norms, RoPE outputs, hyper-connection outputs; fp32 where mlx is fp32 (router, ratio-2 compressor, mHC,
attention scores/softmax, SwiGLU, MoE sum, head). One deliberate difference: indexer scores are fp32 (mlx: a bf16
einsum), the engine does the same.

Weights: every EXL3 linear is dequantized with exllamav3's own decoder (ext.reconstruct, then H128 on both sides and
suh / svh, as LinearEXL3.get_weight_tensor) to fp32, and applied as x_f32 @ W. Engram rows come from the release's
FP8 tables (shards 47/48), hashes from tools/ds_meta.py's file.

Run in ornith15-tabby:exl3-1.6.3 (exllamav3 1.6.3, CUDA ext built for GB10), one box, ~10-20 GB GPU:
  docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/hf:ro -v $PWD:/w \
    --entrypoint python3 ornith15-tabby:exl3-1.6.3 /w/tools/ds_ref.py --toks /w/tmp/ds_toks.txt --out /w/tmp/ds_ref.npz
Token file: one sequence of ids per line (only the first line is used). Output npz: tokens, logits [T, V] f32 (or the
last --keep positions), h_L [T, 4, D] f32 (bf16 values) and pre_L [T, 4] for --dump layers, topk_L for index sources.
"""
import argparse
import gc
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
from safetensors import safe_open

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ds_meta  # noqa: E402

DEV = os.environ.get("DS_REF_DEV", "cuda")  # cpu: dry runs (no exllamav3 ext; DS_REF_DQ=torch)
try:  # the EXL3 decoder: exllamav3's ext.reconstruct when importable, else the torch port (reconstruct_torch)
    from exllamav3.ext import exllamav3_ext  # noqa: F401
    DQ = os.environ.get("DS_REF_DQ", "exllamav3")
except ImportError:
    DQ = os.environ.get("DS_REF_DQ", "torch")
BF = torch.bfloat16
F32 = torch.float32


# ---------------------------------------------------------------- checkpoint
class Ck:
    def __init__(self, d):
        self.d = d
        idx = json.load(open(f"{d}/model.safetensors.index.json"))["weight_map"]
        self.where = idx
        self.files = {}

    def has(self, k):
        return k in self.where

    def get(self, k):
        f = self.where[k]
        if f not in self.files:
            self.files[f] = safe_open(f"{self.d}/{f}", framework="pt", device="cpu")
        return self.files[f].get_tensor(k)

    def release(self):
        """Close every shard opened since the last call and drop its pages from the page cache (1 Dec).

        A safe_open handle keeps the whole shard mapped (safetensors maps the file once per handle and get_tensor
        returns views into it), so with the handles cached for the run every shard page a layer touched stayed resident:
        ~2.5-4 GiB a layer, which is the pack's size per layer, and the 2k / 4k panels hit the 8 GiB MemAvailable
        floor at layers 29-31. On GB10 the page cache and the GPU share the 128 GB, so it is dropped as well (as the
        engine's loader does)."""
        names = list(self.files)
        self.files.clear()
        gc.collect()
        for f in names:
            try:
                fd = os.open(f"{self.d}/{f}", os.O_RDONLY)
                try:
                    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                finally:
                    os.close(fd)
            except (OSError, AttributeError):  # no posix_fadvise (macOS): closing the handle is the part that matters
                pass


_had = None


def had128():
    global _had
    if _had is None:
        i = torch.arange(128)
        par = torch.zeros(128, 128, dtype=torch.int64)
        x = i[:, None] & i[None, :]
        while x.any():
            par ^= x & 1
            x = x >> 1
        _had = ((1 - 2 * par).to(F32) / math.sqrt(128)).to(DEV)
    return _had


_T = {}


def _torch_tables(bits):
    """Per-bits gather tables for the torch decoder (from
    exllamav3 1.6.3's exl3_dq.cuh / codebook.cuh / reconstruct.cu)."""
    if bits not in _T:
        nw = bits * 256 // 32
        t = np.arange(256)
        b1 = (t + 1) * bits + 256 * bits
        b0 = b1 - 16
        i0, i1q = (b0 // 32) % nw, (b1 - 1) // 32
        s0 = (i1q + 1) * 32 - b1  # 0..31
        if "lut" not in _T:
            kinv = float(np.array([0x1EEE], np.uint16).view(np.float16)[0])
            kbias = float(np.array([0xC931], np.uint16).view(np.float16)[0])
            lut = ((np.arange(1021, dtype=np.float64) + 1024.0) * kinv + kbias).astype(np.float16)
            _T["lut"] = torch.tensor(lut.astype(np.float32), device=DEV).half()
            perm = np.empty(256, np.int64)
            for v in range(256):
                lane, j = divmod(v, 8)
                h = 1 if lane & 4 else 0
                a, b = divmod(lane - 4 * h, 8)
                perm[v] = (2 * b + (j % 2) + 8 * ((j // 2) % 2)) * 16 + 2 * (a + 4 * (j // 4)) + h
            _T["perm"] = torch.tensor(perm, device=DEV)
        _T[bits] = tuple(torch.tensor(x.astype(np.int64), device=DEV) for x in (i0, i1q % nw, s0))
    return _T[bits]


def reconstruct_torch(tr, bits):
    """fp16 Wq [K, N] from trellis int16 [K/16, N/16, 16*bits]: exllamav3's reconstruct (mul1), in torch on the GPU.
    Used when exllamav3 is not importable (an image without it). Checked against ext.reconstruct where both exist."""
    KT, NT, _ = tr.shape
    i0, i1, s0 = _torch_tables(bits)
    out = torch.empty((KT * 16, NT * 16), dtype=torch.half, device=DEV)
    step = max(1, (1 << 18) // NT)  # tile rows per slice: int64 temporaries of <= 2^18 tiles x 256 (512 MB each)
    for k0 in range(0, KT, step):
        k1 = min(KT, k0 + step)
        u = (tr[k0:k1].to(torch.int64) & 0xFFFF).view(k1 - k0, NT, 8 * bits, 2)
        w32 = u[..., 0] | (u[..., 1] << 16)
        del u
        state = ((w32[..., i0] << (32 - s0)) | (w32[..., i1] >> s0)) & 0xFFFF
        del w32
        x = (state * 0x83DCD12D) & 0xFFFFFFFF
        del state
        sm = (x & 255) + ((x >> 8) & 255) + ((x >> 16) & 255) + (x >> 24)
        del x
        vals = _T["lut"][sm]
        del sm
        tile = torch.empty_like(vals)
        tile[..., _T["perm"]] = vals
        out[k0 * 16:k1 * 16] = tile.view(k1 - k0, NT, 16, 16).permute(0, 2, 1, 3).reshape((k1 - k0) * 16, NT * 16)
    return out


def exl3_weight(ck, p):
    """fp32 W [K, N] (y = x @ W) of an EXL3 linear, through exllamav3's own reconstruct (DS_REF_DQ=torch: the torch
    port of it above)."""
    tr = ck.get(p + ".trellis").to(DEV)
    kt, nt, words = tr.shape
    bits = words // 16
    K, N = kt * 16, nt * 16
    if DQ == "torch":
        w = reconstruct_torch(tr, bits)
    else:
        from exllamav3.ext import exllamav3_ext as ext

        w = torch.empty((K, N), dtype=torch.half, device=DEV)
        ext.reconstruct(w, tr, float(bits), ck.has(p + ".mcg"), ck.has(p + ".mul1"))
    H = had128()
    w = w.to(F32)
    w = (H @ w.view(K // 128, 128, N)).view(K, N)
    w *= ck.get(p + ".suh").to(DEV).to(F32)[:, None]
    w = (w.view(K, N // 128, 128) @ H).view(K, N)
    w *= ck.get(p + ".svh").to(DEV).to(F32)[None, :]
    return w


def lin(x, W):
    """bf16 linear: x (any float) @ W (fp32 [K, N]) -> bf16."""
    return (x.to(F32) @ W).to(BF)


def rms(x, w, eps):
    xf = x.to(F32)
    y = xf * torch.rsqrt(xf.square().mean(-1, keepdim=True) + eps)
    if w is not None:
        y = y * w.to(F32)
    return y.to(BF)


# ---------------------------------------------------------------- RoPE
def inv_freq(cfg, compressed):
    dims = cfg["qk_rope_head_dim"]
    theta = cfg["compress_rope_theta"] if compressed else cfg["rope_theta"]
    inv = 1.0 / np.array([theta ** (i / dims) for i in range(0, dims, 2)], dtype=np.float32)
    if compressed:
        rs = cfg["rope_scaling"]
        factor, bf, bs, orig = rs["factor"], rs.get("beta_fast", 32), rs.get("beta_slow", 1), rs[
            "original_max_position_embeddings"]

        def cdim(r):
            return dims * math.log(orig / (r * 2 * math.pi)) / (2 * math.log(theta))

        low = max(math.floor(cdim(bf)), 0)
        high = min(math.ceil(cdim(bs)), dims - 1)
        ramp = (np.arange(dims // 2, dtype=np.float32) - low) / max(high - low, 1e-3)
        smooth = 1 - np.clip(ramp, 0, 1)
        inv = (inv / factor * (1 - smooth) + inv * smooth).astype(np.float32)
    return inv


def cos_sin(inv, pos):
    """[n, 32] cos/sin: fp32 phases (pos * inv in fp32), trig in fp64 (mlx-vlm _cached_index_cos_sin)."""
    ph = (np.asarray(pos, dtype=np.float32)[:, None] * inv[None, :]).astype(np.float32).astype(np.float64)
    return torch.tensor(np.cos(ph), dtype=F32, device=DEV), torch.tensor(np.sin(ph), dtype=F32, device=DEV)


def rope(x, cs, inverse=False):
    """Rotate adjacent pairs of the last 64 dims. x [..., n, (heads,) dim] bf16; cs = (cos, sin) [n, 32]."""
    c, s = cs
    while c.dim() < x.dim():  # [n, 32] -> [n, 1, 32] for x [n, heads, dim] (was `x.dim() - 1`: [T, H, HD] q crashed, 24 Nov)
        c, s = c.unsqueeze(-2), s.unsqueeze(-2)
    if inverse:
        s = -s
    r = x[..., -64:].to(F32)
    a, b = r[..., 0::2], r[..., 1::2]
    out = torch.stack([a * c - b * s, a * s + b * c], dim=-1).flatten(-2)
    return torch.cat([x[..., :-64], out.to(x.dtype)], dim=-1)


# ---------------------------------------------------------------- blocks
def hc_mix(h, fn, scale, base, iters, eps_hc, eps):
    """h [T, 4, D] bf16 -> pre [T, 4], post [T, 4], comb [T, 4(s), 4(t)] (fp32)."""
    T = h.shape[0]
    z = h.to(F32).reshape(T, -1)
    z = z * torch.rsqrt(z.square().mean(-1, keepdim=True) + eps)
    m = z @ fn.T
    pre = torch.sigmoid(m[:, :4] * scale[0] + base[:4]) + eps_hc
    post = 2 * torch.sigmoid(m[:, 4:8] * scale[1] + base[4:8])
    comb = m[:, 8:].reshape(T, 4, 4) * scale[2] + base[8:].reshape(4, 4)
    comb = torch.softmax(comb, dim=-1) + eps_hc
    comb = comb / (comb.sum(-2, keepdim=True) + eps_hc)
    for _ in range(max(iters - 1, 0)):
        comb = comb / (comb.sum(-1, keepdim=True) + eps_hc)
        comb = comb / (comb.sum(-2, keepdim=True) + eps_hc)
    return pre, post, comb


def hc_pre(h, pre):
    return (pre[..., None] * h.to(F32)).sum(1).to(BF)


def hc_expand(x, res, post, comb):
    mixed = (comb[..., None] * res.to(F32)[:, :, None, :]).sum(1)
    return (post[..., None] * x.to(F32)[:, None, :] + mixed).to(BF)


def swiglu(g, u, limit):
    g, u = g.to(F32), u.to(F32)
    g = torch.clamp(g, max=limit)
    u = torch.clamp(u, -limit, limit)
    return torch.nn.functional.silu(g) * u


class Layer:
    def __init__(self, ck, cfg, l, prefix="layers"):
        P = f"{prefix}.{l}"
        self.l = l
        g = lambda k: ck.get(f"{P}.{k}").to(DEV)
        W = lambda k: exl3_weight(ck, f"{P}.{k}")
        self.attn_norm, self.ffn_norm = g("attn_norm.weight"), g("ffn_norm.weight")
        self.hc = {s: (g(f"hc_{s}_fn").to(F32), g(f"hc_{s}_scale").to(F32), g(f"hc_{s}_base").to(F32)) for s in
                   ("attn", "ffn")}
        self.wq_a, self.wq_b, self.wkv, self.wo_b = W("attn.wq_a"), W("attn.wq_b"), W("attn.wkv"), W("attn.wo_b")
        self.wo_a = [W(f"attn.wo_a.slice.{i}") for i in range(cfg["o_groups"])]
        self.q_norm, self.kv_norm = g("attn.q_norm.weight"), g("attn.kv_norm.weight")
        self.sink = g("attn.attn_sink").to(F32)
        self.comp = None
        if ck.has(f"{P}.attn.compressor.wkv.trellis"):
            self.comp = dict(wkv=W("attn.compressor.wkv"), norm=g("attn.compressor.norm.weight"),
                             wgate=W("attn.compressor.wgate") if ck.has(f"{P}.attn.compressor.wgate.trellis") else None)
        self.idx = None
        if ck.has(f"{P}.attn.indexer.wq_b.trellis"):
            self.idx = dict(wq_b=W("attn.indexer.wq_b"), wp=g("attn.indexer.weights_proj.weight").to(F32))
            if ck.has(f"{P}.attn.indexer.wk.trellis"):
                self.idx.update(wk=W("attn.indexer.wk"), k_norm=g("attn.indexer.k_norm.weight"))
        self.gate_w = g("ffn.gate.weight").to(F32)
        self.gate_b = g("ffn.gate.bias").to(F32)
        self.shared = [W(f"ffn.shared_experts.w{i}") for i in (1, 3, 2)]
        self.P, self.ck = P, ck
        self.engram = None
        if ck.has(f"{P}.engram.wkv.trellis"):
            self.engram = dict(wkv=W("engram.wkv"), q=g("engram.q_weight").to(F32), k=g("engram.k_weight").to(F32))

    def expert(self, e):
        return [exl3_weight(self.ck, f"{self.P}.ffn.experts.{e}.w{i}") for i in (1, 3, 2)]


# ---------------------------------------------------------------- Engram tables (release FP8)
class EngramTables:
    def __init__(self, rel_dir, layers):
        self.t = {}
        for l in layers:
            w = s = None
            for f in sorted(glob.glob(f"{rel_dir}/model-*.safetensors")):
                with open(f, "rb") as fh:
                    n = int.from_bytes(fh.read(8), "little")
                    hdr = json.loads(fh.read(n))
                key = f"layers.{l}.engram.embed"
                if key + ".weight" in hdr:
                    hw, hs = hdr[key + ".weight"], hdr[key + ".scale"]
                    rows = hw["shape"][0]
                    w = np.memmap(f, mode="r", dtype=np.uint8, offset=8 + n + hw["data_offsets"][0], shape=(rows, 256))
                    s = np.memmap(f, mode="r", dtype=np.uint8, offset=8 + n + hs["data_offsets"][0], shape=(rows, 8))
            if w is None:
                sys.exit(f"Engram table of layer {l} not found in {rel_dir}")
            self.t[l] = (w, s)

    def rows(self, l, ids):
        """ids [T, 24] int64 -> bf16 [T, 24 * 256] (exact: e4m3 x 2^k)."""
        w, s = self.t[l]
        flat = ids.reshape(-1)
        order = np.argsort(flat)
        q = np.empty((len(flat), 256), dtype=np.uint8)
        sc = np.empty((len(flat), 8), dtype=np.uint8)
        q[order] = w[flat[order]]
        sc[order] = s[flat[order]]
        v = torch.from_numpy(q).view(torch.float8_e4m3fn).to(F32)
        e = torch.from_numpy(sc.astype(np.float32))
        v = v.view(-1, 8, 32) * torch.exp2(e - 127)[..., None]
        return v.reshape(ids.shape[0], -1).to(BF).to(DEV)


def proc_kb(path, key):
    """A kB field of a /proc file (-1024 off Linux)."""
    try:
        return next((int(v.split()[1]) for v in open(path) if v.startswith(key + ":")), -1024)
    except OSError:
        return -1024


# ---------------------------------------------------------------- forward (one sequence, one chunk)
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--release", default=None, help="release snapshot dir with the Engram shards")
    ap.add_argument("--meta", default="/w/data/ds_meta.bin")
    ap.add_argument("--toks", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--keep", type=int, default=0, help="logit positions kept (0: all)")
    ap.add_argument("--dump", default="all", help="layers whose streams are dumped: all, none, or 0,1,20")
    ap.add_argument("--layers", type=int, default=0, help="stop after this many layers (no logits)")
    ap.add_argument("--no-engram", action="store_true")
    ap.add_argument("--dump-weight", default=None, help="NAME:FILE: write exllamav3's fp32 W [K][N] of one EXL3 "
                    "linear (for ds_exl3_test REF=NAME:FILE) and exit")
    a = ap.parse_args()
    hf = "/hf/hub"
    model = a.model or glob.glob(f"{hf}/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/*")[0]
    rel = a.release or glob.glob(f"{hf}/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/*")[0]
    cfg = json.load(open(f"{model}/config.json"))["text_config"]
    ck = Ck(model)
    if a.dump_weight:
        name, path = a.dump_weight.split(":")
        W = exl3_weight(ck, name)
        W.cpu().numpy().astype(np.float32).tofile(path)
        print(f"{name}: W {tuple(W.shape)} -> {path}")
        return
    if not a.toks or not a.out:
        sys.exit("--toks and --out are required")
    toks = [int(t) for t in open(a.toks).readline().split()]
    T = len(toks)
    NL = a.layers or cfg["num_hidden_layers"]
    eps, hc_eps, iters = cfg["rms_norm_eps"], cfg["hc_eps"], cfg["hc_sinkhorn_iters"]
    ratios = cfg["compress_ratios"][: cfg["num_hidden_layers"]]
    kv_src, idx_src = cfg["kv_source_layer_ids"], cfg["index_source_layer_ids"]
    cand_src, cand_blocks, cand_bs = cfg["candidate_source_layer_id"], cfg["candidate_topk_blocks"], cfg[
        "candidate_block_size"]
    H, HD, WIN, IH, ID, TOPK = cfg["num_attention_heads"], cfg["head_dim"], cfg["sliding_window"], cfg[
        "index_n_heads"], cfg["index_head_dim"], cfg["index_topk"]
    G = cfg["o_groups"]
    limit = cfg["swiglu_limit"]
    dump = set(range(NL)) if a.dump == "all" else set() if a.dump == "none" else set(map(int, a.dump.split(",")))
    out = {"tokens": np.array(toks, dtype=np.int32)}
    t0 = time.time()

    meta = ds_meta.read(a.meta)
    comp_ids = meta["tmap"][np.array(toks)].astype(np.int64)
    eng = None if a.no_engram else EngramTables(rel, meta["layers"])

    pos = np.arange(T)
    inv_main, inv_comp = inv_freq(cfg, False), inv_freq(cfg, True)
    cs_main, cs_comp = cos_sin(inv_main, pos), cos_sin(inv_comp, pos)

    emb = ck.get("embed.weight")
    h = emb[torch.tensor(toks)].to(DEV).to(BF)[:, None, :].expand(T, 4, -1).contiguous()
    del emb
    pre_mix = torch.zeros(T, 4, device=DEV)
    pre_mix[:, 0] = 1
    pool, ikeys, topk, cands = {}, {}, None, None  # per KV source: pool rows / index keys
    for l in range(NL):
        tl = time.time()
        L = Layer(ck, cfg, l)
        ratio = ratios[l]
        # Engram
        if L.engram is not None and eng is not None:
            li = meta["layers"].index(l)
            ids = ds_meta.hashes(meta, li, comp_ids)
            e = eng.rows(l, ids)
            kv = lin(e, L.engram["wkv"])
            D = h.shape[-1]
            key, val = kv[:, : 4 * D].reshape(T, 4, D).to(F32), kv[:, 4 * D:].to(F32)
            hf = h.to(F32)
            wq = L.engram["q"] * L.engram["k"]
            rstd = torch.rsqrt(hf.square().mean(-1) + eps) * torch.rsqrt(key.square().mean(-1) + eps)
            dot = (hf * wq[None] * key).sum(-1) * rstd * (D ** -0.5)
            mag = torch.sqrt(torch.clamp(dot.abs(), min=1e-6))
            gate = torch.sigmoid(torch.where(dot >= 0, mag, -mag))
            h = (hf + gate[..., None] * val[:, None, :]).to(BF)
            if l in dump:
                out[f"engram_{l}"] = h.float().cpu().numpy()
        # ---- attention sublayer
        res = h
        a_pre, a_post, a_comb = hc_mix(h, *L.hc["attn"], iters, hc_eps, eps)
        x = rms(hc_pre(h, pre_mix), L.attn_norm, eps)
        cs = cs_comp if ratio else cs_main
        qr = rms(lin(x, L.wq_a), L.q_norm, eps)
        q = rope(lin(qr, L.wq_b).view(T, H, HD), cs)
        kvw = rope(rms(lin(x, L.wkv), L.kv_norm, eps), cs)  # [T, HD] window keys/values
        if ratio and l in kv_src:  # compressor -> pool rows and index keys
            n = T // ratio
            if ratio == 1:
                lat = rms(lin(x, L.comp["wkv"]), L.comp["norm"], eps)
            else:
                xf = x.to(F32)
                kvc = (xf @ L.comp["wkv"])[: n * ratio].view(n, ratio, HD)
                sc = (xf @ L.comp["wgate"])[: n * ratio].view(n, ratio, HD)
                lat = rms((kvc * torch.softmax(sc, dim=1)).sum(1).to(BF), L.comp["norm"], eps)
            cpos = np.arange(n) * ratio
            ccs = cos_sin(inv_comp, cpos)
            pool[l] = rope(lat, ccs)
            k = rms(lin(lat, L.idx["wk"]), L.idx["k_norm"], eps)
            ikeys[l] = rope(k, ccs)
        if ratio:
            src = max(s for s in kv_src if s <= l)
            prow = pool[src]
            clen = torch.tensor((pos + 1) // ratio, device=DEV)  # valid pool rows per query
            if l in idx_src:
                isrc = max(s for s in kv_src if s <= l)
                K_ = ikeys[isrc].to(F32)
                qi = rope(lin(qr, L.idx["wq_b"]).view(T, IH, ID), cs).to(F32)
                w = (x.to(F32) @ L.idx["wp"].T).to(BF).to(F32) * (ID ** -0.5 * IH ** -0.5)
                if T <= 4096:  # unchanged for the 2k / 4k panels
                    sc = torch.relu(torch.einsum("thd,nd->thn", qi, K_))
                    sc = (sc * w[:, :, None]).sum(1)  # [T, n]
                else:  # 1 Dec: [T, IH, n] fp32 is ~16 GiB at 16k (n = 4096): score 1,024 query rows at a time
                    sc = torch.empty(T, K_.shape[0], dtype=F32, device=DEV)
                    for r0 in range(0, T, 1024):
                        r1 = min(T, r0 + 1024)
                        sc[r0:r1] = (torch.relu(torch.einsum("thd,nd->thn", qi[r0:r1], K_)) * w[r0:r1, :, None]).sum(1)
                nn_ = K_.shape[0]
                ar = torch.arange(nn_, device=DEV)
                sc = torch.where(ar[None, :] < clen[:, None], sc, torch.tensor(-float("inf"), device=DEV))
                if cand_src < l and cands is not None:
                    sc = torch.where(cands[:, :nn_], sc, torch.tensor(-float("inf"), device=DEV))
                if l == cand_src:
                    pad = (-nn_) % cand_bs
                    scp = torch.cat([sc, torch.full((T, pad), -float("inf"), device=DEV)], 1)
                    bmax = scp.view(T, -1, cand_bs).amax(-1)
                    nb = bmax.shape[1]
                    last = (clen - 1) // cand_bs
                    pinned = torch.where(torch.arange(nb, device=DEV)[None] == last[:, None],
                                         torch.tensor(float("inf"), device=DEV), bmax)
                    order = torch.argsort(-pinned, dim=-1, stable=True)
                    rank = torch.argsort(order, dim=-1)
                    keep = (rank < min(cand_blocks, nb)) & (bmax > -float("inf"))
                    cands = keep.repeat_interleave(cand_bs, dim=1)[:, :nn_]
                kk = min(TOPK, T // ratio)
                sel = torch.sort(torch.topk(sc, kk, dim=-1).indices, dim=-1).values
                topk = torch.where(sel < clen[:, None], sel, torch.tensor(-1, device=DEV))
                if l in dump:
                    out[f"topk_{l}"] = topk.cpu().numpy().astype(np.int32)
            o = torch.empty(T, H, HD, dtype=BF, device=DEV)
            for q0 in range(0, T, 256):
                q1 = min(T, q0 + 256)
                qq = q[q0:q1].to(F32) * HD ** -0.5  # [t, H, HD]
                # window keys: positions max(0, p-127)..p
                wlo = max(0, q0 - WIN + 1)
                wk = kvw[wlo:q1].to(F32)  # [w, HD]
                ws = torch.einsum("thd,wd->thw", qq, wk)
                wp = torch.arange(wlo, q1, device=DEV)
                qp = torch.arange(q0, q1, device=DEV)
                wm = (wp[None, :] <= qp[:, None]) & (wp[None, :] > qp[:, None] - WIN)
                ws = torch.where(wm[:, None, :], ws, torch.tensor(-float("inf"), device=DEV))
                tk = topk[q0:q1]
                g = prow[tk.clamp(min=0)].to(F32)  # [t, k, HD]
                ps = torch.einsum("thd,tkd->thk", qq, g)
                ps = torch.where((tk >= 0)[:, None, :], ps, torch.tensor(-float("inf"), device=DEV))
                allsc = torch.cat([ws, ps, L.sink[None, :, None].expand(q1 - q0, H, 1)], -1)
                p = torch.softmax(allsc, -1)
                nw = ws.shape[-1]
                oo = torch.einsum("thw,wd->thd", p[..., :nw], wk) + torch.einsum("thk,tkd->thd", p[..., nw:-1], g)
                o[q0:q1] = oo.to(BF)
        else:
            o = torch.empty(T, H, HD, dtype=BF, device=DEV)
            for q0 in range(0, T, 256):
                q1 = min(T, q0 + 256)
                qq = q[q0:q1].to(F32) * HD ** -0.5
                wlo = max(0, q0 - WIN + 1)
                wk = kvw[wlo:q1].to(F32)
                ws = torch.einsum("thd,wd->thw", qq, wk)
                wp = torch.arange(wlo, q1, device=DEV)
                qp = torch.arange(q0, q1, device=DEV)
                wm = (wp[None, :] <= qp[:, None]) & (wp[None, :] > qp[:, None] - WIN)
                ws = torch.where(wm[:, None, :], ws, torch.tensor(-float("inf"), device=DEV))
                allsc = torch.cat([ws, L.sink[None, :, None].expand(q1 - q0, H, 1)], -1)
                p = torch.softmax(allsc, -1)
                o[q0:q1] = torch.einsum("thw,wd->thd", p[..., :-1], wk).to(BF)
        o = rope(o, cs, inverse=True)  # [T, H, HD]
        og = o.view(T, G, (H // G) * HD)
        oa = torch.cat([lin(og[:, gi], L.wo_a[gi]) for gi in range(G)], -1)  # [T, G * o_lora]
        att = lin(oa, L.wo_b)
        h = hc_expand(att, res, a_post, a_comb)
        # ---- FFN sublayer
        res = h
        f_pre, f_post, f_comb = hc_mix(h, *L.hc["ffn"], iters, hc_eps, eps)
        x = rms(hc_pre(h, a_pre), L.ffn_norm, eps)
        s = torch.sqrt(torch.nn.functional.softplus(x.to(F32) @ L.gate_w.T))
        inds = torch.topk(s + L.gate_b, cfg["num_experts_per_tok"], dim=-1).indices
        wts = torch.gather(s, 1, inds)
        wts = wts / (wts.sum(-1, keepdim=True) + 1e-20) * cfg["routed_scaling_factor"]
        y = torch.zeros(T, x.shape[-1], dtype=F32, device=DEV)
        for e in torch.unique(inds).tolist():
            rows, slot = (inds == e).nonzero(as_tuple=True)
            w1, w3, w2 = L.expert(e)
            xe = x[rows]
            act = (swiglu(lin(xe, w1), lin(xe, w3), limit) * wts[rows, slot][:, None]).to(BF)
            y.index_add_(0, rows, lin(act, w2).to(F32))
            del w1, w3, w2
        w1, w3, w2 = L.shared
        y = (y + lin(swiglu(lin(x, w1), lin(x, w3), limit).to(BF), w2).to(F32)).to(BF)
        h = hc_expand(y, res, f_post, f_comb)
        pre_mix = f_pre
        if l in dump:
            out[f"h_{l}"] = h.float().cpu().numpy()
            out[f"pre_{l}"] = pre_mix.cpu().numpy()
        del L
        # 1 Dec: MemAvailable fell ~2.5-4 GiB a layer (the 2k and 4k panels were stopped by the 8 GiB floor at layers
        # 29-31): close this layer's shards (Ck.release), collect, and return the allocator's cached blocks
        ck.release()
        if DEV == "cuda":
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
        rss, avail = proc_kb("/proc/self/status", "VmRSS") // 1024, proc_kb("/proc/meminfo", "MemAvailable") // 1048576
        print(f"layer {l} ({ratio}) {time.time() - tl:.1f}s; cuda alloc {torch.cuda.memory_allocated() >> 20 if DEV == 'cuda' else 0} MiB, reserved "
              f"{torch.cuda.memory_reserved() >> 20 if DEV == 'cuda' else 0} MiB, rss {rss} MiB, MemAvailable {avail} GiB", flush=True)
    if NL == cfg["num_hidden_layers"]:
        x = rms(hc_pre(h, pre_mix), ck.get("norm.weight").to(DEV), eps)
        keep = a.keep or T
        Wh = exl3_weight(ck, "head")
        lg = x[-keep:].to(F32) @ Wh
        out["logits"] = lg.cpu().numpy()
        top = lg[-1].topk(8)
        print("last position top-8:", top.indices.tolist(), [round(v, 2) for v in top.values.tolist()])
        greedy = lg.argmax(-1).cpu().numpy()
        nxt = np.array(toks[T - keep + 1:])
        print(f"teacher-forced top-1 agreement with the next token: {(greedy[:-1] == nxt).mean():.3f}")
        lp = torch.log_softmax(lg[:-1], -1)
        nll = -lp[torch.arange(keep - 1), torch.tensor(nxt, device=DEV)].mean().item()
        print(f"NLL {nll:.4f}")
    np.savez(a.out, **out)
    print(f"wrote {a.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
