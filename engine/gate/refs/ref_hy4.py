"""ref_hy4.py: layer-streaming Hy4-flash reference over TensorFold's MLX 4-bit checkpoint (2026-11-20, thread 2).

Runs transformers' own HYV4Flash modules (modeling_hy_v4_flash.py, copied into flash-hy4/hy4-ref) on CPU, one
decoder layer at a time: build the layer on the meta device, dequantise its tensors from the MLX checkpoint (mlx
affine, group 64; Engram tables group 32), run every sequence through it, drop it. Engram tables (~160 M rows a
layer) are never dequantised whole: the hashed rows are read on demand through mx.load's lazy arrays.
The reference therefore sees exactly the 4-bit weights the engine will, so the gate measures the engine only.

  python ref_hy4.py logits MODEL TOKS OUT.bin     # TOKS: one line per sequence, space-separated token ids
  python ref_hy4.py make MODEL TOKS B T           # B sequences of T tokens from the tokenizer (chat-free text)
HY4_LAYERS=n truncates to the first n layers (+ the same head), HY4_DTYPE=float32|bfloat16 (default float32: GLM-5.3-Flash showed TF32/bf16 references disagree with themselves).
Output: per sequence the last row's fp32 logits, the same layout as inferd's ref_logits.py (`compare-bin`).
"""
import gc, json, os, sys, time, types
import numpy as np
import torch
import mlx.core as mx

HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.environ.get("HY4_REF_SRC", os.path.join(HERE, "..", "hy4-ref"))


def import_modeling():
    """Load the HYV4Flash files as a transformers sub-package (they use relative imports)."""
    import importlib.util, transformers
    pkg = "transformers.models.hy_v4_flash_ref"
    if pkg in sys.modules:
        return sys.modules[pkg + ".modeling_hy_v4_flash"]
    m = types.ModuleType(pkg); m.__path__ = [REF]; sys.modules[pkg] = m
    for name in ("configuration_hy_v4_flash", "modeling_hy_v4_flash"):
        spec = importlib.util.spec_from_file_location(f"{pkg}.{name}", os.path.join(REF, name + ".py"))
        mod = importlib.util.module_from_spec(spec); sys.modules[spec.name] = mod; spec.loader.exec_module(mod)
    return sys.modules[pkg + ".modeling_hy_v4_flash"]


class Ckpt:
    def __init__(self, path):
        self.path = path
        idx = json.load(open(os.path.join(path, "model.safetensors.index.json")))["weight_map"]
        self.where = idx
        cfg = json.load(open(os.path.join(path, "config.json")))
        self.q = cfg.get("quantization", {})
        self.files = {}

    def raw(self, key):
        f = self.where[key]
        if f not in self.files:
            self.files[f] = mx.load(os.path.join(self.path, f))  # lazy: nothing is read until evaluated
        return self.files[f][key]

    def has(self, key):
        return key in self.where

    def qparams(self, base):
        o = self.q.get(base, {})
        return o.get("group_size", self.q.get("group_size", 64)), o.get("bits", self.q.get("bits", 4))

    def tensor(self, key, dtype):
        """A weight by its checkpoint name, dequantised to `dtype` when it has .scales/.biases."""
        base = key[: -len(".weight")] if key.endswith(".weight") else key
        w = self.raw(key)
        if w.dtype == mx.uint32 and self.has(base + ".scales"):
            gs, bits = self.qparams(base)
            w = mx.dequantize(w, self.raw(base + ".scales"), self.raw(base + ".biases"), group_size=gs, bits=bits)
        t = torch.from_numpy(np.array(w.astype(mx.float32)))
        return t.to(dtype)

    def rows(self, key, ids, dtype):
        """Rows `ids` (1-D int64 tensor) of a quantised embedding table, dequantised."""
        base = key[: -len(".weight")]
        gs, bits = self.qparams(base)
        i = mx.array(ids.numpy().astype(np.int64))
        w = mx.dequantize(self.raw(key)[i], self.raw(base + ".scales")[i], self.raw(base + ".biases")[i],
                          group_size=gs, bits=bits)
        return torch.from_numpy(np.array(w.astype(mx.float32))).to(dtype)


def hf_to_ckpt(name, prefix):
    """HF parameter name (inside one decoder layer) -> TensorFold checkpoint name."""
    n = name
    for a, b in (("attn_hc.", "hc_attn_layer.hc_pre.hc_"), ("ffn_hc.", "hc_mlp_layer.hc_pre.hc_"),
                 ("self_attn.gate_proj.", "self_attn.linear_gate."), ("self_attn.sinks", "self_attn.learnable_sink_param")):
        if n.startswith(a) or n == a.rstrip("."):
            n = b + n[len(a):]
    return prefix + n


class LazyEngramEmbedding(torch.nn.Module):
    def __init__(self, ck, key, offsets, dtype):
        super().__init__()
        self.ck, self.key, self.offsets, self.dtype = ck, key, offsets, dtype

    def forward(self, hash_ids):
        flat = (hash_ids.clamp_min(0) + self.offsets).reshape(-1)
        uniq, inv = torch.unique(flat, return_inverse=True)
        e = self.ck.rows(self.key, uniq, torch.float32)[inv].reshape(*hash_ids.shape, -1)
        return e.masked_fill(hash_ids.unsqueeze(-1) < 0, 0.0)


def build_layer(M, cfg, ck, i, dtype, rotary):
    with torch.device("meta"):
        layer = M.HYV4FlashDecoderLayer(cfg, i)
        if layer.engram_layer is not None:  # never allocate the ~160 M-row table: rows are read on demand
            layer.engram_layer.multi_head_embedding.embedding = torch.nn.Identity()
    layer = layer.to_empty(device="cpu")
    prefix = f"model.layers.{i}."
    missing = []
    eng = layer.engram_layer
    for name, p in list(layer.named_parameters()) + list(layer.named_buffers()):
        if eng is not None and name.startswith("engram_layer.") and name in (
                "engram_layer.hash_multipliers",
                "engram_layer.head_vocab_sizes", "engram_layer.multi_head_embedding.offsets"):
            continue
        if "rotary_emb" in name:
            continue
        key = hf_to_ckpt(name, prefix)
        if not ck.has(key) and ck.has(key + ".weight"):  # stacked experts: a bare Parameter in HF, .weight in MLX
            key += ".weight"
        if not ck.has(key):
            missing.append(name); continue
        t = ck.tensor(key, p.dtype)
        if t.shape != p.shape:
            raise SystemExit(f"layer {i}: {name} shape {tuple(t.shape)} vs module {tuple(p.shape)}")
        p.data = t
    if missing:
        raise SystemExit(f"layer {i}: no checkpoint tensor for {missing}")
    a = layer.self_attn
    if a.compressed_indexer is not None:  # its own rotary: copy the shared one's buffers
        a.compressed_indexer.rotary_emb = rotary
    if eng is not None:
        eng.head_vocab_sizes = torch.tensor(eng.config_head_vocab_sizes)
        eng.hash_multipliers = eng.draw_hash_multipliers(int(eng.lookup_table.max()) + 1)
        off = torch.tensor([0] + eng.config_head_vocab_sizes[:-1]).cumsum(0)
        eng.multi_head_embedding = LazyEngramEmbedding(
            ck, prefix + "engram_layer.multi_head_embedding.embedding.weight", off, dtype)
    if dtype != torch.float32:  # bf16 run: the HC mixes, sinks, indexer keys and router bias stay fp32 as in HF
        keep = ("attn_hc.", "ffn_hc.", "sinks", "intra_group_ape", "key_value_projection", "key_gate_projection",
                "key_norm.", "e_score_correction_bias")
        for n, p in layer.named_parameters():
            if not any(k in n for k in keep):
                p.data = p.data.to(dtype)
    layer.eval()
    return layer


def logits(model_dir, toks_path, out_path):
    M = import_modeling()
    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    dtype = getattr(torch, os.environ.get("HY4_DTYPE", "float32"))
    ck = Ckpt(model_dir)
    full = M.HYV4FlashConfig.from_dict(json.load(open(os.path.join(model_dir, "config.json"))))
    cfg = full.get_text_config()
    cfg._attn_implementation = "eager"
    L = int(os.environ.get("HY4_LAYERS", cfg.num_hidden_layers))
    seqs = [[int(x) for x in l.split()] for l in open(toks_path) if l.strip()]
    torch.set_grad_enabled(False)
    rotary = M.HYV4FlashRotaryEmbedding(cfg)
    emb = ck.tensor("model.embed_tokens.weight", dtype)
    states, aux = [], []
    for s in seqs:
        ids = torch.tensor([s])
        x = emb[ids]
        pos = torch.arange(len(s)).view(1, 1, -1).expand(3, 1, -1)
        mk = dict(config=cfg, inputs_embeds=x, attention_mask=None, cache=None, position_ids=pos[0],
                  allow_is_causal_skip=False)
        masks = {"indexed_attention": create_causal_mask(**mk),
                 "sliding_attention": create_sliding_window_causal_mask(**mk)}
        pe = {lt: rotary(x, position_ids=pos, layer_type=lt) for lt in rotary.layer_types}
        # build_ngram_tokens without a model instance: the token and the max_ngram-1 before it, pad-filled
        cols = [ids]
        for off in range(1, cfg.engram_max_ngram_size):
            prev = torch.nn.functional.pad(ids, (off, 0), value=cfg.engram_pad_id)[:, : ids.shape[1]]
            cols.append(prev)
        ng = torch.stack(cols, dim=-1)
        states.append(x.unsqueeze(2).expand(-1, -1, cfg.hc_mult, -1).contiguous())
        aux.append(dict(masks=masks, pe=pe, pos=pos, ng=ng, em=torch.ones_like(ids, dtype=torch.bool)))
    del emb; gc.collect()
    t0 = time.time()
    for i in range(L):
        layer = build_layer(M, cfg, ck, i, dtype, rotary)
        lt = layer.attention_type
        for k in range(len(seqs)):
            a = aux[k]
            states[k] = layer(states[k], attention_mask=a["masks"][lt], position_embeddings=a["pe"][lt],
                              position_ids=a["pos"], indexer_position_ids=a["pos"], ngram_tokens=a["ng"],
                              engram_mask=a["em"])
            if os.environ.get("HY4_DUMP"):
                np.save(f"{os.environ['HY4_DUMP']}/l{i:02d}_s{k}.npy", states[k][0].float().numpy())
        print(f"layer {i:2d} ({lt}{', engram' if layer.engram_layer is not None else ''}) "
              f"{time.time() - t0:.0f} s", flush=True)
        del layer; ck.files.clear(); gc.collect()
    head = M.HYV4FlashHyperHead(cfg)
    head.hc_fn.data = ck.tensor("model.hc_head.hc_head_fn", torch.float32)
    head.hc_base.data = ck.tensor("model.hc_head.hc_head_base", torch.float32)
    head.hc_scale.data = ck.tensor("model.hc_head.hc_head_scale", torch.float32)
    nw = ck.tensor("model.norm.weight", torch.float32)
    lm = ck.tensor("lm_head.weight", torch.float32)  # lm_head in fp32 (config)
    with open(out_path, "wb") as f:
        for k in range(len(seqs)):
            h = head(states[k][:, -1:]).float()[0, 0]
            h = h * torch.rsqrt(h.square().mean() + cfg.rms_norm_eps) * nw
            z = (lm @ h).numpy().astype(np.float32)
            f.write(z.tobytes())
            print(f"seq {k}: top-5 {np.argsort(-z)[:5].tolist()}", flush=True)
    print(f"done: {len(seqs)} sequences, {L} layers in {time.time() - t0:.0f} s")


if __name__ == "__main__":
    if sys.argv[1] == "logits":
        logits(*sys.argv[2:5])
    elif sys.argv[1] == "make":
        from transformers import AutoTokenizer
        mdir, out, B, T = sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5])
        tok = AutoTokenizer.from_pretrained(mdir)
        src = open(os.environ.get("HY4_CORPUS", os.path.join(REF, "modeling_hy_v4_flash.py"))).read()
        ids = tok(src)["input_ids"]
        with open(out, "w") as f:
            for b in range(B):
                f.write(" ".join(map(str, ids[b * 997: b * 997 + T])) + "\n")
