#!/usr/bin/env python3
"""dsv41_ref.py: layer-streaming reference for DeepSeek-V4.1-Flash (oQ4e MLX checkpoints, all 384 experts).

20 Nov 2026: REAP (expert-pruned) checkpoints are refused (user rule); Engram rows can be read straight from the
checkpoint's own tables (--engram local, the default when the tables are in the shards, e.g. on a 512 GB Mac).

Produces, for a short token batch, the logits and the hyper-connection streams after every layer, from the same
safetensors the engine loads, holding one layer's weights at a time (the whole model plus Engram is ~325 GiB).

The layer math is NOT reimplemented here: it is imported from one of two independent MLX ports, so the same run with
`--impl vlm` and `--impl omlx` cross-checks them against each other:
  vlm   mlx_vlm.models.deepseek_v41 (mlx-vlm PR 2569). Activation fake-quant switchable (--fakequant on|off).
  omlx  omlx.patches.deepseek_v41 (oMLX 0.7.4, the tool that wrote the oQ checkpoints). Always fake-quantizes (FP8
        activations into every MXFP linear, FP8 window KV, FP4 compressed KV / indexer q,k): compare it with
        `--impl vlm --fakequant on`.
Both import cleanly in one venv with mlx-vlm and oMLX 0.7.4. This file only does weight streaming, the cross-layer handoff,
Engram table access, and the dumps.

Usage (one model-loading process per machine; see dsv41_ref_README.md):
  dsv41_ref.py --model DIR --tokens FILE --out OUT.npz [--layers N] [--start-layer S --input IN.npz]
               [--engram HOST:PORT,HOST:PORT | --engram-off] [--engram-small FILE] [--meta DIR]
               [--impl vlm|omlx] [--fakequant on|off] [--chunk N] [--dump-layers] [--dump-topk] [--all-logits]
  dsv41_ref.py --model DIR --prompt "text" ...        (tokenizes; B = 1, BOS prepended)
  dsv41_ref.py --compare A.npz B.npz                    (per-key cosine / max |diff| / top-1 agreement)
  dsv41_ref.py --check-avail --model DIR                (which layers are fully downloaded)

Tokens file: first line "B T", then B lines of T token ids.
Output npz: tokens [B,T]; logits [B,T|1,V] f32 (when every layer ran); with --dump-layers: embed [B,T,H],
  h_<L> [B,T,4,H] (streams after layer L), pre_<L> [B,T,4] (the FFN pre-mix layer L hands to L+1: the next
  attention input is sum_s pre[s]*h[s]), engram_<L> [B,T,4,H] (streams after layer L's Engram, before its HC);
  with --dump-topk: topk_<L> [B,T,K] int32 (selected compressed rows, -1 = none) for index-source layers;
  meta: JSON string. Hidden states are stored as f32 (bf16 values widened exactly).
"""
import argparse
import gc
import json
import os
import re
import socket
import struct
import sys
import time
from types import SimpleNamespace

import numpy as np

# ---------------------------------------------------------------------------------------------------------------------
# Checkpoint access: exact byte ranges, one tensor at a time (no lazy whole-shard loads).

_NP = {"BF16": np.uint16, "F16": np.float16, "F32": np.float32, "U32": np.uint32, "U8": np.uint8, "I32": np.int32,
       "I64": np.int64, "U16": np.uint16, "I8": np.int8}


class Store:
    """Tensor name -> (file, dtype, shape, absolute byte range) for every complete safetensors file given."""

    def __init__(self):
        self.t = {}

    def add_file(self, path):
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            h = json.loads(f.read(n))
        h.pop("__metadata__", None)
        for k, v in h.items():
            a, b = v["data_offsets"]
            self.t[k] = (path, v["dtype"], tuple(v["shape"]), 8 + n + a, 8 + n + b)

    def add_dir(self, d, pattern=r".*\.safetensors$"):
        for fn in sorted(os.listdir(d)):
            if re.match(pattern, fn) and not fn.endswith(".part"):
                try:
                    self.add_file(os.path.join(d, fn))
                except Exception as e:  # a file still being written
                    print(f"[store] skip {fn}: {e}", file=sys.stderr)

    def __contains__(self, k):
        return k in self.t

    def shape(self, k):
        return self.t[k][2]

    def load(self, k):
        import mlx.core as mx
        path, dt, shape, a, b = self.t[k]
        with open(path, "rb") as f:
            f.seek(a)
            buf = f.read(b - a)
        arr = np.frombuffer(buf, dtype=_NP[dt]).reshape(shape)
        x = mx.array(arr)
        return x.view(mx.bfloat16) if dt == "BF16" else x


def layer_keys(names, i):
    p = f"language_model.layers.{i}."
    return sorted(k for k in names if k.startswith(p))


# ---------------------------------------------------------------------------------------------------------------------
# Engram rows from the table server (tools/ple_serverd.cc --tensor language_model.layers.L.engram.embed):
# request [u32 n][u32 W=256][i32 ids[n]] -> n*128 B packed 4-bit, then n*16 B scales (bf16 x8), n*16 B biases.

class RemoteTable:
    W = 256

    def __init__(self, hostport, rows):
        host, port = hostport.rsplit(":", 1)
        self.addr, self.rows, self.sock = (host, int(port)), rows, None
        self.nreq, self.nrows, self.secs = 0, 0, 0.0

    def _conn(self):
        if self.sock is None:
            self.sock = socket.create_connection(self.addr, timeout=120)
            self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        return self.sock

    def _recv(self, n):
        out, s = bytearray(n), self._conn()
        mv, got = memoryview(out), 0
        while got < n:
            k = s.recv_into(mv[got:], n - got)
            if k == 0:
                raise ConnectionError("table server closed the connection")
            got += k
        return bytes(out)

    def fetch(self, ids):
        """ids: int array (any shape) -> (weight u32 [n,32], scales u16 [n,8], biases u16 [n,8]) for unique ids."""
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        if ids.size == 0:
            return (np.zeros((0, self.W // 8), np.uint32), np.zeros((0, self.W // 32), np.uint16),
                    np.zeros((0, self.W // 32), np.uint16))
        if ids.size and (ids.min() < 0 or ids.max() >= self.rows):
            raise ValueError(f"Engram id outside the table ({ids.min()}..{ids.max()}, rows {self.rows})")
        t0 = time.time()
        ws, ss, bs = [], [], []
        for s0 in range(0, ids.size, 1 << 20):
            part = ids[s0:s0 + (1 << 20)].astype(np.int32)
            n = part.size
            self._conn().sendall(struct.pack("<II", n, self.W) + part.tobytes())
            raw = self._recv(n * (self.W // 2 + 2 * (self.W // 32) * 2))
            w = n * self.W // 2
            g = n * (self.W // 32) * 2
            ws.append(np.frombuffer(raw[:w], np.uint32).reshape(n, self.W // 8))
            ss.append(np.frombuffer(raw[w:w + g], np.uint16).reshape(n, self.W // 32))
            bs.append(np.frombuffer(raw[w + g:], np.uint16).reshape(n, self.W // 32))
        self.nreq += 1
        self.nrows += ids.size
        self.secs += time.time() - t0
        return np.concatenate(ws), np.concatenate(ss), np.concatenate(bs)


class LocalTable:
    """Engram rows read from the checkpoint's own affine 4-bit g32 table (no server): one pread per row and part."""
    W = 256

    def __init__(self, store, layer):
        p = f"language_model.layers.{layer}.engram.embed."
        self.parts = [store.t[p + k] for k in ("weight", "scales", "biases")]
        self.rows = self.parts[0][2][0]
        self.fds = [os.open(t[0], os.O_RDONLY) for t in self.parts]
        self.nreq, self.nrows, self.secs = 0, 0, 0.0

    def fetch(self, ids):
        ids = np.ascontiguousarray(ids, dtype=np.int64).reshape(-1)
        if ids.size and (ids.min() < 0 or ids.max() >= self.rows):
            raise ValueError(f"Engram id outside the table ({ids.min()}..{ids.max()}, rows {self.rows})")
        t0 = time.time()
        out = []
        for (path, dt, shape, a, b), fd in zip(self.parts, self.fds):
            rb = (b - a) // shape[0]
            buf = bytearray(ids.size * rb)
            for i, r in enumerate(ids):
                buf[i * rb:(i + 1) * rb] = os.pread(fd, rb, a + int(r) * rb)
            out.append(np.frombuffer(bytes(buf), _NP[dt]).reshape(ids.size, shape[1]))
        self.nreq += 1
        self.nrows += ids.size
        self.secs += time.time() - t0
        return out[0], out[1], out[2]


def make_table_module(table):
    """An nn.Module with no parameters that stands in for Engram.embed (vlm and omlx call embed(ids))."""
    import mlx.core as mx
    import mlx.nn as nn

    class RemoteEmbedding(nn.Module):
        def __init__(self):
            super().__init__()
            object.__setattr__(self, "_table", table)

        def __call__(self, ids):
            host = np.asarray(ids, dtype=np.int64)
            uniq, inv = np.unique(host.reshape(-1), return_inverse=True)
            w, s, b = self._table.fetch(uniq)
            rows = mx.dequantize(mx.array(w), mx.array(s).view(mx.bfloat16), mx.array(b).view(mx.bfloat16),
                                 group_size=32, bits=4, mode="affine", dtype=mx.bfloat16)
            return rows[mx.array(inv.astype(np.int32))].reshape(*host.shape, RemoteTable.W)

    return RemoteEmbedding()


# ---------------------------------------------------------------------------------------------------------------------
# Helpers

def set_module(root, path, module):
    parent, parts = root, path.split(".")
    for p in parts[:-1]:
        parent = parent[int(p)] if isinstance(parent, list) else getattr(parent, p)
    if isinstance(parent, list):
        parent[int(parts[-1])] = module
    else:
        setattr(parent, parts[-1], module)


def get_module(root, path):
    m = root
    for p in path.split("."):
        m = m[int(p)] if isinstance(m, list) else getattr(m, p)
    return m


def read_tokens(path):
    with open(path) as f:
        b, t = map(int, f.readline().split())
        rows = [list(map(int, f.readline().split())) for _ in range(b)]
    if any(len(r) != t for r in rows):
        raise ValueError("token rows must all have T ids")
    return np.array(rows, dtype=np.int64)


def kv_sources(cfg_t):
    return set(cfg_t["kv_source_layer_ids"])


def valid_start(cfg_t, s):
    """A run may start at layer s only if no layer >= s reads compressed state from a layer < s."""
    if s == 0:
        return True
    ratios, srcs = cfg_t["compress_ratios"], kv_sources(cfg_t)
    return ratios[s] == 0 or s in srcs


# ---------------------------------------------------------------------------------------------------------------------
# The two layer implementations. Each exposes: build(i) -> block, run(block, i, h, pre, row_state, s, e, hashes)

_VLM_RENAME = [(r"^ffn\.experts\.w1\.", "ffn.switch_mlp.gate_proj."), (r"^ffn\.experts\.w3\.", "ffn.switch_mlp.up_proj."),
               (r"^ffn\.experts\.w2\.", "ffn.switch_mlp.down_proj."),
               (r"^ffn\.shared_experts\.w1\.", "ffn.shared_experts.gate_proj."),
               (r"^ffn\.shared_experts\.w3\.", "ffn.shared_experts.up_proj."),
               (r"^ffn\.shared_experts\.w2\.", "ffn.shared_experts.down_proj.")]


def vlm_name(rel):
    for a, b in _VLM_RENAME:
        rel = re.sub(a, b, rel)
    return rel


def _FP8Input(inner, fq):
    import mlx.nn as nn

    class FP8Input(nn.Module):
        def __init__(self):
            super().__init__()
            self.inner = inner

        def __call__(self, x, *args, **kw):
            return self.inner(fq(x), *args, **kw)

    return FP8Input()


class VlmImpl:
    name = "vlm"

    def __init__(self, raw, n_experts, engram_on, fakequant, token_map):
        import mlx.core as mx
        import mlx_vlm.models.deepseek_v41.fakequant as FQ
        import mlx_vlm.models.deepseek_v41.language as V
        from mlx_vlm.models.deepseek_v41.config import ModelConfig
        from mlx_vlm.models.deepseek_v41.engram import EngramLayout, NgramHashState
        FQ.DISABLE = not fakequant
        self.mx, self.V, self.FQ, self.fakequant = mx, V, FQ, fakequant
        self.cfg = ModelConfig.from_dict(raw)
        self.cfg.n_routed_experts = n_experts
        self.layout = EngramLayout.from_config(self.cfg) if engram_on else None
        self.hasher = NgramHashState(self.cfg, self.layout, token_map=token_map) if self.layout else None
        self.eps = self.cfg.rms_norm_eps

    def hashes(self, ids_row):
        """[1,T] ids -> [1,T,n_engram_layers,24] int64."""
        st = SimpleNamespace(engram=None)
        return self.hasher(self.mx.array(ids_row), 0, st)

    def new_row_state(self):
        return SimpleNamespace(cache=self.V.DeepseekV41Cache(self.cfg.num_hidden_layers), handoff={})

    def build(self, i, qmods, tensors, tables):
        import mlx.nn as nn
        from mlx_vlm.models.switch_layers import QuantizedSwitchLinear
        mx, V = self.mx, self.V
        blk = V.DeepseekV41Block(self.cfg, i, self.layout)
        for rel, spec in qmods.items():
            path = vlm_name(rel + ".")[:-1]
            old = get_module(blk, path)
            gs, bits, mode = spec.get("group_size", 32), spec["bits"], spec["mode"]
            if old.weight.ndim == 3:
                e, o, k = old.weight.shape
                new = QuantizedSwitchLinear(k, o, e, bias=False, group_size=gs, bits=bits, mode=mode)
            else:
                o, k = old.weight.shape
                new = nn.QuantizedLinear(k, o, bias=False, group_size=gs, bits=bits, mode=mode)
            set_module(blk, path, new)
        w = {}
        for rel, x in tensors.items():
            if rel.startswith("engram.embed."):
                continue
            if rel == "attn.wo_a.weight":
                x = x.reshape(self.cfg.o_groups, self.cfg.o_lora_rank, -1)
            elif rel == "ffn.gate.weight":
                x = x.astype(mx.float32)
            w[vlm_name(rel)] = x
        if blk.engram is not None:
            blk.engram.embed = make_table_module(tables[i])
        blk.load_weights(list(w.items()), strict=True)
        mx.eval(blk.parameters())
        if self.fakequant:
            # The official 1017 Attention.forward rounds o through FP8 (blocks of 32, ue8m0) before wo_a; mlx-vlm
            # PR 2569 omits it, oMLX has it. With it, vlm and omlx agree at the fake-quant noise floor.
            blk.attn.wo_a = _FP8Input(blk.attn.wo_a, self.FQ.fake_quant_fp8_ue8m0)
        return blk

    def run(self, blk, i, h, pre, rs, ck, s, hash_c):
        cache = rs.cache
        cache.offset = s
        for k in self.V.DeepseekV41Cache.HANDOFF:
            setattr(cache, k, rs.handoff.get((ck, k)))
        eng = None
        if blk.engram is not None:
            h = blk.engram(h, hash_c[:, :, blk.engram.layer_hash_index, :], None)
            eng = h
        h, pre = blk(h, pre, None, cache)
        for k in self.V.DeepseekV41Cache.HANDOFF:
            rs.handoff[(ck, k)] = getattr(cache, k)
        topk = cache.topk_idxs if (blk.attn.indexer is not None) else None
        return h, pre, eng, topk

    def finish_layer(self, rs, i):
        c = rs.cache  # drop this layer's private state (window ring, compressor tail); handoffs stay referenced
        c.window[i] = c.kv_state[i] = c.score_state[i] = None

    def final(self, h, pre, norm_w, head_w):
        mx = self.mx
        x = self.V.DeepseekV41Block.hc_pre(h, pre)
        x = mx.fast.rms_norm(x, norm_w, self.eps)
        return x.astype(mx.float32) @ head_w.astype(mx.float32).T


class OmlxImpl:
    name = "omlx"

    def __init__(self, raw, n_experts, engram_on, fakequant, token_map):
        import mlx.core as mx
        import omlx.patches.deepseek_v41.language as L
        from omlx.patches.deepseek_v41.cache import DeepseekV41Cache
        from omlx.patches.deepseek_v41.config import ModelConfig
        from omlx.patches.deepseek_v41.engram import NgramHash
        if not fakequant:
            raise SystemExit("--impl omlx always fake-quantizes (packed FP8/FP4 KV); use --fakequant on")
        self.mx, self.L, self.Cache = mx, L, DeepseekV41Cache
        self.cfg = ModelConfig.from_dict(raw)
        self.cfg.n_routed_experts = n_experts
        self.cfg.a8_prefill = False
        if not engram_on:
            self.cfg.engram_layer_ids = ()
        self.hasher = NgramHash(self.cfg, token_map) if engram_on else None

    def hashes(self, ids_row):
        hashes, _ = self.hasher(ids_row)
        return self.mx.array(hashes)  # [1,T,n_layers,24]

    def new_row_state(self):
        return SimpleNamespace(cache={}, shared={})

    def build(self, i, qmods, tensors, tables):
        from omlx.patches.deepseek_v41.quantization import QuantizedProjection
        mx = self.mx
        blk = self.L.Block(self.cfg, i)
        for rel, spec in qmods.items():
            set_module(blk, rel, QuantizedProjection(tensors[rel + ".weight"], tensors[rel + ".scales"],
                                                     biases=tensors.get(rel + ".biases"), **spec))
        w = [(k, v) for k, v in tensors.items() if not k.startswith("engram.embed.")]
        if "engram" in blk:
            blk.engram.embed = make_table_module(tables[i])
        blk.load_weights(w, strict=True)
        mx.eval(blk.parameters())
        return blk

    def run(self, blk, i, h, pre, rs, ck, s, hash_c):
        mx, c = self.mx, self.cfg
        item = rs.cache.get(i)
        if item is None:
            item = rs.cache[i] = self.Cache(c.compress_ratios[i] if i in c.kv_source_layers else 0)
        shared = rs.shared.setdefault(ck, {})
        eng = None
        if "engram" in blk:
            ix = list(c.engram_layer_ids).index(i)
            h = blk.engram(h, hash_c[:, :, ix], None)
            eng = h
        h, pre = blk(h, pre, item, shared, s, None)
        item[0] = mx.array([s + h.shape[1]], mx.int32)
        from omlx.patches.deepseek_v41.quantization import pack_activation
        for slot in range(1, 7):  # as LanguageModel._forward: empty slots become empty packed arrays
            if item[slot] is None:
                width = c.index_head_dim if slot == 3 else c.head_dim
                empty = mx.zeros((1, 0, width), h.dtype)
                if slot == 1:
                    empty = pack_activation(empty)
                elif slot == 2:
                    empty = pack_activation(empty, 4, 16, True)
                elif slot == 3:
                    empty = pack_activation(empty, 4)
                item[slot] = mx.zeros((1, 0), mx.int64) if slot == 6 else empty
        topk = shared.get("idx") if i in c.index_source_layers else None
        return h, pre, eng, topk

    def finish_layer(self, rs, i):
        item = rs.cache.get(i)
        if item is not None and i not in self.cfg.kv_source_layers:
            rs.cache.pop(i)

    def final(self, h, pre, norm_w, head_w):
        mx, L = self.mx, self.L
        x = L.norm(L.hc_pre(h, pre), norm_w, self.cfg.norm_eps)
        return x.astype(mx.float32) @ head_w.astype(mx.float32).T


# ---------------------------------------------------------------------------------------------------------------------

def load_token_map(meta_dir, tok_dir):
    """The compressed Engram token map (129,280 -> 99,092), built from tokenizer.json once and cached as JSON."""
    cached = os.path.join(meta_dir, "engram_token_map.json")
    if os.path.exists(cached):
        return json.load(open(cached))
    from tokenizers import Tokenizer
    from mlx_vlm.models.deepseek_v41.engram import build_compressed_token_map as vlm_map
    tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
    m, n = vlm_map(tok)
    try:  # second opinion: oMLX's builder must give the identical map
        from omlx.patches.deepseek_v41.engram import build_compressed_token_map as omlx_map
        from transformers import PreTrainedTokenizerFast
        m2 = omlx_map(PreTrainedTokenizerFast(tokenizer_file=os.path.join(tok_dir, "tokenizer.json")))
        m2 = m2[0] if isinstance(m2, tuple) else m2
        print(f"[engram] token map: vlm {n} ids, omlx agrees: {list(m2) == list(m)}")
    except Exception as e:
        print(f"[engram] omlx token-map cross-check skipped: {e}")
    try:
        json.dump(m, open(cached, "w"))
    except OSError:
        pass
    return m


def run(a):
    import mlx.core as mx

    meta_dir = a.meta or a.model
    cfg_path = os.path.join(a.model, "config.json")
    if not os.path.exists(cfg_path):
        cfg_path = os.path.join(meta_dir, "config.json")
    raw = json.load(open(cfg_path))
    tc = raw["text_config"]
    n_layers = tc["num_hidden_layers"]
    tok_dir = a.model if os.path.exists(os.path.join(a.model, "tokenizer.json")) else meta_dir
    qspec = raw.get("omlx_deepseek_v41", {}).get("quantized_modules", {})

    engram_on = not a.engram_off
    if engram_on and not a.engram:
        a.engram = "local"

    def open_store():
        """Model shards, plus any *.safetensors in --meta as fallbacks (e.g. norm.safetensors, engram-small)."""
        st = Store()
        if meta_dir != a.model:
            st.add_dir(meta_dir)
        if a.engram_small:
            st.add_file(a.engram_small)
        st.add_dir(a.model, r"model-.*\.safetensors$|model\.safetensors$")
        return st

    store = open_store()

    # tokens
    if a.prompt is not None:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
        ids = tok.encode(a.prompt, add_special_tokens=False).ids
        bos = tok.token_to_id("<｜begin▁of▁sentence｜>")
        tokens = np.array([([bos] if bos is not None and not a.no_bos else []) + ids], dtype=np.int64)
    else:
        tokens = read_tokens(a.tokens)
    B, T = tokens.shape
    chunk = a.chunk or T
    chunks = [(s, min(s + chunk, T)) for s in range(0, T, chunk)]

    stop = min(a.layers or n_layers, n_layers)
    start = a.start_layer
    if not valid_start(tc, start):
        raise SystemExit(f"--start-layer {start}: layers >= {start} read compressed KV from an earlier source; start at "
                         f"0, 1, or a KV source {sorted(kv_sources(tc))}")

    # every needed tensor present?
    up = None
    ui = os.path.join(meta_dir, "upstream-index.json")
    if os.path.exists(os.path.join(a.model, "model.safetensors.index.json")):
        up = json.load(open(os.path.join(a.model, "model.safetensors.index.json")))["weight_map"]
    elif os.path.exists(ui):
        up = json.load(open(ui))["weight_map"]
    names = set(up) if up else set(store.t)
    need_layers = list(range(start, stop))
    need_logits = stop == n_layers and not a.no_logits

    def missing(i):
        ks = [k for k in layer_keys(names, i) if ".engram.embed." not in k and (engram_on or ".engram." not in k)]
        return [k for k in ks if k not in store]

    while True:
        miss = {i: missing(i) for i in need_layers}
        extra = [k for k in (["language_model.embed.weight"] if start == 0 else []) +
                 (["language_model.norm.weight", "language_model.head.weight"] if need_logits else []) if k not in store]
        if not any(miss.values()) and not extra:
            break
        first = next((i for i in need_layers if miss[i]), None)
        msg = f"missing tensors: first incomplete layer {first} ({len(miss[first]) if first is not None else 0} " \
              f"tensors, e.g. {(miss[first] or [''])[0] if first is not None else ''}); other: {extra[:3]}"
        if not a.wait:
            raise SystemExit(msg + "  (use --wait to poll, or --layers to stop earlier)")
        print("[wait]", msg, flush=True)
        time.sleep(60)
        store = open_store()

    n_experts = store.shape(f"language_model.layers.{need_layers[0]}.ffn.gate.weight")[0] if need_layers else \
        tc["n_routed_experts"]
    if n_experts != tc["n_routed_experts"]:
        raise SystemExit(f"{n_experts} experts in the files vs {tc['n_routed_experts']} in config: expert-pruned (REAP) "
                         "checkpoints are not allowed")
    token_map = load_token_map(meta_dir, tok_dir) if engram_on else None
    Impl = VlmImpl if a.impl == "vlm" else OmlxImpl
    impl = Impl(raw, n_experts, engram_on, a.fakequant == "on", token_map)
    print(f"[ref] impl={impl.name} fakequant={a.fakequant} engram={'on' if engram_on else 'off'} B={B} T={T} "
          f"chunks={len(chunks)} layers {start}..{stop - 1} experts={n_experts}", flush=True)

    tables = {}
    if engram_on:
        hosts = a.engram.split(",")
        eids = tc["engram_layer_ids"]
        if a.engram != "local" and len(hosts) != len(eids):
            raise SystemExit(f"--engram needs {len(eids)} host:port entries (layers {eids})")
        if a.engram == "local":
            for lid in eids:
                tables[lid] = LocalTable(store, lid)
        else:
            for lid, hp, rows in zip(eids, hosts, tc["engram_num_embeddings"]):
                tables[lid] = RemoteTable(hp, rows)

    out = {"tokens": tokens}
    meta = dict(impl=impl.name, fakequant=a.fakequant, engram=("off" if not engram_on else a.engram), model=a.model,
                layers=[start, stop], chunk=chunk, experts=n_experts, time=time.strftime("%Y-%m-%d %H:%M:%S"))

    # input streams
    if start == 0:
        emb = store.load("language_model.embed.weight")
        x0 = emb[mx.array(tokens)]
        mx.eval(x0)
        del emb
        hs = [mx.broadcast_to(x0[b:b + 1, :, None, :], (1, T, tc["hc_mult"], tc["hidden_size"])) for b in range(B)]
        pres = [mx.broadcast_to((mx.arange(tc["hc_mult"]) == 0).astype(mx.float32), (1, T, tc["hc_mult"]))
                for _ in range(B)]
        if a.dump_layers:
            out["embed"] = np.array(x0.astype(mx.float32))
        del x0
    else:
        if not a.input:
            raise SystemExit("--start-layer > 0 needs --input (an npz with h_<S-1> and pre_<S-1>)")
        z = np.load(a.input)
        if not np.array_equal(z["tokens"], tokens):
            raise SystemExit("--input was made from different tokens")
        src = start - 1 if a.input_layer is None else a.input_layer  # another layer's output = a synthetic input
        hs = [mx.array(z[f"h_{src}"][b:b + 1]).astype(mx.bfloat16) for b in range(B)]
        pres = [mx.array(z[f"pre_{src}"][b:b + 1]).astype(mx.float32) for b in range(B)]
        meta["input"] = f"{a.input}:h_{src}"
    hs = [mx.contiguous(h) for h in hs]

    hashes = None
    if engram_on:
        hashes = [impl.hashes(tokens[b:b + 1]) for b in range(B)]
        if a.impl == "omlx" or a.check_hash:
            # The two ports' hashes must agree bit for bit (4-grams, token map, pad, primes, PCG64 multipliers).
            try:
                other = (VlmImpl if a.impl == "omlx" else OmlxImpl)(raw, n_experts, True, True, token_map)
                same = all(np.array_equal(np.array(hashes[b]), np.array(other.hashes(tokens[b:b + 1]))) for b in range(B))
                print(f"[engram] vlm and omlx n-gram hash ids agree: {same}")
                meta["hash_agree"] = bool(same)
            except Exception as e:
                print(f"[engram] hash cross-check skipped: {e}")
    states = [impl.new_row_state() for _ in range(B)]

    t_all = time.time()
    for i in need_layers:
        t0 = time.time()
        pre_l = f"language_model.layers.{i}."
        keys = [k for k in layer_keys(store.t, i) if ".engram.embed." not in k and (engram_on or ".engram." not in k)]
        tensors = {k[len(pre_l):]: store.load(k) for k in keys}
        qmods = {n[len(pre_l):]: s for n, s in qspec.items() if n.startswith(pre_l)
                 and (engram_on or ".engram." not in n)}
        nbytes = sum(v.nbytes for v in tensors.values())
        t1 = time.time()
        blk = impl.build(i, qmods, tensors, tables)
        del tensors
        t2 = time.time()
        topks, engs = [], []
        for b in range(B):
            hb, pb, rs = hs[b], pres[b], states[b]
            outs_h, outs_p, outs_e, outs_k = [], [], [], []
            for ck, (s, e) in enumerate(chunks):
                hc = hb[:, s:e] if len(chunks) > 1 else hb
                pc = pb[:, s:e] if len(chunks) > 1 else pb
                hash_c = hashes[b][:, s:e] if hashes is not None else None
                h2, p2, eng, tk = impl.run(blk, i, hc, pc, rs, ck, s, hash_c)
                mx.eval(h2, p2)
                outs_h.append(h2)
                outs_p.append(p2)
                if eng is not None and a.dump_layers:
                    outs_e.append(np.array(eng.astype(mx.float32)))
                if tk is not None and a.dump_topk:
                    tk = np.array(tk).reshape(1, e - s, -1).astype(np.int32)
                    outs_k.append(tk)
            impl.finish_layer(rs, i)
            hs[b] = mx.concatenate(outs_h, axis=1) if len(outs_h) > 1 else outs_h[0]
            pres[b] = mx.concatenate(outs_p, axis=1) if len(outs_p) > 1 else outs_p[0]
            if outs_e:
                engs.append(np.concatenate(outs_e, axis=1))
            if outs_k:
                K = max(k.shape[-1] for k in outs_k)
                topks.append(np.concatenate([np.pad(k, ((0, 0), (0, 0), (0, K - k.shape[-1])), constant_values=-1)
                                             for k in outs_k], axis=1))
        if a.dump_layers:
            out[f"h_{i}"] = np.concatenate([np.array(h.astype(mx.float32)) for h in hs])
            out[f"pre_{i}"] = np.concatenate([np.array(p) for p in pres])
            if engs:
                out[f"engram_{i}"] = np.concatenate(engs)
        if topks:
            K = max(k.shape[-1] for k in topks)
            out[f"topk_{i}"] = np.concatenate([np.pad(k, ((0, 0), (0, 0), (0, K - k.shape[-1])), constant_values=-1)
                                               for k in topks])
        del blk
        gc.collect()
        mx.clear_cache()
        hf = np.array(hs[0][0, -1].astype(mx.float32))
        print(f"[layer {i:2d}] {nbytes / 2**30:5.2f} GiB read {t1 - t0:5.1f}s build {t2 - t1:4.1f}s run "
              f"{time.time() - t2:5.1f}s | last-token streams rms {np.sqrt((hf ** 2).mean(-1)).round(3).tolist()} "
              f"active {mx.get_active_memory() / 2**30:.1f} GiB", flush=True)

    for lid, t in tables.items():
        if t.nreq:
            print(f"[engram] layer {lid}: {t.nreq} requests, {t.nrows} rows, {t.secs:.2f} s")

    if need_logits:
        norm_w = store.load("language_model.norm.weight")
        head_w = store.load("language_model.head.weight")
        logits = []
        for b in range(B):
            h, p = (hs[b], pres[b]) if a.all_logits else (hs[b][:, -1:], pres[b][:, -1:])
            lg = impl.final(h, p, norm_w, head_w)
            mx.eval(lg)
            logits.append(np.array(lg))
        out["logits"] = np.concatenate(logits)
        del head_w
        try:
            from tokenizers import Tokenizer
            tok = Tokenizer.from_file(os.path.join(tok_dir, "tokenizer.json"))
        except Exception:
            tok = None
        for b in range(B):
            lg = out["logits"][b, -1]
            top = np.argsort(-lg)[:8]
            p = np.exp(lg[top] - lg.max())
            p = p / np.exp(lg - lg.max()).sum()
            ctx = tok.decode(tokens[b, -24:].tolist()) if tok else ""
            print(f"[logits] row {b}: ...{ctx!r}")
            print("          next: " + ", ".join(f"{(tok.decode([int(t)]) if tok else int(t))!r} {q:.3f}"
                                         for t, q in zip(top, p)))
    meta["seconds"] = round(time.time() - t_all, 1)
    out["meta"] = np.array(json.dumps(meta))
    np.savez(a.out, **out)
    print(f"[ref] wrote {a.out} ({', '.join(sorted(k for k in out if not k.startswith(('h_', 'pre_'))))}"
          f"{', h_/pre_ x%d' % len(need_layers) if a.dump_layers else ''}) in {meta['seconds']} s")


# ---------------------------------------------------------------------------------------------------------------------

def compare(pa, pb):
    A, Bz = np.load(pa), np.load(pb)
    for path, z in ((pa, A), (pb, Bz)):
        if "meta" in z:
            print(path, str(z["meta"]))
    keys = [k for k in A.files if k in Bz.files and k not in ("meta", "tokens")]
    order = lambda k: (0, -1) if k == "embed" else (2, 0) if k == "logits" else \
        (1, int(re.sub(r"\D", "", k) or 0), k)
    print(f"{'key':>12} {'cos(min row)':>12} {'cos(all)':>10} {'max|d|':>10} {'rel l2':>9}  notes (rows below cos "
          f"0.999 / 0.99: MoE routing flips make hidden-state differences bimodal per row)")
    for k in sorted(keys, key=order):
        x, y = A[k], Bz[k]
        if x.shape != y.shape:
            print(f"{k:>12} shape {x.shape} vs {y.shape}")
            continue
        if k.startswith("topk_"):
            agree = [len(set(r[r >= 0]) & set(q[q >= 0])) / len(set(r[r >= 0]) | set(q[q >= 0]))
                     if (r >= 0).any() or (q >= 0).any() else 1.0
                     for r, q in zip(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]))]
            print(f"{k:>12} selected-set Jaccard mean {np.mean(agree):.4f} min {np.min(agree):.4f}, rows differing "
                  f"{np.mean(np.array(agree) < 1):.3f}")
            continue
        x, y = x.astype(np.float64), y.astype(np.float64)
        flat_x, flat_y = x.reshape(x.shape[0] * x.shape[1], -1), y.reshape(y.shape[0] * y.shape[1], -1)
        num = (flat_x * flat_y).sum(-1)
        den = np.linalg.norm(flat_x, axis=-1) * np.linalg.norm(flat_y, axis=-1) + 1e-30
        cos_rows = num / den
        cos_all = (x * y).sum() / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-30)
        rel = np.linalg.norm(x - y) / (np.linalg.norm(y) + 1e-30)
        note = f"rows<.999 {np.mean(cos_rows < 0.999):.3f} <.99 {np.mean(cos_rows < 0.99):.3f}"
        if k == "logits":
            ta, tb = x.argmax(-1), y.argmax(-1)
            t5 = [len(set(np.argsort(-r)[:5]) & set(np.argsort(-q)[:5])) / 5
                  for r, q in zip(x.reshape(-1, x.shape[-1]), y.reshape(-1, y.shape[-1]))]
            note += f", top-1 agree {np.mean(ta == tb):.3f}, top-5 overlap {np.mean(t5):.3f}"
        print(f"{k:>12} {cos_rows.min():12.6f} {cos_all:10.6f} {np.abs(x - y).max():10.4g} {rel:9.2e}  {note}")


def check_avail(model, meta):
    raw = json.load(open(os.path.join(model if os.path.exists(os.path.join(model, "config.json")) else meta,
                                      "config.json")))
    n = raw["text_config"]["num_hidden_layers"]
    store = Store()
    if meta != model:
        store.add_dir(meta)
    store.add_dir(model, r"model-.*\.safetensors$|model\.safetensors$")
    up = json.load(open(os.path.join(meta, "upstream-index.json")))["weight_map"]
    ok = [i for i in range(n) if all(k in store for k in layer_keys(up, i) if ".engram." not in k)]
    print(f"complete layers ({len(ok)}/{n}): {ok}")
    for k in ("language_model.embed.weight", "language_model.norm.weight", "language_model.head.weight"):
        print(f"  {k}: {'yes' if k in store else 'no'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", help="checkpoint dir (safetensors shards; config/tokenizer may be in --meta)")
    ap.add_argument("--meta", help="dir with config.json, tokenizer.json, upstream-index.json, engram-small.safetensors "
                                   "(default: --model)")
    ap.add_argument("--tokens")
    ap.add_argument("--prompt", help="text to tokenize instead of --tokens (B = 1)")
    ap.add_argument("--no-bos", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--layers", type=int, help="stop after this many layers (run layers start..N-1)")
    ap.add_argument("--start-layer", type=int, default=0)
    ap.add_argument("--input", help="npz from an earlier --dump-layers run, for --start-layer")
    ap.add_argument("--input-layer", type=int, help="take h_/pre_ of this layer from --input (default start-1); "
                                                     "a unit-test input for a standalone layer")
    ap.add_argument("--engram", help="'local' (default: the checkpoint's own tables) or table servers, one HOST:PORT "
                                     "per Engram layer, in config order (1, 14)")
    ap.add_argument("--engram-off", action="store_true", help="skip Engram (structure tests only)")
    ap.add_argument("--engram-small", help="safetensors with the small engram tensors (wkv, q_weight, k_weight)")
    ap.add_argument("--impl", choices=["vlm", "omlx"], default="vlm")
    ap.add_argument("--fakequant", choices=["on", "off"], default="on",
                    help="QAT activation fake-quant (official semantics, default on); off = plain bf16 activations")
    ap.add_argument("--chunk", type=int, help="prefill chunk size (exercises chunk boundaries); default: whole T")
    ap.add_argument("--dump-layers", action="store_true")
    ap.add_argument("--dump-topk", action="store_true")
    ap.add_argument("--all-logits", action="store_true", help="logits for every position (default: last only)")
    ap.add_argument("--no-logits", action="store_true")
    ap.add_argument("--check-hash", action="store_true", help="also check vlm/omlx Engram hash ids agree")
    ap.add_argument("--wait", action="store_true", help="poll until the needed shards exist")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"))
    ap.add_argument("--check-avail", action="store_true")
    a = ap.parse_args()
    if a.compare:
        return compare(*a.compare)
    if a.check_avail:
        return check_avail(a.model, a.meta or a.model)
    if not a.model or not a.out or (a.tokens is None) == (a.prompt is None):
        ap.error("--model, --out and one of --tokens / --prompt are required")
    run(a)


if __name__ == "__main__":
    main()
