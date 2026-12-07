# Vision for Inkling 2 Mini (model_type inkling2_loop) in inferd-spark (2026-11-26). Same interface as vision_qwen.py.
# The vision tower is a PE-style ViT (23 layers, width 1024, 16 heads, 2-D axial RoPE, a CLS token per image, layer
# scale) over 20 px native patches, then a 2x2 merge projector (4096 -> gelu -> 2304). Reference: vLLM nightly's
# vllm/models/inkling2/{processing.py, nvidia/vision.py, nvidia/ops/vision.py} (same rounding points) and transformers
# 5.23's models/inkling2 (eager modules). Differences from Qwen:
#   - no resize: each image is padded (pixel value -1) to a multiple of 40 px and every 40x40 cell is one decoder token
#     (a 2x2 group of 20 px patches), so a W x H image costs ceil(W/40) * ceil(H/40) tokens;
#   - the prompt carries `<|content_image|>` followed by one `<|unused_200054|>` per image token (the chat template
#     emits one pad; it is expanded here, as vLLM's processor does);
#   - the language model uses plain 1-D positions (image tokens are ordinary positions): mrope None, rope_delta 0;
#   - image features replace the *normalised* token embeddings (they bypass embed_norm, as in vLLM and transformers).
# Returns (tokens, embeds bytes bf16 [n_image_tokens, 2304], None, 0); image pad ids are replaced by content-keyed ids
# >= vocab (vision_common.image_keys) so the prefix cache tells different images apart.
import collections
import hashlib
import json
import math
import os
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from safetensors import safe_open
from transformers import AutoTokenizer

from vision_common import Budget, image_identity, image_keys, load_image

IMAGE_MARKER_ID = 200005  # <|content_image|>
IMAGE_PAD_ID = 200054     # <|unused_200054|>
CELL = 40                 # pixels per decoder token side (native_patch_size 20 x adapter_merge_size 2)
_CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
_CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
_PROC_CLIP_STD = (0.26862954, 0.2613026, 0.2757771)  # the processor's float32-rounded constants (vLLM gather_patches)


def _bf(x):
    return x.to(torch.bfloat16).float()


try:  # in-place 2-D RoPE on the q and k thirds of qkv (the torch path below costs ~6x more in elementwise kernels)
    import triton
    import triton.language as tl

    @triton.jit
    def _rope_kernel(qkv_ptr, cos_ptr, sin_ptr, stride, HEADS: tl.constexpr, HALF: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        h = tl.program_id(1)
        j = tl.arange(0, HALF)
        c = tl.load(cos_ptr + row * HALF + j)
        s = tl.load(sin_ptr + row * HALF + j)
        for which in range(2):  # q, then k
            base = qkv_ptr + row * stride + which * HEADS * 2 * HALF + h * 2 * HALF + 2 * j
            e = tl.load(base).to(tl.float32)
            o = tl.load(base + 1).to(tl.float32)
            tl.store(base, (e * c - o * s).to(tl.bfloat16))
            tl.store(base + 1, (o * c + e * s).to(tl.bfloat16))
    _HAVE_TRITON = True
except Exception:  # pragma: no cover
    _HAVE_TRITON = False


class Vision:
    concurrent = True  # serve.py skips its global lock: the tower + feature cache are locked here
    def __init__(self, model_dir):
        raw = json.load(open(f"{model_dir}/config.json"))
        vc = raw["vision_config"]
        self.vc = vc
        self.p, self.m = vc["native_patch_size"], vc["adapter_merge_size"]
        assert self.p * self.m == CELL
        self.width, self.heads = vc["hidden_size"], vc["num_attention_heads"]
        self.hd = self.width // self.heads
        self.eps = vc["layer_norm_eps"]
        self.g = vc["posemb_grid_size"]
        self.nl = vc["num_hidden_layers"]
        tc = raw.get("text_config", raw)
        self.vocab = tc["vocab_size"]  # 201024 (padded); the engine treats ids >= unpadded (200058) as image rows
        self.dev = torch.device("cuda")
        t0 = time.time()
        idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
        files = sorted({f for k, f in idx.items() if k.startswith("model.visual.")})
        w = {}
        for fn in files:
            with safe_open(f"{model_dir}/{fn}", framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        w[k.removeprefix("model.visual.")] = f.get_tensor(k).to(self.dev, torch.bfloat16)
        if len(w) != 422:
            raise ValueError(f"expected 422 model.visual.* tensors, found {len(w)}")
        e = "backbone.embeddings."
        self.w_patch = w[e + "patch_embedding.weight"]                       # [1024, 1200], features (py, px, c)
        self.pos_grid = w[e + "position_embedding"].view(self.g, self.g, -1)  # [32, 32, 1024]
        self.cls = _bf(w[e + "class_embedding"].float() + w[e + "cls_position_embedding"].float()).to(torch.bfloat16)
        self.ln_pre = (w["backbone.ln_pre.weight"], w["backbone.ln_pre.bias"])
        self.layers = []
        for i in range(self.nl):
            L = f"backbone.layers.{i}."
            a = L + "self_attn."
            self.layers.append(dict(
                ln1=(w[L + "ln_1.weight"], w[L + "ln_1.bias"]), ln2=(w[L + "ln_2.weight"], w[L + "ln_2.bias"]),
                qkv_w=torch.cat([w[a + "q_proj.weight"], w[a + "k_proj.weight"], w[a + "v_proj.weight"]]).contiguous(),
                qkv_b=torch.cat([w[a + "q_proj.bias"], w[a + "k_proj.bias"], w[a + "v_proj.bias"]]).contiguous(),
                o_w=w[a + "out_proj.weight"], o_b=w[a + "out_proj.bias"],
                fc_w=w[L + "mlp.c_fc.weight"], fc_b=w[L + "mlp.c_fc.bias"],
                pr_w=w[L + "mlp.c_proj.weight"], pr_b=w[L + "mlp.c_proj.bias"],
                g1=w[L + "ls_1.gamma"], g2=w[L + "ls_2.gamma"]))
        self.proj_in, self.proj_out = w["proj_in.weight"], w["proj_out.weight"]
        # rope: 16 frequencies 10000^(-d/64), d = 0, 4, ..; pairs 0..15 rotate by x + 1, pairs 16..31 by y + 1 (CLS: 0)
        self.inv_freq = torch.tensor([10000.0 ** (-d / self.hd) for d in range(0, self.hd, 4)], dtype=torch.float32,
                                     device=self.dev)
        self.mean = torch.tensor(_CLIP_MEAN, dtype=torch.float32, device=self.dev)
        self.std = torch.tensor(_CLIP_STD, dtype=torch.float32, device=self.dev)
        self.pstd = torch.tensor(_PROC_CLIP_STD, dtype=torch.float32, device=self.dev)
        self.tok = AutoTokenizer.from_pretrained(model_dir)
        if self.tok.convert_tokens_to_ids("<|unused_200054|>") != IMAGE_PAD_ID:
            raise ValueError("tokenizer: <|unused_200054|> is not id 200054")
        self.prep_digest = hashlib.sha256(json.dumps({"processor": "inkling2-cell40-pad-1-clip-pe", "vision": vc,
                                                      "vocab": self.vocab, "image_token": IMAGE_PAD_ID},
                                                     sort_keys=True).encode()).digest()
        try:
            from profiles.inkling import Inkling
            self.profile = Inkling()
        except Exception:
            self.profile = None
        from PIL import Image
        self.encode([Image.new("RGB", (80, 80), (128, 128, 128))])  # warm-up: Triton JIT + cuBLAS/flash handles
        torch.cuda.synchronize()
        print(f"vision: Inkling 2 tower loaded in {time.time() - t0:.1f}s ({len(w)} tensors)", flush=True)
        self.stats = {"images": 0, "encode_s": 0.0, "tokens": 0}
        self.lock = threading.Lock()
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        self.fcap = int(os.environ.get("VISION_FEAT_CACHE_MB", "1024")) << 20

    # ---- the tower ----
    def _ln(self, x, wb):
        return F.layer_norm(x, (self.width,), wb[0], wb[1], self.eps)

    def _patches(self, img):
        """PIL RGB -> (bf16 [rows*cols*4, 1200] native patches in token-then-2x2 order, rows, cols)."""
        a = torch.from_numpy(np.asarray(img, dtype=np.uint8).copy()).to(self.dev)  # [H, W, 3]
        H, W, _ = a.shape
        rows, cols = math.ceil(H / CELL), math.ceil(W / CELL)
        x = torch.full((rows * CELL, cols * CELL, 3), -1.0, dtype=torch.float32, device=self.dev)
        x[:H, :W] = a.float()
        # raw -> CLIP-normalised (rounded to bf16) -> [-1, 1], each op separately in fp32 (vLLM gather_patches)
        x = _bf((x / 255.0 - self.mean) / self.pstd)
        x = 2.0 * (x * self.std + self.mean) - 1.0
        p, m = self.p, self.m
        x = x.view(rows, m, p, cols, m, p, 3).permute(0, 3, 1, 4, 2, 5, 6)  # [rows, cols, my, mx, py, px, c]
        return x.reshape(rows * cols * m * m, p * p * 3).to(torch.bfloat16), rows, cols

    def _embed(self, patches, rows, cols):
        """-> bf16 [1 + rows*cols*4, 1024] (CLS first), positions (y+1, x+1) int [N, 2] (CLS (0, 0))."""
        m = self.m
        Hn, Wn = rows * m, cols * m
        pe = F.linear(patches, self.w_patch)  # bf16
        # position embedding: the 32x32 grid resized bilinearly (align_corners False) to the native grid, rounded to bf16
        grid = self.pos_grid.permute(2, 0, 1)[None].float()
        pos = F.interpolate(grid, size=(Hn, Wn), mode="bilinear", align_corners=False)[0].permute(1, 2, 0)
        ty = torch.arange(rows, device=self.dev).view(rows, 1, 1, 1)
        tx = torch.arange(cols, device=self.dev).view(1, cols, 1, 1)
        my = torch.arange(m, device=self.dev).view(1, 1, m, 1)
        mx = torch.arange(m, device=self.dev).view(1, 1, 1, m)
        y = (ty * m + my).expand(rows, cols, m, m).reshape(-1)
        x = (tx * m + mx).expand(rows, cols, m, m).reshape(-1)
        h = _bf(pe.float() + _bf(pos[y, x]))
        h = torch.cat([self.cls[None].float(), h]).to(torch.bfloat16)
        yx = torch.stack([torch.cat([y.new_zeros(1), y + 1]), torch.cat([x.new_zeros(1), x + 1])], 1)
        return h, yx

    def _rope(self, yx):
        q = self.hd // 4  # 16
        ang_x = yx[:, 1:2].float() * self.inv_freq  # [N, 16]
        ang_y = yx[:, 0:1].float() * self.inv_freq
        ang = torch.cat([ang_x, ang_y], 1)  # [N, 32] pair angles
        assert ang.shape[1] == 2 * q
        return ang.cos().contiguous(), ang.sin().contiguous()  # [N, 32]

    def _rope_qkv(self, qkv, cos, sin):
        """In place on bf16 [N, 3 * width]: interleaved pairs of q and k rotated (fp32 math, bf16 out, as vLLM)."""
        N = qkv.shape[0]
        if _HAVE_TRITON and os.environ.get("VISION_ROPE", "triton") == "triton":
            _rope_kernel[(N, self.heads)](qkv, cos, sin, qkv.stride(0), HEADS=self.heads, HALF=self.hd // 2)
            return
        t = qkv[:, :2 * self.width].float().view(N, 2, self.heads, self.hd // 2, 2)
        e, o = t[..., 0], t[..., 1]
        c, s = cos[:, None, None, :], sin[:, None, None, :]
        qkv[:, :2 * self.width] = torch.stack([e * c - o * s, o * c + e * s], -1).view(N, 2 * self.width).to(torch.bfloat16)

    def _encode_one(self, img):
        patches, rows, cols = self._patches(img)
        h, yx = self._embed(patches, rows, cols)
        h = self._ln(h, self.ln_pre)
        cos, sin = self._rope(yx)
        N = h.shape[0]
        for L in self.layers:
            n = self._ln(h, L["ln1"])
            qkv = F.linear(n, L["qkv_w"], L["qkv_b"])
            self._rope_qkv(qkv, cos, sin)
            qkv = qkv.view(N, 3, self.heads, self.hd)
            qh, kh, vh = (qkv[:, i].transpose(0, 1)[None] for i in range(3))
            o = F.scaled_dot_product_attention(qh, kh, vh, scale=self.hd ** -0.5)
            o = F.linear(o[0].transpose(0, 1).reshape(N, self.width), L["o_w"], L["o_b"])
            # bf16 ops compute in fp32 and round once: h = bf16(h + bf16(o * gamma)), vLLM's rounding points
            h = h + o * L["g1"]
            n = self._ln(h, L["ln2"])
            u = F.linear(F.gelu(F.linear(n, L["fc_w"], L["fc_b"])), L["pr_w"], L["pr_b"])
            h = h + u * L["g2"]
        pooled = h[1:].reshape(rows * cols, self.m * self.m * self.width)
        return F.linear(F.gelu(F.linear(pooled, self.proj_in)), self.proj_out), (rows, cols)

    @torch.inference_mode()
    def encode(self, images):
        """PIL RGB images -> (bf16 [sum tokens, 2304] on the GPU, [(rows, cols)])."""
        feats, grids = [], []
        for img in images:
            f, g = self._encode_one(img)
            feats.append(f)
            grids.append(g)
        return torch.cat(feats), grids

    # ---- the prompt ----
    @torch.inference_mode()
    def prepare(self, messages, tools=None, **template_kw):
        """OpenAI chat messages with image parts -> (tokens, embeds bytes, None, 0). template_kw is what serve.py passes
        after PROFILE.template_kwargs; the profile's prompt() suffix (thinking off opens the reply as text) is applied
        here, since serve.py's image path returns before it."""
        images, msgs, budget = [], [], Budget()
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        u = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                        images.append(load_image(u, budget))
                        parts.append({"type": "image"})
                    elif p.get("type") == "image":
                        images.append(load_image(p.get("image") or p.get("url"), budget))
                        parts.append({"type": "image"})
                    else:
                        parts.append(p)
                m = dict(m, content=parts)
            msgs.append(m)
        text = self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                            **template_kw)
        if self.profile is not None:
            text = self.profile.prompt(text, template_kw, tools)
        ids = self.tok.encode(text, add_special_tokens=False)
        pads = [i for i, t in enumerate(ids) if t == IMAGE_PAD_ID]
        if len(pads) != len(images):
            raise ValueError(f"{len(pads)} image placeholders in the rendered prompt for {len(images)} images")
        # tower features kept by image identity (LRU, VISION_FEAT_CACHE_MB; 2026-11-26): an agent re-sends every earlier
        # image each turn, and only new images run the tower. Only the tower + cache are locked (serve.py runs prepare
        # concurrently for this module: `concurrent`).
        grids = [(math.ceil(im.size[1] / CELL), math.ceil(im.size[0] / CELL)) for im in images]
        idents = [image_identity(images[k], (1,) + grids[k], self.prep_digest) for k in range(len(images))]
        t0 = time.time()
        with self.lock:
            todo = [k for k in range(len(images)) if idents[k] not in self.fcache]
            if todo:
                feats, g2 = self.encode([images[k] for k in todo])
                if [tuple(x) for x in g2] != [grids[k] for k in todo]:
                    raise RuntimeError("vision_ink: encoder grid differs from the prompt grid")
                f = feats.contiguous().view(torch.uint16).cpu().numpy().astype("<u2")
                o = 0
                for k in todo:
                    n = grids[k][0] * grids[k][1]
                    self.fcache[idents[k]] = f[o:o + n]
                    self.fbytes += f[o:o + n].nbytes
                    o += n
                while self.fbytes > self.fcap and len(self.fcache) > len(images):
                    _, old = self.fcache.popitem(last=False)
                    self.fbytes -= old.nbytes
            for k in range(len(images)):
                self.fcache.move_to_end(idents[k])
            parts = [self.fcache[idents[k]] for k in range(len(images))]
        emb = b"".join(x.tobytes() for x in parts)
        self.stats["images"] += len(images)
        self.stats["tower_runs"] = self.stats.get("tower_runs", 0) + len(todo)
        self.stats["encode_s"] += time.time() - t0
        tokens, prev = [], 0
        for k, (i, (rows, cols)) in enumerate(zip(pads, grids)):
            tokens += ids[prev:i]
            tokens += image_keys(idents[k], rows * cols, self.vocab)
            prev = i + 1
        tokens += ids[prev:]
        self.stats["tokens"] += sum(x.shape[0] for x in parts)
        return tokens, emb, None, 0
