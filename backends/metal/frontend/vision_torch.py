"""Image input without MLX (DGX Spark: the front end runs in the vLLM image; lane nc-spark, 18 Dec 2026).

serve.py falls back to this module when `import vision` fails (vision.py imports MLX and mlx_vlm at module level). Only
Mistral NemoChonk is served this way so far: NemoChonkVisionTorch is vision.py's NemoChonkVision with the tower in
torch / CUDA, f32 by default as on the Mac (NC_VISION_BF16=1: bf16 linears; the residual stream stays f32).

Kept identical to vision.py (test_vision_torch.py compares the source of each by name, so the two cannot drift):
MAX_IMAGE_BYTES, MAX_IMAGE_PIXELS, _env_int, Budget, _decode_data_url, _read_image_data, _decode_image, load_image,
image_keys, _collect_images, and NemoChonkVision's grid, _rgb and pixels (image_identity is taken from vision.py's
source at import). prepare is NemoChonkVision.prepare with the tower calls batched (_encode_all).

Memory (the Spark's unified 128 GB is shared with the engine's KV pool):
  - one tower pass covers several images while their patches fit NC_VISION_PATCH_BUDGET (default 12,100: one
    1540 x 1540 image); linears run over the batch, attention per image (full attention within one image only);
  - torch.cuda.empty_cache() after each request's tower work; peak / active memory are reported by gpu_gib();
  - the image count per request is Budget's INFERD_IMAGE_MAX_COUNT (16), bytes / pixels as on the Mac."""
import base64, collections, contextlib, hashlib, json, os, threading, urllib.request

import numpy as np
from PIL import Image

import image_decode  # this directory (serve.py puts it on sys.path)

MAX_IMAGE_BYTES = 32 << 20
MAX_IMAGE_PIXELS = 64_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS


def _env_int(name, default):
    import os
    try:
        return int(os.environ.get(name) or default)
    except ValueError:
        return default


class Budget:
    """Per-request image limits (Codex review 2026-11-02, S06): image count, total decoded bytes and total pixels.
    INFERD_IMAGE_MAX_COUNT (16), INFERD_IMAGE_REQ_BYTES (64 MiB), INFERD_IMAGE_REQ_PIXELS (128 M)."""

    def __init__(self):
        self.count, self.bytes, self.pixels = 0, 0, 0
        self.max_count = _env_int("INFERD_IMAGE_MAX_COUNT", 16)
        self.max_bytes = _env_int("INFERD_IMAGE_REQ_BYTES", 64 << 20)
        self.max_pixels = _env_int("INFERD_IMAGE_REQ_PIXELS", 128_000_000)

    def add(self, n_bytes, n_pixels=0):
        self.count += n_bytes > 0
        self.bytes += n_bytes
        self.pixels += n_pixels
        if self.count > self.max_count:
            raise ValueError(f"too many images in one request (limit {self.max_count})")
        if self.bytes > self.max_bytes:
            raise ValueError(f"images exceed the per-request budget of {self.max_bytes >> 20} MiB")
        if self.pixels > self.max_pixels:
            raise ValueError(f"images exceed the per-request budget of {self.max_pixels:,} pixels")


def _decode_data_url(url, limit):
    head, sep, b64 = url.partition(",")
    if not sep:
        raise ValueError("malformed data: URL (no comma)")
    if not head.endswith(";base64"):
        raise ValueError("data: image URLs must be base64-encoded")
    # Reject before allocating the decoded copy: base64 is 4 characters per 3 bytes (plus padding/whitespace slack).
    if len(b64) > (limit + 2) // 3 * 4 + 1024:
        raise ValueError(f"image larger than {limit >> 20} MiB")
    try:
        return base64.b64decode("".join(b64.split()), validate=True)
    except (ValueError, base64.binascii.Error) as e:
        raise ValueError(f"invalid base64 image data: {e}") from None


def _read_image_data(url, budget):
    """Inline data: URLs always; http(s) only with INFERD_IMAGE_URLS=1; local paths only with INFERD_IMAGE_FILES=1.
    Both off by default: a caller-supplied path or URL let the server read local files or reach internal hosts
    (Codex review F12). `budget` (a Budget) enforces the per-request totals."""
    import os
    if not isinstance(url, str) or not url:
        raise ValueError("image must be a URL string")
    limit = MAX_IMAGE_BYTES
    if budget is not None:
        limit = min(limit, budget.max_bytes - budget.bytes)
        if limit <= 0:
            raise ValueError(f"images exceed the per-request budget of {budget.max_bytes >> 20} MiB")
    if url.startswith("data:"):
        data = _decode_data_url(url, limit)
    elif url.startswith(("http://", "https://")):
        if os.environ.get("INFERD_IMAGE_URLS") != "1":
            raise ValueError("image URLs are disabled (send the image inline as a data: URL, or set INFERD_IMAGE_URLS=1)")
        with urllib.request.urlopen(url, timeout=30) as r:
            data = r.read(limit + 1)
    else:
        if os.environ.get("INFERD_IMAGE_FILES") != "1":
            raise ValueError("local image paths are disabled (send the image inline, or set INFERD_IMAGE_FILES=1)")
        with open(url.removeprefix("file://"), "rb") as f:
            data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"image larger than {limit >> 20} MiB" if limit == MAX_IMAGE_BYTES else
                         f"images exceed the per-request budget of {budget.max_bytes >> 20} MiB")
    return data


def _decode_image(data, budget):
    # Decoded only as PNG / JPEG / WebP / GIF, in a killable child process by default (image_decode.py; Codex review
    # 2026-11-04, R01): the data: URL's media type does not restrict the decoder, the allowlist does.
    remaining = None if budget is None else budget.max_pixels - budget.pixels
    try:
        img = image_decode.decode(data, MAX_IMAGE_PIXELS, remaining)
    except image_decode.DecodeError as e:
        if e.kind == "budget":
            raise ValueError(f"images exceed the per-request budget of {budget.max_pixels:,} pixels") from None
        raise ValueError(str(e)) from None
    w, h = img.size
    if budget is not None:
        budget.add(len(data), w * h)
    return img


def load_image(url, budget=None):
    return _decode_image(_read_image_data(url, budget), budget)


def image_keys(digest, n, vocab):
    """n prefix-cache key ids for one image, all in [vocab, vocab + 2^24): consecutive 24-bit pieces of a SHAKE-256
    stream over the image's full identity digest. The ids of an image of n >= 11 tokens carry 264 bits of the hash
    (two images share keys only if their 256-bit identities collide); a smaller image carries 24 * n bits (S06: the
    old scheme kept only a 24-bit residue for the whole image, whatever its size)."""
    stream = hashlib.shake_256(b"inferd-image-keys-v2" + digest).digest(3 * n)
    return [vocab + int.from_bytes(stream[3 * i:3 * i + 3], "little") for i in range(n)]


def _collect_images(messages, budget):
    """Decoded images in message / part order (the order templates emit their placeholders)."""
    images = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            for p in c:
                if p.get("type") == "image_url":
                    images.append(load_image(p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"], budget))
                elif p.get("type") == "image":
                    images.append(load_image(p.get("image") or p.get("url"), budget))
    return images


def _tower_tensors(model_dir, prefixes):
    """{name: torch tensor} for every tensor under the prefixes, read with safetensors (no pickle, no code)."""
    import glob
    from safetensors import safe_open
    out = {}
    for f in sorted(glob.glob(os.path.join(model_dir, "*.safetensors"))):
        with safe_open(f, framework="pt") as s:
            for k in s.keys():
                if k.startswith(prefixes):
                    out[k] = s.get_tensor(k).clone()
        # unified memory (DGX Spark): drop the shard's page cache, or it competes with the tower's cudaMalloc
        with contextlib.suppress(OSError, AttributeError):
            fd = os.open(f, os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
    return out


def _vision_src():
    """vision.py's text (read, never imported: it needs MLX). Missing -> ImportError, so serve.py answers "image input is
    unavailable here" instead of retrying the tower forever (0.8.0: the Spark frontend_nc shipped without vision.py and the
    FileNotFoundError left the tower in "retrying")."""
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vision.py")
    try:
        with open(path, encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        raise ImportError(f"vision_torch.py needs vision.py beside it ({path} is missing: an incomplete install)") from None


def _shared_from_vision(names):
    """Definitions copied from vision.py at import time by source (functions / methods named in `names`): used for
    image_identity, so this module cannot drift from it. Everything else copied here is checked by the test."""
    import ast
    src = _vision_src()
    tree = ast.parse(src)
    ns = {"hashlib": hashlib, "json": json, "np": np}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name in names:
            exec(compile(ast.Module(body=[node], type_ignores=[]), "vision.py", "exec"), ns)  # noqa: S102 (our own file)
    return ns


image_identity = _shared_from_vision({"image_identity"})["image_identity"]


class NemoChonkVisionTorch:
    """vision.py's NemoChonkVision (see its docstring for the tower), the tower in torch on CUDA."""
    needs_render = True
    IMG, BREAK, END = 10, 12, 13
    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, model_dir, encode):
        import torch
        self.torch = torch
        raw = json.load(open(f"{model_dir}/config.json"))
        vc = raw["vision_config"]
        ti = vc.get("tekken_image") or {}
        self.encode_text = encode
        self.vocab = raw["vocab_size"]
        self.p = int(ti.get("image_patch_size", vc.get("patch_size", 14)))
        self.m = int(ti.get("spatial_merge_size", vc.get("spatial_merge_size", 2)))
        self.max_side = int(ti.get("max_image_size", vc.get("max_image_size", 1540)))
        self.D, self.heads, self.nl = vc["hidden_size"], vc["num_attention_heads"], vc["num_hidden_layers"]
        self.hd = self.D // self.heads
        self.theta = float(vc.get("rope_theta", 10000.0))
        if vc.get("mm_projector_id") != "patch_merge" or not vc.get("add_pre_mm_projector_layer_norm", False):
            raise ValueError("nemochonk vision: expected the patch_merge projector with a pre-projector norm")
        if vc.get("adapter_bias"):
            raise ValueError("nemochonk vision: adapter biases are not implemented")
        self.gelu_tanh = bool(vc.get("projector_gelu_tanh_approximate", False))
        pre = ("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.", "vision_language_adapter.")
        w = _tower_tensors(model_dir, pre)
        if not w:
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        if not torch.cuda.is_available():
            raise RuntimeError("nemochonk vision (torch): no CUDA device in this process (start the front end with the GPU)")
        self.dev = torch.device("cuda")
        self.dt = torch.bfloat16 if os.environ.get("NC_VISION_BF16") == "1" else torch.float32
        torch.cuda.reset_peak_memory_stats()
        bf = lambda k: w[k].to(self.dev, self.dt)  # noqa: E731
        cw = bf("vision_encoder.patch_conv.weight")
        self.w_patch = cw.reshape(cw.shape[0], -1)
        self.ln_pre = w["vision_encoder.ln_pre.weight"].to(self.dev, torch.float32)
        self.layers = []
        for i in range(self.nl):
            L = f"vision_encoder.transformer.layers.{i}."
            self.layers.append(dict(
                an=w[L + "attention_norm.weight"].to(self.dev, torch.float32),
                fn=w[L + "ffn_norm.weight"].to(self.dev, torch.float32),
                qkv=torch.cat([bf(L + "attention.wq.weight"), bf(L + "attention.wk.weight"), bf(L + "attention.wv.weight")]),
                wo=bf(L + "attention.wo.weight"),
                w13=torch.cat([bf(L + "feed_forward.w1.weight"), bf(L + "feed_forward.w3.weight")]),
                w2=bf(L + "feed_forward.w2.weight")))
        self.pre_norm = w["pre_mm_projector_norm.weight"].to(self.dev, torch.float32)
        self.merge_w = bf("patch_merger.merging_layer.weight")
        self.w_in, self.w_out = bf("vision_language_adapter.w_in.weight"), bf("vision_language_adapter.w_out.weight")
        del w
        f = 1.0 / (self.theta ** (np.arange(0, self.hd, 2, dtype=np.float32) / self.hd))
        self.f_row, self.f_col = f[::2].astype(np.float32), f[1::2].astype(np.float32)
        self.prep_digest = hashlib.sha256(json.dumps({"processor": "mistral-common-1.13.1-cv2-cubic", "vision": vc,
                                                      "vocab": self.vocab}, sort_keys=True).encode()).digest()
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        self.fcap = _env_int("INFERD_VISION_FEATURE_CACHE_MIB", 256) << 20
        self.patch_budget = _env_int("NC_VISION_PATCH_BUDGET", 12100)
        self.lock = threading.Lock()
        self.taps = {}
        self.weights_gib = torch.cuda.memory_allocated() / 2 ** 30
        torch.cuda.empty_cache()

    # ---- preprocessing: vision.py NemoChonkVision's, verbatim (test_vision_torch.py) ----
    def grid(self, img):
        """(w_tokens, h_tokens) of the merged token grid."""
        w, h = img.size
        r = max(h / self.max_side, w / self.max_side)
        if r > 1:
            w, h = max(round(w / r), 1), max(round(h / r), 1)
        c = self.p * self.m
        return (w - 1) // c + 1, (h - 1) // c + 1

    @staticmethod
    def _rgb(img):
        if img.mode == "RGB":
            return img
        if img.mode != "RGBA":
            img = img.convert("RGBA")
        bg = Image.new("RGBA", img.size, "WHITE")
        bg.paste(img, (0, 0), img)
        return bg.convert("RGB")

    def pixels(self, img):
        import cv2
        wt, ht = self.grid(img)
        c = self.p * self.m
        a = cv2.resize(np.array(self._rgb(img), dtype=np.float32), (wt * c, ht * c), interpolation=cv2.INTER_CUBIC)
        a = np.divide(a, np.float32(255.0), dtype=np.float32)
        a = (a - np.asarray(self.MEAN, np.float32)) / np.asarray(self.STD, np.float32)
        return a.astype(np.float32), wt, ht  # [H, W, 3]

    # ---- the tower (torch) ----
    def gpu_gib(self):
        t = self.torch
        return {"active": round(t.cuda.memory_allocated() / 2 ** 30, 3), "peak": round(t.cuda.max_memory_allocated() / 2 ** 30, 3),
                "cache": round((t.cuda.memory_reserved() - t.cuda.memory_allocated()) / 2 ** 30, 3),
                "weights": round(self.weights_gib, 3)}

    @staticmethod
    def _rms(x, w, eps=1e-5):
        return x * (x.pow(2).mean(-1, keepdim=True) + eps).rsqrt() * w

    def _encode_batch(self, imgs):
        """One tower pass over several images (patches concatenated; attention per image). -> [(feats [n, D_lm], (wt, ht))]"""
        torch = self.torch
        F = torch.nn.functional
        p, D, H, hd, m = self.p, self.D, self.heads, self.hd, self.m
        xs, angs, spans, grids = [], [], [], []
        n0 = 0
        for img in imgs:
            a, wt, ht = self.pixels(img)
            Hp, Wp = ht * m, wt * m
            xs.append(a.reshape(Hp, p, Wp, p, 3).transpose(0, 2, 4, 1, 3).reshape(Hp * Wp, 3 * p * p))
            yy, xx = np.meshgrid(np.arange(Hp), np.arange(Wp), indexing="ij")
            angs.append(np.concatenate([yy.reshape(-1, 1) * self.f_row, xx.reshape(-1, 1) * self.f_col], 1).astype(np.float32))
            spans.append((n0, n0 + Hp * Wp))
            grids.append((wt, ht))
            n0 += Hp * Wp
        N = n0
        with torch.inference_mode():
            x = torch.from_numpy(np.concatenate(xs)).to(self.dev)
            h = (x.to(self.dt) @ self.w_patch.T).float()
            self.taps = {"patch_embeds": h}
            h = self._rms(h, self.ln_pre)
            ang = torch.from_numpy(np.concatenate(angs)).to(self.dev)
            cos, sin = ang.cos()[:, None, :], ang.sin()[:, None, :]

            def rope(t):  # [N, H, hd], interleaved pairs, rotated in f32
                t = t.float().reshape(N, H, hd // 2, 2)
                re, im = t[..., 0], t[..., 1]
                return torch.stack([re * cos - im * sin, re * sin + im * cos], -1).reshape(N, H, hd).to(self.dt)

            for L in self.layers:
                n = self._rms(h, L["an"]).to(self.dt)
                qkv = n @ L["qkv"].T
                q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(N, H, hd) for i in range(3))
                q, k = rope(q), rope(k)
                o = torch.empty(N, H, hd, device=self.dev, dtype=self.dt)
                for s0, s1 in spans:  # full attention within one image
                    qi, ki, vi = (t[s0:s1].transpose(0, 1)[None] for t in (q, k, v))
                    o[s0:s1] = F.scaled_dot_product_attention(qi, ki, vi, scale=hd ** -0.5)[0].transpose(0, 1)
                h = h + (o.reshape(N, D) @ L["wo"].T).float()
                n = self._rms(h, L["fn"]).to(self.dt)
                gu = n @ L["w13"].T
                f1 = L["w2"].shape[1]
                g, u = gu[:, :f1], gu[:, f1:]
                h = h + ((F.silu(g) * u) @ L["w2"].T).float()
            self.taps["enc_out"] = h
            h = self._rms(h, self.pre_norm).to(self.dt)
            out = []
            for (s0, s1), (wt, ht) in zip(spans, grids):
                hi = h[s0:s1].reshape(ht, m, wt, m, D).permute(0, 2, 4, 1, 3).reshape(ht * wt, D * m * m)
                hi = hi @ self.merge_w.T
                self.taps["merged"] = hi
                z = (hi @ self.w_in.T).float()
                if self.gelu_tanh:
                    z = 0.5 * z * (1.0 + torch.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)))
                else:
                    z = z * 0.5 * (1.0 + torch.erf(z * 0.7071067811865476))
                out.append(((z.to(self.dt) @ self.w_out.T), (wt, ht)))
        return out

    def _encode_one(self, img):
        return self._encode_batch([img])[0]

    def _encode_all(self, imgs):
        """Batches of images under the patch budget (an image larger than the budget goes alone)."""
        res, batch, pt = [], [], 0
        for img in imgs:
            wt, ht = self.grid(img)
            n = wt * ht * self.m * self.m
            if batch and pt + n > self.patch_budget:
                res += self._encode_batch(batch)
                batch, pt = [], 0
            batch.append(img)
            pt += n
        if batch:
            res += self._encode_batch(batch)
        return res

    def _feat_bytes(self, f):
        return f.to(self.torch.bfloat16).view(self.torch.int16).cpu().numpy().astype("<i2").tobytes()

    # ---- the prompt: vision.py NemoChonkVision.prepare, with the tower calls batched ----
    def prepare(self, messages, tools=None, render=None, **template_kw):
        budget = Budget()
        images = _collect_images(messages, budget)
        text = render(messages)
        ids = list(self.encode_text(text))
        slots = [i for i, t in enumerate(ids) if t == self.IMG]
        if len(slots) != len(images):
            raise ValueError(f"the prompt has {len(slots)} image placeholders for {len(images)} images")
        grids = [self.grid(im) for im in images]
        idents = [image_identity(images[k], (1, grids[k][1], grids[k][0]), self.prep_digest) for k in range(len(images))]
        with self.lock:
            todo = [k for k in range(len(images)) if idents[k] not in self.fcache]
            todo = list(dict.fromkeys(todo, None))
            try:
                if todo:
                    for k, (f, g2) in zip(todo, self._encode_all([images[k] for k in todo])):
                        if tuple(g2) != tuple(grids[k]):
                            raise RuntimeError("nemochonk vision: encoder grid differs from the prompt grid")
                        if idents[k] in self.fcache:
                            continue
                        a = self._feat_bytes(f)
                        self.fcache[idents[k]] = a
                        self.fbytes += len(a)
            finally:
                self.taps = {}
                self.torch.cuda.empty_cache()
            parts = tuple(self.fcache[idents[k]] for k in range(len(images)))
            for k in range(len(images)):
                self.fcache.move_to_end(idents[k])
            while self.fbytes > self.fcap and self.fcache:
                _, old = self.fcache.popitem(last=False)
                self.fbytes -= len(old)
        tokens, prev = [], 0
        for k, (i, (wt, ht)) in enumerate(zip(slots, grids)):
            tokens += ids[prev:i]
            keys = image_keys(idents[k], wt * ht, self.vocab)
            block = []
            for r in range(ht):
                block += keys[r * wt:(r + 1) * wt] + [self.BREAK]
            block[-1] = self.END
            tokens += block
            prev = i + 1
        tokens += ids[prev:]
        return tokens, parts, None, 0


def load_vision(model_dir, encode=None):
    """The image adapter for this checkpoint without MLX, or ValueError naming why images are not supported."""
    raw = json.load(open(f"{model_dir}/config.json"))
    mt = raw.get("model_type", "")
    if not raw.get("vision_config"):
        raise ValueError("this checkpoint has no vision tower; images are not supported")
    if mt == "nemochonk":
        return NemoChonkVisionTorch(model_dir, encode)
    raise ValueError(f"images are not supported for {mt} checkpoints without MLX yet")
