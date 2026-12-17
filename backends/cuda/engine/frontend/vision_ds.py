# Vision for DeepSeek V4.1 Flash (model_type deepseek_v41) in inferd-spark (2026-12-08). Same interface as
# vision_ink.py: prepare(messages, tools, **template_kw) -> (tokens, embeds bytes bf16 [rows, 5120], None, 0).
# Reference: DeepSeek's own inference code for this release (deepseek-ai/DeepSeek-V4.1-Flash-1017 rev 1bae0e10,
# inference/{image_processor,vision,model}.py, read as text, never run), which mlx_vlm 0.7.8 models/deepseek_v41
# follows (processing_deepseek_v41.py, vision.py, deepseek_v41.py) except for the two points noted below. Not
# exllamav3's deepseek_v4_vision (V4-Flash-Vision-Exp: the V4 layout with image_pad; V4.1 has none).
#   - resize plan from the config (patch 14, downsample 3, max_image_tokens 1024, min_pixels 295936, max_wh_ratio),
#     ImageOps.pad to the patch grid with grey 127 (or a plain resize when max_wh_ratio applies), [-1, 1];
#   - ViT: 32 pre-norm blocks (RMSNorm eps 1e-6, full attention with 2-D RoPE (rotate-half, 16 h + 16 w
#     frequencies), SwiGLU with a fused gate|up w1), final RMSNorm;
#   - Aligner: 3x3 space-to-depth (a partial block is zero-padded), channel-major, w1 -> GELU -> w2 -> 5120. The GELU is
#     exact (erf), as DeepSeek's vision.py (F.gelu); mlx_vlm uses MLX's approx="precise" (tanh): < 1 bf16 ulp apart;
#   - span per image: [image_start, (IMAGE x w, image_newline) x h, image_end], h * (w + 1) + 2 rows. EVERY span row
#     is an image row for the engine (id >= vocab, content-keyed by vision_common.image_keys), its embedding the
#     aligner output or the checkpoint's learned image_start / image_newline / image_end vector;
#   - 1-D positions: mrope None, delta 0.
# The tower's weights are read from the checkpoint's own safetensors (vision.*, aligner.*, image_*); nothing from the
# model folder is executed. Activations run in bfloat16 by default, as DeepSeek's reference does (bf16 patches and
# linears; RMSNorm and rotary in fp32). VISION_DS_DTYPE=fp32 runs them in float32 as mlx_vlm does (its fp32 patches
# promote the linears): on a GB10 that matches mlx_vlm on the CPU to one bf16 step (8 Dec) but costs 3.3x (a page
# ~1.7 s instead of ~0.5 s) and twice the activation memory; bf16 vs that: span cos >= 0.9963, single rows to 0.84.
import collections
import hashlib
import json
import math
import os
import threading
import time

import numpy as np
from PIL import Image, ImageOps

from vision_common import Budget, image_identity, image_keys, load_image

IMAGE_TOKEN = "<｜deepseek_image｜>"
IMAGE_TOKEN_ID = 129264
VOCAB = 129280   # ds::VOC: the engine treats every prompt id >= this as an image row
HIDDEN = 5120    # the engine's kHid for DS
NORM_EPS = 1e-6
IMAGE_START, IMAGE, IMAGE_NEW_LINE, IMAGE_END = range(4)
N_TENSORS = 266  # vision.* 259 + aligner.* 4 + image_start / image_end / image_newline


# ---- the processor (pure functions; tests/test_vision_ds.py compares them with mlx_vlm's) ----
def num_image_tokens(n_llm_h, n_llm_w):
    return n_llm_h * (n_llm_w + 1) + 2


def llm_grid(best_height, best_width, patch_size, downsample_ratio):
    return math.ceil((best_height // patch_size) / downsample_ratio), math.ceil(
        (best_width // patch_size) / downsample_ratio)


def solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token):
    r = height / width
    max_w_float = math.sqrt((max_n_token - 2) / r + 0.25) - 0.5
    max_h_float = max_w_float * r
    cell = patch_size * downsample_ratio
    if max_w_float < 1.0:
        return (max_n_token - 2) // 2 * cell, cell
    if max_h_float < 1.0:
        return cell, (max_n_token - 3) * cell
    beta = min(math.floor(max_w_float) * cell / width, math.floor(max_h_float) * cell / height)
    return (math.floor(height * beta / patch_size) * patch_size,
            math.floor(width * beta / patch_size) * patch_size)


def safe_resize(height, width, best_height, best_width, patch_size, downsample_ratio, max_n_token):
    n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
    if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
        best_height, best_width = solve_resize_ratio(height, width, patch_size, downsample_ratio, max_n_token)
        n_llm_h, n_llm_w = llm_grid(best_height, best_width, patch_size, downsample_ratio)
        if num_image_tokens(n_llm_h, n_llm_w) > max_n_token:
            raise ValueError("vision_ds: resize plan exceeds max_image_tokens")
    return n_llm_h, n_llm_w, best_height, best_width


def plan_image_grid(width, height, vc):
    """-> (n_llm_h, n_llm_w, best_height, best_width) for an image of this original size (mlx_vlm's plan)."""
    p = vc["patch_size"]
    mwr = vc.get("max_wh_ratio")
    if mwr is not None and width > height * mwr:
        width = int(height * mwr)
    if 0 < width * height < vc["min_pixels"]:
        ratio = (vc["min_pixels"] / (width * height)) ** 0.5
        width = int(width * ratio)
        height = int(height * ratio)
    best_width = math.ceil(width / p) * p
    best_height = math.ceil(height / p) * p
    return safe_resize(height, width, best_height, best_width, p, vc["downsample_ratio"], vc["max_image_tokens"])


def image_token_types(n_llm_h, n_llm_w):
    return [IMAGE_START] + ([IMAGE] * n_llm_w + [IMAGE_NEW_LINE]) * n_llm_h + [IMAGE_END]


def image_patches(image, vc):
    """PIL image -> (float32 [n_vit_h * n_vit_w, 3, p, p] patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w)."""
    p = vc["patch_size"]
    image = image.convert("RGB")
    n_llm_h, n_llm_w, best_height, best_width = plan_image_grid(image.width, image.height, vc)
    n_vit_h, n_vit_w = best_height // p, best_width // p
    mwr = vc.get("max_wh_ratio")
    if mwr is not None and image.width >= mwr * image.height:
        image = image.resize((best_width, best_height))
    else:
        image = ImageOps.pad(image, (best_width, best_height), color=(127, 127, 127))
    x = np.asarray(image, dtype=np.float32).transpose(2, 0, 1) / 255
    x = (x - 0.5) / 0.5
    patches = x.reshape(3, n_vit_h, p, n_vit_w, p).transpose(1, 3, 0, 2, 4).reshape(n_vit_h * n_vit_w, 3, p, p)
    return np.ascontiguousarray(patches), n_vit_h, n_vit_w, n_llm_h, n_llm_w


def check_config(raw):
    """The checkpoint config must match what the engine was built for; fail loudly otherwise."""
    tc = raw.get("text_config", raw)
    if tc.get("vocab_size") != VOCAB:
        raise ValueError(f"vision_ds: vocab_size {tc.get('vocab_size')} != {VOCAB} (the engine's ds::VOC)")
    if tc.get("hidden_size") != HIDDEN:
        raise ValueError(f"vision_ds: hidden_size {tc.get('hidden_size')} != {HIDDEN}")
    if raw.get("image_token_id", IMAGE_TOKEN_ID) != IMAGE_TOKEN_ID:
        raise ValueError(f"vision_ds: image_token_id {raw.get('image_token_id')} != {IMAGE_TOKEN_ID}")
    vc = raw.get("vision_config")
    if not vc:
        raise ValueError("vision_ds: the checkpoint config has no vision_config")
    return vc


class Tower:
    """ViT + Aligner + span marks on CUDA from a dict of bf16 tensors (checkpoint key names)."""

    def __init__(self, w, vc, dtype="bf16", device="cuda"):
        import torch
        self.torch = torch
        self.vc = vc
        self.dev = torch.device(device)
        self.act = torch.float32 if dtype == "fp32" else torch.bfloat16
        self.dim, self.heads = vc["hidden_size"], vc["num_attention_heads"]
        self.hd = self.dim // self.heads
        self.r = vc["downsample_ratio"]
        self.nl = vc["num_hidden_layers"]
        g = lambda k: w[k].to(self.dev, torch.bfloat16).contiguous()
        self.pe_w, self.pe_b = g("vision.patch_embed.proj.weight"), g("vision.patch_embed.proj.bias")
        self.blocks = []
        for i in range(self.nl):
            b = f"vision.blocks.{i}."
            self.blocks.append({k: g(b + k) for k in ("norm1.weight", "norm2.weight", "attn.wqkv.weight",
                                                       "attn.wqkv.bias", "attn.wo.weight", "attn.wo.bias",
                                                       "mlp.w1.weight", "mlp.w2.weight")})
        self.norm_w = g("vision.norm.weight")
        self.al = {k: g("aligner." + k) for k in ("w1.weight", "w1.bias", "w2.weight", "w2.bias")}
        self.marks = {k: g(k) for k in ("image_start", "image_newline", "image_end")}
        for k, v in self.marks.items():
            if tuple(v.shape) != (HIDDEN,):
                raise ValueError(f"vision_ds: {k} has shape {tuple(v.shape)}, expected ({HIDDEN},)")
        if tuple(self.al["w2.weight"].shape) != (HIDDEN, HIDDEN):
            raise ValueError(f"vision_ds: aligner.w2 has shape {tuple(self.al['w2.weight'].shape)}")
        if tuple(self.blocks[0]["mlp.w1.weight"].shape) != (2 * vc["intermediate_size"], self.dim):
            raise ValueError("vision_ds: vision.blocks.0.mlp.w1 is not the fused gate|up projection")
        rope_dim = self.hd // 2
        self.inv_freq = 1.0 / (float(vc["rope_theta"]) ** (
            torch.arange(0, rope_dim, 2, dtype=torch.float32, device=self.dev) / rope_dim))
        self.bytes = sum(t.numel() * t.element_size() for b in self.blocks for t in b.values()) + sum(
            t.numel() * t.element_size() for t in [self.pe_w, self.pe_b, self.norm_w, *self.al.values(),
                                                   *self.marks.values()])

    def _lin(self, x, wt, b=None):
        F = self.torch.nn.functional
        if self.act == self.torch.float32:
            return F.linear(x, wt.float(), None if b is None else b.float())
        return F.linear(x, wt, b)

    def _rms(self, x, wt):
        xf = x.float()
        y = xf * self.torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + NORM_EPS)
        return (y * wt.float()).to(self.act)

    def _cos_sin(self, n_h, n_w):
        torch = self.torch
        hpos = torch.arange(n_h, device=self.dev, dtype=torch.float32)[:, None].expand(n_h, n_w)
        wpos = torch.arange(n_w, device=self.dev, dtype=torch.float32)[None, :].expand(n_h, n_w)
        pos = torch.stack([hpos, wpos], -1).reshape(-1, 2, 1)
        freqs = (pos * self.inv_freq).reshape(n_h * n_w, -1)  # [N, 32]: 16 h, then 16 w
        return freqs.cos()[:, None, :], freqs.sin()[:, None, :]

    def _rot(self, x, cos, sin):
        xf = x.float()
        x1, x2 = xf.chunk(2, -1)
        return self.torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], -1).to(self.act)

    def vit(self, patches, n_h, n_w):
        """float32 [N, 3, p, p] (CPU or GPU) -> [N, 1024] in the activation dtype."""
        torch, F = self.torch, self.torch.nn.functional
        N = n_h * n_w
        if patches.shape[0] != N:
            raise ValueError(f"vision_ds: {patches.shape[0]} patches for a {n_h}x{n_w} grid")
        x = self._lin(patches.reshape(N, -1).to(self.dev, self.act), self.pe_w, self.pe_b)
        cos, sin = self._cos_sin(n_h, n_w)
        for b in self.blocks:
            h = self._rms(x, b["norm1.weight"])
            q, k, v = self._lin(h, b["attn.wqkv.weight"], b["attn.wqkv.bias"]).view(N, 3, self.heads, self.hd).unbind(1)
            q = self._rot(q, cos, sin).transpose(0, 1)[None]
            k = self._rot(k, cos, sin).transpose(0, 1)[None]
            v = v.transpose(0, 1)[None]
            o = F.scaled_dot_product_attention(q, k, v, scale=self.hd ** -0.5)
            x = x + self._lin(o[0].transpose(0, 1).reshape(N, self.dim), b["attn.wo.weight"], b["attn.wo.bias"])
            gate, up = self._lin(self._rms(x, b["norm2.weight"]), b["mlp.w1.weight"]).chunk(2, -1)
            x = x + self._lin(F.silu(gate) * up, b["mlp.w2.weight"])
        return self._rms(x, self.norm_w)

    def align(self, x, n_h, n_w):
        """[n_h * n_w, 1024] -> [ceil(n_h/3) * ceil(n_w/3), 5120]."""
        F = self.torch.nn.functional
        r, d = self.r, x.shape[-1]
        h_out, w_out = -(-n_h // r), -(-n_w // r)
        x = x.reshape(n_h, n_w, d)
        pad_h, pad_w = h_out * r - n_h, w_out * r - n_w
        if pad_h or pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h))
        x = x.reshape(h_out, r, w_out, r, d).permute(0, 2, 4, 1, 3).reshape(h_out * w_out, d * r * r)
        return self._lin(F.gelu(self._lin(x, self.al["w1.weight"], self.al["w1.bias"]), approximate="none"),
                         self.al["w2.weight"], self.al["w2.bias"])

    def span(self, feats, n_llm_h, n_llm_w):
        """aligner rows [h * w, 5120] -> bf16 span rows [h * (w + 1) + 2, 5120] (marks as in merge_image_embeddings)."""
        torch = self.torch
        f = feats.to(torch.bfloat16).view(n_llm_h, n_llm_w, HIDDEN)
        nl = self.marks["image_newline"].view(1, 1, HIDDEN).expand(n_llm_h, 1, HIDDEN)
        body = torch.cat([f, nl], 1).reshape(-1, HIDDEN)
        return torch.cat([self.marks["image_start"][None], body, self.marks["image_end"][None]])

    def encode_one(self, patches, n_vit_h, n_vit_w, n_llm_h, n_llm_w):
        """-> (bf16 span rows on the GPU, ViT output)."""
        v = self.vit(patches, n_vit_h, n_vit_w)
        a = self.align(v, n_vit_h, n_vit_w)
        if a.shape[0] != n_llm_h * n_llm_w:
            raise RuntimeError("vision_ds: aligner grid differs from the prompt grid")
        return self.span(a, n_llm_h, n_llm_w), v


def drop_page_cache(model_dir):
    """posix_fadvise(DONTNEED) over the checkpoint's safetensors shards (links resolved): the kernel drops their clean
    cached pages. VISION_DS_DROPCACHE=0 turns it off. Never fatal; logs what MemFree did."""
    if os.environ.get("VISION_DS_DROPCACHE", "1") == "0" or not hasattr(os, "posix_fadvise"):
        return
    def free_gib():
        try:
            for ln in open("/proc/meminfo"):
                if ln.startswith("MemFree:"):
                    return int(ln.split()[1]) / 2**20
        except OSError:
            pass
        return float("nan")
    f0, n = free_gib(), 0
    for f in sorted(os.listdir(model_dir)):
        if not f.endswith(".safetensors"):
            continue
        try:
            fd = os.open(os.path.realpath(os.path.join(model_dir, f)), os.O_RDONLY)
            try:
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
                n += 1
            finally:
                os.close(fd)
        except OSError:
            pass
    print(f"vision: dropped the page cache of {n} checkpoint files: MemFree {f0:.1f} -> {free_gib():.1f} GiB", flush=True)


def make_room():
    """If MemFree is under VISION_DS_FREE_GIB (default 3: weights 0.9 GiB, context, a page's fp32 activations 0.7 GiB),
    touch ordinary memory so the kernel turns clean page cache into free memory, then let it go (vision-074's
    _make_room, 8 Dec). Never takes MemAvailable below VISION_DS_KEEP_GIB (default 6: inferd's memory guard stops both
    ranks under FLOOR_GIB, 4 in production). Never fatal."""
    try:
        mi = {}
        for ln in open("/proc/meminfo"):
            k, v = ln.split(":", 1)
            mi[k] = int(v.split()[0]) * 1024
        need = float(os.environ.get("VISION_DS_FREE_GIB") or 3) * 2**30
        keep = float(os.environ.get("VISION_DS_KEEP_GIB") or 6) * 2**30
        free, avail = mi.get("MemFree", 0), mi.get("MemAvailable", 0)
        if free >= need:
            return
        n = int(min(need - free + (512 << 20), avail - keep))
        if n < (256 << 20):
            print(f"vision: MemFree {free / 2**30:.1f} GiB, MemAvailable {avail / 2**30:.1f} GiB: no room to reclaim", flush=True)
            return
        import mmap
        chunk = 64 << 20
        z = b"\x01" * chunk
        m = mmap.mmap(-1, n)
        try:
            for i in range(0, n - chunk + 1, chunk):
                m[i:i + chunk] = z
        finally:
            m.close()
        print(f"vision: MemFree was {free / 2**30:.1f} GiB (MemAvailable {avail / 2**30:.1f}): touched {n / 2**30:.1f} GiB "
              "to reclaim page cache", flush=True)
    except Exception as e:  # noqa: BLE001
        print(f"vision: room check skipped ({type(e).__name__}: {e})", flush=True)


def load_tower_tensors(model_dir):
    """The tower's tensors only (vision.*, aligner.*, image_*), via the index, with safetensors (no pickle)."""
    from safetensors import safe_open
    idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
    keys = [k for k in idx if k.startswith(("vision.", "aligner.")) or k in ("image_start", "image_end",
                                                                          "image_newline")]
    w = {}
    for fn in sorted({idx[k] for k in keys}):
        with safe_open(f"{model_dir}/{fn}", framework="pt", device="cpu") as f:
            for k in keys:
                if idx[k] == fn:
                    w[k] = f.get_tensor(k)
    if len(w) != N_TENSORS:
        raise ValueError(f"vision_ds: expected {N_TENSORS} vision/aligner/image_* tensors, found {len(w)}")
    return w


class Vision:
    concurrent = True  # serve.py skips its global lock: the tower + feature cache are locked here

    def __init__(self, model_dir):
        import torch
        from transformers import AutoTokenizer
        raw = json.load(open(f"{model_dir}/config.json"))
        self.vc = check_config(raw)
        t0 = time.time()
        # On a DGX Spark (unified memory) a CUDA allocation fails with "out of memory" while the memory is clean page
        # cache: 8 Dec, rank 0 of the R&D pair after inferd's start, MemFree 0.7 GiB with MemAvailable 9.9 GiB, the
        # tower's load failed. inferd holds its weights on the device, so the served checkpoint's cached pages are only
        # cache: drop them (posix_fadvise DONTNEED, read-only, no memory touched), then create the CUDA context before
        # any weight is read or moved (a loaded DGX Spark, 8 Dec: context first loaded 3 of 3), then drop the tower shard's pages.
        for attempt in range(1, 4):  # the context and the weights; up to 3 attempts, the room made again before each
            try:
                drop_page_cache(model_dir)
                make_room()
                torch.empty(1, device="cuda")
                torch.cuda.synchronize()
                w = load_tower_tensors(model_dir)
                dtype = os.environ.get("VISION_DS_DTYPE", "bf16")  # DeepSeek's reference dtype; fp32 = mlx_vlm's
                self.tower = Tower(w, self.vc, dtype=dtype)
                break
            except Exception as e:  # noqa: BLE001
                import traceback
                tb = traceback.extract_tb(e.__traceback__)[-3:]
                print(f"vision: tower load attempt {attempt} failed ({type(e).__name__}: {str(e)[:120]}) in "
                      + " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}" for f in reversed(tb)), flush=True)
                w = None
                import gc
                gc.collect()
                try:
                    torch.cuda.empty_cache()
                except Exception:  # noqa: BLE001
                    pass
                if attempt == 3:
                    raise
                time.sleep(10)
        del w
        drop_page_cache(model_dir)
        self.tok = AutoTokenizer.from_pretrained(model_dir)  # as serve.py loads it (the template is the checkpoint's)
        if self.tok.convert_tokens_to_ids(IMAGE_TOKEN) != IMAGE_TOKEN_ID:
            raise ValueError(f"vision_ds: tokenizer: {IMAGE_TOKEN} is not id {IMAGE_TOKEN_ID}")
        self.prep_digest = hashlib.sha256(json.dumps({"processor": "deepseek_v41-mlx_vlm-0.7.8-pad127", "vision": self.vc,
                                                      "vocab": VOCAB, "image_token": IMAGE_TOKEN_ID,
                                                      "dtype": dtype}, sort_keys=True).encode()).digest()
        self.encode_image(Image.new("RGB", (448, 448), (128, 128, 128)))  # warm-up: cuBLAS / SDPA handles
        torch.cuda.synchronize()
        if os.environ.get("VISION_DS_RELEASE", "1") != "0":
            torch.cuda.empty_cache()  # the warm-up's activations
        print(f"vision: DeepSeek V4.1 tower loaded in {time.time() - t0:.1f}s ({N_TENSORS} tensors, "
              f"{self.tower.bytes / 2**20:.0f} MiB, activations {dtype})", flush=True)
        self.stats = {"images": 0, "encode_s": 0.0, "tokens": 0}
        self.lock = threading.Lock()
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        # VISION_DS_RELEASE (default 1): empty torch's cache after each tower run, so the activations (~0.8 GiB for a
        # page) do not stay reserved beside inferd between images
        self.release = os.environ.get("VISION_DS_RELEASE", "1") != "0"
        self.fcap = int(os.environ.get("VISION_FEAT_CACHE_MB", "1024")) << 20

    def encode_image(self, img, prep=None):
        """PIL image -> bf16 span rows [n, 5120] on the GPU."""
        import torch
        with torch.inference_mode():
            patches, vh, vw, lh, lw = prep or image_patches(img, self.vc)
            return self.tower.encode_one(torch.from_numpy(patches), vh, vw, lh, lw)[0]

    def prepare(self, messages, tools=None, **template_kw):
        """OpenAI chat messages with image parts -> (tokens, embeds bytes, None, 0). The prompt is rendered with the
        checkpoint's own template and the kwargs serve.py uses for text, so the text around each image is what a
        text-only request gets; each <｜deepseek_image｜> becomes its span of content-keyed ids >= vocab."""
        import torch
        images, msgs, budget = [], [], Budget()
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        u = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                        images.append(load_image(u, budget))
                        parts.append({"type": "image_url"})
                    elif p.get("type") == "image":
                        images.append(load_image(p.get("image") or p.get("url"), budget))
                        parts.append({"type": "image"})
                    else:
                        parts.append(p)
                m = dict(m, content=parts)
            msgs.append(m)
        text = self.tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                            **template_kw)
        ids = self.tok.encode(text, add_special_tokens=False)  # BOS comes from the template, as for text
        slots = [i for i, t in enumerate(ids) if t == IMAGE_TOKEN_ID]
        if len(slots) != len(images):
            raise ValueError(f"{len(slots)} image placeholders in the rendered prompt for {len(images)} images")
        # packimg (17 Dec): the grid comes from the resize plan alone, and patches are prepared only for images whose
        # features are not cached (a document pack re-sends hundreds of the same images with every question)
        grids = []
        for im in images:
            lh, lw, bh, bw = plan_image_grid(im.width, im.height, self.vc)
            grids.append((lh, lw, bh // self.vc["patch_size"], bw // self.vc["patch_size"]))
        idents = [image_identity(images[k], grids[k], self.prep_digest) for k in range(len(images))]
        with self.lock:
            cached = {k for k in range(len(images)) if idents[k] in self.fcache}
        preps = [None if k in cached else image_patches(images[k], self.vc) for k in range(len(images))]  # CPU, unlocked
        t0 = time.time()
        todo = []
        with self.lock:
            for k in range(len(images)):
                if idents[k] in self.fcache:
                    continue
                if any(idents[j] == idents[k] for j in todo):
                    continue
                todo.append(k)
                with torch.inference_mode():
                    rows = self.encode_image(None, preps[k] or image_patches(images[k], self.vc))
                arr = rows.contiguous().view(torch.uint16).cpu().numpy().astype("<u2")
                self.fcache[idents[k]] = arr
                self.fbytes += arr.nbytes
            if todo and self.release:  # hand the activations back (unified memory: inferd's box runs close to full)
                torch.cuda.empty_cache()
            for k in range(len(images)):
                self.fcache.move_to_end(idents[k])
            parts = [self.fcache[idents[k]] for k in range(len(images))]
            while self.fbytes > self.fcap and len(self.fcache) > len(set(idents)):
                _, old = self.fcache.popitem(last=False)
                self.fbytes -= old.nbytes
        emb = b"".join(x.tobytes() for x in parts)
        self.stats["images"] += len(images)
        self.stats["tower_runs"] = self.stats.get("tower_runs", 0) + len(todo)
        self.stats["encode_s"] += time.time() - t0
        tokens, prev = [], 0
        for k, i in enumerate(slots):
            lh, lw = grids[k][0], grids[k][1]
            n = num_image_tokens(lh, lw)
            if parts[k].shape[0] != n:
                raise RuntimeError("vision_ds: span rows differ from the span length")
            tokens += ids[prev:i]
            tokens += image_keys(idents[k], n, VOCAB)
            prev = i + 1
        tokens += ids[prev:]
        self.stats["tokens"] += sum(x.shape[0] for x in parts)
        return tokens, emb, None, 0
