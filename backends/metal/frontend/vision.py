# Vision for the front end: runs the checkpoint's vision tower (mlx_vlm's Qwen3.5 VisionModel, vision weights
# only) and builds what inferd needs for a multimodal prompt:
#   tokens  - the prompt with each image's pad tokens replaced by content-keyed ids >= vocab (so the prefix cache
#             can tell different images apart; inferd takes these rows' embeddings from `embeds`),
#   embeds  - bf16 [n_image_tokens, hidden] image features in prompt order,
#   mrope   - interleaved M-RoPE positions [L, 3] (t, h, w), and rope_delta for the generated tokens.
import base64, collections, glob, hashlib, importlib, io, json, math, os, re, shutil, tempfile, types, urllib.request
from copy import copy

import mlx.core as mx
# Keep MLX's buffer cache small: the vision tower shares the GPU with inferd, whose KV pool is sized to the budget
# minus VISION_MARGIN_GIB, so freed image activations must go back to the system rather than sit in MLX's cache.
(getattr(mx, "set_cache_limit", None) or mx.metal.set_cache_limit)(256 << 20)
import numpy as np
from PIL import Image
from transformers import AutoProcessor

from mlx_vlm.models.qwen3_5 import config as qcfg, language as qlang, vision as qvis

import image_decode  # this directory (serve.py puts it on sys.path)
import tokview
from vision_feature_cache import CachedImage, VisionFeatureCache


MAX_IMAGE_BYTES = 32 << 20
MAX_IMAGE_PIXELS = 64_000_000
Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS  # decompression-bomb guard (PIL only raises above 2x this; image_decode checks)
IMAGE_FORMATS = image_decode.FORMATS  # PNG, JPEG, WebP, GIF: nothing else is identified or decoded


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


def image_identity(img, grid, prep_digest):
    """256-bit identity of one image as the model sees it: decoded RGB pixels, dimensions, the processor/vision
    configuration (resize, normalisation, patch/merge sizes) and the image's (t, h, w) grid."""
    h = hashlib.sha256(b"inferd-image-v2")
    h.update(prep_digest)
    h.update(json.dumps([img.mode, list(img.size), [int(x) for x in grid]]).encode())
    h.update(img.tobytes())
    return h.digest()


def has_images(messages):
    return any(isinstance(m.get("content"), list) and any(p.get("type") in ("image_url", "image") for p in m["content"])
               for m in messages)


class _GridReuse:
    """Stands in for a processor's image_processor during one prepare(): runs the real one on the decoded images only
    and returns, in prompt order, their grids with the cached grids of the reused images."""

    def __init__(self, real, images, records, prepared):
        self._real, self._images, self._records, self._prepared, self.calls = real, images, records, prepared, 0

    def __getattr__(self, name):  # merge_size, patch_size, ... from the real processor
        return getattr(self._real, name)

    def __call__(self, *args, images=None, **kwargs):
        self.calls += 1
        grids = [r.grid if r is not None else None for r in self._records]
        result = {}
        if self._prepared:
            result = dict(self._real(images=[self._images[i] for i in self._prepared], **kwargs))
            for i, g in zip(self._prepared, result["image_grid_thw"], strict=True):
                grids[i] = g
        result["image_grid_thw"] = np.asarray(grids, dtype=np.int64)
        return result


# ---- Qwen tower weights: an MLX checkpoint (vision_tower.*), Qwen's own folder (model.visual.*), or llama.cpp's mmproj
_MMPROJ_BLK = {"attn_qkv": "attn.qkv", "attn_out": "attn.proj", "ffn_up": "mlp.linear_fc1", "ffn_down": "mlp.linear_fc2",
               "ln1": "norm1", "ln2": "norm2"}
_MMPROJ_TOP = {"mm.0": "merger.linear_fc1", "mm.2": "merger.linear_fc2", "v.post_ln": "merger.norm",
               "v.position_embd": "pos_embed", "v.patch_embd": "patch_embed.proj"}


def mmproj_weights(path):
    """{Qwen3-VL tower name (no prefix): bf16 mx.array in PyTorch layout} from a llama.cpp mmproj GGUF (projector
    qwen3vl_merger). Undoes llama.cpp's conversion/qwen3vl.py: renames, and re-stacks the patch embedding that it split
    into two Conv2D frames (.weight / .weight.1) back into the Conv3D [out, in, 2, p, p]. Unknown tensors refuse."""
    import gguf_view
    kv, ts = gguf_view.read_gguf(path, offsets=True)
    np_t = {0: np.float32, 1: np.float16, 30: np.uint16}
    raw = {}
    for name, ty, dims, off in ts:
        if ty not in np_t:
            raise ValueError(f"{path}: {name} has GGUF type {ty} (F32 / F16 / BF16 are read)")
        shape = tuple(reversed(dims))  # ggml dims are fastest first
        a = np.memmap(path, dtype=np_t[ty], mode="r", offset=off, shape=shape)
        x = mx.array(np.array(a))
        raw[name] = x.view(mx.bfloat16) if ty == 30 else x.astype(mx.bfloat16)
    w = {}
    for name, x in raw.items():
        if name == "v.patch_embd.weight.1":
            continue
        if name == "v.patch_embd.weight":
            w["patch_embed.proj.weight"] = mx.stack([x, raw["v.patch_embd.weight.1"]], axis=2)
            continue
        m = re.match(r"^v\.blk\.(\d+)\.(\w+)\.(weight|bias)$", name)
        if m and m.group(2) in _MMPROJ_BLK:
            w[f"blocks.{m.group(1)}.{_MMPROJ_BLK[m.group(2)]}.{m.group(3)}"] = x
            continue
        base, _, wb = name.rpartition(".")
        if base in _MMPROJ_TOP:
            w[f"{_MMPROJ_TOP[base]}.{wb}"] = x
            continue
        raise ValueError(f"{path}: tensor {name} is not part of a Qwen3-VL tower")
    return w


# MLX conversions name the tower vision_tower.* (older) or model.vision_tower.* (mlx-vlm 0.8); Qwen's folders model.visual.*
QWEN_TOWER_PREFIXES = ("vision_tower.", "model.vision_tower.", "model.visual.")


def _qwen_tower(model_dir, raw):
    """(weights without prefix, source tag) for the Qwen tower of an MLX checkpoint, Qwen's folder or a GGUF view."""
    mm = (raw.get("inferd_gguf") or {}).get("mmproj")
    if mm:
        return mmproj_weights(mm), "mmproj " + os.path.basename(mm)
    w = {}
    for k, v in _load_prefixed(model_dir, QWEN_TOWER_PREFIXES).items():
        w[next(k[len(p):] for p in QWEN_TOWER_PREFIXES if k.startswith(p))] = v
    return w, "checkpoint"


def _processor_dir(model_dir):
    """A folder AutoProcessor can load without remote code (tokview.processor_dir: the preprocessor configs without
    auto_map / processor_class, plus a tokenizer that loads from data files)."""
    return tokview.processor_dir(model_dir)


def _load_processor(pdir):
    """The processor for a Qwen-tower checkpoint's (view) folder, never one that needs PyTorch. mlx_vlm registers no
    processor for qwen4_moe (Qwen4-35B-A3B), so AutoProcessor returns the bare tokenizer (transformers up to 5.25) or,
    since transformers 5.26 maps qwen4_moe to its own Qwen3VLProcessor, fails on that class's video processor, which
    needs torchvision (not a dependency of inferd). Either way: mlx_vlm's torch-free Qwen3-VL processor (the one
    AutoProcessor resolves to for the Qwen3.5 family), loaded directly; the preprocessor config is Qwen's own
    (Qwen2VLImageProcessorFast settings)."""
    try:
        proc = AutoProcessor.from_pretrained(pdir)
    except ImportError:
        proc = None
    if not hasattr(proc, "image_processor"):
        from mlx_vlm.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor
        proc = Qwen3VLProcessor.from_pretrained(pdir)
    return proc


class Vision:
    def __init__(self, model_dir):
        raw = json.load(open(f"{model_dir}/config.json"))
        self.cfg = qcfg.ModelConfig.from_dict(raw)
        vc = self.cfg.vision_config
        if isinstance(vc, dict):
            vc = qcfg.VisionConfig.from_dict(vc)
            self.cfg.vision_config = vc
        self.vocab = raw.get("text_config", raw)["vocab_size"]
        if vc.model_type == "qwen4_moe_vision":
            # Qwen4-35B-A3B's tower is Flash-Next's, an unmodified Qwen3-VL ViT (llama.cpp conversion/qwen4exp.py); mlx_vlm
            # accepts it under qwen4_exp_vision and reads model_type for nothing but that check
            vc.model_type = "qwen4_exp_vision"
        self.model = qvis.VisionModel(vc)
        w, self.weights_source = _qwen_tower(model_dir, raw)
        pw = w.get("patch_embed.proj.weight")
        if pw is not None and pw.ndim == 2:
            # some MLX conversions of Qwen4 store the Conv3D patch embedding flattened, [out, in * t * p * p] in
            # PyTorch order (checked equal to Qwen's model.visual.patch_embed.proj.weight reshaped): restore the 5-D
            # PyTorch layout, which sanitize then transposes for MLX like every other checkpoint
            w["patch_embed.proj.weight"] = pw.reshape(pw.shape[0], vc.in_channels, vc.temporal_patch_size,
                                                      vc.patch_size, vc.patch_size)
        if hasattr(self.model, "sanitize"):
            w = self.model.sanitize(w)
        self.model.load_weights(list(w.items()))
        mx.eval(self.model.parameters())
        # mlx_vlm's package for this model type installs its torch-free Qwen3VLProcessor behind AutoProcessor (only
        # qwen3_5 was imported above). Without it, transformers' own processor for checkpoints whose video config uses
        # the newer `size` form (Qwen3.6-35B-A3B) builds a video processor that needs PyTorch: every image request 500.
        try:
            importlib.import_module(f"mlx_vlm.models.{raw.get('model_type', '')}")
        except ImportError:
            pass
        self.proc = _load_processor(_processor_dir(model_dir))
        self.image_token = raw["image_token_id"]
        self.rope = types.SimpleNamespace(config=self.cfg)
        try:
            ip = self.proc.image_processor.to_dict()
        except Exception:
            ip = {k: v for k, v in vars(self.proc.image_processor).items() if not k.startswith("_")}
        self.prep_digest = hashlib.sha256(json.dumps({"processor": ip, "vision": raw.get("vision_config"),
                                                      "vocab": self.vocab, "image_token": self.image_token,
                                                      "weights": self.weights_source},
                                                     sort_keys=True, default=str).encode()).digest()

        self.feature_cache = VisionFeatureCache(_env_int("INFERD_VISION_FEATURE_CACHE_MIB", 256) << 20)

    def _encode_images(self, pixels, grid):
        feats, _ = self.model(mx.array(pixels), mx.array(grid))
        feats = feats.astype(mx.bfloat16)
        mx.eval(feats)
        return np.array(feats.view(mx.uint16)).astype("<u2", copy=False)

    def _tokenize_with_cached_grids(self, text, images, records, prepared):
        """The processor's own text expansion with cached grids for reused images. Both processors this runs with
        (mlx_vlm's Qwen3VLProcessor, which AutoProcessor resolves to under the pinned mlx-vlm, and transformers' own)
        get the grids from `self.image_processor(...)`, so that call is the hook: the real image processor runs on the
        images that need it, and a reused image's 1x1 placeholder never reaches it."""
        proc = copy(self.proc)
        placeholder = Image.new("RGB", (1, 1))
        inputs = [img if img is not None else placeholder for img in images]
        proc.image_processor = _GridReuse(self.proc.image_processor, images, records, prepared)
        enc = proc(text=[text], images=inputs, return_tensors="np")
        if proc.image_processor.calls != 1:  # a processor that bypasses image_processor: never trust its grids
            raise RuntimeError(f"image processor hook ran {proc.image_processor.calls} times, expected 1")
        return enc

    emb_chunks = True  # prepare(chunks=True) returns the rows as one bytes object per image (serve.py: Embeds)

    def prepare(self, messages, tools=None, add_generation_prompt=True, continue_final_message=False, chunks=False,
                **template_kw):
        """OpenAI chat messages with image parts -> (tokens, embeds bytes, mrope flat list, rope_delta). chunks=True:
        the embeds as a tuple of per-image bytes (the feature cache's own objects, not a joined copy)."""
        images, sources, records, msgs, budget = [], [], [], [], Budget()
        # Byte-identical images skip decode and resize through the processor's image_processor call
        # (_tokenize_with_cached_grids), which mlx_vlm's and transformers' Qwen3-VL processors both make.
        reuse = self.feature_cache.max_bytes > 0 and callable(getattr(self.proc, "image_processor", None))
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") == "image_url":
                        url = p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"]
                    elif p.get("type") == "image":
                        url = p.get("image") or p.get("url")
                    else:
                        parts.append(p)
                        continue
                    data = _read_image_data(url, budget)
                    source = hashlib.sha256(data).digest() if reuse else None
                    record = self.feature_cache.find_source(source) if source is not None else None
                    if record is None:
                        images.append(_decode_image(data, budget))
                    else:
                        budget.add(len(data), record.pixels)
                        images.append(None)
                    sources.append(source)
                    records.append(record)
                    parts.append({"type": "image"})
                m = dict(m, content=parts)
            msgs.append(m)
        # vLLM's continue_final_message / add_generation_prompt: false work with images too (the template renders the
        # last assistant message open, so the reply continues it)
        text = self.proc.apply_chat_template(msgs, tools=tools, add_generation_prompt=add_generation_prompt and not continue_final_message,
                                             continue_final_message=continue_final_message, tokenize=False, **template_kw)
        prepared = [i for i, img in enumerate(images) if img is not None]
        early_hits = len(images) - len(prepared)
        if early_hits:
            enc = self._tokenize_with_cached_grids(text, images, records, prepared)
        else:
            enc = self.proc(text=[text], images=images, return_tensors="np")
        ids = np.array(enc["input_ids"])[0].astype(np.int64)
        grid_np = np.array(enc["image_grid_thw"])
        grid = mx.array(grid_np)
        # Content-keyed ids for the pad rows: image k's tokens -> image_keys(full identity of image k), so the prefix
        # cache (which matches token ids) tells images apart by their full content, size and preprocessing.
        tokens = ids.copy()
        merge = self.cfg.vision_config.spatial_merge_size ** 2
        pads = np.flatnonzero(ids == self.image_token)
        if len(grid_np) != len(images):
            raise ValueError(f"processor returned {len(grid_np)} image grids for {len(images)} images")
        start = 0
        keys = []
        for k, g in enumerate(grid_np):
            n = int(np.prod(g)) // merge
            if start + n > len(pads):
                raise ValueError("image pad tokens do not match the image grids")
            record = records[k]
            if record is None:
                key = image_identity(images[k], g, self.prep_digest)
                if sources[k] is not None:
                    width, height = images[k].size
                    records[k] = CachedImage(key, width * height, tuple(map(int, g)))
            else:
                key = record.key
            keys.append(key)
            tokens[pads[start:start + n]] = image_keys(key, n, self.vocab)
            start += n

        pixels = np.asarray(enc["pixel_values"]) if prepared else np.empty(0)
        emb = self.feature_cache.encode(pixels, grid_np, keys, merge, self._encode_images,
                                        prepared=prepared if early_hits else None, chunks=chunks)
        pos, delta = qlang.LanguageModel.get_rope_index(self.rope, mx.array(ids[None]), grid, None, None)
        mx.eval(pos, delta)
        mrope = np.array(pos)[:, 0, :].T.reshape(-1).astype(int).tolist()  # [L, 3] flattened
        for index in prepared:
            if sources[index] is not None:
                self.feature_cache.remember_source(sources[index], records[index])
        return tokens.tolist(), emb, mrope, int(np.array(delta).reshape(-1)[0])


# ---- Per-model_type towers (lane mm, 28 Nov 2026) ----------------------------------------------------------------
# Qwen3.5 / 3.6 / 3.8 and Flash-Next share the Qwen3-VL tower and M-RoPE (Vision above, unchanged). Other families get
# an adapter that renders the prompt with the SERVED template (serve.py passes `render`: the same text a text-only
# request would get, images left as image parts), expands each image placeholder into its span and returns the span
# rows' embeddings. Engines take rows with ids >= vocab from `embeds`, in order; adapters without M-RoPE return
# mrope None (1-D positions).
QWEN_TYPES = ("qwen3_5", "qwen3_5_moe", "qwen4_exp", "qwen4_moe")


def _tower_keys(model_dir, prefixes):
    """{shard path: [tensor names]} for the tensors under `prefixes` (one shard read per file that holds any)."""
    idx = glob.glob(f"{model_dir}/*.index.json")
    if idx:
        wm = json.load(open(idx[0]))["weight_map"]
        by = {}
        for k, f in wm.items():
            if k.startswith(prefixes):
                by.setdefault(f"{model_dir}/{f}", []).append(k)
        return by
    by = {}
    for f in glob.glob(f"{model_dir}/*.safetensors"):
        ks = [k for k in mx.load(f) if k.startswith(prefixes)]
        if ks:
            by[f] = ks
    return by


def _load_prefixed(model_dir, prefixes):
    w = {}
    for f, ks in _tower_keys(model_dir, prefixes).items():
        t = mx.load(f)
        for k in ks:
            w[k] = t[k]
    return w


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


class DeepseekVision:
    """DeepSeek V4.1 Flash (mlx_vlm models/deepseek_v41): ViT (patch 14, 32 layers) + Aligner (3x3 downsample) per
    image; each `<｜deepseek_image｜>` placeholder becomes [start, (IMAGE x w, NEWLINE) x h, end]. Every span row is
    sent in `embeds` (IMAGE rows: aligner features; delimiter rows: the checkpoint's learned image_start / image_newline
    / image_end vectors), so the engine treats every id >= vocab alike (router bias_vl, Engram off for those rows)."""
    needs_render = True

    def __init__(self, model_dir, encode):
        from mlx_vlm.models.deepseek_v41 import processing_deepseek_v41 as dp
        from mlx_vlm.models.deepseek_v41.config import ModelConfig
        from mlx_vlm.models.deepseek_v41.vision import Aligner, ViT
        import mlx.nn as nn
        raw = json.load(open(f"{model_dir}/config.json"))
        self.dp, self.encode = dp, encode
        self.cfg = ModelConfig.from_dict(raw)
        self.vocab = raw.get("text_config", raw)["vocab_size"]  # the oQ4e checkpoints nest it (was a 400 'vocab_size')
        self.image_token = raw["image_token_id"]
        self.vit, self.aligner = ViT(self.cfg), Aligner(self.cfg)
        # DeepSeek's own V4.1 code (inference/vision.py) uses the exact GELU in the Aligner (F.gelu); mlx_vlm 0.7.8 uses
        # the tanh form. Exact, as the CUDA front end (vision_ds.py), so both engines feed the same rows.
        self.aligner.act = nn.GELU()
        w = _load_prefixed(model_dir, ("vision.", "aligner.", "image_start", "image_end", "image_newline"))
        if not any(k.startswith("vision.") for k in w):
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        # the oQ4e / -inferd checkpoints name the ViT FFN vision.blocks.N.ffn.*, the release and mlx_vlm .mlp.*
        self.vit.load_weights([(k.removeprefix("vision.").replace(".ffn.", ".mlp."), v) for k, v in w.items()
                               if k.startswith("vision.")])
        self.aligner.load_weights([(k.removeprefix("aligner."), v) for k, v in w.items() if k.startswith("aligner.")])
        self.marks = {dp.IMAGE_START: w["image_start"], dp.IMAGE_NEW_LINE: w["image_newline"], dp.IMAGE_END: w["image_end"]}
        mx.eval(self.vit.parameters(), self.aligner.parameters(), list(self.marks.values()))
        self.prep_digest = hashlib.sha256(json.dumps({"vision": raw.get("vision_config"), "vocab": self.vocab,
                                                      "image_token": self.image_token, "type": "deepseek_v41"},
                                                     sort_keys=True).encode()).digest()
        # packimg (17 Dec): span rows by image identity (LRU, INFERD_VISION_FEATURE_CACHE_MIB), as the Spark front end's
        # vision_ds.py: a document pack re-sent with every question ran the ViT on every image every time (59 figure
        # sheets: ~101 s of image prep per question on a Studio M5 Ultra)
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        self.fcap = _env_int("INFERD_VISION_FEATURE_CACHE_MIB", 1024) << 20
        # sha256 of an image's encoded bytes -> (identity, span length, pixels): a request whose images are all known
        # skips decoding and mlx_vlm's prepare_vl_inputs (resize + patching of every image) and builds its key ids from
        # the placeholders directly. Checked against the full path the first time (self.fast_ok), off on any mismatch.
        self.smemo = collections.OrderedDict()
        self.fast_ok = None

    def _fast_tokens(self, ids, srcs):
        out, k = [], 0
        for t in ids:
            if t == self.image_token:
                ident, n, _ = self.smemo[srcs[k]]
                out.extend(image_keys(ident, n, self.vocab))
                k += 1
            else:
                out.append(int(t))
        return out

    def prepare(self, messages, tools=None, render=None, **template_kw):
        budget = Budget()
        datas = []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                for p in c:
                    if p.get("type") == "image_url":
                        datas.append(_read_image_data(p["image_url"]["url"] if isinstance(p["image_url"], dict) else p["image_url"], budget))
                    elif p.get("type") == "image":
                        datas.append(_read_image_data(p.get("image") or p.get("url"), budget))
        srcs = [hashlib.sha256(d).digest() for d in datas]
        text = render(messages)
        ids = self.encode(text)
        n_ph = sum(t == self.image_token for t in ids)
        if n_ph != len(datas):
            raise ValueError(f"the prompt has {n_ph} image placeholders for {len(datas)} images")
        if self.fast_ok and srcs and all(x in self.smemo and self.smemo[x][0] in self.fcache for x in srcs):
            for d, x in zip(datas, srcs):
                budget.add(len(d), self.smemo[x][2])
                self.smemo.move_to_end(x)
                self.fcache.move_to_end(self.smemo[x][0])
            return self._fast_tokens(ids, srcs), b"".join(self.fcache[self.smemo[x][0]] for x in srcs), None, 0
        images = []
        for d in datas:
            img = _decode_image(d, None)
            budget.add(len(d), img.size[0] * img.size[1])
            images.append(img)
        toks, types, spans = self.dp.prepare_vl_inputs(ids, images, self.cfg)
        tokens = np.array(toks, dtype=np.int64)
        parts = []
        for k, sp in enumerate(spans):
            ty = sp.types
            ident = image_identity(images[k], [1, sp.n_vit_h, sp.n_vit_w], self.prep_digest)
            tokens[sp.start:sp.start + len(ty)] = image_keys(ident, len(ty), self.vocab)
            self.smemo[srcs[k]] = (ident, len(ty), images[k].size[0] * images[k].size[1])
            hit = self.fcache.get(ident)
            if hit is not None:
                self.fcache.move_to_end(ident)
                parts.append(hit)
                continue
            # bf16 patches, as DeepSeek's reference (image_processor.py) and the CUDA front end run the tower
            feats = self.aligner(self.vit(sp.patches.astype(mx.bfloat16), sp.n_vit_h, sp.n_vit_w), sp.n_vit_h, sp.n_vit_w)
            order, out = 0, []
            for c in ty:
                if c == self.dp.IMAGE:
                    out.append(feats[order]); order += 1
                else:
                    out.append(self.marks[c])
            if order != feats.shape[0]:
                raise ValueError(f"image {k}: {feats.shape[0]} aligner rows for {order} image slots")
            row = mx.stack(out).astype(mx.bfloat16)
            mx.eval(row)
            b = np.array(row.view(mx.uint16)).astype("<u2").tobytes()
            self.fcache[ident] = b
            self.fbytes += len(b)
            parts.append(b)
        while self.fbytes > self.fcap and len(self.fcache) > len(spans):
            _, old = self.fcache.popitem(last=False)
            self.fbytes -= len(old)
        while len(self.smemo) > 65536:
            self.smemo.popitem(last=False)
        tokens = tokens.tolist()
        if self.fast_ok is None and spans:  # the fast path must build exactly these ids
            self.fast_ok = self._fast_tokens(ids, srcs) == tokens
            if not self.fast_ok:
                print("vision: DeepSeek fast image path disabled (its ids differ from prepare_vl_inputs')", flush=True)
        return tokens, b"".join(parts), None, 0


def _as_image_parts(messages):
    """Image parts as {"type": "image"} (templates such as Muse Glimmer's emit their placeholder only for that type)."""
    out = []
    for m in messages:
        c = m.get("content")
        if isinstance(c, list):
            c = [{"type": "image"} if p.get("type") in ("image_url", "image") else p for p in c]
            m = {**m, "content": c}
        out.append(m)
    return out


def glimmer_ij(model, vcfg):
    """Muse Glimmer 1.5's row-major patch positions (vision_config.use_ij_pos_encoding): 1.0 sampled its position table
    with meshgrid(..., indexing="xy"), so height and width swap roles, and mlx_vlm's muse_glimmer (0.8.1 .. 0.8.5 at
    least) always does that. With the flag set, the patch embedder is handed each grid with height and width exchanged,
    which its own swap undoes: the "ij" order of Meta's reference changes (vLLM PR 75696, SGLang PR 59492). Square
    images are unaffected. An mlx_vlm that reads the flag itself (its embedder has use_ij_pos_encoding) is left alone.
    -> True when 1.5's order is in force."""
    if not vcfg.get("use_ij_pos_encoding"):
        return False
    pe = getattr(getattr(model, "vision_tower", None), "patch_embedder", None)
    if pe is None or not hasattr(pe, "_position_embeddings"):
        raise ValueError("Muse Glimmer: use_ij_pos_encoding is set but this mlx_vlm has no patch embedder to apply it to")
    if hasattr(pe, "use_ij_pos_encoding"):  # mlx_vlm applies the setting itself
        if not pe.use_ij_pos_encoding:
            pe.use_ij_pos_encoding = True
        return True
    orig = pe._position_embeddings
    object.__setattr__(pe, "_position_embeddings",
                       lambda grid: orig([(int(t), int(w), int(h)) for t, h, w in (tuple(g) for g in grid)]))
    return True


class GlimmerVision:
    """Muse Glimmer (mlx_vlm models/muse_glimmer): vision_tower -> vision_adapter -> vision_projection -> scaleless
    RMS norm, run from mlx_vlm's own Model loaded lazily (only the vision weights are ever evaluated). The template's
    single `<|patch|>` per image becomes <|image_start|> + n x <|patch|> + <|image_end|>; only the patch rows carry
    features (ids >= vocab); start / end stay ordinary tokens. 1-D positions. The features bypass the embedding's
    scaleless norm (the engine applies embed_ext after it)."""
    needs_render = True

    def __init__(self, model_dir, encode):
        from pathlib import Path
        from mlx_vlm.utils import load_model
        importlib.import_module("mlx_vlm.models.muse_glimmer")  # installs its processor behind AutoProcessor
        raw = json.load(open(f"{model_dir}/config.json"))
        if not _tower_keys(model_dir, ("vision_tower.", "model.vision_tower.")):
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        self.encode = encode
        self.model = load_model(Path(model_dir), lazy=True)
        self.ij = glimmer_ij(self.model, raw.get("vision_config") or {})
        self.proc = AutoProcessor.from_pretrained(model_dir)
        tk = self.proc.tokenizer
        self.patch = tk.convert_tokens_to_ids(self.proc.image_token)
        self.start = tk.convert_tokens_to_ids(self.proc.image_start_token)
        self.end = tk.convert_tokens_to_ids(self.proc.image_end_token)
        self.merge = self.proc.image_processor.merge_size ** 2
        self.vocab = raw.get("text_config", raw)["vocab_size"]
        try:
            ip = self.proc.image_processor.to_dict()
        except Exception:
            ip = {k: v for k, v in vars(self.proc.image_processor).items() if not k.startswith("_")}
        self.prep_digest = hashlib.sha256(json.dumps({"processor": ip, "vision": raw.get("vision_config"),
                                                      "vocab": self.vocab, "type": "muse_glimmer",
                                                      **({"ij": True} if self.ij else {})},
                                                     sort_keys=True, default=str).encode()).digest()

    def prepare(self, messages, tools=None, render=None, **template_kw):
        budget = Budget()
        images = _collect_images(messages, budget)
        ids = self.encode(render(_as_image_parts(messages)))
        if sum(t == self.patch for t in ids) != len(images):
            raise ValueError(f"the prompt has {sum(t == self.patch for t in ids)} image placeholders for {len(images)} images")
        if not images:
            return list(ids), b"", None, 0
        enc = self.proc.image_processor(images=images)
        grids = np.asarray(enc["image_grid_thw"])
        feats = self.model._encode_image(mx.array(np.asarray(enc["pixel_values"])), image_grid_thw=mx.array(grids))
        feats = feats.astype(mx.bfloat16)
        mx.eval(feats)
        tokens, k, row = [], 0, 0
        for t in ids:
            if t != self.patch:
                tokens.append(t); continue
            n = int(np.prod(grids[k])) // self.merge
            keys = image_keys(image_identity(images[k], grids[k], self.prep_digest), n, self.vocab)
            tokens += [self.start] + keys + [self.end]
            k += 1; row += n
        if row != feats.shape[0]:
            raise ValueError(f"{feats.shape[0]} image features for {row} image tokens")
        return tokens, np.array(feats.view(mx.uint16)).astype("<u2").tobytes(), None, 0


MAX_AUDIO_BYTES = 32 << 20


def has_audio(messages):
    return any(isinstance(m.get("content"), list) and any(p.get("type") in ("input_audio", "audio") for p in m["content"])
               for m in messages)


def load_audio(part, sr):
    """An OpenAI input_audio part ({"input_audio": {"data": base64, "format": "wav" | "mp3" | "flac" | ...}}) -> mono
    float32 at `sr` Hz (mlx_audio's reader and resampler, as mlx_vlm's load_audio)."""
    from mlx_audio.audio_io import read
    from mlx_audio.utils import resample_audio
    a = part.get("input_audio") if part.get("type") == "input_audio" else part.get("audio", part)
    data = a.get("data") if isinstance(a, dict) else None
    if not isinstance(data, str) or not data:
        raise ValueError("input_audio needs base64 data (input_audio.data)")
    if len(data) > (MAX_AUDIO_BYTES + 2) // 3 * 4 + 1024:
        raise ValueError(f"audio larger than {MAX_AUDIO_BYTES >> 20} MiB")
    try:
        raw = base64.b64decode("".join(data.split()), validate=True)
        audio, rate = read(io.BytesIO(raw), dtype="float32")
    except Exception as e:
        raise ValueError(f"cannot decode input_audio: {str(e)[:200]}") from None
    audio = np.asarray(audio, dtype=np.float32)
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    if rate != sr:
        audio = np.asarray(resample_audio(audio, rate, sr), dtype=np.float32)
    return audio


class GemmaUnifiedMedia:
    """Gemma-4 unified (12B; mlx_vlm models/gemma4_unified) AUDIO input. The model has no audio encoder: each 640-sample
    frame of 16 kHz waveform (40 ms) is one soft token, embed_audio = scaleless RMS norm + a linear projection into the
    LM width. The template's `<|audio|>` per audio part becomes <|audio> + n x <|audio|> + <audio|> (n = ceil(ms / 40),
    at most audio_seq_length = 750, 30 s). Audio spans stay causal (mlx_vlm keeps prompts with audio causal), 1-D
    positions, and the features bypass the sqrt(hidden) embedding scale (engine: embed_ext after it). Images on this
    model need the Gemma-4 bidirectional vision attention in the engine: refused here until that lands."""
    needs_render = True
    audio = True

    def __init__(self, model_dir, encode):
        from pathlib import Path
        from mlx_vlm.utils import load_model
        importlib.import_module("mlx_vlm.models.gemma4_unified")
        raw = json.load(open(f"{model_dir}/config.json"))
        if not raw.get("audio_config"):
            raise ValueError("this checkpoint has no audio input")
        self.encode = encode
        self.model = load_model(Path(model_dir), lazy=True)
        pc = {}
        try:
            pc = json.load(open(f"{model_dir}/processor_config.json"))
        except OSError:
            pass
        fe = pc.get("feature_extractor") or {}
        self.sr = int(fe.get("sampling_rate", 16000))
        self.spt = int(raw["audio_config"].get("audio_samples_per_token", 640))
        self.ms_per_token = float(pc.get("audio_ms_per_token", 40))
        self.max_tokens = int(pc.get("audio_seq_length", 750))
        self.audio_token = raw["audio_token_id"]
        self.boa = raw["boa_token_id"]
        self.eoa = raw.get("eoa_token_id")
        if self.eoa is None:  # '<audio|>' (not in the config of the mlx-community build)
            from transformers import AutoTokenizer
            self.eoa = AutoTokenizer.from_pretrained(model_dir).convert_tokens_to_ids("<audio|>")
        self.vocab = raw.get("text_config", raw)["vocab_size"]
        self.prep_digest = hashlib.sha256(json.dumps({"audio": raw.get("audio_config"), "sr": self.sr, "vocab": self.vocab,
                                                      "type": "gemma4_unified"}, sort_keys=True).encode()).digest()

    def prepare(self, messages, tools=None, render=None, **template_kw):
        if has_images(messages):
            raise ValueError("images are not supported for gemma4_unified checkpoints yet (audio is)")
        waves, msgs = [], []
        for m in messages:
            c = m.get("content")
            if isinstance(c, list):
                parts = []
                for p in c:
                    if p.get("type") in ("input_audio", "audio"):
                        waves.append(load_audio(p, self.sr)); parts.append({"type": "audio"})
                    else:
                        parts.append(p)
                m = {**m, "content": parts}
            msgs.append(m)
        if len(waves) > _env_int("INFERD_AUDIO_MAX_COUNT", 8):
            raise ValueError("too many audio parts in one request")
        ids = self.encode(render(msgs))
        if sum(t == self.audio_token for t in ids) != len(waves):
            raise ValueError(f"the prompt has {sum(t == self.audio_token for t in ids)} audio placeholders for {len(waves)} audio parts")
        feats_all, ntoks = [], []
        for w in waves:
            n = math.ceil(len(w) / self.sr * 1000 / self.ms_per_token)
            if n > self.max_tokens:
                raise ValueError(f"audio longer than {self.max_tokens * self.ms_per_token / 1000:g} s")
            if n == 0:
                raise ValueError("empty audio")
            pad = (-len(w)) % self.spt
            frames = np.pad(w, (0, pad)).reshape(-1, self.spt)[:n]
            f = self.model.get_audio_features(mx.array(frames[None]))
            feats_all.append(f.astype(mx.bfloat16)); ntoks.append(n)
        tokens, k = [], 0
        for t in ids:
            if t != self.audio_token:
                tokens.append(t); continue
            h = hashlib.sha256(b"inferd-audio-v1" + self.prep_digest + waves[k].tobytes()).digest()
            tokens += [self.boa] + image_keys(h, ntoks[k], self.vocab) + [self.eoa]
            k += 1
        emb = mx.concatenate(feats_all) if feats_all else mx.zeros((0, 1), mx.bfloat16)
        mx.eval(emb)
        return tokens, np.array(emb.view(mx.uint16)).astype("<u2").tobytes(), None, 0


class InklingVision:
    """Inkling 2 Mini (model_type inkling2_loop; inkling-vision 8 Dec, from lane mm-ink 28 Nov): an MLX port of the
    DGX Spark front end's vision_ink.py (backends/cuda/engine/frontend; references: transformers 5.24 models/inkling2
    and vLLM nightly vllm/models/inkling2), weights from the checkpoint's own model.visual.* tensors (422, bf16).
      - PE-style ViT: 23 layers, width 1024, 16 heads, 2-D axial RoPE (pairs 0..15 rotate by x + 1, 16..31 by y + 1,
        the CLS token at (0, 0)), layer scale, full attention within one image; 20 px native patches; then a 2x2 merge
        projector 4096 -> gelu -> 2304.
      - No resize: each image is padded (pixel value -1 on the 0..255 scale) to a multiple of 40 px and every 40 x 40
        cell is one decoder token, so a W x H image costs ceil(W/40) * ceil(H/40) tokens.
      - Pixels: CLIP-normalised in f32, rounded to bf16, mapped back to [-1, 1] (vLLM's gather_patches rounding points).
      - The template emits `<|content_image|><|unused_200054|>` per image part; the pad (200054) is expanded into one
        content-keyed id >= vocab per cell (image_keys), whose embeds row is the projector's output.
      - The engine takes those rows INSTEAD of the normalised token embedding (transformers' masked_scatter after
        embed_norm); 1-D positions (mrope None, rope_delta 0); the language model is causal over image rows."""
    needs_render = True
    PAD_ID = 200054  # <|unused_200054|>
    CELL = 40
    CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
    CLIP_STD = (0.26862954, 0.26130258, 0.27577711)
    PROC_CLIP_STD = (0.26862954, 0.2613026, 0.2757771)  # the processor's float32-rounded constants (vLLM)

    def __init__(self, model_dir, encode):
        import collections, threading
        raw = json.load(open(f"{model_dir}/config.json"))
        vc = raw["vision_config"]
        self.encode_text = encode
        self.p, self.m = vc["native_patch_size"], vc["adapter_merge_size"]
        if self.p * self.m != self.CELL:
            raise ValueError(f"inkling2 vision: patch {self.p} x merge {self.m} != {self.CELL}")
        self.width, self.heads = vc["hidden_size"], vc["num_attention_heads"]
        self.hd = self.width // self.heads
        self.eps = vc["layer_norm_eps"]
        self.g = vc["posemb_grid_size"]
        self.nl = vc["num_hidden_layers"]
        self.vocab = raw.get("text_config", raw)["vocab_size"]  # 201024 (padded): image keys start here
        if not _tower_keys(model_dir, ("model.visual.",)):
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        w = {k.removeprefix("model.visual."): v for k, v in _load_prefixed(model_dir, ("model.visual.",)).items()}
        if len(w) != self.nl * 18 + 8:
            raise ValueError(f"inkling2 vision: expected {self.nl * 18 + 8} model.visual.* tensors, found {len(w)}")
        # INK_VISION_F32=1 (checks only): the whole tower in f32 (no bf16 rounding points), to test the math against
        # transformers' f32 modules
        self.dt = mx.float32 if os.environ.get("INK_VISION_F32") == "1" else mx.bfloat16
        bf = lambda k: w[k].astype(self.dt)
        e = "backbone.embeddings."
        self.w_patch = bf(e + "patch_embedding.weight")  # [1024, 1200], features (py, px, c)
        self.pos_grid = np.array(w[e + "position_embedding"].astype(mx.float32)).reshape(self.g, self.g, -1)
        self.cls = (w[e + "class_embedding"].astype(mx.float32) + w[e + "cls_position_embedding"].astype(mx.float32)).astype(self.dt)
        self.ln_pre = (bf("backbone.ln_pre.weight"), bf("backbone.ln_pre.bias"))
        self.layers = []
        for i in range(self.nl):
            L = f"backbone.layers.{i}."
            a = L + "self_attn."
            self.layers.append(dict(
                ln1=(bf(L + "ln_1.weight"), bf(L + "ln_1.bias")), ln2=(bf(L + "ln_2.weight"), bf(L + "ln_2.bias")),
                qkv_w=mx.concatenate([bf(a + "q_proj.weight"), bf(a + "k_proj.weight"), bf(a + "v_proj.weight")]),
                qkv_b=mx.concatenate([bf(a + "q_proj.bias"), bf(a + "k_proj.bias"), bf(a + "v_proj.bias")]),
                o_w=bf(a + "out_proj.weight"), o_b=bf(a + "out_proj.bias"),
                fc_w=bf(L + "mlp.c_fc.weight"), fc_b=bf(L + "mlp.c_fc.bias"),
                pr_w=bf(L + "mlp.c_proj.weight"), pr_b=bf(L + "mlp.c_proj.bias"),
                g1=bf(L + "ls_1.gamma"), g2=bf(L + "ls_2.gamma")))
        self.proj_in, self.proj_out = bf("proj_in.weight"), bf("proj_out.weight")
        # rope: 16 frequencies 10000^(-d/64), d = 0, 4, ...
        self.inv_freq = np.array([10000.0 ** (-d / self.hd) for d in range(0, self.hd, 4)], dtype=np.float32)
        mx.eval(self.w_patch, self.cls, self.ln_pre, self.layers, self.proj_in, self.proj_out)
        del w
        self.prep_digest = hashlib.sha256(json.dumps({"processor": "inkling2-cell40-pad-1-clip-pe", "vision": vc,
                                                      "vocab": self.vocab, "image_token": self.PAD_ID},
                                                     sort_keys=True).encode()).digest()
        # tower features by image identity (an agent re-sends every earlier image each turn); serve.py holds
        # _vision_lock around prepare, the lock here keeps the cache consistent if that ever changes
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        self.fcap = _env_int("INFERD_VISION_FEATURE_CACHE_MIB", 256) << 20
        self.lock = threading.Lock()

    # ---- the tower (vision_ink.py's ops and rounding points; bf16 ops compute in f32 and round once) ----
    def _bf(self, x):
        """f32 numpy -> bf16-rounded f32 (round to nearest even, as torch's .to(bfloat16))."""
        if getattr(self, "dt", mx.bfloat16) == mx.float32:
            return x.astype(np.float32)
        return np.array(mx.array(x, dtype=mx.float32).astype(mx.bfloat16).astype(mx.float32))

    def grid(self, img):
        return math.ceil(img.size[1] / self.CELL), math.ceil(img.size[0] / self.CELL)

    def patches(self, img):
        """PIL RGB -> (bf16 [rows*cols*4, 1200] native patches in token-then-2x2 order, rows, cols)."""
        a = np.asarray(img.convert("RGB"), dtype=np.uint8)
        H, W, _ = a.shape
        rows, cols = self.grid(img)
        x = np.full((rows * self.CELL, cols * self.CELL, 3), -1.0, dtype=np.float32)
        x[:H, :W] = a.astype(np.float32)
        mean, std = np.array(self.CLIP_MEAN, np.float32), np.array(self.CLIP_STD, np.float32)
        x = self._bf((x / np.float32(255.0) - mean) / np.array(self.PROC_CLIP_STD, np.float32))
        x = np.float32(2.0) * (x * std + mean) - np.float32(1.0)
        p, m = self.p, self.m
        x = x.reshape(rows, m, p, cols, m, p, 3).transpose(0, 3, 1, 4, 2, 5, 6)  # [rows, cols, my, mx, py, px, c]
        return mx.array(x.reshape(rows * cols * m * m, p * p * 3)).astype(getattr(self, "dt", mx.bfloat16)), rows, cols

    def _pos(self, Hn, Wn):
        """The 32x32 position grid resized bilinearly (align_corners False, no antialias: torch F.interpolate) to
        Hn x Wn, f32 [Hn, Wn, C]."""
        def idx(n_out):
            s = np.float32(self.g) / np.float32(n_out)
            src = np.maximum((np.arange(n_out, dtype=np.float32) + np.float32(0.5)) * s - np.float32(0.5), 0).astype(np.float32)
            i0 = np.minimum(np.floor(src).astype(np.int64), self.g - 1)
            i1 = np.minimum(i0 + 1, self.g - 1)
            return i0, i1, (src - i0).astype(np.float32)
        y0, y1, ly = idx(Hn)
        x0, x1, lx = idx(Wn)
        G = self.pos_grid
        ly, lx = ly[:, None, None], lx[None, :, None]
        top = (np.float32(1) - lx) * G[y0][:, x0] + lx * G[y0][:, x1]
        bot = (np.float32(1) - lx) * G[y1][:, x0] + lx * G[y1][:, x1]
        return ((np.float32(1) - ly) * top + ly * bot).astype(np.float32)

    @staticmethod
    def _ln(x, wb, eps):
        return mx.fast.layer_norm(x, wb[0], wb[1], eps)

    def _gelu(self, x):  # erf GELU in f32, one bf16 rounding (torch's bf16 gelu)
        x32 = x.astype(mx.float32)
        return (x32 * 0.5 * (1.0 + mx.erf(x32 * 0.7071067811865476))).astype(self.dt)

    def _encode_one(self, img):
        patches, rows, cols = self.patches(img)
        m, D = self.m, self.width
        Hn, Wn = rows * m, cols * m
        pe = patches @ self.w_patch.T  # bf16
        pos = self._pos(Hn, Wn)
        ty, tx, my, mxx = np.meshgrid(np.arange(rows), np.arange(cols), np.arange(m), np.arange(m), indexing="ij")
        y = (ty * m + my).reshape(-1)
        x = (tx * m + mxx).reshape(-1)
        h = (pe.astype(mx.float32) + mx.array(self._bf(pos[y, x]))).astype(self.dt)
        h = mx.concatenate([self.cls[None], h])
        h = self._ln(h, self.ln_pre, self.eps)
        # rope angles per row: [N, 32] pairs (x first, then y); CLS (0, 0)
        yy = np.concatenate([[0], y + 1]).astype(np.float32)
        xx = np.concatenate([[0], x + 1]).astype(np.float32)
        ang = np.concatenate([xx[:, None] * self.inv_freq, yy[:, None] * self.inv_freq], 1).astype(np.float32)
        cos, sin = mx.array(np.cos(ang))[:, None, :], mx.array(np.sin(ang))[:, None, :]  # [N, 1, 32]
        N = h.shape[0]
        H, hd = self.heads, self.hd

        def rope(t):  # bf16 [N, H, hd] interleaved pairs -> rotated in f32, bf16 out
            t = t.astype(mx.float32).reshape(N, H, hd // 2, 2)
            e, o = t[..., 0], t[..., 1]
            return mx.stack([e * cos - o * sin, o * cos + e * sin], -1).reshape(N, H, hd).astype(self.dt)

        for L in self.layers:
            n = self._ln(h, L["ln1"], self.eps)
            qkv = mx.addmm(L["qkv_b"], n, L["qkv_w"].T)
            q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(N, H, hd) for i in range(3))
            q, k = rope(q), rope(k)
            q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)  # no mask: full attention in the image
            o = mx.addmm(L["o_b"], o[0].transpose(1, 0, 2).reshape(N, D), L["o_w"].T)
            h = h + o * L["g1"]
            n = self._ln(h, L["ln2"], self.eps)
            u = mx.addmm(L["pr_b"], self._gelu(mx.addmm(L["fc_b"], n, L["fc_w"].T)), L["pr_w"].T)
            h = h + u * L["g2"]
        pooled = h[1:].reshape(rows * cols, m * m * D)
        out = self._gelu(pooled @ self.proj_in.T) @ self.proj_out.T
        mx.eval(out)
        return out, (rows, cols)

    def encode(self, images):
        """PIL images -> (bf16 [sum tokens, 2304], [(rows, cols)])."""
        feats, grids = [], []
        for img in images:
            f, g = self._encode_one(img)
            feats.append(f)
            grids.append(g)
        return mx.concatenate(feats), grids

    # ---- the prompt ----
    def prepare(self, messages, tools=None, render=None, **template_kw):
        budget = Budget()
        images = _collect_images(messages, budget)
        text = render(messages)
        ids = list(self.encode_text(text))
        pads = [i for i, t in enumerate(ids) if t == self.PAD_ID]
        if len(pads) != len(images):
            raise ValueError(f"the prompt has {len(pads)} image placeholders for {len(images)} images")
        grids = [self.grid(im) for im in images]
        idents = [image_identity(images[k], (1,) + grids[k], self.prep_digest) for k in range(len(images))]
        with self.lock:
            for k in range(len(images)):
                if idents[k] in self.fcache:
                    continue
                f, g2 = self._encode_one(images[k])
                if tuple(g2) != grids[k]:
                    raise RuntimeError("inkling vision: encoder grid differs from the prompt grid")
                a = np.array(f.astype(mx.bfloat16).view(mx.uint16)).astype("<u2").tobytes()
                self.fcache[idents[k]] = a
                self.fbytes += len(a)
            parts = tuple(self.fcache[idents[k]] for k in range(len(images)))  # held here: eviction cannot drop them
            for k in range(len(images)):
                self.fcache.move_to_end(idents[k])
            while self.fbytes > self.fcap and self.fcache:
                _, old = self.fcache.popitem(last=False)
                self.fbytes -= len(old)
        tokens, prev = [], 0
        for k, (i, (rows, cols)) in enumerate(zip(pads, grids)):
            tokens += ids[prev:i]
            tokens += image_keys(idents[k], rows * cols, self.vocab)
            prev = i + 1
        tokens += ids[prev:]
        return tokens, parts, None, 0


class NemoChonkVision:
    """Mistral NemoChonk / Mistral 5 Nano (model_type "nemochonk": tools/nc_hfview.py's view of the consolidated
    checkpoint; lane nemochonk, 17 Dec 2026). A Pixtral tower in MLX, from vLLM PR #75326's
    vllm/model_executor/models/pixtral.py and mistral-common 1.13.1's ImageEncoder:
      - Preprocessing (mistral-common, exactly): RGB (transparency over white), scale down so the longer side is <= 1540
        (round), tokens per side = (side - 1) // 28 + 1, cv2.resize float32 INTER_CUBIC to tokens x 28, / 255, CLIP
        mean / std.
      - 14 px patches (conv as a linear over (c, ky, kx)), ln_pre RMS norm; 30 pre-norm blocks (RMS norm 1e-5, MHA 16 x
        128 without biases, 2-D RoPE on interleaved pairs: 32 row frequencies theta^-(4i/128), 32 column frequencies
        theta^-((4i+2)/128), theta 10000; SwiGLU 6144); full attention within one image; no final norm.
      - pre_mm_projector_norm (RMS), 2 x 2 patch merger (each merged token concatenates its 4 patches channel-major,
        F.unfold's order), merging_layer 8192 -> 2048, adapter w_in 2048 -> 3072, GELU (tanh), w_out 3072 -> 3072.
      - Prompt: the template emits one [IMG] (id 10) per image; it becomes the mistral-common block ([IMG] x w +
        [IMG_BREAK]) x h with the last [IMG_BREAK] replaced by [IMG_END] (13); each [IMG] becomes one content-keyed id
        >= vocab whose embeds row is the adapter output (the engine takes it instead of the token embedding). NoPE
        language model: no position remapping.
    Memory: one image at a time (at most 110 x 110 patches), cache freed after each image; images capped by Budget."""
    needs_render = True
    IMG, BREAK, END = 10, 12, 13
    MEAN = (0.48145466, 0.4578275, 0.40821073)
    STD = (0.26862954, 0.26130258, 0.27577711)

    def __init__(self, model_dir, encode):
        import collections, threading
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
        if not _tower_keys(model_dir, pre):
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        w = _load_prefixed(model_dir, pre)
        # f32 by default: the tower's residual activations reach ~3e5 and its bf16 linears then drift (adapter cosine vs the
        # f32 reference 0.988 bf16 / 0.9995 f32 on an unresized photo; 3.5 vs 6.7 GiB MLX peak). NC_VISION_BF16=1: bf16.
        self.dt = mx.bfloat16 if os.environ.get("NC_VISION_BF16") == "1" else mx.float32
        # The checkpoint's weights are bf16, so the f32 tower's weights are those bf16 values exactly: keep them stored
        # as bf16 and upcast per matmul (NC_VISION_WSTORE=f32 stores f32 copies instead). Same numbers as f32 storage;
        # half the resident memory (3.1 vs 6.2 GiB). The bf16-compute tower (NC_VISION_BF16=1) does not hold parity
        # (adapter cosine 0.975 vs 0.9995 on a resized photo, and no subset of up to 8 layers kept in f32 restores it).
        self.wstore = mx.float32 if os.environ.get("NC_VISION_WSTORE") == "f32" else mx.bfloat16
        # NC_VISION_F32_LAYERS="i,j,..." (with NC_VISION_BF16=1): these transformer layers keep f32 weights / matmuls
        f32l = os.environ.get("NC_VISION_F32_LAYERS", "")
        self.f32_layers = {int(x) for x in f32l.split(",") if x.strip() != ""}
        bf = lambda k: w[k].astype(self.wstore if self.dt == mx.float32 else self.dt)
        cw = bf("vision_encoder.patch_conv.weight")  # [D, 3, p, p]
        self.w_patch = cw.reshape(cw.shape[0], -1)
        self.ln_pre = bf("vision_encoder.ln_pre.weight")
        self.layers = []
        for i in range(self.nl):
            L = f"vision_encoder.transformer.layers.{i}."
            ld = mx.float32 if i in self.f32_layers else self.dt
            lw = lambda k: w[k].astype(self.wstore if ld == mx.float32 else ld)
            self.layers.append(dict(
                dt=ld, an=lw(L + "attention_norm.weight"), fn=lw(L + "ffn_norm.weight"),
                qkv=mx.concatenate([lw(L + "attention.wq.weight"), lw(L + "attention.wk.weight"), lw(L + "attention.wv.weight")]),
                wo=lw(L + "attention.wo.weight"),
                w13=mx.concatenate([lw(L + "feed_forward.w1.weight"), lw(L + "feed_forward.w3.weight")]),
                w2=lw(L + "feed_forward.w2.weight")))
        self.pre_norm = bf("pre_mm_projector_norm.weight")
        self.merge_w = bf("patch_merger.merging_layer.weight")
        self.w_in, self.w_out = bf("vision_language_adapter.w_in.weight"), bf("vision_language_adapter.w_out.weight")
        mx.eval(self.w_patch, self.ln_pre, self.layers, self.pre_norm, self.merge_w, self.w_in, self.w_out)
        del w
        f = 1.0 / (self.theta ** (np.arange(0, self.hd, 2, dtype=np.float32) / self.hd))  # [64]
        self.f_row, self.f_col = f[::2].astype(np.float32), f[1::2].astype(np.float32)
        self.prep_digest = hashlib.sha256(json.dumps({"processor": "mistral-common-1.13.1-cv2-cubic", "vision": vc,
                                                      "vocab": self.vocab}, sort_keys=True).encode()).digest()
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        self.fcap = _env_int("INFERD_VISION_FEATURE_CACHE_MIB", 256) << 20
        self.lock = threading.Lock()

    # ---- preprocessing (mistral-common ImageEncoder) ----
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

    # ---- the tower ----
    def _encode_one(self, img):
        a, wt, ht = self.pixels(img)
        p, D, H, hd = self.p, self.D, self.heads, self.hd
        Hp, Wp = ht * self.m, wt * self.m
        x = a.reshape(Hp, p, Wp, p, 3).transpose(0, 2, 4, 1, 3).reshape(Hp * Wp, 3 * p * p)  # rows (y, x), (c, ky, kx)
        # the residual stream stays f32 (its activations reach ~3e5: in bf16 the tower drifts to cosine 0.955 against
        # the f32 reference on a photo, 0.9995 with an f32 stream); linears in the tower's dtype
        cw = lambda w_, dt_: w_ if w_.dtype == dt_ else w_.astype(dt_)  # stored bf16 -> the compute dtype
        h = (mx.array(x).astype(self.dt) @ cw(self.w_patch, self.dt).T).astype(mx.float32)
        self.taps = {"patch_embeds": h}
        f32 = lambda w_: w_.astype(mx.float32)
        h = mx.fast.rms_norm(h, f32(self.ln_pre), 1e-5)
        yy, xx = np.meshgrid(np.arange(Hp), np.arange(Wp), indexing="ij")
        ang = np.concatenate([yy.reshape(-1, 1) * self.f_row, xx.reshape(-1, 1) * self.f_col], 1).astype(np.float32)  # [N, 64]
        cos, sin = mx.array(np.cos(ang))[:, None, :], mx.array(np.sin(ang))[:, None, :]
        N = h.shape[0]

        def rope(t, dt):  # [N, H, hd], interleaved pairs, rotated in f32 (vLLM's complex path)
            t = t.astype(mx.float32).reshape(N, H, hd // 2, 2)
            re, im = t[..., 0], t[..., 1]
            return mx.stack([re * cos - im * sin, re * sin + im * cos], -1).reshape(N, H, hd).astype(dt)

        self.layer_max = []
        for L in self.layers:
            dt = L["dt"]
            n = mx.fast.rms_norm(h, f32(L["an"]), 1e-5).astype(dt)
            qkv = n @ cw(L["qkv"], dt).T
            q, k, v = (qkv[:, i * D:(i + 1) * D].reshape(N, H, hd) for i in range(3))
            q, k = rope(q, dt), rope(k, dt)
            q, k, v = (t.transpose(1, 0, 2)[None] for t in (q, k, v))
            o = mx.fast.scaled_dot_product_attention(q, k, v, scale=hd ** -0.5)
            h = h + (o[0].transpose(1, 0, 2).reshape(N, D) @ cw(L["wo"], dt).T).astype(mx.float32)
            n = mx.fast.rms_norm(h, f32(L["fn"]), 1e-5).astype(dt)
            gu = n @ cw(L["w13"], dt).T
            g, u = gu[:, :L["w2"].shape[1]], gu[:, L["w2"].shape[1]:]
            h = h + ((nn_silu(g) * u) @ cw(L["w2"], dt).T).astype(mx.float32)
            mx.eval(h)
            if os.environ.get("NC_VISION_STATS") == "1":
                self.layer_max.append(float(mx.abs(h).max()))
        self.taps["enc_out"] = h
        h = mx.fast.rms_norm(h, f32(self.pre_norm), 1e-5).astype(self.dt)
        m = self.m
        h = h.reshape(ht, m, wt, m, D).transpose(0, 2, 4, 1, 3).reshape(ht * wt, D * m * m)  # channel-major (F.unfold)
        h = h @ cw(self.merge_w, self.dt).T
        self.taps["merged"] = h
        z = (h @ cw(self.w_in, self.dt).T).astype(mx.float32)
        if self.gelu_tanh:
            z = 0.5 * z * (1.0 + mx.tanh(0.7978845608028654 * (z + 0.044715 * z * z * z)))
        else:
            z = z * 0.5 * (1.0 + mx.erf(z * 0.7071067811865476))
        out = z.astype(self.dt) @ cw(self.w_out, self.dt).T
        mx.eval(out)
        mx.clear_cache()
        return out, (wt, ht)

    def encode(self, images):
        feats, grids = [], []
        for img in images:
            f, g = self._encode_one(img)
            feats.append(f)
            grids.append(g)
        return mx.concatenate(feats), grids

    # ---- the prompt ----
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
            for k in range(len(images)):
                if idents[k] in self.fcache:
                    continue
                f, g2 = self._encode_one(images[k])
                if tuple(g2) != tuple(grids[k]):
                    raise RuntimeError("nemochonk vision: encoder grid differs from the prompt grid")
                a = np.array(f.astype(mx.bfloat16).view(mx.uint16)).astype("<u2").tobytes()
                self.fcache[idents[k]] = a
                self.fbytes += len(a)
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


def nn_silu(x):
    return x * mx.sigmoid(x)

def load_vision(model_dir, encode=None):
    """The image adapter for this checkpoint, or ValueError naming why images are not supported."""
    raw = json.load(open(f"{model_dir}/config.json"))
    mt = raw.get("model_type", "")
    if raw.get("inferd_gguf") and not raw["inferd_gguf"].get("mmproj"):  # run.sh's view of a GGUF file (gguf_view.py)
        raise ValueError("this server was started from a GGUF file without a vision projector, so it serves text only; "
                         "put the model's mmproj*.gguf beside the GGUF (Unsloth publishes mmproj-BF16.gguf) or use "
                         "its MLX or Hugging Face checkpoint")
    if not raw.get("vision_config") and not raw.get("audio_config"):
        raise ValueError("this checkpoint has no vision tower; images are not supported")
    if mt in QWEN_TYPES:
        if not raw.get("inferd_gguf") and not _tower_keys(model_dir, QWEN_TOWER_PREFIXES):
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        return Vision(model_dir)
    if mt == "deepseek_v41":
        return DeepseekVision(model_dir, encode)
    if mt == "inkling2_loop":
        return InklingVision(model_dir, encode)
    if mt == "gemma4_unified":
        return GemmaUnifiedMedia(model_dir, encode)
    if mt.startswith("muse_glimmer"):
        return GlimmerVision(model_dir, encode)
    if mt == "nemochonk":
        return NemoChonkVision(model_dir, encode)
    raise ValueError(f"images are not supported for {mt} checkpoints yet")
