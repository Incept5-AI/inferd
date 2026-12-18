# Vision for Qwen3.5/3.8 checkpoints in inferd-spark (2026-11-26): a torch port of the Metal engine's vision.py
# (engine/frontend/vision.py, same design). Runs the checkpoint's vision tower (transformers'
# Qwen3_5VisionModel, `model.visual.*` weights only, bf16 on the GPU) and builds what inferd needs for a prompt:
#   tokens  - the prompt with each image's pad tokens replaced by content-keyed ids >= vocab (so the prefix cache
#             tells different images apart; inferd takes these rows' input embeddings from `embeds`),
#   embeds  - bf16 [n_image_tokens, hidden] image features in prompt order (raw bytes),
#   mrope   - interleaved M-RoPE positions [L, 3] (t, h, w) flattened, and rope_delta for the generated tokens.
import collections
import hashlib
import json
import os
import threading
import time

import numpy as np
import torch
from safetensors import safe_open
from transformers import AutoProcessor
from transformers.models.qwen3_5 import modeling_qwen3_5 as qm
from transformers.models.qwen3_5.configuration_qwen3_5 import Qwen3_5VisionConfig

from vision_common import Budget, image_identity, image_keys, load_image  # noqa: F401  (load_image used below)


_E2M1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6, -0.0, -0.5, -1, -1.5, -2, -3, -4, -6], dtype=torch.float32)


def dequant(sd):
    """Quantized vision weights (Flash-Next FP4-Local, modelopt) -> bf16: MXFP8 (e4m3 weight, e8m0 scale per 32) and
    W4A16 NVFP4 (two e2m1 per byte, low nibble first; e4m3 scale per 16, fp32 weight_scale_2). bf16 checkpoints pass."""
    out = {}
    for k, w in sd.items():
        if k.endswith((".weight_scale", ".weight_scale_2")):
            continue
        sc = sd.get(k + "_scale") if k.endswith(".weight") else None
        if sc is None:
            out[k] = w
        elif w.dtype == torch.float8_e4m3fn:  # MXFP8
            e = torch.exp2(sc.to(torch.float32) - 127.0)
            out[k] = (w.to(torch.float32).view(w.shape[0], -1, 32) * e[:, :, None]).view(w.shape[0], -1).to(torch.bfloat16)
        else:  # NVFP4
            lo, hi = (w & 0xF).long(), (w >> 4).long()
            v = torch.stack([_E2M1[lo], _E2M1[hi]], dim=-1).view(w.shape[0], -1)  # [N, K]
            g = sc.to(torch.float32) * sd[k + "_scale_2"].to(torch.float32)
            out[k] = (v.view(w.shape[0], -1, 16) * g[:, :, None]).view(w.shape[0], -1).to(torch.bfloat16)
    return out


class Vision:
    concurrent = True  # serve.py runs prepare() without its global lock: only the tower + feature cache are locked here
    def __init__(self, model_dir):
        raw = json.load(open(f"{model_dir}/config.json"))
        vc = Qwen3_5VisionConfig(**{k: v for k, v in raw["vision_config"].items() if k != "model_type"})
        vc._attn_implementation = os.environ.get("VISION_ATTN", "sdpa")
        self.merge = vc.spatial_merge_size
        self.vocab = raw.get("text_config", raw)["vocab_size"]
        self.image_token = raw["image_token_id"]
        self.dev = torch.device("cuda")
        t0 = time.time()
        model = qm.Qwen3_5VisionModel(vc)
        sd = {}
        idx = json.load(open(f"{model_dir}/model.safetensors.index.json"))["weight_map"]
        files = sorted({f for k, f in idx.items() if k.startswith("model.visual.")})
        for fn in files:
            with safe_open(f"{model_dir}/{fn}", framework="pt", device="cpu") as f:
                for k in f.keys():
                    if k.startswith("model.visual."):
                        sd[k.removeprefix("model.visual.")] = f.get_tensor(k)
        sd = dequant(sd)
        model.load_state_dict(sd, strict=True)
        self.model = model.to(self.dev, torch.bfloat16).eval()
        try:
            self.proc = AutoProcessor.from_pretrained(model_dir)
        except ValueError as e:  # a processor that is remote code: never run from a checkpoint
            if "custom code" not in str(e):
                raise
            self.proc = None
        if self.proc is None or not hasattr(self.proc, "image_processor"):
            # Qwen4-35B-A3B (2026-12-04): its processor is remote code (processing_qwen4.Qwen4VLProcessor); its image side is
            # the stock Qwen2VLImageProcessorFast that preprocessor_config.json names, and its image placeholder is the
            # Qwen VL one (<|image_pad|>, expanded to grid / merge^2 tokens), so a stock Qwen2VLProcessor over this
            # folder's tokenizer and chat template does the same work
            from transformers import AutoTokenizer, Qwen2VLImageProcessorFast, Qwen2VLProcessor, Qwen2VLVideoProcessor
            pc = json.load(open(f"{model_dir}/preprocessor_config.json"))
            if pc.get("image_processor_type") not in ("Qwen2VLImageProcessorFast", "Qwen2VLImageProcessor"):
                raise ValueError(f"unsupported image processor {pc.get('image_processor_type')!r}")
            keep = ("size", "patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std")
            ipr = Qwen2VLImageProcessorFast(**{k: pc[k] for k in keep if k in pc})
            tk = AutoTokenizer.from_pretrained(model_dir)
            tpl = open(f"{model_dir}/chat_template.jinja").read() if os.path.exists(f"{model_dir}/chat_template.jinja") else tk.chat_template
            vpr = Qwen2VLVideoProcessor(**{k: pc[k] for k in keep if k in pc and k != "size"})  # required by the class; images only here
            self.proc = Qwen2VLProcessor(image_processor=ipr, tokenizer=tk, video_processor=vpr, chat_template=tpl)
        try:
            ip = self.proc.image_processor.to_dict()
        except Exception:
            ip = {k: v for k, v in vars(self.proc.image_processor).items() if not k.startswith("_")}
        self.prep_digest = hashlib.sha256(json.dumps({"processor": ip, "vision": raw.get("vision_config"),
                                                      "vocab": self.vocab, "image_token": self.image_token},
                                                     sort_keys=True, default=str).encode()).digest()
        # torch.compile (VISION_COMPILE=1, default): fuses the tower's elementwise ops, one dynamic-shape graph for
        # every image size (2026-11-26: 1344 px 351 -> 275 ms, 896 px 130 -> 104 ms; ~11 s to compile, done here)
        if os.environ.get("VISION_COMPILE", "1") == "1":
            self.model = torch.compile(self.model, dynamic=True)
        self.fcache, self.fbytes, self.fcap = collections.OrderedDict(), 0, 1 << 62
        self.lock = threading.Lock()
        self.stats = {"images": 0, "encode_s": 0.0, "tokens": 0}
        import base64, io
        from PIL import Image
        for px in (448, 896):  # warm-up: CUDA kernels, cuDNN/flash autotune, the compiled graph
            b = io.BytesIO()
            Image.new("RGB", (px, px), (px % 251, 90, 160)).save(b, "PNG")
            url = "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()
            self.prepare([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}])
        print(f"vision: Qwen3.5 tower loaded and warmed in {time.time() - t0:.1f}s ({len(sd)} tensors)", flush=True)
        self.stats = {"images": 0, "encode_s": 0.0, "tokens": 0}
        self.fcache, self.fbytes = collections.OrderedDict(), 0
        self.fcap = int(os.environ.get("VISION_FEAT_CACHE_MB", "1024")) << 20

    def rope(self, ids, grids):
        """Qwen3.5 get_rope_index for one prompt (images only): positions [L, 3] and the delta after the prompt."""
        L = len(ids)
        pos = np.zeros((L, 3), np.int64)
        is_img = ids == self.image_token
        i, cur, k = 0, 0, 0
        while i < L:
            if not is_img[i]:
                j = i
                while j < L and not is_img[j]:
                    j += 1
                pos[i:j] = (np.arange(j - i) + cur)[:, None]
                cur += j - i
                i = j
            else:
                t, h, w = (int(x) for x in grids[k])
                h, w = h // self.merge, w // self.merge
                n = t * h * w
                tt, hh, ww = np.meshgrid(np.arange(t), np.arange(h), np.arange(w), indexing="ij")
                pos[i:i + n, 0] = tt.reshape(-1) + cur
                pos[i:i + n, 1] = hh.reshape(-1) + cur
                pos[i:i + n, 2] = ww.reshape(-1) + cur
                cur += max(h, w)
                i += n
                k += 1
        return pos, int(pos.max()) + 1 - L

    @torch.inference_mode()
    def prepare(self, messages, tools=None, **template_kw):
        """OpenAI chat messages with image parts -> (tokens, embeds bytes, mrope flat list, rope_delta)."""
        tm = {"t0": time.time()}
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
        tm["load"] = time.time()
        text = self.proc.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                             **template_kw)
        enc = self.proc(text=[text], images=images, return_tensors="pt")
        ids = enc["input_ids"][0].numpy().astype(np.int64)
        grid = enc["image_grid_thw"]
        if len(grid) != len(images):
            raise ValueError(f"processor returned {len(grid)} image grids for {len(images)} images")
        tm["proc"] = time.time()
        # tower features are kept by image identity (LRU, VISION_FEAT_CACHE_MB): only new images run the tower
        g = grid.numpy()
        idents = [image_identity(images[k], g[k], self.prep_digest) for k in range(len(images))]
        with self.lock:
            emb, nfeat, ntodo = self._features(enc, grid, idents, len(images))
        tm["tower"] = time.time()
        self.stats["images"] += len(images)
        self.stats["tower_runs"] = self.stats.get("tower_runs", 0) + ntodo
        return self._finish(ids, grid, idents, emb, nfeat, tm, len(images))

    def _features(self, enc, grid, idents, nimg):
        g = grid.numpy()
        rows = [int(np.prod(x)) for x in g]  # patch rows of each image in pixel_values
        off = np.concatenate([[0], np.cumsum(rows)])
        todo = [k for k in range(nimg) if idents[k] not in self.fcache]
        if todo:
            # The tower runs in batches of at most VISION_TOWER_PATCHES patch rows (an image larger than that runs on its
            # own), then the caching allocator is emptied (sparkprod, 17 Dec, 0.7.9 item 28). One forward over a whole
            # image pack (39 sheets, ~236k patch rows) kept ~9 GiB of activations reserved on a unified-memory Spark,
            # out of MemAvailable and invisible in RSS. VISION_TOWER_PATCHES=0: one batch, as before.
            budget = int(os.environ.get("VISION_TOWER_PATCHES", "32768"))
            batches, cur, cur_rows = [], [], 0
            for k in todo:
                if cur and budget > 0 and cur_rows + rows[k] > budget:
                    batches.append(cur)
                    cur, cur_rows = [], 0
                cur.append(k)
                cur_rows += rows[k]
            batches.append(cur)
            if self.dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.dev)
            for b in batches:
                pv = torch.cat([enc["pixel_values"][off[k]:off[k + 1]] for k in b]).to(self.dev, torch.bfloat16)
                out = self.model(pv, grid_thw=grid[b].to(self.dev))
                f = (out.pooler_output if hasattr(out, "pooler_output") else out).to(torch.bfloat16).contiguous()
                f = f.view(torch.uint16).cpu().numpy().astype("<u2")
                del pv, out
                o = 0
                for k in b:
                    n = rows[k] // (self.merge ** 2)
                    self.fcache[idents[k]] = f[o:o + n]
                    self.fbytes += f[o:o + n].nbytes
                    o += n
            enc["pixel_values"] = None  # the request's patches (fp32, ~1.4 GB for a 39-sheet pack): not needed any more
            if self.dev.type == "cuda":
                pa, pr = torch.cuda.max_memory_allocated(self.dev), torch.cuda.max_memory_reserved(self.dev)
                torch.cuda.empty_cache()
                print(f"vision: tower {len(todo)} image(s), {sum(rows[k] for k in todo)} patch rows in {len(batches)} "
                      f"batch(es) (VISION_TOWER_PATCHES {budget}); peak allocated {pa / 2**30:.2f} GiB, reserved "
                      f"{pr / 2**30:.2f} GiB, after empty_cache {torch.cuda.memory_reserved(self.dev) / 2**30:.2f} GiB",
                      flush=True)
            while self.fbytes > self.fcap and len(self.fcache) > nimg:
                _, old = self.fcache.popitem(last=False)
                self.fbytes -= old.nbytes
        for k in range(nimg):
            self.fcache.move_to_end(idents[k])
        emb = b"".join(self.fcache[idents[k]].tobytes() for k in range(nimg))
        nfeat = sum(self.fcache[idents[k]].shape[0] for k in range(nimg))
        return emb, nfeat, len(todo)

    def _finish(self, ids, grid, idents, emb, nfeat, tm, nimg):
        pos, delta = self.rope(ids, grid.numpy())
        tokens = ids.copy()
        pads = np.flatnonzero(ids == self.image_token)
        if len(pads) != nfeat:
            raise ValueError(f"{len(pads)} image pad tokens for {nfeat} image features")
        start = 0
        for k, g in enumerate(grid.numpy()):
            n = int(np.prod(g)) // (self.merge ** 2)
            tokens[pads[start:start + n]] = image_keys(idents[k], n, self.vocab)
            start += n
        self.stats["tokens"] += len(pads)
        tm["keys"] = time.time()
        ks = list(tm)
        self.last = {k: round((tm[k] - tm[p]) * 1000, 1) for p, k in zip(ks, ks[1:])}
        if os.environ.get("VISION_TIMING") == "1":
            print(f"vision: {nimg} image(s), {len(pads)} tokens, ms {self.last}", flush=True)
        return tokens.tolist(), emb, pos.reshape(-1).tolist(), delta
