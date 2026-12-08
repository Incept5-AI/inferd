"""Host-only checks for vision_ds.py (no GPU, no tower weights), 2026-12-08.

  python test_vision_ds.py [CKPT_DIR]

1. The processor against mlx_vlm 0.7.8's own deepseek_v41 functions (needs mlx_vlm importable, i.e. a Mac):
   resize plan, span types and patches for images of many sizes and aspect ratios.
2. With CKPT_DIR (config.json, tokenizer and chat_template.jinja of the checkpoint; no weights): prepare() with a stub
   tower renders the same text as the text path, and expands every <｜deepseek_image｜> to h * (w + 1) + 2 ids >= vocab,
   with the text ids around each span unchanged.
"""
import base64
import io
import json
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import vision_ds  # noqa: E402

VC = {"num_hidden_layers": 32, "hidden_size": 1024, "num_attention_heads": 16, "intermediate_size": 2816,
      "patch_size": 14, "rope_theta": 10000, "downsample_ratio": 3, "max_image_tokens": 1024, "min_pixels": 295936,
      "max_wh_ratio": None}
SIZES = [(1, 1), (16, 16), (100, 37), (448, 448), (640, 480), (1240, 1754), (1920, 1080), (4000, 3000),
         (8000, 50), (50, 8000), (3000, 20), (20, 3000), (513, 2049), (14, 14 * 400), (6000, 6000)]


def test_image(w, h, seed=0):
    rng = np.random.default_rng(seed + w * 7 + h)
    a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    img = Image.fromarray(a)
    ImageDraw.Draw(img).text((2, 2), "inferd", fill=(0, 0, 0))
    return img


def check_processor():
    try:
        from mlx_vlm.models.deepseek_v41 import processing_deepseek_v41 as ref
        from mlx_vlm.models.deepseek_v41.config import ModelConfig
    except Exception as e:  # not a Mac with mlx_vlm
        print(f"SKIP processor vs mlx_vlm: {e}")
        return True
    cfg = ModelConfig.from_dict({"vision_config": dict(VC), "image_token_id": 129264})
    for k, v in [("vision_patch_size", 14), ("vision_downsample_ratio", 3), ("vision_max_image_tokens", 1024),
                 ("vision_min_pixels", 295936), ("vision_max_wh_ratio", None)]:
        assert getattr(cfg, k) == v, (k, getattr(cfg, k))
    ok = True
    for (w, h) in SIZES:
        img = test_image(w, h)
        a = vision_ds.plan_image_grid(w, h, VC)
        b = ref.plan_image_grid(w, h, cfg)
        pa, vha, vwa, lha, lwa = vision_ds.image_patches(img, VC)
        pb, vhb, vwb, lhb, lwb = ref.load_image(img, cfg)
        pb = np.array(pb)
        ta, tb = vision_ds.image_token_types(lha, lwa), ref.image_token_types(lhb, lwb)
        same = (a == tuple(b) and (vha, vwa, lha, lwa) == (vhb, vwb, lhb, lwb) and ta == tb and pa.shape == pb.shape)
        diff = float(np.abs(pa - pb).max()) if pa.shape == pb.shape else float("nan")
        n = vision_ds.num_image_tokens(lha, lwa)
        same = same and diff == 0.0 and n == len(ta) == ref.num_image_tokens(lhb, lwb) and n <= 1024
        ok &= same
        print(f"{'ok  ' if same else 'FAIL'} {w}x{h}: vit {vha}x{vwa} ({vha * vwa} patches) llm {lha}x{lwa} span {n}"
              f" | max|dpatch| {diff}")
    return ok


class _StubTower:
    def encode_one(self, patches, vh, vw, lh, lw):
        import torch
        return torch.zeros(vision_ds.num_image_tokens(lh, lw), vision_ds.HIDDEN, dtype=torch.bfloat16), None


def check_prepare(ckpt):
    import threading
    import collections
    from transformers import AutoTokenizer
    raw = json.load(open(f"{ckpt}/config.json"))
    v = vision_ds.Vision.__new__(vision_ds.Vision)
    v.vc = vision_ds.check_config(raw)
    v.tok = AutoTokenizer.from_pretrained(ckpt)
    assert v.tok.convert_tokens_to_ids(vision_ds.IMAGE_TOKEN) == vision_ds.IMAGE_TOKEN_ID
    v.prep_digest = b"test"
    v.tower = _StubTower()
    v.encode_image = lambda img, prep=None: v.tower.encode_one(None, *(prep or vision_ds.image_patches(img, v.vc))[1:])[0]
    v.stats, v.lock, v.fcache, v.fbytes, v.fcap = {"images": 0, "encode_s": 0.0, "tokens": 0}, threading.Lock(), \
        collections.OrderedDict(), 0, 1 << 30

    def url(img):
        b = io.BytesIO()
        img.save(b, "PNG")
        return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()

    imgs = [test_image(448, 448), test_image(1240, 1754, 1), test_image(448, 448)]  # the third repeats the first
    msgs = [{"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "text", "text": "Compare these."},
                                         {"type": "image_url", "image_url": {"url": url(imgs[0])}},
                                         {"type": "image_url", "image_url": {"url": url(imgs[1])}}]},
            {"role": "assistant", "content": "They differ."},
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url(imgs[2])}},
                                         {"type": "text", "text": "And this one?"}]}]
    ok = True
    for kw in ({}, {"enable_thinking": False}, {"reasoning_effort": "high"}):
        tokens, emb, mrope, delta = v.prepare(msgs, **kw)
        # the text path's rendering of the same messages (image blocks kept as blocks)
        text = v.tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False, **kw)
        ids = v.tok.encode(text, add_special_tokens=False)
        slots = [i for i, t in enumerate(ids) if t == vision_ds.IMAGE_TOKEN_ID]
        spans = [vision_ds.num_image_tokens(*vision_ds.plan_image_grid(im.width, im.height, v.vc)[:2]) for im in imgs]
        exp_len = len(ids) - len(slots) + sum(spans)
        text_ids = [t for t in tokens if t < vision_ds.VOCAB]
        img_ids = [t for t in tokens if t >= vision_ds.VOCAB]
        same = (len(slots) == 3 and len(tokens) == exp_len and len(emb) == 2 * vision_ds.HIDDEN * sum(spans)
                and text_ids == [t for t in ids if t != vision_ds.IMAGE_TOKEN_ID] and len(img_ids) == sum(spans)
                and mrope is None and delta == 0 and ids[0] == v.tok.convert_tokens_to_ids("<｜begin▁of▁sentence｜>")
                and all(t < vision_ds.VOCAB + (1 << 24) for t in img_ids))
        # spans in prompt order, contiguous; the repeated image gets the same ids as the first
        pos, k, starts = 0, 0, []
        for i, t in enumerate(tokens):
            if t >= vision_ds.VOCAB and (i == 0 or tokens[i - 1] < vision_ds.VOCAB):
                starts.append(i)
        same = same and len(starts) == 3
        if same:
            a = tokens[starts[0]:starts[0] + spans[0]]
            c = tokens[starts[2]:starts[2] + spans[2]]
            b = tokens[starts[1]:starts[1] + spans[1]]
            same = a == c and a != b[:len(a)] and all(t >= vision_ds.VOCAB for t in a + b + c)
        ok &= same
        print(f"{'ok  ' if same else 'FAIL'} prepare {kw}: {len(ids)} text-path ids, 3 placeholders -> {len(tokens)} "
              f"ids (spans {spans}), tower runs {v.stats.get('tower_runs')}")
    # placeholder text from a user is refused by the template
    try:
        v.prepare([{"role": "user", "content": [{"type": "text", "text": vision_ds.IMAGE_TOKEN},
                                                {"type": "image_url", "image_url": {"url": url(imgs[0])}}]}])
        print("FAIL placeholder text accepted")
        ok = False
    except Exception as e:
        print(f"ok   placeholder text refused: {type(e).__name__}: {str(e)[:90]}")
    try:
        vision_ds.check_config({"text_config": {"vocab_size": 129281, "hidden_size": 5120}, "vision_config": VC})
        ok = False
        print("FAIL wrong vocab accepted")
    except ValueError as e:
        print(f"ok   wrong vocab refused: {e}")
    return ok


if __name__ == "__main__":
    ok = check_processor()
    if len(sys.argv) > 1:
        ok &= check_prepare(sys.argv[1])
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)
