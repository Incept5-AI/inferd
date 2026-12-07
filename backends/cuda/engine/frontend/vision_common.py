# Shared by the vision modules (vision_qwen.py, vision_ink.py): image loading and limits, content-keyed prefix-cache
# ids. Copied from the Metal engine's frontend/vision.py (engine/frontend), without MLX.
import base64, collections, hashlib, io, json, urllib.request

import threading
_decoded_lock = threading.Lock()
_decoded = collections.OrderedDict()  # sha256(encoded bytes) -> decoded image (LRU, INFERD_IMAGE_CACHE entries)

from PIL import Image

import image_decode  # this directory (serve.py puts it on sys.path)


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


def load_image(url, budget=None):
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
    # Decoded only as PNG / JPEG / WebP / GIF, in a killable child process by default (image_decode.py; Codex review
    # 2026-11-04, R01): the data: URL's media type does not restrict the decoder, the allowlist does.
    remaining = None if budget is None else budget.max_pixels - budget.pixels
    # decoded images are kept by content (2026-11-26, inferd-spark): an agent re-sends every earlier image each turn
    key = hashlib.sha256(data).digest()
    with _decoded_lock:
        img = _decoded.get(key)
        if img is not None:
            _decoded.move_to_end(key)
    if img is not None:
        if remaining is not None and img.size[0] * img.size[1] > remaining:
            raise ValueError(f"images exceed the per-request budget of {budget.max_pixels:,} pixels")
        if budget is not None:
            budget.add(len(data), img.size[0] * img.size[1])
        return img
    try:
        img = image_decode.decode(data, MAX_IMAGE_PIXELS, remaining)
    except image_decode.DecodeError as e:
        if e.kind == "budget":
            raise ValueError(f"images exceed the per-request budget of {budget.max_pixels:,} pixels") from None
        raise ValueError(str(e)) from None
    w, h = img.size
    if budget is not None:
        budget.add(len(data), w * h)
    with _decoded_lock:
        _decoded[key] = img
        while len(_decoded) > _env_int("INFERD_IMAGE_CACHE", 64):
            _decoded.popitem(last=False)
    return img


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


