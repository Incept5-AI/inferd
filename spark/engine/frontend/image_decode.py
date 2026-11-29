# Image decoding for vision.py, isolated from the server (Codex review 2026-11-04, R01). Only the formats the API
# documents are ever identified or decoded: PNG, JPEG, WebP and GIF (first frame). Pillow tries only those plugins, so
# a payload in any other format (XBM, JPEG 2000, TIFF, ...) is refused at its header, before any other decoder runs.
# By default the decode runs in a child process with a deadline (INFERD_IMAGE_DECODE_TIMEOUT, 10 s): a decoder that
# stalls is killed, and one that corrupts memory takes down only the child. A thread cannot be stopped that way, and
# the vision path holds the server's vision lock while it decodes. INFERD_IMAGE_DECODE=inline decodes in-process.
# Pure Pillow, no MLX: the child imports nothing else. Child protocol: image bytes on stdin; stdout is one JSON line,
# {"ok": true, "w": W, "h": H} followed by W*H*3 RGB bytes, or {"ok": false, "error": "...", "kind": "..."}.
#   python -I image_decode.py MAX_PIXELS BUDGET_PIXELS < image
import io, json, os, subprocess, sys, time

FORMATS = ("PNG", "JPEG", "WEBP", "GIF")


class DecodeError(ValueError):
    def __init__(self, message, kind="unreadable"):
        super().__init__(message)
        self.kind = kind


def decode_inline(data, max_pixels, budget_pixels=None):
    """bytes -> RGB PIL image. DecodeError kinds: unreadable, pixels (over max_pixels), budget (over budget_pixels)."""
    from PIL import Image
    Image.MAX_IMAGE_PIXELS = max_pixels  # decompression-bomb guard (PIL raises only above 2x this; checked below)
    try:
        img = Image.open(io.BytesIO(data), formats=FORMATS)  # lazy: only the header is parsed here
        w, h = img.size
    except Exception as e:
        raise DecodeError(f"unreadable image (supported formats: {', '.join(FORMATS)}): {e}") from None
    if w * h > max_pixels:
        raise DecodeError(f"image has {w * h:,} pixels (limit {max_pixels:,})", "pixels")
    if budget_pixels is not None and w * h > budget_pixels:
        raise DecodeError(f"{w * h:,} pixels", "budget")
    try:
        return img.convert("RGB")
    except Exception as e:
        raise DecodeError(f"unreadable image: {e}") from None


def _child_cmd(max_pixels, budget_pixels):
    return [sys.executable, "-I", os.path.abspath(__file__), str(max_pixels),
            str(-1 if budget_pixels is None else budget_pixels)]


def decode_child(data, max_pixels, budget_pixels=None, timeout=10.0, cmd=None):
    """decode_inline in a child process killed after `timeout` seconds."""
    from PIL import Image
    try:
        p = subprocess.run(cmd or _child_cmd(max_pixels, budget_pixels), input=data, capture_output=True,
                           timeout=timeout)
    except subprocess.TimeoutExpired:  # run() kills the child before raising
        raise DecodeError(f"image decoding took longer than {timeout:g} s (INFERD_IMAGE_DECODE_TIMEOUT)",
                          "timeout") from None
    head, _, raw = p.stdout.partition(b"\n")
    try:
        meta = json.loads(head)
    except ValueError:
        meta = None
    if p.returncode != 0 or not isinstance(meta, dict):
        raise DecodeError(f"image decoder failed (exit {p.returncode})", "crashed")
    if not meta.get("ok"):
        raise DecodeError(str(meta.get("error", "unreadable image"))[:500], meta.get("kind", "unreadable"))
    w, h = int(meta["w"]), int(meta["h"])
    if not (0 < w * h <= max_pixels) or len(raw) != w * h * 3:
        raise DecodeError("image decoder returned a malformed image", "crashed")
    return Image.frombytes("RGB", (w, h), raw)


class _Worker:
    """A persistent decoder process (2026-11-26, inferd-spark): the same isolation as decode_child (a separate process,
    killed on timeout or crash, the parent only trusts width x height x 3 bytes back) without paying a Python start and
    a PIL import (~40-60 ms) per image. Retired after `MAX_JOBS` images."""
    MAX_JOBS = 256

    def __init__(self):
        import subprocess
        self.p = subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--worker"], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=0)
        self.jobs = 0

    def kill(self):
        try:
            self.p.kill()
            self.p.wait(timeout=5)
        except Exception:
            pass

    def _read(self, n, deadline):
        import select
        fd, buf = self.p.stdout.fileno(), bytearray()
        while len(buf) < n:
            left = deadline - time.monotonic()
            if left <= 0 or not select.select([fd], [], [], left)[0]:
                raise TimeoutError
            chunk = os.read(fd, min(n - len(buf), 1 << 20))
            if not chunk:
                raise EOFError
            buf += chunk
        return bytes(buf)

    def run(self, data, max_pixels, budget_pixels, timeout):
        import struct
        self.jobs += 1
        deadline = time.monotonic() + timeout
        self.p.stdin.write(struct.pack("<qqq", len(data), max_pixels, -1 if budget_pixels is None else budget_pixels))
        self.p.stdin.write(data)
        head = self._read(8, deadline)
        meta = json.loads(self._read(struct.unpack("<q", head)[0], deadline))
        if not meta.get("ok"):
            raise DecodeError(str(meta.get("error", "unreadable image"))[:500], meta.get("kind", "unreadable"))
        w, h = int(meta["w"]), int(meta["h"])
        if not (0 < w * h <= max_pixels):
            raise DecodeError("image decoder returned a malformed image", "crashed")
        from PIL import Image
        return Image.frombytes("RGB", (w, h), self._read(w * h * 3, deadline))


_pool, _pool_lock = [], None


def decode_pooled(data, max_pixels, budget_pixels=None, timeout=10.0):
    global _pool_lock
    import threading
    if _pool_lock is None:
        _pool_lock = threading.Lock()
    with _pool_lock:
        w = _pool.pop() if _pool else None
    if w is None or w.p.poll() is not None:
        w = _Worker()
    try:
        img = w.run(data, max_pixels, budget_pixels, timeout)
    except DecodeError:  # the image's fault, the worker is fine
        with _pool_lock:
            _pool.append(w)
        raise
    except TimeoutError:
        w.kill()
        raise DecodeError(f"image decoding took longer than {timeout:g} s (INFERD_IMAGE_DECODE_TIMEOUT)",
                          "timeout") from None
    except Exception:
        w.kill()
        raise DecodeError("image decoder failed", "crashed") from None
    if w.jobs >= _Worker.MAX_JOBS or len(_pool) >= 8:  # retire old workers; keep at most 8 idle
        w.kill()
    else:
        with _pool_lock:
            _pool.append(w)
    return img


def decode(data, max_pixels, budget_pixels=None):
    """INFERD_IMAGE_DECODE: pool (default: persistent killable worker processes), subprocess (one process per image),
    inline (in this process)."""
    mode = os.environ.get("INFERD_IMAGE_DECODE", "pool")
    if mode == "inline":
        return decode_inline(data, max_pixels, budget_pixels)
    try:
        timeout = float(os.environ.get("INFERD_IMAGE_DECODE_TIMEOUT") or 10)
    except ValueError:
        timeout = 10.0
    if mode == "pool":
        return decode_pooled(data, max_pixels, budget_pixels, timeout=max(timeout, 0.1))
    return decode_child(data, max_pixels, budget_pixels, timeout=max(timeout, 0.1))


def _main():
    max_pixels, budget = int(sys.argv[1]), int(sys.argv[2])
    data = sys.stdin.buffer.read()
    out = sys.stdout.buffer
    try:
        img = decode_inline(data, max_pixels, None if budget < 0 else budget)
    except DecodeError as e:
        out.write(json.dumps({"ok": False, "error": str(e), "kind": e.kind}).encode() + b"\n")
        return
    out.write(json.dumps({"ok": True, "w": img.size[0], "h": img.size[1]}).encode() + b"\n")
    out.write(img.tobytes())


def _worker_main():
    import struct
    inp, out = sys.stdin.buffer, sys.stdout.buffer

    def read(n):
        b = bytearray()
        while len(b) < n:
            c = inp.read(n - len(b))
            if not c:
                sys.exit(0)
            b += c
        return bytes(b)

    while True:
        n, max_pixels, budget = struct.unpack("<qqq", read(24))
        data = read(n)
        try:
            img = decode_inline(data, max_pixels, None if budget < 0 else budget)
            meta, pix = json.dumps({"ok": True, "w": img.size[0], "h": img.size[1]}).encode(), img.tobytes()
        except DecodeError as e:
            meta, pix = json.dumps({"ok": False, "error": str(e), "kind": e.kind}).encode(), b""
        out.write(struct.pack("<q", len(meta)) + meta)
        out.write(pix)
        out.flush()


if __name__ == "__main__":
    _worker_main() if "--worker" in sys.argv else _main()
