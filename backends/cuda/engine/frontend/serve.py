# OpenAI-compatible HTTP front end for inferd (the native engine).
# Handles chat templating and tokenization, streams tokens back as SSE; inferd does all model work.
#   python serve.py --model <dir> --socket <run dir>/inferd.sock --port 8300 [--name qwen3.8-27b] (run.sh starts both)
import argparse, array, asyncio, base64, collections, contextlib, glob, hmac, ipaddress, itertools, json, math, os, re
import stat, sys, threading, time, uuid

from jinja2 import TemplateError

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, StreamingResponse
from transformers import AutoTokenizer

TRUST = """\
Trust model: inferd serves one trusted local user. Anyone who can reach the HTTP port (or the engine's Unix socket)
can run generations and create, offload or delete any context or session: names are not ownership, and there are no
per-user namespaces or quotas. By default the front end listens on 127.0.0.1 only, which still admits every local
process. INFERD_API_KEY=<secret> makes every endpoint (including /health) require "Authorization: Bearer <secret>";
it is required (the server refuses to start without one, 16+ characters) when --host is not a loopback address.
One key is one tenant: it authenticates, it does not isolate agents from each other.
Images: inline data: URLs only. INFERD_IMAGE_URLS=1 lets callers make the server fetch any http(s) URL (internal
hosts and redirects included) and INFERD_IMAGE_FILES=1 lets them read any file this user can read: enable them only
when every caller is trusted with that access.
Limits (environment; overload answers HTTP 503 with Retry-After, oversized input 413, malformed input 400):
  INFERD_MAX_BODY_MB (100) request body; INFERD_MAX_INFLIGHT (256) requests in progress, streams included;
  INFERD_MAX_INFLIGHT_MB (1024) their bodies together; INFERD_MAX_PREPROCESS (16) concurrent tokenize/render/vision
  jobs, waiting at most INFERD_PREPROCESS_WAIT s (60); INFERD_MAX_MESSAGES (10000); INFERD_MAX_PROMPT_CHARS
  (8000000) message text; INFERD_MAX_PROMPT_TOKENS (1048576); INFERD_MAX_OUTPUT_TOKENS (262144) max_tokens;
  INFERD_EVENT_QUEUE (8192) unread engine events per request before a non-reading client's request is cancelled;
  INFERD_RETRY_AFTER (2) s; INFERD_TOKCACHE_MB (256) tokenizer cache; INFERD_MAX_CONTEXTS (256);
  INFERD_MAX_SESSIONS (4096) session ids kept (least recently used idle ones are dropped from the engine);
  INFERD_SESSION_TTL (0 = never) seconds before an idle session is dropped.
"""

ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP front end for inferd.", epilog=TRUST,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True)
ap.add_argument("--socket", default="/tmp/inferd.sock", help="inferd's Unix socket (run.sh: an owner-only directory)")
ap.add_argument("--host", default="127.0.0.1", help="anything but loopback requires INFERD_API_KEY")
ap.add_argument("--port", type=int, default=8300)
ap.add_argument("--name", default="qwen3.8-27b")
ap.add_argument("--max-model-len", type=int, default=0,
                help="context window reported by /v1/models and /tokenize (run.sh passes MAX_CTX); 0 = not reported")
_FRONTEND_DIR = os.path.dirname(os.path.abspath(__file__))
for _mk_dir in (
    _FRONTEND_DIR,
    os.path.normpath(os.path.join(_FRONTEND_DIR, "..", "frontend_nc")),
    os.path.normpath(os.path.join(_FRONTEND_DIR, "..", "..", "..", "metal", "frontend")),
):
    if os.path.isfile(os.path.join(_mk_dir, "mongrel_kv_bridge.py")):
        if _mk_dir not in sys.path:
            sys.path.insert(0, _mk_dir)
        break
import mongrel_kv_bridge as _mongrelkv  # noqa: E402
_mongrelkv.add_cli_args(ap)
args = ap.parse_args()
try:
    MONGREL_KV = _mongrelkv.MongrelKvConfig.from_args(
        args,
        model_dir=args.model,
        cuda_state_dtype=os.environ.get("STATE", ""),
        allow_sparse_swa=True,
        allow_nonzero_pos_offset=False,
    )
    MONGREL_KV_PAGES = (
        _mongrelkv.MongrelKvPageStore(materialize_root=MONGREL_KV.allowed_dirs[0])
        if MONGREL_KV.enabled
        else None
    )
except ValueError as _mk_err:
    sys.exit(f"serve: {_mk_err}")


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


API_KEY = os.environ.get("INFERD_API_KEY") or None
if not _loopback(args.host) and (API_KEY is None or len(API_KEY) < 16):
    sys.exit(f"serve: --host {args.host} is not loopback: set INFERD_API_KEY (16+ characters) first. " + TRUST)


def _env_num(name, default, lo, hi, cast=int):
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        v = cast(raw)
    except ValueError:
        sys.exit(f"serve: {name}={raw!r} is not a number")
    if not (math.isfinite(v) and lo <= v <= hi):
        sys.exit(f"serve: {name}={raw} is outside {lo}..{hi}")
    return v


class LIM:  # service-wide budgets (Codex review R02, R12), all checked before the expensive work
    body = _env_num("INFERD_MAX_BODY_MB", 100, 1, 4096) << 20
    inflight = _env_num("INFERD_MAX_INFLIGHT", 256, 1, 1 << 20)
    inflight_bytes = _env_num("INFERD_MAX_INFLIGHT_MB", 1024, 1, 1 << 20) << 20
    preprocess = _env_num("INFERD_MAX_PREPROCESS", 16, 1, 1024)
    preprocess_wait = _env_num("INFERD_PREPROCESS_WAIT", 60.0, 0.0, 86400.0, float)
    messages = _env_num("INFERD_MAX_MESSAGES", 10000, 1, 1 << 24)
    prompt_chars = _env_num("INFERD_MAX_PROMPT_CHARS", 8_000_000, 1, 1 << 34)
    prompt_tokens = _env_num("INFERD_MAX_PROMPT_TOKENS", 1 << 20, 1, 1 << 30)
    output_tokens = _env_num("INFERD_MAX_OUTPUT_TOKENS", 262144, 1, (1 << 31) - 1)
    event_queue = _env_num("INFERD_EVENT_QUEUE", 8192, 16, 1 << 24)
    retry_after = _env_num("INFERD_RETRY_AFTER", 2, 1, 3600)
    tokcache = _env_num("INFERD_TOKCACHE_MB", 256, 0, 1 << 20) << 20
    contexts = _env_num("INFERD_MAX_CONTEXTS", 256, 1, 1 << 20)
    sessions = _env_num("INFERD_MAX_SESSIONS", 4096, 1, 1 << 24)
    session_ttl = _env_num("INFERD_SESSION_TTL", 0.0, 0.0, 1e9, float)

tok = AutoTokenizer.from_pretrained(args.model)
# Stop ids: generation_config.json when the checkpoint has one, else config.json (e.g. mlx-community Qwen3.5-9B).
_cfg_path = next(p for p in (f"{args.model}/generation_config.json", f"{args.model}/config.json") if os.path.exists(p))
gen_cfg = json.load(open(_cfg_path))
eos = gen_cfg.get("eos_token_id", gen_cfg.get("text_config", {}).get("eos_token_id", []))
_end = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|eot|>", "<end_of_turn>", "<turn|>") if t in tok.get_vocab()]
STOP = sorted(set(i for i in (eos if isinstance(eos, list) else [eos]) + _end if i is not None))
THINK_END = "</think>"


def _gen_default(key, ok):
    """A sampling default from the checkpoint's generation_config.json (vLLM's --generation-config auto), or None."""
    if not _cfg_path.endswith("generation_config.json"):
        return None
    v = gen_cfg.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and ok(v) else None


# Sampling defaults for fields a request omits (2026-11-25): as vLLM, from generation_config.json (Qwen3.8: temperature
# 1.0, top_k 20, top_p 0.95; Inkling: temperature 1.0), else temperature 1.0 and no truncation. The engine samples on the
# GPU (src/sampler.h), speculative rows included. INFERD_SAMPLING_DEFAULTS=greedy restores the old behaviour for
# requests that send no temperature (greedy; the other fields still apply when sent).
_GREEDY_DEFAULT = os.environ.get("INFERD_SAMPLING_DEFAULTS", "") == "greedy"
DEFAULTS = {
    "temperature": 0.0 if _GREEDY_DEFAULT else float(_gen_default("temperature", lambda v: 0 <= v <= 2) if
                                                    _gen_default("temperature", lambda v: 0 <= v <= 2) is not None else 1.0),
    "top_p": float(_gen_default("top_p", lambda v: 0 < v <= 1) or 1.0),
    "top_k": int(_gen_default("top_k", lambda v: v == int(v) and -1 <= v <= 1 << 20) or 0),
    "min_p": float(_gen_default("min_p", lambda v: 0 <= v <= 1) or 0.0),
    "repetition_penalty": float(_gen_default("repetition_penalty", lambda v: 0 < v <= 100) or 1.0),
}
# Qwen4-35B-A3B (2026-12-04): its template takes efforts xhigh / high / low / off; the API's none / medium / max map onto
# them. Sampling defaults follow the model card, by thinking mode, for the fields a request omits.
try:
    QWEN4 = json.load(open(os.path.join(args.model, "config.json"))).get("model_type") == "qwen4_moe"
except (OSError, ValueError):
    QWEN4 = False
QWEN4_PRESET = {True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                False: {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}}


def q4_kw(kw):
    """chat_template_kwargs -> the Qwen4 template's efforts (no-op for other models)."""
    if not QWEN4 or kw.get("reasoning_effort") not in ("none", "medium", "max"):
        return kw
    eff = {"none": "off", "medium": "high", "max": "xhigh"}[kw["reasoning_effort"]]
    return {**kw, "reasoning_effort": eff, **({"enable_thinking": False} if eff == "off" else {})}


VOCAB_N = len(tok)  # ids at or above it (lm_head padding) are never sampled
app = FastAPI()
ids = itertools.count(1)

# Vision: only for checkpoints that carry the vision tower's weights (the mlx-community 27B 4-bit build has none).
_vision = None
_emb_ids = itertools.count(1)
_vision_lock = threading.Lock()  # one image encode at a time (MLX in worker threads)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I: our own vision.py
import structured  # response_format: JSON extraction, schema validation, retries (structured.py)
# Model-family profile (frontend/profiles, from the Mac engine): None for every model but those with their own reply
# format (Inkling 2: segment markers instead of <think>); consulted in render, split, drain_split and the non-streaming
# split. With None (Qwen, Gemma) nothing below changes.
import profiles  # noqa: E402
PROFILE = profiles.select(args.model)
_OWN_SPLIT = bool(PROFILE) and getattr(PROFILE, "own_split", True)  # GLM's profile renders only (profiles/glm.py)


# The tower's state (0.7.4): a failed load is retried with back-off (10, 30, 60, 120, 240 s, then every VISION_RETRY_S,
# default 300) and logged each time; GET /health reports it ("vision"); an image request meanwhile gets HTTP 503 saying
# when the next attempt is, with Retry-After. Before every attempt the tower's memory is made free (_make_room) and the
# CUDA context created at once (_cuda_context): on a
# DGX Spark (unified memory) a CUDA allocation fails with "out of memory" while the kernel still holds the memory as
# clean page cache (the checkpoint just read by inferd), and does not reclaim it for the GPU; an ordinary allocation
# does make it reclaim. Measured 8 Dec 2026: the default Qwen4 FP8 start left MemFree ~1 GiB with ~18 GiB MemAvailable,
# and the tower's load failed on 7 of 9 such starts.
_VISION_BACKOFF = (10, 30, 60, 120, 240)


class _Tower:
    def __init__(self):
        self.lock = threading.Lock()  # one load attempt at a time
        self.state = "off"   # off (loads on the first image request), loading, ready, retrying, unsupported
        self.attempts = 0    # failed attempts since the last success
        self.error = None    # the last failure, as logged
        self.next_at = None  # wall time of the next attempt (retrying)
        self.since = time.time()

    def cap(self):
        return float(os.environ.get("VISION_RETRY_S") or 300)

    def delay(self):  # seconds before the next attempt, after self.attempts failures
        k = self.attempts - 1
        return min(self.cap(), _VISION_BACKOFF[k] if k < len(_VISION_BACKOFF) else self.cap())

    def view(self):
        v = {"state": self.state, "failed_attempts": self.attempts}
        if self.error:
            v["last_error"] = self.error
        if self.state == "retrying" and self.next_at:
            v["next_attempt_in_s"] = max(0, round(self.next_at - time.time()))
        torch = sys.modules.get("torch")  # the tower's CUDA memory in this process (torch's allocator)
        if torch is not None and self.state == "ready":
            with contextlib.suppress(Exception):
                c = torch.cuda
                v["gpu_gib"] = {"allocated": round(c.memory_allocated() / 2 ** 30, 3),
                                "reserved": round(c.memory_reserved() / 2 ** 30, 3),
                                "peak_reserved": round(c.max_memory_reserved() / 2 ** 30, 3)}
        return v

    def unavailable(self):  # the 503 an image request gets while the tower is not ready
        if self.state in ("off", "loading"):
            return ApiError(503, "image input not ready yet: the vision tower is loading"
                            + (f" (attempt {self.attempts + 1})" if self.attempts else "") + "; retry shortly",
                            "vision_unavailable", retry_after=5)
        wait = max(1, math.ceil((self.next_at or time.time()) - time.time()))
        return ApiError(503, f"image input unavailable: {self.error}; the next load attempt is in {wait} s "
                             f"(attempt {self.attempts + 1}); text requests are unaffected", "vision_unavailable",
                        retry_after=wait)

    def attempt(self):
        """One load attempt (under self.lock). -> the Vision object, or raises ValueError (no tower: 400) / ApiError."""
        global _vision
        self.state = "loading"
        try:
            _make_room()
            _cuda_context()
            v = _load_vision()
        except ValueError:
            self.state, self.error = "unsupported", None
            raise
        except Exception as e:  # out of GPU memory etc.: free what the attempt took, retry after the back-off
            self.attempts += 1
            self.error = f"the vision tower could not be loaded ({type(e).__name__}: {str(e)[:160]})"
            self.state, self.next_at = "retrying", time.time() + self.delay()
            print(f"serve: vision tower load attempt {self.attempts} failed ({type(e).__name__}: {str(e)[:160]}); "
                  f"next attempt in {self.delay():.0f} s (at {time.strftime('%H:%M:%SZ', time.gmtime(self.next_at))}); "
                  "image requests answer 503 until then, text is unaffected", file=sys.stderr, flush=True)
            import traceback
            tb = traceback.extract_tb(e.__traceback__)[-3:]  # where it failed: for the operator, not the client
            print("serve: vision: failed in " + " <- ".join(f"{os.path.basename(f.filename)}:{f.lineno} {f.name}"
                                                           for f in reversed(tb)), file=sys.stderr, flush=True)
            _vision = None
            try:
                import gc
                gc.collect()
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass
            raise self.unavailable() from None
        if self.attempts:
            print(f"serve: vision tower loaded after {self.attempts} failed attempt(s)", file=sys.stderr, flush=True)
        self.state, self.attempts, self.error, self.next_at = "ready", 0, None, None
        return v

    def loop(self):
        """VISION=1: load at start, and keep retrying with back-off until it loads (or the checkpoint has no tower)."""
        while _vision is None and self.state != "unsupported":
            if self.next_at and time.time() < self.next_at:
                time.sleep(min(1.0, self.next_at - time.time()))
                continue
            with self.lock:
                try:
                    self.attempt()
                except ValueError as e:
                    print(f"serve: vision tower not loaded: {e}", file=sys.stderr, flush=True)
                    return
                except ApiError:
                    pass


TOWER = _Tower()


def vision():
    """The tower for an image request: loaded, or an ApiError 503 that says when the next attempt is."""
    if _vision is not None:
        return _vision
    if TOWER.state == "unsupported":
        raise ValueError("this checkpoint has no vision tower; images are not supported")
    if os.environ.get("VISION") == "1":  # the start-up loop owns the attempts; a request during one waits for it
        if TOWER.state in ("off", "loading") and TOWER.lock.acquire(timeout=180):
            TOWER.lock.release()
        if _vision is not None:
            return _vision
        if TOWER.state == "unsupported":
            raise ValueError("this checkpoint has no vision tower; images are not supported")
        raise TOWER.unavailable()
    with TOWER.lock:  # VISION unset: the first image request loads it; after a failure, the first one past the back-off
        if _vision is not None:
            return _vision
        if TOWER.state == "retrying" and time.time() < TOWER.next_at:
            raise TOWER.unavailable()
        return TOWER.attempt()


def _meminfo():
    out = {}
    with open("/proc/meminfo") as f:
        for ln in f:
            k, v = ln.split(":", 1)
            out[k] = int(v.split()[0]) << 10
    return out


def _make_room():
    """Before a tower load: if MemFree is under VISION_FREE_GIB (default 8) and MemAvailable can cover it, touch that
    much ordinary memory so the kernel turns clean page cache into free memory the GPU allocation can use, then let it
    go. VISION_FREE_GIB=0 turns this off. Never takes more than MemAvailable less 4 GiB; never fatal."""
    # VISION_DROP_CACHE=1 (run.sh sets it for DeepSeek, ds-vision): first drop the served checkpoint's own page cache
    # (posix_fadvise, no memory touched: inferd holds its weights on the device), so the CUDA context and the tower get
    # free memory without pushing MemAvailable toward the memory guard's floor
    if os.environ.get("VISION_DROP_CACHE") == "1":
        try:
            from vision_ds import drop_page_cache
            drop_page_cache(args.model)
        except Exception as e:  # never fatal
            print(f"serve: vision: page-cache drop skipped ({type(e).__name__}: {e})", file=sys.stderr, flush=True)
    try:
        need = float(os.environ.get("VISION_FREE_GIB") or 8) * 2 ** 30
        if need <= 0:
            return
        mi = _meminfo()
        free, avail = mi.get("MemFree", 0), mi.get("MemAvailable", 0)
        if free >= need:
            return
        n = int(min(need - free + (1 << 30), avail - (4 << 30), 16 << 30))
        if n <= 0:
            print(f"serve: vision: MemFree {free / 2**30:.1f} GiB, MemAvailable {avail / 2**30:.1f} GiB: no room to "
                  "reclaim for the tower", file=sys.stderr, flush=True)
            return
        import mmap
        chunk, z = 64 << 20, b"\x01" * (64 << 20)
        m = mmap.mmap(-1, n)
        try:
            for i in range(0, n - chunk + 1, chunk):
                m[i:i + chunk] = z
        finally:
            m.close()
        print(f"serve: vision: MemFree was {free / 2**30:.1f} GiB (MemAvailable {avail / 2**30:.1f}): reclaimed "
              f"{n / 2**30:.1f} GiB of page cache for the tower; MemFree now {_meminfo().get('MemFree', 0) / 2**30:.1f}",
              file=sys.stderr, flush=True)
    except Exception as e:  # /proc missing (not Linux) etc.: load as before
        print(f"serve: vision: room check skipped ({type(e).__name__}: {e})", file=sys.stderr, flush=True)


def _cuda_context():
    """Create this process's CUDA context now, while the memory _make_room() freed is still free: the tower's first CUDA
    call is its weights' move to the GPU, after reading them from disk (which fills the page cache again), and that call
    is where the default-start failures happened (8 Dec 2026: torch Module.to, "CUDA error: out of memory", with MemFree
    4.6 GiB just before the read). Not fatal: a failure here is the load's failure, retried by the caller."""
    torch = sys.modules.get("torch")
    if torch is None:
        try:
            import torch
        except ImportError:  # no torch (tests): nothing to create
            return
    if torch.cuda.is_available():
        torch.empty(1, device="cuda")


def _load_vision():
    global _vision
    if _vision is None:
        keys = set()
        for f in glob.glob(f"{args.model}/*.index.json"):
            with open(f) as fh:
                keys.update(json.load(fh)["weight_map"])
        # tower keys: Qwen / Inkling (model.visual.), mlx-community (vision_tower.), DeepSeek V4.1 (vision.*, aligner.*;
        # vision_ds.py, 8 Dec)
        if not any(k.startswith(("vision_tower.", "model.visual.", "vision.")) for k in keys):
            try:
                mt = json.load(open(f"{args.model}/config.json")).get("model_type", "?")
            except (OSError, ValueError):
                mt = "?"
            raise ValueError(f"this checkpoint ({mt}) has no vision tower weights (no vision_tower.*, model.visual.* or "
                             "vision.* tensors in its index); images are not supported")
        if os.environ.get("VISION") != "1":  # inferd sized its KV pool without room for the tower (see run.sh)
            print("serve: loading the vision tower without VISION=1: inferd left no GPU room for it; on machines with "
                  "64 GiB or less, restart with VISION=1 before image work", file=sys.stderr, flush=True)
        from vision import Vision
        _vision = Vision(args.model)
    return _vision


class Engine:
    """One socket to inferd, multiplexed by request id."""

    def __init__(self):
        self.queues = {}
        self.writer = None
        self.lock = asyncio.Lock()
        self.tasks = set()  # fire-and-forget cleanup (cancels, drops): referenced until done

    @staticmethod
    def check_socket(path):
        """The engine socket must be a socket owned by this user (Codex review R08); warn about a shared directory."""
        st = os.lstat(path)
        if not stat.S_ISSOCK(st.st_mode) or st.st_uid != os.getuid():
            raise SystemExit(f"serve: {path} is not a socket owned by this user; refusing to connect")
        d = os.stat(os.path.dirname(os.path.abspath(path)))
        if d.st_uid != os.getuid() or d.st_mode & 0o077:
            print(f"serve: warning: {os.path.dirname(path)} is not an owner-only directory; other local users may "
                  "replace the socket (run.sh puts it in an owner-only run directory)", file=sys.stderr, flush=True)

    async def connect(self):
        self.check_socket(args.socket)
        reader, self.writer = await asyncio.open_unix_connection(args.socket, limit=1 << 24)
        asyncio.create_task(self.pump(reader))
        self.writer.write(await asyncio.to_thread(structured.vocab_op, tok))  # for constrained JSON (src/grammar.h)
        await self.writer.drain()

    alive = False

    def background(self, coro):
        t = asyncio.get_running_loop().create_task(coro)
        self.tasks.add(t)
        t.add_done_callback(self.tasks.discard)
        return t

    async def pump(self, reader):
        self.alive = True
        try:
            while line := await reader.readline():
                ev = json.loads(line)
                rid = ev["id"]
                q = self.queues.get(rid)
                if q is None:
                    continue
                if "done" not in ev and q.qsize() >= LIM.event_queue:
                    # The consumer (a client that stopped reading its stream) is that far behind: the request ends
                    # here, with one error event, instead of buffering without bound (Codex review R02).
                    self.queues.pop(rid, None)
                    while not q.empty():
                        q.get_nowait()
                    q.put_nowait({"id": rid, "done": f"error: client too slow ({LIM.event_queue} events unread, "
                                  "INFERD_EVENT_QUEUE); request cancelled", "p": 0, "c": 0, "cached": 0})
                    self.background(self.cancel_quiet(rid))
                    continue
                q.put_nowait(ev)
        finally:  # inferd closed the socket or died: end every open request instead of leaving it waiting forever
            self.alive = False
            for rid, q in list(self.queues.items()):
                q.put_nowait({"id": rid, "done": "error: engine disconnected", "p": 0, "c": 0, "cached": 0})

    lazy_misses = 0

    async def submit(self, rid, body, op="gen"):
        """_submit_raw, plus lazy image rows: a request the engine refuses with "error: embeds needed" is sent again with
        every row (a new embeds file); one whose prefill starts marks its images as held by the engine."""
        lazy = body.get("_lazy") if op == "gen" else None
        body = {k: v for k, v in body.items() if k != "_lazy"}
        q = await self._submit_raw(rid, body, op)
        if lazy is None:
            return q
        out = asyncio.Queue()

        async def relay(q):
            first = True
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), 5.0)
                except asyncio.TimeoutError:
                    if self.queues.get(rid) is not q:  # released (client gone)
                        return
                    continue
                if first:
                    first = False
                    done = str(ev.get("done") or "")
                    if done.startswith("error: embeds needed") and body.get("embeds_skip"):
                        self.lazy_misses += 1
                        full = {k: v for k, v in body.items() if k != "embeds_skip"}
                        full["embeds_file"] = await asyncio.to_thread(_write_embeds, lazy["emb"])
                        q = await self._submit_raw(rid, full, op)
                        first = True
                        continue
                    if not done.startswith("error"):
                        _img_mark_seen(lazy["keys"])
                out.put_nowait(ev)
                if "done" in ev:
                    return
        self.background(relay(q))
        return out

    async def _submit_raw(self, rid, body, op="gen"):
        q = asyncio.Queue()
        self.queues[rid] = q
        written = False
        try:
            async with self.lock:
                self.writer.write((json.dumps(dict(body, op=op, id=rid)) + "\n").encode())
                written = True  # in the transport's buffer: the engine may act on it from here on
                await self.writer.drain()
        except BaseException:  # failure or cancellation (CancelledError too, Codex review R07): no queue may outlive
            self.queues.pop(rid, None)  # the request, and a request the engine may have seen is cancelled there
            if written:
                self.background(self.cancel_quiet(rid))
            raise
        return q

    async def cancel(self, rid):
        async with self.lock:
            self.writer.write((json.dumps({"op": "cancel", "id": rid}) + "\n").encode())
            await self.writer.drain()

    async def cancel_quiet(self, rid):
        """Best-effort cancel (cleanup paths): an engine that has gone away has nothing left to cancel."""
        try:
            if self.writer is not None and not self.writer.is_closing():
                await self.cancel(rid)
        except Exception:
            pass

    def release(self, rid):
        self.queues.pop(rid, None)

    async def call(self, op, **fields):
        """One control op (or a context save, op "gen" with "ctx") -> its done event."""
        rid = next(ids)
        q = await self.submit(rid, fields, op=op)
        try:
            while True:
                ev = await q.get()
                if "done" in ev:
                    return ev
        except BaseException:
            if op == "gen":  # a context save still computing: stop it (control ops answer at once)
                self.background(self.cancel_quiet(rid))
            raise
        finally:
            self.release(rid)


engine = Engine()


async def _send_json(send, status, payload, headers=()):
    body = json.dumps(payload).encode()
    await send({"type": "http.response.start", "status": status,
                "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode()),
                            *headers]})
    await send({"type": "http.response.body", "body": body})


def _err(message, typ, code):
    return {"error": {"message": message, "type": typ, "code": code}}


class Guard:
    """ASGI wrapper around the app: the API key, then the in-flight and body budgets, before any handler runs (Codex
    review R02, R08). The body is read here, bounded, and replayed to the app; a request counts as in flight until its
    response (a stream included) has finished."""

    def __init__(self, app):
        self.app, self.n, self.bytes = app, 0, 0

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = dict(scope["headers"])
        if API_KEY is not None:
            got = headers.get(b"authorization", b"")
            want = b"Bearer " + API_KEY.encode()
            if not hmac.compare_digest(got, want):
                return await _send_json(send, 401, _err("missing or invalid API key (Authorization: Bearer ...)",
                                                        "invalid_request_error", "invalid_api_key"),
                                        [(b"www-authenticate", b"Bearer")])
        retry = [(b"retry-after", str(LIM.retry_after).encode())]
        if scope["path"] != "/health" and self.n >= LIM.inflight:
            return await _send_json(send, 503, _err(f"server busy: {self.n} requests in progress "
                                                    "(INFERD_MAX_INFLIGHT); retry later", "server_error",
                                                    "server_overloaded"), retry)
        try:
            declared = int(headers.get(b"content-length", b"0"))
        except ValueError:
            return await _send_json(send, 400, _err("bad Content-Length", "invalid_request_error", "invalid_body"))
        if declared > LIM.body:
            return await _send_json(send, 413, _err(f"request body is {declared} bytes; the limit is {LIM.body} "
                                                    "(INFERD_MAX_BODY_MB)", "invalid_request_error",
                                                    "request_too_large"))
        if declared and self.bytes + declared > LIM.inflight_bytes:
            return await _send_json(send, 503, _err("server busy: too many request bytes in progress "
                                                    "(INFERD_MAX_INFLIGHT_MB); retry later", "server_error",
                                                    "server_overloaded"), retry)
        self.n += 1
        held = 0
        try:
            chunks, more = [], True
            while more:
                msg = await receive()
                if msg["type"] == "http.disconnect":
                    return
                chunk = msg.get("body", b"")
                more = msg.get("more_body", False)
                held += len(chunk)
                self.bytes += len(chunk)
                if held > LIM.body:
                    return await _send_json(send, 413, _err(f"request body is over {LIM.body} bytes "
                                                            "(INFERD_MAX_BODY_MB)", "invalid_request_error",
                                                            "request_too_large"))
                if self.bytes > LIM.inflight_bytes:
                    return await _send_json(send, 503, _err("server busy: too many request bytes in progress "
                                                            "(INFERD_MAX_INFLIGHT_MB); retry later", "server_error",
                                                            "server_overloaded"), retry)
                chunks.append(chunk)
            body, sent = b"".join(chunks), False
            chunks = None

            async def replay():
                nonlocal sent
                if not sent:
                    sent = True
                    return {"type": "http.request", "body": body, "more_body": False}
                return await receive()
            await self.app(scope, replay, send)
        finally:
            self.n -= 1
            self.bytes -= held


@app.on_event("startup")
async def startup():
    await engine.connect()
    asyncio.create_task(_expire_loop())
    if os.environ.get("VISION") == "1":  # load + warm the vision tower now (retrying with back-off), not on the first image request
        threading.Thread(target=TOWER.loop, daemon=True).start()


@app.exception_handler(Exception)
async def _unexpected(req, e):  # a bug, not the client's fault: still an OpenAI-style error body, never a traceback
    print(f"serve: {req.url.path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    return JSONResponse(_err("internal error", "server_error", "internal_error"), status_code=500)


@app.get("/v1/models")
async def models():
    m = {"id": args.name, "object": "model", "owned_by": "inferd"}
    if args.max_model_len > 0:
        m["max_model_len"] = args.max_model_len  # vLLM's field: the cluster gateway sizes routing and packs from it
    return {"object": "list", "data": [m]}


@app.post("/tokenize")
async def tokenize(request: Request):
    """vLLM-compatible token count ({prompt} or {messages}): the cluster gateway's packs API measures with it."""
    body = await request.json()
    if "messages" in body:
        ids = tok.apply_chat_template(body["messages"], tokenize=True, add_generation_prompt=bool(body.get("add_generation_prompt", True)))
        if hasattr(ids, "keys"):  # newer transformers return a BatchEncoding here: counting it gave 2 (its keys), 2026-12-04
            ids = ids["input_ids"]
    else:
        ids = tok(str(body.get("prompt", "")), add_special_tokens=bool(body.get("add_special_tokens", True)))["input_ids"]
    out = {"count": len(ids), "max_model_len": args.max_model_len or None}
    if body.get("return_tokens"):
        out["tokens"] = list(ids)
    return out


@app.get("/health")
async def health():
    if not engine.alive:
        return JSONResponse({"ok": False, "error": "engine disconnected", "vision": TOWER.view()}, status_code=503)
    return {"ok": True, "vision": TOWER.view()}  # vision.state: off / loading / ready / retrying / unsupported


@app.get("/props")
async def props():
    return _mongrelkv.props_payload(MONGREL_KV, MONGREL_KV_PAGES, model_id=args.name)


@app.post("/v1/mongrelkv/pages")
async def mongrelkv_put_page(req: Request):
    raw = await req.body()
    try:
        return _mongrelkv.put_page_request(
            MONGREL_KV,
            MONGREL_KV_PAGES,
            raw,
            content_type=req.headers.get("content-type", ""),
            headers=req.headers,
        )
    except _mongrelkv.MongrelKvHttpError as e:
        return ApiError(e.status, e.message, e.code, param=e.param).response()


@app.delete("/v1/mongrelkv/pages/{handle}")
async def mongrelkv_delete_page(handle: str, req: Request):
    try:
        code, payload = _mongrelkv.delete_page_request(MONGREL_KV, MONGREL_KV_PAGES, handle, headers=req.headers)
        return JSONResponse(payload, status_code=code)
    except _mongrelkv.MongrelKvHttpError as e:
        return ApiError(e.status, e.message, e.code, param=e.param).response()


# Tool calls, Qwen3.x markup (the chat template's own format):
#   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
TOOL_OPEN = "<tool_call>"
_TOOL_RE = re.compile(r"<tool_call>\s*<function=([^>\s]+)>(.*?)</function>\s*(?:</tool_call>|$)", re.S)
_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>\n?(.*?)\n?</parameter>", re.S)


def _param_types(tools):
    """tool name -> {parameter: _param_type} from the request's tools."""
    out = {}
    for t in tools or []:
        f = t.get("function", t) if isinstance(t, dict) else {}
        root = f.get("parameters") or {}
        out[f.get("name")] = {k: _param_type(v, root) for k, v in (root.get("properties") or {}).items()}
    return out


def _json_type(v):
    return "null" if v is None else "boolean" if isinstance(v, bool) else "integer" if isinstance(v, int) else \
        "number" if isinstance(v, float) else "string" if isinstance(v, str) else "array" if isinstance(v, list) else "object"


def _schema_types(s, root, depth=0):
    """The JSON types a schema allows (a set), or None when it does not say."""
    if not isinstance(s, dict) or depth > 8:
        return None
    if isinstance(s.get("$ref"), str) and s["$ref"].startswith("#/"):
        t = root
        for k in s["$ref"][2:].split("/"):
            t = t.get(k.replace("~1", "/").replace("~0", "~")) if isinstance(t, dict) else None
        return _schema_types(t, root, depth + 1)
    t = s.get("type")
    if isinstance(t, str):
        return {t}
    if isinstance(t, list) and t:
        return {x for x in t if isinstance(x, str)}
    for k in ("anyOf", "oneOf"):
        if isinstance(s.get(k), list) and s[k]:
            u = [_schema_types(x, root, depth + 1) for x in s[k]]
            return None if None in u else set().union(*u)
    if isinstance(s.get("allOf"), list) and len(s["allOf"]) == 1:
        return _schema_types(s["allOf"][0], root, depth + 1)
    vals = s["enum"] if isinstance(s.get("enum"), list) else [s["const"]] if "const" in s else None
    return {_json_type(v) for v in vals} if vals else None


def _param_type(s, root):
    """One type's name, a frozenset when the schema allows several (Optional[str] is anyOf string, null), None when it does not say."""
    t = _schema_types(s, root)
    return None if not t else next(iter(t)) if len(t) == 1 else frozenset(t)


def _tool_arg(v, typ):
    """A parameter's text -> its value. One plain type: as before (JSON unless the type is string). Several types
    (Optional[str] is anyOf string, null), as the Mac front end's _coerce_param (PR #54): the JSON value when it is one
    of them, else the text when that may be a string ("123" and "1.10" for an optional string came out as numbers)."""
    if not isinstance(typ, frozenset):
        if typ == "string":
            return v
        try:
            return json.loads(v)
        except ValueError:
            return v
    try:
        r = json.loads(v)
        if not isinstance(r, str) and (_json_type(r) in typ or _json_type(r) == "integer" and "number" in typ):
            return r
    except ValueError:
        if "null" in typ and v.strip() == "None":
            return None
        r = v
    return v if "string" in typ else r


# DeepSeek V4.1 (2026-12-01, go-live): tool calls in DSML, as the pack's chat_template.jinja and encoding.py write them:
#   \n\n<｜DSML｜ calls>\n<｜DSML｜ invoke name="NAME">\n<｜DSML｜ parameter name="K" string="true|false">V</｜DSML｜ parameter>\n
#   ...</｜DSML｜ invoke>\n</｜DSML｜ calls>      string="true": V is the raw string; "false": V is JSON (numbers, arrays, ...)
# ｜DSML｜ is an ordinary added token (decoded with the text). Only for deepseek* checkpoints; every other model keeps the
# Qwen markup above.
def _model_type(d):
    try:
        c = json.load(open(os.path.join(d, "config.json")))
    except (OSError, ValueError):
        return ""
    return c.get("model_type") or (c.get("text_config") or {}).get("model_type") or ""


_DSML = _model_type(args.model).startswith("deepseek")
if _DSML:
    TOOL_OPEN = "<｜DSML｜ calls>"
_DS_INVOKE_RE = re.compile(r'<｜DSML｜ invoke name="([^"]*)">\n?(.*?)</｜DSML｜ invoke>', re.S)
_DS_PARAM_RE = re.compile(r'<｜DSML｜ parameter name="([^"]*)" string="(true|false)">(.*?)</｜DSML｜ parameter>', re.S)


def _parse_dsml(text, i):
    calls = []
    for m in _DS_INVOKE_RE.finditer(text, i):
        arguments = {}
        for k, is_str, v in _DS_PARAM_RE.findall(m.group(2)):
            if is_str == "true":
                arguments[k] = v
            else:
                try:
                    arguments[k] = json.loads(v)
                except ValueError:
                    arguments[k] = v
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": m.group(1), "arguments": json.dumps(arguments, ensure_ascii=False)}})
    return calls


def parse_tool_calls(text, tools=None):
    """-> (content before the first call or None, [OpenAI tool_calls]). No markup: (text, [])."""
    i = text.find(TOOL_OPEN)
    if i < 0:
        return text, []
    if _DSML:
        calls = _parse_dsml(text, i)
        return ((text[:i].strip() or None), calls) if calls else (text, [])
    types, calls = _param_types(tools), []
    for m in _TOOL_RE.finditer(text, i):
        name, schema, arguments = m.group(1), types.get(m.group(1), {}), {}
        for k, v in _PARAM_RE.findall(m.group(2)):
            arguments[k] = _tool_arg(v, schema.get(k))  # numbers, booleans, arrays, objects arrive as JSON text
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    if not calls:  # malformed markup: leave the text alone
        return text, []
    return (text[:i].strip() or None), calls


# User stop strings (OpenAI `stop`: a string or a list of strings). They apply to the answer text (content, tool-call
# markup included; with thinking on, not to the reasoning): generation ends at the first occurrence, the stop string
# is trimmed (vLLM's include_stop_str_in_output keeps it), finish_reason is "stop".
def parse_stop(v):
    """-> list of non-empty stop strings; ValueError for anything but a string or a list of strings."""
    if v is None:
        return []
    if isinstance(v, str):
        v = [v]
    if not isinstance(v, list) or not all(isinstance(s, str) for s in v):
        raise ValueError("stop must be a string or a list of strings")
    return [s for s in v if s]


def _first_stop(text, stops):
    """-> (index, stop string) of the earliest (then longest) stop in text, or None."""
    hits = [(i, -len(s), s) for s in stops if (i := text.find(s)) >= 0]
    return (min(hits)[0], min(hits)[2]) if hits else None


def cut_at_stop(text, stops, keep=False):
    """-> (text up to the first stop string, matched)."""
    h = _first_stop(text, stops)
    if h is None:
        return text, False
    return text[:h[0]] + (h[1] if keep else ""), True


class StopMatcher:
    """Streaming stop-string search: feed(piece) -> (text safe to emit, stopped). A suffix that could still begin a
    stop string is held back until the next piece decides it; flush() returns it when generation ends otherwise."""

    def __init__(self, stops, keep=False):
        self.stops, self.keep, self.buf, self.done = list(stops), keep, "", False

    def feed(self, piece):
        if self.done:
            return "", True
        s = self.buf + piece
        h = _first_stop(s, self.stops)
        if h is not None:
            self.done, self.buf = True, ""
            return s[:h[0]] + (h[1] if self.keep else ""), True
        k = next((n for n in range(min(max(map(len, self.stops)) - 1, len(s)), 0, -1)
                  if any(st.startswith(s[-n:]) for st in self.stops)), 0)
        self.buf = s[len(s) - k:] if k else ""
        return s[:len(s) - k], False

    def flush(self):
        out, self.buf = self.buf, ""
        return out


async def _drain_done(q, timeout=30.0):
    """After a cancel: the request's final event (usage), skipping tokens still in flight."""
    try:
        while True:
            ev = await asyncio.wait_for(q.get(), timeout)
            if "done" in ev:
                return ev
    except asyncio.TimeoutError:
        return {"done": "cancelled", "p": 0, "c": 0, "cached": 0}


def _template_messages(messages):
    """OpenAI clients send tool_calls[].function.arguments as a JSON string; the template iterates a mapping."""
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c.get("function", c))
                if isinstance(f.get("arguments"), str):
                    try:
                        f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                    except ValueError:
                        pass
                calls.append({**c, "function": f})
            m = {**m, "tool_calls": calls, "content": m.get("content") or ""}
        out.append(m)
    return out


def _write_embeds(emb):
    """The embeddings go to inferd as a file in its run directory (the socket's), which it reads and removes."""
    name = f"img-{os.getpid()}-{next(_emb_ids)}.bin"
    path = os.path.join(os.path.dirname(args.socket), name)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(emb)
    return name


# ---- Lazy image rows (packimg, 17 Dec; 0.7.9, the Mac's lazyemb ported). A document pack with images is re-sent with
# every question; with its prefix cached the engine needs none of its image rows, yet every question wrote and read
# them all (Qwen4, 39 figure sheets: ~240 MB). The front end remembers which images the engine has prefilled (by their
# content-key id runs) and leaves the rows of a LEADING run of such images out ("embeds_skip"). The engine checks at
# admission that the prefix it resumes from covers them, else it ends the request at once with "error: embeds needed"
# and Engine.submit resends it with every row. INFERD_LAZY_EMBEDS=0 turns it off.
LAZY_EMBEDS = os.environ.get("INFERD_LAZY_EMBEDS", "1") != "0"
_IMG_SEEN = collections.OrderedDict()
_IMG_SEEN_MAX = 65536


def _image_runs(tokens, vocab):
    runs, i, n = [], 0, len(tokens)
    while i < n:
        if tokens[i] >= vocab:
            j = i
            while j < n and tokens[j] >= vocab:
                j += 1
            runs.append((i, j))
            i = j
        else:
            i += 1
    return runs


def _lazy_embeds(out, tokens, emb, v):
    """Fill out's embeds_file / embeds_skip / _lazy for a prompt with images; False: not applicable (send every row)."""
    mod = sys.modules.get(type(v).__module__)
    vocab = getattr(v, "vocab", None) or getattr(mod, "VOCAB", None)
    if not LAZY_EMBEDS or not vocab or type(v).__module__ == "vision_ink":
        return False
    runs = _image_runs(tokens, vocab)
    rows = sum(b - a for a, b in runs)
    if not rows or len(emb) % rows:
        return False
    rb = len(emb) // rows
    import hashlib
    keys = [hashlib.blake2b(array.array("q", tokens[a:b]).tobytes(), digest_size=16).digest() for a, b in runs]
    n = 0
    while n < len(keys) and keys[n] in _IMG_SEEN:
        n += 1
    skip = sum(b - a for a, b in runs[:n])
    if skip < rows:
        out["embeds_file"] = _write_embeds(memoryview(emb)[skip * rb:])
    if skip:
        out["embeds_skip"] = skip
    out["_lazy"] = {"keys": keys, "emb": emb}
    return True


def _img_mark_seen(keys):
    for k in keys:
        _IMG_SEEN[k] = None
        _IMG_SEEN.move_to_end(k)
    while len(_IMG_SEEN) > _IMG_SEEN_MAX:
        _IMG_SEEN.popitem(last=False)


def render(body):
    """-> (inferd request fields for the prompt, thinking on)."""
    kw = dict(body.get("chat_template_kwargs") or {})
    for k in ("enable_thinking", "reasoning_effort"):
        if k in body and k not in kw:
            kw[k] = body[k]
    if body.get("_mongrel_kv") is not None:
        kw["enable_thinking"] = False
        kw["reasoning_effort"] = "none"
    tools = body.get("tools")
    body = {**body, "messages": _template_messages(body["messages"])}
    kw = q4_kw(kw)
    thinking = kw.get("enable_thinking", True) and kw.get("reasoning_effort") != "off"
    if PROFILE:  # the profile maps the switches onto its template and splits the reply itself
        kw, thinking = PROFILE.template_kwargs(kw), False
    from vision import has_images
    if has_images(body["messages"]):
        v = vision()
        if getattr(v, "concurrent", False):  # the module locks only its GPU work (vision_qwen.py)
            tokens, emb, mrope, delta = v.prepare(body["messages"], tools=tools, **kw)
        else:
            with _vision_lock:
                tokens, emb, mrope, delta = v.prepare(body["messages"], tools=tools, **kw)
        out = {"tokens": tokens}
        if not _lazy_embeds(out, tokens, emb, v):
            out["embeds_file"] = _write_embeds(emb)
        pts = snap_points(tokens, True)
        if pts:
            out["snap_at"] = pts
        if PROFILE and PROFILE.thinks(kw):
            out["_thinks"] = 1  # as for text: the reply's thinking is not re-rendered by the next turn
        if mrope is not None:
            out["mrope"], out["rope_delta"] = mrope, delta
        return out, thinking
    text = tok.apply_chat_template(body["messages"], tools=tools, add_generation_prompt=True, tokenize=False, **kw)
    if PROFILE:
        text = PROFILE.prompt(text, kw, tools)
    out = {"tokens": encode_cached(text)}
    if PROFILE and PROFILE.thinks(kw):
        out["_thinks"] = 1  # the reply's thinking is not re-rendered by the next turn: no decode snapshot
    if text.startswith(_SEG + "system"):  # agents sharing this system prompt resume after it (prefix cache)
        # after the LAST of the leading system blocks: Qwen4's template opens with its own one-line block
        # ("Reasoning effort is set to ..."), and a hint after that alone (~10 tokens, under MIN_SNAP) left a pack's
        # system prompt with no snapshot at all: every pack question re-prefilled the whole pack (dswarm, 17 Dec)
        end = pos = 0
        while text.startswith(_SEG + "system", pos):
            nxt = text.find(_SEG, pos + 1)
            if nxt < 0:
                break
            end = pos = nxt
        if end > 0:
            out["snap_at"] = [len(encode_cached(text[:end]))]
    fin = [p for p in snap_points(out["tokens"], False) if p not in out.get("snap_at", [])][-1:]
    if fin and fin[0] >= PACK_SNAP_MIN and fin[0] > max(out.get("snap_at", [0])):  # a long prefix before the final turn
        out["snap_at"] = out.get("snap_at", []) + fin
    return out, thinking


# ---- Snapshot hints (packimg + dswarm, 17 Dec): where the next request will share this prompt's prefix.
# Two points, from token ids: (1) after the last leading system block (a system prompt / text pack; the text path has
# always computed this one from the rendered text), and (2) the start of the final turn before the generation header:
# everything before it (a document pack in a user turn, which Qwen3.x templates require for images; earlier turns) is
# what a follow-up question re-renders identically. Without (2) a hybrid model kept only the generation-header snapshot,
# which no other request shares, and every question re-prefilled an image pack. Point (2) is taken for prompts with
# images, and for text prompts only when the prefix before it is at least PACK_SNAP_MIN tokens, so an ordinary chat
# turn gains no snapshot.
PACK_SNAP_MIN = 4096
_TURN_IDS = []


def _turn_ids():
    """(id of the turn separator, id of the 'system' role token) when both are single tokens, else None."""
    if not _TURN_IDS:
        ids = None
        if not PROFILE:
            try:
                s = tok.convert_tokens_to_ids(_SEG)
                r = tok.encode("system", add_special_tokens=False)
                if isinstance(s, int) and tok.convert_ids_to_tokens(s) == _SEG and len(r) == 1:
                    ids = (s, r[0])
            except Exception:
                ids = None
        _TURN_IDS.append(ids)
    return _TURN_IDS[0]


def snap_points(tokens, images, final_turn=True):
    """Sorted snapshot hints for a rendered prompt (token ids, generation header last). [] when the template's turn
    separator is not a single token (DeepSeek: its engine snapshots at <｜User｜> itself; profile models)."""
    ids = _turn_ids()
    if ids is None:
        return []
    seg, sysid = ids
    starts = [i for i, t in enumerate(tokens) if t == seg]
    pts = []
    k = 0
    while k < len(starts) and starts[k] + 1 < len(tokens) and tokens[starts[k] + 1] == sysid:
        k += 1
    if 0 < k < len(starts):
        pts.append(starts[k])
    if final_turn and len(starts) >= 2 and (images or starts[-2] >= PACK_SNAP_MIN):
        pts.append(starts[-2])
    return sorted(set(pts))


# Per-turn tokenization: an agent's prompt is its previous prompt plus a few messages, but encoding the whole text
# again costs ~84 ms at 128k tokens, on the event loop (16 agents' turns queue behind each other). The rendered text
# is split before each <|im_start|> (a special token, which the tokenizer splits out before BPE, so the pieces encode
# independently) and each piece's ids are cached: a turn encodes only its new messages.
_SEG = PROFILE.seg if PROFILE else "<|im_start|>"
_seg_cache = {}  # piece -> (ids as array('i'), retained bytes), least recently used first
_seg_bytes = 0
_SEG_MAX_BYTES = LIM.tokcache  # INFERD_TOKCACHE_MB
_SEG_ENTRY = 232  # per entry beyond the string and the array: a dict slot and the (ids, cost) tuple (CPython 3.12)


_seg_lock = threading.Lock()  # render runs in worker threads


def _seg_cost(piece, ids):
    """Retained bytes of one cache entry, measured (Codex review R12): the string object (1, 2 or 4 bytes per
    character plus its header), the token ids (an array of 4-byte ints, not a list of int objects) and the entry."""
    return sys.getsizeof(piece) + sys.getsizeof(ids) + _SEG_ENTRY


def encode_cached(text):
    global _seg_bytes
    out = []
    i = 0
    while i < len(text):
        j = text.find(_SEG, i + 1)
        j = len(text) if j < 0 else j
        piece = text[i:j]
        with _seg_lock:
            got = _seg_cache.pop(piece, None)
            if got is not None:
                _seg_cache[piece] = got  # most recently used last
        if got is None:
            ids = tok.encode(piece, add_special_tokens=False)
            if len(piece) >= 64:  # short pieces (the generation prompt) are cheaper to encode than to keep
                arr = array.array("i", ids)
                cost = _seg_cost(piece, arr)
                with _seg_lock:
                    if piece not in _seg_cache and cost <= _SEG_MAX_BYTES:
                        _seg_cache[piece] = (arr, cost)
                        _seg_bytes += cost
                    while _seg_bytes > _SEG_MAX_BYTES:
                        old = next(iter(_seg_cache))
                        _seg_bytes -= _seg_cache.pop(old)[1]
            out.extend(ids)
        else:
            out.extend(got[0])
        i = j
    return out


class Detok:
    """Incremental detokenizer that holds back incomplete UTF-8 sequences. Each token decodes only the window since
    the last emitted character boundary (prefix .. read offsets, the vLLM / HF TextStreamer scheme), so a long output
    costs O(n), not O(n^2) (Codex review 2026-11-02, S08). flush() returns whatever is still held at the end."""

    def __init__(self):
        self.ids, self.prefix, self.read = [], 0, 0

    def add(self, t):
        self.ids.append(t)
        before = tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        if len(text) <= len(before) or text.endswith("\ufffd"):
            return ""
        self.prefix, self.read = self.read, len(self.ids)
        return text[len(before):]

    def flush(self):
        if self.read >= len(self.ids):
            return ""
        before = tok.decode(self.ids[self.prefix:self.read], skip_special_tokens=False)
        text = tok.decode(self.ids[self.prefix:], skip_special_tokens=False)
        self.prefix = self.read = len(self.ids)
        return text[len(before):]


def drain_split(split, state, tail):
    """At the terminal event: route the detokenizer's held tail, then release the reasoning text split() held back
    as a possible partial </think> (it ended inside the reasoning). Streamed and non-streamed text then agree."""
    if _OWN_SPLIT:
        return PROFILE.drain(state, tail)
    r, c = split(state, tail)
    if state["reasoning"] and state["buf"]:
        r, state["buf"] = (r or "") + state["buf"], ""
    return r, c


# ---- Agent contexts and sessions (docs/CONTEXTS.md) ----
# A saved context is a list of messages (a system prompt, documents, few-shot turns) plus optional tools, rendered at one
# effort, computed once by the engine, pinned in its prefix cache and optionally written to the SSD tier. Chat requests
# launch from it with "inferd": {"context": id}: the front end renders the context's messages before the request's, so
# the context is an exact token prefix and the engine resumes from its snapshot. The effort is part of the rendered
# system prompt (Qwen3.x templates), so each effort is its own variant, computed (once) the first time it is used.
EFFORTS = ("none", "low", "medium", "xhigh")
_SENT = "\x00inferd-context-end\x00"
_TURN_MARKERS = (_SEG, "<start_of_turn>", "<|turn>")
_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._:-]{0,63}$")
contexts = {}          # id -> record (see create_context)
_ctx_locks = {}        # id -> [asyncio.Lock, holders + waiters]: one lifecycle step per context at a time; reclaimed
_ctx_gen = itertools.count(1)  # record generations: engine handles are "<id>@<effort>#<gen>", never reused
_SESSION_MAX = 128     # session ids: longer ones are rejected (they used to be truncated, so distinct ids could alias)


class ApiError(Exception):
    def __init__(self, status, message, code=None, param=None, retry_after=None):
        super().__init__(message)
        self.status, self.message, self.code, self.param, self.retry_after = status, message, code, param, retry_after

    def response(self):
        err = {"message": self.message, "type": "invalid_request_error" if self.status < 500 else "server_error"}
        if self.code:
            err["code"] = self.code
        if self.param:
            err["param"] = self.param
        headers = {"Retry-After": str(self.retry_after)} if self.retry_after else None
        return JSONResponse({"error": err}, status_code=self.status, headers=headers)


# ---- Request validation (Codex review R03): one typed boundary for every JSON body, before any work. Malformed
# input is HTTP 400 with an OpenAI-style error; null means "not given" (the default); zero is never a default.
_I32 = (1 << 31) - 1


def _bad(param, msg, code="invalid_value"):
    return ApiError(400, f"{param}: {msg}", code, param=param)


def _reject_constant(c):
    raise ValueError(f"{c} is not valid JSON")


async def read_json(req):
    """The request body as a JSON object (NaN / Infinity rejected; Guard has bounded the size)."""
    raw = await req.body()
    try:
        b = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as e:
        raise ApiError(400, f"request body is not valid JSON: {str(e)[:200]}", "invalid_json")
    if not isinstance(b, dict):
        raise ApiError(400, "request body must be a JSON object", "invalid_json")
    return b


def v_int(d, key, lo, hi, where=""):
    """d[key] as an int in [lo, hi] (integral floats accepted), None when absent or null."""
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or \
            (isinstance(v, float) and not (math.isfinite(v) and v.is_integer())):
        raise _bad(where + key, "must be an integer")
    if not lo <= v <= hi:
        raise _bad(where + key, f"must be between {lo} and {hi}")
    return int(v)


def v_num(d, key, lo, hi, lo_open=False, where=""):
    v = d.get(key)
    if v is None:
        return None
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
        raise _bad(where + key, "must be a finite number")
    if not (lo < v if lo_open else lo <= v) or v > hi:
        raise _bad(where + key, f"must be {'>' if lo_open else '>='} {lo} and <= {hi}")
    return float(v)


def v_type(d, key, types, what, where=""):
    v = d.get(key)
    if v is not None and (not isinstance(v, types) or (isinstance(v, bool) and bool not in
                                                        (types if isinstance(types, tuple) else (types,)))):
        raise _bad(where + key, f"must be {what}")
    return v


def v_choice(d, key, choices, where=""):
    v = d.get(key)
    if v is not None and (not isinstance(v, str) or v not in choices):
        raise _bad(where + key, f"must be one of {', '.join(choices)}")
    return v


def v_name(v, param):
    if not isinstance(v, str) or not _NAME_RE.match(v):
        raise _bad(param, "1-64 characters of [A-Za-z0-9._:-], starting with a letter or digit", "invalid_name")
    return v


def v_session(v, param="session"):
    if not isinstance(v, str) or not v:
        raise _bad(param, "must be a non-empty string")
    if len(v) > _SESSION_MAX or any(ord(ch) < 32 for ch in v):
        raise _bad(param, f"at most {_SESSION_MAX} characters, no control characters", "invalid_session_id")
    return v


def v_messages(msgs, param="messages"):
    """A non-empty list of message objects within the count and text budgets."""
    if not isinstance(msgs, list) or not msgs:
        raise _bad(param, "must be a non-empty list of message objects")
    if len(msgs) > LIM.messages:
        raise ApiError(413, f"{len(msgs)} messages; the limit is {LIM.messages} (INFERD_MAX_MESSAGES)",
                       "request_too_large", param=param)
    chars = 0
    for n, m in enumerate(msgs):
        p = f"{param}[{n}]"
        if not isinstance(m, dict):
            raise _bad(p, "must be an object")
        if not isinstance(m.get("role"), str):
            raise _bad(p + ".role", "must be a string")
        c = m.get("content")
        if isinstance(c, str):
            chars += len(c)
        elif isinstance(c, list):
            for k, part in enumerate(c):
                if not isinstance(part, dict):
                    raise _bad(f"{p}.content[{k}]", "must be a content-part object")
                if isinstance(part.get("text"), str):
                    chars += len(part["text"])
        elif c is not None:
            raise _bad(p + ".content", "must be a string, a list of content parts or null")
        v_type(m, "name", str, "a string", p + ".")
        v_type(m, "reasoning_content", str, "a string", p + ".")
        calls = m.get("tool_calls")
        if calls is not None:
            if not isinstance(calls, list):
                raise _bad(p + ".tool_calls", "must be a list")
            for k, tc in enumerate(calls):
                f = tc.get("function", tc) if isinstance(tc, dict) else None
                if not isinstance(f, dict) or not isinstance(f.get("name"), str) or \
                        not isinstance(f.get("arguments", ""), (str, dict)):
                    raise _bad(f"{p}.tool_calls[{k}]", "must be {function: {name: string, arguments: string|object}}")
                chars += len(f["arguments"]) if isinstance(f.get("arguments"), str) else 0
        if chars > LIM.prompt_chars:
            raise ApiError(413, f"messages hold over {LIM.prompt_chars} characters of text (INFERD_MAX_PROMPT_CHARS)",
                           "request_too_large", param=param)
    return msgs


def v_tools(d):
    tools = d.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
        raise _bad("tools", "must be a list of tool objects")
    return tools


def v_effort_fields(d, where=""):
    v_type(d, "enable_thinking", bool, "true or false", where)
    v_type(d, "reasoning_effort", str, "a string", where)
    kw = v_type(d, "chat_template_kwargs", dict, "an object", where)
    if kw:
        v_type(kw, "enable_thinking", bool, "true or false", where + "chat_template_kwargs.")
        v_type(kw, "reasoning_effort", str, "a string", where + "chat_template_kwargs.")


# Thinking budget (lane thinkstop, 19 Dec 2026): as the Mac front end (backends/metal/frontend/serve.py TB_BRIDGE, the
# contract and the README API docs). The engine forces the bridge + end-of-thinking ids from output index "at" on, until
# the reply writes that token itself (src/scheduler.h Req::tb_*: a logit bias on those rows; drafts keep running).
_TB_RE = re.compile(r"\s*(-?)(\d+(?:\.\d+)?)\s*([kK]?)\s*")
TB_BRIDGE = "\n\nI have to give my final answer now.\n"
TB_ANSWER_MIN = _env_num("INFERD_THINKING_ANSWER_MIN", 1024, 0, 1 << 20)


def thinking_budget_of(v, param="thinking_budget"):
    """A validated thinking_budget -> tokens (int; 0 = off). Integers, or strings "2k" / "-2k" / "1.5k" (k = 1,024)."""
    if v is None:
        return 0
    if isinstance(v, bool) or not isinstance(v, (int, str)):
        raise _bad(param, 'must be an integer number of tokens, or a string such as "2k" or "-2k"')
    if isinstance(v, str):
        m = _TB_RE.fullmatch(v)
        x = float(m.group(2)) * (1024 if m.group(3) else 1) if m else None
        if x is None or x != int(x):
            raise _bad(param, 'must be an integer number of tokens, or a string such as "2k" or "-2k"')
        v = -int(x) if m.group(1) else int(x)
    if abs(v) > LIM.output_tokens:
        raise _bad(param, f"must lie within +-{LIM.output_tokens} tokens")
    return v


def v_policy(b):
    """The per-agent fields, top level or under "inferd" (which wins); -> the merged policy."""
    ext = v_type(b, "inferd", dict, "an object")
    pol = {**b, **(ext or {})}
    if pol.get("context") is not None:
        v_name(pol["context"], "inferd.context")
    if pol.get("effort") is not None:
        v_choice(pol, "effort", EFFORTS, "inferd.")
    if pol.get("session") is not None:
        v_session(pol["session"], "inferd.session")
    v_choice(pol, "cache", ("keep", "drop"), "inferd.")
    v_int(pol, "max_context", 1, _I32, "inferd.")
    v_int(pol, "priority", -_I32, _I32, "inferd.")  # clamped to -10..10 below (the engine clamps too)
    v_int(pol, "json_retries", -_I32, _I32, "inferd.")  # range checked by structured_chat
    v_type(pol, "constrained", bool, "true or false", "inferd.")
    if pol.get("thinking_budget") is not None:
        thinking_budget_of(pol["thinking_budget"], "thinking_budget")
    return pol


def v_sampling_extras(b):
    """vLLM's sampling fields beyond OpenAI's (raises ApiError); the engine applies them (src/sampler.h)."""
    n = v_int(b, "n", 1, 1 << 20)
    if n is not None and n != 1:
        raise _bad("n", "only n = 1 is supported", "unsupported")
    v_num(b, "min_p", 0, 1)
    for k in ("presence_penalty", "frequency_penalty"):
        v_num(b, k, -2, 2)
    v_num(b, "repetition_penalty", 0, 100, lo_open=True)
    v_int(b, "min_tokens", 0, LIM.output_tokens)
    lb = v_type(b, "logit_bias", dict, "an object of token id -> bias")
    if lb:
        if len(lb) > 1024:
            raise _bad("logit_bias", "at most 1024 entries")
        for k, v in lb.items():
            if not (isinstance(k, str) and k.lstrip("-").isdigit()) or isinstance(v, bool) or \
                    not isinstance(v, (int, float)) or not math.isfinite(v) or not -100 <= v <= 100:
                raise _bad("logit_bias", "keys are token ids, values numbers in [-100, 100]")
    sti = v_type(b, "stop_token_ids", list, "a list of token ids")
    if sti is not None and (len(sti) > 64 or not all(isinstance(t, int) and not isinstance(t, bool) and 0 <= t < VOCAB_N
                                                       for t in sti)):
        raise _bad("stop_token_ids", f"at most 64 token ids in [0, {VOCAB_N})")


def check_chat(b, headers=None):
    """Validate a /v1/chat/completions body (in place; raises ApiError)."""
    b.pop("_grammar", None)  # internal (structured_chat -> complete): never from a client
    b.pop("_mongrel_kv", None)  # internal (validated MongrelKV prefix): never from a client
    v_type(b, "model", str, "a string")
    v_messages(b.get("messages"))
    v_type(b, "stream", bool, "true or false")
    so = v_type(b, "stream_options", dict, "an object")
    if so:
        v_type(so, "include_usage", bool, "true or false", "stream_options.")
    for k in ("max_tokens", "max_completion_tokens"):
        v_int(b, k, 1, LIM.output_tokens)  # 0 is not "the default": OpenAI and vLLM reject it too
    v_num(b, "temperature", 0, 2)
    v_num(b, "top_p", 0, 1, lo_open=True)
    v_int(b, "top_k", -1, 1 << 20)  # -1 (vLLM) and 0: off
    v_int(b, "seed", -(1 << 63), (1 << 63) - 1)
    v_sampling_extras(b)
    for k in ("ignore_eos", "include_stop_str_in_output"):
        v_type(b, k, bool, "true or false")
    v_effort_fields(b)
    v_tools(b)
    v_type(b, "parallel_tool_calls", bool, "true or false")
    try:
        stops = parse_stop(b.get("stop"))
    except ValueError as e:
        raise _bad("stop", str(e))
    if len(stops) > 64 or any(len(s) > 4096 for s in stops):
        raise _bad("stop", "at most 64 strings of up to 4096 characters")
    v_type(b, "response_format", dict, "an object")
    v_policy(b)
    if _mongrelkv.has_mongrel_kv_fields(b):
        try:
            b["_mongrel_kv"] = _mongrelkv.validate_chat_request(
                MONGREL_KV,
                b,
                max_model_len=args.max_model_len or LIM.prompt_tokens,
                page_store=MONGREL_KV_PAGES,
                headers=headers,
            )
        except _mongrelkv.MongrelKvHttpError as e:
            raise ApiError(e.status, e.message, e.code, param=e.param) from None
    return b


def check_context_body(b):
    """Validate a POST /v1/contexts body (raises ApiError)."""
    if _mongrelkv.has_mongrel_kv_fields(b):
        try:
            _mongrelkv.reject_unsupported_endpoint(MONGREL_KV, b, "/v1/contexts")
        except _mongrelkv.MongrelKvHttpError as e:
            raise ApiError(e.status, e.message, e.code, param=e.param) from None
    for k in ("name", "id"):
        if b.get(k) is not None:
            v_name(b[k], k)
    if b.get("messages") is not None:
        v_messages(b["messages"])
    v_type(b, "system", str, "a string")
    docs = b.get("documents")
    if docs is not None and not isinstance(docs, str) and \
            not (isinstance(docs, list) and all(isinstance(d, str) for d in docs)):
        raise _bad("documents", "must be a string or a list of strings")
    if sum(map(len, [b.get("system") or ""] + ([docs] if isinstance(docs, str) else docs or []))) > LIM.prompt_chars:
        raise ApiError(413, f"over {LIM.prompt_chars} characters of text (INFERD_MAX_PROMPT_CHARS)", "request_too_large")
    v_tools(b)
    v_effort_fields(b)
    v_policy(b)
    v_choice(b, "persist", ("memory", "ssd"))
    v_num(b, "ttl", 0, 1e9)  # seconds; 0 or null: no expiry


# ---- Bounded preprocessing (Codex review R02): tokenize / render / vision run in worker threads, at most
# INFERD_MAX_PREPROCESS at a time; a request that waits longer than INFERD_PREPROCESS_WAIT gets a retryable 503.
_prep_sem = None


async def preprocess(fn, *a, **kw):
    global _prep_sem
    if _prep_sem is None:
        _prep_sem = asyncio.Semaphore(LIM.preprocess)
    sem = _prep_sem
    try:
        await asyncio.wait_for(sem.acquire(), LIM.preprocess_wait)
    except asyncio.TimeoutError:
        raise ApiError(503, f"server busy: preprocessing queue full (INFERD_MAX_PREPROCESS={LIM.preprocess}); retry",
                       "server_overloaded", retry_after=LIM.retry_after)
    work = asyncio.ensure_future(asyncio.to_thread(fn, *a, **kw))
    work.add_done_callback(lambda _: sem.release())  # the slot is held until the thread really finishes
    return await asyncio.shield(work)


def effort_kwargs(effort):
    """'none' | 'low' | 'medium' | 'xhigh' -> chat_template_kwargs."""
    if effort not in EFFORTS:
        raise ApiError(400, f"effort must be one of {', '.join(EFFORTS)}", "invalid_effort")
    return {"enable_thinking": False} if effort == "none" else {"enable_thinking": True, "reasoning_effort": effort}


def body_effort(body, default=None):
    """The effort a request asks for: "inferd": {"effort"}, else chat_template_kwargs / top-level fields, else default."""
    pol = body.get("inferd") or {}
    if pol.get("effort") is not None:
        effort_kwargs(pol["effort"])
        return pol["effort"]
    kw = {**{k: body[k] for k in ("enable_thinking", "reasoning_effort") if k in body},
          **(body.get("chat_template_kwargs") or {})}
    if kw.get("enable_thinking") is False:
        return "none"
    if "reasoning_effort" in kw:
        return kw["reasoning_effort"]
    if "enable_thinking" in kw:
        return "xhigh"  # the template's default
    return default


def render_context(messages, tools, effort):
    """-> token ids of the context alone: the messages rendered as they will appear before any later turn."""
    msgs = _template_messages(messages) + [{"role": "user", "content": _SENT}]
    text = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=False, tokenize=False,
                                   **q4_kw(effort_kwargs(effort)))
    i = text.find(_SENT)
    cut = max(text.rfind(m, 0, i) for m in _TURN_MARKERS) if i >= 0 else -1
    if cut <= 0:
        raise ApiError(400, "cannot find where the context ends in the rendered template", "context_render")
    return encode_cached(text[:cut])


async def _engine_save(engine_name, tokens, persist):
    t0 = time.time()
    ev = await engine.call("gen", ctx=engine_name, tokens=tokens, pin=1, ssd=int(persist == "ssd"), max_tokens=0,
                           temperature=0, stop=[])
    if ev["done"] != "stop":
        raise ApiError(503 if "disconnected" in ev["done"] else 400, ev["done"], "context_save_failed")
    return dict(ev.get("ctx") or {}, seconds=round(time.time() - t0, 3))


# ---- Context lifecycle (Codex review R04). Every step that creates, replaces, expires, offloads or adds an effort
# variant to a context holds that context's lifecycle lock; delete unpublishes the record at once (marking it dead),
# then takes the lock to drop its engine handles. A record's engine handles carry its generation, so a replacement
# never shares names with the record it replaces. A variant save commits only if its record is still live: a save that
# completes for a dead record drops its own handle, and a save that fails or is cancelled drops it too (the engine may
# have registered it). Locks are reclaimed when nobody holds or waits for them.
class Stale(Exception):
    """The record was deleted, replaced or expired while waiting: start again from contexts[id]."""


@contextlib.asynccontextmanager
async def ctx_lock(cid):
    ent = _ctx_locks.get(cid)
    if ent is None:
        ent = _ctx_locks[cid] = [asyncio.Lock(), 0]
    ent[1] += 1
    try:
        async with ent[0]:
            yield
    finally:
        ent[1] -= 1
        if ent[1] == 0 and _ctx_locks.get(cid) is ent:
            del _ctx_locks[cid]


def _handles(rec):
    return {v["engine"] for v in rec["variants"].values()}


async def _drop_quiet(name):
    try:
        await engine.call("ctx_drop", ctx=name)
    except Exception:
        pass


async def _drop_all(names):
    for name in names:
        await _drop_quiet(name)


async def _drop_shielded(names):
    """Drop engine handles; a cancelled caller does not stop the drops (nothing may be left unreachable)."""
    if names:
        await asyncio.shield(engine.background(_drop_all(sorted(names))))


async def _save_variant(rec, effort):
    """Render and save `effort` for rec. The caller holds ctx_lock(rec id)."""
    tokens = await preprocess(render_context, rec["messages"], rec["tools"], effort)
    if rec["dead"]:
        raise Stale()
    same = next((x for x in rec["variants"].values() if x["tokens"] == tokens), None)
    if same is not None:  # this effort renders the same prefix (Qwen3.8: none and medium add no instructions)
        rec["variants"][effort] = dict(same, effort=effort)
        return rec["variants"][effort]
    name = f"{rec['id']}@{effort}#{rec['gen']}"
    try:
        info = await _engine_save(name, tokens, rec["persist"])
    except BaseException:  # failed or cancelled: the engine may still have registered the name
        engine.background(_drop_quiet(name))
        raise
    if rec["dead"]:  # deleted while saving: the deletion wins, the handle goes
        await _drop_shielded({name})
        raise Stale()
    v = {"effort": effort, "engine": name, "tokens": tokens, "saved": info}
    rec["variants"][effort] = v
    return v


async def ensure_variant(rec, effort):
    """The context rendered and pinned at `effort` (computed on first use, once). Raises Stale if rec is not live."""
    v = rec["variants"].get(effort)
    if v is not None:
        return v
    async with ctx_lock(rec["id"]):
        if rec["dead"]:
            raise Stale()
        return rec["variants"].get(effort) or await _save_variant(rec, effort)


def _context_view(rec, stats=None):
    by = {c["name"]: c for c in (stats or {}).get("contexts", [])}
    out = {"id": rec["id"], "object": "context", "created": rec["created"], "effort": rec["effort"],
           "persist": rec["persist"], "tools": len(rec["tools"] or []), "messages": len(rec["messages"]),
           "tokens": len(rec["variants"][rec["effort"]]["tokens"]) if rec["effort"] in rec["variants"] else None,
           "ttl": rec["ttl"], "expires_at": round(rec["last_used"] + rec["ttl"], 1) if rec["ttl"] else None,
           "launches": rec["launches"], "variants": []}
    for e, v in rec["variants"].items():
        eng = by.get(v["engine"], {})
        out["variants"].append({"effort": e, "tokens": len(v["tokens"]), "kv_tokens": eng.get("tokens"),
                                "prefill_s": v["saved"].get("seconds"), "cached_at_save": v["saved"].get("cached"),
                                "pinned": eng.get("pinned"), "resident": {"gpu": eng.get("gpu"), "ssd": eng.get("ssd")},
                                "kv_mib": eng.get("kv_mib")})
    return out


async def _stats():
    ev = await engine.call("stats")
    return ev.get("stats") or {}


@app.post("/v1/contexts")
async def create_context(req: Request):
    try:
        b = await read_json(req)
        check_context_body(b)
        cid = b.get("name") or b.get("id") or f"ctx-{uuid.uuid4().hex[:12]}"
        messages = b.get("messages")
        if messages is None:  # a system prompt plus documents
            docs = b.get("documents") or []
            if isinstance(docs, str):
                docs = [docs]
            system = "\n\n".join([b.get("system") or ""] + docs).strip()
            if not system:
                raise ApiError(400, "give messages, or a system prompt and/or documents")
            messages = [{"role": "system", "content": system}]
        effort = body_effort(b, "none")
        effort_kwargs(effort)
        persist = b.get("persist") or "memory"
        ttl = float(b.get("ttl") or 0)
        if not engine.alive:
            raise ApiError(503, "engine disconnected", retry_after=LIM.retry_after)
        async with ctx_lock(cid):
            old = contexts.get(cid)
            if old is None and len(contexts) >= LIM.contexts:
                raise ApiError(400, f"{len(contexts)} contexts exist (INFERD_MAX_CONTEXTS); delete one first",
                               "context_limit")
            rec = {"id": cid, "gen": next(_ctx_gen), "dead": False, "messages": messages, "tools": b.get("tools"),
                   "effort": effort, "persist": persist, "ttl": ttl, "created": int(time.time()),
                   "last_used": time.time(), "launches": 0, "variants": {}}
            try:
                await _save_variant(rec, effort)
            except (TemplateError, ValueError, TypeError) as e:
                raise ApiError(400, str(e), "context_render")
            old = contexts.get(cid)  # re-read: a delete may have unpublished it meanwhile (it drops its own handles)
            contexts[cid] = rec
            if old is not None:  # replaced: the old record's handles go (none are shared: names carry the generation)
                old["dead"] = True
                await _drop_shielded(_handles(old))
        return _context_view(rec, await _stats())
    except ApiError as e:
        return e.response()


@app.get("/v1/contexts")
async def list_contexts():
    stats = await _stats()
    return {"object": "list", "data": [_context_view(r, stats) for r in list(contexts.values())],
            "cache": {k: v for k, v in stats.items() if k != "contexts"}}


@app.get("/v1/contexts/{cid}")
async def get_context(cid: str):
    try:
        v_name(cid, "id")
    except ApiError as e:
        return e.response()
    if cid not in contexts:
        return ApiError(404, f"no context {cid!r}", "context_not_found").response()
    return _context_view(contexts[cid], await _stats())


@app.delete("/v1/contexts/{cid}")
async def delete_context(cid: str):
    try:
        v_name(cid, "id")
    except ApiError as e:
        return e.response()
    rec = contexts.pop(cid, None)
    if rec is None:
        return ApiError(404, f"no context {cid!r}", "context_not_found").response()
    rec["dead"] = True  # launches stop now; a save still running for it drops its own handle when it completes
    async with ctx_lock(cid):  # after any save or offload in progress
        await _drop_shielded(_handles(rec))
    return {"id": cid, "object": "context", "deleted": True}


@app.post("/v1/contexts/{cid}/offload")
async def offload_context(cid: str):
    """Write the context to the SSD tier and free its GPU memory (unpinned); the next launch restores it."""
    try:
        v_name(cid, "id")
    except ApiError as e:
        return e.response()
    async with ctx_lock(cid):
        rec = contexts.get(cid)
        if rec is None:
            return ApiError(404, f"no context {cid!r}", "context_not_found").response()
        for name in sorted(_handles(rec)):
            ev = await engine.call("ctx_offload", ctx=name)
            if ev["done"] != "ok":
                return ApiError(400, ev["done"], "offload_failed").response()
    return _context_view(rec, await _stats())


# ---- Sessions (Codex review R12): the front end tracks the session ids it has forwarded, least recently used first,
# and keeps at most INFERD_MAX_SESSIONS of them; the oldest idle one beyond that (and any idle longer than
# INFERD_SESSION_TTL, when set) is dropped from the engine, so a stream of one-off agent names cannot grow the
# engine's session table without bound. A session with a request in flight is never dropped.
_sessions = collections.OrderedDict()  # id -> [last used, requests in flight]


def session_begin(sid):
    ent = _sessions.pop(sid, None) or [0.0, 0]
    ent[0], ent[1] = time.time(), ent[1] + 1
    _sessions[sid] = ent
    if len(_sessions) > LIM.sessions:
        for old, e in list(_sessions.items()):
            if len(_sessions) <= LIM.sessions:
                break
            if e[1] == 0:
                del _sessions[old]
                engine.background(_session_drop_quiet(old))


def session_end(sid):
    ent = _sessions.get(sid)
    if ent is not None:
        ent[0], ent[1] = time.time(), max(0, ent[1] - 1)


async def _session_drop_quiet(sid):
    try:
        await engine.call("session_drop", session=sid)
    except Exception:
        pass


@app.delete("/v1/sessions/{sid}")
async def delete_session(sid: str):
    """Forget an agent session: its cached turns leave memory and the SSD tier (shared prefixes stay)."""
    try:
        v_session(sid, "id")
    except ApiError as e:
        return e.response()
    ent = _sessions.get(sid)
    if ent is not None and ent[1] == 0:
        del _sessions[sid]
    ev = await engine.call("session_drop", session=sid)
    return {"id": sid, "object": "session", "deleted": ev["done"] == "ok"}


@app.post("/v1/sessions/{sid}/offload")
async def offload_session(sid: str):
    """Park an idle agent: its latest turn goes to the SSD tier and leaves GPU memory; its next turn restores it."""
    try:
        v_session(sid, "id")
    except ApiError as e:
        return e.response()
    ev = await engine.call("session_offload", session=sid)
    if ev["done"] != "ok":
        return ApiError(400, ev["done"], "offload_failed").response()
    return {"id": sid, "object": "session", "offloaded": True}


@app.get("/v1/cache")
async def cache_stats():
    """KV pool, snapshot slots, pinned contexts, sessions and the SSD tier, in engine units (blocks of 32 tokens)."""
    return await _stats()


async def apply_context(body):
    """Resolve "inferd": {"context", "effort"}: -> (body to render, the context's token ids or None)."""
    pol = body.get("inferd") or {}
    cid = pol.get("context")
    if cid is None:
        if pol.get("effort") is not None:  # effort alone, on any request
            kw = {**(body.get("chat_template_kwargs") or {}), **effort_kwargs(pol["effort"])}
            body = {**body, "chat_template_kwargs": kw}
        return body, None
    for _ in range(4):  # a context replaced while this launch waited for it: launch from the live record
        rec = contexts.get(cid)
        if rec is None:
            raise ApiError(404, f"no context {cid!r}", "context_not_found")
        effort = body_effort(body, rec["effort"])
        tools = body.get("tools")
        if tools and rec["tools"] and tools != rec["tools"]:
            raise ApiError(400, "the request's tools differ from the context's (tools are part of the cached prefix)")
        if tools and not rec["tools"]:
            raise ApiError(400, "this context was saved without tools; save the tools with the context")
        if any(m.get("role") == "system" for m in body.get("messages", [])) and \
                any(m.get("role") == "system" for m in rec["messages"]):
            raise ApiError(400, "the context has the system message; leave it out of the request")
        try:
            v = await ensure_variant(rec, effort)
            break
        except Stale:
            continue
    else:
        raise ApiError(409, f"context {cid!r} kept changing while launching; retry", "context_busy",
                       retry_after=LIM.retry_after)
    rec["launches"] += 1
    rec["last_used"] = time.time()
    kw = {**(body.get("chat_template_kwargs") or {}), **effort_kwargs(effort)}
    body = {**body, "messages": list(rec["messages"]) + list(body.get("messages") or []), "tools": rec["tools"],
            "chat_template_kwargs": kw}
    return body, v["tokens"]


async def _expire_once(now=None):
    now = time.time() if now is None else now
    for cid, rec in list(contexts.items()):
        if not (rec["ttl"] and now - rec["last_used"] > rec["ttl"]) or cid in _ctx_locks:
            continue  # live, or busy (a save, offload or delete in progress: not idle)
        async with ctx_lock(cid):
            if contexts.get(cid) is rec and now - rec["last_used"] > rec["ttl"]:
                contexts.pop(cid, None)
                rec["dead"] = True
                await _drop_shielded(_handles(rec))
    if LIM.session_ttl:
        for sid, (last, busy) in list(_sessions.items()):
            if not busy and now - last > LIM.session_ttl:
                del _sessions[sid]
                await _session_drop_quiet(sid)


async def _expire_loop():
    while True:
        await asyncio.sleep(5)
        try:
            await _expire_once()
        except Exception as e:  # never let the expiry task die
            print(f"serve: expiry: {type(e).__name__}: {e}", file=sys.stderr, flush=True)


@app.post("/v1/chat/completions")
async def chat(req: Request):
    try:
        body = check_chat(await read_json(req), headers=req.headers)  # one validation boundary (Codex review R03)
    except ApiError as e:
        return e.response()
    if body.get("response_format") is not None:
        return await structured_chat(body)
    return await complete(body)


class _Stream(StreamingResponse):
    """An SSE response whose cleanup also runs when the stream never started or was cut off (the client went away
    before or during it): the request's queue, session and engine work never outlive the response."""

    def __init__(self, gen, cleanup):
        super().__init__(gen, media_type="text/event-stream")
        self._cleanup = cleanup

    async def __call__(self, scope, receive, send):
        try:
            await super().__call__(scope, receive, send)
        finally:
            self._cleanup(False)


def _bad_request(e):
    return JSONResponse({"error": {"message": str(e)[:1000], "type": "invalid_request_error"}}, status_code=400)


async def complete(body):
    """One chat completion for a validated request body (check_chat) -> JSONResponse or StreamingResponse."""
    try:
        body, ctx_tokens = await apply_context(body)  # "inferd": {"context", "effort"} (agent contexts)
        prompt, thinking = await preprocess(render, body)  # bounded: INFERD_MAX_PREPROCESS
    except ApiError as e:
        return e.response()
    except (ValueError, TemplateError, TypeError, KeyError) as e:  # the chat template rejects the messages / effort
        return _bad_request(e)
    mk_prefix = body.get("_mongrel_kv")
    n_prompt = len(prompt.get("tokens", [])) + (mk_prefix.end_pos if mk_prefix is not None else 0)
    if n_prompt > LIM.prompt_tokens:
        return ApiError(400, f"prompt is {n_prompt} tokens; the limit is {LIM.prompt_tokens} "
                        "(INFERD_MAX_PROMPT_TOKENS)", "context_length_exceeded").response()
    if ctx_tokens is not None and prompt.get("tokens", [])[:len(ctx_tokens)] != ctx_tokens:
        return ApiError(400, "the rendered request does not extend the context token for token (chat template)",
                        "context_prefix_mismatch").response()
    stops = parse_stop(body.get("stop"))  # validated by check_chat
    keep_stop = bool(body.get("include_stop_str_in_output"))
    if not engine.alive:
        return ApiError(503, "engine disconnected", retry_after=LIM.retry_after).response()
    rid = next(ids)

    def given(*keys, default):  # the first field present and not null; 0 is a value, never "absent"
        return next((body[k] for k in keys if body.get(k) is not None), default)
    D = DEFAULTS
    if QWEN4 and not _GREEDY_DEFAULT:
        D = {**DEFAULTS, **QWEN4_PRESET[bool(thinking)]}
        if body.get("temperature") == 0:  # a greedy request stays greedy: no penalty added
            D.pop("presence_penalty", None)
    top_k = int(given("top_k", default=D["top_k"]))
    user_stop_ids = [int(t) for t in body.get("stop_token_ids") or []]
    stop_ids = sorted(set(([] if body.get("ignore_eos") else STOP) + user_stop_ids))  # ignore_eos: vLLM's field
    gen = {**prompt, "max_tokens": int(given("max_tokens", "max_completion_tokens", default=4096)),
           "temperature": float(given("temperature", default=D["temperature"])),
           "top_p": float(given("top_p", default=D["top_p"])), "top_k": max(0, top_k), "stop": stop_ids,
           "vocab": VOCAB_N}
    if body.get("seed") is not None:
        gen["seed"] = int(body["seed"]) % (1 << 53)  # JSON doubles carry 53 bits
    # vLLM's logits processing (src/sampler.h); only values that change anything are sent
    for k, neutral in (("presence_penalty", 0.0), ("frequency_penalty", 0.0), ("repetition_penalty", 1.0), ("min_p", 0.0)):
        v = float(given(k, default=D.get(k, neutral)))
        if v != neutral:
            gen[k] = v
    if body.get("min_tokens") and stop_ids:
        gen["min_tokens"] = int(body["min_tokens"])  # stop ids are masked until then
    if body.get("logit_bias"):
        gen["logit_bias"] = [[int(k), float(v)] for k, v in body["logit_bias"].items() if 0 <= int(k) < VOCAB_N]
    if body.get("_grammar") is not None:  # structured output, constrained: the engine samples under the schema
        gen["json_schema"] = body["_grammar"]
        if thinking:  # the reasoning is free; the grammar starts after </think>
            gen["think_end"] = tok.convert_tokens_to_ids(THINK_END)
    # Per-agent policy (extra request fields; also accepted under "inferd": {...}): max_context caps this agent's
    # prompt + output tokens, priority protects it from preemption when memory runs short (higher = kept longer).
    policy = {**body, **(body.get("inferd") or {})}
    # Cache lifetime: "session" names the agent (its latest turn is kept longest, and goes to SSD before it leaves
    # memory); "cache": "drop" keeps nothing of this request (one-off agents: memory stays flat).
    no_cache = policy.get("cache") == "drop" or mk_prefix is not None
    if no_cache:
        gen["no_cache"] = 1
    if mk_prefix is not None and (thinking or gen.get("_thinks")):
        return ApiError(
            400,
            "rendered chat template opened thinking mode, which cannot be combined with MongrelKV injection",
            "invalid_mongrel_kv_request",
            param="mongrel_kv_page",
        ).response()
    if mk_prefix is not None:
        gen.pop("snap_at", None)
        gen.update(mk_prefix.to_engine_fields())
    session = None if mk_prefix is not None else policy.get("session")  # validated: 1..128 characters, never truncated
    if session is not None:
        gen["session"] = session
    if not thinking and not no_cache and not gen.pop("_thinks", None):  # the next turn re-renders this answer token for token: snapshot while decoding
        gen["gen_snap"] = 1
    for k in ("max_context", "priority"):
        if policy.get(k) is not None:
            gen[k] = int(policy[k])
    if "priority" in gen:
        gen["priority"] = max(-10, min(10, gen["priority"]))  # a bounded scale; the engine clamps too
    tb = None  # thinking budget (TB_BRIDGE): {"budget", "cut_at", "end"} when it applies to this request
    tbn = thinking_budget_of(policy.get("thinking_budget"))
    if tbn and thinking and not PROFILE and THINK_END in tok.get_vocab():
        end_id = tok.convert_tokens_to_ids(THINK_END)
        force_ids = list(tok.encode(TB_BRIDGE, add_special_tokens=False)) + [end_id]
        room = min([gen["max_tokens"]] + [c - n_prompt for c in (gen.get("max_context"), args.max_model_len) if c and c > 0])
        at = tbn if tbn > 0 else room + tbn  # the first forced output token
        at = max(0, min(at, room - len(force_ids) - TB_ANSWER_MIN))
        if at < room:
            gen["think_budget"] = {"at": at, "end": end_id, "force": force_ids}
            tb = {"budget": tbn, "cut_at": at, "end": end_id}
    if gen.get("max_context") and n_prompt >= gen["max_context"]:
        return JSONResponse({"error": {"message": f"prompt is {n_prompt} tokens, max_context is "
                                       f"{gen['max_context']}", "type": "invalid_request_error",
                                       "code": "context_length_exceeded"}}, status_code=400)
    if mk_prefix is not None and args.max_model_len and n_prompt >= args.max_model_len:
        return JSONResponse({"error": {"message": f"prompt is {n_prompt} tokens, max_model_len is "
                                       f"{args.max_model_len}", "type": "invalid_request_error",
                                       "code": "context_length_exceeded"}}, status_code=400)
    if session is not None:
        session_begin(session)
    try:
        q = await engine.submit(rid, gen)
    except BaseException as e:
        if session is not None:
            session_end(session)
        if isinstance(e, (ConnectionError, OSError, RuntimeError, AttributeError)):
            return ApiError(503, "engine disconnected", retry_after=LIM.retry_after).response()
        raise
    over = False

    def end_request(ended):
        """Once per request, whichever path ends it: unregister, close the session, cancel unfinished engine work."""
        nonlocal over
        if over:
            return
        over = True
        engine.release(rid)
        if session is not None:
            session_end(session)
        if not ended:
            engine.background(engine.cancel_quiet(rid))
    cid, created, model = f"chatcmpl-{uuid.uuid4().hex[:24]}", int(time.time()), body.get("model", args.name)

    def split(state, piece):
        """Route text to reasoning_content until </think>, then to content."""
        if _OWN_SPLIT:
            return PROFILE.split(state, piece)
        if not state["reasoning"]:
            return None, piece
        state["buf"] += piece
        if THINK_END in state["buf"]:
            r, c = state["buf"].split(THINK_END, 1)
            state["reasoning"], state["buf"] = False, ""
            return r, c.lstrip("\n")
        keep = len(THINK_END) - 1  # a partial </think> may be straddling pieces
        r, state["buf"] = state["buf"][:-keep] if len(state["buf"]) > keep else "", state["buf"][-keep:]
        return r, None

    def usage(ev):
        u = {"prompt_tokens": ev["p"], "completion_tokens": ev["c"], "total_tokens": ev["p"] + ev["c"],
             "prompt_tokens_details": {"cached_tokens": ev["cached"]}}
        if tb and ev.get("_tb"):  # thinking budget: the reasoning tokens, the end-of-thinking token included
            u["completion_tokens_details"] = {"reasoning_tokens": ev["_tb"]["reasoning_tokens"]}
        return u

    def tb_report(n_out, end_at):
        """The thinking budget's outcome: n_out tokens generated, the first end-of-thinking token at end_at."""
        fired = n_out > tb["cut_at"] and (end_at is None or end_at >= tb["cut_at"])
        return {"budget": tb["budget"], "cut_at": tb["cut_at"], "fired": fired,
                "reasoning_tokens": end_at + 1 if end_at is not None else n_out}

    finish_map = {"stop": "stop", "length": "length"}
    # 0.8.1, as the Mac front end: tool_choice "none" leaves tool markup as text (no tool_calls), and
    # parallel_tool_calls false keeps the first call only. (required / a named function are still not enforced here.)
    tools = body.get("tools") if body.get("tool_choice") != "none" else None
    one_call = body.get("parallel_tool_calls") is False

    def tool_hold(state, c):
        """With tools: stream content up to a <tool_call>, hold everything from there for the final delta."""
        if state["tool"] is not None:
            state["tool"] += c
            return ""
        s = state["pend"] + c
        i = s.find(TOOL_OPEN)
        if i >= 0:
            state["tool"], state["pend"] = s[i:], ""
            return s[:i]
        k = next((n for n in range(min(len(TOOL_OPEN) - 1, len(s)), 0, -1) if TOOL_OPEN.startswith(s[-n:])), 0)
        state["pend"] = s[len(s) - k:] if k else ""  # a partial <tool_call> may be straddling pieces
        return s[:len(s) - k]

    if body.get("stream"):
        async def events():
            dt, state = Detok(), {"reasoning": thinking, "buf": "", "tool": None, "pend": ""}
            sm, used = (StopMatcher(stops, keep_stop) if stops else None), 0
            tb_n, tb_at = 0, None  # thinking budget: tokens seen, the first end-of-thinking token's index

            def chunk(delta, finish=None):
                return "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                              "model": model, "choices": [{"index": 0, "delta": delta,
                                                                           "finish_reason": finish}]}) + "\n\n"
            try:
                while True:
                    ev = await q.get()
                    if "t" in ev:
                        used += len(ev["t"])
                        if tb:
                            if tb_at is None and tb["end"] in ev["t"]:
                                tb_at = tb_n + ev["t"].index(tb["end"])
                            tb_n += len(ev["t"])
                        piece = "".join(dt.add(t) for t in ev["t"])
                        r, c = split(state, piece)
                        hit = False
                        if c and sm:
                            c, hit = sm.feed(c)
                        delta = {}
                        if r:
                            delta["reasoning_content"] = r
                        if c and tools:
                            c = tool_hold(state, c)
                        if c:
                            delta["content"] = c
                        if delta:
                            yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                                         "model": model, "choices": [{"index": 0, "delta": delta,
                                                                                      "finish_reason": None}]}) + "\n\n"
                        if not hit:
                            continue
                        await engine.cancel_quiet(rid)  # a stop string: end the engine's work, finish as "stop"
                        ev = dict(await _drain_done(q), done="stop", c=used)
                    elif str(ev["done"]).startswith("error") or ev["done"] == "cancelled":
                        # an engine failure is an error event, never a normal finish (Codex review R04)
                        yield "data: " + json.dumps({"error": {"message": ev["done"], "type": "server_error",
                                                               "code": "engine_error"}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    finish = finish_map.get(ev["done"], ev["done"])
                    if not (sm and sm.done):  # flush held text: a partial UTF-8 tail and the </think> look-behind
                        r, c = drain_split(split, state, dt.flush())
                        if c and sm:
                            c, hit = sm.feed(c)
                            finish = "stop" if hit else finish
                        if c and tools:
                            c = tool_hold(state, c)
                        if r or c:
                            yield chunk(dict(({"reasoning_content": r} if r else {}), **({"content": c} if c else {})))
                    if sm and not sm.done and (tail := sm.flush()):  # text held back as a possible stop prefix
                        tail = tool_hold(state, tail) if tools else tail
                        if tail:
                            yield chunk({"content": tail})
                    if state["pend"]:
                        yield chunk({"content": state["pend"]})
                    if state["tool"] is not None:  # tool calls go out whole, as one final delta
                        _, calls = parse_tool_calls(state["tool"], tools)
                        calls = calls[:1] if one_call else calls
                        if calls:
                            yield chunk({"tool_calls": [dict(c, index=n) for n, c in enumerate(calls)]})
                            finish = "tool_calls" if finish == "stop" else finish
                        else:
                            yield chunk({"content": state["tool"]})
                    if tb:
                        ev = dict(ev, _tb=tb_report(tb_n, tb_at))
                        yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                                     "model": model, "choices": [{"index": 0, "delta": {},
                                                                                  "finish_reason": finish}],
                                                     "inferd": {"thinking_budget": ev["_tb"]}}) + "\n\n"
                    else:
                        yield chunk({}, finish)
                    if (body.get("stream_options") or {}).get("include_usage"):
                        yield "data: " + json.dumps({"id": cid, "object": "chat.completion.chunk", "created": created,
                                                     "model": model, "choices": [], "usage": usage(ev)}) + "\n\n"
                    yield "data: [DONE]\n\n"
                    return
            finally:
                end_request("ev" in locals() and "t" not in ev)
        return _Stream(events(), end_request)

    out = []
    # Stop strings: watch the answer text as it arrives (the same detokenizer and reasoning split as the stream) and
    # cancel at the first match; n_used = the tokens up to the one that completed it.
    sm, sdt, sst, n_used = (StopMatcher(stops) if stops else None), Detok(), {"reasoning": thinking, "buf": ""}, None
    ended = False
    try:
        while True:
            ev = await q.get()
            if "t" in ev:
                out += ev["t"]
                if sm and n_used is None:
                    _, c = split(sst, "".join(sdt.add(t) for t in ev["t"]))
                    if c and sm.feed(c)[1]:
                        n_used = len(out)
                        await engine.cancel_quiet(rid)
            else:
                ended = True
                break
    finally:  # the client went away (CancelledError) or anything else: the engine work stops too
        end_request(ended)
    if n_used is not None:  # ended by a stop string (the engine's own end, if it raced the cancel, is moot)
        out, ev = out[:n_used], dict(ev, done="stop", c=n_used)
    if str(ev["done"]).startswith("error"):
        code = 503 if ("disconnected" in ev["done"] or "too slow" in ev["done"]) else 400 if ("too long" in ev["done"] or "max_context" in ev["done"]
                                                                or "json_schema" in ev["done"]
                                                                or "bad request" in ev["done"]) else 500
        return JSONResponse({"error": {"message": ev["done"], "type": "server_error" if code != 400 else "invalid_request_error",
                                       "code": "engine_error"}}, status_code=code)
    if tb:
        ev = dict(ev, _tb=tb_report(len(out), out.index(tb["end"]) if tb["end"] in out else None))
    text = tok.decode(out, skip_special_tokens=False)
    reasoning = None
    if _OWN_SPLIT:
        reasoning, text = PROFILE.final(text)
    elif thinking and THINK_END in text:
        reasoning, text = text.split(THINK_END, 1)
        text = text.lstrip("\n")
    elif thinking:  # cut off inside the reasoning (max_tokens): it is all reasoning, as the stream reports it
        reasoning, text = text, ""
    if stops:
        text = cut_at_stop(text, stops, keep_stop)[0]
    finish = finish_map.get(ev["done"], ev["done"])
    calls = []
    if tools:
        text, calls = parse_tool_calls(text, tools)
        calls = calls[:1] if one_call else calls
    msg = {"role": "assistant", "content": text}
    if calls:
        msg["tool_calls"] = calls
        finish = "tool_calls" if finish == "stop" else finish
    if reasoning is not None:
        msg["reasoning_content"] = reasoning
    return JSONResponse({"id": cid, "object": "chat.completion", "created": created, "model": model,
                         "choices": [{"index": 0, "message": msg, "finish_reason": finish}],
                         "usage": usage(ev), **({"inferd": {"thinking_budget": ev["_tb"]}} if tb else {})})


# Structured output (response_format): the instruction goes on the last user turn, the answer's JSON is extracted and
# validated (structured.py), and an invalid answer is retried with the validation error as a new user turn (default 2
# retries; "json_retries" in the request or under "inferd"). Streaming buffers the answer and sends it once it is valid.
# After the last failed attempt the reply is HTTP 422, code "json_validation_failed", with the last output and error.
async def structured_chat(body):
    try:
        spec = structured.parse_response_format(body["response_format"])
        policy = {**body, **(body.get("inferd") or {})}
        has_explicit_retries = "json_retries" in body or "json_retries" in (body.get("inferd") or {})
        retries = int(policy.get("json_retries", 0 if body.get("_mongrel_kv") is not None else structured.DEFAULT_RETRIES))
        if not 0 <= retries <= structured.MAX_RETRIES:
            raise ValueError(f"json_retries must be 0..{structured.MAX_RETRIES}")
        if body.get("_mongrel_kv") is not None and spec is not None and (retries > 0 or (has_explicit_retries and retries != 0)):
            return ApiError(400, "json_retries > 0 cannot be combined with MongrelKV injection",
                            "invalid_mongrel_kv_request", param="json_retries").response()
    except (ValueError, TypeError) as e:
        return JSONResponse({"error": {"message": str(e), "type": "invalid_request_error",
                                       "param": "response_format"}}, status_code=400)
    plain = {k: v for k, v in body.items() if k not in ("response_format", "stream", "stream_options", "_grammar")}
    # strict: true -> constrained decoding in the engine (src/grammar.h), validated afterwards all the same (the grammar
    # loosens anyOf/oneOf, numeric bounds, uniqueItems...); "constrained" in the request overrides either way.
    constrained = spec is not None and bool(policy.get("constrained", spec["strict"]))
    if constrained:
        plain["_grammar"] = spec["schema"]
    if spec is None:  # {"type": "text"}
        return await complete({k: v for k, v in body.items() if k not in ("response_format", "_grammar")})
    msgs = structured.add_instruction(body["messages"], structured.instruction(spec))
    tot, t0, err, content = {"p": 0, "c": 0, "cached": 0}, time.time(), None, ""
    for attempt in range(1, retries + 2):
        resp = await complete({**plain, "messages": msgs})
        if resp.status_code != 200:
            return resp
        d = json.loads(resp.body)
        u, choice = d["usage"], d["choices"][0]
        tot["p"] += u["prompt_tokens"]
        tot["c"] += u["completion_tokens"]
        tot["cached"] += u["prompt_tokens_details"]["cached_tokens"]
        msg = choice["message"]
        if msg.get("tool_calls"):  # the model chose a tool: that is the answer
            break
        content = msg.get("content") or ""
        out, err = await asyncio.to_thread(structured.check, content, spec)  # bounded work, off the event loop
        if out is not None:
            msg["content"], choice["finish_reason"] = out, "stop"
            break
        msgs = msgs + [{"role": "assistant", "content": content}, {"role": "user",
                                                                   "content": structured.retry_message(err)}]
    else:
        return JSONResponse({"error": {"message": f"no schema-valid JSON after {attempt} attempt(s): {err}",
                                       "type": "invalid_response_error", "code": "json_validation_failed",
                                       "attempts": attempt, "validation_error": err, "last_output": content}},
                            status_code=422)
    d["usage"] = {"prompt_tokens": tot["p"], "completion_tokens": tot["c"], "total_tokens": tot["p"] + tot["c"],
                  "prompt_tokens_details": {"cached_tokens": tot["cached"]}}
    d["inferd"] = {"json_attempts": attempt, "json_seconds": round(time.time() - t0, 3), "json_constrained": constrained}
    if constrained and spec.get("checked_only"):  # keywords validated after decoding, not enforced while decoding
        d["inferd"]["json_checked_only"] = spec["checked_only"]
    if not body.get("stream"):
        return JSONResponse(d)
    msg, finish = d["choices"][0]["message"], d["choices"][0]["finish_reason"]

    def chunk(delta, fin=None):
        return "data: " + json.dumps({"id": d["id"], "object": "chat.completion.chunk", "created": d["created"],
                                      "model": d["model"], "choices": [{"index": 0, "delta": delta,
                                                                        "finish_reason": fin}]}) + "\n\n"

    async def events():
        yield chunk({"role": "assistant"})
        if msg.get("reasoning_content"):
            yield chunk({"reasoning_content": msg["reasoning_content"]})
        if msg.get("content"):
            yield chunk({"content": msg["content"]})
        if msg.get("tool_calls"):
            yield chunk({"tool_calls": [dict(c, index=n) for n, c in enumerate(msg["tool_calls"])]})
        yield chunk({}, finish)
        if (body.get("stream_options") or {}).get("include_usage"):
            yield "data: " + json.dumps({"id": d["id"], "object": "chat.completion.chunk", "created": d["created"],
                                         "model": d["model"], "choices": [], "usage": d["usage"]}) + "\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(events(), media_type="text/event-stream")


if __name__ == "__main__":
    uvicorn.run(Guard(app), host=args.host, port=args.port, log_level="warning")
