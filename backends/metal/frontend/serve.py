# OpenAI-compatible HTTP front end for inferd (the native engine).
# Handles chat templating and tokenization, streams tokens back as SSE; inferd does all model work.
#   python serve.py --model <dir> --socket <run dir>/inferd.sock --port 8300 [--name <id>; default from config.json] (run.sh starts both)
import argparse, array, ast, asyncio, binascii, collections, contextlib, glob, hmac, ipaddress, itertools, json, math
import contextvars, mmap, os, re, secrets, signal, stat, sys, threading, time, uuid

from jinja2 import TemplateError

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse, PlainTextResponse, StreamingResponse
from starlette.exceptions import HTTPException as StarletteHTTPException
from transformers import AutoTokenizer

TRUST = """\
Trust model: inferd serves one trusted local user. Anyone who can reach the HTTP port (or the engine's Unix socket)
can run generations and create, offload or delete any context or session: names are not ownership, and there are no
per-user namespaces or quotas. By default the front end listens on 127.0.0.1 only, which still admits every local
process. INFERD_API_KEY=<secret> makes every endpoint (including /health) require "Authorization: Bearer <secret>";
it is required (the server refuses to start without one, 16+ characters) when --host is not a loopback address.
One key is one tenant: it authenticates, it does not isolate agents from each other.
Scoped keys: INFERD_API_KEYS_FILE=<file> (mode 600), one key per line "<id> <scopes> <secret>", scopes read
(completions, models, tokenize), metrics and admin (contexts, sessions, cache, requests: everything). Edits take
effect within a second or on SIGHUP (delete a line to revoke a key); INFERD_API_KEY stays a full-access key.
INFERD_AUDIT_LOG (on with a keys file: the serve log; 0 off; or a file) logs each request's key id, path and status.
Images: inline data: URLs only, PNG, JPEG, WebP or GIF (first frame); any other format is refused unread. Images
are decoded in a child process killed after INFERD_IMAGE_DECODE_TIMEOUT s (10; INFERD_IMAGE_DECODE=inline: in this
process). INFERD_IMAGE_URLS=1 lets callers make the server fetch any http(s) URL (internal
hosts and redirects included) and INFERD_IMAGE_FILES=1 lets them read any file this user can read: enable them only
when every caller is trusted with that access.
Limits (environment; overload answers HTTP 503 with Retry-After, oversized input 413, malformed input 400):
  INFERD_MAX_BODY_MB (100) request body; INFERD_MAX_INFLIGHT (256) requests in progress, streams included;
  INFERD_MAX_INFLIGHT_MB (1024) their bodies together; INFERD_MAX_PREPROCESS (16) concurrent tokenize/render/vision
  jobs, waiting at most INFERD_PREPROCESS_WAIT s (60); INFERD_MAX_MESSAGES (10000); INFERD_MAX_PROMPT_CHARS
  (8000000) message text; INFERD_MAX_PROMPT_TOKENS (1048576); INFERD_MAX_OUTPUT_TOKENS (262144) max_tokens;
  INFERD_EVENT_QUEUE (8192) unread engine events per request before a non-reading client's request is cancelled;
  INFERD_CLIENT_STALL (300 s; 0 = never) with engine events waiting and none read before it is cancelled too;
  INFERD_RETRY_AFTER (2) s; INFERD_TOKCACHE_MB (256) tokenizer cache; INFERD_MAX_CONTEXTS (256) and
  INFERD_MAX_CONTEXT_MB (1024) retained context records (messages, tools, token ids) together;
  INFERD_EVENT_TIMEOUT (1800 s; 0 = never) without any engine event before a request is abandoned and cancelled;
  INFERD_MAX_SESSIONS (4096) session ids kept (least recently used idle ones are dropped from the engine);
  INFERD_SESSION_TTL (0 = never) seconds before an idle session is dropped.
"""

ap = argparse.ArgumentParser(description="OpenAI-compatible HTTP front end for inferd.", epilog=TRUST,
                             formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--model", required=True)
ap.add_argument("--socket", default="/tmp/inferd.sock", help="inferd's Unix socket (run.sh: an owner-only directory)")
ap.add_argument("--host", default="127.0.0.1", help="anything but loopback requires INFERD_API_KEY")
ap.add_argument("--port", type=int, default=8300)
ap.add_argument("--name", default=None,
                help="served model name(s), comma-separated (vLLM's --served-model-name): the first is the id; "
                     "default: the checkpoint's canonical id from config.json (profiles.served_name)")
ap.add_argument("--max-model-len", type=int, default=int(os.environ.get("INFERD_MAX_MODEL_LEN") or 0),
                help="the engine's context cap (run.sh: INFERD_MAX_MODEL_LEN); 0: unknown")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I (run.sh): our own profiles/ & mongrel_kv_bridge
import mongrel_kv_bridge as _mongrelkv  # noqa: E402
_mongrelkv.add_cli_args(ap)
args = ap.parse_args()
import profiles  # noqa: E402
SERVED = [n.strip() for n in (args.name or "").split(",") if n.strip()] or [profiles.served_name(args.model)]
args.name = SERVED[0]
try:
    MONGREL_KV = _mongrelkv.MongrelKvConfig.from_args(
        args,
        model_dir=args.model,
        allow_sparse_swa=False,
        allow_nonzero_pos_offset=False,
    )
    MONGREL_KV_PAGES = (
        _mongrelkv.MongrelKvPageStore(materialize_root=MONGREL_KV.allowed_dirs[0])
        if MONGREL_KV.enabled
        else None
    )
except ValueError as _mk_err:
    sys.exit(f"serve: {_mk_err}")
def _version():
    """GET /version: a release tarball's build/BUILD-INFO "version" line, else this checkout's release."""
    try:
        bi = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "build", "BUILD-INFO")
        for ln in open(bi):
            if ln.startswith("version "):
                return ln.split(None, 1)[1].strip()
    except OSError:
        pass
    return "0.8.3"


VERSION = _version()  # inferd; GET /version
STARTED = int(time.time())


def _loopback(host):
    if host == "localhost":
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


API_KEY = os.environ.get("INFERD_API_KEY") or None  # one full-access key (id "default"), as before 0.5.4

# ---- Scoped API keys (0.5.4). INFERD_API_KEYS_FILE names a file of keys, one per line: "<id> <scopes> <secret>",
# scopes a comma list of read (completions, models, tokenize), metrics (/metrics) and admin (everything: contexts,
# sessions, cache, requests, metrics); a line starting with '#' is a comment. The file must be the server user's own and not readable by
# group or others; each secret has 16+ printable characters. Edits take effect within a second (the file's stat is
# checked at most once a second, on requests) or at once on SIGHUP, so a key is revoked by deleting its line. A file
# that stops parsing revokes every key in it (fail closed) until it parses again; INFERD_API_KEY is never affected.
# /health, /ping and /version need a key of any scope. Logs carry the key id, never the secret.
SCOPES = ("read", "metrics", "admin")
_KEY_ID_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,63}\Z")


class Keys:
    def __init__(self, path):
        self.path, self.entries, self.sig, self.checked, self.error = path, [], None, 0.0, None

    def parse(self):
        """-> [(b"Bearer <secret>", id, frozenset(scopes))]; raises ValueError naming the line."""
        st = os.stat(self.path)
        if st.st_uid != os.getuid() or st.st_mode & 0o077:
            raise ValueError(f"{self.path} must be owned by this user and not readable by group or others (chmod 600)")
        out, ids, secrets = [], set(), set()
        with open(self.path, encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split()
                if len(parts) != 3:
                    raise ValueError(f"{self.path}:{n}: expected \"<id> <scopes> <secret>\"")
                kid, scopes, secret = parts
                if not _KEY_ID_RE.match(kid) or kid == "default":
                    raise ValueError(f"{self.path}:{n}: key id must be 1-64 characters of [A-Za-z0-9._:-], not 'default'")
                sc = frozenset(scopes.split(","))
                if not sc or not sc <= set(SCOPES):
                    raise ValueError(f"{self.path}:{n}: scopes must be a comma list of {', '.join(SCOPES)}")
                if len(secret) < 16 or not all(33 <= ord(ch) < 127 for ch in secret):
                    raise ValueError(f"{self.path}:{n}: the secret must be 16+ printable ASCII characters")
                if kid in ids or secret in secrets or secret == API_KEY:
                    raise ValueError(f"{self.path}:{n}: duplicate key id or secret")
                ids.add(kid)
                secrets.add(secret)
                out.append((b"Bearer " + secret.encode(), kid, frozenset(SCOPES) if "admin" in sc else sc))
        return out

    def _sig(self):
        try:
            st = os.stat(self.path)
            return (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns, st.st_mode, st.st_uid)
        except OSError as e:
            return ("missing", e.errno)

    def reload(self, why="changed"):
        self.sig = self._sig()
        try:
            self.entries, self.error = self.parse(), None
            print(f"serve: API keys {why}: {len(self.entries)} key(s) from {self.path} "
                  f"({', '.join(k for _, k, _ in self.entries) or 'none'})", file=sys.stderr, flush=True)
        except (OSError, ValueError, UnicodeDecodeError) as e:
            self.entries, self.error = [], str(e)
            print(f"serve: API keys {why}: {e}; every key in the file is refused until it is fixed",
                  file=sys.stderr, flush=True)

    def maybe_reload(self):
        now = time.monotonic()
        if now - self.checked >= 1.0:
            self.checked = now
            if self._sig() != self.sig:
                self.reload()


KEYS = Keys(os.environ["INFERD_API_KEYS_FILE"]) if os.environ.get("INFERD_API_KEYS_FILE") else None
if KEYS is not None:
    KEYS.sig = KEYS._sig()
    try:
        KEYS.entries = KEYS.parse()
    except (OSError, ValueError, UnicodeDecodeError) as e:
        sys.exit(f"serve: INFERD_API_KEYS_FILE: {e}")
if not _loopback(args.host) and (API_KEY is not None and len(API_KEY) < 16 or
                                 API_KEY is None and not (KEYS and KEYS.entries)):
    sys.exit(f"serve: --host {args.host} is not loopback: set INFERD_API_KEY (16+ characters) or INFERD_API_KEYS_FILE "
             "first. " + TRUST)


def _auth_required():
    return API_KEY is not None or KEYS is not None


def _key_lookup(got):
    """The Authorization header -> (key id, scopes) or None. Every key is compared (constant time each)."""
    hit = None
    if API_KEY is not None and hmac.compare_digest(got, b"Bearer " + API_KEY.encode()):
        hit = ("default", frozenset(SCOPES))
    for want, kid, scopes in (KEYS.entries if KEYS is not None else ()):
        if hmac.compare_digest(got, want) and hit is None:
            hit = (kid, scopes)
    return hit


_OPEN_PATHS = ("/health", "/ping", "/version")
_READ_POST = ("/v1/chat/completions", "/v1/completions", "/tokenize", "/detokenize")


def scope_needed(method, path):
    """None (any valid key), "read", "metrics" or "admin" for a request. Anything not listed (contexts, sessions,
    cache, requests, unknown paths) needs admin."""
    if path in _OPEN_PATHS:
        return None
    get = method in ("GET", "HEAD")
    if method == "POST" and path in _READ_POST or get and (path == "/v1/models" or path.startswith("/v1/models/")):
        return "read"
    if get and path in ("/metrics", "/v1/memory"):
        return "metrics"
    return "admin"


# Audit log (0.5.4): one JSON line per HTTP request with the key id (never the secret), method, path, status and
# duration. INFERD_AUDIT_LOG: unset = on (stderr, i.e. the serve log) when INFERD_API_KEYS_FILE is set, else off;
# 0 = off; 1 or - = stderr; anything else = a file path (appended, created mode 600).
def _audit_sink():
    v = os.environ.get("INFERD_AUDIT_LOG")
    if v is None:
        v = "1" if KEYS is not None else "0"
    if v in ("", "0"):
        return None
    if v in ("1", "-"):
        return sys.stderr
    try:
        return os.fdopen(os.open(v, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600), "a", buffering=1)
    except OSError as e:
        sys.exit(f"serve: INFERD_AUDIT_LOG={v}: {e}")


AUDIT = _audit_sink()


def audit(rec):
    if AUDIT is not None:
        try:
            line = json.dumps(rec, separators=(",", ":"))
            AUDIT.write(("serve: audit " + line if AUDIT is sys.stderr else line) + "\n")
            AUDIT.flush()
        except (OSError, ValueError):
            pass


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
    client_stall = _env_num("INFERD_CLIENT_STALL", 300.0, 0.0, 1e9, float)  # s with events unread and none taken
    retry_after = _env_num("INFERD_RETRY_AFTER", 2, 1, 3600)
    tokcache = _env_num("INFERD_TOKCACHE_MB", 256, 0, 1 << 20) << 20
    contexts = _env_num("INFERD_MAX_CONTEXTS", 256, 1, 1 << 20)
    context_bytes = _env_num("INFERD_MAX_CONTEXT_MB", 1024, 1, 1 << 20) << 20  # retained context records together
    event_timeout = _env_num("INFERD_EVENT_TIMEOUT", 1800.0, 0.0, 1e9, float)  # backstop: s without an engine event
    sessions = _env_num("INFERD_MAX_SESSIONS", 4096, 1, 1 << 24)
    session_ttl = _env_num("INFERD_SESSION_TTL", 0.0, 0.0, 1e9, float)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I (run.sh): our own tokview.py
import tokview  # noqa: E402


def _tokenizer_dir(model):
    """Qwen's own Qwen4 releases (Qwen/Qwen4-35B-A3B, -FP8) keep a tiktoken tokenizer at the root with no chat template;
    the Hugging Face tokenizer and chat_template.jinja are in tokenizer-compat/ (an mlx conversion copies those to the
    root). A directory with its own tokenizer.json is used as it is. A conversion that kept only the root files (the
    Python tokenizer and tiktoken.model) gets a tokenizer built from those data files (tokview.py): the folder's code is
    never run."""
    try:
        return tokview.tokenizer_dir(model)
    except tokview.Refused as e:
        sys.exit(f"serve: {e}")


tok = AutoTokenizer.from_pretrained(_tokenizer_dir(args.model))
# Stop ids: generation_config.json when the checkpoint has one, else config.json (e.g. mlx-community Qwen3.5-9B).
_cfg_path = next(p for p in (f"{args.model}/generation_config.json", f"{args.model}/config.json") if os.path.exists(p))
gen_cfg = json.load(open(_cfg_path))


def _gen_default(key, ok):
    """A sampling default from the checkpoint's generation_config.json (as vLLM does), or None."""
    if not _cfg_path.endswith("generation_config.json"):
        return None
    v = gen_cfg.get(key)
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and ok(v) else None


# Defaults for fields a request omits (Codex review 2026-11-04, R03): top_k and top_p from generation_config.json
# (Qwen3.8: top_k 20, top_p 0.95; Gemma-4: 64, 0.95), else no limit and 1.0. Temperature stays 0.7 when omitted. With
# top_k <= 64 the default sampled request is drawn exactly on the speculative path.
DEFAULT_TOP_K = int(_gen_default("top_k", lambda v: v == int(v) and 0 <= v <= 1 << 20) or 0)
SPEC_CANDIDATES = 64  # the engine's speculative candidates per row (SPEC_TOPK; src/core/sampling.h kSpecTopK)
DEFAULT_TOP_P = float(_gen_default("top_p", lambda v: 0 < v <= 1) or 1.0)
# Qwen4-35B-A3B: the model card's sampling presets, thinking / non-thinking (used for the fields a request omits).
try:
    QWEN4_SAMPLING = json.load(open(os.path.join(args.model, "config.json"))).get("model_type") == "qwen4_moe"
except (OSError, ValueError):
    QWEN4_SAMPLING = False
QWEN4_PRESET = {True: {"temperature": 1.0, "top_p": 0.95, "top_k": 20},
                False: {"temperature": 0.7, "top_p": 0.80, "top_k": 20, "presence_penalty": 1.5}}


def qwen4_preset(body):
    if not QWEN4_SAMPLING:
        return {}
    kw = {**body, **(body.get("chat_template_kwargs") or {})}
    on = kw.get("enable_thinking") is not False and kw.get("reasoning_effort") not in ("off", "none")
    p = dict(QWEN4_PRESET[on])
    if body.get("temperature") == 0:  # a greedy request stays greedy: no penalty added
        p.pop("presence_penalty", None)
    return p


eos = gen_cfg.get("eos_token_id", gen_cfg.get("text_config", {}).get("eos_token_id", []))
_end = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|eot|>", "<end_of_turn>", "<turn|>") if t in tok.get_vocab()]
STOP = sorted(set(i for i in (eos if isinstance(eos, list) else [eos]) + _end if i is not None))
THINK_START = "<think>"
THINK_END = "</think>"
# Hy4-flash (hy-scale 23 Nov): its think tokens carry a suffix ("<think:opensource>") and its template has no
# enable_thinking switch: it reads reasoning_effort in no_think / high / max (default high). Until this fix a request with
# enable_thinking=false was rendered with reasoning_effort:high and an OPEN think block, so the model reasoned anyway and the
# reasoning came back as content (quick64: "We need answer user ..." replies, wrong answers copied from history).
_vocab = tok.get_vocab()
if THINK_START not in _vocab:
    for _t in _vocab:
        if re.fullmatch(r"<think:[A-Za-z0-9_]+>", _t) and "</" + _t[1:] in _vocab:
            THINK_START, THINK_END = _t, "</" + _t[1:]
            break
_tpl = getattr(tok, "chat_template", None) or ""
EFFORT_TEMPLATE = "'no_think'" in _tpl  # reasoning_effort: no_think | high | max
# Templates whose top effort is "max" and that do not know "xhigh" (think audit 23 Nov, frontend/test_template.py): the
# DeepSeek V4.1 template we serve (the llama.cpp port in the checkpoint's -inferd view: low / medium / high / max, anything
# else raises) answered 400 to the front end's own top level, "inferd": {"effort": "xhigh"}, and to a context saved with
# thinking on. GLM-5.3's templates match the gate too and render the same either way (anything but low / high is Max).
XHIGH_IS_MAX = not EFFORT_TEMPLATE and bool(re.search(r"""["']max["']""", _tpl)) and \
    not re.search(r"""["']xhigh["']""", _tpl)


def template_kw(kw):
    """Map the API's switches (enable_thinking, reasoning_effort none..xhigh) onto the template's own: a no_think / high /
    max template (Hy4), or xhigh -> max where the template stops at max."""
    if QWEN4_SAMPLING and kw.get("reasoning_effort") in ("none", "medium", "max"):
        eff = {"none": "off", "medium": "high", "max": "xhigh"}[kw["reasoning_effort"]]
        kw = {**kw, "reasoning_effort": eff, **({"enable_thinking": False} if eff == "off" else {})}
    if XHIGH_IS_MAX and kw.get("reasoning_effort") == "xhigh":
        return {**kw, "reasoning_effort": "max"}
    if not EFFORT_TEMPLATE:
        return kw
    kw = dict(kw)
    on = kw.pop("enable_thinking", True)
    eff = kw.get("reasoning_effort")
    kw["reasoning_effort"] = "no_think" if (not on or eff in ("none", "no_think")) else "max" if eff in ("max", "xhigh") else "high"
    return kw


# Model-family profile (frontend/profiles, branch inkling for refactor L6): None for every model but those with their
# own reply format (Inkling 2: segment markers instead of <think>); serve.py consults it in render, split, drain_split
# and the non-streaming split, and is otherwise unchanged.
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))  # run with -I (run.sh): our own profiles/, vision.py, structured.py
import profiles  # noqa: E402
PROFILE = profiles.select(args.model)


def _answers_rerendered():
    """Does the next turn render an answer exactly as the model generated it (thinking off), so that decode snapshots
    are resume points? Qwen3.8's template does (it keeps the empty think block); Qwen3.6's drops it from earlier turns,
    so a follow-up diverges right before the answer and only the prompt-end snapshot can resume it. There, decode
    snapshots are worse than useless: they make that prompt-end snapshot look redundant (a deeper one on the same
    chain), and slot pressure evicted it first (35B, 16k x 32 follow-ups: 20 of 32 agents re-prefilled, 269 tok/s).
    INFERD_GEN_SNAP=1/0 overrides the probe; "think" is auto plus decode snapshots with thinking on (see below)."""
    v = os.environ.get("INFERD_GEN_SNAP", "auto")
    if v in ("0", "1"):
        return v == "1"
    if v not in ("auto", "think"):
        sys.exit(f"serve: INFERD_GEN_SNAP={v!r} is not auto, think, 0 or 1")
    u1, u2, a = ({"role": "user", "content": "Probe question one."}, {"role": "user", "content": "Probe two."},
                 "Probe answer with some words.")
    try:
        off = template_kw({"enable_thinking": False})
        p1 = tok.apply_chat_template([u1], add_generation_prompt=True, tokenize=False, **off)
        p2 = tok.apply_chat_template([u1, {"role": "assistant", "content": a}, u2], add_generation_prompt=True,
                                     tokenize=False, **off)
    except Exception:
        return True  # the old behaviour
    return p2.startswith(p1 + a)


GEN_SNAP = _answers_rerendered()


def _thinking_rerendered():
    """Does the template keep an earlier turn's reasoning byte for byte (Qwen4: preserve_thinking by default)? Then a
    thinking reply is a resume point too, and an agent's next turn need not prefill the reply again."""
    u1, u2 = {"role": "user", "content": "Probe question one."}, {"role": "user", "content": "Probe two."}
    r, a = "Probe reasoning with some words.", "Probe answer with some words."
    try:
        on = template_kw({"enable_thinking": True})
        p1 = tok.apply_chat_template([u1], add_generation_prompt=True, tokenize=False, **on)
        p2 = tok.apply_chat_template([u1, {"role": "assistant", "content": a, "reasoning_content": r}, u2],
                                     add_generation_prompt=True, tokenize=False, **on)
    except Exception:
        return False
    return p2.startswith(p1 + r + THINK_END + a)


GEN_SNAP_THINK = os.environ.get("INFERD_GEN_SNAP") == "think" and GEN_SNAP and _thinking_rerendered()
if os.environ.get("INFERD_GEN_SNAP") == "think":
    print(f"serve: decode snapshots with thinking on: {'on' if GEN_SNAP_THINK else 'off (the template does not keep reasoning as generated)'}",
          file=sys.stderr, flush=True)


def _trims_answers():
    """Does the template strip an earlier answer's leading / trailing whitespace (Qwen3.8: content|trim)? Then the next
    prompt reproduces a reply's generated ids only up to its last non-whitespace content, and the engine must not keep its
    only snapshot past that point (SNAP_TAIL, fn-decode c44: "tail_trim" + the vocab op's "tail_ws" classes).
    INFERD_TAIL_TRIM=0 turns the flag off."""
    if os.environ.get("INFERD_TAIL_TRIM", "1") == "0" or not GEN_SNAP:
        return False
    u1, u2 = {"role": "user", "content": "Probe question one."}, {"role": "user", "content": "Probe two."}
    try:
        off = template_kw({"enable_thinking": False})
        p2 = tok.apply_chat_template([u1, {"role": "assistant", "content": "Probe answer.\n\n  "}, u2],
                                     add_generation_prompt=True, tokenize=False, **off)
    except Exception:
        return False
    return "Probe answer.\n" not in p2 and "Probe answer." in p2


TAIL_TRIM = _trims_answers()
# INFERD_DEBUG=adm: serve.py also logs every reply whose generated ids it cannot splice into the next prompt (the reason) and
# every reply whose tail it trims (gen-ids lines on stderr: serve-PORT.log).
_ADM_LOG = os.environ.get("INFERD_DEBUG", "") == "adm"


def tail_ws_classes():
    """[[id, class], ...] for every token whose text holds whitespace at an end: bit 1 ends in whitespace, bit 2 all
    whitespace, bit 4 starts with whitespace (str.isspace on the token's decoded text, the template's |trim rule)."""
    out = []
    for i in range(len(tok)):
        t = tok.decode([i], skip_special_tokens=False)
        if not t or not (t[0].isspace() or t[-1].isspace()):
            continue
        out.append([i, (1 if t[-1].isspace() else 0) | (2 if t.isspace() else 0) | (4 if t[0].isspace() else 0)])
    return out
if not GEN_SNAP:
    print("serve: decode snapshots off (the chat template re-renders earlier answers differently; INFERD_GEN_SNAP=1 "
          "forces them)", file=sys.stderr, flush=True)
# ---- Request stages (issue #13): where a request is between the HTTP front end and the engine. Every chat / text
# completion carries a Trace from acceptance; its stages are stamped in seconds since then: prepared (rendered and
# tokenized), lock_wait / locked / written / submitted (the engine socket: Engine.submit's lock, write and drain, per
# engine request), first_event (the engine's first event for it). GET /v1/requests lists the requests in flight with
# their current stage, and the event loop's worst lag over the last minute (a blocked loop stalls every request).
# A request whose first event came INFERD_STALL_LOG seconds (default 10; 0 off) or more after acceptance is logged
# with its stages.
STALL_LOG = _env_num("INFERD_STALL_LOG", 10.0, 0, 1e9, float)
_trace = contextvars.ContextVar("inferd_trace", default=None)
_traces = {}      # id -> Trace, in flight
_rid_trace = {}   # engine request id -> Trace, until its first event
_loop_lag = collections.deque()  # (monotonic time, lag s) of the last minute's samples


class Trace:
    def __init__(self, path):
        self.t0, self.path, self.stage, self.marks, self.rids, self.open = time.monotonic(), path, "accepted", {}, set(), 0
        _traces[id(self)] = self

    def mark(self, stage):
        self.stage = stage
        self.marks.setdefault(stage, round(time.monotonic() - self.t0, 4))

    def released(self, rid):
        self.rids.discard(rid)
        if not self.rids:
            self.done()

    def done(self):
        if _traces.pop(id(self), None) is not None and STALL_LOG and self.marks.get("first_event", 0) >= STALL_LOG:
            print(f"serve: slow start {self.path}: {json.dumps(self.marks)}", file=sys.stderr, flush=True)

    def view(self):
        return {"path": self.path, "stage": self.stage, "age_s": round(time.monotonic() - self.t0, 3),
                "stages": self.marks, "engine_requests": len(self.rids)}


async def _lag_loop():
    while True:
        t = time.monotonic()
        await asyncio.sleep(0.25)
        now = time.monotonic()
        _loop_lag.append((now, now - t - 0.25))
        while _loop_lag and _loop_lag[0][0] < now - 60:
            _loop_lag.popleft()


@contextlib.asynccontextmanager
async def _lifespan(_app):  # FastAPI's lifespan (on_event("startup") is deprecated); engine and _expire_loop are below
    await engine.connect()
    if KEYS is not None:  # SIGHUP: reload the keys file now (edits are also picked up within a second on requests)
        with contextlib.suppress(NotImplementedError, RuntimeError, ValueError):
            asyncio.get_running_loop().add_signal_handler(signal.SIGHUP, KEYS.reload, "reloaded (SIGHUP)")
    asyncio.create_task(_expire_loop())
    asyncio.create_task(_lag_loop())
    yield


app = FastAPI(lifespan=_lifespan)
ids = itertools.count(1)

# Vision: only for checkpoints that carry the vision tower's weights (older mlx-community 27B 4-bit snapshots have none).
_vision = None
_vision_lock = threading.Lock()  # one image encode at a time (MLX in worker threads)
import structured  # response_format: JSON extraction, schema validation, retries (structured.py)


# The tower's state (0.7.4): it loads on the first image request (MLX, in this process); a failed load is not retried
# by every request but after a back-off (10, 30, 60, 120, 240 s, then every VISION_RETRY_S, default 300), each failure
# logged; meanwhile an image request gets HTTP 503 that says when the next attempt is, with Retry-After. GET /health
# reports the state and the tower's GPU memory ("vision").
_VISION_BACKOFF = (10, 30, 60, 120, 240)


class _Tower:
    def __init__(self):
        self.lock = threading.Lock()  # one load attempt at a time
        self.state = "off"   # off (loads on the first image request), loading, ready, retrying, unsupported
        self.attempts = 0    # failed attempts since the last success
        self.error = None    # the last failure
        self.next_at = None  # wall time from which the next image request may try again (retrying)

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
        if self.state == "ready" and hasattr(_vision, "gpu_gib"):  # a torch tower (vision_torch.py) reports its own
            with contextlib.suppress(Exception):
                v["gpu_gib"] = _vision.gpu_gib()
            return v
        mx = sys.modules.get("mlx.core")  # the tower's MLX memory in this process (imported only with the tower)
        if mx is not None and self.state == "ready":
            with contextlib.suppress(Exception):
                g = lambda n: getattr(mx, n, None) or getattr(mx.metal, n)  # noqa: E731
                v["gpu_gib"] = {"active": round(g("get_active_memory")() / 2 ** 30, 3),
                                "peak": round(g("get_peak_memory")() / 2 ** 30, 3),
                                "cache": round(g("get_cache_memory")() / 2 ** 30, 3)}
        return v

    def unavailable(self):  # the 503 an image request gets inside the back-off
        wait = max(1, math.ceil((self.next_at or time.time()) - time.time()))
        return ApiError(503, f"image input unavailable: {self.error}; the next load attempt is in {wait} s "
                             f"(attempt {self.attempts + 1}); text requests are unaffected", "vision_unavailable",
                        retry_after=wait)

    def attempt(self):
        """One load attempt (under self.lock) -> the tower; ValueError (400, and remembered) when this model has none."""
        global _vision
        self.state = "loading"
        try:
            if os.environ.get("VISION") != "1":  # inferd sized its KV pool without room for the tower (see run.sh)
                print("serve: loading the vision tower with VISION=0: inferd left no GPU room for it; on machines with "
                      "64 GiB or less, restart without VISION=0 (vision is on by default) before image work", file=sys.stderr, flush=True)
            try:  # per model_type (vision.py): ValueError (400) when the family has no adapter
                from vision import load_vision
            except ImportError as e:  # MLX / mlx_vlm missing from this environment
                try:  # no MLX (a DGX Spark, the vLLM image): the torch towers (vision_torch.py; lane nc-spark)
                    from vision_torch import load_vision
                except ImportError:
                    raise ValueError(f"image and audio input are unavailable here ({str(e)[:120]})") from None
            _vision = load_vision(args.model, encode=encode_cached)
        except ValueError as e:
            self.state, self.error = "unsupported", str(e)[:300]
            raise
        except Exception as e:  # out of GPU memory etc.: retry after the back-off, never on every request
            self.attempts += 1
            self.error = f"the vision tower could not be loaded ({type(e).__name__}: {str(e)[:160]})"
            self.state, self.next_at = "retrying", time.time() + self.delay()
            print(f"serve: vision tower load attempt {self.attempts} failed ({type(e).__name__}: {str(e)[:160]}); "
                  f"image requests answer 503 for {self.delay():.0f} s, then the next one tries again; text is "
                  "unaffected", file=sys.stderr, flush=True)
            _vision = None
            raise self.unavailable() from None
        if self.attempts:
            print(f"serve: vision tower loaded after {self.attempts} failed attempt(s)", file=sys.stderr, flush=True)
        self.state, self.attempts, self.error, self.next_at = "ready", 0, None, None
        return _vision


TOWER = _Tower()


def vision():
    if _vision is not None:
        return _vision
    if TOWER.state == "unsupported":
        raise ValueError(TOWER.error)
    with TOWER.lock:
        if _vision is not None:
            return _vision
        if TOWER.state == "retrying" and time.time() < TOWER.next_at:
            raise TOWER.unavailable()
        return TOWER.attempt()


# Frames to the engine go to the transport as memoryviews (issue #13). macOS Unix sockets take ~8 KiB per send
# (net.local.stream.sendspace), and asyncio keeps a frame that could not be sent at once (the transport still held an
# earlier write) as the caller's object: with bytes, every partial send then copied the remainder (bytes[n:]), so a
# frame of S bytes cost S^2 / 16 KiB of memmove on the event loop while holding Engine.lock. A request carrying image
# rows (base64 `embeds`, hundreds of MB for a long screenshot history) measured 18 s at 128 MiB and grows with the
# square; every other request and control op waited on the lock with the engine idle. A memoryview slices in O(1).
_FRAME_OFFLOOP = 4 << 20  # bodies above this (embeds characters + 8 per token) are serialised in a worker thread


# ---- Lazy image rows (packimg, 17 Dec; 0.7.9 prototype). A document pack with images is re-sent with every question,
# and with its prefix cached the engine needs none of its image rows: yet every question base64-encoded and shipped all
# of them (Qwen4, 39 figure sheets: ~240 MB of rows, ~3.5 s of a 3.7 s TTFT). The front end remembers which images the
# engine has prefilled (by their content-key id runs) and leaves the rows of a LEADING run of such images out
# ("embeds_skip": how many rows). The engine checks at admission that its cached prefix covers them; if not, it ends the
# request at once with "error: embeds needed" and submit() resends it with every row. INFERD_LAZY_EMBEDS=0 turns it off.
LAZY_EMBEDS = os.environ.get("INFERD_LAZY_EMBEDS", "1") != "0"
_IMG_SEEN = collections.OrderedDict()   # content-key run (bytes of a hash) -> None, least recently used first
_IMG_SEEN_MAX = 65536


def _image_runs(tokens, vocab):
    """[(start, end)] of the runs of content-key ids (>= vocab) in a prompt: one run per image."""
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


def _lazy_embeds(out, tokens, emb, vocab):
    if not LAZY_EMBEDS or not vocab or isinstance(emb, (bytes, bytearray, memoryview)):
        return
    chunks = tuple(emb)
    runs = _image_runs(tokens, vocab)
    if len(runs) != len(chunks):  # adjacent images merged into one run, or another layout: send everything
        return
    import hashlib
    keys = [hashlib.blake2b(array.array("q", tokens[a:b]).tobytes(), digest_size=16).digest() for a, b in runs]
    n = 0
    while n < len(keys) and keys[n] in _IMG_SEEN:
        n += 1
    out["_lazy"] = {"keys": keys, "all": out["embeds"]}
    if n:
        out["embeds"] = Embeds(chunks[n:])
        out["embeds_skip"] = sum(b - a for a, b in runs[:n])


def _img_mark_seen(keys):
    for k in keys:
        _IMG_SEEN[k] = None
        _IMG_SEEN.move_to_end(k)
    while len(_IMG_SEEN) > _IMG_SEEN_MAX:
        _IMG_SEEN.popitem(last=False)


class Embeds:
    """A prompt's image rows (bf16 bytes, in prompt order) as the adapter's chunks: never joined, and never a base64
    Python string (issue #24). Until 0.7.2 a request with images held its rows four times over as it was sent: the
    joined bytes, their base64 text, the JSON line and its encoded copy, and it kept the base64 text for as long as the
    request ran (measured: 17-22 KB per image token and in-flight request at hidden size 2560). Those are malloc
    blocks of hundreds of MB, and macOS (27.2) keeps freed blocks of that size in the process's footprint: a front end
    serving long screenshot histories grew by gigabytes that never came back. _frame() now writes the base64 text
    straight into the frame, which is an anonymous mapping and goes back to the system when the transport has sent it.
    len() is the length of the base64 text, i.e. what the rows add to the frame."""
    __slots__ = ("chunks", "nbytes")

    def __init__(self, emb):
        chunks = (emb,) if isinstance(emb, (bytes, bytearray, memoryview)) else tuple(emb)
        self.chunks = tuple(c for c in chunks if len(c))
        self.nbytes = sum(len(c) for c in self.chunks)

    def __len__(self):
        return (self.nbytes + 2) // 3 * 4

    def b64_into(self, buf, at, step=24 << 10):
        """Write the base64 text of the concatenated chunks into buf[at:]; returns the end offset. Pieces of `step`
        bytes (a multiple of 3): the temporaries are 32 KiB whatever the rows' size, below the allocator's large
        blocks (4 MiB pieces still left about 10 MiB of footprint behind per request)."""
        carry = b""
        for c in self.chunks:
            mv, i = memoryview(c).cast("B"), 0
            if carry:
                i = min(3 - len(carry), len(mv))
                carry += bytes(mv[:i])
                if len(carry) < 3:
                    continue
                buf[at:at + 4] = binascii.b2a_base64(carry, newline=False)
                at, carry = at + 4, b""
            n = (len(mv) - i) // 3 * 3
            for j in range(i, i + n, step):
                out = binascii.b2a_base64(mv[j:min(j + step, i + n)], newline=False)
                buf[at:at + len(out)] = out
                at += len(out)
            carry = bytes(mv[i + n:])
        if carry:
            out = binascii.b2a_base64(carry, newline=False)
            buf[at:at + len(out)] = out
            at += len(out)
        return at


def _frame(obj):
    """One request line for the engine, as a memoryview. With image rows (Embeds) the line is byte for byte what
    json.dumps would give with the rows as a base64 string, built in an anonymous mapping (unmapped when the last
    view of it is released)."""
    emb = obj.get("embeds")
    if not isinstance(emb, Embeds):
        return memoryview((json.dumps(obj) + "\n").encode())
    mark = secrets.token_hex(16)
    head, sep, tail = json.dumps(dict(obj, embeds=mark)).partition('"' + mark + '"')  # same key order as obj
    if not sep or mark in tail:
        raise RuntimeError("frame: the embeds placeholder is not unique")
    head, tail = head.encode() + b'"', b'"' + tail.encode() + b"\n"
    n = len(head) + len(emb) + len(tail)
    mm = mmap.mmap(-1, n, flags=mmap.MAP_PRIVATE | mmap.MAP_ANON)
    mm[:len(head)] = head
    at = emb.b64_into(mm, len(head))
    if at + len(tail) != n:
        raise RuntimeError("frame: base64 length mismatch")
    mm[at:] = tail
    return memoryview(mm)


class Engine:
    """One socket to inferd, multiplexed by request id."""

    def __init__(self):
        self.queues = {}
        self.gen = {}  # INFERD_GEN_IDS: rid -> (the prompt's last header ids, generated ids so far)
        self.writer = None
        self.lock = asyncio.Lock()
        self.tasks = set()  # fire-and-forget cleanup (cancels, drops): referenced until done
        self.fed = {}  # rid -> [events queued, events taken at the last change, when that changed] (INFERD_CLIENT_STALL)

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
        # for constrained JSON (src/core/grammar.h); with TAIL_TRIM also the whitespace classes (SNAP_TAIL)
        self.writer.write(memoryview(await asyncio.to_thread(structured.vocab_op, tok,
                                                             {"tail_ws": tail_ws_classes()} if TAIL_TRIM else None)))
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
                if _rid_trace and (tr := _rid_trace.pop(rid, None)) is not None:
                    tr.mark("first_event")
                g = self.gen.get(rid)
                if g is not None:
                    if "t" in ev:
                        g[1].extend(ev["t"])
                    if "done" in ev:
                        del self.gen[rid]
                        gen_ids_register(g[0], g[1], ev["done"])
                q = self.queues.get(rid)
                if q is None:
                    continue
                if "ka" in ev:  # an engine keepalive (long prefill): wakes next_event, no stall / queue accounting
                    q.put_nowait(ev)
                    continue
                why = None
                if "done" not in ev and q.qsize() >= LIM.event_queue:
                    # The consumer (a client that stopped reading its stream) is that far behind: the request ends
                    # here, with one error event, instead of buffering without bound (Codex review R02).
                    why = f"{LIM.event_queue} events unread, INFERD_EVENT_QUEUE"
                elif "done" not in ev and LIM.client_stall:
                    # A stream whose client stopped reading (a proxy holding the connection open without reading it)
                    # holds its engine seat until max_tokens or INFERD_EVENT_QUEUE: end it once events have waited
                    # unread, with none taken, for INFERD_CLIENT_STALL s. A slow reader keeps taking and is not cut.
                    now, st = time.monotonic(), self.fed.setdefault(rid, [0, 0, time.monotonic()])
                    taken = st[0] - q.qsize()
                    if taken != st[1] or not q.qsize():
                        st[1], st[2] = taken, now
                    elif now - st[2] > LIM.client_stall:
                        why = f"no event read for {now - st[2]:.0f} s, INFERD_CLIENT_STALL"
                    st[0] += 1
                if why:
                    self.queues.pop(rid, None)
                    self.fed.pop(rid, None)
                    while not q.empty():
                        q.get_nowait()
                    q.put_nowait({"id": rid, "done": f"error: client too slow ({why}); request cancelled",
                                  "p": 0, "c": 0, "cached": 0})
                    self.background(self.cancel_quiet(rid))
                    continue
                if "done" in ev:
                    self.fed.pop(rid, None)
                q.put_nowait(ev)
        finally:  # inferd closed the socket or died: end every open request instead of leaving it waiting forever
            self.alive = False
            for rid, q in list(self.queues.items()):
                q.put_nowait({"id": rid, "done": "error: engine disconnected", "p": 0, "c": 0, "cached": 0})

    async def submit(self, rid, body, op="gen"):
        """_submit_raw, plus lazy image rows (_lazy_embeds): a request sent without some rows that the engine refuses
        with "error: embeds needed" is sent again with every row; a request whose prefill starts marks its images
        as held by the engine."""
        lazy = body.get("_lazy") if op == "gen" else None
        if lazy is None:
            return await self._submit_raw(rid, {k: v for k, v in body.items() if k != "_lazy"}, op)
        body = {k: v for k, v in body.items() if k != "_lazy"}
        q = await self._submit_raw(rid, body, op)
        out = asyncio.Queue()

        async def relay(q):
            first = True
            while True:
                try:
                    ev = await asyncio.wait_for(q.get(), 5.0)
                except asyncio.TimeoutError:
                    if self.queues.get(rid) is not q:  # released (client gone): nothing more will arrive
                        return
                    continue
                if first:
                    first = False
                    done = str(ev.get("done") or "")
                    if done.startswith("error: embeds needed") and body.get("embeds_skip"):
                        self.lazy_misses += 1
                        full = dict(body, embeds=lazy["all"])
                        full.pop("embeds_skip", None)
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

    lazy_misses = 0

    async def _submit_raw(self, rid, body, op="gen"):
        # A small frame is serialised before anything is registered (a cancellation here leaves nothing behind) and
        # outside the lock. A large one (image rows, a very long prompt) is built in a worker thread once the lock is
        # held, so at most one exists at a time however many requests are waiting (issue #24: with an engine that had
        # stopped reading, every waiting request used to hold its finished frame).
        msg = dict(body, op=op, id=rid)
        big = len(body.get("embeds") or "") + 8 * len(body.get("tokens") or ()) > _FRAME_OFFLOOP
        frame = None if big else _frame(msg)
        q = asyncio.Queue()
        self.queues[rid] = q
        if _REPLY_END and op == "gen" and "tokens" in body and not body.get("prefill_only") and not body.get("ctx"):
            hdr = gen_ids_begin(body["tokens"])
            if hdr is not None:
                self.gen[rid] = (hdr, [])
        written = False
        tr = _trace.get() if op == "gen" and not body.get("ctx") else None
        if tr is not None:
            tr.mark("lock_wait")
            tr.rids.add(rid)
            _rid_trace[rid] = tr
        try:
            async with self.lock:
                if tr is not None:
                    tr.mark("locked")
                if frame is None:
                    frame = await asyncio.to_thread(_frame, msg)
                self.writer.write(frame)
                written = True  # in the transport's buffer: the engine may act on it from here on
                del frame  # the transport holds what is still unsent; the mapping goes when that is gone
                if tr is not None:
                    tr.mark("written")
                await self.writer.drain()
            if tr is not None:
                tr.mark("submitted")
        except BaseException:  # failure or cancellation (CancelledError too, Codex review R07): no queue may outlive
            self.queues.pop(rid, None)  # the request, and a request the engine may have seen is cancelled there
            if tr is not None:
                _rid_trace.pop(rid, None)
                tr.released(rid)
            if written:
                self.background(self.cancel_quiet(rid))
            raise
        return q

    async def cancel(self, rid):
        async with self.lock:
            self.writer.write(_frame({"op": "cancel", "id": rid}))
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
        self.fed.pop(rid, None)
        tr = _rid_trace.pop(rid, None)
        for t in ([tr] if tr is not None else [t for t in _traces.values() if rid in t.rids]):
            t.released(rid)

    async def call(self, op, **fields):
        """One control op (or a context save, op "gen" with "ctx") -> its done event."""
        rid = next(ids)
        q = await self.submit(rid, fields, op=op)
        try:
            while True:
                ev = await next_event(q, rid)
                if ev.get("_timeout"):
                    self.background(self.cancel_quiet(rid))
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


def _engine_err_kind(done):
    """(type, code) of an engine failure for the client. A prompt the server cannot hold (the engine's "context too
    long": over max_ctx, or longer than the whole KV pool, 0.7.7) is the client's request, as OpenAI reports it:
    invalid_request_error / context_length_exceeded, in a JSON body and in a stream's error event alike (q4-gap,
    16 Dec 2026: the stream said server_error / engine_error, the JSON body invalid_request_error / engine_error)."""
    d = str(done)
    if "context too long" in d:
        return "invalid_request_error", "context_length_exceeded"
    return "server_error", "server_overloaded" if "overloaded" in d else "engine_error"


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
        if AUDIT is None:
            return await self._call(scope, receive, send, [None])
        t0, status, kid = time.time(), [0], [None]

        async def send_(m):
            if m["type"] == "http.response.start":
                status[0] = m["status"]
            await send(m)
        try:
            await self._call(scope, receive, send_, kid)
        finally:
            xr = dict(scope["headers"]).get(b"x-request-id")
            audit({"t": round(t0, 3), "key": kid[0], "method": scope["method"], "path": scope["path"],
                   "status": status[0] or None, "ms": round((time.time() - t0) * 1000, 1),
                   "client": (scope.get("client") or [None])[0],
                   **({"request_id": xr.decode("latin-1")[:128]} if xr else {})})

    async def _call(self, scope, receive, send, kid):
        headers = dict(scope["headers"])
        if _auth_required():
            if KEYS is not None:
                KEYS.maybe_reload()
            hit = _key_lookup(headers.get(b"authorization", b""))
            if hit is None:
                return await _send_json(send, 401, _err("missing or invalid API key (Authorization: Bearer ...)",
                                                        "invalid_request_error", "invalid_api_key"),
                                        [(b"www-authenticate", b"Bearer")])
            kid[0] = hit[0]
            need = scope_needed(scope["method"], scope["path"])
            if need is not None and need not in hit[1]:
                return await _send_json(send, 403, _err(f"API key {hit[0]!r} lacks the {need!r} scope for "
                                                        f"{scope['method']} {scope['path']}", "permission_error",
                                                        "insufficient_scope"))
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


@app.exception_handler(Exception)
async def _unexpected(req, e):  # a bug, not the client's fault: still an OpenAI-style error body, never a traceback
    print(f"serve: {req.url.path}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
    return JSONResponse(_err("internal error", "server_error", "internal_error"), status_code=500)


def _model_card(name):
    return {"id": name, "object": "model", "created": STARTED, "owned_by": "inferd",
            "root": os.path.basename(os.path.normpath(args.model)), "parent": None,
            "max_model_len": args.max_model_len or None, "permission": []}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [_model_card(n) for n in SERVED]}


@app.get("/v1/models/{name:path}")
async def model_card(name: str):
    if name not in SERVED:
        return ApiError(404, f"The model `{name}` does not exist.", "model_not_found", param="model").response()
    return _model_card(name)


@app.get("/health")
async def health():
    if not engine.alive:
        return JSONResponse({"ok": False, "error": "engine disconnected", "vision": TOWER.view()}, status_code=503)
    return {"ok": True, "vision": TOWER.view()}  # vision.state: off (loads on the first image) / loading / ready / retrying / unsupported


@app.api_route("/ping", methods=["GET", "POST"])
async def ping():  # vLLM / SageMaker liveness: 200 while the engine is connected
    if not engine.alive:
        return JSONResponse({"ok": False, "error": "engine disconnected"}, status_code=503)
    return {"ok": True}


@app.get("/version")
async def version():
    return {"version": VERSION, "engine": "inferd"}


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


# Endpoints vLLM serves that inferd does not (pooling, scoring, audio, LoRA, the Responses API): a clean 501 with an
# OpenAI-style error, never a 404 HTML page or a hang (docs/API-COMPAT.md).
_UNSUPPORTED = {
    "/v1/embeddings": "embeddings", "/pooling": "pooling", "/classify": "classification", "/v1/classify": "classification",
    "/score": "scoring", "/v1/score": "scoring", "/rerank": "reranking", "/v1/rerank": "reranking",
    "/v2/rerank": "reranking", "/v1/audio/transcriptions": "audio", "/v1/audio/translations": "audio",
    "/v1/audio/speech": "audio", "/v1/load_lora_adapter": "LoRA adapters", "/v1/unload_lora_adapter": "LoRA adapters",
    "/v1/responses": "the Responses API", "/v1/images/generations": "image generation"}


def _unsupported_route(path, what):
    async def handler():
        return JSONResponse(_err(f"{path}: {what} is not supported by inferd (a generative chat model server); see "
                                 "docs/API-COMPAT.md", "invalid_request_error", "unsupported_endpoint"),
                            status_code=501)
    return handler


for _p, _w in _UNSUPPORTED.items():
    app.add_api_route(_p, _unsupported_route(_p, _w), methods=["GET", "POST"], include_in_schema=False)


@app.exception_handler(StarletteHTTPException)
async def _http_error(req, e):  # unknown routes, wrong methods: OpenAI-style JSON, not FastAPI's {"detail": ...}
    code = {404: "not_found", 405: "method_not_allowed"}.get(e.status_code, "http_error")
    msg = f"{req.method} {req.url.path}: {e.detail}"
    return JSONResponse(_err(msg, "invalid_request_error" if e.status_code < 500 else "server_error", code),
                        status_code=e.status_code)


# Tool calls, Qwen3.x markup (the chat template's own format):
#   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
TOOL_OPEN = "<tool_call>"
# skip_special_tokens: true leaves these ids out of the text: the tokenizer's special tokens, except the reasoning and
# tool-call markers the front end parses the text on.
try:
    SKIP_IDS = frozenset(i for i in getattr(tok, "all_special_ids", None) or []
                         if tok.decode([i], skip_special_tokens=False) not in
                         (THINK_START, THINK_END, TOOL_OPEN, "</tool_call>", "<arg_key>", "</arg_key>", "<arg_value>",
                          "</arg_value>"))  # GLM's tool-call markers are special tokens too
except Exception:  # a tokenizer without the HF surface (tests): nothing to skip
    SKIP_IDS = frozenset()


def _text_skip(body):
    """Token ids left out of a reply's text. skip_special_tokens: true -> SKIP_IDS. A profile with drop_eos (NemoChonk)
    also never shows its end-of-reply token: a reply ends AT it, but under ignore_eos generation goes on past it, and
    its text "</s>" reached the content (#52 stopped dropping the TEXT "</s>", which the model may write itself; 0.8.2
    dropped it, so the served --ref against 0.8.2 differed). Keyed on the ids, so a "</s>" written as ordinary tokens stays."""
    skip = SKIP_IDS if body.get("skip_special_tokens") is True else frozenset()
    if getattr(globals().get("PROFILE"), "drop_eos", False):
        skip = skip | frozenset(STOP)
    return skip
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


def _coerce_param(v, typ):
    """A non-string parameter's text -> its value. JSON first; then what the model writes instead (Python's True / False /
    None, single-quoted lists and dicts, "3.0" for an integer) when the schema says which type it wants, as the
    reference Qwen parsers do. Anything else stays the text it was."""
    if isinstance(typ, frozenset):
        # Several types: the JSON value when it is one of them, else the text when that may be a string ("123" and "1.10" for an
        # optional string came out as numbers). A string is written as it is, so one in quotes keeps them.
        try:
            r = json.loads(v)
            if not isinstance(r, str) and (_json_type(r) in typ or _json_type(r) == "integer" and "number" in typ):
                return r
        except ValueError:
            if "null" in typ and v.strip() == "None":
                return None
        if "string" in typ:
            return v
        return next((r for r in (_coerce_param(v, t) for t in sorted(typ)) if not isinstance(r, str)), v)
    try:
        r = json.loads(v)
        return int(r) if typ == "integer" and isinstance(r, float) and math.isfinite(r) and r == int(r) else r  # "3.0" for an integer
    except ValueError:
        pass
    t = v.strip()
    if typ == "boolean" and t.lower() in ("true", "false"):
        return t.lower() == "true"
    if typ == "null" and t.lower() in ("none", "null"):
        return None
    if typ in ("integer", "number"):
        try:
            f = float(t)
            return int(f) if typ == "integer" and math.isfinite(f) and f == int(f) else f
        except ValueError:
            return v
    if typ in ("array", "object"):
        try:
            r = ast.literal_eval(t)
            return r if isinstance(r, (list, dict)) else v
        except (ValueError, SyntaxError):
            return v
    return v


def parse_tool_calls(text, tools=None):
    """-> (content before the first call or None, [OpenAI tool_calls]). No markup: (text, [])."""
    i = text.find(TOOL_OPEN)
    if i < 0:
        return text, []
    types, calls = _param_types(tools), []
    for m in _TOOL_RE.finditer(text, i):
        name, schema, arguments = m.group(1), types.get(m.group(1), {}), {}
        for k, v in _PARAM_RE.findall(m.group(2)):
            if schema.get(k) != "string":  # numbers, booleans, arrays, objects arrive as JSON text
                v = _coerce_param(v, schema.get(k))
            arguments[k] = v
        calls.append({"id": f"call_{uuid.uuid4().hex[:24]}", "type": "function",
                      "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}})
    if not calls:  # malformed markup: leave the text alone
        return text, []
    return (text[:i].strip() or None), calls


def _held(s, *tags):
    """Length of the longest suffix of s that could begin one of tags (to be decided by the next piece)."""
    return next((n for n in range(min(max(map(len, tags)) - 1, len(s)), 0, -1)
                 if any(t.startswith(s[-n:]) for t in tags)), 0)


class ToolDialect:
    """A model family's tool-call markup, as its chat template renders it (and the model writes it):
      qwen  <tool_call>\\n<function=NAME>\\n<parameter=K>\\nV\\n</parameter>\\n</function>\\n</tool_call>   (Qwen3.x, Flash-Next,
            Inkling via its profile; one leading and one trailing newline of a value are not part of it)
      glm   <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>                 (GLM-5.3 / -Flash)
      dsml  <｜DSML｜ calls>\\n<｜DSML｜ invoke name="NAME">\\n<｜DSML｜ parameter name="K" string="true">V</｜DSML｜ parameter>
            \\n</｜DSML｜ invoke>\\n</｜DSML｜ calls>                                                        (DeepSeek V4.1)
    Values: strings raw; anything else JSON (the request's schema says which; DSML says it per parameter)."""

    def __init__(self, name, open_, head_lit, head_end, p_open, p_key_end, p_close, f_close, block_close=None,
                 trim_nl=False):
        self.name, self.open, self.head_lit, self.head_end = name, open_, head_lit, head_end
        self.p_open, self.p_key_end, self.p_close, self.f_close = p_open, p_key_end, p_close, f_close
        self.block_close, self.trim_nl = block_close, trim_nl

    def force(self, fn=None):
        """The reply's forced opening for tool_choice required (fn None) or a named function."""
        if self.name == "qwen":  # not "<function=" alone: a prefix that ends inside a token invents names
            return f"{self.open}\n" + (f"<function={fn}>\n" if fn else "")
        if self.name == "glm":
            return self.open + (fn or "")
        return f"{self.open}\n" + (f'{self.head_lit}{fn}">\n' if fn else "")

    def tags(self):
        return [t for t in (self.open, self.p_open, self.p_key_end, self.p_close, self.f_close, self.block_close,
                            "<arg_value>" if self.name == "glm" else None) if t]


_DSML = "｜DSML｜"
TOOL_DIALECTS = {
    "qwen": ToolDialect("qwen", "<tool_call>", "<function=", ">", "<parameter=", ">", "</parameter>", "</function>",
                        trim_nl=True),
    "glm": ToolDialect("glm", "<tool_call>", "", "<arg_key>", "<arg_key>", "</arg_key>", "</arg_value>", "</tool_call>"),
    "dsml": ToolDialect("dsml", f"<{_DSML} calls>", f'<{_DSML} invoke name="', '">', f'<{_DSML} parameter name="', '"',
                        f"</{_DSML} parameter>", f"</{_DSML} invoke>", block_close=f"</{_DSML} calls>"),
}


def tool_dialect(template):
    """The dialect a chat template renders tool calls in (GLM's <arg_key>, DeepSeek's DSML, else Qwen's)."""
    t = template or ""
    return TOOL_DIALECTS["glm"] if "<arg_key>" in t else TOOL_DIALECTS["dsml"] if _DSML in t else TOOL_DIALECTS["qwen"]


TOOL_DIALECT = tool_dialect(_tpl)  # the served model's (Inkling's profile converts its calls to Qwen's markup)


class ToolStream:
    """Incremental tool-call parser (issue #12) for one ToolDialect. feed(text) / finish() -> events:
      ("content", text)               answer text before the first call (text between or after calls is dropped)
      ("call", index, id, name)       a call's head: the first tool_calls delta, arguments ""
      ("args", index, text)           the next piece of that call's arguments (a JSON object, streamed)
    For Qwen's markup a call's arguments concatenate to json.dumps(arguments) of parse_tool_calls. String parameters
    stream as they are generated; other parameters are sent whole at their closing tag (JSON-parsed then). The closing
    brace goes out at the end of the call, so the arguments of a call cut off by max_tokens never parse as JSON:
    finish() reports it in self.incomplete ({"index", "id", "name"}; index / id / name None when it was cut off before
    its name) and self.partial holds its arguments so far. tool_choice naming a function and parallel_tool_calls false
    filter calls as vLLM does: a dropped call is parsed and sends nothing. Non-streamed replies run the same parser."""

    def __init__(self, tools=None, only=None, one=False, dialect=None):
        self.d = dialect or TOOL_DIALECTS["qwen"]
        self.types, self.only, self.one = _param_types(tools), only, one
        self.phase, self.buf = "text", ""      # text | head | between | func | key | vopen | val
        self.calls = []                        # complete calls sent: OpenAI tool_calls entries
        self.cur = None                        # the call being parsed: {id, name, args, send, index, n, ...}
        self.incomplete, self.partial = None, None
        self.sent = 0                          # calls whose head went out (the OpenAI index of the next one)

    def _args(self, out, s):
        self.cur["args"] += s
        if self.cur["send"]:
            out.append(("args", self.cur["index"], s))

    def _start(self, out, name):
        send = not ((self.only and name != self.only) or ((self.one or self.only) and self.sent))
        self.cur = {"id": f"call_{uuid.uuid4().hex[:24]}", "name": name, "args": "", "send": send,
                    "index": self.sent, "n": 0}
        if send:
            self.sent += 1
            out.append(("call", self.cur["index"], self.cur["id"], name))
        self._args(out, "{")

    def _head(self, out, b):
        """b: text after the call's opening (or, in a DSML block, between invokes). -> True to continue, False to wait."""
        d, s = self.d, b.lstrip()
        ws = len(b) - len(s)
        if d.block_close and self.phase == "between":
            if s.startswith(d.block_close):
                self.phase, self.buf = "text", s[len(d.block_close):]
                return True
            if not s.startswith(d.head_lit):
                if d.head_lit.startswith(s) or d.block_close.startswith(s):
                    return False
                j = min([k for k in (s.find(d.head_lit), s.find(d.block_close)) if k >= 0] or [-1])
                if j < 0:  # junk inside the block: skip it, keep a possible tag start
                    self.buf = s[len(s) - _held(s, d.head_lit, d.block_close):]
                    return False
                self.buf = s[j:]
                return True
        if not s.startswith(d.head_lit):
            if len(s) < len(d.head_lit) and d.head_lit.startswith(s):
                return False
            return self._not_a_call(out, b)
        rest = s[len(d.head_lit):]
        if d.name == "glm":  # NAME up to the first tag: <arg_key>, or </tool_call> for a call without arguments
            if b[:1] == " ":  # "<tool_call> " in prose, never a call (the template writes the name right after)
                return self._not_a_call(out, b)
            k = rest.find("<")
            tail = rest[k:] if k >= 0 else ""
            if k < 0 or not tail.startswith((d.head_end, d.f_close)):
                if re.search(r"\S\s+\S", rest[:k] if k >= 0 else rest) or len(rest) > 256 or \
                        (k >= 0 and not (d.head_end.startswith(tail) or d.f_close.startswith(tail))):
                    return self._not_a_call(out, b)
                return False
            j = k
        else:
            j = rest.find(d.head_end)
        if j < 0:
            if (d.name == "qwen" and re.search(r"[>\s]", rest)) or (d.name == "dsml" and re.search(r'"[^>]|\n', rest)):
                return self._not_a_call(out, b)
            return False
        name = rest[:j].strip() if d.name == "glm" else rest[:j]
        if not name or re.search(r"[\s<>]", name):
            return self._not_a_call(out, b)
        self._start(out, name)
        cut = ws + len(d.head_lit) + j + (0 if d.name == "glm" else len(d.head_end))
        self.phase, self.buf = "func", b[cut:]
        return True

    def _not_a_call(self, out, b):
        if not self.sent and not self.calls:  # not a call after all: the markup is text
            out.append(("content", self.d.open))
        self.phase, self.buf = "text", b
        return True

    def _value_done(self, out, v):
        c = self.cur
        if c["string"]:
            if v:
                self._args(out, json.dumps(v, ensure_ascii=False)[1:-1])
            self._args(out, '"')
        else:
            pv = _coerce_param(c["v"] + v, self.types.get(c["name"], {}).get(c.get("key")))
            self._args(out, json.dumps(pv, ensure_ascii=False))

    def feed(self, text):
        out, self.buf = [], self.buf + text
        d = self.d
        while True:
            b = self.buf
            if self.phase == "text":
                i = b.find(d.open)
                if i < 0:
                    k = _held(b, d.open)
                    if not self.sent and not self.calls and b[:len(b) - k]:
                        out.append(("content", b[:len(b) - k]))
                    self.buf = b[len(b) - k:]
                    return out
                if not self.calls and not self.sent and b[:i]:
                    out.append(("content", b[:i]))
                self.phase, self.buf = ("between" if d.block_close else "head"), b[i + len(d.open):]
            elif self.phase in ("head", "between"):
                if not self._head(out, b):
                    return out
            elif self.phase == "func":
                i, j = b.find(d.p_open), b.find(d.f_close)
                if j >= 0 and (i < 0 or j < i):
                    self._args(out, "}")
                    if self.cur["send"]:
                        self.calls.append({"id": self.cur["id"], "type": "function",
                                           "function": {"name": self.cur["name"], "arguments": self.cur["args"]}})
                    self.cur, self.buf = None, b[j + len(d.f_close):]
                    self.phase = "between" if d.block_close else "text"
                    continue
                if i < 0:
                    self.buf = b[len(b) - _held(b, d.p_open, d.f_close):]
                    return out
                self.phase, self.buf = "key", b[i + len(d.p_open):]
            elif self.phase == "key":
                e = b.find(d.p_key_end)
                if e < 0:
                    if len(b) > 1024:  # not a parameter tag after all: skip it
                        self.phase = "func"
                        continue
                    return out
                key, rest = b[:e], b[e + len(d.p_key_end):]
                attr = None
                if d.name == "dsml":  # the rest of the tag: string="true|false"
                    g = rest.find(">")
                    if g < 0:
                        return out
                    m = re.search(r'string="(true|false)"', rest[:g])
                    attr, rest = (m.group(1) == "true") if m else None, rest[g + 1:]
                if d.name == "glm":
                    key = key.strip()
                if not key or re.search(r"\s" if d.name != "glm" else r"[<>]", key):
                    self.phase, self.buf = "func", rest
                    continue
                schema = self.types.get(self.cur["name"], {}).get(key)
                self.cur.update(key=key, string=attr if attr is not None else schema == "string", v="", lead=d.trim_nl)
                self._args(out, (", " if self.cur["n"] else "") + json.dumps(key, ensure_ascii=False) + ": " +
                           ('"' if self.cur["string"] else ""))
                self.cur["n"] += 1
                self.phase, self.buf = ("vopen" if d.name == "glm" else "val"), rest
            elif self.phase == "vopen":  # GLM: <arg_value> after </arg_key>
                s = b.lstrip()
                if s.startswith("<arg_value>"):
                    self.phase, self.buf = "val", s[len("<arg_value>"):]
                    continue
                if "<arg_value>".startswith(s):
                    return out
                self._value_done(out, "")  # a key without a value: an empty one
                self.phase = "func"
            else:  # val: the parameter's value up to its closing tag (Qwen: one leading / trailing newline dropped)
                c = self.cur
                if c["lead"]:
                    if not b:
                        return out
                    c["lead"] = False
                    if b[0] == "\n":
                        b = self.buf = b[1:]
                j = b.find(d.p_close)
                if j >= 0:
                    v = b[:j]
                    if d.trim_nl and v.endswith("\n"):
                        v = v[:-1]
                    self._value_done(out, v)
                    self.phase, self.buf = "func", b[j + len(d.p_close):]
                    continue
                k = _held(b, "\n" + d.p_close, d.p_close) if d.trim_nl else _held(b, d.p_close)
                if c["string"] and b[:len(b) - k]:
                    self._args(out, json.dumps(b[:len(b) - k], ensure_ascii=False)[1:-1])
                elif not c["string"]:
                    c["v"] += b[:len(b) - k]
                self.buf = b[len(b) - k:]
                return out

    def finish(self):
        """At the end of generation: release held text, report a call left open (the reply was cut off)."""
        out = []
        if self.phase == "text":
            if self.buf and not self.sent and not self.calls:
                out.append(("content", self.buf))
        elif self.phase == "between":  # a DSML block cut off between invokes: its finished calls stand
            if self.buf.strip() or not (self.calls or self.sent):
                self.incomplete = {"index": None, "id": None, "name": None}
        elif self.phase == "head":  # cut off before the function name was complete
            self.incomplete = {"index": None, "id": None, "name": None}
        elif self.cur is not None and self.cur["send"]:
            self.incomplete = {"index": self.cur["index"], "id": self.cur["id"], "name": self.cur["name"]}
            self.partial = self.cur["args"]
        self.buf = ""
        return out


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
        self.stops, self.keep, self.buf, self.done, self.hit = list(stops), keep, "", False, None

    def feed(self, piece):
        if self.done:
            return "", True
        s = self.buf + piece
        h = _first_stop(s, self.stops)
        if h is not None:
            self.done, self.buf, self.hit = True, "", h[1]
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


def _abandoned(rid=None):
    """The local terminal event for a request whose engine went quiet past INFERD_EVENT_TIMEOUT (Codex review
    2026-11-04, R05 backstop). `_local`: the engine never ended it, so the caller cancels it there."""
    return {"id": rid, "done": f"error: no engine event for {LIM.event_timeout:g} s (INFERD_EVENT_TIMEOUT); request "
            "abandoned", "p": 0, "c": 0, "cached": 0, "_local": True, "_timeout": True}


async def next_event(q, rid=None):
    """The request's next engine event, or _abandoned() after INFERD_EVENT_TIMEOUT seconds without one. A keepalive
    ({"id", "ka"}: nc_server during a long prefill, lane ncopt 19 Dec) counts as an engine event for the timeout and is
    not returned."""
    while True:
        if not LIM.event_timeout:
            ev = await q.get()
        else:
            try:
                ev = await asyncio.wait_for(q.get(), LIM.event_timeout)
            except asyncio.TimeoutError:
                return _abandoned(rid)
        if "ka" not in ev:
            return ev


# ---- Client disconnects (Codex review 2026-11-04, R07). A non-streaming request waits for the engine without reading
# the ASGI receive channel, so a client that hung up went unnoticed until generation finished. chat() publishes the
# request's receive here; complete() watches it while it waits and ends the request (cancelling the engine work) on
# http.disconnect. Streams are watched by Starlette (spec 2.3: listen_for_disconnect cancels the stream; _Stream cleans
# up).
_client_receive = contextvars.ContextVar("inferd_client_receive", default=None)
_GONE = {"done": "error: client disconnected", "p": 0, "c": 0, "cached": 0, "_local": True, "_gone": True}


async def _watch_disconnect(receive, q):
    """q: a request's queue, or a list of them (n choices)."""
    while True:
        try:
            msg = await receive()
        except asyncio.CancelledError:
            raise
        except Exception:  # the server's receive channel failed: the client is as good as gone
            msg = {"type": "http.disconnect"}
        if msg.get("type") == "http.disconnect":
            for x in (q if isinstance(q, list) else [q]):
                x.put_nowait(dict(_GONE))
            return
        await asyncio.sleep(0.05)  # not a disconnect (nothing else is expected once the body is read): never spin


def _template_messages(messages):
    """OpenAI clients send tool_calls[].function.arguments as a JSON string; the template iterates a mapping. Content
    parts in the other shapes vLLM accepts become the template's own: input_text / output_text / refusal -> text,
    input_image (a URL string) and image_url given as a bare string -> image_url {url}."""
    out = []
    for m in messages:
        if m.get("role") == "developer":  # OpenAI's newer name for the system role (templates know "system")
            m = {**m, "role": "system"}
        if isinstance(m.get("content"), list):
            parts = []
            for p in m["content"]:
                t = p.get("type")
                if t in ("input_text", "output_text", "refusal"):
                    p = {"type": "text", "text": p.get("text", p.get("refusal", ""))}
                elif t == "input_image" or (t == "image_url" and isinstance(p.get("image_url"), str)):
                    u = p.get("image_url")
                    p = {"type": "image_url", "image_url": {"url": u.get("url") if isinstance(u, dict) else u}}
                parts.append(p)
            m = {**m, "content": parts}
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


def _gpu_oom(done):
    """An engine step that failed for GPU memory ("error: GPU step failed: ... Insufficient Memory ...")."""
    d = str(done)
    return d.startswith("error") and ("Insufficient Memory" in d or "OutOfMemory" in d or "out of memory" in d)


def _gpu_oom_message(done):
    return (f"{done} -- the GPU ran out of memory for this step (with images: the vision tower's working memory and the "
            "engine's KV pool share the GPU budget); the request was not completed: retry, or start the server with "
            "a smaller --kv / fewer --agents")


def _has_images(messages):
    """vision.has_images without importing vision.py: that import loads MLX (and mlx_vlm, PIL, transformers'
    processors) and creates a Metal device in this process. On a text-only first request it cost ~0.6-0.8 s of TTFT and
    stalled inferd's first command buffers by ~0.5 s more (M5 Pro, 2026-11-03), so it waits for the first image."""
    return any(isinstance(m.get("content"), list) and
               any(p.get("type") in ("image_url", "image", "input_audio") for p in m["content"]) for m in messages)


def _has_audio(messages):
    return any(isinstance(m.get("content"), list) and any(p.get("type") == "input_audio" for p in m["content"])
               for m in messages)


def _tb_asked(body):
    try:
        return bool(thinking_budget_of(({**body, **(body.get("inferd") or {})}).get("thinking_budget")))
    except ApiError:
        return False


def _tb_end(thinking, kw, agp, cont):
    """The end-of-thinking token a thinking budget appends, or None (thinking off, no thinking block, a continuation)."""
    if cont or not agp:
        return None
    if PROFILE:
        f = getattr(PROFILE, "think_end", None)
        return f(kw) if f else None
    return THINK_END if thinking and THINK_END in _vocab else None


def render(body):
    """-> (inferd request fields for the prompt, thinking on). With a thinking budget the fields also carry
    "_think_end" (the marker, or None), which complete() takes out before anything reaches the engine."""
    tb = _tb_asked(body)
    kw = dict(body.get("chat_template_kwargs") or {})
    for k in ("enable_thinking", "reasoning_effort"):
        if k in body and k not in kw:
            kw[k] = body[k]
    tools = body.get("tools")
    body = {**body, "messages": _template_messages(body["messages"])}
    force = body.get("_force")  # tool_choice required / named: the call's opening markup, thinking off
    if force or body.get("_mongrel_kv") is not None:
        kw["enable_thinking"] = False
        if body.get("_mongrel_kv") is not None:
            kw["reasoning_effort"] = "none"
    thinking = kw.get("enable_thinking", True)
    if QWEN4_SAMPLING and kw.get("reasoning_effort") in ("off", "none"):
        thinking = False  # template_kw turns these into thinking off: the reply must not be split as reasoning
    if EFFORT_TEMPLATE:
        thinking = template_kw(kw)["reasoning_effort"] != "no_think"
    if PROFILE:  # the profile maps the switches onto its template and splits the reply itself
        kw, thinking = PROFILE.template_kwargs(kw), False
    # vLLM's template fields: continue_final_message (the reply continues the last assistant message),
    # add_generation_prompt (default true), documents, chat_template (refused unless trusted, check_chat).
    cont = bool(body.get("continue_final_message"))
    agp = not cont and body.get("add_generation_prompt") is not False
    extra = {k: body[k] for k in ("documents", "chat_template") if body.get(k) is not None}
    if cont:
        extra["continue_final_message"] = True
    if cont or not agp:
        thinking = False  # the output continues a message as written: no reasoning split
    if _has_images(body["messages"]):
        img_extra = {k: v for k, v in extra.items() if k != "continue_final_message"}
        if img_extra or force:
            raise ValueError("documents, chat_template and a forced tool_choice are not supported with images")
        with _vision_lock:
            v = vision()
            if (cont or not agp) and getattr(v, "needs_render", False):
                raise ValueError("continue_final_message and add_generation_prompt: false are supported with images "
                                 "only for the Qwen family")
            if _has_audio(body["messages"]) and not getattr(v, "audio", False):
                raise ValueError("audio input (input_audio) is not supported for this model")
            if getattr(v, "needs_render", False):  # the served template renders the prompt, images as image parts
                def _render(msgs):
                    t = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False,
                                                **template_kw(kw))
                    if not thinking and t.endswith(THINK_START) and \
                            "enable_thinking" not in (getattr(tok, "chat_template", None) or ""):
                        t += THINK_END
                    return PROFILE.prompt(t, kw) if PROFILE else t
                tokens, emb, mrope, delta = v.prepare(body["messages"], tools=tools, render=_render, **kw)
            elif cont or not agp:
                tokens, emb, mrope, delta = v.prepare(body["messages"], tools=tools, add_generation_prompt=agp,
                                                      continue_final_message=cont, **kw)
            elif getattr(v, "emb_chunks", False):  # the Qwen tower: one bytes object per image, as cached
                tokens, emb, mrope, delta = v.prepare(body["messages"], tools=tools, chunks=True, **kw)
            else:
                tokens, emb, mrope, delta = v.prepare(body["messages"], tools=tools, **kw)
        out = {"tokens": tokens, "embeds": Embeds(emb)}  # the adapter's chunks; base64 only inside the frame
        if getattr(v, "emb_chunks", False):  # the Qwen towers on the core scheduler (other engines take every row)
            _lazy_embeds(out, tokens, emb, getattr(v, "vocab", None))
        elif type(v).__name__ == "DeepseekVision" and isinstance(emb, (bytes, bytearray)):  # ds_server (dsmacpack)
            runs = _image_runs(tokens, v.vocab)
            rows = sum(b - a for a, b in runs)
            if rows and len(emb) % rows == 0:
                rb, mv, at, parts = len(emb) // rows, memoryview(emb), 0, []
                for a, b in runs:
                    parts.append(mv[at:at + (b - a) * rb])
                    at += (b - a) * rb
                out["embeds"] = Embeds(parts)
                _lazy_embeds(out, tokens, parts, v.vocab)
        pts = snap_points(tokens, True, final_turn=agp and not cont)
        if pts:
            out["snap_at"] = pts
        if mrope is not None:
            out.update(mrope=mrope, rope_delta=delta)
        if tb:
            out["_think_end"] = _tb_end(thinking, kw, agp, cont)
        return out, thinking
    text = tok.apply_chat_template(body["messages"], tools=tools, add_generation_prompt=agp, tokenize=False,
                                   **extra, **template_kw(kw))
    # Templates without an enable_thinking switch that always open a think block (GLM-5.3: "<|assistant|><think>",
    # reasoning_effort defaulting to max): thinking off = the empty think block GLM templates use for it.
    if not thinking and agp and not cont and text.endswith(THINK_START) and \
            "enable_thinking" not in (getattr(tok, "chat_template", None) or ""):
        text += THINK_END
    if PROFILE:
        text = PROFILE.prompt(text, kw)
    if force:
        text += force
    out = {"tokens": encode_cached(text)}
    if text.startswith(_SEG + "system"):  # agents sharing this system prompt resume after it (prefix cache)
        # after the LAST of the leading system blocks: Qwen4's template opens with its own one-line block
        # ("Reasoning effort is set to ..."), and a hint after that alone (~10 tokens, under MIN_SNAP) left a pack's
        # system prompt without a snapshot until a later prompt branched off it (dswarm, 17 Dec; Spark: fn-tier 234f3c1)
        end = pos = 0
        while text.startswith(_SEG + "system", pos):
            nxt = text.find(_SEG, pos + 1)
            if nxt < 0:
                break
            end = pos = nxt
        if end > 0:
            out["snap_at"] = [len(encode_cached(text[:end]))]
    if agp and not cont and not force:
        fin = [p for p in snap_points(out["tokens"], False) if p not in out.get("snap_at", [])][-1:]
        if fin and fin[0] >= PACK_SNAP_MIN and fin[0] > max(out.get("snap_at", [0])):  # a long prefix before the final turn
            out["snap_at"] = out.get("snap_at", []) + fin
    if body.get("_mongrel_kv") is not None and PROFILE and getattr(PROFILE, "thinks", None) and PROFILE.thinks(kw):
        out["_thinks"] = 1
    if tb:
        out["_think_end"] = _tb_end(thinking, kw, agp, cont)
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
# A profile names its own separator (NemoChonk: [INST]): without one its whole prompt was a single piece, encoded again for every
# request (39,000 tokens: 27 ms), and no earlier reply was found in it (gen_ids below). Same ids: 400 of 400 mixed prompts.
_SEG = getattr(PROFILE, "seg", None) or "<|im_start|>"
_seg_cache = {}  # piece -> (ids as array('i'), retained bytes), least recently used first
_seg_bytes = 0
_SEG_MAX_BYTES = LIM.tokcache  # INFERD_TOKCACHE_MB
_SEG_ENTRY = 232  # per entry beyond the string and the array: a dict slot and the (ids, cost) tuple (CPython 3.12)


_seg_lock = threading.Lock()  # render runs in worker threads

# INFERD_GEN_IDS (fn-decode c38): an earlier assistant turn enters the next prompt as the token ids the engine GENERATED,
# not as its text re-tokenised. A reply's generated ids need not be the canonical tokenisation of its text (a
# 512-token "length" cut, code whitespace runs); the re-tokenised follow-up then leaves the cached chain inside the
# reply and, with the shallower snapshots on that chain already evicted as redundant, re-prefills the whole context.
# For every finished greedy-or-not "gen" request whose prompt ends in an assistant header, the header ids + generated
# ids are registered under their exact text (hdr + reply, up to the template's turn-end special token); encode_cached
# uses them for a piece whose text up to that token is identical. Only where it is exact: the template must re-render
# answers as generated (GEN_SNAP's probe), the reply may hold no turn-end / turn-start token, and the turn end must be a
# special token (split out before BPE, so the piece's ids are the concatenation). 0: off; 1 (default): splice; 2: only log where
# the re-tokenised text differs (no change). Requests whose reply re-tokenises identically get the same ids either way.
_GEN_IDS = int(os.environ.get("INFERD_GEN_IDS", "1") or 0)  # default 1 since fn-decode c41
_reply_ids = {}  # hdr + reply text -> (ids as array('i'), cost), least recently used first
_reply_bytes = 0
_REPLY_MAX_BYTES = 64 << 20
_gen_stats = {"registered": 0, "used": 0, "differ": 0}


def _reply_end():
    """(turn-end text, its id, turn-start id) when splicing generated ids is exact for this template, else None."""
    if not GEN_SNAP:
        return None
    u1, u2, a = ({"role": "user", "content": "Probe question one."}, {"role": "user", "content": "Probe two."},
                 "Probe answer with some words.")
    try:
        p1 = tok.apply_chat_template([u1], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        p2 = tok.apply_chat_template([u1, {"role": "assistant", "content": a}, u2], add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
    except Exception:
        return None
    if not p2.startswith(p1 + a):
        return None
    tail = p2[len(p1) + len(a):]
    ids = tok.encode(tail, add_special_tokens=False)
    end = tok.decode(ids[:1], skip_special_tokens=False) if ids else ""
    start = tok.convert_tokens_to_ids(_SEG)
    if not end or not tail.startswith(end) or ids[0] not in set(tok.all_special_ids) | set(getattr(tok, "added_tokens_decoder", {}) or {}) \
            or not isinstance(start, int) or start < 0:
        return None
    return end, ids[0], start


_REPLY_END = _reply_end() if _GEN_IDS else None
if _GEN_IDS:
    print(f"serve: INFERD_GEN_IDS={_GEN_IDS}: " + (f"generated ids for earlier replies (turn end {_REPLY_END[0]!r})"
          if _REPLY_END else "not exact for this template: off"), file=sys.stderr, flush=True)


def gen_ids_begin(tokens):
    """-> the prompt's last-turn header ids (from its last turn-start token) when the prompt ends in a header, else None."""
    if not _REPLY_END or not tokens:
        return None
    start = _REPLY_END[2]
    for i in range(len(tokens) - 1, max(-1, len(tokens) - getattr(PROFILE, "head_max", 64)), -1):
        if tokens[i] == start:
            return list(tokens[i:])
    return None


def _gen_skip(reason, n):
    """A reply whose generated ids will not enter the next prompt: count it by reason (and log it under INFERD_DEBUG=adm)."""
    with _seg_lock:
        _gen_stats["skip"] = _gen_stats.get("skip", 0) + 1
        _gen_stats["skip_" + reason] = _gen_stats.get("skip_" + reason, 0) + 1
    if _ADM_LOG:
        print(f"serve: gen-ids: not spliced ({reason}; {n} generated tokens); totals {_gen_stats}", file=sys.stderr, flush=True)


def gen_ids_register(hdr, gen, done):
    global _reply_bytes
    if done not in ("stop", "length") or not gen:
        if gen:
            _gen_skip(f"finish {done}", len(gen))
        return
    end_id, start = _REPLY_END[1], _REPLY_END[2]
    g = gen[:-1] if gen[-1] == end_id else gen
    if not g or end_id in g or start in g:
        _gen_skip("empty reply" if not g else "turn marker inside the reply", len(gen))
        return
    # Qwen templates trim an earlier answer (|trim): the next prompt holds the reply without its leading / trailing
    # whitespace. Register the generated ids of the trimmed text: up to the trim when it falls on a token boundary (the
    # trailing whitespace tokens are then simply absent, as in the re-rendered text); when it falls inside a token (")\n"
    # then indentation), the generated ids before that token plus the canonical ids of the rest of its kept text, so the
    # prompt leaves the generated ids exactly at that token, where the engine's SNAP_TAIL expects it. A leading strip
    # shifts every position: not spliced (the engine then expects nothing of the reply to be reproduced).
    body = tok.decode(g, skip_special_tokens=False)
    if body != body.lstrip():
        _gen_skip("leading whitespace", len(gen))
        return
    tail = []
    if body != body.rstrip():
        want, m = body.rstrip(), len(g)
        while m > 0 and len(tok.decode(g[:m], skip_special_tokens=False)) > len(want):
            m -= 1
        kept = tok.decode(g[:m], skip_special_tokens=False)
        if m == 0 or not want.startswith(kept):
            _gen_skip("trim not reproducible", len(gen))
            return
        if kept != want:  # the trim falls inside token m: its kept text re-tokenised
            tail = tok.encode(want[len(kept):], add_special_tokens=False)
        with _seg_lock:
            _gen_stats["trimmed"] = _gen_stats.get("trimmed", 0) + 1
            _gen_stats["trim_inside" if tail else "trim_boundary"] = _gen_stats.get("trim_inside" if tail else "trim_boundary", 0) + 1
        if _ADM_LOG:
            print(f"serve: gen-ids: trailing whitespace trimmed: {len(g) - m} of {len(g)} generated tokens dropped"
                  f"{f', {len(tail)} re-tokenised' if tail else ''}; totals {_gen_stats}", file=sys.stderr, flush=True)
        g = g[:m]
    text = tok.decode(hdr + g, skip_special_tokens=False) + tok.decode(tail, skip_special_tokens=False)
    if not text.startswith(_SEG) or _REPLY_END[0] in text:
        _gen_skip("header or turn end in the text", len(gen))
        return
    arr = array.array("i", hdr + g + tail)
    cost = sys.getsizeof(text) + sys.getsizeof(arr) + _SEG_ENTRY
    with _seg_lock:
        if text in _reply_ids:
            _reply_bytes -= _reply_ids.pop(text)[1]
        _reply_ids[text] = (arr, cost)
        _reply_bytes += cost
        _gen_stats["registered"] += 1
        while _reply_bytes > _REPLY_MAX_BYTES:
            _reply_bytes -= _reply_ids.pop(next(iter(_reply_ids)))[1]


def _gen_ids_piece(piece):
    """A piece's ids from a registered reply (and the canonical encoding of the rest), or None."""
    k = piece.find(_REPLY_END[0])
    if k <= 0:
        return None
    with _seg_lock:
        hit = _reply_ids.get(piece[:k])
    if hit is None:
        return None
    canon = tok.encode(piece[:k], add_special_tokens=False)
    got = list(hit[0])
    same = canon == got
    with _seg_lock:
        _gen_stats["used"] += 1
        _gen_stats["differ"] += not same
    if not same:
        j = next((x for x in range(min(len(canon), len(got))) if canon[x] != got[x]), min(len(canon), len(got)))
        print(f"serve: gen-ids: a reply re-tokenises differently at token {j} of {len(got)} (canonical {len(canon)}); "
              f"{'spliced' if _GEN_IDS == 1 else 'logged only'}; totals {_gen_stats}", file=sys.stderr, flush=True)
    if _GEN_IDS != 1:
        return None
    return got + tok.encode(piece[k:], add_special_tokens=False)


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
            ids = (_gen_ids_piece(piece) if _REPLY_END and _reply_ids else None) or tok.encode(piece, add_special_tokens=False)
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

    def __init__(self, skip=frozenset()):
        self.ids, self.prefix, self.read, self.skip = [], 0, 0, skip

    def add(self, t):
        if t in self.skip:  # skip_special_tokens: true
            return ""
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


class ThinkScan:
    """Finds the end of the reasoning: the first end-of-thinking marker that is not quoted in inline code (issue #15).

    The marker is one token in every tokenizer we serve (Qwen3.5 / 3.6 / 3.8, Flash-Next, GLM, DeepSeek: `</think>`;
    Hy4: `</think:...>`), and a literal "</think>" in text encodes to that same token, so the token id cannot tell a
    model that quotes its own template ("`<think>\\n\\n</think>`") from the real boundary. The rule, bounded to one
    paragraph: a marker inside an inline code span (a backtick run, CommonMark, closed by a run of the same length; a
    span may cross a single line end, as CommonMark's do, never a blank line) is quoted only if that span closes before
    the paragraph ends. Runs pair by length, so an unmatched "``" (GLM writing "`<think>`" with the token left out of
    the text, served 30 Nov) does not hide a later "`</think>`". Qwen-family models quote the marker as "`\n</think>`" (the template always puts a newline
    before it), so the line-bounded first version of this rule took that for the end (served check, 30 Nov). A marker
    whose span is still open at a blank line, 400 characters after it (LOOK) or at the end of the reply was the real
    one. Qwen templates follow the real boundary with a blank line ("</think>\n\n"), which resolves it at once; GLM and
    DeepSeek go straight on with the answer, and the LOOK cap bounds the wait (and the risk that an answer's own code
    span closes a stray backtick from the reasoning). So a stray backtick costs at most a few hundred characters of
    streaming delay. Fenced blocks are not tracked: an unclosed ``` in the reasoning could otherwise hide the
    real marker and turn the whole answer into reasoning; a marker inside a fenced block ends the reasoning as before.

    The engine's structured-output grammar (src/core/grammar.h, CodeScan) arms at a marker only with no inline span
    open: it cannot look ahead, so it stays unconstrained in the stray-backtick case (the front end still validates the
    JSON). It never arms where this scanner says quoted.

    find(text, final) keeps its state between pieces, so streamed and whole text split alike."""

    LOOK = 400  # characters after a marker in an open span within which the span must close for it to be a quote

    def __init__(self, marker):
        self.m = marker
        self.inline = 0               # bit n: an odd number of n-backtick runs so far in this paragraph (an opener)
        self.run = 0                  # backticks in the current, unfinished run
        self.blank = True             # the current line holds only whitespace so far

    def _end_run(self):
        n, self.run = self.run, 0
        if n:  # runs pair by length (CommonMark: an opener closes at the next run of its length; others are text)
            self.inline ^= 1 << min(n, 31)

    def _text(self, s):
        for ch in s:
            if ch == "`":
                self.run += 1
                self.blank = False
            else:
                self._end_run()
                if ch == "\n":
                    if self.blank:    # a blank line ends the paragraph, and any span in it
                        self.inline = 0
                    self.blank = True
                elif ch not in " \t\r":
                    self.blank = False

    def _closes(self, s, final):
        """With a span open, just after a marker: does it close before the paragraph ends? -> True, False (a blank
        line or the reply's end came first), None (undecided: s ran out first)."""
        inline, run, blank = self.inline, 0, False
        for n, ch in enumerate(s):
            if n >= self.LOOK:  # a quote closes within a few characters; an answer must not wait on a stray backtick
                return False
            if ch == "`":
                run += 1
                blank = False
                continue
            if run and inline >> min(run, 31) & 1:  # a run that closes one of the open spans
                return True
            run = 0
            if ch == "\n":
                if blank:
                    return False
                blank = True
            elif ch not in " \t\r":
                blank = False
        if run:
            return bool(inline >> min(run, 31) & 1) if final else None
        return False if final else None

    def find(self, text, final=False):
        """-> (index of the real marker in text or -1, number of leading chars consumed). Unconsumed: a suffix that
        could begin a marker, or a marker whose span is still open with its paragraph unfinished; the caller keeps it."""
        pos = 0
        while True:
            j = text.find(self.m, pos)
            if j < 0:
                break
            self._text(text[pos:j])
            self._end_run()           # the marker's "<" ends any backtick run before it
            if not self.inline:
                return j, j
            closes = self._closes(text[j + len(self.m):], final)
            if closes is None:
                return -1, j          # wait for the span to close or the paragraph to end
            if not closes:
                return j, j           # the span never closed: a stray backtick, this marker is the real one
            self._text(self.m)        # quoted: part of the reasoning
            pos = j + len(self.m)
        k = 0 if final else _held(text[pos:], self.m)
        self._text(text[pos:len(text) - k])
        return -1, len(text) - k


def split_think(text, marker):
    """Whole text -> (reasoning, content) at the real end of thinking (ThinkScan), or None without one."""
    j, _ = ThinkScan(marker).find(text, final=True)
    return None if j < 0 else (text[:j], text[j + len(marker):])


def drain_split(split, state, tail):
    """At the terminal event: route the detokenizer's held tail, then release the reasoning text split() held back
    as a possible partial </think> (it ended inside the reasoning). Streamed and non-streamed text then agree."""
    if globals().get("PROFILE"):
        return PROFILE.drain(state, tail)
    r, c = split(state, tail)
    if state["reasoning"] and state["buf"]:
        sc, buf = state.get("scan"), state["buf"]
        j = sc.find(buf, final=True)[0] if sc else -1  # a marker held until its line ended: the reply ended first
        if j >= 0:
            state["reasoning"] = False
            r, c = (r or "") + buf[:j], (c or "") + buf[j + len(THINK_END):].lstrip("\n") or None
        else:
            r = (r or "") + buf
        state["buf"] = ""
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
# Admission (Codex review 2026-11-04, R06): a create checks the limits and reserves its slot (a new id) and its text's
# bytes in one synchronous step, before any await, so concurrent creates cannot all see room; the reservation is
# released when the create publishes, fails or is cancelled. Bytes are an estimate of what a record retains (its
# messages and tools as text, plus its token id lists), checked against INFERD_MAX_CONTEXT_MB again when the tokens
# are known (publish, and each new effort variant).
_ctx_pending = {}      # id -> reserved bytes of a create in progress
_ctx_new = set()       # ids of creates in progress that will add a record (not replace one)
_TOKEN_BYTES = 36      # a Python int in a list (pointer + int object), conservatively


def _ctx_text_bytes(messages, tools):
    return len(json.dumps([messages, tools], ensure_ascii=False, default=str)) + 512


def _ctx_bytes(rec):
    """Estimated retained bytes of one record: its text plus each distinct token list (variants may share one)."""
    lists = {id(v["tokens"]): len(v["tokens"]) for v in rec["variants"].values()}
    return rec.get("text_bytes", 0) + _TOKEN_BYTES * sum(lists.values())


def _ctx_used(exclude=None):
    return sum(_ctx_bytes(r) for k, r in contexts.items() if k != exclude) + \
        sum(b for k, b in _ctx_pending.items() if k != exclude)


def _ctx_over(what):
    return ApiError(413, f"{what}: contexts would hold over {LIM.context_bytes / 2 ** 20:g} MiB (INFERD_MAX_CONTEXT_MB); "
                    "delete one first", "context_memory_limit")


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


_SURROGATE = re.compile("[\ud800-\udfff]")


def _lone_surrogate(v):
    """-> a JSON path holding a surrogate code point (U+D800..U+DFFF), or None. Iterative: the body's depth is bounded
    by json.loads (RecursionError), not by this walk."""
    stack = [(v, "")]
    while stack:
        x, path = stack.pop()
        if isinstance(x, str):
            if _SURROGATE.search(x):
                return path or "body"
        elif isinstance(x, dict):
            for k, y in x.items():
                if _SURROGATE.search(k):
                    return f"{path}.{k!a}" if path else repr(k)
                stack.append((y, f"{path}.{k}" if path else k))
        elif isinstance(x, list):
            stack.extend((y, f"{path}[{i}]") for i, y in enumerate(x))
    return None


async def read_json(req):
    """The request body as a JSON object (NaN / Infinity rejected; Guard has bounded the size). Strings must be
    Unicode scalar values (Codex review 2026-11-04, R05): Python's decoder accepts an escaped lone surrogate ("\\ud800",
    and raw surrogate bytes via surrogatepass) that the engine's strict parser rejects, so such a body is a 400 here,
    before anything is forwarded."""
    raw = await req.body()
    try:
        b = json.loads(raw, parse_constant=_reject_constant)
    except (ValueError, RecursionError) as e:
        raise ApiError(400, f"request body is not valid JSON: {str(e)[:200]}", "invalid_json")
    if not isinstance(b, dict):
        raise ApiError(400, "request body must be a JSON object", "invalid_json")
    # Surrogates reach Python strings only through a \u escape or raw ED A0..BF bytes: skip the walk otherwise.
    if (b"\\u" in raw or b"\xed" in raw) and (where := _lone_surrogate(b)) is not None:
        raise ApiError(400, f"{where}: strings must be valid Unicode (a lone surrogate \\uD800-\\uDFFF is not)",
                       "invalid_unicode", param=where)
    return b


def choice_seed(seed, k):
    """Choice k's engine seed for an n > 1 request: seed + k wrapped into int64 (IDEAS #114: seed + k past 2^63 - 1 used to
    reach the engines as an out-of-range integer, and the per-model servers exited on it)."""
    return (seed + k + (1 << 63)) % (1 << 64) - (1 << 63)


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
                if part.get("type") not in _PART_TYPES:
                    raise _bad(f"{p}.content[{k}].type", f"content parts of type {str(part.get('type'))[:40]!r} are "
                               "not supported (text, image_url, input_audio and their input_* forms are)", "unsupported_content")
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


_PART_TYPES = ("text", "input_text", "output_text", "refusal", "image_url", "input_image", "image", "input_audio")


def v_tools(d):
    tools = d.get("tools")
    if tools is not None and (not isinstance(tools, list) or not all(isinstance(t, dict) for t in tools)):
        raise _bad("tools", "must be a list of tool objects")
    return tools


MAX_N = _env_num("INFERD_MAX_N", 16, 1, 256)  # choices per request (n)
MAX_LOGPROBS = 20                             # top logprobs per token (vLLM's default max_logprobs)
MAX_BAD_WORDS = 128                           # bad_words strings (each may become two token sequences, as vLLM)
MAX_ALLOWED = 1 << 20                         # allowed_token_ids entries (the engine's limit)
STRICT_MODEL = os.environ.get("INFERD_STRICT_MODEL") == "1"  # unknown model names: 404, as vLLM (default: accepted)
TRUST_TEMPLATE = os.environ.get("INFERD_TRUST_REQUEST_CHAT_TEMPLATE") == "1"  # vLLM's --trust-request-chat-template
# vLLM's structured-output fields (guided_* before 0.10, structured_outputs since): -> one response_format-style spec.
_GUIDED = ("guided_json", "guided_regex", "guided_choice", "guided_grammar", "guided_decoding_backend",
           "guided_whitespace_pattern", "structured_outputs")


def v_sampling_extras(b, chat):
    """vLLM's request fields shared by chat and completions (docs/API-COMPAT.md); raises ApiError."""
    if STRICT_MODEL and b.get("model") is not None and b["model"] not in SERVED:
        raise ApiError(404, f"The model `{b['model']}` does not exist.", "model_not_found", param="model")
    n = v_int(b, "n", 1, MAX_N)
    best = v_int(b, "best_of", 1, MAX_N)
    if best is not None and best != (n or 1):
        raise _bad("best_of", "best_of different from n is not supported (as in vLLM V1); leave it out", "unsupported")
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
    ati = v_type(b, "allowed_token_ids", list, "a non-empty list of token ids")
    if ati is not None and (not ati or len(ati) > MAX_ALLOWED or not all(isinstance(t, int) and not isinstance(t, bool)
                                                                       and 0 <= t < len(tok) for t in ati)):
        raise _bad("allowed_token_ids", f"a non-empty list of at most {MAX_ALLOWED} token ids in [0, {len(tok)})")
    bw = v_type(b, "bad_words", list, "a list of strings")
    if bw is not None and (len(bw) > MAX_BAD_WORDS or not all(isinstance(w, str) and w.strip() and len(w) <= 1000
                                                             for w in bw)):
        raise _bad("bad_words", f"at most {MAX_BAD_WORDS} non-empty strings of up to 1000 characters")
    # vLLM fields inferd does not implement: a clear 400, never silently a different request (sampling lane, 25 Nov).
    if b.get("use_beam_search"):
        raise _bad("use_beam_search", "beam search is not supported (vLLM V1 serves it through a separate path); "
                   "use n / best_of sampling", "unsupported")
    if b.get("length_penalty") is not None and b["length_penalty"] != 1:
        raise _bad("length_penalty", "length_penalty applies to beam search only, which is not supported",
                   "unsupported")
    if b.get("early_stopping") not in (None, False):
        raise _bad("early_stopping", "early_stopping applies to beam search only, which is not supported",
                   "unsupported")
    if b.get("logits_processors"):
        raise _bad("logits_processors", "custom logits processors are not supported (the built-in ones are: "
                   "logit_bias, min_p, min_tokens, the penalties, bad_words, allowed_token_ids)", "unsupported")
    sti = v_type(b, "stop_token_ids", list, "a list of token ids")
    if sti is not None and (len(sti) > 64 or not all(isinstance(t, int) and not isinstance(t, bool) and t >= 0
                                                       for t in sti)):
        raise _bad("stop_token_ids", "at most 64 non-negative integers")
    for k in ("ignore_eos", "include_stop_str_in_output", "skip_special_tokens", "spaces_between_special_tokens",
              "echo", "add_special_tokens", "return_tokens_as_token_ids", "return_token_ids"):
        v_type(b, k, bool, "true or false")
    v_type(b, "user", str, "a string")
    v_type(b, "metadata", dict, "an object")
    v_type(b, "request_id", str, "a string")
    if b.get("request_id") is not None and (len(b["request_id"]) > 128 or any(ord(c) < 32 for c in b["request_id"])):
        raise _bad("request_id", "at most 128 characters, no control characters")
    v_int(b, "truncate_prompt_tokens", -1, LIM.prompt_tokens)
    if b.get("truncate_prompt_tokens") == 0:
        raise _bad("truncate_prompt_tokens", "must be -1 (the model's limit) or a positive number of tokens")
    so = b.get("stream_options") or {}
    v_type(so, "continuous_usage_stats", bool, "true or false", "stream_options.")
    if b.get("prompt_logprobs") is not None:
        raise _bad("prompt_logprobs", "prompt logprobs are not supported (inferd computes logits for a prompt's last "
                   "position only, and prefix-cached positions are not recomputed)", "unsupported")
    if b.get("cache_salt") is not None:
        raise _bad("cache_salt", "not supported: inferd's prefix cache is shared by every request (one trusted user; "
                   "README, Security and limits); use \"cache\": \"drop\" to keep a request out of it", "unsupported")
    if b.get("lora_request") is not None or b.get("lora") is not None:
        raise _bad("lora_request", "LoRA adapters are not supported", "unsupported")
    if chat:
        v_type(b, "logprobs", bool, "true or false")
        tl = v_int(b, "top_logprobs", 0, MAX_LOGPROBS)
        if tl is not None and not b.get("logprobs"):
            raise _bad("top_logprobs", "needs logprobs: true")
    else:
        v_int(b, "logprobs", 0, MAX_LOGPROBS)
    return b


def bad_words_ids(words):
    """vLLM's bad_words -> token sequences (SamplingParams.update_from_tokenizer): each word as written (left-stripped)
    and, when that makes a different first token of the same length, with a leading space (the mid-text form)."""
    out = []
    for w in words:
        for space in (False, True):
            ids = tok.encode((" " if space else "") + w.lstrip(), add_special_tokens=False)
            if not ids:
                continue
            if not space or (out and ids[0] != out[-1][0] and len(ids) == len(out[-1])):
                out.append(list(ids))
    if any(len(x) > 64 for x in out):
        raise _bad("bad_words", "a word longer than 64 tokens")
    return out


def v_guided(b):
    """-> a response_format equivalent of vLLM's guided_* / structured_outputs fields, or None. guided_choice and
    guided_regex become a JSON string schema (enum / anchored pattern) decoded under the grammar and unquoted."""
    so = v_type(b, "structured_outputs", dict, "an object") or {}
    g = {k[len("guided_"):]: b[k] for k in ("guided_json", "guided_regex", "guided_choice", "guided_grammar")
         if b.get(k) is not None}
    g.update({k: v for k, v in so.items() if v is not None and k in ("json", "regex", "choice", "grammar",
                                                                       "json_object", "structural_tag")})
    bad = [k for k, v in so.items() if v is not None and k not in ("json", "regex", "choice", "grammar", "json_object",
                                                                   "structural_tag", "backend", "whitespace_pattern",
                                                                   "disable_fallback", "disable_any_whitespace",
                                                                   "disable_additional_properties")]
    if bad:
        raise _bad("structured_outputs", f"unknown field(s): {', '.join(map(str, bad))[:200]}")
    if not g:
        return None
    if len(g) > 1:
        raise _bad("structured_outputs", "give one of json, regex, choice, grammar")
    if b.get("response_format") is not None and (b["response_format"] or {}).get("type", "text") != "text":
        raise _bad("structured_outputs", "give either response_format or guided_* / structured_outputs, not both")
    kind, v = next(iter(g.items()))
    if kind in ("grammar", "structural_tag"):
        raise _bad("guided_grammar" if kind == "grammar" else "structured_outputs.structural_tag",
                   "context-free grammars are not supported (JSON Schema, regex and choice are)", "unsupported")
    if kind == "json_object":
        return {"type": "json_object"} if v else None
    if kind == "json":
        if isinstance(v, str):
            try:
                v = json.loads(v)
            except ValueError:
                raise _bad("guided_json", "must be a JSON Schema (an object or its JSON text)")
        if not isinstance(v, dict):
            raise _bad("guided_json", "must be a JSON Schema object")
        return {"type": "json_schema", "json_schema": {"name": "guided", "schema": v, "strict": True}}
    if kind == "choice":
        if not isinstance(v, list) or not v or not all(isinstance(c, str) for c in v):
            raise _bad("guided_choice", "must be a non-empty list of strings")
        return {"type": "json_schema", "json_schema": {"name": "choice", "schema": {"enum": v}, "strict": True},
                "_unquote": True}
    if not isinstance(v, str) or not v:
        raise _bad("guided_regex", "must be a non-empty string")
    return {"type": "json_schema", "json_schema": {"name": "regex", "schema": {"type": "string",
                                                                              "pattern": f"^(?:{v})$"},
                                                   "strict": True}, "_unquote": True}


def v_tool_choice(b):
    """-> None (auto), "none", "required" or a function name; raises ApiError."""
    tc = b.get("tool_choice")
    v_type(b, "parallel_tool_calls", bool, "true or false")
    if tc is None or tc == "auto":
        return None
    tools = b.get("tools") or []
    if tc == "none":
        return "none"
    if not tools:
        raise _bad("tool_choice", "needs tools")
    if tc == "required":
        return "required"
    name = (tc.get("function") or {}).get("name") if isinstance(tc, dict) else None
    if not isinstance(name, str):
        raise _bad("tool_choice", "must be none, auto, required or {type: function, function: {name}}")
    if name not in [(t.get("function") or t).get("name") for t in tools]:
        raise _bad("tool_choice", f"function {name[:64]!r} is not in tools")
    return name


def v_effort_fields(d, where=""):
    v_type(d, "enable_thinking", bool, "true or false", where)
    v_type(d, "reasoning_effort", str, "a string", where)
    kw = v_type(d, "chat_template_kwargs", dict, "an object", where)
    if kw:
        v_type(kw, "enable_thinking", bool, "true or false", where + "chat_template_kwargs.")
        v_type(kw, "reasoning_effort", str, "a string", where + "chat_template_kwargs.")


# Thinking budget (lane thinkstop, 19 Dec 2026; results: the inference study thinkstop-2026-12-19). "thinking_budget": N
# (top level or under "inferd"): N > 0 lets the reply think for at most N tokens; N < 0 cuts its thinking once the reply is
# within |N| tokens of this request's end, min(the model's max context, prompt + max_tokens, max_context). At the cut the
# engine appends TB_BRIDGE and the model's end-of-thinking token to the same sequence (no re-prefill:
# src/core/logits_proc.h think_budget) and the model goes on into its answer. The cut never comes later than
# TB_ANSWER_MIN tokens (plus the bridge) before the end, so an answer always has that much room. 0 / absent: off (the
# request is byte for byte what it was). Ignored with thinking off, or for a model without a thinking block.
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
    v_choice(pol, "spec_sampling", ("exact", "truncate"), "inferd.")
    if pol.get("thinking_budget") is not None:
        thinking_budget_of(pol["thinking_budget"], "thinking_budget")
    return pol


def check_chat(b, headers=None):
    """Validate a /v1/chat/completions body (in place; raises ApiError)."""
    b.pop("_grammar", None)  # internal (structured_chat -> complete): never from a client
    b.pop("_force", None)    # internal (tool_choice)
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
    for k in ("ignore_eos", "include_stop_str_in_output"):
        v_type(b, k, bool, "true or false")
    v_effort_fields(b)
    v_tools(b)
    try:
        stops = parse_stop(b.get("stop"))
    except ValueError as e:
        raise _bad("stop", str(e))
    if len(stops) > 64 or any(len(s) > 4096 for s in stops):
        raise _bad("stop", "at most 64 strings of up to 4096 characters")
    v_type(b, "response_format", dict, "an object")
    v_policy(b)
    v_sampling_extras(b, chat=True)
    rf = v_guided(b)
    if rf is not None:
        b["response_format"] = rf
    v_tool_choice(b)
    for k in ("add_generation_prompt", "continue_final_message"):
        v_type(b, k, bool, "true or false")
    if b.get("continue_final_message") and b.get("add_generation_prompt"):  # absent counts as false here
        raise _bad("continue_final_message", "cannot be combined with add_generation_prompt: true")
    if b.get("continue_final_message") and b["messages"][-1].get("role") != "assistant":
        raise _bad("continue_final_message", "the last message must be the assistant's")
    if b.get("chat_template") is not None:
        v_type(b, "chat_template", str, "a string")
        if not TRUST_TEMPLATE:
            raise _bad("chat_template", "request chat templates are refused (as vLLM without "
                       "--trust-request-chat-template); start the server with INFERD_TRUST_REQUEST_CHAT_TEMPLATE=1",
                       "unsupported")
    docs = b.get("documents")
    if docs is not None and not (isinstance(docs, list) and all(isinstance(d, dict) for d in docs)):
        raise _bad("documents", "must be a list of objects")
    if (b.get("n") or 1) > 1 and b.get("response_format") is not None and \
            (b["response_format"].get("type") or "text") != "text":
        raise _bad("n", "n > 1 with structured output is not supported", "unsupported")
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
                                   **template_kw(effort_kwargs(effort)))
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
    if contexts.get(rec["id"]) is rec and \
            _ctx_used(rec["id"]) + _ctx_bytes(rec) + _TOKEN_BYTES * len(tokens) > LIM.context_bytes:
        await _drop_shielded({name})
        raise _ctx_over(f"context {rec['id']!r} effort {effort}")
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
        text_bytes = _ctx_text_bytes(messages, b.get("tools"))
        async with ctx_lock(cid):
            # Check and reserve with no await in between (R06): creates of distinct ids run concurrently.
            old = contexts.get(cid)
            if old is None and len(contexts) + len(_ctx_new) >= LIM.contexts:
                raise ApiError(400, f"{len(contexts)} contexts exist and {len(_ctx_new)} are being created "
                               "(INFERD_MAX_CONTEXTS); delete one first", "context_limit")
            if _ctx_used(cid) + text_bytes > LIM.context_bytes:
                raise _ctx_over(f"context {cid!r}")
            _ctx_pending[cid] = text_bytes
            if old is None:
                _ctx_new.add(cid)
            try:
                rec = {"id": cid, "gen": next(_ctx_gen), "dead": False, "messages": messages, "tools": b.get("tools"),
                       "effort": effort, "persist": persist, "ttl": ttl, "created": int(time.time()),
                       "last_used": time.time(), "launches": 0, "variants": {}, "text_bytes": text_bytes}
                try:
                    await _save_variant(rec, effort)
                except (TemplateError, ValueError, TypeError) as e:
                    raise ApiError(400, str(e), "context_render")
                old = contexts.get(cid)  # re-read: a delete may have unpublished it meanwhile (it drops its own handles)
                # The record's real size, against everything else retained (the old record it replaces excluded).
                if _ctx_used(cid) + _ctx_bytes(rec) > LIM.context_bytes:
                    await _drop_shielded(_handles(rec))
                    raise _ctx_over(f"context {cid!r}")
                if old is None and len(contexts) + len(_ctx_new - {cid}) >= LIM.contexts:
                    await _drop_shielded(_handles(rec))  # the record was deleted meanwhile and others filled up
                    raise ApiError(400, f"{len(contexts)} contexts exist (INFERD_MAX_CONTEXTS); delete one first",
                                   "context_limit")
                contexts[cid] = rec
            finally:  # published, failed or cancelled: the reservation goes
                _ctx_pending.pop(cid, None)
                _ctx_new.discard(cid)
            if old is not None:  # replaced: the old record's handles go (none are shared: names carry the generation)
                old["dead"] = True
                await _drop_shielded(_handles(old))
        return _context_view(rec, await _stats())
    except ApiError as e:
        return e.response()


PAGE_MAX = 10000


def _page(req, items, check_id):
    """Cursor paging for the context and session lists (0.5.4): `limit` (1..10000; default: every item) and `after`
    (an id: the items after it, in id order; the id need not exist any more). items: [(id, value)].
    -> (page values, the list's paging fields)."""
    q = req.query_params
    limit, after = q.get("limit"), q.get("after")
    if limit is not None:
        if not re.fullmatch(r"[0-9]{1,6}", limit) or not 1 <= int(limit) <= PAGE_MAX:
            raise _bad("limit", f"must be an integer between 1 and {PAGE_MAX}")
        limit = int(limit)
    if after is not None:
        check_id(after, "after")
    items = sorted(items, key=lambda kv: kv[0])
    if after is not None:
        items = [kv for kv in items if kv[0] > after]
    more = limit is not None and len(items) > limit
    if limit is not None:
        items = items[:limit]
    return [v for _, v in items], {"has_more": more, "first_id": items[0][0] if items else None,
                                   "last_id": items[-1][0] if items else None}


@app.get("/v1/contexts")
async def list_contexts(req: Request):
    try:
        recs, paging = _page(req, list(contexts.items()), v_name)
    except ApiError as e:
        return e.response()
    stats = await _stats()
    return {"object": "list", "data": [_context_view(r, stats) for r in recs], **paging,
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


@app.get("/v1/sessions")
async def list_sessions(req: Request):
    """The session ids this front end has forwarded and still tracks (at most INFERD_MAX_SESSIONS), in id order."""
    try:
        ents, paging = _page(req, [(sid, (sid, e)) for sid, e in list(_sessions.items())], v_session)
    except ApiError as e:
        return e.response()
    return {"object": "list", "data": [{"id": sid, "object": "session", "last_used": round(e[0], 3),
                                        "in_flight": e[1]} for sid, e in ents], **paging}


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


@app.get("/v1/requests")
async def requests_in_flight():
    """Chat / text completions in flight and the stage each has reached (issue #13), oldest first; the event loop's
    worst lag over the last minute. Answered by the front end alone (no engine round trip)."""
    rs = sorted((t.view() for t in list(_traces.values())), key=lambda r: -r["age_s"])
    return {"requests": rs, "event_loop_lag_max_s": round(max((l for _, l in _loop_lag), default=0.0), 4),
            "engine_alive": engine.alive}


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


def _request_id(req, body):
    """X-Request-Id (vLLM): the response id is built from it (a body "request_id" wins) and it is echoed back."""
    xr = req.headers.get("x-request-id")
    if xr and len(xr) <= 128 and all(32 <= ord(c) < 127 for c in xr):
        body["_xrid"] = xr
        return xr
    body.pop("_xrid", None)
    return None


def _echo_id(resp, xr):
    if xr is not None:
        resp.headers["X-Request-Id"] = xr
    return resp


@app.post("/v1/chat/completions")
async def chat(req: Request):
    _client_receive.set(req.receive)  # complete() watches it for http.disconnect while it waits (R07)
    try:
        body = check_chat(await read_json(req), headers=req.headers)  # one validation boundary (Codex review R03)
    except ApiError as e:
        return e.response()
    xr = _request_id(req, body)
    tc = v_tool_choice(body)  # required / a named function: the reply opens with the call's markup (thinking off)
    if tc not in (None, "none") and getattr(PROFILE, "no_force", False):  # Glimmer: the forced opening is Qwen markup
        return _echo_id(ApiError(400, f"tool_choice {tc!r} is not supported for this model; use \"auto\"").response(), xr)
    forcer = PROFILE if hasattr(PROFILE, "force") else TOOL_DIALECT  # a profile's opening is in its model's own markup
    if tc == "required":
        body["_force"] = forcer.force()
    elif tc not in (None, "none"):
        body["_force"] = forcer.force(tc)
    tr = Trace("/v1/chat/completions")
    _trace.set(tr)
    try:
        if body.get("response_format") is not None:
            return _echo_id(await structured_chat(body), xr)
        return _echo_id(await complete(body), xr)
    finally:
        if not tr.rids:  # never reached the engine, or already ended (a non-streamed reply)
            tr.done()


# ---- /v1/completions (legacy text completions): the prompt is tokenized as given (no chat template), then the same
# engine path as chat. prompt: a string, a list of strings, a list of token ids or a list of those lists.
def check_completion(b):
    b.pop("_grammar", None)
    b.pop("_force", None)
    b.pop("_mongrel_kv", None)
    if _mongrelkv.has_mongrel_kv_fields(b):
        try:
            _mongrelkv.reject_unsupported_endpoint(MONGREL_KV, b, "/v1/completions")
        except _mongrelkv.MongrelKvHttpError as e:
            raise ApiError(e.status, e.message, e.code, param=e.param) from None
    v_type(b, "model", str, "a string")
    pr = b.get("prompt")
    if isinstance(pr, str) or (isinstance(pr, list) and pr and all(isinstance(x, int) and not isinstance(x, bool)
                                                                   for x in pr)):
        prompts = [pr]
    elif isinstance(pr, list) and pr and all(isinstance(x, str) or (isinstance(x, list) and x and all(
            isinstance(t, int) and not isinstance(t, bool) for t in x)) for x in pr):
        prompts = list(pr)
    else:
        raise _bad("prompt", "must be a string, a list of strings, a list of token ids or a list of such lists")
    if len(prompts) > MAX_N:
        raise _bad("prompt", f"at most {MAX_N} prompts per request")
    if any(isinstance(x, str) and len(x) > LIM.prompt_chars for x in prompts):
        raise ApiError(413, f"a prompt is over {LIM.prompt_chars} characters (INFERD_MAX_PROMPT_CHARS)",
                       "request_too_large", param="prompt")
    if b.get("suffix") not in (None, ""):
        raise _bad("suffix", "suffix (fill-in-the-middle) is not supported, as in vLLM", "unsupported")
    v_type(b, "stream", bool, "true or false")
    so = v_type(b, "stream_options", dict, "an object")
    if so:
        v_type(so, "include_usage", bool, "true or false", "stream_options.")
    for k in ("max_tokens", "max_completion_tokens"):
        v_int(b, k, 1, LIM.output_tokens)
    v_num(b, "temperature", 0, 2)
    v_num(b, "top_p", 0, 1, lo_open=True)
    v_int(b, "top_k", -1, 1 << 20)
    v_int(b, "seed", -(1 << 63), (1 << 63) - 1)
    try:
        stops = parse_stop(b.get("stop"))
    except ValueError as e:
        raise _bad("stop", str(e))
    if len(stops) > 64 or any(len(s) > 4096 for s in stops):
        raise _bad("stop", "at most 64 strings of up to 4096 characters")
    v_policy(b)
    if (b.get("inferd") or {}).get("context") is not None or b.get("context") is not None:
        raise _bad("inferd.context", "saved contexts are for /v1/chat/completions")
    v_sampling_extras(b, chat=False)
    rf = v_guided(b) or (b.get("response_format") if isinstance(b.get("response_format"), dict) else None)
    if b.get("response_format") is not None and not isinstance(b["response_format"], dict):
        raise _bad("response_format", "must be an object")
    if rf is not None and (rf.get("type") or "text") != "text":
        if rf.get("_unquote"):
            raise _bad("guided_choice", "guided_choice / guided_regex are supported on /v1/chat/completions only",
                       "unsupported")
        try:
            spec = structured.parse_response_format(rf)
        except (ValueError, TypeError) as e:
            raise _bad("response_format", str(e))
        b["_grammar"] = spec["schema"]  # constrained decoding of the raw continuation (no instruction, no retries)
    return b, prompts


@app.post("/v1/completions")
async def completions(req: Request):
    _client_receive.set(req.receive)
    try:
        body, raw = check_completion(await read_json(req))
    except ApiError as e:
        return e.response()
    xr = _request_id(req, body)

    def tokenize_all():
        out = []
        for x in raw:
            if isinstance(x, str):
                ids_ = tok.encode(x, add_special_tokens=body.get("add_special_tokens", True) is not False)
                out.append({"tokens": ids_, "text": x})
            else:
                out.append({"tokens": list(x), "text": tok.decode(x, skip_special_tokens=False)
                            if body.get("echo") else ""})
        return out
    try:
        prompts = await preprocess(tokenize_all)
    except ApiError as e:
        return e.response()
    except (ValueError, TypeError, OverflowError) as e:
        return _bad_request(e)
    vocab = len(tok)
    for p in prompts:
        if not p["tokens"]:
            return _bad("prompt", "a prompt is empty").response()
        if any(t < 0 or t >= vocab for t in p["tokens"]):
            return _bad("prompt", f"token ids must be in [0, {vocab})").response()
    tr = Trace("/v1/completions")
    tr.mark("prepared")
    _trace.set(tr)
    try:
        return _echo_id(await complete(body, prompts), xr)
    finally:
        if not tr.rids:
            tr.done()


# ---- vLLM's tokenizer endpoints
@app.post("/tokenize")
async def tokenize(req: Request):
    try:
        b = await read_json(req)
        v_type(b, "model", str, "a string")
        for k in ("add_special_tokens", "add_generation_prompt", "continue_final_message", "return_token_strs"):
            v_type(b, k, bool, "true or false")
        if b.get("messages") is not None:
            v_messages(b["messages"])
            v_tools(b)
            v_effort_fields(b)
            if b.get("chat_template") is not None and not TRUST_TEMPLATE:
                raise _bad("chat_template", "request chat templates are refused (INFERD_TRUST_REQUEST_CHAT_TEMPLATE)")
            body = dict(b)
            if body.get("add_generation_prompt") is None and not body.get("continue_final_message"):
                body["add_generation_prompt"] = True
            if _has_images(body["messages"]):
                raise _bad("messages", "/tokenize does not count image prompts")
            tokens = (await preprocess(render, body))[0]["tokens"]
        elif isinstance(b.get("prompt"), str):
            if len(b["prompt"]) > LIM.prompt_chars:
                raise ApiError(413, "prompt too long (INFERD_MAX_PROMPT_CHARS)", "request_too_large")
            tokens = await preprocess(tok.encode, b["prompt"], add_special_tokens=b.get("add_special_tokens", True)
                                      is not False)
        else:
            raise _bad("prompt", "give prompt (a string) or messages")
    except ApiError as e:
        return e.response()
    except (ValueError, TemplateError, TypeError, KeyError) as e:
        return _bad_request(e)
    out = {"count": len(tokens), "max_model_len": args.max_model_len or None, "tokens": list(tokens),
           "token_strs": tok.convert_ids_to_tokens(list(tokens)) if b.get("return_token_strs") else None}
    return out


@app.post("/detokenize")
async def detokenize(req: Request):
    try:
        b = await read_json(req)
        t = b.get("tokens")
        if not isinstance(t, list) or not all(isinstance(x, int) and not isinstance(x, bool) for x in t):
            raise _bad("tokens", "must be a list of token ids")
        if len(t) > LIM.prompt_tokens:
            raise ApiError(413, "too many tokens (INFERD_MAX_PROMPT_TOKENS)", "request_too_large")
        if any(x < 0 or x >= len(tok) for x in t):
            raise _bad("tokens", f"token ids must be in [0, {len(tok)})")
    except ApiError as e:
        return e.response()
    return {"prompt": await preprocess(tok.decode, t, skip_special_tokens=False)}


# ---- GET /metrics: Prometheus text. vLLM's names under an "inferd:" prefix (docs/API-COMPAT.md): request and token
# counters and latency histograms from this front end, gauges (running / waiting requests, KV usage, preemptions)
# from the engine's stats at scrape time.
class _Metrics:
    TTFT = (0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0,
            80.0, 160.0, 640.0, 2560.0)
    E2E = (0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0, 40.0, 50.0, 60.0, 120.0, 240.0, 480.0,
           960.0, 1920.0, 7680.0)

    def __init__(self):
        self.prompt = self.gen = self.cached = 0
        self.finished = collections.Counter()
        self.ttft = [0] * (len(self.TTFT) + 1) + [0.0]  # bucket counts (last: +Inf), then the sum
        self.e2e = [0] * (len(self.E2E) + 1) + [0.0]

    @staticmethod
    def _obs(h, bounds, v):
        h[next((i for i, b in enumerate(bounds) if v <= b), len(bounds))] += 1
        h[-1] += v

    def done(self, ev, t_sub, first):
        """One finished engine request (a choice): its done event, submit time and first-token time."""
        now = time.monotonic()
        self.prompt += ev.get("p", 0)
        self.gen += ev.get("c", 0)
        self.cached += ev.get("cached", 0)
        self.finished[str(ev.get("done"))[:16]] += 1
        if first is not None:
            self._obs(self.ttft, self.TTFT, first - t_sub)
        self._obs(self.e2e, self.E2E, now - t_sub)

    def text(self, st):
        lab = f'model_name="{args.name}"'
        o = []

        def metric(name, typ, help_, rows):
            o.append(f"# HELP inferd:{name} {help_}")
            o.append(f"# TYPE inferd:{name} {typ}")
            o.extend(rows)

        def hist(name, help_, h, bounds):
            rows, acc = [], 0
            for i, b in enumerate(bounds):
                acc += h[i]
                rows.append(f'inferd:{name}_bucket{{{lab},le="{b}"}} {acc}')
            acc += h[len(bounds)]
            rows += [f'inferd:{name}_bucket{{{lab},le="+Inf"}} {acc}', f"inferd:{name}_sum{{{lab}}} {h[-1]:.6f}",
                     f"inferd:{name}_count{{{lab}}} {acc}"]
            metric(name, "histogram", help_, rows)
        blocks = st.get("kv_blocks") or 0
        metric("num_requests_running", "gauge", "Sequences the engine is running (prefill or decode).",
               [f"inferd:num_requests_running{{{lab}}} {st.get('running', 0)}"])
        metric("num_requests_waiting", "gauge", "Sequences waiting for admission.",
               [f"inferd:num_requests_waiting{{{lab}}} {st.get('waiting', 0)}"])
        metric("kv_cache_usage_perc", "gauge", "Fraction of KV blocks held by running sequences (1 = full).",
               [f"inferd:kv_cache_usage_perc{{{lab}}} {(st.get('kv_running', 0) / blocks) if blocks else 0:.6f}"])
        metric("kv_cache_cached_perc", "gauge", "Fraction of KV blocks holding cached prefixes only (reclaimable).",
               [f"inferd:kv_cache_cached_perc{{{lab}}} {(st.get('kv_cached_only', 0) / blocks) if blocks else 0:.6f}"])
        metric("num_preemptions", "counter", "Sequences preempted when the KV pool ran dry.",
               [f"inferd:num_preemptions_total{{{lab}}} {st.get('preempted', 0)}"])
        metric("prompt_tokens", "counter", "Prompt tokens of finished requests.",
               [f"inferd:prompt_tokens_total{{{lab}}} {self.prompt}"])
        metric("generation_tokens", "counter", "Generated tokens of finished requests.",
               [f"inferd:generation_tokens_total{{{lab}}} {self.gen}"])
        metric("prefix_cache_queries", "counter", "Prompt tokens looked up in the prefix cache.",
               [f"inferd:prefix_cache_queries_total{{{lab}}} {self.prompt}"])
        metric("prefix_cache_hits", "counter", "Prompt tokens served from the prefix cache.",
               [f"inferd:prefix_cache_hits_total{{{lab}}} {self.cached}"])
        metric("request_success", "counter", "Finished requests by finish reason (engine terms).",
               [f'inferd:request_success_total{{{lab},finished_reason="{k}"}} {v}'
                for k, v in sorted(self.finished.items())] or [f'inferd:request_success_total{{{lab},finished_reason="stop"}} 0'])
        ek = st.get("elastic")
        if ek:  # elastic KV (ELASTIC_KV, issue #24): this engine's lease and the shared budget
            gib = 1 << 30
            sh = ek.get("shared") or {}
            for name, help_, v in (
                    ("kv_budget_bytes", "The KV budget the engines on this Mac share.", sh.get("kv_budget_gib", ek.get("max_gib", 0))),
                    ("kv_min_bytes", "KV memory this engine always keeps.", ek.get("min_gib", 0)),
                    ("kv_committed_bytes", "KV memory this engine holds (mapped extents).", ek.get("committed_gib", 0)),
                    ("kv_active_bytes", "KV memory of running sequences.", ek.get("active_gib", 0)),
                    ("kv_cached_bytes", "KV memory of cached prefixes only (evictable).", ek.get("cached_gib", 0)),
                    ("kv_reclaimable_bytes", "Committed KV memory that is free or cold (could be given back).",
                     ek.get("free_gib", 0) + ek.get("cold_gib", 0)),
                    ("kv_wanted_bytes", "KV memory this engine asked the other engines for and has not got.", ek.get("want_gib", 0))):
                metric(name, "gauge", help_, [f"inferd:{name}{{{lab}}} {int(v * gib)}"])
            metric("kv_grow", "counter", "Extents this engine added from the shared budget.",
                   [f"inferd:kv_grow_total{{{lab}}} {ek.get('extents_grown', 0)}"])
            metric("kv_reclaim", "counter", "Extents this engine gave back, by reason.",
                   [f'inferd:kv_reclaim_total{{{lab},reason="empty"}} {ek.get("extents_released", 0) - ek.get("extents_released_cold", 0)}',
                    f'inferd:kv_reclaim_total{{{lab},reason="cold"}} {ek.get("extents_released_cold", 0)}'])
            metric("kv_grow_denied", "counter", "Grows the shared budget refused.",
                   [f"inferd:kv_grow_denied_total{{{lab}}} {ek.get('grows_denied', 0)}"])
            metric("prefix_recomputed_tokens", "counter", "Prompt tokens of finished requests not served from the prefix cache.",
                   [f"inferd:prefix_recomputed_tokens_total{{{lab}}} {self.prompt - self.cached}"])
        hist("time_to_first_token_seconds", "Time from submit to the first generated token.", self.ttft, self.TTFT)
        hist("e2e_request_latency_seconds", "Time from submit to the last event.", self.e2e, self.E2E)
        return "\n".join(o) + "\n"


METRICS = _Metrics()


@app.get("/metrics")
async def metrics():
    try:
        st = await asyncio.wait_for(_stats(), 5) if engine.alive else {}
    except Exception:
        st = {}
    return PlainTextResponse(METRICS.text(st), media_type="text/plain; version=0.0.4")


# ---- GET /v1/memory (elastic KV, issue #24): this engine's KV memory (limits, holdings, the reasons for its last waits
# and reclaims) and the shared ledger as it last read it (every engine's min / max / committed / active / cached GiB).
@app.get("/v1/memory")
async def memory():
    try:
        st = await asyncio.wait_for(_stats(), 5) if engine.alive else {}
    except Exception:
        st = {}
    blocks, mib = st.get("kv_blocks", 0), st.get("block_mib", 0)
    out = {"object": "memory", "model": args.name, "elastic": st.get("elastic") is not None,
           "kv": {"blocks": blocks, "free_blocks": st.get("kv_free"), "running_blocks": st.get("kv_running"),
                  "cached_only_blocks": st.get("kv_cached_only"), "pinned_blocks": st.get("kv_pinned"), "block_mib": mib,
                  "waiting": st.get("waiting"), "running": st.get("running"), "preempted": st.get("preempted")}}
    if st.get("elastic") is not None:
        out["lease"] = st["elastic"]
    return out


# SSE keep-alive (issue #12): a comment line (": keep-alive", ignored by SSE clients) after this many seconds without an
# event, so a client's body/idle timeout does not fire while the engine queues, prefills or buffers a non-string tool
# argument. 0 turns it off.
SSE_KEEPALIVE = _env_num("INFERD_SSE_KEEPALIVE", 15.0, 0, 3600, float)


async def with_keepalive(agen, every):
    """Items of agen, with None yielded after every `every` seconds of silence."""
    if not every:
        async for x in agen:
            yield x
        return
    nxt = None
    try:
        while True:
            if nxt is None:
                nxt = asyncio.ensure_future(agen.__anext__())
            done, _ = await asyncio.wait({nxt}, timeout=every)
            if not done:
                yield None
                continue
            t, nxt = nxt, None
            try:
                v = t.result()
            except StopAsyncIteration:
                return
            yield v
    finally:
        if nxt is not None:  # the client went away while waiting: stop the producer (its finally ends the request)
            nxt.cancel()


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


def _tok_str(t):
    return tok.decode([t], skip_special_tokens=False)


def logprobs_chat(lps, as_ids=False):
    """Engine logprobs [(token, logprob, [id, logprob, ...])] -> OpenAI chat choices[].logprobs. as_ids: vLLM's
    return_tokens_as_token_ids (each token string is "token_id:<id>")."""
    def ent(t, lp):
        s = f"token_id:{t}" if as_ids else _tok_str(t)
        return {"token": s, "logprob": lp, "bytes": list(s.encode("utf-8", "replace"))}
    return {"content": [dict(ent(t, lp), top_logprobs=[ent(top[k], top[k + 1]) for k in range(0, len(top), 2)])
                        for t, lp, top in lps]}


def logprobs_text(lps, offset, as_ids=False):
    """-> OpenAI completions choices[].logprobs (tokens, token_logprobs, top_logprobs, text_offset) from `offset`.
    as_ids: token strings are "token_id:<id>" (text_offset still counts the decoded text)."""
    out = {"tokens": [], "token_logprobs": [], "top_logprobs": [], "text_offset": []}
    name = (lambda t: f"token_id:{t}") if as_ids else _tok_str
    for t, lp, top in lps:
        s = name(t)
        out["tokens"].append(s)
        out["token_logprobs"].append(lp)
        d = {name(top[k]): top[k + 1] for k in range(0, len(top), 2)}
        d.setdefault(s, lp)  # the sampled token is always listed (vLLM)
        out["top_logprobs"].append(d)
        out["text_offset"].append(offset)
        offset += len(_tok_str(t))
    return out


def _last_content(messages):
    c = messages[-1].get("content") if messages else None
    if isinstance(c, list):
        return "".join(p.get("text") or "" for p in c if isinstance(p, dict) and p.get("type") == "text")
    return c or ""


async def complete(body, prompts=None):
    """A chat completion for a validated request body (check_chat; prompts None), or a text completion
    (/v1/completions: prompts = [{"tokens", "text"}], body checked by check_completion) -> JSONResponse or
    StreamingResponse. n choices per prompt run as separate engine requests on the same prompt (the prefix cache
    shares it); choice i of prompt p has index p * n + i."""
    chat = prompts is None
    try:
        if chat:
            body, ctx_tokens = await apply_context(body)  # "inferd": {"context", "effort"} (agent contexts)
            prompt, thinking = await preprocess(render, body)  # bounded: INFERD_MAX_PREPROCESS
            prompts = [prompt]
            if (tr := _trace.get()) is not None:
                tr.mark("prepared")
        else:
            ctx_tokens, thinking = None, False
    except ApiError as e:
        return e.response()
    except (ValueError, TemplateError, TypeError, KeyError) as e:  # the chat template rejects the messages / effort
        return _bad_request(e)
    mk_prefix = body.get("_mongrel_kv")
    trunc = body.get("truncate_prompt_tokens")  # vLLM: keep the last k prompt tokens (-1: the model's limit)
    for prompt in prompts:
        if trunc is not None:
            keep = (args.max_model_len or LIM.prompt_tokens) if trunc == -1 else trunc
            if len(prompt["tokens"]) > keep:
                if "embeds" in prompt or ctx_tokens is not None:
                    return ApiError(400, "truncate_prompt_tokens: a prompt with images or a saved context cannot be "
                                    "cut", "invalid_value", param="truncate_prompt_tokens").response()
                prompt["tokens"] = prompt["tokens"][-keep:]
                prompt.pop("snap_at", None)
                if "text" in prompt:
                    prompt["text"] = tok.decode(prompt["tokens"], skip_special_tokens=False)
        n_prompt = len(prompt.get("tokens", [])) + (mk_prefix.end_pos if mk_prefix is not None else 0)
        if n_prompt > LIM.prompt_tokens:
            return ApiError(400, f"prompt is {n_prompt} tokens; the limit is {LIM.prompt_tokens} "
                            "(INFERD_MAX_PROMPT_TOKENS)", "context_length_exceeded").response()
    if ctx_tokens is not None and prompts[0].get("tokens", [])[:len(ctx_tokens)] != ctx_tokens:
        return ApiError(400, "the rendered request does not extend the context token for token (chat template)",
                        "context_prefix_mismatch").response()
    stops = parse_stop(body.get("stop"))  # validated by check_chat
    keep_stop = bool(body.get("include_stop_str_in_output"))
    as_ids = body.get("return_tokens_as_token_ids") is True  # vLLM: logprobs token strings as "token_id:<id>"
    want_ids = body.get("return_token_ids") is True  # vLLM >= 0.10.2: prompt_token_ids + each choice's token_ids
    # skip_special_tokens: true (explicitly; absent keeps inferd's behaviour, which is vLLM's output whenever the model
    # emits no special token outside the stop ids): special tokens are left out of the text (not of the token counts,
    # logprobs or stop handling). The reasoning and tool-call markers are never left out: the text is parsed on them.
    skip = _text_skip(body)
    min_tokens = int(body.get("min_tokens") or 0)  # stop ids are masked and stop strings ignored until then
    user_stop_ids = [int(t) for t in body.get("stop_token_ids") or []]
    if not engine.alive:
        return ApiError(503, "engine disconnected", retry_after=LIM.retry_after).response()

    def given(*keys, default):  # the first field present and not null; 0 is a value, never "absent"
        return next((body[k] for k in keys if body.get(k) is not None), default)
    preset = qwen4_preset(body)
    if "presence_penalty" in preset and body.get("presence_penalty") is None:
        body = {**body, "presence_penalty": preset["presence_penalty"]}
    top_k = int(given("top_k", default=preset.get("top_k", DEFAULT_TOP_K)))
    stop_ids = sorted(set(([] if body.get("ignore_eos") else STOP) + user_stop_ids))  # ignore_eos: vLLM's field
    gen = {"max_tokens": int(given("max_tokens", "max_completion_tokens", default=4096 if chat else 16)),
           "temperature": float(given("temperature", default=preset.get("temperature", 0.7))), "top_p": float(given("top_p", default=preset.get("top_p", DEFAULT_TOP_P))),
           "top_k": max(0, top_k), "stop": stop_ids}
    if body.get("seed") is not None:
        gen["seed"] = int(body["seed"])
    # vLLM's logits processing (src/core/scheduler.h Request: host sampler, never speculated; only fields that change
    # anything are sent, so a request at the defaults keeps the speculative path).
    for k, neutral in (("presence_penalty", 0), ("frequency_penalty", 0), ("repetition_penalty", 1), ("min_p", 0)):
        if body.get(k) is not None and float(body[k]) != neutral:
            gen[k] = float(body[k])
    if min_tokens and stop_ids:
        gen["min_tokens"] = min_tokens
    if body.get("logit_bias"):
        gen["logit_bias"] = [[int(k), float(v)] for k, v in body["logit_bias"].items()]
    if body.get("allowed_token_ids"):
        gen["allowed_token_ids"] = sorted(set(int(t) for t in body["allowed_token_ids"]))
    if body.get("bad_words"):
        try:
            bw = bad_words_ids(body["bad_words"])
        except ApiError as e:
            return e.response()
        if bw:
            gen["bad_words"] = bw
    n_lp = (int(body.get("top_logprobs") or 0) if body.get("logprobs") else None) if chat else body.get("logprobs")
    if n_lp is not None:
        gen["logprobs"] = int(n_lp)
    # Sampling contract (Codex review 2026-11-04, R03; src/core/sampling.h): top_k 0 / -1 is no limit, over the whole
    # vocabulary, on every path. The speculative sampler sees 64 candidates per row: exact for top_k 1..64 and, with
    # top_k off, for top_p < 1 (a row whose nucleus does not fit is sampled by the engine's host sampler: "spec_host").
    # top_k above 64, or off with top_p 1, decodes one token per step unless the request opts into truncation to the
    # 64 candidates ("inferd": {"spec_sampling": "truncate"}). The effective settings come back in
    # "inferd": {"sampling": ...}.
    if ({**body, **(body.get("inferd") or {})}).get("spec_sampling") == "truncate":
        gen["spec_truncate"] = 1

    def sampling_info(ev):
        t, k, p = gen["temperature"], gen["top_k"], gen["top_p"]
        info = {"temperature": t, "top_p": p, "top_k": k or None}  # None: no limit
        proc = [f for f in ("min_p", "presence_penalty", "frequency_penalty", "repetition_penalty", "logit_bias",
                            "min_tokens", "allowed_token_ids", "bad_words", "think_budget") if f in gen]
        if proc:  # logits processing: host sampler, one token per step, never speculated (src/core/logits_proc.h)
            info["processing"] = proc
        if "spec" in ev:
            info["speculative"] = bool(ev["spec"])
            if ev["spec"] and t > 0 and (k > SPEC_CANDIDATES or (k == 0 and p >= 1)):
                info["speculative_top_k"] = SPEC_CANDIDATES  # the opt-in truncation applied on speculative steps
            if ev.get("spec_host"):
                info["host_sampled_rows"] = ev["spec_host"]  # nucleus beyond the GPU's candidates: sampled exactly
        return info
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
    # Fail closed if any chat template or profile still opened thinking mode for MongrelKV.
    if mk_prefix is not None and (thinking or any(p.pop("_thinks", None) for p in prompts)):
        return ApiError(
            400,
            "rendered chat template opened thinking mode, which cannot be combined with MongrelKV injection",
            "invalid_mongrel_kv_request",
            param="mongrel_kv_page",
        ).response()
    if mk_prefix is not None:
        for p in prompts:
            p.pop("snap_at", None)
        gen.update(mk_prefix.to_engine_fields())
    session = None if mk_prefix is not None else policy.get("session")  # validated: 1..128 characters, never truncated
    keeps = not thinking or (GEN_SNAP_THINK and (body.get("chat_template_kwargs") or {}).get("preserve_thinking") is not False)
    if GEN_SNAP and keeps and not no_cache:  # the next turn re-renders this answer token for token: snapshot while decoding
        gen["gen_snap"] = 1
        if TAIL_TRIM:
            gen["tail_trim"] = 1
    for k in ("max_context", "priority"):
        if policy.get(k) is not None:
            gen[k] = int(policy[k])
    if "priority" in gen:
        gen["priority"] = max(-10, min(10, gen["priority"]))  # a bounded scale; the engine clamps too
    tb = None  # thinking budget (TB_BRIDGE): {"budget", "cut_at", "end"} when it applies to this request
    tb_end = prompts[0].pop("_think_end", None) if chat else None
    tbn = thinking_budget_of(policy.get("thinking_budget")) if chat else 0
    if tbn and tb_end:
        end_id = tok.convert_tokens_to_ids(tb_end)
        force_ids = list(tok.encode(TB_BRIDGE, add_special_tokens=False)) + [end_id]
        n_p = len(prompts[0].get("tokens", []))
        room = min([gen["max_tokens"]] + [c - n_p for c in (gen.get("max_context"), args.max_model_len) if c])
        at = tbn if tbn > 0 else room + tbn  # the first forced output token
        at = max(0, min(at, room - len(force_ids) - TB_ANSWER_MIN))
        if at < room:
            gen["think_budget"] = {"at": at, "end": end_id, "force": force_ids}
            tb = {"budget": tbn, "cut_at": at, "end": end_id}
    for prompt in prompts:
        n_prompt = len(prompt.get("tokens", [])) + (mk_prefix.end_pos if mk_prefix is not None else 0)
        if gen.get("max_context") and n_prompt >= gen["max_context"]:
            return JSONResponse({"error": {"message": f"prompt is {n_prompt} tokens, max_context is "
                                           f"{gen['max_context']}", "type": "invalid_request_error",
                                           "code": "context_length_exceeded"}}, status_code=400)
        if mk_prefix is not None and args.max_model_len and n_prompt >= args.max_model_len:
            return JSONResponse({"error": {"message": f"prompt is {n_prompt} tokens, max_model_len is "
                                           f"{args.max_model_len}", "type": "invalid_request_error",
                                           "code": "context_length_exceeded"}}, status_code=400)
    n = int(body.get("n") or 1)
    gens = []  # one engine request per choice
    for p in prompts:
        for k in range(n):
            g = {**{f: v for f, v in p.items() if f != "text"}, **gen}
            if k and "seed" in g:
                g["seed"] = choice_seed(g["seed"], k)  # distinct, reproducible samples per choice
            if session is not None and not gens:
                g["session"] = session  # the agent's turn: its first choice
            gens.append(g)
    if session is not None:
        session_begin(session)
    rids, qs, t_sub = [], [], time.monotonic()
    try:
        for g in gens:
            rid = next(ids)
            qs.append(await engine.submit(rid, g))
            rids.append(rid)
    except BaseException as e:
        for rid in rids:
            engine.release(rid)
            engine.background(engine.cancel_quiet(rid))
        if session is not None:
            session_end(session)
        if isinstance(e, (ConnectionError, OSError, RuntimeError, AttributeError)):
            return ApiError(503, "engine disconnected", retry_after=LIM.retry_after).response()
        raise
    left = [len(rids)]

    def ender(rid):
        over = False

        def end_request(ended):
            """Once per choice, whichever path ends it: unregister, cancel unfinished engine work; the session closes
            with the last choice."""
            nonlocal over
            if over:
                return
            over = True
            engine.release(rid)
            left[0] -= 1
            if session is not None and left[0] == 0:
                session_end(session)
            if not ended:
                engine.background(engine.cancel_quiet(rid))
        return end_request
    ends = [ender(r) for r in rids]

    def end_all(ended):
        for e in ends:
            e(ended)
    base_id = body.get("request_id") or body.get("_xrid") or uuid.uuid4().hex[:24]
    cid = f"{'chatcmpl' if chat else 'cmpl'}-{base_id}"
    created, model = int(time.time()), body.get("model") or args.name
    obj = "chat.completion" if chat else "text_completion"

    def split(state, piece):
        """Route text to reasoning_content until the real </think> (ThinkScan: not one quoted as code), then to
        content."""
        if globals().get("PROFILE"):
            return PROFILE.split(state, piece)
        if not state["reasoning"]:
            if state.get("lstrip"):  # the newlines after </think> may arrive as their own token: strip them too
                piece = piece.lstrip("\n")
                state["lstrip"] = not piece
            return None, piece or None
        sc = state.get("scan") or state.setdefault("scan", ThinkScan(THINK_END))
        buf = state["buf"] + piece
        j, used = sc.find(buf)
        if j >= 0:
            c = buf[j + len(THINK_END):].lstrip("\n")
            state["reasoning"], state["buf"], state["lstrip"] = False, "", not c
            return buf[:j], c
        state["buf"] = buf[used:]  # a partial </think> may be straddling pieces
        return buf[:used], None

    def usage(evs):
        """Usage over choices: each prompt counted once (its first choice), completions summed."""
        firsts = evs[::n]
        p, c = sum(e["p"] for e in firsts), sum(e["c"] for e in evs)
        u = {"prompt_tokens": p, "completion_tokens": c, "total_tokens": p + c,
             "prompt_tokens_details": {"cached_tokens": sum(e["cached"] for e in firsts)}}
        if tb:  # thinking budget: the reasoning tokens (the end-of-thinking token included) of every choice
            u["completion_tokens_details"] = {"reasoning_tokens": sum((e.get("_tb") or {}).get("reasoning_tokens", 0)
                                                                      for e in evs)}
        return u

    def tb_report(n_out, end_at):
        """A choice's thinking budget outcome: n_out tokens generated, the first end-of-thinking token at end_at."""
        fired = n_out > tb["cut_at"] and (end_at is None or end_at >= tb["cut_at"])
        return {"budget": tb["budget"], "cut_at": tb["cut_at"], "fired": fired,
                "reasoning_tokens": end_at + 1 if end_at is not None else n_out}

    finish_map = {"stop": "stop", "length": "length"}
    tc = v_tool_choice(body) if chat else None
    tools = body.get("tools") if chat and tc != "none" else None  # tool_choice none: tool markup stays text
    force = body.get("_force") if chat else None
    own_force = force if hasattr(globals().get("PROFILE"), "force") else None  # the profile's split turns it into tool markup, as the reply
    one_call = body.get("parallel_tool_calls") is False

    # tool_choice naming a function: that call, once (vLLM); parallel_tool_calls false: one (ToolStream filters)
    echo = (_last_content(body["messages"]) if chat and body["messages"][-1].get("role") == "assistant" else "") \
        if body.get("echo") else ""

    def stop_reason(ev, matched):
        if matched is not None:
            return matched
        t = ev.get("stop_tok")
        return t if t is not None and t in user_stop_ids else None

    tool_only = tc if tc not in (None, "none", "required") else None

    def tool_deltas(evs):
        """ToolStream events -> stream deltas: content first, then one tool_calls delta (a call's head and its
        argument pieces coalesced per index)."""
        out, content, entries = [], "".join(e[1] for e in evs if e[0] == "content"), {}
        if content:
            out.append({"content": content})
        for e in evs:
            if e[0] == "call":
                entries[e[1]] = {"index": e[1], "id": e[2], "type": "function",
                                 "function": {"name": e[3], "arguments": ""}}
            elif e[0] == "args":
                ent = entries.setdefault(e[1], {"index": e[1], "function": {"arguments": ""}})
                ent["function"]["arguments"] += e[2]
        if entries:
            out.append({"tool_calls": [entries[k] for k in sorted(entries)]})
        return out

    if body.get("stream"):
        so = body.get("stream_options") or {}

        async def choice_stream(i):
            """One choice's stream items: ("chunk", choice object, extra members), then ("end", ev) or ("error", msg)."""
            q, rid, prompt = qs[i], rids[i], prompts[i // n]
            n_p = len(prompt.get("tokens", []))
            dt, state = Detok(skip), {"reasoning": thinking, "buf": ""}
            ts = ToolStream(tools, tool_only, one_call, TOOL_DIALECT) if tools else None
            sm, used, lps, off, first = (StopMatcher(stops, keep_stop) if stops else None), 0, [], 0, None
            tids = []  # return_token_ids: generated ids not yet attached to a chunk

            def piece(delta, finish=None, **extra):
                nonlocal off
                c = {"index": i}
                if chat:
                    if "reasoning_content" in delta:
                        delta = {**delta, "reasoning": delta["reasoning_content"]}  # vLLM's newer name
                    c["delta"] = delta
                else:
                    c["text"] = delta.get("content", "")
                if lps and (delta or finish):
                    c["logprobs"] = logprobs_chat(lps, as_ids) if chat else logprobs_text(lps, off, as_ids)
                    off += sum(len(_tok_str(t)) for t, _, _ in lps) if not chat else 0
                    lps.clear()
                else:
                    c["logprobs"] = None
                if want_ids and (tids or finish is not None) and (delta or finish):
                    c["token_ids"] = tids[:]
                    tids.clear()
                c["finish_reason"] = finish
                if finish is not None or not chat:
                    c["stop_reason"] = extra.pop("stop_reason", None)
                if so.get("continuous_usage_stats"):
                    extra["usage"] = {"prompt_tokens": n_p, "completion_tokens": used, "total_tokens": n_p + used}
                return ("chunk", c, extra)
            ev = None
            try:
                if chat:
                    yield piece({"role": "assistant", "content": ""},
                                **({"prompt_token_ids": prompt.get("tokens", [])} if want_ids else {}))
                if ts is not None and force:  # tool_choice required / named: the reply opens inside the call
                    for d in tool_deltas(ts.feed((split(state, force)[1] or "") if own_force else force)):
                        yield piece(d)
                if echo or (not chat and body.get("echo")):
                    text0 = echo if chat else prompt.get("text") or ""
                    off = len(text0)
                    if text0:
                        yield piece({"content": text0})
                tb_n, tb_at = 0, None  # thinking budget: tokens seen, the first end-of-thinking token's index
                while True:
                    ev = await next_event(q, rid)
                    if "t" in ev:
                        used += len(ev["t"])
                        first = first or time.monotonic()
                        if tb:
                            if tb_at is None and tb["end"] in ev["t"]:
                                tb_at = tb_n + ev["t"].index(tb["end"])
                            tb_n += len(ev["t"])
                        if want_ids:
                            tids.extend(ev["t"])
                        if "lp" in ev:
                            lps.append((ev["t"][0], ev["lp"][0], ev["lp"][1]))
                        r, c = split(state, "".join(dt.add(t) for t in ev["t"]))
                        hit = False
                        if c and sm and used >= min_tokens:
                            c, hit = sm.feed(c)
                        delta, more = {}, []
                        if r:
                            delta["reasoning_content"] = r
                        if c and ts is not None:
                            more, c = tool_deltas(ts.feed(c)), None
                            if more and "content" in more[0]:
                                delta["content"] = more.pop(0)["content"]
                        if c:
                            delta["content"] = c
                        if delta:
                            yield piece(delta)
                        for d in more:  # tool-call heads and argument pieces, as they are generated (issue #12)
                            yield piece(d)
                        if not hit:
                            continue
                        await engine.cancel_quiet(rid)  # a stop string: end the engine's work, finish as "stop"
                        ev = dict(await _drain_done(q), done="stop", c=used)
                    elif str(ev["done"]).startswith("error") or ev["done"] == "cancelled":
                        yield ("error", _gpu_oom_message(ev["done"]) if _gpu_oom(ev["done"]) else ev["done"])  # an engine failure is an error event, never a normal finish
                        return
                    # The engine's "c" is vLLM's completion_tokens (len(output.token_ids)): the EOS / stop_token_ids token
                    # that ended the reply counts though no token event carried it (its text is never shown), so the
                    # finishing chunks' continuous usage ends on the same number as the final usage, as vLLM's does.
                    used = ev.get("c", used)
                    finish = finish_map.get(ev["done"], ev["done"])
                    if not (sm and sm.done):  # flush held text: a partial UTF-8 tail and the </think> look-behind
                        r, c = drain_split(split, state, dt.flush())
                        if c and sm and used >= min_tokens:
                            c, hit = sm.feed(c)
                            finish = "stop" if hit else finish
                        more = []
                        if c and ts is not None:
                            more, c = tool_deltas(ts.feed(c)), None
                        if r:
                            yield piece({"reasoning_content": r})
                        if c:
                            yield piece({"content": c})
                        for d in more:
                            yield piece(d)
                    if sm and not sm.done and (tail := sm.flush()):  # text held back as a possible stop prefix
                        for d in (tool_deltas(ts.feed(tail)) if ts is not None else [{"content": tail}]):
                            yield piece(d)
                    diag = {}
                    if ts is not None:
                        for d in tool_deltas(ts.finish()):
                            yield piece(d)
                        if ts.calls:
                            finish = "tool_calls" if finish == "stop" else finish
                        if ts.incomplete:  # cut off inside a call: its arguments never close (issue #12)
                            diag["incomplete_tool_call"] = dict(ts.incomplete, finish_reason=finish)
                    if tb:
                        ev = dict(ev, _tb=tb_report(tb_n, tb_at))
                        diag["thinking_budget"] = {k: v for k, v in ev["_tb"].items()}
                    yield piece({}, finish, inferd={"sampling": sampling_info(ev), **diag},
                                stop_reason=stop_reason(ev, sm.hit if sm and sm.done else None))
                    METRICS.done(ev, t_sub, first)
                    yield ("end", ev)
                    return
            finally:
                ends[i](ev is not None and "t" not in ev and not ev.get("_local"))

        async def events():
            def line(choices, **extra):
                return "data: " + json.dumps({"id": cid, "object": obj + ".chunk" if chat else obj, "created": created,
                                              "model": model, "choices": choices, **extra}) + "\n\n"
            done_evs = [None] * len(qs)
            if len(qs) == 1:
                items = choice_stream(0)
                tasks = []
            else:  # n > 1 or several prompts: the choices' items interleave as they arrive
                outq = asyncio.Queue()

                async def run(i):
                    try:
                        async for it in choice_stream(i):
                            outq.put_nowait((i, it))
                    except asyncio.CancelledError:
                        raise
                    except Exception as e:  # never leave the merger waiting
                        outq.put_nowait((i, ("error", f"error: {type(e).__name__}")))
                    finally:
                        outq.put_nowait((i, None))
                tasks = [asyncio.ensure_future(run(i)) for i in range(len(qs))]

                async def merged():
                    running = len(tasks)
                    while running:
                        i, it = await outq.get()
                        if it is None:
                            running -= 1
                            continue
                        yield it if it[0] != "end" else ("end", it[1], i)
                items = merged()
            try:
                async for it in with_keepalive(items, SSE_KEEPALIVE):
                    if it is None:
                        yield ": keep-alive\n\n"
                    elif it[0] == "chunk":
                        yield line([it[1]], **it[2])
                    elif it[0] == "error":
                        et, ec = _engine_err_kind(it[1])
                        yield "data: " + json.dumps({"error": {"message": it[1], "type": et, "code": ec}}) + "\n\n"
                        yield "data: [DONE]\n\n"
                        return
                    else:
                        done_evs[it[2] if len(it) > 2 else 0] = it[1]
                if so.get("include_usage"):
                    yield line([], usage=usage([e or {"p": 0, "c": 0, "cached": 0} for e in done_evs]))
                yield "data: [DONE]\n\n"
            finally:
                for t in tasks:
                    t.cancel()
                end_all(False)
        resp = _Stream(events(), end_all)
        return resp

    # Stop strings: watch the answer text as it arrives (the same detokenizer and reasoning split as the stream) and
    # cancel at the first match; n_used = the tokens up to the one that completed it.
    async def choice_full(i):
        q, rid = qs[i], rids[i]
        out, lps, first = [], [], None
        sm, sdt, sst, n_used = (StopMatcher(stops) if stops else None), Detok(skip), {"reasoning": thinking, "buf": ""}, None
        ended = False
        try:
            while True:
                ev = await next_event(q, rid)
                if "t" in ev:
                    out += ev["t"]
                    first = first or time.monotonic()
                    if "lp" in ev:
                        lps.append((ev["t"][0], ev["lp"][0], ev["lp"][1]))
                    if sm and n_used is None:
                        _, c = split(sst, "".join(sdt.add(t) for t in ev["t"]))
                        if c and len(out) >= min_tokens and sm.feed(c)[1]:
                            n_used = len(out)
                            await engine.cancel_quiet(rid)
                else:
                    ended = not ev.get("_local")  # a timeout or a disconnect: the engine has not ended it
                    if ended:
                        METRICS.done(dict(ev, done="stop", c=n_used) if n_used is not None else ev, t_sub, first)
                    break
        finally:  # the client went away (CancelledError, http.disconnect) or anything else: the engine work stops too
            ends[i](ended)
        return out, lps, n_used, ev

    recv = _client_receive.get()
    watch = engine.background(_watch_disconnect(recv, qs)) if recv is not None else None
    try:
        results = await asyncio.gather(*(choice_full(i) for i in range(len(qs))))
    finally:
        if watch is not None:
            watch.cancel()
        end_all(False)
    choices, evs = [], []
    for i, (out, lps, n_used, ev) in enumerate(results):
        if ev.get("_gone"):  # nobody is listening; 499 (nginx's "client closed request") for the logs
            return JSONResponse(_err("client disconnected", "invalid_request_error", "client_disconnected"),
                                status_code=499)
        if n_used is not None:  # ended by a stop string (the engine's own end, if it raced the cancel, is moot)
            out, ev = out[:n_used], dict(ev, done="stop", c=n_used)
        if str(ev["done"]).startswith("error"):
            if "overloaded" in ev["done"]:  # the engine's inbox is full (INFERD_INBOX_MIB): retryable, as the front end's own
                return ApiError(503, ev["done"], "server_overloaded", retry_after=LIM.retry_after).response()
            if _gpu_oom(ev["done"]):  # a GPU step ran out of memory (family E2): retryable, and say so
                return ApiError(503, _gpu_oom_message(ev["done"]), "gpu_out_of_memory",
                                retry_after=LIM.retry_after).response()
            code = 504 if ev.get("_timeout") else 503 if ("disconnected" in ev["done"] or "too slow" in ev["done"]) \
                else 400 if ("too long" in ev["done"] or "max_context" in ev["done"] or "json_schema" in ev["done"]
                             or "bad request" in ev["done"] or "not supported" in ev["done"]) else 500
            ec = _engine_err_kind(ev["done"])[1]
            return JSONResponse({"error": {"message": ev["done"], "type": "server_error" if code != 400 else
                                           "invalid_request_error", "code": ec if code == 400 else "engine_error"}},
                                status_code=code)
        if tb:
            ev = dict(ev, _tb=tb_report(len(out), out.index(tb["end"]) if tb["end"] in out else None))
        evs.append(ev)
        text = tok.decode([t for t in out if t not in skip] if skip else out, skip_special_tokens=False)
        reasoning = None
        if PROFILE:
            reasoning, text = PROFILE.final((own_force or "") + text)
        elif thinking and (sp := split_think(text, THINK_END)) is not None:
            reasoning, text = sp
            text = text.lstrip("\n")
        elif thinking:  # cut off inside the reasoning (max_tokens): it is all reasoning, as the stream reports it
            reasoning, text = text, ""
        matched = None
        if stops:
            start = 0
            if min_tokens:  # stop strings count only after min_tokens tokens: search past the text they make
                pre = tok.decode([t for t in out[:min_tokens] if t not in skip], skip_special_tokens=False)
                if thinking:
                    pre = sp[1].lstrip("\n") if (sp := split_think(pre, THINK_END)) is not None else ""
                start = min(len(pre), len(text))
            h = _first_stop(text[start:], stops)
            if h is not None:
                matched = h[1]
                text = text[:start + h[0]] + (h[1] if keep_stop else "")
        finish = finish_map.get(ev["done"], ev["done"])
        lp_obj = None
        if n_lp is not None:
            lps = lps[:len(out)]
            lp_obj = logprobs_chat(lps, as_ids) if chat else logprobs_text(lps, len(prompts[i // n].get("text") or "")
                                                                            if body.get("echo") else 0, as_ids)
        if not chat:
            if body.get("echo"):
                text = (prompts[i // n].get("text") or "") + text
            choices.append({"index": i, "text": text, "logprobs": lp_obj, "finish_reason": finish,
                            "stop_reason": stop_reason(ev, matched)})
            if want_ids:
                choices[-1].update(prompt_token_ids=prompts[i // n].get("tokens", []), token_ids=list(out))
            continue
        calls, diag = [], None
        if force and not own_force:
            text = force + text
        if tools:  # the stream's parser (ToolStream), so both paths return the same calls
            ts = ToolStream(tools, tool_only, one_call, TOOL_DIALECT)
            tevs = ts.feed(text) + ts.finish()  # (not `evs`: the engine's end events of every choice)
            content, calls = "".join(e[1] for e in tevs if e[0] == "content"), ts.calls
            text = (content.strip() or None) if (calls or ts.incomplete) else content
            if ts.incomplete:  # cut off inside a call: no tool_calls entry, never the markup as content (issue #12)
                diag = {"incomplete_tool_call": dict(ts.incomplete, finish_reason=finish_map.get(ev["done"], ev["done"]),
                                                     arguments=ts.partial)}
        if echo:
            text = echo + (text or "")
        msg = {"role": "assistant", "content": text}
        if calls:
            msg["tool_calls"] = calls
            finish = "tool_calls" if finish == "stop" else finish
        if reasoning is not None:
            msg["reasoning_content"] = msg["reasoning"] = reasoning
        choices.append({"index": i, "message": msg, "logprobs": lp_obj, "finish_reason": finish,
                        "stop_reason": stop_reason(ev, matched), **({"inferd": diag} if diag else {})})
        if want_ids:
            choices[-1]["token_ids"] = list(out)
    return JSONResponse({"id": cid, "object": obj, "created": created, "model": model, "system_fingerprint": None,
                         "choices": choices, "usage": usage(evs), "inferd": {"sampling": sampling_info(evs[0]),
                                                                    **({"thinking_budget": [e["_tb"] for e in evs]} if tb else {})},
                         **({"prompt_token_ids": prompts[0].get("tokens", [])} if want_ids and chat else {})})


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
    # strict: true -> constrained decoding in the engine (src/core/grammar.h), validated afterwards all the same (the grammar
    # loosens anyOf/oneOf, numeric bounds, uniqueItems...); "constrained" in the request overrides either way.
    # An engine without a grammar (PROFILE.no_grammar) is asked, checked and asked again, as for a schema that is not strict.
    constrained = spec is not None and bool(policy.get("constrained", spec["strict"] and not getattr(globals().get("PROFILE"), "no_grammar", False)))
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
        if out is not None and body["response_format"].get("_unquote"):  # guided_choice / guided_regex: the string
            out = json.loads(out)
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
    d["inferd"] = {**(d.get("inferd") or {}), "json_attempts": attempt, "json_seconds": round(time.time() - t0, 3), "json_constrained": constrained}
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
