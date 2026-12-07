"""OpenAI-compatible embeddings front end for emb_inferd (2026-11-26). Runs in the vLLM image (fastapi, transformers).

  python embed_serve.py --model <checkpoint dir> --socket <run dir>/emb.sock --port 8400 --name qwen3-embedding-4b

POST /v1/embeddings (also /embeddings), OpenAI's request plus vLLM's extras:
  input            str | [str] | [int] | [[int]]  (strings are tokenised here; token ids are passed through)
  model            accepted, echoed (one model per server)
  dimensions       1..hidden: Matryoshka truncation to the first d dims, renormalised (Qwen3 embedders: 32..hidden)
  encoding_format  "float" (default) | "base64" (little-endian float32, as OpenAI)
  user             accepted, ignored
  truncate_prompt_tokens  (vLLM) k > 0: keep the first k tokens; -1: truncate to the model's limit. Without it an input
                   longer than the limit is a 400, as in vLLM.
  normalize        (vLLM) default true. The engine always L2-normalises, so false is a 400 (explicit, not ignored)
  add_special_tokens (vLLM) default true: append <|endoftext|> (the token Qwen3-Embedding pools)
GET /v1/models (with max_model_len), /health, /version; POST /tokenize {"prompt"|"input": str} -> {"tokens", "count"}.
Instructions are the caller's: Qwen's query format is "Instruct: <task>\\nQuery:<query>"; documents go in as they are.
"""
import argparse
import asyncio
import base64
import itertools
import json
import os

import numpy as np
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from transformers import AutoTokenizer

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--socket", required=True)
ap.add_argument("--port", type=int, default=8400)
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--name", default="embedding")
ap.add_argument("--max-len", type=int, default=int(os.environ.get("MAX_LEN", 32768)))
args = ap.parse_args()

tok = AutoTokenizer.from_pretrained(args.model)
EOS = tok.convert_tokens_to_ids("<|endoftext|>")
cfg = json.load(open(os.path.join(args.model, "config.json")))
HIDDEN = cfg.get("text_config", cfg)["hidden_size"]
MAX_LEN = min(args.max_len, cfg.get("text_config", cfg).get("max_position_embeddings", args.max_len))
MAX_INPUTS = int(os.environ.get("EMB_MAX_INPUTS", 2048))
app = FastAPI()
ids = itertools.count(1)


class ApiError(Exception):
    def __init__(self, code, msg, param=None):
        super().__init__(msg)
        self.code, self.msg, self.param = code, msg, param

    def response(self):
        typ = "invalid_request_error" if self.code < 500 else "server_error"
        return JSONResponse({"error": {"message": self.msg, "type": typ, "param": self.param, "code": None}},
                            status_code=self.code)


class Engine:
    def __init__(self):
        self.waiting, self.writer, self.lock = {}, None, asyncio.Lock()

    async def connect(self):
        reader, self.writer = await asyncio.open_unix_connection(args.socket, limit=1 << 28)
        asyncio.create_task(self.read(reader))

    async def read(self, reader):
        while True:
            line = await reader.readline()
            if not line:
                for f in self.waiting.values():
                    if not f.done():
                        f.set_exception(RuntimeError("engine disconnected"))
                return
            m = json.loads(line)
            f = self.waiting.pop(m.get("id"), None)
            if f and not f.done():
                f.set_result(m)

    async def embed(self, seqs):
        i = next(ids)
        f = asyncio.get_running_loop().create_future()
        self.waiting[i] = f
        async with self.lock:
            self.writer.write((json.dumps({"op": "embed", "id": i, "inputs": seqs}, separators=(",", ":")) + "\n").encode())
            await self.writer.drain()
        return await f


engine = Engine()


@app.on_event("startup")
async def startup():
    await engine.connect()


@app.get("/health")
async def health():
    return {"ok": True}


@app.get("/version")
async def version():
    return {"engine": "inferd (emb_inferd)", "model": args.name}


@app.get("/v1/models")
async def models():
    return {"object": "list", "data": [{"id": args.name, "object": "model", "owned_by": "inferd",
                                        "max_model_len": MAX_LEN, "embedding_dim": HIDDEN}]}


def _int(v):
    return isinstance(v, int) and not isinstance(v, bool)


def tokenize(inp, trunc, special):
    """-> list of token id lists. trunc: None (error above MAX_LEN), or the number of tokens to keep."""
    if isinstance(inp, str):
        inp = [inp]
    if not isinstance(inp, list) or not inp:
        raise ApiError(400, "input must be a non-empty string, an array of strings, or token ids", "input")
    if all(_int(x) for x in inp):
        inp = [inp]
    if len(inp) > MAX_INPUTS:
        raise ApiError(400, f"at most {MAX_INPUTS} inputs per request (EMB_MAX_INPUTS)", "input")
    texts = [x for x in inp if isinstance(x, str)]
    if any(not x for x in texts):
        raise ApiError(400, "input strings must not be empty", "input")
    enc = iter(tok(texts, add_special_tokens=special)["input_ids"]) if texts else iter(())
    out = []
    for x in inp:
        if isinstance(x, str):
            t = next(enc)
        elif isinstance(x, list) and x and all(_int(v) and 0 <= v < len(tok) for v in x):
            t = list(x)
        else:
            raise ApiError(400, "each input must be a non-empty string or an array of token ids", "input")
        limit = MAX_LEN if trunc is None else trunc
        if len(t) > limit:
            if trunc is None:
                raise ApiError(400, f"an input is {len(t)} tokens; this model's maximum is {MAX_LEN} (set "
                                    "truncate_prompt_tokens to truncate)", "input")
            t = t[:limit - 1] + [EOS] if special and t[-1] == EOS else t[:limit]  # keep the pooled token
        out.append(t)
    return out


@app.post("/tokenize")
async def tokenize_route(req: Request):
    try:
        b = await req.json()
        text = b.get("prompt", b.get("input"))
        if not isinstance(text, str):
            raise ApiError(400, "prompt must be a string", "prompt")
        t = tok(text, add_special_tokens=b.get("add_special_tokens", True))["input_ids"]
        return {"tokens": t, "count": len(t), "max_model_len": MAX_LEN}
    except ApiError as e:
        return e.response()
    except Exception:
        return ApiError(400, "request body must be a JSON object").response()


async def embeddings(req: Request):
    try:
        try:
            b = await req.json()
        except Exception:
            raise ApiError(400, "request body is not valid JSON")
        if not isinstance(b, dict):
            raise ApiError(400, "request body must be a JSON object")
        if "messages" in b and "input" not in b:
            raise ApiError(400, "chat-style 'messages' are not supported for embeddings; send 'input'", "messages")
        trunc = b.get("truncate_prompt_tokens")
        if trunc is not None:
            if not _int(trunc) or (trunc < 1 and trunc != -1):
                raise ApiError(400, "truncate_prompt_tokens must be a positive integer or -1", "truncate_prompt_tokens")
            trunc = MAX_LEN if trunc == -1 else min(trunc, MAX_LEN)
        fmt = b.get("encoding_format", "float")
        if fmt not in ("float", "base64"):
            raise ApiError(400, "encoding_format must be 'float' or 'base64'", "encoding_format")
        dims = b.get("dimensions")
        if dims is not None and (not _int(dims) or not 1 <= dims <= HIDDEN):
            raise ApiError(400, f"dimensions must be an integer in [1, {HIDDEN}]", "dimensions")
        if b.get("normalize", True) is not True:
            raise ApiError(400, "normalize=false is not supported (embeddings are always L2-normalised)", "normalize")
        special = b.get("add_special_tokens", True)
        if not isinstance(special, bool):
            raise ApiError(400, "add_special_tokens must be true or false", "add_special_tokens")
        seqs = await asyncio.to_thread(tokenize, b.get("input"), trunc, special)
        try:
            r = await engine.embed(seqs)
        except RuntimeError as e:
            raise ApiError(503, str(e))
        if "error" in r:
            raise ApiError(500, r["error"])
        e = np.frombuffer(base64.b64decode(r["b64"]), dtype="<f4").reshape(r["n"], r["dim"])
        if dims is not None and dims < r["dim"]:
            e = e[:, :dims] / np.linalg.norm(e[:, :dims], axis=1, keepdims=True)
        if fmt == "base64":
            data = [{"object": "embedding", "index": i, "embedding": base64.b64encode(v.astype("<f4").tobytes()).decode()}
                    for i, v in enumerate(e)]
        else:
            data = [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(e.tolist())]
        return {"object": "list", "data": data, "model": b.get("model") or args.name,
                "usage": {"prompt_tokens": r["tokens"], "total_tokens": r["tokens"]}}
    except ApiError as e:
        return e.response()


app.post("/v1/embeddings")(embeddings)
app.post("/embeddings")(embeddings)

if __name__ == "__main__":
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
