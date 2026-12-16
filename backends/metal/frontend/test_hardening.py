# Front-end hardening (Codex review 2026-11-04: R03 sampling report, R05 Unicode and terminal events, R06 context
# admission, R07 disconnects, real sockets included; Codex review 2026-11-03: R02 budgets, R03 validation, R04 context lifecycle, R07 submit
# cancellation, R08 auth and socket checks, R12 host-side retention). Imports the real serve.py (a stub tokenizer and a
# temporary model directory stand in for the checkpoint) and drives it through its ASGI stack (Guard + FastAPI) with
# httpx, against a fake inferd that speaks the JSON-lines protocol into the real Engine.pump. No engine, no model.
#   python3 frontend/test_hardening.py      (needs fastapi, httpx, jinja2: the front end's environment)
import asyncio, json, os, random, socket, subprocess, sys, tempfile, time, types, unittest

HERE = os.path.dirname(os.path.abspath(__file__))


class StubTok:
    """Characters are tokens (id = code point); a ChatML-like template. Enough for render / render_context."""

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False, **kw):
        out = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in msgs)
        if kw.get("reasoning_effort"):
            out = f"<|im_start|>system\neffort {kw['reasoning_effort']}<|im_end|>\n" + out
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("" if kw.get("enable_thinking", True) else "<think>\n\n</think>\n\n")
        return out

    def encode(self, s, add_special_tokens=False):
        return [ord(c) for c in s]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(chr(i) for i in ids)

    def convert_tokens_to_ids(self, t):
        return 7

    def get_vocab(self):
        return {"<|im_end|>": 2}


def _import_serve():
    model = tempfile.mkdtemp(prefix="inferd-test-model-")
    json.dump({"eos_token_id": [2]}, open(os.path.join(model, "config.json"), "w"))
    tf = types.ModuleType("transformers")
    tf.AutoTokenizer = types.SimpleNamespace(from_pretrained=lambda path: StubTok())
    sys.modules["transformers"] = tf
    sys.modules["vision"] = types.SimpleNamespace(has_images=lambda msgs: False)  # no MLX here
    argv, sys.argv = sys.argv, ["serve.py", "--model", model, "--socket", "/nonexistent.sock"]
    os.environ.pop("INFERD_API_KEY", None)
    sys.path.insert(0, HERE)
    try:
        import serve
    finally:
        sys.argv = argv
    return serve


S = _import_serve()
import httpx  # noqa: E402


class FakeInferd:
    """The engine end of the socket: parses what Engine writes, answers through a real StreamReader into Engine.pump."""

    def __init__(self, eng):
        self.eng, self.reader = eng, asyncio.StreamReader()
        self.saved, self.cancelled, self.gens, self.ops = set(), [], [], []
        self.save_gate = None   # asyncio.Event: context saves wait for it
        self.gen_gate = None    # asyncio.Event: generations wait for it before emitting
        self.drain_gate = None  # asyncio.Event: Writer.drain blocks on it
        self.tokens = [ord(c) for c in "hello"]
        self.closing = False
        self.written_types = []

    # StreamWriter surface
    def write(self, data):
        self.written_types.append(type(data))
        for line in bytes(data).decode().splitlines():
            m = json.loads(line)
            self.ops.append(m)
            asyncio.get_running_loop().create_task(self.handle(m))

    async def drain(self):
        if self.drain_gate is not None:
            await self.drain_gate.wait()

    def is_closing(self):
        return self.closing

    def send(self, ev):
        self.reader.feed_data((json.dumps(ev) + "\n").encode())

    async def handle(self, m):
        op, rid = m["op"], m["id"]
        if op == "cancel":
            self.cancelled.append(rid)
        elif op == "gen" and "ctx" in m:
            if self.save_gate is not None:
                await self.save_gate.wait()
            if rid in self.cancelled:
                return self.send({"id": rid, "done": "cancelled", "p": 0, "c": 0, "cached": 0})
            self.saved.add(m["ctx"])
            self.send({"id": rid, "done": "stop", "p": len(m["tokens"]), "c": 0, "cached": 0,
                       "ctx": {"name": m["ctx"], "tokens": len(m["tokens"]), "cached": 0}})
        elif op == "gen":
            self.gens.append(m)
            if self.gen_gate is not None:
                await self.gen_gate.wait()
            if rid in self.cancelled:
                return self.send({"id": rid, "done": "cancelled", "p": 0, "c": 0, "cached": 0})
            for t in self.tokens[:m.get("max_tokens", 4096)]:
                self.send({"id": rid, "t": [t]})
            # "spec" as the engine reports it with a drafter loaded (src/core/sampling.h spec_exact, or the opt-in)
            k, temp, p = m.get("top_k", 0), m.get("temperature", 0), m.get("top_p", 1)
            spec = int(temp <= 0 or 1 <= k <= 64 or (k == 0 and p < 1) or bool(m.get("spec_truncate")))
            self.send({"id": rid, "done": "stop", "p": len(m.get("tokens", [])), "c": len(self.tokens), "cached": 0,
                       "spec": spec})
        elif op in ("ctx_drop", "ctx_offload"):
            ok = m["ctx"] in self.saved
            if op == "ctx_drop":
                self.saved.discard(m["ctx"])
            self.send({"id": rid, "done": "ok" if ok else "error: no such context", "stats": {}})
        elif op in ("session_drop", "session_offload", "stats"):
            self.send({"id": rid, "done": "ok", "stats": {"contexts": [{"name": n} for n in sorted(self.saved)]}})


def fresh():
    """A new Engine wired to a new FakeInferd; front-end state reset."""
    eng = S.Engine()
    fake = FakeInferd(eng)
    eng.writer = fake
    eng.alive = True
    S.engine = eng
    S.contexts.clear()
    S._ctx_locks.clear()
    S._sessions.clear()
    S._ctx_pending.clear()
    S._ctx_new.clear()
    S._prep_sem = None
    eng.background(eng.pump(fake.reader))
    return eng, fake


def client(app=None):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app or S.Guard(S.app)), base_url="http://t")


async def settle(n=20):
    for _ in range(n):
        await asyncio.sleep(0)
    await asyncio.sleep(0.01)


def run(coro):
    return asyncio.run(coro)


CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


# ------------------------------------------------------------------------------------------------ R07 submit cancel
class SubmitCancellation(unittest.TestCase):
    def test_review_repro_cancel_during_drain(self):  # frontend_repros.py: request 7 stayed registered
        async def main():
            eng, fake = fresh()
            fake.drain_gate = asyncio.Event()
            t = asyncio.create_task(eng.submit(7, {}))
            await settle()
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
            self.assertNotIn(7, eng.queues)
            fake.drain_gate.set()  # the best-effort cancel was waiting for the lock / drain
            await settle()
            self.assertIn(7, fake.cancelled)  # it may have been sent: cancelled natively
        run(main())

    def test_cancel_while_awaiting_lock(self):
        async def main():
            eng, fake = fresh()
            await eng.lock.acquire()
            t = asyncio.create_task(eng.submit(8, {}))
            await settle()
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
            eng.lock.release()
            await settle()
            self.assertNotIn(8, eng.queues)
            self.assertEqual([m for m in fake.ops if m["id"] == 8], [])  # never written, nothing to cancel
        run(main())

    def test_cancel_during_control_op(self):
        async def main():
            eng, fake = fresh()
            fake.save_gate = asyncio.Event()  # a context save that does not answer
            t = asyncio.create_task(eng.call("gen", ctx="x@none#1", tokens=[1], max_tokens=0))
            s = asyncio.create_task(eng.call("stats"))
            await settle()
            self.assertEqual(len(eng.queues), 1)  # stats answered, save pending
            self.assertTrue((await s)["done"] == "ok")
            t.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await t
            await settle()
            self.assertEqual(eng.queues, {})
            save_id = next(m["id"] for m in fake.ops if m.get("ctx") == "x@none#1")
            self.assertIn(save_id, fake.cancelled)
        run(main())

    def test_engine_error_unregisters(self):
        async def main():
            eng, fake = fresh()

            def boom(_):
                raise ConnectionResetError()
            fake.write = boom
            with self.assertRaises(ConnectionResetError):
                await eng.submit(9, {})
            self.assertNotIn(9, eng.queues)
        run(main())


# ------------------------------------------------------------------------------------------------ R04 lifecycle
def handles_of_live():
    return {v["engine"] for r in S.contexts.values() for v in r["variants"].values()}


class ContextLifecycle(unittest.TestCase):
    def test_review_repro_save_then_delete(self):
        # frontend_repros.py adapted: a variant save starts, the context is deleted, then the save completes. Before:
        # the record was gone while "demo@low" stayed saved (pinned) in the engine.
        async def main():
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/contexts", json={"name": "demo", "system": "you are a demo " * 8})
                self.assertEqual(r.status_code, 200, r.text)
                self.assertEqual(fake.saved, handles_of_live())
                fake.save_gate = asyncio.Event()
                launch = asyncio.create_task(c.post("/v1/chat/completions", json={
                    **CHAT, "inferd": {"context": "demo", "effort": "low"}}))
                await settle()
                d = asyncio.create_task(c.delete("/v1/contexts/demo"))
                await settle()
                self.assertNotIn("demo", S.contexts)  # unpublished at once
                fake.save_gate.set()
                self.assertEqual((await d).status_code, 200)
                r = await launch
                self.assertEqual(r.status_code, 404, r.text)  # the launch lost to the delete, cleanly
                await settle()
            self.assertEqual(fake.saved, set())  # no engine handle left behind
            self.assertEqual(S._ctx_locks, {})
        run(main())

    def test_extracted_ensure_variant_then_delete(self):  # the repro's own call sequence, against the new functions
        async def main():
            eng, fake = fresh()
            fake.save_gate = asyncio.Event()
            rec = dict(id="demo", gen=1, dead=False, messages=[{"role": "system", "content": "x" * 80}], tools=None,
                       persist="memory", effort="none", ttl=0, created=0, last_used=0, launches=0,
                       variants={"none": dict(engine="demo@none#1", tokens=[1], saved={})})
            fake.saved.add("demo@none#1")
            S.contexts["demo"] = rec
            t = asyncio.create_task(S.ensure_variant(rec, "low"))
            await settle()
            d = asyncio.create_task(S.delete_context("demo"))
            await settle()
            fake.save_gate.set()
            await d
            with self.assertRaises(S.Stale):
                await t
            await settle()
            self.assertEqual((fake.saved, S.contexts, S._ctx_locks), (set(), {}, {}))
        run(main())

    def test_replace_uses_new_handles(self):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                for text in ("first context " * 8, "second context " * 8):
                    r = await c.post("/v1/contexts", json={"name": "doc", "system": text})
                    self.assertEqual(r.status_code, 200, r.text)
                await settle()
            self.assertEqual(len(fake.saved), 1)
            (name,) = fake.saved
            self.assertTrue(name.startswith("doc@none#"))
            self.assertEqual(fake.saved, handles_of_live())
        run(main())

    def test_cancelled_create_leaves_nothing(self):
        async def main():
            eng, fake = fresh()
            fake.save_gate = asyncio.Event()
            req = types.SimpleNamespace(body=None)

            async def body():
                return json.dumps({"name": "gone", "system": "y" * 100}).encode()
            req.body = body
            t = asyncio.create_task(S.create_context(req))
            await settle()
            t.cancel()  # the client went away mid-save
            with self.assertRaises(asyncio.CancelledError):
                await t
            fake.save_gate.set()
            await settle()
            self.assertEqual((fake.saved, S.contexts, S._ctx_locks), (set(), {}, {}))
        run(main())

    def test_random_races(self):
        # create / replace / delete / offload / expiry / lazy effort launches on a few names, interleaved at random
        # with saves of random latency. Invariant after the dust settles: the engine holds exactly the handles of the
        # live records (no orphans, nothing missing), and no lifecycle lock is left behind.
        async def main(seed):
            rnd = random.Random(seed)
            eng, fake = fresh()
            orig = fake.handle

            async def slow(m):
                await asyncio.sleep(rnd.random() * 0.006)
                await orig(m)
            fake.handle = slow
            async with client() as c:
                async def op():
                    await asyncio.sleep(rnd.random() * 0.03)  # spread out, so operations overlap in flight
                    name = rnd.choice(["a", "b", "c"])
                    k = rnd.random()
                    if k < 0.3:
                        await c.post("/v1/contexts", json={"name": name, "system": f"ctx {name} {rnd.random()} " * 6,
                                                           "ttl": rnd.choice([0, 0.001])})
                    elif k < 0.5:
                        await c.delete(f"/v1/contexts/{name}")
                    elif k < 0.6:
                        await c.post(f"/v1/contexts/{name}/offload")
                    elif k < 0.7:
                        await S._expire_once(now=10 ** 12)
                    else:
                        await c.post("/v1/chat/completions", json={**CHAT, "inferd": {
                            "context": name, "effort": rnd.choice(S.EFFORTS)}})
                await asyncio.gather(*(op() for _ in range(60)))
                await settle(50)
            self.assertEqual(fake.saved, handles_of_live(), f"seed {seed}")
            self.assertEqual(S._ctx_locks, {}, f"seed {seed}")
        for seed in range(25):
            run(main(seed))


# ------------------------------------------------------------------------------------------------ R03 validation
class Validation(unittest.TestCase):
    def post(self, path, payload, raw=None):
        async def main():
            fresh()
            async with client() as c:
                if raw is not None:
                    return await c.post(path, content=raw, headers={"content-type": "application/json"})
                return await c.post(path, json=payload)
        return run(main())

    def bad(self, payload, path="/v1/chat/completions", raw=None):
        r = self.post(path, payload, raw)
        self.assertEqual(r.status_code, 400, (payload, raw, r.text))
        self.assertEqual(r.json()["error"]["type"], "invalid_request_error")
        return r.json()["error"]

    def test_chat_shapes(self):
        self.bad(None, raw=b"[1, 2]")
        self.bad(None, raw=b"{not json")
        self.bad(None, raw=b'{"messages": [{"role": "user", "content": "x"}], "temperature": NaN}')
        self.bad(None, raw=b'{"messages": [{"role": "user", "content": "x"}], "temperature": 1e999}')
        for extra in ({"temperature": "hot"}, {"temperature": -1}, {"temperature": True}, {"top_p": 0},
                      {"top_p": 1.5}, {"top_k": "5"}, {"top_k": -2}, {"max_tokens": 0}, {"max_tokens": -5},
                      {"max_tokens": 2.5}, {"max_completion_tokens": 0}, {"seed": "x"}, {"seed": 1 << 70},
                      {"stream": "yes"}, {"stream_options": []}, {"stop": 5}, {"stop": ["x"] * 100},
                      {"tools": {"a": 1}}, {"chat_template_kwargs": "x"}, {"enable_thinking": "no"},
                      {"inferd": []}, {"inferd": {"session": ""}}, {"inferd": {"session": "s" * 129}},
                      {"inferd": {"session": 5}}, {"inferd": {"context": "bad name!"}}, {"inferd": {"effort": "max"}},
                      {"inferd": {"cache": "never"}}, {"inferd": {"max_context": 0}}, {"inferd": {"priority": "hi"}},
                      {"session": "x" * 200}, {"response_format": "json"}):
            self.bad({**CHAT, **extra})
        for msgs in (None, [], "hi", [1], [{"content": "x"}], [{"role": "user", "content": 5}],
                     [{"role": "user", "content": ["x"]}], [{"role": "assistant", "tool_calls": {}}],
                     [{"role": "assistant", "tool_calls": [{"function": {"name": 1}}]}]):
            self.bad({"messages": msgs})

    def test_overlong_session_rejected_not_truncated(self):
        e = self.bad({**CHAT, "inferd": {"session": "a" * 129}})
        self.assertEqual(e["code"], "invalid_session_id")

    def test_explicit_values_reach_the_engine(self):
        async def main(extra):
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/chat/completions", json={**CHAT, **extra})
            self.assertEqual(r.status_code, 200, r.text)
            return fake.gens[-1]
        g = run(main({"max_tokens": None, "temperature": 0, "top_k": -1, "top_p": 0.5}))
        self.assertEqual((g["max_tokens"], g["temperature"], g["top_k"], g["top_p"]), (4096, 0.0, 0, 0.5))
        g = run(main({"max_completion_tokens": 3, "temperature": None}))
        self.assertEqual((g["max_tokens"], g["temperature"]), (3, 0.7))
        g = run(main({"inferd": {"session": "a" * 128, "priority": 99}}))
        self.assertEqual((g["session"], g["priority"]), ("a" * 128, 10))

    def test_context_bodies(self):
        p = "/v1/contexts"
        for b in ({"system": "x", "ttl": -1}, {"system": "x", "ttl": "1h"}, {"system": "x", "ttl": 1e10},
                  {"system": "x", "name": "a" * 65}, {"system": "x", "name": 5}, {"system": 5},
                  {"documents": [1]}, {"documents": {"a": 1}}, {"messages": "x"}, {"messages": []},
                  {"system": "x", "persist": "disk"}, {"system": "x", "inferd": {"effort": "max"}},
                  {"system": "x", "tools": "t"}):
            self.bad(b, p)
        self.bad(None, p, raw=b'{"system": "x", "ttl": Infinity}')
        self.bad(None, p, raw=b'"x"')

    def test_path_ids(self):
        async def main():
            fresh()
            async with client() as c:
                return [(await c.delete("/v1/sessions/" + "s" * 129)).status_code,
                        (await c.post("/v1/sessions/" + "s" * 129 + "/offload")).status_code,
                        (await c.delete("/v1/contexts/" + "c" * 65)).status_code,
                        (await c.get("/v1/contexts/bad%20name")).status_code,
                        (await c.delete("/v1/sessions/" + "s" * 128)).status_code]
        self.assertEqual(run(main()), [400, 400, 400, 400, 200])


class SamplingFields(unittest.TestCase):
    """Sampling lane (25 Nov): every OpenAI / vLLM sampling field is forwarded (and so honoured by the engine, which
    refuses what it cannot do) or answered 400; a request without them sends the engine exactly what it did before."""

    def gen(self, extra, path="/v1/chat/completions", body=None):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                r = await c.post(path, json=body or {**CHAT, **extra})
            return r, (fake.gens[-1] if fake.gens else None)
        return run(main())

    def setUp(self):
        S.tok.__class__.__len__ = lambda self: 1 << 16  # the stub vocabulary (code points) for id range checks

    def test_defaults_add_nothing(self):  # exact by default: no processing field reaches the engine unless set
        r, g = self.gen({})
        self.assertEqual(r.status_code, 200, r.text)
        for k in ("presence_penalty", "frequency_penalty", "repetition_penalty", "min_p", "min_tokens", "logit_bias",
                  "allowed_token_ids", "bad_words", "logprobs"):
            self.assertNotIn(k, g)
        r, g = self.gen({"presence_penalty": 0, "frequency_penalty": 0, "repetition_penalty": 1, "min_p": 0,
                         "logit_bias": {}, "bad_words": [], "length_penalty": 1, "use_beam_search": False,
                         "early_stopping": False, "logits_processors": []})
        self.assertEqual(r.status_code, 200, r.text)
        for k in ("presence_penalty", "frequency_penalty", "repetition_penalty", "min_p", "logit_bias", "bad_words"):
            self.assertNotIn(k, g)

    def test_sampling_info_names_processing(self):
        async def main(extra):
            eng, fake = fresh()
            async with client() as c:
                return (await c.post("/v1/chat/completions", json={**CHAT, **extra})).json()["inferd"]["sampling"]
        self.assertNotIn("processing", run(main({})))
        self.assertEqual(run(main({"min_p": 0.1, "bad_words": ["ab"]}))["processing"], ["min_p", "bad_words"])

    def test_choice_seeds_stay_in_int64(self):  # IDEAS #114: seed + k for n > 1 used to pass 2^63 - 1 and stop the engines
        top = (1 << 63) - 1
        async def main():
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/chat/completions", json={**CHAT, "n": 3, "seed": top, "temperature": 0.7})
            return r, [g.get("seed") for g in fake.gens[-3:]]
        r, seeds = run(main())
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(seeds, [top, -(1 << 63), -(1 << 63) + 1])
        self.assertEqual(S.choice_seed(-(1 << 63), 0), -(1 << 63))

    def test_processing_fields_forwarded(self):
        r, g = self.gen({"presence_penalty": 0.5, "frequency_penalty": -0.5, "repetition_penalty": 1.2, "min_p": 0.1,
                         "logit_bias": {"104": 5}, "allowed_token_ids": [108, 104, 108], "min_tokens": 2})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((g["presence_penalty"], g["frequency_penalty"], g["repetition_penalty"], g["min_p"]),
                         (0.5, -0.5, 1.2, 0.1))
        self.assertEqual((g["logit_bias"], g["allowed_token_ids"], g["min_tokens"]), ([[104, 5.0]], [104, 108], 2))

    def test_bad_words_tokenized_as_vllm(self):
        # the stub tokenizes by code point: "ab" -> [97, 98]; " ab" -> [32, 97, 98] has another length, so it is not
        # added (vLLM's rule); "x" -> [120] and " x" -> [32, 120] likewise
        r, g = self.gen({"bad_words": ["ab", " x"]})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual(g["bad_words"], [[97, 98], [120]])
        orig = S.tok.encode
        S.tok.encode = lambda s, add_special_tokens=False: [1000 + len(s)] if s.startswith(" ") else [ord(c) for c in s]
        try:
            r, g = self.gen({"bad_words": ["q"]})  # " q" -> one token, a different first id, same length: both kept
        finally:
            S.tok.encode = orig
        self.assertEqual(g["bad_words"], [[113], [1002]])

    def test_refused_not_ignored(self):
        for extra, param in (({"use_beam_search": True}, "use_beam_search"), ({"length_penalty": 0.8}, "length_penalty"),
                             ({"early_stopping": True}, "early_stopping"),
                             ({"logits_processors": ["my.proc"]}, "logits_processors"),
                             ({"allowed_token_ids": []}, "allowed_token_ids"),
                             ({"allowed_token_ids": [1 << 16]}, "allowed_token_ids"),
                             ({"allowed_token_ids": ["5"]}, "allowed_token_ids"), ({"bad_words": "cat"}, "bad_words"),
                             ({"bad_words": [""]}, "bad_words"), ({"bad_words": [5]}, "bad_words"),
                             ({"prompt_logprobs": 1}, "prompt_logprobs")):
            r, g = self.gen(extra)
            self.assertEqual(r.status_code, 400, (extra, r.text))
            self.assertEqual(r.json()["error"]["param"], param, extra)
            self.assertIsNone(g, extra)  # nothing reached the engine

    def test_completions_forward_too(self):
        r, g = self.gen(None, "/v1/completions", {"prompt": "hi", "max_tokens": 3, "bad_words": ["ab"],
                                                   "allowed_token_ids": [104], "repetition_penalty": 1.5})
        self.assertEqual(r.status_code, 200, r.text)
        self.assertEqual((g["bad_words"], g["allowed_token_ids"], g["repetition_penalty"]), ([[97, 98]], [104], 1.5))

    def test_engine_refusal_is_400(self):  # an engine that cannot honour a field answers "error: bad request: ..."
        async def main(why):
            eng, fake = fresh()

            async def handle(m):
                fake.gens.append(m)
                fake.send({"id": m["id"], "done": why, "p": 0, "c": 0, "cached": 0})
            fake.handle = handle
            async with client() as c:
                return await c.post("/v1/chat/completions", json={**CHAT, "bad_words": ["ab"]})
        for why in ("error: bad request: bad_words ids must lie in [0, vocab)",
                    "error: not supported by ds_server (contexts, structured output, images)"):
            r = run(main(why))
            self.assertEqual(r.status_code, 400, (why, r.text))

    def test_gpu_oom_step_is_503_with_reason(self):  # 0.7.4, family E2: the client used to get a bare "error"
        why = "error: GPU step failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"

        async def main(stream):
            eng, fake = fresh()

            async def handle(m):
                fake.send({"id": m["id"], "done": why, "p": 0, "c": 0, "cached": 0})
            fake.handle = handle
            async with client() as c:
                return await c.post("/v1/chat/completions", json={**CHAT, "stream": stream})
        r = run(main(False))
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json()["error"]["code"], "gpu_out_of_memory")
        self.assertIn("Insufficient Memory", r.json()["error"]["message"])
        self.assertIn("retry-after", {k.lower() for k in r.headers})
        r = run(main(True))
        err = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: {") and '"error"' in ln]
        self.assertTrue(err and "Insufficient Memory" in err[0]["error"]["message"], r.text)
        self.assertIn("ran out of memory", err[0]["error"]["message"])

    def test_return_token_ids(self):  # vLLM >= 0.10.2
        async def main(path, body):
            eng, fake = fresh()
            async with client() as c:
                return await c.post(path, json=body)
        hello = [ord(x) for x in "hello"]
        j = run(main("/v1/chat/completions", {**CHAT, "enable_thinking": False, "return_token_ids": True})).json()
        self.assertEqual(j["choices"][0]["token_ids"], hello)
        self.assertTrue(j["prompt_token_ids"])
        j = run(main("/v1/chat/completions", {**CHAT, "enable_thinking": False})).json()
        self.assertNotIn("token_ids", j["choices"][0])
        self.assertNotIn("prompt_token_ids", j)
        j = run(main("/v1/completions", {"prompt": "hi", "max_tokens": 9, "return_token_ids": True})).json()
        self.assertEqual((j["choices"][0]["token_ids"], j["choices"][0]["prompt_token_ids"]), (hello, [104, 105]))
        r = run(main("/v1/chat/completions", {**CHAT, "enable_thinking": False, "return_token_ids": True, "stream": True}))
        chunks = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: {")]
        self.assertTrue(chunks[0]["prompt_token_ids"])
        self.assertEqual([t for ch in chunks for c in ch["choices"] for t in c.get("token_ids") or []], hello)
        self.assertEqual(run(main("/v1/chat/completions", {**CHAT, "return_token_ids": "yes"})).status_code, 400)

    def test_return_tokens_as_token_ids_and_skip_special(self):
        async def main(extra, skip=None):
            eng, fake = fresh()
            old = S.SKIP_IDS
            if skip is not None:
                S.SKIP_IDS = frozenset(skip)

            async def handle(m):
                fake.gens.append(m)
                for t in fake.tokens:
                    ev = {"id": m["id"], "t": [t]}
                    if "logprobs" in m:
                        ev["lp"] = [-0.25, [t, -0.25]]
                    fake.send(ev)
                fake.send({"id": m["id"], "done": "stop", "p": 1, "c": len(fake.tokens), "cached": 0})
            fake.handle = handle
            try:
                async with client() as c:
                    r = await c.post("/v1/chat/completions", json={**CHAT, "enable_thinking": False, **extra})
                    if extra.get("stream"):
                        return "".join((json.loads(ln[6:])["choices"][0].get("delta") or {}).get("content") or ""
                                       for ln in r.text.splitlines() if ln.startswith("data: {"))
                    return r.json()
            finally:
                S.SKIP_IDS = old
        j = run(main({"logprobs": True, "top_logprobs": 1, "return_tokens_as_token_ids": True}))
        c = j["choices"][0]["logprobs"]["content"]
        self.assertEqual([e["token"] for e in c], [f"token_id:{ord(x)}" for x in "hello"])
        self.assertEqual(c[0]["top_logprobs"][0]["token"], f"token_id:{ord('h')}")
        self.assertEqual(j["choices"][0]["message"]["content"], "hello")
        j = run(main({"skip_special_tokens": True}, skip=[ord("l")]))  # pretend "l" is a special token
        self.assertEqual(j["choices"][0]["message"]["content"], "heo")
        j = run(main({"skip_special_tokens": False}, skip=[ord("l")]))
        self.assertEqual(j["choices"][0]["message"]["content"], "hello")
        j = run(main({}, skip=[ord("l")]))  # absent: unchanged behaviour
        self.assertEqual(j["choices"][0]["message"]["content"], "hello")
        self.assertEqual(run(main({"skip_special_tokens": True, "stream": True}, skip=[ord("l")])), "heo")
        self.assertEqual(run(main({"stream": True}, skip=[ord("l")])), "hello")


# ------------------------------------------------------------------------------------------------ R02 budgets
class Budgets(unittest.TestCase):
    def setUp(self):
        self.saved = {k: getattr(S.LIM, k) for k in vars(S.LIM) if not k.startswith("_")}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(S.LIM, k, v)

    def test_body_size(self):
        S.LIM.body = 1000

        async def main():
            fresh()
            async with client() as c:
                big = await c.post("/v1/chat/completions", json={**CHAT, "x": "y" * 2000})

                async def chunks():  # no Content-Length: counted while reading
                    for _ in range(10):
                        yield b" " * 200
                streamed = await c.post("/v1/chat/completions", content=chunks())
                ok = await c.post("/v1/chat/completions", json=CHAT)
            return big, streamed, ok
        big, streamed, ok = run(main())
        self.assertEqual((big.status_code, streamed.status_code, ok.status_code), (413, 413, 200))
        self.assertEqual(big.json()["error"]["code"], "request_too_large")

    def test_inflight_limit_retry_after(self):
        S.LIM.inflight = 2

        async def main():
            eng, fake = fresh()
            fake.gen_gate = asyncio.Event()
            async with client() as c:
                held = [asyncio.create_task(c.post("/v1/chat/completions", json=CHAT)) for _ in range(2)]
                await settle()
                busy = await c.post("/v1/chat/completions", json=CHAT)
                health = await c.get("/health")
                fake.gen_gate.set()
                done = [await h for h in held]
                after = await c.post("/v1/chat/completions", json=CHAT)
            return busy, health, done, after
        busy, health, done, after = run(main())
        self.assertEqual(busy.status_code, 503)
        self.assertEqual(busy.headers["retry-after"], str(S.LIM.retry_after))
        self.assertEqual(busy.json()["error"]["code"], "server_overloaded")
        self.assertEqual(health.status_code, 200)  # /health is exempt from the in-flight budget
        self.assertEqual([d.status_code for d in done] + [after.status_code], [200, 200, 200])

    def test_inflight_bytes(self):
        S.LIM.inflight_bytes = 300

        async def main():
            eng, fake = fresh()
            fake.gen_gate = asyncio.Event()
            async with client() as c:
                held = asyncio.create_task(c.post("/v1/chat/completions", json={**CHAT, "pad": "p" * 150}))
                await settle()
                busy = await c.post("/v1/chat/completions", json={**CHAT, "pad": "p" * 150})
                fake.gen_gate.set()
                return busy, await held
        busy, held = run(main())
        self.assertEqual((busy.status_code, held.status_code), (503, 200))

    def test_preprocess_wait(self):
        S.LIM.preprocess, S.LIM.preprocess_wait = 1, 0.05

        async def main():
            fresh()
            S._prep_sem = asyncio.Semaphore(0)  # every slot taken
            async with client() as c:
                return await c.post("/v1/chat/completions", json=CHAT)
        r = run(main())
        self.assertEqual(r.status_code, 503)
        self.assertIn("retry-after", r.headers)

    def test_message_and_text_budgets(self):
        S.LIM.messages, S.LIM.prompt_chars = 3, 50

        async def main(body):
            fresh()
            async with client() as c:
                return (await c.post("/v1/chat/completions", json=body)).status_code
        self.assertEqual(run(main({"messages": [{"role": "user", "content": "x"}] * 4})), 413)
        self.assertEqual(run(main({"messages": [{"role": "user", "content": "x" * 51}]})), 413)
        self.assertEqual(run(main({"messages": [{"role": "user", "content": "x" * 20}]})), 200)

    def test_prompt_token_budget(self):
        S.LIM.prompt_tokens = 10

        async def main():
            fresh()
            async with client() as c:
                return await c.post("/v1/chat/completions", json=CHAT)
        r = run(main())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (400, "context_length_exceeded"))

    def test_slow_client_is_cancelled_not_buffered(self):
        S.LIM.event_queue = 16

        async def main():
            eng, fake = fresh()
            q = await eng.submit(42, {"tokens": [1]})
            for i in range(100):  # nobody reads q
                fake.send({"id": 42, "t": [i]})
            await settle()
            self.assertEqual(q.qsize(), 1)
            ev = q.get_nowait()
            self.assertTrue(ev["done"].startswith("error: client too slow"), ev)
            self.assertNotIn(42, eng.queues)
            self.assertIn(42, fake.cancelled)
        run(main())

    def test_stream_end_to_end_and_cleanup(self):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/chat/completions", json={**CHAT, "stream": True, "enable_thinking": False,
                                                               "stream_options": {"include_usage": True}})
            await settle()
            self.assertEqual(r.status_code, 200)
            text = "".join(json.loads(l[6:])["choices"][0]["delta"].get("content", "")
                           for l in r.text.splitlines() if l.startswith("data: {") and '"choices": [{' in l)
            self.assertEqual(text, "hello")
            self.assertTrue(r.text.rstrip().endswith("data: [DONE]"))
            self.assertEqual(eng.queues, {})
        run(main())


# ------------------------------------------------------------------------------------------------ R08 trust boundary
class Auth(unittest.TestCase):
    def tearDown(self):
        S.API_KEY = None

    def test_key_required_everywhere(self):
        S.API_KEY = "k" * 32

        async def main():
            fresh()
            async with client() as c:
                out = [(await c.get(p)).status_code for p in ("/health", "/v1/models", "/v1/cache", "/v1/contexts")]
                out.append((await c.post("/v1/chat/completions", json=CHAT,
                                         headers={"authorization": "Bearer wrong"})).status_code)
                out.append((await c.delete("/v1/sessions/x")).status_code)
                h = {"authorization": "Bearer " + "k" * 32}
                out.append((await c.post("/v1/chat/completions", json=CHAT, headers=h)).status_code)
                out.append((await c.get("/v1/models", headers=h)).status_code)
            return out
        self.assertEqual(run(main()), [401] * 6 + [200, 200])

    def test_non_loopback_needs_key(self):
        env = {k: v for k, v in os.environ.items() if k != "INFERD_API_KEY"}
        p = subprocess.run([sys.executable, os.path.join(HERE, "serve.py"), "--model", "/nonexistent",
                            "--host", "0.0.0.0"], capture_output=True, text=True, env=env, timeout=120)
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("INFERD_API_KEY", p.stderr)
        env["INFERD_API_KEY"] = "short"
        p = subprocess.run([sys.executable, os.path.join(HERE, "serve.py"), "--model", "/nonexistent",
                            "--host", "203.0.113.5"], capture_output=True, text=True, env=env, timeout=120)
        self.assertIn("16+ characters", p.stderr)

    def test_loopback_detection(self):
        self.assertTrue(all(map(S._loopback, ("127.0.0.1", "127.1.2.3", "::1", "localhost"))))
        self.assertFalse(any(map(S._loopback, ("0.0.0.0", "::", "10.0.0.1", "example.com"))))

    def test_socket_checks(self):
        d = tempfile.mkdtemp()
        os.chmod(d, 0o700)
        f = os.path.join(d, "plain")
        open(f, "w").close()
        with self.assertRaises(SystemExit):
            S.Engine.check_socket(f)
        s = socket.socket(socket.AF_UNIX)
        path = os.path.join(d, "s.sock")
        s.bind(path)
        S.Engine.check_socket(path)  # ours, in an owner-only directory: fine
        s.close()


# ------------------------------------------------------------------------------------------------ R12 retention
class Retention(unittest.TestCase):
    def test_tokenizer_cache_counts_real_bytes(self):
        S._seg_cache.clear()
        S._seg_bytes = 0
        old, S._SEG_MAX_BYTES = S._SEG_MAX_BYTES, 20000
        try:
            for i in range(200):
                S.encode_cached(f"<|im_start|>user\n{i} " + "z" * 300)
            total = sum(c for _, c in S._seg_cache.values())
            self.assertEqual(total, S._seg_bytes)
            self.assertLessEqual(S._seg_bytes, 20000)
            ids, cost = next(iter(S._seg_cache.values()))
            self.assertGreaterEqual(cost, sys.getsizeof("z" * 300) + 4 * len(ids))
            self.assertEqual(S.encode_cached("<|im_start|>user\n199 " + "z" * 300),
                             [ord(c) for c in "<|im_start|>user\n199 " + "z" * 300])  # hits return the same ids
        finally:
            S._SEG_MAX_BYTES = old

    def test_sessions_bounded_lru(self):
        old = S.LIM.sessions
        S.LIM.sessions = 3

        async def main():
            eng, fake = fresh()
            async with client() as c:
                for n in range(6):
                    r = await c.post("/v1/chat/completions", json={**CHAT, "inferd": {"session": f"s{n}"}})
                    self.assertEqual(r.status_code, 200)
            await settle()
            dropped = [m["session"] for m in fake.ops if m["op"] == "session_drop"]
            return dropped, list(S._sessions)
        try:
            dropped, kept = run(main())
        finally:
            S.LIM.sessions = old
        self.assertEqual(dropped, ["s0", "s1", "s2"])
        self.assertEqual(kept, ["s3", "s4", "s5"])

    def test_session_ttl(self):
        old = S.LIM.session_ttl
        S.LIM.session_ttl = 10.0

        async def main():
            eng, fake = fresh()
            S.session_begin("busy")
            S.session_begin("idle")
            S.session_end("idle")
            await S._expire_once(now=S.time.time() + 100)
            return [m["session"] for m in fake.ops if m["op"] == "session_drop"], list(S._sessions)
        try:
            dropped, kept = run(main())
        finally:
            S.LIM.session_ttl = old
        self.assertEqual((dropped, kept), (["idle"], ["busy"]))

    def test_locks_reclaimed_with_many_short_lived_contexts(self):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                for n in range(40):
                    await c.post("/v1/contexts", json={"name": f"tmp{n}", "system": "short-lived " * 8})
                    await c.post("/v1/chat/completions", json={**CHAT, "inferd": {"context": f"tmp{n}",
                                                                                  "effort": "low"}})
                    await c.delete(f"/v1/contexts/tmp{n}")
            await settle()
            return fake.saved
        self.assertEqual(run(main()), set())
        self.assertEqual((S._ctx_locks, S.contexts), ({}, {}))

# ------------------------------------------------------------------------------------------- 2026-11-04 review fixes
class LimSaved(unittest.TestCase):
    def setUp(self):
        self.saved = {k: getattr(S.LIM, k) for k in vars(S.LIM) if not k.startswith("_")}

    def tearDown(self):
        for k, v in self.saved.items():
            setattr(S.LIM, k, v)


class UnicodeAndTerminalEvents(LimSaved):  # R05
    def test_review_repro_lone_surrogate_is_400(self):
        # repros.py unicode_protocol: "\ud800" passed Python's decoder, the engine's parser rejected the line and the
        # request waited forever. Now refused at the HTTP boundary, before anything is forwarded.
        async def main(raw):
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
            return r, fake, eng
        for raw in (json.dumps({**CHAT, "inferd": {"session": "\ud800"}}).encode(),
                    json.dumps({**CHAT, "messages": [{"role": "user", "content": "a\udc00b"}]}).encode(),
                    json.dumps({**CHAT, "metadata": {"k\ud800": 1}}).encode(),
                    b'{"model": "m", "messages": [{"role": "user", "content": "\xed\xa0\x80"}]}'):  # raw surrogate
            r, fake, eng = run(main(raw))
            self.assertEqual(r.status_code, 400, (raw, r.text))
            self.assertEqual(r.json()["error"]["code"], "invalid_unicode")
            self.assertEqual((fake.gens, eng.queues), ([], {}))
        r, fake, _ = run(main(json.dumps({**CHAT, "messages": [{"role": "user", "content": "\U0001F600 é"}]}).encode()))
        self.assertEqual(r.status_code, 200, r.text)  # a valid pair (escaped by json.dumps) is fine
        ctx = json.dumps({"name": "u", "system": "x\ud800" * 40}).encode()
        async def ctx_main():
            fresh()
            async with client() as c:
                return await c.post("/v1/contexts", content=ctx, headers={"content-type": "application/json"})
        self.assertEqual(run(ctx_main()).status_code, 400)

    def test_engine_rejection_ends_the_request(self):
        # The fixed engine answers an unparseable line with an error event for its id (server.mm handle_line).
        async def main(stream):
            eng, fake = fresh()

            async def reject(m):
                fake.send({"id": m["id"], "done": "error: bad request: json: lone high surrogate", "p": 0, "c": 0,
                           "cached": 0})
            fake.handle = reject
            async with client() as c:
                r = await asyncio.wait_for(c.post("/v1/chat/completions", json={**CHAT, "stream": stream}), 5)
            await settle()
            return r, eng
        r, eng = run(main(False))
        self.assertEqual(r.status_code, 400, r.text)
        self.assertIn("lone high surrogate", r.json()["error"]["message"])
        self.assertEqual(eng.queues, {})
        r, eng = run(main(True))
        self.assertIn('"error"', r.text)
        self.assertIn("[DONE]", r.text)
        self.assertEqual(eng.queues, {})

    def test_event_deadline_backstop(self):
        S.LIM.event_timeout = 0.3

        async def main(stream):
            eng, fake = fresh()
            fake.gen_gate = asyncio.Event()  # the engine never answers
            async with client() as c:
                r = await asyncio.wait_for(c.post("/v1/chat/completions", json={**CHAT, "stream": stream}), 5)
            await settle()
            rid = fake.gens[0]["id"]
            fake.gen_gate.set()
            await settle()
            return r, eng, fake, rid
        r, eng, fake, rid = run(main(False))
        self.assertEqual(r.status_code, 504, r.text)
        self.assertIn("INFERD_EVENT_TIMEOUT", r.json()["error"]["message"])
        self.assertIn(rid, fake.cancelled)  # abandoned: cancelled in the engine too
        self.assertEqual(eng.queues, {})
        r, eng, fake, rid = run(main(True))
        self.assertIn("INFERD_EVENT_TIMEOUT", r.text)
        self.assertIn(rid, fake.cancelled)
        self.assertEqual(eng.queues, {})


class ContextAdmission(LimSaved):  # R06
    def test_review_repro_concurrent_creates(self):
        # repros.py context_limit: INFERD_MAX_CONTEXTS=1, four creates held at the save: all four returned 200.
        async def main():
            _, fake = fresh()
            S.LIM.contexts = 1
            fake.save_gate = asyncio.Event()
            async with client() as c:
                pending = [asyncio.create_task(c.post("/v1/contexts", json={
                    "name": f"ctx{i}", "system": "context " * 16})) for i in range(4)]
                await settle(100)
                fake.save_gate.set()
                results = await asyncio.gather(*pending)
            await settle()
            return [r.status_code for r in results], fake
        codes, fake = run(main())
        self.assertEqual(sorted(codes), [200, 400, 400, 400])
        self.assertEqual((len(S.contexts), len(fake.saved)), (1, 1))
        self.assertEqual((S._ctx_pending, S._ctx_new, S._ctx_locks), ({}, set(), {}))

    def test_failed_create_releases_its_slot(self):
        async def main():
            _, fake = fresh()
            S.LIM.contexts = 1
            orig = fake.handle

            async def fail_once(m):
                if m.get("ctx", "").startswith("bad@"):
                    return fake.send({"id": m["id"], "done": "error: boom", "p": 0, "c": 0, "cached": 0})
                await orig(m)
            fake.handle = fail_once
            async with client() as c:
                a = await c.post("/v1/contexts", json={"name": "bad", "system": "x " * 40})
                b = await c.post("/v1/contexts", json={"name": "good", "system": "y " * 40})
                rep = await c.post("/v1/contexts", json={"name": "good", "system": "z " * 40})  # replace: no new slot
            return a.status_code, b.status_code, rep.status_code
        self.assertEqual(run(main()), (400, 200, 200))
        self.assertEqual(list(S.contexts), ["good"])

    def test_retained_bytes_budget(self):
        async def main():
            _, fake = fresh()
            S.LIM.context_bytes = 20_000  # stub tokenizer: a token per character, ~36 bytes each
            async with client() as c:
                a = await c.post("/v1/contexts", json={"name": "a", "system": "a" * 200})
                big = await c.post("/v1/contexts", json={"name": "b", "system": "b" * 50_000})  # text alone too big
                c2 = await c.post("/v1/contexts", json={"name": "c", "system": "c" * 600})  # its tokens push it over
                await settle()
            return a, big, c2, fake
        a, big, c2, fake = run(main())
        self.assertEqual(a.status_code, 200, a.text)
        self.assertEqual((big.status_code, big.json()["error"]["code"]), (413, "context_memory_limit"))
        self.assertEqual((c2.status_code, c2.json()["error"]["code"]), (413, "context_memory_limit"))
        self.assertEqual(set(S.contexts), {"a"})
        self.assertEqual(fake.saved, handles_of_live())  # the refused saves' handles were dropped
        self.assertLessEqual(S._ctx_used(), S.LIM.context_bytes)

    def test_variant_over_budget_refused(self):
        async def main():
            _, fake = fresh()
            async with client() as c:
                await c.post("/v1/contexts", json={"name": "v", "system": "v " * 300})
                S.LIM.context_bytes = S._ctx_used() + 100  # no room for another effort's tokens
                r = await c.post("/v1/chat/completions", json={**CHAT, "inferd": {"context": "v", "effort": "low"}})
                await settle()
            return r, fake
        r, fake = run(main())
        self.assertEqual((r.status_code, r.json()["error"]["code"]), (413, "context_memory_limit"))
        self.assertEqual(list(S.contexts["v"]["variants"]), ["none"])
        self.assertEqual(fake.saved, handles_of_live())


class Disconnects(LimSaved):  # R07
    def test_review_repro_asgi_disconnect_nonstream(self):
        # repros.py nonstream_disconnect: the request then http.disconnect, generation held. Before: the handler stayed
        # pending, the disconnect unread, the in-flight slot held and no native cancel.
        async def main():
            eng, fake = fresh()
            fake.gen_gate = asyncio.Event()
            guard = S.Guard(S.app)
            events = asyncio.Queue()
            events.put_nowait({"type": "http.request", "body": json.dumps(CHAT).encode(), "more_body": False})
            events.put_nowait({"type": "http.disconnect"})
            sent = []

            async def send(message):
                sent.append(message)
            scope = {"type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"}, "http_version": "1.1",
                     "method": "POST", "scheme": "http", "path": "/v1/chat/completions",
                     "raw_path": b"/v1/chat/completions", "query_string": b"",
                     "headers": [(b"content-type", b"application/json")], "server": ("test", 80),
                     "client": ("test", 123)}
            t = asyncio.create_task(guard(scope, events.get, send))
            await settle(100)
            done = t.done()
            await asyncio.wait_for(t, 5)
            await settle()
            return done, guard, fake, eng
        done, guard, fake, eng = run(main())
        self.assertTrue(done)
        self.assertEqual(guard.n, 0)
        self.assertEqual(fake.cancelled, [fake.gens[0]["id"]])
        self.assertEqual(eng.queues, {})

    def _socket_close(self, stream):
        """A real uvicorn server on a loopback port: send a request, wait until the engine has it, close the socket."""
        import uvicorn

        async def main():
            eng, fake = fresh()
            fake.gen_gate = asyncio.Event()
            guard = S.Guard(S.app)
            server = uvicorn.Server(uvicorn.Config(guard, host="127.0.0.1", port=0, lifespan="off", log_level="error"))
            serving = asyncio.create_task(server.serve())
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            reader, writer = await asyncio.open_connection("127.0.0.1", port)
            body = json.dumps({**CHAT, "stream": stream}).encode()
            writer.write(b"POST /v1/chat/completions HTTP/1.1\r\nhost: t\r\ncontent-type: application/json\r\n"
                         b"content-length: " + str(len(body)).encode() + b"\r\n\r\n" + body)
            await writer.drain()
            for _ in range(500):
                if fake.gens:
                    break
                await asyncio.sleep(0.01)
            self.assertEqual(guard.n, 1)
            writer.close()  # the client goes away mid-generation
            for _ in range(300):
                if fake.cancelled and guard.n == 0:
                    break
                await asyncio.sleep(0.01)
            out = (list(fake.cancelled), fake.gens[0]["id"], guard.n, dict(eng.queues))
            fake.gen_gate.set()
            server.should_exit = True
            await asyncio.wait_for(serving, 10)
            return out
        cancelled, rid, n, queues = run(main())
        self.assertEqual(cancelled, [rid])
        self.assertEqual((n, queues), (0, {}))

    def test_socket_close_nonstream(self):
        self._socket_close(False)

    def test_socket_close_stream(self):
        self._socket_close(True)

    def test_completed_request_not_cancelled(self):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/chat/completions", json=CHAT)
            await settle()
            return r, fake
        r, fake = run(main())
        self.assertEqual(r.status_code, 200)
        self.assertEqual(fake.cancelled, [])


class SamplingContract(LimSaved):  # R03: the request's settings reach the engine and the effective path comes back
    def chat(self, extra):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                r = await c.post("/v1/chat/completions", json={**CHAT, **extra})
            return r, (fake.gens[-1] if fake.gens else None)
        return run(main())

    def test_paths(self):
        for extra, want_k, spec, opt in (({"temperature": 1, "top_k": 0, "top_p": 1}, None, False, False),
                                         ({"temperature": 1, "top_k": -1, "top_p": 1}, None, False, False),
                                         ({"temperature": 1, "top_k": 0, "top_p": 0.9}, None, True, False),
                                         ({"temperature": 1, "top_k": 16}, 16, True, False),
                                         ({"temperature": 1, "top_k": 20}, 20, True, False),
                                         ({"temperature": 1, "top_k": 64}, 64, True, False),
                                         ({"temperature": 1, "top_k": 65}, 65, False, False),
                                         ({"temperature": 0}, None, True, False),
                                         ({"temperature": 1, "top_k": 100, "inferd": {"spec_sampling": "truncate"}},
                                          100, True, True)):
            r, g = self.chat(extra)
            self.assertEqual(r.status_code, 200, r.text)
            info = r.json()["inferd"]["sampling"]
            self.assertEqual((info["top_k"], info["speculative"]), (want_k, spec), extra)
            self.assertEqual(bool(g.get("spec_truncate")), opt, extra)
            self.assertEqual("speculative_top_k" in info, opt, extra)

    def test_host_rows_reported(self):
        async def main():
            eng, fake = fresh()

            async def answer(m):
                fake.send({"id": m["id"], "t": [104]})
                fake.send({"id": m["id"], "done": "stop", "p": 1, "c": 1, "cached": 0, "spec": 1, "spec_host": 3})
            fake.handle = answer
            async with client() as c:
                return await c.post("/v1/chat/completions", json={**CHAT, "temperature": 1, "top_p": 0.9})
        info = run(main()).json()["inferd"]["sampling"]
        self.assertEqual((info["speculative"], info["host_sampled_rows"]), (True, 3))

    def test_defaults_from_generation_config(self):
        # omitted top_k / top_p come from generation_config.json when the checkpoint has one (the stub has none here)
        old = (S.DEFAULT_TOP_K, S.DEFAULT_TOP_P)
        S.DEFAULT_TOP_K, S.DEFAULT_TOP_P = 20, 0.95
        try:
            r, g = self.chat({})
            self.assertEqual((g["top_k"], g["top_p"], g["temperature"]), (20, 0.95, 0.7))
            self.assertTrue(r.json()["inferd"]["sampling"]["speculative"])
            r, g = self.chat({"top_k": 0, "top_p": 1})  # explicit values win
            self.assertEqual((g["top_k"], g["top_p"]), (0, 1.0))
        finally:
            S.DEFAULT_TOP_K, S.DEFAULT_TOP_P = old

        r, _ = self.chat({"stream": True, "temperature": 1, "top_k": 80})
        last = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")][-1]
        self.assertEqual(last["inferd"]["sampling"], {"temperature": 1.0, "top_p": 1.0, "top_k": 80,
                                                      "speculative": False})
        r, g = self.chat({"inferd": {"spec_sampling": "top16"}})
        self.assertEqual((r.status_code, g), (400, None))



# ------------------------------------------------------------------------------------------------ usage (S9)
class Usage(unittest.TestCase):
    """completion_tokens per finish reason, as vLLM computes it (len(output.token_ids); vllm/v1/core/sched/utils.py
    check_stop runs after the token is appended, the detokenizer only leaves the stop token out of the text): an EOS or
    stop_token_ids stop counts the stop token (the engine's "c": token events + 1, no token event for it), a stop string
    counts every token up to the one that completed it, a length stop is max_tokens. Streamed: include_usage gives the
    same number, and continuous_usage_stats ends on it."""

    def setUp(self):
        S.tok.__class__.__len__ = lambda self: 1 << 16

    def serve(self, body, toks, why, stop_tok=None, path="/v1/chat/completions"):
        """The engine sends toks as token events, then done (why) with c as every engine reports it: the token events,
        plus the stop token when one ended the reply."""
        async def main():
            eng, fake = fresh()

            async def handle(m):
                if m["op"] != "gen":
                    return
                fake.gens.append(m)
                for t in toks:
                    fake.send({"id": m["id"], "t": [t]})
                ev = {"id": m["id"], "done": why, "p": len(m.get("tokens", [])),
                      "c": len(toks) + (stop_tok is not None), "cached": 0, "spec": 0}
                if stop_tok is not None:
                    ev["stop_tok"] = stop_tok
                fake.send(ev)
            fake.handle = handle
            async with client() as c:
                return await c.post(path, json=body)
        return run(main())

    def check(self, body, toks, why, stop_tok, want_c, want_finish, want_reason, path="/v1/chat/completions"):
        chat = path.endswith("chat/completions")
        base = {**CHAT, "enable_thinking": False} if chat else {"model": "m", "prompt": "hi", "max_tokens": 64}
        r = self.serve({**base, **body}, toks, why, stop_tok, path)
        self.assertEqual(r.status_code, 200, r.text)
        j = r.json()
        ch = j["choices"][0]
        self.assertEqual((j["usage"]["completion_tokens"], ch["finish_reason"], ch["stop_reason"]),
                         (want_c, want_finish, want_reason), (path, body))
        self.assertEqual(j["usage"]["total_tokens"], j["usage"]["prompt_tokens"] + want_c)
        r = self.serve({**base, **body, "stream": True,
                        "stream_options": {"include_usage": True, "continuous_usage_stats": True}}, toks, why, stop_tok, path)
        chunks = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: {")]
        fin = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"] is not None]
        self.assertEqual(len(fin), 1, r.text)
        self.assertEqual((fin[0]["choices"][0]["finish_reason"], fin[0]["choices"][0]["stop_reason"]),
                         (want_finish, want_reason))
        self.assertEqual(chunks[-1]["choices"], [])
        self.assertEqual(chunks[-1]["usage"]["completion_tokens"], want_c, (path, body, "include_usage"))
        cont = [c["usage"]["completion_tokens"] for c in chunks if c["choices"]]
        self.assertEqual(cont, sorted(cont))
        self.assertEqual(fin[0]["usage"]["completion_tokens"], want_c, (path, body, "continuous_usage_stats"))
        return j

    def test_each_finish_reason(self):
        hello = [ord(x) for x in "hello"]
        for path in ("/v1/chat/completions", "/v1/completions"):
            # EOS (the model's end token): counted, not shown, stop_reason null
            j = self.check({}, hello, "stop", 2, 6, "stop", None, path)
            text = j["choices"][0]["message"]["content"] if "message" in j["choices"][0] else j["choices"][0]["text"]
            self.assertEqual(text, "hello")
            # stop_token_ids: counted, stop_reason the id
            self.check({"stop_token_ids": [ord("!")]}, hello, "stop", ord("!"), 6, "stop", ord("!"), path)
            # a stop string: tokens up to the one that completed it ("h", "e", "l", "l"), text cut before it
            j = self.check({"stop": ["ll"]}, hello, "stop", 2, 4, "stop", "ll", path)
            text = j["choices"][0]["message"]["content"] if "message" in j["choices"][0] else j["choices"][0]["text"]
            self.assertEqual(text, "he")
            # length: max_tokens tokens, no stop token
            self.check({"max_tokens": 3}, hello[:3], "length", None, 3, "length", None, path)

    def test_n_sums_choices(self):
        r = self.serve({**CHAT, "enable_thinking": False, "n": 2}, [104, 105], "stop", 2)
        self.assertEqual(r.json()["usage"]["completion_tokens"], 6)


class Served053(unittest.TestCase):
    """Issues #15 and #12 through the real request path (stream and non-stream) over a scripted engine."""
    WRITE = [{"type": "function", "function": {"name": "Write", "parameters": {"type": "object", "properties": {
        "file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}}}]

    def setUp(self):
        S.tok.__class__.__len__ = lambda self: 1 << 16

    def serve(self, body, text, why="stop", per=1, delay=0.0):
        async def main():
            eng, fake = fresh()

            async def handle(m):
                if m["op"] != "gen":
                    return
                if delay:
                    await asyncio.sleep(delay)
                toks = [ord(x) for x in text]
                for i in range(0, len(toks), per):
                    fake.send({"id": m["id"], "t": toks[i:i + per]})
                fake.send({"id": m["id"], "done": why, "p": len(m.get("tokens", [])), "c": len(toks), "cached": 0})
            fake.handle = handle
            async with client() as c:
                return await c.post("/v1/chat/completions", json=body)
        return run(main())

    def stream(self, body, text, **kw):
        r = self.serve({**body, "stream": True}, text, **kw)
        self.assertEqual(r.status_code, 200, r.text)
        chunks = [json.loads(ln[6:]) for ln in r.text.splitlines() if ln.startswith("data: {")]
        deltas = [c["choices"][0]["delta"] for c in chunks if c["choices"]]
        return r.text, chunks, deltas

    def test_issue15_quoted_think_end(self):
        text = "Consider the example `<think>\\n\\n</think>\\n\\n`. Still preparing.</think>\n\nFinal answer."
        want_r = text.split(".</think>")[0] + "."
        for per in (1, 2, 5, 11, 128):
            _, _, ds = self.stream(CHAT, text, per=per)
            self.assertEqual("".join(d.get("reasoning_content", "") for d in ds), want_r, per)
            self.assertEqual("".join(d.get("content") or "" for d in ds), "Final answer.", per)
        msg = self.serve(CHAT, text).json()["choices"][0]["message"]
        self.assertEqual((msg["reasoning_content"], msg["content"]), (want_r, "Final answer."))

    def call_text(self, body):
        return f"<tool_call>\n<function=Write>\n<parameter=file_path>\n/a.py\n</parameter>\n" \
               f"<parameter=content>\n{body}\n</parameter>\n</function>\n</tool_call>"

    def test_issue12_tool_call_streams_incrementally(self):
        body = "".join(f"line {k}\n" for k in range(2000))
        req = {**CHAT, "enable_thinking": False, "tools": self.WRITE}
        _, chunks, ds = self.stream(req, self.call_text(body), per=3)
        tcs = [d["tool_calls"] for d in ds if "tool_calls" in d]
        self.assertGreater(len(tcs), 100)  # argument pieces as they are generated, not one final delta
        self.assertEqual(tcs[0][0]["function"]["name"], "Write")
        self.assertTrue(tcs[0][0]["id"].startswith("call_"))
        args = "".join(e["function"]["arguments"] for t in tcs for e in t)
        self.assertEqual(json.loads(args), {"file_path": "/a.py", "content": body})
        self.assertFalse(any(d.get("content") for d in ds))
        self.assertEqual(chunks[-1]["choices"][0]["finish_reason"], "tool_calls")
        r = self.serve(req, self.call_text(body), per=8)  # (the fake sends in a burst: under the event-queue cap)
        self.assertEqual(r.status_code, 200, r.text[:300])
        j = r.json()["choices"][0]
        self.assertEqual(j["finish_reason"], "tool_calls")
        self.assertEqual(json.loads(j["message"]["tool_calls"][0]["function"]["arguments"]), json.loads(args))

    def test_issue12_cut_off_inside_call(self):
        text = "I will write it.\n" + self.call_text("x = 1\n" * 500)[:1500]
        req = {**CHAT, "enable_thinking": False, "tools": self.WRITE}
        _, chunks, ds = self.stream(req, text, why="length", per=4)
        fin = chunks[-1]
        self.assertEqual(fin["choices"][0]["finish_reason"], "length")
        diag = fin["inferd"]["incomplete_tool_call"]
        self.assertEqual((diag["name"], diag["index"], diag["finish_reason"]), ("Write", 0, "length"))
        content = "".join(d.get("content") or "" for d in ds)
        self.assertNotIn("<tool_call>", content)
        self.assertNotIn("<parameter", content)
        args = "".join(e["function"]["arguments"] for d in ds for e in d.get("tool_calls", []))
        with self.assertRaises(ValueError):
            json.loads(args)
        ch = self.serve(req, text, why="length").json()["choices"][0]
        self.assertEqual(ch["finish_reason"], "length")
        self.assertNotIn("tool_calls", ch["message"])
        self.assertEqual(ch["message"]["content"], "I will write it.")
        d = ch["inferd"]["incomplete_tool_call"]
        self.assertEqual((d["name"], d["finish_reason"]), ("Write", "length"))
        self.assertTrue(d["arguments"].startswith('{"file_path": "/a.py", "content": "x = 1'))

    def test_issue12_keepalive_while_silent(self):
        old, S.SSE_KEEPALIVE = S.SSE_KEEPALIVE, 0.05
        try:
            raw, _, ds = self.stream({**CHAT, "enable_thinking": False}, "hello", delay=0.3)
        finally:
            S.SSE_KEEPALIVE = old
        self.assertIn(": keep-alive\n\n", raw)
        self.assertEqual("".join(d.get("content") or "" for d in ds), "hello")


class RequestStages(unittest.TestCase):  # issue #13: GET /v1/requests shows where a request is, without the engine
    def test_stage_while_engine_holds_it_and_cleanup(self):
        async def main():
            eng, fake = fresh()
            fake.gen_gate = asyncio.Event()
            async with client() as c:
                t = asyncio.create_task(c.post("/v1/chat/completions", json={**CHAT, "enable_thinking": False}))
                await settle()
                r = (await c.get("/v1/requests")).json()
                self.assertEqual(len(r["requests"]), 1, r)
                q = r["requests"][0]
                self.assertEqual(q["stage"], "submitted")
                self.assertTrue({"prepared", "lock_wait", "locked", "written", "submitted"} <= set(q["stages"]), q)
                self.assertIn("event_loop_lag_max_s", r)
                fake.gen_gate.set()
                self.assertEqual((await t).status_code, 200)
                await settle()
                self.assertEqual((await c.get("/v1/requests")).json()["requests"], [])
                # streamed: in flight until the stream ends
                r = await c.post("/v1/chat/completions", json={**CHAT, "enable_thinking": False, "stream": True})
                self.assertEqual(r.status_code, 200)
                await settle()
                self.assertEqual((await c.get("/v1/requests")).json()["requests"], [])
                # refused before the engine: no leftover trace
                await c.post("/v1/chat/completions", json={**CHAT, "max_tokens": -5})
                self.assertEqual((await c.get("/v1/requests")).json()["requests"], [])
        run(main())


class EngineFrames(unittest.TestCase):  # issue #13: a large frame (image embeds) must not cost S^2 on the event loop
    def test_frames_are_memoryviews(self):
        async def main():
            eng, fake = fresh()
            q = await eng.submit(1, {"tokens": [1, 2], "embeds": "QUJD"})
            await eng.cancel(1)
            await settle()
            return fake.written_types
        types_ = run(main())
        self.assertTrue(types_ and all(t is memoryview for t in types_), types_)

    def test_large_frame_behind_a_pending_write(self):
        # Real Unix socket (macOS: ~8 KiB per send). The earlier write still in the transport makes asyncio queue the
        # frame as the caller's object; as bytes, 96 MiB took 10.5 s of memmove (quadratic; M6), as a memoryview ~0.1 s.
        mib = 96
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        got = []

        def drain():
            n = 0
            while chunk := b.recv(1 << 20):
                n += chunk.count(b"\n")
                if n == 2:
                    break
            got.append(n)
        import threading
        th = threading.Thread(target=drain)
        th.start()

        async def main():
            eng = S.Engine()
            _, eng.writer = await asyncio.open_unix_connection(sock=a)
            eng.writer.write(b"x" * (64 << 10) + b"\n")  # an earlier frame, not yet sent
            t = time.perf_counter()
            q = await eng.submit(2, {"tokens": [1], "embeds": "A" * (mib << 20)})
            while eng.writer.transport.get_write_buffer_size():
                await asyncio.sleep(0.001)
            dt = time.perf_counter() - t
            eng.writer.close()
            return dt
        dt = run(main())
        th.join(10)
        b.close()
        self.assertEqual(got, [2])
        self.assertLess(dt, 5.0, f"{mib} MiB frame took {dt:.1f} s")

    # ---- issue #24: image rows go into the frame without becoming Python strings, and the frame's memory comes back
    def test_embeds_frame_is_the_json_line(self):
        import base64
        rnd = random.Random(24)
        cases = [(), (b"",), (b"a",), (b"ab",), (b"abc",), (b"a", b"b"), (b"ab", b"cd"), (b"a", b"", b"bc", b"defg"),
                 tuple(rnd.randbytes(n) for n in (5, 1, 7, 2, 3 * 24576 + 1, 24575, 2, 100001)),
                 (bytearray(rnd.randbytes(1000)), memoryview(rnd.randbytes(77)))]
        for chunks in cases:
            raw = b"".join(bytes(c) for c in chunks)
            for extra in ({}, {"mrope": [1, 2, 3], "rope_delta": -4},
                          {"stop": ['"embeds": "x"', "é", "\u2028"], "max_tokens": 5}):
                body = {"tokens": [248045, 7, 250001], "embeds": S.Embeds(chunks), **extra, "op": "gen", "id": 9}
                want = (json.dumps(dict(body, embeds=base64.b64encode(raw).decode())) + "\n").encode()
                got = S._frame(body)
                self.assertIs(type(got), memoryview)
                self.assertEqual(bytes(got), want, (len(raw), extra))
                self.assertEqual(len(S.Embeds(chunks)), len(base64.b64encode(raw)))
        self.assertEqual(len(S.Embeds(b"abcd")), 8)  # one bytes object is one chunk
        self.assertEqual(json.loads(bytes(S._frame({"tokens": [1], "embeds": S.Embeds(b"abcd")})))["embeds"], "YWJjZA==")

    def test_embeds_frame_through_a_real_socket(self):
        import base64, hashlib, threading
        rows = tuple(os.urandom(1 << 20) + bytes([i]) for i in range(48))  # 48 MiB of rows, chunks not multiples of 3
        a, b = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        got = []

        def drain():
            parts, n = [], 0
            while chunk := b.recv(1 << 20):
                parts.append(chunk)
                n += chunk.count(b"\n")
                if n == 2:
                    break
            got.append(b"".join(parts))
        th = threading.Thread(target=drain)
        th.start()

        async def main():
            eng = S.Engine()
            _, eng.writer = await asyncio.open_unix_connection(sock=a)
            eng.writer.write(b"x" * (64 << 10) + b"\n")  # an earlier frame, not yet sent
            t = time.perf_counter()
            await eng.submit(2, {"tokens": [1], "embeds": S.Embeds(rows)})
            while eng.writer.transport.get_write_buffer_size():
                await asyncio.sleep(0.001)
            dt = time.perf_counter() - t
            eng.writer.close()
            return dt
        dt = run(main())
        th.join(20)
        b.close()
        line = json.loads(got[0].split(b"\n")[1])
        self.assertEqual((line["op"], line["id"], line["tokens"]), ("gen", 2, [1]))
        self.assertEqual(hashlib.sha256(base64.b64decode(line["embeds"], validate=True)).digest(),
                         hashlib.sha256(b"".join(rows)).digest())
        self.assertLess(dt, 5.0, f"a 64 MiB frame took {dt:.1f} s")

    def test_large_frames_are_built_one_at_a_time(self):
        """With the engine not taking writes, waiting requests must not each hold a finished frame."""
        built, orig = [], S._frame

        def counting(obj):
            if isinstance(obj.get("embeds"), S.Embeds):
                built.append(obj["id"])
            return orig(obj)

        async def main():
            eng, fake = fresh()
            fake.drain_gate = asyncio.Event()
            rows = S.Embeds((b"r" * (3 << 20), b"s" * (3 << 20)))  # 8 MiB of base64: above _FRAME_OFFLOOP
            tasks = [asyncio.create_task(eng.submit(10 + i, {"tokens": [1], "embeds": rows})) for i in range(4)]
            for _ in range(200):
                await asyncio.sleep(0.01)
                if built:
                    break
            await asyncio.sleep(0.2)
            held = list(built)
            fake.drain_gate.set()
            await asyncio.gather(*tasks)
            return held, [m["id"] for m in fake.ops if m["op"] == "gen"], {len(m["embeds"]) for m in fake.ops if m["op"] == "gen"}
        S._frame = counting
        try:
            held, sent, sizes = run(main())
        finally:
            S._frame = orig
        self.assertEqual(held, [10])  # the three behind the lock had built nothing yet
        self.assertEqual(sorted(sent), [10, 11, 12, 13])
        self.assertEqual(sizes, {8 << 20})

    @unittest.skipUnless(sys.platform == "darwin", "the footprint counter is macOS's")
    def test_frame_memory_is_returned(self):
        import ctypes

        def footprint():
            buf = (ctypes.c_uint64 * 64)()
            ctypes.CDLL("/usr/lib/libproc.dylib").proc_pid_rusage(os.getpid(), 2, buf)
            return int(buf[9])  # ri_phys_footprint
        rows = S.Embeds(tuple(os.urandom(1 << 20) for _ in range(48)))  # 48 MiB of rows -> a 64 MiB frame
        S._frame({"tokens": [1], "embeds": rows}).release()
        before = footprint()
        for i in range(12):
            f = S._frame({"tokens": list(range(1000)), "embeds": rows, "id": i})
            self.assertEqual(len(f), len(rows) + len(json.dumps({"tokens": list(range(1000)), "embeds": "", "id": i})) + 1)
            f.release()
            del f
        grown = footprint() - before
        # twelve 64 MiB frames built and dropped: the old path (bytes -> base64 str -> JSON str -> bytes) left hundreds
        # of MiB of freed malloc blocks in the footprint on macOS 27; the mapped frame leaves nothing
        self.assertLess(grown, 16 << 20, f"footprint grew by {grown >> 20} MiB over 12 frames")

    def test_stalled_reader_cancelled_slow_reader_kept(self):
        S.LIM.client_stall = 0.3

        async def main():
            eng, fake = fresh()
            stalled = await eng.submit(3, {"tokens": [1]})
            slow = await eng.submit(4, {"tokens": [1]})
            for i in range(12):  # 0.6 s of events; the slow reader takes one every 0.05 s, the stalled one none
                fake.send({"id": 3, "t": [i]})
                fake.send({"id": 4, "t": [i]})
                await asyncio.sleep(0.05)
                if not slow.empty():
                    slow.get_nowait()
            await settle()
            return eng, fake, stalled, slow
        try:
            eng, fake, stalled, slow = run(main())
        finally:
            S.LIM.client_stall = 300.0
        ev = stalled.get_nowait()
        self.assertTrue(ev["done"].startswith("error: client too slow (no event read"), ev)
        self.assertIn(3, fake.cancelled)
        self.assertNotIn(4, fake.cancelled)
        self.assertNotIn(3, eng.fed)
        self.assertIn(4, eng.queues)


class InboxOverload(unittest.TestCase):  # the engine's full inbox: 503 + Retry-After (was 500), streamed: error code
    def test_overloaded(self):
        msg = "error: overloaded: the engine's request inbox is full (INFERD_INBOX_MIB)"

        async def main(stream):
            eng, fake = fresh()

            async def handle(m):
                if m["op"] == "gen":
                    fake.send({"id": m["id"], "done": msg, "p": 0, "c": 0, "cached": 0})
            fake.handle = handle
            async with client() as c:
                return await c.post("/v1/chat/completions", json={**CHAT, "enable_thinking": False, "stream": stream})
        r = run(main(False))
        self.assertEqual(r.status_code, 503, r.text)
        self.assertEqual(r.json()["error"]["code"], "server_overloaded")
        self.assertIn("Retry-After", r.headers)
        r = run(main(True))
        ev = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
        self.assertEqual(ev[-1]["error"]["code"], "server_overloaded")


class ContextTooLong(unittest.TestCase):  # q4-gap 16 Dec: the engine's refusals of a prompt it cannot hold (over max_ctx,
    # or longer than the whole KV pool) are context_length_exceeded / invalid_request_error in a JSON body (400) and in a
    # stream's error event alike; the engine's message is kept. Other 400s keep engine_error.
    MSGS = ("error: context too long",
            "error: context too long (the prompt is 15436 tokens; this server's KV pool holds 11968)")

    def ask(self, msg, path, body):
        async def main():
            eng, fake = fresh()

            async def handle(m):
                if m["op"] == "gen":
                    fake.send({"id": m["id"], "done": msg, "p": 0, "c": 0, "cached": 0})
            fake.handle = handle
            async with client() as c:
                return await c.post(path, json=body)
        return run(main())

    def test_json_and_stream(self):
        for msg in self.MSGS:
            # (/v1/completions takes the same branch; the stub tokenizer cannot serve it here: ctxerr run 2107 has it live)
            for path, body in (("/v1/chat/completions", {**CHAT, "enable_thinking": False}),):
                r = self.ask(msg, path, body)
                self.assertEqual(r.status_code, 400, r.text)
                e = r.json()["error"]
                self.assertEqual((e["type"], e["code"], e["message"]), ("invalid_request_error", "context_length_exceeded", msg))
            r = self.ask(msg, "/v1/chat/completions", {**CHAT, "enable_thinking": False, "stream": True})
            ev = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
            e = ev[-1]["error"]
            self.assertEqual((e["type"], e["code"], e["message"]), ("invalid_request_error", "context_length_exceeded", msg))

    def test_other_400_unchanged(self):
        r = self.ask("error: bad request: json_schema too deep", "/v1/chat/completions", {**CHAT, "enable_thinking": False})
        self.assertEqual(r.status_code, 400, r.text)
        self.assertEqual(r.json()["error"]["code"], "engine_error")



# ------------------------------------------------------------------------------------------------ 0.5.4 scoped keys
READ_K, MET_K, ADM_K, DEF_K = "r" * 20 + "1", "m" * 20 + "2", "a" * 20 + "3", "d" * 32


def keys_file(text, mode=0o600):
    d = tempfile.mkdtemp()
    path = os.path.join(d, "keys")
    with open(path, "w") as f:
        f.write(text)
    os.chmod(path, mode)
    return path


KEYS_TEXT = f"""# id scopes secret
agent-1 read {READ_K}
prom metrics {MET_K}
ops admin {ADM_K}
"""


class ScopedKeys(unittest.TestCase):
    def setUp(self):
        self.keys = S.Keys(keys_file(KEYS_TEXT))
        self.keys.reload("loaded")
        S.KEYS, S.API_KEY = self.keys, DEF_K

    def tearDown(self):
        S.KEYS, S.API_KEY, S.AUDIT = None, None, None

    async def matrix(self, c):
        calls = [("GET", "/health"), ("GET", "/v1/models"), ("POST", "/v1/chat/completions"), ("POST", "/tokenize"),
                 ("GET", "/metrics"), ("GET", "/v1/contexts"), ("GET", "/v1/sessions"), ("GET", "/v1/cache"),
                 ("GET", "/v1/requests"), ("DELETE", "/v1/sessions/x"), ("POST", "/v1/contexts")]
        out = {}
        for name, k in (("none", None), ("read", READ_K), ("metrics", MET_K), ("admin", ADM_K), ("default", DEF_K)):
            h = {"authorization": "Bearer " + k} if k else {}
            row = []
            for m, p in calls:
                body = {"/v1/chat/completions": CHAT, "/tokenize": {"prompt": "hi"},
                        "/v1/contexts": {"name": "c1", "system": "s"}}.get(p)
                r = await c.request(m, p, headers=h, json=body)
                row.append(r.status_code)
                if r.status_code == 403:
                    self.assertEqual(r.json()["error"]["code"], "insufficient_scope")
            out[name] = row
        return out

    def test_scope_matrix(self):
        async def main():
            fresh()
            async with client() as c:
                return await self.matrix(c)
        m = run(main())
        self.assertEqual(m["none"], [401] * 11)
        self.assertEqual(m["read"], [200, 200, 200, 200] + [403] * 7)
        self.assertEqual(m["metrics"], [200, 403, 403, 403, 200] + [403] * 6)
        self.assertEqual(m["admin"], [200] * 11)
        self.assertEqual(m["default"], [200] * 11)  # INFERD_API_KEY: full access, as before 0.5.4

    def test_read_key_launches_from_context_and_names_sessions(self):
        async def main():
            fresh()
            async with client() as c:
                a = {"authorization": "Bearer " + ADM_K}
                self.assertEqual((await c.post("/v1/contexts", headers=a, json={"name": "kb", "system": "s"})).status_code, 200)
                r = await c.post("/v1/chat/completions", headers={"authorization": "Bearer " + READ_K},
                                 json={**CHAT, "inferd": {"context": "kb", "session": "agent-1"}})
                return r.status_code
        self.assertEqual(run(main()), 200)

    def test_revoke_without_restart(self):
        async def main(k):
            fresh()
            async with client() as c:
                return (await c.get("/v1/models", headers={"authorization": "Bearer " + k})).status_code
        self.assertEqual(run(main(READ_K)), 200)
        with open(self.keys.path, "w") as f:  # the read key's line deleted
            f.write(KEYS_TEXT.replace(f"agent-1 read {READ_K}\n", ""))
        self.keys.checked = 0.0  # the once-a-second stat check is due
        self.assertEqual(run(main(READ_K)), 401)
        self.assertEqual(run(main(ADM_K)), 200)

    def test_sighup_reload_and_fail_closed(self):
        with open(self.keys.path, "w") as f:
            f.write("ops admin short\n")  # invalid: every key in the file is refused
        self.keys.reload("reloaded (SIGHUP)")
        self.assertIn("16+", self.keys.error)

        async def main(k):
            fresh()
            async with client() as c:
                return (await c.get("/v1/contexts", headers={"authorization": "Bearer " + k})).status_code
        self.assertEqual(run(main(ADM_K)), 401)
        self.assertEqual(run(main(DEF_K)), 200)  # INFERD_API_KEY is unaffected
        with open(self.keys.path, "w") as f:
            f.write(KEYS_TEXT)
        self.keys.reload("reloaded (SIGHUP)")
        self.assertIsNone(self.keys.error)
        self.assertEqual(run(main(ADM_K)), 200)

    def test_file_checks(self):
        for text, mode, want in ((KEYS_TEXT, 0o644, "chmod 600"), ("a read\n", 0o600, "expected"),
                                 (f"a write {READ_K}\n", 0o600, "scopes"), (f"default read {READ_K}\n", 0o600, "key id"),
                                 (f"a read {READ_K}\nb admin {READ_K}\n", 0o600, "duplicate"),
                                 (f"a read {DEF_K}\n", 0o600, "duplicate")):
            with self.assertRaises(ValueError) as cm:
                S.Keys(keys_file(text, mode)).parse()
            self.assertIn(want, str(cm.exception))
        k = S.Keys(keys_file(f"# c\n\n  x.y:z read,metrics {READ_K}  \n"))
        self.assertEqual([(i, sorted(sc)) for _, i, sc in k.parse()], [("x.y:z", ["metrics", "read"])])

    def test_audit_log_has_key_id_never_secret(self):
        import io
        S.AUDIT = io.StringIO()

        async def main():
            fresh()
            async with client() as c:
                await c.get("/v1/models", headers={"authorization": "Bearer " + READ_K, "x-request-id": "req-9"})
                await c.get("/v1/cache", headers={"authorization": "Bearer " + READ_K})
                await c.get("/v1/models", headers={"authorization": "Bearer wrong-wrong-wrong-wrong"})
        run(main())
        lines = [json.loads(l) for l in S.AUDIT.getvalue().splitlines()]
        self.assertEqual([(l["key"], l["path"], l["status"]) for l in lines],
                         [("agent-1", "/v1/models", 200), ("agent-1", "/v1/cache", 403), (None, "/v1/models", 401)])
        self.assertEqual(lines[0]["request_id"], "req-9")
        self.assertNotIn(READ_K, S.AUDIT.getvalue())
        self.assertNotIn("wrong-wrong", S.AUDIT.getvalue())

    def test_startup(self):
        env = {k: v for k, v in os.environ.items() if k not in ("INFERD_API_KEY", "INFERD_API_KEYS_FILE")}
        cmd = [sys.executable, os.path.join(HERE, "serve.py"), "--model", "/nonexistent", "--host", "0.0.0.0"]
        p = subprocess.run(cmd, capture_output=True, text=True, env={**env, "INFERD_API_KEYS_FILE": self.keys.path},
                           timeout=120)
        self.assertNotIn("is not loopback", p.stderr)  # a keys file with keys is enough off loopback
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120,
                           env={**env, "INFERD_API_KEYS_FILE": keys_file(KEYS_TEXT, 0o640)})
        self.assertNotEqual(p.returncode, 0)
        self.assertIn("INFERD_API_KEYS_FILE", p.stderr)


# ------------------------------------------------------------------------------------------------ 0.5.4 list paging
class ListPaging(unittest.TestCase):
    def test_contexts(self):
        async def main():
            fresh()
            async with client() as c:
                for n in ("e", "a", "d", "b", "c"):
                    self.assertEqual((await c.post("/v1/contexts", json={"name": n, "system": "s"})).status_code, 200)
                full = (await c.get("/v1/contexts")).json()
                pages, after = [], None
                while True:
                    r = (await c.get("/v1/contexts", params={"limit": 2, **({"after": after} if after else {})})).json()
                    pages.append(([d["id"] for d in r["data"]], r["has_more"]))
                    if not r["has_more"]:
                        break
                    after = r["last_id"]
                gone = (await c.get("/v1/contexts", params={"after": "bb"})).json()  # a cursor that never existed
                bad = [(await c.get("/v1/contexts", params=p)).status_code
                       for p in ({"limit": 0}, {"limit": "x"}, {"limit": 10001}, {"after": "a b"})]
                return full, pages, gone, bad
        full, pages, gone, bad = run(main())
        self.assertEqual([d["id"] for d in full["data"]], ["a", "b", "c", "d", "e"])  # no parameters: everything
        self.assertEqual((full["has_more"], full["first_id"], full["last_id"]), (False, "a", "e"))
        self.assertIn("cache", full)
        self.assertEqual(pages, [(["a", "b"], True), (["c", "d"], True), (["e"], False)])
        self.assertEqual([d["id"] for d in gone["data"]], ["c", "d", "e"])
        self.assertEqual(bad, [400] * 4)

    def test_sessions(self):
        async def main():
            fresh()
            async with client() as c:
                for i in range(7):
                    r = await c.post("/v1/chat/completions", json={**CHAT, "inferd": {"session": f"agent-{i}"}})
                    self.assertEqual(r.status_code, 200)
                full = (await c.get("/v1/sessions")).json()
                p1 = (await c.get("/v1/sessions", params={"limit": 4})).json()
                p2 = (await c.get("/v1/sessions", params={"limit": 4, "after": p1["last_id"]})).json()
                empty = (await c.get("/v1/sessions", params={"after": "zzz"})).json()
                return full, p1, p2, empty
        full, p1, p2, empty = run(main())
        ids = [f"agent-{i}" for i in range(7)]
        self.assertEqual([d["id"] for d in full["data"]], ids)
        self.assertEqual(full["data"][0]["in_flight"], 0)
        self.assertEqual(([d["id"] for d in p1["data"]], p1["has_more"]), (ids[:4], True))
        self.assertEqual(([d["id"] for d in p2["data"]], p2["has_more"]), (ids[4:], False))
        self.assertEqual((empty["data"], empty["has_more"], empty["first_id"]), ([], False, None))


# ------------------------------------------------------------------------------- 0.7.4: the vision tower's load state
class VisionTower(unittest.TestCase):
    """A failed tower load: 503 with Retry-After and the reason (not a 500), no new attempt inside the back-off, a
    retry after it; GET /health reports the state."""
    IMG = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}}, {"type": "text", "text": "colour?"}]}]}

    def setUp(self):
        self.vis = sys.modules["vision"]
        self.calls = [0]
        self.fail = [1]

        class Tower:
            needs_render = False

            def prepare(_self, msgs, tools=None, **kw):
                return [1, 2, 3], b"", None, None

        def load_vision(model, encode=None):
            self.calls[0] += 1
            if self.fail[0] > 0:
                self.fail[0] -= 1
                raise RuntimeError("[metal::malloc] Resource limit exceeded")
            return Tower()
        sys.modules["vision"] = types.SimpleNamespace(has_images=lambda m: True, load_vision=load_vision)
        S._vision, S.TOWER = None, S._Tower()
        self.backoff = S._VISION_BACKOFF

    def tearDown(self):
        sys.modules["vision"] = self.vis
        S._vision, S.TOWER, S._VISION_BACKOFF = None, S._Tower(), self.backoff

    def test_failed_load_is_503_with_reason_then_retried(self):
        S._VISION_BACKOFF = (0.3,)

        async def main():
            eng, fake = fresh()
            async with client() as c:
                r1 = await c.post("/v1/chat/completions", json=self.IMG)
                r2 = await c.post("/v1/chat/completions", json=self.IMG)  # inside the back-off: no new attempt
                h = (await c.get("/health")).json()
                return r1, r2, h
        r1, r2, h = run(main())
        self.assertEqual(r1.status_code, 503)
        self.assertIn("Resource limit exceeded", r1.json()["error"]["message"])
        self.assertIn("next load attempt", r1.json()["error"]["message"])
        self.assertEqual(r1.json()["error"]["code"], "vision_unavailable")
        self.assertTrue(int(r1.headers["retry-after"]) >= 1)
        self.assertEqual(r2.status_code, 503)
        self.assertEqual(self.calls[0], 1)
        self.assertEqual(h["vision"]["state"], "retrying")
        self.assertEqual(h["vision"]["failed_attempts"], 1)
        time.sleep(0.35)
        S.vision()  # past the back-off: the next image request loads it
        self.assertEqual((self.calls[0], S.TOWER.state, S.TOWER.attempts), (2, "ready", 0))

    def test_no_adapter_is_400_and_remembered(self):
        def none(model, encode=None):
            self.calls[0] += 1
            raise ValueError("images are not supported for model_type 'x'")
        sys.modules["vision"].load_vision = none
        for _ in range(2):
            with self.assertRaises(ValueError):
                S.vision()
        self.assertEqual((self.calls[0], S.TOWER.view()["state"]), (1, "unsupported"))

    def test_health_before_any_image(self):
        async def main():
            eng, fake = fresh()
            async with client() as c:
                return (await c.get("/health")).json()
        self.assertEqual(run(main())["vision"], {"state": "off", "failed_attempts": 0})


if __name__ == "__main__":
    unittest.main()
