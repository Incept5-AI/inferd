# thinking_budget (lane thinkstop, 19 Dec 2026): the request field -> the engine's "think_budget" {at, end, force}, and the
# report back (usage.completion_tokens_details.reasoning_tokens, inferd.thinking_budget). Imports the real serve.py with a
# stub tokenizer that has <think> / </think> tokens, over a fake engine that applies the budget as the engine does
# (src/core/logits_proc.h: from output index `at`, the forced ids until the end token). No engine, no model.
#   python3 frontend/test_thinking_budget.py      (needs fastapi, httpx, jinja2: the front end's environment)
import asyncio, json, os, sys, tempfile, types, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
OPEN, END = 999, 1000


class StubTok:
    """Characters are tokens (id = code point), plus <think> = 999 and </think> = 1000; a ChatML-like template whose
    generation prompt opens a think block when thinking is on."""

    def apply_chat_template(self, msgs, tools=None, add_generation_prompt=False, tokenize=False, **kw):
        out = "".join(f"<|im_start|>{m['role']}\n{m.get('content') or ''}<|im_end|>\n" for m in msgs)
        if add_generation_prompt:
            out += "<|im_start|>assistant\n" + ("<think>" if kw.get("enable_thinking", True) else "<think></think>")
        return out

    def encode(self, s, add_special_tokens=False):
        ids, i = [], 0
        while i < len(s):
            for tag, t in (("<think>", OPEN), ("</think>", END)):
                if s.startswith(tag, i):
                    ids.append(t)
                    i += len(tag)
                    break
            else:
                ids.append(ord(s[i]))
                i += 1
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join("<think>" if i == OPEN else "</think>" if i == END else chr(i) for i in ids)

    def convert_tokens_to_ids(self, t):
        return {"<think>": OPEN, "</think>": END, "<|im_end|>": 2}.get(t, 7)

    def convert_ids_to_tokens(self, ids):
        return [self.decode([i]) for i in ids]

    def get_vocab(self):
        return {"<|im_end|>": 2, "<think>": OPEN, "</think>": END}

    def __len__(self):
        return 1 << 16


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

THINK, ANSWER = [ord("x")] * 300, [ord(c) for c in "Answer: B"]


class FakeInferd:
    """The engine end of the socket: a reply that thinks for 300 tokens, then answers. A request with think_budget gets
    the forced ids from output index `at` on, as the engine forces them, then the answer."""

    def __init__(self):
        self.reader, self.gens = asyncio.StreamReader(), []

    def write(self, data):
        for line in bytes(data).decode().splitlines():
            m = json.loads(line)
            asyncio.get_running_loop().create_task(self.handle(m))

    async def drain(self):
        pass

    def is_closing(self):
        return False

    def send(self, ev):
        self.reader.feed_data((json.dumps(ev) + "\n").encode())

    async def handle(self, m):
        if m["op"] != "gen":
            return
        self.gens.append(m)
        tb = m.get("think_budget")
        out = THINK + [END] + ANSWER
        if tb and tb["at"] < len(THINK):
            out = THINK[:tb["at"]] + tb["force"] + ANSWER
        out = out[:m.get("max_tokens", 4096)]
        for t in out:
            self.send({"id": m["id"], "t": [t]})
        done = "length" if len(out) == m.get("max_tokens") else "stop"
        self.send({"id": m["id"], "done": done, "p": len(m.get("tokens", [])), "c": len(out) + (done == "stop"),
                   "cached": 0, "spec": 0})


def fresh():
    eng = S.Engine()
    fake = FakeInferd()
    eng.writer = fake
    eng.alive = True
    S.engine = eng
    S._prep_sem = None
    eng.background(eng.pump(fake.reader))
    return fake


CHAT = {"model": "m", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4096, "temperature": 0}
FORCE = S.tok.encode(S.TB_BRIDGE) + [END]


def post(body):
    async def main():
        fake = fresh()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=S.Guard(S.app)), base_url="http://t") as c:
            r = await c.post("/v1/chat/completions", json=body)
        return r, (fake.gens[-1] if fake.gens else None)
    return asyncio.run(main())


class ThinkingBudget(unittest.TestCase):
    def test_absent_and_zero_change_nothing(self):
        _, base = post(CHAT)
        self.assertNotIn("think_budget", base)
        self.assertFalse(any(k.startswith("_") for k in base), base.keys())
        for extra in ({"thinking_budget": 0}, {"thinking_budget": "0k"}, {"inferd": {"thinking_budget": 0}},
                      {"thinking_budget": None}):
            r, g = post({**CHAT, **extra})
            self.assertEqual(r.status_code, 200, r.text)
            want = dict(base)
            g = dict(g)
            want.pop("id"), g.pop("id")
            self.assertEqual(g, want, extra)  # the engine request is byte for byte the absent one
            d = r.json()
            self.assertNotIn("completion_tokens_details", d["usage"])
            self.assertNotIn("thinking_budget", d["inferd"])
            self.assertEqual(d["choices"][0]["message"]["content"], "Answer: B")

    def test_positive(self):
        r, g = post({**CHAT, "thinking_budget": 100})
        self.assertEqual(g["think_budget"], {"at": 100, "end": END, "force": FORCE})
        d = r.json()
        rep = d["inferd"]["thinking_budget"][0]
        self.assertEqual((rep["budget"], rep["cut_at"], rep["fired"]), (100, 100, True))
        self.assertEqual(rep["reasoning_tokens"], 100 + len(FORCE))
        self.assertEqual(d["usage"]["completion_tokens_details"], {"reasoning_tokens": 100 + len(FORCE)})
        msg = d["choices"][0]["message"]
        self.assertEqual(msg["content"], "Answer: B")
        self.assertTrue(msg["reasoning_content"].endswith("I have to give my final answer now.\n"), msg)
        self.assertIn("think_budget", d["inferd"]["sampling"]["processing"])

    def test_not_reached(self):  # the model ends its thinking (300 tokens) before the budget: reported, not fired
        r, g = post({**CHAT, "thinking_budget": 1000})
        self.assertEqual(g["think_budget"]["at"], 1000)
        rep = r.json()["inferd"]["thinking_budget"][0]
        self.assertEqual((rep["fired"], rep["reasoning_tokens"]), (False, 301))

    def test_negative_offset_from_the_end(self):
        r, g = post({**CHAT, "thinking_budget": -2048})
        self.assertEqual(g["think_budget"]["at"], 4096 - 2048)
        r, g = post({**CHAT, "max_tokens": 3000, "thinking_budget": "-2.5k"})
        self.assertEqual(g["think_budget"]["at"], 3000 - 2560)
        # the end is the request's own: max_context caps it below prompt + max_tokens
        r, g = post({**CHAT, "max_context": 4000, "thinking_budget": -2048})
        n_p = len(g["tokens"])
        self.assertEqual(g["think_budget"]["at"], 4000 - n_p - 2048)

    def test_answer_room_is_kept(self):
        room = 4096 - len(FORCE) - S.TB_ANSWER_MIN
        for v in (-1, -100, -1024, 100000, "200k"):  # too little room after the cut, or more than the request can generate
            r, g = post({**CHAT, "thinking_budget": v})
            self.assertEqual(r.status_code, 200, r.text)
            self.assertEqual(g["think_budget"]["at"], room, v)
        r, g = post({**CHAT, "max_tokens": 500, "thinking_budget": 100})  # no room for an answer at all: cut at once
        self.assertEqual(g["think_budget"]["at"], 0)

    def test_tiny(self):
        r, g = post({**CHAT, "thinking_budget": 1})
        self.assertEqual(g["think_budget"]["at"], 1)
        self.assertEqual(r.json()["choices"][0]["message"]["content"], "Answer: B")

    def test_string_forms_and_validation(self):
        for v, at in (("2k", 2048), ("1.5k", 1536), (" 64 ", 64), ("-2k", 4096 - 2048)):
            r, g = post({**CHAT, "thinking_budget": v})
            self.assertEqual((r.status_code, g["think_budget"]["at"]), (200, at), v)
        for v in ("abc", "1.3", 1.5, True, [1], {"n": 1}, "--2k", 10 ** 12):
            r, g = post({**CHAT, "thinking_budget": v})
            self.assertEqual(r.status_code, 400, (v, r.text))
            self.assertEqual(r.json()["error"]["param"], "thinking_budget", v)
            self.assertIsNone(g)
        r, g = post({**CHAT, "inferd": {"thinking_budget": 64}})
        self.assertEqual(g["think_budget"]["at"], 64)

    def test_ignored_without_thinking(self):
        for extra in ({"chat_template_kwargs": {"enable_thinking": False}}, {"enable_thinking": False}):
            _, base = post({**CHAT, **extra})
            r, g = post({**CHAT, **extra, "thinking_budget": 64})
            self.assertEqual(r.status_code, 200, r.text)
            g, base = dict(g), dict(base)
            g.pop("id"), base.pop("id")
            self.assertEqual(g, base)
            self.assertNotIn("thinking_budget", r.json()["inferd"])

    def test_streaming(self):
        r, g = post({**CHAT, "thinking_budget": 100, "stream": True, "stream_options": {"include_usage": True}})
        self.assertEqual(g["think_budget"]["at"], 100)
        ev = [json.loads(l[6:]) for l in r.text.splitlines() if l.startswith("data: {")]
        reasoning = "".join(c["delta"].get("reasoning_content") or "" for e in ev for c in e["choices"])
        content = "".join(c["delta"].get("content") or "" for e in ev for c in e["choices"])
        self.assertEqual(content, "Answer: B")
        self.assertTrue(reasoning.endswith("I have to give my final answer now.\n"))
        fin = [e for e in ev if any(c.get("finish_reason") for c in e["choices"])][-1]
        self.assertEqual(fin["inferd"]["thinking_budget"]["fired"], True)
        self.assertEqual(ev[-1]["usage"]["completion_tokens_details"], {"reasoning_tokens": 100 + len(FORCE)})
        r0, g0 = post({**CHAT, "stream": True, "stream_options": {"include_usage": True}})
        ev0 = [json.loads(l[6:]) for l in r0.text.splitlines() if l.startswith("data: {")]
        self.assertNotIn("completion_tokens_details", ev0[-1]["usage"])
        fin0 = [e for e in ev0 if any(c.get("finish_reason") for c in e["choices"])][-1]
        self.assertNotIn("thinking_budget", fin0["inferd"])

    def test_n_choices(self):
        r, g = post({**CHAT, "thinking_budget": 100, "n": 2, "seed": 1})
        reps = r.json()["inferd"]["thinking_budget"]
        self.assertEqual([x["fired"] for x in reps], [True, True])
        self.assertEqual(r.json()["usage"]["completion_tokens_details"]["reasoning_tokens"], 2 * (100 + len(FORCE)))


if __name__ == "__main__":
    unittest.main(verbosity=1)
