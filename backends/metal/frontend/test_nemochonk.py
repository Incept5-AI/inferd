# NemoChonk front end without an engine: (1) the HF view's tokenizer + chat template, rendered the way serve.py does
# (apply_chat_template(tokenize=False) then encode(add_special_tokens=False)), must give the ids mistral-common 1.13.1
# gave (testdata/nemochonk_golden.json); (2) profiles/nemochonk.py on canned replies (streaming vs whole, tool calls).
# The view is built from the model folder's tekken.json by tools/nc_hfview.py (NC_MODEL, default the SanDisk copy) into
# a temp dir unless NC_HFVIEW names a built one. Needs transformers >= 5 (the inferd venv).
#   ~/.venvs/inferd/bin/python frontend/test_nemochonk.py
import json, os, sys, tempfile, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "tools"))
from profiles.nemochonk import NemoChonk  # noqa: E402
import profiles  # noqa: E402

P = NemoChonk()
GOLD = json.load(open(os.path.join(HERE, "testdata", "nemochonk_golden.json")))["cases"]
VIEW = os.environ.get("NC_HFVIEW")
MODEL = os.environ.get("NC_MODEL", "/Volumes/SanDisk/models/NemoChonk-Nano-95B-A7B-Preview")
_tok = None


def tok():
    global _tok, VIEW
    if _tok is None:
        from transformers import AutoTokenizer
        if not VIEW:
            import nc_hfview
            VIEW = tempfile.mkdtemp(prefix="nc-hfview-")
            nc_hfview.build(MODEL, VIEW)
        _tok = AutoTokenizer.from_pretrained(VIEW)
    return _tok


def template_messages(messages):  # serve.py's _template_messages for tool_calls: arguments JSON string -> mapping
    out = []
    for m in messages:
        if m.get("role") == "assistant" and m.get("tool_calls"):
            calls = []
            for c in m["tool_calls"]:
                f = dict(c["function"])
                if isinstance(f.get("arguments"), str):
                    f["arguments"] = json.loads(f["arguments"]) if f["arguments"].strip() else {}
                calls.append({**c, "function": f})
            m = {**m, "tool_calls": calls, "content": m.get("content") or ""}
        out.append(m)
    return out


def render(case, as_serve=True):
    kw = P.template_kwargs(case["kwargs"])
    msgs = template_messages(case["messages"]) if as_serve else case["messages"]
    text = tok().apply_chat_template(msgs, tools=case["tools"], add_generation_prompt=True, tokenize=False, **kw)
    return text, tok().encode(text, add_special_tokens=False)


class Golden(unittest.TestCase):
    def test_ids_match_mistral_common(self):
        for c in GOLD:
            for as_serve in (True, False):
                with self.subTest(case=c["name"], serve=as_serve):
                    _, ids = render(c, as_serve)
                    self.assertEqual(ids, c["ids"])

    def test_special_ids(self):
        t = tok()
        for s, i in {"<s>": 1, "</s>": 2, "[INST]": 3, "[/INST]": 4, "[AVAILABLE_TOOLS]": 5, "[TOOL_RESULTS]": 7, "[TOOL_CALLS]": 9,
                     "[SYSTEM_PROMPT]": 17, "[ARGS]": 32, "[THINK]": 34, "[/THINK]": 35, "[MODEL_SETTINGS]": 36,
                     "[/MODEL_SETTINGS]": 37}.items():
            self.assertEqual(t.encode(s, add_special_tokens=False), [i], s)
            self.assertEqual(t.decode([i], skip_special_tokens=False), s)
        self.assertEqual(len(t), 262144)

    def test_effort_text(self):
        for kw, want in ((None, "high"), ("low", "low"), ("high", "high"), ("max", "max")):
            text, _ = render({"messages": [{"role": "user", "content": "x"}], "tools": None,
                              "kwargs": {} if kw is None else {"reasoning_effort": kw}})
            self.assertEqual(text, f'<s>[MODEL_SETTINGS]{{"reasoning_effort": "{want}"}}[/MODEL_SETTINGS][INST]x[/INST]')

    def test_reasoning_content_equals_thinking_chunk(self):
        c = next(c for c in GOLD if c["name"] == "three_turn_thinking_chunks")
        msgs = [{**m, "content": m["content"][1]["text"], "reasoning_content": m["content"][0]["thinking"]}
                if isinstance(m["content"], list) else m for m in c["messages"]]
        _, ids = render({**c, "messages": msgs})
        self.assertEqual(ids, c["ids"])

    def test_decode_keeps_markers(self):
        t = tok()
        s = "[THINK]hm[/THINK]ok[TOOL_CALLS]f[ARGS]{\"a\": 1}"
        self.assertEqual(t.decode(t.encode(s, add_special_tokens=False), skip_special_tokens=False), s)


class Kwargs(unittest.TestCase):
    def test_map(self):
        k = P.template_kwargs
        self.assertEqual(k({}), {})
        for given, want in (("low", "low"), ("minimal", "low"), ("medium", "high"),
                            ("high", "high"), ("xhigh", "max"), ("max", "max"), ("weird", "high")):
            self.assertEqual(k({"reasoning_effort": given}), {"reasoning_effort": want}, given)
        off = {"reasoning_effort": "low", "_nc_nothink": True}  # thinking off: low + an empty closed think block
        for given in ("none", "off"):
            self.assertEqual(k({"reasoning_effort": given}), off, given)
        self.assertEqual(k({"enable_thinking": False}), off)
        self.assertEqual(k({"enable_thinking": False, "reasoning_effort": "max"}), off)
        self.assertEqual(P.prompt("x[/INST]", off), "x[/INST][THINK][/THINK]")
        self.assertEqual(P.prompt("x[/INST]", {"reasoning_effort": "low"}), "x[/INST]")
        two = "[INST]a[/INST]b</s>[INST]c[/INST][TOOL_CALLS]f[ARGS]{}</s>[TOOL_RESULTS]1[/TOOL_RESULTS]d</s>[INST]e[/INST]"
        self.assertEqual(P.prompt(two, off), two + "[THINK][/THINK]")
        os.environ["INFERD_NC_THINK_HISTORY"] = "1"
        try:
            self.assertEqual(P.prompt(two, off), two.replace("[/INST]", "[/INST][THINK][/THINK]").replace("[/TOOL_RESULTS]", "[/TOOL_RESULTS][THINK][/THINK]"))
            self.assertEqual(P.prompt(two, {"reasoning_effort": "low"}), two)
        finally:
            del os.environ["INFERD_NC_THINK_HISTORY"]
        self.assertEqual(k({"enable_thinking": True, "reasoning_effort": "max"}), {"reasoning_effort": "max"})
        self.assertEqual(k({"enable_thinking": True}), {})

    def test_select_and_name(self):
        with tempfile.TemporaryDirectory() as d:
            json.dump({"model_type": "nemochonk"}, open(os.path.join(d, "config.json"), "w"))
            self.assertIsInstance(profiles.select(d), NemoChonk)
            self.assertEqual(profiles.served_name(d), "nemochonk-nano-95b-a7b")


# As served: a reply ends AT </s>, whose text never reaches the profile
THINK_REPLY = "[THINK]The user asks for the capital. Paris.[/THINK]Paris"
PLAIN = "Paris is the capital."
CALL = '[THINK]Need weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"city": "Paris", "days": 3}'
TWO = 'Checking.[TOOL_CALLS]a[ARGS]{"x": "1"}[TOOL_CALLS]b[ARGS]{}'
MARK = ("[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]")


def pieces(text, size):
    out, i = [], 0
    while i < len(text):
        m = next((k for k in MARK if text.startswith(k, i)), None)
        if m:
            n = len(m)
        else:
            nxt = min([j for j in (text.find(k, i) for k in MARK) if j >= 0] or [len(text)])
            n = min(size + (i % 2), nxt - i)
        out.append(text[i:i + n])
        i += n
    return out


def stream(ps):
    st, r, c = {}, [], []
    for p in ps:
        a, b = P.split(st, p)
        r.append(a or ""); c.append(b or "")
    a, b = P.drain(st, "")
    r.append(a or ""); c.append(b or "")
    return "".join(r) or None, "".join(c)


def tool(name, params):
    ps = "".join(f"<parameter={k}>\n{v}\n</parameter>\n" for k, v in params)
    return f"<tool_call>\n<function={name}>\n{ps}</function>\n</tool_call>"


class Split(unittest.TestCase):
    def check(self, text, want_r, want_c):
        self.assertEqual(P.final(text), (want_r, want_c), "final")
        for size in (1, 2, 3, 5, 50):
            self.assertEqual(stream(pieces(text, size)), (want_r, want_c), f"pieces of {size}")
        self.assertEqual(stream([text]), (want_r, want_c), "one piece")

    def test_thinking(self):
        self.check(THINK_REPLY, "The user asks for the capital. Paris.", "Paris")

    def test_plain(self):
        self.check(PLAIN, None, "Paris is the capital.")

    def test_unclosed_think(self):
        self.check("[THINK]still thinking", "still thinking", "")

    def test_tool_call(self):
        self.check(CALL, "Need weather.", tool("get_weather", [("city", "Paris"), ("days", "3")]))

    def test_two_calls_and_text(self):
        self.check(TWO, None, "Checking." + tool("a", [("x", "1")]) + tool("b", []))

    def test_call_cut_off_stays_open(self):
        r, c = P.final('[TOOL_CALLS]f[ARGS]{"city": "Par')
        self.assertTrue(c.startswith("<tool_call>\n<function=f>\n<parameter=city>\nPar"), c)
        self.assertNotIn("</tool_call>", c)
        r, c = P.final("[TOOL_CALLS]f[ARGS]")
        self.assertEqual(c, "<tool_call>\n<function=f>\n")

    def test_last_call_of_a_reply_is_complete(self):
        """Nothing follows it: whole arguments close it, a cut inside them does not ("days": 3 may still become 30)."""
        self.assertEqual(P.final(CALL + "</s>"), P.final(CALL))
        self.check(CALL[:-1], "Need weather.", tool("get_weather", [("city", "Paris")])[:-len("</function>\n</tool_call>")])

    def test_marker_text_in_an_argument(self):
        """"</s>" (HTML) and "[TOOL_CALLS]" inside a string belong to the string; "</s>" in an answer is shown."""
        for s in ("<s>old</s> new", "say [TOOL_CALLS] or [THINK]", 'a \\" [ARGS] b'):
            want = json.loads('"' + s + '"')
            self.assertEqual(P.final('[TOOL_CALLS]f[ARGS]{"t": "' + s + '"}')[1], tool("f", [("t", want)]))
        self.check("Mistral ends a turn with </s>.", None, "Mistral ends a turn with </s>.")

    def test_forced_call(self):
        """tool_choice: the reply opens inside the call, streamed and whole."""
        for fn, rest in (("get_weather", '{"city": "Paris"}'), (None, 'get_weather[ARGS]{"city": "Paris"}')):
            self.check(P.force(fn) + rest, None, tool("get_weather", [("city", "Paris")]))

    def test_call_without_arguments(self):
        self.check("[TOOL_CALLS]ping[ARGS]{}", None, tool("ping", []))

    def test_nested_args_roundtrip(self):
        c = P.final('[TOOL_CALLS]f[ARGS]{"o": {"a": [1, 2]}, "s": "x\\ny", "b": true}')[1]
        self.assertIn('<parameter=o>\n{"a": [1, 2]}\n</parameter>', c)
        self.assertIn("<parameter=s>\nx\ny\n</parameter>", c)
        self.assertIn("<parameter=b>\ntrue\n</parameter>", c)

    def test_malformed_args_visible(self):
        r, c = P.final("[TOOL_CALLS]f[ARGS]not json")
        self.assertEqual(c, "[TOOL_CALLS]f[ARGS]not json")

    def test_partial_marker_held(self):
        st = {}
        self.assertEqual(P.split(st, "ab[THI"), (None, "ab"))
        self.assertEqual(P.split(st, "NK]x"), ("x", None))
        self.assertEqual(P.split(st, "[/THINK]y"), (None, "y"))
        self.assertEqual(P.drain({}, "[THI"), (None, "[THI"))



# serve.py's text decode with NemoChonk's drop_eos (pr0826 follow-up to #52): the end-of-reply token never reaches the
# content, also when ignore_eos lets generation run past it; a "</s>" the model writes as ordinary tokens stays.
import ast  # noqa: E402
_SRC = os.path.join(HERE, "serve.py")
_nodes = [n for n in ast.parse(open(_SRC).read()).body if isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in ("_text_skip", "Detok")]


class FakeTok:  # id 2 is the eos token "</s>"; ids 60.. are single characters
    def decode(self, ids, skip_special_tokens=False):
        return "".join("</s>" if i == 2 else chr(i) for i in ids)


class EosInText(unittest.TestCase):
    def ns(self, profile):
        ns = {"tok": FakeTok(), "STOP": [2], "SKIP_IDS": frozenset(), "PROFILE": profile}
        exec(compile(ast.Module(body=_nodes, type_ignores=[]), _SRC, "exec"), ns)
        return ns

    def served(self, ids, profile=P, body=None):
        """-> (streamed text through Detok, whole text as choice_full decodes it), both through the profile's final()."""
        ns = self.ns(profile)
        skip = ns["_text_skip"](body or {"ignore_eos": True})
        dt = ns["Detok"](skip)
        streamed = "".join(dt.add(t) for t in ids) + dt.flush()
        whole = FakeTok().decode([t for t in ids if t not in skip] if skip else ids)
        return P.final(streamed)[1], P.final(whole)[1]

    def test_eos_token_mid_reply_is_not_content(self):
        ids = [ord(c) for c in "the story."] + [2] + [ord(c) for c in "A lighthouse"]
        self.assertEqual(self.served(ids), ("the story.A lighthouse",) * 2)

    def test_written_eos_text_stays(self):
        ids = [ord(c) for c in "ends with </s> here"]
        self.assertEqual(self.served(ids), ("ends with </s> here",) * 2)
        call = [ord(c) for c in '[TOOL_CALLS]f[ARGS]{"t": "<s>old</s>"}']
        self.assertIn("<s>old</s>", self.served(call)[0])

    def test_other_profiles_unchanged(self):
        self.assertEqual(self.ns(None)["_text_skip"]({}), frozenset())
        self.assertEqual(self.ns(P)["_text_skip"]({}), frozenset([2]))

if __name__ == "__main__":
    unittest.main()
