# Muse Glimmer front-end profile (frontend/profiles/glimmer.py) on canned replies: the ATEM channels (to=self ->
# reasoning, to=user / commentary -> content, to=<tool> -> serve.py's tool-call markup), streaming split at every piece
# boundary vs the non-streaming split, calls cut off by max_tokens, the reasoning_effort map and the served name.
# stdlib unittest; no engine, no model.  python3 frontend/test_glimmer_profile.py
# The canned replies are the shapes Muse Glimmer 1.5 (Avifenesh INT4 MLX build) produced on inferd 0.8.1 rc.3
# (results/glimmer15-2026-12-19/raw/runs/gprobe-*.json) and the ones its chat template renders for tool calls.
import ast, json, math, os, re, sys, tempfile, unittest, uuid

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from profiles.glimmer import Glimmer, atem_to_markup  # noqa: E402
import profiles  # noqa: E402

P = Glimmer()
MARK = ("<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>")
REPLY = (" to=self<|message|>What is capital of France? Answer with one word.\n\nWe need answer one word: Paris<|eom|>"
         "<|start|>assistant to=user<|message|>Paris<|eot|>")


def call_msg(name, params):
    ps = "".join(f'<atem:parameter name="{k}">{v}</atem:parameter>\n' for k, v in params.items())
    return (f"<|start|>assistant to={name}<|message|><atem:function_calls>\n<atem:invoke name=\"{name}\">\n{ps}"
            "</atem:invoke>\n</atem:function_calls>")


TOOL = (" to=self<|message|>Need the weather.<|eom|>"
        "<|start|>assistant to=commentary<|message|>Checking the weather.<|eom|>"
        + call_msg("get_weather", {"city": "Paris", "days": "3"}) + "<|eom|>"
        + call_msg("get_time", {"tz": "Europe/Paris", "opts": '{"fmt": "24h"}'}) + "<|eot|>")


def pieces(text):
    """Split like a detokenizer: special tokens whole, other text in 1-3 character pieces."""
    out, i = [], 0
    while i < len(text):
        m = next((k for k in MARK if text.startswith(k, i)), None)
        if m:
            n = len(m)
        else:
            nxt = min([j for j in (text.find(k, i) for k in MARK) if j >= 0] or [len(text)])
            n = min(1 + (i % 3), nxt - i)
        out.append(text[i:i + n])
        i += n
    return out


def stream(text):
    st, r, c = {}, [], []
    for p in pieces(text):
        a, b = P.split(st, p)
        r.append(a or ""); c.append(b or "")
    a, b = P.drain(st, "")
    r.append(a or ""); c.append(b or "")
    return ("".join(r) or None), "".join(c)


_SRC = os.path.join(HERE, "serve.py")
_WANT = {"TOOL_OPEN", "_param_types", "_param_type", "_schema_types", "_json_type", "_coerce_param", "_held", "ToolDialect", "_DSML", "TOOL_DIALECTS", "ToolStream"}
_nodes = [n for n in ast.parse(open(_SRC).read()).body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in _WANT)
          or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in _WANT for t in n.targets))]
_ns = {"re": re, "json": json, "uuid": uuid, "ast": ast, "math": math}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), _SRC, "exec"), _ns)
ToolStream = _ns["ToolStream"]
TOOLS = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {
            "city": {"type": "string"}, "days": {"type": "integer"}}}}},
         {"type": "function", "function": {"name": "get_time", "parameters": {"type": "object", "properties": {
             "tz": {"type": "string"}, "opts": {"type": "object"}}}}}]


def calls(content):
    ts = ToolStream(TOOLS, dialect=_ns["TOOL_DIALECTS"]["qwen"])
    evs = ts.feed(content) + ts.finish()
    return ts, "".join(e[1] for e in evs if e[0] == "content")


class Channels(unittest.TestCase):
    def test_reasoning_and_answer(self):
        r, c = P.final(REPLY)
        self.assertEqual(c, "Paris")
        self.assertTrue(r.startswith("What is capital of France?") and r.endswith("Paris"))
        self.assertNotIn("<|", r + c)
        self.assertEqual(stream(REPLY), (r, c))

    def test_several_self_and_user_messages(self):
        text = (" to=self<|message|>A<|eom|><|start|>assistant to=self<|message|>B<|eom|>"
                "<|start|>assistant to=commentary<|message|>one<|eom|><|start|>assistant to=user<|message|>two<|eot|>")
        self.assertEqual(P.final(text), ("A\n\nB", "one\n\ntwo"))
        self.assertEqual(stream(text), ("A\n\nB", "one\n\ntwo"))

    def test_no_header_is_content(self):
        self.assertEqual(P.final("Hello there."), (None, "Hello there."))
        self.assertEqual(stream("Hello there.<|eot|>"), (None, "Hello there."))

    def test_thinking_off_reply(self):  # the reply opens inside the user message: content at once, as it streams
        self.assertEqual(P.final("left: red, right: blue<|eot|>"), (None, "left: red, right: blue"))
        st = {}
        self.assertEqual(P.split(st, "left"), (None, "left"))
        self.assertEqual(stream("toast is ready<|eot|>"), (None, "toast is ready"))  # "to" then "ast": not a header

    def test_cut_off_in_reasoning(self):  # max_tokens inside to=self: all reasoning, no answer
        r, c = P.final(" to=self<|message|>thinking about it")
        self.assertEqual((r, c), ("thinking about it", ""))

    def test_after_end_of_turn_dropped(self):
        self.assertEqual(P.final(" to=user<|message|>ok<|eot|>junk"), (None, "ok"))


class ToolCalls(unittest.TestCase):
    def test_calls_parse(self):
        r, c = P.final(TOOL)
        self.assertEqual(r, "Need the weather.")
        self.assertEqual(stream(TOOL), (r, c))
        ts, content = calls(c)
        self.assertEqual(content, "Checking the weather.")
        self.assertEqual([(x["function"]["name"], json.loads(x["function"]["arguments"])) for x in ts.calls],
                         [("get_weather", {"city": "Paris", "days": 3}), ("get_time", {"tz": "Europe/Paris", "opts": {"fmt": "24h"}})])
        self.assertIsNone(ts.incomplete)

    def test_value_kept_exactly(self):  # ATEM values are raw: spaces and newlines are part of them
        v = "  line one\n\"two\"\n"
        _, c = P.final(" to=self<|message|>x<|eom|>" + call_msg("w", {"content": v}) + "<|eot|>")
        ts, _ = calls(c)
        self.assertEqual(json.loads(ts.calls[0]["function"]["arguments"]), {"content": v})

    def test_cut_off_everywhere(self):
        full = call_msg("get_weather", {"city": "Paris", "days": "3"})
        text = " to=self<|message|>x<|eom|>" + full
        start = text.index("<atem:invoke")
        for cut in range(start, text.index("</atem:invoke>") + len("</atem:invoke>")):  # before the call is closed
            _, c = P.final(text[:cut])
            ts, content = calls(c or "")
            self.assertEqual(ts.calls, [], cut)  # never an executable call
            self.assertIsNotNone(ts.incomplete, cut)
            self.assertNotIn("atem:", c or "", cut)
        _, c = P.final(text)  # closed (no <|eom|> yet): a complete call
        self.assertEqual(len(calls(c)[0].calls), 1)

    def test_not_atem_stays_text(self):
        self.assertEqual(P.final(" to=get_weather<|message|>just words<|eot|>"), (None, "just words"))

    def test_escaped_name(self):
        self.assertEqual(atem_to_markup('<atem:invoke name="a&amp;b">\n</atem:invoke>'),
                         "<tool_call>\n<function=a&b>\n</function>\n</tool_call>")


class Switches(unittest.TestCase):
    def test_effort_map(self):
        T = P.template_kwargs
        self.assertEqual(T({}), {"reasoning_effort": "medium"})
        off = {"reasoning_effort": "low", "_gl_nothink": True}
        for k in ({"enable_thinking": False}, {"reasoning_effort": "none"}, {"reasoning_effort": "off"}):
            self.assertEqual(T(k), off, k)
        self.assertEqual(P.prompt("X<|start|>assistant", off), "X<|start|>assistant to=user<|message|>")
        self.assertEqual(P.prompt("X", {"reasoning_effort": "low"}), "X")
        for a, b in (("minimal", "low"), ("low", "low"), ("medium", "medium"),
                     ("high", "high"), ("xhigh", "xhigh"), ("max", "xhigh"), ("MAX", "xhigh"), ("bogus", "medium")):
            self.assertEqual(T({"reasoning_effort": a}), {"reasoning_effort": b}, a)
        os.environ["INFERD_GLIMMER_EFFORT"] = "low"
        try:
            self.assertEqual(T({}), {"reasoning_effort": "low"})
        finally:
            del os.environ["INFERD_GLIMMER_EFFORT"]
        self.assertTrue(P.no_force)

    def test_select_and_name(self):
        d = tempfile.mkdtemp()
        for ij, name in ((True, "muse-glimmer-1.5-30b"), (False, "muse-glimmer-30b")):
            json.dump({"model_type": "muse_glimmer", "text_config": {"model_type": "muse_glimmer_text"},
                       "vision_config": {"use_ij_pos_encoding": ij}}, open(os.path.join(d, "config.json"), "w"))
            self.assertIsInstance(profiles.select(d), Glimmer)
            self.assertEqual(profiles.served_name(d), name)


if __name__ == "__main__":
    unittest.main()
