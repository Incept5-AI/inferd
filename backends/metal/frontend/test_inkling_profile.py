# Inkling 2 front-end profile (frontend/profiles/inkling.py) on canned replies: streaming split in every piece
# boundary vs the non-streaming split, tool calls into serve.py's markup, and the template switch. stdlib unittest; no
# engine, no model.  python3 frontend/test_inkling_profile.py
import os, sys, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from profiles.inkling import Inkling  # noqa: E402

P = Inkling()
REPLY = ("<|message_model|><|content_thinking|>The user asks for the capital. Paris.<|end_message|>"
         "<|message_model|><|content_text|>Paris<|end_message|><|content_model_end_sampling|>")
TOOL = ('<|message_model|><|content_thinking|>Need weather.<|end_message|>'
        '<|message_model|>get_weather<|content_invoke_tool_json|>{"name":"get_weather","args":{"city":"Paris","days":3}}'
        '<|end_message|><|content_model_end_sampling|>')
MARK = ("<|message_model|>", "<|content_thinking|>", "<|end_message|>", "<|content_text|>",
        "<|content_model_end_sampling|>", "<|content_invoke_tool_json|>")


def pieces(text):
    """Split like a detokenizer: special tokens whole, other text in 1-3 character pieces."""
    out, i = [], 0
    while i < len(text):
        m = next((k for k in MARK if text.startswith(k, i)), None)
        if m:
            n = len(m)
        else:  # plain text never runs into a marker (special tokens decode whole)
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
    return "".join(r), "".join(c)


class T(unittest.TestCase):
    def test_final(self):
        self.assertEqual(P.final(REPLY), ("The user asks for the capital. Paris.", "Paris"))

    def test_stream_equals_final(self):
        for text in (REPLY, TOOL, REPLY[:60], REPLY[:-40], "<|message_model|><|content_text|>Hi"):
            r, c = P.final(text)
            self.assertEqual(stream(text), (r or "", c), text)

    def test_tool(self):
        r, c = P.final(TOOL)
        self.assertEqual(r, "Need weather.")
        self.assertEqual(c, "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
                            "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")

    def test_no_thinking(self):
        self.assertEqual(P.final("<|message_model|><|content_text|>Paris<|end_message|>"), (None, "Paris"))

    def test_template_kwargs(self):
        self.assertEqual(P.template_kwargs({"enable_thinking": False}), {"reasoning_effort": "none"})
        self.assertEqual(P.template_kwargs({"enable_thinking": True, "reasoning_effort": "low"}), {"reasoning_effort": "low"})
        self.assertEqual(P.template_kwargs({}), {})
        self.assertEqual(P.prompt("X", {"reasoning_effort": "none"}), "X<|message_model|><|content_text|>")
        self.assertEqual(P.prompt("X", {"reasoning_effort": "low"}), "X")
        self.assertEqual(P.final("Hello there.<|end_message|><|content_model_end_sampling|>"), (None, "Hello there."))


import ast, json, math, re, uuid  # noqa: E402
from profiles.inkling import _tool_markup  # noqa: E402
_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve.py")
_WANT = {"TOOL_OPEN", "_param_types", "_param_type", "_schema_types", "_json_type", "_coerce_param", "_held", "ToolDialect", "_DSML", "TOOL_DIALECTS", "ToolStream"}
_nodes = [n for n in ast.parse(open(_SRC).read()).body if (isinstance(n, (ast.FunctionDef, ast.ClassDef)) and n.name in _WANT)
          or (isinstance(n, ast.Assign) and any(getattr(t, "id", None) in _WANT for t in n.targets))]
_ns = {"re": re, "json": json, "uuid": uuid, "ast": ast, "math": math}
exec(compile(ast.Module(body=_nodes, type_ignores=[]), _SRC, "exec"), _ns)
ToolStream = _ns["ToolStream"]
CALLS = [{"name": "Write", "args": {"file_path": "/a.py", "content": 'def f():\n    return "q\\\\" # é \U0001F600 </x>\n'}},
         {"name": "edit", "args": {"n": 3, "x": -1.5e3, "ok": True, "none": None, "edits": [{"old": "a"}], "s": "42"}},
         {"name": "noargs", "args": {}}]


def tool_reply(call, raw=None):
    return ('<|message_model|><|content_thinking|>Plan.<|end_message|><|message_model|>' + call["name"] +
            '<|content_invoke_tool_json|>' + (raw or json.dumps(call)) + '<|end_message|><|content_model_end_sampling|>')


class ToolCalls053(unittest.TestCase):
    """Issue #12 for Inkling: its JSON tool calls become serve.py's markup as they arrive (arguments stream) and a call
    cut off by max_tokens is an open call (serve.py reports it incomplete), never its JSON as content."""

    def test_complete_calls_equal_tool_markup(self):
        for call in CALLS:
            for raw in (json.dumps(call), json.dumps(call, ensure_ascii=False), json.dumps(call, indent=1)):
                text = tool_reply(call, raw)
                _, c = P.final(text)
                self.assertEqual(c, _tool_markup(raw), raw)
                self.assertEqual(stream(text), ("Plan.", c), raw)  # every piece boundary (1-3 characters)

    def test_arguments_stream(self):
        call = {"name": "Write", "args": {"file_path": "/a", "content": "x" * 3000}}
        st, sizes = {}, []
        for p in pieces(tool_reply(call)):
            _, c = P.split(st, p)
            if c:
                sizes.append(len(c))
        self.assertGreater(len(sizes), 100)  # not one piece at the end

    def test_cut_off_everywhere(self):
        for call in CALLS[:2]:
            text = tool_reply(call)
            start = text.index("<|content_invoke_tool_json|>") + len("<|content_invoke_tool_json|>")
            end = text.index("<|end_message|>", start)
            for cut in range(start - 5, end):
                _, c = P.final(text[:cut])
                self.assertNotIn('{"name"', c or "", cut)
                ts = ToolStream([], dialect=_ns["TOOL_DIALECTS"]["qwen"])
                evs = ts.feed(c or "") + ts.finish()
                self.assertEqual(ts.calls, [], cut)  # never an executable call
                if cut >= start:
                    self.assertIsNotNone(ts.incomplete, cut)
                self.assertEqual("".join(e[1] for e in evs if e[0] == "content"), "", cut)

    def test_malformed_json_stays_text(self):
        bad = '{"oops": 1'
        text = ('<|message_model|><|content_invoke_tool_json|>' + bad + '<|end_message|>')
        self.assertEqual(P.final(text), (None, bad))


if __name__ == "__main__":
    unittest.main()
