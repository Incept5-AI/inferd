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


if __name__ == "__main__":
    unittest.main()
