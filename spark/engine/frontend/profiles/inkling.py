"""Inkling 2 (thinkingmachines, model_type inkling2_loop) front-end profile for serve.py. Copied from the Mac engine
(branch inkling, engine/frontend/profiles; 22 Nov 2026) on 2026-11-23, plus `seg` and
`thinks` for this front end's tokenizer cache and gen_snap. serve.py consults it at four points (profiles.select picks it by model_type; every other model gets
None and serve.py is unchanged):

  template_kwargs(kw)   the template has no enable_thinking switch: thinking off = reasoning_effort "none" (effort 0)
  prompt(text, kw)      thinking off also opens the reply as text (effort 0 alone still thinks briefly)
  split(state, piece)   streaming: route the reply's segments, -> (reasoning text or None, content text or None)
  drain(state, tail)    the terminal flush of split (text held back at the end of the stream)
  final(text)           non-streaming: -> (reasoning or None, content)

The model's reply is a sequence of segments `<|message_model|>[name]<|content_KIND|> ... <|end_message|>`, ended by
`<|content_model_end_sampling|>` (the EOS; tokenizer_config.json's response_template describes the same fields):
  content_thinking                                      -> reasoning_content
  content_text, content_tool_error, content_invoke_tool_text -> content
  content_invoke_tool_json  {"name": N, "args": {...}}  -> serve.py's own tool-call markup (<tool_call><function=N>
                                                           <parameter=k>v</parameter>...), which its tool parser and
                                                           streaming tool hold already handle.
Special tokens decode whole (the detokenizer keeps them), so a marker never straddles two pieces; only the
`<|message_model|>[name]` header is held until its `<|content_KIND|>` arrives.
"""
import json
import os
import re

MM, EM, EOS = "<|message_model|>", "<|end_message|>", "<|content_model_end_sampling|>"
_OPEN = re.compile(r"(?:<\|message_model\|>([^<]*))?<\|content_([a-z_]+)\|>")
_REASONING = {"thinking"}
_TOOL = "invoke_tool_json"


def _strip(s):
    return s.replace(EOS, "").replace(EM, "")


def _tool_markup(js):
    """{"name": N, "args": {...}} -> serve.py's tool-call markup (strings raw, everything else JSON); None if malformed."""
    try:
        o = json.loads(js)
        name, args = o["name"], o.get("args") or {}
        if not isinstance(name, str) or not isinstance(args, dict):
            return None
    except (ValueError, KeyError, TypeError):
        return None
    ps = "".join(f"<parameter={k}>\n{v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}\n</parameter>\n"
                 for k, v in args.items())
    return f"<tool_call>\n<function={name}>\n{ps}</function>\n</tool_call>"


class Inkling:
    name = "inkling2_loop"
    seg = "<|message_user|>"  # serve.py's per-turn tokenizer cache splits the rendered prompt before each of these

    def template_kwargs(self, kw):
        kw = dict(kw)
        if os.environ.get("INK_THINK_OFF") == "ignore":  # as vLLM's Inkling template path: enable_thinking is not a switch
            kw.pop("enable_thinking", None)
        if "enable_thinking" in kw:
            if not kw.pop("enable_thinking"):
                kw["reasoning_effort"] = "none"
        return kw

    def thinks(self, kw):
        """Will the reply carry a thinking segment (which the next turn does not re-render)?"""
        return kw.get("reasoning_effort") != "none"

    def prompt(self, text, kw, tools=None):
        """The rendered prompt. Thinking off: effort 0 alone still lets the model think (briefly), so the reply is opened
        as text, `<|message_model|><|content_text|>` (as serve.py gives GLM templates an empty think block). The split
        routes unmarked text to content, so the stream needs no other state."""
        # With tools the reply is NOT opened as text: that rules out a tool call as the first segment, and the model
        # then answers "I'll check..." and stops (2026-11-25, opencode-style request, thinking off). Effort 0 stays.
        if kw.get("reasoning_effort") == "none" and not tools:
            return text + MM + "<|content_text|>"
        return text

    @staticmethod
    def _st(state):
        return state.setdefault("ink", {"seg": None, "buf": "", "tool": ""})

    def _run(self, st, piece, final):
        r, c = [], []
        b = st["buf"] + piece
        while b:
            if st["seg"] is None:
                m = _OPEN.search(b)
                if m is None:
                    i = b.find(MM)
                    if i >= 0 and not final:  # a header whose content marker has not arrived yet
                        c.append(_strip(b[:i]))
                        b = b[i:]
                        break
                    c.append(_strip(b.replace(MM, "")))
                    b = ""
                    break
                c.append(_strip(b[:m.start()].replace(MM, "")))
                st["seg"], st["tool"] = m.group(2), ""
                b = b[m.end():]
                continue
            j = b.find(EM)
            body, rest = (b, "") if j < 0 else (b[:j], b[j + len(EM):])
            body = body.replace(EOS, "")
            if st["seg"] == _TOOL:
                st["tool"] += body
            elif st["seg"] in _REASONING:
                r.append(body)
            else:
                c.append(body)
            if j < 0:
                b = ""
                break
            if st["seg"] == _TOOL:  # a complete call: serve.py's markup (malformed JSON stays visible as text)
                c.append(_tool_markup(st["tool"]) or st["tool"])
            st["seg"], st["tool"] = None, ""
            b = rest
        st["buf"] = b
        if final and st["seg"] == _TOOL and st["tool"]:  # cut off inside a call: the raw text
            c.append(st["tool"])
            st["tool"] = ""
        r, c = "".join(r), "".join(c)
        return (r or None), (c or None)

    def split(self, state, piece):
        return self._run(self._st(state), piece, False)

    def drain(self, state, tail):
        return self._run(self._st(state), tail or "", True)

    def final(self, text):
        r, c = self._run({"seg": None, "buf": "", "tool": ""}, text, True)
        return r, (c or "")
