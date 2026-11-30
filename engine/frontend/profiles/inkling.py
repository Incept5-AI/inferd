"""Inkling 2 (thinkingmachines, model_type inkling2_loop) front-end profile for serve.py (branch inkling, 22 Nov 2026;
for refactor L6). serve.py consults it at four points (profiles.select picks it by model_type; every other model gets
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
                                                           <parameter=k>v</parameter>...), produced as the JSON arrives
                                                           (_Call), so serve.py streams the arguments and reports a call
                                                           cut off by max_tokens as incomplete (issue #12).
Special tokens decode whole (the detokenizer keeps them), so a marker never straddles two pieces; only the
`<|message_model|>[name]` header is held until its `<|content_KIND|>` arrives.
"""
import json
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


_WS = " \t\r\n"
_STR = re.compile(r'[^"\\]+')
_ESC = {'"': '"', "\\": "\\", "/": "/", "b": "\b", "f": "\f", "n": "\n", "r": "\r", "t": "\t"}
_DEC = json.JSONDecoder()


class _Call:
    """One invoke_tool_json segment, {"name": N, "args": {...}}, turned into serve.py's tool-call markup AS IT ARRIVES
    (issue #12: the front end streams the call's arguments; a call cut off by max_tokens stays an open call, which
    serve.py reports as incomplete instead of returning the JSON as text). String values stream; other values go out
    whole once their JSON is complete. The markup equals _tool_markup's for a complete call. A segment whose JSON is
    malformed before anything was sent falls back to its text (as before); after the head went out it stays an open
    call (never executable)."""

    def __init__(self, header_name):
        self.hname = (header_name or "").strip() or None
        self.raw, self.pos, self.state = "", 0, "start"   # start top colon name skip args0 args acolon aval sval done bad
        self.key = self.name = None
        self.sent = False                                   # the head (<tool_call><function=N>) went out
        self.pending = []                                   # markup waiting for the head (args before name)

    def _emit(self, out, s):
        if self.sent:
            out.append(s)
        else:
            self.pending.append(s)

    def _head(self, out, name):
        if not self.sent:
            self.name = name
            self.sent = True
            out.append(f"<tool_call>\n<function={name}>\n")
            out.extend(self.pending)
            self.pending = []

    def _ws(self):
        while self.pos < len(self.raw) and self.raw[self.pos] in _WS:
            self.pos += 1
        return self.pos < len(self.raw)

    def _string(self):
        """A complete JSON string at pos (pos at its opening quote) -> value, or None when it is not complete yet."""
        try:
            v, end = _DEC.raw_decode(self.raw, self.pos)
        except ValueError:
            return None
        if not isinstance(v, str):
            raise ValueError("not a string")
        self.pos = end
        return v

    def _stream_string(self, out):
        """Inside a string value (after its opening quote): emit what is decodable; True when the closing quote came."""
        r, buf = self.raw, []
        while self.pos < len(r):
            m = _STR.match(r, self.pos)
            if m:
                buf.append(m.group(0))
                self.pos = m.end()
                continue
            ch = r[self.pos]
            if ch == '"':
                self.pos += 1
                self._emit(out, "".join(buf))
                return True
            # an escape: wait until it is complete (\uXXXX, a surrogate pair \uXXXX\uXXXX)
            if self.pos + 1 >= len(r):
                break
            e = r[self.pos + 1]
            if e != "u":
                if e not in _ESC:
                    raise ValueError("bad escape")
                buf.append(_ESC[e])
                self.pos += 2
                continue
            if self.pos + 6 > len(r):
                break
            cp = int(r[self.pos + 2:self.pos + 6], 16)
            if 0xD800 <= cp < 0xDC00:
                if self.pos + 12 > len(r):
                    break
                lo = int(r[self.pos + 8:self.pos + 12], 16) if r[self.pos + 6:self.pos + 8] == "\\u" else -1
                if 0xDC00 <= lo < 0xE000:
                    buf.append(chr(0x10000 + ((cp - 0xD800) << 10) + (lo - 0xDC00)))
                    self.pos += 12
                    continue
            buf.append(chr(cp))
            self.pos += 6
        self._emit(out, "".join(buf))
        return False

    def feed(self, text, out):
        self.raw += text
        try:
            self._step(out)
        except (ValueError, IndexError):
            self.state = "bad"

    def _step(self, out):
        r = self.raw
        while self.state not in ("done", "bad"):
            st = self.state
            if st == "sval":
                if not self._stream_string(out):
                    return
                self._emit(out, "\n</parameter>\n")
                self.state = "args"
                continue
            if not self._ws():
                return
            ch = r[self.pos]
            if st == "start":
                if ch != "{":
                    raise ValueError("not an object")
                self.pos += 1
                self.state = "top"
            elif st in ("top", "args"):
                if ch == ",":
                    self.pos += 1
                elif ch == "}":
                    self.pos += 1
                    self.state = "done" if st == "top" else "top"
                elif ch == '"':
                    k = self._string()
                    if k is None:
                        return
                    self.key, self.state = k, ("colon" if st == "top" else "acolon")
                else:
                    raise ValueError("expected a key")
            elif st in ("colon", "acolon"):
                if ch != ":":
                    raise ValueError("expected ':'")
                self.pos += 1
                self.state = {"colon": "name" if self.key == "name" else "args0" if self.key == "args" else "skip",
                              "acolon": "aval"}[st]
            elif st == "name":
                v = self._string() if ch == '"' else None
                if v is None:
                    if ch != '"':
                        raise ValueError("name is not a string")
                    return
                self._head(out, self.hname or v)
                self.state = "top"
            elif st == "args0":
                if ch != "{":
                    raise ValueError("args is not an object")
                self.pos += 1
                self.state = "args"
            elif st == "skip":  # another top-level field: its whole value
                try:
                    _, self.pos = _DEC.raw_decode(r, self.pos)
                except ValueError:
                    return
                self.state = "top"
            elif st == "aval":  # a value in args: a string streams; anything else goes out once its JSON is whole
                if ch != '"':
                    try:
                        v, end = _DEC.raw_decode(r, self.pos)
                    except ValueError:
                        return
                    if isinstance(v, (int, float)) and not isinstance(v, bool) and (end >= len(r) or r[end] not in ",}]" + _WS):
                        return  # a number may still grow ("-1.5" + "e3"): wait for the character after it
                if self.hname and not self.sent:
                    self._head(out, self.hname)
                self._emit(out, f"<parameter={self.key}>\n")
                if ch == '"':
                    self.pos += 1
                    self.state = "sval"
                    continue
                self.pos = end
                self._emit(out, json.dumps(v, ensure_ascii=False) + "\n</parameter>\n")
                self.state = "args"

    def close(self, out):
        """The segment ended (<|end_message|>): close the call, or report it as never complete."""
        if self.state == "done" and (self.sent or self.hname):
            if not self.sent:
                self._head(out, self.hname)
            out.append("</function>\n</tool_call>")
            return True
        return False


class Inkling:
    name = "inkling2_loop"

    def template_kwargs(self, kw):
        kw = dict(kw)
        if "enable_thinking" in kw:
            if not kw.pop("enable_thinking"):
                kw["reasoning_effort"] = "none"
        return kw

    def prompt(self, text, kw):
        """The rendered prompt. Thinking off: effort 0 alone still lets the model think (briefly), so the reply is opened
        as text, `<|message_model|><|content_text|>` (as serve.py gives GLM templates an empty think block). The split
        routes unmarked text to content, so the stream needs no other state."""
        if kw.get("reasoning_effort") == "none":
            return text + MM + "<|content_text|>"
        return text

    @staticmethod
    def _st(state):
        return state.setdefault("ink", {"seg": None, "buf": "", "tool": "", "call": None})

    def _run(self, st, piece, final):
        r, c = [], []
        b = st["buf"] + piece
        while b:
            if st["seg"] is None:
                m = _OPEN.search(b)
                if m is None:
                    i = b.find(MM)
                    if i >= 0:  # a header whose content marker has not arrived yet (at the end: cut off, dropped)
                        c.append(_strip(b[:i]))
                        b = b[i:] if not final else ""
                        break
                    c.append(_strip(b.replace(MM, "")))
                    b = ""
                    break
                c.append(_strip(b[:m.start()].replace(MM, "")))
                st["seg"], st["tool"] = m.group(2), ""
                st["call"] = _Call(m.group(1)) if st["seg"] == _TOOL else None
                b = b[m.end():]
                continue
            j = b.find(EM)
            body, rest = (b, "") if j < 0 else (b[:j], b[j + len(EM):])
            body = body.replace(EOS, "")
            if st["seg"] == _TOOL:
                st["tool"] += body
                out = []
                st["call"].feed(body, out)
                c.extend(out)
            elif st["seg"] in _REASONING:
                r.append(body)
            else:
                c.append(body)
            if j < 0:
                b = ""
                break
            if st["seg"] == _TOOL:  # the call's end: close it (malformed JSON with nothing sent stays visible as text)
                call, out = st["call"], []
                if call.close(out):
                    c.extend(out)
                elif not call.sent:
                    c.append(_tool_markup(st["tool"]) or st["tool"])
            st["seg"], st["tool"], st["call"] = None, "", None
            b = rest
        st["buf"] = b
        if final and st["seg"] == _TOOL:  # cut off inside a call (max_tokens): an open call, never its JSON as text
            call = st["call"]
            if not call.sent:
                c.append(f"<tool_call>\n<function={call.hname}>\n" if call.hname else "<tool_call>\n")
            st["seg"], st["tool"], st["call"] = None, "", None
        r, c = "".join(r), "".join(c)
        return (r or None), (c or None)

    def split(self, state, piece):
        return self._run(self._st(state), piece, False)

    def drain(self, state, tail):
        return self._run(self._st(state), tail or "", True)

    def final(self, text):
        r, c = self._run({"seg": None, "buf": "", "tool": "", "call": None}, text, True)
        return r, (c or "")
