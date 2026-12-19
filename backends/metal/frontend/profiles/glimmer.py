"""Muse Glimmer (Meta, config.json model_type muse_glimmer; 1.0 and 1.5) front-end profile for serve.py. Same four hooks
as profiles/inkling.py:

  template_kwargs(kw)   reasoning_effort -> the 1.5 template's own low / medium / high / xhigh (it raises on anything
                        else; 1.0's template reads none of them and ignores the field):
                          none, off, no_think, enable_thinking=false -> low + thinking off (below)
                          minimal -> low
                          low / medium / high / xhigh -> themselves; max -> xhigh; anything else -> the default
                        Default when the request names no effort: medium (INFERD_GLIMMER_EFFORT overrides). The
                        template's own default is xhigh, which the house rule never ships as a silent default
                        (results/glimmer15-2026-12-19).
  prompt(text, kw)      the template ends the prompt with the generation header "<|start|>assistant". Thinking off
                        appends " to=user<|message|>": the reply opens inside the user message, with no to=self
                        reasoning. Glimmer has no official switch for that (Meta: it always reasons); like NemoChonk's
                        empty think block it is our mode, measured separately.
  split / drain / final the reply grammar (the ATEM channels the template renders for earlier assistant turns):
        " to=self<|message|>reasoning<|eom|><|start|>assistant to=user<|message|>answer<|eot|>"
      Each message is `<|start|>assistant to=RECIPIENT<|message|>BODY` ended by <|eom|> (more messages follow) or
      <|eot|> (the turn ends; the stop token). The first message's `<|start|>assistant` is the prompt's.
        to=self                 -> reasoning_content (several self messages are joined by a blank line)
        to=user, to=commentary  -> content (commentary: visible updates before / between tool calls)
        to=<tool name>          -> its body is an ATEM block,
                                   <atem:function_calls>\n<atem:invoke name="N">\n<atem:parameter name="K">V
                                   </atem:parameter>\n...</atem:invoke>\n</atem:function_calls>
                                   (strings raw, lists / objects JSON, one call per message), converted to serve.py's
                                   own tool-call markup (<tool_call><function=N><parameter=K>V</parameter>...) when the
                                   message ends. A call cut off by max_tokens stays an open call (no closing tags), so
                                   serve.py reports it as incomplete instead of returning its markup as text.
      A reply without a channel header (a broken or very short generation) is content as written.
All markers are single special tokens, so they decode whole; a trailing partial marker is still held back.
tool_choice required / a named function is refused for this family (no_force): the forced opening serve.py appends is
Qwen's markup, which this template does not speak.
"""
import html
import os
import re

START, MSG, EOM, EOT, EOS = "<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"
_MARKS = (START, MSG, EOM, EOT, EOS)
_MAXM = max(map(len, _MARKS))
_ANY = re.compile("|".join(re.escape(m) for m in _MARKS))
_HDR = re.compile(r"^\s*(?:assistant)?\s*to=(\S+)")
_HDR_MAX = 512  # a header longer than this is not one: the text goes to content as written
EFFORTS = ("low", "medium", "high", "xhigh")
_EFFORT = {"none": "low", "off": "low", "no_think": "low", "minimal": "low", "max": "xhigh",
           **{e: e for e in EFFORTS}}
_INV = re.compile(r'<atem:invoke name="([^"]*)">\n?')
_PAR = re.compile(r'<atem:parameter name="([^"]*)">')
_PCLOSE, _ICLOSE = "</atem:parameter>", "</atem:invoke>"


def default_effort():
    e = os.environ.get("INFERD_GLIMMER_EFFORT", "medium").strip().lower()
    return e if e in EFFORTS else "medium"


def _hold(b):
    """Length of a trailing fragment of b that could still grow into a marker."""
    for k in range(min(len(b), _MAXM - 1), 0, -1):
        if any(m.startswith(b[-k:]) for m in _MARKS):
            return k
    return 0


def atem_to_markup(body, final=True, name=None):
    """An ATEM block -> serve.py's tool-call markup; None when the body holds no invoke. With final=False (or a body cut
    off mid-call) the last call is left open: no </parameter> / </function> / </tool_call> after what arrived."""
    out, pos, n = [], 0, 0
    while True:
        m = _INV.search(body, pos)
        if not m:
            break
        n += 1
        fn = html.unescape(m.group(1)) or name or ""
        out.append(f"<tool_call>\n<function={fn}>\n")
        pos = m.end()
        end = body.find(_ICLOSE, pos)
        seg = body[pos:end] if end >= 0 else body[pos:]
        p = 0
        while True:
            pm = _PAR.search(seg, p)
            if not pm:
                break
            close = seg.find(_PCLOSE, pm.end())
            val = seg[pm.end():close] if close >= 0 else seg[pm.end():]
            if close < 0:  # a partial closing tag at the cut is not part of the value
                for k in range(min(len(val), len(_PCLOSE) - 1), 0, -1):
                    if _PCLOSE.startswith(val[-k:]):
                        val = val[:-k]
                        break
            out.append(f"<parameter={html.unescape(pm.group(1))}>\n{val}")
            if close < 0:
                return "".join(out)  # cut off inside a value: the call stays open
            out.append("\n</parameter>\n")
            p = close + len(_PCLOSE)
        if end < 0:
            return "".join(out)  # cut off before </atem:invoke>
        out.append("</function>\n</tool_call>")
        pos = end + len(_ICLOSE)
    return "".join(out) if n else None


class Glimmer:
    name = "glimmer"
    no_force = True

    def template_kwargs(self, kw):
        kw = dict(kw)
        on = kw.pop("enable_thinking", True)
        eff = kw.get("reasoning_effort")
        if on is False or (eff is not None and str(eff).strip().lower() in ("none", "off", "no_think")):
            # Thinking off: Glimmer has no such switch (it always reasons), so the reply is opened on the user channel
            # (prompt below) at the lowest effort. Not an official Meta mode (as NemoChonk's empty think block).
            kw["reasoning_effort"], kw["_gl_nothink"] = "low", True
        elif eff is None:
            kw["reasoning_effort"] = default_effort()
        else:
            kw["reasoning_effort"] = _EFFORT.get(str(eff).strip().lower(), default_effort())
        return kw

    def prompt(self, text, kw):
        return text + " to=user<|message|>" if kw.get("_gl_nothink") else text

    @staticmethod
    def _st():
        # mode: header (reading " to=X" up to <|message|>), body (recipient rcpt), between (after <|eom|>), done
        return {"mode": "header", "buf": "", "hdr": "", "rcpt": None, "tool": "", "said_r": False, "said_c": False}

    @staticmethod
    def _kind(rcpt):
        return "r" if rcpt == "self" else "c" if rcpt in ("user", "commentary") else "t"

    def _open(self, st, rcpt, r, c):
        st["mode"], st["rcpt"], st["tool"] = "body", rcpt, ""
        k = self._kind(rcpt)
        if k == "r" and st["said_r"]:
            r.append("\n\n")
        elif k == "c" and st["said_c"]:
            c.append("\n\n")

    def _close(self, st, c, final):
        """The current message ended (or the stream did): a tool message's ATEM body becomes markup."""
        if st["mode"] == "body" and self._kind(st["rcpt"]) == "t":
            body, st["tool"] = st["tool"], ""
            mk = atem_to_markup(body, final, st["rcpt"])
            if mk is None:
                if body.strip():
                    if st["said_c"]:
                        c.append("\n\n")
                    c.append(body)
                    st["said_c"] = True
            else:
                c.append(mk)
                st["said_c"] = True

    def _flush_hdr(self, st, c):
        """A header that never reached <|message|>: a partial " to=X" is dropped, anything else is content."""
        h, st["hdr"] = st["hdr"], ""
        if h.strip() and not _HDR.match(h) and not "to=".startswith(h.strip()[:3]):
            c.append(h)
            st["said_c"] = True

    def _text(self, st, text, r, c):
        mode = st["mode"]
        if mode == "header":
            st["hdr"] += text
            h = st["hdr"].lstrip()
            if len(st["hdr"]) > _HDR_MAX or (h and not any(x.startswith(h[:len(x)]) for x in ("to=", "assistant"))):
                # no channel header (thinking off opens the reply inside the user message): content as written
                c.append(st["hdr"])
                st["said_c"], st["hdr"] = True, ""
                st["mode"], st["rcpt"] = "body", "user"
        elif mode == "body":
            k = self._kind(st["rcpt"])
            if k == "r":
                r.append(text)
                st["said_r"] = True
            elif k == "c":
                c.append(text)
                st["said_c"] = st["said_c"] or bool(text)
            else:
                st["tool"] += text
        elif mode == "between":
            if text.strip():  # text outside any message: keep it visible
                c.append(text)
                st["said_c"] = True
        # done: anything after the end of the turn is dropped

    def _run(self, st, piece, final):
        r, c = [], []
        b = st["buf"] + piece
        while b:
            m = _ANY.search(b)
            k = 0 if (m or final) else _hold(b)
            end = m.start() if m else len(b) - k
            if end:
                self._text(st, b[:end], r, c)
            if not m:
                b = b[len(b) - k:] if k else ""
                break
            tok, b = m.group(0), b[m.end():]
            if tok != MSG and st["mode"] == "header":
                self._flush_hdr(st, c)
            mode = st["mode"]
            if tok == MSG and mode == "header":
                h = _HDR.match(st["hdr"])
                st["hdr"] = ""
                self._open(st, h.group(1) if h else "user", r, c)
            elif tok == START:
                self._close(st, c, True)
                st["mode"], st["hdr"] = "header", ""
            elif tok == EOM:
                self._close(st, c, True)
                st["mode"] = "between"
            elif tok in (EOT, EOS):
                self._close(st, c, True)
                st["mode"] = "done"
            else:  # a marker out of place: keep it where the text is going
                self._text(st, tok, r, c)
        st["buf"] = b
        if final:
            if st["mode"] == "header":
                self._flush_hdr(st, c)
            elif st["mode"] == "body" and self._kind(st["rcpt"]) == "t":
                body = st["tool"]
                mk = atem_to_markup(body, False, st["rcpt"])
                if mk is None and (not body.strip() or "<atem:function_calls>".startswith(body.strip()[:21])
                                   or body.lstrip().startswith("<atem:")):
                    mk = f"<tool_call>\n<function={st['rcpt']}>\n"  # cut off before the call's head: an open call
                if mk is not None:
                    c.append(mk)
                elif body.strip():
                    c.append(body)
            st.update(self._st())
        r, c = "".join(r), "".join(c)
        return (r or None), (c or None)

    def split(self, state, piece):
        return self._run(state.setdefault("gl", self._st()), piece, False)

    def drain(self, state, tail):
        return self._run(state.setdefault("gl", self._st()), tail or "", True)

    def final(self, text):
        r, c = self._run(self._st(), text, True)
        return r, (c or "")
