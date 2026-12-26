"""Mistral NemoChonk (mistralai/NemoChonk-Nano-95B-A7B-Preview, "Mistral 5 Nano"; tokenizer v15, config.json model_type
"nemochonk" from tools/nc_hfview.py) front-end profile for serve.py. Same four hooks as profiles/inkling.py:

  template_kwargs(kw)   reasoning_effort -> the template's own low / high / max (it raises on anything else; default high):
                          low, minimal -> low            medium, high, unknown strings -> high
                          xhigh, max -> max              none / off / enable_thinking=false -> low
                        The template has no switch lower than "low" (tekken's model_settings_builder enum is low/high/max
                        and the prompt cannot say "no thinking"), so thinking off is the lowest effort; the model may still
                        open a short [THINK] block, which the split routes to reasoning_content as it does for any effort.
  prompt(text, kw)      the template ends the prompt at [/INST] / [/TOOL_RESULTS], the reply starts there (thinking off: after an
                        empty think block, with INFERD_NC_THINK_HISTORY=1 also before earlier replies).
  split / drain / final the reply grammar (mistral-common v13+/v15, vLLM's mistral parsers):
        [THINK]reasoning[/THINK]answer text[TOOL_CALLS]name[ARGS]{json}[TOOL_CALLS]name2[ARGS]{json}</s>
      [THINK]..[/THINK] -> reasoning_content (an unclosed block, cut off by max_tokens, is all reasoning); the rest ->
      content; each [TOOL_CALLS]name[ARGS]{json} (no call id since v13; parallel calls repeat [TOOL_CALLS]) -> serve.py's
      own tool-call markup (<tool_call><function=N><parameter=k>v</parameter>...), produced as the JSON arrives with
      inkling._Call, so arguments stream and a call cut off by max_tokens stays open (incomplete).
All markers are single special tokens, so they decode whole; a trailing partial marker is still held back defensively.
"""
import os
import re

from profiles.inkling import _Call, _DEC

THINK, ETHINK, TC, ARGS, EOS = "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "</s>"
_MARKS = (THINK, ETHINK, TC, ARGS)  # not EOS: a reply ends at that token, its text never comes, so "</s>" is what the model wrote
_PRE = '{"args":'  # _Call parses {"name": N, "args": {...}}: the arguments object follows this prefix
_MAXM = max(map(len, _MARKS))
_ANY = re.compile("|".join(re.escape(m) for m in _MARKS))
# where an earlier reply begins: after the user's turn or the tool results, unless another block follows ("[" other than a tool call)
_REPLY_START = re.compile(r"(\[/INST\]|\[/TOOL_RESULTS\])(?=[^\[]|\[TOOL_CALLS\])")
_EFFORT = {"low": "low", "minimal": "low", "none": "low", "off": "low", "no_think": "low",
           "medium": "high", "high": "high", "xhigh": "max", "max": "max"}


def _hold(b):
    """Length of a trailing fragment of b that could still grow into a marker."""
    for k in range(min(len(b), _MAXM - 1), 0, -1):
        if any(m.startswith(b[-k:]) for m in _MARKS):
            return k
    return 0


def _in_string(args):
    """Does this JSON text end inside a string?"""
    q = esc = False
    for ch in args:
        if esc:
            esc = False
        elif ch == "\\":
            esc = q
        elif ch == '"':
            q = not q
    return q


def _whole(args):
    """Is this a complete JSON object: nothing missing, nothing after it?"""
    args = args.strip()
    try:
        v, end = _DEC.raw_decode(args)
    except ValueError:
        return False
    return isinstance(v, dict) and end == len(args)


class NemoChonk:
    name = "nemochonk"
    seg = "[INST]"   # serve.py cuts a prompt into turns before each of these, for its token cache and the ids of earlier replies
    head_max = 4096  # a turn opens before the user's text here ([INST] text [/INST] reply), so a reply's head is as long as that text
    drop_eos = True    # serve.py leaves the end-of-reply token (the eos id) out of the text: under ignore_eos it comes mid-reply
    no_grammar = True  # nc_server cannot constrain a reply: serve.py validates a strict schema's answer and asks again instead

    @staticmethod
    def force(fn=None):
        """How a reply that must be a call opens (tool_choice required, or a function's name), in the model's own markup."""
        return TC + (fn + ARGS if fn else "")

    def template_kwargs(self, kw):
        kw = dict(kw)
        on = kw.pop("enable_thinking", True)
        eff = kw.get("reasoning_effort")
        if not on or (eff is not None and str(eff).lower() in ("none", "off")):
            # Thinking off (lane nemochonk, 17 Dec): the template's lowest effort ("low") still reasons for > 1,024
            # tokens on agent-sized tasks, so "off" renders low AND opens the reply with an empty, closed think block
            # (prompt below). Not an official Mistral mode: measured separately (README, nemochonk-2026-12-17).
            # INFERD_NC_THINK_OFF=low: thinking off is plain effort low WITH its reasoning (Mistral's lowest supported
            # setting; the benchmark arm "what a user gets"), no empty think block.
            kw["reasoning_effort"] = "low"
            if os.environ.get("INFERD_NC_THINK_OFF", "empty") != "low":
                kw["_nc_nothink"] = True
        elif eff is not None:
            kw["reasoning_effort"] = _EFFORT.get(str(eff).lower(), "high")
        return kw

    def prompt(self, text, kw):
        if not kw.get("_nc_nothink"):
            return text
        # INFERD_NC_THINK_HISTORY=1: with thinking off every reply opened with a closed, empty think block. Shown again before the
        # conversation's earlier replies, the next prompt is what the engine already holds and it reads the new turn only; without it
        # a next turn leaves the cached tokens at the start of the last reply and reads all of it again.
        if os.environ.get("INFERD_NC_THINK_HISTORY", "0") == "1":
            text = _REPLY_START.sub(r"\1[THINK][/THINK]", text)
        return text + "[THINK][/THINK]"

    def think_end(self, kw):
        """The end-of-thinking token a thinking budget appends (serve.py TB_BRIDGE); None with thinking off."""
        return None if kw.get("_nc_nothink") else ETHINK

    @staticmethod
    def _st():
        return {"mode": "content", "buf": "", "name": "", "call": None}

    def _end_call(self, st, c):
        """The call's arguments ended ([TOOL_CALLS] or the end of the reply)."""
        call, name = st["call"], st["name"]
        out = []
        if call is None:  # [TOOL_CALLS]name with no [ARGS]
            if name.strip():
                c.append(f"<tool_call>\n<function={name.strip()}>\n</function>\n</tool_call>")
        else:
            call.feed("}", out)
            if call.close(out):
                c.extend(out)
            elif not call.sent:  # malformed arguments before anything went out: keep them visible as text
                raw = call.raw[len(_PRE):-1]
                c.append(f"{TC}{name}{ARGS}{raw}")
        st["mode"], st["call"], st["name"] = "content", None, ""

    def _run(self, st, piece, final):
        r, c = [], []
        b = st["buf"] + piece
        if final and b.endswith(EOS):
            b = b[:-len(EOS)]
        while b:
            m = _ANY.search(b)
            k = 0 if (m or final) else _hold(b)
            end = m.start() if m else len(b) - k
            text = b[:end]
            mode = st["mode"]
            if text:
                if mode == "content":
                    c.append(text)
                elif mode == "think":
                    r.append(text)
                elif mode == "name":
                    st["name"] += text
                else:
                    out = []
                    st["call"].feed(text, out)
                    c.extend(out)
            if not m:
                b = b[len(b) - k:] if k else ""
                break
            tok, b = m.group(0), b[m.end():]
            if mode == "args" and _in_string(st["call"].raw):  # a marker's text inside an argument's string is part of it
                out = []
                st["call"].feed(tok, out)
                c.extend(out)
                continue
            if mode in ("name", "args") and tok in (TC, THINK, ETHINK):
                self._end_call(st, c)
                mode = "content"
            if tok == THINK:
                st["mode"] = "think"
            elif tok == ETHINK:
                st["mode"] = "content"
            elif tok == TC:
                st["mode"], st["name"] = "name", ""
            elif tok == ARGS:
                if mode == "name":
                    st["call"] = _Call(st["name"].strip() or None)
                    st["call"].feed(_PRE, [])
                    st["mode"] = "args"
                elif mode == "args":
                    pass
                else:
                    (r if mode == "think" else c).append(tok)
        st["buf"] = b
        if final:
            # A reply ends AT </s> and its text never comes (serve.py: "no token event carried it"), so nothing follows the
            # last call of a reply: it is complete when its arguments are whole JSON. Until 25 Dec 2026 it waited for "</s>",
            # and every served call came back as incomplete_tool_call. What is no JSON at all still goes out as text.
            if st["mode"] == "args" and (_whole(st["call"].raw[len(_PRE):]) or st["call"].state == "bad"):
                self._end_call(st, c)
            if st["mode"] == "args":  # cut off inside a call (max_tokens): an open call, never its JSON as text
                call = st["call"]
                if not call.sent:
                    c.append(f"<tool_call>\n<function={call.hname}>\n" if call.hname else "<tool_call>\n")
            st["mode"], st["call"], st["name"], st["buf"] = "content", None, "", ""
        r, c = "".join(r), "".join(c)
        return (r or None), (c or None)

    def split(self, state, piece):
        return self._run(state.setdefault("nc", self._st()), piece, False)

    def drain(self, state, tail):
        return self._run(state.setdefault("nc", self._st()), tail or "", True)

    def final(self, text):
        r, c = self._run(self._st(), text, True)
        return r, (c or "")
