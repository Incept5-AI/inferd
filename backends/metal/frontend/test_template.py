# The thinking switch against the checkpoint's own chat template (IDEAS #95; tokenizer only: no engine, no model).
# serve.py's render path (check_chat -> apply_context -> render) must produce, token for token, what the template itself
# renders with the kwargs THAT TEMPLATE reads, for thinking off, thinking on, an assistant turn with reasoning in the
# history, and every effort level the front end accepts; and serve.py's THINK_START / THINK_END must be single tokens of
# the vocabulary. Hy4 failed all of this until 5f1f4da: its template has no enable_thinking switch (reasoning_effort
# no_think / high / max) and its think tokens are <think:opensource>, so thinking-off requests ran in reasoning mode.
#
#   python3 frontend/test_template.py                               # miniature templates of each family (always run)
#   TOKENIZERS=<model dir>[:<model dir>...] python3 frontend/test_template.py     # plus real checkpoints
#   python3 frontend/test_template.py --report <model dir>...       # one JSON line per checkpoint (the audit table)
#
# What "the kwargs the template reads" means is derived here from the template's text and the vocabulary, not taken from
# serve.py (control() below). A new family whose switch is none of these fails with "unknown thinking control": add its
# case here and to serve.py together.
#   enable_thinking   the template reads enable_thinking (Qwen3.5 / 3.6 / 3.8, DeepSeek V4.1): off = enable_thinking false
#   no_think          reasoning_effort no_think / high / max (Hy4): off = reasoning_effort "no_think"
#   always-open       no switch, the generation prompt always opens a think block (GLM-5.3, GLM-5.3-Flash): off = the
#                     template's render plus the closing think token (the empty block those templates give earlier turns)
#   segments          Inkling 2 (reply segments, no think tokens): off = reasoning_effort "none" plus an opened text segment
#   atem              Muse Glimmer (ATEM channels, no think tokens: the template renders reasoning as a "<|start|>assistant
#                     to=self<|message|>" message and reads reasoning_effort low / medium / high / xhigh, default xhigh;
#                     it has no off switch): off = reasoning_effort "low" plus the user channel opened (" to=user<|message|>",
#                     profiles/glimmer.py); on and the default = reasoning_effort "medium" (inferd's default for this family:
#                     the template's own xhigh is never a silent default, house rule); efforts pass through unchanged
# One checkpoint per process (serve.py binds its tokenizer at import), so the parent runs a child per directory.
import asyncio, json, os, re, subprocess, sys, tempfile, types, unittest

HERE = os.path.dirname(os.path.abspath(__file__))
SYS = {"role": "system", "content": "You are a terse assistant."}
U1 = {"role": "user", "content": "What is 17 * 3?"}
A1 = {"role": "assistant", "content": "51", "reasoning_content": "17 * 3 = 51."}
U2 = {"role": "user", "content": "And plus 4?"}
PROBES = {"first turn": [SYS, U1], "history": [SYS, U1, A1, U2]}
OFF = {"enable_thinking false": {"enable_thinking": False},
       "chat_template_kwargs": {"chat_template_kwargs": {"enable_thinking": False}},
       "inferd.effort none": {"inferd": {"effort": "none"}}}
# An effort the template rejects may be served as its nearest level (xhigh -> max, low / medium -> high), never as an error.
ALIAS = {"xhigh": ["max"], "medium": ["high"], "low": ["high"]}
SEG_OPEN = "<|message_model|><|content_text|>"
ATEM_OFF = " to=user<|message|>"
ATEM_DEFAULT = {"reasoning_effort": "medium"}


def control(tpl, vocab):
    """-> (kind, off kwargs, off suffix, on kwargs, think open token, think close token) from the template and vocabulary."""
    if "<|content_thinking|>" in vocab:
        return "segments", {"reasoning_effort": "none"}, SEG_OPEN, {}, None, None
    if all(t in vocab for t in ("<|start|>", "<|message|>", "<|eom|>")) and "to=self" in tpl and \
            re.search(r"\breasoning_effort\b", tpl):
        return "atem", {"reasoning_effort": "low"}, ATEM_OFF, dict(ATEM_DEFAULT), None, None
    opens = sorted(t for t in vocab if re.fullmatch(r"<think(:\w+)?>", t) and "</" + t[1:] in vocab)
    if len(opens) != 1:
        return f"unknown thinking control (think tokens in the vocabulary: {opens})", {}, "", {}, None, None
    o, c = opens[0], "</" + opens[0][1:]
    if re.search(r"\benable_thinking\b", tpl):
        return "enable_thinking", {"enable_thinking": False}, "", {"enable_thinking": True}, o, c
    if re.search(r"""["']no_think["']""", tpl):
        return "no_think", {"reasoning_effort": "no_think"}, "", {}, o, c
    return "always-open", {}, c, {}, o, c


def check(model):
    """Import serve.py on one checkpoint's tokenizer -> {"kind", "think", "fail": [...], "off"/"on"/"history": bool, ...}."""
    sys.modules.setdefault("vision", types.SimpleNamespace(has_images=lambda msgs: False))  # no MLX here
    sys.argv = ["serve.py", "--model", model, "--socket", "/nonexistent.sock"]
    os.environ.pop("INFERD_API_KEY", None)
    sys.path.insert(0, HERE)
    import serve as S
    tok, vocab, fail = S.tok, S.tok.get_vocab(), []
    tpl = getattr(tok, "chat_template", None) or ""
    kind, off_kw, off_sfx, on_kw, t_open, t_close = control(tpl, vocab)
    profile = getattr(S, "PROFILE", None)
    out = {"model": model, "kind": kind, "think": [t_open, t_close], "serve_think": [S.THINK_START, S.THINK_END],
           "profile": getattr(profile, "name", None), "fail": fail, "efforts": {}}
    if kind.startswith("unknown") or not tpl:
        fail.append(kind if tpl else "the checkpoint has no chat template")
        return out
    if profile is None:  # serve.py splits the reply on THINK_END and closes blocks with it: both must be real tokens
        for name, ours, theirs in (("THINK_START", S.THINK_START, t_open), ("THINK_END", S.THINK_END, t_close)):
            if ours != theirs or len(tok.encode(ours, add_special_tokens=False)) != 1:
                fail.append(f"{name} {ours!r} is not the vocabulary's think token {theirs!r}")
    elif kind == "segments" and any(len(tok.encode(t, add_special_tokens=False)) != 1 for t in ("<|message_model|>", "<|content_text|>")):
        fail.append("the profile's segment markers are not single tokens")
    elif kind == "atem" and any(len(tok.encode(t, add_special_tokens=False)) != 1 for t in ("<|start|>", "<|message|>", "<|eom|>")):
        fail.append("the ATEM channel markers are not single tokens")
    ids = {t: vocab.get(t) for t in (t_open, t_close) if t}

    def ours(msgs, req):
        body = S.check_chat({"model": "probe", "messages": [dict(m) for m in msgs], **json.loads(json.dumps(req))})
        body, _ = asyncio.run(S.apply_context(body))
        p, thinking = S.render(body)
        return p["tokens"], thinking

    def theirs(msgs, kw, suffix=""):
        text = tok.apply_chat_template([dict(m) for m in msgs], add_generation_prompt=True, tokenize=False, **kw)
        return tok.encode(text + suffix, add_special_tokens=False)

    def block_open(tokens):  # does the prompt end inside a think block?
        last = lambda i: max((n for n, t in enumerate(tokens) if t == i), default=-1)
        return last(ids[t_open]) > last(ids[t_close])

    def same(what, got, want):
        if got != want:
            n = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
            fail.append(f"{what}: {len(got)} tokens, the template renders {len(want)}; first difference at {n}: ours "
                        f"{tok.decode(got[n:n + 6])!r}, template {tok.decode(want[n:n + 6])!r}")
        return got == want

    res = {"off": True, "on": True, "history": True}
    for pn, msgs in PROBES.items():
        key = "history" if pn == "history" else None
        want_off, want_on = theirs(msgs, off_kw, off_sfx), theirs(msgs, on_kw)
        want_default = theirs(msgs, on_kw if kind == "atem" else {})  # atem: inferd's default effort, not the template's
        if want_off == want_on:
            fail.append(f"{pn}: the template's own off and on renders are the same (control() misreads this template)")
        for rn, req in OFF.items():
            what = f"{pn}, thinking off ({rn})"
            try:
                got, thinking = ours(msgs, req)
            except Exception as e:  # noqa: BLE001 (any failure to render a documented switch is a finding)
                fail.append(f"{what}: {type(e).__name__}: {e}")
                res["off"] = False
                continue
            ok = same(what, got, want_off)
            if thinking:
                ok = False
                fail.append(f"{what}: render reports thinking on")
            if t_open and block_open(got):
                ok = False
                fail.append(f"{what}: the prompt ends inside an open {t_open} block (the model will reason)")
            res["off"] &= ok
            if key:
                res[key] &= ok
        for rn, req, want in (("default", {}, want_default), ("enable_thinking true", {"enable_thinking": True}, want_on)):
            what = f"{pn}, thinking on ({rn})"
            try:
                got, thinking = ours(msgs, req)
            except Exception as e:  # noqa: BLE001
                fail.append(f"{what}: {type(e).__name__}: {e}")
                res["on"] = False
                continue
            ok = same(what, got, want)
            if profile is None and not thinking:
                ok = False
                fail.append(f"{what}: render reports thinking off")
            if t_open and not block_open(got):
                ok = False
                fail.append(f"{what}: the prompt does not open a {t_open} block, but the reply will be split on {t_close}")
            res["on"] &= ok
            if key:
                res[key] &= ok
    msgs = PROBES["history"]
    for e in S.EFFORTS:
        if e == "none":
            continue
        want = native = None
        for cand in [e] + ALIAS.get(e, []):
            try:
                want, native = theirs(msgs, {**on_kw, "reasoning_effort": cand}), cand
                break
            except Exception:  # noqa: BLE001 (the template rejects this level: try its nearest)
                continue
        what = f"effort {e}"
        try:
            got, thinking = ours(msgs, {"inferd": {"effort": e}})
        except Exception as ex:  # noqa: BLE001
            fail.append(f"{what}: {type(ex).__name__}: {ex}")
            out["efforts"][e] = "error"
            continue
        if want is None:
            fail.append(f"{what}: the template accepts neither {e!r} nor {ALIAS.get(e)}")
        elif same(what + f" (template reasoning_effort {native!r})", got, want) and (thinking or profile is not None):
            out["efforts"][e] = native + (" (= the default render)" if want == theirs(msgs, on_kw) else "")
        else:
            out["efforts"][e] = "mismatch"
            if not thinking and profile is None:
                fail.append(f"{what}: render reports thinking off")
    out.update(res)
    return out


# ---- miniature templates: one per family, on a byte-level tokenizer built here (no checkpoint needed) ----------------
MINI = {
    "qwen (enable_thinking, efforts xhigh / medium / low)": (["<|im_start|>", "<|im_end|>", "<think>", "</think>"], """\
{%- if enable_thinking is undefined or enable_thinking is true %}{%- set e = reasoning_effort|default('xhigh') %}\
{%- if e not in ('xhigh', 'medium', 'low') %}{{ raise_exception('Unexpected reasoning effort ' ~ e) }}{%- endif %}\
<|im_start|>system\neffort {{ e }}<|im_end|>\n{%- endif %}\
{%- for m in messages %}<|im_start|>{{ m.role }}\n{%- if m.role == 'assistant' %}<think>\n\
{{ m.reasoning_content|default('') }}\n</think>\n\n{%- endif %}{{ m.content }}<|im_end|>\n{%- endfor %}\
{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined and enable_thinking is false %}\
<think>\n\n</think>\n\n{%- else %}<think>\n{%- endif %}{%- endif %}"""),
    "glm (no switch, always opens <think>)": (["<|system|>", "<|user|>", "<|assistant|>", "<think>", "</think>"], """\
<|system|>Reasoning Effort: {{ reasoning_effort if reasoning_effort is defined and reasoning_effort in ['low', 'high'] \
else 'max' }}{%- for m in messages %}<|{{ m.role }}|>{%- if m.role == 'assistant' %}<think>\
{{ m.reasoning_content|default('') }}</think>{%- endif %}{{ m.content }}{%- endfor %}\
{%- if add_generation_prompt %}<|assistant|><think>{%- endif %}"""),
    "hy4 (reasoning_effort no_think / high / max, suffixed think tokens)": (
        ["<s:o>", "<m:o>", "<e:o>", "<think:o>", "</think:o>"], """\
{%- if not reasoning_effort is defined %}{%- set reasoning_effort = 'high' %}\
{%- elif reasoning_effort not in ['max', 'high', 'no_think'] %}{{ raise_exception('reasoning_effort error') }}{%- endif %}\
<s:o>mode<m:o>reasoning_effort:{{ reasoning_effort }}<e:o>\
{%- for m in messages %}<s:o>{{ m.role }}<m:o>{%- if m.role == 'assistant' %}<think:o>\
{%- if reasoning_effort != 'no_think' %}{{ m.reasoning_content|default('') }}{%- endif %}</think:o>{%- endif %}\
{{ m.content }}<e:o>{%- endfor %}\
{%- if add_generation_prompt %}<s:o>assistant<m:o><think:o>{%- if reasoning_effort == 'no_think' %}</think:o>{%- endif %}\
{%- endif %}"""),
    "deepseek (enable_thinking alias, efforts low / medium / high / max)": (
        ["<|User|>", "<|Assistant|>", "<|System|>", "<|eos|>", "<think>", "</think>"], """\
{%- set on = enable_thinking is not defined or enable_thinking %}\
{%- if reasoning_effort is not defined %}{%- set reasoning_effort = "high" %}{%- endif %}\
{%- set effort_map = {"low": 50, "medium": 62, "high": 75, "max": 100} %}\
{%- if reasoning_effort not in effort_map %}{{ raise_exception("Invalid reasoning effort") }}{%- endif %}\
{%- if on %}<|System|>Reasoning Effort: {{ effort_map[reasoning_effort] }}{%- endif %}\
{%- for m in messages %}{%- if m.role == 'assistant' %}{{ m.content }}<|eos|>{%- else %}\
<|{{ 'System' if m.role == 'system' else 'User' }}|>{{ m.content }}{%- endif %}{%- endfor %}\
{%- if add_generation_prompt %}<|Assistant|>{{ "<think>" if on else "</think>" }}{%- endif %}"""),
    "glimmer (ATEM channels, reasoning_effort low..xhigh, no off switch)": (
        ["<|start|>", "<|eot|>", "<|message|>", "<|eom|>"], """\
{%- set reasoning_effort = reasoning_effort | default('xhigh', true) -%}\
{%- if reasoning_effort not in ['low', 'medium', 'high', 'xhigh'] -%}{{ raise_exception('Unsupported reasoning_effort') }}\
{%- endif -%}<|start|>system<|message|>Reasoning strength: {{ reasoning_effort }}.<|eot|>\
{%- for m in messages -%}{%- if m.role == 'assistant' -%}{%- if m.reasoning_content -%}\
<|start|>assistant to=self<|message|>{{ m.reasoning_content }}<|eom|>{%- endif -%}\
<|start|>assistant to=user<|message|>{{ m.content }}<|eot|>{%- else -%}\
<|start|>{{ m.role }}<|message|>{{ m.content }}<|eot|>{%- endif -%}{%- endfor -%}\
{%- if add_generation_prompt -%}<|start|>assistant{%- endif -%}""", {"model_type": "muse_glimmer"}),
}


def mini_dir(specials, template, cfg=None):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate(sorted(pre_tokenizers.ByteLevel.alphabet()))}, merges=[]))
    t.pre_tokenizer, t.decoder = pre_tokenizers.ByteLevel(add_prefix_space=False), decoders.ByteLevel()
    t.add_special_tokens(specials)
    d = tempfile.mkdtemp(prefix="inferd-test-template-")
    PreTrainedTokenizerFast(tokenizer_object=t).save_pretrained(d)
    with open(os.path.join(d, "chat_template.jinja"), "w") as f:
        f.write(template)
    with open(os.path.join(d, "config.json"), "w") as f:
        json.dump({"eos_token_id": [t.token_to_id(specials[1])], **(cfg or {})}, f)
    return d


def run_child(model):
    r = subprocess.run([sys.executable, os.path.abspath(__file__), "--one", model], capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        return {"model": model, "kind": "?", "fail": [f"child failed: {r.stderr.strip().splitlines()[-1:]}"]}
    return json.loads(r.stdout.strip().splitlines()[-1])


class Template(unittest.TestCase):
    def test_families(self):
        for name, (specials, template, *cfg) in MINI.items():
            with self.subTest(family=name):
                self.assertEqual(run_child(mini_dir(specials, template, *cfg))["fail"], [])

    def test_checkpoints(self):
        dirs = [d for d in os.environ.get("TOKENIZERS", "").split(":") if d]
        if not dirs:
            self.skipTest("TOKENIZERS not set")
        for d in dirs:
            with self.subTest(d=d):
                self.assertEqual(run_child(d)["fail"], [])


if __name__ == "__main__":
    if sys.argv[1:2] == ["--one"]:
        print(json.dumps(check(sys.argv[2])))
    elif sys.argv[1:2] == ["--report"]:
        for d in sys.argv[2:]:
            print(json.dumps(run_child(d)), flush=True)
    else:
        unittest.main()
