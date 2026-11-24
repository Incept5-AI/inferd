# INFERD_GEN_IDS (serve.py, fn-decode c38): an earlier assistant turn enters the next prompt as the ids the engine
# generated, not its text re-tokenised. stdlib unittest on a real Qwen3.8 tokenizer (TOKENIZER=<dir>, else the first
# Qwen3.8 checkpoint in the HF cache; skipped without one). Checks: a reply whose generated ids are NOT the canonical
# tokenisation of its text comes back as those ids (mode 1) and as the canonical ids in modes 0 / 2; a canonical reply
# gives byte-identical prompts in every mode (no change for requests that never diverge); a reply that holds the turn-end
# token or a prompt without an assistant header registers nothing.
#   python3 frontend/test_gen_ids.py
import array, ast, glob, os, sys, threading, unittest

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve.py")
_NAMES = ("_answers_rerendered", "_reply_end", "gen_ids_begin", "gen_ids_register", "_gen_ids_piece", "encode_cached",
          "_seg_cost", "_gen_skip", "_trims_answers", "tail_ws_classes")


def _tok_dir():
    d = os.environ.get("TOKENIZER")
    if d:
        return d
    for pat in ("~/.cache/huggingface/hub/models--*Qwen3.8*/snapshots/*", "~/models/*Qwen3.8*"):
        for c in sorted(glob.glob(os.path.expanduser(pat))):
            if os.path.exists(os.path.join(c, "tokenizer_config.json")):
                return c
    return None


def load(mode):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(_tok_dir())
    tree = ast.parse(open(_SRC).read())
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in _NAMES]
    ns = {"os": os, "sys": sys, "tok": tok, "array": array, "threading": threading, "_SEG": "<|im_start|>",
          "_seg_cache": {}, "_seg_bytes": 0, "_SEG_MAX_BYTES": 64 << 20, "_SEG_ENTRY": 232, "_seg_lock": threading.Lock(),
          "_GEN_IDS": mode, "_reply_ids": {}, "_reply_bytes": 0, "_REPLY_MAX_BYTES": 64 << 20,
          "_gen_stats": {"registered": 0, "used": 0, "differ": 0}, "_ADM_LOG": False, "template_kw": lambda kw: kw}
    exec(compile(ast.Module(body=fns, type_ignores=[]), _SRC, "exec"), ns)
    os.environ.pop("INFERD_GEN_SNAP", None)
    ns["GEN_SNAP"] = ns["_answers_rerendered"]()
    ns["_REPLY_END"] = ns["_reply_end"]()
    ns["TAIL_TRIM"] = ns["_trims_answers"]()
    return ns, tok


_CLASSES = {}


def classes(ns, tok):
    """The vocab op's tail_ws table (serve.py tail_ws_classes) as a dict, computed once per tokenizer."""
    k = id(tok.__class__), len(tok)
    if k not in _CLASSES:
        _CLASSES[k] = dict(map(tuple, ns["tail_ws_classes"]()))
    return _CLASSES[k]


def engine_stable_end(P, gen, cls, stop_ids):
    """Scheduler::tail_note (src/core/scheduler.h, SNAP_TAIL) replayed: the deepest position the next prompt reproduces."""
    stable, lead = P, False
    for k, t in enumerate(gen):
        pos = P + k
        if t in stop_ids:
            if not lead and stable == pos:
                stable = pos + 1
            break
        c = cls.get(t, 0)
        if k == 0 and c & 4:
            lead = True
        if lead or c & 2:
            continue
        stable = pos if c & 1 else pos + 1
    return stable


U1 = {"role": "user", "content": "Write a tiny Python function."}
U2 = {"role": "user", "content": "Now explain it."}
REPLY = "Here it is:\n\n```python\ndef f(x):\n        return x  +   1\n```"
TRAIL = REPLY + "\n\n  "  # a reply cut after whitespace: the template trims it


def noncanonical(tok, text):
    """Ids that decode to text but differ from tok.encode(text): the text split at a point inside a token."""
    canon = tok.encode(text, add_special_tokens=False)
    for cut in range(1, len(text)):
        g = tok.encode(text[:cut], add_special_tokens=False) + tok.encode(text[cut:], add_special_tokens=False)
        if g != canon and tok.decode(g, skip_special_tokens=False) == text:
            return g, canon
    raise AssertionError("no non-canonical split found")


@unittest.skipUnless(_tok_dir(), "no Qwen3.8 tokenizer (TOKENIZER=<dir>)")
class GenIds(unittest.TestCase):
    def run_turn(self, mode, gen_of, done="length"):
        ns, tok = load(mode)
        if ns["_REPLY_END"] is None:  # Qwen3.5 / 3.6 drop the empty think block from earlier turns: not exact, GEN_IDS off
            self.skipTest("this template does not re-render answers as generated (GEN_IDS stays off)")
        p1 = tok.apply_chat_template([U1], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        P = ns["encode_cached"](p1)
        hdr = ns["gen_ids_begin"](P)
        self.assertIsNotNone(hdr)
        G = gen_of(tok)
        ns["gen_ids_register"](hdr, list(G), done)
        p2 = tok.apply_chat_template([U1, {"role": "assistant", "content": REPLY}, U2], add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
        return ns, tok, P, G, ns["encode_cached"](p2), tok.encode(p2, add_special_tokens=False)

    def test_noncanonical_spliced(self):
        ns, tok, P, G, T, canon = self.run_turn(1, lambda t: noncanonical(t, REPLY)[0])
        self.assertEqual(T[:len(P) + len(G)], P + G, "mode 1: the next prompt continues with the generated ids")
        self.assertNotEqual(T, canon)
        self.assertEqual(tok.decode(T, skip_special_tokens=False), tok.decode(canon, skip_special_tokens=False))
        self.assertEqual(ns["_gen_stats"]["differ"], 1)

    def test_noncanonical_logged_only(self):
        for mode in (0, 2):
            ns, tok, P, G, T, canon = self.run_turn(mode, lambda t: noncanonical(t, REPLY)[0])
            self.assertEqual(T, canon, f"mode {mode}: unchanged (canonical) prompt")

    def test_canonical_identical(self):
        for mode in (0, 1, 2):
            ns, tok, P, G, T, canon = self.run_turn(mode, lambda t: t.encode(REPLY, add_special_tokens=False))
            self.assertEqual(T, canon, f"mode {mode}: a canonical reply gives the same prompt ids")

    def test_trailing_whitespace_trimmed(self):
        ns, tok, P, G, T, canon = self.run_turn(1, lambda t: noncanonical(t, REPLY)[0] + t.encode("\n\n  ", add_special_tokens=False))
        self.assertEqual(T[:len(P) + len(G) - 1][:len(P)], P)
        g = noncanonical(tok, REPLY)[0]
        self.assertEqual(T[:len(P) + len(g)], P + g, "trimmed reply: the generated ids up to the trimmed end")

    def test_stop_token_and_guards(self):
        end_id = lambda t: t.convert_tokens_to_ids("<|im_end|>")
        ns, tok, P, G, T, canon = self.run_turn(1, lambda t: noncanonical(t, REPLY)[0] + [end_id(t)], done="stop")
        self.assertEqual(T[:len(P) + len(G) - 1], P + G[:-1], "a generated turn end is the template's own")
        ns, tok, P, G, T, canon = self.run_turn(1, lambda t: noncanonical(t, REPLY)[0], done="error: x")
        self.assertEqual(T, canon, "errors register nothing")
        ns, tok = load(1)
        if ns["_REPLY_END"] is None:
            return
        self.assertIsNone(ns["gen_ids_begin"](tok.encode("plain text without a header", add_special_tokens=False)))


@unittest.skipUnless(_tok_dir(), "no Qwen3.8 tokenizer (TOKENIZER=<dir>)")
class TailTrim(unittest.TestCase):
    """SNAP_TAIL (fn-decode c44): the follow-up of a reply whose tail the template strips leaves the generated ids exactly
    where the engine's rule (tail_note over the vocab op's classes) says, never before it: a snapshot at or below the
    engine's stable end is always on the follow-up's path. The fnL-d1 miss: a 512-token length cut ending in a newline
    token then indentation, on a block boundary."""

    def turn(self, content_of, done="length", mode=1):
        ns, tok = load(mode)
        if ns["_REPLY_END"] is None:
            self.skipTest("this template does not re-render answers as generated")
        self.assertTrue(ns["TAIL_TRIM"], "Qwen3.8 trims earlier answers: tail_trim must be on")
        p1 = tok.apply_chat_template([U1], add_generation_prompt=True, tokenize=False, enable_thinking=False)
        P = ns["encode_cached"](p1)
        G = content_of(tok)
        ns["gen_ids_register"](ns["gen_ids_begin"](P), list(G), done)
        end_id = tok.convert_tokens_to_ids("<|im_end|>")
        text = tok.decode([t for t in G if t != end_id], skip_special_tokens=False)  # what the client got back
        p2 = tok.apply_chat_template([U1, {"role": "assistant", "content": text}, U2], add_generation_prompt=True,
                                     tokenize=False, enable_thinking=False)
        T = ns["encode_cached"](p2)
        self.assertEqual(tok.decode(T, skip_special_tokens=False), p2, "the prompt ids spell the template's text")
        div = next((i for i in range(min(len(T), len(P) + len(G))) if T[i] != (P + G)[i]), min(len(T), len(P) + len(G)))
        return ns, tok, P, G, T, div, engine_stable_end(len(P), G, classes(ns, tok), {end_id})

    def check(self, label, content_of, done="length", exact=None):
        ns, tok, P, G, T, div, stable = self.turn(content_of, done)
        self.assertGreaterEqual(div, stable, f"{label}: the follow-up leaves the generated ids at {div}, before the engine's "
                                f"stable end {stable}: a snapshot the engine keeps would be off its path")
        if exact is not None:
            self.assertEqual(div - len(P), exact, f"{label}: divergence at reply token {div - len(P)} (want {exact})")
        return ns, tok, P, G, div, stable

    def test_newline_then_indent_length_cut(self):
        # The fnL-d1 shape: code cut by max_tokens right after a line break and the next line's indentation.
        body = REPLY.replace("\n```", "") + "\n    y = f(2)\n        "
        ns, tok, P, G, div, stable = self.check("newline + indent", lambda t: noncanonical(t, body)[0])
        self.assertLess(div, len(P) + len(G) - 1, "the trim reaches back 2+ tokens: the end-of-turn snapshot would be off the path")
        self.assertEqual(div, stable, "the engine's stable end is exact here (no slack)")

    def test_trim_inside_a_token(self):
        for tail in ("\n", ".\n\n", ":\n   ", ")\n\t", " \n"):
            body = "Here is the list:\n- one\n- two" + tail
            self.check(f"tail {tail!r}", lambda t: t.encode(body, add_special_tokens=False))
            self.check(f"tail {tail!r} (stop)", lambda t: t.encode(body, add_special_tokens=False) + [t.convert_tokens_to_ids("<|im_end|>")],
                       done="stop")

    def test_stable_tail_unchanged(self):
        # No trailing whitespace: the whole reply (and a generated turn end) is reproduced, and the engine's stable end is
        # the reply's end: SNAP_TAIL changes nothing for these turns.
        ns, tok, P, G, div, stable = self.check("no whitespace", lambda t: noncanonical(t, REPLY)[0], exact=None)
        self.assertEqual(stable, len(P) + len(G))
        self.assertEqual(div, len(P) + len(G))
        end_id = tok.convert_tokens_to_ids("<|im_end|>")
        ns, tok, P, G, div, stable = self.check("stop", lambda t: t.encode(REPLY, add_special_tokens=False) + [end_id], done="stop")
        self.assertEqual(stable, len(P) + len(G), "an untrimmed reply's turn end is reproduced")

    def test_utf8_cut(self):
        # A length cut inside a multi-byte character: the client's text ends in U+FFFD and the reply is spliced whole.
        def gen(t):
            ids = t.encode(REPLY + " 🦜🦜", add_special_tokens=False)
            for cut in range(len(ids) - 1, 0, -1):
                if t.decode(ids[:cut], skip_special_tokens=False).endswith("\ufffd"):
                    return ids[:cut]
            self.skipTest("no multi-token character in this vocabulary")
        ns, tok, P, G, div, stable = self.check("utf-8 cut", gen)
        self.assertEqual(div, len(P) + len(G), "spliced whole: the next prompt holds every generated id")
        self.assertEqual(stable, len(P) + len(G))

    def test_leading_whitespace(self):
        ns, tok, P, G, div, stable = self.check("leading", lambda t: t.encode("  " + REPLY, add_special_tokens=False))
        self.assertEqual(stable, len(P), "a leading strip moves every position: the engine expects nothing of the reply")

    def test_sweep(self):
        # Every tail of whitespace runs after several endings: the follow-up never leaves the generated ids before the
        # engine's stable end, and on average at it.
        n = slack = 0
        for end in ("x", ")", ".", ":", "}", "1", "é", "日"):
            for ws in ("", " ", "\n", "\n\n", "  \n", "\n    ", "\n\t\t", " \n \n", "\r\n"):
                body = REPLY + "\n" + end + ws
                for done, extra in (("length", []), ("stop", ["<|im_end|>"])):
                    ns, tok, P, G, div, stable = self.check(f"{end!r}{ws!r} {done}", lambda t: t.encode(body, add_special_tokens=False)
                                                            + [t.convert_tokens_to_ids(x) for x in extra], done=done)
                    n += 1
                    slack += div - stable
        print(f"\n  tail sweep: {n} replies, the follow-up leaves the ids on average {slack / n:.2f} tokens after the stable end")


if __name__ == "__main__":
    unittest.main()
