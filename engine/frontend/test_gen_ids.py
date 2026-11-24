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
          "_seg_cost")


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
          "_gen_stats": {"registered": 0, "used": 0, "differ": 0}}
    exec(compile(ast.Module(body=fns, type_ignores=[]), _SRC, "exec"), ns)
    os.environ.pop("INFERD_GEN_SNAP", None)
    ns["GEN_SNAP"] = ns["_answers_rerendered"]()
    ns["_REPLY_END"] = ns["_reply_end"]()
    return ns, tok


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


if __name__ == "__main__":
    unittest.main()
