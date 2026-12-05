# The front end's view of a GGUF file (gguf_view.py, 0.5.1). Two parts:
#   Synthetic (always): tiny GGUF files written here (a byte-level BPE vocabulary, qwen35 metadata, a few tensor infos)
#     -> the view's files, the tokenizer transformers builds from it, stop ids, sampling defaults, the template verbatim,
#     --tokenizer folders, the dry run, the cache stamp, and every refusal (no magic, truncated, split, architecture,
#     tensor type, tokenizer model / pre-tokenizer, no tokenizer, no template, no eos, a mismatched tokenizer folder).
#   Real pairs (when present): GGUF_PAIRS="file.gguf=hf_dir[,...]" (default: the 27B / 9B / 4B GGUFs in ~/models/gguf
#     beside their MLX folders). The tokenizer built from the GGUF against the Hugging Face tokenizer of the same model:
#     same vocabulary, special ids, eos / pad, token ids and decodes over a corpus (the repo's docs and front-end sources
#     plus multilingual / special-token / whitespace strings), every id decoded alone, and the stop ids serve.py derives.
#     The chat template: the GGUF's own text verbatim; with --tokenizer <hf_dir> the rendering equals the HF folder's on
#     every probe conversation; the GGUF template's renders against HF's are reported (they differ by the GGUF author's
#     edits, e.g. Unsloth's Qwen3.5 small-model GGUFs default thinking off), not asserted.
#   python3 frontend/test_gguf_view.py      (stdlib unittest; transformers for the tokenizer checks; no engine, no model)
import json, os, struct, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gguf_view  # noqa: E402

try:
    import transformers  # noqa: F401
    from transformers import AutoTokenizer
    transformers.logging.set_verbosity_error()
except ImportError:
    AutoTokenizer = None


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def _put(p, text):
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


def _bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return [chr(c) for c in cs]


TPL = "{%- for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{%- endfor %}" \
      "{%- if add_generation_prompt %}<|im_start|>assistant\n{%- if enable_thinking is defined and enable_thinking is false %}" \
      "<think>\n\n</think>\n\n{%- endif %}{%- endif %}"


def write_gguf(path, kv=None, drop=(), tensors=None, truncate=None):
    """A small GGUF v3: metadata (str / u32 / f32 / bool / arrays) and tensor infos (no data needed by the view)."""
    base = _bytes_to_unicode()
    words = ["Ġt", "he", "Ġthe", "ll", "llo", "Ġhe", "Ġhello"]
    toks = base + words + ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<|fim_prefix|>",
                           "<|image_pad|>", "[PAD1]", "[PAD2]"]
    types = [1] * (len(base) + len(words)) + [3, 3, 3, 4, 4, 3, 3, 5, 5]
    meta = {"general.architecture": "qwen35", "general.name": "Tiny", "qwen35.block_count": 5,
            "qwen35.nextn_predict_layers": 1, "qwen35.context_length": 4096, "qwen35.embedding_length": 64,
            "qwen35.feed_forward_length": 128, "qwen35.attention.head_count": 4, "qwen35.attention.head_count_kv": 1,
            "tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "qwen35", "tokenizer.ggml.tokens": toks,
            "tokenizer.ggml.token_type": types,
            "tokenizer.ggml.merges": ["Ġ t", "h e", "Ġt he", "l l", "ll o", "Ġ he", "Ġhe llo"],
            "tokenizer.ggml.eos_token_id": toks.index("<|im_end|>"), "tokenizer.ggml.bos_token_id": toks.index("<|endoftext|>"),
            "tokenizer.ggml.padding_token_id": toks.index("<|image_pad|>"), "tokenizer.chat_template": TPL,
            "general.sampling.top_k": 20, "general.sampling.top_p": ("f32", 0.95), "general.sampling.temp": ("f32", 0.6)}
    meta.update(kv or {})
    for k in drop:
        meta.pop(k, None)
    tensors = tensors if tensors is not None else [("token_embd.weight", 12, [64, len(toks)]), ("output_norm.weight", 0, [64])]

    def s(x):
        b = x.encode("utf-8")
        return struct.pack("<Q", len(b)) + b

    def val(v):
        if isinstance(v, tuple) and v[0] == "f32":
            return struct.pack("<If", 6, v[1])
        if isinstance(v, bool):
            return struct.pack("<I?", 7, v)
        if isinstance(v, int):
            return struct.pack("<II", 4, v)
        if isinstance(v, str):
            return struct.pack("<I", 8) + s(v)
        if isinstance(v, list):
            if v and isinstance(v[0], str):
                return struct.pack("<IIQ", 9, 8, len(v)) + b"".join(s(x) for x in v)
            return struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
        raise TypeError(v)

    out = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta))
    out += b"".join(s(k) + val(v) for k, v in meta.items())
    for name, ty, dims in tensors:
        out += s(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims) + struct.pack("<IQ", ty, 0)
    if truncate:
        out = out[:truncate]
    with open(path, "wb") as f:
        f.write(out)
    return toks


class Synthetic(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.d = self.tmp.name
        self.root = os.path.join(self.d, "views")

    def gguf(self, name="tiny.gguf", **kw):
        p = os.path.join(self.d, name)
        self.toks = write_gguf(p, **kw)
        return p

    def refused(self, path, want, **kw):
        with self.assertRaises(gguf_view.Refused) as e:
            gguf_view.build(path, self.root, **kw)
        self.assertIn(want, str(e.exception))

    def test_view_files(self):
        v = gguf_view.build(self.gguf(), self.root)
        self.assertEqual(os.path.basename(v), "tiny")
        for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "config.json"):
            self.assertTrue(os.path.isfile(os.path.join(v, f)), f)
        tj = _load(os.path.join(v, "tokenizer.json"))
        self.assertEqual(len(tj["model"]["vocab"]), 256 + 7)  # normal tokens only
        added = {a["content"]: a for a in tj["added_tokens"]}
        self.assertEqual(sorted(added), sorted(["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<think>", "</think>",
                                                "<|fim_prefix|>", "<|image_pad|>"]))  # unused [PAD] rows dropped
        self.assertTrue(added["<|im_end|>"]["special"])
        self.assertFalse(added["<think>"]["special"])  # user-defined
        self.assertFalse(added["<|fim_prefix|>"]["special"])  # control, but not special in the HF tokenizer
        self.assertEqual(_read(os.path.join(v, "chat_template.jinja")), TPL)  # verbatim
        gc = _load(os.path.join(v, "generation_config.json"))
        im_end, eot = self.toks.index("<|im_end|>"), self.toks.index("<|endoftext|>")
        self.assertEqual(gc["eos_token_id"], [im_end, eot])
        self.assertEqual((gc["top_k"], gc["top_p"], gc["temperature"]), (20, 0.95, 0.6))  # float32 -> shortest decimal
        cfg = _load(os.path.join(v, "config.json"))
        self.assertEqual(cfg["model_type"], "qwen3_5")
        self.assertNotIn("vision_config", cfg)
        self.assertEqual(cfg["text_config"]["num_hidden_layers"], 4)  # block_count minus the MTP layer
        self.assertEqual(cfg["text_config"]["vocab_size"], len(self.toks))
        self.assertFalse(cfg["inferd_gguf"]["vision"])
        tc = _load(os.path.join(v, "tokenizer_config.json"))
        self.assertEqual((tc["eos_token"], tc["pad_token"], tc["bos_token"]), ("<|im_end|>", "<|endoftext|>", None))
        self.assertEqual(tc["image_token"], "<|image_pad|>")
        self.assertNotIn("audio_token", tc)  # only the named tokens the vocabulary has

    @unittest.skipIf(AutoTokenizer is None, "transformers not installed")
    def test_tokenizer_loads(self):
        v = gguf_view.build(self.gguf(), self.root)
        tok = AutoTokenizer.from_pretrained(v)
        self.assertEqual(type(tok).__name__, "Qwen3_5Tokenizer")
        self.assertEqual(len(tok), 256 + 7 + 7)
        ids = tok.encode(" hello the<|im_end|>", add_special_tokens=False)
        self.assertEqual([tok.convert_ids_to_tokens(i) for i in ids], ["Ġhello", "Ġthe", "<|im_end|>"])
        self.assertEqual(tok.decode(ids), " hello the<|im_end|>")
        self.assertEqual(tok.decode(tok.encode("héllo wörld\n\n 日本 🤖", add_special_tokens=False)), "héllo wörld\n\n 日本 🤖")
        out = tok.apply_chat_template([{"role": "user", "content": "hi"}], add_generation_prompt=True, tokenize=False,
                                      enable_thinking=False)
        self.assertEqual(out, "<|im_start|>user\nhi<|im_end|><|im_start|>assistant<think>\n\n</think>")  # {%- strips

    def test_cached_and_rebuilt(self):
        p = self.gguf()
        v = gguf_view.build(p, self.root)
        t0 = os.stat(os.path.join(v, "tokenizer.json")).st_mtime_ns
        self.assertEqual(gguf_view.build(p, self.root), v)
        self.assertEqual(os.stat(os.path.join(v, "tokenizer.json")).st_mtime_ns, t0)  # reused
        write_gguf(p, kv={"general.name": "Tiny2"})  # another file at the same path: a new view
        self.assertNotEqual(gguf_view.build(p, self.root), v)

    def test_dry_run_writes_nothing(self):
        v = gguf_view.build(self.gguf(), self.root, dry=True)
        self.assertFalse(os.path.exists(v))
        self.assertFalse(os.path.exists(self.root))

    def test_link_name_and_magic_not_extension(self):
        blob = os.path.join(self.d, "sha256-abcdef")
        write_gguf(blob)
        link = os.path.join(self.d, "sha256-abcdef.gguf")
        os.symlink(blob, link)
        self.assertEqual(os.path.basename(gguf_view.build(link, self.root)), "sha256-abcdef")
        self.assertTrue(gguf_view.is_gguf(blob))
        fake = os.path.join(self.d, "fake.gguf")
        with open(fake, "wb") as f:
            f.write(b"PK\x03\x04" + b"\0" * 64)
        self.assertFalse(gguf_view.is_gguf(fake))
        self.refused(fake, "no GGUF magic")

    def test_refusals(self):
        self.refused(self.gguf("t1.gguf", truncate=200), "truncated")
        self.refused(self.gguf("t2.gguf", kv={"split.count": 3}), "split GGUF")
        self.refused(self.gguf("t3.gguf", kv={"general.architecture": "qwen35moe"}), "architecture 'qwen35moe'")
        self.refused(self.gguf("t4.gguf", kv={"general.architecture": "inkling2_loop"}), "is not served on the Mac")
        self.refused(self.gguf("t5.gguf", tensors=[("blk.0.ffn_up.weight", 10, [64, 64]), ("blk.1.ffn_up.weight", 39, [64, 64])]),
                     "MXFP4 (1 tensors, e.g. blk.1.ffn_up.weight), Q2_K (1 tensors")
        self.refused(self.gguf("t6.gguf", kv={"tokenizer.ggml.model": "llama"}), "tokenizer model 'llama'")
        self.refused(self.gguf("t7.gguf", kv={"tokenizer.ggml.pre": "qwen2"}), "pre-tokenizer 'qwen2'")
        self.refused(self.gguf("t8.gguf", drop=["tokenizer.ggml.tokens"]), "carries no tokenizer")
        self.refused(self.gguf("t9.gguf", drop=["tokenizer.chat_template"]), "carries no chat template")
        self.refused(self.gguf("t10.gguf", drop=["tokenizer.ggml.eos_token_id"]), "names no eos token")

    def hf_folder(self, name, toks, template=True):
        d = os.path.join(self.d, name)
        os.makedirs(d)
        vocab = {t: i for i, t in enumerate(toks) if not t.startswith("<") and not t.startswith("[PAD")}
        added = [{"id": i, "content": t, "special": True} for i, t in enumerate(toks) if t.startswith("<")]
        _put(os.path.join(d, "tokenizer.json"), json.dumps({"model": {"type": "BPE", "vocab": vocab, "merges": []},
                                                            "added_tokens": added}))
        _put(os.path.join(d, "tokenizer_config.json"), json.dumps({"eos_token": "<|im_end|>"}))
        if template:
            _put(os.path.join(d, "chat_template.jinja"), "FOLDER TEMPLATE")
        _put(os.path.join(d, "generation_config.json"), json.dumps({"eos_token_id": [7]}))
        return d

    def test_tokenizer_folder(self):
        p = self.gguf()
        d = self.hf_folder("hf", self.toks)
        v = gguf_view.build(p, self.root, tokenizer=d)
        self.assertEqual(_read(os.path.join(v, "chat_template.jinja")), "FOLDER TEMPLATE")
        self.assertEqual(_load(os.path.join(v, "generation_config.json"))["eos_token_id"], [7])
        cfg = _load(os.path.join(v, "config.json"))
        self.assertTrue(cfg["inferd_gguf"]["tokenizer"].startswith("folder "))
        d2 = self.hf_folder("hf2", self.toks, template=False)  # the folder's tokenizer, the GGUF's template
        v2 = gguf_view.build(p, self.root, tokenizer=d2)
        self.assertEqual(_read(os.path.join(v2, "chat_template.jinja")), TPL)
        self.assertEqual(_load(os.path.join(v2, "config.json"))["inferd_gguf"]["chat_template"], "GGUF")
        other = list(self.toks)
        other[100], other[101] = other[101], other[100]
        self.refused(p, "does not match the GGUF's vocabulary", tokenizer=self.hf_folder("bad", other))
        self.refused(p, "needs tokenizer.json", tokenizer=self.d)
        # a GGUF without a tokenizer serves with a folder
        p2 = self.gguf("notok.gguf", drop=["tokenizer.ggml.tokens", "tokenizer.ggml.token_type", "tokenizer.ggml.merges"])
        self.assertTrue(os.path.isdir(gguf_view.build(p2, self.root, tokenizer=d)))

    def test_cli(self):
        import subprocess
        p = self.gguf()
        r = subprocess.run([sys.executable, "-I", gguf_view.__file__, p, self.root], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertTrue(os.path.isdir(r.stdout.strip()))
        self.assertIn("text only", r.stderr)
        bad = self.gguf("bad.gguf", kv={"general.architecture": "llama"})
        r = subprocess.run([sys.executable, "-I", gguf_view.__file__, bad, self.root], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout), (2, ""))
        self.assertIn("gguf_view: GGUF architecture 'llama'", r.stderr)
        r = subprocess.run([sys.executable, "-I", gguf_view.__file__, "--facts", p], capture_output=True, text=True)
        self.assertEqual((r.returncode, r.stdout), (0, "qwen35 64 4\n"))  # hidden, layers without the MTP block
        r = subprocess.run([sys.executable, "-I", gguf_view.__file__, "--facts", bad], capture_output=True, text=True)
        self.assertEqual(r.returncode, 2)


def _pairs():
    env = os.environ.get("GGUF_PAIRS")
    if env is not None:
        return [tuple(os.path.expanduser(x) for x in p.split("=", 1)) for p in env.split(",") if "=" in p]
    m, out = os.path.expanduser("~/models"), []
    for g, hs in (("Qwen3.8-27B-UD-Q4_K_M", ("Qwen3.8-27B-MLX-4bit", "q27-4bit", "Qwen3.8-27B-4bit")),
                  ("Qwen3.5-9B-Q4_K_M", ("Qwen3.5-9B-MLX-4bit",)), ("Qwen3.5-4B-Q4_K_M", ("Qwen3.5-4B-MLX-4bit",))):
        h = next((os.path.join(m, x) for x in hs if os.path.isfile(os.path.join(m, x, "tokenizer.json"))), None)
        if os.path.isfile(os.path.join(m, "gguf", g + ".gguf")) and h:
            out.append((os.path.join(m, "gguf", g + ".gguf"), h))
    return out


def _corpus():
    here = os.path.dirname(os.path.abspath(__file__))
    texts = []
    for d in (os.path.join(here, "..", "..", "docs"), here, os.path.join(here, "..", "tools", "corpus")):
        if os.path.isdir(d):
            for f in sorted(os.listdir(d)):
                p = os.path.join(d, f)
                if os.path.isfile(p) and f.endswith((".md", ".py", ".jinja")):
                    with open(p, encoding="utf-8", errors="replace") as f:
                        texts.append(f.read())
    texts += ["héllo wörld ñ 日本語のテキスト 한국어 العربية हिन्दी é कि ﬁ Ａ", "  \n\n\t x  \r\n",
              "<|im_start|>user\nhi<|im_end|>\n<think>\n</think>\n<tool_call>\n<function=f>", "emoji 🤖👍🏽 \x00 ﻿",
              "I'm we'LL they'Re 123456 3.14159 0x1F", "<|endoftext|><|endoftext|>x"]
    return texts


PROBES = None


def _probes():
    U, S = {"role": "user", "content": "What is 2+2?"}, {"role": "system", "content": "You are terse."}
    tools = [{"type": "function", "function": {"name": "get_weather", "description": "Weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
    TC = {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {
        "name": "get_weather", "arguments": {"city": "Paris"}}}]}
    convs = [("user", [U], None), ("system", [S, U], None),
             ("multi-turn", [S, U, {"role": "assistant", "content": "4"}, {"role": "user", "content": "and 3+3?"}], None),
             ("tools", [U], tools), ("tool round", [U, TC, {"role": "tool", "content": "sunny"}], tools),
             ("two systems", [S, {"role": "system", "content": "More."}, U], None)]
    kws = [{}, {"enable_thinking": False}, {"enable_thinking": True}, {"enable_thinking": True, "reasoning_effort": "low"},
           {"enable_thinking": True, "reasoning_effort": "medium"}, {"enable_thinking": True, "reasoning_effort": "xhigh"}]
    return [(n, m, t, kw) for n, m, t in convs for kw in kws]


def _render(tok, m, tools, kw):
    try:
        return tok.apply_chat_template(m, tools=tools, add_generation_prompt=True, tokenize=False, **kw)
    except Exception as e:  # noqa: BLE001 (a template's raise_exception)
        return f"ERROR {type(e).__name__}"


def _stops(tok, root):
    """serve.py's STOP rule, on a tokenizer and its folder."""
    p = next(os.path.join(root, f) for f in ("generation_config.json", "config.json") if os.path.exists(os.path.join(root, f)))
    g = _load(p)
    eos = g.get("eos_token_id", g.get("text_config", {}).get("eos_token_id", []))
    end = [tok.convert_tokens_to_ids(t) for t in ("<|im_end|>", "<|eot|>", "<end_of_turn>", "<turn|>") if t in tok.get_vocab()]
    return sorted(set(i for i in (eos if isinstance(eos, list) else [eos]) + end if i is not None))


@unittest.skipIf(AutoTokenizer is None, "transformers not installed")
class RealPairs(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.pairs = _pairs()

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_pairs(self):
        if not self.pairs:
            self.skipTest("no GGUF / HF pairs (GGUF_PAIRS or ~/models/gguf beside the MLX folders)")
        corpus = _corpus()
        for g, h in self.pairs:
            with self.subTest(os.path.basename(g)):
                v = gguf_view.build(g, self.tmp.name)
                A, B = AutoTokenizer.from_pretrained(h), AutoTokenizer.from_pretrained(v)
                self.assertEqual(type(A).__name__, type(B).__name__)
                self.assertEqual(len(A), len(B))
                self.assertEqual(A.get_vocab(), B.get_vocab())
                # special ids (they decide only what skip_special_tokens: true drops): the view follows the tokenizer_config
                # transformers 5 writes (mlx-community's: eos, pad and the named media tokens). Qwen's own release also
                # lists additional_special_tokens (im_start, object_ref, box, quad, vision_pad, ...), which the GGUF does
                # not record: there the view's ids are a subset, and --tokenizer gives Qwen's exactly (checked below).
                hf_cfg = _load(os.path.join(h, "tokenizer_config.json"))
                if hf_cfg.get("additional_special_tokens"):
                    self.assertLessEqual(set(B.all_special_ids), set(A.all_special_ids))
                    print(f"\n  {os.path.basename(g)}: {h} lists additional_special_tokens; the view's special ids are a "
                          f"subset ({len(B.all_special_ids)} of {len(A.all_special_ids)})", file=sys.stderr)
                else:
                    self.assertEqual(A.all_special_ids, B.all_special_ids)
                self.assertEqual((A.eos_token, A.pad_token, A.bos_token), (B.eos_token, B.pad_token, B.bos_token))
                self.assertEqual(_stops(A, h), _stops(B, v))
                n = 0
                for t in corpus:
                    ia, ib = A.encode(t, add_special_tokens=False), B.encode(t, add_special_tokens=False)
                    self.assertEqual(ia, ib, t[:60])
                    self.assertEqual(A.decode(ia, skip_special_tokens=True), B.decode(ib, skip_special_tokens=True))
                    n += len(ia)
                bad = [i for i in range(len(A)) if A.decode([i]) != B.decode([i])]
                self.assertEqual(bad, [])
                kv, _ = gguf_view.read_gguf(g, tensors=False)
                self.assertEqual(B.chat_template, kv["tokenizer.chat_template"])  # the GGUF's own, verbatim
                same = differ = 0
                for name, m, tools, kw in _probes():
                    a, b = _render(A, m, tools, kw), _render(B, m, tools, kw)
                    same += a == b
                    differ += a != b
                print(f"\n  {os.path.basename(g)} vs {os.path.basename(os.path.normpath(h))}: {len(corpus)} texts, {n} tokens identical; "
                      f"{len(A)} ids decode identically; GGUF template renders = HF on {same} of {same + differ} probes",
                      file=sys.stderr)
                # --tokenizer <hf folder>: the HF template and tokenizer exactly
                v2 = gguf_view.build(g, self.tmp.name, tokenizer=h)
                C = AutoTokenizer.from_pretrained(v2)
                for name, m, tools, kw in _probes():
                    self.assertEqual(_render(A, m, tools, kw), _render(C, m, tools, kw), (name, kw))
                self.assertEqual(_stops(A, h), _stops(C, v2))
                self.assertEqual(A.all_special_ids, C.all_special_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)
