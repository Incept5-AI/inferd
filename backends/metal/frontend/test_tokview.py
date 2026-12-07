#!/usr/bin/env python3
"""tokview.py: a tokenizer built from data files for folders whose own tokenizer is Python code (issue #30). No model,
no weights, no network: the folder is made here, in the layout of a Qwen4 conversion that kept only the root files
(tiktoken.model, tokenizer_config.json with auto_map, tokenization_qwen4.py, processing_qwen4.py, preprocessor configs
with auto_map; no tokenizer.json, no tokenizer-compat/, no chat template).

  python3 frontend/test_tokview.py
  TOKVIEW_REF=<model dir>:<a folder with Qwen's tokenizer-compat files> python3 frontend/test_tokview.py
      also: the view of a real checkpoint's data files against Qwen's own tokenizer.json (vocabulary, added tokens,
      settings, template, ids on a mixed corpus)

What is checked: transformers refuses the folder as it is (it asks for trust_remote_code); the view loads with plain
AutoTokenizer; its ids equal an independent byte-pair encoder written here to tiktoken's rule; special tokens keep their
ids; serve.py itself starts on the folder and renders a chat prompt; the processor view (vision.py's) holds no code and
no auto_map; none of the folder's Python files is ever imported (each would leave a marker file); malformed vocabulary
files are refused."""
import base64
import json
import os
import subprocess
import sys
import tempfile
import unicodedata
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tokview  # noqa: E402

SPECIALS = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>",
            "<|box_end|>", "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>", "<|vision_pad|>",
            "<|image_pad|>", "<|video_pad|>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>",
            "<think>", "</think>"]
# multi-byte tokens of the toy vocabulary, in rank order after the 256 single bytes. "abcd" can be reached from
# ("ab", "cd") and from ("a", "bcd"); "wxyz" only from ("wx", "yz") although "xy" outranks both halves.
WORDS = [b"he", b"ll", b"llo", b"hello", b" w", b"or", b"ld", b" world", b"ab", b"cd", b"bcd", b"abcd", b"xy", b"wx",
         b"yz", b"wxyz", "é".encode(), "人".encode(), "力".encode(), "人力".encode(), b"in", b"ing", b" th", b" the",
         b"user", b"assistant", b"system", b"\n\n"]
TRAP = "import os\nopen(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'EXECUTED-' + __name__), 'w').close()\n"


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def jdump(d, p):
    with open(p, "w", encoding="utf-8") as f:
        json.dump(d, f)


def rd(p, mode="r"):
    with open(p, mode) as f:
        return f.read()


def wr(p, text):
    with open(p, "w") as f:
        f.write(text)


def ranks():
    r = {bytes([b]): b for b in range(256)}
    for w in WORDS:
        r[w] = len(r)
    return r


def make_folder(d, lines=None, regex=tokview.QWEN_SPLIT, model_type="qwen4_moe"):
    r = ranks()
    if lines is None:
        lines = [base64.b64encode(t) + b" " + str(i).encode() for t, i in r.items()]
    with open(os.path.join(d, "tiktoken.model"), "wb") as f:
        f.write(b"\r\n".join(lines) + b"\r\n")  # CRLF, as Qwen's file
    atd = {str(len(r) + i): {"content": s, "lstrip": False, "normalized": False, "rstrip": False, "single_word": False,
                             "special": True} for i, s in enumerate(SPECIALS)}
    tc = {"add_prefix_space": False, "added_tokens_decoder": atd, "bos_token": None, "eos_token": "<|im_end|>",
          "pad_token": "<|endoftext|>", "unk_token": None, "errors": "replace", "model_max_length": 1048576,
          "clean_up_tokenization_spaces": False, "split_special_tokens": False, "tokenizer_class": "Qwen4Tokenizer",
          "pretokenize_regex": regex, "extra_special_tokens": {"image_token": "<|image_pad|>"},
          "auto_map": {"AutoTokenizer": ["tokenization_qwen4.Qwen4Tokenizer", None]}}
    jdump(tc, os.path.join(d, "tokenizer_config.json"))
    pc = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
          "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
          "processor_class": "Qwen4VLProcessor", "image_processor_type": "Qwen2VLImageProcessorFast",
          "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}}
    jdump(pc, os.path.join(d, "preprocessor_config.json"))
    jdump({**pc, "video_processor_type": "Qwen3VLVideoProcessor"}, os.path.join(d, "video_preprocessor_config.json"))
    jdump({"processor_class": "Qwen4VLProcessor", "auto_map": {"AutoProcessor": "processing_qwen4.Qwen4VLProcessor"}},
          os.path.join(d, "processor_config.json"))
    jdump({"model_type": model_type, "architectures": ["Qwen4MoeForConditionalGeneration"],
           "eos_token_id": [len(r) + 2, len(r)], "image_token_id": len(r) + 12,
           "text_config": {"vocab_size": len(r) + len(SPECIALS), "hidden_size": 8}}, os.path.join(d, "config.json"))
    jdump({"eos_token_id": [len(r) + 2, len(r)]}, os.path.join(d, "generation_config.json"))
    for f in ("tokenization_qwen4.py", "encoding_qwen4.py", "processing_qwen4.py"):
        wr(os.path.join(d, f), TRAP)
    return d


def bpe(word, r):
    """tiktoken's rule on one pre-token: a piece that is itself a token is that token; otherwise merge the adjacent pair
    whose concatenation has the lowest rank, until none is a token."""
    if word in r:
        return [r[word]]
    parts = [bytes([b]) for b in word]
    while True:
        best = min(((r[parts[i] + parts[i + 1]], i) for i in range(len(parts) - 1) if parts[i] + parts[i + 1] in r),
                   default=None)
        if best is None:
            return [r[p] for p in parts]
        i = best[1]
        parts[i:i + 2] = [parts[i] + parts[i + 1]]


def executed(d):
    return sorted(f for f in os.listdir(d) if f.startswith("EXECUTED-"))


class TokView(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.d = os.path.join(self.tmp.name, "m")
        os.makedirs(self.d)
        make_folder(self.d)
        tokview._views.clear()

    def tearDown(self):
        self.tmp.cleanup()

    def test_the_folder_itself_needs_remote_code(self):
        """The fault: transformers will not load this layout without running the folder's code."""
        from transformers import AutoTokenizer
        try:
            AutoTokenizer.from_pretrained(self.d, trust_remote_code=False)  # False: refuse at once, never prompt
        except Exception as e:  # noqa: BLE001
            self.assertRegex(str(e), "trust_remote_code|tiktoken")
        else:
            self.skipTest("this transformers loads the layout by itself")
        finally:
            self.assertEqual(executed(self.d), [])

    def test_view_loads_without_remote_code_and_matches_tiktoken_rule(self):
        from transformers import AutoTokenizer
        self.assertTrue(tokview.needs_view(self.d))
        v = tokview.tokenizer_dir(self.d)
        self.assertNotEqual(v, self.d)
        self.assertEqual(tokview.tokenizer_dir(self.d), v)  # built once per process
        self.assertEqual(sorted(os.listdir(v)), ["chat_template.jinja", "tokenizer.json", "tokenizer_config.json"])
        cfg = jload(os.path.join(v, "tokenizer_config.json"))
        self.assertNotIn("auto_map", cfg)
        self.assertEqual(cfg["tokenizer_class"], "TokenizersBackend")
        tok = AutoTokenizer.from_pretrained(v)
        r = ranks()
        # each string is one pre-token of the Qwen split (letters with at most one leading non-letter)
        for s in ["hello", " world", "abcd", "wxyz", "helloabcd", "xabcd", "wxyzwxyz", " the", "ing", "héllo", "人力",
                  "人人力力", "bcdab", "zzz", "llollo", " worldly", unicodedata.normalize("NFD", "é")]:
            self.assertEqual(tok.encode(s, add_special_tokens=False), bpe(s.encode(), r), s)
            self.assertEqual(tok.decode(tok.encode(s, add_special_tokens=False)), s)
        self.assertEqual(tok.encode("abcd", add_special_tokens=False), [r[b"abcd"]])
        # "a" + "bcd" must merge too (tiktoken merges any pair whose concatenation is a token)
        self.assertEqual(tok.encode("xabcd", add_special_tokens=False), [ord("x"), r[b"abcd"]])
        base = len(r)
        self.assertEqual(tok.convert_tokens_to_ids("<|endoftext|>"), base)
        self.assertEqual(tok.convert_tokens_to_ids("<|image_pad|>"), base + SPECIALS.index("<|image_pad|>"))
        self.assertEqual(tok.encode("<|im_start|>user\nhello<|im_end|>", add_special_tokens=False),
                         [base + 1, r[b"user"], 10, r[b"hello"], base + 2])
        self.assertEqual((tok.eos_token, tok.pad_token), ("<|im_end|>", "<|endoftext|>"))
        self.assertEqual(len(tok), base + len(SPECIALS))
        text = tok.apply_chat_template([{"role": "user", "content": "hello"}], tokenize=False, add_generation_prompt=True,
                                       enable_thinking=False)
        self.assertIn("<|im_start|>user\nhello<|im_end|>", text)
        self.assertTrue(text.rstrip().endswith("</think>") or text.endswith("<|im_start|>assistant\n"), text[-80:])
        self.assertEqual(executed(self.d), [])

    def test_pinned_template_is_qwens_file(self):
        import hashlib
        p = os.path.join(HERE, "templates", "qwen4-35b-a3b.jinja")
        self.assertEqual(hashlib.sha256(rd(p, "rb")).hexdigest(),
                         "33d8fe1cbc49b3320af4afe54b00b9cb14dbf26745e2284fa601bbf46eb958e0")
        v = tokview.tokenizer_dir(self.d)
        self.assertEqual(rd(os.path.join(v, "chat_template.jinja"), "rb"), rd(p, "rb"))

    def test_processor_view_has_no_code_and_no_auto_map(self):
        from transformers import AutoTokenizer
        v = tokview.processor_dir(self.d)
        files = sorted(os.listdir(v))
        self.assertEqual(files, ["chat_template.jinja", "config.json", "preprocessor_config.json", "tokenizer.json",
                                 "tokenizer_config.json", "video_preprocessor_config.json"])
        for f in files:
            if f.endswith(".json") and f != "tokenizer.json":
                d = jload(os.path.join(v, f))
                self.assertNotIn("auto_map", d, f)
                if f != "config.json":
                    self.assertNotIn("processor_class", d, f)
        tok = AutoTokenizer.from_pretrained(v)
        self.assertEqual(tok.convert_tokens_to_ids("<|image_pad|>"), len(ranks()) + SPECIALS.index("<|image_pad|>"))
        self.assertEqual(executed(self.d), [])

    def test_folders_with_their_own_tokenizer_are_left_alone(self):
        v = tokview.tokenizer_dir(self.d)
        own = os.path.join(self.tmp.name, "own")
        os.makedirs(own)
        for f in ("tokenizer.json", "tokenizer_config.json"):
            wr(os.path.join(own, f), rd(os.path.join(v, f)))
        jdump({"patch_size": 16}, os.path.join(own, "preprocessor_config.json"))
        self.assertEqual(tokview.tokenizer_dir(own), own)
        self.assertEqual(tokview.processor_dir(own), own)
        compat = os.path.join(self.d, "tokenizer-compat")  # Qwen's own layout: tokenizer-compat/ wins over a built view
        os.makedirs(compat)
        for f in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
            wr(os.path.join(compat, f), rd(os.path.join(v, f)))
        self.assertFalse(tokview.needs_view(self.d))
        self.assertEqual(tokview.tokenizer_dir(self.d), compat)
        self.assertIn("tokenizer.json", os.listdir(tokview.processor_dir(self.d)))

    def test_serve_starts_on_the_folder(self):
        """serve.py's own start (it binds its tokenizer at import) and one rendered chat prompt, in a child process."""
        code = ("import sys, types, json, asyncio\n"
                "sys.modules.setdefault('vision', types.SimpleNamespace(has_images=lambda m: False))\n"
                f"sys.argv = ['serve.py', '--model', {self.d!r}, '--socket', '/nonexistent.sock']\n"
                f"sys.path.insert(0, {HERE!r})\n"
                "import serve as S\n"
                "b = S.check_chat({'model': 'x', 'messages': [{'role': 'user', 'content': 'hello'}], 'enable_thinking': False})\n"
                "b, _ = asyncio.run(S.apply_context(b))\n"
                "p, thinking = S.render(b)\n"
                "print(json.dumps({'n': len(p['tokens']), 'text': S.tok.decode(p['tokens']), 'thinking': thinking}))\n")
        env = {k: v for k, v in os.environ.items() if k != "INFERD_API_KEY"}
        r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env)
        self.assertEqual(r.returncode, 0, (r.stdout + r.stderr)[-1500:])
        out = json.loads(r.stdout.strip().splitlines()[-1])
        self.assertIn("<|im_start|>user\nhello<|im_end|>", out["text"])
        self.assertFalse(out["thinking"])
        self.assertEqual(executed(self.d), [])

    def test_refusals(self):
        r = ranks()
        good = [base64.b64encode(t) + b" " + str(i).encode() for t, i in r.items()]
        cases = {"a rank used twice": good[:-1] + [base64.b64encode(b"zq") + b" 3"],
                 "a token twice": good + [good[270].split()[0] + b" " + str(len(good)).encode()],
                 "not base64": good[:-1] + [b"!!!! " + str(len(good) - 1).encode()],
                 "three fields": good[:-1] + [good[-1] + b" x"],
                 "a missing byte": [ln for ln in good if ln.split()[1] != b"65"],
                 "a gap in the ranks": good + [base64.b64encode(b"zq") + b" " + str(len(good) + 5).encode()],
                 "an oversized token": good + [base64.b64encode(b"z" * 600) + b" " + str(len(good)).encode()]}
        for name, lines in cases.items():
            d = os.path.join(self.tmp.name, "bad-" + name.replace(" ", "-"))
            os.makedirs(d)
            make_folder(d, lines=lines)
            with self.assertRaises(tokview.Refused, msg=name):
                tokview.build(d, tempfile.mkdtemp(dir=self.tmp.name))
        d = os.path.join(self.tmp.name, "regex")
        os.makedirs(d)
        make_folder(d, regex=r"(a+)+$")
        with self.assertRaisesRegex(tokview.Refused, "pre-tokenizer pattern"):
            tokview.build(d, tempfile.mkdtemp(dir=self.tmp.name))
        d = os.path.join(self.tmp.name, "notpl")
        os.makedirs(d)
        make_folder(d, model_type="something_else")
        with self.assertRaisesRegex(tokview.Refused, "no chat template as data"):
            tokview.build(d, tempfile.mkdtemp(dir=self.tmp.name))
        d = os.path.join(self.tmp.name, "added")
        os.makedirs(d)
        make_folder(d)
        tc = jload(os.path.join(d, "tokenizer_config.json"))
        tc["added_tokens_decoder"]["5"] = {"content": "<x>", "special": True}
        jdump(tc, os.path.join(d, "tokenizer_config.json"))
        with self.assertRaisesRegex(tokview.Refused, "inside the BPE vocabulary"):
            tokview.build(d, tempfile.mkdtemp(dir=self.tmp.name))

    def test_real_checkpoint_against_qwens_tokenizer(self):
        ref = os.environ.get("TOKVIEW_REF", "")
        if ":" not in ref:
            self.skipTest("TOKVIEW_REF=<model dir>:<tokenizer-compat dir> not set")
        from tokenizers import Tokenizer
        model, compat = ref.split(":", 1)
        v = tokview.build(model, tempfile.mkdtemp(dir=self.tmp.name))
        a, b = jload(os.path.join(v, "tokenizer.json")), jload(os.path.join(compat, "tokenizer.json"))
        self.assertEqual(a["model"]["vocab"], b["model"]["vocab"])
        self.assertEqual(a["added_tokens"], b["added_tokens"])
        for k in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
            self.assertEqual(a[k], b[k], k)
        flags = lambda m: {k: x for k, x in m.items() if k not in ("vocab", "merges")}  # noqa: E731
        self.assertEqual(flags(a["model"]), flags(b["model"]))
        pair = lambda m: tuple(m) if isinstance(m, list) else tuple(m.split(" "))  # noqa: E731
        self.assertLessEqual({pair(m) for m in b["model"]["merges"]}, {pair(m) for m in a["model"]["merges"]})
        self.assertEqual(rd(os.path.join(v, "chat_template.jinja"), "rb"), rd(os.path.join(compat, "chat_template.jinja"), "rb"))
        corpus = ["Hello, world! It's 3.14159 — isn't it?", "  leading spaces\n\n\ttabs\r\nCRLF  ",
                  "def f(x):\n    return x**2  # comment\n", "日本語のテキストと中文混合，还有한국어。人力资源部全心全意为人民服务",
                  "Ünïcödé: café vs café (NFC vs NFD), ÅÅ, ﬁ ligature", "emoji 👩‍💻🚀🇬🇧 and ZWJ",
                  "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nok<|im_end|>",
                  "Ελληνικά, русский являются сверху, עברית, العربية مقتل, हिन्दी, ไทย สัมผัส", "1234567890 12,345.67 0x1F 1e-9",
                  "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>", "a" * 300 + " " + "xyz" * 50,
                  "<|vision_start|><|image_pad|><|image_pad|><|vision_end|>", unicodedata.normalize("NFD", "Ångström résumé naïve")]
        for f in ("tokview.py", "serve.py", "vision.py"):
            corpus.append(rd(os.path.join(HERE, f)))
        ta, tb = Tokenizer.from_file(os.path.join(v, "tokenizer.json")), Tokenizer.from_file(os.path.join(compat, "tokenizer.json"))
        n = 0
        for s in corpus:
            ia, ib = ta.encode(s).ids, tb.encode(s).ids
            n += len(ib)
            self.assertEqual(ia, ib, s[:60])
            self.assertEqual(ta.decode(ia, skip_special_tokens=False), tb.decode(ib, skip_special_tokens=False))
        print(f"  real checkpoint: vocabulary {len(a['model']['vocab'])}, {len(a['added_tokens'])} added tokens, "
              f"{len(a['model']['merges'])} merges (Qwen's table: {len(b['model']['merges'])}, all contained); ids equal on "
              f"{len(corpus)} strings, {n} tokens")


if __name__ == "__main__":
    unittest.main(verbosity=2)
