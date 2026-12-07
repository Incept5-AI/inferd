#!/usr/bin/env python3
"""test_gguf_tok.py GGUF_VIEW_DIR HF_TOKENIZER_DIR: the tokenizer gguf_view.py builds from a GGUF must equal the model's own
Hugging Face tokenizer: vocabulary, merges, added tokens (ids and special flags), chat template, and the ids of a mixed
corpus (several scripts, code, emoji, non-NFC text, special tokens), through `tokenizers` and through transformers."""
import json, os, sys, unicodedata
from tokenizers import Tokenizer
v, h = sys.argv[1], sys.argv[2]
J = lambda d, f: json.load(open(os.path.join(d, f)))
a, b = J(v, "tokenizer.json"), J(h, "tokenizer.json")
fails = []
def check(name, ok):
    print(("ok   " if ok else "FAIL ") + name); ok or fails.append(name)
check("vocab", a["model"]["vocab"] == b["model"]["vocab"])
norm = lambda ms: [m if isinstance(m, str) else " ".join(m) for m in ms]
check("merges", norm(a["model"]["merges"]) == norm(b["model"]["merges"]))
key = lambda t: (t["id"], t["content"], t["special"])
check("added tokens (id, content, special)", sorted(map(key, a["added_tokens"])) == sorted(map(key, b["added_tokens"])))
check("normalizer", a["normalizer"] == b["normalizer"])
check("pre_tokenizer", a["pre_tokenizer"] == b["pre_tokenizer"])
check("model flags", {k: x for k, x in a["model"].items() if k not in ("vocab", "merges")} == {k: x for k, x in b["model"].items() if k not in ("vocab", "merges")})
check("chat template", open(os.path.join(v, "chat_template.jinja")).read() == open(os.path.join(h, "chat_template.jinja")).read())
corpus = ["Hello, world! It's 3.14159 — isn't it?", "  leading spaces\n\n\ttabs\r\nCRLF  ", "def f(x):\n    return x**2  # comment\n",
          "日本語のテキストと中文混合，还有한국어。", "Ünïcödé: café vs café (NFC vs NFD), ÅÅ, ﬁ ligature", "emoji 👩‍💻🚀🇬🇧 and ZWJ",
          "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\nok<|im_end|>", "Ελληνικά, русский, עברית, العربية, हिन्दी",
          "1234567890 12,345.67 0x1F 1e-9", "<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>", "a" * 300 + " " + "xyz" * 50,
          "<|fim_prefix|>pre<|fim_suffix|>suf<|fim_middle|>", unicodedata.normalize("NFD", "Ångström résumé naïve")]
ta, tb = Tokenizer.from_file(os.path.join(v, "tokenizer.json")), Tokenizer.from_file(os.path.join(h, "tokenizer.json"))
n = 0
for s in corpus:
    ia, ib = ta.encode(s).ids, tb.encode(s).ids; n += len(ib)
    if ia != ib: print("  differs:", repr(s[:60]), ia[:12], ib[:12])
    if ta.decode(ia, skip_special_tokens=False) != tb.decode(ib, skip_special_tokens=False): print("  decode differs:", repr(s[:60]))
check(f"tokenizers: ids and decode equal on {len(corpus)} strings ({n} tokens)", all(ta.encode(s).ids == tb.encode(s).ids for s in corpus))
try:
    from transformers import AutoTokenizer
    xa, xb = AutoTokenizer.from_pretrained(v), AutoTokenizer.from_pretrained(h)
    check("transformers: ids equal", all(xa(s)["input_ids"] == xb(s)["input_ids"] for s in corpus))
    m = [{"role": "user", "content": "What is 17*23?"}]
    check("transformers: chat template render equal", xa.apply_chat_template(m, tokenize=False, add_generation_prompt=True) == xb.apply_chat_template(m, tokenize=False, add_generation_prompt=True))
except ImportError:
    print("skip transformers (not installed)")
print("FAILED: " + ", ".join(fails) if fails else "ALL OK"); sys.exit(1 if fails else 0)
