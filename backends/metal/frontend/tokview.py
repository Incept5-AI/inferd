#!/usr/bin/env python3
"""tokview.py: a Hugging Face tokenizer folder built from a checkpoint's DATA files, for folders whose own tokenizer is
Python code.

Qwen's Qwen4 releases keep their tokenizer as code (tokenization_qwen4.py, encoding_qwen4.py, processing_qwen4.py,
named by `auto_map` in tokenizer_config.json and the preprocessor configs) over a tiktoken vocabulary (tiktoken.model),
with no tokenizer.json and no chat template at the root. Qwen's own folders add tokenizer-compat/ (a conventional
tokenizer.json and chat_template.jinja), which serve.py and vision.py use. Conversions that copy only the root files
(mlx-community/Qwen4-35B-A3B-oQ4e-mtp) leave nothing transformers can load without `trust_remote_code`, and inferd never
runs code from a model folder. For those this module writes a view from data alone:

  tokenizer.json         from tiktoken.model (the BPE vocabulary: one `<base64 token bytes> <rank>` line per token) and
                         tokenizer_config.json's added tokens. Same shape as Qwen's tokenizer-compat/tokenizer.json
                         (byte-level BPE, the Qwen split regex, no normalizer, ignore_merges); the vocabulary comes out
                         identical to it. The merges are every split of a token into two vocabulary entries, ordered by
                         the token's rank: tiktoken's rule (merge the adjacent pair whose concatenation has the lowest
                         rank) written as a merge table.
  tokenizer_config.json  the folder's own, without auto_map and the Python tokenizer class
  chat_template.jinja    the folder's own if it has one as data; else, for model_type qwen4_moe, the template pinned in
                         frontend/templates/qwen4-35b-a3b.jinja (Qwen's tokenizer-compat/chat_template.jinja, unmodified)

Nothing in the model folder is imported or executed, and no .py file is copied. Standard library only.

  tokenizer_dir(model_dir)   the folder AutoTokenizer can load: model_dir itself, its tokenizer-compat/, or a built view
  processor_dir(model_dir)   the folder AutoProcessor / mlx_vlm's processor can load (vision.py): model_dir itself, or a
                             view with the preprocessor configs minus auto_map / processor_class plus the tokenizer files
  python3 tokview.py MODEL_DIR OUT_DIR   write the tokenizer view to OUT_DIR (for inspection and tests)
"""
import atexit
import base64
import binascii
import json
import os
import shutil
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
# The pre-tokenizer split of the Qwen3.5 / Qwen4 vocabulary (Qwen's tokenizer-compat/tokenizer.json; the same string as
# gguf_view.py's QWEN35_REGEX). A folder naming any other pattern is refused: the pattern is the only part of the
# tokenizer that is not plain data, so it is not taken from a model folder.
QWEN_SPLIT = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
              r"|\s*[\r\n]+|\s+(?!\S)|\s+")
PINNED_TEMPLATES = {"qwen4_moe": "qwen4-35b-a3b.jinja"}  # model_type -> frontend/templates/<file>
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "vocab.json", "merges.txt")
MAX_VOCAB_BYTES = 64 << 20   # tiktoken.model of Qwen4: 4.8 MB
MAX_TOKENS = 1 << 21         # Qwen4: 248,044
MAX_TOKEN_BYTES = 512        # Qwen4's longest token: 128 bytes
MAX_ADDED = 4096             # Qwen4: 33


class Refused(ValueError):
    """The folder's tokenizer data is not something this module builds a tokenizer from."""


def _json(path, limit=8 << 20):
    if os.path.getsize(path) > limit:
        raise Refused(f"{path} is larger than {limit >> 20} MB")
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    if not isinstance(d, dict):
        raise Refused(f"{path} is not a JSON object")
    return d


def _byte_names():
    """GPT-2's byte -> printable character table (what a ByteLevel tokenizer.json spells token bytes with)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def read_ranks(path):
    """tiktoken.model -> {token bytes: rank}. Strict: one `<base64> <rank>` pair per line, ranks 0..n-1 each used once,
    every single byte present (so any input can be encoded)."""
    if os.path.getsize(path) > MAX_VOCAB_BYTES:
        raise Refused(f"{path} is larger than {MAX_VOCAB_BYTES >> 20} MB")
    ranks = {}
    with open(path, "rb") as f:
        for no, ln in enumerate(f, 1):
            ln = ln.strip()
            if not ln:
                continue
            p = ln.split()
            if len(p) != 2 or not p[1].isdigit():
                raise Refused(f"{path}:{no}: not a `<base64 token> <rank>` line")
            try:
                tok = base64.b64decode(p[0], validate=True)
            except (binascii.Error, ValueError):
                raise Refused(f"{path}:{no}: the token is not base64") from None
            if not 0 < len(tok) <= MAX_TOKEN_BYTES:
                raise Refused(f"{path}:{no}: a token of {len(tok)} bytes")
            if tok in ranks:
                raise Refused(f"{path}:{no}: the token appears twice")
            ranks[tok] = int(p[1])
            if len(ranks) > MAX_TOKENS:
                raise Refused(f"{path}: more than {MAX_TOKENS} tokens")
    if sorted(ranks.values()) != list(range(len(ranks))):
        raise Refused(f"{path}: the ranks are not 0..{len(ranks) - 1}, each used once")
    if any(bytes([b]) not in ranks for b in range(256)):
        raise Refused(f"{path}: not every single byte is a token")
    return ranks


def vocab_and_merges(ranks):
    """-> (vocab {name: id}, merges [[left, right], ...]) of a ByteLevel BPE tokenizer.json equal to tiktoken's BPE over
    `ranks`. tiktoken merges, at each step, the adjacent pair whose concatenation is a token of the lowest rank, whatever
    the two parts are; a merge table says which pairs may merge and in what order, so it lists every split of every
    token into two tokens, in the order of the token's rank."""
    name = _byte_names()
    spell = lambda t: "".join(name[b] for b in t)  # noqa: E731
    vocab = {spell(t): r for t, r in ranks.items()}
    if len(vocab) != len(ranks):
        raise Refused("two tokens spell the same")
    merges = []
    for tok, _ in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(tok) < 2:
            continue
        parts = [(tok[:i], tok[i:]) for i in range(1, len(tok)) if tok[:i] in ranks and tok[i:] in ranks]
        parts.sort(key=lambda p: (ranks[p[0]], ranks[p[1]]))
        merges += [[spell(a), spell(b)] for a, b in parts]
    return vocab, merges


def _added_tokens(tc, n_vocab):
    """tokenizer_config.json's added_tokens_decoder -> tokenizer.json's added_tokens (ids above the BPE vocabulary)."""
    atd = tc.get("added_tokens_decoder")
    if not isinstance(atd, dict) or not atd or len(atd) > MAX_ADDED:
        raise Refused("tokenizer_config.json has no added_tokens_decoder (the special tokens' ids)")
    out, seen = [], set()
    for k, v in atd.items():
        if not (isinstance(k, str) and k.isdigit() and isinstance(v, dict) and isinstance(v.get("content"), str)):
            raise Refused(f"added_tokens_decoder entry {k!r} is not an id with a content string")
        i, c = int(k), v["content"]
        if i < n_vocab or not 0 < len(c) <= 256 or c in seen:
            raise Refused(f"added token {k} ({c[:40]!r}): its id is inside the BPE vocabulary, or its text is empty, "
                          "too long or repeated")
        seen.add(c)
        flag = lambda f: v.get(f) is True  # noqa: E731
        out.append({"id": i, "content": c, "single_word": flag("single_word"), "lstrip": flag("lstrip"),
                    "rstrip": flag("rstrip"), "normalized": flag("normalized"), "special": flag("special")})
    out.sort(key=lambda a: a["id"])
    if [a["id"] for a in out] != list(range(n_vocab, n_vocab + len(out))):
        raise Refused("the added tokens' ids do not follow the BPE vocabulary without a gap")
    return out


def build(model_dir, out):
    """Write the tokenizer view of model_dir into the existing empty folder `out`. Raises Refused."""
    tk, tcp = os.path.join(model_dir, "tiktoken.model"), os.path.join(model_dir, "tokenizer_config.json")
    if not (os.path.isfile(tk) and os.path.isfile(tcp)):
        raise Refused(f"{model_dir} has no tiktoken.model + tokenizer_config.json to build a tokenizer from")
    tc = _json(tcp)
    rx = tc.get("pretokenize_regex", QWEN_SPLIT)
    if rx != QWEN_SPLIT:
        raise Refused("tokenizer_config.json names a pre-tokenizer pattern (pretokenize_regex) other than the Qwen3.5 / "
                      "Qwen4 one; a tokenizer is built from data only for that vocabulary")
    ranks = read_ranks(tk)
    vocab, merges = vocab_and_merges(ranks)
    added = _added_tokens(tc, len(vocab))
    bl = {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False}
    tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added, "normalizer": None,
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": QWEN_SPLIT}, "behavior": "Isolated", "invert": False}, bl]},
          "post_processor": bl, "decoder": bl,
          "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                    "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": True,
                    "vocab": vocab, "merges": merges}}
    cfg = {k: v for k, v in tc.items() if k not in ("auto_map", "tokenizer_class", "processor_class")}
    cfg.update(tokenizer_class="TokenizersBackend", backend="tokenizers")
    tpl = None  # a template FILE to copy, byte for byte
    own = os.path.join(model_dir, "chat_template.jinja")
    if os.path.isfile(own):
        tpl = own
    elif not isinstance(tc.get("chat_template"), str):
        try:
            mt = _json(os.path.join(model_dir, "config.json")).get("model_type")
        except (OSError, ValueError):
            mt = None
        if mt not in PINNED_TEMPLATES:
            raise Refused(f"{model_dir} has no chat template as data (chat_template.jinja or tokenizer_config.json) and "
                          f"inferd pins none for model_type {mt!r}")
        tpl = os.path.join(HERE, "templates", PINNED_TEMPLATES[mt])
        if not os.path.isfile(tpl):
            raise Refused(f"{tpl} (the pinned chat template for model_type {mt}) is missing from this install")
    with open(os.path.join(out, "tokenizer.json"), "w", encoding="utf-8") as f:
        json.dump(tj, f, ensure_ascii=False)
    with open(os.path.join(out, "tokenizer_config.json"), "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2, ensure_ascii=False)
    if tpl is not None:
        shutil.copyfile(tpl, os.path.join(out, "chat_template.jinja"))
    return out


def needs_view(model_dir):
    """True for a folder with a tiktoken vocabulary and neither tokenizer.json nor tokenizer-compat/tokenizer.json."""
    return (not os.path.isfile(os.path.join(model_dir, "tokenizer.json"))
            and not os.path.isfile(os.path.join(model_dir, "tokenizer-compat", "tokenizer.json"))
            and os.path.isfile(os.path.join(model_dir, "tiktoken.model")))


_views = {}


def _temp(prefix):
    d = tempfile.mkdtemp(prefix=prefix)
    atexit.register(shutil.rmtree, d, True)
    return d


def tokenizer_dir(model_dir):
    """The folder AutoTokenizer loads for model_dir without remote code. A folder with its own tokenizer.json is used as
    it is; Qwen's own Qwen4 folders (tiktoken at the root, the Hugging Face tokenizer and chat_template.jinja in
    tokenizer-compat/) use tokenizer-compat/; a folder with only the tiktoken vocabulary gets a view built from it (once
    per process, in a temporary folder removed at exit)."""
    if os.path.isfile(os.path.join(model_dir, "tokenizer.json")):
        return model_dir
    compat = os.path.join(model_dir, "tokenizer-compat")
    if os.path.isfile(os.path.join(compat, "tokenizer.json")):
        return compat
    if not needs_view(model_dir):
        return model_dir
    key = os.path.realpath(model_dir)
    if key not in _views:
        _views[key] = build(model_dir, _temp("inferd-tok-"))
    return _views[key]


def processor_dir(model_dir):
    """A folder AutoProcessor can load without remote code. Qwen's own Qwen4 folders point their preprocessor configs at
    processing_qwen4.Qwen4VLProcessor (auto_map, tiktoken tokenizer) and keep the Hugging Face tokenizer in
    tokenizer-compat/; an mlx-lm conversion of the same folder drops processor_class / auto_map and copies those
    tokenizer files, and so does this view (in a temporary folder, removed at exit). A folder without tokenizer-compat/
    gets the tokenizer files of tokenizer_dir()."""
    pc = os.path.join(model_dir, "preprocessor_config.json")
    tok = tokenizer_dir(model_dir)
    try:
        mapped = "auto_map" in _json(pc)
    except (OSError, ValueError):
        mapped = False
    if not mapped and tok == model_dir:
        return model_dir
    view = _temp("inferd-proc-")
    for f in ("preprocessor_config.json", "video_preprocessor_config.json"):
        if os.path.isfile(os.path.join(model_dir, f)):
            d = _json(os.path.join(model_dir, f))
            d.pop("auto_map", None)
            d.pop("processor_class", None)
            with open(os.path.join(view, f), "w", encoding="utf-8") as o:
                json.dump(d, o, indent=2)
    for f in TOKENIZER_FILES:
        if os.path.isfile(os.path.join(tok, f)):
            shutil.copy(os.path.join(tok, f), view)
    shutil.copy(os.path.join(model_dir, "config.json"), view)
    return view


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    os.makedirs(sys.argv[2], exist_ok=True)
    try:
        build(sys.argv[1], sys.argv[2])
    except Refused as e:
        sys.exit(f"tokview: {e}")
    print(f"tokview: wrote {', '.join(sorted(os.listdir(sys.argv[2])))} to {sys.argv[2]}")
