"""The front end's view of a GGUF file (0.5.1): serve.py loads a tokenizer, chat template and config from a checkpoint
directory, and a .gguf is one file. This builds a small directory beside nothing else (run.sh puts it in INFERD_CACHE)
that serve.py reads as it reads any checkpoint:

  tokenizer.json         from the GGUF's own tokenizer.ggml.* (tokens, token types, merges): a byte-level BPE as the
                         Hugging Face tokenizer of the same model has it (normal tokens = the BPE vocabulary, control and
                         user-defined tokens = the added tokens, unused padding entries dropped)
  tokenizer_config.json  eos / pad and the Qwen3.5 family's named special tokens (only those present in the vocabulary)
  chat_template.jinja    the GGUF's tokenizer.chat_template, verbatim (what llama.cpp and LM Studio render)
  generation_config.json stop ids (eos, eot / eom when present, and <|endoftext|>) and general.sampling.* when present
  config.json            synthesised from the GGUF metadata: model_type qwen3_5 (the served id and the tokenizer class
                         follow from it), no vision_config (a GGUF start is text only) and an "inferd_gguf" record

or, with --tokenizer <folder> (a Hugging Face folder: tokenizer.json, tokenizer_config.json, optionally
chat_template.jinja and generation_config.json), that folder's tokenizer, template and stop ids instead; its vocabulary
must match the GGUF's when the GGUF carries one.

Refused, with the reason: a file without the GGUF magic, a split GGUF, an architecture other than qwen35 (Qwen3.5 / 3.6 /
3.8 dense: what the engine's loader maps, src/formats/gguf_qwen35.h), a tensor type the engine does not dequantise, a
GGUF without a tokenizer or chat template and no --tokenizer, a tokenizer model / pre-tokenizer other than gpt2 / qwen35.

Standard library only (run.sh runs it with python -I). The file is untrusted: every length is checked against its size.
  python3 -I gguf_view.py FILE.gguf VIEW_ROOT [--tokenizer DIR] [--dry-run] [--quiet]   -> prints the view directory
  python3 -I gguf_view.py --facts FILE.gguf   -> "qwen35 HIDDEN LAYERS" (run.sh's memory plan)
"""
import hashlib
import json
import os
import re
import shutil
import struct
import sys
import tempfile

MAGIC = b"GGUF"
VIEW_VERSION = 2  # 2: Qwen4 images from an mmproj beside the GGUF (0.6.3)
# ggml types the engine's GGUF reader dequantises (src/formats/gguf.h type_info: supported = true)
SUPPORTED = {0: "F32", 1: "F16", 30: "BF16", 8: "Q8_0", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1", 12: "Q4_K", 13: "Q5_K", 14: "Q6_K", 11: "Q3_K",
             20: "IQ4_NL", 23: "IQ4_XS", 21: "IQ3_S"}
TYPE_NAMES = {9: "Q8_1", 10: "Q2_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS",
              18: "IQ3_XXS", 19: "IQ1_S", 22: "IQ2_S", 24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64",
              29: "IQ1_M", 39: "MXFP4", 40: "NVFP4", **SUPPORTED}
ARCHS = ("qwen35", "qwen4exp")  # GgufQwen35Source; GgufQwen4Source (Qwen4-35B-A3B, split files read as one)
# llama.cpp's qwen35 pre-tokenizer is the Qwen3.5 tokenizer.json regex (with \p{M}); transformers' Qwen3_5Tokenizer
# applies the same one whatever tokenizer.json says
QWEN35_REGEX = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
                r"|\s*[\r\n]+|\s+(?!\S)|\s+")
# The Qwen3.5 family's named special tokens (its tokenizer_config.json model_specific_special_tokens), and the added
# tokens its Hugging Face tokenizer does NOT mark special although llama.cpp types them control (the FIM / repo tokens)
QWEN35_NAMED = {"audio_bos_token": "<|audio_start|>", "audio_eos_token": "<|audio_end|>", "audio_token": "<|audio_pad|>",
                "image_token": "<|image_pad|>", "video_token": "<|video_pad|>", "vision_bos_token": "<|vision_start|>",
                "vision_eos_token": "<|vision_end|>"}
QWEN35_NOT_SPECIAL = ("<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>", "<|repo_name|>",
                      "<|file_sep|>")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "chat_template.json", "vocab.json",
                   "merges.txt", "special_tokens_map.json", "added_tokens.json", "generation_config.json")


def _load(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def _read(p):
    with open(p, encoding="utf-8") as f:
        return f.read()


def _put(p, text):
    with open(p, "w", encoding="utf-8") as f:
        f.write(text)


class Refused(Exception):
    """A GGUF (or tokenizer folder) this release cannot serve; the message says why and what to do."""


def is_gguf(path):
    try:
        with open(path, "rb") as f:
            return f.read(4) == MAGIC
    except OSError:
        return False


class _Reader:
    def __init__(self, f, size):
        self.f, self.size, self.pos = f, size, 0

    def take(self, n):
        if n < 0 or n > self.size - self.pos:
            raise Refused("invalid GGUF: truncated header")
        b = self.f.read(n)
        if len(b) != n:
            raise Refused("invalid GGUF: short read")
        self.pos += n
        return b

    def u(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def s(self):
        n = self.u("Q")
        if n > 1 << 24:
            raise Refused("invalid GGUF: string longer than 16 MiB")
        return self.take(n).decode("utf-8", "surrogateescape")


_SCALAR = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}


def read_gguf(path, tensors=True, offsets=False):
    """(metadata dict, [(tensor name, ggml type, dims)]) from the header; float32 values come back as floats.
    offsets=True: each entry also carries the tensor data's absolute byte offset in the file (4-tuples)."""
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        r = _Reader(f, size)
        if r.take(4) != MAGIC:
            raise Refused(f"{path} is not a GGUF file (no GGUF magic)")
        ver = r.u("I")
        if ver not in (2, 3):
            raise Refused(f"GGUF version {ver} (2 and 3 are read)")
        nt, nkv = r.u("Q"), r.u("Q")
        if nt > 1 << 24 or nkv > 1 << 24:
            raise Refused("invalid GGUF: tensor or metadata count out of range")

        def val(t, depth=0):
            if t in _SCALAR:
                return r.u(_SCALAR[t])
            if t == 8:
                return r.s()
            if t == 9 and depth == 0:
                et, n = r.u("I"), r.u("Q")
                if n > 1 << 26:
                    raise Refused("invalid GGUF: array longer than 64 Mi entries")
                if et in _SCALAR:  # one unpack for the whole array (token types: 248k entries)
                    sz = struct.calcsize(_SCALAR[et])
                    if n * sz > size - r.pos:
                        raise Refused("invalid GGUF: truncated header")
                    return list(struct.unpack(f"<{n}{_SCALAR[et]}", r.take(n * sz)))
                return [val(et, 1) for _ in range(n)]
            raise Refused(f"invalid GGUF: metadata value type {t}")

        kv = {}
        for _ in range(nkv):
            k = r.s()
            kv[k] = val(r.u("I"))
        ts = []
        if tensors:
            for _ in range(nt):
                name = r.s()
                nd = r.u("I")
                if nd > 8:
                    raise Refused(f"invalid GGUF: tensor {name} has {nd} dimensions")
                dims = [r.u("Q") for _ in range(nd)]
                ty = r.u("I")
                off = r.u("Q")
                ts.append((name, ty, dims, off) if offsets else (name, ty, dims))
        if offsets:  # tensor data starts at the header's end, aligned to general.alignment (32 by default)
            al = int(kv.get("general.alignment", 32) or 32)
            base = (r.pos + al - 1) // al * al
            ts = [(n, t, d, base + o) for n, t, d, o in ts]
    return kv, ts


# ---- Basalt packs (lane basalt, 17 Dec 2026): src/formats/basalt.h reads one as a qwen4exp GGUF. The pack's meta section
# holds the GGUF metadata (gguf_kv: config, tokenizer.ggml.*) and its `gguf` section's tensors; it has no chat template
# (Basalt renders its own protocol), so the template comes from --tokenizer or a tokenizer-compat/ folder beside the pack
# (Qwen's current Hugging Face tokenizer files). Its vision projector is a whole GGUF in the vision/mmproj section,
# written once into the view.
BASALT_MAGIC = b"BASALTMF"


def is_basalt(path):
    try:
        with open(path, "rb") as f:
            return f.read(8) == BASALT_MAGIC
    except OSError:
        return False


def _basalt_sections(path):
    size = os.path.getsize(path)
    with open(path, "rb") as f:
        h = f.read(65536)
    if len(h) != 65536 or h[:8] != BASALT_MAGIC:
        raise Refused(f"{path} is not a Basalt pack")
    ver, ns, fb = struct.unpack_from("<IIQ", h, 8)
    if ver not in (2, 3) or h[24] or h[25] or fb != size or ns > (65536 - 64) // 128:
        raise Refused(f"{path}: an unsupported or truncated Basalt pack (version {ver}; only one-file packs are read)")
    sec = {}
    for i in range(ns):
        e = h[64 + 128 * i: 64 + 128 * (i + 1)]
        name = e[:64].rstrip(b"\0").decode("utf-8", "replace")
        off, n = struct.unpack_from("<QQ", e, 64)
        if off > size or n > size - off:
            raise Refused(f"{path}: section {name} outside the file")
        sec[name] = (off, n)
    return sec


def read_basalt(path):
    """(gguf metadata, [(tensor name, ggml type, dims)], sections) of a Basalt pack."""
    sec = _basalt_sections(path)
    if "meta" not in sec or sec["meta"][1] > 64 << 20:
        raise Refused(f"{path}: no meta section")
    with open(path, "rb") as f:
        f.seek(sec["meta"][0])
        meta = json.loads(f.read(sec["meta"][1]).rstrip(b"\0"))
    if meta.get("format") != "basalt":
        raise Refused(f"{path}: meta.format is not basalt")
    kv = dict(meta.get("gguf_kv") or {})
    ts = [(n, int(v["type_id"]), list(v["shape"])) for n, v in (meta.get("tensors") or {}).items()]
    return kv, ts, sec


def _basalt_mmproj(path, sec, out):
    """The pack's vision/mmproj section (a whole GGUF) as out/mmproj-basalt.gguf; None when the pack has none."""
    if "vision/mmproj" not in sec:
        return None
    off, n = sec["vision/mmproj"]
    dst = os.path.join(out, "mmproj-basalt.gguf")
    with open(path, "rb") as f, open(dst, "wb") as o:
        f.seek(off)
        left = n
        while left:
            b = f.read(min(left, 64 << 20))
            if not b:
                raise Refused(f"{path}: short read of vision/mmproj")
            o.write(b)
            left -= len(b)
    if not is_gguf(dst):
        raise Refused(f"{path}: vision/mmproj is not a GGUF")
    return dst


def _f32(x):
    """A float32 metadata value as the shortest decimal that rounds to it (0.949999988 -> 0.95)."""
    if not isinstance(x, float):
        return x
    b = struct.pack("<f", x)
    for p in range(1, 10):
        y = float(f"{x:.{p}g}")
        if struct.pack("<f", y) == b:
            return y
    return x


def split_paths(path):
    """The shards of a split GGUF (<stem>-0000k-of-0000n.gguf), in order; [path] for one file."""
    m = re.match(r"^(.*)-([0-9]{5})-of-([0-9]{5})\.gguf$", path)
    if not m:
        return [path]
    n = int(m.group(3))
    return [f"{m.group(1)}-{i:05d}-of-{n:05d}.gguf" for i in range(1, n + 1)]


def check(kv, ts, path):
    """Refuse what the engine cannot load, with the reason."""
    if kv.get("general.architecture") == "qwen4exp" and int(kv.get("split.count", 1) or 1) > 1:
        # the engine reads Qwen4's split files as one (src/formats/gguf_qwen4.h): from the first shard, all present
        parts = split_paths(path)
        if len(parts) != int(kv["split.count"]) or parts[0] != path:
            raise Refused(f"{os.path.basename(path)}: start from the first part of the split GGUF (-00001-of-...)")
        for q in parts[1:]:
            if not os.path.isfile(q):
                raise Refused(f"{os.path.basename(q)} (part of the split GGUF) is missing")
            ts = ts + read_gguf(q)[1]
    elif int(kv.get("split.count", kv.get("general.split.count", 1)) or 1) > 1:
        raise Refused(f"{os.path.basename(path)} is one part of a split GGUF; merge the parts into one file first "
                      "(llama.cpp: llama-gguf-split --merge FIRST-PART OUT.gguf)")
    arch = kv.get("general.architecture", "?")
    if arch not in ARCHS:
        raise Refused(f"GGUF architecture '{arch}' is not served on the Mac (qwen35: Qwen3.5 / 3.6 / 3.8 dense; "
                      "qwen4exp: Qwen4-35B-A3B); use the model's MLX or Hugging Face checkpoint")
    bad = {}
    for name, ty, _ in ts:
        if ty not in SUPPORTED:
            bad.setdefault(TYPE_NAMES.get(ty, f"type {ty}"), []).append(name)
    if bad:
        what = ", ".join(f"{k} ({len(v)} tensors, e.g. {v[0]})" for k, v in sorted(bad.items()))
        raise Refused(f"GGUF tensor types the engine does not read: {what}; supported: "
                      f"{', '.join(sorted(set(SUPPORTED.values())))}")
    return arch


def _config(kv, ts, path, tok_src, tpl_src):
    a = kv["general.architecture"] + "."
    emb = next((d for n, _, d in ts if n == "token_embd.weight"), None)
    tc = {"model_type": "qwen3_5_text"}
    for k, m in (("hidden_size", "embedding_length"), ("intermediate_size", "feed_forward_length"),
                 ("num_attention_heads", "attention.head_count"), ("num_key_value_heads", "attention.head_count_kv"),
                 ("max_position_embeddings", "context_length")):
        if a + m in kv:
            tc[k] = kv[a + m]
    if a + "block_count" in kv:
        tc["num_hidden_layers"] = kv[a + "block_count"] - kv.get(a + "nextn_predict_layers", 0)
    if emb:
        tc["vocab_size"] = emb[1]  # ggml dims are fastest first: [hidden, vocab]
    st = os.stat(path)
    if kv["general.architecture"] == "qwen4exp":  # serve.py keys Qwen4's sampling defaults on model_type qwen4_moe
        tc["model_type"] = "qwen4_moe_text"
        return {"model_type": "qwen4_moe", "transformers_version": "5.0.0", "architectures": ["Qwen4MoeForConditionalGeneration"],
                "text_config": tc,
                "inferd_gguf": {"file": os.path.abspath(path), "size": st.st_size, "architecture": "qwen4exp",
                                "name": kv.get("general.name", ""), "file_type": kv.get("general.file_type"),
                                "tokenizer": tok_src, "chat_template": tpl_src, "vision": False,
                                "note": "built by frontend/gguf_view.py: a GGUF start is text only"}}
    # transformers_version: a config written for transformers 5 (without it, transformers 5 warns that a local tokenizer
    # may carry Mistral's old regex)
    return {"model_type": "qwen3_5", "transformers_version": "5.0.0", "architectures": ["Qwen3_5ForConditionalGeneration"], "text_config": tc,
            "inferd_gguf": {"file": os.path.abspath(path), "size": st.st_size, "architecture": kv["general.architecture"],
                            "name": kv.get("general.name", ""), "file_type": kv.get("general.file_type"),
                            "tokenizer": tok_src, "chat_template": tpl_src, "vision": False,
                            "note": "built by frontend/gguf_view.py: a GGUF start is text only"}}


def _from_gguf(kv, out):
    """tokenizer.json, tokenizer_config.json, chat_template.jinja, generation_config.json from the GGUF's metadata."""
    if "tokenizer.ggml.tokens" not in kv:
        raise Refused("this GGUF carries no tokenizer (tokenizer.ggml.tokens); pass --tokenizer <folder> with the "
                      "model's Hugging Face tokenizer.json / tokenizer_config.json")
    if kv.get("tokenizer.ggml.model") != "gpt2":
        raise Refused(f"tokenizer model '{kv.get('tokenizer.ggml.model')}' is not built from a GGUF here (gpt2 byte-level "
                      "BPE is); pass --tokenizer <folder>")
    pre = kv.get("tokenizer.ggml.pre")
    if pre not in ("qwen35", "qwen4"):
        raise Refused(f"pre-tokenizer '{pre}' is not built from a GGUF here (qwen35 and qwen4 are); pass "
                      "--tokenizer <folder>")
    # qwen4 (Qwen4-35B-A3B): llama.cpp maps it to the qwen35 regex with ignore_merges; Qwen's own tokenizer.json has the
    # same regex, no normalizer (no NFC), ignore_merges true and ByteLevel trim_offsets false (checked against
    # Qwen/Qwen4-35B-A3B tokenizer-compat/tokenizer.json: ids equal on the test corpus, frontend/test_gguf_tok.py)
    q4 = pre == "qwen4"
    if not kv.get("tokenizer.chat_template"):
        raise Refused("this GGUF carries no chat template (tokenizer.chat_template); pass --tokenizer <folder> with the "
                      "model's chat_template.jinja / tokenizer_config.json")
    toks, types = kv["tokenizer.ggml.tokens"], kv.get("tokenizer.ggml.token_type")
    merges = kv.get("tokenizer.ggml.merges") or []
    if not isinstance(types, list) or len(types) != len(toks):
        raise Refused("tokenizer.ggml.token_type is missing or not one per token")
    vocab, added = {}, []
    for i, (t, ty) in enumerate(zip(toks, types)):
        if ty == 1:  # normal
            vocab[t] = i
        elif ty in (3, 4):  # control, user-defined: the added tokens
            added.append({"id": i, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
                          "normalized": False, "special": ty == 3 and t not in QWEN35_NOT_SPECIAL})
        elif ty == 5:  # unused (the embedding's padding rows)
            continue
        else:
            raise Refused(f"token {i} has type {ty} (byte / unknown tokens are not built from a GGUF here)")
    if len(vocab) + len(added) != len({*vocab, *(a["content"] for a in added)}):
        raise Refused("the GGUF's token list has duplicates")
    mlist = []
    for m in merges:
        p = m.split(" ")
        if len(p) != 2:
            raise Refused(f"merge {m!r} is not two tokens")
        mlist.append(p)
    tj = {"version": "1.0", "truncation": None, "padding": None, "added_tokens": added,
          "normalizer": None if q4 else {"type": "NFC"},
          "pre_tokenizer": {"type": "Sequence", "pretokenizers": [
              {"type": "Split", "pattern": {"Regex": QWEN35_REGEX}, "behavior": "Isolated", "invert": False},
              {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": not q4, "use_regex": False}]},
          "post_processor": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
          "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True, "use_regex": True},
          "model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": "",
                    "end_of_word_suffix": "", "fuse_unk": False, "byte_fallback": False, "ignore_merges": q4,
                    "vocab": vocab, "merges": mlist}}
    names = {a["content"]: a["id"] for a in added}

    def tid(key):
        v = kv.get(key)
        return v if isinstance(v, int) and 0 <= v < len(toks) else None

    eos = tid("tokenizer.ggml.eos_token_id")
    if eos is None:
        raise Refused("this GGUF names no eos token (tokenizer.ggml.eos_token_id); pass --tokenizer <folder>")
    bos = tid("tokenizer.ggml.bos_token_id")
    # pad: the Qwen convention (<|endoftext|>); the server never pads, and the GGUF's own pad id (Unsloth: <|vision_pad|>)
    # would otherwise change which ids skip_special_tokens drops
    pad = "<|endoftext|>" if "<|endoftext|>" in names else (toks[tid("tokenizer.ggml.padding_token_id")]
                                                          if tid("tokenizer.ggml.padding_token_id") is not None else None)
    named = {k: v for k, v in QWEN35_NAMED.items() if v in names}
    tc = {"add_prefix_space": False, "backend": "tokenizers",
          "bos_token": toks[bos] if bos is not None and kv.get("tokenizer.ggml.add_bos_token") is True else None,
          "clean_up_tokenization_spaces": False, "eos_token": toks[eos], "errors": "replace",
          "model_max_length": kv.get(kv["general.architecture"] + ".context_length", 262144), "pad_token": pad,
          "split_special_tokens": False, "tokenizer_class": "TokenizersBackend" if q4 else "Qwen2Tokenizer", "unk_token": None,
          **named, "model_specific_special_tokens": named}
    stops = [eos] + [i for i in (tid("tokenizer.ggml.eot_token_id"), tid("tokenizer.ggml.eom_token_id"),
                                 names.get("<|endoftext|>")) if i is not None and i != eos]
    gc = {"eos_token_id": stops}
    if bos is not None:
        gc["bos_token_id"] = bos
    for k, g in (("top_k", "general.sampling.top_k"), ("top_p", "general.sampling.top_p"),
                 ("temperature", "general.sampling.temp")):
        if isinstance(kv.get(g), (int, float)) and not isinstance(kv.get(g), bool):
            gc[k] = _f32(kv[g])
    _write(out, "tokenizer.json", json.dumps(tj, ensure_ascii=False))
    _write(out, "tokenizer_config.json", json.dumps(tc, indent=2, ensure_ascii=False))
    _write(out, "chat_template.jinja", kv["tokenizer.chat_template"])
    _write(out, "generation_config.json", json.dumps(gc, indent=2))
    return len(vocab) + len(added)


def _from_folder(kv, tdir, out):
    """The tokenizer folder's files, after checking its vocabulary against the GGUF's."""
    tdir = os.path.abspath(tdir)
    if not os.path.isfile(os.path.join(tdir, "tokenizer.json")) or not os.path.isfile(os.path.join(tdir, "tokenizer_config.json")):
        raise Refused(f"--tokenizer {tdir}: needs tokenizer.json and tokenizer_config.json")
    try:
        tj = _load(os.path.join(tdir, "tokenizer.json"))
        ids = dict((tj.get("model") or {}).get("vocab") or {})
        ids.update({a["content"]: a["id"] for a in tj.get("added_tokens") or []})
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise Refused(f"--tokenizer {tdir}: unreadable tokenizer.json ({e})")
    toks = kv.get("tokenizer.ggml.tokens")
    if toks:
        types = kv.get("tokenizer.ggml.token_type") or [1] * len(toks)
        top = max(ids.values()) if ids else -1
        # unused rows (type 5), and the embedding's padding rows past the tokenizer's last id that a Basalt pack names
        # <|reserved_token_N|> (Qwen4: 248,077 tokens in a 248,320-row table)
        ggid = {t: i for i, (t, ty) in enumerate(zip(toks, types))
                if ty != 5 and not (i > top and re.fullmatch(r"<\|reserved_token_\d+\|>", t))}
        diff = sum(1 for t, i in ids.items() if ggid.get(t) != i) + sum(1 for t in ggid if t not in ids)
        if diff:
            raise Refused(f"--tokenizer {tdir} does not match the GGUF's vocabulary ({diff} tokens differ): "
                          "it is another model's tokenizer")
    tpl = os.path.isfile(os.path.join(tdir, "chat_template.jinja")) or "chat_template" in _load(
        os.path.join(tdir, "tokenizer_config.json"))
    if not tpl and not kv.get("tokenizer.chat_template"):
        raise Refused(f"--tokenizer {tdir} has no chat template and neither has the GGUF")
    for f in TOKENIZER_FILES:
        if os.path.isfile(os.path.join(tdir, f)):
            shutil.copyfile(os.path.join(tdir, f), os.path.join(out, f))
    if not tpl:  # the folder's tokenizer with the GGUF's template
        _write(out, "chat_template.jinja", kv["tokenizer.chat_template"])
    if not os.path.isfile(os.path.join(out, "generation_config.json")):
        # serve.py reads stop ids from config.json when there is no generation_config.json: the folder's config.json
        # (top level, else text_config), as serving the folder would; else the GGUF's eos
        eos = kv.get("tokenizer.ggml.eos_token_id")
        try:
            c = _load(os.path.join(tdir, "config.json"))
            eos = c.get("eos_token_id", (c.get("text_config") or {}).get("eos_token_id", eos))
        except (OSError, ValueError, AttributeError):
            pass
        eos = eos if isinstance(eos, list) else [eos] if isinstance(eos, int) else []
        _write(out, "generation_config.json", json.dumps({"eos_token_id": eos}))
    return len(ids), ("folder" if tpl else "gguf")


def _write(d, name, text):
    with open(os.path.join(d, name), "w", encoding="utf-8") as f:
        f.write(text)


# ---- Qwen4 images from a GGUF: llama.cpp's mmproj (clip, projector qwen3vl_merger) next to the model ----------------
# Unsloth ships mmproj-{BF16,F16,F32}.gguf beside the quantised shards. Its tower is "an unmodified Qwen3-VL ViT"
# (llama.cpp conversion/qwen4exp.py), the one frontend/vision.py already runs; vision.py maps the tensors back to Qwen's
# names (byte-identical to Qwen/Qwen4-35B-A3B's model.visual.* for the BF16 file).
MMPROJ_PREF = ("BF16", "F16", "F32")
MMPROJ_TYPES = {0: "F32", 1: "F16", 30: "BF16"}
QWEN4_PREPROC = {"size": {"longest_edge": 16777216, "shortest_edge": 65536}, "patch_size": 16, "temporal_patch_size": 2,
                 "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                 "image_processor_type": "Qwen2VLImageProcessorFast"}
QWEN4_VIDEO_PREPROC = {"size": {"longest_edge": 25165824, "shortest_edge": 4096}, "patch_size": 16, "temporal_patch_size": 2,
                       "merge_size": 2, "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
                       "video_processor_type": "Qwen3VLVideoProcessor"}


def find_mmproj(path):
    """The vision projector for a GGUF model: mmproj*.gguf in the model file's folder or its parent (Unsloth's layout:
    <repo>/<quant>/<shards> with <repo>/mmproj-BF16.gguf), BF16 preferred, then F16, then F32. None when there is none."""
    for d in (os.path.dirname(os.path.abspath(path)), os.path.dirname(os.path.dirname(os.path.abspath(path)))):
        try:
            c = sorted(f for f in os.listdir(d) if f.lower().startswith("mmproj") and f.endswith(".gguf"))
        except OSError:
            continue
        if c:
            rank = lambda f: next((i for i, t in enumerate(MMPROJ_PREF) if t in f.upper()), len(MMPROJ_PREF))
            return os.path.realpath(os.path.join(d, min(c, key=rank)))
    return None


def _vision(mm, names):
    """(vision_config, top-level token ids) for a Qwen4 mmproj; Refused when it is not a Qwen3-VL projector."""
    kv, ts = read_gguf(mm)
    if kv.get("general.architecture") != "clip" or not kv.get("clip.has_vision_encoder"):
        raise Refused(f"{mm} is not a vision projector (general.architecture {kv.get('general.architecture')!r})")
    if kv.get("clip.projector_type") != "qwen3vl_merger":
        raise Refused(f"{mm}: projector type {kv.get('clip.projector_type')!r} is not Qwen3-VL's (qwen3vl_merger)")
    bad = sorted({MMPROJ_TYPES.get(t, TYPE_NAMES.get(t, str(t))) for _, t, _ in ts if t not in MMPROJ_TYPES})
    if bad:
        raise Refused(f"{mm}: tensor types {bad} (vision projectors are read in F32 / F16 / BF16)")
    dims = {n: d for n, _, d in ts}
    if "v.patch_embd.weight.1" not in dims or "v.position_embd.weight" not in dims:
        raise Refused(f"{mm}: no two-frame patch embedding / position table (not a Qwen3-VL tower)")
    v = "clip.vision."
    vc = {"model_type": "qwen4_moe_vision", "deepstack_visual_indexes": [], "depth": kv[v + "block_count"],
          "hidden_act": "gelu_pytorch_tanh", "hidden_size": kv[v + "embedding_length"], "in_channels": 3,
          "initializer_range": 0.02, "intermediate_size": kv[v + "feed_forward_length"], "num_heads": kv[v + "attention.head_count"],
          "num_position_embeddings": dims["v.position_embd.weight"][1], "out_hidden_size": kv[v + "projection_dim"],
          "patch_size": kv[v + "patch_size"], "spatial_merge_size": kv.get(v + "spatial_merge_size", 2), "temporal_patch_size": 2}
    ids = {k: names[t] for k, t in (("image_token_id", "<|image_pad|>"), ("video_token_id", "<|video_pad|>"),
                                    ("vision_start_token_id", "<|vision_start|>"), ("vision_end_token_id", "<|vision_end|>"))}
    return vc, ids


def _stamp(path, tdir):
    st = os.stat(path)
    s = {"view": VIEW_VERSION, "file": os.path.abspath(path), "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    if tdir:
        tdir = os.path.abspath(tdir)
        s["tokenizer"] = {f: os.stat(os.path.join(tdir, f)).st_mtime_ns for f in TOKENIZER_FILES
                          if os.path.isfile(os.path.join(tdir, f))}
        s["tokenizer_dir"] = tdir
    mm = find_mmproj(path)
    if mm:
        st = os.stat(mm)
        s["mmproj"] = {"file": mm, "size": st.st_size, "mtime_ns": st.st_mtime_ns}
    return s


def build(path, root, tokenizer=None, log=None, dry=False):
    """The view directory for this GGUF (+ tokenizer folder) under root: reused when its stamp matches, else built in a
    temporary directory and renamed into place. dry: every check, nothing kept (the path a start would use). Raises
    Refused."""
    log = log or (lambda m: None)
    given = os.path.abspath(path)  # the name (an Ollama blob through a link keeps the link's name)
    path = os.path.realpath(path)
    if is_basalt(path):
        return build_basalt(path, root, tokenizer, log, dry)
    if not is_gguf(path):
        raise Refused(f"{path} is not a GGUF file (no GGUF magic)")
    stamp = _stamp(path, tokenizer)
    key = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:16]
    stem = os.path.basename(given)
    stem = stem[:-5] if stem.endswith(".gguf") else stem
    view = os.path.join(root, key, stem)
    try:
        if _load(os.path.join(view, "inferd_view.json")) == stamp:
            info = _load(os.path.join(view, "config.json"))["inferd_gguf"]
            log(f"GGUF view (cached): {view}: tokenizer from the {info['tokenizer']}, chat template from the "
                f"{info['chat_template']}; " + (f"images from {os.path.basename(info['mmproj'])}" if info.get("mmproj") else "text only"))
            return view
    except (OSError, ValueError, KeyError, TypeError):
        pass
    kv, ts = read_gguf(path)
    check(kv, ts, path)
    if dry:
        tmp = tempfile.mkdtemp(prefix="gguf-view-")
    else:
        os.makedirs(os.path.join(root, key), mode=0o700, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=".tmp-", dir=os.path.join(root, key))
    try:
        if tokenizer:
            n, tpl_src = _from_folder(kv, tokenizer, tmp)
            tok_src = "folder " + os.path.abspath(tokenizer)
            tpl_src = tok_src if tpl_src == "folder" else "GGUF"
        else:
            n = _from_gguf(kv, tmp)
            tok_src = tpl_src = "GGUF"
        cfg = _config(kv, ts, path, tok_src, tpl_src)
        mm = stamp.get("mmproj", {}).get("file") if kv["general.architecture"] == "qwen4exp" else None
        if mm:
            names = {t: i for i, t in enumerate(kv["tokenizer.ggml.tokens"])}
            vc, ids = _vision(mm, names)
            if vc["out_hidden_size"] != cfg["text_config"].get("hidden_size"):
                raise Refused(f"{mm}: projects to {vc['out_hidden_size']}, the model's hidden size is {cfg['text_config'].get('hidden_size')}")
            cfg.update(ids, vision_config=vc)
            cfg["inferd_gguf"].update(vision=True, mmproj=mm, note="built by frontend/gguf_view.py: images from the mmproj file")
            _write(tmp, "preprocessor_config.json", json.dumps(QWEN4_PREPROC, indent=2))
            _write(tmp, "video_preprocessor_config.json", json.dumps(QWEN4_VIDEO_PREPROC, indent=2))
        _write(tmp, "config.json", json.dumps(cfg, indent=2))
        _write(tmp, "inferd_view.json", json.dumps(stamp, indent=2))
        if dry:
            shutil.rmtree(tmp)
            log(f"GGUF view (dry run, not written): {view}: tokenizer from the {tok_src}, chat template from the "
                f"{tpl_src}; text only")
            return view
        if os.path.isdir(view):
            shutil.rmtree(view)
        os.rename(tmp, view)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    vis = (f"images from {os.path.basename(mm)}" if mm else
           "text only (images: put the model's mmproj*.gguf beside it, or use the MLX / Hugging Face checkpoint)")
    log(f"GGUF view: {view}: {kv.get('general.name', stem)} ({kv['general.architecture']}), {n} tokens, tokenizer from "
        f"the {tok_src}, chat template from the {tpl_src}; {vis}")
    return view


def build_basalt(path, root, tokenizer, log, dry):
    """build() for a Basalt pack: tokenizer and template from --tokenizer or <pack dir>/tokenizer-compat (vocabulary
    checked against the pack's), config from its GGUF metadata, images from its vision/mmproj section."""
    if not tokenizer:
        side = os.path.join(os.path.dirname(path), "tokenizer-compat")
        if not os.path.isfile(os.path.join(side, "tokenizer.json")):
            raise Refused(f"{os.path.basename(path)} is a Basalt pack, which carries no chat template: pass --tokenizer "
                          "<folder> (Qwen4's Hugging Face tokenizer files) or put them in tokenizer-compat/ beside the pack")
        tokenizer = side
    st = os.stat(path)
    tdir = os.path.abspath(tokenizer)
    stamp = {"view": VIEW_VERSION, "basalt": 1, "file": path, "size": st.st_size, "mtime_ns": st.st_mtime_ns,
             "tokenizer": {f: os.stat(os.path.join(tdir, f)).st_mtime_ns for f in TOKENIZER_FILES
                           if os.path.isfile(os.path.join(tdir, f))}, "tokenizer_dir": tdir}
    key = hashlib.sha256(json.dumps(stamp, sort_keys=True).encode()).hexdigest()[:16]
    stem = os.path.basename(path)
    stem = stem[:-7] if stem.endswith(".basalt") else stem
    view = os.path.join(root, key, stem)
    try:
        if _load(os.path.join(view, "inferd_view.json")) == stamp:
            log(f"Basalt view (cached): {view}")
            return view
    except (OSError, ValueError, KeyError, TypeError):
        pass
    kv, ts, sec = read_basalt(path)
    check(kv, ts, path)
    if kv.get("general.architecture") != "qwen4exp":
        raise Refused(f"{path}: only Qwen4 (qwen4exp) Basalt packs are served")
    if dry:
        tmp = tempfile.mkdtemp(prefix="gguf-view-")
    else:
        os.makedirs(os.path.join(root, key), mode=0o700, exist_ok=True)
        tmp = tempfile.mkdtemp(prefix=".tmp-", dir=os.path.join(root, key))
    try:
        n, tpl_src = _from_folder(kv, tokenizer, tmp)
        tok_src = "folder " + tdir
        cfg = _config(kv, ts, path, tok_src, tok_src if tpl_src == "folder" else "pack")
        cfg["inferd_gguf"].update(container="basalt", note="built by frontend/gguf_view.py from a Basalt pack")
        mm = None if dry else _basalt_mmproj(path, sec, tmp)
        if mm:
            names = {t: i for i, t in enumerate(kv["tokenizer.ggml.tokens"])}
            vc, ids = _vision(mm, names)
            if vc["out_hidden_size"] != cfg["text_config"].get("hidden_size"):
                raise Refused(f"{path}: vision/mmproj projects to {vc['out_hidden_size']}, the model's hidden size is "
                              f"{cfg['text_config'].get('hidden_size')}")
            final_mm = os.path.join(view, os.path.basename(mm))
            cfg.update(ids, vision_config=vc)
            cfg["inferd_gguf"].update(vision=True, mmproj=final_mm, note="built by frontend/gguf_view.py from a Basalt "
                                      "pack: images from its vision/mmproj section")
            _write(tmp, "preprocessor_config.json", json.dumps(QWEN4_PREPROC, indent=2))
            _write(tmp, "video_preprocessor_config.json", json.dumps(QWEN4_VIDEO_PREPROC, indent=2))
        _write(tmp, "config.json", json.dumps(cfg, indent=2))
        _write(tmp, "inferd_view.json", json.dumps(stamp, indent=2))
        if dry:
            shutil.rmtree(tmp)
            log(f"Basalt view (dry run, not written): {view}")
            return view
        if os.path.isdir(view):
            shutil.rmtree(view)
        os.rename(tmp, view)
    except BaseException:
        shutil.rmtree(tmp, ignore_errors=True)
        raise
    log(f"Basalt view: {view}: {n} tokens, tokenizer and chat template from {tdir}; "
        + ("images from the pack's vision/mmproj" if mm else "text only"))
    return view


def facts(path):
    """'qwen35 HIDDEN LAYERS' for run.sh's memory plan, after the same checks a start makes. Raises Refused."""
    if is_basalt(os.path.realpath(path)):
        kv, ts, _ = read_basalt(os.path.realpath(path))
        arch = check(kv, ts, path)
        a = arch + "."
        return f"{arch} {kv[a + 'embedding_length']} {kv[a + 'block_count'] - kv.get(a + 'nextn_predict_layers', 0)}"
    kv, ts = read_gguf(os.path.realpath(path))
    arch = check(kv, ts, path)
    a = arch + "."
    return f"{arch} {kv[a + 'embedding_length']} {kv[a + 'block_count'] - kv.get(a + 'nextn_predict_layers', 0)}"


def main(argv):
    import argparse
    if argv[:1] == ["--facts"] and len(argv) == 2:
        try:
            print(facts(argv[1]))
        except (Refused, KeyError) as e:
            print(f"gguf_view: {e}", file=sys.stderr)
            return 2
        return 0
    p = argparse.ArgumentParser(description="Build the front end's view of a GGUF file (prints its directory).")
    p.add_argument("gguf")
    p.add_argument("root", help="where views are kept (run.sh: INFERD_CACHE/gguf)")
    p.add_argument("--tokenizer", help="a Hugging Face tokenizer folder to use instead of the GGUF's own")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--dry-run", action="store_true", help="check everything, write nothing")
    a = p.parse_args(argv)
    try:
        v = build(a.gguf, a.root, a.tokenizer, log=None if a.quiet else (lambda m: print(m, file=sys.stderr)),
                  dry=a.dry_run)
    except Refused as e:
        print(f"gguf_view: {e}", file=sys.stderr)
        return 2
    print(v)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
