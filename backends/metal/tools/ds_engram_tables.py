#!/usr/bin/env python3
# ds_engram_tables.py MODEL_DIR OUT.json: the host-side constants of DeepSeek-V4.1's Engram n-gram hash, computed as
# mlx-vlm's engram.py does (build_compressed_token_map from the tokenizer, compute_hash_multipliers from a per-layer
# numpy RNG, the prime bucket sizes and their offsets): token_map [vocab], pad (compressed id of the pad token),
# per Engram layer: multipliers [max_ngram], primes [max_ngram - 1][heads] and offsets (flat, cumulative).
import json, os, sys
import numpy as np

md, out = sys.argv[1], sys.argv[2]
cfg = json.load(open(os.path.join(md, "config.json")))
tc = cfg.get("text_config", cfg)


def is_prime(n):
    if n < 2: return False
    if n % 2 == 0: return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0: return False
        i += 2
    return True


def next_prime(start, seen):
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


def token_map():
    from tokenizers import Tokenizer, Regex, normalizers
    backend = Tokenizer.from_file(os.path.join(md, "tokenizer.json"))
    sentinel = ""
    norm = normalizers.Sequence([normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
                                 normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
                                 normalizers.Strip(), normalizers.Replace(sentinel, " ")])
    n = backend.get_vocab_size(with_added_tokens=True)
    key_to_new, lookup = {}, [0] * n
    for tid in range(n):
        text = backend.decode([tid], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(tid)
        else:
            normalized = norm.normalize_str(text)
            key = normalized if normalized else text
        new = key_to_new.get(key)
        if new is None:
            new = len(key_to_new)
            key_to_new[key] = new
        lookup[tid] = new
    return lookup, len(key_to_new)


tm, cvocab = token_map()
if cvocab != tc["engram_compressed_vocab_size"]:
    sys.exit(f"compressed vocab {cvocab} != config {tc['engram_compressed_vocab_size']}")
layers, maxn, heads = tc["engram_layer_ids"], tc["engram_max_ngram_size"], tc["engram_n_heads"]
bound = max(1, (np.iinfo(np.int64).max // cvocab) // 2)
seen, res = set(), []
for lid in layers:
    mult = (np.random.default_rng(10007 * lid).integers(0, bound, size=(maxn,), dtype=np.int64) * 2 + 1).tolist()
    primes = []
    for _ in range(maxn - 1):
        cur, sizes = tc["engram_vocab_size"] - 1, []
        for _ in range(heads):
            cur = next_prime(cur, seen)
            seen.add(cur)
            sizes.append(cur)
        primes.append(sizes)
    flat = [p for row in primes for p in row]
    offsets = np.cumsum([0, *flat[:-1]]).tolist()
    res.append({"layer": lid, "multipliers": mult, "primes": primes, "offsets": offsets})
json.dump({"token_map": tm, "pad": tm[tc["engram_pad_token_id"]], "max_ngram": maxn, "heads": heads, "layers": res}, open(out, "w"))
print(out, "vocab", len(tm), "compressed", cvocab, "pad", tm[tc["engram_pad_token_id"]],
      [(r["layer"], r["offsets"][-1] + r["primes"][-1][-1]) for r in res])
