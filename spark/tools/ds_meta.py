#!/usr/bin/env python3
"""DeepSeek V4.1 Engram hashing tables -> one binary file the engine (src/ds_model.cu) and tools/ds_ref.py both read.

Follows mlx-vlm's deepseek_v41/engram.py (build_compressed_token_map, compute_hash_multipliers, EngramLayout) exactly:
  token_map[v]   compressed id of token v (NFKC/NFD/strip accents/lowercase/whitespace-collapse; undecodable -> raw token)
  mult[l][s]     odd int64 multiplier per (Engram layer, look-back s = 0..3), numpy default_rng(10007 * layer_id)
  prime[l][g][h] bucket count per (layer, n-gram size g+2, head h), consecutive unused primes from engram_vocab_size
  off[l][c]      bucket offset of hash column c = g*8+h in the layer's table (cumsum of that layer's primes)
Hash of row at position p, layer l: tok[s] = compressed id at p-s (pad id once p-s < 0 or a dead token, and for every
larger s too); rolling = tok[0]*mult[0]; for g = 1..3: rolling ^= tok[g]*mult[g]; id[(g-1)*8+h] = rolling % prime[l][g-1][h] + off.

File layout (little endian): magic "DSMETA01", i32 V, i32 cvocab, i32 pad_cid, i32 n_layers(2), i32 max_ngram(4),
i32 heads(8), i32 layer_ids[n_layers], i64 rows[n_layers], i32 token_map[V], i64 mult[n_layers][max_ngram],
i64 prime[n_layers][max_ngram-1][heads], i64 off[n_layers][(max_ngram-1)*heads].

usage: ds_meta.py <model dir with config.json + tokenizer.json> <out.bin> [--check]
Runs anywhere `tokenizers` and numpy import (the vLLM image has both).
"""
import json
import struct
import sys

import numpy as np


def is_prime(n):
    if n < 2:
        return False
    if n % 2 == 0:
        return n == 2
    i = 3
    while i * i <= n:
        if n % i == 0:
            return False
        i += 2
    return True


def next_prime(start, seen):
    c = start + 1
    while not is_prime(c) or c in seen:
        c += 1
    return c


def token_map(tok_file):
    from tokenizers import Regex, Tokenizer, normalizers

    backend = Tokenizer.from_file(tok_file)
    sentinel = ""
    norm = normalizers.Sequence([
        normalizers.NFKC(), normalizers.NFD(), normalizers.StripAccents(), normalizers.Lowercase(),
        normalizers.Replace(Regex(r"[ \t\r\n]+"), " "), normalizers.Replace(Regex(r"^ $"), sentinel),
        normalizers.Strip(), normalizers.Replace(sentinel, " "),
    ])
    n = backend.get_vocab_size(with_added_tokens=True)
    key_to_new, lookup = {}, [0] * n
    for t in range(n):
        text = backend.decode([t], skip_special_tokens=False)
        if "�" in text:
            key = backend.id_to_token(t)
        else:
            nz = norm.normalize_str(text)
            key = nz if nz else text
        nid = key_to_new.get(key)
        if nid is None:
            nid = len(key_to_new)
            key_to_new[key] = nid
        lookup[t] = nid
    return lookup, len(key_to_new)


def main():
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    d, out = sys.argv[1], sys.argv[2]
    cfg = json.load(open(f"{d}/config.json"))
    c = cfg.get("text_config", cfg)
    layers = c["engram_layer_ids"]
    rows = c["engram_num_embeddings"]
    ng, heads, ev = c["engram_max_ngram_size"], c["engram_n_heads"], c["engram_vocab_size"]
    tmap, cv = token_map(f"{d}/tokenizer.json")
    if cv != c["engram_compressed_vocab_size"]:
        sys.exit(f"compressed vocab {cv} != config {c['engram_compressed_vocab_size']}")
    V = c["vocab_size"]
    if len(tmap) < V:  # ids past the tokenizer (padding rows of the embedding) map to the pad id's class
        tmap += [tmap[c["engram_pad_token_id"]]] * (V - len(tmap))
    tmap = tmap[:V]
    pad = tmap[c["engram_pad_token_id"]]
    bound = max(1, (np.iinfo(np.int64).max // cv) // 2)
    mult = np.stack([np.random.default_rng(10007 * l).integers(0, bound, size=(ng,), dtype=np.int64) * 2 + 1
                     for l in layers])
    seen, primes = set(), []
    for _ in layers:
        per = []
        for _ in range(ng - 1):
            cur, hs = ev - 1, []
            for _ in range(heads):
                cur = next_prime(cur, seen)
                seen.add(cur)
                hs.append(cur)
            per.append(hs)
        primes.append(per)
    primes = np.array(primes, dtype=np.int64)
    off = np.stack([np.concatenate([[0], np.cumsum(p.reshape(-1))[:-1]]) for p in primes]).astype(np.int64)
    for li, p in enumerate(primes):
        if int(p.sum()) != rows[li]:
            sys.exit(f"layer {layers[li]}: primes sum {int(p.sum())} != engram_num_embeddings {rows[li]}")
    with open(out, "wb") as f:
        f.write(b"DSMETA01")
        f.write(struct.pack("<6i", V, cv, pad, len(layers), ng, heads))
        f.write(np.array(layers, dtype=np.int32).tobytes())
        f.write(np.array(rows, dtype=np.int64).tobytes())
        f.write(np.array(tmap, dtype=np.int32).tobytes())
        f.write(mult.astype(np.int64).tobytes())
        f.write(primes.tobytes())
        f.write(off.tobytes())
    print(f"{out}: V {V} cvocab {cv} pad {pad} layers {layers} mult {mult.tolist()} first primes {primes[0,0,:3].tolist()}")


def read(path):
    """Load a ds_meta file into a dict of numpy arrays (used by ds_ref.py)."""
    b = open(path, "rb").read()
    assert b[:8] == b"DSMETA01"
    V, cv, pad, nl, ng, heads = struct.unpack_from("<6i", b, 8)
    o = 32
    def take(dt, n):
        nonlocal o
        a = np.frombuffer(b, dtype=dt, count=n, offset=o)
        o += a.nbytes
        return a
    layers = take(np.int32, nl)
    rows = take(np.int64, nl)
    tmap = take(np.int32, V)
    mult = take(np.int64, nl * ng).reshape(nl, ng)
    primes = take(np.int64, nl * (ng - 1) * heads).reshape(nl, ng - 1, heads)
    off = take(np.int64, nl * (ng - 1) * heads).reshape(nl, (ng - 1) * heads)
    return dict(V=V, cvocab=cv, pad=pad, layers=layers.tolist(), rows=rows, tmap=tmap, mult=mult, primes=primes,
                off=off, ng=ng, heads=heads)


def hashes(meta, li, comp):
    """Hash ids [T, 24] for Engram layer index li over the compressed id history `comp` (int64 [T]; -1 = dead)."""
    T, ng = len(comp), meta["ng"]
    pad = meta["pad"]
    toks, blocked = [], np.zeros(T, dtype=bool)
    pos = np.arange(T)
    for s in range(ng):
        src = comp[np.clip(pos - s, 0, None)]
        blocked = blocked | (pos < s) | (src == -1)
        toks.append(np.where(blocked, pad, src).astype(np.int64))
    m = meta["mult"][li]
    rolling = toks[0] * m[0]
    out = []
    for g in range(1, ng):
        rolling = np.bitwise_xor(rolling, toks[g] * m[g])
        out.append(rolling[:, None] % meta["primes"][li, g - 1][None, :])
    return np.concatenate(out, axis=1) + meta["off"][li][None, :]


if __name__ == "__main__":
    main()
