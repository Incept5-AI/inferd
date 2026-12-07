#!/usr/bin/env python3
"""Token file for ds_check / ds_ref.py: BOS + the first T-1 tokens of a text file, one line of ids.
usage: ds_mktoks.py <model dir (tokenizer.json)> <text file> <T> <out> [offset_chars]"""
import sys

from tokenizers import Tokenizer

d, src, T, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
off = int(sys.argv[5]) if len(sys.argv) > 5 else 0
tok = Tokenizer.from_file(f"{d}/tokenizer.json")
ids = tok.encode(open(src).read()[off:], add_special_tokens=False).ids
ids = [0] + ids[: T - 1]  # bos_token_id 0
if len(ids) < T:
    sys.exit(f"text too short: {len(ids)} tokens")
open(out, "w").write(" ".join(map(str, ids)) + "\n")
print(f"{out}: {len(ids)} tokens; starts {tok.decode(ids[:24])!r}")
