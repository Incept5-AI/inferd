#!/usr/bin/env python3
"""Flash-Next test sequences: short prose, short code, a chat prompt, and long prose/code (default 5000 tokens, past the
QSA dense window of 2051 so the indexer's top-k selection is exercised). Runs in the vLLM image.
usage: fnmktoks.py out.txt [long_len]"""
import sys, glob, os, inspect
from transformers import AutoTokenizer
import transformers.models.qwen3_5.modeling_qwen3_5 as mq
snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/*")), key=os.path.getmtime)[-1]
tok = AutoTokenizer.from_pretrained(snap)
prose = open("/w/tmp/sherlock.txt").read()
code = inspect.getsource(mq)
n = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
msgs = [{"role": "user", "content": "Write a haiku about a GPU that runs out of memory."}]
chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
rows = [tok.encode(prose)[:400], tok.encode(code)[:400], tok.encode(chat), tok.encode(prose)[:n], tok.encode(code)[:n]]
with open(sys.argv[1], "w") as f:
    for ids in rows:
        f.write(" ".join(map(str, ids)) + "\n")
print([len(r) for r in rows])
