#!/usr/bin/env python3
"""Token files for the Qwen3.6-35B-A3B gates. Runs in the vLLM image with the tree mounted at /w:
  q36toks.py short <out>          the 4 short prompts of mktoks.py
  q36toks.py long <out> [n=3000]  n tokens of a prose file (PROSE=<path under the mounted tree>, default /w/prose.txt) and n of engine/src/scheduler.h (code)
  q36toks.py decode <id> ...      print the ids as text"""
import sys, glob, os
from transformers import AutoTokenizer
snap = os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-NVFP4/snapshots/"
                          "739af1e7aac320af1682ed1e0cce369af4c5265d")
if not os.path.isdir(snap):
    snap = "/root/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-NVFP4/snapshots/739af1e7aac320af1682ed1e0cce369af4c5265d"
tok = AutoTokenizer.from_pretrained(snap)
cmd = sys.argv[1]
if cmd == "decode":
    for t in sys.argv[2:]:
        print(t, repr(tok.decode([int(t)])))
    sys.exit()
if cmd == "short":
    texts = [
        "The capital of France is",
        "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
        "In 1905, Albert Einstein published four papers that changed physics. The first explained the photoelectric effect, the second",
    ]
    msgs = [{"role": "user", "content": "Write a haiku about a GPU that runs out of memory."}]
    texts.append(tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False))
    seqs = [tok.encode(t) for t in texts]
else:
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 3000
    seqs = [tok.encode(open(f).read())[:n] for f in (os.environ.get("PROSE", "/w/prose.txt"), "/w/engine/src/scheduler.h")]
with open(sys.argv[2], "w") as f:
    for s in seqs:
        f.write(" ".join(map(str, s)) + "\n")
print([len(s) for s in seqs])
