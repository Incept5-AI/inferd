#!/usr/bin/env python3
"""Write test token sequences (one per line) using the checkpoint tokenizer. Runs in the vLLM image."""
import sys, glob, os
from transformers import AutoTokenizer
snap = sorted(glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/*")), key=os.path.getmtime)[-1]
tok = AutoTokenizer.from_pretrained(snap)
texts = [
    "The capital of France is",
    "def fibonacci(n):\n    \"\"\"Return the n-th Fibonacci number.\"\"\"\n",
    "In 1905, Albert Einstein published four papers that changed physics. The first explained the photoelectric effect, the second",
]
msgs = [{"role": "user", "content": "Write a haiku about a GPU that runs out of memory."}]
chat = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
texts.append(chat)
with open(sys.argv[1], "w") as f:
    for t in texts:
        f.write(" ".join(map(str, tok.encode(t))) + "\n")
print(open(sys.argv[1]).read())
