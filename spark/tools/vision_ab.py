"""Greedy A/B of image prompts between two OpenAI servers (inferd-spark vs vLLM), 2026-11-26.

  python3 vision_ab.py --a http://127.0.0.1:8310 --b http://127.0.0.1:8320 --model qwen3.8-27b

Same prompts, temperature 0, thinking off, max_tokens 96. Per prompt: identical or the length of the common prefix (in
characters) and both answers. Text-only prompts are included as the baseline divergence of the two engines (the
NVFP4 fast preset differs from vLLM's kernels in rounding, so greedy answers drift apart even without images).
"""
import argparse
import json
import sys
import urllib.request

sys.path.insert(0, __file__.rsplit("/", 1)[0])
ap = argparse.ArgumentParser()
ap.add_argument("--a", required=True)
ap.add_argument("--b", required=True)
ap.add_argument("--model", required=True)
ap.add_argument("--max-tokens", type=int, default=96)
args = ap.parse_args()
sys.argv = [sys.argv[0], "--model", args.model]  # vision_test's parser (its image helpers only)
import vision_test as vt  # noqa: E402  (image builders only)


def ask(url, content):
    body = {"model": args.model, "messages": [{"role": "user", "content": content}], "max_tokens": args.max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    req = urllib.request.Request(url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        return json.load(r)["choices"][0]["message"]["content"] or ""


P = "Describe this image in detail in three sentences."
cases = [
    ("text-only story", "Write one paragraph about a lighthouse keeper."),
    ("text-only facts", "List five facts about Jupiter, one line each."),
    ("shapes", [vt.img_part(vt.shapes()), {"type": "text", "text": vt.Q if hasattr(vt, "Q") else P}]),
    ("text img", [vt.img_part(vt.text_img()), {"type": "text", "text": "What text is written in this image?"}]),
    ("chart", [vt.img_part(vt.chart()), {"type": "text", "text": "Describe this bar chart: labels and relative heights."}]),
    ("two images", [vt.img_part(vt.shapes()), vt.img_part(vt.text_img()), {"type": "text", "text": "Compare the two images."}]),
    ("wide 1344x448", [vt.img_part(vt.noise_photo(1344, 448, 5)), {"type": "text", "text": P}]),
    ("tall 448x1344", [vt.img_part(vt.noise_photo(448, 1344, 6)), {"type": "text", "text": P}]),
    ("photo 896", [vt.img_part(vt.noise_photo(896, 896, 7)), {"type": "text", "text": P}]),
    ("photo 1344", [vt.img_part(vt.noise_photo(1344, 1344, 8)), {"type": "text", "text": P}]),
    ("text after image", [vt.img_part(vt.text_img("HELLO 42")), {"type": "text", "text": "Read the text, then write a short poem that uses it."}]),
]
same = 0
for name, content in cases:
    x, y = ask(args.a, content), ask(args.b, content)
    k = next((i for i, (c, d) in enumerate(zip(x, y)) if c != d), min(len(x), len(y)))
    same += x == y
    print(f"{'SAME' if x == y else f'diverge@{k}':12s} {name}\n   A: {x[:220]!r}\n   B: {y[:220]!r}", flush=True)
print(f"{same}/{len(cases)} identical")
