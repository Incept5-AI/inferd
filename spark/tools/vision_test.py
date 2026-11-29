"""Image-input checks for inferd-spark (2026-11-26): synthetic images through the OpenAI front end.

  python3 vision_test.py --url http://127.0.0.1:8310 --model qwen3.8-27b [--speed] [--out answers.json]

Runs anywhere with Pillow (the vLLM image). Greedy, thinking off. Prints each answer and a pass/fail on keywords:
  shapes    a red circle and a blue square on white      -> mentions red, circle, blue, square
  text      rendered "SPARK 7319"                         -> contains 7319
  chart     bar chart, bars A=3 B=9 C=5                   -> says B
  two       two images in one message (shapes, text)       -> mentions 7319 and circle
  cache     the shapes request again                      -> prompt cached tokens > 0 (prefix cache hit)
  other     a different image with the same prompt        -> answer differs (no false prefix hit)
  followup  shapes, the answer, then a text-only question -> answers about the image
--speed: encode+prefill TTFT at 448/896/1344 px, decode tok/s with an image, aggregate at 8 concurrent image requests.
"""
import argparse
import base64
import concurrent.futures as cf
import io
import json
import time
import urllib.request

from PIL import Image, ImageDraw, ImageFont

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8310")
ap.add_argument("--model", required=True)
ap.add_argument("--speed", action="store_true")
ap.add_argument("--out")
ap.add_argument("--think", action="store_true")
a = ap.parse_args() if __name__ == "__main__" else ap.parse_args(["--model", "-"])


def font(n):
    try:
        return ImageFont.load_default(size=n)
    except TypeError:
        return ImageFont.load_default()


def png(img):
    b = io.BytesIO()
    img.save(b, "PNG")
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def shapes(w=640, h=480, seed=0):
    im = Image.new("RGB", (w, h), "white")
    d = ImageDraw.Draw(im)
    d.ellipse([w * 0.1, h * 0.25, w * 0.4, h * 0.65], fill=(220, 30, 30))
    d.rectangle([w * 0.55, h * 0.25, w * 0.85, h * 0.65], fill=(30, 60, 220))
    return im


def text_img(s="SPARK 7319", w=960, h=320):
    im = Image.new("RGB", (w, h), "white")
    ImageDraw.Draw(im).text((60, 110), s, fill="black", font=font(80))
    return im


def chart():
    im = Image.new("RGB", (640, 480), "white")
    d = ImageDraw.Draw(im)
    for i, (lab, v) in enumerate((("A", 3), ("B", 9), ("C", 5))):
        x = 100 + i * 170
        d.rectangle([x, 420 - v * 40, x + 100, 420], fill=(40, 120, 200))
        d.text((x + 40, 430), lab, fill="black", font=font(32))
    d.line([60, 420, 600, 420], fill="black", width=3)
    return im


def noise_photo(w, h, seed):
    import random
    r = random.Random(seed)
    im = Image.new("RGB", (w, h), (r.randrange(256), r.randrange(256), r.randrange(256)))
    d = ImageDraw.Draw(im)
    for _ in range(40):
        x, y = r.randrange(w), r.randrange(h)
        d.ellipse([x, y, x + r.randrange(20, w // 3), y + r.randrange(20, h // 3)],
                  fill=(r.randrange(256), r.randrange(256), r.randrange(256)))
    return im


def chat(content, max_tokens=96, history=None, **kw):
    msgs = (history or []) + [{"role": "user", "content": content}]
    body = {"model": a.model, "messages": msgs, "max_tokens": max_tokens, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": a.think}, **kw}
    req = urllib.request.Request(a.url + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=900) as r:
            j = json.load(r)
    except urllib.error.HTTPError as e:
        return {"error": e.code, "body": e.read().decode()[:300], "s": time.time() - t0}
    u = j.get("usage", {})
    return {"text": j["choices"][0]["message"].get("content") or "", "usage": u, "s": time.time() - t0,
            "cached": (u.get("prompt_tokens_details") or {}).get("cached_tokens")}


def img_part(im):
    return {"type": "image_url", "image_url": {"url": png(im)}}


fails, results = 0, {}


def check(name, r, ok):
    global fails
    fails += not ok
    results[name] = r
    t = r.get("text", r.get("body", ""))
    print(f"{'OK  ' if ok else 'FAIL'} {name:9s} {r.get('s', 0):5.1f}s ptok={r.get('usage', {}).get('prompt_tokens')} "
          f"cached={r.get('cached')} | {t[:160]!r}", flush=True)


def main():
    global fails
    Q = "Describe this image in one sentence: name every shape and its colour."
    r = chat([img_part(shapes()), {"type": "text", "text": Q}])
    lt = r.get("text", "").lower()
    check("shapes", r, all(w in lt for w in ("red", "circle", "blue")) and ("square" in lt or "rectangle" in lt))
    r = chat([img_part(text_img()), {"type": "text", "text": "What text is written in this image? Reply with the text only."}])
    check("text", r, "7319" in r.get("text", ""))
    r = chat([img_part(chart()), {"type": "text", "text": "Which bar is the tallest? Reply with its letter only."}])
    check("chart", r, r.get("text", "").strip().strip(".").upper().endswith("B"))
    r = chat([img_part(shapes()), img_part(text_img()),
              {"type": "text", "text": "Briefly: what is in the first image, and what number is in the second?"}])
    check("two", r, "7319" in r.get("text", "") and "circle" in r.get("text", "").lower())
    r = chat([img_part(shapes()), {"type": "text", "text": Q}])
    check("cache", r, (r.get("cached") or 0) > 0 and r.get("text") == results["shapes"].get("text"))
    r = chat([img_part(noise_photo(640, 480, int(time.time()))), {"type": "text", "text": Q}])
    check("other", r, "text" in r and (r.get("cached") or 0) < results["shapes"]["usage"].get("prompt_tokens", 0) - 50)
    hist = [{"role": "user", "content": [img_part(shapes()), {"type": "text", "text": Q}]},
            {"role": "assistant", "content": results["shapes"].get("text", "")}]
    r = chat("Which of the two shapes is on the left? Answer with the shape name only.", history=hist)
    check("followup", r, "circle" in r.get("text", "").lower())

    if a.speed:
        for px in (448, 896, 1344):
            ims = [noise_photo(px, px, 100 + px + i) for i in range(2)]
            rs = [chat([img_part(im), {"type": "text", "text": "Describe this image."}], max_tokens=1) for im in ims]
            print(f"speed TTFT {px}px ({rs[-1]['usage'].get('prompt_tokens')} prompt tokens): "
                  f"{min(x['s'] for x in rs) * 1000:.0f} ms (fresh image, max_tokens 1)", flush=True)
        r = chat([img_part(noise_photo(896, 896, 7)), {"type": "text", "text": "Describe this image in detail."}],
                 max_tokens=400, ignore_eos=True)
        r2 = chat([img_part(noise_photo(896, 896, 7)), {"type": "text", "text": "Describe this image in detail."}],
                  max_tokens=1)
        n = r["usage"]["completion_tokens"]
        print(f"speed decode with an 896px image: {n} tokens in {r['s']:.1f}s -> {n / max(r['s'] - r2['s'], 1e-3):.1f} tok/s "
              f"(minus the cached-prompt TTFT {r2['s'] * 1000:.0f} ms)", flush=True)
        # agent-style: each turn adds one 896px image to the conversation (earlier images re-sent every turn)
        hist, seed = [], int(time.time())
        for turn in range(5):
            content = [img_part(noise_photo(896, 896, seed + turn)), {"type": "text", "text": f"Image {turn + 1}: name its background colour."}]
            r = chat(content, max_tokens=1, history=hist)
            print(f"speed agent turn {turn + 1}: {r['usage'].get('prompt_tokens')} prompt tokens, cached {r.get('cached')}, "
                  f"TTFT {r['s'] * 1000:.0f} ms", flush=True)
            hist += [{"role": "user", "content": content}, {"role": "assistant", "content": "Noted."}]
        for N in (1, 8):
            ims = [noise_photo(896, 896, 1000 + N * 10 + i) for i in range(N)]
            t0 = time.time()
            with cf.ThreadPoolExecutor(N) as ex:
                rs = list(ex.map(lambda im: chat([img_part(im), {"type": "text", "text": "Describe this image in detail."}],
                                                 max_tokens=300, ignore_eos=True), ims))
            tot = sum(x["usage"]["completion_tokens"] for x in rs)
            print(f"speed N={N} fresh 896px images: {tot / (time.time() - t0):.1f} tok/s aggregate e2e, "
                  f"mean latency {sum(x['s'] for x in rs) / N:.1f}s", flush=True)

    if a.out:
        json.dump(results, open(a.out, "w"), indent=1)
    print("ALL OK" if not fails else f"FAILED {fails}")


if __name__ == "__main__":
    main()
