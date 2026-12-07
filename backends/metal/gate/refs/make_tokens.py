"""make_tokens.py MODEL_DIR OUT_TOKENS.txt [T=2560]

The quality-baseline token set (2026-11-20): 12 sequences of T tokens, three per domain, from public texts only.
  prose: Hamlet (Project Gutenberg, public domain), two wikitext-2 test articles (CC BY-SA)
  code:  CPython stdlib argparse.py and asyncio/base_events.py (PSF), MLX's C++ ops.h (MIT)
  math:  GSM8K test (MIT) worked answers, MATH intermediate algebra and number theory test solutions (MIT)
  chat:  UltraChat-200k test_sft conversations (MIT) rendered through the model's own chat template (thinking off)
Writes ref_logits.py's format ("B T" then B lines of ids) plus OUT.json (domain, source, sha256 of the ids).
"""
import hashlib, json, os, sys, sysconfig
import pyarrow.ipc as ipc
import pyarrow.parquet as pq
from transformers import AutoTokenizer

D = os.environ.get("QB_TEXTS", "qbase-data")  # the DEST of fetch_texts.sh
model, out = sys.argv[1], sys.argv[2]
T = int(sys.argv[3]) if len(sys.argv) > 3 else 2560
tok = AutoTokenizer.from_pretrained(model)
STD = sysconfig.get_paths()["stdlib"]
MLXINC = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(ipc.__file__))), "mlx", "include", "mlx")


def take(text, skip_chars=0):
    ids = tok.encode(text[skip_chars:], add_special_tokens=False)
    assert len(ids) >= T, (len(ids), T)
    return ids[:T]


def wikitext(start_article):
    with open(f"{D}/wikitext-test.arrow", "rb") as f:
        try:
            tab = ipc.open_stream(f).read_all()
        except Exception:
            f.seek(0)
            tab = ipc.open_file(f).read_all()
    lines = tab.column("text").to_pylist()
    # articles start with " = Title = " lines; start at the n-th article
    heads = [i for i, l in enumerate(lines) if l.startswith(" = ") and not l.startswith(" = = ")]
    return "".join(lines[heads[start_article]:])


def hamlet():
    t = open(f"{D}/hamlet_gutenberg.txt", encoding="utf-8").read()
    i = t.find("ACT I")
    return t[i if i >= 0 else 0:]


def gsm8k():
    df = pq.read_table(f"{D}/gsm8k_test.parquet").to_pandas()
    return "\n\n".join(f"Question: {q}\nAnswer: {a}" for q, a in zip(df.question, df.answer))


def math(name):
    df = pq.read_table(f"{D}/{name}").to_pandas()
    return "\n\n".join(f"Problem: {p}\nSolution: {s}" for p, s in zip(df.problem, df.solution))


def chat(nth):
    df = pq.read_table(f"{D}/ultrachat_test_sft.parquet", columns=["messages"]).to_pandas()
    found = 0
    for msgs in df.messages:
        msgs = [{"role": m["role"], "content": m["content"]} for m in msgs]
        ids = tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False)
        if hasattr(ids, "input_ids"):
            ids = ids["input_ids"]
        if len(ids) >= T:
            if found == nth:
                return list(ids[:T])
            found += 1
    raise SystemExit("not enough long chats")


seqs = [
    ("prose", "hamlet", take(hamlet())),
    ("prose", "wikitext-2 test, article 0", take(wikitext(0))),
    ("prose", "wikitext-2 test, article 20", take(wikitext(20))),
    ("code", "cpython argparse.py", take(open(f"{STD}/argparse.py").read(), 4000)),
    ("code", "cpython asyncio/base_events.py", take(open(f"{STD}/asyncio/base_events.py").read(), 2000)),
    ("code", "mlx ops.h", take(open(f"{MLXINC}/ops.h").read())),
    ("math", "gsm8k test", take(gsm8k())),
    ("math", "MATH intermediate_algebra test", take(math("math_intalg_test.parquet"))),
    ("math", "MATH number_theory test", take(math("math_numtheory_test.parquet"))),
    ("chat", "ultrachat test_sft long #0", chat(0)),
    ("chat", "ultrachat test_sft long #1", chat(1)),
    ("chat", "ultrachat test_sft long #2", chat(2)),
]
with open(out, "w") as f:
    f.write(f"{len(seqs)} {T}\n")
    for _, _, ids in seqs:
        assert len(ids) == T
        f.write(" ".join(map(str, ids)) + "\n")
meta = [{"seq": i, "domain": d, "source": s, "sha256": hashlib.sha256(" ".join(map(str, ids)).encode()).hexdigest()[:16],
         "head": tok.decode(ids[:24])} for i, (d, s, ids) in enumerate(seqs)]
json.dump({"T": T, "model": model, "seqs": meta}, open(out + ".json", "w"), indent=1)
for m in meta:
    print(m["seq"], m["domain"], m["source"], repr(m["head"][:60]))
