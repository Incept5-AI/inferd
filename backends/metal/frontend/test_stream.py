# Streaming text plumbing in serve.py (Codex review 2026-11-02, S08): the incremental detokenizer and the terminal
# flush of the reasoning split. stdlib unittest; the Detok tests need a Qwen tokenizer (TOKENIZER=<dir>, default: the
# first Qwen3.5/3.8 snapshot in the Hugging Face cache) and are skipped without one.
#   python3 frontend/test_stream.py
import ast, glob, os, random, time, unittest

_SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "serve.py")
_tree = ast.parse(open(_SRC).read())
_top = {n.name: n for n in _tree.body if isinstance(n, (ast.FunctionDef, ast.ClassDef, ast.AsyncFunctionDef))}
_split = next(n for n in _top["complete"].body if isinstance(n, ast.FunctionDef) and n.name == "split")
ns = {"THINK_END": "</think>"}
exec(compile(ast.Module(body=[_top["_held"], _top["ThinkScan"], _top["split_think"], _split, _top["drain_split"], _top["Detok"]],
                        type_ignores=[]), _SRC, "exec"), ns)
split, drain_split, Detok, split_think = ns["split"], ns["drain_split"], ns["Detok"], ns["split_think"]


def stream_split(text, widths):
    """Feed text in slices of the given widths (cycled), flush; -> (reasoning, content)."""
    st, rs, cs, i, k = {"reasoning": True, "buf": ""}, [], [], 0, 0
    while i < len(text):
        j = i + widths[k % len(widths)]
        r, c = split(st, text[i:j])
        rs.append(r or ""), cs.append(c or "")
        i, k = j, k + 1
    r, c = drain_split(split, st, "")
    rs.append(r or ""), cs.append(c or "")
    return "".join(rs), "".join(cs)


def _tokenizer():
    d = os.environ.get("TOKENIZER") or next(iter(sorted(
        os.path.dirname(p) for p in glob.glob(os.path.expanduser("~/.cache/huggingface/hub/models--*Qwen3.[58]*/snapshots/*/tokenizer.json")))), None)
    if not d:
        return None
    try:
        from transformers import AutoTokenizer
        return AutoTokenizer.from_pretrained(d)
    except Exception:
        return None


TOK = _tokenizer()


class Split(unittest.TestCase):
    def test_review_case_flushed(self):  # 'abcdefghij' as the final reasoning chunk: all of it reaches the client
        st = {"reasoning": True, "buf": ""}
        r1, _ = split(st, "abcdefghij")
        r2, c2 = drain_split(split, st, "")
        self.assertEqual(r1 + (r2 or ""), "abcdefghij")
        self.assertEqual((st["buf"], c2), ("", None))

    def test_partial_think_end_at_terminal(self):
        st = {"reasoning": True, "buf": ""}
        r1, _ = split(st, "thought </thi")
        r2, _ = drain_split(split, st, "")
        self.assertEqual(r1 + r2, "thought </thi")

    def test_after_reasoning_nothing_held(self):
        st = {"reasoning": True, "buf": ""}
        r, c = split(st, "x</think>\n\nanswer")
        self.assertEqual((r, c), ("x", "answer"))
        self.assertEqual(drain_split(split, st, "tail"), (None, "tail"))

    def test_streamed_equals_whole(self):
        rnd = random.Random(1)
        for _ in range(200):
            text = "".join(rnd.choice("ab</think>\n") for _ in range(rnd.randint(0, 40)))
            st, rs, cs, i = {"reasoning": True, "buf": ""}, [], [], 0
            while i < len(text):
                j = i + rnd.randint(1, 5)
                r, c = split(st, text[i:j])
                rs.append(r or ""), cs.append(c or "")
                i = j
            r, c = drain_split(split, st, "")
            rs.append(r or ""), cs.append(c or "")
            if "</think>" in text:
                want_r, want_c = text.split("</think>", 1)
                want_c = want_c.lstrip("\n")
            else:
                want_r, want_c = text, ""
            self.assertEqual("".join(rs), want_r, text)
            # content after </think>: the stream strips leading newlines of the first content piece only
            self.assertEqual("".join(cs).lstrip("\n"), want_c, text)


class QuotedThinkEnd(unittest.TestCase):
    """Issue #15: a </think> quoted as code inside the reasoning is reasoning text; only the real one switches."""
    ISSUE = "Consider the example `<think>\\n\\n</think>\\n\\n`. Still preparing.</think>\n\nFinal answer."

    def check(self, text, want_r, want_c):
        for w in ([1], [2], [5], [11], [128], [3, 1, 7], [len(text) or 1]):
            self.assertEqual(stream_split(text, w), (want_r, want_c), (text, w))
        whole = split_think(text, "</think>")  # the non-streaming path
        got = (text, "") if whole is None else (whole[0], whole[1].lstrip("\n"))
        self.assertEqual(got, (want_r, want_c), text)

    def test_issue_example(self):
        self.check(self.ISSUE, self.ISSUE.split(". Still")[0] + ". Still preparing.", "Final answer.")

    def test_control_single_close(self):
        self.check("Plain reasoning.\n</think>\n\nFinal answer.", "Plain reasoning.\n", "Final answer.")

    def test_double_backtick_span(self):
        r = "A span `` `</think>` `` here.\n"
        self.check(r + "</think>\n\nOK", r, "OK")

    def test_fenced_block_not_tracked(self):  # the rule is line-bounded: a marker in a fenced block ends reasoning
        r = "Template:\n```\n<think>\n\n"
        self.check(r + "</think>\n\n```\nDone.", r, "```\nDone.")

    def test_fence_closed_in_paragraph_is_quoted(self):  # ``` ... ``` with no blank line between: a span like any other
        r = "Template:\n```\n</think>\n```\ndone\n"
        self.check(r + "</think>\n\nOK", r, "OK")

    def test_unclosed_fence_never_swallows(self):  # main's concern: a stray ``` must not hide the real marker
        r = "Look:\n```\nsome code\n"
        self.check(r + "</think>\n\nAnswer", r, "Answer")

    def test_stray_backtick_on_earlier_line(self):  # an unmatched ` never spans lines, so the real close still counts
        r = "Press the ` key, then think.\n"
        self.check(r + "</think>\n\nOK", r, "OK")

    def test_stray_backtick_same_line_is_real(self):  # the span never closes on its line: the marker was the real one
        self.check("Press ` then</think>\n\nAnswer", "Press ` then", "Answer")
        self.check("Press ` then</think>Answer, no newline", "Press ` then", "Answer, no newline")
        self.check("Press ` then</think>", "Press ` then", "")

    def test_span_closing_later_on_the_line_is_quoted(self):
        r = "A `` x</think>y ` z `` b.\n"
        self.check(r + "</think>\n\nOK", r, "OK")

    def test_served_quote_after_newline(self):  # Qwen3.8-27B on 30 Nov wrote "`\n</think>`": a span may cross one line end
        r = "Need understand Qwen chat template literal string `\n</think>` mark in a template.\n"
        self.check(r + "</think>\n\nIt ends the reasoning.", r, "It ends the reasoning.")

    def test_served_glm_fenced_template(self):  # GLM-5.3-Flash on 30 Nov quoted a template in a fence (no blank line)
        r = ("In the chat template, the thinking block is wrapped like:\n\n```\n<|im_start|>assistant\n"
             "...thinking content...</think>\n...final answer...<|im_end|>\n```\n\nSo `</think>` is a special token that "
             "separates the reasoning.\n")
        self.check(r + "</think>\n\nIt marks the end of the reasoning.", r, "It marks the end of the reasoning.")

    def test_lookahead_is_bounded(self):  # GLM / DeepSeek: no blank line after the real marker; 400 characters decide
        r = "A stray ` here.\n"
        ans = "The answer runs on " + "and on " * 80 + "with `code` later."
        self.check(r + "</think>" + ans, r, ans)
        quoted = "Quote `\n</think>" + "x" * 300 + "` ok.\n"  # a span closing within the window is still a quote
        self.check(quoted + "</think>\n\nA", quoted, "A")

    def test_served_glm_unmatched_double_backtick(self):  # GLM-5.3-Flash, 30 Nov: "``" never closes, "`</think>`" does
        r = ("the template ends the prompt with `` to open the thinking block, and the model generates `</think>` when "
             "done thinking.\n")
        self.check(r + "</think>\n\nAnswer", r, "Answer")

    def test_blank_line_ends_a_span(self):  # never across a paragraph break
        r = "Odd ` tick\n\nmore\n"
        self.check(r + "</think>\n\nAnswer", r, "Answer")

    def test_unclosed_backtick_window_is_one_line(self):  # a stray ` delays until the blank line after it, never swallows
        for pad in (0, 1, 50, 5000):
            r = "Odd ` tick\n" + "more reasoning\n" * pad
            self.check(r + "</think>\n\nAnswer", r, "Answer")

    def test_pending_marker_streams_after_line(self):  # held only until its line decides it
        st = {"reasoning": True, "buf": ""}
        r1, _ = split(st, "see `</think>")
        r2, _ = split(st, "` ok\nmore")
        self.assertEqual((r1, (r2 or "")), ("see `", "</think>` ok\nmore"))

    def test_no_close_all_reasoning(self):
        t = "Quoted `</think>` only, cut off"
        self.check(t, t, "")

    def test_content_newlines_as_own_token(self):  # "</think>" then "\n\n" as separate pieces: none of it is content
        st = {"reasoning": True, "buf": ""}
        out = [split(st, p) for p in ("why", "\n", "</think>", "\n\n", "Answer")]
        self.assertEqual("".join(c or "" for _, c in out), "Answer")

    def test_streamed_equals_whole_with_code(self):
        rnd = random.Random(15)
        for _ in range(500):
            text = "".join(rnd.choice(["a", "`", "``", "```", "~~~", "\n", " ", "</think>", "</th", "ink>"])
                           for _ in range(rnd.randint(0, 30)))
            whole = split_think(text, "</think>")
            want = (text, "") if whole is None else (whole[0], whole[1].lstrip("\n"))
            widths = [rnd.randint(1, 6) for _ in range(5)]
            self.assertEqual(stream_split(text, widths), want, (text, widths))

    def test_nonstream_path_uses_scanner(self):  # complete() must not split on the first substring any more
        src = ast.unparse(_top["complete"])
        self.assertNotIn(".split(THINK_END", src)


@unittest.skipIf(TOK is None, "no Qwen tokenizer found (set TOKENIZER=<dir>)")
class Detokenizer(unittest.TestCase):
    def setUp(self):
        ns["tok"] = TOK

    def stream(self, ids):
        d = Detok()
        return "".join(d.add(t) for t in ids) + d.flush()

    def test_matches_full_decode(self):
        rnd = random.Random(7)
        texts = ["Hello, world! Ünïcödé — 日本語のテキスト 🚀🎉 emoji\n\tcode: `x = [1, 2]`",
                 "<think>\nreasoning…</think>\n\n¿Qué? Ελληνικά, עברית, हिन्दी, 한국어 " * 3]
        for t in texts:
            ids = TOK.encode(t, add_special_tokens=False)
            self.assertEqual(self.stream(ids), TOK.decode(ids, skip_special_tokens=False))
        vocab = len(TOK)
        for _ in range(100):  # random ids, including byte tokens that split UTF-8 sequences
            ids = [rnd.randrange(vocab) for _ in range(rnd.randint(1, 60))]
            self.assertEqual(self.stream(ids), TOK.decode(ids, skip_special_tokens=False))

    def test_holds_partial_utf8_until_complete(self):
        ids = TOK.encode("🚀", add_special_tokens=False)
        if len(ids) < 2:
            self.skipTest("emoji is one token in this vocabulary")
        d = Detok()
        self.assertEqual(d.add(ids[0]), "")
        self.assertEqual("".join(d.add(t) for t in ids[1:]), "🚀")

    def test_linear_time(self):
        ids = TOK.encode("The quick brown fox jumps over the lazy dog. " * 400, add_special_tokens=False)

        def cost(n):
            d, t0 = Detok(), time.perf_counter()
            for t in ids[:n]:
                d.add(t)
            return time.perf_counter() - t0

        small, big = cost(len(ids) // 4), cost(len(ids))
        self.assertLess(big / small, 8, f"{small:.3f}s for n/4, {big:.3f}s for n: not linear")  # quadratic: ~16


_ka = {"asyncio": __import__("asyncio")}
exec(compile(ast.Module(body=[_top["with_keepalive"]], type_ignores=[]), _SRC, "exec"), _ka)


class KeepAlive(unittest.TestCase):  # issue #12: silence between events becomes SSE comment lines, events unchanged
    def run_gen(self, delays, every):
        asyncio = _ka["asyncio"]

        async def slow():
            for k, d in enumerate(delays):
                await asyncio.sleep(d)
                yield k

        async def main():
            return [x async for x in _ka["with_keepalive"](slow(), every)]
        return asyncio.run(main())

    def test_items_and_pings(self):
        out = self.run_gen([0, 0.35, 0], 0.1)
        self.assertEqual([x for x in out if x is not None], [0, 1, 2])
        self.assertGreaterEqual(out.count(None), 2)
        self.assertEqual(out.index(1) > out.index(0) + 1, True)

    def test_off(self):
        self.assertEqual(self.run_gen([0, 0.05], 0), [0, 1])

    def test_close_cancels_producer(self):
        asyncio, state = _ka["asyncio"], {}

        async def forever():
            try:
                yield 1
                await asyncio.sleep(3600)
                yield 2
            finally:
                state["closed"] = True

        async def main():
            g = _ka["with_keepalive"](forever(), 0.05)
            self.assertEqual(await g.__anext__(), 1)
            self.assertIsNone(await g.__anext__())
            await g.aclose()
            await asyncio.sleep(0.01)
        asyncio.run(main())
        self.assertTrue(state.get("closed"))


if __name__ == "__main__":
    unittest.main(verbosity=2)
