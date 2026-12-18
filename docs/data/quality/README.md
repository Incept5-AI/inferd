# Quality data

Task scores of released inferd builds, measured by us. See [../README.md](../README.md) for the rules every file
follows.

## The tests

- **HLE-lite** (`hle-lite-173`): 173 multiple-choice items from HLE-Verified (an audited version of Humanity's Last
  Exam), harness [incept5-ai/hle-lite](https://github.com/incept5-ai/hle-lite). Chance is about 15-20%. It does not
  repeat exactly under concurrency, even with a fixed seed: **gaps under about 4 points between two arms are noise**.
- **120-test** (`test-120`) and **48-test** (`test-48`): coding tasks from languages-benchmark (v2 and v1). A task
  scores 1 on the first attempt, 0.5 after one round of feedback, else 0.
- **130-problem set** (`bench130`): 40 MATH-500, 40 HumanEval and 50 MMLU-Pro items with their official graders and
  our own prompts.

## totals.csv: one row per arm (one complete run)

| Column | Meaning |
|---|---|
| `arm_id`, `source_id` | the arm's id (also the key of `items.csv`); `source_id` ties it to its raw result file |
| `release`, `date`, `platform`, `machine_class`, `model`, `checkpoint`, `preset`, `drafter` | as in the speed data |
| `thinking_effort` | `off`, `low`, `medium`, `high`, `xhigh` or `max` |
| `benchmark`, `harness` | the test and the harness version |
| `max_tokens` | reply budget per item; an item that reaches it is **capped** and scored as wrong |
| `context_limit`, `concurrency`, `seed` | server context, items in flight, sampling seed where set |
| `score`, `total`, `asked` | score out of `total`; `asked` = items asked (every row here asked them all) |
| `capped`, `looped`, `unparsed`, `errors` | items that hit `max_tokens`, that looped, whose answer could not be parsed, and request errors |
| `complete` | `true` on every row: incomplete runs are not published |
| `settings`, `notes` | non-default settings and qualifications |

A score with request errors would have a short denominator and is not listed. Capped items stay in the denominator.

## items.csv: per-item results

`arm_id`, `item_id`, `correct` (HLE-lite and bench130: 1 or 0; the 120 / 48-tests: 1, 0.5 or 0), `capped` (1 if the
item hit the reply budget). For HLE-lite only the item id and whether it was right are published, never the question,
options, answer key or the model's reply: HLE's authors ask that the questions stay out of training data.

## vision.csv: image checks

One row per check: `test` names it (a solid-colour image the model must name, several images in one request, many
image requests at once, a restart, or a parity check of the vision tower's output against an independent reference
implementation), `passed` / `total` where the check has a pass count, `reference` what the answer or output is
compared with, `notes` the detail (cosine and maximum difference for parity checks).

## functional.csv: functional checks

One row per check run on a server started at defaults: the function suite (`func_suite.py`: model list, chat, system
messages, tools, structured output, streaming, images), byte-identity of replies across runs or builds, and served-text
equality against a reference build. `passed` / `total` counts the checks or runs.

## NemoChonk-Nano on the 120-test

Arm `QN01` (0.8.0 line) ran with thinking off, which for NemoChonk is inferd's empty-THINK mode (see the speed README).
It ran across three development builds of the line, all in the exact preset (the first two byte-identical; the third
reorders kernels within the exact class); `notes` say which tests ran on which build. Its capped items were re-run at
larger budgets (64k, then 128k) and the row is the final score, with the 32k first pass in `notes`; the low and max effort
arms were not complete and are not published.
