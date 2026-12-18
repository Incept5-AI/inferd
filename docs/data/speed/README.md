# Speed data

Released inferd builds 0.5.1 to 0.7.8, measured by us. See [../README.md](../README.md) for the rules every file
follows.

## agents.csv: many agents at once (one row per run)

| Column | Meaning |
|---|---|
| `row_id`, `source_id` | the row's id; `source_id` ties it to its raw result file in our records |
| `release` | inferd version that ran (see `notes` for builds of an identical source tree) |
| `date` | day of the run (UTC) |
| `platform`, `machine_class` | `mac` or `spark`; the machine by class and memory |
| `model`, `checkpoint` | model, and the public checkpoint with its quantisation |
| `preset` | `exact` (the default) or `fast` |
| `drafter` | speculative drafter: `release default` (what `run.sh` picks), a named drafter (`(opt-in)` if not the default), or `none` |
| `settings` | `run.sh` sizing flags and any documented knob that was set; empty means defaults |
| `harness` | `quick64` ([bench/quick64.py](../../../bench/quick64.py)); `quick64 (same-session comparison run)` (the same harness, run beside another engine); `LazyLocalLLM Finding 82 method` (DeepSeek, 0.7.8: their published prompts and settings at 1 / 4 / 8 users); `engine bench` and `served single request` (NemoChonk power rows with `NC_HEAT`, see `settings`); `agent-test sweep` (DGX Spark: one server per machine and preset, agent counts extended level to level through the prefix cache); `conc-followup` ([bench/studio/conc.py](../../../bench/studio/conc.py) `--mode followup`) |
| `context_tokens` | each agent's context (nominal: 4k = 4,096) |
| `agents`, `rounds`, `output_tokens` | agents taking a turn at once, rounds, tokens per reply |
| `agg_tps` | total generated tokens per second: `quick64` and the sweep, the mean of the rounds; `conc-followup`, the aggregate of one turn |
| `agg_tps_r1..r3` | the same per round (round 1 has no cached text to draft from yet) |
| `ttft_median_s`, `ttft_max_s` | first-token time over the agents, round 3 unless `notes` says otherwise |
| `answers_correct`, `answers_total` | checked answers over all rounds (`conc-followup` checks none) |
| `errors` | requests that failed |
| `wall_w`, `tok_per_j` | whole-machine wall power from a smart plug, and generated tokens per joule, where logged |
| `notes` | anything that qualifies the row |

## single_stream.csv: one stream (one row per prompt length and text type)

`harness` is [ctxbench](../../../backends/metal/gate/ctxbench.py) (or `LazyLocalLLM Finding 82 method`, whose `text` column describes the prompt): a fresh server, one stream, `text` = `prose` or
`code`, a prompt of `context_tokens` that nothing has cached, 512 tokens out. `prefill_tps` = prompt tokens over time to
first token; `decode_tps` = generated tokens per second after the first; both the median over `runs` repetitions.
`wall_w` is the cell's mean wall power where logged.

## long_context.csv: needles in a long shared history (0.7.5)

One server, one shared history of `prompt_tokens` (real text, salted so no cache can answer it) with `niah_n` hidden
facts, then `users` users each ask about it and follow up for `rounds` rounds. `niah_pass` = facts recalled exactly.
`cold_prefill_tps` and `cold_ttft_s` are for the first, uncached prompt; `followup_ttft_median_s` for the turns after
it; `agg_tps_round1/2` the users' total tok/s per round; `kv_gib` the KV pool the server was started with.

## capacity.csv: how many sessions fit (0.8.0 line)

One row per tested size. `method` is `real start` (a server was started at that size and served a request) or
`computed fit` (the KV and state sizes the engine reports, set against the machine's GPU memory budget, without a
start). `sessions` x `context_tokens` is the size tested; `fits` is the outcome; `kv_gib`, `allocated_gib` and
`gpu_budget_gib` are the engine's own figures where recorded.

## Rows from development builds and previews

Rows labelled `0.8.0 line (development build <commit>)` were measured on a build of the 0.8.0 line while that model's
support was being written; `notes` say what differs. Rows whose `notes` start with `preview, still in testing`
(NemoChonk-Flash 422B) are early figures. For NemoChonk models, "thinking off" is inferd's empty-THINK mode: the
request's thinking switch rendered as effort low with an empty `[THINK][/THINK]` block pre-filled (our mode, not one
the model's authors define).
