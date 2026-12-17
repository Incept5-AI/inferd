# Benchmarks

inferd is built for many agents with long contexts on one machine. This page covers the released builds from 0.5.1 to
0.7.8, measured between 29 November and 16 December 2026: it leads with the latest release, then gives a few cells per
earlier release, long contexts, output quality and fidelity, and a short overview of the other engines we measured.
Every figure here is a row in the CSV files under [data/](data/), which hold every run we kept from those releases
(about 800 agent runs, 190 single-stream cells, 150 quality arms with per-item results, 90 KL measurements). The
0.5.0 page (measured 30 October to 29 November) and everything older are in [RESULTS.md](RESULTS.md).

## How we measure

- **Agents at once (`quick64.py`):** N agents each prime their own context (4k, 8k or 16k tokens), then every agent
  takes a turn at the same moment, for three rounds of 512 tokens. Every answer is checked. The score is total
  generated tokens per second, the mean of the three rounds. Round 1 is always lower, because nothing is cached yet to
  draft from. Wall power, where logged, is the whole machine at the wall plug.
- **Agent-test sweep (DGX Spark, 0.6.x and 0.7.1):** the same three rounds and answer checks as `quick64.py`, but one
  server per machine for a whole ladder of agent counts, each level extending the previous one through the prefix cache.
- **Follow-up turns (`conc.py --mode followup`):** N agents each hold a conversation and send their next turn at once;
  aggregate tok/s. Used for the 0.5.1 Studio and 0.6.0 Spark rows.
- **Single stream (`backends/metal/gate/ctxbench.py`):** one stream, cold prefill and decode, prose and code, with
  prompts that no earlier request has cached.
- **Long context (needles):** one shared history of 128k to 1M tokens with hidden facts, then N users ask about it and
  follow up; exact-match scoring.
- **Quality:** HLE-lite (173 multiple-choice items from HLE-Verified, [incept5-ai/hle-lite](https://github.com/incept5-ai/hle-lite)),
  the 120-test and 48-test (languages-benchmark), and a 130-problem set (40 MATH-500, 40 HumanEval, 50 MMLU-Pro items).
- **Fidelity:** KL divergence of inferd's next-token distribution against a reference, over thousands of positions.
- **Run discipline:** one fresh server per run unless a row says otherwise, and the run count beside every figure.
  Apple Silicon runs vary by several percent; compare cells from the same session.
- **Presets:** `exact` is the default and is shown first; `fast` (approximations that pass the KL gate) sits beside it
  ([PRESETS.md](PRESETS.md)). No `legacy` figures.
- **Harness code:** [bench/](../bench/) (`quick64.py`, `studio/conc.py`, `sse_client.py`) and
  [backends/metal/gate/ctxbench.py](../backends/metal/gate/ctxbench.py).

**Source classes.** Every competitor number carries one:
- **A**: measured by us, same machine, harness, checkpoint and session as the inferd number. Unmarked cells are class A.
- **(B)**: measured by us, but the session, client, build date or checkpoint differs; the text says what.
- **C**: published by the competitor or a third party. Class C numbers appear only where marked as such in
  [section 7](#7-other-engines-overview).

This page and [data/](data/) hold our own measurements of inferd. Other engines get the short overview in section 7;
the detailed same-session tables of earlier releases are kept, unchanged, in [RESULTS.md](RESULTS.md).

## 1. Latest release: 0.7.8 (16 December)

**Qwen4-35B-A3B on one DGX Spark, NVIDIA's NVFP4 checkpoint** (`nvidia/Qwen4-35B-A3B-NVFP4`, MTP drafting by
default), `quick64.py`, 3 rounds x 512 tokens, two fresh-server runs per cell (16 and 17 Dec), aggregate tok/s per run:

| Agents x context | exact | fast | Answers correct (exact / fast, first run) | Tokens per joule (exact / fast, first run) |
|---|---:|---:|---|---|
| 1 x 4k | 69.1 / 68.2 / 71.6 (3 runs) | 92.5 / 95.3 / 94.2 (3 runs) | 3/3 / 3/3 | 0.66 / 0.90 |
| 4 x 4k | 185.0 / 184.7 | 235.4 / 228.3 | 9/12 / 12/12 | 1.66 / 2.08 |
| 16 x 4k | 426.4 / 425.6 | 507.3 / 527.6 | 47/48 / 45/48 | 3.55 / 4.27 |
| 64 x 4k | 777.7 / 771.2 | 1,033.1 / 1,062.4 | 179/192 / 183/192 | 6.14 / 7.95 |
| 64 x 16k | – | 956.2 / 991.3 | – / 186/192 | – / 7.28 |

A missed answer counts as a failure; there were 0 request errors in every run. RadixArk's NVFP4
checkpoint, Qwen's FP8 checkpoint and runs without a drafter are in [data/speed/agents.csv](data/speed/agents.csv).
The Spark binary was built from a release-candidate commit whose source tree is identical to the v0.7.8 tag.

**Qwen4-35B-A3B on Mac minis** (Unsloth GGUF, default drafter), `quick64.py`, two fresh-server runs per cell, 16 Dec:

| Machine, checkpoint | Agents x context | exact | fast |
|---|---|---:|---:|
| Mac mini M5 Pro 64 GB, UD-Q4_K_M | 1 x 4k | 160.6 / 145.3 | 155.5 / 139.4 |
| | 4 x 4k | 266.7 / 261.0 | 261.2 / 266.0 |
| | 16 x 4k | 444.5 / 449.4 | 454.1 / 458.6 |
| | 64 x 4k | 477.5 / 481.7 | 544.8 / 550.4 |
| | 16 x 16k | 430.1 / 425.5 | 452.1 / 441.6 |
| | 64 x 16k | 74.6 / 75.1ˣ | 501.8 / 496.8 |
| Mac mini M6 32 GB, UD-IQ4_XS | 1 x 4k | 88.9 / 91.6 | 83.6 / 90.4 |
| | 4 x 4k | 144.8 / 143.5 | 149.2 / 143.0 |

Every answer correct in every run above, 0 errors. Wall power on the M5 Pro: 70-79 W, 6.4-7.4 tokens per joule at
64 x 4k; on the M6, 35-40 W.
ˣ Every answer correct, but the round-3 median first token was 125 s and 172 s (fast: about 2 s), which suggests
that in `exact` the 64 contexts of 16k did not all decode at once on a 64 GB Mac.

**Single stream on the same minis** (`ctxbench`, 512 tokens, median of 2 reps per server, 2 servers, exact; data has fast):
M5 Pro UD-Q4_K_M, code 90.0 / 89.6 tok/s decode at 4k and 89.5 / 89.1 at 16k, prose 63.6 / 60.9 at 4k; prefill
2,498.3 / 2,496.5 tok/s (code, 4k). M6 UD-IQ4_XS, code 57.6 / 57.2 at 4k, prose 39.9 / 38.8 at 4k; prefill 1,029-1,091
tok/s at 4k and 16k.

**Images** work at default settings on the Mac and the DGX Spark in every release from 0.6.3 on (a release
requirement, checked on every release).

## 2. Earlier releases (0.5.1 to 0.7.7)

A few cells per release; the full set is in [data/speed/](data/speed/). Each cell names the machine, model, checkpoint,
preset, harness and run count; `quick64` cells are 3 rounds x 512 tokens with every answer checked.

| Release | Machine | Model, checkpoint, drafter | Harness, cell | exact | fast | Runs |
|---|---|---|---|---:|---:|---|
| 0.7.7 | DGX Spark | Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8, no drafter | quick64, 16 x 16k | 196.1 | – | 1 |
| 0.7.6 | Mac Studio M5 Ultra 512 GB | DeepSeek V4.1 Flash 1214, mlx-community oQ4e-mtp, no drafter | quick64, 64 x 16k | 175.9 / 175.5 / 176.4 | 182.0 / 180.8 | 3 / 2 |
| 0.7.6 | Mac Studio M5 Ultra 512 GB | the same | quick64, 1 x 16k | 45.9 / 45.8 / 45.9 | – | 3 |
| 0.7.6 | Mac mini M5 Pro 64 GB | Qwen4-35B-A3B, UD-Q4_K_M, default drafter | quick64, 16 x 4k | 467.8 / 473.2 | 454.6 / 460.3 | 2 |
| 0.7.5 | Mac Studio M5 Ultra 256 GB | Qwen4-35B-A3B, UD-Q4_K_M, Inco AI DFlash2 (opt-in) | quick64, 64 x 8k | 2,218.3 / 2,195.2 / 2,217.0 | – | 3 |
| 0.7.2 | Mac Studio M5 Ultra 512 GB | Qwen4-35B-A3B, UD-IQ4_XS, default drafter | quick64, 64 x 8k | 1,426.8 / 1,426.4 | – | 2 |
| 0.7.1 | DGX Spark | Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8, MTP | agent-test sweep, 200 x 4k | – | 1,309.0 (11.1 tokens per joule) | 1 |
| 0.6.4 | DGX Spark | Qwen4-35B-A3B, RadixArk NVFP4, MTP | agent-test sweep, 128 x 4k / 256 x 4k | 1,099.4 / 1,105.0 (128) | 1,546.7 / 1,595.4 (256) | 2 (one per Spark) |
| 0.6.3 | Mac Studio M5 Ultra 512 GB | Qwen4-35B-A3B, UD-IQ4_XS, no drafter | quick64, 512 x 8k | 2,393.8 / 2,390.5 | 2,926.4 / 2,850.3 | 2 |
| 0.6.3 | Mac Studio M5 Ultra 256 GB | the same | quick64, 384 x 4k | – | 3,287.6 (11.4 tokens per joule) | 1 |
| 0.6.0 | DGX Spark | Qwen4-35B-A3B, RadixArk NVFP4, MTP | conc.py follow-ups, 64 x 4k | – | 982 | 1 |
| 0.5.6 | Mac mini M5 Pro 64 GB | Inkling 2 Mini, native checkpoint, no drafter | quick64, 64 x 4k | 248.9 / 245.3 / 245.9 (3.05-3.11 tokens per joule) | – | 3 |
| 0.5.5 | Mac Studio M5 Ultra 256 GB | Qwen3.8-Flash-Next, Jundot oQ4e-mtp, MTP | quick64, 64 x 16k / 160 x 16k | 1,499.3 / 1,526.5 (64) | 1,759.4 / 1,813.9 (160) | 2 |
| 0.5.5 | Mac Studio M5 Ultra 512 GB | the same | quick64, 320 x 16k | – | 1,860.7 / 1,870.2 | 2 |
| 0.5.5 | Mac Studio M5 Ultra 256 GB | Qwen3.6-35B-A3B, mlx-community 4-bit, DFlash2 | quick64, 64 x 16k | 1,443.3 / 1,528.2 | 1,515.0 / 1,546.6 | 2 |
| 0.5.1 | Mac Studio M5 Ultra 256 GB | Qwen3.8-27B, mlx-community 4-bit, DFlash2 | quick64, 64 x 16k | 780.8 | – | 1 |
| 0.5.1 | Mac Studio M5 Ultra 512 GB | Qwen3.8-Flash-Next, Jundot oQ4e-mtp, MTP | quick64, 384 x 16k | – | 1,916.6 | 1 |

Every listed run answered every question correctly with 0 errors, except: 0.7.2 64 x 8k (191/192 in one run),
0.6.4 256 x 4k fast (760 and 763 of 768), 0.6.3 512 x 8k (1,535 of 1,536 in each exact run), 0.5.6 Inkling (182-187
of 192; Inkling sometimes declines the answer-line format, which counts as a miss) and the conc.py rows, which do not
check answers. The 0.6.x and 0.7.1 Spark sweeps ran one server across the agent ladder rather than a fresh server per
cell. The 0.5.x Studio runs had `INFERD_DEBUG=adm` set (admission logging only).

## 3. Long context: Qwen4-35B-A3B up to 1M tokens (0.7.5, 12-13 December)

One shared history (real text with 13 hidden facts), N users each asking about it and following up, exact preset,
Unsloth UD-Q4_K_M, one run per cell:

| Machine | History x users | Needles found | Cold prefill (tok/s) | First token, cold |
|---|---|---|---:|---:|
| Mac Studio M5 Ultra 512 GB | 128k x 16 | 13/13 | 6,563.1 | 19.9 s |
| | 256k x 32 | 13/13 | 5,357.2 | 48.7 s |
| | 512k x 4 | 12/13 | 4,109.8 | 127.5 s |
| | 1M x 8 | 10/13 | 2,403.3 | 433.7 s |
| Mac Studio M5 Ultra 256 GB | 128k x 16 | 13/13 | 6,517.9 | 20.0 s |
| | 1M x 8 | 12/13 | 2,491.6 | 418.6 s |
| Mac mini M5 Pro 64 GB | 128k x 16 | 13/13 | 1,552.0 | 83.8 s |

Follow-up first tokens after the cold prompt: 0.4-1.3 s on the Studios. The two Studio rows at 1M differ by seed
(different needle placements). All cells, including the 256k and 512k Studio runs, are in
[data/speed/long_context.csv](data/speed/long_context.csv).

## 4. Quality

Thinking (effort) is stated per row. HLE-lite is 173 multiple-choice items; it does not repeat exactly under
concurrency even with a fixed seed, so **gaps under about 4 points between two arms are noise**. `capped` counts items
that hit the reply budget (scored as wrong). Only complete runs are listed (every item asked, no request errors).

| Release | Machine | Model, checkpoint | Preset, effort | Test (reply budget) | Score | Capped |
|---|---|---|---|---|---:|---:|
| 0.7.8 | DGX Spark | Qwen4-35B-A3B, nvidia/Qwen4-35B-A3B-NVFP4 | exact, low | HLE-lite (64k) | 54 / 173 | 28 |
| 0.7.8 | DGX Spark | Qwen4-35B-A3B, RadixArk/Qwen4-35B-A3B-NVFP4 | exact, low | HLE-lite (64k) | 55 / 173 | 26 |
| 0.7.8 | DGX Spark | Qwen4-35B-A3B, nvidia NVFP4 / RadixArk NVFP4 | exact, low | 120-test (64k) | 38.5 / 39.0 of 120 | 28 / 22 |
| 0.7.6 | Mac Studio M5 Ultra 512 GB | DeepSeek V4.1 Flash 1214, mlx-community oQ4e-mtp | exact, low | HLE-lite (64k) | 101 / 173 | 3 |
| 0.7.3 | Mac Studio M5 Ultra 256 GB | Qwen3.8-27B, mlx-community bf16 | exact, low | HLE-lite (32k) / 120-test (60k) | 63 / 173, 43.5 / 120 | 7 / 6 |
| 0.7.3 | DGX Spark | Qwen3.8-27B, Qwen/Qwen3.8-27B-FP8 / unsloth NVFP4 | exact, low | HLE-lite (32k) | 59 / 61 of 173 | 7 / 7 |
| 0.7.3 | DGX Spark | Qwen3.8-Flash-Next, nvidia FP4-Local | exact, low | 120-test (128k) | 64.0 / 120 | 0 |
| 0.7.3 | Mac Studio M5 Ultra 256 GB | Inkling 2 Mini, native checkpoint | exact, low | 120-test (128k) | 41.0 / 120 | 16 |
| 0.7.2 | Mac Studio M5 Ultra 512 GB | DeepSeek V4.1 Flash 1017, oQ4e-mtp | exact, low | HLE-lite (64k) / 120-test (64k) | 93 / 173, 90.0 / 120 | 9 / 7 |
| 0.7.2 | Mac Studio M5 Ultra 512 GB | the same | exact, max (temperature 1.0, top_k 1024) | 120-test (128k) | 113.5 / 120 | 0 |
| 0.7.1 | Mac Studio M5 Ultra 512 / 256 GB | Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8 | exact, low / high | HLE-lite (64k / 128k) | 65 / 65 of 173 | 16 / 29 |
| 0.7.1 | Mac Studio M5 Ultra 256 GB | Qwen4-35B-A3B, UD-IQ4_XS | exact, low | HLE-lite (64k) / 120-test (64k) | 58 / 173, 42.0 / 120 | 22 / 24 |
| 0.6.0 | DGX Spark | Qwen4-35B-A3B, Qwen/Qwen4-35B-A3B-FP8 | exact, low | 48-test (64k) | 42.0 / 48 | 0 |

The 0.7.8 NVFP4 rows ran with a 64k reply budget; their 128k re-runs are pending. On the 130-problem set (0.7.3 and
0.7.5, 142 arms in [data/quality/totals.csv](data/quality/totals.csv)) every Qwen4-35B-A3B checkpoint and machine
scored 114-125 of 130 across efforts and budgets. Paired comparisons on HLE-lite: Qwen3.8-27B bf16 / FP8 / NVFP4,
Qwen4 FP8 against UD-IQ4_XS, NVIDIA against RadixArk NVFP4 and DeepSeek 1017 against 1214 all differ by less than the
noise (paired exact McNemar p = 0.30-1.0). Per-item results are in [data/quality/items.csv](data/quality/items.csv):
for HLE-lite only item ids and right / wrong, never questions or answers, as the HLE authors ask.

## 5. Fidelity

KL divergence (lower is better) of inferd's output against a reference on the same weights family. Values compare only
within one panel. Full table: [data/fidelity/kl.csv](data/fidelity/kl.csv).

| Release | Machine | Checkpoint | Panel, estimator | Reference | exact | fast |
|---|---|---|---|---|---:|---:|
| 0.7.8 | DGX Spark | nvidia/Qwen4-35B-A3B-NVFP4 | 8,188 positions, top-64 KL + tail (a lower bound) | Qwen4-35B-A3B bf16 in mlx-lm | 0.0398-0.0430 | 0.0465-0.0485 |
| 0.7.8 | DGX Spark | RadixArk/Qwen4-35B-A3B-NVFP4 | the same | the same | 0.0405-0.0419 | 0.0446-0.0507 |
| 0.7.8 | DGX Spark | unsloth UD-Q4_K_M / UD-IQ4_XS (experts stored as FP8) | the same | the same | 0.0206-0.0209 / 0.0261-0.0268 | 0.0271-0.0317 / 0.0323-0.0363 |
| 0.7.6 | Mac Studio M5 Ultra 256 GB | unsloth UD-Q4_K_M | 8,192 positions, full-vocabulary KL | Qwen4-35B-A3B bf16 in mlx-lm | 0.0307-0.0317 | – |
| 0.7.6 | Mac Studio M5 Ultra 256 GB | Jundot Qwen3.8-Flash-Next oQ4e-mtp | 6,144 positions, full-vocabulary KL | fp32 oracle on the same weights | 0.0060-0.0083 | – |
| 0.7.6 | Mac Studio M5 Ultra 512 GB | mlx-community DeepSeek V4.1 Flash 1214 oQ4e-mtp | 2,047 positions, full-vocabulary KL | reference implementation on the same weights | 0.00133 | 0.00133 |
| 0.7.5 | Mac mini M5 Pro 64 GB | unsloth UD-IQ4_XS | 8,192 positions, full-vocabulary KL | Qwen4-35B-A3B bf16 in mlx-lm | 0.0441 | – |
| 0.6.4 | DGX Spark | unsloth UD-Q4_K_M (experts stored as FP8) | 8,188 positions, top-64 KL + tail | Qwen4-35B-A3B bf16 in mlx-lm | 0.0206-0.0209 | – |
| 0.6.0 | DGX Spark | Qwen/Qwen4-35B-A3B-FP8 | the same | the same | 0.0161-0.0168 | – |

Ranges span the measured paths (prefill, chunked prefill, decode, verify steps) and both KV forms where measured. Most
of each Qwen4 figure is the quantised checkpoint itself: the paths of one checkpoint differ from each other by a few
thousandths at most.

## 6. What changed between releases

The release notes in [CHANGELOG.md](../CHANGELOG.md) and on each
[GitHub release](https://github.com/Incept5-AI/inferd/releases) carry the per-release before / after figures.

## 7. Other engines (overview)

We measure other engines on our own machines with the same harness and checkpoint where they can load it. In this
period:

- **Splash** (1.7.7 against inferd 0.7.1; 1.8.2 against 0.7.6), Qwen4-35B-A3B on the Mac minis, `quick64.py` at 4k:
  Splash led at every agent count up to 32, by about 1.3-1.8x at 1-16 agents on the M5 Pro (inferd exact with its
  default drafter against Splash's exact mode with the Inco AI DFlash2 drafter; same checkpoint, machine and session).
  At 64 x 4k inferd's fast preset came within about 4% of Splash's exact mode.
- **TensorFold 1.3.7** against inferd 0.5.1, Qwen3.8-27B on the Mac Studio, follow-up turns: TensorFold led one agent
  at 16k (188 vs 144 tok/s); inferd led from 16 agents at 16k and from 8 agents at 64k. Class A.
- **vLLM nightly** on one DGX Spark with NVIDIA's NVFP4 Qwen4-35B-A3B decoded one stream at about 32 tok/s against
  inferd 0.7.8's about 90; vLLM's n-gram table was offloaded to the CPU in that setup. (B): a different session.
- **Lucebox's published 130-problem figures** (class C, their hardware and unpublished prompts): 117 of 130 on an R9700;
  inferd 0.7.5 on a Mac Studio M5 Ultra 512 GB scored 123-124 (Unsloth UD-Q4_K_XL, effort high, 4 at a time).

The detailed same-session competitor tables from 0.5.0 and earlier are in [RESULTS.md](RESULTS.md).
