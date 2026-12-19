# inferd results

Every benchmark and comparison measured for inferd between 29 October and 1 November 2026, with the raw file behind
each number, and (first section below) the benchmark page of release 0.5.0, measured 30 October to 29 November 2026.
Releases 0.5.1 to 0.7.8 are in [BENCHMARKS.md](BENCHMARKS.md), with their data in [data/](data/). inferd is a native C++/Objective-C++ and Metal inference engine for Apple Silicon, built for many
concurrent agents on one model (Qwen3.8-27B, 4-bit, with a DFlash2 drafter).

For the hardware and per-machine settings, see [MACHINES.md](MACHINES.md). The full study log, with every decision and
diagnosis in date order, is the study log (not published; [EXPERIMENTS.md](EXPERIMENTS.md) summarises it). Charts are regenerated from the raw files by
[`docs/make_charts.py`](make_charts.py).

**Where the raw files are.** The `results/` folder left the repository after v0.7.2: its directory names and driver
scripts name test machines, and new results are kept outside the source tree. Every "raw" link below points at the
archive as it was at the [v0.7.2 tag](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results); to work with the
files locally, run `git archive v0.7.2 results | tar x` in a checkout (the restored `results/` is ignored by git).

**Contents**

- [Release 0.5.0 benchmarks (30 Oct to 29 Nov 2026)](#release-050-benchmarks-30-oct-to-29-nov-2026)
- [Summary](#summary)
- [Methodology](#methodology)
- [(a) Agent fleets on the Mac minis (8–64 agents) vs Splash 1.5.0](#a-agent-fleets-on-the-mac-minis-864-agents-vs-splash-150)
- [(b) Mac Studio M5 Ultra vs other engines](#b-mac-studio-m5-ultra-vs-other-engines)
- [(c) The mlx.fast competition figures (third party)](#c-the-mlxfast-competition-figures-third-party)
- [(d) Coding benchmark: languages-benchmark v1](#d-coding-benchmark-languages-benchmark-v1)
- [(e) Other models](#e-other-models)
- [(f) Drafter acceptance](#f-drafter-acceptance)
- [Engine-level measurements](#engine-level-measurements)
- [Caveats, contradictions and open items](#caveats-contradictions-and-open-items)

---

## Release 0.5.0 benchmarks (30 Oct to 29 Nov 2026)

This section was docs/BENCHMARKS.md until release 0.7.8's update. It is kept as it was, superseded by
[BENCHMARKS.md](BENCHMARKS.md); "release build" in it means the 0.5.0 release. Section links within it point to its
own sub-sections.

### How we measure

- **Agents at once on a Mac (`quick64.py`):** N agents each prime their own context (16k tokens unless stated), then
  every agent takes a turn at the same moment, for three rounds. Every answer is checked. The score is total generated
  tokens per second, the mean of the three rounds. Round 1 is always lower, because nothing is cached yet to draft from.
- **Agent follow-ups on a DGX Spark (`conc.py --mode followup`):** N agents each hold a conversation at 4k, 16k or 64k
  tokens and send their next turn at once; aggregate end-to-end tok/s with 512 tokens out. First-token times are
  recorded beside each point.
- **Single user (`speed.py`, `backends/metal/gate/ctxbench.py`):** one stream, cold prefill and decode, with a nonce in every
  prompt so no run is served from a prefix cache.
- **Run discipline:** one fresh server per run, variants interleaved, 3-5 runs per setting unless a cell says "one run".
  Competitors run on the same machine, through the same harness, on the same checkpoint where they can load it; where
  any of that differs the cell is marked.
- **Presets:** `exact` (the default) and `fast` are reported separately ([PRESETS.md](PRESETS.md)).
- **Harness code:** [bench/](../bench/) (`quick64.py`, `studio/conc.py`, `studio/speed.py`, `sse_client.py`).

**Source classes.** Every competitor number carries one:
- **A**: measured by us, same machine, harness, checkpoint and session as the inferd number. Unmarked cells are class A.
- **(B)**: measured by us, but the session, client, build date or checkpoint differs; the footnote says what.
- **C**: published by the competitor or a third party. Class C numbers appear only in
  [section 7](#7-published-by-others).

### 1. Many agents on one Mac Studio

| **1,750 tok/s** (fast) | **1,560 tok/s** (fast) / **1,508 tok/s** (exact) | **0 errors** |
|---|---|---|
| Qwen3.8-Flash-Next, 160 agents x 16k, one Mac Studio M5 Ultra 256 GB | the same, 64 agents x 16k | every answer correct in every round of every run |

Qwen3.8-Flash-Next, MLX oQ4e 4-bit (Jundot) with MTP drafting (K2), release 0.5.0 build, `quick64.py` unmodified,
16k context per agent, 3 rounds of 512 tokens, a fresh server per run, mean ± standard deviation of 3 runs (29 Nov):

| Agents x 16k | exact | fast |
|---|---:|---:|
| 8 / 16 / 32 | – | 694.4 ± 5.8 / 987.3 ± 12.9 / 1,318.9 ± 11.7 |
| 64 | 1,507.9 ± 22.8 | 1,560.4 ± 29.6 |
| 160 | does not fit (bf16 KV) | 1,749.8 ± 70.6 |

Under `exact` the KV cache is bf16 and holds half the tokens, so 160 agents x 16k do not fit 256 GB. Priming every
agent's 16k context takes about 225 s at 64 agents and 620-640 s at 160. The release build is not slower than the build
before it: an interleaved A/B on this Studio at 64 x 16k (fast, fresh server per run) gave 1,546.1 ± 3.3 (release) vs
1,557.1 ± 21.7 (previous build), within noise.
No competitor bar is shown because no engine we tested completed a run at these sizes: on the
27B at 64 x 16k on the same Studio, TensorFold 1.3.2, Splash 1.7.0 and oMLX 0.8.2 all failed to prime (one run, 21 Nov;
[section 3](#3-agents-on-macs)).
Against other engines on the same Studio at 8-32 agents, see [section 3](#3-agents-on-macs): 2.7-5.7x oMLX 0.8.4,
2.5-4.3x TensorFold 1.3.7.

### 2. Agents on a DGX Spark

On one DGX Spark, inferd's aggregate keeps rising to 64-128 agents because follow-up turns are served from its prefix
cache. vLLM re-prefills or queues follow-ups; on the 27B and the 35B its totals stop rising or fall from 16-32 agents,
On Inkling (vLLM nightly measured 27 Nov, B), inferd's fast preset leads vLLM by 38-61% at every agent count;
exact (the default) leads only at one agent (51 vs 37) and trails vLLM by 14-33% from 8 agents. TensorFold comparisons on the Spark are in the fold-out.

**inferd, 16k follow-up turns, aggregate tok/s by number of agents** (DGX Spark, `conc.py`, 25-28 Nov)

| Model | Preset | 1 | 8 | 16 | 32 | 48 | 64 | Release run |
|---|---|---:|---:|---:|---:|---:|---:|---|
| Qwen3.8-Flash-Next (MTP) | fast | 74.1 | 214 | 344 | 499 | – | 712ᶠ | release build, 3 runs, 29 Nov |
| Qwen3.8-Flash-Next (MTP) | exact | 73.9 | 234 | 307 | 442 | – | does not fit | release build, 3 runs, 29 Nov |
| Qwen3.8-27B (DFlash2) | fast | 36.0ᵖ | 208 | 338 | 472 | – | 571 | release build, 3 runs, 29 Nov |
| Qwen3.8-27B (DFlash2) | exact | 34.3ᵖ | 140 | 193 | 265 | – | does not fit | release build, 3 runs, 29 Nov |
| Inkling 2 Mini (DSpark drafts) | fast | 53.0 | 185 | 258 | 340 | – | 492 | release build, 3 runs, 29 Nov |
| Inkling 2 Mini (DSpark drafts) | exact | 51.1 | 106 | 137 | 164 | – | 212 | release build, 3 runs, 29 Nov |
| DeepSeek V4.1 Flash, 2 x DGX Spark | one preset | – | 85.0 | 132.3 | 188.8 | 192.4 | not run | release build, 3 runs, 29 Nov |

**Qwen3.6-35B-A3B (MTP), release build**, one DGX Spark, 16k follow-up turns, aggregate tok/s, median of 3 runs
[min-max], every reply answer-checked, 0 errors (29 Nov):

| Preset | 1 | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|---:|
| fast | 121.5 [118-123] | 360.9 [360-379] | 508 [493-521] | 696 [695-706] | 905 [903-906] |
| exact | 114.3 [112-118] | 296.5 [295-323] | 415 [402-417] | 525 [521-526] | 646 [644-648] |

At 64 agents the median first token is 1.16 s (fast) and 1.48 s (exact), with about 16,364 of each turn's tokens served
from the prefix cache. 4k follow-ups, fast / exact: 418 / 363 at 8 agents, 937 / 706 at 32. Device memory: fast 71.0 GiB,
exact 83.2 GiB. An earlier build (28 Nov, fast) reached 1,121.5 tok/s at 128 x 16k, and at 4k 1,755.5 at 128, 1,965 at 192
and 2,118 at 256 agents.

Qwen3.8-27B release build: medians of 3 runs, every reply checked, 0 errors (13 fast replies at 32-64 agents answered "agentically": one sentence plus `<tool_call>` blocks for
file tools that were not offered; coherent and on task, counted as passes); ranges at 8 / 16 / 32 / 64 agents (fast)
197-209 / 311-341 / 455-486 / 571-592. 1 agent: 34-48 tok/s depending on how draftable the reply is (median 36 fast / 34
exact over 8 runs; DFlash2, not a regression). Exact does not fit 64 x 16k (bf16 KV and an fp32 recurrent state). 4k follow-ups, fast / exact: 268 / 201 at
8 agents, 569 / 387 at 32. Device memory: fast 83.6 GiB (64 sequences), exact 79.4 GiB (32).
Inkling 2 Mini release build (16k follow-ups are 17,474 Inkling tokens): ranges at 1 / 8 / 16 / 32 / 64 agents, fast
41-58 / 169-190 / 250-277 / 323-361 / 478-518, exact 51-55 / 101-114 / 136-144 / 160-167 / 209-219; median first token
at 64 agents 2.0 s (fast) / 2.8 s (exact), with about 17,474 tokens per turn from the cache. 4k, fast / exact: 190 / 132
at 8 agents, 443 / 236 at 32. Device memory: fast 61.4 GiB (24 GiB KV, 64 sequences), exact 88.7 GiB (42 GiB KV).
Inkling often answers follow-ups in on-topic prose without code; those replies are counted as passes.
First tokens: Flash-Next 1.6 s at 64 agents; 27B 3.1 s median at 64 (release build), with about 16,364 tokens of each
turn served from the cache; 35B 0.18-2.4 s; DeepSeek 0.63-1.49 s (release
build). DeepSeek at 64k follow-ups (release build): 18.0 / 31.5 / 49.0 / 79.5 tok/s at 1 / 2 / 4 / 8 agents, first token
0.26-0.81 s. DeepSeek on the Spark has no drafter yet; the release-build rows are the median of 3 runs, every reply
checked, 0 errors (8 agents: 85.0 [77.9-86.9]; 48: 192.4 [191.2-201.2]).
At 64k follow-ups (fast):
Flash-Next 62.2 / 232.2 / 285.3 at 1 / 8 / 16 agents, 27B 42.8 / 124.6 / 192.4, Inkling 36.8 / 115.3 / 148.4.

<details><summary>Other engines on the same DGX Spark (vLLM, TensorFold)</summary>

Same box, same `conc.py --mode followup`, 16k, aggregate tok/s. inferd rows are the fast preset (DeepSeek: its one
preset). Dates are the competitor runs.

| Model | Engine (version, date) | 1 | 8 | 16 | 32 | 48 | 64 |
|---|---|---:|---:|---:|---:|---:|---:|
| Flash-Next | **inferd** | 65.5 | **224.8** | **310.6** | **477.8** | **524.9** | **638.0** |
| Flash-Next | vLLM, model-card Spark recipe, MTP 4 (24 Nov; earlier inferd build: 65.5 / 224.8 / 310.6 / 477.8 / 524.9 / 638.0) (B)¹ | 52.4 | 185.1 | 39.4 | 63.1 | 61.5 | 58.1 |
| 27B | **inferd** (release build, fast, 29 Nov) | 36.0ᵖ | **208** | **338** | **472** | – | **571** |
| 27B | vLLM 0.34, NVFP4 + DFlash2 (25 Nov) (B)¹⁴ | **43** (one run)ᵖ | 132 | 166 | 182 | – | 57 |
| 27B | TensorFold 1.3.4, MLX 4-bit + DFlash2 (23 Nov) (B)² | 43.1 | 81.4 | 79.8 | 80.0 | 58.5 | 47.1 |
| Inkling 2 Mini, drafted | **inferd** (release build, fast, 29 Nov) | **53.0** | **185** | **258** | **340** | – | **492** |
| Inkling 2 Mini, drafted | vLLM nightly + DSpark (27 Nov) (B)¹⁵ | 37.3 | 123.3 | 173.9 | 245.6 | 293.6 | 305.3 |
| Inkling 2 Mini, plain | inferd (earlier build, 26 Nov) | 38.2 | 102.5 | 127.4 | 153.3 | 181.5 | 199.2 |
| Inkling 2 Mini, plain | vLLM nightly (26 Nov) | 32.8 | 86.5 | 112.9 | 150.0 | 173.5 | 188.1 |
| DeepSeek, 2 x Spark | inferd (release build, 29 Nov) | – | 85.0 | 132.3 | 188.8 | 192.4 | not run |
| DeepSeek, 2 x Spark | TensorFold production image, 16 in parallel, same session (29 Nov) | – | **107.3** | 118.3 | 112.2 | 107.0 | not run |

DeepSeek same-session rows: 3 runs per cell on each engine, same pair of Sparks, same checkpoint (the EXL3 pack both
engines serve); TensorFold serves at most 16 requests at once and queues the rest.

| Qwen3.6-35B-A3B vs vLLM 0.32.0 (B)¹³ | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| inferd fast, 16k (release build, 29 Nov) | **360.9** | **508** | **696** | **905** |
| inferd exact, 16k (release build, 29 Nov) | **296.5** | **415** | **525** | **646** |
| vLLM, 16k (28 Nov) | 251 | 308 | 368 | 242 |
| inferd fast / exact, 4k (release build) | **418** / **363** | | **937** / **706** | |
| vLLM, 4k (28 Nov) | 282 | | 432 | |

First token at 64 agents x 16k: inferd 1.16 s (fast) / 1.48 s (exact), vLLM 21 s.

64k follow-ups, 1 / 8 / 16 agents (earlier builds, 26-27 Nov): 27B 42.8 / 124.6 / 192.4 vs vLLM 0.34 32.2 / 105.6 / 128.5; Inkling 36.8 / 115.3 / 148.4 vs vLLM nightly 39.9 / 93.7 /
115.6.

Where inferd trails: one 27B agent (median 36 vs vLLM 0.34's 43, one run, B, 25 Nov; reply-dependent, 34-48), Inkling
under the exact preset (the default) from 8 agents (vLLM nightly 14-33% ahead: 123 vs 106
at 8, 174 vs 137 at 16, 246 vs 164 at 32, 305 vs 212 at 64; B, 27 Nov; the fast preset leads at every count), one
Inkling agent at 64k (vLLM -8%; earlier build, 27 Nov), one Flash-Next agent (TensorFold 1.3.5 79.4 vs 74.1, about
7% ahead; single-user decode 79.0 vs 74.1 at 16k and 73.2 vs 67.3 at 64k, 6-8% ahead; same session, 29 Nov), and DeepSeek at 8 agents and below (TensorFold 107.3 vs 85.0 at 8 x 16k; at 64k,
TensorFold 74.8 / 82.2 / 91.7 / 100.4 vs 18.0 / 31.5 / 49.0 / 79.5 at 1 / 2 / 4 / 8 agents), where TensorFold's DSpark
drafter pays and inferd has no DeepSeek drafter on the Spark yet (inferd leads from 16 agents: 1.12x / 1.68x / 1.80x at
16 / 32 / 48). The competitors' first tokens reach 11-246 s
at high agent counts (TensorFold on DeepSeek: 10.5-93 s median at 16-48 agents, against inferd's 0.9-1.5 s;
TensorFold on Flash-Next: 258 s median at 64; vLLM 0.32 reports no
cached tokens for the 35B and re-prefills each follow-up).

**Flash-Next vs TensorFold, same DGX Spark, same harness, same session (29 Nov).** Single user: TensorFold 1.3.5 is
about 7% ahead. Many agents: inferd is 1.4x at 8, 2.1x at 16, 4.8x at 32 and 11.5x at 64.

inferd release build, median of 3 runs [min-max], 0 errors (one exact reply at 32 agents ended early at an end-of-turn
near-tie and is counted as a fail). TensorFold 1.3.5 (the newest on the box): best of its configurations per cell, 2
runs each (5 in parallel with its prompt cache; 12 in parallel, its suggested maximum, re-prefills). TensorFold 1.1.7 is
the cluster's production pin (best of 5 and 16 in parallel; 16 needs an 81,920 context). 16k follow-ups, aggregate tok/s,
first-token median in brackets:

| Agents | inferd fast | inferd exact | TensorFold 1.3.5, best config | inferd fast / TensorFold 1.3.5 | TensorFold 1.1.7 (production pin), best |
|---:|---:|---:|---:|---:|---:|
| 1 | 74.1 [70-76] (0.15 s) | 73.9 [68-76] (0.16 s) | **79.4** [78-81] (0.26 s) | 0.93x | 76.1ᵗ |
| 8 | **214** [213-246] (0.43 s) | **234** [224-235] (0.44 s) | 155 [154-155] (1.7 s) | 1.4x | 123ᵗ |
| 16 | **344** [343-350] (0.57 s) | **307** [304-310] (0.56 s) | 161 [160-162] (16 s) | 2.1x | 54 |
| 32 | **499** [492-514] (0.72 s) | **442** [436-443] (0.73 s) | 105 [96-114] (82 s) | 4.8x | 54 |
| 64 | **712**ᶠ [694-715] (1.4 s) | does not fit | 62 [62-62] (258 s) | 11.5x | 55 |

4k follow-ups, inferd fast / exact / TensorFold 1.3.5: 259 / 245 / 166 at 8 agents (1.6x), 556 / 479 / 176 at 32 (3.2x).
Every inferd turn reused about 16,420 cached tokens; TensorFold queues above 5 in parallel, or re-prefills at 12.
ᶠ Runs 694 / 712 / 715 with a 20 GiB KV pool (64 sequences, 68 snapshots, 104.7 GiB in all); an earlier run at an
18 GiB pool was KV-limited (265 tok/s) and is not in the median.
ᵗ One run (5 in parallel).

¹ vLLM run three days before the inferd run, using the model card's own Spark recipe (64 sequences, MTP 4).
¹³ Same harness and checkpoint, but vLLM was measured on another DGX Spark of the same model on 28 Nov, the day before the
inferd release-build runs.
¹⁴ Same harness and checkpoint, but vLLM ran on another DGX Spark in an earlier session (25 Nov).
¹⁵ Same harness and checkpoint, vLLM measured two days before the inferd release-build runs (27 Nov).
ᵖ One 27B agent: 34-48 tok/s depending on how draftable the reply is (median of 8 runs per preset: 36.0 fast, 34.3
exact). With this prompt, replies that enumerate a currency-code list draft 3.9-4.7 tokens a cycle (31-39 tok/s), the
others 5.6-5.9 (47-48 tok/s); the low mode is the more common. At the median that is below vLLM's 43 (one run, 25 Nov,
B). Fast runs: 25.2 (a 53-token reply that ended after a tool call), 35.4, 35.4, 35.6, 36.3, 39.1, 47.1, 48.7; exact:
31.4, 31.4, 33.6, 34.1, 34.4, 34.6, 47.3, 48.3.
² TensorFold cannot load the NVFP4 checkpoint; it ran the MLX 4-bit weights, a different checkpoint.

</details>

### 3. Agents on Macs

On the Mac Studio, TensorFold 1.3.7 leads Flash-Next at 2 streams by 15-19% (`ctxbench`, 28 Nov, earlier build; not
re-measured on the release build). On the 64 GB M5 Pro, Splash 1.7.3 leads on the 35B at 8-32 x 16k and 8-16 x 4k, and on the 27B at 8 x 16k (inferd 16-19% behind) and
16 x 16k (7-11% behind); on the release build the 35B is 34-38% behind at 8 x 16k and 19-22% behind at 16 x 16k
(same session, 29 Nov) (it
decodes four streams at a time and queues the rest), and oMLX 0.8.4's MTP led on Inkling at 12 x 4k (148.4 vs 119.3, one run, earlier build, 28 Nov; not re-measured).
On the release build inferd's DSpark leads Inkling at 2 and 8 x 4k on the M5 Pro (87.9 vs 85.1, 108.5 vs 90.8), and
oMLX 0.8.4 does not complete 8 x 4k on the 32 GB M6. For one user, oMLX 0.8.4 leads Inkling's plain prose decode on
the M5 Pro by about 8% (38.8 / 36.1 vs exact 35.4 / 32.1 at 2k / 16k). inferd leads
at 32-64 x 4k, on the 32 GB M6, and against llama.cpp and mlx-lm everywhere.

**One main 64k thread plus 8 agents on a 32 GB Mac mini (M6, Qwen3.8-27B, fast, 29 Nov):** 8 agents fork the main
thread's 63.9k-token conversation; 7 reuse 63,840 cached tokens and the 8th 63,488. First token median 8.1 s (max 8.8 s),
60.9 tok/s aggregate. While the 8 forks run, the unique KV is 66.6k tokens, against 508k for 8 separate copies; the idle
main thread stays resident (its own follow-ups answer in 0.3-2.5 s). Forking shares one copy of a context's cache across
agents; this release does it for the Qwen family (Qwen3.8-27B, Flash-Next, Qwen3.6-35B-A3B), not yet for Inkling 2 Mini
([LIMITS.md](LIMITS.md)).

**Inkling 2 Mini on a 64 GB Mac mini:** 32 agents x 16k (146.6 tok/s) or 10 x 64k; **on a 32 GB M6:** 6 x 16k, 4 x 32k or
2 x 64k (release build, exact, every answer checked; [section 4](#4-capacity)).

**inferd, `quick64.py`, aggregate tok/s** (3 rounds, every answer checked; 24-29 Nov; the M6 27B rows are the build
914aed3, which differs from the release head only by loaders and drafter-guard changes gated byte-identical at defaults)

| Machine | Model | Agents x context | exact | fast | Release run |
|---|---|---|---:|---:|---|
| Mac mini M6 32 GB | Qwen3.8-27B (DFlash2) | 16 x 16k (`--agents 8`: 8 decoding, 8 held as snapshots) | 108.1 | 128.2 | build 914aed3, 2 runs, 29 Nov |
| Mac mini M6 32 GB | Qwen3.8-27B (DFlash2) | 4 x 16k | 109.8 | 119.2 | build 914aed3, 2 runs, 29 Nov |
| Mac mini M6 32 GB | Qwen3.8-27B (DFlash2) | 8 x 8k | 137.1 | 153.1 | build 914aed3, 2 runs, 29 Nov |
| Mac mini M6 32 GB | Inkling 2 Mini | 8 x 4k | 59.4 (DSpark 68.5)ʳ | – | release build b58883f, 29 Nov |
| Mac mini M6 32 GB | Inkling 2 Mini | 12 x 4k | 68.4 | – | earlier build, 28 Nov |
| Mac mini M5 Pro 64 GB | Qwen3.8-27B (DFlash2) | 8 x 16k / 16 x 16k | 201.3 / 226.1 | 208.8 / 236.6 | release build b58883f, 2 trials, same session as Splash, 29 Nov |
| Mac mini M5 Pro 64 GB | Qwen3.6-35B-A3B | 8 / 16 x 16k | 308.4 / 386.7 | 327.4 / 399.5 | release build b58883f, 2 runs, same session as Splash, 29 Nov |
| Mac mini M5 Pro 64 GB | Qwen3.6-35B-A3B | 32 x 16k | 432.0 | 437.4 | earlier build, 28 Nov |
| Mac mini M5 Pro 64 GB | Qwen3.6-35B-A3B | 8 / 16 / 32 / 64 x 4k | 434.2 / 521.6 / 637.2 / 692.8 | 438.1 / 537.8 / 644.8 / 719.8 | earlier build, 28 Nov |
| Mac mini M5 Pro 64 GB | Inkling 2 Mini | 2 / 8 / 12 x 4k | 51.7 / 93.8 / – (DSpark 87.9 / 108.5 / 117-120ʳ) | 8 x 4k 93.9 | release build b58883f, 29 Nov |
| Mac mini M5 Pro 64 GB | Inkling 2 Mini | 8 / 16 x 16k, 64 x 4k | 78.8 (one run) / 106.3 / 249.4 | – | earlier build, 28 Nov |
| Mac Studio M5 Ultra 512 GB | GLM-5.3-Flash | 8 / 16 x 16k | 131.9 / 152.7 | – | |
| Mac Studio M5 Ultra 512 GB | Hy4-flash | 16 x 16k | 129.8 | – | |
| Mac Studio M5 Ultra 512 GB | DeepSeek V4.1 Flash | 8 / 16 x 16k | 139.7 / 155.4 | – | |

ʳ Inkling 2 Mini sometimes declines a required answer-line format it reads as a grading marker, and writes the task
output without it. Our answer checks count these as failures, so Inkling's "answers correct" figures include this
refusal floor (here 2-17% of replies, at random per agent and run, in both presets).

**Qwen3.8-Flash-Next on one Mac Studio M5 Ultra 256 GB, 8 / 16 / 32 agents x 16k** (release build, `quick64.py`
unmodified, 3 rounds x 512 tokens, mean ± sd of 3 fresh-server runs, every answer checked, 0 errors, 29 Nov; inferd fast,
MTP K2): **694.4 ± 5.8 / 987.3 ± 12.9 / 1,318.9 ± 11.7** tok/s, with all 32 agents decoding at once at 32. Round 3 alone:
888 / 1,232 / 1,547. Competitors in the same session: below. Larger sizes are in [section 1](#1-many-agents-on-one-mac-studio)
and [section 4](#4-capacity).

<details><summary>Other engines on the same Mac minis (Splash, oMLX, llama.cpp, mlx-lm)</summary>

Same machine, same `quick64.py`, aggregate tok/s, inferd exact. Splash decodes 4 streams at a time and queues the rest:
`quick64.py` marks that as failing "all at once", but its tok/s and answers are real and shown.

| Machine, model | Agents x ctx | inferd | Splash 1.7.3 | oMLX | Others |
|---|---|---:|---:|---:|---|
| M6 32 GB, 27B (26 Nov) | 4 x 16k | **96.4**³ | 89.3 | – | mlx-lm main: out of memory, 1 of 4 agents failed to prime |
| M5 Pro 64 GB, 27B (release build, same session, 29 Nov) | 8 x 16k | 201.3 exact / 208.8 fast | **249.8**ˢ | | |
| M5 Pro 64 GB, 27B (release build, same session, 29 Nov) | 16 x 16k | 226.1 exact / 236.6 fast | **253.3**ˢ | | |
| M5 Pro 64 GB, 27B (earlier build, 26 Nov) | 8 x 16k | 162.7 | | 90.5, 0.8.3 + DFlash (B)⁴ | llama.cpp b12751 46.6 (UD-Q4_K_M weights); mlx-lm main 20.9 |
| M5 Pro 64 GB, 27B (earlier build, 26 Nov) | 16 x 16k | 167.8 | | 0.8.3 failed to prime | |
| M5 Pro 64 GB, 35B (release build, same session, 29 Nov) | 8 x 16k | 308.4 exact / 327.4 fast | **495.1**ˢ | | |
| | 16 x 16k | 386.7 exact / 399.5 fast | **495.9**ˢ | | |
| M5 Pro 64 GB, 35B (earlier build, 28 Nov) | 8 x 16k | 334.9 | **497.3** | 174.1 (0.8.4) | |
| | 16 x 16k | 359.0 | **490.8** | 180.1 | |
| | 32 x 16k | 432.0 | **488.2** | 171.4 | |
| | 8 x 4k | 434.2 | **588.5** | 243.8 | |
| | 16 x 4k | 521.6 | **572.1** | 274.9 | |
| | 32 x 4k | **637.2** | 581.5 | 279.1 | |
| | 64 x 4k | **692.8** | refused 32 of 64 | 268.7 | |
| M5 Pro 64 GB, Inkling (release build, 29 Nov) | 2 x 4k | **87.9** DSpark (exact plain 51.7) | | 85.1 MTP; plain 47.5 | |
| | 8 x 4k | **108.5** DSpark (exact plain 93.8, fast 93.9) | | 90.8 ± 39.4 MTP; plain 76.4 ± 18.4 (its 3 runs range 62-136) | |
| M6 32 GB, Inkling (release build, 29 Nov) | 8 x 4k | **68.5** DSpark (exact plain 59.4) | | does not complete: 3/24 and 26/48 answers, 20-21 errors, 9-15 tok/s | |
| M5 Pro 64 GB, Inkling (earlier build, 28 Nov) | 2 x 4k | **89.8** (one run) | cannot serve the checkpoint | 81.9 MTP (one run); plain 51.9 | TensorFold 1.3.7 13.2 |
| | 8 x 4k | 108.9 | | **133.7** MTP (one run); plain 96.0 | TensorFold 1.3.7 16.7 |
| | 12 x 4k | 119.3 | | **148.4** MTP (one run); plain 104.0 | |

On the release build (2 trials each, runs repeat to ±1.5 tok/s, every answer correct, 29 Nov), inferd trails Splash 1.7.3
on the 27B on the M5 Pro by 16.4% (fast, 208.8) / 19.4% (exact, 201.3) at 8 x 16k against 249.8, and by 6.6% (fast,
236.6) / 10.7% (exact, 226.1) at 16 x 16k against 253.3.
ˢ Splash decodes 4 streams at a time and queues the rest; `quick64.py` flags that as not "all at once", but every
Splash answer was correct and its tok/s are shown as measured.
The 35B on the release build (2 runs each, interleaved, every inferd answer correct; Splash 1 run, every answer
correct): at 8 x 16k inferd exact 308.4 / fast 327.4 against Splash 495.1 (37.7% / 33.9% behind; a wide spread, ±15
tok/s, from drafting acceptance of 3.7-4.7 tokens a cycle), at 16 x 16k 386.7 / 399.5 against 495.9 (22.0% / 19.4%
behind). In development (not in 0.5.0): context-copy drafting for MoE targets measured +10-20% on these cells.

Inkling against llama.cpp b12632 (B: llama.cpp ran a requantized IQ4_NL GGUF, other weights; 24 Nov): M5 Pro 64 x 4k
249.4 vs 78.2, 16 x 16k 106.3 vs 68.6, 8 x 16k 78.8 vs 67.0 (oMLX 0.8.3 47.3, mlx-lm 41.6; one run each); M6
12 x 4k 68.4 vs 53.3, 8 x 4k 61.1 vs 52.5. mlx-lm and oMLX failed to prime 16 x 16k on the M5 Pro; on the M6 at
8 x 4k mlx-lm ran out of memory and oMLX aborted.

³ With `--agents 4` sizing; the untuned default scored 75.7 (24-25 Nov) and trails Splash.
⁴ oMLX run on 24 Nov, two days before the inferd run; 1 of 5 runs failed to prime. 0.8.4 was not run on the 27B.

</details>

<details><summary>Other engines on the same Mac Studio (TensorFold, oMLX, Splash, mlx-lm)</summary>

**Flash-Next, agents at once** (Mac Studio M5 Ultra 256 GB, same box and session, `quick64.py` unmodified, N x 16k,
3 rounds x 512 tokens, mean ± sd of 3 fresh-server runs each, every answer checked, 0 errors, 29 Nov; aggregate including
round 1, round 3 alone in brackets):

| Agents x 16k | inferd release build, fast | oMLX 0.8.4 | TensorFold 1.3.7 (default drafts) |
|---|---:|---:|---:|
| 8 | **694.4** ± 5.8 [888] | 257.5 ± 0.8 [251] | 274.4 ± 3.9 [266]ᵐ |
| 16 | **987.3** ± 12.9 [1,232] | 301.1 ± 3.3 [285] | 228.4 ± 5.8 [214] |
| 32 | **1,318.9** ± 11.7 [1,547] | 232.9 ± 0.9 [277]ᵒ | does not start |

inferd vs oMLX: 2.7x / 3.3x / 5.7x at 8 / 16 / 32; vs TensorFold: 2.5x / 4.3x at 8 / 16. Round-3 first token at 8
agents: inferd 0.53 s, oMLX 2.17 s, TensorFold 6.75 s; at 32: inferd 1.87 s, oMLX 10.3 s. TensorFold 1.3.7 does not
start 32 parallel 16k sessions on a 256 GB Studio.
Settings: oMLX 0.8.4 (mlx 0.32.5) `--max-concurrent-requests N`; TensorFold 1.3.7 `--no-thinking`, temperature 0,
default drafts, `--parallel N --context 73728`; inferd `INFERD_PRESET=fast`, MTP K2, `PREFILL_PRIO=N`.
ᵐ TensorFold never had all 8 agents decoding at once (its peak was as low as 2).
ᵒ 288/288 answers correct; at most 29 of 32 agents decoding at once.
TensorFold 1.3.7 was tried at 32 with `--context` 73,728, 20,480 and 18,432 (and a 4 GiB prompt cache): each time it
reported that the sessions do not fit its 70%-of-memory load limit; raising that limit only produced its warning that
macOS may stall.

**Flash-Next, primed streams, aggregate decode** (Mac Studio M5 Ultra 256 GB, `ctxbench`, 28 Nov; inferd exact):

| Streams x ctx | inferd | TensorFold 1.3.7 (default drafts) | oMLX 0.8.4 plain |
|---|---:|---:|---:|
| 2 x 2k | 149.9 (plain) | **175.3** | 156.7 |
| 2 x 16k | 148.9 (plain) | **182.7** | 158.5 |
| 8 x 2k | **372.6** (MTP) | 329.1 | 322.4 |
| 8 x 16k | **371.1** (MTP) | 331.4 | no result⁵ |

**GLM-5.3-Flash, 8 users, aggregate decode** (Mac Studio M5 Ultra 512 GB; B: TensorFold 1.3.2 ran on 21 Nov, inferd
on 23 Nov): 137.9 vs 137.5 at 2k, 136.1 vs 136.0 at 16k (level).
**GLM-5.3, 8 users, aggregate decode 16k** (512 GB; B: mlx-lm main `batch_generate` on 20 Nov, inferd 22 Nov):
60.8 vs 40.4.

**Qwen3.8-27B, `quick64.py`, inferd 0.4.4 (one run each, 21 Nov, Mac Studio M5 Ultra 256 GB):**

| Agents x 16k | inferd 0.4.4 | Splash 1.7.0 | TensorFold 1.3.2 | oMLX 0.8.2 |
|---|---:|---:|---:|---:|
| 8 | 555.9 | **670.9** | 554.1 | 268.0 |
| 16 | 668.7 | **683.6** | 576.1 | 260.8 |
| 32 | **834.9** | 676.7 | 525.5 (30 of 32 at once) | failed to prime |
| 64 | **999.8** | 32 of 64 refused | 63 of 64 failed to prime | 63 of 64 failed to prime |

⁵ Stopped by our harness's memory guard, not by oMLX; the cell is left empty.

</details>

### 4. Capacity

How many sessions fit and keep decoding at once, with 0 errors, 0 follow-up cache misses and no new swap (exact; `fast`
fits one session fewer on the minis).

| Machine | Model | Sessions decoding at once | Release run |
|---|---|---|---|
| Mac mini M6 32 GB | Inkling 2 Mini | 2 x 64k (20.4 tok/s) / 4 x 32k (34.0) / 6 x 16k (45.8), exact | release build, 29 Nov |
| Mac mini M5 Pro 64 GB | Inkling 2 Mini | 10 x 64k (54.4 tok/s) / 19 x 32k (93.2)ʳ / 32 x 16k (146.6)ʳ, exact | release build, 29 Nov |

ʳ As in section 3: Inkling's occasional refusal of the answer-line format counts as a failed answer (188/192 at 32 x 16k,
169/171 at 19 x 32k).

**Qwen3.8-Flash-Next on one Mac Studio, `quick64.py`, aggregate tok/s:**

| Machine | Agents x 16k | tok/s | Notes | Release run |
|---|---|---:|---|---|
| M5 Ultra 256 GB | 64 | exact 1,507.9 / fast 1,560.4 | release build, mean of 3, 29 Nov | |
| M5 Ultra 256 GB | 160 | fast 1,749.8 (exact does not fit) | release build, mean of 3, 29 Nov | |

No competitor capacity run completed: oMLX and mlx-lm failed to prime 16 x 16k on the M5 Pro (22-24 Nov), and
Splash refused 32 of 64 priming requests on the 35B at 64 x 4k. On the Studio, no competitor completed 64 x 16k on the
27B (one run, 21 Nov, section 3).

The 512 GB Studio's curve beyond 160 agents is being re-measured on the release build.

### 5. Single user

inferd leads on prefill and first token in most cells. Single-stream decode trails oMLX and TensorFold on Flash-Next on
the Mac Studio (7-15%; first token is 12-20% faster) and TensorFold 1.3.5 on Flash-Next on a DGX Spark (level at 2k, 6-8%
at 16k-64k), oMLX on Inkling single-user prose decode on the M5 Pro (exact 9-11%, fast 4-7%), and TensorFold on DeepSeek (4-14% on a Mac; on two Sparks TensorFold's DSpark drafter decodes about 5x faster for one
user, 91-96 vs 17-18 tok/s, and it prefills 1.5-2.6x faster) and on the 27B on a Spark (36%, other weights).

**inferd, one stream** (tok/s unless stated; exact unless stated; 20-28 Nov)

| Model | Machine | Prefill | Decode, plain | Decode, drafted | Release run |
|---|---|---|---|---|---|
| Qwen3.8-Flash-Next | Mac Studio M5 Ultra 256 GB (release build) | first token at 16k 2.95 s (exact) / 3.00 s (fast) | exact 105.6 / 103.2, fast 105.2 / 103.1 (2k / 16k) | MTP: exact 111.7 / 112.2, fast 110.0 / 112.2 | 29 Nov |
| Qwen3.8-Flash-Next | DGX Spark (release build) | 2,026 / 2,298 / 1,954 (2k / 16k / 64k) | | MTP, fast / exact: 79.8 / 75.7 (2k), 76.5 / 72.8 (16k), 69.8 / 65.5 (64k) | 29 Nov |
| Qwen3.8-27B | Mac mini M5 Pro 64 GB | 529 (2k) / 449 (16k) | 17.1 / 16.0 | DFlash2: prose 37.9 / 35.3, code 66.7 / 62.2 | |
| Qwen3.8-27B | Mac mini M6 32 GB (build 914aed3) | first token 2k cold ~6.0 s, 16k 51-55 s | | DFlash2: ~24-26 (2k), ~21-23 (16k); exact about equal to fast | 29 Nov |
| Qwen3.8-27B | DGX Spark (release build) | fast / exact: 2,294 / 1,161 (2k), 2,456 / 1,199 (16k), 1,873 / 1,010 (64k) | | DFlash2, fast / exact: 52.3 / 53.7 (2k), 51.1 / 50.5 (16k), 49.8 / 46.9 (64k) | 29 Nov, 3 runs |
| Qwen3.6-35B-A3B | DGX Spark (release build) | fast / exact: 5,569 / 4,790 (2k), 5,982 / 5,022 (16k), 4,282 / 3,606 (64k) | | MTP, 2,048-token reply, fast / exact: 137.1 / 134.5 (2k), 129.3 / 123.6 (16k), 106.5 / 96.6 (64k) | 29 Nov, 3 runs |
| Inkling 2 Mini | Mac mini M5 Pro 64 GB (release build) | 1,597 (2k) / 1,432 (16k) (earlier build) | exact 35.4 / 32.1, fast 37.4 / 33.7 (2k / 16k) | DSpark, code: up to 53.9 / 48.3 | 29 Nov |
| Inkling 2 Mini | Mac mini M6 32 GB (release build) | 855 (16k) (earlier build) | exact 23.4 / 21.0, fast 24.9 / 22.3 (2k / 16k) | DSpark, code: 36-37.5 / 33-34 | 29 Nov |
| Inkling 2 Mini | DGX Spark (release build) | fast / exact: 2,513 / 2,060 (2k), 2,658 / 2,422 (16k), 1,909 / 1,780 (64k) | | DSpark, fast / exact: 74.3 / 65.8 (2k), 59.7 / 53.6 (16k), 48.0 / 40.8 (64k) | 29 Nov, 3 runs |
| GLM-5.3-Flash | Mac Studio M5 Ultra 512 GB | 1,561 / 1,640 / 1,514 (4k / 16k / 64k) | 69.4 / 68.9 | no drafter | |
| GLM-5.3 | Mac Studio M5 Ultra 512 GB | 800 / 766 / 698 (4k / 16k / 64k) | 27.0 (16k) | MTP 35.7 | |
| Hy4-flash | Mac Studio M5 Ultra 512 GB | 1,915 (2k) / 1,705 (16k) | 53.4 (16k) / 51.9 (64k) | | |
| DeepSeek V4.1 Flash | Mac Studio M5 Ultra 512 GB | 1,860 / 3,100 / 3,460 / 3,600 (4k / 16k / 32k / 64k) | 48.1 | DSpark: code 84.0, prose 51.4 (16k) | |
| DeepSeek V4.1 Flash | 2 x DGX Spark (release build) | 734 / 1,138 / 1,310 (4k / 16k / 64k) | ~17-18 | no drafter yet | 29 Nov |

Contexts are 2k / 16k unless stated. Drafted replies equal plain replies where [section 6](#6-quality) says so. The
GLM-5.3-Flash 16k prefill is 1,527 on the build compared below and 1,640 with the default changed on 27 Nov. The 35B
answers a cached 16k follow-up in 0.11 s (exact 0.14 s).

<details><summary>Single user against other engines</summary>

Same machine and harness unless marked; Δ is signed so that + means inferd is better.

| Model, machine | Metric | inferd | Competitor (version, date) | Δ |
|---|---|---:|---|---:|
| Flash-Next, Studio 256 GB (release build, same session, 29 Nov) | plain decode 2k / 16k (exact) | 105.6 / 103.2 | oMLX 0.8.4 124.0 / 120.3; TensorFold 1.3.7 without drafts 101.4 / 99.8 | -15% / -14% vs oMLX; +4% / +3% vs TensorFold |
| | drafted decode 2k / 16k (exact, MTP) | 111.7 / 112.2 | TensorFold 1.3.7 with drafts 128.2 / 130.9; oMLX 0.8.4 (plain) 124.0 / 120.3 | -13% / -14% vs TensorFold; -10% / -7% vs oMLX |
| | first token, 16k cold | 2.95 s (exact) / 3.00 s (fast) | oMLX 0.8.4 3.67 s; TensorFold 1.3.7 3.35 s | 20% faster than oMLX, 12% faster than TensorFold |
| Flash-Next, DGX Spark (release build, same session, 29 Nov) | decode 2k / 16k / 64k (fast) | 79.1 / 74.1 / 67.3 | TensorFold 1.3.5 (best config) 78.9 / 79.0 / 73.2; 1.1.7 (production pin) 75.2 / 74.7 / 70.6 | level / -6% / -8% vs 1.3.5 |
| | cold prefill 2k / 16k / 64k | 1,932 / 2,299 / 1,969 | TensorFold 1.3.5 1,916 / 2,063 / 2,019; 1.1.7 1,966 / 2,254 / 2,209 | +1% / +11% / -2% vs 1.3.5 |
| 27B, M5 Pro 64 GB | prefill 2k / 16k | 529 / 449 | TensorFold 1.3.5 460 / 413 (26 Nov) | +15% / +9% |
| | plain decode 2k / 16k | 17.1 / 16.0 | TensorFold 1.3.5 17.2 / 15.8 | level |
| | drafted, prose 2k / 16k | 37.9 / 35.3 | TensorFold 1.3.5 43.1 / 36.5 | -12% / -3% |
| | drafted, code 2k / 16k | 66.7 / 62.2 | TensorFold 1.3.5 65.0 / 71.3 | +3% / -13% |
| 27B, DGX Spark | decode 2k | 52.3 (fast, release build) | TensorFold 1.3.5 81.1 (B)⁷; vLLM 0.34 43.1 (B)¹⁴ | -36% / +21% |
| 35B, DGX Spark (release build) | decode 2k / 16k / 64k (fast) | 137.1 / 129.3 / 106.5 | vLLM 0.32.0 MTP 114 (1k) / 107 (16k) / 100 (60k) (B)¹³ | +6% to +21% |
| | cold prefill 16k / 64k (fast) | 5,982 / 4,282 | vLLM 0.32.0 6,937 (16k) / 4,530 (60k) (B)¹³ | -14% / -5% |
| | cached 16k follow-up, first token | 0.11 s | vLLM 0.32.0 0.64 s | +83% |
| Inkling, M5 Pro 64 GB (release build, 29 Nov) | plain decode prose 2k / 16k | exact 35.4 / 32.1, fast 37.4 / 33.7 | oMLX 0.8.4 38.8 / 36.1 | exact -9% / -11%, fast -4% / -7% vs oMLX |
| | drafted decode, code 2k / 16k | DSpark up to 53.9 / 48.3 | oMLX 0.8.4 MTP 52.9 / 49.4 | +2% / -2% |
| Inkling, M5 Pro 64 GB (earlier, 28 Nov) | plain decode prose 2k / 16k | 35.5 / 32.1 | TensorFold 1.3.7 22.4 / 11.6; mlx-vlm 0.8.1 27.2 / 25.5 | +58% / +177% vs TensorFold |
| Inkling, M6 32 GB (release build, 29 Nov) | plain decode 2k / 16k | exact 23.4 / 21.0, fast 24.9 / 22.3 | oMLX 0.8.4 23.9 / 22.7 | exact -2% / -7%, fast +4% / -2% |
| | plain decode code 2k / 16k | 35.4 / 32.2 | oMLX 0.8.4 39.2 / 36.0; TensorFold 1.3.7 22.3 / 11.6; mlx-vlm 27.2 / 25.2 | -10% / -11% vs oMLX |
| | prefill 2k / 16k | 1,597 / 1,432 | oMLX 0.8.4 1,746 / 1,550; TensorFold 1.3.7 363 / 324; mlx-vlm 894 / 840 | -9% / -8% vs oMLX |
| | drafted code 2k / code 16k / prose 16k | 63.1 / 46.3 / 31.7 | oMLX 0.8.4 MTP 58.6 / 44.9 / 33.3 | +8% / +3% / -5% |
| Inkling, M6 32 GB | decode 2k / prefill 16k | 23.4 / 855 | mlx-lm with Inkling support 22.5 / 602 (B)⁸ | +4% / +42% |
| Inkling, DGX Spark | drafted decode 2k / 16k (fast, release build) | 74.3 / 59.7 | vLLM nightly + DSpark 56.9 / 48.9 (27 Nov) (B)¹⁵ | +31% / +22% |
| | cold prefill 2k / 16k | 2,477 / 2,643 | vLLM nightly 2,105 / 1,819 | +18% / +45% |
| GLM-5.3-Flash, Studio 512 GB | prefill 4k / 16k / 64k | 1,561 / 1,527 / 1,514 | TensorFold 1.3.5 922 / 917 / 908 (26 Nov); 1.3.3 1,395 / 1,365 / 1,350 | +69% / +67% / +67% |
| | prefill 16k, oQ4e-mtp weights | 1,503 | TensorFold 1.3.5 1,456 (1.3.3: 2,105 on 22 Nov) | +3% |
| | plain decode 2k / 16k | 69.4 / 68.9 | TensorFold 1.3.5 70.7 / 70.5 | -2% / -2% |
| | decode, code 16k | 51.0 (no drafter) | TensorFold 1.3.5 with MTP 75.7 | -33% |
| GLM-5.3, Studio 512 GB | decode 16k plain / drafted | 27.0 / 35.7 | mlx-lm main (20 Nov) 23.4 (B)⁹ | +15% / +53% |
| | prefill 4k / 16k / 64k | 800 / 766 / 698 | mlx-lm 676.5 / 655.0 / 523.9 (B)⁹ | +17% to +33% |
| | serves on one Mac | yes | TensorFold 1.3.3 needs two Macs; oMLX 0.8.2 killed by its memory guard at load | |
| Hy4-flash, Studio 512 GB | plain decode 16k | 53.4 | TensorFold 1.3.3 41.7 (22 Nov) | +28% |
| | decode 64k, inferd plain vs TensorFold drafted | 51.9 | TensorFold 1.3.3 50.6 | +3% |
| | prefill 2k / 16k | 1,915 / 1,705 | TensorFold 1.3.2 1,835 / 1.3.3 1,286 (B)¹⁰ | +4% / +33% |
| DeepSeek, Studio 512 GB | prefill 4k / 16k / 64k | 1,860 / 3,100 / 3,600 | TensorFold source build 1,228 / 1,522 / 1,581 (B)¹¹ | +52% / +104% / +128% |
| | plain decode 2k / 16k | 48.1 / 48.1 | TensorFold source build 51.3 / 50.1 (B)¹¹ | -6% / -4% |
| | drafted 16k, code / prose | 84.0 / 51.4 | TensorFold source build 91.7 / 59.8 (B)¹¹ | -8% / -14% |
| DeepSeek, 2 x DGX Spark (same session, 29 Nov) | decode 4k / 16k / 64k | 17.6 / 18.3 / 17.4 (no drafter) | TensorFold production image with its DSpark drafter 96.0 / 92.2 / 91.4 | about 5x behind |
| | prefill 4k / 16k / 64k | 734 / 1,138 / 1,310 | TensorFold 1,914 / 2,084 / 1,937 | -62% / -45% / -32% |

⁷ TensorFold cannot load NVFP4; it ran MLX 4-bit weights with DFlash2, which read less memory per token.
⁸ mlx-lm 0.32.3.dev8 with an open pull request adding Inkling, 22 Nov, its own benchmark client.
⁹ mlx-lm run two days earlier; it has no MTP for this model, so the drafted cell compares against its plain decode.
¹⁰ TensorFold runs on 22 Nov, inferd on 21 Nov.
¹¹ No TensorFold release serves DeepSeek on a Mac; we built its main branch (22 Nov); inferd measured 24 Nov.

</details>

### 6. Quality

**Fidelity.** KL divergence (lower is better) against a reference run named in each panel. KL values compare only
within one panel: each panel has its own reference, token set and estimator.

| Panel (reference, positions) | Machine | inferd | Reference floor |
|---|---|---|---|
| Qwen3.8-27B, MLX 4-bit, vs the bf16 release (12,282 positions, full KL) | M5 Pro 64 GB | exact 0.0475, fast 0.0477 | mlx-lm 0.32.0 on the same weights 0.0476 |
| Qwen3.8-27B, MLX 8-bit, same panel | M5 Pro 64 GB | exact 0.00147, fast 0.00146 | mlx-lm 0.00135 (Metal vs CUDA bf16 noise: 0.00104) |
| Qwen3.8-27B, NVFP4, vs the bf16 release, same positions, top-100 estimator | DGX Spark | exact 0.0147, fast 0.0279 | |
| Flash-Next, oQ4e, vs the bf16 release (12,282 positions) | Studio 256 GB | exact 0.1193, fast 0.1189 | mlx-vlm 0.7.8 on the same weights 0.1181 |
| Flash-Next, FP4-Local, top-100 estimator | DGX Spark | exact 0.1030, fast 0.1061 | |
| Qwen3.6-35B-A3B 4-bit vs an fp32 oracle (12 x 2,560 tokens) | Studio 256 GB | decode 0.0066, 8-row verify 0.0069, 8-bit KV 0.0078, prefill chunks 0.0092 | mlx_lm bf16 0.0098 |
| Qwen3.8-27B 4-bit, served follow-up resume vs an fp32 oracle | M5 Pro 64 GB | exact 0.00525 (fast 0.0052-0.0086 over 5 schedules) | mlx_lm bf16 0.00531 |
| Qwen3.8-27B UD-Q4_K_M GGUF: inferd logits vs llama.cpp's own (top-20 KL) | M5 Pro 64 GB | `--quant a8` 0.00066 (20/20 top-1 agree); `--quant a4` 0.039 | |
| Inkling 2 Mini vs an fp32 reference on the same weights (native checkpoint, 1,400 decode sets) | DGX Spark | exact 0.0024, fast 0.0038-0.0046 | transformers bf16 on the same weights 0.0026 |
| Qwen3.6-35B-A3B NLL on 2 x 3,000 tokens (prose / code): matches a transformers reference on the same NVFP4 weights | DGX Spark | exact 2.599 / 1.123 | transformers reference on the same NVFP4 weights 2.603 / 1.128 |
| DeepSeek V4.1 Flash vs a reference on the same EXL3 weights (exllamav3 reconstruction, 256 tokens) | 2 x DGX Spark | 0.0049 (top-1 248/256) | |

On the Mac, inferd sits on the floor set by the checkpoint in every panel; most of Flash-Next's KL is the 4-bit
checkpoint itself, whatever the engine. On the 35B every inferd path is closer to the fp32 oracle than mlx_lm in bf16.

<details><summary>Fidelity against other engines</summary>

| Panel | inferd | Competitor (version, date) |
|---|---|---|
| 27B NVFP4, DGX Spark, top-100 | exact **0.0147**, fast 0.0279 (top-1 94.3%) | vLLM 0.34 served 0.0279 (top-1 92.3-92.9%) (25 Nov) |
| Flash-Next FP4-Local, DGX Spark, top-100 | exact 0.1030 | vLLM model-card recipe 0.1037 (24 Nov), level |
| 27B vs bf16 release, M5 Pro | exact 0.0475 on MLX 4-bit | llama.cpp (24 Nov) 0.0094 on UD-Q4_K_M (B)¹² |

¹² Different, larger weights: a checkpoint difference. inferd loading the same GGUF matches llama.cpp's own logits to
KL 0.00066 (table above).

</details>

**Task scores, exact vs fast.** Thinking low unless stated; 48-test of 48, 120-test of 120, HLE-lite of 173
multiple-choice items. The 48-test is saturated for Qwen3.8-class models (1-3 points of spread between unseeded runs);
HLE-lite did not repeat under concurrency even with a fixed seed (one arm scored 57, then 50), so gaps under about 4
points are noise.

| Model | Machine | Test | exact | fast |
|---|---|---|---:|---:|
| Qwen3.8-27B | Studio 256 GB | 48-test / 120-test (64k budget) | 42.0 / 40.5 | 41.5 / 38.5 |
| Qwen3.8-27B | M5 Pro 64 GB / M6 32 GB | 48-test | 40.0 / 41.5 | 41.5 / 40.0 |
| Qwen3.8-27B | M6 32 GB | HLE-lite (one run; 11 / 7 truncated) | 68 | 63 |
| Qwen3.8-27B | DGX Spark | 48-test / HLE-lite | 43.0 / 57 | 42.0 / 55 |
| Flash-Next | Studio 256 GB | 120-test (64k budget) / HLE-lite (one run; 18 / 15 truncated) | 66.0 / 77 | 64.0 / 71 |
| Flash-Next | DGX Spark | 48-test / HLE-lite (paired McNemar p = 1.0) | 46.5 / 70 | 46.0 / 69 |
| Inkling 2 Mini | Studio 256 GB | 48-test / 120-test (64k budget) | 42.0 / 40.5 | 42.5 / 44.0 |
| Inkling 2 Mini | M5 Pro 64 GB | 48-test, thinking medium | 43.5 | 45.0 |
| GLM-5.3-Flash | Studio 512 GB | 48-test | 40.5 | 41.0 |

Exact and fast are level within noise everywhere. The two larger gaps (27B on the M6 HLE-lite, Flash-Next on the
Studio HLE-lite) are single runs and not a claim. Model comparison on the same build, both exact: Inkling 2 Mini and
Qwen3.8-27B score 42.0 and 42.0 on the 48-test and 40.5 and 40.5 on the 120-test.

<details><summary>Task scores against other engines</summary>

Flash-Next on a DGX Spark, HLE-lite, thinking low: inferd exact 70, TensorFold 65 (B: a different session; within the
noise above). TensorFold's 48-test equals inferd's at 46.5.
No other current-release competitor quality run exists;
older ones (all level) are in [History](#8-history).

</details>

**Determinism and batch invariance.** Replies are compared byte for byte.

| Model | Machine | Check | Result |
|---|---|---|---|
| DeepSeek V4.1 Flash | Studio 512 GB | staggered 2 / 4 / 8 / 16 users vs the same request alone (default) | 100% identical |
| Inkling 2 Mini | M5 Pro 64 GB | 16 sequences alone vs together on 16-row steps (exact and fast) | 100% identical |
| Qwen3.8-27B | M5 Pro 64 GB | HLE-lite, 173 items at concurrency 8 / 8 / 4, three runs (opt-in same-text routing) | 100% identical (57 / 57 / 57) |
| Qwen3.6-35B-A3B | Studio 256 GB | prefill in 256- vs 2,048-token chunks | identical |

Same-text routing is the default on GLM-5.3-Flash, DeepSeek, Hy4 and Inkling. On the 27B and Flash-Next it is opt-in and
costs 17-25% throughput; without it, two identical HLE-lite runs scored 57 and then 50.

**Drafted output equals plain output** (exact): Flash-Next MTP, 8 of 8 served reference cells (Studio 256 GB); Inkling
DSpark with sampled drafting, 56/56 replies under exact and 56/56 under fast (M5 Pro); DeepSeek DSpark, 32/32
(Studio 512 GB); Qwen3.6-35B-A3B with MTP and Inkling with DSpark on a DGX Spark, byte-identical.

### 7. Published by others

Class C: figures published by competitors or third parties, on their machines and harnesses, beside our nearest
measured cell. Not directly comparable; shown so the claims are on the record.

<details><summary>GLM-5.3-Flash: MiaAI sparkDash (2 x DGX Spark) and Ciru RCS (one M5 Ultra)</summary>

Decode, total tok/s by streams. inferd: one Mac Studio M5 Ultra 512 GB, plain (no drafter), our port of sparkDash's
DecodeBench (prose, temperature 0.7, thinking on, 400 tokens, 3 trials, 28 Nov). MiaAI: their published numbers, 2 DGX
Sparks with tensor parallelism, TensorFold 1.1.9 with patches, EXL3 4 bpw, drafted (4 Nov). Ciru RCS: their page, one
M5 Ultra 512 GB, oQ4e + MTP drafts (24 Nov).

| Streams | inferd | MiaAI (2 x Spark) | Ciru RCS |
|---:|---:|---:|---:|
| 1 | 64.9 | 47.8 | 69.04 |
| 2 | 86.1 | 66.5 | 75.24 |
| 3 | 99.3 | 77.0 | 90.98 |
| 4 | 106.1 | 87.3 | 102.78 |

Cold prefill, tok/s, 4k / 16k / 64k / 256k: inferd 1,561 / 1,640 / 1,514 / 1,373 (our own `ctxbench`, prompt / first
token, not sparkDash's formula; 26 Nov); MiaAI 1,601 / 1,767 / 1,812 / 1,708; Ciru RCS 2,420 / 2,996 / 2,975 / 2,030.
Both lead inferd on prefill. TensorFold's site quotes 199 tok/s at 8 streams on two M5 Ultras; inferd on one Studio
scores 131.9 at `quick64.py` 8 x 16k (two Macs against one, different workload).

</details>

<details><summary>DeepSeek V4.1 Flash: Ultima Forge screenshots and Ciru pico</summary>

Ultima Forge (screenshots, 28 Nov, M5 Ultra 512 GB; prompts, contexts and draft method not stated) against inferd
exact on a Mac Studio M5 Ultra 512 GB. Ultima Forge leads every single-user figure it shows.

| Metric | inferd | Ultima Forge | oMLX 0.8.4 (as measured by Ultima Forge) |
|---|---:|---:|---:|
| decode, 1 stream | 48.1 | 55.5 | 49.2 |
| decode, 2 / 4 streams | not measured | 78.8 / 111.0 | |
| decode, 8 streams | 139.7 (`quick64.py` 8 x 16k, other workload) | 152.7 | 141.0 |
| drafted decode | 84.0 (DSpark, code 16k) | 107.6 | |
| prefill 4k | 1,860 | 2,615 (3,605 with approximate replay) | |
| prefill 32k | 3,460 | 4,191 (4,275 with approximate replay) | 2,002 |
| replies equal to the same request alone, 8 streams | 100% | 100% | 37.5% |

Ciru pico on **two** M5 Ultras (prefix cache off): prefill 4,550 at 4k and 5,507 at 32k, against inferd's
1,860 and 3,460 on one Mac.

</details>

<details><summary>Vendor claims we checked</summary>

| Claim (source) | What we measured |
|---|---|
| Splash 1.7.3 README: 74 tok/s single user, short prompt, M5 Pro 48 GB | inferd 66.7 on the 27B, code 2k, M5 Pro 64 GB; we did not run Splash single-user |
| Splash 1.7.3 README: 170 tok/s with 4 concurrent short prompts | nearest inferd cell: 96.4 at 4 x 16k on the M6 32 GB, where Splash 1.7.3 scored 89.3 |
| Splash 1.7.3: up to 79 tok/s on Inkling code (3-bit GGUF + DFlash2, M6 24 GB) | with the original checkpoint Splash returned empty replies or refused 20-21 of 32 streams on both minis; inferd 23.7 on the original checkpoint, M6 32 GB |
| oMLX: up to 4.14x generation speedup at 8x concurrency (relative to its own single stream) | oMLX 0.8.3 at 8 x 16k on the M5 Pro: 90.5; inferd 162.7 |
| oMLX 0.8.4: Flash-Next +12-16% with two requests (adaptive MTP) | did not reproduce: oMLX 0.8.4 MTP 108.0 against its own plain 156.7 at 2 x 2k (one run, 28 Nov); inferd plain 149.9 |
| TensorFold 1.3.5: Flash-Next 154.5 tok/s at MTP depth 3 in its TFQ3 format | TFQ3 is TensorFold's own format; on the shared oQ4e checkpoint TensorFold 1.3.7 drafts at 127.9, inferd at 111.3 |
| TensorFold: 161.7 tok/s at 16 in flight on a Spark (shared-prefix workload) | on our follow-up harness TensorFold 1.3.4 holds about 80 from 8 to 32 agents; inferd 318.5 at 16 |
| TensorFold: every reply equals the same request served alone (`--parallel`) | not verified by us |

</details>

<details><summary>DeepSeek V4.1 Flash: published KL of the quantized packs (a property of the weights)</summary>

Each on its publisher's own panel, so they do not compare with each other or with section 6: Mia-AiLab EXL3 EAQ 2.9
bpw (the pack TensorFold and inferd serve on the Sparks) 0.0137; sudoingx EXL3 2.8 bpw 0.0198; turboderp EXL3 2.68 bpw
0.0393; ISTA-DASLab IQ2_XS GGUF 0.123; unsloth UD-Q2_K_XL GGUF 0.138.

</details>

### 8. History

<details><summary>Superseded measurements (older inferd builds or older competitor releases)</summary>

Kept to show how the numbers moved, not as current claims. Class B rows are marked.

**Earlier Flash-Next builds on the Mac Studio, `quick64.py` x 16k, `legacy` preset (26-28 Nov):** 160 agents 1,898.3
(mean of 3, 480/480 answers each, 26 Nov, 256 GB); 256 / 320 / 384 agents 1,921.6 / 1,957.5 / 1,948.3 (27 Nov, 512 GB;
exact at 320: 1,793.6); 64 agents 1,642.0 exact / 1,670.2 fast (one run each, 28 Nov). Single user on 28 Nov: plain
decode 105.6 / 103.8 (2k / 16k), MTP 110.3 / 111.3, first token 2.94 s at 16k.

**30 Oct, Qwen3.8-27B, Mac Studio M5 Ultra 256 GB (vLLM on DGX Spark), `conc.py`, inferd pre-0.1:**

| Cell | inferd | Splash 1.5.0 | Kapitsa 0.2.24 | mlx-serve | vLLM 0.32, 1 Spark (B) | vLLM 0.32, 2 Sparks (B) |
|---|---:|---:|---:|---:|---:|---:|
| 16k x 8 | 372 | 369 | 179 | 70 | 102 | 132 |
| 16k x 16 | 467 | 369 | 73 | – | 140 | 216 |
| 64k x 8 | 259 | 311 | 9 | 11 | 80 | 98 |
| 64k x 32 | 324 | 311 | – | – | 15 | 182 |
| 1 stream, 8k decode | 118 | 219 | 214 | 224 | 28 | – |

**Qwen3.8-27B, Mac Studio M5 Ultra 256 GB, follow-up turns, aggregate tok/s:**

| Date, versions | Context | 1 | 4 | 8 | 16 | 32 |
|---|---|---:|---:|---:|---:|---:|
| 4 Nov: inferd 0.2.0 / oMLX 0.7.4.dev1 + DFlash2 | 16k | 148.8 / 127.2 | – | 484.6 / 154.4 | – | 620.9 / 179.4 |
| 14 Nov: inferd 0.4.2 / TensorFold 1.2.8 | 16k | 151.1 / 188.8 | 374.7 / 324.8 | 517.8 / 360.6 | 616.3 / 309.1 | 738.4 / 354.2 |
| 14 Nov: inferd 0.4.2 / TensorFold 1.2.8 | 64k | 131.8 / 174.3 | 312.4 / 258.6 | 379.4 / 39.2 | 431.0 / 16.9 | 493.7 / 12.4 |

**13 Nov, inferd 0.4.1 vs Splash 1.6.1, 16k follow-ups:** 27B on the Studio 256 GB, 32 agents: 738 vs 389.1 (B);
27B on the M6 32 GB, 4 / 8 / 16 agents: 77.2 / 99.4 / 93.2 vs 91.0 / 87.4 / 82.7; 35B on the Studio, 32 agents:
1,079 vs 615.2 (B); 35B on the M6, 4 / 8 / 16 agents: 137.4 / 178.8 / 221.2 vs 216.6 / 205.4 / 204.9. Splash 1.7.3
since improved 1.6x on the 35B (section 3).

**Other superseded cells:**
- Flash-Next, Studio 256 GB, 16k cold first token: oMLX 0.8.2 2.78 s against inferd's 2.94 s (28 Nov); 0.8.3 and
  0.8.4 are slower than 0.8.2 here.
- Flash-Next, Studio 256 GB, `quick64.py` 8 x 16k: inferd 0.4.4 576.9 vs TensorFold 1.3.3 266.0 (B, 21-22 Nov).
- 27B, M6 32 GB, `quick64.py` 8 x 8k: inferd 120.4 vs Splash 1.7.0 53.3, which decoded 4 at a time (B, 24-25 Nov).
- 35B, M5 Pro 64 GB, one user 4k decode: inferd 152 (13 Nov) vs Splash 1.5 214 (1 Nov) (B); not re-run on 1.7.3.
- GLM-5.3-Flash, Studio 512 GB, prefill 16k on oQ4e-mtp weights: inferd 1,503 vs oMLX 0.8.0 1,635 (B, 20 Nov).
- DeepSeek, Studio 512 GB, served decode ~16k on 20 Nov: inferd 15.0 vs oMLX 0.8.0 47.2 (B); inferd is now 48.1.
- Quality, all level: 27B 48-test (thinking medium, same box and weights, 2 Nov) inferd 43.0 vs Splash 1.5.0 41.8;
  Flash-Next 48-test inferd 45.2 (2 Nov) vs vLLM on a Spark, oMLX and mlx-vlm 0.7.8 at 42.5-46.5 (Oct) (B).

</details>

---

## Summary

All rows are Qwen3.8-27B 4-bit (mlx-community) with the incoai DFlash2 drafter unless stated. "Splash" is Splash
1.5.0 on the same machine, the same weights and the same drafter.

| Where | Workload | inferd | Best other engine | Source |
|---|---|---:|---:|---|
| Mac mini M6, 32 GB | 8–64 agents, 8k contexts, turns/min | **10.9–11.3** (with the Neural Engine split) | Splash 6.8–8.9 | [fleet](#a1-headline-turns-per-minute) |
| Mac mini M6, 32 GB | 8–32 agents, 16k contexts, turns/min | **8.8–9.3** (Neural Engine split) | Splash 6.8–8.2 | [fleet](#a1-headline-turns-per-minute) |
| Mac mini M6, 32 GB (0.2.0) | 27B, 16 agents, 8k, turns/min / 9B 16 agents × 16k, tok/s | **14.3** (NE split; GPU 9.7) / **160** | Splash 8.8 / TensorFold 23; TensorFold cannot load the 27B | [(o)](#o-mac-mini-m6-head-to-head-4-november-inferd-020-vs-splash-150-vs-tensorfold-122) |
| Mac mini M6, 32 GB (0.2.0) | 27B, 8–16 agents taking turns on 16k, tok/s | 64–66 | **Splash 86–89** | [(o)](#o-mac-mini-m6-head-to-head-4-november-inferd-020-vs-splash-150-vs-tensorfold-122) |
| Mac mini M5 Pro, 64 GB | 8–64 agents, 16k, turns/min | **13.5–14.3** | Splash 11.9–12.0 | [fleet](#a1-headline-turns-per-minute) |
| Mac mini M5 Pro, 64 GB | 8–32 agents, 32k, turns/min | **11.0–12.8** | Splash 10.3–10.6 | [fleet](#a1-headline-turns-per-minute) |
| Mac Studio M5 Ultra | 16 agents × 16k / 32k / 64k, total tok/s | **563 / 504 / 390** | Splash 369 / 354 / 300 | [Studio](#b1-agents-on-the-studio-concpy-follow-ups) |
| Mac Studio M5 Ultra | 32 agents × 64k, total tok/s (last agent done) | **430 (38.1 s)** | Splash 311 (52.7 s) | [Studio](#b1-agents-on-the-studio-concpy-follow-ups) |
| Mac Studio M5 Ultra | 1 agent × 16k / 256k, tok/s | 136–157 / 95–115 | **Splash 172 / 132** | [Studio](#b1-agents-on-the-studio-concpy-follow-ups) |
| Mac Studio M5 Ultra | single stream, 8k decode, tok/s | 191 | **mlx-serve 224, Splash 219** | [sweep](#b3-single-stream-sweep-speedpy) |
| Mac Studio M5 Ultra (0.2.0) | 32 agents × 16k, total tok/s | **620** | Splash 369 (levels off from 8 agents) | [(n)](#n-release-020-on-four-macs-4-november) |
| Mac Studio M5 Ultra | 8 agents at once, 14k prompts: all done | **125.6 s** | TensorFold 1.2.2 177.6 s | [(m)](#m-tensorfold-122-re-tests-34-november) |
| Mac Studio M5 Ultra | 16 agents arriving at random (27B): all done / p95 first token | **78.7 / 34.0 s** | TensorFold 1.2.2 116.8 / 72.1 s | [(m)](#m-tensorfold-122-re-tests-34-november) |
| Mac mini M5 Pro, 64 GB | relaunch 16 forked agents / resume 8 agents after unrelated load | **2.1 / 0.25 s** | TensorFold 1.2.2 195 / 15.4 s | [(m)](#m-tensorfold-122-re-tests-34-november) |
| MacBook Pro M3 Max | 16 agents × 32k: last agent's first token | **28.4 s** | Splash 113–115 s | [(l)](#l-macbook-pro-m3-max-external-tester-23-november) |

Where inferd trails: one agent on a short (16k) or very long (256k) context, single-stream decode, cold prefill on
the Studio, Flash-Next with 1–5 agents starting together, and one agent on GPUs without neural accelerators (M3 Max).
The fleet rows above the 0.2.0 line are from the 1–2 November builds; (n) has the same workloads on the release. Where it leads: every multi-agent cell from 4 agents up to 64k on the Studio, 16 agents at 128k, and
every fleet cell on both Mac minis. 128k × 4 and × 8 and 256k × 4 are level with Splash within run-to-run noise (see
below).

---

## Methodology

### Harnesses

All three client harnesses are Python stdlib scripts that talk to an OpenAI-compatible `/v1/chat/completions`
endpoint with streaming and `stream_options.include_usage`. Token counts always come from the server's `usage`, never
from local estimates. Every request is greedy (`temperature: 0`) with thinking off
(`chat_template_kwargs.enable_thinking: false`), so two engines on the same weights generate comparable text. Failed
requests are recorded as error rows and never dropped from a cell.

| Harness | What it measures | Prompts | Cache handling | Output | Raw rows |
|---|---|---|---|---|---|
| [`speed.py`](../bench/studio/speed.py) | Cold single-stream prefill and decode by prompt length | Synthetic specification text (repeated "Section i" paragraphs, ~81.7 tokens each) plus a "write a Python module" task; sizes 0.5k–256k (256k targets 250,000 tokens so prompt + 512 fits a 262,144 window) | A fresh UUID nonce at the very start of every prompt, so no prefix cache can hit | `max_tokens` 512 (default); 2 cold reps per size in the comparisons, 1 rep on the mini model runs | `label, size, rep, prompt_tokens, completion_tokens, ttft_s, prefill_tps, decode_tps` |
| [`conc.py`](../bench/studio/conc.py) `--mode followup` | Agent follow-up turns at N concurrent agents | Each agent gets its own nonce'd `speed.py` context of the given size (no shared prefix), primed with an untimed first turn (64 tokens out); the timed turn is a short fixed follow-up ("add type-checked validation...") sent by all N at once behind a barrier | Primed contexts are expected to be cached; `cached_tokens` is recorded per cell | `max_tokens` 512 | `agg_tps`, `agg_decode_tps`, `overlap`, `ttft_med`, `ttft_max`, `stream_tps_med`, `wall_s`, `cached_tokens` |
| [`agents.py`](../bench/agents.py) | Agent fleets: turns per minute with many agents taking real turns | Each agent primed with its own nonce'd context of `--ctx` tokens (no shared prefix: the worst case for memory). A turn appends a unique ~1.2k-token "tool output" (12 paragraphs + a UUID) plus an instruction to summarise and pick the next file | Every cell restarts each agent from its primed context, so turns do not pile up across cells; cache-hit fraction and full hits recorded | `max_tokens` 256 per turn (64 for the prime) | `kind=prime/turn/cell`; cell: `turns_per_min`, `gen_tps`, `ttft_p50/p95`, `lat_p50/p95`, `new_tokens`, `cache_hit`, `err` |

Definitions:

- **`agg_tps` (total tok/s)** = all completion tokens ÷ (last token of the last stream − first request start). It is
  end to end and includes each follow-up's prefill. This is the "total tok/s" in every Studio table.
- **`agg_decode_tps`** = completion tokens ÷ (last token − last first-token): decode once every stream is running.
  It is only meaningful when `overlap` (the share of the decode wall during which all N streams were decoding) is
  high. Splash's multi-agent cells have overlap 0 (it serves a few agents at a time), so its `agg_decode_tps` is not
  comparable and is not quoted here.
- **Last done (`wall_s`)** = wall time from the first request to the last token: the honest end-to-end figure for a
  fleet.
- **A turn (`agents.py`)** = one request: the agent's full history plus the new tool output, up to 256 generated
  tokens. Cells are written `N:K` (N agents, at most K requests in flight); the overnight fleets ran `N:N` with
  2 rounds, so a cell is 2N turns. **Turns per minute** counts completed turns only: `ok / wall_s × 60`.
- **Prefill** in `speed.py` = prompt tokens ÷ time to first token; **decode** = (completion tokens − 1) ÷ (last
  token − first token).

Other tools: [`bench/studio/shared_prefix.py`](../bench/studio/shared_prefix.py) (N agents on one shared document:
fan-out then turns), [`bench/tfprompt.py`](../bench/tfprompt.py) (the competition prompt straight to the engine
socket), `backends/metal/tools/decode_test.mm` (kernel and step timings without a server: `bench`, `prefill`, `gemm`,
`followup`) and `spec_test` (speculative cycle timings). The drivers that start each server and run the harnesses are
`compare.sh` (lab script, not published) (Studio head-to-head),
`agents64g.sh` (lab script, not published) (the overnight fleets),
`aneprefill.sh` (lab script, not published) and `models_smoke.sh` (lab script, not published).

### Run discipline

- **Engines run one at a time** on a machine, each with an untimed warm-up request first, memory sampled every 2 s
  ([`bench/memsample.sh`](../bench/memsample.sh)).
- **Smoke runs vs milestone runs.** Kernel changes were checked with seconds-long smoke tests (logits against mlx_lm,
  `decode_test bench`) and a few `conc.py` cells; full sweeps ran only at milestones. The tables below say which is
  which. Milestone runs: `inferd`/`inferd2` (30 Oct, the first head-to-head), `inferd10` (31 Oct milestone, 16k–256k ×
  1–32), `inferd14` (1 Nov, full sweep on the current build), the overnight mini fleets (1 Nov). Smoke or targeted
  runs: `inferd3`–`inferd9`, `inferd11`–`inferd13`, `inferd14r`/`v0`/`v98304`, and all of section (e).
- **Single runs.** Almost every cell is one run. Apple Silicon results vary run to run; on the Studio single-agent cells
  moved ±10% between runs of the same build (16k × 1: 136, 147, 157 tok/s in
  [inferd14](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd14-agents.jsonl) and [inferd14r](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd14r-agents.jsonl)).
  Treat differences under ~10% as noise unless repeated.
- **Same weights and drafter.** Every Qwen3.8-27B comparison on the Macs used `mlx-community/Qwen3.8-27B-4bit` and the
  `incoai/Qwen3.8-27B-DFlash2` drafter for both inferd and Splash (Splash's resolved model files were checked to be the
  same snapshots).

---

## (a) Agent fleets on the Mac minis (8–64 agents) vs Splash 1.5.0

This is the headline use case: 8 to 64 agents, each with its own context, taking turns of ~1.2k new tokens (tool
output) and a short reply, on small Macs.

**Setup** (overnight 31 Oct → 1 Nov 2026, `agents64g.sh` (lab script, not published)): `agents.py` cells 8:8,
16:16, 32:32, 64:64, 2 rounds each, one server per engine, both engines sized to the stock GPU memory limit.

- **inferd** (dev build of 1 Nov): KV pool auto-sized from the GPU budget, 4-bit drafter, SSD tier on (96 GiB quota),
  `DRAFT_VOCAB=98304` (the drafter vocabulary cut, since made opt-in; an A/B on the M5 Pro showed no difference, see
  below). It runs 8 (M6) or 32 (M5 Pro) sequences at once; the rest of the fleet waits in the prefix cache or on SSD.
- **inferd + Neural Engine split** (M6 only): 24 of the FFN's 34 512-channel units on the Neural Engine for prefill
  steps of at least 1,024 rows.
- **Splash 1.5.0**: `--max-context` per cell, persistent SSD cache (96 GB), reasoning effort none.

### (a1) Headline: turns per minute

![Mac mini M6, 8k fleet](img/fleet-m6-8k.svg)

![Mac mini M6, 16k fleet](img/fleet-m6-16k.svg)

![Mac mini M5 Pro, 16k fleet](img/fleet-m5p-16k.svg)

![Mac mini M5 Pro, 32k fleet](img/fleet-m5p-32k.svg)

Completed turns per minute (higher is better):

| Machine, context | Engine | 8 agents | 16 | 32 | 64 | Raw |
|---|---|---:|---:|---:|---:|---|
| M6, 8k | inferd (GPU) | 9.67 | 9.51 | 9.58 | 9.66 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferd-m6-8k.jsonl) |
| M6, 8k | inferd + Neural Engine | **10.99** | **10.94** | **11.16** | **11.27** | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferdane24-m6-8k.jsonl) |
| M6, 8k | Splash 1.5.0 | 8.73 | 7.54 | 8.85 | 6.82 ¹ | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-splash-m6-8k.jsonl) |
| M6, 16k | inferd (GPU) | 8.22 | 8.16 | 8.25 | not run | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferd-m6-16k.jsonl) |
| M6, 16k | inferd + Neural Engine | **9.32** | **8.78** | **9.04** | not run | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferdane24-m6-16k.jsonl) |
| M6, 16k | Splash 1.5.0 | 8.23 | 7.01 | 6.82 | not run | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-splash-m6-16k.jsonl) |
| M5 Pro, 16k | inferd (GPU) | **13.51** | **14.26** | **14.05** | **13.72** | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-inferd-m5p-16k.jsonl) |
| M5 Pro, 16k | Splash 1.5.0 | 11.90 | 12.01 | 11.91 | 11.96 ¹ | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-splash-m5p-16k.jsonl) |
| M5 Pro, 32k | inferd (GPU) | **11.31** | **12.76** | **11.03** | not run | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-inferd-m5p-32k.jsonl) |
| M5 Pro, 32k | Splash 1.5.0 | 10.58 | 10.49 | 10.33 | not run | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-splash-m5p-32k.jsonl) |

¹ **Splash refused requests at 64 agents.** In both 64-agent cells Splash answered 32 of the first-round requests
with HTTP 503 (its request queue was full); those agents stopped, so the cell completed 64 of 96 attempted turns (32
agents × 2 rounds) against inferd's 128 of 128. Its turns-per-minute figure counts only the turns it served, so it
flatters Splash: it did half the work.

inferd's lead over Splash, by cell:

| Machine, context | 8 agents | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| M6, 8k, inferd + Neural Engine | +26% | +45% | +26% | +65% (Splash served half the fleet) |
| M6, 8k, inferd GPU only | +11% | +26% | +8% | +42% (same caveat) |
| M6, 16k, inferd + Neural Engine | +13% | +25% | +33% | – |
| M6, 16k, inferd GPU only | 0% | +16% | +21% | – |
| M5 Pro, 16k | +14% | +19% | +18% | +15% (same caveat) |
| M5 Pro, 32k | +7% | +22% | +7% | – |

### (a2) Cell detail

TTFT and turn latency are medians over the cell's turns. "New tok/turn" = uncached prompt tokens per completed turn;
"gen tok/turn" = generated tokens per completed turn. Both engines generate about the same reply length on these
identical weights (110–167 tokens a turn), so turns per minute is a fair comparison within this night's runs.

| Machine | Engine (raw) | Agents | Turns/min | OK/attempted | TTFT p50 s | Turn p50 s | Gen tok/s | New tok/turn | Gen tok/turn | Cache hit | Wall s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| M6 8k | [inferd](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferd-m6-8k.jsonl) | 8 | 9.67 | 16/16 | 12.2 | 44.7 | 18.2 | 1,211 | 113 | 0.878 | 99 |
| M6 8k | inferd | 16 | 9.51 | 32/32 | 58.3 | 93.7 | 19.0 | 1,215 | 120 | 0.878 | 202 |
| M6 8k | inferd | 32 | 9.58 | 64/64 | 153.8 | 188.5 | 19.0 | 1,215 | 119 | 0.878 | 401 |
| M6 8k | inferd | 64 | 9.66 | 128/128 | 348.0 | 383.2 | 18.9 | 1,214 | 117 | 0.878 | 795 |
| M6 8k | [inferd + NE](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferdane24-m6-8k.jsonl) | 8 | 10.99 | 16/16 | 13.3 | 41.7 | 22.2 | 1,217 | 121 | 0.878 | 87 |
| M6 8k | inferd + NE | 16 | 10.94 | 32/32 | 51.2 | 80.7 | 21.5 | 1,217 | 118 | 0.878 | 176 |
| M6 8k | inferd + NE | 32 | 11.16 | 64/64 | 131.3 | 162.9 | 22.0 | 1,214 | 118 | 0.878 | 344 |
| M6 8k | inferd + NE | 64 | 11.27 | 128/128 | 298.2 | 326.2 | 22.0 | 1,214 | 117 | 0.878 | 682 |
| M6 8k | [Splash](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-splash-m6-8k.jsonl) | 8 | 8.73 | 16/16 | 39.6 | 49.5 | 16.8 | 1,204 | 115 | 0.879 | 110 |
| M6 8k | Splash | 16 | 7.54 | 32/32 | 99.5 | 106.9 | 15.1 | 1,209 | 120 | 0.878 | 255 |
| M6 8k | Splash | 32 | 8.85 | 64/64 | 183.5 | 197.6 | 17.5 | 1,207 | 119 | 0.879 | 434 |
| M6 8k | Splash | 64 | 6.82 | 64/96 (32 × HTTP 503) | 253.9 | 261.7 | 13.9 | 1,209 | 122 | 0.878 | 563 |
| M6 16k | [inferd](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferd-m6-16k.jsonl) | 8 | 8.22 | 16/16 | 23.4 | 47.5 | 15.9 | 1,213 | 116 | 0.933 | 117 |
| M6 16k | inferd | 16 | 8.16 | 32/32 | 72.5 | 102.4 | 17.6 | 1,218 | 129 | 0.933 | 235 |
| M6 16k | inferd | 32 | 8.25 | 64/64 | 182.5 | 210.2 | 17.1 | 1,217 | 124 | 0.933 | 465 |
| M6 16k | [inferd + NE](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferdane24-m6-16k.jsonl) | 8 | 9.32 | 16/16 | 24.5 | 42.3 | 18.5 | 1,213 | 119 | 0.933 | 103 |
| M6 16k | inferd + NE | 16 | 8.78 | 32/32 | 74.9 | 93.7 | 21.6 | 1,223 | 148 | 0.933 | 219 |
| M6 16k | inferd + NE | 32 | 9.04 | 64/64 | 179.6 | 197.7 | 21.4 | 1,224 | 142 | 0.933 | 425 |
| M6 16k | [Splash](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-splash-m6-16k.jsonl) | 8 | 8.23 | 16/16 | 40.9 | 48.9 | 15.1 | 1,212 | 110 | 0.933 | 117 |
| M6 16k | Splash | 16 | 7.01 | 32/32 | 117.3 | 124.4 | 13.9 | 1,217 | 119 | 0.933 | 274 |
| M6 16k | Splash | 32 | 6.82 | 64/64 | 240.2 | 249.8 | 13.7 | 1,218 | 121 | 0.933 | 563 |
| M5 Pro 16k | [inferd](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-inferd-m5p-16k.jsonl) | 8 | 13.51 | 16/16 | 10.6 | 32.3 | 30.3 | 1,224 | 134 | 0.933 | 71 |
| M5 Pro 16k | inferd | 16 | 14.26 | 32/32 | 17.6 | 60.9 | 30.1 | 1,215 | 127 | 0.933 | 135 |
| M5 Pro 16k | inferd | 32 | 14.05 | 64/64 | 20.7 | 119.9 | 32.6 | 1,225 | 139 | 0.933 | 273 |
| M5 Pro 16k | inferd | 64 | 13.72 | 128/128 | 149.8 | 243.4 | 30.4 | 1,224 | 133 | 0.933 | 560 |
| M5 Pro 16k | [Splash](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-splash-m5p-16k.jsonl) | 8 | 11.90 | 16/16 | 28.2 | 36.1 | 24.2 | 1,211 | 122 | 0.933 | 81 |
| M5 Pro 16k | Splash | 16 | 12.01 | 32/32 | 64.0 | 69.1 | 27.5 | 1,221 | 137 | 0.933 | 160 |
| M5 Pro 16k | Splash | 32 | 11.91 | 64/64 | 126.7 | 133.9 | 29.2 | 1,226 | 147 | 0.932 | 322 |
| M5 Pro 16k | Splash | 64 | 11.96 | 64/96 (32 × HTTP 503) | 124.8 | 132.8 | 28.3 | 1,228 | 142 | 0.932 | 321 |
| M5 Pro 32k | [inferd](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-inferd-m5p-32k.jsonl) | 8 | 11.31 | 16/16 | 12.8 | 36.3 | 31.5 | 1,252 | 167 | 0.964 | 85 |
| M5 Pro 32k | inferd | 16 | 12.76 | 32/32 | 20.1 | 73.5 | 24.7 | 1,226 | 116 | 0.965 | 150 |
| M5 Pro 32k | inferd | 32 | 11.03 | 64/64 | 65.5 | 149.2 | 27.1 | 1,241 | 147 | 0.964 | 348 |
| M5 Pro 32k | [Splash](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-splash-m5p-32k.jsonl) | 8 | 10.58 | 16/16 | 31.9 | 36.2 | 23.3 | 1,208 | 132 | 0.965 | 91 |
| M5 Pro 32k | Splash | 16 | 10.49 | 32/32 | 70.4 | 76.8 | 24.3 | 1,212 | 139 | 0.965 | 183 |
| M5 Pro 32k | Splash | 32 | 10.33 | 64/64 | 149.9 | 161.7 | 22.9 | 1,210 | 133 | 0.965 | 372 |

Reading the latencies: inferd's median TTFT is lower than Splash's at every size (it admits every agent it has memory
for and decodes them together), while Splash's turn latency is close to its TTFT (a request waits, then decodes fast
on one of a few lanes). With 64 agents on a 32 GB M6 both engines take over 5 minutes per turn: the fleet is simply
larger than the machine.

### (a3) Side runs from the same night

| Run | Result | Raw |
|---|---|---|
| M5 Pro 16k, drafter vocabulary cut off (`DRAFT_VOCAB=0`) vs on | 12.95 / 14.04 / 14.36 turns/min at 8 / 16 / 32 agents vs 13.51 / 14.26 / 14.05: inside run-to-run noise | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/a64-inferdnocut-m5p-16k.jsonl) |
| M6 8k, Neural Engine split only for steps of ≥ 1,024 rows (8 agents) | 10.88 turns/min (GPU alone 9.67). The split for steps of ≥ 512 rows gave 6.42 (the study log, "Split only for big steps"); its raw row is not in this repo | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferdane24min1024-m6-8k.jsonl) |
| M6 8k, label `inferdres` | **Failed run**: all 8 turns returned no content (prompt counted, 0 completion tokens). Not described in the study log; excluded from every table | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/a64-inferdres-m6-8k.jsonl) |

### (a3b) The Neural Engine prefill sweep behind the M6 split

![Neural Engine prefill sweep](img/ane-prefill.svg)

`decode_test prefill`, 8k prompt in 1,024-token chunks, no server, by the number of 512-channel FFN units (of 34) on
the Neural Engine (`aneprefill.sh` (lab script, not published), 1 Nov, one run per point):

| Units on the Neural Engine | 0 (GPU alone) | 6 | 10 | 12 | 14 | 16 | 18 | 20 | 24 | Raw |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Mac mini M6, prefill tok/s | 259 | – | – | 295 | – | 309 | – | 320 | **335** (+29%) | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m6/ane-prefill.log) |
| Mac mini M5 Pro, prefill tok/s | 475 | 462 | 474 | – | **488** (+3%) | – | 476 | – | – | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/night/m5p/ane-prefill.log) |

The M6 curve was still rising at 24 units (the largest tried). In the server the split shortened the M6's 8k fleet
prime from 31.2 to 25.5 s (+23%) once a residency set kept the GPU's memory wired; the M5 Pro's +3% was too small to
pursue, so its fleets ran on the GPU alone. See [MACHINES.md](MACHINES.md) for why the two machines differ.

### (a4) How the mini fleets got here (earlier builds, 16k, cells N:K)

These cells come from the study log only (their raw files stayed on the minis and are not in this repo). They used
the earlier 5-cell layout (4:4, 8:8, 8:4, 16:16, 16:4) and 3 rounds, so they are not comparable with (a1). Splash
references in brackets are from an earlier Splash run on the same box.

| Build (date) | M5 Pro 4:4 / 8:8 / 8:4 / 16:16 / 16:4 | M6 4:4 / 8:8 / 8:4 / 16:16 / 16:4 | Source |
|---|---|---|---|
| no SSD tier (30 Oct) | 13.2 / 10.9 / – / 2.3 (16 agents) | 5.2 / 0.85 / – / 0.79 | the study log, "attn_mpp" section |
| v3, SSD tier (30 Oct) | 12.6 / 13.1 / 13.5 / **5.3** / 11.8 (Splash 14.4 / 15.5 / 14.5 / 14.4 / 14.6) | 7.0 / 5.7 / 5.5 / 6.8 / 6.5 (Splash 8.8 / 8.5 / 9.4 / 8.9 / 9.1) | the study log, "Agent fleets (2026-10-30 evening)" |
| v6, final fixes (31 Oct) | 14.32 / 13.92 / 13.35 / **14.23** / 12.99 | 8.7 / 7.7 / 7.59 / 7.97 / 7.73 | the study log, "Mac minis, final build" |

The 16:16 cliffs were fixed by three changes: spilling snapshots from inner trie nodes, not evicting the snapshot just
restored, and KV-budget admission (the study log, the three "Diagnosed" sections of 30–31 Oct). Across builds compare
generated tok/s, not turns per minute: 8-bit attention changed the greedy text and its length (the study log, "Minis on the
head-plane build").

---

## (b) Mac Studio M5 Ultra vs other engines

**Engines on the Studio** (Mac Studio M5 Ultra, 80-core GPU, 256 GB), all Qwen3.8-27B 4-bit + DFlash2, same harness,
one engine at a time:

| Engine | Version | Notes |
|---|---|---|
| inferd | builds of 30 Oct – 1 Nov (labelled below) | bf16 KV until 31 Oct, 8-bit KV since |
| Splash | 1.5.0 | Serves ~4–8 agents at a time and queues the rest; INT8 KV by default |
| Kapitsa | 0.2.24 | Stopped where it had already collapsed |
| mlx-serve | 26.10.2 | Stopped where it had already collapsed |

**inferd builds in the tables:** `inferd10` = the 31 Oct milestone (8-bit KV, reworked verify attention, self-tuning
draft block); "0.1.0 re-run" = cells re-run on the 0.1.0 release build (31 Oct evening: KV blocks in aligned groups,
two attention threadgroups per core for one long sequence) on a server that had already run other fleets, from
[inferd11](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd11-agents.jsonl) and [inferd12](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd12-agents.jsonl);
`inferd14` = the full sweep of 1 Nov 02:24–05:20 on the current dev build (drafter vocabulary cut off, `lane4` off).

### (b1) Agents on the Studio (conc.py follow-ups)

![Agents at 16k](img/studio-agents-16k.svg)

![Agents at 32k](img/studio-agents-32k.svg)

![Agents at 64k](img/studio-agents-64k.svg)

![Agents at 128k](img/studio-agents-128k.svg)

![Agents at 256k](img/studio-agents-256k.svg)

**Total tok/s** (end to end, 512 tokens per agent). Bold = best Studio engine in the row. A dash means not run.

| Ctx | N | inferd10 (31 Oct) | 0.1.0 re-run | inferd14 (1 Nov) | Splash 1.5.0 | Kapitsa 0.2.24 | mlx-serve 26.10.2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 16k | 1 | 147 | 142 | 136 | 172 | 172 | **200** |
| 16k | 4 | 366 | – | **373** | 354 | 171 | 137 |
| 16k | 8 | **485** | – | 480 | 369 | 179 | 70.5 |
| 16k | 16 | 563 | – | **568** | 369 | 72.6 | – |
| 16k | 32 | 599 | 603 | **607** | – | – | – |
| 32k | 1 | 150 | – | **156** | 148 | – | – |
| 32k | 4 | **405** | – | 337 | 321 | – | – |
| 32k | 8 | **465** | – | 454 | 390 | – | – |
| 32k | 16 | 504 | **518** | 517 | 354 | – | – |
| 32k | 32 | 549 | – | **561** | – | – | – |
| 64k | 1 | 139 | 146 | 121 | 147 | **148** | 131 |
| 64k | 4 | **323** | – | 320 | 292 | 108 | 14.0 |
| 64k | 8 | 362 | – | **369** | 311 | 9.2 | 10.9 |
| 64k | 16 | **390** | – | 384 | 300 | – | – |
| 64k | 32 | **430** | – | 424 | 311 | – | – |
| 128k | 1 | 146 | – | **155** | 149 | – | – |
| 128k | 4 | 241 | **270** | 225 | 265 | – | – |
| 128k | 8 | 265 | **291** | 273 | 268 | – | – |
| 128k | 16 | 292 | – | **293** | 266 | – | – |
| 256k | 1 | 95.3 | 111 ⁴ | 101 | **132** | – | – |
| 256k | 4 | **190** | – | 186 | 187 | – | – |
| 256k | 8 | 187 | – | – | – | – | – |

⁴ inferd12; the same build's other 256k × 1 run gave 102 ([inferd11](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd11-agents.jsonl)).

Raw: [inferd10](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd10-agents.jsonl), [inferd11](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd11-agents.jsonl),
[inferd12](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd12-agents.jsonl), [inferd14](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd14-agents.jsonl),
[Splash](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/splash-agents.jsonl), [Kapitsa](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/kapitsa-agents.jsonl),
[mlx-serve](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/mlxserve-agents.jsonl).
Dates: Splash/Kapitsa/mlx-serve 30 Oct 2026 (01:34–11:11 CET); inferd10 31 Oct 13:10–17:00; inferd11/12 31 Oct
20:14–21:07; inferd14 1 Nov 02:24–05:20.

**Worst time to first token (s)** for the same cells:

| Ctx | N | inferd10 | inferd14 | Splash | Kapitsa | mlx-serve |
|---|---:|---:|---:|---:|---:|---:|
| 16k | 8 | 0.7 | 0.7 | 6.4 | 1.2 | 43.1 |
| 16k | 16 | 1.3 | 1.3 | 17.2 | 73.6 | – |
| 16k | 32 | 2.6 | 2.7 | – | – | – |
| 32k | 16 | 1.7 | 1.7 | 18.1 | – | – |
| 64k | 8 | 1.0 | 1.0 | 8.0 | 396 | 372 |
| 64k | 16 | 2.3 | 2.3 | 22.2 | – | – |
| 64k | 32 | 4.4 | 4.8 | 48.9 | – | – |
| 128k | 16 | 3.5 | 3.6 | 25.0 | – | – |

**Last agent done (s)**, the wall time of the cell:

| Ctx × N | inferd10 | inferd14 | Splash |
|---|---:|---:|---:|
| 16k × 16 | 14.6 | 14.4 | 22.2 |
| 32k × 16 | 16.2 | 15.8 | 23.1 |
| 64k × 16 | 21.0 | 21.4 | 27.3 |
| 64k × 32 | 38.1 | 38.6 | 52.7 |
| 128k × 8 | 15.5 | 15.0 | 15.3 |
| 128k × 16 | 28.1 | 28.0 | 30.8 |
| 256k × 4 | 10.8 | 11.0 | 10.9 |

Why the shapes differ: Splash's multi-agent cells have `overlap` 0 from 8 agents up (it runs a few agents at full
speed, ~70–110 tok/s each, and queues the rest), so its total flattens at ~265–390 tok/s while worst TTFT grows to
17–49 s. inferd decodes every admitted agent in the same step; per-agent speed falls (21 tok/s each at 16k × 32) but
total throughput keeps rising and TTFT stays at 1–5 s. Kapitsa and mlx-serve collapse by 8–16 agents (re-prefill,
cache eviction or one-at-a-time service).

**Long-uptime slowdown.** The 128k × 4 cell measured 241 (milestone), 270 (0.1.0), 225 (inferd14, at the end of a
21-cell sweep) and 256 / 249 on a freshly started server
([inferd14r](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd14r-agents.jsonl)). The KV-page fragmentation fix (aligned groups of 4)
recovered most of it on 31 Oct (`decode_test` with scattered pages: +10–14% per step at 128k–256k), but some slowdown
after hours of runs remains, cause not yet found (the study log, "Overnight agent-fleet results").

### (b2) inferd's own progression on the Studio (16k and 64k, total tok/s)

| Build (date) | 16k × 1 / 8 / 16 / 32 | 64k × 1 / 8 / 32 | Raw |
|---|---|---|---|
| inferd, before the drafter fix (30 Oct 04:02) | 110 / 372 / 467 / 521 | 90.4 / 259 / 324 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd-agents.jsonl) |
| inferd2, 16-row W4A8 tiles, tile-aware block (30 Oct 06:28) | 110 / 405 / 487 / 536 | – | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd2-agents.jsonl) |
| inferd3, after block-8 fix, evening (30 Oct 15:46) | 135 / 451 / 515 / 506 | 116 / 289 / – | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd3-agents.jsonl) |
| inferd10, milestone (31 Oct 13:10) | 147 / 485 / 563 / 599 | 139 / 362 / 430 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd10-agents.jsonl) |
| inferd14, current (1 Nov 02:24) | 136 / 480 / 568 / 607 | 121 / 369 / 424 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd14-agents.jsonl) |

Targeted A/B runs (smoke, single cells):

| A/B | Result (total tok/s) | Raw |
|---|---|---|
| 128k × 8 follow-ups, bf16 KV vs 8-bit KV (31 Oct morning) | 220 (last done 18.6 s) vs 239 (17.1 s); Splash 268 (15.3 s) | [bf16](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd7-agents.jsonl), [KV8](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd7kv8-agents.jsonl) |
| Self-tuning draft block off vs on (31 Oct) | 32k × 8: 449 vs 447; 32k × 16: 519 vs 512; 128k × 8: 263 vs **289** | [off](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd8-auto0-agents.jsonl), [on](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd8-auto1-agents.jsonl) |
| KV allocator after a full pool (30 Oct night) | 64k × 4 273, × 8 310; 128k × 4 228 (fragmented pool before the fix, [inferd4](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd4-agents.jsonl): 241, 262 and 208) | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd5-agents.jsonl) |
| `lane4` kernel off vs on (1 Nov) | 16k × 1 147 vs 125; 16k × 8 489 vs 488; 64k × 1 166 vs 129; 128k × 1 151 vs 107 | [off](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd13n-agents.jsonl), [on](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd13-agents.jsonl) |
| Drafter vocabulary cut off vs on (1 Nov) | 16k × 1 150.5 vs 143.0; 64k × 1 156.6 vs 144.7; 16k × 8 474.6 vs 477.7 | [off](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd14v0-agents.jsonl), [on](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd14v98304-agents.jsonl) |

### (b3) Single-stream sweep (speed.py)

![Single-stream decode](img/studio-sweep-decode.svg)

![Single-stream prefill](img/studio-sweep-prefill.svg)

Median of 2 cold runs, 512 tokens out. Decode tok/s / prefill tok/s / TTFT s:

| Prompt | inferd (31 Oct, inferd6) | inferd (30 Oct, before the drafter fix) | Splash 1.5.0 | Kapitsa 0.2.24 | mlx-serve 26.10.2 |
|---|---|---|---|---|---|
| 8k | 191 / 1,455 / 5.9 | 118 / 1,778 / 4.6 | 219 / 2,070 / 4.0 | 214 / 1,601 / 5.1 | **224 / 1,962 / 4.2** |
| 16k | 173 / 1,730 / 9.5 | 114 / 1,728 / 9.5 | 191 / **2,012** / 8.1 | 200 / 1,718 / 9.5 | **209** / 1,878 / 8.7 |
| 32k | 160 / 1,616 / 20.3 | 106 / 1,612 / 20.3 | 190 / **1,845** / 17.8 | 188 / 1,573 / 20.8 | **191** / 1,731 / 18.9 |
| 64k | 149 / 1,371 / 47.9 | 95 / 1,414 / 46.4 | **171 / 1,584 / 41.4** | 154 / 1,329 / 49.4 | 161 / 1,463 / 44.9 |
| 128k | 127 / 1,021 / 129 | 78 / 1,144 / 116 | **153 / 1,217 / 109** | – | 124 / 1,095 / 121 |
| 256k | 100 / 769 / 329 (0.1.0 build: 112 / 767 / 330) | 67 / 844 / 300 | **125 / 847 / 298** | – | – |

Raw: [inferd6](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd6-sweep.jsonl), [inferd10 256k](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd10-sweep.jsonl),
[inferd 30 Oct](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd-sweep.jsonl), [Splash](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/splash-sweep.jsonl),
[Kapitsa](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/kapitsa-sweep.jsonl), [mlx-serve](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/mlxserve-sweep.jsonl).
Not used: [inferd9-sweep](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/cmp/inferd9-sweep.jsonl) (31 Oct, invalid: the QMST drafter bug; the copy
in `results/cmp/` is renamed `.invalid-qmst-bug`).

Single-stream decode is 10–20% behind Splash at every length, with the same fall-off. Prefill trails Splash by 9–16%
from 16k to 256k and by about 30% at 8k; inferd's prefill at 8k and 128k is also lower on 31 Oct than on 30 Oct (1,455
vs 1,778 at 8k; 1,021 vs 1,144 at 128k), a regression noted but not yet explained (the study log, "2026-10-31 morning").

### (b5) Shared-prefix fleets (Studio)

N agents on one shared document (nonce per run): a fan-out (all first turns at once), then 2 rounds of ~1k-token
turns. [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/shared.jsonl), 30 Oct.

| Cell | Engine | Fan-out wall s | Fan-out cached tokens | Turns/min | Turn TTFT median s |
|---|---|---:|---:|---:|---:|
| 32k × 8 | inferd, before fan-out sharing | 188.8 | 0 of 283k | 37.0 | 2.37 |
| 32k × 8 | inferd, fan-out sharing | 24.6 | 247k of 283k | **37.8** | **2.44** |
| 32k × 8 | Splash 1.5.0 | **22.9** | 247k of 283k | 33.8 | 6.15 |
| 64k × 16 | inferd, fan-out sharing | 59.3 | 1.07M of 1.14M | 26.8 | **5.36** |
| 64k × 16 | inferd, cascade attention on / off | 59.3 / 59.4 | 1.07M | 27.4 / 30.8 | 5.83 / 4.21 |
| 64k × 16 | Splash 1.5.0 | **53.8** | 1.07M of 1.14M | 26.1 | 27.5 |

Cascade attention was correct but slower in step timings, and is off by default (the study log, "Agent fleets (2026-10-30
evening)").

### (b6) Memory on the Studio

Peak wired memory while each engine ran the head-to-head, from the 2 s samples:

| Engine | Peak wired GiB | Raw | Note |
|---|---:|---|---|
| inferd (30 Oct) | 198.1 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd-mem.tsv) | Mostly a pre-allocated 140 GiB KV pool (bf16 at the time: ~2.2–2.3M tokens; 8-bit KV since 31 Oct: ~4.5M) |
| Splash 1.5.0 | 211.4 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/splash-mem.tsv) | the study log and the 30 Oct report say 224; the raw file's maximum is 211.4 (see caveats) |
| Kapitsa 0.2.24 | 56.9 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/kapitsa-mem.tsv) | Runs out of concurrency rather than memory |
| mlx-serve 26.10.2 | 67.6 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/mlxserve-mem.tsv) | Same |

### (b7) Earlier baselines (other studies, context only)

The study started from numbers measured in earlier, separate studies on the same Studio (the study log,
"Starting point"). Their raw data is not in this repo and the harness settings differ, so they are context only:

| Model | Machine, engine | 1 stream tok/s | Best multi-user total | How it fails |
|---|---|---:|---:|---|
| 27B 4-bit | Studio, Splash + DFlash2 (older version) | 200 | 404 at N=4 and N=16 | batches ~4 and queues the rest |
| 27B 4-bit | Studio, mlx-serve | 77 | 412 at N=16 | DFlash turns itself off under load |
| Flash-Next 4-bit | Studio, oMLX, MTP off | 155–170 (MTP on) | 269 (16 × 16k follow-ups) | memory guard at 16 × 64k; MTPLX cannot batch |

---

## (c) The mlx.fast competition figures (third party)

The mlx.fast challenge is a public competition run around the TensorFold engine's
Qwen3.8-27B track. **The leaderboard figures below are the organisers' published numbers, not ours**, copied into
the study log and the comparison report on the dates shown; we did not re-measure them.

Scored regime (as published): batch 1, a ~1,065-token "longcopy" prompt given as raw token ids, 128 decode steps after
a seed window, score = (decode gain)^0.75 × (prefill gain)^0.25 against a live TensorFold control, on an M5 Max.

| Track (published leaderboard, 2026-10-31) | Hardware | Baseline decode | Leader decode | Leader prefill | Leader score |
|---|---|---:|---:|---:|---:|
| mlx.fast | M5 Max | 30.5 tok/s | 59.2 tok/s | 1,140 tok/s | +56.3% |

On 2026-11-01 the organisers' list of 28 promoted mlx.fast entries showed scores from 1.233 to 1.669 (the study log,
"Lessons from the mlx.fast competition"). That is a later snapshot than the table, which is why its top score is
higher than +56.3%.

**inferd on the same prompt (ours, not a competition entry).** The challenge's own prompt tokens and model pair
(TensorFold's Qwen3.8-27B MLX 4-bit, z-lab DFlash2) through inferd's socket with
[`bench/tfprompt.py`](../bench/tfprompt.py) on the MacBook Pro M5 Max, 3 runs, a random leading token per run so the
prefix cache cannot help ([raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/tfprompt-m5max.jsonl), 31 Oct):

| Metric | Median | Range |
|---|---:|---|
| Decode over the first 128 tokens | 51.6 tok/s | 48.7–62.3 |
| Decode over 512 tokens | 85.9 tok/s | 84.2–93.5 |
| Prefill (1,066 tokens) | 955 tok/s | 771–956 |

This is not the challenge harness and its output was not checked against the challenge's correctness goldens, so it
is not comparable with the scores. For reference, the TensorFold baseline measured locally on the same M5 Max gave 61.8
tok/s decode (1,023-step window) and 1,115 prefill (the study log). The laptop numbers carry the M5 Max caveat in
[MACHINES.md](MACHINES.md) (often on battery, throttling).

What we took from reading the entries: one kernel layout (`lane4`, weights repacked into contiguous per-tile groups,
bf16 activations straight into the tensor units) made 3–16-row steps 12–15% faster on the M5 Max but was slower on the
M5 Ultra end to end (see (b2)); it is off by default.

---

## (d) Coding benchmark: languages-benchmark v1

The Incept5-AI languages-benchmark v1: 8 challenges × 6 languages = 48 tests, graded by the benchmark's own
`bench.py` (unmodified), run and graded on the Mac Studio M5 Ultra. Settings for every run: Qwen3.8-27B 4-bit, thinking
on, effort medium, 32k token cap, 32 tests in flight, the repo's Qwen sampling (temperature 0.6, top-p 0.95, top-k 20).
Raw: [results/code/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/).

| Run | Engine | Score /48 | Pass first try | Hit cap | Errors | Minutes | Total tok/s | Per-request tok/s (median) | Raw |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| r1 | inferd 0.1.1 | 37.5 | 34 | 0 | 0 | 5.2 | 659 | 26.7 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-inferd011-medium-32k-r1.json) |
| r2 | inferd 0.1.1 | 39.5 | 35 | 0 | 0 | 5.5 | 637 | 28.0 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-inferd011-medium-32k-r2.json) |
| r3 | inferd 0.1.1 | 43.5 | 41 | 0 | 0 | 4.4 | 716 | 27.9 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-inferd011-medium-32k-r3.json) |
| r1 | inferd 0.1.0 | 41.5 | 39 | 0 | 0 | 8.7 | 367 | 20.4 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-inferd-medium-32k-r1.json) |
| r2 | inferd 0.1.0 | 45.5 | 45 | 0 | 0 | 9.2 | 326 | 20.4 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-inferd-medium-32k-r2.json) |
| r3 | inferd 0.1.0 | 40.5 | 38 | 0 | 0 | 14.0 | 265 | 20.4 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-inferd-medium-32k-r3.json) |
| r1 | inferd, **8-bit** weights, 16 in flight, 64k window | 43.5 | 41 | 0 | 0 | 6.7 | 480 | 42.4 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-8bit-fn5-medium-32k-w64k-w16-r1.json) |
| r2 | inferd, **8-bit** weights, 16 in flight, 64k window | 44.0 | 42 | 0 | 0 | 4.8 | 558 | 41.7 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-8bit-fn5-medium-32k-w64k-w16-r2.json) |
| r3 | inferd, **8-bit** weights, 16 in flight, 64k window | 43.0 | 39 | 0 | 0 | 6.6 | 472 | 38.2 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-q27-8bit-fn5-medium-32k-w64k-w16-r3.json) |
| b-r1 | inferd, **Qwen3.8-Flash-Next** oQ4e + MTP + QSA, 16 in flight, 64k window | 45.5 | 43 | 0 | 0 | 3.5 | 523 | 36.1 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-fn-oq4e-final-medium-32k-w16-b-r1.json) |
| b-r2 | inferd, **Qwen3.8-Flash-Next** oQ4e + MTP + QSA, 16 in flight, 64k window | 44.5 | 42 | 0 | 0 | 3.9 | 519 | 36.0 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-fn-oq4e-final-medium-32k-w16-b-r2.json) |
| r0 | inferd, **Qwen3.8-Flash-Next** oQ4e + MTP + QSA, 16 in flight, 64k window | 45.5 | 45 | 0 | 0 | 3.5 | 525 | 36.0 | [raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v1-v1-fn-oq4e-final-medium-32k-w16.json) |
| r1–r3 | Splash 1.3.2 (the benchmark repo's published runs, same settings, same Studio) | 41.5 / 43.0 / 41.5 | 39 / 40 / 38 | 0 | 0 | 6.6–6.8 | 499–506 | 129–131 | the benchmark repo ⁵ |

⁵ The Splash runs are the benchmark repository's published example files; they are not copied into this repo, so the
link is to the report that embeds them. In-flight count was not recorded for them.

| Engine | Mean score /48 (range) | Minutes per run |
|---|---|---|
| inferd 0.1.1 (speculative sampling) | 40.2 (37.5–43.5) | 4.4–5.5 |
| inferd 0.1.0 (sampled requests decoded without speculation) | 42.5 (40.5–45.5) | 8.7–14.0 |
| Splash 1.3.2 | 42.0 (41.5–43.0) | 6.6–6.8 |
| inferd, Qwen3.8-27B **8-bit** (1 Nov, fused build, 16 in flight) | **43.5** (43.0–44.0) | 4.8–6.7 |
| inferd, **Qwen3.8-Flash-Next** oQ4e (2 Nov final build, 16 in flight) | **45.2** (44.5–45.5) | 3.5–3.9 |

- **Quality.** The three ranges overlap and the run-to-run spread is about ±3 points, so three runs per engine cannot
  separate them. A distribution check of speculative sampling (400 samples, temperature 1, top-k 16) matched plain
  sampling within noise (the study log, "0.1.1: speculative sampling").
- **Speed.** 0.1.0 speculated only greedy requests, so this sampled benchmark ran at ~20 tok/s per request and a run
  ended with its longest tests decoding alone (slowest attempt 431–553 s). 0.1.1 drafts and verifies sampled requests
  with exact speculative sampling: runs take 4.4–5.5 minutes against Splash's ~6.7.
- **8-bit weights (1 Nov 2026).** mlx-community Qwen3.8-27B 8-bit, DFlash2, same settings except 16 tests in flight
  and a 64k server window (32k output cap). The highest mean so far and the tightest spread, but still within the ±3
  noise of the 4-bit runs. A first attempt with a 32k window lost 3–6 feedback rounds per run to "context too long"
  (prompt + answer + 31k cap > 32k) and is not quoted ([log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/code48.log)).
- **v2 (120 tests), Qwen3.8-Flash-Next (2 Nov final build):** 62.0/120 at the 32k cap (48 tests capped, 0 errors,
  130 min, 16 in flight), **69.5/120** after re-running the 35 eligible capped tests at a 64k budget (9 still capped;
  [run](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v2-v2-fn-oq4e-final-medium-32k-w16.json),
  [re-run](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/code/v2-v2-fn-oq4e-final-medium-32k-w16-rerun64k.json)). Qwen3.8-27B 4-bit on the M5 Pro (v2,
  32k cap): 30.5/120 with 88 tests capped, so the 27B needs the 64k re-run before it can be compared.
- **Not run:** the 120-test v2 suite on inferd ([log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/code-v2.log) shows two starts and no result
  file). The three additional 0.1.1 v1 runs mentioned in the report are not in this repo.

---

**Same-day comparison behind the website's coding figure (2 November):** inferd default 43.7 (42.5 / 43.5 / 45.0) vs
Splash 1.5.0 41.8 (39.5 / 41.5 / 44.5), level within run-to-run noise; raw result files and the ablation arms:
[results/quality-2026-11-02/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/quality-2026-11-02/README.md).

## (e) Other models

Smoke ports, **not tuned, no drafters** (speculation off), all matching mlx_lm's logits (top-1 agreement, cosine ≥
0.9997). Same `Qwen35` model class with per-family attention shapes. Harness: `models_smoke.sh` (lab script, not published)
on the minis (speed.py 1 rep per size, conc.py follow-ups at 32k × 1 / 8 / 16, 512 tokens); on the Studio speed.py had
2 reps. All 1 Nov 2026.

| Model | Checkpoint type | Notes |
|---|---|---|
| Qwen3.5-9B | same hybrid (GDN + gated attention) as the 27B | GQ 4; the NAX verify-attention kernels are GQ 6 only, so they are off |
| Qwen3.6-35B-A3B | MoE (`qwen3_5_moe`), top-8 + shared expert | Per-row expert GEMV below 128 routed rows, sorted gather GEMM above |
| Muse Glimmer 30B | sliding window 2,048, NoPE global layers, softcap 20 | — |
| Gemma-4-31B | sliding + global layers (Dh 256 / 512), softcap 30 | **bf16 KV only** (8-bit KV breaks it: KL 1.96 on a repetition prompt); ~900 KB of KV per token, so few agents fit |

### (e1) Mac Studio M5 Ultra

![Other models, single-user decode](img/models-studio-decode.svg)

![Other models, 16 agents](img/models-studio-agents.svg)

| Model | Decode tok/s, 0.5k / 32k | Prefill tok/s, 4k / 32k | 32k agents ×1 / ×8 / ×16, total tok/s | ×16 per stream | ×16 TTFT median | Raw |
|---|---|---|---|---:|---:|---|
| Qwen3.5-9B | 136 / 115 | 5,877 / 5,216 | 117 / 480 / 656 | 45 | 1.2 s | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/speed-q9.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/conc-q9.jsonl) |
| Qwen3.6-35B-A3B | 154 / 136 | 7,163 / 6,858 ⁶ | 138 / 414 / 547 | 38 | 1.5 s | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/speed-q35moe.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/conc-q35moe.jsonl) |
| Muse Glimmer 30B | 44 / 40 | 1,852 / 1,874 | 39 / 155 / 229 | 16 | 4.2 s | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/speed-glimmer.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/conc-glimmer.jsonl) |
| Gemma-4-31B (bf16 KV) | 28 / 20 | 1,493 / 1,155 | 18 / 37 (×4) / – ; 8k × 16: 124 | 9.4 (8k) | 11.8 s (8k) | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/speed-gemma31.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/conc-gemma31.jsonl) |

Agent rows use the final run of each model in the file (`q9-fix`, `q35moe-fix`, `glimmer-fix`; Gemma's only run).
⁶ The Qwen3.6-35B-A3B speed file holds two sessions: the first (`q35moe-inferd`, 10:39) prefilled at ~1,960 / ~1,870
tok/s, before the sorted expert GEMM; the second (`q35moe-inferd2`, 11:15) at 7,163 / 6,858. The table uses the second.
Its agent rows also improved across three sessions (16 agents: 379 → 417 → 547 tok/s). Gemma at 32k is capped at ~5
agents by its bf16 KV (a 160 GiB pool holds ~0.2M tokens), so its multi-agent row is 4 agents at 32k and 8 / 16 agents
at 8k.

### (e2) Mac minis

![Other models by machine](img/models-machines-decode.svg)

Single run per cell. Decode tok/s at 0.5k / 4k / 32k; prefill tok/s at 4k / 32k; conc.py at 32k, total tok/s.

| Machine | Model | Decode 0.5k / 4k / 32k | Prefill 4k / 32k | 32k × 1 / × 8 / × 16 | Raw |
|---|---|---|---|---|---|
| M5 Pro | Qwen3.5-9B | 52.8 / 52.5 / 46.5 | 1,670 / 1,355 | 45.9 / 170 / 223 | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/speed-q9-m5-pro.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/conc-q9-m5-pro.jsonl) |
| M5 Pro | Qwen3.6-35B-A3B | 112.5 / 111.0 / 78.2 | 2,460 / 2,264 | 75.6 / 137 / 57.4 ⁷ | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/speed-q35moe-m5-pro.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/conc-q35moe-m5-pro.jsonl) |
| M5 Pro | Qwen3.6-35B-A3B, re-run `s48` ⁸ | 112.2 / 111.4 / 78.8 | 2,988 / 2,277 | – / – / 174 | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/speed-q35moe-m5-pro-s48.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/conc-q35moe-m5-pro-s48.jsonl) |
| M5 Pro | Muse Glimmer 30B | 16.1 / 16.0 / 14.1 | 419 / 404 | 13.8 / 58.9 / 14.3 ⁷ | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/speed-glimmer-m5-pro.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/conc-glimmer-m5-pro.jsonl) |
| M5 Pro | Gemma-4-31B (bf16 KV) ⁹ | 9.9 / 9.1 / 7.8 (16k) | 334 / 303 (16k) | 8k: 8.6 (× 1) / 18.1 (× 3) | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/speed-gemma31-m5-pro.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m5-pro/conc-gemma31-m5-pro.jsonl) |
| M6 | Qwen3.5-9B | 31.0 / 30.6 / 27.3 | 1,017 / 850 | 26.9 / 91.1 / 115 | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/speed-q9-m6.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/conc-q9-m6.jsonl) |
| M6 | Qwen3.6-35B-A3B | 79.1 / 82.5 / 56.2 | 1,637 / 1,389 | 53.1 / 92.2 / 28.1 ⁷ | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/speed-q35moe-m6.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/conc-q35moe-m6.jsonl) |
| M6 | Qwen3.6-35B-A3B, re-run `spill` ⁸ | 82.2 / 79.4 / 56.9 | 1,837 / 1,392 | – / 92.7 / 87.2 | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/speed-q35moe-m6-spill.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/conc-q35moe-m6-spill.jsonl) |
| M6 | Muse Glimmer 30B | 9.2 / 9.1 / 8.4 | 248 / 234 | 8.3 / 32.5 / **pending** | [speed](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/speed-glimmer-m6.jsonl), [agents](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m6/conc-glimmer-m6.jsonl) |
| M6 | Gemma-4-31B | not run | not run | not run | 32 GB cannot hold its bf16 KV (≈ 900 KB a token) beside 18 GB of weights |

⁷ **Collapsed 16-agent cells.** These cells have worst TTFTs of 112 s (35B-A3B, M5 Pro), 263 s (35B-A3B, M6) and 503 s
(Glimmer, M5 Pro) against 3–7 s for the cells beside them. Diagnosed 2026-11-01: the prefix cache keeps at most as many
cached prefixes as there are state snapshot slots (`snapshots`, the 5th `run.sh` argument; `models_smoke.sh` used 16
running + 16 snapshots), even for pure-attention models whose slots hold no state. With 16 agents, some agents' 32k
prefixes were evicted and their follow-ups re-prefilled one after another. The M5 Pro's KV pool (2.9M tokens) was not
the limit. Fix in the engine: decouple prefix retention from state slots for models without recurrent state (ROADMAP).
⁹ Gemma-4-31B on the M5 Pro: bf16 KV (≈ 900 KB a token) leaves room for ~37k tokens, so it ran 0.5k/4k/16k single-user and 1 and 3 agents at 8k, not 32k.
⁸ Re-runs on the same build with more snapshot slots: `s48` = M5 Pro, `RUN=16 SNAPS=48`; `spill` = M6, `RUN=8 SNAPS=24`
with the SSD tier on (`SPILL_DIR`, `SPILL_GIB=64`), because 16 × 32k (0.52M tokens) does not fit the M6's 0.4M-token
pool for this model. Settings from `models_smoke.sh` (lab script, not published) / `mini_queue.sh` invocations recorded in the session.

The 0.5k prefill figures on the minis are single first requests and include start-up effects (e.g. 215 tok/s on the
M6 for Qwen3.6-35B-A3B); they are left out of the table above.

---

### (e3) Qwen3.8-Flash-Next on the Mac Studio (1 Nov 2026)

**Update, 2 Nov 2026: QSA sparse attention implemented, exact past 2k.** Indexer (4 query heads, 1 pooled key per
4 tokens, relu-weighted scores, top-512 groups per row) per mlx-vlm 0.7.8; index keys live in extra KV planes, so the
prefix cache, preemption and SSD tier carry them. KL vs mlx-vlm: 2k (dense) 0.0223, 8k 0.0160, 32k 0.0202 (R=1),
inside Flash-Next's own short-context band; the selection matches the reference's sparse one, not dense. conc.py 16k
follow-ups: 8 agents 397 → 466 tok/s, 16 agents 507 → 681 (TTFT 4.6 → 1.0 s); single-stream prefill 8–12% slower at
4k–32k. `QSA=0` restores the 2k limit. 27B byte-identical.

**Update, 1 Nov 2026 (night): decode step fused, 172 tok/s single stream with MTP.** Hyper-connections in 2 launches,
MoE in 4 (experts shared by a verify block's rows read once), and a 12-heads-per-KV-head tensor-unit attention kernel:
B=1 step 16.86 → 11.18 ms (1,300 → 698 dispatches), 4-row MTP cycle 25.6 → 16.8 ms, B=16 step 37.3 → 34.1 ms.
speed.py 0.5k / 1k: **172.7 / 171.3 tok/s with MTP** (was 115.5 / 117.8), 91 without (60). conc.py 1k decode tok/s
at 1 / 8 / 16 agents: 168 / 503 / 753 with MTP (117 / 471 / 663). Acceptance 3.49–3.50 tokens per cycle, level with
oMLX on the same prompts (~3.57); the 3.02 below came from an earlier build. oMLX like-for-like: ~200 tok/s (plain step
8.3 ms vs our 11.2). The 27B is byte-identical. The original entry follows.

Exact only for contexts up to 2k tokens (the QSA sparse-attention indexer is not implemented yet). With the model's own
MTP head drafting 3 tokens per cycle (`MTP=1`): **114-118 tok/s single stream** (53.5 without), and conc.py at 1k
**114 / 440 / 637 total tok/s at 1 / 8 / 16 agents** (without MTP 53 / 283 / 413). Acceptance 3.02 tokens per cycle.
Prefill 2,491 tok/s at 1k. Reference points: TensorFold with MTP on a MacBook Pro M5 Max 83-88 tok/s; oMLX with MTP
on the Studio 155-170 single stream. Raw rows: `results/models/studio/*flashnext*`, `*fn-mtp*`. Details: the study log "Flash-Next MTP drafting".

### (e4) Mac mini M4 Pro (lightly tested)

Qwen3.8-27B 4-bit on an M4 Pro (no GPU neural accelerators), fixed build: decode 24.6 tok/s single stream with the
DFlash2 drafter (15.1 without), prefill ~106 tok/s; conc.py at 4k, total decode 19.0 / 55.7 / 60.9 / 65.0 tok/s at
1 / 4 / 8 / 16 agents (no drafter: 14.9 / 20.6 / 39.0 / 73.1). **Not fully tested.** See
[MACHINES.md](MACHINES.md#mac-mini-m4-pro-works-lightly-tested-1-november-2026); raw rows in
[results/models/m4-pro/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/m4-pro/). Invalid (wrong kernels or the drafter bug): `*.prefix-bug.jsonl`,
`speed-m4pro-nodraft.jsonl`, `conc-m4pro-nodraft.jsonl`, `speed-m4pro.jsonl`, `conc-m4pro.jsonl`.

### (e5) Qwen3.8-27B 8-bit (mlx-community) on the Studio and the M5 Pro (1 Nov 2026)

Logits match mlx_lm (top-1 ok, cos ≥ 0.9997 on all four sequences), DFlash2 drafter with 4-bit linears.

| Studio, conc.py follow-ups, total tok/s | 1 agent | 8 | 16 | 32 |
|---|---:|---:|---:|---:|
| 16k, 8-bit | 110 | 442 | 533 | **599** (TTFT 2.5 s) |
| 32k, 8-bit | 101 | 375 | 461 | **516** (TTFT 3.3 s) |
| 32k, 4-bit for comparison | | | 504 | 561 |

Single stream (speed.py, 2 cold reps): 130 / 114 / 111 / 108 tok/s decode and 776 / 1,664 / 1,607 / 1,499 tok/s
prefill at 0.5k / 4k / 16k / 32k. Decode step at 8k: 29.4 / 50.8 / 101.5 ms at B = 1 / 16 / 64 (4-bit 20.1 / 35.3 /
91.3). At fleet scale 8-bit keeps ~92% of 4-bit throughput. Raw rows:
[q27-8bit-conc.jsonl](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/q27-8bit-conc.jsonl) (the `q27-8bit` 16k × 32 row at 19:12 is
**invalid**: a second large model was running on the Studio; use the `q27-8bit-rerun` row) and
[q27-8bit-speed.jsonl](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/models/studio/q27-8bit-speed.jsonl).

Mac mini M5 Pro (64 GB), same checkpoint: logits pass; decode step at B=1 103 ms (4-bit 60 ms). speed.py: 33–39
tok/s decode, 260–430 prefill (4-bit 54–63 and 340–450). 16k fleet, 8 agents: 13.82 turns/min (4-bit 12.72 in the
same session). The 16-agent cells from that session are under investigation (both precisions came in well below the
overnight 4-bit figure) and are not quoted.

### (e6) 8-bit vs bf16 KV accuracy at long context (1 Nov 2026)

`backends/metal/tools/kv_check` prefills a long real text and feeds its last 256 tokens teacher-forced (R=1: decode path;
R=5: verify-attention path), and `kv_ref.py` compares every kept row with mlx_lm (bf16 KV). Qwen3.8-27B 4-bit, two
texts (engine source, docs), mean KL in nats (top-1 agreement 96–100% in every arm):

| Machine, context, path | bf16 KV | 8-bit KV |
|---|---:|---:|
| Studio (M5 Ultra), 8k, decode | 0.00055 | 0.00061 |
| Studio, 32k, decode | 0.00073 | 0.00091 |
| Studio, 8k, verify | 0.00080 | 0.00080 |
| Studio, 32k, verify | 0.00127 | 0.00107 |
| M4 Pro (no neural accelerators; the M1–M4 kernel path), 8k, decode | 0.00094 | 0.00106 |
| M4 Pro, 8k, verify | 0.00104 | 0.00115 |
| M4 Pro, 32k, decode | 0.00169 | 0.00145 |

8-bit KV adds at most ~0.0002 nats, less than bf16's own distance from mlx_lm. Speed on the Studio at 32k: +16% at 16
sequences, +19% at 32 (5–8% at 8k), and twice the tokens per GiB. Gemma-4 is the exception (KL 1.96 with 8-bit KV) and
defaults to bf16.

### (e7) Many users with long prompts released at once (2 Nov 2026)

The shape of a public M3 Ultra comparison (TensorFold on the Mac, published by MiaAI-Lab; Qwen3.8-Flash-Next): N users
released together, each with its own 14,336-token prompt and 6,400 generated tokens. There the Mac prefilled the prompts
one at a time, so the 8th user waited ~9 minutes for a first token and end-to-end throughput fell to 65 tok/s.
inferd prefills in chunks interleaved with decoding and admits by KV budget. Harness: [bench/wall.py](../bench/wall.py)
(distinct prompts, `ignore_eos`, thinking off, greedy); Mac Studio M5 Ultra, one trial per level
([raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall.jsonl), [log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall.log)).

| Model on inferd (Studio) | N | TTFT median | Last user's first token | Decode, all users generating | End-to-end (A_e2e) |
|---|---:|---:|---:|---:|---:|
| Flash-Next oQ4e + MTP, QSA (exact) | 1 | 6.5 s | 6.5 s | 167 tok/s | 143 tok/s |
| | 2 | 8.3 s | 10.6 s | 239 | 198 |
| | 4 | 14.0 s | 21.0 s | 312 | 249 |
| | 8 | 24.8 s | **42.4 s** | **443** | **327** |
| Qwen3.8-27B 4-bit + DFlash2 | 1 | 13.2 s | 13.2 s | 131 | 103 |
| | 4 | 23.2 s | 33.8 s | 587 | 327 |
| | 8 | 42.0 s | **74.5 s** | **694** | **343** |

**Final build of 2 Nov (819c396: QSA, ~4k tok/s Flash-Next prefill, copy drafts and DFlash2 trees for one stream)**,
same harness, one trial per level ([raw](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall-final.jsonl), [log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall-final.log)):

| Model on inferd (Studio) | N | TTFT median | Last user's first token | Decode, all users generating | End-to-end (A_e2e) |
|---|---:|---:|---:|---:|---:|
| Flash-Next oQ4e + MTP + QSA | 1 | 5.7 s | 5.7 s | 190 | 162 |
| | 2 | 6.7 s | 7.4 s | 249 | 218 |
| | 4 | 10.1 s | 15.6 s | 307 | 261 |
| | 8 | 18.7 s | **32.7 s** | 435 | **341** |
| Qwen3.8-27B 4-bit + DFlash2 (tree for one stream) | 1 | 8.9 s | 8.9 s | 233 | 176 |
| | 2 | 13.0 s | 16.7 s | 390 | 247 |
| | 4 | 23.1 s | 33.7 s | 584 | 325 |
| | 8 | 39.9 s | 67.8 s | **702** | **355** |

**TensorFold with its arrival-order prefill (2 Nov, afternoon).** TensorFold 1.2.1 has an opt-in
`TENSORFOLD_PREFILL_POLICY=fcfs` (its PR #1843) that our first TensorFold runs did not use. Re-run with it,
`--parallel 8 --context 32768`, same harness and weights ([log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall-tf-fcfs.log)):

| Flash-Next, Studio | N | Last user's first token | Decode, all generating | End-to-end |
|---|---:|---:|---:|---:|
| inferd (final 2 Nov build) | 2 / 4 / 8 | 7.4 / 15.6 / 32.7 s | 249 / 307 / **435** | 218 / 261 / **341** |
| TensorFold, fcfs, 8,192-token chunks | 2 / 4 / 8 | **6.5 / 13.1 / 26.4 s** | 289 / 354 / 357 | **256 / 305** / 300 |
| TensorFold, fcfs, 2,048-token chunks | 2 / 4 / 8 | 7.2 / 15.2 / 31.6 s | 285 / 349 / 358 | 248 / 281 / 297 |

With it, TensorFold starts every user sooner than inferd (it prefills faster: ~4.9k vs ~4k tok/s) and leads end to end at
2 and 4 users; inferd leads end to end at 8 users (+14%) and on decode with all users generating (+22%). The rows
below are TensorFold's defaults, which serve one prompt at a time.

**Like for like on the Studio (2 Nov 2026): TensorFold 1.2.1 on the same oQ4e Flash-Next weights, same harness.**
Default server (one request at a time) and `--parallel 8 --context 32768` (its concurrent mode; at the default 256k
context the 8 slots don't fit its 70% RAM policy). Raw: [wall-tf.log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall-tf.log),
[wall-tf-par8.log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall-tf-par8.log), rows in [wall.jsonl](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/wall.jsonl).

| Flash-Next oQ4e, Studio | N | Last user's first token | Decode, all users generating | End-to-end (A_e2e) |
|---|---:|---:|---:|---:|
| **inferd** (MTP + QSA) | 1 | 6.5 s | 167 | 143 |
| | 2 | 10.6 s | 239 | 198 |
| | 4 | 21.0 s | 312 | 249 |
| | 8 | **42.4 s** | **443** | **327** |
| TensorFold 1.2.1, default | 1 | **2.9 s** | **233** | **210** |
| | 2 | 33.2 s | (never two at once) | 215 |
| | 4 | 93.1 s | (never two at once) | 209 |
| | 8 | 222.1 s | (never two at once) | 205 |
| TensorFold 1.2.1, `--parallel 8` | 2 | 52.0 s | 293 | 148 |
| | 4 | 130.5 s | 350 | 143 |
| | 8 | 331.8 s | (the first users finish before the last starts) | 124 |

At 8 users inferd's last user waits 42 s against TensorFold's 222 s (serial) or 332 s (parallel), and inferd delivers
1.6× / 2.6× the end-to-end throughput. TensorFold's parallel mode reproduces the published M3 Ultra behaviour (prompts
prefilled one at a time, A_e2e falling with N). A single user is TensorFold's case: 14k prefill in 2.9 s (~4,900
tok/s, vs inferd's ~2,200) and MTP plus context-copy drafting (5.5 tokens per round vs inferd's ~3.5).

Published figures at N = 8 for context (Flash-Next): TensorFold on an M3 Ultra ~550 s to the last first token and 65
tok/s end to end. **Not like for like:** an M5
Ultra (GPU neural accelerators) against an M3 Ultra, our oQ4e checkpoint, one trial against their five, and forced
6,400-token outputs past the natural end (whose text can draft unusually well). The scheduling difference is the
point: on inferd the 8th user waits 42 s, not 9 minutes.

### (e8) Single-stream decode vs TensorFold 1.2.1 (2 Nov 2026)

Studio, Qwen3.8-27B 4-bit, the same DFlash2 drafter weights (z-lab and incoai are byte-identical), greedy, 512 tokens,
identical prompts (fixed run ids, [script](../bench/studio/tf_fixed_prompts.py)). inferd: steady 185–202 tok/s,
5.5 tokens committed per cycle at block 8, ~28 ms per cycle. TensorFold: **bimodal on identical prompts and identical
output** (the same request at 276 and 117 tok/s), mean 216; its fast mode ~275 tok/s drafts ~15.5 tokens per cycle
(block 16, "lanes width=16"; its counters: 21,068 drafted, 8,890 kept over 20 requests) and commits ~7.5 in ~27 ms. The
gap is the block length, not the verify kernels: block-16 drafting is in progress. Raw:
[tfdiag-1.2.1.jsonl](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/tfdiag-1.2.1.jsonl), [tfcmp-1.2.1.jsonl](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/tfcmp-1.2.1.jsonl)
(speed.py's random run ids make three reps per cell too noisy to rank the engines).

**Update (2 Nov morning): block 16, then 16-node tree verification.** The drafter's top-16 per position grows a
best-first tree (up to 4 children per node); verify adds each row's ancestors to attention, GDN follows each node's
parent, and the accepted path's KV is compacted. Used while one greedy request decodes (`TREE=16`, `TREE=0` off).
Studio, 10 fixed prompts, 512 tokens: chain (block 8) 197 → block 16 215 → **tree 231 tok/s**, 7.3 tokens per cycle
(TensorFold's fast mode ~7.5 at ~27 ms per cycle; ours ~31 ms: the 16-row verify GEMMs take 24.7 ms, the remaining
gap). Fleets level (16k ×8 470 → 478, ×16 575 → 567, 3 cells each); logits byte-identical.

## (f) Drafter acceptance

> **Caveat found 1 Nov 2026:** until commit `abdc023` the drafter's input layer overflowed its W4A8 activation scratch
> on large prefill chunks, corrupting the draft context. `spec_test` on the M5 Pro went from 5.67 to 8.12 tokens per
> cycle with the fix. Acceptance and throughput figures below were measured with the bug and are probably
> understated; re-measure on the current build.

DFlash2 drafts a block of tokens (4, 5 or 8) each cycle and the target verifies them in one pass; acceptance is the
mean tokens committed per cycle (accepted drafts plus the bonus token). The engine logs it with `INFERD_DEBUG=1`
("commit N" lines; samples in [results/studio/night3.log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/night3.log)). **Most of the figures below
come from the study log only**: the per-cycle histograms were read from server logs that are not in this repo.

| Date | Setting | Tokens per cycle | Source |
|---|---|---:|---|
| 29 Oct | Block 5, agent follow-up workload (half the cycles accept all 5) | 3.8 | the study log, "DFlash2" |
| 29 Oct | Block 5, code prompt, 4-bit / 8-bit / bf16 target | 4.4 at every precision | the study log, "Weight precisions" |
| 29 Oct | 8-bit checkpoint with a 4-bit embedding lookup in the drafter (bug) | 1.1 | the study log, "Weight precisions" |
| 30 Oct | Block 5 vs block 8, before the drafter-attention fix | 4.02 vs 4.08 | the study log, "Diagnosed 2026-10-30: block 8 was useless" |
| 30 Oct | Splash 1.5 on the same files, block 8 (its own log) | 5.0–5.8 (8k: 5.3–5.5) | the study log, "Splash's single-stream lead is drafter acceptance" |
| 30 Oct | Block 8 after the fix, 2k code prompt (MacBook Pro M5 Max) | 4.28 → **5.68** (44 of 90 cycles accept all 8) | the study log, same section |
| 30 Oct | Drafter linears 4-bit vs 8-bit | 5.71 vs 5.78 | the study log, same section |
| 30 Oct | Studio, 8k single stream, block 8 | 5.28 (132 of 388 cycles accept all 8); 5.34 in a later smoke | the study log, "Studio after the drafter fix", "Closing the gap" |
| 31 Oct | Multi-agent, 128k × 8, blocks 4 / 5 / 8 | ~3.4 / 4.0 / 5.3 | the study log, "2026-10-31 morning" |
| 1 Nov | Studio server, 16k × 1: vocabulary cut off vs on | 4.46 vs 4.15 | the study log, "Lessons from the mlx.fast competition" |
| 1 Nov | Studio server, 64k × 1: vocabulary cut off vs on | 5.14 vs 4.62 | same |
| 1 Nov | Studio server, the competition prompt | 5.5–6.0 (with or without the cut) | same |

Notes:

- The self-tuning chooser (`SPEC_AUTO`, default on) picks block 4, 5 or 8 per load regime (decoders × context) from
  measured step times and acceptance. The step timings behind it (the study log, "Block size by regime"): block 8 wins
  for 8 agents from 64k and ties at 16k; 16 agents want block 4 at 16k and block 8 at 128k.
- `spec_test` reports ~1.01 tokens per cycle on short chat prompts and ~2.5 on the competition prompt; that is the
  tool, not the engine. Measure acceptance through the server.
- Sampled requests (0.1.1) use the same drafter with speculative sampling from each verify row's top 16. Since
  2026-11-04 that path keeps 64 candidates and is exact for top-k 1–64 and for top-p with top-k off (rows whose nucleus
  does not fit are sampled on the host); other settings decode one token per step unless the request opts into
  truncation. Results recorded before then with top-k 0 or 20 ran truncated to 16 on speculative steps.

---

## (g) Merge of 2 November evening: memory, prefix retention, stop strings, strict JSON, hardening

One build carries the drafter-memory cut, prefix retention for pure-attention models, decode snapshots, `stop`
strings, strict structured output (constrained decoding for a documented subset of JSON Schema, followed by schema
validation) and the Codex-review hardening (front end, harness client, loader, SSD tier). Gates:

| Gate | Result |
|---|---|
| Logits, 27B 4-bit, chunks 1 and 24 | byte-identical to the previous build (Studio, M5 Pro) |
| Logits, Flash-Next, chunks 1 and 24 | byte-identical (Studio) |
| Single stream, fixed prompts, Studio | 231.9 vs 231.2 tok/s |
| conc 16k × 16, Studio, 3 cells per arm | 572.2 / 568.9 / 571.1 vs reference 566.5 / 571.1 |
| Forced decode snapshots (now opt-in, `SNAP_GEN_FORCE`) | 538.9 / 535.4 (−6%), so off by default |
| Unit tests | grammar 80/80, json 84/84, spill 27/27, weights 21/21; front end structured/tools/stream/vision OK |
| Strict JSON, live | 100/100 valid on the first attempt across 5 sets of 20 (greedy, low effort, T 0.7, mixed load) |
| SSD tier round trip (Studio) | 3 contexts recovered after restart, checksums verified, 6/6 replies identical |

Measured gains (27B 4-bit + DFlash2):

| Machine / workload | Before | After |
|---|---|---|
| Studio, drafter footprint (64 running / 96 snapshots) | 14.8 GiB | 9.7 GiB |
| M6 32 GB, verify scratch / KV pool | 4.49 / 2.1 GiB | 0.48 / 4.1 GiB |
| M6, follow-ups 4k × 8 agents | 39.7 tok/s | 98.2 tok/s |
| M6, follow-ups 16k × 4 agents | 18.7 tok/s | 72.3 tok/s (71.9 on the final build) |
| M6, follow-ups 16k × 8 agents | 7.7 tok/s | 33.1 tok/s (prefixes still partly evicted) |
| M6, agent-followups 16 × 4k: cached / all follow-ups | 81% / 271.5 s (snapshots off) | 88% / 226.8 s |
| M5 Pro, Muse Glimmer 30B 16 × 32k (pure attention) | 8.6 tok/s, follow-up wait 273 / 873 s | 88.5 tok/s, 9.5 s |

The M6's 16k × 8 cell is still limited by its KV pool. Prefill on the M5 Pro is unchanged (~445 tok/s, bf16 GEMM
bound); a large-M int8 prefill GEMM is in testing separately.

## (h) N agents at once, 3 trials per level: inferd vs TensorFold 1.2.1 fcfs (Mac Studio, 2 November night)

`bench/wall.py` unmodified: N agents released together, distinct 14,336-token prompts, 6,400 forced tokens, greedy,
thinking off. TensorFold with `TENSORFOLD_PREFILL_POLICY=fcfs`, 8,192-token prefill chunks. 3 trials per N, 0 errors;
mean ± half-range. Total = the last agent's last token.

**Qwen3.8-27B 4-bit** (both engines use the same DFlash2 drafter weights):

| N | inferd total s | TensorFold total s | inferd last 1st token | TF last 1st token | inferd decode, all generating | TF decode |
|---|---|---|---|---|---|---|
| 1 | 33.1 ± 2.1 | 30.7 ± 1.9 | 8.2 | 8.4 | 258 | 290 |
| 2 | 52.4 ± 2.2 | 51.7 ± 1.6 | 16.8 | 17.6 | 373 | 374 |
| 3 | 67.0 ± 4.5 | 72.1 ± 1.3 | 25.2 | 27.2 | 471 | 437 |
| 4 | 81.8 ± 5.6 | 91.4 ± 1.6 | 33.7 | 36.7 | 571 | 469 |
| 5 | 104.8 ± 2.5 | 113.1 ± 1.1 | 42.2 | 46.1 | 515 | 478 |
| 6 | 116.9 ± 2.6 | 135.1 ± 2.0 | 50.8 | 55.5 | 591 | 478 |
| 7 | 131.2 ± 5.8 | 158.4 ± 0.9 | 59.3 | 66.2 | 647 | 476 |
| 8 | 143.9 ± 1.2 | 177.9 ± 1.4 | 68.0 | 76.2 | 693 | 474 |

**Qwen3.8-Flash-Next** (oQ4e; inferd MTP + copy drafts):

| N | inferd total s | TensorFold total s | inferd last 1st token | TF last 1st token | inferd decode | TF decode |
|---|---|---|---|---|---|---|
| 1 | 37.3 ± 0.7 | 29.5 ± 1.2 | 3.6 | 3.2 | 190 | 244 |
| 2 | 59.1 ± 0.1 | 50.4 ± 0.4 | 7.4 | 6.5 | 247 | 290 |
| 4 | 98.9 ± 0.6 | 85.2 ± 1.7 | 15.6 | 13.0 | 306 | 353 |
| 6 | 125.7 ± 0.2 | 124.6 ± 1.4 | 24.0 | 19.6 | 375 | 362 |
| 7 | 137.9 ± 1.4 | 144.3 ± 1.0 | 28.2 | 22.8 | 406 | 361 |
| 8 | 147.1 ± 0.6 | 166.3 ± 1.0 | 32.5 | 26.1 | 442 | 362 |

27B: inferd is level at 1–2 agents and finishes sooner from 3 (−19% at 8). Flash-Next: TensorFold finishes sooner up
to 5 agents, parity at 6, inferd sooner at 7–8. TensorFold's decode flattens from 4 agents on both models. Both runs
predate the int8 prefill GEMM (PF8), which adds 32% (27B) and 9% (Flash-Next) to inferd's prefill on the Studio.

## (i) int8 prefill GEMM (PF8), 3 November

Group-free int8 prefill: Hadamard-rotated per-row int8 activations and weights, one `matmul2d` over all of K. Auto
default: on for 27B-class models when the KV pool left after the int8 weight copies (+22.7 GiB for the 27B) still holds
`max_running × max_ctx` tokens; off otherwise (logged at startup); Flash-Next off by default (`PF8=1` enables it).

| Check | Result |
|---|---|
| PF8=0 logits | byte-identical to 1570a8e: 27B chunks 1/24/1536, Flash-Next 1/24 (Studio); 27B 1/24 (M6) |
| 27B kv_check 8k, tail 512 vs mlx_lm | KL 0.00144, top-1 97.7% (PF8 off 0.00098 / 98.9%; W4A8 band ~0.002) |
| Flash-Next kv_check 8k / 32k | 0.0170 / 0.0229 (off 0.0189 / 0.0205; model band 0.022–0.023): upper edge at 32k, so off by default |
| 27B prefill, Studio, 16k | 1,841 → 2,555 tok/s (+39%; +5% of it from bit-identical GDN prefill kernels) |
| 27B prefill, M5 Pro, 8k (GPU) | 424–463 → 823–837 tok/s; server single agent 410 → 712 (Splash 1.5: 618) |
| Flash-Next prefill, Studio, 16k / 32k | 4,279 → 4,677 / 4,122 → 4,456 tok/s (+9% / +8%) |
| Fleet, Studio, 27B, conc 16k × 8 / 16 / 32 (3 cells each) | 478.6 / 577.8 / 622.2 → 488.3 / 590.4 / 633.9 tok/s; TTFT median at 32: 2.02 → 1.51 s; wired peak +22.8 GiB |
| Fleet, M5 Pro 64 GB, forced on | KV pool 28.9 → 6.2 GiB, every 16k context evicted at 16 agents: why auto keeps it off there |

## (j) HLE Lite on inferd (Mac Studio, 3 November)

The Incept5 HLE Lite harness (173 HLE-Verified Gold multiple-choice items, exact grading; a quality check, not a
target), effort medium, greedy, build a4ee879. 32k budget first, then capped/unanswered items re-asked at 128k
(`hle.py rerun`); nothing hit the 128k cap. Aggregates only: questions and answers are never committed.

| Model (concurrency) | 32k | after 128k | tokens per question, median / mean / max | wall (32k + 128k) | decode, aggregate |
|---|---|---|---|---|---|
| Qwen3.8-27B 4-bit + DFlash2 (32) | 31.2% | **32.4%** | 4,125 / 8,307 / 77,123 | 34.8 + 12.4 min | 507 tok/s |
| Qwen3.8-27B 8-bit + DFlash2 (32) | 32.9% | **34.1%** | 3,513 / 7,374 / 69,020 | 34.5 + 9.5 min | 483 tok/s |
| Qwen3.8-Flash-Next oQ4e + MTP (16) | 38.7% | **41.6%** | 3,963 / 9,155 / 82,922 | 49.9 + 24.0 min | 357 tok/s |

Paired McNemar: Flash-Next vs 27B 4-bit +9.2 points (p = 0.040); vs 27B 8-bit +7.5 (p = 0.085); 8-bit vs 4-bit +1.7
(p = 0.72). The published runs of the same models on other engines and hardware score 31.8–33.5% (27B, effort low) and
34.7–43.9% (Flash-Next): inferd's speed paths show no sign of costing answers. Details: results/hle/.

## (k) Scheduling defaults, 3 November: prefill budget, copy drafts at any load, admission lookahead

Studio, `bench/wall.py` (14,336-token prompts, 6,400 forced tokens, N agents at once, 3 trials), total seconds:

| N | Flash-Next before | Flash-Next now | TensorFold fcfs | 27B before | 27B now | TensorFold fcfs |
|---|---|---|---|---|---|---|
| 1 | 37.3 | 39.4 (9 trials; bimodal 37/42 s, see below) | 29.5 | 33.1 | 29.8 | 30.7 |
| 4 | 98.9 | 89.2 | 85.2 | 81.8 | 75.7 | 91.4 |
| 6 | 125.7 | 118.6 | 124.6 | 116.9 | 101.4 | 135.1 |
| 8 | 147.1 | 137.7 | 166.3 | 143.9 | 125.6 | 177.9 |

Mixed arrivals (16 agents, Poisson 3 s apart, 2k–16k prompts, 256–512 tokens out): 27B total 105.0 → 78.7 s,
TTFT p95 59.1 → 34.0 s, 9.2 → 12.2 turns/min (TensorFold 116.7 s / 72.0 s / 8.2); Flash-Next 60.4 → 54.5 s,
TTFT p95 15.3 → 11.4 s with PF8 on; with the shipped default (PF8 off for Flash-Next) 57.2 s / 13.7 s, level
with TensorFold on total time and behind on the tail (TensorFold 57.2 s / 9.1 s; re-measured in (m)). Fleets (conc 16k × 8/16/32) level; Flash-Next 16 agents +8%.

- Flash-Next N=1: the 42.5 s first measured was a build with the macOS 26 kernel target (wrong large-M kernels, reverted
  in 540f107). On 540f107, 9 trials average 39.4 s vs 38.3 s for the earlier tree; each trial is either ~37 s or ~42 s
  depending on whether copy drafts find repetition in the forced output. On 4 identical fixed prompts both builds give
  token-identical output, the same speculation statistics and totals within 0.3 s.
- `PREFILL_PRIO=16` (default): waiting prompts take a full prefill step beside decoders. No logit change.
- Flash-Next copy drafts at any load (default; `COPY_SOLO=1` restores the lone-decoder rule): outputs differ from
  plain greedy decoding only at near-ties (logit gap ≤ 0.5), exactly as MTP speculation alone does.
- `ADMIT_LOOKAHEAD=8`, `ADMIT_AGE=4` (default): bounded admission lookahead with aging (release review R11); no cost,
  and no measured gain in these mixes (the head never blocked a fitting request behind it).

## (l) MacBook Pro M3 Max, external tester (2–3 November)

M3 Max 30-core GPU, 96 GB, no GPU neural accelerators, macOS 27; Qwen3.8-27B 4-bit + DFlash2, identical weights for
every engine, `conc.py` at 32k (full table and per-phase thermals: `results/m3max-2026-11-02/`).

| 32k | inferd 819c396 | Splash 1.5.0 (2 runs) | TensorFold 1.2.1 |
|---|---|---|---|
| Prefill / decode, one agent (tok/s) | 147 / 34.0 | 242 / 57.3 | 126 / 19.9 |
| 16 agents, follow-ups: total tok/s | 61.1 | 58.1–58.6 | 1.2 |
| 16 agents: first token median / max (s) | 26.3 / 28.4 | 53.8–55.9 / 113–115 | 2,441 / 6,738 |

Splash leads clearly for one agent on this GPU (the M3/M4 kernel path has no int8 tensor units to use). At 16 agents
the totals are level and inferd's last agent starts 4× sooner. TensorFold did not reuse the shared prefix here.

## (m) TensorFold 1.2.2 re-tests, 3–4 November

TensorFold 1.2.2 (3 Nov) beside 1.2.1, each arm launched exactly as its 1.2.1 run; new options as extra arms
(`TENSORFOLD_PREFILL_ORDER=srpt`, `--prompt-cache-disk`). inferd 4a1c66a (rows re-used where measured on the same
defaults: (k)'s wall.py candidates, the 27B mixed arm, the 3 Nov Studio sweep). Raw: [results/tf122/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/tf122/).

**N agents at once (Studio, wall.py, 3 trials), total s:**

| N | 27B inferd | TF 1.2.1 fcfs | TF 1.2.2 fcfs | TF 1.2.2 srpt | Flash-Next inferd | TF 1.2.1 fcfs | TF 1.2.2 fcfs | TF 1.2.2 srpt |
|---|---|---|---|---|---|---|---|---|
| 1 | 29.8 | 30.7 | 32.1 | 31.3 | 39.4 | 29.5 | 29.9 | 29.2 |
| 2 | 53.4 | 51.7 | 53.9 | 54.1 | 57.2 | 50.4 | 50.3 | 50.3 |
| 3 | **61.5** | 72.1 | 71.4 | 74.1 | 73.4 | 67.6 | 66.6 | 67.4 |
| 4 | **75.7** | 91.4 | 91.3 | 102.4 | 89.2 | 85.2 | 86.7 | 85.2 |
| 5 | **93.3** | 113.1 | 113.1 | 141.0 | 105.9 | 104.2 | 104.6 | 103.6 |
| 6 | **101.4** | 135.1 | 133.3 | 168.2 | **118.6** | 124.6 | 125.1 | 126.6 |
| 8 | **125.6** | 177.9 | 177.6 | 211.0 | **137.7** | 166.3 | 166.1 | 166.7 |

1.2.2 is 1.2.1 within noise. srpt does nothing for Flash-Next and costs the 27B 25–30% from 4 agents (later prompts
wait behind decoding: last first token 46 → 112 s at N = 5). The 27B still finishes sooner on inferd from 3 agents
(−29% at 8); Flash-Next is level at 5 and inferd sooner from 6 (−17% at 8).

**Mixed arrivals (Studio, 16 users, Poisson 3 s, 2k–16k prompts, 3 trials), total s / TTFT p95 s:** 27B inferd
78.7 / 34.0; TF 1.2.1 116.7 / 72.0; 1.2.2 116.8 / 72.1; 1.2.2 srpt 122.9 / 79.0. Flash-Next inferd (shipped default,
PF8 off) 57.2 / 13.7 (the 54.5 / 11.4 in (k) was the PF8-on arm); TF 1.2.1 57.2 / 9.1; 1.2.2 57.3 / 9.2; srpt 57.6 / 9.7.

**Agent contexts (M5 Pro 64 GB, agents_scenarios.py), TTFT median (cached):**

| phase | inferd | TF 1.2.1 | TF 1.2.2 | TF 1.2.2 `--prompt-cache-disk` |
|---|---|---|---|---|
| a: 48 agents × 3 turns, all turns / wall | 23.4 s / 128 s | 140.4 / 813 s | 141.9 / 816 s | 44.0 / 206 s |
| b: relaunch 16 × 30k forks after unrelated load | 2.1 s (100%) | 193 s (50%) | 196 s (50%) | 195 s (50%) |
| c: resume 8 × 8k agents after unrelated load | 0.25 s (99%) | 15.3 s (0%) | 15.3 s (0%) | 15.4 s (0%) |
| e: 32 helpers / 3 researchers | 35 / 54 s | 37 / 89 s | 81 / 136 s | 50 / 127 s |

The disk cache restores only short (~2.1k-token) states, which fixes TF's many-small-agents case but not long
contexts. On the 32 GB M6 neither TensorFold version can start the 27B (its 8 GiB margin leaves 1.1 GiB for streams).

**Follow-up fleets.** M5 Pro conc 16k × 8 / 16: inferd 145.0 / 158.8 tok/s, TF 1.2.1 and 1.2.2 12.7 / 12.0 (every
context re-prefilled; 1.2.2's page-cache release frees ~18 GiB of file cache but its budget is static). Studio 16k ×
8 / 16 / 32: inferd 494 / 581 / 615, TF 1.2.2 79 / 54 / 49 (16 GiB default prompt cache); one agent: TF 186 vs 143.

**Single agent (M5 Pro, `tensorfold benchmark`, same prompts via `--server --chat-only`), code / chat at T 1:**
TF 1.2.2 130.7 / 49.1 tok/s, inferd 88.6 / 35.9. Managed (their protocol): 1.2.1 94.6 / 49.3, 1.2.2 94.5 / 49.2
(their 48 GB figure: 89.1 / 47.2).

OCR vs TensorFold was not measured: both versions refuse JPEG without libjpeg-turbo 3.1.4.1 (the Studio has 3.2.0).

## (n) Release 0.2.0 on four Macs, 4 November

The prebuilt `inferd-0.2.0-macos27-arm64.tar.gz` (sha256 verified) on each machine, Qwen3.8-27B 4-bit + DFlash2
(M4 Pro fleets without the drafter, as run.sh advises for M3/M4). Raw files: `examples/results/<machine>-0.2.0/` and
`results/agent-scenarios/<machine>-0.2.0/`.

| | Studio M5 Ultra | Mac mini M5 Pro 64 GB | Mac mini M6 32 GB | Mac mini M4 Pro 64 GB |
|---|---|---|---|---|
| Release gate (logits 1/24/256/1536 rows vs mlx_lm, top-1) | pass | pass | pass ¹ | pass |
| Self-tests (`examples/run_all.sh`) | – | 13/13 | 13/13 | 15/15 |
| Follow-ups, 16 agents, 4k contexts, total tok/s | – | 190.1 | 111.4 | 71.3 (no drafter) |
| Follow-ups, 16 agents, 16k contexts, total tok/s | 581 ² | 169.3 | 64.4 ³ | 54.8 (no drafter) |
| Follow-ups, 32 agents, 16k contexts, total tok/s | **619.9** (last first token 2.25 s) | – | – | – |
| Forked agents relaunched after unrelated load, first token | 1.03 s (32 agents) | 2.1 s ⁴ | – | 6.8 s (16 agents) |
| Agent resumed after unrelated load, first token | 0.09 s | 0.25 s ⁴ | 0.43 s ⁴ | 0.52 s |

¹ The bench step's 64 × 2048 does not fit 32 GB; run at 1 and 16. ² 3 Nov sweep on the same code. ³ The M6's KV pool
holds about four 16k contexts; the rest are re-read or restored from SSD. ⁴ From (m) (inferd 4a1c66a, the release code).
The 0.2.0 numbers match or beat the 1–3 November builds within run-to-run noise (M5 Pro 16 × 4k 184.6 → 190.1, Studio
32 × 16k 615.2 → 619.9).

## (o) Mac mini M6 head-to-head, 4 November (inferd 0.2.0 vs Splash 1.5.0 vs TensorFold 1.2.2)

Two M6 boxes (32 GB; macOS 27.0 and 27.2, level within noise), same weights (Qwen3.8-27B 4-bit + DFlash2; Qwen3.5-9B
4-bit and 8-bit) and harness for every engine. Full tables, configs and raw files:
[results/m6-h2h-2026-11-04/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/m6-h2h-2026-11-04/README.md); the benchmark-queue jobs that followed are
summarised there too.

- **TensorFold 1.2.2 cannot load the 27B on 32 GB**: refused in all 25 configurations (down to one stream, a 1,024-token
  context and no drafter), because of its fixed 8 GiB margin.
- **27B agent fleet, 8k contexts, turns/min (8 / 16 / 32 agents):** inferd 9.67 / 9.72 / 9.57, with the Neural Engine
  split 11.58 / 14.33 / 12.12; Splash 8.71 / 8.78 / 8.82.
- **27B follow-ups, total tok/s, 1 / 4 / 8 / 16 agents:** 4k: inferd 27.4 / 74.4 / 94.9 / **111.4**, Splash
  **36.4 / 93.2** / 94.9 / 88.5; 16k: inferd 25.2 / 66.6 / 65.8 / 64.4, Splash **32.6 / 69.6 / 86.4 / 88.6**. Splash
  is faster for one agent (prefill ~1.8x) and on 16k fleets of 8–16 agents: inferd's KV pool on 32 GB holds about
  four 16k contexts.
- **27B agents coming back (inferd API):** forked from a saved context 2.36 s (cold 75.2 s), relaunched after unrelated
  load 1.09 s, resumed 0.42–0.60 s.
- **9B follow-ups at 16k, 16 agents:** inferd 158–160 tok/s vs TensorFold 22.6–22.8 (4-bit); 114–115 vs 8.7 (8-bit).
  TensorFold leads at 4 agents (4k 98 vs 75).

## (p) oMLX 0.7.4.dev1 vs inferd 0.2.0 on the Mac Studio, 4 November

Same weights (Qwen3.8-27B 4-bit + DFlash2; Flash-Next oQ4e; 27B 8-bit) and harness; 0 errors. Full tables and the
prefill-accelerator estimate: [results/omlx074-2026-11-04/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/omlx074-2026-11-04/README.md).

| | inferd 0.2.0 | oMLX 0.7.4.dev1 | oMLX 0.7.3 |
|---|---|---|---|
| 27B follow-ups 16k, total tok/s, 1 / 8 / 32 agents | **150 / 490 / 628** | 127 / 154 / 179 | 41 / 42 / 45 (prefix not reused) |
| 27B, N agents at once, all done (s), 1 / 4 / 8 | **32.9 / 71.7 / 125.0** | 43.2 / 163.2 / 286.3 | – / – / 302.5 |
| 27B single stream, decode / prefill at 16k (tok/s) | **211** / 2,382 (PF8) | 162 / **2,582** | |
| Flash-Next, N at once (s), 1 / 4 / 8 | 38.9 / **92.1 / 142.7** | **34.8** / 121.0 / 191.7 | – / – / 201.7 |
| 27B 8-bit, 6 requests decode tok/s (no drafter / DFlash2) | 146.8 / **491.6** | **148.1** / 255.9 | 129.4 / – |

oMLX is faster for one user (first token, Flash-Next) and at 8–16k prefill: its int8-activation prefill reads the
packed 4-bit weights directly (no 22.7 GiB int8 copy like inferd's PF8). That kernel is being adapted for inferd
(32–64 GB Macs, where PF8 does not fit). Their back-to-back long-prompt fix (90.7 → 13.1 s) did not reproduce as a
collapse on the Studio: 0.7.3 was already 6.6 s, 0.7.4 5.7–6.0 s, inferd 9.1 s flat.

**Flash-Next with 16 and 32 agents released together (Studio, 4 November, single trial):** raw rows and logs in
[results/wall1632-2026-11-04/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/wall1632-2026-11-04/README.md) (the website's 16/32-agent card).

## (q) Benchmark queues on five minis, 4 November (Qwen3.5-9B 4-/8-bit, Qwen3.8-27B)

Every mini (two M6, two M5 Pro, one M4 Pro) ran a job queue on inferd 0.2.0 against TensorFold 1.2.2 (and Splash 1.5
where installed), same checkpoints and harness. Every table: [results/queue-2026-11-04/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/queue-2026-11-04/README.md)
(harness in its `harness/`). Headlines, 16 agents taking turns (total tok/s, inferd vs TensorFold 1.2.2):

| machine | 9B 4-bit, 4k | 9B 4-bit, 16k | 9B 8-bit, 16k |
|---|---|---|---|
| Mac mini M6 32 GB | **209** vs 92–98 | **158–160** vs 23 | **114–115** vs 8.7 |
| Mac mini M5 Pro 64 GB | **381–391** vs 274–276 | **287–295** vs 40–46 | **218** vs 20 |
| Mac mini M4 Pro 64 GB | **193** vs 144 | **156** vs 17 | |

TensorFold leads at 4–8 agents on the M5 Pro's 4k cells (8 × 4k 269–273 vs 255–264), at 8 agents on the M4 Pro's
(144 vs 115) and at 4 agents on the M6; one agent is level. 9B agent fleets on the M5 Pro (8k, turns/min, 8/16/32 agents): inferd
44.5 / 54.0 / 53.3 vs TensorFold 40.7 / 20.4 / 7.7 (4-bit) and 44.0 / 42.8 / 45.8 vs 19.3 / 8.6 / 3.0 (8-bit).
27B long context on the M5 Pro (one agent, cold prompt + 512 out): 32k 68 s, 64k 149–152 s.

## (o) 32 GB Mac mini M6: 4-bit KV (opt-in) and 8-bit drafter rings, 4 November

Qwen3.8-27B 4-bit + DFlash2, `conc.py --mode followup` (512-token replies), server `16 1024 0 8 32768` with the SSD tier,
same box (a Mac mini M6 32 GB) for every arm. Total tok/s (worst first token, s):

| arm (KV pool) | 4k x1 | x4 | x8 | x16 | 16k x1 | x4 | x8 | x16 |
|---|---|---|---|---|---|---|---|---|
| v0.2.0 (8-bit, 2.4 GiB, 78k tokens) | 27.2 | 73.5 | 95.5 | 112.3 (9.1) | 24.9 | 67.8 | 66.6 (34.7) | 69.0 (97.3) |
| `RING8` (now default; 8-bit, 2.9 GiB, 92k) | 28.0 | 76.2 | 97.8 | 112.6 (9.3) | 25.8 | 67.7 | 64.7 (38.7) | 66.2 (102.1) |
| `KV4=1` + `RING8` (4-bit, 2.9 GiB, 182k) | 26.9 | 73.5 | 98.5 | 114.5 (8.9) | 32.3 | 68.4 | **92.6 (4.1)** | **88.2 (61.1)** |
| v0.2.0 with 2 snapshot slots (8-bit, 3.5 GiB, 113k) | 27.6 | 74.8 | 95.1 | 113.9 (8.6) | 31.9 | 67.2 | 63.1 (40.8) | 74.8 (81.9) |

`RING8` stores the drafter's context rings in 8 bits: drafts only (the output stays exact), acceptance unchanged, the
drafter 2.8 -> 2.3 GiB on the M6 (4.4 -> 3.1 on a 64 GB M5 Pro, follow-ups level). `KV4` keeps eight 16k agents
resident at once (one wave instead of two). It is not lossless, so it is off by default. Accuracy (kv_check vs
mlx_lm, two real texts, 256 teacher-forced positions; mean KL nats / top-1):

| | 8k decode | 32k decode | 8k verify (4 rows) | 32k verify |
|---|---|---|---|---|
| 8-bit KV | 0.00136 / 99.2% | 0.00144 / 98.0% | 0.00174 / 98.4% | 0.00160 / 99.2% |
| 4-bit KV | 0.00771 / 98.4% | 0.00737 / 95.7% | 0.00696 / 96.9% | 0.00817 / 97.7% |

Logits gate (decode_test check, M6): KV4 off byte-identical to the previous build; KV4 on top-1 ok at chunks 1/24 and
on one of two 1,536-token sequences at chunks 256/1536 (the other flips). Step time KV4 = KV8 within 1% (4k/16k,
1-8 sequences, 1-8 rows).

## (r) QA8: int8 prefill on the packed 4-bit weights, no weight copy (4 November)

A new prefill GEMM (adapted from oMLX 0.7.4.dev1's `oq_a8_nax.metal`, Apache-2.0; see NOTICE) reads the checkpoint's
4-bit weights directly with int8 activations (one scale per row per 64-group). Auto-on on GPUs with neural accelerators
for the 27B (steps of 256+ rows); `QA8=0` restores the previous path exactly. Qwen3.8-27B 4-bit:

| machine | measurement | before | QA8 |
|---|---|---|---|
| Mac Studio | server prefill at 16k (tok/s) | 2,385 (PF8, +22.7 GiB copies) | **2,650** (no copies; KV pool 132 → 155 GiB) |
| Mac mini M6 | server first token, 4k / 16k prompt | 14.8 / 62.4 s | **9.1 / 39–40.5 s** |
| Mac mini M5 Pro | server first token, 4k / 16k prompt | 9.3 / 39.7 s | **5.9 / 25.7 s** |

Gates: with QA8=0 logits byte-identical to the previous build; with QA8=1 top-1 matches mlx_lm at chunks 1/24/256/1536
(cos 0.9992–0.9998 at 256/1536); long-context KL 0.00123 vs PF8's 0.00144. Splash's M6 prefill lead drops from ~1.9x
to ~1.2x. Open: an M6 decode run measured 4–7% slower in the QA8 arm (QA8 never runs on decode steps; probably heat),
being re-run in the opposite order.

## (s) Review fixes, 4 November (code, security and claims review R01–R08)

All eight engine findings of the 4 November review are fixed (details: [docs/CHANGES-review-2026-11-04.md](CHANGES-review-2026-11-04.md)).
Gated on the Mac Studio on cc133d1 + fixes: release gate (4 x 2,048-token prompts at chunks 1/24/256/1536, finite logits,
top-1, cos/KL floors), 14/14 live server checks, host tests under ASan/UBSan (grammar 105, json 96, spill 39, weights 64),
front-end suites (hardening 44, structured 31, tools 16, stream 7, image decode 9, vision 12, logits fixtures 8).

Sampling now follows one contract on every path, and stays speculative for the common settings (16k follow-ups,
temperature 0.7, top_p 0.95, Studio):

| setting | before | after |
|---|---|---|
| top_k 20, one agent | 46.3 tok/s (not speculated) | **86.3** |
| top_k 20, 8 agents | 173.7 | **477–483** |
| top_k 16, 8 agents | 492 | 484–490 |
| greedy, 1 / 8 / 32 agents | 145 / 491 / 624 | 145.7 / 507.5 / 715.9 |

Requests that omit top_k/top_p take the model's generation_config.json defaults (Qwen3.8: 20 / 0.95), like vLLM. top_k
above 64 (or top_k off with top_p 1) decodes one token per step unless the request opts into `"spec_sampling":
"truncate"`. The greedy 32-agent gain comes from the cc133d1 base (QA8 frees the PF8 copies for KV), not from these fixes.

## (t) Qwen3.6-35B-A3B corrected and sped up; 32-agent Studio gain confirmed (4 November)

**Correction.** inferd 0.2.0's 35B-A3B figures from the 4 November queues (jobs 140/141) are **invalid**: the minis held
Qwen's official MLX 4-bit build, which quantizes at group 128, and 0.2.0 assumed group 64. A 4-bit/g128 tensor has the
shapes of an 8-bit/g64 tensor at half the width, so the experts loaded wrongly and the model computed garbage at
plausible speeds (top-1 wrong on every check sequence). Splash had run the mlx-community group-64 build, so that
comparison was not like for like either. Since 9dd55ad the loader refuses the mismatch; since c5b1e48 it reads the group
size from config.json and loads both builds correctly (top-1 matches mlx_lm at chunks 1/24/256 on both).

**What c5b1e48 adds for the MoE target:** the DFlash2 drafter (it had read an unwritten hidden capture: 1.06 tokens per
cycle, now ~5 at block 8), MoE in four launches at up to 8 rows (each unique expert's weights read once per step), NAX
paged verify attention for 8 query heads per KV head, and a MoE speculation policy (blocks up to 8, no token trees). The
27B's outputs are byte-identical.

M5 Pro 64 GB, mlx-community group-64 checkpoint for every engine, tok/s unless stated:

| | inferd 0.2.0 | **inferd c5b1e48 + DFlash2** | Splash 1.5 |
|---|---:|---:|---:|
| one agent, decode at 4k / 16k | 101.9 / 90.9 | **150.7–153.0 / 132.0–140.6** | 209–219 / 194–196 |
| follow-ups 4k, 1/4/8/16 agents | 96.8/204/254/324 | **131/214/269/338** | 166/359/350/344 |
| follow-ups 16k, 1/4/8/16 agents | 88.3/165/194/245 | **113/190/245/291** | 150/307/320/308 |
| 8k agent fleet, turns/min, 8/16/32 agents | 53.8/57.4/55.2 | **59.3/60.0/62.1** (32 running: 65.5/63.8/70.6) | 76.2/79.2/81.4 |

Mac mini M6 32 GB (Splash not installed on that box):

| | inferd 0.2.0 | **inferd c5b1e48 + DFlash2** |
|---|---:|---:|
| one agent, decode at 4k / 16k | 68.0–69.3 / 60.5–61.8 | **92.8–97.1 / 85.5–87.4** |
| follow-ups 4k, 1/4/8/16 agents | 65.7/128.6/163.5/206.1 | **76.4/130.6/177.1/220.7** |
| follow-ups 16k, 1/4/8/16 agents | 60.0/106.5/127.2/163.4 | **75.9/126.6/162.3/153.9** |
| 8k agent fleet, turns/min, 8/16/32 agents | 34.6/36.6/35.5 | **39.4/38.8/37.6** |

**Splash 1.5 still leads on the 35B-A3B**: about 30% on one agent, 10–45% on follow-ups with 4–16 agents, and 15–20% on
the fleet. The one regression (M6, 16k x 16: 163 → 154) is memory: the 1.4 GiB drafter shrinks the KV pool on 32 GB.
Greedy speculative output equals plain decoding on 3 of 6 test prompts; the other 3 diverge at documented near-ties
(logits 1–4 bf16 steps apart), which MoE routing amplifies.

**Mac Studio, 9dd55ad vs v0.2.0** (Qwen3.8-27B, 16k follow-ups, greedy, 3 trials each, same session):

| agents | v0.2.0 | 9dd55ad |
|---:|---:|---:|
| 1 | 141.7–145.4 | 144.4–150.8 |
| 8 | 480.9–484.8 | 484.2–490.9 |
| 32 | 612.7–621.3 | **711.4–726.2 (+16%)** |

Slowest first token at 32 agents: 2.19–2.35 s → 1.63–1.71 s. 0 errors in every cell.

**c5b1e48 vs 9dd55ad on the 27B (Studio):** `decode_test check` output byte-identical at chunks 1/24/256/1536 (4 x
2,048 tokens); 16k follow-ups 1/8/32 agents 152–159 / 497–498 / 727 vs 157–159 / 488–496 / 721 tok/s (2 trials each).

**QA8 and decode on the M6** (27B + DFlash2, follow-ups, QA8 on / off / on again, same session): 4k x 1/4/8 agents
27.0–29.3 / 72.9–73.7 / 98.5–100.0 vs 26.9 / 79.5 / 97.1; 16k x 1/4/8 25.2–25.3 / 67.2–68.7 / 64.9–66.1 vs
25.6 / 65.9 / 64.4 tok/s. Level within run-to-run noise: QA8 speeds up prompt reading without costing decode.

## (u) Qwen3.6-35B-A3B follow-ups at 16k: decode snapshots made agents re-prefill (5 November)

**Symptom.** Mac Studio, 35B-A3B (mlx-community group 64) + DFlash2, `run.sh <port> 64 2048 140 96 262144`, follow-ups
(`conc.py --mode followup`, 64-token answers, greedy): 16k x 32 agents served 269 tok/s with the slowest first token at
52 s, and 20 of 32 agents reported **0 cached tokens** (the rest the full 16,352). With 32 snapshots instead of 96 the
same happened at 16k x 16. The 27B on the same server shape served 16k x 32 at 711-727 tok/s.

**Cause: the chat template, not the snapshot count.** With thinking off the front end asks the engine for decode
snapshots (state saved while the answer is generated), on the premise that the next turn re-renders the answer token
for token. Qwen3.8's template does (it keeps `<think>\n\n</think>\n\n` before an earlier answer). Qwen3.6's does not:
it drops the empty think block from earlier turns, so a follow-up diverges right after `<|im_start|>assistant\n` and
the only snapshot it can resume from is the one at the previous prompt's end. The decode snapshots sat deeper on the
same unbranched chain, which makes that prompt-end snapshot look *redundant*, and redundant snapshots are evicted first
when a slot is needed (`SNAP_REDUNDANT`). Under slot pressure every primed agent lost its one useful snapshot, kept a
useless deeper one, and re-prefilled 16k tokens: hence all-or-nothing cached counts.

**Fix (front end only).** At start-up the front end renders a probe conversation and compares it with the previous
turn's prompt plus its answer; decode snapshots are requested only when the answer comes back unchanged
(`INFERD_GEN_SNAP`, `auto`; `1` / `0` force). The 35B logs `decode snapshots off`; the 27B keeps them. The engine is
unchanged.

Studio, follow-ups, tok/s (slowest first token in s), same build, the knob the only difference:

| ctx x agents | before (`INFERD_GEN_SNAP=1`, old behaviour) | **after (auto: off for the 35B)** | c5b1e48, 96 snapshots |
|---|---:|---:|---:|
| 4k x 1 / 8 / 16 / 32 | 342 / 741 / 1077 / 1344 | 264 / 757 / 1061 / **1348** | 262 / 785 / 1068 / 1318 |
| 16k x 1 | 250 (0.07) | 255 (0.07) | 335 (0.07) |
| 16k x 8 | 689 (0.37) | 704 (0.36) | 668 (0.38) |
| 16k x 16 | 432 (11.5), 4 agents uncached | **886 (0.83)**, all cached | 587 (6.2) |
| 16k x 32 | 245 (58.9), 20 agents uncached | **1079 (1.72)**, all cached | 269 (52.2) |

At 16k x 32 every agent resumes from 16,320-16,352 cached tokens of 16,465: **4.0x the throughput**, and the
slowest first token goes from 52-59 s to 1.7 s (Splash 1.5 on this model: 598 tok/s). One-agent cells are a single
64-token answer and swing 250-340 tok/s between runs of either build.

Gates: 27B `decode_test check` byte-identical to main at chunks 1/24/256/1536 (4 x 2,048 tokens); host tests pass
(grammar 105/105, json 96/96, spill 39/39, weights 64/64); 27B 16k follow-ups 1/8/32 agents 154 / 497 / 728 vs main's
147 / 485 / 718 tok/s, slowest first token at 32 1.69 vs 1.74 s; `frontend/test_gen_snap.py` checks the probe on both
tokenizers.

## (v) M4 Pro prefill: the Neural Engine split on by default (5 November)

Mac mini M4 Pro (20-core GPU, no GPU neural accelerators, 64 GB, macOS 27.0.1), Qwen3.8-27B 4-bit (mlx-community) +
DFlash2. Raw rows: [results/m4pf-2026-11-05/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/m4pf-2026-11-05/).

**Where prefill went before** (`decode_test prefill`, 8,192 tokens, 2,048-row chunks, `PROF_KERNELS=1`): MLX's
quantized GEMM (`mlx_qmm_sg`) 93.0%, attention (`attn_shared_kv8`) 3.8%, GDN (`gdn_step_r4`) 1.7%, everything else
under 1% each. The GEMM already ran at ~6.2 TFLOPS, so inferd's engine was level with mlx_lm (125 vs 130.6 tok/s at
8k). A faster GPU kernel had little to win: an fp16-fragment GEMM (half x half -> float simdgroup MMA, 128 x 64 tiles)
was 122 / 121 vs 125 / 116 tok/s at 1,024 / 2,048-row chunks and was dropped. The Neural Engine runs the FFN beside
the GPU at ~10.3 TFLOPS (`tools/ane_probe`, 2,048 rows), so the FFN split (`ANE_UNITS`, until now used on the M6)
is the lever. It is now on by default on M4 / M4 Pro: 26 of the 34 FFN units (`Qwen35::ane_units_default`).

Engine prefill by units on the Neural Engine (8,192 tokens, tok/s, chunks of 1,024 / 2,048 rows):

| `ANE_UNITS` | 0 | 14 | 18 | 22 | **26** | 28 | 30 | 32 | 34 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| tok/s | 122 / 114 | 159 / 160 | 181 / 184 | 201 / 208 | **212 / 218** | 205 / 207 | 197 / 202 | 190 / 196 | 187 / 194 |

Through the server (`run.sh 8300 16 1024 0 8 40960`, DFlash2, `conc.py --mode cold` for one agent, two runs each;
follow-ups `--mode followup` at 8k), before = 19805b9 (engine identical to 0.3.0), after = the split on by default:

| | before | **after** | mlx_lm 0.32.2 (same Mac, `mlx_lm.benchmark`) |
|---|---:|---:|---:|
| first token, 2k prompt (s) | 16.05 / 15.57 | **12.83 / 12.37** | prompt 132.7 tok/s |
| first token, 8k prompt (s) | 64.19 / 64.16 | **43.54 / 42.12** (~190 tok/s) | 130.6 tok/s |
| first token, 32k prompt (s) | 285.95 / 285.96 | **191.43 / 188.01** (~173 tok/s) | 118.8 tok/s |
| one-agent decode after the prompt, 2k / 8k / 32k (tok/s) | 33.8–33.9 / 33.1–33.6 / 27.3–28.0 | 33.9–35.2 / 28.9–31.0 / 25.7–27.5 | 16.3 / 15.8 / 14.1 |
| 8k follow-ups, total tok/s at 1 / 4 / 16 agents | 25.4 / 49.0 / 61.1 | 25.7 / 47.8 / 63.5 | – |
| 8k follow-ups, first token at 16 agents, median / max (s) | 17.6 / 19.4 | 13.2 / 15.2 | – |

The follow-up totals are level. A follow-up turn adds the previous answer and a short question (a few hundred rows):
alone, or with 4 agents, that stays below `ANE_MIN_ROWS` = 1,024 and never uses the split; at 16 agents the turns
batch into larger steps that do, which is where the first token fell (17.6 -> 13.2 s median); the one-agent
decode rows after a cold prompt vary with drafter acceptance on the generated text. The split's margin comes out of the
auto-sized KV pool (29.7 -> 28.8 GiB). Gates: `tools/release_gate.sh` with the drafter on the M4 Pro with the split on
by default passed (logits vs mlx_lm on 4 x 2,048 tokens at chunks 1 / 24 / 256 / 1,536: top-1 4/4, cos >= 0.9995 and
KL <= 0.0024 on sequences 1-3; bench B = 1 / 16 / 64 63.1 / 192.8 / 632.2 ms per step; speculative = plain except a
0.000-logit tie); on an M5 Max the output is byte-identical to main at the same chunks (the default is 0 there).

The same change rebased on main (logprobs and vLLM-compatibility commits): 8k first token 42.6 s, 4-agent follow-ups 48.5
tok/s total.

Not measured: M1-M3, the base M4, the M4 Max (twice the GPU, so a smaller share for the Neural Engine; try
`ANE_UNITS` 14-26). Splash 1.5 on an M3 Max read 32k at 242 tok/s (section (l)); it also splits the FFN.

## (w) Mac mini M5 Pro pairings on current main, 5 November

Mac mini M5 Pro 64 GB, main fea8080 (the v0.3.0 engine plus the vLLM API work and the 35B template fix), each pairing run
back to back on the same box with Splash 1.5; same weights and drafter; 0 errors in every cell.

**Main vs the 0.3.0 engine (c5b1e48), Qwen3.8-27B + DFlash2, follow-ups, 2 trials alternating:** level in every cell
(e.g. 16k x 16: 162.5–164.1 vs 165.3–167.6 tok/s). The vLLM API paths cost nothing for requests that do not use them.

**Qwen3.8-27B agent fleets (64-agent pool, 2 rounds), completed turns per minute:**

| contexts | engine | 8 in flight | 16 | 32 |
|---|---|---:|---:|---:|
| 16k | inferd main | **19.0** | **18.2** | **18.9** |
| 16k | Splash 1.5 | 11.4 | 12.0 | 12.0 |
| 32k | inferd main | **15.1** | **15.7** | **14.4** |
| 32k | Splash 1.5 | 10.2 | 10.4 | 10.4 |

**Qwen3.8-27B on 32k contexts, follow-ups, total tok/s (slowest first token at 16):** inferd 8-bit KV 48.5 / 109.2 /
126.8 / 142.1 (7.5 s), KV4=1 63.9 / 126.5 / 141.6 / 153.4 (5.8 s); Splash 1.5 (job 180, same box class) 48.1 / 135.4 /
134.0 / 146.2 (44.3 s), at 1 / 4 / 8 / 16 agents.

**Qwen3.8-27B 8-bit + DFlash2, follow-ups on 16k contexts at 1 / 4 / 8 / 16 agents, total tok/s (slowest first token
at 16):** inferd 46.0 / 98.5 / 119.8 / **157.4** (6.4 s); Splash 1.5 44.0 / **124.2** / **130.1** / 125.0 (49.2 s). One agent
cold at 16k: Splash's first token 28.1–28.9 s, inferd's 40.9–41.8 s.

**Qwen3.6-35B-A3B (mlx-community group 64) + DFlash2, follow-ups at 1 / 4 / 8 / 16 / 32 agents, total tok/s (slowest
first token at 32):**

| contexts | inferd main | Splash 1.5 |
|---|---|---|
| 4k | 129 / 219 / 295 / 353 / **414** (2.4 s) | 162 / **363** / **359** / 348 / 361 (40.8 s) |
| 16k | 114 / 202 / 262 / 297 / **333** (4.3 s) | **237** / **315** / **306** / 299 / 299 (49.1 s) |

35B fleet (8k, 64-agent pool): inferd 63.5–69.1 turns/min with 32 running, Splash 75.1–76.9. Qwen's official group-128
build on main: 16k x 16 / 32 292.7 / 335.8 tok/s, the same as group 64; agents launched from a saved context 0.72 s,
relaunched after unrelated load 0.33 s, resumed 0.14 s (agent scenarios, 8 agents).

Reading: inferd leads every 27B fleet cell by 41–60%. With 16 agents taking turns it leads or is level (27B 32k with
8-bit KV: 142 vs 146, level; with KV4 153; 35B at 16k: 297 vs 299, level), leads at 32, and keeps the slowest agent's
first token within seconds where Splash's reaches 40–60 s. Splash leads with 4–8 agents taking turns, one agent's
cold prefill on the M5 Pro, and the 35B fleet.

## (x) Mac Studio agent fleet, current main vs Splash 1.5 (5 November)

Mac Studio M5 Ultra, Qwen3.8-27B 4-bit + DFlash2 (same weights and drafter for both engines), the minis' agent-fleet
harness: 8k contexts, a 64-agent pool, 2 rounds, N in flight; main fea8080 then Splash 1.5, back to back. Completed turns
per minute (p95 first token):

| in flight | 8 | 16 | 32 | 64 |
|---|---:|---:|---:|---:|
| inferd, 96 snapshots | **80.3** (4.0 s) | **86.4** (8.0 s) | **89.3** (15.9 s) | 59.6 (82.8 s) |
| inferd, 192 snapshots | | | | **95.3** (31.8 s) |
| Splash 1.5 | 48.6 (10.3 s) | 48.2 (29.0 s) | 50.0 (42.0 s) | 49.6, 32 of 128 turns refused |

With 96 snapshots, 64 agents in flight evicted the snapshots they resume from (cache hit 0.88 → 0.78); with 192 the
cache hit returns to 0.88. `run.sh start` now sizes the Studio with 192 snapshots (160fbf6; ~16 GiB of state).

## (y) Qwen3.6-35B-A3B agent fleets on the Mac mini M5 Pro: int8 experts, router GEMM, drafter attention (5 November)

Mac mini M5 Pro 64 GB, Qwen3.6-35B-A3B (mlx-community group 64) + DFlash2, the minis' harnesses as in (w). Before =
main 853842d, after = this change; two trials each, alternating builds on one box, then Splash 1.5 on the same box.

**Where the time went.** Per-step logs (`INFERD_DEBUG=1`) of the 8k fleet (each turn adds ~1.2k tokens of tool
output and generates ~95): steps holding a prefill chunk were 66% of the step time with 8 agents in flight, 78% with
16 and 93% with 32, so the fleet was bound by prefill, not by the cache (hit rate 0.88 throughout) or the drafter. A
1,024-row turn at 8k took 421 ms (`decode_test followup`): MLX's bf16 gathered expert matmul 37%, attention 17%,
the dense QA8 GEMMs 16%, GDN 12%, and the 8-bit router as a **per-row GEMV, 9%**. In verify steps of several agents
the same expert matmul was 54% of the step, and the drafter's attention kernel 10% of a cycle with 8 agents.

**Changes** (all but the third apply only to MoE checkpoints; the 27B's output is byte-identical):
- `qa8g`: the routed experts on int8 activations (one scale per row per 64-group, as QA8) x the packed 4-bit expert
  weights on the integer tensor path, one row tile per expert (`MOE_QA8`, default on, every step that sorts by
  expert: prefill and verify steps of 16+ rows). The token rows are quantized once and read through the sort
  permutation, so the bf16 gather copy is gone too.
- The router (and shared-expert gate) as MLX's quantized GEMM with bf16 logits, as the reference computes them, for
  steps of 64+ rows (`MOE_ROUTER_GEMM`).
- Drafter attention on simdgroup matrices for blocks of up to 8 rows (`DRAFT_ATTN_MMA`; S^T = K Q^T, softmax, P V).

Engine (M5 Pro): a 1,024-row turn at 8k 421 -> 320 ms; four at once 1,461 -> 1,126 ms; 16k prefill 2,435 -> 3,096
tok/s (1,024-row chunks) and 2,692 -> 3,279 (2,048); verify steps of 8 agents x 8 rows 67 -> 58 ms, 16 x 4
71 -> 60 ms. The drafter's block for 8 agents x 8 rows 18.2 -> 11.5 ms (same acceptance).

**8k agent fleet** (64-agent pool, 2 rounds, 32 running, 32 snapshots), completed turns per minute (p95 first token):

| in flight | 8 | 16 | 32 |
|---|---:|---:|---:|
| main, trial 1 / 2 | 60.0 / 63.1 (4.8 s) | 69.3 / 68.2 (10.0 s) | 71.3 / 71.0 (20.9 s) |
| **this change**, trial 1 / 2 | **81.0 / 85.6** (3.8 s) | **86.0 / 86.6** (7.9 s) | **93.0 / 91.0** (16.2 s) |
| Splash 1.5 | 79.0 (7.1 s) | 77.9 (12.7 s) | 79.2 (29.1 s) |

**Follow-ups** (`conc.py --mode followup`, 96 snapshots), total tok/s at 1 / 4 / 8 / 16 / 32 agents, both trials
(slowest first token at 32):

| contexts | main | **this change** | Splash 1.5 |
|---|---|---|---|
| 4k | 126-131 / 216-219 / 285-288 / 347-351 / 406-408 (2.4 s) | 134-144 / **267-298** / **401-407** / **491-503** / **610-612** (1.9 s) | **159** / **356** / 353 / 355 / 358 (40.9 s) |
| 16k | 117-134 / 202-213 / 253-261 / 295-301 / 335-337 (4.4 s) | 123-128 / 237-250 / **334-349** / **396-403** / **467** (3.7 s) | **149** / **314** / 305 / 309 / 302 (49.5 s) |

Reading: the 35B fleet, the one fleet Splash led on the M5 Pro, now leads it at every load (+3% to +17%) with a
lower p95 first token, and follow-ups lead from 8 agents up (4k x 32: 1.7x Splash). Splash still leads one agent
(single-stream verify cycle) and 4 agents (by 16-25%).

Quality: the 35B against mlx_lm (4 x 2,048 tokens, chunks 1 / 24 / 256 / 1,536) keeps top-1 on every sequence; the
code sequence misses the long-prompt cos/KL floors as it does on main (cos 0.990 vs 0.996 at chunk 256, KL 0.098 vs
0.082). Per-position over 2k tokens of real text (fake-quantized expert inputs in mlx_lm, vs the unmodified model),
int8 expert activations add nothing measurable to what QA8's dense GEMMs already cost: KL 0.0076 / 0.0103 with
experts vs 0.0078 / 0.0097 without, top-1 agreement 96.3-96.5% vs 96.1-96.5%, perplexity unchanged. Greedy
speculation at 8 sequences diverges from plain decode at MoE near-ties on main and here alike (6-7 of 8). Gates:
27B `decode_test check` byte-identical to main at chunks 1 / 24 / 256 / 1,536; host tests pass; 27B follow-ups 4k at
1 / 8 agents 51-57 / 157-158 (main) vs 50-51 / 162-174 tok/s.

## (z) Current main on the Mac mini M6, the M4 Pro and the Mac Studio (5 November)

Builds: main 853842d–876d73d (the v0.4.0 engine for these paths; the 35B fleet change 5e666a0 came later and is not in the
M6 35B rows). Same weights and drafter for every engine; 0 errors in every cell unless stated.

**Mac mini M6, 32 GB, Qwen3.8-27B 4-bit + DFlash2** (jobs 350, 380):

| measure | inferd main | for reference |
|---|---|---|
| agent fleet on 8k (64-agent pool, 2 rounds), turns/min at 8 / 16 / 32 in flight | 13.97 / 13.81 / 13.38; back to back with Splash: 13.27 / 13.45 / 13.27 | Splash 1.5 (same session): 8.88 / 8.77 / 8.80; 0.2.0: 9.7 (GPU) |
| follow-ups 16k, 1 / 4 / 8 / 16 agents, tok/s, 8-bit KV | 26.5 / 70.8 / 63.0 / 64.1 | the 32 GB KV pool holds about four 16k contexts |
| the same with `KV4=1` | 33.9 / 72.9 / **95.1** / 85.1 (slowest first token at 16: 64.7 s) | Splash 1.5 (4 Nov, (o)): 32.6 / 69.6 / 86.4 / 88.6; KV4 on 1138540 (4 Nov): 92.6 / 88.2 at 8 / 16 |
| one agent cold, first token at 4k / 16k | 9.0–9.6 s / 39.2–39.5 s | |
| agent scenarios: 8 agents launched from a saved context / relaunched / resumed | 2.34 s / 1.72 s / 0.42 s | cold: 47.8 s |

**Mac mini M6, Qwen3.5-9B** (job 351, no drafter): follow-ups 16k x 1 / 4 / 8 / 16 agents 28.4 / 68.0 / 113.3 / **164.5**
tok/s (8-bit: 16.8 / 41.6 / 73.4 / 117.1); 8k fleets 31.4–33.0 turns/min (8-bit 23.3–25.7). 0.2.0 at 16 x 16k: 159.7
(8-bit 115.1); TensorFold 1.2.2: 22.8 (8.7).

**Mac mini M6, Qwen3.6-35B-A3B + DFlash2** (jobs 370, 371; before 5e666a0), follow-ups 16k at 4 / 8 / 16 agents: 24
snapshots 95.7 / 103.2 / 104.8 (re-reads contexts: on 32 GB snapshots come out of the KV pool); 8 snapshots 129.5 / 162.3 /
157.4; 8 snapshots + `KV4=1` 120.5 / 156.8 / 182.1 (slowest first token 3.4 s at 16). 4k x 16: 233.5. Fleet (KV4):
38.1–44.1 turns/min. Splash 1.5 on this box (job 001-moe-m6): 16k 209.8 / 206.2 / 208.9, fleet 43.5–44.0.

**Mac mini M4 Pro, 64 GB** (jobs 270, 330, 360; the Neural Engine split on by default): Qwen3.8-27B agent fleets 8.5–8.9
(8k) and 5.8–6.0 (16k) turns/min; follow-ups 4k x 1 / 4 / 8 / 16 24.8 / 51.8 / 60.3 / 65.1 tok/s. Qwen3.6-35B-A3B, 4k
follow-ups at 1 / 4 / 8 / 16 agents: with the drafter 107.1 / 83.1 / 96.2 / 133.3, without 85.8 / 152.1 / 152.4 / 211.4
tok/s (so `--draft none` from 4 agents on M1–M4); 16k: 81.1 / 84.8 / 92.7 / 114.4 vs 73.1 / 99.1 / 120.6 / 141.4.

**Mac Studio M5 Ultra, Qwen3.8-27B + DFlash2, follow-ups on main fea8080** (sw030, 2 trials; `run.sh 8332 64 2048 140 96
262144`), total tok/s (slowest first token):

| agents | 16k | 64k |
|---|---|---|
| 1 | 149.5 / 155.4 (0.12 s) | 140.1 / 126.9 (0.16–0.17 s) |
| 4 | 384.2 / 386.9 | 327.8 / 287.3 (0.48–0.52 s) |
| 8 | 514.5 / 500.2 | 369.2 / 372.6 (0.79–0.89 s) |
| 16 | 592.6 / 596.3 | 404.1 / 415.0 (1.53–1.61 s) |
| 32 | 730.6 / 722.3 (1.69–1.72 s) | 504.6 / 482.2 (**3.32–3.41 s**) |

Splash 1.5 (30 Oct, (b1)): the last of 32 agents at 64k waited 48.9 s. The 16k column agrees with the v0.3.0 3-trial
means (149.8 / 391.4 / 496.1 / 593.1 / 722.4; 48 / 64 agents 724.0 / 848.7, results/st030).

**Mac Studio, the 35B fleet change on the 27B** (abe67: fea8080 vs e67f642, 2 trials, 16k follow-ups, 1 / 8 / 32 agents):
152.1–159.0 / 490.6–493.6 / 721.6–723.4 vs 155.7–198.4 / 446.9–500.0 / 732.0 tok/s: level (the 27B's drafter now uses the
simdgroup-matrix attention too).

**Mac Studio, Qwen3.8-Flash-Next with 128 snapshots** (fnsnap, main fea8080, `run.sh 8333 64 2048 64 128 65536`, MTP=1, 2
trials), 16k follow-ups at 32 / 48 / 64 agents: 991.6–1,012.0 / 1,190.7–1,213.1 / **1,289.2–1,322.6** tok/s, slowest first
token 0.96–0.98 / 1.41–1.49 / 1.69–1.98 s. With 32 snapshots (v0.3.0, fn030) 64 agents had collapsed to 209–287 tok/s.

**Release v0.4.0 (eb32329) on the Mac Studio, Flash-Next** (fn040, `run.sh 8334 64 2048 64 128 65536`, MTP=1, 16k
follow-ups, 3 trials with a fresh server each, 0 errors), total tok/s at 1 / 4 / 8 / 16 / 32 / 48 / 64 agents (means):
160.2 / 339.2 / 532.0 / 791.2 / 1,061.5 / 1,214.2 / **1,339.6**; at 64 the trials gave 1,331.4 / 1,341.8 / 1,345.7 with
the slowest first token at 1.75–1.94 s; at 48, 1,203.7 / 1,205.2 / 1,233.8. Raw: results/fn040/conc.jsonl.

## (aa) The 27B gain of 0.4.0 under load is the drafter-attention kernel (`DRAFT_ATTN_MMA`), 5 November

A/B by a colleague and an external tester on the same Mac, release 0.4.0, Qwen3.8-27B 4-bit + DFlash2, follow-ups on
4k contexts, 512 tokens out, the server restarted with `DRAFT_ATTN_MMA=1 / 0 / 1 / 0` (alternating; two trials each),
total tok/s:

| agents | `DRAFT_ATTN_MMA=1` (default) | `DRAFT_ATTN_MMA=0` | 0.3.0-era main, earlier | per-stream median, =1 vs =0 |
|---:|---:|---:|---:|---:|
| 16 | **210.9 / 207.3** | 194.1 / 193.4 | 196.0 / 193.3 | 14.5 / 14.3 vs 13.1 / 13.2 |
| 32 | **232.2 / 230.7** | 216.5 / 213.1 | | 8.0 / 8.0 vs 7.4 / 7.3 |

First token 2.7–2.9 s median either way; one agent unchanged (~56 tok/s). Reading: the ~8% 27B gain of 0.4.0 under load
(+8% at 16 and 32 agents) is entirely the drafter's attention on simdgroup matrices ((y)); with it off, 0.4.0 matches
0.3.0. It does not change the 27B's output (the drafter only proposes; the target verifies).

## (ab) External M3 Max, 36 GB: 0.4.0 vs 1138540 (5 November)

An external tester's MacBook Pro M3 Max (30-core GPU, no neural accelerators, 36 GB), macOS 27.2, Xcode 27.2, release
0.4.0 (eb32329) against an earlier build of theirs (1138540, 4 Nov). Qwen3.8-27B 4-bit + DFlash2, server
`VISION=1 SPILL_GIB=64 ./run.sh 8300 16 1024 0 8 32768` (with `SPILL_DIR`). Single runs.

- `examples/run_all.sh`: 15/15 passed. The 13 timed demos took 2,152 s on 0.4.0 vs 2,279 s on 1138540 (about 6% less).
  Every accuracy check matched the earlier build: agent-handoff 19/19, agent-team 7/7 and 48/48 (x2), OCR 21/21,
  OCR compare 9/9 rounds, agent-swarm 24/24, agent-followups 24/24.
- coding-smoke: effort none 14.5/16 (http_client 0.50, file_tree_analysis 0.75), effort medium 15.5/16.
- users-at-once (~8k-token prompts, 1,024 tokens out): one user's first word 50.4 s (was 54.3), then 46.0 tok/s; four
  users 77.5 vs 61.4 tok/s total (+26%), the last user's first word 208 s (was 224).

Reading: 0.4.0 is a little faster than 1138540 on the M3 Max and as accurate. Long prompts remain the slow part there:
the Neural Engine split that took about a third off the M4 Pro's 8k first token ((v)) is not on by default on M3 (untested).

## (ac) Mac Studio, Qwen3.8-27B, 1–64 agents on 0.4.1 (5 November)

Release 0.4.1 (`./run.sh 8341 64 2048 140 192 262144`: 64 running, 192 snapshots), Qwen3.8-27B 4-bit + DFlash2,
`bench/studio/conc.py --mode followup`, 16k contexts, 512 tokens out per agent, 3 trials each on a fresh server, 0
errors. Total tok/s, mean (min–max), against the same test on 0.3.0 (st030):

| agents | 0.4.1 | 0.3.0 |
|---:|---:|---:|
| 1 | 149.9 (143–158) | 149.8 |
| 4 | 389.7 (383–399) | 391.4 |
| 8 | 515.6 (512–523) | 496.1 |
| 16 | 622.0 (618–624) | 593.1 |
| 32 | 737.7 (731–746) | 722.4 |
| 48 | 742.1 (732–747) | 724.0 |
| 64 | 893.9 (892–896) | 848.7 |

Reading: level at 1–4 agents, 2–5% faster from 8 agents up (the drafter-attention kernel, (aa)). The trials agree within
3%. Raw: [results/studio/st041-27b-16k-followups.jsonl](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/st041-27b-16k-followups.jsonl). The README
chart now uses these for the 27B's 1–64 points.

## (ad) Release 0.4.1 on the Mac minis, and the 27B at 128 agents x 3 (5 November)

**Mac minis, the published 0.4.1 tarball** (`./install.sh --model 27b`, `./run.sh start --model 27b`, the release's
defaults), Qwen3.8-27B 4-bit + DFlash2, `bench/studio/conc.py --mode followup`, 16k contexts, 512 tokens out, 3 trials
each on a fresh server, 0 errors. Total tok/s, mean (min-max), and the slowest first token:

| Mac | 1 | 2 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|---:|
| M6, 32 GB, defaults (8-bit KV) | 27.5 | 43.4 | 71.4 | 67.3 (37.7 s) | | |
| M6, 32 GB, `KV4=1` | 34.8 | 53.1 | 76.9 | **98.4** (95.7-100.6; 3.3 s) | | |
| M5 Pro, 64 GB, defaults | 49.3 | | 119.3 | 152.8 | 177.8 (4.9 s) | 179.4 (52.3 s) |

On the 32 GB M6 the default 8-bit KV pool holds about 91k tokens, fewer than 8 x 16k, so eight agents take turns through
the SSD tier; `KV4=1` doubles the pool and keeps all eight resident (its accuracy cost is in (o)). The M5 Pro levels off
from 16 agents at 16k. `examples/run_all.sh` passed 14 of 16 demos on both minis; the two coding-smoke demos need Node
and `tsx`, which those minis do not have. Raw: [results/minis-041-2026-11-05](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/minis-041-2026-11-05/).

**Mac Studio, Qwen3.8-27B at 128 agents, three runs** (`bench/quick64.py`, 16k contexts, 2 rounds, every answer
checked, the 0.4.0 engine): 950.8 / 936.6 / 935.5 tok/s, mean 941.0; wall power 292-294 W, 3.18-3.26 tokens per joule;
256/256 answers right and all 128 agents generating at once in every run. The README chart's 128-agent 27B point is
now this mean. Raw: [results/agents-at-once-2026-11-05](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/agents-at-once-2026-11-05/) (`run-b27-128*`).

## (ae) 128 and 160 agents on the Studio: past 1,600 tok/s, and three new defaults (7–8 November)

**Setup.** Mac Studio M5 Ultra, Qwen3.8-Flash-Next oQ4e + MTP.
- **Engine:** release 0.4.1, with only the server's settings varied.
- **Benchmark:** `bench/quick64.py`, unmodified. Each run primes N agents on 16k contexts, then runs 3 rounds of all
  agents taking a turn at once (512 tokens each, every answer checked).
- **Score:** the 3-round mean.
- **Power:** at the wall.
- **Trials:** a fresh server for every run.

Every run, its server line and its rounds are in [results/s128-2026-11-07](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/s128-2026-11-07/) (`runs.tsv`,
one JSONL per run).

**128 agents, five runs per setting** (4 Nov's setting first; each row adds one change):

| setting | runs (tok/s) | mean | > 1,500 |
|---|---|---:|---:|
| `128 2048 64 256` (5 Nov) | 1,489.6 · 1,477.8 · 1,486.6 · 1,473.4 · 1,493.4 | 1,484.2 | 0/5 |
| + `PREFILL_PRIO=128` | 1,518.8 · 1,538.3 · 1,507.8 · 1,501.1 · 1,523.8 | 1,518.0 | 5/5 |
| + 384 snapshots, 48 GiB KV | 1,578.1 · 1,583.6 · 1,587.0 · 1,588.2 · 1,563.1 | 1,580.0 | 5/5 |
| **+ `MTP_K=2`** | 1,591.3 · 1,612.7 · 1,598.0 · 1,612.5 · 1,609.1 | **1,604.7** | **5/5** |
| (rejected) + 4,096-token steps instead | 1,562.5 · 1,572.6 · 1,552.5 · 1,562.9 · 1,568.5 | 1,563.8 | 5/5 |
| (rejected) + `SNAP_GEN=512` instead | 1,532.9 · 1,526.4 · 1,531.0 · 1,542.9 · 1,540.1 | 1,534.7 | 5/5 |

What fixed what:

- **Late starts.** With the old `PREFILL_PRIO` (16), a round's new turns got only what 128 × 4 verify rows left of
  each step, so the slowest agent waited 38 s for its first token. With `PREFILL_PRIO=128` it waits 16 s.
- **Re-reading.** Too few snapshot slots made agents re-read their own last turn.
- **Step cost.** At 128 decoders, 3-row MTP blocks make every step cheaper.

Round 1 is ~1,390–1,460 in every setting, because there is no earlier reply for context-copy drafts to reuse.

**160 agents** (`160 2048 52 288`, `PREFILL_PRIO=160 MTP_K=2`, 222.7 GiB on a 222.7 GiB budget): 1,673.9 · 1,644.6 ·
1,656.7 · 1,635.9 · 1,668.0, mean **1,655.8 tok/s**, 5.51 tok/J, 2,400/2,400 answers correct.

The same 160 agents with 352 snapshot slots allocated 229.6 GiB (7 GiB over Metal's working-set budget), and over
budget there is no good way out:

| over-budget layout (229.6 GiB) | result |
|---|---|
| as is | 1,420.1 tok/s; GPU ~80% busy, the engine at 33–61% CPU |
| + `RESIDENCY=1` | ran out of GPU memory at the prime |
| KV pool lowered to fit (`KV_FIT=1`) | 494 tok/s; the pool no longer held the agents' contexts |

**New defaults (8 November)**, checked on a build of this change with no tuning settings:

- **`PREFILL_PRIO` = `max_running`** (was 16).
  - Flash-Next 128 agents, F's layout: 1,604.7 tok/s.
  - 27B 64 × 16k: 974.4 tok/s against 963.6 with the old 16; round 3's slowest first token 6.8 s instead of 17.3.
- **`MTP_WIDE` = 96:** above 96 decoders, MTP verifies 3 rows.
- **An over-budget start-up warning:** it names what to lower, snapshot slots first; `run.sh` repeats it on stderr.
  `KV_FIT=1` lowers the pool instead, but as the table shows that is rarely the right fix.

Logits are byte-identical to the previous build at chunks 1, 24, 256 and 1,536, and speculative output equals plain
decode (one exact tie). The new defaults are single trials, except where noted.

## (af) No neural accelerators: 8-row tiles, a block policy for them, and spare tile rows as verify rows (15 November)

**Setup.** MacBook Pro M3 Max (30-core GPU, 96 GB, no GPU neural accelerators), macOS 27; Qwen3.8-27B 4-bit + DFlash2.
- **Engine:** branch `perf/decode-throughput` on top of 0.4.2, not released. Each comparison is one build with the new
  paths switched by environment (`SG_TILES`, `SG_POLICY`, `SPEC_FILL`), except the 0.4.2 row of the first table.
- **Load:** the engine alone on a private socket; N streams start together on 512-token prompts that are already in
  the prefix cache (480 of 512 tokens cached, so a turn is nearly all decode) and generate 256 tokens each, greedy.
  tok/s = the tokens emitted while all N streams were decoding, over that window. The `spec_test` runs in part 3 use
  2,048-token prompts and 192 tokens.

**1. 8-row tiles (`SG_TILES`).** `qmv_wide` keeps 1–5 rows and `mlx_qmm_sg` starts at 6 rows with row tiles in 8-row
steps (0.4.2: 1–10 rows and 11+). Plain decode steps are 21–36% faster at 6–10 rows and 3–7% at 12–32; prefill is
3–5% faster at chunks of 512–2,048. Logits are byte-identical to 0.4.2 at chunks 1, 24, 256 and 1,536. Server, median
of 3 rounds (the two builds ran one after the other, not alternated):

| Streams | 1 | 2 | 3 | 4 | 5 | 6 | 8 | 10 | 12 | 16 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.4.2 | 42.9 | 57.6 | 68.3 | 71.2 | 74.5 | 81.8 | 94.8 | 102.5 | 103.6 | 103.7 |
| 8-row tiles | 45.4 | 59.5 | 74.0 | 79.8 | 77.1 | 92.4 | 96.8 | 100.8 | 103.6 | 104.2 |

**2. Block policy (`SG_POLICY`) and fill rows (`SPEC_FILL`).** A row tile costs the same full or not (8 streams: 28
verify rows cost what 32 do) and a 16-row step costs about twice an 8-row one. So the policy starts at block 8 for one
or two streams and at 4 above, lets the tuner choose among 2/3/4/5/8, and gives a lone greedy stream 8-node trees.
Fill rows then spend what the blocks leave over: on a decode-only chain step the spare rows of the last tile go out as
extra verify rows, one a sequence per round, best running acceptance first. Median of two alternating passes (old,
policy, fill, fill, policy, old) of two rounds each, all on the 8-row-tile build:

| Streams | Old rule | Policy | Policy + fill | Policy + fill vs old |
|---|---|---|---|---|
| 1 | 45.4 | 53.2 | 55.6 | +22% |
| 2 | 60.2 | 61.5 | 63.7 | +6% |
| 3 | 73.5 | 70.3 | 79.0 | +8% |
| 4 | 80.7 | 80.0 | 81.5 | +1% |
| 5 | 77.6 | 82.2 | 89.4 | +15% |
| 6 | 93.5 | 93.3 | 94.2 | +1% |
| 7 | 86.0 | 86.3 | 96.8 | +13% |
| 8 | 95.7 | 100.5 | 100.2 | +5% |
| 10 | 99.5 | 101.3 | 101.5 | +2% |
| 12 | 102.8 | 102.8 | 106.6 | +4% |
| 14 | 103.1 | 104.5 | 107.7 | +4% |
| 16 | 102.5 | 109.4 | 110.0 | +7% |

- **Fill rows pay off the tile boundaries:** 3, 5 and 7 streams gain 9–12% over the policy alone and 12 and 14 gain
  3–4%; 4, 6, 8, 10 and 16 are within 2%. 8,129 spare rows in 7,477 cycles committed 5,209 tokens (64%).
- **The policy alone loses 4% at 3 streams** (12 rows in a 16-row tile); the fill rows repay it, so the two are
  defaults together.
- **One stream** (two alternating passes of 5 rounds): 8-node tree 55.5 (55.5–55.6), block-8 chain 55.2 (53.7–57.6, the
  same sequence in both passes as the tuner explores), 16-node tree 45.4.
- **Lossless:** output with fill rows equals output without them byte for byte at 3, 5 and 7 streams, and every
  difference from plain decode is a near-tie (top-2 gap ≤ 0.25 logits in mlx_lm; the limit is 0.5).

**3. Where a speculative cycle goes.** `PROF_KERNELS=1` in `spec_test` (each dispatch alone in its own command buffer,
which overstates the small kernels), kernel ms per cycle:

| Streams × block (rows) | All kernels | 4-bit GEMM | GDN replay | GDN step | Verify attention | Drafter attention |
|---|---|---|---|---|---|---|
| 1 × 8 (8) | 107.0 | 95.8 (90%) | 1.9 (1.8%) | 2.0 | 2.2 | 0.5 |
| 8 × 4 (32) | 277.0 | 244.4 (88%) | 9.8 (3.5%) | 5.5 | 6.9 | 2.0 |
| 16 × 4 (64) | 513.6 | 454.2 (88%) | 19.2 (3.7%) | 10.4 | 11.9 | 4.0 |

Whole cycles agree. `spec_test`, GPU ms per cycle, two runs of each in turn (`SKIP=replay` is timing only: the state
never advances and the output is wrong; `STATE_BF16=1` keeps the GDN state in bf16 and is not lossless, the runs take
other token paths):

| Streams × block | Default | `SKIP=replay` | `STATE_BF16=1` |
|---|---|---|---|
| 1 × 8 | 104.0, 103.9 | 102.2, 102.3 (−1.6%) | 103.3, 103.4 (−0.6%) |
| 8 × 4 | 287.1, 276.4 | 268.1, 266.1 (−3.7%) | 270.8, 270.2 (−2.2%) |
| 16 × 4 | 511.2, 511.7 | 491.4, 491.6 (−3.9%) | 500.4, 500.3 (−2.2%) |

(8 streams: against the second default run, which matches the profile's 277.0; the first read 4% high.)

Reading: without neural accelerators the 4-bit GEMM is the cycle, so what pays is using every row of every tile.
Folding the replay into the next cycle's `gdn_step` removes one of three passes over the state, about half of the
replay: 1–2% here, so it was not built on this evidence. With neural accelerators the GEMMs are several times
faster and the state traffic is a larger share; `SKIP=replay` (timing only) reads that ceiling in one run.

Caveats: one machine, short contexts (512-token prompts through the server, 2,048 in `spec_test`), 256 tokens. Two
rounds per server start measure a tuner that is still exploring (two streams read ~67, ~60.5, ~66 tok/s in rounds 0, 1,
2, reproducibly). One start of the policy configuration read 50.8 tok/s at one stream against 55.0–55.6 on four other
starts of the same path, unexplained. `SG_TILES` is on by default up to 40 GPU cores on the strength of this one
30-core machine; the M4 Pro, M4 Max and 40-core M3 Max are unmeasured, and the 80-core M3 Ultra keeps the 0.4.2
routing. Fill rows on W4A8 / QA8 tiles (neural accelerators) are unmeasured and off by default.

Raw rows: [results/m3max-2026-11-15](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/m3max-2026-11-15/) (its `README.md` names each file).

## (ag) M3 Max prefill: the Neural Engine split, the cause of the cut replies, and a 20-unit default (15 November)

**Setup.** MacBook Pro M3 Max (30-core GPU, 96 GB, no GPU neural accelerators), macOS 27; Qwen3.8-27B 4-bit + DFlash2;
branch `perf/decode-throughput` on top of 0.4.2, not released. Server runs: the engine alone on a private socket
(16 running, 1,024-token steps, 6 GiB KV, 24 snapshots), N streams start together on 2,048-token prompts that are not
in the cache, greedy. Raw rows: [results/m3max-2026-11-15](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/m3max-2026-11-15/).

**1. The Neural Engine beside this GPU.** `tools/ane_probe`, one FFN slice (hidden 5,120, int8 weights), best ms per
evaluation:

| Rows | 20 units, W8A16 | 20 units, int8 activations | 1 unit, W8A16 | 1 unit, int8 activations |
|---|---|---|---|---|
| 64 | 4.79 (4.2 TFLOPS) | 4.86 (4.1) | 0.64 (1.6) | 0.59 (1.7) |
| 256 | 9.52 (8.5) | 8.62 (9.3) | – | – |
| 1,024 | 35.08 (9.2) | 28.40 (11.3) | 2.19 (7.4) | 1.92 (8.4) |
| 2,048 | 66.83 (9.6) | 53.34 (12.1) | – | – |

**2. Prefill by units on the Neural Engine.** `decode_test prefill`, 4,096 tokens, tok/s, two passes (the second in
reverse order; 18, 19, 21 and 22 are from a second sweep):

| `ANE_UNITS` | 0 | 16 | 18 | 19 | **20** | 21 | 22 | 24 | 28 | 32 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1,024-row chunks | 175 / 174 | 234 / 236 | 246 / 248 | 252 / 254 | **257 / 260** | 250 / 253 | 245 / 247 | 235 / 237 | 216 / 217 | 197 / 198 |
| 2,048-row chunks | 176 / 177 | 247 / 248 | 261 / 262 | 268 / 270 | **270 / 270** | 263 / 265 | 258 / 258 | 248 / 248 | 224 / 224 | 199 / 199 |

- **20 units is the balance:** +47–49% at 1,024-row chunks and +53% at 2,048. Per layer at 1,024 rows the GPU's share
  of the FFN takes 30.1 ms and the Neural Engine's 30.4 ms, and the GPU then waits 0.4 ms (`ANE_PROF`). At 16 units
  the GPU's share is 36.4 ms against 24.4.
- Logits with the split: part 4.

**3. The cut replies of 0.4.1: cause and fix.** With the split, several agents and a drafter, replies ended after 2–3
tokens (M4 Pro, 0.4.1 defaults: 13 of 16 agent turns at 8 agents; M6 `ANE_UNITS=24`: up to 42 of 48), and 0.4.2 turned
the split off by default.
- **Cause.** A step that takes the split runs while it is encoded: `ffn_split` commits and waits three command buffers
  per layer inside `encode_step`. The scheduler wrote a lone decoder's host-built token tree into the input rows after
  `encode_step`. In a step it shares with another sequence's prompt chunk (1,024 rows or more) the layers had already
  run, so the tree rows were verified as the previous step's tokens and `tree_accept` committed wrong ones. A single
  agent never shares such a step and a run without a drafter has no trees, which is why both were unaffected.
- **Fix.** The scheduler installs the trees before `encode_step` when the step takes the split (`Qwen35::ane_rows`).
- **Check.** 8 cold streams × 128 tokens. Every generated token is compared with mlx_lm's top-1 at its position,
  teacher-forced on the stream's own prompt and output; the gap is the top-1 logit less the logit of the token the
  server emitted, and a gap above 0.5 counts as wrong (smaller ones are near-ties that different arithmetic resolves
  differently). `TREE_SEQS=8` gives every decoder a tree, so that most streams share split steps:

| 8 cold streams | Wrong tokens of 1,024 | Worst gap (logits) | All first tokens (s) | Wall (s) |
|---|---|---|---|---|
| GPU alone | 0 | 0.250 | 95.65 | 104.82 |
| 20 units, before the fix | 2 (both in the first stream) | 24.109 | 71.46 | 80.54 |
| 20 units, with the fix | 0 | 0.375 | 72.31 | 81.66 |
| `TREE_SEQS=8`, GPU alone | 0 | 0.125 | 96.59 | 106.35 |
| `TREE_SEQS=8`, 20 units, before the fix | 65 (in 7 of the 8 streams) | 24.109 | 70.75 | 84.36 |
| `TREE_SEQS=8`, 20 units, with the fix | 0 | 0.375 | 70.58 | 80.33 |

- Steps that do not take the split are unchanged by the fix: with the split off, logits are byte-identical to the
  build before at chunks 24, 256 and 1,536, and `decode_test bench` reads the same on both (1 / 4 / 8 / 16 rows:
  58 / 78 / 98.5 / 152 ms).
- 4 cold streams × 64 tokens: all first tokens 47.69 → 35.55 s, wall 50.82 → 38.93 s.

**4. The default.** `Qwen35::ane_units_default` now returns 20 on a 30-core M3 Max with a Metal budget above 64 GiB
(the 96 GB configuration, the one measured) for the 27B's FFN shape (34 units), and 0 elsewhere; `ANE_UNITS` overrides
it and 0 turns the split off. The build with that default, with nothing in the environment against `ANE_UNITS=0`:

| | Nothing set (20 units) | `ANE_UNITS=0` |
|---|---|---|
| Start to listening | 10.2 s | 8.1 s |
| Metal memory: model + state + scratch (allocated, with a 6 GiB KV pool) | 20.8 GiB (29.5) | 20.5 GiB (29.2) |
| 4k prefill, 1,024-row chunks, two passes | 258 / 261 tok/s | 173 / 170 tok/s |
| 8 cold streams × 128 tokens: all first tokens / wall | 71.37 / 80.38 s | 95.49 / 104.63 s |
| – tokens more than 0.5 logits under mlx_lm's top-1, of 1,024 (worst gap) | 0 (0.375) | 0 (0.250) |
| Warm decode at 1 / 2 / 4 streams, first pass | 55.5 / 66.6 / 82.7 tok/s | 55.7 / 66.4 / 81.5 tok/s |
| – second pass | 49.8 / 61.6 / 80.0 tok/s | 51.5 / 63.3 / 78.2 tok/s |

- **Decode is level.** Warm turns on 512-token cached prompts as in (af), medians of 3 rounds × 256 tokens, the two
  configurations in turn (`ANE_UNITS=0` first in each pass). The second pass read 3–10% lower for both, which is the
  machine's state and not the split (below).
- **Logits.** `decode_test check` runs its four 2,048-token sequences in one step, so under the default chunks of 256
  (1,024-row steps) and 1,536 take the split; chunk 24 does not and is byte-identical to the build before. Against
  mlx_lm (`ref_logits.py compare-bin`), cos per sequence with the split (GPU alone in brackets):

| Chunk | Sequence 0 | 1 | 2 | 3 | Largest KL |
|---|---|---|---|---|---|
| 256 | 0.99814 (0.99859) | 0.99976 (0.99981) | 0.99951 (0.99972) | 0.99717 (0.99781) | 0.0034 (0.0019) |
| 1,536 | 0.99851 (0.99915) | 0.99968 (0.99979) | 0.99963 (0.99979) | 0.99801 (0.99881) | 0.0032 (0.0016) |

- Top-1 is right on every sequence and the tool passes all four at both chunks; its limits at this length are cos ≥
  0.995 and KL ≤ 0.03 (0.99 / 0.05 on sequence 0). The split is deterministic (a second run is byte-identical), and
  with `ANE_UNITS=0` the logits are byte-identical to the build before at chunks 256 and 1,536.
- **`decode_test bench`** never takes the split. 1 / 4 / 8 / 16 rows, this build and the one before it in turn: 57.2 /
  77.8 / 98.6 / 151.7 ms against 57.6 / 85.3 / 98.6 / 151.7, then 57.5 / 77.8 / 98.7 / 151.7 against 57.3 / 81.5 /
  98.5 / 151.7.
- **The machine's state moves these numbers more than the split does.** Straight after the seven minutes of server
  load of the decode comparison the same bench read 60–64 / 91–94 / 105–109 / 154–156 ms three times, and a minute
  later the values above. The 4-row step is the least stable: 77.8–78.2 ms in most runs of either build, 81.5–94.2 in
  the others. Other applications were open throughout (a browser and a music player each held about one CPU core when
  sampled) and temperature was not instrumented, which is why every comparison here alternates the two sides.
- **The committed source** adds the `ANE_UNITS=0` hint to the Neural Engine's failure messages and the memory
  condition of the default to the build measured above. Checked again on it: logits byte-identical at chunks 24, 256
  and 1,536; 8 cold streams 71.29 s to all first tokens, wall 80.33 s, 0 of 1,024 tokens above the gap (worst 0.375);
  bench 58.3 / 87.0 / 100.5 / 152.3 ms.
- **Speculative output against plain decode** on that build (`SPEC_STRICT=1 spec_test`, 4 sequences × 128 tokens). On
  24-token prompts 2 of 4 sequences are identical; the other two differ at the positions and with the tokens that
  0.4.2 shows on this machine (sequence 1 at an exact tie in mlx_lm; sequence 0, the repetitive prompt that the
  release gate reports and does not judge, at a gap of 1.5 logits). On 2,048-token prompts, which prefill through the
  split, 3 of 4 are identical and the fourth differs at a near-tie (gap 0.125). `tie_check.py` finds 0 judged
  differences above the 0.5 gap in both.
- **Memory.** Loaded, the split holds 0.3 GiB of Metal buffers and the server keeps 0.5 GiB more free
  (`ANE_MARGIN_GIB`), so an automatic KV pool is 44.5 GiB against 45.3 (44,828 blocks against 45,649: 26k tokens of
  8-bit KV, under 2% of the pool here).

**Caveats.**
- One machine, with 96 GB, on macOS 27. The 36 GB configuration of the same chip is left off: the split was not run
  on it, and memory is where it differs. The 0.8 GiB that the split takes from an automatic KV pool is under 2% here;
  a 36 GB machine's automatic pool is around 6 GiB (the figure a 36 GB M4 Max logged, MACHINES.md), so there it would
  be about an eighth. `ANE_UNITS=20` is the setting to try on it.
- The cold rows are one run each. Power and temperature were not measured, and other applications were open.
- The split has no GPU fallback: if the Neural Engine cannot compile, load or run a function the process exits. Its
  message now says that `ANE_UNITS=0` runs without the split.
- With the default, logits after prefill steps of 1,024 rows and more differ slightly from older builds (the table
  above), so a byte-for-byte comparison with an older build needs `ANE_UNITS=0`. That includes `decode_test check` at
  chunks of 256 and more, and so the logits step of the release gate on this machine now runs through the split.
- The M4 / M4 Pro default (26 units in 0.4.0–0.4.1) is not restored: the ordering explains the replies cut there, but
  the fix was not run on those machines. An agent fleet with `ANE_UNITS=26` at 8 and 16 agents would settle it.
  (Settled after the merge: on the M4 Pro the fixed build gave 0 of 96 short replies at `ANE_UNITS=26` and 6.9–7.3
  turns/min against 5.06 with the split off, and 0.4.4 restores the default.)
- The split speeds prefill only. A decode-sized split (64-row functions for 16 streams × 4 rows) was not built.
  Estimate, not a measurement: the probe runs 20 units in 4.8 ms at 64 rows, the balance would be near 12 units and a
  layer's FFN would go from about 4.5 to about 3.0 ms; against that stand three command buffers and two host waits
  per layer and the per-layer re-quantization of the Neural Engine's weights, which a 1,024-row step amortizes and a
  64-row step does not.

## (ah) External Mac Studio M5 Max 128 GB, 0.4.1: default 128 GB sizing and a 32-agent run (9 and 13 November)

An external tester's Mac Studio M5 Max (40-core GPU, 128 GB; a desktop, not the development laptop), macOS 27.2
(26B118), the v0.4.1 macos27 prebuilt (`4ad756ad`), Qwen3.8-27B 4-bit (`mlx-community` @ 10c35caa) + DFlash2
(`incoai` @ 015e795). Xcode is not installed on this machine, so the official prebuilt was used. No non-default
`KV8` / `SPEC*` / `W4A8` / `ANE*` / `NAX` / `LANE` / `QMST` / `ADMIT` / `CASCADE` knobs. Listen 127.0.0.1:8300,
`step_tokens` 1024, `max_ctx` 147456. Greedy, thinking off, `max_tokens` 512. Host uptime was about 7 days on
9 November and about 11 days on 13 November. LM Studio was present but not serving; another local
OpenAI-compatible server on port 8000 was stopped for the runs. Raw:
[results/m5max-studio-128g-0.4.1/](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/m5max-studio-128g-0.4.1/).

**9 November, `./run.sh start --model 27b`** (the 128 GB default: 16 agents, 24 GiB KV, 30 snapshots, max ctx
147456, SSD tier 96 GiB). Start-up: `GPU budget 107.5 GiB; model + state + scratch 21.9, drafter 2.8, PF8 0.0, KV 24.0 -> 48.7 allocated`.
Fresh server after `release_gate.sh` (PASS). `conc.py --mode followup` at 16k, single trial, 0 errors:

| 16k × N | 1 | 4 | 8 | 16 |
|---|---:|---:|---:|---:|
| total tok/s | 90.4 | 221.0 | 266.0 | 314.7 |
| first token median / max (s) | 0.21 / 0.21 | 0.53 / 0.53 | 0.93 / 0.93 | 2.86 / 3.1 |

`examples/agents-at-once` (`quick64.py`): 8 × 4k PASS 16/16, 356.1 tok/s; 16 × 16k PASS 32/32, 371.4 tok/s, all
agents decoding at once. Against the published Studio M5 Ultra 27B + DFlash2 cells in (b1), these totals are about
55–62% (half the GPU cores).

**13 November, the same machine and build, at 32 agents** (`./run.sh start --model 27b --agents 32 --kv 48 --snapshots 64`),
requested on issue #3 to see whether a desktop 128 GB Mac can use more than the laptop-like default. Every 32-agent
start printed the same memory line: `GPU budget 107.5 GiB; model + state + scratch 29.1, drafter 4.3, PF8 0.0, KV 48.0 -> 81.4 allocated`
(under budget; 48,395 KV blocks, ~1.5M tokens, 96 slots).

Three `conc.py --mode followup` sweeps at 16k × 1/4/8/16/32, 0 errors in all 15 cells. Rep 1 was the first sweep after
a fresh start, with no cooldown. Before each later rep, inferd was stopped, the machine sat 240 s with the port closed,
the server was started, the sweep ran immediately, and the server was stopped again. The SSD spill directory was left
in place across restarts, as `run.sh` does by default. `thermalState` 0 (nominal) at the start and end of every
cooldown-protocol run; no `pmset` thermal warnings. Median (range) of the three reps:

| 16k × N | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| total tok/s, median (range) | 94.5 (93.8–98.9) | 231.1 (226.2–235.3) | 312.2 (308.3–318.2) | 306.5 (305.7–315.7) | 344.5 (342.1–347.5) |
| per-stream median tok/s, median (range) | 98.1 (97.2–102.7) | 64.8 (63.1–65.6) | 42.7 (42.2–43.3) | 21.8 (21.6–22.2) | 12.7 (12.5–12.7) |
| first token median, range (s) | 0.20–0.20 | 0.56–0.61 | 0.94–0.99 | 2.53–2.94 | 6.31–6.82 |
| first token max, range (s) | 0.20–0.20 | 0.56–0.61 | 0.94–1.00 | 2.77–3.18 | 6.69–8.06 |

Per-rep total tok/s (rep 1 had no cooldown):

| 16k × N | 1 | 4 | 8 | 16 | 32 |
|---|---:|---:|---:|---:|---:|
| rep 1 | 94.5 | 235.3 | 312.2 | 305.7 | 342.1 |
| rep 2 | 93.8 | 226.2 | 318.2 | 306.5 | 344.5 |
| rep 3 | 98.9 | 231.1 | 308.3 | 315.7 | 347.5 |

Per-rep first token median / max (s):

| 16k × N | 1 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|
| rep 1 | 0.20 / 0.20 | 0.61 / 0.61 | 0.99 / 1.00 | 2.94 / 3.18 | 6.82 / 8.06 |
| rep 2 | 0.20 / 0.20 | 0.57 / 0.57 | 0.94 / 0.94 | 2.65 / 2.90 | 6.82 / 7.33 |
| rep 3 | 0.20 / 0.20 | 0.56 / 0.56 | 0.95 / 0.95 | 2.53 / 2.77 | 6.31 / 6.69 |

On the same evening, two default-sizing cells (`./run.sh start --model 27b`, 16 / 24 / 30) used the same stop / 240 s
cooldown / restart protocol: 323.7 and 324.6 tok/s, first token 2.05 / 2.30 and 2.13 / 2.42 s. Their start-up memory
line matched 9 November (48.7 allocated, 24,197 KV blocks, 46 slots). That default is about 6% faster at N=16 than the
32-agent sizing's median 306.5 (first token 2.53–3.18 s). The 32-agent sizing's benefit is that N=32 runs cleanly, at
a median 344.5 tok/s (342.1–347.5).

The N=16 dip in the sweep (median 306.5 tok/s) looks like a run-order effect rather than the 32-agent
sizing: in a follow-up check on 14 November 2026 JST with the same 32-agent sizing, N=16 run alone after a
fresh restart gave about 345 tok/s aggregate (two runs: 345.8, 343.8), versus about 330 when run right after
N=8. Those follow-up runs had `INFERD_DEBUG=1` enabled; the cause of the order effect is not yet identified.

`agents_at_once` 32 × 16k (`quick64.py`), on the rep 1 server without a restart: PASS, 64/64 answers correct, all 32
decoding at once; 320.0 then 425.1 tok/s, overall 372.6; prime 421.8 s. (The 9 November 16 × 16k cell was 371.4
overall.) The SSD spill tier reached its 96 GiB cap during that first session.

## Engine-level measurements

Not product comparisons, but the measurements the design decisions rest on (Mac Studio M5 Ultra unless stated).

| Measurement | Value | Source |
|---|---|---|
| Memory bandwidth, streaming read 1–16 GiB | 1,135–1,142 GB/s (peak, 256 GB Studio; 7 Dec re-measure: 1,130 median of the high mode, 359 of the low mode a short run often lands in; 512 GB Studio 1,004 / 329: [#9](https://github.com/Incept5-AI/inferd/issues/9)) | [results/micro-2026-10-29-r2.txt](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/micro-2026-10-29-r2.txt) |
| fp16 GEMM 4096³, best tile (128×64) | 124 TFLOPS | same |
| Decode-shaped GEMM (27B MLP, 5120 → 17408), M = 1 → 64 rows | flat at 0.23–0.24 ms (~760 GB/s) | same |
| int8 × int8 → int32 tensor rate | 223 TOPS | the study log, "W4A8" |
| All linear layers per step, default routing (`qmv4` at M = 1, W4A8 above), M = 1 / 5 / 16 / 24 | 16.7–17.1 / 19.6 / 20.2 / 24.5 ms (weight-read floor 14.0 ms) | [results/studio/night2.log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/night2.log) |
| Host overhead per step | ~0.5 ms (MLX: 8.6 ms) | the study log, "Native engine, day 1" |
| Raw batched decode, 64 sequences × 2k (no speculation) | 865 tok/s (unscheduled MLX: 591) | the study log, "Ragged batches" |
| SSD tier restore, 3 agents × 5.3k tokens (MacBook Pro M5 Max) | follow-up TTFT 0.24–0.33 s vs 7.2 s re-prefill; replies identical | the study log, "SSD tier" |
| Persistent SSD tier across a restart (Studio, 3 × 5.3k) | 6 of 6 replies identical; ~0.23 s restore vs 3 s re-prefill | [results/studio/persist.log](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/studio/persist.log) |

---

## Caveats, contradictions and open items

**Noise and conditions**

- Nearly every cell is a single run. Single-agent cells on the Studio vary ±10% between runs of the same build.
- **Long uptime** slows the Studio: 128k × 4 gave 225 tok/s at the end of a 21-cell sweep and 249–256 on a fresh
  server; the KV allocator fix covers part of it, the rest is unexplained.
- **Thermal and power:** the MacBook Pro M5 Max laptop throttled during end-to-end A/Bs (plain decode drifted from 32
  to 45 ms per step) and was often on battery, so its numbers (the competition prompt, SSD-tier timings, `lane4`) are
  indicative only.
- **Refused requests:** Splash 1.5.0 returned HTTP 503 for 32 of 96 requests in both 64-agent fleet cells. Its
  turns-per-minute there counts only served turns.
- **Smoke cells:** every row in (e), and the A/B rows in (b2), are smoke or targeted runs, not milestone sweeps.
- **Greedy text differs between builds and engines.** inferd's int8 activation and 8-bit KV paths change near-tie
  tokens, so the generated text (and its length) differs from Splash's and from earlier builds. Turns per minute is
  comparable within one night's runs (reply lengths were 110–167 tokens a turn for both engines), not across builds.

**Contradictions found in the sources**

| Item | Sources disagree | What this document uses |
|---|---|---|
| Splash 1.5.0 peak wired memory on the Studio | the study log and the 30 Oct report: 224 GiB; [splash-mem.tsv](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/splash-mem.tsv) maximum: 211.4 GiB | The raw 211.4, with the discrepancy noted. The 224 may come from a sample not in this file |
| Splash at 64 agents on the M5 Pro, 16k | the study log lists it as "–"; the raw file has a 64-agent cell (11.96 turns/min, 32 refused) | The raw cell, with the refusal caveat |
| Qwen3.6-35B-A3B prefill on the Studio | The raw file holds two sessions (~1,960 and ~7,163 tok/s at 4k) | The second session, as the study log does; both are listed |
| One agent at 16k on the Studio | 147 (milestone), 142 (0.1.0, quoted in `backends/metal/README.md`), 136 (inferd14), 147 / 157 (inferd14r) | All listed; treat as 136–157 |
| 256k × 1 on the 0.1.0 build | 102 ([inferd11](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd11-agents.jsonl)) and 111 ([inferd12](https://github.com/Incept5-AI/inferd/tree/v0.7.2/results/cmp/inferd12-agents.jsonl)); README quotes 111 | Both listed |
| Engine versions in the 30 Oct report | The 30 Oct internal report compared against Splash 1.3.2 and Kapitsa 0.1.37 (19–22 Oct, raw not in repo); the head-to-head used Splash 1.5.0 and Kapitsa 0.2.24 | The head-to-head only |

**Pending or not run**

- Other models on the minis: **Gemma-4-31B on both minis** (no result files) and **Muse Glimmer 30B × 16 agents on the
  M6** (the row is missing from the file).
- Mini fleets: 64 agents at 16k on the M6 and at 32k on the M5 Pro, and the Neural Engine split on the M5 Pro (its
  microbenchmark gain was +3%, below run-to-run noise in a fleet).
- languages-benchmark v2 (120 tests) on inferd.
- Splash at 16k × 32, 32k × 32 and 256k × 8 on the Studio.
