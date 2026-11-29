# Benchmarks

inferd is built for many agents with long contexts on one machine. This page leads with that, then shows single-user
numbers (including the cells where other engines are faster), then output quality. Every number below was measured
between 30 Oct and 29 Nov 2026; earlier releases' measurements are in [RESULTS.md](RESULTS.md).

## How we measure

- **Agents at once on a Mac (`quick64.py`):** N agents each prime their own context (16k tokens unless stated), then
  every agent takes a turn at the same moment, for three rounds. Every answer is checked. The score is total generated
  tokens per second, the mean of the three rounds. Round 1 is always lower, because nothing is cached yet to draft from.
- **Agent follow-ups on a DGX Spark (`conc.py --mode followup`):** N agents each hold a conversation at 4k, 16k or 64k
  tokens and send their next turn at once; aggregate end-to-end tok/s with 512 tokens out. First-token times are
  recorded beside each point.
- **Single user (`speed.py`, `engine/gate/ctxbench.py`):** one stream, cold prefill and decode, with a nonce in every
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

## 1. Many agents on one Mac Studio

| **1,750 tok/s** (fast) / **1,825 tok/s** (legacy) | **1,560 tok/s** (fast) / **1,508 tok/s** (exact) | **0 errors** |
|---|---|---|
| Qwen3.8-Flash-Next, 160 agents x 16k, one Mac Studio M5 Ultra 256 GB | the same, 64 agents x 16k | every answer correct in every round of every run |

Release build, `quick64.py` unmodified, MTP drafting (K2), 3 rounds, a fresh server per run, mean ± standard deviation
of 3 runs (29 Nov):

| Agents x 16k | exact | fast | legacy⁶ |
|---|---:|---:|---:|
| 64 | 1,507.9 ± 22.8 | 1,560.4 ± 29.6 (512 GB Studio: 1,632.2, mean of 2) | 1,564.3 ± 10.8 |
| 160 | does not fit (bf16 KV) | 1,749.8 ± 70.6 | 1,824.9 ± 20.0 |

At 160 agents the `legacy` preset (the 0.4.x settings, `INFERD_PRESET=legacy`) is ahead of `fast`; both are shown.
Priming every agent's 16k context takes about 225 s at 64 agents and 620-640 s at 160. Earlier builds reached 1,898
(160 agents, 26 Nov) and, on the 512 GB Studio, 1,948 at 384 agents (27 Nov), both under `legacy`
([History](#8-history)).
The earlier records were single runs or one evening's series. The release build is not slower than the build before
it: on the 512 GB Studio, an interleaved A/B at 64 x 16k (fast, fresh server per run, 192/192 answers each) measured
the release build at 1,628.5 / 1,635.8 (mean 1,632.2) against the previous build's 1,618.9 / 1,627.6 (mean 1,623.3).
The 256 GB Studio's release means above were taken on that box tonight and run about 5% lower than the 512 GB box; the
same interleaved A/B on the 256 GB Studio itself gave 1,546.1 ± 3.3 (release) vs 1,557.1 ± 21.7 (previous build), within
noise. The difference from the 28 Nov figures is that box running lower tonight, not the code.
No competitor bar is shown because no engine we tested completed a run at these sizes: on the
27B at 64 x 16k on the same Studio, TensorFold 1.3.2, Splash 1.7.0 and oMLX 0.8.2 all failed to prime (one run, 21 Nov;
[section 3](#3-agents-on-macs)).
Against other engines on the same Studio at 8-32 agents, see [section 3](#3-agents-on-macs): 2.7-5.7x oMLX 0.8.4,
2.5-4.3x TensorFold 1.3.7.

## 2. Agents on a DGX Spark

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

## 3. Agents on Macs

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

## 4. Capacity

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
| M5 Ultra 256 GB | 64 | exact 1,507.9 / fast 1,560.4 / legacy⁶ 1,564.3 | release build, mean of 3, 29 Nov | |
| M5 Ultra 256 GB | 160 | fast 1,749.8 / legacy⁶ 1,824.9 (exact does not fit) | release build, mean of 3, 29 Nov | |
| M5 Ultra 512 GB | 256 / 320 / 384 | 1,921.6 / 1,957.5 / 1,948.3 | earlier build, 27 Nov⁶; exact at 320: 1,793.6 | |

No competitor capacity run completed: oMLX and mlx-lm failed to prime 16 x 16k on the M5 Pro (22-24 Nov), and
Splash refused 32 of 64 priming requests on the 35B at 64 x 4k. On the Studio, no competitor completed 64 x 16k on the
27B (one run, 21 Nov, section 3).

⁶ Measured with the `legacy` preset (the 0.4.x settings, selectable with `INFERD_PRESET=legacy`).

## 5. Single user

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

## 6. Quality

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
(Studio 512 GB); the 35B with MTP and Inkling with DSpark on a DGX Spark, byte-identical.

## 7. Published by others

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

## 8. History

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
