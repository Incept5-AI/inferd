# inferd

**Private AI for teams of agents.**

## 128 agents. One Mac. 2,809 tok/s.

That is 2,809 tokens a second written by 128 agents at once, each on its own 8k-token conversation, on one 256 GB Mac
Studio M5 Ultra: Qwen4-35B-A3B from Unsloth's UD-IQ4_XS GGUF, the exact preset (the model's own numerics), with the
release's default drafter (Inco AI's DFlash2 at 2-128 agents on the M5 Ultra), 767 of 768 answers right
(`bench/quick64.py`, mean of 2 runs, release 0.8.2), 9.6 tokens per joule at the wall (293.7 W). The fast preset takes
the same Mac to 3,065 tok/s with the same 128 agents on 16k contexts (11.5 tokens per joule, 2 runs). We ran up to 1,024
agents on the 512 GB Mac Studio: throughput peaks at 128 agents (2,777 tok/s exact, 3,142 fast, 8k each) and falls by up
to 15% beyond it (2,349 exact at 512 agents, 2,663 fast at 1,024), so you don't need to test past that. From a $1,499 Mac mini (M6,
32 GB, 512 GB SSD) to a $22,299 Mac Studio (M5 Ultra, 512 GB, 1 TB SSD), Apple US list prices of the configurations we
measured, or an NVIDIA DGX Spark, inferd runs all your agents at once, on your own machine. Your data stays put, and
there is no bill per word.

inferd is a native inference engine for Apple Silicon and the NVIDIA DGX Spark: C++, Objective-C++ and Metal on the
Mac, C++ and CUDA on the Spark, with no MLX or PyTorch runtime in the token path. Continuous batching, speculative
decoding for every agent, a paged KV cache, a prefix cache that hands one agent's context to the next, an SSD tier for
contexts that do not fit in memory, and an API that lets the agent framework decide what the cache keeps. Apache 2.0.

**Website: [inferd.incept5.ai](https://inferd.incept5.ai)** · [Get started](#getting-started) ·
[Benchmarks](#benchmarks) · [Release 0.8.3](https://github.com/Incept5-AI/inferd/releases/tag/v0.8.3)

## What each machine runs

| Machine | Price | Models |
|---|---|---|
| Mac Studio M5 Ultra, 512 GB | from $22,299 | Runs every model here, including DeepSeek V4.1 Flash, which needs 512 GB. |
| Mac Studio M5 Ultra, 256 GB | from $9,499 | Runs Qwen3.8-Flash-Next, Mistral NemoChonk Nano 95B-A7B, Qwen4-35B-A3B, Qwen3.8-27B and Qwen3.6-35B-A3B. |
| Mac mini M5 Pro, 64 GB | from $2,899 | Runs Qwen3.8-27B, the Qwen4-35B-A3B and Qwen3.6-35B-A3B mixture-of-experts models and Inkling 2 Mini. |
| Mac mini M6, 32 GB | from $1,299 | Runs Qwen4-35B-A3B (Unsloth's UD-IQ4_XS at 4 bits: 8 agents on 8k, or 2 on 64k, text and images), Qwen3.8-27B with its drafter and Inkling 2 Mini. Flash-Next does not fit on a mini. |
| NVIDIA DGX Spark, 128 GB | | Runs Qwen3.8-Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B-A3B, Qwen3.8-27B and Inkling 2 Mini. |
| 2 x DGX Spark, 2 x 128 GB | | Two Sparks linked by QSFP run DeepSeek V4.1 Flash, too large for one. |

Mac prices are Apple US list prices (November 2026) of the cheapest configuration with that chip and memory, other
options at base. Every model, checkpoint and drafter per platform: [docs/MODELS.md](docs/MODELS.md).

## Why inferd

*Why should agents read everything twice?*

I started inferd as an open-source project ([Apache 2.0 licence](LICENSE)) to improve the concurrency of Apple devices.
Why was my new M5 Ultra Mac Studio serving fewer tokens for agentic work than my Sparks, which cost half the price? I
had seen what DeepSeek and Qwen were able to do for efficiency with KV caching, and I wanted to pass the same ability on
to agentic work. Why, for example, should your agents have to re-read the reference data? Why should they all have the
same context size and effort level?

The work took me about a week (thanks to Claude, ChatGPT, DeepSeek and Qwen3.8-Flash-Next), and we released it live on
[ThursdAI on 5 November](https://www.youtube.com/watch?v=QVkYLhqZHAo&t=4142s).

For the engineers reading this: scalability comes at a cost. Being good at running large numbers of agents generally
means a single-user chat runs slightly slower, and that is exactly what happens. This release extends the original not
just to new models, including Inkling, DeepSeek and GLM-5.3, but also to the NVIDIA DGX Spark.

We are keen to make inferd the high-end agentic inference engine, but we recognise and hugely respect the work of Ash's
[TensorFold](https://github.com/ashhart/TensorFold), Mia's [MiaAI Labs](https://huggingface.co/Mia-AiLab),
[oMLX](https://github.com/jundot/omlx), [vLLM](https://github.com/vllm-project/vllm) and many others: a huge thank you
to everyone. We aim to partner with Ash's and Mia's excellent work to drive local inference with open weights forward.

## Fast, or exact: your choice

Many engines and quantisations raise tokens per second by approximating: lower-bit weights, 8- or 4-bit KV caches,
approximate attention, sampling shortcuts. Each can cost a model some of its reasoning, and it does not always show.
inferd keeps **exact**, the model's own numerics, as the default for anyone who puts reasoning first. **fast** adds only
approximations we measured against exact before letting them in.

How we check: **KL divergence** measures how far a model's next-word probabilities move away from a reference run of
the original weights; 0 means identical, lower is better. We measure it on thousands of positions and publish every
panel. Some of what we found:

- **KL 0.040 vs 0.016.** Qwen4-35B-A3B from Unsloth's UD-IQ4_XS GGUF against Qwen's bf16 release, 4 x 2,048 positions:
  inferd exact 0.040 (top-1 93.3%), fast 0.039. Two bf16 implementations of the model (Qwen's Transformers code and
  mlx-lm) differ by 0.016 (top-1 96.3%), so that is the floor. The common `mlx-community/Qwen4-35B-A3B-4bit` sits at
  0.36 whichever engine runs it, and we no longer recommend it.
- **KL 0.021 on the DGX Spark.** Qwen4-35B-A3B from Unsloth's UD-Q4_K_M GGUF, converted once with the experts in
  FP8, exact preset: 0.021 against Qwen's bf16 release (top-1 94.5%).
- **KL 0.0147 vs 0.0279.** Qwen3.8-27B on a DGX Spark, NVFP4 weights, against Qwen's bf16 release on 12,282 positions
  of prose and code (top-100 KL estimator): exact 0.0147, fast (8-bit KV, fp8 attention) 0.0279.
- **KL 0.0066–0.0092 vs 0.0098.** Qwen3.6-35B-A3B on a Mac Studio against a full-precision reference: every inferd
  setting, 8-bit KV cache included (0.0078), sits closer than mlx_lm in bf16 (0.0098).
- **KL 0.0475 vs 0.0477.** What fast's 8-bit KV cache costs on a Mac: Qwen3.8-27B in MLX 4-bit against Qwen's bf16
  release on 12,282 positions, exact 0.0475, fast 0.0477, mlx-lm 0.0476. Most of the gap to the original is the 4-bit
  file, not the engine.
- **KL 0.011 vs 0.043.** The file matters too: on a Spark the 27B loaded from an 8-bit GGUF stays closer to Qwen's bf16
  release on prose (0.011) than the common 4-bit NVFP4 version (0.043).
- **38% closer.** Choosing a 2.9-bit DeepSeek V4.1 Flash pack for two Sparks, we measured the candidates on 24,576
  positions: ours ties on tool calls (0.0076 vs 0.0075) and is 38% closer on Chinese text (0.026 vs 0.042). A smaller
  2.5-bit pack lost 13 points of top-1 agreement on tool calls alone.
- **Level within noise.** Task scores, exact against fast: Flash-Next on a DGX Spark: 48-test 46.5 against 46.0, HLE
  Lite 70 against 69 of 173 (paired McNemar p = 1.0); Qwen3.8-27B on the Mac Studio: 42.0 against 41.5 on the 48-test.
  Gaps under about 4 points on HLE Lite are noise.

What exact costs, and you choose per server (Qwen4-35B-A3B, `bench/quick64.py`, mean of 2 runs, release 0.8.2): on a
512 GB Mac Studio (Unsloth's UD-IQ4_XS GGUF, the default drafter), 128 agents on 8k wrote 2,777 tok/s under exact and
3,142 under fast (12% less), and 256 agents wrote 2,318 against 2,798 (17% less). On a DGX Spark (RadixArk's NVFP4
checkpoint with its MTP drafts, snapshots sized to the agents), 128 agents on 4k wrote 1,109 against 1,387 (20% less),
and exact's full-precision cache holds fewer agents: the Spark was sized for 128 under exact against 256 under fast. The quality data: [docs/BENCHMARKS.md §4](docs/BENCHMARKS.md#4-quality); what
each preset promises: [docs/PRESETS.md](docs/PRESETS.md).

## What's new in 0.8.3

28 December 2026 ([CHANGELOG](CHANGELOG.md)). **NemoChonk faster with many agents, NemoChonk tool calls that complete,
and snapshot tiers that clean up after themselves.** Every default stays exact; served replies at B = 1 are
byte-identical to 0.8.2 on the tier-1 models.

- **NemoChonk-Nano, many agents:** tokens are picked without a scalar loop or a sort (PR #60), same tokens and seeds.
  Served on a 512 GB Mac Studio (`bench/quick64.py` 4k, exact, 3 runs per arm): 64 agents 529 -> 674 tok/s (+27.5%),
  128 agents 644 -> 884 (+37.2%).
- **NemoChonk, front end:** tool calls complete (they all came back incomplete), `tool_choice` opens Mistral's call
  markup, strict JSON schemas are validated and retried instead of refused, conversations with many images fit in a
  request, and only a conversation's new turns are encoded.
- **Snapshot tiers:** entries unused for 24 hours (`SNAP_TTL_H`) and other builds' files idle for 7 days
  (`SNAP_FOREIGN_DAYS`) are removed, on the DGX Spark disk tiers and the Mac SSD tier; the Mac SSD tier's quota is
  capped by the free disk, and a stopped server removes its own spill files.
- **Mac, new checkpoints:** MLX checkpoints with 2- or 3-bit experts (e.g. Qwen4-35B-A3B oQ3e) load, widened to 4 bits
  exactly; Inkling 2 Mini reads the FV51MAC1 (Neutrino-2) pack format (PR #50).
- **Fixed:** optional string tool arguments no longer become numbers (Mac and DGX Spark front ends); a Mac release
  refuses a macOS older than the one it was built for; an `nc_server` start-up race.

## What's new in 0.8.2

24 December 2026 ([CHANGELOG](CHANGELOG.md)). **Faster prefill for the tier-1 models on the DGX Spark and the Mac, and
random seeds.** Every default stays exact (byte-identical, or a step size / order change that passed the KL gate).

- **DGX Spark, NemoChonk-Nano:** served prefill 4k 1,640 -> 2,403 tok/s, 32k 1,377 -> 2,312, 128k 889 -> 1,700.
- **DGX Spark, Muse Glimmer 1.5 (NVFP4):** served prefill 32k 1,148 -> 1,229 tok/s, 120k 947 -> 1,063.
- **DGX Spark, Qwen4-35B-A3B (FP8):** served prefill 16k 3,677 -> 4,237 tok/s, 60k 3,250 -> 3,776. Wider prompt steps
  beside decoders raise their p99 gap during a long prefill (384 -> 632 ms at 32k); `PREFILL_BUSY=1024` restores
  0.8.1's.
- **Mac, served prefill:** DeepSeek V4.1 Flash on a 256 GB Mac Studio +26.5% at 8k to +46.0% at 128k; Qwen4 GGUF on a
  32 GB Mac mini M6 +13.7-17.9% at 4k-32k (64 GB+ Macs convert GGUF at load and are unchanged); NemoChonk-Nano +12-20%
  and NemoChonk-Flash +16-21% on a 512 GB Mac Studio.
- **Seeds:** a request without `seed` gets a random one per server (logged, and replayable); 0.8.1 repeated the
  previous server's replies after a restart.
- **Fixed:** wrong expert output on DGX Spark Qwen4 steps of 8,192+ rows (not reached at 0.8.1's defaults).

## What's new in 0.8.1

18 December 2026 ([CHANGELOG](CHANGELOG.md)). **NemoChonk on the DGX Spark from the release files, and NemoChonk-Flash
on a 512 GB Mac Studio.**

- **Fixed, DGX Spark, NemoChonk-Nano:** the first `MODEL=nc ./run.sh` for a checkpoint now builds the front end's view
  of it by itself, and images work from the release file (0.8.0's Spark tarball left out a file the vision tower
  reads).
- **Added, NemoChonk-Flash-422B-A24B on a Mac Studio with 512 GB:** `./install.sh --model nemochonk-flash`, then
  `run.sh start --model nemochonk-flash`, sized to the GPU budget (64 agents x 64k by default), with images and its MTP
  drafter for up to 4 agents.
- **Faster, NemoChonk-Nano document packs:** a long system prompt (4k tokens or more) is cached at its end, so a pack
  warmed once answers every later question from the cache (a 195k-token pack: first token in about 1 s).
- **Changed, the release gate:** its reference prompts come from a frozen copy of the text, so editing the docs can no
  longer change what the gate checks.

## What's new in 0.8.0

18 December 2026 ([CHANGELOG](CHANGELOG.md)). **Mistral's NemoChonk-Nano-95B-A7B on the Mac and the DGX Spark, and
document packs with images.**

- **Added, NemoChonk-Nano-95B-A7B** (`mistralai/NemoChonk-Nano-95B-A7B-Preview`, "Mistral 5 Nano", the official MXFP4
  checkpoint): its own engine on both platforms, with images, MTP drafting, tool calls and reasoning. On a Mac with 96
  GB or more: `./install.sh --model nemochonk`, then `run.sh start --model nemochonk`; on a DGX Spark: `MODEL=nc
  engine/run.sh`. Many-position KL against llama.cpp's reference 0.0007, the bf16 noise floor. Speed, exact,
  `bench/quick64.py` 4k (3 rounds; 1,024-token replies on the Mac, 512 on the Spark), thinking off (our empty-`[THINK]`
  mode), mean of 2 runs: Mac Studio M5 Ultra 512 GB, release 0.8.0, 83 tok/s at 1 agent (with its MTP drafter, the
  default), 351 at 32 and 582 at 128 agents; DGX Spark, release 0.8.0, 28 at 1 agent (with the drafter), 142 at 32
  and 228 at 128. More in
  [NemoChonk-Nano on inferd](#nemochonk-nano-on-inferd) below.
- **Tested, NemoChonk-Flash-422B-A24B** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`, Mistral's larger model):
  the same NemoChonk engine runs it on a Mac Studio with 512 GB, and its output matches an independent fp32
  implementation at the bf16 noise floor (many-position KL 0.0009). It is still going through our longer test runs: a
  422B model is bigger and slower, so its speed, capacity and quality runs take longer. Figures will follow.
- **Added, document packs with images:** images the engine already holds are not sent again with each question, and
  both front ends place prompt snapshots where a pack's questions share them, so a question on a 268k-token image pack
  starts in ~0.6 s on a Mac Studio instead of ~3.7 s. DeepSeek on the Mac caches image features.
- **Added, DGX Spark:** prompt snapshots on disk for Flash-Next and Qwen4-35B-A3B (`SNAP_DIR`), as DeepSeek had; a
  missing or damaged snapshot file is now a cache miss instead of a stopped server.
- **Added, Mac:** NVIDIA ModelOpt NVFP4 Qwen4-35B-A3B checkpoints and Basalt packs load natively.
- **Fixed, DeepSeek on the Mac:** DSpark drafting no longer switches itself off for the rest of a server's life after
  a request whose first drafts missed.

## NemoChonk-Nano on inferd

Mistral's **NemoChonk-Nano-95B-A7B** ("Mistral 5 Nano", `mistralai/NemoChonk-Nano-95B-A7B-Preview` at 9cd610c3) runs
on inferd's own engine on the Mac and the DGX Spark, from Mistral's official weights as shipped: the routed experts in
their own MXFP4 blocks (E8M0 scale per 32 values), every other linear in bf16 as stored, nothing re-quantised.

**The model, in brief.** 95.2B parameters, 6.7B active per token. 40 blocks: 32 gated delta product mixers (a gated
delta rule with three Householder steps per token, 24 heads) and 8 attention mixers (16 query heads, one 256-wide KV
head, no rotary positions) whose DeepSeek-style sparse attention picks the top 2,048 keys with a lightning indexer.
Three f32 residual streams are read and written through learned gates (a wide residual). 28 blocks carry a latent
mixture of experts: a 768-wide latent, 512 MXFP4 experts with 10 chosen per token, and a shared expert; 4 carry a
dense FFN. A Pixtral-style vision tower takes images, and the checkpoint's own MTP layer drafts.

**Exact to the reference.** Many-position KL against llama.cpp's reference implementation (bf16 as stored plus the
same MXFP4 experts), a 1,900-token panel, every position:

| platform | path | KL mean | top-1 | our own floor (decode vs prefill) |
|---|---|--:|--:|--:|
| Mac | prefill (256-row chunks) | 0.00073 | 99.2% | 0.00075 |
| Mac | decode (one row) | 0.00069 | 99.4% | |
| DGX Spark | prefill (256-row chunks) | 0.00070 | 99.3% | 0.00072 |
| DGX Spark | decode (one row) | 0.00057 | 99.3% | |

The Mac and Spark engines agree with each other to the same floor (0.00070), at 8k and 32k too. `fast` is the same as
`exact` for this model: its 8-bit KV and indexer-key options (`NC_KV8=1`, `NC_IXQ=1|2`) are capacity opt-ins whose
KL is listed in [KNOBS](backends/metal/docs/KNOBS.md).

**Images.** The vision tower runs in f32 (MLX on the Mac, torch on the Spark); against an independent fp32
implementation its output matches to cosine 0.9995 or better on unresized images (1.000000 on the Spark). Images work at
the default start on both platforms, one or several per request and several requests at once, and after a restart.

**MTP drafting.** The checkpoint's MTP head drafts one token ahead for up to 4 requests at once; greedy replies are
byte-identical to plain decoding (12 of 12 checks on each platform). It is on by default; the figures below for one to
four agents are with it.

The figures below are exact preset, thinking off in our own empty-`[THINK]` mode (the reply opens with an empty
`[THINK][/THINK]`; it is not a Mistral setting, whose lowest is effort `low`). Each row names its build: **release
0.8.2** (the published tarball, re-measured 24 December 2026), **release 0.8.0** (the published tarball) or **a build of
the 0.8.0 line** (development builds 3c8651a on the Mac and 55603d0 on the DGX Spark, the same model code as the
release).

**One user** (`backends/metal/gate/ctxbench.py`, unique prompts, 512 tokens greedy, 2 runs per cell, with the MTP drafter
(the default); ranges span the runs):

| machine | build | context | prefill tok/s | decode tok/s, prose / code |
|---|---|---|--:|--:|
| Mac Studio M5 Ultra 512 GB | release 0.8.2 | 8k | | 61 / 72 |
| Mac Studio M5 Ultra 512 GB | release 0.8.0 | 8k | 2,639-2,642 | 64 / 76 |
| Mac Studio M5 Ultra 512 GB | 0.8.0 line | 32k | 2,525 | 62-65 / 73-74 |
| Mac Studio M5 Ultra 512 GB | 0.8.0 line | 128k | 1,938 | 54-55 / 62-64 |
| DGX Spark | release 0.8.2 | 8k | | 22 / 26 |
| DGX Spark | release 0.8.0 | 8k | 1,063-1,066 | 22 / 26 |
| DGX Spark | 0.8.0 line | 32k | 965-967 | 22 / 25 |
| DGX Spark | 0.8.0 line | 128k | 503-504 | 20 / 24 |

**Release 0.8.2 decodes one stream on the Mac 5-6% slower than 0.8.0.** On the 512 GB Mac Studio, prose 60.6 against
63.8 tok/s and code 71.7 against 76.4 (2 runs each); a same-machine A/B of the two release tarballs on a 256 GB Mac
Studio gives prose 66.1 against 70.1 (-5.7%) and code 76.5 against 81.2 (-5.8%), 2 + 2 runs. The cause is not yet
found, and 0.8.1 was not measured. The DGX Spark's single stream is unchanged, and many agents are faster on both
platforms (below). The 0.8.2 rows leave prefill blank: these runs timed decode, and the release's prefill changes are
in [What's new in 0.8.2](#whats-new-in-082).

**Many agents** (`bench/quick64.py`, 4k context per agent, 3 rounds, every answer checked and right, mean of 2 runs,
total tok/s; 1,024-token replies on the Mac, 512 on the Spark; the drafter runs for up to 4 requests by default):

| machine, build | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 |
|---|--:|--:|--:|--:|--:|--:|--:|--:|
| Mac Studio M5 Ultra 512 GB, release 0.8.2 | 79 | | | | | 377 | | 642 (3.0 tok/J) |
| Mac Studio M5 Ultra 512 GB, release 0.8.0 | 83 | | | | | 351 | | 582 (2.6 tok/J) |
| Mac Studio M5 Ultra 512 GB, 0.8.0 line | 81 | 141 | 195 | 223 | 260 | 357 | 482 | 587 (2.7 tok/J) |
| DGX Spark, release 0.8.2 | 28 | | | | | 161 | | 267 (2.4 tok/J) |
| DGX Spark, release 0.8.0 | 28 | | | | | 142 | | 228 (2.0 tok/J) |
| DGX Spark, 0.8.0 line | | | | 76 | 97 | 139 | 188 | 231 (2.0 tok/J) |

The DGX Spark's 1-4 agent points on the 0.8.0 line were measured without the drafter and are left out here.

**Memory.** The exact preset keeps 12.0 KB of KV, indexer keys and state per token (13.6 KB with the MTP drafter),
plus about 32 MB per agent. On a 256 GB Mac Studio (224 GiB for the GPU, room left for the vision tower) that is 751
agents x 16k, 404 x 32k or 107 x 128k, each start measured; one 1,048,576-token context starts in 68.2 GiB. The
8-bit opt-ins (`NC_KV8=1 NC_IXQ=2`) halve the bytes per token (1,487 agents x 16k).

**Quality.** The 120-test (languages-benchmark 1.1.0, unmodified), thinking off in our empty-`[THINK]` mode, one run:
**78.0 of 120** (65%), on development builds of the 0.8.0 line.

**Run it.** On a Mac with 96 GB or more (sized to the GPU budget: 64 agents x 64k on 256 GB and up, 16 x 64k below):

```bash
./install.sh --model nemochonk          # mistralai/NemoChonk-Nano-95B-A7B-Preview at 9cd610c3 (63.3 GB)
./run.sh start --model nemochonk        # MTP drafting on for 4 agents or fewer; --agents / --context as for any model
```

On a DGX Spark (`MODEL=nc`; `SNAP=<folder>`, default `~/models/NemoChonk-Nano-95B-A7B-Preview`; see
[docs/SPARK.md](docs/SPARK.md); the 0.8.0 release notes show how to prepare the front end's view of the checkpoint
once):

```bash
cd engine && MODEL=nc ./run.sh 8300 1   # MAX_SEQS (8) and MAX_CTX (32768) size it; MTP when MAX_SEQS <= 4
```

The model's licence is the Mistral 5 Ecosystem Open-Weight License (a modified MIT licence): check it before serving
the model to others.

**NemoChonk-Flash-422B-A24B**, the larger sibling, already runs on inferd's engine on a 512 GB Mac Studio in our
testing, and its logits match an independent fp32 implementation at the bf16 floor (KL 0.0009 on a 1,900-token
panel). More soon.

## What's new in 0.7.8

16 December 2026 ([CHANGELOG](CHANGELOG.md)). **DeepSeek V4.1 Flash 1214 on a 256 GB Mac Studio, and faster DeepSeek
on the Mac.**

- **Added, DeepSeek V4.1 Flash 1214 on a Mac Studio M5 Ultra 256 GB:** the Mia-AiLab EXL3 experts beside the 1214
  oQ4e, with the release's Engram tables read from the internal SSD. `run.sh start --model <the 1214 oQ4e>` finds the
  rest. KL against the release 0.0577, as for the pack itself; images, tools and streaming work. Quick64 16k, exact:
  1 agent 36.2 tok/s, 64 agents 114.7.
- **Changed, DeepSeek on the Mac:** routed experts read once per step for all requests, DSpark drafts for up to 8
  requests and for sampled requests, prompt chunks first, and follow-up turns resumed without re-reading the reply.
  Mac Studio M5 Ultra 512 GB, quick64 16k: 16 agents 160.0 -> 175.2 tok/s, 64 agents 175.9 -> 190.1; sampled decode
  35 -> 58-130 tok/s.
- **Changed, Qwen4-35B-A3B:** exact GGUF starts on 32 GB Macs (and closer to bf16); 64 agents on a 64 GB Mac mini
  125 -> 460 tok/s; a prompt too long for the server is `context_length_exceeded`.

## What's new in 0.7.7

15 December 2026 ([CHANGELOG](CHANGELOG.md)). **DeepSeek V4.1 Flash 1214 on the Mac and the DGX Spark.**

- **Added, DeepSeek V4.1 Flash 1214** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`), the release's new weights with the same
  architecture and tokenizer. On a Mac Studio M5 Ultra 512 GB: `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp`, images
  included; the 1017 oQ4e still loads. Exact preset, `bench/quick64.py`, mean of 5 runs: 8 agents 138.5 tok/s and 16
  agents 160.0, against 136.2 and 156.0 for the 1017 checkpoint. On two DGX Sparks: the 1214 EXL3 pack
  (`Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`), whose half-bit expert rates and F16 linears `ds_inferd` now
  reads; KL against the 1214 release on our 24,576-position panel 0.062, against 0.105 for the 1017 pack. `run.sh`
  takes the 1214 pair when it is in the Hugging Face cache, else the 1017 pair ([docs/SPARK.md](docs/SPARK.md)).
- **Added, opt-in: seven speedups for Qwen4-35B-A3B and Qwen3.8-Flash-Next** from pull request #44 by Helder Feixas
  (@hfeixas): MoE routing folded into gate/up on multi-row steps, per-row launches up to 15 rows, a per-row router, faster
  sparse-attention top-k selection past 32k tokens, and indexer scores of prompt chunks on the tensor units. Off by
  default in 0.7.7, which computes what 0.7.6 does; each becomes a default once it passes our gates
  ([CHANGELOG](CHANGELOG.md) lists the knobs and how to turn each on).

## What's new in 0.7.6

14 December 2026 ([CHANGELOG](CHANGELOG.md)). **Faster Qwen4-35B-A3B on the Mac.** A patch release that changes some
replies: four new Qwen4-35B-A3B defaults reorder the same computation or change which drafted tokens are verified. Each
passed our gate for a reply-changing default (many-position KL against the bf16 model no worse than 0.7.5's, served
references re-taken, drafted against plain decoding), and each can be turned off ([CHANGELOG](CHANGELOG.md)).

- **Changed, the drafter is chosen per Mac** from measured runs, by chip class and `--agents` (mostly a DFlash2 drafter
  from 2 agents up): Mac Studio 16 agents 691 -> 1,483 tok/s, 64 agents 1,423 -> 2,370; M6 mini 2 agents 77 -> 134.
  Override it with `DRAFT_CHOICE` or the new config file `~/.config/inferd/config`; `--print-config` shows the choice.
- **Changed, prompt reading 16-25% faster** on M5 and later (pull request #44 by Helder Feixas, two of its commits),
  and **decode and verify steps cheaper** (Mac Studio decode step 8.7 -> 7.2 ms).
- **Changed, prompt-copy drafts** for DFlash2 drafters (`COPY_DF`): +13% at 4 agents on a Mac Studio, level elsewhere.
- **Added, opt-in:** `GGUF_NATIVE=1` keeps a Qwen4 GGUF's experts in their own blocks (KL against bf16 -26% to -34%;
  prompt reading slower, so not a default) and `LOOP=<dir>` serves the looped Qwen3.8-Flash-Next adapter (recurrent
  depth) for research.

## What's new in 0.7.5

12 December 2026 ([CHANGELOG](CHANGELOG.md)). **Images on every model inferd serves, on the Mac and the DGX Spark;
image input that works at the default start; Qwen4-35B-A3B tool calls fixed.** 0.7.4 was prepared but not published:
0.7.5 is the first release after 0.7.3 and includes all of it.

- **Fixed, Qwen4-35B-A3B tool calls on the Mac:** with `reasoning_effort` `"none"` or `"off"` every tool call came back
  inside `reasoning_content` (Hermes agent tasks 0 of 10 -> 10 of 10), and arguments the model writes Python-style
  (`True`, `3.0`, single-quoted lists) were sent as strings (30-case tool suite: 90-93% -> 97-100% of calls right).
- **Fixed, DGX Spark: Qwen3.8-Flash-Next started with no settings ran out of memory** (the engine's 52 GiB KV pool plus
  76.6 GB of weights). **Changed default:** `run.sh` gives Flash-Next a 14 GiB pool (488k tokens), production's setting.
- **Added, opt-in for agent loops on the Mac:** `KEEPWARM_MS` keeps the weights wired while idle (first request after a
  minute's pause: 8.1 s -> 0.15 s), and `INFERD_GEN_SNAP=think` resumes a thinking reply instead of prefilling it again
  (not yet byte-exact gated, so not a default).

- **Added, images for DeepSeek V4.1 Flash** (DGX Spark, two boxes, and Mac) **and for Inkling 2 Mini on the Mac**: the
  checkpoint's own vision tower runs in the front end and nothing from the model folder is executed. Requests without
  images give the same replies as before (byte-identical in the served comparisons).
- **Fixed, DGX Spark: the vision tower failed to load on most default starts** (Qwen4-35B-A3B FP8: 7 of 9 on
  7 December) and image requests then got 503 for 300 s. The tower now loads first try (20 of 20 default starts in
  testing), a failed load is retried on a back-off, and `GET /health` reports the tower's state.
- **Fixed, Mac: concurrent image requests ran a 32-64 GB Mac out of GPU memory** with a Qwen4-35B-A3B GGUF + mmproj
  (5 of 8 failed on a 64 GB mini). **Changed default:** such a start keeps 1 GiB for the tower (KV pool 11.3 -> 10.3
  GiB on that mini; `VISION_MARGIN_GIB=0` keeps the old pool). A GPU out-of-memory step now answers 503 with the reason.
- **Fixed, Mac front end:** memory grew with image requests and did not come back (#24); Qwen4-35B-A3B folders with
  only Qwen's Python tokenizer did not start (#30).
- **Credit:** the Qwen4 DFlash2 n-gram ids fault fixed in 0.7.2 was found and reported first by @hfeixas; his pull
  request #31 is merged, with his `commit_check.py` gate tool.
- **Known issues, Mac:** DeepSeek V4.1 Flash and Inkling 2 Mini refuse structured output (HTTP 400), and Inkling made
  no tool call in our tool test (3 of 3 runs); both work on the DGX Spark ([CHANGELOG](CHANGELOG.md)).

## What's new in 0.7.3

7 December 2026 ([CHANGELOG](CHANGELOG.md)). **Fixes for many agents on a long-running server and for drafting; four
model families removed; the source tree reorganised.**

- **Fixed, Mac, many agents on a server that has already served other runs:** agents could lose their only resume
  point and prefill their whole context again. 16 agents at 4k after smaller runs on one server (Qwen4-35B-A3B,
  UD-Q4_K_M, exact, DFlash2, Mac mini M5 Pro): 16 of 16 contexts restored, 425-435 tok/s and 1.1 s to first token,
  against 7-9 of 16, 239 tok/s and 6-8 s. Replies are byte-identical; a fresh server was not affected
  (`SNAP_OWN_CONSUMED`).
- **Fixed, DFlash2 drafter after a long prompt:** a prompt step wider than the drafter's context ring left the ring
  wrong, so drafts were poor (Qwen4-35B-A3B, `--draft q4-dflash`, after a 6,000-token prompt: 1.89 -> 3.90 tokens per
  cycle, 100 -> 207 tok/s for one stream in the engine's `spec_test` on a Mac Studio M5 Ultra). The committed tokens
  are the same. Thanks to @hfeixas (#32).
- **Fixed, Mac, Qwen4-35B-A3B with the n-gram table on the SSD (32 GB Macs by default):** drafting is back (0.7.2 had
  turned it off there). Mac mini M6 32 GB, one stream: 60-62 tok/s against 45-46 undrafted. Drafted replies can
  differ from plain ones (14 of 24 test prompts differ from 0.7.2's there); `MTP=0` keeps the undrafted replies.
- **Removed:** GLM-5.3, GLM-5.3-Flash, Hy4-flash and the small Qwen3.5 dense builds (0.8B, 2B, 4B, 9B). v0.7.2 is the
  last release that serves them (git tags `last-with-glm53`, `last-with-hy4`, `last-with-qwen35-small`); a start of
  one is refused with a message that says so ([docs/MODELS.md](docs/MODELS.md)).
- **Changed, source checkouts only:** the Mac engine is `backends/metal/` and the DGX Spark engine `backends/cuda/`.
  Both tarballs unpack as before. The raw results archive (`results/`) left the tree; it is in the history at v0.7.2.
- **Fixed, Mac, `./install.sh` on a new Python 3.12 environment:** it failed with "Invalid version: 'stt'" (the
  bundled pip could not read a dependency's metadata); it now upgrades pip first.
- **Fixed, DGX Spark:** Inkling 2 Mini's fast preset failed silently on an 8,192-row prefill step; the tarball's
  `BUILD-INFO` listed checksums that did not match four of its servers.
- **Known issues, DGX Spark:** Qwen4-35B-A3B drafted replies are not byte-identical to plain greedy ones (earlier
  notes said they were; the docs are corrected, the engine is unchanged). The vision tower occasionally fails to load
  at start; image requests then return 503 until the load is retried (`VISION_RETRY_S`, 300 s), so send one image
  request after a restart ([CHANGELOG](CHANGELOG.md)).
- **Qwen's updated MTP head for Qwen4-35B-A3B (7 December):** on a DGX Spark the engine reads the head from Qwen's
  FP8 checkpoint as it is, so the three changed shards are the whole update: one stream 56.1 -> 62.9 tok/s, agent
  turns on 4k contexts 61.0 -> 75.8 at 1 agent and 334.5 -> 360.7 at 16 (`exact`, measured on 0.7.2, 3 runs each).
  On a Mac also remove the model's conversion cache entry
  ([docs/SPARK.md](docs/SPARK.md#qwens-updated-mtp-head-for-qwen4-35b-a3b)).

## What's new in 0.7.2

7 December 2026 ([CHANGELOG](CHANGELOG.md)). **DeepSeek V4.1 Flash drafting on two DGX Sparks, and Qwen4-35B-A3B
drafting fixes on the Mac.**

- **DGX Spark, DeepSeek V4.1 Flash (two Sparks):** drafts with the checkpoint's own DSpark head, depth chosen per
  request, with greedy replies byte-identical to plain decoding; prompt snapshots kept on disk (`DS_SNAP_DIR`) so packs
  survive a restart; a memory guard; and bit-identical speedups. One stream at 4k: 50 -> 61 tok/s.
- **Fixed, Mac, Qwen4 with DFlash2 (`--draft q4-dflash`):** verify rows used n-gram ids from placeholder tokens and
  could commit a token well below the target's choice. Drafted divergences are now near-ties, also at 12-16-row blocks
  (`Q4_BLOCK_CAP`, default 8). Speed unchanged.
- **Fixed, Mac, Qwen4 with the n-gram table on the SSD (32 GB Macs by default):** the MTP head's verify rows read
  placeholder n-gram embeddings. Drafting is off there until the rows come from the corrected ids, and replies equal
  `MTP=0`. Other Macs: default replies byte-identical to 0.7.1.
- **Fixed:** a Qwen4 start died "no mtp.* tensors" after a tool such as `qdump` wrote the conversion cache; the tarball
  lacked `tools/qwen4_ple_multipliers.py`; on the DGX Spark, `VISION=0` after a vision start still accepted images.

## What's new in 0.7.1

6 December 2026 ([CHANGELOG](CHANGELOG.md)). **An opt-in DFlash2 drafter for Qwen4-35B-A3B on the Mac, and image input
on by default.**

- **Mac: RadixArk's DFlash2 drafter for Qwen4-35B-A3B.** `./install.sh --model q4-dflash` downloads it (790 MB).
  `--draft q4-dflash` drafts with it instead of the checkpoint's MTP head, at any agent count, or `DRAFT_AUTO_AGENTS=4`
  lets `run.sh` choose it for starts of 5 to `DRAFT_AUTO_MAX_AGENTS` (128) agents ([docs/RUN.md](docs/RUN.md#choosing-a-drafter-for-qwen4)). UD-IQ4_XS exact, `quick64.py` 8k, tok/s against the default (the MTP head, which stops
  drafting above 4 agents): Mac Studio M5 Ultra 16 / 64 / 128 agents 1,497 / 2,360 / 2,675 against 718 / 1,558 /
  2,041; Mac mini M5 Pro 8 / 32 agents 354 / 579 against 206 / 386. One agent is better served by the MTP head (Mac
  Studio 273 against 333-364 tok/s), so the head stays the default. Drafted replies can differ from
  plain greedy at near-ties, as with the MTP head.
- **Image input on by default.** On the Mac `run.sh` sets `VISION=1`, so the KV pool leaves room for the vision tower
  (about 1 GiB less KV on budgets up to 64 GiB); on the DGX Spark the server loads the tower when the checkpoint has one
  (about 3 GB of device memory). `VISION=0` restores 0.7.0's behaviour.
- **Known issue:** Qwen4-35B-A3B verify blocks of 13-16 rows are not lossless, so drafted Qwen4 blocks are capped at 8
  rows (`DRAFT_BLOCK`, `MTP_K`, `SPEC_BLOCKS`, with a log line) until it is fixed. The defaults never plan more.

## What's new in 0.7.0

5 December 2026 ([CHANGELOG](CHANGELOG.md)). **Qwen4-35B-A3B drafts with its own MTP head on the Mac, and from
Unsloth's GGUFs on both platforms.**

- **Mac: drafting for Qwen4-35B-A3B, on by default.** Qwen's bf16 and FP8 folders and Unsloth's GGUFs keep the
  checkpoint's MTP head, and inferd drafts with it while few agents are decoding: 3 drafts a turn for 1-2 agents, 1 for
  3-4, none above 4 (on a Mac each draft row reads its own experts, so wide drafting costs more than it saves). UD-IQ4_XS,
  `quick64.py` 8k, every answer correct, drafted against plain: Mac mini M5 Pro (exact) 1 / 2 / 4 agents 157 / 178 /
  247 tok/s against 68 / 106 / 146; Mac mini M6 (fast, 4-bit) 1 / 2 agents 100 / 135 against 46 / 73; Mac Studio M5
  Ultra (exact, one run) 1 / 2 agents 385 / 424 against 148 / 244. With more than 4 agents decoding, replies are
  byte-identical to drafting off and the speed is as before. `MTP=0` (or `--draft none`) turns it off; on 32 GB Macs
  `run.sh` drafts only with `--agents` 2 or fewer, since the drafter's memory would otherwise come out of the KV cache.
- **DGX Spark: the drafter from an Unsloth GGUF.** `MODEL=q4 WEIGHTS=<UD-Q4_K_M>` converts the file's MTP block and
  drafts as Qwen's FP8 release does (3.35 tokens a cycle; drafted replies are verified by the model but are not
  byte-identical to plain greedy, see docs/SPARK.md): fast preset, 16k follow-ups,
  79 / 435 / 643 / 872 tok/s at 1 / 16 / 32 / 64 agents, against 46 / 274 / 374 / 538 without it.
- **DGX Spark: faster Qwen4 decode with many agents** (contributed on the `dgx-optimisation` branch): 513 / 759 / 1,051
  tok/s at 16 / 32 / 64 agents on 16k follow-ups, against 472 / 715 / 955 for 0.6.4.
- **Fixed:** Qwen4 checkpoints that store their zero-centred norms unfolded (a 4-bit abliterated build) loaded as noise
  on the Mac; the loader now reads which way they are stored. The Spark's GGUF converter checks the same, and its loader
  refuses a folded checkpoint with a message. A bus error in MTP draft passes (Flash-Next, Qwen4) is fixed.
- Opt-in: `COPY_SAMPLED=1` (context-copy drafts for sampled requests) and `QSA_INDEXER_BUDGET` (Flash-Next).

## What's new in 0.6.4

5 December 2026 ([CHANGELOG](CHANGELOG.md)). A patch release.

- **Mac:** `run.sh` now sizes Qwen's own Qwen4-35B-A3B folders correctly on 256 GB Macs. 0.6.3 took them for
  Flash-Next: a 64 GiB KV pool and a 64k default context, which capped how many agents fit (256 agents x 16k ran at 260
  tok/s instead of 2,362). GGUF starts were not affected. The Mac engine is otherwise unchanged from 0.6.3.
- **DGX Spark, Qwen4:**
  - Hyper-connection weights are dequantised once instead of on every call: the same output bytes, about 3% faster
    decode at 64 agents.
  - A faster GDN recurrence is available as an opt-in (`GDN_RECUR2=1`). See [docs/SPARK.md](docs/SPARK.md).
- **Measured on 0.6.3's Mac engine** (unchanged here), Qwen4 UD-IQ4_XS `fast`, `quick64.py`, wall power:
  - 384 agents x 4k on one Mac Studio M5 Ultra: 3,288 tok/s at 287 W, every answer correct.
  - 64 agents x 8k on a 64 GB Mac mini M5 Pro: 579 tok/s at 77 W.

## What's new in 0.6.3

4 December 2026 ([CHANGELOG](CHANGELOG.md)). **Qwen4-35B-A3B with images, faster, on the Mac and the DGX Spark.**

- **Images for Qwen4 from every source:** Qwen's folders, MLX conversions and Unsloth GGUFs (with their
  `mmproj-BF16.gguf`, byte-identical to Qwen's vision tower). Median KL against Qwen's Transformers code on image
  prompts: 0.002.
- **`fast` is 9-11% faster for Qwen4 at 64 agents, at the same quality:** 1,698 tok/s with UD-IQ4_XS and 1,326 with
  the 8-bit original on one Mac Studio M5 Ultra, KL unchanged.
- **Long context fixed:** Qwen4 now retrieves correctly past 262K tokens (needles pass at 843K).
- **512 agents** on one Mac Studio: 2,387 tok/s at 8k each, every request answered.
- **32 GB Mac mini M6:** Qwen4 UD-IQ4_XS with 2 x 64k context (187k tokens of KV), 68 tok/s for two agents.
- **DGX Spark:** Unsloth GGUFs and Qwen's bf16 folder load directly (KL 0.026 / 0.016), and images work.

## What's new in 0.6.2

4 December 2026 ([CHANGELOG](CHANGELOG.md)). **Qwen4-35B-A3B from the checkpoints people actually use.**

- **Qwen's own folders load directly**: `Qwen/Qwen4-35B-A3B` (bf16) and `Qwen/Qwen4-35B-A3B-FP8`, 8-bit at load, cached
  after the first start. Fidelity against the bf16 original: KL 0.0135, inside the noise between two bf16 implementations.
- **Unsloth's GGUF files load directly** (`unsloth/Qwen4-35B-A3B-GGUF`, split files, tokenizer and chat template from the
  file): UD-Q4_K_S at KL 0.033, UD-IQ4_XS at 0.040. UD-Q4_K_S fits a 32 GB Mac with `GGUF_MID_BITS=4`.
- **64 agents at 32k each on a Mac Studio M5 Ultra**: 1,180 tok/s from Qwen's bf16 folder, 1,304 from UD-Q4_K_S and
  1,417 from UD-IQ4_XS, every answer checked.
- `mlx-community/Qwen4-35B-A3B-4bit`, 0.6.0's recommendation, is no longer recommended: it is far from Qwen's model
  (KL 0.36), whichever engine runs it.

## What's new in 0.6.1

4 December 2026: a licence-notice fix only ([CHANGELOG](CHANGELOG.md)). `NOTICE` now credits oMLX for
`qsa_nx8.metal`, which 0.6.0 shipped without the attribution. Every binary is byte-identical to 0.6.0. The DGX Spark
download stays `inferd-0.6.0-spark-cuda13-arm64.tar.gz` from the v0.6.0 release.

## What's new in 0.6.0

4 December 2026, changes from 0.5.6 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.6.0),
[CHANGELOG](CHANGELOG.md)).

- **Qwen4-35B-A3B on every Mac, from the 32 GB Mac mini up** (`mlx-community/Qwen4-35B-A3B-4bit`, exact preset). Its
  11 GB n-gram table stays on the SSD on Macs with less than four times its size in memory, so the 32 GB M6 runs it.
  Measured with `bench/quick64.py` (each agent primes a 4k-token context, then every agent takes a turn at once, three
  rounds, every answer checked; whole machine at the wall):

  | Mac | Agents at once | Tokens / s | Tokens per joule |
  |---|---|---|---|
  | Mac mini M6, 32 GB | 16 | 184 (3 runs) | 5.4 |
  | Mac mini M5 Pro, 64 GB | 64 | 503 (3 runs) | |
  | Mac Studio M5 Ultra, 512 GB | 256 | 2,369 (3 runs) | 9.1 |
  | Mac Studio M5 Ultra, 512 GB | 384 | 2,563 (1 run) | 10.2 |

  One agent decodes at 55 (M6), 85 (M5 Pro) and 175 (M5 Ultra) tokens a second. The logits match mlx-lm on every Mac
  tested (top-1 agreement, KL under 0.02 over 4 x 2,048 tokens). mlx-lm's conversion leaves out three numbers the
  n-gram layer needs: `python3 tools/qwen4_ple_multipliers.py <model dir>` adds them, and `run.sh` says so if they are
  missing. Start it with `run.sh start --model <model dir>`.
- **Qwen4-35B-A3B on the DGX Spark** (`inferd-0.6.0-spark-cuda13-arm64.tar.gz`, the first Spark build since 0.5.0):
  `MODEL=q4n` (`RadixArk/Qwen4-35B-A3B-NVFP4`, with the checkpoint's MTP head drafting) or `MODEL=q4` (Qwen's FP8
  release). One Spark, fast preset with MTP, `conc.py --mode followup` at 16k (a different harness from the Mac table
  above, one run per cell): 85 / 303 / 468 / 680 / 932 tokens a second for 1 / 8 / 16 / 32 / 64 agents. Text only on the
  Spark for now. Run lines and limits: [docs/SPARK.md](docs/SPARK.md).
- **More than 256 agents per server.** The front end refused request 257 onward (HTTP 503: its in-flight and context
  caps were 256); `run.sh` now raises both with `--agents`. macOS also caps a server's queue of waiting connections at
  128, so a burst of hundreds of new connections can be reset: on a Mac serving more than 256 agents, raise it with
  `sudo sysctl -w kern.ipc.somaxconn=4096`.
- **Fixed: wrong output on the Mac mini M6 from Qwen4-35B-A3B and Hy4-flash.** Metal's `sign()` returns wrong values on
  the M6 GPU; the two kernels that used it no longer do. Other Macs are byte-identical to 0.5.6.

## What's new in 0.5.6

1 December 2026, changes from 0.5.5 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.6),
[CHANGELOG](CHANGELOG.md)). One opt-in feature; with it off, served text is identical to 0.5.5's.

- **Elastic KV: several models on one Mac share one KV budget** (#24, opt-in: `run.sh start ... --kv-min GiB
  [--kv-max GiB] [--kv-shared GiB]`). Each engine's pool grows from the shared budget before it evicts its own cache,
  and gives back free extents, then cold cached prefixes (to the SSD tier), when another engine needs room; running
  work and pinned contexts are never taken. On a Mac Studio with Flash-Next and the 27B resident (8 GiB shared vs
  4 + 4 fixed), the 27B's follow-up turns went from 4.7 s to 0.3 s to first token. Guide:
  [docs/SERVING.md](docs/SERVING.md#elastic-kv-several-models-on-one-mac).
- **`GET /v1/memory`** shows each engine's KV lease and the reasons for every grow and reclaim; `/metrics` gains the
  matching gauges and counters when elastic KV is on.

## What's new in 0.5.5

30 November 2026, changes from 0.5.4 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.5),
[CHANGELOG](CHANGELOG.md)). Fixes; the kernels are byte-identical to 0.5.4 and served text is unchanged.

- **No more engine abort on a busy, small KV pool.** With the default `MID_SNAP=2`, two short follow-up turns planned
  ahead of a long prompt's prefill could overfill a step, and the engine aborted (`mid-step snapshot: unsupported`,
  then 503 for every open request). In 0.5.3 and 0.5.4; steps now stay within their budget.
- **Image-heavy requests no longer stall the front end** (#13). A long screenshot history makes request lines of
  hundreds of MB; writing one while the engine socket still held an earlier write cost time that grew with the
  square of its size (18 s at 128 MiB, minutes beyond), with every other request waiting and the engine idle. Now
  linear: three agents with 12 shared screenshots each, first tokens 2.0 / 24.5 / 44.0 s before, 2.1-2.4 s now.
- **`INFERD_CLIENT_STALL`** (default 300 s, 0 off): a stream whose client stopped reading is cancelled and frees its
  engine seat, instead of generating until `max_tokens`.
- Front-end dependencies: fastapi 0.165.0, mlx 0.32.5, mlx-vlm 0.8.1, transformers 5.24.1, numpy 2.5.5, httpx 0.29.0.

## What's new in 0.5.4

30 November 2026, changes from 0.5.3 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.4),
[CHANGELOG](CHANGELOG.md)). Front end only: the engine binaries are byte-identical to 0.5.3, and replies are unchanged.

- **Scoped API keys** (`INFERD_API_KEYS_FILE`): `read` keys for agents (completions, tokenize, models), `metrics` for
  Prometheus, `admin` for contexts, sessions and the cache. Keys are added, rotated and revoked by editing the file,
  without a restart. `INFERD_API_KEY` works as before. [SECURITY.md](SECURITY.md#credentials)
- **Audit log:** one line per request with the key's id (never the secret), on by default with a keys file.
- **Paging** for `GET /v1/contexts` and the new `GET /v1/sessions` (`limit` and an `after` cursor).
- Docs: prompt injection in agent and tool use ([SECURITY.md](SECURITY.md)), rate limits and safe retries
  ([SUPPORT.md](SUPPORT.md#rate-limits-and-overload)).

## What's new in 0.5.3

30 November 2026, changes from 0.5.2 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.3),
[CHANGELOG](CHANGELOG.md)). Mostly fixes for the open GitHub issues:

- **Tool calls stream as they are written** (#12): the call's name first, then its arguments in pieces, as OpenAI's API
  does, instead of one delta at the end (a 12,518-character `Write` on a Mac mini M5 Pro: one delta after 194.7 s
  before, now 3,080 deltas at most 1.1 s apart). A call cut off by `max_tokens` ends with `finish_reason: "length"`
  and `inferd.incomplete_tool_call`, never as text or as an executable call. Streams send `: keep-alive` comments when
  silent for 15 s.
- **GLM-5.3, GLM-5.3-Flash and DeepSeek V4.1 tool calls come back as `tool_calls`**; before, their own formats came
  back as text. Inkling 2 Mini's calls stream the same way.
- **A `</think>` quoted in inline code no longer ends the reasoning early** (#15), streamed or not, and structured
  output with thinking on starts its JSON only at the real end of the reasoning.
- **Qwen3.6-35B-A3B in `exact`: drafted replies are byte-identical to plain ones** (row-invariant decode and verify
  steps). Replies differ from 0.5.2's (a bit-changing default); `ROW_INV=0` restores the old steps.
- **Faster follow-up turns:** an idle engine gathers a burst of agent turns into one step, and prompt-end snapshots are
  written mid-step. Same replies. Mac Studio M5 Ultra, 35B, 64 agents on 16k: +19.6% total tok/s, median follow-up
  first token about 7.5 s -> 3.4 s. Opt out: `ADMIT_GATHER_MS=0 MID_SNAP=1`.
- `GET /v1/requests` shows where each request in flight is (front end or engine), for diagnosing stalls (#13).

## What's new in 0.5.2

30 November 2026, changes from 0.5.1 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.2),
[CHANGELOG](CHANGELOG.md)):

- **Inkling 2 Mini drafts with Inco AI's DFlash2 draft model by default.** `./install.sh --model inkling` downloads
  Inkling 2 Mini and `incoai/Inkling-2-Mini-DFlash2` at pinned revisions, and `./run.sh start --model inkling` (or the
  checkpoint's folder) drafts with it; without it, Inkling drafts with its own DSpark head. Replies are byte-identical
  to undrafted ones. On a Mac mini M5 Pro, one user at 2k context: prose 35.4 -> 40.2 tok/s, code 35.4 -> 57.4 tok/s
  (DSpark: 35.2 / 53.8); about 1.6 GiB more memory. `--draft none` turns drafting off.
- **A clearer start-up error when the front end's Python is missing:** a named start now says which venv it looked for
  and how to create it (`./install.sh`) or point `PY` / `INFERD_VENV` elsewhere.

## What's new in 0.5.1

29 November 2026, changes from 0.5.0 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.1),
[CHANGELOG](CHANGELOG.md)):

- **Serve a GGUF file on the Mac.** `./run.sh start --model /path/model.gguf` serves a llama.cpp GGUF of Qwen3.5, 3.6
  or 3.8 (dense), text only, with the tokenizer and chat template taken from the file (or from a Hugging Face folder
  with `--tokenizer`). Ollama blobs work too. [docs/LOADING.md](docs/LOADING.md#serving-a-gguf-file-on-a-mac)
- **Cached image embeddings across turns** (by @Linwei-Chen, #8): agents that resend the same screenshots skip the
  vision tower; on a Mac mini M6, 19 warm screenshots prepare in 0.04 s instead of 31.6 s.
- **More agents per Mac on the 27B:** the scheduler keeps waiting agents' resume points when snapshot slots run short
  (M5 Pro, 24 agents: 9.07 -> 17.53 turns a minute). Same output bytes.
- `--quant` works with the DFlash2 drafter; pinned model downloads ([docs/MODEL-REVISIONS.md](docs/MODEL-REVISIONS.md)).

## What's new in 0.5.0

29 November 2026, changes from 0.4.5 ([release notes](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.0)):

- **inferd runs on the NVIDIA DGX Spark.** A CUDA engine for the GB10 with the same OpenAI API: Qwen3.8-27B,
  Qwen3.8-Flash-Next (one Spark, or two with expert parallelism), Inkling 2 Mini, Qwen3.6-35B-A3B, DeepSeek V4.1 Flash
  on two Sparks, and Qwen3 embeddings. On one Spark, 64 agents on 16k contexts: 905 tok/s on the 35B, 712 on
  Flash-Next; DeepSeek on two Sparks, 192 with 48 agents. [docs/SPARK.md](docs/SPARK.md)
- **New models on the Mac.** Inkling 2 Mini from a 32 GB Mac mini; Qwen3.6-35B-A3B; and on a Mac Studio DeepSeek V4.1
  Flash, GLM-5.3, GLM-5.3-Flash and Hy4-flash. [docs/MODELS.md](docs/MODELS.md)
- **Two presets: exact and fast.** exact, the default, keeps the checkpoint's own numerics; fast adds 8-bit KV and other
  measured approximations for about twice the agents in the same memory. On a Mac Studio, 64 Flash-Next agents on 16k
  contexts: 1,560 tok/s (fast). [docs/PRESETS.md](docs/PRESETS.md)
- **Load what you have; agents share a context.** Hugging Face checkpoints of the Qwen family load directly (GGUF files
  too on the DGX Spark, as a preview; `run.sh plan` shows what fits first), and agents forked from one conversation
  share a single copy of its cache: 8 agents forking a 64k conversation on a 32 GB Mac mini, 60.9 tok/s, first token
  8.1 s. [docs/LOADING.md](docs/LOADING.md)
- The Qwen-family models share one scheduler with every multi-agent feature; Inkling 2 Mini, DeepSeek V4.1,
  GLM-5.3-Flash and Hy4-flash run on their own servers with a subset ([docs/LIMITS.md](docs/LIMITS.md),
  [docs/SERVING.md](docs/SERVING.md)).

## Getting started

You need a Mac with Apple Silicon on macOS 27 or 26 and Python 3.12, or an NVIDIA DGX Spark. The steps are for release
0.8.3. **On a DGX Spark:** see [docs/SPARK.md](docs/SPARK.md). **On a Mac**, four steps (click one to open it); the same
steps, with a client example in 14 languages, are on **[inferd.incept5.ai](https://inferd.incept5.ai/start.html)**.

<details><summary><b>1. Download and check</b>: the macOS 27 file from the v0.8.3 release</summary>

Download [inferd-0.8.3-macos27-arm64.tar.gz](https://github.com/Incept5-AI/inferd/releases/download/v0.8.3/inferd-0.8.3-macos27-arm64.tar.gz)
and its [.sha256](https://github.com/Incept5-AI/inferd/releases/download/v0.8.3/inferd-0.8.3-macos27-arm64.tar.gz.sha256)
from the [v0.8.3 release](https://github.com/Incept5-AI/inferd/releases/tag/v0.8.3). No Xcode needed. The release gate
passed from this file on a Mac Studio M5 Ultra and Mac minis M5 Pro, M6 and M4 Pro. (DGX Spark: the
`inferd-0.8.3-spark-cuda13-arm64.tar.gz` file from the same release, see [docs/SPARK.md](docs/SPARK.md).)

```bash
cd ~/Downloads && shasum -a 256 -c inferd-0.8.3-macos27-arm64.tar.gz.sha256   # prints OK
tar xzf inferd-0.8.3-macos27-arm64.tar.gz && cd inferd-0.8.3
```

**macOS 26 (beta): build from source.** 0.8.3 has no macOS 26 download, and it is not tested on macOS 26. Why: our GPU
kernels are built and checked with macOS 27's Metal tools, and in our tests a build made for macOS 26 gave wrong answers
when run on macOS 27 (MLX's neural-accelerator matrix kernels, on long prompts), so each build only runs on the macOS it
was made for. Building on your macOS 26 Mac compiles it for that system, and it should work: release 0.4.0 passed the
full release gate on two testers' macOS 26 Macs. But the M5 and M6 neural-accelerator paths behind the big multi-agent
numbers have never been checked on macOS 26, so treat speed and results there as unverified, and tell us what you see.
It needs Xcode (not just the Command Line Tools) and its Metal compiler, once: `xcodebuild -downloadComponent
MetalToolchain` (see [Building from source](#building-from-source)). Then carry on from step 2 in `backends/metal/` (the Mac engine's directory since 0.7.3; it was `engine/` up to v0.7.2):

```bash
git clone https://github.com/Incept5-AI/inferd && cd inferd && git checkout v0.8.3 && cd backends/metal
./build.sh                                   # under a minute
```

</details>

<details><summary><b>2. Use a model you already have</b> (or download one)</summary>

Most people already have models on disk. inferd looks for them first and loads them where they are, with no copy:

```bash
./install.sh              # sets up the small Python front end; downloads nothing
./install.sh --list       # models it found in ~/models, the Hugging Face cache and LM Studio
./run.sh plan ~/.lmstudio/models/mlx-community/Qwen3.6-35B-A3B-4bit   # fit, memory, start-up time; loads nothing
```

- **What loads as it is:** any MLX folder of a supported model (4- to 8-bit or bf16), such as LM Studio's
  `~/.lmstudio/models/<org>/<name>` or a Hugging Face cache snapshot,
  `~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<rev>`. The engine is picked from the checkpoint (Inkling
  and DeepSeek have their own). GLM-5.3, GLM-5.3-Flash, Hy4-flash and the small Qwen3.5 builds were removed after
  0.7.2, the last release that serves them ([docs/MODELS.md](docs/MODELS.md)).
- **Hugging Face bf16 releases** of Qwen3.5, 3.6 and 3.8 load directly too; add `--quant a8` or `a4` to make them 8- or
  4-bit while loading (lossy, and your choice). A load that would take over about 30 s writes a conversion cache,
  `.inferd-cache`, beside the model folder, so the next start reads it directly.
- **GGUF files** (llama.cpp, Qwen3.5 / 3.6 / 3.8 dense) serve as they are, text only: `./run.sh start --model
  ~/models/Qwen3.8-27B-Q4_K_M.gguf --quant a8`. The tokenizer and chat template come from the file; `--tokenizer
  <folder>` uses a Hugging Face folder's instead. An Ollama blob (`~/.ollama/models/blobs/sha256-...`) works too:
  inferd recognises a GGUF by its contents, not its name. Where the GGUF's bf16 does not fit, `run.sh` says so and names
  the `--quant` choices that do ([docs/LOADING.md](docs/LOADING.md#serving-a-gguf-file-on-a-mac)). On the DGX Spark a
  GGUF or a Hugging Face folder loads through `WEIGHTS=`, as a preview ([docs/SPARK.md](docs/SPARK.md)).

**No model yet?** The model our numbers use is Qwen4-35B-A3B from Unsloth's GGUF (UD-IQ4_XS, about 32 GB, two split
files), which runs on every Mac from the 32 GB Mac mini up:

```bash
hf download unsloth/Qwen4-35B-A3B-GGUF --include 'UD-IQ4_XS/*' --local-dir ~/models/Qwen4-35B-A3B-GGUF
```

Or one command downloads Qwen3.8-27B 4-bit with its DFlash2 draft model into `~/models` (about 17 GB): `./install.sh
--model 27b`. Other names: `27b-8bit` (64 GB Macs), `flash-next` (Mac Studio, 256 GB), `inkling` (Inkling 2 Mini with
Inco AI's DFlash2 draft model, about 20 GB; 32 GB Macs).

</details>

<details><summary><b>3. Start it</b>: <code>./run.sh start --model &lt;folder or name&gt;</code></summary>

The engine and its OpenAI-compatible server start on port 8300, sized for your Mac's memory. A model given by folder
runs without a draft model unless you add `--draft <folder>`; the names `27b`, `27b-8bit`, `flash-next` and `inkling` bring
theirs. Inkling, by name or by folder, drafts with `incoai/Inkling-2-Mini-DFlash2` when it is on the Mac and otherwise with
its checkpoint's own DSpark head; the start-up line says which (`--draft none` turns drafting off). Drafts never change a
reply: every drafted token is verified by the model.
Presets: `INFERD_PRESET=exact` (the default) or `fast` (8-bit KV: about twice the agents in the same memory).

```bash
./run.sh start --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS          # Qwen4-35B-A3B: the folder of split GGUF files
GGUF_MID_BITS=4 INFERD_PRESET=fast ./run.sh start --model ~/models/Qwen4-35B-A3B-GGUF/UD-IQ4_XS   # the same on a 32 GB Mac
./run.sh start --model ~/.lmstudio/models/mlx-community/Qwen3.6-35B-A3B-4bit
./run.sh start --model ~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B/snapshots/<rev> --quant a4
./run.sh start --model 27b              # by name: the 27B 4-bit + its drafter
```

</details>

<details><summary><b>4. Talk to it</b>: any OpenAI client at <code>http://localhost:8300/v1</code></summary>

Talk to it from anything that speaks the OpenAI API (agent frameworks connect by changing the base URL to
`http://localhost:8300/v1`):

```bash
curl localhost:8300/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Hello"}]}'
```

```python
from openai import OpenAI                        # pip install openai
client = OpenAI(base_url="http://localhost:8300/v1", api_key="not-needed")
reply = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

</details>

<details><summary><b>More on these steps</b>: options, how models are found, checks</summary>

- `./run.sh status` and `./run.sh stop` manage the server; `./run.sh --help` lists everything. `--dry-run` prints the
  command lines it resolves; `--agents`, `--context`, `--kv`, `--snapshots` and `--port` override the sizing
  ([docs/MACHINES.md](docs/MACHINES.md), [docs/RUN.md](docs/RUN.md)). `--agents N` also sets snapshots unless
  `--snapshots` is given: N on a 32 GB Mac, where every spare slot is KV the agents need, and 2N above, where a free
  slot at each turn keeps speculation up. Below 256 GB it also turns on the SSD tier, in
  `~/Library/Caches/inferd/spill-<port>` (up to 64–96 GiB; `--spill off` to disable). The tier **stays on disk after
  `./run.sh stop`**, on purpose: agents' contexts come back from it after a restart. `./run.sh clean [port]` deletes it
  (only that port's tier, and only while no server runs there).
- **How models are found.** `install.sh --model` and `run.sh start --model` look for each repo, in order, in
  `~/models` (`INFERD_MODELS`), the Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else
  `~/.cache/huggingface/hub`: the snapshot `refs/main` points to, else the newest complete one) and LM Studio
  (`LMSTUDIO_MODELS`, else `~/.lmstudio/models`, then `~/.cache/lm-studio/models`), and use the first complete copy
  where it is: no copy, no download. Complete means `config.json` plus every shard the index lists, non-empty. Same
  weights only: the exact repo id is preferred, and the known equivalent builds in `tools/models.zsh` are used too, with
  a note (for `27b`: `lmstudio-community/` and `Qwen/Qwen3.8-27B-MLX-4bit`; for the drafter:
  `z-lab/Qwen3.8-27B-DFlash2`, byte-identical); `--exact` (on both scripts) takes only the exact repo ids, as the
  benchmarks do. Every candidate's `config.json` must match the architecture, size, bits and group size, so an 8-bit
  build never stands in for `27b`. Both scripts say which copy they chose and why; `./install.sh --list` (or
  `./run.sh models`) shows what each name finds, and `./install.sh --download` downloads into `~/models` anyway.
  `install.sh --model 27b` downloads `mlx-community/Qwen3.8-27B-4bit` and `incoai/Qwen3.8-27B-DFlash2`;
  `install.sh --model inkling` downloads `thinkingmachines/Inkling-2-Mini` and `incoai/Inkling-2-Mini-DFlash2`.
- The vLLM-style API (completions, logprobs, guided output, `/metrics`, …): [docs/API-COMPAT.md](docs/API-COMPAT.md).
- Optional check of the build on your Mac, a few minutes with no other model running:
  `PY=~/.venvs/inferd/bin/python tools/release_gate.sh ~/models/Qwen3.8-27B-4bit ~/models/Qwen3.8-27B-DFlash2`.
  During the gate macOS may show a Python crash report: `test_image_decode` aborts a helper process on purpose, and it
  is not a failure.
- A build made for one macOS major refuses to start on the other (`install.sh` and `run.sh` check). Never run a build
  made for macOS 26 on macOS 27: its kernels compute wrong logits there at prefill chunks of 256+ rows.

</details>

### Optional macOS menu-bar app

[Inferd Control](https://github.com/Linwei-Chen/inferd-control) is an independent community app for Apple Silicon Macs.
It can start and stop local inferd instances, adjust per-instance settings, and display live Prefill and Decode rates.
Install it separately using the [app's installation guide](https://github.com/Linwei-Chen/inferd-control#install), which lists the supported inferd versions. The app interface is in Simplified Chinese.

Serving 256 or more agents needs a few raised limits (open files, the front end's in-flight cap, the engine's inbox, macOS's
listen queue, a longer event timeout): [docs/MACHINES.md](docs/MACHINES.md#running-hundreds-of-agents-256).

## Benchmarks

What one machine sustains with Qwen4-35B-A3B: every agent holds its own conversation and they all send their next turn
at once, 512-token replies, 3 rounds, every answer checked (`bench/quick64.py`, unmodified), a fresh server per run, mean
of 2 runs unless a row says otherwise, on release 0.8.2 at its defaults (re-measured 24 December 2026). Macs: Unsloth's
UD-IQ4_XS GGUF (converted at load on 64 GB and larger Macs, served natively on the 32 GB M6) with each Mac's default
drafter ([docs/RUN.md](docs/RUN.md)): on the M5 Ultra the checkpoint's MTP head at
1 agent, Inco AI's DFlash2 at 2-128 and none above 128; on the M5 Pro MTP at 1-4 and RadixArk's DFlash2 at 5-128; on the
M6 MTP at 1-2 and Inco AI's DFlash2 at 3-128. DGX Spark: RadixArk's NVFP4 checkpoint with its MTP drafts, one run on
each of two Sparks. Total tokens a second; wall power where a plug was logging.

**Mac Studio M5 Ultra** (512 GB from $22,299; 256 GB from $9,499):

| Mac Studio | Setting | Agents | Total tok/s |
|---|---|---|---:|
| 512 GB | 8k contexts, exact | 1 / 8 / 32 / 64 / 128 / 256 / 512 | 366 / 1,121 / 1,905 / 2,484 / 2,777 / 2,318 / 2,349 |
| 512 GB | 8k contexts, fast | 128 / 256 / 512 / 768 / 1,024 | 3,142 / 2,798 / 2,957 / 2,823 / 2,663 |
| 512 GB | 16k contexts, exact | 64 / 128 / 256 | 2,409 / 2,721 / 2,218 |
| 512 GB | 16k contexts, fast | 64 / 128 / 256 | 2,552 / 3,070 / 2,604 |
| 256 GB | 8k contexts, exact | 1 / 8 / 32 / 64 / 128 | 355 / 1,089 / 1,940 / 2,516 / 2,809 |
| 256 GB | 16k contexts, fast | 1 / 8 / 32 / 64 / 128 | 357 / 1,040 / 2,064 / 2,648 / 3,065 |
| 256 GB | 32k contexts, exact | 8 / 16 / 32 / 64 | 1,081 / 1,478 / 1,874 / 2,309 |
| 256 GB | 32k contexts, fast | 32 / 64 | 1,933 / 2,447 |

On the 512 GB Studio throughput peaks at 128 agents and falls by up to 15% beyond it, so you don't need to test past
that (the 256 GB Studio was measured up to 128).
Wall power: 128 agents on the 256 GB Studio drew 293.7 W under exact (9.6 tokens per joule) and 267.6 W under fast on 16k
(11.5); 512 agents on 8k on the 512 GB Studio drew 238.3 W under exact (9.9) and 219.0 W under fast (13.5). One run at
768 and 1,024 agents (fast, 8k). Answers: 767 of 768 right at 128 agents on the 256 GB Studio (exact), 3,068 of 3,072 at
512 agents on the 512 GB Studio (exact) and 3,068 of 3,072 at 1,024 (fast); the misses are the model's own (a refusal of
the answer format or a slip in a sum), never errors or crossed replies.

**Mac mini** (M6 32 GB from $1,299; M5 Pro 64 GB from $2,899):

| Mac mini | Setting | Agents | Total tok/s |
|---|---|---|---:|
| M5 Pro, 64 GB | 8k contexts, exact | 1 / 4 / 8 / 16 / 32 | 157 / 269 / 371 / 511 / 633 |
| M5 Pro, 64 GB | 8k contexts, fast | 1 / 4 / 8 / 16 / 32 / 64 | 164 / 275 / 391 / 532 / 690 / 950 |
| M5 Pro, 64 GB | 16k contexts, fast (no wall reading) | 8 / 16 / 32 | 394 / 534 / 658 |
| M6, 32 GB | 4k contexts, exact | 1 / 2 / 4 | 96.8 / 135 / 154 |
| M6, 32 GB | 8k contexts, fast | 1 / 2 / 4 / 8 / 16 | 100 / 129 / 153 / 211 / 80.7 |
| M6, 32 GB | 64k contexts, fast | 1 / 2 | 90.9 / 13.2 |

The M6 serves the GGUF's experts natively (the default since 0.7.8: closer to bf16, KL 0.029 against 0.044, but slower
than 0.7.6's requantised `GGUF_MID_BITS=4` load, an approximation, which reads 177.8 at 4 x 4k on 0.8.2). With the vision tower
loaded (the default) a 32 GB Mac has room for 1.6-1.7 GiB of KV, so at 16 x 8k and 2 x 64k the agents take turns; a
text-only start (`VISION=0`) writes 163.6 and 128.0 there. Wall power: M5 Pro 78.6 W at 32 agents exact (8.1 tokens per
joule), M6 35.2 W at 4 agents exact (4.4).

**NVIDIA DGX Spark** (GB10, 128 GB):

| Setting | Agents | Total tok/s | Wall power |
|---|---|---:|---:|
| 4k contexts, exact | 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 | 68.1 / 114 / 186 / 285 / 446 / 655 / 790 / 1,109 | 126 W at 128 (8.8 tok/J) |
| 4k contexts, fast | 1 / 2 / 4 / 8 / 16 / 32 / 64 / 128 / 256 | 99.3 / 150 / 232 / 345 / 548 / 777 / 1,074 / 1,387 / 1,703 | 134 W at 256 (12.7 tok/J) |

Exact is `MODEL=q4n` at run.sh's defaults; fast is `Q4_DENSE8=1 LM8=1 HC8=1 STATE=bf16 KV8=1` (the Spark's run.sh has no
preset switch for this model). From 64 agents up, snapshots were sized to the agents (`SNAPSHOTS` = agents + 8, as for
`--agents` on the Mac): the Spark default keeps 48, and with more agents than that the rest re-read their context every
turn (exact reads 568 at 64 agents and 417 at 128 that way). Set `SNAPSHOTS` when you serve more than 48 agents.

Release 0.6.4, the [agent-test](https://github.com/Incept5-AI/agent-test) sweep (each agent is brought to its context,
then 3 rounds), mean of two Sparks, not re-measured on 0.8.2:

| Setting | Agents | Total tok/s | Wall power |
|---|---|---:|---:|
| 16k contexts, exact / fast | 64 | 640 / 711 | 128 W |
| 64k contexts, exact / fast | 16 | 283 / 299 | 124–125 W |

0.6.4's Spark engine serves contexts up to 262,144 tokens. `conc.py` follow-ups on the Spark (fast, MTP, 16k)
measure differently: 472 / 715 / 955 tok/s at 16 / 32 / 64 agents on 0.6.4.

<details><summary><b>Other models</b>: Qwen3.8-Flash-Next, Qwen3.8-27B, Qwen3.6-35B-A3B, Inkling 2 Mini, DeepSeek, GLM and Hy4 (release 0.5.0)</summary>

Release 0.5.0, 29 November 2026, unless a row says otherwise: `bench/quick64.py` on the Macs, `conc.py` follow-ups on
the Spark.

**Mac Studio M5 Ultra** (256 GB, from $9,499, unless a row says 512 GB):

| Model and setting | inferd |
|---|---:|
| Qwen3.8-Flash-Next, 8 / 16 / 32 agents on 16k contexts, total tok/s (fast) | 694 / 987 / 1,319 |
| Qwen3.8-Flash-Next, 64 / 160 agents on 16k contexts, total tok/s (fast; exact at 64: 1,508) | 1,560 / 1,750 |
| Qwen3.6-35B-A3B (mixture of experts), 64 agents on 16k contexts, total tok/s (exact, 26 November build) | 1,320 |
| 512 GB Studio: DeepSeek V4.1 Flash, 8 / 16 agents on 16k (exact, 24 November build) | 140 / 155 |
| 512 GB Studio: GLM-5.3-Flash / Hy4-flash, 16 agents on 16k (exact, 22–25 November builds; both removed after 0.7.2) | 154 / 130 |

Models: Qwen3.8-Flash-Next, MLX oQ4e 4-bit (Jundot) + MTP drafts; Qwen3.6-35B-A3B, MLX 4-bit (mlx-community) + DFlash2
drafter. Flash-Next: mean of 3 runs per point; under exact (bf16 KV cache, half the tokens) 160 agents x 16k do not fit
256 GB.

**Mac mini** (M6 32 GB from $1,299; M5 Pro 64 GB from $2,899):

| Mac mini | Model and setting | inferd |
|---|---|---:|
| M6, 32 GB | Qwen3.8-27B + drafter, 4 / 16 agents taking turns on 16k contexts, total tok/s (fast; exact 110 / 108; 28 November build) | 119 / 128 |
| M6, 32 GB | Inkling 2 Mini, 8 agents on 4k contexts, total tok/s (exact; with its DSpark drafter 68.5) | 59.4 |
| M6, 32 GB | 8 agents forked from a 63.5k-token conversation: first word (median) / the idle main thread's next turn | 5.5 s / 0.3–2.5 s |
| M5 Pro, 64 GB | Qwen3.8-27B + drafter, 8 / 16 agents taking turns on 16k contexts, total tok/s (fast; exact 201 / 226) | 209 / 237 |
| M5 Pro, 64 GB | Qwen3.6-35B-A3B, 32 agents taking turns on 4k / 16k contexts, total tok/s (exact, 28 November build) | 637 / 432 |
| M5 Pro, 64 GB | Inkling 2 Mini, 2 / 8 / 12 agents on 4k contexts, total tok/s (exact) | 51.7 / 93.8 / 119.6 |

Models: Qwen3.8-27B, MLX 4-bit (mlx-community) + DFlash2 drafter; Qwen3.6-35B-A3B, MLX 4-bit (mlx-community) + DFlash2
drafter; Inkling 2 Mini, its own NVFP4 / MXFP8 weights. On the M6 with 16 agents, 8 are served at a time (the others
wait their turn).

**NVIDIA DGX Spark** (GB10, 128 GB; `conc.py` follow-ups: every agent holds its 16k conversation and sends its next turn
at once, so these differ from the Spark's `quick64.py` pair under Fast, or exact):

| Model and setting | inferd |
|---|---:|
| Qwen3.6-35B-A3B, 64 agents on 16k contexts: total tok/s (fast / exact), median first token | 905 / 646, 1.2 s |
| Qwen3.8-Flash-Next, 64 agents on 16k contexts: total tok/s (fast), median first token | 712, 1.4 s |
| Qwen3.8-27B with its drafter, 64 agents on 16k contexts: total tok/s (fast) | 571 |
| Inkling 2 Mini, 64 agents on 16k contexts: total tok/s (fast / exact) | 492 / 212 |
| DeepSeek V4.1 Flash on two Sparks, 48 agents on 16k contexts: total tok/s, median first token | 192, 1.5 s |
| Qwen3.6-35B-A3B, one agent: decode at 2k / 16k / 64k, tok/s (fast) | 137 / 129 / 107 |

Models: Qwen3.8-Flash-Next, NVIDIA FP4-Local + MTP; Qwen3.6-35B-A3B, NVFP4 (unsloth) + MTP; Qwen3.8-27B, NVFP4
(unsloth) + DFlash2; Inkling 2 Mini, its own NVFP4 / MXFP8 weights + DSpark; DeepSeek V4.1 Flash, EXL3 2.9-bit
(Mia-AiLab), two Sparks. Median of 3 runs, 0 errors.

</details>

<details><summary><b>Next to other engines</b></summary>

Same machine, weights and harness; each engine's version and date as given. Only workloads where inferd leads at some
point are listed, with where the lead changes.

| Machine | Workload | inferd 0.5.0 | Other engine | Where the lead changes |
|---|---|---|---|---|
| Mac Studio M5 Ultra 256 GB | Flash-Next on 16k: 1 agent decode (drafted); 8 / 16 / 32 agents total tok/s | 112.2; 694 / 987 / 1,319 | TensorFold 1.3.7: 130.9; 274 / 228 / cannot start 32 x 16k. oMLX 0.8.4: 120.3 (plain); 258 / 301 / 233 | Both lead one agent's decode; inferd leads from 8 agents, and its first token is the soonest (2.95 s against 3.35 / 3.67 s) |
| Mac mini M5 Pro 64 GB | 35B, 32 agents on 4k / 16k, total tok/s (same session, 28 November) | 637 / 432 | Splash 1.7.3: 582 / 488 | inferd leads at 4k; Splash at 16k (it decodes 4 agents at a time and queues the rest) |
| Mac mini M5 Pro 64 GB | Inkling 2 Mini, 2 / 8 agents on 4k, drafted, total tok/s (same session, 29 November) | 87.9 / 108.5 | oMLX 0.8.4 (MTP): 85.1 / 90.8 | oMLX leads one user's prose decode by 9-11%; inferd from 2 agents |
| Mac mini M6 32 GB | 27B, 4 agents on 16k, total tok/s | 119 (fast, 28 November) | Splash 1.7.3: 89.3 (26 November, another session) | inferd leads |
| Mac mini M6 32 GB | Inkling 2 Mini, 8 agents on 4k, total tok/s (same session, 29 November) | 59.4 (DSpark 68.5) | oMLX 0.8.4: does not complete (20–21 errors) | inferd leads |
| DGX Spark | Flash-Next, 8 / 16 / 32 / 64 agents on 16k, total tok/s | 214 / 344 / 499 / 712 | TensorFold 1.3.5: 155 / 161 / 105 / 62 (same box and session) | TensorFold leads one agent (79.4 vs 74.1 tok/s); inferd from 8 agents |
| DGX Spark | 35B, 64 agents on 16k: total tok/s, median first token | 905, 1.2 s | vLLM 0.32: 242, 21 s (another Spark, the day before) | vLLM reads one cold 16k prompt faster (6,937 vs 5,982 tok/s); inferd leads under load |
| 2 x DGX Spark | DeepSeek V4.1 Flash, 16 / 32 / 48 agents on 16k, total tok/s | 132 / 189 / 192 | TensorFold: 118 / 112 / 107 (same pair, same session) | TensorFold leads one user and 8 agents (107 vs 85) with its own drafter; inferd from 16 agents |
| DGX Spark | 27B, 32 agents on 16k, total tok/s (fast) | 472 | vLLM 0.34: 182 (another Spark, 25 November) | vLLM's single run of one agent, 43 tok/s, is above inferd's median of 36; inferd leads with many agents |
| DGX Spark | Inkling 2 Mini, 64 agents on 16k, total tok/s (fast / exact) | 492 / 212 | vLLM nightly: 305 (27 November) | fast leads at every count; exact trails from 8 agents |

</details>

Every table, the methodology and the competitive landscape: [docs/BENCHMARKS.md](docs/BENCHMARKS.md); the interactive
charts: [inferd.incept5.ai/benchmarks.html](https://inferd.incept5.ai/benchmarks.html).

## The agent API

An ordinary OpenAI chat request plus one optional field:

```json
{"model": "qwen4-35b-a3b", "messages": [...],
 "inferd": {"context": "brief-42", "session": "agent-7", "effort": "low", "max_context": 32768, "priority": 1}}
```

- `POST /v1/contexts` saves and pins a context (a system prompt, documents, a whole conversation); any number of agents
  start from it and pay only for their own new tokens.
- `"session"` keeps an agent's latest turn cached, or parked on SSD, so it resumes in 0.2–0.7 s from memory or SSD
  instead of a 15–18 s re-read. `"cache": "drop"` runs one-off work without disturbing anyone's cache.
- `effort`, `max_context` and `priority` are per agent, so a cheap helper and an expensive planner share one server.
- `"thinking_budget": 32768` (or `"32k"`, or `"-16k"` to stop thinking 16k tokens before the request's end) caps a
  thinking reply's reasoning: at the cut the model is told to answer and goes on in the same sequence. Off unless set;
  details and the measured effect per model: [docs/API-COMPAT.md](docs/API-COMPAT.md#thinking-budget).
- `GET /v1/cache` shows what is cached, pinned, parked and free; every reply reports `cached_tokens`, so a framework can
  check its caching strategy instead of guessing.

Shared starts and quick resumes, on a 32 GB Mac mini M6 with Qwen3.8-27B, release 0.5.0: 8 agents forked from one
63.5k-token conversation see their first word in 4.7–8.1 s, instead of 259 s each reading it cold; together they hold
66.6k tokens of cache instead of 508k (shared, not copied); and the idle main thread's next turn, after the 8 agents had
worked, starts in 0.3–2.5 s from its cache.

Details: [docs/CONTEXTS.md](docs/CONTEXTS.md). Shipped vs experimental: [docs/FEATURES.md](docs/FEATURES.md).

## What it does not do

M1 and M2 Macs are untested. The macOS 26 build is a beta. Qwen3.8-Flash-Next does not fit on a Mac mini. inferd is
built for many agents at once, not for the fastest single stream. More: [docs/LIMITS.md](docs/LIMITS.md).

## Building from source

Supported on macOS 27; on macOS 26 a source build is the only way to run inferd, and it is a beta that no 0.5.x
release is tested on ([why](SUPPORT.md#platforms)). It needs **Xcode** (not just the Command Line Tools) with its Metal
toolchain: the kernels are Metal 4 and must be built on the machine's own macOS. Recent Xcode releases (e.g. 26.6) ship **without the Metal
compiler**: install it once with `xcodebuild -downloadComponent MetalToolchain` (about 690 MB). If the Command Line
Tools are the active developer directory (`xcode-select -p` prints `/Library/Developer/CommandLineTools`), `xcrun`
finds no `metal` and `xcodebuild` refuses to run; `./build.sh` then uses `/Applications/Xcode.app` for the build by
itself and says so. To make that permanent, and for `xcodebuild -downloadComponent`, select Xcode once:
`sudo xcode-select -s /Applications/Xcode.app/Contents/Developer` (or prefix a single command with
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`).

```bash
git clone https://github.com/Incept5-AI/inferd && cd inferd/backends/metal
./build.sh                                              # kernels + inferd + tools
./install.sh --model 27b && ./run.sh start --model 27b  # then steps 3-4 above
```

`backends/metal/tools/package.sh <version>` turns a build into the release tarball. M5-class and newer GPUs (with neural
accelerators) are the main target; the M3/M4 family runs on its own kernel path and is lightly tested (the
drafter pays there too since 9dd55ad; `--draft none` gives a faster first token at 16+ agents); M1/M2 are untested. The positional form still works
(`MODEL=… DRAFT=… ./run.sh 8300 32 1024 0 32 65536`: port, max agents, step tokens, KV GiB with 0 = auto, snapshots,
max context). From a checkout, `examples/run_all.sh my-mac` (with the server up) runs the self-tests into
`examples/results/my-mac/` and prints a PASS/FAIL table (the name defaults to the Mac's short host name); they check that
inferd works on your machine and are not benchmarks. Per-machine settings: [docs/MACHINES.md](docs/MACHINES.md).

## Documentation

| Document | What is in it |
|---|---|
| [docs/MODELS.md](docs/MODELS.md) | Supported models and checkpoints, Mac and DGX Spark |
| [docs/PRESETS.md](docs/PRESETS.md) | `exact` and `fast`: what each one promises |
| [docs/SERVING.md](docs/SERVING.md) | The multi-agent features: batching, admission, prefix cache, SSD tier, drafting |
| [docs/LOADING.md](docs/LOADING.md) | MLX, Hugging Face and GGUF checkpoints, `--quant`, `run.sh plan` |
| [docs/MEDIA.md](docs/MEDIA.md) | Image input |
| [docs/RUN.md](docs/RUN.md) | `run.sh` on the Mac |
| [docs/SPARK.md](docs/SPARK.md) | The DGX Spark engine: install, run, two-box setups, presets |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | This release's measurements and the competitive landscape |
| [docs/LIMITS.md](docs/LIMITS.md) | Known limits |
| [docs/RESULTS.md](docs/RESULTS.md) | Methodology, charts, caveats and raw-data links behind the measurements |
| [docs/MACHINES.md](docs/MACHINES.md) | Mac Studio, Mac minis and MacBook Pro: what differs, what pays where, recommended settings |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the engine works: kernels, attention, KV, scheduler, prefix cache, SSD tier, speculative decoding, every env knob |
| [docs/CONTEXTS.md](docs/CONTEXTS.md) | The agent-contexts API |
| [docs/API-COMPAT.md](docs/API-COMPAT.md) | vLLM / OpenAI API compatibility: every endpoint and request field, and what inferd does with it |
| [docs/FEATURES.md](docs/FEATURES.md) | What is shipped, what is opt-in, what is experimental |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Everything we tried, kept or rejected, with numbers; what is ours and what is borrowed |
| [docs/TESTING.md](docs/TESTING.md) | Correctness checks, smoke vs milestone benchmarks, how to report a result |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What could still be improved, prioritised, with evidence |
| [examples/](examples/) | Thirteen small demos and self-tests: quickstart, per-agent budgets, tools, strict JSON, OCR agents, agent contexts, agent hand-off, an agent team under memory pressure, fleets |
| [bench/](bench/) | The measurement harnesses (`quick64.py` and the rest) |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, build, workflow, conventions, gotchas, where you can help |
| [SECURITY.md](SECURITY.md) | The trust model (local, trusted use), prompt injection in agent and tool use, and how to report a vulnerability |

## Project policies

- [CHANGELOG.md](CHANGELOG.md): every release, with breaking changes called out (semantic versioning)
- [SECURITY.md](SECURITY.md): supported versions, how to report a vulnerability, the trust model, prompt injection
- [PRIVACY.md](PRIVACY.md): no telemetry; what is stored where, and how to delete it
- [SUPPORT.md](SUPPORT.md): which versions get fixes, macOS 26 status, deprecations, rate limits and overload, safe retries
- [docs/openapi.yaml](docs/openapi.yaml): the HTTP API as OpenAPI 3.1
- [docs/MODEL-REVISIONS.md](docs/MODEL-REVISIONS.md): the Hugging Face revision behind each named model

## Repository layout

```
backends/metal/  the Mac engine: src/ (C++ headers; src/core/ is the platform-neutral part), kernels/ (Metal),
                 tools/ (server, tests), frontend/ (OpenAI API, vision, audio), gate/ (correctness gates),
                 third_party/ (vendored MLX kernels, MIT; oMLX, Apache-2.0), micro/ (early microbenchmarks)
backends/cuda/   the DGX Spark engine: engine/src (CUDA), engine/frontend, run scripts, fetch_deps.sh, package.sh
bench/       client harnesses (studio/conc.py, studio/speed.py, wall.py, agents.py, agents_scenarios.py)
(results/)   raw results behind docs/RESULTS.md: in the history up to v0.7.2 (git archive v0.7.2 results | tar x)
examples/    small demos and self-tests, one folder each (see examples/README.md)
docs/        the documentation above; docs/img/ charts, regenerated by docs/make_charts.py
```

## Acknowledgements

inferd stands on the shoulders of these projects. Much of what it does well, they did first, and several of them are
better than inferd at important things.

- **[MLX](https://github.com/ml-explore/mlx)** (Apple's ml-explore team). inferd vendors MLX's quantized matrix-multiply,
  GEMM and flash-attention Metal kernels (MIT; see [NOTICE](NOTICE) and `backends/metal/third_party/mlx`). Without them there
  would be no engine to speak of.
- **[mlx-lm](https://github.com/ml-explore/mlx-lm)**: the reference every logit in inferd is checked against, and still
  the quickest way to try a new model on a Mac.
- **[mlx-vlm](https://github.com/Blaizzy/mlx-vlm)** (Prince Canuma): inferd's vision path runs its vision towers; it
  makes images on Apple Silicon simple.
- **[Qwen](https://huggingface.co/Qwen)**: open weights good enough to build on, including the hybrid Gated DeltaNet
  design this engine targets.
- **[DFlash](https://github.com/z-lab/dflash)** (z-lab) and the **[incoai DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)**
  drafter: the block-diffusion drafting that makes speculative decoding on the 27B worth doing.
- Ash's **[TensorFold](https://github.com/ashhart/TensorFold)**: the fastest single stream on a Mac, superb prefill, and arrival-order scheduling that wins when a
  handful of agents start together. The mlx.fast competition around it moved everyone's kernels forward, ours included.
- **[Splash](https://github.com/incoai/splash)**: the engine that showed what a Mac can do for agents (a Neural Engine split, int8 KV, parked state on
  SSD, shared prefill). Faster than inferd for one agent on short contexts, with excellent prefill on smaller chips.
- **[oMLX](https://github.com/jundot/omlx)** and **[mlx-serve](https://github.com/ddalcu/mlx-serve)**: polished, quick-to-start Mac servers that are hard to beat for one user.
- Mia's **MiaAI Labs** ([GitHub](https://github.com/MiaAI-Lab), [Hugging Face](https://huggingface.co/Mia-AiLab)):
  their public benchmark recipes shaped our "N agents start at once" test.
- **[vLLM](https://github.com/vllm-project/vllm)**: paged KV, continuous batching and prefix caching, the serving design
  inferd reimplements for hybrid models.
- **[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)** and **[NCCL](https://github.com/NVIDIA/nccl)** (BSD-3): the
  Spark engine's tensor-core templates and its two-box communication.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)**: the GGUF format and block layouts inferd reads.
- **[exllamav3](https://github.com/turboderp-org/exllamav3)**: the EXL3 format the Spark DeepSeek path reads (an
  independent implementation, see NOTICE).
- **[Thinking Machines](https://huggingface.co/thinkingmachines)** (Inkling 2),
  **[DeepSeek](https://huggingface.co/deepseek-ai)**, **[Google](https://huggingface.co/google)** (Gemma),
  **[Zhipu](https://huggingface.co/zai-org)** (GLM), **[NVIDIA](https://huggingface.co/nvidia)** and
  **[unsloth](https://huggingface.co/unsloth)** (the NVFP4 checkpoints): the open weights this release serves.
- **[Hugging Face](https://huggingface.co)**: the hub every model and drafter here is downloaded from, and the tokenizers.

## Licence

[Apache License 2.0](LICENSE); third-party attributions in [NOTICE](NOTICE). Measured and maintained by
[Incept5](https://github.com/Incept5-AI).
