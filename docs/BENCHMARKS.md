# Benchmarks

<!-- RELEASE: structure follows results/landscape-2026-11-29 (landscape.json, its proposed page structure); fill the
     TBD cells from the release bench on the frozen head. Rules: every headline number is same box, same harness, same
     weights, every answer checked, mean of >= 3 runs, both presets where they exist; competitor rows only in
     <details> fold-outs, each with its source class. -->

## How we measure

- **Harness:** N agents each prime their own context (16k unless stated), then every agent takes a turn at once, for
  three rounds; every answer is checked, and the score is the mean of the rounds in total generated tokens per second.
  Round 1 is lower than later rounds (nothing cached yet to draft from). Single-user rows: one stream, cold and warm.
- **Fairness:** the same weights (or the closest each engine can load, named per row), the same machine, the same
  harness, one fresh server per run, variants interleaved, wall power where measured.
- **Presets:** `exact` and `fast` are reported separately ([PRESETS.md](PRESETS.md)).
- Harness code: [bench/](../bench/). <!-- RELEASE: link the release bench's raw files if published. -->

## Mac

### Mac mini M6 (32 GB)

| Model | Workload | exact | fast |
|---|---|---:|---:|
| Inkling 2 Mini | 2 x 64k / 4 x 32k / 6 x 16k agents | TBD | TBD |
| Inkling 2 Mini | 8 x 4k agents | TBD | TBD |
| Inkling 2 Mini | 1 user, decode tok/s | TBD | TBD |
| Qwen3.8-27B | 16 x 16k (8 decoding + 8 queued) / 8 x 8k / 4 x 16k | TBD | TBD |
| Qwen3.8-27B | 1 user | TBD | TBD |

<details><summary>Other engines on the same Mac mini</summary>

| Engine (version) | Model | Workload | tok/s | Source class |
|---|---|---|---:|---|
| TBD | | | | same box & harness |

</details>

### Mac mini M5 Pro (64 GB)

| Model | Workload | exact | fast |
|---|---|---:|---:|
| Inkling 2 Mini | 10 x 64k / 19 x 32k / 32 x 16k | TBD | TBD |
| Inkling 2 Mini | 8 / 12 x 4k, 1 user | TBD | TBD |
| Qwen3.8-27B | 8 / 16 x 16k | TBD | TBD |
| Qwen3.6-35B-A3B | TBD | TBD | TBD |

<details><summary>Other engines on the same Mac mini</summary>

| Engine (version) | Model | Workload | tok/s | Source class |
|---|---|---|---:|---|
| TBD | | | | |

</details>

### Mac Studio M5 Ultra

| Model | Workload | exact | fast |
|---|---|---:|---:|
| Qwen3.8-Flash-Next | 64 x 16k / 160 x 16k agents | TBD | TBD |
| Qwen3.8-Flash-Next | 1 user | TBD | TBD |

<details><summary>Other engines on the same Mac Studio</summary>

| Engine (version) | Model | Workload | tok/s | Source class |
|---|---|---|---:|---|
| TBD | | | | |

</details>

## DGX Spark

| Model | Boxes | Workload (agents x context) | exact | fast |
|---|---|---|---:|---:|
| Qwen3.8-Flash-Next | 1 | 1-64 x 16k curve | TBD | TBD |
| DeepSeek V4.1 Flash | 2 | TBD | TBD | n/a (exact only) |
| Qwen3.6-35B-A3B | 1 | TBD | TBD | TBD |
| Qwen3.8-27B | 1 | TBD | TBD | TBD |
| Inkling 2 Mini | 1 | TBD | TBD | TBD |

<details><summary>Other engines on the same Spark</summary>

| Engine (version) | Model | Workload | tok/s | Source class |
|---|---|---|---:|---|
| vLLM (TBD) | | | | same box & harness |

</details>

## Competitive landscape (appendix)

<details><summary>Every competitor figure we have measured or seen quoted, by source class</summary>

Source classes: **same box & harness** (we ran it, as above); **ours, other session** (we ran it, different session or
build: indicative); **competitor-published** (their own figures, their own harness: not directly comparable).

<!-- RELEASE: generated from results/landscape-2026-11-29/landscape.json. -->

</details>

## Quality

<!-- RELEASE: optional. If included: the fidelity rows (KL vs the reference per preset) rather than benchmark scores;
     HLE-lite gaps under ~4 points are noise (it did not repeat under concurrency). -->
