# inferd

**A native inference engine for Apple Silicon and NVIDIA DGX Spark, built for many AI agents at once.** C++,
Objective-C++ and Metal on the Mac, C++ and CUDA on the Spark, written from scratch in October–November 2026, with no
MLX or PyTorch runtime in the token path. One model, many concurrent
agents with long contexts: continuous batching, speculative decoding for every agent, an 8-bit paged KV cache, a
prefix cache that hands one agent's context to the next, an SSD tier for contexts that do not fit in memory, and an
API that lets the agent framework decide what the cache keeps.

inferd is young, experimental software. It leads where agents pile up on one Mac; other engines are still faster for a
single stream, and it was built on the shoulders of the projects listed under [Acknowledgements](#acknowledgements).
Models: **Qwen3.8-27B**, **Qwen3.8-Flash-Next**, **Inkling 2 Mini**, **Qwen3.6-35B-A3B**, and on two Sparks
**DeepSeek V4.1 Flash**; the full list per platform is in [docs/MODELS.md](docs/MODELS.md).

**Website: [inferd.incept5.ai](https://inferd.incept5.ai)**: what it is in plain language, the measurements as charts,
and getting started.

<p align="center"><img src="docs/img/overview-fleet.svg" alt="Total tok/s with 1-128 agents on 16k contexts on one Mac Studio: Qwen3.8-Flash-Next and Qwen3.8-27B" width="720"></p>

## What's new in 0.5.0

- **NVIDIA DGX Spark support**: a CUDA engine for the GB10 with the same OpenAI API, prebuilt downloads, Qwen3.8-27B,
  Flash-Next (one or two Sparks), Inkling 2 Mini, Qwen3.6-35B-A3B, DeepSeek V4.1 Flash on two Sparks, and Qwen3
  embeddings. [docs/SPARK.md](docs/SPARK.md)
- **New models on the Mac**: Inkling 2 Mini (with its DSpark drafter, from a 32 GB Mac mini), Qwen3.6-35B-A3B, and on
  a Mac Studio DeepSeek V4.1 Flash, GLM-5.3, GLM-5.3-Flash and Hy4-flash; also Gemma-4 and Muse Glimmer. [docs/MODELS.md](docs/MODELS.md)
- **Two presets**: `exact` (the default: the checkpoint's own numerics) and `fast`
  (8-bit KV and other measured approximations for more agents per GB). [docs/PRESETS.md](docs/PRESETS.md)
- **Load what you have**: Hugging Face bf16 and llama.cpp GGUF checkpoints load natively, `--quant a8|a4` quantises at
  load with MLX's exact rule, and `run.sh plan` tells you before you start what fits and how long it takes.
  [docs/LOADING.md](docs/LOADING.md)
- The Qwen-family models share one scheduler with the multi-agent features (continuous batching, prefix cache with
  state snapshots, forked agents sharing one context's cache, SSD tier, saved contexts); Inkling 2 Mini, DeepSeek V4.1,
  GLM-5.3-Flash and Hy4-flash run on their own servers with a subset (see [docs/LIMITS.md](docs/LIMITS.md)).
  [docs/SERVING.md](docs/SERVING.md)

## Getting started

**On a DGX Spark:** see [docs/SPARK.md](docs/SPARK.md). **On a Mac:**

Up and running in four steps (click a step to open it). You need a Mac with Apple Silicon on macOS 27 or 26, and Python 3.12; Qwen3.8-27B with
its drafter runs from 32 GB. The same steps, with a client example in 14 languages, are on
**[inferd.incept5.ai](https://inferd.incept5.ai/#start)**.

<details><summary><b>1. Download and check</b>: the macOS 27 file from the v0.5.0 release</summary>

Download [inferd-0.5.0-macos27-arm64.tar.gz](https://github.com/Incept5-AI/inferd/releases/download/v0.5.0/inferd-0.5.0-macos27-arm64.tar.gz)
and its [.sha256](https://github.com/Incept5-AI/inferd/releases/download/v0.5.0/inferd-0.5.0-macos27-arm64.tar.gz.sha256)
from the [v0.5.0 release](https://github.com/Incept5-AI/inferd/releases/tag/v0.5.0). No Xcode needed. (DGX Spark: the
`inferd-0.5.0-spark-cuda13-arm64.tar.gz` file from the same release, see [docs/SPARK.md](docs/SPARK.md).)

```bash
cd ~/Downloads && shasum -a 256 -c inferd-0.5.0-macos27-arm64.tar.gz.sha256   # prints OK
tar xzf inferd-0.5.0-macos27-arm64.tar.gz && cd inferd-0.5.0
```

0.5.0 ships a prebuilt for **macOS 27 only**. On **macOS 26**, build it yourself on that Mac (below): a build made for
one macOS major refuses to start on the other, and a macOS 26 Metal target computes wrong logits on macOS 27. During the
gate macOS may show a Python crash report: `test_image_decode` aborts a helper process on purpose, and it is not a
failure. To build it yourself, then carry on from step 2 in `engine/`. That needs Xcode, not just the Command Line
Tools, with its Metal toolchain (once: `xcodebuild -downloadComponent MetalToolchain`); `./build.sh` uses
`/Applications/Xcode.app` by itself when the Command Line Tools are the active developer directory (see
[Building from source](#building-from-source)):

```bash
git clone https://github.com/Incept5-AI/inferd && cd inferd && git checkout v0.5.0 && cd engine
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

- **Loads as it is:** any MLX folder of a supported model (4- to 8-bit or bf16), e.g. LM Studio's
  `~/.lmstudio/models/<org>/<name>` or a Hugging Face cache snapshot
  `~/.cache/huggingface/hub/models--<org>--<name>/snapshots/<rev>`. The engine is picked from the checkpoint.
- **Hugging Face bf16 releases** of Qwen3.5 / 3.6 / 3.8 load directly; `--quant a8|a4` makes them 8- or 4-bit while
  loading (lossy). A load over about 30 s writes a conversion cache (`.inferd-cache`, beside the model folder).
- **GGUF on a Mac:** `run.sh plan` reads a `.gguf`, but 0.5.0 cannot serve one through `run.sh start` yet: the front end
  needs a folder with the tokenizer. On the DGX Spark a GGUF loads through `WEIGHTS=` (preview, [docs/SPARK.md](docs/SPARK.md)).
  Ollama keeps its GGUFs as unnamed blobs, which inferd does not pick up.

**No model yet?** One command downloads Qwen3.8-27B with its draft model into `~/models` (about 17 GB):

```bash
./install.sh --model 27b
```

</details>

<details><summary><b>3. Start it</b>: <code>./run.sh start --model &lt;folder or name&gt;</code></summary>

The engine and its OpenAI-compatible server start on port 8300, sized for your Mac's memory. A model given by folder
runs without a draft model unless you add `--draft <folder>`; the names `27b`, `27b-8bit` and `flash-next` bring theirs.

```bash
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
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Hello"}]}'
```

```python
from openai import OpenAI                        # pip install openai
client = OpenAI(base_url="http://localhost:8300/v1", api_key="unused")
reply = client.chat.completions.create(
    model="qwen3.8-27b",
    messages=[{"role": "user", "content": "Hello"}])
print(reply.choices[0].message.content)
```

</details>

<details><summary><b>More on these steps</b>: other models, options, checks, macOS versions</summary>

- `./run.sh status` and `./run.sh stop` manage the server; `./run.sh --help` lists everything. `--dry-run` prints the
  command lines it resolves; `--agents`, `--context`, `--kv`, `--snapshots` and `--port` override the sizing
  ([docs/MACHINES.md](docs/MACHINES.md)); `--agents N` also sets snapshots, unless `--snapshots` is given: N on a
  32 GB Mac, where every spare slot is KV the agents need (M6, 4 agents x 16k: 95 vs 72 tok/s; 8 x 8k: 120 vs 97),
  and 2N above, where a free slot at each turn keeps speculation up (M5 Pro, 8 x 16k: 169 vs 144 at N). Below 256 GB it also turns on the SSD tier, in
  `~/Library/Caches/inferd/spill-<port>` (up to 64–96 GiB; `--spill off` to disable). The tier **stays on disk after
  `./run.sh stop`**, on purpose: agents' contexts come back from it after a restart. `./run.sh clean [port]` deletes it
  (only that port's tier, and only while no server runs there).
- Other models: `--model 27b-8bit` (64 GB and up), `--model flash-next` (Mac Studio, 256 GB), or
  `--model <checkpoint dir>` with `--draft <drafter dir>`. `install.sh --model 27b` downloads
  `mlx-community/Qwen3.8-27B-4bit` and `incoai/Qwen3.8-27B-DFlash2`.
- **Models you already have.** `install.sh --model` and `run.sh start --model` look for each repo, in order, in
  `~/models` (`INFERD_MODELS`), the Hugging Face cache (`HF_HUB_CACHE`, else `HF_HOME/hub`, else
  `~/.cache/huggingface/hub`: the snapshot `refs/main` points to, else the newest complete one) and LM Studio
  (`LMSTUDIO_MODELS`, else `~/.lmstudio/models`, then `~/.cache/lm-studio/models`), and use the first complete copy
  where it is: no copy, no download. Complete means `config.json` plus every shard the index lists, non-empty. Same
  weights only: the exact repo id is preferred, and the known equivalent builds in `tools/models.zsh` are used too, with
  a note (for `27b`: `lmstudio-community/` and `Qwen/Qwen3.8-27B-MLX-4bit`; for the
  drafter: `z-lab/Qwen3.8-27B-DFlash2`, byte-identical); `--exact` (on both scripts) takes only the exact repo ids, as the
  benchmarks do. Every candidate's `config.json` must match the
  architecture, size, bits and group size, so an 8-bit build never stands in for `27b`. Both scripts say which copy
  they chose and why, and what they skipped; `./install.sh --list` (or `./run.sh models`) shows what each name finds,
  and `./install.sh --download` downloads into `~/models` anyway.
- The vLLM-style API (completions, logprobs, guided output, `/metrics`, …): [docs/API-COMPAT.md](docs/API-COMPAT.md).
- Optional check of the build on your Mac, a few minutes with no other model running:
  `PY=~/.venvs/inferd/bin/python tools/release_gate.sh ~/models/Qwen3.8-27B-4bit ~/models/Qwen3.8-27B-DFlash2`.
- **macOS versions.** The macOS 27 file is tested on Mac Studio M5 Ultra, Mac mini M6, M5 Pro and M4 Pro, and MacBook Pro
  M5 Max, M4 Max and M3 Max; it refuses to start on macOS 26 (`install.sh` and `run.sh` check). The macOS 26 file was
  built on macOS 26 itself. On macOS 26 both it and a source build passed the full release gate on one Mac so far (an
  external tester's 128 GB Mac on macOS 26.6, 5 Nov 2026: host, front-end and sampler tests, logits vs mlx_lm at
  chunks 1/24/256/1,536, speculative = plain; [docs/MACHINES.md](docs/MACHINES.md)). Never run a build made for macOS 26
  on macOS 27: its kernels compute wrong logits there at prefill chunks of 256+ rows.
- Release 0.2.0's files hold only `build/`: unpack one into `engine/` of a `v0.2.0` checkout instead.

</details>

## Benchmarks

Release build, same harness, every answer checked, 29 Nov (several rows are means of 2-3 runs; see the page for each).
Competitor comparisons, both where inferd leads and where it trails, are on the benchmarks page.

| Machine | Model | Agents x context | exact tok/s | fast tok/s |
|---|---|---|---:|---:|
| Mac Studio M5 Ultra 256 GB | Qwen3.8-Flash-Next | 160 x 16k | does not fit (bf16 KV) | 1,750 (legacy preset 1,825) |
| Mac Studio M5 Ultra 256 GB | Qwen3.8-Flash-Next | 64 x 16k | 1,508 | 1,560 |
| Mac Studio M5 Ultra 256 GB | Qwen3.8-Flash-Next | 32 x 16k | – | 1,319 |
| Mac mini M5 Pro 64 GB | Inkling 2 Mini | 32 x 16k | 146.6 | – |
| Mac mini M6 32 GB | Inkling 2 Mini | 6 x 16k (or 2 x 64k) | 45.8 (20.4) | – |
| Mac mini M6 32 GB | Qwen3.8-27B | 16 x 16k (8 decoding + 8 held) | 108.1 | 128.2 |
| DGX Spark | Qwen3.8-Flash-Next | 64 x 16k | does not fit | 712 |
| DGX Spark | Qwen3.6-35B-A3B | 64 x 16k | 646 | 905 |
| DGX Spark x 2 | DeepSeek V4.1 Flash | 48 x 16k | 192.4 (one preset) | – |

Every table, the methodology and the competitive landscape: [docs/BENCHMARKS.md](docs/BENCHMARKS.md). Earlier releases'
measurements: [docs/RESULTS.md](docs/RESULTS.md).

## Building from source

Works on macOS 26 and 27, and needs **Xcode** (not just the Command Line Tools) with its Metal toolchain: the kernels
are Metal 4 and must be built on the machine's own macOS. Recent Xcode releases (e.g. 26.6) ship **without the Metal
compiler**: install it once with `xcodebuild -downloadComponent MetalToolchain` (about 690 MB). If the Command Line
Tools are the active developer directory (`xcode-select -p` prints `/Library/Developer/CommandLineTools`), `xcrun`
finds no `metal` and `xcodebuild` refuses to run; `./build.sh` then uses `/Applications/Xcode.app` for the build by
itself and says so. To make that permanent, and for `xcodebuild -downloadComponent`, select Xcode once:
`sudo xcode-select -s /Applications/Xcode.app/Contents/Developer` (or prefix a single command with
`DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer`).

```bash
git clone https://github.com/Incept5-AI/inferd && cd inferd/engine
./build.sh                                              # kernels + inferd + tools
./install.sh --model 27b && ./run.sh start --model 27b  # then steps 3-4 above
```

`engine/tools/package.sh <version>` turns a build into the release tarball. M5-class and newer GPUs (with neural
accelerators) are the main target; the M3/M4 family runs on its own kernel path and is lightly tested (the
drafter pays there too since 9dd55ad; `--draft none` gives a faster first token at 16+ agents); M1/M2 are untested. The positional form still works
(`MODEL=… DRAFT=… ./run.sh 8300 32 1024 0 32 65536`: port, max agents, step tokens, KV GiB with 0 = auto, snapshots,
max context). From a checkout, `examples/run_all.sh my-mac` (with the server up) runs the self-tests into
`examples/results/my-mac/` and prints a PASS/FAIL table (the name defaults to the Mac's short host name) (they check that
inferd works on your machine; they are not benchmarks). Per-machine settings: [docs/MACHINES.md](docs/MACHINES.md).

## The agent API

An ordinary OpenAI chat request plus one optional field:

```json
{"model": "qwen3.8-27b", "messages": [...],
 "inferd": {"context": "brief-42", "session": "agent-7", "effort": "low", "max_context": 32768, "priority": 1}}
```

- `POST /v1/contexts` saves and pins a context (a system prompt, documents, a whole conversation); any number of agents
  start from it and pay only for their own new tokens.
- `"session"` keeps an agent's latest turn cached, or parked on SSD, so it resumes in 0.2–0.7 s instead of a 15–18 s
  re-read. `"cache": "drop"` runs one-off work without disturbing anyone's cache.
- `effort`, `max_context` and `priority` are per agent, so a cheap helper and an expensive planner share one server.
- `GET /v1/cache` shows what is cached, pinned, parked and free; every reply reports `cached_tokens`.

Details: [docs/CONTEXTS.md](docs/CONTEXTS.md). Shipped vs experimental: [docs/FEATURES.md](docs/FEATURES.md).

## Documentation

| Document | What is in it |
|---|---|
| [OVERVIEW.md](OVERVIEW.md) | The short story with charts: why agents need a different engine, what is new, where others are better |
| [docs/MODELS.md](docs/MODELS.md) | Supported models and checkpoints, Mac and DGX Spark |
| [docs/PRESETS.md](docs/PRESETS.md) | `exact` and `fast`: what each one promises |
| [docs/SERVING.md](docs/SERVING.md) | The multi-agent features: batching, admission, prefix cache, SSD tier, drafting |
| [docs/LOADING.md](docs/LOADING.md) | MLX, Hugging Face and GGUF checkpoints, `--quant`, `run.sh plan` |
| [docs/MEDIA.md](docs/MEDIA.md) | Image input |
| [docs/RUN.md](docs/RUN.md) | `run.sh` on the Mac |
| [docs/SPARK.md](docs/SPARK.md) | The DGX Spark engine: install, run, two-box setups, presets |
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | This release's measurements and the competitive landscape |
| [docs/LIMITS.md](docs/LIMITS.md) | Known limits |
| [docs/RESULTS.md](docs/RESULTS.md) | Earlier releases' benchmarks, methodology, charts, caveats, raw-data links |
| [docs/MACHINES.md](docs/MACHINES.md) | Mac Studio, Mac minis and MacBook Pro: what differs, what pays where, recommended settings |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | How the engine works: kernels, attention, KV, scheduler, prefix cache, SSD tier, speculative decoding, every env knob |
| [docs/CONTEXTS.md](docs/CONTEXTS.md) | The agent-contexts API |
| [docs/API-COMPAT.md](docs/API-COMPAT.md) | vLLM / OpenAI API compatibility: every endpoint and request field, and what inferd does with it |
| [docs/FEATURES.md](docs/FEATURES.md) | What is shipped, what is opt-in, what is experimental |
| [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md) | Everything we tried, kept or rejected, with numbers; what is ours and what is borrowed |
| [docs/TESTING.md](docs/TESTING.md) | Correctness checks, smoke vs milestone benchmarks, how to report a result |
| [docs/ROADMAP.md](docs/ROADMAP.md) | What could still be improved, prioritised, with evidence |
| [examples/](examples/) | Thirteen small demos and self-tests: quickstart, per-agent budgets, tools, strict JSON, OCR agents, agent contexts, agent hand-off, an agent team under memory pressure, fleets |
| [bench/](bench/) | The measurement harnesses behind docs/RESULTS.md |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Setup, build, workflow, conventions, gotchas, where you can help |
| [SECURITY.md](SECURITY.md) | The trust model (local, trusted use) and how to report a vulnerability |

## Repository layout

```
engine/      the Mac engine: src/ (C++ headers), kernels/ (Metal), tools/ (server, tests), frontend/ (OpenAI API,
             vision, audio), gate/ (correctness gates), third_party/ (vendored MLX kernels, MIT; oMLX, Apache-2.0)
spark/       the DGX Spark engine: engine/src (CUDA), engine/frontend, run scripts, fetch_deps.sh, package.sh
bench/       client harnesses (studio/conc.py, studio/speed.py, wall.py, agents.py, agents_scenarios.py)
results/     raw results (JSON lines, logs) behind every number in docs/RESULTS.md
examples/    small demos and self-tests, one folder each (see examples/README.md)
docs/        the documentation above; docs/img/ charts, regenerated by docs/make_charts.py
micro/       early microbenchmarks (bandwidth, GEMM, MLX baselines)
```

## Acknowledgements

inferd stands on the shoulders of these projects. Much of what it does well, they did first, and several of them are
better than inferd at important things.

- **[MLX](https://github.com/ml-explore/mlx)** (Apple's ml-explore team). inferd vendors MLX's quantized matrix-multiply,
  GEMM and flash-attention Metal kernels (MIT; see [NOTICE](NOTICE) and `engine/third_party/mlx`). Without them there
  would be no engine to speak of.
- **[mlx-lm](https://github.com/ml-explore/mlx-lm)**: the reference every logit in inferd is checked against, and still
  the quickest way to try a new model on a Mac.
- **[mlx-vlm](https://github.com/Blaizzy/mlx-vlm)** (Prince Canuma): inferd's vision path runs its vision towers; it
  makes images on Apple Silicon simple.
- **[Qwen](https://huggingface.co/Qwen)**: open weights good enough to build on, including the hybrid Gated DeltaNet
  design this engine targets.
- **[DFlash](https://github.com/z-lab/dflash)** (z-lab) and the **[incoai DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2)**
  drafter: the block-diffusion drafting that makes speculative decoding on the 27B worth doing.
- **TensorFold**: the fastest single stream on a Mac, superb prefill, and arrival-order scheduling that wins when a
  handful of agents start together. The mlx.fast competition around it moved everyone's kernels forward, ours included.
- **Splash**: the engine that showed what a Mac can do for agents (a Neural Engine split, int8 KV, parked state on
  SSD, shared prefill). Faster than inferd for one agent on short contexts, with excellent prefill on smaller chips.
- **oMLX** and **mlx-serve**: polished, quick-to-start Mac servers that are hard to beat for one user.
- **MiaAI-Lab**: their public benchmark recipes shaped our "N agents start at once" test.
- **[vLLM](https://github.com/vllm-project/vllm)**: paged KV, continuous batching and prefix caching, the serving design
  inferd reimplements for hybrid models.
- **[NVIDIA CUTLASS](https://github.com/NVIDIA/cutlass)** and **[NCCL](https://github.com/NVIDIA/nccl)** (BSD-3): the
  Spark engine's tensor-core templates and its two-box communication.
- **[llama.cpp / ggml](https://github.com/ggml-org/llama.cpp)**: the GGUF format and block layouts inferd reads.
- **[exllamav3](https://github.com/turboderp-org/exllamav3)**: the EXL3 format the Spark DeepSeek path reads (an
  independent implementation, see NOTICE).
- **Thinking Machines** (Inkling 2), **DeepSeek**, **Google** (Gemma), **Zhipu** (GLM), **NVIDIA** and **unsloth**
  (the NVFP4 checkpoints): the open weights this release serves.
- **[Hugging Face](https://huggingface.co)**: the hub every model and drafter here is downloaded from, and the tokenizers.

## Licence

[Apache License 2.0](LICENSE); third-party attributions in [NOTICE](NOTICE). Measured and maintained by
[Incept5](https://github.com/Incept5-AI).
