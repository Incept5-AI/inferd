# inferd on NVIDIA DGX Spark

The Spark engine (`backends/cuda/`) is a CUDA engine for the GB10 (sm_121a) with the same goals and the same OpenAI front end
as the Mac engine: many concurrent agents on one model, continuous batching, prefix cache with recurrent-state
snapshots, drafting verified by the model.

## Requirements

- DGX Spark (GB10), DGX OS, NVIDIA driver 580 or newer, Docker with the NVIDIA container toolkit.
- `docker pull vllm/vllm-openai:v0.32.0`: the front end runs in this image (tokenizer, chat templates, vision encoder).
- Checkpoints in the Hugging Face cache (`~/.cache/huggingface`) or anywhere with `SNAP=/path`.
- To build: CUDA 13.0 and g++ (the host conversion code in `engine/src/formats`). Prebuilt binaries: the `inferd-0.7.5-spark-cuda13-arm64.tar.gz` release download.

## Install

```bash
# prebuilt
sha256sum -c inferd-0.7.5-spark-cuda13-arm64.tar.gz.sha256
tar xzf inferd-0.7.5-spark-cuda13-arm64.tar.gz && cd inferd-0.7.5-spark
# or from source
cd backends/cuda && ./fetch_deps.sh && (cd engine && ./build.sh inferd fn_inferd ink_inferd q36_inferd ds_inferd emb_inferd)
```

To build the binary tarball yourself: `./package.sh VERSION` from `backends/cuda/` after `fetch_deps.sh`. It needs `patchelf`
(found on PATH, in `~/.local/bin` after `pip install --user patchelf`, or installed into a local venv automatically;
no root needed) to point the two-box binaries at the bundled NCCL.

`fetch_deps.sh` fetches CUTLASS (header-only, pinned commit) and NCCL 2.30.7 (from the vLLM image). Only the two-box
binaries (`fn_inferd`, `ds_inferd`) link NCCL.

## Run

```bash
cd engine
./run.sh 8300 1                      # Qwen3.8-27B + DFlash2; port 8300; arg 2: 1 = drafting on, 0 = off
MODEL=fn  MAX_CTX=131072 ./run.sh    # Qwen3.8-Flash-Next (always set MAX_CTX; ~94 GiB of device memory)
MODEL=ink ./run.sh                   # Inkling 2 Mini
MODEL=q36 ./run.sh                   # Qwen3.6-35B-A3B
MODEL=q4  ./run.sh 8300 1            # Qwen4-35B-A3B, Qwen's FP8 release + its MTP head (see below)
MODEL=q4  WEIGHTS=~/models/gguf/Qwen4-35B-A3B-UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf ./run.sh 8300 0   # an Unsloth GGUF
MODEL=q4n ./run.sh 8300 1            # Qwen4-35B-A3B, RadixArk NVFP4 checkpoint + its MTP head (faster, less exact)
MODEL=nc  ./run.sh                   # Mistral NemoChonk-Nano-95B-A7B (0.8.0; below)
MODEL=glimmer ./run.sh 8300 1        # Muse Glimmer 1.5 30B NVFP4 + Meta's DFlash2 assistant (below)
VISION=0 MODEL=fn MAX_CTX=131072 ./run.sh  # images off (on by default when the checkpoint has a vision tower)
./stop.sh
QUANT=q8 ./run_emb.sh Qwen/Qwen3-Embedding-4B 8302 && ./stop_emb.sh   # embeddings (/v1/embeddings); q8 is the tested setting
```

Logs go to `logs/inferd.log` and `logs/serve.log`.

**Mistral NemoChonk-Nano-95B-A7B** (0.8.0): `mistralai/NemoChonk-Nano-95B-A7B-Preview` (Mistral's consolidated format,
63.3 GB; `SNAP=<folder>`, default `~/models/NemoChonk-Nano-95B-A7B-Preview`, else the HF cache) on its own engine
(`build/nc_server`) with the shared front end (`engine/frontend_nc/`, images through the tower in torch). `MAX_SEQS`
(8) and `MAX_CTX` (32768; the DSA indexer runs above 2,048) size it; `./run.sh <port> 1` drafts with the checkpoint's
MTP head at depth 1 when `MAX_SEQS` is 4 or less. The front end's tokenizer view is built once per checkpoint into
`INFERD_CACHE`. Many-position KL against llama.cpp's reference 0.00070 (prefill) / 0.00057 (decode) on a 1,900-token
panel, at the floor between our own two paths (0.00072). `fast` is the same as `exact` here; `NC_KV8=1` and
`NC_IXQ=1|2` shrink the KV cache (opt-ins, KL in docs/KNOBS.md). The licence is the Mistral 5 Ecosystem Open-Weight
License (modified MIT): check it before serving the model to others.

**Muse Glimmer 1.5 30B** (0.8.1 Spark tarball, updated): `MODEL=glimmer ./run.sh 8300 1` serves
`meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`SNAP=<folder>`, else the HF cache) on its own engine (`build/gl_inferd`)
with the shared front end (`profiles/glimmer.py`: channels, tool calls, `reasoning_effort`, thinking off; images through
the vision tower when the checkpoint has it, `VISION=0` turns them off). Arg 2 = 1 drafts with Meta's DFlash2 assistant
(`meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant`, `DRAFT_DIR=<folder>`, else the HF cache; without it, plain decode).
`MAX_SEQS` (16), `MAX_CTX` (131072), `KV_GB` (24) and `SNAPSHOTS` (32) size it. The `exact` engine is NVFP4 weights x
bf16 activations with bf16 KV.
- **Drafting** is lossless at any temperature: sampled requests get coupled Gumbel drafts (the drafter uses the
  target's own sampling noise), and the drafts are verified as a token tree (`GL_TREE`, 31 nodes; the step's verify rows,
  `GL_TREE_BUDGET` 32, are shared out between the running requests). `GL_TREE=0` verifies a chain instead.
- **Decode GEMM:** steps of up to 127 rows run on a GEMM that returns the same bits as the generic NVFP4 kernel, reading a
  tiled copy of the weights. The copy costs about 15.7 GB of device memory, about 40 agents at 16k (measured with the
  vision tower loaded and 8 GiB left free: 156 seats at `MAX_SEQS=156 KV_GB=36` with it, 196 at `MAX_SEQS=196 KV_GB=45`
  without). `GL_TILED=0` drops it (and about 7% of decode speed)
  when memory is short. The longest single context (the model's 1,048,576 tokens, 14 GB of K/V) fits either way.
- `GL_FP4_PREFILL=7` (opt-in, `fast` class) runs prefill GEMMs on FP4 activations, quantised per row, with the attention
  output projection kept exact: about 2.3x faster prefill at 4k and 1.9x at 128k than exact, not the default. It
  replaces `GL_FP4_PREFILL=2` (still accepted): the same speed, with a wider margin in the many-position KL gate.
- **Prefill beside decode:** `PREFILL_BUSY` (2048 for Glimmer, 1024 for the other models) caps the prefill rows a step
  takes while other requests decode. At 2048, sixteen agents' cached follow-up turns start in one step.
- **quick64 at 16 agents prints "all 16 decoding at once: no" with every answer correct.** This is not a regression.
  Glimmer answers quick64's round with one line (4-5 tokens). A drafted reply then finishes in the same engine step that
  gives the other turns their first token, and the client's timestamps put that finish about 1 ms first. Engine-step
  evidence shows every turn admitted at or before the first finish.
- **Known issue:** the front end never takes decode snapshots for Glimmer. Its start-up probe misreads the template, so a
  follow-up turn re-prefills the previous reply instead of resuming after it. Replies are unchanged; only the follow-up's
  time to first token grows with the previous reply's length. The Mac front end has the same probe. A fix is planned
  for the next release.

**Qwen3.8-27B from Qwen's block-FP8 release** (instead of the NVFP4 checkpoint): convert once (~6 min, 27.1 GiB),
which needs both `Qwen/Qwen3.8-27B-FP8` and `unsloth/Qwen3.8-27B-NVFP4` at revision 16b6615 in the HF cache:

```bash
docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/hf -v $PWD/..:/w --entrypoint python3 \
  vllm/vllm-openai:v0.32.0 /w/tools/conv_fp8pc.py /hf/converted/qwen3.8-27b-fp8-pc
SNAP=~/.cache/huggingface/converted/qwen3.8-27b-fp8-pc ./run.sh
```

**Qwen4-35B-A3B** (0.6.0; GGUF, bf16 and images in 0.6.3). Every source is checked against Qwen's bf16 original by
next-token KL over 8,188 positions (exact preset; two bf16 implementations differ by about 0.016 / 96.3% top-1):

| `MODEL` | weights | KL vs bf16 | top-1 | notes |
|---|---|--:|--:|---|
| `q4` | `Qwen/Qwen4-35B-A3B-FP8` (HF cache or `SNAP=<dir>`) | 0.016 | 95.4% | Qwen's own 8-bit release; MTP drafter |
| `q4` | `WEIGHTS=<Unsloth GGUF, first shard>` (e.g. UD-IQ4_XS) | 0.026 | 93.6% | converted once (below); text + images, no drafter |
| `q4` | `WEIGHTS=<Qwen/Qwen4-35B-A3B folder>` (bf16) | 0.016 | 95.1% | converted once (below); MTP drafter |
| `q4n` | `RadixArk/Qwen4-35B-A3B-NVFP4` | 0.041 | 92.7% | NVFP4 W4A4 experts: ~24 GB, the fastest under load |

`MODEL=q4` serves Qwen's FP8 layout (128x128 block FP8 experts, bf16 elsewhere, ~39 GB). `WEIGHTS=` converts another
source into that layout once, into `INFERD_CACHE` (default `~/.cache/inferd`), in a few minutes, and later starts reuse it:
- a llama.cpp `qwen4exp` GGUF (Unsloth's split files: name the first): every tensor dequantised exactly (gguf-py 0.19.0,
  installed into the cache on first use), routed experts re-stored as FP8. Its tokenizer and chat template are the GGUF's
  own. Images need Unsloth's `mmproj-*.gguf` beside the quant folder or one level up (their repo layout), BF16 preferred.
  UD-IQ4_XS measures KL 0.026 here; llama.cpp on the same file 0.025.
- Qwen's bf16 original: experts (and the MTP layer's) to FP8 blocks, n-gram table to FP8, everything else unchanged.

### Qwen's updated MTP head for Qwen4-35B-A3B

On 7 December 2026 Qwen replaced the MTP (draft) head in `Qwen/Qwen4-35B-A3B-FP8` (revision `aeea6b313e3c`) and
`Qwen/Qwen4-35B-A3B` (bf16, revision `e45bb9529f2e`). Only shards 31, 32 and 33 of 33 changed, and in them only the
`mtp.*` tensors; every other tensor is byte-identical (compared tensor by tensor, old revision against new).

- **DGX Spark, `MODEL=q4` (Qwen's FP8 folder):** the engine reads the head from the checkpoint's shards as they are at
  every start, with no conversion and no cache, so downloading the three changed shards is the whole update. `run.sh`
  looks for revision `7e689cc8` in the Hugging Face cache; a newer revision downloaded beside it is used with
  `SNAP=<its snapshot folder>`.
- **`WEIGHTS=` sources:** a conversion made from the older files keeps what it converted; remove its folder under
  `INFERD_CACHE` to convert again from the new files. `MODEL=q4n` reads RadixArk's NVFP4 checkpoint, which carries the
  older head as of this release.
- **Mac:** the head is read from the checkpoint too (Qwen's folders and Unsloth's GGUFs, whose first part was updated
  the same day), but through the conversion cache, which does not look at the weights' contents: a file replaced or
  patched in place is served from the existing cache entry, with the head that entry was converted with (the log says
  "conversion cache hit"; measured with a GGUF). After replacing or patching the GGUF's first part, remove that
  model's entry under `.inferd-cache` beside the model folder, so the next start converts again.

Measured on release 0.7.2, old head against new, 3 runs per figure on a fresh server each:

| Qwen's FP8 on one DGX Spark, `exact`, MTP drafting | old head | new head |
|---|--:|--:|
| one stream, 13 prompts, greedy, tok/s | 56.1 | 62.9 |
| tokens per drafting cycle, same runs | 2.36 | 2.79 |
| agent turns on 4k contexts, 1 / 4 / 16 agents, tok/s | 61.0 / 152.5 / 334.5 | 75.8 / 176.1 / 360.7 |

Plain (undrafted) replies are unchanged. On a Mac mini M5 Pro one stream goes from 90.3 to 106.4 tok/s; on the Mac's
`bench/quick64.py` runs the head makes no measurable difference (their later rounds are carried by context-copy
drafts).

Images are on by default (`VISION=0` turns them off) with Qwen's folders and with a GGUF + mmproj; the vision tower runs in the front end. All read the
tokenizer and chat template from `tokenizer-compat/` (or the GGUF), copied to `data/q4fe` at start. Reasoning efforts follow
the model's template (`xhigh`, `high`, `low`, `off`); the API's `none` / `medium` / `max` map to `off` / `high` / `xhigh`.
Default sampling follows the model card (thinking: T 1.0, top_p 0.95, top_k 20; non-thinking: T 0.7, top_p 0.8, top_k 20,
presence 1.5).

**GB10 unified memory:** CUDA counts the page cache as used memory. After copying or converting large files, the vision tower
(or a model) can fail to allocate with tens of GB "free"; the converters drop their own cache, and
`python3 -c "import os; fd=os.open(PATH, os.O_RDONLY); os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)"` drops a file's.
Since 0.7.5 the front end makes room for the tower itself: before each load it touches enough ordinary memory to turn
page cache into free memory (`VISION_FREE_GIB`, 8 GiB free by default; never more than MemAvailable less 4 GiB), creates its CUDA context at once, and a
load that still fails is retried after 10, 30, 60, 120, 240 s, then every `VISION_RETRY_S` (300), with a log line each
time. `GET /health` reports the tower (`"vision": {"state": "ready" | "loading" | "retrying" | "off" | "unsupported", ...}`,
with the next attempt's time while retrying); an image request meanwhile gets HTTP 503 saying when the next attempt is
(`Retry-After`), and text is unaffected. `run.sh` waits for the tower after the front end answers and prints
`image input: ready` or `image input: NOT READY (...)` (`VISION_WAIT_S`, 120; 0 skips it). The tower itself takes about
1.3 GiB of device memory at rest and 1.9 GiB at the most with 8 concurrent image requests (Qwen4 FP8, measured
8 Dec 2026); the default KV pool leaves ~16 GiB of MemAvailable beside it, so no KV is held back for it.

Fast preset for 64 agents on one Spark (the tested serving line):

```bash
MODEL=q4n Q4_DENSE8=1 LM8=1 HC8=1 STATE=bf16 KV8=1 KV_GB=22 MAX_SEQS=64 SNAPSHOTS=72 MAX_CTX=65536 ./run.sh 8300 1
```

### Two Sparks

- **Flash-Next, expert parallel:** on the second box `EP_ADDR=<first box's fabric IP> ./run_ep1.sh`, then on the first
  `EP=2 EP_RANK=0 EP_ADDR=<first box's fabric IP> MODEL=fn ./run.sh`. Use the same `MAX_SEQS`, `PREFILL_CHUNK`,
  `KV_GB`, `SNAPSHOTS`, `STATE`, `MAX_CTX` on both.
- **DeepSeek V4.1 Flash, tensor parallel (2 boxes required):** weights: an EXL3 pack (tested:
  `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` for the 1214 release; the 1017 pack
  `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` still loads; `SNAP=`; its `tokenizer.json` is the one used),
  plus, from the official release the pack was made from (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, or `-1017` for the
  1017 pack; `DS_RELEASE=`), only `config.json`, `model.safetensors.index.json`, `tokenizer.json` and shards 47-48 (the
  Engram tables, 189 GiB, read from disk). The pack and the release must be the same version: every 1214 weight,
  Engram tables included, differs from 1017. With neither set, `run.sh` and `run_ds1.sh` take the 1214 pair from the
  Hugging Face cache when the 1214 pack is there, else the 1017 pair (`engine/ds_defaults.sh`). The Engram hashing tables (`data/ds_meta.bin`)
  are built automatically on first start (a few seconds, logged). Then on the second
  box `DS_ADDR=<first box's fabric IP> ./run_ds1.sh`, on the first `DS_WORLD=2 DS_RANK=0 DS_ADDR=<same IP> MODEL=ds ./run.sh`.
  Drafting (0.7.2): `run.sh <port> 1` drafts with the checkpoint's own DSpark head (its `mtp.*` blocks, 3.4 GiB on the
  first box); the second box needs `DS_MTP=1` in its environment too. The depth is chosen per request from measured
  acceptance and step time (`DS_MTP_AUTO`, default on; `DS_MTP_AUTO=0 DS_MTP_K=<1-5>` fixes it). Greedy output is the
  same with or without drafts. `DS_SNAP_DIR=<dir>` keeps prompt snapshots (packs, long system prompts) on disk, so they
  survive a restart (`DISK_SNAP_GB` caps it); `engine/tools/ds_memguard.sh` stops the servers on a box whose free
  memory falls below `FLOOR_GIB` (8) instead of letting it hang.
  **Pinned packs (0.8.0):** `SNAP_PIN_MIN=<tokens>` (0, off) keeps GPU snapshots of at least that many tokens (a
  knowledge pack's prefix) until no other snapshot can be evicted, so agents' turns never push an idle pack out to disk.
  A pinned eviction is logged. Size `KV_GB` so the pinned packs plus the agents' contexts fit.
  **Prompt snapshots on disk for Flash-Next and Qwen4-35B-A3B (0.8.0):** `SNAP_DIR=<dir>` gives these models the
  same tier: a snapshot of at least `TIER_MIN` tokens (4096) is written to `<dir>` when it is taken (`TIER_WT=0`: only
  when it is evicted from the GPU), the oldest entries go first above `DISK_SNAP_GB` (200), and a later prompt that
  starts with it is restored from disk instead of prefilled, also after a restart. `HOST_SNAP_GB` keeps a copy in host
  memory as well (off: unified memory). Entries are signed with the checkpoint, the numerics settings and the engine
  binary, so another model, preset or build never restores them (they stay on disk until removed;
  `TIER_ANY_BUILD=1` keeps them across engine upgrades). Not with `EP=2`. Reads and writes stream through one
  pinned buffer of `TIER_BUF_MB` (32), flushed and dropped from the page cache chunk by chunk, so the host memory a
  snapshot needs does not grow with its size. A file that is missing or cannot be read when it is needed is a cache
  miss (logged; the entry is dropped and the prompt prefilled), for DeepSeek on both ranks at once.
  **Clean-up of the disk tiers (0.8.3):** an entry not used for `SNAP_TTL_H` hours (24; 0 = no age limit) is removed
  at start and every `SNAP_SWEEP_S` seconds (300) while the server runs, through the tier's own accounting (DeepSeek:
  rank 0 decides and the other rank follows, as for the size cap). Entries of at least `SNAP_PIN_MIN` tokens are
  pinned and follow `SNAP_PIN_TTL_H` instead (0, the default: never by age; the size cap still applies). A hit
  touches the entry's file, so its mtime is its last use and survives a restart. At start, files the engine cannot
  use (another signature's `.fntier` files; this rank's `.dstier` files that fail the layout check; leftover `.tmp`
  files) are removed once idle for `SNAP_FOREIGN_DAYS` days (7), and the start-up line logs how many were removed
  and how many left alone, with their sizes; `SNAP_FOREIGN_DAYS=0` leaves them all alone as before. Before 0.8.3
  another build's files were never removed (a rollback could still use them); with the default, a rollback within a
  week still finds them.
  **Many agents (0.7.7):** `MAX_SEQS` is how many conversations decode at once, and every conversation needs a snapshot
  slot to resume from, or its next turn re-prefills its whole context. Set `SNAPSHOTS` to at least the number of agents
  plus a few, and size the KV pool for all of their contexts: a page holds 256 positions of every KV-source layer
  (800 KiB, about 3,200 bytes a position, held on both boxes), so an agent at 16-18k tokens takes ~70 pages. `KV_MB`
  sets the pool in MiB (finer than `KV_GB`). Measured on two Sparks with quick64 (16k contexts, 3 rounds, answers
  checked): 16 live + 16 snapshots served 32 agents at 38 tok/s (half of them re-prefilled every turn); 32 + 40 with
  `KV_GB=2` served 32 agents at 257-267 tok/s with the first box at ~5.5 GiB MemAvailable (vision on); 64 + 68 with
  `KV_GB=4` served 64 agents at 316 tok/s, but only with the vision tower off (it costs the first box ~1.8 GiB). The
  first requests after a start take another ~1.5 GiB on each box: judge free memory under load, not at start.

Both two-box modes use NCCL over the QSFP link. Set `NCCL_SOCKET_IFNAME` to the QSFP interface (e.g. `enp1s0f1np1`;
`ip -br link` lists the interfaces, `ibdev2netdev` maps RoCE devices to them). If the box has two fabric ports, also pin
`NCCL_IB_HCA==<RoCE device of the port facing the other box>` (e.g. `==rocep1s0f0`); without it NCCL may pick the
wrong port and time out. Use the same values on both boxes.

## Loading HF and GGUF checkpoints (preview)

**Already have a model?** Each model's own checkpoint (table in [MODELS.md](MODELS.md)) is found in the Hugging Face
cache by default. A GGUF file or a Hugging Face folder you already have loads through `WEIGHTS=` as below; `SNAP` must
still name a folder with that model's tokenizer and chat template (by default the native checkpoint in the cache). A
GGUF is recognised by its `.gguf` name, so Ollama's unnamed blobs are not picked up.

By default every Spark engine reads its own native checkpoint (above). As a **preview** in 0.5.0, the 27B, the 35B and
Inkling can also load other sources, converted at load tensor by tensor (no conversion step beforehand, no copy on disk).
It is opt-in: point `WEIGHTS` at the source (run.sh then sets `CONVERT=1`); without it every loader behaves exactly as
before. `SNAP` stays the directory the front end reads the tokenizer, chat template and vision tower from.

```bash
WEIGHTS=~/models/gguf/Qwen3.8-27B-Q8_0.gguf ./run.sh 8300 0
WEIGHTS=~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/<rev> ./run.sh 8300 1
MODEL=q36 WEIGHTS=~/models/gguf/Qwen3.6-35B-A3B-Q8_0.gguf ./run.sh 8300 0
MODEL=ink WEIGHTS=~/models/gguf/Inkling-2-Mini-IQ4_NL.gguf ./run.sh 8300 0      # experts served as MXFP8; drafting off
```

| Model and source | Served as | Tier | Quality |
|---|---|---|---|
| Qwen3.8-27B, Qwen's block-FP8 release (`Qwen/Qwen3.8-27B-FP8`) | per-channel FP8 linears, byte-identical to `tools/conv_fp8pc.py`'s output | preview (gated) | KL vs Qwen's bf16 release 0.014 / 0.009 (prose / code) |
| Qwen3.8-27B, GGUF Q8_0 / UD-Q4_K_M (`qwen35`) | per-channel FP8 linears (or NVFP4 MLPs with `CONV_MLP=nvfp4`) | preview (gated) | KL vs Qwen's bf16 release: Q8_0 0.011 / 0.007, UD-Q4_K_M 0.022 / 0.012 |
| Qwen3.6-35B-A3B, GGUF (`qwen35moe`, Q8_0) or Qwen's block-FP8 directory | FP8 experts | experimental | measured only against a reference built from the NVFP4 weights |
| Inkling 2 Mini, GGUF (`inkling2_loop`, IQ4_NL) | MXFP8 experts, bf16 dense; DSpark drafter not loaded | experimental | KL vs a reference on the native weights about 2x the native checkpoint's (5.5e-3 / 7.0e-3), NLL within ~0.03 |

For comparison, the native NVFP4 27B scores KL 0.043 / 0.023 on the same panel (2 x 3,000 tokens, an MLX bf16 reference
of Qwen's release; bf16 NLL 1.944 / 0.848). GGUF weights are double-quantised: the GGUF's own quantisation, then the
engine's FP8 rounding. GGUF types read: F32, F16, BF16, Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S; others
are refused by name. A GGUF's MTP block is not served. Not covered yet: Flash-Next and DeepSeek GGUFs.

- **Start-up:** the conversion runs on the CPU (`CONV_THREADS`, default min(16, cores)) as each tensor is loaded and adds
  about 25-30 s for the 27B (35B Q8_0 ~34 s, its FP8 directory ~70 s); buffers are bounded (`CONV_CACHE_MB`, 4096).
- **8-bit KV (`KV8=1`, the fast preset)** needs calibrated `k_scale` / `v_scale`, which HF and GGUF releases do not carry:
  point `KV_SCALES` at a checkpoint that has them (e.g. the NVFP4 snapshot), or calibrate once with
  `./build/check calib <weights> <tokens.txt> kv.safetensors` (35B: `./build/q36_check calib`) and pass
  `KV_SCALES=kv.safetensors`. Without either, `KV8=1` is refused. bf16 KV (`KV8=0`, exact) needs nothing.
- **`CONV_MLP=nvfp4`** (smaller, faster NVFP4 MLPs; a second 4-bit rounding) needs the activation scales from an NVFP4
  checkpoint of the same model through `KV_SCALES`.
- Host-only check tool: `./build.sh fp8pc_check`, then `build/fp8pc_check compare <src> <ref>` (bytes) or `close`
  (per-tensor relative error).


## Presets

| | exact | fast |
|---|---|---|
| all models | `EXACT=1 KV8=0 STATE=fp32`: bf16 activations, bf16 KV, fp32 recurrent state | |
| Qwen3.8-27B | | `KV8=1 STATE=bf16 ATTN8=1` |
| Flash-Next | | `KV8=1 LM8=1 STATE=bf16` |
| Inkling 2 Mini | | `KV8=1 INK_W8=1 INK_HEAD8=1 INK_FAST=1` |
| Qwen3.6-35B-A3B | | `KV8=1 STATE=bf16` |
| Qwen4-35B-A3B | | `Q4_DENSE8=1 LM8=1 HC8=1 STATE=bf16 KV8=1` (dense layers W8A8 MXFP8, FP8 lm_head and hyper-connections) |
| DeepSeek V4.1 Flash | one preset, with exact-class kernels (bf16 activations, fp32 accumulation, no extra quantization) | n/a |

For many concurrent Inkling agents on a Spark, use the fast preset (about 2.3x exact at 64 agents).

Drafts are always verified by the target model, so drafting never changes which tokens are acceptable. On the Spark engine, in
the exact preset, Qwen3.8-27B, Qwen3.6-35B-A3B and Inkling 2 Mini produce byte-identical output with and without
drafting (the Mac engine's guarantee differs: see PRESETS.md).
Qwen4-35B-A3B and Flash-Next do not: a drafted step reaches the same recurrent state by a different rounding, the
logits move by about one logit on most positions, and a greedy reply can leave the plain one wherever the top two
tokens are that close (12 of 24 test replies for Qwen4-35B-A3B FP8; margins at the first difference 0 to 2.25 logits).
Both paths are equally close to the bf16 original (KL 0.011-0.012). Any model in the fast preset can differ in the
same way.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `27b` | `27b`, `fn`, `ink`, `q36`, `ds`, `q4n`, `q4` |
| `SNAP`, `DRAFT` | HF cache | checkpoint / drafter directory |
| `MAX_SEQS` | 32 | concurrent sequences |
| `KV_GB` | 52 (size per model; Flash-Next: 14 from run.sh) | KV pool (Flash-Next 14 with images, up to 20 with `VISION=0`; 27B 36-48; DeepSeek: 2 from run.sh, or `KV_MB`). Flash-Next allocates about 94 GiB of device memory in all even at `KV_GB=16`: it needs a whole Spark |
| `SNAPSHOTS` | 48 | prefix-cache state snapshots |
| `MAX_CTX` | per model | longest context (set it for Flash-Next) |
| `PREFILL_CHUNK`, `PREFILL_BUSY` | 2048, 1024 | prompt chunk; prefill rows per step while others decode |
| `VISION` | 1 when the checkpoint has a vision tower the front end runs, else 0 | image input (0.7.1: on by default; `VISION=0` off) |
| `VISION_FREE_GIB`, `VISION_RETRY_S`, `VISION_WAIT_S` | 8, 300, 120 | free memory made before each tower load (0 = off); the longest wait between load attempts; how long run.sh waits to report the tower |
| `INFERD_SAMPLING_DEFAULTS` | the model's generation_config | `greedy` for greedy by default |
| `EXACT_GEMM2`, `ATTN16F` | 0 | opt-in exact kernels for specific shapes |
| `GDN_RECUR2` | 0 | Qwen4 (`q4n` / `q4`): GDN recurrence with two threads per state column, about +4% decode step at 64 agents; not byte-identical (KL vs bf16 unchanged on `q4n` fast: 0.0445 vs 0.0446) |
| `HC8_KEEP` | 1 | with `HC8=1`: keep the fp8-rounded hyper-connection weights for large steps instead of dequantising per call (same bits, +0.7 GB) |
| `HC8_ROWS` | 256 | with `HC8=1`: steps of up to this many rows run the fp8 hyper-connection kernel in pieces of at most 128 rows, with no dequantising; not byte-identical above 128 rows (KL at the noise floor). `128` sends every step over 128 rows to `HC8_KEEP`'s copy, as 0.6.4 does |
| `SKINNY_SUB` | 1 | the hyper-connection up projection adds its two K splits inside the block instead of through an fp32 partial buffer and a reduce kernel (byte-identical, about 5 ms off a 64-agent step); `0` = the two-kernel path |
| `DRAFT_DEEP_N`, `DRAFT_WIDE_DEPTH` | 8, 2 (Qwen4; 4 for the other MTP models) | above `DRAFT_DEEP_N` decoders each sequence drafts at most `DRAFT_WIDE_DEPTH` tokens; up to it the draft chain adapts to its acceptance |
| `KV_MB` | unset | DeepSeek: the KV pool in MiB (overrides `KV_GB`; for sizing many agents against free memory) |
| `DS_KV8` | 0 | DeepSeek, opt-in (not part of exact): the compressed KV rows as FP8 with one scale a row, 0.62x the pool bytes a position (64 agents x 16k in ~2.3 GiB a box instead of ~3.7); index keys stay bf16. Both boxes must set it alike. KL against exact (4 documents x 1,024 positions, 16k and 64k contexts): mean 0.002-0.0075, top-1 agreement 94.7-98.8% |
| `DS_MTP_PURE` | 1 | DeepSeek drafting: price draft depth from decode-only steps (steps carrying a prefill chunk are not timed); `0` = the 0.7.6 timing |
| `SNAP_PAGE_EVICT` | 0 | experimental: when the KV pool runs out of pages, evict the snapshot that frees the most pages instead of the least recently used one |
| `DRAFT_DF2` | unset | experimental, Inkling 2 Mini: a folder holding the `incoai/Inkling-2-Mini-DFlash2` draft model; drafting (`run.sh <port> 1`) then uses it instead of the checkpoint's own head. Needs `DRAFT_BLOCK=8`; `DF2_VMAP=<spark>/data/ink_dvocab.txt` gives it the 49k draft vocabulary (`DF2_VOCAB`), `DF2_GRAPH=0` turns its CUDA graph off. Building from source only: the tarball does not carry the vocabulary file |
| `INK_ATTN_V2`, `INK_GATE_TILE`, `INK_SWQ`, `GEMM_SWZ` | 0 | experimental prefill kernels for Inkling 2 Mini (`GEMM_SWZ`: the bf16 GEMM tile order for every model). Written to give the same bits as the defaults; not part of the release gate yet |
| `INK_ATTN_LO` | 1 | experimental, with `INK_ATTN_V2=1` under the fast preset: `0` rounds attention queries and probabilities to bf16 once (changes fast's numbers) |

## Developing the Spark engine

The sources are `backends/cuda/engine/src` (kernels and models), `backends/cuda/engine/tools` (servers, check tools, gate scripts) and
`backends/cuda/tools` (Python: references, comparisons, served checks). There is no unit-test suite for the kernels:
correctness is judged against a reference on the same weights, and a change that should not alter output is judged by
bytes against the previous build.

| Purpose | Tools |
|---|---|
| Reference logits (in the front end's image, on the GPU) | `tools/ref.py` (27B), `fnref.py` (Flash-Next), `q36ref.py`, `ink_ref.py`, `ds_ref.py`, `ds_mtp_ref.py`, `mtpref.py` |
| Token sets | `tools/mktoks.py`, `fnmktoks.py`, `q36toks.py`, `ds_mktoks.py` |
| Engine logits | `build/check check`, `fn_check check`, `q4_check check`, `q36_check`, `ink_check logits`, `ds_check` (each prints its usage) |
| Comparison | `tools/compare.py`, `compare_stream.py`, `klpos.py`, `poscmp.py`, `fidcmp.py`, `ink_cmp.py`, `ds_compare.py` |
| Gate scripts | `engine/tools/ink_gate.sh`, `ink_fastgate.sh`, `ds_gate.sh` (one box), `ds_mtp_gate.sh` (two boxes), `specab.sh` (Flash-Next drafting, offline) |
| Served checks | `tools/sampling_test.py`, `vision_test.py`, `vision_ab.py`, `ds_served_smoke.py`, `ink_smoke.py`, `emb_api_test.py`, `emb_smoke.sh`, `emb_bench.py` |
| Profiling | `tools/kernsum.sh` (per-kernel time from an nsys report), `ds_nsys_steps.py` |

Two builds are equal when their outputs are: nvcc builds are not bit-reproducible, so compare logit dumps and served
replies, never binaries. Run one model process at a time on a Spark (unified memory: an over-allocation hangs the box).
