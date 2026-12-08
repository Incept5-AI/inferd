# Loading checkpoints: MLX, Hugging Face, GGUF, --quant and the start-up planner

## Formats (Mac)

| Format | What happens at load | Exact? |
|---|---|---|
| **MLX** (`mlx-community`, `lmstudio-community`, oQ) 4 / 5 / 6 / 8-bit, bf16 | read as is; bits detected per tensor | yes |
| **Hugging Face bf16** (the upstream release, safetensors) | names and the small value transforms MLX's own conversion applies (norm offsets, conv shapes) are applied while loading; no conversion step on disk | yes: the same values an MLX bf16 conversion holds |
| **GGUF** (llama.cpp, `qwen35` architecture: Qwen3.5 / 3.6 / 3.8 dense) | the llama.cpp conversion is undone tensor by tensor (names, head order, norms, conv shapes, config from the GGUF metadata); quantised blocks are dequantised (F32, F16, BF16, Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S) and served at bf16, or re-quantised with `--quant` | the model the GGUF holds, at bf16 |

## Serving a GGUF file on a Mac

Since 0.5.1, `run.sh start` serves a llama.cpp GGUF file directly:

```bash
./run.sh plan  ~/models/gguf/Qwen3.8-27B-UD-Q4_K_M.gguf                 # what fits on this Mac, per --quant
./run.sh start --model ~/models/gguf/Qwen3.8-27B-UD-Q4_K_M.gguf --quant a8
./run.sh start --model ~/models/gguf/Qwen3.8-27B-Q8_0.gguf --tokenizer ~/models/Qwen3.8-27B-4bit   # HF tokenizer + template
```

- **Which files:** the `qwen35` architecture (Qwen3.5 / 3.6 / 3.8 dense) in the tensor types listed above, as one file.
  Anything else is refused before the engine starts, with the reason: another architecture (including the Qwen3.6 MoE
  `qwen35moe`), a tensor type the engine does not read, a split GGUF (merge it with llama.cpp's
  `llama-gguf-split --merge`), a GGUF without a tokenizer or chat template and no `--tokenizer`.
- **Memory:** the engine dequantises the GGUF at load. Without `--quant` it serves bf16 (a 27B needs about 50 GiB); when
  that does not fit the Mac's GPU budget, `run.sh start` stops and names the `--quant` rows that do fit (`a8` is the
  closer: on the 27B UD-Q4_K_M it matches llama.cpp's own logits to a KL of about 0.0007; `a4` adds a second 4-bit
  rounding). `--quant` is never chosen for you.
  A GGUF start runs with `RESIDENCY=1` (every buffer in a Metal residency set) unless you set it: weights dequantised
  from a GGUF compress well, and on a nearly full Mac macOS otherwise compressed and decompressed them on every step.
- **Tokenizer and chat template:** taken from the GGUF's own metadata (`tokenizer.ggml.*`, `tokenizer.chat_template`):
  the front end builds a small folder from them in `~/Library/Caches/inferd/gguf` (`INFERD_CACHE`) on the first start
  and reuses it while the file is unchanged. For Qwen3.8-27B, Qwen3.5-9B and Qwen3.5-4B GGUFs the token ids equal the
  Hugging Face tokenizer's on every text checked. The chat template is the one the GGUF carries, which is what llama.cpp
  and LM Studio render, and it can differ from the Hugging Face release's: Unsloth's Qwen3.5 small-model GGUFs default to
  thinking off when a request does not say, and Unsloth's 27B GGUF also accepts several system messages, a `developer`
  role and `reasoning_effort: high`. A GGUF made with llama.cpp's own converter carries the release's template unchanged.
  `--tokenizer <folder>` uses a Hugging Face folder's tokenizer, chat template and stop tokens instead (any folder with
  `tokenizer.json` and `tokenizer_config.json`, e.g. the MLX checkpoint's); its vocabulary must match the GGUF's.
- **Images (Qwen4-35B-A3B only, since 0.6.3):** a Qwen4 GGUF serves images when the model's vision projector,
  llama.cpp's `mmproj-*.gguf` (BF16 preferred, then F16, F32), is in the GGUF's folder or the folder above it (Unsloth's
  repository layout); the start prints "images from mmproj-BF16.gguf". Without one, and for every other GGUF, the start
  is text only and an image request gets HTTP 400; use the MLX or Hugging Face checkpoint for images there. The GGUF's
  MTP layer is not used.
- **Drafter:** a DFlash2 drafter (`--draft`) works with a GGUF start, with or without `--quant` (the drafter is
  never re-quantised; 0.5.0 failed to load it under `--quant`).
- **Ollama:** Ollama keeps GGUFs as blobs without a `.gguf` name (`~/.ollama/models/blobs/sha256-...`). inferd
  recognises a GGUF by the `GGUF` magic at the start of the file, not by its name, and serves a blob through a link
  named `<blob>.gguf` in `~/Library/Caches/inferd/gguf/links`. A file named `.gguf` without the magic is refused.

**Where existing models are found:** a named start (`27b`, `27b-8bit`, `flash-next`, `inkling`) looks in `INFERD_MODELS`
(`~/models`), the Hugging Face cache and LM Studio (`~/.lmstudio/models`) and uses a complete, matching copy where it
is (`./install.sh --list` shows what it found). Any other MLX or Hugging Face folder is given by path. An Inkling 2 Mini
folder given by path still looks for its DFlash2 draft model (`incoai/Inkling-2-Mini-DFlash2`) in the same places, and
drafts with the checkpoint's DSpark head when it is not there.

Start-up for a converted load is pipelined: the 27B UD-Q4_K_M GGUF reaches a loaded model in about 6 s on an M5 Pro
Mac mini with `--quant a4` or `a8`. On the DGX Spark, Qwen3.8-27B also loads Qwen's block-FP8 release and GGUF Q8_0 / UD-Q4_K_M at start as a
preview (converted to the engine's FP8 layout), with the 35B and Inkling GGUFs experimental; see
[SPARK.md](SPARK.md#loading-hf-and-gguf-checkpoints-preview).
The Hugging Face bf16 loader and `--quant` cover the Qwen3.5 / 3.6 / 3.8 family (recognised by Qwen's HF tensor names;
other families load their MLX checkpoints only).

## --quant: quantise at load

`run.sh start --model <dir> --quant a8` (or `a4`) quantises every bf16 linear and embedding of the text model to MLX's
affine 8- or 4-bit format (group 64) while loading. The bytes equal what `mlx_lm` / `mlx_vlm convert` would write for
the same weights, so a bf16 or GGUF checkpoint serves like the matching MLX download without a conversion step.
`--quant keep` (the default) serves the checkpoint's own format. `--quant a8|a4` on an MLX checkpoint that is already
quantised is refused before anything starts: use it as it is, or point `--model` at a bf16, Hugging Face or GGUF
source of the model.

`--quant` is **lossy relative to the checkpoint** and is a named option in no preset. A load that would take longer
than about 30 s writes a conversion cache next to the model (`.inferd-cache`, 128 GiB quota, least recently used
entries removed first), so the next start reads the converted weights directly; its bytes equal a fresh conversion.

## run.sh plan: the start-up planner

```bash
./run.sh plan ~/models/Qwen3.8-27B-bf16                 # this Mac
./run.sh plan ~/models/qwen3.8-27b-UD-Q4_K_M.gguf --machine m6 --agents 8
```

Reads checkpoint headers only (no weights, no GPU) and prints, for each `--quant` choice that applies: the weight size,
the estimated cold and cached start-up time, whether it fits this machine's GPU memory budget, and the KV room left
(tokens, and 16k-token agents) under `exact` and `fast`. `--machine m6|m5pro|studio` plans for another Mac class.

## Memory planning at start

`run.sh start` sizes the server from the Mac's memory: KV pool, state snapshots, agents. With an explicit pool (or on
the larger Mac classes) the start is planned against Metal's GPU budget first; a plan over budget is fitted by trimming
KV above the agents' contexts, then snapshots, then agents, and it prints what changed and why. Anything you set
explicitly (`--agents`, `--snapshots`, `--kv`) is never changed: if it does not fit, the start is refused rather than
run over budget (`--over-budget` overrides).
