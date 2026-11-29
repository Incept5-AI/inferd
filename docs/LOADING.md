# Loading checkpoints: MLX, Hugging Face, GGUF, --quant and the start-up planner

## Formats (Mac)

| Format | What happens at load | Exact? |
|---|---|---|
| **MLX** (`mlx-community`, `lmstudio-community`, oQ) 4 / 5 / 6 / 8-bit, bf16 | read as is; bits detected per tensor | yes |
| **Hugging Face bf16** (the upstream release, safetensors) | names and the small value transforms MLX's own conversion applies (norm offsets, conv shapes) are applied while loading; no conversion step on disk | yes: the same values an MLX bf16 conversion holds |
| **GGUF** (llama.cpp, `qwen35` architecture: Qwen3.5 / 3.6 / 3.8 dense) | the llama.cpp conversion is undone tensor by tensor (names, head order, norms, conv shapes, config from the GGUF metadata); quantised blocks are dequantised (F32, F16, BF16, Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S) and served at bf16, or re-quantised with `--quant` | the model the GGUF holds, at bf16 |

Start-up for a converted load is pipelined: the 27B UD-Q4_K_M GGUF reaches a loaded model in about 6 s on an M5 Pro
Mac mini with `--quant a4` or `a8`. On the DGX Spark, see [SPARK.md](SPARK.md) (quantized HF formats natively; GGUF
planned).
<!-- RELEASE (prepared, pending main's sparkload confirmation): replace the sentence above with "On the DGX Spark,
     Qwen3.8-27B also loads Qwen's block-FP8 release and GGUF Q8_0 / Q4_K at load (converted to the engine's FP8 layout),
     with Qwen3.6-35B-A3B GGUF / FP8 experimental; see SPARK.md." -->
<!-- RELEASE: confirm which families the HF-bf16 loader covers beyond Qwen dense. -->

## --quant: quantise at load

`run.sh start --model <dir> --quant a8` (or `a4`) quantises every bf16 linear and embedding of the text model to MLX's
affine 8- or 4-bit format (group 64) while loading. The bytes equal what `mlx_lm` / `mlx_vlm convert` would write for
the same weights, so a bf16 or GGUF checkpoint serves like the matching MLX download without a conversion step.
`--quant keep` (the default) serves the checkpoint's own format.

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
