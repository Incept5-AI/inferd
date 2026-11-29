# Supported models

inferd serves one model per server process, with an OpenAI-compatible API in front of it. Two engines share the
front end and the API: the **Mac engine** (Metal, Apple Silicon) in `engine/` and the **Spark engine** (CUDA, NVIDIA
DGX Spark / GB10) in `spark/`.

<!-- RELEASE: main to confirm this list against the frozen head (RELEASE-PLAN.md section 5, item 1): HF bf16 loading
     beyond the Qwen dense family, Gemma-4 31B images, minimum memory per model, and whether DeepSeek V4.1 /
     GLM-5.3-Flash / Hy4 ship on the Mac (they have engine servers that run.sh does not start yet). -->

## Mac (Apple Silicon)

| Model | Checkpoints | Drafting | Images / audio | Smallest Mac |
|---|---|---|---|---|
| **Qwen3.8-27B** | MLX 4-bit / 8-bit / bf16 (`mlx-community`, `lmstudio-community`), HF bf16, GGUF (llama.cpp `qwen35`) | DFlash2 drafter (`incoai/Qwen3.8-27B-DFlash2`), context-copy drafts, 16-node token trees for one stream | images | 32 GB (4-bit + drafter) |
| **Qwen3.8-Flash-Next** | MLX oQ4e (`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp`) | built-in MTP head + context-copy drafts | images | Mac Studio, 256 GB |
| **Qwen3.6-35B-A3B** (MoE) | MLX 4-bit / 8-bit | none | images | 32 GB (4-bit) |
| **Qwen3.5 / 3.6 / 3.8 dense** (e.g. 9B) | MLX, HF bf16, GGUF | none | images | by size |
| **Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` | DSpark (the checkpoint's `mtp.safetensors`) | images | 32 GB |
| **Gemma-4** (31B; 12B unified) | MLX | none | audio input on the 12B unified model | by size |
| **Muse Glimmer 30B** | MLX | none | images | by size |
| **GLM-5.3** | MLX | built-in MTP head | none | Mac Studio, 512 GB |

Any checkpoint of a supported family starts by path (`run.sh start --model /path/to/checkpoint`); the named starts
(`27b`, `27b-8bit`, `flash-next`, ...) also find the weights for you in `~/models`, the Hugging Face cache or LM Studio
(see [RUN.md](RUN.md)). GPUs: M5 / M6 class (with GPU neural accelerators) are the primary target; M1 to M4 GPUs run a
separate, lighter-tested path (see [MACHINES.md](MACHINES.md)).

## DGX Spark (CUDA, GB10)

| Model | `MODEL=` | Checkpoint | Drafting | Boxes |
|---|---|---|---|---|
| **Qwen3.8-27B** | `27b` (default) | `unsloth/Qwen3.8-27B-NVFP4` | DFlash2 (`incoai/Qwen3.8-27B-DFlash2`) | 1 |
| **Qwen3.8-Flash-Next** | `fn` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | built-in MTP | 1, or 2 (expert parallel) |
| **Inkling 2 Mini** | `ink` | `thinkingmachines/Inkling-2-Mini` | DSpark | 1 |
| **Qwen3.6-35B-A3B** | `q36` | `unsloth/Qwen3.6-35B-A3B-NVFP4` | built-in MTP | 1 |
| **DeepSeek V4.1 Flash** | `ds` | `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw` (+ the release checkpoint for its config and Engram tables) | none | 2 (tensor parallel) |
| **Qwen3 Embedding** 0.6B / 4B / 8B | `run_emb.sh` | the HF repos, served bf16 / 8-bit / 4-bit | n/a | 1 |

Spark checkpoints load natively as HF safetensors in their quantized formats (NVFP4, per-channel FP8, MXFP8: the
27B, Flash-Next, Inkling, the 35B), plus EXL3 for DeepSeek. Qwen3.8-27B from Qwen's block-FP8 release: convert once
with `tools/conv_fp8pc.py` (needs both `Qwen/Qwen3.8-27B-FP8` and `unsloth/Qwen3.8-27B-NVFP4` at revision 16b6615 in
the HF cache; ~6 min; 27.1 GiB output; NLL prose 1.9528 vs NVFP4 1.9599, code 0.8561 vs 0.8555). GGUF on the Spark is
planned, not in this release. Images on the
Spark: the 27B, Flash-Next and Inkling with `VISION=1`. Details: [SPARK.md](SPARK.md).
