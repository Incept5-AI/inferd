# Supported models

inferd serves one model per server process, with an OpenAI-compatible API in front of it. Two engines share the
front end and the API: the **Mac engine** (Metal, Apple Silicon) in `backends/metal/` and the **Spark engine** (CUDA, NVIDIA
DGX Spark / GB10) in `backends/cuda/`.


## Mac (Apple Silicon)

| Model | Checkpoints | Drafting | Images | Smallest Mac |
|---|---|---|---|---|
| **Qwen3.8-27B** | MLX 4-bit / 8-bit / bf16 (`mlx-community`, `lmstudio-community`), HF bf16, GGUF (llama.cpp `qwen35`) | DFlash2 drafter (`incoai/Qwen3.8-27B-DFlash2`), context-copy drafts, 16-node token trees for one stream | images | 32 GB (4-bit + drafter) |
| **Qwen3.8-Flash-Next** | MLX oQ4e (`Jundot/Qwen3.8-Flash-Next-oQ4e-mtp`) | built-in MTP head + context-copy drafts | images | Mac Studio, 256 GB |
| **Qwen4-35B-A3B** (MoE, 0.6.0) | Qwen's own `Qwen/Qwen4-35B-A3B` (bf16) and `-FP8` folders, 8-bit at load (0.6.2; `--quant a4`: mixed 4/8-bit recipe); GGUF `qwen4exp` (`unsloth/Qwen4-35B-A3B-GGUF`, 0.6.2). Not recommended: `mlx-community/Qwen4-35B-A3B-4bit` (KL 0.36 vs bf16; add the n-gram multipliers with `tools/qwen4_ple_multipliers.py`) | chosen per Mac and `--agents` (run.sh's table; docs/RUN.md "Choosing a drafter for Qwen4"): the checkpoint's MTP head for one agent (Qwen's folders, Unsloth's GGUFs; not mlx-community's 4-bit), a DFlash2 drafter from 2 agents (RadixArk's `q4-dflash` or Inco AI's `q4-dflash-inco`, blocks of 8; `./install.sh --model q4-dflash[-inco]`, 790 MB, never downloaded at start), none above 128 or where the drafter's memory would leave KV short; M1-M4 GPUs: DFlash2 for 1 agent, the head for 2-4. The MTP head drafts 3 a cycle up to 2 decoding sequences, 1 for 3-4, none above 4 (`MTP_MAX_DEC`, `MTP_WIDE`, `MTP_CTX_SKIP`). Overrides: `--draft NAME\|DIR\|none`, `MTP=0\|1`, `DRAFT_CHOICE=` (environment or `~/.config/inferd/config`) | GGUF: none; folders: not tested | 32 GB (UD-Q4_K_S with `GGUF_MID_BITS=4`, n-gram table on the SSD); the 8-bit folders tested on Mac Studio M5 Ultra (65 GiB before KV) |
| **Qwen3.6-35B-A3B** (MoE) | MLX 4-bit / 8-bit | none | images | 32 GB (4-bit) |
| **Qwen3.6 / 3.8 dense** (27B class) | MLX, HF bf16, GGUF | none | images | by size |
| **Inkling 2 Mini** | `thinkingmachines/Inkling-2-Mini` (named model `inkling`) | DFlash2 draft model (`incoai/Inkling-2-Mini-DFlash2`, the default when present; 8-bit linears), else DSpark (the checkpoint's `mtp.safetensors`) | images | 32 GB |
| **Gemma-4** (31B) | MLX | none | none in 0.5.0 (text only) | by size |
| **Muse Glimmer 30B** | MLX | none | images | by size |
| **Mistral NemoChonk Nano 95B-A7B** (0.8.0) | Mistral's own `mistralai/NemoChonk-Nano-95B-A7B-Preview` (consolidated format: bf16 linears + MXFP4 experts; named model `nemochonk`) | the checkpoint's MTP head (depth 1) for starts of up to 4 agents (nc_server drafts for up to 4 decoding requests; +40-60% at 1-4 agents, replies identical to plain); `--draft none` / `MTP=0\|1` override | images (Pixtral-class tower in the front end, f32 compute) | 96 GB (sized to the Metal budget; tested on Mac Studio M5 Ultra 256 / 512 GB) |
| **Mistral NemoChonk-Flash 422B-A24B** (0.8.1) | `mistralai/NemoChonk-Flash-422B-A24B-Preview` (the same format; named model `nemochonk-flash`) | the checkpoint's MTP head (depth 1) for starts of up to 4 agents, as Nano (+85% at one stream, replies identical to plain) | images (the same front-end tower) | Mac Studio, 512 GB (231 GiB of weights) |
| **DeepSeek V4.1 Flash** | MLX oQ4e (`mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp`; the 1017 oQ4e still loads) | none | images | Mac Studio, 512 GB |

Any checkpoint of a supported family starts by path (`run.sh start --model /path/to/checkpoint`); the named starts
(`27b`, `27b-8bit`, `flash-next`, ...) also find the weights for you in `~/models`, the Hugging Face cache or LM Studio
(see [RUN.md](RUN.md)). GPUs: M5 / M6 class (with GPU neural accelerators) are the primary target; M1 to M4 GPUs run a
separate, lighter-tested path (see [MACHINES.md](MACHINES.md)).

NemoChonk Nano runs on its own engine server (`build/nc_server`), which `run.sh start --model nemochonk` (or a checkpoint
folder holding Mistral's `params.json`) picks. The start is sized to the Mac's Metal budget from a fit of measured
allocations (weights 54 GiB, 12 KB of KV and indexer keys a token, 32 MB a slot, a prompt step's scratch, plus room for the
vision tower): 64 agents x 64k on 256 GB+ Macs, 16 x 64k on 128 GB, fewer where that does not fit; `--agents` / `--context`
change them.
Presets: `exact` and `fast` are the same for NemoChonk (its 8-bit KV and indexer caches, `NC_KV8=1` / `NC_IXQ=1|2`, are
capacity opt-ins that did not pass the formal KL gate; see docs/KNOBS.md).

NemoChonk-Flash 422B-A24B (0.8.1) runs on the same engine on a Mac Studio with 512 GB (`run.sh start --model
nemochonk-flash`; refused on smaller Macs, `--over-budget` overrides), sized the same way from its own allocation fit.
Its output matches an independent fp32 implementation at the bf16 noise floor (many-position KL 0.0009); its longer
speed, capacity and quality runs are still going.

DeepSeek V4.1 Flash runs on its own engine server, which `run.sh start --model <dir>` picks from the checkpoint's
`model_type`. It is Mac Studio-class (a start on a smaller Mac is refused; `--over-budget` overrides) and starts with
conservative defaults (8 agents x 128k; `--agents` / `--context` change them). No SSD tier and no separate drafter.
DeepSeek's first start computes its Engram hashing tables from the tokenizer (cached in `~/Library/Caches/inferd`), and
a checkpoint without a chat template is served with the official DeepSeek-V4.1-Flash-1214 chat template (from the
`deepseek-ai` release, MIT), shipped in `frontend/templates/`. It renders every well-formed request exactly as the 1017
template did (DeepSeek's five encoding fixtures and our tool / image cases are byte-identical), so it serves both 1017 and
1214 checkpoints; it adds input checks (an image token typed inside text is refused).

### Removed after 0.7.2

These models were served up to [v0.7.2](https://github.com/Incept5-AI/inferd/releases/tag/v0.7.2) and are no longer
supported on `main`. A start of one of their checkpoints is refused with a pointer to that release; use it (or the git
tag named in the message) if you need them.

| Model | Last release | Git tag |
|---|---|---|
| **GLM-5.3** (`glm_moe_dsa`) | 0.7.2 | `last-with-glm53` |
| **GLM-5.3-Flash** (`glm5_next`) | 0.7.2 | `last-with-glm53` |
| **Hy4-flash** (`hy_v4_flash`) | 0.7.2 | `last-with-hy4` |
| **Qwen3.5 small dense builds** (0.8B, 2B, 4B, 9B) | 0.7.2 | `last-with-qwen35-small` |

The Qwen3.5 model class itself stays: it is Qwen3.8-27B's engine. Only the small sizes are refused.

## DGX Spark (CUDA, GB10)

| Model | `MODEL=` | Checkpoint | Drafting | Boxes |
|---|---|---|---|---|
| **Qwen3.8-27B** | `27b` (default) | `unsloth/Qwen3.8-27B-NVFP4` | DFlash2 (`incoai/Qwen3.8-27B-DFlash2`) | 1 |
| **Qwen3.8-Flash-Next** | `fn` | `nvidia/Qwen3.8-Flash-Next-FP4-Local` | built-in MTP | 1, or 2 (expert parallel) |
| **Inkling 2 Mini** | `ink` | `thinkingmachines/Inkling-2-Mini` | DSpark | 1 |
| **Qwen3.6-35B-A3B** | `q36` | `unsloth/Qwen3.6-35B-A3B-NVFP4` | built-in MTP | 1 |
| **DeepSeek V4.1 Flash** | `ds` | 1214: `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (+ from the official release `deepseek-ai/DeepSeek-V4.1-Flash-1214` only its config, index, tokenizer and the two Engram-table shards); the 1017 pack still loads | its own DSpark head (0.7.2) | 2 (tensor parallel) |
| **Qwen3 Embedding** 0.6B / 4B / 8B | `run_emb.sh` | the HF repos, served bf16 / 8-bit / 4-bit | n/a | 1 |

Spark checkpoints load natively as HF safetensors in their quantized formats (NVFP4, per-channel FP8, MXFP8: the
27B, Flash-Next, Inkling, the 35B), plus EXL3 for DeepSeek. Qwen3.8-27B from Qwen's block-FP8 release: convert once
with `tools/conv_fp8pc.py` (needs both `Qwen/Qwen3.8-27B-FP8` and `unsloth/Qwen3.8-27B-NVFP4` at revision 16b6615 in
the HF cache; ~6 min; 27.1 GiB output; NLL prose 1.9528 vs NVFP4 1.9599, code 0.8561 vs 0.8555). As a preview, the 27B also loads
Qwen's block-FP8 release and GGUF Q8_0 / UD-Q4_K_M at start, and the 35B (GGUF, FP8) and Inkling (GGUF) experimentally
([SPARK.md](SPARK.md#loading-hf-and-gguf-checkpoints-preview)). Images on the
Spark: the 27B, Flash-Next, Inkling and Qwen4-35B-A3B, on by default when the checkpoint has its vision tower (`VISION=0` turns them off). Details: [SPARK.md](SPARK.md).
