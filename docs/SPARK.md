# inferd on NVIDIA DGX Spark

The Spark engine (`spark/`) is a CUDA engine for the GB10 (sm_121a) with the same goals and the same OpenAI front end
as the Mac engine: many concurrent agents on one model, continuous batching, prefix cache with recurrent-state
snapshots, drafting verified by the model.

## Requirements

- DGX Spark (GB10), DGX OS, NVIDIA driver 580 or newer, Docker with the NVIDIA container toolkit.
- `docker pull vllm/vllm-openai:v0.32.0`: the front end runs in this image (tokenizer, chat templates, vision encoder).
- Checkpoints in the Hugging Face cache (`~/.cache/huggingface`) or anywhere with `SNAP=/path`.
- To build: CUDA 13.0. Prebuilt binaries: the `inferd-0.5.0-spark-cuda13-arm64.tar.gz` release download.

## Install

```bash
# prebuilt
sha256sum -c inferd-0.5.0-spark-cuda13-arm64.tar.gz.sha256
tar xzf inferd-0.5.0-spark-cuda13-arm64.tar.gz && cd inferd-0.5.0-spark
# or from source
cd spark && ./fetch_deps.sh && (cd engine && ./build.sh inferd fn_inferd ink_inferd q36_inferd ds_inferd emb_inferd)
```

To build the binary tarball yourself: `./package.sh VERSION` from `spark/` after `fetch_deps.sh`. It needs `patchelf`
(found on PATH, in `~/.local/bin` after `pip install --user patchelf`, or installed into a local venv automatically;
no root needed) to point the two-box binaries at the bundled NCCL.

`fetch_deps.sh` fetches CUTLASS (header-only, pinned commit) and NCCL 2.30.7 (from the vLLM image). Only the two-box
binaries (`fn_inferd`, `ds_inferd`) link NCCL.

## Run

```bash
cd engine
./run.sh 8300 1                      # Qwen3.8-27B + DFlash2; port 8300; arg 2: 1 = drafting on, 0 = off
MODEL=fn  MAX_CTX=131072 ./run.sh    # Qwen3.8-Flash-Next (always set MAX_CTX)
MODEL=ink ./run.sh                   # Inkling 2 Mini
MODEL=q36 ./run.sh                   # Qwen3.6-35B-A3B
VISION=1 MODEL=fn MAX_CTX=65536 ./run.sh   # with image input
./stop.sh
QUANT=q8 ./run_emb.sh Qwen/Qwen3-Embedding-4B 8302 && ./stop_emb.sh   # embeddings (/v1/embeddings); q8 is the tested setting
```

Logs go to `logs/inferd.log` and `logs/serve.log`.

**Qwen3.8-27B from Qwen's block-FP8 release** (instead of the NVFP4 checkpoint): convert once (~6 min, 27.1 GiB),
which needs both `Qwen/Qwen3.8-27B-FP8` and `unsloth/Qwen3.8-27B-NVFP4` at revision 16b6615 in the HF cache:

```bash
docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/hf -v $PWD/..:/w --entrypoint python3 \
  vllm/vllm-openai:v0.32.0 /w/tools/conv_fp8pc.py /hf/converted/qwen3.8-27b-fp8-pc
SNAP=~/.cache/huggingface/converted/qwen3.8-27b-fp8-pc ./run.sh
```

### Two Sparks

- **Flash-Next, expert parallel:** on the second box `EP_ADDR=<first box's fabric IP> ./run_ep1.sh`, then on the first
  `EP=2 EP_RANK=0 EP_ADDR=<first box's fabric IP> MODEL=fn ./run.sh`. Use the same `MAX_SEQS`, `PREFILL_CHUNK`,
  `KV_GB`, `SNAPSHOTS`, `STATE`, `MAX_CTX` on both.
- **DeepSeek V4.1 Flash, tensor parallel (2 boxes required):** weights: an EXL3 pack (tested:
  `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`, set `SNAP=`; its `tokenizer.json` is the one used), plus,
  from the official release `deepseek-ai/DeepSeek-V4.1-Flash-1017` (`DS_RELEASE=`), only `config.json`,
  `model.safetensors.index.json` and shards 47-48 (the Engram tables). The Engram hashing tables (`data/ds_meta.bin`)
  are built automatically on first start (a few seconds, logged). Then on the second
  box `DS_ADDR=<first box's fabric IP> ./run_ds1.sh`, on the first `DS_WORLD=2 DS_RANK=0 DS_ADDR=<same IP> MODEL=ds ./run.sh`.

Both two-box modes use NCCL over the QSFP link. Set `NCCL_SOCKET_IFNAME` to the QSFP interface (e.g. `enp1s0f1np1`;
`ip -br link` lists the interfaces, `ibdev2netdev` maps RoCE devices to them). If the box has two fabric ports, also pin
`NCCL_IB_HCA==<RoCE device of the port facing the other box>` (e.g. `==rocep1s0f0`); without it NCCL may pick the
wrong port and time out. Use the same values on both boxes.

<!-- RELEASE (prepared, NOT published until main confirms the sparkload merge: default-path byte gate + tarball smoke).
     When confirmed, remove this comment wrapper and the "GGUF planned" lines in MODELS.md / LIMITS.md / LOADING.md.

## Loading HF and GGUF checkpoints (Qwen3.8-27B; Qwen3.6-35B-A3B experimental)

The 27B engine (`inferd`) reads its own layout natively: one `model.safetensors` with per-channel FP8 linears,
optionally NVFP4 MLPs (`unsloth/Qwen3.8-27B-NVFP4`). Other sources are converted at load, tensor by tensor, with no
conversion step beforehand and no copy on disk. Point `WEIGHTS` at the source; `SNAP` stays the directory the front end
reads the tokenizer, chat template and vision tower from (for an HF source, the same directory):

```bash
WEIGHTS=~/models/gguf/Qwen3.8-27B-Q8_0.gguf ./run.sh 8300 0
SNAP=~/.cache/huggingface/hub/models--Qwen--Qwen3.8-27B-FP8/snapshots/<rev> ./run.sh 8300 1
```

| Source | Example | Served as | Status |
|---|---|---|---|
| HF block FP8 (e4m3 + 128x128 scales, sharded) | `Qwen/Qwen3.8-27B-FP8` | per-channel FP8 linears, byte-identical to `tools/conv_fp8pc.py`'s output | supported (27B) |
| GGUF, llama.cpp `qwen35`: Q8_0, Q4_K (incl. UD-Q4_K_M) | `unsloth/Qwen3.8-27B-GGUF` | per-channel FP8 linears (or NVFP4 MLPs with `CONV_MLP=nvfp4`) | supported (27B) |
| HF bf16 / f16 / f32 | `Qwen/Qwen3.8-27B` | per-channel FP8 linears (one FP8 rounding) | (status to confirm) |
| GGUF `qwen35moe` (Q8_0) or Qwen's block-FP8 directory | Qwen3.6-35B-A3B, `MODEL=q36` | FP8 expert path | experimental |

GGUF types read: F32, F16, BF16, Q8_0, Q4_0, Q3_K, Q4_K, Q5_K, Q6_K, IQ4_NL, IQ4_XS, IQ3_S (each bit-identical to
gguf-py's dequantiser); others are refused by name. A GGUF's MTP block is not served. GGUF weights are
double-quantised (the GGUF's own quantisation, then the engine's FP8 rounding).

Quality, Qwen3.8-27B, 2 x 3,000 tokens (prose / code), KL vs Qwen's bf16 release (an MLX bf16 reference on a Mac; bf16
NLL 1.944 / 0.848):

| Weights | KL | NLL |
|---|---|---|
| GGUF Q8_0, converted at load | 0.011 / 0.007 | 1.946 / 0.851 |
| Production 8-bit, or Qwen3.8-27B-FP8 converted at load (identical logits) | 0.014 / 0.009 | 1.952 / 0.853 |
| GGUF UD-Q4_K_M, converted at load | 0.022 / 0.012 | 1.953 / 0.853 |
| NVFP4 (unsloth) | 0.043 / 0.023 | 1.960 / 0.864 |

- Start-up: the conversion runs on the CPU while loading (`CONV_THREADS`, default min(16, cores)) and adds about
  25-30 s for the 27B; converted buffers are bounded (`CONV_CACHE_MB`, 4096) so the host never holds the model twice.
- 8-bit KV (`KV8=1`, the fast preset) needs calibrated `k_scale` / `v_scale`, which HF and GGUF releases do not carry:
  point `KV_SCALES` at a checkpoint that has them (e.g. the NVFP4 snapshot), or calibrate once with
  `./build/check calib <weights> <tokens.txt> kv.safetensors` and pass `KV_SCALES=kv.safetensors`. Without either,
  `KV8=1` is refused. bf16 KV (`KV8=0`, exact) needs nothing.
- `CONV_MLP=nvfp4` (smaller, faster NVFP4 MLPs, a second 4-bit rounding) needs the activation scales from an NVFP4
  checkpoint of the same model through `KV_SCALES`.
- Qwen3.6-35B-A3B (experimental): a Q8_0 GGUF loads in ~34 s, Qwen's block-FP8 directory in ~70 s; a Q8_0 server
  handled 8 concurrent agents at ~196 tok/s aggregate (4k follow-ups, drafter off).
(RELEASE: Inkling 2 Mini row only if its loader lands.)
-->

## Presets

| | exact | fast |
|---|---|---|
| all models | `EXACT=1 KV8=0 STATE=fp32`: bf16 activations, bf16 KV, fp32 recurrent state | |
| Qwen3.8-27B | | `KV8=1 STATE=bf16 ATTN8=1` |
| Flash-Next | | `KV8=1 LM8=1 STATE=bf16` |
| Inkling 2 Mini | | `KV8=1 INK_W8=1 INK_HEAD8=1 INK_FAST=1` |
| Qwen3.6-35B-A3B | | `KV8=1 STATE=bf16` |
| DeepSeek V4.1 Flash | one preset, with exact-class kernels (bf16 activations, fp32 accumulation, no extra quantization) | n/a |

For many concurrent Inkling agents on a Spark, use the fast preset (about 2.3x exact at 64 agents).

Drafts are always verified by the target model, so drafting never changes which tokens are acceptable. On the Spark engine, in
the exact preset, Qwen3.8-27B, Qwen3.6-35B-A3B and Inkling 2 Mini produce byte-identical output with and without
drafting (the Mac engine's guarantee differs: see PRESETS.md).
Flash-Next with drafting, and any model in the fast preset, can differ from undrafted decoding at near-tie positions.

## Settings

| Variable | Default | Meaning |
|---|---|---|
| `MODEL` | `27b` | `27b`, `fn`, `ink`, `q36`, `ds` |
| `SNAP`, `DRAFT` | HF cache | checkpoint / drafter directory |
| `MAX_SEQS` | 32 | concurrent sequences |
| `KV_GB` | 52 (size per model) | KV pool (Flash-Next 16-20, 27B 36-48, DeepSeek per box) |
| `SNAPSHOTS` | 48 | prefix-cache state snapshots |
| `MAX_CTX` | per model | longest context (set it for Flash-Next) |
| `PREFILL_CHUNK`, `PREFILL_BUSY` | 2048, 1024 | prompt chunk; prefill rows per step while others decode |
| `VISION` | 0 | 1 = image input |
| `INFERD_SAMPLING_DEFAULTS` | the model's generation_config | `greedy` for greedy by default |
| `EXACT_GEMM2`, `ATTN16F` | 0 | opt-in exact kernels for specific shapes |
