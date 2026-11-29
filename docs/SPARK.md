# inferd on NVIDIA DGX Spark

The Spark engine (`spark/`) is a CUDA engine for the GB10 (sm_121a) with the same goals and the same OpenAI front end
as the Mac engine: many concurrent agents on one model, continuous batching, prefix cache with recurrent-state
snapshots, lossless drafting.

## Requirements

- DGX Spark (GB10), DGX OS, NVIDIA driver 580 or newer, Docker with the NVIDIA container toolkit.
- `docker pull vllm/vllm-openai:v0.32.0`: the front end runs in this image (tokenizer, chat templates, vision encoder).
- Checkpoints in the Hugging Face cache (`~/.cache/huggingface`) or anywhere with `SNAP=/path`.
- To build: CUDA 13.0. Prebuilt binaries: the `inferd-<version>-spark-cuda13-arm64.tar.gz` release download.

## Install

```bash
# prebuilt
sha256sum -c inferd-<version>-spark-cuda13-arm64.tar.gz.sha256
tar xzf inferd-<version>-spark-cuda13-arm64.tar.gz && cd inferd-<version>-spark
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
  `Mia-AiLab/DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw`, set `SNAP=`), plus the official release directory
  `deepseek-ai/DeepSeek-V4.1-Flash-1017` for its config and the two Engram table shards (`DS_RELEASE=`; only shards
  47-48 and config/index are read). Once, build the Engram hashing tables:
  `python3 tools/ds_meta.py <DeepSeek-V4.1-Flash-1017 dir> data/ds_meta.bin` (in the vLLM image). Then on the second
  box `DS_ADDR=<first box's fabric IP> ./run_ds1.sh`, on the first `DS_WORLD=2 DS_RANK=0 DS_ADDR=<same IP> MODEL=ds ./run.sh`.

Both two-box modes use NCCL over the QSFP link. Set `NCCL_SOCKET_IFNAME` to the QSFP interface (e.g. `enp1s0f1np1`;
`ip -br link` lists the interfaces, `ibdev2netdev` maps RoCE devices to them). If the box has two fabric ports, also pin
`NCCL_IB_HCA==<RoCE device of the port facing the other box>` (e.g. `==rocep1s0f0`); without it NCCL may pick the
wrong port and time out. Use the same values on both boxes.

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

Drafts are always verified by the target model, so drafting never changes which tokens are acceptable. In the exact
preset Qwen3.8-27B, Qwen3.6-35B-A3B and Inkling 2 Mini produce byte-identical output with and without drafting.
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
