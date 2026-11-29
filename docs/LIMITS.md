# Known limits

**Everywhere**
- One model per server process. Run one server per model (different ports).
- Trust model: a single trusted local user. The front end binds to loopback by default; anything else requires
  `INFERD_API_KEY`. See [SECURITY.md](../SECURITY.md).
- Not served (a clean 501): the Responses API, LoRA adapters, audio transcription / speech, reranking and scoring.
  Embeddings are served on the Spark (`run_emb.sh`), not on the Mac.
- For a single user on short contexts, some engines are faster; inferd's lead is where many agents share a machine.
- `exact` guarantees the checkpoint's numerics and verified drafting (equal to plain decoding except at near-tie
  positions; byte-identical only for the models listed in PRESETS.md), not bit-identical text between a request run alone
  and the same request beside others for every model ([PRESETS.md](PRESETS.md)).

**Mac**
- On the M6, one release-gate sequence diverges between drafted and plain decoding at a near-tie (logit gap under 0.5),
  which the gate's tie check passes; the repetitive gate sequence 0 diverges on every machine.
- M5 / M6 GPUs are the primary target. M1 to M4 GPUs (no GPU neural accelerators) use a separate, lightly tested path.
- Prebuilt Mac downloads are for macOS 27 only (a binary refuses another macOS major). On macOS 26, build from source on
  that Mac: a macOS 26 Metal target computes wrong logits on macOS 27, so one build cannot serve both.
  **macOS 26 is beta and untested for 0.5.0 and 0.5.1.** No 0.5.x test Mac runs macOS 26; release 0.4.0 passed the full release
  gate on two external testers' macOS 26 Macs (docs/MACHINES.md). The GPU kernels are built and verified with macOS 27's
  Metal toolchain, and the M5 / M6 neural-accelerator paths have never been checked on macOS 26: a source build there
  should run, but treat its speed and results as unverified and report problems.
- Flash-Next, GLM-5.3-Flash and Hy4-flash need a 256 GB Mac Studio; GLM-5.3 and DeepSeek V4.1 Flash a 512 GB one.
  DeepSeek V4.1, GLM-5.3-Flash and Hy4-flash have no SSD tier and no drafter on the Mac in this release.
- Images on Macs up to 64 GB: start with `VISION=1` so memory is reserved for the encoder.
- GGUF: the llama.cpp `qwen35` architecture (Qwen3.5 / 3.6 / 3.8 dense) only; served at bf16 or re-quantised with
  `--quant`. A GGUF's MTP layer is not used. A GGUF start is text only (an `mmproj` file is not read; images need the MLX
  or Hugging Face checkpoint) and renders the GGUF's own chat template, which can differ from the Hugging Face release's
  (LOADING.md). Split GGUFs (`-00001-of-0000N`) must be merged into one file first.
- A GGUF served at bf16 (no `--quant`) on a Mac Studio with run.sh's default sizing (about 130 GiB of KV) is very slow
  in 0.5.1: the 27B Q8_0 took about 2 minutes to warm up and 9 minutes for 58 tokens, where the MLX bf16 folder at the
  same allocation takes seconds (cause under investigation). Start it with `--quant a8`, or with a smaller pool
  (`--kv 40`: 8 s for the same request).
- `--quant a8|a4` runs without a DFlash2 drafter (run.sh drops a drafter it found and refuses `--draft` with `--quant`):
  `--quant` would convert the drafter's weights too, and its load fails.
- No audio-capable model is servable in 0.5.0 (the `input_audio` format is parsed and refused cleanly); Gemma-4 images are
  not in 0.5.0 (text only).
- Inkling 2 Mini does not share or fork KV between conversations yet: each agent prefills its own context (on a 32 GB
  M6, agents forked from a 64k thread re-prefill it, about 200 s each, one after another, and an idle main thread is
  evicted). Shared-prefix forking is a Qwen-family feature in this release (27B, Flash-Next, 35B-A3B).
- The Neural Engine prefill split is experimental and an approximation (`INFERD_PRESET=ane`).

**DGX Spark**
- GB10 (sm_121a) only; CUDA 13; the front end needs Docker and the `vllm/vllm-openai:v0.32.0` image.
- DeepSeek V4.1 Flash needs two Sparks and has one preset (exact-class kernels).
- Native checkpoints are HF NVFP4 / per-channel FP8 / MXFP8 (EXL3 for DeepSeek). Loading HF block-FP8 and GGUF is a
  preview for the 27B and experimental for the 35B and Inkling (SPARK.md); Flash-Next and DeepSeek GGUFs are not yet
  supported.
