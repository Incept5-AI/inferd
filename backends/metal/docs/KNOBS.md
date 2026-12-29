# inferd knobs

Generated from the knob registry (`engine/src/core/config.h`) by `build/registry_test --markdown`; do not edit by hand (`tools/knob_lint.py` fails when this file is stale). 709 knobs: 59 same-bits, 119 bit-changing, 282 bit-changing? (not proven same-bits: the gate treats them as bit-changing), 90 experimental, 159 tooling.

Values are those after the preset layer and before any model rule; `*` = the default has a model / machine / launch rule (see the doc). `--knobs` (or `INFERD_KNOBS=1`) prints the same table from a binary; `--print-config` prints the values a loaded server resolved.

## Where the presets differ

Everything not listed here is the same under `exact`, `fast`, `legacy` and `ane`. `registry_test` fails if `fast` differs from `exact` in a knob outside its reviewed list.

| knob | exact | fast | legacy | ane | landing | models | doc |
|---|---|---|---|---|---|---|---|
| `KV8` | 0 | 1* | 1* | 0 | bit-changing | all | 8-bit KV values + a float scale per (slot, kv head); 0 = bf16 KV. In `fast`: no detectable cost on the 27B / 4B / 9B (P0 20-21 Nov); Gemma-4 31B median KL x1.8-2.0, so its rule keeps it off. Halves KV bytes (~2x the agen... |
| `ATTN_IQ` | 0 | 1* | 1* | 0 | bit-changing | all | int8 queries in verify attention with KV8. In `fast`: no measurable cost (27B; a no-op on the 35B / 4B / 9B shapes) |
| `W4A8` | 0 | 0 | 1 | 0 | bit-changing | all | OPT-IN, not in any preset (21 Nov; user, 29 Nov: fast stays clean): int8 activations x 4/8-bit weights for 3..W4A8_MAX rows (weights flipped at load; QA8 / MOE_QA8 / PF8 need it). FAILS our D10 gate on every dense Qwen m... |
| `QA8` | 0 | 0 | -1 | 0 | bit-changing | all | OPT-IN, not in any preset: int8-activation prefill GEMM on packed 4-bit weights (>= QA8_MIN rows; needs W4A8=1): 1 force, -1 where it applies (NAX, not Flash-Next, not with PF8=1), 0 off. FAILS D10 on the 27B (with W4A8,... |
| `PF8` | 0 | 0 | -1 | 0 | bit-changing | all | OPT-IN, never automatic since 21 Nov: rotated int8 prefill GEMM with int8 weight copies (needs W4A8=1): 1 force, -1 the old room rule (server: by KV room, off where QA8 is on, off for Flash-Next; tools: NAX and a >= 40 G... |
| `QA8_W8` | 0 | 1 | 0* | 0 | bit-changing | all | In `fast` for Qwen4-35B-A3B only (lane pf082m; other models: only when set by the user): prefill GEMMs of >= QA8_MIN rows on 8-bit weights (Qwen4-35B-A3B's dense linears) as int8 activations x the 8-bit codes (qa8_gemm W... |
| `MOE_QA8` | 0 | 0 | 1 | 0 | bit-changing | qwen moe, flash-next | OPT-IN: int8 activations for routed experts (QA8G) from MOE_QA8_MIN rows (needs QA8 on). Cost: 35B dKL +0.0004 / +0.0019, not significant (Studio P0) |
| `ANE_UNITS` | 0 | 0 | -1 | -2 | bit-changing | qwen dense | OPT-IN since 21 Nov: FFN units split onto the Neural Engine during prefill (fp16 there, rotated W8A8): N units, -2 = the `ane` preset's rule (27B: 32 on <= 12-core NAX GPUs, else 0), -1 = the old machine rule (26 on M4 /... |
| `INK_W8` | 0 | 2 | 0* | 0 | bit-changing | inkling | Inkling 2 Mini: 8-bit copies (symmetric int8, half scale per 64) for decode / verify steps: 1 attention projections, 2 head, 3 both. M6 B=1 2k decode 23.4 -> 25.0 tok/s with 2 (`fast`), 30.9 with 3 (16k 21.4 -> 22.7 / 27... |
| `DS_REPLAY` | 0 | 1 | 0* | 0 | bit-changing | deepseek | DeepSeek V4.1: decoder SWA bounded replay (arXiv 2609.19969 sec. 3.2.2; Pico CED), in `fast`: with DS_CONE, a prompt end that adds >= N rows (1 = the window, 128) runs the decoder half (layers 20..39) on its last N rows ... |
| `FN_ATTN_P16` | 0 | 0 | 1 | 0 | bit-changing | flash-next | Flash-Next attn_fn (decode / verify rows, QSA tiles): bf16 P instead of the hi/lo split (PPrec HiLo, the exact default since 22 Nov); on in `legacy` |
| `FN_ROUTER_BF16` | 0 | 0 | 1 | 0 | bit-changing | flash-next | Flash-Next prefill (>= FN_ROUTER_GEMM rows): bf16 router logits (the bf16 GEMM) instead of fp32 (split-K GEMM, fp32 out, as decode); on in `legacy` |

## correctness (119)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `KV8` | bit-changing | all | 1* | 0 | 1* | 1* | 8-bit KV values + a float scale per (slot, kv head); 0 = bf16 KV. In `fast`: no detectable cost on the 27B / 4B / 9B (P0 20-21 Nov); Gemma-4 31B median KL x1.8-2.0, so its rule keeps it off. Halves KV bytes (~2x the agent capacity); 8-stream decode -5 to -26% step time [default: on in `fast`; off in... |
| `KV4` | bit-changing | qwen dense | 0 | 0 | 0 | 0 | 4-bit KV (needs KV8; Qwen3.5 family with 256-dim heads), Hadamard-rotated |
| `KV4_ROT` | bit-changing | qwen dense | 3 | 3 | 3 | 3 | KV4 rotations: 1 K+q, 2 V, 3 both |
| `ATTN_IQ` | bit-changing | all | 1* | 0 | 1* | 1* | int8 queries in verify attention with KV8. In `fast`: no measurable cost (27B; a no-op on the 35B / 4B / 9B shapes) [default: on with KV8 (`fast`) unless KV4; off in `exact`] |
| `W4A8` | bit-changing | all | 0 | 0 | 0 | 1 | OPT-IN, not in any preset (21 Nov; user, 29 Nov: fast stays clean): int8 activations x 4/8-bit weights for 3..W4A8_MAX rows (weights flipped at load; QA8 / MOE_QA8 / PF8 need it). FAILS our D10 gate on every dense Qwen measured, the 27B included: 27B with fast + QA8=-1 (q27fleet 29 Nov, KV8, vs R0) ... |
| `FUSE_A8` | bit-changing | all | 3 | 3 | 3 | 3 | fuse the W4A8 activation quantisation: 0 off, 1 silu_mul_a8, 3 also rmsnorm_a8 |
| `QA8` | bit-changing | all | 0 | 0 | 0 | -1 | OPT-IN, not in any preset: int8-activation prefill GEMM on packed 4-bit weights (>= QA8_MIN rows; needs W4A8=1): 1 force, -1 where it applies (NAX, not Flash-Next, not with PF8=1), 0 off. FAILS D10 on the 27B (with W4A8, see W4A8). Cost: 27B dKL +0.013-0.016; 4B / 9B 4-bit fail D10 (x2.5-3.0); Gemma... |
| `PF8` | bit-changing | all | 0 | 0 | 0 | -1 | OPT-IN, never automatic since 21 Nov: rotated int8 prefill GEMM with int8 weight copies (needs W4A8=1): 1 force, -1 the old room rule (server: by KV room, off where QA8 is on, off for Flash-Next; tools: NAX and a >= 40 GiB budget), 0 off. Cost: 9B 8-bit fails D10 (median x3.3, M5 Pro). Gain: prefill... |
| `GG_WH` | bit-changing | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): GGUF_NATIVE Q4_K / Q5_K expert GEMMs (gg_gqmm_nax) of >= this many gathered rows stage the weights dequantised to half (w = a * code - b, rounded) and run one matmul per K slice with no per-run fp32 epilogue, as Splash's and llama.cpp's staged tiles do; 0 = off. Changes bit... |
| `GG_A8` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN (lane pf082m): GGUF_NATIVE expert GEMMs (gg_gqmm_nax) of >= this many gathered rows take int8 activations (one scale per row per 32 values, quantised while staged) on the integer tensor path; 0 = off. Not in any preset until it passes D10 |
| `QA8_W8` | bit-changing | all | 0* | 0 | 1 | 0* | In `fast` for Qwen4-35B-A3B only (lane pf082m; other models: only when set by the user): prefill GEMMs of >= QA8_MIN rows on 8-bit weights (Qwen4-35B-A3B's dense linears) as int8 activations x the 8-bit codes (qa8_gemm W8; one activation scale per row per 64-group). Cost (D10 vs the build's exact du... |
| `QA8_G32` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN (lane pf082m): QA8 / QA8_W8 quantise activations with two int8 scales per 64-group (codes 0-7 and 8-15 of each 16-run) instead of one. Not in any preset until it passes D10 |
| `QA8_SKIP` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN search knob (lane pf082m): linears kept on bf16 activations where QA8 would take them, a mask: 1 in_proj (qkv / GDN in), 2 out_proj, 4 gate_up, 8 down, 16 lm_head; 0 none |
| `QA8_SKIP_EDGE` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN search knob (lane pf082m): the first and last N layers keep bf16 activations everywhere under QA8; 0 none |
| `MOE_QA8` | bit-changing | qwen moe, flash-next | 0 | 0 | 0 | 1 | OPT-IN: int8 activations for routed experts (QA8G) from MOE_QA8_MIN rows (needs QA8 on). Cost: 35B dKL +0.0004 / +0.0019, not significant (Studio P0) |
| `STATE_BF16` | bit-changing | all | 0 | 0 | 0 | 0 | GDN recurrent state in bf16 instead of fp32 (not lossless) |
| `ANE_UNITS` | bit-changing | qwen dense | 0 | 0 | 0 | -1 | OPT-IN since 21 Nov: FFN units split onto the Neural Engine during prefill (fp16 there, rotated W8A8): N units, -2 = the `ane` preset's rule (27B: 32 on <= 12-core NAX GPUs, else 0), -1 = the old machine rule (26 on M4 / M4 Pro <= 20 cores without NAX, 20 on the 96 GB 30-core M3 Max 27B, 0 elsewhere... |
| `ANE_A8` | bit-changing | qwen dense | 1 | 1 | 1 | 1 | ANE split: int8 rotated activations for gate/up |
| `ANE_A8D` | bit-changing | qwen dense | 0 | 0 | 0 | 0 | ANE split: int8 activations for down too (overflows on the laptop) |
| `Q4_NATIVE56` | bit-changing | all | 0 | 0 | 0 | 0 | mixed-width linears: keep native 5/6 bits instead of widening to 8 (both exact) |
| `QSA` | bit-changing | flash-next | 1 | 1 | 1 | 1 | Flash-Next QSA sparse-attention indexer (0: every attention layer dense) |
| `LOOP` | bit-changing | all | - | - | - | - | Flash-Next recurrent-depth (looped) adapter: a directory with loop_adapter_mlx.safetensors + loop_adapter_mlx.json (the mlx_serve_looped_qwen4_exp_v1 sidecar, pre-folded for its num_passes T). The core layers run T times, each extra pass on its own KV / QSA / GDN state, with the adapter's entry, mix... |
| `QSA_INDEXER_BUDGET` | bit-changing | flash-next | 0 | 0 | 0 | 0 | Flash-Next QSA token budget (0: checkpoint, 2048/4096/8192: override). Larger budgets allocate extra GPU scratch beyond the memory plan |
| `LOAD_QUANT` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN, LOSSY vs the checkpoint, in no preset (loaders lane 28 Nov): quantise every bf16 linear / embedding of the text model at load to MLX affine at this many bits, group 64 (4 or 8; 2, 3, 5, 6 load through the mixed-width path), with MLX's own rule (src/formats/affine.h: the bytes mlx_vlm's conve... |
| `GGUF_NATIVE` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN (gap-gguf lane, 12 Dec; ops D5a): Qwen4 GGUF (qwen4exp) loads keep the routed experts in their stored GGUF blocks (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) and run them on native block kernels (kernels/moe/moe_gg.metal) instead of dequantising and re-quantising them to MLX affine at load. Steps of <= ... |
| `GGUF_MID_BITS` | bit-changing | all | 0 | 0 | 0 | 0 | Qwen4 GGUF (qwen4exp) loads: the MLX affine width for 5-bit GGUF types (Q5_K, Q5_0, Q5_1). 0 (default) or 8: never below the source's precision (Unsloth UD-Q4_K_S stores every routed expert down_proj as Q5_K on purpose). 4: opt-in for tight memory (the 32 GB Macs), ~5 GiB less on the 35B-A3B at a fi... |
| `INK_W8` | bit-changing | inkling | 0* | 0 | 2 | 0* | Inkling 2 Mini: 8-bit copies (symmetric int8, half scale per 64) for decode / verify steps: 1 attention projections, 2 head, 3 both. M6 B=1 2k decode 23.4 -> 25.0 tok/s with 2 (`fast`), 30.9 with 3 (16k 21.4 -> 22.7 / 27.6). Cost on ink1400 (paired vs exact): head dKL +0.00003 [+0.00001, +0.00005] (... |
| `INK_CLASS` | bit-changing | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini: route linears per row class (the leading decode / verify rows of a step on the row kernels, a prefill chunk on its GEMM), so a decode row beside another request's chunk computes what it computes alone; 0 = the old whole-step route by total rows (served replies then depend on arrival ... |
| `INK_PF_PLAN` | bit-changing | inkling | 1 | 1 | 1 | 1 | ink_server: a request's prefill chunks are min(left, prefill_rows) rows whatever else shares the step; 0 = the old rule (a chunk shrinks to the step's leftover rows, so chunk boundaries depend on the other requests). Read in tools/ink_server.mm |
| `INK_SPLIT` | bit-changing | inkling | 64 | 64 | 64 | 64 | Inkling 2 Mini: keys per split of the split-K decode attention (a multiple of 32). A row's splits depend only on its own position, so any fixed value is batch-invariant, but another value changes the combine order: re-gate. Read in models/inkling/model.h |
| `INK_ATTN` | bit-changing | inkling | - | - | - | - | Inkling 2 Mini prefill attention: unset = the NAX tiles on GPUs with neural accelerators; "tile" = the f32 simdgroup tiles (other bits). Read in models/inkling/model.h |
| `INK_QHL` | bit-changing | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini NAX prefill attention: 1 = q split into high + low bf16 halves (the f32 q's bits); 0 = rounds q to bf16 (the approximation, +5% prefill; not in any preset; max logit error 0.54 on the 8k check). Read in models/inkling/model.h |
| `INK_HEAD_NAX` | bit-changing | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini: the head of row-class rows past INK_ROWK on the NAX bf16 GEMM with an f32 destination (kernels/model/inkling_head.metal), as those rows' linears are; 0 = the fixed-order ink_mv16 head at every row count. Same operands, f32 sums in another order: ink_test headcmp on the real checkpoin... |
| `INK_TU` | bit-changing | inkling | 0* | 0* | 0* | 0* | Inkling 2 Mini: the routed experts of every row-class step (decode rows, verify blocks, a prompt's last <= 8 rows) on the tensor units, sorted by expert (kernels/model/inkling_tu.metal: oMLX's gather_db tiles, plan pinned by INK_TU_BM), instead of the grouped GEMV ink_ggv. Exact weights (NVFP4 bf16(... |
| `INK_GGV` | bit-changing | inkling | 42 | 42 | 42 | 42 | Inkling 2 Mini routed experts on row-class steps: NSG * 10 + IT of the grouped expert GEMV (ink_ggv); 0 = MLX's per-pair gathered qmv (other bits). Read in models/inkling/model.h |
| `INK_GGV_CV` | bit-changing | inkling | 16 | 16 | 16 | 16 | Inkling 2 Mini grouped expert GEMV: values per lane chunk, 16 or 8 (8 = MLX's lane shape: other bits, no faster). Read in models/inkling/model.h |
| `INK_DSPARK` | bit-changing | inkling | 0 | 0 | 0 | 0 | ink_server: draft with the checkpoint's DSpark head (mtp.safetensors) and verify on the target (drafted == plain). Read in tools/ink_server.mm |
| `INK_DFLASH` | bit-changing | inkling | - | - | - | - | ink_server: draft with Inco AI's DFlash2 draft for Inkling (incoai/Inkling-2-Mini-DFlash2) from this directory instead of DSpark, in the same drafted rounds (depth controller, INK_SPEC_ROWS, INK_DSPARK_K), verified on the target (drafted == plain); implies drafting. Read in tools/ink_server.mm, mode... |
| `INK_DFLASH_BITS` | bit-changing | inkling | 8* | 8* | 8* | 8* | ink_server with INK_DFLASH: 8 (default) = 8-bit copies of the DFlash2 draft's linears (int8, a half scale per 64), read by steps of <= 16 rows (the drafter's blocks of 1-2 sequences and decode-step context updates); wider steps keep bf16. Drafts only; 16 = bf16 only. Read in models/inkling/dflash.h ... |
| `INK_DVOCAB` | bit-changing | inkling | 16384* | 16384* | 16384* | 16384* | ink_server with INK_DSPARK or INK_DFLASH: the drafter scores only the first N ids of models/inkling/dvocab.h's frequency ranking (+ the special tail), from compacted head / fold copies (Q4, IDEAS #9); 0 = the full 200,058-id vocabulary (16,450 ids at the default). Drafter-only: a target token outsid... |
| `INK_VERIFY_ROWK` | bit-changing | inkling | 1* | 1* | 1* | 1* | Inkling 2 Mini: a drafted step (verify rows present) of at most INK_ROWK row-class sequences runs on the fixed-order row kernels whatever its row count, as plain steps of that many decoders do (drafted == plain at any INK_SPEC_ROWS); 0 = route by rows (a verify step past INK_ROWK rows leaves the row... |
| `QSA_DENSE` | bit-changing | flash-next | 0 | 0 | 0 | 0 | Flash-Next: every row attends densely (deviation from the model's rule; A/B and timing) |
| `FN_ALLOW_LONG` | bit-changing | flash-next | 0 | 0 | 0 | 0 | Flash-Next: allow contexts past the trained length |
| `NAX_GPU` | bit-changing | all | 1* | 1* | 1* | 1* | force the NAX (M5+) or no-NAX code paths [default: the GPU's Apple10 family (neural accelerators)] |
| `MOE_DEDUP` | bit-changing | qwen moe, flash-next | 1 | 1 | 1 | 1 | MoE: deduplicate repeated expert rows |
| `PREFIX_ANY` | bit-changing | all | 1 | 1 | 1 | 1 | stateless models resume at any trie node |
| `CLAMP_MAX_TOKENS` | bit-changing | all | 1 | 1 | 1 | 1 | clamp a request's max_tokens to the context limit |
| `SPEC_SAMPLE` | bit-changing | qwen dense (dflash2) | 1 | 1 | 1 | 1 | speculative sampling for sampled requests (exact up to top-k candidates) |
| `SPEC_TOPK` | bit-changing | qwen dense (dflash2) | 64 | 64 | 64 | 64 | speculative sampling candidates per row: 64, or 16 (16 also when the vocabulary is too wide) |
| `VISION` | bit-changing | all | 0 | 0 | 0 | 0 | the server will take image requests (reserves VISION_MARGIN_GIB) |
| `DRAFT` | bit-changing | qwen dense (dflash2) | - | - | - | - | DFlash2 drafter checkpoint directory, or "mtp" for the model's MTP head |
| `MTP` | bit-changing | all | 0 | 0 | 0 | 0 | Flash-Next: load the checkpoint's MTP head as the drafter |
| `MTP_FOLD` | bit-changing | flash-next, qwen4-35b | 1 | 1 | 1 | 1 | MTP: fold the head's norms into its weights |
| `RING8` | bit-changing | qwen dense (dflash2) | 1 | 1 | 1 | 1 | 8-bit drafter context rings |
| `DRAFT_BITS` | bit-changing | qwen dense (dflash2) | 4 | 4 | 4 | 4 | drafter linears' bits (4 or 8) |
| `DRAFT_VOCAB` | bit-changing | qwen dense (dflash2) | 0* | 0* | 0* | 0* | drafter head restricted to the first N vocabulary rows (0 off) [default: 98304 for the 248320-token Qwen vocabulary (22 Nov), else 0] |
| `COPY_DRAFT` | bit-changing | qwen dense (dflash2) | 1 | 1 | 1 | 1 | context-copy drafts |
| `COPY_DF` | bit-changing | qwen dense (dflash2) | 16* | 16* | 16* | 16* | DFlash2: verify a context-copy chain (n-gram COPY_NG) in place of the drafter's chain, in the same rows, when the sequence's last COPY_DF tokens also occurred earlier and the copy fills the block and copy cycles at that match length have committed more than the drafter's recent chains (CopyPolicy) (... |
| `DS_A8` | bit-changing | deepseek | 0 | 0 | 0 | 0 | OPT-IN, DeepSeek V4.1: int8-activation expert GEMMs from this many rows (0 off; measured at 256). Cost: KL level with exact on the 7-position P0 set (9.3e-4 vs 9.9e-4 mean, one prompt); gain: served prefill +11-13% (with DS_A8D) |
| `DS_A8D` | bit-changing | deepseek | 0 | 0 | 0 | 0 | OPT-IN, DeepSeek V4.1: int8 activations for the down projection too, from this many rows (measured at 256 with DS_A8) |
| `DS_CED` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: compressed-cache prefill (CED; never cacheable). A separate named option: not in `fast` |
| `DS_REPLAY` | bit-changing | deepseek | 0* | 0 | 1 | 0* | DeepSeek V4.1: decoder SWA bounded replay (arXiv 2609.19969 sec. 3.2.2; Pico CED), in `fast`: with DS_CONE, a prompt end that adds >= N rows (1 = the window, 128) runs the decoder half (layers 20..39) on its last N rows only, each decoder layer's window cut at the replay start; shorter turns continu... |
| `DS_ATTN_NAX` | bit-changing | deepseek | 0 | 0 | 0 | 0 | OPT-IN since 21 Nov (was 16): DeepSeek V4.1 NAX sparse attention (fp16 P) from this many rows (0 off). Cost not measured (PLAN §4 #15) |
| `DS_ATTN_PLO` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: hi/lo split of P in the NAX attention (closer to fp32) |
| `DS_LMQA` | bit-changing | deepseek | 16 | 16 | 16 | 16 | DeepSeek V4.1: sequences with at most this many rows in a step attend through ops::LatentMqaDecode (split-K fp32, deterministic; window read in place); 0 = ds_attn3 |
| `DS_MHC_WIDE` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 (default since 22 Nov, s9 gate): ds_mhc_pre with 1024 threads (collapse + norm 4x wider; the norm's fp32 sum in a new fixed order). M5 Ultra: 22 us a call at 256 threads, 13 of them the collapse + norm |
| `DS_MHC_FUSED` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1: hyper-connection boundary in two launches (mixes split over the streams, collapse + norm fused) and combine + expand fused; 0 = ds_hc_mix / collapse / norm |
| `DS_MID_DEC` | bit-changing | deepseek | 8 | 8 | 8 | 8 | DeepSeek V4.1: DS_ROWS above 8 applies only to decode-shaped steps, in which every sequence has at most this many rows; a prompt chunk of 9..32 rows keeps the prefill kernels and its bits. 0 = by the step's total rows |
| `DS_ROWS` | bit-changing | deepseek | 32 | 32 | 32 | 32 | DeepSeek V4.1 (default 32 since 23 Nov, rw1 / rw2 / rw4 and the g35 gate; it was 8): steps of at most this many rows (<= 32; above 8 only decode-shaped steps, DS_MID_DEC; the 8-row instances tile the rows, same per-row bits) run the decode row kernels for MXFP8 / bf16 projections, wo_a, router and h... |
| `DS_QAT` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: opt-in QAT activation rounding (FP8 linear / expert inputs, FP8 window key, FP4 compressed KV and indexer q/k); costs ~1.3 ms/step at B=1 16k and is further from both references than bf16 activations over 2,047 positions (KL 6.1e-3 vs 4.8e-3 to fakequant-on). exact = bf16 activations ... |
| `DS_INDEX_DEC` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1: indexer scores of decode rows (< DS_INDEX_GEMM_ROWS) through ds_index_dec (fp32, fixed order); 0 = ds_index_score |
| `DS_CONE` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1: exact prefill cone (the decoder half of a prompt chunk on its last window + 19 x 127 rows only). Default since 21 Nov 23:00: last-position logits bit-identical to every row at 4k / 8k / 16k / 64k, ds_attn3 and HL (c6b, c7, pfE vs pfF); prefill 16k 1,041 -> 1,785 tok/s; 0 = every row |
| `DS_CONE_SHRINK` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 (dsopt, 19 Dec; default since 0.8.1): with DS_CONE, the decoder half of a prompt-end chunk drops each item's first window - 1 rows before every layer after the midpoint (layer l keeps window + (layers - 1 - l) x (window - 1) rows; no drops after the first DSpark tap layer, so the taps ... |
| `DS_DSPARK` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 server: DSpark drafts (the checkpoint's mtp.0-2) for a greedy request decoding alone, verifying up to this many a round (0 off); output identical |
| `DS_MID_SNAP` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 server (packimg, 17 Dec): 1 = a prompt with images also cuts its prefill and keeps a snapshot at the start of its last user turn, so other questions on the same pack resume there (opt-in in 0.8.0: the cut changes an image prompt's bits and has no many-position KL gate yet); 0 (default)... |
| `DS_LIVE_REUSE` | bit-changing | deepseek | 64 | 64 | 64 | 64 | DeepSeek V4.1 server (ds-mac, 15 Dec; a count since copy drafts: only while at most this many requests are admitted, because with many agents the short resumed chunks cannot be packed): prefix reuse also from a cached sequence's live state (prompt + the reply it decoded) when that is a prefix of the... |
| `DS_DSPARK_SEQS` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 server with DS_DSPARK (ds-mac, 15 Dec): drafted rounds also when 2..this many greedy requests decode together and none prefills or waits: each drafts its own block and one verify step takes every request's anchor + drafts (all_rows items, decode-shaped, <= DS_ROWS rows in total, so eve... |
| `DS_COPY_DRAFT` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 server (ds-mac, 15 Dec): context-copy drafts beside DSpark: up to this many tokens that followed the longest recent earlier match (>= DS_COPY_MIN tokens) of the request's last tokens; a round takes them instead of DSpark's when there are more; verified the same way, so output identical... |
| `DS_VERIFY_ROWS` | bit-changing | deepseek | 8 | 8 | 8 | 8 | DeepSeek V4.1 (ds-mac, 15 Dec): a verify item (DSpark / copy drafts, all_rows) of up to this many rows counts as decode-shaped, so its rows take the row kernels as decode rows do (prompt chunks keep DS_MID_DEC). Above 8 only with deeper copy drafts; bits per row must equal plain decode (served --ref... |
| `DS_COPY_HYBRID` | bit-changing | deepseek | 0 | 0 | 0 | 0 | 2 (dsopt, 19 Dec): only while the request's copy acceptance EMA is >= 0.5, capped at copy_cap's depth, the tails feeding the EMA; DeepSeek V4.1 server, alone rounds (ds-mac): after DSpark's drafts, the copy continuation of the text plus those drafts (up to DS_VERIFY_ROWS rows in all); verified the s... |
| `DS_SPEC_SAMPLE` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 server (ds-mac): sampled requests (temperature > 0, no logits processing or logprobs) take DSpark / copy rounds with speculative sampling: a draft is accepted with probability p(d) under the plain sampler's distribution, a rejection draws from p without d; lossless in distribution, gre... |
| `DS_COPY_MIN` | bit-changing | deepseek | 3 | 3 | 3 | 3 | DeepSeek V4.1 server: the shortest match (tokens) DS_COPY_DRAFT copies from |
| `DS_DSPARK_MULTI_K` | bit-changing | deepseek | 3 | 3 | 3 | 3 | DeepSeek V4.1 server: drafts each request verifies in a drafted round of 2+ requests (DS_DSPARK_SEQS; fixed depth, capped so the step stays within DS_ROWS rows) |
| `DS_DSPARK_HEAD16` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 DSpark: the drafter's head (5 rows x 129,280) as a bf16 GEMM rather than the fp32 row kernels (drafts only; output unchanged) |
| `DS_DSPARK_TOP64` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 DSpark: the Markov bias on the head's top-64 candidates only (TF 1.3.2's form; drafts only, output unchanged). Off since 22 Nov: the checkpoint's rule biases the whole vocabulary (dr1: prose 0.63 -> 1.05 drafts accepted a round at K=5, code 2.54 -> 2.71) |
| `DS_DSPARK_AUTO` | bit-changing | deepseek | 3 | 3 | 3 | 3 | DeepSeek V4.1 DSpark (3 is the default since 24 Nov, ds1 served on tf133 prompts, 2 reps x 2 servers, 32 / 32 ref MATCH, against mode 2 KMAX 3: code 2k / 16k +3.0% / +6.5%, prose +0.8% / +0.6%): 3 = mode 2 with unmeasured depths priced from a prior round-time shape, start at 4, probes only within 2%... |
| `DS_ATTN_HL` | bit-changing | deepseek | 16 | 16 | 16 | 16 | DeepSeek V4.1: tensor-unit prefill attention with P as bf16 hi + lo (P25 HiLo, fp32-class: tools/ds_attn_test) from this many rows (0 = ds_attn3) |
| `DS_ROUTER_RANK` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: expert routing in rank form (ds_router_rank: the same picks, ranks counted in parallel). Off since 22 Nov: 58.8 us a call vs ds_router_topk 23.5 (s8 / s3b PROF_KERNELS, B=1 16k) |
| `DS_GPU_TOPK` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1: indexer top-k and candidate blocks on the GPU (the host's sets bit for bit, no mid-step flush); 0 = host partial_sort |
| `FN_ATTN_P16` | bit-changing | flash-next | 0 | 0 | 0 | 1 | Flash-Next attn_fn (decode / verify rows, QSA tiles): bf16 P instead of the hi/lo split (PPrec HiLo, the exact default since 22 Nov); on in `legacy` |
| `FN_ROUTER_BF16` | bit-changing | flash-next | 0 | 0 | 0 | 1 | Flash-Next prefill (>= FN_ROUTER_GEMM rows): bf16 router logits (the bf16 GEMM) instead of fp32 (split-K GEMM, fp32 out, as decode); on in `legacy` |
| `DS_CLASS` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek server (IDEAS #76): no mixed steps. A step holds either every decode row or ONE request's prompt chunk (requests take turns), cut where it is cut when the request is alone, so a reply does not depend on who else is being served; 0 = decode rows and prompt chunks share a step (the old rule: ... |
| `DS_CLASS_PACK` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek server with DS_CLASS: a prompt-chunk step also takes other prefilling requests' chunks, in turn order, each cut as when its request is alone, each > max(32, DS_GATHER_ROWS) = 64 rows (alone, a chunk of <= 64 rows runs the routed experts on the gather GEMVs; packed it would run the expert GE... |
| `FN_GDN_PIPE` | bit-changing | flash-next | 0* | 0* | 0* | 0* | Flash-Next prefill (FN_GDN_PF steps): the Gated DeltaNet recurrence on oMLX 0.8.2's software-pipelined blocked-sequential kernel (kernels/model/gdn_pipe.metal: 8 lanes per value row, 12-token blocks). Same per-step fp32 math as gdn_step_r, another summation order of the two dots: output bits differ ... |
| `ROW_INV` | bit-changing | all | -1* | -1* | -1* | -1* | exact drafted == plain on MoE + drafter targets: every decode / verify row of a step of <= ROW_INV_ROWS rows computes what it computes alone. Attention rows on the one-row kernel (attn_gqa_row) with fixed ATTN_SPLIT_LEN-key splits from position 0 (a row's splits depend on its own position only); den... |
| `ROW_INV_ROWS` | bit-changing | all | 64 | 64 | 64 | 64 | ROW_INV: the most rows a step may have to keep the row-invariant routes (larger steps, i.e. prefill chunks, take the prefill kernels) |
| `ROW_INV_MOE` | bit-changing | all | 2 | 2 | 2 | 2 | ROW_INV MoE route: 1 = the strict four-launch kernels (kernels/moe/moe_x.metal: one row on the fold, 2..64 rows on the unique-expert path); 2 = the sorted tensor-unit path (moe_sort + omg_gqmm, router per-row GEMV, shared experts tile-major on wxa16t) for every ROW_INV step, one row included |
| `ROW_INV_ATTN` | bit-changing | all | 1 | 1 | 1 | 1 | ROW_INV attention: 0 = every row on attn_gqa_row (one KV read per row); 1 = sequences of <= NAX_ROWS rows (decode rows included) on attn_paged_nax (tensor tiles, the KV read once per sequence), longer runs on attn_gqa_row; fixed ATTN_SPLIT_LEN splits either way |
| `ROW_CLASS` | bit-changing | all | 0* | 0* | 0* | 0* | Qwen scheduler row classes (IDEAS #76, as DS_CLASS / G5_ROWCLASS): while sequences decode and prompts prefill, steps alternate between every decode / verify row and ONE prompt's chunk, cut as when the request is alone (the alone budget; MID_SNAP as alone), so with ROW_INV a reply does not depend on ... |
| `DF_TAP` | bit-changing | all | 3 | 3 | 3 | 3 | Qwen4 target (hyper-connection streams) feeding a DFlash2 drafter: the 2,048-wide tap after target layer i. 3 (default) the next layer's attention read (RadixArk's Qwen4 DFlash2: 5.18 tokens per cycle on the M5 Pro, where 0 the mean of the streams gave 2.69, 1 their sum, 2 stream 0 2.19, 4 the final... |
| `ATTN_HILO` | bit-changing | all | 0 | 0 | 0 | 0 | bf16-KV verify / chunk attention (attn_mpp, attn_shared): 1 = P as bf16 hi + lo (two P V matmuls), 3 = also q as hi + lo (two S matmuls); IDEAS #13/#35, opt-in until measured |
| `DS_X3_EXPERTS` | bit-changing | deepseek | - | - | - | - | DeepSeek: the routed experts from the EXL3 pack in this directory (e.g. Mia-AiLab's 1214 pack), every other tensor from the model folder (e.g. the oQ4e: the release's own spine); with DS_ENGRAM_FP8 this is the form the pack's KL panel measured (ds-256) |
| `DS_ENGRAM_FP8` | bit-changing | deepseek | - | - | - | - | DeepSeek: Engram rows from the release's FP8 tables in this directory (its safetensors with layers.N.engram.embed.weight F8_E4M3 and .scale F8_E8M0, e.g. the release's shards 47 / 48) instead of the checkpoint's 4-bit tables: the release's own values (E4M3 x 2^e is exact in bf16), 2 reads a row inst... |
| `LMQA_PF_MIN` | bit-changing | deepseek | 1073741824 | 1073741824 | 1073741824 | 1073741824 | LatentMqaDecode: rows from which LMQA_PF_C / LMQA_PF_NAX / LMQA_PF_HG apply (test arms; default off) |
| `LMQA_PF_C` | bit-changing | deepseek | 0 | 0 | 0 | 0 | LatentMqaDecode: key chunk of prefill-sized steps (0 = the shape's chunk) |
| `LMQA_PF_NAX` | bit-changing | deepseek | 0 | 0 | 0 | 0 | LatentMqaDecode: the NAX path on prefill-sized steps |
| `FN_LOOKAHEAD` | bit-changing | flash-next | 1* | 1* | 1* | 1* | Flash-Next on Metal (fn-look): X1_PICK=1 + X1_LOOK=1, the GPU pick ring and lookahead for greedy no-grammar decode rows (no drafter); the same picks and bits; 0 = opt out, wait for every step [default: default 1 since fn28 (28 Nov; same bits: served --ref MATCH, single-user exact decode +4.6% / +3.7... |
| `X1_PICK` | bit-changing | all | 0 | 0 | 0 | 0 | StepPipeline (refactor X1, stage 2): a greedy row without a grammar or logit processing takes its token from the GPU's pick ring (row_pick: the host argmax's rule, lowest index on ties) instead of a host argmax over the logits, and a lone decode row's token is fed from the previous step's pick on th... |
| `X1_LOOK` | bit-changing | all | 0 | 0 | 0 | 0 | StepPipeline (refactor X1, stage 3; needs X1_PICK=1 and no drafter): while every running request decodes greedily with no grammar, logit processing or logprobs and nothing waits, step n+1 (tokens fed from step n's picks on the GPU) is recorded and submitted before step n's picks are read. Drains (wa... |
| `NC_KV8` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN for KV capacity, in no preset (18 Dec, coordinator; same on Mac and Spark): int8 K/V + a scale per position (MQA, one KV head), 12 -> 7.3 KB a token (with NC_IXQ=2: 5.2). FAILS formal D10 (gate/criteria.verdict; R0 = the 4c87db7-line exact, R1 = 3c8651a exact, blocks of 64): median leg at 32k... |
| `NC_IXQ` | bit-changing | all | 0 | 0 | 0 | 0 | NemoChonk DSA indexer key cache: 0 f32, 1 bf16, 2 int8 + scale. IXQ=2 is an OPT-IN for KV capacity, in no preset (12 -> 8.6 KB a token): FAILS formal D10 on the median leg at 32k (ratio 1.12, UB 1.30); 8k (floor) and image-long (UB 1.12) pass; mean / p99 / flip legs pass. IXQ=1 (bf16 keys, 12 -> 10 ... |
| `NC_W8` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN, in no preset: MXFP8 copies of the bf16 linears for steps of <= 8 rows (1: the checkpoint's 1x32 scales; 2: also GDP / latent with computed scales). FAILS D10: 1,900-token decode KL 0.00285 / 0.00466 vs floor 0.00075 (Mac and Spark agree). Gain: one-row decode 48 -> 62 / 67 tok/s (Studio) |
| `NC_MOE_PERPAIR` | bit-changing | all | 0 | 0 | 0 | 0 | NemoChonk: 1 = routed experts per pair everywhere (no grouping); same bits |
| `NC_ROW_MAX` | bit-changing | all | 16 | 16 | 16 | 16 | NemoChonk (Mac): bf16 linears of 9..N-row steps on the fixed-order row kernel instead of MLX's GEMM (D16 reorder, KL-gated). B=16 254 -> 282 tok/s; 8 = the old route |
| `NC_SORT_MIN` | bit-changing | all | 17 | 17 | 17 | 17 | NemoChonk (Mac, NAX): steps of >= N rows run routed experts sorted by expert on MLX's gather_qmm (D16 reorder, KL-gated); 4k prefill 1,125 -> 2,919 tok/s |
| `NC_GDP_CHUNK` | bit-changing | all | 0 | 0 | 0 | 0 | NemoChonk (Mac): prefill GDP scan (steps of >= 32 rows, no tape) in the chunked WY form (nc_gdpc_prep: every chunk in parallel; nc_gdpc_scan: chunks in order); value TC * 10 + RS (TC 4 / 8 tokens a chunk, RS 1 / 2 / 4 threadgroups over the value rows), 0 = nc_gdp_scan. A REORDER: D16-gated, opt-in u... |
| `NC_FUSE` | bit-changing | all | 1 | 1 | 1 | 1 | NemoChonk (Mac): fuse each wide-residual write with the next reads; same bits |
| `NC_MOE_MMA` | bit-changing | all | 1 | 1 | 1 | 1 | NemoChonk (Spark): prefill-row routed experts on the tensor cores (k_xmma: bf16 mma of the exactly dequantised MXFP4 weights, f32 sums in another order; a reorder, KL-gated). 0 = per-pair GEMV |
| `NC_MOE_MMA_DECODE_MIN` | bit-changing | all | 160 | 160 | 160 | 160 | NemoChonk (Spark): a step whose decode rows carry at least this many expert pairs (160 = 16 decoders) runs them on the tensor-core experts too (k_xmma: a reorder, through the formal D10 gate 18 Dec; never in a verify step); 0 = decode rows always on the per-pair arithmetic |

## perf (291)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `GG_DEC_OLD` | bit-changing? | all | 0 | 0 | 0 | 0 | A/B only (lane pf082m): GGUF_NATIVE expert GEMMs with the old staging decode (codes through half, IQ4_XS codebook in fp32) instead of int8 codes straight from the blocks; the same codes, scales and bits |
| `GG_LIVE` | bit-changing? | all | 1 | 1 | 1 | 1 | GGUF_NATIVE 32-row expert tiles (gg_gqmm_nax) that hold <= 16 live rows run as 16-row matmuls (Splash's live-row tiles; lane pf082m, 22 Dec): same bits (served --ref MATCH on Q4_K_M and IQ4_XS), +2.6-4.8% prefill (M6 IQ4_XS 16k 1,361 -> 1,400 GPU tok/s); 0 = every tile 32 rows |
| `GG_SG` | bit-changing? | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): GGUF_NATIVE expert GEMMs on per-simdgroup staged tiles (each simdgroup decodes its own 32 columns' int8 codes into its own double-buffered stage, activations read from device memory: Splash's layout in the exact arithmetic); byte-compare before any default |
| `GG_PF` | bit-changing? | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): GGUF_NATIVE 32-row expert GEMMs load the next K slice's raw Q4_K / Q5_K / IQ4_XS bytes into registers before the current slice's matmuls (Splash's payload prefetch) and decode them from there: the same bytes and expressions; byte-compare before any default |
| `GG_LIVE64` | bit-changing? | all | 16 | 16 | 16 | 16 | GGUF_NATIVE expert GEMMs (NAX GPUs) on 64-row tiles from this many rows an expert (mean; 0 = off), overriding GGUF_NATIVE_NAX=32, with GG_LIVE's live-row dispatch (16 / 32 / 64-row matmuls): each expert's weights read once for up to 64 rows. Same bits (byte-compared at chunks 1-1536 and B = 1 / 16).... |
| `GG_NOGATHER` | bit-changing? | all | 1 | 1 | 1 | 1 | GGUF_NATIVE expert gate/up GEMMs on NAX GPUs read the token rows in place through the sorted row map (no moe_gather copy); other paths gather first as before. Same rows and arithmetic, byte-compared |
| `GG_LIVE128` | bit-changing? | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): GGUF_NATIVE Q4_K / Q5_K / IQ4_XS expert GEMMs on 128 x 128 tiles from this many rows an expert (mean; 0 = off) where GG_LIVE64 picked 64, live-row ladder 16 / 32 / 64 / 128 (2,048-row prefill steps). Same bits expected; byte legs decide |
| `HC_INJN_REG` | bit-changing? | flash-next | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): Qwen4 prefill hc_inject_norm keeps each thread's updated stream values in registers for the normalised store (one read of the stream instead of two); same values and arithmetic, byte legs decide |
| `QA8_W8_Q1` | bit-changing? | all | 0 | 0 | 0 | 0 | QA8_W8: the older 2-values-a-lane activation quantiser (A/B only: the same bytes as the default 8-values-a-lane one) |
| `LOAD_PREFETCH` | bit-changing? | all | 3 | 3 | 3 | 3 | converted loads (LOAD_QUANT): worker threads converting linears ahead of the loader (read + dequantise + quantise overlap the GPU copies); 0 = convert on the loader's thread. Same bytes either way (weights_test --hash) |
| `LOAD_PREFETCH_GIB` | bit-changing? | all | 4 | 4 | 4 | 4 | converted loads: most converted-but-unread output the prefetch workers may hold (GiB) |
| `GGUF_NATIVE_NAX` | bit-changing? | all | 1 | 1 | 1 | 1 | GGUF_NATIVE prefill (steps over GGUF_NATIVE_ROWS rows) on GPUs with neural accelerators: 1 (auto) = gg_gqmm_nax with 64-row tiles when the step averages >= 64 rows an expert (GGUF types; NVFP4 from 16), 32 from 4, else 16 (64 from 16 rows before q4opt, 19 Dec; 64 from 64 since pf082m, 21 Dec); 16 / ... |
| `GGUF_NATIVE_UROWS` | bit-changing? | all | 0 | 0 | 0 | 0 | GGUF_NATIVE (default 0 = off: slower than the sorted NAX GEMM's 16-row tiles on both machines, 16-64 rows: Studio 25.6 / 41.1 / 71.4 ms against 22.4 / 28.2 / 36.6, M6 79.8 / 138.1 / 254.6 against 69.3 / 103.3 / 154.1, ggf-bench-*-12 runs 1435 / 1436): steps over GGUF_NATIVE_ROWS and up to this many ... |
| `NVFP4_ROWHDR` | bit-changing? | all | 0 | 0 | 0 | 0 | NVFP4 routed experts read natively (ModelOpt checkpoints, Basalt packs): 0 (default since 17 Dec, lane basalt) = type-101 rows; 1 = type-100 rows, each with a 16-byte header holding its weight_scale_2; type-101 = rows without the header and the scales in one fp32 table per stack (one entry per exper... |
| `GGUF_NAX_REG` | bit-changing? | all | 1* | 1* | 1* | 1* | GGUF_NATIVE prefill on NAX GPUs (gg_gqmm_nax): the epilogue's per-element index lists sized to the tile's destination capacity with unrolled loops (registers), instead of 128-entry arrays with runtime-bounded loops (stack memory). Same arithmetic, same bits (q4opt, 19 Dec) [default: 1 (q4opt, 19 Dec... |
| `GGUF_NAX_TILE` | bit-changing? | all | 2* | 2* | 2* | 2* | GGUF_NATIVE prefill on NAX GPUs: 0 = 64 outputs a tile on 4 simdgroups (K slices of 128), 1 = 128 outputs on 8 simdgroups (K slices of 64), 2 = 128 for Q4_K / Q5_K / IQ4_XS and 64 for the other types, on 32- and 64-row tiles (16-row tiles are always 64 wide). Same bytes either way [default: 2 (auto,... |
| `GGUF_NATIVE_ROWS` | bit-changing? | all | 8 | 8 | 8 | 8 | GGUF_NATIVE: steps of up to this many rows run the decode-sized launches (moe_gg_*), larger steps the sorted path (gg_gqmm / gg_gqmm_nax). 8: at 5-8 rows the sorted path's mostly empty tiles cost 2x on the M6 (ggf-bench-iq4-m62-6) |
| `INK_ROWK` | bit-changing? | inkling | 8 | 8 | 8 | 8 | Inkling 2 Mini: the most row-class rows the row kernels take (above it the grouped expert GEMV / GEMM route); 0 = no limit. ink_test bench sweeps it. Read in models/inkling/model.h |
| `INK_TU_BM` | bit-changing? | inkling | 64 | 64 | 64 | 64 | Inkling 2 Mini INK_TU: rows per expert tile (32, 64 or 128: one, two or four row simdgroups, which also share the weight-tile dequantization; the 16-row fragments without rows are skipped). Same bits at every value (a row's K order does not depend on the tile). Default 64: M5 Pro B=1 2k 32.3 ms a st... |
| `INK_TU_PLAN` | bit-changing? | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini INK_TU: the pair sort and the tile list in one deterministic dispatch (ink_tu_plan); 0 = moe_sort + omg_tiles (two dispatches; row order inside an expert from atomics). Same bits either way (a row's output does not depend on its place in the tile). Read in models/inkling/model.h |
| `INK_GGV1` | same-bits | inkling | 41 | 41 | 41 | 41 | Inkling 2 Mini: the grouped expert GEMV's config for a one-row step (same bits as INK_GGV's). Read in models/inkling/model.h |
| `INK_GGV_PM` | same-bits | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini grouped expert GEMV: instantiate for the step's most pairs per expert (1/2/4/8; same bits, fewer live registers); 0 forces 8. Read in models/inkling/model.h |
| `INK_GQMV` | bit-changing? | inkling | 0 | 0 | 0 | 0 | Inkling 2 Mini: RPS * 10 + NSG of ink_gqmv (MLX's gathered qmv arithmetic with a compile-time K; bit-equal to it) where the MLX per-pair route runs; 0 = MLX's fp_gather_qmv. Read in models/inkling/model.h |
| `INK_MV_R16` | bit-changing? | inkling | 1* | 1* | 1* | 1* | Inkling 2 Mini bf16 / 8-bit row GEMV: 16 rows per threadgroup above 8 rows (one weight read for a 9-16-row step; the per-row expression is unchanged, so the same bits); 0 = 8 rows per threadgroup. Only steps of more than 8 row-class rows reach it (drafted steps with INK_SPEC_ROWS > 8, INK_ROWK above... |
| `INK_MVK` | bit-changing? | inkling | 0 | 0 | 0 | 0 | Inkling 2 Mini bf16 row GEMV: outputs per simdgroup of the compile-time-K variant (1, 2, 4); 0 = the runtime-K kernel (no gain measured on the M6). Read in models/inkling/model.h |
| `INK_GMIX` | same-bits | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini loop-gate mix: rows per threadgroup by step size (same bits); 0 keeps the 16-row form. Read in models/inkling/model.h |
| `INK_FUSE` | bit-changing? | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini: fold the previous layer's post-MLP conv into the next layer's first row kernel; 0 runs it alone. Read in models/inkling/model.h |
| `INK_LEVELS` | same-bits | inkling | 1 | 1 | 1 | 1 | Inkling 2 Mini: one concurrent encoder per step with dependency levels; 0 = the serial encoder (same bits). Read in models/inkling/model.h |
| `INK_DSPARK_K` | bit-changing? | inkling | 7 | 7 | 7 | 7 | ink_server: the most drafts per round with INK_DSPARK. Read in tools/ink_server.mm |
| `INK_SPEC_SAMPLED` | bit-changing? | inkling | 0 | 0 | 0 | 0 | ink_server with INK_DSPARK: sampled requests (temperature > 0, no logits processing) draft too; verification samples each row with the request's RNG and accepts a draft while it equals the sampled token, so a reply is byte-identical to the plain sampled reply with the same seed (P2, 28 Nov). 0 = gre... |
| `INK_SPEC_ROWS` | bit-changing? | inkling | 8* | 8* | 8* | 8* | ink_server: the step's verify-row budget (decoders + drafts) the scratch and tapes are sized for with INK_DSPARK. A drafted step of at most INK_ROWK sequences stays on the row kernels at any row count (INK_VERIFY_ROWK), so drafted == plain. M5 Pro quick64 8 x 4k drafted 92.7 -> 101.9 (exact) / 108.3... |
| `INK_SPEC_JOINT` | bit-changing? | inkling | 1 | 1 | 1 | 1 | ink_server: one draft-depth decision per step for all decoding requests, priced by the measured step time (IDEAS #50); 0 = the per-request controller. Read in tools/ink_server.mm |
| `INK_SPEC_MAXB` | bit-changing? | inkling | 8* | 8* | 8* | 8* | ink_server: no drafts while more than this many requests decode. Read in tools/ink_server.mm [default: 8 with INK_SPEC_JOINT, 2 without] |
| `INK_SPEC_MIXED` | bit-changing? | inkling | 0 | 0 | 0 | 0 | ink_server: let drafts ride in steps that carry a prefill chunk. Read in tools/ink_server.mm |
| `INK_SPEC_PRIOR` | bit-changing? | inkling | 1 | 1 | 1 | 1 | ink_server: a new request starts from the server-wide acceptance rate and probe interval; 0 = from 0.5 and 8. Read in tools/ink_server.mm |
| `INK_SPEC_GPROBE` | bit-changing? | inkling | 1 | 1 | 1 | 1 | ink_server: one draft-probe cadence per server; 0 = per request. Read in tools/ink_server.mm |
| `DS_LIVE_MIN` | bit-changing? | deepseek | 256 | 256 | 256 | 256 | DeepSeek V4.1 server, DS_LIVE_REUSE: a live resume only when it saves at least this many tokens over the prompt-end snapshot (a short reply re-prefills with the new turn in one packable chunk; a resume would leave an unpackable small one) |
| `DS_COPY_POLICY` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 server, copy drafts: 1 = take them when their expected accepted tokens (from the request's copy acceptance EMA) beat DSpark's at its depth; 0 = when there are more of them |
| `DS_COPY_DSPARK_P` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | DeepSeek V4.1 server, DS_COPY_POLICY 1: DSpark's acceptance per draft assumed in the comparison [default: 0.65] |
| `DS_COPY_P0` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | DeepSeek V4.1 server, DS_COPY_POLICY 1: a request's starting copy acceptance per token (its first copy rounds are capped at the depth where p^d >= 0.3) [default: 0.7] |
| `DS_DSPARK_BATCH` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 server, drafted rounds of 2+ requests (ds-mac, 15 Dec): every request's drafter pass in one command buffer, and the keeps + drafter ingests in another (one wait each instead of one per request); the same kernels and inputs, so the same drafts and output. 0 = one buffer per request |
| `DS_DSPARK_XQMV` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 DSpark (default since 22 Nov, with HEAD8 in dx1): the drafter's routed experts through ds_xplan + ds_xqmv (each picked expert read once for the block's rows) rather than one gather GEMV per (row, pick); drafts only, output unchanged |
| `DS_DSPARK_HEAD8` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 DSpark (default since 22 Nov; dx1: drafter 4.1 -> 3.5 ms, acceptance unchanged, prose 2k/16k +5/+6%): the drafter's head from an MXFP8 copy of the target head's first DS_DSPARK_VOCAB rows, made at load (half the bytes of bf16; drafts only, output unchanged) |
| `DS_DSPARK_MKFUSE` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek (default since 22 Nov, dp2 part b: with the other, the XQMV drafter 3.47 -> 3.38 ms a pass, code 16k fixed K=3 69.5 -> 70.3 tok/s, the same drafts and accepted histogram, tokens == plain) V4.1 DSpark: the Markov chain in W + 1 dispatches instead of 2W (each row's ds_markov_part threadgroups... |
| `DS_DSPARK_AUTO_KMAX` | bit-changing? | deepseek | 4 | 4 | 4 | 4 | DeepSeek V4.1 DSpark: the deepest depth DS_DSPARK_AUTO=2 / 3 tries (4 since 24 Nov with mode 3, dm1: KMAX 5 buys nothing on code or prose; mode 2 was best at 3 in dp3; 0 = no cap) |
| `DS_ROWS_U` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: ds_rows calls issue this many groups' weight loads ahead of their arithmetic (ds_rowsu, 2 or 4; other values: ds_rows); same bits |
| `DS_GQMV` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: routed-expert gather GEMVs (mxfp4, K 5120 / 2304) through ds_gqmv: MLX's fp_gather_qmv[_fast] arithmetic with every load of a lane issued first (expected bit-equal; tools/ds_gqmv_test). Value = RPS*10 + NSG (rows a simdgroup, simdgroups a threadgroup), 1 = 42; 0 = MLX |
| `DS_ROWS_R1` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1: one-row ds_rows calls run the instance compiled for this many rows (1, 2, 4 or 8; the extra rows are skipped); same bits |
| `DS_DSPARK_MMA` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 DSpark (default 1 since 22 Nov, L4b; 1: activations staged as half in threadgroup memory; 2: ds_fq8 writes a half copy that ds_mm8h reads directly): the drafter's dense linears (wq_a, wq_b, wo_a, wo_b, shared experts, router, MXFP8 head) on matmul2d row tiles (kernels/model/dsv41_mma.m... |
| `DS_MMA_KSG` | bit-changing? | deepseek | 8 | 8 | 8 | 8 | DeepSeek V4.1 matmul2d row tiles: simdgroups a threadgroup splitting K (1, 2, 4 or 8) |
| `DS_WOA8` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 (default since 22 Nov, L4b; wo1 / sv15: bytes identical, plain 16k B=1 21.92 -> 20.79 ms): attn.wo_a, stored bf16 by oQ4e but exactly the release checkpoint's E4M3 x E8M0 32x32 values, re-encoded at load as MXFP8 (round-trip checked per value, any miss keeps bf16) for the decode / veri... |
| `DS_EARLY` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1 DSpark (default since 22 Nov, L4b; el1 / sv16: +3-6% drafted): drafts behind the verify (TF #3404): a verify commits its head and picks without waiting, and the next command buffer, encoded while it runs, holds ds_early_accept, the drafter ingest of the k + 1 verify rows and the next r... |
| `DS_ROWS_MC` | same-bits | deepseek | 2 | 2 | 2 | 2 | DeepSeek V4.1 (default 2 since 22 Nov, ab1 gate): multi-row (2..8) row-kernel calls compute this many columns a lane group (ds_rowsc, 2 or 4; other values: ds_rows); same bits as a one-row call |
| `DS_ROWS_T` | bit-changing? | deepseek | 7 | 7 | 7 | 7 | DeepSeek V4.1 (default 7 since 23 Nov, rt1: DSpark K4 code 2k 78 -> 86.5 tok/s, K5 76.6 -> 86.7; 0 of 29,381 tile calls differ under DS_ROWS_TCHK): multi-row row-kernel calls of DS_ROWS_T_MIN or more rows on 8x8 simdgroup_float8x8 tiles (kernels/model/dsv41_rowst.metal ds_rowst), the one-row kernels... |
| `DS_ROWS_T_MIN` | bit-changing? | deepseek | 4 | 4 | 4 | 4 | DeepSeek V4.1 DS_ROWS_T: the fewest rows a call takes the tiles (default 4: the Ultra unit test has them behind ds_rowsc at 2-3 rows, ahead from 4; rt1 K3 = 4 rows +5.8% in situ) |
| `DS_ROWS_MCB` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 multi-row row kernels: columns a lane group for bf16 weights (2 or 4; 0 = DS_ROWS_MC). ds_rowsc_test (a Mac mini M5 Pro, 22 Nov): bf16 at 4 columns, head 129,280 x 5120 at 5 rows 6.7 -> 4.6 ms (x1.49 -> x1.04 of one row), mx8 at 4 is slower than at 2; every variant equals one-row calls... |
| `DS_ROWS_NC` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: one-row row-kernel calls compute this many columns a lane group (2 or 4; other values: ds_rows); same bits |
| `ELASTIC_EXTENT` | bit-changing? | all | 512 | 512 | 512 | 512 | elastic KV: blocks per extent, the unit of commit (512 = 16,384 tokens) |
| `ELASTIC_PAGE_KB` | bit-changing? | all | 64 | 64 | 64 | 64 | elastic KV: sparse page size of the KV data buffers (16, 64 or 256 KiB; scales use min(this, 64)) |
| `ELASTIC_TICK_MS` | bit-changing? | all | 100 | 100 | 100 | 100 | elastic KV: how often an engine publishes its holdings and answers others' wants |
| `ELASTIC_GROW_MS` | bit-changing? | all | 100 | 100 | 100 | 100 | elastic KV: after a refused grow, the ledger is not asked again for this long |
| `ELASTIC_SHRINK_PER_STEP` | bit-changing? | all | 4 | 4 | 4 | 4 | elastic KV: extents given back per tick (bounds the pause) |
| `MOE_OGQ8` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | Qwen MoE: 8-bit routed experts on the sorted gathered qmm (omg_gqmm _b8; MOE_OGQ) instead of the MLX gathered qmm. Default: on for Qwen4 (logits md5 identical; 64 x 16k +5.7%), off for other MoE models unless set to 1. 0 = the MLX kernel |
| `PLE_CONV_PF` | bit-changing? | all | 16 | 16 | 16 | 16 | Qwen4 PLE conv for steps of >= this many rows on ple_conv_pf (kernels/model/ple_pf.metal: one thread per channel and row instead of one per channel walking the rows; the same expressions, the same bits; gap-prefill 12 Dec). 0 = ple_conv for every step |
| `MOE_OGQ_MIX` | bit-changing? | qwen moe, flash-next | 0 | 0 | 0 | 0 | OFF (wrong replies, gap-prefill 12 Dec): Qwen4 MoE prefill on omg_gqmm for layers whose routed gate/up and down differ in width (GGUF imports such as UD-Q4_K_M: 4-bit gate/up, 8-bit down in 32 of 40 layers), each projection at its own width, instead of moe_gather + MLX's gathered qmm. With it on, se... |
| `QMM_SPLITK_MAX` | bit-changing? | all | 16 | 16 | 16 | 16 | qmm split-K: at most this many K splits (16 = the default rule; 1 = no split-K: the plain qmm). Bit-changing: the sum order differs |
| `QSA_SEL_VMAX` | bit-changing? | flash-next | 64* | 64* | 64* | 64* | Qwen4 sparse attention: most register slots a thread of the top-k selection (qsa_select_v32 / _v64) before the memory-reading one (qsa_select_mem) takes the row. 32: past 32,768 groups (131,072 tokens at ratio 4); 64: the earlier rule (qsa_select_v64 up to 65,536 groups) [default: 64 (0.7.7: 32 is o... |
| `QSA_SEL_TWO` | bit-changing? | flash-next | 0* | 0* | 0* | 0* | Qwen4 sparse attention: two-step top-k selection (qsa_select_chunk over 8,192-group chunks, one threadgroup a chunk, then qsa_select_merge): taken by steps of at most this many sparse rows past 8,192 groups (32,768 tokens at ratio 4), and by any number of rows past QSA_SEL_VMAX x 1,024 groups. 0 = o... |
| `CB_SPLIT` | bit-changing? | all | 0* | 0* | 0* | 0* | layers per command buffer (0 = one buffer per step) [default: 16 in inferd, 0 in the test tools] |
| `W4A8_MAX` | bit-changing? | all | 256* | 256* | 256* | 256* | rows from which multi-row GEMMs leave W4A8 for MLX qmm / QA8 [default: 256; no-NAX: SG_MIN (or unlimited)] |
| `W4A8_TM` | bit-changing? | all | 0 | 0 | 0 | 0 | W4A8 row tile (0: auto, 16 rows at M <= 16) |
| `W4A8_TN` | bit-changing? | all | 128 | 128 | 128 | 128 | W4A8 column tile |
| `W4A8_SPLIT_TILES` | bit-changing? | all | 0* | 0* | 0* | 0* | W4A8 split-K below this many tiles [default: 480 on >= 60 GPU cores, else 3 x cores] |
| `W4A8_SPLIT_CAP` | bit-changing? | all | 0 | 0 | 0 | 0 | W4A8 split-K cap (0: auto) |
| `QA8_MIN` | bit-changing? | all | 256 | 256 | 256 | 256 | QA8 from this many rows |
| `QA8_TILE` | bit-changing? | all | -1 | -1 | -1 | -1 | QA8 tile (index into kQa8Tiles; -1 per machine) |
| `QA8_RF` | bit-changing? | all | -1 | -1 | -1 | -1 | QA8 rasterisation: 1 row tiles fastest, 0 columns, -1 auto |
| `PF8_MIN` | bit-changing? | all | 512 | 512 | 512 | 512 | PF8 from this many rows |
| `QMM_BM128` | bit-changing? | all | 0 | 0 | 0 | 0 | NAX qmm (4-/8-bit, mlx_qmm_b*) with 128-row tiles for steps of >= QMM_BM128_MIN rows: 1 = 8 simdgroups of the 64-row tile's 32 x 32 sub-tile (256 threads), 2 = 4 simdgroups of 64 x 32. One dequantized weight tile serves twice the rows; each output keeps the 64-row tile's fragments and K order (same ... |
| `QMM_BM128_MIN` | bit-changing? | all | 1024 | 1024 | 1024 | 1024 | QMM_BM128: the fewest rows a step needs for the 128-row tile |
| `QMM_BM16` | same-bits | all | 1 | 1 | 1 | 1 | NAX qmm / split-K with a 16-row tile (2 simdgroups) for M <= 16: the 32-row tile's second half only multiplied padding; same per-simdgroup work, same bits |
| `WXA16_MIN` | bit-changing? | qwen dense | 0* | 0* | 0* | 0* | rows from which bf16-activation GEMMs on the neural accelerators (wxa16) take 4/8-bit linears on NAX GPUs (exact: fp32 accumulation, no weight copy); 1 = the decode row too, so verify rows get the decode row's bits; 0 off [default: 3 for Qwen4-35B-A3B on 16..39-core NAX GPUs (the M5 Pro: 8-row step ... |
| `WXA16_MAX` | bit-changing? | qwen dense | 16 | 16 | 16 | 16 | most rows wxa16 takes (its tile is 16 rows) |
| `WXA16_TN` | bit-changing? | qwen dense | 128 | 128 | 128 | 128 | wxa16 column tile (32/64/128/256) |
| `WXA16_NSG` | bit-changing? | qwen dense | 4 | 4 | 4 | 4 | wxa16 simdgroups per tile |
| `WXA16_TILED` | bit-changing? | qwen dense | -1* | -1* | -1* | -1* | tile-major 4-bit linears at load (memory neutral; values unchanged) run through wxa16t (1..16 rows: the decode row has the verify rows' bits) and qmmt (prefill: MLX qmm's bits); n = tiles per threadgroup. D10 vs fp32 R0 (27B, 21-22 Nov): pass on c1 / v8 / c2048, c1 closer to R0 than the base [defaul... |
| `WXA16T_V` | same-bits | qwen dense | 6* | 6* | 6* | 6* | wxa16t variant for rows >= 3 (lever 2, same bits): 1 stage scale/bias/group sums in threadgroup memory, 2 two matmuls in flight, 8 four, 4 share the activation tile across the threadgroup; 0 = wxa16t_gemm [default: 6 (22 Nov: 16-row linears M6 115.6 -> 104.1 ms, M5 Pro ~72 -> 66.7 ms per step at NSG... |
| `WXA16T_VNSG` | bit-changing? | qwen dense | 8 | 8 | 8 | 8 | tiles per threadgroup for the WXA16T_V variant (0: as WXA16_TILED) |
| `WXA16T_64` | same-bits | qwen dense | 0 | 0 | 0 | 0 | lever 1 (22 Nov): tile-major linears with at least this many output rows go in 64-row tiles and run 16 x 64 x 64 ops at every row count (same bits as the 32-row tiles); 0 off |
| `WXA16T_STILE` | same-bits | qwen dense | 8192* | 8192* | 8192* | 8192* | tile-major linears with at least this many output rows also get tile-major scales and biases (same values, same bits; a group's 32 scales on one cache line instead of 32); 0 off [default: 8192 (22 Nov: M5 Pro all linears 1 / 16 rows 55.6 / 66.1 -> 54.1 / 61.4 ms, M6 98.6 / 103.8 -> 97.5 / 101.2; byt... |
| `WXA16T_SV` | bit-changing? | qwen dense | 0* | 0* | 0* | 0* | wxa16t variant for rows >= 3 on linears with tile-major scales (V bits as WXA16T_V; the staged epilogue bit is ignored) [default: 0 on 16+ core GPUs (M5 Pro), else 4] |
| `WXA16T_SNSG` | bit-changing? | qwen dense | 4* | 4* | 4* | 4* | tiles per threadgroup for that variant [default: 4 on 16+ core GPUs, else 8] |
| `WXA16T_64ROWS` | bit-changing? | qwen dense | 3 | 3 | 3 | 3 | 64-row-tile linears take 64-column ops from this many rows (fewer: 32-column ops on each half tile) |
| `WXA16T_V64` | bit-changing? | qwen dense | 4 | 4 | 4 | 4 | wxa16t variant on 64-row tiles (every row count): 0 plain, 2 two matmuls in flight, 4 shared activation tile, 6 both |
| `WXA16T_NSG64` | bit-changing? | qwen dense | 4 | 4 | 4 | 4 | 64-row tiles per threadgroup (2 / 4 / 8) |
| `QMMT_ADD` | same-bits | qwen dense | 1 | 1 | 1 | 1 | qmmt (tile-major prefill linears): the residual add of o_proj / out_proj / down in the GEMM epilogue (same bits as the scratch + add_inplace pair it replaces) |
| `QMMT_BM` | same-bits | qwen dense | 128 | 128 | 128 | 128 | qmmt row tile for steps of >= 128 rows: 128 (default since session 5: half the dequantization per MMA; all linears per 512-row step M5 Pro 877-909 -> 861 ms, M6 1450-1461 -> 1377) or 64 (MLX's); same bits per element (logits identical at chunks 1536 / 1000 on both minis) |
| `QMMT_SWZ` | same-bits | qwen dense | 1 | 1 | 1 | 1 | qmmt dispatch order: 1 (default since session 5) = row blocks fastest, so the threadgroups in flight share a weight tile (M6 1024-row steps 3407-3468 -> 2809-2818 ms alone; with QMMT_BM=128: M5 Pro 512 rows 861 -> 856, M6 1377 -> 1372); 0 = MLX's order; same bits |
| `QMMT_GLU` | same-bits | qwen dense | 1 | 1 | 1 | 1 | qmmt (tile-major prefill linears): silu(gate) * up in the gate_up epilogue, written straight into the [M, I] activation (Splash's _g; no silu_mul dispatch, no [M, 2I] round trip); default since session 6: logits identical at c1536 / c1000 on both minis, exact prefill M6 8k c512 320 -> 328 tok/s (3 p... |
| `QMMT_BN` | same-bits | qwen dense | 64 | 64 | 64 | 64 | qmmt output columns per threadgroup for steps of >= 64 rows: 64 (MLX) or 128 (8 simdgroups; same bits per element) |
| `WXA16T_RMAX` | bit-changing? | qwen dense | 16 | 16 | 16 | 16 | tile-major linears run wxa16t (row-invariant bits) up to this many rows (16-row tiles side by side); above it qmmt (MLX qmm bits) |
| `WXA16_SPLIT` | bit-changing? | qwen dense | -1 | -1 | -1 | -1 | wxa16 split-K: -1 by shape (tiles < 3 x cores), else forced |
| `QMV_MAX` | bit-changing? | all | 2 | 2 | 2 | 2 | rows up to which qmv4/qmv8 run (R >= 4 spills registers) |
| `QMV_ROWS` | bit-changing? | all | 2 | 2 | 2 | 2 | rows per qmv dispatch |
| `QMV_NARROW_N` | bit-changing? | all | 512 | 512 | 512 | 512 | outputs below which qmv takes the narrow path |
| `SG_TILES` | bit-changing? | all | 0* | 0* | 0* | 0* | no-NAX: 8-row mlx_qmm_sg tiles [default: 1 on <= 40 GPU cores, else 0] |
| `SG_MIN` | bit-changing? | all | 0* | 0* | 0* | 0* | no-NAX: rows from which mlx_qmm_sg runs [default: 6 with SG_TILES, else 11] |
| `SG_BM` | bit-changing? | all | 32 | 32 | 32 | 32 | mlx_qmm_sg tile rows (setting it disables the per-M tile choice) |
| `SG_BK` | bit-changing? | all | 32 | 32 | 32 | 32 | mlx_qmm_sg tile K |
| `SG_BN` | bit-changing? | all | 32 | 32 | 32 | 32 | mlx_qmm_sg tile columns |
| `SG_W` | bit-changing? | all | 0 | 0 | 0 | 0 | mlx_qmm_sg variant |
| `SG_POLICY` | bit-changing? | all | 1 | 1 | 1 | 1 | no-NAX: draft blocks sized to the SG tiles |
| `WIDE_MIN` | bit-changing? | all | 1 | 1 | 1 | 1 | no-NAX: rows from which qmv_wide runs |
| `WIDE_MAX` | bit-changing? | all | 0* | 0* | 0* | 0* | no-NAX: rows up to which qmv_wide runs [default: 5 with SG_TILES, else 10] |
| `WIDE_NV` | bit-changing? | all | 5 | 5 | 5 | 5 | qmv_wide values per lane |
| `WIDE_KL` | bit-changing? | all | 0 | 0 | 0 | 0 | qmv_wide lanes (0: 16 up to 3 rows, else 8) |
| `FLASH_ROWS` | bit-changing? | all | 64* | 64* | 64* | 64* | chunk rows from which prefill attention uses MLX flash [default: 64; no-NAX: unlimited] |
| `CHUNK_TILE_MAX` | bit-changing? | all | 256* | 256* | 256* | 256* | chunks of 9..N rows go to attn_shared key-split tiles [default: 256; no-NAX: unlimited] |
| `CHUNK_TILE_CTX` | bit-changing? | all | 0 | 0 | 0 | 0 | attn_shared: minimum history |
| `NAX_ROWS` | bit-changing? | all | 8 | 8 | 8 | 8 | verify runs up to this many rows use attn_paged_nax |
| `NAX_TILE` | bit-changing? | all | 32 | 32 | 32 | 32 | attn_paged_nax packed rows (32 or 64) |
| `NAX_MPP` | bit-changing? | all | 1 | 1 | 1 | 1 | verify attention on attn_mpp (dh 256, 6:1 GQA) |
| `NAX_MPP32` | bit-changing? | all | 1 | 1 | 1 | 1 | attn_mpp 32-row variant |
| `NAX_MPP_MIN` | bit-changing? | all | 6 | 6 | 6 | 6 | attn_mpp from this many rows |
| `ATTN_SPLIT_LEN` | bit-changing? | all | 256* | 256* | 256* | 256* | attention split: minimum positions per split [default: 256; Flash-Next differs when unset] |
| `ATTN_SPLIT_TGS` | bit-changing? | all | 1024 | 1024 | 1024 | 1024 | attention split: threadgroups to aim for |
| `ATTN_SPLIT_TGS_MPP` | bit-changing? | all | 128 | 128 | 128 | 128 | attention split threadgroups, attn_mpp |
| `ATTN_SPLIT_TGS_MPP32` | bit-changing? | all | 128 | 128 | 128 | 128 | attention split threadgroups, attn_mpp 32-row |
| `ATTN_SPLIT_TGS_ONE` | bit-changing? | all | 0* | 0* | 0* | 0* | attention split threadgroups, one row [default: max(128, 2 x GPU cores)] |
| `MOE_V2` | bit-changing? | qwen moe, flash-next | 0* | 0* | 0* | 0* | MoE v2 kernels up to this many rows (9-16 rows: only where MOE_FOLD covers the step and the router is bf16; the plan-path kernels hold 8 rows) [default: 8 for Qwen4-35B-A3B on GPUs of >= 40 cores (not under legacy), 4 for Flash-Next and Qwen4-35B-A3B elsewhere, else 8 (15: opt-in, PR #44)] |
| `MOE_ROUTER_GEMM` | bit-changing? | qwen moe, flash-next | 64 | 64 | 64 | 64 | 35B-A3B router as a GEMM from this many rows (0 off) |
| `MOE_QA8_MIN` | bit-changing? | qwen moe, flash-next | 9 | 9 | 9 | 9 | QA8G from this many rows |
| `FN_GDN_PIPE_MIN` | bit-changing? | flash-next | 128 | 128 | 128 | 128 | FN_GDN_PIPE=2: the fewest rows a step needs for its GDN recurrence to take gdn_pipe (Qwen4-35B-A3B, M5 Ultra: gdn_pipe 0.6% slower at 32 rows, even at 64, 1.3% faster at 128, 2.9% at 256) |
| `MOE_OGQ` | same-bits | qwen moe, flash-next | 0 | 0 | 0 | 0 | default 2 on Flash-Next (26 Nov, identical bits) and, from ogq-all (26 Nov, identical bits in every byte leg), on Qwen3.6-35B-A3B and Inkling 2 Mini (NVFP4 layers); 0 on DeepSeek V4.1 Flash (MXFP4, opt-in). MoE prefill (sorted rows, NAX GPUs, affine 4-bit g64 experts): oMLX 0.8.2's sorted gathered q... |
| `MOE_QA8_WM` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | QA8G tile WM |
| `MOE_QA8_WN` | bit-changing? | qwen moe, flash-next | 2 | 2 | 2 | 2 | QA8G tile WN |
| `MOE2_E8` | bit-changing? | all | 0* | 0* | 0* | 0* | four-launch MoE (MOE_V2) also on 8-bit experts (GGUF Q5_K / Q6_K experts widen to 8 bits; q4-single 6 Dec): one read per unique expert for every row that picked it [default: 1 for Qwen4-35B-A3B (not under legacy), else 0] |
| `MOE_SORT_MIN` | bit-changing? | qwen moe, flash-next | 128 | 128 | 128 | 128 | routed rows from which experts are sorted |
| `HC_V2` | bit-changing? | flash-next | 4* | 4* | 4* | 4* | hyper-connection v2 kernels up to this many rows [default: 8 for Qwen4-35B-A3B on GPUs of >= 40 cores (not under legacy), else 4 (8 on Flash-Next: opt-in, PR #44)] |
| `HC_NAT` | bit-changing? | flash-next | 0 | 0 | 0 | 0 | hyper-connection v2 kernels read native-width (4-bit) copies of their weights (hc_ndn / hc_umn: byte-identical to the widened 8-bit copy, half the bytes; ~170 MB more memory on Qwen4-35B) |
| `HC_FUSE_UP` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | rows up to which the HC up-projection is fused |
| `GDN_PF_ALL` | bit-changing? | all | 1 | 1 | 1 | 1 | GDN prefill kernel for every chunk |
| `FN_SPLIT_ROW` | bit-changing? | flash-next | 128 | 128 | 128 | 128 | Flash-Next split rows |
| `FN_MPP` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next attn_mpp path |
| `FN_MPP_MIN` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next attn_mpp from this many rows |
| `FN_SPLIT_MULTI` | bit-changing? | flash-next | 32 | 32 | 32 | 32 | Flash-Next multi-row split |
| `FN_GDN_PF` | bit-changing? | flash-next | 16 | 16 | 16 | 16 | Flash-Next GDN prefill rows |
| `FN_GDN_R` | bit-changing? | flash-next | 4 | 4 | 4 | 4 | Flash-Next GDN rows per threadgroup |
| `QSA_UG2` | same-bits | flash-next | 1 | 1 | 1 | 1 | Flash-Next QSA union gather: qsa_ugather2 (16-byte copies, grid-stride over the tile's keys; kernels/model/qsa_ug.metal); one-row tiles (plain decode past the indexer budget) skip qsa_union. Default 1 since 25 Nov (identical bits, served exact decode +0.8-0.9%); 0 = opt out |
| `QSA_IX` | bit-changing? | flash-next | 0* | 0* | 0* | 0* | Server default (unset): QSA_IX=2 iff the GPU has neural accelerators and max_running <= 64, else 0; the start-up line prints the resolved value and why ("QSA_IX=2 (auto: NAX GPU, max_running 16 <= 64)"); prefill output bits depend on it, so compare texts across presets only at the same value. Test t... |
| `FN_ATTN_ROW1` | bit-changing? | flash-next | 0 | 0 | 0 | 0 | Flash-Next one-row decode sequences on attn_row1 (qsa_ix.metal, exact class): K / V in place, dense inside the QSA dense window and the selection past it, attn_combine and the gate fused: one launch instead of q pack + attn_fn (+ union, gather) + attn_gqa_row + attn_combine. Changes decode bits vs t... |
| `QSA_IX_HPT` | same-bits | flash-next | 1 | 1 | 1 | 1 | qsa_ix: query heads per threadgroup (1, 2, 3 or 4; byte-identical, K / V rows shared by the heads of a threadgroup) |
| `QSA_SCORE_NX` | bit-changing? | flash-next | 0* | 0* | 0* | 0* | Qwen4 / Flash-Next indexer: scores of prefill-chunk rows (sequences with more than kMaxBlock rows in the step) on the neural accelerators (qsa_score_nx, 16 x 64 matmul2d tiles). Same products as qsa_score (bf16 x bf16, exact in fp32), summed in another order, so selections can change at near-ties: p... |
| `QSA_UG2_Y` | bit-changing? | flash-next | 1024 | 1024 | 1024 | 1024 | qsa_ugather2: keys in flight per tile and kv head (capped by what the tile can hold) |
| `FN_ROUTER_GEMM` | bit-changing? | flash-next | 64 | 64 | 64 | 64 | Flash-Next router as a GEMM from this many rows |
| `FN_INJ_NORM` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next fused injection norm |
| `FN_FUSE_IPROJ` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next: QSA index projection fused into in_proj |
| `MOE_PLAN_RANK` | bit-changing? | qwen moe, flash-next | 0 | 0 | 0 | 0 | Qwen MoE routing plan: rank-form top-k (moe_plan_rk, meant byte-identical to moe_plan). OFF: Studio FN 2k B=1 11.03 -> 12.95 ms, B=4 18.6 -> 26.9 (21 Nov) |
| `MOE_RPS` | bit-changing? | qwen moe, flash-next | 2 | 2 | 2 | 2 | Qwen MoE one-row gate/up: outputs per simdgroup (moe_gu2r / moe_gu2f; 2: Studio FN 2k B=1 10.56 -> 10.33 ms) |
| `MOE_DN_HB` | bit-changing? | qwen moe, flash-next | 8 | 8 | 8 | 8 | Qwen MoE down + combine (moe_dn2b): each threadgroup takes 8 / 16 / 32 consecutive outputs of every slot, so expert rows are read in runs (laptop FN shapes 31 -> 28 / 22 / 30 us). 8: byte-identical to moe_dn2 in every check so far; 16 / 32 differ in rare ulps (fast-math codegen, IDEAS #42: exact cla... |
| `MOE_RPS_DN` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | Qwen MoE down: outputs per simdgroup (moe_dn2r; 1 = moe_dn2). 2 was slower on the Studio (21 Nov) |
| `QSA_UNION_BOUND` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next QSA union tiles: split the keys rows x qsa_dense_end can hold, not the pool capacity (0: the old capacity split) |
| `MOE_FOLD` | bit-changing? | qwen moe, flash-next | 1* | 1* | 1* | 1* | Qwen MoE decode steps of up to this many rows: routing (moe_topk, fp32) folded into the gate/up launch (moe_gu2f), no moe_plan launch; every row on its own threadgroups with the one-row expressions (0: off; 1: one-row steps only, the behaviour before 2026-12-06) [default: 1 (2-16: opt-in, PR #44)] |
| `MOE_ROUTER_ROWS` | same-bits | qwen moe, flash-next | 0* | 0* | 0* | 0* | Qwen MoE bf16 router (four-launch path) on steps of 2 to this many rows: one threadgroup column per row (moe_router16r) instead of the rows looped inside a thread (moe_router16); the same per-row expressions and summation order, byte-identical on Flash-Next and Qwen4-35B-A3B at 1-8 rows (0: off). A ... |
| `GDN_FUSE2` | bit-changing? | all | 1 | 1 | 1 | 1 | Flash-Next GDN decode (one row per sequence, no verify): conv+prep and step+out-norm in two launches (gdn_cp1 / gdn_so1) |
| `FN_NATIVE_VERIFY` | bit-changing? | flash-next | 2 | 2 | 2 | 2 | Flash-Next: 3-8 row steps (MTP verify, small decode batches) of native-width linears on qmvsh_r2 (2: bf16 activations in registers, each row's bits = the one-row decode GEMV's; laptop 4 rows 1.45x one row) or qmvs_r4 (1: 3-4 rows, spills, slower) instead of qmm on the widened 8-bit copy (0) |
| `FN_STILE` | same-bits | flash-next | 1 | 1 | 1 | 1 | Flash-Next: 2 = also read native group-128 parts (GDN z/b/a, out_proj, a v_proj) at their own group in the native-width decode GEMVs (qmvstn / qmvsthn: same values, half the scale bytes). 1: tile-major copies of the dense linears' scales/biases ([N/8][kg][8], IDEAS #65) for the one/two-row decode GE... |
| `MTP_DVOCAB` | bit-changing? | flash-next, qwen4-35b | 81920 | 81920 | 81920 | 81920 | MTP drafts from the first N vocabulary rows of the lm_head (drafter-only: outputs unchanged, a draft outside N is rejected); 0 = full vocabulary. Default 81920 since fn-decode 22 Nov (160 agents 1,630.6 vs L1 controls 1,592.9 / 1,591.4, 480/480; served drafted decode up to +9%, fn-decode-2026-11-21 ... |
| `FN_NARROW_RW` | same-bits | flash-next | 1 | 1 | 1 | 1 | Flash-Next (tile-major scale copies, FN_STILE): one-row GEMVs of narrow outputs (N <= FN_NARROW_RW_N) on 1 output row per simdgroup instead of 4 (value 2, 2 rows a simdgroup, changed bits and was removed 28 Nov: now off like 0) (qmvst_w / qmv4t_w: the same per-row code and order; fn15). Default 1 si... |
| `FN_NARROW_RW2` | same-bits | flash-next | 0 | 0 | 0 | 0 | Flash-Next (fn16): FN_NARROW_RW for two-row steps (2-row verify blocks, MTP_K=1): narrow outputs (N <= FN_NARROW_RW2_N) on 1 or 2 output rows per simdgroup (qmvst_w / qmv4t_w r2; the same per-row code and order). 0 = off |
| `FN_NARROW_RW2_N` | same-bits | flash-next | 17000 | 17000 | 17000 | 17000 | FN_NARROW_RW2: largest N it applies to |
| `FN_NARROW_RW_N` | same-bits | flash-next | 17000 | 17000 | 17000 | 17000 | FN_NARROW_RW: largest N it applies to (default 17000 since 25 Nov: identical bits, served exact decode +0.5-0.6% over 4096; 4096 = the old default) |
| `FN_NATIVE_DEC` | same-bits | flash-next | 1 | 1 | 1 | 1 | Flash-Next: decode GEMVs (M <= 2) of linears widened to 8 bits read each part at its native 4/5/6 bits (qmvs, byte-identical to qmv8; a native copy of those weights, ~1.5 GiB) |
| `QSA_SC_MB` | bit-changing? | flash-next | 64 | 64 | 64 | 64 | QSA score scratch (MiB) |
| `QSA_GATHER` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | QSA gathered attention |
| `QSA_GATHER_MAX` | bit-changing? | flash-next | 128 | 128 | 128 | 128 | QSA gathered attention: max sequences |
| `QSA_UNION` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | QSA block union |
| `QSA_UNION_MAX` | bit-changing? | flash-next | 128 | 128 | 128 | 128 | QSA block union: max sequences |
| `TOP16_SHARDS` | bit-changing? | all | 64 | 64 | 64 | 64 | drafter top-16: shards per row (0: one threadgroup) |
| `DRAFT_BLOCK` | bit-changing? | qwen dense (dflash2) | 16* | 16* | 16* | 16* | drafter block size [default: 16 (8 for MoE targets); clamped to 2..16] |
| `DRAFT_CHUNK` | bit-changing? | qwen dense (dflash2) | 64 | 64 | 64 | 64 | drafter context chunk |
| `DRAFT_SEG` | bit-changing? | qwen dense (dflash2) | -1 | -1 | -1 | -1 | drafter segment (-1 auto) |
| `DRAFT_TAIL` | bit-changing? | qwen dense (dflash2) | 0* | 0* | 0* | 0* | drafter head rows from which specials start [default: 248032 for the 248320 vocabulary, else the vocabulary] |
| `DRAFT_ATTN_MMA` | bit-changing? | qwen dense (dflash2) | 1 | 1 | 1 | 1 | drafter attention on simdgroup matrices |
| `DRAFT_ATTN_MMA16` | bit-changing? | qwen dense (dflash2) | 1* | 1* | 1* | 1* | drafter attention for 16-row blocks on simdgroup matrices (8 simdgroups; drafts only) [default: on (22 Nov: drafter block M5 Pro 13.1 -> 11.0 ms, M6 18.7 -> 15.0; tokens per cycle unchanged)] |
| `MTP_K` | bit-changing? | flash-next, qwen4-35b | 3* | 3* | 3* | 3* | MTP drafts per cycle [default: 3; 1 for Qwen4-35B-A3B on NAX GPUs under 40 cores (q4opt, 19 Dec)] |
| `MTP_MAX_DEC` | bit-changing? | flash-next, qwen4-35b | -1* | -1* | -1* | -1* | MTP: above this many decoding sequences, decode without drafts (0 = no limit) [default: -1: the drafter's default (Qwen4-35B-A3B 4, else 0)] |
| `MTP_WIDE` | bit-changing? | flash-next, qwen4-35b | 96 | 96 | 96 | 96 | above this many decoders Flash-Next verifies 3 rows |
| `MTP_CTX_SKIP` | bit-changing? | flash-next, qwen4-35b | -1* | -1* | -1* | -1* | MTP: skip the head's context pass in pure decode steps above MTP_MAX_DEC decoders (no drafts there; 2: also every step with prompt rows and no verify rows, a timing diagnostic; 3 (pf082m): only prompt steps whose every sequence is a chunk short of its prompt's end, so the prompt's last chunk keeps i... |
| `DRAFT_KV_CTX` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | inferd (auto KV pool): drop a DFlash2 drafter at start when the pool left with it would hold fewer than max_running x this many tokens (run.sh sets it for Qwen4-35B-A3B on 32 GB Macs from --agent-context); 0 = off |
| `SPEC_AUTO` | bit-changing? | qwen dense (dflash2) | 1 | 1 | 1 | 1 | self-tuning draft block per load regime |
| `SPEC_TUNE` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | SPEC_AUTO's block tuner: 0 = auto by machine (the default since 28 Nov, user decision; the start-up line prints the resolved mode) (q27-gap3 26 Nov): 3 with SPEC_TUNE_WIDE and SPEC_TUNE_WIDE_Q 0.9 (unless set) for a dense DFlash2 target on a NAX GPU of at most 40 cores (M5 Pro 8 x 16k +5.0% over mod... |
| `SPEC_TUNE_PROBE` | bit-changing? | qwen dense (dflash2) | 8 | 8 | 8 | 8 | SPEC_TUNE=2: probe a non-best block every this many steps of a regime (0 never); SPEC_TUNE=3: re-measure a close contender every 2x this many steps |
| `SPEC_TUNE_ALPHA` | bit-changing? | qwen dense (dflash2) | 0.4 | 0.4 | 0.4 | 0.4 | SPEC_TUNE=2: EWMA weight of a new measurement (SPEC_TUNE=3: of a step cost) |
| `SPEC_TUNE_CAP` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | SPEC_TUNE=2: when > 0, probe only wider blocks, and only while the best block's tokens per cycle are at least this fraction of its length (0.9 measured; 0 = probe the stalest block) |
| `SPEC_TUNE_QDECAY` | bit-changing? | qwen dense (dflash2) | 0.15 | 0.15 | 0.15 | 0.15 | SPEC_TUNE=3: per-step decay of the per-depth acceptance counts (0.15: ~7 steps of memory) |
| `SPEC_TUNE_WIDE` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | SPEC_TUNE=3: also offer blocks 12 / 16 while decoders x block fits the server's verify scratch (spec_rows_cap), not SPEC_WIDE_ROWS |
| `SPEC_TUNE_WIDE_Q` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | SPEC_TUNE_WIDE: offer blocks above 8 only while the pooled conditional draft acceptance is at least this (0 = always) |
| `SPEC_BLOCKS` | bit-changing? | qwen dense (dflash2) | - | - | - | - | fixed draft block per decoder count (overrides the tile-aware rule) |
| `SPEC_WIDE` | bit-changing? | qwen dense (dflash2) | 4 | 4 | 4 | 4 | above this many decoders the drafter block drops |
| `SPEC_WIDE_ROWS` | bit-changing? | qwen dense (dflash2) | 32 | 32 | 32 | 32 | verify rows per wide step |
| `SPEC_FILL` | bit-changing? | qwen dense (dflash2) | 0* | 0* | 0* | 0* | no-NAX: spare tile rows as extra verify rows [default: 8 without NAX with SG_TILES, else 0] |
| `TREE` | bit-changing? | qwen dense (dflash2) | 16* | 16* | 16* | 16* | token-tree verification nodes (single greedy stream) [default: 16; 0 or 8 by drafter (when unset)] |
| `TREE_SEQS` | bit-changing? | qwen dense (dflash2) | 1 | 1 | 1 | 1 | sequences that may use trees |
| `GDN_TREE_NOPF` | same-bits | all | 1 | 1 | 1 | 1 | default 1 since 26 Nov (main; identical bits). token trees: a step whose sequences are all trees does not take the GDN prefill path (GDN_PF_ALL at >= FN_GDN_PF rows: a 16-node tree step also ran gdn_conv_pf / gdn_conv_pf_state / gdn_step_r over its rows as a chain, every output then overwritten by t... |
| `TREE_KIDS` | bit-changing? | qwen dense (dflash2) | 4 | 4 | 4 | 4 | tree: alternatives per node |
| `TREE_DEPTH` | bit-changing? | qwen dense (dflash2) | 15 | 15 | 15 | 15 | tree: maximum depth |
| `TREE_TEMP` | bit-changing? | qwen dense (dflash2) | 1.5 | 1.5 | 1.5 | 1.5 | tree: selector softmax temperature |
| `TREE_DECAY` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | tree: log-probability added per depth |
| `TREE_SLOPE` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | tree: temperature slope per block position |
| `COPY_K` | bit-changing? | qwen dense (dflash2) | 11 | 11 | 11 | 11 | context-copy draft length |
| `COPY_CHECK` | bit-changing? | qwen dense (dflash2) | 1 | 1 | 1 | 1 | context-copy: check drafts against d1 |
| `COPY_TRUST` | bit-changing? | qwen dense (dflash2) | 1073741824 | 1073741824 | 1073741824 | 1073741824 | context-copy: match length to use without d1 |
| `COPY_NG` | bit-changing? | qwen dense (dflash2) | 3 | 3 | 3 | 3 | context-copy n-gram |
| `COPY_SAMPLED` | bit-changing? | qwen dense (dflash2) | 0 | 0 | 0 | 0 | context-copy chains for sampled sequences too (temperature > 0; docs/EXPERIMENTS.md, Context-copy chains for sampled requests, 4 Dec 2026). The sampled verify (spec_accept_s) is unchanged: it accepts any draft with the target's p(d), else samples p without d, which draws from the row's p. That p now... |
| `COPY_COST` | bit-changing? | qwen dense (dflash2) | - | - | - | - | context-copy cost table rows:ms,.. |
| `PREFILL_SHORT` | bit-changing? | all | 2048 | 2048 | 2048 | 2048 | prompts up to this many tokens prefill first |
| `PREFILL_PRIO` | bit-changing? | all | 0* | 0* | 0* | 0* | decoders below which prefill takes priority [default: max_running] |
| `PREFILL_MIN` | bit-changing? | all | 0 | 0 | 0 | 0 | minimum prefill rows per step |
| `ADMIT_LOOKAHEAD` | bit-changing? | all | 8 | 8 | 8 | 8 | admission look-ahead |
| `ADMIT_AGE` | bit-changing? | all | 4 | 4 | 4 | 4 | admission age |
| `ADMIT_RESERVE` | bit-changing? | all | 512 | 512 | 512 | 512 | generated tokens budgeted per admitted turn |
| `ADMIT_GATHER_MS` | bit-changing? | all | 5 | 5 | 5 | 5 | an idle engine waits for requests right behind the first (gap ms; 0 off; default 5 since 0.5.3: follow-up bursts start in one step) |
| `ADMIT_GATHER_MAX_MS` | bit-changing? | all | 100 | 100 | 100 | 100 | ADMIT_GATHER_MS: longest wait from the first request |
| `EVICT_BATCH` | bit-changing? | all | 64 | 64 | 64 | 64 | snapshots evicted per batch |
| `FANOUT_MIN` | bit-changing? | all | 1024 | 1024 | 1024 | 1024 | shared tokens worth waiting for |
| `SNAP_BRANCH_MIN` | bit-changing? | all | 256 | 256 | 256 | 256 | snapshot where a prompt branches (0 off) |
| `MID_SNAP` | bit-changing? | all | -1* | -1* | -1* | -1* | prompt-end snapshot inside the chunk that runs past it: 1 a lone prompt, 2 any step (mixed steps, MTP, bf16 state); 0 off; -1 auto (since 0.5.3: 2 except MTP targets, whose drafted text moves with it: set 2 explicitly there) [default: -1 = auto: 2, or 1 where an MTP drafter is attached] |
| `SNAP_GEN` | bit-changing? | all | 128 | 128 | 128 | 128 | decode snapshot interval (rounded down to KV blocks) |
| `DSNAP_SPILL` | bit-changing? | all | 1* | 1* | 1* | 1* | 0: a decode snapshot dropped as redundant (a deeper snapshot on its unbranched chain) is not written to the SSD tier (q27-gap 25 Nov; host-only) [default: 0 under `exact` / `fast` for a dense DFlash2 target (with SNAP_CAPTURE); 1 elsewhere] |
| `SPILL_ASYNC` | same-bits | all | 1 | 1 | 1 | 1 | SSD tier: file writes on a writer thread (the state slot copied to host memory, KV blocks pinned until written; restores and drops wait for the writer). Host-only, same bits (q27-gap 25 Nov; default 1 since 28 Nov, user decision; 0 = synchronous writes) |
| `SPILL_ASYNC_MAX` | bit-changing? | all | 16 | 16 | 16 | 16 | SPILL_ASYNC: queued writes before a spill waits for the writer (each holds the state slot's copy in host memory) |
| `SNAP_CAPTURE` | bit-changing? | all | 0* | 0* | 0* | 0* | decode snapshots at the block boundary a verify block commits across: the GDN replay writes the state there into a reserved slot (q27-gap, 25 Nov; opt-in; the stored state is the replay's own, so outputs do not change; chains and token trees, Qwen3.5-class targets) [default: 1 under `exact` / `fast`... |
| `SNAP_CAPTURE_GAP` | bit-changing? | all | 0* | 0* | 0* | 0* | SNAP_CAPTURE: least distance in tokens from a sequence's last snapshot to the boundary a capture is armed at (rounded up to whole KV blocks; 0 = SNAP_GEN / 2). 32 arms every block boundary, so a follow-up resumes at the last one its common prefix covers (q27-gap2 26 Nov; host-only: resume points mov... |
| `PIN_MAX_SLOTS` | bit-changing? | all | 0* | 0* | 0* | 0* | pinned snapshot slots [default: max(1, (slots - max_running) / 2)] |
| `PIN_MAX_FRAC` | bit-changing? | all | 0.5 | 0.5 | 0.5 | 0.5 | pinned fraction of the KV pool |
| `ANE_MIN_ROWS` | bit-changing? | qwen dense | 1024 | 1024 | 1024 | 1024 | ANE split from this many rows |
| `DS_QMV_ROWS` | bit-changing? | deepseek | 8 | 8 | 8 | 8 | DeepSeek: GEMV up to this many rows |
| `DS_GEMM16_ROWS` | bit-changing? | deepseek | 16 | 16 | 16 | 16 | DeepSeek: bf16 GEMM from this many rows |
| `DS_XQMV` | bit-changing? | deepseek | 9 | 9 | 9 | 9 | DeepSeek MoE (default 9 since ds-mac, 15 Dec: with MR_UP 4 swapped / MR_DN 2 and the parallel plan, dprof B = 32 / 64 steps -16.6%, served --ref 16 streams MATCH): from this many rows up to DS_GATHER_ROWS (decode, DSpark verify), routed experts through ds_xqmv: each expert's weights read once for ev... |
| `DS_XPLAN_PAR` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek MoE (ds-mac, 15 Dec): ds_xqmv's plan (pairs grouped by expert) built by one threadgroup in parallel (ds_xplan_par) instead of one GPU thread (2.1 ms a call at 384 pairs); per-pair outputs bit-identical (tools/ds_xqmv_test). 0 = the serial ds_xplan |
| `DS_XQMV_PHASED` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek MoE (ds-mac, 15 Dec): with DS_XQMV, decode-sized steps keep the phased FFN (DS_DEC_PHASES) with the plan, ds_xqmv2 gate/up and ds_xqmv down as levels of it (same kernels, same per-pair bits); 0 = DS_XQMV turns the phases off from its row count up (the old rule) |
| `DS_XQMV_SWAP` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek MoE (ds-mac, 15 Dec): ds_xqmv launched as (output blocks, groups) so neighbouring threadgroups stream one expert's rows (bit 1: gate/up, bit 2: down); launch shape only, per-pair bits unchanged |
| `DS_XQMV_MR_UP` | bit-changing? | deepseek | 4 | 4 | 4 | 4 | DeepSeek MoE (ds-mac): ds_xqmv gate/up accumulators / plan cap (2, 4 or 8; 0 = by rows); per-pair bits unchanged |
| `DS_XQMV_MR_DN` | bit-changing? | deepseek | 2 | 2 | 2 | 2 | DeepSeek MoE (ds-mac): ds_xqmv down accumulators / plan cap (2, 4 or 8; 0 = by rows); per-pair bits unchanged |
| `DS_GATHER_ROWS` | bit-changing? | deepseek | 64 | 64 | 64 | 64 | DeepSeek MoE: gather GEMVs up to this many rows |
| `DS_INDEX_GEMM_ROWS` | bit-changing? | deepseek | 16 | 16 | 16 | 16 | DeepSeek indexer GEMM from this many rows |
| `DS_INDEX_NAX` | bit-changing? | deepseek | 64 | 64 | 64 | 64 | DeepSeek indexer on NAX from this many rows |
| `DS_CONC` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek: phase-major kernels on a concurrent encoder (0: serial) |
| `DS_DEC_PHASES` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek (default since 22 Nov, ab1: bytes identical to off; 16k B=1 23.6 -> 22.0 ms, 6-row verify 54.2 -> 49.0): decode-sized steps (row kernels, no QAT) overlap the independent dispatches of a layer (q/kv/compressor/indexer projections; router, shared and routed experts) between explicit barriers ... |
| `DS_DSPARK_VOCAB` | bit-changing? | deepseek | 98304 | 98304 | 98304 | 98304 | DeepSeek DSpark: the drafter's head scores only the first N vocabulary ids (drafter only: verification and output unchanged; 0 = full vocabulary). IDEAS #9; default 98304 since 22 Nov (dv1: drafter 4.6 -> 4.1 ms, code 16k 64.5 -> 67.8, prose +4%, code 2k -0.7%, tokens == plain) |
| `DS_DRAFT_PHASES` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek (default since 22 Nov, dp2 part b: with the other, the XQMV drafter 3.47 -> 3.38 ms a pass, code 16k fixed K=3 69.5 -> 70.3 tok/s, the same drafts and accepted histogram, tokens == plain) DSpark: the drafter pass on a concurrent encoder, its independent dispatches overlapping between explic... |
| `DS_COMMIT_EVERY` | bit-changing? | deepseek | 4 | 4 | 4 | 4 | DeepSeek: commit a step's command buffer after layer 0 and then every N layers, without waiting (0: one buffer). Default 4 since 22 Nov: B=1 16k 26.9 -> 25.8 ms (tm1: 4 and 10 equal) |
| `DS_HC_SPLIT` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek: split hyper-connection mix (default: one kernel) |
| `DS_ENGRAM_ASYNC` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek Engram (default since 22 Nov, eg1: bit-identical, 16k prose decode 40.3 -> 42.3 tok/s): a decode / verify step's row reads run in the background, each Engram layer (1, 14) waiting for its rows just before it is encoded (the same rows: same bits) |
| `DS_ENGRAM_MMAP` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek Engram rows by memcpy from a mapping instead of pread |
| `DS_ENGRAM_RESIDENT` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek Engram tables held in host memory |
| `DS_X3_BN` | bit-changing? | deepseek | 64 | 64 | 64 | 64 | EXPERIMENT (lane pf082m): DeepSeek EXL3 experts, prefill strip width on NAX GPUs: 64 (x3_mm64n) or 128 (x3_mm64w: each stage's rows staged once per 128 columns; the same 32 x 16 x 64 matmuls in the same order). Byte legs decide |
| `DS_X3_XDEV` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek EXL3 experts, prefill on NAX GPUs: x3_mm64d, the activations read by matmul2d from device memory (no staging, no threadgroup barriers), the same 32 x 16 x 64 matmuls; 0 = x3_mm64n (staged). Byte-identical (pf082m b35 legs) |
| `DS_X3_GLU` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek EXL3 experts, prefill: the gate / up x3_had_out, the swiglu and the down x3_had_in in one kernel (x3_glu_had), the same arithmetic in the same order; costs RK x I x 4 bytes of partials; 0 = the four kernels. Byte-identical (pf082m b31 legs) |
| `DS_X3_BM` | bit-changing? | deepseek | 64 | 64 | 64 | 64 | EXPERIMENT (lane pf082m): DeepSeek EXL3 experts, prefill tile height on NAX GPUs: 64 (x3_mm64n) or 128 (x3_mm128n: each expert's trellis decode shared by up to 128 rows; the same 32-row matmuls, same bits). Pays with larger steps (DS_STEP 4096) |
| `DS_X3_NAX` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek EXL3 experts: prefill tiles on the neural accelerators (matmul2d, x3_mm64n) on NAX GPUs; 0 = 8x8 simdgroup matrices (x3_mm64) |
| `DS_X3_SORT_ROWS` | bit-changing? | deepseek | 8 | 8 | 8 | 8 | DeepSeek EXL3 experts: decode-sized steps of at least this many rows group their (row, expert) pairs by expert (8-row tiles: an expert's tiles decoded once for all its rows) instead of one tile per pair. Default 8 (ds-256 bench, M5 Ultra, GPU ms a projection: 48 pairs 1.19 -> 0.75, 96 1.33 -> 1.26, ... |
| `DS_NO_PREFETCH` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek server: no Engram prefetch of the next chunk |
| `LMQA_PF_HG` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | LatentMqaDecode: head group of prefill-sized steps (0 = the route's) |
| `SNAP_KEEP_GAP` | same-bits | all | 0 | 0 | 0 | 0 | (opt-in: 64 cost follow-up rows on the 27B, fn-decode §32) when a turn ends within this many tokens after its chain's deepest snapshot, keep the newest shallower snapshot at least this far before the end out of redundant eviction: a follow-up whose re-rendered reply leaves the chain near its end (Q... |
| `SNAP_HOLD_WAIT` | bit-changing? | all | 1 | 1 | 1 | 1 | slot eviction spares the snapshot each waiting request will resume from (its deepest snapshot on the trie), taking it only when nothing else is left (q27fleet 29 Nov: admitting 64 agents at once dropped the primed snapshots of agents admitted later in the same call as 'redundant' (their earlier turn... |
| `SNAP_DSNAP_FIRST` | bit-changing? | all | 1 | 1 | 1 | 1 | slot eviction's redundant rule takes redundant decode snapshots (mid-reply points from SNAP_GEN / SNAP_CAPTURE) before redundant turn starts and ends (q27fleet 29 Nov: the 27B agent fleet's primed contexts went first as the oldest redundant snapshots, and agents re-prefilled 8-9k each; host-only; 0 ... |
| `SNAP_KEEP_LIVE` | bit-changing? | all | 1 | 1 | 1 | 1 | slot eviction keeps every chain's last snapshot while redundant or consumed ones exist (a snapshot swaps out its own chain's shallower one; decode snapshots never take a chain's last) (fn-decode c43; host-only; 0 = the old rule) |
| `SNAP_TAIL` | bit-changing? | all | 1 | 1 | 1 | 1 | requests flagged tail_trim (the front end strips earlier replies' whitespace) keep no snapshot past the last position the next prompt reproduces, and hold the one below it while unconfirmed (fn-decode c44; host-only; 0 = off) |
| `SNAP_OWN_CONSUMED` | bit-changing? | all | 3 | 3 | 3 | 3 | SNAP_KEEP_LIVE's consumed rule: 3 (default) the requesting chain's own shallower snapshot first; a required snapshot may take another running chain's only while that chain keeps another snapshot on its unshared path, a decode snapshot never (snapgap SNAP_TAIL 160 x 160: 6 misses of 480, own-only 10,... |
| `SNAP_SLOT_LRU` | bit-changing? | all | 0 | 0 | 0 | 0 | experiment, off (did not help: 212 vs 256 tok/s): slot eviction: an inner node's snapshot older than every leaf candidate goes first (finished chains keep their snapshots on inner nodes; without this, live agents' turn-end leaves went first: 16 x 4k quick64 after an 8-agent run re-prefilled 2-6 cont... |
| `SNAP_KEEP_PE` | same-bits | all | 0 | 0 | 0 | 0 | keep the newest prompt-end snapshot of each cached chain out of redundant eviction (and last in the any-snapshot fallback): a follow-up whose re-rendered history diverges inside the previous reply then resumes at the previous prompt's end instead of re-prefilling the whole context (fn-decode c38; ho... |
| `DS_XQMV_MR` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek ds_xqmv: 0 keeps 8 pairs an expert in the accumulators; any other value (or unset) sizes them for the call's rows (2 / 4 / 8; IDEAS #59, same bits) |
| `Q4_BLOCK_CAP` | bit-changing? | all | 8 | 8 | 8 | 8 | DFlash2 on Qwen4-35B-A3B: the most rows of a draft block (0.7.1 capped it at 8 for a verify bug found to be the PLE n-gram ids, q4-single 6 Dec) |
| `NC_GROUP_MAX` | bit-changing? | all | 2 | 2 | 2 | 2 | NemoChonk (Mac): group decode rows' experts (ds_xqmv) only in steps of <= this many grouped rows; same bits. +6% one row, -5% at 4-32 agents |
| `NC_SORT_NAX` | bit-changing? | all | 1 | 1 | 1 | 1 | NC_SORT_MIN path: 1 NAX gather_qmm, 0 MLX's simdgroup-matrix gather_qmm (slower) |
| `NC_GDP_BLK` | bit-changing? | all | 108* | 108* | 108* | 108* | NemoChonk (Mac): prefill GDP scan (steps of >= 32 rows, no tape) on nc_gdp_scan_blk: inputs staged TB tokens at a time, the 64 value rows split over RS threadgroups; value RS * 100 + TB (RS 1/2/4/8, TB 8: the staging fits 32 KB of threadgroup memory), 0 = nc_gdp_scan; same bits (lane pf082m). Defaul... |
| `NC_HEAT` | bit-changing? | all | 200000 | 200000 | 200000 | 200000 | nc_server / nc_test bench (Mac): a spinning kernel on a second queue (N iterations a dispatch) while a request round ran in the last 50 ms, so the GPU clock stays up between light steps; same bits; 0 off. Default 200000 in nc_server (nc_test bench: opt-in). the 512 GB Mac Studio, one-row decode, wal... |
| `NC_MOE_MMA_MIN` | bit-changing? | all | 160 | 160 | 160 | 160 | NemoChonk (Spark): the fewest prefill-row expert pairs in a step that use NC_MOE_MMA |
| `NC_SKINNY_MAX` | bit-changing? | all | 0 | 0 | 0 | 0 | NemoChonk (Spark, opt-in): bf16 linears of 9..N-row steps on gemm_bf16_skinny (weights streamed once, split-K tensor cores; a reorder, +2-8% benchb); 0 = off |
| `NC_SEL_HG` | bit-changing? | all | 4 | 4 | 4 | 4 | NemoChonk sparse-attention prefill (nc_attn_sel) runs 2 / 4 / 8 heads a threadgroup (0 or 1 = one a threadgroup, the 0.8.1 kernel), loading each selected K / V row once for all of them (MQA); per head the same arithmetic in the same order: same bits (pf082m, 22 Dec: pfprof 32k +8.6% Nano, +8.8% Flas... |
| `NC_IX_TILE` | bit-changing? | all | 1 | 1 | 1 | 1 | NemoChonk (Mac + Spark): tiled DSA indexer scoring (Mac nc_ix_score_t, Spark k_ix_score_t: each key read once per 16 rows; k_ix_score's arithmetic spelled out, byte-identical since 19 Dec); 0 = k_ix_score. 128k prefill with NC_IX_RADIX: 618 -> 872 tok/s (nc_check bench, DGX Spark) |
| `NC_IX_RADIX` | bit-changing? | all | 1 | 1 | 1 | 1 | NemoChonk (Mac + Spark): the DSA indexer's top-k threshold by an 8-bit radix select (4 passes over a row's scores instead of 32 bisection passes); the same threshold and keys; 0 = bisection |
| `NC_XMMA_MT` | bit-changing? | all | 4 | 4 | 4 | 4 | NemoChonk (Spark): k_xmma tiles of 16 x N pairs of one expert (1, 2 or 4); each dequantised weight slice serves N row groups; every row's mma sequence unchanged |
| `NC_ATTN_HG` | bit-changing? | all | 4 | 4 | 4 | 4 | NemoChonk (Spark): query heads per attention block; each K/V row is read once per group, bit-identical (1 = one head per block) |
| `NC_SNAP_SYS` | bit-changing? | all | 4096 | 4096 | 4096 | 4096 | nc_server (NemoChonk): a leading system prompt of >= N tokens gets a prefill chunk boundary and a state snapshot at its end, so a prompt with the same system prompt and a different question (a document pack after its warm) resumes there; slots holding one are reused last; no snapshot when the chunk ... |
| `NC_PF_SHORT` | bit-changing? | all | 32768 | 32768 | 32768 | 32768 | nc_server (NemoChonk): requests with at most N prompt tokens left to prefill take a round's prefill budget first, fewest left first; longer ones follow in arrival order (host only: same bits per request; one request alone is unchanged). 0 = arrival order for all (0.8.0) |
| `NC_PF_IDLE` | bit-changing? | all | -1* | -1* | -1* | -1* | nc_server (NemoChonk): prefill rows in a round with no request decoding (larger chunks read the routed experts' weights fewer times; rows compute the same in any chunk size); 0 = prefill_rows. 8192 costs ~5.7 GiB more scratch on Nano (59.5 -> 65.2 GiB allocated) for +7-10% served prefill on a Mac St... |
| `NC_PF_FLOOR` | bit-changing? | all | 128 | 128 | 128 | 128 | nc_server (NemoChonk), NC_PF_SHORT: the oldest longer prefill still gets this many rows a round while short ones go first (no starvation) |
| `NC_KEEPALIVE_S` | bit-changing? | all | 30 | 30 | 30 | 30 | nc_server (NemoChonk): a request still prefilling gets a keepalive event every N s, so the front end's INFERD_EVENT_TIMEOUT never abandons a long cold prompt; 0 = none (0.8.0) |

## ops (50)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `LOAD_CACHE` | bit-changing? | all | -1 | -1 | -1 | -1 | conversion cache for converted loads (LOAD_QUANT): -1 auto (write when the estimated start-up is over LOAD_BUDGET_S; always read a complete entry), 0 never read or write, 1 always write. Bytes from the cache equal a cold conversion (results/loaders-2026-11-28) |
| `LOAD_CACHE_DIR` | bit-changing? | all | - | - | - | - | conversion cache root (default <model dir>/../.inferd-cache: the model's own volume) |
| `LOAD_CACHE_GIB` | bit-changing? | all | 128 | 128 | 128 | 128 | conversion cache quota (GiB): least recently used entries of other checkpoints are removed to make room; a write that would not fit, or would leave under 8 GiB free on the volume, is skipped |
| `LOAD_BUDGET_S` | bit-changing? | all | 30 | 30 | 30 | 30 | start-up budget (s, user 28 Nov): a converted load estimated above it writes the conversion cache (LOAD_CACHE=-1) |
| `INK_RING_REPLY` | bit-changing? | inkling | 1024 | 1024 | 1024 | 1024 | ink_server: the longest reply after which a follow-up turn still resumes from the snapshot at its prompt's end (ring slack: 164 KB per row per slot, so 1024 costs ~168 MB a slot; lower it on tight boxes, at the price of a full re-prefill after longer replies). Read in tools/ink_server.mm |
| `DS_DSPARK_DUMP` | bit-changing? | deepseek | - | - | - | - | DeepSeek V4.1 DSpark: write every ingest's taps and every draft's candidates, logits and head rows to this file (offline reference check, tools/ds_dspark_ref.py; no effect on output) |
| `INFERD_HOME` | same-bits | all | - | - | - | - | install directory: build/core.metallib is read from here (default .) |
| `INFERD_NOCACHE` | same-bits | all | 1 | 1 | 1 | 1 | read the checkpoint past the file cache (aligned reads); 0 caches (warns when > 25% of RAM or > 50% of free memory) |
| `INFERD_PRESET` | same-bits | all | - | - | - | - | quality preset: exact (the default), fast (exact + KV8 + ATTN_IQ; Inkling INK_W8=2; DeepSeek DS_REPLAY=1; Qwen4-35B-A3B QA8_W8=1), ane (exact + the 32-unit Neural Engine FFN split in prefill, an approximation) or legacy (the pre-21-Nov defaults, comparisons only) |
| `INFERD_MAX_LINE_MIB` | same-bits | all | 0* | 0* | 0* | 0* | largest request line (MiB) [default: a max_ctx prompt as image rows when there is a tower, 64..4096] |
| `INFERD_INBOX_MIB` | same-bits | all | 0* | 0* | 0* | 0* | bytes queued from one client (MiB): parsed requests, 128 B a token [default: max(512, INFERD_MAX_LINE_MIB's default, running sequences x max_ctx x 128 B)] |
| `INFERD_OUT_MIB` | same-bits | all | 64 | 64 | 64 | 64 | bytes queued to one client before it is dropped (MiB) |
| `INFERD_OUT_STALL_S` | same-bits | all | 30 | 30 | 30 | 30 | seconds a client may stall reading before it is dropped |
| `KV_FIT` | bit-changing? | all | 0 | 0 | 0 | 0 | an explicit kv_gib over the GPU budget is lowered to fit (default: warn) |
| `ELASTIC_KV` | bit-changing? | all | 0 | 0 | 0 | 0 | elastic KV pool (issue #24): a fixed virtual block space with physical extents mapped as the pool grows and shrinks inside a KV budget shared with other engines on this Mac (KV_LEDGER); kv_gib becomes the minimum. Needs Metal placement sparse buffers (macOS 26.4+) |
| `KV_MIN_GIB` | bit-changing? | all | 0* | 0* | 0* | 0* | elastic KV: GiB this engine always keeps [default: the kv_gib argument] |
| `KV_MAX_GIB` | bit-changing? | all | 0* | 0* | 0* | 0* | elastic KV: the virtual block space and the largest lease (GiB) [default: the shared budget, else the GPU budget less this engine's fixed memory and the headroom] |
| `KV_SHARED_GIB` | bit-changing? | all | 0* | 0* | 0* | 0* | elastic KV: the KV budget the engines on this Mac share (GiB; the last engine started with it sets it) [default: the GPU budget less the headroom and every engine's fixed memory] |
| `KV_LEDGER` | bit-changing? | all | * | * | * | * | elastic KV: the shared ledger file (flock on <file>.lock) [default: ~/.inferd/kv-budget.json] |
| `ELASTIC_COLD_S` | bit-changing? | all | 30 | 30 | 30 | 30 | elastic KV: an extent untouched this long may be reclaimed for another engine (its cache-only chains evicted, to the SSD tier when on) |
| `ELASTIC_START_WAIT_S` | bit-changing? | all | 60 | 60 | 60 | 60 | elastic KV: how long a start waits for other engines to give back its minimum |
| `KV_MARGIN_GIB` | bit-changing? | all | 0* | 0* | 0* | 0* | GPU budget headroom left by auto KV sizing [default: 1.5 GiB, or 12% of budgets above 64 GiB] |
| `ANE_MARGIN_GIB` | bit-changing? | qwen dense | 0.5 | 0.5 | 0.5 | 0.5 | GPU budget headroom for the ANE split's surfaces |
| `DRAFT_AUTO_AGENTS` | bit-changing? | qwen4-35b (run.sh) | 0 | 0 | 0 | 0 | run.sh, Qwen4-35B-A3B on the Mac, opt-in: with no --draft / DRAFT / MTP set and DRAFT_AUTO_AGENTS < --agents <= DRAFT_AUTO_MAX_AGENTS, start with RadixArk's DFlash2 drafter (q4-dflash, blocks of 8) instead of the MTP head when it is on disk at its pinned revision and KV still holds the agents' conte... |
| `DRAFT_AUTO_MAX_AGENTS` | bit-changing? | qwen4-35b (run.sh) | 128 | 128 | 128 | 128 | run.sh, Qwen4-35B-A3B on the Mac: the upper end of DRAFT_AUTO_AGENTS' band; above this many --agents the start keeps the MTP head (which does not draft above 4 decoders), since DFlash2 costs more than it saves there (0 = no bound) |
| `DRAFT_CHOICE` | bit-changing? | qwen4-35b (run.sh) | - | - | - | - | run.sh, Qwen4-35B-A3B on the Mac: which drafter a start uses when neither --draft nor DRAFT / MTP is given: auto (the default) = the per-machine table (run.sh q4_draft_table, docs/RUN.md: the fastest drafter measured for this chip class and --agents band, falling back when a drafter is not on disk o... |
| `VISION_MARGIN_GIB` | bit-changing? | all | 0* | 0* | 0* | 0* | GPU budget headroom for the front end's vision tower [default: 1 GiB with VISION=1 on budgets up to 64 GiB, else 0] |
| `PF8_KV_FRAC` | bit-changing? | all | 1 | 1 | 1 | 1 | PF8 auto: KV room (x max_running x max_ctx) the copies must leave |
| `DS_STEP` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | run.sh, DeepSeek V4.1 (dsopt, 19 Dec): ds_server's step_tokens, the rows one prompt chunk (or one packed prefill step) holds; 0 = run.sh's default. A request's last-position logits are the same bits at chunks of 2048 and 8192 (dso-prof-1, 32k) [default: 2048] |
| `PREFILL_STEP` | bit-changing? | all | 0* | 0* | 0* | 0* | rows a step may hold while nothing decodes [default: 8192 for Flash-Next, else 0] |
| `PLE_SSD` | bit-changing? | all | -1* | -1* | -1* | -1* | Qwen4 PLE n-gram table: 1 = left on SSD (rows gathered on the host), 0 = in GPU memory, -1 = auto [default: -1 (auto: table > RAM / 4)] |
| `RESIDENCY` | same-bits | all | 0* | 0* | 0* | 0* | MTLResidencySet over every buffer [default: on with ANE_UNITS > 0 or without neural accelerators, else off] |
| `KEEPWARM_MS` | bit-changing? | all | 0 | 0 | 0 | 0 | with a residency set: submit an empty-work command buffer every N ms so macOS does not unwire and compress the weights while the server is idle (0 = off) |
| `SPILL_DIR` | same-bits | all | - | - | - | - | SSD tier directory (off unless set) |
| `SPILL_GIB` | same-bits | all | 64 | 64 | 64 | 64 | SSD tier quota (GiB) |
| `SPILL_PERSIST` | same-bits | all | 0 | 0 | 0 | 0 | SSD tier survives restarts |
| `SPILL_FREE_PCT` | same-bits | all | 50 | 50 | 50 | 50 | SSD tier quota cap (0.8.3, IDEAS #170): the quota is at most this share of the volume's free space at start, less SPILL_FREE_FLOOR_GIB (plus what a persistent tier already holds), and never above SPILL_GIB; logged when it lowers the quota. 100 with floor 0 = SPILL_GIB as given |
| `SPILL_FREE_FLOOR_GIB` | same-bits | all | 4 | 4 | 4 | 4 | SSD tier quota cap: GiB of the free space it never counts (with SPILL_FREE_PCT); a quota under one context's files turns the tier off, logged |
| `SNAP_TTL_H` | same-bits | all | 24 | 24 | 24 | 24 | snapshot tiers (0.8.3, IDEAS #172; Mac SSD tier, and the DGX Spark SNAP_DIR / DS_SNAP_DIR tiers): an entry not used for this many hours is removed, at start and every SNAP_SWEEP_S while running, through the tier's own accounting. 0 = no age limit (before 0.8.3). Pinned entries follow SNAP_PIN_TTL_H |
| `SNAP_PIN_TTL_H` | same-bits | all | 0 | 0 | 0 | 0 | snapshot tiers: the same age limit for pinned entries (Mac: named contexts and sessions; DGX Spark: at least SNAP_PIN_MIN tokens). 0 = never by age (the size cap still applies) |
| `SNAP_FOREIGN_DAYS` | same-bits | all | 7 | 7 | 7 | 7 | snapshot tiers: at start, files of another build or configuration idle for this many days are removed and logged with their count and bytes (Mac: other ports' stopped SSD tiers beside SPILL_DIR, spill-*/inferd-spill with an owner marker and a free lock; DGX Spark: other signatures' .fntier files, un... |
| `SNAP_SWEEP_S` | same-bits | all | 300 | 300 | 300 | 300 | snapshot tiers: seconds between a running engine's expiry passes (0 = at start only) |
| `WARMUP` | same-bits | all | 1 | 1 | 1 | 1 | warm-up requests before the socket listens |
| `SPEC_ROWS` | bit-changing? | qwen dense (dflash2) | 0* | 0* | 0* | 0* | verify rows the drafter scratch, logits and GDN tapes are sized for (0: the old sizing) [default: Scheduler::spec_rows_cap(max_running, drafter block)] |
| `DS_DEC_PER_PF` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek server with DS_CLASS (0, ds-mac 15 Dec: every waiting prompt chunk runs before the next decode step): decode steps between two prompt-chunk steps while both kinds wait (1 = alternate; more favours the decoding requests over the prefilling ones). Scheduling only: replies do not change |
| `DS_SEQ_CAP` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | DeepSeek server: tokens per sequence slot [default: max_ctx] |
| `DS_CACHE_SEQS` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | DeepSeek server: finished sequences kept for reuse [default: 2 x max_running] |
| `MTP_TAPES` | bit-changing? | flash-next, qwen4-35b | 1* | 1* | 1* | 1* | Qwen4-35B-A3B MTP head: GDN rollback tapes sized for the verify rows a step can carry (max_seqs x block) instead of every prefill row (~1 GiB at 1,024 rows); 0 = every prefill row, as 0.8.0. Before cd68918 (BatchState carries io.spec_end) it produced degenerate replies with 2+ sequences (rc.1 / rc.2... |
| `PRETOUCH` | same-bits | all | 0 | 0 | 0 | 0 | touch every page of each GPU buffer when it is allocated (it is zero then): the whole footprint is physical at load, so a server that does not fit fails at load rather than at its first step, when the untouched KV pool and scratch are first backed (GLM-5.3-Flash, 256 GB Studio, 23 Nov: free fell 30 ... |
| `INFERD_KNOBS` | same-bits | all | 0 | 0 | 0 | 0 | 1 (or --knobs): print the knob table (class, landing class, models, default, exact / fast / legacy / ane values, resolved value) after the preset layer, then exit; no model is loaded |

## debug (48)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `GG_DIAG` | experimental | all | 0 | 0 | 0 | 0 | Timing only (lane pf082m), wrong outputs: GGUF_NATIVE 32-row expert GEMMs with 1 = only the first K slice's weights decoded, 2 = no matmuls; splits gqmm time into decode, matmul and staging |
| `LOOP_STATS` | experimental | all | 0 | 0 | 0 | 0 | LOOP: per step, the relative change of the core's exit state between passes (\|\|s_p - s_{p-1}\|\| / \|\|s_{p-1}\|\|, every row) into a host-readable buffer (decode_test / research tools) |
| `INK_ARGMAX_CHECK` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server: copy every row's logits to the host and abort if the GPU greedy pick (ink_argmax) differs from the host scan (testing). Read in tools/ink_server.mm |
| `INK_SPLIT_ONLY` | experimental | inkling | 0 | 0 | 0 | 0 | Inkling 2 Mini: every sequence on the split-K attention, also chunks of 16+ rows (testing; other bits than the tiled route). Read in models/inkling/model.h |
| `INK_TRACE` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server: one stderr line per step (rows by kind, step and drafter ms) and per request event. Read in tools/ink_server.mm |
| `INK_TRACE_EXP` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server, with INK_TRACE: each step line carries ex=U/M, the distinct (layer application, expert) pairs the step's rows selected of the M it could select (one small copy per application). M6 12 x 4k: step ms = 75.7 + 42.2 per 1,000 pairs, r = 0.93. Read in tools/ink_server.mm |
| `INK_MEMLOG` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server: every N steps one stderr line with Metal's allocated size and the process footprint (IDEAS #98); 0 = off. Read in tools/ink_server.mm |
| `INK_LOOP_POOL` | experimental | inkling | 1 | 1 | 1 | 1 | ink_server: one autorelease pool per loop iteration (IDEAS #98); 0 = main's single pool, as before 23 Nov. Allocated size and footprint are flat either way on the M6 (12 x 4k, 1,536 steps). Read in tools/ink_server.mm |
| `NAX_ON_NONAX` | experimental | all | 0 | 0 | 0 | 0 | allow MLX-NAX kernels on a GPU without neural accelerators (wrong results; experiments only) |
| `DS_ROWS_TCHK` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 DS_ROWS_T diagnostic: every tile call also runs the reference row kernel into a scratch and counts differing bytes on the GPU (ds_gen prints the table per shape); slow |
| `QSA_SEL_MEM` | experimental | flash-next | 0 | 0 | 0 | 0 | Qwen4 sparse attention: 1 = always use the memory-reading top-k selection (qsa_select_mem; the default uses it past QSA_SEL_VMAX x 1,024 groups). Same selections, slower at shorter contexts: for checking that both paths agree |
| `DS_X3_DIAG` | experimental | deepseek | 0 | 0 | 0 | 0 | Timing only (lane pf082m), wrong outputs: DeepSeek EXL3 prefill expert GEMMs (x3_mm64n, 2.5 / 3 bits) with 1 = no trellis decode (constant weights), 2 = no matmuls; splits x3_mm64n time into decode and matmul |
| `INFERD_DEBUG` | experimental | all | 0 | 0 | 0 | 0 | scheduler and server debug log |
| `X1_CHECK` | experimental | all | 0 | 0 | 0 | 0 | StepPipeline test: every GPU pick against the host argmax of the same logits, and every GPU-fed token against the host's; abort on a difference |
| `X1_PROF` | experimental | all | 0 | 0 | 0 | 0 | scheduler: where a lone decoder's step time goes (timing only): a summary line to stderr every N such steps (wall vs GPU, submissions, host waits; refactor X1) |
| `SKIP` | experimental | all | - | - | - | - | skip named parts of a step (timing only; wrong results) |
| `PSO_LOG` | experimental | all | 0 | 0 | 0 | 0 | log every pipeline creation |
| `ALLOC_LOG` | experimental | all | 0 | 0 | 0 | 0 | log GPU allocations >= 1 GiB |
| `ALLOC_LOG_MIB` | experimental | all | 0 | 0 | 0 | 0 | log GPU allocations >= N MiB |
| `PROF_KERNELS` | experimental | all | 0 | 0 | 0 | 0 | per-kernel GPU time |
| `DISPATCH_HIST` | experimental | all | 0 | 0 | 0 | 0 | dispatch histogram |
| `TAPE_COPY` | experimental | all | 0 | 0 | 0 | 0 | every verify step on the tape copy path (outputs must stay byte-identical) |
| `TREE_SKIP` | experimental | qwen dense (dflash2) | 0 | 0 | 0 | 0 | tree timing: skip parts |
| `SPILL_DEBUG` | experimental | all | 0 | 0 | 0 | 0 | SSD tier debug log |
| `SNAP_GEN_FORCE` | experimental | all | 0 | 0 | 0 | 0 | force decode snapshots |
| `SNAP_CAPTURE_CHECK` | experimental | all | 0 | 0 | 0 | 0 | SNAP_CAPTURE test: byte-compare each capture whose block committed exactly to its boundary with the sequence's own state (counts at disconnect) |
| `SNAP_CAPTURE_SHIFT` | experimental | all | 0 | 0 | 0 | 0 | SNAP_CAPTURE negative control: store the state after k + this many rows under the boundary (wrong state on purpose; tests only). -1 stays eligible where SNAP_CAPTURE_CHECK compares (computed == boundary), so CHECK must report DIFF; +1 never reaches the check |
| `MTP_IDS_CHECK` | experimental | flash-next, qwen4-35b | 0 | 0 | 0 | 0 | MTP: check draft ids |
| `MTP_SKIP_DRAFT` | experimental | flash-next, qwen4-35b | 0 | 0 | 0 | 0 | MTP: junk drafts (test) |
| `DRAFT_SKIP` | experimental | qwen dense (dflash2) | 0 | 0 | 0 | 0 | drafter timing: 1 attn, 2 MLP, 4 head |
| `MOE_STATS` | experimental | qwen moe, flash-next | 0 | 0 | 0 | 0 | MoE routing statistics |
| `CASCADE_STATS` | experimental | all | 0 | 0 | 0 | 0 | cascade attention statistics |
| `ANE_DEBUG` | experimental | qwen dense | 0 | 0 | 0 | 0 | ANE split output checks |
| `ANE_PROF` | experimental | qwen dense | 0 | 0 | 0 | 0 | ANE split timing |
| `NAX_X` | experimental | all | - | - | - | - | attention timing experiments (wrong results) |
| `NAX_VPRE` | experimental | all | 0 | 0 | 0 | 0 | attention timing experiment |
| `DUMP_LAYERS` | experimental | all | - | - | - | - | decode_test: residuals after these layers |
| `DUMP_FILE` | experimental | all | - | - | - | - | decode_test: DUMP_LAYERS output file |
| `PLE_DUMP` | experimental | all | - | - | - | - | decode_test check: write the last step's PLE buffers (host rows, kv out, k, gv) to this file prefix |
| `LOGITS_ALL` | experimental | all | - | - | - | - | decode_test check with chunk 1: every position's logits, float32 [T][vocab], to <prefix>_<b+1>.f32 per sequence (fidcmp.py's input) |
| `DS_PROF` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek per-section timing |
| `DS_TOPK_CHECK` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek: run the host top-k beside the GPU's and compare every row (flushes; testing) |
| `DS_XSKIP` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek (timing only, outputs wrong): 1 drops the routed gate/up and down GEMVs, 2 only down, 3 only gate/up |
| `HY_GPU_TIME` | experimental | all | 0 | 0 | 0 | 0 | Hy4 ops context: record GPU time per command buffer |
| `HY_PROF` | experimental | all | 0 | 0 | 0 | 0 | Hy4 ops context: per-dispatch profile |
| `PLE_IDS_STALE` | experimental | all | 0 | 0 | 0 | 0 | A/B only (wrong outputs): DFlash2 verify rows on Qwen4 keep the host's placeholder PLE n-gram ids, as 0.7.0 / 0.7.1 did |
| `NC_SYNC` | experimental | all | 0 | 0 | 0 | 0 | NemoChonk (Spark, debug): synchronise after every kernel to locate a CUDA error |
| `NC_STEP_LOG` | experimental | all | 0 | 0 | 0 | 0 | nc_server: every N plain rounds, the mean wall ms a round split into outside / plan / step (GPU) / token handling; same bits |

## experiment (42)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `AQ_EMU` | experimental | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): emulate int8 activations on prefill GEMM inputs (Qwen3.5-family dense linears): quantise-dequantise every N values (16 / 32 / 64 / 128) with absmax / 127; 0 off |
| `AQ_ROT` | experimental | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): with AQ_EMU, rotate each block of N values (64 / 128 / 256 / 512) by an orthonormal Hadamard before quantising and back after (rotation with exact weights: an upper bound); 0 none |
| `AQ_SKIP` | experimental | all | 0 | 0 | 0 | 0 | EXPERIMENT (lane pf082m): AQ_EMU skips these linears: 1 in_proj, 2 out_proj, 4 gate_up, 8 down, 16 lm_head |
| `AQ_MIN` | experimental | all | 256 | 256 | 256 | 256 | EXPERIMENT (lane pf082m): AQ_EMU applies to steps of at least this many rows |
| `INK_DEC_NAX` | experimental | inkling | 0 | 0 | 0 | 0 | Inkling 2 Mini: row-class rows past INK_ROWK on the NAX tiled attention instead of split-K. Measured slower (M5 Pro 8k: +13-25% a step at 9-32 rows): kept for A/B only. Read in models/inkling/model.h |
| `WXA16P_MIN` | experimental | qwen dense | 0 | 0 | 0 | 0 | prefill experiment: rows from which 4-bit linears use wxa16 prefill tiles (0 off) |
| `WXA16P_TM` | experimental | qwen dense | 64 | 64 | 64 | 64 | wxa16 prefill row tile (32/64) |
| `WXA16P_NSG` | experimental | qwen dense | 4 | 4 | 4 | 4 | wxa16 prefill simdgroups (64-row tile: 4/8) |
| `WXA16_STAGE` | experimental | qwen dense | 0 | 0 | 0 | 0 | wxa16 4-bit: stage KS groups of raw codes in threadgroup memory (0 = read the tensor from device memory) |
| `WXA16T_PTM` | experimental | qwen dense | 0 | 0 | 0 | 0 | tile-major prefill: 0 = qmmt (MLX qmm with a tile-major loader, MLX bits); 16 = the decode tile; 32 / 64 = wxa16t row tiles (slow) |
| `WXA16T_PNSG` | experimental | qwen dense | 4 | 4 | 4 | 4 | tile-major prefill: simdgroups (tiles) per threadgroup |
| `ATTN_V1` | experimental | all | 0 | 0 | 0 | 0 | the old attention kernels |
| `NO_NAX_ATTN` | experimental | all | 0 | 0 | 0 | 0 | no attn_paged_nax |
| `DEFER_SPLIT` | experimental | all | 0 | 0 | 0 | 0 | deferred split-K |
| `CASCADE` | experimental | all | 0 | 0 | 0 | 0 | cascade attention |
| `CASCADE_MIN` | experimental | all | 64 | 64 | 64 | 64 | cascade attention from this many shared tokens |
| `CASCADE_TGS` | experimental | all | 256 | 256 | 256 | 256 | cascade attention threadgroups |
| `PF8_HC` | experimental | all | 0 | 0 | 0 | 0 | PF8 for the hyper-connection projections |
| `PF8_TILE` | experimental | all | 0 | 0 | 0 | 0 | PF8 tile: 0 128x128, 1 64x128, 2 128x64 |
| `W4A8_NSG` | experimental | all | 4 | 4 | 4 | 4 | W4A8 simdgroups per tile |
| `W4A8_NSGW` | experimental | all | 4 | 4 | 4 | 4 | W4A8 simdgroups for 32/64-row tiles |
| `FN_GQMM_BM` | experimental | flash-next | 0 | 0 | 0 | 0 | Flash-Next gathered qmm tile rows |
| `FN_GQMM_SFX` | experimental | flash-next | - | - | - | - | Flash-Next gathered qmm kernel variant suffix |
| `FN_QSA_SPLITS` | experimental | flash-next | 0 | 0 | 0 | 0 | Flash-Next QSA splits |
| `FN_SPLIT_PF` | experimental | flash-next | 0 | 0 | 0 | 0 | Flash-Next: split prompt steps into command buffers too |
| `DRAFT_ATTN_ONE` | experimental | qwen dense (dflash2) | 0 | 0 | 0 | 0 | drafter attention one row per threadgroup |
| `PREFILL_PRIORITY` | experimental | all | 1 | 1 | 1 | 1 | old prefill priority rule |
| `SNAP_REDUNDANT` | experimental | all | 1 | 1 | 1 | 1 | evict redundant snapshots first |
| `SPEC_FILL_PRIO` | experimental | qwen dense (dflash2) | 1 | 1 | 1 | 1 | SPEC_FILL rows by priority |
| `TREE_GPU` | experimental | qwen dense (dflash2) | 0 | 0 | 0 | 0 | build token trees on the GPU |
| `COPY_SOLO` | experimental | qwen dense (dflash2) | 0 | 0 | 0 | 0 | context-copy for a lone decoder only |
| `DS_ATTN2` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek: the first (barrier per key) attention kernel |
| `DS_ATTN_MMA_ROWS` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek simdgroup-matrix attention from this many rows (3.5x slower) |
| `DS_NAIVE_INDEX` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek: naive indexer |
| `DS_NO_BF16_GEMM` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek: no bf16 GEMMs |
| `DS_DEC_SPLIT` | experimental | deepseek | 0 | 0 | 0 | 0 | ds_server (with DS_CLASS): > 0 caps a decode step at min(DS_ROWS, 32) rows when DS_ROWS > 0. Read in tools/ds_server.mm |
| `DS_GQMV_K` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek ds_gqmv (DS_GQMV): only the projection with this K (5120 gate/up, 2304 down); 0 = every projection (timing) |
| `DS_ROWS_X` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek ds_rows: > 0 picks the ds_rowsx variant (timing) |
| `DS_XL` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek routed experts on ds_xl (MLX's gather bodies) with PF * 10 + NSG, e.g. 14; 0 off (timing) |
| `DS_XL_K` | experimental | deepseek | 0 | 0 | 0 | 0 | DS_XL: only the projection with this K; 0 = every projection |
| `HY_NO_QMV` | experimental | all | 0 | 0 | 0 | 0 | Hy4: no qmv (MLX's qmm at every row count) |
| `NC_MOE_GROUP_ALL` | experimental | all | 0 | 0 | 0 | 0 | NemoChonk (Spark, test): also group prefill-row experts by expert on the GEMV path (no gain on CUDA) |

## tool (80)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `INK_BENCH_ROWKS2` | tooling | inkling | - | - | - | - | ink_test bench: a second pass over the B list with these route codes (INK_ROWK value + 100 for INK_DEC_NAX + 200 for INK_HEAD_NAX). Read in tools/ink_test.mm |
| `INK_MAX_TOKENS` | tooling | inkling | 1024 | 1024 | 1024 | 1024 | ink_test: rows per step the model is built for (the prefill chunk of bench). Read in tools/ink_test.mm |
| `INK_MAX_CTX` | tooling | inkling | 8704 | 8704 | 8704 | 8704 | ink_test: tokens per slot (logits / gen / repeat / batch). Read in tools/ink_test.mm |
| `INK_BENCH_PF` | tooling | inkling | 1 | 1 | 1 | 1 | ink_test bench: sequences prefilled together per step. Read in tools/ink_test.mm |
| `MTP_TABLE_NEG` | tooling | flash-next, qwen4-35b | 0 | 0 | 0 | 0 | mtp_table_test negative control: 1 judges draft coverage against the slot's previous table (the Spark ordering); the test must then fail. Read in tools/mtp_table_test.cc |
| `INK_BENCH_REFILL` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test bench: re-prefill every slot for each B (default: slots are kept across the B list). Read in tools/ink_test.mm |
| `INK_BENCH_ROWKS` | tooling | inkling | - | - | - | - | ink_test bench: a comma list of INK_ROWK values, one decode loop each on the same slots. Read in tools/ink_test.mm |
| `INK_BENCH_DSPARK` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test bench: attach the DSpark drafter (the context update's prefill cost). Read in tools/ink_test.mm |
| `INK_PROF_DECODE` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test bench with PROF_KERNELS=1: profile the decode steps only, one table per B. Read in tools/ink_test.mm |
| `INK_SPEC_PRINT` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test spec: print the generated ids. Read in tools/ink_test.mm |
| `A8` | tooling | all | 0 | 0 | 0 | 0 | ane_probe: int8 activations |
| `BENCH_SHARED` | tooling | all | 0 | 0 | 0 | 0 | decode_test bench: shared prefix tokens |
| `BENCH_SHUFFLE` | tooling | all | 0 | 0 | 0 | 0 | decode_test bench: scattered KV blocks |
| `BENCH_VARIANTS` | tooling | all | - | - | - | - | decode_test bench: SKIP variants |
| `COUNT_DISPATCHES` | tooling | all | 0 | 0 | 0 | 0 | decode_test: dispatches per step |
| `STEP_TIMES` | tooling | all | 0 | 0 | 0 | 0 | decode_test: per-step times |
| `FN_GEMM_VARIANTS` | tooling | flash-next | - | - | - | - | fn_gemm variants |
| `QSA_STATS_STEPS` | tooling | flash-next | 0 | 0 | 0 | 0 | qsa_stats per-step times |
| `SKIP_DRAFT` | tooling | all | 0 | 0 | 0 | 0 | spec_test: no drafter |
| `SPEC_LENS` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test prompt lengths |
| `SPEC_OUT` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test output file |
| `SPEC_PROF` | tooling | qwen dense (dflash2) | 0 | 0 | 0 | 0 | spec_test cycle profile |
| `SPEC_REF` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test reference outputs |
| `SPEC_STRICT` | tooling | qwen dense (dflash2) | 0 | 0 | 0 | 0 | spec_test: fail on divergence |
| `SPEC_TRACE` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test trace file |
| `SPLIT_DRAFT` | tooling | all | 0 | 0 | 0 | 0 | spec_test: chain run with the tree's split |
| `TMPDIR` | tooling | all | - | - | - | - | temporary directory |
| `TREE_SIM` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test tree simulation budgets |
| `TREE_SIM_DUMP` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test tree simulation dump |
| `TREE_SIM_KIDS` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test tree simulation kids |
| `TREE_SIM_TEMPS` | tooling | qwen dense (dflash2) | - | - | - | - | spec_test tree simulation temperatures |
| `WEIGHTS_TEST_METALLIB` | tooling | all | - | - | - | - | weights_test metallib |
| `WEIGHTS_TEST_VERBOSE` | tooling | all | 0 | 0 | 0 | 0 | weights_test: keep the children's stderr |
| `ANE_H` | tooling | qwen dense | 0 | 0 | 0 | 0 | ane_probe: hidden size |
| `DS_MM_ALL` | tooling | deepseek | 0 | 0 | 0 | 0 | ds_mm_test: every shape |
| `DS_MM_ONLY` | tooling | deepseek | - | - | - | - | ds_mm_test: one shape by name |
| `DS_MM_T` | tooling | deepseek | 5 | 5 | 5 | 5 | ds_mm_test: rows |
| `DS_XL_E` | tooling | deepseek | 64 | 64 | 64 | 64 | ds_xl_test: experts |
| `DS_XL_NC` | tooling | deepseek | 40 | 40 | 40 | 40 | ds_xl_test: calls |
| `DS_XT_E` | tooling | deepseek | 16 | 16 | 16 | 16 | ds_xqmv_test: experts |
| `DS_XT_SHARE` | tooling | deepseek | -1 | -1 | -1 | -1 | ds_xqmv_test: share of rows on one expert (-1 random) |
| `FLEET_N` | tooling | all | 160 | 160 | 160 | 160 | snapgap_test fleet sweep: agents |
| `FLEET_PRIME` | tooling | all | 0 | 0 | 0 | 0 | snapgap_test: prime mode |
| `FLEET_SNAP_GEN` | tooling | all | - | - | - | - | snapgap_test: SNAP_GEN for the fleet runs |
| `FLEET_SWEEP` | tooling | all | 0 | 0 | 0 | 0 | snapgap_test: fleet sweep |
| `FLEET_VERBOSE` | tooling | all | 0 | 0 | 0 | 0 | snapgap_test: per-turn lines |
| `INV_SCEN` | tooling | all | - | - | - | - | inv_dump: scenarios |
| `INV_SPILL_DIR` | tooling | all | - | - | - | - | inv_dump: SSD tier directory |
| `KB_CONC` | tooling | flash-next | 0 | 0 | 0 | 0 | fn_kbench: concurrent encoder |
| `KB_LIB_A` | tooling | flash-next | - | - | - | - | fn_kbench: second metallib |
| `KB_M` | tooling | flash-next | 1 | 1 | 1 | 1 | fn_kbench: rows |
| `KB_QCMP` | tooling | flash-next | 0 | 0 | 0 | 0 | fn_kbench: compare two libraries |
| `KB_QMVS` | tooling | flash-next | - | - | - | - | fn_kbench: qmvs kernel |
| `KB_QMVS_A` | tooling | flash-next | - | - | - | - | fn_kbench: qmvs kernel in library A |
| `KB_RLOG` | tooling | flash-next | - | - | - | - | fn_kbench: router logits sigma |
| `KB_ROUTER` | tooling | flash-next | - | - | - | - | fn_kbench: router kernel |
| `KB_WIDE` | tooling | flash-next | 0 | 0 | 0 | 0 | fn_kbench: wide-range inputs |
| `KO_STEPS` | tooling | deepseek | 64 | 64 | 64 | 64 | ds_gen: steps per knock-out |
| `QD_RELM` | tooling | all | 0 | 0 | 0 | 0 | qdump: recompute the scored rows' lm_head at M <= 2 |
| `QD_SEQS` | tooling | all | - | - | - | - | qdump: sequences |
| `ASYNC_ONLY` | tooling | all | 0 | 0 | 0 | 0 | snapgap_test: run only the SPILL_ASYNC tight-pool cases (spillfix) |
| `QD_MID` | tooling | all | - | - | - | - | qdump: M:RM splits the history at M ([M, P) in RM-row steps; capflip follow-up emulation) |
| `QD_IQ_HIST` | tooling | all | - | - | - | - | qdump: 0\|1 sets ATTN_IQ for the history only (the scored tail keeps the preset's value; capfast) |
| `QSA_IX_DUMP` | tooling | flash-next | - | - | - | - | qsa_ix_test: dump partials |
| `QSA_IX_TIME` | tooling | flash-next | - | - | - | - | qsa_ix_test: timing |
| `QSA_IX_TIME_FEW` | tooling | flash-next | 0 | 0 | 0 | 0 | qsa_ix_test: fewer timing arms |
| `SIM_BUDGETS` | tooling | all | - | - | - | - | tree_sim: budgets (12,16) |
| `SIM_DECAYS` | tooling | all | - | - | - | - | tree_sim: decays (0) |
| `SIM_DEPTHS` | tooling | all | - | - | - | - | tree_sim: depths (15) |
| `SIM_KIDS` | tooling | all | - | - | - | - | tree_sim: kids (4) |
| `SIM_SLOPES` | tooling | all | - | - | - | - | tree_sim: slopes (0) |
| `SIM_TEMPS` | tooling | all | - | - | - | - | tree_sim: temperatures (1,1.5,2) |
| `TAIL_NOWS` | tooling | all | 0 | 0 | 0 | 0 | snapgap_test: control, no tails |
| `TAIL_ONLY` | tooling | all | - | - | - | - | snapgap_test: one tail scenario |
| `NC_BENCH_NOFILL` | tooling | all | 0 | 0 | 0 | 0 | nc_test benchb: skip the prefill (cache values are zeros). NOT for MoE A/Bs: empty contexts concentrate routing on a few experts and overstate grouped / sorted expert gains (18 Dec: +29-35% no-fill vs +6-12% filled and +7-10% served) |
| `NC_SPLIT_AT` | tooling | all | 0 | 0 | 0 | 0 | nc_test / nc_check logits: an extra prefill chunk boundary at this position (the split nc_server makes at a long system prompt's end, NC_SNAP_SYS), for the split-vs-unsplit KL gate; 0 = none |
| `PFPROF_DUMP` | tooling | all | - | - | - | - | nc_test pfprof (lane pf082m): file for every step's last-row logits (fp32) of the last rep |
| `NC_STRIDE` | tooling | all | 1 | 1 | 1 | 1 | nc_test / nc_check logits: write every Nth position's logits |
| `NC_DECODE_TAIL` | tooling | all | 0 | 0 | 0 | 0 | nc_test / nc_check logits: run the last N positions as one-row decode steps |
| `MONGRELKV_CONFORMANCE_DIR` | tooling | all | - | - | - | - | path to canonical MongrelKV conformance directory for host tests |

## frontend (79)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `DRAFT_REASON` | tooling | front end | - | - | - | - | run.sh: set by a Qwen4-35B-A3B start to say which drafter it chose and why (the same text as its `run.sh: drafter:` line); informational, read by nothing |
| `NC_VISION_BF16` | tooling | front end | 0 | 0 | 0 | 0 | NemoChonk vision tower in bf16 compute (does NOT hold parity: adapter cosine 0.975 vs 0.9995; Spark: torch tower in bf16) |
| `NC_VISION_WSTORE` | tooling | front end | - | - | - | - | NemoChonk vision (Mac): f32 = store the tower's weights as f32 copies; default bf16 storage upcast per matmul (same numbers, 3.1 vs 6.2 GiB) |
| `NC_VISION_F32_LAYERS` | tooling | front end | - | - | - | - | NemoChonk vision (test): with NC_VISION_BF16, tower layers kept in f32 |
| `NC_VISION_STATS` | tooling | front end | 0 | 0 | 0 | 0 | NemoChonk vision (test): print per-layer activation maxima |
| `NC_VISION_PATCH_BUDGET` | tooling | front end | 12100 | 12100 | 12100 | 12100 | NemoChonk vision (Spark front end, vision_torch.py): patches per tower pass; images are batched under it, attention per image |
| `INFERD_NC_THINK_OFF` | tooling | front end | - | - | - | - | NemoChonk profile: low = thinking-off is plain effort low (default: effort low + an empty [THINK][/THINK]) |
| `INFERD_NC_THINK_HISTORY` | tooling | front end | 0 | 0 | 0 | 0 | NemoChonk profile, thinking off: 1 = the empty [THINK][/THINK] is shown before earlier replies too, so a next turn continues the cached tokens |
| `INFERD_GLIMMER_EFFORT` | tooling | front end | - | - | - | - | Muse Glimmer profile: reasoning_effort when a request names none (low / medium / high / xhigh; default medium, not the template's xhigh) |
| `INFERD_API_KEY` | tooling | front end | - | - | - | - | front end |
| `INFERD_EQUIVALENT` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_EVENT_QUEUE` | tooling | front end | - | - | - | - | front end |
| `INFERD_CLIENT_STALL` | tooling | front end | - | - | - | - | front end |
| `INFERD_EVENT_TIMEOUT` | tooling | front end | - | - | - | - | front end |
| `INFERD_GEN_SNAP` | tooling | front end | - | - | - | - | front end |
| `INFERD_HOST` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_DECODE` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_DECODE_TIMEOUT` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_FILES` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_MAX_COUNT` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_REQ_BYTES` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_REQ_PIXELS` | tooling | front end | - | - | - | - | front end |
| `INFERD_IMAGE_URLS` | tooling | front end | - | - | - | - | front end |
| `INFERD_LOGS` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_MACOS` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_MAX_BODY_MB` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_CONTEXT_MB` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_CONTEXTS` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_INFLIGHT` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_INFLIGHT_MB` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_MESSAGES` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_MODEL_LEN` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_N` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_OUTPUT_TOKENS` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_PREPROCESS` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_PROMPT_CHARS` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_PROMPT_TOKENS` | tooling | front end | - | - | - | - | front end |
| `INFERD_MAX_SESSIONS` | tooling | front end | - | - | - | - | front end |
| `INFERD_MODEL_NAMES` | tooling | front end | - | - | - | - | front end |
| `INFERD_MODELS` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_PREPROCESS_WAIT` | tooling | front end | - | - | - | - | front end |
| `INFERD_RAM_GB` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_RETRY_AFTER` | tooling | front end | - | - | - | - | front end |
| `INFERD_RUN_DIR` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_SESSION_TTL` | tooling | front end | - | - | - | - | front end |
| `INFERD_STRICT_MODEL` | tooling | front end | - | - | - | - | front end |
| `INFERD_TOKCACHE_MB` | tooling | front end | - | - | - | - | front end |
| `INFERD_TRUST_REQUEST_CHAT_TEMPLATE` | tooling | front end | - | - | - | - | front end |
| `INFERD_URL` | tooling | front end | - | - | - | - | front end |
| `INFERD_VENV` | tooling | front end | - | - | - | - | run.sh |
| `INFERD_CONFIG` | tooling | front end | - | - | - | - | run.sh: the config file (default ~/.config/inferd/config): NAME=value knob lines, under the environment |
| `INFERD_CHIP` | tooling | front end | - | - | - | - | run.sh: the chip name for the drafter table (default: sysctl machdep.cpu.brand_string, e.g. Apple M5 Pro); tests set it |
| `INFERD_API_KEYS_FILE` | tooling | front end | - | - | - | - | front end: scoped API keys file (mode 600) |
| `INFERD_AUDIT_LOG` | tooling | front end | - | - | - | - | front end: per-request audit log (on with a keys file; 0 off; or a file) |
| `INFERD_AUDIO_MAX_COUNT` | tooling | front end | - | - | - | - | front end: audio clips per request (default 8) |
| `INFERD_GEN_IDS` | tooling | front end | - | - | - | - | front end: earlier assistant turns re-enter as the engine's own ids |
| `INFERD_LAZY_EMBEDS` | tooling | front end | - | - | - | - | front end: image rows sent only when the engine asks (0 off) |
| `INFERD_SSE_KEEPALIVE` | tooling | front end | - | - | - | - | front end: SSE keep-alive seconds (default 15; 0 off) |
| `INFERD_THINKING_ANSWER_MIN` | tooling | front end | - | - | - | - | front end: thinking_budget keeps at least this many tokens after the cut for the answer (default 1024) |
| `INFERD_STALL_LOG` | tooling | front end | - | - | - | - | front end: log a request whose first event took this many seconds (default 10; 0 off) |
| `INFERD_TAIL_TRIM` | tooling | front end | - | - | - | - | front end: the tail-whitespace flag (0 off) |
| `INFERD_VISION_FEATURE_CACHE_MIB` | tooling | front end | - | - | - | - | front end: vision feature cache (MiB, default 256) |
| `VISION_RETRY_S` | tooling | front end | - | - | - | - | front end: vision tower retry interval after the back-off (s, default 300) |
| `INK_VISION_F32` | tooling | front end | - | - | - | - | front end (checks only): the Inkling vision tower in f32 |
| `INFERD_CACHE` | tooling | front end | - | - | - | - | run.sh: cache directory (GGUF views) |
| `INFERD_METAL_GIB` | tooling | front end | - | - | - | - | run.sh: override the Metal GPU budget used for sizing (GiB) |
| `INFERD_OVER_BUDGET` | tooling | front end | - | - | - | - | run.sh: start a model over this Mac's budget anyway (= --over-budget) |
| `INFERD_ANY_PYTHON` | tooling | front end | - | - | - | - | install.sh: accept a Python other than 3.12 |
| `INFERD_UNPINNED` | tooling | front end | - | - | - | - | install.sh: the repository's current main instead of the pinned release |
| `INFERD_MONGREL_KV_DIR` | tooling | front end | - | - | - | - | opt-in MongrelKV allowed directories (colon-separated; empty = disabled) |
| `INFERD_MONGREL_KV_EXPECTED_BASE_FP` | tooling | front end | - | - | - | - | required 64-hex base_fingerprint vo_basis_sha256 for MongrelKV manifests |
| `INFERD_MONGREL_KV_EXPECTED_SYS_SHA` | tooling | front end | - | - | - | - | required 64-hex system_prompt_sha256 for MongrelKV manifests |
| `INFERD_MONGREL_KV_HMAC_KEY_ENV` | tooling | front end | - | - | - | - | env var holding HMAC-SHA256 key for MongrelKV manifests |
| `INFERD_MONGREL_KV_HMAC_KEY_FILE` | tooling | front end | - | - | - | - | path to 0600 file holding HMAC-SHA256 key for MongrelKV manifests |
| `INFERD_MONGREL_KV_REQUIRE_MANIFEST` | tooling | front end | 0 | 0 | 0 | 0 | require a verified .manifest.json sidecar on every MongrelKV page |
| `INFERD_MONGREL_KV_REQUIRE_CHECKSUM` | tooling | front end | 0 | 0 | 0 | 0 | require a verified combined .raw plus page checksum on every MongrelKV manifest |
| `INFERD_MONGREL_KV_REQUIRE_SYS_SHA` | tooling | front end | 0 | 0 | 0 | 0 | require manifest system_prompt_sha256 binding on every MongrelKV request |
| `INFERD_MONGREL_KV_REQUIRE_BASE_FP` | tooling | front end | 0 | 0 | 0 | 0 | require manifest base_fingerprint binding on every MongrelKV request |
| `INFERD_MONGREL_KV_STRICT_BOLT` | tooling | front end | 0 | 0 | 0 | 0 | enforce strict Bolt E4B sparse geometry on MKKV pages |
