# inferd knobs

Generated from the knob registry (`engine/src/core/config.h`) by `build/registry_test --markdown`; do not edit by hand (`tools/knob_lint.py` fails when this file is stale). 677 knobs: 67 same-bits, 125 bit-changing, 244 bit-changing? (not proven same-bits: the gate treats them as bit-changing), 106 experimental, 135 tooling.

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
| `MOE_QA8` | 0 | 0 | 1 | 0 | bit-changing | qwen moe, flash-next | OPT-IN: int8 activations for routed experts (QA8G) from MOE_QA8_MIN rows (needs QA8 on). Cost: 35B dKL +0.0004 / +0.0019, not significant (Studio P0) |
| `ANE_UNITS` | 0 | 0 | -1 | -2 | bit-changing | qwen dense | OPT-IN since 21 Nov: FFN units split onto the Neural Engine during prefill (fp16 there, rotated W8A8): N units, -2 = the `ane` preset's rule (27B: 32 on <= 12-core NAX GPUs, else 0), -1 = the old machine rule (26 on M4 /... |
| `INK_W8` | 0 | 2 | 0* | 0 | bit-changing | inkling | Inkling 2 Mini: 8-bit copies (symmetric int8, half scale per 64) for decode / verify steps: 1 attention projections, 2 head, 3 both. M6 B=1 2k decode 23.4 -> 25.0 tok/s with 2 (`fast`), 30.9 with 3 (16k 21.4 -> 22.7 / 27... |
| `DS_REPLAY` | 0 | 1 | 0* | 0 | bit-changing | deepseek | DeepSeek V4.1: decoder SWA bounded replay (arXiv 2609.19969 sec. 3.2.2; Pico CED), in `fast`: with DS_CONE, a prompt end that adds >= N rows (1 = the window, 128) runs the decoder half (layers 20..39) on its last N rows ... |
| `FN_ATTN_P16` | 0 | 0 | 1 | 0 | bit-changing | flash-next | Flash-Next attn_fn (decode / verify rows, QSA tiles): bf16 P instead of the hi/lo split (PPrec HiLo, the exact default since 22 Nov); on in `legacy` |
| `FN_ROUTER_BF16` | 0 | 0 | 1 | 0 | bit-changing | flash-next | Flash-Next prefill (>= FN_ROUTER_GEMM rows): bf16 router logits (the bf16 GEMM) instead of fp32 (split-K GEMM, fp32 out, as decode); on in `legacy` |

## correctness (125)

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
| `MOE_QA8` | bit-changing | qwen moe, flash-next | 0 | 0 | 0 | 1 | OPT-IN: int8 activations for routed experts (QA8G) from MOE_QA8_MIN rows (needs QA8 on). Cost: 35B dKL +0.0004 / +0.0019, not significant (Studio P0) |
| `GLM_A8` | bit-changing | glm53 | 0 | 0 | 0 | 0 | OPT-IN, GLM-5.3: turn on the int8-activation paths (W4A8, QA8 where it applies, QA8G) unless set explicitly. Cost: significant at v8 / c256 (P0 20 Nov, inside the band); gain: B=16 decode +15% |
| `GLM_ROUTER_BF16` | bit-changing | glm53 | 0 | 0 | 0 | 0 | GLM-5.3: bf16 router logits instead of fp32 |
| `STATE_BF16` | bit-changing | all | 0 | 0 | 0 | 0 | GDN recurrent state in bf16 instead of fp32 (not lossless) |
| `ANE_UNITS` | bit-changing | qwen dense | 0 | 0 | 0 | -1 | OPT-IN since 21 Nov: FFN units split onto the Neural Engine during prefill (fp16 there, rotated W8A8): N units, -2 = the `ane` preset's rule (27B: 32 on <= 12-core NAX GPUs, else 0), -1 = the old machine rule (26 on M4 / M4 Pro <= 20 cores without NAX, 20 on the 96 GB 30-core M3 Max 27B, 0 elsewhere... |
| `ANE_A8` | bit-changing | qwen dense | 1 | 1 | 1 | 1 | ANE split: int8 rotated activations for gate/up |
| `ANE_A8D` | bit-changing | qwen dense | 0 | 0 | 0 | 0 | ANE split: int8 activations for down too (overflows on the laptop) |
| `Q4_NATIVE56` | bit-changing | all | 0 | 0 | 0 | 0 | mixed-width linears: keep native 5/6 bits instead of widening to 8 (both exact) |
| `QSA` | bit-changing | flash-next | 1 | 1 | 1 | 1 | Flash-Next QSA sparse-attention indexer (0: every attention layer dense) |
| `QSA_INDEXER_BUDGET` | bit-changing | flash-next | 0 | 0 | 0 | 0 | Flash-Next QSA token budget (0: checkpoint, 2048/4096/8192: override). Larger budgets allocate extra GPU scratch beyond the memory plan |
| `LOAD_QUANT` | bit-changing | all | 0 | 0 | 0 | 0 | OPT-IN, LOSSY vs the checkpoint, in no preset (loaders lane 28 Nov): quantise every bf16 linear / embedding of the text model at load to MLX affine at this many bits, group 64 (4 or 8; 2, 3, 5, 6 load through the mixed-width path), with MLX's own rule (src/formats/affine.h: the bytes mlx_vlm's conve... |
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
| `MTP_FOLD` | bit-changing | flash-next, glm53 | 1 | 1 | 1 | 1 | MTP: fold the head's norms into its weights |
| `RING8` | bit-changing | qwen dense (dflash2) | 1 | 1 | 1 | 1 | 8-bit drafter context rings |
| `DRAFT_BITS` | bit-changing | qwen dense (dflash2) | 4 | 4 | 4 | 4 | drafter linears' bits (4 or 8) |
| `DRAFT_VOCAB` | bit-changing | qwen dense (dflash2) | 0* | 0* | 0* | 0* | drafter head restricted to the first N vocabulary rows (0 off) [default: 98304 for the 248320-token Qwen vocabulary (22 Nov), else 0] |
| `COPY_DRAFT` | bit-changing | qwen dense (dflash2) | 1 | 1 | 1 | 1 | context-copy drafts |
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
| `DS_DSPARK` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 server: DSpark drafts (the checkpoint's mtp.0-2) for a greedy request decoding alone, verifying up to this many a round (0 off); output identical |
| `DS_DSPARK_HEAD16` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 DSpark: the drafter's head (5 rows x 129,280) as a bf16 GEMM rather than the fp32 row kernels (drafts only; output unchanged) |
| `DS_DSPARK_TOP64` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 DSpark: the Markov bias on the head's top-64 candidates only (TF 1.3.2's form; drafts only, output unchanged). Off since 22 Nov: the checkpoint's rule biases the whole vocabulary (dr1: prose 0.63 -> 1.05 drafts accepted a round at K=5, code 2.54 -> 2.71) |
| `DS_DSPARK_AUTO` | bit-changing | deepseek | 3 | 3 | 3 | 3 | DeepSeek V4.1 DSpark (3 is the default since 24 Nov, ds1 served on tf133 prompts, 2 reps x 2 servers, 32 / 32 ref MATCH, against mode 2 KMAX 3: code 2k / 16k +3.0% / +6.5%, prose +0.8% / +0.6%): 3 = mode 2 with unmeasured depths priced from a prior round-time shape, start at 4, probes only within 2%... |
| `DS_ATTN_HL` | bit-changing | deepseek | 16 | 16 | 16 | 16 | DeepSeek V4.1: tensor-unit prefill attention with P as bf16 hi + lo (P25 HiLo, fp32-class: tools/ds_attn_test) from this many rows (0 = ds_attn3) |
| `DS_ROUTER_RANK` | bit-changing | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: expert routing in rank form (ds_router_rank: the same picks, ranks counted in parallel). Off since 22 Nov: 58.8 us a call vs ds_router_topk 23.5 (s8 / s3b PROF_KERNELS, B=1 16k) |
| `DS_GPU_TOPK` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek V4.1: indexer top-k and candidate blocks on the GPU (the host's sets bit for bit, no mid-step flush); 0 = host partial_sort |
| `G5_QA8` | bit-changing | glm5f | 0 | 0 | 0 | 0 | OPT-IN, GLM-5.3-Flash: int8-activation GEMMs (>= 256 rows). Cost not separable before the 21 Nov determinism fix (inside the run-to-run spread); gain with g5s_mla_mma: prefill +19-25% (P0 20 Nov) |
| `G5_MMA` | bit-changing | glm5f | 16 | 16 | 16 | 16 | GLM-5.3-Flash: g5s_mla_mma prefill attention (hi/lo P) at steps of >= 64 rows, this many simdgroups (16 or 8; 0 = g5s_mla_mq). Default 16 since 21 Nov (user): quality indistinguishable from mq across 11 wide-set runs |
| `G5_MMA_P16` | bit-changing | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash g5s_mla_mma: bf16 P instead of the hi/lo split |
| `G5_LMQA` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: attention of steps < 64 rows (decode) on LatentMqaDecode (split-K over keys, fp32 S/P/PV, fixed-order combine: byte-deterministic and batch invariant; refactor P19a) instead of g5s_mla_mq (0) |
| `FN_ATTN_P16` | bit-changing | flash-next | 0 | 0 | 0 | 1 | Flash-Next attn_fn (decode / verify rows, QSA tiles): bf16 P instead of the hi/lo split (PPrec HiLo, the exact default since 22 Nov); on in `legacy` |
| `FN_ROUTER_BF16` | bit-changing | flash-next | 0 | 0 | 0 | 1 | Flash-Next prefill (>= FN_ROUTER_GEMM rows): bf16 router logits (the bf16 GEMM) instead of fp32 (split-K GEMM, fp32 out, as decode); on in `legacy` |
| `G5_M1` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: MoE layers of steps <= 8 rows (decode) on the m1 kernels (router logits, gate/up + shared expert with the top-k replayed in rank form, down; the combine folded into the mHC expand: 3 launches + the expand, fp32 fixed-order sums, built exact; refactor P19b) instead of the g5_rlog / g5_... |
| `G5_FASTR` | bit-changing | glm5f | 16 | 16 | 16 | 16 | GLM-5.3-Flash: the largest step (rows) that runs the decode fast paths (qmvf / qmvf_seg linears, fused KDA, m1 MoE, fused mHC boundaries, MLA norms; refactor P20): 8, 16 or 32. Every kernel is batch invariant, so a row's bits do not depend on it; 8 = the P19 gates |
| `G5_KDA_FUSE` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: KDA layers of steps <= 8 rows (decode) as 3 launches: qmvf on the q\|k\|v\|f_a\|g_a\|b in_proj stacked at load, the fused kda_step (f_b/g_b, conv, L2 norms, gates, delta rule, output norm; state in registers), qmvf o_proj; built exact (refactor P19c) instead of the 15-launch chain (0) |
| `G5_PIPE` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash greedy decode (glm5f_test dcbench; glm5f_server while every running request decodes greedily and the batch is unchanged, refactor P19j): one command buffer a step, GPU argmax into a pick ring feeding the next step, step n+1 committed before step n's pick is read (refactor P19d); 0 = ho... |
| `G5_HC_FUSE` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: mHC boundaries of steps <= 8 rows in 2 launches (g5b_part: the pending expand / MoE combine in place + mix partials; g5b_fin: mixes, collapse and the next RMSNorm), built exact (refactor P19e); 0 = expand, hcp_part, hcp_fin, rmsnorm |
| `G5_BD2` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash mHC boundary at D = 4096 (with G5_HC_FUSE): g5b_part2 on 128 threadgroups (one simdgroup of d each, the 25 sums split over 4 simdgroups) + g5b_fin1k2 adding its partials in g5b_part's order: same bytes as g5b_part + g5b_fin1k (refactor P19t); 0 = g5b_part on 16 threadgroups |
| `G5_BDSK` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash mHC boundary (with G5_BD2): the Sinkhorn off the collapse's critical path, same bytes as g5b_fin1k2 (refactor P19u). 1 = g5b_fin1k4 (one launch, a second threadgroup a row runs the Sinkhorn); 2 = g5b_fin1k3 + g5b_sk2 dispatched without a barrier before the next kernel (implies G5_CONC) |
| `G5_QMVF` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: linears of <= 8 rows with K in {1536, 4096, 8192, 12288, 16384} on qmvf (compile-time K, one weight read for every row, row groups; refactor P19g) instead of qmv4 / qmv8 (0) |
| `G5_MLA_STACK` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: MLA sibling projections stacked at load (q_a \| kv_a \| indexer wk \| weights_proj in runs of equal bits; q_b \| indexer wq_b) and run as one qmvf_seg each at steps <= 8 rows (refactor P19h); 0 = separate linears |
| `G5_M1_ROUTE` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash m1 MoE at 2..8 rows: route each row once (m1_route2, rank form, the same picks and weights) instead of replaying the top-k in every gate/up threadgroup (refactor P19l); 0 = replay |
| `G5_M1_SHR` | bit-changing | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash m1 MoE at 2..8 rows: one shared-expert slot computes every row in one pass over the shared weights (gate/up and down) instead of one slot per row reading them R times; per-row sums unchanged, identical bits (refactor P19l); 0 = a slot per row |
| `G5_MLA_NORMS` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: MLA layers of steps <= 8 rows: q_a / kv_a RMSNorms, the indexer-key LayerNorm and the three cache writes in one launch (g5_mla_norms), the per-head o-projection writing token rows directly (no g5_heads_to_rows); same expressions, identical bits (refactor P19k); 0 = the separate kernel... |
| `G5_IDX_DEC` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: indexer scores of steps < 64 rows: the tiles g5s_idx_mma left to its scalar fallback (every decode row) on g5s_idx_dec (one row x 32 pools a 1,024-thread threadgroup, the same arithmetic: identical bits), grids sized by the live pool count (refactor P19i); 0 = g5s_idx_mma alone |
| `G5_ROWCLASS` | bit-changing | glm5f | 1 | 1 | 1 | 1 | glm5f_server: each row class is a step of its own (decode rows; then one prefilling request's chunk of min(left, prefill_rows) rows, alone), so a request's chunk boundaries and kernels do not depend on the other requests and staggered replies equal alone replies (IDEAS #76); 0 = one ragged step with... |
| `G5_CLASS_PACK` | bit-changing | glm5f | 1 | 1 | 1 | 1 | glm5f_server with G5_ROWCLASS: a prompt-chunk step also takes other prefilling requests' chunks, in turn order, each cut as when its request is alone (min(left, prefill_rows)) and each > 64 rows, within prefill_rows. Above 64 rows a lone chunk already takes the prefill routes, so packed it keeps its... |
| `G5_TOPK_ML` | bit-changing | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: top-512 select of steps < 64 rows on LatentMqaDecode in 3 multi-threadgroup launches (per-chunk radix histograms, then each chunk emits its windows of the ascending key list; no mask, no rescan; identical selection and list) (refactor P19i); 0 = g5s_idx_top2 + g5_lmqa_keys |
| `DS_CLASS` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek server (IDEAS #76): no mixed steps. A step holds either every decode row or ONE request's prompt chunk (requests take turns), cut where it is cut when the request is alone, so a reply does not depend on who else is being served; 0 = decode rows and prompt chunks share a step (the old rule: ... |
| `DS_CLASS_PACK` | bit-changing | deepseek | 1 | 1 | 1 | 1 | DeepSeek server with DS_CLASS: a prompt-chunk step also takes other prefilling requests' chunks, in turn order, each cut as when its request is alone, each > max(32, DS_GATHER_ROWS) = 64 rows (alone, a chunk of <= 64 rows runs the routed experts on the gather GEMVs; packed it would run the expert GE... |
| `FN_GDN_PIPE` | bit-changing | flash-next | 0 | 0 | 0 | 0 | Flash-Next prefill (FN_GDN_PF steps): the Gated DeltaNet recurrence on oMLX 0.8.2's software-pipelined blocked-sequential kernel (kernels/model/gdn_pipe.metal: 8 lanes per value row, 12-token blocks). Same per-step fp32 math as gdn_step_r, another summation order of the two dots: output bits differ ... |
| `ROW_INV` | bit-changing | all | -1* | -1* | -1* | -1* | exact drafted == plain on MoE + drafter targets: every decode / verify row of a step of <= ROW_INV_ROWS rows computes what it computes alone. Attention rows on the one-row kernel (attn_gqa_row) with fixed ATTN_SPLIT_LEN-key splits from position 0 (a row's splits depend on its own position only); den... |
| `ROW_INV_ROWS` | bit-changing | all | 64 | 64 | 64 | 64 | ROW_INV: the most rows a step may have to keep the row-invariant routes (larger steps, i.e. prefill chunks, take the prefill kernels) |
| `ROW_INV_MOE` | bit-changing | all | 2 | 2 | 2 | 2 | ROW_INV MoE route: 1 = the strict four-launch kernels (kernels/moe/moe_x.metal: one row on the fold, 2..64 rows on the unique-expert path); 2 = the sorted tensor-unit path (moe_sort + omg_gqmm, router per-row GEMV, shared experts tile-major on wxa16t) for every ROW_INV step, one row included |
| `ROW_INV_ATTN` | bit-changing | all | 1 | 1 | 1 | 1 | ROW_INV attention: 0 = every row on attn_gqa_row (one KV read per row); 1 = sequences of <= NAX_ROWS rows (decode rows included) on attn_paged_nax (tensor tiles, the KV read once per sequence), longer runs on attn_gqa_row; fixed ATTN_SPLIT_LEN splits either way |
| `ROW_CLASS` | bit-changing | all | 0* | 0* | 0* | 0* | Qwen scheduler row classes (IDEAS #76, as DS_CLASS / G5_ROWCLASS): while sequences decode and prompts prefill, steps alternate between every decode / verify row and ONE prompt's chunk, cut as when the request is alone (the alone budget; MID_SNAP as alone), so with ROW_INV a reply does not depend on ... |
| `GLM_LMQA` | bit-changing | glm53 | 64 | 64 | 64 | 64 | GLM-5.3: decode attention (steps < GLM_SMLA_ROWS rows) on LatentMqaDecode with chunks of this many keys (multiple of 16; 0 = glm_attn_mma split + combine). glm53-decode lane |
| `GLM_ROUTE_FUSE` | bit-changing | glm53 | 2 | 2 | 2 | 2 | GLM-5.3 decode steps (<= 8 rows): 1 = router GEMV one row per threadgroup (moe_router16's arithmetic) + routing and plan in one launch; 2 = the same with the router split over K into 8 simdgroups (exact class, a different summation order). glm53-decode lane |
| `GLM_DN_PAR` | bit-changing | glm53 | 2 | 2 | 2 | 2 | GLM-5.3 decode MoE down + combine: 1 = glm_dn_par (every slot in parallel, moe_dn2's expressions; NOT byte-identical: fast-math contraction differs, 1-5 outputs in 1e4); 2 = glm_dn_rows (each weight row read by a whole simdgroup in 32-byte lane loads; exact class, a different summation order). glm53... |
| `GLM_OPROJ_SK` | bit-changing | glm53 | 4 | 4 | 4 | 4 | GLM-5.3: attention output projection at steps of <= 2 rows as a split-K matvec over this many K slices (qmv4's arithmetic per slice, fp32 partials summed in slice order; 0/1 = qmv4). glm53-decode lane |
| `GLM_AU_SG` | bit-changing | glm53 | 0 | 0 | 0 | 0 | GLM-5.3: absorb / unembed at steps of <= 8 rows with one simdgroup per weight row, weights read once for every row (fp32, a different summation order than glm_absorb / glm_unembed). glm53-decode lane |
| `GLM_GU_ROWS` | bit-changing | glm53 | 2 | 2 | 2 | 2 | GLM-5.3 decode MoE gate/up with 32-byte lane loads (glm_gu_rows; exact class, a different summation order than moe_gu2; row invariant at T 1 / 2). N >= 2: only at steps of <= N rows (2: the B = 1 depth-1 verify == plain set, 4: depth 2 / B = 2; wider steps keep moe_gu2). glm53-decode lane |
| `GLM_ROWS2` | bit-changing | glm53 | 48 | 48 | 48 | 48 | GLM-5.3 verify == plain: one-row steps run the two-row kernel instantiations, so a verify row (T = 2) gets the decode row's bits (fast math compiles the R = 1 / 2 templates differently; glm_rowdiff, 22 Nov). Bits: 1 glm_qmv4_sk_r2, 2 qmv r2 (the shared GEMV at M = 1), 4 glm_gu_rows_t2 (with GLM_GU_R... |
| `GLM_MTP` | bit-changing | glm53 | - | - | - | - | GLM-5.3: directory holding the MTP layer's BF16 tensors (zai-org GLM-5.3-BF16 layer 78, shards 270-274); quantized to MLX affine 4-bit g64 at load and run as the MTP drafter (MTP_K drafts per cycle, default 1 for GLM). glm53-decode lane |
| `GLM_INPROJ_SK` | bit-changing | glm53 | 3 | 3 | 3 | 3 | GLM-5.3: the fused input projection (q_a \| kv_a \| indexer k \| head weights; K 6,144) at steps of <= 2 rows as a split-K matvec over this many K slices (0/1 = qmv4). glm53-decode lane |
| `DF_TAP` | bit-changing | all | 3 | 3 | 3 | 3 | Qwen4 target (hyper-connection streams) feeding a DFlash2 drafter: the 2,048-wide tap after target layer i. 3 (default) the next layer's attention read (RadixArk's Qwen4 DFlash2: 5.18 tokens per cycle on the M5 Pro, where 0 the mean of the streams gave 2.69, 1 their sum, 2 stream 0 2.19, 4 the final... |
| `ATTN_HILO` | bit-changing | all | 0 | 0 | 0 | 0 | bf16-KV verify / chunk attention (attn_mpp, attn_shared): 1 = P as bf16 hi + lo (two P V matmuls), 3 = also q as hi + lo (two S matmuls); IDEAS #13/#35, opt-in until measured |
| `HY_MID_DEC` | bit-changing | hy4 | 1 | 1 | 1 | 1 | Hy4: the 9 .. HY_QMVM_MAX / HY_M1_MAX row routes only for decode-shaped steps (every sequence <= 8 rows); a step with a longer piece of one sequence keeps the 8-row limit (0: by the step's rows alone) |
| `HY_PF_SEQ` | bit-changing | hy4 | 1 | 1 | 1 | 1 | Hy4: prefill-sized attention (HY_PF_C chunks, absorb GEMMs) by the step's largest rows of ONE sequence, so decode steps of any B keep the decode kernels and a row's bits as at B = 1 (0: by the step's total rows) |
| `HY_PF_MIN` | bit-changing | hy4 | 16 | 16 | 16 | 16 | Hy4: steps of at least this many rows attend in HY_PF_C chunks (prefill rows get other bits than decode rows) |
| `HY_IDX_F32` | bit-changing | hy4 | 0 | 0 | 0 | 0 | Hy4: indexer q projection / head weights / token keys kept in fp32 (the reference's precision; test arm) |
| `HY_PF_C` | bit-changing | hy4 | 256 | 256 | 256 | 256 | Hy4: prefill-sized steps (>= 16 rows) attend in chunks of this many keys (multiple of 16; 0 = the decode chunk 32 / 64). Prefill rows get other bits than decode rows; fp32 class unchanged |
| `LMQA_PF_MIN` | bit-changing | hy4 | 1073741824 | 1073741824 | 1073741824 | 1073741824 | LatentMqaDecode: rows from which LMQA_PF_C / LMQA_PF_NAX / LMQA_PF_HG apply (test arms; default off) |
| `LMQA_PF_C` | bit-changing | hy4 | 0 | 0 | 0 | 0 | LatentMqaDecode: key chunk of prefill-sized steps (0 = the shape's chunk) |
| `LMQA_PF_NAX` | bit-changing | hy4 | 0 | 0 | 0 | 0 | LatentMqaDecode: the NAX path on prefill-sized steps |
| `FN_LOOKAHEAD` | bit-changing | flash-next | 1* | 1* | 1* | 1* | Flash-Next on Metal (fn-look): X1_PICK=1 + X1_LOOK=1, the GPU pick ring and lookahead for greedy no-grammar decode rows (no drafter); the same picks and bits; 0 = opt out, wait for every step [default: default 1 since fn28 (28 Nov; same bits: served --ref MATCH, single-user exact decode +4.6% / +3.7... |
| `X1_PICK` | bit-changing | all | 0 | 0 | 0 | 0 | StepPipeline (refactor X1, stage 2): a greedy row without a grammar or logit processing takes its token from the GPU's pick ring (row_pick: the host argmax's rule, lowest index on ties) instead of a host argmax over the logits, and a lone decode row's token is fed from the previous step's pick on th... |
| `X1_LOOK` | bit-changing | all | 0 | 0 | 0 | 0 | StepPipeline (refactor X1, stage 3; needs X1_PICK=1 and no drafter): while every running request decodes greedily with no grammar, logit processing or logprobs and nothing waits, step n+1 (tokens fed from step n's picks on the GPU) is recorded and submitted before step n's picks are read. Drains (wa... |
| `HY4_CLASS` | bit-changing | hy4 | 1 | 1 | 1 | 1 | hy4_server: no mixed steps (a decode step never shares a step with a prefill chunk, IDEAS #76: batch-invariant replies); 0 = mixed steps. Read in tools/hy4_server.mm |

## perf (267)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `LOAD_PREFETCH` | bit-changing? | all | 3 | 3 | 3 | 3 | converted loads (LOAD_QUANT): worker threads converting linears ahead of the loader (read + dequantise + quantise overlap the GPU copies); 0 = convert on the loader's thread. Same bytes either way (weights_test --hash) |
| `LOAD_PREFETCH_GIB` | bit-changing? | all | 4 | 4 | 4 | 4 | converted loads: most converted-but-unread output the prefetch workers may hold (GiB) |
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
| `DS_ROWS_MCB` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 multi-row row kernels: columns a lane group for bf16 weights (2 or 4; 0 = DS_ROWS_MC). ds_rowsc_test (mini-m5-pro-2, 22 Nov): bf16 at 4 columns, head 129,280 x 5120 at 5 rows 6.7 -> 4.6 ms (x1.49 -> x1.04 of one row), mx8 at 4 is slower than at 2; every variant equals one-row calls bit... |
| `DS_ROWS_NC` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1: one-row row-kernel calls compute this many columns a lane group (2 or 4; other values: ds_rows); same bits |
| `G5_PF_PHASES` | same-bits | glm5f | 3 | 3 | 3 | 3 | GLM-5.3-Flash prefill-sized steps (>= 64 rows) on the concurrent encoder (decode steps keep theirs; G5_CONC=1 not needed): independent GEMMs that share an input (KDA fa / ga / b / q / k / v, then fb / gb; the 64 per-head MLA GEMMs; dense / shared gate + up) run in one phase of the concurrent encoder... |
| `G5_CONC` | bit-changing? | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash steps on a concurrent-dispatch encoder with a buffer barrier after every dispatch (the serial order; refactor P19u prices it alone) |
| `G5_M1_UNIQ` | same-bits | glm5f | 2 | 2 | 2 | 2 | GLM-5.3-Flash m1 MoE: members a unique-expert slot (2 or 4): steps of >= G5_M1_UNIQ_MINR rows read each routed expert once for the rows that picked it (m1_plan4 slots) instead of once per pick; a row's sums are its own, identical bits (refactor P21); 0 = the pick form |
| `G5_M1_UNIQ_MINR` | bit-changing? | glm5f | 4 | 4 | 4 | 4 | GLM-5.3-Flash m1 MoE: the smallest step (rows) that uses G5_M1_UNIQ's unique-expert slots |
| `G5_SHAPE` | same-bits | glm5f | - | - | - | - | GLM-5.3-Flash decode read shapes, identical bits: gu=n<N>_r<R>,dn=n<N>_r<R> (m1 gate-up / down: simdgroups a threadgroup, weight rows a simdgroup), qf=r<R>_n<N> (qmvf at one row, K 4096 / 8192), gup / dnp / qfp = weight read-ahead in blocks (1, 3, 7), rr=1 (route once at one row); unset = gu n8_r2 (... |
| `G5_MMA_PF` | same-bits | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash prefill MLA attention (g5s_mla_mma, hi/lo P, running max): 1 (default since 25 Nov, identical bits) = the next key block loaded into registers while the current one computes (kernels/model/glm5f_mmapf.metal; 0 = opt out); same values, same ops, same order: identical bits (probe 24 Nov;... |
| `G5_IDX_NPL` | same-bits | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash g5s_idx_dec: pools a lane (1, 2, 4; identical bits); 0 = 4 at <= 8k live pool-rows, else 2 |
| `G5_IGATE_FUSE` | same-bits | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash decode-sized MLA layers (G5_MLA_NORMS): the index gate computed inside g5_mla_norms (g5_mla_norms_g, 16 more threadgroups a row) instead of its own g5_mm_raw_lm launch; needs G5_IGATE_LM=1; same products in the same order: identical bits expected; opt-in |
| `G5_IGATE_LM` | same-bits | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: the indexer pool gate stored lane-major at load for g5_mm_raw_lm (512 contiguous bytes a simdgroup read; each lane sums the same products in the same order); 2 / 4: that many gate rows a simdgroup (g5_mm_raw_lm2 / 4: x read once for them); identical bits expected; opt-in (the studio-5... |
| `G5_TOPK_ONE` | same-bits | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash: G5_TOPK_ML's top-512 select and key list in ONE launch (g5_tk_one: a 1,024-thread threadgroup per row, both radix passes in threadgroup memory); identical selection and list; opt-in (the studio-512 single-user gap) |
| `ELASTIC_EXTENT` | bit-changing? | all | 512 | 512 | 512 | 512 | elastic KV: blocks per extent, the unit of commit (512 = 16,384 tokens) |
| `ELASTIC_PAGE_KB` | bit-changing? | all | 64 | 64 | 64 | 64 | elastic KV: sparse page size of the KV data buffers (16, 64 or 256 KiB; scales use min(this, 64)) |
| `ELASTIC_TICK_MS` | bit-changing? | all | 100 | 100 | 100 | 100 | elastic KV: how often an engine publishes its holdings and answers others' wants |
| `ELASTIC_GROW_MS` | bit-changing? | all | 100 | 100 | 100 | 100 | elastic KV: after a refused grow, the ledger is not asked again for this long |
| `ELASTIC_SHRINK_PER_STEP` | bit-changing? | all | 4 | 4 | 4 | 4 | elastic KV: extents given back per tick (bounds the pause) |
| `MOE_OGQ8` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | Qwen MoE: 8-bit routed experts on the sorted gathered qmm (omg_gqmm _b8; MOE_OGQ) instead of the MLX gathered qmm. Default: on for Qwen4 (logits md5 identical; 64 x 16k +5.7%), off for other MoE models unless set to 1. 0 = the MLX kernel |
| `QMM_SPLITK_MAX` | bit-changing? | all | 16 | 16 | 16 | 16 | qmm split-K: at most this many K splits (16 = the default rule; 1 = no split-K: the plain qmm). Bit-changing: the sum order differs |
| `QSA_SEL_VMAX` | bit-changing? | flash-next | 32* | 32* | 32* | 32* | Qwen4 sparse attention: most register slots a thread of the top-k selection (qsa_select_v32 / _v64) before the memory-reading one (qsa_select_mem) takes the row. 32: past 32,768 groups (131,072 tokens at ratio 4); 64: the earlier rule (qsa_select_v64 up to 65,536 groups) [default: 32 (7 Dec 2026: Qw... |
| `QSA_SEL_TWO` | bit-changing? | flash-next | 32* | 32* | 32* | 32* | Qwen4 sparse attention: most sparse rows a step (row group) for the two-step top-k selection (qsa_select_chunk over 8,192-group chunks, one threadgroup a chunk, then qsa_select_merge) on steps past 8,192 groups (32,768 tokens at ratio 4); more rows, or 0, use qsa_select_v32 / qsa_select_mem (one thr... |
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
| `QMM_BM16` | same-bits | all | 1 | 1 | 1 | 1 | NAX qmm / split-K with a 16-row tile (2 simdgroups) for M <= 16: the 32-row tile's second half only multiplied padding; same per-simdgroup work, same bits |
| `WXA16_MIN` | bit-changing? | qwen dense | 0* | 0* | 0* | 0* | rows from which bf16-activation GEMMs on the neural accelerators (wxa16) take 4/8-bit linears on NAX GPUs (exact: fp32 accumulation, no weight copy); 1 = the decode row too, so verify rows get the decode row's bits; 0 off [default: 0 (opt-in until gated)] |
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
| `MOE_V2` | bit-changing? | qwen moe, flash-next | 0* | 0* | 0* | 0* | MoE v2 kernels up to this many rows [default: 4 for Flash-Next, else 8] |
| `MOE_ROUTER_GEMM` | bit-changing? | qwen moe, flash-next | 64 | 64 | 64 | 64 | 35B-A3B router as a GEMM from this many rows (0 off) |
| `MOE_QA8_MIN` | bit-changing? | qwen moe, flash-next | 9 | 9 | 9 | 9 | QA8G from this many rows |
| `MOE_OGQ` | same-bits | qwen moe, flash-next | 0 | 0 | 0 | 0 | default 2 on Flash-Next (26 Nov, identical bits) and, from ogq-all (26 Nov, identical bits in every byte leg), on Qwen3.6-35B-A3B, GLM-5.3, GLM-5.3-Flash, Hy4-flash and Inkling 2 Mini (NVFP4 layers); 0 on DeepSeek V4.1 Flash (MXFP4, opt-in). MoE prefill (sorted rows, NAX GPUs, affine 4-bit g64 exper... |
| `MOE_QA8_WM` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | QA8G tile WM |
| `MOE_QA8_WN` | bit-changing? | qwen moe, flash-next | 2 | 2 | 2 | 2 | QA8G tile WN |
| `MOE_SORT_MIN` | bit-changing? | qwen moe, flash-next | 128 | 128 | 128 | 128 | routed rows from which experts are sorted |
| `HC_V2` | bit-changing? | flash-next | 4 | 4 | 4 | 4 | hyper-connection v2 kernels up to this many rows |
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
| `QSA_UG2_Y` | bit-changing? | flash-next | 1024 | 1024 | 1024 | 1024 | qsa_ugather2: keys in flight per tile and kv head (capped by what the tile can hold) |
| `FN_ROUTER_GEMM` | bit-changing? | flash-next | 64 | 64 | 64 | 64 | Flash-Next router as a GEMM from this many rows |
| `FN_INJ_NORM` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next fused injection norm |
| `FN_FUSE_IPROJ` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next: QSA index projection fused into in_proj |
| `MOE_PLAN_RANK` | bit-changing? | qwen moe, flash-next | 0 | 0 | 0 | 0 | Qwen MoE routing plan: rank-form top-k (moe_plan_rk, meant byte-identical to moe_plan). OFF: Studio FN 2k B=1 11.03 -> 12.95 ms, B=4 18.6 -> 26.9 (21 Nov) |
| `MOE_RPS` | bit-changing? | qwen moe, flash-next | 2 | 2 | 2 | 2 | Qwen MoE one-row gate/up: outputs per simdgroup (moe_gu2r / moe_gu2f; 2: Studio FN 2k B=1 10.56 -> 10.33 ms) |
| `MOE_DN_HB` | bit-changing? | qwen moe, flash-next | 8 | 8 | 8 | 8 | Qwen MoE down + combine (moe_dn2b): each threadgroup takes 8 / 16 / 32 consecutive outputs of every slot, so expert rows are read in runs (laptop FN shapes 31 -> 28 / 22 / 30 us). 8: byte-identical to moe_dn2 in every check so far; 16 / 32 differ in rare ulps (fast-math codegen, IDEAS #42: exact cla... |
| `MOE_RPS_DN` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | Qwen MoE down: outputs per simdgroup (moe_dn2r; 1 = moe_dn2). 2 was slower on the Studio (21 Nov) |
| `QSA_UNION_BOUND` | bit-changing? | flash-next | 1 | 1 | 1 | 1 | Flash-Next QSA union tiles: split the keys rows x qsa_dense_end can hold, not the pool capacity (0: the old capacity split) |
| `MOE_FOLD` | bit-changing? | qwen moe, flash-next | 1 | 1 | 1 | 1 | Qwen MoE one-row decode: routing (moe_topk, fp32) folded into the gate/up launch (moe_gu2f), no moe_plan launch |
| `GDN_FUSE2` | bit-changing? | all | 1 | 1 | 1 | 1 | Flash-Next GDN decode (one row per sequence, no verify): conv+prep and step+out-norm in two launches (gdn_cp1 / gdn_so1) |
| `FN_NATIVE_VERIFY` | bit-changing? | flash-next | 2 | 2 | 2 | 2 | Flash-Next: 3-8 row steps (MTP verify, small decode batches) of native-width linears on qmvsh_r2 (2: bf16 activations in registers, each row's bits = the one-row decode GEMV's; laptop 4 rows 1.45x one row) or qmvs_r4 (1: 3-4 rows, spills, slower) instead of qmm on the widened 8-bit copy (0) |
| `FN_STILE` | same-bits | flash-next | 1 | 1 | 1 | 1 | Flash-Next: 2 = also read native group-128 parts (GDN z/b/a, out_proj, a v_proj) at their own group in the native-width decode GEMVs (qmvstn / qmvsthn: same values, half the scale bytes). 1: tile-major copies of the dense linears' scales/biases ([N/8][kg][8], IDEAS #65) for the one/two-row decode GE... |
| `MTP_DVOCAB` | bit-changing? | flash-next, glm53 | 81920 | 81920 | 81920 | 81920 | MTP drafts from the first N vocabulary rows of the lm_head (drafter-only: outputs unchanged, a draft outside N is rejected); 0 = full vocabulary. Default 81920 since fn-decode 22 Nov (160 agents 1,630.6 vs L1 controls 1,592.9 / 1,591.4, 480/480; served drafted decode up to +9%, fn-decode-2026-11-21 ... |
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
| `GLM_SC_MB` | bit-changing? | glm53 | 1024 | 1024 | 1024 | 1024 | GLM-5.3 attention score scratch (MiB) |
| `GLM_TC_ROWS` | bit-changing? | glm53 | 64 | 64 | 64 | 64 | GLM-5.3 tensor-core GEMMs (embed_q / unembed_out bf16 copies) from this many rows |
| `GLM_ATTN_TGS` | bit-changing? | glm53 | 256 | 256 | 256 | 256 | GLM-5.3 attention threadgroups to aim for |
| `GLM_IDX_TC` | bit-changing? | glm53 | 1 | 1 | 1 | 1 | GLM-5.3 tensor-op indexer scores |
| `GLM_SMLA_ROWS` | bit-changing? | glm53 | 64 | 64 | 64 | 64 | GLM-5.3 sparse MLA prefill kernel from this many rows |
| `TOP16_SHARDS` | bit-changing? | all | 64 | 64 | 64 | 64 | drafter top-16: shards per row (0: one threadgroup) |
| `DRAFT_BLOCK` | bit-changing? | qwen dense (dflash2) | 16* | 16* | 16* | 16* | drafter block size [default: 16 (8 for MoE targets); clamped to 2..16] |
| `DRAFT_CHUNK` | bit-changing? | qwen dense (dflash2) | 64 | 64 | 64 | 64 | drafter context chunk |
| `DRAFT_SEG` | bit-changing? | qwen dense (dflash2) | -1 | -1 | -1 | -1 | drafter segment (-1 auto) |
| `DRAFT_TAIL` | bit-changing? | qwen dense (dflash2) | 0* | 0* | 0* | 0* | drafter head rows from which specials start [default: 248032 for the 248320 vocabulary, else the vocabulary] |
| `DRAFT_ATTN_MMA` | bit-changing? | qwen dense (dflash2) | 1 | 1 | 1 | 1 | drafter attention on simdgroup matrices |
| `DRAFT_ATTN_MMA16` | bit-changing? | qwen dense (dflash2) | 1* | 1* | 1* | 1* | drafter attention for 16-row blocks on simdgroup matrices (8 simdgroups; drafts only) [default: on (22 Nov: drafter block M5 Pro 13.1 -> 11.0 ms, M6 18.7 -> 15.0; tokens per cycle unchanged)] |
| `MTP_K` | bit-changing? | flash-next, glm53 | 3 | 3 | 3 | 3 | MTP drafts per cycle |
| `MTP_MAX_DEC` | bit-changing? | flash-next, glm53 | -1* | -1* | -1* | -1* | MTP: above this many decoding sequences, decode without drafts (0 = no limit) [default: -1: the drafter's default (GLM-5.3 4, Qwen4-35B-A3B 4, else 0)] |
| `MTP_WIDE` | bit-changing? | flash-next, glm53 | 96 | 96 | 96 | 96 | above this many decoders Flash-Next verifies 3 rows |
| `MTP_CTX_SKIP` | bit-changing? | flash-next, glm53 | -1* | -1* | -1* | -1* | MTP: skip the head's context pass in pure decode steps above MTP_MAX_DEC decoders (no drafts there); the head's KV and saved hidden go stale for those positions, so later drafts accept less (outputs unchanged: every draft is verified) [default: -1 auto: 1 for Qwen4-35B-A3B, else 0] |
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
| `DS_XQMV` | bit-changing? | deepseek | 0 | 0 | 0 | 0 | DeepSeek MoE: from this many rows up to DS_GATHER_ROWS (decode, DSpark verify), routed experts through ds_xqmv: each expert's weights read once for every (row, pick) that chose it, per-pair bits = mxfp4_gather_qmv[_fast] (tools/ds_xqmv_test); 0 = off |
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
| `DS_NO_PREFETCH` | same-bits | deepseek | 0 | 0 | 0 | 0 | DeepSeek server: no Engram prefetch of the next chunk |
| `G5_QA8_MIN` | bit-changing? | glm5f | 256 | 256 | 256 | 256 | GLM-5.3-Flash QA8 from this many rows |
| `G5_KDA_DV` | bit-changing? | glm5f | 1 | 1 | 1 | 1 | GLM-5.3-Flash KDA value split |
| `HY_ENGRAM_PREFETCH` | same-bits | hy4 | 1 | 1 | 1 | 1 | Hy4: Engram prefetch |
| `HY_M1` | bit-changing? | hy4 | 1 | 1 | 1 | 1 | Hy4: MoE of decode steps (<= 8 rows) on the decodek kernels (m1_logits / m1_route2 / m1_gu / m1_dn / m1_comb_hy4); 0 = the hy_xm chain |
| `HY_HC_FUSE` | same-bits | hy4 | 1 | 1 | 1 | 1 | Hy4: decode steps fuse hc_post into the next hc_pre's partials and the RMSNorm into its finish (bit-identical); 0 = separate launches |
| `HY_QMVM` | bit-changing? | hy4 | 1 | 1 | 1 | 1 | Hy4: decode linears (<= 8 rows) on qmvm (qdot.h rows; q_a / kv_a / gate in one launch); 0 = qmv4/8 |
| `HY_QMVM_MAX` | bit-changing? | hy4 | 64 | 64 | 64 | 64 | Hy4: the largest step (rows) whose linears run on qmvm (a row's bits as at B = 1; 64 since hy4-scale L3d, was 8); larger steps: MLX's NAX qmm |
| `HY_QMVM_YSPLIT` | same-bits | hy4 | 3 | 3 | 3 | 3 | Hy4: from this many rows qmvm gives each group of HY_QMVM_MPS rows its own threadgroup row (same bits) |
| `HY_QMVM_YSHAPE` | same-bits | hy4 | - | - | - | - | Hy4: qmvm shape "rps,nsg" for split steps (>= HY_QMVM_YSPLIT rows; same bits); default 4,4; 0,0 = HY_QMVM_SHAPE |
| `HY_QMVM_MPS` | same-bits | hy4 | 2 | 2 | 2 | 2 | Hy4: qmvm rows per pass over the weights (2, 4, 8 or 16; same bits) |
| `HY_M1_MAX` | bit-changing? | hy4 | 64 | 64 | 64 | 64 | Hy4: the largest step (rows) whose MoE runs on the m1 kernels (a row's bits as at B = 1); larger: router + GPU-sorted gathered qmm |
| `HY_M1_SH` | same-bits | hy4 | 1 | 1 | 1 | 1 | Hy4: m1 shared expert, one slot per this many rows (1, 2, 4, 8, 16; same bits) |
| `HY_QABS4` | bit-changing? | hy4 | 1 | 1 | 1 | 1 | Hy4: decode q absorb with the nope reduction split over 4 thread groups (hy_q_absorb4); 0 = hy_q_absorb2 |
| `HY_ABS_MM` | bit-changing? | hy4 | 16 | 16 | 16 | 16 | Hy4: q absorb / v un-absorb + gate as tiled fp32 GEMMs per head from this many rows (0 = the per-row kernels) |
| `HY_RLOG_MM` | bit-changing? | hy4 | 16 | 16 | 16 | 16 | Hy4: router logits as a tiled fp32 GEMM from this many rows (0 = hy_rlog per-row dots) |
| `LMQA_PF_HG` | bit-changing? | hy4 | 0 | 0 | 0 | 0 | LatentMqaDecode: head group of prefill-sized steps (0 = the route's) |
| `HY_LMQA` | bit-changing? | hy4 | 1 | 1 | 1 | 1 | Hy4: decode attention (< HY_MQ_MIN rows) on ops::LatentMqaDecode (split-K, fp32, fixed order); 0 = the old hy_lmqa |
| `SNAP_KEEP_GAP` | same-bits | all | 0 | 0 | 0 | 0 | (opt-in: 64 cost follow-up rows on the 27B, fn-decode §32) when a turn ends within this many tokens after its chain's deepest snapshot, keep the newest shallower snapshot at least this far before the end out of redundant eviction: a follow-up whose re-rendered reply leaves the chain near its end (Q... |
| `SNAP_HOLD_WAIT` | bit-changing? | all | 1 | 1 | 1 | 1 | slot eviction spares the snapshot each waiting request will resume from (its deepest snapshot on the trie), taking it only when nothing else is left (q27fleet 29 Nov: admitting 64 agents at once dropped the primed snapshots of agents admitted later in the same call as 'redundant' (their earlier turn... |
| `SNAP_DSNAP_FIRST` | bit-changing? | all | 1 | 1 | 1 | 1 | slot eviction's redundant rule takes redundant decode snapshots (mid-reply points from SNAP_GEN / SNAP_CAPTURE) before redundant turn starts and ends (q27fleet 29 Nov: the 27B agent fleet's primed contexts went first as the oldest redundant snapshots, and agents re-prefilled 8-9k each; host-only; 0 ... |
| `SNAP_KEEP_LIVE` | bit-changing? | all | 1 | 1 | 1 | 1 | slot eviction keeps every chain's last snapshot while redundant or consumed ones exist (a snapshot swaps out its own chain's shallower one; decode snapshots never take a chain's last) (fn-decode c43; host-only; 0 = the old rule) |
| `SNAP_TAIL` | bit-changing? | all | 1 | 1 | 1 | 1 | requests flagged tail_trim (the front end strips earlier replies' whitespace) keep no snapshot past the last position the next prompt reproduces, and hold the one below it while unconfirmed (fn-decode c44; host-only; 0 = off) |
| `SNAP_KEEP_PE` | same-bits | all | 0 | 0 | 0 | 0 | keep the newest prompt-end snapshot of each cached chain out of redundant eviction (and last in the any-snapshot fallback): a follow-up whose re-rendered history diverges inside the previous reply then resumes at the previous prompt's end instead of re-prefilling the whole context (fn-decode c38; ho... |
| `DS_XQMV_MR` | same-bits | deepseek | 1 | 1 | 1 | 1 | DeepSeek ds_xqmv: 0 keeps 8 pairs an expert in the accumulators; any other value (or unset) sizes them for the call's rows (2 / 4 / 8; IDEAS #59, same bits) |
| `HY4_PREFIX_ALIGN` | bit-changing? | hy4 | 32 | 32 | 32 | 32 | hy4_server with HY4_PREFIX_FAST: reused prefix lengths are a multiple of this (else of the prefill rows) |
| `HY4_PREFIX_MIN` | bit-changing? | hy4 | 256 | 256 | 256 | 256 | hy4_server: the shortest matched prefix a slot reuses |
| `HY_MQ_MIN` | bit-changing? | hy4 | 1073741824 | 1073741824 | 1073741824 | 1073741824 | Hy4: rows from which prefill uses the prefill MQA kernels (hy_lmqa_mq*); default never, so a prefill row has the decode row's bits; 16 = the old split (other prefill bits) |
| `Q4_BLOCK_CAP` | bit-changing? | all | 8 | 8 | 8 | 8 | DFlash2 on Qwen4-35B-A3B: the most rows of a draft block (0.7.1 capped it at 8 for a verify bug found to be the PLE n-gram ids, q4-single 6 Dec) |

## ops (44)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `LOAD_CACHE` | bit-changing? | all | -1 | -1 | -1 | -1 | conversion cache for converted loads (LOAD_QUANT): -1 auto (write when the estimated start-up is over LOAD_BUDGET_S; always read a complete entry), 0 never read or write, 1 always write. Bytes from the cache equal a cold conversion (results/loaders-2026-11-28) |
| `LOAD_CACHE_DIR` | bit-changing? | all | - | - | - | - | conversion cache root (default <model dir>/../.inferd-cache: the model's own volume) |
| `LOAD_CACHE_GIB` | bit-changing? | all | 128 | 128 | 128 | 128 | conversion cache quota (GiB): least recently used entries of other checkpoints are removed to make room; a write that would not fit, or would leave under 8 GiB free on the volume, is skipped |
| `LOAD_BUDGET_S` | bit-changing? | all | 30 | 30 | 30 | 30 | start-up budget (s, user 28 Nov): a converted load estimated above it writes the conversion cache (LOAD_CACHE=-1) |
| `INK_RING_REPLY` | bit-changing? | inkling | 1024 | 1024 | 1024 | 1024 | ink_server: the longest reply after which a follow-up turn still resumes from the snapshot at its prompt's end (ring slack: 164 KB per row per slot, so 1024 costs ~168 MB a slot; lower it on tight boxes, at the price of a full re-prefill after longer replies). Read in tools/ink_server.mm |
| `DS_DSPARK_DUMP` | bit-changing? | deepseek | - | - | - | - | DeepSeek V4.1 DSpark: write every ingest's taps and every draft's candidates, logits and head rows to this file (offline reference check, tools/ds_dspark_ref.py; no effect on output) |
| `G5_PRESIZE` | bit-changing? | glm5f | 1 | 1 | 1 | 1 | glm5f_server: size the step scratch at load with warm-up steps of the largest shapes this configuration makes (a prefill chunk past position 2048 beside max_running decode rows; decode-only steps on both pools), so the footprint is final before the first request (IDEAS #96) |
| `G5_FIT_FREE_GIB` | bit-changing? | glm5f | 0 | 0 | 0 | 0 | glm5f_server: refuse to serve (exit 3) when the host has fewer free GiB than this after load and warm-up; use with PRETOUCH=1 and G5_PRESIZE=1 so that free is the real margin; 0 = no check |
| `G5_SNAP_CHUNK` | bit-changing? | glm5f | 1 | 1 | 1 | 1 | glm5f_server: take a prompt's state snapshot at the START of its last prefill chunk, not at its end (IDEAS #91): a reply containing </think> makes GLM's template re-render the previous generation prompt's final </think> as <think>reasoning</think>, so the next turn diverges at the snapshot's last to... |
| `INFERD_HOME` | same-bits | all | - | - | - | - | install directory: build/core.metallib is read from here (default .) |
| `INFERD_NOCACHE` | same-bits | all | 1 | 1 | 1 | 1 | read the checkpoint past the file cache (aligned reads); 0 caches (warns when > 25% of RAM or > 50% of free memory) |
| `INFERD_PRESET` | same-bits | all | - | - | - | - | quality preset: exact (the default), fast (exact + KV8 + ATTN_IQ; Inkling INK_W8=2; DeepSeek DS_REPLAY=1), ane (exact + the 32-unit Neural Engine FFN split in prefill, an approximation) or legacy (the pre-21-Nov defaults, comparisons only) |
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
| `VISION_MARGIN_GIB` | bit-changing? | all | 0* | 0* | 0* | 0* | GPU budget headroom for the front end's vision tower [default: 1 GiB with VISION=1 on budgets up to 64 GiB, else 0] |
| `PF8_KV_FRAC` | bit-changing? | all | 1 | 1 | 1 | 1 | PF8 auto: KV room (x max_running x max_ctx) the copies must leave |
| `PREFILL_STEP` | bit-changing? | all | 0* | 0* | 0* | 0* | rows a step may hold while nothing decodes [default: 8192 for Flash-Next, else 0] |
| `PLE_SSD` | bit-changing? | all | -1* | -1* | -1* | -1* | Qwen4 PLE n-gram table: 1 = left on SSD (rows gathered on the host), 0 = in GPU memory, -1 = auto [default: -1 (auto: table > RAM / 4)] |
| `RESIDENCY` | same-bits | all | 0* | 0* | 0* | 0* | MTLResidencySet over every buffer [default: on with ANE_UNITS > 0 or without neural accelerators, else off] |
| `SPILL_DIR` | same-bits | all | - | - | - | - | SSD tier directory (off unless set) |
| `SPILL_GIB` | same-bits | all | 64 | 64 | 64 | 64 | SSD tier quota (GiB) |
| `SPILL_PERSIST` | same-bits | all | 0 | 0 | 0 | 0 | SSD tier survives restarts |
| `WARMUP` | same-bits | all | 1 | 1 | 1 | 1 | warm-up requests before the socket listens |
| `SPEC_ROWS` | bit-changing? | qwen dense (dflash2) | 0* | 0* | 0* | 0* | verify rows the drafter scratch, logits and GDN tapes are sized for (0: the old sizing) [default: Scheduler::spec_rows_cap(max_running, drafter block)] |
| `DS_DEC_PER_PF` | bit-changing? | deepseek | 1 | 1 | 1 | 1 | DeepSeek server with DS_CLASS: decode steps between two prompt-chunk steps while both kinds wait (1 = alternate; more favours the decoding requests over the prefilling ones). Scheduling only: replies do not change |
| `DS_SEQ_CAP` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | DeepSeek server: tokens per sequence slot [default: max_ctx] |
| `DS_CACHE_SEQS` | bit-changing? | deepseek | 0* | 0* | 0* | 0* | DeepSeek server: finished sequences kept for reuse [default: 2 x max_running] |
| `PRETOUCH` | same-bits | all | 0 | 0 | 0 | 0 | touch every page of each GPU buffer when it is allocated (it is zero then): the whole footprint is physical at load, so a server that does not fit fails at load rather than at its first step, when the untouched KV pool and scratch are first backed (GLM-5.3-Flash, 256 GB Studio, 23 Nov: free fell 30 ... |
| `HY_ENGRAM_RESIDENT` | same-bits | hy4 | 0* | 0* | 0* | 0* | Hy4 Engram tables read into anonymous memory once (the same bytes; ~9.9 GiB a layer at 4-bit g32); 0 = a read-only mapping (pages on first touch) [default: hy4_server: 1 (set at start unless given); tools: 0] |
| `INFERD_KNOBS` | same-bits | all | 0 | 0 | 0 | 0 | 1 (or --knobs): print the knob table (class, landing class, models, default, exact / fast / legacy / ane values, resolved value) after the preset layer, then exit; no model is loaded |

## debug (57)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `INK_ARGMAX_CHECK` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server: copy every row's logits to the host and abort if the GPU greedy pick (ink_argmax) differs from the host scan (testing). Read in tools/ink_server.mm |
| `INK_SPLIT_ONLY` | experimental | inkling | 0 | 0 | 0 | 0 | Inkling 2 Mini: every sequence on the split-K attention, also chunks of 16+ rows (testing; other bits than the tiled route). Read in models/inkling/model.h |
| `INK_TRACE` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server: one stderr line per step (rows by kind, step and drafter ms) and per request event. Read in tools/ink_server.mm |
| `INK_TRACE_EXP` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server, with INK_TRACE: each step line carries ex=U/M, the distinct (layer application, expert) pairs the step's rows selected of the M it could select (one small copy per application). M6 12 x 4k: step ms = 75.7 + 42.2 per 1,000 pairs, r = 0.93. Read in tools/ink_server.mm |
| `INK_MEMLOG` | experimental | inkling | 0 | 0 | 0 | 0 | ink_server: every N steps one stderr line with Metal's allocated size and the process footprint (IDEAS #98); 0 = off. Read in tools/ink_server.mm |
| `INK_LOOP_POOL` | experimental | inkling | 1 | 1 | 1 | 1 | ink_server: one autorelease pool per loop iteration (IDEAS #98); 0 = main's single pool, as before 23 Nov. Allocated size and footprint are flat either way on the M6 (12 x 4k, 1,536 steps). Read in tools/ink_server.mm |
| `NAX_ON_NONAX` | experimental | all | 0 | 0 | 0 | 0 | allow MLX-NAX kernels on a GPU without neural accelerators (wrong results; experiments only) |
| `DS_ROWS_TCHK` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek V4.1 DS_ROWS_T diagnostic: every tile call also runs the reference row kernel into a scratch and counts differing bytes on the GPU (ds_gen prints the table per shape); slow |
| `QSA_SEL_MEM` | experimental | flash-next | 0 | 0 | 0 | 0 | Qwen4 sparse attention: 1 = always use the memory-reading top-k selection (qsa_select_mem; the default uses it past QSA_SEL_VMAX x 1,024 groups). Same selections, slower at shorter contexts: for checking that both paths agree |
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
| `MTP_IDS_CHECK` | experimental | flash-next, glm53 | 0 | 0 | 0 | 0 | MTP: check draft ids |
| `MTP_SKIP_DRAFT` | experimental | flash-next, glm53 | 0 | 0 | 0 | 0 | MTP: junk drafts (test) |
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
| `G5_PROF` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash per-section timing |
| `G5_LAYERS` | experimental | glm5f | 0* | 0* | 0* | 0* | GLM-5.3-Flash: run only the first N layers [default: all layers] |
| `G5_DUMP` | experimental | glm5f | - | - | - | - | GLM-5.3-Flash dump file |
| `G5_SKIP` | experimental | glm5f | - | - | - | - | GLM-5.3-Flash: skip named parts |
| `DS_PROF` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek per-section timing |
| `DS_TOPK_CHECK` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek: run the host top-k beside the GPU's and compare every row (flushes; testing) |
| `HY4_LAYERS` | experimental | hy4 | 0* | 0* | 0* | 0* | Hy4: run only the first N layers [default: all layers] |
| `HY4_DUMP` | experimental | hy4 | - | - | - | - | Hy4 dump file |
| `HY4_DUMP_LAYER` | experimental | hy4 | * | * | * | * | Hy4: HY4_DUMP writes only these 0-based layers' streams (comma list) [default: every layer] |
| `HY4_RLOG_POS` | experimental | hy4 | -1 | -1 | -1 | -1 | Hy4 layer-streaming forward: dump router logits / picks of this position per MoE layer (HY4_DUMP dir) |
| `HY4_DUMP_LAST` | experimental | hy4 | 0 | 0 | 0 | 0 | Hy4: dump the last row only |
| `HY4_TEACH` | experimental | hy4 | - | - | - | - | Hy4: teacher-forced residual file |
| `DS_XSKIP` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek (timing only, outputs wrong): 1 drops the routed gate/up and down GEMVs, 2 only down, 3 only gate/up |
| `HY4_LOG_ADMIT` | experimental | hy4 | 0 | 0 | 0 | 0 | hy4_server: log each admission (slot, reuse) |
| `HY4_POISON_FREE` | experimental | hy4 | 0 | 0 | 0 | 0 | hy4_server: fill a freed slot's KV with NaN so a stale read shows as NaN logits (counted and logged) |
| `HY4_SERVER_IDS` | experimental | hy4 | - | - | - | - | hy4_server: directory for each request's prompt and generated ids (served text == engine greedy checks) |
| `HY_FORCE_DENSE` | experimental | hy4 | 0 | 0 | 0 | 0 | Hy4: sparse attention layers run dense (debug only) |
| `HY_GPU_TIME` | experimental | hy4 | 0 | 0 | 0 | 0 | Hy4 ops context: record GPU time per command buffer |
| `HY_PROF` | experimental | hy4 | 0 | 0 | 0 | 0 | Hy4 ops context: per-dispatch profile |
| `PLE_IDS_STALE` | experimental | all | 0 | 0 | 0 | 0 | A/B only (wrong outputs): DFlash2 verify rows on Qwen4 keep the host's placeholder PLE n-gram ids, as 0.7.0 / 0.7.1 did |

## experiment (49)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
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
| `G5_NO_QMV` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: no qmv |
| `G5_HOST_MOE` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: MoE on the host |
| `G5_HC_OLD` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: old HC kernels |
| `G5_IDX_SCALAR` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: scalar indexer |
| `G5_TOP_BISECT` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: bisection top-k instead of radix |
| `G5_OLD_ATTN` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: old attention kernel |
| `G5_MMA_LAZY` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash g5s_mla_mma lazy rescale |
| `G5_ROUTER_OLD` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash: old router |
| `G5_NO_SNAP` | experimental | glm5f | 0 | 0 | 0 | 0 | GLM-5.3-Flash server: no snapshots |
| `GLM_ATTN_MMA` | experimental | glm53 | 1 | 1 | 1 | 1 | GLM-5.3 key-split decode attention |
| `HY_HOST_MOE` | experimental | hy4 | 0 | 0 | 0 | 0 | Hy4: MoE on the host |
| `DS_DEC_SPLIT` | experimental | deepseek | 0 | 0 | 0 | 0 | ds_server (with DS_CLASS): > 0 caps a decode step at min(DS_ROWS, 32) rows when DS_ROWS > 0. Read in tools/ds_server.mm |
| `DS_GQMV_K` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek ds_gqmv (DS_GQMV): only the projection with this K (5120 gate/up, 2304 down); 0 = every projection (timing) |
| `DS_ROWS_X` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek ds_rows: > 0 picks the ds_rowsx variant (timing) |
| `DS_XL` | experimental | deepseek | 0 | 0 | 0 | 0 | DeepSeek routed experts on ds_xl (MLX's gather bodies) with PF * 10 + NSG, e.g. 14; 0 off (timing) |
| `DS_XL_K` | experimental | deepseek | 0 | 0 | 0 | 0 | DS_XL: only the projection with this K; 0 = every projection |
| `HY4_PREFIX_FAST` | experimental | hy4 | 0 | 0 | 0 | 0 | hy4_server: reuse a slot's prefix by token match alone at HY4_PREFIX_ALIGN granularity (other chunk boundaries than a fresh prefill) |
| `HY_NO_QMV` | experimental | hy4 | 0 | 0 | 0 | 0 | Hy4: no qmv (MLX's qmm at every row count) |

## tool (94)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
| `INK_BENCH_ROWKS2` | tooling | inkling | - | - | - | - | ink_test bench: a second pass over the B list with these route codes (INK_ROWK value + 100 for INK_DEC_NAX + 200 for INK_HEAD_NAX). Read in tools/ink_test.mm |
| `INK_MAX_TOKENS` | tooling | inkling | 1024 | 1024 | 1024 | 1024 | ink_test: rows per step the model is built for (the prefill chunk of bench). Read in tools/ink_test.mm |
| `INK_MAX_CTX` | tooling | inkling | 8704 | 8704 | 8704 | 8704 | ink_test: tokens per slot (logits / gen / repeat / batch). Read in tools/ink_test.mm |
| `INK_BENCH_PF` | tooling | inkling | 1 | 1 | 1 | 1 | ink_test bench: sequences prefilled together per step. Read in tools/ink_test.mm |
| `MTP_TABLE_NEG` | tooling | flash-next, glm53 | 0 | 0 | 0 | 0 | mtp_table_test negative control: 1 judges draft coverage against the slot's previous table (the Spark ordering); the test must then fail. Read in tools/mtp_table_test.cc |
| `INK_BENCH_REFILL` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test bench: re-prefill every slot for each B (default: slots are kept across the B list). Read in tools/ink_test.mm |
| `INK_BENCH_ROWKS` | tooling | inkling | - | - | - | - | ink_test bench: a comma list of INK_ROWK values, one decode loop each on the same slots. Read in tools/ink_test.mm |
| `INK_BENCH_DSPARK` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test bench: attach the DSpark drafter (the context update's prefill cost). Read in tools/ink_test.mm |
| `INK_PROF_DECODE` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test bench with PROF_KERNELS=1: profile the decode steps only, one table per B. Read in tools/ink_test.mm |
| `INK_SPEC_PRINT` | tooling | inkling | 0 | 0 | 0 | 0 | ink_test spec: print the generated ids. Read in tools/ink_test.mm |
| `HY_QMVM_SHAPE` | tooling | hy4 | - | - | - | - | Hy4: qmvm rows per simdgroup, simdgroups ("2,4") |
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
| `G5_SKIPS` | tooling | glm5f | - | - | - | - | glm5f_test SKIP sets |
| `G5_SHAPES` | tooling | glm5f | - | - | - | - | glm5f_test dcbench: G5_SHAPE sets separated by ; (- = the defaults, best = each family's fastest single-family set combined) |
| `G5_LASTDEC` | tooling | glm5f | 0 | 0 | 0 | 0 | glm5f_test last decode |
| `ANE_H` | tooling | qwen dense | 0 | 0 | 0 | 0 | ane_probe: hidden size |
| `DK_DUMP` | tooling | all | 0 | 0 | 0 | 0 | moe_m1_bench: dump the first run |
| `DK_PARTS` | tooling | all | 0 | 0 | 0 | 0 | kda_bench: time launch pairs |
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
| `G5_DUMPX` | tooling | glm5f | - | - | - | - | glm5f_test: dump hidden states to this file |
| `G5_DUMPX_FROM` | tooling | glm5f | 2048 | 2048 | 2048 | 2048 | glm5f_test G5_DUMPX: first position |
| `G5_PF_SEQ` | tooling | glm5f | 0 | 0 | 0 | 0 | glm5f_test: sequence of G5_PF_TOKS |
| `G5_PF_TOKS` | tooling | glm5f | - | - | - | - | glm5f_test: prefill token file |
| `G5_STEP_PF` | tooling | glm5f | 0 | 0 | 0 | 0 | glm5f_test: prefill in steps of this many rows |
| `HY_BENCH_ARMS` | tooling | hy4 | - | - | - | - | hy4_test bench: arms |
| `HY_BENCH_ARM_CLEAN` | tooling | hy4 | 0 | 0 | 0 | 0 | hy4_test bench: clean runs per arm |
| `HY_BENCH_ARM_PROF` | tooling | hy4 | 0 | 0 | 0 | 0 | hy4_test bench: profiled steps per arm |
| `HY_BENCH_PPROF` | tooling | hy4 | 0 | 0 | 0 | 0 | hy4_test bench: prefill profile |
| `HY_BENCH_PROF` | tooling | hy4 | 0 | 0 | 0 | 0 | hy4_test bench: profiled steps |
| `HY_BENCH_SHAPES` | tooling | hy4 | - | - | - | - | hy4_test bench: qmvm shapes |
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
| `RD_K` | tooling | all | 2 | 2 | 2 | 2 | glm_rowdiff: verify rows |
| `RD_MAXSEQS` | tooling | all | 2 | 2 | 2 | 2 | glm_rowdiff: sequences |
| `RD_OUT` | tooling | all | - | - | - | - | glm_rowdiff: output |
| `SIM_BUDGETS` | tooling | all | - | - | - | - | tree_sim: budgets (12,16) |
| `SIM_DECAYS` | tooling | all | - | - | - | - | tree_sim: decays (0) |
| `SIM_DEPTHS` | tooling | all | - | - | - | - | tree_sim: depths (15) |
| `SIM_KIDS` | tooling | all | - | - | - | - | tree_sim: kids (4) |
| `SIM_SLOPES` | tooling | all | - | - | - | - | tree_sim: slopes (0) |
| `SIM_TEMPS` | tooling | all | - | - | - | - | tree_sim: temperatures (1,1.5,2) |
| `TAIL_NOWS` | tooling | all | 0 | 0 | 0 | 0 | snapgap_test: control, no tails |
| `TAIL_ONLY` | tooling | all | - | - | - | - | snapgap_test: one tail scenario |

## frontend (41)

| knob | landing | models | default | exact | fast | legacy | doc |
|---|---|---|---|---|---|---|---|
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
