// The knob registry (refactor P2, 2026-11-20): every environment knob the engine, its servers and its gate tools read,
// declared once with its class, its exactness kind (for options that change outputs), its parse rule, its default and
// range, and a one-line doc. Code reads knobs only through the accessors below (knob::i / on / f / present / strict /
// raw), never through getenv, so `--print-config` can list every resolved value and correctness_hash() can name the
// numerics a run used.
//
// P2 changes no behaviour: each accessor keeps the parse its call site had (atoi, atoi != 0, presence, the R03
// range-checked parse) and reads the environment at the same moment the old getenv did (tools setenv knobs at run
// time, e.g. RESIDENCY in ds_server). Malformed values parse exactly as before; init() only warns about them.
//
// Classes (03 §3.1): Correctness changes outputs or numerics; Ops sizes and deploys; Perf moves thresholds and tiles;
// Debug and Experiment do not belong in production; Tool is read by test tools only; Frontend is read by
// frontend/serve.py or run.sh (registered so the unknown-knob warning stays quiet).
// Options (01 §7.1): a Correctness knob says whether it is Exact (no numeric deviation by construction), Approx (an
// approximation: off in the `exact` preset), DrafterOnly (changes drafts, never outputs) or ModelDefined (the model's
// own rule, e.g. QSA sparsity), or ActQAT.
// ActQAT (refactor C2, REPLAN (b) #10; user decisions 21 Nov ~22:15): a checkpoint trained with activation QAT (FP8 / FP4
// act_quant in the model's own forward) is run exactly WITHOUT the activation quantisation: bf16 activations on the
// dequantised weights (DeepSeek's exact = bf16 activations, closest to the fp32 reference; Inkling dequantises with no
// activation quantisation). Applying the model's activation QAT is an ActQAT option: default 0, no context rule, and on
// in no preset (exact, fast and legacy all leave it off), so it is only ever a named opt-in with its measured cost in
// the doc. Checked at compile time (act_qat_ok below) and by build/registry_test.
//
// Presets: a preset is a layer under the environment. `exact` (the default since 21 Nov) turns every Approx option off;
// `fast` is exact + KV8 + ATTN_IQ, the options with no measurable cost (plus INK_W8=2, DeepSeek's DS_REPLAY and Qwen4-35B-A3B's QA8_W8, each KL-gated); `legacy` reproduces the pre-21-Nov defaults
// for comparisons. Every int8-activation path is a named opt-in in no preset. Select with --preset NAME or
// INFERD_PRESET; it is applied in init() by setting the preset's knobs in the environment where the environment does
// not already set them (so an explicit knob always wins over the preset).
#pragma once
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <set>
#include <string>
#include <vector>

extern char** environ;

// Range-checked parses for launch-time values (argv and the strict knobs): the whole value must parse and lie in
// [lo, hi], or the program stops with a message (Codex review 2026-11-03, R03: atoi read "64k" as 64 and "-1" as a huge
// allocation once cast to size_t).
inline long long knob_int(const char* name, const char* v, long long lo, long long hi) {
  char* end = nullptr;
  errno = 0;
  const long long x = v ? strtoll(v, &end, 10) : 0;
  if (!v || !*v || *end || errno || x < lo || x > hi) {
    fprintf(stderr, "%s=%s: expected an integer in [%lld, %lld]\n", name, v ? v : "", lo, hi);
    exit(1);
  }
  return x;
}
inline double knob_num(const char* name, const char* v, double lo, double hi) {
  char* end = nullptr;
  const double x = v ? strtod(v, &end) : 0;
  if (!v || !*v || *end || !std::isfinite(x) || x < lo || x > hi) {
    fprintf(stderr, "%s=%s: expected a number in [%g, %g]\n", name, v ? v : "", lo, hi);
    exit(1);
  }
  return x;
}

namespace knob {

enum class Cls : uint8_t { Correctness, Ops, Perf, Debug, Experiment, Tool, Frontend };
enum class Opt : uint8_t { None, Exact, Approx, DrafterOnly, ModelDefined, ActQAT };
// Atoi: atoi(value) (no range check; out-of-range values only warn). Flag: atoi(value) != 0. Present: set at all (any
// value, even 0, turns it on). Str: the string. Atof: atof(value). Int / Num: range-checked, exit on a bad value.
enum class Parse : uint8_t { Atoi, Flag, Present, Str, Atof, Int, Num };
struct Def {
  const char* name;
  Cls cls;
  Opt opt;
  Parse parse;
  double dflt;       // the default when `rule` is empty
  const char* rule;  // non-empty: the default depends on the model, machine or launch; the reader supplies it
  double lo, hi;     // the accepted range (Int/Num: enforced; Atoi/Atof: a warning)
  const char* help;
};

constexpr double kBig = 1e18;

// X(NAME, class, option, parse, default, rule, lo, hi, doc)
// clang-format off
#define INFERD_KNOBS(X) \
  /* ---- correctness: options that change outputs or numerics ---- */ \
  X(KV8, Correctness, Approx, Flag, 1, "on in `fast`; off in `exact` (the default preset); off for Gemma-4", 0, 1, "8-bit KV values + a float scale per (slot, kv head); 0 = bf16 KV. In `fast`: no detectable cost on the 27B / 4B / 9B (P0 20-21 Nov); Gemma-4 31B median KL x1.8-2.0, so its rule keeps it off. Halves KV bytes (~2x the agent capacity); 8-stream decode -5 to -26% step time") \
  X(KV4, Correctness, Approx, Flag, 0, "", 0, 1, "4-bit KV (needs KV8; Qwen3.5 family with 256-dim heads), Hadamard-rotated") \
  X(KV4_ROT, Correctness, Approx, Atoi, 3, "", 0, 3, "KV4 rotations: 1 K+q, 2 V, 3 both") \
  X(ATTN_IQ, Correctness, Approx, Flag, 1, "on with KV8 (`fast`) unless KV4; off in `exact`", 0, 1, "int8 queries in verify attention with KV8. In `fast`: no measurable cost (27B; a no-op on the 35B / 4B / 9B shapes)") \
  X(W4A8, Correctness, Approx, Flag, 0, "", 0, 1, "OPT-IN, not in any preset (21 Nov; user, 29 Nov: fast stays clean): int8 activations x 4/8-bit weights for 3..W4A8_MAX rows (weights flipped at load; QA8 / MOE_QA8 / PF8 need it). FAILS our D10 gate on every dense Qwen measured, the 27B included: 27B with fast + QA8=-1 (q27fleet 29 Nov, KV8, vs R0) median KL x2.4 (v8) / x2.2 (c256) / x2.0 (c2048), dKL +0.014 [+0.003, +0.031] / +0.012 [+0.002, +0.027] / +0.009 [-0.000, +0.022]; 4B / 9B 4-bit median x2.1-2.7; 35B x1.25. Gain: 8-stream decode / verify -21 to -28% step time (27B, Studio)") \
  X(FUSE_A8, Correctness, Approx, Atoi, 3, "", 0, 3, "fuse the W4A8 activation quantisation: 0 off, 1 silu_mul_a8, 3 also rmsnorm_a8") \
  X(QA8, Correctness, Approx, Atoi, 0, "", -1, 1, "OPT-IN, not in any preset: int8-activation prefill GEMM on packed 4-bit weights (>= QA8_MIN rows; needs W4A8=1): 1 force, -1 where it applies (NAX, not Flash-Next, not with PF8=1), 0 off. FAILS D10 on the 27B (with W4A8, see W4A8). Cost: 27B dKL +0.013-0.016; 4B / 9B 4-bit fail D10 (x2.5-3.0); Gemma-4 x1.73, 35B x1.34. Gain: prefill +34-53% (27B, Studio), +41-63% (9B / 4B, minis)") \
  X(PF8, Correctness, Approx, Atoi, 0, "", -1, 1, "OPT-IN, never automatic since 21 Nov: rotated int8 prefill GEMM with int8 weight copies (needs W4A8=1): 1 force, -1 the old room rule (server: by KV room, off where QA8 is on, off for Flash-Next; tools: NAX and a >= 40 GiB budget), 0 off. Cost: 9B 8-bit fails D10 (median x3.3, M5 Pro). Gain: prefill +53-65% (9B 8-bit, M5 Pro)") \
  X(AQ_EMU, Experiment, None, Atoi, 0, "", 0, 128, "EXPERIMENT (lane pf082m): emulate int8 activations on prefill GEMM inputs (Qwen3.5-family dense linears): quantise-dequantise every N values (16 / 32 / 64 / 128) with absmax / 127; 0 off") \
  X(AQ_ROT, Experiment, None, Atoi, 0, "", 0, 512, "EXPERIMENT (lane pf082m): with AQ_EMU, rotate each block of N values (64 / 128 / 256 / 512) by an orthonormal Hadamard before quantising and back after (rotation with exact weights: an upper bound); 0 none") \
  X(AQ_SKIP, Experiment, None, Atoi, 0, "", 0, 31, "EXPERIMENT (lane pf082m): AQ_EMU skips these linears: 1 in_proj, 2 out_proj, 4 gate_up, 8 down, 16 lm_head") \
  X(AQ_MIN, Experiment, None, Atoi, 256, "", 1, 1 << 20, "EXPERIMENT (lane pf082m): AQ_EMU applies to steps of at least this many rows") \
  X(GG_DEC_OLD, Perf, None, Flag, 0, "", 0, 1, "A/B only (lane pf082m): GGUF_NATIVE expert GEMMs with the old staging decode (codes through half, IQ4_XS codebook in fp32) instead of int8 codes straight from the blocks; the same codes, scales and bits") \
  X(GG_LIVE, Perf, None, Flag, 1, "", 0, 1, "GGUF_NATIVE 32-row expert tiles (gg_gqmm_nax) that hold <= 16 live rows run as 16-row matmuls (Splash's live-row tiles; lane pf082m, 22 Dec): same bits (served --ref MATCH on Q4_K_M and IQ4_XS), +2.6-4.8% prefill (M6 IQ4_XS 16k 1,361 -> 1,400 GPU tok/s); 0 = every tile 32 rows") \
  X(GG_DIAG, Debug, Approx, Atoi, 0, "", 0, 2, "Timing only (lane pf082m), wrong outputs: GGUF_NATIVE 32-row expert GEMMs with 1 = only the first K slice's weights decoded, 2 = no matmuls; splits gqmm time into decode, matmul and staging") \
  X(GG_SG, Perf, None, Flag, 0, "", 0, 1, "EXPERIMENT (lane pf082m): GGUF_NATIVE expert GEMMs on per-simdgroup staged tiles (each simdgroup decodes its own 32 columns' int8 codes into its own double-buffered stage, activations read from device memory: Splash's layout in the exact arithmetic); byte-compare before any default") \
  X(GG_PF, Perf, None, Flag, 0, "", 0, 1, "EXPERIMENT (lane pf082m): GGUF_NATIVE 32-row expert GEMMs load the next K slice's raw Q4_K / Q5_K / IQ4_XS bytes into registers before the current slice's matmuls (Splash's payload prefetch) and decode them from there: the same bytes and expressions; byte-compare before any default") \
  X(GG_LIVE64, Perf, None, Atoi, 16, "", 0, 1 << 20, "GGUF_NATIVE expert GEMMs (NAX GPUs) on 64-row tiles from this many rows an expert (mean; 0 = off), overriding GGUF_NATIVE_NAX=32, with GG_LIVE's live-row dispatch (16 / 32 / 64-row matmuls): each expert's weights read once for up to 64 rows. Same bits (byte-compared at chunks 1-1536 and B = 1 / 16). Qwen4-35B GGUF prefill with GG_NOGATHER: M6 +7.8% at 16k, M5 Pro +6.3%") \
  X(GG_NOGATHER, Perf, None, Flag, 1, "", 0, 1, "GGUF_NATIVE expert gate/up GEMMs on NAX GPUs read the token rows in place through the sorted row map (no moe_gather copy); other paths gather first as before. Same rows and arithmetic, byte-compared") \
  X(GG_LIVE128, Perf, None, Atoi, 0, "", 0, 1 << 20, "EXPERIMENT (lane pf082m): GGUF_NATIVE Q4_K / Q5_K / IQ4_XS expert GEMMs on 128 x 128 tiles from this many rows an expert (mean; 0 = off) where GG_LIVE64 picked 64, live-row ladder 16 / 32 / 64 / 128 (2,048-row prefill steps). Same bits expected; byte legs decide") \
  X(HC_INJN_REG, Perf, None, Flag, 0, "", 0, 1, "EXPERIMENT (lane pf082m): Qwen4 prefill hc_inject_norm keeps each thread's updated stream values in registers for the normalised store (one read of the stream instead of two); same values and arithmetic, byte legs decide") \
  X(GG_WH, Correctness, Approx, Atoi, 0, "", 0, 1 << 30, "EXPERIMENT (lane pf082m): GGUF_NATIVE Q4_K / Q5_K expert GEMMs (gg_gqmm_nax) of >= this many gathered rows stage the weights dequantised to half (w = a * code - b, rounded) and run one matmul per K slice with no per-run fp32 epilogue, as Splash's and llama.cpp's staged tiles do; 0 = off. Changes bits; not in any preset until it passes D10") \
  X(GG_A8, Correctness, Approx, Atoi, 0, "", 0, 1 << 30, "OPT-IN (lane pf082m): GGUF_NATIVE expert GEMMs (gg_gqmm_nax) of >= this many gathered rows take int8 activations (one scale per row per 32 values, quantised while staged) on the integer tensor path; 0 = off. Not in any preset until it passes D10") \
  X(QA8_W8_Q1, Perf, None, Flag, 0, "", 0, 1, "QA8_W8: the older 2-values-a-lane activation quantiser (A/B only: the same bytes as the default 8-values-a-lane one)") \
  X(QA8_W8, Correctness, Approx, Flag, 0, "1 in `fast` (Qwen4-35B-A3B only); 0 in `exact`", 0, 1, "In `fast` for Qwen4-35B-A3B only (lane pf082m; other models: only when set by the user): prefill GEMMs of >= QA8_MIN rows on 8-bit weights (Qwen4-35B-A3B's dense linears) as int8 activations x the 8-bit codes (qa8_gemm W8; one activation scale per row per 64-group). Cost (D10 vs the build's exact dump, Qwen4 Q4_K_M, M5 Pro, q4-4x2048): bf16 KV KL mean 0.0237 vs 0.0228, median 0.0030 vs 0.0027, p99 0.243 vs 0.234, PASS; KV8 PASS. Gain: GPU prefill +8.0% (M6) / +6.7% (M5 Pro) at 4k-16k") \
  X(QA8_G32, Correctness, Approx, Flag, 0, "", 0, 1, "OPT-IN (lane pf082m): QA8 / QA8_W8 quantise activations with two int8 scales per 64-group (codes 0-7 and 8-15 of each 16-run) instead of one. Not in any preset until it passes D10") \
  X(QA8_SKIP, Correctness, Approx, Atoi, 0, "", 0, 31, "OPT-IN search knob (lane pf082m): linears kept on bf16 activations where QA8 would take them, a mask: 1 in_proj (qkv / GDN in), 2 out_proj, 4 gate_up, 8 down, 16 lm_head; 0 none") \
  X(QA8_SKIP_EDGE, Correctness, Approx, Atoi, 0, "", 0, 64, "OPT-IN search knob (lane pf082m): the first and last N layers keep bf16 activations everywhere under QA8; 0 none") \
  X(MOE_QA8, Correctness, Approx, Atoi, 0, "", 0, 1, "OPT-IN: int8 activations for routed experts (QA8G) from MOE_QA8_MIN rows (needs QA8 on). Cost: 35B dKL +0.0004 / +0.0019, not significant (Studio P0)") \
  X(STATE_BF16, Correctness, Approx, Flag, 0, "", 0, 1, "GDN recurrent state in bf16 instead of fp32 (not lossless)") \
  X(ANE_UNITS, Correctness, Approx, Atoi, 0, "", -2, 1024, "OPT-IN since 21 Nov: FFN units split onto the Neural Engine during prefill (fp16 there, rotated W8A8): N units, -2 = the `ane` preset's rule (27B: 32 on <= 12-core NAX GPUs, else 0), -1 = the old machine rule (26 on M4 / M4 Pro <= 20 cores without NAX, 20 on the 96 GB 30-core M3 Max 27B, 0 elsewhere), 0 off. Cost: 27B on M4 Pro no detectable cost vs mlx_lm; a no-op on the 9B / 4B (hidden % 2560). Gain: 27B prefill +65-71% on M4 Pro") \
  X(ANE_A8, Correctness, Approx, Flag, 1, "", 0, 1, "ANE split: int8 rotated activations for gate/up") \
  X(ANE_A8D, Correctness, Approx, Flag, 0, "", 0, 1, "ANE split: int8 activations for down too (overflows on the laptop)") \
  X(Q4_NATIVE56, Correctness, Exact, Flag, 0, "", 0, 1, "mixed-width linears: keep native 5/6 bits instead of widening to 8 (both exact)") \
  X(QSA, Correctness, ModelDefined, Flag, 1, "", 0, 1, "Flash-Next QSA sparse-attention indexer (0: every attention layer dense)") \
  X(LOOP, Correctness, ModelDefined, Str, 0, "", -kBig, kBig, "Flash-Next recurrent-depth (looped) adapter: a directory with loop_adapter_mlx.safetensors + loop_adapter_mlx.json (the mlx_serve_looped_qwen4_exp_v1 sidecar, pre-folded for its num_passes T). The core layers run T times, each extra pass on its own KV / QSA / GDN state, with the adapter's entry, mixers and LoRAs. Unset: the stock model, unchanged. Read in models/qwen35/config.h, models/qwen4/loop.h") \
  X(LOOP_STATS, Debug, None, Flag, 0, "", 0, 1, "LOOP: per step, the relative change of the core's exit state between passes (||s_p - s_{p-1}|| / ||s_{p-1}||, every row) into a host-readable buffer (decode_test / research tools)") \
  X(QSA_INDEXER_BUDGET, Correctness, Approx, Int, 0, "", 0, 8192, "Flash-Next QSA token budget (0: checkpoint, 2048/4096/8192: override). Larger budgets allocate extra GPU scratch beyond the memory plan") \
  X(LOAD_CACHE, Ops, None, Atoi, -1, "", -1, 1, "conversion cache for converted loads (LOAD_QUANT): -1 auto (write when the estimated start-up is over LOAD_BUDGET_S; always read a complete entry), 0 never read or write, 1 always write. Bytes from the cache equal a cold conversion (results/loaders-2026-11-28)") \
  X(LOAD_CACHE_DIR, Ops, None, Str, 0, "", -kBig, kBig, "conversion cache root (default <model dir>/../.inferd-cache: the model's own volume)") \
  X(LOAD_CACHE_GIB, Ops, None, Num, 128, "", 1, 1 << 20, "conversion cache quota (GiB): least recently used entries of other checkpoints are removed to make room; a write that would not fit, or would leave under 8 GiB free on the volume, is skipped") \
  X(LOAD_BUDGET_S, Ops, None, Num, 30, "", 0, 86400, "start-up budget (s, user 28 Nov): a converted load estimated above it writes the conversion cache (LOAD_CACHE=-1)") \
  X(LOAD_PREFETCH, Perf, None, Atoi, 3, "", 0, 64, "converted loads (LOAD_QUANT): worker threads converting linears ahead of the loader (read + dequantise + quantise overlap the GPU copies); 0 = convert on the loader's thread. Same bytes either way (weights_test --hash)") \
  X(LOAD_PREFETCH_GIB, Perf, None, Num, 4, "", 0.1, 1 << 20, "converted loads: most converted-but-unread output the prefetch workers may hold (GiB)") \
  X(LOAD_QUANT, Correctness, Approx, Atoi, 0, "", 0, 8, "OPT-IN, LOSSY vs the checkpoint, in no preset (loaders lane 28 Nov): quantise every bf16 linear / embedding of the text model at load to MLX affine at this many bits, group 64 (4 or 8; 2, 3, 5, 6 load through the mixed-width path), with MLX's own rule (src/formats/affine.h: the bytes mlx_vlm's conversion of the same weights has; whole-checkpoint byte compare in results/loaders-2026-11-28). --quant a4 / a8 / keep sets it. 0 = keep the checkpoint's own format (bf16 stays bf16)") \
  X(GGUF_NATIVE, Correctness, Exact, Flag, 0, "", 0, 1, "OPT-IN (gap-gguf lane, 12 Dec; ops D5a): Qwen4 GGUF (qwen4exp) loads keep the routed experts in their stored GGUF blocks (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) and run them on native block kernels (kernels/moe/moe_gg.metal) instead of dequantising and re-quantising them to MLX affine at load. Steps of <= 8 rows run the decode-sized launches (moe_gg_gu / moe_gg_dn), larger steps the sorted path with a native gathered GEMM (gg_gqmm). Other linears are unchanged") \
  X(GGUF_NATIVE_NAX, Perf, None, Atoi, 1, "", 0, 64, "GGUF_NATIVE prefill (steps over GGUF_NATIVE_ROWS rows) on GPUs with neural accelerators: 1 (auto) = gg_gqmm_nax with 64-row tiles when the step averages >= 64 rows an expert (GGUF types; NVFP4 from 16), 32 from 4, else 16 (64 from 16 rows before q4opt, 19 Dec; 64 from 64 since pf082m, 21 Dec); 16 / 32 / 64 = that tile; 0 = gg_gqmm (fp32 simdgroup tiles, any GPU). The stored codes x bf16 activations on matmul2d, scales in an fp32 epilogue (exact)") \
  X(GGUF_NATIVE_UROWS, Perf, None, Atoi, 0, "", 0, 128, "GGUF_NATIVE (default 0 = off: slower than the sorted NAX GEMM's 16-row tiles on both machines, 16-64 rows: Studio 25.6 / 41.1 / 71.4 ms against 22.4 / 28.2 / 36.6, M6 79.8 / 138.1 / 254.6 against 69.3 / 103.3 / 154.1, ggf-bench-*-12 runs 1435 / 1436): steps over GGUF_NATIVE_ROWS and up to this many rows run the unique-expert launches (each routed expert of the step read once for every row that picked it: many agents' verify blocks, ~2 rows an expert), larger steps the sorted gathered GEMM; 0 = off (T * top-k <= 1024)") \
  X(NVFP4_ROWHDR, Perf, None, Flag, 0, "", 0, 1, "NVFP4 routed experts read natively (ModelOpt checkpoints, Basalt packs): 0 (default since 17 Dec, lane basalt) = type-101 rows; 1 = type-100 rows, each with a 16-byte header holding its weight_scale_2; type-101 = rows without the header and the scales in one fp32 table per stack (one entry per expert and part), 16 B less per row (0.47 GiB on Qwen4-35B-A3B). The kernels form every weight from the same fp32 operands in the same order, so the outputs are byte-identical (build/nvfp4_test). Read in src/moe.h load_moe_native") \
  X(GGUF_NAX_REG, Perf, None, Flag, 1, "1 (q4opt, 19 Dec)", 0, 1, "GGUF_NATIVE prefill on NAX GPUs (gg_gqmm_nax): the epilogue's per-element index lists sized to the tile's destination capacity with unrolled loops (registers), instead of 128-entry arrays with runtime-bounded loops (stack memory). Same arithmetic, same bits (q4opt, 19 Dec)") \
  X(GGUF_NAX_TILE, Perf, None, Atoi, 2, "2 (auto, q4opt 19 Dec)", 0, 2, "GGUF_NATIVE prefill on NAX GPUs: 0 = 64 outputs a tile on 4 simdgroups (K slices of 128), 1 = 128 outputs on 8 simdgroups (K slices of 64), 2 = 128 for Q4_K / Q5_K / IQ4_XS and 64 for the other types, on 32- and 64-row tiles (16-row tiles are always 64 wide). Same bytes either way") \
  X(GGUF_NATIVE_ROWS, Perf, None, Atoi, 8, "", 1, 8, "GGUF_NATIVE: steps of up to this many rows run the decode-sized launches (moe_gg_*), larger steps the sorted path (gg_gqmm / gg_gqmm_nax). 8: at 5-8 rows the sorted path's mostly empty tiles cost 2x on the M6 (ggf-bench-iq4-m62-6)") \
  X(GGUF_MID_BITS, Correctness, Approx, Atoi, 0, "", 0, 8, "Qwen4 GGUF (qwen4exp) loads: the MLX affine width for 5-bit GGUF types (Q5_K, Q5_0, Q5_1). 0 (default) or 8: never below the source's precision (Unsloth UD-Q4_K_S stores every routed expert down_proj as Q5_K on purpose). 4: opt-in for tight memory (the 32 GB Macs), ~5 GiB less on the 35B-A3B at a fidelity cost. Q6_K and wider always load at 8, 4-bit and narrower at 4 (3-bit types go up to 4)")  \
  X(INK_W8, Correctness, Approx, Atoi, 0, "2 in `fast`; 0 in `exact`; 3 a named opt-in", 0, 3, "Inkling 2 Mini: 8-bit copies (symmetric int8, half scale per 64) for decode / verify steps: 1 attention projections, 2 head, 3 both. M6 B=1 2k decode 23.4 -> 25.0 tok/s with 2 (`fast`), 30.9 with 3 (16k 21.4 -> 22.7 / 27.6). Cost on ink1400 (paired vs exact): head dKL +0.00003 [+0.00001, +0.00005] (D10 pass); attention (3, OPT-IN, in no preset) dKL +0.00146 [+0.00048, +0.00279] (D10 median fails, 1 material flip of 140)") \
  X(INK_CLASS, Correctness, Exact, Atoi, 1, "", 0, 1, "Inkling 2 Mini: route linears per row class (the leading decode / verify rows of a step on the row kernels, a prefill chunk on its GEMM), so a decode row beside another request's chunk computes what it computes alone; 0 = the old whole-step route by total rows (served replies then depend on arrival timing). Read in models/inkling/model.h") \
  X(INK_PF_PLAN, Correctness, Exact, Atoi, 1, "", 0, 1, "ink_server: a request's prefill chunks are min(left, prefill_rows) rows whatever else shares the step; 0 = the old rule (a chunk shrinks to the step's leftover rows, so chunk boundaries depend on the other requests). Read in tools/ink_server.mm") \
  X(INK_ROWK, Perf, None, Atoi, 8, "", 0, 64, "Inkling 2 Mini: the most row-class rows the row kernels take (above it the grouped expert GEMV / GEMM route); 0 = no limit. ink_test bench sweeps it. Read in models/inkling/model.h") \
  X(INK_RING_REPLY, Ops, None, Atoi, 1024, "", 0, 65536, "ink_server: the longest reply after which a follow-up turn still resumes from the snapshot at its prompt's end (ring slack: 164 KB per row per slot, so 1024 costs ~168 MB a slot; lower it on tight boxes, at the price of a full re-prefill after longer replies). Read in tools/ink_server.mm") \
  X(INK_ARGMAX_CHECK, Debug, None, Flag, 0, "", 0, 1, "ink_server: copy every row's logits to the host and abort if the GPU greedy pick (ink_argmax) differs from the host scan (testing). Read in tools/ink_server.mm") \
  X(INK_SPLIT, Correctness, Exact, Atoi, 64, "", 32, 4096, "Inkling 2 Mini: keys per split of the split-K decode attention (a multiple of 32). A row's splits depend only on its own position, so any fixed value is batch-invariant, but another value changes the combine order: re-gate. Read in models/inkling/model.h") \
  X(INK_ATTN, Correctness, Exact, Str, 0, "", -kBig, kBig, "Inkling 2 Mini prefill attention: unset = the NAX tiles on GPUs with neural accelerators; \"tile\" = the f32 simdgroup tiles (other bits). Read in models/inkling/model.h") \
  X(INK_QHL, Correctness, Exact, Flag, 1, "", 0, 1, "Inkling 2 Mini NAX prefill attention: 1 = q split into high + low bf16 halves (the f32 q's bits); 0 = rounds q to bf16 (the approximation, +5% prefill; not in any preset; max logit error 0.54 on the 8k check). Read in models/inkling/model.h") \
  X(INK_SPLIT_ONLY, Debug, None, Present, 0, "", 0, 1, "Inkling 2 Mini: every sequence on the split-K attention, also chunks of 16+ rows (testing; other bits than the tiled route). Read in models/inkling/model.h") \
  X(INK_HEAD_NAX, Correctness, Exact, Flag, 1, "", 0, 1, "Inkling 2 Mini: the head of row-class rows past INK_ROWK on the NAX bf16 GEMM with an f32 destination (kernels/model/inkling_head.metal), as those rows' linears are; 0 = the fixed-order ink_mv16 head at every row count. Same operands, f32 sums in another order: ink_test headcmp on the real checkpoint gives max |dlogit| 2.7e-5, max KL 1.8e-11 nats, 0 pick flips of 1,536 (M5 Pro, 24 rows). M5 Pro quick64 64 x 4k: 226 -> 250 tok/s. Read in models/inkling/model.h") \
  X(INK_TU, Correctness, Exact, Flag, 0, "0 in every preset (opt-in until its D10 passes in exact and fast)", 0, 1, "Inkling 2 Mini: the routed experts of every row-class step (decode rows, verify blocks, a prompt's last <= 8 rows) on the tensor units, sorted by expert (kernels/model/inkling_tu.metal: oMLX's gather_db tiles, plan pinned by INK_TU_BM), instead of the grouped GEMV ink_ggv. Exact weights (NVFP4 bf16(e2m1 x e4m3) with the global scale on the f32 tile sum; MXFP8 bf16(e4m3 x 2^e8m0)), f32 sums in another order: changes bits, including single-user decode (a verify row must compute what a decode row computes). Dense linears, attention and the head are unchanged. Read in models/inkling/model.h") \
  X(INK_TU_BM, Perf, None, Atoi, 64, "", 32, 128, "Inkling 2 Mini INK_TU: rows per expert tile (32, 64 or 128: one, two or four row simdgroups, which also share the weight-tile dequantization; the 16-row fragments without rows are skipped). Same bits at every value (a row's K order does not depend on the tile). Default 64: M5 Pro B=1 2k 32.3 ms a step vs 34.6 at 32. Deeper K steps (96) and a 4-step register prefetch were slower (study ink-tu-2026-11-28). Read in models/inkling/model.h") \
  X(INK_TU_PLAN, Perf, None, Flag, 1, "", 0, 1, "Inkling 2 Mini INK_TU: the pair sort and the tile list in one deterministic dispatch (ink_tu_plan); 0 = moe_sort + omg_tiles (two dispatches; row order inside an expert from atomics). Same bits either way (a row's output does not depend on its place in the tile). Read in models/inkling/model.h") \
  X(INK_DEC_NAX, Experiment, None, Flag, 0, "", 0, 1, "Inkling 2 Mini: row-class rows past INK_ROWK on the NAX tiled attention instead of split-K. Measured slower (M5 Pro 8k: +13-25% a step at 9-32 rows): kept for A/B only. Read in models/inkling/model.h") \
  X(INK_BENCH_ROWKS2, Tool, None, Str, 0, "", -kBig, kBig, "ink_test bench: a second pass over the B list with these route codes (INK_ROWK value + 100 for INK_DEC_NAX + 200 for INK_HEAD_NAX). Read in tools/ink_test.mm") \
  X(INK_GGV, Correctness, Exact, Atoi, 42, "", 0, 88, "Inkling 2 Mini routed experts on row-class steps: NSG * 10 + IT of the grouped expert GEMV (ink_ggv); 0 = MLX's per-pair gathered qmv (other bits). Read in models/inkling/model.h") \
  X(INK_GGV1, Perf, None, Atoi, 41, "", 11, 88, "Inkling 2 Mini: the grouped expert GEMV's config for a one-row step (same bits as INK_GGV's). Read in models/inkling/model.h") \
  X(INK_GGV_CV, Correctness, Exact, Atoi, 16, "", 8, 16, "Inkling 2 Mini grouped expert GEMV: values per lane chunk, 16 or 8 (8 = MLX's lane shape: other bits, no faster). Read in models/inkling/model.h") \
  X(INK_GGV_PM, Perf, None, Flag, 1, "", 0, 1, "Inkling 2 Mini grouped expert GEMV: instantiate for the step's most pairs per expert (1/2/4/8; same bits, fewer live registers); 0 forces 8. Read in models/inkling/model.h") \
  X(INK_GQMV, Perf, None, Atoi, 0, "", 0, 88, "Inkling 2 Mini: RPS * 10 + NSG of ink_gqmv (MLX's gathered qmv arithmetic with a compile-time K; bit-equal to it) where the MLX per-pair route runs; 0 = MLX's fp_gather_qmv. Read in models/inkling/model.h") \
  X(INK_MV_R16, Perf, None, Flag, 1, "1 in every preset", 0, 1, "Inkling 2 Mini bf16 / 8-bit row GEMV: 16 rows per threadgroup above 8 rows (one weight read for a 9-16-row step; the per-row expression is unchanged, so the same bits); 0 = 8 rows per threadgroup. Only steps of more than 8 row-class rows reach it (drafted steps with INK_SPEC_ROWS > 8, INK_ROWK above 8, or the f32-out head). Read in models/inkling/model.h") \
  X(INK_MVK, Perf, None, Atoi, 0, "", 0, 4, "Inkling 2 Mini bf16 row GEMV: outputs per simdgroup of the compile-time-K variant (1, 2, 4); 0 = the runtime-K kernel (no gain measured on the M6). Read in models/inkling/model.h") \
  X(INK_GMIX, Perf, None, Flag, 1, "", 0, 1, "Inkling 2 Mini loop-gate mix: rows per threadgroup by step size (same bits); 0 keeps the 16-row form. Read in models/inkling/model.h") \
  X(INK_FUSE, Perf, None, Flag, 1, "", 0, 1, "Inkling 2 Mini: fold the previous layer's post-MLP conv into the next layer's first row kernel; 0 runs it alone. Read in models/inkling/model.h") \
  X(INK_LEVELS, Perf, None, Flag, 1, "", 0, 1, "Inkling 2 Mini: one concurrent encoder per step with dependency levels; 0 = the serial encoder (same bits). Read in models/inkling/model.h") \
  X(INK_DSPARK, Correctness, DrafterOnly, Flag, 0, "", 0, 1, "ink_server: draft with the checkpoint's DSpark head (mtp.safetensors) and verify on the target (drafted == plain). Read in tools/ink_server.mm") \
  X(INK_DFLASH, Correctness, DrafterOnly, Str, 0, "", -kBig, kBig, "ink_server: draft with Inco AI's DFlash2 draft for Inkling (incoai/Inkling-2-Mini-DFlash2) from this directory instead of DSpark, in the same drafted rounds (depth controller, INK_SPEC_ROWS, INK_DSPARK_K), verified on the target (drafted == plain); implies drafting. Read in tools/ink_server.mm, models/inkling/dflash.h") \
  X(INK_DFLASH_BITS, Correctness, DrafterOnly, Atoi, 8, "8 since 0.5.2 (Mac mini M5 Pro, one user: +2.4% prose 2k, +3.0% code 2k, +3.5% code 16k over bf16, 3 interleaved pairs; acceptance unchanged)", 8, 16, "ink_server with INK_DFLASH: 8 (default) = 8-bit copies of the DFlash2 draft's linears (int8, a half scale per 64), read by steps of <= 16 rows (the drafter's blocks of 1-2 sequences and decode-step context updates); wider steps keep bf16. Drafts only; 16 = bf16 only. Read in models/inkling/dflash.h") \
  X(INK_DSPARK_K, Perf, None, Atoi, 7, "", 1, 7, "ink_server: the most drafts per round with INK_DSPARK. Read in tools/ink_server.mm") \
  X(INK_DVOCAB, Correctness, DrafterOnly, Atoi, 16384, "16384 in every preset since 28 Nov (M5 Pro drafted code 2k / 16k +11% / +8% exact, +8% / +9% fast; drafter pass 8.2 -> 4.0 ms; acceptance unchanged)", 0, 1 << 20, "ink_server with INK_DSPARK or INK_DFLASH: the drafter scores only the first N ids of models/inkling/dvocab.h's frequency ranking (+ the special tail), from compacted head / fold copies (Q4, IDEAS #9); 0 = the full 200,058-id vocabulary (16,450 ids at the default). Drafter-only: a target token outside the set is a rejected draft, outputs are unchanged. Read in models/inkling/dspark.h, models/inkling/dflash.h") \
  X(INK_SPEC_SAMPLED, Perf, None, Flag, 0, "", 0, 1, "ink_server with INK_DSPARK: sampled requests (temperature > 0, no logits processing) draft too; verification samples each row with the request's RNG and accepts a draft while it equals the sampled token, so a reply is byte-identical to the plain sampled reply with the same seed (P2, 28 Nov). 0 = greedy requests only. Read in tools/ink_server.mm") \
  X(INK_VERIFY_ROWK, Correctness, Exact, Flag, 1, "1 in every preset", 0, 1, "Inkling 2 Mini: a drafted step (verify rows present) of at most INK_ROWK row-class sequences runs on the fixed-order row kernels whatever its row count, as plain steps of that many decoders do (drafted == plain at any INK_SPEC_ROWS); 0 = route by rows (a verify step past INK_ROWK rows leaves the row kernels: other bits). Plain steps are unaffected. Read in models/inkling/model.h") \
  X(INK_SPEC_ROWS, Perf, None, Atoi, 8, "unset with INK_DSPARK (exact and fast alike): 64 on a >= 40 GiB Metal budget (M5 Pro / Max / Ultra), 16 below (M6 32 GB), capped at 8 x min(max_running, INK_SPEC_MAXB); 8 without DSpark", 1, 64, "ink_server: the step's verify-row budget (decoders + drafts) the scratch and tapes are sized for with INK_DSPARK. A drafted step of at most INK_ROWK sequences stays on the row kernels at any row count (INK_VERIFY_ROWK), so drafted == plain. M5 Pro quick64 8 x 4k drafted 92.7 -> 101.9 (exact) / 108.3 (fast). Read in tools/ink_server.mm") \
  X(INK_SPEC_JOINT, Perf, None, Flag, 1, "", 0, 1, "ink_server: one draft-depth decision per step for all decoding requests, priced by the measured step time (IDEAS #50); 0 = the per-request controller. Read in tools/ink_server.mm") \
  X(INK_SPEC_MAXB, Perf, None, Atoi, 8, "8 with INK_SPEC_JOINT, 2 without", 0, 1024, "ink_server: no drafts while more than this many requests decode. Read in tools/ink_server.mm") \
  X(INK_SPEC_MIXED, Perf, None, Flag, 0, "", 0, 1, "ink_server: let drafts ride in steps that carry a prefill chunk. Read in tools/ink_server.mm") \
  X(INK_SPEC_PRIOR, Perf, None, Flag, 1, "", 0, 1, "ink_server: a new request starts from the server-wide acceptance rate and probe interval; 0 = from 0.5 and 8. Read in tools/ink_server.mm") \
  X(INK_SPEC_GPROBE, Perf, None, Flag, 1, "", 0, 1, "ink_server: one draft-probe cadence per server; 0 = per request. Read in tools/ink_server.mm") \
  X(INK_TRACE, Debug, None, Flag, 0, "", 0, 1, "ink_server: one stderr line per step (rows by kind, step and drafter ms) and per request event. Read in tools/ink_server.mm") \
  X(INK_TRACE_EXP, Debug, None, Flag, 0, "", 0, 1, "ink_server, with INK_TRACE: each step line carries ex=U/M, the distinct (layer application, expert) pairs the step's rows selected of the M it could select (one small copy per application). M6 12 x 4k: step ms = 75.7 + 42.2 per 1,000 pairs, r = 0.93. Read in tools/ink_server.mm") \
  X(INK_MEMLOG, Debug, None, Int, 0, "", 0, kBig, "ink_server: every N steps one stderr line with Metal's allocated size and the process footprint (IDEAS #98); 0 = off. Read in tools/ink_server.mm") \
  X(INK_LOOP_POOL, Debug, None, Flag, 1, "", 0, 1, "ink_server: one autorelease pool per loop iteration (IDEAS #98); 0 = main's single pool, as before 23 Nov. Allocated size and footprint are flat either way on the M6 (12 x 4k, 1,536 steps). Read in tools/ink_server.mm") \
  X(INK_MAX_TOKENS, Tool, None, Atoi, 1024, "", 16, 65536, "ink_test: rows per step the model is built for (the prefill chunk of bench). Read in tools/ink_test.mm") \
  X(INK_MAX_CTX, Tool, None, Atoi, 8704, "", 256, 1048576, "ink_test: tokens per slot (logits / gen / repeat / batch). Read in tools/ink_test.mm") \
  X(INK_BENCH_PF, Tool, None, Atoi, 1, "", 1, 64, "ink_test bench: sequences prefilled together per step. Read in tools/ink_test.mm") \
  X(MTP_TABLE_NEG, Tool, None, Atoi, 0, "", 0, 1, "mtp_table_test negative control: 1 judges draft coverage against the slot's previous table (the Spark ordering); the test must then fail. Read in tools/mtp_table_test.cc") \
  X(INK_BENCH_REFILL, Tool, None, Flag, 0, "", 0, 1, "ink_test bench: re-prefill every slot for each B (default: slots are kept across the B list). Read in tools/ink_test.mm") \
  X(INK_BENCH_ROWKS, Tool, None, Str, 0, "", -kBig, kBig, "ink_test bench: a comma list of INK_ROWK values, one decode loop each on the same slots. Read in tools/ink_test.mm") \
  X(INK_BENCH_DSPARK, Tool, None, Present, 0, "", 0, 1, "ink_test bench: attach the DSpark drafter (the context update's prefill cost). Read in tools/ink_test.mm") \
  X(INK_PROF_DECODE, Tool, None, Present, 0, "", 0, 1, "ink_test bench with PROF_KERNELS=1: profile the decode steps only, one table per B. Read in tools/ink_test.mm") \
  X(INK_SPEC_PRINT, Tool, None, Present, 0, "", 0, 1, "ink_test spec: print the generated ids. Read in tools/ink_test.mm") \
  X(QSA_DENSE, Correctness, Approx, Atoi, 0, "", 0, 1, "Flash-Next: every row attends densely (deviation from the model's rule; A/B and timing)") \
  X(FN_ALLOW_LONG, Correctness, Approx, Flag, 0, "", 0, 1, "Flash-Next: allow contexts past the trained length") \
  X(NAX_GPU, Correctness, Exact, Flag, 1, "the GPU's Apple10 family (neural accelerators)", 0, 1, "force the NAX (M5+) or no-NAX code paths") \
  X(NAX_ON_NONAX, Debug, None, Flag, 0, "", 0, 1, "allow MLX-NAX kernels on a GPU without neural accelerators (wrong results; experiments only)") \
  X(MOE_DEDUP, Correctness, Exact, Atoi, 1, "", 0, 1, "MoE: deduplicate repeated expert rows") \
  X(PREFIX_ANY, Correctness, Exact, Flag, 1, "", 0, 1, "stateless models resume at any trie node") \
  X(CLAMP_MAX_TOKENS, Correctness, Exact, Flag, 1, "", 0, 1, "clamp a request's max_tokens to the context limit") \
  X(SPEC_SAMPLE, Correctness, Exact, Flag, 1, "", 0, 1, "speculative sampling for sampled requests (exact up to top-k candidates)") \
  X(SPEC_TOPK, Correctness, Exact, Atoi, 64, "", 16, 64, "speculative sampling candidates per row: 64, or 16 (16 also when the vocabulary is too wide)") \
  X(VISION, Correctness, Exact, Flag, 0, "", 0, 1, "the server will take image requests (reserves VISION_MARGIN_GIB)") \
  X(DRAFT, Correctness, DrafterOnly, Str, 0, "", -kBig, kBig, "DFlash2 drafter checkpoint directory, or \"mtp\" for the model's MTP head") \
  X(MTP, Correctness, DrafterOnly, Flag, 0, "", 0, 1, "Flash-Next: load the checkpoint's MTP head as the drafter") \
  X(MTP_FOLD, Correctness, DrafterOnly, Flag, 1, "", 0, 1, "MTP: fold the head's norms into its weights") \
  X(RING8, Correctness, DrafterOnly, Flag, 1, "", 0, 1, "8-bit drafter context rings") \
  X(DRAFT_BITS, Correctness, DrafterOnly, Atoi, 4, "", 4, 8, "drafter linears' bits (4 or 8)") \
  X(DRAFT_VOCAB, Correctness, DrafterOnly, Atoi, 0, "98304 for the 248320-token Qwen vocabulary (22 Nov), else 0", 0, 1 << 20, "drafter head restricted to the first N vocabulary rows (0 off)") \
  X(COPY_DRAFT, Correctness, DrafterOnly, Atoi, 1, "", 0, 1, "context-copy drafts") \
  X(COPY_DF, Correctness, DrafterOnly, Atoi, 16, "16 (gap-spec, 12 Dec 2026: Qwen4-35B-A3B + DFlash2 spec_test, 8 prompts, simulated 4.15 -> 4.52 tokens per 8-row cycle)", 0, 64, "DFlash2: verify a context-copy chain (n-gram COPY_NG) in place of the drafter's chain, in the same rows, when the sequence's last COPY_DF tokens also occurred earlier and the copy fills the block and copy cycles at that match length have committed more than the drafter's recent chains (CopyPolicy) (greedy sequences; 0 = off), and while copy cycles at that match length have committed more than the drafter's chains (CopyPolicy). Drafter-only: the target verifies either chain, outputs are drafted == plain as for any draft") \
  X(DS_A8, Correctness, Approx, Atoi, 0, "", 0, 1 << 20, "OPT-IN, DeepSeek V4.1: int8-activation expert GEMMs from this many rows (0 off; measured at 256). Cost: KL level with exact on the 7-position P0 set (9.3e-4 vs 9.9e-4 mean, one prompt); gain: served prefill +11-13% (with DS_A8D)") \
  X(DS_A8D, Correctness, Approx, Atoi, 0, "", 0, 1 << 20, "OPT-IN, DeepSeek V4.1: int8 activations for the down projection too, from this many rows (measured at 256 with DS_A8)") \
  X(DS_CED, Correctness, Approx, Atoi, 0, "", 0, 1 << 20, "DeepSeek V4.1: compressed-cache prefill (CED; never cacheable). A separate named option: not in `fast`") \
  X(DS_REPLAY, Correctness, Approx, Atoi, 0, "1 in `fast`; 0 in `exact`", 0, 1 << 16, "DeepSeek V4.1: decoder SWA bounded replay (arXiv 2609.19969 sec. 3.2.2; Pico CED), in `fast`: with DS_CONE, a prompt end that adds >= N rows (1 = the window, 128) runs the decoder half (layers 20..39) on its last N rows only, each decoder layer's window cut at the replay start; shorter turns continue exactly; snapshots keep the 128-row tail so a resumed turn replays as a cold run. Not exact (layers 21..39 window KV approximate; the model was post-trained with it). Cost: KL over 256 teacher-forced positions after the prompt below the exact-class fp32-vs-HL attention envelope (32k 8.0e-4 vs 2.2e-3, 64k 1.4e-3 vs 2.9e-3, code16k 7.1e-4 vs 4.7e-3), greedy prose 16k 64/64 identical (results/ds-replay-2026-11-28 kl1). Gain: served prefill, same study") \
  X(DS_ATTN_NAX, Correctness, Approx, Atoi, 0, "", 0, 1 << 20, "OPT-IN since 21 Nov (was 16): DeepSeek V4.1 NAX sparse attention (fp16 P) from this many rows (0 off). Cost not measured (PLAN §4 #15)") \
  X(DS_ATTN_PLO, Correctness, Exact, Flag, 0, "", 0, 1, "DeepSeek V4.1: hi/lo split of P in the NAX attention (closer to fp32)") \
  X(DS_LMQA, Correctness, Exact, Atoi, 16, "", 0, 129, "DeepSeek V4.1: sequences with at most this many rows in a step attend through ops::LatentMqaDecode (split-K fp32, deterministic; window read in place); 0 = ds_attn3") \
  X(DS_MHC_WIDE, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek V4.1 (default since 22 Nov, s9 gate): ds_mhc_pre with 1024 threads (collapse + norm 4x wider; the norm's fp32 sum in a new fixed order). M5 Ultra: 22 us a call at 256 threads, 13 of them the collapse + norm") \
  X(DS_MHC_FUSED, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek V4.1: hyper-connection boundary in two launches (mixes split over the streams, collapse + norm fused) and combine + expand fused; 0 = ds_hc_mix / collapse / norm") \
  X(DS_MID_DEC, Correctness, Exact, Atoi, 8, "", 0, 8, "DeepSeek V4.1: DS_ROWS above 8 applies only to decode-shaped steps, in which every sequence has at most this many rows; a prompt chunk of 9..32 rows keeps the prefill kernels and its bits. 0 = by the step's total rows") \
  X(DS_ROWS, Correctness, Exact, Atoi, 32, "", 0, 32, "DeepSeek V4.1 (default 32 since 23 Nov, rw1 / rw2 / rw4 and the g35 gate; it was 8): steps of at most this many rows (<= 32; above 8 only decode-shaped steps, DS_MID_DEC; the 8-row instances tile the rows, same per-row bits) run the decode row kernels for MXFP8 / bf16 projections, wo_a, router and head (32 B a lane, weights read once for all rows, fixed fp32 order); 0 = MLX qmv / ds_gemv") \
  X(DS_QAT, Correctness, ActQAT, Flag, 0, "", 0, 1, "DeepSeek V4.1: opt-in QAT activation rounding (FP8 linear / expert inputs, FP8 window key, FP4 compressed KV and indexer q/k); costs ~1.3 ms/step at B=1 16k and is further from both references than bf16 activations over 2,047 positions (KL 6.1e-3 vs 4.8e-3 to fakequant-on). exact = bf16 activations (user, 21 Nov 22:15)") \
  X(DS_INDEX_DEC, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek V4.1: indexer scores of decode rows (< DS_INDEX_GEMM_ROWS) through ds_index_dec (fp32, fixed order); 0 = ds_index_score") \
  X(DS_CONE, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek V4.1: exact prefill cone (the decoder half of a prompt chunk on its last window + 19 x 127 rows only). Default since 21 Nov 23:00: last-position logits bit-identical to every row at 4k / 8k / 16k / 64k, ds_attn3 and HL (c6b, c7, pfE vs pfF); prefill 16k 1,041 -> 1,785 tok/s; 0 = every row") \
  X(DS_CONE_SHRINK, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek V4.1 (dsopt, 19 Dec; default since 0.8.1): with DS_CONE, the decoder half of a prompt-end chunk drops each item's first window - 1 rows before every layer after the midpoint (layer l keeps window + (layers - 1 - l) x (window - 1) rows; no drops after the first DSpark tap layer, so the taps share one row set). The dropped rows are outside every later exact row's window: the last row's logits, the decoder rings' last window rows and the taps' last 128 rows are the same computation on the same rows. Not on image steps or with DS_REPLAY / CED / host top-k. 0 = every decoder layer on the whole cone") \
  X(DS_DSPARK, Correctness, DrafterOnly, Atoi, 0, "", 0, 8, "DeepSeek V4.1 server: DSpark drafts (the checkpoint's mtp.0-2) for a greedy request decoding alone, verifying up to this many a round (0 off); output identical") \
  X(DS_MID_SNAP, Correctness, Exact, Flag, 0, "", 0, 1, "DeepSeek V4.1 server (packimg, 17 Dec): 1 = a prompt with images also cuts its prefill and keeps a snapshot at the start of its last user turn, so other questions on the same pack resume there (opt-in in 0.8.0: the cut changes an image prompt's bits and has no many-position KL gate yet); 0 (default) = prompt-end snapshots only") \
  X(DS_LIVE_MIN, Perf, None, Atoi, 256, "", 1, 1 << 20, "DeepSeek V4.1 server, DS_LIVE_REUSE: a live resume only when it saves at least this many tokens over the prompt-end snapshot (a short reply re-prefills with the new turn in one packable chunk; a resume would leave an unpackable small one)") \
  X(DS_LIVE_REUSE, Correctness, Exact, Atoi, 64, "", 0, 4096, "DeepSeek V4.1 server (ds-mac, 15 Dec; a count since copy drafts: only while at most this many requests are admitted, because with many agents the short resumed chunks cannot be packed): prefix reuse also from a cached sequence's live state (prompt + the reply it decoded) when that is a prefix of the new prompt, so an agent's next turn does not re-prefill the reply it re-sends; the reply's rows are its decode rows (other bits than re-prefilling them, both exact). 0 = prompt-end snapshots only") \
  X(DS_DSPARK_SEQS, Correctness, DrafterOnly, Atoi, 1, "", 1, 32, "DeepSeek V4.1 server with DS_DSPARK (ds-mac, 15 Dec): drafted rounds also when 2..this many greedy requests decode together and none prefills or waits: each drafts its own block and one verify step takes every request's anchor + drafts (all_rows items, decode-shaped, <= DS_ROWS rows in total, so every row keeps the row kernels' batch-invariant bits: output identical). 1 = drafts only for a request decoding alone (the old rule)") \
  X(DS_COPY_DRAFT, Correctness, DrafterOnly, Atoi, 0, "", 0, 15, "DeepSeek V4.1 server (ds-mac, 15 Dec): context-copy drafts beside DSpark: up to this many tokens that followed the longest recent earlier match (>= DS_COPY_MIN tokens) of the request's last tokens; a round takes them instead of DSpark's when there are more; verified the same way, so output identical. 0 off") \
  X(DS_VERIFY_ROWS, Correctness, Exact, Atoi, 8, "", 1, 16, "DeepSeek V4.1 (ds-mac, 15 Dec): a verify item (DSpark / copy drafts, all_rows) of up to this many rows counts as decode-shaped, so its rows take the row kernels as decode rows do (prompt chunks keep DS_MID_DEC). Above 8 only with deeper copy drafts; bits per row must equal plain decode (served --ref)") \
  X(DS_COPY_POLICY, Perf, DrafterOnly, Atoi, 0, "", 0, 1, "DeepSeek V4.1 server, copy drafts: 1 = take them when their expected accepted tokens (from the request's copy acceptance EMA) beat DSpark's at its depth; 0 = when there are more of them") \
  X(DS_COPY_DSPARK_P, Perf, DrafterOnly, Atof, 0, "0.65", 0, 1, "DeepSeek V4.1 server, DS_COPY_POLICY 1: DSpark's acceptance per draft assumed in the comparison") \
  X(DS_COPY_P0, Perf, DrafterOnly, Atof, 0, "0.7", 0, 1, "DeepSeek V4.1 server, DS_COPY_POLICY 1: a request's starting copy acceptance per token (its first copy rounds are capped at the depth where p^d >= 0.3)") \
  X(DS_COPY_HYBRID, Correctness, DrafterOnly, Atoi, 0, "", 0, 2, "2 (dsopt, 19 Dec): only while the request's copy acceptance EMA is >= 0.5, capped at copy_cap's depth, the tails feeding the EMA; DeepSeek V4.1 server, alone rounds (ds-mac): after DSpark's drafts, the copy continuation of the text plus those drafts (up to DS_VERIFY_ROWS rows in all); verified the same way, so output identical") \
  X(DS_SPEC_SAMPLE, Correctness, DrafterOnly, Flag, 1, "", 0, 1, "DeepSeek V4.1 server (ds-mac): sampled requests (temperature > 0, no logits processing or logprobs) take DSpark / copy rounds with speculative sampling: a draft is accepted with probability p(d) under the plain sampler's distribution, a rejection draws from p without d; lossless in distribution, greedy unchanged") \
  X(DS_COPY_MIN, Correctness, DrafterOnly, Atoi, 3, "", 1, 64, "DeepSeek V4.1 server: the shortest match (tokens) DS_COPY_DRAFT copies from") \
  X(DS_DSPARK_BATCH, Perf, DrafterOnly, Flag, 1, "", 0, 1, "DeepSeek V4.1 server, drafted rounds of 2+ requests (ds-mac, 15 Dec): every request's drafter pass in one command buffer, and the keeps + drafter ingests in another (one wait each instead of one per request); the same kernels and inputs, so the same drafts and output. 0 = one buffer per request") \
  X(DS_DSPARK_MULTI_K, Correctness, DrafterOnly, Atoi, 3, "", 1, 8, "DeepSeek V4.1 server: drafts each request verifies in a drafted round of 2+ requests (DS_DSPARK_SEQS; fixed depth, capped so the step stays within DS_ROWS rows)") \
  X(DS_DSPARK_HEAD16, Correctness, DrafterOnly, Flag, 0, "", 0, 1, "DeepSeek V4.1 DSpark: the drafter's head (5 rows x 129,280) as a bf16 GEMM rather than the fp32 row kernels (drafts only; output unchanged)") \
  X(DS_DSPARK_TOP64, Correctness, DrafterOnly, Flag, 0, "", 0, 1, "DeepSeek V4.1 DSpark: the Markov bias on the head's top-64 candidates only (TF 1.3.2's form; drafts only, output unchanged). Off since 22 Nov: the checkpoint's rule biases the whole vocabulary (dr1: prose 0.63 -> 1.05 drafts accepted a round at K=5, code 2.54 -> 2.71)") \
  X(DS_DSPARK_XQMV, Perf, DrafterOnly, Flag, 1, "", 0, 1, "DeepSeek V4.1 DSpark (default since 22 Nov, with HEAD8 in dx1): the drafter's routed experts through ds_xplan + ds_xqmv (each picked expert read once for the block's rows) rather than one gather GEMV per (row, pick); drafts only, output unchanged") \
  X(DS_DSPARK_HEAD8, Perf, DrafterOnly, Flag, 1, "", 0, 1, "DeepSeek V4.1 DSpark (default since 22 Nov; dx1: drafter 4.1 -> 3.5 ms, acceptance unchanged, prose 2k/16k +5/+6%): the drafter's head from an MXFP8 copy of the target head's first DS_DSPARK_VOCAB rows, made at load (half the bytes of bf16; drafts only, output unchanged)") \
  X(DS_DSPARK_MKFUSE, Perf, DrafterOnly, Flag, 1, "", 0, 1, "DeepSeek (default since 22 Nov, dp2 part b: with the other, the XQMV drafter 3.47 -> 3.38 ms a pass, code 16k fixed K=3 69.5 -> 70.3 tok/s, the same drafts and accepted histogram, tokens == plain) V4.1 DSpark: the Markov chain in W + 1 dispatches instead of 2W (each row's ds_markov_part threadgroups finish the previous row's argmax themselves, the same total order as ds_argmax_fin, so the same drafts). Opt-in until timed") \
  X(DS_DSPARK_DUMP, Ops, None, Str, 0, "", -kBig, kBig, "DeepSeek V4.1 DSpark: write every ingest's taps and every draft's candidates, logits and head rows to this file (offline reference check, tools/ds_dspark_ref.py; no effect on output)") \
  X(DS_DSPARK_AUTO, Correctness, DrafterOnly, Atoi, 3, "", 0, 3, "DeepSeek V4.1 DSpark (3 is the default since 24 Nov, ds1 served on tf133 prompts, 2 reps x 2 servers, 32 / 32 ref MATCH, against mode 2 KMAX 3: code 2k / 16k +3.0% / +6.5%, prose +0.8% / +0.6%): 3 = mode 2 with unmeasured depths priced from a prior round-time shape, start at 4, probes only within 2% (DsDepth). 2 was the default from 22 Nov 08:20, dp3 served: within 0.4% / 1.6% of the best fixed depth on code / prose, where mode 1 at K<=5 trails by 3.9% / 2.1%): 2 = dp2's policy (round times only measured at each depth, never a line; neighbour probes; acceptance per request; see DsDepth); 1 = cost-priced depth (TF's idea, our estimator): each round verifies the k <= K drafts that maximise expected tokens / expected round time, from per-position acceptance rates and measured verify times kept online; 0 = always K") \
  X(DS_DSPARK_AUTO_KMAX, Perf, DrafterOnly, Atoi, 4, "", 0, 8, "DeepSeek V4.1 DSpark: the deepest depth DS_DSPARK_AUTO=2 / 3 tries (4 since 24 Nov with mode 3, dm1: KMAX 5 buys nothing on code or prose; mode 2 was best at 3 in dp3; 0 = no cap)") \
  X(DS_ATTN_HL, Correctness, Exact, Atoi, 16, "", 0, 1 << 20, "DeepSeek V4.1: tensor-unit prefill attention with P as bf16 hi + lo (P25 HiLo, fp32-class: tools/ds_attn_test) from this many rows (0 = ds_attn3)") \
  X(DS_ROUTER_RANK, Correctness, Exact, Flag, 0, "", 0, 1, "DeepSeek V4.1: expert routing in rank form (ds_router_rank: the same picks, ranks counted in parallel). Off since 22 Nov: 58.8 us a call vs ds_router_topk 23.5 (s8 / s3b PROF_KERNELS, B=1 16k)") \
  X(DS_ROWS_U, Perf, None, Atoi, 0, "", 0, 4, "DeepSeek V4.1: ds_rows calls issue this many groups' weight loads ahead of their arithmetic (ds_rowsu, 2 or 4; other values: ds_rows); same bits") \
  X(DS_GQMV, Perf, None, Atoi, 0, "", 0, 99, "DeepSeek V4.1: routed-expert gather GEMVs (mxfp4, K 5120 / 2304) through ds_gqmv: MLX's fp_gather_qmv[_fast] arithmetic with every load of a lane issued first (expected bit-equal; tools/ds_gqmv_test). Value = RPS*10 + NSG (rows a simdgroup, simdgroups a threadgroup), 1 = 42; 0 = MLX") \
  X(DS_ROWS_R1, Perf, None, Atoi, 1, "", 1, 8, "DeepSeek V4.1: one-row ds_rows calls run the instance compiled for this many rows (1, 2, 4 or 8; the extra rows are skipped); same bits") \
  X(DS_DSPARK_MMA, Perf, DrafterOnly, Atoi, 1, "", 0, 2, "DeepSeek V4.1 DSpark (default 1 since 22 Nov, L4b; 1: activations staged as half in threadgroup memory; 2: ds_fq8 writes a half copy that ds_mm8h reads directly): the drafter's dense linears (wq_a, wq_b, wo_a, wo_b, shared experts, router, MXFP8 head) on matmul2d row tiles (kernels/model/dsv41_mma.metal ds_mm8t / ds_mm16t: fp8 x half and bf16 x bf16, fp32 accumulation), its weights repacked tile-major at load (drafter-only copies; wkv stays, ingest reads it). Drafts only, output unchanged") \
  X(DS_MMA_KSG, Perf, None, Atoi, 8, "", 1, 8, "DeepSeek V4.1 matmul2d row tiles: simdgroups a threadgroup splitting K (1, 2, 4 or 8)") \
  X(DS_WOA8, Perf, None, Flag, 1, "", 0, 1, "DeepSeek V4.1 (default since 22 Nov, L4b; wo1 / sv15: bytes identical, plain 16k B=1 21.92 -> 20.79 ms): attn.wo_a, stored bf16 by oQ4e but exactly the release checkpoint's E4M3 x E8M0 32x32 values, re-encoded at load as MXFP8 (round-trip checked per value, any miss keeps bf16) for the decode / verify row kernels (weight type m8b: the same fp32 weights and fma order as bf16, half the bytes); the bf16 tensor stays for >= 16-row GEMMs") \
  X(DS_EARLY, Perf, DrafterOnly, Flag, 1, "", 0, 1, "DeepSeek V4.1 DSpark (default since 22 Nov, L4b; el1 / sv16: +3-6% drafted): drafts behind the verify (TF #3404): a verify commits its head and picks without waiting, and the next command buffer, encoded while it runs, holds ds_early_accept, the drafter ingest of the k + 1 verify rows and the next round's pass; the host checks the GPU's count and bonus and drafts in series on any miss. Drafts only, output unchanged") \
  X(DS_ROWS_MC, Perf, None, Atoi, 2, "", 0, 4, "DeepSeek V4.1 (default 2 since 22 Nov, ab1 gate): multi-row (2..8) row-kernel calls compute this many columns a lane group (ds_rowsc, 2 or 4; other values: ds_rows); same bits as a one-row call") \
  X(DS_ROWS_T, Perf, Exact, Atoi, 7, "", 0, 7, "DeepSeek V4.1 (default 7 since 23 Nov, rt1: DSpark K4 code 2k 78 -> 86.5 tok/s, K5 76.6 -> 86.7; 0 of 29,381 tile calls differ under DS_ROWS_TCHK): multi-row row-kernel calls of DS_ROWS_T_MIN or more rows on 8x8 simdgroup_float8x8 tiles (kernels/model/dsv41_rowst.metal ds_rowst), the one-row kernels' bits; a mask of weight types: 1 MXFP8, 2 bf16, 4 WOA8 MXFP8 codes of bf16; 0 off (ds_rowsc)") \
  X(DS_ROWS_T_MIN, Perf, Exact, Atoi, 4, "", 2, 64, "DeepSeek V4.1 DS_ROWS_T: the fewest rows a call takes the tiles (default 4: the Ultra unit test has them behind ds_rowsc at 2-3 rows, ahead from 4; rt1 K3 = 4 rows +5.8% in situ)") \
  X(DS_ROWS_TCHK, Debug, None, Flag, 0, "", 0, 1, "DeepSeek V4.1 DS_ROWS_T diagnostic: every tile call also runs the reference row kernel into a scratch and counts differing bytes on the GPU (ds_gen prints the table per shape); slow") \
  X(DS_ROWS_MCB, Perf, Exact, Atoi, 0, "", 0, 4, "DeepSeek V4.1 multi-row row kernels: columns a lane group for bf16 weights (2 or 4; 0 = DS_ROWS_MC). ds_rowsc_test (a Mac mini M5 Pro, 22 Nov): bf16 at 4 columns, head 129,280 x 5120 at 5 rows 6.7 -> 4.6 ms (x1.49 -> x1.04 of one row), mx8 at 4 is slower than at 2; every variant equals one-row calls bit for bit. Opt-in until timed") \
  X(DS_ROWS_NC, Perf, None, Atoi, 0, "", 0, 4, "DeepSeek V4.1: one-row row-kernel calls compute this many columns a lane group (2 or 4; other values: ds_rows); same bits") \
  X(DS_GPU_TOPK, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek V4.1: indexer top-k and candidate blocks on the GPU (the host's sets bit for bit, no mid-step flush); 0 = host partial_sort") \
  X(FN_ATTN_P16, Correctness, Approx, Flag, 0, "", 0, 1, "Flash-Next attn_fn (decode / verify rows, QSA tiles): bf16 P instead of the hi/lo split (PPrec HiLo, the exact default since 22 Nov); on in `legacy`") \
  X(FN_ROUTER_BF16, Correctness, Approx, Flag, 0, "", 0, 1, "Flash-Next prefill (>= FN_ROUTER_GEMM rows): bf16 router logits (the bf16 GEMM) instead of fp32 (split-K GEMM, fp32 out, as decode); on in `legacy`") \
  \
  /* ---- ops / deployment ---- */ \
  X(INFERD_HOME, Ops, None, Str, 0, "", -kBig, kBig, "install directory: build/core.metallib is read from here (default .)") \
  X(INFERD_NOCACHE, Ops, None, Flag, 1, "", 0, 1, "read the checkpoint past the file cache (aligned reads); 0 caches (warns when > 25% of RAM or > 50% of free memory)") \
  X(INFERD_PRESET, Ops, None, Str, 0, "", -kBig, kBig, "quality preset: exact (the default), fast (exact + KV8 + ATTN_IQ; Inkling INK_W8=2; DeepSeek DS_REPLAY=1; Qwen4-35B-A3B QA8_W8=1), ane (exact + the 32-unit Neural Engine FFN split in prefill, an approximation) or legacy (the pre-21-Nov defaults, comparisons only)") \
  X(INFERD_MAX_LINE_MIB, Ops, None, Int, 0, "a max_ctx prompt as image rows when there is a tower, 64..4096", 1, 1 << 16, "largest request line (MiB)") \
  X(INFERD_INBOX_MIB, Ops, None, Int, 0, "max(512, INFERD_MAX_LINE_MIB's default, running sequences x max_ctx x 128 B)", 1, 1 << 16, "bytes queued from one client (MiB): parsed requests, 128 B a token") \
  X(INFERD_OUT_MIB, Ops, None, Int, 64, "", 1, 1 << 16, "bytes queued to one client before it is dropped (MiB)") \
  X(INFERD_OUT_STALL_S, Ops, None, Num, 30, "", 0.1, 86400, "seconds a client may stall reading before it is dropped") \
  X(KV_FIT, Ops, None, Flag, 0, "", 0, 1, "an explicit kv_gib over the GPU budget is lowered to fit (default: warn)") \
  X(ELASTIC_KV, Ops, None, Flag, 0, "", 0, 1, "elastic KV pool (issue #24): a fixed virtual block space with physical extents mapped as the pool grows and shrinks inside a KV budget shared with other engines on this Mac (KV_LEDGER); kv_gib becomes the minimum. Needs Metal placement sparse buffers (macOS 26.4+)") \
  X(KV_MIN_GIB, Ops, None, Num, 0, "the kv_gib argument", 0, 1 << 20, "elastic KV: GiB this engine always keeps") \
  X(KV_MAX_GIB, Ops, None, Num, 0, "the shared budget, else the GPU budget less this engine's fixed memory and the headroom", 0, 1 << 20, "elastic KV: the virtual block space and the largest lease (GiB)") \
  X(KV_SHARED_GIB, Ops, None, Num, 0, "the GPU budget less the headroom and every engine's fixed memory", 0, 1 << 20, "elastic KV: the KV budget the engines on this Mac share (GiB; the last engine started with it sets it)") \
  X(KV_LEDGER, Ops, None, Str, 0, "~/.inferd/kv-budget.json", -kBig, kBig, "elastic KV: the shared ledger file (flock on <file>.lock)") \
  X(ELASTIC_EXTENT, Perf, None, Int, 512, "", 4, 1 << 20, "elastic KV: blocks per extent, the unit of commit (512 = 16,384 tokens)") \
  X(ELASTIC_PAGE_KB, Perf, None, Int, 64, "", 16, 256, "elastic KV: sparse page size of the KV data buffers (16, 64 or 256 KiB; scales use min(this, 64))") \
  X(ELASTIC_TICK_MS, Perf, None, Num, 100, "", 1, 1e6, "elastic KV: how often an engine publishes its holdings and answers others' wants") \
  X(ELASTIC_GROW_MS, Perf, None, Num, 100, "", 0, 1e6, "elastic KV: after a refused grow, the ledger is not asked again for this long") \
  X(ELASTIC_SHRINK_PER_STEP, Perf, None, Int, 4, "", 1, 1 << 20, "elastic KV: extents given back per tick (bounds the pause)") \
  X(ELASTIC_COLD_S, Ops, None, Num, 30, "", 0, 1e9, "elastic KV: an extent untouched this long may be reclaimed for another engine (its cache-only chains evicted, to the SSD tier when on)") \
  X(ELASTIC_START_WAIT_S, Ops, None, Num, 60, "", 0, 1e6, "elastic KV: how long a start waits for other engines to give back its minimum") \
  X(KV_MARGIN_GIB, Ops, None, Num, 0, "1.5 GiB, or 12% of budgets above 64 GiB", 0, 1 << 20, "GPU budget headroom left by auto KV sizing") \
  X(ANE_MARGIN_GIB, Ops, None, Num, 0.5, "", 0, 1 << 20, "GPU budget headroom for the ANE split's surfaces") \
  X(DRAFT_AUTO_AGENTS, Ops, None, Atoi, 0, "", 0, 1 << 16, "run.sh, Qwen4-35B-A3B on the Mac, opt-in: with no --draft / DRAFT / MTP set and DRAFT_AUTO_AGENTS < --agents <= DRAFT_AUTO_MAX_AGENTS, start with RadixArk's DFlash2 drafter (q4-dflash, blocks of 8) instead of the MTP head when it is on disk at its pinned revision and KV still holds the agents' contexts (0, the default = off: the MTP head as in 0.7.0; e.g. 4)") \
  X(DRAFT_AUTO_MAX_AGENTS, Ops, None, Atoi, 128, "", 0, 1 << 16, "run.sh, Qwen4-35B-A3B on the Mac: the upper end of DRAFT_AUTO_AGENTS' band; above this many --agents the start keeps the MTP head (which does not draft above 4 decoders), since DFlash2 costs more than it saves there (0 = no bound)") \
  X(DRAFT_CHOICE, Ops, None, Str, 0, "", -kBig, kBig, "run.sh, Qwen4-35B-A3B on the Mac: which drafter a start uses when neither --draft nor DRAFT / MTP is given: auto (the default) = the per-machine table (run.sh q4_draft_table, docs/RUN.md: the fastest drafter measured for this chip class and --agents band, falling back when a drafter is not on disk or the memory guard refuses it), or mtp (the checkpoint's head), q4-dflash (RadixArk's DFlash2), q4-dflash-inco (Inco AI's DFlash2), none. Settable in the config file (INFERD_CONFIG)") \
  X(DRAFT_REASON, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh: set by a Qwen4-35B-A3B start to say which drafter it chose and why (the same text as its `run.sh: drafter:` line); informational, read by nothing") \
  X(VISION_MARGIN_GIB, Ops, None, Num, 0, "1 GiB with VISION=1 on budgets up to 64 GiB, else 0", 0, 1 << 20, "GPU budget headroom for the front end's vision tower") \
  X(PF8_KV_FRAC, Ops, None, Num, 1, "", 0, 64, "PF8 auto: KV room (x max_running x max_ctx) the copies must leave") \
  X(DS_STEP, Ops, None, Int, 0, "2048", 0, 1 << 16, "run.sh, DeepSeek V4.1 (dsopt, 19 Dec): ds_server's step_tokens, the rows one prompt chunk (or one packed prefill step) holds; 0 = run.sh's default. A request's last-position logits are the same bits at chunks of 2048 and 8192 (dso-prof-1, 32k)") \
  X(PREFILL_STEP, Ops, None, Int, 0, "8192 for Flash-Next, else 0", 0, 1 << 20, "rows a step may hold while nothing decodes") \
  X(MOE_OGQ8, Perf, None, Int, 1, "", 0, 1, "Qwen MoE: 8-bit routed experts on the sorted gathered qmm (omg_gqmm _b8; MOE_OGQ) instead of the MLX gathered qmm. Default: on for Qwen4 (logits md5 identical; 64 x 16k +5.7%), off for other MoE models unless set to 1. 0 = the MLX kernel") \
  X(PLE_CONV_PF, Perf, None, Int, 16, "", 0, 1 << 20, "Qwen4 PLE conv for steps of >= this many rows on ple_conv_pf (kernels/model/ple_pf.metal: one thread per channel and row instead of one per channel walking the rows; the same expressions, the same bits; gap-prefill 12 Dec). 0 = ple_conv for every step") \
  X(MOE_OGQ_MIX, Perf, None, Int, 0, "", 0, 3, "OFF (wrong replies, gap-prefill 12 Dec): Qwen4 MoE prefill on omg_gqmm for layers whose routed gate/up and down differ in width (GGUF imports such as UD-Q4_K_M: 4-bit gate/up, 8-bit down in 32 of 40 layers), each projection at its own width, instead of moe_gather + MLX's gathered qmm. With it on, served replies on UD-Q4_K_M were garbage from the first token (pf-srv-dd2-s256, run 1061; the byte leg differed, run 1014). Kept as a diagnostic until the cause is found: 1 both projections, 2 gate/up only (down on MLX's gathered qmm), 3 down only (gate/up on moe_gather + MLX's gathered qmm + moe_silu_mul). 0 = the MLX kernels for mixed layers") \
  X(QMM_SPLITK_MAX, Perf, None, Int, 16, "", 1, 16, "qmm split-K: at most this many K splits (16 = the default rule; 1 = no split-K: the plain qmm). Bit-changing: the sum order differs") \
  X(QSA_SEL_MEM, Debug, None, Int, 0, "", 0, 1, "Qwen4 sparse attention: 1 = always use the memory-reading top-k selection (qsa_select_mem; the default uses it past QSA_SEL_VMAX x 1,024 groups). Same selections, slower at shorter contexts: for checking that both paths agree") \
  X(QSA_SEL_VMAX, Perf, None, Int, 64, "64 (0.7.7: 32 is opt-in until its gates on 0.7.7 pass; PR #44, 7 Dec 2026: Qwen4-35B-A3B one stream, 3-row step at 200k tokens 12.37 -> 10.79 ms with 32; same selections)", 32, 64, "Qwen4 sparse attention: most register slots a thread of the top-k selection (qsa_select_v32 / _v64) before the memory-reading one (qsa_select_mem) takes the row. 32: past 32,768 groups (131,072 tokens at ratio 4); 64: the earlier rule (qsa_select_v64 up to 65,536 groups)") \
  X(QSA_SEL_TWO, Perf, None, Int, 0, "0 (0.7.7: opt-in until its gates on 0.7.7 pass; PR #44, 7 Dec 2026: Qwen4-35B-A3B one stream, 3-row step at 200k tokens 11.48 -> 10.55 ms with 32; same selections)", 0, 256, "Qwen4 sparse attention: two-step top-k selection (qsa_select_chunk over 8,192-group chunks, one threadgroup a chunk, then qsa_select_merge): taken by steps of at most this many sparse rows past 8,192 groups (32,768 tokens at ratio 4), and by any number of rows past QSA_SEL_VMAX x 1,024 groups. 0 = off (qsa_select_v32 / qsa_select_mem, one threadgroup a row)") \
  X(PLE_SSD, Ops, None, Int, -1, "-1 (auto: table > RAM / 4)", -1, 1, "Qwen4 PLE n-gram table: 1 = left on SSD (rows gathered on the host), 0 = in GPU memory, -1 = auto") \
  X(RESIDENCY, Ops, None, Atoi, 0, "on with ANE_UNITS > 0 or without neural accelerators, else off", -kBig, kBig, "MTLResidencySet over every buffer") \
  X(KEEPWARM_MS, Ops, None, Atoi, 0, "", 0, 3600000, "with a residency set: submit an empty-work command buffer every N ms so macOS does not unwire and compress the weights while the server is idle (0 = off)") \
  X(SPILL_DIR, Ops, None, Str, 0, "", -kBig, kBig, "SSD tier directory (off unless set)") \
  X(SPILL_GIB, Ops, None, Num, 64, "", 0, 1 << 20, "SSD tier quota (GiB)") \
  X(SPILL_PERSIST, Ops, None, Flag, 0, "", 0, 1, "SSD tier survives restarts") \
  X(SPILL_FREE_PCT, Ops, None, Num, 50, "", 0, 100, "SSD tier quota cap (0.8.3, IDEAS #170): the quota is at most this share of the volume's free space at start, less SPILL_FREE_FLOOR_GIB (plus what a persistent tier already holds), and never above SPILL_GIB; logged when it lowers the quota. 100 with floor 0 = SPILL_GIB as given") \
  X(SPILL_FREE_FLOOR_GIB, Ops, None, Num, 4, "", 0, 1 << 20, "SSD tier quota cap: GiB of the free space it never counts (with SPILL_FREE_PCT); a quota under one context's files turns the tier off, logged") \
  X(SNAP_TTL_H, Ops, None, Num, 24, "", 0, 1e6, "snapshot tiers (0.8.3, IDEAS #172; Mac SSD tier, and the DGX Spark SNAP_DIR / DS_SNAP_DIR tiers): an entry not used for this many hours is removed, at start and every SNAP_SWEEP_S while running, through the tier's own accounting. 0 = no age limit (before 0.8.3). Pinned entries follow SNAP_PIN_TTL_H") \
  X(SNAP_PIN_TTL_H, Ops, None, Num, 0, "", 0, 1e6, "snapshot tiers: the same age limit for pinned entries (Mac: named contexts and sessions; DGX Spark: at least SNAP_PIN_MIN tokens). 0 = never by age (the size cap still applies)") \
  X(SNAP_FOREIGN_DAYS, Ops, None, Num, 7, "", 0, 1e6, "snapshot tiers: at start, files of another build or configuration idle for this many days are removed and logged with their count and bytes (Mac: other ports' stopped SSD tiers beside SPILL_DIR, spill-*/inferd-spill with an owner marker and a free lock; DGX Spark: other signatures' .fntier files, unreadable .dstier files, leftover .tmp files). 0 = left alone (before 0.8.3)") \
  X(SNAP_SWEEP_S, Ops, None, Num, 300, "", 0, 1e6, "snapshot tiers: seconds between a running engine's expiry passes (0 = at start only)") \
  X(WARMUP, Ops, None, Int, 1, "", 0, 1, "warm-up requests before the socket listens") \
  X(SPEC_ROWS, Ops, None, Int, 0, "Scheduler::spec_rows_cap(max_running, drafter block)", 0, kBig, "verify rows the drafter scratch, logits and GDN tapes are sized for (0: the old sizing)") \
  X(DS_CLASS, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek server (IDEAS #76): no mixed steps. A step holds either every decode row or ONE request's prompt chunk (requests take turns), cut where it is cut when the request is alone, so a reply does not depend on who else is being served; 0 = decode rows and prompt chunks share a step (the old rule: kernels route by a step's rows, so a decode row beside a chunk got other bits)") \
  X(DS_DEC_PER_PF, Ops, None, Atoi, 0, "", 0, 64, "DeepSeek server with DS_CLASS (0, ds-mac 15 Dec: every waiting prompt chunk runs before the next decode step): decode steps between two prompt-chunk steps while both kinds wait (1 = alternate; more favours the decoding requests over the prefilling ones). Scheduling only: replies do not change") \
  X(DS_CLASS_PACK, Correctness, Exact, Flag, 1, "", 0, 1, "DeepSeek server with DS_CLASS: a prompt-chunk step also takes other prefilling requests' chunks, in turn order, each cut as when its request is alone, each > max(32, DS_GATHER_ROWS) = 64 rows (alone, a chunk of <= 64 rows runs the routed experts on the gather GEMVs; packed it would run the expert GEMM: other bits), within step_tokens. Replies still equal alone (pack2: ragged 65..1000 rows 0 differ, stagger 30 of 30); quick64 16 agents 131.8 -> 139.2 tok/s. 0 = one request's chunk a step") \
  X(DS_SEQ_CAP, Ops, None, Atoi, 0, "max_ctx", -kBig, kBig, "DeepSeek server: tokens per sequence slot") \
  X(DS_CACHE_SEQS, Ops, None, Atoi, 0, "2 x max_running", -kBig, kBig, "DeepSeek server: finished sequences kept for reuse") \
  \
  /* ---- perf: thresholds, tiles and scheduler policy ---- */ \
  X(CB_SPLIT, Perf, None, Atoi, 0, "16 in inferd, 0 in the test tools", -kBig, kBig, "layers per command buffer (0 = one buffer per step)") \
  X(W4A8_MAX, Perf, None, Atoi, 256, "256; no-NAX: SG_MIN (or unlimited)", -kBig, kBig, "rows from which multi-row GEMMs leave W4A8 for MLX qmm / QA8") \
  X(W4A8_TM, Perf, None, Atoi, 0, "", -kBig, kBig, "W4A8 row tile (0: auto, 16 rows at M <= 16)") \
  X(W4A8_TN, Perf, None, Atoi, 128, "", -kBig, kBig, "W4A8 column tile") \
  X(W4A8_SPLIT_TILES, Perf, None, Atoi, 0, "480 on >= 60 GPU cores, else 3 x cores", -kBig, kBig, "W4A8 split-K below this many tiles") \
  X(W4A8_SPLIT_CAP, Perf, None, Atoi, 0, "", -kBig, kBig, "W4A8 split-K cap (0: auto)") \
  X(QA8_MIN, Perf, None, Atoi, 256, "", -kBig, kBig, "QA8 from this many rows") \
  X(QA8_TILE, Perf, None, Atoi, -1, "", -1, 6, "QA8 tile (index into kQa8Tiles; -1 per machine)") \
  X(QA8_RF, Perf, None, Atoi, -1, "", -1, 1, "QA8 rasterisation: 1 row tiles fastest, 0 columns, -1 auto") \
  X(PF8_MIN, Perf, None, Atoi, 512, "", -kBig, kBig, "PF8 from this many rows") \
  X(QMM_BM128, Perf, None, Int, 0, "", 0, 2, "NAX qmm (4-/8-bit, mlx_qmm_b*) with 128-row tiles for steps of >= QMM_BM128_MIN rows: 1 = 8 simdgroups of the 64-row tile's 32 x 32 sub-tile (256 threads), 2 = 4 simdgroups of 64 x 32. One dequantized weight tile serves twice the rows; each output keeps the 64-row tile's fragments and K order (same bits expected; byte legs decide). 0 = the 64-row tile (gap-prefill, 12 Dec: opt-in until measured)") \
  X(QMM_BM128_MIN, Perf, None, Int, 1024, "", 64, 1 << 20, "QMM_BM128: the fewest rows a step needs for the 128-row tile") \
  X(QMM_BM16, Perf, None, Flag, 1, "", 0, 1, "NAX qmm / split-K with a 16-row tile (2 simdgroups) for M <= 16: the 32-row tile's second half only multiplied padding; same per-simdgroup work, same bits") \
  X(WXA16_MIN, Perf, None, Atoi, 0, "3 for Qwen4-35B-A3B on 16..39-core NAX GPUs (the M5 Pro: 8-row step -3%, D10 pass; q4-kern K9), else 0", 0, 16, "rows from which bf16-activation GEMMs on the neural accelerators (wxa16) take 4/8-bit linears on NAX GPUs (exact: fp32 accumulation, no weight copy); 1 = the decode row too, so verify rows get the decode row's bits; 0 off") \
  X(WXA16_MAX, Perf, None, Atoi, 16, "", 0, 16, "most rows wxa16 takes (its tile is 16 rows)") \
  X(WXA16_TN, Perf, None, Atoi, 128, "", 32, 256, "wxa16 column tile (32/64/128/256)") \
  X(WXA16_NSG, Perf, None, Atoi, 4, "", 1, 4, "wxa16 simdgroups per tile") \
  X(WXA16P_MIN, Experiment, None, Atoi, 0, "", 0, 1 << 20, "prefill experiment: rows from which 4-bit linears use wxa16 prefill tiles (0 off)") \
  X(WXA16P_TM, Experiment, None, Atoi, 64, "", 32, 64, "wxa16 prefill row tile (32/64)") \
  X(WXA16P_NSG, Experiment, None, Atoi, 4, "", 4, 8, "wxa16 prefill simdgroups (64-row tile: 4/8)") \
  X(WXA16_STAGE, Experiment, None, Atoi, 0, "", 0, 8, "wxa16 4-bit: stage KS groups of raw codes in threadgroup memory (0 = read the tensor from device memory)") \
  X(WXA16_TILED, Perf, None, Atoi, -1, "-1 auto: 2 on NAX GPUs for dense Qwen3.5/3.6/3.8 checkpoints with unflipped weights (the exact preset); 0 elsewhere", -1, 8, "tile-major 4-bit linears at load (memory neutral; values unchanged) run through wxa16t (1..16 rows: the decode row has the verify rows' bits) and qmmt (prefill: MLX qmm's bits); n = tiles per threadgroup. D10 vs fp32 R0 (27B, 21-22 Nov): pass on c1 / v8 / c2048, c1 closer to R0 than the base") \
  X(WXA16T_PTM, Experiment, None, Atoi, 0, "", 0, 64, "tile-major prefill: 0 = qmmt (MLX qmm with a tile-major loader, MLX bits); 16 = the decode tile; 32 / 64 = wxa16t row tiles (slow)") \
  X(WXA16T_V, Perf, None, Atoi, 6, "6 (22 Nov: 16-row linears M6 115.6 -> 104.1 ms, M5 Pro ~72 -> 66.7 ms per step at NSG 8; byte-identical)", 0, 15, "wxa16t variant for rows >= 3 (lever 2, same bits): 1 stage scale/bias/group sums in threadgroup memory, 2 two matmuls in flight, 8 four, 4 share the activation tile across the threadgroup; 0 = wxa16t_gemm") \
  X(WXA16T_VNSG, Perf, None, Atoi, 8, "", 0, 8, "tiles per threadgroup for the WXA16T_V variant (0: as WXA16_TILED)") \
  X(WXA16T_64, Perf, None, Atoi, 0, "", 0, 1 << 30, "lever 1 (22 Nov): tile-major linears with at least this many output rows go in 64-row tiles and run 16 x 64 x 64 ops at every row count (same bits as the 32-row tiles); 0 off") \
  X(WXA16T_STILE, Perf, None, Atoi, 8192, "8192 (22 Nov: M5 Pro all linears 1 / 16 rows 55.6 / 66.1 -> 54.1 / 61.4 ms, M6 98.6 / 103.8 -> 97.5 / 101.2; byte-identical)", 0, 1 << 30, "tile-major linears with at least this many output rows also get tile-major scales and biases (same values, same bits; a group's 32 scales on one cache line instead of 32); 0 off") \
  X(WXA16T_SV, Perf, None, Atoi, 0, "0 on 16+ core GPUs (M5 Pro), else 4", 0, 14, "wxa16t variant for rows >= 3 on linears with tile-major scales (V bits as WXA16T_V; the staged epilogue bit is ignored)") \
  X(WXA16T_SNSG, Perf, None, Atoi, 4, "4 on 16+ core GPUs, else 8", 1, 8, "tiles per threadgroup for that variant") \
  X(WXA16T_64ROWS, Perf, None, Atoi, 3, "", 1, 1 << 20, "64-row-tile linears take 64-column ops from this many rows (fewer: 32-column ops on each half tile)") \
  X(WXA16T_V64, Perf, None, Atoi, 4, "", 0, 6, "wxa16t variant on 64-row tiles (every row count): 0 plain, 2 two matmuls in flight, 4 shared activation tile, 6 both") \
  X(WXA16T_NSG64, Perf, None, Atoi, 4, "", 2, 8, "64-row tiles per threadgroup (2 / 4 / 8)") \
  X(QMMT_ADD, Perf, None, Atoi, 1, "", 0, 1, "qmmt (tile-major prefill linears): the residual add of o_proj / out_proj / down in the GEMM epilogue (same bits as the scratch + add_inplace pair it replaces)") \
  X(QMMT_BM, Perf, None, Atoi, 128, "", 32, 128, "qmmt row tile for steps of >= 128 rows: 128 (default since session 5: half the dequantization per MMA; all linears per 512-row step M5 Pro 877-909 -> 861 ms, M6 1450-1461 -> 1377) or 64 (MLX's); same bits per element (logits identical at chunks 1536 / 1000 on both minis)") \
  X(QMMT_SWZ, Perf, None, Atoi, 1, "", 0, 1, "qmmt dispatch order: 1 (default since session 5) = row blocks fastest, so the threadgroups in flight share a weight tile (M6 1024-row steps 3407-3468 -> 2809-2818 ms alone; with QMMT_BM=128: M5 Pro 512 rows 861 -> 856, M6 1377 -> 1372); 0 = MLX's order; same bits") \
  X(QMMT_GLU, Perf, None, Atoi, 1, "", 0, 1, "qmmt (tile-major prefill linears): silu(gate) * up in the gate_up epilogue, written straight into the [M, I] activation (Splash's _g; no silu_mul dispatch, no [M, 2I] round trip); default since session 6: logits identical at c1536 / c1000 on both minis, exact prefill M6 8k c512 320 -> 328 tok/s (3 paired rounds), M5 Pro 16k c1024 476 -> 478") \
  X(QMMT_BN, Perf, None, Atoi, 64, "", 64, 128, "qmmt output columns per threadgroup for steps of >= 64 rows: 64 (MLX) or 128 (8 simdgroups; same bits per element)") \
  X(WXA16T_RMAX, Perf, None, Atoi, 16, "", 16, 64, "tile-major linears run wxa16t (row-invariant bits) up to this many rows (16-row tiles side by side); above it qmmt (MLX qmm bits)") \
  X(WXA16T_PNSG, Experiment, None, Atoi, 4, "", 4, 8, "tile-major prefill: simdgroups (tiles) per threadgroup") \
  X(WXA16_SPLIT, Perf, None, Atoi, -1, "", -1, 16, "wxa16 split-K: -1 by shape (tiles < 3 x cores), else forced") \
  X(QMV_MAX, Perf, None, Atoi, 2, "", -kBig, kBig, "rows up to which qmv4/qmv8 run (R >= 4 spills registers)") \
  X(QMV_ROWS, Perf, None, Atoi, 2, "", -kBig, kBig, "rows per qmv dispatch") \
  X(QMV_NARROW_N, Perf, None, Atoi, 512, "", -kBig, kBig, "outputs below which qmv takes the narrow path") \
  X(SG_TILES, Perf, None, Atoi, 0, "1 on <= 40 GPU cores, else 0", -kBig, kBig, "no-NAX: 8-row mlx_qmm_sg tiles") \
  X(SG_MIN, Perf, None, Atoi, 0, "6 with SG_TILES, else 11", -kBig, kBig, "no-NAX: rows from which mlx_qmm_sg runs") \
  X(SG_BM, Perf, None, Atoi, 32, "", -kBig, kBig, "mlx_qmm_sg tile rows (setting it disables the per-M tile choice)") \
  X(SG_BK, Perf, None, Atoi, 32, "", -kBig, kBig, "mlx_qmm_sg tile K") \
  X(SG_BN, Perf, None, Atoi, 32, "", -kBig, kBig, "mlx_qmm_sg tile columns") \
  X(SG_W, Perf, None, Atoi, 0, "", -kBig, kBig, "mlx_qmm_sg variant") \
  X(SG_POLICY, Perf, None, Int, 1, "", 0, 1, "no-NAX: draft blocks sized to the SG tiles") \
  X(WIDE_MIN, Perf, None, Atoi, 1, "", -kBig, kBig, "no-NAX: rows from which qmv_wide runs") \
  X(WIDE_MAX, Perf, None, Atoi, 0, "5 with SG_TILES, else 10", -kBig, kBig, "no-NAX: rows up to which qmv_wide runs") \
  X(WIDE_NV, Perf, None, Atoi, 5, "", -kBig, kBig, "qmv_wide values per lane") \
  X(WIDE_KL, Perf, None, Atoi, 0, "", -kBig, kBig, "qmv_wide lanes (0: 16 up to 3 rows, else 8)") \
  X(FLASH_ROWS, Perf, None, Atoi, 64, "64; no-NAX: unlimited", -kBig, kBig, "chunk rows from which prefill attention uses MLX flash") \
  X(CHUNK_TILE_MAX, Perf, None, Atoi, 256, "256; no-NAX: unlimited", -kBig, kBig, "chunks of 9..N rows go to attn_shared key-split tiles") \
  X(CHUNK_TILE_CTX, Perf, None, Atoi, 0, "", -kBig, kBig, "attn_shared: minimum history") \
  X(NAX_ROWS, Perf, None, Atoi, 8, "", -kBig, kBig, "verify runs up to this many rows use attn_paged_nax") \
  X(NAX_TILE, Perf, None, Atoi, 32, "", -kBig, kBig, "attn_paged_nax packed rows (32 or 64)") \
  X(NAX_MPP, Perf, None, Flag, 1, "", 0, 1, "verify attention on attn_mpp (dh 256, 6:1 GQA)") \
  X(NAX_MPP32, Perf, None, Flag, 1, "", 0, 1, "attn_mpp 32-row variant") \
  X(NAX_MPP_MIN, Perf, None, Atoi, 6, "", -kBig, kBig, "attn_mpp from this many rows") \
  X(ATTN_SPLIT_LEN, Perf, None, Atoi, 256, "256; Flash-Next differs when unset", -kBig, kBig, "attention split: minimum positions per split") \
  X(ATTN_SPLIT_TGS, Perf, None, Atoi, 1024, "", -kBig, kBig, "attention split: threadgroups to aim for") \
  X(ATTN_SPLIT_TGS_MPP, Perf, None, Atoi, 128, "", -kBig, kBig, "attention split threadgroups, attn_mpp") \
  X(ATTN_SPLIT_TGS_MPP32, Perf, None, Atoi, 128, "", -kBig, kBig, "attention split threadgroups, attn_mpp 32-row") \
  X(ATTN_SPLIT_TGS_ONE, Perf, None, Atoi, 0, "max(128, 2 x GPU cores)", -kBig, kBig, "attention split threadgroups, one row") \
  X(MOE_V2, Perf, None, Atoi, 0, "8 for Qwen4-35B-A3B on GPUs of >= 40 cores (not under legacy), 4 for Flash-Next and Qwen4-35B-A3B elsewhere, else 8 (15: opt-in, PR #44)", -kBig, kBig, "MoE v2 kernels up to this many rows (9-16 rows: only where MOE_FOLD covers the step and the router is bf16; the plan-path kernels hold 8 rows)") \
  X(MOE_ROUTER_GEMM, Perf, None, Atoi, 64, "", -kBig, kBig, "35B-A3B router as a GEMM from this many rows (0 off)") \
  X(MOE_QA8_MIN, Perf, None, Atoi, 9, "", -kBig, kBig, "QA8G from this many rows") \
  X(FN_GDN_PIPE, Correctness, Exact, Atoi, 0, "server: auto", 0, 2, "Flash-Next prefill (FN_GDN_PF steps): the Gated DeltaNet recurrence on oMLX 0.8.2's software-pipelined blocked-sequential kernel (kernels/model/gdn_pipe.metal: 8 lanes per value row, 12-token blocks). Same per-step fp32 math as gdn_step_r, another summation order of the two dots: output bits differ (fn-decode §42). 0 = gdn_step_r; 1 = every step on this path; 2 = steps of >= FN_GDN_PIPE_MIN rows (prompt chunks), the rest gdn_step_r. Server default (unset) on Qwen4-35B-A3B: 2 on NAX GPUs, else 0 (2,048-row chunks 3-6% faster at 40k-200k context on an M5 Ultra; 3-64-row steps no faster); the start-up line prints the resolved value. Other models and the test tools: 0") \
  X(FN_GDN_PIPE_MIN, Perf, None, Atoi, 128, "", 16, kBig, "FN_GDN_PIPE=2: the fewest rows a step needs for its GDN recurrence to take gdn_pipe (Qwen4-35B-A3B, M5 Ultra: gdn_pipe 0.6% slower at 32 rows, even at 64, 1.3% faster at 128, 2.9% at 256)") \
  X(MOE_OGQ, Perf, None, Atoi, 0, "", 0, 2, "default 2 on Flash-Next (26 Nov, identical bits) and, from ogq-all (26 Nov, identical bits in every byte leg), on Qwen3.6-35B-A3B and Inkling 2 Mini (NVFP4 layers); 0 on DeepSeek V4.1 Flash (MXFP4, opt-in). MoE prefill (sorted rows, NAX GPUs, affine 4-bit g64 experts): oMLX 0.8.2's sorted gathered qmm (kernels/moe/omg_gather.metal: segmented single-expert tiles, tile-on-x grid, its _plan per call). 1 = both projections on it (gather + silu_mul unchanged); 2 = also silu(gate) * up in the gate/up epilogue and the token rows read in place (no gather copy). Same bits as MLX's gqmm (fn-decode §42). 0 = off") \
  X(MOE_QA8_WM, Perf, None, Atoi, 1, "", -kBig, kBig, "QA8G tile WM") \
  X(MOE_QA8_WN, Perf, None, Atoi, 2, "", -kBig, kBig, "QA8G tile WN") \
  X(MOE2_E8, Perf, None, Atoi, 0, "1 for Qwen4-35B-A3B (not under legacy), else 0", 0, 1, "four-launch MoE (MOE_V2) also on 8-bit experts (GGUF Q5_K / Q6_K experts widen to 8 bits; q4-single 6 Dec): one read per unique expert for every row that picked it") \
  X(MOE_SORT_MIN, Perf, None, Atoi, 128, "", -kBig, kBig, "routed rows from which experts are sorted") \
  X(HC_V2, Perf, None, Atoi, 4, "8 for Qwen4-35B-A3B on GPUs of >= 40 cores (not under legacy), else 4 (8 on Flash-Next: opt-in, PR #44)", -kBig, kBig, "hyper-connection v2 kernels up to this many rows") \
  X(HC_NAT, Perf, Exact, Atoi, 0, "", 0, 1, "hyper-connection v2 kernels read native-width (4-bit) copies of their weights (hc_ndn / hc_umn: byte-identical to the widened 8-bit copy, half the bytes; ~170 MB more memory on Qwen4-35B)") \
  X(HC_FUSE_UP, Perf, None, Atoi, 1, "", -kBig, kBig, "rows up to which the HC up-projection is fused") \
  X(GDN_PF_ALL, Perf, None, Atoi, 1, "", -kBig, kBig, "GDN prefill kernel for every chunk") \
  X(FN_SPLIT_ROW, Perf, None, Atoi, 128, "", -kBig, kBig, "Flash-Next split rows") \
  X(FN_MPP, Perf, None, Atoi, 1, "", -kBig, kBig, "Flash-Next attn_mpp path") \
  X(FN_MPP_MIN, Perf, None, Atoi, 1, "", -kBig, kBig, "Flash-Next attn_mpp from this many rows") \
  X(FN_SPLIT_MULTI, Perf, None, Atoi, 32, "", -kBig, kBig, "Flash-Next multi-row split") \
  X(FN_GDN_PF, Perf, None, Atoi, 16, "", -kBig, kBig, "Flash-Next GDN prefill rows") \
  X(FN_GDN_R, Perf, None, Atoi, 4, "", -kBig, kBig, "Flash-Next GDN rows per threadgroup") \
  X(QSA_UG2, Perf, None, Atoi, 1, "", 0, 1, "Flash-Next QSA union gather: qsa_ugather2 (16-byte copies, grid-stride over the tile's keys; kernels/model/qsa_ug.metal); one-row tiles (plain decode past the indexer budget) skip qsa_union. Default 1 since 25 Nov (identical bits, served exact decode +0.8-0.9%); 0 = opt out") \
  X(QSA_IX, Perf, None, Atoi, 0, "server: auto", 0, 2, "Server default (unset): QSA_IX=2 iff the GPU has neural accelerators and max_running <= 64, else 0; the start-up line prints the resolved value and why (\"QSA_IX=2 (auto: NAX GPU, max_running 16 <= 64)\"); prefill output bits depend on it, so compare texts across presets only at the same value. Test tools: 0. 2 = the tensor-unit kernel qsa_nx (kernels/model/qsa_nx.metal, adapted from oMLX: one 64-thread threadgroup per (row, kv head), the 12 heads (Flash-Next) or 8 (Qwen4-35B-A3B: qsa_nx_g8) in one 16-row tile, 32 keys per step in place; bf16 KV and NAX GPUs only, else 1). 1: Flash-Next QSA prefill rows (sequences feeding more than 16 rows in the step) on the indexed in-place kernel qsa_ix (kernels/model/qsa_ix.metal, exact class: K / V read through the block table, 32 online-softmax states merged in a fixed tree; row bits independent of the step); decode / verify rows keep the union tiles (Qwen4-35B-A3B, which has no tiles: attn_qsa). Changes prefill bits vs the tiles / attn_qsa (softmax blocking)") \
  X(FN_ATTN_ROW1, Perf, None, Atoi, 0, "", 0, 1, "Flash-Next one-row decode sequences on attn_row1 (qsa_ix.metal, exact class): K / V in place, dense inside the QSA dense window and the selection past it, attn_combine and the gate fused: one launch instead of q pack + attn_fn (+ union, gather) + attn_gqa_row + attn_combine. Changes decode bits vs the tiles (softmax blocking); a row's bits do not depend on the step") \
  X(QSA_IX_HPT, Perf, None, Atoi, 1, "", 1, 4, "qsa_ix: query heads per threadgroup (1, 2, 3 or 4; byte-identical, K / V rows shared by the heads of a threadgroup)") \
  X(QSA_SCORE_NX, Perf, None, Atoi, 0, "0 (0.7.7: opt-in until its gates pass)", 0, 1, "Qwen4 / Flash-Next indexer: scores of prefill-chunk rows (sequences with more than kMaxBlock rows in the step) on the neural accelerators (qsa_score_nx, 16 x 64 matmul2d tiles). Same products as qsa_score (bf16 x bf16, exact in fp32), summed in another order, so selections can change at near-ties: prefill output bits depend on it, as with QSA_IX. Server default (unset): 1 iff the GPU has neural accelerators; the test tools keep 0. Decode and verify rows always take qsa_score") \
  X(QSA_UG2_Y, Perf, None, Atoi, 1024, "", 32, 8192, "qsa_ugather2: keys in flight per tile and kv head (capped by what the tile can hold)") \
  X(FN_ROUTER_GEMM, Perf, None, Atoi, 64, "", -kBig, kBig, "Flash-Next router as a GEMM from this many rows") \
  X(FN_INJ_NORM, Perf, None, Atoi, 1, "", -kBig, kBig, "Flash-Next fused injection norm") \
  X(FN_FUSE_IPROJ, Perf, None, Atoi, 1, "", -kBig, kBig, "Flash-Next: QSA index projection fused into in_proj") \
  X(MOE_PLAN_RANK, Perf, None, Atoi, 0, "", 0, 1, "Qwen MoE routing plan: rank-form top-k (moe_plan_rk, meant byte-identical to moe_plan). OFF: Studio FN 2k B=1 11.03 -> 12.95 ms, B=4 18.6 -> 26.9 (21 Nov)") \
  X(MOE_RPS, Perf, None, Atoi, 2, "", 1, 4, "Qwen MoE one-row gate/up: outputs per simdgroup (moe_gu2r / moe_gu2f; 2: Studio FN 2k B=1 10.56 -> 10.33 ms)") \
  X(MOE_DN_HB, Perf, None, Atoi, 8, "", 0, 32, "Qwen MoE down + combine (moe_dn2b): each threadgroup takes 8 / 16 / 32 consecutive outputs of every slot, so expert rows are read in runs (laptop FN shapes 31 -> 28 / 22 / 30 us). 8: byte-identical to moe_dn2 in every check so far; 16 / 32 differ in rare ulps (fast-math codegen, IDEAS #42: exact class); 0 = moe_dn2") \
  X(MOE_RPS_DN, Perf, None, Atoi, 1, "", 1, 4, "Qwen MoE down: outputs per simdgroup (moe_dn2r; 1 = moe_dn2). 2 was slower on the Studio (21 Nov)") \
  X(QSA_UNION_BOUND, Perf, None, Atoi, 1, "", 0, 1, "Flash-Next QSA union tiles: split the keys rows x qsa_dense_end can hold, not the pool capacity (0: the old capacity split)") \
  X(MOE_FOLD, Perf, None, Atoi, 1, "1 (2-16: opt-in, PR #44)", 0, 16, "Qwen MoE decode steps of up to this many rows: routing (moe_topk, fp32) folded into the gate/up launch (moe_gu2f), no moe_plan launch; every row on its own threadgroups with the one-row expressions (0: off; 1: one-row steps only, the behaviour before 2026-12-06)") \
  X(MOE_ROUTER_ROWS, Perf, None, Atoi, 0, "0 (8: opt-in, PR #44; meant to be same bits, not yet byte-compared on 0.7.7)", 0, 8, "Qwen MoE bf16 router (four-launch path) on steps of 2 to this many rows: one threadgroup column per row (moe_router16r) instead of the rows looped inside a thread (moe_router16); the same per-row expressions and summation order, byte-identical on Flash-Next and Qwen4-35B-A3B at 1-8 rows (0: off). A step of 9-16 rows on this path (MOE_V2) takes moe_router16r whatever this is, since moe_router16 holds 8 rows") \
  X(ROW_INV, Correctness, Exact, Atoi, -1, "-1 auto: 1 under the `exact` preset on Qwen MoE targets (Qwen3.6-35B-A3B class) on NAX GPUs, else 0", -1, 1, "exact drafted == plain on MoE + drafter targets: every decode / verify row of a step of <= ROW_INV_ROWS rows computes what it computes alone. Attention rows on the one-row kernel (attn_gqa_row) with fixed ATTN_SPLIT_LEN-key splits from position 0 (a row's splits depend on its own position only); dense linears tile-major on wxa16t (WXA16_TILED=2, shared experts excluded; WXA16T_RMAX raised to ROW_INV_ROWS); the MoE four-launch kernels in strict math (kernels/moe/moe_x.metal) in chunks of <= 8 rows. Changes the target's bits (plain too): exact class (fp32 sums, no approximation). 0 = the row-count routes (verify rows differ from plain)") \
  X(ROW_INV_ROWS, Correctness, Exact, Atoi, 64, "", 8, 64, "ROW_INV: the most rows a step may have to keep the row-invariant routes (larger steps, i.e. prefill chunks, take the prefill kernels)") \
  X(ROW_INV_MOE, Correctness, Exact, Atoi, 2, "", 1, 2, "ROW_INV MoE route: 1 = the strict four-launch kernels (kernels/moe/moe_x.metal: one row on the fold, 2..64 rows on the unique-expert path); 2 = the sorted tensor-unit path (moe_sort + omg_gqmm, router per-row GEMV, shared experts tile-major on wxa16t) for every ROW_INV step, one row included") \
  X(ROW_INV_ATTN, Correctness, Exact, Atoi, 1, "", 0, 1, "ROW_INV attention: 0 = every row on attn_gqa_row (one KV read per row); 1 = sequences of <= NAX_ROWS rows (decode rows included) on attn_paged_nax (tensor tiles, the KV read once per sequence), longer runs on attn_gqa_row; fixed ATTN_SPLIT_LEN splits either way") \
  X(ROW_CLASS, Correctness, Exact, Atoi, 0, "0 (opt-in: M5 Pro 35B quick64 x 16k 8 agents level, 16 agents -11%); -1 = on where the model runs ROW_INV", -1, 1, "Qwen scheduler row classes (IDEAS #76, as DS_CLASS / G5_ROWCLASS): while sequences decode and prompts prefill, steps alternate between every decode / verify row and ONE prompt's chunk, cut as when the request is alone (the alone budget; MID_SNAP as alone), so with ROW_INV a reply does not depend on who else is served; 0 = mixed steps") \
  X(GDN_FUSE2, Perf, None, Atoi, 1, "", 0, 1, "Flash-Next GDN decode (one row per sequence, no verify): conv+prep and step+out-norm in two launches (gdn_cp1 / gdn_so1)") \
  X(FN_NATIVE_VERIFY, Perf, None, Atoi, 2, "", 0, 2, "Flash-Next: 3-8 row steps (MTP verify, small decode batches) of native-width linears on qmvsh_r2 (2: bf16 activations in registers, each row's bits = the one-row decode GEMV's; laptop 4 rows 1.45x one row) or qmvs_r4 (1: 3-4 rows, spills, slower) instead of qmm on the widened 8-bit copy (0)") \
  X(FN_STILE, Perf, None, Atoi, 1, "", 0, 2, "Flash-Next: 2 = also read native group-128 parts (GDN z/b/a, out_proj, a v_proj) at their own group in the native-width decode GEMVs (qmvstn / qmvsthn: same values, half the scale bytes). 1: tile-major copies of the dense linears' scales/biases ([N/8][kg][8], IDEAS #65) for the one/two-row decode GEMVs (qmv4t / qmv8t / qmvst / qmvsth): the same values and float code (byte-identical), the threadgroup's 8 rows of a group on 16 bytes") \
  X(MTP_DVOCAB, Perf, DrafterOnly, Atoi, 81920, "", 0, 1 << 20, "MTP drafts from the first N vocabulary rows of the lm_head (drafter-only: outputs unchanged, a draft outside N is rejected); 0 = full vocabulary. Default 81920 since fn-decode 22 Nov (160 agents 1,630.6 vs L1 controls 1,592.9 / 1,591.4, 480/480; served drafted decode up to +9%, fn-decode-2026-11-21 §9-10)") \
  X(FN_NARROW_RW, Perf, None, Atoi, 1, "", 0, 1, "Flash-Next (tile-major scale copies, FN_STILE): one-row GEMVs of narrow outputs (N <= FN_NARROW_RW_N) on 1 output row per simdgroup instead of 4 (value 2, 2 rows a simdgroup, changed bits and was removed 28 Nov: now off like 0) (qmvst_w / qmv4t_w: the same per-row code and order; fn15). Default 1 since 25 Nov (identical bits, single-user exact decode +4%); 0 = opt out") \
  X(FN_NARROW_RW2, Perf, None, Atoi, 0, "", 0, 2, "Flash-Next (fn16): FN_NARROW_RW for two-row steps (2-row verify blocks, MTP_K=1): narrow outputs (N <= FN_NARROW_RW2_N) on 1 or 2 output rows per simdgroup (qmvst_w / qmv4t_w r2; the same per-row code and order). 0 = off") \
  X(FN_NARROW_RW2_N, Perf, None, Atoi, 17000, "", 0, kBig, "FN_NARROW_RW2: largest N it applies to") \
  X(FN_NARROW_RW_N, Perf, None, Atoi, 17000, "", 0, kBig, "FN_NARROW_RW: largest N it applies to (default 17000 since 25 Nov: identical bits, served exact decode +0.5-0.6% over 4096; 4096 = the old default)") \
  X(FN_NATIVE_DEC, Perf, None, Atoi, 1, "", 0, 1, "Flash-Next: decode GEMVs (M <= 2) of linears widened to 8 bits read each part at its native 4/5/6 bits (qmvs, byte-identical to qmv8; a native copy of those weights, ~1.5 GiB)") \
  X(QSA_SC_MB, Perf, None, Int, 64, "", 1, 1 << 16, "QSA score scratch (MiB)") \
  X(QSA_GATHER, Perf, None, Atoi, 1, "", -kBig, kBig, "QSA gathered attention") \
  X(QSA_GATHER_MAX, Perf, None, Atoi, 128, "", -kBig, kBig, "QSA gathered attention: max sequences") \
  X(QSA_UNION, Perf, None, Atoi, 1, "", -kBig, kBig, "QSA block union") \
  X(QSA_UNION_MAX, Perf, None, Atoi, 128, "", -kBig, kBig, "QSA block union: max sequences") \
  X(TOP16_SHARDS, Perf, None, Atoi, 64, "", -kBig, kBig, "drafter top-16: shards per row (0: one threadgroup)") \
  X(DRAFT_BLOCK, Perf, None, Atoi, 16, "16 (8 for MoE targets); clamped to 2..16", -kBig, kBig, "drafter block size") \
  X(DRAFT_CHUNK, Perf, None, Atoi, 64, "", -kBig, kBig, "drafter context chunk") \
  X(DRAFT_SEG, Perf, None, Atoi, -1, "", -kBig, kBig, "drafter segment (-1 auto)") \
  X(DF_TAP, Correctness, DrafterOnly, Atoi, 3, "", 0, 4, "Qwen4 target (hyper-connection streams) feeding a DFlash2 drafter: the 2,048-wide tap after target layer i. 3 (default) the next layer's attention read (RadixArk's Qwen4 DFlash2: 5.18 tokens per cycle on the M5 Pro, where 0 the mean of the streams gave 2.69, 1 their sum, 2 stream 0 2.19, 4 the final mixer's read 3.84)") \
  X(DRAFT_TAIL, Perf, None, Atoi, 0, "248032 for the 248320 vocabulary, else the vocabulary", -kBig, kBig, "drafter head rows from which specials start") \
  X(DRAFT_ATTN_MMA, Perf, None, Flag, 1, "", 0, 1, "drafter attention on simdgroup matrices") \
  X(ATTN_HILO, Correctness, Exact, Atoi, 0, "", 0, 3, "bf16-KV verify / chunk attention (attn_mpp, attn_shared): 1 = P as bf16 hi + lo (two P V matmuls), 3 = also q as hi + lo (two S matmuls); IDEAS #13/#35, opt-in until measured") \
  X(DRAFT_ATTN_MMA16, Perf, DrafterOnly, Flag, 1, "on (22 Nov: drafter block M5 Pro 13.1 -> 11.0 ms, M6 18.7 -> 15.0; tokens per cycle unchanged)", 0, 1, "drafter attention for 16-row blocks on simdgroup matrices (8 simdgroups; drafts only)") \
  X(MTP_TAPES, Ops, None, Flag, 1, "1 (0.8.1-rc.4: on again with the BatchState spec_end fix cd68918)", 0, 1, "Qwen4-35B-A3B MTP head: GDN rollback tapes sized for the verify rows a step can carry (max_seqs x block) instead of every prefill row (~1 GiB at 1,024 rows); 0 = every prefill row, as 0.8.0. Before cd68918 (BatchState carries io.spec_end) it produced degenerate replies with 2+ sequences (rc.1 / rc.2 only)") \
  X(MTP_K, Perf, None, Atoi, 3, "3; 1 for Qwen4-35B-A3B on NAX GPUs under 40 cores (q4opt, 19 Dec)", -kBig, kBig, "MTP drafts per cycle") \
  X(MTP_MAX_DEC, Perf, None, Atoi, -1, "-1: the drafter's default (Qwen4-35B-A3B 4, else 0)", -1, 1 << 16, "MTP: above this many decoding sequences, decode without drafts (0 = no limit)") \
  X(MTP_WIDE, Perf, None, Int, 96, "", 0, 1 << 16, "above this many decoders Flash-Next verifies 3 rows") \
  X(MTP_CTX_SKIP, Perf, DrafterOnly, Atoi, -1, "-1 auto: 1 for Qwen4-35B-A3B, else 0", -1, 3, "MTP: skip the head's context pass in pure decode steps above MTP_MAX_DEC decoders (no drafts there; 2: also every step with prompt rows and no verify rows, a timing diagnostic; 3 (pf082m): only prompt steps whose every sequence is a chunk short of its prompt's end, so the prompt's last chunk keeps its context pass and fold); the head's KV and saved hidden go stale for those positions, so later drafts accept less (outputs unchanged: every draft is verified)") \
  X(DRAFT_KV_CTX, Perf, None, Atoi, 0, "", 0, 1 << 24, "inferd (auto KV pool): drop a DFlash2 drafter at start when the pool left with it would hold fewer than max_running x this many tokens (run.sh sets it for Qwen4-35B-A3B on 32 GB Macs from --agent-context); 0 = off") \
  X(SPEC_AUTO, Perf, None, Flag, 1, "", 0, 1, "self-tuning draft block per load regime") \
  X(SPEC_TUNE, Perf, None, Atoi, 0, "", 0, 3, "SPEC_AUTO's block tuner: 0 = auto by machine (the default since 28 Nov, user decision; the start-up line prints the resolved mode) (q27-gap3 26 Nov): 3 with SPEC_TUNE_WIDE and SPEC_TUNE_WIDE_Q 0.9 (unless set) for a dense DFlash2 target on a NAX GPU of at most 40 cores (M5 Pro 8 x 16k +5.0% over mode 2 + CAP 0.9, M6 4 x 16k +2.1% over mode 1), else 1 (Studio, MoE, MTP and no-NAX unmeasured); 1 = E(L) from the acceptance estimate / timed ms (as before); 2 = probe mode: per-regime EWMA of measured tokens per ms per block, best taken, periodic probes (SPEC_TUNE_PROBE, SPEC_TUNE_CAP) (q27-gap; host-only, opt-in); 3 = model mode: per-depth conditional acceptance (decayed, SPEC_TUNE_QDECAY) x measured step cost per exact decoder count, best E(L) / T(L) (q27-gap3; host-only, opt-in)") \
  X(SPEC_TUNE_PROBE, Perf, None, Atoi, 8, "", 0, 1 << 20, "SPEC_TUNE=2: probe a non-best block every this many steps of a regime (0 never); SPEC_TUNE=3: re-measure a close contender every 2x this many steps") \
  X(SPEC_TUNE_ALPHA, Perf, None, Num, 0.4, "", 0.01, 1, "SPEC_TUNE=2: EWMA weight of a new measurement (SPEC_TUNE=3: of a step cost)") \
  X(SPEC_TUNE_CAP, Perf, None, Num, 0, "", 0, 1, "SPEC_TUNE=2: when > 0, probe only wider blocks, and only while the best block's tokens per cycle are at least this fraction of its length (0.9 measured; 0 = probe the stalest block)") \
  X(SPEC_TUNE_QDECAY, Perf, None, Num, 0.15, "", 0.001, 1, "SPEC_TUNE=3: per-step decay of the per-depth acceptance counts (0.15: ~7 steps of memory)") \
  X(SPEC_TUNE_WIDE, Perf, None, Flag, 0, "", 0, 1, "SPEC_TUNE=3: also offer blocks 12 / 16 while decoders x block fits the server's verify scratch (spec_rows_cap), not SPEC_WIDE_ROWS") \
  X(SPEC_TUNE_WIDE_Q, Perf, None, Num, 0, "", 0, 1, "SPEC_TUNE_WIDE: offer blocks above 8 only while the pooled conditional draft acceptance is at least this (0 = always)") \
  X(SPEC_BLOCKS, Perf, None, Str, 0, "", -kBig, kBig, "fixed draft block per decoder count (overrides the tile-aware rule)") \
  X(SPEC_WIDE, Perf, None, Atoi, 4, "", -kBig, kBig, "above this many decoders the drafter block drops") \
  X(SPEC_WIDE_ROWS, Perf, None, Int, 32, "", 1, 1 << 16, "verify rows per wide step") \
  X(SPEC_FILL, Perf, None, Int, 0, "8 without NAX with SG_TILES, else 0", 0, 16, "no-NAX: spare tile rows as extra verify rows") \
  X(TREE, Perf, None, Int, 16, "16; 0 or 8 by drafter (when unset)", 0, 32, "token-tree verification nodes (single greedy stream)") \
  X(TREE_SEQS, Perf, None, Int, 1, "", 0, 1 << 16, "sequences that may use trees") \
  X(GDN_TREE_NOPF, Perf, None, Flag, 1, "", 0, 1, "default 1 since 26 Nov (main; identical bits). token trees: a step whose sequences are all trees does not take the GDN prefill path (GDN_PF_ALL at >= FN_GDN_PF rows: a 16-node tree step also ran gdn_conv_pf / gdn_conv_pf_state / gdn_step_r over its rows as a chain, every output then overwritten by the tree kernels); same bits; q27-single 26 Nov") \
  X(TREE_KIDS, Perf, None, Atoi, 4, "", -kBig, kBig, "tree: alternatives per node") \
  X(TREE_DEPTH, Perf, None, Atoi, 15, "", -kBig, kBig, "tree: maximum depth") \
  X(TREE_TEMP, Perf, None, Atof, 1.5, "", -kBig, kBig, "tree: selector softmax temperature") \
  X(TREE_DECAY, Perf, None, Atof, 0, "", -kBig, kBig, "tree: log-probability added per depth") \
  X(TREE_SLOPE, Perf, None, Atof, 0, "", -kBig, kBig, "tree: temperature slope per block position") \
  X(COPY_K, Perf, None, Int, 11, "", 0, 15, "context-copy draft length") \
  X(COPY_CHECK, Perf, None, Atoi, 1, "", -kBig, kBig, "context-copy: check drafts against d1") \
  X(COPY_TRUST, Perf, None, Atoi, 1 << 30, "", -kBig, kBig, "context-copy: match length to use without d1") \
  X(COPY_NG, Perf, None, Atoi, 3, "", -kBig, kBig, "context-copy n-gram") \
  X(COPY_SAMPLED, Perf, None, Flag, 0, "", 0, 1, "context-copy chains for sampled sequences too (temperature > 0; docs/EXPERIMENTS.md, Context-copy chains for sampled requests, 4 Dec 2026). The sampled verify (spec_accept_s) is unchanged: it accepts any draft with the target's p(d), else samples p without d, which draws from the row's p. That p now comes from a longer verify block, so it moves by rounding as it does between other block lengths (MTP_K, greedy copy chains), and the tokens a given seed draws change. 0 = copy chains for greedy sequences only") \
  X(COPY_COST, Perf, None, Str, 0, "", -kBig, kBig, "context-copy cost table rows:ms,..") \
  X(PREFILL_SHORT, Perf, None, Atoi, 2048, "", -kBig, kBig, "prompts up to this many tokens prefill first") \
  X(PREFILL_PRIO, Perf, None, Atoi, 0, "max_running", -kBig, kBig, "decoders below which prefill takes priority") \
  X(PREFILL_MIN, Perf, None, Atoi, 0, "", -kBig, kBig, "minimum prefill rows per step") \
  X(ADMIT_LOOKAHEAD, Perf, None, Atoi, 8, "", -kBig, kBig, "admission look-ahead") \
  X(ADMIT_AGE, Perf, None, Atoi, 4, "", -kBig, kBig, "admission age") \
  X(ADMIT_RESERVE, Perf, None, Int, 512, "", 0, 1 << 24, "generated tokens budgeted per admitted turn") \
  X(ADMIT_GATHER_MS, Perf, None, Int, 5, "", 0, 10000, "an idle engine waits for requests right behind the first (gap ms; 0 off; default 5 since 0.5.3: follow-up bursts start in one step)") \
  X(ADMIT_GATHER_MAX_MS, Perf, None, Int, 100, "", 0, 60000, "ADMIT_GATHER_MS: longest wait from the first request") \
  X(EVICT_BATCH, Perf, None, Int, 64, "", 1, 1 << 24, "snapshots evicted per batch") \
  X(FANOUT_MIN, Perf, None, Atoi, 1024, "", -kBig, kBig, "shared tokens worth waiting for") \
  X(SNAP_BRANCH_MIN, Perf, None, Int, 256, "", 0, 1 << 30, "snapshot where a prompt branches (0 off)") \
  X(MID_SNAP, Perf, None, Atoi, -1, "-1 = auto: 2, or 1 where an MTP drafter is attached", -1, kBig, "prompt-end snapshot inside the chunk that runs past it: 1 a lone prompt, 2 any step (mixed steps, MTP, bf16 state); 0 off; -1 auto (since 0.5.3: 2 except MTP targets, whose drafted text moves with it: set 2 explicitly there)") \
  X(SNAP_GEN, Perf, None, Int, 128, "", 0, 1 << 24, "decode snapshot interval (rounded down to KV blocks)") \
  X(DSNAP_SPILL, Perf, None, Atoi, 1, "0 under `exact` / `fast` for a dense DFlash2 target (with SNAP_CAPTURE); 1 elsewhere", 0, 1, "0: a decode snapshot dropped as redundant (a deeper snapshot on its unbranched chain) is not written to the SSD tier (q27-gap 25 Nov; host-only)") \
  X(SPILL_ASYNC, Perf, None, Atoi, 1, "", 0, 1, "SSD tier: file writes on a writer thread (the state slot copied to host memory, KV blocks pinned until written; restores and drops wait for the writer). Host-only, same bits (q27-gap 25 Nov; default 1 since 28 Nov, user decision; 0 = synchronous writes)") \
  X(SPILL_ASYNC_MAX, Perf, None, Atoi, 16, "", 1, 1 << 16, "SPILL_ASYNC: queued writes before a spill waits for the writer (each holds the state slot's copy in host memory)") \
  X(SNAP_CAPTURE, Perf, None, Atoi, 0, "1 under `exact` / `fast` for a dense DFlash2 target (capflip option b 28 Nov, fast since capfast 28 Nov; legacy / ane keep 0)", 0, 1, "decode snapshots at the block boundary a verify block commits across: the GDN replay writes the state there into a reserved slot (q27-gap, 25 Nov; opt-in; the stored state is the replay's own, so outputs do not change; chains and token trees, Qwen3.5-class targets)") \
  X(SNAP_CAPTURE_GAP, Perf, None, Atoi, 0, "0 (= SNAP_GEN / 2, as before)", 0, 1 << 20, "SNAP_CAPTURE: least distance in tokens from a sequence's last snapshot to the boundary a capture is armed at (rounded up to whole KV blocks; 0 = SNAP_GEN / 2). 32 arms every block boundary, so a follow-up resumes at the last one its common prefix covers (q27-gap2 26 Nov; host-only: resume points move, as with SNAP_CAPTURE itself)") \
  X(PIN_MAX_SLOTS, Perf, None, Int, 0, "max(1, (slots - max_running) / 2)", 0, 1 << 24, "pinned snapshot slots") \
  X(PIN_MAX_FRAC, Perf, None, Num, 0.5, "", 0, 1, "pinned fraction of the KV pool") \
  X(ANE_MIN_ROWS, Perf, None, Atoi, 1024, "", -kBig, kBig, "ANE split from this many rows") \
  X(DS_QMV_ROWS, Perf, None, Atoi, 8, "", -kBig, kBig, "DeepSeek: GEMV up to this many rows") \
  X(DS_GEMM16_ROWS, Perf, None, Atoi, 16, "", -kBig, kBig, "DeepSeek: bf16 GEMM from this many rows") \
  X(DS_XQMV, Perf, None, Atoi, 9, "", 0, 64, "DeepSeek MoE (default 9 since ds-mac, 15 Dec: with MR_UP 4 swapped / MR_DN 2 and the parallel plan, dprof B = 32 / 64 steps -16.6%, served --ref 16 streams MATCH): from this many rows up to DS_GATHER_ROWS (decode, DSpark verify), routed experts through ds_xqmv: each expert's weights read once for every (row, pick) that chose it, per-pair bits = mxfp4_gather_qmv[_fast] (tools/ds_xqmv_test); 0 = off") \
  X(DS_XPLAN_PAR, Perf, None, Flag, 1, "", 0, 1, "DeepSeek MoE (ds-mac, 15 Dec): ds_xqmv's plan (pairs grouped by expert) built by one threadgroup in parallel (ds_xplan_par) instead of one GPU thread (2.1 ms a call at 384 pairs); per-pair outputs bit-identical (tools/ds_xqmv_test). 0 = the serial ds_xplan") \
  X(DS_XQMV_PHASED, Perf, None, Flag, 1, "", 0, 1, "DeepSeek MoE (ds-mac, 15 Dec): with DS_XQMV, decode-sized steps keep the phased FFN (DS_DEC_PHASES) with the plan, ds_xqmv2 gate/up and ds_xqmv down as levels of it (same kernels, same per-pair bits); 0 = DS_XQMV turns the phases off from its row count up (the old rule)") \
  X(DS_XQMV_SWAP, Perf, None, Atoi, 1, "", 0, 3, "DeepSeek MoE (ds-mac, 15 Dec): ds_xqmv launched as (output blocks, groups) so neighbouring threadgroups stream one expert's rows (bit 1: gate/up, bit 2: down); launch shape only, per-pair bits unchanged") \
  X(DS_XQMV_MR_UP, Perf, None, Atoi, 4, "", 0, 8, "DeepSeek MoE (ds-mac): ds_xqmv gate/up accumulators / plan cap (2, 4 or 8; 0 = by rows); per-pair bits unchanged") \
  X(DS_XQMV_MR_DN, Perf, None, Atoi, 2, "", 0, 8, "DeepSeek MoE (ds-mac): ds_xqmv down accumulators / plan cap (2, 4 or 8; 0 = by rows); per-pair bits unchanged") \
  X(DS_GATHER_ROWS, Perf, None, Atoi, 64, "", -kBig, kBig, "DeepSeek MoE: gather GEMVs up to this many rows") \
  X(DS_INDEX_GEMM_ROWS, Perf, None, Atoi, 16, "", -kBig, kBig, "DeepSeek indexer GEMM from this many rows") \
  X(DS_INDEX_NAX, Perf, None, Atoi, 64, "", -kBig, kBig, "DeepSeek indexer on NAX from this many rows") \
  X(DS_CONC, Perf, None, Flag, 1, "", 0, 1, "DeepSeek: phase-major kernels on a concurrent encoder (0: serial)") \
  X(DS_DEC_PHASES, Perf, None, Flag, 1, "", 0, 1, "DeepSeek (default since 22 Nov, ab1: bytes identical to off; 16k B=1 23.6 -> 22.0 ms, 6-row verify 54.2 -> 49.0): decode-sized steps (row kernels, no QAT) overlap the independent dispatches of a layer (q/kv/compressor/indexer projections; router, shared and routed experts) between explicit barriers on the concurrent encoder; scheduling only, same bits") \
  X(DS_DSPARK_VOCAB, Perf, None, Atoi, 98304, "", 0, 1 << 20, "DeepSeek DSpark: the drafter's head scores only the first N vocabulary ids (drafter only: verification and output unchanged; 0 = full vocabulary). IDEAS #9; default 98304 since 22 Nov (dv1: drafter 4.6 -> 4.1 ms, code 16k 64.5 -> 67.8, prose +4%, code 2k -0.7%, tokens == plain)") \
  X(DS_DRAFT_PHASES, Perf, None, Flag, 1, "", 0, 1, "DeepSeek (default since 22 Nov, dp2 part b: with the other, the XQMV drafter 3.47 -> 3.38 ms a pass, code 16k fixed K=3 69.5 -> 70.3 tok/s, the same drafts and accepted histogram, tokens == plain) DSpark: the drafter pass on a concurrent encoder, its independent dispatches overlapping between explicit barriers (scheduling only, same draft bits)") \
  X(DS_COMMIT_EVERY, Perf, None, Atoi, 4, "", 0, 1 << 10, "DeepSeek: commit a step's command buffer after layer 0 and then every N layers, without waiting (0: one buffer). Default 4 since 22 Nov: B=1 16k 26.9 -> 25.8 ms (tm1: 4 and 10 equal)") \
  X(DS_HC_SPLIT, Perf, None, Flag, 0, "", 0, 1, "DeepSeek: split hyper-connection mix (default: one kernel)") \
  X(DS_ENGRAM_ASYNC, Perf, None, Flag, 1, "", 0, 1, "DeepSeek Engram (default since 22 Nov, eg1: bit-identical, 16k prose decode 40.3 -> 42.3 tok/s): a decode / verify step's row reads run in the background, each Engram layer (1, 14) waiting for its rows just before it is encoded (the same rows: same bits)") \
  X(DS_ENGRAM_MMAP, Perf, None, Flag, 0, "", 0, 1, "DeepSeek Engram rows by memcpy from a mapping instead of pread") \
  X(DS_ENGRAM_RESIDENT, Perf, None, Flag, 0, "", 0, 1, "DeepSeek Engram tables held in host memory") \
  X(DS_X3_BN, Perf, None, Atoi, 64, "", 64, 128, "EXPERIMENT (lane pf082m): DeepSeek EXL3 experts, prefill strip width on NAX GPUs: 64 (x3_mm64n) or 128 (x3_mm64w: each stage's rows staged once per 128 columns; the same 32 x 16 x 64 matmuls in the same order). Byte legs decide") \
  X(DS_X3_XDEV, Perf, None, Flag, 1, "", 0, 1, "DeepSeek EXL3 experts, prefill on NAX GPUs: x3_mm64d, the activations read by matmul2d from device memory (no staging, no threadgroup barriers), the same 32 x 16 x 64 matmuls; 0 = x3_mm64n (staged). Byte-identical (pf082m b35 legs)") \
  X(DS_X3_DIAG, Debug, Approx, Atoi, 0, "", 0, 2, "Timing only (lane pf082m), wrong outputs: DeepSeek EXL3 prefill expert GEMMs (x3_mm64n, 2.5 / 3 bits) with 1 = no trellis decode (constant weights), 2 = no matmuls; splits x3_mm64n time into decode and matmul") \
  X(DS_X3_GLU, Perf, None, Flag, 1, "", 0, 1, "DeepSeek EXL3 experts, prefill: the gate / up x3_had_out, the swiglu and the down x3_had_in in one kernel (x3_glu_had), the same arithmetic in the same order; costs RK x I x 4 bytes of partials; 0 = the four kernels. Byte-identical (pf082m b31 legs)") \
  X(DS_X3_BM, Perf, None, Atoi, 64, "", 64, 128, "EXPERIMENT (lane pf082m): DeepSeek EXL3 experts, prefill tile height on NAX GPUs: 64 (x3_mm64n) or 128 (x3_mm128n: each expert's trellis decode shared by up to 128 rows; the same 32-row matmuls, same bits). Pays with larger steps (DS_STEP 4096)") \
  X(DS_X3_NAX, Perf, None, Flag, 1, "", 0, 1, "DeepSeek EXL3 experts: prefill tiles on the neural accelerators (matmul2d, x3_mm64n) on NAX GPUs; 0 = 8x8 simdgroup matrices (x3_mm64)") \
  X(DS_X3_SORT_ROWS, Perf, None, Atoi, 8, "", 1, 1 << 30, "DeepSeek EXL3 experts: decode-sized steps of at least this many rows group their (row, expert) pairs by expert (8-row tiles: an expert's tiles decoded once for all its rows) instead of one tile per pair. Default 8 (ds-256 bench, M5 Ultra, GPU ms a projection: 48 pairs 1.19 -> 0.75, 96 1.33 -> 1.26, 384 4.85 -> 4.01)") \
  X(DS_X3_EXPERTS, Correctness, None, Str, 0, "", -kBig, kBig, "DeepSeek: the routed experts from the EXL3 pack in this directory (e.g. Mia-AiLab's 1214 pack), every other tensor from the model folder (e.g. the oQ4e: the release's own spine); with DS_ENGRAM_FP8 this is the form the pack's KL panel measured (ds-256)") \
  X(DS_ENGRAM_FP8, Correctness, None, Str, 0, "", -kBig, kBig, "DeepSeek: Engram rows from the release's FP8 tables in this directory (its safetensors with layers.N.engram.embed.weight F8_E4M3 and .scale F8_E8M0, e.g. the release's shards 47 / 48) instead of the checkpoint's 4-bit tables: the release's own values (E4M3 x 2^e is exact in bf16), 2 reads a row instead of 3 (ds-256)") \
  X(DS_NO_PREFETCH, Perf, None, Present, 0, "", 0, 1, "DeepSeek server: no Engram prefetch of the next chunk") \
  X(LMQA_PF_MIN, Correctness, Exact, Atoi, 1 << 30, "", 1, 1 << 30, "LatentMqaDecode: rows from which LMQA_PF_C / LMQA_PF_NAX / LMQA_PF_HG apply (test arms; default off)") \
  X(LMQA_PF_C, Correctness, Exact, Atoi, 0, "", 0, 256, "LatentMqaDecode: key chunk of prefill-sized steps (0 = the shape's chunk)") \
  X(LMQA_PF_NAX, Correctness, Exact, Flag, 0, "", 0, 1, "LatentMqaDecode: the NAX path on prefill-sized steps") \
  X(LMQA_PF_HG, Perf, None, Atoi, 0, "", 0, 64, "LatentMqaDecode: head group of prefill-sized steps (0 = the route's)") \
  \
  /* ---- debug / profiling ---- */ \
  X(INFERD_DEBUG, Debug, None, Present, 0, "", 0, 1, "scheduler and server debug log") \
  X(FN_LOOKAHEAD, Correctness, Exact, Atoi, 1, "default 1 since fn28 (28 Nov; same bits: served --ref MATCH, single-user exact decode +4.6% / +3.7%)", 0, 1, "Flash-Next on Metal (fn-look): X1_PICK=1 + X1_LOOK=1, the GPU pick ring and lookahead for greedy no-grammar decode rows (no drafter); the same picks and bits; 0 = opt out, wait for every step") \
  X(X1_PICK, Correctness, Exact, Atoi, 0, "", 0, 1, "StepPipeline (refactor X1, stage 2): a greedy row without a grammar or logit processing takes its token from the GPU's pick ring (row_pick: the host argmax's rule, lowest index on ties) instead of a host argmax over the logits, and a lone decode row's token is fed from the previous step's pick on the GPU; sampled / grammar / processed rows and verify blocks are unchanged. 0 = the host argmax") \
  X(X1_LOOK, Correctness, Exact, Atoi, 0, "", 0, 1, "StepPipeline (refactor X1, stage 3; needs X1_PICK=1 and no drafter): while every running request decodes greedily with no grammar, logit processing or logprobs and nothing waits, step n+1 (tokens fed from step n's picks on the GPU) is recorded and submitted before step n's picks are read. Drains (waits for the step in flight) before an admission, a cancel, a finish, a KV block boundary, the last max_tokens token, and for any other kind of row. Same kernels and the same picks; 0 = wait for every step") \
  X(X1_CHECK, Debug, None, Flag, 0, "", 0, 1, "StepPipeline test: every GPU pick against the host argmax of the same logits, and every GPU-fed token against the host's; abort on a difference") \
  X(X1_PROF, Debug, None, Atoi, 0, "", 0, kBig, "scheduler: where a lone decoder's step time goes (timing only): a summary line to stderr every N such steps (wall vs GPU, submissions, host waits; refactor X1)") \
  X(SKIP, Debug, None, Str, 0, "", -kBig, kBig, "skip named parts of a step (timing only; wrong results)") \
  X(PSO_LOG, Debug, None, Flag, 0, "", 0, 1, "log every pipeline creation") \
  X(ALLOC_LOG, Debug, None, Present, 0, "", 0, 1, "log GPU allocations >= 1 GiB") \
  X(ALLOC_LOG_MIB, Debug, None, Atof, 0, "", -kBig, kBig, "log GPU allocations >= N MiB") \
  X(PRETOUCH, Ops, None, Flag, 0, "", 0, 1, "touch every page of each GPU buffer when it is allocated (it is zero then): the whole footprint is physical at load, so a server that does not fit fails at load rather than at its first step, when the untouched KV pool and scratch are first backed (GLM-5.3-Flash, 256 GB Studio, 23 Nov: free fell 30 GiB in the first served step)") \
  X(PROF_KERNELS, Debug, None, Present, 0, "", 0, 1, "per-kernel GPU time") \
  X(DISPATCH_HIST, Debug, None, Present, 0, "", 0, 1, "dispatch histogram") \
  X(TAPE_COPY, Debug, None, Flag, 0, "", 0, 1, "every verify step on the tape copy path (outputs must stay byte-identical)") \
  X(TREE_SKIP, Debug, None, Atoi, 0, "", -kBig, kBig, "tree timing: skip parts") \
  X(SPILL_DEBUG, Debug, None, Present, 0, "", 0, 1, "SSD tier debug log") \
  X(SNAP_GEN_FORCE, Debug, None, Atoi, 0, "", -kBig, kBig, "force decode snapshots") \
  X(SNAP_CAPTURE_CHECK, Debug, None, Atoi, 0, "", 0, 1, "SNAP_CAPTURE test: byte-compare each capture whose block committed exactly to its boundary with the sequence's own state (counts at disconnect)") \
  X(SNAP_CAPTURE_SHIFT, Debug, None, Atoi, 0, "", -1, 1, "SNAP_CAPTURE negative control: store the state after k + this many rows under the boundary (wrong state on purpose; tests only). -1 stays eligible where SNAP_CAPTURE_CHECK compares (computed == boundary), so CHECK must report DIFF; +1 never reaches the check") \
  X(MTP_IDS_CHECK, Debug, None, Flag, 0, "", 0, 1, "MTP: check draft ids") \
  X(MTP_SKIP_DRAFT, Debug, None, Flag, 0, "", 0, 1, "MTP: junk drafts (test)") \
  X(DRAFT_SKIP, Debug, None, Atoi, 0, "", -kBig, kBig, "drafter timing: 1 attn, 2 MLP, 4 head") \
  X(MOE_STATS, Debug, None, Atoi, 0, "", -kBig, kBig, "MoE routing statistics") \
  X(CASCADE_STATS, Debug, None, Present, 0, "", 0, 1, "cascade attention statistics") \
  X(ANE_DEBUG, Debug, None, Present, 0, "", 0, 1, "ANE split output checks") \
  X(ANE_PROF, Debug, None, Flag, 0, "", 0, 1, "ANE split timing") \
  X(NAX_X, Debug, None, Str, 0, "", -kBig, kBig, "attention timing experiments (wrong results)") \
  X(NAX_VPRE, Debug, None, Present, 0, "", 0, 1, "attention timing experiment") \
  X(DUMP_LAYERS, Debug, None, Str, 0, "", -kBig, kBig, "decode_test: residuals after these layers") \
  X(DUMP_FILE, Debug, None, Str, 0, "", -kBig, kBig, "decode_test: DUMP_LAYERS output file") \
  X(PLE_DUMP, Debug, None, Str, 0, "", -kBig, kBig, "decode_test check: write the last step's PLE buffers (host rows, kv out, k, gv) to this file prefix") \
  X(LOGITS_ALL, Debug, None, Str, 0, "", -kBig, kBig, "decode_test check with chunk 1: every position's logits, float32 [T][vocab], to <prefix>_<b+1>.f32 per sequence (fidcmp.py's input)") \
  X(DS_PROF, Debug, None, Present, 0, "", 0, 1, "DeepSeek per-section timing") \
  X(DS_TOPK_CHECK, Debug, None, Flag, 0, "", 0, 1, "DeepSeek: run the host top-k beside the GPU's and compare every row (flushes; testing)") \
  \
  /* ---- experiments and kill switches (03 C2: delete after a release) ---- */ \
  X(ATTN_V1, Experiment, None, Present, 0, "", 0, 1, "the old attention kernels") \
  X(NO_NAX_ATTN, Experiment, None, Present, 0, "", 0, 1, "no attn_paged_nax") \
  X(DEFER_SPLIT, Experiment, None, Flag, 0, "", 0, 1, "deferred split-K") \
  X(CASCADE, Experiment, None, Flag, 0, "", 0, 1, "cascade attention") \
  X(CASCADE_MIN, Experiment, None, Atoi, 64, "", -kBig, kBig, "cascade attention from this many shared tokens") \
  X(CASCADE_TGS, Experiment, None, Atoi, 256, "", -kBig, kBig, "cascade attention threadgroups") \
  X(PF8_HC, Experiment, None, Flag, 0, "", 0, 1, "PF8 for the hyper-connection projections") \
  X(PF8_TILE, Experiment, None, Atoi, 0, "", -kBig, kBig, "PF8 tile: 0 128x128, 1 64x128, 2 128x64") \
  X(W4A8_NSG, Experiment, None, Atoi, 4, "", -kBig, kBig, "W4A8 simdgroups per tile") \
  X(W4A8_NSGW, Experiment, None, Atoi, 4, "", -kBig, kBig, "W4A8 simdgroups for 32/64-row tiles") \
  X(FN_GQMM_BM, Experiment, None, Atoi, 0, "", -kBig, kBig, "Flash-Next gathered qmm tile rows") \
  X(FN_GQMM_SFX, Experiment, None, Str, 0, "", -kBig, kBig, "Flash-Next gathered qmm kernel variant suffix") \
  X(FN_QSA_SPLITS, Experiment, None, Atoi, 0, "", -kBig, kBig, "Flash-Next QSA splits") \
  X(FN_SPLIT_PF, Experiment, None, Flag, 0, "", 0, 1, "Flash-Next: split prompt steps into command buffers too") \
  X(DRAFT_ATTN_ONE, Experiment, None, Present, 0, "", 0, 1, "drafter attention one row per threadgroup") \
  X(PREFILL_PRIORITY, Experiment, None, Flag, 1, "", 0, 1, "old prefill priority rule") \
  X(SNAP_REDUNDANT, Experiment, None, Flag, 1, "", 0, 1, "evict redundant snapshots first") \
  X(SNAP_KEEP_GAP, Perf, None, Atoi, 0, "", 0, 1 << 20, "(opt-in: 64 cost follow-up rows on the 27B, fn-decode §32) when a turn ends within this many tokens after its chain's deepest snapshot, keep the newest shallower snapshot at least this far before the end out of redundant eviction: a follow-up whose re-rendered reply leaves the chain near its end (Qwen templates trim trailing whitespace) resumes there instead of at 0 (fn-decode c39; host-only, no bits change; 0 off)") \
  X(SNAP_HOLD_WAIT, Perf, None, Atoi, 1, "", 0, 1, "slot eviction spares the snapshot each waiting request will resume from (its deepest snapshot on the trie), taking it only when nothing else is left (q27fleet 29 Nov: admitting 64 agents at once dropped the primed snapshots of agents admitted later in the same call as 'redundant' (their earlier turns sat deeper on the chain), and those re-prefilled 8-9k each; host-only; 0 = the old rule)") \
  X(SNAP_DSNAP_FIRST, Perf, None, Atoi, 1, "", 0, 1, "slot eviction's redundant rule takes redundant decode snapshots (mid-reply points from SNAP_GEN / SNAP_CAPTURE) before redundant turn starts and ends (q27fleet 29 Nov: the 27B agent fleet's primed contexts went first as the oldest redundant snapshots, and agents re-prefilled 8-9k each; host-only; 0 = the old LRU order)") \
  X(SNAP_KEEP_LIVE, Perf, None, Flag, 1, "", 0, 1, "slot eviction keeps every chain's last snapshot while redundant or consumed ones exist (a snapshot swaps out its own chain's shallower one; decode snapshots never take a chain's last) (fn-decode c43; host-only; 0 = the old rule)") \
  X(SNAP_TAIL, Perf, None, Flag, 1, "", 0, 1, "requests flagged tail_trim (the front end strips earlier replies' whitespace) keep no snapshot past the last position the next prompt reproduces, and hold the one below it while unconfirmed (fn-decode c44; host-only; 0 = off)") \
  X(SNAP_OWN_CONSUMED, Perf, None, Atoi, 3, "", 0, 3, "SNAP_KEEP_LIVE's consumed rule: 3 (default) the requesting chain's own shallower snapshot first; a required snapshot may take another running chain's only while that chain keeps another snapshot on its unshared path, a decode snapshot never (snapgap SNAP_TAIL 160 x 160: 6 misses of 480, own-only 10, old rule 5); 1 takes only the requesting chain's own shallower snapshot (the swap it is for), never another running agent's resume point: a tight slot pool (stale chains from earlier runs) re-prefilled 2-8 of 16 agents' contexts a round (16 x 4k quick64, M5 Pro, 225-256 vs 439 tok/s fresh); 2 own-only for decode snapshots, any chain's for required ones (worse); 3 as 2, but another chain's only while it keeps another snapshot on its path; host-only, no bits change; 0 = the old rule") \
  X(SNAP_SLOT_LRU, Perf, None, Flag, 0, "", 0, 1, "experiment, off (did not help: 212 vs 256 tok/s): slot eviction: an inner node's snapshot older than every leaf candidate goes first (finished chains keep their snapshots on inner nodes; without this, live agents' turn-end leaves went first: 16 x 4k quick64 after an 8-agent run re-prefilled 2-6 contexts a round; host-only, no bits change; 0 = the old rule)") \
  X(SNAP_KEEP_PE, Perf, None, Atoi, 0, "", 0, 1, "keep the newest prompt-end snapshot of each cached chain out of redundant eviction (and last in the any-snapshot fallback): a follow-up whose re-rendered history diverges inside the previous reply then resumes at the previous prompt's end instead of re-prefilling the whole context (fn-decode c38; host-only, no bits change)") \
  X(SPEC_FILL_PRIO, Experiment, None, Int, 1, "", 0, 1, "SPEC_FILL rows by priority") \
  X(TREE_GPU, Experiment, None, Flag, 0, "", 0, 1, "build token trees on the GPU") \
  X(COPY_SOLO, Experiment, None, Flag, 0, "", 0, 1, "context-copy for a lone decoder only") \
  X(DS_ATTN2, Experiment, None, Present, 0, "", 0, 1, "DeepSeek: the first (barrier per key) attention kernel") \
  X(DS_ATTN_MMA_ROWS, Experiment, None, Atoi, 0, "", -kBig, kBig, "DeepSeek simdgroup-matrix attention from this many rows (3.5x slower)") \
  X(DS_NAIVE_INDEX, Experiment, None, Present, 0, "", 0, 1, "DeepSeek: naive indexer") \
  X(DS_NO_BF16_GEMM, Experiment, None, Present, 0, "", 0, 1, "DeepSeek: no bf16 GEMMs") \
  \
  /* ---- registered 28 Nov (knob registry Q1): read with getenv until then ---- */ \
  X(DS_DEC_SPLIT, Experiment, None, Atoi, 0, "", -kBig, kBig, "ds_server (with DS_CLASS): > 0 caps a decode step at min(DS_ROWS, 32) rows when DS_ROWS > 0. Read in tools/ds_server.mm") \
  X(DS_GQMV_K, Experiment, None, Atoi, 0, "", -kBig, kBig, "DeepSeek ds_gqmv (DS_GQMV): only the projection with this K (5120 gate/up, 2304 down); 0 = every projection (timing)") \
  X(DS_ROWS_X, Experiment, None, Atoi, 0, "", -kBig, kBig, "DeepSeek ds_rows: > 0 picks the ds_rowsx variant (timing)") \
  X(DS_XL, Experiment, None, Atoi, 0, "", -kBig, kBig, "DeepSeek routed experts on ds_xl (MLX's gather bodies) with PF * 10 + NSG, e.g. 14; 0 off (timing)") \
  X(DS_XL_K, Experiment, None, Atoi, 0, "", -kBig, kBig, "DS_XL: only the projection with this K; 0 = every projection") \
  X(DS_XQMV_MR, Perf, None, Atoi, 1, "", -kBig, kBig, "DeepSeek ds_xqmv: 0 keeps 8 pairs an expert in the accumulators; any other value (or unset) sizes them for the call's rows (2 / 4 / 8; IDEAS #59, same bits)") \
  X(DS_XSKIP, Debug, None, Atoi, 0, "", 0, 3, "DeepSeek (timing only, outputs wrong): 1 drops the routed gate/up and down GEMVs, 2 only down, 3 only gate/up") \
  X(HY_GPU_TIME, Debug, None, Flag, 0, "", 0, 1, "Hy4 ops context: record GPU time per command buffer") \
  X(HY_NO_QMV, Experiment, None, Present, 0, "", 0, 1, "Hy4: no qmv (MLX's qmm at every row count)") \
  X(HY_PROF, Debug, None, Flag, 0, "", 0, 1, "Hy4 ops context: per-dispatch profile") \
  X(INFERD_KNOBS, Ops, None, Flag, 0, "", 0, 1, "1 (or --knobs): print the knob table (class, landing class, models, default, exact / fast / legacy / ane values, resolved value) after the preset layer, then exit; no model is loaded") \
  \
  /* ---- test tools only ---- */ \
  X(A8, Tool, None, Flag, 0, "", 0, 1, "ane_probe: int8 activations") \
  X(BENCH_SHARED, Tool, None, Atoi, 0, "", -kBig, kBig, "decode_test bench: shared prefix tokens") \
  X(BENCH_SHUFFLE, Tool, None, Present, 0, "", 0, 1, "decode_test bench: scattered KV blocks") \
  X(BENCH_VARIANTS, Tool, None, Str, 0, "", -kBig, kBig, "decode_test bench: SKIP variants") \
  X(COUNT_DISPATCHES, Tool, None, Present, 0, "", 0, 1, "decode_test: dispatches per step") \
  X(STEP_TIMES, Tool, None, Flag, 0, "", 0, 1, "decode_test: per-step times") \
  X(FN_GEMM_VARIANTS, Tool, None, Str, 0, "", -kBig, kBig, "fn_gemm variants") \
  X(QSA_STATS_STEPS, Tool, None, Present, 0, "", 0, 1, "qsa_stats per-step times") \
  X(SKIP_DRAFT, Tool, None, Present, 0, "", 0, 1, "spec_test: no drafter") \
  X(SPEC_LENS, Tool, None, Str, 0, "", -kBig, kBig, "spec_test prompt lengths") \
  X(SPEC_OUT, Tool, None, Str, 0, "", -kBig, kBig, "spec_test output file") \
  X(SPEC_PROF, Tool, None, Present, 0, "", 0, 1, "spec_test cycle profile") \
  X(Q4_BLOCK_CAP, Perf, DrafterOnly, Atoi, 8, "", 1, 16, "DFlash2 on Qwen4-35B-A3B: the most rows of a draft block (0.7.1 capped it at 8 for a verify bug found to be the PLE n-gram ids, q4-single 6 Dec)") \
  X(PLE_IDS_STALE, Debug, None, Present, 0, "", 0, 1, "A/B only (wrong outputs): DFlash2 verify rows on Qwen4 keep the host's placeholder PLE n-gram ids, as 0.7.0 / 0.7.1 did") \
  X(SPEC_REF, Tool, None, Str, 0, "", -kBig, kBig, "spec_test reference outputs") \
  X(SPEC_STRICT, Tool, None, Flag, 0, "", 0, 1, "spec_test: fail on divergence") \
  X(SPEC_TRACE, Tool, None, Str, 0, "", -kBig, kBig, "spec_test trace file") \
  X(SPLIT_DRAFT, Tool, None, Present, 0, "", 0, 1, "spec_test: chain run with the tree's split") \
  X(TMPDIR, Tool, None, Str, 0, "", -kBig, kBig, "temporary directory") \
  X(TREE_SIM, Tool, None, Str, 0, "", -kBig, kBig, "spec_test tree simulation budgets") \
  X(TREE_SIM_DUMP, Tool, None, Str, 0, "", -kBig, kBig, "spec_test tree simulation dump") \
  X(TREE_SIM_KIDS, Tool, None, Str, 0, "", -kBig, kBig, "spec_test tree simulation kids") \
  X(TREE_SIM_TEMPS, Tool, None, Str, 0, "", -kBig, kBig, "spec_test tree simulation temperatures") \
  X(WEIGHTS_TEST_METALLIB, Tool, None, Str, 0, "", -kBig, kBig, "weights_test metallib") \
  X(WEIGHTS_TEST_VERBOSE, Tool, None, Present, 0, "", 0, 1, "weights_test: keep the children's stderr") \
  X(ANE_H, Tool, None, Atoi, 0, "", -kBig, kBig, "ane_probe: hidden size") \
  X(DS_MM_ALL, Tool, None, Present, 0, "", 0, 1, "ds_mm_test: every shape") \
  X(DS_MM_ONLY, Tool, None, Str, 0, "", -kBig, kBig, "ds_mm_test: one shape by name") \
  X(DS_MM_T, Tool, None, Atoi, 5, "", -kBig, kBig, "ds_mm_test: rows") \
  X(DS_XL_E, Tool, None, Atoi, 64, "", -kBig, kBig, "ds_xl_test: experts") \
  X(DS_XL_NC, Tool, None, Atoi, 40, "", -kBig, kBig, "ds_xl_test: calls") \
  X(DS_XT_E, Tool, None, Atoi, 16, "", -kBig, kBig, "ds_xqmv_test: experts") \
  X(DS_XT_SHARE, Tool, None, Atof, -1, "", -kBig, kBig, "ds_xqmv_test: share of rows on one expert (-1 random)") \
  X(FLEET_N, Tool, None, Atoi, 160, "", -kBig, kBig, "snapgap_test fleet sweep: agents") \
  X(FLEET_PRIME, Tool, None, Atoi, 0, "", -kBig, kBig, "snapgap_test: prime mode") \
  X(FLEET_SNAP_GEN, Tool, None, Str, 0, "", -kBig, kBig, "snapgap_test: SNAP_GEN for the fleet runs") \
  X(FLEET_SWEEP, Tool, None, Present, 0, "", 0, 1, "snapgap_test: fleet sweep") \
  X(FLEET_VERBOSE, Tool, None, Present, 0, "", 0, 1, "snapgap_test: per-turn lines") \
  X(INV_SCEN, Tool, None, Str, 0, "", -kBig, kBig, "inv_dump: scenarios") \
  X(INV_SPILL_DIR, Tool, None, Str, 0, "", -kBig, kBig, "inv_dump: SSD tier directory") \
  X(KB_CONC, Tool, None, Atoi, 0, "", -kBig, kBig, "fn_kbench: concurrent encoder") \
  X(KB_LIB_A, Tool, None, Str, 0, "", -kBig, kBig, "fn_kbench: second metallib") \
  X(KB_M, Tool, None, Atoi, 1, "", -kBig, kBig, "fn_kbench: rows") \
  X(KB_QCMP, Tool, None, Present, 0, "", 0, 1, "fn_kbench: compare two libraries") \
  X(KB_QMVS, Tool, None, Str, 0, "", -kBig, kBig, "fn_kbench: qmvs kernel") \
  X(KB_QMVS_A, Tool, None, Str, 0, "", -kBig, kBig, "fn_kbench: qmvs kernel in library A") \
  X(KB_RLOG, Tool, None, Str, 0, "", -kBig, kBig, "fn_kbench: router logits sigma") \
  X(KB_ROUTER, Tool, None, Str, 0, "", -kBig, kBig, "fn_kbench: router kernel") \
  X(KB_WIDE, Tool, None, Present, 0, "", 0, 1, "fn_kbench: wide-range inputs") \
  X(KO_STEPS, Tool, None, Atoi, 64, "", -kBig, kBig, "ds_gen: steps per knock-out") \
  X(QD_RELM, Tool, None, Flag, 0, "", 0, 1, "qdump: recompute the scored rows' lm_head at M <= 2") \
  X(QD_SEQS, Tool, None, Str, 0, "", -kBig, kBig, "qdump: sequences") \
  X(ASYNC_ONLY, Tool, None, Present, 0, "", 0, 1, "snapgap_test: run only the SPILL_ASYNC tight-pool cases (spillfix)") \
  X(QD_MID, Tool, None, Str, 0, "", -kBig, kBig, "qdump: M:RM splits the history at M ([M, P) in RM-row steps; capflip follow-up emulation)") \
  X(QD_IQ_HIST, Tool, None, Str, 0, "", -kBig, kBig, "qdump: 0|1 sets ATTN_IQ for the history only (the scored tail keeps the preset's value; capfast)") \
  X(QSA_IX_DUMP, Tool, None, Str, 0, "", -kBig, kBig, "qsa_ix_test: dump partials") \
  X(QSA_IX_TIME, Tool, None, Str, 0, "", -kBig, kBig, "qsa_ix_test: timing") \
  X(QSA_IX_TIME_FEW, Tool, None, Present, 0, "", 0, 1, "qsa_ix_test: fewer timing arms") \
  X(SIM_BUDGETS, Tool, None, Str, 0, "", -kBig, kBig, "tree_sim: budgets (12,16)") \
  X(SIM_DECAYS, Tool, None, Str, 0, "", -kBig, kBig, "tree_sim: decays (0)") \
  X(SIM_DEPTHS, Tool, None, Str, 0, "", -kBig, kBig, "tree_sim: depths (15)") \
  X(SIM_KIDS, Tool, None, Str, 0, "", -kBig, kBig, "tree_sim: kids (4)") \
  X(SIM_SLOPES, Tool, None, Str, 0, "", -kBig, kBig, "tree_sim: slopes (0)") \
  X(SIM_TEMPS, Tool, None, Str, 0, "", -kBig, kBig, "tree_sim: temperatures (1,1.5,2)") \
  X(TAIL_NOWS, Tool, None, Present, 0, "", 0, 1, "snapgap_test: control, no tails") \
  X(TAIL_ONLY, Tool, None, Str, 0, "", -kBig, kBig, "snapgap_test: one tail scenario") \
  \
  /* ---- NemoChonk (lane nemochonk, 18 Dec): Mac (nc_server / nc_test) and Spark (nc-spark) share this set; read in models/nemochonk/model.h, tools/nc_*.mm and the Spark port ---- */ \
  X(NC_KV8, Correctness, Approx, Flag, 0, "", 0, 1, "OPT-IN for KV capacity, in no preset (18 Dec, coordinator; same on Mac and Spark): int8 K/V + a scale per position (MQA, one KV head), 12 -> 7.3 KB a token (with NC_IXQ=2: 5.2). FAILS formal D10 (gate/criteria.verdict; R0 = the 4c87db7-line exact, R1 = 3c8651a exact, blocks of 64): median leg at 32k (ratio 1.20, UB 1.42) and image-long (1.11, UB 1.29); 8k passes by the floor; mean / p99 / flip legs pass everywhere (mean KL 0.96-1.16x R1). Spark: 8k / 32k pass, 1,900 chunk-256 panel vs llama.cpp fails the median leg (UB 1.27)") \
  X(NC_IXQ, Correctness, Approx, Atoi, 0, "", 0, 2, "NemoChonk DSA indexer key cache: 0 f32, 1 bf16, 2 int8 + scale. IXQ=2 is an OPT-IN for KV capacity, in no preset (12 -> 8.6 KB a token): FAILS formal D10 on the median leg at 32k (ratio 1.12, UB 1.30); 8k (floor) and image-long (UB 1.12) pass; mean / p99 / flip legs pass. IXQ=1 (bf16 keys, 12 -> 10 KB a token) fails the same leg at 32k (ratio 1.16, UB 1.36), so it is an opt-in too: `fast` = exact for NemoChonk on Mac and Spark") \
  X(NC_W8, Correctness, Approx, Atoi, 0, "", 0, 2, "OPT-IN, in no preset: MXFP8 copies of the bf16 linears for steps of <= 8 rows (1: the checkpoint's 1x32 scales; 2: also GDP / latent with computed scales). FAILS D10: 1,900-token decode KL 0.00285 / 0.00466 vs floor 0.00075 (Mac and Spark agree). Gain: one-row decode 48 -> 62 / 67 tok/s (Studio)") \
  X(NC_MOE_PERPAIR, Correctness, Exact, Flag, 0, "", 0, 1, "NemoChonk: 1 = routed experts per pair everywhere (no grouping); same bits") \
  X(NC_GROUP_MAX, Perf, None, Atoi, 2, "", 0, 1 << 16, "NemoChonk (Mac): group decode rows' experts (ds_xqmv) only in steps of <= this many grouped rows; same bits. +6% one row, -5% at 4-32 agents") \
  X(NC_ROW_MAX, Correctness, Exact, Atoi, 16, "", 8, 32, "NemoChonk (Mac): bf16 linears of 9..N-row steps on the fixed-order row kernel instead of MLX's GEMM (D16 reorder, KL-gated). B=16 254 -> 282 tok/s; 8 = the old route") \
  X(NC_SORT_MIN, Correctness, Exact, Atoi, 17, "", 1, 1 << 30, "NemoChonk (Mac, NAX): steps of >= N rows run routed experts sorted by expert on MLX's gather_qmm (D16 reorder, KL-gated); 4k prefill 1,125 -> 2,919 tok/s") \
  X(NC_SORT_NAX, Perf, None, Flag, 1, "", 0, 1, "NC_SORT_MIN path: 1 NAX gather_qmm, 0 MLX's simdgroup-matrix gather_qmm (slower)") \
  X(NC_GDP_CHUNK, Correctness, Exact, Atoi, 0, "", 0, 84, "NemoChonk (Mac): prefill GDP scan (steps of >= 32 rows, no tape) in the chunked WY form (nc_gdpc_prep: every chunk in parallel; nc_gdpc_scan: chunks in order); value TC * 10 + RS (TC 4 / 8 tokens a chunk, RS 1 / 2 / 4 threadgroups over the value rows), 0 = nc_gdp_scan. A REORDER: D16-gated, opt-in until it passes (lane pf082m)") \
  X(NC_GDP_BLK, Perf, None, Atoi, 108, "108 (lane pf082m, 21 Dec)", 0, 808, "NemoChonk (Mac): prefill GDP scan (steps of >= 32 rows, no tape) on nc_gdp_scan_blk: inputs staged TB tokens at a time, the 64 value rows split over RS threadgroups; value RS * 100 + TB (RS 1/2/4/8, TB 8: the staging fits 32 KB of threadgroup memory), 0 = nc_gdp_scan; same bits (lane pf082m). Default 108: Nano engine prefill (Mac Studio M5 Ultra) 8k 3,474 -> 3,705 tok/s, 32k 3,102 -> 3,286, logits hash identical (pfg-nano-b-4, pfg2-nano); RS 2 / 8 crashed at 8k (not investigated)") \
  X(NC_FUSE, Correctness, Exact, Flag, 1, "", 0, 1, "NemoChonk (Mac): fuse each wide-residual write with the next reads; same bits") \
  X(NC_HEAT, Perf, None, Atoi, 200000, "", 0, 1 << 30, "nc_server / nc_test bench (Mac): a spinning kernel on a second queue (N iterations a dispatch) while a request round ran in the last 50 ms, so the GPU clock stays up between light steps; same bits; 0 off. Default 200000 in nc_server (nc_test bench: opt-in). the 512 GB Mac Studio, one-row decode, wall plug, decode window: 41.0 -> 51.6 tok/s (+26%), 95.6 -> 115.4 W, 0.428 -> 0.447 tok/J (+4.5%); served single request (1,244 tokens, 2 runs each): 38.1 -> 44.0 tok/s (+15.5%), tok/J 0.443 / 0.488 -> 0.439 / 0.493 (neutral); idle after a request 12.3-12.6 W with heat, 11.8-12.7 W without (it stops)") \
  X(NC_MOE_MMA, Correctness, Exact, Flag, 1, "", 0, 1, "NemoChonk (Spark): prefill-row routed experts on the tensor cores (k_xmma: bf16 mma of the exactly dequantised MXFP4 weights, f32 sums in another order; a reorder, KL-gated). 0 = per-pair GEMV") \
  X(NC_MOE_MMA_MIN, Perf, None, Atoi, 160, "", 0, 1 << 30, "NemoChonk (Spark): the fewest prefill-row expert pairs in a step that use NC_MOE_MMA") \
  X(NC_MOE_MMA_DECODE_MIN, Correctness, Exact, Atoi, 160, "", 0, 1 << 30, "NemoChonk (Spark): a step whose decode rows carry at least this many expert pairs (160 = 16 decoders) runs them on the tensor-core experts too (k_xmma: a reorder, through the formal D10 gate 18 Dec; never in a verify step); 0 = decode rows always on the per-pair arithmetic") \
  X(NC_SKINNY_MAX, Perf, None, Atoi, 0, "", 0, 128, "NemoChonk (Spark, opt-in): bf16 linears of 9..N-row steps on gemm_bf16_skinny (weights streamed once, split-K tensor cores; a reorder, +2-8% benchb); 0 = off") \
  X(NC_SEL_HG, Perf, None, Atoi, 4, "", 0, 8, "NemoChonk sparse-attention prefill (nc_attn_sel) runs 2 / 4 / 8 heads a threadgroup (0 or 1 = one a threadgroup, the 0.8.1 kernel), loading each selected K / V row once for all of them (MQA); per head the same arithmetic in the same order: same bits (pf082m, 22 Dec: pfprof 32k +8.6% Nano, +8.8% Flash; served --ref MATCH; 8 is slower, it spills)") \
  X(NC_IX_TILE, Perf, None, Flag, 1, "", 0, 1, "NemoChonk (Mac + Spark): tiled DSA indexer scoring (Mac nc_ix_score_t, Spark k_ix_score_t: each key read once per 16 rows; k_ix_score's arithmetic spelled out, byte-identical since 19 Dec); 0 = k_ix_score. 128k prefill with NC_IX_RADIX: 618 -> 872 tok/s (nc_check bench, DGX Spark)") \
  X(NC_IX_RADIX, Perf, None, Flag, 1, "", 0, 1, "NemoChonk (Mac + Spark): the DSA indexer's top-k threshold by an 8-bit radix select (4 passes over a row's scores instead of 32 bisection passes); the same threshold and keys; 0 = bisection") \
  X(NC_XMMA_MT, Perf, None, Atoi, 4, "", 1, 4, "NemoChonk (Spark): k_xmma tiles of 16 x N pairs of one expert (1, 2 or 4); each dequantised weight slice serves N row groups; every row's mma sequence unchanged") \
  X(NC_MOE_GROUP_ALL, Experiment, None, Flag, 0, "", 0, 1, "NemoChonk (Spark, test): also group prefill-row experts by expert on the GEMV path (no gain on CUDA)") \
  X(NC_ATTN_HG, Perf, None, Atoi, 4, "", 1, 16, "NemoChonk (Spark): query heads per attention block; each K/V row is read once per group, bit-identical (1 = one head per block)") \
  X(NC_SYNC, Debug, None, Flag, 0, "", 0, 1, "NemoChonk (Spark, debug): synchronise after every kernel to locate a CUDA error") \
  X(NC_BENCH_NOFILL, Tool, None, Flag, 0, "", 0, 1, "nc_test benchb: skip the prefill (cache values are zeros). NOT for MoE A/Bs: empty contexts concentrate routing on a few experts and overstate grouped / sorted expert gains (18 Dec: +29-35% no-fill vs +6-12% filled and +7-10% served)") \
  X(NC_SNAP_SYS, Perf, None, Atoi, 4096, "", 0, 1 << 30, "nc_server (NemoChonk): a leading system prompt of >= N tokens gets a prefill chunk boundary and a state snapshot at its end, so a prompt with the same system prompt and a different question (a document pack after its warm) resumes there; slots holding one are reused last; no snapshot when the chunk ending there would have under 17 rows. 0 = off. Prompts with shorter system prompts are computed as before; longer ones split their prefill at the boundary (a reorder: replies resumed and cold are byte-identical)") \
  X(NC_PF_SHORT, Perf, None, Atoi, 32768, "", 0, 1 << 30, "nc_server (NemoChonk): requests with at most N prompt tokens left to prefill take a round's prefill budget first, fewest left first; longer ones follow in arrival order (host only: same bits per request; one request alone is unchanged). 0 = arrival order for all (0.8.0)") \
  X(NC_PF_IDLE, Perf, None, Atoi, -1, "-1 auto: 8192 on Macs with 192 GB or more, else 2048", -1, 1 << 20, "nc_server (NemoChonk): prefill rows in a round with no request decoding (larger chunks read the routed experts' weights fewer times; rows compute the same in any chunk size); 0 = prefill_rows. 8192 costs ~5.7 GiB more scratch on Nano (59.5 -> 65.2 GiB allocated) for +7-10% served prefill on a Mac Studio M5 Ultra (Nano 4k-128k 3,173 / 3,198 / 2,980 / 2,085 -> 3,499 / 3,516 / 3,243 / 2,228 tok/s with NC_GDP_BLK 108; Flash +5-9%), lane pf082m") \
  X(NC_PF_FLOOR, Perf, None, Atoi, 128, "", 1, 1 << 20, "nc_server (NemoChonk), NC_PF_SHORT: the oldest longer prefill still gets this many rows a round while short ones go first (no starvation)") \
  X(NC_KEEPALIVE_S, Perf, None, Atoi, 30, "", 0, 1 << 20, "nc_server (NemoChonk): a request still prefilling gets a keepalive event every N s, so the front end's INFERD_EVENT_TIMEOUT never abandons a long cold prompt; 0 = none (0.8.0)") \
  X(NC_STEP_LOG, Debug, None, Atoi, 0, "", 0, 1 << 30, "nc_server: every N plain rounds, the mean wall ms a round split into outside / plan / step (GPU) / token handling; same bits") \
  X(NC_SPLIT_AT, Tool, None, Atoi, 0, "", 0, 1 << 30, "nc_test / nc_check logits: an extra prefill chunk boundary at this position (the split nc_server makes at a long system prompt's end, NC_SNAP_SYS), for the split-vs-unsplit KL gate; 0 = none") \
  X(PFPROF_DUMP, Tool, None, Str, 0, "", -kBig, kBig, "nc_test pfprof (lane pf082m): file for every step's last-row logits (fp32) of the last rep") \
  X(NC_STRIDE, Tool, None, Atoi, 1, "", 1, 1 << 16, "nc_test / nc_check logits: write every Nth position's logits") \
  X(NC_DECODE_TAIL, Tool, None, Atoi, 0, "", 0, 1 << 30, "nc_test / nc_check logits: run the last N positions as one-row decode steps") \
  X(NC_VISION_BF16, Frontend, None, Flag, 0, "", 0, 1, "NemoChonk vision tower in bf16 compute (does NOT hold parity: adapter cosine 0.975 vs 0.9995; Spark: torch tower in bf16)") \
  X(NC_VISION_WSTORE, Frontend, None, Str, 0, "", -kBig, kBig, "NemoChonk vision (Mac): f32 = store the tower's weights as f32 copies; default bf16 storage upcast per matmul (same numbers, 3.1 vs 6.2 GiB)") \
  X(NC_VISION_F32_LAYERS, Frontend, None, Str, 0, "", -kBig, kBig, "NemoChonk vision (test): with NC_VISION_BF16, tower layers kept in f32") \
  X(NC_VISION_STATS, Frontend, None, Flag, 0, "", 0, 1, "NemoChonk vision (test): print per-layer activation maxima") \
  X(NC_VISION_PATCH_BUDGET, Frontend, None, Atoi, 12100, "", 1, 1 << 30, "NemoChonk vision (Spark front end, vision_torch.py): patches per tower pass; images are batched under it, attention per image") \
  X(INFERD_NC_THINK_OFF, Frontend, None, Str, 0, "", -kBig, kBig, "NemoChonk profile: low = thinking-off is plain effort low (default: effort low + an empty [THINK][/THINK])") \
  X(INFERD_NC_THINK_HISTORY, Frontend, None, Int, 0, "", 0, 1, "NemoChonk profile, thinking off: 1 = the empty [THINK][/THINK] is shown before earlier replies too, so a next turn continues the cached tokens") \
  X(INFERD_GLIMMER_EFFORT, Frontend, None, Str, 0, "", -kBig, kBig, "Muse Glimmer profile: reasoning_effort when a request names none (low / medium / high / xhigh; default medium, not the template's xhigh)") \
  \
  /* ---- read by frontend/serve.py and run.sh (registered for the unknown-knob check) ---- */ \
  X(INFERD_API_KEY, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_EQUIVALENT, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") \
  X(INFERD_EVENT_QUEUE, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_CLIENT_STALL, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_EVENT_TIMEOUT, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_GEN_SNAP, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_HOST, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_IMAGE_DECODE, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_IMAGE_DECODE_TIMEOUT, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_IMAGE_FILES, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_IMAGE_MAX_COUNT, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_IMAGE_REQ_BYTES, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_IMAGE_REQ_PIXELS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_IMAGE_URLS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_LOGS, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") \
  X(INFERD_MACOS, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") X(INFERD_MAX_BODY_MB, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MAX_CONTEXT_MB, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MAX_CONTEXTS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MAX_INFLIGHT, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MAX_INFLIGHT_MB, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MAX_MESSAGES, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MAX_MODEL_LEN, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MAX_N, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MAX_OUTPUT_TOKENS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MAX_PREPROCESS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MAX_PROMPT_CHARS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MAX_PROMPT_TOKENS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MAX_SESSIONS, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_MODEL_NAMES, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_MODELS, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") \
  X(INFERD_PREPROCESS_WAIT, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_RAM_GB, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") \
  X(INFERD_RETRY_AFTER, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_RUN_DIR, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") \
  X(INFERD_SESSION_TTL, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_STRICT_MODEL, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_TOKCACHE_MB, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_TRUST_REQUEST_CHAT_TEMPLATE, Frontend, None, Str, 0, "", -kBig, kBig, "front end") \
  X(INFERD_URL, Frontend, None, Str, 0, "", -kBig, kBig, "front end") X(INFERD_VENV, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh") \
  X(INFERD_CONFIG, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh: the config file (default ~/.config/inferd/config): NAME=value knob lines, under the environment") \
  X(INFERD_CHIP, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh: the chip name for the drafter table (default: sysctl machdep.cpu.brand_string, e.g. Apple M5 Pro); tests set it") \
  /* ---- registered 19 Dec (knob_lint check 5): read by the front end / run.sh / install.sh, so the engine no longer warns "not a known knob (ignored)" when they are set ---- */ \
  X(INFERD_API_KEYS_FILE, Frontend, None, Str, 0, "", -kBig, kBig, "front end: scoped API keys file (mode 600)") X(INFERD_AUDIT_LOG, Frontend, None, Str, 0, "", -kBig, kBig, "front end: per-request audit log (on with a keys file; 0 off; or a file)") \
  X(INFERD_AUDIO_MAX_COUNT, Frontend, None, Str, 0, "", -kBig, kBig, "front end: audio clips per request (default 8)") X(INFERD_GEN_IDS, Frontend, None, Str, 0, "", -kBig, kBig, "front end: earlier assistant turns re-enter as the engine's own ids") \
  X(INFERD_LAZY_EMBEDS, Frontend, None, Str, 0, "", -kBig, kBig, "front end: image rows sent only when the engine asks (0 off)") X(INFERD_SSE_KEEPALIVE, Frontend, None, Str, 0, "", -kBig, kBig, "front end: SSE keep-alive seconds (default 15; 0 off)") X(INFERD_THINKING_ANSWER_MIN, Frontend, None, Str, 0, "", -kBig, kBig, "front end: thinking_budget keeps at least this many tokens after the cut for the answer (default 1024)") \
  X(INFERD_STALL_LOG, Frontend, None, Str, 0, "", -kBig, kBig, "front end: log a request whose first event took this many seconds (default 10; 0 off)") X(INFERD_TAIL_TRIM, Frontend, None, Str, 0, "", -kBig, kBig, "front end: the tail-whitespace flag (0 off)") \
  X(INFERD_VISION_FEATURE_CACHE_MIB, Frontend, None, Str, 0, "", -kBig, kBig, "front end: vision feature cache (MiB, default 256)") X(VISION_RETRY_S, Frontend, None, Str, 0, "", -kBig, kBig, "front end: vision tower retry interval after the back-off (s, default 300)") \
  X(INK_VISION_F32, Frontend, None, Str, 0, "", -kBig, kBig, "front end (checks only): the Inkling vision tower in f32") X(INFERD_CACHE, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh: cache directory (GGUF views)") \
  X(INFERD_METAL_GIB, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh: override the Metal GPU budget used for sizing (GiB)") X(INFERD_OVER_BUDGET, Frontend, None, Str, 0, "", -kBig, kBig, "run.sh: start a model over this Mac's budget anyway (= --over-budget)") \
  X(INFERD_ANY_PYTHON, Frontend, None, Str, 0, "", -kBig, kBig, "install.sh: accept a Python other than 3.12") X(INFERD_UNPINNED, Frontend, None, Str, 0, "", -kBig, kBig, "install.sh: the repository's current main instead of the pinned release") \
  /* ---- opt-in MongrelKV binary page loading (disabled by default; fail closed) ---- */ \
  X(INFERD_MONGREL_KV_DIR, Frontend, None, Str, 0, "", -kBig, kBig, "opt-in MongrelKV allowed directories (colon-separated; empty = disabled)") \
  X(INFERD_MONGREL_KV_EXPECTED_BASE_FP, Frontend, None, Str, 0, "", -kBig, kBig, "required 64-hex base_fingerprint vo_basis_sha256 for MongrelKV manifests") \
  X(INFERD_MONGREL_KV_EXPECTED_SYS_SHA, Frontend, None, Str, 0, "", -kBig, kBig, "required 64-hex system_prompt_sha256 for MongrelKV manifests") \
  X(INFERD_MONGREL_KV_HMAC_KEY_ENV, Frontend, None, Str, 0, "", -kBig, kBig, "env var holding HMAC-SHA256 key for MongrelKV manifests") \
  X(INFERD_MONGREL_KV_HMAC_KEY_FILE, Frontend, None, Str, 0, "", -kBig, kBig, "path to 0600 file holding HMAC-SHA256 key for MongrelKV manifests") \
  X(INFERD_MONGREL_KV_REQUIRE_MANIFEST, Frontend, None, Flag, 0, "", 0, 1, "require a verified .manifest.json sidecar on every MongrelKV page") \
  X(INFERD_MONGREL_KV_REQUIRE_CHECKSUM, Frontend, None, Flag, 0, "", 0, 1, "require a verified combined .raw plus page checksum on every MongrelKV manifest") \
  X(INFERD_MONGREL_KV_REQUIRE_SYS_SHA, Frontend, None, Flag, 0, "", 0, 1, "require manifest system_prompt_sha256 binding on every MongrelKV request") \
  X(INFERD_MONGREL_KV_REQUIRE_BASE_FP, Frontend, None, Flag, 0, "", 0, 1, "require manifest base_fingerprint binding on every MongrelKV request") \
  X(INFERD_MONGREL_KV_STRICT_BOLT, Frontend, None, Flag, 0, "", 0, 1, "enforce strict Bolt E4B sparse geometry on MKKV pages") \
  X(MONGRELKV_CONFORMANCE_DIR, Tool, None, Str, 0, "", -kBig, kBig, "path to canonical MongrelKV conformance directory for host tests")
// clang-format on

enum class K : uint16_t {
#define KN_ENUM(n, ...) n,
  INFERD_KNOBS(KN_ENUM)
#undef KN_ENUM
      kCount
};
inline constexpr Def kDefs[] = {
#define KN_DEF(n, c, o, p, d, r, lo, hi, h) {#n, Cls::c, Opt::o, Parse::p, (double)(d), r, (double)(lo), (double)(hi), h},
    INFERD_KNOBS(KN_DEF)
#undef KN_DEF
};
constexpr size_t kN = (size_t)K::kCount;
static_assert(sizeof(kDefs) / sizeof(kDefs[0]) == kN);
inline const Def& def(K k) { return kDefs[(size_t)k]; }
// The ActQAT rule (above): default 0, no context-dependent default, a Correctness knob.
constexpr bool act_qat_ok() {
  for (size_t j = 0; j < kN; j++)
    if (kDefs[j].opt == Opt::ActQAT && (kDefs[j].dflt != 0 || kDefs[j].rule[0] || kDefs[j].cls != Cls::Correctness))
      return false;
  return true;
}
static_assert(act_qat_ok(), "an ActQAT knob must default to 0 with no rule (exact = no activation quantisation)");

// What a run resolved: 0 never read, 1 read as a string, 2 resolved to `v`, 3 resolved from a reader-supplied default.
struct Seen {
  std::atomic<uint8_t> how{0};
  std::atomic<double> v{0};
};
inline Seen g_seen[kN];
inline std::string g_program = "tool";   // "inferd" for the server (CB_SPLIT's default)
inline std::string g_preset = "exact";
inline std::set<std::string> g_from_preset;  // knobs the preset layer set
inline bool g_print = false;

inline void note(K k, double v, bool ctx = false) {
  g_seen[(size_t)k].v.store(v, std::memory_order_relaxed);
  g_seen[(size_t)k].how.store(ctx ? 3 : 2, std::memory_order_relaxed);
}
inline const char* env(K k) { return getenv(def(k).name); }

// ---- accessors: each is exactly one of the old idioms ----
// raw(): getenv. set(): getenv != nullptr (an override check).
inline const char* raw(K k) {
  uint8_t z = 0;
  g_seen[(size_t)k].how.compare_exchange_strong(z, 1, std::memory_order_relaxed);
  return env(k);
}
// Indirect secret-env lookup (e.g. INFERD_MONGREL_KV_HMAC_KEY_ENV): validates POSIX identifier syntax so all getenv
// calls remain centralized in src/core/config.h (tools/knob_lint.py).
inline const char* secret_env(const char* name) {
  if (!name || !*name) return nullptr;
  const auto is_lead = [](unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_'; };
  const auto is_cont = [&](unsigned char c) { return is_lead(c) || (c >= '0' && c <= '9'); };
  if (!is_lead(static_cast<unsigned char>(name[0]))) return nullptr;
  for (size_t i = 1; name[i]; ++i) if (!is_cont(static_cast<unsigned char>(name[i]))) return nullptr;
  return getenv(name);
}
inline bool set(K k) { return raw(k) != nullptr; }
// Set by the user (environment), not by the preset layer: for meta-options that turn on knobs a preset
// set to 0.
inline bool user_set(K k) { return set(k) && !g_from_preset.count(def(k).name); }
// i(): getenv ? atoi : default.
inline int i(K k, int dflt, bool ctx = true) {
  const char* v = env(k);
  const int r = v ? atoi(v) : dflt;
  note(k, r, !v && ctx);
  return r;
}
inline int i(K k) { return i(k, (int)def(k).dflt, false); }
// on(): getenv ? atoi != 0 : default (covers `getenv && atoi` with default 0 and `!getenv || atoi` with default 1).
inline bool on(K k, bool dflt, bool ctx = true) {
  const char* v = env(k);
  const bool r = v ? atoi(v) != 0 : dflt;
  note(k, r, !v && ctx);
  return r;
}
inline bool on(K k) { return on(k, def(k).dflt != 0, false); }
// f(): getenv ? atof : default.
inline double f(K k, double dflt, bool ctx = true) {
  const char* v = env(k);
  const double r = v ? atof(v) : dflt;
  note(k, r, !v && ctx);
  return r;
}
inline double f(K k) { return f(k, def(k).dflt, false); }
// present(): set to anything (even 0) turns it on.
inline bool present(K k) {
  const bool r = env(k) != nullptr;
  note(k, r);
  return r;
}
// strict(): the R03 range-checked parse (env_knob); exit on a bad value. Range from the registry unless given.
inline long long strict(K k, long long dflt, long long lo, long long hi, bool ctx = true) {
  const char* v = env(k);
  const long long r = v ? knob_int(def(k).name, v, lo, hi) : dflt;
  note(k, (double)r, !v && ctx);
  return r;
}
inline long long strict(K k, long long dflt) { return strict(k, dflt, (long long)def(k).lo, (long long)def(k).hi); }
inline long long strict(K k) { return strict(k, (long long)def(k).dflt, (long long)def(k).lo, (long long)def(k).hi, false); }
inline double strictf(K k, double dflt, bool ctx = true) {
  const char* v = env(k);
  const double r = v ? knob_num(def(k).name, v, def(k).lo, def(k).hi) : dflt;
  note(k, r, !v && ctx);
  return r;
}
inline double strictf(K k) { return strictf(k, def(k).dflt, false); }
// text(): the value as given, or the registry default as text (spill content ids keep their exact strings).
inline std::string text(K k, const char* dflt) {
  const char* v = raw(k);
  return v ? v : dflt;
}

inline bool is_server() { return g_program == "inferd"; }

// ---- presets ----
struct PresetSet { const char* knob; const char* value; };
// exact (the default since 21 Nov, user decision "exact by default, no exceptions"): every Approx option off (01 §7.1,
// 04 §2.1). Model-defined sparsity stays as the model has it.
inline const std::vector<PresetSet>& preset_exact() {
  static const std::vector<PresetSet> p = {
      {"KV8", "0"}, {"KV4", "0"}, {"ATTN_IQ", "0"}, {"W4A8", "0"}, {"QA8", "0"}, {"PF8", "0"}, {"MOE_QA8", "0"},
      {"STATE_BF16", "0"}, {"ANE_UNITS", "0"}, {"QSA_DENSE", "0"},
      {"FN_ALLOW_LONG", "0"}, {"DS_A8", "0"}, {"DS_A8D", "0"}, {"DS_CED", "0"}, {"DS_REPLAY", "0"}, {"DS_ATTN_NAX", "0"},
      {"FN_ATTN_P16", "0"}, {"FN_ROUTER_BF16", "0"}, {"INK_W8", "0"}, {"QA8_W8", "0"}, {"GG_A8", "0"}};
  return p;
}
// fast (user decision 21 Nov): exact plus only the options with no measurable cost on the machine class, which are
// KV8 and ATTN_IQ, the same on every class. KV8 and ATTN_IQ are left to their registry defaults (on) and model rules
// (KV8 stays off for Gemma-4, where it has a cost; ATTN_IQ off under KV4). Every int8-activation path (W4A8, QA8,
// MOE_QA8, PF8, ANE_UNITS, DS_A8 / DS_A8D) is a separately named opt-in with its cost in the registry
// row, in no preset. DeepSeek V4.1: DS_REPLAY=1 (decoder SWA bounded replay; KL below the exact-class attention
// envelope, results/ds-replay-2026-11-28).
inline const std::vector<PresetSet>& preset_fast() {
  static const std::vector<PresetSet> p = {
      {"KV4", "0"}, {"W4A8", "0"}, {"QA8", "0"}, {"PF8", "0"}, {"MOE_QA8", "0"},
      {"STATE_BF16", "0"}, {"ANE_UNITS", "0"}, {"QSA_DENSE", "0"}, {"FN_ALLOW_LONG", "0"},
      {"DS_A8", "0"}, {"DS_A8D", "0"}, {"DS_CED", "0"}, {"DS_REPLAY", "1"}, {"DS_ATTN_NAX", "0"},
      {"FN_ATTN_P16", "0"}, {"FN_ROUTER_BF16", "0"},
      {"INK_W8", "2"},  // Inkling: the 8-bit head only (D10 passes at ~0 cost); INK_W8=3 (+ attention projections) is a named opt-in
      // Qwen4-35B-A3B: W8A8 prefill GEMMs on its 8-bit dense linears (formal D10 PASS in bf16 KV and KV8, M5 Pro Q4_K_M,
      // lane pf082m D15; M6 prefill +8.0%, M5 Pro +6.7%); the engine applies it to Qwen4 only (LinearOps::qa8w8_on)
      {"QA8_W8", "1"}};
  return p;
}
// legacy: the defaults before 21 Nov (0.4.4's set: KV8, ATTN_IQ, W4A8, QA8 and PF8 by their old auto rules, MOE_QA8,
// the ANE split by its machine rule). For comparing with older numbers and byte baselines only (the gate maps a
// baseline's preset-less `fast` runs to it).
inline const std::vector<PresetSet>& preset_legacy() {
  static const std::vector<PresetSet> p = {
      {"W4A8", "1"}, {"QA8", "-1"}, {"PF8", "-1"}, {"MOE_QA8", "1"}, {"ANE_UNITS", "-1"}, {"FN_ATTN_P16", "1"},
      {"FN_ROUTER_BF16", "1"}};
  return p;
}
// ane (q27-single session 6; EXPERIMENTAL, not advertised until a D10 runs on the M6's own ANE): exact everywhere except the Neural Engine FFN split in
// prefill steps of >= 512 rows with rotated W8A8 gate/up (the faster and closer of the two passing settings); units by
// GPU (ANE_UNITS=-2): 32 on M6-class GPUs (<= 12 cores), none elsewhere (M5 Pro: 32 loses, 12 / 16 fail D10).
// Cost (27B, D10 vs fp32 R0, M5 Pro ANE, 12 seqs x 512 positions at c2048): KL mean 0.00642 vs exact 0.00519, mean D
// +0.00111 [-0.00063, +0.00400], 1 material flip: inside the R1 band (W8A16 +0.00134, 2 flips; 33 units fail).
// Gain: M6 8k prefill at 1024-row steps 425 tok/s vs 337 for the best exact step (+26%), served 16k +25%. The D10 was
// run on the M5 Pro's ANE (the M6 has no room for R0); counts 12 / 16 fail it there, so the margin is thin. Cost on 32 GB: the 1024-row step's scratch leaves 1.9 GiB of KV instead of
// 3.0 (bf16). Tuned for the 27B (34 units of 512 channels). run.sh gives it 1024-row steps on 32 GB Macs.
inline const std::vector<PresetSet>& preset_ane() {
  static const std::vector<PresetSet> p = [] {
    std::vector<PresetSet> v;
    for (const PresetSet& x : preset_exact()) if (std::string(x.knob) != "ANE_UNITS") v.push_back(x);
    v.push_back({"ANE_UNITS", "-2"});  // the preset's rule: 32 units on M6-class GPUs, else off (ane_split.h)
    v.push_back({"ANE_A8", "1"});
    return v;
  }();
  return p;
}
inline const std::vector<PresetSet>* preset_layer(const std::string& n) {
  return n == "exact" ? &preset_exact() : n == "fast" ? &preset_fast() : n == "legacy" ? &preset_legacy()
       : n == "ane" ? &preset_ane() : nullptr;
}
// One line for logs: the preset and what it turns on.
inline const char* preset_summary(const std::string& n) {
  return n == "exact" ? "every approximation off: bf16 KV, bf16 activations (--preset fast or KV8=1 for 8-bit KV, ~2x the KV tokens)"
       : n == "fast" ? "exact + KV8 + ATTN_IQ, Inkling's 8-bit head, DeepSeek's bounded replay, Qwen4-35B-A3B's W8A8 prefill GEMMs (other int8-activation paths are separate opt-ins)"
       : n == "ane" ? "EXPERIMENTAL (not advertised until a D10 on the M6's own ANE): exact + the Neural Engine FFN split (W8A8; 32 units on M6-class GPUs, off elsewhere) in prefill steps >= 512 rows: an approximation (D10 inside the R1 band), opt-in"
       : n == "legacy" ? "the pre-21-Nov defaults (KV8, ATTN_IQ, W4A8, QA8 / PF8 auto, MOE_QA8, ANE rule): comparisons only"
       : "";
}

inline int find(const std::string& name) {
  for (size_t j = 0; j < kN; j++)
    if (name == kDefs[j].name) return (int)j;
  return -1;
}
inline const char* cls_name(Cls c) {
  static const char* n[] = {"correctness", "ops", "perf", "debug", "experiment", "tool", "frontend"};
  return n[(int)c];
}
inline const char* opt_name(Opt o) {
  static const char* n[] = {"-", "exact", "approx", "drafter-only", "model-defined", "act-qat"};
  return n[(int)o];
}

// A value as the reader would parse it, as text ("" when it would not parse for a strict knob).
inline std::string fmt_num(double x) {
  char b[64];
  if (x == std::floor(x) && std::fabs(x) < 1e15) snprintf(b, sizeof b, "%lld", (long long)x);
  else snprintf(b, sizeof b, "%g", x);
  return b;
}
inline std::string value_text(size_t j, std::string* source = nullptr) {
  const Def& d = kDefs[j];
  const char* e = getenv(d.name);
  const uint8_t how = g_seen[j].how.load(std::memory_order_relaxed);
  auto src = [&](const char* s) { if (source) *source = s; };
  if (how >= 2) {
    src(e ? (g_from_preset.count(d.name) ? "preset" : "env") : how == 3 ? "resolved" : "default");
    const double v = g_seen[j].v.load(std::memory_order_relaxed);
    return fmt_num(v);
  }
  if (e) {
    src(g_from_preset.count(d.name) ? "preset" : "env");
    switch (d.parse) {
      case Parse::Str: return e;
      case Parse::Present: return "1";
      case Parse::Flag: return atoi(e) != 0 ? "1" : "0";
      case Parse::Atoi: return fmt_num(atoi(e));
      case Parse::Atof: return fmt_num(atof(e));
      case Parse::Int: case Parse::Num: {
        char* end = nullptr;
        const double x = strtod(e, &end);
        return *e && !*end ? fmt_num(x) : std::string("invalid:") + e;
      }
    }
  }
  if (*d.rule) { src("auto"); return "auto"; }
  src("default");
  if (d.parse == Parse::Str) return "-";
  return fmt_num(d.dflt);
}

// FNV-1a over name=value of every Correctness knob, in registry order: names the numerics of a run (logs, spill
// geometry and the gate's dumps from P3 on).
inline std::string correctness_hash() {
  uint64_t h = 1469598103934665603ull;
  for (size_t j = 0; j < kN; j++) {
    if (kDefs[j].cls != Cls::Correctness) continue;
    const std::string s = std::string(kDefs[j].name) + "=" + value_text(j) + ";";
    for (unsigned char c : s) { h ^= c; h *= 1099511628211ull; }
  }
  char b[20];
  snprintf(b, sizeof b, "%016llx", (unsigned long long)h);
  return b;
}

// Every knob: name, value, source (default / resolved / auto / env / preset), class, option kind, doc.
// "auto" = a context-dependent default the run never needed (its rule follows in the doc column).
inline void print_config(FILE* o = stdout) {
  fprintf(o, "# inferd config: program %s, preset %s, %zu knobs\n", g_program.c_str(), g_preset.c_str(), kN);
  fprintf(o, "# correctness_hash %s\n", correctness_hash().c_str());
  fprintf(o, "# name\tvalue\tsource\tclass\toption\tdoc\n");
  for (size_t j = 0; j < kN; j++) {
    const Def& d = kDefs[j];
    std::string src;
    const std::string v = value_text(j, &src);
    fprintf(o, "%s\t%s\t%s\t%s\t%s\t%s%s%s%s\n", d.name, v.c_str(), src.c_str(), cls_name(d.cls), opt_name(d.opt), d.help,
            *d.rule ? " [default: " : "", d.rule, *d.rule ? "]" : "");
  }
}
// ---- the landing class, owners and per-preset values (knob registry Q1, 28 Nov) ----
// Landing class: what changing the knob's value (or its default) does to served bits, i.e. which gate a default change
// takes (refactor/phaseb/land.sh): same-bits (host-only byte legs), bit-changing (many-position KL + re-taken
// references), tooling (tools / front end only), experimental (Debug / Experiment: never a default). A Perf / Ops knob
// is same-bits only when a byte comparison was recorded for it (kSameBits below, with its doc or LOG saying so); every
// other Perf / Ops knob is "bit-changing?": not proven, so the gate treats it as bit-changing.
enum class Bits : uint8_t { Same, Changing, Unproven, Tooling, Experimental };
inline const char* bits_name(Bits b) {
  static const char* n[] = {"same-bits", "bit-changing", "bit-changing?", "tooling", "experimental"};
  return n[(int)b];
}
// Perf / Ops knobs with recorded identical bits (doc: "same bits", "byte-identical", "bytes identical", "no bits
// change"; host knobs that touch no arithmetic). Add a knob here only with the evidence in its doc.
inline const std::set<std::string>& same_bits_set() {
  static const std::set<std::string> s = {
      "INK_GGV1", "INK_GGV_PM", "INK_GMIX", "INK_LEVELS", "DS_ROWS_U", "DS_ROWS_R1", "DS_WOA8", "DS_ROWS_MC",
      "DS_ROWS_NC", "DS_XQMV_MR", "DS_DEC_PHASES", "DS_DRAFT_PHASES", "DS_ENGRAM_ASYNC", "QMM_BM16", "WXA16T_V",
      "WXA16T_64", "WXA16T_STILE", "QMMT_ADD", "QMMT_BM", "QMMT_SWZ", "QMMT_GLU", "QMMT_BN", "MOE_OGQ", "QSA_UG2",
      "QSA_IX_HPT", "FN_STILE", "FN_NARROW_RW", "FN_NARROW_RW_N", "FN_NARROW_RW2", "FN_NARROW_RW2_N",
      "FN_NATIVE_DEC", "GDN_TREE_NOPF", "MOE_ROUTER_ROWS",
      "SNAP_KEEP_GAP", "SNAP_KEEP_PE", "SPILL_ASYNC",
      // host knobs that touch no arithmetic: install, wire limits, the preset / table switches, loader and residency
      "INFERD_HOME", "INFERD_PRESET", "INFERD_KNOBS", "INFERD_MAX_LINE_MIB", "INFERD_INBOX_MIB", "INFERD_OUT_MIB",
      "INFERD_OUT_STALL_S", "INFERD_NOCACHE", "RESIDENCY", "WARMUP", "PRETOUCH", "SPILL_DIR", "SPILL_GIB",
      "SPILL_PERSIST", "SPILL_FREE_PCT", "SPILL_FREE_FLOOR_GIB", "SNAP_TTL_H", "SNAP_PIN_TTL_H", "SNAP_FOREIGN_DAYS",
      "SNAP_SWEEP_S", "DS_ENGRAM_MMAP", "DS_ENGRAM_RESIDENT", "DS_NO_PREFETCH"};
  return s;
}
inline Bits bits_of(size_t j) {
  const Def& d = kDefs[j];
  switch (d.cls) {
    case Cls::Tool: case Cls::Frontend: return Bits::Tooling;
    case Cls::Debug: case Cls::Experiment: return Bits::Experimental;
    case Cls::Correctness: return Bits::Changing;
    default: return same_bits_set().count(d.name) ? Bits::Same : Bits::Unproven;
  }
}
// Owning model(s), by name prefix (the registry's naming rule); `all` = read on the shared paths (core scheduler,
// linear routes, Qwen35 host) whatever the model.
inline std::string models_of(size_t j) {
  const std::string n = kDefs[j].name;
  auto pre = [&](const char* p) { return n.rfind(p, 0) == 0; };
  if (kDefs[j].cls == Cls::Frontend) return "front end";
  if (pre("INK_")) return "inkling";
  if (pre("DS_") || n == "KO_STEPS") return "deepseek";
  if (pre("LMQA_")) return "deepseek";
  if (pre("FN_") || pre("QSA") || pre("HC_") || pre("KB_")) return "flash-next";
  if (pre("ANE_") || pre("WXA16") || pre("QMMT_") || n == "KV4" || n == "KV4_ROT") return "qwen dense";
  if (pre("MOE_")) return "qwen moe, flash-next";
  if (pre("MTP_")) return "flash-next, qwen4-35b";
  if (n == "DRAFT_AUTO_AGENTS" || n == "DRAFT_AUTO_MAX_AGENTS" || n == "DRAFT_CHOICE") return "qwen4-35b (run.sh)";
  if (pre("DRAFT") || pre("SPEC_") || pre("TREE") || pre("COPY_") || n == "RING8") return "qwen dense (dflash2)";
  return "all";
}
// A knob's value under a preset before any model rule: the preset layer's value, else the registry default; a trailing
// `*` marks a default with a model / machine / launch rule (the doc's [default: ...] says which).
inline std::string preset_value(size_t j, const std::string& preset) {
  const Def& d = kDefs[j];
  if (const std::vector<PresetSet>* l = preset_layer(preset))
    for (const PresetSet& s : *l)
      if (d.name == std::string(s.knob)) return s.value;
  if (d.parse == Parse::Str) return *d.rule ? "*" : "-";
  return fmt_num(d.dflt) + (*d.rule ? "*" : "");
}
inline bool presets_differ(size_t j) {
  const std::string e = preset_value(j, "exact");
  return preset_value(j, "fast") != e || preset_value(j, "legacy") != e || preset_value(j, "ane") != e;
}

// --knobs / INFERD_KNOBS=1: the whole table, tab-separated (no model needed; values are those after the preset layer,
// before any model rule; `value` / `source` as --print-config gives them at this point).
inline void print_knobs(FILE* o = stdout) {
  fprintf(o, "# inferd knobs: program %s, preset %s, %zu knobs (* = the default has a model / machine rule)\n",
          g_program.c_str(), g_preset.c_str(), kN);
  fprintf(o, "# name\tclass\tlanding\tmodels\tdefault\texact\tfast\tlegacy\tane\tvalue\tsource\tdoc\n");
  for (size_t j = 0; j < kN; j++) {
    const Def& d = kDefs[j];
    std::string src;
    const std::string v = value_text(j, &src);
    const std::string df = d.parse == Parse::Str ? (*d.rule ? "*" : "-") : fmt_num(d.dflt) + (*d.rule ? "*" : "");
    fprintf(o, "%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s%s%s%s\n", d.name, cls_name(d.cls),
            bits_name(bits_of(j)), models_of(j).c_str(), df.c_str(), preset_value(j, "exact").c_str(),
            preset_value(j, "fast").c_str(), preset_value(j, "legacy").c_str(), preset_value(j, "ane").c_str(),
            v.c_str(), src.c_str(), d.help, *d.rule ? " [default: " : "", d.rule, *d.rule ? "]" : "");
  }
}

// The start-up block (servers): one line naming what the preset changes against `exact` (or, under exact, what `fast`
// would change), one line with every engine knob the environment sets (tool / front-end knobs left out). A log then says which numerics a run used.
inline void print_startup(FILE* o, const char* who) {
  std::string diff;
  const std::string other = g_preset == "exact" ? "fast" : g_preset;
  int nd = 0;
  for (size_t j = 0; j < kN; j++) {
    const std::string e = preset_value(j, "exact"), p = preset_value(j, other);
    if (e == p) continue;
    nd++;
    diff += std::string(" ") + kDefs[j].name + "=" + p + " (exact " + e + ")";
  }
  if (g_preset == "exact")
    fprintf(o, "%s: knobs: preset exact; `--preset fast` would set%s\n", who, nd ? diff.c_str() : " nothing");
  else
    fprintf(o, "%s: knobs: preset %s differs from exact in %d knob(s):%s\n", who, g_preset.c_str(), nd, diff.c_str());
  std::string envs;
  int ne = 0;
  for (size_t j = 0; j < kN; j++) {
    const char* e = getenv(kDefs[j].name);
    if (!e || g_from_preset.count(kDefs[j].name) || bits_of(j) == Bits::Tooling) continue;  // tools / front end: not numerics
    ne++;
    envs += std::string(" ") + kDefs[j].name + "=" + e + " [" + bits_name(bits_of(j)) + "]";
  }
  fprintf(o, "%s: knobs: %d set in the environment:%s (--knobs prints the table; docs/KNOBS.md)\n", who, ne,
          ne ? envs.c_str() : " none");
  fflush(o);
}

// docs/KNOBS.md (registry_test --markdown): where the presets differ, then every knob by class.
inline std::string md_cell(std::string s, size_t cap = 0) {
  if (cap && s.size() > cap) {
    size_t c = cap;
    while (c > 0 && (s[c] & 0xC0) == 0x80) c--;  // do not cut a UTF-8 sequence
    s = s.substr(0, c) + "...";
  }
  std::string r;
  for (char c : s) {
    if (c == '|') r += "\\|";
    else if (c == '\n') r += ' ';
    else r += c;
  }
  return r;
}
inline void print_markdown(FILE* o) {
  size_t nb[5] = {};
  for (size_t j = 0; j < kN; j++) nb[(int)bits_of(j)]++;
  fprintf(o, "# inferd knobs\n\nGenerated from the knob registry (`engine/src/core/config.h`) by `build/registry_test --markdown`; "
             "do not edit by hand (`tools/knob_lint.py` fails when this file is stale). %zu knobs: %zu same-bits, %zu "
             "bit-changing, %zu bit-changing? (not proven same-bits: the gate treats them as bit-changing), %zu "
             "experimental, %zu tooling.\n\n",
          kN, nb[0], nb[1], nb[2], nb[4], nb[3]);
  fprintf(o, "Values are those after the preset layer and before any model rule; `*` = the default has a model / "
             "machine / launch rule (see the doc). `--knobs` (or `INFERD_KNOBS=1`) prints the same table from a binary; "
             "`--print-config` prints the values a loaded server resolved.\n\n");
  fprintf(o, "## Where the presets differ\n\nEverything not listed here is the same under `exact`, `fast`, `legacy` and "
             "`ane`. `registry_test` fails if `fast` differs from `exact` in a knob outside its reviewed list.\n\n");
  fprintf(o, "| knob | exact | fast | legacy | ane | landing | models | doc |\n|---|---|---|---|---|---|---|---|\n");
  for (size_t j = 0; j < kN; j++) {
    if (!presets_differ(j)) continue;
    fprintf(o, "| `%s` | %s | %s | %s | %s | %s | %s | %s |\n", kDefs[j].name, preset_value(j, "exact").c_str(),
            preset_value(j, "fast").c_str(), preset_value(j, "legacy").c_str(), preset_value(j, "ane").c_str(),
            bits_name(bits_of(j)), models_of(j).c_str(), md_cell(kDefs[j].help, 220).c_str());
  }
  static const Cls order[] = {Cls::Correctness, Cls::Perf, Cls::Ops, Cls::Debug, Cls::Experiment, Cls::Tool, Cls::Frontend};
  for (Cls c : order) {
    size_t n = 0;
    for (size_t j = 0; j < kN; j++) n += kDefs[j].cls == c;
    fprintf(o, "\n## %s (%zu)\n\n| knob | landing | models | default | exact | fast | legacy | doc |\n"
               "|---|---|---|---|---|---|---|---|\n", cls_name(c), n);
    for (size_t j = 0; j < kN; j++) {
      const Def& d = kDefs[j];
      if (d.cls != c) continue;
      const std::string df = d.parse == Parse::Str ? (*d.rule ? "*" : "-") : fmt_num(d.dflt) + (*d.rule ? "*" : "");
      std::string doc = d.help;
      if (*d.rule) doc += std::string(" [default: ") + d.rule + "]";
      fprintf(o, "| `%s` | %s | %s | %s | %s | %s | %s | %s |\n", d.name, bits_name(bits_of(j)), models_of(j).c_str(),
              md_cell(df).c_str(), md_cell(preset_value(j, "exact")).c_str(), md_cell(preset_value(j, "fast")).c_str(),
              md_cell(preset_value(j, "legacy")).c_str(), md_cell(doc, 300).c_str());
    }
  }
}

inline void print_if_requested() {
  if (!g_print) return;
  print_config(stdout);
  fflush(stdout);
  exit(0);
}

// Environment names that look like knobs but are not registered (a typo silently did nothing): a warning per name.
inline void warn_unknown() {
  std::set<std::string> prefixes;
  for (size_t j = 0; j < kN; j++) {
    const std::string n = kDefs[j].name;
    const size_t u = n.find('_');
    if (u != std::string::npos && u > 0) prefixes.insert(n.substr(0, u));
  }
  prefixes.erase("NO");  // NO_NAX_ATTN; NO_PROXY and friends are not ours
  for (char** e = environ; e && *e; e++) {
    const std::string kv = *e;
    const size_t eq = kv.find('=');
    const std::string n = kv.substr(0, eq);
    if (find(n) >= 0) continue;
    const size_t u = n.find('_');
    if (u == std::string::npos || !prefixes.count(n.substr(0, u))) continue;
    fprintf(stderr, "inferd: warning: %s is not a known knob (ignored; --print-config lists them)\n", n.c_str());
  }
}
// Values that the reader will parse leniently (atoi/atof) but that are not clean numbers or lie outside the registered
// range: a warning, since the old parse stays (P2 changes no behaviour). Strict knobs exit when read, as before.
inline void warn_values() {
  for (size_t j = 0; j < kN; j++) {
    const Def& d = kDefs[j];
    const char* e = getenv(d.name);
    if (!e || (d.parse != Parse::Atoi && d.parse != Parse::Flag && d.parse != Parse::Atof)) continue;
    char* end = nullptr;
    const double x = strtod(e, &end);
    if (!*e || *end || (d.parse != Parse::Atof && x != std::floor(x)))
      fprintf(stderr, "inferd: warning: %s=%s is not a clean %s; read as %s\n", d.name, e,
              d.parse == Parse::Atof ? "number" : "integer", d.parse == Parse::Atof ? fmt_num(atof(e)).c_str() : fmt_num(atoi(e)).c_str());
    else if (x < d.lo || x > d.hi)
      fprintf(stderr, "inferd: warning: %s=%s is outside [%s, %s]\n", d.name, e, fmt_num(d.lo).c_str(), fmt_num(d.hi).c_str());
  }
}

// Called first in main(): takes --print-config, --knobs and --preset NAME (or --preset=NAME) out of argv, applies the preset
// layer, and warns about unknown knob names and malformed values. `program` is "inferd" for the server.
inline void init(int& argc, char** argv, const char* program) {
  g_program = program;
  const char* pe = getenv("INFERD_PRESET");
  std::string preset = pe && *pe ? pe : "exact";
  bool knobs = false;
  int w = 1;
  for (int r = 1; r < argc; r++) {
    const std::string a = argv[r];
    if (a == "--print-config") { g_print = true; continue; }
    if (a == "--knobs") { knobs = true; continue; }
    if (a == "--preset" && r + 1 < argc) { preset = argv[++r]; continue; }
    if (a.rfind("--preset=", 0) == 0) { preset = a.substr(9); continue; }
    // --quant keep|a4|a8|<bits> (loaders lane): LOAD_QUANT for this run (the command line wins over the environment)
    if ((a == "--quant" && r + 1 < argc) || a.rfind("--quant=", 0) == 0) {
      std::string v = a == "--quant" ? argv[++r] : a.substr(8);
      if (v == "keep") v = "0";
      else if (v.size() > 1 && v[0] == 'a') v = v.substr(1);
      knob_int("--quant", v.c_str(), 0, 8);
      setenv("LOAD_QUANT", v.c_str(), 1);
      continue;
    }
    argv[w++] = argv[r];
  }
  argc = w;
  argv[argc] = nullptr;
  const std::vector<PresetSet>* layer = preset_layer(preset);
  if (!layer) { fprintf(stderr, "inferd: unknown preset %s (exact, fast, ane or legacy)\n", preset.c_str()); exit(1); }
  g_preset = preset;
  for (auto& s : *layer)
    if (!getenv(s.knob)) { setenv(s.knob, s.value, 0); g_from_preset.insert(s.knob); }
  warn_unknown();
  warn_values();
  // --knobs / INFERD_KNOBS=1 (Q1, 28 Nov): the table after the preset layer, then exit (no model, no GPU)
  if (knobs || on(K::INFERD_KNOBS, false)) {
    print_knobs(stdout);
    fflush(stdout);
    exit(0);
  }
}

// MTP=1 or DRAFT=mtp: the start loads the checkpoint's MTP head (mtp.*) as its drafter when the checkpoint has one.
// The one decision for both the model config (models/qwen35/config.h) and the conversion cache (weights.h finish_conv),
// so a cache entry is judged by the same rule that decides what the loader reads.
inline bool mtp_head_wanted() {
  const char* dr = raw(K::DRAFT);
  return on(K::MTP) || (dr && std::string(dr) == "mtp");
}

}  // namespace knob
using KN = knob::K;  // in code: knob::i(KN::KV8). (A global K clashes with Foundation's generics.)
