# Presets: exact and fast

A preset is a named set of numerical choices. Pick one per server; everything else (scheduling, caching, the API) is
the same under both.

| | **exact** (default) | **fast** |
|---|---|---|
| What it promises | The checkpoint's own numerics: bf16 activations, bf16 KV cache, full-precision recurrent state. Drafts are always verified by the model: a drafted reply equals plain decoding token for token except at near-tie positions (byte-identical for some models, and not held for Qwen4-35B-A3B: see the per-model list below). | Measured-cost approximations that buy capacity or speed, each one checked against `exact` on many positions before it joined the preset. |
| KV cache | bf16 | 8-bit (values + a scale per slot and head): about twice the tokens in the same memory |
| Typical use | quality-sensitive work, evaluations, reproducibility | many agents on a memory-bound machine |

**What `fast` adds, per model (Mac):** 8-bit KV and int8 queries in verify attention (all models; Gemma-4 keeps bf16
KV because its measured cost was higher); Inkling 2 Mini also uses 8-bit copies of its output head for decode; DeepSeek V4.1 Flash on a Mac Studio uses
bounded replay of its decoder window on long prompt ends.

**What `fast` means on a Spark:** 8-bit KV and a bf16 recurrent state (27B and 35B, plus fp8 attention on the 27B);
Flash-Next also an 8-bit output head; Inkling 8-bit attention and head copies. **DeepSeek V4.1 on Spark has one
preset** with exact-class kernels (bf16 activations, fp32 accumulation, no extra quantization).

**On a Spark, for many concurrent Inkling agents, use `fast`** (about 2.3x exact at 64 agents); `exact` there trails
vLLM from 8 agents.

**Select it:** Mac `INFERD_PRESET=fast ./run.sh start ...` (`exact` is the default; `run.sh start --dry-run` prints
what was resolved). Spark: see [SPARK.md](SPARK.md#presets).

**Upgrading from 0.4.x:** the default is now `exact` (bf16 KV), which holds about half the KV tokens of 0.4.x's
8-bit KV in the same memory. Use `fast` for 0.4.x-like capacity, or `legacy` for 0.4.x behaviour exactly.

**`legacy`** (Mac): the 0.4.x settings (8-bit KV, int8 activations and the other pre-preset defaults), kept selectable
with `INFERD_PRESET=legacy` so earlier measurements can be reproduced; some benchmark rows were measured with it and
say so.

**Not in any preset** (opt-in by name, with a stated cost): load-time quantisation (`--quant a8|a4`, see
[LOADING.md](LOADING.md)), 4-bit KV (`KV4=1`), int8 activations (`W4A8=1`), the Neural Engine prefill split
(`INFERD_PRESET=ane`, experimental). `backends/metal/docs/KNOBS.md` lists every setting, its default under each preset and
whether it can change output bits.

**Drafting and exactness, per model.** Drafts are always verified by the target model, so drafting never changes
which tokens are acceptable. Under `exact`:
- Mac: Inkling 2 Mini (DSpark) is byte-identical with and without drafting. Qwen3.8-27B (DFlash2) matches plain decoding
  token for token except at near-tie positions (logit gaps under 0.5), which the release gate checks on every machine;
  byte-exact row invariance for the dense 27B is opt-in, not the default. Flash-Next (MTP) and Qwen3.6-35B-A3B can also
  differ at near-tie positions.
- Spark engine: Qwen3.8-27B, Qwen3.6-35B-A3B and Inkling 2 Mini are byte-identical with and without drafting (the
  Spark engine's own measured guarantee). Qwen4-35B-A3B and Flash-Next are not: a drafted step reaches the same
  recurrent state by a different rounding, the logits move by about one logit on most positions, and a greedy reply
  can leave the plain one wherever the top two tokens are that close (12 of 24 test replies for Qwen4-35B-A3B FP8;
  margins at the first difference 0 to 2.25 logits, so not all under 0.5). Both paths are equally close to the bf16
  original (KL 0.011-0.012).
- Any model under `fast` can differ from undrafted decoding at near-tie positions.
- Mac, Qwen4-35B-A3B (the MTP head or DFlash2): drafted greedy replies can differ from plain ones (12 of 24 test
  prompts with the MTP head, UD-IQ4_XS, one stream; the margins at those positions were not measured). Drafting gives
  the same replies whether the n-gram (PLE) table is in memory or on the SSD (24 of 24). `MTP=0` or `--draft none`
  serves plain decoding.
- Drafted replies are not reproducible run to run while `SPEC_AUTO` is on (the default): it picks the draft block from
  measured timings, and a different block gives near-tie positions a different outcome. `SPEC_AUTO=0` makes drafted
  replies repeat exactly across restarts; undrafted replies always do.

**What "exact" does not promise:** bit-identical text across different batch sizes for every model. Inkling 2 Mini,
DeepSeek V4.1 Flash routes steps by row class by default, so a reply is the same whether it
runs alone or beside others. For Qwen3.8-27B and Flash-Next that routing is opt-in (it costs 17-25% throughput); by
default a reply under heavy concurrency can differ from the same request alone in the last bits (both are the model's
output at full precision, not an approximation).
Qwen4-35B-A3B has no such routing on either platform: under concurrency a greedy reply can differ from the same request
alone wherever the top two tokens are close, with drafting on or off and in either preset, because a larger batch
rounds the same sums differently. Switching drafting off therefore does not make replies repeat under load; it only
costs throughput. On the DGX Spark, drafting adds a second effect: up to 8 decoding sequences the draft depth adapts
per step, above that it is fixed at 2 (`DRAFT_DEEP_N`, `DRAFT_WIDE_DEPTH`; `DRAFT_ADAPT=0` fixes the depth at any load,
which does not make replies repeat either), and a drafted reply can differ from a plain one (above). Neither changes which answers the model considers likely; a
choice that flips between runs was a near tie. To see how close a decision is, request `logprobs` / `top_logprobs` on
the answer token.
