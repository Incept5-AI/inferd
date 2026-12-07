# engine/gate: the gate harness (refactor steps P3 and P4)

This directory is one place for:
- proving that a refactor step changed no bits;
- proving that the default preset is as faithful to the checkpoint as mlx_lm is.

It is plain Python (stdlib, numpy, and scipy for the G-test) plus three harness binaries that are built from this tree.
References run in their own venvs. Background and rationale: `refactor/PLAN.md` (§3 P3/P4), `refactor/04-quality.md` §2,
and `refactor/03-weights-exec-config.md` §4.

```text
gate/
  gate.py          CLI: freeze, check --bytes, logits, refs, tokens, quality, invariance, notice
  criteria.py      per-position metrics, band, tau, block bootstrap, top-K coarse KL, the exact-pass rule
  refcache.py      reference cache: <checkpoint id>/<tokens sha>/<kind>/ with meta.json
  presets.py       engine environments (exact, fast = --preset fast, legacy = the pre-21-Nov defaults, one option at a time);
                   pre-21-Nov baselines' preset-less `fast` runs are checked under INFERD_PRESET=legacy
  refs/            reference adapters, moved in unchanged (shims stay at tools/):
                   ref_logits.py, tie_check.py, glm_ref.py, glm_ref_stream.py, dsv41_ref.py (+README),
                   ref_glm5f.py, ref_hy4.py, ref_dump.py (per-position R0/R1), make_tokens.py, fetch_texts.sh,
                   lastref.py (new: ref_logits' inline reference as a file)
  tools/           qdump.mm, inv_dump.mm, spec_gtest.mm, build.sh (./build.sh calls it) -> build/
  tests/test_gate.py   host tests (no GPU); GATE_QB=<quality-baseline dir> adds the table reproduction
```

Machines:
- **Laptop:** builds and correctness only.
- **Test Macs:** one model-loading process at a time (two large models at once can exhaust unified memory); wrap it
  in `tools/guard.sh`.

## The byte gate: `freeze` and `check --bytes`

Every no-behaviour-change step must pass this gate.

```zsh
gate.py freeze --model M --out BASE --tokens long.txt --short short.txt [--qb-tokens qb.txt --qdump-paths c1,v8,c256,c2048 \
    --qdump-seqs 1,6,10] [--inv 3,2048,256,1,64] [--draft D] --presets exact,fast --cb-split 0,16 [--keep]
gate.py check --bytes --baseline BASE --model M [--draft D] [--only exact.cb16]
```

**What a freeze records.** It writes `BASE/manifest.json` with one entry per run. Each entry holds:
- the run's tool and argv (`decode_test check`, `qdump`, `inv_dump`, `spec_test`);
- its env (preset knobs plus `CB_SPLIT`);
- the sha256 of each output.

The manifest also records:
- the token files, copied into the baseline;
- the machine class, OS and build hashes;
- the checkpoint id.

**What a check does.** It re-runs every recorded run and compares the hashes. If any run differs, it exits with
status 1. With `--keep`, the freeze also stores the dumps. A later difference is then located: the first differing
element and the largest |diff|.

**Environment isolation.** Every engine knob that the sources read is removed from the child environment (the list
comes from a grep for getenv/env_knob, and is stored in the manifest). A run therefore sees exactly the env it recorded,
whatever the caller's shell sets.

**CB_SPLIT coverage.** The server encodes with `CB_SPLIT=16`: it commits a command buffer every 16 layers. The tools
default to one buffer per step. The gate runs both settings and reports whether they gave the same bytes.

`release_gate.sh` now also:
- runs logits at both settings against one cached mlx_lm reference;
- checks that kernels which copy third-party code are named in NOTICE (`gate.py notice`).

**What the gate does not do.** It does not read P0's dumps directly, because those were made by P0's own scripts.
To gate against P0 on a machine, run `freeze` once on the P0 build (the merged main commit) on that machine. Then
`check --bytes` every step against that freeze. Byte identity is promised on the same machine class only.

## The reference cache: `refs`

```zsh
gate.py refs make --model M --tokens T --kind tail:r0 --py ~/.venvs/gate/bin/python   # computed once, reused
gate.py refs path|verify|pack --model M --tokens T --kind KIND
gate.py refs import --model M --tokens T --kind last:glm --file ref.bin --note "20 Nov reference"
```

**Kinds.**

| kind | what it holds |
|---|---|
| `last:mlx_lm` | last-position logits, ref_logits' own computation |
| `last:glm`, `last:glm+dense` | GLM references |
| `last:glm_stream[+dense\|+router_f32]` | layer-streamed GLM references |
| `last:glm5f` | GLM-5.3-Flash reference |
| `last:hy4` | Hy4 reference; needs `HY4_REF_SRC`, the transformers HYV4Flash files, which are not vendored |
| `tail:r0` | fp32 oracle at every tail position, with `MLX_ENABLE_TF32=0` |
| `tail:r1`, `tail:r1c<N>`, `tail:r1tf0` | mlx_lm, the band members |

**How entries are keyed.**
- The checkpoint id is sha256 over:
  - `config.json`;
  - the index;
  - every safetensors file's size and JSON header.

  It changes when the layout changes; `--full-hash` also hashes the data.
- The token-set key is the first 16 hex digits of the token file's sha256.

**What `meta.json` records:** the adapter's sha256, package versions, argv, host, seconds, and the sha256 of each
file.

**Big models.** `refs pack` keeps R0 as top-K plus tail mass. `criteria.coarse_kl` gives a lower bound of the full KL
from that form, and it is exact when K = V (tested).

**DeepSeek.** `dsv41_ref.py` writes its own `.npz`, so its logits come in through `refs import`.

## Per-position quality: `quality` (the 20 Nov quality-baseline method, folded in)

```zsh
gate.py tokens --model M --out qb.txt --set qb --T 2560          # make_tokens.py: 12 seqs, prose/code/math/chat
# the qb set is pinned: when seqs 0-2 and 6-11 match a stored set in tokens/qb/ (qwen35, qwen38, gemma4), that file is
# written instead, because seqs 3-5 come from the interpreter's stdlib and the installed mlx (--no-pin keeps the fresh set)
gate.py quality run --model M --tokens qb.txt --out Q --refs r0,r1,r1c512 --paths c1,v8,c256,c2048 \
    [--cfgs "v8=exact fast w4a8"] [--repeat exact:c2048] [--drop-dumps]
gate.py quality summarize --tokens qb.txt --out Q                # CPU only, from the per-position .npz
gate.py quality reproduce-qb --qb results/quality-baseline-2026-11-20
```

**Paths and configs.** They come from `presets.py`, the same definitions as the quality baseline's `qlib.sh`.

**What qdump does.**
- It writes the logits of every tail position.
- In the `c1` path, two sequences advance per step (M = 2, qmv4), so `c1` is real decode. The release gate's
  "chunk 1" is M = 4, which was W4A8 under the old defaults (`legacy`).

**Outputs.** `summary-<path>.md` holds the 20 Nov table, then the P4 verdict section. `quality.json` holds every
statistic.

**Reproduction.** `reproduce-qb` re-derives the four 27B tables byte for byte from the study's stored `.npz` files,
and passes.

## Metrics (criteria.py)

**Per position.** Computed with fp64 log-softmax over the full vocabulary:
- `KL(R0 || x)`;
- R0's top-1 and the candidate's top-1;
- R0's margin between the two;
- the NLL of the true next token for both;
- cosine, kept for continuity only.

**Per run.**
- KL: mean, median, p99 and max.
- Top-1 flips, and material flips. A flip is material when R0's margin there exceeds τ. τ is the 99th percentile of
  R0's margin where R1 flips.
- dNLL.
- D = KL(x) − KL(R1) per position. Its mean gets a 95% block-bootstrap interval over sequences (10⁴ resamples).
- The ratio of the median KL to R1's median KL, with a bootstrap interval. The median of D is also reported.

**Against the exact path.** Each option run also gets dKL and dNLL against the engine's exact run on the same path.

## The exact-pass rule (proposal for decision D10)

### Why 04's rule needs replacing

04 §2.1 proposed: the upper bound of mean D ≤ 0.1 × KL(R1), and material flips ≤ R1's. On the 20 Nov 27B data (12
sequences × 512 positions) that rule fails the engine's exact path at c1 and v8:
- c1: upper bound +0.0037 against a bound of 0.00053;
- v8: upper bound +0.0009.

It also fails kv8 at c1, v8 and c2048.

The cause is that a handful of end-of-turn positions dominate every mean:
- R1's own KL reaches 9.5 at one position;
- R1's band members move the mean by −0.0016.

At this n, a bound tied to the mean measures those few positions, not the engine.

### The proposed rule

`criteria.RULE`; `verdict()` applies it. **Exact passes** when all four checks hold:
1. **Median.** The bootstrap upper bound of median KL(x) / median KL(R1) is ≤ 1.25. **Floor** (`median_floor`, 22 Nov):
   when the bootstrap upper bound of the arm's own median KL is ≤ 5e-5 nats, the point ratio ≤ 1.25 is enough
   (the verdict records `median_by_floor`). Below it see "The median floor".
2. **Mean.** The upper bound of mean D is ≤ 1.0 × mean KL(R1). The candidate's mean distance is therefore never more
   than twice R1's, with 95% confidence.
3. **Tail.** KL p99 is ≤ 1.25 × the largest p99 in the band.
4. **Material flips.** The count is ≤ the 99% Poisson quantile at the band's largest count. The rate is scaled to n,
   with a floor of 1; at 6,144 positions the cap is 4.

### On the 27B (from `reproduce-qb`; band = R1, R1 chunk 512, R1 chunk 2048)

| run | median ratio [95%] | mean D [95%] | p99 | material flips (cap 4) | 0.1×KL(R1) rule | proposed |
|---|---|---|---|---|---|---|
| R1 chunk 512 (band) | 0.908 [0.778, 1.028] | −0.00158 [−0.00422, −0.00006] | 0.029 | 1 | pass | pass |
| exact c1 | 0.938 [0.831, 1.068] | +0.00065 [−0.00154, +0.00368] | 0.029 | 2 | **FAIL** | pass |
| exact v8 | 0.868 [0.723, 1.015] | +0.00020 [−0.00043, +0.00088] | 0.035 | 2 | **FAIL** | pass |
| exact c256 / c2048 | 0.838 / 0.833 | −0.00030 / −0.00057 | 0.028 / 0.024 | 2 / 2 | pass | pass |
| kv8 v8 / c2048 | 0.908 [.., 1.152] / 0.983 [.., 1.221] | +0.00031 / −0.00017 | 0.039 / 0.027 | 2 / 2 | FAIL / FAIL | pass |
| kv8iq v8 | 0.959 [.., 1.199] | −0.00148 | 0.028 | 1 | pass | pass |
| w4a8 v8 | 1.928 [1.429, 2.379] | +0.01150 [+0.00194, +0.02658] | 0.107 | 6 | FAIL | **FAIL** on all four checks |
| qa8 c256 / c2048 | 2.598 [2.256, ..] / 2.215 [1.927, ..] | +0.0122 / +0.0154 | 0.114 / 0.095 | 5 / 7 | FAIL | **FAIL** on all four |
| fast v8 / c256 / c2048 | 2.504 / 2.512 / 2.193 (lower bounds ≥ 1.93) | +0.0064 / +0.0128 / +0.0123 | 0.093–0.106 | 5–8 | FAIL | **FAIL** on all four |

**How cleanly it separates.** Everything exact-class passes: exact, flip, the repeat runs and the R1 band members.
Every int8-activation path fails each of the four checks on its own. The median check has the widest gap:
- every in-band run has an upper bound ≤ 1.221;
- every int8-activation run has a lower bound ≥ 1.429.

**Caveats.**
- KV8 and ATTN_IQ pass, which matches the study's "no detectable cost at 2.5k". They stay approximations by
  construction (04 §1.1), so they are still kept out of `exact`.
- The rule is calibrated on one model and 12 sequences. P7 should check it on the 4B/9B/35B data, at 24+ sequences
  per domain.

**Check on a second model.** Qwen3.5-4B 4-bit on a Mac mini M6 32 GB: 12 × 512 positions, band = R1 and R1 chunk 512
(`refactor-gate-2026-11-20`).
- `exact` passes on all four paths, with median ratio upper bounds of 0.93–0.97. Its mean D upper bound is < 0 on
  c1, v8 and c2048: closer to R0 than mlx_lm, which is the "more exact than R1" claim.
- KV8 passes. ATTN_IQ gives the same numbers as KV8 on this model.
- `fast`, W4A8 and QA8 fail the median, mean and p99 checks. Their median ratio lower bounds are ≥ 1.93.
- The old rule fails KV8 at v8 and c256. It passes exact here, because the 4B has no end-of-turn spikes: R1's KL max
  is 0.13, against 9.5 on the 27B.

### The median floor (22 Nov, D10 amendment)

**Why.** On `ink8k0` (Inkling 2, 512 positions of one 8k sequence, a Mac mini M5 Pro) the decode arm c1 failed D10 on the
median leg alone: median 2.31e-5 against R1's 2.47e-5, point ratio 0.93, upper bound 1.29. Its mean, p99 and flips
pass. A 512-position set cannot show a median ratio ≤ 1.25 with 95% confidence (the interval is [0.61, 1.29] for an
arm R1-like at every other leg), and at a median of 2.5e-5 nats the difference is immaterial. The medians are not
at a rounding floor: rounding R0's own logits to bf16 costs a median KL of 6e-7 there.

**The rule.** The median leg passes when the ratio's upper bound is ≤ 1.25, or when the point ratio is ≤ 1.25 *and*
the upper bound of the arm's median KL is ≤ 5e-5 nats (about 0.005% of perplexity per token). The floor never passes
an arm whose measured median is worse than 1.25 × R1's; it only waives the confidence requirement below 5e-5.
It is drawn after the other statistics, so every pre-floor number is unchanged.

**Why 5e-5.** It is below 1.25 × R1's median on every 12 × 512 set (smallest R1 median: the 9B 8-bit, 6.6e-5),
so it cannot bind there. The lowest median of any arm that fails the median leg against a real R1 is 1.76e-4
(9B 8-bit W4A8 v8; point ratio 2.65), 3.5× above it.

**Checked** against every stored D10 run with per-position data (379 verdicts: the qb sets of P0 on the Mac minis and
a Mac Studio M5 Ultra 256 GB, the 20 Nov 27B baseline, the 27B tail:r0 runs, the Inkling sets, GLM-5.3 wide / l8 / ms4 / long16k):
one overall verdict changes, `ink8k0` c1 (fail → pass). `ink8k0` c1024
now passes the median leg but still fails on the mean (one position at KL 0.926). Every known-approximate arm
(`fast`, W4A8, QA8, PF8, `INK_W8=1/3`, ANE 33 units) keeps its verdict. The alternatives were rejected on the same
data:
- a paired median of D: passes 57 failing runs, `fast` and W4A8 among them;
- a ratio with a floored denominator (1e-4): passes runs at medians near 1e-4, such as the 27B on the M4 Pro;
- a floor at 5% of R1's mean: passes Gemma `fast` and W4A8 v8;
- R1's 52.5th percentile as the bound: passes Gemma W4A8.

**Absolute floors.** The old floors stay as a bug tripwire, in `logits` and in the release gate. Since 20 Nov 2026
those floors are KL + top-1 only, by the coordinator's decision. Cosine is printed beside them for information; the
27B-calibrated cos floors failed Qwen3.5-4B at cos 0.95–0.99, with KL ≤ 0.0006 and the same top-1.
`ref_logits.py --cos-gate` restores the cosine failure condition.

## Invariance: `invariance`

```zsh
gate.py invariance run --model M --tokens qb.txt --seq 3 --P 2048 --H 256 --R 1 --N 64 --presets exact,fast --cb-split 0,16
gate.py invariance batch --model M --tokens qb.txt --preset exact --groups 1,8   # needs cached tail:r0 and tail:r1
gate.py invariance gtest --N 100000 [--salt 1]                                  # no model
```

**`run` (built from `tools/inv_dump.mm`).** It drives `Qwen35` and `SpillTier` the way the scheduler does. It needs no
engine hook. It requires byte-identical tail logits against `base` for these scenarios:

| scenario | what it checks |
|---|---|
| `base2` | run-to-run |
| `requeue` | slot reuse after another sequence, plus `reset_slot`; this is the preemption requeue |
| `layout` | scattered KV pages from a 4× pool |
| `snapshot` | `encode_copy_slot` to a snapshot slot, zeroing, then restoring to another slot |
| `spill` | `SpillTier::spill`, overwriting the blocks, `lookup` + `load` into fresh blocks and a fresh slot |

It also reports whether `base` matches across CB_SPLIT settings.

**`batch`: batch composition is within the band.** It runs the decode path alone (G = 1) and with G − 1 other
sequences in the same steps. Each run is scored against R0 by the exact-pass rule.

**`gtest`: speculative sampling against `src/core/sampling.h`.** It uses `spec_sample_test`'s rows, cases and kernels at
10⁵ draws. Cells with expected count < 5 are pooled. A case passes at p > 0.01. A draw outside the support, or handed
to the host, fails it.

## Not done here

| item | why, or when |
|---|---|
| Spark's `check` adapter | Out of scope (PLAN §3, S1) |
| `gate.py submit` to the queue | The queue job scripts call gate.py directly |
| `costs/<model>.json`, cards | P7/P8 |
