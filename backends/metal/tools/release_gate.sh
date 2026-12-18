#!/bin/zsh
# release_gate.sh MODEL [DRAFT]: the hardware gate for a release candidate on one Mac (2026-11-03; 2026-11-04 Codex
# review R04/R08). Run from engine/ after ./build.sh, with no other model process on the machine. Steps, each must pass:
#   1. host tests (grammar, json, spill, weights), spec_sample_test (the GPU speculative sampler's top-K and accept /
#      resample distribution vs src/core/sampling.h, no model), gqmm_test (the sorted-MoE chain and the
#      gathered qmm this GPU routes to vs fp64, no model; 2026-11-21, the M1-M4 35B-A3B bug), the front-end tests (hardening, structured output, tools, streaming,
#      image decoder, vision) and the logits-gate fixtures (compare must FAIL on deliberately bad logits)
#   2. decode_test check at chunks 1, 24, 256 and 1536 on 4 prompts of 2,048 tokens vs the mlx_lm reference
#      (ref_logits.py compare: finite logits, top-1 (explicit bf16 near-ties only) and KL <= 0.03 on the real-text
#      sequences 1-3 at this length (0.01 for <= 48-token prompts), KL <= 0.05 on the repetitive sequence 0. Cosine
#      (floors 0.995 / 0.999 / 0.99) is reported for information only since 2026-11-20: the floors were 27B-calibrated
#      and failed Qwen3.5-4B at cos 0.95-0.99 with KL <= 0.0006 and the same top-1; --cos-gate restores them). 256 and 1536 rows reach the
#      large-M prefill kernels the macOS 26 target broke (build.sh); 24-token prompts never did.
#      Each chunk runs twice: with one command buffer per step (CB_SPLIT=0, the tools' default) and with the server's
#      encoding (CB_SPLIT=16: a buffer committed every 16 layers), which the gate never ran before 2026-11-20 (P3); the
#      log notes whether the two gave the same bytes. "Chunk 1" advances the 4 sequences together, so its steps are
#      M = 4 rows (W4A8 under the old defaults, `--preset legacy`; bf16 under the default `exact`), not single-row decode: gate/gate.py quality's c1 path (2 sequences
#      per step, qmv4) is the decode path. The mlx_lm reference is computed once (gate/refs/lastref.py, the same
#      computation `ref_logits.py compare` runs inline) and every chunk is compared with `compare-bin`.
#   3. decode_test bench 1,16,64 at 2048 (recorded; compare with the previous release by hand). Skipped, with a note,
#      when Metal's GPU budget is under 40 GiB (64 x 2048 does not fit there).
#   4. spec_test: speculative output equals plain decode (with DRAFT), on the short prompts. spec_test exits 3 on a
#      divergence (SPEC_STRICT=1); the gate then runs tools/tie_check.py on its outputs and passes only when every
#      diverging sequence among 1-3 is a near-tie: reference (mlx_lm) logit gap <= TIE_MAX (0.5, docs/TESTING.md
#      section 2.2) between the plain and the speculative token at the first differing position. Sequence 0 ("The
#      quick brown fox..." repeated) is reported but not judged (TIE_IGNORE=0): after ~69 generated tokens it
#      sits on a 1.5-logit choice that flips with kernel shape alone (one decode row agrees with the reference; 5, 16
#      or 93 rows in the last step flip it), with KV8=0, and between Macs (M4 Max, M6), without the drafter, so a
#      divergence there says nothing about speculation. TIE_IGNORE= judges it too.
# It writes gate-<date>.log here, headed by the machine, OS, build (metallib sha-256) and model identities. The fleet and
# long-context gates (conc.py 16k x 8/16/32, wall.py N=1..8, mixed arrivals, SSD pressure) need a running server and are
# listed in docs/TESTING.md.
set -u
M=${1:?usage: release_gate.sh MODEL [DRAFT]}; D=${2:-}
PY=${PY:-$HOME/.venvs/inferd/bin/python}
TIE_MAX=${TIE_MAX:-0.5}; TIE_IGNORE=${TIE_IGNORE-0}   # speculative check: near-tie gap; sequences not judged
LOG=gate-$(date +%Y%m%d-%H%M).log
step() { echo "== $1" | tee -a $LOG; shift; "$@" >> $LOG 2>&1 && echo "   ok" | tee -a $LOG || { echo "   FAILED (see $LOG)" | tee -a $LOG; exit 1; }; }
note() { echo "== $1" | tee -a $LOG; }
[ -x build/inferd ] || { echo "run ./build.sh first"; exit 1; }
sha() { shasum -a 256 "$1" 2>/dev/null | cut -c1-16; }
{
  echo "# release gate $(date '+%Y-%m-%d %H:%M:%S %Z')"
  echo "machine: $(sysctl -n machdep.cpu.brand_string 2>/dev/null), $(( $(sysctl -n hw.memsize) >> 30 )) GiB"
  echo "os: $(sw_vers -productName) $(sw_vers -productVersion) ($(sw_vers -buildVersion)), $(uname -r)"
  echo "xcode: $(xcrun metal --version 2>/dev/null | head -1)"
  echo "metallib: build/core.metallib sha256 $(sha build/core.metallib)"
  echo "inferd: build/inferd sha256 $(sha build/inferd)"
  echo "source: $(git rev-parse HEAD 2>/dev/null || echo 'no git checkout')$(git status --porcelain 2>/dev/null | grep -q . && echo ' (dirty)')"
  echo "model: $M (config sha256 $(sha $M/config.json))"
  [ -n "$D" ] && echo "draft: $D (config sha256 $(sha $D/config.json))"
  echo "python: $PY ($($PY -c 'import sys, PIL; print(sys.version.split()[0], "Pillow", PIL.__version__)' 2>&1))"
} | tee -a $LOG
step "host: grammar" ./build/grammar_test
step "host: json" ./build/json_test
step "host: logits processing" ./build/lproc_test
step "host: spill" ./build/spill_test
step "host: snapshot eviction (SNAP_KEEP_LIVE / SNAP_KEEP_GAP; the follow-up cache-miss regression)" ./build/snapgap_test
step "host: MTP draft chains vs the uploaded block table (mtp_table_test)" ./build/mtp_table_test
step "host: stephost" ./build/stephost_test
step "host: weights" ./build/weights_test
step "host: GEMM route table = the pre-P12 routing" ./build/route_test
step "host: DeepSeek DSpark auto-depth leaves k = 0 (0.8.0 item 25)" ./build/ds_depth_test
step "gpu: speculative sampler = the sampling contract" ./build/spec_sample_test
step "gpu: sorted-MoE chain (moe_sort, moe_gather, gathered qmm routed on this GPU) = fp64" ./build/gqmm_test
for t in test_hardening test_structured test_tools test_stream test_image_decode test_vision_feature_cache test_vision test_served_name test_gguf_view; do
  step "front end: $t" zsh -c "cd frontend && $PY $t.py"
done
# The vision feature cache's pre-decode reuse against this checkpoint's own processor (Qwen3-VL-tower checkpoints;
# others skip; weights are not loaded).
step "front end: test_vision_source_cache (warm image hits = cold, with the real processor)" \
  zsh -c "cd frontend && TOKENIZERS=${(q)M} $PY test_vision_source_cache.py"
# The thinking switch against this checkpoint's own chat template (IDEAS #95; the miniature families run in every case).
step "front end: test_template (thinking off / on / history / efforts = the template's render)" \
  zsh -c "cd frontend && TOKENIZERS=${(q)M} $PY test_template.py"
step "logits gate fails on bad logits (fixtures)" $PY tools/test_ref_logits.py
step "licence notices (kernels that copy third-party code are named in NOTICE)" $PY gate/gate.py notice
T=$(mktemp -d)
step "reference tokens: 4 x 2048 (seq 0 repetitive, 1-3 real text)" $PY tools/ref_logits.py make "$M" $T/toks.txt 4 2048
step "reference logits (mlx_lm, once)" $PY gate/refs/lastref.py "$M" $T/toks.txt $T/ref.bin
for c in 1 24 256 1536; do
  for cb in 0 16; do
    step "logits, chunk $c, CB_SPLIT=$cb" env CB_SPLIT=$cb ./build/decode_test check "$M" $T/toks.txt $T/eng$cb.bin $c
    step "compare, chunk $c, CB_SPLIT=$cb" $PY tools/ref_logits.py compare-bin $T/toks.txt $T/ref.bin $T/eng$cb.bin
  done
  cmp -s $T/eng0.bin $T/eng16.bin && note "   chunk $c: CB_SPLIT 0 and 16 byte-identical" \
    || note "   chunk $c: CB_SPLIT 0 and 16 differ in bytes (both passed the reference compare)"
done
BUDGET=$(./build/decode_test budget 2>/dev/null || echo 0)
echo "gpu budget: $BUDGET GiB" >> $LOG
if (( BUDGET >= 40 )); then
  step "bench" ./build/decode_test bench "$M" 1,16,64 2048
else
  note "bench SKIPPED: GPU budget $BUDGET GiB < 40 (64 x 2048 does not fit); run 'decode_test bench $M 1,16 2048' by hand"
fi
if [ -n "$D" ]; then
  step "reference tokens: 4 x 24 (speculative check)" $PY tools/ref_logits.py make "$M" $T/short.txt 4 24
  print "== speculative = plain (near-ties within $TIE_MAX logits pass; sequences ${TIE_IGNORE:-none} not judged)" | tee -a $LOG
  SPEC_STRICT=1 SPEC_OUT=$T/spec_out.txt ./build/spec_test "$M" "$D" $T/short.txt 128 >> $LOG 2>&1
  rc=$?
  grep '^lossless:' $LOG | tail -1 | sed 's/^/   /'
  if (( rc == 3 )); then
    print "== tie check on the diverging sequences" | tee -a $LOG
    $PY tools/tie_check.py "$M" $T/spec_out.txt --max-gap $TIE_MAX --ignore-seqs "$TIE_IGNORE" >> $LOG 2>&1
    rc=$?
    grep -E '^(seq [0-9]+ @|tie_check:)' $LOG | tail -5 | sed 's/^/   /'
  fi
  (( rc == 0 )) && echo "   ok" | tee -a $LOG || { echo "   FAILED (see $LOG)" | tee -a $LOG; exit 1; }
fi
rm -rf $T
echo "gate passed: $LOG" | tee -a $LOG
