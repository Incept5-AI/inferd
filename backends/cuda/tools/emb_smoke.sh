#!/bin/bash
# emb_smoke.sh <hf repo id> <quants, e.g. "bf16 q8 q4"> [work dir]: smoke test of inferd's embedder on a DGX Spark.
# Tokenises the small set once (per model; SciFact subset + STS-B, ~250k tokens), computes the transformers bf16 reference once, runs emb_check for each
# quant (prints tokens/s), then scores (SciFact nDCG@10 on the subset, STS-B Spearman, cosine vs bf16 ref).
set -e
R=$1; Q=${2:-"bf16 q8 q4"}; W=${3:-$HOME/emb/smoke-$(basename $R)}
M=$(ls -d ~/.cache/huggingface/hub/models--${R//\//--}/snapshots/* | head -1)
B=$(cd "$(dirname "$0")/.." && pwd)
D="docker run --rm --gpus all --ipc=host -e HF_HUB_OFFLINE=1 -v $HOME/.cache/huggingface:/root/.cache/huggingface -v $(dirname $W):/emb -v $B:/s --entrypoint python3 vllm/vllm-openai:v0.32.0"
WW=/emb/$(basename $W); mkdir -p $W
[ -f $W/meta.json ] || $D /s/tools/emb_eval.py prep --smoke --model $R --work $WW 2>&1 | grep -v Warn
[ -f $W/ref_sts_b.f32 ] || $D /s/tools/emb_eval.py ref --model $R --work $WW --tag ref 2>&1 | grep -E "Error|error" || true
for q in $Q; do
  tot=0; tt=0
  for s in scifact_q scifact_d sts_a sts_b; do
    l=$($B/engine/build/emb_check $M $W/$s.txt $W/${q}_$s.f32 $q 16384 2>/dev/null | grep "^emb_check")
    [ "$s" = scifact_d ] && echo "$q docs: $(echo "$l" | grep -o "[0-9.]* tokens/s.*")"
    [ "$s" = sts_a ] && echo "$q short: $(echo "$l" | grep -o "[0-9.]* tokens/s, [0-9.]* seqs/s")"
  done
done
$D /s/tools/emb_eval.py score --work $WW --tags ref,${Q// /,}
