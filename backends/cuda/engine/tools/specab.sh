#!/bin/bash
# Offline MTP A/B on the fleet prompts: specab.sh <label> <B> <gen> [ENV=VAL ...]; appends to ../results/specab.log
# NSYS=1 also records a kernel profile into ../prof/<label>-b<B>.nsys-rep (kernel summary via tools/kernsum.sh).
cd "$(dirname "$0")/.."
L=$1; B=$2; G=$3; shift 3
SNAP=$(ls -d ~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/*)
mkdir -p ../results ../prof
BASE="KV8=1 LM8=1 STATE=bf16 KV_GB=10 MAX_CTX=65536 CHUNK=2048"
CMD=(./build/fn_check spec "$SNAP" mtp "$B" ../tmp/fleet.txt "$G")
if [ -n "$NSYS" ]; then CMD=(nsys profile -f true -o ../prof/$L-b$B --capture-range=cudaProfilerApi --sample=none --cpuctxsw=none "${CMD[@]}"); fi
OUT=$(env $BASE SPEC_CHECK=${SPEC_CHECK:-0} "$@" "${CMD[@]}" 2>&1 | grep -E 'tok/s aggregate|histogram|lossless|divergence|DIE|rror|abort' )
echo "$(date +%H:%M) $L B=$B gen=$G $* | $OUT" | tee -a ../results/specab.log
