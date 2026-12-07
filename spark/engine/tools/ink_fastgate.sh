#!/bin/bash
# Price of each `fast` piece on the decode path (chunk 1) and of KV8 on the prefill path, vs the fp32 reference R0.
# engine/tools/ink_fastgate.sh   (needs the GPU)
cd "$(dirname "$0")/../.."
SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*)}
T=tmp/ink
D="docker run --rm -v $PWD:/w --entrypoint python3 vllm/vllm-openai:v0.32.0"
one() {  # one <label> <toks> <stride> <chunk> <ref> env...
  local lab=$1 toks=$2 st=$3 ch=$4 ref=$5; shift 5
  env "$@" ./engine/build/ink_check logits $SNAP $T/$toks $T/fg_$lab.bin $st $ch 2>&1 | grep -E "fatal|CUDA"
  $D /w/tools/ink_cmp.py /w/$T/$toks $st /w/$T/$ref /w/$T/fg_$lab.bin $lab 2>&1 | grep " rows "
}
for cfg in "exact X=0" "w8 INK_W8=1" "head8 INK_HEAD8=1" "kv8 KV8=1" "w8+head8+kv8 INK_W8=1 INK_HEAD8=1 KV8=1"; do
  set -- $cfg; lab=$1; shift
  one 300c1_$lab toks300.txt 10 1 ref300_all.bin "$@"
  one 1400c1_$lab toks1400.txt 20 1 ref1400_all.bin "$@"
done
one 8kc1024_kv8 toks8k.txt 16 1024 ref8k_all.bin KV8=1
one 8kc1024_kv8_fastexp toks8k.txt 16 1024 ref8k_all.bin KV8=1 INK_FAST=1
for e in "X=0" "INK_W8=1" "INK_HEAD8=1" "INK_W8=1 INK_HEAD8=1" "INK_W8=1 INK_HEAD8=1 KV8=1"; do
  for c in 2048 16384; do echo "$e ctx $c: $(env $e INK_GRAPH=1 INK_TOKS=$T/toks16k.txt ./engine/build/ink_check bench $SNAP 1 $c 64 2048 2>&1 | grep -E "decode|fatal" | cut -c1-60)"; done
done
for e in "X=0" "KV8=1" "INK_W8=1 INK_HEAD8=1 KV8=1"; do
  echo "$e B=32 16k: $(env $e INK_GRAPH=1 INK_TOKS=$T/toks16k.txt ./engine/build/ink_check bench $SNAP 32 16384 16 2048 2>&1 | grep -E "prefill|decode|fatal" | cut -c1-75 | tr '\n' ' ')"
done
