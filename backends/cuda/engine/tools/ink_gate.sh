#!/bin/bash
# Inkling 2 Mini correctness gate on the box: logits vs the fp32 reference R0 on the three token sets,
# decode and prefill paths, then the snapshot / restore check.  [KV8=1] [INK_FAST=1] engine/tools/ink_gate.sh [tag]
# Needs the GPU (check ~/BENCH_RUNNING first).
cd "$(dirname "$0")/../.."
TAG=${1:-g}${KV8:+_kv8}
SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*)}
T=tmp/ink
D="docker run --rm -v $PWD:/w --entrypoint python3 vllm/vllm-openai:v0.32.0"
run() {  # run <toks> <stride> <chunk> <ref> <label>
  ./engine/build/ink_check logits $SNAP $T/$1 $T/${TAG}_$5.bin $2 $3 2>&1 | grep -E "^logits|fatal|CUDA" 
  $D /w/tools/ink_cmp.py /w/$T/$1 $2 /w/$T/$4 /w/$T/${TAG}_$5.bin $5 2>&1 | grep " rows "
}
run toks300.txt 10 1 ref300_all.bin 300_c1
run toks300.txt 10 256 ref300_all.bin 300_c256
run toks1400.txt 20 256 ref1400_all.bin 1400_c256
run toks8k.txt 16 1024 ref8k_all.bin 8k_c1024
./engine/build/ink_check snap $SNAP $T/toks8k.txt 3000 24 2>&1 | grep -E "^snap|fatal|CUDA"
