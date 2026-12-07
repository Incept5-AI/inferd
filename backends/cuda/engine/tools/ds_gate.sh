#!/bin/bash
# DeepSeek V4.1 first-light gate on ONE box: EXL3 kernel test, the reference, the engine with
# layer streaming, the comparison. Run from spark/ on a box whose GPU is free (~40 GB peak).
# The token set is cut from PROSE (a long plain-text file under spark/, default prose.txt) when tmp/ds_toks<T>.txt is missing.
# usage: engine/tools/ds_gate.sh [T=256] [steps: exl3,ref,eng,cmp,dec]   logs in results/ds_gate_<T>/
set -e
cd "$(dirname "$0")/../.."
T=${1:-256}; STEPS=${2:-exl3,ref,eng,cmp}
if [ -e ~/BENCH_RUNNING ] && ! grep -q "ds_gate" ~/BENCH_RUNNING; then echo "BENCH_RUNNING: $(cat ~/BENCH_RUNNING)"; exit 1; fi
echo "ds_gate $(hostname) T=$T $STEPS ($(basename $PWD))" > ~/BENCH_RUNNING
trap 'rm -f ~/BENCH_RUNNING' EXIT
EXL3=$(ls -d ~/.cache/huggingface/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/*)
REL=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/*)
O=results/ds_gate_$T; mkdir -p $O tmp
TOK=tmp/ds_toks$T.txt
[ -f $TOK ] || docker run --rm --user $(id -u):$(id -g) -v $HOME/.cache/huggingface:/hf:ro -v $PWD:/w \
  --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/ds_mktoks.py /hf/${EXL3#$HOME/.cache/huggingface/} /w/${PROSE:-prose.txt} $T /w/$TOK
has() { [[ ",$STEPS," == *",$1,"* ]]; }
if has exl3; then
  docker run --rm --gpus all --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/.cache/huggingface:/hf:ro -v $PWD:/w --entrypoint python3 \
    ornith15-tabby:exl3-1.6.3 /w/tools/ds_ref.py --dump-weight layers.3.attn.wq_b:/w/tmp/w_l3_wqb.f32 2>&1 | tail -1
  REF=layers.3.attn.wq_b:tmp/w_l3_wqb.f32 ./engine/build/ds_exl3_test $EXL3 2>&1 | tee $O/exl3_test.log
fi
if has ref; then
  docker run --rm --gpus all --ipc=host --user $(id -u):$(id -g) -e HOME=/tmp -v $HOME/.cache/huggingface:/hf:ro -v $PWD:/w --entrypoint python3 \
    ornith15-tabby:exl3-1.6.3 /w/tools/ds_ref.py --toks /w/$TOK --out /w/tmp/ds_ref$T.npz 2>&1 | tee $O/ref.log
fi
if has eng; then
  DS_STREAM=1 DS_DUMP=all ./engine/build/ds_check $EXL3 $REL data/ds_meta.bin $TOK tmp/e$T prefill 2>&1 | tee $O/eng.log
fi
if has cmp; then
  docker run --rm -v $PWD:/w --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/ds_compare.py /w/tmp/ds_ref$T.npz \
    /w/tmp/e$T 2>&1 | tee $O/cmp.log
fi
if has dec; then  # cache / ring / pending-row path: first 12 layers resident, the last 32 rows decoded one at a time
  DS_LAYERS=12 DS_DUMP=11 CHUNK=97 ./engine/build/ds_check $EXL3 $REL data/ds_meta.bin $TOK tmp/d$T decode 32 2>&1 | tee $O/dec.log
  docker run --rm -v $PWD:/w --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/tools/ds_compare.py /w/tmp/ds_ref$T.npz \
    /w/tmp/d$T 2>&1 | tee -a $O/dec.log
fi
