#!/bin/bash
# DSpark drafter, gate 2 at TP=2: rank 0 here, rank 1 on PEER, the same tree name under ~ on
# both. Set PEER (rank 1's address on the fabric) and DS_ADDR (rank 0's); IFNAME / IB_HCA name the fabric port. Nothing
# else may be using either GPU.
# usage: engine/tools/ds_mtp_gate.sh build                       ds_check + ds_mtp_check on both boxes
#        engine/tools/ds_mtp_gate.sh prof [CTX]                  B=1 decode nsys profile (rank 0): ds_check bench 1 CTX 32
#        engine/tools/ds_mtp_gate.sh spec <toks> <n> <k,k,..> <label>   ds_mtp_check spec (+ DS_MTP_DUMP for the ref)
#        engine/tools/ds_mtp_gate.sh multi <toks> <n> <S,..> <k> <label>   multi-sequence isolating test
#        engine/tools/ds_mtp_gate.sh ref <label> [records]       tools/ds_mtp_ref.py on that dump (vLLM image, GPU)
# A watchdog stops our processes on both boxes when MemAvailable < 8 GiB on either.
set -e
cd "$(dirname "$0")/../.."
TREE=$(basename "$PWD")
PEER=${PEER:?set PEER to rank 1 fabric address}; ADDR=${DS_ADDR:?set DS_ADDR to rank 0 fabric address}; IFNAME=${IFNAME:-enp1s0f0np0}; IB_HCA=${IB_HCA:-=rocep1s0f0}
OUT=${OUT:-results/ds-mtp}
mkdir -p $OUT tmp
ssh $PEER "mkdir -p ~/$TREE/$OUT"
BUSY='if [ -e ~/BENCH_RUNNING ] && ! grep -q ds_mtp_gate ~/BENCH_RUNNING; then cat ~/BENCH_RUNNING; exit 1; fi'
bash -c "$BUSY" || { echo "this box is busy"; exit 1; }
ssh -o BatchMode=yes $PEER "$BUSY" || { echo "the peer is busy"; exit 1; }
NOTE="ds_mtp_gate $1 ($TREE; $(hostname) rank 0 + $PEER rank 1)"
exec 9> ~/BENCH_RUNNING.lock
flock -n 9 || { echo "BENCH_RUNNING lock held"; exit 1; }
echo "$NOTE" > ~/BENCH_RUNNING; ssh $PEER "echo '$NOTE' > ~/BENCH_RUNNING"
stopall() { pkill -x ds_check || true; pkill -x ds_mtp_check || true; ssh $PEER 'pkill -x ds_check; pkill -x ds_mtp_check' || true; }
guard() {
  while sleep 3; do
    a=$(awk '/MemAvailable/{print int($2/1048576)}' /proc/meminfo)
    b=$(ssh $PEER "awk '/MemAvailable/{print int(\$2/1048576)}' /proc/meminfo" 2>/dev/null || echo 99)
    if [ "$a" -lt 8 ] || [ "${b:-99}" -lt 8 ]; then echo "$(date -u +%T) WATCHDOG MemAvailable $a / $b GiB: stopping" | tee -a $OUT/watchdog.log; stopall; fi
  done
}
guard 9>&- & G=$!  # children must not hold the lock fd
trap 'kill $G 2>/dev/null; rm -f ~/BENCH_RUNNING; ssh $PEER rm -f ~/BENCH_RUNNING' EXIT
EXL3=$(ls -d ~/.cache/huggingface/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/*)
REL=$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/*)
E="DS_WORLD=2 DS_ADDR=$ADDR NCCL_SOCKET_IFNAME=$IFNAME NCCL_IB_HCA=$IB_HCA"
for v in DS_MTP_W DS_MTP_K MAX_CTX DS_CONE DS_ATTN_TC DS_X3_V2 DS_ENGRAM_POOL DS_MOE_KS_ROWS MULTI_T; do [ -n "${!v:-}" ] && E="$E $v=${!v}"; done
run() {  # run <binary> <args...>: rank 1 on the peer in the background, rank 0 here (PRE: a profiler prefix)
  local bin=$1; shift
  ssh $PEER "cd ~/$TREE && env $E DS_RANK=1 $EXTRA ./engine/build/$bin $EXL3 $REL data/ds_meta.bin $* > $OUT/rank1_$bin.log 2>&1" 9>&- &
  local R1=$!
  env $E DS_RANK=0 $EXTRA $PRE ./engine/build/$bin $EXL3 $REL data/ds_meta.bin "$@" || echo "rank 0 exit $?"
  wait $R1 || echo "rank 1 exit $?"
}
case $1 in
  build)
    TP="CUTLASS=\$HOME/$TREE/third_party/cutlass NCCL=\$HOME/$TREE/third_party/nccl"
    (cd engine && eval env $TP nice -n 5 ./build.sh ds_check ds_mtp_check ${BUILD_EXTRA:-}) > $OUT/build_r0.log 2>&1 & B0=$!
    ssh $PEER "cd ~/$TREE/engine && env $TP nice -n 5 ./build.sh ds_check ds_mtp_check ${BUILD_EXTRA:-}" > $OUT/build_r1.log 2>&1 & B1=$!
    wait $B0 || echo "rank 0 build FAILED"; wait $B1 || echo "rank 1 build FAILED"
    grep -q "error" $OUT/build_r0.log $OUT/build_r1.log && echo "build FAILED: compile errors (build.sh links stale objects)"
    tail -3 $OUT/build_r0.log $OUT/build_r1.log
    ls -la engine/build/ds_check engine/build/ds_mtp_check; ssh $PEER "ls -la ~/$TREE/engine/build/ds_mtp_check" ;;
  prof)
    CTX=${2:-4096}
    PRE="nsys profile -t cuda,nvtx --cuda-graph-trace=node -o $OUT/prof_b1_$CTX --force-overwrite true" EXTRA="MAX_SLOTS=1 CHUNK=2048" \
      run ds_check tmp/ds_toks1024.txt tmp/pb1 bench 1 $CTX 32 2>&1 | tee $OUT/prof_b1_$CTX.log
    rm -f $OUT/prof_b1_$CTX.sqlite
    nsys export --type sqlite --output $OUT/prof_b1_$CTX.sqlite $OUT/prof_b1_$CTX.nsys-rep > /dev/null
    python3 tools/ds_nsys_steps.py $OUT/prof_b1_$CTX.sqlite 2>&1 | tee $OUT/prof_b1_${CTX}_steps.txt | tail -60 ;;
  spec)
    EXTRA="CHUNK=2048 DS_MTP_DUMP=$PWD/tmp/mtp_dump_$5.bin" run ds_mtp_check $2 tmp/mtp_$5 spec $3 $4 2>&1 | tee $OUT/spec_$5.log
    cp tmp/mtp_$5_spec.txt $OUT/ 2>/dev/null || true ;;
  multi)  # multi <toks> <n> <S,S,..> <k> <label>: the multi-sequence isolating test (ds_mtp_check multi)
    EXTRA="CHUNK=2048" run ds_mtp_check $2 tmp/mtp_$6 multi $3 $4 $5 2>&1 | tee $OUT/multi_$6.log
    cp tmp/mtp_$6_multi.txt $OUT/ 2>/dev/null || true ;;
  ref)
    docker run --rm --gpus all --ipc=host -v ~/.cache/huggingface:/hf:ro -v $PWD:/w --entrypoint python3 \
      vllm/vllm-openai:v0.32.0 /w/tools/ds_mtp_ref.py --dump /w/tmp/mtp_dump_$2.bin --records ${3:-6} 2>&1 | tee $OUT/ref_$2.log ;;
  *) echo "usage: $0 build | prof [CTX] | spec <toks> <n> <ks> <label> | ref <label> [records]"; exit 1 ;;
esac
