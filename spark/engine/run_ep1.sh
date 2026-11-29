#!/bin/bash
# Expert-parallel rank 1 (holds experts 256-511) for MODEL=fn on the peer box; start before/with rank 0's run.sh.
# usage: EP_ADDR=<rank0 fabric ip> [same MAX_SEQS/PREFILL_CHUNK/KV_GB/SNAPSHOTS/STATE/MAX_CTX as rank 0] ./run_ep1.sh
cd "$(dirname "$0")"
SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/*)}
ROOT=$(cd .. && pwd); LOGS=$ROOT/logs; RUN=$ROOT/run; mkdir -p $LOGS $RUN
EP=2 EP_RANK=1 nohup ./build/fn_inferd "$SNAP" $RUN/ep1.sock ${SPECARG:-mtp} > $LOGS/ep1.log 2>&1 &
echo $! > $RUN/ep1.pid
echo "rank 1 pid $(cat $RUN/ep1.pid), log $LOGS/ep1.log"
