#!/bin/bash
# DeepSeek V4.1 tensor-parallel rank 1 on the peer box; start before/with rank 0's MODEL=ds run.sh.
# usage: DS_ADDR=<rank0 fabric ip> [same MAX_SEQS/PREFILL_CHUNK/MAX_CTX/SNAPSHOTS as rank 0] ./run_ds1.sh
# [MTP] with rank 0 at spec=1 (DSpark drafts): DS_MTP=1 here too (rank 1 runs every draft pass)
cd "$(dirname "$0")"
. ./ds_defaults.sh  # SNAP + DS_RELEASE: the 1214 pair when the 1214 pack is in the HF cache, else 1017
ROOT=$(cd .. && pwd); LOGS=$ROOT/logs; RUN=$ROOT/run; mkdir -p $LOGS $RUN
export DS_META=${DS_META:-$ROOT/data/ds_meta.bin} MAX_CTX=${MAX_CTX:-32768}
[ -z "${KV_MB:-}" ] && export KV_GB=${KV_GB:-2}  # as run.sh (rank 1 takes rank 0's page count; kept equal for clarity)
. ./ds_meta_ensure.sh "$DS_RELEASE" "$DS_META" "$ROOT" "$SNAP"  # first start: build data/ds_meta.bin (not shipped)
DS_WORLD=2 DS_RANK=1 nohup ./build/ds_inferd "$SNAP" $RUN/ds1.sock - > $LOGS/ds1.log 2>&1 &
echo $! > $RUN/ds1.pid
echo "rank 1 pid $(cat $RUN/ds1.pid), log $LOGS/ds1.log"
