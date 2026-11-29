#!/bin/bash
docker rm -f ${FE_NAME:-embfe} >/dev/null 2>&1
ROOT=$(cd "$(dirname "$0")/.." && pwd)
P=$(cat $ROOT/run/emb_inferd.pid 2>/dev/null) && kill $P 2>/dev/null
for i in $(seq 1 20); do [ -n "$P" ] && kill -0 $P 2>/dev/null || break; sleep 0.5; done; echo stopped
