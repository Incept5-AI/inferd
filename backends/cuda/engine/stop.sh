#!/bin/bash
docker rm -f ${FE_NAME:-isfe} >/dev/null 2>&1
ROOT=$(cd "$(dirname "$0")/.." && pwd)
P=$(cat $ROOT/run/inferd.pid 2>/dev/null) && kill $P 2>/dev/null; P1=$(cat $ROOT/run/ep1.pid 2>/dev/null) && kill $P1 2>/dev/null
for i in $(seq 1 30); do { [ -n "$P" ] && kill -0 $P 2>/dev/null; } || { [ -n "$P1" ] && kill -0 $P1 2>/dev/null; } || break; sleep 1; done
echo stopped
