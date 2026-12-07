#!/bin/bash
# MemAvailable watchdog for the DeepSeek servers (2026-11-28): below FLOOR_GIB (default 8) it stops OUR servers on this
# box (rank 0: engine/stop.sh, i.e. front end + inferd; rank 1: the pid in run/ds1.pid) and exits. It acts only when
# that pid is really ds_inferd (a stale pid file never kills anything else) and never while another
# DeepSeek server unit runs (it uses the memory by design). Run on both ranks:
#   setsid nohup engine/tools/ds_memguard.sh > logs/memguard.log 2>&1 < /dev/null &
cd "$(dirname "$0")/../.."
FLOOR=${FLOOR_GIB:-8}
ours() { local f=$1; [ -f "$f" ] && [ "$(cat /proc/$(cat $f)/comm 2>/dev/null)" = ds_inferd ]; }
while true; do
  a=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if [ "$a" -lt "$FLOOR" ] && ! systemctl --user is-active --quiet cluster-deepseek 2>/dev/null; then
    if ours run/inferd.pid || ours run/ds1.pid; then
      echo "$(date +%T) MemAvailable ${a} GiB < ${FLOOR} GiB: stopping our servers"
      ours run/inferd.pid && engine/stop.sh
      ours run/ds1.pid && kill "$(cat run/ds1.pid)" 2>/dev/null
    fi
  fi
  sleep 2
done
