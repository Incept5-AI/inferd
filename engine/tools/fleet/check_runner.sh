#!/bin/zsh
# check_runner.sh [HOST]: is the queue runner alive? Reads ~/inference/queue/{runner.pid,heartbeat} (locally, or on HOST
# over ssh). Exit 0 alive, 1 dead or stale (heartbeat older than 3 minutes), 2 never started with a heartbeat.
q='Q=~/inference/queue; pid=$(cat $Q/runner.pid 2>/dev/null)
alive=0; [[ -n $pid ]] && kill -0 $pid 2>/dev/null && alive=1
if [[ ! -f $Q/heartbeat ]]; then echo "runner pid ${pid:-none} alive=$alive, no heartbeat (pre-P3 runner.sh)"; exit 2; fi
age=$(( $(date +%s) - $(stat -f %m $Q/heartbeat) ))
echo "runner pid ${pid:-none} alive=$alive heartbeat ${age}s ago: $(cat $Q/heartbeat); pending: $(ls $Q/pending 2>/dev/null | tr "\n" " ")"
(( alive && age < 180 ))'
if [[ -n ${1:-} ]]; then ssh $1 "zsh -c '$q'"; else zsh -c "$q"; fi
