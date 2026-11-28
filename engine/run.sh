#!/bin/zsh
# Start, stop or inspect inferd + the OpenAI front end on one port.
#   run.sh start --model 27b|27b-8bit|flash-next|<dir> [--draft <dir>|none] [--port 8300] [--agents N] [--context N]
#                [--agent-context N] [--kv GiB] [--snapshots N] [--spill <dir>|off] [--exact] [--dry-run]
#                               named start: a model name resolves, with its drafter, to the first complete copy in
#                               INFERD_MODELS (default ~/models, where install.sh downloads), the Hugging Face cache,
#                               then LM Studio (tools/models.zsh: the search order and the same-weights rule; exact
#                               repo ids first, then the known equivalent
#                               builds of the same weights, with a note; --exact or INFERD_EQUIVALENT=0: exact only), and the sizing comes from the Mac's memory
#                               (docs/MACHINES.md; INFERD_RAM_GB overrides the detected GB). --dry-run prints the
#                               engine and front-end command lines and starts nothing. PY defaults to the install.sh
#                               venv (INFERD_VENV, default ~/.venvs/inferd) when it exists. Below 256 GB the SSD
#                               tier is on, in ~/Library/Caches/inferd/spill-<port> (SPILL_DIR/--spill override).
#                               Options override the sizing; --agents N also sets snapshots (N on a 32 GB Mac, 2N
#                               above) unless --snapshots is given. On a 32 GB Mac with the 27B and its drafter,
#                               --agents N runs at most 8 (8 + 8) and queues the rest through the SSD tier; a note
#                               estimates how many decode at once at --agent-context tokens each (default 16384). DRAFT/SPILL_DIR/SPILL_GIB/MTP from the env are kept.
#                               An Inkling 2 Mini checkpoint (config model_type inkling2_loop) starts build/ink_server
#                               instead: --agents N x --context (tokens per slot, default 21504), and the largest prefill
#                               rows (1024 / 512 / 256 / 128) whose estimated allocation fits Metal's budget (printed;
#                               a warning when nothing fits). INFERD_METAL_GIB / INK_PF_ROWS override (see ink_size).
# A release tarball (tools/package.sh) carries build/BUILD-INFO: any start refuses a build for another macOS major.
#   run.sh models [--exact]        where each model name resolves (as install.sh --list)
#   run.sh [port=8300] [max_running=64] [step_tokens=2048] [kv_gib=96] [snapshots=96] [max_ctx=131072]   start
#   run.sh stop [port=8300]     stop exactly what run.sh started on that port (pid files: SIGTERM, wait up to
#                               STOP_WAIT s, then SIGKILL); exit 0 when nothing is running
#   run.sh status [port=8300]   pids, socket and log paths (the log directory the last start used); exit 0 when
#                               both processes run, 3 otherwise
#   run.sh clean [port=8300]    delete that port's SSD tier: the tier persists across stops and restarts on purpose
#                               (agents come back from it), so this is how to get the disk space back. Only the tier's
#                               own files (<dir>/inferd-spill and its lock) in the directory the last start used
#                               (default ~/Library/Caches/inferd/spill-<port>); refuses while a server runs on the port
# The engine socket is no longer /tmp/inferd-<port>.sock: use `run.sh stop` / `run.sh status`, not lsof on a path.
# Env: MODEL (checkpoint dir, required to start), DRAFT (DFlash2 dir; speculation off without it), DRAFT_BITS, PY (python
# with the front end's packages, default python3), SPILL_DIR/SPILL_GIB (SSD tier), VISION, INFERD_PRESET (exact, the
# default; fast = 8-bit KV, ~2x the KV tokens; ane = experimental: exact + the Neural Engine FFN split in prefill (M6), an approximation, 1024-row steps; legacy), plus the engine knobs in README.md. INFERD_LOGS (default ~/inference/logs), INFERD_RUN_DIR (owner-only directory for the engine socket and pid
# files, default $TMPDIR/inferd-<uid>), INFERD_HOST (front end bind address, default 127.0.0.1; anything else needs
# INFERD_API_KEY; not HOST, which zsh sets to the machine name),
# INFERD_API_KEY (bearer token for every HTTP endpoint), STOP_WAIT (seconds to wait for a graceful stop, 60).
# Trust model: one trusted local user (README "Security and limits"); `python3 frontend/serve.py --help` lists the
# front end's limits.
# VISION=1 when the server will take images: auto KV sizing then leaves ~1 GiB (budgets <= 64 GiB) for the front end's
# MLX vision tower; without it, image work on a full 32-64 GB machine can hit a GPU out-of-memory step failure.
# Small machines: kv_gib 0 sizes the pool from what is left. 32 GB (M6): `run.sh 8300 16 512 0 8 32768` with DRAFT
# set and SPILL_DIR on (the drafter wins there: 1 stream 39 vs 9.5 tok/s, 16 agents x 8k 89 vs 64; README "Sizing").
# M3/M4 (no neural accelerators): keep the drafter on for 1-8 agents (1.3-1.7x); at 16 agents on and off are level in
# total throughput (M4 Pro 4k, 2 trials each: 74 / 68 vs 64 / 68 tok/s), and DRAFT unset halves the first-token wait.
# A start first stops what this script started on the same port (as `run.sh stop`); it never kills by command-line
# pattern, and refuses if a process it does not recognise holds the port.
emulate -L zsh
setopt no_unset pipe_fail
SELF=${0:A} ORIG_PWD=$PWD  # named start: relative --model / --draft / --spill paths are the caller's
cd "${0:A:h}" || exit 1

die() { print -u2 -r -- "run.sh: $*"; exit 1; }
int_in() {  # name value lo hi
  [[ $2 == <-> ]] && (( $2 >= $3 && $2 <= $4 )) || die "$1 must be an integer in $3..$4 (got '$2')"
}
DRY=0 NAMED=0
need() {  # a check that stops a start; a dry run reports it and goes on
  if (( DRY )); then print -u2 -r -- "run.sh: warning (dry run): $*"; else die "$*"; fi
}
sizing() {  # RAM GB -> RUNNING STEP KV SNAPS MAXCTX, SPILL_DEF (SSD tier GiB, 0 none), SIZING (docs/MACHINES.md), SNAP_PER
  if (( $1 < 48 )); then  # Mac mini M6, 32 GB: run.sh's own 32 GB line, auto KV beside the drafter, the SSD tier on
    # step 512 (q27-single, 21 Nov, M6, exact): server prefill 4k/16k/32k 269/257/245 -> 312/289/268 tok/s, decode
    # unchanged; quick64 16 x 16k prime 1,038 -> 940 s, rounds level (results/q27-single-2026-11-21)
    RUNNING=16 STEP=512 KV=0 SNAPS=8 MAXCTX=32768 SPILL_DEF=64 SIZING="32 GB Mac" SNAP_PER=1
  elif (( $1 < 128 )); then  # Mac mini M5 Pro, 64 GB: its README row with auto KV (as its measured fleets ran)
    RUNNING=16 STEP=1024 KV=0 SNAPS=30 MAXCTX=147456 SPILL_DEF=96 SIZING="64 GB Mac" SNAP_PER=2
  elif (( $1 < 256 )); then  # MacBook Pro M5 Max, 128 GB: "as the M5 Pro row", with its explicit 24 GiB pool
    RUNNING=16 STEP=1024 KV=24 SNAPS=30 MAXCTX=147456 SPILL_DEF=96 SIZING="128 GB Mac" SNAP_PER=2
  else  # Mac Studio, 256 GB+: an explicit pool, never auto (auto-sizing hung the Studio, MACHINES.md)
    RUNNING=64 STEP=2048 KV=140 SNAPS=192 MAXCTX=262144 SPILL_DEF=0 SIZING="256 GB+ Mac (Mac Studio)" SNAP_PER=2
  fi
}
# Inkling 2 Mini (model_type inkling2_loop) is served by build/ink_server, sized here (28 Nov): N agents x a max context
# per slot, and the prefill rows a step, the largest of 1024 / 512 / 256 / 128 whose estimated allocation fits Metal's
# budget. The estimate (GiB) is a least-squares fit of 63 start-only probes (results/q27-inkling-64k-2026-11-28 Part B,
# M6 and M5 Pro, 1-32 slots, 21,504-75,776 tokens, 128-1024 rows; max error 0.14 GiB):
#   17.66 + 0.3206 N + 3.0766e-5 N ctx + 1.8196e-7 rows ctx + 4.32e-4 rows (+ 0.453 with INFERD_PRESET=fast, the 8-bit
#   head copy; + 1.0 with INK_DSPARK=1, the drafter, not fitted), plus a 0.15 GiB margin.
# The prefill scratch (rows x ctx) is what decides capacity on the 32 GB M6: 4 x 21,504 at 1024 rows needs 26.0 GiB of
# its 25.0, at 512 rows 23.8. Budget: INFERD_METAL_GIB, else 25.0 below 48 GB, 51.8 below 128 GB (measured), else
# 0.75 / 0.87 x RAM (estimates). INK_PF_ROWS sets the rows (no search). Defaults: 4 agents (32 GB), 16 (64 GB),
# 32 (128 GB), 64 (256 GB+), max context 21,504 (a 16k agent context with room for its turns).
ink_est() {  # N ctx rows -> estimated GiB in REPLY
  local -F e=$(( 17.66 + 0.3206 * $1 + 3.0766e-5 * $1 * $2 + 1.8196e-7 * $3 * $2 + 4.32e-4 * $3 ))
  [[ ${INFERD_PRESET:-} == fast ]] && e=$(( e + 0.453 ))
  [[ ${INK_DSPARK:-0} == 1 ]] && e=$(( e + 1.0 ))
  REPLY=$(printf %.1f $e)
}
ink_size() {  # -> RUNNING MAXCTX PFROWS INK_EST INK_BUDGET INK_FIT (1 fits, 0 nothing fits)
  [[ -n $o_agents ]] || RUNNING=$(( RAM_GB < 48 ? 4 : RAM_GB < 128 ? 16 : RAM_GB < 256 ? 32 : 64 ))
  [[ -n $o_ctx ]] || MAXCTX=21504
  int_in agents "$RUNNING" 1 4096
  int_in max_ctx "$MAXCTX" 256 16777216
  local -F b
  if [[ -n ${INFERD_METAL_GIB:-} ]]; then
    [[ $INFERD_METAL_GIB == <->(|.<->) ]] || die "INFERD_METAL_GIB must be a number (got '$INFERD_METAL_GIB')"
    b=$INFERD_METAL_GIB
  else b=$(( RAM_GB < 48 ? 25.0 : RAM_GB < 128 ? 51.8 : RAM_GB < 256 ? 0.75 * RAM_GB : 0.87 * RAM_GB )); fi
  INK_BUDGET=$(printf %.1f $b) INK_FIT=0 PFROWS= INK_EST=
  local r
  if [[ -n ${INK_PF_ROWS:-} ]]; then
    int_in INK_PF_ROWS "$INK_PF_ROWS" 16 8192
    PFROWS=$INK_PF_ROWS; ink_est $RUNNING $MAXCTX $PFROWS; INK_EST=$REPLY
    (( INK_EST + 0.15 <= b )) && INK_FIT=1
    return
  fi
  for r in 1024 512 256 128; do
    ink_est $RUNNING $MAXCTX $r
    if (( REPLY + 0.15 <= b )); then PFROWS=$r INK_EST=$REPLY INK_FIT=1; return; fi
  done
  PFROWS=128 INK_EST=$REPLY  # nothing fits: the smallest rows, and a warning
}
usage() { sed -n '2,/^emulate/p' "$SELF" | sed '$d' | sed 's/^# \{0,1\}//'; }
CMD=start
if [[ ${1:-} == models ]]; then
  [[ $# == 1 || ( $# == 2 && $2 == (--equivalent|--exact) ) ]] || die "usage: run.sh models [--exact]"
  [[ ${2:-} == --exact ]] && INFERD_EQUIVALENT=0
  [[ ${2:-} == --equivalent ]] && INFERD_EQUIVALENT=1
  source tools/models.zsh || die "tools/models.zsh is missing"
  models_list
  exit 0
elif [[ ${1:-} == (stop|status|clean) ]]; then
  CMD=$1
  (( $# <= 2 )) || die "usage: run.sh $CMD [port]"
  PORT=${2:-8300}
elif [[ ${1:-} == (-h|--help|help) ]]; then
  usage
  exit 0
elif [[ ${1:-} == start ]]; then
  NAMED=1
  shift
  o_model= o_draft= o_port= o_agents= o_actx= o_ctx= o_kv= o_snaps= o_spill=
  while (( $# )); do
    [[ $1 == --*=* ]] && set -- "${1%%=*}" "${1#*=}" "${@:2}"
    case $1 in
      --dry-run) DRY=1; shift; continue ;;
      --equivalent) INFERD_EQUIVALENT=1; shift; continue ;;
      --exact) INFERD_EQUIVALENT=0; shift; continue ;;
      --model|--draft|--port|--agents|--agent-context|--context|--kv|--snapshots|--spill) ;;
      *) die "start: unknown option '$1' (run.sh --help)" ;;
    esac
    (( $# >= 2 )) && [[ -n $2 ]] || die "start: $1 needs a value"
    case $1 in
      --model) o_model=$2 ;; --draft) o_draft=$2 ;; --port) o_port=$2 ;; --agents) o_agents=$2 ;;
      --context) o_ctx=$2 ;; --kv) o_kv=$2 ;; --snapshots) o_snaps=$2 ;; --spill) o_spill=$2 ;; --agent-context) o_actx=$2 ;;
    esac
    shift 2
  done
  for v in o_model o_draft o_spill; do  # ~ (unexpanded after --opt=) and relative paths are the caller's
    [[ ${(P)v} == '~'/* ]] && typeset $v="$HOME/${${(P)v}#'~'/}"
    [[ $v != o_model && ${(P)v} != (|none|off|/*) ]] && typeset $v="${${:-$ORIG_PWD/${(P)v}}:a}"
  done
  [[ $o_model == */* && $o_model != /* ]] && o_model=${${:-$ORIG_PWD/$o_model}:a}
  source tools/models.zsh || die "tools/models.zsh is missing"
  MROOT=${INFERD_MODELS:-$HOME/models} MNAME= mwhy= dwhy= mmiss=0 dmiss=0
  notes() {  # what model_find skipped or saw, on stderr
    local n; for n in $FOUND_NOTES; do print -u2 -r -- "run.sh: note: $n"; done
    [[ -z $FOUND_HINT ]] || print -u2 -r -- "run.sh: note: found $FOUND_HINT"
  }
  if [[ -n $o_model ]] && model_info "$o_model"; then
    MNAME=$o_model
    if model_find model; then MODEL=$FOUND mwhy=$FOUND_WHY; else MODEL=$MROOT/$MI_DIR mmiss=1; fi
    notes
  elif [[ -n $o_model ]]; then
    [[ $o_model == /* || ! -d $ORIG_PWD/$o_model ]] || o_model=${${:-$ORIG_PWD/$o_model}:a}
    [[ $o_model == /* ]] ||
      die "start: unknown model '$o_model': use ${(j:, :)INFERD_MODEL_NAMES} or a checkpoint directory"
    MODEL=$o_model
  elif [[ -z ${MODEL:-} ]]; then
    die "start needs --model (${(j:, :)INFERD_MODEL_NAMES} or a checkpoint directory)"
  fi
  RAM_GB=${INFERD_RAM_GB:-$(( $(/usr/sbin/sysctl -n hw.memsize) / 1073741824 ))}
  int_in INFERD_RAM_GB "$RAM_GB" 1 1048576
  sizing $RAM_GB
  if [[ -n $MNAME ]]; then
    (( RAM_GB >= MI_MIN_GB )) || need "$MNAME needs a Mac with at least $MI_MIN_GB GB of memory (this one: $RAM_GB GB)"
    mhint=": run ./install.sh --model $MNAME, or set INFERD_MODELS to where your models are"
    (( mmiss )) && need "no complete copy of $MI_REPO in INFERD_MODELS ($MROOT), the Hugging Face cache or LM Studio${mhint}"
    if [[ $MNAME == flash-next ]]; then  # the Studio: MTP drafts, 64 GiB of KV; 128 snapshots (5 Nov: with 32, 48-64 agents collapsed to 209-287 tok/s at 16k; 1,289 with 128)
      RUNNING=64 STEP=2048 KV=64 SNAPS=128 MAXCTX=65536 SPILL_DEF=0 SIZING="$SIZING, Flash-Next"
    fi
  fi
  # The 32 GB class's 512-token step is for dense models: a MoE step re-reads every routed expert, so bigger steps
  # win there (M6 exact prefill 8k, Qwen3.6-35B-A3B: 512 / 1024 / 2048 rows = 1,384 / 1,671 / 1,810 tok/s; the dense
  # 27B: 282 / 269 / 220). MoE checkpoints keep 1024 (results/q27-single-2026-11-21).
  if (( STEP == 512 )) && [[ -n ${MODEL:-} && -f $MODEL/config.json ]] &&
     grep -q -E '"(num_experts|n_routed_experts|num_local_experts)": *[1-9]' $MODEL/config.json; then
    STEP=1024
  fi
  # The ane preset's Neural Engine split needs prefill steps of >= 1024 rows to pay (M6 8k: 294 tok/s at 512 rows,
  # 425 at 1024, against 337 for exact at 512; results/q27-single-2026-11-21).
  (( STEP == 512 )) && [[ ${INFERD_PRESET:-} == ane ]] && STEP=1024
  if [[ $o_draft == none ]]; then
    DRAFT=
    (( ${MI_MTP:-0} )) && MTP=0
  elif [[ -n $o_draft ]]; then
    DRAFT=$o_draft
  elif [[ -z ${DRAFT:-} && -n $MNAME && -n ${MI_DRAFT_DIR:-} ]]; then
    if model_find draft; then DRAFT=$FOUND dwhy=$FOUND_WHY; else DRAFT=$MROOT/$MI_DRAFT_DIR dmiss=1; fi
    notes
    dhint=": run ./install.sh --model $MNAME, or start with --draft none (no speculation)"
    (( dmiss )) && need "no complete copy of the drafter $MI_DRAFT_REPO in INFERD_MODELS ($MROOT), the Hugging Face cache or LM Studio${dhint}"
  fi
  [[ -n $MNAME && $o_draft != none ]] && (( ${MI_MTP:-0} )) && MTP=${MTP:-1}
  PORT=${o_port:-8300}
  # --agents N also sets snapshots, unless --snapshots is given: N on the 32 GB class, 2N above (SNAP_PER). One slot
  # per agent is the bound snapgap_test holds with SNAP_KEEP_LIVE (0 follow-up misses), and on the 32 GB class every
  # spare slot is KV the agents need (M6 8 x 8k: 8 + 8 117.9 tok/s, 8 + 16 91.4, the old 16 + 8 98.3). Where KV does
  # not bind, one per agent leaves no free slot at a turn's admission and speculation drops to ~4.25 tokens a cycle
  # (M5 Pro 8 x 16k: 8 + 8 144.4, 8 + 16 168.7, the old 16 + 30 162.9; results/q27-size-2026-11-25).
  RUNNING=${o_agents:-$RUNNING} MAXCTX=${o_ctx:-$MAXCTX} KV=${o_kv:-$KV}
  INK=0
  if [[ -n ${MODEL:-} && -f $MODEL/config.json ]] && grep -q -E '"model_type": *"inkling2_loop"' $MODEL/config.json; then
    INK=1; ink_size; o_spill=off DRAFT=
    SIZING="$SIZING, Inkling on a $INK_BUDGET GiB Metal budget"
  fi
  if [[ -n $o_snaps ]]; then SNAPS=$o_snaps; elif [[ -n $o_agents && $o_agents == <-> ]]; then SNAPS=$(( o_agents * SNAP_PER )); fi
  # 32 GB class, the 27B 4-bit with its DFlash2 drafter (m6 lane, results/m6-2026-11-28): KV is what the 25.0 GiB
  # budget leaves after the weights and the state slots, ~7.3 - 0.17 x slots GiB (running + snapshots: GDN state plus
  # the drafter's ring), so --agents 16 (16 + 16) left one 16k context of KV (exact 33.3 tok/s at 16 x 16k, fast 83.1).
  # Measured, quick64 x 16k: 8 + 8 beat both more and fewer slots (16 agents: exact 107.9 vs 5 + 5 73.4, 4 + 4 63.8;
  # fast 117.9; 8 agents: exact 103.9 vs 5 + 5 88.9, fast 124.8; 8 x 8k: q27-size's best). So --agents N runs at most 8
  # here, with as many snapshots (unless --snapshots / --kv are given); the rest queue and come back from the SSD tier.
  # The note estimates how many decode at once for agents of --agent-context tokens (default 16384): ~C + 1k each,
  # 64 KiB a token in bf16 (exact), 33 KiB in 8-bit KV (fast).
  ACTX=${o_actx:-16384} AFIT=
  [[ $ACTX == <-> ]] && (( ACTX >= 1024 && ACTX <= 1048576 )) || die "--agent-context must be an integer in 1024..1048576 (got '$ACTX')"
  if (( SNAP_PER == 1 )) && [[ $MNAME == 27b && -n ${DRAFT:-} && $o_draft != none && -n $o_agents && $o_agents == <-> \
        && -z $o_snaps && -z $o_kv ]]; then
    typeset -F kib=64
    typeset -i at_once run=$(( o_agents < 8 ? o_agents : 8 ))
    [[ ${INFERD_PRESET:-exact} == fast || ${KV8:-} == 1 ]] && kib=33
    (( at_once = (7.3 - 0.17 * 2 * run) / ((ACTX + 1024) * kib / 1048576.0) ))
    (( at_once > run )) && at_once=run; (( at_once < 1 )) && at_once=1; AFIT=$at_once
    if (( o_agents > run || at_once < run )); then
      print -u2 -r -- "run.sh: note: $o_agents agents x ${ACTX}-token contexts on this Mac under ${INFERD_PRESET:-exact}: agents $run, snapshots $run, about $at_once decoding at once (KV)$( (( o_agents > run )) && print -r -- "; the other $(( o_agents - run )) wait their turn")$( [[ $o_spill == off ]] && print -r -- ', and with the SSD tier off waiting contexts are re-prefilled' || print -r -- ' and come back from the SSD tier')$( [[ ${INFERD_PRESET:-exact} != fast ]] && print -r -- '; INFERD_PRESET=fast (8-bit KV) holds about twice as many'). --snapshots N or --kv GiB keeps your own sizing."
    fi
    RUNNING=$run SNAPS=$run
  fi
  if [[ $o_spill == off ]]; then
    SPILL_DIR=
  elif [[ -n $o_spill ]]; then
    SPILL_DIR=$o_spill SPILL_GIB=${SPILL_GIB:-$(( SPILL_DEF > 0 ? SPILL_DEF : 64 ))}
  elif [[ -z ${SPILL_DIR:-} ]] && (( SPILL_DEF > 0 )); then  # one directory per port: the tier locks it
    SPILL_DIR=$HOME/Library/Caches/inferd/spill-$PORT SPILL_GIB=${SPILL_GIB:-$SPILL_DEF}
  fi
  venv=${INFERD_VENV:-$HOME/.venvs/inferd}
  [[ -z ${PY:-} && -x $venv/bin/python ]] && PY=$venv/bin/python
  export DRAFT=${DRAFT:-} SPILL_DIR=${SPILL_DIR:-}
  [[ -n ${SPILL_GIB:-} ]] && export SPILL_GIB
  [[ -n ${MTP:-} ]] && export MTP
else
  PORT=${1:-8300} RUNNING=${2:-64} STEP=${3:-2048} KV=${4:-96} SNAPS=${5:-96} MAXCTX=${6:-131072}
fi
int_in port "$PORT" 1 65535
LOGS=${INFERD_LOGS:-$HOME/inference/logs}
STOP_WAIT=${STOP_WAIT:-60}
int_in STOP_WAIT "$STOP_WAIT" 1 3600

# Engine socket and pid files: an owner-only directory (Codex review R08), never a predictable path in shared /tmp.
RUN=${INFERD_RUN_DIR:-${${TMPDIR:-/tmp}%/}/inferd-$UID}
[[ -L $RUN ]] && die "$RUN is a symlink; refusing"
if [[ -e $RUN ]]; then
  [[ -d $RUN && -O $RUN ]] || die "$RUN is not a directory owned by $USER"
fi
SOCK=$RUN/inferd-$PORT.sock IPID=$RUN/inferd-$PORT.pid SPID=$RUN/serve-$PORT.pid
LOGF=$RUN/logs-$PORT  # the log directory the last start used (status reports it, not the current INFERD_LOGS)
SPILLF=$RUN/spill-$PORT  # the SSD tier directory the last start used (clean removes its tier), empty when it was off
LEGACY=/tmp/inferd-$PORT.sock  # where run.sh put the socket before 2026-11-03

alive() { kill -0 "$1" 2>/dev/null }
stop_pid() {  # pid what: SIGTERM, wait up to STOP_WAIT s (inferd flushes the SSD tier on SIGTERM), then SIGKILL
  local pid=$1 i
  alive $pid || return 0
  [[ $(ps -o uid= -p $pid | tr -d ' ') == $UID ]] || die "$2 (pid $pid) is not ours; refusing to stop it"
  kill -TERM $pid 2>/dev/null
  for i in {1..$(( STOP_WAIT * 4 ))}; do alive $pid || return 0; sleep 0.25; done
  print -u2 "run.sh: $2 (pid $pid) did not stop in ${STOP_WAIT}s; SIGKILL"
  kill -KILL $pid 2>/dev/null
  for i in {1..20}; do alive $pid || return 0; sleep 0.25; done
  die "$2 (pid $pid) survived SIGKILL"
}
file_pid() {  # pidfile expected-command-substring -> the pid, if it is alive and still runs what we started
  [[ -f $1 ]] || return 1
  local pid=$(<$1)
  [[ $pid == <-> ]] && alive $pid && [[ $(ps -o command= -p $pid) == *$2* ]] && print -r -- $pid
}
holders() {  # pids listening on the port or holding the socket (current or legacy path)
  local p
  for p in ${(f)"$(lsof -nP -t -iTCP:$PORT -sTCP:LISTEN 2>/dev/null)"} \
           ${(f)"$( [[ -S $SOCK ]] && lsof -t "$SOCK" 2>/dev/null)"} \
           ${(f)"$( [[ -S $LEGACY ]] && lsof -t "$LEGACY" 2>/dev/null)"}; do
    [[ $p == <-> ]] && print -r -- $p
  done | sort -un
}
ours() {  # pid: our front end or engine for this port (by command line), never anything else
  local cmd=$(ps -o command= -p $1)
  [[ $cmd == *frontend/serve.py*--port\ ${PORT}(|\ *) || $cmd == *build/(inferd|ink_server)\ *\ ($SOCK|$LEGACY)(|\ *) ]]
}
stop_all() {  # -> 0, after stopping our processes on PORT; a holder we do not recognise is reported (start: fatal)
  local pid n=0 foreign=0
  pid=$(file_pid "$SPID" "frontend/serve.py") && { stop_pid $pid "front end"; n=$((n + 1)); }
  rm -f -- "$SPID"
  pid=$(file_pid "$IPID" "$SOCK") && { stop_pid $pid "inferd"; n=$((n + 1)); }
  rm -f -- "$IPID"
  for pid in $(holders); do  # started before the pid files existed, or by an older run.sh (socket in /tmp)
    if ours $pid; then stop_pid $pid "pid $pid on port $PORT"; n=$((n + 1))
    else print -u2 -r -- "run.sh: port $PORT / its socket is held by pid $pid ($(ps -o command= -p $pid)); not ours, left alone"; foreign=1
    fi
  done
  for s in $SOCK $LEGACY; do  # stale sockets of ours
    [[ -S $s && -O $s && ! -L $s ]] && [[ -z $(lsof -t "$s" 2>/dev/null) ]] && rm -f -- "$s"
  done
  [[ $CMD == stop ]] && print "run.sh: stopped $n process(es) on port $PORT"
  (( foreign == 0 )) || [[ $CMD == stop ]] || die "port $PORT is in use by a process run.sh did not start"
  return 0
}

if [[ $CMD == stop ]]; then
  stop_all
  exit 0
fi
if [[ $CMD == clean ]]; then  # the port's SSD tier, only when nothing of ours or anyone else's serves the port
  spid=$(file_pid "$SPID" "frontend/serve.py") || spid=
  ipid=$(file_pid "$IPID" "$SOCK") || ipid=
  [[ -z $spid$ipid && -z $(holders) ]] || die "a server is running on port $PORT: run.sh stop $PORT first"
  def=$HOME/Library/Caches/inferd/spill-$PORT dir=
  [[ -f $SPILLF && ! -L $SPILLF ]] && dir=$(<$SPILLF)
  dir=${dir:-$def}
  tier=$dir/inferd-spill lock=$dir/inferd-spill.lock
  if [[ ! -e $tier && ! -e $lock ]]; then
    print -r -- "run.sh: no SSD tier for port $PORT in $dir; nothing to clean"
    exit 0
  fi
  [[ -e $tier && ( -L $tier || ! -d $tier || ! -f $tier/.inferd-owner ) ]] &&
    die "$tier is not an inferd SSD tier (no .inferd-owner); left alone"
  [[ -e $lock && -n $(lsof -t -- "$lock" 2>/dev/null) ]] && die "$lock is held by a running inferd; left alone"
  kb=0; [[ -d $tier ]] && kb=$(du -sk -- "$tier" | cut -f1)
  rm -rf -- "$tier" && rm -f -- "$lock" || die "could not remove $tier"
  [[ $dir == $def ]] && rmdir -- "$dir" 2>/dev/null
  rm -f -- "$SPILLF"
  print -r -- "run.sh: removed the SSD tier for port $PORT: $tier ($(printf %.1f $(( kb / 1048576.0 ))) GiB)"
  exit 0
fi
if [[ $CMD == status ]]; then
  spid=$(file_pid "$SPID" "frontend/serve.py") || spid=
  ipid=$(file_pid "$IPID" "$SOCK") || ipid=
  print -r -- "port      $PORT"
  print -r -- "front end ${spid:-not running}${spid:+  ($(ps -o command= -p $spid))}"
  print -r -- "inferd    ${ipid:-not running}${ipid:+  ($(ps -o command= -p $ipid))}"
  print -r -- "socket    $SOCK$([[ -S $SOCK ]] && print ' (present)' || print ' (absent)')"
  print -r -- "pid files $SPID $IPID"
  if [[ -f $LOGF && ! -L $LOGF ]]; then
    L=$(<$LOGF)
    print -r -- "logs      $L/inferd-$PORT.log $L/serve-$PORT.log (from the last start)"
  else
    print -r -- "logs      $LOGS/inferd-$PORT.log $LOGS/serve-$PORT.log (INFERD_LOGS; no start recorded)"
  fi
  for pid in $(holders); do
    [[ $pid == ($spid|$ipid) ]] || print -r -- "other     pid $pid holds the port or a socket: $(ps -o command= -p $pid)"
  done
  [[ -n $spid && -n $ipid ]] && exit 0 || exit 3
fi

int_in max_running "$RUNNING" 1 4096
int_in step_tokens "$STEP" 1 1048576
[[ $KV == <->(|.<->) ]] && (( KV <= 65536 )) || die "kv_gib must be a number in 0..65536 (got '$KV'; 0 = auto)"
int_in snapshots "$SNAPS" 0 1048576
int_in max_ctx "$MAXCTX" 256 16777216

[[ -n ${MODEL:-} ]] || die "set MODEL to the checkpoint directory (e.g. MODEL=~/models/Qwen3.8-27B-4bit)"
(( ${mmiss:-0} )) || [[ -d $MODEL && -f $MODEL/config.json ]] || need "MODEL=$MODEL is not a checkpoint directory (no config.json)${mhint:-}"
(( ${dmiss:-0} )) || [[ -z ${DRAFT:-} || -f $DRAFT/config.json ]] || need "DRAFT=$DRAFT is not a drafter directory (no config.json)${dhint:-}"
if (( ${INK:-0} )); then
  [[ -x build/ink_server && -f build/inkling.metallib ]] || need "build/ink_server or build/inkling.metallib is missing: run ./build.sh"
  (( INK_FIT )) || print -u2 -r -- "run.sh: warning: Inkling $RUNNING x $MAXCTX does not fit the $INK_BUDGET GiB Metal budget even at 128 prefill rows (estimated $INK_EST GiB): lower --agents or --context"
else
  [[ -x build/inferd && -f build/core.metallib ]] || need "build/inferd or its metallib is missing: run ./build.sh"
fi
if [[ -f build/BUILD-INFO ]]; then  # a release tarball (tools/package.sh): its kernels are for one macOS major
  built=$(sed -n 's/^macos_target //p' build/BUILD-INFO) host=${INFERD_MACOS:-${$(sw_vers -productVersion)%%.*}}
  [[ -z $built || $built == $host ]] ||
    need "this build is for macOS $built and this Mac runs macOS $host: download the macos$host file or build from source"
fi
PY=${PY:-python3}
"$PY" -c 'import fastapi, uvicorn, transformers, jinja2' 2>/dev/null ||
  need "PY=$PY lacks the front end's packages (pip install -r requirements.txt)"
HOST=${INFERD_HOST:-127.0.0.1}
if (( NAMED )); then  # what a named start resolved to, for the dry run and the start message
  mtp=${MTP:-0} spill=off
  [[ -n ${SPILL_DIR:-} ]] && spill="$SPILL_DIR (${SPILL_GIB:-64} GiB)"
  kvs="$KV GiB"; [[ $KV == 0 ]] && kvs="auto"
  [[ -n $DRAFT ]] && drafter=$DRAFT || drafter=none
  [[ $mtp != 0 ]] && drafter="the checkpoint's MTP head (MTP=$mtp)"
  env_line="INFERD_HOME=${(q-)PWD} DRAFT=${(q-)DRAFT}"
  [[ -n ${MTP:-} ]] && env_line+=" MTP=$MTP"
  [[ -n ${SPILL_DIR:-} ]] && env_line+=" SPILL_DIR=${(q-)SPILL_DIR} SPILL_GIB=${SPILL_GIB:-64}"
fi
if (( DRY )); then  # print what a start would run, and start nothing
  print -r -- "model     $MODEL"
  [[ -n $mwhy ]] && print -r -- "          ($mwhy)"
  print -r -- "drafter   $drafter"
  [[ -n $dwhy && $drafter == $DRAFT ]] && print -r -- "          ($dwhy)"
  if (( ${INK:-0} )); then
    print -r -- "sizing    for a $SIZING (this Mac: $RAM_GB GB): agents $RUNNING, max context $MAXCTX, prefill rows $PFROWS (estimated $INK_EST GiB)"
    print -r -- "SSD tier  off"
    print -r -- "engine    cd ${(q-)PWD} && INFERD_HOME=${(q-)PWD} ./build/ink_server ${(q-)MODEL} ${(q-)SOCK} $RUNNING $MAXCTX $RUNNING $PFROWS"
  else
  print -r -- "sizing    for a $SIZING (this Mac: $RAM_GB GB): agents $RUNNING, step tokens $STEP, KV $kvs, snapshots $SNAPS, max context $MAXCTX"
  print -r -- "SSD tier  $spill"
  print -r -- "engine    cd ${(q-)PWD} && $env_line ./build/inferd ${(q-)MODEL} ${(q-)SOCK} $RUNNING $STEP $KV $SNAPS $MAXCTX"
  fi
  print -r -- "front end ${(q-)PY} -I frontend/serve.py --model ${(q-)MODEL} --socket ${(q-)SOCK} --host ${(q-)HOST} --port $PORT"
  print -r -- "logs      $LOGS/inferd-$PORT.log $LOGS/serve-$PORT.log"
  exit 0
fi
mkdir -p -- "$LOGS" || die "cannot create the log directory $LOGS"
LOGS=${LOGS:A}  # absolute, so status run from anywhere names the right files
mkdir -p -m 700 -- "$RUN" || die "cannot create $RUN"
[[ -d $RUN && -O $RUN && ! -L $RUN ]] || die "$RUN is not a directory owned by $USER"
chmod 700 "$RUN" || die "cannot set $RUN to mode 700"
[[ $(stat -f %Lp "$RUN") == 700 ]] || die "$RUN is not mode 700 after chmod"
(( ${#SOCK} < 104 )) || die "socket path $SOCK is too long for a Unix socket; set INFERD_RUN_DIR to a shorter path"

stop_all
(( NAMED )) && [[ -n $mwhy ]] && print -r -- "run.sh: model $MODEL ($mwhy)"
(( NAMED )) && [[ -n $dwhy && $drafter == $DRAFT ]] && print -r -- "run.sh: drafter $DRAFT ($dwhy)"
if (( ${INK:-0} )); then
  print -r -- "run.sh: $MODEL (Inkling, ink_server); sized for a $SIZING: agents $RUNNING, max context $MAXCTX, prefill rows $PFROWS (estimated $INK_EST GiB)"
else
  (( NAMED )) && print -r -- "run.sh: $MODEL, drafter $drafter; sized for a $SIZING: agents $RUNNING, KV $kvs, snapshots $SNAPS, max context $MAXCTX, SSD tier $spill"
fi
if [[ -e $SOCK || -L $SOCK ]]; then  # a stale socket would let the front end start before inferd listens
  [[ -S $SOCK && -O $SOCK && ! -L $SOCK ]] || die "$SOCK exists and is not a socket owned by $USER; refusing"
  rm -f -- "$SOCK" || die "cannot remove the stale socket $SOCK"
fi

rm -f -- "$LOGF"; print -r -- "$LOGS" > "$LOGF"
rm -f -- "$SPILLF"; print -r -- "${SPILL_DIR:-}" > "$SPILLF"
# The logs are emptied here, before anything is launched, and the processes append to them. A `> log` on the
# background command truncates in the forked child, so the wait below could read the previous start's "listening on"
# before the child got to it, end at once, and then fail on the truncated log: "inferd did not start in 360 s" about
# a second after the start, with an empty engine log (mini-m6-2 25 Nov 08:23; the same construct alone loses the race
# in 22 of 400 starts under CPU load). Ready also needs the engine's socket, which cannot predate this start.
: > "$LOGS/inferd-$PORT.log" && : > "$LOGS/serve-$PORT.log" || die "cannot write the logs in $LOGS"
if (( ${INK:-0} )); then
  INFERD_HOME=$PWD nohup ./build/ink_server "$MODEL" "$SOCK" "$RUNNING" "$MAXCTX" "$RUNNING" "$PFROWS" \
    >> "$LOGS/inferd-$PORT.log" 2>&1 < /dev/null &
else
  INFERD_HOME=$PWD DRAFT=${DRAFT:-} nohup ./build/inferd "$MODEL" "$SOCK" "$RUNNING" "$STEP" "$KV" "$SNAPS" "$MAXCTX" \
    >> "$LOGS/inferd-$PORT.log" 2>&1 < /dev/null &
fi
print -r -- $! > "$IPID"
ipid=$!
t0=$SECONDS
ready() { [[ -S $SOCK ]] && grep -q "listening on" "$LOGS/inferd-$PORT.log" 2>/dev/null }  # the socket: removed above
for i in {1..720}; do
  ready && break
  alive $ipid || { print -u2 'inferd died:'; tail -5 "$LOGS/inferd-$PORT.log"; rm -f -- "$IPID"; exit 1; }
  sleep 0.5
done
ready || { stop_pid $ipid inferd; die "inferd did not start in $(( SECONDS - t0 )) s (it waits up to 360 s)"; }
[[ -S $SOCK && -O $SOCK ]] || { stop_pid $ipid inferd; die "inferd's socket $SOCK is missing or not ours"; }
[[ $(stat -f %Lp "$SOCK") == 600 ]] || print -u2 "run.sh: warning: $SOCK is not mode 600 (its directory is 700)"

INFERD_MAX_MODEL_LEN=$MAXCTX nohup "$PY" -I frontend/serve.py --model "$MODEL" --socket "$SOCK" --host "$HOST" \
  --port "$PORT" >> "$LOGS/serve-$PORT.log" 2>&1 < /dev/null &  # the cap: /v1/models max_model_len (env: argv unchanged)
print -r -- $! > "$SPID"
spid=$!
[[ $HOST == (0.0.0.0|::|\[::\]) ]] && CHECK=127.0.0.1 || CHECK=$HOST
[[ $CHECK == *:* ]] && CHECK="[$CHECK]"
health() {  # the key goes to curl on stdin, not on its command line
  if [[ -n ${INFERD_API_KEY:-} ]]; then
    print -r -- "header = \"Authorization: Bearer $INFERD_API_KEY\"" | curl -sf -K - "http://$CHECK:$PORT/health" >/dev/null
  else
    curl -sf "http://$CHECK:$PORT/health" >/dev/null
  fi
}
for i in {1..240}; do health && break; alive $spid || break; sleep 0.5; done
health || { print -u2 'front end failed:'; tail -5 "$LOGS/serve-$PORT.log"; stop_pid $spid "front end"
             stop_pid $ipid inferd; rm -f -- "$SPID" "$IPID"; exit 1; }
print "up on $HOST:$PORT (inferd pid $ipid, front end pid $spid, socket $SOCK)"
cat -- "$LOGS/inferd-$PORT.log"
# An explicit kv_gib over Metal's working-set budget: inferd lowers the pool to fit (or warns with KV_FIT=0); say so.
grep -E "KV pool lowered|WARNING: the allocation" "$LOGS/inferd-$PORT.log" | sed 's/^inferd: /run.sh: note: /' >&2 || true
