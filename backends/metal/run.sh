#!/bin/zsh
# Start, stop or inspect inferd + the OpenAI front end on one port.
#   run.sh start --model 27b|27b-8bit|flash-next|inkling|nemochonk|nemochonk-flash|<dir> [--draft <dir>|<name>|none] [--port 8300] [--agents N] [--context N]
#                [--agent-context N] [--kv GiB] [--snapshots N] [--spill <dir>|off] [--exact] [--over-budget] [--dry-run]
#                [--print-config]   load the model as this start would, print every knob as the engine resolved it
#                               (with DRAFT_CHOICE / DRAFT_REASON: which drafter and why), exit; no front end
#                               Knobs also come from the config file ${INFERD_CONFIG:-~/.config/inferd/config}, one
#                               NAME=value a line, under the environment (config_load below; docs/RUN.md)
#                [--kv-min GiB] [--kv-max GiB] [--kv-shared GiB]   elastic KV (issue #24; ELASTIC_KV): see the --kv-min case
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
#                               With an explicit KV pool (the 128 GB and Studio classes, or --kv), the start is planned
#                               against Metal's GPU budget first (mem_plan): weights, scratch, state slots, drafter and KV,
#                               with the KV bytes a token of the preset (exact: bf16; fast / legacy: 8-bit) and the model
#                               family read from the checkpoint. A plan over the budget is fitted: KV above the agents'
#                               contexts first (--agents x (--agent-context + 2560) tokens; never below them), then
#                               snapshot slots (down to one per agent), then agents; what changed and why is printed. What
#                               you set (--agents / --snapshots / --kv) is never changed: if that does not fit, the start is
#                               refused, and a start whose engine reports an allocation over the budget is stopped.
#                               --over-budget (or INFERD_OVER_BUDGET=1) starts it anyway. A Flash-Next checkpoint given
#                               by path gets the flash-next sizing (28 Nov: it got the 27B's 140 GiB / 192 snapshots,
#                               273.6 GiB of 224.0 under exact, and every request failed).
#                               DeepSeek V4.1 Flash checkpoints (config model_type deepseek_v41) start
#                               build/ds_server (Mac Studio class, 512 GB; --over-budget overrides); default
#                               8 x 135168, --agents / --context override.
#                               Mistral NemoChonk Nano 95B-A7B checkpoints (Mistral's consolidated format: params.json
#                               with a hybrid_layer_pattern, no config.json; named model `nemochonk`) start
#                               build/nc_server: agents x context sized to Metal's budget from nc_est (the allocation
#                               fit of 0.8.0's capacity starts) with room for the front end's vision tower; default
#                               64 x 65536 (256 GB+) or 16 x 65536, fewer agents (then shorter contexts) where that does
#                               not fit; the checkpoint's MTP head drafts (depth 1) for starts of up to 4 agents (where it
#                               was measured to pay; nc_server drafts for at most 4 decoding requests); --draft none or
#                               MTP=0|1 overrides. The front end's tokenizer / template view (tools/nc_hfview.py) is
#                               built once per checkpoint in INFERD_CACHE/nc. NemoChonk-Flash 422B-A24B (named model
#                               `nemochonk-flash`, 0.8.1) runs on the same engine on a 512 GB Mac Studio (231 GiB of
#                               weights; refused on smaller Macs, --over-budget overrides), sized the same way from
#                               its own allocation fit.
#                               Removed after v0.7.2 (refused with a pointer to that release): Hy4-flash, GLM-5.3-Flash, GLM-5.3
#                               and the small Qwen3.5 dense builds (0.8B / 2B / 4B / 9B).
#                               DeepSeek: Engram tables (tools/ds_engram_tables.py) and, for a checkpoint without a chat
#                               template, a view with frontend/templates/deepseek-v4.1-flash.jinja, cached in
#                               INFERD_CACHE (~/Library/Caches/inferd); DS_TABLES overrides the tables file.
# A release tarball (tools/package.sh) carries build/BUILD-INFO: any start refuses a build for another macOS major, or for a
#                               newer macOS than this one (macos_min).
#                [--quant keep|a8|a4]  LOAD_QUANT for this start: a bf16 / HF / GGUF checkpoint quantised at load to MLX
#                               affine 8 / 4-bit (LOSSY, named, in no preset; keep = the checkpoint's own format)
#   run.sh start --model <file.gguf> [--tokenizer <folder>] [--quant a8|a4|keep] [options above]
#                               a llama.cpp GGUF file (0.5.1; architecture qwen35: Qwen3.5 / 3.6 / 3.8 dense), served text
#                               only. The engine dequantises it at load (--quant: keep = bf16, a8 / a4 = MLX 8 / 4-bit on
#                               top, LOSSY); without --quant a start whose bf16 does not fit this Mac's GPU budget is
#                               refused with the rows that do (run.sh plan prints the table). The front end's tokenizer,
#                               chat template and stop ids come from the GGUF's own metadata (frontend/gguf_view.py builds
#                               a view in INFERD_CACHE/gguf), or from --tokenizer <folder> (a Hugging Face folder with
#                               tokenizer.json / tokenizer_config.json, e.g. the MLX checkpoint's, checked against the
#                               GGUF's vocabulary). A file is taken as GGUF by its magic, not its name: an Ollama blob
#                               (sha256-...) is served through a <name>.gguf link in INFERD_CACHE/gguf/links.
#   run.sh plan <model dir|file.gguf> [--machine this|m6|m5pro|studio] [--agents N]   the dry-run start-up table:
#                               build/load_plan (headers only: GiB, start-up cold / cached, fit, KV headroom per --quant)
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
# INFERD_API_KEY or INFERD_API_KEYS_FILE; not HOST, which zsh sets to the machine name),
# INFERD_API_KEY (bearer token for every HTTP endpoint, full access), INFERD_API_KEYS_FILE (scoped keys, mode 600:
# `python3 frontend/serve.py --help`), INFERD_AUDIT_LOG, STOP_WAIT (seconds to wait for a graceful stop, 60).
# Trust model: one trusted local user (README "Security and limits"); `python3 frontend/serve.py --help` lists the
# front end's limits.
# VISION (default 1 since 0.7.1, user rule: vision on by default): the server takes images, and auto KV sizing leaves ~1 GiB
# (budgets <= 64 GiB) for the front end's MLX vision tower, so image work on a full 32-64 GB machine does not hit a GPU
# out-of-memory step failure. Only checkpoints with a vision_config reserve it. VISION=0 opts out (text-only fleets on a
# 32 GB Mac get that 1 GiB back as KV).
# Qwen4-35B-A3B's drafter: --draft (a name, a directory or none), then DRAFT / MTP from the environment or the config file,
# then DRAFT_CHOICE (auto | mtp | q4-dflash | q4-dflash-inco | none; environment, then config file), else the
# per-machine table Q4_DRAFT_TABLE (q4_drafter below; docs/RUN.md): the fastest drafter measured for this chip class
# and --agents band that is on disk and passes the memory guard. `run.sh: drafter:` says which and why.
# DRAFT_AUTO_AGENTS > 0 (0.7.1's opt-in by --agents, with DRAFT_AUTO_MAX_AGENTS) still replaces the table when set.
# Small machines: kv_gib 0 sizes the pool from what is left. 32 GB (M6): `run.sh 8300 16 512 0 8 32768` with DRAFT
# set and SPILL_DIR on (the drafter wins there: 1 stream 39 vs 9.5 tok/s, 16 agents x 8k 89 vs 64; README "Sizing").
# M3/M4 (no neural accelerators): keep the drafter on for 1-8 agents (1.3-1.7x); at 16 agents on and off are level in
# total throughput (M4 Pro 4k, 2 trials each: 74 / 68 vs 64 / 68 tok/s), and DRAFT unset halves the first-token wait.
# A start first stops what this script started on the same port (as `run.sh stop`); it never kills by command-line
# pattern, and refuses if a process it does not recognise holds the port.
emulate -L zsh
setopt no_unset pipe_fail
VISION_ENV=${+VISION}  # for the config file: VISION=0 there applies unless the environment set VISION
export VISION=${VISION:-1}  # vision on by default (see the VISION note above); VISION=0 opts out
SELF=${0:A} ORIG_PWD=$PWD  # named start: relative --model / --draft / --spill paths are the caller's
cd "${0:A:h}" || exit 1

die() { print -u2 -r -- "run.sh: $*"; exit 1; }
int_in() {  # name value lo hi
  [[ $2 == <-> ]] && (( $2 >= $3 && $2 <= $4 )) || die "$1 must be an integer in $3..$4 (got '$2')"
}
DRY=0 NAMED=0 PRINTCFG=0
need() {  # a check that stops a start; a dry run reports it and goes on
  if (( DRY )); then print -u2 -r -- "run.sh: warning (dry run): $*"; else die "$*"; fi
}
# The config file: ${INFERD_CONFIG:-~/.config/inferd/config}, read by `run.sh start`. One knob a line,
# `NAME=value` (any knob of `./build/inferd --knobs`, e.g. DRAFT_CHOICE=q4-dflash or INFERD_PRESET=fast); `#` starts a
# comment, blank lines are skipped, a value may be quoted, and a leading ~/ is the home directory. Nothing is evaluated.
# The environment wins: a knob already set there keeps its value (the command line wins over both). A name that is not
# a knob stops the start, so a typo does not silently do nothing. CFG_SET: the names the file set (for the start lines).
CFG_FILE= CFG_SET=()
config_load() {
  setopt local_options extended_glob
  local f=${INFERD_CONFIG:-$HOME/.config/inferd/config} line n v no=0
  local -a names
  if [[ -n ${INFERD_CONFIG:-} ]]; then [[ -f $f && -r $f ]] || die "INFERD_CONFIG=$f is not a readable file"
  else [[ -f $f && -r $f ]] || return 0; fi
  CFG_FILE=$f
  [[ -x build/inferd ]] && names=(${(f)"$(./build/inferd --knobs 2>/dev/null | awk -F'\t' '$0 !~ /^#/ { print $1 }')"})
  while IFS= read -r line || [[ -n $line ]]; do
    no=$(( no + 1 ))
    line=${line%%[[:space:]]#\#*}; line=${${line##[[:space:]]#}%%[[:space:]]#}
    [[ -z $line ]] && continue
    [[ $line == [A-Z][A-Z0-9_]#[[:space:]]#=* ]] || die "$f line $no: not NAME=value: $line"
    n=${${line%%=*}%%[[:space:]]#} v=${${line#*=}##[[:space:]]#}
    [[ $v == \"*\" || $v == \'*\' ]] && v=${${v[2,-1]}[1,-2]}
    [[ $v == '~'/* ]] && v=$HOME/${v#'~'/}
    (( ${#names} )) && (( ! ${names[(Ie)$n]} )) && die "$f line $no: $n is not an inferd knob (./build/inferd --knobs lists them)"
    if (( ${+parameters[$n]} )) && [[ ${parameters[$n]} == *export* ]] && { [[ $n != VISION ]] || (( VISION_ENV )); }; then
      continue  # the environment wins (VISION: run.sh's own default of 1 does not count)
    fi
    export $n=$v
    CFG_SET+=($n)
  done < $f
}
cfg_src() { (( ${CFG_SET[(Ie)$1]} )) && print -r -- "config file $CFG_FILE" || print -r -- "environment"; }
# Models removed from main after v0.7.2 (tier 3; config.json model_type -> name and the tag of the last commit that
# serves them). A checkpoint of one of them is refused at once, even in a dry run, with one message.
REMOVED_TYPES=(
  hy_v4_flash  "Hy4-flash"     last-with-hy4
  glm5_next    "GLM-5.3-Flash" last-with-glm53
  glm_moe_dsa  "GLM-5.3"       last-with-glm53
)
cfg_value() {  # file keypath... -> the first key path that holds a plain value (a name or a number)
  # A value counts only on exit 0 and when it is one plain token. On macOS 15 (the CI runner) a missing key made
  # `$(plutil -extract a ... || plutil -extract b ...)` capture more than b's value (plutil's message for a, it seems),
  # so a GLM-5.3 config (model_type only under text_config) was not refused.
  local f=$1 k v; shift
  for k; do
    v=$(plutil -extract $k raw -o - $f 2>/dev/null) && [[ -n $v && $v != *[^[:alnum:]_.-]* ]] &&
      { print -r -- $v; return 0 }
  done
  return 1
}
removed_check() {
  [[ -n ${MODEL:-} && -f $MODEL/config.json ]] || return 0
  local i mt=$(cfg_value $MODEL/config.json model_type text_config.model_type)
  for (( i = 1; i < ${#REMOVED_TYPES}; i += 3 )); do
    [[ $mt == ${REMOVED_TYPES[i]}* ]] &&
      die "${REMOVED_TYPES[i+1]} ($MODEL, model_type $mt) is no longer supported: v0.7.2 is the last release that serves it (git tag ${REMOVED_TYPES[i+2]}; https://github.com/Incept5-AI/inferd/releases/tag/v0.7.2)"
  done
  # The small Qwen3.5 dense builds (0.8B / 2B / 4B / 9B: hidden size 1024 / 2048 / 2560 / 4096). They run on the 27B's own
  # model class, which stays, so only this start refuses them.
  if [[ $mt == (qwen3_5|qwen3_5_text) ]]; then
    local h=$(cfg_value $MODEL/config.json text_config.hidden_size hidden_size)
    [[ $h == (1024|2048|2560|4096) ]] &&
      die "the small Qwen3.5 dense models ($MODEL, hidden size $h: the 0.8B / 2B / 4B / 9B builds) are no longer supported: v0.7.2 is the last release that serves them (git tag last-with-qwen35-small; https://github.com/Incept5-AI/inferd/releases/tag/v0.7.2)"
  fi
  return 0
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
#   head copy; + 1.0 with INK_DSPARK=1, the drafter, not fitted; + 1.6 + 0.022 N with INK_DFLASH), plus a 0.15 GiB margin.
# The prefill scratch (rows x ctx) is what decides capacity on the 32 GB M6: 4 x 21,504 at 1024 rows needs 26.0 GiB of
# its 25.0, at 512 rows 23.8. Budget: INFERD_METAL_GIB, else 25.0 below 48 GB, 51.8 below 128 GB (measured), else
# 0.75 / 0.87 x RAM (estimates). INK_PF_ROWS sets the rows (no search). Defaults: 4 agents (32 GB), 16 (64 GB),
# 32 (128 GB), 64 (256 GB+), max context 21,504 (a 16k agent context with room for its turns).
ink_est() {  # N ctx rows -> estimated GiB in REPLY
  local -F e=$(( 17.66 + 0.3206 * $1 + 3.0766e-5 * $1 * $2 + 1.8196e-7 * $3 * $2 + 4.32e-4 * $3 ))
  (( ${FV51:-0} )) && e=$(( e - 12.5 ))  # FV51MAC1 keeps MoE + attn + head packed (~5.2 GiB weights vs ~17.7 GiB Inkling)
  [[ ${INFERD_PRESET:-} == fast ]] && e=$(( e + 0.453 ))
  [[ ${INK_DSPARK:-0} == 1 && -z ${INK_DFLASH:-} ]] && e=$(( e + 1.0 ))
  [[ -n ${INK_DFLASH:-} ]] && e=$(( e + 1.6 + 0.0218 * $1 ))  # the DFlash2 draft (0.99 GB bf16 + 0.4 GB 8-bit copies, INK_DFLASH_BITS=8) + its 8-bit rings, ~22 MB a slot (not fitted)
  REPLY=$(printf %.1f $e)
}
# Inkling's drafter (0.5.2: Inco AI's DFlash2 draft by default). In order: --draft none (no
# drafts), --draft <dir> (that DFlash2 draft), INK_DFLASH=<dir> or INK_DSPARK=1 from the environment (kept), else the
# incoai/Inkling-2-Mini-DFlash2 copy a named start resolved (or, for a checkpoint path, the one model_find finds for
# `inkling`), else the checkpoint's own DSpark head (mtp.safetensors), else none. Every choice keeps the reply: drafts
# are verified on the target (drafted == plain). -> INK_DFLASH, INK_DSPARK (exported), INK_DRAFTER (what, for the
# start-up line).
ink_drafter() {
  local d= why=
  if [[ ${o_draft:-} == none ]]; then INK_DFLASH= INK_DSPARK=0 INK_DRAFTER="none (--draft none)"
  elif [[ -n ${o_draft:-} ]]; then d=$o_draft why="--draft"
  elif [[ -n ${INK_DFLASH:-} ]]; then d=$INK_DFLASH why="INK_DFLASH"
  elif [[ ${INK_DSPARK:-} == 1 ]]; then INK_DFLASH= INK_DRAFTER="DSpark, the checkpoint's own head (INK_DSPARK=1)"
  else
    if [[ ${MNAME:-} == inkling ]]; then (( ${dmiss:-0} )) || { d=${DRAFT:-} why=${dwhy:-found}; }
    elif model_info inkling && model_find draft; then d=$FOUND why=$FOUND_WHY
    fi
    if [[ -z $d ]]; then
      INK_DFLASH=
      if [[ -f ${MODEL:-}/mtp.safetensors ]]; then
        INK_DSPARK=1 INK_DRAFTER="DSpark, the checkpoint's own head (incoai/Inkling-2-Mini-DFlash2 not found: ./install.sh --model inkling fetches it)"
      else INK_DSPARK=0 INK_DRAFTER="none (no DFlash2 draft found, and the checkpoint has no mtp.safetensors)"; fi
    fi
  fi
  if [[ -n $d ]]; then
    [[ -f $d/config.json ]] && grep -q '"DFlash2DraftModel"' $d/config.json ||
      need "the Inkling drafter $d (${why}) is not a DFlash2 draft directory (no config.json naming DFlash2DraftModel)"
    INK_DFLASH=$d INK_DSPARK=0 INK_DRAFTER="DFlash2 $d (${why}; ${INK_DFLASH_BITS:-8}-bit linears)"
  fi
  export INK_DFLASH INK_DSPARK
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
# Metal's GPU budget (recommendedMaxWorkingSetSize) in GiB, in REPLY: INFERD_METAL_GIB, else iogpu.wired_limit_mb when
# set (a Mac Studio M5 Ultra 256 GB: 229376 -> 224.0) and the RAM is not overridden, else from the RAM: 0.78 x below 48 GB (M6 32 GB:
# 25.0; M4 Max 36 GB: 28), 0.81 x below 128 GB (M5 Pro 64 GB: 51.8), RAM - 32 from 128 GB (Studio 256 / 512: 224.0 /
# 480.0, both measured; the 128 GB laptop's 96 is an estimate).
metal_budget() {
  local wl
  if [[ -n ${INFERD_METAL_GIB:-} ]]; then
    [[ $INFERD_METAL_GIB == <->(|.<->) ]] || die "INFERD_METAL_GIB must be a number (got '$INFERD_METAL_GIB')"
    REPLY=$INFERD_METAL_GIB
  elif [[ -z ${INFERD_RAM_GB:-} ]] && wl=$(/usr/sbin/sysctl -n iogpu.wired_limit_mb 2>/dev/null) && [[ $wl == <-> ]] && (( wl > 0 )); then
    REPLY=$(printf %.1f $(( wl / 1024.0 )))
  else
    REPLY=$(printf %.1f $(( RAM_GB < 48 ? 0.78 * RAM_GB : RAM_GB < 128 ? 0.81 * RAM_GB : RAM_GB - 32.0 )))
  fi
}
# NemoChonk Nano (build/nc_server, 0.8.0): nc_server allocates every slot's KV, indexer keys and GDP state at start,
# so its allocation (GiB) is a function of agents N, context C and options only. Least-squares fit of 56 actual starts
# (results/nemochonk-2026-12-17, the 512 GB Mac Studio; max error 0.05-0.14 GiB; confirmed by the 256 GB Mac Studio starts at the predicted
# maxima, 751 x 16,384 -> 218.2 GiB): exact 54.14 + 11.434 x N C / 1e6 + 0.0311 N + 1.94 C / 1e6; MTP head
# 56.05 + 12.930 N C / 1e6 + 0.0319 N + 1.73 C / 1e6; the KV8 + IXQ=2 opt-ins (NC_KV8=1 NC_IXQ=2) 54.13 + 4.885 N C
# / 1e6 + 0.0303 N + 1.91 C / 1e6 (with MTP 56.05 + 5.575, 0.0306, 1.68). Plus 5.7 GiB for the front end's vision tower
# at its largest image (1540 x 1540, bf16-stored weights) and a 0.5 GiB margin.
# NemoChonk-Flash 422B-A24B (0.8.1, NC_FLASH=1): least-squares fit of 20 actual starts on the 512 GB Mac Studio (1 x 8k
# .. 64 x 64k and 1 x 1M; max error 0.05 / 0.20 GiB): 231.65 + 17.167 N C / 1e6 + 0.0628 N + 1.89 C / 1e6; MTP head
# 238.05 + 18.606 N C / 1e6 + 0.0681 N + 1.68 C / 1e6 (the same tower and margin as Nano). Default 64 x 65536: ~321 GiB.
# These starts had room for 512 prompt rows a step. Now it is NC_PF_IDLE rows (nc_server: 8,192 with 192 GB or more, else 2,048), and
# each takes 4 bytes a token of context (the indexer's scores) and s / 1,024 GiB of other scratch (from the buffers' sizes; Nano:
# within 0.1 GiB of 20 starts on the 256 GB Mac Studio, 1 to 128 agents x 8,192 to 98,304, with 2,048 and 8,192 rows).
nc_est() {  # N C MTP(0|1) -> estimated GiB in REPLY (the engine's allocation + the tower + the margin); NC_FLASH=1: Flash
  local -F f a b c s
  local -i rows=${NC_PF_IDLE:--1}
  (( rows < 0 )) && rows=$(( RAM_GB >= 192 ? 8192 : 2048 ))
  if (( ${NC_FLASH:-0} )); then  # Flash: exact only (its 8-bit caches were not measured; NC_KV8 keeps this, larger, estimate)
    if (( $3 )); then f=238.05 a=18.606 b=0.0681 c=1.68 s=0.75; else f=231.65 a=17.167 b=0.0628 c=1.89 s=0.68; fi
  elif [[ ${NC_KV8:-0} == 1 ]]; then
    if (( $3 )); then f=56.05 a=5.575 b=0.0306 c=1.68 s=0.43; else f=54.13 a=4.885 b=0.0303 c=1.91 s=0.39; fi
  else
    if (( $3 )); then f=56.05 a=12.930 b=0.0319 c=1.73 s=0.43; else f=54.14 a=11.434 b=0.0311 c=1.94 s=0.39; fi
  fi
  (( rows > 512 )) && f=$(( f + (rows - 512) * (s / 1024 + 4.0 * $2 / 1073741824) ))
  REPLY=$(printf %.1f $(( f + a * $1 * $2 / 1e6 + b * $1 + c * $2 / 1e6 + 5.7 + 0.5 )))
}
nc_size() {  # -> RUNNING MAXCTX STEP NC_MTP NC_EST NC_BUDGET NC_FIT; agents / context the user set are never changed
  if (( ${NC_FLASH:-0} )); then [[ -n $o_agents ]] || RUNNING=64
  else [[ -n $o_agents ]] || RUNNING=$(( RAM_GB >= 256 ? 64 : 16 )); fi
  [[ -n $o_ctx ]] || MAXCTX=65536
  int_in agents "$RUNNING" 1 4096
  int_in max_ctx "$MAXCTX" 2048 1048576
  STEP=512 NC_FIT=0
  metal_budget; NC_BUDGET=$REPLY
  local -F bud=$REPLY
  nc_mtp() {
    if [[ ${o_draft:-} == none ]]; then NC_MTP=0
    elif [[ -n ${MTP:-} ]]; then [[ $MTP == 0 ]] && NC_MTP=0 || NC_MTP=1
    else (( RUNNING <= 4 )) && NC_MTP=1 || NC_MTP=0; fi
  }
  while true; do
    nc_mtp; nc_est $RUNNING $MAXCTX $NC_MTP; NC_EST=$REPLY
    (( NC_EST <= bud )) && { NC_FIT=1; return; }
    if [[ -z $o_agents ]] && (( RUNNING > 1 )); then RUNNING=$(( RUNNING / 2 ))
    elif [[ -z $o_ctx ]] && (( MAXCTX > 8192 )); then MAXCTX=$(( MAXCTX / 2 ))
    else return; fi
  done
}
# The allocation a start will make, in GiB (mem_est N S KV -> REPLY; mem_parts sets the pieces), from ckpt_mem's facts
# and terms fitted to the engine's start-up "memory:" lines (results/runsize-2026-11-28; error <= ~1 GiB on the
# Flash-Next, 27B, 35B-A3B and GLM-5.3 lines; GLM-5.3 itself was removed after v0.7.2):
#   weights (headers) + scratch + (N + S) slots + drafter + KV
#   scratch: rows = max(step, Flash-Next's 8192-row prefill step) + 16 N; dense Qwen3.5 0.1 + rows x hidden x 130 B,
#     MoE (35B-A3B) and Gemma / Glimmer (not fitted) 0.1 / 1.0 + rows x hidden x 300 B, Flash-Next 8.8 + 0.0065 N
#   drafter: Flash-Next MTP 12.0 + 0.032 N; Qwen4-35B-A3B MTP 2.2 + 0.01 N (M5 Pro, 9 agents: 2.3); Qwen4-35B-A3B + DFlash2
#     0.55 + 0.0064 (N + S) + 0.0014 x verify rows; DFlash2 (dense targets) 1.6 + 0.0204 (N + S) + 0.028 N (rings and verify tapes)
mem_parts() {  # N S -> MP_W MP_SCR MP_STATE MP_DRAFT (GiB)
  local -i n=$1 s=$2 rows=$(( (STEP > MP_PF ? STEP : MP_PF) + 16 * $1 ))
  typeset -gF MP_W MP_SCR MP_STATE MP_DRAFT
  MP_W=$(( MEM_W / 1073741824.0 ))
  case $MEM_FAM in
    qwen4) MP_SCR=$(( 8.8 + 0.0065 * n )) ;;
    qwen35) MP_SCR=$(( 0.1 + rows * MEM_HIDDEN * 130.0 / 1073741824 )) ;;
    qwen35moe) MP_SCR=$(( 0.1 + rows * MEM_HIDDEN * 300.0 / 1073741824 )) ;;
    *) MP_SCR=$(( 1.0 + rows * MEM_HIDDEN * 300.0 / 1073741824 )) ;;
  esac
  MP_STATE=$(( (n + s) * MEM_SLOT / 1073741824.0 ))
  MP_DRAFT=0
  if [[ $MEM_FAM == qwen4 ]] && (( MP_MTP )) && (( ${Q4MOE:-0} )); then MP_DRAFT=$(( 2.2 + 0.01 * n ))  # Qwen4-35B-A3B's head
  elif [[ $MEM_FAM == qwen4 ]] && (( MP_MTP )); then MP_DRAFT=$(( 12.0 + 0.032 * n ))
  elif [[ $MEM_FAM == qwen4 && -n ${DRAFT:-} ]] && (( ${Q4MOE:-0} )); then  # Qwen4-35B-A3B + a DFlash2 drafter (RadixArk's):
    # its rings 0.44 + 0.0064 GiB a slot (0.47 at 4 slots, 0.56 at 18) and verify scratch 0.107 + 0.0014 GiB a row
    # (0.13 at 16 rows, 0.21 at 72), up to 8 rows a decoder (the M6's start lines: 0.5 GiB at 2 agents, 0.7 at 8)
    local -i vr=$(( 8 * n > 128 ? 128 : 8 * n ))
    MP_DRAFT=$(( 0.44 + 0.0064 * (n + s) + 0.107 + 0.0014 * vr ))
  elif [[ -n ${DRAFT:-} ]]; then MP_DRAFT=$(( 1.6 + 0.0204 * (n + s) + 0.028 * n ))
  fi
}
mem_est() { mem_parts $1 $2; REPLY=$(( MP_W + MP_SCR + MP_STATE + MP_DRAFT + $3 )) }
# N -> GiB of KV for N agents' contexts: --agent-context plus 2,560 tokens of turns each (the 160 / 256-agent Flash-Next
# lines gave each agent 18.75k / 18.9k of KV for 16k contexts and 3 turns: results/fn256-2026-11-26)
kv_ctx() { REPLY=$(( $1 * (ACTX + 2560.0) * MP_BPT / 1073741824 )) }
gib1() { printf %.1f $1 }
trunc1() { local -i t=$(( $1 * 10 )); REPLY=$(printf %.1f $(( t / 10.0 ))) }  # GiB, rounded down to 0.1
ceil1() { local -i t=$(( $1 * 10 )); (( t < $1 * 10 )) && t+=1; REPLY=$(printf %.1f $(( t / 10.0 ))) }  # ... up
# A GGUF file (0.5.1): recognised by its magic, whatever its name. The engine opens a GGUF by its .gguf name, so a file
# without one (an Ollama blob) is served through a link named <file>.gguf in INFERD_CACHE/gguf/links/<hash of its path>.
# Run once, before the memory plan (named start) or before the checks (positional form).
GGUF=0 GGUF_SRC= GGUF_DONE=0 GGUF_ARCH= BASALT=0 FV51=0 FV51_SRC=
CACHE=${INFERD_CACHE:-$HOME/Library/Caches/inferd}
gguf_detect() {
  GGUF_DONE=1
  # A Fermion FV51MAC1 container (Neutrino-2, magic FV51MAC1): served by build/ink_server (src/formats/fv51.h).
  if [[ -n ${MODEL:-} && -f $MODEL && $(head -c 8 -- "$MODEL" 2>/dev/null) == FV51MAC1 ]]; then
    FV51=1 FV51_SRC=${MODEL:A}
    return 0
  fi
  if [[ -n ${MODEL:-} && -d $MODEL ]]; then
    local fp=($MODEL/neutrino-2-mac.weights(N) $MODEL/*.weights(N))
    local f
    for f in ${(u)fp}; do
      if [[ -f $f && $(head -c 8 -- "$f" 2>/dev/null) == FV51MAC1 ]]; then
        FV51=1 FV51_SRC=${f:A}
        return 0
      fi
    done
  fi
  # A directory of GGUF files (no config.json, no safetensors; e.g. a split Qwen4 download): its first part (sorted,
  # MTP-only files skipped). The engine reads the other parts of a split file itself.
  # A Basalt pack (.basalt, magic BASALTMF; lane basalt): served as a Qwen4 GGUF (src/formats/basalt.h reads it as one
  # shard of the qwen4exp map; frontend/gguf_view.py builds its view). A directory holding one pack is the pack.
  if [[ -n ${MODEL:-} && -d $MODEL && ! -f $MODEL/config.json ]]; then
    local bp=($MODEL/*.basalt(N))
    (( ${#bp} == 1 )) && MODEL=${bp[1]}
  fi
  if [[ -n ${MODEL:-} && -f $MODEL && $(head -c 8 -- "$MODEL" 2>/dev/null) == BASALTMF ]]; then
    GGUF=1 GGUF_SRC=${MODEL:A} GGUF_ARCH=qwen4exp BASALT=1
    return 0
  fi
  if [[ -n ${MODEL:-} && -d $MODEL && ! -f $MODEL/config.json ]]; then
    local gg=($MODEL/*.gguf(N:t))
    gg=(${(o)gg:#mtp-*})
    (( ${#gg} )) && [[ -z $(print -l $MODEL/*.safetensors(N)) ]] && MODEL=$MODEL/${gg[1]}
  fi
  if [[ -n ${MODEL:-} && -f $MODEL ]]; then
    [[ $(head -c 4 -- "$MODEL" 2>/dev/null) == GGUF ]] ||
      die "MODEL=$MODEL is a file but not a GGUF file (no GGUF magic): a checkpoint is a directory or a llama.cpp .gguf file"
    GGUF=1 GGUF_SRC=${MODEL:A}
    # (grep -c reads to the end: grep -q would close the pipe early, and pipefail then fails the test)
    [[ $(head -c 65536 -- "$MODEL" | LC_ALL=C grep -a -c qwen4exp) != 0 ]] && GGUF_ARCH=qwen4exp
    if [[ $MODEL != *.gguf ]]; then
      local glink=$CACHE/gguf/links/$(print -rn -- $GGUF_SRC | shasum -a 256 | cut -c1-16)/${MODEL:t}.gguf
      (( DRY )) || { mkdir -p -m 700 -- ${glink:h} && ln -sfn -- $GGUF_SRC $glink; } || die "cannot create the link $glink"
      print -u2 -r -- "run.sh: note: $MODEL has no .gguf name: the engine opens it through $glink"
      MODEL=$glink
    fi
  elif [[ -n ${o_tok:-} ]]; then
    die "--tokenizer is for a GGUF file (--model <file.gguf>); a checkpoint directory has its own tokenizer"
  fi
}
# gguf_mem: mem_plan's checkpoint facts (ckpt_mem's MEM_*) for a GGUF: the served weights for this LOAD_QUANT (bf16 /
# a8 / a4), the KV bytes a token and the state a slot from build/load_plan (the run.sh plan table), the hidden size
# from the GGUF's metadata (frontend/gguf_view.py --facts). Returns 1 when anything is missing.
gguf_mem() {
  [[ -x build/load_plan ]] || return 1
  local lp row py=${PY:-} h kv sl w
  [[ -z $py && -x ${INFERD_VENV:-$HOME/.venvs/inferd}/bin/python ]] && py=${INFERD_VENV:-$HOME/.venvs/inferd}/bin/python
  [[ -e $MODEL ]] && lp=$(build/load_plan "$MODEL" --machine this 2>/dev/null) || return 1
  case ${LOAD_QUANT:-0} in 8) row=a8 ;; 4) row=a4 ;; *) row=bf16 ;; esac
  w=$(print -r -- "$lp" | awk -v r=$row '$1 == r && $3 == "G" { print $2 }')
  kv=(${=$(print -r -- "$lp" | sed -n 's|.*KV per 32-token block \([0-9.]*\) MiB exact / \([0-9.]*\) MiB fast.*|\1 \2|p')})
  sl=$(print -r -- "$lp" | sed -n 's|.*state per slot \([0-9.]*\) MiB.*|\1|p')
  h=$("${py:-python3}" -I frontend/gguf_view.py --facts "$GGUF_SRC" 2>/dev/null) || return 1
  [[ $w == <->.<-> && ${#kv} == 2 && $sl == <->.<-> && $h == qwen35\ <->* ]] || return 1
  MEM_FAM=qwen35 MEM_HIDDEN=${${=h}[2]} MEM_W=$(( w * 1073741824.0 )) MEM_B16=$(( kv[1] * 1048576.0 / 32 ))
  MEM_B8=$(( kv[2] * 1048576.0 / 32 )) MEM_B4=$(( kv[2] * 1048576.0 / 32 )) MEM_SLOT=$(( sl * 1048576.0 ))
}
# mem_plan: an explicit KV pool (KV > 0) against the budget. Sets MEM_LINE (what the plan allocates), MEM_NOTES
# (what was changed and why, and whether KV holds the agents' contexts) and MEM_OVER (1: still over the budget).
# Fitting: values the user set (--agents, --snapshots, --kv) stay; run.sh's own are cut in this order: KV above the
# agents' contexts (never below: cutting KV below them cost 70% at 160 agents, results/s128-2026-11-07), then snapshot
# slots down to one per agent (the 160-agent line was fitted this way: 352 -> 288 at no measurable cost; below 2 an
# agent the M5 Pro lost 15%, results/q27-size-2026-11-25), then agents. Margin: 2% of budgets above 64 GiB, else 0.5.
mem_plan() {
  MEM_LINE= MEM_NOTES=() MEM_OVER=0
  (( ${INK:-0} )) && return
  [[ $KV != 0 && -n ${MODEL:-} ]] && (( GGUF )) || [[ $KV != 0 && -n ${MODEL:-} && -f $MODEL/config.json ]] || return
  local preset=${INFERD_PRESET:-exact} kvp
  integer kv8=0
  if [[ -n ${KV8:-} ]]; then [[ $KV8 == 1 ]] && kv8=1
  elif [[ $preset == (fast|legacy) ]]; then kv8=1; fi
  typeset -gi MP_MTP=0 MP_PF=0
  [[ -n ${MTP:-} && ${MTP:-0} != 0 ]] && MP_MTP=1
  if (( GGUF )) && ! gguf_mem; then
    MEM_LINE="not estimated (build/load_plan could not read the GGUF)"
    return
  elif (( ! GGUF )) && ! ckpt_mem $MODEL $MP_MTP; then
    MEM_LINE="not estimated (no readable safetensors headers, or a family build/inferd does not serve)"
    return
  fi
  [[ $MEM_FAM == qwen4 ]] && MP_PF=${PREFILL_STEP:-8192}
  [[ $MP_PF == <-> ]] || MP_PF=8192
  [[ $MEM_FAM == gemma4 && ${KV8:-} != 1 ]] && kv8=0  # Gemma-4's rule keeps bf16 KV unless KV8=1
  typeset -gF MP_BPT
  if (( kv8 )) && [[ ${KV4:-0} == 1 ]]; then MP_BPT=$MEM_B4 kvp="4-bit KV"
  elif (( kv8 )); then MP_BPT=$MEM_B8 kvp="8-bit KV"
  else MP_BPT=$MEM_B16 kvp="bf16 KV"; fi
  metal_budget; local -F budget=$REPLY margin room floor need kv0=$KV est
  local kvs0=$KV
  margin=$(( budget > 64 ? 0.02 * budget : 0.5 ))
  local -i n=$RUNNING s=$SNAPS n0=$RUNNING s0=$SNAPS
  local dr=${DRAFT:-}
  local -F per_slot=$(( MEM_SLOT / 1073741824.0 + (${#dr} ? 0.0204 : 0) ))
  local why=()
  mem_est $n $s $KV; est=$REPLY
  if (( est > budget - margin )); then
    why+=("the plan ($n agents, $s snapshots, KV $KV GiB) needs ~$(gib1 $est) GiB of the $(gib1 $budget) GiB GPU budget (margin $(gib1 $margin))")
    if [[ -z $o_kv ]]; then  # 1. KV above the agents' contexts (never below them)
      kv_ctx $n; floor=$(( REPLY < kv0 ? REPLY : kv0 ))
      if (( floor < kv0 )); then
        mem_est $n $s 0; trunc1 $(( budget - margin - REPLY ))
        if (( REPLY < floor )); then ceil1 $floor; fi
        KV=$REPLY; why+=("KV $kvs0 -> $KV GiB (the agents' contexts need $(gib1 $floor))")
      fi
    fi
    mem_est $n $s $KV; est=$REPLY
    if (( est > budget - margin )) && [[ -z $o_snaps ]] && (( per_slot > 0 && s > n )); then  # 2. snapshot slots, to 1 an agent
      mem_est $n 0 $KV
      local -i sf=$(( (budget - margin - REPLY) / per_slot ))
      (( sf < n )) && sf=n
      (( sf < s )) && { s=$sf; why+=("snapshots $s0 -> $s"); }
    fi
    mem_est $n $s $KV; est=$REPLY
    if (( est > budget - margin )) && [[ -z $o_agents ]]; then  # 3. agents (one snapshot each unless --snapshots)
      local -i m
      for (( m = n - 1; m >= 1; m-- )); do
        local -i sm=$s; [[ -z $o_snaps ]] && (( per_slot > 0 )) && (( sm = s < m ? s : m ))
        mem_est $m $sm 0; trunc1 $(( budget - margin - REPLY )); room=$REPLY
        if [[ -n $o_kv ]]; then (( room >= kv0 )) || continue
        else kv_ctx $m; floor=$(( REPLY < kv0 ? REPLY : kv0 )); (( room >= floor && room > 0 )) || continue
        fi
        why=("${(@)why:#KV *}"); why+=("agents $n -> $m")
        (( sm != s )) && why+=("snapshots -> $sm")
        n=$m s=$sm
        if [[ -n $o_kv ]]; then :
        elif (( room < kv0 )); then KV=$(gib1 $room); why+=("KV $kvs0 -> $KV GiB (the agents' contexts need $(gib1 $floor))")
        else KV=$kvs0; fi
        break
      done
    fi
    mem_est $n $s $KV; est=$REPLY
    RUNNING=$n SNAPS=$s
    if (( est > budget - margin )) && [[ -z $o_agents$o_snaps$o_kv ]]; then
      MEM_OVER=1
      mem_est 1 0 0
      MEM_NOTES+=("${why[1]}; this model does not fit this Mac at all (weights $(gib1 $MP_W) GiB, one agent without KV ~$(gib1 $REPLY)): use a Mac with more memory, or pass --over-budget to start it anyway")
    elif (( est > budget - margin )); then
      MEM_OVER=1
      MEM_NOTES+=("${why[1]}; what you set does not fit$( (( ${#why} > 1 )) && print -r -- " even after ${(j:, :)why[2,-1]}"): lower --agents, --snapshots or --kv$( (( kv8 )) || [[ $MEM_FAM == gemma4 ]] || print -r -- ', or INFERD_PRESET=fast (8-bit KV, ~2x the tokens a GiB)'), or pass --over-budget to start it anyway")
    else
      MEM_NOTES+=("${why[1]}: fitted, ${(j:, :)why[2,-1]}")
    fi
  fi
  mem_parts $n $s
  local -F tok=$(( KV * 1073741824 / MP_BPT ))
  kv_ctx $n; need=$REPLY
  MEM_LINE="estimated $(gib1 $est) of $(gib1 $budget) GiB ($MEM_FAM: weights $(gib1 $MP_W), scratch $(gib1 $MP_SCR), $(( n + s )) slots $(gib1 $MP_STATE), drafter $(gib1 $MP_DRAFT), KV $KV = $(printf %.2f $(( tok / 1e6 )))M tokens at $(printf %.0f $MP_BPT) B ($kvp, $preset))"
  local -i fit_n=$(( tok / (ACTX + 2560) ))
  (( KV + 0.05 < need )) && MEM_NOTES+=("KV $KV GiB holds $(printf %.2f $(( tok / 1e6 )))M tokens ($kvp, preset $preset): about $fit_n of the $n agents' contexts of ${ACTX} tokens; the rest wait or are re-prefilled$( (( kv8 )) || [[ $MEM_FAM == gemma4 ]] || print -r -- '; INFERD_PRESET=fast (8-bit KV) holds about twice as many')")
  return 0
}
# Qwen4-35B-A3B: the drafter by agent count (0.7.1, opt-in; off by default, user). With DRAFT_AUTO_AGENTS set (e.g. 4),
# no --draft / DRAFT and MTP not set, a start with DRAFT_AUTO_AGENTS < --agents <= DRAFT_AUTO_MAX_AGENTS (default 128;
# 0 = no bound) drafts with RadixArk's DFlash2 (q4-dflash, blocks of 8) instead of the MTP head, when that drafter is already on this Mac at its pinned revision (it is never downloaded
# here) and the memory estimate leaves KV for the agents' contexts. Why: the MTP head drafts only while at most 4
# sequences decode (MTP_MAX_DEC), while DFlash2 keeps drafting (quick64 8k, UD-IQ4_XS exact, Mac Studio M5 Ultra:
# 16 / 64 / 128 agents 1,497 / 2,360 / 2,675 tok/s against 718 / 1,558 / 2,041; Mac mini M5 Pro 8 / 32 agents 354 / 579
# against 206 / 386), and the head is ahead for one agent (Mac Studio 333-364 against 273). Memory guard: the M5 Pro at
# 64 agents x 16k, KV-bound, lost 13% with DFlash2 (138 / 131 against 160 / 155 tok/s), so a start whose KV with the
# drafter would fall below --agents x (--agent-context + 2,560) tokens, and below what it would be without the drafter,
# keeps the MTP default. The upper bound (128, the largest count measured to gain: Mac Studio +29%): Mac Studio, 384 agents x 4k, fast, DFlash2 2,902 tok/s against 3,288 with no
# drafter (-12%), first-token medians 4.9-9.1 s against 3.3-3.7 s. The choice is made once at start from --agents (the
# slots), not from the live load. Sets DRAFT (and drops run.sh's MTP=1) when it chooses DFlash2; DA_LINE says what and why.
q4_draft_auto() {
  local th=${DRAFT_AUTO_AGENTS:-0} mx=${DRAFT_AUTO_MAX_AGENTS:-128} cur
  [[ $th == <-> ]] || die "DRAFT_AUTO_AGENTS must be a non-negative integer (got '$th'; 0 turns the auto-selection off)"
  [[ $mx == <-> ]] || die "DRAFT_AUTO_MAX_AGENTS must be a non-negative integer (got '$mx'; 0 = no upper bound)"
  (( th == 0 )) && return  # off (the default): 0.7.0's drafter choice, and no line
  export DRAFT_AUTO_AGENTS=$th DRAFT_AUTO_MAX_AGENTS=$mx  # so --print-config shows the values this start used
  if [[ -n ${MTP:-} && $MTP != 0 ]]; then cur="the checkpoint's MTP head"; else cur="none"; fi
  if (( DA_MTP_SET )); then DA_LINE="$cur (MTP=$DA_MTP_ENV set: no auto-selection)"; return; fi
  if [[ ${o_agents:-} != <-> ]]; then
    DA_LINE="$cur (auto: no --agents; q4-dflash is chosen only for --agents above DRAFT_AUTO_AGENTS=$th)"; return
  fi
  if (( o_agents <= th )); then DA_LINE="$cur (auto: --agents $o_agents <= DRAFT_AUTO_AGENTS=$th)"; return; fi
  if (( mx > 0 && o_agents > mx )); then
    DA_LINE="$cur (auto: --agents $o_agents > DRAFT_AUTO_MAX_AGENTS=$mx; DFlash2 costs more than it saves when this many decode at once)"
    return
  fi
  draft_info q4-dflash
  if ! model_find draft || ! draft_pinned $FOUND; then
    DA_LINE="$cur (auto: q4-dflash, $MI_DRAFT_REPO at revision ${MI_DRAFT_REV[1,7]}, is not on this Mac; ./install.sh --model q4-dflash fetches it, 790 MB)"
    return
  fi
  local dd=$FOUND dwhy2=$REPLY
  if ! q4_auto_mem $RUNNING $SNAPS; then
    DA_LINE="$cur (auto: no memory estimate for this checkpoint (build/load_plan), so DFlash2 is not chosen; --draft q4-dflash forces it)"
    return
  fi
  if (( AK_WITH < AK_NEED && AK_WITH < AK_WITHOUT )); then
    DA_LINE="$cur (auto: memory guard: with q4-dflash KV would be ~$(gib1 $AK_WITH) GiB, below the $RUNNING agents' contexts (~$(gib1 $AK_NEED) GiB at $AK_CTX tokens each: $(q4_ctx_why)); --draft q4-dflash forces it)"
    return
  fi
  DRAFT=$dd dwhy="$dwhy2; chosen automatically"
  [[ -z $DA_MTP_ENV ]] && unset MTP
  DA_LINE="q4-dflash (auto: --agents $o_agents > DRAFT_AUTO_AGENTS=$th; MTP drafts only at <=4 decoders) $dd"
}
q4_ctx_why() {  # why AK_CTX tokens an agent, for the guard's line
  if (( AK_CTX < ACTX + 2560 )); then print -r -- "--context $MAXCTX, below --agent-context $ACTX + 2,560 turns"
  else print -r -- "--agent-context $ACTX + 2,560 turns"; fi
}
# q4_auto_mem N S -> AK_WITH, AK_WITHOUT (GiB of KV with / without the DFlash2 drafter) and AK_NEED (GiB for N agents'
# contexts), from build/load_plan's facts for this checkpoint (weights for the LOAD_QUANT row, scratch, state a slot,
# KV bytes a token), run.sh's GPU budget and margin, the vision tower's 1 GiB (VISION=1, budgets up to 64 GiB) and the
# DFlash2 term of mem_parts. Auto KV (0): what the budget leaves; an explicit pool: at most that. 1 = no estimate.
q4_auto_mem() {
  [[ -x build/load_plan && -e $MODEL ]] || return 1
  local lp row w sl sc kvb; local -i n=$1 s=$2 vr
  local -F budget margin room dfl bpt vis=0
  lp=$(build/load_plan "$MODEL" --machine this 2>/dev/null) || return 1
  # load_plan's first row is the served weights without --quant: `bf16` for a GGUF it has not converted yet, `keep` once
  # the GGUF's MLX-named cache exists (a Mac that started it before) or for an MLX checkpoint
  case ${LOAD_QUANT:-} in 8) row=a8 ;; 4) row=a4 ;; *) row=keep ;; esac
  # Qwen's bf16 / FP8 folders load at 8 bits by default (0.6.2); an MLX-quantised folder keeps its own bits
  [[ -z ${LOAD_QUANT:-} ]] && (( ! GGUF )) && ! grep -q '"quantization"' $MODEL/config.json 2>/dev/null && row=a8
  w=$(print -r -- "$lp" | awk -v r=$row '$1 == r && $3 == "G" { print $2 }')
  [[ -n $w || $row != keep ]] || w=$(print -r -- "$lp" | awk '$1 == "bf16" && $3 == "G" { print $2 }')
  sl=$(print -r -- "$lp" | sed -n 's|.*state per slot \([0-9.]*\) MiB.*|\1|p')
  sc=$(print -r -- "$lp" | sed -n 's|.*scratch ~\([0-9.]*\).*|\1|p')
  kvb=(${=$(print -r -- "$lp" | sed -n 's|.*KV per 32-token block \([0-9.]*\) MiB exact / \([0-9.]*\) MiB fast.*|\1 \2|p')})
  [[ $w == <->(|.<->) && $sl == <->(|.<->) && $sc == <->(|.<->) && ${#kvb} == 2 ]] || return 1
  # Qwen4's PLE n-gram table is in those weights, but the engine leaves it on the SSD when it is over RAM / 4 (PLE_SSD
  # auto; 1 forces it, 0 keeps it in GPU memory): on a 32 GB Mac 11.9 GiB that is not GPU memory (gap-draft, 12 Dec:
  # without this the guard refused every drafter on the M6, estimating -9.9 GiB of KV where the engine had 0.2-1 GiB)
  local ple=$(print -r -- "$lp" | sed -n 's|.*PLE n-gram table \([0-9.]*\) GiB.*|\1|p')
  if [[ $ple == <->(|.<->) ]] && { [[ ${PLE_SSD:-} == 1 ]] || { [[ ${PLE_SSD:--1} == -1 ]] && (( ple > RAM_GB / 4.0 )); }; }; then
    w=$(( w - ple ))
  fi
  # ... and so is the MTP head, which neither side of this comparison loads (a DFlash2 drafter, or no drafter)
  local hd=$(print -r -- "$lp" | sed -n 's|.*MTP head \([0-9.]*\) GiB.*|\1|p')
  [[ $hd == <->(|.<->) ]] && w=$(( w - hd ))
  if [[ ${KV8:-} == 1 ]] || [[ -z ${KV8:-} && ${INFERD_PRESET:-exact} == (fast|legacy) ]]; then bpt=$(( kvb[2] * 1048576.0 / 32 ))
  else bpt=$(( kvb[1] * 1048576.0 / 32 )); fi
  metal_budget; budget=$REPLY
  margin=$(( budget > 64 ? 0.02 * budget : 0.5 ))
  [[ ${VISION:-1} == 1 ]] && (( budget <= 64 )) && vis=1
  vr=$(( 8 * n > 128 ? 128 : 8 * n ))
  dfl=$(( 0.44 + 0.0064 * (n + s) + 0.107 + 0.0014 * vr ))
  room=$(( budget - margin - w - sc - (n + s) * sl / 1024.0 - vis ))
  typeset -gF AK_WITH AK_WITHOUT AK_NEED
  AK_WITHOUT=$room AK_WITH=$(( room - dfl ))
  if [[ $KV != 0 ]]; then (( AK_WITHOUT > KV )) && AK_WITHOUT=$KV; (( AK_WITH > KV )) && AK_WITH=$KV; fi
  # an agent's context is --agent-context plus 2,560 tokens of turns, but never more than the server's max context
  # (--context): no request can hold more (q4-kern, 16 Dec: quick64 x 4k starts with --context 16384, and the guard
  # sized 18,944 tokens an agent, so it dropped the drafter on the M6 at 4-8 agents: 95 tok/s against 187 with it)
  typeset -gi AK_CTX=$(( ACTX + 2560 ))
  [[ ${MAXCTX:-} == <-> ]] && (( MAXCTX > 0 && AK_CTX > MAXCTX )) && AK_CTX=$MAXCTX
  AK_NEED=$(( n * (AK_CTX + 0.0) * bpt / 1073741824 ))
  return 0
}
# Qwen4-35B-A3B's drafter by machine class and --agents band: the fastest one measured there (results/gap-draft-2026-12-12,
# quick64 x 8k exact (x 4k on the 32 GB class) for agent counts, ctxbench single-user decode for one agent; docs/RUN.md
# "Choosing a drafter for Qwen4"). A row: class, first and last --agents of the band, then the drafters fastest first;
# a start takes the first one that is on this Mac (and, for a DFlash2 drafter, passes the memory guard), so a missing
# drafter falls back to the next measured one and never to a download. Classes (q4_chip_class): ultra = M5 / M6 Ultra
# (Mac Studio), pro = M5 / M6 Pro and Max with 48 GB or more, 32gb = a GPU with neural accelerators and under 48 GB
# (Mac mini M6), no-nax = M1-M4 (no GPU neural accelerators; measured on the M4 Pro). Above the last band (and above
# DRAFT_AUTO_MAX_AGENTS, default 128) the start drafts with nothing: at 384 agents DFlash2 cost 12% on the Mac Studio, and the
# MTP head, which drafts only up to MTP_MAX_DEC decoders, ran 3-5% below no drafter at 16-64 agents.
Q4_DRAFT_TABLE=(
  # class  agents  fastest first          quick64 x 8k exact, 2 interleaved runs, tok/s (results/gap-draft-2026-12-12)
  ultra    1 1     mtp q4-dflash-inco q4-dflash none   # M5 Ultra: MTP 347, Inco 275, RadixArk 272, none 138
  ultra    2 4     q4-dflash-inco q4-dflash mtp none   # 4: 731 / 733 / 632 / 355 (2: DFlash2 ahead, mac-q4-dflash2-2026-12-05)
  ultra    5 128   q4-dflash-inco q4-dflash none mtp   # 16: 1,483 / 1,458 / none 726 / MTP 691; 64: 2,370 / 2,350 / 1,499 / 1,423
  pro      1 4     mtp q4-dflash q4-dflash-inco none   # M5 Pro: MTP 156, RadixArk 129, Inco 127, none 67; q4opt 19 Dec (x 4k, MTP_K 1): 2 agents MTP 215.9 / 203.6, RadixArk 190.2 / 180.4; 4 MTP 300.5 / 256.2 / 278.0, RadixArk 236.5 / 256.9 / 264.1
  pro      5 128   q4-dflash q4-dflash-inco none mtp   # 16: 493 / 492 / none 303 / MTP 298; 64 x 8k (KV-bound): none 138 > 127 / 128 > MTP 90 (the guard)
  32gb     1 2     mtp q4-dflash-inco q4-dflash none   # M6 32 GB (x 4k): MTP 107, Inco 88, RadixArk 83, none 45; 2 (q4opt 19 Dec, MTP_K 1): MTP 129.5 / 128.0, Inco 106.8 / 106.3
  32gb     3 128   q4-dflash-inco q4-dflash none       # 2 (MTP_K 3): 134 / 120 / none 70 / MTP 77; 4: 168 / 172 / 95 (q4opt, MTP_K 1: Inco 132.1 / 146.2, MTP 105.6 / 115.4)
  no-nax   1 1     q4-dflash-inco mtp q4-dflash none   # M4 Pro: MTP 107, Inco 104 (a tie; fresh-text decode: DFlash2 +10-20%)
  no-nax   2 4     mtp q4-dflash-inco q4-dflash none   # 4: MTP 169, Inco 154, RadixArk 151, none 125
  no-nax   5 128   q4-dflash-inco q4-dflash none mtp   # 16: 247 / 246 / none 166 / MTP 159
)
q4_chip_class() {  # -> CHIP (the chip's name), CHIP_CLASS (a Q4_DRAFT_TABLE class)
  local g=0 t=
  CHIP=${INFERD_CHIP:-$(/usr/sbin/sysctl -n machdep.cpu.brand_string 2>/dev/null)}
  [[ $CHIP =~ 'M([0-9]+)( (Pro|Max|Ultra))?' ]] && g=${match[1]} t=${match[3]}
  if (( g < 5 )); then CHIP_CLASS=no-nax
  elif (( RAM_GB < 48 )); then CHIP_CLASS=32gb
  elif [[ $t == Ultra ]]; then CHIP_CLASS=ultra
  else CHIP_CLASS=pro; fi
}
q4_draft_row() {  # CLASS N -> reply: the drafters of the row whose band holds N, fastest first (empty: no row)
  local i j; reply=()
  for (( i = 1; i <= ${#Q4_DRAFT_TABLE}; i++ )); do
    [[ ${Q4_DRAFT_TABLE[i]} == $1 && ${Q4_DRAFT_TABLE[i+1]} == <-> ]] || continue
    (( $2 >= Q4_DRAFT_TABLE[i+1] && $2 <= Q4_DRAFT_TABLE[i+2] )) || continue
    for (( j = i + 3; j <= ${#Q4_DRAFT_TABLE}; j++ )); do
      [[ ${Q4_DRAFT_TABLE[j]} == (mtp|q4-dflash|q4-dflash-inco|none) ]] || break
      reply+=(${Q4_DRAFT_TABLE[j]})
    done
    return 0
  done
}
# q4_drafter: the drafter of a Qwen4-35B-A3B start given no --draft. In order: DRAFT or MTP from the environment or
# the config file (kept as given), DRAFT_AUTO_AGENTS > 0 (0.7.1's opt-in rule, q4_draft_auto), DRAFT_CHOICE other than
# auto (environment, then config file), else the table for this chip class and --agents (RUNNING when --agents is not
# given). Sets DRAFT / MTP, and DA_LINE: what and why (printed at start, and exported as DRAFT_REASON so the engine's
# --print-config shows it). A DFlash2 drafter is used only from a complete copy at its pinned revision (never downloaded).
q4_drafter() {
  local ch=${DRAFT_CHOICE:-auto} d why src n=${o_agents:-$RUNNING} skip=() c
  [[ $ch == (auto|mtp|q4-dflash|q4-dflash-inco|none) ]] ||
    die "DRAFT_CHOICE must be auto, mtp, q4-dflash, q4-dflash-inco or none (got '$ch' from the $(cfg_src DRAFT_CHOICE))"
  export DRAFT_CHOICE=$ch
  # DRAFT_CHOICE from the environment outranks DRAFT / MTP from the config file (environment > config file > table)
  if [[ $ch != auto ]] && (( ! ${CFG_SET[(Ie)DRAFT_CHOICE]} )) && (( ${CFG_SET[(Ie)DRAFT]} || ${CFG_SET[(Ie)MTP]} )); then
    (( ${CFG_SET[(Ie)DRAFT]} )) && DRAFT= DA_DRAFT_ENV=
    (( ${CFG_SET[(Ie)MTP]} )) && { unset MTP; DA_MTP_SET=0 DA_MTP_ENV=; }
  fi
  if [[ -n $DA_DRAFT_ENV ]]; then DA_LINE="DFlash2 $DRAFT (DRAFT set in the $(cfg_src DRAFT))"; return; fi
  if (( DA_MTP_SET )); then
    if [[ $DA_MTP_ENV != 0 ]]; then DA_LINE="the checkpoint's MTP head (MTP=$DA_MTP_ENV set in the $(cfg_src MTP))"
    else DA_LINE="none (MTP=0 set in the $(cfg_src MTP))"; fi
    return
  fi
  if [[ ${DRAFT_AUTO_AGENTS:-0} != 0 ]]; then q4_draft_auto; return; fi
  q4_chip_class
  local -a order
  if [[ $ch != auto ]]; then
    order=($ch) src="DRAFT_CHOICE=$ch in the $(cfg_src DRAFT_CHOICE)"
  else
    local mx=${DRAFT_AUTO_MAX_AGENTS:-128}
    [[ $mx == <-> ]] || die "DRAFT_AUTO_MAX_AGENTS must be a non-negative integer (got '$mx'; 0 = no upper bound)"
    q4_draft_row $CHIP_CLASS $n; order=($reply)
    if (( ! ${#order} && mx == 0 )); then  # no upper bound: past the last band, that band's drafters
      local i hi=0; for (( i = 1; i <= ${#Q4_DRAFT_TABLE}; i++ )); do
        [[ ${Q4_DRAFT_TABLE[i]} == $CHIP_CLASS && ${Q4_DRAFT_TABLE[i+2]} == <-> ]] && (( Q4_DRAFT_TABLE[i+2] > hi )) && hi=${Q4_DRAFT_TABLE[i+2]}
      done
      (( hi )) && q4_draft_row $CHIP_CLASS $hi && order=($reply)
    fi
    if (( mx > 0 && n > mx )) || (( ! ${#order} )); then
      order=(none)
      src="table: ${CHIP:-this chip} ($CHIP_CLASS), $n agents: above the measured bands (DFlash2 cost more than it saved at 384 agents on the Mac Studio; the MTP head drafts only up to MTP_MAX_DEC decoders and ran below no drafter at 16-64)"
    else
      src="table: ${CHIP:-this chip} ($CHIP_CLASS), $n agents"
    fi
  fi
  for c in $order; do
    case $c in
      none) DRAFT= MTP=0; why=none; break ;;
      mtp)
        if (( ${Q4HEAD:-0} )); then DRAFT= MTP=1 why="the checkpoint's MTP head"; break; fi
        skip+=("mtp: the checkpoint has no MTP head") ;;
      q4-dflash|q4-dflash-inco)
        draft_info $c
        if ! model_find draft || ! draft_pinned $FOUND; then
          skip+=("$c: $MI_DRAFT_REPO at revision ${MI_DRAFT_REV[1,7]} is not on this Mac (./install.sh --model $c)"); continue
        fi
        d=$FOUND
        if [[ $ch == auto ]]; then  # the memory guard (0.7.1): KV must still hold the agents' contexts with the drafter
          if ! q4_auto_mem $RUNNING $SNAPS; then skip+=("$c: no memory estimate for this checkpoint (build/load_plan)"); continue; fi
          if [[ $CHIP_CLASS == 32gb ]]; then
            # The 32 GB class (q4opt, 19 Dec): no exact start there holds every agent's 16k context, so the guard asks
            # only that the drafter leave KV for one request of an agent's context, with the server's own 1.5 GiB base
            # margin (q4_auto_mem keeps 0.5). Mac mini M6 32 GB, UD-IQ4_XS, quick64 x 4k, --context 16384: 8 agents Inco 160.2 /
            # 162.7 tok/s against 115.7 without; 16 agents with Inco leave no KV pool at all ("no room", cmp-tfsp r2971).
            local -F one=$(( AK_NEED / RUNNING )) w32=$(( AK_WITH - 1.0 ))
            if (( w32 < one )); then
              skip+=("$c: memory guard (32 GB): KV would be ~$(gib1 $w32) GiB with it after the server's margin, below one agent's context (~$(gib1 $one) GiB at $AK_CTX tokens: $(q4_ctx_why))")
              continue
            fi
          elif [[ $CHIP_CLASS == pro && -z ${o_actx:-} ]] && (( AK_WITH - 1.0 >= AK_NEED / RUNNING )); then
            # The pro class without --agent-context (q4opt, 19 Dec; cmp-tfsp item 46): the start does not say how much
            # of --context its agents hold, so the guard asks, as on the 32 GB class, for one agent's context of KV after
            # the server's 1.5 GiB base margin. 64 agents x 4k at --context 16384 on a 64 GB M5 Pro: RadixArk 733.8 tok/s
            # against 467.9 with no drafter, when the all-agents rule (24 GiB for 64 x 16,384 tokens, 12.4 with the drafter)
            # had dropped it. A start that gives --agent-context keeps the all-agents rule below (64 x 8k, KV-bound: no
            # drafter 138 against DFlash2 127 / 128 tok/s, gap-draft 12 Dec).
            :
          elif (( AK_WITH < AK_NEED && AK_WITH < AK_WITHOUT )); then
            skip+=("$c: memory guard: KV would be ~$(gib1 $AK_WITH) GiB with it (~$(gib1 $AK_WITHOUT) without), below the $RUNNING agents' contexts (~$(gib1 $AK_NEED) GiB at $AK_CTX tokens each: $(q4_ctx_why))")
            continue
          fi
        fi
        # The 32 GB class (pf082m, 21 Dec): the engine drops the drafter if, with it, the KV pool would not hold every
        # agent's context (--agent-context + 1,024 tokens of turns, capped at --context): DRAFT_KV_CTX in tools/server.mm,
        # which has the allocator's numbers (this script's estimate is 0.1-0.15 GiB off). Mac mini M6, quick64: kept at
        # 4 x 4k / 4 x 8k (149 / 143 tok/s vs 88 / 86 with none), dropped at 4 x 16k / 8 x 8k (88 vs 71 / 58).
        if [[ $ch == auto && $CHIP_CLASS == 32gb && -z ${DRAFT_KV_CTX:-} ]]; then
          local -i dkc=$(( ACTX + 1024 ))
          [[ ${MAXCTX:-} == <-> ]] && (( MAXCTX > 0 && dkc > MAXCTX )) && dkc=$MAXCTX
          export DRAFT_KV_CTX=$dkc
        fi
        DRAFT=$d dwhy="$MI_DRAFT_REPO, $REPLY; $src"; unset MTP; why="$c $d"; break ;;
    esac
  done
  if [[ -z $why ]]; then DRAFT= MTP=0 why=none; skip+=("none of the drafters asked for is available: no drafter"); fi
  DA_LINE="$why ($src)"
  (( ${#skip} )) && DA_LINE+="; skipped: ${(j:; :)skip}"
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
elif [[ ${1:-} == plan ]]; then
  (( $# >= 2 )) || die "usage: run.sh plan <model dir|file.gguf> [--machine this|m6|m5pro|studio] [--agents N]"
  [[ -x build/load_plan ]] || die "build/load_plan is missing (./build.sh)"
  shift
  m=$1; shift; [[ $m == '~'/* ]] && m="$HOME/${m#'~'/}"; [[ $m == /* ]] || m=${${:-$ORIG_PWD/$m}:a}
  exec build/load_plan "$m" "$@"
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
  o_model= o_draft= o_port= o_agents= o_actx= o_ctx= o_kv= o_snaps= o_spill= o_tok=
  while (( $# )); do
    [[ $1 == --*=* ]] && set -- "${1%%=*}" "${1#*=}" "${@:2}"
    case $1 in
      --dry-run) DRY=1; shift; continue ;;
      --print-config) PRINTCFG=1; shift; continue ;;
      --equivalent) INFERD_EQUIVALENT=1; shift; continue ;;
      --exact) INFERD_EQUIVALENT=0; shift; continue ;;
      --over-budget) INFERD_OVER_BUDGET=1; shift; continue ;;
      --model|--draft|--port|--agents|--agent-context|--context|--kv|--snapshots|--spill|--quant|--tokenizer|--kv-min|--kv-max|--kv-shared) ;;
      *) die "start: unknown option '$1' (run.sh --help)" ;;
    esac
    (( $# >= 2 )) && [[ -n $2 ]] || die "start: $1 needs a value"
    case $1 in
      --model) o_model=$2 ;; --draft) o_draft=$2 ;; --port) o_port=$2 ;; --agents) o_agents=$2 ;;
      # elastic KV (issue #24): a KV pool that grows and gives back inside a budget shared with the other engines on this
      # Mac (ledger ~/.inferd/kv-budget.json): --kv-min GiB always kept (the planner checks it as --kv), --kv-max GiB
      # the largest lease, --kv-shared GiB the machine's shared KV budget (default: the GPU budget less every engine's
      # weights, state and scratch, less the headroom). Any of them turns ELASTIC_KV on.
      --kv-min) o_kv=$2; export ELASTIC_KV=1 KV_MIN_GIB=$2 ;; --kv-max) export ELASTIC_KV=1 KV_MAX_GIB=$2 ;;
      --kv-shared) export ELASTIC_KV=1 KV_SHARED_GIB=$2 ;;
      --tokenizer) o_tok=$2 ;; --context) o_ctx=$2 ;; --kv) o_kv=$2 ;; --snapshots) o_snaps=$2 ;; --spill) o_spill=$2 ;; --agent-context) o_actx=$2 ;;
      --quant) case $2 in keep) export LOAD_QUANT=0 ;; a8|8) export LOAD_QUANT=8 ;; a4|4) export LOAD_QUANT=4 ;;
                 *) die "start: --quant keep|a8|a4 (got '$2')" ;; esac ;;
    esac
    shift 2
  done
  config_load  # the config file's knobs, under the environment's (above)
  o_draft_name=; [[ -n $o_draft && $o_draft != */* && $o_draft != none ]] && o_draft_name=$o_draft  # maybe a drafter name
  DA_DRAFT_ENV=${DRAFT:-} DA_MTP_SET=${+MTP} DA_MTP_ENV=${MTP-}  # what the caller set, for the drafter auto-selection
  for v in o_model o_draft o_spill o_tok; do  # ~ (unexpanded after --opt=) and relative paths are the caller's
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
    [[ $o_model == /* || ! -e $ORIG_PWD/$o_model ]] || o_model=${${:-$ORIG_PWD/$o_model}:a}
    [[ $o_model == /* ]] ||
      die "start: unknown model '$o_model': use ${(j:, :)INFERD_MODEL_NAMES} or a checkpoint directory$( (( ${INFERD_DRAFT_NAMES[(Ie)$o_model]} )) && print -r -- " ($o_model is a drafter: --draft $o_model)")"
    MODEL=$o_model
  elif [[ -z ${MODEL:-} ]]; then
    die "start needs --model (${(j:, :)INFERD_MODEL_NAMES} or a checkpoint directory)"
  fi
  gguf_detect
  removed_check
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
  elif (( RAM_GB >= 256 )) && [[ -n ${MODEL:-} && -f $MODEL/config.json ]] &&
       grep -q -E '"model_type": *"qwen4_exp' $MODEL/config.json; then  # Flash-Next by path: the same Studio line
    # (qwen4_exp only: Qwen4-35B-A3B, qwen4_moe, matched here until 0.6.3 and got Flash-Next's 64 GiB of KV and a
    # 65,536-token default context on 256 GB Macs; 256 agents x 16k evicted their contexts and ran at 260 tok/s)
    RUNNING=64 STEP=2048 KV=64 SNAPS=128 MAXCTX=65536 SPILL_DEF=0 SIZING="$SIZING, Flash-Next"
  fi
  # Qwen4-35B-A3B (model_type qwen4_moe). mlx-lm conversions drop the n-gram layer's three multipliers: point at the
  # tool that adds them. On the minis (2026-12-04, quick64 4k, exact): Qwen4's PREFILL_STEP default (8,192 rows a step
  # while nothing decodes) sizes ~2 GiB of activations, which on a 32 GB Mac left a 22k-token KV pool and agents queued;
  # 1,024 there (2,048 at 64 GB) gives 97k tokens and 16 agents at once (prefill chunk size does not change any bits:
  # byte-identical logits at 256 / 1,024 / 2,048). One snapshot slot per agent (two cost 64 agents their KV on 64 GB).
  # A Qwen4 GGUF (qwen4exp) gets the same defaults; the engine reads its multipliers from the GGUF's metadata.
  if [[ $GGUF_ARCH == qwen4exp ]] || { [[ -n ${MODEL:-} && -f $MODEL/config.json ]] && grep -q -E '"model_type": *"qwen4_moe' $MODEL/config.json; }; then
    Q4MOE=1
    # Its MTP head, when the checkpoint holds one (config.json alone does not say: mlx-community's 4-bit keeps
    # mtp_num_hidden_layers 1 and drops the tensors): Qwen's folders (mtp.* in the index), a GGUF with the nextn block.
    Q4HEAD=0
    if (( GGUF )); then [[ $(head -c 16777216 -- "$MODEL" | LC_ALL=C grep -a -c 'nextn\.eh_proj') != 0 ]] && Q4HEAD=1
    else grep -q '"mtp\.fc_embedding' $MODEL/model.safetensors.index.json 2>/dev/null && Q4HEAD=1; fi
    # Drafting with it is the default (user, 5 Dec 2026), in every preset; MTP=0 or --draft none turns it off. The engine
    # stops drafting above MTP_MAX_DEC decoders (Qwen4 default in models/qwen4/mtp.h), where MoE verify rows cost more
    # than they save: there replies are byte-identical to MTP=0.
    # The 32 GB class: the drafter's ~1.1 GiB comes out of a KV pool that already binds there (M6, MID=4, fast, 8k:
    # 1 agent 96.7 / 104.2 tok/s drafted vs 45.8 / 46.0; 2 agents 136.9 vs 73.5; 8 agents 71.5, not all decoding at once,
    # vs 132.0 / 134.4), so it is the default only for starts of up to 2 agents (--agents); MTP=1 forces it.
    # A drafter directory (--draft <dir>: a DFlash2 checkpoint such as RadixArk's Qwen4 DFlash2) replaces the head.
    if (( Q4HEAD )) && [[ -z ${o_draft:-} ]] && { (( RAM_GB >= 48 )) || { [[ ${o_agents:-} == <-> ]] && (( o_agents <= 2 )); }; }; then MTP=${MTP:-1}; fi
    [[ $GGUF_ARCH == qwen4exp || -f $MODEL/inferd-ple-multipliers.safetensors ]] || grep -q layer_multipliers $MODEL/model.safetensors.index.json 2>/dev/null ||
      need "$MODEL lacks the n-gram layer multipliers (mlx-lm conversions drop them): run python3 tools/qwen4_ple_multipliers.py $MODEL"
    if (( RAM_GB < 128 )); then
      # pf082m (21 Dec): a 32 GB start for one agent (--agents 1) takes 2,048-row steps: served B=1 prefill on the M6
      # +6..8% (with 64-row expert tiles; pfd-q4-m62-s2k64) for a 56k- instead of 72k-token bf16 KV pool, still above
      # one request's context there. Two agents keep 1,024 (2 x 32k needs the 72k). 4,096 left 24k and refused 32k
      # prompts (pfd-q4-m62-s4k64).
      if (( RAM_GB < 48 )) && [[ ${o_agents:-} == 1 ]]; then export PREFILL_STEP=${PREFILL_STEP:-2048}; fi
      export PREFILL_STEP=${PREFILL_STEP:-$(( RAM_GB < 48 ? 1024 : 2048 ))}
      SNAP_PER=1
    fi
    # The 48-64 GB class (q4-gap, 16 Dec 2026): the n-gram table (11.9 GiB) on the SSD, as the engine's auto already
    # does on 32 GB (table > RAM / 4). Resident, it left exact 64 agents x 4k on a 64 GB M5 Pro a 1.7 GiB bf16 KV pool
    # (71k tokens): ~13 decoding at once, first tokens after ~2 min, 125 tok/s. On the SSD: 13.6 GiB of KV, all 64 at
    # once, 460 tok/s; served replies byte-identical (the same rows, gathered on the host). The host gather costs ~6% of
    # single-user decode, and 16 agents fit with the table resident (470 tok/s), so only starts for --agents >= 32 move
    # it. PLE_SSD set keeps the user's choice.
    if [[ -z ${PLE_SSD:-} && ${o_agents:-} == <-> ]] && (( RAM_GB >= 48 && RAM_GB < 128 && o_agents >= 32 )); then
      export PLE_SSD=1
      print -u2 -r -- "run.sh: Qwen4, ${o_agents} agents on a ${RAM_GB} GB Mac: n-gram table left on the SSD for KV room (PLE_SSD=1; PLE_SSD=0 keeps it in GPU memory)"
    fi
    # A Qwen4 GGUF on the 32 GB class (q4-gap, 16 Dec 2026): read the routed experts in their stored blocks
    # (GGUF_NATIVE=1). The default load widens the 5-bit experts to 8 bits and left an `exact` start on a 32 GB M6
    # either unable to start (no KV room) or, with the GGUF_MID_BITS=4 approximation, a 0.3 GiB KV pool that cannot
    # hold one 16k prompt; native blocks take 20.5 GiB, leave ~1 GiB of bf16 KV (~39k tokens) there, are more faithful
    # (UD-IQ4_XS KL 0.029 against 0.044 requantised) and decode at the same speed (prefill -26% on the M6; gap-gguf).
    # GGUF_NATIVE or GGUF_MID_BITS set anywhere (environment, config file) keeps the user's choice.
    if (( GGUF )) && [[ -z ${GGUF_NATIVE:-} && -z ${GGUF_MID_BITS:-} ]]; then
      q4_chip_class
      if [[ $CHIP_CLASS == 32gb ]]; then
        export GGUF_NATIVE=1
        print -u2 -r -- "run.sh: Qwen4 GGUF on a 32 GB Mac: routed experts read in their stored blocks (GGUF_NATIVE=1; GGUF_NATIVE=0 widens them to 8 bits as before)"
      fi
    fi
  fi
  # The 32 GB class's 512-token step is for dense models: a MoE step re-reads every routed expert, so bigger steps
  # win there (M6 exact prefill 8k, Qwen3.6-35B-A3B: 512 / 1024 / 2048 rows = 1,384 / 1,671 / 1,810 tok/s; the dense
  # 27B: 282 / 269 / 220). MoE checkpoints keep 1024 (results/q27-single-2026-11-21).
  if (( STEP == 512 )) && { [[ $GGUF_ARCH == qwen4exp ]] || { [[ -n ${MODEL:-} && -f $MODEL/config.json ]] &&
     grep -q -E '"(num_experts|n_routed_experts|num_local_experts)": *[1-9]' $MODEL/config.json; }; }; then
    STEP=1024
  fi
  # The ane preset's Neural Engine split needs prefill steps of >= 1024 rows to pay (M6 8k: 294 tok/s at 512 rows,
  # 425 at 1024, against 337 for exact at 512; results/q27-single-2026-11-21).
  (( STEP == 512 )) && [[ ${INFERD_PRESET:-} == ane ]] && STEP=1024
  if [[ $o_draft == none ]]; then
    DRAFT=
    (( ${MI_MTP:-0} || ${Q4MOE:-0} )) && MTP=0
  elif [[ -n $o_draft_name && ! -e $o_draft ]] && draft_info $o_draft_name; then  # --draft q4-dflash: a drafter name
    if model_find draft; then DRAFT=$FOUND dwhy=$FOUND_WHY; else DRAFT=$MROOT/$MI_DRAFT_DIR; fi
    notes
    [[ -d $DRAFT ]] || need "no complete copy of the drafter $MI_DRAFT_REPO in INFERD_MODELS ($MROOT), the Hugging Face cache or LM Studio: run ./install.sh --model $o_draft_name"
  elif [[ -n $o_draft ]]; then
    DRAFT=$o_draft
  elif [[ -z ${DRAFT:-} && -n $MNAME && -n ${MI_DRAFT_DIR:-} ]]; then
    if model_find draft; then DRAFT=$FOUND dwhy=$FOUND_WHY; else DRAFT=$MROOT/$MI_DRAFT_DIR dmiss=1; fi
    notes
    dhint=": run ./install.sh --model $MNAME, or start with --draft none (no speculation)"
    [[ $MNAME == inkling ]] || (( ! dmiss )) || need "no complete copy of the drafter $MI_DRAFT_REPO in INFERD_MODELS ($MROOT), the Hugging Face cache or LM Studio${dhint}"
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
  if (( FV51 )) || { [[ -n ${MODEL:-} && -f $MODEL/config.json ]] && grep -q -E '"model_type": *"inkling2_loop"' $MODEL/config.json; }; then
    INK=1; ink_drafter; ink_size; o_spill=off DRAFT=
    SIZING="$SIZING, ${${FV51:#0}:+Neutrino-2 (FV51MAC1) via }Inkling on a $INK_BUDGET GiB Metal budget"
  fi
  # The Mac Studio-class model with its own engine server (29 Nov, release): DeepSeek V4.1 Flash (ds_server).
  # Minimum memory: the Mac Studio class it was gated on (512 GB: its Engram tables stay on disk, the rest is resident);
  # --over-budget overrides. Defaults are the settings their gates and served references ran with; --agents
  # and --context override. No SSD tier, no separate drafter.
  BR=
  if (( ! INK )) && [[ -n ${MODEL:-} && -f $MODEL/config.json ]]; then
    if grep -q -E '"model_type": *"deepseek_v41' $MODEL/config.json; then BR=ds; fi

  fi
  # NemoChonk (Mistral's consolidated format: params.json with a hybrid layer pattern and GDP mixers, no config.json)
  if (( ! INK )) && [[ -z $BR && -n ${MODEL:-} && ! -f $MODEL/config.json && -f $MODEL/params.json ]] &&
     grep -q '"hybrid_layer_pattern"' $MODEL/params.json && grep -q '"gdp"' $MODEL/params.json; then
    NC_FLASH=0
    if grep -q -E '"dim": *5632[,}]' $MODEL/params.json && grep -q -E '"n_layers": *92[,}]' $MODEL/params.json; then NC_FLASH=1
    elif ! grep -q -E '"dim": *3072[,}]' $MODEL/params.json; then
      need "$MODEL is a NemoChonk checkpoint other than Nano 95B-A7B or Flash 422B-A24B (params.json dim / n_layers): not served"
    fi
    BR=nc
  fi
  if [[ -n $BR ]]; then
    o_spill=off DRAFT=
    case $BR in
      ds)    RUNNING=${o_agents:-8} MAXCTX=${o_ctx:-135168} STEP=2048 BRNAME="DeepSeek V4.1 Flash" BRMIN=512
             # pf082m (22 Dec): below 448 GB (the 256 GB form: EXL3 experts, FP8 Engram read from the SSD) 4,096-row prompt
             # chunks fill the EXL3 expert tiles better: served ttft 32k +5.8%, 128k +8.4% (8k -3%), +1.7 GiB allocated,
             # same bits (pfm-b27-dsbytes-s256), degen 2 / 4 x 16k PASS; results/pf082m-2026-12-21
             if (( RAM_GB < 448 )); then STEP=4096; fi
             if (( ${DS_STEP:-0} > 0 )); then STEP=$DS_STEP; fi  # DS_STEP: ds_server's step_tokens (dsopt A/Bs)
             # DSpark drafts (the checkpoint's own mtp.0-2 head) by default when the checkpoint has it, for up to 8
             # requests decoding together (ds-mac: drafted replies equal plain ones, served --ref n = 1 / 4 / 8 / 16; 0.7.7
             # took 4, 0.7.8 takes 8 with batched drafter rounds); sampled requests draft too (DS_SPEC_SAMPLE);
             # --draft none, or DS_DSPARK=0 in the environment, decodes plainly
             if [[ ${o_draft:-} != none ]] && grep -q '"language_model.mtp.0.attn_norm.weight"' $MODEL/model.safetensors.index.json 2>/dev/null; then
               export DS_DSPARK=${DS_DSPARK:-4} DS_DSPARK_SEQS=${DS_DSPARK_SEQS:-8}
               SIZING="$SIZING, DSpark drafts (DS_DSPARK=$DS_DSPARK for up to $DS_DSPARK_SEQS requests)"
               # dsopt (19 Dec): context-copy drafts beside DSpark (7 deep, taken when the request's copy acceptance beats
               # DSpark's at its depth; hybrid tails only while the request's copies are being accepted, DS_COPY_HYBRID 2):
               # quick64 1 / 4 x 16k +27% / +26% with ungated hybrid, which cost fresh single-user code -3%; gated, see
               # results/opt-2026-12-19/dsopt. Drafts are verified: replies unchanged.
               export DS_COPY_DRAFT=${DS_COPY_DRAFT:-7} DS_COPY_POLICY=${DS_COPY_POLICY:-1} DS_COPY_HYBRID=${DS_COPY_HYBRID:-2}
               SIZING="$SIZING, copy drafts (DS_COPY_DRAFT=$DS_COPY_DRAFT)"
             fi
             # dsopt (19 Dec): on a 512 GB Mac the checkpoint's 4-bit Engram tables (2 x 57 GiB) are read into host memory
             # at load (+~17 s): every prompt chunk's rows come from memory instead of ~0.24 ms a row of SSD reads (same rows,
             # same bits; served prefill 4k +33%, 16k +12.5%, 32k +7%, results/opt-2026-12-19/dsopt). Not with the release's
             # FP8 tables (DS_ENGRAM_FP8) and not below 448 GB. DS_ENGRAM_RESIDENT=0 in the environment keeps the reads.
             if [[ -z ${DS_ENGRAM_RESIDENT:-} && -z ${DS_ENGRAM_FP8:-} ]] && (( RAM_GB >= 448 )); then
               export DS_ENGRAM_RESIDENT=1
               SIZING="$SIZING, Engram tables resident (DS_ENGRAM_RESIDENT=1)"
               # with the reads gone, 4096-row prompt chunks fill the routed-expert tiles better: served single-user prefill
               # +6-8% (4k / 16k / 32k), quick64 16 / 64 x 16k level (191.9 vs 189.9, 210.2 vs 209.9); same bits
               if (( ${DS_STEP:-0} <= 0 )); then STEP=4096; fi
             fi ;;
      nc)    nc_size
             BRNAME="NemoChonk Nano 95B-A7B" BRMIN=96
             (( NC_FLASH )) && BRNAME="NemoChonk-Flash 422B-A24B (a 512 GB Mac Studio)" BRMIN=512
             (( NC_FIT )) || [[ ${INFERD_OVER_BUDGET:-0} == 1 ]] ||
               need "${BRNAME%% \(*} $RUNNING x $MAXCTX needs about $NC_EST GiB (weights, KV, state, the vision tower) of this Mac's $NC_BUDGET GiB Metal budget: lower --agents or --context (--over-budget starts it anyway)"
             SIZING="$SIZING, ${NC_EST} of $NC_BUDGET GiB estimated$( (( NC_MTP )) && print -r -- ', MTP head drafting (depth 1)')" ;;
    esac
    # EXL3 packs (Mia 1214: ~192 GiB resident, Engram from DS_ENGRAM_FP8 on disk) and DS_X3_EXPERTS (a pack's experts
    # beside the oQ4e's spine, ~196 GiB) fit a 256 GB Mac's 224 GiB GPU budget (ds-256, 15 Dec).
    # 256 GB class (ds-256, 0.7.8): `run.sh start --model <the 1214 oQ4e>` on a Mac under 512 GB serves the Mia-AiLab 1214
    # EXL3 pack's routed experts beside the oQ4e's spine (the release's own weights) and the release's FP8 Engram tables
    # (KL vs the release 0.0577 on the 1214 panel = the pack's own number). Both are found next to the model folder or in
    # ~/models: a folder whose config.json says quant_method "exl3" (model_type deepseek_v41; a name with "mia" first),
    # and a folder holding the release's shards 47 and 48 (one on the internal SSD first, then a name with "engram"). DS_X3_EXPERTS / DS_ENGRAM_FP8 set
    # by hand win. Keep the Engram folder on the internal SSD: rows are read at random (results/ds-256-2026-12-15 §5, §9).
    if [[ $BR == ds ]] && (( RAM_GB < 512 )) && [[ -z ${DS_X3_EXPERTS:-} ]] && ! grep -q -E '"quant_method": *"exl3"' $MODEL/config.json; then
      local -a ds_roots ds_c
      ds_roots=(${MODEL:A:h} $HOME/models)
      ds_c=()
      for d in $^ds_roots/*(N-/); do
        [[ -f $d/config.json ]] && grep -q -E '"quant_method": *"exl3"' $d/config.json && grep -q -E '"model_type": *"deepseek_v41"' $d/config.json && ds_c+=($d)
      done
      ds_c=(${(u)${(@)ds_c:A}})
      DS_PACK=${${(M)ds_c:#*[Mm]ia*}[1]:-${ds_c[1]:-}}
      if [[ -n $DS_PACK ]]; then
        export DS_X3_EXPERTS=$DS_PACK
        if [[ -z ${DS_ENGRAM_FP8:-} ]]; then
          ds_c=()
          for d in $^ds_roots/*(N-/); do
            [[ -f $d/model-00047-of-00048.safetensors && -f $d/model-00048-of-00048.safetensors ]] && ds_c+=($d)
          done
          ds_c=(${(u)${(@)ds_c:A}})
          # the internal SSD first (rows are read at random), then a name with "engram"
          local -a ds_in=(${ds_c:#/Volumes/*})
          [[ -n $ds_c ]] && export DS_ENGRAM_FP8=${${(M)ds_in:#*engram*}[1]:-${ds_in[1]:-${${(M)ds_c:#*engram*}[1]:-${ds_c[1]:-}}}}
        fi
        [[ -n ${DS_ENGRAM_FP8:-} ]] || die "DeepSeek V4.1 Flash on a $RAM_GB GB Mac: found the EXL3 pack $DS_PACK but not the release's Engram tables (a folder with the 1214 release's model-00047-of-00048.safetensors and model-00048-of-00048.safetensors, ideally on the internal SSD); set DS_ENGRAM_FP8=<folder>"
        SIZING="$SIZING, 256 GB class: routed experts from ${DS_PACK:t}, Engram from ${DS_ENGRAM_FP8:A}"
      fi
    fi
    if [[ $BR == ds ]] && { [[ -n ${DS_X3_EXPERTS:-} ]] || grep -q -E '"quant_method": *"exl3"' $MODEL/config.json; }; then BRMIN=256; fi
    int_in agents "$RUNNING" 1 4096
    int_in max_ctx "$MAXCTX" 256 16777216
    if (( RAM_GB < BRMIN )) && [[ ${INFERD_OVER_BUDGET:-0} != 1 ]]; then
      need "$BRNAME needs a Mac with at least $BRMIN GB of memory (this one: $RAM_GB GB; --over-budget starts it anyway)"
    fi
    SIZING="$SIZING, $BRNAME"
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
  int_in max_running "$RUNNING" 1 4096
  int_in snapshots "$SNAPS" 0 1048576
  [[ $KV == <->(|.<->) ]] && (( KV <= 65536 )) || die "kv_gib must be a number in 0..65536 (got '$KV'; 0 = auto)"
  DA_LINE=
  if (( ${Q4MOE:-0} )); then
    if [[ $o_draft == none ]]; then DA_LINE="none (--draft none)"
    elif [[ -n $o_draft ]]; then DA_LINE="$DRAFT (--draft ${o_draft_name:-$o_draft})"
    else q4_drafter; fi
    export DRAFT_REASON=$DA_LINE
  fi
  [[ -n $DA_LINE ]] && print -u2 -r -- "run.sh: drafter: $DA_LINE"
  mem_plan
  if (( MEM_OVER )) && [[ ${INFERD_OVER_BUDGET:-0} != 1 ]]; then
    need "${MEM_NOTES[1]}"
    MEM_NOTES=("${(@)MEM_NOTES[2,-1]}")
  elif (( MEM_OVER )); then
    MEM_NOTES[1]="${MEM_NOTES[1]%%: lower --agents*} (--over-budget: starting it anyway)"
  fi
  for v in $MEM_NOTES; do print -u2 -r -- "run.sh: note: $v"; done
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
  [[ $cmd == *frontend/serve.py*--port\ ${PORT}(|\ *) || $cmd == *build/(inferd|ink_server|nc_server)\ *\ ($SOCK|$LEGACY)(|\ *) ]]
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
(( GGUF_DONE )) || gguf_detect
removed_check
(( GGUF || FV51 || ${mmiss:-0} )) || [[ ${BR:-} == nc ]] || [[ -d $MODEL && -f $MODEL/config.json ]] || need "MODEL=$MODEL is not a checkpoint directory (no config.json)${mhint:-}"
# --quant converts bf16 weights (a bf16 / Hugging Face / GGUF source). An MLX checkpoint that is already quantised
# (config.json "quantization": {...}, as mlx_lm / mlx_vlm write it) failed at load ("scales/biases are not [N, K/g]",
# 29 Nov 2026): refuse it before anything starts.
if [[ ${LOAD_QUANT:-0} != 0 ]] && (( ! GGUF )) && [[ -f $MODEL/config.json ]] &&
   grep -q -E '"quantization": *\{' $MODEL/config.json; then
  qb=$(grep -o -E '"bits": *[0-9]+' $MODEL/config.json | head -1 | grep -o -E '[0-9]+$')
  need "--quant a$LOAD_QUANT: $MODEL is an MLX checkpoint that is already quantised${qb:+ ($qb-bit)}; --quant converts bf16 weights (a bf16, Hugging Face or GGUF source). Use the checkpoint as it is (no --quant, or --quant keep), or point --model at a bf16 / Hugging Face / GGUF source of the model"
fi
(( ${dmiss:-0} )) || [[ -z ${DRAFT:-} || -f $DRAFT/config.json ]] || need "DRAFT=$DRAFT is not a drafter directory (no config.json)${dhint:-}"
BRSRV= BRTAB= BRVIEW= BRLIB=core
case ${BR:-} in
  ds)    BRSRV=ds_server ;;
  nc)    BRSRV=nc_server BRLIB=nemochonk ;;
esac
if [[ -n $BRSRV ]]; then
  [[ -x build/$BRSRV && -f build/$BRLIB.metallib ]] || need "build/$BRSRV or build/$BRLIB.metallib is missing: run ./build.sh"
elif (( ${INK:-0} )); then
  [[ -x build/ink_server && -f build/inkling.metallib ]] || need "build/ink_server or build/inkling.metallib is missing: run ./build.sh"
  (( INK_FIT )) || print -u2 -r -- "run.sh: warning: Inkling $RUNNING x $MAXCTX does not fit the $INK_BUDGET GiB Metal budget even at 128 prefill rows (estimated $INK_EST GiB): lower --agents or --context"
else
  [[ -x build/inferd && -f build/core.metallib ]] || need "build/inferd or its metallib is missing: run ./build.sh"
fi
if [[ -f build/BUILD-INFO ]]; then  # a release tarball (tools/package.sh): its kernels are for one macOS major, from macos_min on
  macos=${INFERD_MACOS:-$(sw_vers -productVersion)} host=${macos%%.*}
  built=$(sed -n 's/^macos_target //p' build/BUILD-INFO) oldest=$(sed -n 's/^macos_min //p' build/BUILD-INFO)
  [[ -z $built || $built == $host ]] ||
    need "this build is for macOS $built and this Mac runs macOS $host: download the macos$host file or build from source"
  autoload -Uz is-at-least
  [[ -z $oldest || $macos == $host ]] || is-at-least $oldest $macos ||
    need "this build needs macOS $oldest or newer and this Mac runs macOS $macos: update macOS, use an earlier release or build from source"
fi
# The front end's Python: PY, else the install.sh venv (INFERD_VENV, default ~/.venvs/inferd; set above), else python3.
# When it lacks the packages, say which interpreter was tried, why that one, and the two ways out (0.5.2: the old line
# named only "PY=python3", which read as a PY problem when the venv was simply missing).
# The positional form keeps its 0.5.0 message (test_run_start's "unchanged" checks).
pywhy="PY"
[[ -z ${PY:-} ]] && pywhy="no front-end venv at ${INFERD_VENV:-$HOME/.venvs/inferd} (INFERD_VENV), so python3 from PATH"
PY=${PY:-python3}
if ! "$PY" -c 'import fastapi, uvicorn, transformers, jinja2' 2>/dev/null; then
  if (( ${NAMED:-0} )); then
    need "the front end's Python ($PY: $pywhy) lacks its packages (fastapi, uvicorn, transformers, jinja2). Run ./install.sh to create the venv at ${INFERD_VENV:-$HOME/.venvs/inferd}, or point PY (or INFERD_VENV) at a Python that has requirements.txt installed"
  else
    need "PY=$PY lacks the front end's packages (pip install -r requirements.txt)"
  fi
fi
HOST=${INFERD_HOST:-127.0.0.1}
FEMODEL=$MODEL  # what the front end loads (tokenizer, template): the checkpoint, or DeepSeek's / a GGUF's view below
if (( FV51 )); then
  if [[ -n ${o_tok:-} ]]; then
    [[ -d $o_tok ]] || die "--tokenizer $o_tok is not a directory"
    FEMODEL=$o_tok
  elif [[ -d $MODEL && -f $MODEL/tokenizer.json ]]; then
    FEMODEL=$MODEL
  elif model_info inkling && model_find main; then
    FEMODEL=$FOUND
  else
    need "FV51MAC1 container $FV51_SRC has no tokenizer.json: pass --tokenizer <Inkling-2-Mini dir> (or install Inkling-2-Mini into INFERD_MODELS)"
  fi
fi
if (( GGUF )); then
  # The front end's view of the GGUF (frontend/gguf_view.py): tokenizer, chat template, stop ids and config from the
  # GGUF's metadata, or the --tokenizer folder's. It also refuses what the engine cannot load (architecture, tensor
  # types, split files) before anything starts. A dry run checks and writes nothing.
  [[ -z ${o_tok:-} || -d $o_tok ]] || die "--tokenizer $o_tok is not a directory"
  gv=("$PY" -I frontend/gguf_view.py "$GGUF_SRC" "$CACHE/gguf")
  [[ -n ${o_tok:-} ]] && gv+=(--tokenizer "$o_tok")
  (( DRY )) && gv+=(--dry-run)
  FEMODEL=$("${gv[@]}") || die "cannot serve $GGUF_SRC (frontend/gguf_view.py, above)"
  # A GGUF that serves images (Qwen4 with its mmproj: the view's config.json carries the tower's vision_config) gets the
  # same room for the front end's vision tower as a checkpoint with a vision_config (VISION_MARGIN_GIB, 1 GiB on
  # budgets up to 64 GiB). The engine reads the GGUF, which has no vision_config, so its auto KV sizing kept no room for
  # the tower, and concurrent image requests ran the GPU out of memory: 64 GB mini, 0.7.2, Qwen4 UD-IQ4_XS + mmproj,
  # default start, 5 of 8 concurrent image requests failed; agent families of 32, 6 GPU step failures; with the 1 GiB,
  # 0 (vision-074, 8 Dec 2026). Costs 1 GiB of the KV pool (11.3 -> 10.3 GiB at the default start there).
  if [[ ${VISION:-1} == 1 && -z ${VISION_MARGIN_GIB:-} ]] && (( ! DRY )) && grep -q '"vision_config"' "$FEMODEL/config.json" 2>/dev/null; then
    metal_budget; (( REPLY <= 64 )) && export VISION_MARGIN_GIB=1
  fi
  # RESIDENCY=1 (an MTLResidencySet over every buffer) for every GGUF start unless set: weights dequantised from a GGUF
  # compress well, and near a full machine macOS compressed them whenever Metal unwired a buffer and decompressed them
  # on every step (29 Nov 2026, 256 GB Mac Studio, 27B Q8_0 at bf16, 219.4 of 224.0 GiB: ~3.5M compressions / 5 s, warm-up
  # 126 s, 58 tokens in 524 s; with RESIDENCY=1 2.3 s and 10 s). Same bits; real bf16 weights do not compress.
  [[ -n ${RESIDENCY:-} ]] || export RESIDENCY=1
  # Without --quant (LOAD_QUANT), the engine dequantises every tensor to bf16; where the KV pool is sized automatically
  # (KV 0: the 32 and 64 GB classes), refuse a start that cannot fit and name the rows that do (build/load_plan, the
  # run.sh plan table). With an explicit pool, mem_plan above fitted the start to the budget. A LOSSY row is never
  # chosen for you.
  # (Qwen4: every linear is re-quantised at its GGUF precision class, never dequantised to bf16: no bf16 row to refuse)
  if [[ -z ${LOAD_QUANT:-} && $KV == 0 && $GGUF_ARCH != qwen4exp ]] && (( NAMED )) && [[ -x build/load_plan && -e $MODEL ]]; then
    lp=$(build/load_plan "$MODEL" --machine this --agents $RUNNING 2>&1)
    fit=$(print -r -- "$lp" | awk '$1 == "bf16" { print $2 " " $7 }')  # weights GiB, fits (yes / NO)
    if [[ ${fit#* } == NO ]]; then
      ok=(${(f)"$(print -r -- "$lp" | awk '$1 ~ /^a[48]$/ && $7 == "yes" { print $1 }')"})
      need "the bf16 dequantisation of $GGUF_SRC (${fit%% *} GiB) does not fit this Mac's GPU budget: start with --quant ${(j: or --quant :)ok:-a4} (LOSSY: GGUF -> bf16 -> MLX affine; a8 is the closer, KL ~0.0007 vs llama.cpp on the 27B); the table: run.sh plan $GGUF_SRC"
    fi
  fi
fi
if [[ ${BR:-} == ds ]]; then
  # DeepSeek V4.1: the Engram hashing tables (computed once from the tokenizer and config, tools/ds_engram_tables.py)
  # and, when the checkpoint has no chat template, a view of it with the template we serve
  # (frontend/templates/deepseek-v4.1-flash.jinja: the official deepseek-ai release's template) and
  # generation_config (eos 1). Both live in INFERD_CACHE.
  CACHE=${INFERD_CACHE:-$HOME/Library/Caches/inferd}
  key=${${MODEL:A}//\//_}
  BRTAB=${DS_TABLES:-$CACHE/ds/$key.tables.json}
  if [[ ! -s $BRTAB ]]; then
    (( DRY )) || {
      "$PY" -c 'import numpy, tokenizers' 2>/dev/null || need "PY=$PY lacks numpy / tokenizers (pip install -r requirements.txt)"
      mkdir -p -- ${BRTAB:h} && "$PY" -I tools/ds_engram_tables.py "$MODEL" "$BRTAB.tmp" >/dev/null && mv -- "$BRTAB.tmp" "$BRTAB" ||
        die "could not compute DeepSeek's Engram tables (tools/ds_engram_tables.py) into $BRTAB"
    }
  fi
  if [[ ! -f $MODEL/chat_template.jinja ]] && ! grep -q '"chat_template"' $MODEL/tokenizer_config.json 2>/dev/null; then
    BRVIEW=$CACHE/ds/$key.view FEMODEL=$BRVIEW
    (( DRY )) || {
      mkdir -p -- $BRVIEW || die "cannot create $BRVIEW"
      for f in $MODEL/*(N); do [[ ${f:t} == (chat_template.jinja|generation_config.json) ]] || ln -sfn -- ${f:A} $BRVIEW/${f:t}; done
      cp -f -- frontend/templates/deepseek-v4.1-flash.jinja $BRVIEW/chat_template.jinja || die "frontend/templates/deepseek-v4.1-flash.jinja is missing"
      [[ -f $MODEL/generation_config.json ]] && cp -f -- $MODEL/generation_config.json $BRVIEW/ ||
        print -r -- '{"bos_token_id": 0, "eos_token_id": [1]}' > $BRVIEW/generation_config.json
    }
  fi
fi
if [[ ${BR:-} == nc ]]; then
  # NemoChonk: the front end's view of the checkpoint (tokenizer.json from tekken.json, the chat template, config.json
  # for the profile and the vision tower; shards symlinked), built once per checkpoint by tools/nc_hfview.py
  CACHE=${INFERD_CACHE:-$HOME/Library/Caches/inferd}
  key=${${MODEL:A}//\//_}
  BRVIEW=$CACHE/nc/$key.view FEMODEL=$BRVIEW
  if [[ ! -s $BRVIEW/tokenizer.json || ! -s $BRVIEW/config.json ]]; then
    (( DRY )) || {
      mkdir -p -- ${BRVIEW:h} && "$PY" -I tools/nc_hfview.py "$MODEL" "$BRVIEW.tmp" >/dev/null && rm -rf -- "$BRVIEW" && mv -- "$BRVIEW.tmp" "$BRVIEW" ||
        die "could not build NemoChonk's front-end view (tools/nc_hfview.py) into $BRVIEW"
    }
  fi
fi
BRARGS=()
case ${BR:-} in
  ds)    BRARGS=("$MODEL" "$SOCK" "$BRTAB" $RUNNING $STEP $MAXCTX) ;;
  nc)    BRARGS=("$MODEL" "$SOCK" $RUNNING $MAXCTX $STEP $NC_MTP) ;;
esac
if (( NAMED )); then  # what a named start resolved to, for the dry run and the start message
  mtp=${MTP:-0} spill=off
  [[ -n ${SPILL_DIR:-} ]] && spill="$SPILL_DIR (${SPILL_GIB:-64} GiB)"
  kvs="$KV GiB"; [[ $KV == 0 ]] && kvs="auto"
  [[ -n $DRAFT ]] && drafter=$DRAFT || drafter=none
  [[ $mtp != 0 ]] && drafter="the checkpoint's MTP head (MTP=$mtp)"
  (( ${INK:-0} )) && drafter=$INK_DRAFTER
  [[ ${BR:-} == nc ]] && { (( ${NC_MTP:-0} )) && drafter="the checkpoint's MTP head (depth 1; nc_server drafts for up to 4 decoding requests)" || drafter=none; }
  env_line="INFERD_HOME=${(q-)PWD} DRAFT=${(q-)DRAFT}"
  [[ -n ${MTP:-} ]] && env_line+=" MTP=$MTP"
  (( GGUF )) && env_line+=" RESIDENCY=$RESIDENCY"
  [[ -n ${SPILL_DIR:-} ]] && env_line+=" SPILL_DIR=${(q-)SPILL_DIR} SPILL_GIB=${SPILL_GIB:-64}"
fi
if (( DRY )); then  # print what a start would run, and start nothing
  print -r -- "model     $MODEL"
  [[ -n $mwhy ]] && print -r -- "          ($mwhy)"
  print -r -- "drafter   $drafter"
  [[ -n $dwhy && $drafter == $DRAFT ]] && print -r -- "          ($dwhy)"
  [[ -n ${DRAFT_REASON:-} ]] && print -r -- "          (chosen: $DRAFT_REASON)"
  if [[ -n $BRSRV ]]; then
    print -r -- "sizing    for a $SIZING (this Mac: $RAM_GB GB): agents $RUNNING, max context $MAXCTX, prefill rows $STEP"
    print -r -- "SSD tier  off"
    print -r -- "engine    cd ${(q-)PWD} && INFERD_HOME=${(q-)PWD} ./build/$BRSRV ${(j: :)${(@q-)BRARGS}}"
  elif (( ${INK:-0} )); then
    print -r -- "sizing    for a $SIZING (this Mac: $RAM_GB GB): agents $RUNNING, max context $MAXCTX, prefill rows $PFROWS (estimated $INK_EST GiB)"
    print -r -- "SSD tier  off"
    (( NAMED )) || print -r -- "drafter   $INK_DRAFTER"
    print -r -- "engine    cd ${(q-)PWD} && INFERD_HOME=${(q-)PWD} INK_DFLASH=${(q-)INK_DFLASH} INK_DSPARK=$INK_DSPARK ./build/ink_server ${(q-)MODEL} ${(q-)SOCK} $RUNNING $MAXCTX $RUNNING $PFROWS"
  else
  print -r -- "sizing    for a $SIZING (this Mac: $RAM_GB GB): agents $RUNNING, step tokens $STEP, KV $kvs, snapshots $SNAPS, max context $MAXCTX"
  [[ -n ${MEM_LINE:-} ]] && print -r -- "memory    $MEM_LINE"
  print -r -- "SSD tier  $spill"
  print -r -- "engine    cd ${(q-)PWD} && $env_line ./build/inferd ${(q-)MODEL} ${(q-)SOCK} $RUNNING $STEP $KV $SNAPS $MAXCTX"
  fi
  print -r -- "front end ${(q-)PY} -I frontend/serve.py --model ${(q-)FEMODEL} --socket ${(q-)SOCK} --host ${(q-)HOST} --port $PORT"
  print -r -- "logs      $LOGS/inferd-$PORT.log $LOGS/serve-$PORT.log"
  exit 0
fi
# --print-config: load the model as this start would (same engine arguments and environment, so DRAFT, MTP,
# DRAFT_CHOICE and DRAFT_REASON included), print every knob as the engine resolved it, and exit. Starts no front end and
# leaves a server already on the port alone; it loads the model, so on a small Mac stop that server first.
if (( PRINTCFG )); then
  [[ -z $BRSRV ]] && (( ! ${INK:-0} )) || die "--print-config: run build/${BRSRV:-ink_server} --print-config with its own arguments (run.sh start --dry-run prints them)"
  mkdir -p -m 700 -- "$RUN" || die "cannot create $RUN"
  INFERD_HOME=$PWD DRAFT=${DRAFT:-} ./build/inferd "$MODEL" "$RUN/inferd-printcfg-$$.sock" "$RUNNING" "$STEP" "$KV" "$SNAPS" "$MAXCTX" \
    --print-config 2>/dev/null
  rc=$?; rm -f -- "$RUN/inferd-printcfg-$$.sock"; exit $rc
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
if [[ -n $BRSRV ]]; then
  print -r -- "run.sh: $MODEL ($BRNAME, $BRSRV); sized for a $SIZING: agents $RUNNING, max context $MAXCTX"
elif (( ${INK:-0} )); then
  print -r -- "run.sh: $MODEL (Inkling, ink_server); sized for a $SIZING: agents $RUNNING, max context $MAXCTX, prefill rows $PFROWS (estimated $INK_EST GiB)"
  print -r -- "run.sh: Inkling drafter: $INK_DRAFTER"
else
  (( NAMED )) && print -r -- "run.sh: $MODEL, drafter $drafter; sized for a $SIZING: agents $RUNNING, KV $kvs, snapshots $SNAPS, max context $MAXCTX, SSD tier $spill"
  (( NAMED )) && [[ -n ${MEM_LINE:-} ]] && print -r -- "run.sh: memory $MEM_LINE"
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
# a second after the start, with an empty engine log (a Mac mini M6 32 GB, 25 Nov 08:23; the same construct alone loses the race
# in 22 of 400 starts under CPU load). Ready also needs the engine's socket, which cannot predate this start.
: > "$LOGS/inferd-$PORT.log" && : > "$LOGS/serve-$PORT.log" || die "cannot write the logs in $LOGS"
if [[ -n $BRSRV ]]; then
  INFERD_HOME=$PWD nohup ./build/$BRSRV "${BRARGS[@]}" >> "$LOGS/inferd-$PORT.log" 2>&1 < /dev/null &
elif (( ${INK:-0} )); then
  INFERD_HOME=$PWD INK_DFLASH=$INK_DFLASH INK_DSPARK=$INK_DSPARK nohup ./build/ink_server "$MODEL" "$SOCK" "$RUNNING" "$MAXCTX" "$RUNNING" "$PFROWS" \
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

[[ -n $BRSRV ]] && export INFERD_EVENT_TIMEOUT=${INFERD_EVENT_TIMEOUT:-7200}  # long prefills on the Studio-class models
# The front end's admission caps default to 256 requests in flight and 256 retained contexts: past 256 agents the
# 257th request got HTTP 503 (Qwen4-35B, 320 agents on the 512 GB Studio, 2026-12-04). Size both from the agents
# served, with headroom for /v1/models and health checks; an explicit value in the environment still wins.
(( RUNNING > 200 )) && export INFERD_MAX_INFLIGHT=${INFERD_MAX_INFLIGHT:-$(( 2 * RUNNING + 64 ))} \
  INFERD_MAX_CONTEXTS=${INFERD_MAX_CONTEXTS:-$(( 2 * RUNNING + 64 ))}
INFERD_MAX_MODEL_LEN=$MAXCTX nohup "$PY" -I frontend/serve.py --model "$FEMODEL" --socket "$SOCK" --host "$HOST" \
  --port "$PORT" >> "$LOGS/serve-$PORT.log" 2>&1 < /dev/null &  # the cap: /v1/models max_model_len (env: argv unchanged)
print -r -- $! > "$SPID"
spid=$!
[[ $HOST == (0.0.0.0|::|\[::\]) ]] && CHECK=127.0.0.1 || CHECK=$HOST
[[ $CHECK == *:* ]] && CHECK="[$CHECK]"
# /health takes a key of any scope: INFERD_API_KEY, else the first key in INFERD_API_KEYS_FILE (0.5.4)
HKEY=${INFERD_API_KEY:-}
[[ -z $HKEY && -n ${INFERD_API_KEYS_FILE:-} && -r $INFERD_API_KEYS_FILE ]] &&
  HKEY=$(awk '$1 !~ /^#/ && NF == 3 { print $3; exit }' "$INFERD_API_KEYS_FILE")
health() {  # the key goes to curl on stdin, not on its command line
  if [[ -n $HKEY ]]; then
    print -r -- "header = \"Authorization: Bearer $HKEY\"" | curl -sf -K - "http://$CHECK:$PORT/health" >/dev/null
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
# A named start never stays up over the budget (28 Nov: Flash-Next 273.6 of 224.0 GiB answered every request, text
# included, with "step failed: Insufficient Memory"): the estimate above missed, so stop it, unless --over-budget.
if (( NAMED )) && [[ ${INFERD_OVER_BUDGET:-0} != 1 ]] && grep -q "WARNING: the allocation is" "$LOGS/inferd-$PORT.log"; then
  stop_pid $spid "front end"; stop_pid $ipid inferd; rm -f -- "$SPID" "$IPID"
  die "stopped: inferd's allocation is over Metal's GPU budget (its memory line above): lower --snapshots, --agents or --kv, or pass --over-budget to keep such a start"
fi
