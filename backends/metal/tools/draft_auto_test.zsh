#!/bin/zsh
# draft_auto_test.zsh QWEN4_MODEL [DRAFTERS_DIR]: run.sh's Qwen4 drafter choice, from `run.sh start --dry-run` (reads
# checkpoint headers through build/load_plan; loads no model, starts nothing).
#   QWEN4_MODEL   a Qwen4-35B-A3B checkpoint with its MTP head (Unsloth GGUF file or folder, or Qwen's folder)
#   DRAFTERS_DIR  a directory holding RadixArk-Qwen4-35B-A3B-Dflash2 and incoai-Qwen4-35B-A3B-DFlash2 at their pinned
#                 revisions (default: $INFERD_MODELS or ~/models); used as INFERD_MODELS
# Cases: the per-machine table (Q4_DRAFT_TABLE: one case a row, by INFERD_CHIP / INFERD_RAM_GB), fallbacks (a drafter not
# on disk or not the pinned revision, no drafter at all, the memory guard, above the bands), the overrides in order
# (--draft, DRAFT / MTP from the environment or the config file, DRAFT_CHOICE from the environment over the config
# file, the config file over the table), the config file's checks, and 0.7.1's DRAFT_AUTO_AGENTS rule.
# A pattern starting with ! must NOT match. Machine overrides (INFERD_CHIP / INFERD_RAM_GB / INFERD_METAL_GIB) make the
# result independent of the Mac it runs on.
emulate -L zsh
setopt pipe_fail
cd "${0:A:h}/.." || exit 2   # engine/ (or the unpacked release)
M=${1:?usage: tools/draft_auto_test.zsh QWEN4_MODEL [DRAFTERS_DIR]}
DD=${2:-${INFERD_MODELS:-$HOME/models}}
R=$DD/RadixArk-Qwen4-35B-A3B-Dflash2 I=$DD/incoai-Qwen4-35B-A3B-DFlash2
for d in $R $I; do [[ -f $d/model.safetensors ]] || { print -u2 "draft_auto_test: no drafter at $d"; exit 2; }; done
T=$(mktemp -d) || exit 2; trap 'rm -rf $T' EXIT
mkdir -p $T/empty/hub $T/lms $T/cache $T/onlyr $T/fake/RadixArk-Qwen4-35B-A3B-Dflash2 $T/fake/incoai-Qwen4-35B-A3B-DFlash2
ln -s $R $T/onlyr/RadixArk-Qwen4-35B-A3B-Dflash2   # RadixArk's only: Inco's is "not on this Mac"
for d in RadixArk-Qwen4-35B-A3B-Dflash2 incoai-Qwen4-35B-A3B-DFlash2; do
  cp $DD/$d/config.json $T/fake/$d/ && print -n 'not the pinned weights' > $T/fake/$d/model.safetensors
done
fails=0
run() {  # label expect-regex [env ...] -- [run.sh start args ...]
  local label=$1 want=$2; shift 2; local ev=(); while (( $# )) && [[ $1 != -- ]]; do ev+=$1; shift; done
  (( $# )) || { print -r -- "FAIL $label: the case has no -- separator"; fails=$(( fails + 1 )); return; }; shift
  local out
  out=$(env -u DRAFT -u MTP -u DRAFT_AUTO_AGENTS -u DRAFT_AUTO_MAX_AGENTS -u DRAFT_CHOICE -u INFERD_CHIP \
        HF_HUB_CACHE=$T/empty/hub LMSTUDIO_MODELS=$T/lms INFERD_CACHE=$T/cache INFERD_CONFIG=${CFG:-$T/none.conf} \
        INFERD_MODELS=$DD $ev ./run.sh start --dry-run --model $M "$@" 2>&1)
  local got=$(print -r -- "$out" | grep -E '^run\.sh: |^drafter   |^          \(chosen: |^engine ' | sed 's/ \.\/build\/inferd .*//')
  local hit=0; print -r -- "$got" | grep -qE -- "${want#!}" && hit=1
  [[ $want == !* ]] && hit=$(( ! hit ))
  if (( hit )); then print -r -- "ok   $label"
  else print -r -- "FAIL $label: expected /$want/"; print -r -- "$got" | sed 's/^/       /'; fails=$(( fails + 1 )); fi
}
: > $T/none.conf   # an empty config file (INFERD_CONFIG set: must exist)
ULTRA=(INFERD_CHIP="Apple M5 Ultra" INFERD_RAM_GB=512 INFERD_METAL_GIB=480)
PRO=(INFERD_CHIP="Apple M5 Pro" INFERD_RAM_GB=64 INFERD_METAL_GIB=51.8)
SMALL=(INFERD_CHIP="Apple M6" INFERD_RAM_GB=32 INFERD_METAL_GIB=25.0 GGUF_NATIVE=1)  # q4opt: the 32 GB default since 0.7.8 (was GGUF_MID_BITS=4); load_plan counts the native experts (d24b771)
NONAX=(INFERD_CHIP="Apple M4 Pro" INFERD_RAM_GB=64 INFERD_METAL_GIB=51.8)
A=(--context 16384 --agent-context 8192)
DR=drafter:  # the start line
# --- the table, one case per row (Q4_DRAFT_TABLE): the first drafter of the row, everything on disk
run "ultra, 1 agent"      "$DR the checkpoint's MTP head \(table: Apple M5 Ultra \(ultra\), 1 agents\)" $ULTRA -- --agents 1 $A
run "ultra, 4 agents"     "$DR q4-dflash-inco .*\(table: Apple M5 Ultra \(ultra\), 4 agents\)" $ULTRA -- --agents 4 $A
run "ultra, 64 agents"    "$DR q4-dflash-inco .*\(table: Apple M5 Ultra \(ultra\), 64 agents\)" $ULTRA -- --agents 64 $A
run "ultra, 64 agents: DRAFT on the engine line, no MTP=1" "^engine .*DRAFT=[^ ]*incoai-Qwen4-35B-A3B-DFlash2" $ULTRA -- --agents 64 $A
run "ultra, 64 agents: no MTP=1" '!^engine .* MTP=1' $ULTRA -- --agents 64 $A
run "pro, 1 agent"        "$DR the checkpoint's MTP head \(table: Apple M5 Pro \(pro\), 1 agents\)" $PRO -- --agents 1 $A
run "pro, 2 agents (q4opt: MTP_K 1)" "$DR the checkpoint's MTP head \(table: Apple M5 Pro \(pro\), 2 agents\)" $PRO -- --agents 2 $A
run "pro, 4 agents (q4opt: MTP_K 1)" "$DR the checkpoint's MTP head \(table: Apple M5 Pro \(pro\), 4 agents\)" $PRO -- --agents 4 $A
run "pro, 5 agents"       "$DR q4-dflash [^ ]*RadixArk.*\(table: Apple M5 Pro \(pro\), 5 agents\)" $PRO -- --agents 5 $A
run "pro, 16 agents"      "$DR q4-dflash [^ ]*RadixArk.*\(table: Apple M5 Pro \(pro\), 16 agents\)" $PRO -- --agents 16 $A
run "32gb, 1 agent"       "$DR the checkpoint's MTP head \(table: Apple M6 \(32gb\), 1 agents\)" $SMALL -- --agents 1 $A
run "32gb, 2 agents (q4opt: MTP_K 1)" "$DR the checkpoint's MTP head \(table: Apple M6 \(32gb\), 2 agents\)" $SMALL -- --agents 2 $A
run "32gb, 4 agents"      "$DR q4-dflash-inco .*\(table: Apple M6 \(32gb\), 4 agents\)" $SMALL -- --agents 4 --context 8192 --agent-context 4096
run "no-nax, 1 agent"     "$DR q4-dflash-inco .*\(table: Apple M4 Pro \(no-nax\), 1 agents\)" $NONAX -- --agents 1 $A
run "no-nax, 4 agents"     "$DR the checkpoint's MTP head \(table: Apple M4 Pro \(no-nax\), 4 agents\)" $NONAX -- --agents 4 $A
run "no-nax, 16 agents"   "$DR q4-dflash-inco .*\(table: Apple M4 Pro \(no-nax\), 16 agents\)" $NONAX -- --agents 16 $A
run "M5 Max 128 GB is the pro class" "\(table: Apple M5 Max \(pro\), 16 agents\)" INFERD_CHIP="Apple M5 Max" INFERD_RAM_GB=128 INFERD_METAL_GIB=96 -- --agents 16 $A
run "no --agents: the sizing's agents (Studio 64)" "\(table: Apple M5 Ultra \(ultra\), 64 agents\)" $ULTRA -- $A
run "the reason reaches the engine (DRAFT_REASON, dry-run line)" "^          \(chosen: q4-dflash-inco .*table" $ULTRA -- --agents 64 $A
# --- fallbacks
run "Inco's not on disk: RadixArk's, with the reason" "$DR q4-dflash .*RadixArk.*\(table: .*\); skipped: q4-dflash-inco: incoai/Qwen4-35B-A3B-DFlash2 at revision c5a9152 is not on this Mac" $ULTRA INFERD_MODELS=$T/onlyr -- --agents 64 $A
run "neither on disk: the next measured (none at 64 agents)" "$DR none \(table: .*\); skipped: q4-dflash-inco: .*; q4-dflash: " $ULTRA INFERD_MODELS=$T/empty -- --agents 64 $A
run "neither on disk, 4 agents: the next measured (MTP head)" "$DR the checkpoint's MTP head \(table: .*\); skipped: q4-dflash-inco: .*; q4-dflash: " $ULTRA INFERD_MODELS=$T/empty -- --agents 4 $A
run "not the pinned revisions: as not on disk" "$DR none .*skipped: q4-dflash-inco: .* is not on this Mac" $ULTRA INFERD_MODELS=$T/fake -- --agents 64 $A
run "memory guard, 64 GB, 64 agents x 16k: no drafter" "$DR none .*skipped: q4-dflash: memory guard: KV would be" $PRO -- --agents 64 --context 16384 --agent-context 16384
run "pro, 64 agents, no --agent-context (q4opt: one agent's context): RadixArk" "$DR q4-dflash [^ ]*RadixArk.*\(table: Apple M5 Pro \(pro\), 64 agents\)" $PRO -- --agents 64 --context 16384
# q4opt (19 Dec): the 32 GB guard asks for one agent's context (gap-draft 3's 4 x 16k: DFlash2 38 vs none 40, a near tie;
# 8 x 4k at --context 16384: Inco 160 / 163 vs none 116), and refuses where the drafter leaves no room for it
run "memory guard, 32gb, 4 agents x 16k: one agent's context fits, so the drafter" "$DR q4-dflash-inco .*\(table: Apple M6 \(32gb\), 4 agents\)" $SMALL -- --agents 4 --context 32768
run "memory guard, 32gb, 16 agents x 16k: no drafter" "$DR none .*skipped: q4-dflash-inco: memory guard \(32 GB\): KV would be" $SMALL -- --agents 16 --context 16384
run "memory guard, 32gb, 4 agents, --context 8192: an agent holds at most the max context, so the drafter" "$DR q4-dflash-inco .*\(table: Apple M6 \(32gb\), 4 agents\)" $SMALL -- --agents 4 --context 8192
run "above the bands (DRAFT_AUTO_MAX_AGENTS 128): no drafter" "$DR none \(table: .*384 agents: above the measured bands" $ULTRA -- --agents 384 --context 8192 --agent-context 4096
run "DRAFT_AUTO_MAX_AGENTS=0: no upper bound" "$DR q4-dflash-inco .*\(table: .*384 agents\)" $ULTRA DRAFT_AUTO_MAX_AGENTS=0 -- --agents 384 --context 8192 --agent-context 4096
# --- overrides, in order
run "--draft none" "$DR none \(--draft none\)" $ULTRA -- --agents 64 $A --draft none
run "--draft q4-dflash (a name)" "$DR [^ ]*RadixArk-Qwen4-35B-A3B-Dflash2 \(--draft q4-dflash\)" $ULTRA -- --agents 1 $A --draft q4-dflash
run "--draft <dir>" "$DR $R \(--draft $R\)" $ULTRA -- --agents 4 $A --draft $R
run "MTP=0 from the environment" "$DR none \(MTP=0 set in the environment\)" $ULTRA MTP=0 -- --agents 64 $A
run "MTP=1 from the environment" "$DR the checkpoint's MTP head \(MTP=1 set in the environment\)" $ULTRA MTP=1 -- --agents 64 $A
run "DRAFT from the environment" "$DR DFlash2 $R \(DRAFT set in the environment\)" $ULTRA DRAFT=$R -- --agents 4 $A
run "DRAFT_CHOICE=none (environment)" "$DR none \(DRAFT_CHOICE=none in the environment\)" $ULTRA DRAFT_CHOICE=none -- --agents 64 $A
run "DRAFT_CHOICE=q4-dflash (environment)" "$DR q4-dflash .*\(DRAFT_CHOICE=q4-dflash in the environment\)" $ULTRA DRAFT_CHOICE=q4-dflash -- --agents 4 $A
run "DRAFT_CHOICE=mtp (environment)" "$DR the checkpoint's MTP head \(DRAFT_CHOICE=mtp in the environment\)" $ULTRA DRAFT_CHOICE=mtp -- --agents 64 $A
run "DRAFT_CHOICE asked for but not on disk: none, said" "$DR none \(DRAFT_CHOICE=q4-dflash-inco in the environment\); skipped: q4-dflash-inco: .*not on this Mac" $ULTRA DRAFT_CHOICE=q4-dflash-inco INFERD_MODELS=$T/onlyr -- --agents 4 $A
run "DRAFT_CHOICE=bogus: refused" "DRAFT_CHOICE must be auto, mtp, q4-dflash, q4-dflash-inco or none" $ULTRA DRAFT_CHOICE=bogus -- --agents 4 $A
# --- the config file
print -l -- "# drafter for this Mac" "DRAFT_CHOICE = q4-dflash   # RadixArk's" > $T/c1.conf
print -r -- "MTP=0" > $T/c2.conf
print -r -- "NOT_A_KNOB=1" > $T/c3.conf
print -r -- "this is not a setting" > $T/c4.conf
CFG=$T/c1.conf run "config file DRAFT_CHOICE over the table" "$DR q4-dflash .*\(DRAFT_CHOICE=q4-dflash in the config file $T/c1.conf\)" $ULTRA -- --agents 4 $A
CFG=$T/c1.conf run "environment DRAFT_CHOICE over the config file's" "$DR none \(DRAFT_CHOICE=none in the environment\)" $ULTRA DRAFT_CHOICE=none -- --agents 4 $A
CFG=$T/c1.conf run "--draft over the config file" "$DR none \(--draft none\)" $ULTRA -- --agents 4 $A --draft none
CFG=$T/c2.conf run "config file MTP=0" "$DR none \(MTP=0 set in the config file $T/c2.conf\)" $ULTRA -- --agents 4 $A
CFG=$T/c2.conf run "environment DRAFT_CHOICE over the config file's MTP" "$DR q4-dflash .*\(DRAFT_CHOICE=q4-dflash in the environment\)" $ULTRA DRAFT_CHOICE=q4-dflash -- --agents 4 $A
CFG=$T/c2.conf run "environment MTP over the config file's" "$DR the checkpoint's MTP head \(MTP=1 set in the environment\)" $ULTRA MTP=1 -- --agents 4 $A
CFG=$T/c3.conf run "config file: an unknown knob stops the start" "NOT_A_KNOB is not an inferd knob" $ULTRA -- --agents 4 $A
CFG=$T/c4.conf run "config file: a line that is not NAME=value stops the start" "line 1: not NAME=value" $ULTRA -- --agents 4 $A
CFG=$T/missing.conf run "INFERD_CONFIG naming a missing file stops the start" "INFERD_CONFIG=.* is not a readable file" $ULTRA -- --agents 4 $A
# --- 0.7.1's opt-in rule still replaces the table when set
run "DRAFT_AUTO_AGENTS=4, 64 agents: q4-dflash (0.7.1 rule)" "$DR q4-dflash \(auto: --agents 64 > DRAFT_AUTO_AGENTS=4" $ULTRA DRAFT_AUTO_AGENTS=4 -- --agents 64 $A
run "DRAFT_AUTO_AGENTS=4, 2 agents: MTP head (0.7.1 rule)" "$DR the checkpoint's MTP head \(auto: --agents 2 <= DRAFT_AUTO_AGENTS=4\)" $ULTRA DRAFT_AUTO_AGENTS=4 -- --agents 2 $A
# The same start named by its .gguf file (first part) rather than the folder, as most users start a GGUF
GF=(); [[ -d $M ]] && GF=($M/*.gguf(N)) && GF=(${(o)GF:#*/mtp-*}) && GF=(${GF:#*/mmproj*})
[[ -f $M && $M == *.gguf ]] && GF=($M)
if (( ${#GF} )); then
  M0=$M M=${GF[1]}
  run "GGUF file, ultra, 64 agents: table" "$DR q4-dflash-inco .*\(table: Apple M5 Ultra \(ultra\), 64 agents\)" $ULTRA -- --agents 64 $A
  run "GGUF file, memory guard, 64 GB, 64 agents x 16k: no drafter" "$DR none .*memory guard" $PRO -- --agents 64 --context 16384 --agent-context 16384
  M=$M0
else
  print -r -- "skip GGUF-file cases: $M is not a GGUF folder or file"
fi
print -r -- "draft_auto_test: $(( fails ? fails : 0 )) failed"
(( fails == 0 ))
