#!/bin/zsh
# draft_auto_test.zsh QWEN4_MODEL [DRAFTER_DIR]: run.sh's Qwen4 drafter auto-selection (DRAFT_AUTO_AGENTS, 0.7.1), from
# `run.sh start --dry-run` (reads checkpoint headers through build/load_plan; loads no model, starts nothing).
#   QWEN4_MODEL  a Qwen4-35B-A3B checkpoint with its MTP head (Unsloth GGUF file or folder, or Qwen's folder)
#   DRAFTER_DIR  RadixArk/Qwen4-35B-A3B-Dflash2 at the pinned revision (default: $INFERD_MODELS or ~/models /
#                RadixArk-Qwen4-35B-A3B-Dflash2); its parent directory is used as INFERD_MODELS
# Cases: (0) the default (off): the MTP head, as 0.7.0; with DRAFT_AUTO_AGENTS=4: (1) on disk + 64 agents on a large budget -> q4-dflash; (1b) above DRAFT_AUTO_MAX_AGENTS -> MTP head; (2) on disk + 2 agents -> MTP head; (3) not on disk ->
# MTP head; (3b) a copy that is not the pinned revision -> MTP head; (4) memory guard: 64 agents x 16k on a 64 GB
# budget -> MTP head; (5) DRAFT_AUTO_AGENTS=0, MTP=0, --draft none and an explicit --draft each win.
# A pattern starting with ! must NOT match. Machine overrides (INFERD_RAM_GB / INFERD_METAL_GIB) make the result independent of the Mac it runs on.
emulate -L zsh
setopt pipe_fail
cd "${0:A:h}/.." || exit 2   # engine/ (or the unpacked release)
M=${1:?usage: tools/draft_auto_test.zsh QWEN4_MODEL [DRAFTER_DIR]}
D=${2:-${INFERD_MODELS:-$HOME/models}/RadixArk-Qwen4-35B-A3B-Dflash2}
[[ -f $D/model.safetensors ]] || { print -u2 "draft_auto_test: no drafter at $D"; exit 2; }
T=$(mktemp -d) || exit 2; trap 'rm -rf $T' EXIT
mkdir -p $T/empty/hub $T/lms $T/fake/RadixArk-Qwen4-35B-A3B-Dflash2 $T/cache
cp $D/config.json $T/fake/RadixArk-Qwen4-35B-A3B-Dflash2/ && print -n 'not the pinned weights' > $T/fake/RadixArk-Qwen4-35B-A3B-Dflash2/model.safetensors
fails=0
run() {  # label expect-regex [env ...] -- [run.sh start args ...]
  local label=$1 want=$2; shift 2; local ev=(); while [[ $1 != -- ]]; do ev+=$1; shift; done; shift
  local out
  out=$(env -u DRAFT -u MTP -u DRAFT_AUTO_AGENTS -u DRAFT_AUTO_MAX_AGENTS HF_HUB_CACHE=$T/empty/hub LMSTUDIO_MODELS=$T/lms INFERD_CACHE=$T/cache \
        INFERD_MODELS=${D:h} $ev ./run.sh start --dry-run --model $M "$@" 2>&1)
  local got=$(print -r -- "$out" | grep -E '^run\.sh: drafter: |^drafter   |^engine ' | sed 's/ \.\/build\/inferd .*//')
  local hit=0; print -r -- "$got" | grep -qE -- "${want#!}" && hit=1
  [[ $want == !* ]] && hit=$(( ! hit ))
  if (( hit )); then print -r -- "ok   $label"
  else print -r -- "FAIL $label: expected /$want/"; print -r -- "$got" | sed 's/^/       /'; fails=$(( fails + 1 )); fi
}
# Auto-selection is off by default (0.7.1): the cases turn it on as DRAFT_AUTO_AGENTS=4 with the band's upper end fixed
# at 192 here, so they do not depend on the shipped DRAFT_AUTO_MAX_AGENTS default
OFF=(INFERD_RAM_GB=512 INFERD_METAL_GIB=480)
BIG=($OFF DRAFT_AUTO_AGENTS=4 DRAFT_AUTO_MAX_AGENTS=192)
SMALL=(INFERD_RAM_GB=64 INFERD_METAL_GIB=51.8 DRAFT_AUTO_AGENTS=4 DRAFT_AUTO_MAX_AGENTS=192)
run "default (off), 64 agents, drafter on disk: no auto line" '!^run\.sh: drafter: ' $OFF -- --agents 64 --context 16384
run "default (off), 64 agents, drafter on disk: the MTP head, as 0.7.0" "^drafter   the checkpoint's MTP head \(MTP=1\)" $OFF -- --agents 64 --context 16384
run "default (off), 64 agents: no DRAFT on the engine line" "!DRAFT=[^ ]*RadixArk" $OFF -- --agents 64 --context 16384
run "on disk, 64 agents: q4-dflash" 'drafter: q4-dflash \(auto: --agents 64 > DRAFT_AUTO_AGENTS=4; MTP drafts only at <=4 decoders\)' $BIG -- --agents 64 --context 16384
run "on disk, 64 agents: DRAFT set, no MTP=1" "DRAFT=[^ ]*RadixArk-Qwen4-35B-A3B-Dflash2" $BIG -- --agents 64 --context 16384
run "on disk, 64 agents: no MTP=1 on the engine line" '!^engine .* MTP=1' $BIG -- --agents 64 --context 16384
run "on disk, 2 agents: MTP head" "drafter: the checkpoint's MTP head \(auto: --agents 2 <= DRAFT_AUTO_AGENTS=4\)" $BIG -- --agents 2 --context 16384
run "on disk, 2 agents: MTP=1 on the engine line" '^engine .*MTP=1' $BIG -- --agents 2 --context 16384
run "not on disk: MTP head" "drafter: the checkpoint's MTP head \(auto: q4-dflash, .* is not on this Mac" $BIG INFERD_MODELS=$T/empty -- --agents 64 --context 16384
run "on disk but not the pinned revision: MTP head" "drafter: the checkpoint's MTP head \(auto: q4-dflash, .* is not on this Mac" $BIG INFERD_MODELS=$T/fake -- --agents 64 --context 16384
run "memory guard, 64 GB, 64 agents x 16k: MTP head" "drafter: the checkpoint's MTP head \(auto: memory guard: with q4-dflash KV would be" $SMALL -- --agents 64 --context 16384 --agent-context 16384
run "64 GB, 8 agents x 16k: q4-dflash" 'drafter: q4-dflash \(auto: --agents 8 > DRAFT_AUTO_AGENTS=4' $SMALL -- --agents 8 --context 16384 --agent-context 16384
run "384 agents, above DRAFT_AUTO_MAX_AGENTS=192: MTP head" "drafter: the checkpoint's MTP head \(auto: --agents 384 > DRAFT_AUTO_MAX_AGENTS=192; DFlash2 costs more than it saves" $BIG -- --agents 384 --context 8192 --agent-context 8192
run "shipped bound (DRAFT_AUTO_MAX_AGENTS unset = 128): 128 agents q4-dflash" 'drafter: q4-dflash \(auto: --agents 128 > DRAFT_AUTO_AGENTS=4' $OFF DRAFT_AUTO_AGENTS=4 -- --agents 128 --context 8192 --agent-context 8192
run "shipped bound (DRAFT_AUTO_MAX_AGENTS unset = 128): 129 agents MTP head" "drafter: the checkpoint's MTP head \(auto: --agents 129 > DRAFT_AUTO_MAX_AGENTS=128;" $OFF DRAFT_AUTO_AGENTS=4 -- --agents 129 --context 8192 --agent-context 8192
run "DRAFT_AUTO_MAX_AGENTS=0: no bound, 384 agents: q4-dflash" 'drafter: q4-dflash \(auto: --agents 384 > DRAFT_AUTO_AGENTS=4' $BIG DRAFT_AUTO_MAX_AGENTS=0 -- --agents 384 --context 8192 --agent-context 8192
run "DRAFT_AUTO_MAX_AGENTS=64: 64 agents is inside the band" 'drafter: q4-dflash \(auto: --agents 64 > DRAFT_AUTO_AGENTS=4' $BIG DRAFT_AUTO_MAX_AGENTS=64 -- --agents 64 --context 16384
run "DRAFT_AUTO_AGENTS=0: off" "^drafter   the checkpoint's MTP head \(MTP=1\)" $BIG DRAFT_AUTO_AGENTS=0 -- --agents 64 --context 16384
run "DRAFT_AUTO_AGENTS=64: 64 agents stay on the head" "drafter: the checkpoint's MTP head \(auto: --agents 64 <= DRAFT_AUTO_AGENTS=64\)" $BIG DRAFT_AUTO_AGENTS=64 -- --agents 64 --context 16384
run "MTP=0 wins: no drafter" '^drafter   none' $BIG MTP=0 -- --agents 64 --context 16384
run "--draft none wins: no drafter" '^drafter   none' $BIG -- --agents 64 --context 16384 --draft none
run "explicit --draft wins (no auto line)" "^drafter   $D" $BIG -- --agents 2 --context 16384 --draft $D
# The same start named by its .gguf file (first part) rather than the folder, as most users start a GGUF: load_plan names
# the served row `keep` once the GGUF's MLX cache exists and `bf16` before (both must give an estimate)
GF=(); [[ -d $M ]] && GF=($M/*.gguf(N)) && GF=(${(o)GF:#*/mtp-*}) && GF=(${GF:#*/mmproj*})
[[ -f $M && $M == *.gguf ]] && GF=($M)
if (( ${#GF} )); then
  M0=$M M=${GF[1]}
  run "GGUF file, 64 agents: q4-dflash" 'drafter: q4-dflash \(auto: --agents 64 > DRAFT_AUTO_AGENTS=4' $BIG -- --agents 64 --context 16384
  run "GGUF file, fast, 384 agents x 8k, --kv 140, no bound: q4-dflash" 'drafter: q4-dflash \(auto: --agents 384 > DRAFT_AUTO_AGENTS=4' $BIG INFERD_PRESET=fast DRAFT_AUTO_MAX_AGENTS=0 -- --agents 384 --context 8192 --agent-context 8192 --kv 140
  run "GGUF file, memory guard, 64 GB, 64 agents x 16k: MTP head" "drafter: the checkpoint's MTP head \(auto: memory guard" $SMALL -- --agents 64 --context 16384
  M=$M0
else
  print -r -- "skip GGUF-file cases: $M is not a GGUF folder or file"
fi
print -r -- "draft_auto_test: $(( fails ? fails : 0 )) failed"
(( fails == 0 ))
