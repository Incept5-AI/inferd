#!/bin/bash
# Start inferd + the OpenAI front end.  [MODEL=fn|ink|q36|q4] ./run.sh [port=8300] [spec=1]
# MODEL=27b (default): Qwen3.8-27B NVFP4 + DFlash2.  MODEL=fn: Qwen3.8-Flash-Next FP4-Local + its MTP head
# (EP=2 EP_RANK=0 EP_ADDR=<rank0-ip>: rank 1 must be started on the peer with engine/run_ep1.sh).
# Logs: logs/{inferd,serve}.log in this checkout. Stop: ./stop.sh
cd "$(dirname "$0")"
PORT=${1:-8300}; SPEC=${2:-1}
if [ "${MODEL:-27b}" = fn ]; then
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/*)}
  BIN=./build/fn_inferd; DRAFT=mtp; NAME=${NAME:-qwen3.8-flash-next}
  export FN_GRAPH=${FN_GRAPH:-1}  # CUDA graphs on by default for serving (2026-11-24: 2-trial 1-64 curve passed, +11% at 1 agent)
  # Single-stream drafting (2026-11-28, development notes "Flash-Next single-stream gap"): 48k frequency-ordered draft vocabulary and
  # chains up to 11 drafts at one decoder (2+ decoders unchanged). Draft-side only. MTP_VMAP= (empty) turns the map off.
  export MTP_VMAP=${MTP_VMAP-$(cd .. && pwd)/data/fn_draft_vocab48k.txt} DRAFT_BLOCK=${DRAFT_BLOCK:-12} DRAFT_SOLO_PCT=${DRAFT_SOLO_PCT:-50}
elif [ "${MODEL:-27b}" = ds ]; then  # DeepSeek V4.1 Flash, EXL3 pack; DS_WORLD=2 DS_RANK=0 DS_ADDR=<rank0-ip>
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw/snapshots/*)}
  export DS_RELEASE=${DS_RELEASE:-$(ls -d ~/.cache/huggingface/hub/models--deepseek-ai--DeepSeek-V4.1-Flash-1017/snapshots/*)}
  export DS_META=${DS_META:-$(cd .. && pwd)/data/ds_meta.bin} MAX_CTX=${MAX_CTX:-32768}
  BIN=./build/ds_inferd; DRAFT=-; NAME=${NAME:-deepseek-v4.1-flash}
elif [ "${MODEL:-27b}" = q36 ]; then  # Qwen3.6-35B-A3B NVFP4; spec=1: its MTP head (DRAFT_BLOCK 4 = 3 drafts)
  SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-NVFP4/snapshots/739af1e7aac320af1682ed1e0cce369af4c5265d}
  BIN=./build/q36_inferd; DRAFT=mtp; NAME=${NAME:-qwen3.6-35b}
  export DRAFT_BLOCK=${DRAFT_BLOCK:-4} MAX_CTX=${MAX_CTX:-262144}
elif [ "${MODEL:-27b}" = q4 ]; then  # Qwen4-35B-A3B-FP8 (-DFN -DQ4, 2026-12-04); exact, no drafter yet (spec 0)
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/7e689cc8aa1658cac9c3186dacd502852f312385)}
  BIN=./build/q4_inferd; DRAFT=-; NAME=${NAME:-qwen4-35b-a3b}; SPEC=0
  export MAX_CTX=${MAX_CTX:-65536}
  # the FP8 repo keeps its tokenizer and chat template in tokenizer-compat/: the front end gets them plus the configs
  FE=$(cd .. && pwd)/data/q4fe; mkdir -p $FE
  cp -L $SNAP/tokenizer-compat/* $SNAP/config.json $SNAP/generation_config.json $FE/ || { echo "q4: no tokenizer-compat in $SNAP"; exit 1; }
elif [ "${MODEL:-27b}" = q4n ]; then  # Qwen4-35B-A3B NVFP4 (RadixArk ModelOpt, W4A4 experts; -DQ4NV, 2026-12-04); no drafter yet
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/* | head -1)}
  BIN=./build/q4n_inferd; DRAFT=mtp; NAME=${NAME:-qwen4-35b-a3b}
  # MTP drafter (its bf16 experts are FP8-quantized at load; drafts only, lossless) tuned as Qwen3.6-35B: 3 drafts, FP8 draft
  # head over the first 98,304 vocabulary rows. CUDA graphs on. Fast pieces come from the caller (Q4_DENSE8 LM8 HC8 STATE KV8).
  export MAX_CTX=${MAX_CTX:-65536} DRAFT_BLOCK=${DRAFT_BLOCK:-4} MTP_LM8=${MTP_LM8:-1} MTP_VOCAB=${MTP_VOCAB:-98304} FN_GRAPH=${FN_GRAPH:-1}
  FE=$(cd .. && pwd)/data/q4fe; mkdir -p $FE
  cp -L $SNAP/tokenizer-compat/* $SNAP/config.json $SNAP/generation_config.json $FE/ || { echo "q4n: no tokenizer-compat in $SNAP"; exit 1; }
elif [ "${MODEL:-27b}" = ink ]; then  # Inkling 2 Mini; spec=1: DSpark (mtp.safetensors in the checkpoint)
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*)}
  BIN=./build/ink_inferd; DRAFT=mtp; NAME=${NAME:-inkling-2-mini}
  export INK_GRAPH=${INK_GRAPH:-1} MAX_CTX=${MAX_CTX:-131072}
else
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/16b6*)}
  DRAFT=${DRAFT:-$(ls -d ~/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/*)}
  BIN=./build/inferd; NAME=${NAME:-qwen3.8-27b}
  # WEIGHTS (preview, sparkload 2026-11-29; any MODEL): where inferd reads the weights when not from SNAP: a .gguf or an
  # HF directory (block FP8 / bf16), converted at load (sets CONVERT=1). SNAP stays the front end's tokenizer /
  # processor / vision directory. KV_SCALES=<dir|file> supplies k/v scales for KV8=1; CONV_MLP=nvfp4 (27B).
fi
[ "$SPEC" = 1 ] || DRAFT=-
ROOT=$(cd .. && pwd); RUN=$ROOT/run; LOGS=$ROOT/logs; mkdir -p $RUN $LOGS; chmod 700 $RUN
[ "${MODEL:-27b}" = ds ] && . ./ds_meta_ensure.sh "$DS_RELEASE" "$DS_META" "$ROOT" "$SNAP"  # first start: build data/ds_meta.bin (not shipped)
# WEIGHTS=<.gguf | HF dir> (preview): load-time conversion (CONVERT=1); config.json for an Inkling GGUF comes from SNAP
[ -n "${WEIGHTS:-}" ] && [ "$WEIGHTS" != "$SNAP" ] && export CONVERT=1 CONFIG_DIR=${CONFIG_DIR:-$SNAP}
nohup $BIN "${WEIGHTS:-$SNAP}" $RUN/inferd.sock "$DRAFT" > $LOGS/inferd.log 2>&1 &
echo $! > $RUN/inferd.pid
for i in $(seq 1 400); do
  grep -q "listening on" $LOGS/inferd.log && break
  kill -0 "$(cat $RUN/inferd.pid)" 2>/dev/null || { echo "inferd exited before listening (log: $LOGS/inferd.log)"; tail $LOGS/inferd.log; exit 1; }
  sleep 2
done
grep "listening on" $LOGS/inferd.log || { echo "inferd failed"; tail $LOGS/inferd.log; exit 1; }
CSNAP=/hf/${SNAP#$HOME/.cache/huggingface/}
SNAPMNT=""  # a checkpoint outside the HF cache (e.g. ~/models/<name>): mounted read-only at /snap
case "$SNAP" in $HOME/.cache/huggingface/*) ;; *) SNAPMNT="-v $(dirname "$SNAP"):/snap:ro"; CSNAP=/snap/$(basename "$SNAP");; esac
[ -n "${FE:-}" ] && CSNAP=/w/data/q4fe  # MODEL=q4: tokenizer + template + configs, under the mounted checkout
docker rm -f ${FE_NAME:-isfe} >/dev/null 2>&1
# VISION=1 (2026-11-26): image input; the front end runs the vision tower on the GPU (frontend/vision_*.py)
docker run -d --name ${FE_NAME:-isfe} --network host --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HUB_OFFLINE=1 ${INK_THINK_OFF:+-e INK_THINK_OFF=$INK_THINK_OFF} \
  $([ "${VISION:-0}" = 1 ] && echo "--gpus all -e VISION=1") \
  $(for v in VISION_COMPILE VISION_FEAT_CACHE_MB VISION_RETRY_S VISION_TIMING INFERD_IMAGE_DECODE INFERD_IMAGE_CACHE INFERD_IMAGE_DECODE_TIMEOUT INFERD_SAMPLING_DEFAULTS; do [ -n "${!v:-}" ] && echo "-e $v=${!v}"; done) \
  -v $HOME/.cache/huggingface:/hf:ro $SNAPMNT -v $ROOT:/w \
  --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/engine/frontend/serve.py --model "$CSNAP" --max-model-len "${MAX_CTX:-0}" \
  --socket /w/run/inferd.sock --port $PORT --name $NAME > /dev/null
for i in $(seq 1 60); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 2; done
curl -s http://127.0.0.1:$PORT/v1/models; echo
