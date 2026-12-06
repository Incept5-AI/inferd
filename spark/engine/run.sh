#!/bin/bash
# Start inferd + the OpenAI front end.  [MODEL=fn|ink|q36|q4|q4n|ds] ./run.sh [port=8300] [spec=1]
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
  BIN=./build/ds_inferd; DRAFT=mtp; NAME=${NAME:-deepseek-v4.1-flash}  # spec=1: DSpark (mtp.*); rank 1 needs DS_MTP=1
elif [ "${MODEL:-27b}" = q36 ]; then  # Qwen3.6-35B-A3B NVFP4; spec=1: its MTP head (DRAFT_BLOCK 4 = 3 drafts)
  SNAP=${SNAP:-$HOME/.cache/huggingface/hub/models--unsloth--Qwen3.6-35B-A3B-NVFP4/snapshots/739af1e7aac320af1682ed1e0cce369af4c5265d}
  BIN=./build/q36_inferd; DRAFT=mtp; NAME=${NAME:-qwen3.6-35b}
  export DRAFT_BLOCK=${DRAFT_BLOCK:-4} MAX_CTX=${MAX_CTX:-262144}
elif [ "${MODEL:-27b}" = q4 ]; then  # Qwen4-35B-A3B in Qwen's FP8 layout (-DFN -DQ4): the official FP8, or converted once from
  # WEIGHTS=<Unsloth GGUF, first shard> or WEIGHTS=<Qwen's bf16 folder> (0.6.3): 8-bit experts, exact dequantisation elsewhere
  if [ -n "${WEIGHTS:-}" ]; then
    CACHE=${INFERD_CACHE:-$HOME/.cache/inferd}; mkdir -p $CACHE
    W=$(readlink -f "$WEIGHTS"); WD=$(dirname "$W")
    case "$W" in
      *.gguf) KIND=gguf; OUTD=$CACHE/q4-$(basename "${W%.gguf}" | sed 's/-0000[0-9]-of-0000[0-9]$//');;
      *) [ -f "$W/model.safetensors.index.json" ] || { echo "q4: WEIGHTS=$WEIGHTS is neither a .gguf nor a checkpoint folder"; exit 1; }
         KIND=bf16; OUTD=$CACHE/q4-$(basename "$W");;
    esac
    if [ ! -f $OUTD/.converted ]; then  # once; the converters run in the front end's image (torch, safetensors)
      echo "q4: converting $W ($KIND) into $OUTD (once; a few minutes)"
      rm -rf $OUTD; mkdir -p $OUTD
      TOOLS=$(cd ../tools && pwd); PYL=$CACHE/pylib
      VIEW=$TOOLS/gguf_view.py; [ -f $VIEW ] || VIEW=$(cd ../.. && pwd)/engine/frontend/gguf_view.py  # tarball / repo checkout
      if [ $KIND = gguf ] && [ ! -d $PYL/gguf ]; then  # gguf-py (MIT) for the dequantisers, pinned, installed once
        docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -v $CACHE:/c --entrypoint pip vllm/vllm-openai:v0.32.0 \
          install -q --no-deps --target /c/pylib gguf==0.19.0 || { echo "q4: could not install gguf-py"; exit 1; }
      fi
      # GGUF: mount the quant folder's parent so the view also finds mmproj*.gguf one level up (Unsloth's layout)
      if [ $KIND = gguf ]; then MNT=$(dirname "$WD"); SRC=/src/$(basename "$WD")/$(basename "$W"); else MNT=$WD; SRC=/src; fi
      docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e PYTHONPATH=/c/pylib -v $CACHE:/c -v "$MNT":/src:ro \
        -v $TOOLS:/t:ro -v $VIEW:/view/gguf_view.py:ro --entrypoint python3 vllm/vllm-openai:v0.32.0 \
        $( [ $KIND = gguf ] && echo "/t/conv_gguf_q4.py $SRC /c/$(basename $OUTD) --view /view/gguf_view.py" \
                             || echo "/t/conv_hf_bf16_q4.py $SRC /c/$(basename $OUTD)") || { echo "q4: conversion failed"; exit 1; }
      touch $OUTD/.converted
    fi
    SNAP=$OUTD; unset WEIGHTS
  fi
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--Qwen--Qwen4-35B-A3B-FP8/snapshots/7e689cc8aa1658cac9c3186dacd502852f312385)}
  BIN=./build/q4_inferd; DRAFT=mtp; NAME=${NAME:-qwen4-35b-a3b}
  # MTP drafter (the checkpoint's FP8 MTP layer; lossless in exact: drafted == plain greedy, 2026-12-04), tuned as q4n:
  # 3 drafts, FP8 draft head over the first 98,304 vocabulary rows, CUDA graphs. Arg 2 = 0 turns drafting off; a converted
  # GGUF has no MTP layer, so drafting is off there.
  grep -q '"mtp\.' $SNAP/model.safetensors.index.json || { SPEC=0; echo "q4: no MTP layer in $SNAP: drafting off"; }
  export MAX_CTX=${MAX_CTX:-65536} DRAFT_BLOCK=${DRAFT_BLOCK:-4} MTP_LM8=${MTP_LM8:-1} MTP_VOCAB=${MTP_VOCAB:-98304} FN_GRAPH=${FN_GRAPH:-1}
  # the checkpoint keeps its tokenizer and chat template in tokenizer-compat/: the front end gets them plus the configs
  FE=$(cd .. && pwd)/data/q4fe; mkdir -p $FE
  cp -L $SNAP/tokenizer-compat/* $SNAP/config.json $SNAP/generation_config.json $FE/ || { echo "q4: no tokenizer-compat in $SNAP"; exit 1; }
elif [ "${MODEL:-27b}" = q4n ]; then  # Qwen4-35B-A3B NVFP4 (RadixArk ModelOpt, W4A4 experts; -DQ4NV, 2026-12-04); no drafter yet
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--RadixArk--Qwen4-35B-A3B-NVFP4/snapshots/* | head -1)}
  BIN=./build/q4n_inferd; DRAFT=mtp; NAME=${NAME:-qwen4-35b-a3b}
  # MTP drafter (its bf16 experts are FP8-quantized at load; drafts only, lossless) tuned as Qwen3.6-35B: 3 drafts, FP8 draft
  # head over the first 98,304 vocabulary rows. CUDA graphs on. Fast pieces come from the caller (Q4_DENSE8 LM8 HC8 STATE KV8).
  # GDN_RECUR2=1 (opt-in, 0.6.4): two threads per GDN state column; +3.6% step at 64 sequences, KL vs bf16 unchanged
  # (0.0445 vs 0.0446, fast preset, decode). Not byte-identical, so not a default in a patch release.
  export MAX_CTX=${MAX_CTX:-65536} DRAFT_BLOCK=${DRAFT_BLOCK:-4} MTP_LM8=${MTP_LM8:-1} MTP_VOCAB=${MTP_VOCAB:-98304} FN_GRAPH=${FN_GRAPH:-1} GDN_RECUR2=${GDN_RECUR2:-0}
  FE=$(cd .. && pwd)/data/q4fe; mkdir -p $FE
  cp -L $SNAP/tokenizer-compat/* $SNAP/config.json $SNAP/generation_config.json $FE/ || { echo "q4n: no tokenizer-compat in $SNAP"; exit 1; }
elif [ "${MODEL:-27b}" = ink ]; then  # Inkling 2 Mini; spec=1: DSpark (mtp.safetensors in the checkpoint)
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--thinkingmachines--Inkling-2-Mini/snapshots/*)}
  BIN=./build/ink_inferd; DRAFT=mtp; NAME=${NAME:-inkling-2-mini}
  export INK_GRAPH=${INK_GRAPH:-1} MAX_CTX=${MAX_CTX:-131072}
  # Drafter (2026-11-30): incoai/Inkling-2-Mini-DFlash2 at the pinned revision below when present (the HF cache
  # snapshot of that revision, or ~/models/hf/Inkling-2-Mini-DFlash2), its model.safetensors checked against the pinned
  # sha256; otherwise the checkpoint's DSpark head. DRAFT_DF2=<dir> uses that directory as is (unpinned);
  # DRAFT_DF2= (set, empty) forces DSpark. inferd prints the drafter in use at start-up ("drafter: ...").
  DF2_REV=4f9088ea66c21f2b99ed657d1941c306b03e84d2
  DF2_SHA=217980ab00d116693fa5946df7bbfd967caf5fac1f529afd541fbd470ddb54ee
  if [ "$SPEC" = 1 ] && [ -z "${DRAFT_DF2+x}" ]; then
    DF2_CAND="$HOME/.cache/huggingface/hub/models--incoai--Inkling-2-Mini-DFlash2/snapshots/$DF2_REV $HOME/models/hf/Inkling-2-Mini-DFlash2"
    for d in $DF2_CAND; do
      if [ -f "$d/model.safetensors" ] && [ "$(sha256sum < "$d/model.safetensors" | cut -c1-64)" = "$DF2_SHA" ]; then
        export DRAFT_DF2=$d DRAFT_DF2_REV=$DF2_REV; break
      fi
    done
    [ -n "${DRAFT_DF2:-}" ] || export DRAFT_DF2= DRAFT_NOTE="DFlash2 ${DF2_REV:0:12} not found (or sha256 mismatch) at ${DF2_CAND// / or }"
  elif [ -n "${DRAFT_DF2:-}" ]; then export DRAFT_DF2_REV=${DRAFT_DF2_REV:-unpinned}
  else export DRAFT_NOTE="DRAFT_DF2 set empty: DSpark forced"
  fi
  export DF2_VMAP=${DF2_VMAP-$(cd .. && pwd)/data/ink_dvocab.txt}
else
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/16b6*)}
  DRAFT=${DRAFT:-$(ls -d ~/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/*)}
  BIN=./build/inferd; NAME=${NAME:-qwen3.8-27b}
  # WEIGHTS (preview, sparkload 2026-11-29; any MODEL): where inferd reads the weights when not from SNAP: a .gguf or an
  # HF directory (block FP8 / bf16), converted at load (sets CONVERT=1). SNAP stays the front end's tokenizer /
  # processor / vision directory. KV_SCALES=<dir|file> supplies k/v scales for KV8=1; CONV_MLP=nvfp4 (27B).
fi
# Images are on by default (0.7.1) when the checkpoint carries a vision tower the front end runs (Qwen3.8-27B, Flash-Next,
# Inkling, Qwen4-35B-A3B; a GGUF only with its mmproj); VISION=0 turns them off. The tower takes ~3 GB of device memory
# beside inferd: a configuration sized to the last GB (e.g. Flash-Next at KV_GB=20) needs VISION=0 or a smaller KV_GB.
if [ -z "${VISION:-}" ]; then
  VISION=0
  case "${MODEL:-27b}" in
    27b|fn|ink|q36|q4|q4n) cat "$SNAP"/*.index.json 2>/dev/null | grep -q -E '"(model\.visual|vision_tower)\.' && VISION=1;;
  esac
  [ $VISION = 1 ] && echo "run.sh: vision tower found: image input on (VISION=0 turns it off)"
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
if [ -n "${FE:-}" ]; then  # MODEL=q4 / q4n: tokenizer + template + configs, under the mounted checkout
  # VISION=1: the front end loads the tower from the checkpoint itself, so link its index and the shards holding
  # model.visual.* into the folder (link targets are the checkpoint's paths inside the front-end container). The links
  # from an earlier VISION=1 start go first in every start: left behind, a VISION=0 server answered an image with 503
  # "vision tower could not be loaded" (no GPU in its container) instead of 400 "no vision tower".
  rm -f $FE/*.safetensors $FE/model.safetensors.index.json $FE/preprocessor_config.json
  if [ "${VISION:-0}" = 1 ]; then
    cp -L "$SNAP/preprocessor_config.json" $FE/ 2>/dev/null || true  # the image processor (vision_qwen.py builds it)
    ln -s "$CSNAP/model.safetensors.index.json" $FE/model.safetensors.index.json
    for f in $(python3 -c "import json,sys; print(' '.join(sorted({f for k, f in json.load(open(sys.argv[1]))['weight_map'].items() if k.startswith('model.visual.')})))" "$SNAP/model.safetensors.index.json"); do
      ln -s "$CSNAP/$f" "$FE/$f"
    done
  fi
  CSNAP=/w/data/q4fe
fi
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
