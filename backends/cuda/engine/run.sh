#!/bin/bash
# Start inferd + the OpenAI front end.  [MODEL=fn|ink|q36|q4|q4n|ds|nc|glimmer] ./run.sh [port=8300] [spec=1]
# MODEL=27b (default): Qwen3.8-27B NVFP4 + DFlash2.  MODEL=fn: Qwen3.8-Flash-Next FP4-Local + its MTP head
# (EP=2 EP_RANK=0 EP_ADDR=<rank0-ip>: rank 1 must be started on the peer with engine/run_ep1.sh).
# Logs: logs/{inferd,serve}.log in this checkout. Stop: ./stop.sh
cd "$(dirname "$0")"
PORT=${1:-8300}; SPEC=${2:-1}
[ "${MODEL:-27b}" = nc ] && exec ./run_nc.sh "$PORT" "$SPEC"  # Mistral NemoChonk: nc_server + the shared front end (run_nc.sh)
[ "${MODEL:-27b}" = glimmer ] && exec ./run_gl.sh "$PORT" "$SPEC"  # Muse Glimmer 1.5 NVFP4: gl_inferd + the shared front end (run_gl.sh)
if [ "${MODEL:-27b}" = fn ]; then
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--nvidia--Qwen3.8-Flash-Next-FP4-Local/snapshots/*)}
  BIN=./build/fn_inferd; DRAFT=mtp; NAME=${NAME:-qwen3.8-flash-next}
  export FN_GRAPH=${FN_GRAPH:-1}  # CUDA graphs on by default for serving (2026-11-24: 2-trial 1-64 curve passed, +11% at 1 agent)
  # KV pool: the engine's own default (52 GiB) plus Flash-Next's 76.6 GB of weights is more than a 128 GB Spark holds, so a
  # default start was killed by the kernel's OOM killer right after loading (0.7.4 vision leg, 11 Dec 2026). 14 GiB is what
  # production serves Flash-Next with images on (since 8 Dec; the vision tower needs ~2.6 GiB of MemAvailable).
  export KV_GB=${KV_GB:-14}
  # Single-stream drafting (2026-11-28, development notes "Flash-Next single-stream gap"): 48k frequency-ordered draft vocabulary and
  # chains up to 11 drafts at one decoder (2+ decoders unchanged). Draft-side only. MTP_VMAP= (empty) turns the map off.
  export MTP_VMAP=${MTP_VMAP-$(cd .. && pwd)/data/fn_draft_vocab48k.txt} DRAFT_BLOCK=${DRAFT_BLOCK:-12} DRAFT_SOLO_PCT=${DRAFT_SOLO_PCT:-50}
elif [ "${MODEL:-27b}" = ds ]; then  # DeepSeek V4.1 Flash, EXL3 pack; DS_WORLD=2 DS_RANK=0 DS_ADDR=<rank0-ip>
  . ./ds_defaults.sh  # SNAP + DS_RELEASE: the 1214 pair when the 1214 pack is in the HF cache, else 1017
  export DS_META=${DS_META:-$(cd .. && pwd)/data/ds_meta.bin} MAX_CTX=${MAX_CTX:-32768}
  # KV pool (0.7.7): 2 GiB unless set (KV_MB / KV_GB). Unset, the engine sized it for every live and snapshot slot at MAX_CTX
  # (32 + 40 slots x 32k = 7.09 GiB a box), which left the first box ~3 GiB: the vision tower's CUDA context then failed with
  # out of memory on some starts (r077b ds-tp2 vs1, 15 Dec). 2 GiB = 655k positions, the production setting.
  [ -z "${KV_MB:-}" ] && export KV_GB=${KV_GB:-2}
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
      VIEW=$TOOLS/gguf_view.py; [ -f $VIEW ] || VIEW=$(cd ../.. && pwd)/metal/frontend/gguf_view.py  # tarball / repo checkout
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
  # MTP drafter (the checkpoint's FP8 MTP layer; drafts are verified by the target, but drafted replies are not
  # byte-identical to plain greedy: 12 of 24 differed in exact, 7 Dec 2026), tuned as q4n:
  # 3 drafts, FP8 draft head over the first 98,304 vocabulary rows, CUDA graphs. Arg 2 = 0 turns drafting off; a converted
  # GGUF has no MTP layer, so drafting is off there.
  grep -q '"mtp\.' $SNAP/model.safetensors.index.json || { SPEC=0; echo "q4: no MTP layer in $SNAP: drafting off"; }
  export MAX_CTX=${MAX_CTX:-65536} DRAFT_BLOCK=${DRAFT_BLOCK:-4} MTP_LM8=${MTP_LM8:-1} MTP_VOCAB=${MTP_VOCAB:-98304} FN_GRAPH=${FN_GRAPH:-1}
  # PREFILL_SOLO=4096 (pf082s, 21 Dec): a lone prefill takes 4096-row steps (each 128-token expert tile re-reads its
  # weights half as often): q4_check 4k +4.5%, 32k +2% (paired, pfM); logits byte-identical to 2048, served
  # replies identical (sref, spec 0 and 1); +1.2 GiB scratch. Steps beside decoders keep PREFILL_BUSY (1024).
  # 8192 since 22 Dec (pf082s, main's ruling): with the grid.y fix (8c6828f3) 8,192-row steps score like 4,096 against the
  # chunked bf16 reference (pfBP: D16 PASS, D 0, median ratio 1.0; before the fix they were wrong, pfBB). 32k lone prefill
  # 4,096 -> 8,192-row steps: pfBR6. 16384 stays off (more memory for little more).
  export PREFILL_SOLO=${PREFILL_SOLO:-8192}
  # GEMM_SWZ_MIN=4096 (pf082s, 22 Dec; IDEAS #166): bf16 GEMMs of >= 4,096 rows take CUTLASS's 8-wide swizzled tile order
  # (tile order only: logits byte-identical, pfAV; served --ref MATCH at spec 0 and 1 at the production unit's settings, pfAZ).
  # 32k real-text lone prefill at 4,096-row steps 3,810/3,759 -> 3,986/3,947 tok/s (pfAV6); 1,024 / 2,048-row steps keep
  # the identity order (pfAY6: within noise either way). Memory unchanged (80.0 GiB allocated both ways).
  export GEMM_SWZ_MIN=${GEMM_SWZ_MIN:-4096}
  # PREFILL_BUSY=2048 (pf082s, 22 Dec; scheduler default 1024): prefill rows per step beside decoders. quick64 16 x 16k prime
  # 85.7/85.8 -> 75.1/75.1 s (pfBC6); a 32k cold prompt's TTFT under 8 decoders 11.07/11.0 -> 9.69/9.76 s, the decoders' p99 gap
  # during it 379/364 -> 636/650 ms (1.7x; main's bar 2x; pfBH6). D16 of the 2,048-row schedule vs 1,024 PASS (pfAE dumps).
  export PREFILL_BUSY=${PREFILL_BUSY:-2048}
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
else
  SNAP=${SNAP:-$(ls -d ~/.cache/huggingface/hub/models--unsloth--Qwen3.8-27B-NVFP4/snapshots/16b6*)}
  DRAFT=${DRAFT:-$(ls -d ~/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2/snapshots/*)}
  BIN=./build/inferd; NAME=${NAME:-qwen3.8-27b}
  # WEIGHTS (preview, sparkload 2026-11-29; any MODEL): where inferd reads the weights when not from SNAP: a .gguf or an
  # HF directory (block FP8 / bf16), converted at load (sets CONVERT=1). SNAP stays the front end's tokenizer /
  # processor / vision directory. KV_SCALES=<dir|file> supplies k/v scales for KV8=1; CONV_MLP=nvfp4 (27B).
fi
# Images are on by default (0.7.1) when the checkpoint carries a vision tower the front end runs (Qwen3.8-27B, Flash-Next,
# Inkling, Qwen4-35B-A3B, DeepSeek V4.1 Flash; a GGUF only with its mmproj); VISION=0 turns them off. The tower takes 1.3-1.9 GiB of device
# memory beside inferd (Qwen4 FP8, at rest / 8 concurrent images, 8 Dec 2026) and ~2.6 GiB of MemAvailable in all: a
# configuration sized to the last GB (e.g. Flash-Next at KV_GB=20) needs VISION=0 or a smaller KV_GB. The front end makes
# free memory for it out of page cache before each load and retries a failed load (frontend/serve.py, _Tower).
if [ -z "${VISION:-}" ]; then
  VISION=0
  case "${MODEL:-27b}" in
    27b|fn|ink|q36|q4|q4n) cat "$SNAP"/*.index.json 2>/dev/null | grep -q -E '"(model\.visual|vision_tower)\.' && VISION=1;;
    ds) cat "$SNAP"/*.index.json 2>/dev/null | grep -q -E '"vision\.blocks\.' && VISION=1;;  # DeepSeek V4.1 (ds-vision): vision.* + aligner.*
  esac
  [ $VISION = 1 ] && echo "run.sh: vision tower found: image input on (VISION=0 turns it off)"
fi
# DeepSeek two-box (ds-vision, 8 Dec): the tower's own room-making (frontend/vision_ds.py: drop the checkpoint's page
# cache before the CUDA context (VISION_DROP_CACHE), touch memory only down to MemAvailable 6 GiB) replaces the front end's
# _make_room, which touches down to 4 GiB:
# the memory guard (tools/ds_memguard.sh) stops both ranks below FLOOR_GIB, 4 in the production configuration.
[ "${MODEL:-27b}" = ds ] && VISION_FREE_GIB=${VISION_FREE_GIB:-0} VISION_DROP_CACHE=${VISION_DROP_CACHE:-1}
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
# a path into the HF cache written with ".." (e.g. ~/models/../.cache/huggingface/...) must still map to /hf: a
# snapshot directory mounted on its own holds only symlinks to ../../blobs, which do not resolve in the container
case "$SNAP" in */../*|*/./*) SNAP=$(realpath -s -m "$SNAP");; esac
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
  $(for v in VISION_COMPILE VISION_FEAT_CACHE_MB VISION_TOWER_PATCHES VISION_RETRY_S VISION_FREE_GIB VISION_DROP_CACHE VISION_TIMING INFERD_IMAGE_DECODE INFERD_IMAGE_CACHE INFERD_IMAGE_DECODE_TIMEOUT INFERD_SAMPLING_DEFAULTS INFERD_IMAGE_MAX_COUNT INFERD_IMAGE_REQ_BYTES INFERD_IMAGE_REQ_PIXELS INFERD_MAX_BODY_MB INFERD_MAX_PROMPT_CHARS INFERD_MAX_PROMPT_TOKENS INFERD_MAX_PREPROCESS INFERD_PREPROCESS_WAIT INFERD_MAX_INFLIGHT INFERD_MAX_INFLIGHT_MB MALLOC_ARENA_MAX MALLOC_TRIM_THRESHOLD_; do [ -n "${!v:-}" ] && echo "-e $v=${!v}"; done) \
  -v $HOME/.cache/huggingface:/hf:ro $SNAPMNT -v $ROOT:/w \
  --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/engine/frontend/serve.py --model "$CSNAP" --max-model-len "${MAX_CTX:-0}" \
  --socket /w/run/inferd.sock --port $PORT --name $NAME > /dev/null
for i in $(seq 1 60); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 2; done
curl -s http://127.0.0.1:$PORT/v1/models; echo
# VISION=1 (0.7.4): say whether image input is up. The front end loads the tower after it answers (~20 s) and, when a
# load fails, retries by itself with back-off (10 s, 30 s, ...); GET /health's "vision" shows the state. run.sh waits up
# to VISION_WAIT_S (120) for "ready", so the first two retries are inside the wait; VISION_WAIT_S=0 skips it.
if [ "${VISION:-0}" = 1 ] && [ "${VISION_WAIT_S:-120}" -gt 0 ]; then
  for i in $(seq 1 ${VISION_WAIT_S:-120}); do
    VS=$(curl -s http://127.0.0.1:$PORT/health | python3 -c 'import json, sys; v = json.load(sys.stdin).get("vision") or {}; print(v.get("state", "?"), v.get("next_attempt_in_s", ""), (v.get("last_error") or "")[:160])' 2>/dev/null)
    case "$VS" in ready*|unsupported*) break;; esac; sleep 1  # a first failed attempt is retried after 10 s, then 30 s
  done
  case "$VS" in
    ready*) echo "run.sh: image input: ready";;
    *) echo "run.sh: image input: NOT READY (vision ${VS:-unknown}); the front end retries the tower by itself: GET /health";;
  esac
fi
