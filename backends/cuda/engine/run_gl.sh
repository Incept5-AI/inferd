#!/bin/bash
# MODEL=glimmer ./run.sh [port=8300] [spec=1]: Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B-NVFP4, ModelOpt) on a
# DGX Spark: build/gl_inferd (tools/server.cu + src/scheduler.h with -DGL) + the shared front end (the Mac tree's serve.py
# with profiles/glimmer.py: ATEM channels, tool calls, reasoning_effort low / medium / high / xhigh, thinking off), in the
# same vLLM image, uid handling and run/log layout as every Spark model (stop: ./stop.sh). Lane glimspark, 20 Dec 2026.
#   SNAP        the checkpoint folder (default ~/models/glimmer15/meta-NVFP4-10be8b0, else the HF cache snapshot)
#   MAX_SEQS    concurrent requests (16); MAX_CTX tokens per request (131072); KV_GB global-layer K/V pool (24);
#               SNAPSHOTS prefix-cache snapshot slots (32); PREFILL_CHUNK rows per step (2048); PREFILL_BUSY prefill rows per
#               step while others decode (2048, the scheduler's default is 1024: with drafted replies that end in one verify
#               step, 16 agents' cached follow-up turns, ~1.1-2k rows, must start in one step, not over two or three)
#   spec=1      Meta's DFlash2 assistant (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant; DRAFT_DIR=<folder>, default
#               ~/models/glimmer15/meta-NVFP4-assistant-29586ef, else the HF cache); without it, plain decode
#   VISION      1 (default when the checkpoint has its vision tower) / 0; the tower runs in torch in the front end
cd "$(dirname "$0")"
PORT=${1:-8300}; SPEC=${2:-1}
if [ -z "${SNAP:-}" ]; then
  SNAP=$HOME/models/glimmer15/meta-NVFP4-10be8b0
  [ -f "$SNAP/config.json" ] || SNAP=$(ls -d ~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4/snapshots/* 2>/dev/null | head -1)
fi
[ -f "$SNAP/config.json" ] && grep -q '"muse_glimmer' "$SNAP/config.json" || { echo "glimmer: no Muse Glimmer checkpoint at SNAP=$SNAP"; exit 1; }
export MAX_SEQS=${MAX_SEQS:-16} MAX_CTX=${MAX_CTX:-131072} KV_GB=${KV_GB:-24} SNAPSHOTS=${SNAPSHOTS:-32}
export PREFILL_CHUNK=${PREFILL_CHUNK:-2048} PREFILL_BUSY=${PREFILL_BUSY:-2048}
DRAFT=-
if [ "$SPEC" = 1 ]; then
  DRAFT=${DRAFT_DIR:-$HOME/models/glimmer15/meta-NVFP4-assistant-29586ef}
  [ -n "${DRAFT_DIR:-}" ] || [ -f "$DRAFT/config.json" ] ||
    DRAFT=$(ls -d ~/.cache/huggingface/hub/models--meta-models--Muse-Glimmer-1.5-30B-NVFP4-assistant/snapshots/* 2>/dev/null | head -1)
  [ -f "$DRAFT/config.json" ] || { echo "glimmer: no drafter (meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant); plain decode"; DRAFT=-; }
fi
[ "${GL_NO_DRAFT:-0}" = 1 ] && DRAFT=-  # GL_NO_DRAFT=1: plain decode even with spec=1
NAME=${NAME:-muse-glimmer-1.5-30b}
if [ -z "${VISION:-}" ]; then
  VISION=0; grep -q '"model\.vision_tower\.' "$SNAP"/*.index.json 2>/dev/null && VISION=1
  [ $VISION = 1 ] && echo "run.sh: vision tower found: image input on (VISION=0 turns it off)"
fi
ROOT=$(cd .. && pwd); RUN=$ROOT/run; LOGS=$ROOT/logs; mkdir -p $RUN $LOGS; chmod 700 $RUN
FENC=$(pwd)/frontend_nc; [ -f $FENC/serve.py ] || FENC=$(cd ../../metal/frontend 2>/dev/null && pwd)
[ -f "$FENC/serve.py" ] && [ -f "$FENC/profiles/glimmer.py" ] || { echo "glimmer: shared front end not found (engine/frontend_nc or ../../metal/frontend)"; exit 1; }
nohup ./build/gl_inferd "$SNAP" $RUN/inferd.sock "$DRAFT" > $LOGS/inferd.log 2>&1 &
echo $! > $RUN/inferd.pid
for i in $(seq 1 400); do
  grep -q "listening on" $LOGS/inferd.log && break
  kill -0 "$(cat $RUN/inferd.pid)" 2>/dev/null || { echo "gl_inferd exited before listening (log: $LOGS/inferd.log)"; tail $LOGS/inferd.log; exit 1; }
  sleep 2
done
grep "listening on" $LOGS/inferd.log || { echo "gl_inferd failed"; tail $LOGS/inferd.log; exit 1; }
docker rm -f ${FE_NAME:-isfe} >/dev/null 2>&1
docker run -d --name ${FE_NAME:-isfe} --network host --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e PYTHONDONTWRITEBYTECODE=1 $([ "$VISION" = 1 ] && echo "--gpus all -e VISION=1") \
  $(for v in INFERD_IMAGE_MAX_COUNT INFERD_IMAGE_REQ_BYTES INFERD_IMAGE_REQ_PIXELS INFERD_MAX_PREPROCESS MALLOC_ARENA_MAX \
             INFERD_MAX_INFLIGHT_MB INFERD_IMAGE_DECODE INFERD_IMAGE_CACHE INFERD_IMAGE_DECODE_TIMEOUT INFERD_SAMPLING_DEFAULTS \
             INFERD_GLIMMER_EFFORT INFERD_EVENT_TIMEOUT INFERD_VISION_FEATURE_CACHE_MIB VISION_RETRY_S; do
       [ -n "${!v:-}" ] && echo "-e $v=${!v}"; done) \
  -v "$SNAP":/snap:ro -v $FENC:/fe:ro -v $RUN:/run_gl \
  --entrypoint python3 vllm/vllm-openai:v0.32.0 -I /fe/serve.py --model /snap --max-model-len $MAX_CTX \
  --socket /run_gl/inferd.sock --port $PORT --name $NAME > /dev/null
for i in $(seq 1 120); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 2; done
curl -s http://127.0.0.1:$PORT/v1/models; echo
echo "run.sh: gl_inferd $MAX_SEQS seqs x $MAX_CTX, KV_GB $KV_GB, $SNAPSHOTS snapshots, drafter $DRAFT, vision $VISION"
