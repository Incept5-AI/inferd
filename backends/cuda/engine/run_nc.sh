#!/bin/bash
# MODEL=nc ./run.sh [port=8300] [spec=1]: Mistral NemoChonk (mistralai/NemoChonk-Nano-95B-A7B-Preview, Mistral consolidated
# format) on a DGX Spark: build/nc_server + the shared front end (the Mac tree's serve.py, profiles/nemochonk.py,
# templates/nemochonk.jinja and vision_torch.py: one source for both platforms; engine/frontend_nc/ in a release, the
# repo's backends/metal/frontend/ in a checkout), in the same vLLM image, uid handling and run/log layout as every
# Spark model (stop: ./stop.sh). Lane nc-spark, 18 Dec 2026.
#   SNAP        the checkpoint folder (default ~/models/NemoChonk-Nano-95B-A7B-Preview, else the HF cache snapshot)
#   MAX_SEQS    concurrent requests (8); MAX_CTX tokens per request (32768; above 2,048 the DSA indexer is on)
#   PREFILL_ROWS prompt rows per step beside decoders (1024); spec=1: the checkpoint's MTP head, depth 1, when MAX_SEQS <= 4
#   VISION      1 (default when the checkpoint has a vision encoder) / 0; the tower runs in torch in the front end
# Presets: exact (the default; NC_MOE_MMA=1 is part of it). fast = exact for NemoChonk (18 Dec, both platforms);
# NC_KV8 / NC_IXQ are KV-capacity opt-ins, NC_W8 a decode-speed opt-in, all KL-stated in KNOBS.md.
cd "$(dirname "$0")"
PORT=${1:-8300}; SPEC=${2:-1}
if [ -z "${SNAP:-}" ]; then
  SNAP=$HOME/models/NemoChonk-Nano-95B-A7B-Preview
  [ -f "$SNAP/params.json" ] || SNAP=$(ls -d ~/.cache/huggingface/hub/models--mistralai--NemoChonk-Nano-95B-A7B-Preview/snapshots/* 2>/dev/null | head -1)
fi
[ -f "$SNAP/params.json" ] && [ -f "$SNAP/tekken.json" ] || { echo "nc: no NemoChonk checkpoint (params.json + tekken.json) at SNAP=$SNAP"; exit 1; }
# PREFILL_ROWS 1024 (pf082s, 22 Dec; was 512): a cold 32k prompt beside 6 decoders 24.1/23.8 -> 18.5/18.5 s, the decoders'
# p99 gap during it 421/406 -> 628/635 ms (1.5x; the 2x policy of Qwen4's BUSY 2048), +0.7 GiB (pfCE6); rows are
# byte-identical across step sizes. 2048 rows: 15.7 s but p99 2.5x.
MAX_SEQS=${MAX_SEQS:-8}; MAX_CTX=${MAX_CTX:-32768}; PREFILL_ROWS=${PREFILL_ROWS:-1024}
# NC_PF_IDLE=4096 + GEMM_SWZ_MIN=4096 (pf082s, 22 Dec; IDEAS #166): a round with nothing decoding prefills 4,096 rows (was 2,048)
# and bf16 GEMMs of >= 4,096 rows use CUTLASS's swizzled tile order. Rows compute the same in any step size and order: logits
# byte-identical (pfAW), served --ref MATCH (pfBA6). 32k real-text prefill 1,958/1,951 -> 2,138/2,137 tok/s (nc_check, pfAW);
# +3.9 GiB device memory (93.2 -> 97.1 of 123.2 GiB at 8 x 262,144). Steps must stay below 8,192 rows (moe grid.y = T x K).
export NC_PF_IDLE=${NC_PF_IDLE:-4096} GEMM_SWZ_MIN=${GEMM_SWZ_MIN:-4096}
MTP=0; [ "$SPEC" = 1 ] && [ "$MAX_SEQS" -le 4 ] && MTP=1
NAME=${NAME:-nemochonk-nano-95b-a7b}
ROOT=$(cd .. && pwd); RUN=$ROOT/run; LOGS=$ROOT/logs; mkdir -p $RUN $LOGS; chmod 700 $RUN
FENC=$(pwd)/frontend_nc; [ -f $FENC/serve.py ] || FENC=$(cd ../../metal/frontend 2>/dev/null && pwd)
[ -f "$FENC/serve.py" ] && [ -f "$FENC/profiles/nemochonk.py" ] || { echo "nc: shared front end not found (engine/frontend_nc or ../../metal/frontend)"; exit 1; }
HFV=$FENC/nc_hfview.py; [ -f $HFV ] || HFV=$(cd ../../metal/tools 2>/dev/null && pwd)/nc_hfview.py
if [ -z "${VISION:-}" ]; then
  VISION=0; grep -q '"vision_encoder\.' "$SNAP"/consolidated.safetensors.index.json 2>/dev/null && VISION=1
  [ $VISION = 1 ] && echo "run.sh: vision tower found: image input on (VISION=0 turns it off)"
fi
# the front end's tokenizer / template / config view of the checkpoint (tools/nc_hfview.py: transformers' tekken
# conversion, the v15 template), built once per checkpoint in the image; its shard links point at /snap (the mount below)
CACHE=${INFERD_CACHE:-$HOME/.cache/inferd}; VIEW=$CACHE/nc-hfview-$(basename "$SNAP"); mkdir -p $CACHE
if [ ! -f $VIEW/.built ]; then
  echo "nc: building the front end's view of the checkpoint in $VIEW (once)"
  rm -rf $VIEW; mkdir -p $VIEW
  docker run --rm --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HUB_OFFLINE=1 -v "$SNAP":/snap:ro -v $VIEW:/view \
    -v $HFV:/t/nc_hfview.py:ro -v $FENC/templates/nemochonk.jinja:/t/nemochonk.jinja:ro --entrypoint python3 vllm/vllm-openai:v0.32.0 \
    -I /t/nc_hfview.py /snap /view --template /t/nemochonk.jinja || { echo "nc: could not build the view"; exit 1; }
  touch $VIEW/.built
fi
# engine: nc_server <model_dir> <socket> <max_running> <max_ctx> <prefill_rows> <mtp_depth>; it drops the checkpoint's
# page cache after loading (posix_fadvise), so the front end's tower finds the memory
nohup ./build/nc_server "$SNAP" $RUN/inferd.sock $MAX_SEQS $MAX_CTX $PREFILL_ROWS $MTP > $LOGS/inferd.log 2>&1 &
echo $! > $RUN/inferd.pid
for i in $(seq 1 400); do
  grep -q "listening on" $LOGS/inferd.log && break
  kill -0 "$(cat $RUN/inferd.pid)" 2>/dev/null || { echo "nc_server exited before listening (log: $LOGS/inferd.log)"; tail $LOGS/inferd.log; exit 1; }
  sleep 2
done
grep "listening on" $LOGS/inferd.log || { echo "nc_server failed"; tail $LOGS/inferd.log; exit 1; }
docker rm -f ${FE_NAME:-isfe} >/dev/null 2>&1
# the same container and runtime path as the other Spark models: vLLM image, the caller's uid (serve.py refuses a socket
# owned by another user), HOME=/tmp, offline hub; the forwarded environment is the whitelist below
docker run -d --name ${FE_NAME:-isfe} --network host --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e PYTHONDONTWRITEBYTECODE=1 $([ "$VISION" = 1 ] && echo "--gpus all -e VISION=1") \
  $(for v in INFERD_IMAGE_MAX_COUNT INFERD_IMAGE_REQ_BYTES INFERD_IMAGE_REQ_PIXELS INFERD_MAX_PREPROCESS MALLOC_ARENA_MAX \
             INFERD_MAX_INFLIGHT_MB INFERD_IMAGE_DECODE INFERD_IMAGE_CACHE INFERD_IMAGE_DECODE_TIMEOUT INFERD_SAMPLING_DEFAULTS \
             INFERD_NC_THINK_OFF INFERD_EVENT_TIMEOUT INFERD_VISION_FEATURE_CACHE_MIB NC_VISION_BF16 NC_VISION_PATCH_BUDGET VISION_RETRY_S; do
       [ -n "${!v:-}" ] && echo "-e $v=${!v}"; done) \
  -v "$SNAP":/snap:ro -v $VIEW:/view:ro -v $FENC:/fe:ro -v $RUN:/run_nc \
  --entrypoint python3 vllm/vllm-openai:v0.32.0 -I /fe/serve.py --model /view --max-model-len $MAX_CTX \
  --socket /run_nc/inferd.sock --port $PORT --name $NAME > /dev/null
for i in $(seq 1 120); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 2; done
curl -s http://127.0.0.1:$PORT/v1/models; echo
echo "run.sh: nc_server $MAX_SEQS x $MAX_CTX, MTP depth $MTP, vision $VISION (the tower loads on the first image request)"
