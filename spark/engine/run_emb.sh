#!/bin/bash
# Embedding server: emb_inferd + the OpenAI front end (frontend/embed_serve.py).
#   [QUANT=bf16|q8|q4] [MAX_ROWS=32768] [MAX_LEN=32768] [EMB_WAIT_US=0] ./run_emb.sh <hf repo id> [port=8400] [name]
# MAX_ROWS = rows per engine pass = the longest input it can embed; the front end's limit is min(MAX_LEN, MAX_ROWS).
# Logs: logs/emb_inferd.log of this checkout. Stop: FE_NAME=<name> ./stop_emb.sh (default FE_NAME embfe).
cd "$(dirname "$0")"
R=$1; PORT=${2:-8400}; NAME=${3:-$(basename "$R" | tr 'A-Z' 'a-z')}
SNAP=$(ls -d ~/.cache/huggingface/hub/models--${R//\//--}/snapshots/* | head -1)
ROOT=$(cd .. && pwd); RUN=$ROOT/run; LOGS=$ROOT/logs; mkdir -p $RUN $LOGS; chmod 700 $RUN
MAX_ROWS=${MAX_ROWS:-32768}; MAX_LEN=$(( ${MAX_LEN:-32768} < MAX_ROWS ? ${MAX_LEN:-32768} : MAX_ROWS ))
MAX_ROWS=$MAX_ROWS MAX_LEN=$MAX_LEN EMB_WAIT_US=${EMB_WAIT_US:-0} \
  nohup ./build/emb_inferd "$SNAP" $RUN/emb.sock ${QUANT:-bf16} > $LOGS/emb_inferd.log 2>&1 &
echo $! > $RUN/emb_inferd.pid
for i in $(seq 1 120); do grep -q "listening on" $LOGS/emb_inferd.log && break; sleep 1; done
grep "listening on" $LOGS/emb_inferd.log || { echo "emb_inferd failed"; tail $LOGS/emb_inferd.log; exit 1; }
docker rm -f ${FE_NAME:-embfe} >/dev/null 2>&1
docker run -d --name ${FE_NAME:-embfe} --network host --user $(id -u):$(id -g) -e HOME=/tmp -e HF_HUB_OFFLINE=1 \
  -e MAX_LEN=$MAX_LEN -v $HOME/.cache/huggingface:/hf:ro -v $ROOT:/w \
  --entrypoint python3 vllm/vllm-openai:v0.32.0 /w/engine/frontend/embed_serve.py --model "/hf/${SNAP#$HOME/.cache/huggingface/}" \
  --socket /w/run/emb.sock --port $PORT --name $NAME > /dev/null
for i in $(seq 1 60); do curl -sf http://127.0.0.1:$PORT/v1/models >/dev/null && break; sleep 1; done
curl -s http://127.0.0.1:$PORT/v1/models; echo
