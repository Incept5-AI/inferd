#!/bin/bash
# ds_meta_ensure.sh <DS_RELEASE dir> <DS_META file> <ROOT> [<pack dir>]: builds DeepSeek V4.1's Engram hashing tables once, if missing.
# The file is derived from the official release's tokenizer and config (tools/ds_meta.py), so it is generated on first
# start rather than shipped. Runs ds_meta.py in the front end's vLLM image (it has numpy and tokenizers). Sourced by
# run.sh (MODEL=ds) and run_ds1.sh.
rel=$1 out=$2 root=$3 pack=${4:-}
[ -s "$out" ] && return 0 2>/dev/null
# ds_meta.py reads config.json + tokenizer.json from one directory: the release's, or the EXL3 pack's (same tokenizer; a
# release download holding only config + the Engram shards has no tokenizer.json)
if [ ! -f "$rel/tokenizer.json" ] && [ -n "$pack" ] && [ -f "$pack/tokenizer.json" ]; then rel=$pack; fi
[ -f "$rel/tokenizer.json" ] && [ -f "$rel/config.json" ] || { echo "run.sh: no config.json + tokenizer.json in DS_RELEASE or the pack (SNAP); cannot build $out"; exit 1; }
echo "run.sh: $out missing: building DeepSeek's Engram tables from $rel (once, about a minute)"
hf=$HOME/.cache/huggingface
case "$rel" in
  $hf/*) mnt="-v $hf:/hf:ro"; crel=/hf/${rel#$hf/} ;;   # HF cache snapshot: its files are symlinks into blobs/
  *)     mnt="-v $rel:/rel:ro"; crel=/rel ;;
esac
case "$out" in
  $root/*) cout=/w/${out#$root/} ;;
  *) echo "run.sh: DS_META must be inside $root to be generated automatically (or build it by hand: tools/ds_meta.py)"; exit 1 ;;
esac
mkdir -p "$(dirname "$out")"
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp $mnt -v "$root:/w" --entrypoint python3 vllm/vllm-openai:v0.32.0 \
  /w/tools/ds_meta.py "$crel" "$cout" || { echo "run.sh: building $out failed"; exit 1; }
[ -s "$out" ] || { echo "run.sh: $out still missing after the build"; exit 1; }
echo "run.sh: built $out"
