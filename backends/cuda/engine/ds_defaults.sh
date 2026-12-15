#!/bin/bash
# ds_defaults.sh: DeepSeek V4.1 Flash's default checkpoint pair, sourced by run.sh (MODEL=ds) and run_ds1.sh.
#   SNAP        the EXL3 pack (Hugging Face cache): the 1214 pack (Mia-AiLab ...-1214-EXL3-v3-2.9bpw, 0.7.7) when it is
#               there, else the 1017 pack (Mia-AiLab ...-1017-EXL3-EAQ-v1-2.9-bpw).
#   DS_RELEASE  the official release the pack was made from (its config, index and the Engram-table shards 47 and 48):
#               always the pack's own version. A pack's Engram tables are not in the pack, and every weight of 1214,
#               Engram tables included, differs from 1017, so a pack must never be paired with the other release.
#               A SNAP set by hand without DS_RELEASE takes 1017's release only when its path names 1017.
hf=$HOME/.cache/huggingface/hub
if [ -z "${SNAP:-}" ]; then
  for p in models--Mia-AiLab--DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw models--Mia-AiLab--DeepSeek-V4.1-Flash-1017-EXL3-EAQ-v1-2.9-bpw; do
    SNAP=$(ls -d $hf/$p/snapshots/* 2>/dev/null | head -1); [ -n "$SNAP" ] && break
  done
fi
if [ -z "${DS_RELEASE:-}" ]; then
  case "$SNAP" in *1017*) v=1017 ;; *) v=1214 ;; esac
  DS_RELEASE=$(ls -d $hf/models--deepseek-ai--DeepSeek-V4.1-Flash-$v/snapshots/* 2>/dev/null | head -1)
fi
[ -n "$SNAP" ] && [ -d "$SNAP" ] || { echo "run.sh: no DeepSeek V4.1 Flash EXL3 pack (set SNAP=, docs/SPARK.md)"; exit 1; }
[ -n "$DS_RELEASE" ] && [ -d "$DS_RELEASE" ] || { echo "run.sh: no release folder for $SNAP (set DS_RELEASE=, docs/SPARK.md)"; exit 1; }
export DS_RELEASE
echo "run.sh: DeepSeek V4.1 Flash: SNAP=$SNAP DS_RELEASE=$DS_RELEASE"
