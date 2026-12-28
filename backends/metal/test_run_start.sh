#!/bin/zsh
# run.sh's named start (`run.sh start --model ...`): option parsing, the RAM-based sizing (INFERD_RAM_GB), --dry-run, and
# where a named model is found (INFERD_MODELS, the Hugging Face cache, LM Studio: fake trees under HOME / HF_HUB_CACHE /
# LMSTUDIO_MODELS), install.sh's use of a copy it finds (a stub `hf` records any download), install.sh on a venv
# without pip (as uv makes them: a stub `uv` records its call; ensurepip otherwise), `run.sh clean` (the SSD tier), and
# a check that the positional form, stop and status behave exactly as in the run.sh before the named form
# (BASE, default 19805b9: main just before the named start, after status learnt the start's log dir; read with git show). It runs copies of run.sh against a fake build/inferd and a fake front end
# in a temporary directory: no model, no GPU, no network. Ports 18397 and 18398 must be free. Cleans up only what it
# started. Every case that could reach a real start names one of those ports: never the default 8300, where stop_all
# would find (and stop) a real server's front end by its command line.
#   ./test_run_start.sh
emulate -L zsh
setopt no_unset
cd "${0:A:h}" || exit 1
BASE=${BASE:-19805b9}
P1=18398 P2=18397
for p in $P1 $P2; do lsof -nP -t -iTCP:$p -sTCP:LISTEN >/dev/null && { print "port $p is in use"; exit 1; }; done
unset MODEL DRAFT PY SPILL_DIR SPILL_GIB MTP INFERD_RAM_GB INFERD_MACOS VISION INFERD_EQUIVALENT 2>/dev/null
unset HF_HUB_CACHE HF_HOME XDG_CACHE_HOME LMSTUDIO_MODELS 2>/dev/null  # the fake HOME below holds the default places
T=$(mktemp -d /tmp/inferd-st.XXXXXX) || exit 1
T=${T:A}  # /private/tmp: run.sh resolves its own directory
E=$T/new O=$T/old M=$T/models REC=$T/rec
export INFERD_MODELS=$M INFERD_VENV=$T/venv INFERD_RUN_DIR=$T/run INFERD_LOGS=$T/logs STOP_WAIT=1 REC
pass=0 fail=0 mine=()
check() {  # description, then a command that must succeed
  local what=$1; shift
  if "$@"; then pass=$((pass + 1)); print "ok   $what"; else fail=$((fail + 1)); print "FAIL $what"; print -r -- "     output: $out"; fi
}
has() { [[ $out == *"$1"* ]] }
line() { print -r -- ${${(M)${(f)out}:#$1*}#$1} }  # the rest of the dry-run line that starts with $1
alive() { kill -0 $1 2>/dev/null }
gone() { local i; for i in {1..40}; do alive $1 || return 0; sleep 0.1; done; return 1 }
cleanup() {
  local p
  for f in $T/run/*.pid(N); do p=$(<$f); [[ $p == <-> ]] && kill -KILL $p 2>/dev/null; done
  for p in $mine; do kill -KILL $p 2>/dev/null; done
  rm -rf -- $T
}
trap cleanup EXIT

# Two engine directories: this run.sh and the one at BASE, each with the same fake build
mkdir -p $E/build $E/tools $O/build $M/{Qwen3.8-27B-4bit,Qwen3.8-27B-8bit,Qwen3.8-27B-DFlash2,Qwen3.8-Flash-Next-oQ4e-mtp} \
  "$T/my ckpt" $T/mydraft $T/venv/bin $REC
cp run.sh install.sh requirements.txt $E/ && cp tools/models.zsh $E/tools/ || exit 1
git show "${BASE}:engine/run.sh" > $O/run.sh 2>/dev/null || { print "cannot read run.sh at $BASE (git show)"; exit 1; }
chmod +x $O/run.sh
export HOME=$T/home  # after git show: no real HF cache or LM Studio is ever seen
mkdir -p $HOME
F4="Qwen3_5ForConditionalGeneration 64 5120 4 64" F8="Qwen3_5ForConditionalGeneration 64 5120 8 64"
FD="DFlash2DraftModel 5 5120 - -" FN="Qwen4ExpForConditionalGeneration 48 2560 4 64"
FI="Inkling2LoopForConditionalGeneration 24 2304 ? ?" FID="DFlash2DraftModel 5 2304 - -"  # Inkling: quantization_config without bits / group
mkckpt() {  # dir "arch layers hidden bits group" [blobs dir: files become symlinks into it, as in the HF cache]
  local d=$1 f=(${=2}) b=${3:-} q= n
  mkdir -p $d
  [[ ${f[4]} != - ]] && q=', "quantization": {"group_size": '${f[5]}', "bits": '${f[4]}', "mode": "affine"}'
  [[ ${f[4]} == "?" ]] && q=', "quantization_config": {"quant_method": "modelopt"}'
  print -r -- '{"architectures": ["'${f[1]}'"], "text_config": {"num_hidden_layers": '${f[2]}', "hidden_size": '${f[3]}', "rope_scaling": null}'$q'}' > $d/config.json
  print -r -- '{"metadata": {}, "weight_map": {"a.weight": "model-00001-of-00002.safetensors", "b.weight": "model-00002-of-00002.safetensors", "c.weight": "model-00001-of-00002.safetensors"}}' > $d/model.safetensors.index.json
  print w > $d/model-00001-of-00002.safetensors; print w > $d/model-00002-of-00002.safetensors
  if [[ -n $b ]]; then  # move every file into blobs/ and link it back, relative, as huggingface_hub does
    mkdir -p $b
    for n in $d/*(.); do mv $n $b/${d:t}-${n:t}; ln -s ../../blobs/${d:t}-${n:t} $n; done
  fi
}
mkckpt $M/Qwen3.8-27B-4bit "$F4"; mkckpt $M/Qwen3.8-27B-8bit "$F8"; mkckpt $M/Qwen3.8-27B-DFlash2 "$FD"
mkckpt $M/Qwen3.8-Flash-Next-oQ4e-mtp "$FN"
for d in "$T/my ckpt" $T/mydraft; do print '{}' > "$d/config.json"; done
for d in $E $O; do
  print 'metallib' > $d/build/core.metallib
  # fake engine: records its arguments and environment, then listens on the socket and prints what run.sh waits for
  cat > $d/build/inferd <<'EOF'
#!/bin/zsh
print -r -- "argv $*" > $REC/inferd-${2:t}.txt
print -r -- "env DRAFT=${DRAFT-unset} MTP=${MTP-unset} SPILL_DIR=${SPILL_DIR-unset} SPILL_GIB=${SPILL_GIB-unset}" >> $REC/inferd-${2:t}.txt
[[ -n ${FAKE_OVER:-} ]] && print -r -- "inferd: WARNING: the allocation is 49.6 GiB over the GPU budget (224.0 GiB): expect stalls"
exec python3 -c 'import socket, sys, time
s = socket.socket(socket.AF_UNIX); s.bind(sys.argv[1]); s.listen(1); print("listening on", sys.argv[1], flush=True)
time.sleep(600)' "$2"
EOF
  chmod +x $d/build/inferd
done
# fake front-end python: passes run.sh's package check, records its arguments, serves /health on --port
cat > $T/venv/bin/python <<'EOF'
#!/bin/zsh
[[ $1 == -c ]] && exit 0
[[ ${2:-} == frontend/gguf_view.py ]] && exec python3 "$@"  # the GGUF view builder is stdlib only: run it for real
print -r -- "$*" > $REC/serve-${@[-1]}.txt
exec python3 -c 'import sys, http.server
port = int(sys.argv[sys.argv.index("--port") + 1])
class H(http.server.BaseHTTPRequestHandler):
    def do_GET(s): s.send_response(200); s.end_headers(); s.wfile.write(b"ok")
    def log_message(s, *a): pass
http.server.HTTPServer(("127.0.0.1", port), H).serve_forever()' "$@"
EOF
chmod +x $T/venv/bin/python
R=$E/run.sh SOCK1=$T/run/inferd-$P1.sock
# an Inkling checkpoint and a fake build/ink_server (the same listener as the fake inferd)
mkdir -p $M/Inkling-2-Mini
print -r -- '{"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text"}}' > $M/Inkling-2-Mini/config.json
for d in $E $O; do sed 's/inferd-\${2:t}/ink_server-${2:t}/' $d/build/inferd > $d/build/ink_server; chmod +x $d/build/ink_server; print metallib > $d/build/inkling.metallib; done
# the Studio-class model with its own server (29 Nov): a fake ds_server, its checkpoint, and Hy4-flash and
# GLM-5.3-Flash checkpoints (removed after v0.7.2: refused)
for sv in ds_server; do
  sed "s/inferd-\${2:t}/$sv-\${2:t}/" $E/build/inferd > $E/build/$sv; chmod +x $E/build/$sv
done
mkdir -p $E/frontend/templates && print '{{ messages }}' > $E/frontend/templates/deepseek-v4.1-flash.jinja
for mt in deepseek_v41:DSV41 glm5_next:G5F hy_v4_flash:HY4; do
  mkdir -p $M/${mt#*:}
  print -r -- '{"model_type": "'${mt%%:*}'", "text_config": {"model_type": "'${mt%%:*}'_text"}}' > $M/${mt#*:}/config.json
  print '{}' > $M/${mt#*:}/tokenizer_config.json
done

# --- the sizing from memory (docs/MACHINES.md), each tier and its edges
for ram want spill in 32 "16 512 0 8 32768" 64 47 "16 512 0 8 32768" 64 48 "16 1024 0 30 147456" 96 \
                      64 "16 1024 0 30 147456" 96 127 "16 1024 0 30 147456" 96 128 "16 1024 24 30 147456" 96 \
                      255 "16 1024 24 30 147456" 96 256 "64 2048 140 192 262144" off 512 "64 2048 140 192 262144" off; do
  out=$(INFERD_RAM_GB=$ram $R start --port $P1 --model 27b --dry-run 2>&1); rc=$?
  check "$ram GB: dry run exits 0" test $rc -eq 0
  check "$ram GB: engine gets $want" eval '[[ $(line "engine    ") == *" ./build/inferd $M/Qwen3.8-27B-4bit $SOCK1 $want" ]]'
  if [[ $spill == off ]]; then check "$ram GB: SSD tier off" eval '[[ $(line "SSD tier  ") == off && $(line "engine    ") != *SPILL_DIR* ]]'
  else check "$ram GB: SSD tier $spill GiB in a per-port directory" eval \
    '[[ $(line "engine    ") == *" SPILL_DIR=$HOME/Library/Caches/inferd/spill-$P1 SPILL_GIB=$spill "* ]]'
  fi
done
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model 27b --dry-run 2>&1)
check "27b resolves the drafter beside it" eval '[[ $(line "drafter   ") == $M/Qwen3.8-27B-DFlash2 && $(line "engine    ") == *" DRAFT=$M/Qwen3.8-27B-DFlash2 "* ]]'
check "PY defaults to the install.sh venv" eval '[[ $(line "front end ") == "$T/venv/bin/python -I frontend/serve.py --model $M/Qwen3.8-27B-4bit --socket $SOCK1 --host 127.0.0.1 --port $P1" ]]'
check "a clean dry run warns about nothing" eval '[[ $out != *warning* ]]'
check "dry run created no log or run directory" eval '[[ ! -e $T/logs && ! -e $T/run ]]'

# --- options override the sizing
out=$(INFERD_RAM_GB=256 $R start --model 27b --port $P2 --agents 4 --dry-run 2>&1)
check "--agents N alone sets snapshots to 2N (256 GB)" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 4 2048 140 8 262144" ]]'
out=$(INFERD_RAM_GB=256 $R start --model 27b --port $P2 --agents 4 --context 65536 --kv 3 --snapshots 6 --dry-run 2>&1)
check "--port/--agents/--context/--kv/--snapshots" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 4 2048 3 6 65536" && $(line "front end ") == *"--port $P2" ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 4 --dry-run 2>&1)
check "--agents N alone also sets snapshots to N (32 GB)" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 4 512 0 4 32768" ]] && has "agents 4, step tokens 512, KV auto, snapshots 4,"'
out=$(INFERD_RAM_GB=64 $R start --model 27b --port $P2 --agents 16 --dry-run 2>&1)
check "--agents N alone sets snapshots to 2N above 32 GB (64 GB)" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 16 1024 0 32 147456" ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 4 --snapshots 0 --dry-run 2>&1)
check "--snapshots wins over --agents (also 0)" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 4 512 0 0 32768" ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --snapshots 3 --dry-run 2>&1)
check "--snapshots alone keeps the class's agents" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 16 512 0 3 32768" ]]'
# 32 GB, 27B + drafter: --agents N runs at most 8 + 8 (m6 lane 28 Nov), with a note on how many decode at once
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 16 --dry-run 2>&1)
check "32 GB --agents 16 (exact, 16k): 8 + 8, note: ~4 at once, 8 wait" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 8 512 0 8 32768" ]] && has "about 4 decoding at once" && has "the other 8 wait their turn" && has "come back from the SSD tier"'
out=$(INFERD_PRESET=fast INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 16 --dry-run 2>&1)
check "32 GB --agents 16 fast: 8 + 8, ~8 at once" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 8 512 0 8 32768" ]] && has "about 8 decoding at once" && [[ $out != *"INFERD_PRESET=fast (8-bit KV)"* ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 8 --agent-context 8192 --dry-run 2>&1)
check "32 GB --agents 8 --agent-context 8192 (exact): 8 + 8, no note" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 8 512 0 8 32768" ]] && [[ $out != *"decoding at once"* ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 8 --agent-context 32768 --spill off --dry-run 2>&1)
check "32 GB 8 x 32k exact, SSD tier off: 8 + 8, ~2 at once, re-prefill warned" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 8 512 0 8 32768" ]] && has "about 2 decoding at once" && has "re-prefilled"'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 16 --snapshots 16 --dry-run 2>&1)
check "--snapshots keeps the caller's sizing (no cap)" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 16 512 0 16 32768" ]] && [[ $out != *"decoding at once"* ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 4 --dry-run 2>&1)
check "32 GB --agents 4 (16k): unchanged 4 + 4, no note" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 4 512 0 4 32768" ]] && [[ $out != *"decoding at once"* ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 16 --draft none --dry-run 2>&1)
check "no drafter: no cap (the model is for the 27B + DFlash2)" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 16 512 0 16 32768" ]]'
out=$(INFERD_RAM_GB=64 $R start --model 27b --port $P2 --agents 16 --dry-run 2>&1)
check "64 GB: no cap" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 16 1024 0 32 147456" ]]'
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P2 --agents 4 --agent-context x 2>&1); rc=$?
check "bad --agent-context" eval '(( rc != 0 )) && has "--agent-context must be an integer"'
out=$(INFERD_RAM_GB=256 $R start --model=27b --port=$P2 --kv=7.5 --dry-run 2>&1)
check "--opt=value forms" eval '[[ $(line "engine    ") == *" $T/run/inferd-$P2.sock 64 2048 7.5 192 262144" ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "--draft none: no speculation" eval '[[ $(line "drafter   ") == none && $(line "engine    ") == *" DRAFT='"''"' "* ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model 27b --draft $T/mydraft --dry-run 2>&1)
check "--draft DIR" eval '[[ $(line "engine    ") == *" DRAFT=$T/mydraft "* ]]'
out=$(INFERD_RAM_GB=32 DRAFT=$T/mydraft $R start --port $P1 --model 27b --dry-run 2>&1)
check "DRAFT from the environment is kept" eval '[[ $(line "engine    ") == *" DRAFT=$T/mydraft "* ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model 27b --spill off --dry-run 2>&1)
check "--spill off" eval '[[ $(line "SSD tier  ") == off ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model 27b --spill $T/sp --dry-run 2>&1)
check "--spill DIR keeps the tier's size" eval '[[ $(line "engine    ") == *" SPILL_DIR=$T/sp SPILL_GIB=64 "* ]]'
out=$(INFERD_RAM_GB=256 SPILL_DIR=$T/sp SPILL_GIB=12 $R start --port $P1 --model 27b --dry-run 2>&1)
check "SPILL_DIR/SPILL_GIB from the environment are kept" eval '[[ $(line "engine    ") == *" SPILL_DIR=$T/sp SPILL_GIB=12 "* ]]'
out=$(INFERD_RAM_GB=32 PY=/usr/bin/true $R start --port $P1 --model 27b --dry-run 2>&1)
check "PY from the environment wins over the venv" eval '[[ $(line "front end ") == "/usr/bin/true -I "* ]]'
out=$(INFERD_RAM_GB=32 INFERD_VENV=$T/none $R start --port $P1 --model 27b --dry-run 2>&1)
check "no venv: python3, as before" eval '[[ $(line "front end ") == "python3 -I "* ]]'

# --- other models
out=$(INFERD_RAM_GB=256 $R start --port $P1 --model 27b-8bit --dry-run 2>&1)
check "27b-8bit: its directory and the same drafter" eval '[[ $(line "engine    ") == *" DRAFT=$M/Qwen3.8-27B-DFlash2 "*" $M/Qwen3.8-27B-8bit "* ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P2 --model 27b-8bit 2>&1); rc=$?
check "27b-8bit refuses a 32 GB Mac" eval '(( rc != 0 )) && has "needs a Mac with at least 64 GB"'
out=$(INFERD_RAM_GB=256 $R start --port $P1 --model flash-next --dry-run 2>&1)
check "flash-next: MTP, no drafter, the Studio setting" eval '[[ $(line "engine    ") == *" DRAFT='"''"' MTP=1 ./build/inferd $M/Qwen3.8-Flash-Next-oQ4e-mtp $SOCK1 64 2048 64 128 65536" ]]'
out=$(INFERD_RAM_GB=256 $R start --port $P1 --model flash-next --draft none --dry-run 2>&1)
check "flash-next --draft none: MTP=0" eval '[[ $(line "engine    ") == *" MTP=0 "* ]]'
out=$(INFERD_RAM_GB=128 $R start --port $P2 --model flash-next 2>&1); rc=$?
check "flash-next refuses 128 GB" eval '(( rc != 0 )) && has "needs a Mac with at least 256 GB"'
out=$(INFERD_RAM_GB=128 $R start --port $P1 --model flash-next --dry-run 2>&1); rc=$?
check "... and the dry run warns instead" eval '(( rc == 0 )) && has "warning (dry run): flash-next needs"'
out=$(INFERD_RAM_GB=64 $R start --port $P1 --model "$T/my ckpt" --dry-run 2>&1)
check "a directory (with a space): no drafter, sized from memory" eval '[[ $(line "model     ") == "$T/my ckpt" && $(line "drafter   ") == none && $(line "engine    ") == *" 16 1024 0 30 147456" ]]'
out=$(cd $T && INFERD_RAM_GB=64 $R start --port $P1 --model "./my ckpt" --draft mydraft --spill sp --dry-run 2>&1)
check "relative paths are the caller's" eval '[[ $(line "model     ") == "$T/my ckpt" && $(line "engine    ") == *" DRAFT=$T/mydraft SPILL_DIR=$T/sp "* ]]'
out=$(INFERD_RAM_GB=64 MODEL=$T/mydraft $R start --port $P1 --dry-run 2>&1)
check "MODEL from the environment when --model is absent" eval '[[ $(line "model     ") == $T/mydraft ]]'

# NemoChonk (nc_server): agents x context sized from the allocation fit and the rows of a prompt step (NC_PF_IDLE)
mkdir -p $T/nemo; print '{"dim": 3072, "n_layers": 72, "hybrid_layer_pattern": "M-", "gdp": {}}' > $T/nemo/params.json
out=$(INFERD_RAM_GB=256 $R start --port $P1 --model $T/nemo --dry-run 2>&1)
check "NemoChonk on 256 GB: 64 agents x 65536" eval '[[ $(line "engine    ") == *" ./build/nc_server $T/nemo $SOCK1 64 65536 512 0" ]] && has "115.2 of 224.0 GiB estimated"'
out=$(INFERD_RAM_GB=128 $R start --port $P1 --model $T/nemo --dry-run 2>&1)
check "... on 128 GB 16, with fewer rows a step" eval '[[ $(line "engine    ") == *" 16 65536 512 0" ]] && has "73.9 of 96.0 GiB estimated"'
out=$(INFERD_RAM_GB=256 INFERD_METAL_GIB=112 $R start --port $P1 --model $T/nemo --dry-run 2>&1)
check "... 32 agents where 64 fit only without those rows" eval '[[ $(line "engine    ") == *" 32 65536 512 0" ]] && has "90.2 of 112 GiB estimated"'
out=$(INFERD_RAM_GB=256 INFERD_METAL_GIB=112 NC_PF_IDLE=512 $R start --port $P1 --model $T/nemo --dry-run 2>&1)
check "... and 64 with NC_PF_IDLE=512" eval '[[ $(line "engine    ") == *" 64 65536 512 0" ]] && has "110.4 of 112 GiB estimated"'

# --- errors (a start that cannot work stops before anything runs)
# (the error checks pin the memory: a small CI runner, 14 GB, would otherwise stop at "27b needs 32 GB" first)
out=$(INFERD_RAM_GB=64 $R start --port $P2 2>&1); rc=$?;                              check "start without a model" eval '(( rc != 0 )) && has "start needs --model"'
out=$(INFERD_RAM_GB=64 $R start --port $P2 --model 27b --bogus 2>&1); rc=$?;          check "unknown option" eval '(( rc != 0 )) && has "unknown option '"'--bogus'"'"'
out=$(INFERD_RAM_GB=64 $R start --port $P2 --model 2>&1); rc=$?;                      check "missing value" eval '(( rc != 0 )) && has "--model needs a value"'
out=$(INFERD_RAM_GB=64 $R start --port $P2 --model 70b 2>&1); rc=$?;                  check "unknown model name" eval '(( rc != 0 )) && has "unknown model '"'70b'"'"'
out=$(INFERD_RAM_GB=64 $R start --port $P2 --model 27b --agents x 2>&1); rc=$?;       check "bad --agents" eval '(( rc != 0 )) && has "max_running must be an integer"'
out=$(INFERD_RAM_GB=64 $R start --model 27b --port 0 2>&1); rc=$?;         check "bad --port" eval '(( rc != 0 )) && has "port must be an integer"'
out=$(INFERD_RAM_GB=x $R start --port $P2 --model 27b 2>&1); rc=$?;  check "bad INFERD_RAM_GB" eval '(( rc != 0 )) && has "INFERD_RAM_GB must be"'
out=$(INFERD_RAM_GB=64 INFERD_MODELS=$T/empty $R start --port $P2 --model 27b 2>&1); rc=$?
check "a missing checkpoint names install.sh" eval '(( rc != 0 )) && has "run ./install.sh --model 27b"'
print 'macos_target 26' > $E/build/BUILD-INFO
out=$(INFERD_RAM_GB=64 INFERD_MACOS=27 $R start --port $P2 --model 27b 2>&1); rc=$?
check "a release build for another macOS refuses to start" eval '(( rc != 0 )) && has "this build is for macOS 26 and this Mac runs macOS 27"'
print 'macos_target 27' > $E/build/BUILD-INFO
out=$(INFERD_MACOS=27 INFERD_RAM_GB=32 $R start --port $P1 --model 27b --dry-run 2>&1)
check "... and the matching one passes" eval '[[ $out != *warning* ]]'
print 'macos_target 27\nmacos_min 27.3' > $E/build/BUILD-INFO
out=$(INFERD_RAM_GB=64 INFERD_MACOS=27.2.1 $R start --port $P2 --model 27b 2>&1); rc=$?
check "a release build for a newer macOS 27 refuses to start" eval '(( rc != 0 )) && has "this build needs macOS 27.3 or newer and this Mac runs macOS 27.2.1"'
for v in 27.3 27.3.1 27.10; do
  out=$(INFERD_MACOS=$v INFERD_RAM_GB=32 $R start --port $P1 --model 27b --dry-run 2>&1); rc=$?
  check "... and macOS $v passes" eval '(( rc == 0 )) && [[ $out != *"or newer"* ]]'
done
rm -f $E/build/BUILD-INFO
check "no errors created a log or run directory" eval '[[ ! -e $T/logs && ! -e $T/run ]]'

# --- where a named model is found (tools/models.zsh): INFERD_MODELS, the Hugging Face cache, LM Studio
H=$T/hub L=$T/lms X=$T/empty
hfsnap() {  # repo rev facts: a snapshot of REPO in the fake cache H, files linked into blobs/
  local r=$H/models--${1//\//--}
  mkdir -p $r/snapshots $r/refs
  mkckpt $r/snapshots/$2 "$3" $r/blobs
}
HM=$H/models--mlx-community--Qwen3.8-27B-4bit
hfsnap mlx-community/Qwen3.8-27B-4bit aaa "$F4"; touch -t 202601010000 $HM/snapshots/aaa
hfsnap mlx-community/Qwen3.8-27B-4bit bbb "$F4"; touch -t 202602010000 $HM/snapshots/bbb
hfsnap mlx-community/Qwen3.8-27B-4bit ccc "$F4"  # the newest, but one shard's blob is empty
: > $HM/blobs/ccc-model-00002-of-00002.safetensors
print aaa > $HM/refs/main
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$H $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "HF cache: the exact repo, the snapshot refs/main points to" eval '[[ $(line "model     ") == $HM/snapshots/aaa ]] && has "(mlx-community/Qwen3.8-27B-4bit, in the Hugging Face cache (the snapshot refs/main points to))"'
check "... the engine and front end get the snapshot (links into blobs/ followed)" eval '[[ $(line "engine    ") == *" ./build/inferd $HM/snapshots/aaa "* && $(line "front end ") == *"--model $HM/snapshots/aaa "* ]]'
print ccc > $HM/refs/main
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$H $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "HF cache: refs/main incomplete (an empty shard) -> the newest complete snapshot" eval '[[ $(line "model     ") == $HM/snapshots/bbb ]] && has "(snapshot bbb)"'
check "... and says why it skipped refs/main's" eval 'has "note: skipped $HM/snapshots/ccc (mlx-community/Qwen3.8-27B-4bit): incomplete: model-00002-of-00002.safetensors is missing or empty"'
rm $HM/blobs/bbb-model-00001-of-00002.safetensors  # now a dangling link
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$H $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "HF cache: a dangling shard link is incomplete too -> the older complete one" eval '[[ $(line "model     ") == $HM/snapshots/aaa ]] && has "skipped $HM/snapshots/bbb"'
out=$(INFERD_RAM_GB=32 HF_HUB_CACHE=$H $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "precedence: INFERD_MODELS before the HF cache" eval '[[ $(line "model     ") == $M/Qwen3.8-27B-4bit ]] && has "(mlx-community/Qwen3.8-27B-4bit, in INFERD_MODELS)"'
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HOME=$T/hfhome $R start --port $P1 --model 27b --draft none --dry-run 2>&1); rc=$?
check "HF_HOME/hub replaces the default cache (empty here: not found)" eval '(( rc == 0 )) && has "warning (dry run): no complete copy of mlx-community/Qwen3.8-27B-4bit"'
mkdir -p $T/hfhome; ln -s $H $T/hfhome/hub
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HOME=$T/hfhome $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "... and found there" eval '[[ $(line "model     ") == $T/hfhome/hub/models--mlx-community--Qwen3.8-27B-4bit/snapshots/aaa ]]'

# LM Studio: LMSTUDIO_MODELS/<org>/<name> (default ~/.lmstudio/models), and the older ~/.cache/lm-studio/models
mkckpt $L/mlx-community/Qwen3.8-27B-8bit "$F8"
out=$(INFERD_RAM_GB=64 INFERD_MODELS=$X HF_HUB_CACHE=$X LMSTUDIO_MODELS=$L $R start --port $P1 --model 27b-8bit --draft none --dry-run 2>&1)
check "LM Studio: LMSTUDIO_MODELS/<org>/<name>" eval '[[ $(line "model     ") == $L/mlx-community/Qwen3.8-27B-8bit ]] && has "in LM Studio"'
mkckpt $HOME/.lmstudio/models/mlx-community/Qwen3.8-27B-8bit "$F8"
out=$(INFERD_RAM_GB=64 INFERD_MODELS=$X HF_HUB_CACHE=$X $R start --port $P1 --model 27b-8bit --draft none --dry-run 2>&1)
check "LM Studio: ~/.lmstudio/models by default" eval '[[ $(line "model     ") == $HOME/.lmstudio/models/mlx-community/Qwen3.8-27B-8bit ]]'
mkckpt $HOME/.cache/lm-studio/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp "$FN"
out=$(INFERD_RAM_GB=256 INFERD_MODELS=$X HF_HUB_CACHE=$X $R start --port $P1 --model flash-next --dry-run 2>&1)
check "LM Studio: the older ~/.cache/lm-studio/models layout" eval '[[ $(line "model     ") == $HOME/.cache/lm-studio/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp && $(line "engine    ") == *" MTP=1 "* ]]'

# the same-weights rule: exact repo ids first, then (by default) the listed equivalent builds when config.json matches;
# --exact takes only the exact repo ids
mkckpt $L/Qwen/Qwen3.8-27B-MLX-4bit "$F4"
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$X LMSTUDIO_MODELS=$L $R start --port $P2 --model 27b --draft none --exact 2>&1); rc=$?
check "--exact: an equivalent build is not used, but named" eval '(( rc != 0 )) && has "note: found Qwen/Qwen3.8-27B-MLX-4bit (an equivalent build of mlx-community/Qwen3.8-27B-4bit) is $L/Qwen/Qwen3.8-27B-MLX-4bit: --exact refuses it" && has "run ./install.sh --model 27b"'
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$X LMSTUDIO_MODELS=$L $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "default: the equivalent build, with a note" eval '[[ $(line "model     ") == $L/Qwen/Qwen3.8-27B-MLX-4bit ]] && has "note: an equivalent build of mlx-community/Qwen3.8-27B-4bit, not the exact repo our benchmarks use (--exact refuses it): Qwen3_5ForConditionalGeneration, 64 layers x 5120, 4-bit, group size 64"'
out=$(INFERD_RAM_GB=32 INFERD_EQUIVALENT=1 INFERD_MODELS=$X HF_HUB_CACHE=$H LMSTUDIO_MODELS=$L $R start --port $P1 --model 27b --draft none --dry-run 2>&1)
check "INFERD_EQUIVALENT=1 still prefers the exact repo" eval '[[ $(line "model     ") == $HM/snapshots/aaa ]]'
rm -rf $L/Qwen/Qwen3.8-27B-MLX-4bit; mkckpt $L/lmstudio-community/Qwen3.8-27B-MLX-4bit "$F8"  # mislabelled: 8-bit
mkckpt $T/lms8/mlx-community/Qwen3.8-27B-4bit "$F8"
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$X LMSTUDIO_MODELS=$L $R start --port $P2 --model 27b --draft none --equivalent 2>&1); rc=$?
check "an 8-bit build is refused for 27b" eval '(( rc != 0 )) && has "skipped $L/lmstudio-community/Qwen3.8-27B-MLX-4bit (lmstudio-community/Qwen3.8-27B-MLX-4bit): config.json says Qwen3_5ForConditionalGeneration, 64 layers x 5120, 8-bit, group size 64, not Qwen3_5ForConditionalGeneration, 64 layers x 5120, 4-bit, group size 64" && has "no complete copy of mlx-community/Qwen3.8-27B-4bit"'
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$X LMSTUDIO_MODELS=$T/lms8 $R start --port $P2 --model 27b --draft none 2>&1); rc=$?
check "... even under the exact repo id" eval '(( rc != 0 )) && has "skipped $T/lms8/mlx-community/Qwen3.8-27B-4bit (mlx-community/Qwen3.8-27B-4bit): config.json says Qwen3_5ForConditionalGeneration, 64 layers x 5120, 8-bit"'

# the drafter: in the default HF cache (~/.cache/huggingface/hub), and its byte-identical z-lab twin
D=$HOME/.cache/huggingface/hub/models--incoai--Qwen3.8-27B-DFlash2
mkdir -p $D/refs; mkckpt $D/snapshots/d1 "$FD" $D/blobs; print d1 > $D/refs/main
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$H $R start --port $P1 --model 27b --dry-run 2>&1)
check "HF_HUB_CACHE replaces the default cache" eval '[[ $(line "drafter   ") != $D/snapshots/d1 ]]'
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X $R start --port $P1 --model 27b --dry-run 2>&1)
check "the drafter in the default HF cache: found, and the engine gets it" eval '[[ $(line "drafter   ") == $D/snapshots/d1 && $(line "engine    ") == *" DRAFT=$D/snapshots/d1 "* ]] && has "(incoai/Qwen3.8-27B-DFlash2, in the Hugging Face cache (the snapshot refs/main points to))"'
rm -rf $D; Z=$H/models--z-lab--Qwen3.8-27B-DFlash2; mkdir -p $Z/refs; mkckpt $Z/snapshots/z1 "$FD" $Z/blobs; print z1 > $Z/refs/main
out=$(INFERD_RAM_GB=32 HF_HUB_CACHE=$H INFERD_MODELS=$X $R start --port $P1 --model 27b --equivalent --dry-run 2>&1)
check "--equivalent (the default): the z-lab drafter" eval '[[ $(line "drafter   ") == $Z/snapshots/z1 ]] && has "z-lab/Qwen3.8-27B-DFlash2, in the Hugging Face cache"'
out=$(INFERD_RAM_GB=32 INFERD_MODELS=$X HF_HUB_CACHE=$H $R start --port $P2 --model 27b --exact 2>&1); rc=$?
check "... and with --exact, refused with the hint" eval '(( rc != 0 )) && has "found z-lab/Qwen3.8-27B-DFlash2" && has "no complete copy of the drafter incoai/Qwen3.8-27B-DFlash2"'
out=$(INFERD_MODELS=$X HF_HUB_CACHE=$H LMSTUDIO_MODELS=$L $R models --equivalent 2>&1); rc=$?
check "run.sh models lists each name with its path" eval '(( rc == 0 )) && has "27b: $HM/snapshots/aaa" && has "27b drafter: $Z/snapshots/z1" && has "flash-next: $HOME/.cache/lm-studio/models/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp"'
check "no model search created a log or run directory" eval '[[ ! -e $T/logs && ! -e $T/run ]]'

# --- install.sh: uses a copy it finds, downloads (a stub hf on PATH) only what it does not find
mkdir -p $T/bin $T/ivenv/bin
print -r -- '#!/bin/zsh
[[ $* == *version_info* ]] && { print 3.12; exit 0 }
exit 0' > $T/ivenv/bin/python
shasum -a 256 < $E/requirements.txt | cut -d' ' -f1 > $T/ivenv/.inferd-requirements.sha256
typeset -f mkckpt > $T/mkckpt.zsh
print -r -- '#!/bin/zsh
print -r -- "$*" >> '$REC'/hf-calls.txt
source '$T'/mkckpt.zsh
case $2 in *Inkling-2-Mini-DFlash2) f="'$FID'" ;; *Inkling-2-Mini) f="'$FI'" ;; *DFlash2) f="'$FD'" ;; *8bit) f="'$F8'" ;; *) f="'$F4'" ;; esac
mkckpt ${@[-1]} "$f"' > $T/bin/hf
chmod +x $T/ivenv/bin/python $T/bin/hf
I=$E/install.sh
inst() { env PATH=$T/bin:$PATH INFERD_VENV=$T/ivenv INFERD_RAM_GB=64 INFERD_MODELS=$1 HF_HUB_CACHE=$H LMSTUDIO_MODELS=$L "${@:2}" }
rm -f $REC/hf-calls.txt
out=$(inst $X $I --model 27b 2>&1); rc=$?
check "install.sh: both found, no download" eval '(( rc == 0 )) && [[ ! -e $REC/hf-calls.txt ]] && has "mlx-community/Qwen3.8-27B-4bit is already on this Mac: $HM/snapshots/aaa" && has "incoai/Qwen3.8-27B-DFlash2 is already on this Mac: $Z/snapshots/z1"'
check "... and its start line needs no flag" eval 'has "./run.sh start --model 27b" && ! has "./run.sh start --model 27b --exact"'
out=$(inst $T/dl $I --model 27b --exact 2>&1); rc=$?
check "install.sh --exact: only the missing drafter is downloaded, into the models directory" eval '(( rc == 0 )) && [[ $(<$REC/hf-calls.txt) == "download incoai/Qwen3.8-27B-DFlash2 --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 --local-dir $T/dl/Qwen3.8-27B-DFlash2" ]] && has "found z-lab/Qwen3.8-27B-DFlash2"'
rm -f $REC/hf-calls.txt
out=$(inst $T/dl $I --model 27b --exact 2>&1); rc=$?
check "install.sh again: nothing to download" eval '(( rc == 0 )) && [[ ! -e $REC/hf-calls.txt ]] && has "is already on this Mac: $T/dl/Qwen3.8-27B-DFlash2 (incoai/Qwen3.8-27B-DFlash2, in INFERD_MODELS)"'
out=$(inst $T/dl $I --model 27b --download 2>&1); rc=$?
want="download mlx-community/Qwen3.8-27B-4bit --revision b935172e4bb5dcd0543774a34748fb92422e3027 --local-dir $T/dl/Qwen3.8-27B-4bit
download incoai/Qwen3.8-27B-DFlash2 --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 --local-dir $T/dl/Qwen3.8-27B-DFlash2"
check "install.sh --download: fetches both into the models directory" eval '(( rc == 0 )) && [[ $(<$REC/hf-calls.txt) == $want ]]'
rm -f $REC/hf-calls.txt
out=$(inst $T/dl INFERD_UNPINNED=1 $I --model 27b --download 2>&1); rc=$?
want="download mlx-community/Qwen3.8-27B-4bit --local-dir $T/dl/Qwen3.8-27B-4bit
download incoai/Qwen3.8-27B-DFlash2 --local-dir $T/dl/Qwen3.8-27B-DFlash2"
check "install.sh INFERD_UNPINNED=1: downloads the current main (no --revision)" eval '(( rc == 0 )) && [[ $(<$REC/hf-calls.txt) == $want ]] && has "at its current main (unpinned)"'
rm -f $REC/hf-calls.txt
out=$(inst $T/dl $I --model inkling 2>&1); rc=$?
want="download thinkingmachines/Inkling-2-Mini --revision c9d028302cd0f035fdf8e7e91f089a4ce94d2195 --local-dir $T/dl/Inkling-2-Mini
download incoai/Inkling-2-Mini-DFlash2 --revision 4f9088ea66c21f2b99ed657d1941c306b03e84d2 --local-dir $T/dl/Inkling-2-Mini-DFlash2"
check "install.sh --model inkling: the checkpoint and its DFlash2 draft, each at its pinned revision" eval '(( rc == 0 )) && [[ $(<$REC/hf-calls.txt) == $want ]] && has "./run.sh start --model inkling"'
rm -rf $T/dl/Inkling-2-Mini $T/dl/Inkling-2-Mini-DFlash2
out=$(inst $T/dl $I --list 2>&1); rc=$?
check "install.sh --list" eval '(( rc == 0 )) && has "27b: $T/dl/Qwen3.8-27B-4bit" && has "27b drafter: $T/dl/Qwen3.8-27B-DFlash2" && has "27b-8bit: $L/mlx-community/Qwen3.8-27B-8bit"'
out=$(inst $T/dl $I --list --model 27b 2>&1); rc=$?
check "install.sh --list with --model is refused" eval '(( rc != 0 )) && has "drop --model"'

# --- install.sh on a venv without pip (as uv makes them): uv pip when uv is on PATH, else ensurepip, else a clear error
mkdir -p $T/uvenv/bin $T/uvbin $T/nouv
print -r -- '#!/bin/zsh
print -r -- "$*" >> '$REC'/uvpy-calls.txt
[[ $* == *version_info* ]] && { print 3.12; exit 0 }
[[ $* == *"import pip"* ]] && { [[ -e '$T'/uvenv/pip-ok ]] && exit 0 || exit 1 }
[[ $* == "-m ensurepip"* ]] && { [[ -e '$T'/uvenv/ensurepip-ok ]] && : > '$T'/uvenv/pip-ok && exit 0 || exit 1 }
exit 0' > $T/uvenv/bin/python
print -r -- '#!/bin/zsh
print -r -- "$*" >> '$REC'/uv-calls.txt' > $T/uvbin/uv
chmod +x $T/uvenv/bin/python $T/uvbin/uv
for c in zsh sed shasum cut uname sw_vers mkdir; do ln -sf ${commands[$c]} $T/nouv/$c; done  # a PATH with no uv
uvinst() { env PATH=$1 INFERD_VENV=$T/uvenv INFERD_RAM_GB=64 INFERD_MODELS=$X $I }
rm -f $REC/uv-calls.txt $REC/uvpy-calls.txt
out=$(uvinst $T/uvbin:$T/nouv 2>&1); rc=$?
check "install.sh, venv without pip, uv on PATH: uv pip install into the venv" eval '(( rc == 0 )) && [[ $(<$REC/uv-calls.txt) == "pip install --python $T/uvenv/bin/python -q -r requirements.txt" ]] && has "installing with uv pip"'
check "... and no pip or ensurepip was run" eval '[[ $(<$REC/uvpy-calls.txt) != *"-m pip"* && $(<$REC/uvpy-calls.txt) != *ensurepip* ]]'
rm -f $REC/uv-calls.txt
out=$(uvinst $T/uvbin:$T/nouv 2>&1); rc=$?
check "... run again: requirements unchanged, nothing installed" eval '(( rc == 0 )) && [[ ! -e $REC/uv-calls.txt ]] && has "packages are installed (requirements.txt unchanged)"'
rm -f $T/uvenv/.inferd-requirements.sha256 $REC/uvpy-calls.txt
out=$(uvinst $T/nouv 2>&1); rc=$?
check "no pip, no uv, ensurepip fails: a clear error" eval '(( rc != 0 )) && has "has no pip and ensurepip failed: install uv"'
touch $T/uvenv/ensurepip-ok; rm -f $REC/uvpy-calls.txt
out=$(uvinst $T/nouv 2>&1); rc=$?
check "no pip, no uv: ensurepip, then pip install" eval '(( rc == 0 )) && [[ $(<$REC/uvpy-calls.txt) == *"-m ensurepip --upgrade"*"-m pip install --disable-pip-version-check -q -r requirements.txt"* ]] && [[ ! -e $REC/uv-calls.txt ]]'

# --- a real start through the fakes: the named start runs what its dry run printed
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P1 --dry-run 2>&1); dry=$(line "engine    ")
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P1 --spill off 2>&1); rc=$?
check "named start comes up" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1"'
check "named start reports its sizing" eval 'has "sized for a 32 GB Mac: agents 16, KV auto, snapshots 8, max context 32768"'
rec=$(<$REC/inferd-inferd-$P1.sock.txt 2>/dev/null)
check "engine got the dry run's arguments" eval '[[ ${${(f)rec}[1]} == "argv $M/Qwen3.8-27B-4bit $SOCK1 16 512 0 8 32768" && $dry == *" ./build/inferd $M/Qwen3.8-27B-4bit $SOCK1 16 512 0 8 32768" ]]'
check "engine got the drafter and no SSD tier" eval '[[ ${${(f)rec}[2]} == "env DRAFT=$M/Qwen3.8-27B-DFlash2 MTP=unset SPILL_DIR= SPILL_GIB=unset" ]]'
check "front end got the model, socket and port" eval '[[ $(<$REC/serve-$P1.txt) == "-I frontend/serve.py --model $M/Qwen3.8-27B-4bit --socket $SOCK1 --host 127.0.0.1 --port $P1" ]]'
out=$($R status $P1 2>&1); rc=$?;  check "status after a named start exits 0" test $rc -eq 0
fe=$(<$T/run/serve-$P1.pid) eng=$(<$T/run/inferd-$P1.pid)
out=$($R stop $P1 2>&1); rc=$?
check "stop after a named start" eval '(( rc == 0 )) && has "stopped 2 process"'
check "both processes gone" eval 'gone $fe && gone $eng'

# --- run.sh clean: removes only the port's SSD tier (the tier's own files), never while a server runs on the port
mktier() { mkdir -p $1/inferd-spill && print 'inferd SSD tier' > $1/inferd-spill/.inferd-owner && print b > $1/inferd-spill/b0123 && : > $1/inferd-spill.lock }
SP=$T/sp1; mktier $SP; print keep > $SP/keep.txt
out=$(INFERD_RAM_GB=32 $R start --model 27b --port $P1 --spill $SP 2>&1); rc=$?
check "start with --spill DIR comes up" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1"'
out=$($R clean $P1 2>&1); rc=$?
check "clean refuses while the server runs, and removes nothing" eval '(( rc != 0 )) && has "run.sh stop $P1 first" && [[ -f $SP/inferd-spill/b0123 && -e $SP/inferd-spill.lock ]]'
out=$($R stop $P1 2>&1)
out=$($R clean $P1 2>&1); rc=$?
check "clean after stop removes the recorded SPILL_DIR's tier and lock" eval '(( rc == 0 )) && has "removed the SSD tier for port $P1: $SP/inferd-spill" && [[ ! -e $SP/inferd-spill && ! -e $SP/inferd-spill.lock ]]'
check "... and nothing else in that directory" eval '[[ -d $SP && $(<$SP/keep.txt) == keep ]]'
out=$($R clean $P1 2>&1); rc=$?
check "clean again: nothing to clean, exit 0" eval '(( rc == 0 )) && has "nothing to clean"'
C=$HOME/Library/Caches/inferd; mktier $C/spill-$P2; mktier $C/spill-$P1; print keep > $C/other.txt
out=$($R clean $P2 2>&1); rc=$?
check "clean with no start recorded: the default per-port directory, removed" eval '(( rc == 0 )) && [[ ! -e $C/spill-$P2 ]]'
check "... other ports' tiers and other files untouched" eval '[[ -f $C/spill-$P1/inferd-spill/b0123 && -f $C/other.txt ]]'
rm $C/spill-$P1/inferd-spill/.inferd-owner
out=$($R clean $P1 2>&1); rc=$?
check "clean leaves a directory without .inferd-owner alone" eval '(( rc != 0 )) && has "not an inferd SSD tier" && [[ -f $C/spill-$P1/inferd-spill/b0123 ]]'
out=$($R clean abc 2>&1); rc=$?;   check "clean rejects a bad port" eval '(( rc != 0 )) && has "port must be an integer"'
out=$($R --help 2>&1);             check "--help mentions clean" eval 'has "run.sh clean [port=8300]"'

# --- the positional form, stop and status: the same as run.sh at BASE
cmp_run() {  # description, env assignments..., --, args...: both run.shs, same exit code and output
  local what=$1; shift
  local envs=() a o n ro rn
  while [[ $1 != -- ]]; do envs+=($1); shift; done; shift
  o=$(env $envs $O/run.sh "$@" 2>&1); ro=$?
  n=$(env $envs $E/run.sh "$@" 2>&1); rn=$?
  out="old($ro): $o | new($rn): $n"
  check "unchanged: $what" eval '(( ro == rn )) && [[ $o == $n ]]'
}
cmp_run "stop with nothing running" -- stop $P1
cmp_run "status with nothing running" -- status $P1
cmp_run "stop rejects a bad port" -- stop abc
cmp_run "stop rejects extra arguments" -- stop 1 2
cmp_run "status rejects extra arguments" -- status 1 2
cmp_run "start rejects port 0" -- 0
cmp_run "start rejects max_running abc" -- $P1 abc
cmp_run "start rejects kv_gib x" -- $P1 16 1024 x
cmp_run "start rejects max_ctx 1" -- $P1 16 1024 0 8 1
cmp_run "start requires MODEL" MODEL= -- $P1
cmp_run "start rejects a model without config.json" MODEL=$T/run -- $P1
cmp_run "start rejects a bad DRAFT" MODEL=$M/Qwen3.8-27B-4bit DRAFT=$T -- $P1 16 1024 0 8 32768
cmp_run "PY without the packages" MODEL=$M/Qwen3.8-27B-4bit PY=/usr/bin/false -- $P1
for d in old new; do
  [[ $d == old ]] && r=$O/run.sh || r=$E/run.sh
  out=$(MODEL=$M/Qwen3.8-27B-4bit DRAFT=$M/Qwen3.8-27B-DFlash2 PY=$T/venv/bin/python $r $P1 16 1024 0 8 32768 2>&1); rc=$?
  check "$d positional start comes up" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1"'
  cp $REC/inferd-inferd-$P1.sock.txt $REC/pos-$d-inferd.txt; cp $REC/serve-$P1.txt $REC/pos-$d-serve.txt
  st=$($r status $P1 2>&1); print -r -- "${st//<->/N}" > $REC/pos-$d-status.txt  # pids differ
  out=$($r stop $P1 2>&1); rc=$?
  print -r -- "$rc $out" > $REC/pos-$d-stop.txt
done
check "unchanged: positional start's engine arguments and environment" cmp -s $REC/pos-old-inferd.txt $REC/pos-new-inferd.txt
check "unchanged: positional start's front-end arguments" cmp -s $REC/pos-old-serve.txt $REC/pos-new-serve.txt
check "unchanged: status while running (pids masked)" cmp -s $REC/pos-old-status.txt $REC/pos-new-status.txt
check "unchanged: stop while running" cmp -s $REC/pos-old-stop.txt $REC/pos-new-stop.txt
out=$(<$REC/pos-new-inferd.txt)
check "positional start passes the six numbers through" eval 'has "argv $M/Qwen3.8-27B-4bit $SOCK1 16 1024 0 8 32768"'

# --- the start wait never accepts the previous start's log (a Mac mini M6 32 GB, 25 Nov 08:23: "inferd did not start in 360 s"
# ~1 s after the start, empty engine log). Before the fix the engine log was truncated by the forked child, so the wait
# could read the previous start's "listening on", stop waiting, and fail on the truncated log. The race needs the child
# to be scheduled late, so it cannot be forced from here: the construct alone (fork + `> log &`, then grep) lost it in 22
# of 400 tries under CPU load and 0 of 400 idle, and the whole old run.sh passed 180 stressed starts of this case on
# another Mac mini M6 (its window is narrower). So this case exercises the condition (a stale log before every start, the CPU busy,
# RACE_N starts, default 30, 0 skips) and guards the contract; it is not a deterministic reproduction.
# RACE_SH=<run.sh> runs it against another copy.
RACE_N=${RACE_N:-30} RS=${RACE_SH:-$R}
if (( RACE_N > 0 )); then
  [[ $RS != $R ]] && { mkdir -p $T/race/tools; cp $RS $T/race/run.sh; chmod +x $T/race/run.sh; cp -R $E/build $T/race/; cp $E/tools/models.zsh $T/race/tools/; RS=$T/race/run.sh; }
  burn=(); for k in {1..$(( $(sysctl -n hw.ncpu) * 2 ))}; do yes > /dev/null & burn+=$!; mine+=$!; done
  bad=0 first=
  for k in {1..$RACE_N}; do
    mkdir -p $T/logs; print -r -- "inferd: listening on $SOCK1 (a previous start)" > $T/logs/inferd-$P1.log
    out=$(INFERD_RAM_GB=32 $RS start --model 27b --port $P1 --spill off 2>&1); rc=$?
    if (( rc != 0 )) || ! has "up on 127.0.0.1:$P1"; then bad=$((bad + 1)); [[ -z $first ]] && first=$out; fi
    $RS stop $P1 >/dev/null 2>&1
  done
  for p in $burn; do kill $p 2>/dev/null; done
  out=$first
  check "a stale 'listening on' never ends the start wait ($RACE_N starts under CPU load: $bad failed)" test $bad -eq 0
fi

# --- Inkling (28 Nov): ink_server, and the prefill rows that fit Metal's budget (fit of the capacity lane's probes)
IK=$M/Inkling-2-Mini
ink() {  # ram agents ctx [env...] -> out (a dry run)
  local ram=$1 n=$2 c=$3; shift 3
  out=$(env INFERD_RAM_GB=$ram "$@" $R start --port $P1 --model $IK --agents $n --context $c --dry-run 2>&1)
}
for ram n c want in 32 4 21504 512   32 6 21504 256   32 2 75776 128   32 4 39936 128   32 2 21504 1024 \
                    64 24 21504 1024  64 32 21504 512  64 12 75776 128; do
  ink $ram $n $c
  check "Inkling $ram GB, $n x $c: prefill rows $want" eval '[[ $(line "engine    ") == *" ./build/ink_server $IK $SOCK1 $n $c $n $want" ]]'
  check "Inkling $ram GB, $n x $c: the choice is printed, no warning" eval '[[ $(line "sizing    ") == *"prefill rows $want (estimated "* && $out != *warning* ]]'
done
ink 32 4 39936 INFERD_PRESET=fast
check "Inkling fast holds one session fewer: 4 x 39936 does not fit 25.0 GiB (warning, 128 rows)" eval 'has "does not fit the 25.0 GiB Metal budget" && [[ $(line "engine    ") == *" 4 39936 4 128" ]]'
ink 32 8 75776
check "Inkling nothing fits: warned, starts at 128 rows" eval 'has "warning: Inkling 8 x 75776 does not fit" && [[ $(line "engine    ") == *" 8 75776 8 128" ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model $IK --dry-run 2>&1)
check "Inkling 32 GB defaults: 4 x 21504 at 512 rows, SSD tier off" eval '[[ $(line "engine    ") == *" 4 21504 4 512" && $(line "SSD tier  ") == off ]]'
ink 32 4 21504 INFERD_METAL_GIB=30
check "INFERD_METAL_GIB overrides the budget (30 GiB: 1024 rows)" eval '[[ $(line "engine    ") == *" 4 21504 4 1024" ]]'
ink 32 4 21504 INK_PF_ROWS=256
check "INK_PF_ROWS sets the rows" eval '[[ $(line "engine    ") == *" 4 21504 4 256" ]]'
out=$(INFERD_RAM_GB=32 $R start --port $P1 --model $IK --agents 2 --context 21504 --spill off 2>&1); rc=$?
check "Inkling real start (fake engine): up, ink_server gets its six arguments" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && [[ $(<$REC/ink_server-inferd-$P1.sock.txt) == "argv $IK $SOCK1 2 21504 2 1024"* ]]'
out=$($R stop $P1 2>&1)
check "Inkling stop stops both processes" eval 'has "stopped 2 process(es)"'

# --- the front end's Python (0.5.2): a missing venv is named, with the two ways out
out=$(env -u PY INFERD_VENV=$T/no-venv PATH=/usr/bin:/bin INFERD_RAM_GB=32 $R start --port $P1 --model $IK --dry-run 2>&1)
check "no front-end venv: the message names the venv path, install.sh and PY / INFERD_VENV" eval 'has "no front-end venv at $T/no-venv (INFERD_VENV)" && has "Run ./install.sh to create the venv at $T/no-venv" && has "point PY (or INFERD_VENV)"'

# --- Inkling's drafter (0.5.2): Inco AI's DFlash2 draft when found, else the checkpoint's DSpark head, else none
IDF=$M/Inkling-2-Mini-DFlash2 IDS=$M/Inkling-ds
mkdir -p $IDS && cp $IK/config.json $IDS/ && print mtp > $IDS/mtp.safetensors
inkd() { out=$(env INFERD_RAM_GB=32 "$@" 2>&1) }
inkd $R start --port $P1 --model $IK --dry-run
check "Inkling, no DFlash2 draft and no mtp.safetensors: no drafter" eval '[[ $(line "drafter   ") == "none ("* && $(line "engine    ") == *"INK_DFLASH='"''"' INK_DSPARK=0 ./build/ink_server $IK "* ]]'
inkd $R start --port $P1 --model $IDS --dry-run
check "Inkling, no DFlash2 draft: falls back to DSpark and says how to get the draft" eval '[[ $(line "drafter   ") == "DSpark, the checkpoint'"'"'s own head (incoai/Inkling-2-Mini-DFlash2 not found: ./install.sh --model inkling"* && $(line "engine    ") == *"INK_DSPARK=1 ./build/ink_server $IDS "* ]]'
mkdir -p $IDF && print -r -- '{"architectures": ["DFlash2DraftModel"], "num_hidden_layers": 5, "hidden_size": 2304}' > $IDF/config.json && print weights > $IDF/model.safetensors
inkd $R start --port $P1 --model $IDS --dry-run
check "Inkling, the DFlash2 draft in INFERD_MODELS: used by default (8-bit linears), DSpark off" eval '[[ $(line "drafter   ") == "DFlash2 $IDF ("*"8-bit linears)" && $(line "engine    ") == *"INK_DFLASH=$IDF INK_DSPARK=0 ./build/ink_server $IDS "* ]]'
inkest() { local l; l=$(line "sizing    "); l=${l##*\(estimated }; print -r -- ${l%% *} }
est_df=$(inkest)
inkd $R start --port $P1 --model $IDS --draft none --dry-run
est_none=$(inkest)
check "Inkling with the DFlash2 draft: its memory is in the estimate ($est_df vs $est_none without a drafter)" eval '(( est_df > est_none ))'
inkd $R start --port $P1 --model $IDS --draft none --dry-run
check "Inkling --draft none: no drafter" eval '[[ $(line "drafter   ") == "none (--draft none)" && $(line "engine    ") == *"INK_DFLASH='"''"' INK_DSPARK=0 "* ]]'
inkd INK_DSPARK=1 $R start --port $P1 --model $IDS --dry-run
check "Inkling INK_DSPARK=1 from the environment: DSpark even with the draft present" eval '[[ $(line "drafter   ") == "DSpark, the checkpoint'"'"'s own head (INK_DSPARK=1)" && $(line "engine    ") == *"INK_DSPARK=1 "* ]]'
inkd $R start --port $P1 --model $IDS --draft $T --dry-run
check "Inkling --draft at a directory that is not a DFlash2 draft: refused" eval 'has "is not a DFlash2 draft directory"'
inkd $R start --port $P1 --model $IDS --agents 2 --context 21504 --spill off; rc=$?
check "Inkling real start with the draft (fake engine): up, the start-up line names the drafter" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && has "run.sh: Inkling drafter: DFlash2 $IDF"'
out=$($R stop $P1 2>&1)
# the named model: `--model inkling` finds the checkpoint and its drafter (complete copies matching config.json facts)
MN=$T/models-ink; mkdir -p $MN/Inkling-2-Mini $MN/Inkling-2-Mini-DFlash2
print -r -- '{"architectures": ["Inkling2LoopForConditionalGeneration"], "model_type": "inkling2_loop", "text_config": {"model_type": "inkling2_loop_text", "num_hidden_layers": 24, "hidden_size": 2304}, "quantization_config": {"quant_method": "modelopt"}}' > $MN/Inkling-2-Mini/config.json
print weights > $MN/Inkling-2-Mini/model.safetensors; print mtp > $MN/Inkling-2-Mini/mtp.safetensors
cp $IDF/config.json $IDF/model.safetensors $MN/Inkling-2-Mini-DFlash2/
inkd INFERD_MODELS=$MN $R start --port $P1 --model inkling --dry-run
check "named inkling: the checkpoint and the DFlash2 draft from INFERD_MODELS" eval '[[ $(line "model     ") == $MN/Inkling-2-Mini && $(line "drafter   ") == "DFlash2 $MN/Inkling-2-Mini-DFlash2 ("* && $(line "engine    ") == *"INK_DFLASH=$MN/Inkling-2-Mini-DFlash2 INK_DSPARK=0 ./build/ink_server $MN/Inkling-2-Mini "* ]]'
rm -rf $MN/Inkling-2-Mini-DFlash2
inkd INFERD_MODELS=$MN $R start --port $P1 --model inkling --dry-run; rc=$?
check "named inkling without its draft: starts with DSpark (no refusal), says how to get the draft" eval '(( rc == 0 )) && [[ $(line "drafter   ") == "DSpark"*"./install.sh --model inkling"* && $(line "engine    ") == *"INK_DSPARK=1 "* ]] && ! has "no complete copy of the drafter"'
inkd INFERD_RAM_GB=16 INFERD_MODELS=$MN $R start --port $P1 --model inkling --dry-run
check "named inkling on 16 GB: needs 32 GB" eval 'has "inkling needs a Mac with at least 32 GB"'
rm -rf $IDF $IDS $MN

# --- the Studio-class models with their own engine servers (29 Nov): dispatch by model_type, defaults, the DeepSeek view
br() { out=$(env INFERD_RAM_GB=${BRRAM:-512} INFERD_CACHE=$T/cache "$@" 2>&1) }
br $R start --port $P1 --model $M/DSV41 --dry-run
check "DeepSeek V4.1: ds_server with tables, 8 x 135168, 4096 rows (512 GB: Engram tables resident, dsopt)" eval '[[ $(line "engine    ") == *" ./build/ds_server $M/DSV41 $SOCK1 $T/cache/ds/"*".tables.json 8 4096 135168" && $(line "sizing    ") == *"DS_ENGRAM_RESIDENT=1"* ]]'
check "DeepSeek V4.1: no chat template -> the front end loads the view" eval '[[ $(line "front end ") == *"--model $T/cache/ds/"*".view "* && $(line "SSD tier  ") == off ]]'
br $R start --port $P1 --model $M/DSV41 --agents 16 --context 32768 --dry-run
check "DeepSeek V4.1: --agents / --context override" eval '[[ $(line "engine    ") == *".tables.json 16 4096 32768" ]]'
br $R start --port $P1 --model $M/G5F --dry-run; rc=$?
check "GLM-5.3-Flash (removed after v0.7.2): refused, pointing at v0.7.2" eval '(( rc != 0 )) && has "GLM-5.3-Flash" && has "v0.7.2 is the last release" && has "last-with-glm53" && [[ $out != *"engine    "* ]]'
br $R start --port $P1 --model $M/HY4 --agents 2 --dry-run; rc=$?
check "Hy4-flash (removed after v0.7.2): refused, even in a dry run, pointing at v0.7.2" eval '(( rc != 0 )) && has "Hy4-flash" && has "v0.7.2 is the last release" && has "last-with-hy4" && [[ $out != *"engine    "* ]]'
BRRAM=256 br $R start --port $P1 --model $M/DSV41 --dry-run
check "DeepSeek V4.1 on 256 GB: refused (needs 512 GB)" eval 'has "DeepSeek V4.1 Flash needs a Mac with at least 512 GB"'
BRRAM=256 br $R start --port $P1 --model $M/DSV41 --dry-run --over-budget
check "--over-budget starts it anyway (256 GB: tables read from SSD, 4096-row chunks)" eval '[[ $(line "engine    ") == *ds_server*" 8 4096 135168" && $(line "sizing    ") != *"DS_ENGRAM_RESIDENT=1"* ]]'
print -r -- '{"token_map": []}' > $T/dstab.json
br env DS_TABLES=$T/dstab.json $R start --port $P1 --model $M/DSV41 --spill off; rc=$?
check "DeepSeek V4.1 real start (fake engine): up, ds_server gets its six arguments" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && [[ $(<$REC/ds_server-inferd-$P1.sock.txt) == "argv $M/DSV41 $SOCK1 $T/dstab.json 8 4096 135168"* ]]'
check "DeepSeek V4.1 view: the template and eos 1, the checkpoint's files linked" eval 'v=($T/cache/ds/*.view(N)); [[ -f $v[1]/chat_template.jinja && -L $v[1]/config.json && $(<$v[1]/generation_config.json) == *"[1]"* ]]'
out=$($R stop $P1 2>&1)
check "DeepSeek V4.1 stop stops both processes" eval 'has "stopped 2 process(es)"'

# --- the memory plan (runsize, 28 Nov): checkpoints with real configs and safetensors headers (no tensor data; the
# sizes are the real checkpoints'), the estimate, the fit and the refusal. The failing start: Flash-Next given by path
# on a 256 GB Studio under exact got the 27B's 140 GiB / 192 snapshots, 273.6 GiB of 224.0, and every request failed.
RL=$T/real
mkreal() {  # dir arch "text_config json" quant-bits "name:bytes ..." (one header-only shard)
  mkdir -p $1
  local q=; [[ $4 != - ]] && q=', "quantization": {"group_size": 64, "bits": '$4', "mode": "affine"}'
  print -r -- '{"architectures": ["'$2'"], "text_config": '$3$q'}' > $1/config.json
  python3 -c 'import json, struct, sys
off, h = 0, {}
for t in sys.argv[2:]:
    n, b = t.rsplit(":", 1); h[n] = {"dtype": "U8", "shape": [int(b)], "data_offsets": [off, off + int(b)]}; off += int(b)
j = json.dumps(h).encode(); open(sys.argv[1], "wb").write(struct.pack("<Q", len(j)) + j)' $1/model.safetensors ${=5}
}
GDN='"full_attention_interval": 4, "num_attention_heads": 24, "head_dim": 256, "linear_num_key_heads": 16, "linear_num_value_heads": 48, "linear_key_head_dim": 128, "linear_value_head_dim": 128, "linear_conv_kernel_dim": 4'
mkreal $RL/fn Qwen4ExpForConditionalGeneration '{"model_type": "qwen4_exp_text", "hidden_size": 2560, "num_hidden_layers": 48, "num_key_value_heads": 2, '$GDN', "num_experts": 512, "hc_count": 4, "indexer_head_dim": 128, "indexer_compress_ratio": 4, "indexer_kv_heads": 1, "indexer_n_heads": 4, "mtp_num_hidden_layers": 1}' 4 \
  "model.layers.w:103912996122 mtp.layers.w:1483278496 vision_tower.w:900000000"
mkreal $RL/q27 Qwen3_5ForConditionalGeneration '{"model_type": "qwen3_5_text", "hidden_size": 5120, "num_hidden_layers": 64, "num_key_value_heads": 4, '$GDN'}' 4 \
  "model.layers.w:15132802048 model.visual.w:900000000"
GI=$(python3 -c 'import json; print(json.dumps(["full"] * 21 + ["shared"] * 57))')  # 21 full indexer layers, as GLM-5.3
mkreal $RL/glm GlmMoeDsaForCausalLM '{"model_type": "glm_moe_dsa", "hidden_size": 6144, "num_hidden_layers": 78, "indexer_types": '$GI'}' 4 \
  "model.layers.w:418320895488"
FNP="--model $RL/fn --port $P1 --dry-run"
mem() { local m=${${(M)${(f)out}:#memory    *}#memory    }; [[ $m == *"$1"* ]] }
out=$(INFERD_RAM_GB=256 $R start ${=FNP} --draft none 2>&1)
check "FN by path (the failing start), exact: the Flash-Next Studio line, 190.7 of 224.0 GiB" eval '[[ $(line "engine    ") == *" $RL/fn $SOCK1 64 2048 64 128 65536" ]] && mem "estimated 190.7 of 224.0 GiB (qwen4: weights 96.8, scratch 9.2, 192 slots 20.7, drafter 0.0, KV 64 = 2.40M tokens at 28672 B (bf16 KV, exact))" && [[ $out != *warning* ]]'
for p kv in fast "4.13M tokens at 16640 B (8-bit KV, fast)" legacy "4.13M tokens at 16640 B (8-bit KV, legacy)"; do
  out=$(INFERD_PRESET=$p INFERD_RAM_GB=256 $R start ${=FNP} --draft none 2>&1)
  check "FN by path, $p: the same line, KV8 tokens" eval '[[ $(line "engine    ") == *" 64 2048 64 128 65536" ]] && mem "estimated 190.7 of 224.0" && mem "$kv"'
done
out=$(INFERD_RAM_GB=256 MTP=1 $R start ${=FNP} 2>&1)
check "FN exact with MTP: 206.1 estimated (engine: 205.9)" eval 'mem "estimated 206.1 of 224.0 GiB" && mem "drafter 14.0" && mem "32768 B (bf16 KV, exact)"'
rm -f $REC/inferd-inferd-$P1.sock.txt
out=$(INFERD_RAM_GB=256 $R start --model $RL/fn --port $P1 --draft none --agents 64 --snapshots 192 --kv 140 --spill off 2>&1); rc=$?
check "FN with the old sizing given explicitly: refused before anything starts (273.6 GiB = the engine's line)" eval '(( rc != 0 )) && has "needs ~273.6 GiB of the 224.0 GiB GPU budget" && has "what you set does not fit" && has "INFERD_PRESET=fast" && [[ ! -e $REC/inferd-inferd-$P1.sock.txt && ! -e $T/run/inferd-$P1.pid ]]'
out=$(INFERD_RAM_GB=256 $R start ${=FNP} --draft none --agents 64 --snapshots 192 --kv 140 --over-budget 2>&1); rc=$?
check "... --over-budget starts it anyway (a note, no warning)" eval '(( rc == 0 )) && has "(--over-budget: starting it anyway)" && [[ $out != *"warning (dry run): the plan"* && $(line "engine    ") == *" 64 2048 140 192 65536" ]]'
out=$(INFERD_RAM_GB=256 INFERD_OVER_BUDGET=1 $R start ${=FNP} --draft none --agents 64 --snapshots 192 --kv 140 2>&1)
check "... and so does INFERD_OVER_BUDGET=1" eval 'has "(--over-budget: starting it anyway)"'
out=$(INFERD_RAM_GB=256 MTP=1 $R start ${=FNP} --agents 160 2>&1)
check "FN exact 160 agents on 256 GB: bf16 KV cannot hold them, refused (suggests fast)" eval 'has "warning (dry run): the plan (160 agents, 320 snapshots, KV 64 GiB) needs ~240.9 GiB" && has "even after snapshots 320 -> 160" && has "INFERD_PRESET=fast (8-bit KV"'
for p in fast legacy; do
  out=$(INFERD_PRESET=$p INFERD_RAM_GB=256 MTP=1 $R start ${=FNP} --agents 160 2>&1)
  check "FN $p 160 agents: KV to the contexts (52.9 >= 52.8), then snapshots 320 -> 224" eval 'has "fitted, KV 64 -> 52.9 GiB (the agents'"'"' contexts need 52.8), snapshots 320 -> 224" && [[ $(line "engine    ") == *" 160 2048 52.9 224 65536" ]] && mem "estimated 219.4 of 224.0" && [[ $out != *warning* ]]'
done
out=$(INFERD_RAM_GB=512 MTP=1 $R start ${=FNP} --agents 256 2>&1)
check "FN exact 256 agents on 512 GB fits (275.6 of 480.0) and says how many contexts KV holds" eval 'mem "estimated 275.6 of 480.0" && has "about 110 of the 256 agents'"'"' contexts" && [[ $(line "engine    ") == *" 256 2048 64 512 65536" ]]'
out=$(INFERD_RAM_GB=256 INFERD_METAL_GIB=180 $R start ${=FNP} --draft none 2>&1)
check "INFERD_METAL_GIB=180: KV trimmed to what fits, above the contexts (32.4)" eval 'has "fitted, KV 64 -> 49.7 GiB (the agents'"'"' contexts need 32.4)" && [[ $(line "engine    ") == *" 64 2048 49.7 128 65536" ]]'
Q27="--model $RL/q27 --draft $M/Qwen3.8-27B-DFlash2 --port $P1 --dry-run"
out=$(INFERD_RAM_GB=256 $R start ${=Q27} 2>&1)
check "27B by path, 256 GB exact: unchanged line, 201.4 estimated (engine, legacy: 201.4)" eval '[[ $(line "engine    ") == *" $RL/q27 $SOCK1 64 2048 140 192 262144" ]] && mem "estimated 201.4 of 224.0" && mem "(bf16 KV, exact)" && [[ $out != *warning* && $out != *note* ]]'
out=$(INFERD_PRESET=fast INFERD_RAM_GB=256 $R start ${=Q27} 2>&1)
check "27B by path, fast: the same line, 8-bit KV" eval '[[ $(line "engine    ") == *" 64 2048 140 192 262144" ]] && mem "4.52M tokens at 33280 B (8-bit KV, fast)"'
out=$(INFERD_RAM_GB=256 $R start ${=Q27} --agents 160 2>&1)
check "27B exact 160 agents: KV is below the contexts, so snapshots 320 -> 184" eval 'has "fitted, snapshots 320 -> 184" && [[ $(line "engine    ") == *" 160 2048 140 184 262144" ]] && has "about 121 of the 160 agents'"'"' contexts"'
out=$(INFERD_RAM_GB=128 $R start ${=Q27} 2>&1)
check "27B 128 GB: its 24 GiB line fits (48.6 of 96.0)" eval '[[ $(line "engine    ") == *" 16 1024 24 30 147456" ]] && mem "estimated 48.6 of 96.0" && [[ $out != *warning* ]]'
out=$(INFERD_RAM_GB=64 $R start ${=Q27} 2>&1)
check "27B 64 GB: auto KV, no plan (the engine sizes the pool)" eval '[[ $(line "engine    ") == *" 16 1024 0 30 147456" && $out != *"memory    "* ]]'
out=$(INFERD_RAM_GB=32 $R start ${=Q27} 2>&1)
check "27B by path 32 GB: the 32 GB line, auto KV, no plan" eval '[[ $(line "engine    ") == *" 16 512 0 8 32768" && $out != *"memory    "* ]]'
out=$(INFERD_RAM_GB=64 $R start --model $RL/q27 --draft $M/Qwen3.8-27B-DFlash2 --port $P1 --kv 40 --spill off 2>&1); rc=$?
check "27B 64 GB --kv 40: refused (62.3 of 51.8 even at one snapshot an agent)" eval '(( rc != 0 )) && has "what you set does not fit even after snapshots 30 -> 16" && [[ ! -e $T/run/inferd-$P1.pid ]]'
out=$(INFERD_RAM_GB=512 $R start --model $RL/glm --port $P1 --dry-run 2>&1); rc=$?
check "GLM-5.3 (removed after v0.7.2): refused, even in a dry run, pointing at v0.7.2" eval '(( rc != 0 )) && has "GLM-5.3 (" && has "last-with-glm53" && [[ $out != *"engine    "* ]]'
mkdir -p $RL/q9 && print -r -- '{"model_type": "qwen3_5", "text_config": {"model_type": "qwen3_5_text", "hidden_size": 4096}}' > $RL/q9/config.json
out=$(INFERD_RAM_GB=64 $R start --model $RL/q9 --port $P1 --dry-run 2>&1); rc=$?
check "Qwen3.5-9B (small Qwen3.5, removed after v0.7.2): refused, pointing at v0.7.2" eval '(( rc != 0 )) && has "hidden size 4096" && has "last-with-qwen35-small" && [[ $out != *"engine    "* ]]'
out=$(INFERD_RAM_GB=256 $R start --model $M/Qwen3.8-27B-4bit --port $P1 --dry-run 2>&1)
check "a checkpoint without readable headers: not estimated, the line unchanged" eval 'mem "not estimated" && [[ $(line "engine    ") == *" 64 2048 140 192 262144" && $out != *warning* ]]'
out=$(FAKE_OVER=1 INFERD_RAM_GB=256 $R start --model 27b --port $P1 --spill off 2>&1); rc=$?
check "the engine reporting an allocation over the budget: a named start is stopped" eval '(( rc != 0 )) && has "stopped: inferd'"'"'s allocation is over Metal'"'"'s GPU budget" && [[ ! -e $T/run/inferd-$P1.pid && ! -e $T/run/serve-$P1.pid ]]'
out=$(FAKE_OVER=1 INFERD_RAM_GB=256 $R start --model 27b --port $P1 --spill off --over-budget 2>&1); rc=$?
check "... --over-budget keeps it (the engine's warning as a note)" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && has "run.sh: note: WARNING: the allocation is 49.6 GiB over"'
out=$($R stop $P1 2>&1); check "... stopped" eval 'has "stopped 2 process(es)"'
out=$(FAKE_OVER=1 MODEL=$RL/fn PY=$T/venv/bin/python $R $P1 64 2048 140 192 262144 2>&1); rc=$?
check "the positional form is not planned or stopped (scripted lines keep their sizing)" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && [[ $out != *"stopped: "* ]]'
out=$($R stop $P1 2>&1)

# --- a GGUF file (0.5.1): by magic, the front end's view (frontend/gguf_view.py, run for real), the bf16 fit check
# (a fake build/load_plan: FAKE_FIT is its bf16 row, FAKE_A8 its a8 row), --tokenizer, refusals. Tiny GGUFs from
# frontend/test_gguf_view.py's write_gguf.
mkdir -p $E/frontend && cp frontend/gguf_view.py $E/frontend/ || exit 1
mkgguf() { python3 -c 'import sys; sys.path.insert(0, sys.argv[1]); import test_gguf_view as t
t.write_gguf(sys.argv[2], kv=dict(a.split("=", 1) for a in sys.argv[3:]))' $PWD/frontend "$@" }
GG=$M/gguf/Tiny-Q4_K_M.gguf; mkdir -p $M/gguf $T/ollama
mkgguf $GG; mkgguf $T/ollama/sha256-0a1b2c; mkgguf $M/gguf/Other.gguf general.architecture=llama
print -rn -- 'PK not a gguf file' > $M/gguf/fake.gguf
cat > $E/build/load_plan <<'LPEOF'
#!/bin/zsh
print -r -- "load_plan: $1"
print -r -- "  --quant   weights   cold(s)   convert cached(s)  fits   KV exact tok    KV fast tok  exactness"
print -r -- "  bf16      50.1 G        10         0        10   ${FAKE_FIT:-yes}              -              -  GGUF dequantised to bf16"
print -r -- "  a8        26.6 G        22        13        22    ${FAKE_A8:-NO}              -              -  LOSSY"
print -r -- "  a4        14.1 G        22        13        22   yes    46k (3x16k)    90k (5x16k)  LOSSY"
print -r -- ""
print -r -- "  state per slot 146.81 MiB (x 16 agents + 30 snapshots); KV per 32-token block 2.00 MiB exact / 1.02 MiB fast (KV8)"
LPEOF
chmod +x $E/build/load_plan
VR=$HOME/Library/Caches/inferd/gguf
out=$(INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --dry-run 2>&1); rc=$?
check "GGUF dry run: exits 0, the engine gets the file" eval '(( rc == 0 )) && [[ $(line "engine    ") == *" ./build/inferd $GG $SOCK1 16 1024 0 30 147456" ]]'
check "GGUF dry run: RESIDENCY=1 for the engine (compressible dequantised weights)" eval '[[ $(line "engine    ") == *" RESIDENCY=1 "* ]]'
out=$(RESIDENCY=0 INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --dry-run 2>&1)
check "... RESIDENCY from the environment wins" eval '[[ $(line "engine    ") == *" RESIDENCY=0 "* ]]'
out=$(INFERD_RAM_GB=64 $R start --model 27b --port $P1 --dry-run 2>&1)
check "... and a checkpoint directory's line is unchanged (no RESIDENCY)" eval '[[ $(line "engine    ") != *RESIDENCY* ]]'
out=$(INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --dry-run 2>&1); rc=$?
check "GGUF dry run: the front end gets the view directory, which is not written" eval '[[ $(line "front end ") == "$T/venv/bin/python -I frontend/serve.py --model $VR/"*"/Tiny-Q4_K_M --socket $SOCK1"* ]] && has "GGUF view (dry run, not written)" && has "text only" && [[ ! -e $VR ]]'
out=$(FAKE_FIT=NO INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --dry-run 2>&1); rc=$?
check "GGUF whose bf16 does not fit, dry run: a warning naming the rows that fit" eval '(( rc == 0 )) && has "warning (dry run): the bf16 dequantisation of $GG (50.1 GiB) does not fit" && has "start with --quant a4 (LOSSY"'
out=$(FAKE_FIT=NO FAKE_A8=yes INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --dry-run 2>&1)
check "... both rows when both fit" eval 'has "start with --quant a8 or --quant a4 (LOSSY"'
out=$(FAKE_FIT=NO INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none 2>&1); rc=$?
check "... a real start is refused before anything runs" eval '(( rc != 0 )) && has "does not fit this Mac" && [[ ! -e $T/run/inferd-$P1.pid ]]'
out=$(FAKE_FIT=NO INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --quant a4 --dry-run 2>&1); rc=$?
check "... --quant a4: no fit check (the choice is made)" eval '(( rc == 0 )) && [[ $out != *"does not fit"* ]]'
out=$(INFERD_RAM_GB=64 $R start --model $GG --port $P1 --draft none --spill off 2>&1); rc=$?
check "GGUF real start (fake engine): up, the engine gets the file, the front end the view" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && [[ $(<$REC/inferd-inferd-$P1.sock.txt) == "argv $GG $SOCK1 16 1024 0 30 147456"* ]] && [[ $(<$REC/serve-$P1.txt) == "-I frontend/serve.py --model $VR/"*"/Tiny-Q4_K_M --socket"* ]]'
v=${${(z)$(<$REC/serve-$P1.txt)}[4]}
check "... the view holds tokenizer, template, stop ids and a text-only config" eval '[[ -f $v/tokenizer.json && -f $v/chat_template.jinja && -f $v/generation_config.json ]] && grep -q inferd_gguf $v/config.json && ! grep -q vision_config $v/config.json'
out=$($R stop $P1 2>&1); check "... stopped" eval 'has "stopped 2 process(es)"'
out=$(INFERD_RAM_GB=256 $R start --model $GG --port $P1 --draft none --dry-run 2>&1); rc=$?
check "GGUF on 256 GB: planned from load_plan's rows (bf16 weights), KV fitted, no bf16 refusal" eval '(( rc == 0 )) && [[ $(line "memory    ") == "estimated "*"(qwen35: weights 50.1, "*"256 slots 36.7"*"at 65536 B (bf16 KV, exact))" ]] && has "fitted, KV 140 -> " && [[ $out != *"does not fit this Mac"* ]]'
out=$(INFERD_RAM_GB=256 $R start --model $GG --port $P1 --draft none --quant a8 --dry-run 2>&1); rc=$?
check "... --quant a8: the a8 row's weights, fits without fitting" eval '(( rc == 0 )) && [[ $(line "memory    ") == *"(qwen35: weights 26.6, "* ]] && [[ $(line "engine    ") == *" 64 2048 140 192 262144" ]]'
out=$(INFERD_RAM_GB=64 $R start --model $T/ollama/sha256-0a1b2c --port $P1 --draft none --dry-run 2>&1); rc=$?
check "an Ollama-style blob (GGUF magic, no .gguf name): served through a .gguf link (dry run: not made)" eval '(( rc == 0 )) && has "has no .gguf name: the engine opens it through $VR/links/" && [[ $(line "engine    ") == *"/sha256-0a1b2c.gguf $SOCK1 "* && ! -e $VR/links ]]'
out=$(INFERD_RAM_GB=64 $R start --model $T/ollama/sha256-0a1b2c --port $P1 --draft none --spill off 2>&1); rc=$?
check "... a real start makes the link to the blob" eval '(( rc == 0 )) && [[ $(print -r -- $VR/links/*/sha256-0a1b2c.gguf(N:A)) == $T/ollama/sha256-0a1b2c ]]'
out=$($R stop $P1 2>&1)
out=$(INFERD_RAM_GB=64 $R start --model $M/gguf/fake.gguf --port $P1 --dry-run 2>&1); rc=$?
check "a .gguf name without the magic: refused" eval '(( rc != 0 )) && has "is a file but not a GGUF file (no GGUF magic)"'
out=$(INFERD_RAM_GB=64 $R start --model $M/gguf/Other.gguf --port $P1 --dry-run 2>&1); rc=$?
check "a GGUF of another architecture: refused with the reason" eval '(( rc != 0 )) && has "GGUF architecture '"'"'llama'"'"' is not served on the Mac" && has "cannot serve $M/gguf/Other.gguf"'
out=$(INFERD_RAM_GB=64 $R start --model 27b --tokenizer $M/Qwen3.8-27B-4bit --port $P1 --dry-run 2>&1); rc=$?
check "--tokenizer with a checkpoint directory: refused" eval '(( rc != 0 )) && has "--tokenizer is for a GGUF file"'
out=$(INFERD_RAM_GB=64 $R start --model $GG --tokenizer $T/nowhere --port $P1 --dry-run 2>&1); rc=$?
check "--tokenizer that is not a directory: refused" eval '(( rc != 0 )) && has "--tokenizer $T/nowhere is not a directory"'
out=$(INFERD_RAM_GB=64 $R start --model "$T/my ckpt" --quant a8 --draft $M/Qwen3.8-27B-DFlash2 --port $P1 --dry-run 2>&1); rc=$?
check "--quant keeps the drafter (the engine opens it without LOAD_QUANT)" eval '(( rc == 0 )) && [[ $(line "drafter   ") == $M/Qwen3.8-27B-DFlash2 ]]'
out=$(INFERD_RAM_GB=64 $R start --model 27b --quant a8 --port $P1 2>&1); rc=$?
check "--quant on an MLX checkpoint already quantised: refused, with what to do" eval '(( rc != 0 )) && has "is an MLX checkpoint that is already quantised (4-bit)" && has "--quant converts bf16 weights (a bf16, Hugging Face or GGUF source)" && has "Use the checkpoint as it is" && [[ ! -e $T/run/inferd-$P1.pid ]]'
out=$(INFERD_RAM_GB=64 $R start --model 27b --quant keep --port $P1 --dry-run 2>&1); rc=$?
check "... --quant keep on it: fine" eval '(( rc == 0 )) && [[ $out != *"already quantised"* ]]'
out=$(INFERD_RAM_GB=64 $R start --model $GG --quant a8 --port $P1 --draft none --dry-run 2>&1); rc=$?
check "... a GGUF with --quant a8 is not refused" eval '(( rc == 0 )) && [[ $out != *"already quantised"* ]]'
out=$(cd $M/gguf && INFERD_RAM_GB=64 $R start --model Tiny-Q4_K_M.gguf --port $P1 --draft none --dry-run 2>&1); rc=$?
check "a relative .gguf path is the caller's" eval '(( rc == 0 )) && [[ $(line "engine    ") == *" ./build/inferd $GG $SOCK1 "* ]]'
out=$(MODEL=$GG PY=$T/venv/bin/python $R $P1 4 512 0 4 8192 2>&1); rc=$?
check "the positional form takes a GGUF too (MODEL=file.gguf)" eval '(( rc == 0 )) && has "up on 127.0.0.1:$P1" && [[ $(<$REC/serve-$P1.txt) == "-I frontend/serve.py --model $VR/"* ]]'
out=$($R stop $P1 2>&1)

print "\n$pass passed, $fail failed"
(( fail == 0 ))
