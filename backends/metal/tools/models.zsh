# The named models of `install.sh --model` and `run.sh start --model`, and where to find them (sourced by both; zsh).
#   model_info NAME   sets MI_REPO, MI_DIR (under INFERD_MODELS, default ~/models), MI_REV (the pinned Hugging Face
#                     revision install.sh downloads; docs/MODEL-REVISIONS.md), MI_DRAFT_REPO / MI_DRAFT_DIR / MI_DRAFT_REV
#                     (empty: no separate drafter), MI_MTP (1: the checkpoint's own MTP head drafts) and MI_MIN_GB (the smallest
#                     Mac it runs on); MI_FACTS / MI_DRAFT_FACTS (what config.json must say, below) and MI_EQUIV /
#                     MI_DRAFT_EQUIV (known equivalent builds). Returns 1 for a name it does not know.
#   model_find model|draft   after model_info: the first complete, matching copy, in this order:
#                     1. $INFERD_MODELS/<dir> (where install.sh downloads; default ~/models)
#                     2. the Hugging Face cache ($HF_HUB_CACHE, else $HF_HOME/hub, else ~/.cache/huggingface/hub):
#                        models--<org>--<name>/snapshots/<rev>: the pinned revision (MI_REV) when it is there, then the
#                        snapshot refs/main points to, else the newest complete
#                     3. LM Studio: $LMSTUDIO_MODELS/<org>/<name> (default ~/.lmstudio/models), then the older
#                        ~/.cache/lm-studio/models/<org>/<name>
#                     It sets FOUND (the directory, empty if none), FOUND_WHY (which copy and why), FOUND_NOTES (the
#                     copies it skipped, and why) and FOUND_HINT (an equivalent build it found but was not allowed to use).
# Same weights: the exact repo id is preferred, and by default the builds listed in MI_EQUIV / MI_DRAFT_EQUIV are
# accepted too (since 0.4.0): the same model at the same quantization from another publisher. --exact (or
# INFERD_EQUIVALENT=0) takes only the exact repo ids, as the benchmarks do. Every candidate, exact or not, must be complete (config.json, and every shard model.safetensors.index.json
# lists present and non-empty, or a non-empty model.safetensors) and its config.json must match MI_FACTS: architecture,
# layers, hidden size, quantization bits and group size ("- -": unquantized). So an 8-bit build never stands in for 27b.
# Repo ids: README / CONTRIBUTING "Getting a model"; the Flash-Next oQ4e build is the one every Flash-Next result in
# docs/RESULTS.md used. Memory: the 27B 4-bit runs on the 32 GB M6, the 8-bit on the 64 GB M5 Pro, Flash-Next needs
# ~170 GiB (docs/FEATURES.md: Mac Studio only). z-lab/Qwen3.8-27B-DFlash2 is byte-identical to the incoai drafter (same
# sha256 for model.safetensors and the same config.json).
INFERD_MODEL_NAMES=(27b 27b-8bit flash-next inkling nemochonk nemochonk-flash)
# Drafter-only names (0.7.1): `run.sh start --draft <name>` and `install.sh --model <name>` find or download just the
# drafter, for a target given by folder or GGUF. q4-dflash: RadixArk's DFlash2 drafter for Qwen4-35B-A3B (the source of
# the FITQ / TensorFold build; one BF16 model.safetensors, 790 MB). q4-dflash-inco: Inco AI's fine-tune of it on long
# contexts (Apache-2.0, the same layout and size; run.sh's per-machine table picks between them, docs/RUN.md).
INFERD_DRAFT_NAMES=(q4-dflash q4-dflash-inco)
draft_info() {  # NAME: sets MI_DRAFT_* (not MI_*), returns 1 for a name it does not know
  case $1 in
    q4-dflash) MI_DRAFT_REPO=RadixArk/Qwen4-35B-A3B-Dflash2 MI_DRAFT_DIR=RadixArk-Qwen4-35B-A3B-Dflash2
               MI_DRAFT_REV=cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7
               MI_DRAFT_FACTS="DFlash2DraftModel 5 2048 - -" MI_DRAFT_EQUIV=()
               MI_DRAFT_SHA=50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d ;;  # model.safetensors at that revision
    q4-dflash-inco) MI_DRAFT_REPO=incoai/Qwen4-35B-A3B-DFlash2 MI_DRAFT_DIR=incoai-Qwen4-35B-A3B-DFlash2
               MI_DRAFT_REV=c5a9152602aa9af9165e518f1df3aa09688217fe
               MI_DRAFT_FACTS="DFlash2DraftModel 5 2048 - -" MI_DRAFT_EQUIV=()
               MI_DRAFT_SHA=9b707b7f542bedc150929ccaa303f1d9a86214d9ea8dabdb24f09189373881a1 ;;  # model.safetensors (= the Hub's LFS oid)
    *) return 1 ;;
  esac
}
# draft_pinned DIR: 0 when DIR (a complete copy found by model_find) is the drafter at its pinned revision (draft_info's
# MI_DRAFT_REV / MI_DRAFT_SHA): a Hugging Face cache snapshot of that revision, an `hf download --local-dir` copy whose
# download metadata names it, or else a model.safetensors with the pinned sha256 (hashed once, ~1.5 s for 790 MB, and
# remembered by path, size and mtime under INFERD_CACHE). Never downloads anything. REPLY: how it was recognised.
draft_pinned() {
  local d=${1:A} m f=$1/model.safetensors key st c=${INFERD_CACHE:-$HOME/Library/Caches/inferd}/drafter-sha h
  [[ -n ${MI_DRAFT_REV:-} ]] || return 1
  [[ ${d:t} == $MI_DRAFT_REV && ${d:h:t} == snapshots ]] && { REPLY="Hugging Face cache, revision ${MI_DRAFT_REV[1,7]}"; return 0 }
  m=$1/.cache/huggingface/download/model.safetensors.metadata
  [[ -f $m && $(head -1 -- $m 2>/dev/null) == $MI_DRAFT_REV ]] && { REPLY="downloaded at revision ${MI_DRAFT_REV[1,7]}"; return 0 }
  [[ -n ${MI_DRAFT_SHA:-} && -f $f ]] || return 1
  st=$(stat -L -f '%z %m' -- $f 2>/dev/null) || return 1
  key=$c/$(print -rn -- "$d $st" | shasum -a 256 | cut -c1-16)
  if [[ -f $key ]]; then h=$(<$key)
  else h=$(shasum -a 256 -- $f 2>/dev/null | cut -d' ' -f1) && [[ -n $h ]] && { mkdir -p -- $c 2>/dev/null && print -r -- $h > $key 2>/dev/null || true; }
  fi
  [[ $h == $MI_DRAFT_SHA ]] && { REPLY="model.safetensors sha256 ${MI_DRAFT_SHA[1,8]} (revision ${MI_DRAFT_REV[1,7]})"; return 0 }
  return 1
}
model_info() {
  # Revisions: Hugging Face `main` on 29 Nov 2026 (docs/MODEL-REVISIONS.md). install.sh downloads exactly these;
  # INFERD_UNPINNED=1 takes the repo's current main instead.
  MI_DRAFT_REPO=incoai/Qwen3.8-27B-DFlash2 MI_DRAFT_DIR=Qwen3.8-27B-DFlash2 MI_MTP=0
  MI_DRAFT_REV=015e795645c74b1a0eeef3b570031fb62e769bc5
  MI_DRAFT_FACTS="DFlash2DraftModel 5 5120 - -" MI_DRAFT_EQUIV=(z-lab/Qwen3.8-27B-DFlash2)
  case $1 in
    27b)        MI_REPO=mlx-community/Qwen3.8-27B-4bit MI_DIR=Qwen3.8-27B-4bit MI_MIN_GB=32
                MI_REV=b935172e4bb5dcd0543774a34748fb92422e3027
                MI_FACTS="Qwen3_5ForConditionalGeneration 64 5120 4 64"
                MI_EQUIV=(lmstudio-community/Qwen3.8-27B-MLX-4bit Qwen/Qwen3.8-27B-MLX-4bit) ;;
    27b-8bit)   MI_REPO=mlx-community/Qwen3.8-27B-8bit MI_DIR=Qwen3.8-27B-8bit MI_MIN_GB=64
                MI_REV=1159008f24a3f97d7afd366fcfee9a79f3bd2b94
                MI_FACTS="Qwen3_5ForConditionalGeneration 64 5120 8 64"
                MI_EQUIV=(lmstudio-community/Qwen3.8-27B-MLX-8bit Qwen/Qwen3.8-27B-MLX-8bit) ;;
    flash-next) MI_REPO=Jundot/Qwen3.8-Flash-Next-oQ4e-mtp MI_DIR=Qwen3.8-Flash-Next-oQ4e-mtp MI_MIN_GB=256
                MI_REV=b1fed839da5132038abb0e09ebf626064b7f8e21
                MI_FACTS="Qwen4ExpForConditionalGeneration 48 2560 4 64" MI_EQUIV=()
                MI_DRAFT_REPO= MI_DRAFT_DIR= MI_DRAFT_REV= MI_DRAFT_FACTS= MI_DRAFT_EQUIV=() MI_MTP=1 ;;
    # Inkling 2 Mini (served by build/ink_server) with Inco AI's DFlash2 draft for it (0.5.2: the default drafter;
    # without it run.sh drafts with the checkpoint's own DSpark head, mtp.safetensors). The checkpoint carries its
    # quantization as modelopt NVFP4 / MXFP8 (quantization_config names no bits or group size: "? ?").
    inkling)    MI_REPO=thinkingmachines/Inkling-2-Mini MI_DIR=Inkling-2-Mini MI_MIN_GB=32
                MI_REV=c9d028302cd0f035fdf8e7e91f089a4ce94d2195
                MI_FACTS="Inkling2LoopForConditionalGeneration 24 2304 ? ?" MI_EQUIV=()
                MI_DRAFT_REPO=incoai/Inkling-2-Mini-DFlash2 MI_DRAFT_DIR=Inkling-2-Mini-DFlash2
                MI_DRAFT_REV=4f9088ea66c21f2b99ed657d1941c306b03e84d2
                MI_DRAFT_FACTS="DFlash2DraftModel 5 2304 - -" MI_DRAFT_EQUIV=() MI_MTP=0 ;;
    # Mistral NemoChonk Nano 95B-A7B Preview (0.8.0; served by build/nc_server): Mistral's consolidated format (params.json,
    # consolidated.safetensors.index.json, tekken.json; no config.json). Its own MTP head drafts (depth 1) where it pays.
    # Facts come from params.json (ckpt_scan): "NemoChonk <n_layers> <dim>"; the bf16 linears and MXFP4 experts as shipped.
    # MI_MTP stays 0: run.sh's nc_size turns the head on for starts of up to 4 agents (MTP=0|1 / --draft none override).
    nemochonk)  MI_REPO=mistralai/NemoChonk-Nano-95B-A7B-Preview MI_DIR=NemoChonk-Nano-95B-A7B-Preview MI_MIN_GB=96
                MI_REV=9cd610c3f4de49ebdaed5ca745acee74757713d6
                MI_FACTS="NemoChonk 72 3072 - -" MI_EQUIV=()
                MI_DRAFT_REPO= MI_DRAFT_DIR= MI_DRAFT_REV= MI_DRAFT_FACTS= MI_DRAFT_EQUIV=() MI_MTP=0 ;;  # MTP: run.sh nc_size decides (agents <= 4)
    # Mistral NemoChonk-Flash 422B-A24B Preview (0.8.1): the same engine and format as Nano, 241 GB of weights (13 shards):
    # a 512 GB Mac Studio. Its MTP head drafts (depth 1) for starts of up to 4 agents, as Nano's.
    nemochonk-flash) MI_REPO=mistralai/NemoChonk-Flash-422B-A24B-Preview MI_DIR=NemoChonk-Flash-422B-A24B-Preview MI_MIN_GB=512
                MI_REV=418b84aa0a1f4c912fe220f544f515a44b259389
                MI_FACTS="NemoChonk 92 5632 - -" MI_EQUIV=()
                MI_DRAFT_REPO= MI_DRAFT_DIR= MI_DRAFT_REV= MI_DRAFT_FACTS= MI_DRAFT_EQUIV=() MI_MTP=0 ;;
    *) return 1 ;;
  esac
}

# ckpt_scan DIR: REPLY = "arch layers hidden bits group" from config.json ('?' unknown, '-' unquantized), reply = the
# shard files model.safetensors.index.json names (empty without an index). Returns 1 without a readable config.json,
# 2 for an unreadable index. JavaScript for Automation reads the JSON: on every Mac, no Python needed.
ckpt_scan() {
  local r
  r=$(/usr/bin/osascript -l JavaScript -e 'function run(argv) {
  ObjC.import("Foundation");
  function rd(p) {
    var s = $.NSString.stringWithContentsOfFileEncodingError(p, 4, null);
    if (s.isNil()) return undefined;
    try { return JSON.parse(s.js); } catch (e) { return null; }
  }
  function v(x) { return x === undefined || x === null ? "?" : String(x).replace(/\s/g, "_"); }
  var c = rd(argv[0] + "/config.json"), out, x;
  if (c === undefined) {  // the Mistral consolidated format (NemoChonk): params.json + consolidated.safetensors.index.json
    var p = rd(argv[0] + "/params.json");
    if (!p || typeof p !== "object" || !p.hybrid_layer_pattern || !p.gdp) return "noconfig";
    out = ["NemoChonk", v(p.n_layers), v(p.dim), "-", "-"].join(" ");
    x = rd(argv[0] + "/consolidated.safetensors.index.json");
  } else {
    if (!c || typeof c !== "object") return "noconfig";
    var t = c.text_config || c, q = c.quantization || c.quantization_config, a = c.architectures;
    out = [Array.isArray(a) && a.length ? v(a[0]) : "?", v(t.num_hidden_layers), v(t.hidden_size),
           q ? v(q.bits) : "-", q ? v(q.group_size) : "-"].join(" ");
    x = rd(argv[0] + "/model.safetensors.index.json");
  }
  if (x === undefined) return out + "\nnoindex";
  if (!x || typeof x.weight_map !== "object") return out + "\nbadindex";
  var s = {};
  for (var k in x.weight_map) s[x.weight_map[k]] = 1;
  return [out, "index"].concat(Object.keys(s)).join("\n");
}' "$1" 2>/dev/null) || return 1
  local lines=("${(@f)r}")
  [[ ${lines[1]:-noconfig} == noconfig ]] && return 1
  REPLY=${lines[1]} reply=()
  [[ ${lines[2]:-} == badindex ]] && return 2
  [[ ${lines[2]:-} == index ]] && reply=("${(@)lines[3,-1]}")
  return 0
}
# ckpt_check DIR FACTS: 0 when DIR is a complete checkpoint whose config.json matches FACTS (empty FACTS: completeness
# only); otherwise 1 with the reason in REPLY. Symlinks (the HF cache's snapshots point into blobs/) are followed.
ckpt_check() {
  local d=$1 want=${2:-} f
  local idx=model.safetensors.index.json
  [[ ! -f $d/config.json && -f $d/params.json ]] && idx=consolidated.safetensors.index.json  # Mistral's format (NemoChonk)
  [[ -f $d/config.json || -f $d/params.json ]] || { REPLY="no config.json"; return 1 }
  ckpt_scan $d; case $? in
    1) REPLY="config.json (or params.json) is not readable JSON, or not a model this release serves"; return 1 ;;
    2) REPLY="$idx is not readable JSON"; return 1 ;;
  esac
  local facts=$REPLY
  if [[ -f $d/$idx ]]; then
    (( $#reply )) || { REPLY="$idx lists no shards"; return 1 }
    for f in $reply; do
      [[ -s $d/$f ]] || { REPLY="incomplete: $f is missing or empty"; return 1 }
    done
  else
    [[ -s $d/model.safetensors ]] || { REPLY="incomplete: no weights (model.safetensors)"; return 1 }
  fi
  if [[ -n $want && $facts != $want ]]; then
    REPLY="config.json says $(facts_text ${=facts}), not $(facts_text ${=want})"; return 1
  fi
  return 0
}
# ckpt_mem DIR MTP(0|1): what run.sh's memory plan needs from a checkpoint, read without loading it (JavaScript for
# Automation, as ckpt_scan). Sets MEM_FAM (qwen35, qwen35moe, qwen4 = Flash-Next, gemma4, glimmer), MEM_HIDDEN,
# MEM_W (bytes of the weights the engine loads: every safetensors header's tensors, less the vision / audio towers,
# which the front end runs, and the MTP head unless MTP is 1), MEM_B16 / MEM_B8 / MEM_B4 (KV bytes per token at bf16 /
# KV8 / KV4, as Qwen35Config::cache_layout: the attention layers, the MTP layer's pool, Flash-Next's QSA index planes)
# and MEM_SLOT (bytes per state slot: GDN conv tail + fp32 state, Flash-Next's PLE
# history). Returns 1 when it cannot tell (no config, a missing dimension, a shard header it cannot read).
# Checked against the engine's start-up lines (results/runsize-2026-11-28): Flash-Next bf16 28,672 B a token without
# MTP and KV8 18,720 with it (917,504 / 599,040 B a block), 0.1078 GiB a slot; the 27B 65,536 / 33,280, 0.1434 GiB.
ckpt_mem() {
  local r
  r=$(/usr/bin/osascript -l JavaScript -e 'function run(argv) {
  ObjC.import("Foundation");
  var dir = argv[0], mtpOn = argv[1] === "1";
  function rd(p) {
    var s = $.NSString.stringWithContentsOfFileEncodingError(p, 4, null);
    if (s.isNil()) return undefined;
    try { return JSON.parse(s.js); } catch (e) { return null; }
  }
  function num(v) { return typeof v === "number" && isFinite(v) && v >= 0; }
  var root = rd(dir + "/config.json");
  if (!root || typeof root !== "object") return "?";
  var c = root.text_config || root, mt = String(c.model_type || root.model_type || "");
  var files = [], x = rd(dir + "/model.safetensors.index.json"), k;
  if (x && typeof x.weight_map === "object") { var s = {}; for (k in x.weight_map) s[x.weight_map[k]] = 1; files = Object.keys(s); }
  else files = ["model.safetensors"];
  var skip = /(^|\.)(vision_tower|visual|vision_model|vision|vit|multi_modal_projector|embed_vision|audio_tower|audio_model|embed_audio|aligner)\./;
  var mtpRe = /(^|\.)mtp\./, wb = 0;
  function bytes(b64) {
    var t = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/", out = [], buf = 0, n = 0;
    for (var i = 0; i < b64.length; i++) {
      var v = t.indexOf(b64[i]); if (v < 0) continue;
      buf = ((buf << 6) | v) & 0xffff; n += 6;
      if (n >= 8) { n -= 8; out.push((buf >> n) & 255); }
    }
    return out;
  }
  for (var f = 0; f < files.length; f++) {  // safetensors: an 8-byte little-endian header length, then the JSON header
    var h = $.NSFileHandle.fileHandleForReadingAtPath(dir + "/" + files[f]);
    if (h.isNil()) return "?";
    var b = bytes(h.readDataOfLength(8).base64EncodedStringWithOptions(0).js), len = 0;
    for (var i = 7; i >= 0; i--) len = len * 256 + (b[i] || 0);
    if (b.length < 8 || len <= 2 || len > (1 << 28)) { h.closeFile; return "?"; }
    var js = $.NSString.alloc.initWithDataEncoding(h.readDataOfLength(len), 4);
    h.closeFile;
    var hd; try { hd = JSON.parse(js.js); } catch (e) { return "?"; }
    for (k in hd) {
      if (k === "__metadata__" || skip.test(k) || (!mtpOn && mtpRe.test(k))) continue;
      var o = hd[k].data_offsets; if (Array.isArray(o) && num(o[0]) && num(o[1])) wb += o[1] - o[0];
    }
  }
  var B = 32, lay = [], l, fam, slot = 0, n = c.num_hidden_layers, hid = c.hidden_size;
  if (!num(n) || !num(hid) || n < 1) return "?";
  function blk(prec) {  // bytes per 32-token block: planes x (rows + a float scale per row below 16 bits)
    var tot = 0;
    for (var j = 0; j < lay.length; j++) {
      var p = lay[j], pb = p.bf16 ? 16 : p.qsa ? (prec === 16 ? 16 : 8) : prec;
      tot += p.planes * (B * p.row * pb / 8 + (pb !== 16 ? B * 4 : 0));
    }
    return tot;
  }
  if (!/^(qwen3|qwen4_exp|gemma4|muse_glimmer)/.test(mt)) return "?";  // not a family build/inferd serves
  var gemma = mt.indexOf("gemma4") === 0, glimmer = mt.indexOf("muse_glimmer") === 0, q4 = mt.indexOf("qwen4_exp") === 0;
  fam = gemma ? "gemma4" : glimmer ? "glimmer" : q4 ? "qwen4" : c.num_experts > 0 ? "qwen35moe" : "qwen35";
  var hkv = c.num_key_value_heads, dh = c.head_dim, lt = c.layer_types, iv = c.full_attention_interval || 0, attn = 0;
  if (!num(hkv) || !num(dh) || hkv < 1 || dh < 1) return "?";
  var lin = [];
  for (l = 0; l < n; l++)
    lin.push(gemma || glimmer ? false : Array.isArray(lt) && lt.length === n ? lt[l] === "linear_attention" : iv ? (l + 1) % iv !== 0 : false);
  for (l = 0; l < n; l++) {
    if (lin[l]) continue;
    attn++;
    var gl = gemma && Array.isArray(lt) && lt[l] === "full_attention";
    var h2 = gl ? c.num_global_key_value_heads : hkv, d2 = gl ? c.global_head_dim : dh;
    if (!num(h2) || !num(d2)) return "?";
    lay.push({planes: 2 * h2, row: d2});
  }
  var mtp = q4 && mtpOn && c.mtp_num_hidden_layers > 0 ? 1 : 0;
  if (mtp) lay.push({planes: 2 * hkv, row: dh});
  var base = lay.slice();
  function withQsa(kv8) {  // Flash-Next QSA index keys: raw + pooled bf16 chunks packed into extra KV pools
    lay = base.slice();
    if (!(q4 && c.indexer_head_dim > 0 && c.indexer_kv_heads === 1 && c.indexer_n_heads === 4 && dh === 256 &&
          c.indexer_compress_ratio > 0 && c.num_attention_heads === 12 * hkv)) return;
    var U = B * dh * (kv8 ? 1 : 2), raw = B * c.indexer_head_dim * 2, pool = B / c.indexer_compress_ratio * c.indexer_head_dim * 2;
    var r = 0, off = 0, pass, q;
    for (pass = 0; pass < 2; pass++)
      for (q = 0; q < attn + mtp; q++) { var sz = pass ? pool : raw; if (off + sz > U) { r++; off = 0; } off += sz; }
    var np = Math.floor((r + 2 * hkv) / (2 * hkv));
    for (q = 0; q < np; q++) lay.push({planes: 2 * hkv, row: dh, qsa: 1});
  }
  withQsa(false); var b16 = blk(16);
  withQsa(true); var b8 = blk(8);
  var b4 = b8;
  if (!q4 && !gemma && !glimmer && dh === 256) { lay = base.slice(); b4 = blk(4); }
  if (gemma || glimmer) b4 = b8;  // no KV4 (run.sh: Gemma-4 keeps bf16 KV unless KV8=1 is set)
  if (!gemma && !glimmer) {
    var ng = 0; for (l = 0; l < n; l++) if (lin[l]) ng++;
    var lhk = c.linear_num_key_heads || 0, lhv = c.linear_num_value_heads || 0, ldk = c.linear_key_head_dim || 0,
        ldv = c.linear_value_head_dim || 0, ck = c.linear_conv_kernel_dim || 4;
    slot = ng * ((ck - 1) * (2 * lhk * ldk + lhv * ldv) * 2 + lhv * ldv * ldk * 4);
    if (q4) slot += 16 * (c.hc_count || 1) * hid * 2;  // the PLE history (its rows are decided at load; ~16 measured)
  }
  return [fam, hid, wb, b16 / B, b8 / B, b4 / B, slot].join(" ");
}' "$1" "${2:-0}" 2>/dev/null) || return 1
  local f=(${=r})
  (( ${#f} == 7 )) || return 1
  MEM_FAM=${f[1]} MEM_HIDDEN=${f[2]} MEM_W=${f[3]} MEM_B16=${f[4]} MEM_B8=${f[5]} MEM_B4=${f[6]} MEM_SLOT=${f[7]}
  (( MEM_W > 0 && MEM_B16 > 0 ))
}
facts_text() {  # "arch layers hidden bits group" -> words
  local q="unquantized"; [[ $4 != - ]] && q="$4-bit, group size $5"
  print -r -- "$1, $2 layers x $3, $q"
}

hf_hub_dir() { print -r -- ${HF_HUB_CACHE:-${HF_HOME:-${XDG_CACHE_HOME:-$HOME/.cache}/huggingface}/hub} }
lmstudio_dirs() {
  local a=${LMSTUDIO_MODELS:-$HOME/.lmstudio/models} b=$HOME/.cache/lm-studio/models
  print -r -- $a; [[ ${b:A} == ${a:A} ]] || print -r -- $b
}
# model_candidates REPO DIRNAME [REV]: "dir<TAB>where" lines, in search order (directories that exist)
model_candidates() {
  local repo=$1 dn=$2 rev=${3:-} hub=$(hf_hub_dir) h s ref l
  [[ -d ${INFERD_MODELS:-$HOME/models}/$dn ]] && print -r -- "${INFERD_MODELS:-$HOME/models}/$dn	in INFERD_MODELS"
  h=$hub/models--${repo//\//--}
  if [[ -d $h/snapshots ]]; then
    ref=
    [[ -n $rev && -d $h/snapshots/$rev ]] &&
      print -r -- "$h/snapshots/$rev	in the Hugging Face cache (the pinned revision ${rev[1,8]})"
    [[ -f $h/refs/main ]] && ref=$(<$h/refs/main) && [[ -d $h/snapshots/$ref && $ref != $rev ]] &&
      print -r -- "$h/snapshots/$ref	in the Hugging Face cache (the snapshot refs/main points to)"
    for s in $h/snapshots/*(N/om); do  # newest first
      [[ ${s:t} == $ref || ${s:t} == $rev ]] || print -r -- "$s	in the Hugging Face cache (snapshot ${s:t})"
    done
  fi
  for l in ${(f)"$(lmstudio_dirs)"}; do
    [[ -d $l/$repo ]] && print -r -- "$l/$repo	in LM Studio's models"
  done
}
model_find() {  # model|draft
  local repo dn rev facts equiv=() r d why c seen=()
  if [[ $1 == draft ]]; then repo=$MI_DRAFT_REPO dn=$MI_DRAFT_DIR rev=$MI_DRAFT_REV facts=$MI_DRAFT_FACTS equiv=($MI_DRAFT_EQUIV)
  else repo=$MI_REPO dn=$MI_DIR rev=$MI_REV facts=$MI_FACTS equiv=($MI_EQUIV)
  fi
  FOUND= FOUND_WHY= FOUND_NOTES=() FOUND_HINT=
  for r in $repo $equiv; do
    if [[ $r != $repo && ${INFERD_EQUIVALENT:-1} != 1 ]]; then  # --exact: look, to say so, but do not use it
      [[ -n $FOUND_HINT ]] && continue
      for c in ${(f)"$(model_candidates $r ${r:t})"}; do
        d=${c%%	*}
        ckpt_check $d $facts && { FOUND_HINT="$r (an equivalent build of $repo) is $d: --exact refuses it (drop --exact / INFERD_EQUIVALENT=0 to use it)"; break }
      done
      continue
    fi
    for c in ${(f)"$(if [[ $r == $repo ]]; then model_candidates $r $dn $rev; else model_candidates $r ${r:t}; fi)"}; do
      d=${c%%	*} why=${c#*	}
      (( ${seen[(Ie)${d:A}]} )) && continue
      seen+=(${d:A})
      if ckpt_check $d $facts; then
        FOUND=$d FOUND_WHY="$r, $why"
        [[ $r != $repo ]] && FOUND_WHY+="; note: an equivalent build of $repo, not the exact repo our benchmarks use (--exact refuses it): $(facts_text ${=facts})"
        return 0
      fi
      FOUND_NOTES+=("skipped $d ($r): $REPLY")
    done
  done
  return 1
}
# models_list: what model_find finds for every name (install.sh --list, run.sh models)
models_list() {
  local n role n_ok=0 note
  for n in $INFERD_DRAFT_NAMES; do  # drafter-only names
    draft_info $n
    if model_find draft; then print -r -- "$n (drafter): $FOUND"; print -r -- "    ($FOUND_WHY)"
    else print -r -- "$n (drafter): not found ($MI_DRAFT_REPO)"
    fi
  done
  for n in $INFERD_MODEL_NAMES; do
    model_info $n
    for role in model draft; do
      [[ $role == draft && -z $MI_DRAFT_REPO ]] && { print -r -- "$n drafter: none (its own MTP head drafts)"; continue }
      local label=$n repo=$MI_REPO; [[ $role == draft ]] && label="$n drafter" repo=$MI_DRAFT_REPO
      if model_find $role; then print -r -- "$label: $FOUND"; print -r -- "    ($FOUND_WHY)"
      else print -r -- "$label: not found ($repo)"
      fi
      for note in $FOUND_NOTES; do print -r -- "    $note"; done
      [[ -n $FOUND_HINT ]] && print -r -- "    found $FOUND_HINT"
    done
  done
}
