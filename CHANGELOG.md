# Changelog

All notable changes to inferd are recorded here. The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and releases use [semantic versioning](https://semver.org/spec/v2.0.0.html). inferd is pre-1.0: a **minor** release
(0.x.0) may change defaults or behaviour, and every such change is listed under **Breaking** below; a **patch**
release (0.x.y) fixes bugs and may add opt-in features, and changes a default only to stop wrong or broken output, or
where every reply stays byte-identical and only speed or memory change (listed under **Changed**, with how to opt
out). Measured figures and the full notes are in each
[GitHub release](https://github.com/Incept5-AI/inferd/releases); the support policy is in [SUPPORT.md](SUPPORT.md).

The HTTP API follows the same versioning. Its contract is [docs/openapi.yaml](docs/openapi.yaml), with the
field-by-field status in [docs/API-COMPAT.md](docs/API-COMPAT.md).

## [Unreleased]

### Fixed
- **`run.sh` took NemoChonk starts for smaller than they are**: by 1 GiB, on Macs with 192 GB or more by 3 to 5 (more with contexts over
  65,536: 33 at 1M). Its estimate did not count the 2,048 or 8,192 rows that a prompt step may have since 0.8.1 and 0.8.2
  (`NC_PF_IDLE`). Default starts stay as they were. Sizes set by hand that fitted only because of this are now refused
  (`--over-budget` starts them anyway).

## [0.8.3] - 2026-12-28

Faster NemoChonk with many agents, NemoChonk tool calls and strict schemas that work, snapshot tiers that clean up
after themselves, and two new kinds of checkpoint on the Mac. Every default is exact: on the release gates' prompts,
served replies are byte-identical to 0.8.2 at B = 1 on every tier-1 model. The NemoChonk fixes below change what the
front end returns for tool calls and how a second turn is encoded, not the engine's arithmetic. Speed figures are
served (through the front end) at `run.sh` defaults.

### Added
- **Mac: MLX checkpoints with 2- or 3-bit routed experts load** (for example `mlx-community/Qwen4-35B-A3B-oQ3e-mtp`):
  the expert stacks are widened to 4 bits at load with the same scale and bias per group, so the arithmetic is the
  checkpoint's own (exact). Until 0.8.2 such a checkpoint stopped with "unsupported width". The widened experts take
  more memory than the file (about 16.9 GiB instead of 13.1 for that checkpoint). Checkpoints with 4- and 8-bit
  experts load as before, with the same weight bytes.
- **Mac, Inkling 2 Mini: the FV51MAC1 (Neutrino-2) pack format** (PR #50): `run.sh` and `ink_server` detect a
  `*.weights` file with that magic and load it with native packed kernels. The loader checks every header field, table
  and index before use and refuses a file that fails (a host test with 125 malformed files and random mutations). Our
  gates have no such file, so this path is tested only by the contributor; Inkling's safetensors checkpoints are
  unchanged (served replies byte-identical to 0.8.2).

### Changed
- **NemoChonk, second turns** (Mac front end, also used on the DGX Spark): prompts are cut into turns at `[INST]`, so only new
  messages are encoded (same ids; a 39,000-token prompt took 27 ms a request) and an earlier reply enters the next prompt as the ids
  that were generated (`INFERD_GEN_IDS`, as for Qwen). `INFERD_NC_THINK_HISTORY=1` (off by default: it changes the prompt) shows the
  empty think block of thinking-off replies in the history as well, so a next turn reads the new messages only.
- **NemoChonk decodes faster with many agents: tokens are picked without a scalar loop or a sort** (`src/core/fast_pick.h`): each row's
  262,144 logits were scanned one after another while the GPU waited, 25 ms a step at 64 rows. NEON scans, a heap for `top_k`, and
  on the Mac all rows side by side. Same tokens, same seeds. Served, `bench/quick64.py` 4k, 3 rounds, exact, 512 GB Mac
  Studio, 3 runs per arm interleaved against main before the change: 64 agents 529 -> 674 tok/s (+27.5%), 128 agents 644
  -> 884 (+37.2%), tokens per joule at the wall up 3-4%. Every server that samples with `srv::sample` gets the faster scan. The scans have a scalar fallback for builds without NEON, and a row holding a NaN takes the scalar loop.
- **Snapshot tiers clean up after themselves** (DGX Spark `SNAP_DIR` / `DS_SNAP_DIR`, Mac `SPILL_DIR`). Replies are
  unchanged; only which files stay on disk changes. The defaults:
  - `SNAP_TTL_H` (24): an entry not used for this many hours is removed, at start and every `SNAP_SWEEP_S` (300 s)
    while the server runs, through the tier's own accounting. Pinned entries (DGX Spark: at least `SNAP_PIN_MIN`
    tokens; Mac: named contexts and sessions) follow `SNAP_PIN_TTL_H` (0: never by age). A hit touches the entry's
    file, so the age survives a restart. Opt out: `SNAP_TTL_H=0`.
  - `SNAP_FOREIGN_DAYS` (7): at start, files the engine cannot use are removed once idle that long, logged with their
    count and size: on the DGX Spark another build's or configuration's `.fntier` files, this rank's unreadable
    `.dstier` files and leftover `.tmp` files (until now kept forever and not counted against `DISK_SNAP_GB`); on the
    Mac other ports' stopped SSD tiers beside `SPILL_DIR` (`spill-*`, owner marker present, lock free). Opt out:
    `SNAP_FOREIGN_DAYS=0`.

### Fixed
- **`nc_server` could crash on its first request** (Mac): the `NC_HEAT` thread looked its kernel up in the pipeline maps, which have no
  lock, while the first steps were filling them. It now gets the pipeline before the thread starts.
- `run.sh` for NemoChonk sizes that do not fit the GPU budget stopped with `bad pattern:  (*` instead of saying how much is needed and
  what to lower.
- **NemoChonk tool calls never completed** (Mac and DGX Spark): the reply parser closed a call at the text of `</s>`, which the
  server never passes on, so every call came back as `inferd.incomplete_tool_call` with no `tool_calls`, and a streamed call's
  arguments lacked their closing brace. The last call of a reply is now complete when its arguments are whole JSON. The text
  `</s>` or `[TOOL_CALLS]` inside an argument no longer ends the call.
- **NemoChonk under `ignore_eos`**: the end-of-reply token comes mid-reply there, and its text `</s>` would have reached the answer
  with the fix above. The front end leaves that token (the eos id, not the text) out of the reply, as 0.8.2 did; a `</s>` the model
  writes as ordinary tokens stays.
- **NemoChonk with `tool_choice` `required` or a named function**: the reply was opened in Qwen's tool markup, which the model does
  not know, so it often answered without a call. It now opens in Mistral's (`[TOOL_CALLS]name[ARGS]`).
- **Optional string arguments of tool calls became numbers** (Mac front end, every model with Qwen or GLM tool markup): only
  `"type": "string"` was taken as a string, so an `Optional[str]` (`anyOf` string or null), a type list, an `enum` of strings or a
  `$ref` got its text parsed as JSON: "123" arrived as 123, "1.10" as 1.1, a JSON text as an object. The value is now one of the
  types the schema allows, and stays text when that may be a string. Parameters with one plain type are unchanged.
- **The same on the DGX Spark's own front end** (`backends/cuda/engine/frontend/serve.py`, every Spark model except NemoChonk):
  an `Optional[str]`, a type list, an `enum` of strings or a `$ref` had its text parsed as JSON. It now reads the schema as the
  Mac front end does; a parameter with one plain type is parsed as before.
- **NemoChonk refused strict JSON schemas** (HTTP 400, "not supported by nc_server yet"): `response_format` `json_schema` with
  `strict: true` now takes the instruct, validate and retry path of schemas that are not strict. `json_constrained` in the reply says
  that decoding was not constrained, and `"constrained": true` still gets the error.
- **NemoChonk conversations with several images were refused**: the default size limit of a request line counted text only (64 MiB up
  to 786k tokens of context), while an image token is an 8 KB row and every turn sends all images again. The default now leaves room for
  131,072 image tokens (`INFERD_MAX_LINE_MIB`, `INFERD_INBOX_MIB` as before).
- **A Mac release built on a newer macOS 27 no longer starts on an older one, where its kernels can't load** (0.8.2, built on 27.3, on
  27.2.1): `BUILD-INFO` now names the oldest macOS the build may start on (`macos_min`, by default the build host's version;
  `MACOS_MIN=27.N tools/package.sh` once the gates have passed on that version), and `install.sh` and `run.sh` refuse an older system and
  say what to do. Only the major version was compared before.
- **Mac SSD tier on a nearly full disk** (IDEAS #170): the quota is now at most `SPILL_FREE_PCT` (50) of the volume's
  free space less `SPILL_FREE_FLOOR_GIB` (4) at start, never above `SPILL_GIB`, logged when it is lowered; a quota
  too small for one 2k-token context turns the tier off. A server stopped with SIGTERM / SIGINT now removes its
  non-persistent tier's files (the shutdown path skipped that, so every stopped server left them behind: 3.0 GiB on a
  test machine with 5.3 GiB free, and the next test failed on a full disk).

## [0.8.2] - 2026-12-24

Faster prefill (the prompt pass, before the first token) for the tier-1 models on the DGX Spark and the Mac, and
random seeds for requests that give none. Every default below is exact: either byte-identical to 0.8.1 (marked "same
bits") or, where a step size or a summation order changes, passed through the many-position KL gate against the bf16
reference in the same way as any reorder (marked "D16"). Replies under a D16 change differ from 0.8.1 at the same
seed on the prompts it touches; how to opt out is given beside each one. Speed figures are served (through the front
end) from the release files at their defaults, exact preset, single user unless stated: medians of two fresh servers
per release, run alternately against 0.8.1, two requests each (one for the figures beside decoding agents). Figures
marked "GPU-only engine timing" were measured on the engine alone, without the front end, and are not served numbers.

### Changed
- **Seeds:** a request without `seed` now draws a random seed per server process. Until 0.8.1 the Mac core (and the
  DGX Spark NemoChonk server, which links it) derived it from the request id, and ids restart with the server, so a
  fresh server repeated the previous one's "random" replies. Every request logs its effective seed on stderr
  (`req <id> seed <s> (given|generated)`), and sending that value back as `seed` replays the request. Requests that
  give a seed are unchanged.
- **Qwen4-35B-A3B, DGX Spark (FP8 exact) prefill:**
  - Prompt step sizes (D16; `run.sh`): a prompt with nobody decoding runs in steps of up to 8,192 rows
    (`PREFILL_SOLO`), a prompt beside decoders in steps of 2,048 (`PREFILL_BUSY`), and a step may finish a prompt whose
    remainder is at most 128 rows over its budget (`PREFILL_TAIL`, also the default for DeepSeek and Glimmer on the
    DGX Spark). A lone 4,177-token prompt runs as one step instead of 2,048 + 2,048 + 81. Opt out: `PREFILL_SOLO=0
    PREFILL_BUSY=1024 PREFILL_TAIL=0`.
  - Same bits: the QSA sparse-attention selection on 16-token tiles with a warp-aggregated select (`QSA_TILE` 16,
    `QSA_SEL_WAGG` 1), the fused hyper-connection mix (`HC_FUSE`, also Flash-Next) and the fused MoE weight swizzle
    (`Q4_M2_QSW`).
  - Measured, 0.8.1 -> 0.8.2: 4k 3,799 -> 4,040 tok/s, 16k 3,677 -> 4,237, 32k 3,487 -> 4,031, 60k 3,250 -> 3,776; a
    32k prompt's first token 9.2 -> 8.0 s alone and 11.3 -> 9.6 s beside 8 decoding agents.
  - **The cost, stated plainly:** while a long prompt prefills beside them, decoding agents now wait longer between
    tokens, because each prefill step is 2,048 rows instead of 1,024: the decoders' p99 gap beside a 32k prompt rose
    from 384 to 632 ms (their total tok/s level: 157.8 -> 157.6). `PREFILL_BUSY=1024` restores 0.8.1's spacing.
- **NemoChonk-Nano, DGX Spark prefill** (same bits: logits and served replies byte-identical to 0.8.1): the gated
  delta scan staged over 2 blocks (`NC_GDP_STAGE` 2), 128-pair expert tiles (`NC_XMMA_MT` 8), a parallel MoE pair plan,
  the indexer scores in one fused pass, fused activation and write-back epilogues (`NC_XMMA_ACT`, `NC_WR_FUSE`); and
  `run_nc.sh` prefills 1,024 rows a step beside decoders (`PREFILL_ROWS`, was 512; served replies identical). Measured,
  0.8.1 -> 0.8.2: 4k 1,640 -> 2,403 tok/s, 16k 1,510 -> 2,405, 32k 1,377 -> 2,312, 128k 889 -> 1,700; a 32k prompt's
  first token 23.3 -> 13.9 s alone and 32.0 -> 18.4 s beside 6 decoding agents. Cost: beside a long prompt the
  decoders' p99 gap is 626 ms against 583 ms in 0.8.1 (`PREFILL_ROWS=512` restores 0.8.1's steps).
- **Muse Glimmer 1.5, DGX Spark prefill:** global-layer attention on 8-token tiles (`GL_TC_TOK` 8, same bits, 1.46x
  faster attention at 128k, GPU-only engine timing) and sliding layers on the same tiles with 32-key tiles and 2 blocks
  an SM (`t8m2`: a summation reorder, KL gate PASS at 1k and 8k). Served exact prefill, 0.8.1 -> 0.8.2: 4k 1,207 ->
  1,267 tok/s, 32k 1,148 -> 1,229, 120k 947 -> 1,063 (a 120k prompt's first token 126.9 -> 113.1 s).
  `GL_TC_SLIDE=0 GL_TC_KT=64 GL_TC_MINB=1 GL_TC_TOK=16` restores 0.8.1's attention exactly.
- **Qwen4-35B-A3B, Mac (GGUF experts, native path)** (same bits): 32-row expert tiles with 16 or fewer live rows run
  16-row matmuls, 64-row tiles likewise, and rows are read in place instead of gathered (`GG_LIVE`, `GG_LIVE64` 16,
  `GG_NOGATHER`); experts with 64 rows or more take 64-row tiles. These kernels serve the native GGUF path, which
  `run.sh` uses by default only on 32 GB Macs; Macs with 64 GB or more convert a GGUF at load and are unchanged (served
  on a 64 GB Mac mini M5 Pro, UD-IQ4_XS: 4k 2,762 -> 2,759 tok/s, 32k 2,411 -> 2,439). GPU-only engine timing with the
  native path forced, 4k / 16k: `GG_LIVE` +2.6-2.9% on a Mac mini M6 and +3-5% on an M5 Pro, then `GG_LIVE64` +
  `GG_NOGATHER` a further +7.5-7.8% (M6) and +9.5-11.3% (M5 Pro).
- **Qwen4-35B-A3B, 32 GB Macs:** a one-agent start prefills in 2,048-row steps (was 1,024; D16 PASS in bf16 and
  8-bit KV). `PREFILL_STEP=1024` opts out. With the GGUF expert kernels above, served prefill on a 32 GB Mac mini M6
  (UD-IQ4_XS): 4k 1,297 -> 1,530 tok/s (+17.9%), 16k 1,231 -> 1,426 (+15.9%), 32k 1,147 -> 1,305 (+13.7%).
  A DFlash2 drafter whose context pool would not leave KV for the agents is dropped at start (logged), as
  `--draft none`.
- **DeepSeek V4.1 Flash 1214, Mac** (same bits): on the 256 GB form (EXL3 expert pack) the expert GEMMs read
  activations straight from device memory (`DS_X3_XDEV`) and the gate / up / SwiGLU / down transforms are fused
  (`DS_X3_GLU`); below 448 GB `run.sh` uses 4,096-row prompt chunks (`DS_STEP`, was 2,048; +1.7 GiB). 256 GB Mac
  Studio, served prefill with all three: 8k 1,670 -> 2,112 tok/s (+26.5%), 32k 2,012 -> 2,845 (+41.4%), 128k 2,082 ->
  3,040 (+46.0%); a 128k prompt's first token 63.1 -> 43.2 s.
- **NemoChonk-Nano and -Flash, Mac** (same bits): a blocked gated-delta scan (`NC_GDP_BLK` 108), 4 heads sharing each
  selected K / V row in sparse attention (`NC_SEL_HG` 4), and on Macs with 192 GB or more 8,192-row steps on an idle
  server (`NC_PF_IDLE` auto; about 5.7 GiB). 512 GB Mac Studio, served prefill: Nano 4k 3,320 -> 3,726 tok/s, 16k
  3,198 -> 3,844, 32k 2,980 -> 3,567, 128k 2,086 -> 2,455; Flash 8k 1,164 -> 1,408, 32k 1,081 -> 1,306, 128k 805 ->
  936.
- `fast` preset, Qwen4-35B-A3B only: W8A8 prefill GEMMs on its 8-bit dense linears (`QA8_W8`; passes the D10 KL gate),
  +7-8% prefill on the M6 and M5 Pro (GPU-only engine timing). Exact is unchanged.

### Added
- DGX Spark, NemoChonk-Nano: `NC_ATTN_TC` (opt-in 1-3, bf16 KV only): prefill attention on the tensor cores, +14% at
  8k-32k (GPU-only engine timing). It does not pass the D10 KL gate, so it is in no preset.
- Mac, NemoChonk: `NC_IX_MM` (opt-in): the DSA indexer scores on the tensor units, +13-15% Mac Studio prefill (GPU-only
  engine timing); it fails
  the D16 gate at 32k, so it is in no preset.
- DGX Spark, Glimmer: `GL_FP4_PREFILL=7` (opt-in, fast prefill: per-row FP4 activations with the output projection
  exact), documented in docs/SPARK.md.
- `STEP_LOG=1` (DGX Spark, diagnostic): one stderr line per scheduler step; `BENCH_TOKS=<file>` and `CHECK_CHUNKS` for
  the check tools.

### Fixed
- DGX Spark, Qwen4-35B-A3B: a prefill step of 8,192 rows or more computed wrong expert activations with no error (the
  SwiGLU launch's grid of rows x 8 experts passed CUDA's 65,535 limit, the launch failed unchecked and stale values were
  used). 0.8.1's default steps never reached it; `PREFILL_STEP` / `PREFILL_SOLO` at 8,192+ did. The kernels now split
  the grid, and the forward pass stops with an error on any pending launch failure instead of serving output from it.
- Mac: a step with more rows than the model's scratch was sized for now stops with an error instead of overrunning it,
  and `PREFILL_MIN` is clamped to the prompt budget the model was sized for (no default reached it; same bits).
- The embeds decoder no longer calls `memcpy` with a null pointer on an empty payload (undefined behaviour, caught by
  UBSan in CI; same bits).

### Known issues
- Muse Glimmer (Mac and DGX Spark): the front end still takes no decode snapshots, so a follow-up after a reply of 16+
  tokens re-prefills that reply (0.8.1's notes said this would be fixed in this release; it is not).

## [0.8.1] - 2026-12-19

Faster prefill and decode for the three main models (NemoChonk-Nano, DeepSeek V4.1 Flash 1214, Qwen4-35B-A3B) on the Mac
and the DGX Spark, NemoChonk on the DGX Spark from the release files, and NemoChonk-Flash on a 512 GB Mac Studio.
Every speed figure below is served (ctxbench or quick64 through the server), exact preset, two runs or more.

**DGX Spark tarball updated 2026-12-21:** adds Muse Glimmer 1.5 30B on the DGX Spark (Meta's NVFP4 weights with
Meta's DFlash2 assistant drafter and token-tree verify, images and tool calls; `MODEL=glimmer ./run.sh`, see
[docs/SPARK.md](docs/SPARK.md)). The other models are unchanged in source and were re-gated on the new tarball. Old
sha256 `8ddb639ecc041457154e9d97c15145c80394fcb036b29d136e354106c426f988`, new sha256
`4410e93f014a780fb3f60966a5da7c471e5fe0ed12f1ac2f118d3b0c5882ed00`. The Mac tarball is unchanged. Known issue: the
front end takes no decode snapshots for Glimmer (Mac and Spark), so a follow-up after a reply of 16+ tokens re-prefills
that reply; fixed in the next release.

### Added
- **`thinking_budget`** (chat, opt-in; top level or under `"inferd"`): caps a thinking reply's reasoning. `N > 0` allows
  N thinking tokens, `N < 0` cuts |N| tokens before the request's end (min of the model's context, prompt + `max_tokens`
  and `max_context`), `"2k"` / `"-2k"` accepted, 0 or absent is off and leaves the request unchanged. At the cut the
  engine appends a bridge sentence and the model's end-of-thinking token to the same sequence (no re-prefill) and the
  model answers; the cut always leaves `INFERD_THINKING_ANSWER_MIN` (1,024) tokens for the answer. Reported in
  `usage.completion_tokens_details.reasoning_tokens` and `inferd.thinking_budget`. Mac (Qwen4-35B-A3B, DeepSeek V4.1,
  NemoChonk) and DGX Spark (Qwen4-35B-A3B, DeepSeek V4.1, NemoChonk). Measured on HLE-lite: Qwen4-35B-A3B low, 64k,
  budget 32k: 76 / 173 against 68 (p 0.008) with 36% fewer tokens; NemoChonk max, 128k, budget 32k: 95 against 91 (not
  significant), 36% fewer tokens. On the Mac a budgeted request decodes on the host sampler (no drafter gain for that
  stream); budgets under ~8k cost accuracy. [docs/API-COMPAT.md](docs/API-COMPAT.md#thinking-budget).
- Mac, **Muse Glimmer 1.5** (`Avifenesh/Muse-Glimmer-1.5-30B-INT4-MLX` at 8eda84af, with Meta's DFlash2 drafter
  `meta-models/Muse-Glimmer-1.5-30B-assistant` via `--draft`), served as `muse-glimmer-1.5-30b`: the front end reads its
  ATEM channels (`to=self` is reasoning, `to=user` / commentary is content, `to=<tool>` becomes `tool_calls`, streamed
  per call), maps
  `reasoning_effort` onto the template's low / medium / high / xhigh (default medium, `INFERD_GLIMMER_EFFORT`), and
  thinking off (`enable_thinking: false` or effort none / off) opens the reply on the user channel at effort low (ours, not
  a Meta mode). Images with the 1.5 tower's row-major patch positions (`use_ij_pos_encoding`). Runs on 32 GB Macs:
  on a Mac mini M6 (25 GiB GPU budget) the INT4 build leaves ~140k tokens of KV (about 8 agents at 16k), or ~105k with the
  drafter.
  Muse Glimmer 1.5: Meta's DFlash2 assistant drafter is supported and opt-in (`--draft <dir>`). Its verify blocks (16
  query heads per KV head, head_dim 128, sliding-window layers) run on the tiled neural-accelerator attention kernel:
  verify is now ~1.4x a decode step at 16k (3.2x on the scalar kernel it replaced during 0.8.1 testing). Against that
  kernel, drafted decode is about 2x faster for one stream (code 4k-32k 2.2-2.3x, prose 16k-32k 1.9-2.1x) and about
  2.4x in aggregate at 16 streams (decode phase), and drafted prose now beats plain decode (56 against 42 tok/s at
  16k). Mac Studio M5 Ultra (512 GB for 16 streams), exact preset, Avifenesh INT4, Meta's assistant drafter, ctxbench
  with 512-token replies, 2 reps; single-stream decode timed server-side; 16-stream figure is ctxbench's decode-phase
  aggregate. Decode without a drafter is unchanged. `WXA16_TILED=2` (opt-in, passes the KL gate under exact) moves the
  linears to the tile-major route: faster drafted decode, at about 11% slower decode without a drafter, so it is not
  the default.
- Mac, **NemoChonk-Flash-422B-A24B** (`mistralai/NemoChonk-Flash-422B-A24B-Preview` at 418b84aa) on a Mac Studio with
  512 GB: `./install.sh --model nemochonk-flash`, `run.sh start --model nemochonk-flash` (or its checkpoint folder). The
  start is sized to the Metal budget from a fit of 20 measured starts (64 agents x 64k by default, about 314 GiB with
  the vision tower); Macs under 512 GB are refused (`--over-budget` overrides). Images, and MTP drafting at depth 1
  for up to 4 agents. Its logits match an independent fp32 implementation at the bf16 floor (KL 0.0009, 1,900-token
  panel).
- NemoChonk-Nano: `NC_KEEPALIVE_S` (default 30): the engine sends a keepalive event every 30 s while a long prompt
  prefills, so the front end no longer gives up on a ~500k-token cold prompt; `run_nc.sh` passes
  `INFERD_EVENT_TIMEOUT` through to the front end.
- DeepSeek: `DS_STEP` in `run.sh` sets the prompt chunk (default 2,048, or 4,096 where the Engram tables are resident);
  `DS_CONE_SHRINK` on the DGX Spark (opt-in, byte-identical; not yet a default there).
- `MTP_CTX_SKIP=2` (opt-in diagnostic): the Qwen4 MTP head skips its context pass on prompt steps (+4-12% prefill on a
  32 GB Mac mini M6, -2-3% decode).

### Changed
- The release gate's reference prompts (`ref_logits.py`) come from a frozen corpus (`gate/refs/corpus/`: 0.7.8's three
  docs and its `serve.py`, byte for byte), in a checkout and in a release file alike. 0.8.0's gate read the live docs,
  so a docs edit changed its prompts. Replies and engine bits are unchanged.
- **NemoChonk-Nano, DGX Spark prefill** (same bits: logits and served replies byte-identical to 0.8.0's kernels):
  expert matmul tiles share one dequantised weight slice across 4 row groups with register prefetch, the DSA indexer
  scores 16 rows a tile and finds its top-k threshold by radix select, and a server with nobody decoding prefills
  2,048 rows a step (`NC_PF_IDLE`). Single user, 1 x 135k server: 8k 1,124 -> 1,544 tok/s (+37%), 32k 1,024 -> 1,372
  (+34%), 128k 554 -> 898 (+62%); decode unchanged; prefill tokens per joule +40-75%.
- **NemoChonk-Nano, Mac prefill** (same bits): the idle-server 2,048-row steps, the radix top-k and the tiled indexer:
  8k 2,832 -> 3,470 tok/s (+22%), 32k 2,567 -> 3,130 (+22%), 128k 1,842 -> 2,217 (+20%) on a Mac Studio.
- NemoChonk-Nano (Mac and DGX Spark): a short or resumed prompt (<= `NC_PF_SHORT`, 32,768 tokens left) now goes ahead
  of another client's long cold prefill, which keeps `NC_PF_FLOOR` (128) rows a step. A pack question beside an 8.9k
  cold prefill: 7.5 -> 1.3 s (DGX Spark), 2.65 -> 1.67 s (Mac). Single-request replies are unchanged.
- **DeepSeek V4.1 Flash 1214, Mac:** the exact prefill skips rows of the last layers that no output needs
  (`DS_CONE_SHRINK`, same bits); context-copy drafts beside DSpark (`DS_COPY_DRAFT` 7, `DS_COPY_POLICY` 1, gated tails
  `DS_COPY_HYBRID` 2: drafted replies identical to plain decoding, 47 of 47); on a 512 GB Mac Studio the 4-bit Engram
  tables stay in memory (`DS_ENGRAM_RESIDENT=1`) with 4,096-row prompt chunks. 512 GB Studio: prefill 4k ~1,834 ->
  ~2,860 tok/s, 16k ~3,063 -> ~3,860, 32k ~3,443 -> ~4,070; quick64 1 x 16k 100.1 -> 126.2 tok/s (+26%), 4 x 16k
  144.3 -> 182.3 (+26%), 16 and 64 agents level or better. The 256 GB Studio gets the row skipping and the copy drafts:
  prefill +13% at 4k (+3-4% at 16-32k), one agent +12% and four agents +22% on quick64 x 16k.
- **Qwen4-35B-A3B, Mac:**
  - GGUF experts on the native path prefill in larger tiles (same bits): +7-10% prefill on a 32 GB Mac mini M6.
  - On NAX GPUs under 40 cores the Qwen4 MTP head drafts 1 token deep (`MTP_K` 1), and it is the default drafter for
    1-4 agents on a 64 GB Mac mini M5 Pro and 1-2 agents on a 32 GB Mac mini M6: single-user prose decode +23% (M5 Pro)
    and +35% (M6); 2 agents x 4k +10% (M5 Pro) and +13% (M6). Drafted replies can differ from 0.8.0 at near-ties only;
    plain (`--draft none`) replies are unchanged.
  - The MTP head's rollback tapes are sized for the verify rows a step can carry (`MTP_TAPES`, same bits): about 1 GiB
    less memory at 1,024-row steps, so 1-2 agent MTP starts keep it as KV.
  - Start sizing: a 32 GB Mac mini M6 now starts and serves 16 agents x 4k (0.8.0 could not start it;
    with bf16 KV 4-6 of them decode at a time and the rest queue); on a 64 GB M5 Pro a start without
    `--agent-context` keeps the DFlash2 drafter when it leaves one agent's context of KV: 64 agents x 4k 468-472 ->
    713-750 tok/s.
- **Qwen4-35B-A3B, DGX Spark:** the QSA indexer scores run on a rows x blocks grid (`QSA_SPLIT`, same bits): 16k decode
  +3-4.5% (NVFP4 fast) and +3% (FP8 exact).
- Packaging: a computed completeness check of both release stagings (`tools/pkg_check.py`; it would have caught 0.8.0's
  missing `vision.py`); the CUDA build rebuilds by content and stops on a failed compile; 16 front-end and `run.sh`
  settings are registered knobs (no more unknown-knob warnings).
- One list of host tests (`tools/host_tests.txt`) for `build.sh`, `release_gate.sh`, `package.sh` and CI, which runs
  it under ASan and UBSan.
- NemoChonk-Nano (Mac and DGX Spark): a leading system prompt of 4,096 tokens or more gets a state snapshot at its
  end (`NC_SNAP_SYS`, default 4096; 0 turns it off), so a document pack warmed once now speeds up every later
  question with the same system prompt (0.8.0 reused nothing across questions). No snapshot is taken where the chunk
  ending at the system prompt would be under 17 rows. Replies are byte-identical to 0.8.0 unless 0.8.0's own last
  chunk there was under 17 rows; that case passes the many-position KL gate in bf16 and 8-bit KV on both platforms.

### Fixed
- Mac, Muse Glimmer from Meta's own bf16 release (HF layout, `meta-models/Muse-Glimmer-1.5-30B`): it loaded with no error and
  served wrong output (every norm offset twice). It now loads with renames only and answers correctly; the INT4 MLX build
  remains the supported Glimmer build.
- Mac, Gemma-4 from Google's own Hugging Face folder (e.g. `google/gemma-4-31b-it`): the same double norm offset made it
  serve wrong output with no error; it now loads with renames only. MLX conversions were not affected.
- Mac: a checkpoint loaded by the dense / Qwen3.5-family loader (Qwen3.5-3.8, Qwen4, Muse Glimmer, Gemma-4) with no
  `lm_head` whose config says `tie_word_embeddings: false` is refused instead of silently tied to the embedding (it
  served garbage); a root-level `lm_head.*` beside `language_model.*` is accepted.
- DGX Spark: a request repeating an image the engine no longer held could stop the server.
- DGX Spark, NemoChonk-Nano: the engine no longer stops when its front end goes away in the middle of a reply (a
  SIGPIPE on Linux).
- DGX Spark: the engine's JSON parser rejects malformed input (unterminated strings and escapes, bad numbers or
  literals, excessive nesting) instead of reading past it.
- DGX Spark front end (Qwen4-35B-A3B, Flash-Next, DeepSeek): `tool_choice: "none"` now leaves tool-call markup as
  text instead of returning `tool_calls`, and `parallel_tool_calls: false` returns the first call only, as on the Mac;
  0.8.0 ignored both. `parallel_tool_calls` must be true or false (400 otherwise, as on the Mac). Requests without these
  fields are unchanged (served replies identical to 0.8.0).
- Elastic KV (`ELASTIC_KV=1`): every grow and reclaim of shared KV memory is also written to the engine log, so the
  events after the last `/v1/memory` sample survive a hang (issue #24).
- Docs: the 1,135-1,142 GB/s memory bandwidth figure is the 256 GB Mac Studio's peak; a single short `./micro bw` run
  often reads far lower, and the 512 GB model peaks near 1,000-1,017 GB/s (issue #9).
- DGX Spark, NemoChonk-Nano: images from the release file. 0.8.0's Spark tarball left `vision.py` out of
  `engine/frontend_nc` (the torch tower reads its preprocessing from it), so the tower never loaded and image requests
  returned 503; text was unaffected.
- DGX Spark, NemoChonk-Nano: the first `MODEL=nc ./run.sh` for a checkpoint stopped with "nc: could not build the
  view" (`nc_hfview.py` counted the value after `--template` as a positional argument). `--template=<path>` works too.

## [0.8.0] - 2026-12-18

Mistral's NemoChonk-Nano-95B-A7B on the Mac and the DGX Spark, document packs with images, and prompt snapshots on disk
for every Spark model.

### Added
- **NemoChonk-Nano-95B-A7B** (`mistralai/NemoChonk-Nano-95B-A7B-Preview` at 9cd610c3, "Mistral 5 Nano", the official
  checkpoint: MXFP4 routed experts, bf16 elsewhere) **on the Mac and the DGX Spark**: its own engine (`nc_server`:
  gated delta product, wide residual, DSA sparse attention, latent MoE), images (the Pixtral-style tower in f32),
  MTP drafting at depth 1 for up to 4 requests, tool calls and reasoning. Mac: `run.sh start --model nemochonk`
  (`./install.sh --model nemochonk` fetches it), sized to the Metal budget; it needs a Mac with at least 96 GB.
  DGX Spark: `MODEL=nc engine/run.sh` (the same front end, the tower in torch). Quality: many-position KL against
  llama.cpp's reference (bf16 as stored plus the checkpoint's own MXFP4 experts) 0.00073 on the Mac and 0.00070 on the
  Spark, at the floor between our own prefill and decode paths (0.00075 / 0.00072); greedy drafted replies are
  identical to plain ones. `fast` is the same as `exact` for this model: its 8-bit KV and indexer-key options
  (`NC_KV8`, `NC_IXQ`) are KV-capacity opt-ins, with their KL in docs/KNOBS.md. The "thinking off" mode is ours
  (an empty `[THINK][/THINK]` opening the reply), not a Mistral setting; Mistral's lowest setting is effort `low`.
  Licence: the Mistral 5 Ecosystem Open-Weight License (modified MIT); check it before serving the model to others.
- Mac and Spark: **document packs with images.** Images the engine already holds are not sent again (`embeds_skip`;
  `INFERD_LAZY_EMBEDS=0` turns it off): a pack of 39 figure sheets re-sent with every question no longer ships ~240 MB
  of image rows, and on a Mac Studio the first token of a question on a 268k-token image pack comes after ~0.6 s
  instead of ~3.7 s. A request whose image prefix was evicted is refused before its first event and resent whole by
  the front end; on the Mac the prefix it resumed from is pinned until it finishes.
- Mac, DeepSeek V4.1 Flash: image features cached by image identity (`INFERD_VISION_FEATURE_CACHE_MIB`, 1024), and
  a request whose images are all cached skips decoding them. A 59-sheet pack spent ~101 s in the vision tower on every
  question before.
- Mac, Qwen4-35B-A3B: NVIDIA ModelOpt NVFP4 checkpoints (`nvidia/Qwen4-35B-A3B-NVFP4`, RadixArk's) load natively, the
  routed experts in their own NVFP4 blocks and the n-gram table in FP8; and Basalt packs (`.basalt`) are read as a
  Qwen4 GGUF (supported, not a default: the Unsloth UD-IQ4_XS GGUF stays the recommended Mac build). KL against bf16
  on our panel: 0.0269 (the UD-IQ4_XS GGUF: 0.0270).
- DGX Spark, Flash-Next and Qwen4-35B-A3B: **prompt snapshots on disk** (`SNAP_DIR`, `DISK_SNAP_GB`, `HOST_SNAP_GB`,
  `TIER_MIN`, `TIER_WT`), the snapshot tier DeepSeek had: a knowledge pack or a long system prompt survives eviction
  and restarts and is restored instead of prefilled. Off unless `SNAP_DIR` or `HOST_SNAP_GB` is set. Snapshots stream
  through one pinned buffer (`TIER_BUF_MB`, 32) and restores read ahead (`TIER_READ_DEPTH`, 4; `O_DIRECT` unless
  `TIER_DIRECT=0`): a 203k-token Qwen4 snapshot restores in well under a second instead of 3.2 s. A snapshot an
  existing entry already covers to within `TIER_SPILL_NEW` (4096) tokens is not written again.
- DGX Spark: `SNAP_PIN_MIN` (tokens, default 0 = off): prefix snapshots at least this long are evicted last, so a
  knowledge pack stays on the GPU beside many agents.
- DGX Spark: `PREFIX_WAIT_MIN` (tokens, default 0 = off): a waiting request whose prompt starts with a snapshot point
  that a running request is still prefilling waits for that snapshot, so a cold fan-out (one document, N sub-agents)
  prefills the document once instead of N times.

### Changed
- Both front ends: **snapshot hints** at the end of the last leading system block (Qwen4's template opens with its own
  one-line system block, so a pack's system prompt got no snapshot and every pack question re-prefilled it), and, for
  image prompts and for prefixes of 4,096 tokens or more, at the start of the final turn. Replies are unchanged (served
  references against 0.7.8).
- Mac, DeepSeek V4.1 Flash: DSpark's automatic depth no longer stays at zero drafts. Once a request's first rounds
  priced k = 0 best, that request and every later one on the same server decoded at plain speed (on a Mac Studio
  512 GB, 1214 oQ4e: ~47 tok/s instead of 85-91, and drafting while sampling never proposed a draft). A new request
  now starts at the first depth again, and while the pick is 0 every 8th round drafts, so acceptance keeps being
  measured. Greedy replies are unchanged.
- Mac, Qwen4-35B-A3B NVFP4: routed-expert rows without the 16-byte row header (type 101, `NVFP4_ROWHDR=0`, the default):
  0.47 GiB less GPU memory, the same bits.
- DGX Spark, Qwen-family vision (Qwen4-35B-A3B, Flash-Next): the tower runs in batches of at most
  `VISION_TOWER_PATCHES` patch rows (32768; 0 = one batch) and the CUDA cache is emptied after each request's tower
  work, so an image pack no longer keeps ~9 GiB of tower activations reserved.
- DGX Spark, DeepSeek V4.1 Flash: the disk tier streams through one staging buffer (`TIER_CHUNK_MB`, 32; `TIER_STREAM=0`
  restores the old path) instead of holding a whole snapshot (585 MiB at 190k tokens, ~1.2 GiB with its page cache) in
  host memory; end-of-turn snapshots are no longer written through (`DS_TIER_WT_END=1` restores); a prefix restored
  from the tier is kept on the GPU, so the next question on the same pack does not read it from disk again.

### Fixed
- DGX Spark: a missing or unreadable disk-tier file (deleted, truncated, a disk error) is now a cache miss: the entry
  is dropped, the reason logged, and the prompt prefilled. It stopped the server before. DeepSeek on two Sparks: both
  ranks agree on the miss, so the pair stays in step.
- DGX Spark run.sh: the front-end container receives the documented memory and request limits
  (`INFERD_MAX_PREPROCESS`, `INFERD_PREPROCESS_WAIT`, `INFERD_MAX_INFLIGHT`, `INFERD_MAX_INFLIGHT_MB`,
  `MALLOC_ARENA_MAX`, `MALLOC_TRIM_THRESHOLD_`, `INFERD_IMAGE_MAX_COUNT`, `INFERD_IMAGE_REQ_BYTES`,
  `INFERD_IMAGE_REQ_PIXELS`, `INFERD_MAX_BODY_MB`, `INFERD_MAX_PROMPT_CHARS`, `INFERD_MAX_PROMPT_TOKENS`); they never
  reached it.
- DGX Spark run.sh: a `SNAP` path containing `..` no longer breaks the front end's tokenizer mount; the disk tier
  creates its directory's parents.

### Known issues
- DGX Spark disk tier: entries are signed with the engine binary (FN) or not at all (DeepSeek). Moving a Flash-Next or
  Qwen4 server to 0.8.0 makes it ignore the snapshots an older build wrote (the packs are prefilled once again);
  DeepSeek entries are not checked against the build that wrote them, so clear `DS_SNAP_DIR` when moving a DeepSeek
  server to a build whose numerics differ.
- DGX Spark: checkpoint pages can stay in the page cache after a model loads, so `MemAvailable` overstates what the
  GPU can still allocate by up to ~8 GiB (Flash-Next).
- Mac, DeepSeek V4.1 Flash: a snapshot at the last user turn of an image prompt (`DS_MID_SNAP=1`) lets other
  questions on an image pack resume there, but it changes that prompt's bits and has no many-position KL yet, so it is
  off by default.
- DeepSeek V4.1 on the Mac does not support structured output (`response_format` json_schema returns 400).

## [0.7.8] - 2026-12-16

DeepSeek V4.1 Flash 1214 on a 256 GB Mac Studio, faster DeepSeek on the Mac from 4 to 64 agents, and Qwen4-35B-A3B
fixes for 32 GB and 64 GB Macs.

### Added
- Mac, DeepSeek V4.1 Flash 1214 **on a Mac Studio M5 Ultra 256 GB.** The routed experts come from
  `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw` (EXL3, 2.5-3 bits; new Metal trellis kernels), the rest of the
  model from `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp`, and the Engram tables from the 1214 release's own FP8
  shards 47-48, read from disk. `run.sh start --model <the 1214 oQ4e>` finds the EXL3 pack and the Engram folder by
  itself on a Mac under 512 GB (put the 189 GiB of Engram shards on the internal SSD: a USB drive is too slow for their
  random reads) and says what is missing. Quality: KL against the 1214 release on our 28,672-position panel 0.0577 (the
  pack itself, measured the same way: 0.0570); against the same weights in our reference, 1.48e-3 (the oQ4e on a
  512 GB Mac: 1.33e-3). Images, tools, reasoning and streaming work. Speed, quick64 16k, exact: 1 agent 36.2 tok/s,
  64 agents 114.7 tok/s (0.53 tokens per joule); the trellis decode makes it slower than the 4-bit build on a 512 GB
  Studio.
- Mac, DeepSeek V4.1 Flash: `DS_ENGRAM_FP8=<dir>` reads the release's FP8 Engram tables instead of a pack's 4-bit
  ones (KL 0.023 closer to the release; opt-in on a 512 GB Mac), and affine 2/3/4/8-bit MLX routed experts load.
- Mac, DeepSeek V4.1 Flash, opt-in: context-copy drafts beside DSpark (`DS_COPY_DRAFT`; they cost single users 2-5% at
  4-16k in our tests, so they stay off by default).

### Changed
- Mac, DeepSeek V4.1 Flash, **faster with many agents**, replies byte-identical to plain decoding (served references
  at 1, 4, 8 and 16 streams): routed experts read once per step for every request that picked them (`DS_XQMV`); prompt
  chunks scheduled before decode rows (`DS_DEC_PER_PF=0`); DSpark drafts for up to 8 requests decoding together
  (`DS_DSPARK_SEQS=8`). Mac Studio M5 Ultra 512 GB, 1214 oQ4e, exact, quick64 16k (0.7.7 -> 0.7.8): 4 agents
  128.9 -> 139.3 tok/s, 16 agents 160.0 -> 175.2, 32 agents 173.7 -> 194.7, 64 agents 175.9 -> 190.1.
- Mac, DeepSeek V4.1 Flash: a follow-up turn resumes from the sequence that wrote the previous reply instead of reading
  that reply again (`DS_LIVE_REUSE=64`, at least 256 tokens saved). The reply's positions come from decode rather than
  prefill, so a follow-up's bits differ from 0.7.7's; both are exact, and decode-built positions are closer to the
  reference (KL 1.33e-3 against 2.56e-3). `DS_LIVE_REUSE=0` restores 0.7.7's behaviour.
- Mac, Qwen4-35B-A3B GGUF **on 32 GB Macs**: the routed experts are read in their stored GGUF blocks by default
  (`GGUF_NATIVE=1`), so an exact start fits with its drafter and holds about 39k tokens of context (0.7.7 could not
  start exact there; `GGUF_MID_BITS=4` was an approximation). It is also closer to bf16: KL 0.029 against 0.044
  (UD-IQ4_XS, 8,192 positions, bf16 KV and 8-bit KV). Prefill is about 26% slower than the requantised load on an M6.
- Mac, Qwen4-35B-A3B **on 48-64 GB Macs started for 32 or more agents**: the per-layer n-gram table (11.9 GiB) stays on
  the SSD (`PLE_SSD=1`, as on 32 GB Macs), leaving room for every agent's context. Mac mini M5 Pro 64 GB, UD-Q4_K_M,
  exact, quick64 64 agents x 4k: 125 -> 460 tok/s, all 64 decoding at once. Replies byte-identical; it costs about 6%
  of single-user decode, so default and single-user starts keep the table resident. `PLE_SSD=0` turns it off.
- Mac, DeepSeek V4.1 Flash: **drafting while sampling** (`DS_SPEC_SAMPLE=1`). DSpark drafts are now used for requests
  with temperature > 0 too: a draft token is accepted with the probability the sampler gives it (after temperature,
  top_k and top_p) and otherwise resampled from the rest, so outputs follow the same distribution as plain sampling
  (two-sample tests on 120 cells: no difference beyond noise), but a given seed gives a different sample than 0.7.7.
  Sampled decode on a Mac Studio M5 Ultra 512 GB, ~4k prompts: 35 tok/s -> 58-130 depending on the text. Greedy
  replies are byte-identical. `DS_SPEC_SAMPLE=0` restores plain sampling.
- Qwen4-35B-A3B on 16..39-core GPUs with neural accelerators (the 20-core M5 Pro): speculative verify steps of 3..16
  rows run their 4- / 8-bit linears on the tensor units (`WXA16_MIN` defaults to 3 there). Exact class, other bits:
  many-position KL against bf16 passes in bf16 and 8-bit KV. An 8-row verify step is 3% faster (33.6 -> 32.5 ms on
  UD-Q4_K_M) and single-user decode 1-3%. `WXA16_MIN=0` restores 0.7.7's route.
- API: a prompt the server cannot hold (over the context limit, or over the whole KV pool) is now reported as
  `context_length_exceeded` with type `invalid_request_error`, as OpenAI does: HTTP 400 for a non-streaming request,
  and the stream's error event for a streaming one.

### Fixed
- Mac, DeepSeek V4.1 Flash: a scratch-arena estimate that counted the prefill cone for every chunk in a step, and kept
  sequences that held a prefill buffer they never read again (~0.1 GiB each). Together they ran 64 agents out of GPU
  memory on a 256 GB Mac. Replies are unchanged.
- `run.sh`, Qwen4-35B-A3B: the drafter's memory guard counts an agent's context as `--agent-context` + 2,560 tokens
  but never more than `--context`. A start such as `--agents 4 --context 8192` on a 32 GB Mac assumed 16k-token
  contexts and dropped the drafter; it now keeps it.
- CHANGELOG [0.7.7] said a prompt the KV pool cannot hold is refused with "HTTP 400 `context_length_exceeded`". In
  0.7.7 it was HTTP 400 with code `engine_error` for a non-streaming request, and an error event in the stream (HTTP 200)
  for a streaming one; 0.7.8 reports it as above.

### Known issues
- DeepSeek V4.1 on the Mac does not support structured output (`response_format` json_schema returns 400).

## [0.7.7] - 2026-12-15

DeepSeek V4.1 Flash 1214 on the Mac and the DGX Spark, DeepSeek with up to 64 agents at once on two DGX Sparks, DSpark
drafts by default for DeepSeek on the Mac, and seven opt-in Qwen4-35B-A3B / Flash-Next speedups from pull
request #44 (Helder Feixas). With those knobs unset, every Qwen4-35B-A3B, Qwen3.8-Flash-Next and Qwen3.8-27B start
computes what 0.7.6 does.

### Added
- DGX Spark, DeepSeek V4.1 Flash: **the 1214 release** (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, same architecture and
  tokenizer as 1017, every weight new) through its EXL3 packs. Tested: `Mia-AiLab/DeepSeek-V4.1-Flash-1214-EXL3-v3-2.9bpw`
  (exllamav3 1.7.1), with the 1214 release's config, index, tokenizer and Engram shards 47-48 (`DS_RELEASE`). The 1214
  packs use two things the 1017 pack did not, both now supported by `ds_inferd`:
  - **half-integer EXL3 rates** (exllamav3 1.7.1: the routed experts of layers 18-25 at 2.5 bits, alternating 2- and
    3-bit trellis steps); the trellis kernels take half-bit widths, and integer packs decode exactly as before;
  - **unquantized F16 linears** beside the trellis ones (indexer.wk, engram.wkv, the compressor projections), run as an
    fp16 GEMM with fp32 accumulation;
  plus the 1214 pack's tensor names and dtypes (`markov_w1` / `markov_w2`, an F16 gate bias beside an F32 `bias_vl`,
  BF16 Engram q/k weights, an all-zero `compressor.ape`). KL against the 1214 release reference on our 24,576-position
  panel: mean 0.062, top-1 0.912 (the 1017 pack on the same panel: 0.105, 0.898). A 1214 pack takes ~1.3 GiB more
  device memory a rank than the 1017 pack at the same settings.
- Mac, DeepSeek V4.1 Flash: the 1214 release as `mlx-community/DeepSeek-V4.1-Flash-1214-oQ4e-mtp` on a Mac Studio M5
  Ultra 512 GB, images included; the 1017 oQ4e still loads. Exact preset, `bench/quick64.py`, mean of 5 runs: 8 agents
  138.5 tok/s and 16 agents 160.0, against 136.2 and 156.0 for the 1017 checkpoint.
- DGX Spark, DeepSeek V4.1 Flash on two Sparks: **many agents at once.** The engine's limits were the live and
  snapshot slots, not the KV pool: with 16 of each, agents beyond 16 re-read their whole context every turn. New knobs
  and the settings we measured are in docs/SPARK.md ("DeepSeek with many agents"):
  - `KV_MB`: the compressed KV pool in MiB (finer than `KV_GB`).
  - `DS_KV8=1`: the pool's rows in FP8 (the indexer keys stay bf16), 0.62x the bytes per page. Opt-in, and part of
    the `fast` preset (`DS_FAST=1`); `exact` keeps bf16 rows. KL against bf16 rows on the same build, 1,024
    teacher-forced positions per document: mean 0.0021 (JSON 16k), 0.0029 (code 16k), 0.0071 (prose 16k), 0.0075
    (prose 64k); top-1 agreement 94.7-98.8%, next-token loss within 0.002.
  - `DS_TIER_WT=0` (opt-in; default 1 = as before): write a snapshot to the disk tier only when it is evicted, not
    when it is taken.
  - Measured with the 1214 Mia pack, TP=2, `bench/quick64.py` 16k x 3 rounds, one run per cell, every answer
    correct and every agent decoding at once: exact with `MAX_SEQS=32 SNAPSHOTS=40` (KV_GB 2), 32 agents 267.1 tok/s
    (16 slots: 37.8); fast with `MAX_SEQS=64 SNAPSHOTS=68 KV_MB=2300`, images on, 64 agents 341.9 tok/s (16 slots: 31.3).
- `engine/tools/ds_memguard.sh` is now in the Spark tarball (docs/SPARK.md named it, but releases did not ship it).

- Mac, Flash-Next and Qwen4-35B-A3B: **seven opt-in speedups from pull request #44 by Helder Feixas (@hfeixas),
  merged with his commits and authorship.** None is a default in 0.7.7: with them all at their 0.7.7 defaults the
  engine computes what 0.7.6 does, byte for byte (Studio, M5 Pro and M6 byte legs; results/pr44-077). They become
  defaults once each passes our gate for a default on the release that turns it on (many-position KL against bf16 in
  bf16 and 8-bit KV, served references, drafted against plain decoding, measured speed per Mac class). His figures are
  from a Mac Studio M5 Ultra with Qwen4-35B-A3B oQ4e-mtp; to turn one on, set the knob in the environment or the
  config file:
  - `MOE_ROUTER_ROWS=8`: the MoE router of steps of 2-8 rows gives every row its own threadgroups (`moe_router16r`).
    The same expressions in the same order, meant to be byte-identical (it was on 0.7.3; not yet byte-compared on
    0.7.7). 3-4-row steps about 2% faster.
  - `MOE_FOLD=<rows>` (now a row count; 1 = one-row steps, as before): steps of up to that many rows on the four-launch
    MoE fold the routing into the gate/up launch (no `moe_plan`). Replies change at steps of 2 or more rows (bf16
    rounding). Qwen4-35B-A3B 90k context: 2 rows 9.38 -> 9.02 ms, 4 rows 11.29 -> 10.98.
  - `MOE_V2=15` (with `MOE_FOLD=16`): steps of 9-15 rows stay on the four-launch MoE with per-row launches.
    Qwen4-35B-A3B 12 rows 18.34 -> 16.63 ms; three sessions +5% (his served runs). Replies change at 9-15-row steps.
  - `HC_V2=8` on Flash-Next (Qwen4-35B-A3B already has it on GPUs of 40 cores or more): steps of 5-8 rows on the
    two-launch hyper-connection kernels. Flash-Next 8 rows 26.8 -> 25.4 ms. Replies change at 5-8-row steps.
    Together with the two above, in our tests on 0.7.3 (Mac Studio, Qwen4-35B-A3B UD-IQ4_XS, MTP drafter, 8 agents x
    4k): 493 -> 549 tok/s; on the M5 Pro and M6 minis the same settings were 3-4% slower, so they are meant for M5 Max /
    Ultra class GPUs.
  - `QSA_SEL_VMAX=32` and `QSA_SEL_TWO=32`: the sparse attention's top-k selection past 32k tokens (two-step, chunked)
    and past 131k (reading scores from memory). The same selections, byte-identical in our tests to 139k tokens on
    0.7.3. Qwen4-35B-A3B one stream, 3-row step at 139k: 12.5 -> 10.3 ms.
  - `QSA_SCORE_NX=1` (GPUs with neural accelerators): the indexer scores of prompt chunks on the tensor units. The
    same products summed in another order: a selection can change at fp32 ties, so prompt reading's bits change.
    Qwen4-35B-A3B served prompts: 188k tokens 30.96 -> 29.2 s, 245k 43.4 -> 40.4 s.

### Changed
- Mac, DeepSeek V4.1 Flash: **DSpark drafts by default** when the checkpoint has its MTP head (`DS_DSPARK=4`), and
  2-4 greedy requests decoding together share one verify step (`DS_DSPARK_SEQS=4`); with more decoders the server
  decodes plainly as before. Replies are byte-identical to plain decoding (served references at 1, 4 and 8
  streams). Mac Studio M5 Ultra, 1214 oQ4e, exact, quick64 16k: 1 agent 45.9 -> 96.4 tok/s, 2 agents 64.6 -> 111.4,
  4 agents 94.0 -> 128.9. `--draft none` or `DS_DSPARK=0` turns it off.
- DGX Spark, DeepSeek V4.1 Flash: draft depth is priced only from decode-only steps (`DS_MTP_PURE`, default on), and
  the logits no longer go through a full-size gather buffer (0.23 GiB less on rank 0 at 64 sequences). Replies are
  byte-identical to the previous build at 16, 32 and 64 slots, drafted and undrafted.
- The DGX Spark download is built with CUDA 13.5 (0.7.4-0.7.6: 13.0).
- DGX Spark, DeepSeek V4.1 Flash: with neither `SNAP` nor `DS_RELEASE` set, `run.sh` (MODEL=ds) and `run_ds1.sh`
  take the 1214 pack and the 1214 release from the Hugging Face cache when the 1214 pack is there, else the 1017 pair
  as before (`engine/ds_defaults.sh`). `DS_RELEASE` always follows the pack's version: a 1214 pack must never read
  1017's Engram tables. Replies of a 1017 start are byte-identical to 0.7.6 (ds_check prefill and decode dumps).
- The DeepSeek chat template shipped in `frontend/templates/` is now the 1214 release's; it renders every well-formed
  request exactly as the 1017 template did and adds the release's input checks.

### Fixed
- Mac, DeepSeek V4.1 Flash: a GPU memory leak. Each sequence the server freed (evicted from the prefix cache, or not
  cached) left its ~100 MiB prefill-cone buffer in the residency set, so a busy server lost about 100 MiB per new
  conversation once its cache was full (6.2 GiB over 40 new conversations in our test) and could run out of GPU memory
  within a day of heavy agent use. Replies are unchanged.
- Mac: a prompt that the whole KV pool cannot hold is now refused at admission with `context_length_exceeded`
  (HTTP 400), instead of being admitted and answered with an empty reply. This could happen on a 32 GB Mac, whose
  automatic pool is smaller than one maximum-length request. The server also warns at start when the pool holds less
  than one maximum-context request. Requests that fit are unchanged.
- DGX Spark, DeepSeek V4.1 Flash on two Sparks: with neither `KV_MB` nor `KV_GB` set, `run.sh` and `run_ds1.sh` now
  size the KV pool at 2 GiB a rank. The engine's own default sized it for every live and snapshot slot at the full
  context, which with the 1214 pack and DSpark drafting left rank 0 about 1 GiB of free memory, so the vision tower
  could fail to load (CUDA out of memory) at the default start. Replies are unchanged (the pool size does not change
  bits); an explicit `KV_MB` / `KV_GB` still wins.
- CHANGELOG [0.7.6] listed "DGX Spark: no 0.7.6 download yet" as a known issue; the Spark tarball is attached to the
  v0.7.6 release. The line is removed.

## [0.7.6] - 2026-12-14

Faster Qwen4-35B-A3B on the Mac: a drafter chosen per machine, faster prompt reading and decode steps, and prompt-copy
drafts; two opt-in research features (native GGUF expert kernels, the looped Flash-Next adapter).

**A patch release that changes replies.** The policy above says a patch release changes a default only to stop wrong
output or where every reply stays byte-identical. 0.7.6 breaks that rule on purpose (the maintainers chose the patch
number): four of its new defaults change the replies of a Qwen4-35B-A3B start on the Mac. Each is a reorder of the same
computation or a change of which drafted tokens are verified, not a lower precision, and each passed our gate for a
reply-changing default: many-position KL against the bf16 model no worse than 0.7.5's (8-bit and bf16 KV), served
reference replies re-taken, and drafted against plain decoding with no new divergence. They are listed under
**Changed**, each with how to turn it off. The three engine changes apply to Qwen4-35B-A3B only; prompt-copy drafts
apply to any start with a DFlash2 drafter. In our byte comparisons against 0.7.5, Qwen3.8-27B and Qwen3.8-Flash-Next
are unchanged, and so is a Qwen4-35B-A3B start with the changes turned off. The DGX Spark engine is unchanged.

### Changed
- Mac, Qwen4-35B-A3B: **the drafter is now chosen per machine.** A start with no `--draft`, `DRAFT`, `MTP` or
  `DRAFT_CHOICE` takes the drafter measured fastest for its chip class (Mac Studio M5 Ultra, M5 / M6 Pro and Max, 32 GB
  Macs with GPU neural accelerators such as the Mac mini M6, and M1-M4) and its `--agents` band, from a table in `run.sh`
  (`Q4_DRAFT_TABLE`; docs/RUN.md "Choosing a drafter for Qwen4"): mostly a DFlash2 drafter from 2 agents up, where
  0.7.5's default MTP head stops drafting and ran below no drafter at all at 16-64 agents. Measured (quick64, exact,
  two interleaved runs a cell): Mac Studio 16 agents 691 -> 1,483 tok/s, 64 agents 1,423 -> 2,370; M5 Pro mini 16
  agents 298 -> 493; M6 mini 2 agents 77 -> 134; one agent unchanged. A drafter that is not on disk at its pinned
  revision, or that the memory guard refuses, falls back to the next one measured; nothing is downloaded.
  `run.sh: drafter:` names the choice and the reason, and `DRAFT_REASON` carries it to `--print-config`. **Replies:**
  drafting is verified on the target, but on Qwen4 drafted replies can differ from plain decoding at near-ties (0.7.3
  notes), so replies can change where the default drafter changed. To keep 0.7.5's choice: `DRAFT_CHOICE=mtp` (or
  `MTP=1`).
- Mac, Qwen4-35B-A3B, **prompt reading 16-25% faster** on GPUs with neural accelerators (M5 and later): the sparse
  attention of prompt rows runs on the tensor units (`QSA_IX=2`, Qwen4's 8 query heads a KV head; `qsa_nx_g8`) and the
  Gated DeltaNet recurrence of prompt chunks on the pipelined kernel (`FN_GDN_PIPE=2`). Both from pull request #44 by
  Helder Feixas (@hfeixas), commits for issues #42 and #43, picked with his authorship; the rest of #44 is not in
  0.7.6. Served prompt reading on a Mac Studio M5 Ultra (UD-Q4_K_M, code, 4k / 16k / 32k): 8,500 / 8,016 / 7,780 ->
  10,013 / 9,967 / 9,700 tok/s; M5 Pro mini +16% / +24% / +21%. **Replies:** a reorder of the same sums, so bits
  differ after prompts of 2k tokens and more. To turn it off: `QSA_IX=0 FN_GDN_PIPE=0`.
- Mac, Qwen4-35B-A3B, **cheaper decode and verify steps**: decode rows take the four-launch MoE also on 8-bit experts
  (`MOE2_E8=1`; a GGUF's Q5_K / Q6_K experts load as 8-bit), and on GPUs of 40 cores or more (M5 Ultra) the 8-row verify
  block takes the four-launch MoE and the two-launch hyper-connection (`MOE_V2=8`, `HC_V2=8`). Mac Studio M5 Ultra:
  decode step 8.7 -> 7.2 ms, 8-row verify step 15.9 -> 15.3 ms; single-user served decode +5-8% on code. Not under
  `legacy`. **Replies:** a reorder, bits differ. To turn it off: `MOE2_E8=0 MOE_V2=4 HC_V2=4`.
- Mac, **prompt-copy drafts for DFlash2 drafters** (`COPY_DF=16`): when the text being written repeats a stretch of the
  context at least 16 tokens long, and copies have recently been accepted better than the drafter's own chains, the
  verify rows take the copied tokens instead of the drafter's (same rows, same step). Greedy requests without a grammar
  or logprobs only. Measured (Mac Studio, quick64, Qwen4 UD-Q4_K_M + Inco DFlash2): 4 agents +13%; 1, 16 and 64 agents
  level within run-to-run noise. **Replies:** verification is exact, but on Qwen4 drafted replies can differ from plain
  decoding at near-ties, so different drafts can change a reply. To turn it off: `COPY_DF=0`.
- Mac, Qwen4-35B-A3B prompt reading: the PLE short convolution of prompt-sized steps runs one thread per channel and row
  (`PLE_CONV_PF=16`). Same bits (byte-compared on three Macs), about 1% faster.

### Added
- Mac, a config file for `run.sh start`: `${INFERD_CONFIG:-~/.config/inferd/config}`, one `NAME=value` knob a line
  (`#` comments). The environment wins over the file and the command line over both; an unknown knob or a malformed
  line stops the start.
- Mac, `DRAFT_CHOICE=auto|mtp|q4-dflash|q4-dflash-inco|none` (environment or config file): which Qwen4-35B-A3B drafter
  a start uses when `--draft`, `DRAFT` and `MTP` are not given; `auto` (the default) is the per-machine table.
- Mac, `q4-dflash-inco`: Inco AI's DFlash2 drafter for Qwen4-35B-A3B (`incoai/Qwen4-35B-A3B-DFlash2` @ c5a91526, a
  fine-tune of RadixArk's on long contexts; `./install.sh --model q4-dflash-inco`, 790 MB; `--draft q4-dflash-inco`).
- Mac, `run.sh start ... --print-config`: loads the model as that start would and prints every knob as the engine
  resolved it (including the drafter choice and why), then exits; no front end.
- `run.sh plan` / `build/load_plan` print the size of Qwen4's PLE n-gram table.
- Mac, **`GGUF_NATIVE=1` (opt-in, default off): Qwen4-35B-A3B GGUF experts in their own blocks.** The routed experts of
  a Qwen4-35B-A3B GGUF (Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS) are kept as stored and run on native block kernels, instead of
  being dequantised and re-quantised to 4- or 8-bit at load. Closer to the bf16 model: many-position KL against bf16
  -26% on UD-Q4_K_M and -34% on UD-IQ4_XS, top-1 +1.3 / +1.6 points. Decode is up to 12% faster on a Mac Studio, and
  the smaller expert footprint lets a 32 GB Mac mini M6 start 16 exact agents or the MTP drafter where the requantised
  load cannot. **Not a default yet:** prompt reading is 15-30% slower (its gathered GEMM for steps over 8 rows), and
  quick64 at 16-64 agents on a Mac Studio 8-13% slower. Off, every load is byte-identical to 0.7.5's.
- Mac, **`LOOP=<adapter dir>` (opt-in): the looped Qwen3.8-Flash-Next adapter** (recurrent depth: the core layers run
  T times, each pass with its own KV, sparse-attention index and DeltaNet state, under full multi-agent serving, the
  prefix cache and MTP drafting). It reads the adapter's own MLX sidecar (`loop_adapter_mlx.safetensors` + `.json`).
  Many-position KL against an independent MLX implementation of the same looped model: 0.015 (T = 2), 0.018 (T = 3),
  below the stock engine's own distance from mlx-vlm (0.022). It costs 1.4-1.75x per token at T = 2. Unset, nothing
  changes. For research: on our quality sets it saved 31-35% of reasoning tokens at high effort and gained no points.
- GGUF reader: duplicate metadata keys, a non-numeric or non-power-of-two alignment, oversized arrays, overlapping
  tensor data and out-of-range Qwen4 metadata are refused with an error (some used to abort the process); a fuzz test
  (`build/gguf_fuzz_test`, also under ASan and UBSan in CI) checks every case.
- `decode_test check` takes a first step of any size before single-row steps (chunk `"F,1"`), for KL sets whose state
  comes from one prompt step.

### Fixed
- Mac, Qwen4-35B-A3B on 32 GB Macs: run.sh's drafter memory guard counted the PLE n-gram table as GPU memory although
  the engine leaves it on the SSD there (11.9 GiB), so it refused every DFlash2 drafter (`DRAFT_AUTO_AGENTS`).

### Known issues
- `MOE_OGQ_MIX=1` (off by default) gives wrong replies on GGUF imports whose expert projections differ in width (such
  as UD-Q4_K_M); leave it off. `QMM_BM128` (off) measured no gain.
- The drafter table's bands are measured at 1, 2 (M6), 4, 16 and 64 agents; 5-8 and 65-128 agents are interpolated, and
  the M5 Max (128 GB) is mapped to the M5 / M6 Pro row unmeasured. The `fast` preset was not measured for the table.

## [0.7.5] - 2026-12-12

0.7.4 was prepared but never published; 0.7.5 is the first release after 0.7.3 and contains everything below. Beyond
0.7.4's changes it fixes Qwen4-35B-A3B tool calls (lost with thinking off; typed arguments sent as strings) and a
DGX Spark Qwen3.8-Flash-Next default start that ran out of memory, and adds two opt-in settings for agent loops.

Images on every model inferd serves, on both platforms: DeepSeek V4.1 Flash (DGX Spark and Mac) and Inkling 2 Mini on
the Mac join Qwen4-35B-A3B, Qwen3.8-27B and Qwen3.8-Flash-Next. The DGX Spark's vision tower now loads at the default
start (it failed on 7 of 9 default Qwen4-35B-A3B FP8 starts in 0.7.3), and concurrent image requests no longer run a
32-64 GB Mac out of GPU memory. Requests without images are byte-identical to 0.7.3 on the models compared; the one
changed default (a GGUF that serves images keeps 1 GiB for the tower on the Mac) is listed under Changed.

### Added
- Mac, `KEEPWARM_MS=<ms>` (opt-in, default 0; with `RESIDENCY=1`): every N ms the engine re-requests its residency set
  and submits a 16-byte GPU fill, so macOS does not unwire and compress the weights while the server is idle. Measured
  on a 128 GB M5 Max with Qwen4-35B-A3B: the first request after 60 s idle took 8.1 s, 0.15 s with `KEEPWARM_MS`. Cost:
  the weights stay wired in memory while the server runs.
- Mac, `INFERD_GEN_SNAP=think` (opt-in): decode snapshots for replies with thinking on, when the chat template keeps
  earlier reasoning byte for byte (Qwen4-35B-A3B), so an agent's next turn resumes after the reply instead of
  prefilling it again. On Hermes tool loops the share of prefill spent re-reading the model's own replies fell from 32%
  to 7%. Not a default: it has not yet passed the byte-exactness gate.
- `backends/metal/gate/refs/commit_check.py` (from pull request #31, by Helder Feixas): scores every committed token of a
  `spec_test` speculative run against single-row plain decoding of the same text, where `tie_check.py` looks only at
  the first divergence (docs/TESTING.md §2.2). It ships in the release tarball with the other gate tools.
- **Images for DeepSeek V4.1 Flash**, on the DGX Spark (two boxes, tensor parallel) and on the Mac. The front end runs
  the checkpoint's own vision tower (ViT + aligner, read from its safetensors; nothing from the model folder runs) and
  lays each image out as DeepSeek's V4.1 code does (`[start, (image x w, newline) x h, end]`, up to 1,024 tokens an
  image); the engine takes those rows as input, routes them with the checkpoint's `bias_vl` and keeps them out of the
  Engram n-gram tables, as DeepSeek's reference does. Images with drafting on are supported. On the Spark the tower
  starts with the server when the checkpoint has one (`VISION=0` turns it off) and frees the served checkpoint's page
  cache first, since a CUDA allocation on a DGX Spark does not reclaim it. Requests without images are byte-identical
  to 0.7.3 (served, one request at a time; on the Spark with and without drafting). Measured on two DGX Sparks: the
  tower costs ~1.9 GiB of memory on the first box, and ~0.5 s for a page image. On the Mac the tower runs in MLX in
  the front end, and an earlier front-end error (HTTP 400 `'vocab_size'` on the 4-bit checkpoints) is fixed.
- **Images for Inkling 2 Mini on the Mac** (the DGX Spark already took them). The front end runs the checkpoint's own
  vision tower in MLX (read from its `model.visual.*` tensors; nothing from the model folder runs): every 40 x 40 pixel
  cell of an image is one prompt token, with no resizing, as Inkling's own processor does. `ink_server` takes those
  rows in place of the token embedding, as the reference implementation (transformers' Inkling2) does. Checked
  against that reference running in float32: the same first token, top-5 in the same order and the same reply.
  Images work with drafting on (DFlash2 or DSpark; replies identical to drafting off), through the prefix cache
  (images are cached by content, so a different image never reuses another's rows), in tool results and at the
  default start of every Mac class, the 32 GB Mac mini M6 included. Requests without images are byte-identical to
  before (served, one request at a time, and the engine's logits). The engine's socket protocol now accepts image
  rows from any per-model server that declares their width (`srv::Engine::hidden`).

### Changed
- DGX Spark, Qwen3.8-Flash-Next (`MODEL=fn`): the default KV pool is 14 GiB (`KV_GB=14`, set by `run.sh`), was the
  engine's 52 GiB. 52 GiB plus Flash-Next's 76.6 GB of weights is more than a 128 GB Spark holds, so a start with no
  settings was killed by the kernel's out-of-memory killer after loading (2 of 2 starts). 14 GiB holds 488,256 tokens
  and leaves ~12 GiB of memory with the vision tower loaded (2 of 2 starts and 2 of 2 restarts with images). A start
  that sets `KV_GB` is unchanged.
- Mac, default sizing of a GGUF start that serves images (a Qwen4-35B-A3B GGUF with its `mmproj-*.gguf`): the KV pool
  is 1 GiB smaller, kept for the front end's vision tower (64 GB Mac mini, Qwen4 UD-IQ4_XS: 11.3 -> 10.3 GiB). This
  fixes failed concurrent image requests (see Fixed); `VISION_MARGIN_GIB=0` or `VISION=0` keeps 0.7.3's pool.
- Mac front-end requirements (`backends/metal/requirements.txt`, used by `./install.sh`): transformers 5.26.0,
  mlx-vlm 0.8.3, fastapi 0.165.1, uvicorn 0.55.0 (were 5.24.1 / 0.8.1 / 0.165.0 / 0.54.0; #45, #46). Measured on a
  Mac Studio with Qwen4-35B-A3B and Qwen3.8-Flash-Next: the same answers and gate results; the MLX vision tower's GPU
  peak under 8 concurrent images is ~0.27 GiB higher (2.56 -> 2.83 GiB).

### Fixed
- Mac, Qwen4-35B-A3B with `reasoning_effort` `"none"` or `"off"`: the template turned thinking off, but the reply parser
  still treated the reply as reasoning, so the whole reply, tool calls included, came back as `reasoning_content` with
  no `tool_calls` (Hermes agent tool tasks: 0 of 10 before, 10 of 10 after).
- Mac, tool calls: a parameter the model writes Python-style (`True` / `False` / `None`, single-quoted lists and dicts,
  `3.0` for an integer) is converted to the type the tool's schema asks for, as the reference Qwen parsers do; it was
  sent on as a string (`"True"`). Both the streaming and the non-streaming parser. A 30-case tool-calling suite on
  Qwen4-35B-A3B, 90 calls per row: effort none 93.3% -> 100%, low 91.1% -> 97.8%, high 90.0% -> 96.7%.
- Mac, Qwen4-35B-A3B folders that keep Qwen's Python tokenizer and nothing else (`tokenization_qwen4.py` and
  `tiktoken.model` at the root, `auto_map` in `tokenizer_config.json`, no `tokenizer.json`, no `tokenizer-compat/`, no
  chat template; e.g. `mlx-community/Qwen4-35B-A3B-oQ4e-mtp`): the front end could not load a tokenizer without
  `trust_remote_code`, which inferd never sets, so the server did not start, and a front end patched to trust the
  folder's code for text still answered image requests with HTTP 400 (#30). The front end now builds the tokenizer
  from the folder's data files (`frontend/tokview.py`: `tiktoken.model` and the added tokens of
  `tokenizer_config.json`), for text and for images, and serves Qwen's own chat template, pinned in the repository
  (`frontend/templates/qwen4-35b-a3b.jinja`), when the folder has none. No Python file of a model folder is imported
  or run. The built vocabulary and settings equal Qwen's `tokenizer-compat/tokenizer.json`. Folders with a
  `tokenizer.json` or a `tokenizer-compat/` load exactly as before.
- Mac front end: requests with images made the front end's memory grow and not come back (#24). A request's image
  rows were held as the joined bytes, their base64 text, the JSON line and its encoded copy, and the base64 text
  stayed for as long as the request ran: 17 KB per image token and in-flight request at hidden size 2,560 (2.7 GiB for
  8 waiting requests of 20,000 image tokens). Worse, macOS 27.2 keeps freed allocations of that size in the process's
  footprint: 40 such requests one after another, each answered, took the front end from 44 MiB to 4.8 GiB at its
  highest. The rows now go from the feature cache straight into the request line, which is built in an anonymous
  mapping and released once sent; a large line is built only when its turn at the engine socket comes, so waiting
  requests hold none. The same 40 requests leave the front end at 144 MiB (98 MiB of it the image cache), 8 waiting
  ones at 150 MiB, and at 281 MiB when the engine has stopped reading. The bytes sent to the engine are identical,
  and a 130 MiB line is built in 59 ms where base64 plus JSON took 183 ms (stand-in engine and image adapter, the
  real front end, a Mac mini M6, macOS 27.2.1, Python 3.12).
- **DGX Spark: image input failed on many starts** (Qwen4-35B-A3B FP8 `./run.sh`: 7 of 9 default starts on
  7 December; Qwen3.8-Flash-Next at production settings, every attempt on one box): the vision tower's load ended in
  "CUDA error: out of memory", then every image request got HTTP 503 for 300 s, and again after it. Memory was not the
  limit (a CUDA context costs ~0.25 GiB; 8-18 GiB were available): the front end read the tower's weights first and
  created its CUDA context with their move to the GPU, and that creation failed. The front end now creates the context
  before reading the weights (in tests on the box that failed: 3 of 3 loads instead of 0 of 2), and also turns page
  cache into free memory before each load (`VISION_FREE_GIB`, default 8 GiB free; no sudo, only reclaimable memory). No
  KV is taken from the engine. Text replies are unchanged.
- **DGX Spark: image input could be down for 5 minutes with nothing saying so.** A failed tower load is retried after
  10, 30, 60, 120 and 240 s, then every `VISION_RETRY_S` (300), with a log line each time (and where it failed);
  `GET /health` reports the tower's state (`"vision": {"state": ...}`, the last error and the next attempt), an image
  request in between gets HTTP 503 with `Retry-After` that says when the next attempt is, and `run.sh` ends with
  `image input: ready` or `image input: NOT READY (...)`.
- Mac: a vision tower that failed to load (it loads on the first image request) answered HTTP 500 "internal error" and
  was loaded again by every image request. It now answers 503 with the reason and `Retry-After`, retries on the same
  back-off as the Spark, and `GET /health` reports it too.
- **Mac: concurrent image requests ran the GPU out of memory on a 32-64 GB Mac at the default sizing, with a Qwen4
  GGUF + mmproj** (64 GB mini, 0.7.2 / 0.7.3: 5 of 8 concurrent image requests failed; agent families of 32 and 64 with
  page images, 6 and 8 GPU step failures). A checkpoint with a vision tower keeps 1 GiB of the GPU budget for the front
  end's tower (`VISION_MARGIN_GIB`, budgets up to 64 GiB), but the engine reads a GGUF, which carries no vision config,
  so a GGUF start kept none. `run.sh` now gives a GGUF that serves images the same 1 GiB. **Changed default (sizing):**
  the KV pool of such a start is 1 GiB smaller (64 GB mini, Qwen4 UD-IQ4_XS default start: 11.3 -> 10.3 GiB); set
  `VISION=0` (no images) or `VISION_MARGIN_GIB=0` to keep the old pool. Text replies are unchanged.
- Mac: a GPU step that ran out of memory ended every running request with a bare `error` (in a stream:
  `{"error": {"message": "error"}}`). The reason now reaches the client (`error: GPU step failed: Insufficient Memory
  ...`), and a non-streaming request gets HTTP 503 (`gpu_out_of_memory`, with `Retry-After`) instead of 500.
- docs/LOADING.md said a GGUF start is text only; a Qwen4-35B-A3B GGUF with its `mmproj-*.gguf` beside it serves images
  (since 0.6.3).
- `run.sh start`: a GLM-5.3 checkpoint (`model_type` only under `text_config`) and a text-only small Qwen3.5 config
  (`hidden_size` at the top level) could start instead of being refused with the pointer to v0.7.2 on a macOS whose
  `plutil` answers a missing key differently from macOS 27's (seen on macOS 15). The config is now read one key at a
  time, and a value counts only when `plutil` found it.
- Credit owed in the 0.7.2 notes: the Qwen4 DFlash2 n-gram ids fault fixed there ("verify rows 2-8 used n-gram (PLE)
  ids hashed from placeholder tokens") was found and reported first by Helder Feixas (@hfeixas) in pull request #31,
  with the cause, a fix and per-token evidence. His pull request is merged: the engine keeps 0.7.2's equivalent code
  (both fixes run the same kernel on the same rows) and gains his `commit_check.py`; his write-up is
  docs/EXPERIMENTS.md §12.

### Known issues
- **Mac, DeepSeek V4.1 Flash and Inkling 2 Mini: no structured output.** A request with `response_format` json_schema
  (or vLLM's `guided_json` / `structured_outputs.json`) is refused with HTTP 400 (`not supported by ds_server` /
  `not supported by ink_server yet`); every such request, by design of those two servers. docs/API-COMPAT.md and
  docs/FEATURES.md list structured output without this exception. On the DGX Spark both models pass the structured
  output test.
- **Mac, Inkling 2 Mini: no tool calls in the functionality suite's tool test.** The model answers in text ("I'll check
  the current weather in Lisbon for you.") instead of calling the tool: 3 of 3 runs (Mac mini M5 Pro twice, Mac Studio
  once). On the DGX Spark the same test makes the call.
- Mac, DeepSeek V4.1 Flash: the refusal text for an unsupported request still reads `(contexts, structured output,
  images)` although images are supported; only the wording is wrong.
- Mac, conversion cache (unchanged from 0.7.3): a model file replaced in place is still served from its existing
  `.inferd-cache` entry; remove that entry after changing a file.

## [0.7.3] - 2026-12-07

Fixes for many agents on a long-running Mac server and for drafting (the DFlash2 context ring; Qwen4-35B-A3B on Macs
that keep the n-gram table on the SSD), and a smaller tree: GLM-5.3, GLM-5.3-Flash, Hy4-flash and the small Qwen3.5
dense builds are removed (v0.7.2 is the last release that serves them). In the repository the Mac engine is now
`backends/metal/` and the DGX Spark engine `backends/cuda/`; both tarballs unpack as before. Served replies, one
request at a time, are byte-identical to 0.7.2 on the models compared (Qwen4-35B-A3B and Qwen3.8-27B on the Mac),
except Qwen4-35B-A3B with the n-gram table on the SSD (32 GB Macs by default), where drafting is back.

### Added
- DGX Spark, experimental and off by default (docs/SPARK.md, Settings): the Inkling 2 Mini DFlash2 draft model
  (`DRAFT_DF2`), Inkling prefill kernels (`INK_ATTN_V2`, `INK_GATE_TILE`, `INK_SWQ`, `INK_ATTN_LO`), a swizzled tile
  order for the bf16 GEMMs (`GEMM_SWZ`) and page-aware snapshot eviction (`SNAP_PAGE_EVICT`). Default starts run the
  0.7.2 code paths.
- DGX Spark: the engine's gate, reference and comparison tools are in the repository (`spark/engine/tools/*.sh`,
  `spark/tools/`; docs/SPARK.md, "Developing the Spark engine").

### Changed
- **Repository layout** (sources only; both release tarballs unpack exactly as before): the Mac engine moved from
  `engine/` to `backends/metal/` (with `micro/` inside it) and the DGX Spark engine from `spark/` to `backends/cuda/`.
  No file's content changed in the move; a build from source now starts with `cd backends/metal && ./build.sh` (Mac)
  or `cd backends/cuda && ./fetch_deps.sh` (Spark). Entries below this one name files by their path at the time.
- The raw results archive (`results/`, October and November 2026) is no longer in the tree; it is in the history up to
  v0.7.2 (`git archive v0.7.2 results | tar x`; docs/RESULTS.md).
- docs/PRESETS.md: drafted replies are not reproducible run to run while `SPEC_AUTO` is on (`SPEC_AUTO=0` makes them
  repeat exactly), and Qwen4-35B-A3B's drafting exactness is stated.
- Tests: `snapgap_test` runs its fleet cases at the default `SNAP_KEEP_GAP` (a leaked setting had every case at 64),
  and gains fleets in turn on one scheduler and per-rule eviction counters.

### Removed
- **GLM-5.3, GLM-5.3-Flash, Hy4-flash and the small Qwen3.5 dense builds (0.8B, 2B, 4B, 9B).** v0.7.2 is the last
  release that serves them (git tags `last-with-glm53`, `last-with-hy4`, `last-with-qwen35-small`). Their engine
  servers (`glm5f_server`, `hy4_server`), test tools, kernels, gate references and 121 settings are gone from `main`;
  a start of one of their checkpoints is refused with a message naming v0.7.2. The Qwen3.5 model class stays (it is
  Qwen3.8-27B's engine), and every kept model's replies are byte-identical to 0.7.2 (docs/MODELS.md, "Removed after
  0.7.2"). The served names `qwen3.5-9b` / `-4b` / `-2b` / `-0.8b` are gone too.

### Fixed
- DGX Spark, Inkling 2 Mini: a kernel launch whose row count exceeded the grid limit (65,535; reached with `PREFILL_CHUNK=8192`
  in the fast preset) failed silently. Such launches now either fit or stop with a message.
- DGX Spark tarball: `BUILD-INFO` listed the checksums of four servers (`fn_inferd`, `ds_inferd`, `q4_inferd`,
  `q4n_inferd`) as they were before packaging rewrote their library path, so they did not match the shipped files
  (0.7.2 and earlier). It now lists the shipped files' checksums. The tarball's own `.sha256` was always right.
- Mac, `./install.sh` on a new Python 3.12 environment failed with "Invalid version: 'stt'": the pip that Python 3.12
  bundles (25.0.1) cannot read the metadata of a current release of a package `mlx-vlm` depends on. `install.sh` now
  upgrades pip in the environment before it installs the front end's packages. (0.7.2 and earlier: run
  `~/.venvs/inferd/bin/python -m pip install -U pip`, then `./install.sh` again.)
- **Mac, many agents on a server that has already served other runs: agents re-prefilled their whole context.** When
  the snapshot pool was tight (chains left by earlier, smaller runs), the rule that frees a slot by dropping an already
  consumed snapshot could take another running agent's only resume point, so that agent's next turn started from
  nothing: 16 agents at 4k after 1 / 2 / 4 / 8-agent runs on one server restored 7-9 of 16 contexts a round, at
  239 tok/s and a 6-8 s median time to first token (Qwen4-35B-A3B, UD-Q4_K_M, `exact`, DFlash2, Mac mini M5 Pro). The
  rule now takes the requesting chain's own shallower snapshot first, and another running chain's only while that chain
  keeps another resume point (`SNAP_OWN_CONSUMED=3`, the default): 16 of 16 restores, 425-435 tok/s, 1.1 s. A fresh
  server was not affected and is unchanged. Host-only: which snapshots stay cached, never a step's bits, so replies are
  byte-identical; `SNAP_OWN_CONSUMED=0` restores the old rule (1 = own snapshots only).
- **Mac, Qwen4-35B-A3B with the n-gram table on the SSD (`PLE_SSD`, the default on 32 GB Macs): drafting is back.**
  0.7.2 turned the MTP head and DFlash2 off there because drafted verify rows read the embeddings of placeholder
  n-grams. The verify rows' table rows are now gathered again on the host once the drafts are written, before the
  step is committed. Drafting with the table on the SSD now gives the same replies as drafting with it in memory
  (24 of 24 test prompts, one stream, greedy, UD-IQ4_XS with `GGUF_MID_BITS=4`, Mac mini M5 Pro). As on every Mac,
  Qwen4-35B-A3B's drafted replies can differ from plain greedy ones (12 of those 24 prompts, with the table in either
  place); both are the model's own verified output from the same weights. Mac mini M6 32 GB, same file, one stream:
  60-62 tok/s against 45-46 with `MTP=0` (what 0.7.2 served); the re-gather costs about 0.5 ms of a 43 ms cycle.
  Replies on those Macs therefore differ from 0.7.2's on some prompts (14 of 24 in our check); `MTP=0` or
  `--draft none` keeps 0.7.2's undrafted replies (24 of 24 identical). Macs with the table in memory are unaffected.
- **DFlash2 drafter: a prompt step wider than the drafter's context ring left the ring wrong.** `encode_context`
  entered every row of a step into the slot's ring (window + 16 entries, 2,064 for the Qwen4 drafter) in one dispatch,
  one thread per row, at entry `pos % ring`. A prefill step is up to `PREFILL_STEP` rows (8,192 on Flash-Next / Qwen4
  targets, and `spec_test` prefills a prompt in one step), so rows a multiple of the ring apart wrote the same entry
  at once and the entry kept whichever landed last. Drafts after a long prompt were built on a wrong context:
  Qwen4-35B-A3B with `--draft q4-dflash`, `spec_test` at `DRAFT_BLOCK=8`, 2.19 tokens per cycle after a 6,000-token
  prompt against 3.65 after 2,000 tokens, slower than plain decoding (121 against 124 tok/s). Only the newest `ring`
  rows of a slot are entered now: 3.87 tokens per cycle (211 tok/s) after 6,000 tokens and 2.89 -> 3.70 after 20,000;
  a served 4.7k-token rewrite writes 151 -> 234 tok/s. Drafter only: the replies are the same token for token (every
  draft is verified). Measured with the n-gram ids fix (#31) applied on both sides; on `main` alone the 6,000-token
  prompt goes 1.96 -> 3.15 tokens per cycle (docs/EXPERIMENTS.md §12). Checked again on this release's line (0.7.2's
  n-gram ids fix in; UD-Q4_K_M GGUF, Mac Studio M5 Ultra 512 GB, the same `spec_test` shape): 1.89 -> 3.90 tokens per
  cycle after 6,000 tokens (100 -> 207 tok/s), 3.13 -> 4.00 after 20,000, unchanged at 2,000 (3.85); the committed
  tokens are the same at all three lengths, and served single-stream replies are byte-identical with and without the
  fix. Thanks to @hfeixas (#32).

### Known issues
- DGX Spark, Qwen4-35B-A3B: drafted greedy replies are not byte-identical to plain ones in `exact` (12 of 24 test
  replies differ, margins at the first difference up to 2.25 logits; 13 of 24 in `fast`). The Spark `run.sh`
  (`backends/cuda/engine/run.sh`) and the 0.6.0 / 0.7.0 notes said they were; that rested on one prompt. Both paths
  are equally close to the bf16 original (KL 0.011-0.012). The live docs are corrected (docs/SPARK.md, PRESETS.md,
  LIMITS.md, BENCHMARKS.md section 6, the README's 0.7.0 note); the engine is unchanged.
- DGX Spark, image input: the front end's vision tower occasionally fails to load at start (CUDA out of memory
  reported while the engine finishes starting; seen in 2 of about 65 starts on 7 December, cause not established). The
  front end then answers image requests with 503 and does not retry the load for `VISION_RETRY_S` (300 s by default);
  text requests are unaffected. Workaround: after a restart send one image request; if it fails, wait for the retry
  window and send it again, or start with a smaller `VISION_RETRY_S` (e.g. 30).
- Mac, conversion cache: a model file replaced or patched in place (for example the first part of a Qwen4-35B-A3B
  GGUF with Qwen's updated MTP head of 7 December) is still served from the existing cache entry, because the cache
  does not look at the weights' contents. Remove that model's entry under `.inferd-cache` beside the model folder
  after changing a file (docs/SPARK.md, "Qwen's updated MTP head for Qwen4-35B-A3B"). To be fixed: the cache key
  should include the source file's identity.

## [0.7.2] - 2026-12-07

DeepSeek V4.1 Flash on two DGX Sparks drafts with its own DSpark head and keeps prompt snapshots on disk, with
bit-identical speedups. On the Mac, correctness fixes for Qwen4-35B-A3B drafting: DFlash2's verify rows, the MTP head
with the n-gram table on the SSD (drafting is now off there), and a conversion cache written without the MTP head.
Default replies on Macs that keep the n-gram table in memory are byte-identical to 0.7.1.

### Added
- DGX Spark, DeepSeek V4.1 Flash (two Sparks): drafting with the checkpoint's own DSpark head (`run.sh <port> 1`; the
  second box needs `DS_MTP=1`), depth chosen per request; a disk tier for prompt snapshots (`DS_SNAP_DIR`,
  `DISK_SNAP_GB`) so packs survive a restart; and a memory guard (`engine/tools/ds_memguard.sh`). Greedy replies are
  byte-identical to plain decoding. Measured at TP=2 against the previous DeepSeek build on the same pair, served with
  16 live slots: one stream at 4k decodes 50 -> 61 tok/s.

### Changed
- DGX Spark, DeepSeek V4.1 Flash, bit-identical speedups (replies unchanged): split-key exact attention (`DS_ATTN_X`),
  CUDA graphs for plain decode steps (`DS_GRAPH`), staged loads for long dense GEMVs (`DS_X3_STG_DENSE`) and a tiled
  router / indexer GEMV for prompt chunks (`DS_GEMV_TILE`). Each can be turned off with `=0`.

### Fixed
- Mac, Qwen4-35B-A3B from Qwen's folders or GGUFs: a start that drafts with the MTP head (the default) died with
  "MTP: no mtp.* tensors in the checkpoint" when the conversion cache entry it found had been written by a start or
  tool without the head (e.g. `qdump`). Such an entry is now converted again with the head; starts with `MTP=0` read
  it as before.
- Mac, Qwen4-35B-A3B with RadixArk's DFlash2 drafter (`--draft q4-dflash`, opt-in since 0.7.1): verify rows 2-8 used
  n-gram (PLE) ids hashed from placeholder tokens, because the drafts are written on the GPU after the ids are taken.
  That could commit a token well below the target's choice (one test prompt: 20 logits below). The ids are now
  recomputed once the drafts are in place, as the MTP head already did; every remaining drafted divergence is a
  near-tie, also at blocks of 12-16 rows, which the new `Q4_BLOCK_CAP` (default 8) allows. `PLE_IDS_STALE=1`
  restores the old behaviour for comparisons. Speed is unchanged.
- Mac, Qwen4-35B-A3B with the n-gram table on the SSD (`PLE_SSD`, on by default when the table exceeds a quarter of
  RAM, e.g. 32 GB Macs): the MTP head's verify rows read placeholder n-gram embeddings, so drafted replies could differ
  from plain ones by more than a near-tie. Drafting (MTP head and DFlash2) is now off when the table is on the SSD, and
  replies equal `MTP=0`; drafting returns there once the rows are gathered from the corrected ids. Macs that keep the
  table in memory are unaffected: their default replies are byte-identical to 0.7.1.
- Mac: the release tarball now includes `tools/qwen4_ple_multipliers.py`, which `run.sh` asks for when an
  mlx-community Qwen4 folder lacks the n-gram multipliers.
- DGX Spark, Qwen4: `VISION=0` after a start with vision left the image links in place, so the server accepted images
  it could not read. Every q4/q4n start now clears them; an image to a text-only start gets HTTP 400.

## [0.7.1] - 2026-12-06

RadixArk's DFlash2 drafter for Qwen4-35B-A3B on the Mac (opt-in: `--draft q4-dflash`, or `run.sh` choosing it by
agent count with `DRAFT_AUTO_AGENTS`), image input on by default on both platforms, and an 8-row cap on drafted Qwen4
verify blocks while a bug in wider blocks is open. The one default that changes is image input (under Breaking: it
moves memory from the KV cache to the vision tower); `VISION=0` restores 0.7.0's behaviour. The Qwen4 MTP head stays
the default drafter.

### Breaking
- DGX Spark: image input is on by default when the checkpoint has a vision tower the front end runs (Qwen3.8-27B,
  Flash-Next, Inkling 2 Mini, Qwen4-35B-A3B; a GGUF with its mmproj). Before, a server started without `VISION=1` answered
  every image with "this checkpoint has no vision tower". The tower takes about 3 GB of device memory beside inferd, so a
  configuration sized to the last gigabyte needs `VISION=0` (the old behaviour) or a smaller `KV_GB`.
- Mac: `VISION=1` is the default in `run.sh` (`VISION=0` opts out). Images already worked without it, since the front end
  loads the tower on the first image request, but the KV pool was sized without room for it, so image work on a full
  32-64 GB Mac could hit a GPU out-of-memory step failure. On budgets up to 64 GiB, checkpoints with a vision tower now
  start with about 1 GiB less KV; larger Macs and text-only checkpoints are unchanged. A text-only fleet on a 32 GB Mac
  can start with `VISION=0` to keep that memory as KV.

### Added

- **Mac, Qwen4-35B-A3B: RadixArk's DFlash2 drafter** (`RadixArk/Qwen4-35B-A3B-Dflash2`, the source of the FITQ
  builds for TensorFold): `./run.sh start --model <Qwen4> --draft q4-dflash` (or `--draft <its folder>`, or `DRAFT=`)
  drafts with it instead of the checkpoint's MTP head. Opt-in: the MTP head stays the default. Three engine changes
  make it run:
  - The drafter attention takes 8 query heads per kv head (this drafter's 16 / 2) as twice the kv heads of 4.
  - Causal blocks (the config's `is_causal`).
  - A tap from Qwen4's hyper-connection streams. The drafter reads one 2,048-wide row after each of its target layers;
    RadixArk's serving code that defines it is not public, so the candidates were measured: the next layer's attention
    read (`DF_TAP=3`, the default) gives 5.18 tokens per cycle on two greedy prompts, inside RadixArk's published
    greedy acceptance (4.3-5.8). The mean of the streams gave 2.69, stream 0 2.19, the final mixer's read 3.84.

  - `--draft q4-dflash` finds RadixArk's drafter where named models are found, and `./install.sh --model q4-dflash`
    downloads it (revision `cb9d9b2`, 790 MB). `run.sh` budgets about 0.55 GiB plus 0.0064 GiB a slot for it, half the
    MTP head's memory, so 32 GB Macs can keep drafting at 8 agents.
  - Blocks of 8, as the drafter was trained (5 above 4 decoding agents). It drafts at every agent count. quick64 8k,
    UD-IQ4_XS exact, tok/s with DFlash2 against the MTP head (0.7.0's default) and no drafter:

    | Mac | Agents | DFlash2 | MTP head | no drafter |
    |---|---|---|---|---|
    | Mac Studio M5 Ultra | 1 | 273 / 273 | 364 / 333 | 148 / 148 |
    | | 4 | 719 / 743 | 655 / 630 | 369 / 369 |
    | | 16 | 1,497 / 1,493 | 718 / 706 | 736 / 751 |
    | | 64 | 2,360 / 2,273 | - | 1,558 / 1,550 |
    | | 128 | 2,675 / 2,591 | - | 2,041 / 2,032 |
    | Mac mini M5 Pro | 1 | 137 / 131 | 151 / 158 | 68 / 68 |
    | | 8 | 354 | 206 / 207 | 212 |
    | | 32 | 579 | 386 | 392 |
    | Mac mini M6 (fast, 4-bit) | 1 | 85 / 94 | 85 / 96 | 45 / 46 |
    | | 2 | 114 / 123 | 123 / 133 | 73 / 74 |

    One agent is better served by the MTP head; from four agents up DFlash2 leads. Over-subscribed 64 GB starts lose
    (M5 Pro, 64 agents at 16k, KV-bound: 138 / 131 against 160 / 155 without a drafter), and so do very large fleets
    (Mac Studio, 384 agents x 4k, fast: 2,902 against 3,288 tok/s without a drafter, -12%, with first-token medians of
    4.9-9.1 s against 3.3-3.7 s).
  - **`run.sh` can choose it by agent count (opt-in).** `DRAFT_AUTO_AGENTS=N` (new, default 0 = off; 4 follows the
    measurements) makes a start with no `--draft`, `DRAFT` or `MTP` set use DFlash2 when
    `N < --agents <= DRAFT_AUTO_MAX_AGENTS` (new, default 128, the largest count measured to gain; 0 = no upper bound): the MTP head below the band, no
    drafter above it. Only when the drafter is already on the Mac at its pinned revision (never downloaded at start)
    and when `run.sh`'s memory estimate leaves KV for `--agents` x (`--agent-context` + 2,560) tokens with it loaded.
    One line at start names the drafter and why (`run.sh: drafter: q4-dflash (auto: --agents 64 > DRAFT_AUTO_AGENTS=4;
    MTP drafts only at <=4 decoders)`). The choice is made once per server at start, from `--agents` (the slots), not
    from the live load; a per-step rule is planned. `--draft q4-dflash`, `--draft none`, `MTP=0` and `MTP=1` always win.
    docs/RUN.md, "Choosing a drafter for Qwen4".

  Without `--draft` every reply is byte-identical to 0.7.0. With it, replies can differ from plain greedy at near-ties,
  as for the MTP head: first-divergence logprob gaps 0-2.9 nat on a Mac Studio, a Mac mini M5 Pro and an M6. One
  divergence on the Mac Studio was outside plain greedy's top 5 (` collides` where plain decoding chose ` is`) but in
  its top 20, 2.6 nat below the top token; plain decoding of the same prompt alone and in a batch differs by up to
  3.25 nat across these machines, so it is accepted as a near-tie.

### Changed

- **Qwen4-35B-A3B: drafted verify blocks are capped at 8 rows.** `DRAFT_BLOCK`, the MTP head's `MTP_K` and
  `SPEC_BLOCKS` are clamped to 8 rows for Qwen4 targets, with a log line saying so (see Known issues). 0.7.0's defaults
  never planned more than 4 MTP rows, so their replies are unchanged.

### Known issues

- **Qwen4-35B-A3B: verify blocks of 13-16 rows are not lossless.** With `DRAFT_BLOCK=16` a single greedy stream (DFlash2,
  UD-IQ4_XS, exact) committed a token the model ranks below its top 20; blocks of 8 and 12 rows diverged only at
  near-ties. The wrong verify path is not found yet, which is why the drafted blocks above are capped at 8. Qwen4 has no
  token-tree verify, so `TREE` does nothing for it.
- **Qwen4-35B-A3B: context-copy chains still verify up to 12 rows**, as in 0.7.0 (`COPY_K` 11). At 12 rows only
  near-tie divergences were seen, on two prompts; whether 12-row blocks are fully lossless is still open.

### Checks

- With the defaults (no `--draft`, `DRAFT_AUTO_AGENTS` unset), served Qwen4-35B-A3B replies (UD-IQ4_XS, one request at
  a time, the MTP head on and off) are byte-identical to 0.7.0 on a Mac Studio M5 Ultra, a Mac mini M5 Pro and a Mac
  mini M6.
- `run.sh`'s drafter selection: `tools/draft_auto_test.zsh` (dry runs: the default (off), on disk with 64 agents, on
  disk with 2, above the band, not on disk, a copy at another revision, the memory guard, each override, and a GGUF
  started by its folder or by its `.gguf` file, before and after its first conversion), on a Mac Studio M5 Ultra and a
  Mac mini M5 Pro.
- `--draft` with Qwen's FP8 and bf16 folders loads and drafts (Mac Studio, exact); `./install.sh --model q4-dflash`
  downloads the pinned revision and `--draft q4-dflash` finds it.
- 0.7.0's 64- and 128-agent Mac Studio checks first ran on a pre-release build, and were re-run on the 0.7.0 release
  build (quick64 8k, UD-IQ4_XS exact): 64 agents 1,559 tok/s with the default drafting settings against 1,550 with
  `MTP=0`, 128 agents 2,032 against 2,038 (above 4 decoding agents nothing drafts, so the two match within run-to-run
  spread), and Qwen3.8-27B's served replies byte-identical to 0.6.4.

## [0.7.0] - 2026-12-05

Qwen4-35B-A3B drafts with its own MTP head on the Mac and from Unsloth's GGUFs on both platforms, faster Qwen4 decode
on the DGX Spark at 16 agents and more, and fixes for Qwen4 checkpoints that store their norms unfolded and for a bus
error in MTP draft passes. A minor release: two defaults change replies at near-ties (Mac Qwen4 drafting; the Spark's
draft depth and 129-256-row hyper-connection path in `fast`); `MTP=0`, `DRAFT_WIDE_DEPTH=4` and `HC8_ROWS=128` restore
0.6.4's behaviour.

### Added

- **Mac, Qwen4-35B-A3B: drafting with the checkpoint's own MTP head, from Qwen's folders and from Unsloth's GGUFs.**
  Qwen's `Qwen/Qwen4-35B-A3B` (bf16) and `-FP8` folders now keep their `mtp.*` head through the load-time conversion
  (the same expert, block-inject and norm handling as the trunk), and a `qwen4exp` GGUF's MTP block (llama.cpp's
  nextn layer, `blk.<num_hidden_layers>`) maps to the same names: `eh_proj` split back into `fc_embedding` |
  `fc_hidden`, `enorm` / `hnorm` back to Qwen's zero-centred values, the `hc_head` mixer, and the block's attention,
  indexer, shared expert and routed experts (mapping as the Spark converter's). The head drafts 3 tokens a cycle and
  the target verifies every one. A conversion cache written without the head (a start with `MTP=0`, or 0.6.4) is
  converted again once when a start drafts, in place, so a nearly full disk is not a problem; a start without
  drafting reads the old entry as before. Recipe B (`--quant a4`) keeps `fc_embedding` / `fc_hidden` at 8 bits.
- **Spark, Qwen4-35B-A3B: the MTP drafter from an Unsloth GGUF.** The GGUF converter now maps the file's MTP block
  (llama.cpp's nextn layer: `eh_proj` split back into `fc_embedding` | `fc_hidden`, `enorm` / `hnorm`, the `hc_head`
  mixer, and the block's attention, shared expert and routed experts) to Qwen's `mtp.*`, so `MODEL=q4 WEIGHTS=*.gguf`
  drafts as the official FP8 does. UD-Q4_K_M: every MTP tensor within its GGUF type's rounding of Qwen's FP8 release
  (norms, router and indexer exact), the rest of the conversion byte-identical to before, drafting lossless against plain
  greedy with 3.35 tokens per cycle (the official FP8: 3.35). DGX Spark, fast preset, 16k agent follow-ups at 1 / 16 /
  32 / 64 agents: 79 / 435 / 643 / 872 tok/s, against 46 / 274 / 374 / 538 without the drafter. Converted folders made
  before this have no MTP block: delete the folder in `~/.cache/inferd` to convert again.
- **`COPY_SAMPLED=1` (opt-in): context-copy chains for sampled requests.** Copy chains were proposed for greedy
  sequences only; with the knob they are proposed for sequences with temperature > 0 as well, each verified by the
  existing sampled accept/resample rule. Probabilities move by rounding, as they do between other verify block
  lengths, and the tokens a given seed draws change. Sampled sequences choose their chain length from their own
  acceptance table. With the knob off (the default) every path is as before. `conc.py` gains `--temperature`, and
  `spec_sample_test` a 16-row chain case. Numbers and limits: `docs/EXPERIMENTS.md`, "Context-copy chains for sampled
  requests".
- **`QSA_INDEXER_BUDGET` (opt-in, Flash-Next): the QSA sparse-attention indexer's token budget** (0 = the
  checkpoint's; 2048, 4096 or 8192 override it). Refused on any other model or with QSA off. Larger budgets allocate GPU
  scratch beyond the memory plan. `qsa_budget_config_test` and `qsa_budget_metal_test` check the validation and the
  selection and 8-bit KV attention against CPU references. (PR #23, @Linwei-Chen)
- NVTX ranges `ple_ahead_job`, `ple_gather_job` and `ple_ids_host` around the n-gram helper thread's work, to see
  where `ple_wait` goes in an Nsight Systems trace. No cost without a profiler. At 64 agents the wait is about 1.4 ms
  of a 114 ms step.

### Changed

- **Mac, Qwen4-35B-A3B: MTP drafting is on by default** whenever the checkpoint holds the head (Qwen's folders and
  Unsloth's GGUFs do; `mlx-community/Qwen4-35B-A3B-4bit` does not, whatever its config says), in both presets; on
  32 GB Macs only for starts of up to 2 agents (`--agents`), where the drafter's ~1.1 GiB does not come out of a KV pool
  the agents need. `MTP=0` or `--draft none` turns it off, `MTP=1` forces it on. Each MoE verify row routes to its own
  experts and a Mac decode step is bound by the weights it reads, so what pays is about 8 verify rows a step: 3 drafts
  a cycle up to 2 decoding sequences, 1 for 3 or 4, none above 4, where the head's context pass is skipped too and
  replies are byte-identical to `MTP=0` (`MTP_MAX_DEC`, `MTP_WIDE`, `MTP_CTX_SKIP` override). A bit-changing default:
  with drafts, replies can differ from 0.6.4's at near-ties, as with any batch-shape change (Qwen4's Mac decode is not
  row-invariant: the 0.6.4 release itself replies differently to the same prompt alone and batched). At each first
  divergence between drafted and plain greedy replies the competing tokens were within the logprob gaps of the
  alone-vs-batched control with drafting off (drafted 0 to 1.75 nat; control up to 3.25), on the M5 Pro, the M6 and a
  Mac Studio with Qwen's FP8 folder. quick64 at 8k, UD-IQ4_XS, every answer correct, 2 runs each, tok/s drafted
  against plain: Mac mini M5 Pro (exact) 1 agent 165.0 / 148.1 against 67.5 / 67.5, 2 agents 169.8 / 186.3 against
  105.7 / 105.7, 3 agents 220.4 / 234.2 against 127.3 / 126.4, 4 agents 238.3 / 255.3 against 147.7 / 145.0, 8 agents
  (no drafts) 201.8 / 201.4 against 207.6 / 207.3, 16 agents 300.6 against 299.0; Mac mini M6 (fast,
  `GGUF_MID_BITS=4`) 1 agent 96.7 / 104.2 against 45.8 / 46.0, 2 agents 136.9 against 73.5 / 73.0.

- **Spark, Qwen4 (`q4n` / `q4`): three decode changes at 8 or more agents.** On the DGX Spark,
  `conc.py --mode followup` at 16k context (`fast` preset with MTP drafting, a fresh server per run, 3 runs per cell,
  no errors): 513 / 759 / 1,051 tok/s at 16 / 32 / 64 agents, against 472 / 715 / 955 for 0.6.4 (measured the day
  before on another Spark).
  - **`HC8_ROWS=256` (default).** Steps of 129 to 256 rows (about 43 to 85 agents with three verify rows each, or any
    prefill chunk in that range) run the fp8 hyper-connection kernel in pieces of at most 128 rows instead of using
    `HC8_KEEP`'s bf16 copy. A row's result does not depend on the step's row count here. Not byte-identical to the
    dequantised path for those steps: KL against bf16 (`fast`, 8,188 positions) is 0.0483 at chunk 192 and 0.0472
    at chunk 256, against 0.0494 and 0.0501 for 0.6.4 (top-1 92.13% and 91.99% against 91.94% and 91.72%); the worst
    ratio to 0.6.4 is p99 at chunk 192, 1.04x. `HC8_ROWS=128` restores 0.6.4's path exactly.
  - **`SKINNY_SUB=1` (default).** The hyper-connection up projection (N = 8192, K = 256) no longer writes fp32 split-K
    partials for a second kernel to add: one block walks its two K ranges and adds the scaled partials in the same
    order, with explicit multiply and add. Byte-identical (logit dumps at chunk 8 and 192 and prefill, and drafted
    tokens at 8 and 12 agents all compare equal); 128 rows 55.6 -> 21.3 us, about 5 ms off a 64-agent verify step.
    `SKINNY_SUB=0` restores the two-kernel path.
  - **Two drafts above 8 decoders (`DRAFT_WIDE_DEPTH=2`, was 4).** Fewer verify rows per sequence once the weights
    are shared by many agents: against depth 4 on the same build, +7.2% / +1.6% / +4.0% at 16 / 32 / 64 agents
    (513 / 759 / 1,051 against 479 / 747 / 1,011 tok/s; at 32 the runs overlap). Replies can differ from 0.6.4's at
    near-tie positions in `fast`, as for any change of verify shape. `DRAFT_WIDE_DEPTH=4` restores 0.6.4.

### Fixed

- **Qwen4-35B-A3B checkpoints whose zero-centred norms are stored unfolded loaded as garbage.** mlx-lm's `qwen4_moe`
  conversion stores them as 1 + w and the loader assumed that unless config.json carried `"norms_unfolded"`; other
  conversions (a 4-bit abliterated build) store w, and every reply was noise. The loader now reads the layers'
  `hc_norm` weights (median of their medians: ~0.94 folded, ~-0.06 unfolded) and loads the norms as stored, with a
  note when that disagrees with config.json; an unclear reading keeps config.json's choice and warns. Folded
  checkpoints load exactly as before (served replies byte-identical to 0.6.4).
- **Spark, Qwen4-35B-A3B: the same norm question on the DGX Spark.** The GGUF converter (`MODEL=q4 WEIGHTS=*.gguf`)
  always took 1 off the zero-centred norms, as llama.cpp stores them; a GGUF that keeps w would have converted to
  noise. It now reads the layers' hc norms with the same thresholds and shifts only a folded file (an unclear reading
  keeps llama.cpp's convention and warns); Unsloth's GGUFs convert byte-identically to before. The Spark loader
  (`q4`, `q4n`) reads Qwen's layout (w) and now refuses a checkpoint whose hc_norm weights say folded (1 + w), with a
  message, instead of serving noise.
- **A server with an MTP head (`MTP=1`: Flash-Next, Qwen4-35B-A3B) could die with a bus error in
  `core::StepHost::add`.** The draft passes handed it a token pointer with nothing readable before it, and it reads
  the two tokens before every sequence's first row. Fatal only when that 4-byte block opened a memory region (five
  crashes in one afternoon on a Mac Studio M5 Ultra, 7 to 64 s after launch); a build with `-fsanitize=address`
  reports it at the first draft step. No output changes: the draft passes never used those values. GLM-5.3's drafter
  had the same pattern and gets the same change. `docs/EXPERIMENTS.md` §12, "MTP draft passes read before their token
  array".

## [0.6.4] - 2026-12-05

A patch release: one Mac sizing fix and two Qwen4 decode changes on the DGX Spark. The Mac engine binaries are built
from the same sources as 0.6.3, and every reply is byte-identical to 0.6.3 on both platforms unless you opt in to
`GDN_RECUR2`.

### Changed

- **Spark: `HC8_KEEP=1` (default).** Keeps the fp8-rounded hyper-connection weights for steps of more than 128 rows,
  instead of dequantising them on every call. The output bytes are the same, decode is about 3% faster at 64 agents,
  and it uses 0.7 GB more memory. `HC8_KEEP=0` restores the old path.

### Added

- **Spark: `GDN_RECUR2=1` (opt-in).** The Qwen4 GDN recurrence runs with two threads per state column, making a
  decode step about 4% faster at 64 agents. It is not byte-identical, so a patch release cannot make it the default.
  KL against bf16 is unchanged on q4n `fast`: 0.0445 against 0.0446.

### Fixed

- **Mac: `run.sh` sized Qwen's Qwen4-35B-A3B folders (`qwen4_moe`) as Flash-Next on 256 GB Macs.** They got a
  64 GiB KV pool and a 64k default context, which capped the number of agents: 256 agents x 16k ran at 260 tok/s
  instead of 2,362 on a Mac Studio M5 Ultra. Only Flash-Next's own model type (`qwen4_exp`) now gets that sizing. GGUF
  starts were not affected. The 0.6.3 workaround, `--kv 140 --context 262144`, is no longer needed.

## [0.6.3] - 2026-12-04

Images and a faster `fast` for Qwen4-35B-A3B on the Mac and the DGX Spark, GGUF on the Spark, and three Qwen4 bug
fixes. Every other model replies byte-identically to 0.6.2 (release gate on M5 Ultra, M5 Pro and M6). Qwen4 in
`exact` is byte-identical below 262,144 tokens (the 8-bit expert kernel change gives the same bits).

### Added

- **Images for Qwen4-35B-A3B on the Mac, from every source:**
  - Qwen's own folders (`model.visual.*`)
  - MLX conversions (both tensor layouts)
  - **GGUF files:** these read Unsloth's `mmproj-*.gguf`, placed beside the model or one folder up (BF16 preferred).
    Unsloth's `mmproj-BF16.gguf`, mapped back, is byte-identical to Qwen's vision tower (333/333 tensors).
- **Image checks:**
  - Smoke test (OCR, shapes, JPEG, two images, follow-up, 4000x3000, 200x1600, text): 8/8 on every source.
  - Against Transformers bf16 (Qwen's code) on forced positions: median KL 0.0020 (bf16 folder) and 0.0053
    (UD-IQ4_XS + mmproj). Image token counts identical.
  - 32 agents each describing their own image (UD-IQ4_XS, M5 Ultra): 32/32 correct, 1,320 tok/s decoding together.
- `continue_final_message` / `add_generation_prompt: false` with images (Qwen family), as in vLLM.
- GGUF types Q4_1, Q5_0 and Q5_1, bit-identical to gguf-py. Unsloth's UD-Q5_K_M stores the Qwen4 n-gram table as Q5_1.
- **DGX Spark** (`inferd-0.6.3-spark-cuda13-arm64.tar.gz`; see the Spark notes in the release):
  - Qwen4 from Unsloth GGUFs: `MODEL=q4 WEIGHTS=<first shard>`, converted once to Qwen's FP8 layout. UD-IQ4_XS KL
    0.026 (llama.cpp on the same file: 0.025).
  - Qwen4 from Qwen's bf16 folder: KL 0.016, MTP drafting kept.
  - Images (`VISION=1`) from Qwen's folders and from GGUF + mmproj.
  - The `/tokenize` fix for `messages`.

### Changed

- **Qwen4 `fast` keeps the GDN recurrent state in bf16** (`STATE_BF16`; the arithmetic stays fp32), unless the user
  sets it.
  - KL vs bf16 over 8,188 positions is unchanged: UD-IQ4_XS 0.0398 -> 0.0389, 8-bit 0.0153 -> 0.0159 (noise
    floor 0.016).
  - 64 agents x 16k on M5 Ultra: UD-IQ4_XS 1,553 -> 1,698 tok/s, 8-bit 1,250 -> 1,326.
  - `exact` keeps fp32 state. Other models are unchanged.
- **Qwen4 8-bit routed experts run on the sorted gathered matmul** (`MOE_OGQ8`, default on for Qwen4). The bits are
  the same as before (logits md5 identical); 64 x 16k is 5.7% faster. Other 8-bit MoE models opt in with
  `MOE_OGQ8=1`.

### Fixed

- **Qwen4 past 262,144 tokens:** the sparse-attention top-k selection looked only at the first 65,536 key groups of
  longer rows. Needles past that point were missed (at 471K tokens) and output broke ("!!!!" at 843K). Rows that
  wide now use a selection that reads every score, and needles pass at 215K, 277K, 471K and 843K tokens. Prefill past
  262K is 3-12% slower; nothing below it changes.
- **512 agents and more:** the engine's request inbox (512 MiB) filled at about 460 requests of 9.5k tokens (each parsed
  token costs 120 bytes), and further requests were refused "inbox full". The default now scales with the running
  sequences; 512 agents x 8k pass all rounds (2,387 tok/s on M5 Ultra).
- **Qwen4 GGUF on 32 GB Macs:** a cold start died "PLE: cannot map the n-gram table". Such a start now converts the
  whole checkpoint into the conversion cache first, once (about 30 GiB on the model's volume, about a minute).

### 32 GB Mac mini M6: Qwen4 with 2 x 64k

`GGUF_MID_BITS=4 INFERD_PRESET=fast ./run.sh start --model <UD-IQ4_XS first shard> --draft none --agents 2
--snapshots 2 --context 68096`

- KV: 187k tokens (2 x 64k plus ~52k), using 23.5 of 25.0 GiB
- KL vs bf16: 0.045
- Decode: 44.9 tok/s for one agent; 68 tok/s for two agents at 64k
- Images: 8/8

### Known limits

- Qwen4 has no speculative decoding on the Mac yet: the checkpoint's MTP head is not loaded.
- GGUF experts are re-quantised to MLX 4-bit on the Mac (UD-IQ4_XS KL 0.040, against llama.cpp's 0.024) and served as
  FP8 on the Spark. Native GGUF kernels are planned.
- On the Spark, `logprobs` return null, and vision can fail to allocate when the page cache is large (see the Spark
  notes).


## [0.6.2] - 2026-12-04

Qwen4-35B-A3B from Qwen's own checkpoints and from Unsloth's GGUF files, on the Mac. Every model that loaded in 0.6.1
loads and replies byte-identically (same logits for Qwen3.8-27B and the MLX Qwen4 4-bit; release gate on M5 Ultra,
M5 Pro and M6).

### Added

- **Qwen's original Qwen4-35B-A3B checkpoints load directly**: `run.sh start --model <folder>` on `Qwen/Qwen4-35B-A3B`
  (bf16) or `Qwen/Qwen4-35B-A3B-FP8`, no offline conversion. Weights become 8-bit (MLX affine, group 64; the MoE router
  stays bf16) at load and the result is cached: the first start takes about 100 s (bf16) or 30 s (FP8), later starts
  about 15 s. The converted weights are byte-identical to `mlx_lm.convert` at 8 bits. Fidelity against the bf16 original
  over 4 x 2,048 positions: mean KL 0.0135, top-1 agreement 95.5%, inside the noise between two correct bf16
  implementations (KL 0.016, top-1 96.3%).
- **`--quant a4` on those folders is a mixed 4/8-bit recipe**, not uniform 4-bit: the hyper-connections, attention, GDN,
  shared-expert and n-gram key/value projections, embedding and output head stay 8-bit; the routed experts, the n-gram
  table and the sparse-attention indexer go to 4-bit. Uniform 4-bit is not offered for Qwen4: it is far from the original
  (KL 0.26; the hyper-connections alone at 4 bits: 0.32). From the bf16 folder: 30.4 GiB of weights (8-bit: 54.9), KL 0.031, top-1
  agreement 93.5% against the original (4 x 2,048 positions; from the FP8 folder 0.032 / 93.3%), level with
  UD-Q4_K_S below.
- **GGUF files of Qwen4-35B-A3B** (llama.cpp's `qwen4exp`, e.g. `unsloth/Qwen4-35B-A3B-GGUF`): pass the first file of a
  split set (`--model .../Qwen4-35B-A3B-UD-Q4_K_S-00001-of-00002.gguf`). The tokenizer and chat template come from the
  GGUF (`--tokenizer` is no longer needed; checked equal to Qwen's tokenizer and template). Each tensor keeps its GGUF
  precision class: 8-bit for Q5_K and wider, 4-bit for the 4-bit types. `GGUF_MID_BITS=4` takes the 5-bit types to 4 for
  32 GB Macs. Text only. Fidelity against the bf16 original (4 x 2,048 positions; llama.cpp on the same file in brackets):

  | file | inferd default | `GGUF_MID_BITS=4` |
  |---|---|---|
  | UD-Q4_K_S | KL 0.033, top-1 93.1% (llama.cpp 0.020) | KL 0.038, top-1 93.0% |
  | UD-IQ4_XS | KL 0.040, top-1 92.2% (llama.cpp 0.024) | KL 0.045 |

  The gap to llama.cpp is inferd re-quantising the GGUF codes into its own 4-bit format; native GGUF kernels are planned.
- Throughput on a Mac Studio M5 Ultra (`quick64.py`, 32k context per agent, every answer checked, exact preset, one run
  each):

  | | 32 agents | 64 agents | memory (weights, state, scratch) |
  |---|---|---|---|
  | Qwen bf16 / FP8 folders (8-bit) | 841 / 832 tok/s | 1,180 / 1,149 tok/s | 64.9 GiB |
  | UD-Q4_K_S | 960 tok/s | 1,304 tok/s | 45.2 GiB |
  | UD-IQ4_XS | 1,047 tok/s | 1,417 tok/s | 40.4 GiB |

  Prefill runs at about 6,800-7,100 tok/s for all four.

### Changed

- **The recommended Qwen4 checkpoints are Qwen's own or Unsloth's GGUFs, not `mlx-community/Qwen4-35B-A3B-4bit`.**
  That file still loads, but it is far from the original model: KL 0.36-0.39 against bf16, top-1 agreement about 79%
  (every tensor at 4 bits, the hyper-connections included). 0.6.0's "KL <= 0.014" compared inferd with mlx-lm running
  the same 4-bit file: it showed inferd runs the file faithfully, not that the file is faithful to Qwen's model.
- `GGUF_MID_BITS` (new knob): 0 (default, = 8) or 4.

### Known limits

- Images: GGUF files are text only (an image request gets HTTP 400 naming the rule); images from Qwen's folders are untested.
- The checkpoints' multi-token-prediction head is not loaded on the Mac, so there is no speculative decoding for Qwen4.
- Not tested on M1-M4 Macs (the release gate ran on M5 Ultra, M5 Pro and M6).


## [0.6.1] - 2026-12-04

Licence notice only: every binary and kernel is byte-identical to 0.6.0 (`frontend/serve.py` differs only in its version string).

### Fixed

- `NOTICE` now credits `engine/kernels/model/qsa_nx8.metal` (the 8-bit-KV form of Flash-Next's tensor-unit QSA prefill
  attention), a modified adaptation of oMLX 0.8.2's `omlx_qwen4_qsa_nax_query_attention` (Apache License 2.0). 0.6.0
  shipped this kernel without the attribution.

## [0.6.0] - 2026-12-04

Engine: Qwen4-35B-A3B (new model family); a fix for wrong output on the Mac mini M6. Every other model on every other
Mac is byte-identical to 0.5.6 (metallib changes are confined to the Qwen4 and Hy4 kernels and are value-preserving
where Metal's `sign()` works).

### Added

- **Qwen4-35B-A3B** (`model_type qwen4_moe`: 8 query heads per KV head, hyper-connections, QSA sparse attention, a
  per-layer n-gram embedding) from `mlx-community/Qwen4-35B-A3B-4bit`, exact preset. The n-gram table (11 GB) is read
  from the SSD per step when it is larger than a quarter of memory (32 GB Macs; `PLE_SSD=0/1` forces either way).
  Correctness: top-1 agreement with mlx-lm and KL <= 0.014 over 4 x 2,048 tokens on M5 Ultra, M5 Pro, M6 and M4 Pro.
- **DGX Spark: Qwen4-35B-A3B** (`MODEL=q4n`: `RadixArk/Qwen4-35B-A3B-NVFP4`, NVFP4 routed experts, MTP drafting;
  `MODEL=q4`: `Qwen/Qwen4-35B-A3B-FP8`), text only, in a new Spark tarball (`inferd-0.6.0-spark-cuda13-arm64`, the first
  since 0.5.0; everything 0.5.0's Spark tarball served, rebuilt). Exact preset: last-position top-1 4/4 vs a BF16
  reference at 48 tokens, drafted output equals plain greedy. The fast line's many-position KL gate (D10) has not been
  run (proxy: 16k NLL 0.505 vs exact 0.507).
- `tools/qwen4_ple_multipliers.py MODEL_DIR`: adds the three n-gram multipliers that mlx-lm conversions drop;
  `run.sh` stops with this hint when they are missing.
- Knobs: `PLE_SSD`, `HC_NAT` (hyper-connection kernels on native-width weights: byte-identical, opt-in, no measured
  gain), `PLE_DUMP` (decode_test debugging) ([KNOBS.md](backends/metal/docs/KNOBS.md)).

### Changed

- `run.sh`: above 200 agents, the front end's `INFERD_MAX_INFLIGHT` and `INFERD_MAX_CONTEXTS` default to 2 x agents +
  64 (they were 256, so a 257th agent got HTTP 503). For Qwen4-35B-A3B below 128 GB: `PREFILL_STEP` 1,024 (32 GB) /
  2,048 (64 GB) and one snapshot slot per agent, for a larger KV pool (prefill chunking is bit-identical). Explicit
  settings still win.

### Fixed

- Wrong output on the Mac mini M6 from Qwen4-35B-A3B (the n-gram gate) and Hy4-flash (its gate): Metal's `sign()`
  returns wrong values on the M6 GPU. Both kernels now use an explicit select, identical wherever `sign()` works.
- Qwen4-35B-A3B on M1-M4 Macs (no neural accelerators): the prefill router used an MLX NAX kernel, which the engine
  refused to start with; it now takes the per-row fp32 router there (the decode path's numerics).

### Notes

- macOS caps a listening socket's queue at `kern.ipc.somaxconn` (128): bursts of hundreds of new connections while the
  front end is busy can be reset. Serving more than 256 agents: `sudo sysctl -w kern.ipc.somaxconn=4096`.

## [0.5.6] - 2026-12-01

Engine: elastic KV (#24), opt-in. With it off (the default) the engine plans and serves exactly as 0.5.5: every kernel
and the metallib are unchanged, and served text is identical to 0.5.5's.

### Added

- **Elastic KV (opt-in, #24): several models on one Mac share one KV budget.** With `ELASTIC_KV=1` (or any of
  `run.sh start --kv-min / --kv-max / --kv-shared`), the KV pool is a fixed virtual block space whose memory is mapped
  in extents of 512 blocks (16,384 tokens) as it grows and unmapped as it shrinks, inside a budget the engines on the
  Mac share through a ledger file (`~/.inferd/kv-budget.json`, `KV_LEDGER`). An engine grows before it evicts its own
  cache, and gives back what another engine asks for: entirely free extents first, then cold ones (untouched for
  `ELASTIC_COLD_S`, 30 s) that hold only cached prefixes, which are evicted (to the SSD tier when it is on). Blocks of
  running sequences, pinned contexts and waiting requests' resume points are never taken, and no engine goes below
  its minimum. An idle engine still answers through a broker thread. Kernels and indexing are unchanged; on the
  issue's own test (Flash-Next and the 27B + DFlash2 on one M5 Ultra, 8 GiB shared against 4 + 4 GiB fixed), the
  27B's follow-ups went from 4.7 s to 0.3 s median time to first token, with the same answers. The Qwen3.8 / 3.5 /
  3.6 engine (`inferd`) only; the GLM, DeepSeek, Hy4 and Inkling servers keep fixed pools. Needs macOS 26.4+.
- `GET /v1/memory` (`metrics` scope): this engine's KV blocks and, under elastic KV, its lease (minimum, maximum,
  committed, active, cached, free, cold, wanted), counters, the last 32 grow / reclaim events with reasons, and the
  shared ledger as last read. Under elastic KV `/metrics` adds `inferd:kv_budget_bytes`, `kv_min_bytes`,
  `kv_committed_bytes`, `kv_active_bytes`, `kv_cached_bytes`, `kv_reclaimable_bytes`, `kv_wanted_bytes`,
  `kv_grow_total`, `kv_reclaim_total{reason}`, `kv_grow_denied_total` and `prefix_recomputed_tokens_total`.
- Knobs: `ELASTIC_KV`, `KV_MIN_GIB`, `KV_MAX_GIB`, `KV_SHARED_GIB`, `KV_LEDGER`, `ELASTIC_EXTENT`, `ELASTIC_PAGE_KB`,
  `ELASTIC_TICK_MS`, `ELASTIC_GROW_MS`, `ELASTIC_SHRINK_PER_STEP`, `ELASTIC_COLD_S`, `ELASTIC_START_WAIT_S`
  ([KNOBS.md](backends/metal/docs/KNOBS.md)).

## [0.5.5] - 2026-11-30

Engine: one scheduler fix (the `MID_SNAP` abort below); every kernel and the metallib are byte-identical to 0.5.4, and
served text is identical to 0.5.4's (27B + DFlash2 and Inkling, greedy). Front end: the #13 stall fix,
`INFERD_CLIENT_STALL`, and the dependency updates. The DGX Spark front end is unchanged and stays at 0.5.0.

### Fixed

- An engine abort (`mid-step snapshot: unsupported`, then every open request 503 "engine disconnected") on a busy
  small KV pool: with the default `MID_SNAP=2`, a short prompt run on to its end inside a step could leave the next
  long prompt more than the step's budget, so the step exceeded the model's capacity (seen as 2,138 rows on a
  2,112-row 27B + DFlash2 with `--agents 4`) and the snapshot check aborted. In 0.5.3 and 0.5.4. Steps now stay within
  the budget, and a planned mid-step snapshot the model refuses is dropped with a log line instead of aborting.
- Large requests no longer stall the front end (#13). A request carrying image rows (base64 `embeds`, hundreds of
  MB for a long screenshot history) was copied over and over while it was written to the engine socket, when the
  socket still held an earlier write: the cost grew with the square of the size (18 s at 128 MiB, minutes at a few
  hundred MB) on the event loop, under the lock every other request and `/v1/cache` needs, with the engine idle.
  Frames are now handed to the transport as memoryviews (linear), and large ones are serialised in a worker thread.

### Changed

- Front-end dependencies: fastapi 0.165.0 (was 0.143.0; Starlette stays 1.10.0, and the new request-body limit is off by default, so `INFERD_MAX_BODY_MB` still decides), mlx 0.32.5 (was 0.32.3), mlx-vlm 0.8.1 (0.7.8; it requires mlx >= 0.32.4), transformers
  5.24.1 (5.19.0), numpy 2.5.5, httpx 0.29.0 (tests only). The engine uses none of them for text, so served text is
  unchanged. Image embeddings from the vision tower change in about 0.04% of values by one bf16 step (mlx); tokens and
  M-RoPE positions are identical. The logits gate's mlx_lm references move within its tolerance (27B: cos >= 0.997,
  same top-1) and were re-taken for this release.

### Added

- `INFERD_CLIENT_STALL` (default 300 s; 0 off): a request whose client has read none of its waiting events for that
  long is cancelled and frees its engine seat, instead of generating until `max_tokens` or `INFERD_EVENT_QUEUE`
  unread events. A slow client that keeps reading is not affected.

## [0.5.4] - 2026-11-30

Front end and docs only: every engine binary and metallib is byte-identical to 0.5.3, and served replies are
unchanged. The DGX Spark front end is unchanged (one key) and stays at 0.5.0.

### Added

- Scoped API keys: `INFERD_API_KEYS_FILE` names a file of keys (`<id> <scopes> <secret>`, mode 600) with scopes
  `read` (completions, tokenize, models), `metrics` and `admin` (contexts, sessions, cache, requests: everything).
  A missing scope answers 403 `insufficient_scope`. The file is reloaded when it changes (checked at most once a
  second) and on SIGHUP, so keys are added, rotated and revoked without a restart; a file that stops parsing revokes
  its keys until fixed. `INFERD_API_KEY` keeps working unchanged as a full-access key. `run.sh` health-checks with
  the first key in the file when `INFERD_API_KEY` is unset.
- Audit log: one JSON line per request with the key id (never the secret), method, path, status, duration, client
  and `X-Request-Id`. On by default with a keys file (the serve log); `INFERD_AUDIT_LOG=<file>|1|0`.
- Cursor paging for `GET /v1/contexts` and the new `GET /v1/sessions`: `limit` (1 to 10,000) and `after` (the
  previous page's `last_id`); replies carry `has_more`, `first_id` and `last_id`. Without `limit` a list is returned
  whole, as before.

### Changed

- `GET /v1/contexts` lists contexts in id order (was creation order).

### Docs

- `SECURITY.md`: prompt injection in agent and tool use (where untrusted content enters, what inferd enforces and
  what it does not, recommendations).
- `SUPPORT.md`: "Rate limits and overload" (every limit with its default) and "Safe retries and idempotency" (which
  endpoints are safe to repeat and what a repeat does). `docs/openapi.yaml` describes the same per endpoint.
- `.github/dependabot.yml`: weekly update pull requests for the Python requirements and GitHub Actions (never merged
  automatically).
- The engine README's change list, which stopped at 0.4.1, now points here; macOS 26 wording brought in line with
  SUPPORT.md (beta, source build only, no 0.5.x release tested).

## [0.5.3] - 2026-11-30

### Fixed

- Reasoning that quotes `</think>` in inline code no longer ends early (#15). The marker is one token, and literal text
  encodes to the same token, so the front end now reads Markdown context: a `</think>` inside an inline code span
  (backtick runs paired by length, as CommonMark; a span may cross single line ends, never a blank line) that closes
  within 400 characters stays in `reasoning_content`. A span still open at a blank line, after 400 characters or at
  the end of the reply does not hide the marker, so a stray backtick cannot turn the answer into reasoning. Streaming
  and non-streaming replies split the same way. With `response_format` json_schema and thinking on, the grammar starts
  only at a `</think>` outside a code span. Newlines after `</think>` that arrived as their own token are no longer sent
  as `content`.
- A reply cut off by `max_tokens` inside a tool call no longer returns the partial markup as `content` (#12):
  `finish_reason` is `"length"`, the call is never returned as an executable `tool_calls` entry, and the choice carries
  `inferd.incomplete_tool_call` (`index`, `id`, `name`, `finish_reason`; non-streamed also the partial `arguments`).
- GLM-5.3 / GLM-5.3-Flash and DeepSeek V4.1 tool calls are returned as `tool_calls`. Their own formats (GLM's
  `<arg_key>` / `<arg_value>`, DeepSeek's DSML blocks) came back as text before. `tool_choice` `required` or a named
  function forces each model's own opening.
- The engine's full request inbox (`INFERD_INBOX_MIB`) is reported as HTTP 503 with `Retry-After` and code
  `server_overloaded`, as the front end's own overloads are, instead of HTTP 500 (streamed: an error event with that code).
- Inkling 2 Mini's tool calls stream the same way, and one cut off by `max_tokens` is reported as incomplete instead of
  being returned as its raw JSON in `content` (a reply cut inside a segment header no longer shows the header either).

### Changed

- Qwen3.6-35B-A3B under `exact` (the default preset) runs row-invariant decode and verify steps (`ROW_INV`, auto on Qwen
  MoE targets with GPU neural accelerators): a drafted reply is byte-identical to the plain one, at any batch. This
  changes the 35B's `exact` replies from 0.5.2's (a default that changes output: it stops drafted and plain replies from
  differing). Opt out: `ROW_INV=0`. Other models and presets are unchanged (byte checks on both Mac Studios and a mini).
- An idle engine gathers the turns of an agent burst that arrive within 5 ms into one step (`ADMIT_GATHER_MS=5`), and
  prompt-end snapshots are written mid-step in any step (`MID_SNAP` auto: 2, or 1 where a Flash-Next MTP drafter is
  attached). Same output bytes. Mac Studio M5 Ultra, Qwen3.6-35B-A3B, 64 agents on 16k contexts, mean of 2 runs per
  arm: 1,282 -> 1,527 tok/s (+19.6%), median follow-up first token 7.2-7.9 s -> 3.1-3.8 s. Opt out:
  `ADMIT_GATHER_MS=0 MID_SNAP=1`.
- Tool calls stream as OpenAI deltas while they are generated (#12): the call's `id` and `function.name` first, then
  `function.arguments` pieces. String parameters stream as written; other parameters arrive whole when complete. The
  arguments concatenate to the same JSON as the non-streamed reply. Before, a call went out as one final delta, so a
  long call sent nothing for minutes (Qwen3.8-27B on a Mac mini M5 Pro, a 12,518-character `Write`: one delta after
  194.7 s, now 3,080 deltas, at most 1.1 s apart).
- Streams send an SSE comment, `: keep-alive`, after `INFERD_SSE_KEEPALIVE` seconds without an event (default 15;
  0 turns it off), so client body or idle timeouts do not fire while a request queues or prefills. SSE clients ignore
  comment lines; a hand-written parser must skip lines that start with `:`.

### Docs

- Running hundreds of agents (256+): the five limits our 256- to 512-agent runs on the 512 GB Mac Studio had to raise
  (open files, front-end in-flight and context caps, the engine's inbox, macOS `kern.ipc.somaxconn`, the event timeout),
  how to keep the macOS setting across reboots, and the server line used ([docs/MACHINES.md](docs/MACHINES.md#running-hundreds-of-agents-256)).

### Added

- `GET /v1/requests`: the completions in flight and the stage each has reached (prepared, writing to the engine,
  submitted, first event), answered by the front end alone, plus the front end's worst event-loop lag over the last
  minute (#13). `INFERD_STALL_LOG` (default 10 s) logs a request whose first event came that late, with its stages.

## [0.5.2] - 2026-11-30

### Added

- Named model `inkling`: `./install.sh --model inkling` downloads Inkling 2 Mini (`thinkingmachines/Inkling-2-Mini`) and
  Inco AI's DFlash2 draft model for it (`incoai/Inkling-2-Mini-DFlash2`), each at a pinned revision
  ([docs/MODEL-REVISIONS.md](docs/MODEL-REVISIONS.md)); `./run.sh start --model inkling` finds and starts them.
- Inkling 2 Mini can draft with the DFlash2 draft model (`INK_DFLASH=<folder>`; its linears in 8-bit by default,
  `INK_DFLASH_BITS=16` for bf16). Replies are unchanged: every draft is verified by the model.

### Changed

- Inkling 2 Mini on the Mac now drafts by default: with the DFlash2 draft model when it is on the Mac (by name or for a
  folder given by path), otherwise with the checkpoint's own DSpark head; `run.sh` prints which at start-up, and
  `--draft none` turns drafting off. Replies are byte-identical to undrafted ones; it changes speed and memory only:
  about **+1.6 GiB** with the DFlash2 draft model (+1.0 GiB with DSpark). To opt out, start with `--draft none` (no
  drafting, as in 0.5.1) or set `INK_DSPARK=1` (the checkpoint's DSpark head instead of the DFlash2 draft model).
  Measured against DSpark (exact preset): Mac mini M5 Pro, one user, 2k context, prose 35.2 -> 40.2 tok/s and code
  53.8 -> 57.4 (no drafter: 35.4); 8 agents on 4k contexts 104.6 -> 111.0 tok/s total (bf16 draft linears); Mac mini
  M6, one user, prose 23.0 -> 26.6 and code 36.4 -> 37.5 (bf16 draft linears).
- `run.sh start`: when the front end's Python lacks its packages, the error names the venv it looked for
  (`INFERD_VENV`, default `~/.venvs/inferd`) and the two ways out (`./install.sh`, or `PY` / `INFERD_VENV`). The
  positional form's message is unchanged.

## [0.5.1] - 2026-11-29

Serve GGUF files on the Mac; cached image embeddings; scheduler and loading fixes.

### Added
- `run.sh start --model /path/model.gguf` serves a llama.cpp GGUF of Qwen3.5 / 3.6 / 3.8 (dense, the `qwen35`
  architecture), text only. In 0.5.0 `run.sh plan` could read a GGUF but `run.sh start` could not serve one.
- The tokenizer and chat template come from the GGUF itself (`tokenizer.ggml.*`, `tokenizer.chat_template`);
  `--tokenizer <folder>` uses a Hugging Face folder's tokenizer, template and stop tokens instead.
- Ollama blobs (`~/.ollama/models/blobs/sha256-...`) are recognised by their contents.
- Vision: cached image embeddings across turns, by @Linwei-Chen (#8, closes #7). Agents that resend the same screenshots
  skip decoding, resizing and the vision tower: on a Mac mini M6 with the Qwen3.8-27B tower, 19 warm screenshots
  prepare in 0.04 s instead of 31.6 s. 256 MiB by default (`INFERD_VISION_FEATURE_CACHE_MIB`, 0 = off).
- Documentation: an OpenAPI 3.1 contract ([docs/openapi.yaml](docs/openapi.yaml)), [SECURITY.md](SECURITY.md),
  [PRIVACY.md](PRIVACY.md), [SUPPORT.md](SUPPORT.md), this changelog, and the Hugging Face revision of every named
  model ([docs/MODEL-REVISIONS.md](docs/MODEL-REVISIONS.md)).

### Changed
- A GGUF that is another architecture, has an unsupported tensor type, is split, or has no tokenizer or template (and
  no `--tokenizer`) is refused before anything starts, with the reason. Where its bf16 does not fit, `run.sh` names the
  `--quant a8` / `a4` choices that do; it never picks a lossy one for you.
- An image request to a GGUF start gets HTTP 400 with the reason (an `mmproj` file is not read).
- A GGUF start runs with `RESIDENCY=1` unless set: weights dequantised from a GGUF compress well, and on a nearly full
  Mac macOS compressed and decompressed them every step (27B Q8_0 at bf16 on a 256 GB Mac Studio: warm-up 126 s ->
  2.3 s, a 58-token reply 524 s -> 10 s). On Macs with an explicit KV pool a GGUF start is fitted to the GPU budget.
- Scheduler: when state-snapshot slots run short, waiting agents' resume points are kept until nothing else is left
  (`SNAP_HOLD_WAIT`), and redundant decode snapshots go before redundant turn boundaries (`SNAP_DSNAP_FIRST`). Same
  output bytes. Mac mini M5 Pro, 27B (`fast`), turns a minute at 8 / 16 / 24 agents: 17.2 / 17.9 / 9.07 -> 17.1 / 18.0 /
  17.53 (prefix-cache hit rate 0.748 -> 0.885). Mac Studio M5 Ultra, 27B, 64 agents, mean of 2 runs per arm: exact 52.8 ->
  69.9 turns a minute (+32%), fast 53.8 -> 72.0 (+34%); 8 to 32 agents unchanged within run noise.
- int8 activations on the 27B are documented as a named opt-in, not a default (engine/docs/KNOBS.md).
- `install.sh` downloads each named model at a pinned Hugging Face revision
  ([docs/MODEL-REVISIONS.md](docs/MODEL-REVISIONS.md)); `INFERD_UNPINNED=1` takes the repository's current `main`.

### Fixed
- `--quant` with a DFlash2 drafter: the drafter's weights were converted too and its load failed (0.5.0 as well); the
  engine now opens the drafter without converting it.
- `--quant` on an MLX checkpoint that is already quantised failed at load; it is now refused with what to do instead.

## [0.5.0] - 2026-11-29

### Breaking
- **The default preset is `exact`** (the checkpoint's own numerics, bf16 KV). It holds about half the KV tokens of
  0.4.x's 8-bit KV in the same memory. `INFERD_PRESET=fast` gives 0.4.x capacity; `INFERD_PRESET=legacy` gives 0.4.x
  behaviour exactly.
- The Neural Engine prefill split is off by default on every Mac, M4 / M4 Pro included (`ANE_UNITS=<n>` turns it on;
  the `legacy` preset keeps 0.4.4's per-machine default).
- Release tarballs carry `build/BUILD-INFO`, and `run.sh` refuses to start a build made for another macOS major.
- No macOS 26 download: on macOS 26, build from source (see [SUPPORT.md](SUPPORT.md)).

### Added
- NVIDIA DGX Spark engine (`spark/`): Qwen3.8-27B, Qwen3.8-Flash-Next (one or two Sparks), Inkling 2 Mini,
  Qwen3.6-35B-A3B, DeepSeek V4.1 Flash on two Sparks, Qwen3 embeddings.
- New Mac models: Inkling 2 Mini, Qwen3.6-35B-A3B, and on a Mac Studio DeepSeek V4.1 Flash, GLM-5.3, GLM-5.3-Flash and
  Hy4-flash; Gemma-4 and Muse Glimmer.
- Presets `exact`, `fast` and `legacy`.
- Hugging Face bf16 checkpoints of the Qwen3.5 / 3.6 / 3.8 family load directly; `--quant a8|a4` quantises at load
  (with a conversion cache); `run.sh plan` shows what fits before anything loads; GGUF files are read by `run.sh plan`
  (Mac) and served as a preview on the Spark.
- Forked agents share one copy of a context's cache on the Qwen-family models.

## [0.4.5] - 2026-11-21

### Fixed
- Wrong output from Qwen3.6-35B-A3B on GPUs without neural accelerators (M1-M4): the sorted-MoE prefill and 2-8-row
  attention ran MLX neural-accelerator kernels there. Every release from 0.3.0 to 0.4.4 has the bug.

### Breaking
- On a GPU without neural accelerators the engine refuses to load any MLX neural-accelerator kernel and stops with an
  error naming it (`NAX_ON_NONAX=1` overrides, for experiments). A few routes 0.4.4 sent there on M1-M4 now stop
  instead of returning wrong output: linears with unquantized (bf16) weights. The 4- and 8-bit Qwen3.8-27B, Qwen3.5-9B
  and Qwen3.6-35B-A3B checkpoints are not affected.

### Added
- `build/gqmm_test`, a regression test against fp64, in the release gate.

## [0.4.4] - 2026-11-16

### Changed
- The Neural Engine prompt split is on by default again on M4 and M4 Pro (26 units), as in 0.4.0-0.4.1; 0.4.3 fixed
  the cause of the cut-short replies. `ANE_UNITS=0` turns it off. Nothing else changes.

## [0.4.3] - 2026-11-15

### Fixed
- The Neural Engine split's cut-short replies: a lone decoder's token tree was written after a split step had run.

### Added
- Faster decode on GPUs without neural accelerators: 8-row GEMM tiles (`SG_TILES`; `SG_TILES=0` restores 0.4.2's
  routing), a block policy for them (`SG_POLICY`) and spare tile rows as extra verify rows (`SPEC_FILL`). Contributed in
  PR #5.

### Changed
- The split is on by default on the 96 GB 30-core M3 Max (20 units); off by default elsewhere.

## [0.4.2] - 2026-11-14

### Fixed
- Replies cut short to 2-3 tokens with several agents and the drafter on M4 / M4 Pro.

### Changed
- The Neural Engine prefill split is **off by default on every Mac** (`ANE_UNITS=<n>` turns it on).

### Added
- `STATE_BF16=1` (opt-in): the Gated DeltaNet recurrent state stored in bf16.

## [0.4.1] - 2026-11-05

The engine is unchanged from 0.4.0. Last release with a prebuilt macOS 26 download.

### Added
- `./run.sh clean [port]` removes a port's SSD tier.

### Fixed
- `build.sh` finds Xcode when only the Command Line Tools are selected.
- `install.sh` on a venv made by uv (no pip).
- `GET /version` reports the release (it said `0.3.0-dev`).
- `examples/run_all.sh` and `examples/agents-at-once` defaults; documentation corrections.

## [0.4.0] - 2026-11-05

### Added
- vLLM-compatible API: `/v1/completions`, `/tokenize`, `/detokenize`, `/version`, `/ping`, Prometheus `/metrics`;
  logprobs, penalties, `min_p`, `logit_bias`, `min_tokens`, `n`, guided JSON / choice / regex, `structured_outputs`,
  every `tool_choice` mode. Unsupported endpoints answer 501.
- `install.sh` and `run.sh start --model` use a model already in `~/models`, the Hugging Face cache or LM Studio, and
  accept known equivalent builds (`--exact` takes only the exact repo ids).
- A native macOS 26 build.

### Changed
- Neural Engine FFN split on by default on M4 / M4 Pro.
- Sizing for many agents on the Mac Studio (snapshots, running sequences).

## [0.3.0] - 2026-11-05

### Breaking
- Requests that omit `top_k` / `top_p` take the model's `generation_config.json` defaults (Qwen3.8: 20 / 0.95), as
  vLLM does.
- 0.2.0's Qwen3.6-35B-A3B figures are withdrawn: 0.2.0 misloaded Qwen's group-128 build.

### Added
- `install.sh`, self-contained release tarballs, `run.sh start --model <name|dir>`.
- QA8 int8 prefill (default on GPUs with neural accelerators), 8-bit drafter context rings, opt-in 4-bit KV (`KV4=1`).
- Exact speculative sampling up to top_k 64; the release gate (`tools/release_gate.sh`).

### Security
- Fixes for findings R01-R08 of the 4 November code and security review (`docs/CHANGES-review-2026-11-04.md`).

## [0.2.0] - 2026-11-03

First public release. Earlier versions were not published.

### Added
- Continuous batching, chunked prefill, admission by KV budget with preemption.
- W4A8, DFlash2 speculative decoding, 8-bit paged KV, prefix trie with recurrent-state snapshots, SSD tier.
- Agent API: `/v1/contexts`, sessions, `cache: drop`, per-agent `effort`, `max_context`, `priority`, `/v1/cache`.
- OpenAI-compatible chat completions with streaming, tools, stop strings, strict JSON Schema and images.
- Loopback by default, an API key required off loopback, request / queue / body limits.

## Unpublished test releases

- **0.1.1 (2026-10-31)**: speculative sampling for temperature > 0 (2.5-3.9x faster sampled decode).
- **0.1.0 (2026-10-31)**: first test release. KV-budget admission and SSD-backed preemption (fixes a deadlock when
  agents' contexts exceed the KV pool), 8-bit KV by default, reworked verify attention, a self-tuning draft block, KV
  blocks allocated in aligned groups of 4, two attention threadgroups per GPU core for one long sequence.

[Unreleased]: https://github.com/Incept5-AI/inferd/compare/v0.5.6...HEAD
[0.5.6]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.6
[0.5.5]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.5
[0.5.4]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.4
[0.5.3]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.3
[0.5.2]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.2
[0.5.1]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.1
[0.5.0]: https://github.com/Incept5-AI/inferd/releases/tag/v0.5.0
[0.4.5]: https://github.com/Incept5-AI/inferd/releases/tag/v0.4.5
[0.4.4]: https://github.com/Incept5-AI/inferd/releases/tag/v0.4.4
[0.4.3]: https://github.com/Incept5-AI/inferd/releases/tag/v0.4.3
[0.4.2]: https://github.com/Incept5-AI/inferd/releases/tag/v0.4.2
[0.4.1]: https://github.com/Incept5-AI/inferd/releases/tag/v0.4.1
[0.4.0]: https://github.com/Incept5-AI/inferd/releases/tag/v0.4.0
[0.3.0]: https://github.com/Incept5-AI/inferd/releases/tag/v0.3.0
[0.2.0]: https://github.com/Incept5-AI/inferd/releases/tag/v0.2.0
