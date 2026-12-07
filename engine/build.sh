#!/bin/zsh
# Build the kernels and tools on the machine's own macOS. Needs Xcode's Metal toolchain (the kernels are Metal 4).
# Do NOT lower the kernels' target (-mmacosx-version-min / MACOSX_DEPLOYMENT_TARGET): a macOS 26 target compiled MLX's
# NAX matmuls into kernels that give WRONG logits on macOS 27 at >= 256 rows (2026-11-03, reverted the same day).
set -e
cd "$(dirname $0)"
# The Metal compiler comes with Xcode, not with the Command Line Tools. When the active developer directory has none
# (xcode-select -p = /Library/Developer/CommandLineTools on a stock setup), use an installed Xcode for this build.
metal_ok() { xcrun metal --version >/dev/null 2>&1 }
if ! metal_ok; then
  active=$(xcode-select -p 2>/dev/null) || active="the active developer directory"
  xcode= good= cands=(/Applications/Xcode.app(N) /Applications/Xcode*.app(N))
  for a in ${(u)cands}; do
    [[ -d $a/Contents/Developer ]] || continue
    xcode=${xcode:-$a}
    DEVELOPER_DIR=$a/Contents/Developer metal_ok && { good=$a; break }
  done
  if [[ -n $good ]]; then
    export DEVELOPER_DIR=$good/Contents/Developer
    print -r -- "build.sh: no Metal compiler in $active; using $good for this build (to make it permanent: sudo xcode-select -s $good/Contents/Developer)"
  elif [[ -n $xcode ]]; then
    print -u2 -r -- "build.sh: no Metal compiler in $active, and $xcode has no Metal toolchain. Install it once (about
690 MB), then run ./build.sh again:
  DEVELOPER_DIR=$xcode/Contents/Developer xcodebuild -downloadComponent MetalToolchain"
    exit 1
  else
    print -u2 -r -- "build.sh: no Metal compiler in $active. The kernels need Xcode (App Store or developer.apple.com),
not just the Command Line Tools. Install Xcode, then its Metal toolchain once (about 690 MB), and run ./build.sh again:
  sudo xcode-select -s /Applications/Xcode.app/Contents/Developer && xcodebuild -downloadComponent MetalToolchain"
    exit 1
  fi
fi
mkdir -p build
xcrun metal -std=metal4.0 -O3 -c kernels/common/core.metal -o build/core.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_qmm.metal -o build/mlx_qmm.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/qmm_tiled.metal -o build/qmm_tiled.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/qmm_splitk.metal -o build/qmm_splitk.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_qmm_sg.metal -o build/mlx_qmm_sg.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/spec.metal -o build/spec.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/attn/mlx_attn.metal -o build/mlx_attn.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/attn/attn_paged.metal -o build/attn_paged.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_gemm.metal -o build/mlx_gemm.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_gemm_splitk.metal -o build/mlx_gemm_splitk.air
xcrun metal -std=metal4.0 -O3 -c kernels/linear/w4a8.metal -o build/w4a8.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/ane.metal -o build/ane.air
xcrun metal -std=metal4.0 -O3 -c kernels/attn/attn_mpp.metal -o build/attn_mpp.air
xcrun metal -std=metal4.0 -O3 -c kernels/moe/moe.metal -o build/moe.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/qwen4.metal -o build/qwen4.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/qsa_nx.metal -o build/qsa_nx.air  # QSA_IX=2 / FN_ATTN_ROW1=2: tensor-unit in-place QSA attention (adapted from oMLX, own file)
xcrun metal -std=metal4.0 -O3 -DQSA_NX_GQA=8 -DQSA_NX_NAME=qsa_nx_g8 -c kernels/model/qsa_nx.metal -o build/qsa_nx_g8.air  # the same kernel for GQ 8 (Qwen4-35B-A3B)
xcrun metal -std=metal4.0 -O3 -c kernels/model/qsa_nx8.metal -o build/qsa_nx8.air  # QSA_IX=2 under KV8: qsa_nx_kv8 (own file; qsa_nx.air unchanged)
xcrun metal -std=metal4.0 -O3 -DQSA_NX_GQA=8 -DQSA_NX_NAME=qsa_nx_kv8_g8 -c kernels/model/qsa_nx8.metal -o build/qsa_nx8_g8.air  # the same kernel for GQ 8 (Qwen4-35B-A3B)
xcrun metal -std=metal4.0 -O3 -c kernels/model/qsa_ug.metal -o build/qsa_ug.air  # QSA_UG2 (own file, IDEAS #84)
xcrun metal -std=metal4.0 -O3 -c kernels/linear/qmvb.metal -o build/qmvb.air
xcrun metal -std=metal4.0 -O3 -c kernels/linear/wxa16.metal -o build/wxa16.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/moe/mlx_gather.metal -o build/mlx_gather.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/moe/fnp_gather.metal -o build/fnp_gather.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/gdn_pipe.metal -o build/gdn_pipe.air  # FN_GDN_PIPE (adapted from oMLX, own file)
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/moe/omg_gather.metal -o build/omg_gather.air  # MOE_OGQ (adapted from oMLX, own file)
xcrun metal -std=metal4.0 -O3 -c kernels/attn/tree.metal -o build/tree.air
xcrun metal -std=metal4.0 -O3 -c kernels/linear/pf8.metal -o build/pf8.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/qa8.metal -o build/qa8.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm.metal -o build/glm.air
xcrun metal -std=metal4.0 -O3 -fno-fast-math -ffp-contract=off -c kernels/model/glm_qx.metal -o build/glm_qx.air  # strict math (R-invariant rows)
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm_smla.metal -o build/glm_smla.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm5f.metal -o build/glm5f.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm5f_mma.metal -o build/glm5f_mma.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm5f_mmapf.metal -o build/glm5f_mmapf.air  # G5_MMA_PF probe (same flags as glm5f_mma)
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/moe/a8mx.metal -o build/a8mx.air
xcrun metal -std=metal4.0 -O3 -c kernels/attn/dsattn_nax.metal -o build/dsattn_nax.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_fpq.metal -o build/mlx_fpq.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/model/dsv41_gqmv.metal -o build/dsv41_gqmv.air  # p20-ds: DS_GQMV (MLX flags)
xcrun metal -std=metal4.0 -O3 -c kernels/model/dsv41.metal -o build/dsv41.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_fpq_nax.metal -o build/mlx_fpq_nax.air
# Exact kernels (refactor C2): no fast math AND no FP contraction (-fno-fast-math alone still contracts to FMA, so the
# bits would follow the compiler's choices). Build every exact kernel with "${EXACT[@]}"; tools/exact_lint.py (run at
# the end) checks that, and that no exact source has a cross-threadgroup handoff (device atomics / device-scope fences).
EXACT=(-fno-fast-math -ffp-contract=off)
# LatentMqa decode (src/ops/lmqa_decode.h): bit-exact by construction (PLAN §8)
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/attn/latent_mqa_decode.metal -o build/lmqa.air
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/attn/latent_mqa_nax.metal -o build/lmqa_nax.air
# MoE decode m1 kernels (GLM-5.3-Flash steps <= 8 rows; refactor P19b): exact build, as lmqa
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -Wno-sometimes-uninitialized -c kernels/moe/moe_m1.metal -o build/moe_m1.air
# GLM-5.3-Flash fused KDA decode (refactor P19c): qmvf + kda_step, exact build
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/linear/qmv_fast.metal -o build/qmv_fast.air
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/recur/kda_decode.metal -o build/kda_decode.air
# GLM-5.3-Flash mHC boundary in 2 launches (refactor P19e), exact build
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/model/g5_mhc.metal -o build/g5_mhc.air
# StepPipeline (refactor X1): GPU greedy picks and the token feed (integer code), exact build
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/model/pipeline.metal -o build/pipeline.air
# DeepSeek V4.1 decode kernels (p20-ds; refactor L4), exact build
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/model/dsv41_dec.metal -o build/dsv41_dec.air
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/model/dsv41_rowst.metal -o build/dsv41_rowst.air  # DS_ROWS_T (opt-in): verify rows on 8x8 tiles, one-row bits
xcrun metal -std=metal4.1 -O3 -fno-fast-math -c kernels/model/dsv41_mma.metal -o build/dsv41_mma.air  # p20-ds matmul2d row tiles (metal4.1: fp8 tensors); drafts only
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/model/qsa_ix.metal -o build/qsa_ix.air  # QSA_IX: indexed in-place QSA prefill attention (own file)
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/moe/moe_x.metal -o build/moe_x.air  # ROW_INV: strict copies of the Qwen MoE row kernels
xcrun metallib build/tree.air build/qmvb.air build/wxa16.air build/qmm_tiled.air build/qwen4.air build/mlx_gather.air build/moe.air build/w4a8.air build/ane.air build/attn_mpp.air build/core.air build/mlx_qmm.air build/mlx_qmm_sg.air build/qmm_splitk.air build/spec.air build/mlx_attn.air build/attn_paged.air build/mlx_gemm.air build/mlx_gemm_splitk.air build/fnp_gather.air build/pf8.air build/qa8.air build/glm.air build/glm_qx.air build/glm_smla.air build/glm5f.air build/glm5f_mma.air build/glm5f_mmapf.air build/mlx_fpq.air build/mlx_fpq_nax.air build/dsv41.air build/a8mx.air build/dsattn_nax.air build/lmqa.air build/lmqa_nax.air build/dsv41_dec.air build/dsv41_mma.air build/dsv41_gqmv.air build/moe_m1.air build/qmv_fast.air build/kda_decode.air build/g5_mhc.air build/pipeline.air build/dsv41_rowst.air build/qsa_ug.air build/qsa_ix.air build/qsa_nx.air build/qsa_nx8.air build/qsa_nx_g8.air build/qsa_nx8_g8.air build/omg_gather.air build/gdn_pipe.air build/moe_x.air -o build/core.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/decode_test.mm -o build/decode_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/server.mm -o build/inferd
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/spec_test.mm -o build/spec_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/moe_bench.mm -o build/moe_bench  # MoE launch timing (35B-A3B shapes)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/gqmm_test.mm -o build/gqmm_test  # sorted-MoE chain per op (moe_sort, moe_gather, gathered qmm)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/fn_kbench.mm -o build/fn_kbench  # Flash-Next decode kernels on random weights (variants, byte compares)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/kv_check.mm -o build/kv_check
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/ckpt_convert.mm -o build/ckpt_convert  # conversion cache without the model (Qwen4 GGUF on 32 GB Macs)
clang++ -std=c++20 -O2 -ffp-contract=off -Isrc tools/gguf_q4_map_check.cc -o build/gguf_q4_map_check  # Qwen4 GGUF map vs an MLX checkpoint (host-only)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/glm5f_test.mm -o build/glm5f_test  # GLM-5.3-Flash first light
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/glm5f_server.mm -o build/glm5f_server  # GLM-5.3-Flash engine server
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/g5b_check.mm -o build/g5b_check  # P19e mHC boundary kernels vs the old chain (synthetic)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/g5i_check.mm -o build/g5i_check  # P19i decode indexer kernels vs the old chain (synthetic)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/g5m_check.mm -o build/g5m_check  # the index-gate GEMV forms vs g5_mm_raw (synthetic)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qsa_bench.mm -o build/qsa_bench
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/fn_gemm.mm -o build/decode_test_fngemm
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qsa_stats.mm -o build/decode_test_qsastats
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qsa_ix_test.mm -o build/qsa_ix_test  # QSA_IX: qsa_ix vs the union tiles and an fp64 reference, in situ
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -Isrc tools/qsa_budget_config_test.mm -o build/qsa_budget_config_test  # QSA budget validation and KV layout
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qsa_budget_metal_test.mm -o build/qsa_budget_metal_test  # QSA selection and attention vs CPU
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/qa8_dbg.mm -o build/qa8_dbg  # QA8 kernel vs CPU
clang++ -std=c++20 -O2 tools/tree_sim.cc -o build/tree_sim
for t in ds_fwd ds_gen ds_server ds_inv ds_hctest ds_mxtest ds_moetest ds_sel_test ds_rows_test ds_idx_test ds_attn_test ds_mhc_bench ds_route_test ds_batch_test ds_fq_test ds_xqmv_test ds_rowsc_test ds_rowst_test ds_gqmv_test ds_mm_test ds_woa8_test ds_xl_test; do clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/$t.mm -o build/$t; done  # DeepSeek V4.1 port tools
clang++ -std=c++20 -O2 tools/grammar_test.cc -o build/grammar_test  # host-only: src/core/grammar.h (structured output)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/spec_sample_test.mm -o build/spec_sample_test  # GPU, no model: speculative sampler vs src/core/sampling.h
# Host-only tests (Codex review 2026-11-02, S07/S08): strict JSON reader, safetensors header validation, SSD tier.
# weights_test also runs every loader family on malformed-but-self-consistent checkpoints (2026-11-03, R01; it needs
# build/core.metallib, built above) and spill_test failed writes (R05). Under ASan/UBSan: see each test's header.
clang++ -std=c++20 -O2 -Isrc tools/json_test.cc -o build/json_test
clang++ -std=c++20 -O2 -Isrc tools/lproc_test.cc -o build/lproc_test  # host-only: src/core/logits_proc.h (sampling lane)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/weights_test.mm -o build/weights_test
clang++ -std=c++20 -O2 -Isrc tools/spill_test.cc -o build/spill_test
clang++ -std=c++20 -O2 -Isrc tools/quant_test.cc -o build/quant_test  # host-only: src/formats/affine.h vs mx.quantize (tools/quant_test.py drives it)
clang++ -std=c++20 -O2 -Isrc tools/convert_check.cc -o build/convert_check  # host-only: a bf16 checkpoint quantised here vs a published MLX conversion, byte for byte
clang++ -std=c++20 -O2 -ffp-contract=off -Isrc tools/gguf_test.cc -o build/gguf_test  # host-only: src/formats/gguf.h (tools/gguf_test.py: dequantisation == gguf-py on a real file)
clang++ -std=c++20 -O2 -ffp-contract=off -Isrc tools/gguf_map_check.cc -o build/gguf_map_check  # host-only: the qwen35 GGUF map vs an MLX bf16 checkpoint
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/load_plan.mm -o build/load_plan  # dry-run start-up planner (headers only): run.sh plan
clang++ -std=c++20 -O2 -Isrc tools/kvelastic_test.cc -o build/kvelastic_test  # host-only: elastic KV (issue #24): the real Scheduler + ElasticKV + ledger, two engines on one budget
clang++ -std=c++20 -O2 -Isrc tools/snapgap_test.cc -o build/snapgap_test  # host-only: the real Scheduler on a stub model: snapshot eviction, SNAP_KEEP_GAP (c39)
clang++ -std=c++20 -O2 -Isrc tools/mtp_table_test.cc -o build/mtp_table_test  # host-only: the real Scheduler + a stub MtpDrafter: draft chains stay inside the uploaded block table (mtpguard)
clang++ -std=c++20 -O2 -Isrc tools/registry_test.cc -o build/registry_test  # host-only: option-kind rules (ActQAT, Approx off under exact) (C2)
clang++ -std=c++20 -O2 -Isrc tools/route_test.cc -o build/route_test  # host-only: the GEMM route table vs the pre-P12 chain (P12)
clang++ -std=c++20 -O2 -Isrc tools/srvproto_test.cc -o build/srvproto_test  # host-only: the five servers' socket protocol vs its golden lines (Phase D S1)
clang++ -std=c++20 -O2 -Isrc tools/srvconn_test.cc -o build/srvconn_test  # host-only: srv::read_lines vs the readers it replaced, through a socketpair (Phase D S2)
clang++ -std=c++20 -O2 -Isrc tools/sampler_test.cc -o build/sampler_test  # host-only: srv::sample's seeded streams vs the four servers' samplers (Phase D S4)
clang++ -std=c++20 -O2 -Isrc tools/srvloop_test.cc -o build/srvloop_test  # host-only: srv::serve with a stub engine over a socketpair (Phase D S5; each server's shape: S6)
clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -Isrc tools/schedloop_test.mm -o build/schedloop_test  # host-only: server.mm's SchedulerEngine vs 249ba8e's loop on the real Scheduler (stub model, Phase D S8)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit tools/pick_test.mm -o build/pick_test  # GPU, no model: row_pick == the host argmax (ties, zeros, NaN, inf), tok_feed (X1)
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation tools/stephost_test.mm -o build/stephost_test  # host-only: StepHost context before rows (Flash-Next PLE n-grams)
zsh tools/core_check.sh  # host-only: src/core/*.h compile as plain C++ with no Metal include (P15)
python3 tools/exact_lint.py  # host-only: exact-kernel flags and no cross-threadgroup handoff (C2)
build/registry_test  # host-only: option-kind rules and the reviewed exact / fast differences (Q1)
build/srvproto_test  # host-only: src/core/srv_proto.h reproduces tools/testdata/srvproto_golden.txt (every server dialect)
build/srvconn_test  # host-only: the shared reader delivers what server.mm's / ink_server's / glm5f_server's readers did
build/sampler_test  # host-only: srv::sample reproduces tools/testdata/sampler_golden.txt (65,280 seeded draws)
build/srvloop_test  # host-only: the shared request loop as a client sees it (stub model: tokens, stops, cancels, admission, disconnect)
build/kvelastic_test > /dev/null  # host-only: elastic KV grows, gives back, never maps out a live block, same tokens as a fixed pool
build/schedloop_test  # host-only: the real Scheduler under srv::serve gives 249ba8e's bytes, step for step (lockstep stub model)
python3 tools/knob_lint.py  # host-only: every knob read through the registry; gate EXACT and docs/KNOBS.md current (Q1)
# Hy4-flash (branch hy4flash): its own metallib (hy4 kernels + core's qmv4/8 + MLX's NAX qmm) and the test tool.
# kernels/model/hy4.metal is built without fast math (exact by default: precise exp/rsqrt/sin/cos, no reassociation).
xcrun metal -std=metal4.0 -O3 -fno-fast-math -I src -c kernels/model/hy4.metal -o build/hy4.air
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/linear/qmv_multi.metal -o build/qmv_multi.air  # Hy4 decode qmv (exact build)
xcrun metallib build/hy4.air build/qmv_multi.air build/moe_m1.air build/lmqa.air build/lmqa_nax.air build/core.air build/mlx_qmm.air build/mlx_qmm_sg.air build/moe.air build/mlx_gather.air build/omg_gather.air -o build/hy4.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/hy4_test.mm -o build/hy4_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/hy4_server.mm -o build/hy4_server  # Hy4 engine server (serve.py front end)
# Inkling 2 Mini (branch inkling): its own metallib (inkling kernels, built without fast math, + MLX's NAX bf16 GEMM,
# MLX's FP-quantized gathered kernels for the NVFP4 / MXFP8 experts and moe_sort / moe_gather) and the test tool.
xcrun metal -std=metal4.0 -O3 -fno-fast-math -I src -c kernels/model/inkling.metal -o build/inkling.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/model/inkling_gqmv.metal -o build/inkling_gqmv.air  # MLX's flags (bit-equal to fp_gather_qmv)
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -I src -c kernels/model/inkling_dspark.metal -o build/inkling_dspark.air  # the DSpark drafter (= "$EXACT"; drafts only, the target's bits are unaffected)
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/model/inkling_head.metal -o build/inkling_head.air  # the NAX head with an f32 destination (INK_HEAD_NAX, opt-in; MLX's flags)
# INK_TU (opt-in): the routed experts of row-class steps on the tensor units with exact weights. inkling_tu.metal includes
# omg_gather.metal and replaces omg_gather.air in this metallib only (same source and flags for the omg_* kernels).
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/model/inkling_tu.metal -o build/inkling_tu.air
# INK_DFLASH (Inkling's DFlash2 draft model): the DFlash2 draft's few bf16 helpers, and spec.metal (built above, unchanged) for its layers
xcrun metal -std=metal4.0 -O3 "${EXACT[@]}" -c kernels/model/inkling_dflash.metal -o build/inkling_dflash.air
xcrun metallib build/inkling.air build/inkling_head.air build/inkling_gqmv.air build/inkling_dspark.air build/mlx_gemm.air build/mlx_fpq.air build/mlx_fpq_nax.air build/moe.air build/inkling_tu.air build/inkling_dflash.air build/spec.air -o build/inkling.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/ink_test.mm -o build/ink_test
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/ink_server.mm -o build/ink_server
gate/tools/build.sh  # the gate harness tools: qdump, inv_dump, spec_gtest (refactor P3/P4)
