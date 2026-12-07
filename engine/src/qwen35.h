// Qwen3.5 / Qwen3.8 hybrid text model (dense MLP variant), batched decode.
// Layers: Gated DeltaNet (3 of 4) and gated full attention (1 of 4), each followed by a SwiGLU MLP.
// Files (refactor P11): this struct (data, construction, set_batch, encode_layer / encode_step, the GLM-5.3 path);
// types in models/qwen35/{args,config,layer}.h; the GEMM routing in ops/linear.h (LinearOps, member `lin`); member
// definitions by area in models/qwen35/{load,moe_qwen,attn_gqa,gdn,ane_split,tree_gpu}.h and models/qwen4/{hyper,qsa}.h.
#pragma once
#include <sys/sysctl.h>
#include <CoreFoundation/CoreFoundation.h>
#include <IOKit/IOKitLib.h>

// GPU core count from the IORegistry (AGXAccelerator "gpu-core-count"), or 0 when unavailable.
static int gpu_cores() {
  io_service_t s = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("AGXAccelerator"));
  if (!s) return 0;
  int n = 0;
  if (CFTypeRef v = IORegistryEntryCreateCFProperty(s, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0)) {
    if (CFGetTypeID(v) == CFNumberGetTypeID()) CFNumberGetValue((CFNumberRef)v, kCFNumberIntType, &n);
    CFRelease(v);
  }
  IOObjectRelease(s);
  return n;
}
#include <array>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "backend/metal/gpu.h"
#include "core/consts.h"
#include "core/step.h"
#include "step_dev.h"
#include "core/model.h"
#include "backend/metal/backend.h"
#include "cache_store.h"
#include "weights.h"
#include "ane.h"
#include "core/tree.h"
#include "moe.h"
#include "qwen4.h"
#include "core/config.h"
#include "ops/linear.h"
#include "ops/gather.h"
#include "ops/lmqa_decode.h"  // GLM-5.3 decode attention (glm53-decode, GLM_LMQA)
#include "spec/drafter.h"
#include "spec/mtp_head.h"

#include "models/qwen35/args.h"
#include "models/qwen35/config.h"
#include "models/qwen35/layer.h"
#include "models/qwen35/glm_mtp_head.h"

// Qwen35 implements the runtime's Model interface (src/core/model.h), its command-buffer hooks and the GEMM row tiling the
// spec policy reads through DeviceCaps.
struct Qwen35 : Model, StepHooks, core::RowTiling, spec::TargetTaps, spec::LayerRunner {
  // The step's device tables (src/step_dev.h): the backend's half of core::StepHost, owned here until the backend seam
  // (P15). The encode code names them as io's members (io.tok, io.seq_start, ...).
  StepDev io;
  Qwen35(const Qwen35&) = delete;
  Qwen35& operator=(const Qwen35&) = delete;
  Gpu& g;
  std::string skip = knob::raw(KN::SKIP) ? knob::raw(KN::SKIP) : "";
  // Knobs re-read by decode_test's BENCH_VARIANTS (timing several configurations on one load).
  int moe_dn_hb = 8;  // MOE_DN_HB (moe_dn2b), re-read by knobs() (BENCH_VARIANTS)
  bool ix_ok = false, row1_ok = false;
  void knobs_ix() {
    qsa_ix = ix_ok ? knob::i(KN::QSA_IX) : 0;        // 1 qsa_ix (scalar, exact class), 2 qsa_nx (tensor units)
    // QSA_IX auto (fn15, 24 Nov, main's rule): in the server, unset QSA_IX = 2 iff the GPU has neural accelerators and
    // max_running <= 64 (single user to 64 agents: 16k TTFT -17%, 64 x 16k no regression); above 64 (the 160-agent
    // preset) 0. An explicit QSA_IX=0/1/2 (environment or preset) wins. The test tools keep 0 (their stored references).
    // Prefill output bits depend on it, so the server prints the resolved value and why.
    char why[96] = "";
    if (ix_ok && !knob::set(KN::QSA_IX) && knob::is_server()) {
      qsa_ix = g.nax && max_seqs <= 64 ? 2 : 0;
      snprintf(why, sizeof why, "auto: %s, max_running %d %s 64", g.nax ? "NAX GPU" : "no NAX", max_seqs,
               max_seqs <= 64 ? "<=" : ">");
    } else if (ix_ok) {
      snprintf(why, sizeof why, knob::set(KN::QSA_IX) ? "set explicitly" : "default of the test tools");
    }
    fn_row1 = row1_ok && knob::i(KN::FN_ATTN_ROW1);
    // QSA_SCORE_NX auto (QSA_IX's rule): in the server, unset = 1 iff the GPU has neural accelerators (prompt chunk at
    // 200k tokens -7%, 7 Dec 2026); the test tools keep 0 (their stored references). Prefill output bits depend on it.
    const bool snx_auto = !knob::set(KN::QSA_SCORE_NX) && knob::is_server();
    const int snx = snx_auto ? (g.nax ? 1 : 0) : knob::i(KN::QSA_SCORE_NX);
    qsa_snx = cfg.qsa && g.nax && cfg.qsa_heads == 4 && cfg.qsa_dim == 128 && snx;  // qsa_score_nx
    static bool said_snx = false;
    if (cfg.qsa && knob::is_server() && !said_snx) {
      said_snx = true;
      fprintf(stderr, "inferd: QSA_SCORE_NX=%d (%s): Flash-Next indexer scores of prompt chunks %s; prefill output bits depend on it\n",
              qsa_snx ? 1 : 0, snx_auto ? (g.nax ? "auto: NAX GPU" : "auto: no NAX") : "set explicitly",
              qsa_snx ? "on qsa_score_nx (tensor units)" : "on qsa_score");
    }
    if (!g.nax) qsa_ix = std::min(qsa_ix, 1);  // qsa_nx (bf16 KV) / qsa_nx_kv8 (8-bit KV): NAX GPUs only
    static bool said = false;
    if (ix_ok && knob::is_server() && !said) {
      said = true;
      fprintf(stderr, "inferd: QSA_IX=%d (%s): Flash-Next prefill attention %s; prefill output bits depend on it\n", qsa_ix,
              why, qsa_ix == 2 ? "on qsa_nx (tensor units)" : qsa_ix == 1 ? "on qsa_ix (scalar)" : "on the union tiles");
    }
    if (cfg.qwen4 && knob::is_server()) {  // FN_NARROW_RW (default 1 since 25 Nov, identical bits): print the resolved value
      static bool said_rw = false;
      if (!said_rw) {
        said_rw = true;
        const int rw = knob::i(KN::FN_NARROW_RW);
        fprintf(stderr, "inferd: FN_NARROW_RW=%d (%s): Flash-Next one-row narrow GEMVs (N <= %d) on %s\n", rw,
                knob::set(KN::FN_NARROW_RW) ? "set explicitly" : "default", knob::i(KN::FN_NARROW_RW_N),
                rw == 1 ? "1 row a simdgroup" : "4 rows a simdgroup (off)");
        fprintf(stderr, "inferd: QSA_UG2=%d (%s): Flash-Next QSA union gather %s\n", knob::i(KN::QSA_UG2),
                knob::set(KN::QSA_UG2) ? "set explicitly" : "default",
                knob::i(KN::QSA_UG2) ? "qsa_ugather2 (one-row tiles skip qsa_union)" : "qsa_union + gather (off)");
        const int og = knob::i(KN::MOE_OGQ, ogq_default(), false);
        fprintf(stderr, "inferd: MOE_OGQ=%d (%s): Flash-Next MoE prefill %s\n", og, knob::set(KN::MOE_OGQ) ? "set explicitly" : "default",
                og == 2 ? "on omg_gather with the silu*up epilogue" : og == 1 ? "on omg_gather" : "on the gather + qmm path (off)");
      }
    }
    qsa_ix_hpt = knob::i(KN::QSA_IX_HPT);
    if ((qsa_ix == 1 || fn_row1) && (cfg.hq / cfg.hkv) % qsa_ix_hpt) { fprintf(stderr, "QSA_IX_HPT=%d does not divide %d heads per kv head\n", qsa_ix_hpt, cfg.hq / cfg.hkv); exit(1); }
  }
  void knobs() {
    knobs_ix();
    hc_v2 = knob::i(KN::HC_V2);
    hc_nat = knob::i(KN::HC_NAT) != 0;
    // Qwen3.6-35B-A3B (2026-11-04): up to 8 rows (one DFlash2 verify block), 8-bit router through moe_router8
    moe_v2 = knob::i(KN::MOE_V2, cfg.qwen4 ? 4 : 8);
    // ROW_INV (28 Nov): auto under `exact` on the Qwen MoE targets of this path (not Flash-Next, GLM, Gemma)
    // with the kernels it needs (NAX GPU for wxa16t, attn_gqa_row, the four-launch MoE). Resolved again on the second
    // knobs() call, once use_gqa is known.
    {
      // dense Qwen (the 27B class) qualifies for an explicit ROW_INV=1 (its linears are already on wxa16t; attention is
      // the part that routes by rows there); auto turns it on for the MoE targets only
      const bool fit = g.nax && use_gqa && (cfg.experts == 0 || (cfg.experts <= 512 && cfg.topk <= 16)) && !cfg.qwen4 &&
                       !cfg.glm && !cfg.gemma && !cfg.glimmer;
      const int ri = knob::i(KN::ROW_INV);
      row_inv = ri < 0 ? (knob::g_preset == "exact" && fit && cfg.experts > 0) : ri > 0 && fit;
      row_inv_rows = knob::i(KN::ROW_INV_ROWS);
      row_inv_moe = knob::i(KN::ROW_INV_MOE);
      row_inv_attn = knob::i(KN::ROW_INV_ATTN);
      if (ri > 0 && !fit) { fprintf(stderr, "ROW_INV=1: not a Qwen (dense or MoE) target on a NAX GPU with attn_gqa (nothing changed)\n"); }
      knob::note(KN::ROW_INV, row_inv, ri < 0);
      static int said = -1;  // knobs() runs twice; print the final value once it changes
      if (knob::is_server() && (cfg.experts > 0 || row_inv) && said != row_inv && use_gqa) {
        said = row_inv;
        fprintf(stderr, "inferd: ROW_INV=%d (%s)%s\n", row_inv, ri < 0 ? "auto" : "set explicitly",
                row_inv ? ": decode / verify rows of steps <= ROW_INV_ROWS row-invariant (drafted == plain)" : "");
      }
    }
    moe_dedup = knob::i(KN::MOE_DEDUP);
    moe_dn_hb = knob::i(KN::MOE_DN_HB);
    fn_split_row = knob::i(KN::FN_SPLIT_ROW);
    fn_mpp_min = knob::i(KN::FN_MPP_MIN);
    fn_mpp = cfg.qwen4 && knob::i(KN::FN_MPP) && cfg.hq == 12 * cfg.hkv && cfg.dh == 256 && use_gqa && g.nax;
    fn_split_multi = knob::i(KN::FN_SPLIT_MULTI);
    qsa_dense = knob::i(KN::QSA_DENSE);
    fn_gdn_pf = knob::i(KN::FN_GDN_PF);
    fn_gdn_r = knob::i(KN::FN_GDN_R);
    fn_gdn_pipe = knob::i(KN::FN_GDN_PIPE);
    fn_router_gemm = knob::i(KN::FN_ROUTER_GEMM);
    fn_gqmm_bm = knob::i(KN::FN_GQMM_BM);
    fn_qsa_splits = knob::i(KN::FN_QSA_SPLITS);
    fn_inj_norm = knob::i(KN::FN_INJ_NORM);  // 4 measured no faster (16k prefill) once batches hold 128 tiles
    moe_router_gemm = knob::i(KN::MOE_ROUTER_GEMM);  // the 35B's router as a GEMM from this many rows (0 off)
    // MOE_QA8: an opt-in (21 Nov). GLM-5.3 takes it from GLM_A8 unless the user sets it (a preset's 0 does not count).
    if (cfg.glm && !knob::user_set(KN::MOE_QA8)) { moe_qa8 = glm_a8; knob::note(KN::MOE_QA8, moe_qa8, !knob::set(KN::MOE_QA8)); }
    else moe_qa8 = knob::i(KN::MOE_QA8);
    moe_ogq = knob::i(KN::MOE_OGQ, ogq_default());  // 2 by default on MoE targets (same bits); see ogq_default
    if (!cfg.qwen4 && cfg.experts > 0)  // (Flash-Next prints its line with its other start-up knobs)
      fprintf(stderr, "inferd: MOE_OGQ=%d (%s): MoE prefill %s\n", moe_ogq, knob::set(KN::MOE_OGQ) ? "set explicitly" : "default",
              moe_ogq == 2 ? "on omg_gather with the silu*up epilogue" : moe_ogq == 1 ? "on omg_gather" : "on the gather + qmm path (off)");
    moe_qa8_min = knob::i(KN::MOE_QA8_MIN);
    if (!cfg.qwen4 && knob::is_server()) {  // GDN_TREE_NOPF (default 1 since 26 Nov, identical bits): print the resolved value
      static bool said_nopf = false;
      if (!said_nopf) {
        said_nopf = true;
        fprintf(stderr, "inferd: GDN_TREE_NOPF=%d (%s): token-tree steps %s the GDN prefill-path kernels\n", knob::on(KN::GDN_TREE_NOPF) ? 1 : 0,
                knob::set(KN::GDN_TREE_NOPF) ? "set explicitly" : "default", knob::on(KN::GDN_TREE_NOPF) ? "skip" : "also run");
      }
    }
    moe_qa8_wm = knob::i(KN::MOE_QA8_WM), moe_qa8_wn = knob::i(KN::MOE_QA8_WN);
  }
  int moe_router_gemm = 64;
  bool glm_a8 = false;  // GLM_A8=1: GLM-5.3's int8-activation paths (off by default: exact)
  int fn_gqmm_bm = 0, fn_qsa_splits = 0, fn_inj_norm = 1;
  const char* fn_gqmm_sfx = knob::raw(KN::FN_GQMM_SFX);  // experiments: "_w2" / "_n4" tiles (kernels/moe/fnp_gather.metal)
  // Flash-Next prefill (2026-11-02 night): GDN conv / recurrence kernels for steps of >= fn_gdn_pf rows (fn_gdn_r
  // value rows per simdgroup); the router as a bf16 GEMM for steps of >= fn_router_gemm rows. 0 turns each off.
  int fn_gdn_pf = 16, fn_gdn_r = 4, fn_router_gemm = 64;
  int fn_gdn_pipe = 0;  // FN_GDN_PIPE
  // GDN_PF_ALL (engine-pf 2026-11-02): the Flash-Next prefill GDN kernels (conv per (channel, row), recurrence with
  // FN_GDN_R value rows per simdgroup; same arithmetic, bit-identical) for every GDN model, not just Flash-Next.
  int gdn_pf_all = knob::i(KN::GDN_PF_ALL);
  int qsa_dense = 0;  // QSA_DENSE=1: every row attends densely (the indexer cache is still kept); A/B and timing
  bool on(const char* what) const { return skip.find(what) == std::string::npos; }
  Qwen35Config cfg;
  std::vector<Layer> L;
  // GDN recurrent state in bf16 (STATE_BF16=1, opt-in): half the slot memory and state traffic; the arithmetic stays
  // fp32 in registers. KL vs mlx_lm +0.0001-0.0003 at 8k/32k, flat over 2,048 decode steps (NOTES 2026-11-13).
  bool state_bf16 = knob::on(KN::STATE_BF16);
  size_t state_elem() const { return state_bf16 ? 2 : 4; }
  const char* sk(const char* base) const {  // the state kernel's name for this precision
    static std::map<std::string, std::string> names;
    if (!state_bf16) return base;
    auto& n = names[base];
    if (n.empty()) n = std::string(base) + "_s16";
    return n.c_str();
  }
  QLinear embed, lm_head;
  BufRef final_norm;

  // Capacity: a step carries up to max_tokens token rows from up to max_seqs sequences.
  int max_tokens, max_seqs, n_slots, n_blocks, max_blocks;
  // Activations (sized for max_tokens; logits for max_seqs)
  BufRef qpack;  // packed verify queries for attn_mpp
  // ATTN_HILO (bf16 KV only): 1 = HiLo P in attn_mpp / attn_shared, 3 = HiLo q too (q_lo from attn_prep, packed beside qpack)
  int attn_hilo = 0;
  BufRef qlo, qpack_lo, qpack_sh_lo;
  BufRef qscale;  // IQ: per packed row query scales
  BufRef kbeg, shrow, sh_rows_t, sh_rows_j, sh_tinfo, qpack_sh;  // cascade attention scratch
  BufRef rlog, ridx, rw, rsg, egu_out, eact, edown_out, sh_out, moffs, mperm, minv, mxs;  // MoE scratch
  BufRef x, xn, tmp, attn_part, proj, conv_out, gbuf, betabuf, ybuf, act, qbuf;  // logits: StepDev
  // Step inputs and verify outputs (tok .. out_row, spec .. emit, samp .. vhost, rpos/ext/xin, logits, the tree
  // inputs): StepDev. Here: captured hidden states [T, n_cap * hidden] and the per-GDN-layer verify tapes.
  BufRef hcap;
  // Multi-row attention: sequences with >= flash_rows new rows use MLX's flash kernel over a gathered copy of
  // their KV (rflag marks their rows so attn_gqa skips them).
  BufRef rflag, kv_k, kv_v;
  struct FlashSeq { int seq, row0, n, kL; };
  std::vector<FlashSeq> flash;
  int flash_rows = knob::i(KN::FLASH_ROWS);
  std::vector<int> cap_layers;
  std::vector<BufRef> tape_x, tape_c, tape_g, tape_b;
  size_t mem_tapes = 0;  // bytes of the GDN verify tapes (enable_spec)
  // Token trees (TREE, src/core/tree.h, kernels/attn/tree.metal; 2026-11-02). A sequence with `tree` verifies a draft tree in
  // DFS preorder instead of a chain: per row trow (node index, -1 elsewhere), tpar (parent node), tdep (depth), tanc
  // (ancestor mask); apos = the attention position (pos0 - 1 for tree rows: the main kernels see only the committed
  // context, attn_tree the ancestors); seq_len_g / spec_g hide tree sequences from the chain GDN kernels and replays.
  // Defaults written by set_batch make a tree sequence a chain; set_tree() installs a real tree before the verify runs.
  // (apos .. spec_g: StepDev)
  int n_tree = 0;
  bool tree_only = false;  // every sequence of the step is a tree: the chain GDN kernels are not dispatched at all
  // TREE_SKIP (timing only, wrong results): 1 attn_tree, 2 gdn_conv_tree, 4 gdn_step_tree, 8 tree replays, 16 kv_compact
  int tree_skip = knob::i(KN::TREE_SKIP);
  bool verify = false;
  // The pick ring (refactor X1; core::StepHost::pick / seq_feed): two entries of one int per output row, the per-
  // sequence feed table, and this step's entry (-1: none) / whether any sequence is fed.
  BufRef pick_ring[2], feed_bufs[2];  // one feed table per staging set
  int step_pick = -1;
  bool any_feed = false;
  bool enable_picks() override {
    if (!cfg.qwen4) return false;  // fn-look (main, 25 Nov): Flash-Next only; every other family keeps the host argmax
    if (pick_ring[0].buf) return true;
    for (BufRef& r : pick_ring) r = g.alloc((size_t)std::max(io.max_out, max_seqs) * 4);
    for (BufRef& r : feed_bufs) r = g.alloc((size_t)max_seqs * 4);
    return true;
  }
  const int* picks(int entry) const override { return pick_ring[entry].buf ? pick_ring[entry].ptr<int>() : nullptr; }
  // Lookahead (X1 stage 3): a second staging set for steps of up to max_seqs one-row sequences (alloc_batch), so a
  // step's tables can be written while the previous step still reads its own. Flash-Next: a blind step's PLE n-gram
  // ids are computed on the GPU after tok_feed (ple_ids_gpu, the kernel MTP's drafts use) from the two tokens before
  // each row, which the host does know. Not with the Neural Engine split (such a step runs while it is recorded) and
  // not under PROF_KERNELS (every dispatch is its own command buffer).
  bool look = false, step_blind = false;
  int cur_stage = 0;  // stage_bs[2] (the two sets' buffers and flags) is declared after BatchState
  BufRef la_hist[2], la_ngtab;
  bool enable_lookahead() override {
    if (!cfg.qwen4) return false;  // fn-look: Flash-Next only
    if (look) return true;
    if (!ple_table.mapped.empty()) return false;  // PLE on SSD hashes and reads on the host: no GPU-fed steps
    if (!pick_ring[0].buf || Enc::prof || ane_rows(1) > 0) return false;
    stage_bs[1] = alloc_batch(max_seqs);
    if (ple_ids_buf.buf) {
      stage_bs[1].ple_ids = g.alloc(ple_ids_bytes(max_seqs));
      const std::vector<int64_t> t = ngram.table();
      la_ngtab = g.alloc(t.size() * 8);
      memcpy(la_ngtab.ptr<char>(), t.data(), t.size() * 8);
      for (BufRef& r : la_hist) r = g.alloc((size_t)max_seqs * 2 * 4);
    }
    look = true;
    return true;
  }
  // Every cache buffer (src/cache_store.h; layout: Qwen35Config::cache_layout). The vectors below are the kernels'
  // bindings, resolved from it: recurrent state per GDN layer, KV pools per attention layer.
  CacheStore cache;
  std::vector<BufRef> conv_state, ssm_state, kc, vc;
  // 8-bit KV (KV8=1): int8 K/V in kc/vc plus float scales per (position, kv head) in ks/vs.
  // default since 2026-10-31 (KV8=0: bf16). Gemma-4 defaults to bf16: its attention scale of 1 on normed q/k makes
  // int8 key error flip predictions (KL 1.96 vs 0.06 on a repetition prompt, 2026-11-01).
  bool kv8 = cfg.kv8_wanted();  // GLM: bf16 latent KV
  // 4-bit KV (KV4=1, opt-in; kernels/common/core.metal): signed nibbles with KV8's per-(position, kv head) scales, after a
  // 256-point Hadamard rotation of K (with the queries) and V (the output is rotated back): KV4_ROT bit 1 K, bit 2 V
  // (default 3). Twice the tokens per GiB of KV8. Every attention path reads it (attn_mpp / attn_shared through
  // S = Q K^T with the int4 K pages as the right operand: the tensor ops take int4 only there).
  bool kv4 = cfg.kv4_wanted(kv8);
  int kv4_rot = knob::i(KN::KV4_ROT);
  std::vector<BufRef> ks, vs;
  size_t kv_elem() const { return kv8 ? 1 : 2; }
  size_t kv_bytes(size_t elems) const { return kv4 ? elems / 2 : elems * kv_elem(); }  // bytes of `elems` K or V values
  // KV layout: per layer, one plane per kv head, [Hkv][ns][Dh] (scales [Hkv][ns]); slot = block * KV_BLOCK + t.
  int kv_ns() const { return n_blocks * KV_BLOCK; }
  // 8-bit attention (with KV8): int8 queries x int8 keys on the integer path for verify blocks (ATTN_IQ=0 off).
  // With KV4 the default is bf16 queries (ATTN_IQ=1 forces int8): int8 queries on 4-bit keys took the fox prompt's
  // 8-row verify logits from cos 0.9981 to 0.9896 vs mlx_lm (KV8: 0.9988 either way).
  bool attn_iq = knob::on(KN::ATTN_IQ, !kv4);
  id<MTLComputePipelineState> kvk(const char* name) {
    if (kv4) return g.pso_fc(name, {{20, kv8}, {21, true}, {22, (kv4_rot & 1) != 0}, {23, (kv4_rot & 2) != 0}});
    return g.pso_fc(name, {{20, kv8}});
  }
  // Kernels that only change for a rotated KV4 V (they rotate the attention output back): plain otherwise.
  // (They declare the KV4 function constants, so they are always built specialised; none set = the plain kernel.)
  id<MTLComputePipelineState> rvk(const char* name) { return kv4 && (kv4_rot & 2) ? kvk(name) : g.pso_fc(name, {}); }

  Qwen35(Gpu& g, const Checkpoint& ck, int max_tokens, int max_seqs, int n_slots, int n_blocks, int max_blocks)
      : g(g), cfg(ck.config), max_tokens(max_tokens), max_seqs(max_seqs), n_slots(n_slots), n_blocks(n_blocks),
        max_blocks(max_blocks) {
    // Qwen4-35B-A3B under `fast`: GDN state in bf16 (STATE_BF16) unless the user set it. Measured 4 Dec 2026
    // (results/q4-tune-2026-12-04): KL vs bf16 unchanged (UD-IQ4_XS 0.0398 -> 0.0393, 8-bit 0.0153 -> 0.0159; 8,188
    // positions), 64 agents x 16k +9-11% decode. `exact` keeps the model's fp32 state; other GDN models are unchanged.
    if (cfg.qwen4 && !knob::user_set(KN::STATE_BF16)) {
      const char* pr = knob::raw(KN::INFERD_PRESET);
      if (pr && std::string(pr) == "fast") state_bf16 = true;
    }
    // GLM-5.3: exact by default (2026-11-20, the quality rule: every approximation is a named opt-in). The int8-activation
    // GEMM paths (W4A8 3..255 rows, QA8 dense >= 256 rows, QA8G routed experts, PF8) are off unless asked for, by
    // GLM_A8=1 (all of them, the earlier default) or each knob explicitly. Measured cost on 4k/16k prefill: none on the
    // logit gates; speed: 16k prefill 1,039 tok/s with int8 vs 727 without (results/glm53-prefill-2026-11-20).
    // Since 21 Nov every preset sets these knobs (to 0, or legacy's old values), so only a user's own setting
    // overrides GLM_A8 (knob::user_set); QA8 under GLM_A8 is "where it applies" (-1).
    if (cfg.glm) {
      const bool a8 = knob::i(KN::GLM_A8) != 0;
      if (!knob::user_set(KN::W4A8)) lin.use_w4a8 = a8;
      if (!knob::user_set(KN::QA8)) lin.qa8_on = a8 ? -1 : 0;
      if (!knob::user_set(KN::PF8)) lin.pf8_on = 0;
      knob::note(KN::W4A8, lin.use_w4a8, !knob::set(KN::W4A8));
      if (lin.qa8_on >= 0) knob::note(KN::QA8, lin.qa8_on, !knob::set(KN::QA8));
      knob::note(KN::PF8, lin.pf8_on, !knob::set(KN::PF8));
      glm_a8 = a8;
    }
    knobs();
    std::string P = ck.has("language_model.model.embed_tokens.weight") ? "language_model." : "";
    if (cfg.norm_detect) detect_norm_fold(ck);
    embed = load_qlinear_w(g, ck, {P + "model.embed_tokens"}, !cfg.qwen4);
    if (cfg.qwen4) mixer = load_hyper(ck, P + "model.hyper_connection_mixer.", false);
    lm_head = load_qlinear_w(g, ck, {ck.has(P + "lm_head.weight") ? P + "lm_head" : P + "model.embed_tokens"}, !cfg.qwen4);  // tied: Gemma
    if (!cfg.qwen4) final_norm = ck.load(g, P + "model.norm.weight", cfg.hidden);
    // Cross-tensor shapes (Codex review 2026-11-03, R01): every token id below vocab must have an embedding row and a
    // logit, and the layers' linears must chain through hidden.
    check_linear(embed, P + "model.embed_tokens", -cfg.vocab, cfg.hidden);
    check_linear(lm_head, "lm_head", -cfg.vocab, cfg.hidden);
    int ng = 0, na = 0;
    for (int l = 0; l < cfg.layers; l++) {
      Layer ly = load_layer(ck, P + "model.layers." + std::to_string(l) + ".", l, true);
      ly.idx = ly.linear ? ng++ : na++;
      L.push_back(ly);
    }
    if (cfg.mtp) load_mtp(ck, P, na);
    if (cfg.glm_mtp) load_glm_mtp(knob::raw(KN::GLM_MTP), na);  // GLM-5.3 MTP layer (glm53-decode): pool na
    if (cfg.qwen4 && knob::i(KN::FN_STILE)) {  // IDEAS #65: tile-major scale copies for the decode GEMVs
      size_t bytes = 0;
      static const bool ng = knob::i(KN::FN_STILE) >= 2;  // native group-128 scales for the native-width parts
      int nstn = 0;
      auto st = [&](QLinear& q) { add_stile(g, q, ng); if (q.st.buf != nil) bytes += q.st.buf.length; nstn += q.stn; };
      st(lm_head);
      for (auto& ly : L) { st(ly.in_proj); st(ly.out_proj); st(ly.gate_up); st(ly.down); st(ly.ple_kv); st(ly.iproj); st(ly.qb); }
      if (spec::MtpHead* h = mtp_head.get())
        for (QLinear* q : {&h->ly.in_proj, &h->ly.out_proj, &h->ly.gate_up, &h->ly.down, &h->ly.iproj, &h->fc_e, &h->fc_h}) st(*q);
      if (knob::present(KN::INFERD_DEBUG)) fprintf(stderr, "FN_STILE: %.1f MiB of tile-major scales (%d linears with native group-128 parts)\n", bytes / 1048576.0, nstn);
    }
    // Every cache as data (refactor P9): the store allocates below where each buffer was allocated before (same sizes,
    // same order) and alloc_kv resolves the kernels' kc / vc / ks / vs from it.
    cache.set_layout(cfg.cache_layout(kv8, kv4, state_bf16, cfg.qwen4 && ple_table.W ? kPleHist : 0));
    if (knob::present(KN::INFERD_DEBUG)) fprintf(stderr, "cache layout:\n%s", cache.L.describe().c_str());
    for (auto& ly : L) {  // attn_gqa(_row) are instantiated per (GQ, Dh); attn_paged_nax only for GQ=6, Dh=256
      if (ly.linear) continue;
      const int gq = cfg.hq / ly.hkv;
      if (!((gq == 6 || gq == 4 || gq == 8 || gq == 2 || gq == 12) && ly.dh == 256) && !(gq == 16 && ly.dh == 128) &&
          !(gq == 8 && ly.dh == 512)) use_gqa = false;
      if ((gq != 6 && gq != 8) || ly.dh != 256) use_nax = false;
      nax_g8 = gq == 8;  // attn_paged_nax_*_g8 (35B-A3B)
    }
    if (kv8 && !use_gqa) { fprintf(stderr, "KV8 needs the attn_gqa kernels\n"); exit(1); }
    // Without attn_gqa every attention layer decodes with attn_decode, written for Dh = 256 (32 lanes x 8, tacc[8][256]):
    // any other head size reads past its head or leaves outputs unwritten (Codex review 2026-11-04, R02 audit).
    if (!use_gqa)
      for (auto& ly : L)
        if (!ly.linear && ly.dh != 256) {
          fprintf(stderr, "unsupported attention shape: %d query heads per KV head at head_dim %d has no attn_gqa kernel, "
                          "and the fallback (attn_decode) needs head_dim 256%s\n", cfg.hq / ly.hkv, ly.dh,
                  knob::raw(KN::ATTN_V1) ? " (ATTN_V1 is set)" : "");
          exit(1);
        }
    knobs();  // again: fn_mpp depends on use_gqa
    if (ng == 0) {
    } else if (auto& dt = ck.info(P + "model.layers.0.linear_attn.A_log").dtype; dt != "BF16" && dt != "F32") {
      fprintf(stderr, "expected BF16 or F32 A_log\n");
      exit(1);
    }

    const int B = max_tokens, H = cfg.hidden;
    int pmax = std::max({cfg.gdn_proj(), cfg.attn_proj(), 2 * cfg.inter});
    for (auto& ly : L) pmax = std::max(pmax, ly.proj);
    int amax = std::max({cfg.inter, cfg.lhv * cfg.ldv, cfg.hq * cfg.max_dh()});
    x = g.alloc((size_t)B * H * 2);
    xn = g.alloc((size_t)B * H * 2);
    tmp = g.alloc((size_t)B * H * 2);
    lin.tmp = tmp;  // mode 1 results on the qmm paths go through it
    lin.splitk = g.alloc((size_t)kSplitRows * pmax * 4);  // split-K float partials, S * M <= kSplitRows
    if (lin.use_w4a8) {
      const int kmax = std::max(amax, H);
      lin.a8u = g.alloc((size_t)B * kmax);
      lin.a8x = g.alloc((size_t)B * (kmax / 64) * 8);
      lin.a8_kmax = kmax;
      flip_weights();
    } else if (lin.wx_tiled < 0) {  // auto: dense Qwen3.5/3.6/3.8 on NAX GPUs (27B D10 pass vs R0, results/q27-single-2026-11-21)
      // ROW_INV: the MoE target's dense linears too (tile_weights leaves the shared experts row-major for moe_gu2 / dn2b)
      lin.wx_tiled = (g.nax && cfg.experts == 0 && !cfg.qwen4 && !cfg.glm && !cfg.gemma && !cfg.glimmer) || row_inv ? 2 : 0;
      if (row_inv && !knob::set(KN::WXA16T_RMAX)) lin.wx_rmax = row_inv_rows;
      if (lin.wx_tiled) tile_weights();
    } else if (lin.wx_tiled) {
      tile_weights();  // WXA16_TILED (prototype): exact preset, unflipped weights
    }
    if (!g.nax) {
      // No GPU neural accelerators (M3/M4): MLX's NAX qmm (M >= W4A8_MAX) and flash attention (chunks of more than
      // CHUNK_TILE_MAX rows) give wrong logits at prefill sizes there (a 601-token prompt in one chunk: cos 0.29,
      // top-1 wrong; garbage text in the server), so neither is used: every multi-row chunk runs on attn_shared
      // (mode 6; attn_gqa when that is unavailable), and the quantized GEMMs take bf16 activations through MLX's
      // kernels: 1..WIDE_MAX (5) rows qmv_wide (wide_route, checked first in gemm()), SG_MIN (6) rows and more the
      // simdgroup qmm (kernels/linear/mlx_qmm_sg.metal, what mlx_lm runs on these GPUs); 10 and 11 with SG_TILES=0. matmul2d's
      // int8 path is emulated on Apple9, so W4A8 is unused by default (w4a8_max = SG_MIN below); SG_MIN=0 routes the
      // rows above WIDE_MAX back to W4A8.
      if (!knob::set(KN::W4A8_MAX)) lin.w4a8_max = lin.sg_min > 0 ? lin.sg_min : 1 << 30;
      if (!knob::set(KN::FLASH_ROWS)) flash_rows = 1 << 30;
      if (!knob::set(KN::CHUNK_TILE_MAX)) chunk_tile_max = 1 << 30;
      knob::note(KN::W4A8_MAX, lin.w4a8_max, !knob::set(KN::W4A8_MAX));
      knob::note(KN::FLASH_ROWS, flash_rows, !knob::set(KN::FLASH_ROWS));
      knob::note(KN::CHUNK_TILE_MAX, chunk_tile_max, !knob::set(KN::CHUNK_TILE_MAX));
    }
    proj = g.alloc((size_t)B * pmax * 2);
    if (cfg.qwen4) {
      const size_t HH = (size_t)cfg.hc * H;
      hx = g.alloc((size_t)B * HH * 2);
      hnorm = g.alloc((size_t)B * HH * 2);
      hup = g.alloc((size_t)B * HH * 2);
      hlow = g.alloc((size_t)B * 384 * 2);
      hmix = g.alloc((size_t)B * cfg.hc_low * 2);
      injw = g.alloc((size_t)B * cfg.hc * 4);
      injw_alt = g.alloc((size_t)B * cfg.hc * 4);
      hparts = g.alloc((size_t)B * cfg.hc * 384 * 4);
      blk_out = g.alloc((size_t)B * H * 2);
      if (ple_table.W) {
        ple_ids_buf = g.alloc(ple_ids_bytes(B));
        ple_ids_rows = B;
        ple_emb = g.alloc((size_t)B * ngram.heads * ple_table.W * 2);
        ple_kvout = g.alloc((size_t)B * (HH + H) * 2);
        ple_k = g.alloc((size_t)B * HH * 2);
        ple_gv = g.alloc((size_t)B * HH * 2);
        ple_state = cache.alloc_slot(g, cache.slot_spec("ple"), n_slots);  // n_slots x kPleHist x HH bf16
        memset(ple_state.ptr<char>(), 0, (size_t)n_slots * kPleHist * HH * 2);
      }
    }
    if (cfg.sandwich()) {
      blk_out = g.alloc((size_t)B * H * 2);
      ones = const_buf(H, 1.f);
    }
    if (cfg.experts) {
      const size_t R = (size_t)B * cfg.topk;
      rlog = g.alloc((size_t)B * (cfg.experts + 1) * 4);
      ridx = g.alloc(R * 4);
      rw = g.alloc(R * 4);
      rsg = g.alloc((size_t)B * 4);
      egu_out = g.alloc(R * 2 * cfg.moe_inter * 2);
      eact = g.alloc(R * cfg.moe_inter * 2);
      edown_out = g.alloc(R * H * 2);
      sh_out = g.alloc((size_t)B * H * 2);
      moffs = g.alloc((size_t)cfg.experts * 4);
      mperm = g.alloc(R * 4);
      minv = g.alloc(R * 4);
      mxs = g.alloc(R * H * 2);
      if (knob::i(KN::MOE_OGQ, ogq_default())) {  // MOE_OGQ: tiles of >= 64 rows: R / 64 + E (+1) per list
        for (auto& t : ogq_tiles) t = g.alloc((R / 64 + cfg.experts + 2) * 16);
        ogq_cnt = g.alloc(16);
        ogq_rmap = g.alloc(R * 4);
      }
      if (cfg.topk <= 16) moe_act2 = g.alloc((size_t)8 * (cfg.topk + 1) * cfg.moe_inter * 2);
      // MOE_STATS=1: one plan per layer, so the unique-expert count of every layer's step can be read back (moe_uniq)
      moe_stats = knob::i(KN::MOE_STATS);
      if (cfg.topk <= 16) moe_plan_buf = g.alloc((size_t)(1 + 8 * cfg.topk * 9) * 4 * (moe_stats ? cfg.layers + 1 : 1));
      if (row_inv && cfg.topk <= 16) {  // ROW_INV unique-expert path (moe_qwen.h encode_moe_rinv), steps of 2..row_inv_rows rows
        const size_t R1 = (size_t)row_inv_rows, NM = R1 * cfg.topk;
        moe_planu = g.alloc((2 + 3 * NM) * 4);
        moe_actu = g.alloc(R1 * (cfg.topk + 1) * cfg.moe_inter * 2);
        moe_doutu = g.alloc(R1 * (cfg.topk + 1) * H * 2);
      }
    }
    if (const int units = ane_units_default(); !cfg.experts && units > 0 && B >= 512 &&
        L[0].gate_up.bits == 4 && cfg.hidden % AneFfn::SEG == 0)
      ane = new AneFfn(g, cfg.hidden, cfg.inter, units, std::min(B, 2048));
    attn_part = g.alloc((size_t)std::max(kAttnPartRows, B) * cfg.hq * (cfg.max_dh() + 2) * 4);
    if (qsa_on) {
      for (auto& ly : L) if (!ly.linear && !ly.has_qsa) { fprintf(stderr, "QSA: an attention layer has no indexer\n"); exit(1); }
      if (mtp_head && !mtp_head->ly.has_qsa) { fprintf(stderr, "QSA: the MTP layer has no indexer\n"); exit(1); }
      const int Di = cfg.qsa_dim, Hi = cfg.qsa_heads;
      qsa_proj = g.alloc((size_t)B * (Hi + 1) * Di * 2);
      qsa_iq = g.alloc((size_t)B * Hi * Di * 4);
      qsa_sel = g.alloc((size_t)B * cfg.qsa_topk * 4);
      qsa_rows = g.alloc((size_t)B * 4);
      // score scratch: rows x groups (float), processed in row groups that fit (QSA_SC_MB, default 64)
      const size_t maxnb = (size_t)max_blocks * KV_BLOCK / cfg.qsa_ratio;
      qsa_sc_bytes = std::min((size_t)knob::strict(KN::QSA_SC_MB) << 20, (size_t)B * maxnb * 4);  // bounded (R03)
      qsa_sc_bytes = std::max(qsa_sc_bytes, maxnb * 4);
      qsa_sc = g.alloc(qsa_sc_bytes);
      qsa_gmax = knob::i(KN::QSA_GATHER) && fn_mpp ? std::min(B, knob::i(KN::QSA_GATHER_MAX)) : 0;
      if (qsa_gmax) {
        qsa_P = (cfg.qsa_dense_end() + KV_BLOCK - 1) / KV_BLOCK;
        // union tiles: 4 rows' groups (4 K) x ratio tokens plus the rows' tail span (< 2 ratio)
        qsa_P2 = (4 * cfg.qsa_topk * cfg.qsa_ratio + 2 * cfg.qsa_ratio + KV_BLOCK - 1) / KV_BLOCK;
        // 128 union tiles per batch (was 32: a 2,048-row prefill chunk ran 16 batches of 64 threadgroups one after
        // another; 128 took 16k real-text prefill 4.69 -> 4.37 s, 2026-11-02 night; scratch ~1 GiB)
        qsa_umax = knob::i(KN::QSA_UNION) ? std::min(B, knob::i(KN::QSA_UNION_MAX)) : 0;
        const size_t ns2 = std::max((size_t)qsa_gmax * qsa_P, (size_t)qsa_umax * qsa_P2) * KV_BLOCK, H = cfg.hkv;
        qsa_ns2 = (int)ns2;
        qsa_ustart = g.alloc((size_t)B * 4);
        qsa_ulen = g.alloc((size_t)B * 4);
        qsa_ulist = g.alloc((size_t)std::max(1, qsa_umax) * 4 * cfg.qsa_topk * 4);
        // QSA_IX / FN_ATTN_ROW1 (kernels/model/qsa_ix.metal: D 256, groups of 4, bf16 or 8-bit KV, no window). The row
        // lists are allocated whenever the model is eligible, so BENCH_VARIANTS can switch the knobs on one load.
        ix_ok = qsa_umax && !kv4 && cfg.dh == 256 && cfg.qsa_ratio == 4;
        row1_ok = ix_ok && fn_mpp;
        for (auto& ly : L) if (!ly.linear && ly.window) row1_ok = false;
        if (ix_ok) { qsa_ixrows = g.alloc((size_t)B * 4); row1_rows = g.alloc((size_t)B * 4); }
        knobs_ix();
        qsa_ucnt = g.alloc((size_t)std::max(1, qsa_umax) * 4);
        qsa_gmask = g.alloc((size_t)std::max(1, qsa_umax) * qsa_P2 * KV_BLOCK);
        qsa_gk = g.alloc(ns2 * H * cfg.dh * kv_elem());
        qsa_gv = g.alloc(ns2 * H * cfg.dh * kv_elem());
        qsa_gks = g.alloc(kv8 ? ns2 * H * 4 : 16);
        qsa_gvs = g.alloc(kv8 ? ns2 * H * 4 : 16);
        qsa_gbt = g.alloc(ns2 / KV_BLOCK * 4);  // identity page table over the scratch pool
        for (size_t i = 0; i < ns2 / KV_BLOCK; i++) qsa_gbt.ptr<int>()[i] = (int)i;
        qsa_gpos = g.alloc((size_t)B * 4);
        qsa_gflag = g.alloc((size_t)B * 4);
        memset(qsa_gflag.ptr<int>(), 0, (size_t)B * 4);
        qsa_gstart = g.alloc((size_t)qsa_gmax * 4);
        qsa_glen = g.alloc((size_t)qsa_gmax * 4);
        const size_t qt = std::max(qsa_gmax, qsa_umax);
        qsa_gq = g.alloc(qt * H * 48 * cfg.dh * 2);
        qsa_gqs = g.alloc(qt * H * 48 * 4);
        qsa_gkb = g.alloc((size_t)qsa_gmax * 4);
        memset(qsa_gkb.ptr<int>(), 0, (size_t)qsa_gmax * 4);
      }
    }
    qpack = g.alloc((size_t)max_seqs * cfg.hkv * 48 * cfg.dh * 2);  // attn_mpp: 8 rows x 6 heads per kv head
    qscale = g.alloc((size_t)max_seqs * cfg.hkv * 48 * 4);
    {  // cascade (shared-prefix attention): per-sequence key starts, per-row flags, 64-row tiles of (row, head)
      const int max_tiles = (max_tokens * 6 + 47) / 48 + max_seqs;
      kbeg = g.alloc((size_t)max_seqs * 4);
      shrow = g.alloc((size_t)max_tokens * 4);
      sh_rows_t = g.alloc((size_t)max_tiles * 48 * 4);
      sh_rows_j = g.alloc((size_t)max_tiles * 48 * 4);
      sh_tinfo = g.alloc((size_t)max_tiles * 8);
      qpack_sh = g.alloc((size_t)max_tiles * cfg.hkv * 48 * cfg.dh * 2);
      memset(shrow.ptr<int>(), 0, (size_t)max_tokens * 4);
      memset(kbeg.ptr<int>(), 0, (size_t)max_seqs * 4);
    }
    conv_out = g.alloc((size_t)B * cfg.conv_dim() * 2);
    gbuf = g.alloc((size_t)B * cfg.lhv * 4);
    betabuf = g.alloc((size_t)B * cfg.lhv * 4);
    ybuf = g.alloc((size_t)B * cfg.lhv * cfg.ldv * 2);
    act = g.alloc((size_t)B * amax * 2);
    qbuf = g.alloc((size_t)B * cfg.hq * cfg.max_dh() * 2);
    attn_hilo = kv8 || kv4 || cfg.qwen4 ? 0 : knob::i(KN::ATTN_HILO);
    if (attn_hilo & 2) {
      qlo = g.alloc((size_t)B * cfg.hq * cfg.max_dh() * 2);
      qpack_lo = g.alloc(qpack.buf.length);
      qpack_sh_lo = g.alloc(qpack_sh.buf.length);
    }
    if (cfg.glm) {
      int qbn = 0;
      for (auto& ly : L) qbn = std::max(qbn, ly.qb.N);
      glm_qr = g.alloc((size_t)B * cfg.glm_qlora * 2);
      glm_qb = g.alloc((size_t)B * qbn * 2);
      glm_qa = g.alloc((size_t)B * cfg.hq * 576 * 2);
      glm_ol = g.alloc((size_t)B * cfg.hq * 512 * 2);
      glm_part_rows = std::max(B, 256);  // row x split partials of glm_attn: [rows][64][512 + 2] f32
      glm_part = g.alloc((size_t)glm_part_rows * cfg.hq * 514 * 4);
      glm_slots = g.alloc((size_t)B * 2048 * 4);  // glm_smla: selected cache slots per row (-1 past the row's count)
      glm_nk = g.alloc((size_t)B * 4);
      glm_rb = g.alloc((size_t)B * 8);  // glm_idx_score_tc: (first row, rows) per 16-row block of one sequence
      glm_iw = g.alloc((size_t)B * 32 * 4);
      glm_sel = g.alloc((size_t)B * 2048 * 4);
      glm_cnt = g.alloc((size_t)B * 4);
      // indexer score scratch: rows x context (float), processed in row groups that fit (GLM_SC_MB, default 1024)
      glm_sc_bytes = (size_t)knob::strict(KN::GLM_SC_MB) << 20;
      glm_sc_bytes = std::max(glm_sc_bytes, (size_t)max_blocks * KV_BLOCK * 4);
      glm_sc = g.alloc(glm_sc_bytes);
      for (int i = 0; i < B; i++) glm_cnt.ptr<int>()[i] = -1;
      // Decode attention (steps < GLM_SMLA_ROWS rows) on LatentMqaDecode: fp32 S / P / PV split over chunks of
      // GLM_LMQA keys, fixed-order combine (run-to-run deterministic and batch invariant). Key set = glm_attn's: every
      // visible key (glm_cnt < 0) or the indexer's ascending top-2048 (glm_sel). Planned for 2,048 keys at every step:
      // the most any row attends to, and chunks past a row's keys add exactly 0, so the bits do not depend on the step.
      if (glm_rows2 & 2) lin.qmv_min_rows = 2;  // GLM_ROWS2 bit 2: the shared GEMV at M = 1 on qmv4_r2
      if (glm_rows2 & 32) lin.qmv_strict = true;  // bit 32: the 4-bit GEMV at M <= 2 on glm_qmv4x (strict math)
      if ((glm_rows2 & 96) == 96) lin.qmv_max = 4;  // bit 64: ... and at M 3 / 4 (instead of W4A8)
      if (glm_oproj_sk > 1 || glm_inproj_sk > 1) {
        int n = 0;
        for (auto& ly : L) n = std::max(n, ly.in_proj.N);
        glm_skp_bytes = (size_t)std::max(glm_oproj_sk, glm_inproj_sk) * glm_sk_rows() * std::max(cfg.hidden, n) * 4;
        glm_skp = g.alloc(glm_skp_bytes);
      }
      if (const int C = knob::i(KN::GLM_LMQA); C > 0) {
        ops::LmqaShape ls;
        ls.H = cfg.hq, ls.DK = 576, ls.DV = 512, ls.C = C, ls.scale = 1.f / 16.f;
        glm_lmqa = std::make_unique<ops::LatentMqaDecode>(g, ls);  // LmqaPolicy::Invariant: the fp32 path at every B
        glm_lm_rows = std::min(B, std::max(1, knob::i(KN::GLM_SMLA_ROWS) - 1));
        glm_lm_scr = g.alloc(glm_lmqa->plan(glm_lm_rows, 2048).scratch_bytes);
      }
      if (g.nax && knob::i(KN::GLM_TC_ROWS) > 0) {  // bf16 copies of embed_q / unembed_out for the prefill GEMMs
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        std::vector<Layer*> tl;
        for (auto& ly : L) tl.push_back(&ly);
        if (glm_mtp_head) tl.push_back(&glm_mtp_head->ly);
        for (Layer* lp : tl) {
          Layer& ly = *lp;
          for (int w = 0; w < 2; w++) {
            const MoeW& m = w ? ly.unembed_out : ly.embed_q;
            BufRef out = g.alloc((size_t)m.E * m.N * m.K * 2);
            int nk[2] = {m.N, m.K};
            e.k("glm_dequant_mq").buf(0, m.wq).buf(1, m.s).buf(2, m.b).buf(3, out).args(4, nk);
            e.threads(S3(m.K, m.N, m.E), S3(64, 4, 1));
            (w ? ly.unembed_d : ly.embed_qd) = out;
          }
        }
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
      }
    }
    io.max_out = max_seqs;
    io.logits = g.alloc((size_t)io.max_out * cfg.vocab * 2);
    io.spec = g.alloc(max_seqs * 4);
    io.samp = g.alloc(max_seqs * 16);
    io.out_base = g.alloc(max_seqs * 4);
    io.commit = g.alloc(max_seqs * 4);
    io.vhost = g.alloc(max_seqs * 4);
    memset(io.vhost.ptr<int>(), 0xff, max_seqs * 4);  // -1: nothing for the host until a verify step says so
    io.emit = g.alloc(max_seqs * kMaxBlock * 4);
    io.pred = g.alloc(io.max_out * 4);
    io.tok = g.alloc(B * 4);
    io.pos = g.alloc(B * 4);
    io.tseq = g.alloc(B * 4);
    rflag = g.alloc(B * 4);
    io.rpos = g.alloc(B * 3 * 4);
    io.ext = g.alloc(B * 4);
    io.xin = g.alloc((size_t)B * H * 2);
    kv_k = g.alloc((size_t)max_blocks * KV_BLOCK * cfg.max_hd() * 2);
    kv_v = g.alloc((size_t)max_blocks * KV_BLOCK * cfg.max_hd() * 2);
    io.slot = g.alloc(max_seqs * 4);
    io.seq_start = g.alloc(max_seqs * 4);
    io.seq_len = g.alloc(max_seqs * 4);
    io.out_row = g.alloc(std::max(max_seqs * kMaxBlock, 2 * kMaxTree) * 4);  // (token trees: up to kMaxTree rows)
    io.block_table = g.alloc((size_t)max_seqs * max_blocks * 4);
    ms_tab = g.alloc(16);
    if (knob::i(KN::MID_SNAP) < 0 || knob::i(KN::MID_SNAP) >= 2) ms_tab2 = g.alloc((size_t)kMs2Regions * max_seqs * 4);  // MID_SNAP=2 tables
    rs_tab = g.alloc((size_t)max_seqs * 2 * 4);  // SNAP_CAPTURE: per verify sequence (k, dst slot)
    for (int i = 0; i < 2 * max_seqs; i++) rs_tab.ptr<int>()[i] = -1;
    for (int i = 0; i < ng; i++) {
      conv_state.push_back(cache.alloc_slot(g, cache.slot_spec(("gdn" + std::to_string(i) + ".conv").c_str()), n_slots));
      ssm_state.push_back(cache.alloc_slot(g, cache.slot_spec(("gdn" + std::to_string(i) + ".ssm").c_str()), n_slots));
    }
    alloc_kv(n_blocks);
      ck.finish_load();  // a conversion-cache write completes here (LOAD_CACHE)
    if (const std::string cs = ck.summary(); !cs.empty()) fprintf(stderr, "%s\n", cs.c_str());  // converted load (LOAD_QUANT / HF)
  }

  // One decoder layer from tensors under prefix p. l: its index for per-layer config (window, rope, head shape);
  // ple_ok: load the per-layer n-gram embedding if l is a PLE layer. The caller sets idx.
  // GLM-5.3 layer (MLX 4-bit g64 checkpoint). Fusions made at load (the engine's format, nothing stored): one GEMM
  // [q_a | kv_a | idx.wk | idx.weights_proj] and one [q_b | idx.wq_b]; experts' gate|up stacked per expert.
  Layer load_layer_glm(const Checkpoint& ck, const std::string& p, int l) {
    Layer ly;
    ly.linear = false;
    ly.hkv = 1, ly.dh = 256, ly.rot = cfg.rot, ly.theta = cfg.theta;
    ly.glm_full = cfg.glm_full[l];
    ly.glm_dense = l < cfg.glm_dense;
    const std::string a = p + "self_attn.", ix = a + "indexer.";
    ly.in_norm = ck.load(g, p + "input_layernorm.weight", cfg.hidden);
    ly.post_norm = ck.load(g, p + "post_attention_layernorm.weight", cfg.hidden);
    if (ly.glm_full) {
      ly.in_proj = load_qlinear_any(g, ck, {a + "q_a_proj", a + "kv_a_proj_with_mqa", ix + "wk", ix + "weights_proj"}, 0, false, true);
      ly.qb = load_qlinear_any(g, ck, {a + "q_b_proj", ix + "wq_b"}, 0, false, true);
      ly.ikn_w = ck.load(g, ix + "k_norm.weight", 128);
      ly.ikn_b = ck.load(g, ix + "k_norm.bias", 128);
    } else {
      ly.in_proj = load_qlinear_any(g, ck, {a + "q_a_proj", a + "kv_a_proj_with_mqa"}, 0, false, true);
      ly.qb = load_qlinear_any(g, ck, {a + "q_b_proj"}, 0, false, true);
    }
    ly.q_norm = ck.load(g, a + "q_a_layernorm.weight", cfg.glm_qlora);
    ly.k_norm = ck.load(g, a + "kv_a_layernorm.weight", 512);
    ly.embed_q = load_moe(g, ck, {a + "embed_q"});
    ly.unembed_out = load_moe(g, ck, {a + "unembed_out"});
    if (ly.embed_q.E != cfg.hq || ly.embed_q.N != 512 || ly.embed_q.K != 192 || ly.embed_q.bits != 4 ||
        ly.unembed_out.E != cfg.hq || ly.unembed_out.N != 256 || ly.unembed_out.K != 512 || ly.unembed_out.bits != 4)
      ck.reject(a + "embed_q/unembed_out", "unexpected shape (GLM-5.3 4-bit g64 expected)");
    ly.out_proj = load_qlinear_any(g, ck, {a + "o_proj"}, 0, false, true);
    ly.proj = ly.in_proj.N;
    if (ly.glm_dense) {
      ly.gate_up = load_qlinear_any(g, ck, {p + "mlp.gate_proj", p + "mlp.up_proj"}, 0, false, true);
      ly.down = load_qlinear_any(g, ck, {p + "mlp.down_proj"}, 0, false, true);
    } else {
      ly.gate_up = load_qlinear_any(g, ck, {p + "mlp.shared_experts.gate_proj", p + "mlp.shared_experts.up_proj"}, 0, false, true);
      ly.down = load_qlinear_any(g, ck, {p + "mlp.shared_experts.down_proj"}, 0, false, true);
      std::vector<uint16_t> rows;
      append_bf16_rows(ck, p + "mlp.gate", rows, cfg.hidden);
      if ((int)rows.size() != cfg.experts * cfg.hidden) ck.reject(p + "mlp.gate.weight", "router rows != n_routed_experts");
      ly.router.E = 1, ly.router.K = cfg.hidden, ly.router.bits = 16, ly.router.N = cfg.experts;
      ly.router.wq = g.alloc(rows.size() * 2);
      memcpy(ly.router.wq.ptr<char>(), rows.data(), rows.size() * 2);
      ly.router.s = ly.router.b = ly.router.wq;
      ck.need_dtype(p + "mlp.gate.e_score_correction_bias", "F32");
      ly.ebias = ck.load(g, p + "mlp.gate.e_score_correction_bias");
      ly.egu = load_moe(g, ck, {p + "mlp.switch_mlp.gate_proj", p + "mlp.switch_mlp.up_proj"});
      ly.edown = load_moe(g, ck, {p + "mlp.switch_mlp.down_proj"});
      if (ly.egu.E != cfg.experts || ly.egu.N != 2 * cfg.moe_inter || ly.egu.K != cfg.hidden || ly.edown.N != cfg.hidden ||
          ly.edown.K != cfg.moe_inter)
        ck.reject(p + "mlp.switch_mlp", "expert stack shape");
    }
    return ly;
  }
  Layer load_layer(const Checkpoint& ck, const std::string& p, int l, bool ple_ok);
  // A linear's [N, K] against the model's geometry (n < 0: at least -n rows, the embedding / lm_head may be padded;
  // 0: not checked). The kernels index by the config's dimensions, so a mismatch is a GPU out-of-bounds read.
  void check_linear(const QLinear& q, const std::string& name, int n, int k) const;
  void check_layer(const Checkpoint& ck, const std::string& p, const Layer& ly) const;

  // Flash-Next MTP head (mtp.*, MTP=1): a spec::MtpHead (src/spec/mtp_head.h), loaded here at the same point as
  // before P13b (same allocation order) and flipped with this model's linears; its layer's KV pool is the
  // CacheLayout pool one past the target's attention layers. Driven by models/qwen4/mtp.h through spec::LayerRunner.
  std::unique_ptr<spec::MtpHead> mtp_head;
  void load_mtp(const Checkpoint& ck, const std::string& P, int na);
  // GLM-5.3 MTP layer (GLM_MTP=<dir>, models/qwen35/glm_mtp_head.h): loaded and quantized here, KV pool `pool`; driven by
  // models/qwen35/glm_mtp.h (GlmMtpDrafter) through run_layer.
  std::unique_ptr<GlmMtpHead> glm_mtp_head;
  void load_glm_mtp(const std::string& dir, int pool);
  // spec::LayerRunner: the head's layer / mixer on the drafter's hidden buffer in place of hx (as MtpDrafter did).
  void run_layer(Enc& e, id<MTLCommandBuffer> __strong& cb, Layer& ly, BufRef& hidden, int T, int S) override {
    if (cfg.glm) {  // GLM-5.3's MTP layer: on the drafter's hidden rows in place of the residual x
      std::swap(x, hidden);
      encode_layer_glm(e, ly, -1, T);
      lin.flush_split(e);
      std::swap(x, hidden);
      return;
    }
    std::swap(hx, hidden);
    AttnArgs aa = attn_args(T);
    GdnArgs ga{S, cfg.lhk, cfg.lhv, cfg.ldk, cfg.ldv, cfg.conv_dim(), cfg.gdn_proj(), cfg.eps, 0, 1};
    encode_layer(e, cb, ly, -1, T, S, aa, ga);
    lin.flush_split(e);
    std::swap(hx, hidden);
  }
  void run_mixer(Enc& e, const Layer::Hyper& mx, BufRef& hidden, int T, const BufRef& out) override {
    std::swap(hx, hidden);
    hyper_pre(e, mx, T, false, out);
    std::swap(hx, hidden);
  }

  // The paged KV pool (re-sized by the server when it sizes the pool from what is left of the GPU budget).
  void alloc_kv(int nb) override {
    n_blocks = nb;
    cache.alloc_blocks(g, nb);  // pool by pool: K, V, K scales, V scales (placeholders where absent)
    bind_kv();
  }
  // Elastic KV (ELASTIC_KV): the same pool as a virtual nb-block space whose extents are mapped by kv_extent.
  std::string alloc_kv_elastic(int nb, int extent_blocks, int page_kb) override {
    n_blocks = nb;
    const std::string why = cache.alloc_blocks_sparse(g, nb, extent_blocks, page_kb);
    if (!why.empty()) return why;
    bind_kv();
    return "";
  }
  bool kv_extent(int e, bool on) override { return cache.extent(g, e, on); }
  size_t kv_extent_bytes() const override { return cache.heap_bytes; }
  // Resolve the kernels' kc / vc / ks / vs (and the QSA index-key regions) from the cache store.
  void bind_kv() {
    kc = cache.kc, vc = cache.vc, ks = cache.ks, vs = cache.vs;
    for (const Layer* ly : kv_layers())  // the layout must be what the kernels index (Layer::idx, hkv x dh)
      if (const int si = cache.L.find(ly->idx, 0); si < 0 || (!cfg.glm && (cache.L.specs[si].planes != ly->hkv ||
                                                                       cache.L.specs[si].row_elems != ly->dh))) {
        fprintf(stderr, "cache layout: pool %d does not match its layer (%d x %d)\n", ly->idx, ly->hkv, ly->dh);
        abort();
      }
    if (cfg.glm) return;
    // QSA index keys: extra KV planes of the target's geometry (cfg.qsa_chunks), after every real layer's pool
    qsa_loc.clear();
    if (qsa_on) {
      const int planes = cfg.qsa_planes(kv8), H = cfg.hkv, base = (int)kc.size() - planes;  // the last pools (layout)
      const size_t SB = (size_t)cfg.dh * kv_elem();  // bytes per slot of a head plane
      auto ch = cfg.qsa_chunks(kv8);
      const int n = cfg.qsa_layers();
      auto ref = [&](std::pair<int, size_t> c) {
        const int r = c.first, pl = r / (2 * H), which = (r / H) % 2, h = r % H;
        return (which ? vc : kc)[base + pl].at((size_t)h * kv_ns() * SB + c.second);
      };
      for (int i = 0; i < n; i++) qsa_loc.push_back({ref(ch[i]), ref(ch[n + i])});
      qsa_blk = (int)(KV_BLOCK * SB / 2);
    }
  }
  // QSA: per attention layer (index Layer::idx; the MTP layer's is the last) its raw and pooled index-key regions,
  // bound at block 0; consecutive KV blocks are qsa_blk bf16 elements apart in both.
  // GLM-5.3 scratch: q_a normed [B, 2048]; [q_b | indexer q] [B, 20480]; absorbed queries [B, 64, 576]; latent outputs
  // [B, 64, 512]; indexer head weights [B, 32] f32; selections [B, 2048] / counts [B] (-1: all visible keys);
  // indexer scores (row groups x context, f32).
  BufRef glm_qr, glm_qb, glm_qa, glm_ol, glm_iw, glm_sel, glm_cnt, glm_sc, glm_part, glm_slots, glm_nk, glm_rb;
  std::unique_ptr<ops::LatentMqaDecode> glm_lmqa;  // GLM_LMQA > 0: decode attention (glm53-decode)
  BufRef glm_lm_scr;
  int glm_lm_rows = 0;  // most rows a LatentMqaDecode step takes (its scratch is sized for them)
  BufRef glm_skp;  // split-K partials of the attention output projection (GLM_OPROJ_SK)
  size_t glm_skp_bytes = 0;
  int glm_oproj_sk = knob::i(KN::GLM_OPROJ_SK), glm_inproj_sk = knob::i(KN::GLM_INPROJ_SK);
  int glm_rows2 = knob::i(KN::GLM_ROWS2);
  int glm_sk_rows() const { return (glm_rows2 & 80) == 80 ? 4 : 2; }  // split-K matvec rows (bit 64 with 16: up to 4)  // verify == plain: one-row steps on the two-row instantiations (bits in config.h)
  int glm_part_rows = 0, glm_attn_tgs = knob::i(KN::GLM_ATTN_TGS);  // threadgroups to aim for in a step's attention
  size_t glm_sc_bytes = 0;
  bool qsa_on = cfg.qsa;
  struct QsaLoc { BufRef raw, pool; };
  std::vector<QsaLoc> qsa_loc;
  int qsa_blk = 0;
  BufRef qsa_proj, qsa_iq, qsa_sel, qsa_rows, qsa_sc;  // index projection [T, 5 Di]; queries; selections; sparse rows; scores
  int qsa_nsp = 0, qsa_maxnb = 0;  // this step's sparse rows and their most complete groups
  int qsa_maxn = 0;  // the most rows any sequence with sparse rows has in this step (> 8: a prefill chunk)
  size_t qsa_sc_bytes = 0;
  // Gathered path (QSA_GATHER, default on with fn_mpp): steps of at most qsa_gmax sparse rows copy each row's selected
  // K/V into a contiguous pool (qsa_gk / qsa_gv, P pages per row) and run attn_fn on it; more rows (prefill) use
  // attn_qsa. qsa_g*: per-row virtual batch (pos, flag indexed by the real row; start / len per sparse row).
  int qsa_gmax = 0, qsa_P = 0, qsa_ns2 = 0;
  BufRef qsa_gk, qsa_gv, qsa_gks, qsa_gvs, qsa_gbt, qsa_gpos, qsa_gflag, qsa_gstart, qsa_glen, qsa_gq, qsa_gqs, qsa_gkb;
  // Union tiles (QSA_UNION, default on with the gathered path; contexts up to 128k): up to 4 consecutive sparse rows of
  // a sequence share one attn_fn tile over the union of their selections, with a per-key row mask (attn_fn MASK).
  // qsa_ustart / qsa_ulen: the step's tiles (host); qsa_ulist / qsa_ucnt: unions; qsa_gmask: mask bytes per key.
  int qsa_umax = 0, qsa_P2 = 0, qsa_nu = 0;
  int qsa_ulrows = 0;  // the most rows in one union tile this step (bounds the union: rows x qsa_dense_end keys)
  BufRef qsa_ustart, qsa_ulen, qsa_ulist, qsa_ucnt, qsa_gmask;
  // Indexed in-place path (QSA_IX, kernels/model/qsa_ix.metal): the sparse rows of sequences feeding more than
  // kMaxBlock rows (prefill chunks) are listed in qsa_ixrows and take qsa_ix; the union tiles are built from the
  // other sparse rows only (qsa_isix[i]: sparse row i is on the indexed path). Needs the union path for the rest.
  int qsa_ix = 0, qsa_ix_hpt = 1, qsa_nix = 0;
  // FN_ATTN_ROW1: one-row sequences (plain decode, MTP draft passes) take attn_row1, which stores the row's output
  // itself: such rows get rflag 1 ("output written directly"), are listed in row1_rows, and stay off the tiles
  // (qsa_isix 2 when sparse; they keep their place in qsa_rows for score / select). qsa_noff: sparse rows off the
  // tiles (indexed prefill rows + sparse one-row sequences). n_mode0 / n_direct: rows on attn_gqa_row / rows whose
  // output needs no attn_combine (flash, attn_row1): with the knob on, launches nobody needs are not encoded.
  int fn_row1 = 0, n_row1 = 0, qsa_noff = 0, n_mode0 = 0, n_direct = 0;
  BufRef row1_rows;
  int dbg_splits = 0;  // the last encode_attn's partial splits (tools/qsa_ix_test reads attn_part with it)
  BufRef qsa_ixrows;
  std::vector<uint8_t> qsa_isix;
  // QSA_SCORE_NX: per sparse row, its sequence's first row when the sequence has more than kMaxBlock rows in the step
  // (a prefill chunk; its rows are scored on the tensor units in runs of one sequence), else -1 (qsa_score). Kept
  // with the batch state: encode_qsa reads it.
  std::vector<int> qsa_pfkey;
  int qsa_npf = 0;  // sparse rows of prefill chunks this step
  bool qsa_snx = false;

  // GPU copy of one slot's recurrent state (conv + GDN) to another: prefix-cache snapshot and restore.
  size_t ple_slot_bytes() const { return ple_state.buf ? (size_t)kPleHist * cfg.hc * cfg.hidden * 2 : 0; }
  // Slot state (PLE history, then conv + GDN per layer) through the CacheStore: snapshot, restore, reset.
  void encode_copy_slot(id<MTLBlitCommandEncoder> b, int src, int dst) { cache.encode_copy_slot(b, src, dst); }
  void encode_zero_slot(id<MTLBlitCommandEncoder> b, int s) { cache.encode_zero_slot(b, s); }
  size_t slot_bytes() const override { return cache.L.slot_bytes(); }
  // The layers that own a KV pool (attention layers, then the MTP layer), Layer::idx = their pool.
  std::vector<const Layer*> kv_layers() const {
    std::vector<const Layer*> r;
    for (auto& ly : L) if (!ly.linear) r.push_back(&ly);
    if (mtp_head) r.push_back(&mtp_head->ly);
    if (glm_mtp_head) r.push_back(&glm_mtp_head->ly);
    return r;
  }

  // Allocate what speculative verify needs: logits/argmax for every row of up to max_seqs blocks, the hidden
  // capture for the drafter, and a tape per GDN layer.
  // rows > 0 (the server: core::SpecSizing, the most verify rows its block policy ever plans in a step)
  // sizes the logits and the GDN tapes for those rows instead of max_seqs x block and every row of a step (max_tokens).
  // The tapes were most of the drafter's cost: 48 GDN layers x 41 KB a row x 2,304 rows = 4.3 GiB on a 16-sequence
  // mini (2026-11-02), where at most 128 rows ever need replaying. Steps with more rows than the tapes hold (a prefill
  // chunk next to verify blocks) run the GDN kernels on the ordinary scratch and copy the verify rows, which the
  // scheduler puts first, into the tapes (tape_save).
  int spec_rows = 0, tape_rows = 0;  // io.spec_end: end of the step's last speculative row (set_batch)
  bool spec_sized = false;            // spec_rows came from core::SpecSizing (the server), not the max_seqs x 16 default
  bool tape_force = knob::on(KN::TAPE_COPY);  // test: every verify step on the copy path
  BufRef tape_xs;  // copy mode: the conv inputs of every row (tape_x's stand-in)
  // Debug (DUMP_LAYERS in decode_test check): the residual after each listed layer, for every row of the last step.
  void debug_capture(const std::vector<int>& layers) {
    cap_layers = layers;
    hcap = g.alloc((size_t)max_tokens * layers.size() * cfg.hidden * 2);
  }
  // Drafter taps (spec::TargetTaps, refactor P13): what DFlash2 reads and runs of this model.
  spec::TargetTaps* taps() override { return this; }
  const QLinear& embedding() const override { return embed; }
  const QLinear& head() const override { return lm_head; }
  BufRef captured() const override { return hcap; }
  BufRef logits() const override { return io.logits; }
  BufRef verify_tokens() const override { return io.tok; }
  spec::TreeRows tree_rows() const override { return {io.rpos, io.tpar, io.tdep, io.tanc}; }
  void linear(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) override { gemm(e, A, W, C, M, mode); }
  void norm(Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int rows, int D) override { rmsnorm(e, in, w, out, rows, D, D, D); }
  void prepare_linears(const std::vector<QLinear*>& ws) override { lin.flip(ws); if (!lin.use_w4a8) lin.tile(ws); }
  void reserve_scratch(int K) override { lin.reserve_a8(K); }
  void enable_spec(const std::vector<int>& layers, int block, int rows = 0) override {
    if (!tape_x.empty() || hcap.buf) return;  // already allocated (the server does it before sizing the KV pool)
    cap_layers = layers;
    io.max_out = std::max(max_seqs * block, cfg.qwen4 ? 0 : 2 * kMaxTree);  // token trees: up to kMaxTree rows a sequence
    // n_out = verify rows + one row per other sequence in the step
    if (rows > 0) io.max_out = std::max(std::min(io.max_out, rows + max_seqs), cfg.qwen4 ? 0 : 2 * kMaxTree);
    spec_rows = rows > 0 ? rows : max_seqs * kMaxBlock;
    spec_sized = rows > 0;  // set_batch checks every step's verify rows against it (core::SpecSizing::check)
    tape_rows = rows > 0 ? std::min(max_tokens, io.max_out) : max_tokens;
    io.alloc_verify(g, cfg.vocab);  // StepDev: logits, pred, the verify top-K scratch
    hcap = g.alloc((size_t)max_tokens * layers.size() * cfg.hidden * 2);
    if (!cfg.qwen4)  // token trees (TREE)
      io.alloc_trees(g, max_tokens, max_seqs, (size_t)io.max_out * cfg.hq * (cfg.max_dh() + 2) * 4);
    if (ple_state.buf) ple_tape = g.alloc((size_t)max_tokens * cfg.hc * cfg.hidden * 2);
    mem_tapes = conv_state.size() * (size_t)tape_rows * (2 * cfg.conv_dim() * 2 + 2 * cfg.lhv * 4);
    if (tape_rows < max_tokens && !conv_state.empty()) {
      tape_xs = g.alloc((size_t)max_tokens * cfg.conv_dim() * 2);
      mem_tapes += (size_t)max_tokens * cfg.conv_dim() * 2;
    }
    for (size_t i = 0; i < conv_state.size(); i++) {
      tape_x.push_back(g.alloc((size_t)tape_rows * cfg.conv_dim() * 2));
      tape_c.push_back(g.alloc((size_t)tape_rows * cfg.conv_dim() * 2));
      tape_g.push_back(g.alloc((size_t)tape_rows * cfg.lhv * 4));
      tape_b.push_back(g.alloc((size_t)tape_rows * cfg.lhv * 4));
    }
  }

  void reset_slot(int s) { cache.zero_slot(s); }

  // GEMM routing and its scratch (src/ops/linear.h, refactor P11b): every linear of the model runs through lin. Declared
  // here, where its knob-reading members were, so they are read in the same order as before.
  LinearOps lin{OpCtx(g, max_tokens), cfg.qwen4};
  void gemm(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, bool defer = false) {
    if (!on("gemm")) return;
    lin.gemm(e, A, W, C, M, mode, defer);
  }
  int fill_rows(int T) const override { return lin.fill_rows(T); }
  void tile_weights() {
    std::vector<QLinear*> ws;
    if (lm_head.wq.buf != embed.wq.buf) ws.push_back(&lm_head);  // a tied lm_head shares the embedding table: keep it
    // MoE layers' gate_up / down are the shared expert, which the four-launch kernels (moe_gu2*, moe_dn2*) read row-major
    for (auto& l : L) for (QLinear* q : {&l.in_proj, &l.out_proj, &l.gate_up, &l.down})
      if (!(cfg.experts > 0 && (q == &l.gate_up || q == &l.down)) || (row_inv && row_inv_moe == 2)) ws.push_back(q);  // ROW_INV_MOE=2: never on moe2
    lin.tile(ws);
  }
  void flip_weights() {
    std::vector<QLinear*> ws = {&lm_head};
    for (auto& l : L) for (QLinear* q : {&l.in_proj, &l.out_proj, &l.gate_up, &l.down}) ws.push_back(q);
    if (cfg.glm) for (auto& l : L) ws.push_back(&l.qb);
    if (spec::MtpHead* h = mtp_head.get())
      for (QLinear* q : {&h->ly.in_proj, &h->ly.out_proj, &h->ly.gate_up, &h->ly.down, &h->fc_e, &h->fc_h}) ws.push_back(q);
    if (GlmMtpHead* h = glm_mtp_head.get())
      for (QLinear* q : {&h->ly.in_proj, &h->ly.out_proj, &h->ly.gate_up, &h->ly.down, &h->ly.qb, &h->eh}) ws.push_back(q);
    for (auto& l : L) if (l.has_qsa && !l.iproj_fused) ws.push_back(&l.iproj);  // fused: flipped with in_proj
    if (mtp_head && mtp_head->ly.has_qsa && !mtp_head->ly.iproj_fused) ws.push_back(&mtp_head->ly.iproj);
    lin.flip(ws);
    // not the lm_head. Flash-Next's hyper-connection / PLE projections stay on MLX's qmm (PF8_HC=1 adds them): no speed
    // gain at 16k (4,638 vs 4,681 tok/s) and the 32k tail moved to KL 0.0248 (base 0.0205).
    lin.pf8_list.assign(ws.begin() + 1, ws.end());
    if (knob::on(KN::PF8_HC))
      for (auto& l : L) for (QLinear* q : {&l.ahc.dn, &l.ahc.up, &l.mhc.dn, &l.mhc.up, &l.ple_kv}) if (q->N > 0) lin.pf8_list.push_back(q);
    if (lin.qa8_on < 0 && !lin.pf8_defer) lin.qa8_on = lin.qa8_auto();  // tools; the server decides the same way (tools/server.mm)
    if (lin.pf8_on < 0 && !lin.pf8_defer)  // tools; Flash-Next opt-in (PF8=1), as in the server; off where QA8 is on
      lin.pf8_on = !cfg.qwen4 && g.nax && lin.qa8_on <= 0 && g.dev.recommendedMaxWorkingSetSize >= (uint64_t)40 << 30;
    if (!lin.pf8_defer) {  // the resolved auto values (the server notes its own decisions)
      knob::note(KN::QA8, lin.qa8_on, !knob::set(KN::QA8));
      knob::note(KN::PF8, lin.pf8_on, !knob::set(KN::PF8));
    }
    if (lin.pf8_on > 0) lin.pf8_prepare(lin.pf8_list);
    if (lin.qa8_on > 0) lin.qa8_prepare();
    if (!lin.pf8_defer) log_gemm_paths();  // the server logs once it has decided PF8
  }
  // One line naming the resolved activation precision of every GEMM path: the evidence for an "exact path" run
  // (W4A8=0 QA8=0 MOE_QA8=0 PF8=0 -> every int8-activation path off, bf16 activations everywhere).
  void log_gemm_paths() const {
    const bool w4a8 = lin.use_w4a8, moeqa8 = moe_qa8 && lin.qa8_on > 0;
    fprintf(stderr, "inferd: gemm paths: W4A8 %s, QA8 %s, MOE_QA8 %s, PF8 %s -> activations %s\n", w4a8 ? "on" : "off",
            lin.qa8_on > 0 ? "on" : "off", moeqa8 ? "on" : "off", lin.pf8_on > 0 ? "on" : "off",
            w4a8 || lin.qa8_on > 0 || moeqa8 || lin.pf8_on > 0 ? "int8 on some paths (approximate)" : "bf16 everywhere (exact)");
  }

  // rmsnorm, fused with the W4A8 activation quantization when `next` (the GEMM that consumes `out`) takes that path.
  BufRef ones, blk_out;  // Glimmer: weightless embedding norm; a block's output before its sandwich norm
  // Flash-Next: hyper streams [T, hc * H] and their scratch; the PLE n-gram ids, table and conv state per slot
  BufRef hx, hnorm, hup, hlow, hmix, injw;
  Layer::Hyper mixer;
  NGram ngram;
  std::vector<int> ple_ctx;  // set_batch: a sequence's context before its rows + its rows (ngram.ids input)
  PleTable ple_table;
  static constexpr int kPleHist = 9;  // (conv kernel 4 - 1) * dilation 3
  int ple_ids_rows = 0;  // rows ple_ids_buf holds: the mapped table's host rows follow the ids
  size_t ple_ids_bytes(int rows) const { return (size_t)rows * ngram.heads * (4 + (ple_table.mapped.empty() ? 0 : ple_table.W * 2)); }
  BufRef ple_host_emb() const { return ple_ids_buf.at((size_t)ple_ids_rows * ngram.heads * 4); }
  BufRef ple_ids_buf, ple_emb, ple_kvout, ple_k, ple_gv, ple_state;
  bool dbg_ple = false;  // PLE_DUMP (decode_test): copy hx and the queries at the PLE layer
  BufRef dbg_hx, dbg_q;
  BufRef ple_tape;  // verify steps: the PLE conv inputs [max_tokens, hc * H] (enable_spec)
  // Block drafters (DFlash2) on Qwen4: the drafts reach the verify rows on the GPU (draft_select), so set_batch hashed
  // placeholders for those rows' PLE n-gram ids. Recompute every speculative sequence's row ids from io.tok after the
  // drafter's pass, as MTP's ids_fix does (same kernel, all = 0). h2[b] = {token at pos0 - 1, token at pos0 - 2} of step
  // sequence b (anything below position 0). Without it (0.7.0 / 0.7.1) DFlash2 verify rows past the first saw the PLE
  // embeddings of placeholder n-grams: replies differed from plain decoding (sp2: '\begin{2,3,5' vs '\begin{array}'),
  // and good drafts were rejected (q4-single, 6 Dec 2026). The mapped table (PLE_SSD) gathers rows on the host from the
  // host's ids, which this cannot fix: ple_ids_fix_ok() is false there and the server keeps drafting off.
  BufRef bd_hist[2], bd_ngtab;
  int bd_cur = 0;
  bool ple_ids_fix_ok() const { return !ple_ids_buf.buf || ple_table.mapped.empty(); }
  void ple_ids_fix(Enc& e, const std::vector<std::array<int, 2>>& h2, int maxn) {
    if (!ple_ids_buf.buf || h2.empty() || !ple_table.mapped.empty()) return;
    if (!bd_ngtab.buf) {
      const std::vector<int64_t> t = ngram.table();
      bd_ngtab = g.alloc(t.size() * 8);
      memcpy(bd_ngtab.ptr<char>(), t.data(), t.size() * 8);
      for (BufRef& r : bd_hist) r = g.alloc((size_t)max_seqs * 2 * 4);
    }
    const int S = (int)h2.size();
    const BufRef& hist = bd_hist[bd_cur];  // two, alternating: the previous step may still read the other
    bd_cur ^= 1;
    for (int b = 0; b < S; b++) { hist.ptr<int>()[2 * b] = h2[b][0]; hist.ptr<int>()[2 * b + 1] = h2[b][1]; }
    struct { int heads_per, ngram, heads, eos, all; } na{ngram.heads_per, ngram.ngram, ngram.heads, ngram.eos, 0};
    e.k("ple_ids_gpu").buf(0, io.tok).buf(1, io.seq_start).buf(2, io.seq_len).buf(3, io.spec).buf(4, io.pos).buf(5, hist)
        .buf(6, bd_ngtab).buf(7, ple_ids_buf).args(8, na);
    e.threads(S3(ngram.heads, maxn, S), S3(ngram.heads, 1, 1));
  }
  Layer::Hyper load_hyper(const Checkpoint& ck, const std::string& p, bool inject);
  // bf16 router [E, H] plus the shared expert's gate as row E (dequantized to bf16)
  MoeW load_router16(const Checkpoint& ck, const std::string& p);
  // The hyper-connection in front of a block: xn [T, H] = the streams' mix, injw [T, hc] = the injection weights.
  void hyper_pre(Enc& e, const Layer::Hyper& h, int T, bool inject, const BufRef& out);
  // Flash-Next two-launch hyper-connections (HC_V2 = the most rows a step may have, 0 off): the norm, [down | inject]
  // and up projections in hc_nd + hc_um instead of hc_norm, split-K GEMM + reduce, hc_act and hc_up_mix, and a
  // block's injection deferred into the next hyper-connection's launches (pend_for: that hyper-connection,
  // pend_branch: the block output) instead of hc_inject. Studio, Flash-Next 2k, B=1 decode step 16.8 -> 14.4 ms
  // (1300 -> 914 dispatches); default up to 4 rows (from 6 rows the per-row threadgroups lose to the old path).
  int hc_v2 = 0;
  bool hc_nat = false;  // HC_NAT: hc_ndn / hc_umn on native-width copies
  int fn_split_row = 128, fn_split_multi = 32;  // Flash-Next attention split lengths (encode_layer)
  // Flash-Next verify blocks of fn_mpp_min..4 rows on the tensor units (attn_fn; FN_MPP=0 off). Needs use_gqa (set
  // after the layers load: knobs() runs again there) and the GPU's neural accelerators.
  bool fn_mpp = false;
  int fn_mpp_min = 1;
  const Layer::Hyper* pend_for = nullptr;
  BufRef pend_branch, injw_alt, hparts;
  bool hc2(const Layer::Hyper& h, int T) const;
  // The deferred injection as its own dispatch (something other than its hyper-connection reads hx first).
  void flush_inject(Enc& e);
  int pend_rows = 0;
  // next: the hyper-connection that reads the streams right after this injection (nullptr: inject now).
  void hyper_inject(Enc& e, const BufRef& branch, int T, const Layer::Hyper* next = nullptr);
  void encode_ple(Enc& e, const Layer& ly, int T, int S);
  BufRef const_buf(int n, float v) {
    BufRef b = g.alloc((size_t)n * 2);
    for (int i = 0; i < n; i++) b.ptr<uint16_t>()[i] = f_to_bf16(v);
    return b;
  }
  BufRef load_norm(const Checkpoint& ck, const std::string& name, float add) {
    BufRef b = ck.load(g, name);
    auto& ti = ck.info(name);
    uint16_t* w = b.ptr<uint16_t>();
    for (size_t i = 0; i < ti.nbytes / 2; i++) w[i] = f_to_bf16(bf16_to_f(w[i]) + add);
    return b;
  }
  // Qwen4-35B-A3B checkpoints come both ways: mlx-lm's qwen4_moe conversion stores the zero-centred norms folded (1 + w),
  // other conversions (e.g. a 4-bit abliterated build, 5 Dec 2026) keep w, and config.json does not say which. Reading one
  // the wrong way round gives garbage at every position. The median over the layers of each hc_norm's median is ~0.94
  // folded (mlx-community 4-bit) and ~-0.06 unfolded: the weights decide when the evidence is clear (< 0.3 or > 0.7);
  // otherwise config.json's choice ("norms_unfolded") stands, with a warning.
  void detect_norm_fold(const Checkpoint& ck) {
    std::vector<float> meds;
    std::vector<uint16_t> buf;
    for (auto& [name, ti] : ck.t) {
      const size_t n = ti.nbytes / 2;
      if (name.size() < 15 || name.compare(name.size() - 15, 15, ".hc_norm.weight") != 0 || name.find("layers.") == std::string::npos ||
          ti.dtype != "BF16" || n == 0 || n > (1u << 20))
        continue;
      buf.resize(n);
      ck.read_into(ti, buf.data(), n * 2);
      std::vector<float> v(n);
      for (size_t i = 0; i < n; i++) v[i] = bf16_to_f(buf[i]);
      std::nth_element(v.begin(), v.begin() + n / 2, v.end());
      meds.push_back(v[n / 2]);
    }
    if (meds.empty()) return;
    std::nth_element(meds.begin(), meds.begin() + meds.size() / 2, meds.end());
    const float m = meds[meds.size() / 2];
    const bool clear = m < 0.3f || m > 0.7f, folded = m > 0.5f;
    if (!clear) {
      fprintf(stderr, "inferd: warning: hc_norm weights (median %.3f over %zu layers) do not say whether the zero-centred norms are "
              "folded; using config.json's choice (%s)\n", m, meds.size(), cfg.norm_folded ? "folded" : "norms_unfolded");
      return;
    }
    if (folded != cfg.norm_folded)
      fprintf(stderr, "inferd: the zero-centred norms are stored %s (hc_norm median %.3f over %zu layers), not as config.json says: "
              "loading them as stored\n", folded ? "folded (1 + w)" : "unfolded (w)", m, meds.size());
    cfg.norm_folded = folded;
  }
  // A norm the Qwen4 kernels apply as (1 + w): taken back from a folded checkpoint (1 + w stored).
  BufRef load_zc(const Checkpoint& ck, const std::string& name) {
    return cfg.norm_folded ? load_norm(ck, name, -1.f) : ck.load(g, name);
  }
  // Rows [A (H*D) | B (H*D) | rest] -> [A_0 B_0 A_1 B_1 ... | rest], in place.
  void interleave_heads(QLinear& q, int H, int D) {
    const size_t wr = (size_t)q.K * q.bits / 8, sr = (size_t)q.K / 64 * 2;
    for (auto [base, rb] : {std::pair<char*, size_t>{q.wq.ptr<char>(), wr}, {q.s.ptr<char>(), sr}, {q.b.ptr<char>(), sr}}) {
      std::vector<char> tmp((size_t)2 * H * D * rb);
      memcpy(tmp.data(), base, tmp.size());
      for (int h = 0; h < H; h++) {
        memcpy(base + (size_t)(2 * h) * D * rb, tmp.data() + (size_t)h * D * rb, D * rb);
        memcpy(base + (size_t)(2 * h + 1) * D * rb, tmp.data() + (size_t)(H + h) * D * rb, D * rb);
      }
    }
  }
  // rmsnorm(in) * w with its own eps into out, then x += out (sandwich norm on a block's output).
  void norm_add(Enc& e, const BufRef& in, const BufRef& w, int rows, float eps) {
    lin.flush_split(e);
    const int D = cfg.hidden;
    NormArgs a{D, D, D, eps};
    e.k("rmsnorm").buf(0, in).buf(1, w).buf(2, in).args(3, a);
    e.groups(S3(rows), S3(std::min(1024, (D + 31) / 32 * 32)));
    ActArgs aa{D};
    e.k("add_inplace").buf(0, x).buf(1, in).args(2, aa);
    e.threads(S3(D, rows), S3(256));
  }

  // MoE FFN with residual: x += sum_j w_j * expert_j(xn) + sigmoid(g) * shared(xn), xn = rmsnorm(x).
  void moe_mv(Enc& e, const BufRef& in, const MoeW& W, const BufRef& out, int R, int div, bool use_idx, bool outf);
  const Layer::Hyper* moe_next = nullptr;  // set per layer in encode_layer
  // Flash-Next MoE in four launches (MOE_V2 = the most rows a step may have, at most 8; 0 off): moe_router16 (all
  // rows at once), moe_plan (routing + the step's unique experts; MOE_DEDUP=0: one slot per pick), moe_gu2 (gate/up
  // SwiGLU, each unique expert's weights read once for every row that picked it, plus the shared expert), moe_dn2
  // (routed + shared down and the weighted sum) in kernels/moe/moe.metal, instead of ~9 dispatches. Real text: a 4-row
  // verify block picks ~27 distinct experts of 40 (0.68), 8 rows 0.53 (mlx_vlm router, 700 tokens).
  int moe_v2 = 0;
  int row_inv = 0, row_inv_rows = 64, row_inv_moe = 1, row_inv_attn = 0;  // ROW_INV / ROW_INV_ROWS / ROW_INV_MOE (knobs())
  bool step_rinv = false;  // this step takes the ROW_INV routes (set_batch)
  BufRef moe_planu, moe_actu, moe_doutu;  // ROW_INV unique-expert MoE: plan (CSR), gate/up act, down partials
  BufRef moe_act2;  // [8, topk + 1, moe_inter]
  // Debug (gate/tools/glm_rowdiff): called at numbered points inside a GLM-5.3 layer's encode when set; null otherwise.
  void (*glm_dbg)(void* ctx, Enc& e, int li, int stage, int T) = nullptr;
  void* glm_dbg_ctx = nullptr;
  int moe_dedup = 1, moe_stats = 0;
  size_t moe_plan_bytes() const { return (size_t)(1 + 8 * cfg.topk * 9) * 4; }
  // MOE_STATS: unique routed experts of layer li in the last step that took the four-launch path
  int moe_uniq(int li) const { return moe_stats ? moe_plan_buf.at(moe_plan_bytes() * li).ptr<int>()[0] : 0; }
  BufRef moe_plan_buf;  // moe_plan's output: [unique count, unique experts [8 k], per unique expert its 8 rows' picks]
  // The 35B-A3B (qwen3_5_moe) takes the same launches with its 8-bit router (moe_router8) and x += (2026-11-04): each
  // row's arithmetic is the same whatever T, so a verify block's rows compute what single-row decode computes.
  bool moe2(const Layer& ly, int T) const;
  void encode_moe_rinv(Enc& e, const Layer& ly, int T);  // ROW_INV MoE (moe_qwen.h)
  int moe_sort_min = knob::i(KN::MOE_SORT_MIN);  // routed rows from which to sort (fewer: per-row GEMV, faster to ~8 tokens)
  void gqmm(Enc& e, const BufRef& A, const MoeW& W, const BufRef& C, int R);
  // QA8G (2026-11-05): the 35B-A3B's routed experts on int8 activations (one scale per row per 64-group, as QA8) x the
  // packed 4-bit expert weights (kernels/linear/qa8.metal qa8g_gemm) in every step that takes the sorted path (prefill chunks,
  // verify steps of >= 16 rows), instead of MLX's bf16 gathered qmm: a 1,024-row turn at 8k 386 -> 320 ms, 8 x 8
  // verify rows 67 -> 58 ms (M5 Pro). The four-launch path (<= 8 rows) is unchanged. MOE_QA8=0 off.
  int moe_qa8 = 1, moe_qa8_min = 9, moe_qa8_wm = 1, moe_qa8_wn = 2;  // knobs()
  int moe_ogq = 0;  // MOE_OGQ (knobs())
  // MOE_OGQ default: 2 on every MoE target of this path (Flash-Next: main's approval 26 Nov; Qwen3.6-35B-A3B and GLM-5.3:
  // ogq-all 26 Nov, identical bits in every byte leg); dense models never reach the routed experts.
  int ogq_default() const { return cfg.experts > 0 ? 2 : 0; }
  BufRef ogq_tiles[2], ogq_cnt, ogq_rmap;  // MOE_OGQ: tile lists (gate/up, down), their counts, sorted row -> token row
  void ogq(Enc& e, const BufRef& A, const MoeW& W, const BufRef& C, int R, int T, int which, int epi);
  bool ogq_ok(const Layer& ly) const;
  bool qa8g_route(const Layer& ly, int T) const;
  // A: activations [rows, W.K] bf16 (GA: the T token rows, sorted row m reads token mperm[m] / topk); C: [R, W.N] sorted.
  void qa8g(Enc& e, const BufRef& A, int rows, const MoeW& W, const BufRef& C, int R, bool ga);
  void encode_moe(Enc& e, const Layer& ly, int T);

  void rmsnorm_for(Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int rows, int D, const QLinear& next) {
    if (lin.pending.S && lin.pending.C.buf == in.buf && lin.pending.C.off == in.off && lin.pending.M == rows && lin.pending.N == D && on("norm")) {
      const bool a8 = lin.fuse_a8 >= 3 && lin.w4a8_route(next, rows) && D % 64 == 0;
      NormArgs a{D, D, D, cfg.eps};
      SplitRed sr{rows, D, lin.pending.S};
      e.k(a8 ? "splitk_res_norm_a8" : "splitk_res_norm").buf(0, in).buf(1, w).buf(2, out).args(3, a).buf(4, lin.a8u)
          .buf(5, lin.a8x).buf(6, lin.splitk).args(7, sr);
      e.groups(S3(rows), S3(std::min(1024, (D + 31) / 32 * 32)));
      lin.pending.S = 0;
      lin.a8_ready = a8;
      return;
    }
    lin.flush_split(e);
    // FUSE_A8 < 3 turns this off. On the Studio it saves 0.5 ms per 8-row verify step (24.4 -> 23.9); an earlier
    // laptop measurement that called it slower was within that machine's run-to-run noise.
    if (lin.fuse_a8 < 3 || !lin.w4a8_route(next, rows) || D % 64 || !on("norm")) { rmsnorm(e, in, w, out, rows, D, D, D); return; }
    NormArgs a{D, D, D, cfg.eps};
    e.k("rmsnorm_a8").buf(0, in).buf(1, w).buf(2, out).args(3, a).buf(4, lin.a8u).buf(5, lin.a8x);
    e.groups(S3(rows), S3(std::min(1024, (D + 31) / 32 * 32)));
    lin.a8_ready = true;
  }

  void rmsnorm(Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int rows, int D, int in_stride,
               int out_stride) {
    lin.flush_split(e);
    if (!on("norm")) return;
    NormArgs a{D, in_stride, out_stride, cfg.eps};
    e.k("rmsnorm").buf(0, in).buf(1, w).buf(2, out).args(3, a);
    e.groups(S3(rows), S3(std::min(1024, (D + 31) / 32 * 32)));
  }

  // A step's work comes as a core::StepHost (src/core/step.h): per sequence its state slot, KV block list, the position
  // of its first new token, the new tokens, and its verify / tree / sampling / multimodal inputs. The scheduler, the
  // tools and the MTP passes build one (from core::SeqStep entries) and hand it to set_batch.

  // Fill the step's input buffers. Returns the number of token rows T.
  int max_ctx = 1;
  bool any_multi = false, any_nax = false;
  int attn_units = 1;  // attention work items: single-row rows plus multi-row sequences (one threadgroup column each)
  bool use_gqa = !knob::present(KN::ATTN_V1);
  char gqa_sfx[16] = "_g6_d256";
  bool use_nax = !knob::present(KN::NO_NAX_ATTN);  // attn_paged_nax for multi-row runs of <= nax_rows rows
  int nax_rows = knob::i(KN::NAX_ROWS);  // longer runs: attn_shared (mode 6) or flash
  int nax_tiles = 1;  // most query tiles of any NAX sequence this step
  bool any_mpp = false;  // a verify block goes to attn_mpp this step
  bool any_mpp32 = false;  // a 2..5-row block goes to the 32-row attn_mpp
  // attn_mpp (kernels/attn/attn_mpp.metal) for verify blocks of mpp_min..8 rows; 2..5-row blocks (several agents) stay on
  // attn_paged_nax, whose 32-row tiles fit them (attn_mpp's 48-row tile was 3-12% slower there). NAX_MPP=0: off.
  bool use_mpp = (knob::on(KN::NAX_MPP)) && cfg.dh == 256 && cfg.hq == 6 * cfg.hkv;
  // 2..5-row blocks (several agents, block 4/5) on the 32-row attn_mpp: 128k x 16 agents 227 -> 196 ms per step,
  // 16k x 16 85 -> 80 (5-row blocks; 4-row: 212 -> 186 at 128k). NAX_MPP32=0: attn_paged_nax.
  bool use_mpp32 = use_mpp &&  // after use_mpp (members initialize in declaration order)
      (knob::on(KN::NAX_MPP32));
  int mpp_min = knob::i(KN::NAX_MPP_MIN);
  int nax_tile_rows = knob::i(KN::NAX_TILE);  // 32 (wm2) or 64 (wm4) packed rows
  bool nax_g8 = false;  // GQ 8 instances of attn_paged_nax (no experiment variants)
  // The model's part of a step: StepDev::fill (io) uploads the generic tables, then each sequence gets its attention
  // route (rflag), flash runs, QSA rows and PLE n-gram ids, and the step its cascade / chunk tiles and tree inputs.
  int set_batch(const core::StepHost& h) override {
    ms_dst = -1;  // a mid-step snapshot is armed per step (set_mid_snap after this)
    ms_n = 0;     // MID_SNAP=2 likewise (set_mid_snaps)
    if (rs_any) {  // replay snapshots are armed per step too (set_replay_snap after this)
      int* t = rs_tab.ptr<int>();
      for (int i = 0; i < 2 * max_seqs; i++) t[i] = -1;
      rs_any = false;
    }
    max_ctx = 1;
    any_multi = false;
    any_nax = false;
    nax_tiles = 1;
    any_mpp = false;
    any_mpp32 = false;
    any_chunk = false;
    attn_units = 0;
    flash.clear();
    qsa_nsp = 0;
    qsa_maxnb = 0;
    qsa_maxn = 0;
    qsa_nix = 0;
    qsa_npf = 0;
    n_row1 = qsa_noff = n_mode0 = n_direct = 0;
    if (h.stage != cur_stage) {  // the other staging set (lookahead): this step's tables go into their own buffers
      if (!look || h.stage < 0 || h.stage > 1) { fprintf(stderr, "set_batch: staging set %d without enable_lookahead\n", h.stage); abort(); }
      if (h.stage == 1 && (h.T() > max_seqs || h.T() != h.S())) {
        fprintf(stderr, "set_batch: staging set 1 holds one-row sequences (%d rows, %d sequences, max %d)\n", h.T(), h.S(), max_seqs);
        abort();
      }
      stage_bs[cur_stage] = save_batch();
      load_batch(stage_bs[h.stage]);
      cur_stage = h.stage;
    }
    step_blind = h.blind;
    if (h.blind && !look) { fprintf(stderr, "set_batch: a blind step without enable_lookahead\n"); abort(); }
    const int T = io.fill(h, cfg.hidden, max_blocks);  // StepDev (also resets any_ext, any_sample*, samp_wide, n_out): inputs, out rows, sampling, spec_end
    // ROW_INV: a step of <= row_inv_rows rows (decode / verify blocks, short chunks) keeps every row on the one-row
    // attention kernel with fixed key splits, so a row computes what it computes alone (attn_gqa.h)
    step_rinv = row_inv && T <= row_inv_rows;
    step_pick = pick_ring[0].buf ? h.pick : -1;
    any_feed = false;
    if (h.pick >= 0 && !pick_ring[0].buf) { fprintf(stderr, "set_batch: picks without enable_picks\n"); abort(); }
    for (int b = 0; b < h.S(); b++) {
      const int f = h.seq_feed[b];
      if (f < 0) continue;
      if (!pick_ring[0].buf || h.pick < 0 || f >= std::max(io.max_out, max_seqs)) {  // a feed reads the other entry of this step's
        fprintf(stderr, "set_batch: token feed %d without a pick ring entry\n", f);
        abort();
      }
      any_feed = true;
    }
    if (any_feed)
      for (int b = 0; b < h.S(); b++) feed_bufs[cur_stage].ptr<int>()[b] = h.seq_feed[b];
    if (h.blind && la_hist[0].buf)  // ple_ids_gpu's history: hist[2b] = the token before the row, hist[2b + 1] the one before that
      for (int b = 0; b < h.S(); b++) {
        la_hist[cur_stage].ptr<int>()[2 * b] = h.before(b)[1];
        la_hist[cur_stage].ptr<int>()[2 * b + 1] = h.before(b)[0];
      }
    if (spec_sized) {  // the one verify-row sizing (core::SpecSizing): a step may never plan more than it sized
      int vr = 0;
      for (int b = 0; b < h.S(); b++) vr += h.seq_spec[b] ? h.n(b) : 0;
      core::SpecSizing::check(vr, spec_rows, "set_batch");
    }
    for (int b = 0; b < h.S(); b++) {
      const int n = h.n(b), pos0 = h.seq_ctx0[b], r0 = h.seq_row0[b];
      // attention mode per row: 0 single-row kernel, 1 flash (big prefill chunks), 2 multi-row kernel,
      // 3 the NAX paged kernel (runs of up to nax_rows rows, in 32-row tiles of rows x GQ heads),
      // 4 attn_mpp (verify blocks of mpp_min..8 rows: all 48 packed rows in one whole-tile matmul pipeline)
      const int gq = cfg.hq / cfg.hkv, tiles = (n * gq + nax_tile_rows - 1) / nax_tile_rows;
      const bool nax = use_nax && n > 1 && n <= nax_rows;
      const bool mppk = nax && use_mpp && n >= mpp_min && n <= 8;
      const bool mpp32 = nax && use_mpp32 && n >= 2 && n <= 5 && !mppk;  // mode 5: the 32-row attn_mpp
      // mode 6: a chunk of nax_rows+1 .. chunk_tile_max rows (CHUNK_TILE_MAX, 256) goes to attn_shared
      // in tiles of 8 rows x 6 heads split over the keys (an agent's follow-up turn on a long context: flash gathers
      // the whole KV and runs ceil(n / 64) x Hq threadgroups with no key split).
      const bool ct = use_gqa && use_mpp && !use_cascade && !nax && n > 1 && n <= chunk_tile_max &&
                      pos0 >= chunk_tile_ctx;
      bool fl = use_gqa && !nax && !ct && n >= flash_rows;
      // Flash-Next (GQ 12): blocks of fn_mpp_min..4 rows on attn_fn (kernels/model/qwen4.metal), mode 4
      const bool fnm = fn_mpp && !fl && !ct && n >= fn_mpp_min && n <= 48 / gq;
      // attn_paged_nax (mode 3) is MLX-NAX code (NAXTile mma) and wrong on M1-M4 (35B-A3B, last step of 8 rows: KL up
      // to 5.8, top-1 wrong; results/m4-35b-moe-fix-2026-11-21): there such runs take the multi-row attn_gqa (mode 2).
      // attn_mpp (modes 4/5, the 27B's 2..8-row runs) is our own matmul2d and stays.
      int mode = fl ? 1 : ct ? 6 : fnm ? 4 : n > 1 ? (mppk ? 4 : mpp32 ? 5 : nax && g.nax ? 3 : 2) : 0;
      // QSA: rows past the dense end attend to their selected groups (mode 7, attn_qsa); the sequence's dense rows
      // (a prefix of it) go to flash when there are flash_rows of them, else to the single-row kernel.
      const int nd = qsa_on && !qsa_dense ? std::clamp(cfg.qsa_dense_end() - pos0, 0, n) : n;
      if (nd < n) {
        fl = use_gqa && nd >= flash_rows;
        mode = fl ? 1 : 0;
      }
      // FN_ATTN_ROW1: a one-row sequence (dense or sparse) takes attn_row1 and no other attention kernel
      const bool r1 = fn_row1 && n == 1 && !h.seq_tree[b] && !fl;
      if (r1) mode = 1;  // rflag 1: output written directly (not in `flash`)
      if (step_rinv && nd == n && !r1) {  // ROW_INV: attn_gqa_row for every row, or (ROW_INV_ATTN=1) the NAX tiles
        mode = row_inv_attn && use_nax && g.nax && n <= nax_rows ? 3 : 0;
        fl = false;
      }
      any_multi |= mode == 2;
      any_nax |= mode == 3;
      any_mpp |= mode == 4;
      any_mpp32 |= mode == 5;
      if (mode == 3) nax_tiles = std::max(nax_tiles, tiles);
      any_chunk |= mode == 6;
      if (!r1)
        attn_units += nd < n ? (mode == 0 ? n : n - nd)
                      : mode == 0 ? n : mode == 1 ? 0 : mode == 3 ? tiles : mode == 6 ? (n + 7) / 8 : 1;
      if (fl) flash.push_back({b, r0, nd, pos0 + nd});
      if (ple_ids_buf.buf) {  // the n-grams read the tokens before the first row: the sequence's context, not h.toks(b)
        h.context(b, ple_ctx);
        ngram.ids(ple_ctx.data() + core::StepHost::kCtxBefore, pos0, n, ple_ids_buf.ptr<int>() + (size_t)r0 * ngram.heads);
        if (!ple_table.mapped.empty())  // PLE on SSD: this step's rows, beside its ids (so lookahead staging covers them)
          ple_table.host_rows(ple_ids_buf.ptr<int>() + (size_t)r0 * ngram.heads, n, ngram.heads,
                              ple_host_emb().ptr<uint16_t>() + (size_t)r0 * ngram.heads * ple_table.W);
      }
      for (int j = 0; j < n; j++) {
        const int t = r0 + j, p = pos0 + j;
        rflag.ptr<int>()[t] = r1 ? 1 : j < nd ? mode : 7;
        n_mode0 += rflag.ptr<int>()[t] == 0;
        n_direct += rflag.ptr<int>()[t] == 1;
        if (r1) row1_rows.ptr<int>()[n_row1++] = t;
        if (j >= nd) {
          // QSA_IX: a prefill chunk's sparse rows take qsa_ix; qsa_maxn then describes the tile rows only
          const bool ix = qsa_ix && n > kMaxBlock;
          if ((size_t)qsa_nsp >= qsa_isix.size()) qsa_isix.resize(std::max<size_t>(64, 2 * qsa_isix.size()));
          qsa_isix[qsa_nsp] = ix ? 1 : r1 ? 2 : 0;
          qsa_noff += ix || r1;
          if (ix) qsa_ixrows.ptr<int>()[qsa_nix++] = t;
          else if (!r1) qsa_maxn = std::max(qsa_maxn, n);
          if ((size_t)qsa_nsp >= qsa_pfkey.size()) qsa_pfkey.resize(std::max<size_t>(64, 2 * qsa_pfkey.size()));
          qsa_pfkey[qsa_nsp] = n > kMaxBlock ? r0 : -1;
          qsa_npf += n > kMaxBlock;
          qsa_rows.ptr<int>()[qsa_nsp++] = t;
          qsa_maxnb = std::max(qsa_maxnb, (p + 1) / cfg.qsa_ratio);
        }
      }
      // sparse rows attend to at most topk * ratio + ratio - 1 positions (attention splits are planned on that)
      max_ctx = std::max(max_ctx, nd < n ? std::max(nd ? pos0 + nd : 0, cfg.qsa_dense_end()) : pos0 + n);
    }
    if (verify && T > tape_rows && io.spec_end > tape_rows) {  // the scheduler puts verify blocks first; tools stay small
      fprintf(stderr, "set_batch: verify rows end at %d > %d tape rows (%d rows in the step)\n", io.spec_end, tape_rows, T);
      abort();
    }
    tree_batch(h, T);
    qsa_nu = 0;
    qsa_ulrows = 0;
    if (qsa_nsp && qsa_umax) {  // union tiles: runs of <= 4 consecutive sparse rows of one sequence
      const int* rw = qsa_rows.ptr<int>();
      // The union path cannot take contexts past 32768 groups (encode_attn falls back to the gathered kernels, which
      // walk every sparse row): a step that still needs tiles then gives up the indexed path.
      if (qsa_nix && qsa_noff < qsa_nsp && qsa_maxnb > 32768) {
        qsa_noff -= qsa_nix;
        qsa_nix = 0;
        for (int i = 0; i < qsa_nsp; i++) if (qsa_isix[i] == 1) qsa_isix[i] = 0;
        qsa_maxn = kMaxBlock + 1;
      }
      for (int i = 0; i < qsa_nsp;) {
        if (qsa_noff && qsa_isix[i]) { i++; continue; }
        int n = 1;
        while (n < 4 && i + n < qsa_nsp && !(qsa_noff && qsa_isix[i + n]) && rw[i + n] == rw[i] + n && io.tseq.ptr<int>()[rw[i + n]] == io.tseq.ptr<int>()[rw[i]]) n++;
        qsa_ustart.ptr<int>()[qsa_nu] = rw[i];
        qsa_ulen.ptr<int>()[qsa_nu++] = n;
        qsa_ulrows = std::max(qsa_ulrows, n);
        i += n;
      }
    }
    if (qsa_nsp) {  // cascade attention assumes every row attends to its whole prefix
      if (cascade) memset(shrow.ptr<int>(), 0, (size_t)max_tokens * 4);
      cascade = false;
      sh_tiles = 0;
      if (any_chunk) plan_chunks(h);
      return T;
    }
    plan_cascade(h, T);
    if (any_chunk) plan_chunks(h);
    return T;
  }

  // Everything set_batch writes (per-row and per-sequence input buffers, and the step-wide flags it derives), so a
  // second batch (the MTP head's draft passes) can be planned into its own buffers and encoded in the same command
  // buffer as the main step. load_batch(other) then set_batch(...) fills `other`'s buffers.
  struct BatchState {
    BufRef tok, pos, tseq, slot, block_table, seq_start, seq_len, out_row, spec, samp, out_base, rflag, rpos, ext,
        ple_ids, qsa_rows, qsa_ustart, qsa_ulen, qsa_ixrows, row1_rows;
    int qsa_nix = 0, n_row1 = 0, qsa_noff = 0, n_mode0 = 0, n_direct = 0;
    int qsa_nu = 0, qsa_ulrows = 0;  // qsa_ulrows sizes the union tiles' key split (QSA_UNION_BOUND): MTP's drafter
                                     // passes call set_batch between the target's set_batch and its encode
    int max_ctx = 1, attn_units = 1, nax_tiles = 1, n_out = 0, sh_tiles = 0, qsa_nsp = 0, qsa_maxnb = 0, qsa_maxn = 0;
    std::vector<int> qsa_pfkey;
    int qsa_npf = 0;
    bool any_multi = false, any_nax = false, any_mpp = false, any_mpp32 = false, any_chunk = false, any_ext = false,
         any_sample = false, any_sample_full = false, samp_wide = false, cascade = false;
    std::vector<FlashSeq> flash;
    int step_pick = -1;     // the pick ring entry and the feed flags are step-wide too (X1): the drafter passes'
    bool any_feed = false, step_blind = false;  // set_batch must not clear the target step's
    bool step_rinv = false;  // ROW_INV step
  };
  BatchState stage_bs[2];  // lookahead: the two staging sets (enable_lookahead)
  BatchState save_batch() const {
    BatchState b{io.tok, io.pos, io.tseq, io.slot, io.block_table, io.seq_start, io.seq_len, io.out_row, io.spec, io.samp, io.out_base, rflag, io.rpos, io.ext,
                 ple_ids_buf, qsa_rows, qsa_ustart, qsa_ulen};
    b.qsa_nu = qsa_nu; b.qsa_ulrows = qsa_ulrows;
    b.qsa_ixrows = qsa_ixrows; b.qsa_nix = qsa_nix;
    b.row1_rows = row1_rows; b.n_row1 = n_row1; b.qsa_noff = qsa_noff; b.n_mode0 = n_mode0; b.n_direct = n_direct;
    b.qsa_nsp = qsa_nsp; b.qsa_maxnb = qsa_maxnb; b.qsa_maxn = qsa_maxn;
    b.qsa_npf = qsa_npf;
    if (qsa_npf) b.qsa_pfkey.assign(qsa_pfkey.begin(), qsa_pfkey.begin() + qsa_nsp);
    b.max_ctx = max_ctx; b.attn_units = attn_units; b.nax_tiles = nax_tiles; b.n_out = io.n_out; b.sh_tiles = sh_tiles;
    b.any_multi = any_multi; b.any_nax = any_nax; b.any_mpp = any_mpp; b.any_mpp32 = any_mpp32;
    b.any_chunk = any_chunk; b.any_ext = io.any_ext; b.any_sample = io.any_sample; b.any_sample_full = io.any_sample_full; b.samp_wide = io.samp_wide; b.cascade = cascade;
    b.flash = flash;
    b.step_pick = step_pick; b.any_feed = any_feed; b.step_blind = step_blind; b.step_rinv = step_rinv;
    return b;
  }
  void load_batch(const BatchState& b) {
    io.tok = b.tok; io.pos = b.pos; io.tseq = b.tseq; io.slot = b.slot; io.block_table = b.block_table; io.seq_start = b.seq_start;
    io.seq_len = b.seq_len; io.out_row = b.out_row; io.spec = b.spec; io.samp = b.samp; io.out_base = b.out_base; rflag = b.rflag;
    io.rpos = b.rpos; io.ext = b.ext; ple_ids_buf = b.ple_ids; qsa_rows = b.qsa_rows;
    qsa_ustart = b.qsa_ustart; qsa_ulen = b.qsa_ulen; qsa_nu = b.qsa_nu; qsa_ulrows = b.qsa_ulrows;
    qsa_ixrows = b.qsa_ixrows; qsa_nix = b.qsa_nix;
    row1_rows = b.row1_rows; n_row1 = b.n_row1; qsa_noff = b.qsa_noff; n_mode0 = b.n_mode0; n_direct = b.n_direct;
    qsa_nsp = b.qsa_nsp; qsa_maxnb = b.qsa_maxnb; qsa_maxn = b.qsa_maxn;
    qsa_npf = b.qsa_npf;
    if (qsa_npf) std::copy(b.qsa_pfkey.begin(), b.qsa_pfkey.end(), qsa_pfkey.begin());
    max_ctx = b.max_ctx; attn_units = b.attn_units; nax_tiles = b.nax_tiles; io.n_out = b.n_out; sh_tiles = b.sh_tiles;
    any_multi = b.any_multi; any_nax = b.any_nax; any_mpp = b.any_mpp; any_mpp32 = b.any_mpp32;
    any_chunk = b.any_chunk; io.any_ext = b.any_ext; io.any_sample = b.any_sample; io.any_sample_full = b.any_sample_full; io.samp_wide = b.samp_wide; cascade = b.cascade;
    flash = b.flash;
    step_pick = b.step_pick; any_feed = b.any_feed; step_blind = b.step_blind; step_rinv = b.step_rinv;
  }
  // Buffers for a batch of up to `seqs` single-row sequences (no PLE ids, no cascade).
  BatchState alloc_batch(int seqs) {
    BatchState b;
    b.tok = g.alloc(seqs * 4); b.pos = g.alloc(seqs * 4); b.tseq = g.alloc(seqs * 4); b.slot = g.alloc(seqs * 4);
    b.block_table = g.alloc((size_t)seqs * max_blocks * 4); b.seq_start = g.alloc(seqs * 4);
    b.seq_len = g.alloc(seqs * 4); b.out_row = g.alloc(seqs * kMaxBlock * 4); b.spec = g.alloc(seqs * 4);
    b.samp = g.alloc(seqs * 16); b.out_base = g.alloc(seqs * 4); b.rflag = g.alloc(seqs * 4);
    b.rpos = g.alloc(seqs * 3 * 4); b.ext = g.alloc(seqs * 4);
    if (qsa_rows.buf) b.qsa_rows = g.alloc(seqs * 4);
    if (row1_rows.buf) b.row1_rows = g.alloc(seqs * 4);
    if (qsa_ustart.buf) { b.qsa_ustart = g.alloc(seqs * 4); b.qsa_ulen = g.alloc(seqs * 4); }
    return b;
  }

  // Cascade attention: attn_mpp sequences that begin with the same physical KV blocks (the prefix cache shares
  // them) attend to that shared prefix together, once, in attn_shared (48-row tiles of their packed rows), and each
  // to its own suffix in attn_mpp. Only when every multi-row sequence of the step is on attn_mpp and no single-row
  // kernel runs. Off by default (CASCADE=1 on; CASCADE_MIN: shared blocks needed, 64 = 2k tokens): measured slower
  // on the M5 Ultra, because sharing the physical KV blocks already lets the GPU caches serve the repeated reads
  // (64k x 16 agents, 5-row blocks: 147 ms per step with private prefixes, 110 shared without cascade, 124 with it);
  // what remains is attention compute (~47 TFLOPS), which cascade does not reduce.
  bool cascade = false;
  int sh_tiles = 0;
  bool use_cascade = knob::on(KN::CASCADE);
  int cascade_min = knob::i(KN::CASCADE_MIN);
  uint64_t casc_steps = 0, casc_seen = 0, casc_block[4] = {0, 0, 0, 0};  // debug counters (CASCADE_STATS)
  void plan_cascade(const core::StepHost& h, int T);

  // Chunk tiles (mode 6): each such sequence's rows x 6 heads, 48 to a tile, every tile reading its sequence's
  // block table up to its last row's position (rows mask their own causal end in the kernel).
  bool any_chunk = false;
  // decode_test followup (2026-10-30, Studio): 16 agents x 32-token turns at 128k 2866 -> 844 ms per step, x 136 at
  // 128k 4986 -> 3418, x 16 at 16k 300 -> 198; a lone 32-token turn at 128k 177 -> 79. A tie at 2k, 1-2% slower at
  // 512 rows (flash already fills the GPU there), hence the cap.
  int chunk_tile_max = knob::i(KN::CHUNK_TILE_MAX);
  int chunk_tile_ctx = knob::i(KN::CHUNK_TILE_CTX);
  void plan_chunks(const core::StepHost& h);

  // Flash attention for one sequence's rows [row0, row0 + n), whose queries are the last n of kL positions.
  void encode_flash(Enc& e, const Layer& ly, const FlashSeq& f);

  // One forward pass over T token rows from S sequences (inputs from set_batch). K/V and recurrent state are
  // updated in place; logits for each sequence's last token land in `logits` as bfloat [S, vocab].
  // Command buffers committed early in this step: Gpu::early (the caller waits on its final buffer and checks those).
  // Layers per command buffer (0 = one buffer). The server sets 16 (CB_SPLIT overrides); the test tools keep one
  // buffer so their GPU timing covers the whole step.
  int cb_split = knob::i(KN::CB_SPLIT, knob::is_server() ? 16 : 0);  // decided once (was set again in server.mm)
  // Flash-Next: steps with prompt rows run as one command buffer (set per step by the scheduler; FN_SPLIT_PF=1 keeps
  // splitting). Split, the step that ends a 16k prompt (18 rows) took 350-780 ms on the host instead of 45 ms
  // (2026-11-02 night; cause not found: the GPU idled between the early command buffers while the host encoded).
  bool no_split_step = false;
  AneFfn* ane = nullptr;  // the Neural Engine FFN split (ANE_UNITS > 0): prefill steps of >= 512 rows
  // ANE_UNITS when set (0 = off); otherwise 20 of the 27B's 34 FFN units on a 30-core M3 Max with a Metal budget
  // above 64 GiB (its 96 GB configuration, the one measured) and off elsewhere. Loaded, the split takes about 0.8 GiB
  // from an automatic KV pool (0.3 of buffers plus the server's ANE_MARGIN_GIB); the 36 GB configuration's pool is a
  // few GiB and the trade is not measured there: ANE_UNITS=20 to try it.
  // M3 Max 30-core (2026-11-15), 4k prefill, GPU alone 175 / 176 tok/s (chunks 1,024 / 2,048; the first of two
  // passes): 16 units 234 / 247, 19 252 / 268, 20 257 / 270, 21 250 / 263, 24 235 / 248, 32 197 / 199. At 20 the GPU's
  // share of a layer's FFN and the Neural Engine's finish together (30.1 / 30.4 ms at 1,024 rows), and logits pass
  // at chunks of 256 and 1,536. M4 Pro (2026-11-05), 8k prefill, GPU alone 122 / 114 tok/s: 14 units 159 / 160, 22
  // 201 / 208, 26 212 / 218, 30 197 / 202, 34 187 / 194. There the GPU's quantized GEMM is at ~6.2 TFLOPS and the
  // Neural Engine runs the FFN at ~10.3 (tools/ane_probe). Not measured on M1, M2, the other M3 chips or the M4 Max
  // (a 40-core GPU leaves the Neural Engine a smaller share): try ANE_UNITS there.
  // 0.4.1 had 26 units on by default on M4 / M4 Pro and 0.4.2 turned the split off everywhere: with several agents
  // and a drafter, replies were cut to 2-3 tokens (M4 Pro, 13 of 16 agent turns at 8 agents; M6 ANE_UNITS=24, up to
  // 42 of 48). Cause (2026-11-15, reproduced on the M3 Max as repeated tokens): a split step runs while it is encoded
  // (ane_rows below) and the scheduler wrote a lone decoder's host-built token tree after encode_step, so the tree
  // rows were verified as the previous step's tokens. The scheduler now installs the trees first. 0.4.4 (3f273b7)
  // turned the M4 / M4 Pro default back on (26 units, below). Note: the split runs the FFN in fp16 on the Neural
  // Engine, an approximation whose quality cost is not yet measured (refactor/PLAN.md: part of the `fast` preset).
  int ane_units_default() const;
  int ane_units_rule() const;
  // The Neural Engine function a step of T rows takes (its row count; 0 = no split). Such a step runs while it is
  // encoded (ffn_split commits and waits per layer), so whatever the host writes for it must be in place before
  // encode_step.
  int ane_rows(int T) const override { return ane && on("ane") ? ane->rows_for(T) : 0; }
  void commit_early(id<MTLCommandBuffer> __strong& cb);

  // The layer's ANE weights into weight set `set`: rotated int8 rows of gate [Cg, I) and up [I + Cg, 2I) (W8A8) or
  // plain int8 rows (W8A16), and down's rows over input columns [Cg, I), each with per-row scales.
  void ane_requant(Enc& e, Layer& ly, int set);

  // One layer's FFN split between the GPU (channels [0, Cg)) and the Neural Engine (the rest), for T rows padded to
  // the ANE function's R. The GPU packs the normed rows (and, for the step's first layer, re-quantizes its ANE
  // weights), commits and waits; then the ANE runs on a thread while the GPU computes its channels and re-quantizes
  // the next layer's ANE weights into the other weight set; the ANE's partial down projection then joins the
  // residual. Synchronised from the host per layer (a chunk of >= 512 rows takes seconds on the small GPUs).
  void ffn_split(Enc& e, id<MTLCommandBuffer> __strong& cb, int li, int T, int R);
  bool ane_prof = knob::on(KN::ANE_PROF);
  double prof_pre = 0, prof_gpu = 0, prof_wait = 0;
  long prof_layers = 0;
  int ane_ready = -1;  // the layer whose ANE weights the other set already holds (re-quantized during the previous layer)

  // QSA indexer for one attention layer over the step's T rows: index queries, raw keys and newly completed pooled
  // groups (qsa_prep, every step, so the cache is complete when a sequence passes the dense end); then, for the step's
  // sparse rows, scores (qsa_score) and the top-k selection (qsa_select), in row groups that fit the score scratch.
  void encode_qsa(Enc& e, const Layer& ly, int T);

  AttnArgs attn_args(int T) const {
    return AttnArgs{T, cfg.hq, cfg.hkv, cfg.dh, cfg.rot, cfg.attn_proj(), max_blocks, cfg.eps, cfg.theta,
                    cfg.attn_scale(), kv_ns()};
  }
  // One decoder layer over the step's T rows from S sequences (batch inputs from set_batch). li: the layer's index
  // in L, or -1 for a layer outside it (the MTP head's), which has no ANE split, capture or PLE.
  // GLM-5.3 layer (kernels/model/glm.metal): MLA attention, absorbed for every row, over each row's visible keys or, above
  // 2048 visible keys, the indexer's top 2048 (full layers select, shared layers reuse the last selection of this step).
  // A 4-bit linear at <= 2 rows as a split-K matvec over SK slices (glm53-decode steps 4 / 4b: GLM_OPROJ_SK, GLM_INPROJ_SK):
  // glm_qmv4_sk (qmv4's per-lane arithmetic per K slice, fp32 partials), then glm_sk_comb in slice order: mode 0 writes
  // C = bf16(sum), mode 1 adds into C. false: not taken (the caller runs gemm()).
  bool glm_gemv_sk(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int T, int mode, int SK) {
    if (SK <= 1 || T > glm_sk_rows() || lin.a8_ready || W.bits != 4 || W.K % (512 * SK) != 0 || (size_t)SK * T * W.N * 4 > glm_skp_bytes) return false;
    lin.flush_split(e);
    struct { int M, N, K, xr, SK; } ka{T, W.N, W.K, (!W.flipped ? 0 : 0x8888) | (mode == 0 ? 0x10000 : 0), SK};
    static const char* xsk[] = {"", "glm_qmv4x_sk_r1", "glm_qmv4x_sk_r2", "glm_qmv4x_sk_r3", "glm_qmv4x_sk_r4"};
    e.k((glm_rows2 & 16) ? xsk[T]  // bit 16: strict math (glm_qx.metal), R = T
                         : T == 1 && !(glm_rows2 & 1) ? "glm_qmv4_sk_r1" : "glm_qmv4_sk_r2").buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, glm_skp).args(5, ka);
    e.groups(S3(1, (W.N + 7) / 8, SK), S3(64));
    e.k("glm_sk_comb").buf(0, glm_skp).buf(1, C).args(2, ka);
    e.threads(S3(W.N, T), S3(256));
    return true;
  }
  struct GlmArgs {
    int T, max_blocks, proj_stride, qb_stride, lat_off, kpe_off, ik_off, iw_off, iq_off;
    float theta, scale, eps_lat, eps_ik, iw_scale;
    int full;
  };
  void encode_layer_glm(Enc& e, Layer& ly, int li, int T) {
    const int H = cfg.hidden, NH = cfg.hq, QL = cfg.glm_qlora;
    rmsnorm_for(e, x, ly.in_norm, xn, T, H, ly.in_proj);
    if (!glm_gemv_sk(e, xn, ly.in_proj, proj, T, 0, glm_inproj_sk)) gemm(e, xn, ly.in_proj, proj, T, 0);
    lin.flush_split(e);
    lin.a8_ready = false;
    if (glm_dbg) glm_dbg(glm_dbg_ctx, e, li, 0, T);
    {  // q_a RMSNorm (eps 1e-6, as the reference's q_a_layernorm)
      NormArgs na{QL, ly.proj, QL, 1e-6f};
      e.k("rmsnorm").buf(0, proj).buf(1, ly.q_norm).buf(2, glm_qr).args(3, na);
      e.groups(S3(T), S3(1024));
    }
    gemm(e, glm_qr, ly.qb, glm_qb, T, 0);
    lin.flush_split(e);
    lin.a8_ready = false;
    if (glm_dbg) glm_dbg(glm_dbg_ctx, e, li, 1, T);
    GlmArgs ga{T, max_blocks, ly.proj, ly.qb.N, QL, QL + 512, QL + 576, QL + 576 + 128, NH * 256, cfg.theta,
               1.f / 16.f, 1e-6f, 1e-6f, 1.f / sqrtf(32.f) / sqrtf(128.f), ly.glm_full ? 1 : 0};  // indexer LayerNorm eps 1e-6 (HF; mlx-lm 1e-5)
    const BufRef ic = vc[ly.idx];
    e.k("glm_kv_write").buf(0, proj).buf(1, ly.k_norm).buf(2, ly.glm_full ? ly.ikn_w : ly.k_norm)
        .buf(3, ly.glm_full ? ly.ikn_b : ly.k_norm).buf(4, kc[ly.idx]).buf(5, ic).buf(6, glm_iw).buf(7, io.block_table)
        .buf(8, io.pos).buf(9, io.tseq).args(10, ga);
    e.groups(S3(T), S3(256));
    e.k("glm_q_rope").buf(0, glm_qb).buf(1, io.pos).args(2, ga);
    e.threads(S3(32, NH + 32, T), S3(32, 4, 1));
    static const int tc_rows = knob::i(KN::GLM_TC_ROWS);
    const bool tc = tc_rows > 0 && T >= tc_rows && ly.embed_qd.buf;
    struct { int T, qb_stride; } rg{T, ly.qb.N};
    if (tc) {  // prefill: tensor-op GEMMs on the bf16 copies (kernels/model/glm_smla.metal)
      e.k("glm_qpe_copy").buf(0, glm_qb).buf(1, glm_qa).args(2, rg);
      e.threads(S3(64, NH, T), S3(64, 1, 1));
      e.k("glm_absorb_tc").buf(0, glm_qb).buf(1, ly.embed_qd).buf(2, glm_qa).args(3, rg);
      e.groups(S3((T + 15) / 16, NH), S3(256));
    } else if (static const bool au = knob::i(KN::GLM_AU_SG) != 0; au && T <= 8) {  // glm53-decode step 5
      const int tm = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
      char nm[32];
      snprintf(nm, sizeof nm, "glm_absorb_sg_t%d", tm);
      e.k(nm).buf(0, glm_qb).buf(1, ly.embed_q.wq).buf(2, ly.embed_q.s).buf(3, ly.embed_q.b).buf(4, glm_qa).args(5, ga);
      e.groups(S3(512 / 8 + 1, NH), S3(256));
    } else {
    e.k("glm_absorb").buf(0, glm_qb).buf(1, ly.embed_q.wq).buf(2, ly.embed_q.s).buf(3, ly.embed_q.b).buf(4, glm_qa).args(5, ga);
    e.threads(S3(576, NH, T), S3(64, 1, 1));
    }
    if (glm_dbg) glm_dbg(glm_dbg_ctx, e, li, 2, T);
    if (ly.glm_full) {  // selections for this step's rows (rows with <= 2048 visible keys get cnt -1: all of them)
      if (max_ctx > 2048 && on("dsa")) {
        const int stride = (max_ctx + 255) / 256 * 256;
        const int G = std::max(1, std::min(T, (int)(glm_sc_bytes / ((size_t)stride * 4))));
        for (int r0 = 0; r0 < T; r0 += G) {
          const int R = std::min(G, T - r0);
          int rr[2] = {r0, stride};
          static const int itc = knob::i(KN::GLM_IDX_TC);
          if (g.nax && itc) {  // tensor-op scores over 16-row blocks of one sequence (kernels/model/glm_smla.metal)
            int* rb = glm_rb.ptr<int>() + 2 * r0;
            const int* ts = io.tseq.ptr<int>();
            const int* ps = io.pos.ptr<int>();
            int nb = 0;
            for (int r = r0; r < r0 + R;) {
              int q = r;
              while (q < r0 + R && ts[q] == ts[r] && q - r < 16) q++;
              if (ps[q - 1] + 1 > 2048) { rb[2 * nb] = r; rb[2 * nb + 1] = q - r; nb++; }
              r = q;
            }
            if (nb) {
              struct { int r0g, stride, qb_stride, iq_off, max_blocks; } ia{r0, stride, ly.qb.N, NH * 256, max_blocks};
              e.k("glm_idx_score_tc").buf(0, glm_qb).buf(1, ic).buf(2, glm_iw).buf(3, glm_sc).buf(4, io.block_table)
                  .buf(5, io.pos).buf(6, io.tseq).buf(7, glm_rb.at((size_t)r0 * 8)).args(8, ia);
              e.groups(S3(stride / 256, nb), S3(256));
            }
          } else {
            e.k("glm_idx_score").buf(0, glm_qb).buf(1, ic).buf(2, glm_iw).buf(3, glm_sc).buf(4, io.block_table).buf(5, io.pos)
                .buf(6, io.tseq).args(7, ga).args(8, rr);
            e.groups(S3(stride / 256, R), S3(256));
          }
          e.k("glm_topk").buf(0, glm_sc).buf(1, glm_sel).buf(2, glm_cnt).buf(3, io.pos).args(4, rr);
          e.groups(S3(R), S3(1024));
        }
      } else {
        int rr[2] = {0, 0};
        e.k("glm_topk").buf(0, glm_sc).buf(1, glm_sel).buf(2, glm_cnt).buf(3, io.pos).args(4, rr);
        e.groups(S3(T), S3(1024));
      }
    }
    {  // split over the keys so a decode step fills the GPU (one threadgroup per row made it 372 ms, 2026-11-20)
      const int S = std::max(1, std::min({64, (glm_attn_tgs + T - 1) / T, (max_ctx + 15) / 16, glm_part_rows / T}));
      // Prefill steps (>= GLM_SMLA_ROWS rows, default 64) on GPUs with neural accelerators: mlx-lm's fused sparse MLA kernel
      // (kernels/model/glm_smla.metal, tensor ops; one threadgroup per row and 16 heads, no key split); decode and small steps
      // keep the split kernel below, which fills the GPU at small T.
      static const int smla_rows = knob::i(KN::GLM_SMLA_ROWS);
      if (g.nax && smla_rows > 0 && T >= smla_rows) {
        const int mb = max_blocks;
        e.k("glm_idx_slots").buf(0, glm_sel).buf(1, glm_cnt).buf(2, io.pos).buf(3, io.tseq).buf(4, io.block_table).buf(5, glm_slots)
            .buf(6, glm_nk).args(7, mb);
        e.threads(S3(2048, T), S3(256, 1, 1));
        const float sc = 1.f / 16.f;
        e.k("glm_smla").buf(0, glm_qa).buf(1, kc[ly.idx]).buf(2, glm_slots).buf(3, glm_nk).buf(4, glm_ol).args(5, sc);
        e.groups(S3(1, T * (NH / 16)), S3(256));
        goto glm_attn_done;
      }
      if (glm_lmqa && T <= glm_lm_rows) {
        const ops::LmqaPlan lp = (glm_rows2 & 8) ? glm_lmqa->plan(T, 2048, -1, 0, 0, 0) : glm_lmqa->plan(T, 2048);
        ops::LmqaIO lio;
        lio.q = glm_qa, lio.q_rs = NH * 576, lio.q_hs = 576;
        lio.cache_a = kc[ly.idx], lio.bt_a = io.block_table, lio.bs_a = max_blocks;
        lio.cache_b = kc[ly.idx], lio.bt_b = io.block_table, lio.bs_b = max_blocks;
        lio.list = glm_sel, lio.count = glm_cnt, lio.list_stride = 2048;
        lio.row_seq = io.tseq, lio.row_pos = io.pos;
        lio.out = glm_ol, lio.o_rs = NH * 512, lio.o_hs = 512;
        lio.scratch = glm_lm_scr;
        glm_lmqa->encode(e, lp, lio);
        goto glm_attn_done;
      }
      static const bool mma = knob::i(KN::GLM_ATTN_MMA) != 0;
      e.k(mma ? "glm_attn_mma" : "glm_attn").buf(0, glm_qa).buf(1, kc[ly.idx]).buf(2, glm_sel).buf(3, glm_cnt).buf(4, glm_part)
          .buf(5, io.block_table).buf(6, io.pos).buf(7, io.tseq).args(8, ga).args(9, S);
      e.groups(S3(T, S), S3(1024));
      e.k("glm_attn_comb").buf(0, glm_part).buf(1, glm_ol).args(2, S);
      e.threads(S3(512, NH, T), S3(256, 1, 1));
    }
  glm_attn_done:
    if (glm_dbg) glm_dbg(glm_dbg_ctx, e, li, 3, T);
    if (tc) {
      e.k("glm_unembed_tc").buf(0, glm_ol).buf(1, ly.unembed_d).buf(2, act).args(3, rg);
      e.groups(S3((T + 15) / 16, NH), S3(256));
    } else if (static const bool au = knob::i(KN::GLM_AU_SG) != 0; au && T <= 8) {  // glm53-decode step 5
      const int tm = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
      char nm[32];
      snprintf(nm, sizeof nm, "glm_unembed_sg_t%d", tm);
      e.k(nm).buf(0, glm_ol).buf(1, ly.unembed_out.wq).buf(2, ly.unembed_out.s).buf(3, ly.unembed_out.b).buf(4, act).args(5, ga);
      e.groups(S3(256 / 8, NH), S3(256));
    } else {
    e.k("glm_unembed").buf(0, glm_ol).buf(1, ly.unembed_out.wq).buf(2, ly.unembed_out.s).buf(3, ly.unembed_out.b)
        .buf(4, act);
    e.threads(S3(256, NH, T), S3(64, 1, 1));
    }
    if (glm_dbg) glm_dbg(glm_dbg_ctx, e, li, 4, T);
    // Attention output projection (K 16,384) at decode-sized steps: split-K (glm53-decode step 4, GLM_OPROJ_SK slices)
    if (!glm_gemv_sk(e, act, ly.out_proj, x, T, 1, glm_oproj_sk)) gemm(e, act, ly.out_proj, x, T, 1, true);
    if (glm_dbg) { lin.flush_split(e); glm_dbg(glm_dbg_ctx, e, li, 5, T); }
    if (!ly.glm_dense) {
      encode_moe(e, ly, T);
      capture(e, li, T);
      return;
    }
    rmsnorm_for(e, x, ly.post_norm, xn, T, H, ly.gate_up);
    gemm(e, xn, ly.gate_up, proj, T, 0);
    lin.flush_split(e);
    ActArgs aca{ly.gate_up.N / 2};
    e.k("silu_mul").buf(0, proj).buf(1, act).args(2, aca);
    e.threads(S3(aca.I, T), S3(256));
    lin.a8_ready = false;
    const bool cap = std::find(cap_layers.begin(), cap_layers.end(), li) != cap_layers.end();
    gemm(e, act, ly.down, x, T, 1, !cap && li + 1 < (int)L.size());
    if (cap) { lin.flush_split(e); capture(e, li, T); }
  }
  // A GDN layer's mixer (conv, recurrence, verify tapes, output norm) into act; src/models/qwen35/gdn.h.
  void encode_gdn(Enc& e, Layer& ly, int T, int S, const GdnArgs& ga);
  // An attention layer's mixer (attn_prep, the split / packed / chunk / NAX / QSA / tree attention kernels and
  // their combine, flash runs) into act; src/models/qwen35/attn_gqa.h.
  void encode_attn(Enc& e, Layer& ly, int T, int S, AttnArgs& aa);
  void encode_layer(Enc& e, id<MTLCommandBuffer> __strong& cb, Layer& ly, int li, int T, int S, AttnArgs& aa,
                    const GdnArgs& ga) {
    if (cfg.glm) { encode_layer_glm(e, ly, li, T); return; }
    const int H = cfg.hidden;
    if (cfg.qwen4) {
      if (ly.ple) encode_ple(e, ly, T, S);
      hyper_pre(e, ly.ahc, T, true, xn);
    } else {
      rmsnorm_for(e, x, ly.in_norm, xn, T, H, ly.in_proj);
    }
    gemm(e, xn, ly.in_proj, proj, T, 0);
    if (ly.has_qsa && qsa_on && on("attn") && !ly.iproj_fused) {
      // the in_proj GEMM left xn's int8 rows in a8u when both take the W4A8 path (same K): reuse them
      if (lin.w4a8_route(ly.in_proj, T) && lin.w4a8_route(ly.iproj, T) && ly.in_proj.K == ly.iproj.K && on("gemm")) lin.a8_ready = true;
      gemm(e, xn, ly.iproj, qsa_proj, T, 0);
    }
    if (!ly.linear) {  // per-layer attention shape (Gemma-4 global layers differ from its sliding ones)
      aa.rot = ly.rot; aa.Hkv = ly.hkv; aa.Dh = ly.dh; aa.proj_stride = ly.proj; aa.theta = ly.theta;
      aa.scale = cfg.attn_scale(ly.dh);
      aa.qs = ly.gated ? 2 * ly.dh : ly.dh;
      aa.koff = cfg.hq * aa.qs;
      aa.voff = ly.k_eq_v ? aa.koff : aa.koff + ly.hkv * ly.dh;
      const bool prop = cfg.gemma && li >= 0 && cfg.global(li);  // proportional rope: pairs (i, i + Dh/2), exponent over Dh
      aa.rpair = prop ? ly.dh / 2 : ly.rot / 2;
      aa.rden = prop ? ly.dh : ly.rot;
      aa.vnorm = cfg.gemma;
    }
    if (ly.linear && on("gdn")) {
      encode_gdn(e, ly, T, S, ga);
    } else if (!ly.linear && on("attn")) {
      encode_attn(e, ly, T, S, aa);
    }
    if (cfg.qwen4) {
      gemm(e, act, ly.out_proj, blk_out, T, 0);
      hyper_inject(e, blk_out, T, &ly.mhc);
      // the hyper-connection after this layer's MoE: the next layer's (unless it starts with the PLE, which reads
      // the streams first), the final mixer after the last layer, none for a layer outside L (the MTP head's)
      moe_next = li < 0 ? nullptr : li + 1 < (int)L.size() ? (L[li + 1].ple ? nullptr : &L[li + 1].ahc) : &mixer;
    } else if (cfg.sandwich()) {
      gemm(e, act, ly.out_proj, blk_out, T, 0);
      norm_add(e, blk_out, ly.post_attn_norm, T, cfg.post_eps);
    } else {
      gemm(e, act, ly.out_proj, x, T, 1, true);
    }
    if (const int aR = li >= 0 ? ane_rows(T) : 0) {  // FFN split with the Neural Engine
      ffn_split(e, cb, li, T, aR);
      return;
    }
    if (cfg.experts) {
      encode_moe(e, ly, T);
      // DFlash2 on the 35B-A3B (2026-11-04): the MoE layers returned before the hidden capture below, so the drafter
      // read an unwritten hcap (1.06 tokens per cycle).
      capture(e, li, T);
      return;
    }
    rmsnorm_for(e, x, ly.post_norm, xn, T, H, ly.gate_up);
    // QMMT_GLU: silu(gate) * up in the gate_up epilogue (tile-major prefill steps; same bits as gemm + silu_mul)
    const bool glu = !cfg.gemma && on("gemm") && on("act") && !(lin.fuse_a8 && lin.w4a8_route(ly.down, T)) &&
                     ly.gate_up.N == 2 * cfg.inter && lin.glu(e, xn, ly.gate_up, act, T);
    if (!glu) gemm(e, xn, ly.gate_up, proj, T, 0);
    ActArgs aca{cfg.inter};
    if (glu) {
    } else if (cfg.gemma) {
      e.k("gelu_mul").buf(0, proj).buf(1, act).args(2, aca);
      e.threads(S3(cfg.inter, T), S3(256));
    } else if (on("act") && lin.fuse_a8 && lin.w4a8_route(ly.down, T) && cfg.inter % 64 == 0) {
      e.k("silu_mul_a8").buf(0, proj).buf(1, lin.a8u).buf(2, lin.a8x).args(3, aca);
      e.threads(S3(cfg.inter / 64 * 32, T), S3(256));
      lin.a8_ready = true;
    } else if (on("act")) {
      e.k("silu_mul").buf(0, proj).buf(1, act).args(2, aca);
      e.threads(S3(cfg.inter, T), S3(256));
    }
    const bool captured = std::find(cap_layers.begin(), cap_layers.end(), li) != cap_layers.end();
    if (cfg.sandwich()) {
      gemm(e, act, ly.down, blk_out, T, 0);
      norm_add(e, blk_out, ly.post_ffn_norm, T, cfg.post_eps);
      if (ly.scalar != 1.f) {  // Gemma: the whole residual stream times the layer's scalar
        struct { int n; float s; } sa{H, ly.scalar};
        e.k("scale_rows").buf(0, x).args(1, sa);
        e.threads(S3(H, T), S3(256));
      }
    } else {
      gemm(e, act, ly.down, x, T, 1, !captured && li >= 0 && li + 1 < (int)L.size());
    }
    capture(e, li, T);
  }
  // The drafter's hidden capture: layer li's output rows into their column block of hcap.
  void capture(Enc& e, int li, int T) {
    const int H = cfg.hidden;
    if (cfg.qwen4 && li >= 0) {  // hyper-connection streams in hx: reduce them to one H-wide tap (DF_TAP)
      if (std::find(cap_layers.begin(), cap_layers.end(), li) == cap_layers.end()) return;
      lin.flush_split(e);
      flush_inject(e);  // the layer's MoE injection may be deferred into the next hyper_pre: complete the streams
      static const int mode = knob::i(KN::DF_TAP);
      for (size_t c = 0; c < cap_layers.size(); c++)
        if (cap_layers[c] == li) {
          if (mode <= 2) {
            struct { int H, hc, stride, col0, mode; } ca{H, cfg.hc, (int)cap_layers.size() * H, (int)c * H, mode};
            e.k("capture_hc").buf(0, hx).buf(1, hcap).args(2, ca);
          } else {  // 3: the next layer's attention read, 4: the final mixer's read (into xn, free until the next layer's read)
            const Layer::Hyper& hh = mode == 3 && li + 1 < (int)L.size() ? L[li + 1].ahc : mixer;
            hyper_pre(e, hh, T, false, xn);
            lin.flush_split(e);
            CapArgs ca{H, (int)cap_layers.size() * H, (int)c * H};
            e.k("capture_cols").buf(0, xn).buf(1, hcap).args(2, ca);
          }
          e.threads(S3(H, T), S3(256));
        }
      return;
    }
    for (size_t c = 0; c < cap_layers.size(); c++)
      if (cap_layers[c] == li) {
        CapArgs ca{H, (int)cap_layers.size() * H, (int)c * H};
        e.k("capture_cols").buf(0, x).buf(1, hcap).args(2, ca);
        e.threads(S3(H, T), S3(256));
      }
  }

  // The step recorded into the runtime's recorder: its own passes on the recorder's command buffer (CB_SPLIT commits go
  // to Gpu::early, as the recorder's flushes do).
  void encode_step(ops::StepRecorder& r, int T, int S) override {
    metal::StepRecorder& mr = metal::rec(r);
    mr.end_pass();
    encode_step(mr.cb, T, S);
  }
  void encode_step(id<MTLCommandBuffer> __strong& cb, int T, int S) {
    if (ms_dst >= 0) {  // mid-step snapshot (set_mid_snap): a lone sequence, rows on both sides of the point
      if (S != 1 || ms_row < 3 || ms_row >= T || ms_src < 0 || !mid_snap_ok(T)) {
        fprintf(stderr, "mid-step snapshot: unsupported step (S %d, T %d, row %d)\n", S, T, ms_row);
        abort();
      }
      int* t = ms_tab.ptr<int>();
      t[0] = ms_dst, t[1] = ms_row, t[2] = ms_row, t[3] = T - ms_row;  // S == 1: the sequence's rows start at 0
    }
    if (ms_n > 0) fill_mid_snaps(T, S);
    Enc e(g, cb);
    const int H = cfg.hidden;
    EmbedArgs ea{H};
    if (any_feed) {  // fed sequences' first tokens: the previous step's picks, before anything reads io.tok
      e.k("tok_feed").buf(0, io.tok).buf(1, io.seq_start).buf(2, feed_bufs[cur_stage]).buf(3, pick_ring[step_pick ^ 1]).args(4, S);
      e.threads(S3(S), S3(std::min(S, 64)));
    }
    if (step_blind && ple_ids_buf.buf && !ple_table.mapped.empty()) {
      fprintf(stderr, "PLE on SSD: a step fed on the GPU has no host token ids (run without lookahead)\n");
      exit(1);
    }
    if (step_blind && ple_ids_buf.buf) {  // the host hashed placeholders: every row's n-gram ids from the fed tokens
      struct { int heads_per, ngram, heads, eos, all; } na{ngram.heads_per, ngram.ngram, ngram.heads, ngram.eos, 1};
      e.k("ple_ids_gpu").buf(0, io.tok).buf(1, io.seq_start).buf(2, io.seq_len).buf(3, io.spec).buf(4, io.pos).buf(5, la_hist[cur_stage])
          .buf(6, la_ngtab).buf(7, ple_ids_buf).args(8, na);
      e.threads(S3(ngram.heads, 1, S), S3(ngram.heads, 1, 1));
    }
    e.k(embed.bits == 16 ? "embed16" : embed.bits == 8 ? "embed8" : "embed4").buf(0, io.tok).buf(1, embed.wq).buf(2, embed.s).buf(3, embed.b).buf(4, x).args(5, ea);
    e.threads(S3(H, T), S3(256));
    if (cfg.glimmer) rmsnorm(e, x, ones, x, T, H, H, H);  // scaleless norm on the embeddings
    if (cfg.gemma) {  // embeddings x sqrt(hidden), the scale rounded to bf16 as in MLX
      struct { int n; float s; } sa{H, bf16_to_f(f_to_bf16(sqrtf((float)H)))};
      e.k("scale_rows").buf(0, x).args(1, sa);
      e.threads(S3(H, T), S3(256));
    }
    // Image rows (lane mm, 28 Nov): after the token embeddings' norm / scale, which image features bypass (mlx_vlm
    // Muse Glimmer and Gemma-4 merge features into the normed / scaled embeddings). Qwen applies neither: same bits.
    if (io.any_ext) {
      e.k("embed_ext").buf(0, io.ext).buf(1, io.xin).buf(4, x).args(5, ea);
      e.threads(S3(H, T), S3(256));
    }
    GdnArgs ga{S, cfg.lhk, cfg.lhv, cfg.ldk, cfg.ldv, cfg.conv_dim(), cfg.gdn_proj(), cfg.eps, verify ? 1 : 0, cfg.qwen4};
    if (cfg.qwen4) {  // the residual becomes hc identical streams
      struct { int H, hc; } ta{H, cfg.hc};
      e.k("hc_tile").buf(0, x).buf(1, hx).args(2, ta);
      e.threads(S3(H, T), S3(256));
    }
    int li = 0;
    AttnArgs aa = attn_args(T);
    for (auto& ly : L) {
      if (cb_split && li > 0 && li % cb_split == 0 && !lin.pending.S && !lin.a8_ready && !(cfg.qwen4 && no_split_step)) {
        e.end();
        commit_early(cb);
        e.restart(cb);
      }
      encode_layer(e, cb, ly, li, T, S, aa, ga);
      li++;
    }
    lin.flush_split(e);
    if (cfg.qwen4) {  // the final mixer folds the streams (its norm is the final norm), then the output rows
      hyper_pre(e, mixer, T, false, blk_out);
      struct { int H; } gr{H};
      e.k("hc_gather_rows").buf(0, blk_out).buf(1, io.out_row).buf(2, xn).args(3, gr);
      e.threads(S3(H, io.n_out), S3(256));
    } else {
      NormArgs na{H, H, H, cfg.eps};
      e.k("rmsnorm_gather").buf(0, x).buf(1, final_norm).buf(2, xn).args(3, na).buf(4, io.out_row);
      e.groups(S3(io.n_out), S3(1024));
    }
    gemm(e, xn, lm_head, io.logits, io.n_out, 0);
    if (cfg.softcap > 0) {  // Glimmer: logits * output_multiplier, then cap * tanh(. / cap)
      struct { int n; float mult, cap; } sa{cfg.vocab, cfg.out_mult, cfg.softcap};
      e.k("logit_softcap").buf(0, io.logits).args(1, sa);
      e.threads(S3(cfg.vocab, io.n_out), S3(256));
    }
    if (step_pick >= 0) {  // the host's greedy pick of every output row (kernels/model/pipeline.metal)
      e.k("row_pick").buf(0, io.logits).buf(1, pick_ring[step_pick]).args(2, cfg.vocab);
      e.groups(S3(io.n_out), S3(1024));
    }
    if (verify) {
      // Argmax every output row, accept greedily, then replay each GDN layer over the committed rows.
      e.k("row_argmax").buf(0, io.logits).buf(1, io.pred).args(2, cfg.vocab);
      e.groups(S3(io.n_out), S3(1024));
      if (io.any_sample) {  // speculative sampling: each verify row's top-K, then accept/resample per sequence
        struct { int V, SH, PS, P0, LO; } ta{cfg.vocab, kVTopShards, kVTopShards, 0, 0};
        const bool k64 = io.vtop_k == 64 && io.samp_wide;  // 16 candidates suffice when every top_k is 1..16
        e.k(k64 ? "row_top64_shard_v" : "row_top16_shard_v").buf(0, io.logits).buf(1, io.vcpart).buf(2, io.vvpart).args(3, ta);
        e.groups(S3(kVTopShards, io.n_out), S3(256));
        e.k(k64 ? "top64_merge_v" : "top16_merge_v").buf(0, io.vcpart).buf(1, io.vvpart).buf(2, io.vcand).buf(3, io.vun).args(4, ta);
        e.groups(S3(io.n_out), S3(256));
        if (io.any_sample_full) {  // a sequence samples with top_k off: the full softmax normaliser per row
          e.k("verify_zpart").buf(0, io.logits).buf(1, io.vzpart).args(2, ta).buf(3, io.samp).buf(4, io.out_base).args(5, S)
              .buf(6, io.spec);
          e.groups(S3(kVTopShards, io.n_out), S3(256));
        }
        struct { int K, SH; } kz{k64 ? 64 : 16, io.any_sample_full ? kVTopShards : 0};
        e.k("spec_accept_s").buf(0, io.tok).buf(1, io.pred).buf(2, io.seq_start).buf(3, io.seq_len).buf(4, io.out_base).buf(5, io.spec)
            .buf(6, io.commit).buf(7, io.emit).args(8, S).buf(9, io.samp).buf(10, io.vcand).buf(11, io.vun).args(12, kz)
            .buf(13, io.vzpart).buf(14, io.vhost);
      } else {
        e.k("spec_accept").buf(0, io.tok).buf(1, io.pred).buf(2, io.seq_start).buf(3, io.seq_len).buf(4, io.out_base).buf(5, io.spec)
            .buf(6, io.commit).buf(7, io.emit).args(8, S);
      }
      e.threads(S3(S), S3(64));
      if (n_tree) {
        e.k("tree_accept").buf(0, io.tok).buf(1, io.pred).buf(2, io.seq_start).buf(3, io.seq_len).buf(4, io.out_base).buf(5, io.commit)
            .buf(6, io.emit).buf(7, io.tpath).buf(8, io.tseqs).buf(9, io.tpar).args(10, n_tree);
        e.threads(S3(n_tree), S3(32));
      }
      const BufRef& spec = n_tree ? io.spec_g : io.spec;  // tree sequences replay along their path (below)
      ReplayArgs ra{cfg.conv_dim(), cfg.lhk, cfg.lhv, cfg.ldk, cfg.ldv};
      if (ple_tape.buf) {
        struct { int C, K, D, verify, ms; } pc{cfg.hc * H, 4, 3, 1, 0};
        e.k("ple_conv_replay").buf(0, ple_tape).buf(1, ple_state).buf(2, io.slot).buf(3, io.seq_start).buf(4, io.commit)
            .buf(5, spec).args(6, pc);
        e.threads(S3(pc.C, S), S3(256));
      }
      for (auto& ly : L) {
        if (!ly.linear || tree_only || !on("replay")) continue;  // SKIP=replay: timing only (the state never advances)
        // SNAP_CAPTURE: the _snap variants also store the state after rs_tab's k committed rows (same arithmetic)
        e.k(rs_any ? "gdn_conv_replay_snap" : "gdn_conv_replay").buf(0, tape_x[ly.idx]).buf(1, conv_state[ly.idx]).buf(2, io.slot).buf(3, io.seq_start)
            .buf(4, io.commit).buf(5, spec).args(6, ra);
        if (rs_any) e.buf(7, rs_tab);
        e.threads(S3(cfg.conv_dim(), S), S3(256));
        e.k(sk(rs_any ? "gdn_replay_snap" : "gdn_replay")).buf(0, tape_c[ly.idx]).buf(1, tape_g[ly.idx]).buf(2, tape_b[ly.idx]).buf(3, ssm_state[ly.idx])
            .buf(4, io.slot).buf(5, io.seq_start).buf(6, io.commit).buf(7, spec).args(8, ra);
        if (rs_any) e.buf(9, rs_tab);
        e.threads(S3(32, cfg.ldv, S * cfg.lhv), S3(32, 4, 1));
      }
      if (n_tree) encode_tree_commit(e);
    }
    e.end();
  }

  // ---- token trees (TREE) ----
  // Per-row tree inputs for this step's tree sequences (w[b].tree): chain defaults until set_tree() installs a tree.
  // tpi[t]: the row's slot in tpart (its logits row, out_base + node index).
  BufRef tpi;
  void tree_batch(const core::StepHost& h, int T);
  // Install a tree for batch sequence b (its rows must be a tree sequence of t.n rows): tokens after the root, rope
  // positions pos0 + depth, parents, depths, ancestor masks. Host writes: call before the verify command buffer runs.
  void set_tree(int b, int pos0, const Tree& t) override;
  // After tree_accept: replay the GDN layers along each accepted path, and move the path's KV into place.
  void encode_tree_commit(Enc& e);
  // The Model interface (src/core/model.h; refactor P10): what the runtime reads, from the members above.
  core::ModelInfo info() const override {
    core::ModelInfo i;
    i.family = cfg.family();
    i.vocab = cfg.vocab, i.hidden = cfg.hidden, i.moe = cfg.experts != 0;
    i.exact_ctx_limited = cfg.qwen4 && !qsa_on;
    i.spill = !(cfg.qwen4 || cfg.glm);  // see the server's SPILL_DIR check (Gemma enabled 21 Nov: restored turns proven identical)
    i.kv8 = kv8, i.kv4 = kv4, i.state_bf16 = state_bf16, i.kv4_rot = kv4_rot;
    i.row_inv = row_inv;
    return i;
  }
  core::DeviceCaps caps() const override {
    core::DeviceCaps c;
    c.cores = g.cores, c.tensor_units = g.nax, c.sg_tiles = lin.sg_tiles != 0, c.w4a8 = lin.use_w4a8, c.w4a8_max = lin.w4a8_max;
    c.tiling = this;  // fill_rows
    return c;
  }
  core::Capacity capacity() const override { return {max_tokens, max_seqs, n_slots, n_blocks, max_blocks}; }
  const core::CacheLayout& layout() const override { return cache.L; }
  CacheStore& caches() { return cache; }
  void block_regions(int b, const core::RegionFn& f) override { cache.block_regions(b, f); }
  void slot_regions(int s, const core::RegionFn& f) override { cache.slot_regions(s, f); }
  void copy_slot(ops::StepRecorder& r, int src, int dst) override { cache.encode_copy_slot(metal::rec(r).blit(), src, dst); }
  void zero_slot(ops::StepRecorder& r, int s) override { cache.encode_zero_slot(metal::rec(r).blit(), s); }
  void drafts_written(ops::StepRecorder& r, const std::vector<std::array<int, 2>>& h2, int maxn) override {
    static const bool stale = knob::present(KN::PLE_IDS_STALE);  // A/B only: the 0.7.1 behaviour
    if (!stale && ple_ids_buf.buf && ple_table.mapped.empty() && !h2.empty()) ple_ids_fix(metal::rec(r).enc(), h2, maxn);
  }
  bool block_drafts_ok() const override { return ple_ids_fix_ok(); }
  void copy_page(ops::StepRecorder& r, int src_block, int dst_block) override {
    cache.encode_copy_page(metal::rec(r).blit(), src_block, dst_block);
  }
  // Mid-step snapshot (core::Model, MID_SNAP): the GDN prefill kernels (GDN_PF_ALL path) run a lone sequence's chunk
  // in two parts and copy the fp32 state between them (lossless: the outputs are those of one run); the conv state at
  // the point is written straight into the snapshot slot. Slot state must be GDN conv + fp32 ssm only. Verify mode
  // (a drafter attached) is fine: the chunk is a prefill (spec[0] = 0), so both parts store their state.
  int ms_src = -1, ms_row = 0, ms_dst = -1;
  BufRef ms_tab;  // int[4]: dst slot, rows before the point, start of the second part, its rows
  bool mid_snap_ok(int T) const override {
    // Flash-Next (fn-decode 22 Nov): + the PLE conv history at the point (ple_conv writes it into the slot); QSA keys
    // and pools live in the KV blocks (the point is block-aligned), MTP stays off. Default on since fn-decode c21
    // (22 Nov): snapshot bytes identical; served text = an uncached prompt's (one step, no tail); 2k TTFT -8%.
    static const bool fn_ms = knob::i(KN::MID_SNAP) != 0;  // -1 auto resolves to 1 or 2
    return (cfg.qwen4 ? fn_ms : !ple_state.buf) && !cfg.sandwich() && !cfg.mtp && !state_bf16 && !conv_state.empty() &&
           (gdn_pf_all || cfg.qwen4) && fn_gdn_pf > 0 && T >= fn_gdn_pf && cfg.ldk == 128 && fn_gdn_r > 1 && cfg.ldv % (4 * fn_gdn_r) == 0 &&
           cfg.conv_k == 4 && T <= max_tokens;
  }
  void set_mid_snap(int src, int row, int dst) override { ms_src = src, ms_row = row, ms_dst = dst; }
  // MID_SNAP=2 (midsnap lane, Model::MidSnap): any step, any number of prefill sequences with a point. The GDN
  // recurrence runs in two launches (every sequence up to its point or its end, copies of the armed sequences' state
  // into their snapshot slots, then the armed sequences' rows after the point), so each sequence's outputs and final
  // state are those of one run, and the snapshot is the state the old split step left at the point, in the state's own
  // storage precision (fp32, or bf16 with STATE_BF16: a separate step stored the same rounded state). The conv tail at
  // the point goes straight into the slot (gdn_conv_pf_state), Flash-Next's PLE history too (ple_conv, ms_tab2's per-b
  // pairs). MTP KV is paged in the same blocks and the MTP head's per-slot rows are rewritten by the next step's rows
  // (a resume always re-reads at least one), so MTP models need no copy.
  // ms_tab2 regions (each max_seqs ints): 0-1 per step sequence b {dst or -1, row} (ple_conv); 2-5 per armed k: dst, start
  // row, rows before the point, 0 (spec); 6 per b: part-1 rows (row if armed, else seq_len); 7-9 per armed k: source slot,
  // part-2 start, part-2 rows.
  static constexpr int kMs2Regions = 10;
  BufRef ms_tab2;
  std::vector<Model::MidSnap> ms2;
  int ms_n = 0;
  bool mid_snap_ok(int T, int rows, int row) const override {
    return ms_tab2.buf && (cfg.qwen4 || !ple_state.buf) && !cfg.sandwich() && !conv_state.empty() && (gdn_pf_all || cfg.qwen4) &&
           fn_gdn_pf > 0 && T >= fn_gdn_pf && cfg.ldk == 128 && fn_gdn_r > 1 && cfg.ldv % (4 * fn_gdn_r) == 0 && cfg.conv_k == 4 &&
           T <= max_tokens && row >= 3 && row < rows;
  }
  void set_mid_snaps(const Model::MidSnap* v, int n) override {
    ms2.assign(v, v + n);
    ms_n = n;
  }
  BufRef ms2_at(int region) const { return ms_tab2.at((size_t)region * max_seqs * 4); }
  void fill_mid_snaps(int T, int S) {
    const int* st = io.seq_start.ptr<int>();
    const int* ln = io.seq_len.ptr<int>();
    const int* sl = io.slot.ptr<int>();
    const int* sp = io.spec.ptr<int>();
    int* t = ms_tab2.ptr<int>();
    auto R = [&](int region) { return t + (size_t)region * max_seqs; };
    for (int b = 0; b < S; b++) R(0)[2 * b] = -1, R(0)[2 * b + 1] = 0, R(6)[b] = ln[b];
    for (int k = 0; k < ms_n; k++) {
      const auto& x = ms2[k];
      const int b = x.seq;
      if (b < 0 || b >= S || sp[b] || x.row < 3 || x.row >= ln[b] || x.dst < 0 || !mid_snap_ok(T, ln[b], x.row)) {
        fprintf(stderr, "mid-step snapshot: unsupported (seq %d of %d, row %d, rows %d, spec %d, T %d)\n", b, S, x.row,
                b >= 0 && b < S ? ln[b] : -1, b >= 0 && b < S ? sp[b] : -1, T);
        abort();
      }
      if (R(0)[2 * b] >= 0) { fprintf(stderr, "mid-step snapshot: two points for seq %d\n", b); abort(); }
      R(0)[2 * b] = x.dst, R(0)[2 * b + 1] = x.row;
      R(2)[k] = x.dst, R(3)[k] = st[b], R(4)[k] = x.row, R(5)[k] = 0;
      R(6)[b] = x.row;
      R(7)[k] = sl[b], R(8)[k] = st[b] + x.row, R(9)[k] = ln[b] - x.row;
    }
  }
  // SNAP_CAPTURE (q27-gap 25 Nov): the chain replay kernels' _snap variants (kernels/model/spec.metal). Plain Qwen3.5-class
  // GDN slots only (conv k 4 + ssm): no PLE history (Flash-Next / Glimmer), no MTP, no hyper-connections.
  BufRef rs_tab;
  bool rs_any = false;
  bool replay_snap_ok() const override {
    return verify && !ple_state.buf && !cfg.qwen4 && !cfg.mtp && !conv_state.empty() && cfg.conv_k == 4;
  }
  int slot_compare(int a, int b) const override {
    std::vector<std::pair<const char*, size_t>> ra, rb;
    cache.slot_regions(a, [&](char* p, size_t n) { ra.push_back({p, n}); });
    cache.slot_regions(b, [&](char* p, size_t n) { rb.push_back({p, n}); });
    if (ra.size() != rb.size() || ra.empty()) return -1;
    for (size_t i = 0; i < ra.size(); i++)
      if (ra[i].second != rb[i].second || memcmp(ra[i].first, rb[i].first, ra[i].second)) return 1;
    return 0;
  }
  void set_replay_snap(int b, int k, int dst) override {
    if (b < 0 || b >= max_seqs) return;
    int* t = rs_tab.ptr<int>();
    t[2 * b] = k, t[2 * b + 1] = dst;
    rs_any = true;
  }
  void set_verify(bool on) override { verify = on; }
  core::SpecCaps spec_caps() const override {
    core::SpecCaps c;
    c.trees = io.tpath.buf != nil, c.max_out = io.max_out, c.tape_rows = tape_rows, c.spec_rows = spec_rows, c.vtop_k = io.vtop_k;
    c.tape_bytes = mem_tapes;
    return c;
  }
  core::StepResult result(int T, int S) const override {
    core::StepResult r = io.result(T, S, cfg.vocab);
    r.pick = step_pick >= 0 ? pick_ring[step_pick].ptr<int>() : nullptr;
    return r;
  }
  StepHooks& hooks() override { return *this; }
  int split() const override { return cb_split; }
  void set_split(int layers) override { cb_split = layers; }
  void set_no_split(bool on) override { no_split_step = on; }
};

// Member definitions by area (refactor P11c).
#include "models/qwen35/load.h"
#include "models/qwen35/glm_mtp_load.h"
#include "models/qwen4/hyper.h"
#include "models/qwen35/moe_qwen.h"
#include "models/qwen35/attn_gqa.h"
#include "models/qwen35/ane_split.h"
#include "models/qwen4/qsa.h"
#include "models/qwen35/gdn.h"
#include "models/qwen35/tree_gpu.h"
