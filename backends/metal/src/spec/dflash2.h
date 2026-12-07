// DFlash2 drafter for Qwen3.8-27B (z-lab/incoai "Qwen3.8-27B-DFlash2"): 5 Qwen3-style layers that attend,
// non-causally within a block, to a sliding window of projected target hidden states, plus a candidate selector.
// Linear weights are quantized to 8-bit at load. Shares the target's embedding and lm_head.
//
// Per cycle and sequence: append the context rows the target just committed (their captured hidden states),
// then run the block [staged token, mask x (L-1)] and write the selected draft tokens into the target's verify
// rows. Everything is encoded into the caller's command buffer.
//
// Refactor P13: a spec::Drafter that sees its target only through spec::TargetTaps (src/spec/drafter.h) and the
// Model interface (capacity, vocabulary); its block scratch is sized by core::SpecSizing. (Was src/dflash.h, struct
// Drafter over Qwen35&.)
#pragma once
#include <array>
#include <map>
#include <cmath>
#include "../core/config.h"
#include "../backend/metal/gpu.h"
#include "../core/model.h"
#include "../backend/metal/backend.h"
#include "../models/qwen35/args.h"  // EmbedArgs (kernels/common/core.metal), ActArgs (ops/linear.h)
#include "../core/tree.h"
#include "drafter.h"

struct DynConvArgs { int H, G, group, half_, kp_stride, has_res; };
struct Top16Args { int V, SH, PS, P0, LO; };
struct DqkArgs { int Hq, Hkv, D, ring, in_stride, with_q; float eps, theta; };
// Hkv here is the attention kernels' kv-head count: Hq / 4 (their fixed 4 query heads per kv head). A drafter with
// 8 query heads per kv head (RadixArk's Qwen4 DFlash2: 16 / 2) runs as twice the kv heads, each real one read by
// kvdiv = 2 of them; the rings keep the real heads. causal: block rows see the block's keys up to their own (the
// config's is_causal; z-lab / incoai blocks are non-causal).
struct DattnArgs { int Hq, Hkv, D, ring, window, splits, chunk; float scale; int seg, kvdiv, causal; };
struct GatherArgs { int cols; };

struct DFlash2 : spec::BlockDrafter {
  Gpu& g;
  spec::TargetTaps& tgt;
  const core::Capacity cap;  // the target's (max_tokens, max_seqs, n_slots)
  const core::ModelInfo mi;  // the target's (vocab, moe)
  int H, I, Hq, Hkv, D, nl, trained_block, window, ring, mask_id;  // block, max_rows: spec::BlockDrafter
  bool causal = false;  // the config's is_causal (RadixArk's Qwen4 DFlash2); z-lab / incoai blocks are non-causal
  float eps, theta;
  std::vector<int> target_layers;
  QLinear fc, hproj;
  BufRef hidden_norm, norm, pred_cb, succ_cb;
  struct L {
    BufRef in_norm, post_norm, q_norm, k_norm, base_attn, base_mlp;
    QLinear kp_attn, kp_mlp, qkv, o, gate_up, down;
  };
  std::vector<L> layers;
  std::vector<BufRef> kr, vr;  // ring caches per layer: [n_slots, ring, Hkv, D]
  // Scratch (rows = max_tokens for context appends, max_seqs * block for blocks)
  BufRef cx, cxn, kv, x, h, h2, kp, qkv, q, attn, ao, gu, act, xn, hp, cand, unary, part, cpart, vpart, tlog;
  // Draft vocabulary (DRAFT_VOCAB, e.g. 98304; default 0 = all): the drafter scores ids [0, dv) plus the special-token tail
  // [tail_lo, vocab) through views of the target's lm_head. 0.06% of code tokens and 0.18% of English ones lie in
  // between (they can only be rejected drafts; verification is unchanged). DRAFT_VOCAB=0 scores the full vocabulary.
  int dv = 0, tail_lo = 0;
  size_t mem_total = 0, mem_rings = 0;
  // 8-bit context rings (RING8, default on since 2026-11-04; kernels/model/spec.metal): int8 K/V + a float scale per
  // (position, kv head), about half the bytes per state slot. Affects only the drafts (verification keeps the output
  // exact): acceptance unchanged (laptop spec_test 12.34 / 6.52 vs 6.56 tokens per cycle), M6 drafter 2.8 -> 2.3 GiB
  // (+0.5 GiB of KV), M5 Pro 4.4 -> 3.1. RING8=0: bf16 rings.
  bool ring8 = knob::on(KN::RING8);
  size_t slot_ring_bytes() const { return (size_t)ring * Hkv * (ring8 ? D + 4 : D * 2); }  // one slot of one layer's K (or V) ring
  id<MTLComputePipelineState> rk(const char* name) { return g.pso_fc(name, {{30, ring8}}); }  // bytes allocated by the drafter (weights, context rings, scratch) and its rings
  // Inputs for the two phases
  BufRef c_rows[3], c_pos[3], c_tseq[3], c_slot[3], b_tok, b_pos, b_tseq, b_start, b_len, b_spec, b_slot, b_vstart;

  // dflt: the widest block without DRAFT_BLOCK (kMaxBlock; MoE targets 8, see the Scheduler constructor)
  static int env_block(int dflt = kMaxBlock) { return std::clamp(knob::i(KN::DRAFT_BLOCK, dflt), 2, kMaxBlock); }
  // The widest block without DRAFT_BLOCK for a target: dense kMaxBlock; MoE (Qwen3.6-35B-A3B, Qwen4-35B-A3B) the trained block (8)
  static int block_default(const core::ModelInfo& t, int trained = 8) {
    return !t.moe ? kMaxBlock : std::min(trained, kMaxBlock);
  }
  static spec::TargetTaps& taps_of(Model& m) {
    if (!m.taps()) { fprintf(stderr, "DFlash2: the target model exposes no drafter taps\n"); exit(1); }
    return *m.taps();
  }
  DFlash2(Gpu& g, Model& target, const Checkpoint& ck, core::SpecSizing sizing = {})
      : g(g), tgt(taps_of(target)), cap(target.capacity()), mi(target.info()) {
    const size_t mem0 = g.dev.currentAllocatedSize;
    const json::Value& c = ck.config;
    H = c["hidden_size"].i();
    I = c["intermediate_size"].i();
    Hq = c["num_attention_heads"].i();
    Hkv = c["num_key_value_heads"].i();
    D = c["head_dim"].i();
    nl = c["num_hidden_layers"].i();
    eps = c["rms_norm_eps"].n;
    theta = c["rope_parameters"]["rope_theta"].n;
    window = c["sliding_window"].i();
    causal = c.has("is_causal") && c["is_causal"].type == json::Value::Bool && c["is_causal"].b;
    const json::Value& dc = c["dflash_config"];
    mask_id = dc["mask_token_id"].i();
    // The trained block size (DFlash2: 8). Block 8 was useless until 2026-10-30 because draft_attn only computed 5
    // rows (DMAXR = 5): rows 6-8 drafted junk and 4.28 tokens/cycle became 5.68 once fixed. At most kMaxBlock.
    // Since 2026-11-02 the drafter runs blocks past its trained size, up to kMaxBlock (16): the extra rows are more
    // mask tokens at the next positions (as TensorFold's 16-wide lanes do); `block` is the widest block the scheduler
    // may pick (DRAFT_BLOCK overrides; trained_block keeps the config's value).
    trained_block = (int)dc["block_size"].i();
    // MoE targets (35B-A3B): no blocks past the trained 8 unless DRAFT_BLOCK asks (rows cost experts' weights).
    block = env_block(block_default(mi, trained_block));
    // Qwen4-35B-A3B (family qwen4): never past 8. At DRAFT_BLOCK 16 a single greedy stream committed a token the target
    // ranks below its top 20 (spec_test, UD-IQ4_XS exact, Studio M5 Ultra, 5 Dec 2026: plain 'array' at -0.35, drafted
    // '2' < -12.7), while blocks 8 and 12 diverged only at near-ties: a verify path for wider Qwen4 blocks is wrong
    // (not yet found). Until it is, wider blocks are refused here, whatever DRAFT_BLOCK says.
    // 6 Dec (q4-single): the cause was the verify rows' PLE n-gram ids (Qwen35::ple_ids_fix); Q4_BLOCK_CAP lifts the cap
    // for the gate runs until wider blocks are shown lossless (to near-ties) and worth their cost.
    static const int q4cap = knob::i(KN::Q4_BLOCK_CAP);
    if (mi.family == "qwen4" && block > q4cap) {
      fprintf(stderr, "inferd: DRAFT_BLOCK=%d clamped to %d for this Qwen4 target (Q4_BLOCK_CAP)\n", block, q4cap);
      block = q4cap;
    }
    for (auto& v : dc["target_layer_ids"].a) target_layers.push_back(v.i());
    ring = window + kMaxBlock;
    if ((Hq != 4 * Hkv && Hq != 8 * Hkv) || D != 128 || dc["selector_rank"].i() != 256 || dc["selector_top_k"].i() != 16 ||
        dc["conv_kernel_size"].i() != 2) {
      fprintf(stderr, "drafter: unsupported shape\n");
      exit(1);
    }
    // The drafter's layer linears in 4-bit (DRAFT_BITS=8 for 8-bit): half the bytes per cycle, acceptance unchanged
    // (4.06 vs 4.08 tokens/cycle at block 5, 5.71 vs 5.78 at block 8).
    const int qb = knob::i(KN::DRAFT_BITS);
    fc = load_qlinear_bf16_q8(g, ck, {"fc.weight"});
    hproj = load_qlinear_bf16_q8(g, ck, {"candidate_selector.hidden_projection.weight"});
    tgt.prepare_linears({&fc, &hproj});
    tgt.reserve_scratch(fc.K);  // fc's K (target layers x hidden) is wider than any target GEMM's W4A8 scratch
    hidden_norm = ck.load(g, "hidden_norm.weight");
    norm = ck.load(g, "norm.weight");
    pred_cb = ck.load(g, "candidate_selector.predecessor_codebook");
    succ_cb = ck.load(g, "candidate_selector.successor_codebook");
    for (int l = 0; l < nl; l++) {
      std::string p = "layers." + std::to_string(l) + ".";
      L ly;
      ly.in_norm = ck.load(g, p + "input_layernorm.weight");
      ly.post_norm = ck.load(g, p + "post_attention_layernorm.weight");
      ly.q_norm = ck.load(g, p + "self_attn.q_norm.weight");
      ly.k_norm = ck.load(g, p + "self_attn.k_norm.weight");
      ly.base_attn = ck.load(g, p + "attention_conv.base_kernel");
      ly.base_mlp = ck.load(g, p + "mlp_conv.base_kernel");
      ly.kp_attn = load_qlinear_bf16_q8(g, ck, {p + "attention_conv.kernel_projection.weight"}, qb);
      ly.kp_mlp = load_qlinear_bf16_q8(g, ck, {p + "mlp_conv.kernel_projection.weight"}, qb);
      ly.qkv = load_qlinear_bf16_q8(g, ck, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight",
                                            p + "self_attn.v_proj.weight"}, qb);
      ly.o = load_qlinear_bf16_q8(g, ck, {p + "self_attn.o_proj.weight"}, qb);
      ly.gate_up = load_qlinear_bf16_q8(g, ck, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, qb);
      ly.down = load_qlinear_bf16_q8(g, ck, {p + "mlp.down_proj.weight"}, qb);
      tgt.prepare_linears({&ly.kp_attn, &ly.kp_mlp, &ly.qkv, &ly.o, &ly.gate_up, &ly.down});
      layers.push_back(ly);
      kr.push_back(g.alloc((size_t)cap.n_slots * slot_ring_bytes()));
      vr.push_back(g.alloc((size_t)cap.n_slots * slot_ring_bytes()));
    }
    // Block rows: the scheduler's cap on verify rows when the caller set one (core::SpecSizing: 128 for 16
    // sequences instead of 16 x 16), else every sequence at the widest block.
    max_rows = sizing.rows > 0 ? sizing.rows : cap.max_seqs * kMaxBlock;
    int CT = cap.max_tokens, BT = max_rows, R = std::max(CT, BT);
    cx = g.alloc((size_t)CT * target_layers.size() * H * 2);
    cxn = g.alloc((size_t)CT * H * 2);
    kv = g.alloc((size_t)CT * 2 * Hkv * D * 2);
    x = g.alloc((size_t)BT * H * 2);
    h = g.alloc((size_t)R * H * 2);
    h2 = g.alloc((size_t)BT * H * 2);
    kp = g.alloc((size_t)BT * 4 * (H / 16) * 2);
    qkv = g.alloc((size_t)BT * (Hq + 2 * Hkv) * D * 2);
    q = g.alloc((size_t)BT * Hq * D * 2);
    attn = g.alloc((size_t)BT * Hq * D * 2);
    ao = g.alloc((size_t)BT * H * 2);
    gu = g.alloc((size_t)BT * 2 * I * 2);
    act = g.alloc((size_t)BT * I * 2);
    xn = g.alloc((size_t)BT * H * 2);
    hp = g.alloc((size_t)BT * 256 * 2);
    cand = g.alloc((size_t)BT * 16 * 4);
    cpart = g.alloc((size_t)BT * 256 * 16 * 4);  // sharded top-16: up to 256 shards per row
    vpart = g.alloc((size_t)BT * 256 * 16 * 4);
    unary = g.alloc((size_t)BT * 16 * 4);
    {
      const int V = mi.vocab;
      // 2 Nov: off (on agent text the Studio's acceptance fell 4.46 -> 4.15 at 16k and 5.14 -> 4.62 at 64k). 22 Nov: on
      // for the 248,320-token Qwen vocabulary. quick64 16 x 16k showed no loss on either mini (M5 Pro 168.2 vs 168.4,
      // M6 68.1 vs 66.5 tok/s, 32/32 answers), and the served single-stream bar was +1-4% on both. DRAFT_VOCAB=0 restores
      // the full head. Drafter only: verification is unchanged.
      dv = knob::set(KN::DRAFT_VOCAB) ? knob::i(KN::DRAFT_VOCAB) : V == 248320 ? 98304 : 0;
      // Qwen3.5/3.8 specials from 248044; the view must start on a weight tile (64 rows under WXA16T_64)
      tail_lo = knob::i(KN::DRAFT_TAIL, V == 248320 ? (knob::i(KN::WXA16T_64) > 0 ? 248000 : 248032) : V);
      if (dv <= 0 || dv >= tail_lo || tail_lo > V) dv = 0;
      if (dv) {
        tlog = g.alloc((size_t)BT * (V - tail_lo) * 2);
      }
    }
    {
      const int dchunk = knob::i(KN::DRAFT_CHUNK);
      const int max_splits = (window + kMaxBlock - 1 + dchunk - 1) / dchunk;
      part = g.alloc((size_t)BT * Hq * max_splits * (D + 2) * 4);  // sequences x row instance x splits x query heads
    }
    // set 2: MID_SNAP=2's rows before mid-step snapshot points (Scheduler::step), beside set 0's opening append
    for (int k = 0; k < (knob::i(KN::MID_SNAP) < 0 || knob::i(KN::MID_SNAP) >= 2 ? 3 : 2); k++) {
      c_rows[k] = g.alloc(CT * 4);
      c_pos[k] = g.alloc(CT * 4);
      c_tseq[k] = g.alloc(CT * 4);
      c_slot[k] = g.alloc(CT * 4);
    }
    b_tok = g.alloc(BT * 4);
    b_pos = g.alloc(BT * 4);
    b_tseq = g.alloc(BT * 4);
    b_start = g.alloc(cap.max_seqs * 4);
    b_len = g.alloc(cap.max_seqs * 4);
    b_spec = g.alloc(cap.max_seqs * 4);
    b_slot = g.alloc(cap.max_seqs * 4);
    b_vstart = g.alloc(cap.max_seqs * 4);
    mem_total = g.dev.currentAllocatedSize - mem0;
    mem_rings = (size_t)nl * 2 * cap.n_slots * slot_ring_bytes();
  }

  // Context append: rows of the target's hidden capture (TargetTaps::captured) to enter into each sequence's ring, with
  // their positions and slots (up to max_tokens rows). `set` picks one of two input-buffer sets so two appends
  // can share a command buffer.
  using CtxRow = spec::CtxRow;
  void encode_context(Enc& e, const std::vector<CtxRow>& all, int set = 0) {
    // One call can carry more rows of a slot than its ring holds: a prefill step is up to PREFILL_STEP rows (8,192 on
    // Flash-Next / Qwen4 targets) and the ring is window + kMaxBlock entries. draft_qk writes position p at ring entry
    // p % ring, one thread group per row and kv head, so two rows of a slot a multiple of the ring apart write the
    // same entry in the same dispatch and the entry keeps whichever landed last, K and V independently. Only the
    // newest `ring` positions of a slot can stay in its ring anyway: the older rows of the call are dropped here.
    std::vector<CtxRow> kept;
    if ((int)all.size() > ring) {
      std::map<int, int> last;  // slot -> its highest position in this call
      for (auto& r : all) {
        auto it = last.find(r.slot);
        if (it == last.end()) last[r.slot] = r.pos;
        else it->second = std::max(it->second, r.pos);
      }
      for (auto& r : all)
        if (r.pos > last[r.slot] - ring) kept.push_back(r);
    }
    const std::vector<CtxRow>& rows = (int)all.size() > ring ? kept : all;
    int n = (int)rows.size();
    if (!n) return;
    if (!c_rows[set].buf) { fprintf(stderr, "DFlash2: context set %d not allocated\n", set); abort(); }
    BufRef &cr = c_rows[set], &cp = c_pos[set], &ct = c_tseq[set], &cs = c_slot[set];
    for (int i = 0; i < n; i++) {
      cr.ptr<int>()[i] = rows[i].hcap_row;
      cp.ptr<int>()[i] = rows[i].pos;
      ct.ptr<int>()[i] = i;  // one "sequence" per row: draft_qk looks the slot up by row
      cs.ptr<int>()[i] = rows[i].slot;
    }
    int cols = (int)target_layers.size() * H;
    GatherArgs ga{cols};
    e.k("gather_rows").buf(0, tgt.captured()).buf(1, cr).buf(2, cx).args(3, ga);
    e.threads(S3(cols, n), S3(256));
    tgt.linear(e, cx, fc, h, n, 0);
    tgt.norm(e, h, hidden_norm, cxn, n, H);
    DqkArgs da{Hq, Hkv, D, ring, 2 * Hkv * D, 0, eps, theta};
    for (int l = 0; l < nl; l++) {
      // k|v rows of the fused qkv weight: run only the k and v parts via an offset view of the weight.
      // (rows_of offsets every buffer the view reads, the PF8 copy included: a weight copy left at the wrong offset
      // computed q rows as k/v and drafted junk, the 2026-10-31 QMST bug.)
      QLinear kvw = rows_of(layers[l].qkv, Hq * D, 2 * Hkv * D);
      tgt.linear(e, cxn, kvw, kv, n, 0);
      e.k(rk("draft_qk")).buf(0, kv).buf(1, layers[l].q_norm).buf(2, layers[l].k_norm).buf(3, q).buf(4, kr[l]).buf(5, vr[l])
          .buf(6, cp).buf(7, ct).buf(8, cs).args(9, da);
      e.groups(S3(Hkv, n), S3(D));
    }
  }

  // A block per speculative sequence: work[i] = (slot, position of the staged token, staged token, row of
  // the staged token in the target's verify batch). Writes the draft tokens into the target's verify rows after it.
  // tree: the caller builds the verify rows (tree.h). vlen: verify rows the sequence takes (0 = the block): a decode that
  // lands on a snapshot boundary verifies fewer rows than the drafter drafts, and draft_select fills only those.
  // len: rows drafted for the sequence (0 = L). Lengths may differ within a step (the scheduler's SPEC_FILL): every
  // kernel takes a sequence's rows from b_start / b_len, so each sequence drafts as in a uniform block of its own
  // length; the attention instance, its splits and the segment test are those of the longest block.
  using BlockSeq = spec::BlockSeq;
  int rows_of_seq(const BlockSeq& s, int L) const { return s.len > 0 ? std::min(s.len, this->block) : L; }
  void encode_block(Enc& e, const std::vector<BlockSeq>& seqs, int L = 0) {
    const int dflt = L > 0 ? L : this->block;
    int S = (int)seqs.size(), T = 0, block = 0;  // block: the longest sequence's rows
    if (!S) return;
    for (auto& s : seqs) block = std::max(block, rows_of_seq(s, dflt));
    if (S * (block <= 5 ? 5 : block <= 8 ? 8 : block <= 12 ? 12 : 16) > max_rows) {  // draft_attn's row instance
      fprintf(stderr, "drafter: %d blocks of %d rows > %d rows of scratch\n", S, block, max_rows);
      abort();
    }
    for (int b = 0; b < S; b++) {
      const int n = rows_of_seq(seqs[b], dflt);
      b_start.ptr<int>()[b] = T;
      b_len.ptr<int>()[b] = n;
      // draft_select writes chain drafts into the first b_spec verify rows (0: a tree, built by the caller)
      b_spec.ptr<int>()[b] = seqs[b].tree ? 0 : seqs[b].vlen > 0 ? std::min(seqs[b].vlen, n) : n;
      b_slot.ptr<int>()[b] = seqs[b].slot;
      b_vstart.ptr<int>()[b] = seqs[b].vrow;
      for (int j = 0; j < n; j++) {
        b_tok.ptr<int>()[T + j] = j == 0 ? seqs[b].staged : mask_id;
        b_pos.ptr<int>()[T + j] = seqs[b].pos + j;
        b_tseq.ptr<int>()[T + j] = b;
      }
      T += n;
    }
    EmbedArgs ea{H};
    const QLinear& em = tgt.embedding();  // every precision (embed4/8/16): the drafter shares the target's table
    e.k(em.bits == 16 ? "embed16" : em.bits == 8 ? "embed8" : "embed4").buf(0, b_tok).buf(1, em.wq).buf(2, em.s).buf(3, em.b).buf(4, x).args(5, ea);
    e.threads(S3(H, T), S3(256));
    const int G = H / 16;
    DqkArgs da{Hq, Hkv, D, ring, (Hq + 2 * Hkv) * D, 1, eps, theta};
    // Keys per drafter attention split: 64 gives 33 one-simdgroup threadgroups per (kv head, sequence, row group)
    // over the 2,048-key window (256: 9; drafter block 4.5 -> 3.8 ms per cycle on the Studio).
    static const int dchunk = knob::i(KN::DRAFT_CHUNK);
    int span = window + block - 1, chunk = dchunk, splits = (span + chunk - 1) / chunk;
    // DRAFT_SEG: rows past it see the whole block, rows before it only the first DRAFT_SEG (default: the trained size,
    // so the first 8 drafts of a 16-block equal block 8's; 0 = no segment, all rows see the whole block).
    static const int seg_env = knob::i(KN::DRAFT_SEG);
    const int seg = seg_env < 0 ? trained_block : seg_env > 0 ? seg_env : block;
    DattnArgs aa{Hq, Hq / 4, D, ring, window, splits, chunk, 1.f / sqrtf((float)D), seg >= block ? 1 << 20 : seg,
                 Hq / 4 / Hkv, causal ? 1 : 0};
    static const int skip = knob::i(KN::DRAFT_SKIP);  // timing only: 1 attn, 2 MLP, 4 head
    for (int l = 0; l < nl; l++) {
      auto& ly = layers[l];
      // attention sub-block: conv(prepare) -> attention -> conv(finish) + residual
      if (!(skip & 1)) {
      tgt.norm(e, x, ly.in_norm, h, T, H);
      tgt.linear(e, h, ly.kp_attn, kp, T, 0);
      dyn_conv(e, h, ly.base_attn, 0, h2, BufRef(), T, G);
      tgt.linear(e, h2, ly.qkv, qkv, T, 0);
      e.k(rk("draft_qk")).buf(0, qkv).buf(1, ly.q_norm).buf(2, ly.k_norm).buf(3, q).buf(4, kr[l]).buf(5, vr[l])
          .buf(6, b_pos).buf(7, b_tseq).buf(8, b_slot).args(9, da);
      e.groups(S3(Hq + Hkv, T), S3(D));
      // Rows per instance: 5, 8 (as 2 x 4 across threadgroups unless DRAFT_ATTN_ONE), 12 (3 x 4), 16 (4 x 4). Every
      // row of the block must be covered (block 8 drafted junk at rows 6-8 until 2026-10-30).
      static const bool grouped = !knob::present(KN::DRAFT_ATTN_ONE);
      const int dr = block <= 5 ? 5 : block <= 8 ? 8 : block <= 12 ? 12 : 16;
      const int ng = dr == 5 || (dr == 8 && !grouped) ? 1 : dr / 4;
      const char* ak = dr == 5 ? "draft_attn5" : dr == 8 ? (grouped ? "draft_attn8g" : "draft_attn8") :
                       dr == 12 ? "draft_attn12g" : "draft_attn16g";
      // DRAFT_ATTN_MMA (default on): blocks of up to 8 rows on simdgroup matrices (kernels/model/spec.metal draft_attn_mma)
      static const bool mma = knob::on(KN::DRAFT_ATTN_MMA);
      // 16 rows (DRAFT_ATTN_MMA16, lever 3): the same kernel with 8 simdgroups; drafts only (verification unchanged)
      static const bool mma16 = knob::on(KN::DRAFT_ATTN_MMA16);
      if (mma && (dr <= 8 || (dr == 16 && mma16)) && D == 128 && chunk <= 64) {
        e.k(rk(dr == 5 ? "draft_attn_mma5" : dr == 8 ? "draft_attn_mma8" : "draft_attn_mma16")).buf(0, q).buf(1, kr[l]).buf(2, vr[l])
            .buf(3, b_pos).buf(4, b_start).buf(5, b_len).buf(6, b_slot).buf(7, part).args(8, aa);
        e.groups(S3(aa.Hkv, S, splits), S3(32 * ((4 * dr + 7) / 8)));
      } else {
      e.k(rk(ak)).buf(0, q).buf(1, kr[l]).buf(2, vr[l])
          .buf(3, b_pos).buf(4, b_start).buf(5, b_len).buf(6, b_slot).buf(7, part).args(8, aa);
      e.groups(S3(aa.Hkv, S, splits * ng), S3(32));
      }
      const char* ck = dr == 5 ? "draft_attn_combine5" : dr == 8 ? "draft_attn_combine8" :
                       dr == 12 ? "draft_attn_combine12" : "draft_attn_combine16";
      e.k(ck).buf(0, part).buf(1, attn).buf(2, b_tseq).buf(3, b_start).args(4, aa);
      e.groups(S3(Hq, T), S3(D));
      tgt.linear(e, attn, ly.o, ao, T, 0);
      dyn_conv(e, ao, ly.base_attn, 1, x, x, T, G);
      }
      // MLP sub-block
      if (skip & 2) continue;
      tgt.norm(e, x, ly.post_norm, h, T, H);
      tgt.linear(e, h, ly.kp_mlp, kp, T, 0);
      dyn_conv(e, h, ly.base_mlp, 0, h2, BufRef(), T, G);
      tgt.linear(e, h2, ly.gate_up, gu, T, 0);
      ActArgs ac{I};
      e.k("silu_mul").buf(0, gu).buf(1, act).args(2, ac);
      e.threads(S3(I, T), S3(256));
      tgt.linear(e, act, ly.down, ao, T, 0);
      dyn_conv(e, ao, ly.base_mlp, 1, x, x, T, G);
    }
    if (skip & 4) return;
    tgt.norm(e, x, norm, xn, T, H);
    // Draft logits through the target's lm_head (into the target's logits buffer; the verify pass rewrites it).
    static const int sh = knob::i(KN::TOP16_SHARDS);  // 0: one threadgroup per row
    if (dv && sh > 0) {
      const int tn = mi.vocab - tail_lo;  // views taken here: the target flips lm_head after we are built
      tgt.linear(e, xn, rows_of(tgt.head(), 0, dv), tgt.logits(), T, 0);
      tgt.linear(e, xn, rows_of(tgt.head(), tail_lo, tn), tlog, T, 0);
      Top16Args ta{dv, sh, sh + 1, 0, 0}, tt{tn, 1, sh + 1, sh, tail_lo};
      e.k("row_top16_shard").buf(0, tgt.logits()).buf(1, cpart).buf(2, vpart).args(3, ta);
      e.groups(S3(sh, T), S3(256));
      e.k("row_top16_shard").buf(0, tlog).buf(1, cpart).buf(2, vpart).args(3, tt);
      e.groups(S3(1, T), S3(256));
      e.k("top16_merge").buf(0, cpart).buf(1, vpart).buf(2, cand).buf(3, unary).args(4, ta);
      e.groups(S3(T), S3(256));
    } else if (sh > 0) {
      tgt.linear(e, xn, tgt.head(), tgt.logits(), T, 0);
      Top16Args ta{mi.vocab, sh, sh, 0, 0};
      e.k("row_top16_shard").buf(0, tgt.logits()).buf(1, cpart).buf(2, vpart).args(3, ta);
      e.groups(S3(sh, T), S3(256));
      e.k("top16_merge").buf(0, cpart).buf(1, vpart).buf(2, cand).buf(3, unary).args(4, ta);
      e.groups(S3(T), S3(256));
    } else {
      tgt.linear(e, xn, tgt.head(), tgt.logits(), T, 0);
      e.k("row_top16").buf(0, tgt.logits()).buf(1, cand).buf(2, unary).args(3, mi.vocab);
      e.groups(S3(T), S3(256));
    }
    tgt.linear(e, xn, hproj, hp, T, 0);
    e.k("draft_select").buf(0, cand).buf(1, unary).buf(2, hp).buf(3, pred_cb).buf(4, succ_cb).buf(5, b_start)
        .buf(6, b_len).buf(7, b_spec).buf(8, b_tok).buf(9, tgt.verify_tokens()).buf(10, b_vstart);
    e.groups(S3(S), S3(256));
  }

  // Token trees built on the GPU (TREE_GPU=1, kernels/attn/tree.metal tree_build) from this cycle's block, straight into
  // the target's verify rows: seqs[i] = {drafter row of its block, target row of its root, pos0, rows}.
  BufRef tinfo;
  void encode_tree(Enc& e, const std::vector<std::array<int, 4>>& seqs, const TreeParams& tp, int L) {
    if (seqs.empty()) return;
    if (!tinfo.buf) tinfo = g.alloc((size_t)cap.max_seqs * 16);
    for (size_t i = 0; i < seqs.size(); i++) memcpy(tinfo.ptr<int>() + i * 4, seqs[i].data(), 16);
    struct { int budget, max_kids, max_depth, block; float temp; } a{tp.budget, tp.max_kids, tp.max_depth, L, tp.temp};
    const spec::TreeRows tr = tgt.tree_rows();
    e.k("tree_build").buf(0, cand).buf(1, unary).buf(2, hp).buf(3, pred_cb).buf(4, succ_cb).buf(5, tinfo)
        .buf(6, tgt.verify_tokens()).buf(7, tr.rpos).buf(8, tr.tpar).buf(9, tr.tdep).buf(10, tr.tanc).args(11, a);
    e.groups(S3(seqs.size()), S3(256));
  }

  void dyn_conv(Enc& e, const BufRef& in, const BufRef& base, int half_, const BufRef& out, const BufRef& res, int T,
                int G) {
    DynConvArgs a{H, G, 16, half_, 4 * G, res.buf != nil};
    e.k("dyn_conv").buf(0, in).buf(1, kp).buf(2, base.at((size_t)half_ * 2 * H * 2)).buf(3, out)
        .buf(4, res.buf != nil ? res : in).buf(5, b_tseq).buf(6, b_start).args(7, a);
    e.threads(S3(H, T), S3(256));
  }

  void encode_zero_slot(id<MTLBlitCommandEncoder> b, int s) {
    size_t sz = slot_ring_bytes();
    for (int l = 0; l < nl; l++) {
      [b fillBuffer:kr[l].buf range:NSMakeRange(s * sz, sz) value:0];
      [b fillBuffer:vr[l].buf range:NSMakeRange(s * sz, sz) value:0];
    }
  }

  void encode_copy_slot(id<MTLBlitCommandEncoder> b, int src, int dst) {
    size_t sz = slot_ring_bytes();
    for (int l = 0; l < nl; l++) {
      [b copyFromBuffer:kr[l].buf sourceOffset:src * sz toBuffer:kr[l].buf destinationOffset:dst * sz size:sz];
      [b copyFromBuffer:vr[l].buf sourceOffset:src * sz toBuffer:vr[l].buf destinationOffset:dst * sz size:sz];
    }
  }

  // spec::BlockDrafter: the same calls on the step recorder's open compute pass (copies: its blit pass).
  void encode_context(ops::StepRecorder& r, const std::vector<CtxRow>& rows, int set = 0) override {
    encode_context(metal::rec(r).enc(), rows, set);
  }
  void encode_block(ops::StepRecorder& r, const std::vector<BlockSeq>& seqs, int L = 0) override {
    encode_block(metal::rec(r).enc(), seqs, L);
  }
  void encode_tree(ops::StepRecorder& r, const std::vector<std::array<int, 4>>& seqs, const TreeParams& tp, int L) override {
    encode_tree(metal::rec(r).enc(), seqs, tp, L);
  }
  DraftOut draft_out(int row0, int L) const override {
    return DraftOut{cand.ptr<int>(), unary.ptr<float>(), hp.ptr<uint16_t>(), pred_cb.ptr<uint16_t>(), succ_cb.ptr<uint16_t>(),
                    row0, L};
  }
  void zero_slot(ops::StepRecorder& r, int s) override { encode_zero_slot(metal::rec(r).blit(), s); }
  void copy_slot(ops::StepRecorder& r, int src, int dst) override { encode_copy_slot(metal::rec(r).blit(), src, dst); }

  // spec::Drafter
  const char* name() const override { return "DFlash2"; }
  int max_block() const override { return block; }
  bool autoregressive() const override { return false; }
  const std::vector<int>& capture_layers() const override { return target_layers; }
  // The SSD tier stores each slot's context rings (K then V per layer) after the model's slot state.
  size_t slot_state_bytes() const override { return (size_t)nl * 2 * slot_ring_bytes(); }
  void slot_regions(int slot, const std::function<void(char*, size_t)>& f) override {
    const size_t rb = slot_ring_bytes();
    for (int l = 0; l < nl; l++) {
      f(kr[l].ptr<char>() + (size_t)slot * rb, rb);
      f(vr[l].ptr<char>() + (size_t)slot * rb, rb);
    }
  }
};
