// Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, model_type inkling2_loop) in inferd: the model (branch inkling,
// 22 Nov 2026). Text only. Reference: transformers 5.24.0 models/inkling2_loop (gate/refs/ref_inkling.py runs it in
// fp32 on CPU). Correctness first: simple fp32 kernels (kernels/model/inkling.metal) plus MLX's NAX bf16 GEMM for
// the bf16 linears and MLX's FP-quantized gathered kernels for the experts.
//
// Exact by default (refactor PLAN §1): the checkpoint's own weights, read natively (no conversion: the NVFP4 bytes are
// MLX's nvfp4 layout and the MXFP8 bytes its mxfp8 layout; the per-expert NVFP4 factor amax / 2688 is MLX's global
// scale divided by 448 x 6, the same f32 division); fp32 residual stream, block states, attention-residual and
// attention softmaxes, convolutions, router and loop gates; bf16 only at the linears' inputs and outputs (as
// transformers' bf16 path and MLX). The checkpoint's QAT recipe (NVFP4 / MXFP8 activation quantization of the expert
// inputs) is NOT applied: the official code does not apply it either.
//
// Architecture (config.json text_config; README of results/inkling2-mini-2026-11-22):
//   24 layers, D 2304, 24 q heads / 8 KV heads x 128, no RoPE: a relative bias from per-head 16-dim states x a
//   [16][1024] profile bank, per-token sinks, sigmoid output gate; q/k L2-clipped, v RMS-normalised without gamma;
//   k/v short convolutions (k = 4; dynamic taps in the global layers 5/11/17/23), post-attention and post-MLP
//   convolutions on the residual; block attention residuals over blocks of 6 layers; layers 6..17 run 3 passes,
//   passes 2-3 restart from the pre-loop state with 4 messages per loop layer from the previous pass (rank-64 gates);
//   MoE 128 x top 8 (sigmoid + bias, scale 8), softcapped SwiGLU; experts NVFP4 (layers 0-19) / MXFP8 (20-23);
//   final logit softcap 30, vocabulary unpadded to 200,058.
// Caches: 48 layer applications ("apps", HF's cache layer order: layers 0..23, then pass 2's loop layers, then pass
// 3's), each with its own K/V and 4 conv states; 8 apps are global (linear K/V to max_ctx), 40 sliding (a ring of
// ring_cap rows, ring_cap >= 1023 + max_tokens).
#pragma once
#include <cmath>
#include <dispatch/dispatch.h>
#include <functional>
#include <memory>
#include <string>
#include <vector>
#include "../../ops/base.h"
#include "../../ops/linear.h"  // MlxGemmParams
#include "../../core/config.h"
#include "../../formats/fv51.h"
#include "../../ops/ogq.h"
#include "args.h"

struct InkConfig {
  int D = 2304, L = 24, H = 24, Hkv = 8, Dh = 128, V = 201024, Vu = 200058, Dr = 16, rel_extent = 1024, window = 1024;
  int E = 128, K = 8, I = 1152, conv = 4, core_start = 6, core_end = 18, passes = 3, rank = 64, block = 6;
  float eps = 1e-6f, thr_q = 22.627416997969522f, thr_r = 8.f, alpha = 0.1f, n_floor = 8192.f, cap_g = 4.f,
        cap_u = 25.f, route_scale = 8.f, final_cap = 30.f;
  std::vector<bool> global;  // per layer
  explicit InkConfig(const json::Value& root) {
    const json::Value& c = root.has("text_config") ? root["text_config"] : root;
    auto gi = [&](const char* k, int& v) { if (c.has(k)) v = (int)c[k].n; };
    auto gf = [&](const char* k, float& v) { if (c.has(k)) v = (float)c[k].n; };
    gi("hidden_size", D); gi("num_hidden_layers", L); gi("num_attention_heads", H); gi("num_key_value_heads", Hkv);
    gi("head_dim", Dh); gi("vocab_size", V); gi("unpadded_vocab_size", Vu); gi("d_rel", Dr); gi("rel_extent", rel_extent);
    gi("sliding_window_size", window); gi("n_routed_experts", E); gi("num_experts_per_tok", K); gi("intermediate_size", I);
    gi("sconv_kernel_size", conv); gi("n_layers_per_attn_res_block", block);
    gf("rms_norm_eps", eps); gf("qk_l2_clip_threshold", thr_q); gf("rel_l2_clip_threshold", thr_r);
    gf("log_scaling_alpha", alpha); gf("log_scaling_n_floor", n_floor); gf("mlp_gate_softcap", cap_g);
    gf("mlp_up_softcap", cap_u); gf("route_scale", route_scale); gf("final_logit_softcapping", final_cap);
    if (c.has("loop_config")) {
      const json::Value& l = c["loop_config"];
      if (l.has("core_start")) core_start = (int)l["core_start"].n;
      if (l.has("core_end")) core_end = (int)l["core_end"].n;
      if (l.has("num_passes")) passes = (int)l["num_passes"].n;
      if (l.has("gate_rank")) rank = (int)l["gate_rank"].n;
    }
    global.assign(L, true);
    if (c.has("local_layer_ids"))
      for (auto& v : c["local_layer_ids"].a) global[(int)v.n] = false;
    else
      for (int i = 0; i < L; i++) global[i] = (i + 1) % 6 == 0;
  }
  int nloop() const { return core_end - core_start; }
  int napps() const { return L + (passes - 1) * nloop(); }
  // HF's cache layer of layer l in pass p (p = 1 .. passes; pass 1 / non-loop layers: l itself).
  int app(int l, int p) const { return p <= 1 || l < core_start || l >= core_end ? l : L + (p - 2) * nloop() + (l - core_start); }
};

struct Inkling {
  Gpu& g;
  ops::OpCtx c;
  InkConfig cfg;
  json::Value cfg_root;
  int max_tokens, max_seqs, n_slots, max_ctx, ring_cap, max_out;

  struct Experts { BufRef w, s, gs; int N = 0, K = 0; bool fp4 = true; };
  struct Fv51Experts { BufRef pay, al, meta, Q, sg; bool on = false; };
  struct Fv51Attn {
    BufRef q_pay, q_sc, og_pay, og_sc, rel_pay, rel_sc, k_pay, k_sc, v_pay, v_sc, o_pay, o_sc;
    BufRef Q_a, sg_a, Q_o, sg_o, eora_qA, eora_qB, eora_oA, eora_oB, sink, kwp, vwp;
    int k_bits = 4, v_bits = 4, ndyn = 0;
    bool on = false;
  };
  struct Fv51Head {
    BufRef t0_w, t1_pay, t1_sc, t2_pay, t2_sc, t3_pay, t3_al, Q, sg, perm, cb_vocab;
    std::vector<uint32_t> h_inv_perm;
    int n4 = 0, n3 = 0, nt = 0, n0 = 0;
    bool on = false;
  };
  struct Gate { BufRef down, forget, gain; };
  struct Layer {
    bool global = false, loop = false;
    BufRef attn_q, mlp_q;  // f32 [1 or 3][D], [D]
    BufRef in_norm, q_norm, k_norm, v_norm, post_norm;
    BufRef Wq, Wk, Wv, Wo;  // bf16: Wq = [q | gate | rel | sink] rows; Wk / Wv = [k or v | dynamic taps (global)]
    int nq = 0, nk = 0;     // rows of Wq / Wk (= Wv)
    BufRef qscale, rscale, relproj, projT, kconv, vconv, aconv, mconv;  // convs f32; projT f32 [rel_extent][Dr]
    BufRef router, rbias;
    Experts w13, w2;
    Fv51Experts fv_gu, fv_dn;
    Fv51Attn fv_attn;
    Gate gq, gk, gv, gm;
    struct Q8 { BufRef q, s; } Wq8, Wk8, Wv8, Wo8;  // INK_W8 & 1: 8-bit copies (INK_W8=2 is in the `fast` preset; 3 is an opt-in)
  };
  std::vector<Layer> L;
  BufRef embed, embed_norm, final_norm, final_q, unembed, msgq;  // msgq f32 [nloop][4][D]
  Fv51Head fv_head;
  BufRef fv_cb_exp, fv_xrot, fv_xrot_k, fv_xrot_v, fv_orot, fv_hrot, fv_eora_tmp, fv_tiles, fv_ntiles;  // native FV51MAC1 scratch
  // INK_W8 (an approximation, off in `exact`; the `fast` preset's Inkling option): 1 = 8-bit copies of the attention
  // projections for steps of <= 8 rows (decode and verify; prefill keeps the bf16 GEMM), 2 = an 8-bit head (`fast`),
  // 3 = both (a named opt-in: D10 fails on the median).
  // Symmetric int8, a half scale per 64 weights of a row, quantized at load (the bf16 tensors stay: prefill and the
  // drafter read them).
  const int w8 = knob::i(KN::INK_W8, 0);
  Layer::Q8 unembed8;

  // caches
  std::vector<BufRef> kc, vc;           // per app
  BufRef st_k, st_v, st_a, st_m;        // conv states [slot][app][3][C] f32
  // step tables
  BufRef rseq, rpos, rloc, srow0, sn, sslot, toks, lhs, iota;
  // scratch
  BufRef blocks, h0, h1, pre_h, prev_blk, prev_h, aout, msg, gated, mlp_in, resid, ymoe;
  BufRef xq, xk, xv, xm, xmf, Gq, Gk, Gv, qf, rs, ob, op;
  BufRef grp, idx, wt, xs, gu, hh, ye, offs, offs2, perm, inv;
  // MOE_OGQ (ogq-all, 26 Nov; default 2 here, identical bits): NVFP4 experts on oMLX's sorted gathered qmm with the per-expert global
  // scale (omg_gqmm_nv4, src/ops/ogq.h; MLX's _hgs dequant), MXFP8 layers unchanged; 2 = w13 from the token rows in place.
  static int ogq_level() { static const int v = [] { const int v = knob::i(KN::MOE_OGQ, 2); fprintf(stderr, "inferd: MOE_OGQ=%d (%s): %s routed experts %s\n", v, knob::set(KN::MOE_OGQ) ? "set explicitly" : "default", "Inkling NVFP4", v == 2 ? "on omg_gqmm, gate/up from the token rows in place" : v == 1 ? "on omg_gqmm" : "on MLX's gathered qmm (off)"); return v; }(); return v; }
  BufRef og_t[2][2], og_c[2], og_r[2];
  // INK_TU (opt-in, bit-changing; lane ink-tu 28 Nov): the routed experts of row-class steps on the tensor units, sorted
  // by expert, with exact weights (kernels/model/inkling_tu.metal), instead of ink_ggv. Every row-class step takes it
  // (one decode row included), so drafted == plain and alone == batched hold under it. The plan is fixed (BM = INK_TU_BM,
  // BK 64), never chosen by the step's size. Scratch: the tile list, its count and the sorted row -> token row map.
  bool tu = [] {  // not const: ink_test tucmp toggles it
    const bool v = knob::on(KN::INK_TU, false);
    if (v) fprintf(stderr, "inkling: INK_TU=1: routed experts of row-class steps on the tensor units (exact weights; other bits than ink_ggv)\n");
    return v;
  }();
  const int tu_bm = [] { const int v = knob::i(KN::INK_TU_BM, 64); return v >= 128 ? 128 : v >= 64 ? 64 : 32; }();  // 64: M5 Pro B=1 32.3 ms vs 34.6 (32), 34.2 (128)
  const bool tu_plan = knob::on(KN::INK_TU_PLAN, true);
  BufRef tu_t, tu_c, tu_r;
  BufRef fin_b, logits, picks, rlog, apart, tblocks, srows, qp;
  BufRef gcat[3], dd3[3];  // loop gates: one scratch per q / k / v chain (they run side by side)
  int n_tblocks = 0, n_srows = 0;
  // split-K decode attention: keys per split (INK_SPLIT, a multiple of 32; default 64: M5 Pro 2k decode 31.4 -> 35.1 tok/s vs 256). A row's splits depend only on
  // its own position, so any fixed value is batch-invariant; changing it changes the combine order (re-gate).
  const int kChunk = knob::i(KN::INK_SPLIT, 64);
  int max_split = 1;
  int T = 0, S = 0;
  std::vector<int> h_rseq, h_rpos, h_rloc, h_srow0, h_sn, h_sslot;

  static int vu_of(const Checkpoint& ck) { return InkConfig(ck.config).Vu; }
  // max_out: logits rows a step may ask for (default max_seqs; a drafted step wants every verify row)
  // ring_rows: rows the sliding rings keep beyond the window (default: max_tokens, one step's rows). A prefix-cache
  // snapshot stays usable while fewer rows than that were written after it (ink_server: the reply since the prompt's end).
  Inkling(Gpu& g, const Checkpoint& ck, int max_tokens, int max_seqs, int n_slots, int max_ctx, int max_out = 0, int ring_rows = 0)
      : g(g), c(g, max_tokens), cfg(ck.config), max_tokens(max_tokens), max_seqs(max_seqs), n_slots(n_slots),
        max_ctx((max_ctx + 31) / 32 * 32), max_out(std::max(max_out, max_seqs)) {  // whole 32-row pages (ink_attn_nax reads pages)
    ring_cap = (cfg.window - 1 + std::max(max_tokens, ring_rows) + 31) / 32 * 32;
    cfg_root = ck.config;
    load(ck);
    load_w8();
    alloc_caches();
    alloc_scratch();
  }
  Inkling(Gpu& g, const fv51::Pack& pk, int max_tokens, int max_seqs, int n_slots, int max_ctx, int max_out = 0, int ring_rows = 0)
      : g(g), c(g, max_tokens), cfg(pk.config), max_tokens(max_tokens), max_seqs(max_seqs), n_slots(n_slots),
        max_ctx((max_ctx + 31) / 32 * 32), max_out(std::max(max_out, max_seqs)) {
    ring_cap = (cfg.window - 1 + std::max(max_tokens, ring_rows) + 31) / 32 * 32;
    cfg_root = pk.config;
    check_fv51_dims(pk.dims);
    load_fv51(pk);
    load_w8();
    alloc_caches();
    alloc_scratch();
  }

  // ---- loading (native formats; nothing converted but bf16 -> f32 for the small f32 parameters)
  static void put_rows(const Checkpoint& ck, const std::string& name, BufRef dst, size_t byte_off) {
    auto& ti = ck.info(name);
    if (ti.dtype != "BF16") ck.reject(name, "expected BF16");
    ck.read_into(ti, dst.ptr<char>() + byte_off, ti.nbytes);
  }
  BufRef f32(const Checkpoint& ck, const std::string& n) { return ops::load_f32(c, ck, n); }
  BufRef b16(const Checkpoint& ck, const std::string& n) { return ops::load_b16(c, ck, n); }
  BufRef cat_b16(const Checkpoint& ck, const std::vector<std::string>& names, int& rows) {
    size_t bytes = 0;
    rows = 0;
    for (auto& n : names) { bytes += ck.info(n).nbytes; rows += (int)ck.info(n).shape[0]; }
    BufRef b = c.alloc(bytes);
    size_t off = 0;
    for (auto& n : names) { put_rows(ck, n, b, off); off += ck.info(n).nbytes; }
    return b;
  }
  // Static conv taps [C][1][4] -> f32 [C][4]; dynamic static_w [4][C] -> f32 [4][C] (both as stored).
  Experts experts(const Checkpoint& ck, const std::string& p) {
    Experts x;
    auto& w = ck.info(p + "_weight");
    auto& s = ck.info(p + "_weight_scale");
    x.N = (int)w.shape[1];
    x.fp4 = w.dtype == "U8";
    x.K = x.fp4 ? (int)w.shape[2] * 2 : (int)w.shape[2];
    if (x.fp4) {
      if (s.dtype != "F8_E4M3" || s.shape[2] * 16 != x.K) ck.reject(p, "NVFP4: expected E4M3 scales per 16");
      auto den = ops::read_f32(ck, p + "_weight_outer_scale_denominator");
      if (den.size() != 1 || den[0] != 2688.f) ck.reject(p, "NVFP4: outer scale denominator must be 448 x 6");
      x.gs = f32(ck, p + "_weight_amax");  // MLX nvfp4 global scale: dequant = e2m1 x e4m3 x (gs / 2688)
    } else {
      if (w.dtype != "F8_E4M3" || s.dtype != "U8" || s.shape[2] * 32 != x.K) ck.reject(p, "MXFP8: expected E8M0 scales per 32");
      x.gs = c.alloc(16);
    }
    x.w = ops::load_raw(c, ck, p + "_weight");
    x.s = ops::load_raw(c, ck, p + "_weight_scale");
    return x;
  }
  Gate gate(const Checkpoint& ck, const std::string& p) {
    return {b16(ck, p + ".down_weight"), b16(ck, p + ".forget_weight"), b16(ck, p + ".gain_weight")};
  }
  void load(const Checkpoint& ck) {
    const std::string P = "model.llm.";
    embed = ops::load_raw(c, ck, P + "embed.weight");
    embed_norm = b16(ck, P + "embed_norm.weight");
    final_norm = b16(ck, P + "norm.weight");
    final_q = f32(ck, P + "attn_res.output_query");
    unembed = ops::load_raw(c, ck, P + "unembed.weight");  // [V][D] bf16; rows >= Vu are padding (never read)
    {
      const int n = cfg.nloop(), D = cfg.D;
      auto q = ops::read_f32(ck, P + "middle_cycle_cross_pass_queries");      // [2n][D]: (q, mlp) per loop layer
      auto kv = ops::read_f32(ck, P + "middle_cycle_cross_pass_kv_queries");  // [2n][D]: (k, v)
      msgq = c.alloc((size_t)n * 4 * D * 4);
      float* m = msgq.ptr<float>();
      for (int i = 0; i < n; i++) {
        memcpy(m + ((size_t)i * 4 + 0) * D, q.data() + (size_t)(2 * i) * D, D * 4);
        memcpy(m + ((size_t)i * 4 + 1) * D, kv.data() + (size_t)(2 * i) * D, D * 4);
        memcpy(m + ((size_t)i * 4 + 2) * D, kv.data() + (size_t)(2 * i + 1) * D, D * 4);
        memcpy(m + ((size_t)i * 4 + 3) * D, q.data() + (size_t)(2 * i + 1) * D, D * 4);
      }
    }
    L.resize(cfg.L);
    for (int l = 0; l < cfg.L; l++) {
      Layer& y = L[l];
      const std::string p = P + "layers." + std::to_string(l) + ".";
      y.global = cfg.global[l];
      y.loop = l >= cfg.core_start && l < cfg.core_end;
      if (l > 0) y.attn_q = f32(ck, P + "attn_res.attn_queries." + std::to_string(l - 1));
      y.mlp_q = f32(ck, P + "attn_res.mlp_queries." + std::to_string(l));
      if (y.global) {
        y.q_norm = b16(ck, p + "q_input_norm.weight");
        y.k_norm = b16(ck, p + "k_input_norm.weight");
        y.v_norm = b16(ck, p + "v_input_norm.weight");
      } else {
        y.in_norm = b16(ck, p + "attn_norm.weight");
      }
      y.post_norm = b16(ck, p + "mlp_norm.weight");
      const std::string a = p + "attn.";
      y.Wq = cat_b16(ck, {a + "wq_du.weight", a + "gate_attn.weight", a + "wr_du.weight", a + "attn_sink_proj.weight"}, y.nq);
      if (y.global) {
        y.Wk = cat_b16(ck, {a + "wk_dv.weight", a + "k_sconv.weight_proj"}, y.nk);
        int nv;
        y.Wv = cat_b16(ck, {a + "wv_dv.weight", a + "v_sconv.weight_proj"}, nv);
        y.kconv = f32(ck, a + "k_sconv.static_w");
        y.vconv = f32(ck, a + "v_sconv.static_w");
      } else {
        y.Wk = cat_b16(ck, {a + "wk_dv.weight"}, y.nk);
        int nv;
        y.Wv = cat_b16(ck, {a + "wv_dv.weight"}, nv);
        y.kconv = f32(ck, a + "k_sconv.weight");
        y.vconv = f32(ck, a + "v_sconv.weight");
      }
      y.Wo = ops::load_raw(c, ck, a + "wo_ud.weight");
      y.qscale = b16(ck, a + "q_l2_clip.scale");
      y.rscale = b16(ck, a + "rel_l2_clip.scale");
      y.relproj = b16(ck, a + "rel_logits_proj.proj");
      {
        auto pj = ops::read_f32(ck, a + "rel_logits_proj.proj");  // [Dr][rel_extent] -> [rel_extent][Dr]
        y.projT = c.alloc(pj.size() * 4);
        float* t = y.projT.ptr<float>();
        for (int j = 0; j < cfg.Dr; j++)
          for (int d = 0; d < cfg.rel_extent; d++) t[(size_t)d * cfg.Dr + j] = pj[(size_t)j * cfg.rel_extent + d];
      }
      y.aconv = f32(ck, p + "attn_sconv.weight");
      y.mconv = f32(ck, p + "mlp_sconv.weight");
      y.router = b16(ck, p + "mlp.gate.weight");
      y.rbias = f32(ck, p + "mlp.gate.bias");
      y.w13 = experts(ck, p + "mlp.experts.w13");
      y.w2 = experts(ck, p + "mlp.experts.w2");
      if (y.loop) {
        y.gq = gate(ck, p + "controllers.attn");
        y.gk = gate(ck, p + "controllers.k");
        y.gv = gate(ck, p + "controllers.v");
        y.gm = gate(ck, p + "controllers.mlp");
      }
    }
  }
  // FV51MAC1 (src/formats/fv51.h): fv51::Pack has validated the config and every size and index below before this
  // runs; the accessors check the sizes again. InkConfig must read the header's config as Pack's Dims did.
  void check_fv51_dims(const fv51::Dims& d) const {
    const bool same = cfg.D == d.D && cfg.L == d.L && cfg.H == d.H && cfg.Hkv == d.Hkv && cfg.Dh == d.Dh && cfg.V == d.V &&
                      cfg.Vu == d.Vu && cfg.Dr == d.Dr && cfg.rel_extent == d.rel_extent && cfg.window == d.window &&
                      cfg.E == d.E && cfg.K == d.K && cfg.I == d.I && cfg.conv == d.conv && cfg.core_start == d.core_start &&
                      cfg.core_end == d.core_end && cfg.passes == d.passes && cfg.rank == d.rank && cfg.block == d.block &&
                      cfg.global == d.global;
    if (!same) { fprintf(stderr, "fv51: the config reads differently as InkConfig and as fv51::Dims (refusing the file)\n"); exit(1); }
  }
  // Raw tensor bytes (as stored) into a GPU buffer; `need` = the bytes the kernels read.
  BufRef fv_f32(const fv51::Pack& pk, const std::string& n, size_t need) {
    const uint8_t* src = pk.bytes(n, need);
    const size_t nb = pk.info(n).nbytes;
    BufRef b = c.alloc(nb);
    memcpy(b.ptr<void>(), src, nb);
    return b;
  }
  // `count` f32 ("<f4") or f16 values -> bf16.
  BufRef fv_b16(const fv51::Pack& pk, const std::string& n, size_t count) {
    BufRef b = c.alloc(count * 2);
    uint16_t* dst = b.ptr<uint16_t>();
    if (pk.elem_bytes(n) == 4) {
      const std::vector<float> src = pk.vec<float>(n, count);
      for (size_t i = 0; i < count; i++) dst[i] = fv51::f32_to_bf16(src[i]);
    } else {
      const std::vector<uint16_t> src = pk.vec<uint16_t>(n, count);
      for (size_t i = 0; i < count; i++) dst[i] = fv51::f32_to_bf16(fv51::f16_to_f32(src[i]));
    }
    return b;
  }
  Gate fv_gate(const fv51::Pack& pk, const std::string& p) {
    const size_t D = cfg.D, r = cfg.rank;
    return {fv_b16(pk, p + ".down_proj.weight", r * 2 * D), fv_b16(pk, p + ".forget_gate_proj.weight", D * r),
            fv_b16(pk, p + ".message_gate_proj.weight", D * r)};
  }
  void load_fv51(const fv51::Pack& pk) {
    const int D = cfg.D, V = cfg.V, Vu = cfg.Vu, E = cfg.E, I = cfg.I;
    dispatch_queue_t q = dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0);

    // 1. Embeddings [V, D] bf16 (zero-padded for rows >= Vu)
    embed = c.alloc((size_t)V * D * 2);
    memset(embed.ptr<void>(), 0, (size_t)V * D * 2);
    {
      // Per-token tier and row: Pack checked tier <= 3 and row < that tier's row count (rows sized from nbytes).
      const auto rows = [&](const char* n, size_t row_bytes) { return pk.info(n).nbytes / row_bytes; };
      const std::vector<uint8_t> tierv = pk.vec<uint8_t>("embed.tier_of_tok", Vu);
      const std::vector<uint32_t> rowv = pk.vec<uint32_t>("embed.row_of_tok", Vu);
      const std::vector<float> t0v = pk.vec<float>("embed.t0_w", rows("embed.t0_w", (size_t)D * 4) * D);
      const uint8_t* q4_q = pk.bytes("embed.q4_q", 0);
      const std::vector<uint16_t> q4v = pk.vec<uint16_t>("embed.q4_sc", rows("embed.q4_sc", 2));
      const uint8_t* q3_q = pk.bytes("embed.q3_q", 0);
      const std::vector<uint16_t> q3v = pk.vec<uint16_t>("embed.q3_sc", rows("embed.q3_sc", 2));
      const uint8_t* tail_p = pk.bytes("embed.tail_p", 0);
      const std::vector<uint16_t> alv = pk.vec<uint16_t>("embed.tail_al", rows("embed.tail_al", 2));
      const std::vector<float> Qv = pk.vec<float>("embed.Q", 81), sgv = pk.vec<float>("embed.sg", D);
      const uint8_t* tier = tierv.data();
      const uint32_t* row_of = rowv.data();
      const float* t0_w = t0v.data();
      const uint16_t *q4_sc = q4v.data(), *q3_sc = q3v.data(), *tail_al = alv.data();
      const float *Q = Qv.data(), *sg = sgv.data();
      const float* cb = pk.cb_vocab.data();
      const int tail_r = pk.embed_tail_r;
      const int stream_bytes = 18 * tail_r;
      const int pad = (tail_r + 15) / tail_r;
      const uint32_t mask = (1u << tail_r) - 1u;
      uint16_t* edst = embed.ptr<uint16_t>();
      dispatch_apply((size_t)Vu, q, ^(size_t tok) {
        uint8_t t = tier[tok];
        uint32_t row = row_of[tok];
        uint16_t* out = edst + tok * D;
        if (t == 3) {
          const float* s = t0_w + (size_t)row * D;
          for (int i = 0; i < D; i++) out[i] = fv51::f32_to_bf16(s[i]);
          return;
        }
        float tmp[2304], unrot[2304];
        if (t == 0) {
          const uint8_t* pq = q4_q + (size_t)row * (D / 2);
          const uint16_t* ps = q4_sc + (size_t)row * (D / 128);
          for (int g = 0; g < D / 128; g++) {
            float sc = fv51::f16_to_f32(ps[g]);
            for (int i = 0; i < 64; i++) {
              uint8_t b = pq[g * 64 + i];
              tmp[g * 128 + 2 * i + 0] = fv51::kNF4[b & 0xFu] * sc;
              tmp[g * 128 + 2 * i + 1] = fv51::kNF4[(b >> 4) & 0xFu] * sc;
            }
          }
        } else if (t == 1) {
          const uint8_t* pq = q3_q + (size_t)row * (D * 3 / 8);
          const uint16_t* ps = q3_sc + (size_t)row * (D / 128);
          for (int g = 0; g < D / 128; g++) {
            float sc = fv51::f16_to_f32(ps[g]);
            const uint8_t* pg = pq + g * 48;
            for (int c3 = 0; c3 < 16; c3++) {
              uint32_t v24 = (uint32_t)pg[c3 * 3] | ((uint32_t)pg[c3 * 3 + 1] << 8) | ((uint32_t)pg[c3 * 3 + 2] << 16);
              for (int k = 0; k < 8; k++) tmp[g * 128 + c3 * 8 + k] = fv51::kNF3[(v24 >> (3 * k)) & 7u] * sc;
            }
          }
        } else {
          const float al = fv51::f16_to_f32(tail_al[row]);
          const uint8_t* pr = tail_p + (size_t)row * 4 * stream_bytes;
          uint8_t sym[144 + 4];
          for (int s = 0; s < 4; s++) {
            const uint8_t* sb = pr + s * stream_bytes;
            for (int g = 0; g < 18; g++) {
              uint64_t val = 0;
              for (int b = 0; b < tail_r; b++) val = (val << 8) | sb[g * tail_r + b];
              for (int k = 0; k < 8; k++) sym[pad + g * 8 + k] = (uint8_t)((val >> ((7 - k) * tail_r)) & mask);
            }
            for (int j = 0; j < pad; j++) sym[j] = sym[144 + j];
            float* dst_s = tmp + s * 576;
            for (int step = 0; step < 144; step++) {
              uint32_t st = 0;
              for (int j = 1; j <= pad; j++) st = (st << tail_r) | sym[step + j];
              const float* cv = cb + (st & 0xFFFFu) * 4;
              dst_s[step * 4 + 0] = cv[0] * al;
              dst_s[step * 4 + 1] = cv[1] * al;
              dst_s[step * 4 + 2] = cv[2] * al;
              dst_s[step * 4 + 3] = cv[3] * al;
            }
          }
        }
        fv51::unrot_row(tmp, unrot, 9, 256, Q, sg);
        for (int i = 0; i < D; i++) out[i] = fv51::f32_to_bf16(unrot[i]);
      });
    }

    // 2. Native packed 4-tier LM Head (~158 MB vs 921 MB bf16)
    {
      fv_head.on = true;
      fv_head.n4 = pk.head_n4; fv_head.n3 = pk.head_n3; fv_head.nt = pk.head_nt; fv_head.n0 = pk.head_n0;
      const size_t n4 = pk.head_n4, n3 = pk.head_n3, nt = pk.head_nt, n0 = pk.head_n0;
      fv_head.t0_w = fv_f32(pk, "head.t0_w", n0 * D * 2);
      fv_head.t1_pay = fv_f32(pk, "head.t1_pay", fv51::Pack::nf4_pay(n4, D));
      fv_head.t1_sc = fv_f32(pk, "head.t1_sc", fv51::Pack::nf4_sc(n4, D));
      fv_head.t2_pay = fv_f32(pk, "head.t2_pay", n3 * D * 3 / 8);
      fv_head.t2_sc = fv_f32(pk, "head.t2_sc", n3 * (D / 128) * 2);
      fv_head.t3_pay = fv_f32(pk, "head.t3_pay", nt / 32 * 4 * 9 * 512);
      fv_head.t3_al = fv_f32(pk, "head.t3_al", nt * 2);
      fv_head.Q = fv_f32(pk, "head.Q", 81 * 4);
      fv_head.sg = fv_f32(pk, "head.sg", (size_t)D * 4);
      fv_head.h_inv_perm = pk.vec<uint32_t>("head.inv_perm", Vu);  // a permutation of [0, Vu) (Pack checked)
      const uint32_t* inv_perm = fv_head.h_inv_perm.data();
      fv_head.perm = c.alloc((size_t)Vu * 4);
      uint32_t* perm = fv_head.perm.ptr<uint32_t>();
      for (int tok = 0; tok < Vu; tok++) perm[inv_perm[tok]] = (uint32_t)tok;
      fv_head.cb_vocab = c.alloc(65536 * 4 * 2);
      __fp16* cbv = fv_head.cb_vocab.ptr<__fp16>();
      for (size_t i = 0; i < 65536 * 4; i++) cbv[i] = (__fp16)pk.cb_vocab[i];
    }

    // 3. Global side tensors
    embed_norm = fv_b16(pk, "side.embed_tokens.embed_norm.weight", D);
    final_norm = fv_b16(pk, "side.norm.weight", D);
    final_q = fv_f32(pk, "side.final_input.query", (size_t)D * 4);
    msgq = fv_f32(pk, "side.message_input.query", (size_t)cfg.nloop() * 4 * D * 4);  // already [nloop, 4, D] f32

    // 4. Layers
    const std::vector<float> rbias_v = pk.vec<float>("router_bias", (size_t)cfg.L * E);
    const float* all_rbias = rbias_v.data();
    // Shared 128 KB exp_cb128k (pre-scaled by 8/9) for native FV51MAC1 MoE kernels (4x smaller cache footprint)
    fv_cb_exp = c.alloc(16384 * 4 * 2);
    {
      const std::vector<uint16_t> srcv = pk.vec<uint16_t>("exp_cb128k", 16384 * 4);
      const uint16_t* src = srcv.data();
      __fp16* dst = fv_cb_exp.ptr<__fp16>();
      for (size_t i = 0; i < 16384 * 4; i++) dst[i] = (__fp16)(fv51::f16_to_f32(src[i]) * (32.f / 36.f));
    }
    L.resize(cfg.L);
    for (int l = 0; l < cfg.L; l++) {
      Layer& y = L[l];
      const std::string Lx = fv51::Pack::layer_tag(l);
      const std::string sp = "side.layers." + std::to_string(l) + ".";
      y.global = cfg.global[l];
      y.loop = l >= cfg.core_start && l < cfg.core_end;

      if (l > 0) y.attn_q = fv_f32(pk, sp + "attention_input.query", (size_t)(y.global ? 3 : 1) * D * 4);
      y.mlp_q = fv_f32(pk, sp + "mlp_input.query", (size_t)D * 4);
      if (y.global) {
        y.q_norm = fv_b16(pk, sp + "q_input_layernorm.weight", D);
        y.k_norm = fv_b16(pk, sp + "k_input_layernorm.weight", D);
        y.v_norm = fv_b16(pk, sp + "v_input_layernorm.weight", D);
      } else {
        y.in_norm = fv_b16(pk, sp + "input_layernorm.weight", D);
      }
      y.post_norm = fv_b16(pk, sp + "post_attention_layernorm.weight", D);

      // Native packed FV51MAC1 attention projections (~15 MB/layer vs ~50 MB bf16)
      const int nq_q = cfg.H * cfg.Dh, nq_rel = cfg.H * cfg.Dr, nq_sink = cfg.H;
      const int nkv = cfg.Hkv * cfg.Dh;
      const int ndyn = y.global ? (int)pk.dim0(sp + "self_attn.k_proj.sconv.weight_proj.weight") : 0;  // 1..32 (Pack checked)
      y.nq = nq_q + nq_q + nq_rel + nq_sink;
      y.nk = nkv + ndyn;
      y.fv_attn.on = true;
      y.fv_attn.ndyn = ndyn;
      using P = fv51::Pack;
      const size_t Dz = D, qz = (size_t)nq_q, kvz = nkv, rz = 32;  // EoRA rank 32 (Pack's kEoraRank)
      y.fv_attn.Q_a = fv_f32(pk, Lx + ".Q.attn_in", 81 * 4);
      y.fv_attn.sg_a = fv_f32(pk, Lx + ".sg.attn_in", Dz * 4);
      y.fv_attn.Q_o = fv_f32(pk, Lx + ".Q.o_in", 9 * 4);
      y.fv_attn.sg_o = fv_f32(pk, Lx + ".sg.o_in", qz * 4);
      {
        auto itk = pk.attn_bits.find(Lx + ".k"); if (itk != pk.attn_bits.end()) y.fv_attn.k_bits = itk->second;
        auto itv = pk.attn_bits.find(Lx + ".v"); if (itv != pk.attn_bits.end()) y.fv_attn.v_bits = itv->second;
      }
      const size_t kpay = y.fv_attn.k_bits == 5 ? P::nf5_pay(kvz, Dz) : P::nf4_pay(kvz, Dz);
      const size_t ksc = y.fv_attn.k_bits == 5 ? P::nf5_sc(kvz, Dz) : P::nf4_sc(kvz, Dz);
      const size_t vpay = y.fv_attn.v_bits == 5 ? P::nf5_pay(kvz, Dz) : P::nf4_pay(kvz, Dz);
      const size_t vsc = y.fv_attn.v_bits == 5 ? P::nf5_sc(kvz, Dz) : P::nf4_sc(kvz, Dz);
      const size_t relz = (size_t)cfg.H * cfg.Dr;
      y.fv_attn.q_pay = fv_f32(pk, Lx + ".attn.q.pay", P::nf4_pay(qz, Dz));     y.fv_attn.q_sc = fv_f32(pk, Lx + ".attn.q.sc", P::nf4_sc(qz, Dz));
      y.fv_attn.og_pay = fv_f32(pk, Lx + ".attn.og.pay", P::nf4_pay(qz, Dz));   y.fv_attn.og_sc = fv_f32(pk, Lx + ".attn.og.sc", P::nf4_sc(qz, Dz));
      y.fv_attn.rel_pay = fv_f32(pk, Lx + ".attn.rel.pay", P::nf4_pay(relz, Dz)); y.fv_attn.rel_sc = fv_f32(pk, Lx + ".attn.rel.sc", P::nf4_sc(relz, Dz));
      y.fv_attn.k_pay = fv_f32(pk, Lx + ".attn.k.pay", kpay);                   y.fv_attn.k_sc = fv_f32(pk, Lx + ".attn.k.sc", ksc);
      y.fv_attn.v_pay = fv_f32(pk, Lx + ".attn.v.pay", vpay);                   y.fv_attn.v_sc = fv_f32(pk, Lx + ".attn.v.sc", vsc);
      y.fv_attn.o_pay = fv_f32(pk, Lx + ".attn.o.pay", P::nf4_pay(Dz, qz));     y.fv_attn.o_sc = fv_f32(pk, Lx + ".attn.o.sc", P::nf4_sc(Dz, qz));
      if (pk.has(Lx + ".attn.q.eora_A")) {
        y.fv_attn.eora_qA = fv_f32(pk, Lx + ".attn.q.eora_A", qz * rz * 2);
        y.fv_attn.eora_qB = fv_f32(pk, Lx + ".attn.q.eora_B", rz * Dz * 2);
      }
      if (pk.has(Lx + ".attn.o.eora_A")) {
        y.fv_attn.eora_oA = fv_f32(pk, Lx + ".attn.o.eora_A", Dz * rz * 2);
        y.fv_attn.eora_oB = fv_f32(pk, Lx + ".attn.o.eora_B", rz * qz * 2);
      }
      y.fv_attn.sink = fv_b16(pk, sp + "self_attn.sink_proj.weight", (size_t)cfg.H * Dz);
      const size_t convz = (size_t)cfg.conv * kvz * 4;
      if (y.global) {
        y.fv_attn.kwp = fv_b16(pk, sp + "self_attn.k_proj.sconv.weight_proj.weight", (size_t)ndyn * Dz);
        y.fv_attn.vwp = fv_b16(pk, sp + "self_attn.v_proj.sconv.weight_proj.weight", (size_t)ndyn * Dz);
        y.kconv = fv_f32(pk, sp + "self_attn.k_proj.sconv.static_weight", convz);
        y.vconv = fv_f32(pk, sp + "self_attn.v_proj.sconv.static_weight", convz);
      } else {
        y.kconv = fv_f32(pk, sp + "self_attn.k_proj.sconv.conv1d.weight", convz);
        y.vconv = fv_f32(pk, sp + "self_attn.v_proj.sconv.conv1d.weight", convz);
      }

      y.qscale = fv_b16(pk, sp + "self_attn.q_proj.norm.scale", qz);
      y.rscale = fv_b16(pk, sp + "self_attn.relative_position_bias.norm.scale", relz);
      y.relproj = fv_b16(pk, sp + "self_attn.relative_position_bias.proj", (size_t)cfg.Dr * cfg.rel_extent);
      {
        const std::vector<float> pjv = pk.vec<float>(sp + "self_attn.relative_position_bias.proj", (size_t)cfg.Dr * cfg.rel_extent);
        const float* pj = pjv.data();
        y.projT = c.alloc((size_t)cfg.Dr * cfg.rel_extent * 4);
        float* t = y.projT.ptr<float>();
        for (int j = 0; j < cfg.Dr; j++)
          for (int d = 0; d < cfg.rel_extent; d++) t[(size_t)d * cfg.Dr + j] = pj[(size_t)j * cfg.rel_extent + d];
      }
      y.aconv = fv_f32(pk, sp + "post_attention_convolution.conv1d.weight", Dz * cfg.conv * 4);
      y.mconv = fv_f32(pk, sp + "post_mlp_convolution.conv1d.weight", Dz * cfg.conv * 4);
      y.router = fv_b16(pk, sp + "mlp.gate.weight", (size_t)E * Dz);
      y.rbias = c.alloc((size_t)E * 4);
      memcpy(y.rbias.ptr<void>(), all_rbias + (size_t)l * E, (size_t)E * 4);

      // Native FV51MAC1 sub-2-bit MoE experts (~3.49 GB total across all 24 layers; zero dequantization blowup)
      // Pack checked every expert's bit widths (4..8) and that its payload lies inside gu_pay / dn_pay.
      BufRef meta_buf = fv_f32(pk, Lx + ".moe.meta", (size_t)E * 16);
      y.fv_gu.on = true;
      y.fv_gu.pay = fv_f32(pk, Lx + ".moe.gu_pay", 0);
      y.fv_gu.al = fv_f32(pk, Lx + ".moe.gu_al", (size_t)E * 2 * I * 2);
      y.fv_gu.meta = meta_buf;
      y.fv_gu.Q = fv_f32(pk, Lx + ".Q.gu", 81 * 4);
      y.fv_gu.sg = fv_f32(pk, Lx + ".sg.gu", Dz * 4);

      y.fv_dn.on = true;
      y.fv_dn.pay = fv_f32(pk, Lx + ".moe.dn_pay", 0);
      y.fv_dn.al = fv_f32(pk, Lx + ".moe.dn_al", (size_t)E * Dz * 2);
      y.fv_dn.meta = meta_buf;
      y.fv_dn.Q = fv_f32(pk, Lx + ".Q.dn", 81 * 4);
      y.fv_dn.sg = fv_f32(pk, Lx + ".sg.dn", (size_t)I * 4);

      if (y.loop) {
        y.gq = fv_gate(pk, sp + "q_message_gate");
        y.gk = fv_gate(pk, sp + "k_message_gate");
        y.gv = fv_gate(pk, sp + "v_message_gate");
        y.gm = fv_gate(pk, sp + "mlp_message_gate");
      }
    }
  }
  Layer::Q8 quant8(const BufRef& W, int N, int K) {
    Layer::Q8 o{c.alloc((size_t)N * K), c.alloc((size_t)N * (K / 64) * 2)};
    const uint16_t* w = W.ptr<uint16_t>();
    int8_t* q = o.q.ptr<int8_t>();
    __fp16* sc = o.s.ptr<__fp16>();
    const int G = K / 64;
    dispatch_apply((size_t)N, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t n) {
      for (int gi = 0; gi < G; gi++) {
        float v[64], mx = 0;
        for (int j = 0; j < 64; j++) {
          const uint32_t b = (uint32_t)w[n * K + gi * 64 + j] << 16;
          memcpy(&v[j], &b, 4);
          mx = std::max(mx, std::fabs(v[j]));
        }
        const __fp16 sh = (__fp16)(mx / 127.f);
        const float s = (float)sh;
        sc[n * G + gi] = sh;
        for (int j = 0; j < 64; j++)
          q[n * K + gi * 64 + j] = (int8_t)(s > 0 ? std::max(-127.f, std::min(127.f, std::rint(v[j] / s))) : 0.f);
      }
    });
    return o;
  }
  // Decode a single unembed row from packed fv_head (for DFlash2's 16,450-row draft head).
  void fv_decode_unembed_row(int tok, uint16_t* dst) const {
    const int D = cfg.D;
    const uint32_t srow = fv_head.h_inv_perm[tok];
    const int n4 = fv_head.n4, n3 = fv_head.n3, nt = fv_head.nt;
    if ((int)srow >= n4 + n3 + nt) {
      const uint16_t* t0 = fv_head.t0_w.ptr<uint16_t>() + (size_t)(srow - (n4 + n3 + nt)) * D;
      for (int i = 0; i < D; i++) dst[i] = fv51::f32_to_bf16(fv51::f16_to_f32(t0[i]));
      return;
    }
    float tmp[2304], unrot[2304];
    if ((int)srow < n4) {
      size_t blk = srow / 32, lane = srow % 32;
      const uint8_t* pb = fv_head.t1_pay.ptr<uint8_t>() + blk * 72 * 32 * 16;
      const uint16_t* sb = fv_head.t1_sc.ptr<uint16_t>() + blk * 18 * 32;
      for (int ks = 0; ks < 72; ks++) {
        float sc = fv51::f16_to_f32(sb[(ks / 4) * 32 + lane]);
        const uint8_t* p = pb + ((size_t)ks * 32 + lane) * 16;
        for (int i = 0; i < 16; i++) {
          tmp[ks * 32 + 2 * i + 0] = fv51::kNF4[p[i] & 0xFu] * sc;
          tmp[ks * 32 + 2 * i + 1] = fv51::kNF4[(p[i] >> 4) & 0xFu] * sc;
        }
      }
    } else if ((int)srow < n4 + n3) {
      size_t r = srow - n4, blk = r / 32, lane = r % 32;
      const uint8_t* pb = fv_head.t2_pay.ptr<uint8_t>() + blk * 18 * 1536;
      const uint16_t* sb = fv_head.t2_sc.ptr<uint16_t>() + blk * 18 * 32;
      for (int g = 0; g < 18; g++) {
        float sc = fv51::f16_to_f32(sb[g * 32 + lane]);
        const uint8_t* pg = pb + g * 1536;
        const uint8_t* lo_a = pg + lane * 16, *lo_b = pg + 512 + lane * 16, *hi = pg + 1024 + lane * 16;
        for (int i = 0; i < 16; i++) {
          for (int k = 0; k < 4; k++) {
            int idx = i * 4 + k;
            tmp[g * 128 + idx] = fv51::kNF3[((lo_a[i] >> (2 * k)) & 3u) | (((hi[idx >> 3] >> (idx & 7)) & 1) << 2)] * sc;
            int idx2 = 64 + idx;
            tmp[g * 128 + idx2] = fv51::kNF3[((lo_b[i] >> (2 * k)) & 3u) | (((hi[idx2 >> 3] >> (idx2 & 7)) & 1) << 2)] * sc;
          }
        }
      }
    } else {
      size_t r = srow - (n4 + n3), blk = r / 32, lane = r % 32;
      const uint8_t* pb = fv_head.t3_pay.ptr<uint8_t>() + blk * 4 * 9 * 512;
      float al = fv51::f16_to_f32(fv_head.t3_al.ptr<uint16_t>()[r]);
      // Convert cb_vocab half4 on the fly for just this 1 row
      const __fp16* cbv = fv_head.cb_vocab.ptr<__fp16>();
      for (int st = 0; st < 4; st++) {
        const uint8_t* sbuf = pb + st * 9 * 512;
        uint32_t prev;
        memcpy(&prev, sbuf + 8 * 512 + lane * 16 + 12, 4);
        for (int step = 0; step < 9; step++) {
          uint32_t w[4];
          memcpy(w, sbuf + step * 512 + lane * 16, 16);
          uint32_t idxs[16] = {
              (prev << 8) | (w[0] >> 24), w[0] >> 16, w[0] >> 8, w[0],
              (w[0] << 8) | (w[1] >> 24), w[1] >> 16, w[1] >> 8, w[1],
              (w[1] << 8) | (w[2] >> 24), w[2] >> 16, w[2] >> 8, w[2],
              (w[2] << 8) | (w[3] >> 24), w[3] >> 16, w[3] >> 8, w[3],
          };
          prev = w[3];
          for (int k = 0; k < 16; k++) {
            const __fp16* cv = cbv + (idxs[k] & 0xFFFFu) * 4;
            float* td = tmp + st * 576 + (step * 16 + k) * 4;
            td[0] = (float)cv[0] * al; td[1] = (float)cv[1] * al; td[2] = (float)cv[2] * al; td[3] = (float)cv[3] * al;
          }
        }
      }
    }
    fv51::unrot_row(tmp, unrot, 9, 256, fv_head.Q.ptr<float>(), fv_head.sg.ptr<float>());
    for (int i = 0; i < D; i++) dst[i] = fv51::f32_to_bf16(unrot[i]);
  }
  void load_w8() {
    if (!w8) return;
    if (fv_head.on) return;  // native FV51MAC1 weights are already 3-5 bit packed
    const int D = cfg.D, qcols = cfg.H * cfg.Dh;
    if (w8 & 1)
      for (auto& y : L) {
        y.Wq8 = quant8(y.Wq, y.nq, D);
        y.Wk8 = quant8(y.Wk, y.nk, D);
        y.Wv8 = quant8(y.Wv, y.nk, D);
        y.Wo8 = quant8(y.Wo, D, qcols);
      }
    if (w8 & 2) unembed8 = quant8(unembed, cfg.Vu, D);
    fprintf(stderr, "inkling: INK_W8=%d (8-bit%s%s; an approximation: 2 is in `fast`, 3 a named opt-in)\n", w8,
            w8 & 1 ? " attention projections" : "", w8 & 2 ? " head" : "");
  }
  size_t kv_bytes_per_token_global() const { return (size_t)2 * 8 * cfg.Hkv * cfg.Dh * 2; }
  void alloc_caches() {
    const int A = cfg.napps();
    kc.resize(A);
    vc.resize(A);
    for (int l = 0; l < cfg.L; l++)
      for (int p = 1; p <= cfg.passes; p++) {
        if (p > 1 && !L[l].loop) continue;
        const int ap = cfg.app(l, p);
        const size_t cap = L[l].global ? max_ctx : ring_cap;
        const size_t bytes = (size_t)n_slots * cap * cfg.Hkv * cfg.Dh * 2;
        kc[ap] = c.scratch(bytes);
        vc[ap] = c.scratch(bytes);
      }
    const size_t kvC = (size_t)cfg.Hkv * cfg.Dh;
    st_k = c.scratch((size_t)n_slots * A * 3 * kvC * 4);
    st_v = c.scratch((size_t)n_slots * A * 3 * kvC * 4);
    st_a = c.scratch((size_t)n_slots * A * 3 * cfg.D * 4);
    st_m = c.scratch((size_t)n_slots * A * 3 * cfg.D * 4);
  }
  int cap_of(int l) const { return L[l].global ? max_ctx : ring_cap; }
  void zero_slot(int s) {
    const int A = cfg.napps();
    const size_t kvC = (size_t)cfg.Hkv * cfg.Dh;
    memset(st_k.ptr<char>() + (size_t)s * A * 3 * kvC * 4, 0, (size_t)A * 3 * kvC * 4);
    memset(st_v.ptr<char>() + (size_t)s * A * 3 * kvC * 4, 0, (size_t)A * 3 * kvC * 4);
    memset(st_a.ptr<char>() + (size_t)s * A * 3 * cfg.D * 4, 0, (size_t)A * 3 * cfg.D * 4);
    memset(st_m.ptr<char>() + (size_t)s * A * 3 * cfg.D * 4, 0, (size_t)A * 3 * cfg.D * 4);
  }
  // Prefix-cache snapshots: a slot's conv states (the only per-sequence state that is not position-indexed; the K/V
  // rows are, and a resume at length n reads only positions < n). Host copies of the shared buffers, taken between
  // steps.
  size_t slot_state_bytes() const { return (size_t)cfg.napps() * 3 * (2 * cfg.Hkv * cfg.Dh + 2 * cfg.D) * 4; }
  void save_slot_state(int s, std::vector<char>& out) const {
    const int A = cfg.napps();
    const size_t kv = (size_t)A * 3 * cfg.Hkv * cfg.Dh * 4, dd = (size_t)A * 3 * cfg.D * 4;
    out.resize(2 * kv + 2 * dd);
    memcpy(out.data(), st_k.ptr<char>() + (size_t)s * kv, kv);
    memcpy(out.data() + kv, st_v.ptr<char>() + (size_t)s * kv, kv);
    memcpy(out.data() + 2 * kv, st_a.ptr<char>() + (size_t)s * dd, dd);
    memcpy(out.data() + 2 * kv + dd, st_m.ptr<char>() + (size_t)s * dd, dd);
  }
  void load_slot_state(int s, const std::vector<char>& in) {
    const int A = cfg.napps();
    const size_t kv = (size_t)A * 3 * cfg.Hkv * cfg.Dh * 4, dd = (size_t)A * 3 * cfg.D * 4;
    memcpy(st_k.ptr<char>() + (size_t)s * kv, in.data(), kv);
    memcpy(st_v.ptr<char>() + (size_t)s * kv, in.data() + kv, kv);
    memcpy(st_a.ptr<char>() + (size_t)s * dd, in.data() + 2 * kv, dd);
    memcpy(st_m.ptr<char>() + (size_t)s * dd, in.data() + 2 * kv + dd, dd);
  }
  void alloc_scratch() {
    const size_t T = max_tokens, D = cfg.D, R = T * cfg.K;
    auto f = [&](size_t n) { return c.scratch(n * 4); };
    auto b = [&](size_t n) { return c.scratch(n * 2); };
    auto i = [&](size_t n) { return c.scratch(n * 4); };
    rseq = i(T); rpos = i(T); rloc = i(T); toks = i(T); tblocks = i(2 * T); srows = i(T);
    srow0 = i(max_seqs); sn = i(max_seqs); sslot = i(max_seqs);
    lhs = i(R); iota = i(R);
    for (size_t r = 0; r < R; r++) { lhs.ptr<int>()[r] = (int)(r / cfg.K); iota.ptr<int>()[r] = (int)r; }
    blocks = f(4 * T * D); h0 = f(T * D); h1 = f(T * D); pre_h = f(T * D); prev_blk = f(T * D); prev_h = f(T * D);
    aout = f(3 * T * D); msg = f(4 * T * D); gated = f(3 * T * D); mlp_in = f(T * D); resid = f(T * D); ymoe = f(T * D);
    xq = b(T * D); xk = b(T * D); xv = b(T * D); xm = b(T * D); xmf = f(T * D);
    Gq = b(T * L[0].nq); Gk = b(T * (cfg.Hkv * cfg.Dh + 32)); Gv = b(T * (cfg.Hkv * cfg.Dh + 32));
    qf = f((T + 16) * cfg.H * cfg.Dh);  // + 16 rows: ink_attn_tile reads whole 8-row tiles
    rs = f(T * cfg.H * cfg.Dr); ob = b(T * cfg.H * cfg.Dh); op = b(T * D);
    grp = i(1 + 10 * (T + cfg.E)); idx = i(R); wt = f(R); xs = b(R * D); gu = b(R * 2 * cfg.I); hh = b(R * cfg.I); ye = b(R * D);
    if (fv_cb_exp.buf) {
      fv_xrot = b(T * D); fv_xrot_k = b(T * D); fv_xrot_v = b(T * D);
      fv_orot = b(T * cfg.H * cfg.Dh); fv_hrot = b(R * cfg.I);
      fv_eora_tmp = f(T * 32);
      fv_tiles = c.scratch((R / 16 + cfg.E + 2) * 16); fv_ntiles = c.scratch(16);
    }
    offs = i(cfg.E + 1); offs2 = i(cfg.E + 1); perm = i(R); inv = i(R);
    if (ogq_level() > 0)  // MOE_OGQ: per part, the tile lists (w13, w2), their counts and the sorted row -> token row map
      for (int p = 0; p < 2; p++) og_t[p][0] = c.scratch(ogq_list_bytes((int)R, cfg.E)), og_t[p][1] = c.scratch(ogq_list_bytes((int)R, cfg.E)),
                                  og_c[p] = c.scratch(16), og_r[p] = i(R);
    if (tu) tu_t = c.scratch((R / 32 + cfg.E + 2) * 16), tu_c = c.scratch(16), tu_r = i(R);
    fin_b = b(T * D);
    for (int k = 0; k < 3; k++) { gcat[k] = f(T * 2 * D); dd3[k] = f(T * cfg.rank); }
    rlog = f(T * cfg.E);
    qp = b((T / 16 + max_seqs + 1) * (size_t)cfg.Hkv * 48 * cfg.Dh * 2);  // ink_q_pack: hi and lo
    max_split = (std::max(max_ctx, cfg.window) + kChunk - 1) / kChunk;
    apart = f(T * cfg.H * (size_t)max_split * (cfg.Dh + 2));
    logits = f((size_t)std::max(max_out, 1) * cfg.Vu);
    picks = i((size_t)std::max(max_out, 1) * 2);
    stape = i(max_seqs);
    for (int s = 0; s < max_seqs; s++) stape.ptr<int>()[s] = -1;
    ckeep = i(3 * max_seqs);
    img_rows = i(T); img_emb = b(T * D);  // image rows (set_images): the step's rows that take an embeds row
  }

  // ---- drafted decoding (src/models/inkling/dspark.h). Taps: the partial block sum entering the target layer visits
  // tap_visit[0..2] and the final norm output, bf16 [T][4][D] per step (taps_on). Conv-state tape: a verify block's
  // conv inputs go to `tape` (rows [stape[s], + n)) instead of the state, and commit() applies the accepted rows at the
  // start of the next command buffer (encode_commit). K/V rows of rejected positions stay in the caches: they are
  // position-indexed and rewritten before any row attends to them.
  bool taps_on = false;
  BufRef taps;
  int tap_visit[3] = {5, 23, 41};
  BufRef tape, stape, ckeep;
  int tape_rows = 0;
  std::vector<int> h_stape, h_ckeep;  // per step: tape row of each sequence (-1: in place); pending commits {slot, row, keep}
  std::function<void(Enc&)> after_encode;  // the drafter's context update (dspark.h)
  int visit(int l, int p) const {
    if (l < cfg.core_start) return l;
    if (l < cfg.core_end) return cfg.core_start + (p - 1) * cfg.nloop() + (l - cfg.core_start);
    return l + (cfg.passes - 1) * cfg.nloop();
  }
  // ---- image rows (inkling-vision, from lane mm-ink 28 Nov): prompt rows whose id is >= V (frontend/vision.py
  // image_keys, from the padded vocabulary) take a bf16 embeds row INSTEAD of embed + embed_norm, as transformers'
  // Inkling2LoopModel scatters the image features over the normalised embeddings. set_step gives those rows id 0 in
  // `toks` (only the embedding reads ids), so no kernel indexes a table with them; set_images (after set_step) names
  // the rows and their embeds, and encode() copies them over the embedding rows. A step without image rows dispatches
  // exactly what it did before.
  BufRef img_rows, img_emb;
  int n_img = 0;
  void set_images(const std::vector<std::pair<int, const uint16_t*>>& rows) {
    if ((int)rows.size() > T) { fprintf(stderr, "inkling: %zu image rows > %d step rows\n", rows.size(), T); abort(); }
    n_img = (int)rows.size();
    for (int i = 0; i < n_img; i++) {
      if (rows[i].first < 0 || rows[i].first >= T) { fprintf(stderr, "inkling: image row %d outside the step\n", rows[i].first); abort(); }
      img_rows.ptr<int>()[i] = rows[i].first;
      memcpy(img_emb.ptr<uint16_t>() + (size_t)i * cfg.D, rows[i].second, (size_t)cfg.D * 2);
    }
  }
  void enable_taps() {
    if (taps.buf) return;
    taps = c.scratch((size_t)max_tokens * 4 * cfg.D * 2);
    const json::Value& root = cfg_root;
    if (root.has("mtp_config") && root["mtp_config"].has("target_layer_ids")) {
      auto& t = root["mtp_config"]["target_layer_ids"].a;
      if (t.size() != 4 || (int)t[3].n != cfg.napps()) { fprintf(stderr, "inkling: unexpected DSpark target_layer_ids\n"); exit(1); }
      for (int i = 0; i < 3; i++) tap_visit[i] = (int)t[i].n;
    }
    taps_on = true;
  }
  void enable_tape(int rows) {
    tape_rows = rows;
    tape = c.scratch((size_t)cfg.napps() * 4 * rows * cfg.D * 4);
  }
  void commit(int slot, int row, int keep) { h_ckeep.insert(h_ckeep.end(), {slot, row, keep}); }
  void set_commit_keep(int slot, int keep) {  // a finished request keeps fewer of its verify rows (ink_server)
    for (size_t i = 0; i < h_ckeep.size(); i += 3)
      if (h_ckeep[i] == slot) h_ckeep[i + 2] = keep;
  }
  void drop_commits(int slot) {  // before a slot's state is replaced (zero_slot, a snapshot restore)
    std::vector<int> k;
    for (size_t i = 0; i < h_ckeep.size(); i += 3)
      if (h_ckeep[i] != slot) k.insert(k.end(), h_ckeep.begin() + i, h_ckeep.begin() + i + 3);
    h_ckeep.swap(k);
  }
  void encode_commit(Enc& e) {
    if (h_ckeep.empty()) return;
    const int n = (int)h_ckeep.size() / 3;
    memcpy(ckeep.ptr<int>(), h_ckeep.data(), h_ckeep.size() * 4);
    InkState a{0, cfg.Hkv * cfg.Dh, cfg.D, 0, cfg.napps(), 0, tape_rows, cfg.D};
    e.k("ink_conv_commit").buf(0, st_k).buf(1, st_v).buf(2, st_a).buf(3, st_m).buf(4, tape).buf(5, ckeep).args(6, a);
    e.threads(MTLSizeMake(cfg.D, n, cfg.napps() * 4), MTLSizeMake(256, 1, 1));
    h_ckeep.clear();
  }
  void tap(Enc& e, const BufRef& X, int j, bool b16) {
    const int D = cfg.D;
    const int ja[2] = {D, j};
    e.k(b16 ? "ink_tap_b16" : "ink_tap_f32").buf(0, X).buf(1, taps).args(2, ja);
    e.threads(MTLSizeMake(D, T, 1), MTLSizeMake(256, 1, 1));
  }

  // ---- dispatch helpers
  // C [M][N] = A [M][K] x W^T, bf16 weights; out bf16 (or f32 for f32out). M <= 8: ink_mv16 (fixed-order f32 sums,
  // every row computed alike); else MLX's NAX bf16 GEMM.
  void lin(Enc& e, const BufRef& A, const BufRef& W, const BufRef& C, int M, int N, int K, bool f32out = false) {
    if (M <= 8 || f32out) lin_row(e, A, W, C, M, N, K, f32out);
    else lin_gemm(e, A, W, C, M, N, K);
  }
  // the fixed-order row kernel (ink_mv16) for any M: a row's bits never depend on M
  void lin_row(Enc& e, const BufRef& A, const BufRef& W, const BufRef& C, int M, int N, int K, bool f32out = false) {
    {
      InkMv p{M, N, K, K, N};
      // INK_MVK = outputs per simdgroup of the compile-time-K variant (1, 2, 4; default 0 = the runtime-K kernel: no gain on the M6)
      static const int nps = knob::i(KN::INK_MVK, 0);
      if (nps && (K == 2304 || (K == 3072 && !f32out))) {
        char name[48];
        snprintf(name, sizeof name, "ink_mv16k_%d_m%d_n%d", K, f32out ? 2 : 0, nps);
        e.k(name).buf(0, A).buf(1, W).buf(2, C).args(3, p);
        e.groups(MTLSizeMake((M + 3) / 4, (N + 8 * nps - 1) / (8 * nps), 1), MTLSizeMake(256, 1, 1));
        return;
      }
      // 4 rows per threadgroup up to M 4, else 8 (one weight read per 8 rows; the same bits per row)
      // R = 16 above 8 rows (P2, 28 Nov): a 9-16-row verify step read the weights twice at R = 8 (M5 Pro 8 decoders:
      // 86.8 ms at 8 rows, 105.7 at 10), which priced every draft past the 8th row out. Same per-row bits (see the kernel).
      const int R = M <= 4 ? 4 : M <= 8 || !r16 ? 8 : 16;
      e.k(R == 4 ? (f32out ? "ink_mv16_m2" : "ink_mv16_m0") : R == 8 ? (f32out ? "ink_mv16_r8_m2" : "ink_mv16_r8_m0")
                 : (f32out ? "ink_mv16_r16_m2" : "ink_mv16_r16_m0"))
          .buf(0, A).buf(1, W).buf(2, C).args(3, p);
      e.groups(MTLSizeMake((M + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
    }
  }
  void lin_gemm(Enc& e, const BufRef& A, const BufRef& W, const BufRef& C, int M, int N, int K) {
    const bool big = M >= 512;
    const int BM = big ? 128 : 64, BN = 128, BK = big ? 512 : 256;
    MlxGemmParams gp{M, N, K, K, K, N, (N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, K / BK, 0};
    e.k(g.pso_fc(big ? "mlx_gemm_bf16_nt_bm128_bn128_bk512" : "mlx_gemm_bf16_nt_bm64_bn128_bk256",
                 {{10, false}, {100, false}, {110, false}, {200, M % BM == 0}, {201, N % BN == 0}, {202, K % BK == 0}}))
        .buf(0, A).buf(1, W).buf(3, C).args(4, gp);
    e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(big ? 512 : 256, 1, 1));
  }
  // Row classes (23 Nov, IDEAS #76 / #89). A step's rows are row-class rows (sequences with <= 8 rows in the step: decode
  // rows, verify blocks, the last few tokens of a prompt) or chunk rows (sequences with more: prefill). When the
  // row-class sequences come first (Td = their rows, set_step), the linears and the experts run once per class: chunk
  // rows on the NAX GEMM / sorted gathered qmm as a step of only those rows would, and row-class rows on the
  // fixed-order row kernels while Td <= rowk (INK_ROWK, default 8; 0 = no limit), else on the NAX kernels as a step of
  // Td rows. So a decode row sharing a step with another request's prefill chunk computes what it computes alone, and
  // a chunk computes what it computes without the decode rows (before: one route for the whole step by its total rows,
  // so a co-batched decode row took the GEMM / sorted-MoE paths and served replies depended on arrival timing).
  // Homogeneous steps are routed as before (same bits). Td = -1: a row-class sequence after a chunk (or INK_CLASS=0):
  // the old whole-step route. (Attention is routed per sequence already: >= 16 rows tiled, else split-K.)
  int Td = 0;
  // Measured by GPU size (23 Nov, ink_test bench, 8k / 4k contexts): on the M5 Pro (20 cores) the NAX kernels win from 6
  // rows (ms a step, row kernels vs NAX: 6 rows 78.0 / 75.2, 7 rows 85.0 / 79.5, 8 rows 92.0 / 82.5; level at 5, and
  // 4 rows lose 57 / 66); on the M6 (12 cores) they lose at 5-6 rows (88 / 97, 98 / 104) and are level at 7-8.
  // The default stays 8 on every chip: a lower threshold makes a reply depend on the number of decoders from fewer
  // of them (replies equal their alone runs up to INK_ROWK decoders). INK_ROWK=5 is the faster setting on the M5 Pro.
  int rowk = knob::i(KN::INK_ROWK, 8);  // not const: ink_test bench sweeps it
  // INK_MV_R16 (default 1): 16 rows per threadgroup in the bf16 / 8-bit row kernels above 8 rows (same bits; 0 = 8)
  const bool r16 = knob::on(KN::INK_MV_R16, true);
  bool dec_nax = knob::on(KN::INK_DEC_NAX, false);
  // A drafted step (tape_on: verify rows present) of at most rowk row-class SEQUENCES stays on the row kernels whatever
  // its row count (P2, 28 Nov): plain steps of that many decoders are on them, so a verify row computes what the
  // one-row decode computes (drafted == plain) at any verify-row budget; plain steps route by rows as before.
  bool row_family() const {
    return Td >= 0 ? (rowk == 0 || Td <= rowk || (tape_on && Sd <= rowk && verify_rowk)) : T <= 8;
  }
  int Sd = 0;  // row-class sequences of the step (set_step)
  const bool verify_rowk = knob::on(KN::INK_VERIFY_ROWK, true);
  void linc(Enc& e, const BufRef& A, const BufRef& W, const Layer::Q8& W8, const BufRef& C, int N, int K) {
    const bool q8 = (w8 & 1) != 0;
    if (Td < 0) {
      if (q8 && T <= 8) lin8(e, A, W8, C, T, N, K);
      else lin(e, A, W, C, T, N, K);
      return;
    }
    if (Td) {
      if (!row_family()) lin_gemm(e, A, W, C, Td, N, K);
      else if (q8) lin8(e, A, W8, C, Td, N, K);
      else lin_row(e, A, W, C, Td, N, K);
    }
    if (T > Td) lin_gemm(e, A.at((size_t)Td * K * 2), W, C.at((size_t)Td * N * 2), T - Td, N, K);
  }
  // INK_HEAD_NAX (default 1 since 23 Nov; 0 = the fixed-order ink_mv16 head at every row count): the head of
  // row-class rows past the row-kernel threshold on the tensor units (kernels/model/inkling_head.metal: MLX's NAX bf16
  // GEMM with an f32 destination), as the NAX linears are for those rows. Same bf16 operands and f32 sums in another
  // order: ink_test headcmp on the real checkpoint (M5 Pro, 12 rows x 64 greedy steps) gives max |dlogit| 2.7e-5,
  // max KL 1.8e-11 nats, 0 pick flips of 768. M5 Pro 8k: 16 rows 118 -> 106 ms a step, 32 rows 170 -> 150.
  bool head_nax = knob::on(KN::INK_HEAD_NAX, true);
  void head_gemm(Enc& e, const BufRef& A, const BufRef& W, const BufRef& C, int M, int N, int K) {
    const int BM = 64, BN = 128, BK = 256;
    MlxGemmParams gp{M, N, K, K, K, N, (N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, K / BK, 0};
    e.k(g.pso_fc("ink_head_nax_bm64_bn128_bk256", {{200, M % BM == 0}, {201, N % BN == 0}, {202, K % BK == 0}}))
        .buf(0, A).buf(1, W).buf(3, C).args(4, gp);
    e.groups(MTLSizeMake(gp.tiles_n, gp.tiles_m, 1), MTLSizeMake(256, 1, 1));
  }
  // lin with an 8-bit copy (ink_mv8): M <= 8 rows (or the head), 4 or 8 rows per threadgroup, every row alike.
  void lin8(Enc& e, const BufRef& A, const Layer::Q8& W, const BufRef& C, int M, int N, int K, bool f32out = false) {
    InkMv p{M, N, K, K, N};
    const int R = M <= 4 ? 4 : M <= 8 || !r16 ? 8 : 16;
    e.k(R == 4 ? (f32out ? "ink_mv8_m2" : "ink_mv8_m0") : R == 8 ? (f32out ? "ink_mv8_r8_m2" : "ink_mv8_r8_m0")
               : (f32out ? "ink_mv8_r16_m2" : "ink_mv8_r16_m0"))
        .buf(0, A).buf(1, W.q).buf(2, C).args(3, p).buf(4, W.s);
    e.groups(MTLSizeMake((M + R - 1) / R, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
  }
  void attnres(Enc& e, const BufRef& B, int nb, const BufRef& P, const BufRef& Qw, int Q, const BufRef& O, int T) {
    InkRow a{T, cfg.D, cfg.eps, nb, Q, max_tokens * cfg.D, max_tokens * cfg.D};
    e.k("ink_attnres").buf(0, B).buf(1, P).buf(2, Qw).buf(3, O).args(4, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void rmsnorm(Enc& e, const BufRef& X, const BufRef& w, const BufRef& Yb, int T, const BufRef* Yf = nullptr) {
    InkRow a{T, cfg.D, cfg.eps, 0, Yf ? 1 : 0, 0, 0};
    e.k("ink_rmsnorm").buf(0, X).buf(1, w).buf(2, Yb).buf(3, Yf ? *Yf : Yb).args(4, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  // f32 GEMV: C [M][N] = A [M][K] (f32) x W^T (bf16), f32 out.
  void mvf(Enc& e, const BufRef& A, const BufRef& W, const BufRef& C, int M, int N, int K) {
    InkMv p{M, N, K, K, N};
    e.k("ink_mvf").buf(0, A).buf(1, W).buf(2, C).args(3, p);
    e.groups(MTLSizeMake((M + 3) / 4, (N + 7) / 8, 1), MTLSizeMake(256, 1, 1));
  }
  // Loop gate, three dependent stages (cat: rms(h), rms(m); down: f32 GEMV to rank; mix). k = scratch index.
  void gate_cat(Enc& e, const BufRef& Hs, const BufRef& M, int k, int T) {
    InkGate a{T, cfg.D, cfg.rank, cfg.eps};
    e.k("ink_gate_cat").buf(0, Hs).buf(1, M).buf(2, gcat[k]).args(3, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void gate_down(Enc& e, const Gate& G, int k, int T) { mvf(e, gcat[k], G.down, dd3[k], T, cfg.rank, 2 * cfg.D); }
  void gate_mix3(Enc& e, const Gate& G, const BufRef& Hs, const BufRef& M, const BufRef& O, int k, int T) {
    InkGate a{T, cfg.D, cfg.rank, cfg.eps};
    // rows per threadgroup by step size (every form gives the same bits): INK_GMIX=0 keeps the 16-row form always
    static const bool small = knob::on(KN::INK_GMIX, true);
    const int rt = !small || T > 8 ? 16 : T == 1 ? 1 : T <= 4 ? 4 : 8, tw = rt == 16 ? 256 : 64;
    e.k(rt == 16 ? "ink_gate_mix16" : rt == 1 ? "ink_gate_mix_r1" : rt == 4 ? "ink_gate_mix_r4" : "ink_gate_mix_r8")
        .buf(0, Hs).buf(1, M).buf(2, dd3[k]).buf(3, G.forget).buf(4, G.gain).buf(5, O).args(6, a);
    e.groups(MTLSizeMake((cfg.D + tw - 1) / tw, (T + rt - 1) / rt, 1), MTLSizeMake(tw, 1, 1));
  }
  void gate_mix(Enc& e, const Gate& G, const BufRef& Hs, const BufRef& M, const BufRef& O, int T) {
    gate_cat(e, Hs, M, 0, T);
    gate_down(e, G, 0, T);
    gate_mix3(e, G, Hs, M, O, 0, T);
  }
  // Dependency levels (IDEAS #26): the dispatches inside lvl() are independent and run without barriers between
  // them (concurrent encoder, INK_LEVELS=1, the default); everywhere else a barrier follows every dispatch, so the
  // order is the serial one. Same kernels, same bits. Conv-state updates are deferred into the next level that does
  // not touch their buffers (pend).
  std::vector<std::function<void(Enc&)>> pend;
  template <class F> void lvl(Enc& e, F f) {
    e.phases_begin();
    f();
    for (auto& p : pend) p(e);
    pend.clear();
    e.phases_end();
  }
  void flush(Enc& e) { for (auto& p : pend) p(e); pend.clear(); }

  // A post conv not yet run: the post-MLP conv of the previous layer, folded into the next layer's first row kernel
  // (INK_FUSE=1, default) or run alone by settle().
  struct PostConv { bool on = false, f32 = false, add = false; BufRef X, ST, w, base, out; int app = 0; };
  PostConv pc_pend;
  static bool fuse_on() { static const bool f = knob::on(KN::INK_FUSE, true); return f; }
  void settle(Enc& e) {
    if (pc_pend.on) {
      PostConv pc = pc_pend;
      pc_pend.on = false;
      post_conv(e, pc.X, pc.f32, pc.ST, pc.w, pc.add ? &pc.base : nullptr, pc.out, pc.app, T);
    }
    flush(e);
  }
  // ink_rowfuse: [pc -> P] [P -> blocks + copy_off] attnres(blocks, nb, P, Qw, Q) [-> O] [norms -> Y[q] (+ Yf)].
  // The conv's state update goes to pend after the call (the caller's level must end first).
  void rowfuse(Enc& e, const PostConv* pc, const BufRef& P, long copy_off, int nb, const BufRef& Qw, int Q,
               const BufRef* O, const BufRef* gam, const BufRef* Y, const BufRef* Yf, int T) {
    const bool f32 = pc && pc->f32;
    InkFuse a{T, cfg.D, cfg.eps, nb, Q, max_tokens * cfg.D, max_tokens * cfg.D, pc ? 1 : 0, pc && pc->add ? 1 : 0,
              pc ? pc->app : 0, cfg.napps(), (float)std::sqrt((double)(cfg.conv + 1)), (int)copy_off, O ? 1 : 0,
              gam ? 1 : 0, Yf ? 1 : 0};
    e.k(f32 ? "ink_rowfuse_f32" : "ink_rowfuse_b16").buf(0, pc ? pc->X : P).buf(1, pc ? pc->ST : P).buf(2, pc ? pc->w : P)
        .buf(3, pc && pc->add ? pc->base : P).buf(4, P).buf(5, blocks).buf(6, Qw).buf(7, O ? *O : P).buf(8, rseq)
        .buf(9, rloc).buf(10, sslot).buf(11, gam ? gam[0] : Qw).buf(12, gam && Q > 1 ? gam[1] : Qw)
        .buf(13, gam && Q > 2 ? gam[2] : Qw).buf(14, Y ? Y[0] : P).buf(15, Y && Q > 1 ? Y[1] : P)
        .buf(16, Y && Q > 2 ? Y[2] : P).buf(17, Yf ? *Yf : P).args(18, a);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void pend_state(const PostConv& pc) {
    PostConv q = pc;
    pend.push_back([this, q](Enc& e2) { conv_state(e2, q.X, q.f32, q.ST, cfg.D, cfg.D, q.app); });
  }
  int kind_of(const BufRef& ST) const {
    return ST.buf == st_k.buf ? 0 : ST.buf == st_v.buf ? 1 : ST.buf == st_a.buf ? 2 : 3;
  }
  void copyf(Enc& e, const BufRef& X, const BufRef& Y, int n) {
    e.k("ink_copy").buf(0, X).buf(1, Y).args(2, n);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void conv_state(Enc& e, const BufRef& X, bool f32in, const BufRef& ST, int C, int ld, int app) {
    InkState a{S, C, ld, app, cfg.napps(), kind_of(ST), tape_on ? tape_rows : 0, cfg.D};
    e.k(f32in ? "ink_conv_state_f32" : "ink_conv_state_b16").buf(0, X).buf(1, ST).buf(2, srow0).buf(3, sn).buf(4, sslot).args(5, a)
        .buf(6, stape).buf(7, tape_on ? tape : ST);
    e.threads(MTLSizeMake(C, S, 1), MTLSizeMake(256, 1, 1));
  }
  // The conv itself; its state update (reads X, writes ST) is deferred to pend.
  void post_conv(Enc& e, const BufRef& X, bool f32in, const BufRef& ST, const BufRef& w, const BufRef* base,
                 const BufRef& O, int app, int T) {
    InkConv a{T, cfg.D, app, cfg.napps(), base ? 1 : 0, (float)std::sqrt((double)(cfg.conv + 1))};
    e.k(f32in ? "ink_post_conv_f32" : "ink_post_conv_b16").buf(0, X).buf(1, ST).buf(2, w).buf(3, base ? *base : O)
        .buf(4, O).buf(5, rseq).buf(6, rloc).buf(7, sslot).args(8, a);
    e.threads(MTLSizeMake(cfg.D, T, 1), MTLSizeMake(256, 1, 1));
    BufRef x = X, st = ST;
    pend.push_back([this, x, f32in, st, app](Enc& e2) { conv_state(e2, x, f32in, st, cfg.D, cfg.D, app); });
  }

  // Experts: x bf16 [T][D] -> ymoe f32 [T][D] (weighted sum of the top-k outputs).
  int gq_force = -1;  // tests: overrides INK_GQMV
  // tests (ink_test gqreal): every gather_mv also runs ink_gqmv (gq_check) into chk_out and copies MLX's output to
  // chk_ref, call after call (chk_n calls, chk_rows[i] x chk_N[i] bf16 each)
  int gq_check = 0, chk_n = 0;
  size_t chk_off = 0;
  BufRef chk_out, chk_ref;
  std::vector<int> chk_rows, chk_N;
  void gather_mv(Enc& e, const BufRef& x, int ldx, const Experts& W, const BufRef& lhs_, const BufRef& rhs, const BufRef& y, int B) {
    if (gq_check && gq_force == 0) {
      const int saved = gq_check;
      gq_check = 0;
      gq_force = saved;
      gather_mv(e, x, ldx, W, lhs_, rhs, chk_out.at(chk_off * 2), B);
      gq_force = 0;
      gather_mv(e, x, ldx, W, lhs_, rhs, y, B);
      gq_check = saved;
      e.k("ink_copy").buf(0, y).buf(1, chk_ref.at(chk_off * 2)).args(2, B * W.N / 2);  // bf16 pairs as floats
      e.threads(MTLSizeMake(B * W.N / 2, 1, 1), MTLSizeMake(256, 1, 1));
      chk_off += (size_t)B * W.N;
      chk_n++;
      chk_rows.push_back(B);
      chk_N.push_back(W.N);
      return;
    }
    char name[128];
    // INK_GQMV = RPS * 10 + NSG: ink_gqmv (kernels/model/inkling_gqmv.metal: MLX's arithmetic, compile-time K, loads
    // first; bit-equal to the MLX kernel below); 0 = MLX's fp_gather_qmv.
    static const int gq_env = knob::i(KN::INK_GQMV, 0);
    const int gq = gq_force >= 0 ? gq_force : gq_env;
    if (gq && (W.K == 2304 || W.K == 1152)) {
      const int rps = gq / 10, nsg = gq % 10;
      snprintf(name, sizeof name, "ink_gqmv_k%d_b%d_r%d_s%d", W.K, W.fp4 ? 4 : 8, rps, nsg);
      e.k(name).buf(0, W.w).buf(1, W.s).buf(2, W.gs).buf(3, x).buf(4, lhs_).buf(5, rhs).buf(6, y).args(7, W.N).args(8, ldx);
      e.groups(MTLSizeMake(1, W.N / (rps * nsg), B), MTLSizeMake(32, nsg, 1));
      return;
    }
    snprintf(name, sizeof name, "%s_gather_qmv_bfloat16_t_gs_%d_b_%d%s", W.fp4 ? "nvfp4" : "mxfp8", W.fp4 ? 16 : 32,
             W.fp4 ? 4 : 8, W.fp4 ? "_hgs" : "");
    const int K = W.K, N = W.N, one = 1, bits = W.fp4 ? 4 : 8, gsz = W.fp4 ? 16 : 32;
    const int xshape[3] = {B, 1, K}, wshape[3] = {cfg.E, N, K}, bshape[1] = {B};
    const int64_t xstr[1] = {ldx}, wstr[1] = {(int64_t)N * K * bits / 32}, sstr[1] = {(int64_t)N * K / gsz}, lstr[1] = {1}, rstr[1] = {1};
    e.k(name).buf(0, W.w).buf(1, W.s).buf(2, W.gs).buf(3, x).buf(4, lhs_).buf(5, rhs).buf(6, y)
        .args(7, K).args(8, N).args(9, one).args(10, xshape).args(11, xstr).args(12, one).args(13, wshape).args(14, wstr)
        .args(15, sstr).args(16, one).args(17, bshape).args(18, lstr).args(19, rstr);
    e.groups(MTLSizeMake(1, (N + 7) / 8, B), MTLSizeMake(32, 2, 1));
  }
  // grouped expert GEMV (kernels/model/inkling.metal ink_ggv): grp from ink_group; R pairs bound the distinct experts
  void ggv_mv(Enc& e, const BufRef& x, int ldx, int xdiv, const Experts& W, const BufRef& y, int R, int cfgv, const BufRef& idx) {
    static const int cv = knob::i(KN::INK_GGV_CV, 16);  // values per lane chunk: 16 or 8
    const int direct = R == cfg.K, T = R / cfg.K;
    // INK_GGV1: the config of a one-row step (direct), default 41 (IT = 1: M6 B=1 nvfp4 -10% GPU time vs 42)
    static const int cfg1 = knob::i(KN::INK_GGV1, 41);
    if (direct) cfgv = cfg1;
    const int nsg = cfgv / 10, it = cfgv % 10, lpr = W.K / cv / 9;
    const int rtg = (32 / lpr) * nsg * it;
    char name[64];
    // PM = the most pairs one expert can have = the step's rows (a row's experts are distinct), rounded up to 1/2/4/8:
    // the same expression, fewer live registers (acc[PM][IT], the pair pointers). M6 B=1: the register pressure of
    // PM = 8 was the whole gap to MLX's kernel. INK_GGV_PM=0 forces PM = 8.
    static const bool pmon = knob::on(KN::INK_GGV_PM, true);
    const int pm = !pmon ? 8 : T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    char sfx[8] = "";
    if (pm < 8) snprintf(sfx, sizeof sfx, "_p%d", pm);
    snprintf(name, sizeof name, "ink_ggv_k%d_b%d_s%d_i%d_c%d%s", W.K, W.fp4 ? 4 : 8, nsg, it, cv, sfx);
    e.k(name).buf(0, W.w).buf(1, W.s).buf(2, W.gs).buf(3, x).buf(4, direct ? idx : grp).buf(5, y).args(6, W.N).args(7, ldx)
        .args(8, xdiv).args(9, direct);
    // groups: one per distinct expert, plus one more per 8 further pairs of an expert (ink_group; steps of > 8 rows)
    e.groups(MTLSizeMake(W.N / rtg, R <= 8 * cfg.K ? std::min(R, cfg.E) : std::min(R, R / 8 + cfg.E), 1), MTLSizeMake(32, nsg, 1));
  }
  void gather_mm(Enc& e, const BufRef& A, const Experts& W, const BufRef& C, int R, const BufRef& offs) {
    const int bm = R / cfg.E >= 16 ? 64 : 32;
    char name[192];
    snprintf(name, sizeof name, "%s_gather_qmm_rhs_nax_nt_bfloat16_t_gs_%d_b_%d_bm_%d_bn_64_bk_64_wm_2_wn_2%s",
             W.fp4 ? "nvfp4" : "mxfp8", W.fp4 ? 16 : 32, W.fp4 ? 4 : 8, bm, W.fp4 ? "_hgs" : "");
    e.k(g.pso_fc(name, {{200, false}, {201, W.N % 64 == 0}, {202, W.K % 64 == 0}}))
        .buf(0, A).buf(1, W.w).buf(2, W.s).buf(3, W.gs).buf(4, offs).buf(5, C).args(6, R).args(7, W.N).args(8, W.K).args(9, cfg.E);
    e.groups(MTLSizeMake((W.N + 63) / 64, std::min(R, (R + bm - 1) / bm + cfg.E - 1), 1), MTLSizeMake(32, 2, 2));
  }
  // tests (ink_test experts): when set, every layer application's top-k ids go to idx_dump [app][T][K] (int)
  BufRef idx_dump;
  // tests (ink_test probe): when set, one row's per-application intermediates go to probe_dump, probe_words() 32-bit
  // words per application: router logits [E] f32, the MLP input xmf [D] f32, the attention output ob [H Dh] bf16
  // (as word pairs), the top-k ids [K]. Default dispatches are unchanged when unset.
  BufRef probe_dump;
  int probe_row = -1;
  BufRef probe_full;  // + probe_app: the last step's whole ob [T][H Dh] bf16 at that app
  int probe_app = -1;
  size_t probe_words() const { return (size_t)cfg.E + cfg.D + cfg.H * cfg.Dh / 2 + cfg.K; }
  void probe(Enc& e, const BufRef& X, size_t row_words, size_t at_words, int n, int app) {
    if (!probe_dump.buf || probe_row < 0) return;
    e.k("ink_copy_u").buf(0, X.at((size_t)probe_row * row_words * 4)).buf(1, probe_dump.at(((size_t)app * probe_words() + at_words) * 4)).args(2, n);
    e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(64, 1, 1));
  }
  void moe(Enc& e, const Layer& y, int T, int app = 0) {
    const int R = T * cfg.K, D = cfg.D, I = cfg.I;
    InkRoute ra{T, D, cfg.E, cfg.K, cfg.route_scale};
    mvf(e, xmf, y.router, rlog, T, cfg.E, D);
    e.k("ink_topk").buf(0, rlog).buf(1, y.rbias).buf(2, idx).buf(3, wt).args(4, ra);
    e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(cfg.E, 1, 1));
    if (idx_dump.buf) {
      e.k("ink_copy_u").buf(0, idx).buf(1, idx_dump.at((size_t)app * R * 4)).args(2, R);
      e.threads(MTLSizeMake(R, 1, 1), MTLSizeMake(64, 1, 1));
    }
    if (probe_dump.buf) {
      probe(e, rlog, cfg.E, 0, cfg.E, app);
      probe(e, xmf, D, cfg.E, D, app);
      probe(e, idx, cfg.K, cfg.E + D + cfg.H * cfg.Dh / 2, cfg.K, app);
    }
    // by row class (see linc): the row-class rows grouped (fixed-order ink_ggv) or sorted as a step of Td rows, the chunk
    // rows sorted as a step of their own
    if (Td < 0) moe_part(e, y, 0, T, T > 8, 0);
    else {
      if (Td) moe_part(e, y, 0, Td, !row_family(), 0);
      if (T > Td) moe_part(e, y, Td, T - Td, true, 1);
    }
  }
  // INK_TU: one row-class part's experts on the tensor units. moe_sort orders the R pairs by expert, ink_tu_tiles cuts
  // each expert's run into tu_bm-row tiles (and writes rmap = perm / K, so w13 reads the token rows of xm in place),
  // w13 -> gu [gate; up] and w2 -> ye in sorted order; ink_combine reads them back through inv.
  void moe_tu(Enc& e, const Layer& y, const BufRef& xm, const BufRef& idx, const BufRef& offs, const BufRef& perm,
              const BufRef& inv, const BufRef& gu, const BufRef& hh, const BufRef& ye, int R) {
    const int bm = tu_bm, mt = (R + bm - 1) / bm + std::min(cfg.E, R);
    if (tu_plan && R <= 1024) {  // INK_TU_PLAN (default 1): sort + tile list in one deterministic dispatch
      const int pa[4] = {R, cfg.E, bm, cfg.K};
      e.k("ink_tu_plan").buf(0, idx).buf(1, perm).buf(2, inv).buf(3, tu_t).buf(4, tu_c).buf(5, tu_r).args(6, pa);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    } else {
      struct { int R, E; } sa{R, cfg.E};
      e.k("moe_sort").buf(0, idx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
      struct { int R, E, mt, k; } tp{R, cfg.E, mt, cfg.K};
      e.k(bm == 32 ? "ink_tu_tiles_32" : bm == 64 ? "omg_tiles_64" : "omg_tiles_128").buf(0, offs).buf(1, perm).buf(2, tu_t).buf(3, tu_c).buf(4, tu_r).args(5, tp);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
    }
    auto mm = [&](const Experts& W, const BufRef& A, const BufRef& C, bool map) {
      char nm[48];
      snprintf(nm, sizeof nm, "ink_tu_gqmm_b%d_bm%d%s", W.fp4 ? 4 : 8, bm, map ? "_m" : "");
      const int nk[2] = {W.N, W.K};
      e.k(nm).buf(0, A).buf(1, W.w).buf(2, W.s).buf(3, W.gs).buf(4, tu_t).buf(5, tu_c).args(6, nk).buf(7, C).buf(8, tu_r);
      e.groups(MTLSizeMake(W.N / 64, mt, 1), MTLSizeMake(32, 2, bm / 32));
    };
    mm(y.w13, xm, gu, true);
    InkAct aa{R, cfg.I, cfg.cap_g, cfg.cap_u};
    e.k("ink_swiglu").buf(0, gu).buf(1, hh).args(2, aa);
    e.threads(MTLSizeMake(cfg.I, R, 1), MTLSizeMake(256, 1, 1));
    mm(y.w2, hh, ye, false);
  }
  // the experts of rows [r0, r0 + T) of the step; part = which offs scratch (two parts never share one)
  void moe_part(Enc& e, const Layer& y, int r0, int T, bool sorted, int part) {
    const int R = T * cfg.K, D = cfg.D, I = cfg.I;
    const size_t p0 = (size_t)r0 * cfg.K;  // first pair
    const BufRef idx = this->idx.at(p0 * 4), wt = this->wt.at(p0 * 4), xm = this->xm.at((size_t)r0 * D * 2),
                 gu = this->gu.at(p0 * 2 * I * 2), hh = this->hh.at(p0 * I * 2), ye = this->ye.at(p0 * D * 2),
                 xs = this->xs.at(p0 * D * 2), perm = this->perm.at(p0 * 4), inv = this->inv.at(p0 * 4),
                 ymoe = this->ymoe.at((size_t)r0 * D * 4), offs = part ? offs2 : this->offs;
    InkAct aa{R, I, cfg.cap_g, cfg.cap_u};
    if (y.fv_gu.on) {
      if (T > 16) {
        // Mid-size concurrency (17..128: BM=16, BN=64, 10KB TG) or prefill (>128: BM=128, BN=64, 16KB TG)
        const bool big = (T > 128);
        struct { int R, E; } sa{R, cfg.E};
        e.k("moe_sort").buf(0, idx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa);
        e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
        e.k(big ? "fv51_mm_tiles" : "fv51_mm16_tiles").buf(0, offs).buf(1, fv_tiles).buf(2, fv_ntiles).args(3, cfg.E);
        e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
        const int bm = big ? 128 : 16, bn = 64;
        const int max_tiles = (R + bm - 1) / bm + std::min(cfg.E, R);
        struct { int N, I, xdiv, direct, is_dn; } ga{2 * I, I, cfg.K, 0, 0}, da{D, I, 1, 0, 1};
        e.k("fv51_rot2304").buf(0, xm).buf(1, y.fv_gu.Q).buf(2, y.fv_gu.sg).buf(3, fv_xrot);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        e.k(big ? "fv51_moe_mm_gu" : "fv51_moe_mm16_gu").buf(0, y.fv_gu.pay).buf(1, y.fv_gu.al).buf(2, y.fv_gu.meta).buf(3, fv_cb_exp)
            .buf(4, fv_xrot).buf(5, perm).buf(6, fv_tiles).buf(7, fv_ntiles).buf(8, gu).args(9, ga);
        e.groups(MTLSizeMake((2 * I) / bn, max_tiles, 1), MTLSizeMake(32, 4, 1));
        e.k("ink_swiglu").buf(0, gu).buf(1, hh).args(2, aa);
        e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
        e.k("fv51_rot1152").buf(0, hh).buf(1, y.fv_dn.Q).buf(2, y.fv_dn.sg).buf(3, fv_hrot);
        e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(128, 1, 1));
        e.k(big ? "fv51_moe_mm_dn" : "fv51_moe_mm16_dn").buf(0, y.fv_dn.pay).buf(1, y.fv_dn.al).buf(2, y.fv_dn.meta).buf(3, fv_cb_exp)
            .buf(4, fv_hrot).buf(5, perm).buf(6, fv_tiles).buf(7, fv_ntiles).buf(8, ye).args(9, da);
        e.groups(MTLSizeMake(D / bn, max_tiles, 1), MTLSizeMake(32, 4, 1));
        InkComb ca{T, D, cfg.K, 1};
        e.k("ink_combine").buf(0, ye).buf(1, wt).buf(2, inv).buf(3, ymoe).args(4, ca);
        e.threads(MTLSizeMake(D, T, 1), MTLSizeMake(256, 1, 1));
        return;
      }
      const int direct = (T == 1) ? 1 : 0;
      if (!direct) {
        e.k("ink_group").buf(0, idx).buf(1, grp).args(2, R);
        e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
      }
      const int pm = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
      const int ng = direct ? R : std::min(R, R / 8 + cfg.E);
      struct { int N, I, xdiv, direct, is_dn; } ga{2 * I, I, cfg.K, direct, 0}, da{D, I, 1, direct, 1};
      char kn[32];
      e.k("fv51_rot2304").buf(0, xm).buf(1, y.fv_gu.Q).buf(2, y.fv_gu.sg).buf(3, fv_xrot);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
      snprintf(kn, sizeof kn, "fv51_moe_gu_p%d", pm);
      e.k(kn).buf(0, y.fv_gu.pay).buf(1, y.fv_gu.al).buf(2, y.fv_gu.meta).buf(3, fv_cb_exp)
          .buf(4, fv_xrot).buf(5, direct ? idx : grp).buf(6, gu).args(7, ga);
      e.groups(MTLSizeMake((2 * I) / 32, ng, 1), MTLSizeMake(32, 4, 1));
      e.k("ink_swiglu").buf(0, gu).buf(1, hh).args(2, aa);
      e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
      e.k("fv51_rot1152").buf(0, hh).buf(1, y.fv_dn.Q).buf(2, y.fv_dn.sg).buf(3, fv_hrot);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(128, 1, 1));
      snprintf(kn, sizeof kn, "fv51_moe_dn_p%d", pm);
      e.k(kn).buf(0, y.fv_dn.pay).buf(1, y.fv_dn.al).buf(2, y.fv_dn.meta).buf(3, fv_cb_exp)
          .buf(4, fv_hrot).buf(5, direct ? idx : grp).buf(6, ye).args(7, da);
      e.groups(MTLSizeMake(D / 32, ng, 1), MTLSizeMake(32, 2, 1));
      InkComb ca{T, D, cfg.K, 0};
      e.k("ink_combine").buf(0, ye).buf(1, wt).buf(2, inv).buf(3, ymoe).args(4, ca);
      e.threads(MTLSizeMake(D, T, 1), MTLSizeMake(256, 1, 1));
      return;
    }
    // INK_GGV = NSG * 10 + IT of the grouped expert GEMV (default 42; every NSG / IT gives the same bits,
    // INK_GGV_CV=8 other ones); 0 = MLX's per-pair fp_gather_qmv (the pre-22 Nov bits).
    // M6 2k (b28, per-row-count PM instantiations): B=1 42.5 vs 42.3-42.8 ms, B=2 48.4 vs 56.1, B=4 61.1 vs 83.5,
    // B=8 100 vs 138 (before PM: 44.4 / 51.3 / 67.5 / 100).
    // Default on every chip since b29 (PM instantiations): M5 Pro 2k B=1 28.2 vs 28.5-28.6 ms, B=2 33.6 vs 35.5,
    // B=4 43.8 vs 49.0, B=8 71.1 vs 75.8 (before PM the Pro gained nothing: its system cache serves duplicate reads, and
    // the PM = 8 kernel was 2-5% slower at B=1). One expert path and one set of bits on every machine.
    static const int ggv = [&] {
      const int v = knob::i(KN::INK_GGV, 42);
      fprintf(stderr, "inkling: expert GEMV %s (INK_GGV to override)\n", v ? "grouped (ink_ggv)" : "MLX per-pair");
      return v;
    }();
    const bool tuq = !sorted && tu;
    if (tuq) moe_tu(e, y, xm, idx, offs, perm, inv, gu, hh, ye, R);
    else if (!sorted && ggv) {
      if (T > 1) {  // one row's K experts are distinct: no grouping
        e.k("ink_group").buf(0, idx).buf(1, grp).args(2, R);
        e.threads(MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1));
      }
      ggv_mv(e, xm, D, cfg.K, y.w13, gu, R, ggv, idx);
      e.k("ink_swiglu").buf(0, gu).buf(1, hh).args(2, aa);
      e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
      ggv_mv(e, hh, I, 1, y.w2, ye, R, ggv, idx);
    } else if (!sorted) {
      gather_mv(e, xm, D, y.w13, lhs, idx, gu, R);
      e.k("ink_swiglu").buf(0, gu).buf(1, hh).args(2, aa);
      e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
      gather_mv(e, hh, I, y.w2, iota, idx, ye, R);
    } else {
      struct { int R, E; } sa{R, cfg.E};
      e.k("moe_sort").buf(0, idx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa);
      e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
      struct { int K, div; } ga{D, cfg.K};
      auto ok = [&](const Experts& W) { return ogq_level() > 0 && og_r[part].buf && W.fp4 && ogq_shape_ok(g.nax, 4, W.N, W.K, cfg.E); };
      const bool o13 = ok(y.w13), o2 = ok(y.w2), omap = o13 && ogq_level() >= 2;
      const OgqPlan p13 = ogq_plan(R, cfg.E, y.w13.K), p2 = ogq_plan(R, cfg.E, y.w2.K);
      if (o13) ogq_tiles(e, offs, perm, og_t[part][0], og_c[part], og_r[part], R, cfg.E, p13.bm, omap ? cfg.K : 0);
      if (o2) ogq_tiles(e, offs, perm, og_t[part][1], og_c[part].at(4), og_r[part], R, cfg.E, p2.bm, 0);
      if (!omap) {
        e.k("moe_gather").buf(0, xm).buf(1, perm).buf(2, xs).args(3, ga);
        e.threads(MTLSizeMake(D, R, 1), MTLSizeMake(256, 1, 1));
      }
      if (o13) ogq_gemm(e, p13, omap ? xm : xs, y.w13.w, y.w13.s, y.w13.gs, og_t[part][0], og_c[part], og_r[part], gu, R, cfg.E,
                        y.w13.N, y.w13.K, omap, false, true);
      else gather_mm(e, xs, y.w13, gu, R, offs);
      e.k("ink_swiglu").buf(0, gu).buf(1, hh).args(2, aa);
      e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
      if (o2) ogq_gemm(e, p2, hh, y.w2.w, y.w2.s, y.w2.gs, og_t[part][1], og_c[part].at(4), og_r[part], ye, R, cfg.E, y.w2.N,
                       y.w2.K, false, false, true);
      else gather_mm(e, hh, y.w2, ye, R, offs);
    }
    InkComb ca{T, D, cfg.K, sorted || tuq ? 1 : 0};
    e.k("ink_combine").buf(0, ye).buf(1, wt).buf(2, inv).buf(3, ymoe).args(4, ca);
    e.threads(MTLSizeMake(D, T, 1), MTLSizeMake(256, 1, 1));
  }

  // ---- one decoder layer application. h_in -> h_out (f32 [T][D]); nb_before = blocks before this layer.
  void layer(Enc& e, int l, int pass, const BufRef& h_in, const BufRef& h_out, int T) {
    const Layer& y = L[l];
    const int D = cfg.D, app = cfg.app(l, pass), blk = cfg.block;
    const bool boundary = l % blk == 0, msgs = y.loop && pass > 1;
    const size_t TD = (size_t)max_tokens * D * 4;
    const int nb_before = boundary ? l / blk : l / blk + 1;
    // L1: the block copy, the attention-residual inputs, the messages (+ the previous layer's deferred conv state)
    BufRef aq = h_in, ak = h_in, av = h_in;
    if (l > 0) { aq = aout; ak = y.global ? aout.at(TD) : aout; av = y.global ? aout.at(2 * TD) : aout; }
    const bool shared = !y.global && !msgs;  // one normed input for q, k and v
    const bool fused = fuse_on() && l > 0;     // L1 = one row kernel (+ the previous layer's post conv, + norms)
    PostConv pc = pc_pend;
    pc_pend.on = false;
    if (!fused && pc.on) { pc_pend = pc; settle(e); pc.on = false; }
    lvl(e, [&] {
      if (fused) {
        const BufRef gam[3] = {y.global ? y.q_norm : y.in_norm, y.k_norm, y.v_norm}, Y3[3] = {xq, xk, xv};
        rowfuse(e, pc.on ? &pc : nullptr, h_in, boundary ? (long)(l / blk) * max_tokens * D : -1, nb_before, y.attn_q,
                y.global ? 3 : 1, msgs ? &aout : nullptr, msgs ? nullptr : gam, msgs ? nullptr : Y3, nullptr, T);
      } else {
        if (boundary && !(l == 0)) copyf(e, h_in, blocks.at((size_t)(l / blk) * TD), T * D);
        if (l > 0) attnres(e, blocks, nb_before, h_in, y.attn_q, y.global ? 3 : 1, aout, T);
      }
      if (msgs) attnres(e, prev_blk, 1, prev_h, msgq.at((size_t)(l - cfg.core_start) * 4 * D * 4), 4, msg, T);
    });
    if (pc.on) pend_state(pc);
    if (taps_on) {  // the partial block sum entering this visit (written by L1 when fused)
      const int v = visit(l, pass);
      for (int j = 0; j < 3; j++)
        if (tap_visit[j] == v) { if (!fused && pc_pend.on) settle(e); tap(e, h_in, j, false); }
    }
    if (msgs) {  // the q / k / v gates side by side, three levels
      const Gate* G3[3] = {&y.gq, &y.gk, &y.gv};
      const BufRef in3[3] = {aq, ak, av};
      lvl(e, [&] { for (int k = 0; k < 3; k++) gate_cat(e, in3[k], msg.at(k * TD), k, T); });
      lvl(e, [&] { for (int k = 0; k < 3; k++) gate_down(e, *G3[k], k, T); });
      lvl(e, [&] { for (int k = 0; k < 3; k++) gate_mix3(e, *G3[k], in3[k], msg.at(k * TD), gated.at(k * TD), k, T); });
      aq = gated; ak = gated.at(TD); av = gated.at(2 * TD);
    }
    if (!fused || msgs) lvl(e, [&] {
      rmsnorm(e, aq, y.global ? y.q_norm : y.in_norm, xq, T);
      if (!shared) {
        rmsnorm(e, ak, y.global ? y.k_norm : y.in_norm, xk, T);
        rmsnorm(e, av, y.global ? y.v_norm : y.in_norm, xv, T);
      }
    });
    const int kvC = cfg.Hkv * cfg.Dh;
    const int qcols = cfg.H * cfg.Dh;  // Wq rows: q [0, qcols), gate [qcols, 2 qcols), rel [2 qcols, + H Dr), sink
    if (y.fv_attn.on) {
      struct { int M, N, K, out_stride, out_off; } la;
      auto nf4 = [&](const BufRef& pay, const BufRef& sc, const BufRef& xr, const BufRef& out, int N, int K, int stride, int off) {
        la = {T, N, K, stride, off};
        if (T == 1) {
          e.k("fv51_nf4_g128_m1").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 32, 1, 1), MTLSizeMake(32, 8, 1));
        } else if (T > 32) {
          e.k("fv51_nf4_g128_mm").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 64, (T + 63) / 64, 1), MTLSizeMake(32, 4, 1));
        } else if (T > 8) {
          e.k("fv51_nf4_g128_mm32").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 32, (T + 31) / 32, 1), MTLSizeMake(32, 2, 1));
        } else {
          e.k("fv51_nf4_g128_bf16").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 32, (T + 7) / 8, 1), MTLSizeMake(32, 4, 1));
        }
      };
      auto nf5 = [&](const BufRef& pay, const BufRef& sc, const BufRef& xr, const BufRef& out, int N, int K, int stride, int off) {
        la = {T, N, K, stride, off};
        if (T == 1) {
          e.k("fv51_nf5_g64_m1").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 32, 1, 1), MTLSizeMake(32, 4, 1));
        } else if (T > 32) {
          e.k("fv51_nf5_g64_mm").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 64, (T + 63) / 64, 1), MTLSizeMake(32, 4, 1));
        } else if (T > 8) {
          e.k("fv51_nf5_g64_mm32").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 32, (T + 31) / 32, 1), MTLSizeMake(32, 2, 1));
        } else {
          e.k("fv51_nf5_g64_bf16").buf(0, pay).buf(1, sc).buf(2, xr).buf(3, out).args(4, la);
          e.groups(MTLSizeMake(N / 32, (T + 7) / 8, 1), MTLSizeMake(32, 4, 1));
        }
      };
      lvl(e, [&] {
        e.k("fv51_rot2304").buf(0, xq).buf(1, y.fv_attn.Q_a).buf(2, y.fv_attn.sg_a).buf(3, fv_xrot);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        if (!shared) {
          e.k("fv51_rot2304").buf(0, xk).buf(1, y.fv_attn.Q_a).buf(2, y.fv_attn.sg_a).buf(3, fv_xrot_k);
          e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
          e.k("fv51_rot2304").buf(0, xv).buf(1, y.fv_attn.Q_a).buf(2, y.fv_attn.sg_a).buf(3, fv_xrot_v);
          e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        }
        if (y.fv_attn.eora_qA.buf) {
          e.k("fv51_eora_b").buf(0, xq).buf(1, y.fv_attn.eora_qB).buf(2, fv_eora_tmp).args(3, D);
          e.groups(MTLSizeMake(T, 32, 1), MTLSizeMake(32, 1, 1));
        }
      });
      lvl(e, [&] {
        nf4(y.fv_attn.q_pay, y.fv_attn.q_sc, fv_xrot, Gq, qcols, D, y.nq, 0);
        nf4(y.fv_attn.og_pay, y.fv_attn.og_sc, fv_xrot, Gq, qcols, D, y.nq, qcols);
        nf4(y.fv_attn.rel_pay, y.fv_attn.rel_sc, fv_xrot, Gq, cfg.H * cfg.Dr, D, y.nq, 2 * qcols);
        la = {T, cfg.H, D, y.nq, 2 * qcols + cfg.H * cfg.Dr};
        e.k("fv51_small_bf16").buf(0, xq).buf(1, y.fv_attn.sink).buf(2, Gq).args(3, la);
        e.groups(MTLSizeMake(cfg.H, T, 1), MTLSizeMake(64, 1, 1));
        const BufRef& xrk = shared ? fv_xrot : fv_xrot_k;
        const BufRef& xrv = shared ? fv_xrot : fv_xrot_v;
        if (y.fv_attn.k_bits == 5) nf5(y.fv_attn.k_pay, y.fv_attn.k_sc, xrk, Gk, kvC, D, y.nk, 0);
        else nf4(y.fv_attn.k_pay, y.fv_attn.k_sc, xrk, Gk, kvC, D, y.nk, 0);
        if (y.fv_attn.v_bits == 5) nf5(y.fv_attn.v_pay, y.fv_attn.v_sc, xrv, Gv, kvC, D, y.nk, 0);
        else nf4(y.fv_attn.v_pay, y.fv_attn.v_sc, xrv, Gv, kvC, D, y.nk, 0);
        if (y.global) {
          la = {T, y.fv_attn.ndyn, D, y.nk, kvC};
          e.k("fv51_small_bf16").buf(0, shared ? xq : xk).buf(1, y.fv_attn.kwp).buf(2, Gk).args(3, la);
          e.groups(MTLSizeMake(y.fv_attn.ndyn, T, 1), MTLSizeMake(64, 1, 1));
          e.k("fv51_small_bf16").buf(0, shared ? xq : xv).buf(1, y.fv_attn.vwp).buf(2, Gv).args(3, la);
          e.groups(MTLSizeMake(y.fv_attn.ndyn, T, 1), MTLSizeMake(64, 1, 1));
        }
      });
      if (y.fv_attn.eora_qA.buf) {
        la = {T, qcols, D, y.nq, 0};
        e.k("fv51_eora_a_add").buf(0, y.fv_attn.eora_qA).buf(1, fv_eora_tmp).buf(2, Gq).args(3, la);
        e.groups(MTLSizeMake(qcols / 32, T, 1), MTLSizeMake(32, 1, 1));
      }
    } else {
      lvl(e, [&] {
        linc(e, xq, y.Wq, y.Wq8, Gq, y.nq, D);
        linc(e, shared ? xq : xk, y.Wk, y.Wk8, Gk, y.nk, D);
        linc(e, shared ? xq : xv, y.Wv, y.Wv8, Gv, y.nk, D);
      });
    }
    e.phases_begin();  // L: q prep and the K / V convs (closed below)
    // q / relative states
    InkQ qa{T, cfg.H, cfg.Dh, cfg.Dr, y.nq, 2 * qcols, cfg.thr_q, cfg.thr_r, cfg.alpha, cfg.n_floor, y.global ? 1 : 0};
    e.k("ink_qprep").buf(0, Gq).buf(1, y.qscale).buf(2, y.rscale).buf(3, rpos).buf(4, qf).buf(5, rs).args(6, qa);
    e.groups(MTLSizeMake(cfg.H, T, 1), MTLSizeMake(32, 1, 1));
    // K / V convs into the cache
    const float div = (float)std::sqrt((double)((y.global ? 2 : 1) * cfg.conv + 1));
    for (int kv = 0; kv < 2; kv++) {
      InkKv ka{T, kvC, y.nk, y.global ? 1 : 0, kvC, cfg.Hkv, cfg.Dh, app, cfg.napps(), cap_of(l), kv == 0 ? 1 : 0,
               cfg.thr_q, cfg.eps, div};
      e.k("ink_kv_conv").buf(0, kv ? Gv : Gk).buf(1, kv ? st_v : st_k).buf(2, kv ? y.vconv : y.kconv)
          .buf(3, kv ? vc[app] : kc[app]).buf(4, rseq).buf(5, rpos).buf(6, rloc).buf(7, sslot).args(8, ka);
      e.groups(MTLSizeMake(cfg.Hkv, T, 1), MTLSizeMake(cfg.Dh, 1, 1));
    }
    e.phases_end();
    pend.push_back([this, kvC, &y, app](Enc& e2) {  // after the convs read the old state
      conv_state(e2, Gk, false, st_k, kvC, y.nk, app);
      conv_state(e2, Gv, false, st_v, kvC, y.nk, app);
    });
    // attention: two levels (split | q pack | tile, + the deferred conv states; then combine | NAX)
    int ns = 0;
    if (n_srows) {
      int maxkeys = 1;
      for (int i = 0; i < n_srows; i++) {
        const int r = srows.ptr<int>()[i];
        maxkeys = std::max(maxkeys, y.global ? h_rpos[r] + 1 : std::min(cfg.window, h_rpos[r] + 1));
      }
      ns = (maxkeys + kChunk - 1) / kChunk;
    }
    static const int nax_mode = [] {
      const char* v = knob::raw(KN::INK_ATTN);
      return v && !strcmp(v, "tile") ? 0 : 1;
    }();
    static const bool qhl = knob::on(KN::INK_QHL, true);
    const bool nax = n_tblocks && nax_mode && g.nax;
    const int qlo = qhl ? n_tblocks * cfg.Hkv * 48 * cfg.Dh : 0;
    InkNax na{cfg.H, cfg.Hkv, cfg.Dh, cfg.Dr, cfg.rel_extent, y.global ? 0 : cfg.window, cap_of(l), y.nq, qcols,
              2 * qcols + cfg.H * cfg.Dr, qlo, 1.f / std::sqrt((float)cfg.Dh)};
    lvl(e, [&] {
      if (n_srows) {
      InkSplit sa{T, cfg.H, cfg.Hkv, cfg.Dh, cfg.Dr, cfg.rel_extent, y.global ? 0 : cfg.window, cap_of(l), ns, kChunk,
                  1.f / std::sqrt((float)cfg.Dh)};
      e.k("ink_attn_split").buf(0, qf).buf(1, rs).buf(2, y.projT).buf(3, kc[app]).buf(4, vc[app]).buf(5, apart)
          .buf(6, rseq).buf(7, rpos).buf(8, sslot).args(9, sa).buf(10, srows);
      e.groups(MTLSizeMake(cfg.Hkv, n_srows, ns), MTLSizeMake(32 * (cfg.H / cfg.Hkv), 1, 1));
      }
      if (nax) {
        e.k("ink_q_pack").buf(0, qf).buf(1, qp).buf(2, tblocks).args(3, na);
        e.groups(MTLSizeMake(cfg.Hkv, n_tblocks, 1), MTLSizeMake(256, 1, 1));
      } else if (n_tblocks) {
        InkTile ta{cfg.H, cfg.Hkv, cfg.Dh, cfg.Dr, cfg.rel_extent, y.global ? 0 : cfg.window, cap_of(l), y.nq, qcols,
                   2 * qcols + cfg.H * cfg.Dr, 1.f / std::sqrt((float)cfg.Dh)};
        e.k("ink_attn_tile").buf(0, qf).buf(1, rs).buf(2, y.projT).buf(3, Gq).buf(4, kc[app]).buf(5, vc[app]).buf(6, ob)
            .buf(7, rpos).buf(8, rseq).buf(9, sslot).buf(10, tblocks).args(11, ta);
        e.groups(MTLSizeMake(cfg.Hkv, n_tblocks, 1), MTLSizeMake(192, 1, 1));
      }
    });
    // prefill blocks go to the NAX tiles by default on NAX GPUs (INK_ATTN=tile: the f32 simdgroup kernel); INK_QHL=0
    // rounds q to bf16 (as R1) instead of the hi/lo split.
    lvl(e, [&] {
      if (n_srows) {
        InkComb2 ca{T, cfg.H, cfg.Dh, ns, y.nq, qcols, 2 * qcols + cfg.H * cfg.Dr};
        e.k("ink_attn_combine").buf(0, apart).buf(1, Gq).buf(2, ob).args(3, ca).buf(4, srows);
        e.groups(MTLSizeMake(cfg.H, n_srows, 1), MTLSizeMake(cfg.Dh, 1, 1));
      }
      if (nax) {
        e.k(qhl ? "ink_attn_nax_qhl" : "ink_attn_nax").buf(0, qp).buf(1, rs).buf(2, y.projT).buf(3, Gq).buf(4, kc[app])
            .buf(5, vc[app]).buf(6, ob).buf(7, rpos).buf(8, rseq).buf(9, sslot).buf(10, tblocks).args(11, na);
        e.groups(MTLSizeMake(cfg.Hkv, n_tblocks, 1), MTLSizeMake(256, 1, 1));
      }
    });
    if (probe_dump.buf) probe(e, ob, qcols / 2, cfg.E + D, qcols / 2, app);
    if (probe_full.buf && app == probe_app && probe_row >= 0) {  // the whole step's attention inputs + ob at one app
      size_t at = 0;                                                    // (ink_test probe): ob, qf, rs, Gq, kc, vc, projT
      auto cp = [&](const BufRef& X, size_t words) {
        e.k("ink_copy_u").buf(0, X).buf(1, probe_full.at(at * 4)).args(2, (int)words);
        e.threads(MTLSizeMake(words, 1, 1), MTLSizeMake(64, 1, 1));
        at += words;
      };
      const size_t kvw = (size_t)cap_of(l) * cfg.Hkv * cfg.Dh / 2;  // slot 0
      cp(ob, (size_t)T * qcols / 2); cp(qf, (size_t)T * qcols); cp(rs, (size_t)T * cfg.H * cfg.Dr);
      cp(Gq, (size_t)T * y.nq / 2); cp(kc[app], kvw); cp(vc[app], kvw); cp(y.projT, (size_t)cfg.rel_extent * cfg.Dr);
    }
    if (y.fv_attn.on) {
      struct { int M, N, K, out_stride, out_off; } la{T, D, qcols, D, 0};
      lvl(e, [&] {
        e.k("fv51_rot3072").buf(0, ob).buf(1, y.fv_attn.Q_o).buf(2, y.fv_attn.sg_o).buf(3, fv_orot);
        e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
        if (y.fv_attn.eora_oA.buf) {
          e.k("fv51_eora_b").buf(0, ob).buf(1, y.fv_attn.eora_oB).buf(2, fv_eora_tmp).args(3, qcols);
          e.groups(MTLSizeMake(T, 32, 1), MTLSizeMake(32, 1, 1));
        }
      });
      if (T == 1) {
        e.k("fv51_nf4_g128_m1").buf(0, y.fv_attn.o_pay).buf(1, y.fv_attn.o_sc).buf(2, fv_orot).buf(3, op).args(4, la);
        e.groups(MTLSizeMake(D / 32, 1, 1), MTLSizeMake(32, 8, 1));
      } else if (T > 32) {
        e.k("fv51_nf4_g128_mm").buf(0, y.fv_attn.o_pay).buf(1, y.fv_attn.o_sc).buf(2, fv_orot).buf(3, op).args(4, la);
        e.groups(MTLSizeMake(D / 64, (T + 63) / 64, 1), MTLSizeMake(32, 4, 1));
      } else if (T > 8) {
        e.k("fv51_nf4_g128_mm32").buf(0, y.fv_attn.o_pay).buf(1, y.fv_attn.o_sc).buf(2, fv_orot).buf(3, op).args(4, la);
        e.groups(MTLSizeMake(D / 32, (T + 31) / 32, 1), MTLSizeMake(32, 2, 1));
      } else {
        e.k("fv51_nf4_g128_bf16").buf(0, y.fv_attn.o_pay).buf(1, y.fv_attn.o_sc).buf(2, fv_orot).buf(3, op).args(4, la);
        e.groups(MTLSizeMake(D / 32, (T + 7) / 8, 1), MTLSizeMake(32, 4, 1));
      }
      if (y.fv_attn.eora_oA.buf) {
        e.k("fv51_eora_a_add").buf(0, y.fv_attn.eora_oA).buf(1, fv_eora_tmp).buf(2, op).args(3, la);
        e.groups(MTLSizeMake(D / 32, T, 1), MTLSizeMake(32, 1, 1));
      }
    } else {
      linc(e, ob, y.Wo, y.Wo8, op, D, qcols);
    }
    // post-attention conv and the residual
    BufRef mi = mlp_in;
    if (fuse_on()) {  // post-attention conv + MLP attnres (+ the post norm) in one row kernel
      PostConv pa{true, false, !boundary, op, st_a, y.aconv, h_in, resid, app};
      lvl(e, [&] {
        rowfuse(e, &pa, resid, -1, l / blk + 1, y.mlp_q, 1, msgs ? &mlp_in : nullptr, msgs ? nullptr : &y.post_norm,
                msgs ? nullptr : &xm, msgs ? nullptr : &xmf, T);
      });
      pend_state(pa);
      if (msgs) { gate_mix(e, y.gm, mlp_in, msg.at(3 * TD), gated, T); mi = gated; rmsnorm(e, mi, y.post_norm, xm, T, &xmf); }
    } else {
      post_conv(e, op, false, st_a, y.aconv, boundary ? nullptr : &h_in, resid, app, T);
      // MLP input (+ the deferred post-attention conv state)
      lvl(e, [&] { attnres(e, blocks, l / blk + 1, resid, y.mlp_q, 1, mlp_in, T); });
      if (msgs) { gate_mix(e, y.gm, mlp_in, msg.at(3 * TD), gated, T); mi = gated; }
      rmsnorm(e, mi, y.post_norm, xm, T, &xmf);
    }
    moe(e, y, T, app);
    pc_pend = PostConv{true, true, true, ymoe, st_m, y.mconv, resid, h_out, app};  // run by the next layer or settle()
    if (!fuse_on()) settle(e);
  }

  // ---- a step. Sequences s = 0..S-1 with rows [srow0[s], srow0[s] + sn[s]) of `tok`, starting at position p0[s],
  // cache slot slot[s]. out_rows: the rows whose logits are wanted (f32 [n][Vu] in `logits` after run()).
  bool tape_on = false;  // this step has drafted verify blocks (stape)
  void set_step(const std::vector<int>& tok, const std::vector<int>& p0, const std::vector<int>& n,
                const std::vector<int>& slot, const std::vector<int>* tape_row = nullptr) {
    S = (int)n.size();
    // IDEAS #89 / #94: a step must fit the per-row scratch and every position its cache (abort, never write past them)
    {
      long rows = 0;
      bool bad = S > max_seqs || p0.size() != n.size() || slot.size() != n.size();
      for (int s = 0; s < S && !bad; s++) {
        rows += n[s];
        bad = n[s] < 1 || p0[s] < 0 || p0[s] + n[s] > max_ctx || slot[s] < 0 || slot[s] >= n_slots;
      }
      if (bad || rows != (long)tok.size() || rows > max_tokens) {
        fprintf(stderr, "inkling: step does not fit: %ld rows of %zu tokens (max %d), %d sequences (max %d), max_ctx %d, %d slots\n",
                rows, tok.size(), max_tokens, S, max_seqs, max_ctx, n_slots);
        abort();
      }
    }
    tape_on = false;
    for (int s = 0; s < S; s++) {
      const int t = tape_row ? (*tape_row)[s] : -1;
      if (t >= 0) {
        tape_on = true;
        if (!tape.buf || t + n[s] > tape_rows) { fprintf(stderr, "inkling: tape rows exceeded\n"); exit(1); }
      }
      stape.ptr<int>()[s] = t;
    }
    T = (int)tok.size();
    h_rseq.assign(T, 0); h_rpos.assign(T, 0); h_rloc.assign(T, 0);
    h_srow0.assign(S, 0); h_sn = n; h_sslot = slot;
    int r = 0;
    for (int s = 0; s < S; s++) {
      h_srow0[s] = r;
      for (int i = 0; i < n[s]; i++, r++) { h_rseq[r] = s; h_rpos[r] = p0[s] + i; h_rloc[r] = i; }
    }
    // row classes (linc): Td = the rows of the leading row-class sequences; -1 when one follows a chunk
    {
      static const bool cls = knob::on(KN::INK_CLASS, true);
      Td = 0; Sd = 0;
      bool chunk = false;
      for (int s = 0; s < S && Td >= 0; s++) {
        if (n[s] > 8) chunk = true;
        else if (chunk) Td = -1;
        else { Td += n[s]; Sd++; }
      }
      if (!cls) Td = -1;
    }
    // attention routing: sequences with >= 16 rows in the step go to the tiled kernel in blocks of 16 rows; the rest
    // (decode rows, short chunks) to the split-K kernel. INK_DEC_NAX=1 (opt-in, measured on the Studio): when the
    // row-class rows are past the row-kernel threshold (they are on the NAX linears already), each row-class sequence
    // is a block of the NAX tiled attention too (the prefill kernel; other bits than split-K).
    const bool dnax = dec_nax && Td > 0 && !row_family() && g.nax;
    n_tblocks = n_srows = 0;
    for (int s = 0; s < S; s++) {
      static const bool split_only = knob::raw(KN::INK_SPLIT_ONLY) != nullptr;
      if ((n[s] >= 16 || (dnax && n[s] <= 8 && h_srow0[s] < Td)) && !split_only) {
        for (int i = 0; i < n[s]; i += 16) {
          tblocks.ptr<int>()[2 * n_tblocks] = h_srow0[s] + i;
          tblocks.ptr<int>()[2 * n_tblocks + 1] = std::min(16, n[s] - i);
          n_tblocks++;
        }
      } else {
        for (int i = 0; i < n[s]; i++) srows.ptr<int>()[n_srows++] = h_srow0[s] + i;
      }
    }
    memcpy(toks.ptr<int>(), tok.data(), T * 4);
    n_img = 0;
    for (int r = 0; r < T; r++)  // image rows (id >= V): a valid id for the embedding kernel; set_images overwrites the row
      if (tok[r] < 0 || tok[r] >= cfg.V) toks.ptr<int>()[r] = 0;
    memcpy(rseq.ptr<int>(), h_rseq.data(), T * 4);
    memcpy(rpos.ptr<int>(), h_rpos.data(), T * 4);
    memcpy(rloc.ptr<int>(), h_rloc.data(), T * 4);
    memcpy(srow0.ptr<int>(), h_srow0.data(), S * 4);
    memcpy(sn.ptr<int>(), n.data(), S * 4);
    memcpy(sslot.ptr<int>(), slot.data(), S * 4);
  }
  void encode(Enc& e, const std::vector<int>& out_rows, BufRef out = BufRef()) {
    const int D = cfg.D;
    if ((int)out_rows.size() > max_out) { fprintf(stderr, "inkling: %zu output rows > max_out %d\n", out_rows.size(), max_out); abort(); }
    const size_t TD = (size_t)max_tokens * D * 4;
    encode_commit(e);  // a previous drafted step's accepted conv states (before anything reads them)
    {
      InkRow a{T, D, cfg.eps, 0, 0, 0, 0};
      e.k("ink_embed").buf(0, toks).buf(1, embed).buf(2, embed_norm).buf(3, blocks).args(4, a);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
      if (n_img) {
        e.k("ink_embed_rows").buf(0, img_rows).buf(1, img_emb).buf(2, blocks).args(3, a);
        e.groups(MTLSizeMake(n_img, 1, 1), MTLSizeMake(256, 1, 1));
      }
    }
    BufRef h = blocks, nx = h0;
    auto run = [&](int l, int pass) {
      layer(e, l, pass, h, nx, T);
      h = nx;
      nx = (nx.buf == h0.buf && nx.off == h0.off) ? h1 : h0;
    };
    for (int l = 0; l < cfg.core_start; l++) run(l, 1);
    settle(e);
    copyf(e, h, pre_h, T * D);
    for (int p = 1; p <= cfg.passes; p++) {
      if (p > 1) {
        settle(e);
        copyf(e, blocks.at((size_t)(cfg.core_start / cfg.block + 1) * TD), prev_blk, T * D);
        copyf(e, h, prev_h, T * D);
        copyf(e, pre_h, h, T * D);
      }
      for (int l = cfg.core_start; l < cfg.core_end; l++) run(l, p);
    }
    for (int l = cfg.core_end; l < cfg.L; l++) run(l, 1);
    settle(e);  // the last layer's post conv and deferred states (nothing pending outlives a step)
    attnres(e, blocks, cfg.L / cfg.block, h, final_q, 1, mlp_in, T);
    rmsnorm(e, mlp_in, final_norm, fin_b, T);
    if (taps_on) tap(e, fin_b, 3, true);
    if (after_encode) after_encode(e);
    BufRef lg = out.buf ? out : logits;
    // the head: one GEMV over each run of consecutive output rows (ink_mv16 reads the 0.92 GB head once per 4 rows and
    // computes every row alike, so the bits do not depend on the grouping)
    for (size_t i = 0; i < out_rows.size();) {
      size_t j = i + 1;
      while (j < out_rows.size() && out_rows[j] == out_rows[j - 1] + 1) j++;
      const int nout = (int)(j - i);
      const BufRef xh = fin_b.at((size_t)out_rows[i] * D * 2);
      const BufRef yh = lg.at(i * (size_t)cfg.Vu * 4);
      if (fv_head.on) {
        e.k("fv51_rot2304").buf(0, xh).buf(1, fv_head.Q).buf(2, fv_head.sg).buf(3, fv_xrot);
        e.groups(MTLSizeMake(nout, 1, 1), MTLSizeMake(256, 1, 1));
        struct { int M, Vu, perm_off, n_rows; } ha;
        lvl(e, [&] {
          ha = {nout, cfg.Vu, fv_head.n4 + fv_head.n3 + fv_head.nt, fv_head.n0};
          e.k("fv51_head_t0").buf(0, fv_head.t0_w).buf(1, xh).buf(2, fv_head.perm).buf(3, yh).args(4, ha);
          e.groups(MTLSizeMake(fv_head.n0, nout, 1), MTLSizeMake(64, 1, 1));
          ha = {nout, cfg.Vu, 0, fv_head.n4};
          e.k("fv51_head_t1_nf4").buf(0, fv_head.t1_pay).buf(1, fv_head.t1_sc).buf(2, fv_xrot).buf(3, fv_head.perm).buf(4, yh).args(5, ha);
          e.groups(MTLSizeMake(fv_head.n4 / 32, (nout + 7) / 8, 1), MTLSizeMake(32, 4, 1));
          ha = {nout, cfg.Vu, fv_head.n4, fv_head.n3};
          e.k("fv51_head_t2_nf3").buf(0, fv_head.t2_pay).buf(1, fv_head.t2_sc).buf(2, fv_xrot).buf(3, fv_head.perm).buf(4, yh).args(5, ha);
          e.groups(MTLSizeMake(fv_head.n3 / 32, (nout + 7) / 8, 1), MTLSizeMake(32, 3, 1));
          ha = {nout, cfg.Vu, fv_head.n4 + fv_head.n3, fv_head.nt};
          e.k("fv51_head_t3_hyb").buf(0, fv_head.t3_pay).buf(1, fv_head.t3_al).buf(2, fv_head.cb_vocab).buf(3, fv_xrot).buf(4, fv_head.perm).buf(5, yh).args(6, ha);
          e.groups(MTLSizeMake(fv_head.nt / 32, (nout + 7) / 8, 1), MTLSizeMake(32, 4, 1));
        });
      } else if (w8 & 2) lin8(e, xh, unembed8, yh, nout, cfg.Vu, D, true);
      else if (head_nax && g.nax && Td > 0 && !row_family() && out_rows[j - 1] < Td)  // row-class rows past the threshold
        head_gemm(e, xh, unembed, yh, nout, cfg.Vu, D);
      else lin(e, xh, unembed, yh, nout, cfg.Vu, D, true);
      i = j;
    }
    if (!out_rows.empty()) {
      InkCap ca{cfg.Vu, cfg.Vu, cfg.final_cap};
      e.k("ink_softcap").buf(0, lg).args(1, ca);
      e.threads(MTLSizeMake(cfg.Vu, out_rows.size(), 1), MTLSizeMake(256, 1, 1));
      // the greedy pick of every output row, on the GPU (23 Nov: the server's host scan of 200k logits per row and its
      // 0.8 MB copy per row grew with the number of agents); picks.ptr<int>()[2 i] = token, [2 i + 1] = bits of its logit
      e.k("ink_argmax").buf(0, lg).buf(1, picks).args(2, ca);
      e.groups(MTLSizeMake(out_rows.size(), 1, 1), MTLSizeMake(256, 1, 1));
    }
  }
  int pick(int i) const { return picks.ptr<int>()[2 * i]; }
  float pick_logit(int i) const { float v; memcpy(&v, picks.ptr<int>() + 2 * i + 1, 4); return v; }
  // One command buffer per step. INK_LEVELS=1 (default): a concurrent encoder with the dependency levels above;
  // 0: the serial encoder (every dispatch ordered after the previous one). Same bits either way.
  void run(const std::vector<int>& out_rows, BufRef out = BufRef()) {
    static const bool levels = knob::on(KN::INK_LEVELS, true);
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb, levels);
      encode(e, out_rows, out);
      e.end();
      if (c.gpu_time) {
        double* acc = &c.gpu_s;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { *acc += b.GPUEndTime - b.GPUStartTime; }];
      }
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "inkling: GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    }
  }
};
