// Inkling 2 Mini with Inco AI's DFlash2 draft (incoai/Inkling-2-Mini-DFlash2 @4f9088ea, Apache-2.0;
// 29 Nov 2026). INK_DFLASH=<draft dir> in ink_server, opt-in, beside the checkpoint's DSpark head.
//
// The draft is the 27B's DFlash2 architecture (spec/dflash2.h: 5 Qwen3-style sliding-window layers with dynamic
// convolutions, block 8, a rank-256 top-16 candidate selector) at hidden 2304, and this file runs it as spec/dflash2.h
// does, on the same spec.metal kernels (linked into inkling.metallib unchanged), with Inkling's bf16 linears (Inkling::lin)
// in place of the Qwen target's quantized route table. What is Inkling's (Splash 1.7.4 docs/models.md "Drafts", the
// draft's sglang_inkling_dflash2.py):
//   taps:   the rows passed into layer visits 5, 23, 41 (the block residual's partial sum) and the final norm's (48), the
//           ones the DSpark head reads (Inkling::enable_taps), bf16 [rows][4][2304] = fc's input as is.
//   tokens: the anchor's and the mask's (id 200056, an unused special) rows are the token table's through embed_norm.
//   head:   the target's unembed over the 200,058 real ids (no padding rows); the head's softcap of 30 applies after the
//           selector's edges ("after_correction"), which a greedy chain cannot see (tanh is monotonic): not applied.
// Context: every target step writes every row's K / V (fc -> hidden_norm -> each layer's k / v projection, q/k norm,
// RoPE) into the slot's ring at pos % ring (window 2048 + 16); a block attends [P - 2047, P + 8) of its slot's ring.
// Rejected verify rows are rewritten before a block reads them (positions >= P are the block's own). Snapshots carry the
// rings (save_slot / load_slot), as DSpark's do.
// Drafts only: verification is the target's (Inkling::set_step / run), so drafted output == plain output.
#pragma once
#include <algorithm>
#include <cmath>
#include "model.h"
#include "drafter.h"
#include "dvocab.h"

// The argument structs of spec.metal's drafter kernels (spec/dflash2.h's, same layout).
struct InkDfConv { int H, G, group, half_, kp_stride, has_res; };              // dyn_conv
struct InkDfQk { int Hq, Hkv, D, ring, in_stride, with_q; float eps, theta; };  // draft_qk
struct InkDfAttn { int Hq, Hkv, D, ring, window, splits, chunk; float scale; int seg; };  // draft_attn*
struct InkDfTop { int V, SH, PS, P0, LO; };                                      // row_top16_shard / top16_merge
struct InkDfRowA { int D; float eps; };                                          // inkling_dflash.metal

struct InkDFlash : InkDrafter {
  Inkling& m;
  Gpu& g;
  static constexpr int W = 8, kRingPad = 16, SH = 64;
  int H = 0, I = 0, Hq = 0, Hkv = 0, D = 0, nl = 0, window = 0, ring = 0, mask_id = 0, max_b = 1, G = 0;
  float eps = 1e-6f, theta = 1e4f;
  bool ring8 = true;
  // A drafter linear: bf16 weights [N][K], plus an 8-bit copy with INK_DFLASH_BITS=8 (the default since the landing; Inkling::quant8: int8, one half
  // scale per 64 weights) that steps of <= 16 rows read through ink_mv8 (half the bytes); wider steps keep the bf16 GEMM.
  struct Lin { BufRef w; Inkling::Layer::Q8 q; int N = 0, K = 0; };
  struct Lyr { BufRef in_norm, post_norm, q_norm, k_norm, base_attn, base_mlp; Lin kp_attn, kp_mlp, qkv, o, gu, down, kv; };
  std::vector<Lyr> Ls;
  BufRef hidden_norm, norm, pred_cb, succ_cb;
  Lin fc, hproj;
  int bits = 16;
  std::vector<BufRef> kr, vr;
  // INK_DVOCAB (shared with DSpark; drafter-only): score the first N ids of dvocab.h's ranking + the special tail
  int Vd = 0, Vs = 0;
  BufRef dhead, dmap;
  // scratch: context rows (max_tokens) and block rows (max_b x 8)
  BufRef cx, cxn, ckv, x, h, h2, kp, qkv, q, attn, ao, gu, act, xn, hp, dlog, cand, unary, cpart, vpart, part;
  BufRef b_tok, b_pos, b_tseq, b_start, b_len, b_spec, b_slot, b_vstart, vtok;
  int splits = 0;
  static constexpr int kChunk = 64;
  double mem_gib = 0;

  InkDFlash(Inkling& m_, int max_b_) : m(m_), g(m_.g), max_b(std::max(1, max_b_)) {}
  const char* name() const override { return "DFlash2"; }

  size_t slot_ring_bytes() const { return (size_t)ring * Hkv * (ring8 ? D + 4 : D * 2); }
  id<MTLComputePipelineState> rk(const char* n) { return g.pso_fc(n, {{30, ring8}}); }

  BufRef b16(const Checkpoint& ck, const std::string& n) {
    if (ck.info(n).dtype != "BF16") ck.reject(n, "expected BF16");
    return ops::load_raw(m.c, ck, n);
  }
  Lin lin_of(const BufRef& w, int N, int K) {
    Lin l{w, {}, N, K};
    if (bits == 8) l.q = m.quant8(w, N, K);
    return l;
  }
  Lin load_lin(const Checkpoint& ck, const std::vector<std::string>& ns, int K) {
    int rows = 0;
    BufRef w = ns.size() == 1 ? b16(ck, ns[0]) : m.cat_b16(ck, ns, rows);
    if (ns.size() == 1) rows = (int)ck.info(ns[0]).shape[0];
    return lin_of(w, rows, K);
  }
  // rows [r0, r0 + n) of a linear (its weight and 8-bit copy as views)
  static Lin rows_of(const Lin& l, int r0, int n) {
    Lin o{l.w.at((size_t)r0 * l.K * 2), {}, n, l.K};
    if (l.q.q.buf) o.q = {l.q.q.at((size_t)r0 * l.K), l.q.s.at((size_t)r0 * (l.K / 64) * 2)};
    return o;
  }
  void lin(Enc& e, const BufRef& A, const Lin& L, const BufRef& C, int M) {
    if (L.q.q.buf && M <= 16) m.lin8(e, A, L.q, C, M, L.N, L.K);
    else m.lin(e, A, L.w, C, M, L.N, L.K);
  }

  void load(const Checkpoint& ck) {
    const size_t mem0 = g.dev.currentAllocatedSize;
    const json::Value& c = ck.config;
    const json::Value& dc = c["dflash_config"];
    H = c["hidden_size"].i(); I = c["intermediate_size"].i(); Hq = c["num_attention_heads"].i();
    Hkv = c["num_key_value_heads"].i(); D = c["head_dim"].i(); nl = c["num_hidden_layers"].i();
    eps = (float)c["rms_norm_eps"].n; theta = (float)c["rope_parameters"]["rope_theta"].n; window = c["sliding_window"].i();
    mask_id = dc["mask_token_id"].i();
    std::vector<int> tl;
    for (auto& v : dc["target_layer_ids"].a) tl.push_back(v.i());
    const bool taps_ok = tl.size() == 4 && tl[0] == m.tap_visit[0] && tl[1] == m.tap_visit[1] && tl[2] == m.tap_visit[2] &&
                         tl[3] == m.cfg.napps();
    if (H != m.cfg.D || Hq != 4 * Hkv || D != 128 || dc["block_size"].i() != W || dc["selector_rank"].i() != 256 ||
        dc["selector_top_k"].i() != 16 || dc["conv_kernel_size"].i() != 2 || dc["conv_group_size"].i() != 16 || !taps_ok ||
        H % 256 || I % 256 || mask_id >= m.cfg.Vu) {
      fprintf(stderr, "inkling dflash: unsupported draft (hidden %d vs %d, heads %d/%d x %d, block %d, taps %s)\n", H,
              m.cfg.D, Hq, Hkv, D, (int)dc["block_size"].i(), taps_ok ? "ok" : "differ from the target's");
      exit(1);
    }
    G = H / 16;
    ring = window + kRingPad;
    ring8 = knob::on(KN::RING8);
    bits = knob::i(KN::INK_DFLASH_BITS) == 8 ? 8 : 16;
    fc = load_lin(ck, {"fc.weight"}, 4 * H);
    hidden_norm = b16(ck, "hidden_norm.weight");
    norm = b16(ck, "norm.weight");
    hproj = load_lin(ck, {"candidate_selector.hidden_projection.weight"}, H);
    pred_cb = b16(ck, "candidate_selector.predecessor_codebook");
    succ_cb = b16(ck, "candidate_selector.successor_codebook");
    for (int l = 0; l < nl; l++) {
      const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
      Lyr y;
      y.in_norm = b16(ck, p + "input_layernorm.weight");
      y.post_norm = b16(ck, p + "post_attention_layernorm.weight");
      y.q_norm = b16(ck, a + "q_norm.weight");
      y.k_norm = b16(ck, a + "k_norm.weight");
      y.base_attn = b16(ck, p + "attention_conv.base_kernel");
      y.base_mlp = b16(ck, p + "mlp_conv.base_kernel");
      y.kp_attn = load_lin(ck, {p + "attention_conv.kernel_projection.weight"}, H);
      y.kp_mlp = load_lin(ck, {p + "mlp_conv.kernel_projection.weight"}, H);
      y.qkv = load_lin(ck, {a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, H);
      y.kv = rows_of(y.qkv, Hq * D, 2 * Hkv * D);  // the context's k | v rows
      y.o = load_lin(ck, {a + "o_proj.weight"}, Hq * D);
      y.gu = load_lin(ck, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, H);
      y.down = load_lin(ck, {p + "mlp.down_proj.weight"}, I);
      Ls.push_back(y);
    }
    const int Vu = m.cfg.Vu;
    // A FV51MAC1 target (models/inkling/model.h, load_fv51) has no bf16 unembed, only its packed head: the drafter's
    // compacted head is decoded row by row from it, so the full-vocabulary head (INK_DVOCAB=0) is not available.
    if (!m.unembed.buf && knob::i(KN::INK_DVOCAB) <= 0) {
      fprintf(stderr, "inkling dflash: a FV51MAC1 target needs INK_DVOCAB > 0 (it has no bf16 unembed)\n");
      exit(1);
    }
    if (const int n = knob::i(KN::INK_DVOCAB); n > 0) {
      std::vector<int> ids(kInkDvocab, kInkDvocab + std::min(n, kInkDvocabN));
      for (int t = 199990; t < Vu; t++) ids.push_back(t);
      std::sort(ids.begin(), ids.end());
      ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
      ids.erase(std::remove_if(ids.begin(), ids.end(), [&](int t) { return t < 0 || t >= Vu; }), ids.end());
      Vd = (int)ids.size();
      dhead = m.c.alloc((size_t)Vd * H * 2);
      dmap = m.c.alloc((size_t)Vd * 4);
      for (int i = 0; i < Vd; i++) {
        if (m.unembed.buf)
          memcpy(dhead.ptr<char>() + (size_t)i * H * 2, m.unembed.ptr<char>() + (size_t)ids[i] * H * 2, (size_t)H * 2);
        else
          m.fv_decode_unembed_row(ids[i], dhead.ptr<uint16_t>() + (size_t)i * H);
        dmap.ptr<int>()[i] = ids[i];
      }
    }
    Vs = Vd ? Vd : Vu;
    alloc();
    mem_gib = (g.dev.currentAllocatedSize - mem0) / 1073741824.0;
    fprintf(stderr, "inkling dflash: %d layers, hidden %d, window %d, block %d, mask %d; %s rings (%.1f MB a slot); "
            "draft vocabulary %d of %d ids; %s linears; %.2f GiB\n", nl, H, window, W, mask_id, ring8 ? "8-bit" : "bf16",
            nl * 2 * slot_ring_bytes() / 1e6, Vs, Vu, bits == 8 ? "8-bit (<= 16 rows) + bf16" : "bf16", mem_gib);
  }

  void alloc() {
    auto& c = m.c;
    const int CT = m.max_tokens, BT = max_b * W, qkvw = (Hq + 2 * Hkv) * D;
    for (int l = 0; l < nl; l++) {
      kr.push_back(c.scratch((size_t)m.n_slots * slot_ring_bytes()));
      vr.push_back(c.scratch((size_t)m.n_slots * slot_ring_bytes()));
    }
    for (int s = 0; s < m.n_slots; s++) reset_slot(s);
    cx = c.scratch((size_t)CT * H * 2);
    cxn = c.scratch((size_t)CT * H * 2);
    ckv = c.scratch((size_t)CT * 2 * Hkv * D * 2);
    x = c.scratch((size_t)BT * H * 2); h = c.scratch((size_t)BT * H * 2); h2 = c.scratch((size_t)BT * H * 2);
    kp = c.scratch((size_t)BT * 4 * G * 2);
    qkv = c.scratch((size_t)BT * qkvw * 2);
    q = c.scratch((size_t)BT * Hq * D * 2); attn = c.scratch((size_t)BT * Hq * D * 2);
    ao = c.scratch((size_t)BT * H * 2);
    gu = c.scratch((size_t)BT * 2 * I * 2); act = c.scratch((size_t)BT * I * 2);
    xn = c.scratch((size_t)BT * H * 2);
    hp = c.scratch((size_t)BT * 256 * 2);
    dlog = c.scratch((size_t)BT * Vs * 2);
    cand = c.scratch((size_t)BT * 16 * 4); unary = c.scratch((size_t)BT * 16 * 4);
    cpart = c.scratch((size_t)BT * SH * 16 * 4); vpart = c.scratch((size_t)BT * SH * 16 * 4);
    splits = (window + W - 1 + kChunk - 1) / kChunk;
    part = c.scratch((size_t)max_b * Hkv * splits * W * 4 * (D + 2) * 4);
    auto ib = [&](size_t n) { return c.scratch(n * 4); };
    b_tok = ib(BT); b_pos = ib(BT); b_tseq = ib(BT); vtok = ib(BT);
    b_start = ib(max_b); b_len = ib(max_b); b_spec = ib(max_b); b_slot = ib(max_b); b_vstart = ib(max_b);
  }

  // Prefix-cache snapshots carry the slot's rings (K then V per layer), as DSpark's carry its rings, tags and Markov ring.
  void save_slot(int s, std::vector<char>& out) const override {
    const size_t rb = slot_ring_bytes();
    out.resize((size_t)nl * 2 * rb);
    for (int l = 0; l < nl; l++) {
      memcpy(out.data() + (size_t)(2 * l) * rb, kr[l].ptr<char>() + (size_t)s * rb, rb);
      memcpy(out.data() + (size_t)(2 * l + 1) * rb, vr[l].ptr<char>() + (size_t)s * rb, rb);
    }
  }
  void load_slot(int s, const std::vector<char>& in) override {
    const size_t rb = slot_ring_bytes();
    if (in.size() != (size_t)nl * 2 * rb) { reset_slot(s); return; }
    for (int l = 0; l < nl; l++) {
      memcpy(kr[l].ptr<char>() + (size_t)s * rb, in.data() + (size_t)(2 * l) * rb, rb);
      memcpy(vr[l].ptr<char>() + (size_t)s * rb, in.data() + (size_t)(2 * l + 1) * rb, rb);
    }
  }
  // A fresh slot's ring is rewritten (positions < P) by its prefill before any block reads it; zeroed for tidiness.
  void reset_slot(int s) override {
    const size_t rb = slot_ring_bytes();
    for (int l = 0; l < nl; l++) {
      memset(kr[l].ptr<char>() + (size_t)s * rb, 0, rb);
      memset(vr[l].ptr<char>() + (size_t)s * rb, 0, rb);
    }
  }

  void attach() {
    m.enable_taps();
    m.after_encode = [this](Enc& e) { ctx_update(e); };
  }

  void rmsn(Enc& e, const BufRef& X, const BufRef& w, const BufRef& Y, int rows) {
    InkDfRowA a{H, eps};
    e.k("ink_df_rmsnorm").buf(0, X).buf(1, w).buf(2, Y).args(3, a);
    e.groups(MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1));
  }
  void conv(Enc& e, const BufRef& in, const BufRef& base, int half_, const BufRef& out, const BufRef* res, int T) {
    InkDfConv a{H, G, 16, half_, 4 * G, res != nullptr};
    e.k("dyn_conv").buf(0, in).buf(1, kp).buf(2, base.at((size_t)half_ * 2 * H * 2)).buf(3, out).buf(4, res ? *res : in)
        .buf(5, b_tseq).buf(6, b_start).args(7, a);
    e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
  }

  // After every target step: every row's taps -> fc -> hidden_norm -> each layer's k / v into its slot's ring.
  void ctx_update(Enc& e) {
    const int T = m.T, kvw = 2 * Hkv * D;
    if (T <= 0) return;
    lin(e, m.taps, fc, cx, T);
    rmsn(e, cx, hidden_norm, cxn, T);
    InkDfQk qa{Hq, Hkv, D, ring, kvw, 0, eps, theta};
    for (int l = 0; l < nl; l++) {
      lin(e, cxn, Ls[l].kv, ckv, T);
      e.k(rk("draft_qk")).buf(0, ckv).buf(1, Ls[l].q_norm).buf(2, Ls[l].k_norm).buf(3, q).buf(4, kr[l]).buf(5, vr[l])
          .buf(6, m.rpos).buf(7, m.rseq).buf(8, m.sslot).args(9, qa);
      e.groups(MTLSizeMake(Hkv, T, 1), MTLSizeMake(D, 1, 1));
    }
  }

  void draft(const std::vector<int>& a, const std::vector<int>& p, const std::vector<int>& sl, int k,
             std::vector<std::vector<int>>& out) override {
    const int B = (int)a.size(), R = B * W, qkvw = (Hq + 2 * Hkv) * D;
    if (B > max_b) { fprintf(stderr, "inkling dflash: %d sequences > max %d\n", B, max_b); exit(1); }
    k = std::min(k, W - 1);
    for (int b = 0; b < B; b++) {
      b_start.ptr<int>()[b] = b * W;
      b_len.ptr<int>()[b] = W;
      b_spec.ptr<int>()[b] = W;
      b_slot.ptr<int>()[b] = sl[b];
      b_vstart.ptr<int>()[b] = b * W;
      for (int j = 0; j < W; j++) {
        b_tok.ptr<int>()[b * W + j] = j ? mask_id : a[b];
        b_pos.ptr<int>()[b * W + j] = p[b] + j;
        b_tseq.ptr<int>()[b * W + j] = b;
      }
    }
    m.c.run([&](Enc& e) {
      InkDfRowA ea{H, m.cfg.eps};
      e.k("ink_df_embed").buf(0, b_tok).buf(1, m.embed).buf(2, m.embed_norm).buf(3, x).args(4, ea);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1));
      InkDfQk qa{Hq, Hkv, D, ring, qkvw, 1, eps, theta};
      InkDfAttn aa{Hq, Hkv, D, ring, window, splits, kChunk, 1.f / std::sqrt((float)D), 1 << 20};
      for (int l = 0; l < nl; l++) {
        const Lyr& L = Ls[l];
        rmsn(e, x, L.in_norm, h, R);
        lin(e, h, L.kp_attn, kp, R);
        conv(e, h, L.base_attn, 0, h2, nullptr, R);
        lin(e, h2, L.qkv, qkv, R);
        e.k(rk("draft_qk")).buf(0, qkv).buf(1, L.q_norm).buf(2, L.k_norm).buf(3, q).buf(4, kr[l]).buf(5, vr[l])
            .buf(6, b_pos).buf(7, b_tseq).buf(8, b_slot).args(9, qa);
        e.groups(MTLSizeMake(Hq + Hkv, R, 1), MTLSizeMake(D, 1, 1));
        e.k(rk("draft_attn_mma8")).buf(0, q).buf(1, kr[l]).buf(2, vr[l]).buf(3, b_pos).buf(4, b_start).buf(5, b_len)
            .buf(6, b_slot).buf(7, part).args(8, aa);
        e.groups(MTLSizeMake(Hkv, B, splits), MTLSizeMake(32 * ((4 * W + 7) / 8), 1, 1));
        e.k("draft_attn_combine8").buf(0, part).buf(1, attn).buf(2, b_tseq).buf(3, b_start).args(4, aa);
        e.groups(MTLSizeMake(Hq, R, 1), MTLSizeMake(D, 1, 1));
        lin(e, attn, L.o, ao, R);
        conv(e, ao, L.base_attn, 1, x, &x, R);
        rmsn(e, x, L.post_norm, h, R);
        lin(e, h, L.kp_mlp, kp, R);
        conv(e, h, L.base_mlp, 0, h2, nullptr, R);
        lin(e, h2, L.gu, gu, R);
        e.k("ink_df_silu_mul").buf(0, gu).buf(1, act).args(2, I);
        e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
        lin(e, act, L.down, ao, R);
        conv(e, ao, L.base_mlp, 1, x, &x, R);
      }
      rmsn(e, x, norm, xn, R);
      m.lin(e, xn, Vd ? dhead : m.unembed, dlog, R, Vs, H);
      InkDfTop ta{Vs, SH, SH, 0, 0};
      e.k("row_top16_shard").buf(0, dlog).buf(1, cpart).buf(2, vpart).args(3, ta);
      e.groups(MTLSizeMake(SH, R, 1), MTLSizeMake(256, 1, 1));
      e.k("top16_merge").buf(0, cpart).buf(1, vpart).buf(2, cand).buf(3, unary).args(4, ta);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1));
      if (Vd) {
        const int n = R * 16;
        e.k("ink_df_map").buf(0, cand).buf(1, dmap).args(2, n);
        e.threads(MTLSizeMake(n, 1, 1), MTLSizeMake(256, 1, 1));
      }
      lin(e, xn, hproj, hp, R);
      e.k("draft_select").buf(0, cand).buf(1, unary).buf(2, hp).buf(3, pred_cb).buf(4, succ_cb).buf(5, b_start)
          .buf(6, b_len).buf(7, b_spec).buf(8, b_tok).buf(9, vtok).buf(10, b_vstart);
      e.groups(MTLSizeMake(B, 1, 1), MTLSizeMake(256, 1, 1));
    });
    out.assign(B, {});
    for (int b = 0; b < B; b++) out[b].assign(vtok.ptr<int>() + b * W + 1, vtok.ptr<int>() + b * W + 1 + k);
  }
};
