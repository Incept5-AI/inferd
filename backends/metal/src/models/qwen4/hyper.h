// Flash-Next (Qwen3.8-Flash-Next) hyper-connections and the per-layer n-gram embedding (PLE).
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline Layer::Hyper Qwen35::load_hyper(const Checkpoint& ck, const std::string& p, bool inject) {
  Layer::Hyper h;
  h.norm = load_zc(ck, p + "hc_norm.weight");
  // 8-bit even with Q4_NATIVE56 (the two-launch kernels read the widened 8-bit copy). FN_HC4 (4-bit weights kept
  // 4-bit) was withdrawn on 23 Nov: it moved chunk-1 bits on the real checkpoint for under 1% of a decode step.
  // No native-width copies (FN_NATIVE_HC, removed 28 Nov: slower, +0.6 ms at Studio FN 2k B=1): the widened 8-bit copy.
  // mlx-lm's Qwen4 conversion appends block_inject_weight's rows to input_mix_weight_down.
  const bool merged = inject && !ck.has(p + "block_inject_weight.weight");
  if (merged && ck.dim(p + "input_mix_weight_down.weight", 2, 0) != cfg.hc_low + cfg.hc) ck.reject(p + "input_mix_weight_down.weight", "no block_inject_weight and no merged inject rows");
  if (inject && !merged) h.dn = load_qlinear_any(g, ck, {p + "input_mix_weight_down", p + "block_inject_weight"}, 384, true, false, hc_nat);
  else h.dn = load_qlinear_any(g, ck, {p + "input_mix_weight_down"}, 384, true, false, hc_nat);
  h.up = load_qlinear_any(g, ck, {p + "input_mix_weight_up"}, 0, true, false, hc_nat);
  return h;
}

inline void Qwen35::hyper_pre(Enc& e, const Layer::Hyper& h, int T, bool inject, const BufRef& out) {
  lin.flush_split(e);
  if (!on("hyper")) { pend_for = nullptr; return; }  // SKIP=hyper: timing only
  const int H = cfg.hidden;
  if (hc2(h, T)) {  // two launches (kernels/model/qwen4.metal hc_nd, hc_um), with any pending injection folded in
    const bool pend = pend_for == &h;
    if (!pend) flush_inject(e);
    const int NR = cfg.hc_low + (inject ? cfg.hc : 0);
    const int xd = h.dn.flipped ? (h.dn.bits == 4 ? 8 : 0x80) : 0, xu = h.up.flipped ? (h.up.bits == 4 ? 8 : 0x80) : 0;
    struct { int H, hc, NR, pend, xr; float eps; } na{H, cfg.hc, NR, pend, xd, cfg.eps};
    // One output row a simdgroup (HC_RPS, removed 28 Nov: 2 / 4 rows ran the same bits +0.51 ms slower, fn-decode 25 Nov)
    char hn[16];
    snprintf(hn, sizeof hn, "hc_nd%d", h.dn.bits);
    // HC_NAT: the native-width copies (hc_ndn / hc_umn, byte-identical, half the weight bytes; unflipped only)
    const bool nat = hc_nat && h.dn.nat.buf && h.up.nat.buf && !xd && !xu;
    if (on("hcnd") && nat)
      e.k("hc_ndn").buf(0, hx).buf(1, pend ? pend_branch : hx).buf(2, injw).buf(3, h.norm)
          .buf(4, h.dn.nat).buf(5, h.dn.s).buf(6, h.dn.b).buf(7, hnorm).buf(8, hparts).args(9, na).buf(10, h.dn.segs).args(11, h.dn.nsegs);
    else if (on("hcnd"))  // SKIP=hcnd / hcum / mrouter / mgu / mdn: timing only
      e.k(hn).buf(0, hx).buf(1, pend ? pend_branch : hx).buf(2, injw).buf(3, h.norm)
          .buf(4, h.dn.wq).buf(5, h.dn.s).buf(6, h.dn.b).buf(7, hnorm).buf(8, hparts).args(9, na);
    if (on("hcnd")) e.groups(S3((NR + 7) / 8, cfg.hc, T), S3(256));
    struct { int H, hc, R, NR, pend, inject, xr; } ua{H, cfg.hc, cfg.hc_low, NR, pend, inject, xu};
    snprintf(hn, sizeof hn, "hc_um%d", h.up.bits);
    if (on("hcum") && nat) e.k("hc_umn").buf(0, hparts).buf(1, h.up.nat).buf(2, h.up.s).buf(3, h.up.b)
        .buf(4, hnorm).buf(5, out).buf(6, injw_alt).buf(7, hx).buf(8, pend ? pend_branch : hx).buf(9, injw).args(10, ua)
        .buf(11, h.up.segs).args(12, h.up.nsegs);
    else if (on("hcum")) e.k(hn).buf(0, hparts).buf(1, h.up.wq).buf(2, h.up.s).buf(3, h.up.b)
        .buf(4, hnorm).buf(5, out).buf(6, injw_alt).buf(7, hx).buf(8, pend ? pend_branch : hx).buf(9, injw).args(10, ua);
    if (on("hcum")) e.groups(S3((H + 7) / 8, T), S3(256));
    pend_for = nullptr;
    lin.a8_ready = false;
    if (inject) std::swap(injw, injw_alt);
    return;
  }
  struct { int H, hc, in_stride; float eps; } na{H, cfg.hc, cfg.hc * H, cfg.eps};
  if (pend_for == &h) {  // FN_INJ_NORM: the previous block's deferred injection and this norm in one pass
    pend_for = nullptr;
    static const bool injn_reg = knob::on(KN::HC_INJN_REG);  // pf082m: one read of the stream (same bits)
    e.k(injn_reg && H <= 4096 ? "hc_inject_norm_r" : "hc_inject_norm").buf(0, hx).buf(1, pend_branch).buf(2, injw).buf(3, h.norm).buf(4, hnorm).args(5, na);
  } else {
    flush_inject(e);
    e.k("hc_norm").buf(0, hx).buf(1, h.norm).buf(2, hnorm).args(3, na);
  }
  e.groups(S3(cfg.hc, T), S3(1024));
  lin.a8_ready = false;
  gemm(e, hnorm, h.dn, hlow, T, 0);
  lin.flush_split(e);
  struct { int R, hc, stride, inject; } aa{cfg.hc_low, cfg.hc, h.dn.N, inject};
  e.k("hc_act").buf(0, hlow).buf(1, hmix).buf(2, injw).args(3, aa);
  e.threads(S3(cfg.hc_low + cfg.hc, T), S3(64));
  static const int fuse_up = knob::i(KN::HC_FUSE_UP);  // rows up to which to fuse (B16 is slower fused)
  if (T <= fuse_up && (h.up.bits == 4 || h.up.bits == 8)) {  // up GEMV + stream mix in one kernel (decode)
    struct { int H, hc, K, xr; } ua{H, cfg.hc, h.up.K, h.up.flipped ? (h.up.bits == 4 ? 0x88 : 0x80) : 0};
    e.k(h.up.bits == 4 ? "hc_up_mix4" : "hc_up_mix8").buf(0, hmix).buf(1, h.up.wq).buf(2, h.up.s).buf(3, h.up.b)
        .buf(4, hnorm).buf(5, out).args(6, ua);
    e.groups(S3((H + 7) / 8, T), S3(256));
    return;
  }
  gemm(e, hmix, h.up, hup, T, 0);
  lin.flush_split(e);
  struct { int H, hc; } ma{H, cfg.hc};
  e.k("hc_mix").buf(0, hup).buf(1, hnorm).buf(2, out).args(3, ma);
  e.threads(S3(H, T), S3(256));
}

inline bool Qwen35::hc2(const Layer::Hyper& h, int T) const {
  return cfg.qwen4 && T <= std::min(hc_v2, 8) && cfg.hc == 4 && cfg.hidden % 256 == 0 && cfg.hidden <= 4096 &&
         cfg.hidden / 256 <= (cfg.hc_low + 7) / 8 && cfg.hc_low % 64 == 0 && cfg.hc_low <= 1024 &&
         (h.dn.bits == 4 || h.dn.bits == 8) && (h.up.bits == 4 || h.up.bits == 8) && h.dn.K == cfg.hc * cfg.hidden &&
         h.dn.N >= cfg.hc_low + cfg.hc && h.up.K == cfg.hc_low;
}

inline void Qwen35::flush_inject(Enc& e) {
  if (!pend_for) return;
  pend_for = nullptr;
  struct { int H, hc; } ma{cfg.hidden, cfg.hc};
  e.k("hc_inject").buf(0, hx).buf(1, pend_branch).buf(2, injw).args(3, ma);
  e.threads(S3(cfg.hidden, (int)pend_rows), S3(256));
}

inline void Qwen35::hyper_inject(Enc& e, const BufRef& branch, int T, const Layer::Hyper* next) {
  lin.flush_split(e);
  if (!on("hyper")) return;
  flush_inject(e);
  // Larger steps (prefill): defer into the next hyper-connection's hc_inject_norm (FN_INJ_NORM, default on;
  // bit-identical, one read of the streams fewer per block)
  if (next && (hc2(*next, T) || (fn_inj_norm && !hc2(*next, T)))) {
    pend_for = next;
    pend_branch = branch;
    pend_rows = T;
    return;
  }
  struct { int H, hc; } ma{cfg.hidden, cfg.hc};
  e.k("hc_inject").buf(0, hx).buf(1, branch).buf(2, injw).args(3, ma);
  e.threads(S3(cfg.hidden, T), S3(256));
}

inline void Qwen35::encode_ple(Enc& e, const Layer& ly, int T, int S) {
  flush_inject(e);
  if (!on("ple")) return;
  const int H = cfg.hidden, HH = cfg.hc * H;
  struct { int heads, W, rows_per_part, bits; } ga{ngram.heads, ple_table.W, ple_table.rows_per_part, ple_table.bits};
  auto& t = ple_table;
  const bool host_ple = t.on_ssd();
  const BufRef emb = host_ple ? ple_host_emb() : ple_emb;
  if (!host_ple) {
    e.k("ple_gather").buf(0, t.w[0]).buf(1, t.w[1]).buf(2, t.w[2]).buf(3, t.w[3]).buf(4, t.s[0]).buf(5, t.s[1])
        .buf(6, t.s[2]).buf(7, t.s[3]).buf(8, t.b[0]).buf(9, t.b[1]).buf(10, t.b[2]).buf(11, t.b[3])
        .buf(12, ple_ids_buf).buf(13, ple_emb).args(14, ga);
    e.threads(S3(t.W, ngram.heads, T), S3(32, 8, 1));
  }
  lin.a8_ready = false;
  gemm(e, emb, ly.ple_kv, ple_kvout, T, 0);
  lin.flush_split(e);
  struct { int H, hc, in_stride; float eps; } nk{H, cfg.hc, HH + H, cfg.eps}, nq{H, cfg.hc, HH, cfg.eps};
  e.k("hc_norm").buf(0, ple_kvout).buf(1, ly.ple_nk).buf(2, ple_k).args(3, nk);
  e.groups(S3(cfg.hc, T), S3(1024));
  if (dbg_ple) {  // PLE_DUMP (decode_test): hx as the PLE layer reads it
    const uint32_t nv = (uint32_t)((size_t)T * HH * 2 / 16);
    e.k("copy_u4").buf(0, hx).buf(1, dbg_hx).args(2, nv);
    e.threads(S3(nv), S3(256));
  }
  e.k("hc_norm").buf(0, hx).buf(1, ly.ple_nq).buf(2, hnorm).args(3, nq);
  e.groups(S3(cfg.hc, T), S3(1024));
  if (dbg_ple) {  // ... and the normed queries
    const uint32_t nv = (uint32_t)((size_t)T * HH * 2 / 16);
    e.k("copy_u4").buf(0, hnorm).buf(1, dbg_q).args(2, nv);
    e.threads(S3(nv), S3(256));
  }
  struct { int H, hc, kv_stride, val_off; } pg{H, cfg.hc, HH + H, HH};
  e.k("ple_gate").buf(0, ple_k).buf(1, hnorm).buf(2, ple_kvout).buf(3, ple_gv).args(4, pg);
  e.groups(S3(cfg.hc, T), S3(1024));
  e.k("hc_norm").buf(0, ple_gv).buf(1, ly.ple_nc).buf(2, hnorm).args(3, nq);
  e.groups(S3(cfg.hc, T), S3(1024));
  // Verify steps keep speculative sequences' conv history and tape the conv inputs; ple_conv_replay advances the
  // history over the committed rows once acceptance is known (like gdn_conv / gdn_conv_replay).
  struct { int C, K, D, verify, ms; } pc{HH, 4, 3, verify && ple_tape.buf ? 1 : 0, ms_dst >= 0 || ms_n > 0 ? 1 : 0};  // ms: MID_SNAP
  // PLE_CONV_PF (gap-prefill): steps of >= that many rows run the conv one thread per (channel, row) (ple_pf.metal: the
  // same expressions, the same bits), then the MID_SNAP history and the slots' histories (read the old ones first)
  static const int ple_pf = knob::i(KN::PLE_CONV_PF);
  if (ple_pf > 0 && T >= ple_pf) {
    e.k("ple_conv_pf").buf(0, hnorm).buf(1, ple_gv).buf(2, ly.ple_conv).buf(3, ple_state).buf(4, hx).buf(5, io.slot)
        .buf(6, io.seq_start).buf(7, io.tseq).args(8, pc).buf(9, pc.verify ? ple_tape : hnorm);
    e.threads(S3(HH, T), S3(256));
    struct { int C, K, D, verify, mode; } ps{HH, 4, 3, pc.verify, 1};
    if (pc.ms) {
      e.k("ple_conv_pf_state").buf(0, hnorm).buf(3, ple_state).buf(5, io.slot).buf(6, io.seq_start).buf(7, io.seq_len)
          .args(8, ps).buf(10, io.spec).buf(11, ms_n > 0 ? ms2_at(0) : ms_tab);
      e.threads(S3(HH, S), S3(256));
    }
    ps.mode = 0;
    e.k("ple_conv_pf_state").buf(0, hnorm).buf(3, ple_state).buf(5, io.slot).buf(6, io.seq_start).buf(7, io.seq_len)
        .args(8, ps).buf(10, io.spec).buf(11, ms_n > 0 ? ms2_at(0) : ms_tab);
    e.threads(S3(HH, S), S3(256));
    return;
  }
  e.k("ple_conv").buf(0, hnorm).buf(1, ple_gv).buf(2, ly.ple_conv).buf(3, ple_state).buf(4, hx).buf(5, io.slot)
      .buf(6, io.seq_start).buf(7, io.seq_len).args(8, pc).buf(9, pc.verify ? ple_tape : hnorm).buf(10, io.spec)
      .buf(11, ms_n > 0 ? ms2_at(0) : ms_tab);
  e.threads(S3(HH, S), S3(256));
}
