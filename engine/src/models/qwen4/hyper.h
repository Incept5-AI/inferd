// Flash-Next (Qwen3.8-Flash-Next) hyper-connections and the per-layer n-gram embedding (PLE).
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline Layer::Hyper Qwen35::load_hyper(const Checkpoint& ck, const std::string& p, bool inject) {
  Layer::Hyper h;
  h.norm = ck.load(g, p + "hc_norm.weight");
  // 8-bit even with Q4_NATIVE56 (the two-launch kernels read 4/8-bit). FN_HC4 (fn-decode 22 Nov): a weight whose parts
  // are all 4-bit keeps 4 bits (load_qlinear_any's keep), ~60% of the oQ4e hyper weights; hc_dot8<4> gives the widened
  // copy's bits, so the hyper outputs are unchanged and the step reads ~0.2 GiB less.
  static const bool nhc = knob::i(KN::FN_NATIVE_HC) != 0;  // native copies for hc_ndn / hc_umn (off: slower)
  static const bool hc4 = knob::i(KN::FN_HC4) != 0 && !nhc;
  if (inject) h.dn = load_qlinear_any(g, ck, {p + "input_mix_weight_down", p + "block_inject_weight"}, 384, !hc4, hc4, nhc);
  else h.dn = load_qlinear_any(g, ck, {p + "input_mix_weight_down"}, 384, !hc4, hc4, nhc);
  h.up = load_qlinear_any(g, ck, {p + "input_mix_weight_up"}, 0, !hc4, hc4, nhc);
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
    const bool nat = h.dn.nsegs && h.up.nsegs && h.dn.bits == 8 && h.up.bits == 8;  // FN_NATIVE_DEC (byte-identical)
    // HC_RPS (fn-decode 22 Nov): output rows per simdgroup in hc_nd / hc_um (byte-identical); hc_nd's threadgroups
    // must still cover every 256-wide strip of the normalised stream
    static const int rps0 = knob::i(KN::HC_RPS);
    const int rps = (rps0 == 2 || rps0 == 4) && !nat && H / 256 <= (NR + 8 * rps0 - 1) / (8 * rps0) ? rps0 : 1;
    char hn[16];
    if (rps > 1) snprintf(hn, sizeof hn, "hc_nd%d_r%d", h.dn.bits, rps);
    else snprintf(hn, sizeof hn, "hc_nd%d", h.dn.bits);
    if (on("hcnd") && nat) {
      e.k("hc_ndn").buf(0, hx).buf(1, pend ? pend_branch : hx).buf(2, injw).buf(3, h.norm)
          .buf(4, h.dn.nat).buf(5, h.dn.s).buf(6, h.dn.b).buf(7, hnorm).buf(8, hparts).args(9, na).buf(10, h.dn.segs)
          .args(11, h.dn.nsegs);
    } else
    if (on("hcnd"))  // SKIP=hcnd / hcum / mrouter / mgu / mdn: timing only
    e.k(hn).buf(0, hx).buf(1, pend ? pend_branch : hx).buf(2, injw).buf(3, h.norm)
        .buf(4, h.dn.wq).buf(5, h.dn.s).buf(6, h.dn.b).buf(7, hnorm).buf(8, hparts).args(9, na);
    if (on("hcnd")) e.groups(S3((NR + 8 * rps - 1) / (8 * rps), cfg.hc, T), S3(256));
    struct { int H, hc, R, NR, pend, inject, xr; } ua{H, cfg.hc, cfg.hc_low, NR, pend, inject, xu};
    if (on("hcum") && nat) e.k("hc_umn").buf(0, hparts).buf(1, h.up.nat).buf(2, h.up.s).buf(3, h.up.b)
        .buf(4, hnorm).buf(5, out).buf(6, injw_alt).buf(7, hx).buf(8, pend ? pend_branch : hx).buf(9, injw).args(10, ua)
        .buf(11, h.up.segs).args(12, h.up.nsegs);
    else
    if (rps > 1) snprintf(hn, sizeof hn, "hc_um%d_r%d", h.up.bits, rps);
    else snprintf(hn, sizeof hn, "hc_um%d", h.up.bits);
    if (on("hcum")) e.k(hn).buf(0, hparts).buf(1, h.up.wq).buf(2, h.up.s).buf(3, h.up.b)
        .buf(4, hnorm).buf(5, out).buf(6, injw_alt).buf(7, hx).buf(8, pend ? pend_branch : hx).buf(9, injw).args(10, ua);
    if (on("hcum")) e.groups(S3((H + 8 * rps - 1) / (8 * rps), T), S3(256));
    pend_for = nullptr;
    lin.a8_ready = false;
    if (inject) std::swap(injw, injw_alt);
    return;
  }
  struct { int H, hc, in_stride; float eps; } na{H, cfg.hc, cfg.hc * H, cfg.eps};
  if (pend_for == &h) {  // FN_INJ_NORM: the previous block's deferred injection and this norm in one pass
    pend_for = nullptr;
    e.k("hc_inject_norm").buf(0, hx).buf(1, pend_branch).buf(2, injw).buf(3, h.norm).buf(4, hnorm).args(5, na);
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
  struct { int heads, W, rows_per_part; } ga{ngram.heads, ple_table.W, ple_table.rows_per_part};
  auto& t = ple_table;
  e.k("ple_gather").buf(0, t.w[0]).buf(1, t.w[1]).buf(2, t.w[2]).buf(3, t.w[3]).buf(4, t.s[0]).buf(5, t.s[1])
      .buf(6, t.s[2]).buf(7, t.s[3]).buf(8, t.b[0]).buf(9, t.b[1]).buf(10, t.b[2]).buf(11, t.b[3])
      .buf(12, ple_ids_buf).buf(13, ple_emb).args(14, ga);
  e.threads(S3(t.W, ngram.heads, T), S3(32, 8, 1));
  lin.a8_ready = false;
  gemm(e, ple_emb, ly.ple_kv, ple_kvout, T, 0);
  lin.flush_split(e);
  struct { int H, hc, in_stride; float eps; } nk{H, cfg.hc, HH + H, cfg.eps}, nq{H, cfg.hc, HH, cfg.eps};
  e.k("hc_norm").buf(0, ple_kvout).buf(1, ly.ple_nk).buf(2, ple_k).args(3, nk);
  e.groups(S3(cfg.hc, T), S3(1024));
  e.k("hc_norm").buf(0, hx).buf(1, ly.ple_nq).buf(2, hnorm).args(3, nq);
  e.groups(S3(cfg.hc, T), S3(1024));
  struct { int H, hc, kv_stride, val_off; } pg{H, cfg.hc, HH + H, HH};
  e.k("ple_gate").buf(0, ple_k).buf(1, hnorm).buf(2, ple_kvout).buf(3, ple_gv).args(4, pg);
  e.groups(S3(cfg.hc, T), S3(1024));
  e.k("hc_norm").buf(0, ple_gv).buf(1, ly.ple_nc).buf(2, hnorm).args(3, nq);
  e.groups(S3(cfg.hc, T), S3(1024));
  // Verify steps keep speculative sequences' conv history and tape the conv inputs; ple_conv_replay advances the
  // history over the committed rows once acceptance is known (like gdn_conv / gdn_conv_replay).
  struct { int C, K, D, verify, ms; } pc{HH, 4, 3, verify && ple_tape.buf ? 1 : 0, ms_dst >= 0 ? 1 : 0};  // ms: MID_SNAP
  e.k("ple_conv").buf(0, hnorm).buf(1, ple_gv).buf(2, ly.ple_conv).buf(3, ple_state).buf(4, hx).buf(5, io.slot)
      .buf(6, io.seq_start).buf(7, io.seq_len).args(8, pc).buf(9, pc.verify ? ple_tape : hnorm).buf(10, io.spec).buf(11, ms_tab);
  e.threads(S3(HH, S), S3(256));
}
