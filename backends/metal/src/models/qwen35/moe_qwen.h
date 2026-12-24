// Qwen MoE (Qwen3.5/3.6 MoE, Flash-Next): router, routed experts, shared expert.
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline MoeW Qwen35::load_router16(const Checkpoint& ck, const std::string& p) {
  std::vector<uint16_t> rows;
  append_bf16_rows(ck, p + "gate", rows, cfg.hidden);
  append_bf16_rows(ck, p + "shared_expert_gate", rows, cfg.hidden);
  MoeW m;
  m.E = 1, m.K = cfg.hidden, m.bits = 16, m.N = (int)(rows.size() / cfg.hidden);
  m.wq = g.alloc(rows.size() * 2);
  memcpy(m.wq.ptr<char>(), rows.data(), rows.size() * 2);
  m.s = m.wq;
  m.b = m.wq;
  return m;
}

inline void Qwen35::moe_mv(Enc& e, const BufRef& in, const MoeW& W, const BufRef& out, int R, int div, bool use_idx, bool outf) {
  struct { int N, K, div, use_idx; } a{W.N, W.K, div, use_idx};
  e.k(lin.pso(20, {W.bits, outf}, [&] {
    char nm[16];
    snprintf(nm, sizeof nm, "moe_qmv%d%s", W.bits, outf ? "f" : "");
    return lin.named(nm);
  })).buf(0, in).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, ridx).buf(5, out).args(6, a);
  e.groups(S3((W.N + 7) / 8, R), S3(256));
}

// MOE_FOLD's conditions (encode_moe): moe_gu2f routes inside the gate/up launch and takes every row on its own
// threadgroups, so it has no row limit of its own.
inline bool Qwen35::moe_fold_ok(const Layer& ly, int T) const {
  static const int rps0 = knob::i(KN::MOE_RPS);
  return T <= moe_fold && !moe_stats && (rps0 == 1 || rps0 == 2 || rps0 == 4) && ly.egu.bits == 4 &&
         cfg.moe_inter % (8 * rps0) == 0 && cfg.experts <= 512 && cfg.topk <= 16;
}

inline bool Qwen35::moe2(const Layer& ly, int T) const {
  // Steps of 9 .. 16 rows (2026-12-06) stay here only when every launch is per row: the fold (moe_gu2f, no plan), the
  // per-row bf16 router (moe_router16r, encode_moe) and the down kernels (moe_dn2 / moe_dn2r / moe_dn2b, row = tg.y).
  // The other kernels of this path hold 8 rows: moe_router16, moe_router8, moe_plan and moe_gu2.
  const bool wide = T > 8 && T <= moe_act2_rows && moe_fold_ok(ly, T) && ly.router.bits == 16;
  return T <= std::min(moe_v2, wide ? 16 : 8) && moe_act2.buf && (cfg.qwen4 ? ly.router.bits == 16 : ly.router.bits == 8) &&
         cfg.topk <= 16 &&
         cfg.experts <= 512 && (ly.egu.bits == 4 || (ly.egu.bits == 8 && moe2_e8)) && (ly.edown.bits == 4 || (ly.edown.bits == 8 && moe2_e8)) && (ly.gate_up.bits == 4 || ly.gate_up.bits == 8) &&
         (ly.down.bits == 4 || ly.down.bits == 8) && cfg.inter == cfg.moe_inter && cfg.moe_inter % 64 == 0 &&
         cfg.hidden % 64 == 0 && cfg.moe_inter % 128 == 0 && ly.router.N <= cfg.experts + 1;
}

inline void Qwen35::gqmm(Enc& e, const BufRef& A0, const MoeW& W, const BufRef& C, int R, const BufRef* perm, int pdiv) {
  // perm (GG_NOGATHER, pf082m): A0 holds the token rows and sorted row r reads token perm[r] / pdiv, as moe_gather
  // would have copied it. Kernels that cannot read rows in place get the gather here, so every caller stays correct.
  BufRef A = A0;
  const auto gather_here = [&] {
    if (!perm) return;
    struct { int K, div; } ga{W.K, pdiv};
    e.k("moe_gather").buf(0, A0).buf(1, *perm).buf(2, mxs).args(3, ga);
    e.threads(S3(W.K, R), S3(256));
    A = mxs;
    perm = nullptr;
  };
  if (!W.gt) gather_here();
  if (W.gt) {  // GGUF_NATIVE: kernels/moe/moe_gg.metal gg_gqmm (any GPU: fp32 simdgroup matrices)
    if (W.N % 32 || W.K % 64) { fprintf(stderr, "GGUF_NATIVE: gathered GEMM needs N %% 32 == 0 and K %% 64 == 0\n"); exit(1); }
    struct { int R, N, K, E, rb, div; } a{R, W.N, W.K, W.E, (int)W.rb, 0};
    char nm[40];
    static const int nax_mode = knob::i(KN::GGUF_NATIVE_NAX);
    if (!gg_tiles.buf) { fprintf(stderr, "GGUF_NATIVE: no tile list (the knob was off when the model was built)\n"); exit(1); }
    const bool nax = g.nax && nax_mode && W.N % 64 == 0 && W.K % 128 == 0;
    const int per = R / std::max(W.E, 1);  // mean rows an expert
    // Auto (q4opt, 19 Dec): 32-row tiles from 4 rows an expert (before: 64 from 16). An M6 GPU, Qwen4-35B shapes, a
    // 1,024-token step (8,192 routed rows, ~32 an expert), random blocks, ms a launch: IQ4_XS gate/up 64-row 8.27, 32-row
    // 7.48; Q4_K down 4.98 / 4.19 (the 64-row tiles run half empty); every tile shape writes the same bytes (scratch qbench).
    // NVFP4 stacks (types 100 / 101: Basalt packs, nvfp4-mac) keep the 0.8.0 rule: their tile shapes were not byte-compared.
    // pf082m (21 Dec): GGUF types take 64-row tiles again from 64 rows an expert (2,048-row prefill steps and up): M6,
    // IQ4_XS, engine prefill at 2,048-row steps 1,430 -> 1,489 tok/s at 4k (pfe3-q4-m62-c2048); 1,024-row steps (~32 an
    // expert) keep 32-row tiles.
    const bool q4o = W.gt < 100;
    int tm = !nax ? 32 : nax_mode == 16 || nax_mode == 32 || nax_mode == 64 ? nax_mode : per >= (q4o ? 64 : 16) ? 64 : per >= 4 ? 32 : 16;
    // GG_LIVE64 (pf082m, experiment): 64-row tiles from GG_LIVE64 rows an expert on the mean, whatever GGUF_NATIVE_NAX
    // says, with live-row dispatch inside (a tile of <= 32 live rows multiplies 32): each expert's weights read once for
    // up to 64 rows instead of once a 32-row tile. Same per-output arithmetic (every tile shape writes the same bytes).
    static const int gg_l64 = knob::i(KN::GG_LIVE64);
    if (nax && q4o && gg_l64 > 0 && per >= gg_l64 && tm == 32) tm = 64;
    // GG_LIVE128 (pf082m, experiment): 128-row tiles (128-wide, live ladder 16 / 32 / 64 / 128) from this many rows an
    // expert on the mean, for the 32-value-run types (Q4_K / Q5_K / IQ4_XS): 2,048-row steps (~64 an expert) put many
    // experts over 64 rows, which 64-row tiles read twice
    static const int gg_l128 = knob::i(KN::GG_LIVE128);
    if (nax && gg_l128 > 0 && per >= gg_l128 && tm == 64 && (W.gt == 12 || W.gt == 13 || W.gt == 23) && W.N % 128 == 0 &&
        knob::i(KN::GGUF_NAX_TILE) != 0 && knob::on(KN::GGUF_NAX_REG) && knob::on(KN::GG_LIVE) && !knob::i(KN::GG_WH) && !knob::i(KN::GG_A8) &&
        !knob::on(KN::GG_DEC_OLD) && !knob::i(KN::GG_DIAG))
      tm = 128;
    struct { int R, E, TM; } ta{R, W.E, tm};
    e.k("gg_tiles").buf(0, moffs).buf(1, gg_tiles).args(2, ta);  // (expert, row tile) list, once per launch
    e.threads(S3(1), S3(1));
    if (nax) {  // kernels/moe/moe_gg_nax.metal: TM x 64 tiles on matmul2d (GGUF_NAX_TILE 1: TM x 128 on 8 simdgroups)
      static const int wide_k = knob::i(KN::GGUF_NAX_TILE);
      // the 128-wide tiles exist for 32- and 64-row tiles only (moe_gg_nax.metal GG_GQMM_NAXW): a 16-row step keeps 64
      // (q4opt, 19 Dec: GGUF_NAX_TILE=1 aborted "no kernel gg_gqmm_nax_23_m16_n128" on the M6's mid-size steps)
      // GGUF_NAX_TILE 2 (auto, q4opt): 128-wide on 8 simdgroups for Q4_K / Q5_K / IQ4_XS (32-value runs; the same M6
      // runs, with GGUF_NAX_REG: IQ4_XS 32-row 7.21 -> 6.73, Q4_K 3.90 -> 3.58, Q5_K 8.34 -> 7.81 ms), 64-wide for the rest
      // (Q6_K 4.27 vs 4.73, Q8_0 3.44 vs 3.80). Same bytes as every other shape.
      const bool wide_auto = W.gt == 12 || W.gt == 13 || W.gt == 23;
      const bool wide = (wide_k == 1 || (wide_k == 2 && wide_auto)) && tm >= 32 && W.N % 128 == 0 && W.K % 64 == 0;
      static const bool reg_k = knob::on(KN::GGUF_NAX_REG);  // q4opt: register-resident epilogue indices (same bits)
      const bool reg = reg_k && (q4o || knob::user_set(KN::GGUF_NAX_REG));
      // GG_A8 (lane pf082m, Approx, opt-in): int8 activations (one scale per row per 32 values, quantised while staged)
      // x the GGUF codes on the integer tensor path, for launches of >= GG_A8 gathered rows (prefill); `fast` only after D10
      static const int gg_a8 = knob::i(KN::GG_A8);
      const bool a8 = gg_a8 > 0 && R >= gg_a8 && q4o;
      // GG_WH (lane pf082m, experiment, Approx until D10): the weights dequantised to half while staged (scales folded in),
      // one matmul per K slice and no per-run epilogue, for launches of >= GG_WH gathered rows (Splash's staged tile)
      static const int gg_wh = knob::i(KN::GG_WH);
      static const bool gg_old = knob::on(KN::GG_DEC_OLD);  // A/B only: the pre-pf082m decode (same bits)
      // GG_LIVE (pf082m, exact candidate: byte-compare): a 32-row tile holding <= 16 live rows runs as a 16-row matmul
      // (Splash's moe_live_rows); GG_DIAG (timing only): 1 = decode only the first K slice's weights, 2 = no matmuls
      static const bool gg_live = knob::on(KN::GG_LIVE);
      static const int gg_diag = knob::i(KN::GG_DIAG);
      static const bool gg_pf = knob::on(KN::GG_PF);  // pf082m: next K slice's raw bytes loaded during the matmuls (same bits)
      const bool wh = gg_wh > 0 && R >= gg_wh && q4o && !a8 && (W.gt == 12 || W.gt == 13);  // Q4_K / Q5_K only: the b-term types it speeds up
      // GG_SG (pf082m, experiment): per-simdgroup staged tiles, 4 x 32 columns a threadgroup (moe_gg_nax.metal gg_gqmm_sg)
      static const bool gg_sg = knob::on(KN::GG_SG);
      const bool sgk = gg_sg && !wh && !a8 && !gg_old && !gg_diag && (tm == 16 || tm == 32) && W.N % 128 == 0 && W.K % 64 == 0 &&
                       (W.gt == 8 || W.gt == 12 || W.gt == 13 || W.gt == 14 || W.gt == 23);
      if (sgk) {
        gather_here();
        snprintf(nm, sizeof nm, "gg_gqmm_sg_%u_m%d", W.gt, tm);
        e.k(nm).buf(0, A).buf(1, W.wq).buf(4, gg_tiles).buf(5, C).args(6, a);
        e.groups(S3(W.N / 128, (R + tm - 1) / tm + std::min(W.E, R)), S3(128));
        return;
      }
      if (perm) a.div = pdiv;  // rows read in place: buffer 3 is the row map
      snprintf(nm, sizeof nm, "gg_gqmm_nax_%u_m%d%s%s", W.gt, tm, wide ? "_n128" : "", wh ? "_wh" : a8 ? "_a8" : reg ? (gg_old ? "_rold" : tm == 32 && gg_diag ? (gg_diag == 1 ? "_d1" : "_d2") : tm == 32 && gg_pf ? (gg_live ? "_rlp" : "_rp") : (tm == 32 || tm == 128 || (tm == 64 && gg_l64 > 0)) && gg_live ? "_rl" : "_r") : "");
      e.k(nm).buf(0, A).buf(1, W.wq).buf(3, perm ? *perm : gg_tiles).buf(4, gg_tiles).buf(5, C).args(6, a);
      if (W.nvs.buf) e.buf(2, W.nvs);  // NVFP4 type 101: the weight_scale_2 table
      e.groups(S3(W.N / (wide ? 128 : 64), (R + tm - 1) / tm + std::min(W.E, R)), S3(wide ? 256 : 128));
      return;
    }
    gather_here();
    snprintf(nm, sizeof nm, "gg_gqmm_%u", W.gt);
    e.k(nm).buf(0, A).buf(1, W.wq).buf(4, gg_tiles).buf(5, C).args(6, a);
    if (W.nvs.buf) e.buf(2, W.nvs);
    e.groups(S3(W.N / 32, (R + 31) / 32 + std::min(W.E, R)), S3(128));
    return;
  }
  if (!g.nax) {  // M1-M4: the NAX gathered qmm is wrong there (src/ops/gather.h)
    gqmm_sg(g, e, A, W.wq, W.s, W.b, moffs, C, R, W.N, W.K, W.E, W.bits);
    return;
  }
  int bm = R / cfg.experts >= 16 ? 64 : 16;  // rows per expert on average
  if (cfg.qwen4 && fn_gqmm_bm) bm = fn_gqmm_bm;  // FN_GQMM_BM (16 / 64): Flash-Next prefill experiments
  // FN_GQMM_SFX is fixed for the process, so (bits, bm, alignment) is the whole key.
  e.k(lin.pso(21, {W.bits, bm, W.N % 64 == 0, W.K % 64 == 0}, [&] {
        char nm[40];
        snprintf(nm, sizeof nm, "mlx_gqmm_b%d_bm%d%s", W.bits, bm, cfg.qwen4 && fn_gqmm_sfx ? fn_gqmm_sfx : "");
        return lin.fc(nm, {{40, false}, {200, false}, {201, W.N % 64 == 0}, {202, W.K % 64 == 0}});
      }))
      .buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, moffs).buf(5, C).args(6, R).args(7, W.N).args(8, W.K)
      .args(9, W.E);
  const int tiles = (R + bm - 1) / bm + std::min(W.E, R);
  int tgs = bm == 64 ? 128 : 64;
  if (cfg.qwen4 && fn_gqmm_bm) {  // kernels/moe/fnp_gather.metal shapes: WM x WN simdgroups
    const std::string sx = fn_gqmm_sfx ? fn_gqmm_sfx : "";
    tgs = bm == 128 || sx == "_n4" ? 256 : sx == "_w2" ? 128 : bm == 32 ? 64 : tgs;
  }
  e.groups(S3((W.N + 63) / 64, tiles), S3(tgs));
}

// MOE_OGQ (fn-decode §42): oMLX 0.8.2's sorted gathered qmm (kernels/moe/omg_gather.metal) for the routed experts of
// a sorted step. Affine 4-bit group-64 experts with K and N multiples of 64 on a NAX GPU, E <= 1024 (moe_sort's limit).
inline bool Qwen35::ogq_ok(const Layer& ly) const {
  const bool b4 = ly.egu.bits == 4 && ly.edown.bits == 4;
  // 8-bit experts: on by default for Qwen4 (logits md5 checked identical), opt-in (MOE_OGQ8=1) for other MoE models
  const bool og8 = knob::user_set(KN::MOE_OGQ8) ? knob::i(KN::MOE_OGQ8) != 0 : cfg.qwen4;
  const bool b8 = ly.egu.bits == 8 && ly.edown.bits == 8 && og8;
  // MOE_OGQ_MIX (Qwen4): 4-bit gate/up with 8-bit down or the reverse; each projection takes its own width's omg_gqmm
  const bool mix_on = knob::i(KN::MOE_OGQ_MIX) == 1;  // 2 / 3: one projection only (encode_moe), diagnostic
  const bool w48 = (ly.egu.bits == 4 || ly.egu.bits == 8) && (ly.edown.bits == 4 || ly.edown.bits == 8);
  const bool mix = mix_on && cfg.qwen4 && og8 && w48 && ly.egu.bits != ly.edown.bits;
  return moe_ogq > 0 && g.nax && ogq_rmap.buf && cfg.experts <= 1024 && (b4 || b8 || mix) &&
         ly.egu.K % 64 == 0 && ly.egu.N % 64 == 0 && ly.edown.K % 64 == 0 && ly.edown.N % 64 == 0 &&
         ly.egu.N == 2 * ly.edown.K;
}

// One projection: the tile list (cut from moe_sort's offsets; epi 2 also writes the sorted row -> token row map), then
// the matmul. which: 0 gate/up, 1 down (own tile list). epi: 0 plain [R, N]; 1 silu(gate) * up of the [gate; up] rows,
// [R, N / 2], A sorted; 2 as 1 with A the T token rows read through the row map. Plan: oMLX's _plan (mean rows per
// expert and K; measured by oMLX on M5 Ultra).
inline void Qwen35::ogq(Enc& e, const BufRef& A, const MoeW& W, const BufRef& C, int R, int T, int which, int epi) {
  (void)T;
  const int K = W.K, N = W.N, E = W.E;
  const double per = (double)R / std::max(1, E);
  int sched, bm, bk = 64, gx = 32, pad = 0;  // sched 1 = db, 0 = seg
  if (per < 36 || (K < 1024 && per < 120)) sched = 1, bm = 64, gx = 0;
  else if (K < 1024) sched = 0, bm = 96, bk = 128;
  else if (per < 48) sched = 1, bm = 64;
  else if (per < 96) sched = 1, bm = 96;
  else sched = 0, bm = 128, bk = 128, pad = 8192;
  const int ak = sched == 1 ? 1 : K % bk == 0;
  const int max_tiles = (R + bm - 1) / bm + std::min(E, R);
  struct { int R, E, mt, k; } tp{R, E, max_tiles, epi == 2 ? cfg.topk : 0};
  const BufRef cnt = ogq_cnt.at((size_t)which * 4);
  e.k(lin.pso(27, {bm}, [&] {
        char nm[32];
        snprintf(nm, sizeof nm, "omg_tiles_%d", bm);
        return lin.named(nm);
      }))
      .buf(0, moffs).buf(1, mperm).buf(2, ogq_tiles[which]).buf(3, cnt).buf(4, ogq_rmap).args(5, tp);
  e.groups(S3(1), S3(1024));
  struct { int N, K; } nk{N, K};
  e.k(lin.pso(28, {sched, bm, bk, gx, pad / 1024, ak, epi, W.bits}, [&] {
        char nm[64];
        snprintf(nm, sizeof nm, "omg_gqmm_%c%d_k%d_x%d_p%d_a%d_e%d%s%s", sched ? 'd' : 's', bm, bk, gx, pad, ak, epi ? 1 : 0,
                 epi == 2 ? "m" : "", W.bits == 8 ? "_b8" : "");
        return lin.named(nm);
      }))
      .buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, ogq_tiles[which]).buf(5, cnt).args(6, nk).buf(7, C)
      .buf(8, ogq_rmap);
  const int ncol = N / 64;
  if (gx) e.groups(S3(gx, (max_tiles + gx - 1) / gx * ncol), S3(32, 2, bm / 32));
  else e.groups(S3(ncol, max_tiles), S3(32, 2, bm / 32));
}

inline bool Qwen35::qa8g_route(const Layer& ly, int T) const {
  return moe_qa8 && lin.qa8_on > 0 && g.nax && !cfg.qwen4 && T >= moe_qa8_min && ly.egu.bits == 4 && ly.edown.bits == 4 &&
         cfg.hidden % 256 == 0 && cfg.moe_inter % 256 == 0 && cfg.experts <= 1024;
}

inline void Qwen35::qa8g(Enc& e, const BufRef& A, int rows, const MoeW& W, const BufRef& C, int R, bool ga) {
  const BufRef qa = mxs, qx = mxs.at((size_t)rows * W.K);  // mxs (the bf16 gather copy) is unused on this path
  struct { int M, K, lda; } q{rows, W.K, W.K};
  e.k("qa8_quant").buf(0, A).buf(1, qa).buf(2, qx).args(3, q);
  e.threads(S3(W.K / 64 * 32, rows), S3(256));
  const int WM = moe_qa8_wm, WN = moe_qa8_wn, BM = 32 * WM, BN = 32 * WN;
  struct { int M, N, K; uint32_t xr; int E, div, MQ; } a{R, W.N, W.K, 0u, W.E, cfg.topk, rows};
  e.k(lin.pso(25, {WM, WN, ga}, [&] {
    char nm[32];
    snprintf(nm, sizeof nm, "qa8g_%dx%d_ga%d", WM, WN, ga ? 1 : 0);
    return lin.named(nm);
  })).buf(0, qa).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, qx).buf(5, C).args(6, a).buf(7, moffs).buf(8, mperm);
  e.groups(S3((W.N + BN - 1) / BN, (R + BM - 1) / BM + std::min(W.E, R)), S3(32 * WM * WN));
}

inline void Qwen35::encode_moe(Enc& e, const Layer& ly, int T) {
  const int H = cfg.hidden, k = cfg.topk, R = T * k;
  if (!on("moe")) { if (cfg.qwen4 && on("hyper")) hyper_pre(e, ly.mhc, T, true, xn); return; }  // SKIP=moe: timing only
  // Flash-Next: the hyper-connection makes the block input and the output goes to blk_out for injection
  const BufRef& dst = cfg.qwen4 ? blk_out : x;
  if (cfg.qwen4) hyper_pre(e, ly.mhc, T, true, xn);
  else rmsnorm_for(e, x, ly.post_norm, xn, T, H, ly.gate_up);
  // GGUF_NATIVE: decode-sized steps on the native-block launches; larger steps take the sorted path below, whose gathered
  // GEMM (gqmm) runs the native-block tile kernel
  // (GGUF_NATIVE_ROWS, default 8: above it each unique expert's weights are read once by gg_gqmm(_nax); at 5-8 rows
  // the sorted path's tiles are nearly empty, 2x slower than the decode launches on the M6, ggf-bench-iq4-m62-6)
  static const int gg_rows = knob::i(KN::GGUF_NATIVE_ROWS), gg_urows = knob::i(KN::GGUF_NATIVE_UROWS);
  if ((ly.egu.gt || ly.edown.gt) && T <= gg_rows && !lora_cur) { encode_moe_gg(e, ly, T); return; }
  // GGUF_NATIVE_UROWS (opt-in, default 0): mid-size steps read each unique expert once (encode_moe_ggu); measured slower
  // than the sorted path's 16-row NAX tiles on both machines (ggf-bench-*-12)
  if ((ly.egu.gt || ly.edown.gt) && T <= gg_urows && !lora_cur && T * cfg.topk <= 1024 && cfg.experts <= 512 && moe_planu.buf) {
    encode_moe_ggu(e, ly, T);
    return;
  }
  // LOOP: an adapted layer (lora_cur) takes the unfused path below, where its router and shared-expert LoRAs go in (the
  // sorted path there also serves GGUF_NATIVE stacks)
  if (step_rinv && row_inv_moe == 1 && moe2(ly, 1) && !lora_cur) { encode_moe_rinv(e, ly, T); return; }  // ROW_INV: strict row kernels
  const bool rsort = step_rinv && row_inv_moe == 2;  // ROW_INV_MOE=2: the sorted path at every row count
  if (!rsort && !lora_cur && moe2(ly, T)) {  // four launches: router GEMV; routing plan; gate/up SwiGLU (routed and shared); down + combine
    struct { int N, K, T; } r1{ly.router.N, H, T};
    if (on("mrouter") && ly.router.bits == 8) {
      const int rt = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
      e.k(lin.pso(22, {rt}, [&] {
        char rn[24];
        snprintf(rn, sizeof rn, "moe_router8_t%d", rt);
        return lin.named(rn);
      })).buf(0, xn).buf(1, ly.router.wq).buf(2, ly.router.s).buf(3, ly.router.b).buf(4, rlog).args(5, r1);
      e.groups(S3((ly.router.N + 7) / 8), S3(256));
    } else if (on("mrouter")) {
      // MOE_ROUTER_ROWS: steps of 2 .. that many rows give every row its own threadgroups (moe_router16r, same bits).
      // A step of 9+ rows (moe2()) always does: moe_router16 holds 8 rows.
      const bool rr = T >= 2 && (T <= moe_router_rows || T > 8);
      e.k(rr ? "moe_router16r" : "moe_router16").buf(0, xn).buf(1, ly.router.wq).buf(2, rlog).args(3, r1);
      e.groups(S3((ly.router.N + 3) / 4, rr ? T : 1), S3(256));
    }
    const int xg = ly.gate_up.flipped ? (ly.gate_up.bits == 4 ? 8 : 0x80) : 0;
    const int xd = ly.down.flipped ? (ly.down.bits == 4 ? 8 : 0x80) : 0;
    struct { int E, k, stride, T, dedup; } pa{cfg.experts, k, ly.router.N, T, moe_dedup};
    const BufRef plan = moe_stats ? moe_plan_buf.at(moe_plan_bytes() * std::clamp((int)(&ly - L.data()), 0, cfg.layers)) : moe_plan_buf;
    // MOE_FOLD (fn-decode): steps of up to MOE_FOLD rows, the routing folded into gate/up (moe_gu2f): no plan launch
    const bool fold = moe_fold_ok(ly, T);
    if (!fold) {
      static const bool rk = knob::i(KN::MOE_PLAN_RANK) != 0 && cfg.experts <= 512;
      e.k(rk ? "moe_plan_rk" : "moe_plan").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).buf(4, plan).args(5, pa);
    }
    if (!fold) e.groups(S3(1), S3(256));
    struct { int k, I, K, xr, T; } ga{k, cfg.moe_inter, H, xg, T};
    char nm[32];
    // MOE_RPS (fn-decode): RPS outputs per simdgroup in moe_gu2r (one row) / moe_dn2r, byte-identical; 1 = moe_gu2/dn2
    static const int rps = knob::i(KN::MOE_RPS), rpsd = knob::i(KN::MOE_RPS_DN);
    const bool gur = (rps == 2 || rps == 4) && T == 1 && ly.egu.bits == 4 && cfg.moe_inter % (8 * rps) == 0;
    const bool dnr = (rpsd == 2 || rpsd == 4) && ly.edown.bits == 4 && H % (8 * rpsd) == 0;
    if (fold) {
      struct { int k, I, K, xr, T, E, stride; } fa{k, cfg.moe_inter, H, xg, T, cfg.experts, ly.router.N};
      e.k(lin.pso(26, {ly.egu.bits, ly.gate_up.bits, rps}, [&] {
        snprintf(nm, sizeof nm, "moe_gu2f_%d_%d_r%d", ly.egu.bits, ly.gate_up.bits, rps);
        return lin.named(nm);
      })).buf(0, xn).buf(1, rlog).buf(2, ly.egu.wq).buf(3, ly.egu.s).buf(4, ly.egu.b).buf(5, ly.gate_up.wq)
          .buf(6, ly.gate_up.s).buf(7, ly.gate_up.b).buf(8, moe_act2).args(9, fa).buf(10, ridx).buf(11, rw).buf(12, rsg);
      if (on("mgu")) e.groups(S3(cfg.moe_inter / (8 * rps), k + 1, T), S3(256));
    } else {
    const int gt = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
    e.k(lin.pso(gur ? 27 : 23, {ly.egu.bits, ly.gate_up.bits, gur ? rps : gt}, [&] {
      if (gur) snprintf(nm, sizeof nm, "moe_gu2r_%d_%d_r%d", ly.egu.bits, ly.gate_up.bits, rps);
      else snprintf(nm, sizeof nm, "moe_gu2_%d_%d_t%d", ly.egu.bits, ly.gate_up.bits, gt);
      return lin.named(nm);
    })).buf(0, xn).buf(1, plan).buf(2, ly.egu.wq).buf(3, ly.egu.s).buf(4, ly.egu.b).buf(5, ly.gate_up.wq)
        .buf(6, ly.gate_up.s).buf(7, ly.gate_up.b).buf(8, moe_act2).args(9, ga);
    if (on("mgu")) e.groups(S3(cfg.moe_inter / (8 * (gur ? rps : 1)), T * k + T), S3(256));
    }
    struct { int k, I, H, xr, assign; } da{k, cfg.moe_inter, H, xd, cfg.qwen4};
    // MOE_DN_HB (fn-decode 22 Nov): moe_dn2b, threadgroups over runs of HB outputs of every slot
    const int dhb = moe_dn_hb;
    const bool dnb = !dnr && (dhb == 8 || dhb == 16 || dhb == 32) && H % dhb == 0 && k + 1 <= 16 && ly.edown.bits == 4 &&
                     (ly.down.bits == 4 || ly.down.bits == 8);
    {
    e.k(lin.pso(dnb ? 29 : dnr ? 28 : 24, {ly.edown.bits, ly.down.bits, dnb ? dhb : dnr ? rpsd : 1}, [&] {
      if (dnb) snprintf(nm, sizeof nm, "moe_dn2b_%d_%d_h%d", ly.edown.bits, ly.down.bits, dhb);
      else if (dnr) snprintf(nm, sizeof nm, "moe_dn2r_%d_%d_r%d", ly.edown.bits, ly.down.bits, rpsd);
      else snprintf(nm, sizeof nm, "moe_dn2_%d_%d", ly.edown.bits, ly.down.bits);
      return lin.named(nm);
    })).buf(0, moe_act2).buf(1, ridx).buf(2, rw).buf(3, rsg).buf(4, ly.edown.wq).buf(5, ly.edown.s)
        .buf(6, ly.edown.b).buf(7, ly.down.wq).buf(8, ly.down.s).buf(9, ly.down.b).buf(10, dst).args(11, da);
    if (on("mdn") && dnb) e.groups(S3(H / dhb, T), S3(256));
    else if (on("mdn")) e.groups(S3((H + 8 * (dnr ? rpsd : 1) - 1) / (8 * (dnr ? rpsd : 1)), T), S3(256));
    }
    if (cfg.qwen4) hyper_inject(e, blk_out, T, moe_next);
    lin.a8_ready = false;  // the norm's int8 rows (if it made them) are not the next GEMM's input
    return;
  }
  // shared expert -> sh_out
  gemm(e, xn, ly.gate_up, proj, T, 0);
  if (lora_cur) loop_lora(e, lora_cur->gu, xn, proj, ly.gate_up.N, T, false);  // LOOP: shared gate / up LoRAs
  ActArgs aca{cfg.inter};
  e.k("silu_mul").buf(0, proj).buf(1, act).args(2, aca);
  e.threads(S3(cfg.inter, T), S3(256));
  lin.a8_ready = false;
  gemm(e, act, ly.down, sh_out, T, 0);
  lin.flush_split(e);
  if (lora_cur) loop_lora(e, lora_cur->dn, act, sh_out, cfg.hidden, T, false);  // LOOP: shared down LoRA
  // router
  struct { int E, k, stride, norm; } ra{cfg.experts, k, ly.router.N, 1};
  static const bool fn_rbf = knob::i(KN::FN_ROUTER_BF16) != 0;
  // g.nax: both GEMM routes below run MLX NAX kernels (wrong results without neural accelerators); M1-M4 fall through
  // to the per-row fp32 router (moe_router16 / moe_qmv16f, the decode path: same logits as the reference)
  if (cfg.qwen4 && g.nax && fn_router_gemm > 0 && T >= fn_router_gemm && ly.router.bits == 16 && !fn_rbf &&
      ly.router.K % 256 == 0) {
    // Flash-Next prefill, exact (fn-decode 22 Nov): fp32 router logits as decode has them (moe_router16 / moe_qmv16f),
    // from MLX's NAX split-K bf16 GEMM with one partition writing its fp32 tile straight into rlog ([T][N], ldc N)
    const int N = ly.router.N, K = ly.router.K, tn = (N + 63) / 64, tm = (T + 63) / 64;
    MlxSplitKParams sp{T, N, K, K, K, N, tn, tm, 1, T * N, K, 0, K / 256};
    auto pso = g.pso_fc("mlx_gemm_splitk_bf16_nt_bm64_bn64_bk256", {{200, T % 64 == 0}, {201, N % 64 == 0}});
    e.k(pso).buf(0, xn).buf(1, ly.router.wq).buf(2, rlog).args(3, sp);
    e.groups(S3(tn * tm, 1, 1), S3(128));
    if (lora_cur) loop_lora(e, lora_cur->router, xn, rlog, ly.router.N, T, true);  // LOOP: router LoRA (fp32 logits)
    e.k("moe_route").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).args(4, ra);
    e.groups(S3(T), S3(32));
  } else if (cfg.qwen4 && g.nax && fn_router_gemm > 0 && T >= fn_router_gemm && ly.router.bits == 16) {
    // Flash-Next prefill, FN_ROUTER_BF16 (`legacy`): the bf16 router as a GEMM with bf16 logits (as the reference's
    // nn.Linear), 83 -> 3 ms per 2,048-row chunk (moe_qmv16f is a per-row GEMV)
    QLinear rq;
    rq.wq = rq.s = rq.b = ly.router.wq;
    rq.N = ly.router.N, rq.K = ly.router.K, rq.bits = 16;
    lin.a8_ready = false;
    gemm(e, xn, rq, rlog, T, 0);
    lin.flush_split(e);
    if (lora_cur) loop_lora(e, lora_cur->router, xn, rlog, ly.router.N, T, false);  // LOOP: router LoRA (bf16 logits)
    e.k("moe_route_bf").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).args(4, ra);
    e.groups(S3(T), S3(32));
  } else if (!cfg.qwen4 && g.nax && !rsort && moe_router_gemm > 0 && T >= moe_router_gemm && ly.router.bits == 8 && ly.router.E == 1) {
    // The 35B-A3B's 8-bit router (+ shared gate) as MLX's quantized GEMM with bf16 logits, as the reference's
    // QuantizedLinear rounds them; a per-row GEMV (moe_qmv8f) cost 9% of a 1,024-row prefill step.
    QLinear rq;
    rq.wq = ly.router.wq, rq.s = ly.router.s, rq.b = ly.router.b;
    rq.N = ly.router.N, rq.K = ly.router.K, rq.bits = 8;
    lin.mlx_qmm(e, xn, rq, rlog, T, 0, T <= 32 ? 32 : 64);
    e.k("moe_route_bf").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).args(4, ra);
    e.groups(S3(T), S3(32));
  } else {
  moe_mv(e, xn, ly.router, rlog, T, 1, false, true);
  if (lora_cur) loop_lora(e, lora_cur->router, xn, rlog, ly.router.N, T, true);  // LOOP: router LoRA (fp32 logits)
  e.k("moe_route").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).args(4, ra);
  e.groups(S3(T), S3(32));
  }
  // routed experts
  struct { int I; } ma{cfg.moe_inter};
  struct { int H, k, assign; } ca{H, k, cfg.qwen4};
  if (R < moe_sort_min && !rsort && !ly.egu.gt && !ly.edown.gt) {  // a few rows: one GEMV per (token, expert) row
    moe_mv(e, xn, ly.egu, egu_out, R, k, true, false);
    e.k("moe_silu_mul").buf(0, egu_out).buf(1, eact).args(2, ma);
    e.threads(S3(cfg.moe_inter, R), S3(256));
    moe_mv(e, eact, ly.edown, edown_out, R, 1, true, false);
    e.k("moe_combine").buf(0, dst).buf(1, edown_out).buf(2, rw).buf(3, sh_out).buf(4, rsg).args(5, ca);
    e.threads(S3(H, T), S3(256));
    if (cfg.qwen4) hyper_inject(e, blk_out, T, moe_next);
    return;
  }
  // rows sorted by expert, then MLX's gathered matmul reads each expert's weights once per row tile
  struct { int R, E; } sa{R, cfg.experts};
  e.k("moe_sort").buf(0, ridx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
  e.groups(S3(1), S3(1024));
  if (qa8g_route(ly, T)) {  // int8 activations on the integer tensor path (QA8's prefill GEMM, per expert row tile)
    qa8g(e, xn, T, ly.egu, egu_out, R, true);
    e.k("moe_silu_mul").buf(0, egu_out).buf(1, eact).args(2, ma);
    e.threads(S3(cfg.moe_inter, R), S3(256));
    qa8g(e, eact, R, ly.edown, edown_out, R, false);
    e.k("moe_combine_sorted").buf(0, dst).buf(1, edown_out).buf(2, rw).buf(3, sh_out).buf(4, rsg).args(5, ca).buf(6, minv);
    e.threads(S3(H, T), S3(256));
    return;
  }
  struct { int K, div; } ga{H, k};
  // MOE_OGQ_MIX 2 / 3 (diagnostic, mixed-width layers only): one projection on omg_gqmm, the other on MLX's gathered qmm
  const int mixd = cfg.qwen4 && moe_ogq == 2 && ly.egu.bits != ly.edown.bits && g.nax && ogq_rmap.buf ? knob::i(KN::MOE_OGQ_MIX) : 0;
  if (mixd == 2) {
    ogq(e, xn, ly.egu, eact, R, T, 0, 2);
    gqmm(e, eact, ly.edown, edown_out, R);
  } else if (mixd == 3) {
    e.k("moe_gather").buf(0, xn).buf(1, mperm).buf(2, mxs).args(3, ga);
    e.threads(S3(H, R), S3(256));
    gqmm(e, mxs, ly.egu, egu_out, R);
    e.k("moe_silu_mul").buf(0, egu_out).buf(1, eact).args(2, ma);
    e.threads(S3(cfg.moe_inter, R), S3(256));
    ogq(e, eact, ly.edown, edown_out, R, T, 1, 0);
  } else if (ogq_ok(ly) && moe_ogq == 2) {  // MOE_OGQ=2: gate/up from the token rows in place, silu(gate) * up in its epilogue
    ogq(e, xn, ly.egu, eact, R, T, 0, 2);
    ogq(e, eact, ly.edown, edown_out, R, T, 1, 0);
  } else if (ogq_ok(ly)) {  // MOE_OGQ=1: both projections on omg_gqmm, the gather and silu_mul as before
    e.k("moe_gather").buf(0, xn).buf(1, mperm).buf(2, mxs).args(3, ga);
    e.threads(S3(H, R), S3(256));
    ogq(e, mxs, ly.egu, egu_out, R, T, 0, 0);
    e.k("moe_silu_mul").buf(0, egu_out).buf(1, eact).args(2, ma);
    e.threads(S3(cfg.moe_inter, R), S3(256));
    ogq(e, eact, ly.edown, edown_out, R, T, 1, 0);
  } else {
  static const bool gg_ng = knob::on(KN::GG_NOGATHER);
  if (gg_ng && ly.egu.gt && !lora_cur) gqmm(e, xn, ly.egu, egu_out, R, &mperm, k);  // rows read in place (GGUF native)
  else {
    e.k("moe_gather").buf(0, xn).buf(1, mperm).buf(2, mxs).args(3, ga);
    e.threads(S3(H, R), S3(256));
    gqmm(e, mxs, ly.egu, egu_out, R);
  }
  e.k("moe_silu_mul").buf(0, egu_out).buf(1, eact).args(2, ma);
  e.threads(S3(cfg.moe_inter, R), S3(256));
  gqmm(e, eact, ly.edown, edown_out, R);
  }
  e.k("moe_combine_sorted").buf(0, dst).buf(1, edown_out).buf(2, rw).buf(3, sh_out).buf(4, rsg).args(5, ca).buf(6, minv);
  e.threads(S3(H, T), S3(256));
  if (cfg.qwen4) hyper_inject(e, blk_out, T, moe_next);
}

// ROW_INV (28 Nov): the four-launch MoE on its strict-math copies (kernels/moe/moe_x.metal) for any step of
// <= row_inv_rows rows, in chunks of <= 8 rows (moe_act2 and the plan are reused chunk after chunk; the encoder is
// serial). Each row's router logits, picks, weights, gate/up and down are formed by the same source expressions in
// every instantiation, evaluated in order (no fast math, no contraction), so a row's bits do not depend on the rows
// beside it or on the chunk it lands in. One-row chunks keep the folded routing (moe_gu2f) as decode did.
inline void Qwen35::encode_moe_rinv(Enc& e, const Layer& ly, int T) {
  const int H = cfg.hidden, k = cfg.topk, I = cfg.moe_inter, N = ly.router.N;
  const int xg = ly.gate_up.flipped ? (ly.gate_up.bits == 4 ? 8 : 0x80) : 0;
  const int xd = ly.down.flipped ? (ly.down.bits == 4 ? 8 : 0x80) : 0;
  static const int rps0 = knob::i(KN::MOE_RPS);
  static const bool fold_on = knob::i(KN::MOE_FOLD) != 0;
  const int dhb = moe_dn_hb;
  const bool dnb = (dhb == 8 || dhb == 16 || dhb == 32) && H % dhb == 0 && k + 1 <= 16 && ly.edown.bits == 4 &&
                   (ly.down.bits == 4 || ly.down.bits == 8);
  char nm[40];
  // 2..row_inv_rows rows: the unique-expert path (each routed expert read once for every row that picked it; every
  // row's sums in xmoe_gu2f / xmoe_dn2b's order, so the bits of the one-row path below)
  const bool uniq = T >= 2 && moe_planu.buf && T <= row_inv_rows && T * k <= 1024 && cfg.experts <= 512 && ly.egu.bits == 4 &&
                    ly.edown.bits == 4 && (ly.gate_up.bits == 4 || ly.gate_up.bits == 8) && (ly.down.bits == 4 || ly.down.bits == 8) &&
                    H % 8 == 0 && I % 8 == 0 && k + 1 <= 16;
  if (uniq) {
    for (int r0 = 0; r0 < T; r0 += 8) {  // router logits, 8 rows a launch (each row's sum is the same at any TM)
      const int n = std::min(8, T - r0);
      struct { int N, K, T; } r1{N, H, n};
      const BufRef xr = xn.at((size_t)r0 * H * 2), rl = rlog.at((size_t)r0 * N * 4);
      if (ly.router.bits == 8) {
        e.k("xmoe_router8_t8").buf(0, xr).buf(1, ly.router.wq).buf(2, ly.router.s).buf(3, ly.router.b).buf(4, rl).args(5, r1);
        e.groups(S3((N + 7) / 8), S3(256));
      } else {
        e.k("xmoe_router16").buf(0, xr).buf(1, ly.router.wq).buf(2, rl).args(3, r1);
        e.groups(S3((N + 3) / 4), S3(256));
      }
    }
    const int NM = T * k;
    struct { int E, k, stride, T, NM; } pu{cfg.experts, k, N, T, NM};
    e.k("xmoe_planu").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).buf(4, moe_planu).args(5, pu);
    e.groups(S3(1), S3(1024));
    struct { int k, I, K, xr, T, NM; } gu{k, I, H, xg, T, NM};
    snprintf(nm, sizeof nm, "xmoe_gu2u_%d_%d", ly.egu.bits, ly.gate_up.bits);
    e.k(nm).buf(0, xn).buf(1, moe_planu).buf(2, ly.egu.wq).buf(3, ly.egu.s).buf(4, ly.egu.b).buf(5, ly.gate_up.wq)
        .buf(6, ly.gate_up.s).buf(7, ly.gate_up.b).buf(8, moe_actu).args(9, gu);
    e.groups(S3(I / 8, NM + 1), S3(256));
    struct { int k, I, H, xr, T, NM; } du{k, I, H, xd, T, NM};
    snprintf(nm, sizeof nm, "xmoe_dn2u_%d_%d_h8", ly.edown.bits, ly.down.bits);
    e.k(nm).buf(0, moe_actu).buf(1, moe_planu).buf(2, ly.edown.wq).buf(3, ly.edown.s).buf(4, ly.edown.b).buf(5, ly.down.wq)
        .buf(6, ly.down.s).buf(7, ly.down.b).buf(8, moe_doutu).args(9, du);
    e.groups(S3(H / 8, NM + 1), S3(256));
    struct { int k, H, assign; } cu{k, H, cfg.qwen4};
    e.k("xmoe_combu").buf(0, moe_doutu).buf(1, rw).buf(2, rsg).buf(3, x).args(4, cu);
    e.threads(S3(H, T), S3(256));
    lin.a8_ready = false;
    return;
  }
  for (int r0 = 0; r0 < T; r0 += 8) {
    const int n = std::min(8, T - r0);
    const BufRef xr = xn.at((size_t)r0 * H * 2), dr = x.at((size_t)r0 * H * 2), rl = rlog.at((size_t)r0 * N * 4);
    const BufRef ri = ridx.at((size_t)r0 * k * 4), rwv = rw.at((size_t)r0 * k * 4), rs = rsg.at((size_t)r0 * 4);
    struct { int N, K, T; } r1{N, H, n};
    if (ly.router.bits == 8) {
      const int rt = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
      snprintf(nm, sizeof nm, "xmoe_router8_t%d", rt);
      e.k(nm).buf(0, xr).buf(1, ly.router.wq).buf(2, ly.router.s).buf(3, ly.router.b).buf(4, rl).args(5, r1);
      e.groups(S3((N + 7) / 8), S3(256));
    } else {
      e.k("xmoe_router16").buf(0, xr).buf(1, ly.router.wq).buf(2, rl).args(3, r1);
      e.groups(S3((N + 3) / 4), S3(256));
    }
    const bool fold = fold_on && n == 1 && (rps0 == 1 || rps0 == 2 || rps0 == 4) && ly.egu.bits == 4 && I % (8 * rps0) == 0;
    if (fold) {
      struct { int k, I, K, xr, T, E, stride; } fa{k, I, H, xg, 1, cfg.experts, N};
      snprintf(nm, sizeof nm, "xmoe_gu2f_%d_%d_r%d", ly.egu.bits, ly.gate_up.bits, rps0);
      e.k(nm).buf(0, xr).buf(1, rl).buf(2, ly.egu.wq).buf(3, ly.egu.s).buf(4, ly.egu.b).buf(5, ly.gate_up.wq)
          .buf(6, ly.gate_up.s).buf(7, ly.gate_up.b).buf(8, moe_act2).args(9, fa).buf(10, ri).buf(11, rwv).buf(12, rs);
      e.groups(S3(I / (8 * rps0), k + 1), S3(256));
    } else {
      struct { int E, k, stride, T, dedup; } pa{cfg.experts, k, N, n, moe_dedup};
      e.k("xmoe_plan").buf(0, rl).buf(1, ri).buf(2, rwv).buf(3, rs).buf(4, moe_plan_buf).args(5, pa);
      e.groups(S3(1), S3(256));
      const int gt = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
      struct { int k, I, K, xr, T; } ga{k, I, H, xg, n};
      snprintf(nm, sizeof nm, "xmoe_gu2_%d_%d_t%d", ly.egu.bits, ly.gate_up.bits, gt);
      e.k(nm).buf(0, xr).buf(1, moe_plan_buf).buf(2, ly.egu.wq).buf(3, ly.egu.s).buf(4, ly.egu.b).buf(5, ly.gate_up.wq)
          .buf(6, ly.gate_up.s).buf(7, ly.gate_up.b).buf(8, moe_act2).args(9, ga);
      e.groups(S3(I / 8, n * k + n), S3(256));
    }
    struct { int k, I, H, xr, assign; } da{k, I, H, xd, cfg.qwen4};
    if (dnb) snprintf(nm, sizeof nm, "xmoe_dn2b_%d_%d_h%d", ly.edown.bits, ly.down.bits, dhb);
    else snprintf(nm, sizeof nm, "xmoe_dn2_%d_%d", ly.edown.bits, ly.down.bits);
    e.k(nm).buf(0, moe_act2).buf(1, ri).buf(2, rwv).buf(3, rs).buf(4, ly.edown.wq).buf(5, ly.edown.s).buf(6, ly.edown.b)
        .buf(7, ly.down.wq).buf(8, ly.down.s).buf(9, ly.down.b).buf(10, dr).args(11, da);
    if (dnb) e.groups(S3(H / dhb, n), S3(256));
    else e.groups(S3((H + 7) / 8, n), S3(256));
  }
  lin.a8_ready = false;
}

// GGUF_NATIVE (gap-gguf lane, 12 Dec 2026): the four-launch MoE (router, plan, gate/up SwiGLU, down + combine) with the
// routed experts in their stored GGUF blocks (kernels/moe/moe_gg.metal), for steps of <= 8 rows (encode_moe sends
// larger steps to the sorted path and gg_gqmm). The loop takes chunks of <= 8 rows (what the plan and moe_act2 hold), so
// it stays correct for any T. The shared expert and router are as the affine path loads them.
inline void Qwen35::encode_moe_gg(Enc& e, const Layer& ly, int T) {
  const int H = cfg.hidden, k = cfg.topk, I = cfg.moe_inter, N = ly.router.N;
  if (!ly.egu.gt || !ly.edown.gt || ly.egu.K != H || ly.edown.K != I || ly.egu.N != 2 * I || ly.edown.N != H || H % 512 ||
      I % 512 || k > 16 || cfg.experts > 512 || !moe_act2.buf || !moe_plan_buf.buf || (ly.gate_up.bits != 4 && ly.gate_up.bits != 8) ||
      (ly.down.bits != 4 && ly.down.bits != 8) || (ly.router.bits != 16 && ly.router.bits != 8) || ly.router.E != 1) {
    fprintf(stderr, "GGUF_NATIVE: this layer's MoE shapes have no native route (H %d, I %d, k %d, E %d)\n", H, I, k, cfg.experts);
    exit(1);
  }
  const BufRef& dst = cfg.qwen4 ? blk_out : x;
  const int xg = ly.gate_up.flipped ? (ly.gate_up.bits == 4 ? 8 : 0x80) : 0;
  const int xd = ly.down.flipped ? (ly.down.bits == 4 ? 8 : 0x80) : 0;
  char nm[40];
  for (int r0 = 0; r0 < T; r0 += 8) {
    const int n = std::min(8, T - r0);
    const BufRef xr = xn.at((size_t)r0 * H * 2), dr = dst.at((size_t)r0 * H * 2), rl = rlog.at((size_t)r0 * N * 4);
    const BufRef ri = ridx.at((size_t)r0 * k * 4), rwv = rw.at((size_t)r0 * k * 4), rs = rsg.at((size_t)r0 * 4);
    struct { int N, K, T; } r1{N, H, n};
    if (ly.router.bits == 8) {
      const int rt = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
      snprintf(nm, sizeof nm, "moe_router8_t%d", rt);
      e.k(nm).buf(0, xr).buf(1, ly.router.wq).buf(2, ly.router.s).buf(3, ly.router.b).buf(4, rl).args(5, r1);
      e.groups(S3((N + 7) / 8), S3(256));
    } else {
      e.k("moe_router16").buf(0, xr).buf(1, ly.router.wq).buf(2, rl).args(3, r1);
      e.groups(S3((N + 3) / 4), S3(256));
    }
    struct { int E, k, stride, T, dedup; } pa{cfg.experts, k, N, n, moe_dedup};
    e.k("moe_plan").buf(0, rl).buf(1, ri).buf(2, rwv).buf(3, rs).buf(4, moe_plan_buf).args(5, pa);
    e.groups(S3(1), S3(256));
    const int gt = n <= 1 ? 1 : n <= 2 ? 2 : n <= 4 ? 4 : 8;
    struct { int k, I, K, xr, T, rb; } ga{k, I, H, xg, n, (int)ly.egu.rb};
    // one row: RPS outputs per simdgroup (MOE_RPS, moe_gg_gu2r; byte-identical to moe_gg_gu, gguf_gg_test)
    static const int rps = knob::i(KN::MOE_RPS);
    const bool gur = n == 1 && (rps == 2 || rps == 4) && I % (8 * rps) == 0;
    if (gur) snprintf(nm, sizeof nm, "moe_gg_gu2r_%u_%d_r%d", ly.egu.gt, ly.gate_up.bits, rps);
    else snprintf(nm, sizeof nm, "moe_gg_gu_%u_%d_t%d", ly.egu.gt, ly.gate_up.bits, gt);
    e.k(nm).buf(0, xr).buf(1, moe_plan_buf).buf(2, ly.egu.wq).buf(5, ly.gate_up.wq).buf(6, ly.gate_up.s).buf(7, ly.gate_up.b)
        .buf(8, moe_act2).args(9, ga);
    if (ly.egu.nvs.buf) e.buf(3, ly.egu.nvs);  // NVFP4 type 101: the weight_scale_2 table
    e.groups(S3(I / (8 * (gur ? rps : 1)), n * k + n), S3(256));
    struct { int k, I, H, xr, assign, rb; } da{k, I, H, xd, cfg.qwen4, (int)ly.edown.rb};
    // HB consecutive outputs of every slot per threadgroup (MOE_DN_HB 8 / 16, moe_gg_dnb; byte-identical to moe_gg_dn)
    const int dhb = moe_dn_hb;
    const bool dnb = (dhb == 8 || dhb == 16) && H % dhb == 0 && k + 1 <= 16;
    if (dnb) snprintf(nm, sizeof nm, "moe_gg_dnb_%u_%d_h%d", ly.edown.gt, ly.down.bits, dhb);
    else snprintf(nm, sizeof nm, "moe_gg_dn_%u_%d", ly.edown.gt, ly.down.bits);
    e.k(nm).buf(0, moe_act2).buf(1, ri).buf(2, rwv).buf(3, rs).buf(4, ly.edown.wq).buf(7, ly.down.wq).buf(8, ly.down.s)
        .buf(9, ly.down.b).buf(10, dr).args(11, da);
    if (ly.edown.nvs.buf) e.buf(5, ly.edown.nvs);
    if (dnb) e.groups(S3(H / dhb, n), S3(256));
    else e.groups(S3((H + 7) / 8, n), S3(256));
  }
  if (cfg.qwen4) hyper_inject(e, blk_out, T, moe_next);
  lin.a8_ready = false;
}

// GGUF_NATIVE, mid-size steps (gap-gguf, 13 Dec): router (moe_router16, 8 rows a launch), xmoe_planu's unique-expert plan,
// moe_gg_gu2u / moe_gg_dn2u (kernels/moe/moe_gg.metal: each unique routed expert's stored blocks read once for all the
// rows that picked it), xmoe_combu's combine. quick64 16 agents ran 495 tok/s native against 640 requantised on the
// sorted path's mostly empty NAX tiles (build 9, runs 1424 / 1421).
inline void Qwen35::encode_moe_ggu(Enc& e, const Layer& ly, int T) {
  const int H = cfg.hidden, k = cfg.topk, I = cfg.moe_inter, N = ly.router.N, NM = T * k;
  if (!ly.egu.gt || !ly.edown.gt || ly.egu.K != H || ly.edown.K != I || H % 512 || I % 128 || ly.router.bits != 16 ||
      (ly.gate_up.bits != 4 && ly.gate_up.bits != 8) || (ly.down.bits != 4 && ly.down.bits != 8) || H % 8) {
    fprintf(stderr, "GGUF_NATIVE: this layer's MoE shapes have no unique-expert route\n");
    exit(1);
  }
  const BufRef& dst = cfg.qwen4 ? blk_out : x;
  const int xg = ly.gate_up.flipped ? (ly.gate_up.bits == 4 ? 8 : 0x80) : 0;
  const int xd = ly.down.flipped ? (ly.down.bits == 4 ? 8 : 0x80) : 0;
  for (int r0 = 0; r0 < T; r0 += 8) {  // router logits, 8 rows a launch (as the decode launches compute them)
    const int n = std::min(8, T - r0);
    struct { int N, K, T; } r1{N, H, n};
    e.k("moe_router16").buf(0, xn.at((size_t)r0 * H * 2)).buf(1, ly.router.wq).buf(2, rlog.at((size_t)r0 * N * 4)).args(3, r1);
    e.groups(S3((N + 3) / 4), S3(256));
  }
  struct { int E, k, stride, T, NM; } pu{cfg.experts, k, N, T, NM};
  e.k("xmoe_planu").buf(0, rlog).buf(1, ridx).buf(2, rw).buf(3, rsg).buf(4, moe_planu).args(5, pu);
  e.groups(S3(1), S3(1024));
  char nm[40];
  struct { int k, I, K, xr, T, NM, rb; } gu{k, I, H, xg, T, NM, (int)ly.egu.rb};
  snprintf(nm, sizeof nm, "moe_gg_gu2u_%u_%d", ly.egu.gt, ly.gate_up.bits);
  e.k(nm).buf(0, xn).buf(1, moe_planu).buf(2, ly.egu.wq).buf(5, ly.gate_up.wq).buf(6, ly.gate_up.s).buf(7, ly.gate_up.b)
      .buf(8, moe_actu).args(9, gu);
  if (ly.egu.nvs.buf) e.buf(3, ly.egu.nvs);
  e.groups(S3(I / 8, NM + 1), S3(256));
  struct { int k, I, H, xr, T, NM, rb; } du{k, I, H, xd, T, NM, (int)ly.edown.rb};
  snprintf(nm, sizeof nm, "moe_gg_dn2u_%u_%d_h8", ly.edown.gt, ly.down.bits);
  e.k(nm).buf(0, moe_actu).buf(1, moe_planu).buf(2, ly.edown.wq).buf(5, ly.down.wq).buf(6, ly.down.s).buf(7, ly.down.b)
      .buf(8, moe_doutu).args(9, du);
  if (ly.edown.nvs.buf) e.buf(3, ly.edown.nvs);
  e.groups(S3(H / 8, NM + 1), S3(256));
  struct { int k, H, assign; } cu{k, H, cfg.qwen4};
  e.k("xmoe_combu").buf(0, moe_doutu).buf(1, rw).buf(2, rsg).buf(3, dst).args(4, cu);
  e.threads(S3(H, T), S3(256));
  if (cfg.qwen4) hyper_inject(e, blk_out, T, moe_next);
  lin.a8_ready = false;
}
