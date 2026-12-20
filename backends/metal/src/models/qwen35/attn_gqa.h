// Gated GQA attention: cascade / chunk planning, flash runs and the attention encode.
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

// attn_fn's PPrec: the hi/lo-P instance (`_hl`) unless FN_ATTN_P16 (bf16 P, the old default; `legacy` sets it).
inline std::string fn_attn_name(const char* base) {
  static const bool p16 = knob::i(KN::FN_ATTN_P16) != 0;
  return p16 ? std::string(base) : std::string(base) + "_hl";
}

// The attn_fn family is instantiated for 12 q heads per kv head (Flash-Next) and 8 (Qwen4-35B-A3B).
inline std::string fn_gq_name(const char* base, int gq) {
  std::string s(base);
  if (gq != 12) s.replace(s.find("g12"), 3, "g" + std::to_string(gq));
  return s;
}

inline void Qwen35::plan_cascade(const core::StepHost& h, int T) {
  if (cascade) memset(shrow.ptr<int>(), 0, (size_t)max_tokens * 4);
  cascade = false;
  sh_tiles = 0;
  static const bool stats = knob::present(KN::CASCADE_STATS);
  if (stats && ++casc_seen % 200 == 0)
    fprintf(stderr, "cascade: %llu of %llu steps; blocked by nax %llu, multi %llu, mode 0/2/3 %llu, no group %llu\n",
            (unsigned long long)casc_steps, (unsigned long long)casc_seen, (unsigned long long)casc_block[0],
            (unsigned long long)casc_block[1], (unsigned long long)casc_block[2], (unsigned long long)casc_block[3]);
  if (!use_cascade || !(any_mpp || any_mpp32)) return;
  if (any_nax) { casc_block[0]++; return; }
  if (any_multi) { casc_block[1]++; return; }
  const int S = h.S();
  const int* start = h.seq_row0.data();
  std::map<int, std::vector<int>> by_first;
  for (int b = 0; b < S; b++) {
    const int mode = rflag.ptr<int>()[start[b]];
    if (mode == 0 || mode == 2 || mode == 3) { casc_block[2]++; return; }  // another kernel shares the slots
    if ((mode == 4 || mode == 5) && !h.seq_blocks[b]->empty()) by_first[(*h.seq_blocks[b])[0]].push_back(b);
  }
  int* kb = kbeg.ptr<int>();
  for (int b = 0; b < S; b++) kb[b] = 0;
  int* rt = sh_rows_t.ptr<int>();
  int* rj = sh_rows_j.ptr<int>();
  int* ti = sh_tinfo.ptr<int>();
  for (auto& [first, mem] : by_first) {
    if (mem.size() < 2) continue;
    // Common block prefix, capped so that every member's new rows lie after it.
    const auto& lead = *h.seq_blocks[mem[0]];
    int c = (int)lead.size();
    for (int b : mem) {
      const auto& bl = *h.seq_blocks[b];
      int k = 0;
      while (k < c && k < (int)bl.size() && bl[k] == lead[k]) k++;
      c = std::min(k, h.seq_ctx0[b] / KV_BLOCK);
    }
    if (c < cascade_min) continue;
    std::vector<std::pair<int, int>> rows;  // (token row, head in group)
    for (int b : mem) {
      kb[b] = c * KV_BLOCK;
      for (int r = 0; r < h.n(b); r++) {
        shrow.ptr<int>()[start[b] + r] = 1;
        for (int j = 0; j < 6; j++) rows.push_back({start[b] + r, j});
      }
    }
    for (size_t i = 0; i < rows.size(); i += 48, sh_tiles++) {
      ti[sh_tiles * 2] = mem[0];
      ti[sh_tiles * 2 + 1] = c * KV_BLOCK;
      for (int k = 0; k < 48; k++) {
        const bool ok = i + k < rows.size();
        rt[sh_tiles * 48 + k] = ok ? rows[i + k].first : -1;
        rj[sh_tiles * 48 + k] = ok ? rows[i + k].second : 0;
      }
    }
    cascade = true;
  }
  if (cascade) casc_steps++; else casc_block[3]++;
}

inline void Qwen35::plan_chunks(const core::StepHost& h) {
  int* rt = sh_rows_t.ptr<int>();
  int* rj = sh_rows_j.ptr<int>();
  int* ti = sh_tinfo.ptr<int>();
  sh_tiles = 0;
  for (int b = 0; b < h.S(); b++) {
    const int t0 = h.seq_row0[b];
    if (rflag.ptr<int>()[t0] != 6) continue;
    const int rows = h.n(b) * 6;
    for (int i = 0; i < rows; i += 48, sh_tiles++) {
      const int last = std::min(rows, i + 48) - 1;
      ti[sh_tiles * 2] = b;
      ti[sh_tiles * 2 + 1] = h.seq_tree[b] ? h.seq_ctx0[b] : h.seq_ctx0[b] + last / 6 + 1;  // a tree's rows: the context only
      for (int k = 0; k < 48; k++) {
        const bool ok = i + k < rows;
        rt[sh_tiles * 48 + k] = ok ? t0 + (i + k) / 6 : -1;
        rj[sh_tiles * 48 + k] = (i + k) % 6;
      }
    }
  }
}

inline void Qwen35::encode_flash(Enc& e, const Layer& ly, const Qwen35::FlashSeq& f) {
  const bool d128 = ly.dh == 128, d512 = ly.dh == 512;
  const int HD = ly.hkv * ly.dh;
  GatherKvArgs ga{HD, f.kL, max_blocks, f.seq, ly.dh, kv_ns()};
  e.k(kvk("kv_gather")).buf(0, kc[ly.idx]).buf(1, vc[ly.idx]).buf(2, io.block_table).buf(3, kv_k).buf(4, kv_v)
      .args(5, ga).buf(6, ks[ly.idx]).buf(7, vs[ly.idx]);
  e.threads(S3(HD, f.kL), S3(256));
  const int bq = 64, bk = 32;
  MlxAttnParams ap{1, cfg.hq, ly.dh, f.n, f.kL, cfg.hq / ly.hkv, cfg.attn_scale(ly.dh),
                   (f.n + bq - 1) / bq, (f.kL + bk - 1) / bk, f.n / bq, f.kL / bk, f.n % bq, f.kL % bk, f.kL - f.n,
                   {0, ly.dh, (int64_t)cfg.hq * ly.dh}, {0, ly.dh, HD}, {0, ly.dh, HD},
                   {0, ly.dh, (int64_t)cfg.hq * ly.dh}, ly.window};
  auto pso = g.pso_fc(d128 ? "mlx_attn_bf16_d128" : d512 ? "mlx_attn_bf16_d512" : "mlx_attn_bf16_d256", {{200, f.n % bq == 0}, {201, f.kL % bk == 0}, {300, false}, {301, true}, {302, false}});
  size_t qoff = (size_t)f.row0 * cfg.hq * ly.dh * 2;
  e.k(pso).buf(0, qbuf.at(qoff)).buf(1, kv_k).buf(2, kv_v).buf(3, act.at(qoff)).args(4, ap);
  e.groups(S3(ap.NQ, cfg.hq, 1), d128 ? S3(32, 4, 1) : d512 ? S3(32, 4, 4) : S3(32, 4, 2));
  const bool rv = kv4 && (kv4_rot & 2);  // KV4 rotated V: attn_gate rotates the output back (gated or not)
  if (!ly.gated && !rv) return;
  GateArgs gt{cfg.hq, ly.dh, f.row0, ly.proj, ly.gated ? 1 : 0};
  e.k(rvk("attn_gate")).buf(0, act).buf(1, proj).args(2, gt);
  e.threads(S3(cfg.hq * ly.dh, f.n), S3(256));
}

inline void Qwen35::encode_attn(Enc& e, Layer& ly, int T, int S, AttnArgs& aa) {
  char sfx[16];
  snprintf(sfx, sizeof sfx, "_g%d_d%d", cfg.hq / ly.hkv, ly.dh);
  const bool qhl = attn_hilo & 2;  // ATTN_HILO 3: q's bf16 remainder too (bf16 KV only)
  e.k(qhl ? g.pso_fc("attn_prep", {{20, false}, {24, true}}) : kvk("attn_prep")).buf(0, proj).buf(1, ly.q_norm).buf(2, ly.k_norm).buf(3, qbuf).buf(4, kc[ly.idx])
      .buf(5, vc[ly.idx]).buf(6, io.block_table).buf(7, io.pos).args(8, aa).buf(9, io.tseq).buf(10, ks[ly.idx])
      .buf(11, vs[ly.idx]).buf(12, io.rpos);
  if (qhl) e.buf(13, qlo);
  e.groups(S3(cfg.hq + ly.hkv, T), S3(ly.dh));
  if (ly.has_qsa && qsa_on) encode_qsa(e, ly, T);
  if (use_gqa) {
    const BufRef& pos = n_tree ? io.apos : io.pos;  // tree rows: the committed context only (attn_tree adds the rest)
    // One threadgroup per (kv head, sequence, split of positions); enough splits to fill the GPU.
    int units = std::max(1, attn_units);
    static int split_len = knob::i(KN::ATTN_SPLIT_LEN);  // min positions per split
    // ~1024 threadgroups per layer: 2048 made a lone 64k verify block write and merge 256 splits of partials
    // (36.9 -> 35.1 ms per step at 64k, 30.6 -> 30.1 at 32k, 8k unchanged).
    static int split_tgs = knob::i(KN::ATTN_SPLIT_TGS);
    static int split_tgs_mpp = knob::i(KN::ATTN_SPLIT_TGS_MPP);
    // attn_mpp alone (one long verify block) does best with few, long splits (4 kv heads x 32 splits).
    static int split_tgs_mpp32 = knob::i(KN::ATTN_SPLIT_TGS_MPP32);
    // One sequence alone: two threadgroups per GPU core (160 on the 80-core M5 Ultra: 256k x 1 R8 38.5 -> 36.4 ms,
    // 128k 30.8 -> 29.9, 32k unchanged). With 2-4 sequences 160 was 20-25% slower than 128 at 128k, so only here.
    static int split_tgs_one = knob::i(KN::ATTN_SPLIT_TGS_ONE, std::max(128, 2 * gpu_cores()));
    int tgs = (any_mpp || any_mpp32) && !any_nax && !any_multi && !any_chunk ? (any_mpp32 ? split_tgs_mpp32 : split_tgs_mpp) : split_tgs;
    if ((any_mpp || any_mpp32) && !any_nax && !any_multi && !any_chunk && attn_units == 1) tgs = split_tgs_one;
    // Flash-Next (GQ 12): shorter splits (FN_SPLIT_ROW / FN_SPLIT_MULTI positions), 2k context B=1: decode step
    // 12.7 -> 12.1 ms, 4-row verify 24.2 -> 19.4 (2026-11-01 night). ATTN_SPLIT_LEN still overrides.
    // (multi-row blocks: at most 64 splits; 8k x 4 rows: 32-position splits 26.3 ms, 256 24.3).
    const int slen = cfg.qwen4 && !knob::set(KN::ATTN_SPLIT_LEN)
                         ? (any_multi ? std::max(fn_split_multi, (max_ctx + 63) / 64) : fn_split_row) : split_len;
    int splits = std::max(1, std::min({(tgs + ly.hkv * units - 1) / (ly.hkv * units),
                                       (max_ctx + slen - 1) / slen, std::max(1, kAttnPartRows / T)}));
    // Flash-Next prefill chunks with QSA union tiles: every sparse row counts as a unit above, which leaves one
    // split, i.e. 2 threadgroups per tile and batches of qsa_umax tiles one after another; FN_QSA_SPLITS more.
    if (cfg.qwen4 && qsa_nu && qsa_maxn > kMaxBlock && fn_qsa_splits > splits)
      splits = std::max(splits, std::min(fn_qsa_splits, kAttnPartRows / T));
    const int align = any_mpp || any_mpp32 ? 128 : KV_BLOCK;  // attn_mpp works in 128-key groups
    int chunk = ((max_ctx + splits - 1) / splits + align - 1) / align * align;
    // ROW_INV: splits of exactly split_len keys from position 0, whatever the step's rows and max_ctx, so a row's
    // partials (and attn_combine's fixed-order merge, which skips the empty trailing splits) depend on its own position
    // only. Past the partials scratch (splits x T > kAttnPartRows: e.g. > 32k context at 64 rows) the chunk grows in
    // whole split_len multiples, and those steps are not row-invariant (warned once).
    if (step_rinv) {
      const int cap = std::max(1, kAttnPartRows / T);
      chunk = split_len;
      splits = (max_ctx + chunk - 1) / chunk;
      if (splits > cap) {
        static bool said = false;
        if (!said) { said = true; fprintf(stderr, "inferd: ROW_INV: %d keys x %d rows exceed the attention partials; longer splits (not row-invariant)\n", max_ctx, T); }
        chunk = ((max_ctx + cap - 1) / cap + split_len - 1) / split_len * split_len;
        splits = (max_ctx + chunk - 1) / chunk;
      }
    }
    // Cascade: own splits as computed, plus sh_splits slots for the shared prefix (attn_shared).
    static int sh_tgs = knob::i(KN::CASCADE_TGS);
    int sh_splits = 0;
    if (cascade) {
      sh_splits = std::max(1, std::min(64, (sh_tgs + ly.hkv * sh_tiles - 1) / (ly.hkv * sh_tiles)));
      if ((splits + sh_splits) * T > kAttnPartRows) sh_splits = 0;
    }
    const bool casc = cascade && sh_splits > 0;
    dbg_splits = splits + sh_splits;
    GqaArgs qa{T, cfg.hq, ly.hkv, ly.dh, max_blocks, splits + sh_splits, chunk, ly.proj, cfg.attn_scale(ly.dh),
               nax_tiles, casc ? splits : 0, kv_ns(), ly.window, ly.gated};
    if (!fn_row1 || n_mode0) {  // FN_ATTN_ROW1: not encoded when no row of the step is on the single-row kernel
      e.k(kvk((std::string("attn_gqa_row") + sfx).c_str())).buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table)
          .buf(4, pos).buf(5, io.tseq).buf(6, attn_part).args(7, qa).buf(8, rflag).buf(9, ks[ly.idx])
          .buf(10, vs[ly.idx]);
      e.groups(S3(ly.hkv, T, splits), S3(128));
    }
    if (any_multi) {
      e.k(kvk((std::string("attn_gqa") + sfx).c_str())).buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table)
          .buf(4, pos).buf(5, io.seq_start).buf(6, attn_part).args(7, qa).buf(8, rflag).buf(9, io.seq_len)
          .buf(10, ks[ly.idx]).buf(11, vs[ly.idx]);
      const int gd = cfg.hq / ly.hkv * ly.dh;  // GROWS in attn_gqa
      e.groups(S3(ly.hkv, S, splits), S3(32, gd <= 1536 ? 8 : gd <= 3072 ? 4 : 2, 1));
    }
    if (cfg.qwen4 && any_mpp) {  // Flash-Next: attn_fn (12 heads per kv head x <= 4 rows = 48 packed rows)
      const bool iq = kv8 && attn_iq;
      e.k(fn_gq_name(iq ? "fn_q_pack_i8_g12" : "fn_q_pack_g12", cfg.hq / ly.hkv).c_str()).buf(0, qbuf).buf(1, qpack).buf(2, io.seq_start).buf(3, io.seq_len)
          .args(4, qa).buf(5, qscale);
      e.groups(S3(ly.hkv * 48, S), S3(256));
      e.k(fn_attn_name(fn_gq_name(iq ? "attn_fn_g12_kv8_iq" : kv8 ? "attn_fn_g12_kv8" : "attn_fn_g12", cfg.hq / ly.hkv).c_str()).c_str()).buf(0, qpack).buf(1, kc[ly.idx])
          .buf(2, vc[ly.idx]).buf(3, io.block_table).buf(4, pos).buf(5, io.seq_start).buf(6, attn_part).args(7, qa)
          .buf(8, rflag).buf(9, io.seq_len).buf(10, ks[ly.idx]).buf(11, vs[ly.idx]).buf(12, kbeg).buf(13, qscale);
      e.groups(S3(ly.hkv, S, splits), S3(256));
    }
    for (int r : {48, 32}) {
      if (cfg.qwen4 || (r == 48 ? !any_mpp : !any_mpp32)) continue;
      const bool iq = kv8 && attn_iq;
      // KV4: row-major query packs (_rm), Q is the left operand of S = Q K^T there
      // Names from fixed tables (refactor P16: no string built per call; the same names as before).
      static const char* const kPack[2][2][2] = {{{"q_pack32", "q_pack32_rm"}, {"q_pack48", "q_pack48_rm"}},
                                                 {{"q_pack_i8_32", "q_pack_i8_32_rm"}, {"q_pack_i8_48", "q_pack_i8_48_rm"}}};
      static const char* const kMpp[2][3][2] = {
          {{"attn_mpp8_r32", "attn_mpp8_r32_iq"}, {"attn_mpp8_kv8_r32", "attn_mpp8_kv8_r32_iq"}, {"attn_mpp8_kv4_r32", "attn_mpp8_kv4_r32_iq"}},
          {{"attn_mpp8", "attn_mpp8_iq"}, {"attn_mpp8_kv8", "attn_mpp8_kv8_iq"}, {"attn_mpp8_kv4", "attn_mpp8_kv4_iq"}}};
      e.k(kPack[iq][r == 48][kv4]).buf(0, qbuf)
          .buf(1, qpack).buf(2, io.seq_start).buf(3, io.seq_len).args(4, qa).buf(5, qscale);
      e.groups(S3(ly.hkv * r, S), S3(256));
      if (qhl) {
        e.k(r == 48 ? "q_pack48" : "q_pack32").buf(0, qlo).buf(1, qpack_lo).buf(2, io.seq_start).buf(3, io.seq_len).args(4, qa);
        e.groups(S3(ly.hkv * r, S), S3(256));
      }
      // ATTN_HILO (bf16 KV only, so never iq): its own names, [r == 48][q hi/lo too]
      static const char* const kHl[2][2] = {{"attn_mpp8_r32_hl1", "attn_mpp8_r32_hl3"}, {"attn_mpp8_hl1", "attn_mpp8_hl3"}};
      e.k(attn_hilo ? kHl[r == 48][qhl] : kMpp[r == 48][kv4 ? 2 : kv8 ? 1 : 0][iq]).buf(0, qpack).buf(1, kc[ly.idx]).buf(2, vc[ly.idx])
          .buf(3, io.block_table).buf(4, pos).buf(5, io.seq_start).buf(6, attn_part).args(7, qa).buf(8, rflag)
          .buf(9, io.seq_len).buf(10, ks[ly.idx]).buf(11, vs[ly.idx]).buf(12, kbeg).buf(13, qscale)
          .buf(14, qhl ? qpack_lo : qpack);
      e.groups(S3(ly.hkv, S, splits), S3(256));
    }
    if (any_chunk) {
      e.k(kv4 ? "q_pack_sh_rm" : "q_pack_sh").buf(0, qbuf).buf(1, qpack_sh).buf(2, sh_rows_t).buf(3, sh_rows_j).args(4, qa);
      e.groups(S3(ly.hkv * 48, sh_tiles), S3(256));
      if (qhl) {
        e.k("q_pack_sh").buf(0, qlo).buf(1, qpack_sh_lo).buf(2, sh_rows_t).buf(3, sh_rows_j).args(4, qa);
        e.groups(S3(ly.hkv * 48, sh_tiles), S3(256));
      }
      e.k(kv4 ? "attn_shared_kv4" : kv8 ? "attn_shared_kv8" : attn_hilo ? (qhl ? "attn_shared_hl3" : "attn_shared_hl1") : "attn_shared")
          .buf(0, qpack_sh).buf(1, kc[ly.idx]).buf(2, vc[ly.idx])
          .buf(3, io.block_table).buf(4, pos).buf(5, sh_tinfo).buf(6, attn_part).args(7, qa).buf(8, sh_rows_t)
          .buf(9, sh_rows_j).buf(10, ks[ly.idx]).buf(11, vs[ly.idx]).buf(12, kbeg).buf(13, qscale)
          .buf(14, qhl ? qpack_sh_lo : qpack_sh);
      e.groups(S3(ly.hkv, sh_tiles, splits), S3(256));
    }
    if (casc) {
      e.k(kv4 ? "q_pack_sh_rm" : "q_pack_sh").buf(0, qbuf).buf(1, qpack_sh).buf(2, sh_rows_t).buf(3, sh_rows_j).args(4, qa);
      e.groups(S3(ly.hkv * 48, sh_tiles), S3(256));
      if (qhl) {
        e.k("q_pack_sh").buf(0, qlo).buf(1, qpack_sh_lo).buf(2, sh_rows_t).buf(3, sh_rows_j).args(4, qa);
        e.groups(S3(ly.hkv * 48, sh_tiles), S3(256));
      }
      e.k(kv4 ? "attn_shared_kv4" : kv8 ? "attn_shared_kv8" : attn_hilo ? (qhl ? "attn_shared_hl3" : "attn_shared_hl1") : "attn_shared")
          .buf(0, qpack_sh).buf(1, kc[ly.idx]).buf(2, vc[ly.idx])
          .buf(3, io.block_table).buf(4, pos).buf(5, sh_tinfo).buf(6, attn_part).args(7, qa).buf(8, sh_rows_t)
          .buf(9, sh_rows_j).buf(10, ks[ly.idx]).buf(11, vs[ly.idx]).buf(12, kbeg).buf(13, qscale)
          .buf(14, qhl ? qpack_sh_lo : qpack_sh);
      e.groups(S3(ly.hkv, sh_tiles, sh_splits), S3(256));
    }
    if (any_nax) {
      static const char* nx = knob::raw(KN::NAX_X);  // timing experiments (wrong results): 1, 2, 4, 8, 15
      char nk[40];
      static const bool vpre = knob::present(KN::NAX_VPRE);
      if (nax_g8) snprintf(nk, sizeof nk, "attn_paged_nax_wm%d_g8", nax_tile_rows / 16);
      else if (nax_g16) snprintf(nk, sizeof nk, "attn_paged_nax_wm%d_g16_d128", nax_tile_rows / 16);
      else snprintf(nk, sizeof nk, "attn_paged_nax_wm%d%s%s%s", nax_tile_rows / 16, nx ? "x" : "", nx ? nx : "", vpre ? "v" : "");
      e.k(kvk(nk)).buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table)
          .buf(4, pos).buf(5, io.seq_start).buf(6, attn_part).args(7, qa).buf(8, rflag).buf(9, io.seq_len)
          .buf(10, ks[ly.idx]).buf(11, vs[ly.idx]);
      e.groups(S3(ly.hkv * nax_tiles, S, splits), S3(nax_tile_rows / 16 * 4 * 32));
    }
    if (qsa_nix && ly.has_qsa && qsa_on && on("qsa") && on("xix")) {  // QSA_IX: prefill chunks' sparse rows, in place
      static const char* const kIx[2][4] = {{"qsa_ix_h1", "qsa_ix_h2", "qsa_ix_h3", "qsa_ix_h4"},
                                            {"qsa_ix_h1_kv8", "qsa_ix_h2_kv8", "qsa_ix_h3_kv8", "qsa_ix_h4_kv8"}};
      struct { int K, ratio, dense_end; } aq{cfg.qsa_topk, cfg.qsa_ratio, 0};
      e.k(qsa_ix == 2 ? (kv8 ? (ix_tail ? "qsa_nx_kv8_g8" : "qsa_nx_kv8") : (ix_tail ? "qsa_nx_g8" : "qsa_nx")) : kIx[kv8][qsa_ix_hpt - 1]).buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table).buf(4, pos)
          .buf(5, io.tseq).buf(6, attn_part).args(7, qa).buf(8, qsa_ixrows).buf(9, ks[ly.idx]).buf(10, vs[ly.idx])
          .buf(11, qsa_sel).args(12, aq);
      if (qsa_ix == 2) {  // qsa_nx(_kv8): the same bindings (only the kv8 form reads the scales), one threadgroup per (row, kv head)
        e.groups(S3(qsa_nix, ly.hkv), S3(64));
      } else {
        e.groups(S3(cfg.hq / qsa_ix_hpt, qsa_nix), S3(1024));
      }
    }
    if (n_row1 && on("row1")) {  // FN_ATTN_ROW1: one-row sequences, attention + combine + gate in one launch
      static const char* const kR1[2][4] = {{"attn_row1_h1", "attn_row1_h2", "attn_row1_h3", "attn_row1_h4"},
                                            {"attn_row1_h1_kv8", "attn_row1_h2_kv8", "attn_row1_h3_kv8", "attn_row1_h4_kv8"}};
      struct { int K, ratio, dense_end; } aq{cfg.qsa_topk, cfg.qsa_ratio, qsa_on && !qsa_dense ? cfg.qsa_dense_end() : 0x7fffffff};
      e.k(kR1[kv8][qsa_ix_hpt - 1]).buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table).buf(4, pos)
          .buf(5, io.tseq).buf(6, attn_part).args(7, qa).buf(8, row1_rows).buf(9, ks[ly.idx]).buf(10, vs[ly.idx])
          .buf(11, qsa_sel).args(12, aq).buf(13, proj).buf(14, act);
      e.groups(S3(cfg.hq / qsa_ix_hpt, n_row1), S3(1024));
    }
    const int qsa_ntile = qsa_nsp - qsa_noff;  // sparse rows on the tile / gathered paths
    if (qsa_ntile && ly.has_qsa && qsa_on && qsa_nu && qsa_maxnb <= 32768 && on("qsa")) {  // union tiles on attn_fn
      const int cap = 4 * cfg.qsa_topk, tk = qsa_P2 * KV_BLOCK;
      GqaArgs q2 = qa;
      q2.max_blocks = qsa_P2;
      q2.ns = qsa_ns2;
      q2.own_splits = 0;
      q2.qtiles = tk;  // the mask's stride (attn_fn MASK)
      // split the keys a tile can really hold (each row selects at most qsa_dense_end keys), not the pool's capacity
      // tk: from capacity, 16k decode gave chunks of 512 and only 5 of 17 splits had keys (fn-decode, 21 Nov)
      static const bool ubound = knob::i(KN::QSA_UNION_BOUND) != 0;
      const int ukeys = ubound ? std::min(tk, std::max(1, qsa_ulrows) * cfg.qsa_dense_end()) : tk;
      q2.chunk = ((ukeys + splits - 1) / splits + 127) / 128 * 128;
      const bool iq = kv8 && attn_iq && qsa_maxn <= kMaxBlock;
      for (int u0 = 0; u0 < qsa_nu; u0 += qsa_umax) {
        const int n = std::min(qsa_umax, qsa_nu - u0);
        const BufRef us = qsa_ustart.at((size_t)u0 * 4), ul = qsa_ulen.at((size_t)u0 * 4);
        struct { int K, ratio, cap; } ua{cfg.qsa_topk, cfg.qsa_ratio, cap};
        static const bool ug2 = knob::i(KN::QSA_UG2) != 0;
        // c23: steps whose tiles are all one row (plain decode) skip qsa_union; qsa_ugather2 reads qsa_sel directly
        const bool one = ug2 && qsa_ulrows == 1;
        if (!one) {
          e.k("qsa_union").buf(0, qsa_sel).buf(1, us).buf(2, ul).buf(3, pos).buf(4, qsa_ulist).buf(5, qsa_ucnt).args(6, ua);
          e.groups(S3(n), S3(1024));
        }
        struct { int ratio, max_blocks, ns, ns2, P, D, nu, cap; } ug{cfg.qsa_ratio, max_blocks, kv_ns(), qsa_ns2, qsa_P2,
                                                                    ly.dh, n, cap};
        static const int ug2y = knob::i(KN::QSA_UG2_Y);
        e.k(ug2 ? (kv8 ? "qsa_ugather2_kv8" : "qsa_ugather2") : kv8 ? "qsa_ugather_kv8" : "qsa_ugather").buf(0, kc[ly.idx]).buf(1, vc[ly.idx]).buf(2, ks[ly.idx])
            .buf(3, vs[ly.idx]).buf(4, qsa_gk).buf(5, qsa_gv).buf(6, qsa_gks).buf(7, qsa_gvs).buf(8, us).buf(9, ul)
            .buf(10, qsa_ulist).buf(11, qsa_ucnt).buf(12, io.block_table).buf(13, pos).buf(14, io.tseq).buf(15, qsa_gpos)
            .buf(16, qsa_gflag).buf(17, qsa_gmask).args(18, ug);
        if (ug2) {
          struct { int one, K; } oa{one ? 1 : 0, cfg.qsa_topk};
          e.buf(19, qsa_sel).args(20, oa);
        }
        if (ug2) {  // c23: 16-byte units, keys grid-strided; a tile holds <= rows x 4 K groups' tokens + its tail span
          const int U = ly.dh * (kv8 ? 1 : 2) / 16, ty = 256 / U;
          const int hold = std::min(tk, std::max(1, qsa_ulrows) * 4 * cfg.qsa_topk + 4 * cfg.qsa_ratio);
          const int Y = (std::min(ug2y, hold) + ty - 1) / ty * ty;
          e.threads(S3(U, Y, ly.hkv * n), S3(U, ty, 1));
        } else {
          e.threads(S3(ly.dh / 4, tk, ly.hkv * n), S3(64, 4, 1));
        }
        e.k(fn_gq_name(iq ? "fn_q_pack_i8_g12" : "fn_q_pack_g12", cfg.hq / ly.hkv).c_str()).buf(0, qbuf).buf(1, qsa_gq).buf(2, us).buf(3, ul).args(4, q2)
            .buf(5, qsa_gqs);
        e.groups(S3(ly.hkv * 48, n), S3(256));
        e.k(fn_attn_name(fn_gq_name(iq ? "attn_fn_g12_kv8_iq_m" : kv8 ? "attn_fn_g12_kv8_m" : "attn_fn_g12_m", cfg.hq / ly.hkv).c_str()).c_str()).buf(0, qsa_gq).buf(1, qsa_gk)
            .buf(2, qsa_gv).buf(3, qsa_gbt).buf(4, qsa_gpos).buf(5, us).buf(6, attn_part).args(7, q2)
            .buf(8, qsa_gflag).buf(9, ul).buf(10, qsa_gks).buf(11, qsa_gvs).buf(12, qsa_gmask).buf(13, qsa_gqs);
        e.groups(S3(ly.hkv, n, splits), S3(256));
      }
    } else if (qsa_ntile && !qsa_noff && ly.has_qsa && qsa_on && qsa_gmax && on("qsa")) {  // gathered: attn_fn, qsa_gmax rows at a time
      const int ns2 = qsa_ns2;
      GqaArgs q2 = qa;
      q2.max_blocks = qsa_P;
      q2.ns = ns2;
      q2.own_splits = 0;
      q2.chunk = ((cfg.qsa_dense_end() + splits - 1) / splits + 127) / 128 * 128;
      // int8 queries for decode / verify rows only, as on the dense path (prefill chunks: bf16 flash there)
      const bool iq = kv8 && attn_iq && qsa_maxn <= 8;
      for (int g0 = 0; g0 < qsa_nsp; g0 += qsa_gmax) {
        const int n = std::min(qsa_gmax, qsa_nsp - g0);
        const BufRef rws = qsa_rows.at((size_t)g0 * 4);
        struct { int K, ratio, max_blocks, ns, ns2, P, D, nsp; } ga2{cfg.qsa_topk, cfg.qsa_ratio, max_blocks, kv_ns(),
                                                                    ns2, qsa_P, ly.dh, n};
        e.k(kv8 ? "qsa_gather_kv8" : "qsa_gather").buf(0, kc[ly.idx]).buf(1, vc[ly.idx]).buf(2, ks[ly.idx])
            .buf(3, vs[ly.idx]).buf(4, qsa_gk).buf(5, qsa_gv).buf(6, qsa_gks).buf(7, qsa_gvs).buf(8, rws)
            .buf(9, qsa_sel).buf(10, io.block_table).buf(11, pos).buf(12, io.tseq).buf(13, qsa_gpos).buf(14, qsa_gflag)
            .buf(15, qsa_gstart).buf(16, qsa_glen).args(17, ga2);
        e.threads(S3(ly.dh / 4, qsa_P * KV_BLOCK, ly.hkv * n), S3(64, 4, 1));
        e.k(fn_gq_name(iq ? "fn_q_pack_i8_g12" : "fn_q_pack_g12", cfg.hq / ly.hkv).c_str()).buf(0, qbuf).buf(1, qsa_gq).buf(2, qsa_gstart)
            .buf(3, qsa_glen).args(4, q2).buf(5, qsa_gqs);
        e.groups(S3(ly.hkv * 48, n), S3(256));
        e.k(fn_attn_name(fn_gq_name(iq ? "attn_fn_g12_kv8_iq" : kv8 ? "attn_fn_g12_kv8" : "attn_fn_g12", cfg.hq / ly.hkv).c_str()).c_str()).buf(0, qsa_gq).buf(1, qsa_gk)
            .buf(2, qsa_gv).buf(3, qsa_gbt).buf(4, qsa_gpos).buf(5, qsa_gstart).buf(6, attn_part).args(7, q2)
            .buf(8, qsa_gflag).buf(9, qsa_glen).buf(10, qsa_gks).buf(11, qsa_gvs).buf(12, qsa_gkb).buf(13, qsa_gqs);
        e.groups(S3(ly.hkv, n, splits), S3(256));
      }
    } else if (qsa_ntile && (!qsa_noff || ix_tail) && ly.has_qsa && qsa_on) {  // QSA rows (mode 7): their selected groups and tail
      // (ix_tail: the first qsa_ntile entries of qsa_rows; the indexed rows after them took QSA_IX above)
      struct { int K, ratio; } aq{cfg.qsa_topk, cfg.qsa_ratio};
      e.k(fn_gq_name(kv8 ? "attn_qsa_g12_d256_kv8" : "attn_qsa_g12_d256", cfg.hq / ly.hkv).c_str()).buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx])
          .buf(3, io.block_table).buf(4, pos).buf(5, io.tseq).buf(6, attn_part).args(7, qa).buf(8, qsa_rows)
          .buf(9, ks[ly.idx]).buf(10, vs[ly.idx]).buf(11, qsa_sel).args(12, aq);
      e.groups(S3(ly.hkv, qsa_ntile, splits), S3(128));
    }
    if (n_tree && !(tree_skip & 1)) {
      e.k(kv4 ? "attn_tree_kv4" : kv8 ? "attn_tree_kv8" : "attn_tree").buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table)
          .buf(4, io.pos).buf(5, io.tseq).buf(6, io.tpart).args(7, qa).buf(8, io.trow).buf(9, io.tanc).buf(10, ks[ly.idx])
          .buf(11, vs[ly.idx]).buf(12, tpi);
      e.groups(S3(cfg.hq, (T + 3) / 4), S3(128));
      e.k(rvk("attn_combine_tree")).buf(0, attn_part).buf(1, proj).buf(2, act).args(3, qa).buf(4, rflag).buf(5, shrow)
          .buf(6, io.tpart).buf(7, io.trow).buf(8, tpi);
      e.groups(S3(cfg.hq, T), S3(ly.dh));
    } else if (!fn_row1 || n_direct < T) {  // FN_ATTN_ROW1: not encoded when every row stored its own output
      e.k(rvk("attn_combine")).buf(0, attn_part).buf(1, proj).buf(2, act).args(3, qa).buf(4, rflag).buf(5, shrow);
      e.groups(S3(cfg.hq, T), S3(ly.dh));
    }
    for (auto& f : flash) encode_flash(e, ly, f);
  } else {
    e.k("attn_decode").buf(0, qbuf).buf(1, kc[ly.idx]).buf(2, vc[ly.idx]).buf(3, io.block_table).buf(4, io.pos)
        .buf(5, proj).buf(6, act).args(7, aa).buf(8, io.tseq);
    e.groups(S3(cfg.hq, T), S3(256));
  }
}
