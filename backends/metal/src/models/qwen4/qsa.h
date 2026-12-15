// Flash-Next QSA sparse attention: the indexer encode.
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline void Qwen35::encode_qsa(Enc& e, const Layer& ly, int T) {
  if (!on("qsa")) return;  // SKIP=qsa: timing only (attention reads stale selections)
  const QsaLoc& lc = qsa_loc[ly.idx];
  const int Hi = cfg.qsa_heads, Di = cfg.qsa_dim;
  struct { int T, Hi, Di, rot, rpair, rden; float theta, eps; int max_blocks, ratio, raw_blk, pool_blk, stride; } qa{
      T, Hi, Di, ly.rot, ly.rot / 2, ly.rot, ly.theta, cfg.eps, max_blocks, cfg.qsa_ratio, qsa_blk, qsa_blk,
      (Hi + 1) * Di};
  if (ly.iproj_fused) qa.stride = ly.proj;  // index rows inside in_proj's output
  e.k("qsa_prep").buf(0, ly.iproj_fused ? proj.at((size_t)ly.iproj_fused * 2) : qsa_proj).buf(1, ly.iqn).buf(2, ly.ikn).buf(3, qsa_iq).buf(4, lc.raw).buf(5, lc.pool)
      .buf(6, io.block_table).buf(7, io.pos).buf(8, io.tseq).buf(9, io.rpos).buf(10, io.seq_start).args(11, qa);
  e.groups(S3(Hi + 1, T), S3(Di));
  if (!qsa_nsp) return;
  const int nsc = qsa_maxnb, G = std::max(1, (int)std::min<size_t>(qsa_nsp, qsa_sc_bytes / ((size_t)nsc * 4)));
  for (int r0 = 0; r0 < qsa_nsp; r0 += G) {
    const int n = std::min(G, qsa_nsp - r0);
    struct { int Hi, Di, max_blocks, ratio, pool_blk, row0, nsc; } sa{Hi, Di, max_blocks, cfg.qsa_ratio, qsa_blk, r0, nsc};
    // QSA_SCORE_NX: runs of a prefill chunk's rows (one sequence, more than kMaxBlock rows) on the tensor units, every
    // other run on qsa_score. A run's scores go to its rows' place in qsa_sc.
    for (int a = 0; a < n;) {
      const int key = qsa_snx && qsa_npf ? qsa_pfkey[r0 + a] : -1;
      int b = a + 1;
      if (qsa_snx && qsa_npf) while (b < n && qsa_pfkey[r0 + b] == key) b++;
      else b = n;
      sa.row0 = r0 + a;
      const BufRef sc = qsa_sc.at((size_t)a * nsc * 4);
      if (key >= 0) {
        // key tiles of 64 groups split over S threadgroups a 16-row tile: about 4,096 threadgroups in all
        const int tiles = (b - a + 15) / 16, S = std::clamp(4096 / tiles, 1, (nsc + 63) / 64);
        e.k("qsa_score_nx").buf(0, qsa_iq).buf(1, lc.pool).buf(2, io.block_table).buf(3, io.pos).buf(4, io.tseq)
            .buf(5, qsa_rows).buf(6, sc).args(7, sa).args(8, b - a);
        e.groups(S3(S, tiles), S3(128));
      } else {
        e.k("qsa_score").buf(0, qsa_iq).buf(1, lc.pool).buf(2, io.block_table).buf(3, io.pos).buf(4, io.tseq).buf(5, qsa_rows)
            .buf(6, sc).args(7, sa);
        e.groups(S3((nsc + 255) / 256, b - a), S3(256));
      }
      a = b;
    }
    sa.row0 = r0;
    struct { int K, ratio, row0, nsc; } sl{cfg.qsa_topk, cfg.qsa_ratio, r0, nsc};
    const int vpt = (nsc + 1023) / 1024;
    // Past QSA_SEL_VMAX register slots a thread (32: > 32,768 groups, > 131,072 tokens at ratio 4) the scores are
    // re-read from memory (qsa_select_mem): same selections, and faster than qsa_select_v64 at 33-64 slots (one stream,
    // 3-row step, 140k-250k tokens: 1.3-1.6 ms less a step, 7 Dec 2026). Past 64 slots only qsa_select_mem holds the row
    // (qsa_select_v64 alone considered only the first 65,536 groups: wrong output past 262k tokens).
    const bool force_mem = knob::i(KN::QSA_SEL_MEM) != 0;
    const int vmax = knob::i(KN::QSA_SEL_VMAX);
    // Two-step selection: each row is spread over its 8,192-group chunks (one threadgroup a chunk) instead of one
    // threadgroup a row. Same selections (see qsa_select_chunk). Taken by steps of at most QSA_SEL_TWO rows past 8,192
    // groups, and by any number of rows past QSA_SEL_VMAX register slots (where qsa_select_mem would run: 30-50%
    // faster there at 3-2,048 rows; between 8,192 and 32,768 groups qsa_select_v32 wins at some row counts past 32).
    // Qwen4-35B-A3B one stream, 3-row step: 90k tokens 10.60 -> 10.29 ms, 200k 11.48 -> 10.55 (7 Dec 2026). Up to
    // 32 chunks (1M tokens); rows beyond the candidate buffers go in several dispatch pairs.
    const int P = (nsc + kQsaChunk - 1) / kQsaChunk, two_max = std::min(knob::i(KN::QSA_SEL_TWO), qsa_two_rows);
    if (!force_mem && two_max > 0 && vpt > 8 && P <= 32 && (n <= two_max || vpt > vmax)) {
      const int per = qsa_two_slots / P;  // rows a dispatch pair: the candidate buffers hold qsa_two_slots chunks
      for (int s0 = 0; s0 < n; s0 += per) {
        const int m = std::min(per, n - s0);
        struct { int K, ratio, row0, nsc; } s2{cfg.qsa_topk, cfg.qsa_ratio, r0 + s0, nsc};
        e.k("qsa_select_chunk").buf(0, qsa_sc.at((size_t)s0 * nsc * 4)).buf(1, qsa_rows).buf(2, io.pos).buf(3, qsa_cv)
            .args(4, s2).buf(5, qsa_ci).buf(6, qsa_cn);
        e.groups(S3(P, m), S3(1024));
        e.k(P <= 4 ? "qsa_select_merge_v2" : P <= 8 ? "qsa_select_merge_v4" : P <= 16 ? "qsa_select_merge_v8" : "qsa_select_merge_v16")
            .buf(0, qsa_cv).buf(1, qsa_rows).buf(2, io.pos).buf(3, qsa_sel).args(4, s2).buf(5, qsa_ci).buf(6, qsa_cn);
        e.groups(S3(m), S3(1024));
      }
      continue;
    }
    e.k(force_mem || vpt > vmax ? "qsa_select_mem" : vpt <= 2 ? "qsa_select_v2" : vpt <= 8 ? "qsa_select_v8" : vpt <= 32 ? "qsa_select_v32" : "qsa_select_v64").buf(0, qsa_sc).buf(1, qsa_rows).buf(2, io.pos).buf(3, qsa_sel).args(4, sl);
    e.groups(S3(n), S3(1024));
  }
}
