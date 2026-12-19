// Speculative decoding with Qwen3.8-Flash-Next's own MTP head (mtp.*, loaded into Qwen35 by MTP=1 / DRAFT=mtp).
//
// The head: fused = fc_embedding(norm_e(embed(token))) broadcast to every hyper stream + fc_hidden(norm_h(hidden))
// per stream (norm_h is ONE RMS norm over all hc * H columns), then one gated-attention + MoE decoder layer with
// hyper-connections and its own KV pool, then its own mixer; logits through the target's lm_head. An MTP row at
// position p takes (token at p + 1, hidden at p) and predicts the token at p + 2; its KV sits at position p (causal,
// the target's rope). For committed positions `hidden` is the target's pre-mixer state hx; for draft passes it is
// the previous pass's MTP pre-mixer output.
//
// Per step, all on the GPU in the step's command buffer (no host round trip):
//   1. draft (encode_draft): for each speculated sequence with committed length c and staged token x_c, pass 0 at
//      p = c - 1 with (x_c, the target hidden saved for its slot) -> d1; pass j at p = c - 1 + j with (d_j, pass j-1's
//      output) -> d_{j+1}. One row per sequence per pass; drafts go straight into the target's verify rows.
//   2. the PLE n-gram ids of the verify rows are recomputed from the drafts (ids_fix).
//   3. the target step (verify: accept, GDN / PLE-conv replay).
//   4. context (encode_context), over every row of the step: the next token (prefill: the prompt's; verify rows:
//      the accepted draft or the bonus token, from tok / commit / emit) with the target's hx row -> MTP KV at that
//      position. Rows past the accepted ones write junk KV at positions the next cycle rewrites before reading.
//      Each sequence's last committed row's hx is kept per slot for the next pass 0.
// Positions >= c written by draft passes are provisional: step 4 rewrites them.
//
// Refactor P13: a spec::Drafter (src/spec/drafter.h) to the runtime; P13b: the scheduler sees only MtpDrafter
// (src/core/mtp.h). The head's weights are a spec::MtpHead (src/spec/mtp_head.h) and its layer and mixer run through
// the target's spec::LayerRunner. Step planning (pass batches, the step's io rows, the n-gram table) still reads
// Qwen35 directly: this file is Flash-Next model code.
#pragma once
#include "../../qwen35.h"
#include "../../core/config.h"
#include "../../core/mtp.h"
#include "../../backend/metal/backend.h"
#include "../../spec/mtp_head.h"

struct MtpHeadDrafter final : MtpDrafter {
  Gpu& g;
  Qwen35& m;
  spec::LayerRunner& run;
  spec::MtpHead& head;
  int H, HH;
  BufRef th;              // [n_slots, HH] target pre-mixer hidden at each sequence's last committed position
  BufRef hs;              // MTP hyper state [R, HH] (swapped in as Qwen35::hx while the MTP layer runs)
  BufRef hn, fh;          // norm_h(hidden), fc_hidden(.) [R, HH]
  BufRef ee, en, fe;      // embedding, norm_e(.), fc_embedding(.) [R, H]
  BufRef hin;             // [max_seqs, HH] pass 0's hidden (gathered from th)
  BufRef dpred, vrow;     // per draft sequence: argmax, the main batch row of its staged token
  BufRef hist, ngtab;     // per main sequence: the 2 tokens before its first row; the n-gram hash table
  BufRef ids_chk;         // MTP_IDS_CHECK: GPU ids for every row, compared with the host's
  // Fold (MtpDrafter::fold): the fold's logits are taken at the context pass: d1 (MtpDrafter::d1s) and the MTP state
  // per slot, so the next cycle starts at pass 1 (one MTP layer pass fewer per cycle).
  BufRef flog;            // the fold's logits [max_seqs, vocab]
  BufRef xs;              // per slot: the folded row's MTP output [HH]
  BufRef lastp;           // per main sequence: 1 = its last row is a completed greedy prompt (next = the target's argmax)
  BufRef next;            // [max_tokens] context rows' next tokens (host-filled: MtpDrafter::next_rows)
  BufRef d1s;             // per slot: the folded row's argmax (the next cycle's first draft: MtpDrafter::d1)
  std::vector<Qwen35::BatchState> passes;
  core::StepHost pass_host;  // a draft pass's step (set_batch into passes[j])

  static spec::MtpHead& head_of(Qwen35& m) {
    if (!m.mtp_head) { fprintf(stderr, "MTP: the model has no MTP head loaded\n"); exit(1); }
    return *m.mtp_head;
  }
  // Qwen4-35B-A3B on the Mac: every verify row routes to its own 8 of 256 experts and a decode step is bound by the
  // weights it reads, so what pays is at most ~8 verify rows a step: 3 drafts (4 rows) up to 2 decoders, 1 draft (2 rows)
  // for 3-4, none above 4 (MTP_MAX_DEC and MTP_WIDE override). M5 Pro, UD-IQ4_XS, exact, quick64 8k, tok/s drafted vs
  // plain: 1 agent 4 rows 165 vs 67; 2 agents 4 rows 178 vs 105; 4 agents 4 rows 82, 2 rows 258, plain 148; 8 agents
  // 4 rows 111, 2 rows 163, plain 213 (results/mac-q4-mtp-2026-12-05).
  static constexpr int kQ4MaxDec = 4, kQ4WideN = 2, kQ4SmallK = 1;
  MtpHeadDrafter(Gpu& g, Qwen35& m) : g(g), m(m), run(m), head(head_of(m)) {
    max_dec = knob::i(KN::MTP_MAX_DEC) >= 0 ? knob::i(KN::MTP_MAX_DEC) : m.cfg.qwen4_moe ? kQ4MaxDec : 0;
    if (m.cfg.qwen4_moe && !knob::present(KN::MTP_WIDE)) { wide_n = kQ4WideN; wide_L = 2; }
    // Above max_dec nothing drafts, yet the head's context pass (fuse + its MoE layer over every row) cost 7% at 8
    // agents (M5 Pro 8k: 190.0 vs 207.6 plain; skipping it 201.8; 16 agents 285.3 / 300.6): skipped there for Qwen4.
    ctx_skip = m.cfg.qwen4_moe;
    int K = knob::i(KN::MTP_K);
    // Qwen4-35B-A3B on GPUs with neural accelerators under 40 cores (Mac mini M5 Pro 20, M6 12): one draft a cycle
    // (2-row verify blocks) unless MTP_K is set. A 2-row verify costs 18.2 ms against 24.1 for 4 rows on the M5 Pro
    // (q4-gap D3) and the head's 2nd / 3rd drafts are accepted too rarely to pay for theirs. Served, 1 agent, exact
    // (results/opt-2026-12-19/q4opt Q5-Q6): ctxbench decode code / prose M5 Pro 88-91 / 64-65 -> 93 / 76-80 tok/s, M6 55-56 /
    // 38-40 -> 61-62 / 52-53; quick64 1 x 4k level (M5 Pro ~150 -> ~154, M6 98.6 -> see Q6).
    if (m.cfg.qwen4_moe && !knob::user_set(KN::MTP_K) && g.nax && g.cores < 40) K = kQ4SmallK;
    block = std::max(2, std::min(kMaxBlock, K + 1));
    if (m.cfg.qwen4_moe && block > 8) {  // the Scheduler's q4_rows: Qwen4-35B-A3B verify blocks past 8 rows are not lossless
      fprintf(stderr, "inferd: MTP_K=%d clamped to 7 for this Qwen4 target: wider verify blocks are not lossless yet\n", K);
      block = 8;
    }
    H = m.cfg.hidden;
    HH = m.cfg.hc * H;
    const size_t R = m.max_tokens;
    th = g.alloc((size_t)m.n_slots * HH * 2);
    memset(th.ptr<char>(), 0, (size_t)m.n_slots * HH * 2);
    hs = g.alloc(R * HH * 2);
    hn = g.alloc(R * HH * 2);
    fh = g.alloc(R * HH * 2);
    ee = g.alloc(R * H * 2);
    en = g.alloc(R * H * 2);
    fe = g.alloc(R * H * 2);
    next = g.alloc(R * 4);
    hin = g.alloc((size_t)m.max_seqs * HH * 2);
    dpred = g.alloc(m.max_seqs * 4);
    vrow = g.alloc(m.max_seqs * 4);
    hist = g.alloc(m.max_seqs * 2 * 4);
    xs = g.alloc((size_t)m.n_slots * HH * 2);
    d1s = g.alloc(m.n_slots * 4);
    if (fold) flog = g.alloc((size_t)m.max_seqs * m.cfg.vocab * 2);
    lastp = g.alloc(m.max_seqs * 4);
    if (m.ple_ids_buf.buf) {
      auto t = m.ngram.table();
      ngtab = g.alloc(t.size() * 8);
      memcpy(ngtab.ptr<char>(), t.data(), t.size() * 8);
      if (ids_check) ids_chk = g.alloc(R * m.ngram.heads * 4);
    }
    for (int j = 0; j < kMaxBlock; j++) passes.push_back(m.alloc_batch(m.max_seqs));
  }

  // hs [T, HH] = fc_embedding(norm_e(embed(toks))) per stream + fc_hidden(norm_h(hidden)).
  void fuse(Enc& e, const BufRef& toks, const BufRef& hidden, int T) {
    EmbedArgs ea{H};
    const QLinear& em = m.embed;
    e.k(em.bits == 16 ? "embed16" : em.bits == 8 ? "embed8" : "embed4").buf(0, toks).buf(1, em.wq).buf(2, em.s)
        .buf(3, em.b).buf(4, ee).args(5, ea);
    e.threads(S3(H, T), S3(256));
    struct { int H, hc, in_stride; float eps; } ne{H, 1, H, m.cfg.eps}, nh{HH, 1, HH, m.cfg.eps};
    e.k("hc_norm").buf(0, ee).buf(1, head.norm_e).buf(2, en).args(3, ne);
    e.groups(S3(1, T), S3(1024));
    e.k("hc_norm").buf(0, hidden).buf(1, head.norm_h).buf(2, hn).args(3, nh);
    e.groups(S3(1, T), S3(1024));
    m.lin.a8_ready = false;
    m.gemm(e, en, head.fc_e, fe, T, 0);
    m.gemm(e, hn, head.fc_h, fh, T * m.cfg.hc, 0);  // [T, hc * H] is [T * hc, H]: every stream separately
    m.lin.flush_split(e);
    struct { int H, hc; } fa{H, m.cfg.hc};
    e.k("mtp_fuse").buf(0, fe).buf(1, fh).buf(2, hs).args(3, fa);
    e.threads(S3(H, T), S3(256));
  }

  // The MTP decoder layer over the current batch's T rows (S sequences), on hs.
  void layer(Enc& e, id<MTLCommandBuffer> __strong& cb, int T, int S) { run.run_layer(e, cb, head.ly, hs, T, S); }

  // MtpDrafter::encode_draft. folded: every sequence's d1 and pass-0 state are in d1s / xs (from the last step's
  // context pass).
  int* next_rows() override { return next.ptr<int>(); }
  const int* d1() const override { return d1s.ptr<int>(); }
  // MtpDrafter on the step recorder: the same calls on its open compute pass and command buffer.
  void encode_draft(ops::StepRecorder& r, const std::vector<DraftSeq>& ds, int npass, bool folded = false) override {
    metal::StepRecorder& mr = metal::rec(r);
    encode_draft(mr.enc(), mr.cb, ds, npass, folded);
  }
  void ids_fix(ops::StepRecorder& r, const std::vector<std::array<int, 2>>& h2, int maxn, bool any_spec) override {
    ids_fix(metal::rec(r).enc(), h2, maxn, any_spec);
  }
  void ids_all(ops::StepRecorder& r, int S, int maxn) override { ids_all(metal::rec(r).enc(), S, maxn); }
  void encode_context(ops::StepRecorder& r, int T, int S, bool any_spec, const std::vector<int>& last_prompt) override {
    metal::StepRecorder& mr = metal::rec(r);
    encode_context(mr.enc(), mr.cb, T, S, any_spec, last_prompt);
  }

  void encode_draft(Enc& e, id<MTLCommandBuffer> __strong& cb, const std::vector<DraftSeq>& ds, int npass,
                    bool folded = false) {
    const int S = (int)ds.size();
    if (!S || npass <= 0) return;
    npass = std::min(npass, kMaxBlock);
    for (int b = 0; b < S; b++)  // mtpguard: the chain writes MTP KV at pos - 1 + j for j < npass; the table must cover it
      if (ds[b].blocks && (ds[b].pos - 1 + npass - 1) / KV_BLOCK >= (int)ds[b].blocks->size()) {
        fprintf(stderr, "%s: slot %d draft chain reaches position %d (block %d) but only %zu blocks are allocated\n", "MtpHeadDrafter::encode_draft",
                ds[b].slot, ds[b].pos - 1 + npass - 1, (ds[b].pos - 1 + npass - 1) / KV_BLOCK, ds[b].blocks->size());
        abort();
      }
    Qwen35::BatchState main = m.save_batch();
    // StepHost::add reads tok[-1] and tok[-2] of every sequence's token pointer (the n-gram context before its first
    // row), so each staged token sits after kCtxBefore readable ints, 0 here (the MTP passes take no context from the
    // host). With a bare vector<int>(S) that read went before the allocation for sequence 0: a bus error whenever the
    // block opened a heap region (Mac Studio M5 Ultra, 4 Dec 2026: two crashes in StepHost::add, the token pointer at
    // the first address of a region below 12 GiB of reserved space), and otherwise whatever the heap held there.
    constexpr int CB = core::StepHost::kCtxBefore, W1 = CB + 1;
    std::vector<int> toks((size_t)S * W1, 0);
    for (int b = 0; b < S; b++) {
      toks[(size_t)b * W1 + CB] = ds[b].staged;
      vrow.ptr<int>()[b] = ds[b].vrow;
    }
    for (int j = 0; j < npass; j++) {  // plan every pass into its own buffers before encoding any
      passes[j].cascade = false;
      m.load_batch(passes[j]);
      std::vector<core::SeqStep> w;
      for (int b = 0; b < S; b++) w.push_back({ds[b].slot, ds[b].blocks, ds[b].pos - 1 + j, &toks[(size_t)b * W1 + CB], 1, false});
      pass_host.assign(w);
      m.set_batch(pass_host);
      passes[j] = m.save_batch();
    }
    // MTP_DVOCAB (drafter-only, fn-decode): draft from the first N vocabulary rows of the lm_head (BPE ids are roughly
    // by frequency); a draft outside them is simply rejected by verify. 0 = the full vocabulary.
    static const int dv0 = knob::i(KN::MTP_DVOCAB);
    const int dvoc = dv0 > 0 && dv0 < m.cfg.vocab ? dv0 / 64 * 64 : m.cfg.vocab;
    const QLinear lm = dvoc < m.cfg.vocab ? rows_of(m.lm_head, 0, dvoc) : m.lm_head;
    int j0 = 0;
    if (folded) {  // d1 into the verify row and pass 1's token; pass 1's hidden = the folded row's MTP state
      m.load_batch(passes[0]);
      struct { int HH, S, has_next; } fa{HH, S, npass > 1};
      e.k("mtp_fold_in").buf(0, d1s).buf(1, xs).buf(2, m.io.slot).buf(3, vrow).buf(4, main.tok)
          .buf(5, npass > 1 ? passes[1].tok : dpred).buf(6, hs).args(7, fa);
      e.threads(S3(HH, S), S3(256));
      j0 = 1;
    }
    for (int j = j0; j < npass; j++) {
      m.load_batch(passes[j]);
      if (j == 0) {  // pass 0's hidden: the target's, saved per slot by the last step
        struct { int H; } gr{HH};
        e.k("hc_gather_rows").buf(0, th).buf(1, m.io.slot).buf(2, hin).args(3, gr);
        e.threads(S3(HH, S), S3(256));
      }
      fuse(e, m.io.tok, j == 0 ? hin : hs, S);
      layer(e, cb, S, S);
      run.run_mixer(e, head.mixer, hs, S, m.blk_out);
      m.lin.a8_ready = false;
      m.gemm(e, m.blk_out, lm, m.io.logits, S, 0);
      m.lin.flush_split(e);
      e.k("row_argmax").buf(0, m.io.logits).buf(1, dpred).args(2, dvoc);
      e.groups(S3(S), S3(1024));
      struct { int j, has_next, S; } pa{j, j + 1 < npass, S};
      e.k("mtp_put").buf(0, dpred).buf(1, j + 1 < npass ? passes[j + 1].tok : dpred).buf(2, main.tok).buf(3, vrow)
          .args(4, pa);
      e.threads(S3(S), S3(64));
    }
    m.load_batch(main);
  }

  // Recompute the PLE n-gram ids of speculative sequences' rows (main batch) from the drafts now in m.tok.
  // h2[b] = {token at pos0 - 1, token at pos0 - 2} of main sequence b (anything when that position is < 0).
  void ids_fix(Enc& e, const std::vector<std::array<int, 2>>& h2, int maxn, bool any_spec) {
    if (!m.ple_ids_buf.buf || h2.empty()) return;
    const int S = (int)h2.size();
    for (int b = 0; b < S; b++) { hist.ptr<int>()[2 * b] = h2[b][0]; hist.ptr<int>()[2 * b + 1] = h2[b][1]; }
    if (!any_spec) return;
    struct { int heads_per, ngram, heads, eos, all; } na{m.ngram.heads_per, m.ngram.ngram, m.ngram.heads, m.ngram.eos, 0};
    e.k("ple_ids_gpu").buf(0, m.io.tok).buf(1, m.io.seq_start).buf(2, m.io.seq_len).buf(3, m.io.spec).buf(4, m.io.pos).buf(5, hist)
        .buf(6, ngtab).buf(7, m.ple_ids_buf).args(8, na);
    e.threads(S3(m.ngram.heads, maxn, S), S3(m.ngram.heads, 1, 1));
  }
  // MTP_IDS_CHECK: the GPU ids of every row (into ids_chk), for comparison with the host's after the step.
  void ids_all(Enc& e, int S, int maxn) {
    if (!ids_chk.buf) return;
    struct { int heads_per, ngram, heads, eos, all; } na{m.ngram.heads_per, m.ngram.ngram, m.ngram.heads, m.ngram.eos, 1};
    e.k("ple_ids_gpu").buf(0, m.io.tok).buf(1, m.io.seq_start).buf(2, m.io.seq_len).buf(3, m.io.spec).buf(4, m.io.pos).buf(5, hist)
        .buf(6, ngtab).buf(7, ids_chk).args(8, na);
    e.threads(S3(m.ngram.heads, maxn, S), S3(m.ngram.heads, 1, 1));
  }
  // MTP_IDS_CHECK, after the step has completed: the n-gram ids the step used (ids_fix) and the GPU hash of every row
  // (ids_all) against the host's hash. Per sequence: its first row, position, rows and the two tokens before it.
  void report_ids(const std::vector<IdsRows>& seqs) const override {
    if (!m.ple_ids_buf.buf) return;
    const int nh = m.ngram.heads;
    long bad_fix = 0, bad_all = 0, rows = 0;
    for (const IdsRows& q : seqs) {
      const int r0 = q.r0, p0 = q.p0, n = q.n;
      std::vector<int> t{q.t2, q.t1};
      for (int k = 0; k < n; k++) t.push_back(m.io.tok.ptr<int>()[r0 + k]);  // the drafts, for verify rows
      std::vector<int> ref((size_t)n * nh);
      m.ngram.ids(t.data() + 2, p0, n, ref.data());
      for (int k = 0; k < n * nh; k++) {
        bad_fix += m.ple_ids_buf.ptr<int>()[(size_t)r0 * nh + k] != ref[k];
        bad_all += ids_chk.ptr<int>()[(size_t)r0 * nh + k] != ref[k];
      }
      rows += n;
    }
    fprintf(stderr, "mtp ids check: %ld rows, %ld wrong ids in the step, %ld wrong from the GPU hash\n", rows, bad_fix, bad_all);
  }

  // After the target step over T rows of S sequences: save each sequence's last committed hx row, then run the MTP
  // layer over every row with its next token (host-filled `next`, fixed on the GPU for speculative sequences).
  // last_prompt[b]: sequence b's last row completes a greedy prompt (its next token is the target's argmax).
  void encode_context(Enc& e, id<MTLCommandBuffer> __strong& cb, int T, int S, bool any_spec,
                      const std::vector<int>& last_prompt) {
    struct { int HH; } sa{HH};
    e.k("mtp_save_h").buf(0, m.hx).buf(1, m.io.commit).buf(2, m.io.seq_start).buf(3, m.io.slot).buf(4, th).args(5, sa);
    e.threads(S3(HH, S), S3(256));
    bool any_last = false;
    for (int b = 0; b < S; b++) { lastp.ptr<int>()[b] = last_prompt[b]; any_last |= last_prompt[b] != 0; }
    if (any_spec || (fold && any_last)) {
      e.k("mtp_next_spec").buf(0, m.io.tok).buf(1, m.io.commit).buf(2, m.io.emit).buf(3, m.io.seq_start).buf(4, m.io.seq_len)
          .buf(5, m.io.spec).buf(6, next).buf(7, m.io.pred).buf(8, m.io.out_base).buf(9, lastp);
      e.threads(S3(S), S3(64));
    }
    fuse(e, next, m.hx, T);
    layer(e, cb, T, S);
    if (!fold || !(any_spec || any_last)) return;
    // Each sequence's last committed row: its MTP state per slot and (mixer, lm_head, argmax) its d1.
    e.k("mtp_fold_out").buf(0, hs).buf(1, m.io.commit).buf(2, m.io.seq_start).buf(3, m.io.slot).buf(4, xs).buf(5, hin).args(6, sa);
    e.threads(S3(HH, S), S3(256));
    run.run_mixer(e, head.mixer, hin, S, m.blk_out);
    m.lin.a8_ready = false;
    static const int dv0 = knob::i(KN::MTP_DVOCAB);
    const int dvoc = dv0 > 0 && dv0 < m.cfg.vocab ? dv0 / 64 * 64 : m.cfg.vocab;
    m.gemm(e, m.blk_out, dvoc < m.cfg.vocab ? rows_of(m.lm_head, 0, dvoc) : m.lm_head, flog, S, 0);  // not m.logits: the host samples from it
    m.lin.flush_split(e);
    e.k("row_argmax").buf(0, flog).buf(1, dpred).args(2, dvoc);
    e.groups(S3(S), S3(1024));
    e.k("mtp_scatter_slot").buf(0, dpred).buf(1, m.io.slot).buf(2, d1s).args(3, S);
    e.threads(S3(S), S3(64));
  }
};
