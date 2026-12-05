// Speculative decoding with GLM-5.3's own MTP layer (GLM_MTP=<dir>; weights: models/qwen35/glm_mtp_head.h).
//
// The same step plan as Flash-Next's MTP drafter (models/qwen4/mtp.h, MtpHeadDrafter), which the scheduler drives
// through MtpDrafter (src/core/mtp.h); only the head differs:
//   head(tok, hidden) = layer(eh_proj([enorm(embed(tok)) | hnorm(hidden)])), logits = lm_head(snorm(.)).
// An MTP row at position p takes (token at p + 1, hidden at p) and predicts the token at p + 2; its latent KV and
// indexer key sit at position p in the MTP pool. For committed positions `hidden` is the target's last hidden state
// after its final norm (model.norm(x), as llama.cpp's glm4-moe t_h_nextn and vLLM's deepseek_mtp take it); for draft
// passes past the first it is the previous pass's MTP output.
// Per step (all in the step's command buffer):
//   1. draft (encode_draft): pass 0 at p = c - 1 with (x_c, the target hidden saved for the slot) -> d1, pass j with
//      (d_j, pass j - 1's output) -> d_{j+1}; drafts go into the target's verify rows. With the fold (MTP_FOLD, default)
//      d1 was already computed by the last step's context pass, so depth 1 runs no MTP pass here at all.
//   2. the target step (verify, accept).
//   3. context (encode_context) over every row of the step: the next token with the target's x row -> MTP KV at that
//      position; the last committed row's x is kept per slot, and (fold) its MTP output gives the next cycle's d1.
// GLM has no PLE: ids_fix / ids_all / report_ids do nothing.
// Exactness: drafts only choose which tokens the target verifies; the output is the target's. Verify rows run the
// target at T = 2 (depth 1); GLM_ROWS2 / GLM_GU_ROWS give those rows the one-row step's bits (glm53-decode, 22 Nov).
// Context-copy chains (COPY_DRAFT) verify longer blocks, whose kernels are not row-invariant: off unless COPY_DRAFT is set
// (MtpDrafter::copy_ok).
#pragma once
#include "../../qwen35.h"
#include "../../core/config.h"
#include "../../core/mtp.h"
#include "../../backend/metal/backend.h"

struct GlmMtpDrafter final : MtpDrafter {
  Gpu& g;
  Qwen35& m;
  GlmMtpHead& head;
  int H;
  BufRef th;          // [n_slots, H] target hidden (final-normed) at each sequence's last committed position
  BufRef hf;          // [R, H] final_norm(x) of the step's rows
  BufRef hs;          // MTP hidden [R, H] (swapped in as Qwen35::x while the MTP layer runs)
  BufRef ee, cat;     // embedding [R, H]; [enorm(embed) | hnorm(hidden)] [R, 2H]
  BufRef hin, hn;     // [max_seqs, H]: a pass's / the fold's input rows; snorm(.) for the lm_head
  BufRef dpred, vrow, flog, xs, lastp, next, d1s;  // as MtpHeadDrafter
  std::vector<Qwen35::BatchState> passes;
  core::StepHost pass_host;

  static GlmMtpHead& head_of(Qwen35& m) {
    if (!m.glm_mtp_head) { fprintf(stderr, "GLM MTP: the model has no MTP layer loaded (GLM_MTP=<dir>)\n"); exit(1); }
    return *m.glm_mtp_head;
  }
  GlmMtpDrafter(Gpu& g, Qwen35& m) : g(g), m(m), head(head_of(m)) {
    const int K = knob::user_set(KN::MTP_K) ? knob::i(KN::MTP_K) : 1;  // depth 1 by default for GLM
    block = std::max(2, std::min(kMaxBlock, K + 1));
    copy_ok = false;
    max_dec = knob::i(KN::MTP_MAX_DEC) >= 0 ? knob::i(KN::MTP_MAX_DEC) : 4;  // provisional: B=8 lost (mtp2), B=2/4 to measure  // copy chains verify > 2 rows, whose kernels are not row-invariant (COPY_DRAFT=1 opts in)
    H = m.cfg.hidden;
    const size_t R = m.max_tokens;
    th = g.alloc((size_t)m.n_slots * H * 2);
    memset(th.ptr<char>(), 0, (size_t)m.n_slots * H * 2);
    hs = g.alloc(R * H * 2);
    hf = g.alloc(R * H * 2);
    ee = g.alloc(R * H * 2);
    cat = g.alloc(R * 2 * H * 2);
    next = g.alloc(R * 4);
    hin = g.alloc((size_t)m.max_seqs * H * 2);
    hn = g.alloc((size_t)m.max_seqs * H * 2);
    dpred = g.alloc(m.max_seqs * 4);
    vrow = g.alloc(m.max_seqs * 4);
    xs = g.alloc((size_t)m.n_slots * H * 2);
    d1s = g.alloc(m.n_slots * 4);
    if (fold) flog = g.alloc((size_t)m.max_seqs * m.cfg.vocab * 2);
    lastp = g.alloc(m.max_seqs * 4);
    for (int j = 0; j < kMaxBlock; j++) passes.push_back(m.alloc_batch(m.max_seqs));
  }

  // hs [T, H] = eh_proj([enorm(embed(toks)) | hnorm(hidden)]).
  void fuse(Enc& e, const BufRef& toks, const BufRef& hidden, int T) {
    EmbedArgs ea{H};
    const QLinear& em = m.embed;
    e.k(em.bits == 16 ? "embed16" : em.bits == 8 ? "embed8" : "embed4").buf(0, toks).buf(1, em.wq).buf(2, em.s)
        .buf(3, em.b).buf(4, ee).args(5, ea);
    e.threads(S3(H, T), S3(256));
    NormArgs na{H, H, 2 * H, m.cfg.eps};
    e.k("rmsnorm").buf(0, ee).buf(1, head.enorm).buf(2, cat).args(3, na);
    e.groups(S3(T), S3(1024));
    e.k("rmsnorm").buf(0, hidden).buf(1, head.hnorm).buf(2, cat.at((size_t)H * 2)).args(3, na);
    e.groups(S3(T), S3(1024));
    m.lin.a8_ready = false;
    m.gemm(e, cat, head.eh, hs, T, 0);
    m.lin.flush_split(e);
    m.lin.a8_ready = false;
  }
  // logits [S, vocab rows] = lm_head(snorm(rows [S, H])), argmax into dpred.
  void logits(Enc& e, const BufRef& rows, int S, const BufRef& out) {
    static const int dv0 = knob::i(KN::MTP_DVOCAB);
    const int dvoc = dv0 > 0 && dv0 < m.cfg.vocab ? dv0 / 64 * 64 : m.cfg.vocab;
    NormArgs na{H, H, H, m.cfg.eps};
    e.k("rmsnorm").buf(0, rows).buf(1, head.snorm).buf(2, hn).args(3, na);
    e.groups(S3(S), S3(1024));
    m.lin.a8_ready = false;
    m.gemm(e, hn, dvoc < m.cfg.vocab ? rows_of(m.lm_head, 0, dvoc) : m.lm_head, out, S, 0);
    m.lin.flush_split(e);
    m.lin.a8_ready = false;
    e.k("row_argmax").buf(0, out).buf(1, dpred).args(2, dvoc);
    e.groups(S3(S), S3(1024));
  }

  // Per-slot state (th, xs, d1s) is written by every step from its last committed row, and the MTP KV is a paged pool:
  // a resumed prompt's uncached tail rebuilds it, so GLM keeps resuming at any trie node (as plain decoding does).
  bool stateless_resume() const override { return true; }
  int* next_rows() override { return next.ptr<int>(); }
  const int* d1() const override { return d1s.ptr<int>(); }
  void encode_draft(ops::StepRecorder& r, const std::vector<DraftSeq>& ds, int npass, bool folded = false) override {
    metal::StepRecorder& mr = metal::rec(r);
    encode_draft(mr.enc(), mr.cb, ds, npass, folded);
  }
  void ids_fix(ops::StepRecorder&, const std::vector<std::array<int, 2>>&, int, bool) override {}
  void ids_all(ops::StepRecorder&, int, int) override {}
  void report_ids(const std::vector<IdsRows>&) const override {}
  void encode_context(ops::StepRecorder& r, int T, int S, bool any_spec, const std::vector<int>& last_prompt) override {
    metal::StepRecorder& mr = metal::rec(r);
    encode_context(mr.enc(), mr.cb, T, S, any_spec, last_prompt);
  }

  void encode_draft(Enc& e, id<MTLCommandBuffer> __strong& cb, const std::vector<DraftSeq>& ds, int npass, bool folded) {
    const int S = (int)ds.size();
    if (!S || npass <= 0) return;
    npass = std::min(npass, kMaxBlock);
    for (int b = 0; b < S; b++)  // mtpguard: the chain writes MTP KV at pos - 1 + j for j < npass; the table must cover it
      if (ds[b].blocks && (ds[b].pos - 1 + npass - 1) / KV_BLOCK >= (int)ds[b].blocks->size()) {
        fprintf(stderr, "%s: slot %d draft chain reaches position %d (block %d) but only %zu blocks are allocated\n", "GlmMtpDrafter::encode_draft",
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
    const int j0 = folded ? 1 : 0;
    for (int j = 0; j < npass; j++) {  // plan every pass into its own buffers before encoding any (pass 0's slots: the fold)
      passes[j].cascade = false;
      m.load_batch(passes[j]);
      std::vector<core::SeqStep> w;
      for (int b = 0; b < S; b++) w.push_back({ds[b].slot, ds[b].blocks, ds[b].pos - 1 + j, &toks[(size_t)b * W1 + CB], 1, false});
      pass_host.assign(w);
      m.set_batch(pass_host);
      passes[j] = m.save_batch();
    }
    if (folded) {  // d1 into the verify row and pass 1's token; pass 1's hidden = the folded row's MTP output
      m.load_batch(passes[0]);
      struct { int HH, S, has_next; } fa{H, S, npass > 1};
      e.k("mtp_fold_in").buf(0, d1s).buf(1, xs).buf(2, m.io.slot).buf(3, vrow).buf(4, main.tok)
          .buf(5, npass > 1 ? passes[1].tok : dpred).buf(6, hs).args(7, fa);
      e.threads(S3(H, S), S3(256));
    }
    for (int j = j0; j < npass; j++) {
      m.load_batch(passes[j]);
      if (j == 0) {  // pass 0's hidden: the target's, saved per slot by the last step
        struct { int H; } gr{H};
        e.k("hc_gather_rows").buf(0, th).buf(1, m.io.slot).buf(2, hin).args(3, gr);
        e.threads(S3(H, S), S3(256));
      }
      fuse(e, m.io.tok, j == 0 ? hin : hs, S);
      m.run_layer(e, cb, head.ly, hs, S, S);
      logits(e, hs, S, m.io.logits);
      struct { int j, has_next, S; } pa{j, j + 1 < npass, S};
      e.k("mtp_put").buf(0, dpred).buf(1, j + 1 < npass ? passes[j + 1].tok : dpred).buf(2, main.tok).buf(3, vrow)
          .args(4, pa);
      e.threads(S3(S), S3(64));
    }
    m.load_batch(main);
  }

  // After the target step over T rows of S sequences: save each sequence's last committed hidden, then the MTP layer
  // over every row with its next token; with the fold, the last committed row's MTP output and d1 per slot.
  void encode_context(Enc& e, id<MTLCommandBuffer> __strong& cb, int T, int S, bool any_spec,
                      const std::vector<int>& last_prompt) {
    struct { int HH; } sa{H};
    NormArgs na{H, H, H, m.cfg.eps};
    e.k("rmsnorm").buf(0, m.x).buf(1, m.final_norm).buf(2, hf).args(3, na);
    e.groups(S3(T), S3(1024));
    e.k("mtp_save_h").buf(0, hf).buf(1, m.io.commit).buf(2, m.io.seq_start).buf(3, m.io.slot).buf(4, th).args(5, sa);
    e.threads(S3(H, S), S3(256));
    bool any_last = false;
    for (int b = 0; b < S; b++) { lastp.ptr<int>()[b] = last_prompt[b]; any_last |= last_prompt[b] != 0; }
    if (any_spec || (fold && any_last)) {
      e.k("mtp_next_spec").buf(0, m.io.tok).buf(1, m.io.commit).buf(2, m.io.emit).buf(3, m.io.seq_start).buf(4, m.io.seq_len)
          .buf(5, m.io.spec).buf(6, next).buf(7, m.io.pred).buf(8, m.io.out_base).buf(9, lastp);
      e.threads(S3(S), S3(64));
    }
    fuse(e, next, hf, T);
    m.run_layer(e, cb, head.ly, hs, T, S);
    if (!fold || !(any_spec || any_last)) return;
    e.k("mtp_fold_out").buf(0, hs).buf(1, m.io.commit).buf(2, m.io.seq_start).buf(3, m.io.slot).buf(4, xs).buf(5, hin).args(6, sa);
    e.threads(S3(H, S), S3(256));
    logits(e, hin, S, flog);  // not m.io.logits: the host samples from it
    e.k("mtp_scatter_slot").buf(0, dpred).buf(1, m.io.slot).buf(2, d1s).args(3, S);
    e.threads(S3(S), S3(64));
  }
};
