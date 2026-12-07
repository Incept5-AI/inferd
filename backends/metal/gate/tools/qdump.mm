// qdump: per-position logits for the gate's quality tool (gate.py quality; from the 20 Nov quality baseline). Harness
// only: it includes this tree's engine sources (src/qwen35.h) unmodified and runs from engine/ with build/core.metallib
// (gate/tools/build.sh builds it; the 20 Nov study built the same file against 0.4.4, commit 3f273b7).
//
//   qdump <model_dir> <tokens.txt> <out_dir> <H> <R> [G=1] [P=2048]
//
// tokens.txt: "B T" then B lines of T token ids (ref_logits.py's format). For each group of G sequences (run together
// in the same ragged steps, as decode_test check does), positions [0, P) are prefilled in steps of H rows each, then
// the tail [P, T) is fed in blocks of R rows marked spec=true. Without enable_spec() (verify == false) the spec flag
// only makes the step return logits for every row of the block; the GDN state advances exactly as for a prefill chunk
// (core.metal: state is kept back only when p.verify && spec[b]). So the scored rows run the same kernels as an
// ordinary step of that many rows.
//   out_dir/s<b>.bf16: raw bf16 logits [T - P, vocab] of sequence b (row j = position P + j).
// QD_RELM=1: recompute each scored row's lm_head from the final-normed hidden state xn in slices of <= 2 rows (qmv4,
// what serving runs for a prompt's last row and for decode), then the model's final logit softcap when it has one
// (Gemma-4, Glimmer: encode_step applies it after its own lm_head; before 21 Nov the RELM rows missed it). Use it for
// prefill-chunk paths, where the step's own lm_head would see M = R rows and take W4A8 / QA8 / MLX qmm, which no
// served prefill does. Leave it off for verify paths (R = 4..8): a served verify step runs its lm_head on M = R rows,
// so the in-step logits are the real ones.
// QD_MID="M:RM" (capflip 26 Nov): the history splits at M: [0, M) in H-row steps, then [M, P) in RM-row steps (blocks of
// <= 16 rows marked spec=true like the scored tail, so they take the verify-shaped route; their logits are discarded).
// Emulates a follow-up turn's resume state: M = the previous prompt's end, [M, P) = the reply, decoded in verify blocks
// (RM = 8: the state a SNAP_CAPTURE replay snapshot holds) or re-read as one prefill chunk on resume (RM = P - M: the
// recompute a follow-up does without a snapshot there). Unset: exactly the old schedule.
// Several segments (capfast 28 Nov): QD_MID="M1:R1,M2:R2,..." (M increasing): [Mi, Mi+1) in Ri-row steps, the last to P.
// E.g. 1536:8,1984:64 = a reply decoded in 8-row blocks, then its last 64 rows re-read as one chunk: the resume a
// follow-up does WITHOUT capture from a decode snapshot (SNAP_GEN) 64 rows short of the reply's end. One segment parses
// and runs exactly as before.
// QD_IQ_HIST=0|1 (capfast 28 Nov): ATTN_IQ (int8 queries in verify attention, with KV8) for the history [0, P) only; the
// scored tail keeps the preset's / env's value. Unset: one value throughout, as before.
// QD_SEQS="0,3,5": only those sequences. DISPATCH_HIST=1 prints the kernel histogram at the end (route evidence).
#include <chrono>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include "../../src/qwen35.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void run(Gpu& g, Qwen35& m, int T, int S) {
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  m.encode_step(cb, T, S);
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "step: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "qdump");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 6) { fprintf(stderr, "usage: qdump <model> <tokens.txt> <out_dir> <H> <R> [G] [P]\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    double t0 = now();
    Checkpoint ck(argv[1]);
    std::ifstream f(argv[2]);
    int B, T;
    f >> B >> T;
    std::vector<std::vector<int>> toks(B, std::vector<int>(T));
    for (auto& r : toks) for (auto& v : r) f >> v;
    const std::string out = argv[3];
    mkdir(out.c_str(), 0755);
    const int H = atoi(argv[4]), R = atoi(argv[5]);
    const int G = argc > 6 ? atoi(argv[6]) : 1, P = argc > 7 ? atoi(argv[7]) : 2048;
    const bool relm = knob::on(KN::QD_RELM, false);
    int mid = -1, mid_r = 0;
    std::vector<std::pair<int, int>> segs;  // (start, rows per step), increasing starts
    if (const char* q = knob::raw(KN::QD_MID)) {
      std::stringstream ss(q);
      for (std::string t; std::getline(ss, t, ',');) {
        int a, r;
        if (sscanf(t.c_str(), "%d:%d", &a, &r) != 2 || a < 1 || r < 1 || (!segs.empty() && a <= segs.back().first)) {
          fprintf(stderr, "bad QD_MID %s (M:RM[,M2:RM2...], increasing M)\n", q);
          return 1;
        }
        segs.push_back({a, r});
      }
      mid = segs[0].first;
      for (auto& sg : segs) mid_r = std::max(mid_r, sg.second);
    }
    // rows per step at history position t and the end of its segment
    auto seg_at = [&](int t, int& r, int& end) {
      r = 0, end = P;
      for (size_t i = 0; i < segs.size(); i++)
        if (t >= segs[i].first) { r = segs[i].second; end = i + 1 < segs.size() ? segs[i + 1].first : P; }
    };
    std::vector<int> seqs;
    if (const char* s = knob::raw(KN::QD_SEQS)) {
      std::stringstream ss(s);
      for (std::string t; std::getline(ss, t, ',');) seqs.push_back(std::stoi(t));
    } else {
      for (int b = 0; b < B; b++) seqs.push_back(b);
    }
    if (P >= T || H < 1 || R < 1 || G < 1) { fprintf(stderr, "bad P/H/R/G\n"); return 1; }
    if (!segs.empty() && segs.back().first >= P) { fprintf(stderr, "QD_MID: M %d must be < P %d\n", segs.back().first, P); return 1; }
    int spec_r = 0;  // the widest verify-shaped (<= 16 rows) segment sizes max_seqs, as before
    for (auto& sg : segs) if (sg.second <= 16) spec_r = std::max(spec_r, sg.second);
    const int maxb = (T + KV_BLOCK - 1) / KV_BLOCK;
    const int max_tokens = G * std::max({H, R, mid_r}), max_seqs = std::max({G * R, G, G * spec_r});
    Qwen35 m(g, ck, max_tokens, max_seqs, G, G * maxb, maxb);
    const int V = m.cfg.vocab, Hd = m.cfg.hidden;
    printf("loaded in %.1f s  vocab %d  H %d R %d G %d P %d T %d  relm %d  mid %d:%d", now() - t0, V, H, R, G, P, T, relm, mid,
           segs.empty() ? 0 : segs[0].second);
    for (size_t i = 1; i < segs.size(); i++) printf(",%d:%d", segs[i].first, segs[i].second);
    printf("\n");
    printf("knobs: nax %d  kv8 %d  kv4 %d  attn_iq %d  use_w4a8 %d  w4a8_max %d  qa8_on %d  pf8_on %d  moe_qa8 %d  "
           "ane %s  state_bf16 %d  qmv_max %d  flash_rows %d  chunk_tile_max %d\n",
           (int)g.nax, (int)m.kv8, (int)m.kv4, (int)m.attn_iq, (int)m.lin.use_w4a8, m.lin.w4a8_max, m.lin.qa8_on, m.lin.pf8_on,
           m.moe_qa8, m.ane ? "on" : "off", (int)m.state_bf16, m.lin.qmv_max, m.flash_rows, m.chunk_tile_max);
    if (knob::raw(KN::QD_IQ_HIST)) printf("QD_IQ_HIST: history attn_iq %d, tail attn_iq %d\n", atoi(knob::raw(KN::QD_IQ_HIST)) != 0, (int)m.attn_iq);
    std::vector<std::vector<int>> blocks(G);
    for (int b = 0; b < G; b++)
      for (int j = 0; j < maxb; j++) blocks[b].push_back(b * maxb + j);
    double t_hist = 0, t_tail = 0;
    for (size_t s0 = 0; s0 < seqs.size(); s0 += G) {
      const int n = std::min<int>(G, seqs.size() - s0);
      std::vector<FILE*> fo(n);
      for (int i = 0; i < n; i++) {
        m.reset_slot(i);
        fo[i] = fopen((out + "/s" + std::to_string(seqs[s0 + i]) + ".bf16").c_str(), "wb");
      }
      double w0 = now();
      const bool iq_run = m.attn_iq;
      if (const char* q = knob::raw(KN::QD_IQ_HIST)) m.attn_iq = atoi(q) != 0;
      for (int t = 0, k; t < P; t += k) {
        const bool in_mid = mid >= 0 && t >= mid;
        int sr = 0, send = P;
        if (in_mid) seg_at(t, sr, send);
        k = in_mid ? std::min(sr, send - t) : std::min(H, (mid >= 0 ? mid : P) - t);
        std::vector<core::SeqStep> w;
        for (int i = 0; i < n; i++) {
          core::SeqStep sw{i, &blocks[i], t, toks[seqs[s0 + i]].data() + t, k};
          sw.spec = in_mid && sr <= 16;  // verify-shaped blocks (QD_MID), as the scored tail's
          w.push_back(sw);
        }
        run(g, m, m.set_batch(core::StepHost::of(w)), n);
      }
      m.attn_iq = iq_run;
      double w1 = now();
      t_hist += w1 - w0;
      for (int t = P; t < T; t += R) {
        const int k = std::min(R, T - t);
        std::vector<core::SeqStep> w;
        for (int i = 0; i < n; i++) {
          core::SeqStep sw{i, &blocks[i], t, toks[seqs[s0 + i]].data() + t, k};
          sw.spec = true;
          w.push_back(sw);
        }
        run(g, m, m.set_batch(core::StepHost::of(w)), n);
        if (m.io.n_out != n * k) { fprintf(stderr, "n_out %d != %d\n", m.io.n_out, n * k); return 1; }
        if (relm) {  // the scored rows' lm_head again, <= 2 rows per GEMM (qmv4), from the final-normed xn
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          for (int r = 0; r < m.io.n_out; r += 2) {
            const int rr = std::min(2, m.io.n_out - r);
            m.gemm(e, BufRef(m.xn.buf, m.xn.off + (size_t)r * Hd * 2), m.lm_head,
                   BufRef(m.io.logits.buf, m.io.logits.off + (size_t)r * V * 2), rr, 0);
          }
          if (m.cfg.softcap > 0) {  // as encode_step does after its lm_head (Gemma-4, Glimmer): mult, then cap*tanh
            struct { int n; float mult, cap; } sa{V, m.cfg.out_mult, m.cfg.softcap};
            e.k("logit_softcap").buf(0, m.io.logits).args(1, sa);
            e.threads(S3(V, m.io.n_out), S3(256));
          }
          e.end();
          [cb commit];
          [cb waitUntilCompleted];
          if (cb.error) { fprintf(stderr, "relm: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
        }
        const uint16_t* lg = m.io.logits.ptr<uint16_t>();
        for (int i = 0; i < n; i++)  // set_batch: sequence i's rows start at out_base = i * k
          fwrite(lg + (size_t)i * k * V, 2, (size_t)k * V, fo[i]);
      }
      t_tail += now() - w1;
      for (auto* fp : fo) fclose(fp);
      printf("seqs %d..%d done (history %.1f s, tail %.1f s cumulative)\n", seqs[s0], seqs[s0 + n - 1], t_hist, t_tail);
    }
    printf("total %.1f s: history %.1f s, tail %.1f s\n", now() - t0, t_hist, t_tail);
    if (Enc::hist) {
      printf("dispatch histogram:\n");
      for (auto& [k, v] : *Enc::hist) printf("  %-40s %llu\n", k.c_str(), (unsigned long long)v);
    }
    printf("pso created:");
    for (auto& [k, v] : g.psos) printf(" %s", k.c_str());
    printf("\n");
  }
  return 0;
}
