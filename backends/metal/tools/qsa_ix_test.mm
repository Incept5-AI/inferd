// qsa_ix_test <model_dir> <tokens.txt> <L> <chunk>      (QSA_IX is forced on; KV8=1 tests the int8 KV instantiation)
//   Equality of math for the indexed in-place QSA prefill kernel (kernels/model/qsa_ix.metal), in situ: a Flash-Next
//   prefill of L tokens in chunks, and then the LAST attention layer's partials of the last chunk's sparse rows
//   (attn_part, combined on the host as attn_combine does: acc / den per (row, query head)) are compared
//     1. qsa_ix against an fp64 reference computed from the engine's own buffers (queries, paged K / V, selections),
//     2. the union tiles (the default path) against the same reference, and qsa_ix against the tiles,
//     3. QSA_IX_HPT 2 / 3 / 4 against 1 and a repeat against itself: byte-identical partials,
//     4. step independence: qsa_ix dispatched alone on a subset of the rows, in another order, with another split
//        count: every row's (acc, max, den) bytes equal the full step's, the other splits are empty.
//     5. the prefill's last-row logits, qsa_ix vs tiles (size of the change); QSA_IX_TIME=n: n interleaved rounds of
//        GPU seconds per prefill, tiles and each QSA_IX_HPT, on the one load.
//   Each path is checked against a reference computed from its own pass's buffers (the two passes' queries differ
//   in the last layer once earlier layers' attention bits differ); when the queries are byte-identical the two
//   paths are also compared directly.
#include <algorithm>
#include <cmath>
#include <fstream>
#include "tokfile.h"  // checked token-file reads (IDEAS #103)
#include "../src/qwen35.h"

static float bf(uint16_t v) { uint32_t u = (uint32_t)v << 16; float f; memcpy(&f, &u, 4); return f; }

struct Snap {
  int splits = 0;
  std::vector<float> part;      // [T][Hq][splits][D + 2]
  std::vector<uint16_t> q;      // [T][Hq][D]
  std::vector<double> out;      // [T][Hq][D] combined acc / den
  std::vector<float> logits;    // the prefill's last row
  double gpu = 0;               // GPU seconds of the whole prefill
};

int main(int argc, char** argv) {
  setenv("QSA_IX", "1", 1);
  knob::init(argc, argv, "qsa_ix_test");
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 5) { fprintf(stderr, "usage: see header\n"); return 1; }
  const int L = atoi(argv[3]), chunk = atoi(argv[4]);
  int fails = 0;
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    std::ifstream f(argv[2]);
    int nseq, Tt;
    if (!tok_header(f, argv[2], nseq, Tt)) return 1;
    if (Tt < L) { fprintf(stderr, "tokens.txt has %d tokens per sequence, need %d\n", Tt, L); return 1; }
    std::vector<int> toks(Tt);
    if (!tok_ids(f, argv[2], toks)) return 1;
    const int maxb = (L + KV_BLOCK - 1) / KV_BLOCK;
    Qwen35 m(g, ck, chunk, 1, 1, maxb, maxb);
    if (!m.qsa_on || !m.ix_ok) { fprintf(stderr, "no QSA / QSA_IX unavailable for this model\n"); return 1; }
    std::vector<int> blocks;
    for (int j = 0; j < maxb; j++) blocks.push_back(j);
    const Layer* last = nullptr;
    for (auto& ly : m.L) if (!ly.linear) last = &ly;
    const int Hq = m.cfg.hq, D = last->dh, stride = D + 2, GQ = Hq / last->hkv, K = m.cfg.qsa_topk, ratio = m.cfg.qsa_ratio;
    int Tn = 0, t0 = 0;
    bool lite = false;  // timing passes: no snapshot of the partials
    int Lrun = L, crun = chunk;
    auto pass = [&](int ix, int hpt) {
      const int L = Lrun, chunk = crun;
      m.qsa_ix = ix;
      m.qsa_ix_hpt = hpt;
      m.reset_slot(0);
      double gpu = 0;
      for (int t = 0, n = 0; t < L; t += n) {
        n = std::min(chunk, L - t);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Tn = m.set_batch(core::StepHost::of({{0, &blocks, t, toks.data() + t, n}}));
        t0 = t;
        m.encode_step(cb, Tn, 1);
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "step: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
        gpu += cb.GPUEndTime - cb.GPUStartTime;
      }
      Snap s;
      s.gpu = gpu;
      s.logits.resize(m.cfg.vocab);
      for (size_t i = 0; i < s.logits.size(); i++) s.logits[i] = bf(m.io.logits.ptr<uint16_t>()[i]);
      if (lite) return s;
      s.splits = m.dbg_splits;
      s.part.assign(m.attn_part.ptr<float>(), m.attn_part.ptr<float>() + (size_t)Tn * Hq * s.splits * stride);
      s.q.assign(m.qbuf.ptr<uint16_t>(), m.qbuf.ptr<uint16_t>() + (size_t)Tn * Hq * D);
      s.out.assign((size_t)Tn * Hq * D, 0.0);
      for (int i = 0; i < m.qsa_nsp; i++) {
        const int t = m.qsa_rows.ptr<int>()[i];
        for (int h = 0; h < Hq; h++) {
          const float* pp = &s.part[((size_t)t * Hq + h) * s.splits * stride];
          double M = -INFINITY, den = 0;
          for (int z = 0; z < s.splits; z++) M = std::max(M, (double)pp[z * stride + D]);
          for (int z = 0; z < s.splits; z++) if (pp[z * stride + D] != -INFINITY) den += pp[z * stride + D + 1] * std::exp(pp[z * stride + D] - M);
          for (int d = 0; d < D; d++) {
            double num = 0;
            for (int z = 0; z < s.splits; z++) if (pp[z * stride + D] != -INFINITY) num += pp[z * stride + d] * std::exp(pp[z * stride + D] - M);
            s.out[((size_t)t * Hq + h) * D + d] = num / den;
          }
        }
      }
      return s;
    };
    // fp64 reference from the engine's buffers as the pass just run left them (queries, paged K / V, selections of the
    // last attention layer): max abs error of the pass's combined outputs on a sample of rows.
    const float scale = m.cfg.attn_scale(D);
    const size_t ns = m.kv_ns();
    auto kvv = [&](const BufRef& b, const BufRef& sc, size_t si, int d) -> double {
      if (m.kv8) return (double)b.ptr<int8_t>()[si * D + d] * (double)sc.ptr<float>()[si];
      return bf(b.ptr<uint16_t>()[si * D + d]);
    };
    struct Err { double e = 0, omax = 0, top = 1; size_t rows = 0; };
    auto ref_err = [&](const Snap& sn) {
      Err r;
      const int nsp = m.qsa_nsp;
      const int* rw = m.qsa_rows.ptr<int>();
      const int* sel = m.qsa_sel.ptr<int>();
      const int* pos = m.io.pos.ptr<int>();
      std::vector<int> sample;
      for (int i = 0; i < nsp; i += std::max(1, nsp / 24)) sample.push_back(rw[i]);
      sample.push_back(rw[nsp - 1]);
      r.rows = sample.size();
      std::vector<double> sc, ref(D);
      for (int t : sample) {
        const int Lp = pos[t] + 1, nb = Lp / ratio, nsel = K * ratio, ntok = nsel + (Lp - nb * ratio);
        for (int h = 0; h < Hq; h++) {
          const int kh = h / GQ;
          sc.assign(ntok, 0.0);
          std::vector<size_t> sis(ntok);
          double M = -INFINITY;
          for (int i = 0; i < ntok; i++) {
            const int tp = i < nsel ? sel[(size_t)t * K + i / ratio] * ratio + i % ratio : nb * ratio + (i - nsel);
            sis[i] = (size_t)kh * ns + (size_t)blocks[tp / KV_BLOCK] * KV_BLOCK + tp % KV_BLOCK;
            double s = 0;
            for (int d = 0; d < D; d++)
              s += (double)(bf(sn.q[((size_t)t * Hq + h) * D + d]) * scale) * kvv(m.kc[last->idx], m.ks[last->idx], sis[i], d);
            sc[i] = s;
            M = std::max(M, s);
          }
          double den = 0, top = 0;
          std::fill(ref.begin(), ref.end(), 0.0);
          for (int i = 0; i < ntok; i++) {
            const double w = std::exp(sc[i] - M);
            den += w;
            top = std::max(top, w);
            for (int d = 0; d < D; d++) ref[d] += w * kvv(m.vc[last->idx], m.vs[last->idx], sis[i], d);
          }
          r.top = std::min(r.top, top / den);
          for (int d = 0; d < D; d++) {
            r.omax = std::max(r.omax, std::fabs(ref[d] / den));
            r.e = std::max(r.e, std::fabs(sn.out[((size_t)t * Hq + h) * D + d] - ref[d] / den));
          }
        }
      }
      return r;
    };
    Snap tile = pass(0, 1);
    const Err et = ref_err(tile);
    const int nsp = m.qsa_nsp;
    std::vector<int> srows(m.qsa_rows.ptr<int>(), m.qsa_rows.ptr<int>() + nsp);
    Snap ix1 = pass(1, 1);
    if (m.qsa_nix != nsp || !nsp) { fprintf(stderr, "the last chunk has %d sparse rows, %d on qsa_ix: use a chunk > 16 past the dense end\n", nsp, m.qsa_nix); return 1; }
    const Err ei = ref_err(ix1);
    if (const char* df = knob::raw(KN::QSA_IX_DUMP)) {  // the qsa_ix pass's partials, to compare two builds with cmp
      std::ofstream o(df, std::ios::binary);
      o.write((const char*)ix1.part.data(), ix1.part.size() * 4);
    }
    printf("last chunk: rows %d at %d, %d sparse rows; partial splits: tiles %d, qsa_ix %d; kv8 %d; layer %d\n", Tn, t0, nsp,
           tile.splits, ix1.splits, (int)m.kv8, last->idx);
    // Tolerances relative to the largest output magnitude: fp32 accumulation for qsa_ix; the tiles carry bf16-scaled
    // queries and hi/lo-split bf16 weights.
    const bool ok1 = ei.e <= 2e-5 * ei.omax, ok2 = et.e <= 2e-3 * et.omax;
    printf("1. qsa_ix vs its fp64 reference (%zu rows x %d heads): max abs %.3g (max |out| %.3g, rel %.2g; smallest top weight share %.3g) %s\n",
           ei.rows, Hq, ei.e, ei.omax, ei.e / ei.omax, ei.top, ok1 ? "OK" : "FAIL");
    printf("2. union tiles vs their fp64 reference: max abs %.3g (max |out| %.3g, rel %.2g) %s\n", et.e, et.omax, et.e / et.omax, ok2 ? "OK" : "FAIL");
    fails += !ok1 + !ok2;
    if (tile.q == ix1.q) {  // the same inputs in both passes: compare the two paths directly on every sparse row
      double e_it = 0;
      for (int t : srows)
        for (size_t i = (size_t)t * Hq * D; i < (size_t)(t + 1) * Hq * D; i++) e_it = std::max(e_it, std::fabs(ix1.out[i] - tile.out[i]));
      const bool ok = e_it <= 2e-3 * ei.omax;
      printf("2b. qsa_ix vs tiles, the same queries, all %d rows: max abs %.3g (rel %.2g) %s\n", nsp, e_it, e_it / ei.omax, ok ? "OK" : "FAIL");
      fails += !ok;
    } else {
      printf("2b. the two passes' queries differ (earlier layers' attention bits moved them): the paths are compared through their references only\n");
    }

    // 1n / 4n. qsa_nx (QSA_IX=2, tensor units; bf16 KV on NAX GPUs): against its fp64 reference, a repeat, and alone on a
    // row subset with another split count.
    const bool has_nx = g.nax;  // qsa_nx, or qsa_nx_kv8 under KV8=1
    Snap nx;
    if (has_nx) {
      nx = pass(2, 1);
      const Err en = ref_err(nx);
      const bool okn = en.e <= 2e-3 * en.omax;
      printf("1n. qsa_nx vs its fp64 reference: max abs %.3g (max |out| %.3g, rel %.2g) %s\n", en.e, en.omax, en.e / en.omax, okn ? "OK" : "FAIL");
      Snap nx2 = pass(2, 1);
      const bool rep = nx2.part.size() == nx.part.size() && !memcmp(nx2.part.data(), nx.part.data(), nx.part.size() * 4);
      std::vector<int> sub;
      for (int i = nsp - 1; i >= 0; i -= 5) sub.push_back(srows[i]);
      const int S2 = 3;
      BufRef rows2 = g.alloc(sub.size() * 4), part2 = g.alloc((size_t)Tn * Hq * S2 * stride * 4);
      memcpy(rows2.ptr<int>(), sub.data(), sub.size() * 4);
      memset(part2.ptr<float>(), 0x55, (size_t)Tn * Hq * S2 * stride * 4);
      GqaArgs qa{Tn, Hq, last->hkv, D, m.max_blocks, S2, 0, last->proj, scale, 1, 0, m.kv_ns(), last->window, last->gated};
      struct { int K, ratio, dense_end; } aq{K, ratio, 0};
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      e.k(m.kv8 ? "qsa_nx_kv8" : "qsa_nx").buf(0, m.qbuf).buf(1, m.kc[last->idx]).buf(2, m.vc[last->idx]).buf(3, m.io.block_table).buf(4, m.io.pos)
          .buf(5, m.io.tseq).buf(6, part2).args(7, qa).buf(8, rows2).buf(9, m.ks[last->idx]).buf(10, m.vs[last->idx]).buf(11, m.qsa_sel).args(12, aq);
      e.groups(S3((int)sub.size(), last->hkv), S3(64));
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      bool same = true, empty = true;
      for (int t : sub)
        for (int h = 0; h < Hq; h++) {
          const float* a = &nx2.part[((size_t)t * Hq + h) * nx2.splits * stride];
          const float* b = part2.ptr<float>() + ((size_t)t * Hq + h) * S2 * stride;
          same &= !memcmp(a, b, stride * 4);
          for (int z = 1; z < S2; z++) empty &= b[z * stride + D] == -INFINITY && b[z * stride + D + 1] == 0.f;
        }
      printf("4n. qsa_nx: repeat %s; alone on %zu of %d rows (reversed), %d splits vs the full step: rows' bytes %s, other splits %s\n",
             rep ? "byte-identical OK" : "DIFFERS FAIL", sub.size(), nsp, S2, same ? "identical OK" : "DIFFER FAIL", empty ? "empty OK" : "NOT EMPTY FAIL");
      fails += !okn + !rep + !same + !empty;
    }

    // 3. HPT and repeat: byte-identical partials (split 0 and the empty marks)
    for (int hpt : {1, 2, 3, 4}) {
      if (GQ % hpt) continue;
      Snap s = pass(1, hpt);
      const bool same = s.splits == ix1.splits && s.part.size() == ix1.part.size() &&
                        !memcmp(s.part.data(), ix1.part.data(), s.part.size() * 4);
      printf("3. QSA_IX_HPT=%d%s vs the first qsa_ix pass: partials %s\n", hpt, hpt == 1 ? " (repeat)" : "", same ? "byte-identical OK" : "DIFFER FAIL");
      fails += !same;
    }

    // 4. step independence: a subset of the rows, reversed, with 3 splits, into a scratch buffer
    pass(1, 1);
    {
      std::vector<int> sub;
      for (int i = nsp - 1; i >= 0; i -= 5) sub.push_back(srows[i]);
      const int S2 = 3;
      BufRef rows2 = g.alloc(sub.size() * 4), part2 = g.alloc((size_t)Tn * Hq * S2 * stride * 4);
      memcpy(rows2.ptr<int>(), sub.data(), sub.size() * 4);
      memset(part2.ptr<float>(), 0x55, (size_t)Tn * Hq * S2 * stride * 4);
      GqaArgs qa{Tn, Hq, last->hkv, D, m.max_blocks, S2, 0, last->proj, scale, 1, 0, m.kv_ns(), last->window, last->gated};
      struct { int K, ratio, dense_end; } aq{K, ratio, 0};
      for (int hpt : {1, 4}) {
        if (GQ % hpt) continue;
        char name[32];
        snprintf(name, sizeof name, "qsa_ix_h%d%s", hpt, m.kv8 ? "_kv8" : "");
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        e.k(name).buf(0, m.qbuf).buf(1, m.kc[last->idx]).buf(2, m.vc[last->idx]).buf(3, m.io.block_table).buf(4, m.io.pos)
            .buf(5, m.io.tseq).buf(6, part2).args(7, qa).buf(8, rows2).buf(9, m.ks[last->idx]).buf(10, m.vs[last->idx])
            .buf(11, m.qsa_sel).args(12, aq);
        e.groups(S3(Hq / hpt, (int)sub.size()), S3(1024));
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        bool same = true, empty = true;
        for (int t : sub)
          for (int h = 0; h < Hq; h++) {
            const float* a = &ix1.part[((size_t)t * Hq + h) * ix1.splits * stride];
            const float* b = part2.ptr<float>() + ((size_t)t * Hq + h) * S2 * stride;
            same &= !memcmp(a, b, stride * 4);
            for (int z = 1; z < S2; z++) empty &= b[z * stride + D] == -INFINITY && b[z * stride + D + 1] == 0.f;
          }
        printf("4. %s alone on %zu of %d rows (reversed), %d splits vs the full step (%d): rows' bytes %s, other splits %s\n", name,
               sub.size(), nsp, S2, ix1.splits, same ? "identical OK" : "DIFFER FAIL", empty ? "empty OK" : "NOT EMPTY FAIL");
        fails += !same + !empty;
      }
    }

    // 6. attn_row1 (FN_ATTN_ROW1's kernel: the same loop, attn_combine and the gate fused) dispatched on a sample of
    // rows as if each were a one-row decode sequence: sparse rows of this prefill's last chunk, then dense rows of a
    // short prefill (every position before the row). Expected value: bf16(bf16(fp64 reference) x sigmoid(gate)).
    {
      auto tobf = [](float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); };
      auto leg = [&](const char* what, bool dense) {
        const uint16_t* qb = m.qbuf.ptr<uint16_t>();
        const int* sel = m.qsa_sel.ptr<int>();
        const int* pos = m.io.pos.ptr<int>();
        std::vector<int> rows;
        for (int t = Tn - 1; t >= 0; t -= std::max(1, Tn / 40)) rows.push_back(t);
        BufRef rows2 = g.alloc(rows.size() * 4), out2 = g.alloc((size_t)Tn * Hq * D * 2), part2 = g.alloc(64);
        memcpy(rows2.ptr<int>(), rows.data(), rows.size() * 4);
        GqaArgs qa{Tn, Hq, last->hkv, D, m.max_blocks, 1, 0, last->proj, scale, 1, 0, m.kv_ns(), last->window, last->gated};
        struct { int K, ratio, dense_end; } aq{K, ratio, m.cfg.qsa_dense_end()};
        std::vector<std::vector<uint16_t>> got;
        for (int hpt : {1, 2, 4}) {
          if (GQ % hpt) continue;
          char name[32];
          snprintf(name, sizeof name, "attn_row1_h%d%s", hpt, m.kv8 ? "_kv8" : "");
          memset(out2.ptr<uint16_t>(), 0x55, (size_t)Tn * Hq * D * 2);
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          e.k(name).buf(0, m.qbuf).buf(1, m.kc[last->idx]).buf(2, m.vc[last->idx]).buf(3, m.io.block_table).buf(4, m.io.pos)
              .buf(5, m.io.tseq).buf(6, part2).args(7, qa).buf(8, rows2).buf(9, m.ks[last->idx]).buf(10, m.vs[last->idx])
              .buf(11, m.qsa_sel).args(12, aq).buf(13, m.proj).buf(14, out2);
          e.groups(S3(Hq / hpt, (int)rows.size()), S3(1024));
          e.end();
          [cb commit];
          [cb waitUntilCompleted];
          got.emplace_back(out2.ptr<uint16_t>(), out2.ptr<uint16_t>() + (size_t)Tn * Hq * D);
        }
        bool hsame = true;
        for (auto& v : got) hsame &= v == got[0];

        double emax = 0, omax = 0;
        size_t n = 0, exact = 0, bad = 0;
        std::vector<double> ref(D);
        for (int t : rows) {
          const int Lp = pos[t] + 1, nb = Lp / ratio;
          if ((Lp <= m.cfg.qsa_dense_end()) != dense) { fprintf(stderr, "leg %s: row at %d is not %s\n", what, Lp - 1, what); exit(1); }
          std::vector<int> keys;
          if (dense) for (int i = 0; i < Lp; i++) keys.push_back(i);
          else {
            for (int i = 0; i < K * ratio; i++) keys.push_back(sel[(size_t)t * K + i / ratio] * ratio + i % ratio);
            for (int i = nb * ratio; i < Lp; i++) keys.push_back(i);
          }
          for (int h = 0; h < Hq; h++) {
            const int kh = h / GQ;
            std::vector<double> sc(keys.size());
            double M = -INFINITY, den = 0;
            for (size_t i = 0; i < keys.size(); i++) {
              const size_t si = (size_t)kh * ns + (size_t)blocks[keys[i] / KV_BLOCK] * KV_BLOCK + keys[i] % KV_BLOCK;
              double sum = 0;
              for (int d = 0; d < D; d++) sum += (double)(bf(qb[((size_t)t * Hq + h) * D + d]) * scale) * kvv(m.kc[last->idx], m.ks[last->idx], si, d);
              sc[i] = sum;
              M = std::max(M, sum);
            }
            std::fill(ref.begin(), ref.end(), 0.0);
            for (size_t i = 0; i < keys.size(); i++) {
              const size_t si = (size_t)kh * ns + (size_t)blocks[keys[i] / KV_BLOCK] * KV_BLOCK + keys[i] % KV_BLOCK;
              const double w = std::exp(sc[i] - M);
              den += w;
              for (int d = 0; d < D; d++) ref[d] += w * kvv(m.vc[last->idx], m.vs[last->idx], si, d);
            }
            for (int d = 0; d < D; d++) {
              const double gate = last->gated ? bf(m.proj.ptr<uint16_t>()[(size_t)t * last->proj + h * 2 * D + D + d]) : INFINITY;
              const float o = bf(tobf((float)(ref[d] / den)));
              const uint16_t want = tobf(o * (1.f / (1.f + std::exp(-(float)gate))));
              const uint16_t have = got[0][((size_t)t * Hq + h) * D + d];
              const double a = bf(want), b = bf(have);
              n++;
              exact += want == have;
              omax = std::max(omax, std::fabs(a));
              emax = std::max(emax, std::fabs(a - b));
              bad += std::fabs(a - b) > 0.016 * std::fabs(a) + 1e-6;  // two bf16 steps (a bf16 step is up to 0.78% of the value; rounded twice)
            }
          }
        }
        const bool ok = hsame && !bad && n;
        printf("6. attn_row1 on %zu %s rows: %zu values, %.2f%% equal the bf16 expectation, max abs %.3g (max |out| %.3g), %zu beyond two bf16 steps; HPT 1 / 2 / 4 outputs %s %s\n",
               rows.size(), what, n, 100.0 * exact / n, emax, omax, bad, hsame ? "byte-identical" : "DIFFER", ok ? "OK" : "FAIL");
        fails += !ok;
      };
      pass(1, 1);
      leg("sparse", false);
      Lrun = std::min(L, 1500); crun = 500;
      pass(1, 1);
      leg("dense", true);
      Lrun = L; crun = chunk;
      lite = true; pass(1, 1); lite = false;  // back to the full prefill's state
    }

    // Last-row logits, qsa_ix vs the tiles (the size of the change), and QSA_IX_TIME=n: n interleaved rounds of GPU
    // seconds per prefill for the tiles and each HPT (every pipeline is warm by now).
    {
      auto lsm = [](const std::vector<float>& x) {
        std::vector<double> r(x.begin(), x.end());
        const double mx = *std::max_element(r.begin(), r.end());
        double z = 0;
        for (double v : r) z += std::exp(v - mx);
        for (double& v : r) v = v - mx - std::log(z);
        return r;
      };
      const auto la = lsm(tile.logits), lb = lsm(ix1.logits);
      double kl = 0, mabs = 0;
      for (size_t i = 0; i < la.size(); i++) { kl += std::exp(la[i]) * (la[i] - lb[i]); mabs = std::max(mabs, (double)std::fabs(tile.logits[i] - ix1.logits[i])); }
      const size_t aa = std::max_element(tile.logits.begin(), tile.logits.end()) - tile.logits.begin();
      const size_t ab = std::max_element(ix1.logits.begin(), ix1.logits.end()) - ix1.logits.begin();
      printf("5. last-row logits, qsa_ix vs tiles: max abs %.4g, KL(tiles || ix) %.3g, argmax %zu / %zu (%s)\n", mabs, kl, aa, ab, aa == ab ? "same" : "DIFFERENT");
      if (has_nx) {
        const auto ln = lsm(nx.logits);
        double kln = 0, mn = 0;
        for (size_t i = 0; i < la.size(); i++) { kln += std::exp(la[i]) * (la[i] - ln[i]); mn = std::max(mn, (double)std::fabs(tile.logits[i] - nx.logits[i])); }
        const size_t an = std::max_element(nx.logits.begin(), nx.logits.end()) - nx.logits.begin();
        printf("5n. last-row logits, qsa_nx vs tiles: max abs %.4g, KL(tiles || nx) %.3g, argmax %zu / %zu (%s)\n", mn, kln, aa, an, aa == an ? "same" : "DIFFERENT");
      }
    }
    if (const char* tv = knob::raw(KN::QSA_IX_TIME)) {
      lite = true;
      for (int r = 0; r < atoi(tv); r++) {
        printf("time round %d (L %d chunk %d, GPU s): tiles %.3f", r, L, chunk, pass(0, 1).gpu);
        for (int hpt : {1, 2, 3, 4}) if (GQ % hpt == 0 && (hpt == 2 || !knob::raw(KN::QSA_IX_TIME_FEW))) printf("  ix_h%d %.3f", hpt, pass(1, hpt).gpu);
        if (has_nx) printf("  nx %.3f", pass(2, 1).gpu);
        printf("\n");
      }
    }
  }
  printf("qsa_ix_test: %s\n", fails ? "FAIL" : "PASS");
  return fails ? 1 : 0;
}
