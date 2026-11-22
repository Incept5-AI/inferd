// glm_rowdiff.mm (glm53-decode, 22 Nov): where does a GLM-5.3 verify row stop matching the plain decode row?
// One load (max_seqs 2, so both arms share every buffer and plan): for each listed sequence, prefill [0, P) in 2,048-row
// chunks, then one step of K rows at P (K = 1, then 2, then 1 again as a repeat check). Per arm it keeps row 0's
// residual after every layer (debug_capture), its latent KV row and indexer key row at slot P in every layer, its
// logits, and the last layer's indexer scores / selection. Prints the first layer where each differs between arms.
//   (from engine/) clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit \
//     -framework IOSurface .../glm_rowdiff.mm -o build/glm_rowdiff
//   build/glm_rowdiff <model> <tokens.txt> <P> <seq,...> [layer,...]   (knobs from the environment as usual)
// With a layer per sequence (-1 none), row 0's intermediates inside that layer are compared too, through the
// Qwen35::glm_dbg hook: in_proj out, q_b out, absorbed q, attention out + selection + count, unembed out, residual after
// o_proj, the MoE input norm, router logits, routing (ids, weights, shared scale), gate/up activations.
#include <chrono>
#include <fstream>
#include <sstream>
#include <sys/stat.h>
#include "../../src/qwen35.h"

static void run(Gpu& g, Qwen35& m, int T, int S) {
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  m.encode_step(cb, T, S);
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "step: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
}
struct Arm { std::vector<uint16_t> hc, kv, ik, lg, dbg; std::vector<float> sc; std::vector<int> sel; int cnt; };
struct Piece { const char* name; int stage; BufRef* buf; int width; };  // width in 2-byte units
struct Dbg { Qwen35* m; int layer = -1; std::vector<Piece> pieces; std::vector<int> off; int W = 0; BufRef out; };
static void dbg_hook(void* ctx, Enc& e, int li, int stage, int T) {
  Dbg& d = *(Dbg*)ctx;
  if (li != d.layer) return;
  for (size_t i = 0; i < d.pieces.size(); i++) {
    if (d.pieces[i].stage != stage) continue;
    struct { int H, stride, col0; } ca{d.pieces[i].width, d.W, d.off[i]};
    e.k("capture_cols").buf(0, *d.pieces[i].buf).buf(1, d.out).args(2, ca);
    e.threads(S3(d.pieces[i].width, T), S3(256));
  }
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "glm_rowdiff");
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 5) { fprintf(stderr, "usage: glm_rowdiff <model> <tokens.txt> <P> <seq,...>\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    std::ifstream f(argv[2]);
    int B, T;
    f >> B >> T;
    std::vector<std::vector<int>> toks(B, std::vector<int>(T));
    for (auto& r : toks) for (auto& v : r) f >> v;
    const int P = atoi(argv[3]);
    std::vector<int> seqs;
    std::vector<int> dl;  // "seq[:layer],...": a layer to look inside for that sequence (or a separate list in argv[5])
    { std::stringstream ss(argv[4]); for (std::string t; std::getline(ss, t, ',');) {
        const size_t c = t.find(':');
        seqs.push_back(std::stoi(t.substr(0, c)));
        dl.push_back(c == std::string::npos ? -1 : std::stoi(t.substr(c + 1)));
      } }
    const int H = 2048, maxb = (T + KV_BLOCK - 1) / KV_BLOCK;
    // RD_MAXSEQS=1: build as qdump does for R=1 (max_seqs 1) and run only the K=1 arms (construction check);
    // RD_OUT=dir: row 0's logits of every arm to dir/s<seq>.k<arm>.bf16 (compare with qdump's dumps)
    const int ms = getenv("RD_MAXSEQS") ? atoi(getenv("RD_MAXSEQS")) : 2;
    const char* rdout = getenv("RD_OUT");
    if (rdout) mkdir(rdout, 0755);
    Qwen35 m(g, ck, H, ms, 1, maxb, maxb);
    const int NL = m.cfg.layers, Hd = m.cfg.hidden, V = m.cfg.vocab;
    std::vector<int> all(NL);
    for (int l = 0; l < NL; l++) all[l] = l;
    m.debug_capture(all);
    if (argc > 5) { dl.clear(); std::stringstream ss(argv[5]); for (std::string t; std::getline(ss, t, ',');) dl.push_back(std::stoi(t)); }
    Dbg dbg;
    dbg.m = &m;
    {
      const int NHh = m.cfg.hq, k = m.cfg.topk, I = m.cfg.moe_inter;
      int pw = 0;
      for (auto& l : m.L) pw = std::max(pw, l.proj);
      dbg.pieces = {{"in_proj", 0, &m.proj, 0}, {"q_b", 1, &m.glm_qb, 0}, {"absorbed q", 2, &m.glm_qa, NHh * 576},
                    {"attn out", 3, &m.glm_ol, NHh * 512}, {"sel", 3, &m.glm_sel, 4096}, {"cnt", 3, &m.glm_cnt, 2},
                    {"unembed", 4, &m.act, NHh * 256}, {"x after o_proj", 5, &m.x, Hd}, {"moe xn", 6, &m.xn, Hd},
                    {"router logits", 6, &m.rlog, 2 * m.cfg.experts}, {"ridx", 7, &m.ridx, 2 * k}, {"rw", 7, &m.rw, 2 * k},
                    {"rsg", 7, &m.rsg, 2}, {"gate/up act", 8, &m.moe_act2, (k + 1) * I}};
      dbg.pieces[0].width = pw;
      for (auto& pc : dbg.pieces) { dbg.off.push_back(dbg.W); if (pc.buf == &m.glm_qb) pc.width = m.L[std::min(5, NL - 1)].qb.N; dbg.W += pc.width; }
      dbg.out = g.alloc((size_t)H * dbg.W * 2);
      m.glm_dbg = dbg_hook;
      m.glm_dbg_ctx = &dbg;
    }
    std::vector<int> blocks;
    for (int j = 0; j < maxb; j++) blocks.push_back(j);
    const int stride = (T + 255) / 256 * 256;
    printf("layers %d hidden %d vocab %d P %d\n", NL, Hd, V, P);
    for (size_t si = 0; si < seqs.size(); si++) {
      const int s = seqs[si];
      dbg.layer = si < dl.size() ? dl[si] : -1;
      std::vector<Arm> arms;
      static const int RK = getenv("RD_K") ? atoi(getenv("RD_K")) : 2;  // RD_K: rows of the verify arm (3: depth 2)
      std::vector<int> ks = ms >= 2 ? std::vector<int>{1, RK, 1} : std::vector<int>{1, 1, 1};
      for (size_t ai = 0; ai < ks.size(); ai++) {
        const int K = ks[ai];
        m.reset_slot(0);
        for (int t = 0; t < P; t += H) {
          const int k = std::min(H, P - t);
          std::vector<core::SeqStep> w{{0, &blocks, t, toks[s].data() + t, k}};
          run(g, m, m.set_batch(core::StepHost::of(w)), 1);
        }
        core::SeqStep sw{0, &blocks, P, toks[s].data() + P, K};
        sw.spec = true;
        std::vector<core::SeqStep> w{sw};
        run(g, m, m.set_batch(core::StepHost::of(w)), 1);
        Arm a;
        const uint16_t* hc = m.hcap.ptr<uint16_t>();  // row 0: NL column blocks of Hd
        a.hc.assign(hc, hc + (size_t)NL * Hd);
        const size_t slot = (size_t)blocks[P / KV_BLOCK] * KV_BLOCK + P % KV_BLOCK;
        for (int l = 0; l < NL; l++) {
          const int ix = m.L[l].idx;
          const uint16_t* kr = m.kc[ix].ptr<uint16_t>() + slot * 576;
          a.kv.insert(a.kv.end(), kr, kr + 576);
          if (m.L[l].glm_full && m.vc[ix].buf) {  // only layers with their own indexer have an indexer key cache
            const uint16_t* ir = m.vc[ix].ptr<uint16_t>() + slot * 128;
            a.ik.insert(a.ik.end(), ir, ir + 128);
          } else a.ik.insert(a.ik.end(), 128, 0);
        }
        const uint16_t* lg = m.io.logits.ptr<uint16_t>();
        a.lg.assign(lg, lg + V);
        if (rdout) {
          FILE* fo = fopen((std::string(rdout) + "/s" + std::to_string(s) + ".k" + std::to_string(ai) + ".bf16").c_str(), "wb");
          if (fo) { fwrite(lg, 2, V, fo); fclose(fo); }
        }
        const float* sc = m.glm_sc.ptr<float>();
        a.sc.assign(sc, sc + P + 1);
        a.cnt = m.glm_cnt.ptr<int>()[0];
        const int* sel = m.glm_sel.ptr<int>();
        a.sel.assign(sel, sel + 2048);
        const uint16_t* db = dbg.out.ptr<uint16_t>();
        a.dbg.assign(db, db + dbg.W);
        memset(dbg.out.ptr<uint16_t>(), 0, (size_t)H * dbg.W * 2);
        arms.push_back(std::move(a));
      }
      auto first = [&](const std::vector<uint16_t>& x, const std::vector<uint16_t>& y, int per) {
        for (size_t i = 0; i < x.size(); i++) if (x[i] != y[i]) return (int)(i / per);
        return -1;
      };
      for (int b : {1, 2}) {
        const Arm &a = arms[0], &c = arms[b];
        int nd = 0;
        for (int i = 0; i < V; i++) nd += a.lg[i] != c.lg[i];
        int sd = 0;
        for (int j = 0; j <= P; j++) sd += memcmp(&a.sc[j], &c.sc[j], 4) != 0;
        printf("seq %d arm 0 (K=1) vs arm %d (K=%d): first layer differing: residual %d, latent KV row %d, indexer key row %d; logits %d of %d "
               "differ; last layer: idx scores %d of %d differ, cnt %d / %d, sel %s\n",
               s, b, ks[b], first(a.hc, c.hc, Hd), first(a.kv, c.kv, 576), first(a.ik, c.ik, 128), nd, V,
               sd, P + 1, a.cnt, c.cnt, a.sel == c.sel ? "same" : "DIFFERS");
        if (b == 1) {
          const int L0 = first(a.hc, c.hc, Hd);
          if (L0 >= 0) {
            int n = 0; float mx = 0;
            for (int i = 0; i < Hd; i++) {
              const uint16_t x = a.hc[(size_t)L0 * Hd + i], y = c.hc[(size_t)L0 * Hd + i];
              if (x != y) { n++; uint32_t ux = (uint32_t)x << 16, uy = (uint32_t)y << 16; float fx, fy; memcpy(&fx, &ux, 4); memcpy(&fy, &uy, 4); mx = std::max(mx, fabsf(fx - fy)); }
            }
            printf("  layer %d residual: %d of %d differ, max |d| %.4g\n", L0, n, Hd, mx);
          }
        }
        if (dbg.layer >= 0)
          for (size_t i = 0; i < dbg.pieces.size(); i++) {
            int n = 0, f = -1;
            for (int j = 0; j < dbg.pieces[i].width; j++)
              if (a.dbg[dbg.off[i] + j] != c.dbg[dbg.off[i] + j]) { n++; if (f < 0) f = j; }
            printf("  layer %d stage %d %-15s width %6d: %6d differ (first at %d)\n", dbg.layer, dbg.pieces[i].stage,
                   dbg.pieces[i].name, dbg.pieces[i].width, n, f);
          }
      }
    }
  }
  return 0;
}
