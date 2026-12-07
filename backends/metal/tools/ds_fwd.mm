// ds_fwd MODEL_DIR TOKENS OUT_PREFIX [--layers N] [--tables JSON | --engram-off] [--fakequant on|off] [--dump]
// DeepSeek-V4.1 first light: one prefill of the first sequence in TOKENS ("B T" then rows of ids, T <= 512 so the
// indexer's top-512 keeps every visible compressed row and attention can be dense), loading one layer at a time
// (load, run, free), with the first-light kernels of kernels/model/dsv41.metal. Writes OUT_PREFIX.logits.bin (fp32 [T, V]
// for the last 4 positions) and, with --dump, OUT_PREFIX.L<l>.bin = the 4 streams [T, 4, H] bf16 after each layer.
// Engram rows are pread from the checkpoint's own tables (affine 4-bit g32; 20 Nov: local, the 512 GB Studio holds
// them; no table servers). --tables gives the hash constants (tools/ds_engram_tables.py). --engram-off skips Engram
// (structure tests only). --fakequant off (default) runs plain bf16 activations (compare with dsv41_ref.py --impl vlm
// --fakequant off); on adds the official FP8 window-KV / FP4 compressed-KV rounding.
#include <cmath>
#include <fstream>
#include <sstream>
#include "tokfile.h"  // checked token-file reads (IDEAS #103)
#include "../src/backend/metal/gpu.h"
#include "../src/mxq.h"
#include "../src/dsv41.h"
#include "../src/qwen4.h"

static const int kH = 5120;

// A linear in whichever format the checkpoint stores it: MX (weight U32 + U8 scales) or bf16.
struct Lin {
  MxLinear mx;
  BufRef bf;
  int N = 0, K = 0;
  bool is_mx = false;
};
static Lin load_lin(Gpu& g, const Checkpoint& ck, const std::string& p) {
  Lin l;
  const TensorInfo& w = ck.info(p + ".weight");
  if (w.dtype == "U32") {
    if (ck.has(p + ".biases")) ck.reject(p + ".weight", "affine-quantized linears are not supported here yet");
    const TensorInfo& s = ck.info(p + ".scales");
    const int bits = (int)(w.shape[1] * 32 / (s.shape[1] * 32)) == 8 ? 8 : 4;  // MXFP8: K/4 words; MXFP4: K/8 words
    l.mx = load_mx(g, ck, p, (int)(w.shape[1] * 32 / (s.shape[1] * 32)));
    (void)bits;
    l.N = l.mx.N; l.K = l.mx.K; l.is_mx = true;
  } else {
    if (w.dtype != "BF16") ck.reject(p + ".weight", "expected BF16 or MX weights");
    l.bf = ck.load(g, p + ".weight");
    l.N = (int)w.shape[0]; l.K = (int)w.shape[1];
  }
  return l;
}
static void run_lin(Gpu& g, Enc& e, const BufRef& x, const Lin& l, const BufRef& y, int T) {
  if (l.is_mx) { mx_gemm(g, e, x, l.mx, y, T); return; }
  struct { int N, K; } a{l.N, l.K};
  e.k("ds_linear_bf16").buf(0, x).buf(1, l.bf).buf(2, y).args(3, a);
  e.threads(MTLSizeMake(l.N, T, 1), MTLSizeMake(64, 1, 1));
}

// YaRN RoPE frequencies as mlx_lm's YarnRoPE (dims 64; mscale 1 here), in float as MLX computes them.
static std::vector<float> rope_freqs(const Dsv41Config& c, bool yarn) {
  const int dims = c.rope_dim;
  const float base = yarn ? c.compress_rope_theta : c.rope_theta, sf = yarn ? c.yarn_factor : 1.f;
  const int orig = yarn ? c.yarn_orig : 4096;
  auto corr = [&](float rot) { return (dims * std::log(orig / (rot * 2 * (float)M_PI))) / (2 * std::log(base)); };
  int lo = std::max(0, (int)std::floor(corr(yarn ? c.yarn_beta_fast : 32.f)));
  int hi = std::min(dims - 1, (int)std::ceil(corr(yarn ? c.yarn_beta_slow : 1.f)));
  float minv = lo, maxv = hi;
  if (minv == maxv) maxv += 0.001f;
  std::vector<float> f(dims / 2);
  for (int i = 0; i < dims / 2; i++) {
    const float extra = std::pow(base, (float)(2 * i) / dims), inter = sf * extra;
    const float ramp = std::min(1.f, std::max(0.f, (i - minv) / (maxv - minv)));
    const float mask = 1.f - ramp;
    f[i] = (inter * extra) / (inter * mask + extra * (1.f - mask));
  }
  return f;
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_fwd");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  if (argc < 4) { fprintf(stderr, "usage: ds_fwd MODEL_DIR TOKENS OUT_PREFIX [--layers N] [--engram A,B --tables J] [--dump]\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    Dsv41Config c;
    c.parse(ck.config);
    int nl = c.layers;
    bool dump = false, engram_off = false, fakequant = false;
    std::string tables;
    for (int i = 4; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--layers" && i + 1 < argc) nl = atoi(argv[++i]);
      else if (a == "--engram-off") engram_off = true;
      else if (a == "--fakequant" && i + 1 < argc) fakequant = std::string(argv[++i]) == "on";
      else if (a == "--tables" && i + 1 < argc) tables = argv[++i];
      else if (a == "--dump") dump = true;
    }
    std::ifstream tf(argv[2]);
    int B, T;
    if (!tok_header(tf, argv[2], B, T)) return 1;
    std::vector<int> toks(T);
    if (!tok_ids(tf, argv[2], toks)) return 1;
    if (T > 65536) { fprintf(stderr, "ds_fwd: T <= 65536\n"); return 1; }
    const std::string out = argv[3];
    const int H = c.hidden, D = c.head_dim, NH = c.heads, V = c.vocab;
    // E = experts in the files (REAP checkpoints prune them; config.json may still say 384 before its patch)
    auto buf = [&](size_t n) { return g.alloc(n); };
    BufRef tok = buf((size_t)T * 4), st = buf((size_t)T * 4 * H * 2), mixA = buf((size_t)T * 24 * 4), mixF = buf((size_t)T * 24 * 4);
    BufRef x = buf((size_t)T * H * 2), xn = buf((size_t)T * H * 2), f = buf((size_t)T * H * 2);
    BufRef qa = buf((size_t)T * c.q_lora * 2), qn = buf((size_t)T * c.q_lora * 2), q = buf((size_t)T * NH * D * 2);
    BufRef kv = buf((size_t)T * D * 2), ckv = buf((size_t)T * D * 2), cgt = buf((size_t)T * D * 2), att = buf((size_t)T * NH * D * 2);
    BufRef oa = buf((size_t)T * c.o_groups * c.o_lora * 2);
    memcpy(tok.ptr<int>(), toks.data(), (size_t)T * 4);
    std::map<int, BufRef> comp;  // kv source layer -> compressed rows [G, D]
    std::map<int, int> compG;
    std::map<int, BufRef> idxk;  // kv source layer -> index keys [G, Di] (from the unroped latent)
    std::map<int, BufRef> selb;  // index source layer -> selected compressed rows [T, K] (-1 = none)
    std::vector<char> cand;      // candidate blocks of the candidate source, per (t, block): 1 = kept
    int cand_nb = 0;
    const int KSEL = c.idx_topk, IH = c.idx_heads, DI = c.idx_dim;
    // Engram: host hash ids, rows fetched from the table servers (one per Engram layer)
    // Engram: host hash ids; rows pread from the layer's table in the checkpoint (row = W/2 bytes + 2 x W/32 bf16)
    struct EgL { std::vector<int64_t> mult, primes, offs; const TensorInfo *tw = nullptr, *ts = nullptr, *tb = nullptr; BufRef w, sc, bi; };
    std::vector<EgL> eg;
    std::vector<int> tmap;
    int pad = 0;
    const bool engram_on = !engram_off;
    if (engram_on) {
      if (tables.empty()) { fprintf(stderr, "ds_fwd: --tables JSON (tools/ds_engram_tables.py) or --engram-off\n"); return 1; }
      json::Value j = json::parse(Checkpoint::slurp(tables));
      for (auto& v : j["token_map"].a) tmap.push_back(v.i());
      pad = j["pad"].i();
      int li = 0;
      for (auto& L : j["layers"].a) {
        EgL e;
        for (auto& v : L["multipliers"].a) e.mult.push_back(v.i64());
        for (auto& row : L["primes"].a) for (auto& v : row.a) e.primes.push_back(v.i64());
        for (auto& v : L["offsets"].a) e.offs.push_back(v.i64());
        const std::string tp = "language_model.layers." + std::to_string(c.engram_layers[li++]) + ".engram.embed.";
        e.tw = &ck.info(tp + "weight"); e.ts = &ck.info(tp + "scales"); e.tb = &ck.info(tp + "biases");
        const int W = c.engram_dim;
        if (e.tw->shape[1] * 8 != W || e.ts->shape[1] * 32 != W) ck.reject(tp + "weight", "expected affine 4-bit g32 rows");
        e.w = g.alloc((size_t)T * 24 * W / 2); e.sc = g.alloc((size_t)T * 24 * W / 32 * 2); e.bi = g.alloc((size_t)T * 24 * W / 32 * 2);
        eg.push_back(std::move(e));
      }
    }
    auto fetch_rows = [&](EgL& e, const std::vector<int>& ids) {
      const int W = c.engram_dim;
      const size_t wb = W / 2, sb = W / 32 * 2;
      for (size_t i = 0; i < ids.size(); i++) {
        const size_t r = (size_t)ids[i];
        if ((int64_t)r >= e.tw->shape[0]) { fprintf(stderr, "engram id %zu out of range\n", r); exit(1); }
        if (pread(e.tw->fd, e.w.ptr<char>() + i * wb, wb, e.tw->off + r * wb) != (ssize_t)wb ||
            pread(e.ts->fd, e.sc.ptr<char>() + i * sb, sb, e.ts->off + r * sb) != (ssize_t)sb ||
            pread(e.tb->fd, e.bi.ptr<char>() + i * sb, sb, e.tb->off + r * sb) != (ssize_t)sb) { perror("engram pread"); exit(1); }
      }
    };
    BufRef emb = buf((size_t)T * 24 * c.engram_dim * 2), egkv = buf((size_t)T * 5 * H * 2);
    auto commit = [&](id<MTLCommandBuffer> cb) {
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
    };
    auto norm = [&](Enc& e, const BufRef& in, const BufRef& w, const BufRef& o, int rows, int Dn) {
      struct { int D; float eps; int is, os; } a{Dn, c.eps, Dn, Dn};
      e.k("ds_rmsnorm").buf(0, in).buf(1, w).buf(2, o).args(3, a);
      e.groups(MTLSizeMake(rows, 1, 1), MTLSizeMake(256, 1, 1));
    };
    auto rope = [&](Enc& e, const BufRef& xb, const BufRef& fr, int rows, int heads, int pos0, float scale, int inverse,
                    int Dh = 0) {  // Dh: head width (default the 512-wide attention head; 128 for the indexer)
      struct { int heads, D, pos0; float scale; int inverse; } a{heads, Dh ? Dh : D, pos0, scale, inverse};
      e.k("ds_rope").buf(0, xb).buf(1, fr).args(2, a);
      e.threads(MTLSizeMake(32, heads, rows), MTLSizeMake(32, 1, 1));
    };
    auto fq = [&](Enc& e, const BufRef& xb, int n_vals, int B_, int mode) {
      if (!fakequant) return;
      struct { int n, B, mode; } a{n_vals / B_, B_, mode};
      e.k("ds_fakequant").buf(0, xb).args(1, a);
      e.threads(MTLSizeMake(a.n, 1, 1), MTLSizeMake(64, 1, 1));
    };
    const std::string P = "language_model.";
    {  // embedding
      BufRef E = ck.load(g, P + "embed.weight");
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      struct { int H; } a{H};
      e.k("ds_embed4").buf(0, tok).buf(1, E).buf(2, st).args(3, a);
      e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
      e.end();
      commit(cb);
    }
    bool first = true;
    for (int l = 0; l < nl; l++) {
      @autoreleasepool {
        const std::string L = P + "layers." + std::to_string(l) + ".";
        const double t0 = CFAbsoluteTimeGetCurrent();
        // ---- Engram (before the layer, on the streams)
        const int ei = (int)(std::find(c.engram_layers.begin(), c.engram_layers.end(), l) - c.engram_layers.begin());
        if (ei < (int)c.engram_layers.size() && ei < (int)eg.size()) {
          EgL& E = eg[ei];
          std::vector<int> ids((size_t)T * 24);
          for (int p = 0; p < T; p++) {
            int64_t tk[4];
            bool blocked = false;
            for (int s = 0; s < 4; s++) {
              blocked = blocked || p < s;
              tk[s] = blocked ? pad : tmap[toks[p - s]];
            }
            uint64_t roll = (uint64_t)(tk[0] * E.mult[0]);
            for (int i = 1; i < 4; i++) {
              roll ^= (uint64_t)(tk[i] * E.mult[i]);
              for (int h = 0; h < 8; h++) {
                const int c_ = (i - 1) * 8 + h;
                ids[(size_t)p * 24 + c_] = (int)((int64_t)roll % E.primes[c_] + E.offs[c_]);
              }
            }
          }
          fetch_rows(E, ids);
          Lin wkv = load_lin(g, ck, L + "engram.wkv");
          BufRef qw = ck.load(g, L + "engram.q_weight"), kw = ck.load(g, L + "engram.k_weight");
          id<MTLCommandBuffer> cb = [g.queue commandBuffer];
          Enc e(g, cb);
          struct { int rows, D; } da{T * 24, c.engram_dim};
          e.k("ds_engram_dequant").buf(0, E.w).buf(1, E.sc).buf(2, E.bi).buf(3, emb).args(4, da);
          e.threads(MTLSizeMake(c.engram_dim, T * 24, 1), MTLSizeMake(256, 1, 1));
          fq(e, emb, T * 24 * c.engram_dim, 32, 0);
          run_lin(g, e, emb, wkv, egkv, T);
          struct { int H; float eps; } ga{H, c.eps};
          e.k("ds_engram_gate").buf(0, st).buf(1, egkv).buf(2, qw).buf(3, kw).args(4, ga);
          e.groups(MTLSizeMake(4, T, 1), MTLSizeMake(256, 1, 1));
          e.end();
          commit(cb);
        }
        // ---- attention sublayer
        const int ratio = c.ratio[l];
        std::vector<float> fr = rope_freqs(c, ratio > 0);
        BufRef freqs = g.alloc(fr.size() * 4);
        memcpy(freqs.ptr<float>(), fr.data(), fr.size() * 4);
        BufRef hcfn = ck.load(g, L + "hc_attn_fn"), hcb = ck.load(g, L + "hc_attn_base"), hcs = ck.load(g, L + "hc_attn_scale");
        BufRef anw = ck.load(g, L + "attn_norm.weight"), qnw = ck.load(g, L + "attn.q_norm.weight"), kvnw = ck.load(g, L + "attn.kv_norm.weight");
        BufRef sinks = ck.load(g, L + "attn.attn_sink"), woa = ck.load(g, L + "attn.wo_a.weight");
        Lin wqa = load_lin(g, ck, L + "attn.wq_a"), wqb = load_lin(g, ck, L + "attn.wq_b"), wkv_ = load_lin(g, ck, L + "attn.wkv");
        Lin wob = load_lin(g, ck, L + "attn.wo_b");
        const bool src = ratio > 0 && c.kv_src[l] == l;
        Lin cwkv, cwg;
        BufRef cnw;
        if (src) {
          cwkv = load_lin(g, ck, L + "attn.compressor.wkv");
          if (ratio > 1) cwg = load_lin(g, ck, L + "attn.compressor.wgate");
          cnw = ck.load(g, L + "attn.compressor.norm.weight");
        }
        const bool isrc = ratio > 0 && c.idx_src[l] == l;
        Lin iwqb, iwp, iwk;
        BufRef iknw, iq, wpb, wpf, sc;
        if (isrc) {
          iwqb = load_lin(g, ck, L + "attn.indexer.wq_b");
          iwp = load_lin(g, ck, L + "attn.indexer.weights_proj");
          iq = buf((size_t)T * IH * DI * 2); wpb = buf((size_t)T * IH * 2); wpf = buf((size_t)T * IH * 4);
        }
        if (src) { iwk = load_lin(g, ck, L + "attn.indexer.wk"); iknw = ck.load(g, L + "attn.indexer.k_norm.weight"); }
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        {
          Enc e(g, cb);
          struct { int H, iters; float eps, hc_eps; } ma{H, c.hc_iters, c.eps, c.hc_eps};
          e.k("ds_hc_mix").buf(0, st).buf(1, hcfn).buf(2, hcb).buf(3, hcs).buf(4, mixA).args(5, ma);
          e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
          struct { int H, first; } ca{H, first ? 1 : 0};
          e.k("ds_hc_collapse").buf(0, st).buf(1, mixF).buf(2, x).args(3, ca);
          e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
          norm(e, x, anw, xn, T, H);
          run_lin(g, e, xn, wqa, qa, T);
          norm(e, qa, qnw, qn, T, c.q_lora);
          run_lin(g, e, qn, wqb, q, T);
          rope(e, q, freqs, T, NH, 0, 1.f, 0);
          run_lin(g, e, xn, wkv_, kv, T);
          norm(e, kv, kvnw, kv, T, D);
          rope(e, kv, freqs, T, 1, 0, 1.f, 0);
          fq(e, kv, T * D, 32, 0);
          if (src) {  // compressed rows of this source layer (all of this prefill's full groups)
            const int G = T / ratio;
            comp[l] = g.alloc((size_t)std::max(G, 1) * D * 2);
            compG[l] = G;
            if (G > 0) {
              run_lin(g, e, xn, cwkv, ckv, T);
              if (ratio > 1) {
                run_lin(g, e, xn, cwg, cgt, T);
                struct { int G, D; } pa{G, D};
                e.k("ds_pool2").buf(0, ckv).buf(1, cgt).buf(2, comp[l]).args(3, pa);
                e.threads(MTLSizeMake(D, G, 1), MTLSizeMake(256, 1, 1));
                norm(e, comp[l], cnw, comp[l], G, D);
              } else {
                norm(e, ckv, cnw, comp[l], G, D);
              }
              idxk[l] = g.alloc((size_t)G * DI * 2);
              run_lin(g, e, comp[l], iwk, idxk[l], G);   // the indexer reads the unroped latent
              norm(e, idxk[l], iknw, idxk[l], G, DI);
              rope(e, idxk[l], freqs, G, 1, 0, (float)ratio, 0, DI);
              rope(e, comp[l], freqs, G, 1, 0, (float)ratio, 0);
              fq(e, comp[l], G * D, 16, 2);
            }
          }
          if (isrc && compG[c.kv_src[l]] > 0) {  // queries, head weights, scores against the source's index keys
            const int Gs = compG[c.kv_src[l]];
            sc = buf((size_t)T * Gs * 4);
            run_lin(g, e, qn, iwqb, iq, T);
            rope(e, iq, freqs, T, IH, 0, 1.f, 0, DI);
            run_lin(g, e, xn, iwp, wpb, T);
            struct { int n; float scale; } wa{T * IH, 1.f / std::sqrt((float)DI * IH)};
            e.k("ds_bf16_to_f32_scaled").buf(0, wpb).buf(1, wpf).args(2, wa);
            e.threads(MTLSizeMake(T * IH, 1, 1), MTLSizeMake(256, 1, 1));
            struct { int T, G, heads, Di, ratio, pos0; } sa{T, Gs, IH, DI, ratio, 0};
            e.k("ds_index_score").buf(0, iq).buf(1, idxk[c.kv_src[l]]).buf(2, wpf).buf(3, sc).args(4, sa);
            e.threads(MTLSizeMake(Gs, T, 1), MTLSizeMake(64, 1, 1));
          }
          e.end();
        }
        commit(cb);
        if (isrc && compG[c.kv_src[l]] > 0) {  // top-k on the host (and the candidate blocks of the candidate source)
          const int Gs = compG[c.kv_src[l]], NB = (Gs + c.cand_block - 1) / c.cand_block;
          float* S = sc.ptr<float>();
          const bool is_cand = l == c.cand_src, uses_cand = c.cand_src >= 0 && c.cand_src < l && !cand.empty();
          if (is_cand) { cand.assign((size_t)T * NB, 1); cand_nb = NB; }
          selb[l] = g.alloc((size_t)T * KSEL * 4);
          int* sel = selb[l].ptr<int>();
          std::vector<int> ord;
          std::vector<float> bs;
          for (int t = 0; t < T; t++) {
            float* row = S + (size_t)t * Gs;
            const int n = std::min(Gs, (t + 1) / ratio);
            if (is_cand && NB > c.cand_topk_blocks) {  // keep the best blocks (block max), the newest pinned
              bs.assign(NB, -INFINITY);
              for (int j = 0; j < n; j++) bs[j / c.cand_block] = std::max(bs[j / c.cand_block], row[j]);
              const int last = n > 0 ? (n - 1) / c.cand_block : -1;
              ord.resize(NB);
              for (int b = 0; b < NB; b++) ord[b] = b;
              std::stable_sort(ord.begin(), ord.end(), [&](int a, int b) {
                const float va = a == last ? INFINITY : bs[a], vb = b == last ? INFINITY : bs[b];
                return va > vb; });
              char* cr = &cand[(size_t)t * NB];
              for (int r = 0; r < NB; r++) cr[ord[r]] = r < c.cand_topk_blocks && bs[ord[r]] > -INFINITY;
            }
            if (uses_cand) {
              const char* cr = &cand[(size_t)t * cand_nb];
              for (int j = 0; j < n; j++) if (!cr[j / c.cand_block]) row[j] = -INFINITY;
            }
            int* o = sel + (size_t)t * KSEL;
            if (n <= KSEL) {
              for (int k = 0; k < KSEL; k++) o[k] = k < n ? k : -1;
              continue;
            }
            ord.resize(n);
            for (int j = 0; j < n; j++) ord[j] = j;
            std::partial_sort(ord.begin(), ord.begin() + KSEL, ord.end(), [&](int a, int b) {
              return row[a] > row[b] || (row[a] == row[b] && a < b); });
            std::sort(ord.begin(), ord.begin() + KSEL);
            for (int k = 0; k < KSEL; k++) o[k] = row[ord[k]] > -INFINITY ? ord[k] : -1;
          }
        }
        cb = [g.queue commandBuffer];
        {
          Enc e(g, cb);
          if (ratio > 0 && selb.count(c.idx_src[l])) {
            struct { int heads, D, W, K, pos0; float scale; } aa{NH, D, c.window, KSEL, 0, 1.f / std::sqrt((float)D)};
            e.k("ds_attn_sel").buf(0, q).buf(1, kv).buf(2, comp[c.kv_src[l]]).buf(3, sinks).buf(4, att).buf(5, selb[c.idx_src[l]]).args(6, aa);
          } else {  // window only (ratio 0, or no compressed row yet)
            struct { int heads, D, W, ratio, pos0; float scale; } aa{NH, D, c.window, 0, 0, 1.f / std::sqrt((float)D)};
            e.k("ds_attn_naive").buf(0, q).buf(1, kv).buf(2, kv).buf(3, sinks).buf(4, att).args(5, aa);
          }
          e.groups(MTLSizeMake(NH, T, 1), MTLSizeMake(256, 1, 1));
          rope(e, att, freqs, T, NH, 0, 1.f, 1);
          struct { int groups, R, Kg; } ga{c.o_groups, c.o_lora, NH * D / c.o_groups};
          e.k("ds_group_linear").buf(0, att).buf(1, woa).buf(2, oa).args(3, ga);
          e.threads(MTLSizeMake(c.o_groups * c.o_lora, T, 1), MTLSizeMake(64, 1, 1));
          run_lin(g, e, oa, wob, f, T);
          struct { int H; } ea{H};
          e.k("ds_hc_expand").buf(0, st).buf(1, mixA).buf(2, f).args(3, ea);
          e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
          e.end();
        }
        commit(cb);
        first = false;
        // ---- FFN sublayer (MoE)
        BufRef fhcfn = ck.load(g, L + "hc_ffn_fn"), fhcb = ck.load(g, L + "hc_ffn_base"), fhcs = ck.load(g, L + "hc_ffn_scale");
        BufRef fnw = ck.load(g, L + "ffn_norm.weight"), gw = ck.load(g, L + "ffn.gate.weight"), gb = ck.load(g, L + "ffn.gate.bias");
        MxExperts w1 = load_mx_experts(g, ck, L + "ffn.experts.w1", 4), w3 = load_mx_experts(g, ck, L + "ffn.experts.w3", 4);
        MxExperts w2 = load_mx_experts(g, ck, L + "ffn.experts.w2", 4);
        Lin s1 = load_lin(g, ck, L + "ffn.shared_experts.w1"), s3 = load_lin(g, ck, L + "ffn.shared_experts.w3");
        Lin s2 = load_lin(g, ck, L + "ffn.shared_experts.w2");
        const int E_ = w1.E, K = c.topk, R = T * K, I = c.moe_inter;
        BufRef ridx = g.alloc((size_t)R * 4), rw = g.alloc((size_t)R * 4), offs = g.alloc((size_t)E_ * 4), perm = g.alloc((size_t)R * 4);
        BufRef inv = g.alloc((size_t)R * 4), xs = g.alloc((size_t)R * H * 2), g1 = g.alloc((size_t)R * I * 2), u3 = g.alloc((size_t)R * I * 2);
        BufRef act = g.alloc((size_t)R * I * 2), dn = g.alloc((size_t)R * H * 2);
        BufRef sg = g.alloc((size_t)T * I * 2), su = g.alloc((size_t)T * I * 2), sa = g.alloc((size_t)T * I * 2), so = g.alloc((size_t)T * H * 2);
        cb = [g.queue commandBuffer];
        {
          Enc e(g, cb);
          struct { int H, iters; float eps, hc_eps; } ma{H, c.hc_iters, c.eps, c.hc_eps};
          e.k("ds_hc_mix").buf(0, st).buf(1, fhcfn).buf(2, fhcb).buf(3, fhcs).buf(4, mixF).args(5, ma);
          e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
          struct { int H, first; } ca{H, 0};
          e.k("ds_hc_collapse").buf(0, st).buf(1, mixA).buf(2, x).args(3, ca);
          e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
          norm(e, x, fnw, xn, T, H);
          struct { int E, H, k; float rs; } ra{E_, H, K, c.routed_scale};
          e.k("ds_router").buf(0, xn).buf(1, gw).buf(2, gb).buf(3, ridx).buf(4, rw).args(5, ra);
          e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
          struct { int R, E; } sa_{R, E_};
          e.k("moe_sort").buf(0, ridx).buf(1, offs).buf(2, perm).buf(3, inv).args(4, sa_);
          e.groups(MTLSizeMake(1, 1, 1), MTLSizeMake(1024, 1, 1));
          struct { int K, div; } gta{H, K};
          e.k("moe_gather").buf(0, xn).buf(1, perm).buf(2, xs).args(3, gta);
          e.threads(MTLSizeMake(H, R, 1), MTLSizeMake(256, 1, 1));
          mx_gqmm(g, e, xs, w1, offs, g1, R);
          mx_gqmm(g, e, xs, w3, offs, u3, R);
          struct { int I; float lim; } swa{I, c.swiglu_limit};
          e.k("ds_swiglu").buf(0, g1).buf(1, u3).buf(2, act).args(3, swa);
          e.threads(MTLSizeMake(I, R, 1), MTLSizeMake(256, 1, 1));
          mx_gqmm(g, e, act, w2, offs, dn, R);
          run_lin(g, e, xn, s1, sg, T);
          run_lin(g, e, xn, s3, su, T);
          e.k("ds_swiglu").buf(0, sg).buf(1, su).buf(2, sa).args(3, swa);
          e.threads(MTLSizeMake(I, T, 1), MTLSizeMake(256, 1, 1));
          run_lin(g, e, sa, s2, so, T);
          struct { int H, k; } cba{H, K};
          e.k("ds_moe_combine").buf(0, dn).buf(1, inv).buf(2, rw).buf(3, so).buf(4, f).args(5, cba);
          e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
          struct { int H; } ea{H};
          e.k("ds_hc_expand").buf(0, st).buf(1, mixF).buf(2, f).args(3, ea);
          e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
          e.end();
        }
        commit(cb);
        if (dump) std::ofstream(out + ".L" + std::to_string(l) + ".bin", std::ios::binary).write(st.ptr<char>(), (size_t)T * 4 * H * 2);
        fprintf(stderr, "layer %d (ratio %d) %.1f s\n", l, ratio, CFAbsoluteTimeGetCurrent() - t0);
      }
    }
    // ---- final collapse, norm, head (last 4 positions)
    {
      const int TL = std::min(T, 4);
      BufRef nw = ck.load(g, P + "norm.weight"), head = ck.load(g, P + "head.weight"), lg = g.alloc((size_t)TL * V * 4);
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      struct { int H, first; } ca{H, nl == 0 ? 1 : 0};
      e.k("ds_hc_collapse").buf(0, st).buf(1, mixF).buf(2, x).args(3, ca);
      e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
      norm(e, x, nw, xn, T, H);
      struct { int V, H; } ha{V, H};
      e.k("ds_head").buf(0, xn.at((size_t)(T - TL) * H * 2)).buf(1, head).buf(2, lg).args(3, ha);
      e.threads(MTLSizeMake(V, TL, 1), MTLSizeMake(256, 1, 1));
      e.end();
      commit(cb);
      std::ofstream(out + ".logits.bin", std::ios::binary).write(lg.ptr<char>(), (size_t)TL * V * 4);
      for (int r = 0; r < TL; r++) {
        const float* p = lg.ptr<float>() + (size_t)r * V;
        int best = 0;
        for (int v = 1; v < V; v++) if (p[v] > p[best]) best = v;
        printf("position %d: top-1 token %d (logit %.3f)\n", T - TL + r, best, p[best]);
      }
    }
  }
  return 0;
}
