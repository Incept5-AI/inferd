// ds_exl3_test (ds-256): EXL3 (mul1 trellis) kernels of kernels/model/ds_exl3.metal against the host reference
// (models/dsv41/exl3.h, the decoder of backends/cuda/engine/src/ds_exl3.cu).
//   T1  x3_recon_f32_<hb> vs x3_host_decode_tile: every value of random tiles, fp16-exact, every supported rate.
//   T2  one linear end to end vs fp64 (decode + H128 on both sides + suh / svh): the expert path (x3_run over pair
//       tiles and over sorted multi-row tiles) and the load-time bf16 fold, on synthetic weights; with MODEL_DIR and
//       a tensor prefix (canonical name, e.g. language_model.layers.3.ffn.experts.7.w1) on a real pack's tensor.
// usage: ds_exl3_test [METALLIB] [MODEL_DIR PREFIX...]. Exit 1 on any failure.
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "../src/dsv41_model.h"

static std::mt19937_64 rng(1234);

static bool t1(Gpu& g, int hb) {
  const int K = 64, N = 64;  // 16 tiles
  const size_t words = (size_t)(K / 16) * (N / 16) * 4 * hb;
  BufRef tr = g.alloc(words * 4), W = g.alloc((size_t)K * N * 4);
  for (size_t i = 0; i < words; i++) tr.ptr<uint32_t>()[i] = (uint32_t)rng();
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  {
    Enc e(g, cb);
    char name[32];
    snprintf(name, sizeof name, "x3_recon_f32_%d", hb);
    struct { int K, N; } a{K, N};
    e.k(name).buf(0, tr).buf(1, W).args(2, a);
    e.threads(MTLSizeMake((size_t)(K / 16) * (N / 16) * 32, 1, 1), MTLSizeMake(256, 1, 1));
    e.end();
  }
  [cb commit]; [cb waitUntilCompleted];
  int bad = 0;
  uint16_t t[256];
  for (int tk = 0; tk < K / 16; tk++)
    for (int tn = 0; tn < N / 16; tn++) {
      if (!x3_host_decode_tile(tr.ptr<uint32_t>() + ((size_t)tk * (N / 16) + tn) * 4 * hb, hb, t)) { printf("T1 hb %d: bad ring\n", hb); return false; }
      for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++)
          if ((float)x3_h2f(t[r * 16 + c]) != W.ptr<float>()[(size_t)(tk * 16 + r) * N + tn * 16 + c]) bad++;
    }
  printf("T1 hb %2d (%.1f bits): %d / %d values differ %s\n", hb, hb / 2.0, bad, K * N, bad ? "FAIL" : "ok");
  return bad == 0;
}

// fp64 W [K][N] of one EXL3 linear (x3_host_dequant).
static std::vector<double> host_dequant(const uint32_t* tr, const uint16_t* suh, const uint16_t* svh, int K, int N, int hb) {
  std::vector<double> W((size_t)K * N);
  uint16_t t[256];
  for (int tk = 0; tk < K / 16; tk++)
    for (int tn = 0; tn < N / 16; tn++) {
      x3_host_decode_tile(tr + ((size_t)tk * (N / 16) + tn) * 4 * hb, hb, t);
      for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) W[(size_t)(tk * 16 + r) * N + tn * 16 + c] = x3_h2f(t[r * 16 + c]);
    }
  const double inv = 1.0 / std::sqrt(128.0);
  auto H = [&](int i, int j) { return (__builtin_popcount(i & j) & 1) ? -inv : inv; };
  std::vector<double> tmp(128);
  for (int c = 0; c < N; c++)
    for (int b = 0; b < K / 128; b++) {
      for (int i = 0; i < 128; i++) { double s = 0; for (int j = 0; j < 128; j++) s += H(i, j) * W[(size_t)(b * 128 + j) * N + c]; tmp[i] = s; }
      for (int i = 0; i < 128; i++) W[(size_t)(b * 128 + i) * N + c] = tmp[i];
    }
  for (int r = 0; r < K; r++)
    for (int b = 0; b < N / 128; b++) {
      double* row = W.data() + (size_t)r * N + b * 128;
      for (int i = 0; i < 128; i++) { double s = 0; for (int j = 0; j < 128; j++) s += H(i, j) * row[j]; tmp[i] = s; }
      for (int i = 0; i < 128; i++) row[i] = tmp[i] * x3_h2f(suh[r]) * x3_h2f(svh[b * 128 + i]);
    }
  return W;
}

// One linear (E experts sharing it, the test's expert ids all 0..E-1) through x3_run and through the fold.
static bool t2(Gpu& g, const char* label, X3Experts W, const std::vector<std::vector<double>>& Wref) {
  const int K = W.K, N = W.N, E = W.E, R = 150;
  std::normal_distribution<double> nd(0, 1);
  BufRef x = g.alloc((size_t)R * K * 2), rowmap = g.alloc((size_t)R * 4), out = g.alloc((size_t)R * N * 2);
  for (size_t i = 0; i < (size_t)R * K; i++) x.ptr<uint16_t>()[i] = f_to_bf16((float)nd(rng));
  X3Scratch s;
  s.max_tiles = R;
  s.xa = g.alloc((size_t)R * K * 2); s.part = g.alloc((size_t)R * N * 4 * 8); s.part_floats = (size_t)R * N * 8; s.tiles = g.alloc((size_t)R * 16); s.tcount = g.alloc(16);
  std::vector<int> ex(R);
  bool ok = true;
  for (int mode = 0; mode < (g.nax ? 4 : 3); mode++) {  // 0: pair tiles, 1: up to 8 rows (x3_mm), 2: up to 64 (x3_mm64), 3: x3_mm64n
    const int bm = mode >= 2 ? 64 : 8;
    s.nax = mode == 3;
    int nt = 0;
    for (int r = 0; r < R; r++) rowmap.ptr<int>()[r] = r;
    if (mode == 0)
      for (int r = 0; r < R; r++) { ex[r] = (int)(rng() % E); s.tiles.ptr<uint32_t>()[4 * nt + 0] = r; s.tiles.ptr<uint32_t>()[4 * nt + 1] = ex[r]; s.tiles.ptr<uint32_t>()[4 * nt + 2] = 1; nt++; }
    else
      for (int r0 = 0; r0 < R; r0 += bm) {
        const int e = (int)(rng() % E), n = std::min(bm, R - r0) - (r0 == bm ? 3 : 0);  // a short tile too
        for (int r = r0; r < r0 + n; r++) ex[r] = e;
        s.tiles.ptr<uint32_t>()[4 * nt + 0] = r0; s.tiles.ptr<uint32_t>()[4 * nt + 1] = e; s.tiles.ptr<uint32_t>()[4 * nt + 2] = n; nt++;
        for (int r = r0 + n; r < std::min(r0 + bm, R); r++) ex[r] = -1;
      }
    s.tcount.ptr<uint32_t>()[0] = nt;
    memset(out.ptr<char>(), 0, (size_t)R * N * 2);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    { Enc e(g, cb); x3_run(e, s, W, x, K, rowmap, s.xa, out, N, nt, mode == 0 ? 1 : bm, R); e.end(); }
    [cb commit]; [cb waitUntilCompleted];
    double mx = 0, md = 0;
    for (int r = 0; r < R; r++) {
      if (ex[r] < 0) continue;
      for (int n = 0; n < N; n++) {
        double ref = 0;
        for (int k = 0; k < K; k++) ref += (double)bf16_to_f(x.ptr<uint16_t>()[(size_t)r * K + k]) * Wref[ex[r]][(size_t)k * N + n];
        const double v = bf16_to_f(out.ptr<uint16_t>()[(size_t)r * N + n]);
        mx = std::max(mx, std::fabs(ref)); md = std::max(md, std::fabs(v - ref));
      }
    }
    const bool k = std::isfinite(md) && md <= 1.5e-2 * mx;
    printf("T2 %-28s %s: K %d N %d hb %d: max |ref| %.3f, max err %.4g (%.2e rel) %s\n", label, mode == 3 ? "64-row NAX  " : mode == 2 ? "64-row tiles" : mode ? "8-row tiles " : "pair tiles  ", K, N,
           W.hb, mx, md, md / mx, k ? "ok" : "FAIL");
    ok &= k;
  }
  return ok;
}

// The load-time fold of expert 0 (as a dense linear) vs fp64: W_eff bf16 [N][K].
static bool t2_fold(Gpu& g, const char* label, const X3Experts& W, const std::vector<double>& Wref) {
  const int K = W.K, N = W.N;
  BufRef out = g.alloc((size_t)K * N * 2), Wf = g.alloc((size_t)K * N * 4);
  struct { int K, N; } a{K, N};
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  {
    Enc e(g, cb);
    char name[32];
    snprintf(name, sizeof name, "x3_recon_f32_%d", W.hb);
    e.k(name).buf(0, W.tr).buf(1, Wf).args(2, a);
    e.threads(MTLSizeMake((size_t)(K / 16) * (N / 16) * 32, 1, 1), MTLSizeMake(256, 1, 1));
    e.k("x3_fold_k").buf(0, Wf).buf(1, W.suh).args(2, a);
    e.groups(MTLSizeMake(N, K / 128, 1), MTLSizeMake(32, 1, 1));
    e.k("x3_fold_n").buf(0, Wf).buf(1, W.svh).buf(2, out).args(3, a);
    e.groups(MTLSizeMake(N / 128, K, 1), MTLSizeMake(32, 1, 1));
    e.end();
  }
  [cb commit]; [cb waitUntilCompleted];
  double mx = 0, md = 0;
  for (int k = 0; k < K; k++)
    for (int n = 0; n < N; n++) {
      const double r = Wref[(size_t)k * N + n], v = bf16_to_f(out.ptr<uint16_t>()[(size_t)n * K + k]);
      mx = std::max(mx, std::fabs(r)); md = std::max(md, std::fabs(v - r));
    }
  const bool ok = md <= mx / 256;  // bf16 rounding of each weight is <= 2^-9 of |W|, the fp32 transforms add a little
  printf("T2 %-28s fold         : K %d N %d hb %d: max |W| %.4f, max err %.3g (%.2e of max |W|) %s\n", label, K, N, W.hb, mx, md, md / mx, ok ? "ok" : "FAIL");
  return ok;
}

static X3Experts synth(Gpu& g, int E, int K, int N, int hb, std::vector<std::vector<double>>& ref) {
  X3Experts W;
  W.E = E; W.K = K; W.N = N; W.hb = hb; W.estride = (size_t)(K / 16) * (N / 16) * 4 * hb;
  W.tr = g.alloc(W.estride * 4 * E); W.suh = g.alloc((size_t)E * K * 2); W.svh = g.alloc((size_t)E * N * 2);
  for (size_t i = 0; i < W.estride * E; i++) W.tr.ptr<uint32_t>()[i] = (uint32_t)rng();
  for (size_t i = 0; i < (size_t)E * K; i++) W.suh.ptr<uint16_t>()[i] = x3_f2h((rng() & 1) ? 1.0 : -1.0);
  for (size_t i = 0; i < (size_t)E * N; i++) W.svh.ptr<uint16_t>()[i] = x3_f2h(((rng() & 1) ? 1 : -1) * (0.002 + 0.01 * (rng() % 1000) / 1000.0));
  ref.clear();
  for (int e = 0; e < E; e++)
    ref.push_back(host_dequant(W.tr.ptr<uint32_t>() + W.estride * e, W.suh.ptr<uint16_t>() + (size_t)e * K, W.svh.ptr<uint16_t>() + (size_t)e * N, K, N, hb));
  return W;
}

// --bench (timing, no checks): the routed-expert path at DeepSeek shapes (K 5120 -> N 2304, hb 6), 384 experts of random
// tiles: decode pairs (P pairs, one row each) and prefill (R rows sorted into 64-row tiles), GPU ms per x3_run.
static void bench(Gpu& g) {
  const int E = 384, K = 5120, N = 2304, hb = 6;
  X3Experts W;
  W.E = E; W.K = K; W.N = N; W.hb = hb; W.estride = (size_t)(K / 16) * (N / 16) * 4 * hb;
  W.tr = g.alloc(W.estride * 4 * E); W.suh = g.alloc((size_t)E * K * 2); W.svh = g.alloc((size_t)E * N * 2);
  for (size_t i = 0; i < W.estride * E; i++) W.tr.ptr<uint32_t>()[i] = (uint32_t)rng();
  for (size_t i = 0; i < (size_t)E * K; i++) W.suh.ptr<uint16_t>()[i] = x3_f2h(1.0);
  for (size_t i = 0; i < (size_t)E * N; i++) W.svh.ptr<uint16_t>()[i] = x3_f2h(0.01);
  const int RMAX = 12288;
  BufRef x = g.alloc((size_t)RMAX * K * 2), rowmap = g.alloc((size_t)RMAX * 4), out = g.alloc((size_t)RMAX * N * 2);
  for (int r = 0; r < RMAX; r++) rowmap.ptr<int>()[r] = r;
  for (size_t i = 0; i < (size_t)RMAX * K; i++) x.ptr<uint16_t>()[i] = f_to_bf16(0.01f * (float)(i % 7));
  X3Scratch s;
  s.max_tiles = RMAX + E;
  s.xa = g.alloc((size_t)RMAX * K * 2); s.part = g.alloc((size_t)RMAX * N * 4); s.part_floats = (size_t)RMAX * N; s.tiles = g.alloc((size_t)s.max_tiles * 16); s.tcount = g.alloc(16);
  auto run = [&](const char* what, int nt, int bm, double values) {
    s.tcount.ptr<uint32_t>()[0] = nt;
    double best = 1e9;
    for (int it = 0; it < 4; it++) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      { Enc e(g, cb); x3_run(e, s, W, x, K, rowmap, s.xa, out, N, nt, bm, bm == 1 ? nt : RMAX); e.end(); }
      [cb commit]; [cb waitUntilCompleted];
      best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e3);
    }
    printf("bench %-34s %8.3f ms GPU  %7.1f G weights decoded/s\n", what, best, values / best / 1e6);
  };
  for (int P : {6, 48, 96, 384}) {  // decode: 1 / 8 / 16 / 64 agents x top-6
    for (int p = 0; p < P; p++) { uint32_t* t = s.tiles.ptr<uint32_t>() + 4 * p; t[0] = p; t[1] = (uint32_t)(rng() % E); t[2] = 1; }
    char w[64]; snprintf(w, sizeof w, "pairs %d (1 row)", P);
    run(w, P, 1, (double)P * K * N);
  }
  for (int P : {48, 96, 384}) {  // decode pairs grouped by expert (DS_X3_SORT_ROWS): random picks, 8-row tiles
    std::vector<int> pick(P);
    for (auto& v : pick) v = (int)(rng() % E);
    std::sort(pick.begin(), pick.end());
    int nt = 0;
    for (int i = 0; i < P;) {
      int j = i;
      while (j < P && pick[j] == pick[i] && j - i < 8) j++;
      uint32_t* t = s.tiles.ptr<uint32_t>() + 4 * nt; t[0] = i; t[1] = pick[i]; t[2] = j - i; nt++;
      i = j;
    }
    char w[64]; snprintf(w, sizeof w, "pairs %d grouped, %d tiles", P, nt);
    run(w, nt, 8, (double)nt * K * N);
  }
  for (int bm : {8, 64, 65})  // 65: 64-row tiles on matmul2d
    for (int R : {2048, 4096, 12288}) {
      s.nax = bm == 65;
      const int bmx = bm;
      if (bm == 65 && !g.nax) continue;  // prefill: R sorted rows (2048 / 4096 tokens x 6 / 2048 tokens) in bm-row tiles
      int nt = 0, r = 0;
      const int per = R / E;
      for (int e = 0; e < E && r < R; e++) {
        int left = e == E - 1 ? R - r : per;
        while (left > 0) { const int n = std::min(bm == 65 ? 64 : bm, left); uint32_t* t = s.tiles.ptr<uint32_t>() + 4 * nt; t[0] = r; t[1] = e; t[2] = n; nt++; r += n; left -= n; }
      }
      char w[64]; snprintf(w, sizeof w, "prefill %d rows, %d tiles of <= %d%s", R, nt, bmx == 65 ? 64 : bmx, bmx == 65 ? " NAX" : "");
      run(w, nt, bmx == 65 ? 64 : bmx, (double)nt * K * N);
    }
}

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    if (argc > 2 && std::string(argv[2]) == "--bench") { bench(g); return 0; }
    bool ok = true;
    for (int hb : {4, 5, 6, 8, 10, 12, 16}) ok &= t1(g, hb);
    std::vector<std::vector<double>> ref;
    for (auto [K, N, hb] : {std::tuple{512, 256, 6}, std::tuple{256, 512, 5}, std::tuple{384, 384, 10}, std::tuple{256, 256, 12}}) {
      X3Experts W = synth(g, 3, K, N, hb, ref);
      char label[64];
      snprintf(label, sizeof label, "synthetic %dx%d", K, N);
      ok &= t2(g, label, W, ref);
      ok &= t2_fold(g, label, W, ref[0]);
    }
    if (argc > 3) {  // real tensors of a pack
      Checkpoint ck(argv[2], ds_names(argv[2]));
      for (int i = 3; i < argc; i++) {
        const std::string p = argv[i];
        X3Experts W = load_x3_linear(g, ck, p);
        if (!W) { fprintf(stderr, "%s: not an EXL3 linear\n", p.c_str()); return 1; }
        std::vector<std::vector<double>> r1{host_dequant(W.tr.ptr<uint32_t>(), W.suh.ptr<uint16_t>(), W.svh.ptr<uint16_t>(), W.K, W.N, W.hb)};
        ok &= t2(g, p.c_str(), W, r1);
        ok &= t2_fold(g, p.c_str(), W, r1[0]);
      }
    }
    printf("ds_exl3_test: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
  }
}
