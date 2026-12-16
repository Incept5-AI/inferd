// NVFP4 native experts (nvfp4-mac lane, 16 Dec 2026): src/formats/nvfp4.h and the type-100 kernels
// (kernels/moe/gguf_dec.h on moe_gg.metal / moe_gg_nax.metal) against fp64 references. GPU, no model unless a
// checkpoint is given.
//   0. every e2m1 code and every e4m3 byte: nvfp4.h's decoders against the formats' definitions written out
//      independently; formats::e4m3_f (the n-gram table's LUT) equal for every non-NaN byte.
//   1. the GPU decode, exactly: gg_qmv on one-hot activations returns each weight in fp32; it must equal
//      nvfp4::packed_value exactly (as a value: -0 comes back +0), for rows that hold all 16 codes and all 254 non-NaN scale bytes, and be within
//      fp32 rounding of the fp64 file value e2m1 x e4m3 x weight_scale_2.
//   2. gg_qmv on random rows and activations at K 512 / 2048 vs an fp64 dot of the file values.
//   3. the decode-sized MoE chain (moe_plan -> moe_gg_gu -> moe_gg_dn, shared expert 8-bit affine) at T 1, 3, 8, with
//      the tuned launches (moe_gg_gu2r, moe_gg_dnb) byte-identical to it.
//   4. gg_gqmm and, on NAX GPUs, gg_gqmm_nax (16 / 32 / 64-row tiles, 64 and 128 wide) over expert-sorted rows.
//   5. the mid-size chain (xmoe_planu -> moe_gg_gu2u -> moe_gg_dn2u -> xmoe_combu) at T 12 and 33.
//   6. (with a checkpoint dir) real tensors: layer 0's (and the last layer's) gate|up and down stacks through
//      Qwen4HfSource::native_read, every value of 4 experts against the file's bytes in fp64; gg_qmv on those rows vs an
//      fp64 dot; the FP8 n-gram table's rows (PleTable host_rows' rule) for 4,096 random ids vs fp64.
//   build/nvfp4_test [metallib (default build/core.metallib)] [checkpoint dir]
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "../src/backend/metal/gpu.h"
#include "../src/formats/convert.h"
#include "../src/formats/qwen4_hf.h"

using namespace formats;
static std::mt19937 rng(1612);
static constexpr uint32_t NV = nvfp4::kType;

// The definitions, written out from the OCP MX / NVIDIA format tables (not from nvfp4.h).
static double def_e2m1(int c) {
  const int s = (c >> 3) & 1, e = (c >> 1) & 3, m = c & 1;
  const double v = e == 0 ? 0.5 * m : std::pow(2.0, e - 1) * (1.0 + 0.5 * m);
  return s ? -v : v;
}
static double def_e4m3(int b) {  // e4m3fn: S EEEE MMM, bias 7, E = 0 subnormal (2^-6 x M / 8), S.1111.111 NaN
  const int s = (b >> 7) & 1, e = (b >> 3) & 15, m = b & 7;
  if (e == 15 && m == 7) return NAN;
  const double v = e == 0 ? std::pow(2.0, -6) * (m / 8.0) : std::pow(2.0, e - 7) * (1.0 + m / 8.0);
  return s ? -v : v;
}

// A stack of n rows at K in the checkpoint's layout (codes [n, K / 2], scales [n, K / 16], one s2) plus packed rows.
struct Rows {
  int n = 0, K = 0;
  std::vector<uint8_t> codes, scales, packed;
  float s2 = 0;
  size_t rb = 0;
  double v(int r, int j) const { return nvfp4::file_value(codes.data(), scales.data(), s2, K, r, j); }
};
static uint8_t rnd_scale() {  // a positive e4m3 block scale of a realistic range (exponents 3..10), never NaN
  return (uint8_t)(((3 + rng() % 8) << 3) | (rng() & 7));
}
static Rows rand_rows(int n, int K, float s2 = 0) {
  Rows w;
  w.n = n, w.K = K, w.rb = nvfp4::row_bytes(K);
  w.s2 = s2 ? s2 : std::uniform_real_distribution<float>(2e-4f, 2e-3f)(rng);
  w.codes.resize((size_t)n * K / 2);
  w.scales.resize((size_t)n * K / 16);
  for (auto& b : w.codes) b = (uint8_t)rng();
  for (auto& b : w.scales) b = rnd_scale();
  w.packed.resize((size_t)n * w.rb);
  for (int r = 0; r < n; r++) nvfp4::pack_row(&w.codes[(size_t)r * K / 2], &w.scales[(size_t)r * K / 16], w.s2, K, &w.packed[(size_t)r * w.rb]);
  return w;
}
// E experts x N rows, each expert with its own s2, stacked as the loader stacks them ([E][N] rows): the file values.
struct Stack {
  int E = 0, N = 0, K = 0;
  size_t rb = 0;
  std::vector<uint8_t> packed;
  std::vector<float> f;  // fp64 file values rounded to fp32 only for storage (the reference dots use them in fp64)
  std::vector<double> fd;
};
static Stack rand_stack(int E, int N, int K) {
  Stack s;
  s.E = E, s.N = N, s.K = K, s.rb = nvfp4::row_bytes(K);
  s.packed.resize((size_t)E * N * s.rb);
  s.fd.resize((size_t)E * N * K);
  for (int e = 0; e < E; e++) {
    Rows w = rand_rows(N, K);
    memcpy(&s.packed[(size_t)e * N * s.rb], w.packed.data(), w.packed.size());
    for (int r = 0; r < N; r++)
      for (int j = 0; j < K; j++) s.fd[((size_t)e * N + r) * K + j] = w.v(r, j);
  }
  return s;
}
static void put_bf16(BufRef b, const std::vector<float>& f) { for (size_t i = 0; i < f.size(); i++) b.ptr<uint16_t>()[i] = f_bf16(f[i]); }
static std::vector<float> rnd_vec(size_t n, float a) {
  std::uniform_real_distribution<float> u(-a, a);
  std::vector<float> v(n);
  for (auto& x : v) x = bf16_f(f_bf16(u(rng)));
  return v;
}
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t*)p)[i]; h *= 1099511628211ull; }
  return h;
}
static float r16(float x) { return bf16_f(f_bf16(x)); }
static double ulp16(double v) { return std::ldexp(1.0, std::ilogb(std::fabs(v) + 1e-30) - 7); }
static std::vector<float> nb16(double v) {
  uint32_t u; const float f = (float)v; memcpy(&u, &f, 4);
  const uint32_t lo = u & 0xffff0000u, hi = lo + 0x10000u;
  float a, b; memcpy(&a, &lo, 4); memcpy(&b, &hi, 4);
  return {a, b};
}
static void run(Gpu& g, const std::function<void(Enc&)>& f) {
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  Enc e(g, cb);
  f(e);
  e.end();
  [cb commit];
  [cb waitUntilCompleted];
}
// gg_qmv: Y[r][n] = sum_k W[n][k] x[r][k] (fp32), W packed rows of rb bytes
static std::vector<float> qmv(Gpu& g, const uint8_t* w, int N, size_t rb, int K, const std::vector<float>& x, int R) {
  BufRef W = g.alloc((size_t)N * rb), X = g.alloc((size_t)R * K * 2), Y = g.alloc((size_t)R * N * 4);
  memcpy(W.ptr<uint8_t>(), w, (size_t)N * rb);
  put_bf16(X, x);
  struct { int N, K, rb; } a{N, K, (int)rb};
  char nm[32];
  snprintf(nm, sizeof nm, "gg_qmv_%u", NV);
  run(g, [&](Enc& e) { e.k(nm).buf(0, X).buf(1, W).buf(2, Y).args(3, a); e.groups(S3((N + 7) / 8, R), S3(256)); });
  return std::vector<float>(Y.ptr<float>(), Y.ptr<float>() + (size_t)R * N);
}
// the shared expert, affine 8-bit group 64 (as the trunk's converted load holds it)
static void aff(Gpu& g, int Nr, int Kc, BufRef& q, BufRef& s, BufRef& b, std::vector<float>& f) {
  q = g.alloc((size_t)Nr * Kc), s = g.alloc((size_t)Nr * (Kc / 64) * 2), b = g.alloc((size_t)Nr * (Kc / 64) * 2);
  f.resize((size_t)Nr * Kc);
  for (int n = 0; n < Nr; n++)
    for (int j = 0; j < Kc / 64; j++) {
      const float sc = r16(0.0005f + 0.0001f * (rng() % 10)), bi = r16(-0.06f);
      s.ptr<uint16_t>()[n * (Kc / 64) + j] = f_bf16(sc);
      b.ptr<uint16_t>()[n * (Kc / 64) + j] = f_bf16(bi);
      for (int c = 0; c < 64; c++) {
        const uint8_t v = (uint8_t)rng();
        q.ptr<uint8_t>()[(size_t)n * Kc + j * 64 + c] = v;
        f[(size_t)n * Kc + j * 64 + c] = sc * v + bi;
      }
    }
}
// The chains' reference on the GPU's routing: gate/up within a bf16 neighbourhood, down + combine within slack.
static int check_chain(int T, int k, int I, int H, const Stack& gu, const Stack& dn, const std::vector<float>& sgf,
                       const std::vector<float>& sdf, const std::vector<float>& x, const int* RI, const float* RW, const float* RS,
                       const uint16_t* ACT, const uint16_t* OUT, double& wgu, double& wdn) {
  int nbad = 0;
  for (int t = 0; t < T; t++) {
    for (int j = 0; j <= k; j++) {
      const int ex = j < k ? RI[t * k + j] : -1;
      if (j < k && (ex < 0 || ex >= gu.E)) return 1 << 20;
      for (int n = 0; n < I; n++) {
        double a = 0, b = 0;
        for (int c = 0; c < H; c++) {
          const double wg = j < k ? gu.fd[((size_t)ex * 2 * I + n) * H + c] : sgf[(size_t)n * H + c];
          const double wu = j < k ? gu.fd[((size_t)ex * 2 * I + n + I) * H + c] : sgf[(size_t)(n + I) * H + c];
          a += wg * x[(size_t)t * H + c];
          b += wu * x[(size_t)t * H + c];
        }
        const float got = bf16_f(ACT[((size_t)t * (k + 1) + j) * I + n]);
        double err = 1e30;
        for (float gc : nb16(a))
          for (float uc : nb16(b)) {
            const float rf = r16(r16(gc / (1.f + std::exp(-gc))) * uc);
            err = std::min(err, std::fabs(got - rf) / (std::fabs(rf) * 0.02 + 1e-3));
          }
        wgu = std::max(wgu, err);
        nbad += err > 1;
      }
    }
    for (int h = 0; h < H; h++) {
      double acc = 0, mag = 0, slack = 0;
      for (int j = 0; j <= k; j++) {
        double d = 0;
        for (int c = 0; c < I; c++) {
          const double w = j < k ? dn.fd[((size_t)RI[t * k + j] * H + h) * I + c] : sdf[(size_t)h * I + c];
          d += w * bf16_f(ACT[((size_t)t * (k + 1) + j) * I + c]);
        }
        const double wt = j < k ? RW[t * k + j] : RS[t];
        acc += wt * r16((float)d);
        mag += std::fabs(wt * d);
        slack += std::fabs(wt) * ulp16(d);
      }
      const float got = bf16_f(OUT[(size_t)t * H + h]);
      const double err = std::fabs(got - acc) / (slack + ulp16(acc) + 1e-5 * mag + 1e-4);
      wdn = std::max(wdn, err);
      nbad += err > 1;
    }
  }
  return nbad;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    int fails = 0;
    // ---- 0. host decoders vs the definitions
    {
      int bad = 0;
      for (int c = 0; c < 16; c++) bad += nvfp4::e2m1(c) != def_e2m1(c) || std::signbit(nvfp4::e2m1(c)) != std::signbit(def_e2m1(c));
      for (int b = 0; b < 256; b++) {
        const double a = nvfp4::e4m3((uint8_t)b), d = def_e4m3(b);
        if (std::isnan(d)) { bad += !std::isnan(a) || !nvfp4::e4m3_nan((uint8_t)b) || !std::isnan(e4m3_f((uint8_t)b)); continue; }
        bad += a != d || std::signbit(a) != std::signbit(d) || nvfp4::e4m3_nan((uint8_t)b) || (double)e4m3_f((uint8_t)b) != d;
      }
      fails += bad > 0;
      printf("host decode: 16 e2m1 codes, 256 e4m3 bytes (2 NaN) vs the definitions: %d wrong %s\n", bad, bad ? "FAIL" : "ok");
    }
    // ---- 1. the GPU decode, exact: one-hot activations through gg_qmv
    {
      const int K = 512, N = 8;
      Rows w = rand_rows(N, K, 0.00123f);
      int sb = 0;  // every non-NaN scale byte once (254 of them), then repeats
      for (auto& s : w.scales) { while (nvfp4::e4m3_nan((uint8_t)sb)) sb = (sb + 1) & 255; s = (uint8_t)sb; sb = (sb + 1) & 255; }
      for (int r = 0; r < N; r++)  // and every code in every row's first 16 values
        for (int j = 0; j < 8; j++) w.codes[(size_t)r * K / 2 + j] = (uint8_t)((2 * j) | ((2 * j + 1) << 4));
      for (int r = 0; r < N; r++) nvfp4::pack_row(&w.codes[(size_t)r * K / 2], &w.scales[(size_t)r * K / 16], w.s2, K, &w.packed[(size_t)r * w.rb]);
      std::vector<float> x((size_t)K * K, 0.f);
      for (int j = 0; j < K; j++) x[(size_t)j * K + j] = 1.f;
      auto y = qmv(g, w.packed.data(), N, w.rb, K, x, K);
      int nexact = 0, nround = 0;
      double worst = 0;
      for (int j = 0; j < K; j++)
        for (int n = 0; n < N; n++) {
          const float got = y[(size_t)j * N + n], pv = nvfp4::packed_value(&w.packed[(size_t)n * w.rb], j);
          const double fv = w.v(n, j);
          nexact += got != pv;  // as values: a weight of -0 sums to +0 (the dot product starts from +0)
          const double rel = fv == 0 ? std::fabs(got) : std::fabs(got - fv) / std::fabs(fv);
          worst = std::max(worst, rel);
          nround += rel > 0x1p-23;  // one fp32 rounding (of e4m3 x s2) at most
        }
      const bool ok = !nexact && !nround;
      fails += !ok;
      printf("GPU decode (one-hot gg_qmv, %d values, all codes and scale bytes): %d differ from packed_value, worst rel. vs fp64 %.3g (%d over 2^-23) %s\n",
             K * N, nexact, worst, nround, ok ? "ok" : "FAIL");
    }
    // ---- 2. gg_qmv, random
    for (int K : {512, 2048}) {
      const int N = 24, R = 3;
      Rows w = rand_rows(N, K);
      auto x = rnd_vec((size_t)R * K, 1.f);
      auto y = qmv(g, w.packed.data(), N, w.rb, K, x, R);
      double worst = 0;
      for (int r = 0; r < R; r++)
        for (int n = 0; n < N; n++) {
          double ref = 0, mag = 0;
          for (int k = 0; k < K; k++) { const double p = w.v(n, k) * x[(size_t)r * K + k]; ref += p; mag += std::fabs(p); }
          worst = std::max(worst, std::fabs(y[(size_t)r * N + n] - ref) / (2e-5 * mag + 1e-6));
        }
      fails += worst > 1;
      printf("gg_qmv NVFP4 K %4d: worst err / tol %.3f %s (out %016llx)\n", K, worst, worst <= 1 ? "ok" : "FAIL",
             (unsigned long long)fnv(y.data(), y.size() * 4));
    }
    // ---- 3. the decode-sized MoE chain
    {
      const int E = 16, k = 4, I = 512, H = 2048;
      for (int T : {1, 3, 8}) {
        Stack gu = rand_stack(E, 2 * I, H), dn = rand_stack(E, H, I);
        BufRef sgq, sgs, sgb, sdq, sds, sdb;
        std::vector<float> sgf, sdf;
        aff(g, 2 * I, H, sgq, sgs, sgb, sgf);
        aff(g, H, I, sdq, sds, sdb, sdf);
        auto x = rnd_vec((size_t)T * H, 1.f);
        std::vector<float> lg((size_t)T * (E + 1));
        for (auto& v : lg) v = std::uniform_real_distribution<float>(-2, 2)(rng);
        BufRef GU = g.alloc(gu.packed.size()), DN = g.alloc(dn.packed.size()), X = g.alloc(x.size() * 2), RL = g.alloc(lg.size() * 4);
        BufRef RI = g.alloc(T * k * 4), RW = g.alloc(T * k * 4), RS = g.alloc(T * 4), PL = g.alloc((1 + 8 * k * 9) * 4);
        BufRef ACT = g.alloc((size_t)8 * (k + 1) * I * 2), OUT = g.alloc((size_t)T * H * 2);
        memcpy(GU.ptr<uint8_t>(), gu.packed.data(), gu.packed.size());
        memcpy(DN.ptr<uint8_t>(), dn.packed.data(), dn.packed.size());
        put_bf16(X, x);
        memcpy(RL.ptr<float>(), lg.data(), lg.size() * 4);
        const int gt = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
        struct { int k, I, K, xr, T, rb; } ga{k, I, H, 0, T, (int)gu.rb};
        struct { int k, I, H, xr, assign, rb; } da{k, I, H, 0, 1, (int)dn.rb};
        char nm[40], nm2[40];
        snprintf(nm, sizeof nm, "moe_gg_gu_%u_8_t%d", NV, gt);
        snprintf(nm2, sizeof nm2, "moe_gg_dn_%u_8", NV);
        run(g, [&](Enc& e) {
          struct { int E, k, stride, T, dedup; } pa{E, k, E + 1, T, 1};
          e.k("moe_plan").buf(0, RL).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, PL).args(5, pa);
          e.groups(S3(1), S3(256));
          e.k(nm).buf(0, X).buf(1, PL).buf(2, GU).buf(5, sgq).buf(6, sgs).buf(7, sgb).buf(8, ACT).args(9, ga);
          e.groups(S3(I / 8, T * k + T), S3(256));
          e.k(nm2).buf(0, ACT).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, DN).buf(7, sdq).buf(8, sds).buf(9, sdb).buf(10, OUT).args(11, da);
          e.groups(S3(H / 8, T), S3(256));
        });
        // the tuned launches must reproduce moe_gg_gu / moe_gg_dn byte for byte
        BufRef ACT2 = g.alloc((size_t)8 * (k + 1) * I * 2), OUT2 = g.alloc((size_t)T * H * 2);
        for (int v = 0; v < 4; v++) {
          const int rps = v < 2 ? 2 : 4, hb = v % 2 ? 16 : 8;
          memcpy(ACT2.ptr<uint8_t>(), ACT.ptr<uint8_t>(), (size_t)8 * (k + 1) * I * 2);
          run(g, [&](Enc& e) {
            if (T == 1) {
              snprintf(nm, sizeof nm, "moe_gg_gu2r_%u_8_r%d", NV, rps);
              memset(ACT2.ptr<uint8_t>(), 0, (size_t)(k + 1) * I * 2);
              e.k(nm).buf(0, X).buf(1, PL).buf(2, GU).buf(5, sgq).buf(6, sgs).buf(7, sgb).buf(8, ACT2).args(9, ga);
              e.groups(S3(I / (8 * rps), k + 1), S3(256));
            }
            snprintf(nm2, sizeof nm2, "moe_gg_dnb_%u_8_h%d", NV, hb);
            e.k(nm2).buf(0, ACT2).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, DN).buf(7, sdq).buf(8, sds).buf(9, sdb).buf(10, OUT2).args(11, da);
            e.groups(S3(H / hb, T), S3(256));
          });
          const bool sa = !memcmp(ACT2.ptr<uint8_t>(), ACT.ptr<uint8_t>(), (size_t)T * (k + 1) * I * 2);
          const bool so = !memcmp(OUT2.ptr<uint8_t>(), OUT.ptr<uint8_t>(), (size_t)T * H * 2);
          if (!sa || !so) { printf("  FAIL tuned T %d rps %d hb %d: act %s, out %s\n", T, rps, hb, sa ? "same" : "DIFFERS", so ? "same" : "DIFFERS"); fails++; }
        }
        double wgu = 0, wdn = 0;
        const int nbad = check_chain(T, k, I, H, gu, dn, sgf, sdf, x, RI.ptr<int>(), RW.ptr<float>(), RS.ptr<float>(),
                                     ACT.ptr<uint16_t>(), OUT.ptr<uint16_t>(), wgu, wdn);
        fails += nbad > 0;
        printf("moe chain NVFP4 T %d: gate/up worst %.3f, down worst %.3f (of tolerance) %s (out %016llx)\n", T, wgu, wdn,
               nbad ? "FAIL" : "ok", (unsigned long long)fnv(OUT.ptr<uint8_t>(), (size_t)T * H * 2));
      }
    }
    // ---- 4. gg_gqmm / gg_gqmm_nax
    for (int nax = 0; nax < (g.nax ? 6 : 1); nax++)
      for (int K : {512, 2048}) {
        const int E = 12, N = 128;
        std::vector<int> cnt(E), offs(E);
        int R = 0;
        for (int x = 0; x < E; x++) { cnt[x] = x % 5 == 3 ? 0 : (int)(rng() % 77); offs[x] = R; R += cnt[x]; }
        Stack w = rand_stack(E, N, K);
        auto a = rnd_vec((size_t)R * K, 1.f);
        BufRef W = g.alloc(w.packed.size()), A = g.alloc(a.size() * 2), O = g.alloc(E * 4), C = g.alloc((size_t)R * N * 2);
        memcpy(W.ptr<uint8_t>(), w.packed.data(), w.packed.size());
        put_bf16(A, a);
        memcpy(O.ptr<int>(), offs.data(), E * 4);
        memset(C.ptr<uint8_t>(), 0xff, (size_t)R * N * 2);
        struct { int R, N, K, E, rb; } ga{R, N, K, E, (int)w.rb};
        char nm[32];
        if (nax == 5) snprintf(nm, sizeof nm, "gg_gqmm_nax_%u_m16", NV);
        else if (nax) snprintf(nm, sizeof nm, "gg_gqmm_nax_%u_m%d%s", NV, nax % 2 ? 32 : 64, nax >= 3 ? "_n128" : "");
        else snprintf(nm, sizeof nm, "gg_gqmm_%u", NV);
        const int tm = nax == 5 ? 16 : nax && nax % 2 == 0 ? 64 : 32, tn = nax == 5 ? 64 : nax >= 3 ? 128 : nax ? 64 : 32;
        BufRef TL = g.alloc((size_t)(R / 16 + E + 2) * 16);
        run(g, [&](Enc& e) {
          struct { int R, E, TM; } ta{R, E, tm};
          e.k("gg_tiles").buf(0, O).buf(1, TL).args(2, ta);
          e.threads(S3(1), S3(1));
          e.k(nm).buf(0, A).buf(1, W).buf(4, TL).buf(5, C).args(6, ga);
          e.groups(S3(N / tn, (R + tm - 1) / tm + std::min(E, R)), S3(nax == 3 || nax == 4 ? 256 : 128));
        });
        double worst = 0;
        int x = 0;
        for (int q = 0; q < R; q++) {
          while (q >= offs[x] + cnt[x]) x++;
          for (int n = 0; n < N; n++) {
            double ref = 0, mag = 0;
            for (int kk = 0; kk < K; kk++) { const double pr = w.fd[((size_t)x * N + n) * K + kk] * a[(size_t)q * K + kk]; ref += pr; mag += std::fabs(pr); }
            const float got = bf16_f(C.ptr<uint16_t>()[(size_t)q * N + n]);
            worst = std::max(worst, std::isfinite(got) ? std::fabs(got - ref) / (ulp16(ref) + 2e-5 * mag + 1e-6) : 1e30);
          }
        }
        fails += worst > 1;
        printf("%-15s NVFP4 K %4d: %d rows over %d experts, worst err / tol %.3f %s (out %016llx)\n", nm, K, R, E, worst,
               worst <= 1 ? "ok" : "FAIL", (unsigned long long)fnv(C.ptr<uint8_t>(), (size_t)R * N * 2));
      }
    // ---- 5. the mid-size chain
    for (int T : {12, 33}) {
      const int E = 16, k = 4, I = 512, H = 2048, NM = T * k;
      Stack gu = rand_stack(E, 2 * I, H), dn = rand_stack(E, H, I);
      BufRef sgq, sgs, sgb, sdq, sds, sdb;
      std::vector<float> sgf, sdf;
      aff(g, 2 * I, H, sgq, sgs, sgb, sgf);
      aff(g, H, I, sdq, sds, sdb, sdf);
      auto x = rnd_vec((size_t)T * H, 1.f);
      std::vector<float> lg((size_t)T * (E + 1));
      for (auto& v : lg) v = std::uniform_real_distribution<float>(-2, 2)(rng);
      BufRef GU = g.alloc(gu.packed.size()), DN = g.alloc(dn.packed.size()), X = g.alloc(x.size() * 2), RL = g.alloc(lg.size() * 4);
      BufRef RI = g.alloc(NM * 4), RW = g.alloc(NM * 4), RS = g.alloc(T * 4), PL = g.alloc((2 + 3 * NM) * 4);
      BufRef ACT = g.alloc((size_t)T * (k + 1) * I * 2), DO = g.alloc((size_t)T * (k + 1) * H * 2), OUT = g.alloc((size_t)T * H * 2);
      memcpy(GU.ptr<uint8_t>(), gu.packed.data(), gu.packed.size());
      memcpy(DN.ptr<uint8_t>(), dn.packed.data(), dn.packed.size());
      put_bf16(X, x);
      memcpy(RL.ptr<float>(), lg.data(), lg.size() * 4);
      char nm[40], nm2[40];
      snprintf(nm, sizeof nm, "moe_gg_gu2u_%u_8", NV);
      snprintf(nm2, sizeof nm2, "moe_gg_dn2u_%u_8_h8", NV);
      run(g, [&](Enc& e) {
        struct { int E, k, stride, T, NM; } pu{E, k, E + 1, T, NM};
        e.k("xmoe_planu").buf(0, RL).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, PL).args(5, pu);
        e.groups(S3(1), S3(1024));
        struct { int k, I, K, xr, T, NM, rb; } ga{k, I, H, 0, T, NM, (int)gu.rb};
        e.k(nm).buf(0, X).buf(1, PL).buf(2, GU).buf(5, sgq).buf(6, sgs).buf(7, sgb).buf(8, ACT).args(9, ga);
        e.groups(S3(I / 8, NM + 1), S3(256));
        struct { int k, I, H, xr, T, NM, rb; } da{k, I, H, 0, T, NM, (int)dn.rb};
        e.k(nm2).buf(0, ACT).buf(1, PL).buf(2, DN).buf(5, sdq).buf(6, sds).buf(7, sdb).buf(8, DO).args(9, da);
        e.groups(S3(H / 8, NM + 1), S3(256));
        struct { int k, H, assign; } ca{k, H, 1};
        e.k("xmoe_combu").buf(0, DO).buf(1, RW).buf(2, RS).buf(3, OUT).args(4, ca);
        e.threads(S3(H, T), S3(256));
      });
      double wgu = 0, wdn = 0;
      const int nbad = check_chain(T, k, I, H, gu, dn, sgf, sdf, x, RI.ptr<int>(), RW.ptr<float>(), RS.ptr<float>(),
                                   ACT.ptr<uint16_t>(), OUT.ptr<uint16_t>(), wgu, wdn);
      fails += nbad > 0;
      printf("mid-size chain NVFP4 T %2d: gate/up worst %.3f, down worst %.3f (of tolerance) %s (out %016llx)\n", T, wgu, wdn,
             nbad ? "FAIL" : "ok", (unsigned long long)fnv(OUT.ptr<uint8_t>(), (size_t)T * H * 2));
    }
    // ---- 6. real tensors
    if (argc > 2) {
      Qwen4HfSource src(argv[2]);
      if (!src.native) { printf("%s: not an NVFP4 checkpoint\n", argv[2]); return 1; }
      const auto& T = src.inner->t;
      int layers = 0;
      while (src.native_has("model.layers." + std::to_string(layers) + ".mlp.switch_mlp.down_proj.weight")) layers++;
      for (int l : {0, layers - 1})
        for (int which = 0; which < 2; which++) {
          const std::string c = "model.layers." + std::to_string(l) + ".mlp.switch_mlp.";
          const std::vector<std::string> names = which ? std::vector<std::string>{c + "down_proj.weight"}
                                                       : std::vector<std::string>{c + "gate_proj.weight", c + "up_proj.weight"};
          const auto st = src.native_stack(names);
          std::vector<uint8_t> buf(src.native_bytes(st));
          src.native_read(st, buf.data(), buf.size());
          int nbad = 0, nrel = 0;
          double worst = 0;
          size_t nvals = 0;
          for (int e : {0, 1, st.E / 2, st.E - 1}) {
            int n0 = 0;
            for (size_t i = 0; i < names.size(); i++) {
              const std::string fk = "model.language_model.layers." + std::to_string(l) + ".mlp.experts." + std::to_string(e) + "." +
                                     (which ? "down_proj" : i ? "up_proj" : "gate_proj") + ".weight";
              const TensorInfo &tw = T.at(fk), &ts = T.at(fk + "_scale"), &t2 = T.at(fk + "_scale_2");
              std::vector<uint8_t> q(tw.nbytes), s(ts.nbytes);
              float s2 = 0;
              src.inner->read(tw, q.data());
              src.inner->read(ts, s.data());
              src.inner->read(t2, &s2);
              const int N = st.ns[i], K = st.K;
              for (int r = 0; r < N; r++) {
                const uint8_t* row = &buf[((size_t)e * st.N + n0 + r) * st.rb];
                for (int j = 0; j < K; j++) {
                  const double fv = nvfp4::file_value(q.data(), s.data(), s2, K, r, j);
                  const float pv = nvfp4::packed_value(row, j);
                  const double rel = fv == 0 ? std::fabs(pv) : std::fabs(pv - fv) / std::fabs(fv);
                  worst = std::max(worst, rel);
                  nrel += rel > 0x1p-23;
                  nvals++;
                }
                // the repack moved every code and scale byte, and nothing else
                const uint8_t* b = row + nvfp4::kHeader;
                for (int bl = 0; bl < K / 256; bl++) {
                  nbad += memcmp(b + bl * 144, &q[(size_t)r * K / 2 + bl * 128], 128) != 0;
                  nbad += memcmp(b + bl * 144 + 128, &s[(size_t)r * K / 16 + bl * 16], 16) != 0;
                }
                float h2;
                memcpy(&h2, row, 4);
                nbad += memcmp(&h2, &s2, 4) != 0;
              }
              // gg_qmv over this expert part's rows vs an fp64 dot of the file values
              auto x = rnd_vec((size_t)2 * K, 1.f);
              auto y = qmv(g, &buf[((size_t)e * st.N + n0) * st.rb], N, st.rb, K, x, 2);
              double wq = 0;
              for (int rr = 0; rr < 2; rr++)
                for (int r = 0; r < N; r++) {
                  double ref = 0, mag = 0;
                  for (int j = 0; j < K; j++) { const double p = nvfp4::file_value(q.data(), s.data(), s2, K, r, j) * x[(size_t)rr * K + j]; ref += p; mag += std::fabs(p); }
                  wq = std::max(wq, std::fabs(y[(size_t)rr * N + r] - ref) / (2e-5 * mag + 1e-9));
                }
              nbad += wq > 1;
              worst = std::max(worst, 0.0);
              n0 += N;
            }
          }
          const bool ok = !nbad && !nrel;
          fails += !ok;
          printf("real layer %d %s [%d, %d, %d]: %zu values of 4 experts, worst rel. vs fp64 %.3g (%d over 2^-23), %d byte / GEMV faults %s\n",
                 l, which ? "down" : "gate|up", st.E, st.N, st.K, nvals, worst, nrel, nbad, ok ? "ok" : "FAIL");
        }
      // the FP8 n-gram table: PleTable's host rule bf16(e4m3 x scale) for random ids vs fp64
      for (auto& [pfx, f] : src.ng_fp8) {
        int64_t total = 0;
        for (auto v : f.sizes) total += v;
        int nbad = 0;
        for (int i = 0; i < 4096; i++) {
          const int64_t id = (int64_t)(rng() % (uint64_t)total);
          const TensorInfo& sh = f.shards[(size_t)(id / f.R)];
          std::vector<uint8_t> row((size_t)f.W);
          src.read_range(sh, (size_t)(id % f.R) * f.W, row.size(), row.data());
          for (int d = 0; d < f.W; d++) {
            const float host = bf16_f(f_bf16(e4m3_f(row[d]) * f.scale));
            const double ref = nvfp4::e4m3(row[d]) * (double)f.scale;
            // one rounding to bf16 of the (exact in fp32? check) product: within half a bf16 step of fp64
            nbad += !(std::fabs(host - ref) <= 0.5 * ulp16(ref) * 1.0000001 + 1e-30);
          }
        }
        fails += nbad > 0;
        printf("real n-gram table %s: %zu FP8 shards of [%lld, %lld], scale %g: 4096 random rows within half a bf16 step of fp64: %d faults %s\n",
               pfx.c_str(), f.shards.size(), (long long)f.R, (long long)f.W, (double)f.scale, nbad, nbad ? "FAIL" : "ok");
      }
    }
    printf(fails ? "nvfp4_test: FAILED (%d)\n" : "nvfp4_test: ok\n", fails);
    return fails ? 1 : 0;
  }
}
