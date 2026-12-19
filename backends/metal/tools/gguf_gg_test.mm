// GGUF_NATIVE kernels (kernels/moe/moe_gg.metal) against the host dequantiser (src/formats/gguf.h, == gguf-py by
// tools/gguf_test.py) on random blocks. GPU, no model (gap-gguf lane, 12 Dec 2026).
//   1. gg_qmv per type (Q8_0, Q4_K, Q5_K, Q6_K, IQ4_XS) at K 512 and 2048: every output within fp32 rounding of an
//      fp64 dot over the host's dequantised values (|err| <= 2e-5 * sum |w x| + 1e-6).
//   2. the native MoE chain moe_plan -> moe_gg_gu -> moe_gg_dn for T = 1, 3 and 8 rows (E 16, k 4, I 512, H 2048,
//      shared expert 8-bit affine) against a host reference fed the GPU's own routing (bf16-rounded outputs: within
//      1 bf16 ulp-ish, |err| <= 1e-2 * scale).
//   3. gg_gqmm (the prefill gathered GEMM) per type at K 512 / 2048 over expert-sorted rows with random counts (empty
//      experts, partial tiles) against an fp64 dot (bf16 output: one bf16 step plus fp32 rounding; unwritten = NaN fails).
//   5. the mid-size chain (xmoe_planu -> moe_gg_gu2u -> moe_gg_dn2u -> xmoe_combu) at T 12 and 33, against a host
//      reference fed the GPU's routing (tolerances as in 2).
//   build/gguf_gg_test [metallib (default build/core.metallib)]
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>
#include "../src/backend/metal/gpu.h"
#include "../src/formats/gguf.h"
#include "../src/formats/convert.h"

using namespace formats;
static std::mt19937 rng(1212);
static uint16_t rnd_f16(float lo, float hi) {  // a finite f16 in [lo, hi)
  std::uniform_real_distribution<float> u(lo, hi);
  const float f = u(rng);
  _Float16 h = (_Float16)f;
  uint16_t b;
  memcpy(&b, &h, 2);
  return b;
}
// n random rows of K values in type ty: random bytes with sane f16 scale fields
static std::vector<uint8_t> rand_rows(uint32_t ty, int n, int K) {
  const auto inf = gguf::type_info(ty);
  const size_t rb = (size_t)(K / inf.block) * inf.bytes;
  std::vector<uint8_t> v((size_t)n * rb);
  for (auto& b : v) b = (uint8_t)rng();
  auto put = [&](size_t at, uint16_t h) { memcpy(&v[at], &h, 2); };
  for (size_t b0 = 0; b0 < v.size(); b0 += inf.bytes) {
    switch (ty) {
      case gguf::Q8_0: put(b0, rnd_f16(-0.02f, 0.02f)); break;
      case gguf::Q4_K: case gguf::Q5_K: put(b0, rnd_f16(-0.01f, 0.01f)); put(b0 + 2, rnd_f16(-0.01f, 0.01f)); break;
      case gguf::Q6_K: put(b0 + 208, rnd_f16(-0.01f, 0.01f)); break;
      case gguf::IQ4_XS: put(b0, rnd_f16(-0.002f, 0.002f)); break;
    }
  }
  return v;
}
static std::vector<float> deq(uint32_t ty, const uint8_t* rows, int n, int K) {
  std::vector<float> f((size_t)n * K);
  gguf::dequant(ty, rows, (size_t)n * K, f.data());
  return f;
}
static void put_bf16(BufRef b, const std::vector<float>& f) { for (size_t i = 0; i < f.size(); i++) b.ptr<uint16_t>()[i] = f_bf16(f[i]); }
static std::vector<float> rnd_vec(size_t n, float a) {
  std::uniform_real_distribution<float> u(-a, a);
  std::vector<float> v(n);
  for (auto& x : v) x = bf16_f(f_bf16(u(rng)));
  return v;
}
static uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {  // output bytes, for A/B byte compares
  for (size_t i = 0; i < n; i++) { h ^= ((const uint8_t*)p)[i]; h *= 1099511628211ull; }
  return h;
}
static float r16(float x) { return bf16_f(f_bf16(x)); }
static double ulp16(double v) { return std::ldexp(1.0, std::ilogb(std::fabs(v) + 1e-30) - 7); }  // one bf16 step at |v|
// the two bf16 values around v (truncated and rounded up)
static std::vector<float> nb16(double v) {
  uint32_t u; const float f = (float)v; memcpy(&u, &f, 4);
  const uint32_t lo = u & 0xffff0000u, hi = lo + 0x10000u;
  float a, b; memcpy(&a, &lo, 4); memcpy(&b, &hi, 4);
  return {a, b};
}

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    int fails = 0;
    const uint32_t types[] = {gguf::Q8_0, gguf::Q4_K, gguf::Q5_K, gguf::Q6_K, gguf::IQ4_XS};
    // ---- 1. gg_qmv
    for (uint32_t ty : types)
      for (int K : {512, 2048}) {
        const int N = 24, R = 3;
        auto w = rand_rows(ty, N, K);
        const size_t rb = w.size() / N;
        auto wf = deq(ty, w.data(), N, K);
        auto x = rnd_vec((size_t)R * K, 1.f);
        BufRef W = g.alloc(w.size()), X = g.alloc(x.size() * 2), Y = g.alloc((size_t)R * N * 4);
        memcpy(W.ptr<uint8_t>(), w.data(), w.size());
        put_bf16(X, x);
        struct { int N, K, rb; } a{N, K, (int)rb};
        char nm[32];
        snprintf(nm, sizeof nm, "gg_qmv_%u", ty);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        e.k(nm).buf(0, X).buf(1, W).buf(2, Y).args(3, a);
        e.groups(S3((N + 7) / 8, R), S3(256));
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        double worst = 0;
        for (int r = 0; r < R; r++)
          for (int n = 0; n < N; n++) {
            double ref = 0, mag = 0;
            for (int k = 0; k < K; k++) { const double p = (double)wf[(size_t)n * K + k] * x[(size_t)r * K + k]; ref += p; mag += std::fabs(p); }
            const double err = std::fabs(Y.ptr<float>()[r * N + n] - ref), tol = 2e-5 * mag + 1e-6;
            worst = std::max(worst, err / tol);
          }
        const bool ok = worst <= 1;
        fails += !ok;
        printf("gg_qmv %-6s K %4d: worst err / tol %.3f %s (out %016llx)\n", gguf::type_info(ty).name, K, worst, ok ? "ok" : "FAIL",
               (unsigned long long)fnv(Y.ptr<uint8_t>(), (size_t)R * N * 4));
      }
    // ---- 2. the MoE chain
    const int E = 16, k = 4, I = 512, H = 2048;
    for (uint32_t et : {gguf::Q4_K, gguf::IQ4_XS, gguf::Q5_K, gguf::Q6_K})
      for (int T : {1, 3, 8}) {
        auto gu = rand_rows(et, E * 2 * I, H), dn = rand_rows(et, E * H, I);
        const size_t rbg = gu.size() / (E * 2 * I), rbd = dn.size() / (E * H);
        auto guf = deq(et, gu.data(), E * 2 * I, H), dnf = deq(et, dn.data(), E * H, I);
        // shared expert, affine 8-bit group 64: [2I][H] gate|up, [H][I] down
        auto aff = [&](int Nr, int Kc, BufRef& q, BufRef& s, BufRef& b, std::vector<float>& f) {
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
        };
        BufRef sgq, sgs, sgb, sdq, sds, sdb;
        std::vector<float> sgf, sdf;
        aff(2 * I, H, sgq, sgs, sgb, sgf);
        aff(H, I, sdq, sds, sdb, sdf);
        auto x = rnd_vec((size_t)T * H, 1.f);
        std::vector<float> lg((size_t)T * (E + 1));
        for (auto& v : lg) v = std::uniform_real_distribution<float>(-2, 2)(rng);
        BufRef GU = g.alloc(gu.size()), DN = g.alloc(dn.size()), X = g.alloc(x.size() * 2), RL = g.alloc(lg.size() * 4);
        BufRef RI = g.alloc(T * k * 4), RW = g.alloc(T * k * 4), RS = g.alloc(T * 4), PL = g.alloc((1 + 8 * k * 9) * 4);
        BufRef ACT = g.alloc((size_t)8 * (k + 1) * I * 2), OUT = g.alloc((size_t)T * H * 2);
        memcpy(GU.ptr<uint8_t>(), gu.data(), gu.size());
        memcpy(DN.ptr<uint8_t>(), dn.data(), dn.size());
        put_bf16(X, x);
        memcpy(RL.ptr<float>(), lg.data(), lg.size() * 4);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        struct { int E, k, stride, T, dedup; } pa{E, k, E + 1, T, 1};
        e.k("moe_plan").buf(0, RL).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, PL).args(5, pa);
        e.groups(S3(1), S3(256));
        const int gt = T <= 1 ? 1 : T <= 2 ? 2 : T <= 4 ? 4 : 8;
        struct { int k, I, K, xr, T, rb; } ga{k, I, H, 0, T, (int)rbg};
        char nm[40];
        snprintf(nm, sizeof nm, "moe_gg_gu_%u_8_t%d", et, gt);
        e.k(nm).buf(0, X).buf(1, PL).buf(2, GU).buf(5, sgq).buf(6, sgs).buf(7, sgb).buf(8, ACT).args(9, ga);
        e.groups(S3(I / 8, T * k + T), S3(256));
        struct { int k, I, H, xr, assign, rb; } da{k, I, H, 0, 1, (int)rbd};
        snprintf(nm, sizeof nm, "moe_gg_dn_%u_8", et);
        e.k(nm).buf(0, ACT).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, DN).buf(7, sdq).buf(8, sds).buf(9, sdb).buf(10, OUT).args(11, da);
        e.groups(S3(H / 8, T), S3(256));
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        // the tuned launches (moe_gg_gu2r at one row, moe_gg_dnb) must reproduce moe_gg_gu / moe_gg_dn byte for byte
        {
          BufRef ACT2 = g.alloc((size_t)8 * (k + 1) * I * 2), OUT2 = g.alloc((size_t)T * H * 2);
          for (int v = 0; v < 4; v++) {
            const int rps = v < 2 ? 2 : 4, hb = v % 2 ? 16 : 8;
            memcpy(ACT2.ptr<uint8_t>(), ACT.ptr<uint8_t>(), (size_t)8 * (k + 1) * I * 2);
            id<MTLCommandBuffer> c2 = [g.queue commandBuffer];
            Enc e2(g, c2);
            if (T == 1) {
              snprintf(nm, sizeof nm, "moe_gg_gu2r_%u_8_r%d", et, rps);
              memset(ACT2.ptr<uint8_t>(), 0, (size_t)(k + 1) * I * 2);
              e2.k(nm).buf(0, X).buf(1, PL).buf(2, GU).buf(5, sgq).buf(6, sgs).buf(7, sgb).buf(8, ACT2).args(9, ga);
              e2.groups(S3(I / (8 * rps), k + 1), S3(256));
            }
            snprintf(nm, sizeof nm, "moe_gg_dnb_%u_8_h%d", et, hb);
            e2.k(nm).buf(0, ACT2).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, DN).buf(7, sdq).buf(8, sds).buf(9, sdb).buf(10, OUT2).args(11, da);
            e2.groups(S3(H / hb, T), S3(256));
            e2.end();
            [c2 commit];
            [c2 waitUntilCompleted];
            const bool sa = !memcmp(ACT2.ptr<uint8_t>(), ACT.ptr<uint8_t>(), (size_t)T * (k + 1) * I * 2);
            const bool so = !memcmp(OUT2.ptr<uint8_t>(), OUT.ptr<uint8_t>(), (size_t)T * H * 2);
            if (!sa || !so) { printf("  FAIL tuned %s T %d rps %d hb %d: act %s, out %s\n", gguf::type_info(et).name, T, rps, hb, sa ? "same" : "DIFFERS", so ? "same" : "DIFFERS"); fails++; }
          }
        }
        // reference, on the GPU's routing
        double wgu = 0, wdn = 0;
        int nbad = 0;
        for (int t = 0; t < T; t++) {
          for (int j = 0; j <= k; j++) {
            const int ex = j < k ? RI.ptr<int>()[t * k + j] : -1;
            if (j < k && (ex < 0 || ex >= E)) { printf("bad routing\n"); return 1; }
            for (int n = 0; n < I; n++) {
              double a = 0, b = 0;
              const float* wg = j < k ? &guf[((size_t)ex * 2 * I + n) * H] : &sgf[(size_t)n * H];
              const float* wu = j < k ? &guf[((size_t)ex * 2 * I + n + I) * H] : &sgf[(size_t)(n + I) * H];
              for (int c = 0; c < H; c++) { a += (double)wg[c] * x[(size_t)t * H + c]; b += (double)wu[c] * x[(size_t)t * H + c]; }
              // the GPU's fp32 sum may sit on the other side of a bf16 rounding boundary than fp64's: accept either
              // bf16 neighbour of gate and of up (silu at a large |gate| turns one bf16 step into several percent)
              const float got = bf16_f(ACT.ptr<uint16_t>()[((size_t)t * (k + 1) + j) * I + n]);
              double err = 1e30, ref = 0, gg = 0, uu = 0;
              for (float gc : nb16(a))
                for (float uc : nb16(b)) {
                  const float rf = r16(r16(gc / (1.f + std::exp(-gc))) * uc);
                  const double e2 = std::fabs(got - rf) / (std::fabs(rf) * 0.02 + 1e-3);
                  if (e2 < err) err = e2, ref = rf, gg = gc, uu = uc;
                }
              wgu = std::max(wgu, err);
              if (err > 1) printf("  gu t%d j%d n%d: got %g ref %g (gate %g up %g; fp64 %g %g)\n", t, j, n, got, ref, gg, uu, a, b);
              nbad += err > 1;
            }
          }
          for (int h = 0; h < H; h++) {
            double acc = 0, mag = 0, slack = 0;
            for (int j = 0; j <= k; j++) {
              const float* w = j < k ? &dnf[((size_t)RI.ptr<int>()[t * k + j] * H + h) * I] : &sdf[(size_t)h * I];
              double d = 0;
              for (int c = 0; c < I; c++) d += (double)w[c] * bf16_f(ACT.ptr<uint16_t>()[((size_t)t * (k + 1) + j) * I + c]);
              const double wt = j < k ? RW.ptr<float>()[t * k + j] : RS.ptr<float>()[t];
              acc += wt * r16((float)d);
              mag += std::fabs(wt * d);
              slack += std::fabs(wt) * ulp16(d);  // each slot's sum is rounded to bf16 on either side of a boundary
            }
            const float got = bf16_f(OUT.ptr<uint16_t>()[(size_t)t * H + h]);
            const double err = std::fabs(got - acc) / (slack + ulp16(acc) + 1e-5 * mag + 1e-4);
            wdn = std::max(wdn, err);
            if (err > 1) printf("  dn t%d h%d: got %g ref %g (mag %g)\n", t, h, got, acc, mag);
            nbad += err > 1;
          }
        }
        fails += nbad > 0;
        printf("moe chain %-6s T %d: gate/up worst %.3f, down worst %.3f (of tolerance) %s (out %016llx)\n", gguf::type_info(et).name, T,
               wgu, wdn, nbad ? "FAIL" : "ok",
               (unsigned long long)fnv(OUT.ptr<uint8_t>(), (size_t)T * H * 2, fnv(ACT.ptr<uint8_t>(), (size_t)T * (k + 1) * I * 2)));
      }
    // ---- 3. gg_gqmm: the gathered GEMM over expert-sorted rows (prefill), random expert counts (some empty, partial tiles)
    for (int nax = 0; nax < (g.nax ? 6 : 1); nax++)  // 4. gg_gqmm_nax (matmul2d; nax 1 / 2: 32 / 64-row tiles, 3 / 4: the
                                                       // same 128 outputs wide on 8 simdgroups, 5: 16-row tiles), NAX GPUs
    for (uint32_t ty : types)
      for (int K : {512, 2048}) {
        const int E = 12, N = 128;
        std::vector<int> cnt(E), offs(E);
        int R = 0;
        for (int x = 0; x < E; x++) { cnt[x] = x % 5 == 3 ? 0 : (int)(rng() % 77); offs[x] = R; R += cnt[x]; }
        auto w = rand_rows(ty, E * N, K);
        const size_t rb = w.size() / (E * N);
        auto wf = deq(ty, w.data(), E * N, K);
        auto a = rnd_vec((size_t)R * K, 1.f);
        BufRef W = g.alloc(w.size()), A = g.alloc(a.size() * 2), O = g.alloc(E * 4), C = g.alloc((size_t)R * N * 2);
        memcpy(W.ptr<uint8_t>(), w.data(), w.size());
        put_bf16(A, a);
        memcpy(O.ptr<int>(), offs.data(), E * 4);
        memset(C.ptr<uint8_t>(), 0xff, (size_t)R * N * 2);  // NaN: an unwritten output fails
        struct { int R, N, K, E, rb; } ga{R, N, K, E, (int)rb};
        char nm[40];
        static const bool reg = knob::on(KN::GGUF_NAX_REG);  // q4opt: the _r variants (same bits: compare the out hashes)
        if (nax == 5) snprintf(nm, sizeof nm, "gg_gqmm_nax_%u_m16%s", ty, reg ? "_r" : "");
        else if (nax) snprintf(nm, sizeof nm, "gg_gqmm_nax_%u_m%d%s%s", ty, nax % 2 ? 32 : 64, nax >= 3 ? "_n128" : "", reg ? "_r" : "");
        else snprintf(nm, sizeof nm, "gg_gqmm_%u", ty);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        const int tm = nax == 5 ? 16 : nax && nax % 2 == 0 ? 64 : 32, tn = nax == 5 ? 64 : nax >= 3 ? 128 : nax ? 64 : 32;
        BufRef TL = g.alloc((size_t)(R / 16 + E + 2) * 16);  // gg_tiles' list, as Qwen35::gqmm builds it
        struct { int R, E, TM; } ta{R, E, tm};
        e.k("gg_tiles").buf(0, O).buf(1, TL).args(2, ta);
        e.threads(S3(1), S3(1));
        e.k(nm).buf(0, A).buf(1, W).buf(4, TL).buf(5, C).args(6, ga);
        e.groups(S3(N / tn, (R + tm - 1) / tm + std::min(E, R)), S3(nax == 3 || nax == 4 ? 256 : 128));
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        double worst = 0;
        int x = 0;
        for (int q = 0; q < R; q++) {
          while (q >= offs[x] + cnt[x]) x++;
          for (int n = 0; n < N; n++) {
            double ref = 0, mag = 0;
            for (int k = 0; k < K; k++) { const double pr = (double)wf[((size_t)x * N + n) * K + k] * a[(size_t)q * K + k]; ref += pr; mag += std::fabs(pr); }
            const float got = bf16_f(C.ptr<uint16_t>()[(size_t)q * N + n]);
            const double err = std::isfinite(got) ? std::fabs(got - ref) / (ulp16(ref) + 2e-5 * mag + 1e-6) : 1e30;
            worst = std::max(worst, err);
          }
        }
        const bool ok = worst <= 1;
        fails += !ok;
        printf("%s %-6s K %4d: %d rows over %d experts, worst err / tol %.3f %s (out %016llx)\n", nax == 5 ? "gg_gqmm_nax16" : nax == 4 ? "gg_gqmm_nax64w" : nax == 3 ? "gg_gqmm_nax32w" : nax == 2 ? "gg_gqmm_nax64" : nax ? "gg_gqmm_nax32" : "gg_gqmm", gguf::type_info(ty).name, K, R, E,
               worst, ok ? "ok" : "FAIL", (unsigned long long)fnv(C.ptr<uint8_t>(), (size_t)R * N * 2));
      }
    // ---- 5. the mid-size chain (GGUF_NATIVE_UROWS): xmoe_planu -> moe_gg_gu2u -> moe_gg_dn2u -> xmoe_combu
    for (uint32_t et : {gguf::Q4_K, gguf::IQ4_XS, gguf::Q5_K, gguf::Q6_K})
      for (int T : {12, 33}) {
        const int E = 16, k = 4, I = 512, H = 2048, NM = T * k;
        auto gu = rand_rows(et, E * 2 * I, H), dn = rand_rows(et, E * H, I);
        const size_t rbg = gu.size() / (E * 2 * I), rbd = dn.size() / (E * H);
        auto guf = deq(et, gu.data(), E * 2 * I, H), dnf = deq(et, dn.data(), E * H, I);
        auto aff = [&](int Nr, int Kc, BufRef& q, BufRef& sc_, BufRef& b, std::vector<float>& f) {
          q = g.alloc((size_t)Nr * Kc), sc_ = g.alloc((size_t)Nr * (Kc / 64) * 2), b = g.alloc((size_t)Nr * (Kc / 64) * 2);
          f.resize((size_t)Nr * Kc);
          for (int n = 0; n < Nr; n++)
            for (int j = 0; j < Kc / 64; j++) {
              const float sv = r16(0.0005f + 0.0001f * (rng() % 10)), bv = r16(-0.06f);
              sc_.ptr<uint16_t>()[n * (Kc / 64) + j] = f_bf16(sv);
              b.ptr<uint16_t>()[n * (Kc / 64) + j] = f_bf16(bv);
              for (int c = 0; c < 64; c++) {
                const uint8_t v = (uint8_t)rng();
                q.ptr<uint8_t>()[(size_t)n * Kc + j * 64 + c] = v;
                f[(size_t)n * Kc + j * 64 + c] = sv * v + bv;
              }
            }
        };
        BufRef sgq, sgs, sgb, sdq, sds, sdb;
        std::vector<float> sgf, sdf;
        aff(2 * I, H, sgq, sgs, sgb, sgf);
        aff(H, I, sdq, sds, sdb, sdf);
        auto x = rnd_vec((size_t)T * H, 1.f);
        std::vector<float> lg((size_t)T * (E + 1));
        for (auto& v : lg) v = std::uniform_real_distribution<float>(-2, 2)(rng);
        BufRef GU = g.alloc(gu.size()), DN = g.alloc(dn.size()), X = g.alloc(x.size() * 2), RL = g.alloc(lg.size() * 4);
        BufRef RI = g.alloc(NM * 4), RW = g.alloc(NM * 4), RS = g.alloc(T * 4), PL = g.alloc((2 + 3 * NM) * 4);
        BufRef ACT = g.alloc((size_t)T * (k + 1) * I * 2), DO = g.alloc((size_t)T * (k + 1) * H * 2), OUT = g.alloc((size_t)T * H * 2);
        memcpy(GU.ptr<uint8_t>(), gu.data(), gu.size());
        memcpy(DN.ptr<uint8_t>(), dn.data(), dn.size());
        put_bf16(X, x);
        memcpy(RL.ptr<float>(), lg.data(), lg.size() * 4);
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        struct { int E, k, stride, T, NM; } pu{E, k, E + 1, T, NM};
        e.k("xmoe_planu").buf(0, RL).buf(1, RI).buf(2, RW).buf(3, RS).buf(4, PL).args(5, pu);
        e.groups(S3(1), S3(1024));
        char nm[40];
        struct { int k, I, K, xr, T, NM, rb; } ga{k, I, H, 0, T, NM, (int)rbg};
        snprintf(nm, sizeof nm, "moe_gg_gu2u_%u_8", et);
        e.k(nm).buf(0, X).buf(1, PL).buf(2, GU).buf(5, sgq).buf(6, sgs).buf(7, sgb).buf(8, ACT).args(9, ga);
        e.groups(S3(I / 8, NM + 1), S3(256));
        struct { int k, I, H, xr, T, NM, rb; } da{k, I, H, 0, T, NM, (int)rbd};
        snprintf(nm, sizeof nm, "moe_gg_dn2u_%u_8_h8", et);
        e.k(nm).buf(0, ACT).buf(1, PL).buf(2, DN).buf(5, sdq).buf(6, sds).buf(7, sdb).buf(8, DO).args(9, da);
        e.groups(S3(H / 8, NM + 1), S3(256));
        struct { int k, H, assign; } ca{k, H, 1};
        e.k("xmoe_combu").buf(0, DO).buf(1, RW).buf(2, RS).buf(3, OUT).args(4, ca);
        e.threads(S3(H, T), S3(256));
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        double wgu = 0, wdn = 0;
        int nbad = 0;
        for (int t = 0; t < T; t++) {
          for (int j = 0; j <= k; j++) {
            const int ex = j < k ? RI.ptr<int>()[t * k + j] : -1;
            if (j < k && (ex < 0 || ex >= E)) { printf("bad routing\n"); return 1; }
            for (int n = 0; n < I; n++) {
              double a = 0, b = 0;
              const float* wg = j < k ? &guf[((size_t)ex * 2 * I + n) * H] : &sgf[(size_t)n * H];
              const float* wu = j < k ? &guf[((size_t)ex * 2 * I + n + I) * H] : &sgf[(size_t)(n + I) * H];
              for (int c = 0; c < H; c++) { a += (double)wg[c] * x[(size_t)t * H + c]; b += (double)wu[c] * x[(size_t)t * H + c]; }
              const float got = bf16_f(ACT.ptr<uint16_t>()[((size_t)t * (k + 1) + j) * I + n]);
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
              const float* w = j < k ? &dnf[((size_t)RI.ptr<int>()[t * k + j] * H + h) * I] : &sdf[(size_t)h * I];
              double d = 0;
              for (int c = 0; c < I; c++) d += (double)w[c] * bf16_f(ACT.ptr<uint16_t>()[((size_t)t * (k + 1) + j) * I + c]);
              const double wt = j < k ? RW.ptr<float>()[t * k + j] : RS.ptr<float>()[t];
              acc += wt * r16((float)d);
              mag += std::fabs(wt * d);
              slack += std::fabs(wt) * ulp16(d);
            }
            const float got = bf16_f(OUT.ptr<uint16_t>()[(size_t)t * H + h]);
            const double err = std::fabs(got - acc) / (slack + ulp16(acc) + 1e-5 * mag + 1e-4);
            wdn = std::max(wdn, err);
            nbad += err > 1;
          }
        }
        fails += nbad > 0;
        printf("mid-size chain %-6s T %2d: gate/up worst %.3f, down worst %.3f (of tolerance) %s (out %016llx)\n", gguf::type_info(et).name,
               T, wgu, wdn, nbad ? "FAIL" : "ok", (unsigned long long)fnv(OUT.ptr<uint8_t>(), (size_t)T * H * 2));
      }
    printf(fails ? "gguf_gg_test: FAILED (%d)\n" : "gguf_gg_test: ok\n", fails);
    return fails ? 1 : 0;
  }
}
