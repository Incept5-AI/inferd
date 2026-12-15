// ds_affine_test (ds-256): DeepSeek affine routed-expert kernels (kernels/moe/ds_affine*.metal through src/mxq.h and
// dsv41_model.h's mx_gather_qmv) against a CPU reference, on synthetic weights (no model). For bits 2 / 3 / 4 / 8 and
// group 64 / 128, at DeepSeek-V4.1's projection shapes (K 5120 -> qmv_fast, K 2304 -> qmv), checks:
//   gather_qmv: B (row, expert) pairs, decode;  gqmm: R rows sorted by expert, prefill (NAX, or the simdgroup kernel).
// Weights: MLX affine layout (codes as a little-endian bit stream per row, 3-bit = 8 codes in 3 bytes), bf16 scales and
// biases; reference = sum over k of bf16(x) * (scale * q + bias) in double. Pass: max |gpu - ref| <= 2e-2 * max |ref|
// (bf16 output) for every case. Exit 1 on any failure.
#include <cmath>
#include <cstdio>
#include <vector>
#include "../src/dsv41_model.h"

static uint32_t rs = 12345;
static float urand() { rs = rs * 1664525u + 1013904223u; return (rs >> 8) / 16777216.0f; }

struct Case { int N, K, bits, gs; };

static bool run(Gpu& g, const Case& c, int E, int B, int R) {
  const int N = c.N, K = c.K, bits = c.bits, gs = c.gs, G = K / gs;
  const size_t wrow = (size_t)K * bits / 8;  // bytes per row
  std::vector<uint8_t> wq((size_t)E * N * wrow, 0);
  std::vector<uint16_t> sc((size_t)E * N * G), bi((size_t)E * N * G);
  std::vector<float> wd((size_t)E * N * K);  // dequantised (bf16 scale / bias)
  for (size_t r = 0; r < (size_t)E * N; r++) {
    uint8_t* row = wq.data() + r * wrow;
    for (int gi = 0; gi < G; gi++) {
      const float s = (0.5f + urand()) * 0.02f, b = (urand() - 0.5f) * 0.05f;
      sc[r * G + gi] = f_to_bf16(s); bi[r * G + gi] = f_to_bf16(b);
    }
    for (int k = 0; k < K; k++) {
      const uint32_t q = (uint32_t)(urand() * (1 << bits)) & ((1u << bits) - 1);
      const size_t bit = (size_t)k * bits;
      for (int t = 0; t < bits; t++)
        if (q >> t & 1) row[(bit + t) / 8] |= (uint8_t)(1u << ((bit + t) % 8));
      wd[r * K + k] = bf16_to_f(sc[r * G + k / gs]) * (float)q + bf16_to_f(bi[r * G + k / gs]);
    }
  }
  MxExperts W;
  W.affine = true; W.E = E; W.N = N; W.K = K; W.bits = bits; W.gs = gs;
  W.w = g.alloc(wq.size()); memcpy(W.w.ptr<char>(), wq.data(), wq.size());
  W.s = g.alloc(sc.size() * 2); memcpy(W.s.ptr<char>(), sc.data(), sc.size() * 2);
  W.b = g.alloc(bi.size() * 2); memcpy(W.b.ptr<char>(), bi.data(), bi.size() * 2);
  const int X = std::max(B, R);
  BufRef x = g.alloc((size_t)X * K * 2);
  for (size_t i = 0; i < (size_t)X * K; i++) x.ptr<uint16_t>()[i] = f_to_bf16((urand() - 0.5f) * 2.f);
  auto ref = [&](int row, int e, int n) {
    double a = 0;
    for (int k = 0; k < K; k++) a += (double)bf16_to_f(x.ptr<uint16_t>()[(size_t)row * K + k]) * wd[((size_t)e * N + n) * K + k];
    return a;
  };
  auto check = [&](const char* what, const BufRef& y, int rows, auto rowof, auto expof) {
    double mx = 0, md = 0;
    for (int p = 0; p < rows; p++)
      for (int n = 0; n < N; n++) {
        const double r = ref(rowof(p), expof(p), n), v = bf16_to_f(y.ptr<uint16_t>()[(size_t)p * N + n]);
        mx = std::max(mx, std::fabs(r)); md = std::max(md, std::fabs(v - r));
      }
    const bool ok = md <= 2e-2 * mx && std::isfinite(md);
    printf("%-10s N %5d K %5d bits %d gs %3d rows %4d: max |ref| %.3f, max err %.4g (%.2e rel) %s\n", what, N, K, bits, gs,
           rows, mx, md, md / mx, ok ? "ok" : "FAIL");
    return ok;
  };
  bool ok = true;
  {  // decode: B pairs, row p / 2, expert pseudo-random
    BufRef lhs = g.alloc((size_t)B * 4), rhs = g.alloc((size_t)B * 4), y = g.alloc((size_t)B * N * 2), dummy = g.alloc(64);
    for (int p = 0; p < B; p++) { lhs.ptr<uint32_t>()[p] = p / 2; rhs.ptr<uint32_t>()[p] = (uint32_t)(urand() * E) % E; }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    { Enc e(g, cb); mx_gather_qmv(g, e, x, K, W, lhs, rhs, y, B, dummy); e.end(); }
    [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); return false; }
    ok &= check("gather_qmv", y, B, [&](int p) { return (int)lhs.ptr<uint32_t>()[p]; }, [&](int p) { return (int)rhs.ptr<uint32_t>()[p]; });
  }
  {  // prefill: R rows sorted by expert (moe_sort's offsets)
    std::vector<int> idx(R);
    for (int i = 0; i < R; i++) idx[i] = (int)(urand() * E) % E;
    std::sort(idx.begin(), idx.end());
    BufRef offs = g.alloc((size_t)(E + 1) * 4), y = g.alloc((size_t)R * N * 2);
    for (int e = 0, row = 0; e < E; e++) { offs.ptr<int>()[e] = row; while (row < R && idx[row] == e) row++; }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    { Enc e(g, cb); mx_gqmm(g, e, x, W, offs, y, R); e.end(); }
    [cb commit]; [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); return false; }
    ok &= check(g.nax ? "gqmm_nax" : "gqmm_sg", y, R, [&](int p) { return p; }, [&](int p) { return idx[p]; });
  }
  return ok;
}

// DS_ENGRAM_FP8: ds_engram_dequant_fp8 vs the E4M3 x 2^(e - 127) definition (dsq_ref.py's LUT), every code x 9
// exponents, exact (bf16 holds the product). NaN codes must stay NaN.
static bool fp8_rows(Gpu& g) {
  const int D = 256, rows = 9;
  BufRef w = g.alloc((size_t)rows * D), s = g.alloc((size_t)rows * D / 32), emb = g.alloc((size_t)rows * D * 2);
  const int ex[rows] = {127, 120, 134, 100, 140, 127 - 9, 127 + 9, 110, 128};
  for (int r = 0; r < rows; r++) {
    for (int d = 0; d < D; d++) w.ptr<uint8_t>()[r * D + d] = (uint8_t)d;
    for (int j = 0; j < D / 32; j++) s.ptr<uint8_t>()[r * D / 32 + j] = (uint8_t)ex[r];
  }
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  {
    Enc e(g, cb);
    struct { int rows, D; } da{rows, D};
    e.k("ds_engram_dequant_fp8").buf(0, w).buf(1, s).buf(3, emb).args(4, da);
    e.threads(MTLSizeMake(D, rows, 1), MTLSizeMake(256, 1, 1));
    e.end();
  }
  [cb commit]; [cb waitUntilCompleted];
  int bad = 0;
  for (int r = 0; r < rows; r++)
    for (int b = 0; b < 256; b++) {
      const int sg = b >> 7 & 1, e = b >> 3 & 15, m = b & 7;
      double x = (e == 15 && m == 7) ? NAN : e == 0 ? m / 8.0 * std::ldexp(1.0, -6) : (1 + m / 8.0) * std::ldexp(1.0, e - 7);
      if (sg) x = -x;
      x *= std::ldexp(1.0, ex[r] - 127);
      const float v = bf16_to_f(emb.ptr<uint16_t>()[r * D + b]);
      if (std::isnan(x) ? !std::isnan(v) : (double)v != x) bad++;
    }
  printf("fp8 Engram rows: %d / %d codes x exponents differ %s\n", bad, rows * 256, bad ? "FAIL" : "ok");
  return bad == 0;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    bool ok = true;
    for (int bits : {2, 3, 4, 8})
      for (int gs : {64, 128})
        for (Case c : {Case{256, 5120, bits, gs}, Case{320, 2304, bits, gs}}) ok &= run(g, c, 8, 12, 96);
    for (int bits : {2, 3}) ok &= run(g, Case{256, 5120, bits, 128}, 8, 12, 1024);  // >= 16 rows an expert: bm 64
    ok &= fp8_rows(g);
    printf("ds_affine_test: %s\n", ok ? "ok" : "FAILED");
    return ok ? 0 : 1;
  }
}
