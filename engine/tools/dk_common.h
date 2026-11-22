// Shared pieces of the decode-kernel prototype harnesses (tools/moe_m1_bench.mm, tools/kda_bench.mm): bf16 helpers, a
// deterministic RNG, synthetic MLX-affine weights, comparison statistics and in-stream cold timing (as
// tools/lmqa_bench.mm on branch lmqa: N x (256 MiB stream, call) minus N x (stream), median of 5).
#pragma once
#include "../src/backend/metal/gpu.h"
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

typedef uint16_t bf16;
static inline float bf2f(bf16 b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static inline bf16 f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (bf16)(u >> 16); }
static inline double bfr(double v) { return bf2f(f2bf((float)v)); }  // round to bf16 (via fp32, as the GPU stores)
// bf16 values as ordered integers: |ord(a) - ord(b)| is the distance in bf16 ulps.
static inline int bford(bf16 b) { return (b & 0x8000) ? -(int)(b & 0x7fff) : (int)b; }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  float u() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }
  float g() { return (u() + u() + u() + u() - 2.f) * 1.7320508f; }
  int i(int n) { return (int)(next() % (uint64_t)n); }
};

static Gpu* G;
static id<MTLBuffer> mk(size_t n) {
  id<MTLBuffer> b = [G->dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared];
  if (!b) { fprintf(stderr, "alloc %zu failed\n", n); exit(1); }
  return b;
}
template <class T> static id<MTLBuffer> up(const std::vector<T>& v) {
  id<MTLBuffer> b = mk(v.size() * sizeof(T));
  if (!v.empty()) memcpy(b.contents, v.data(), v.size() * sizeof(T));
  return b;
}
template <class T> static T* P(id<MTLBuffer> b) { return (T*)b.contents; }

// Random bytes, in parallel (one generator per 1 MiB piece, seeded from seed: deterministic).
static void fill_bytes(void* p, size_t n, uint64_t seed) {
  const size_t piece = 1 << 20, np = (n + piece - 1) / piece;
  char* c = (char*)p;
  dispatch_apply(np, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
    Rng h(seed * 1000003 + k);
    const size_t a = k * piece, b = std::min(n, a + piece);
    size_t i = a;
    for (; i + 8 <= b; i += 8) { uint64_t v = h.next(); memcpy(c + i, &v, 8); }
    for (; i < b; i++) c[i] = (char)h.next();
  });
}

// An MLX-affine (group 64) weight matrix stack: rows x K, bits 4 or 8. Scales ~ sc * U(0.75, 1.25); biases center the
// codes (w = s * q + b has mean ~0).
struct QWt {
  id<MTLBuffer> w, s, b;
  size_t rows = 0;
  int K = 0, bits = 4;
  size_t rby() const { return (size_t)K * bits / 8; }
  size_t kg() const { return (size_t)K / 64; }
  size_t bytes() const { return rows * (rby() + kg() * 4); }
  // byte offset of row n in w, and in s/b (bf16 elements * 2)
  BufRef W(size_t n = 0) const { return BufRef(w, n * rby()); }
  BufRef S(size_t n = 0) const { return BufRef(s, n * kg() * 2); }
  BufRef Z(size_t n = 0) const { return BufRef(b, n * kg() * 2); }
  int q(size_t n, int k) const {
    const uint8_t* p = (const uint8_t*)w.contents + n * rby();
    return bits == 4 ? (p[k / 2] >> (4 * (k & 1))) & 15 : p[k];
  }
  double sc(size_t n, int k) const { return bf2f(((const bf16*)s.contents)[n * kg() + k / 64]); }
  double bi(size_t n, int k) const { return bf2f(((const bf16*)b.contents)[n * kg() + k / 64]); }
  double at(size_t n, int k) const { return sc(n, k) * q(n, k) + bi(n, k); }
  // sum_k W[n][k] x[k] in fp64
  double dot(size_t n, const double* x) const {
    const uint8_t* p = (const uint8_t*)w.contents + n * rby();
    const bf16* sp = (const bf16*)s.contents + n * kg();
    const bf16* bp = (const bf16*)b.contents + n * kg();
    double acc = 0;
    for (int g = 0; g < K / 64; g++) {
      const double s_ = bf2f(sp[g]), b_ = bf2f(bp[g]);
      double dq = 0, sx = 0;
      for (int k = g * 64; k < g * 64 + 64; k++) {
        const int qv = bits == 4 ? (p[k / 2] >> (4 * (k & 1))) & 15 : p[k];
        dq += qv * x[k];
        sx += x[k];
      }
      acc += s_ * dq + b_ * sx;
    }
    return acc;
  }
};
static QWt make_qw(size_t rows, int K, int bits, uint64_t seed, float sc) {
  QWt q;
  q.rows = rows, q.K = K, q.bits = bits;
  q.w = mk(rows * q.rby());
  q.s = mk(rows * q.kg() * 2);
  q.b = mk(rows * q.kg() * 2);
  fill_bytes(q.w.contents, rows * q.rby(), seed);
  const size_t ng = rows * q.kg(), piece = 1 << 16, np = (ng + piece - 1) / piece;
  bf16* sp = (bf16*)q.s.contents;
  bf16* bp = (bf16*)q.b.contents;
  const float mid = bits == 4 ? 7.5f : 127.5f;
  dispatch_apply(np, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t k) {
    Rng h(seed * 7919 + k);
    for (size_t i = k * piece; i < std::min(ng, (k + 1) * piece); i++) {
      const float s = sc * (0.75f + 0.5f * h.u());
      sp[i] = f2bf(s);
      bp[i] = f2bf(-s * mid * (1.f + 0.05f * h.g()));
    }
  });
  return q;
}
// The same weights XOR-flipped (W4A8: q ^ 8, W8A8: q ^ 0x80), as flip_weights does at load.
static QWt flipped(const QWt& a) {
  QWt f = a;
  f.w = mk(a.rows * a.rby());
  const uint8_t m = a.bits == 4 ? 0x88 : 0x80;
  const uint8_t* s = (const uint8_t*)a.w.contents;
  uint8_t* d = (uint8_t*)f.w.contents;
  for (size_t i = 0; i < a.rows * a.rby(); i++) d[i] = s[i] ^ m;
  return f;
}
static std::vector<bf16> rand_bf16(size_t n, uint64_t seed, float scale = 1.f, float mean = 0.f) {
  std::vector<bf16> v(n);
  Rng g(seed);
  for (auto& x : v) x = f2bf(mean + scale * g.g());
  return v;
}

// ---- comparison statistics
struct Err {
  double max_abs = 0, max_rel = 0;  // vs the pure fp64 reference: largest |x - ref|, largest norm-wise ||x - ref|| / ||ref|| per row
  int max_ulp = 0;                  // vs the fp64 reference with the model's bf16 rounding points
  long ndiff = 0, n = 0;            // elements that differ from that reference, of n
  void add_row(const bf16* x, const double* pure, const double* rnd, int len) {
    double num = 0, den = 0;
    for (int i = 0; i < len; i++) {
      const double v = bf2f(x[i]), d = v - pure[i];
      max_abs = std::max(max_abs, std::fabs(d));
      num += d * d;
      den += pure[i] * pure[i];
      const int u = std::abs(bford(x[i]) - bford(f2bf((float)rnd[i])));
      max_ulp = std::max(max_ulp, u);
      ndiff += u != 0;
      n++;
    }
    if (den > 0) max_rel = std::max(max_rel, std::sqrt(num / den));
  }
  std::string ulps() const {
    char s[64];
    snprintf(s, sizeof s, "%d (%.2g%%)", max_ulp, n ? 100.0 * ndiff / n : 0.0);
    return s;
  }
};
static bool same_bytes(id<MTLBuffer> a, id<MTLBuffer> b, size_t n) { return memcmp(a.contents, b.contents, n) == 0; }
static id<MTLBuffer> snapshot(id<MTLBuffer> a, size_t n) { id<MTLBuffer> b = mk(n); memcpy(b.contents, a.contents, n); return b; }

// ---- timing
using EncFn = std::function<void(Enc&)>;
static id<MTLBuffer> thr_x, thr_y;
static const size_t THR = 256ull << 20;
static int g_iters = 30;
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
static void thrash(Enc& e) {
  e.k("m1_thrash").buf(0, BufRef(thr_x)).buf(1, BufRef(thr_y));
  e.threads(S3(THR / 16), S3(256));
}
static double cb_time(const EncFn& f, int iters, bool with_call) {
  id<MTLCommandBuffer> cb = [G->queue commandBuffer];
  Enc e(*G, cb);
  for (int i = 0; i < iters; i++) {
    thrash(e);
    if (with_call) f(e);
  }
  e.end();
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
  return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
}
// cold GPU us per call (the call starts after a 256 MiB stream: system-level cache cold, as in a real step)
static double time_cold(const EncFn& f) {
  std::vector<double> t;
  for (int rep = 0; rep < 5; rep++) {
    const double a = cb_time(f, g_iters, false), b = cb_time(f, g_iters, true);
    t.push_back((b - a) / g_iters);
  }
  return median(t);
}
static void run(const EncFn& f) {
  id<MTLCommandBuffer> cb = [G->queue commandBuffer];
  Enc e(*G, cb);
  f(e);
  e.end();
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
}
static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  for (const char* p = s; *p;) { v.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p) p++; }
  return v;
}
static std::vector<std::string> parse_names(const char* s) {
  std::vector<std::string> v;
  std::string cur;
  for (const char* p = s;; p++) {
    if (!*p || *p == ',') { if (!cur.empty()) v.push_back(cur); cur.clear(); if (!*p) break; }
    else cur += *p;
  }
  return v;
}
