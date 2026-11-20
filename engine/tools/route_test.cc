// Host-only test of the GEMM routing as data (refactor P12, src/ops/route.h).
//
//   route_test                 the route table vs the pre-P12 chain (LinearOps::gemm at 8ecd0f7, transcribed below)
//                              for M = 1..2048 over a grid of weight shapes (the 27B's and Flash-Next's among them),
//                              devices (NAX / no NAX, 12-80 cores), presets and int8-path settings; and the MX table
//                              vs mx_gemm's pre-P12 rule
//   route_test --check LOG     the INFERD_DEBUG route dump in LOG (written by a real run: inferd, decode_test) vs the
//                              pre-P12 chain under the policy values the dump states
//
// Build: clang++ -std=c++20 -O2 -Isrc tools/route_test.cc -o build/route_test
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <vector>
#include "ops/route.h"

using route::Kern;
using route::RoutePolicy;
using route::Shape;

// The pre-P12 chain, from LinearOps::gemm / *_route at 8ecd0f7 (src/ops/linear.h), condition for condition. The
// deleted routes are kept with their only values under every default and preset: QMVT_MAX = 0, QMST = 0, LANE = 0.
struct Old {
  bool nax;
  int max_tokens, qmv_max, w4a8_max, pf8_on, pf8_min, pf8_maxk, qa8_on, qa8_min, qa8_kmax, wide_min, wide_max, narrow_n;
  bool no_qa8;
  int qmvt_max = 0, qmst_on = 0, lane_on = 0;
  bool pf8_route(const Shape& W, int M, bool a8) const {
    return pf8_on > 0 && W.r8 && M >= pf8_min && M <= max_tokens && !a8 && W.K <= pf8_maxk && W.K % 512 == 0 && nax;
  }
  bool qa8_route(const Shape& W, int M, bool a8) const {
    return qa8_on > 0 && nax && !no_qa8 && W.bits == 4 && !W.ldk && W.K % 256 == 0 && W.N % 32 == 0 && M >= qa8_min &&
           M <= max_tokens && !a8 && W.K <= qa8_kmax;
  }
  bool wide_route(const Shape& W, int M) const {
    return !nax && M >= wide_min && M <= wide_max && !W.ldk && (W.bits == 4 || W.bits == 8) && W.K % 64 == 0;
  }
  bool lane_route(const Shape&, int) const { return lane_on; }  // lane_on && lp && ...: lane_on is 0
  bool qmst_route(const Shape&, int) const { return qmst_on; }  // qmst_on && rp && ...: qmst_on is 0
  bool w4a8_route(const Shape& W, int M) const {
    return W.flipped && M > qmv_max && M < w4a8_max && !qmst_route(W, M) && !lane_route(W, M) && !wide_route(W, M);
  }
  Kern pick(const Shape& W, int M, bool a8) const {
    if (W.ldk && (M <= qmv_max || W.bits == 16 || a8)) return Kern::AbortKSlice;
    if (W.ldk) return nax ? Kern::MlxQmm : Kern::MlxQmmSg;  // mlx_qmm: the sg path without NAX
    if (pf8_route(W, M, a8)) return Kern::PF8;
    if (qa8_route(W, M, a8)) return Kern::QA8;
    if (wide_route(W, M) && !a8) return Kern::QmvWide;
    if (w4a8_route(W, M)) return Kern::W4A8;
    if (a8) return Kern::AbortA8;
    if (W.bits == 16) {
      if (M <= 2 && W.K % 512 == 0) return Kern::Gemv16;
      if (M <= 64) return Kern::Bf16SplitK;
      return Kern::MlxGemm16;
    }
    const bool narrow = W.N <= narrow_n && W.K >= 4096 && (W.bits == 4 || W.bits == 8);
    if (M <= qmv_max && W.K % 64 == 0 && !narrow) return Kern::Qmv;
    if (W.bits == 4 && M <= qmvt_max && W.K % 512 == 0) return Kern::kCount;  // qmvt4: unreachable (qmvt_max 0)
    int bm = M <= 32 ? 32 : 64;
    int tiles = (W.N + 63) / 64 * ((M + bm - 1) / bm);
    if (tiles < 640 && nax) {
      int S = 1;
      for (int c : {16, 8, 4, 2})
        if ((W.K / 64) % c == 0 && tiles * c <= 2560 && c * M <= 1024) { S = c; break; }
      if (S > 1) return Kern::QmmSplitK;
    }
    return nax ? Kern::MlxQmm : Kern::MlxQmmSg;
  }
};
static Old old_of(const RoutePolicy& p, int narrow_n) {
  return Old{p.nax, p.max_tokens, p.qmv_max, p.w4a8_max, p.pf8_on, p.pf8_min, p.pf8_maxk, p.qa8_on, p.qa8_min,
             p.qa8_kmax, p.wide_min, p.wide_max, narrow_n, p.no_qa8};
}
// mx_gemm before P12 (src/mxq.h): qmv for M <= qmv_rows, fast when N % 8 and K % ((32 / bits) * 2 * 32); else qmm_t_nax.
static Kern old_mx(const Shape& W, int M, int qmv_rows) {
  if (M <= qmv_rows) {
    const int kal = (32 / W.bits) * 2 * 32;
    return W.N % 8 == 0 && W.K % kal == 0 ? Kern::MxQmvFast : Kern::MxQmv;
  }
  return Kern::MxQmmNax;
}

static long checks = 0, bad = 0;
static void expect(Kern a, Kern b, const char* what, const Shape& s, int M, bool a8) {
  checks++;
  if (a == b) return;
  if (++bad <= 20)
    fprintf(stderr, "MISMATCH %s: N=%d K=%d bits=%d flipped=%d ldk=%d r8=%d M=%d a8=%d: new %s, old %s\n", what, s.N, s.K,
            s.bits, s.flipped, s.ldk, s.r8, M, a8, route::cap(a).name, b == Kern::kCount ? "qmvt4" : route::cap(b).name);
}

// The model-side settings after construction, as Qwen35 / the server make them (qwen35.h, tools/server.mm).
struct Setting {
  const char* name;
  int w4a8;     // 1 on (fast), 0 off (exact / GLM)
  int qa8;      // -1 auto, 0, 1
  int pf8;      // 0, 1
};

static int grid() {
  const int narrow_n = route::lazy_narrow_n();
  const struct { bool nax; int cores; } devs[] = {{true, 80}, {true, 40}, {true, 20}, {true, 12}, {false, 80}, {false, 40}, {false, 10}};
  const Setting sets[] = {{"fast", 1, -1, 0}, {"fast+pf8", 1, -1, 1}, {"fast qa8=0", 1, 0, 0}, {"exact", 0, 0, 0},
                          {"w4a8 only", 1, 0, 0}, {"qa8 bf16", 0, 1, 0}, {"pf8 bf16", 0, 0, 1}};
  // Weight shapes: the 27B (hidden 5120, inter 17408, GDN/attention projections, lm_head 248,320), Flash-Next's
  // narrow hyper-connection projections (384 x 10,240), the DFlash2 fc (K 25,600), the 9B/4B, and odd sizes.
  const int Ns[] = {8, 96, 100, 384, 512, 520, 1024, 2048, 4096, 5120, 6144, 10240, 12288, 16384, 17408, 34816, 248320};
  const int Ks[] = {64, 256, 320, 512, 576, 1024, 2048, 2304, 2560, 4096, 5120, 6144, 10240, 17408, 25600};
  for (auto d : devs)
    for (int no_qa8 = 0; no_qa8 < 2; no_qa8++)
      for (int mt : {2048, 4096})
        for (const Setting& st : sets) {
          RoutePolicy p(d.nax, d.cores, mt, no_qa8);
          p.use_w4a8 = st.w4a8;
          if (!d.nax) p.w4a8_max = p.sg_min > 0 ? p.sg_min : 1 << 30;  // Qwen35 without NAX (W4A8_MAX not set)
          p.pf8_on = st.pf8;
          p.pf8_maxk = st.pf8 ? 17408 : 0;
          p.qa8_on = st.qa8 >= 0 ? st.qa8 : (p.nax && !p.no_qa8 && p.pf8_on <= 0 ? 1 : 0);  // qa8_auto with 4-bit linears
          p.qa8_kmax = p.qa8_on > 0 ? 17408 : 0;
          const Old o = old_of(p, narrow_n);
          for (int bits : {4, 8, 16})
            for (int N : Ns)
              for (int K : Ks)
                for (int flipped = 0; flipped < 2; flipped++)
                  for (int r8 = 0; r8 < 2; r8++)
                    for (int ldk = 0; ldk < 2; ldk++) {
                      // As the loaders make them: only 4/8-bit linears with K % 512 are flipped (and only under
                      // W4A8); PF8 copies only for eligible ones; K-slice views only of 4/8-bit linears.
                      if (flipped && (bits == 16 || K % 512 || !st.w4a8)) continue;
                      if (r8 && (bits == 16 || K % 512 || K > 32768 || !st.pf8)) continue;
                      if (ldk && bits == 16) continue;
                      Shape s;
                      s.N = N, s.K = K, s.bits = bits, s.flipped = flipped, s.r8 = r8, s.ldk = ldk ? 2 * K : 0;
                      for (int M = 1; M <= 2048; M++) expect(p.pick(s, M, false), o.pick(s, M, false), st.name, s, M, false);
                      for (int M : {1, 2, 3, 4, 5, 8, 16, 17, 64, 255, 256, 600, 2048})
                        expect(p.pick(s, M, true), o.pick(s, M, true), st.name, s, M, true);
                      // The named routes the models ask about (rmsnorm_for, silu_mul_a8, decode_test gemmcmp).
                      for (int M : {1, 3, 8, 16, 255, 256, 1024}) {
                        checks += 3;
                        if (p.w4a8_route(s, M) != o.w4a8_route(s, M)) bad++, fprintf(stderr, "w4a8_route differs\n");
                        if (p.qa8_route(s, M, false) != o.qa8_route(s, M, false)) bad++, fprintf(stderr, "qa8_route differs\n");
                        if (p.pf8_route(s, M, false) != o.pf8_route(s, M, false)) bad++, fprintf(stderr, "pf8_route differs\n");
                      }
                    }
        }
  // MX (DeepSeek's MXFP4 / MXFP8 linears): K 2304 is the down projection that broke qmv_fast.
  for (int bits : {4, 8})
    for (int N : {8, 12, 64, 100, 512, 2304, 4096, 7168, 129280})
      for (int K : {64, 128, 256, 512, 768, 1024, 2304, 4096, 7168})
        for (int qr : {1, 8, 16})
          for (int M = 1; M <= 64; M++) {
            const Shape s = RoutePolicy::mx_shape(N, K, bits);
            expect(RoutePolicy::pick_mx(s, M, qr), old_mx(s, M, qr), "mx", s, M, false);
            checks++;
            const int kal = (32 / bits) * 2 * 32;
            if (RoutePolicy::mx_qmv_fast(N, K, bits) != (K % kal == 0 && N % 8 == 0)) bad++;
          }
  printf("route_test grid: %ld checks, %ld mismatches\n", checks, bad);
  return bad != 0;
}

// --check LOG: every "route ..." line of the dump vs the old chain under the dump's own "route policy:" values.
static int check(const char* path) {
  std::ifstream f(path);
  if (!f) { fprintf(stderr, "cannot read %s\n", path); return 2; }
  std::string line;
  Old o{};
  bool have = false;
  int shapes = 0, policies = 0;
  while (std::getline(f, line)) {
    if (line.rfind("route policy: ", 0) == 0) {
      std::map<std::string, int> v;
      std::stringstream ss(line.substr(14));
      for (std::string kv; ss >> kv;)
        if (auto eq = kv.find('='); eq != std::string::npos) v[kv.substr(0, eq)] = atoi(kv.c_str() + eq + 1);
      o = Old{v["nax"] != 0, v["max_tokens"], v["qmv_max"], v["w4a8_max"], v["pf8_on"], v["pf8_min"], v["pf8_maxk"],
              v["qa8_on"], v["qa8_min"], v["qa8_kmax"], v["wide_min"], v["wide_max"], v["narrow_n"], v["no_qa8"] != 0};
      have = true, policies++;
      continue;
    }
    if (line.rfind("route N=", 0) != 0) continue;
    if (!have) { fprintf(stderr, "a route line before any policy line\n"); return 2; }
    const size_t colon = line.find(':');
    std::map<std::string, int> v;
    std::stringstream ss(line.substr(6, colon - 6));
    for (std::string kv; ss >> kv;)
      if (auto eq = kv.find('='); eq != std::string::npos) v[kv.substr(0, eq)] = atoi(kv.c_str() + eq + 1);
    Shape s;
    s.N = v["N"], s.K = v["K"], s.bits = v["bits"], s.flipped = v["flipped"], s.ldk = v["ldk"], s.r8 = v["r8"], s.mx = v["mx"];
    // Rebuild the ranges from the old chain, in the dump's format.
    std::string want;
    int start = 1, mmax = 0;
    {  // the dump's last range ends at its m_max
      const size_t dash = line.rfind('-');
      mmax = atoi(line.c_str() + dash + 1);
    }
    Kern cur = Kern::kCount;
    char b[64];
    for (int M = 1; M <= mmax + 1; M++) {
      const Kern k = M <= mmax ? (s.mx ? old_mx(s, M, 8) : o.pick(s, M, false)) : Kern::kCount;
      if (M == 1) cur = k;
      else if (k != cur) {
        snprintf(b, sizeof b, " %d-%d %s", start, M - 1, cur == Kern::kCount ? "qmvt4" : route::cap(cur).name);
        want += b;
        start = M, cur = k;
      }
    }
    shapes++;
    checks++;
    if (line.substr(colon + 1) != want) {
      bad++;
      fprintf(stderr, "MISMATCH %s\n  old:%s\n", line.c_str(), want.c_str());
    }
  }
  printf("route_test --check %s: %d policy blocks, %d shapes, %ld mismatches\n", path, policies, shapes, bad);
  return bad != 0 || shapes == 0;
}

int main(int argc, char** argv) {
  if (argc == 3 && !strcmp(argv[1], "--check")) return check(argv[2]);
  return grid();
}
