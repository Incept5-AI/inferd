// fast_pick_test: fast_pick.h against the loops and the sort it replaced: ties, NaN, infinities, short rows. Host-only.
#include "core/fast_pick.h"
#include <cstdio>
#include <random>

static int bad = 0, n = 0;
static void check(bool ok, const char* what, int rep) {
  n++;
  if (!ok && ++bad <= 10) printf("%s differs, case %d\n", what, rep);
}

int main() {
  const int V = 262144;
  std::mt19937_64 g(7);
  std::normal_distribution<float> nd(0, 3);
  std::vector<float> x(V);
  std::vector<std::pair<float, int>> a, b;
  for (int rep = 0; rep < 60; rep++) {
    for (auto& v : x) v = nd(g);
    if (rep % 3 == 1) for (auto& v : x) v = std::round(v);  // many ties
    if (rep % 7 == 2) for (int j = 0; j < 50; j++) x[g() % V] = NAN;
    if (rep % 7 == 3) for (int j = 0; j < 50; j++) x[g() % V] = -INFINITY;
    if (rep % 11 == 4) x[g() % V] = INFINITY;
    if (rep % 13 == 5) x[0] = NAN;
    if (rep % 17 == 6) for (auto& v : x) v = -INFINITY;
    if (rep % 19 == 7) for (auto& v : x) v = rep & 1 ? 0.f : -0.f;
    for (int len : {V, 1 + (int)(g() % 100), 1000 + (int)(g() % 1000)}) {
      int best = 0;
      for (int i = 1; i < len; i++) if (x[i] > x[best]) best = i;
      check(fpick::argmax_first(x.data(), len) == best, "argmax_first", rep);
      const float lo = x[best] == x[best] ? x[best] - 3 : 0;
      a.clear();
      for (int i = 0; i < len; i++) if (x[i] >= lo) a.push_back({x[i], i});
      fpick::at_least(x.data(), len, lo, b);
      check(a == b, "at_least", rep);
      a.clear();
      for (int i = 0; i < len; i++) a.push_back({x[i] == x[i] ? x[i] : -INFINITY, i});
      std::sort(a.begin(), a.end(), [](auto& p, auto& q) { return p.first > q.first || (p.first == q.first && p.second < q.second); });
      for (int k : {1, 20, 65, 1024}) {
        fpick::top_k(x.data(), len, k, b);
        check((int)b.size() == std::min(k, len) && std::equal(b.begin(), b.end(), a.begin()), "top_k", rep);
      }
    }
  }
  std::vector<int> hit(1000);
  fpick::par_rows(hit.size(), [&](size_t i) { hit[i]++; });
  check(std::count(hit.begin(), hit.end(), 1) == 1000, "par_rows", 0);
  printf("fast_pick_test: %d checks, %d failed\n", n, bad);
  return bad != 0;
}
