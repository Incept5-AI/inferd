// Picking the next token from a row of logits without a scalar loop or a sort over the vocabulary (NEON), and rows side by side.
// Each function returns what the loop it replaces returned (tools/fast_pick_test.cc), so replies and seeds don't change.
#pragma once
#include <arm_neon.h>
#ifdef __APPLE__
#include <dispatch/dispatch.h>
#endif
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <utility>
#include <vector>

namespace fpick {

// f(i) for i in [0, n), side by side on a Mac, one after another elsewhere. f may touch only what belongs to i.
template <class F>
inline void par_rows(size_t n, F&& f) {
#ifdef __APPLE__
  if (n > 1) {
    auto* fp = &f;
    dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t i) { (*fp)(i); });
    return;
  }
#endif
  for (size_t i = 0; i < n; i++) f(i);
}

// The first index of the largest value, as `if (x[i] > x[best]) best = i` from index 0 finds it: a NaN never wins, and
// x[0] = NaN keeps index 0.
inline int argmax_first(const float* x, int n) {
  if (n <= 0 || x[0] != x[0]) return 0;
  int i = 0;
  float32x4_t a0 = vdupq_n_f32(x[0]), a1 = a0, a2 = a0, a3 = a0;
  for (; i + 16 <= n; i += 16) {
    a0 = vmaxnmq_f32(a0, vld1q_f32(x + i)), a1 = vmaxnmq_f32(a1, vld1q_f32(x + i + 4));
    a2 = vmaxnmq_f32(a2, vld1q_f32(x + i + 8)), a3 = vmaxnmq_f32(a3, vld1q_f32(x + i + 12));
  }
  float mx = vmaxnmvq_f32(vmaxnmq_f32(vmaxnmq_f32(a0, a1), vmaxnmq_f32(a2, a3)));
  for (; i < n; i++) if (x[i] > mx) mx = x[i];
  const float32x4_t q = vdupq_n_f32(mx);
  for (i = 0; i + 16 <= n; i += 16) {
    const uint32x4_t a = vorrq_u32(vceqq_f32(vld1q_f32(x + i), q), vceqq_f32(vld1q_f32(x + i + 4), q));
    const uint32x4_t b = vorrq_u32(vceqq_f32(vld1q_f32(x + i + 8), q), vceqq_f32(vld1q_f32(x + i + 12), q));
    if (vmaxvq_u32(vorrq_u32(a, b))) break;
  }
  for (; i < n; i++) if (x[i] == mx) return i;
  return 0;
}

// The k largest values as (value, index), descending, ties by lower index; NaN counts as -inf. A min-heap of the best k
// so far: once it has warmed up, almost every block of 16 is skipped by one comparison.
inline void top_k(const float* x, int n, int k, std::vector<std::pair<float, int>>& out) {
  k = std::min(k, n);
  out.clear();
  if (k <= 0) return;
  auto better = [](const std::pair<float, int>& a, const std::pair<float, int>& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  for (int i = 0; i < k; i++) out.push_back({x[i] == x[i] ? x[i] : -INFINITY, i});
  std::make_heap(out.begin(), out.end(), better);  // out[0] = the worst kept
  auto offer = [&](int i) {
    if (!(x[i] > out[0].first)) return;  // equal: the kept one has the lower index
    std::pop_heap(out.begin(), out.end(), better);
    out.back() = {x[i], i};
    std::push_heap(out.begin(), out.end(), better);
  };
  int i = k;
  for (; i < n && (i & 15); i++) offer(i);
  for (; i + 16 <= n; i += 16) {
    const float32x4_t t = vdupq_n_f32(out[0].first);
    const uint32x4_t a = vorrq_u32(vcgtq_f32(vld1q_f32(x + i), t), vcgtq_f32(vld1q_f32(x + i + 4), t));
    const uint32x4_t b = vorrq_u32(vcgtq_f32(vld1q_f32(x + i + 8), t), vcgtq_f32(vld1q_f32(x + i + 12), t));
    if (!vmaxvq_u32(vorrq_u32(a, b))) continue;
    for (int j = i; j < i + 16; j++) offer(j);
  }
  for (; i < n; i++) offer(i);
  std::sort_heap(out.begin(), out.end(), better);
}

// c gets every (x[i], i) with x[i] >= lo, in index order. One push_back in the code, for blocks and tail alike: GCC inlines it
// then even at -O1. As a call it costs 2 us a candidate under ASan on Linux, and lproc_test ran past its ten minutes in CI.
inline void at_least(const float* x, int n, float lo, std::vector<std::pair<float, int>>& c) {
  c.clear();
  const float32x4_t t = vdupq_n_f32(lo);
  for (int i = 0; i < n; i += 16) {
    const int end = std::min(i + 16, n);
    if (end - i == 16) {
      const uint32x4_t a = vorrq_u32(vcgeq_f32(vld1q_f32(x + i), t), vcgeq_f32(vld1q_f32(x + i + 4), t));
      const uint32x4_t b = vorrq_u32(vcgeq_f32(vld1q_f32(x + i + 8), t), vcgeq_f32(vld1q_f32(x + i + 12), t));
      if (!vmaxvq_u32(vorrq_u32(a, b))) continue;
    }
    for (int j = i; j < end; j++) if (x[j] >= lo) c.push_back({x[j], j});
  }
}

}  // namespace fpick
