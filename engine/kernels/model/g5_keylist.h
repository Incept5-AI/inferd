// GLM-5.3-Flash: a query row's attended keys as a list in ascending order (determinism, 21 Nov 2026).
// The key set is a set of 4-token windows: every window while dense (pos < 2048 in the stepping engine), else the
// indexer's selected complete windows (sel[w] != 0), plus the partial window [floor((pos+1)/4)*4, pos].
// Until 21 Nov each kernel appended windows/keys to a threadgroup list with an atomic counter, so the list order (and
// with it the attention's summation order and the last bits of every output) changed run to run. Here the list is
// built in ascending order by an ordered compaction: the same list on every run.
// Header-only; included by glm5f.metal and glm5f_mma.metal (each its own .air).
#pragma once
#include <metal_stdlib>
using namespace metal;

// Windows go NT at a time (w = pass base + tid: coalesced mask loads); within a pass, a simdgroup prefix plus the
// simdgroup totals (double-buffered in tot[2][NT / 32], so one barrier a pass) give each allowed window its index.
// Dense rows need no scan: the list is 0..lastw. Calls `put(i, w)` for the i-th allowed window; returns the total.
// tot: threadgroup scratch of 2 * NT / 32 ints. The caller barriers before reading what put() wrote.
template <int NT, typename Put>
inline int g5_win_each(device const uchar* selrow, int pos, bool dense, threadgroup int* tot, uint tid, uint lane,
                       uint sg, Put put) {
  constexpr int NSG = NT / 32;
  const int lastw = pos / 4, tailw = (pos + 1) / 4, nwin = lastw + 1;
  if (dense) {
    for (int w = int(tid); w < nwin; w += NT) put(w, w);
    return nwin;
  }
  int base = 0;
  for (int b = 0, it = 0; b < nwin; b += NT, it ^= 1) {
    const int w = b + int(tid);
    const bool ok = w < nwin && (w >= tailw || selrow[w]);
    const int ex = simd_prefix_exclusive_sum(int(ok)), st = simd_sum(int(ok));
    if (lane == 0) tot[it * NSG + sg] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int before = ex, all = 0;
    for (int i = 0; i < NSG; i++) {
      const int v = tot[it * NSG + i];
      all += v;
      if (i < int(sg)) before += v;
    }
    if (ok) put(base + before, w);
    base += all;
  }
  return base;
}

// Window list: wins[i] = the i-th allowed window (ascending), i < cap. Returns min(total, cap).
template <int NT>
inline int g5_win_list(threadgroup int* wins, int cap, device const uchar* selrow, int pos, bool dense,
                       threadgroup int* tot, uint tid, uint lane, uint sg) {
  const int total = g5_win_each<NT>(selrow, pos, dense, tot, tid, lane, sg, [&](int i, int w) {
    if (i < cap) wins[i] = w;
  });
  return min(total, cap);
}

// Key list: keys[i] = the i-th allowed key s <= pos (ascending), i < cap. Only the row's last window can hold keys
// past pos (it is the partial window, always allowed, or a complete one), so the list is the windows' keys with the
// last window cut: n = 4 * windows - (3 - pos % 4). Returns min(n, cap).
template <int NT>
inline int g5_key_list(threadgroup int* keys, int cap, device const uchar* selrow, int pos, bool dense,
                       threadgroup int* tot, uint tid, uint lane, uint sg) {
  const int total = g5_win_each<NT>(selrow, pos, dense, tot, tid, lane, sg, [&](int i, int w) {
    for (int k = 0; k < 4; k++) {
      const int key = w * 4 + k, j = i * 4 + k;
      if (key <= pos && j < cap) keys[j] = key;
    }
  });
  const int n = total > 0 ? total * 4 - (3 - pos % 4) : 0;
  return min(n, cap);
}
