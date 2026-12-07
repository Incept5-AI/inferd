// LatentMqa decode: what the fp32 path (latent_mqa_decode.metal) and the NAX path (latent_mqa_nax.metal) share. The
// argument block (src/ops/lmqa_decode.h mirrors it), the key-set rule and the key-row staging.
//
// Key set of row r (the same for every head), in this order:
//   1. window part on cache A: positions lo .. pos, lo = max(0, pos - window + 1) when window > 0, else 0 .. pos when
//      the row has no list (cnt[r] < 0: dense), else none;
//   2. list part on cache B: cnt[r] keys; key j is position grp * list[r][j / grp] + j % grp (grp 1: positions or
//      compressed rows; grp 4: pooled groups, the query's partial group last). A list entry < 0 is a masked key.
// Caches A and B are paged: row of (seq, p) = bt[seq * bs + p / 32] * 32 + p % 32 (an unpaged cache is one table of
// consecutive blocks). They may be the same buffer.
//
// Both files build with -fno-fast-math -ffp-contract=off (refactor/PLAN.md §8: -fno-fast-math alone does not stop the
// compiler contracting a * b + c into an FMA, and the contraction changed bits between two forms of the same code).
#pragma once
#include <metal_stdlib>
using namespace metal;

struct LmqaArgs {
  int R, H;            // rows, query heads
  int S, C;            // chunks in the grid (ceil(max keys / C)), keys per chunk (multiple of 16, <= 256)
  int q_rs, q_hs;      // query element strides: row, head (the NAX path's split queries are [QS][R][H][DK])
  int o_rs, o_hs;      // output element strides: row, head (lmqa_combine)
  int window, grp;     // window on cache A (0: dense when no list), list group size
  int list_stride;     // list entries per row
  int bsa, bsb;        // block-table row strides of caches A and B (blocks per sequence)
  float scale;         // score scale
};

constant constexpr int LKB = 16;   // keys per block
constant constexpr int LMAXC = 256;

inline void lmqa_counts(constant LmqaArgs& a, int pos, int cnt, thread int& lo, thread int& nw, thread int& nl) {
  nl = max(cnt, 0);
  lo = 0;
  nw = 0;
  if (a.window > 0) { lo = max(0, pos - a.window + 1); nw = pos - lo + 1; }
  else if (cnt < 0) nw = pos + 1;
}

// Row index of key j as 2 * cache row + (0: A, 1: B); -1 masked.
inline int lmqa_key(constant LmqaArgs& a, int r, int seq, int j, int lo, int nw, device const int* list,
                    device const int* bta, device const int* btb) {
  if (j < nw) {
    const int p = lo + j;
    return 2 * (bta[seq * a.bsa + (p >> 5)] * 32 + (p & 31));
  }
  const int jj = j - nw, e = list[(size_t)r * a.list_stride + jj / a.grp];
  if (e < 0) return -1;
  const int p = e * a.grp + jj % a.grp;
  return 2 * (btb[seq * a.bsb + (p >> 5)] * 32 + (p & 31)) + 1;
}

// Stage the block's LKB key rows (DK bf16 each) into threadgroup rows of KS bf16, 16 bytes a load; masked or missing
// keys (kk >= nb, krow < 0) are zero rows.
template <int DK, int KS, int NT>
inline void lmqa_stage(threadgroup uint4* ksv, threadgroup const int* krow, int nb, device const bfloat* ca,
                       device const bfloat* cb, uint tid) {
  for (int e = tid; e < LKB * DK / 8; e += NT) {
    const int kk = e / (DK / 8), c8 = e % (DK / 8);
    const int kr = kk < nb ? krow[kk] : -1;
    uint4 v = uint4(0);
    if (kr >= 0) {
      device const bfloat* src = ((kr & 1) ? cb : ca) + (size_t)(kr >> 1) * DK;
      v = ((device const uint4*)src)[c8];
    }
    ksv[kk * (KS / 8) + c8] = v;
  }
}

// Register double-buffering of the staging (LMQA_PF): fetch the next block's key rows into registers before the
// current block is computed, so the gather's latency overlaps the compute; then store them to threadgroup memory.
template <int DK, int NT>
struct LmqaPrefetch {
  static constexpr constant int N = (LKB * DK / 8 + NT - 1) / NT;
  uint4 v[N];
  inline void fetch(threadgroup const int* krow, int nb, device const bfloat* ca, device const bfloat* cb, uint tid) {
    for (int i = 0; i < N; i++) {
      const int e = int(tid) + i * NT;
      const int kk = e / (DK / 8), c8 = e % (DK / 8);
      const int kr = (e < LKB * DK / 8 && kk < nb) ? krow[kk] : -1;
      uint4 x = uint4(0);
      if (kr >= 0) x = ((device const uint4*)(((kr & 1) ? cb : ca) + (size_t)(kr >> 1) * DK))[c8];
      v[i] = x;
    }
  }
  template <int KS>
  inline void store(threadgroup uint4* ksv, uint tid) const {
    for (int i = 0; i < N; i++) {
      const int e = int(tid) + i * NT;
      if (e < LKB * DK / 8) ksv[(e / (DK / 8)) * (KS / 8) + e % (DK / 8)] = v[i];
    }
  }
};
