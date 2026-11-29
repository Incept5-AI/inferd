// Device helpers shared by the sampler (sampler.cu) and the drafters that sample their drafts (2026-11-26).
#pragma once
#include <cstdint>

#include "sampler.h"

namespace smp {

// Philox4x32-10 (Salmon et al. 2011), stateless: 4 random words for (key, counter).
__device__ __forceinline__ uint4 philox(uint32_t k0, uint32_t k1, uint4 c) {
#pragma unroll
  for (int r = 0; r < 10; r++) {
    const uint32_t lo0 = 0xD2511F53u * c.x, hi0 = __umulhi(0xD2511F53u, c.x);
    const uint32_t lo1 = 0xCD9E8D57u * c.z, hi1 = __umulhi(0xCD9E8D57u, c.z);
    c = make_uint4(hi1 ^ c.y ^ k0, lo1, hi0 ^ c.w ^ k1, lo0);
    k0 += 0x9E3779B9u, k1 += 0xBB67AE85u;
  }
  return c;
}
__device__ __forceinline__ float u01(uint32_t r) { return ((float)(r >> 8) + 0.5f) * (1.0f / 16777216.0f); }  // (0, 1)

// Gumbel noise from 32 random bits: -log(E), E = -log(1 - u) exponential; u near 0 keeps full relative precision, which
// is where the max over a whole vocabulary lives (precise logf / log1pf, not the fast intrinsics).
__device__ __forceinline__ float gumbel(uint32_t r) {
  const float u = fminf(((float)r + 0.5f) * 2.3283064365386963e-10f, 0.99999994f);
  return -logf(-log1pf(-u));
}

// Philox streams (counter word z): 0 = the verify row's Gumbel, 1 = its accept/reject uniform, 2 = the draft's sample.
// The draft at position `pos` and the verify row at the same position therefore draw independent numbers.
constexpr uint32_t kDraftStream = 2u;

// One thread: sample a draft from SAMPLE_QK candidates (ids distinct) with scores sc (logit-like), processed as the
// request's sampler would (temperature, top_k, top_p over the candidates), and write the draft distribution q (0 for
// dropped candidates) to qp. Returns the chosen candidate index. Any q is lossless at verify (min(1, p/q) acceptance,
// residual max(p - q, 0)); matching the target's processing only raises acceptance.
__device__ inline int q_sample(const float* sc, const int* ids, const DraftSamp& P, uint32_t pos, float* qp) {
  constexpr int K = SAMPLE_QK;
  float e[K];
  int ord[K];
  float m = -INFINITY;
  for (int c = 0; c < K; c++) m = fmaxf(m, sc[c]);
  const float invT = 1.f / P.temp;
  for (int c = 0; c < K; c++) e[c] = sc[c] > -INFINITY ? expf((sc[c] - m) * invT) : 0.f, ord[c] = c;
  for (int a = 1; a < K; a++) {  // indices by e, descending
    const int v = ord[a];
    int b = a;
    while (b > 0 && e[ord[b - 1]] < e[v]) ord[b] = ord[b - 1], b--;
    ord[b] = v;
  }
  int keep = K;
  if (P.top_k > 0 && P.top_k < keep) {
    keep = P.top_k;
    while (keep < K && e[ord[keep]] == e[ord[keep - 1]]) keep++;  // ties at the threshold kept
  }
  float tot = 0.f;
  for (int j = 0; j < keep; j++) tot += e[ord[j]];
  if (P.top_p < 1.f) {
    float acc = 0.f;
    int j = 0;
    for (; j < keep; j++) {
      acc += e[ord[j]];
      if (acc >= P.top_p * tot) break;
    }
    if (j < keep) {
      const float th = e[ord[j]];
      int k2 = j + 1;
      while (k2 < keep && e[ord[k2]] == th) k2++;
      keep = k2;
    }
    tot = 0.f;
    for (int jj = 0; jj < keep; jj++) tot += e[ord[jj]];
  }
  float best = -INFINITY;
  int bi = ord[0];
  for (int c = 0; c < K; c++) qp[c] = 0.f;
  for (int j = 0; j < keep; j++) {
    const int c = ord[j];
    if (!(e[c] > 0.f)) continue;
    qp[c] = e[c] / tot;
    const uint4 r = philox(P.k0, P.k1, make_uint4((uint32_t)ids[c], pos, kDraftStream, 0u));
    const float s = logf(e[c]) + gumbel(r.x);
    if (s > best) best = s, bi = c;
  }
  return bi;
}

}  // namespace smp
