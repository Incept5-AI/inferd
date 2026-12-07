// pick_test: the pick ring's kernels against the host (refactor X1; no model). row_pick must return the host's greedy
// token (core/sampling.h sample() at temperature 0) for every row, including ties, +0 / -0, infinities and NaNs;
// tok_feed must write exactly the fed rows. Exit 0 when every case matches.
#include <random>
#include "../src/backend/metal/gpu.h"
#include "../src/core/sampling.h"

static uint16_t f_to_bf16(float f) {  // round to nearest even, as the engine's
  uint32_t u;
  memcpy(&u, &f, 4);
  u += 0x7fff + ((u >> 16) & 1);
  return (uint16_t)(u >> 16);
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "pick_test");
  @autoreleasepool {
    Gpu g("build/core.metallib");
    const int Vs[] = {1, 7, 1023, 1024, 1025, 65536, 151936, 248320}, R = 48;
    std::mt19937_64 rng(1);
    long bad = 0, cases = 0;
    for (int V : Vs) {
      BufRef lg(g.alloc((size_t)R * V * 2)), pk(g.alloc(R * 4));
      for (int rep = 0; rep < 6; rep++) {
        uint16_t* l = lg.ptr<uint16_t>();
        for (int r = 0; r < R; r++) {
          uint16_t* row = l + (size_t)r * V;
          const int kind = r % 12;
          // a narrow value range makes many exact ties; kinds plant special values
          std::uniform_real_distribution<float> u(-4, kind < 4 ? 4.f : 0.05f * (kind + 1));
          for (int i = 0; i < V; i++) row[i] = f_to_bf16(u(rng));
          auto at = [&] { return (int)(rng() % V); };
          if (kind == 4) for (int i = 0; i < V; i++) row[i] = 0x8000 * (rng() & 1);              // +0 / -0 only
          if (kind == 5) for (int i = 0; i < V; i++) row[i] = 0x7fc0 | (rng() & 0x3f);           // all NaN
          if (kind == 6) for (int i = 0; i < V; i++) row[i] = 0xff80;                            // all -inf
          if (kind == 7) for (int k = 0; k < 8; k++) row[at()] = 0x7fc1 + (uint16_t)(rng() & 7);  // NaNs among values
          if (kind == 8) for (int k = 0; k < 3; k++) row[at()] = 0x7f80;                         // several +inf
          if (kind == 9) { const uint16_t top = f_to_bf16(9.f); for (int k = 0; k < 5; k++) row[at()] = top; }
          if (kind == 10) for (int i = 0; i < V; i++) row[i] = (rng() & 1) ? 0xff80 : (0xffc0 | (rng() & 0x3f));  // -inf / -NaN
          if (kind == 11) for (int i = 0; i < V; i++) row[i] = f_to_bf16(-3.f - (float)(i % 5 == 0));  // negative ties
        }
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        {
          Enc e(g, cb);
          e.k("row_pick").buf(0, lg).buf(1, pk).args(2, V);
          e.groups(S3(R), S3(1024));
          e.end();
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.error) { fprintf(stderr, "row_pick: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
        for (int r = 0; r < R; r++) {
          const int h = sampling::sample(l + (size_t)r * V, V, 0, 1, 0, rng), p = pk.ptr<int>()[r];
          cases++;
          if (h != p) { if (bad++ < 10) fprintf(stderr, "V=%d rep %d row %d (kind %d): pick %d, host %d\n", V, rep, r, r % 12, p, h); }
        }
      }
    }
    // tok_feed: S sequences, some fed from `prev`
    {
      const int S = 100, T = 400;
      BufRef tok(g.alloc(T * 4)), ss(g.alloc(S * 4)), feed(g.alloc(S * 4)), prev(g.alloc(S * 4));
      std::vector<int> want(T);
      for (int t = 0; t < T; t++) want[t] = tok.ptr<int>()[t] = 1000 + t;
      for (int s = 0; s < S; s++) {
        ss.ptr<int>()[s] = s * 4 + (s % 3);
        prev.ptr<int>()[s] = 50000 + s;
        const int f = s % 4 == 1 ? -1 : (s * 7) % S;
        feed.ptr<int>()[s] = f;
        if (f >= 0) want[ss.ptr<int>()[s]] = 50000 + f;
      }
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      {
        Enc e(g, cb);
        e.k("tok_feed").buf(0, tok).buf(1, ss).buf(2, feed).buf(3, prev).args(4, S);
        e.threads(S3(S), S3(64));
        e.end();
      }
      [cb commit];
      [cb waitUntilCompleted];
      for (int t = 0; t < T; t++) { cases++; bad += tok.ptr<int>()[t] != want[t]; }
    }
    printf("pick_test: %ld cases, %ld differ\n", cases, bad);
    return bad != 0;
  }
}
