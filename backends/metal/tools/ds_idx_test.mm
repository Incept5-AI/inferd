// ds_idx_test [metallib]: ds_index_dec (kernels/model/dsv41_dec.metal) against ds_index_score (the first-light kernel)
// on random data at DeepSeek's shape (32 index heads x 128): masks equal, scores within fp32 reassociation.
#include <cmath>
#include <random>
#include "../src/backend/metal/gpu.h"
static uint16_t tobf(float f) { uint32_t x; memcpy(&x, &f, 4); return (uint16_t)((x + 0x7FFF + ((x >> 16) & 1)) >> 16); }
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(3);
    int bad = 0;
    for (int G : {100, 4097, 16390}) for (int T : {1, 3}) {
      const int H = 32, Di = 128, ratio = 1 + (G % 2), pos0 = G * ratio - T - 5;
      BufRef q = g.alloc((size_t)T * H * Di * 2), k = g.alloc((size_t)G * Di * 2), w = g.alloc((size_t)T * H * 4),
             a = g.alloc((size_t)T * G * 4), b = g.alloc((size_t)T * G * 4);
      for (size_t i = 0; i < (size_t)T * H * Di; i++) q.ptr<uint16_t>()[i] = tobf(std::normal_distribution<float>(0, 1)(rng));
      for (size_t i = 0; i < (size_t)G * Di; i++) k.ptr<uint16_t>()[i] = tobf(std::normal_distribution<float>(0, 1)(rng));
      for (int i = 0; i < T * H; i++) w.ptr<float>()[i] = std::normal_distribution<float>(0, 0.02f)(rng);
      struct { int T, G, heads, Di, ratio, pos0; } sa{T, G, H, Di, ratio, pos0};
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      e.k("ds_index_score").buf(0, q).buf(1, k).buf(2, w).buf(3, a).args(4, sa);
      e.threads(MTLSizeMake(G, T, 1), MTLSizeMake(64, 1, 1));
      e.k("ds_index_dec").buf(0, q).buf(1, k).buf(2, w).buf(3, b).args(4, sa);
      e.groups(MTLSizeMake((G + 31) / 32, T, 1), MTLSizeMake(256, 1, 1));
      e.end(); [cb commit]; [cb waitUntilCompleted];
      double mx = 0; bool mask = true;
      for (size_t i = 0; i < (size_t)T * G; i++) {
        const float x = a.ptr<float>()[i], y = b.ptr<float>()[i];
        if (std::isinf(x) || std::isinf(y)) { mask = mask && x == y; continue; }
        mx = std::max(mx, (double)std::fabs(x - y) / (std::fabs(x) + 1e-3));
      }
      const bool ok = mask && mx < 1e-3;  // |x - y| / (|x| + 1e-3): cancellation in the signed head sum
      bad += !ok;
      printf("%s G %d T %d ratio %d: masks %s, max rel diff %.2e\n", ok ? "ok  " : "FAIL", G, T, ratio, mask ? "equal" : "DIFFER", mx);
    }
    return bad;
  }
}
