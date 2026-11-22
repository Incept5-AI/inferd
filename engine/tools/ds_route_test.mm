// ds_route_test [metallib]: ds_router_rank (kernels/model/dsv41_dec.metal) against ds_router_topk on random router
// logits (384 experts top-6 and the drafter's 128 top-3, with ties): picks equal, weights within float rounding; time.
#include <cmath>
#include <random>
#include "../src/backend/metal/gpu.h"
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    std::mt19937 rng(9);
    int bad = 0;
    for (auto [E, k] : {std::pair{384, 6}, std::pair{128, 3}}) {
      const int R = 64;
      BufRef lg = g.alloc((size_t)R * E * 4), b = g.alloc(E * 4), i1 = g.alloc(R * k * 4), w1 = g.alloc(R * k * 4), i2 = g.alloc(R * k * 4),
             w2 = g.alloc(R * k * 4);
      for (int i = 0; i < R * E; i++) lg.ptr<float>()[i] = (i % 7 == 0) ? 0.5f : std::normal_distribution<float>(0, 2)(rng);
      for (int e = 0; e < E; e++) b.ptr<float>()[e] = (e % 5 == 0) ? 0.f : std::normal_distribution<float>(0, 0.1f)(rng);
      struct { int E, H, k; float rs; } a{E, 5120, k, 1.5f};
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      e.k("ds_router_topk").buf(0, lg).buf(1, b).buf(2, i1).buf(3, w1).args(4, a);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(32, 1, 1));
      e.k("ds_router_rank").buf(0, lg).buf(1, b).buf(2, i2).buf(3, w2).args(4, a);
      e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(128, 1, 1));
      e.end(); [cb commit]; [cb waitUntilCompleted];
      int pd = 0; double wd = 0;
      for (int i = 0; i < R * k; i++) {
        pd += i1.ptr<int>()[i] != i2.ptr<int>()[i];
        wd = std::max(wd, (double)std::fabs(w1.ptr<float>()[i] - w2.ptr<float>()[i]) / std::fabs(w1.ptr<float>()[i]));
      }
      bad += pd > 0 || wd > 1e-5;
      printf("E %d k %d: picks differing %d of %d, max weight rel diff %.2e\n", E, k, pd, R * k, wd);
    }
    return bad;
  }
}
