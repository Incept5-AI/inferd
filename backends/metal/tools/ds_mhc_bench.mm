// ds_mhc_bench [metallib]: GPU time per call of ds_mhc_part / ds_mhc_pre at one row (decode), random inputs, and of
// ds_mhc_pre with parts skipped (args.skip: 1 Sinkhorn tail, 2 collapse + norm, 4 partial sums): where its time goes.
#include <random>
#include "../src/backend/metal/gpu.h"
int main(int argc, char** argv) {
  @autoreleasepool {
    Gpu g(argc > 1 ? argv[1] : "build/core.metallib");
    const int H = 5120, S = 4 * H / 512, R = 1, N = 200;
    BufRef st = g.alloc((size_t)R * 4 * H * 2), fn = g.alloc((size_t)24 * 4 * H * 4), part = g.alloc((size_t)R * S * 25 * 4),
           base = g.alloc(24 * 4), scale = g.alloc(16), mo = g.alloc(R * 24 * 4), mp = g.alloc(R * 24 * 4), w = g.alloc(H * 2),
           y = g.alloc((size_t)R * H * 2);
    std::mt19937 rng(1);
    for (int i = 0; i < 4 * H; i++) st.ptr<uint16_t>()[i] = 0x3c00 + (rng() & 0xff);
    for (int i = 0; i < 24 * 4 * H; i++) fn.ptr<float>()[i] = std::uniform_real_distribution<float>(-0.01f, 0.01f)(rng);
    for (int i = 0; i < 24; i++) { base.ptr<float>()[i] = 0.1f; mp.ptr<float>()[i] = 0.25f; }
    for (int i = 0; i < 3; i++) scale.ptr<float>()[i] = 1.f;
    for (int i = 0; i < H; i++) w.ptr<uint16_t>()[i] = 0x3f80;
    for (int skip : {-2, -1, 0, 1, 2, 4, 7, 0, 100, 101, 102}) {
      struct { int H, S, iters; float eps, hc_eps; int first, skip; } a{H, S, 20, 1e-6f, 1e-6f, 0, skip < 0 ? 0 : skip % 100};
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      for (int i = 0; i < N; i++) {
        if (skip == -2) { struct { int H, iters; float eps, hc_eps; } ma{H, 20, 1e-6f, 1e-6f};
          e.k("ds_hc_mix").buf(0, st).buf(1, fn).buf(2, base).buf(3, scale).buf(4, mo).args(5, ma); e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(256, 1, 1)); }
        else if (skip < 0) { e.k("ds_mhc_part").buf(0, st).buf(1, fn).buf(2, part).args(3, a); e.groups(MTLSizeMake(S, R, 1), MTLSizeMake(256, 1, 1)); }
        else { e.k(skip >= 100 ? "ds_mhc_pre_w" : "ds_mhc_pre").buf(0, st).buf(1, part).buf(2, base).buf(3, scale).buf(4, mo).buf(5, mp).buf(6, w).buf(7, y).args(8, a);
               e.groups(MTLSizeMake(R, 1, 1), MTLSizeMake(skip >= 100 ? 1024 : 256, 1, 1)); }
      }
      e.end(); [cb commit]; [cb waitUntilCompleted];
      printf("%s skip %d: %.1f us a call\n", skip == -2 ? "ds_hc_mix  " : skip < 0 ? "ds_mhc_part" : skip >= 100 ? "ds_mhc_pre_w" : "ds_mhc_pre ", skip, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / N);
    }
  }
  return 0;
}
