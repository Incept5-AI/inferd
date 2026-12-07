// ds_hctest MODEL_DIR LAYER T OUT_PREFIX: one layer's attention hyper-connection (ds_hc_mix, ds_hc_collapse,
// ds_hc_expand) on deterministic streams [T, 4, H] and sublayer output f [T, H]; writes inputs and outputs for
// tools/ds_hctest.py (the MLX reference's HyperConnection / _collapse / _expand).
#include <fstream>
#include "../src/backend/metal/gpu.h"
#include "../src/weights.h"

int main(int argc, char** argv) {
  if (argc < 5) { fprintf(stderr, "usage: ds_hctest MODEL_DIR LAYER T OUT_PREFIX\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    const int L = atoi(argv[2]), T = atoi(argv[3]), H = 5120;
    const std::string p = "language_model.layers." + std::to_string(L) + ".hc_attn_";
    BufRef fn = ck.load(g, p + "fn"), base = ck.load(g, p + "base"), scale = ck.load(g, p + "scale");
    BufRef st = g.alloc((size_t)T * 4 * H * 2), st0 = g.alloc((size_t)T * 4 * H * 2), f = g.alloc((size_t)T * H * 2);
    BufRef mix = g.alloc((size_t)T * 24 * 4), x = g.alloc((size_t)T * H * 2);
    uint32_t r = 4242;
    auto rnd = [&] { r = r * 1664525u + 1013904223u; return ((r >> 8) / 16777216.0f - 0.5f) * 4.f; };
    for (size_t i = 0; i < (size_t)T * 4 * H; i++) st.ptr<uint16_t>()[i] = f_to_bf16(rnd());
    for (size_t i = 0; i < (size_t)T * H; i++) f.ptr<uint16_t>()[i] = f_to_bf16(rnd());
    memcpy(st0.ptr<char>(), st.ptr<char>(), (size_t)T * 4 * H * 2);
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    {
      Enc e(g, cb);
      struct { int H, iters; float eps, hc_eps; } ma{H, 20, 1e-20f, 1e-6f};
      e.k("ds_hc_mix").buf(0, st).buf(1, fn).buf(2, base).buf(3, scale).buf(4, mix).args(5, ma);
      e.groups(MTLSizeMake(T, 1, 1), MTLSizeMake(256, 1, 1));
      struct { int H, first; } ca{H, 0};
      e.k("ds_hc_collapse").buf(0, st).buf(1, mix).buf(2, x).args(3, ca);
      e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
      struct { int H; } ea{H};
      e.k("ds_hc_expand").buf(0, st).buf(1, mix).buf(2, f).args(3, ea);
      e.threads(MTLSizeMake(H, T, 1), MTLSizeMake(256, 1, 1));
      e.end();
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
    const std::string o = argv[4];
    std::ofstream(o + ".st0.bin", std::ios::binary).write(st0.ptr<char>(), (size_t)T * 4 * H * 2);
    std::ofstream(o + ".f.bin", std::ios::binary).write(f.ptr<char>(), (size_t)T * H * 2);
    std::ofstream(o + ".mix.bin", std::ios::binary).write(mix.ptr<char>(), (size_t)T * 24 * 4);
    std::ofstream(o + ".x.bin", std::ios::binary).write(x.ptr<char>(), (size_t)T * H * 2);
    std::ofstream(o + ".st1.bin", std::ios::binary).write(st.ptr<char>(), (size_t)T * 4 * H * 2);
    printf("layer %d T %d -> %s.*.bin\n", L, T, o.c_str());
  }
  return 0;
}
