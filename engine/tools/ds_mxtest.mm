// ds_mxtest MODEL_DIR TENSOR BITS M OUT_PREFIX: one MX-quantized linear of a DeepSeek-V4.1 checkpoint through mx_gemm
// on deterministic bf16 inputs [M, K]; writes OUT_PREFIX.x.bin (inputs) and OUT_PREFIX.y.bin (outputs, bf16) for
// tools/ds_mxtest.py to compare with mx.quantized_matmul on the same tensors.
#include <cmath>
#include <fstream>
#include "../src/backend/metal/gpu.h"
#include "../src/mxq.h"

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: ds_mxtest MODEL_DIR TENSOR BITS M OUT_PREFIX\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    const int bits = atoi(argv[3]), M = atoi(argv[4]);
    MxLinear W = load_mx(g, ck, argv[2], bits);
    BufRef x = g.alloc((size_t)M * W.K * 2), y = g.alloc((size_t)M * W.N * 2);
    uint16_t* xp = x.ptr<uint16_t>();
    uint32_t r = 12345;
    for (size_t i = 0; i < (size_t)M * W.K; i++) {
      r = r * 1664525u + 1013904223u;
      xp[i] = f_to_bf16(((r >> 8) / 16777216.0f - 0.5f) * 2.f);
    }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    {
      Enc e(g, cb);
      mx_gemm(g, e, x, W, y, M);
      e.end();
    }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
    std::string p = argv[5];
    std::ofstream(p + ".x.bin", std::ios::binary).write(x.ptr<char>(), (size_t)M * W.K * 2);
    std::ofstream(p + ".y.bin", std::ios::binary).write(y.ptr<char>(), (size_t)M * W.N * 2);
    printf("%s: N %d K %d bits %d M %d -> %s.{x,y}.bin\n", argv[2], W.N, W.K, bits, M, p.c_str());
  }
  return 0;
}
