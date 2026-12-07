// ds_moetest MODEL_DIR EXPERTS_PREFIX BITS R OUT_PREFIX: R rows, each routed to a pseudo-random expert, sorted by
// expert, through mx_gqmm on a DeepSeek-V4.1 layer's stacked MX experts; writes inputs, expert ids and outputs for
// tools/ds_moetest.py (mx.gather_qmm on the same tensors).
#include <algorithm>
#include <fstream>
#include "../src/backend/metal/gpu.h"
#include "../src/mxq.h"

int main(int argc, char** argv) {
  if (argc < 6) { fprintf(stderr, "usage: ds_moetest MODEL_DIR PREFIX BITS R OUT_PREFIX\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    const int bits = atoi(argv[3]), R = atoi(argv[4]);
    MxExperts W = load_mx_experts(g, ck, argv[2], bits);
    std::vector<int> idx(R);
    uint32_t r = 777;
    for (int i = 0; i < R; i++) { r = r * 1664525u + 1013904223u; idx[i] = (r >> 8) % W.E; }
    std::sort(idx.begin(), idx.end());
    BufRef offs = g.alloc((size_t)W.E * 4), x = g.alloc((size_t)R * W.K * 2), y = g.alloc((size_t)R * W.N * 2);
    for (int e = 0, row = 0; e < W.E; e++) {
      offs.ptr<int>()[e] = row;
      while (row < R && idx[row] == e) row++;
    }
    uint16_t* xp = x.ptr<uint16_t>();
    for (size_t i = 0; i < (size_t)R * W.K; i++) { r = r * 1664525u + 1013904223u; xp[i] = f_to_bf16(((r >> 8) / 16777216.0f - 0.5f) * 2.f); }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    { Enc e(g, cb); mx_gqmm(g, e, x, W, offs, y, R); e.end(); }
    [cb commit];
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
    std::string p = argv[5];
    std::ofstream(p + ".x.bin", std::ios::binary).write(x.ptr<char>(), (size_t)R * W.K * 2);
    std::ofstream(p + ".y.bin", std::ios::binary).write(y.ptr<char>(), (size_t)R * W.N * 2);
    std::ofstream(p + ".i.bin", std::ios::binary).write((const char*)idx.data(), (size_t)R * 4);
    printf("%s: E %d N %d K %d bits %d R %d\n", argv[2], W.E, W.N, W.K, bits, R);
  }
  return 0;
}
