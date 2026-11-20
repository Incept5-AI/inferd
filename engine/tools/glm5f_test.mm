// glm5f_test check <model_dir> <tokens.txt> <out.bin>: GLM-5.3-Flash first light (src/glm5f.h). Writes each sequence's
// last-token logits as float32 [B][V], the format of decode_test check, for tools/ref_logits.py compare / compare-bin.
#include <chrono>
#include <fstream>
#include <functional>
#include "../src/glm5f.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  if (argc < 5 || std::string(argv[1]) != "check") { fprintf(stderr, "usage: glm5f_test check <model> <tokens.txt> <out.bin>\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    double t0 = now();
    Checkpoint ck(argv[2]);
    Glm5Flash m(g, ck);
    printf("loaded in %.1f s (%.1f GiB allocated)\n", now() - t0, g.dev.currentAllocatedSize / 1073741824.0);
    std::ifstream f(argv[3]);
    int B, T;
    f >> B >> T;
    std::vector<std::vector<int>> toks(B, std::vector<int>(T));
    for (auto& r : toks) for (auto& v : r) f >> v;
    std::vector<float> all;
    double t1 = now();
    auto lgs = m.forward_all(toks);  // layer-major: one layer resident at a time
    printf("%d x %d tokens in %.1f s (%.1f GiB allocated at the end)\n", B, T, now() - t1, g.dev.currentAllocatedSize / 1073741824.0);
    for (int b = 0; b < B; b++) {
      auto& lg = lgs[b];
      int best = 0;
      for (int i = 1; i < (int)lg.size(); i++) if (lg[i] > lg[best]) best = i;
      printf("seq %d: top-1 %d (%.3f)\n", b, best, lg[best]);
      all.insert(all.end(), lg.begin(), lg.end());
    }
    std::ofstream o(argv[4], std::ios::binary);
    o.write((const char*)all.data(), all.size() * 4);
    printf("wrote %d x %d logits\n", B, m.V);
  }
  return 0;
}
