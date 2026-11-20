// glm5f_test check <model_dir> <tokens.txt> <out.bin>: GLM-5.3-Flash first light (src/glm5f.h). Writes each sequence's
// last-token logits as float32 [B][V], the format of decode_test check, for tools/ref_logits.py compare / compare-bin.
#include <chrono>
#include <fstream>
#include <functional>
#include "../src/glm5f_eng.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  // check: the streaming whole-prompt forward (layer-major). step: the resident stepping engine (src/glm5f_eng.h),
  // every sequence prefilled together in ragged chunks of [chunk] rows each (default 256), caches in slots.
  if (argc < 5 || (std::string(argv[1]) != "check" && std::string(argv[1]) != "step")) {
    fprintf(stderr, "usage: glm5f_test check|step <model> <tokens.txt> <out.bin> [chunk]\n");
    return 1;
  }
  const bool stepping = std::string(argv[1]) == "step";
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
    std::vector<std::vector<float>> lgs;
    if (!stepping) lgs = m.forward_all(toks);  // layer-major: one layer resident at a time
    else {
      const int chunk = argc > 5 ? atoi(argv[5]) : 256;
      G5Engine eng(m, B, (T + 255) / 256 * 256, B * chunk);
      printf("engine resident: %d layers, %.1f GiB allocated\n", eng.NL, g.dev.currentAllocatedSize / 1073741824.0);
      for (int b = 0; b < B; b++) eng.reset_slot(b);
      lgs.resize(B);
      for (int t = 0; t < T; t += chunk) {
        std::vector<G5Engine::Work> w;
        const int n = std::min(chunk, T - t);
        for (int b = 0; b < B; b++) w.push_back({b, t, toks[b].data() + t, n});
        auto o = eng.step(w);
        if (t + n == T) lgs = o;
      }
    }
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
