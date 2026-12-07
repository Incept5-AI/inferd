// The qwen35 GGUF map (src/formats/gguf_qwen35.h) against an MLX bf16 checkpoint of the same model (loaders slice 4b).
//   build/gguf_map_check <file.gguf> <mlx bf16 dir> [--threads N]
// For every canonical tensor: shapes must match; the relative RMS error ||gguf - mlx|| / ||mlx|| is printed (the GGUF
// quantisation error: ~1-10% for 3-6-bit types, 0 for F32 tensors stored from bf16: norms, conv1d, dt_bias, A_log up
// to the log(-(-exp)) round trip). A wrong name, transpose or V-head permutation shows as an error near 1.4 or more.
// Exit 1 when a shape differs, a tensor is missing, or an error exceeds 0.3.
#include <atomic>
#include <cmath>
#include <cstdio>
#include <mutex>
#include <thread>
#include "formats/gguf_qwen35.h"

using namespace formats;
int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: gguf_map_check <file.gguf> <mlx bf16 dir> [--threads N]\n"); return 2; }
  int threads = argc > 4 ? atoi(argv[4]) : 6;
  GgufQwen35Source g(std::make_unique<GgufSource>(argv[1]));
  SafetensorsSource ref(argv[2]);
  std::vector<std::string> names;
  for (auto& [k, ti] : g.t) names.push_back(k);
  std::atomic<size_t> next{0};
  std::atomic<int> bad{0}, exact{0};
  std::mutex mu;
  auto work = [&] {
    for (size_t i; (i = next++) < names.size();) {
      const std::string& k = names[i];
      char line[512];
      auto it = ref.t.find(k);
      if (it == ref.t.end()) { snprintf(line, sizeof line, "MISSING in the MLX checkpoint: %s", k.c_str()); bad++; }
      else if (it->second.shape != g.t.at(k).shape || it->second.dtype != "BF16") {
        snprintf(line, sizeof line, "SHAPE %s: gguf %zu dims, mlx %s %zu dims", k.c_str(), g.t.at(k).shape.size(), it->second.dtype.c_str(), it->second.shape.size());
        bad++;
      } else {
        std::vector<uint16_t> a(g.t.at(k).nbytes / 2), b(it->second.nbytes / 2);
        g.read(g.t.at(k), a.data());
        ref.read(it->second, b.data());
        double num = 0, den = 0;
        size_t same = 0;
        for (size_t j = 0; j < a.size(); j++) {
          const double x = bf16_f(a[j]), y = bf16_f(b[j]);
          num += (x - y) * (x - y);
          den += y * y;
          same += a[j] == b[j];
        }
        const double e = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        if (e > 0.3) bad++;
        if (same == a.size()) exact++;
        snprintf(line, sizeof line, "%s %-70s %-7s rel err %.4f, %.1f%% values identical", e > 0.3 ? "BAD " : "ok  ", k.c_str(),
                 gguf::type_info(g.g->gtype.at(g.m.at(k).src)).name, e, 100.0 * same / std::max<size_t>(a.size(), 1));
      }
      std::lock_guard<std::mutex> l(mu);
      printf("%s\n", line);
      fflush(stdout);
    }
  };
  std::vector<std::thread> th;
  for (int i = 0; i < threads; i++) th.emplace_back(work);
  for (auto& x : th) x.join();
  int unmapped = 0;
  for (auto& [k, ti] : ref.t)
    if (!g.t.count(k) && k.find("vision_tower") == std::string::npos && k.rfind("mtp.", 0) != 0) { printf("UNMAPPED mlx tensor %s\n", k.c_str()); unmapped++; }
  printf("gguf_map_check: %zu tensors mapped, %d bit-identical to the MLX bf16, %d bad, %d MLX tensors unmapped\n", names.size(), exact.load(), bad.load(), unmapped);
  return bad || unmapped ? 1 : 0;
}
