// The Qwen4 GGUF map (src/formats/gguf_qwen4.h) against an MLX checkpoint of the same model (4 Dec 2026): bf16, or
// MLX affine (dequantised here: w = scale * q + bias per group), e.g. the 8-bit conversion of Qwen/Qwen4-35B-A3B.
//   build/gguf_q4_map_check <file.gguf (first shard)> <mlx dir> [--threads N] [--skip-ple]
// For every canonical tensor: shapes must match; the relative RMS error ||gguf - mlx|| / ||mlx|| is printed (the two
// quantisations' error: a few % for 4-6-bit GGUF types against an 8-bit reference; ~0 for norms / conv1d / A_log stored
// from bf16). A wrong name, transpose or V-head permutation shows as an error near 1.4. Exit 1 when a shape differs, a
// tensor is missing, or an error exceeds 0.3. --skip-ple skips the 16 n-gram tables (160 M rows: the slow part).
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include "formats/gguf_qwen4.h"

using namespace formats;
static int threads_arg(int argc, char** argv) {
  for (int i = 3; i + 1 < argc; i++) if (!strcmp(argv[i], "--threads")) return atoi(argv[i + 1]);
  return 6;
}
// The reference tensor k as fp32: bf16 as is, MLX affine dequantised (U32 codes + bf16 scales / biases at its group).
static bool ref_values(const SafetensorsSource& r, const std::string& k, std::vector<float>& out, std::vector<int64_t>& shape) {
  auto it = r.t.find(k);
  if (it == r.t.end()) return false;
  const TensorInfo& ti = it->second;
  if (ti.dtype == "BF16" || ti.dtype == "F32") {
    shape = ti.shape;
    size_t n = 1;
    for (auto d : shape) n *= (size_t)d;
    out.resize(n);
    if (ti.dtype == "F32") { r.read(ti, out.data()); return true; }
    std::vector<uint16_t> b(n);
    r.read(ti, b.data());
    for (size_t i = 0; i < n; i++) out[i] = bf16_f(b[i]);
    return true;
  }
  if (ti.dtype != "U32" || k.size() < 7) return false;
  const std::string p = k.substr(0, k.size() - 7);
  auto si = r.t.find(p + ".scales"), bi = r.t.find(p + ".biases");
  if (si == r.t.end() || bi == r.t.end()) return false;
  const int64_t wk = ti.shape.back(), G = si->second.shape.back();
  int64_t rows = 1;
  for (size_t i = 0; i + 1 < ti.shape.size(); i++) rows *= ti.shape[i];
  // bits from the shapes: K = G * gs and wk * 32 = K * bits; the MLX groups here are 32, 64 or 128
  int bits = 0, gs = 0;
  for (int g : {64, 32, 128})
    for (int b : {8, 4, 6, 5, 3, 2})
      if (!bits && (wk * 32) % b == 0 && (wk * 32 / b) == G * g) { bits = b; gs = g; }
  if (!bits) return false;
  const int64_t K = G * gs;
  shape = std::vector<int64_t>(ti.shape.begin(), ti.shape.end() - 1);
  shape.push_back(K);
  std::vector<uint32_t> q((size_t)rows * wk);
  std::vector<uint16_t> s((size_t)rows * G), b((size_t)rows * G);
  r.read(ti, q.data());
  r.read(si->second, s.data());
  r.read(bi->second, b.data());
  out.resize((size_t)rows * K);
  const uint8_t* qb = (const uint8_t*)q.data();
  for (int64_t row = 0; row < rows; row++)
    for (int64_t j = 0; j < K; j++) {
      const size_t e = (size_t)(row * K + j);
      uint32_t v = 0;
      if (bits == 8) v = qb[e];
      else if (bits == 4) v = (qb[e / 2] >> (4 * (e & 1))) & 15u;
      else { const size_t bit = e * bits; for (int t = 0; t < bits; t++) v |= ((qb[(bit + t) / 8] >> ((bit + t) % 8)) & 1u) << t; }
      const size_t gi = (size_t)row * G + j / gs;
      out[(size_t)row * K + j] = bf16_f(s[gi]) * (float)v + bf16_f(b[gi]);
    }
  return true;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: gguf_q4_map_check <file.gguf> <mlx dir> [--threads N] [--skip-ple]\n"); return 2; }
  const int threads = threads_arg(argc, argv);
  bool skip_ple = false;
  for (int i = 3; i < argc; i++) if (!strcmp(argv[i], "--skip-ple")) skip_ple = true;
  GgufQwen4Source g(argv[1]);
  SafetensorsSource ref(argv[2]);
  std::vector<std::string> names;
  for (auto& [k, ti] : g.t)
    if (ti.dtype == "BF16" && !(skip_ple && k.find("ngram_embedding.") != std::string::npos)) names.push_back(k);
  std::atomic<size_t> next{0};
  std::atomic<int> bad{0};
  std::mutex mu;
  auto work = [&] {
    for (size_t i; (i = next++) < names.size();) {
      const std::string& k = names[i];
      char line[600];
      std::vector<float> y;
      std::vector<int64_t> rs;
      const auto& gi = g.t.at(k);
      if (!ref_values(ref, k, y, rs)) { snprintf(line, sizeof line, "MISSING in the MLX checkpoint (or unreadable): %s", k.c_str()); bad++; }
      else if (rs != gi.shape) {
        std::string a, b;
        for (auto d : gi.shape) a += std::to_string(d) + " ";
        for (auto d : rs) b += std::to_string(d) + " ";
        snprintf(line, sizeof line, "SHAPE %s: gguf [%s] mlx [%s]", k.c_str(), a.c_str(), b.c_str());
        bad++;
      } else {
        std::vector<uint16_t> a(gi.nbytes / 2);
        g.read(gi, a.data());
        double num = 0, den = 0;
        for (size_t j = 0; j < a.size(); j++) { const double x = bf16_f(a[j]), z = y[j]; num += (x - z) * (x - z); den += z * z; }
        const double e = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
        if (e > 0.3) bad++;
        const auto& mp = g.m.at(k);
        snprintf(line, sizeof line, "%s %-72s %-7s -> %s rel err %.4f", e > 0.3 ? "BAD " : "ok  ", k.c_str(),
                 gguf::type_info(g.src_type(mp.parts[0].src)).name, mp.bits ? (std::to_string(mp.bits) + "-bit").c_str() : "bf16", e);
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
  for (auto& [k, ti] : ref.t) {
    if (k.find("vision_tower") != std::string::npos || k.rfind("mtp.", 0) == 0 || k.find(".scales") != std::string::npos ||
        k.find(".biases") != std::string::npos)
      continue;
    if (!g.t.count(k)) { printf("UNMAPPED mlx tensor %s\n", k.c_str()); unmapped++; }
  }
  printf("gguf_q4_map_check: %zu tensors compared, %d bad, %d MLX tensors unmapped\n", names.size(), bad.load(), unmapped);
  return bad || unmapped ? 1 : 0;
}
