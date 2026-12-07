// Whole-checkpoint converter check (loaders lane, slice 2): quantise a bf16 checkpoint with src/formats/affine.h and
// compare every tensor of a published MLX quantised conversion of it, byte for byte. Host-only (no Metal, no model).
//   build/convert_check <bf16 dir> <quantised dir> [--hf] [--threads N] [--skip PREFIX]...
// --hf: the bf16 source is an HF checkpoint (NameMap hf-qwen3.5 + sanitize: + 1 on zero-centred norms, conv1d axis).
// For each tensor X in the quantised checkpoint: X.weight with X.scales is re-quantised from the source's X.weight at
// the config's bits / group (per-module overrides honoured) and codes, scales and biases compared; any other tensor is
// compared to the source's tensor of that name (after sanitize). Vision-tower tensors are skipped (--skip vision_tower.).
// Prints a line per differing tensor and a summary; exit 1 if anything differs.
#include <chrono>
#include <thread>
#include <atomic>
#include <cstdio>
#include <mutex>
#include <string>
#include <vector>
#include "formats/source.h"
#include "formats/hf.h"

using namespace formats;

static std::vector<uint8_t> read_all(const SafetensorsSource& s, const TensorInfo& ti) {
  std::vector<uint8_t> v(ti.nbytes);
  s.read(ti, v.data());
  return v;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: convert_check <bf16 dir> <quantised dir> [--hf] [--threads N] [--skip P]...\n"); return 2; }
  bool hf = false;
  int threads = 8;
  std::vector<std::string> skip = {"vision_tower.", "language_model.vision_tower."};
  for (int i = 3; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--hf") hf = true;
    else if (a == "--threads" && i + 1 < argc) threads = atoi(argv[++i]);
    else if (a == "--skip" && i + 1 < argc) skip.push_back(argv[++i]);
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  NameMap nm = hf ? NameMap::hf_qwen35() : NameMap::mlx();
  if (hf) nm.drop = {"model.visual."};
  const Sanitize sz = hf ? Sanitize::hf_qwen35() : Sanitize::none();
  SafetensorsSource src(argv[1], nm), q(argv[2]);
  const json::Value& qc = q.cfg["quantization"];
  auto spec = [&](const std::string& prefix, int& bits, int& gs) {
    bits = qc.has("bits") ? qc["bits"].i() : 4;
    gs = qc.has("group_size") ? qc["group_size"].i() : 64;
    if (qc.has(prefix) && qc[prefix].type == json::Value::Obj) { bits = qc[prefix]["bits"].i(); gs = qc[prefix]["group_size"].i(); }
  };
  std::vector<std::string> names;
  for (auto& [k, ti] : q.t) {
    bool sk = false;
    for (auto& p : skip) if (k.compare(0, p.size(), p) == 0) sk = true;
    if (sk) continue;
    if (k.size() > 7 && (k.compare(k.size() - 7, 7, ".scales") == 0 || k.compare(k.size() - 7, 7, ".biases") == 0)) continue;
    names.push_back(k);
  }
  std::atomic<int> same{0}, diff{0}, missing{0}, quantised{0};
  std::atomic<size_t> bytes{0};
  std::mutex mu;
  auto t0 = std::chrono::steady_clock::now();
  std::atomic<size_t> next{0};
  auto work = [&] {
    for (size_t ni; (ni = next++) < names.size();) {
      const std::string& k = names[ni];
      const std::string prefix = k.substr(0, k.size() - 7);
      const bool isq = k.size() > 7 && k.compare(k.size() - 7, 7, ".weight") == 0 && q.t.count(prefix + ".scales");
      auto it = src.t.find(k);
      std::string msg;
      if (it == src.t.end()) { missing++; msg = "MISSING in source: " + k; }
      else if (isq) {
        quantised++;
        int bits, gs;
        spec(prefix, bits, gs);
        const TensorInfo& sw = it->second;
        if (sw.dtype != "BF16" || sw.shape.empty()) { diff++; msg = "DIFF " + k + ": source is " + sw.dtype; }
        else {
          const int64_t K = sw.shape.back(), rows = (int64_t)(sw.nbytes / 2 / K);
          auto w = read_all(src, sw);
          std::vector<uint8_t> mq((size_t)rows * K * bits / 8);
          std::vector<uint16_t> ms((size_t)rows * (K / gs)), mb(ms.size());
          affine_quantize_bf16((const uint16_t*)w.data(), rows, (int)K, bits, gs, mq.data(), ms.data(), mb.data());
          auto rq = read_all(q, q.t.at(k)), rs = read_all(q, q.t.at(prefix + ".scales")), rb = read_all(q, q.t.at(prefix + ".biases"));
          size_t dc = 0, ds = 0, db = 0;
          if (rq.size() != mq.size() || rs.size() != ms.size() * 2) { diff++; msg = "DIFF " + k + ": sizes"; }
          else {
            for (size_t i = 0; i < mq.size(); i++) dc += mq[i] != rq[i];
            for (size_t i = 0; i < ms.size(); i++) { ds += ms[i] != ((uint16_t*)rs.data())[i]; db += mb[i] != ((uint16_t*)rb.data())[i]; }
            if (dc || ds || db) {
              diff++;
              char b[256];
              snprintf(b, sizeof b, "DIFF %s (%d-bit g%d): code bytes %zu / %zu, scales %zu, biases %zu", k.c_str(), bits, gs, dc,
                       mq.size(), ds, db);
              msg = b;
            } else same++;
          }
          bytes += w.size();
        }
      } else {
        auto a = read_all(src, it->second), b = read_all(q, q.t.at(k));
        if (sz.adds_one(k) && it->second.dtype == "BF16") bf16_plus_one((uint16_t*)a.data(), a.size() / 2);
        if (a == b && it->second.dtype == q.t.at(k).dtype) same++;
        else { diff++; msg = "DIFF " + k + " (unquantised " + it->second.dtype + " vs " + q.t.at(k).dtype + ")"; }
        bytes += a.size();
      }
      if (!msg.empty()) { std::lock_guard<std::mutex> l(mu); printf("%s\n", msg.c_str()); fflush(stdout); }
    }
  };
  std::vector<std::thread> th;
  for (int i = 0; i < threads; i++) th.emplace_back(work);
  for (auto& t : th) t.join();
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  printf("convert_check: %zu tensors (%d quantised): %d SAME, %d DIFF, %d missing in source; %.1f GiB of source in %.1f s (%.2f GiB/s)\n",
         names.size(), quantised.load(), same.load(), diff.load(), missing.load(), bytes / 1073741824.0, s, bytes / 1073741824.0 / s);
  return diff || missing ? 1 : 0;
}
