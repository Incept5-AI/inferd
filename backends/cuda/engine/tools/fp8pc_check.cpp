// Host-only checks for load-time conversion (sparkload lane, 29 Nov 2026). No GPU, no CUDA:
//   g++ -O3 -std=c++17 -ffp-contract=off -pthread -Isrc tools/fp8pc_check.cpp src/formats/vckpt.cpp -o build/fp8pc_check
// (build.sh fp8pc_check does the same).
//   fp8pc_check compare <src> <ref dir|file> [regex]   every tensor of ref vs the virtual checkpoint of src, bytes
//   fp8pc_check convert <src>                          convert every tensor (timing; describe line)
//   fp8pc_check write <src> <out dir>                  the converted checkpoint as one model.safetensors (sorted names)
//   fp8pc_check rows <file.gguf> <tensor> <r0> <n> <out.f32>   raw GGUF dequant (fp32) of rows, for gguf-py compares
//   fp8pc_check vt <src> <tensor> <out.bin>            one converted tensor's bytes
// <src> is anything Model::load accepts: an HF dir (sharded safetensors), a .gguf, or an own-layout dir.
#include <sys/stat.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <regex>
#include <string>

#include "formats/gguf.h"
#include "formats/vckpt.h"

using namespace fmt;

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::string dir_of(const std::string& p) {
  struct stat st;
  if (stat(p.c_str(), &st) == 0 && !S_ISDIR(st.st_mode) && p.size() > 12 && p.substr(p.size() - 12) == ".safetensors")
    return p.substr(0, p.rfind('/'));
  return p;
}

static int cmd_compare(const std::string& srcp, const std::string& refp, const std::string& re) {
  VCkpt src, ref;
  double t0 = now();
  src.open(srcp);
  ref.open(dir_of(refp));
  fprintf(stderr, "src: %s\nref: %s\n", src.describe().c_str(), ref.describe().c_str());
  std::regex rx(re.empty() ? "." : re);
  long n = 0, same = 0, missing = 0, shape_bad = 0, w_bad = 0, s_bad = 0, o_bad = 0;
  long long codes = 0, codes_diff = 0, scales = 0, scales_diff = 0;
  int max_code_step = 0;
  for (auto& name : ref.names()) {
    if (!std::regex_search(name, rx)) continue;
    n++;
    if (!src.has(name)) {
      if (missing < 10) printf("MISSING %s\n", name.c_str());
      missing++;
      continue;
    }
    const VT& a = ref.get(name);
    std::vector<uint8_t> abuf(a.data, a.data + a.bytes);  // ref's buffer may be evicted by src's get (separate LRUs, but be safe)
    const std::string adt = a.dtype;
    auto ash = a.shape;
    ref.release(name);
    const VT& b = src.get(name);
    src.release(name);
    int64_t na = 1, nb = 1;
    for (auto d : ash) na *= d;
    for (auto d : b.shape) nb *= d;
    if (adt != b.dtype || na != nb || abuf.size() != b.bytes) {
      printf("SHAPE %s ref %s %lld src %s %lld\n", name.c_str(), adt.c_str(), (long long)na, b.dtype.c_str(), (long long)nb);
      shape_bad++;
      continue;
    }
    if (!memcmp(abuf.data(), b.data, b.bytes)) {
      same++;
      if (adt == "F8_E4M3") codes += b.bytes;
      else if (name.size() > 13 && name.substr(name.size() - 13) == ".weight_scale") scales += b.bytes / 2;
      continue;
    }
    if (adt == "F8_E4M3") {
      long long d = 0;
      for (size_t i = 0; i < b.bytes; i++)
        if (abuf[i] != b.data[i]) {
          d++;
          // distance in representable steps: e4m3 codes are monotone in magnitude within a sign
          int x = abuf[i] & 0x7f, y = b.data[i] & 0x7f;
          int st = (abuf[i] ^ b.data[i]) & 0x80 ? x + y : std::abs(x - y);
          max_code_step = std::max(max_code_step, st);
        }
      codes += b.bytes;
      codes_diff += d;
      w_bad++;
      if (w_bad <= 20) printf("DIFF %s: %lld of %zu codes\n", name.c_str(), d, b.bytes);
    } else if (name.size() > 13 && name.substr(name.size() - 13) == ".weight_scale") {
      long long d = 0;
      for (size_t i = 0; i < b.bytes / 2; i++) d += memcmp(&abuf[2 * i], b.data + 2 * i, 2) != 0;
      scales += b.bytes / 2;
      scales_diff += d;
      s_bad++;
      if (s_bad <= 20) printf("DIFF %s: %lld of %zu scales\n", name.c_str(), d, b.bytes / 2);
    } else {
      long long d = 0;
      size_t es = adt == "BF16" || adt == "F16" ? 2 : adt == "F32" ? 4 : 1;
      for (size_t i = 0; i < b.bytes / es; i++) d += memcmp(&abuf[es * i], b.data + es * i, es) != 0;
      o_bad++;
      if (o_bad <= 20) printf("DIFF %s (%s): %lld of %zu values\n", name.c_str(), adt.c_str(), d, b.bytes / es);
    }
  }
  double cs, cg;
  src.stats(cs, cg);
  printf("compared %ld tensors: %ld byte-identical, %ld missing in src, %ld dtype/shape mismatches, %ld FP8 weights differ "
         "(%lld of %lld codes, max %d steps), %ld scales differ (%lld of %lld), %ld other tensors differ\n",
         n, same, missing, shape_bad, w_bad, codes_diff, codes, max_code_step, s_bad, scales_diff, scales, o_bad);
  printf("time %.1f s (src conversion %.1f s, %.2f GB FP8)\n", now() - t0, cs, cg);
  return (missing || shape_bad || w_bad || s_bad || o_bad) ? 1 : 0;
}

// fp32 values of a tensor; an FP8 `.weight` is decoded with its `.weight_scale` rows
static std::vector<float> decode(VCkpt& c, const std::string& name) {
  const VT& v = c.get(name);
  std::vector<float> f;
  if (name.size() > 7 && name.substr(name.size() - 7) == "_weight" && c.has(name + "_scale")) {  // Inkling experts
    std::vector<uint8_t> q(v.data, v.data + v.bytes);
    const VT& sv = c.get(name + "_scale");
    std::vector<uint8_t> sc(sv.data, sv.data + sv.bytes);
    static const float lv[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    if (v.dtype == "F8_E4M3") {  // MXFP8: e4m3 x 2^(s - 127) per 32
      f.resize(q.size());
      for (size_t i = 0; i < f.size(); i++) f[i] = std::ldexp(e4m3_f(q[i]), (int)sc[i / 32] - 127);
    } else {  // NVFP4 (amax / denominator per expert): e2m1 x e4m3 block scale x amax[e] / den
      std::vector<float> am(v.shape[0]);
      memcpy(am.data(), c.get(name + "_amax").data, am.size() * 4);
      float den;
      memcpy(&den, c.get(name + "_outer_scale_denominator").data, 4);
      f.resize(q.size() * 2);
      const size_t per = f.size() / v.shape[0];
      for (size_t i = 0; i < f.size(); i++) {
        const uint8_t n = (q[i / 2] >> ((i & 1) * 4)) & 15;
        f[i] = (n & 8 ? -lv[n & 7] : lv[n & 7]) * e4m3_f(sc[i / 16]) * (am[i / per] / den);
      }
    }
    return f;
  }
  if (name.size() > 14 && name.substr(name.size() - 14) == ".weight_packed") {  // NVFP4
    std::vector<uint8_t> q(v.data, v.data + v.bytes);
    const std::string bs = name.substr(0, name.size() - 14);
    const VT& sv = c.get(bs + ".weight_scale");
    std::vector<uint8_t> sc(sv.data, sv.data + sv.bytes);
    float gs;
    memcpy(&gs, c.get(bs + ".weight_global_scale").data, 4);
    static const float lv[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    f.resize(q.size() * 2);
    for (size_t i = 0; i < f.size(); i++) {
      const uint8_t n = (q[i / 2] >> ((i & 1) * 4)) & 15;
      f[i] = (n & 8 ? -lv[n & 7] : lv[n & 7]) * e4m3_f(sc[i / 16]) / gs;
    }
    return f;
  }
  if (v.dtype == "F8_E4M3") {
    std::vector<uint8_t> q(v.data, v.data + v.bytes);
    const int64_t N = v.shape[0], K = (int64_t)(v.bytes / N);
    const std::string sn = name.substr(0, name.size() - 7) + ".weight_scale";
    std::vector<float> s(N, 1.f);
    if (c.has(sn)) { const VT& sv = c.get(sn); for (int64_t r = 0; r < N; r++) s[r] = bf16_f(((const uint16_t*)sv.data)[r]); }
    f.resize(q.size());
    for (int64_t r = 0; r < N; r++) for (int64_t k = 0; k < K; k++) f[r * K + k] = e4m3_f(q[r * K + k]) * s[r];
  } else if (v.dtype == "BF16") {
    f.resize(v.bytes / 2);
    for (size_t i = 0; i < f.size(); i++) f[i] = bf16_f(((const uint16_t*)v.data)[i]);
  } else if (v.dtype == "F32") {
    f.resize(v.bytes / 4);
    memcpy(f.data(), v.data, v.bytes);
  }
  return f;
}

// relative L2 error and max abs error of src vs ref per tensor (scales are folded into their weights)
static int cmd_close(const std::string& srcp, const std::string& refp, const std::string& re) {
  VCkpt src, ref;
  src.open(srcp);
  if (getenv("REF_CONV_MLP")) setenv("CONV_MLP", getenv("REF_CONV_MLP"), 1);  // the reference's own conversion options
  ref.open(dir_of(refp));
  fprintf(stderr, "src: %s\nref: %s\n", src.describe().c_str(), ref.describe().c_str());
  std::regex rx(re.empty() ? "." : re);
  double worst = 0;
  std::string wn;
  for (auto& name : ref.names()) {
    if (!std::regex_search(name, rx) || name.find("_scale") != std::string::npos || name.find("_amax") != std::string::npos) continue;
    std::string sname = name;  // an FP8 .weight in ref may be NVFP4 (.weight_packed) in src, and the other way round
    if (!src.has(sname) && name.size() > 7 && name.substr(name.size() - 7) == ".weight") sname = name.substr(0, name.size() - 7) + ".weight_packed";
    if (!src.has(sname) && name.size() > 14 && name.substr(name.size() - 14) == ".weight_packed") sname = name.substr(0, name.size() - 14) + ".weight";
    if (!src.has(sname)) { printf("MISSING %s\n", name.c_str()); continue; }
    auto b = decode(ref, name), a = decode(src, sname);
    if (a.size() != b.size()) { printf("SIZE %s %zu %zu\n", name.c_str(), a.size(), b.size()); continue; }
    double num = 0, den = 0, mx = 0;
    long eq = 0;
    for (size_t i = 0; i < a.size(); i++) {
      const double d = (double)a[i] - b[i];
      num += d * d; den += (double)b[i] * b[i]; mx = std::max(mx, std::fabs(d)); eq += a[i] == b[i];
    }
    const double rel = den > 0 ? std::sqrt(num / den) : std::sqrt(num);
    if (rel > worst) { worst = rel; wn = name; }
    printf("%-80s rel %.5f  max %.3g  equal %.1f%%\n", name.c_str(), rel, mx, 100.0 * eq / std::max<size_t>(1, a.size()));
  }
  printf("worst rel %.5f (%s)\n", worst, wn.c_str());
  return 0;
}

static int cmd_convert(const std::string& srcp) {
  VCkpt src;
  double t0 = now();
  src.open(srcp);
  fprintf(stderr, "%s\n", src.describe().c_str());
  double t1 = now();
  size_t bytes = 0;
  uint64_t total = 1469598103934665603ull;  // FNV-1a over (name, bytes) of every tensor, in load order
  const bool hash = getenv("HASH") && atoi(getenv("HASH"));
  for (auto& n : src.names()) {
    const VT& v = src.get(n);
    bytes += v.bytes;
    if (!hash) continue;
    uint64_t h = 1469598103934665603ull;
    for (char c : n) h = (h ^ (uint8_t)c) * 1099511628211ull;
    // 8 bytes at a time (the tail bytewise): a fast, platform-independent content hash
    size_t i = 0;
    for (; i + 8 <= v.bytes; i += 8) { uint64_t w; memcpy(&w, v.data + i, 8); h = (h ^ w) * 1099511628211ull; }
    for (; i < v.bytes; i++) h = (h ^ v.data[i]) * 1099511628211ull;
    if (getenv("HASH_EACH")) printf("%016llx %s\n", (unsigned long long)h, n.c_str());
    total = (total ^ h) * 1099511628211ull;
    src.release(n);
  }
  if (hash) printf("hash %016llx over %zu tensors\n", (unsigned long long)total, src.names().size());
  double cs, cg;
  src.stats(cs, cg);
  printf("open %.2f s, all tensors %.2f s (%.2f GB; conversion %.1f s, %.2f GB FP8)\n", t1 - t0, now() - t1, bytes / 1e9, cs, cg);
  return 0;
}

static int cmd_write(const std::string& srcp, const std::string& out) {
  VCkpt src;
  src.open(srcp);
  fprintf(stderr, "%s\n", src.describe().c_str());
  auto names = src.names();
  std::sort(names.begin(), names.end());
  std::string h = "{";
  size_t off = 0;
  for (auto& n : names) {
    const VT& v = src.info(n);
    std::string sh;
    for (size_t i = 0; i < v.shape.size(); i++) sh += (i ? "," : "") + std::to_string(v.shape[i]);
    h += "\"" + n + "\":{\"dtype\":\"" + v.dtype + "\",\"shape\":[" + sh + "],\"data_offsets\":[" + std::to_string(off) + "," +
         std::to_string(off + v.bytes) + "]},";
    off += v.bytes;
  }
  h += "\"__metadata__\":{\"format\":\"pt\",\"converted_by\":\"inferd-spark fp8pc_check write (" + src.kind() + ")\"}}";
  while (h.size() % 8) h += ' ';
  mkdir(out.c_str(), 0755);
  std::string tmp = out + "/model.safetensors.part";
  FILE* f = fopen(tmp.c_str(), "wb");
  if (!f) { perror(tmp.c_str()); return 1; }
  uint64_t hl = h.size();
  fwrite(&hl, 8, 1, f);
  fwrite(h.data(), 1, h.size(), f);
  for (auto& n : names) {
    const VT& v = src.get(n);
    if (fwrite(v.data, 1, v.bytes, f) != v.bytes) { perror("write"); return 1; }
  }
  fclose(f);
  rename(tmp.c_str(), (out + "/model.safetensors").c_str());
  printf("wrote %zu tensors, %.2f GB\n", names.size(), off / 1e9);
  return 0;
}

static int cmd_rows(const std::string& file, const std::string& name, long r0, long n, const std::string& out) {
  GgufFile g(file);
  const GgufTensor& t = g.get(name);
  std::vector<float> v((size_t)t.K());
  FILE* f = fopen(out.c_str(), "wb");
  for (long r = r0; r < r0 + n && r < t.rows(); r++) {
    g.row(t, r, v.data());
    fwrite(v.data(), 4, v.size(), f);
  }
  fclose(f);
  printf("%s %s [%lld x %lld] rows %ld..%ld\n", name.c_str(), gguf::type_info(t.type).name, (long long)t.rows(),
         (long long)t.K(), r0, r0 + n);
  return 0;
}

static int cmd_vt(const std::string& srcp, const std::string& name, const std::string& out) {
  VCkpt src;
  src.open(srcp);
  const VT& v = src.get(name);
  FILE* f = fopen(out.c_str(), "wb");
  fwrite(v.data, 1, v.bytes, f);
  fclose(f);
  std::string sh;
  for (auto d : v.shape) sh += std::to_string(d) + " ";
  printf("%s %s [%s] %zu bytes\n", name.c_str(), v.dtype.c_str(), sh.c_str(), v.bytes);
  return 0;
}

static int cmd_list(const std::string& srcp) {  // names, dtypes, shapes (no conversion)
  VCkpt src;
  src.open(srcp);
  fprintf(stderr, "%s\n", src.describe().c_str());
  for (auto& n : src.names()) {
    const VT& v = src.info(n);
    std::string sh;
    for (size_t i = 0; i < v.shape.size(); i++) sh += (i ? "," : "") + std::to_string(v.shape[i]);
    printf("%s %s [%s]\n", n.c_str(), v.dtype.c_str(), sh.c_str());
  }
  return 0;
}

int main(int argc, char** argv) {
  std::string c = argc > 1 ? argv[1] : "";
  if (c == "list" && argc >= 3) return cmd_list(argv[2]);
  if (c == "compare" && argc >= 4) return cmd_compare(argv[2], argv[3], argc > 4 ? argv[4] : "");
  if (c == "close" && argc >= 4) return cmd_close(argv[2], argv[3], argc > 4 ? argv[4] : "");
  if (c == "convert" && argc >= 3) return cmd_convert(argv[2]);
  if (c == "write" && argc >= 4) return cmd_write(argv[2], argv[3]);
  if (c == "rows" && argc >= 7) return cmd_rows(argv[2], argv[3], atol(argv[4]), atol(argv[5]), argv[6]);
  if (c == "vt" && argc >= 5) return cmd_vt(argv[2], argv[3], argv[4]);
  fprintf(stderr, "usage: fp8pc_check compare <src> <ref> [regex] | convert <src> | write <src> <out> | rows <gguf> <t> <r0> <n> <out> | vt <src> <t> <out>\n");
  return 2;
}
