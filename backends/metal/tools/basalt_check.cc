// Basalt pack reader check (lane basalt, 17 Dec 2026): every canonical tensor the reader (formats/basalt.h through
// GgufQwen4Source) produces, against a Qwen4 reference in Hugging Face layout whose non-expert tensors are Qwen's bf16
// (nvidia/Qwen4-35B-A3B-NVFP4 or RadixArk's: Qwen's bf16 for everything but the experts and the FP8 n-gram table).
// Host-only (no Metal, no model load):
//   build/basalt_check <pack.basalt> <reference HF dir> [--experts L,L,...] [--ple N]
// Per tensor of the same canonical name: shape, the number of values bit-equal in bf16, the relative RMS difference and
// the cosine. A bf16 / F32 tensor of the pack must come out exact (it is Qwen's bf16 after the GGUF transforms and their
// inverses); an int8 / FP8 row tensor at its quantisation error (rel. RMS ~1e-2), never with a wrong layout (cosine
// well below 1). The int8 rows are also written through affine_direct and decoded as the GPU does (scale x q + bias), and
// must equal bf16(s) x c. Routed experts: the repacked type-100 rows decoded (nvfp4::packed_value) against the pack's
// ggml blocks decoded independently here (must be exact), and against the reference's NVFP4 experts (two roundings of
// the same bf16 weights: cosine ~0.99). The n-gram table: N random rows of the IQ4_NL table against the reference's.
// Exit 1 on any exactness failure or any cosine under 0.98.
#include <cmath>
#include <cstdio>
#include <random>
#include <string>
#include <vector>
#include "formats/source.h"
#include "formats/convert.h"
#include "formats/qwen4_hf.h"
#include "formats/gguf_qwen4.h"

using namespace formats;

struct Cmp { size_t n = 0, eq = 0; double se = 0, sr = 0, dot = 0, sa = 0; };
static Cmp cmp(const float* a, const float* r, size_t n) {
  Cmp c;
  c.n = n;
  for (size_t i = 0; i < n; i++) {
    const double x = a[i], y = r[i];
    c.eq += f_bf16(a[i]) == f_bf16(r[i]);
    c.se += (x - y) * (x - y); c.sr += y * y; c.dot += x * y; c.sa += x * x;
  }
  return c;
}
static double rel(const Cmp& c) { return c.sr > 0 ? std::sqrt(c.se / c.sr) : std::sqrt(c.se); }
static double cosv(const Cmp& c) { return c.sa > 0 && c.sr > 0 ? c.dot / std::sqrt(c.sa * c.sr) : (c.se == 0 ? 1 : 0); }
static std::vector<float> bf_to_f(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); i++) f[i] = bf16_f(v[i]);
  return f;
}

int main(int argc, char** argv) {
  if (argc < 3) { fprintf(stderr, "usage: basalt_check <pack.basalt> <reference HF dir> [--experts L,...] [--ple N]\n"); return 2; }
  std::vector<int> exl = {0, 17, 39};
  int ple_n = 4096;
  for (int i = 3; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--experts" && i + 1 < argc) { exl.clear(); std::string s = argv[++i]; size_t p = 0; while (p < s.size()) { exl.push_back(atoi(s.c_str() + p)); p = s.find(',', p); if (p == std::string::npos) break; p++; } }
    else if (a == "--ple" && i + 1 < argc) ple_n = atoi(argv[++i]);
    else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
  }
  GgufQwen4Source pk(argv[1]);
  if (!pk.basalt) { fprintf(stderr, "%s is not a Basalt pack\n", argv[1]); return 2; }
  const BasaltShard& sh = *pk.pack();
  auto hf = std::make_unique<Qwen4HfSource>(argv[2]);
  const Qwen4HfSource* hfp = hf.get();
  ConvertedSource ref(std::move(hf), NameMap::mlx(), Sanitize::hf_qwen4(), 0, 64);
  int fails = 0, n_ok = 0, n_missing = 0;
  printf("%-72s %-10s %12s %10s %9s  %s\n", "canonical tensor", "pack type", "values", "bf16-equal", "rel.rms", "cosine");
  for (auto& [name, ti] : pk.t) {
    if (ti.dtype == "I64") continue;
    auto it = ref.t.find(name);
    if (it == ref.t.end()) { printf("%-72s not in the reference\n", name.c_str()); n_missing++; continue; }
    if (it->second.shape != ti.shape || it->second.dtype != "BF16" && it->second.dtype != "F32") {
      std::string a, b;
      for (auto d : ti.shape) a += std::to_string(d) + ",";
      for (auto d : it->second.shape) b += std::to_string(d) + ",";
      printf("%-72s SHAPE pack [%s] ref [%s] %s\n", name.c_str(), a.c_str(), b.c_str(), it->second.dtype.c_str());
      fails++;
      continue;
    }
    const auto& mp = pk.m.at(pk.by_fd.at(ti.fd));
    const uint32_t ty = sh.gtype.at(mp.parts[0].src);
    std::vector<uint16_t> a(ti.nbytes / 2);
    pk.read(ti, a.data());
    std::vector<float> r;
    if (it->second.dtype == "BF16") { std::vector<uint16_t> rb(it->second.nbytes / 2); ref.read(it->second, rb.data()); r = bf_to_f(rb); }
    else { r.resize(it->second.nbytes / 4); ref.read(it->second, r.data()); }
    const auto af = bf_to_f(a);
    const Cmp c = cmp(af.data(), r.data(), af.size());
    const bool rowq = ty == basalt::kI8Row || ty == basalt::kF8Row;
    // the pack's own roundings of Qwen's bf16 (Q8_0 embedding, F16 PLE conv): judged like the row types (layout only)
    const bool packq = ty == gguf::Q8_0 || ty == gguf::F16;
    const bool exact_needed = !rowq && !packq;
    const bool bad = (exact_needed && c.eq != c.n) || cosv(c) < 0.98;
    printf("%-72s %-10s %12zu %10zu %9.2e  %.6f%s\n", name.c_str(), gguf::type_info(ty).name, c.n, c.eq, rel(c), cosv(c), bad ? "  FAIL" : "");
    fails += bad;
    n_ok += !bad;
    if (ty == basalt::kI8Row && ti.shape.size() == 2 && ti.shape[1] % 64 == 0) {  // affine_direct decodes to bf16(s) x c
      const int64_t N = ti.shape[0], K = ti.shape[1], G = K / 64;
      std::vector<uint8_t> q((size_t)N * K);
      std::vector<uint16_t> s((size_t)N * G), b((size_t)N * G);
      if (!pk.affine_direct(ti, 8, 64, q.data(), s.data(), b.data())) { printf("  affine_direct refused %s  FAIL\n", name.c_str()); fails++; continue; }
      size_t off = 0;
      double worst = 0;
      for (int64_t n = 0; n < N; n++)
        for (int64_t k = 0; k < K; k++) {
          const float v = bf16_f(s[n * G + k / 64]) * (float)q[(size_t)n * K + k] + bf16_f(b[n * G + k / 64]);
          const float want = af[(size_t)n * K + k];  // bf16(c x s): equal to within one bf16 rounding of s
          const double e = std::fabs((double)v - want) / std::max(1e-30, std::fabs((double)want));
          if (want != 0) worst = std::max(worst, e);
          off += want == 0 && v != 0;
        }
      const bool ab = worst > 1.0 / 128 || off;
      printf("  affine_direct %s: worst relative %.2e vs the bf16 read%s\n", name.c_str(), worst, ab ? "  FAIL" : "");
      fails += ab;
    }
  }
  // ---- routed experts
  for (int l : exl) {
    const std::string sw = "model.layers." + std::to_string(l) + ".mlp.switch_mlp.";
    for (const char* role : {"gate_proj", "up_proj", "down_proj"}) {
      const std::string c = sw + role + ".weight";
      if (!pk.native_has(c) || !hfp->native_has(c)) { printf("%s: not native in both  FAIL\n", c.c_str()); fails++; continue; }
      const auto st = pk.native_stack({c});
      const auto rt = hfp->native_stack({c});
      if (st.E != rt.E || st.N != rt.N || st.K != rt.K || st.rb != rt.rb) { printf("%s: stack shapes differ  FAIL\n", c.c_str()); fails++; continue; }
      std::vector<uint8_t> a(pk.native_bytes(st)), b(hfp->native_bytes(rt));
      pk.native_read(st, a.data(), a.size());
      hfp->native_read(rt, b.data(), b.size());
      // the pack's own blocks, decoded independently (ggml NVFP4: qs[8 s + j] low = value 16 s + j, high = 16 s + j + 8)
      const auto& er = sh.expert_role.at(pk.native_src.at(c));
      const auto& L = sh.layers.at(er.first);
      const int64_t K = st.K, N = st.N;
      const size_t brb = (size_t)K / 64 * 36, rbH = (size_t)sh.H / 64 * 36;
      const size_t role_off = er.second == 0 ? 0 : er.second == 1 ? (size_t)sh.FF * rbH : 2 * (size_t)sh.FF * rbH;
      const size_t tail = 2 * (size_t)sh.FF * rbH + (size_t)sh.H * ((size_t)sh.FF / 64 * 36);
      std::vector<uint8_t> blob(L.blob);
      size_t wrong = 0;
      Cmp vr;
      for (int e = 0; e < st.E; e += (e < 4 ? 1 : 37)) {
        if (!SafetensorsSource::pread_all(sh.fd, blob.data(), blob.size(), L.off + (size_t)e * L.blob)) return 3;
        float s2;
        memcpy(&s2, blob.data() + tail + 4 * er.second, 4);
        std::vector<float> pv((size_t)N * K), rv((size_t)N * K);
        for (int64_t n = 0; n < N; n++) {
          const uint8_t* row = blob.data() + role_off + n * brb;
          const uint8_t* ar = a.data() + ((size_t)e * N + n) * st.rb;
          const uint8_t* br = b.data() + ((size_t)e * N + n) * rt.rb;
          for (int64_t j = 0; j < K; j++) {
            const uint8_t* blk = row + (j / 64) * 36;
            const int v = (int)(j % 64), s = v / 16, tt = v % 16;
            const uint8_t qb = blk[4 + 8 * s + (tt & 7)];
            const int code = tt < 8 ? (qb & 15) : (qb >> 4);
            const double want = nvfp4::e2m1(code) * nvfp4::e4m3(blk[s]) * (double)s2;
            const float got = nvfp4::packed_value(ar, j);
            wrong += std::fabs((double)got - want) > 1e-6 * std::fabs(want) + 1e-30;
            pv[(size_t)n * K + j] = got;
            rv[(size_t)n * K + j] = nvfp4::packed_value(br, j);
          }
        }
        const Cmp cc = cmp(pv.data(), rv.data(), pv.size());
        vr.n += cc.n; vr.se += cc.se; vr.sr += cc.sr; vr.dot += cc.dot; vr.sa += cc.sa;
      }
      const bool bad = wrong || cosv(vr) < 0.98;
      printf("%-60s experts: repack %zu wrong of the checked values; vs reference NVFP4 rel.rms %.3f cosine %.5f%s\n", c.c_str(), wrong,
             rel(vr), cosv(vr), bad ? "  FAIL" : "");
      fails += bad;
    }
  }
  // ---- the n-gram table: random rows, IQ4_NL (pack) vs FP8 (reference)
  if (ple_n > 0) {
    GgufQwen4Source::NgramIq4 f;
    std::string pfx;
    for (auto& [k, v] : hfp->ng_fp8) pfx = k;
    const auto* rf = hfp->ngram_fp8(pfx);
    if (!pk.ngram_iq4(pfx, f) || !rf) { printf("n-gram table: not native in both (%s)  FAIL\n", pfx.c_str()); fails++; }
    else {
      bool same = f.sizes == rf->sizes && f.offs == rf->offs && f.W == rf->W;
      std::mt19937_64 rng(7);
      Cmp tot;
      const size_t rb = (size_t)f.W / 32 * 18;
      std::vector<uint8_t> row(rb), rrow((size_t)rf->W);
      std::vector<float> a((size_t)f.W), r((size_t)f.W);
      for (int i = 0; i < ple_n; i++) {
        const int64_t id = (int64_t)(rng() % (uint64_t)f.rows);
        if (!SafetensorsSource::pread_all(f.fd, row.data(), rb, f.off + (uint64_t)id * rb)) return 3;
        const TensorInfo& s = rf->shards[(size_t)(id / rf->R)];
        if (!SafetensorsSource::pread_all(s.fd, rrow.data(), rrow.size(), s.off + (uint64_t)(id % rf->R) * rf->W)) return 3;
        gguf::dequant(gguf::IQ4_NL, row.data(), (size_t)f.W, a.data());
        for (int64_t d = 0; d < f.W; d++) r[d] = (float)nvfp4::e4m3(rrow[d]) * rf->scale;
        const Cmp cc = cmp(a.data(), r.data(), a.size());
        tot.n += cc.n; tot.se += cc.se; tot.sr += cc.sr; tot.dot += cc.dot; tot.sa += cc.sa;
      }
      const bool bad = !same || cosv(tot) < 0.98;
      printf("n-gram table (%lld rows x %lld, IQ4_NL) vs reference FP8: heads %s; %d random rows rel.rms %.3f cosine %.5f%s\n",
             (long long)f.rows, (long long)f.W, same ? "equal" : "DIFFER", ple_n, rel(tot), cosv(tot), bad ? "  FAIL" : "");
      fails += bad;
    }
  }
  printf("basalt_check: %d tensors compared ok, %d not in the reference, %d FAIL\n", n_ok, n_missing, fails);
  return fails ? 1 : 0;
}
