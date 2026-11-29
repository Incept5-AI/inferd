// EXL3 kernel test: GPU decode vs the host decoder (bit for bit), GPU linears (skinny, grouped,
// wide) vs an fp64 host dequantization, optionally the host dequantization vs exllamav3's own (a dump from
// tools/ds_ref.py --dump-weight), and GEMV speed.
// usage: ds_exl3_test <exl3 model dir> [prefix ...]   (default: a dense, an expert and the head)
//        env REF=<prefix>:<file.f32>  compare the host dequant of <prefix> with exllamav3's [K][N] fp32 dump
//        env NCOLS (256): columns checked against the host; REPS (200) for the timing
#include <dirent.h>

#include <chrono>
#include <cstring>
#include <random>

#include "../src/ds_exl3.h"
#include "../src/safetensors.h"

static SafeTensors ST;

struct HostLin {
  std::vector<uint32_t> tr;
  std::vector<half> suh, svh;
  int K = 0, N = 0, bits = 0;
};
static HostLin host_lin(const std::string& p) {
  HostLin h;
  const STensor& t = ST.get(p + ".trellis");
  if (t.dtype != "I16" || t.shape.size() != 3) DIE("%s: trellis %s", p.c_str(), t.dtype.c_str());
  h.K = (int)t.shape[0] * 16;
  h.N = (int)t.shape[1] * 16;
  h.bits = (int)t.shape[2] / 16;
  h.tr.resize(t.bytes / 4);
  memcpy(h.tr.data(), t.data, t.bytes);
  const STensor& su = ST.get(p + ".suh");
  const STensor& sv = ST.get(p + ".svh");
  if (su.dtype != "F16" || sv.dtype != "F16") DIE("%s: suh/svh not F16", p.c_str());
  h.suh.resize(h.K);
  h.svh.resize(h.N);
  memcpy(h.suh.data(), su.data, su.bytes);
  memcpy(h.svh.data(), sv.data, sv.bytes);
  if (!ST.has(p + ".mul1")) DIE("%s: not the mul1 codebook", p.c_str());
  return h;
}
template <typename T>
static T* up(const std::vector<T>& v) {
  T* d = dalloc<T>(v.size());
  CK(cudaMemcpy(d, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
  return d;
}
// fp64 W[:, :ncols] from the host decoder (the first ncols / 16 tile columns)
static std::vector<double> host_cols(const HostLin& h, int ncols) {
  const int NT = h.N / 16, nt = ncols / 16, w32 = 8 * h.bits;
  std::vector<uint32_t> sub((size_t)(h.K / 16) * nt * w32);
  for (int tk = 0; tk < h.K / 16; tk++)
    memcpy(&sub[(size_t)tk * nt * w32], &h.tr[(size_t)tk * NT * w32], (size_t)nt * w32 * 4);
  std::vector<double> W((size_t)h.K * ncols);
  x3_host_dequant(sub.data(), h.suh.data(), h.svh.data(), h.K, ncols, h.bits, W.data());
  return W;
}

static void test_one(const std::string& p, cudaStream_t st) {
  HostLin h = host_lin(p);
  const int ncols = std::min(h.N, env_int("NCOLS", 256));
  printf("== %s  K %d N %d bits %d\n", p.c_str(), h.K, h.N, h.bits);
  X3W w;
  w.tr = up(h.tr);
  w.suh = up(h.suh);
  w.svh = up(h.svh);
  w.K = h.K, w.N = h.N, w.bits = h.bits;
  // 1. decode, bit for bit (the first 64 tiles of the first tile row + the last tile)
  {
    std::vector<half> g((size_t)h.K * h.N);
    half* d = dalloc<half>(g.size());
    x3_reconstruct(w, 0, d, st);
    CK(cudaMemcpyAsync(g.data(), d, g.size() * 2, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    long bad = 0, n = 0;
    uint16_t t[256];
    const int NT = h.N / 16, KT = h.K / 16;
    auto check_tile = [&](int tk, int tn) {
      x3_host_decode_tile(&h.tr[((size_t)tk * NT + tn) * 8 * h.bits], h.bits, t);
      for (int r = 0; r < 16; r++)
        for (int c = 0; c < 16; c++) {
          uint16_t gb;
          memcpy(&gb, &g[(size_t)(tk * 16 + r) * h.N + tn * 16 + c], 2);
          bad += gb != t[r * 16 + c];
          n++;
        }
    };
    for (int tn = 0; tn < std::min(NT, 64); tn++) check_tile(0, tn);
    check_tile(KT - 1, NT - 1);
    check_tile(KT / 2, NT / 3);
    printf("  decode: %ld / %ld fp16 values differ from the host decoder\n", bad, n);
    CK(cudaFree(d));
  }
  // 2. linears vs fp64 host on the first ncols columns
  std::vector<double> W = host_cols(h, ncols);
  if (const char* r = getenv("REF")) {
    std::string s = r;
    size_t c = s.find(':');
    if (s.substr(0, c) == p) {
      FILE* f = fopen(s.substr(c + 1).c_str(), "rb");
      if (!f) DIE("open %s", s.c_str());
      std::vector<float> ref((size_t)h.K * h.N);
      if (fread(ref.data(), 4, ref.size(), f) != ref.size()) DIE("short ref file");
      fclose(f);
      double md = 0, mm = 0;
      for (int k = 0; k < h.K; k++)
        for (int n = 0; n < ncols; n++) {
          md = std::max(md, std::fabs(W[(size_t)k * ncols + n] - ref[(size_t)k * h.N + n]));
          mm = std::max(mm, std::fabs((double)ref[(size_t)k * h.N + n]));
        }
      printf("  host dequant vs exllamav3: max |diff| %.3g (max |w| %.3g)\n", md, mm);
    }
  }
  const int MAXM = 160;
  std::mt19937 rng(1);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16> x((size_t)MAXM * h.K);
  for (auto& v : x) v = __float2bfloat16(nd(rng));
  bf16* dx = up(x);
  X3Scratch s;
  s.xh_elems = (size_t)MAXM * h.K;
  s.part_elems = (size_t)std::max(64, MAXM) * h.N * 4;
  s.wq_elems = (size_t)h.K * h.N;
  s.xh = dalloc<half>(s.xh_elems);
  s.part = dalloc<float>(s.part_elems);
  s.wq = dalloc<half>(s.wq_elems);
  s.job = dalloc<X3Job>(1);
  float* dy = dalloc<float>((size_t)MAXM * h.N);
  for (int M : {1, 5, 16, 17, 40, 64, 65, 160}) {
    x3_linear(dx, false, h.K, M, w, dy, true, h.N, false, s, st);
    std::vector<float> y((size_t)M * h.N);
    CK(cudaMemcpyAsync(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    double num = 0, den = 0, worst = 0;
    for (int m = 0; m < M; m++)
      for (int n = 0; n < ncols; n++) {
        double r = 0;
        for (int k = 0; k < h.K; k++) r += (double)__bfloat162float(x[(size_t)m * h.K + k]) * W[(size_t)k * ncols + n];
        const double d = y[(size_t)m * h.N + n] - r;
        num += d * d, den += r * r;
        worst = std::max(worst, std::fabs(d) / (std::fabs(r) + 1e-3));
      }
    printf("  M %3d (%s, ksplit %d): rel L2 err %.2e\n", M, M <= 64 ? "skinny" : "wide", x3_pick_ksplit(M, w),
           std::sqrt(num / den));
  }
  // 3. timing: one row (decode GEMV)
  const int reps = env_int("REPS", 200);
  cudaEvent_t a, b;
  CK(cudaEventCreate(&a));
  CK(cudaEventCreate(&b));
  for (int M : {1, 8, 32}) {
    x3_linear(dx, false, h.K, M, w, dy, true, h.N, false, s, st);
    CK(cudaEventRecord(a, st));
    for (int i = 0; i < reps; i++) x3_linear(dx, false, h.K, M, w, dy, true, h.N, false, s, st);
    CK(cudaEventRecord(b, st));
    CK(cudaEventSynchronize(b));
    float ms;
    CK(cudaEventElapsedTime(&ms, a, b));
    const double us = 1000.0 * ms / reps, gb = h.tr.size() * 4.0 / 1e9;
    printf("  M %2d: %8.1f us  %6.1f GB/s of trellis\n", M, us, gb / (us * 1e-6));
  }
}

// Grouped path: n experts of one layer's w1 in one buffer, rows spread over them, vs dense per-expert results.
static void test_grouped(int layer, int n, cudaStream_t st) {
  std::vector<HostLin> hs;
  for (int e = 0; e < n; e++) hs.push_back(host_lin("layers." + std::to_string(layer) + ".ffn.experts." + std::to_string(e) + ".w1"));
  const int K = hs[0].K, N = hs[0].N, bits = hs[0].bits;
  X3W w;
  w.K = K, w.N = N, w.bits = bits, w.E = n;
  std::vector<uint32_t> tr;
  std::vector<half> su, sv;
  for (auto& h : hs) {
    tr.insert(tr.end(), h.tr.begin(), h.tr.end());
    su.insert(su.end(), h.suh.begin(), h.suh.end());
    sv.insert(sv.end(), h.svh.begin(), h.svh.end());
  }
  w.tr = up(tr), w.suh = up(su), w.svh = up(sv);
  // rows: expert e gets 1 + 7e rows (0 for the last one, to exercise empty jobs)
  std::vector<int> row_e;
  std::vector<X3Job> jobs;
  for (int e = 0; e < n; e++) {
    const int r = e == n - 1 ? 0 : 1 + 7 * e;
    if (r) jobs.push_back({e, (int)row_e.size(), r});
    for (int i = 0; i < r; i++) row_e.push_back(e);
  }
  const int M = (int)row_e.size();
  std::mt19937 rng(2);
  std::normal_distribution<float> nd(0.f, 1.f);
  std::vector<bf16> x((size_t)M * K);
  for (auto& v : x) v = __float2bfloat16(nd(rng));
  bf16* dx = up(x);
  int* de = up(row_e);
  X3Job* dj = up(jobs);
  int nj = (int)jobs.size();
  int* dnj = up(std::vector<int>{nj});
  half* xh = dalloc<half>((size_t)M * K);
  const int ks = 2;
  float* part = dalloc<float>((size_t)ks * M * N);
  float* y = dalloc<float>((size_t)M * N);
  x3_had_in(dx, false, K, M, w, xh, st, nullptr, de);
  const int ksa = x3_mm(xh, w, dj, dnj, n, 64, part, (size_t)M * N, ks, st);
  x3_had_out(part, (size_t)M * N, ksa, M, w, y, true, N, false, st, nullptr, de);
  std::vector<float> gy((size_t)M * N);
  CK(cudaMemcpyAsync(gy.data(), y, gy.size() * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  const int ncols = 128;
  double num = 0, den = 0;
  for (int e = 0; e < n; e++) {
    std::vector<double> W = host_cols(hs[e], ncols);
    for (int m = 0; m < M; m++) {
      if (row_e[m] != e) continue;
      for (int c = 0; c < ncols; c++) {
        double r = 0;
        for (int k = 0; k < K; k++) r += (double)__bfloat162float(x[(size_t)m * K + k]) * W[(size_t)k * ncols + c];
        const double d = gy[(size_t)m * N + c] - r;
        num += d * d, den += r * r;
      }
    }
  }
  printf("== grouped: layer %d, %d experts (%d bits), %d rows, %d jobs: rel L2 err %.2e\n", layer, n, bits, M, nj,
         std::sqrt(num / den));
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // DIE aborts: keep what was printed when piped through tee
  if (argc < 2) DIE("usage: ds_exl3_test <exl3 model dir> [prefix ...]");
  std::string dir = argv[1];
  DIR* d = opendir(dir.c_str());
  if (!d) DIE("opendir %s", dir.c_str());
  while (dirent* e = readdir(d)) {
    std::string f = e->d_name;
    if (f.size() > 12 && f.substr(f.size() - 12) == ".safetensors") ST.open(dir + "/" + f);
  }
  closedir(d);
  cudaStream_t st;
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  std::vector<std::string> ps;
  for (int i = 2; i < argc; i++) ps.push_back(argv[i]);
  if (ps.empty()) ps = {"layers.0.attn.wq_a", "layers.3.attn.wq_b", "layers.3.attn.wo_b", "layers.20.ffn.experts.5.w2",
                        "layers.3.ffn.experts.7.w1", "layers.2.attn.indexer.wk", "layers.0.attn.wkv", "head"};
  for (auto& p : ps) test_one(p, st);
  test_grouped(3, 6, st);
  test_grouped(19, 4, st);
  return 0;
}
