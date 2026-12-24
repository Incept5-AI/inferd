// gl_attnbench (lane pf082s, 21 Dec 2026): Glimmer prefill attention (k_attn_tc, src/gl_attn_tc.cuh) on synthetic K / V,
// no model load. One sequence, a chunk of M rows ending at context C (positions C - M .. C - 1), the layer either global
// (paged, an identity block table) or sliding (a ring of RING rows, window WIN). Each variant is timed over REPS launches
// after a warm-up; the useful work is the visible (row, key) pairs x H heads x DH x 4 FLOP. Variants also print a checksum
// of the output and the number of output elements that differ from the first variant's (a reorder shows up there).
// usage: gl_attnbench C[,C...] [M=2048] [variants, default all] [REPS=10]
//   variants: g|s <TOK>_<KT>_<ST>[m2]   e.g. g16_64_2 g8_32_2m2 s4_64_2 s16_32_4
#include <climits>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "../src/common.h"
#include "../src/gl_model.h"

using namespace gl;
namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ size_t kvrow(const glk::KvMap& m, int sq, int slot, int key) {  // as gl_model.cu
  if (m.bt) return (size_t)m.bt[(size_t)sq * m.mp + key / KPAGE] * KPAGE + key % KPAGE;
  if (key >= m.thr[sq]) return m.scr0 + (size_t)(m.srow0[sq] + key - m.thr[sq]);
  return (size_t)slot * m.cap + key % m.cap;
}
constexpr int GQ = H / HKV;  // as gl_model.cu
#include "../src/gl_attn_tc.cuh"
__global__ void k_fill(bf16* x, size_t n, uint32_t seed, float sc) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    x[i] = __float2bfloat16(((h & 0xffff) / 32768.f - 1.f) * sc);
  }
}
__global__ void k_fillf(float* x, size_t n, uint32_t seed, float sc) {
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    uint32_t h = (uint32_t)i * 2654435761u ^ seed;
    h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    x[i] = ((h & 0xffff) / 32768.f - 1.f) * sc;
  }
}
}  // namespace

typedef void (*AttnFn)(const float*, const bf16*, const uint8_t*, const uint8_t*, glk::KvMap, int, const int*, const int*,
                       const int*, const int*, bf16*);
struct Var { std::string name; AttnFn fn; int tok, threads; size_t smem; };
static std::vector<Var> all_vars() {
  std::vector<Var> v;
  v.push_back({"16_64_2", k_attn_tc<16, 64, 2>, 16, 512, TC_SMEM});
  v.push_back({"8_64_2", k_attn_tc<8, 64, 2>, 8, 256, TC_SMEM});
  v.push_back({"4_64_2", k_attn_tc<4, 64, 2>, 4, 128, TC_SMEM});
  v.push_back({"16_32_2", k_attn_tc<16, 32, 2>, 16, 512, TC_SMEM / 2});
  v.push_back({"8_32_2", k_attn_tc<8, 32, 2>, 8, 256, TC_SMEM / 2});
  v.push_back({"4_32_2", k_attn_tc<4, 32, 2>, 4, 128, TC_SMEM / 2});
  v.push_back({"16_32_4", k_attn_tc<16, 32, 4>, 16, 512, TC_SMEM});
  v.push_back({"8_32_4", k_attn_tc<8, 32, 4>, 8, 256, TC_SMEM});
  v.push_back({"4_32_4", k_attn_tc<4, 32, 4>, 4, 128, TC_SMEM});
  v.push_back({"8_32_2m2", k_attn_tc2<8, 32>, 8, 256, TC_SMEM / 2});
  v.push_back({"16_64_2f", k_attn_tc<16, 64, 2, true>, 16, 512, TC_SMEM});
  v.push_back({"8_64_2f", k_attn_tc<8, 64, 2, true>, 8, 256, TC_SMEM});
  v.push_back({"4_64_2f", k_attn_tc<4, 64, 2, true>, 4, 128, TC_SMEM});
  v.push_back({"8_32_2m2f", k_attn_tc2<8, 32, true>, 8, 256, TC_SMEM / 2});
  for (auto& x : v) CK(cudaFuncSetAttribute(x.fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)x.smem));
  return v;
}

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: gl_attnbench C[,C...] [M=2048] [variants] [REPS=10]\n"); return 2; }
  std::vector<int> ctxs;
  { std::stringstream ss(argv[1]); std::string t; while (std::getline(ss, t, ',')) ctxs.push_back(atoi(t.c_str())); }
  const int M = argc > 2 ? atoi(argv[2]) : 2048;
  const int REPS = argc > 4 ? atoi(argv[4]) : 10;
  auto vars = all_vars();
  std::vector<std::string> want;
  if (argc > 3 && strcmp(argv[3], "all")) {
    std::stringstream ss(argv[3]); std::string t;
    while (std::getline(ss, t, ',')) want.push_back(t);
  } else {
    for (auto& x : vars) { want.push_back("g" + x.name); want.push_back("s" + x.name); }
  }
  const int RING = 2112;  // ring_cap
  int maxc = 0;
  for (int c : ctxs) maxc = std::max(maxc, c);
  const int npages = cdiv(maxc, KPAGE);
  const size_t kvrows = std::max((size_t)npages * KPAGE, (size_t)RING);
  bf16 *kc, *vc, *G, *ob, *ref;
  float* Q;
  CK(cudaMalloc(&kc, kvrows * KVC * 2)); CK(cudaMalloc(&vc, kvrows * KVC * 2));
  CK(cudaMalloc(&G, (size_t)M * NQKV * 2)); CK(cudaMalloc(&ob, (size_t)M * QC * 2)); CK(cudaMalloc(&ref, (size_t)M * QC * 2));
  CK(cudaMalloc(&Q, (size_t)M * H * DH * 4));
  k_fill<<<1024, 256>>>(kc, kvrows * KVC, 1, 2.f);
  k_fill<<<1024, 256>>>(vc, kvrows * KVC, 2, 1.f);
  k_fill<<<1024, 256>>>(G, (size_t)M * NQKV, 3, 2.f);
  k_fillf<<<1024, 256>>>(Q, (size_t)M * H * DH, 4, 2.f);
  std::vector<int> hbt(npages), hseq(M, 0), hpos(M), hslot(1, 0), hthr(1, INT_MAX), hsrow(1, 0);
  for (int p = 0; p < npages; p++) hbt[p] = p;
  int *bt, *rpos, *rseq, *sslot, *thr, *srow0, *tiles;
  CK(cudaMalloc(&bt, npages * 4)); CK(cudaMalloc(&rpos, M * 4)); CK(cudaMalloc(&rseq, M * 4)); CK(cudaMalloc(&sslot, 4));
  CK(cudaMalloc(&thr, 4)); CK(cudaMalloc(&srow0, 4)); CK(cudaMalloc(&tiles, (M + 1) * 2 * 4));
  CK(cudaMemcpy(bt, hbt.data(), npages * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(rseq, hseq.data(), M * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(sslot, hslot.data(), 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(thr, hthr.data(), 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(srow0, hsrow.data(), 4, cudaMemcpyHostToDevice));
  cudaEvent_t e0, e1;
  CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
  std::vector<uint16_t> h0((size_t)M * QC), h1((size_t)M * QC);
  for (int C : ctxs) {
    if (C < M) { fprintf(stderr, "C %d < M %d\n", C, M); continue; }
    for (int i = 0; i < M; i++) hpos[i] = C - M + i;
    CK(cudaMemcpy(rpos, hpos.data(), M * 4, cudaMemcpyHostToDevice));
    for (int glob = 1; glob >= 0; glob--) {
      double pairs = 0;
      for (int i = 0; i < M; i++) pairs += glob ? (double)(hpos[i] + 1) : (double)std::min(hpos[i] + 1, WIN);
      const double flop = pairs * H * DH * 4;
      glk::KvMap km;
      if (glob) { km.bt = bt; km.mp = npages; }
      else { km.cap = RING; km.thr = thr; km.srow0 = srow0; }
      bool first = true;
      for (auto& w : want) {
        if ((w[0] == 'g') != (glob == 1)) continue;
        const Var* v = nullptr;
        for (auto& x : vars) if (x.name == w.substr(1)) v = &x;
        if (!v) { fprintf(stderr, "unknown variant %s\n", w.c_str()); continue; }
        std::vector<int> ht;
        for (int i = 0; i < M; i += v->tok) { ht.push_back(i); ht.push_back(std::min(v->tok, M - i)); }
        CK(cudaMemcpy(tiles, ht.data(), ht.size() * 4, cudaMemcpyHostToDevice));
        const int nt = (int)ht.size() / 2;
        auto run = [&] { v->fn<<<dim3(nt, HKV), v->threads, v->smem>>>(Q, G, (const uint8_t*)kc, (const uint8_t*)vc, km, glob ? 0 : WIN, tiles, rpos, rseq, sslot, ob); };
        run(); run();
        CK(cudaDeviceSynchronize());
        CK(cudaEventRecord(e0));
        for (int r = 0; r < REPS; r++) run();
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        ms /= REPS;
        CK(cudaMemcpy(h1.data(), ob, h1.size() * 2, cudaMemcpyDeviceToHost));
        double cs = 0;
        for (size_t i = 0; i < h1.size(); i++) { uint32_t u = (uint32_t)h1[i] << 16; float f; memcpy(&f, &u, 4); cs += f; }
        size_t nd = 0;
        if (first) h0 = h1; else for (size_t i = 0; i < h1.size(); i++) nd += h0[i] != h1[i];
        printf("C %7d M %d %s %-10s %8.3f ms %6.1f TFLOPS  sum %.6g  differ %zu\n", C, M, glob ? "global " : "sliding",
               v->name.c_str(), ms, flop / ms / 1e9, cs, nd);
        fflush(stdout);
        first = false;
      }
    }
  }
  return 0;
}
