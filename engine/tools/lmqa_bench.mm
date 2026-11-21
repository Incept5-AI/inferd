// lmqa_bench: standalone check and timing of the LatentMqa decode prototype (kernels/attn/latent_mqa_decode.metal)
// against an fp64 CPU reference and each model's current decode kernel, on random inputs at the real shapes.
//
//   lmqa_bench [metallib] [--ctx 2048,16384,65536] [--b 1,8] [--case glm53,...] [--sweep] [--C n] [--iters n]
//
// Cases (decode, one query row per sequence, row r at position ctx - 1 - 3r):
//   glm53      GLM-5.3: 64 heads, key 576 / value 512, top-2048 positions (dense while pos < 2048); old: glm_attn_mma +
//              glm_attn_comb (S = min(64, 256 / T)), bf16 q and out
//   glm5f      GLM-5.3-Flash: 64 heads, 512 / 512 (NoPE), 512 selected pools of 4 + the partial tail (dense while pos <
//              2048), per-slot cache [slot][cap][512], q/out [H][R][512]; old: g5s_mla_mq
//   hy4-sparse Hy4 sparse layers: 32 heads, 576 / 512, sinks, 511 closed groups of 4 + own group; f32 q and out; old: hy_lmqa
//   hy4-swa    Hy4 SWA layers: 64 heads, 512-key window, sinks; old: hy_lmqa (mode 1)
//   ds-sel     DeepSeek V4.1: 64 heads, 512 / 512, sinks, 128-row window + 512 compressed rows (-1 = none); old: ds_attn3,
//              one dispatch per sequence (concurrent encoder at B > 1, as DS_CONC)
//   ds-win     DeepSeek window-only layers (128 keys)
// New kernel: lmqa_split (key chunks of C, groups of HG heads) + lmqa_combine. Reports max abs error and the max
// norm-wise relative error over (row, head) vs fp64, byte identity across two runs, batch invariance (row 0 at B = 1
// vs B = 8) and HG invariance, and GPU time per call: "cold" = one command buffer per call after a 256 MiB stream
// (median), "warm" = back-to-back calls in one command buffer.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <dispatch/dispatch.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>

typedef uint16_t bf16;
static inline float bf2f(bf16 b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }
static inline bf16 f2bf(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (bf16)(u >> 16); }

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint64_t next() { s ^= s << 13; s ^= s >> 7; s ^= s << 17; return s; }
  float u() { return (float)(next() >> 40) * (1.0f / 16777216.0f); }
  float g() { return (u() + u() + u() + u() - 2.f) * 1.7320508f; }
  int i(int n) { return (int)(next() % (uint64_t)n); }
};

// ---- argument structs (layouts as in the kernels)
struct LmqaArgs { int R, H, S, C, q_rs, q_hs, o_rs, o_hs, window, grp, list_stride, bsa, bsb; float scale; };
struct GlmArgs { int T, max_blocks, proj_stride, qb_stride, lat_off, kpe_off, ik_off, iw_off, iq_off; float theta, scale, eps_lat, eps_ik, iw_scale; int full; };
struct G5Seq { int slot, p0, r0, n; };
struct G5Step { int R, NS, C, H, cap, capP; float eps; };
struct HyMla { int R, H, dn, dr, dv, dl, mode, window, sel_stride, pad; float scale; };
struct HyStep { int R, S, bstride, pad; };
struct DsAttn2Args { int heads, D, W, K, pos0, wbase; float scale; };

static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static id<MTLLibrary> lib;
static std::map<std::string, id<MTLComputePipelineState>> psos;
static id<MTLComputePipelineState> pso(const std::string& n) {
  auto it = psos.find(n);
  if (it != psos.end()) return it->second;
  id<MTLFunction> f = [lib newFunctionWithName:[NSString stringWithUTF8String:n.c_str()]];
  if (!f) { fprintf(stderr, "no kernel %s\n", n.c_str()); exit(1); }
  NSError* err = nil;
  id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:f error:&err];
  if (!p) { fprintf(stderr, "pso %s: %s\n", n.c_str(), err.localizedDescription.UTF8String); exit(1); }
  return psos[n] = p;
}
static id<MTLBuffer> mk(size_t n) { return [dev newBufferWithLength:std::max<size_t>(n, 16) options:MTLResourceStorageModeShared]; }
template <class T> static id<MTLBuffer> up(const std::vector<T>& v) {
  id<MTLBuffer> b = mk(v.size() * sizeof(T));
  if (!v.empty()) memcpy(b.contents, v.data(), v.size() * sizeof(T));
  return b;
}
typedef id<MTLComputeCommandEncoder> Enc;
static void B(Enc e, int i, id<MTLBuffer> b, size_t off = 0) { [e setBuffer:b offset:off atIndex:i]; }
template <class T> static void V(Enc e, int i, const T& v) { [e setBytes:&v length:sizeof(T) atIndex:i]; }
static void G(Enc e, int x, int y, int z, int t) { [e dispatchThreadgroups:MTLSizeMake(x, y, z) threadsPerThreadgroup:MTLSizeMake(t, 1, 1)]; }

static id<MTLBuffer> thr_x, thr_y;
static const size_t THR = 256ull << 20;
using EncFn = std::function<void(Enc)>;
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
// In-stream cold: one command buffer of N x (256 MiB stream, call) minus one of N x (stream); per call. The call then
// starts with a cold system-level cache, as inside a real step, without a command buffer's start-up cost.
static void thrash(Enc e) {
  [e setComputePipelineState:pso("lmqa_thrash")];
  B(e, 0, thr_x); B(e, 1, thr_y);
  [e dispatchThreads:MTLSizeMake(THR / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
}
static double cb_time(const EncFn& f, bool conc, int iters, bool with_call) {
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  Enc e = conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
  for (int i = 0; i < iters; i++) {
    thrash(e);
    if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    if (with_call) { f(e); if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }
  }
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  return (cb.GPUEndTime - cb.GPUStartTime) * 1e6;
}
static double time_cold(const EncFn& f, bool conc, int iters) {
  std::vector<double> t;
  for (int rep = 0; rep < 5; rep++) {
    const double a = cb_time(f, conc, iters, false), b = cb_time(f, conc, iters, true);
    t.push_back((b - a) / iters);
  }
  return median(t);
}
static double time_warm(const EncFn& f, bool conc, int iters) {
  double best = 1e30;
  for (int rep = 0; rep < 3; rep++) {
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    Enc e = conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
    for (int i = 0; i < iters; i++) {
      f(e);
      if (conc) [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
    }
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    best = std::min(best, (cb.GPUEndTime - cb.GPUStartTime) * 1e6 / iters);
  }
  return best;
}
static void run(const EncFn& f, bool conc) {
  id<MTLCommandBuffer> cb = [queue commandBuffer];
  Enc e = conc ? [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent] : [cb computeCommandEncoder];
  f(e);
  [e endEncoding];
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
}

// ---- cases
enum Kind { GLM, G5, HYS, HYW, DSS, DSW };
struct Case { const char* name; Kind k; int H, DK; bool qf32, of32, sink; int window, grp; float scale; int layers; };
static const Case CASES[] = {
    {"glm53", GLM, 64, 576, false, false, false, 0, 1, 1.f / 16.f, 78},
    {"glm5f", G5, 64, 512, false, false, false, 0, 4, 1.f / 16.f, 11},
    {"hy4-sparse", HYS, 32, 576, true, true, true, 0, 4, 0.0721688f, 12},
    {"hy4-swa", HYW, 64, 576, true, true, true, 512, 1, 0.0721688f, 30},
    {"ds-sel", DSS, 64, 512, false, false, true, 128, 1, 0.0441942f, 38},
    {"ds-win", DSW, 64, 512, false, false, true, 128, 1, 0.0441942f, 2},
};
constexpr int DV = 512, BMAX = 8;

// One (case, ctx): BMAX sequences with their caches, lists and queries (row r = sequence r).
struct Data {
  const Case* c;
  int ctx, bsa, bsb, pos[BMAX];
  std::vector<bf16> A, Bc;          // caches A (window / dense / paged), B (DeepSeek compressed rows; else == A)
  std::vector<int> bta, btb;        // block tables [BMAX][bsa] / [BMAX][bsb]
  std::vector<int> list, cnt;       // new kernel: list [BMAX][ls], cnt [BMAX]
  int ls = 1;
  std::vector<float> q;             // canonical queries [BMAX][H][DK] (bf16-rounded when the model's q is bf16)
  std::vector<float> sinks;
  // old-kernel inputs
  std::vector<int> glm_sel, glm_cnt;          // [BMAX][2048], [BMAX]
  std::vector<uint8_t> g5_sel; int capP = 0;  // [BMAX][capP]
  std::vector<int> hy_sel, hy_selc; int hy_ss = 512;
  std::vector<bf16> ds_win; std::vector<int> ds_sel, ds_wbase;  // [BMAX][128][512] (rows from wbase), [BMAX][512]
  id<MTLBuffer> bA, bB, bbta, bbtb, blist, bcnt, bsinks;
};

static void fill_rows(std::vector<bf16>& v, size_t row0, size_t nrows, int DK, Rng& g) {
  for (size_t i = row0 * DK; i < (row0 + nrows) * DK; i++) v[i] = f2bf(g.g());
}

static Data make(const Case& c, int ctx) {
  Data d;
  d.c = &c;
  d.ctx = ctx;
  Rng g(1000 + ctx * 7 + c.k);
  const int DK = c.DK;
  for (int r = 0; r < BMAX; r++) d.pos[r] = ctx - 1 - 3 * r;
  d.bsa = (ctx + 31) / 32;
  d.bsb = d.bsa;
  const size_t nblk = (size_t)BMAX * d.bsa;
  d.bta.resize(nblk);
  if (c.k == GLM || c.k == HYS || c.k == HYW) {  // paged, shuffled physical blocks
    std::vector<int> perm(nblk);
    for (size_t i = 0; i < nblk; i++) perm[i] = (int)i;
    for (size_t i = nblk - 1; i > 0; i--) std::swap(perm[i], perm[g.i((int)i + 1)]);
    d.bta = perm;
    d.A.resize(nblk * 32 * DK);
    if (c.k == HYW) {  // only the window's rows are read; fill those
      for (int s = 0; s < BMAX; s++)
        for (int p = std::max(0, d.pos[s] - c.window + 1); p <= d.pos[s]; p++)
          fill_rows(d.A, (size_t)d.bta[s * d.bsa + p / 32] * 32 + p % 32, 1, DK, g);
    } else {
      fill_rows(d.A, 0, nblk * 32, DK, g);
    }
  } else if (c.k == G5) {  // per-slot contiguous [slot][cap][512]: block b of slot s = s * bsa + b
    for (size_t i = 0; i < nblk; i++) d.bta[i] = (int)i;
    d.A.resize(nblk * 32 * DK);
    fill_rows(d.A, 0, nblk * 32, DK, g);
  } else {  // DeepSeek window: blocks covering the window are real (block s * 8 + k), the rest point at block 0
    d.A.resize((size_t)BMAX * 8 * 32 * DK);
    for (int s = 0; s < BMAX; s++) {
      const int lo = std::max(0, d.pos[s] - c.window + 1);
      int k = 0;
      for (int b = 0; b < d.bsa; b++) d.bta[s * d.bsa + b] = (b >= lo / 32 && b <= d.pos[s] / 32) ? s * 8 + k++ : 0;
      d.ds_wbase.push_back(d.pos[s] - std::min(d.pos[s], 127));
      for (int p = lo; p <= d.pos[s]; p++) fill_rows(d.A, (size_t)d.bta[s * d.bsa + p / 32] * 32 + p % 32, 1, DK, g);
    }
    d.ds_win.assign((size_t)BMAX * 128 * DK, 0);
    for (int s = 0; s < BMAX; s++)
      for (int p = d.ds_wbase[s]; p <= d.pos[s]; p++)
        memcpy(&d.ds_win[((size_t)s * 128 + p - d.ds_wbase[s]) * DK], &d.A[((size_t)d.bta[s * d.bsa + p / 32] * 32 + p % 32) * DK], DK * 2);
  }
  if (c.k == DSS) {  // compressed rows (ratio 1: one per position), unpaged per sequence: block b of s = s * bsb + b
    d.btb.resize(nblk);
    for (size_t i = 0; i < nblk; i++) d.btb[i] = (int)i;
    d.Bc.resize(nblk * 32 * DK);
    fill_rows(d.Bc, 0, nblk * 32, DK, g);
  } else {
    d.btb = d.bta;
  }
  // queries, sinks
  d.q.resize((size_t)BMAX * c.H * DK);
  for (auto& x : d.q) { x = g.g(); if (!c.qf32) x = bf2f(f2bf(x)); }
  d.sinks.resize(c.H);
  for (auto& x : d.sinks) x = 1.f + g.g();
  // key lists
  d.cnt.assign(BMAX, -1);
  auto distinct = [&](int n, int k, bool sorted) {  // k distinct values of [0, n)
    std::vector<int> v;
    std::vector<uint8_t> used(n, 0);
    while ((int)v.size() < k) { int x = g.i(n); if (!used[x]) { used[x] = 1; v.push_back(x); } }
    if (sorted) std::sort(v.begin(), v.end());
    return v;
  };
  if (c.k == GLM) {
    d.ls = 2048;
    d.list.assign((size_t)BMAX * 2048, 0);
    d.glm_sel.assign((size_t)BMAX * 2048, 0);
    d.glm_cnt.assign(BMAX, -1);
    for (int r = 0; r < BMAX; r++) {
      if (d.pos[r] + 1 <= 2048) continue;
      std::vector<int> v = distinct(d.pos[r], 2047, false);
      v.push_back(d.pos[r]);
      std::swap(v.back(), v[g.i(2048)]);
      for (int i = 0; i < 2048; i++) d.list[(size_t)r * 2048 + i] = d.glm_sel[(size_t)r * 2048 + i] = v[i];
      d.cnt[r] = d.glm_cnt[r] = 2048;
    }
  } else if (c.k == G5) {
    d.capP = d.bsa * 32 / 4;
    d.ls = 513;
    d.list.assign((size_t)BMAX * 513, 0);
    d.g5_sel.assign((size_t)BMAX * d.capP, 0);
    for (int r = 0; r < BMAX; r++) {
      const int pos = d.pos[r];
      if (pos < 2048) continue;
      const int closed = (pos + 1) / 4, tail = (pos + 1) % 4;
      std::vector<int> v = distinct(closed, 512, true);
      for (int x : v) d.g5_sel[(size_t)r * d.capP + x] = 1;
      if (tail) v.push_back(closed);
      for (size_t i = 0; i < v.size(); i++) d.list[(size_t)r * 513 + i] = v[i];
      d.cnt[r] = 4 * 512 + tail;
    }
  } else if (c.k == HYS) {
    d.ls = d.hy_ss = 512;
    d.list.assign((size_t)BMAX * 512, 0);
    d.hy_selc.assign(BMAX, -1);
    for (int r = 0; r < BMAX; r++) {
      const int pos = d.pos[r];
      if (pos < 2048) continue;
      std::vector<int> v = distinct(pos >> 2, 511, true);
      v.push_back(pos >> 2);
      for (int i = 0; i < 512; i++) d.list[(size_t)r * 512 + i] = v[i];
      d.hy_selc[r] = 512;
      d.cnt[r] = 4 * 511 + (pos & 3) + 1;
    }
    d.hy_sel = d.list;
  } else if (c.k == HYW) {
    d.hy_selc.assign(BMAX, -1);
    d.hy_sel.assign(BMAX * 512, 0);
  } else if (c.k == DSS) {
    d.ls = 512;
    d.list.assign((size_t)BMAX * 512, -1);
    for (int r = 0; r < BMAX; r++) {
      const int G = d.pos[r] + 1;
      std::vector<int> v = distinct(G, std::min(G, 512), false);
      for (size_t i = 0; i < v.size(); i++) d.list[(size_t)r * 512 + i] = v[i];
      if (ctx <= 2048)  // exercise masked entries (-1), as when fewer than 512 compressed rows exist
        for (int i = 0; i < 512; i++) if (i % 23 == 5) d.list[(size_t)r * 512 + i] = -1;
      d.cnt[r] = 512;
    }
    d.ds_sel = d.list;
  }
  d.bA = up(d.A);
  d.bB = c.k == DSS ? up(d.Bc) : d.bA;
  d.bbta = up(d.bta);
  d.bbtb = up(d.btb);
  d.blist = up(d.list);
  d.bcnt = up(d.cnt);
  d.bsinks = up(d.sinks);
  return d;
}

// Key rows of row r in the new kernel's order (nullptr = masked), as host pointers.
static std::vector<const bf16*> keys_of(const Data& d, int r) {
  const Case& c = *d.c;
  const int pos = d.pos[r], cnt = d.cnt[r];
  int lo = 0, nw = 0;
  if (c.window > 0) { lo = std::max(0, pos - c.window + 1); nw = pos - lo + 1; }
  else if (cnt < 0) nw = pos + 1;
  std::vector<const bf16*> k;
  for (int j = 0; j < nw; j++) { const int p = lo + j; k.push_back(&d.A[((size_t)d.bta[r * d.bsa + p / 32] * 32 + p % 32) * c.DK]); }
  const std::vector<bf16>& Bc = c.k == DSS ? d.Bc : d.A;
  for (int j = 0; j < std::max(cnt, 0); j++) {
    const int e = d.list[(size_t)r * d.ls + j / c.grp];
    if (e < 0) { k.push_back(nullptr); continue; }
    const int p = e * c.grp + j % c.grp;
    k.push_back(&Bc[((size_t)d.btb[r * d.bsb + p / 32] * 32 + p % 32) * c.DK]);
  }
  return k;
}

// fp64 reference: out [R][H][512].
static std::vector<double> reference(const Data& d, int R) {
  const Case& c = *d.c;
  std::vector<double> out((size_t)R * c.H * DV);
  double* outp = out.data();
  std::vector<std::vector<const bf16*>> ks(R);
  for (int r = 0; r < R; r++) ks[r] = keys_of(d, r);
  dispatch_apply((size_t)R * c.H, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) {
    const int r = (int)(i / c.H), h = (int)(i % c.H);
    const float* q = &d.q[((size_t)r * c.H + h) * c.DK];
    const auto& k = ks[r];
    std::vector<double> s(k.size());
    double m = c.sink ? d.sinks[h] : -INFINITY;
    for (size_t j = 0; j < k.size(); j++) {
      if (!k[j]) { s[j] = -INFINITY; continue; }
      double acc = 0;
      for (int t = 0; t < c.DK; t++) acc += (double)q[t] * bf2f(k[j][t]);
      s[j] = acc * c.scale;
      m = std::max(m, s[j]);
    }
    double den = c.sink ? std::exp(d.sinks[h] - m) : 0;
    std::vector<double> o(DV, 0.0);
    for (size_t j = 0; j < k.size(); j++) {
      if (!k[j]) continue;
      const double p = std::exp(s[j] - m);
      den += p;
      for (int t = 0; t < DV; t++) o[t] += p * bf2f(k[j][t]);
    }
    for (int t = 0; t < DV; t++) outp[i * DV + t] = o[t] / den;
  });
  return out;
}

struct Err { double abs = 0, rel = 0; };
static Err compare(const std::vector<float>& x, const std::vector<double>& ref, int R, int H) {
  Err e;
  for (int i = 0; i < R * H; i++) {
    double n2 = 0, e2 = 0;
    for (int t = 0; t < DV; t++) {
      const double df = x[(size_t)i * DV + t] - ref[(size_t)i * DV + t];
      e.abs = std::max(e.abs, std::fabs(df));
      e2 += df * df;
      n2 += ref[(size_t)i * DV + t] * ref[(size_t)i * DV + t];
    }
    e.rel = std::max(e.rel, std::sqrt(e2 / std::max(n2, 1e-300)));
  }
  return e;
}

// A runnable path: encode function, output buffer, and how to read it back as [R][H][512] floats.
struct Path {
  EncFn enc;
  bool conc = false;
  id<MTLBuffer> out;
  size_t out_bytes = 0;
  std::function<std::vector<float>()> read;
};

static bool g_quiet = false;
static std::vector<const char*> VARS = {"", "_r"};
static int g_iters = 30;

struct Bufs {  // per (case, ctx, B): native query and output buffers, partials
  id<MTLBuffer> q, part_o, part_ml, out_old, out_new, out_new32, glm_part, glm_sel, glm_cnt, rpos, rseq, g5_sel, g5_sq,
      hy_sel, hy_selc, ds_win, ds_sel, dummy;
};

static std::vector<float> read_out(id<MTLBuffer> b, bool f32, int R, int H, bool hr) {  // hr: layout [H][R][512]
  std::vector<float> v((size_t)R * H * DV);
  for (int r = 0; r < R; r++)
    for (int h = 0; h < H; h++)
      for (int t = 0; t < DV; t++) {
        const size_t src = (hr ? ((size_t)h * R + r) : ((size_t)r * H + h)) * DV + t;
        v[((size_t)r * H + h) * DV + t] = f32 ? ((float*)b.contents)[src] : bf2f(((bf16*)b.contents)[src]);
      }
  return v;
}

static Bufs make_bufs(const Data& d, int R) {
  const Case& c = *d.c;
  Bufs b;
  const bool hr = c.k == G5;  // q/out [H][R][D]
  if (c.qf32) {
    std::vector<float> q((size_t)R * c.H * c.DK);
    for (int r = 0; r < R; r++) memcpy(&q[(size_t)r * c.H * c.DK], &d.q[(size_t)r * c.H * c.DK], (size_t)c.H * c.DK * 4);
    b.q = up(q);
  } else {
    std::vector<bf16> q((size_t)R * c.H * c.DK);
    for (int r = 0; r < R; r++)
      for (int h = 0; h < c.H; h++)
        for (int t = 0; t < c.DK; t++)
          q[(hr ? ((size_t)h * R + r) : ((size_t)r * c.H + h)) * c.DK + t] = f2bf(d.q[((size_t)r * c.H + h) * c.DK + t]);
    b.q = up(q);
  }
  const size_t outn = (size_t)R * c.H * DV;
  b.out_old = mk(outn * 4);
  b.out_new = mk(outn * 4);
  b.out_new32 = mk(outn * 4);
  const int maxS = (2304 + 31) / 32 + 1;
  b.part_o = mk((size_t)R * c.H * maxS * DV * 4);
  b.part_ml = mk((size_t)R * c.H * maxS * 2 * 4);
  std::vector<int> rpos(d.pos, d.pos + R), rseq(R);
  for (int r = 0; r < R; r++) rseq[r] = r;
  b.rpos = up(rpos);
  b.rseq = up(rseq);
  b.dummy = mk(1 << 16);
  if (c.k == GLM) {
    b.glm_part = mk((size_t)256 * c.H * 514 * 4);
    b.glm_sel = up(d.glm_sel);
    b.glm_cnt = up(d.glm_cnt);
  } else if (c.k == G5) {
    b.g5_sel = up(d.g5_sel);
    std::vector<G5Seq> sq(R);
    for (int r = 0; r < R; r++) sq[r] = {r, d.pos[r], r, 1};
    b.g5_sq = up(sq);
  } else if (c.k == HYS || c.k == HYW) {
    b.hy_sel = up(d.hy_sel);
    b.hy_selc = up(d.hy_selc);
  } else {
    b.ds_win = up(d.ds_win);
    b.ds_sel = up(d.ds_sel);
  }
  return b;
}

static Path old_path(const Data& d, Bufs& b, int R) {
  const Case& c = *d.c;
  Path p;
  p.out = b.out_old;
  p.out_bytes = (size_t)R * c.H * DV * (c.of32 ? 4 : 2);
  if (c.k == GLM) {
    const int S = std::max(1, std::min({64, (256 + R - 1) / R, (d.ctx + 15) / 16, std::max(R, 256) / R}));
    GlmArgs ga{};
    ga.T = R; ga.max_blocks = d.bsa; ga.scale = c.scale;
    p.enc = [=, &d](Enc e) {
      [e setComputePipelineState:pso("glm_attn_mma")];
      B(e, 0, b.q); B(e, 1, d.bA); B(e, 2, b.glm_sel); B(e, 3, b.glm_cnt); B(e, 4, b.glm_part); B(e, 5, d.bbta);
      B(e, 6, b.rpos); B(e, 7, b.rseq); V(e, 8, ga); V(e, 9, S);
      G(e, R, S, 1, 1024);
      [e setComputePipelineState:pso("glm_attn_comb")];
      B(e, 0, b.glm_part); B(e, 1, b.out_old); V(e, 2, S);
      [e dispatchThreads:MTLSizeMake(512, c.H, R) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    };
  } else if (c.k == G5) {
    G5Step st{R, R, 0, c.H, d.bsa * 32, d.capP, c.scale};
    p.enc = [=, &d](Enc e) {
      [e setComputePipelineState:pso("g5s_mla_mq")];
      B(e, 0, b.q); B(e, 1, d.bA); B(e, 2, b.out_old); B(e, 3, b.g5_sel); B(e, 4, b.rseq); B(e, 5, b.rpos); B(e, 6, b.g5_sq);
      V(e, 7, st);
      G(e, R, c.H / 8, 1, 256);
    };
  } else if (c.k == HYS || c.k == HYW) {
    HyMla ha{R, c.H, 128, 64, 128, 512, c.k == HYW ? 1 : 2, c.window, d.hy_ss, 0, c.scale};
    HyStep hs{R, R, d.bsa, 0};
    p.enc = [=, &d](Enc e) {
      [e setComputePipelineState:pso("hy_lmqa")];
      B(e, 0, b.q); B(e, 1, d.bA); B(e, 2, b.out_old); B(e, 3, d.bsinks); B(e, 4, b.rseq); B(e, 5, b.rpos); B(e, 6, d.bbta);
      B(e, 7, b.hy_sel); B(e, 8, b.hy_selc); V(e, 9, ha); V(e, 10, hs);
      G(e, c.H, R, 1, 256);
    };
  } else {
    p.conc = R > 1;
    const bool sel = c.k == DSS;
    const size_t gcap = (size_t)d.bsb * 32;
    p.enc = [=, &d](Enc e) {
      [e setComputePipelineState:pso("ds_attn3")];
      for (int r = 0; r < R; r++) {
        DsAttn2Args aa{c.H, 512, 128, sel ? 512 : 0, d.pos[r], d.ds_wbase[r], c.scale};
        B(e, 0, b.q, (size_t)r * c.H * 512 * 2); B(e, 1, b.ds_win, (size_t)r * 128 * 512 * 2);
        if (sel) B(e, 2, d.bB, (size_t)r * gcap * 512 * 2); else B(e, 2, b.dummy);
        B(e, 3, d.bsinks); B(e, 4, b.out_old, (size_t)r * c.H * 512 * 2);
        if (sel) B(e, 5, b.ds_sel, (size_t)r * 512 * 4); else B(e, 5, b.dummy);
        V(e, 6, aa);
        G(e, (c.H + 7) / 8, 1, 1, 256);
      }
    };
  }
  const bool hr = c.k == G5;
  p.read = [=]() { return read_out(b.out_old, c.of32, R, c.H, hr); };
  return p;
}

static int max_keys(const Data& d, int R) {
  int m = 0;
  for (int r = 0; r < R; r++) m = std::max(m, (int)keys_of(d, r).size());
  return m;
}

static Path new_path(const Data& d, Bufs& b, int R, int HG, int C, bool f32out, const char* var = "") {
  const Case& c = *d.c;
  Path p;
  const bool hr = c.k == G5 && !f32out;
  const bool of32 = f32out || c.of32;
  LmqaArgs a{};
  a.R = R; a.H = c.H; a.C = C; a.S = (max_keys(d, R) + C - 1) / C;
  a.q_rs = hr || c.k == G5 ? 512 : c.H * c.DK;
  a.q_hs = c.k == G5 ? R * 512 : c.DK;
  a.o_rs = hr ? 512 : c.H * DV;
  a.o_hs = hr ? R * DV : DV;
  a.window = c.window; a.grp = c.grp; a.list_stride = d.ls; a.bsa = d.bsa; a.bsb = d.bsb; a.scale = c.scale;
  char sn[64], cn[64];
  snprintf(sn, sizeof sn, "lmqa_split_h%d_d%d_%s%s", HG, c.DK, c.qf32 ? "f" : "b", var);
  snprintf(cn, sizeof cn, "lmqa_combine_%s_s%d", of32 ? "f" : "b", c.sink ? 1 : 0);
  id<MTLBuffer> out = f32out ? b.out_new32 : b.out_new;
  const std::string sname = sn, cname = cn;
  p.out = out;
  p.out_bytes = (size_t)R * c.H * DV * (of32 ? 4 : 2);
  p.enc = [=, &d](Enc e) {
    [e setComputePipelineState:pso(sname)];
    B(e, 0, b.q); B(e, 1, d.bA); B(e, 2, d.bB); B(e, 3, d.blist); B(e, 4, b.rseq); B(e, 5, b.rpos); B(e, 6, d.bcnt);
    B(e, 7, d.bbta); B(e, 8, d.bbtb); B(e, 9, b.part_o); B(e, 10, b.part_ml); V(e, 11, a);
    G(e, a.S, c.H / HG, R, 16 * HG);
    [e setComputePipelineState:pso(cname)];
    B(e, 0, b.part_o); B(e, 1, b.part_ml); B(e, 2, d.bsinks); B(e, 3, out); V(e, 4, a);
    G(e, c.H, R, 1, 128);
  };
  p.read = [=]() { return read_out(out, of32, R, c.H, hr); };
  return p;
}

static std::vector<uint8_t> snap(const Path& p) {
  std::vector<uint8_t> v(p.out_bytes);
  memcpy(v.data(), p.out.contents, p.out_bytes);
  return v;
}
static bool same_twice(const Path& p) {
  memset(p.out.contents, 0xA5, p.out_bytes);
  run(p.enc, p.conc);
  std::vector<uint8_t> a = snap(p);
  memset(p.out.contents, 0x5A, p.out_bytes);
  run(p.enc, p.conc);
  return a == snap(p);
}

static std::vector<int> parse_list(const char* s) {
  std::vector<int> v;
  for (const char* p = s; *p;) { v.push_back(atoi(p)); while (*p && *p != ',') p++; if (*p) p++; }
  return v;
}

int main(int argc, char** argv) {
  @autoreleasepool {
    const char* libpath = "build/lmqa.metallib";
    std::vector<int> ctxs = {2048, 16384, 65536}, Bs = {1, 8};
    std::vector<std::string> only;
    bool sweep = false;
    int Cfix = 0, HGfix = 0;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      if (a == "--ctx") ctxs = parse_list(argv[++i]);
      else if (a == "--b") Bs = parse_list(argv[++i]);
      else if (a == "--case") { const char* s = argv[++i]; std::string cur; for (const char* p = s;; p++) { if (*p == ',' || !*p) { only.push_back(cur); cur.clear(); if (!*p) break; } else cur += *p; } }
      else if (a == "--sweep") sweep = true;
      else if (a == "--C") Cfix = atoi(argv[++i]);
      else if (a == "--HG") HGfix = atoi(argv[++i]);
      else if (a == "--qreg") VARS = {atoi(argv[++i]) ? "_r" : ""};
      else if (a == "--iters") g_iters = atoi(argv[++i]);
      else libpath = argv[i];
    }
    dev = MTLCreateSystemDefaultDevice();
    queue = [dev newCommandQueue];
    NSError* err = nil;
    lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:libpath]] error:&err];
    if (!lib) { fprintf(stderr, "metallib: %s\n", err.localizedDescription.UTF8String); return 1; }
    thr_x = mk(THR); thr_y = mk(THR);
    printf("# lmqa_bench on %s\n", dev.name.UTF8String);
    printf("| case | ctx | B | keys | old us cold | old us warm | new HG,C | new us cold | new us warm | split-only warm | speedup cold | old max abs | old max rel | new max abs | new max rel | new f32 max abs | new f32 max rel | old det | new det | new B1==B8 row0 | HG-inv |\n");
    printf("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|\n");
    for (const Case& c : CASES) {
      if (!only.empty() && std::find(only.begin(), only.end(), c.name) == only.end()) continue;
      for (int ctx : ctxs) {
        Data d = make(c, ctx);
        std::vector<uint8_t> row0_b1;  // new kernel row 0 output at B = 1 (f32 out)
        for (int R : Bs) {
          Bufs b = make_bufs(d, R);
          std::vector<double> ref = reference(d, R);
          const int nk = max_keys(d, R);
          Path po = old_path(d, b, R);
          const bool odet = same_twice(po);
          Err eo = compare(po.read(), ref, R, c.H);
          const double oc = time_cold(po.enc, po.conc, g_iters), ow = time_warm(po.enc, po.conc, 50);
          // candidate configurations
          std::vector<int> HGs, Cs;
          for (int hg : {8, 16, 32, 64}) if (hg <= c.H && (!HGfix || hg == HGfix)) HGs.push_back(hg);
          if (Cfix) Cs = {Cfix}; else if (sweep) Cs = {32, 64, 128, 256}; else Cs = {64};
          struct Res { int HG, C; const char* var; double cold, warm; Err e, e32; bool det, inv; };
          std::vector<Res> res;
          for (int C : Cs) {
            std::vector<uint8_t> first;
            for (int hgv = 0; hgv < (int)HGs.size() * (int)VARS.size(); hgv++) {
              const int hg = HGs[hgv / VARS.size()];
              const char* var = VARS[hgv % VARS.size()];
              char sn[64];
              snprintf(sn, sizeof sn, "lmqa_split_h%d_d%d_%s%s", hg, c.DK, c.qf32 ? "f" : "b", var);
              if ((int)pso(sn).maxTotalThreadsPerThreadgroup < 16 * hg) {
                fprintf(stderr, "  %s: max %d threads < %d, skipped\n", sn, (int)pso(sn).maxTotalThreadsPerThreadgroup, 16 * hg);
                continue;
              }
              Path pn = new_path(d, b, R, hg, C, false, var), p32 = new_path(d, b, R, hg, C, true, var);
              Res x{hg, C, var, 0, 0, {}, {}, false, true};
              x.det = same_twice(pn) && same_twice(p32);
              x.e = compare(pn.read(), ref, R, c.H);
              x.e32 = compare(p32.read(), ref, R, c.H);
              std::vector<uint8_t> s = snap(p32);
              if (first.empty()) first = s; else x.inv = s == first;
              x.cold = time_cold(pn.enc, false, g_iters);
              x.warm = time_warm(pn.enc, false, 50);
              res.push_back(x);
              if (sweep && !g_quiet)
                fprintf(stderr, "  %s ctx %d B %d HG %d%s C %d: cold %.1f warm %.1f us, rel %.2e det %d inv %d\n", c.name, ctx, R, hg, var, C,
                        x.cold, x.warm, x.e32.rel, x.det, x.inv);
            }
          }
          bool inv_all = true;
          for (auto& x : res) inv_all = inv_all && x.inv;
          const Res* best = &res[0];
          for (auto& x : res) if (x.cold < best->cold) best = &x;
          double split_warm = 0;
          {  // split kernel alone (warm), to show the combine's share
            Path pn = new_path(d, b, R, best->HG, best->C, false);
            char sn[64];
            snprintf(sn, sizeof sn, "lmqa_split_h%d_d%d_%s%s", best->HG, c.DK, c.qf32 ? "f" : "b", best->var);
            const std::string sname = sn;
            LmqaArgs a{};
            a.R = R; a.H = c.H; a.C = best->C; a.S = (nk + best->C - 1) / best->C;
            a.q_rs = c.k == G5 ? 512 : c.H * c.DK; a.q_hs = c.k == G5 ? R * 512 : c.DK;
            a.window = c.window; a.grp = c.grp; a.list_stride = d.ls; a.bsa = d.bsa; a.bsb = d.bsb; a.scale = c.scale;
            const int HG = best->HG;
            EncFn f = [=, &d](Enc e) {
              [e setComputePipelineState:pso(sname)];
              B(e, 0, b.q); B(e, 1, d.bA); B(e, 2, d.bB); B(e, 3, d.blist); B(e, 4, b.rseq); B(e, 5, b.rpos); B(e, 6, d.bcnt);
              B(e, 7, d.bbta); B(e, 8, d.bbtb); B(e, 9, b.part_o); B(e, 10, b.part_ml); V(e, 11, a);
              G(e, a.S, c.H / HG, R, 16 * HG);
            };
            split_warm = time_warm(f, false, 50);
          }
          // batch invariance at the best config's C (f32 output, row 0)
          std::string binv = "-";
          {
            Path p32 = new_path(d, b, R, best->HG, Cfix ? Cfix : 64, true);
            run(p32.enc, false);
            std::vector<uint8_t> r0((uint8_t*)p32.out.contents, (uint8_t*)p32.out.contents + (size_t)c.H * DV * 4);
            if (R == 1) row0_b1 = r0;
            else if (!row0_b1.empty()) binv = r0 == row0_b1 ? "yes" : "NO";
          }
          printf("| %s | %d | %d | %d | %.1f | %.1f | %d%s,%d | %.1f | %.1f | %.1f | %.1fx | %.2e | %.2e | %.2e | %.2e | %.2e | %.2e | %s | %s | %s | %s |\n",
                 c.name, ctx, R, nk, oc, ow, best->HG, best->var, best->C, best->cold, best->warm, split_warm, oc / best->cold, eo.abs, eo.rel,
                 best->e.abs, best->e.rel, best->e32.abs, best->e32.rel, odet ? "yes" : "NO", best->det ? "yes" : "NO",
                 binv.c_str(), inv_all ? "yes" : "NO");
          fflush(stdout);
        }
      }
    }
  }
  return 0;
}
