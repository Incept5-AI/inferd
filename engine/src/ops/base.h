// Op layer basics (refactor/02-ops-kernels.md §2.1-2.3, first cut for Hy4-flash; branch hy4flash, 20 Nov 2026).
// OpCtx (device + scratch arena + command-buffer runner), QW (a quantized linear or a stack of them, with its format),
// tensor loads and the exact-profile linear route. QW / load_qw / the arena / mm are adapted from glm5flash's
// src/glm5f.h (51e477a..56c5f0f, same authors); the route is the `exact` table: qmv4/8 for M <= 8 (K % 512),
// MLX's NAX qmm otherwise. No int8-activation kernel is routed here (exact by default).
#pragma once
#include <chrono>
#include <cmath>
#include <cstring>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "../weights.h"
#include "hy4_args.h"

namespace ops {

// Tensor format descriptor (02 §2.2). Only affine MLX-packed 4/8-bit is loadable today; bf16 / FP8 / GGUF would be
// converted at load (flash-hy4/LOG.md formats rule).
struct TensorFormat {
  int bits = 4, group = 64;
};

// A quantized weight, possibly a stack [E][N][K] (experts); at(e) is matrix e as a QLinear.
struct QW {
  QLinear q;
  TensorFormat f;
  int E = 1;
  size_t wq_stride = 0, s_stride = 0;
  QLinear at(int e) const {
    QLinear r = q;
    r.wq = q.wq.at((size_t)e * wq_stride);
    r.s = q.s.at((size_t)e * s_stride);
    r.b = q.b.at((size_t)e * s_stride);
    return r;
  }
};

// Weight arena: streamed layers read into one preallocated buffer (reset per layer), never fresh Metal allocations
// (on the 256 freed per-layer buffers were not returned: glm5f, 20 Nov).
struct Arena {
  id<MTLBuffer> b = nil;
  size_t cap = 0, off = 0;
  BufRef take(size_t n) {
    const size_t o = (off + 255) & ~(size_t)255;
    if (o + n > cap) { fprintf(stderr, "ops: arena of %.2f GiB too small\n", cap / 1073741824.0); exit(1); }
    off = o + n;
    return BufRef(b, o);
  }
};

struct OpCtx {
  Gpu& g;
  Arena* arena = nullptr;  // when set, loads go to the arena
  explicit OpCtx(Gpu& g) : g(g) {}
  BufRef alloc(size_t n) { return arena ? arena->take(n) : BufRef(g.alloc(std::max<size_t>(n, 16))); }
  BufRef scratch(size_t n) { return BufRef(g.alloc(std::max<size_t>(n, 16))); }  // never from the arena

  // One command buffer, committed and waited (HY_PROF=1: wall time per label). The autorelease pool matters: the
  // command buffer retains every bound buffer.
  std::map<std::string, std::pair<double, long>> prof;
  const char* label = "other";
  static double wall() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
  // async: commit without waiting (one queue runs in order); sync() waits for the last committed buffer.
  id<MTLCommandBuffer> last = nil;
  bool gpu_time = getenv("HY_GPU_TIME") && atoi(getenv("HY_GPU_TIME"));
  double gpu_s = 0;  // summed GPU start -> end of committed command buffers (HY_GPU_TIME=1)
  void sync() {
    if (!last) return;
    [last waitUntilCompleted];
    if (last.error) { fprintf(stderr, "ops: GPU error: %s\n", last.error.localizedDescription.UTF8String); exit(1); }
    last = nil;
  }
  void run(const std::function<void(Enc&)>& f, bool async = false) {
    static const bool profiling = getenv("HY_PROF") && atoi(getenv("HY_PROF"));
    if (profiling) async = false;
    const double t0 = profiling ? wall() : 0;
    @autoreleasepool {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      f(e);
      e.end();
      if (gpu_time) {
        double* acc = &gpu_s;
        [cb addCompletedHandler:^(id<MTLCommandBuffer> b) { *acc += b.GPUEndTime - b.GPUStartTime; }];
      }
      [cb commit];
      last = cb;
      if (!async) sync();
    }
    if (profiling) { auto& p = prof[label]; p.first += wall() - t0; p.second++; }
  }
  void prof_dump(const char* tag) {
    if (prof.empty()) return;
    double tot = 0;
    for (auto& [k, v] : prof) tot += v.first;
    fprintf(stderr, "prof %s: total %.1f ms:", tag, tot * 1e3);
    for (auto& [k, v] : prof) fprintf(stderr, " %s %.1f ms (%ld)", k.c_str(), v.first * 1e3, v.second);
    fprintf(stderr, "\n");
    prof.clear();
  }
};

inline BufRef load_raw(OpCtx& c, const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  BufRef r = c.alloc(ti.nbytes);
  ck.read_into(ti, r.ptr<char>(), ti.nbytes);
  return r;
}

// Affine MLX-packed weight (U32 + bf16 scales/biases); bits and group from the shapes, checked against the
// checkpoint's quantization config (per-tensor override or global).
inline QW load_qw(OpCtx& c, const Checkpoint& ck, const std::string& p) {
  auto& w = ck.info(p + ".weight");
  if (w.dtype != "U32") ck.reject(p + ".weight", w.dtype + " weights need a load-time conversion (not built yet)");
  auto& sc = ck.info(p + ".scales");
  const int rank = (int)w.shape.size();
  if ((rank != 2 && rank != 3) || sc.shape.size() != (size_t)rank) ck.reject(p + ".weight", "expected rank 2 or 3");
  ck.need_dtype(p + ".scales", "BF16");
  ck.need_dtype(p + ".biases", "BF16");
  QW r;
  r.E = rank == 3 ? (int)w.shape[0] : 1;
  const int N = (int)w.shape[rank - 2], wk = (int)w.shape[rank - 1], G = (int)sc.shape[rank - 1];
  int group = 64, bits = 4;
  if (ck.config.has("quantization")) {
    const json::Value& q = ck.config["quantization"];
    if (q.has("group_size")) group = (int)q["group_size"].n;
    if (q.has("bits")) bits = (int)q["bits"].n;
    if (q.has(p)) {
      if (q[p].has("group_size")) group = (int)q[p]["group_size"].n;
      if (q[p].has("bits")) bits = (int)q[p]["bits"].n;
    }
  }
  const int K = G * group;
  if ((bits != 4 && bits != 8) || (int64_t)wk * 32 != (int64_t)K * bits) ck.reject(p + ".weight", "shape does not match the quantization config");
  if (group != 64) ck.reject(p + ".weight", "group " + std::to_string(group) + ": the linear kernels are group 64 only");
  r.f = {bits, group};
  r.q.wq = load_raw(c, ck, p + ".weight");
  r.q.s = load_raw(c, ck, p + ".scales");
  r.q.b = load_raw(c, ck, p + ".biases");
  r.q.N = N;
  r.q.K = K;
  r.q.bits = bits;
  r.wq_stride = (size_t)N * wk * 4;
  r.s_stride = (size_t)N * G * 2;
  return r;
}

// A small float tensor (BF16 / F16 / F32) as f32 on the host.
inline std::vector<float> read_f32(const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  const size_t n = ti.nbytes / (ti.dtype == "F32" ? 4 : 2);
  std::vector<float> f(n);
  if (ti.dtype == "F32") { ck.read_into(ti, f.data(), n * 4); return f; }
  std::vector<uint16_t> h(n);
  ck.read_into(ti, h.data(), n * 2);
  for (size_t i = 0; i < n; i++) {
    if (ti.dtype == "BF16") { uint32_t u = (uint32_t)h[i] << 16; memcpy(&f[i], &u, 4); }
    else if (ti.dtype == "F16") f[i] = (float)*(const _Float16*)&h[i];
    else ck.reject(name, "expected a float tensor, got " + ti.dtype);
  }
  return f;
}
inline BufRef load_f32(OpCtx& c, const Checkpoint& ck, const std::string& name) {
  auto f = read_f32(ck, name);
  BufRef b = c.alloc(f.size() * 4);
  memcpy(b.ptr<char>(), f.data(), f.size() * 4);
  return b;
}
// A BF16 tensor kept as is (norm weights, Engram vectors); F32 sources are rounded to nearest even.
inline BufRef load_b16(OpCtx& c, const Checkpoint& ck, const std::string& name) {
  auto& ti = ck.info(name);
  if (ti.dtype == "BF16") return load_raw(c, ck, name);
  auto f = read_f32(ck, name);
  BufRef b = c.alloc(f.size() * 2);
  uint16_t* h = b.ptr<uint16_t>();
  for (size_t i = 0; i < f.size(); i++) {
    uint32_t u;
    memcpy(&u, &f[i], 4);
    u += 0x7fff + ((u >> 16) & 1);
    h[i] = (uint16_t)(u >> 16);
  }
  return b;
}
inline float bf16_to_f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
inline uint16_t f_to_bf16(float f) { uint32_t u; memcpy(&u, &f, 4); u += 0x7fff + ((u >> 16) & 1); return (uint16_t)(u >> 16); }

// The linear op, exact profile (02 §2.3): C[M][N] (bf16) = A[M][K] (bf16) W^T; lda = A's row length (0 = K).
// M <= 8 with contiguous rows and K % 512: inferd's qmv4/8 (one read of W for up to 2 rows a tile); else MLX's NAX qmm.
inline void mm(Gpu& g, Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int lda = 0) {
  char name[48];
  static const bool use_qmv = !getenv("HY_NO_QMV");
  if (use_qmv && lda == 0 && M <= 8 && W.K % 512 == 0 && (W.bits == 4 || W.bits == 8)) {
    const int R = M <= 1 ? 1 : 2;
    snprintf(name, sizeof name, "qmv%d_r%d_m0", W.bits, R);
    struct { int M, N, K, xr; } ga{M, W.N, W.K, 0};
    e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, C).args(5, ga);
    e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
    return;
  }
  const int bm = M <= 32 ? 32 : 64;
  snprintf(name, sizeof name, "mlx_qmm_b%d_bm%d_al%s", W.bits, bm, W.N % 64 == 0 ? "true" : "false");
  int zero = 0;
  e.k(g.pso_fc(name, {{40, false}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, C).args(5, W.K).args(6, W.N).args(7, M);
  e.args(8, lda).args(11, zero);
  e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm), S3(128));
}

// Host inverse frequencies as torch computes them: 1 / base ** (arange(0, dim, 2) / dim) in float32.
inline std::vector<float> rope_inv_freq(double base, int dim) {
  std::vector<float> f(dim / 2);
  for (int i = 0; i < dim / 2; i++) f[i] = 1.0f / powf((float)base, (float)(2 * i) / (float)dim);
  return f;
}

}  // namespace ops
