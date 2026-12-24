// Quantized and dense linears: the GEMM routing by row count and weight format, and its scratch (refactor P11b,
// PLAN.md P11 / 02-ops-kernels.md §2.3). Moved out of Qwen35 unchanged: the knob-reading members are in their old
// order, and Qwen35 declares its LinearOps where they were, so every knob is read at the same point as before.
// P12: the routing is data (route::RoutePolicy, src/ops/route.h: one parser, the route table, capabilities, the
// INFERD_DEBUG dump); LinearOps is the policy plus its Metal dispatch and scratch.
#pragma once
#include <array>
#include <unordered_map>
#include <algorithm>
#include <set>
#include <vector>
#include "../core/config.h"
#include "../backend/metal/gpu.h"
#include "../weights.h"
#include "ctx.h"
#include "route.h"

// Argument structs; must match the kernels (kernels/common/core.metal, w4a8.metal and MLX's steel GEMMs).
struct GemmArgs { int M, N, K, xr = 0; };  // xr: XOR mask for flipped 4-bit nibbles (W4A8)
// MLX steel GEMMSpiltKParams (sic, steel/gemm/params.h)
struct MlxSplitKParams {
  int M, N, K, lda, ldb, ldc, tiles_n, tiles_m, split_k_partitions, split_k_partition_stride, split_k_partition_size,
      swizzle_log, gemm_k_iterations_aligned;
};
// MLX steel GEMMParams (steel/gemm/params.h)
struct MlxGemmParams {
  int M, N, K, lda, ldb, ldd, tiles_n, tiles_m;
  int64_t batch_stride_a, batch_stride_b, batch_stride_d;
  int swizzle_log, gemm_k_iterations_aligned, batch_ndim;
};
struct ActArgs { int I; };
struct SplitArgs { int M, N, K, k_len; };
struct ReduceArgs { int M, N, S, add; };
struct A8Args { int M, K; };
struct W4A8Args { int M, N, K, gps, split; };
struct FlipArgs { uint32_t n32, mask; };
constexpr int kSplitRows = route::kSplitRows;
constexpr int kSplitMaxN = 34816;  // widest output the split-K scratch is sized for (pmax)

struct LinearOps : route::RoutePolicy {
  Gpu& g;
  // The policy's knobs are parsed in its constructor (route.h), before the members below (none of which reads one).
  LinearOps(const OpCtx& c, bool no_qa8) : route::RoutePolicy(c.g.nax, c.g.cores, c.max_tokens, no_qa8), g(c.g) {}
  ~LinearOps() { if (record) dump_recorded(); }
  LinearOps(const LinearOps&) = delete;
  LinearOps& operator=(const LinearOps&) = delete;
  // Pipelines cached per (kernel site, its name parameters) at first use (refactor P16): the per-call snprintf, the
  // name string and the by-name / function-constant map lookups go. The key is the exact parameter list (no hashing
  // collisions: the map compares keys whole).
  struct PKey {
    std::array<int16_t, 8> v{};
    bool operator==(const PKey& o) const { return v == o.v; }
  };
  struct PKeyHash {
    size_t operator()(const PKey& k) const {
      uint64_t h = 1469598103934665603ull;
      for (int16_t x : k.v) { h ^= (uint16_t)x; h *= 1099511628211ull; }
      return h;
    }
  };
  std::unordered_map<PKey, Enc::Pso, PKeyHash> pcache;
  // site: a small id per call site; v: the values the kernel name / function constants are built from; make() runs once
  // per key and returns {pipeline, histogram name}.
  template <class F> const Enc::Pso& pso(int site, std::initializer_list<int> v, F&& make) {
    PKey k;
    k.v[0] = (int16_t)site;
    int i = 1;
    for (int x : v) k.v[i++] = (int16_t)x;
    auto it = pcache.find(k);
    if (it != pcache.end()) return it->second;
    return pcache.emplace(k, make()).first->second;
  }
  Enc::Pso named(const char* nm) { return Enc::Pso{g.pso(nm), nm}; }
  Enc::Pso fc(const char* nm, const std::vector<std::pair<int, bool>>& fcs) { return Enc::Pso{g.pso_fc(nm, fcs), ""}; }
  BufRef splitk;  // split-K float partials, S * M <= kSplitRows
  BufRef tmp;     // the model's [max_tokens, hidden] bf16 scratch: mode 1 (add into C) goes through it on the qmm paths
  BufRef a8u, a8x;  // W4A8 activation scratch: uint8 [T, Kmax] and float2 (scale, sum) [T, Kmax/64]
  int a8_kmax = 0;  // Kmax the scratch is sized for (reserve_a8 grows it for wider GEMMs, e.g. the drafter's fc)
  // Grow the W4A8 activation scratch for a GEMM of K columns over up to max_tokens rows. The DFlash2 drafter's fc
  // has K = 5 x hidden = 25,600 > the target's widest (17,408): until 2026-11-01 its context append overflowed
  // a8u/a8x whenever it ran more than ~0.68 x max_tokens rows (a prompt's prefill chunk), corrupting the context
  // ring with NaN; on the M4 Pro this drafted junk (1.0 tokens/cycle) and the server emitted garbage.
  void reserve_a8(int K) {
    if (!use_w4a8 || K <= a8_kmax) return;
    g.release(a8u.buf);  // with a residency set the replaced scratch would stay allocated (refactor P1)
    g.release(a8x.buf);
    a8u = g.alloc((size_t)max_tokens * K);
    a8x = g.alloc((size_t)max_tokens * (K / 64) * 8);
    a8_kmax = K;
  }
  // QA8 auto: on with neural accelerators for the 27B-class models unless PF8 is forced (PF8=1). It beats both MLX's
  // bf16 qmm and PF8 on the Studio (16k prefill 1,842 / 2,432 / 2,680 tok/s) without PF8's int8 copies, so an auto
  // PF8 stays off where QA8 is on.
  // Needs the flipped 4-bit linears flip_weights lists (W4A8=0 skips it, and an 8-bit checkpoint has none): auto is off.
  int qa8_auto() const {
    bool has4 = false;
    for (const QLinear* q : pf8_list) has4 |= q->bits == 4 && q->K % 256 == 0;
    return g.nax && !no_qa8 && pf8_on <= 0 && has4 ? 1 : 0;
  }
  // PF8 (kernels/linear/pf8.metal, engine-pf 2026-11-02): for steps of >= PF8_MIN rows (default 512) the linears run as
  // one int8 x int8 matmul2d over all of K on Hadamard-rotated, per-row-scaled copies (activations rotated and
  // quantized per row per step). The copies are built at load (int8: 2x the 4-bit weights' bytes: 27B +22.7 GiB,
  // Flash-Next ~+3 GiB). Default (server, tools/server.mm): auto for the 27B-class models (on when the KV pool left after
  // the copies still holds max_running x max_ctx; tools: on with >= 40 GiB working set), OFF for Flash-Next (PF8=1
  // enables it: +9% prefill, but its 32k tail moved to KL 0.0229 vs 0.0205). PF8=0 / PF8=1 override. Studio 16k: 27B
  // 1,841 -> 2,555 tok/s, Flash-Next 4,279 -> 4,677; M5 Pro 8k: 27B 424-463 -> 823-837 (2 Nov 2026).
  // pf8_on (-1: auto: the server decides by KV room; tools by machine), pf8_min, pf8_tile: RoutePolicy.
  static inline bool pf8_defer = false;  // set by the server before construction: leave an auto PF8 undecided
  std::vector<QLinear*> pf8_list;
  // K <= 32,768: pf8_act holds two 512-blocks per simdgroup and launches at most 32 simdgroups (R02 audit)
  bool pf8_eligible(const QLinear* q) const {
    return (q->bits == 4 || q->bits == 8) && q->K % 512 == 0 && q->K <= 32768 && !q->ldk && q->N > 0;
  }
  size_t pf8_estimate() const {  // bytes pf8_prepare would allocate
    size_t b = 0;
    int mk = 0;
    for (const QLinear* q : pf8_list)
      if (pf8_eligible(q) && q->r8.buf == nil) { b += (size_t)q->N * q->K + (size_t)q->N * 4; mk = std::max(mk, q->K); }
    return b + (size_t)max_tokens * mk + (size_t)max_tokens * 4;
  }
  BufRef pf8_sgn, pf8_a, pf8_sx;  // pf8_maxk: RoutePolicy (the routes read it)
  size_t pf8_bytes = 0;
  void pf8_prepare(const std::vector<QLinear*>& ws) {
    if (pf8_sgn.buf == nil) {
      pf8_sgn = g.alloc(512 * 4);
      uint32_t h = 0x9E3779B9u;  // fixed signs (xorshift)
      for (int i = 0; i < 512; i++) {
        h ^= h << 13; h ^= h >> 17; h ^= h << 5;
        pf8_sgn.ptr<float>()[i] = (h >> 7) & 1 ? 1.f : -1.f;
      }
    }
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    for (QLinear* q : ws) {
      if (!pf8_eligible(q) || q->r8.buf != nil) continue;
      id<MTLBuffer> b = g.alloc((size_t)q->N * q->K + (size_t)q->N * 4);
      q->r8 = BufRef(b, 0);
      q->r8s = BufRef(b, (size_t)q->N * q->K);
      pf8_bytes += (size_t)q->N * q->K + (size_t)q->N * 4;
      struct { int K, bits, xr; } a{q->K, q->bits, q->flipped ? (q->bits == 4 ? 8 : 0x80) : 0};
      e.k("pf8_wrot").buf(0, q->wq).buf(1, q->s).buf(2, q->b).buf(3, pf8_sgn).buf(4, q->r8).buf(5, q->r8s).args(6, a);
      e.groups(S3(q->N), S3(32 * std::min(16, q->K / 512)));
      pf8_maxk = std::max(pf8_maxk, q->K);
    }
    e.end();
    [cb commit];
    [cb waitUntilCompleted];
    if (pf8_maxk) {
      pf8_a = g.alloc((size_t)max_tokens * pf8_maxk);
      pf8_sx = g.alloc((size_t)max_tokens * 4);
    }
  }
  bool pf8_route(const QLinear& W, int M) const { return RoutePolicy::pf8_route(shape(W), M, a8_ready); }
  void pf8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int nb = W.K / 512, nsg = std::min(32, (nb + 1) / 2);
    struct { int K, lda; } aa{W.K, W.K};
    e.k("pf8_act").buf(0, A).buf(1, pf8_sgn).buf(2, pf8_a).buf(3, pf8_sx).args(4, aa);
    e.groups(S3(M), S3(32 * nsg));
    struct { int M, N, K, ldc; } ga{M, W.N, W.K, W.N};
    const int TM = pf8_tile == 1 ? 64 : 128, TN = pf8_tile == 2 ? 64 : 128, NS = pf8_tile == 0 ? 8 : 4;
    e.k(pso(1, {TM, TN, NS, mode}, [&] {
      char nm[32];
      snprintf(nm, sizeof nm, "pf8_%dx%ds%d_m%d", TM, TN, NS, mode);
      return named(nm);
    })).buf(0, pf8_a).buf(1, W.r8).buf(2, pf8_sx).buf(3, W.r8s).buf(4, C).args(5, ga);
    e.groups(S3((M + TM - 1) / TM, (W.N + TN - 1) / TN), S3(32 * NS));
  }
  // QA8 (kernels/linear/qa8.metal, engine-a8 2026-11-04; after oMLX 0.7.4's oq_a8_nax, Apache-2.0): prefill GEMMs of >= QA8_MIN
  // rows as int8 activations (one scale per row per 64-group, as W4A8) x the checkpoint's own packed 4-bit weights,
  // decoded in registers into 16x32x16 int8 matmul2d fragments. No weight copy (PF8 needs +22.7 GiB on the 27B).
  // QA8=0/1 forces; -1 = auto (decided by the server / the tools in qa8_auto). PF8 takes precedence where it is on.
  // Not for Flash-Next (qwen4: mixed 4/8-bit, PF8 cost it quality there; not gated).
  // qa8_on, qa8_min, qa8_tile (index into kQa8Tiles; -1: per machine), qa8_rf, qa8_kmax: RoutePolicy.
  static constexpr int kQa8Tiles[][2] = {{1, 2}, {2, 2}, {4, 2}, {2, 4}, {4, 4}, {1, 4}, {8, 2}};  // (WM, WN): 32 WM x 32 WN
  BufRef qa8u, qa8x;
  bool qa8_route(const QLinear& W, int M) const { return RoutePolicy::qa8_route(shape(W), M, a8_ready); }
  void qa8_prepare() {  // activation scratch for the widest 4-bit linear (int8 [T, K] + float2 [K/64, T])
    int mk = 0;
    for (QLinear* q : pf8_list) if (q->bits == 4) mk = std::max(mk, q->K);
    if (mk <= qa8_kmax) return;
    qa8u = g.alloc((size_t)max_tokens * mk);
    qa8x = g.alloc((size_t)max_tokens * (mk / 64) * 8 * (qa8_g32 ? 2 : 1));
    qa8_kmax = mk;
  }
  size_t qa8_bytes() const { return (size_t)max_tokens * qa8_kmax + (size_t)max_tokens * (qa8_kmax / 64) * 8 * (qa8_g32 ? 2 : 1); }
  // QA8_G32 (lane pf082m, opt-in Approx): two int8 activation scales per 64-group (codes 0-7 / 8-15 of each 16-run, the
  // GEMM's K steps 0-1 / 2-3), for QA8 and QA8_W8. Tiles (1,2) (2,2) (4,2) (2,4) only, column tiles fastest.
  bool qa8_g32 = knob::on(KN::QA8_G32);
  void qa8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    struct { int M, K, lda; } qa{M, W.K, W.K};
    e.k(qa8_g32 ? "qa8_quant_g32" : "qa8_quant").buf(0, A).buf(1, qa8u).buf(2, qa8x).args(3, qa);
    e.threads(S3(W.K / 64 * 32, M), S3(256));
    // Default tile per GPU size, column tiles fastest (decode_test gemmcmp at 2,048 rows, x MLX's bf16 qmm; NOTES
    // 2026-11-04): Studio (80 cores) 128x64 1.61 (field 1.40-1.61); M5 Pro (20) 64x64 1.60 (1.46-1.60); M6 (12) 64x64
    // 2.22 (1.85-2.30; 128x64 is its worst). The tile does not change the results (each output's sums run in order).
    const int ti0 = qa8_tile >= 0 && qa8_tile < (int)(sizeof kQa8Tiles / sizeof kQa8Tiles[0]) ? qa8_tile : g.cores >= 30 ? 2 : 1;
    const int ti = qa8_g32 && ti0 > 3 ? 2 : ti0;
    const bool rf = qa8_rf >= 0 && !qa8_g32 ? qa8_rf : false;
    const int WM = kQa8Tiles[ti][0], WN = kQa8Tiles[ti][1];
    const int BM = 32 * WM, BN = 32 * WN, tm = (M + BM - 1) / BM, tn = (W.N + BN - 1) / BN;  // N % 32 == 0
    struct { int M, N, K; uint32_t xr; int tiles_x; } ga{M, W.N, W.K, W.flipped ? 0x88888888u : 0u, tm};
    if (qa8_g32) {
      char nm[40];
      snprintf(nm, sizeof nm, "qa8h_%dx%d_m%d_rf0", WM, WN, mode);
      e.k(nm).buf(0, qa8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, qa8x).buf(5, C).args(6, ga);
      e.groups(S3(tn, tm), S3(32 * WM * WN));
      return;
    }
    e.k(pso(2, {WM, WN, mode, rf}, [&] {
      char nm[40];
      snprintf(nm, sizeof nm, "qa8_%dx%d_m%d_rf%d", WM, WN, mode, rf ? 1 : 0);
      return named(nm);
    })).buf(0, qa8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, qa8x).buf(5, C).args(6, ga);
    if (rf) e.groups(S3(tm * tn), S3(32 * WM * WN));
    else e.groups(S3(tn, tm), S3(32 * WM * WN));
  }
  // QA8_W8 (lane pf082m, opt-in Approx): prefill GEMMs of >= QA8_MIN rows on 8-bit weights as int8 activations (one
  // scale per row per 64-group, natural K order: qa8_quant_nat) x the checkpoint's 8-bit codes made signed in registers
  // (qa8_gemm<..., W8>). For Qwen4-35B-A3B's dense 8-bit linears, where QA8 (4-bit only) never engages.
  bool qa8w8_on = knob::on(KN::QA8_W8);  // the model narrows it (Qwen35: Qwen4-35B-A3B unless the user set it)
  BufRef w8u, w8x;
  int w8_kmax = 0;
  void qa8w8_prepare(int kmax) {
    if (!qa8w8_on || kmax <= w8_kmax) return;
    w8u = g.alloc((size_t)max_tokens * kmax);
    w8x = g.alloc((size_t)max_tokens * (kmax / 64) * 8 * (qa8_g32 ? 2 : 1));
    w8_kmax = kmax;
  }
  const bool w8_q1 = knob::on(KN::QA8_W8_Q1);
  BufRef w8_last;  // the input the int8 rows in w8u were made from (qa8w8)
  int w8_last_m = 0, w8_last_k = 0;
  uint64_t w8_calls = 0;  // QA8_W8 GEMMs encoded: a caller checks that its own GEMM took this path before setting w8_ready
  bool w8_ready = false;  // set by a caller whose previous QA8_W8 GEMM had the same input rows and K; cleared by qa8w8
  bool qa8w8_takes(const QLinear& W, int M) const {
    return qa8w8_on && g.nax && W.bits == 8 && M >= qa8_min && M <= max_tokens && !W.ldk && !W.tiled && !W.no_a8 &&
           W.K % 256 == 0 && W.N % 32 == 0 && W.K <= w8_kmax;
  }
  void qa8w8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    struct { int M, K, lda; } qa{M, W.K, W.K};
    // w8_ready: the caller says this input is the previous GEMM's; reuse the int8 rows only if the previous QA8_W8 GEMM
    // really quantised this buffer, offset, M and K (another path, e.g. a Neural Engine in_proj, may have run instead)
    const bool reuse = w8_ready && w8_last.buf == A.buf && w8_last.off == A.off && w8_last_m == M && w8_last_k == W.K;
    w8_last = A, w8_last_m = M, w8_last_k = W.K;
    w8_calls++;
    if (reuse) {
    } else if (qa8_g32) {
      e.k("qa8_quant_nat_g32").buf(0, A).buf(1, w8u).buf(2, w8x).args(3, qa);
      e.threads(S3(W.K / 64 * 32, M), S3(256));
    } else if (w8_q1) {  // QA8_W8_Q1=1: the 2-values-a-lane quantiser (A/B only; same bytes)
      e.k("qa8_quant_nat").buf(0, A).buf(1, w8u).buf(2, w8x).args(3, qa);
      e.threads(S3(W.K / 64 * 32, M), S3(256));
    } else {
      e.k("qa8_quant_nat8").buf(0, A).buf(1, w8u).buf(2, w8x).args(3, qa);
      e.threads(S3(W.K / 8, M), S3(256));
    }
    const int ti = qa8_tile >= 0 && qa8_tile < 4 ? qa8_tile : g.cores >= 30 ? 2 : 1;  // QA8WT / QA8HT: tiles 0-3
    const int WM = kQa8Tiles[ti][0], WN = kQa8Tiles[ti][1];
    const int BM = 32 * WM, BN = 32 * WN, tm = (M + BM - 1) / BM, tn = (W.N + BN - 1) / BN;
    struct { int M, N, K; uint32_t xr; int tiles_x; } ga{M, W.N, W.K, W.flipped ? 0u : 0x80808080u, tm};
    char nm[40];
    snprintf(nm, sizeof nm, qa8_g32 ? "qa8w8h_%dx%d_m%d_rf0" : "qa8w8_%dx%d_m%d_rf0", WM, WN, mode);
    e.k(nm).buf(0, w8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(4, w8x).buf(5, C).args(6, ga);
    e.groups(S3(tn, tm), S3(32 * WM * WN));
    w8_ready = false;
  }
  // Flip quantized weights in place for the integer tensor path (each underlying matrix exactly once).
  void flip(const std::vector<QLinear*>& ws) {
    if (!use_w4a8) return;
    id<MTLCommandBuffer> cb = [g.queue commandBuffer];
    Enc e(g, cb);
    for (QLinear* q : ws) {
      if ((q->bits != 4 && q->bits != 8) || q->K % 512 || q->flipped) continue;
      FlipArgs a{(uint32_t)((size_t)q->N * q->K * q->bits / 32), q->bits == 4 ? 0x88888888u : 0x80808080u};
      e.k("w_flip").buf(0, q->wq).args(1, a);
      e.threads(S3(a.n32), S3(256));
      q->flipped = true;
    }
    e.end();
    [cb commit];
    [cb waitUntilCompleted];
  }
  void w4a8(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, bool defer = false) {
    const int kg = W.K / 64;
    if (!a8_ready) {
      A8Args qa{M, W.K};
      e.k("a8_quant").buf(0, A).buf(1, a8u).buf(2, a8x).args(3, qa);
      e.threads(S3(kg * 32, M), S3(256));
    }
    a8_ready = false;
    // Row tile 32, except 16 for M <= 16 (one 5-row verify block: 22.5 -> 20.4 ms per step, more threadgroups in
    // flight on a bandwidth-bound shape). W4A8_TM / W4A8_TN to retest.
    const int TMe = route::lazy_w4a8_tm(), TNe = route::lazy_w4a8_tn();
    const int TM = TMe ? TMe : M <= 16 ? 16 : 32;
    const int TN = TM == 16 ? TNe : 128, tn = (W.N + TN - 1) / TN, tm = (M + TM - 1) / TM, tiles = tn * tm;
    int S = 1;
    // Split K below 480 tiles on the 80-core Ultra; small GPUs have enough tiles sooner (M5 Pro best at 60-120,
    // M6 best without splitting: 3 x cores = 36 skips N=5120's 40 tiles).
    const int split_below = route::lazy_w4a8_split_tiles(g.cores);
    const int split_cape = route::lazy_w4a8_split_cap();
    // Fewer, larger splits pay off (Ultra, 8-row verify: cap 2560 -> 480 took the step 25.4 -> 24.2 ms; 40 rows best
    // at 960). Scaled by core count: 6x / 12x cores.
    const int split_cap = split_cape ? split_cape : (TM == 16 ? 6 : 12) * g.cores;
    if (mode != 2 && tiles < split_below)  // narrow outputs (N=5120: 40 tiles per 32 rows) split K over groups
      for (int c : {8, 4, 2})
        if (kg % c == 0 && tiles * c <= split_cap && c * M <= kSplitRows && W.N <= kSplitMaxN) { S = c; break; }
    W4A8Args a{M, W.N, W.K, kg / S, S};
    const int NSGe = route::lazy_w4a8_nsg();  // simdgroups per tile (experiment)
    const int NSGw = route::lazy_w4a8_nsgw();  // simdgroups for 32/64-row tiles (experiment)
    const int NSG = W.bits != 4 ? 4 : TM == 16 ? NSGe : TM == 64 ? 8 : NSGw;
    const int md = S > 1 ? 3 : mode;
    e.k(pso(3, {TM, TN, NSG, W.bits, md}, [&] {
      char name[32];
      if (NSG != 4) snprintf(name, sizeof name, "w4a8_%dx%ds%d_m%d", TM, TN, NSG, md);
      else snprintf(name, sizeof name, "w%da8_%dx%d_m%d", W.bits, TM, TN, md);
      return named(name);
    })).buf(0, a8u).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, a8x).buf(6, S > 1 ? splitk : C).args(7, a);
    e.groups(S3(tm, tn, S), S3(32 * NSG));
    if (S > 1 && defer) {
      pending = PendingSplit{C, M, W.N, S};
      return;
    }
    if (S > 1) {
      ReduceArgs ra{M, W.N, S, mode == 1};
      e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
      e.threads(S3(W.N, M), S3(256));
    }
  }

  // Tile for mlx_qmm_sg by M (M3 Ultra, ms per 27B step over all linears; W4A8 in brackets): the kernel is MMA-bound
  // (~20 ms + 2.2 ms per tile row), so the tile that pads M least wins, but a partial tile pays for MLX's bounds-checked
  // loads, so the 1x4 copy (mlx_qmm_sgw, BM in steps of 8) is used only where M fills it exactly. 12/16 rows 2x2
  // 16x64x16 61.5/54.0 [63.9/59.4]; 20/32 rows 2x2 32x64x16 ~89.5 [102.5/97.3]; 24 rows 1x4 24x32 81.0 [102.8];
  // 40/48 rows 1x4 109.2/124.5, other 33..47 2x2 16x64x32 ~134 [~163 as 32x32x32]; 49..64 2x2 32x64x32 158 [161];
  // above 64, MLX's default 32x32x32.
  // fine (SG_TILES, 2026-11-15; M3 Max, the same measure, the table above -> this one): there the 1x4 copy costs ~15 ms
  // + 28 ms per row tile + 5.4 ms per tile row, a partial tile as much as a full one at BM 8/16/32 and 4-6% more at BM
  // 24/40/48/56 (their 4-per-thread loader), which still beats every coarser tile. So M rounds up to 8 rows through 56:
  // 6/7/8 rows 109/136/136 (qmv_wide, two tiles) -> 86; 9/10 rows 162/164 -> 125; 12/16 rows 135/132 -> 125; 17/20 rows
  // 219/220 -> 175/177; 28/32 rows 228/226 -> 217/219; 33/36 rows 343 -> 268/271; 44 rows 346 -> 318; 49/52/56 rows
  // 402/403/404 -> 367/369/347. 57..64 rows stay 2x2 32x64x32 (406; a 64-row 1x4 tile 442, two 32-row ones 411). Above
  // 64 rows a row tile costs kSgRow ms (5.84 / 5.57 / 5.54 / 5.66 per row) and the cheapest padded total wins: 72/80
  // rows 605/607 -> 495/485 (two 40-row tiles), 96 rows 605 -> 574, 104/112 rows 787/788 -> 681/664 (two 56-row tiles),
  // 120 rows 791 -> 712, 168 rows 1165 -> 975; 128 and 256 rows stay 32x32x32 (786/1540; 920/1596 in 40-row tiles);
  // 512/1024/2048 rows 3027/6016/12016 -> 2934/5825/11453.
  static constexpr int kSgRow[4][2] = {{32, 187}, {40, 223}, {48, 266}, {56, 317}};  // (tile rows, ms per row tile)
  static void sg_tile(int M, bool fine, bool& sgw, int& bm, int& bk, int& bn) {
    sgw = false, bk = 64;
    if (fine && M <= 56) sgw = true, bm = (M + 7) / 8 * 8, bn = 32;
    else if (fine && M > 64) {
      int best = 0, cost = 1 << 30;
      for (int i = 0; i < 4; i++)
        if (const int c = (M + kSgRow[i][0] - 1) / kSgRow[i][0] * kSgRow[i][1]; c < cost) best = i, cost = c;
      if (best) sgw = true, bm = kSgRow[best][0], bn = 32;
      else bm = 32, bk = 32, bn = 32;
    }
    else if (M == 24 || M == 40 || M == 48) sgw = true, bm = M, bn = 32;
    else if (M <= 16) bm = 16, bn = 16;
    else if (M <= 32) bm = 32, bn = 16;
    else if (M <= 48) bm = 16, bn = 32;
    else if (M <= 64) bm = 32, bn = 32;
    else bm = 32, bk = 32, bn = 32;
  }
  // Rows the wide linears compute for a step of T rows: they run whole row tiles, so rows up to this count add nothing
  // to the GEMMs (the scheduler's SPEC_FILL spends them as verify rows). T where rows are not padded. The tile stays
  // the same for every count in between (sg_tile's costs only grow with M; W4A8 and QA8 tiles are fixed per regime).
  int fill_rows(int T) const {
    if (!g.nax) {
      if (!sg_tiles || knob::raw(KN::SG_BM) || T < sg_min || T <= wide_max) return T;
      bool sgw;
      int bm, bk, bn;
      sg_tile(T, true, sgw, bm, bk, bn);
      return (T + bm - 1) / bm * bm;
    }
    if (use_w4a8 && T > qmv_max && T < w4a8_max) {  // w4a8: 16-row tiles through 16 rows, 32 above
      const int TMe = route::lazy_w4a8_tm();
      const int TM = TMe ? TMe : T <= 16 ? 16 : 32;
      return std::min((T + TM - 1) / TM * TM, w4a8_max - 1);
    }
    if (qa8_on > 0 && T >= qa8_min) {  // qa8: 32 * WM rows per tile, the same choice as there
      const int ti = qa8_tile >= 0 && qa8_tile < (int)(sizeof kQa8Tiles / sizeof kQa8Tiles[0]) ? qa8_tile : g.cores >= 30 ? 2 : 1;
      const int BM = 32 * kQa8Tiles[ti][0];
      return std::min((T + BM - 1) / BM * BM, max_tokens);
    }
    return T;
  }

  // MLX's NAX quantized matmul (patched: buffer 11 = the weight row length of a K-slice view); mode 1 adds into C.
  void mlx_qmm(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, int bm) {
    char name[48];
    if (!g.nax) {  // no neural accelerators: MLX's simdgroup qmm (tile per sg_tile, 128 threads)
      int bm = sg_bm, bk = sg_bk, bn = sg_bn;
      bool sgw = sg_w;
      if (!knob::set(KN::SG_BM)) sg_tile(M, sg_tiles, sgw, bm, bk, bn);
      if (W.ldk && !sgw) sgw = true, bm = bm == 16 ? 16 : 32, bn = 32;  // K-slice views: only the 1x4 copy takes ldw
      const BufRef& out = mode == 1 ? tmp : C;
      e.k(pso(4, {sgw, W.bits, sgw ? W.N % bn == 0 : bm == 32 && bk == 32 && bn == 32 ? W.N % 32 == 0 : W.N % bn == 0, bm, bk, bn,
                  W.flipped}, [&] {
        if (sgw)
          snprintf(name, sizeof name, "mlx_qmm_sgw_b%d_al%s_%dx%d", W.bits, W.N % bn == 0 ? "true" : "false", bm, bn);
        else if (bm == 32 && bk == 32 && bn == 32)
          snprintf(name, sizeof name, "mlx_qmm_sg_b%d_al%s", W.bits, W.N % 32 == 0 ? "true" : "false");
        else
          snprintf(name, sizeof name, "mlx_qmm_sg_b%d_al%s_%dx%dx%d", W.bits, W.N % bn == 0 ? "true" : "false", bm, bk, bn);
        return fc(name, {{40, W.flipped}});
      })).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M);
      if (sgw) { int ldw = W.ldk ? W.ldk : W.K; e.args(8, ldw); }
      e.groups(S3((W.N + bn - 1) / bn, (M + bm - 1) / bm), S3(128));
      if (mode == 1) {
        ActArgs aa{W.N};
        e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
        e.threads(S3(W.N, M), S3(256));
      }
      return;
    }
    const BufRef& out = mode == 1 ? tmp : C;
    int zero = 0;
    const int big = bm == 64 ? qmm_big(M, W.bits) : 0;  // QMM_BM128
    if (big) bm = 128;
    e.k(pso(5, {W.bits, bm + big, W.N % 64 == 0, W.flipped}, [&] {
      if (big) snprintf(name, sizeof name, "mlx_qmm_b%d_bm128_w%d_al%s", W.bits, big == 1 ? 4 : 2, W.N % 64 == 0 ? "true" : "false");
      else snprintf(name, sizeof name, "mlx_qmm_b%d_bm%d_al%s", W.bits, bm, W.N % 64 == 0 ? "true" : "false");
      return fc(name, {{40, W.flipped}});
    })).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M);
    e.args(8, zero).args(11, W.ldk);  // patched: activation / weight row lengths (0 = K)
    e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm), S3(bm == 16 ? 64 : big == 1 ? 256 : 128));
    if (mode == 1) {
      ActArgs aa{W.N};
      e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
      e.threads(S3(W.N, M), S3(256));
    }
  }
  // NAX qmm row tile by M: 16 (QMM_BM16, 2 simdgroups: same bits as the 32-row tile's rows 0..15), 32, 64.
  const bool qmm_bm16 = knob::on(KN::QMM_BM16);
  int qmm_bm(int M) const { return M <= 16 && qmm_bm16 ? 16 : M <= 32 ? 32 : 64; }
  // QMM_BM128 (gap-prefill): 128-row tiles at M >= QMM_BM128_MIN (1: 8 simdgroups, 2: 4 simdgroups); read per call so
  // decode_test's BENCH_VARIANTS can switch it on one load
  int qmm_big(int M, int bits) const {
    const int v = knob::i(KN::QMM_BM128);
    return v >= 1 && v <= 2 && (bits == 4 || bits == 8) && M >= knob::i(KN::QMM_BM128_MIN) ? v : 0;
  }

  // The routing's view of a linear (route.h).
  static route::Shape shape(const QLinear& W) {
    route::Shape s;
    s.N = W.N, s.K = W.K, s.bits = W.bits, s.ldk = W.ldk, s.flipped = W.flipped, s.r8 = W.r8.buf != nil;
    return s;
  }
  // defer: a split-K residual (mode 1) result may leave its reduce to the next rmsnorm_for of C.
  // Flipped weights: qmv4/qmv8 (xr), WxA8, and MLX's qmm / our split-K (function constant 40) all flip back; the
  // capability table (route.h) aborts a route that would give them to a kernel that cannot.
  // WxA16 (kernels/linear/wxa16.metal): bf16 activations x unflipped 4/8-bit weights on matmul2d, 16-row tiles, fp32
  // accumulation and an fma epilogue; a row's bits do not depend on the other rows or on M (the split depends on the
  // weight shape only). WXA16_MIN..WXA16_MAX rows on NAX GPUs; WXA16_MIN = 1 also takes the decode row.
  int wx_min = knob::i(KN::WXA16_MIN);  // the model may set its context default (Qwen35::knobs: Qwen4 on 16..39-core NAX GPUs)
  const int wx_max = knob::i(KN::WXA16_MAX);
  const int wx_tn = knob::i(KN::WXA16_TN), wx_nsg = knob::i(KN::WXA16_NSG), wx_split = knob::i(KN::WXA16_SPLIT);
  BufRef wx_xs;  // float [16, K/64] group sums of the activations
  const int wxp_min = knob::i(KN::WXA16P_MIN), wxp_tm = knob::i(KN::WXA16P_TM), wxp_nsg = knob::i(KN::WXA16P_NSG);
  BufRef wxp_xs; size_t wxp_cap = 0;
  bool wxp_takes(const QLinear& W, int M) const {
    return g.nax && wxp_min > 0 && M >= wxp_min && !W.flipped && !W.ldk && W.bits == 4 && W.K % 64 == 0 && W.N % 32 == 0 && !a8_ready;
  }
  void wxa16p(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int kg = W.K / 64;
    const size_t need = (size_t)M * kg * 4;
    if (need > wxp_cap) { if (wxp_xs.buf) g.release(wxp_xs.buf); wxp_xs = g.alloc(need); wxp_cap = need; }
    struct { int M, K; } xa{M, W.K};
    e.k("wxa16_xsum").buf(0, A).buf(1, wxp_xs).args(2, xa);
    e.threads(S3(kg * 32, M), S3(256));
    const int TM = wxp_tm == 32 ? 32 : 64, NSG = TM == 32 ? 4 : wxp_nsg == 8 ? 8 : 4;
    struct { int M, N, K, gps, split; } a{M, W.N, W.K, kg, 1};
    char name[40];
    snprintf(name, sizeof name, "w4a16p_%dx128s%d_m%d", TM, NSG, mode);
    e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, wxp_xs).buf(6, C).args(7, a);
    e.groups(S3((M + TM - 1) / TM, (W.N + 127) / 128, 1), S3(32 * NSG));
  }
  int wx_tiled = knob::i(KN::WXA16_TILED);  // -1: the model decides (Qwen35: dense Qwen on NAX, exact)
  int wx_rmax = knob::i(KN::WXA16T_RMAX);  // wxa16t up to this many rows (ROW_INV raises it to ROW_INV_ROWS unless set)
  // Move 4-bit linears tile-major in place (through one scratch copy, released after): values unchanged, layout only.
  void tile(const std::vector<QLinear*>& ws) {
    if (wx_tiled <= 0 || !g.nax) return;
    size_t mx = 0;
    for (QLinear* q : ws) if (q->bits == 4 && !q->flipped && !q->ldk && q->K % 64 == 0 && q->N % 32 == 0) mx = std::max(mx, (size_t)q->N * q->K / 2);
    if (!mx) return;
    BufRef tmpw = g.alloc(mx);
    const int t64_min = knob::i(KN::WXA16T_64);
    const int stile_min = knob::i(KN::WXA16T_STILE);
    int n = 0, n64 = 0;
    for (QLinear* q : ws) {
      if (q->bits != 4 || q->flipped || q->ldk || q->K % 64 || q->N % 32 || q->tiled) continue;
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      Enc e(g, cb);
      const uint32_t nv = (uint32_t)((size_t)q->N * q->K / 32);
      e.k("copy_u4").buf(0, q->wq).buf(1, tmpw).args(2, nv);
      e.threads(S3(nv), S3(256));
      struct { uint32_t N, K; } ra{(uint32_t)q->N, (uint32_t)q->K};
      q->t64 = t64_min > 0 && q->N >= t64_min;
      e.k(q->t64 ? "tile_repack64" : "tile_repack").buf(0, tmpw).buf(1, q->wq).args(2, ra);
      e.threads(S3(nv), S3(256));
      q->stile = q->t64 || (stile_min > 0 && q->N >= stile_min);
      if (q->stile) {  // scales and biases tile-major too (read by wxa16t_v and qmmt with function constant 42)
        const uint32_t ns = (uint32_t)((size_t)q->N * (q->K / 64)), nsv = ns / 8;
        struct { uint32_t N, K, l64; } rs{(uint32_t)q->N, (uint32_t)q->K, q->t64};
        for (BufRef* sb : {&q->s, &q->b}) {
          e.k("copy_u4").buf(0, *sb).buf(1, tmpw).args(2, nsv);
          e.threads(S3(nsv), S3(256));
          e.k("tile_repack_s64").buf(0, tmpw).buf(1, *sb).args(2, rs);
          e.threads(S3(ns), S3(256));
        }
      }
      e.end();
      [cb commit];
      [cb waitUntilCompleted];
      q->tiled = true;
      n++, n64 += q->t64;
    }
    g.release(tmpw.buf);
    fprintf(stderr, "inferd: WXA16_TILED: %d linears moved tile-major, %d of them in 64-row tiles (scratch %.2f GiB, released)\n", n,
            n64, mx / 1073741824.0);
  }
  // QMMT_GLU: the gate_up linear ([gate; up], N = 2I) with silu(gate) * up in qmmt's epilogue, into C = [M, I]. Returns
  // false (nothing encoded) when the step does not take qmmt or the layout does not fit; the caller then runs gemm +
  // silu_mul. Same bits as that pair.
  bool glu(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M) {
    static const int on = knob::i(KN::QMMT_GLU);
    static const int ptm = knob::i(KN::WXA16T_PTM);
    const int rmax = wx_rmax;
    static const int qbm = knob::i(KN::QMMT_BM), qswz = knob::i(KN::QMMT_SWZ);
    if (!on || !W.tiled || W.t64 || W.ldk || W.bits != 4 || W.N % 64 || !(M > rmax && ptm == 0)) return false;
    flush_split(e);
    const int bm = M <= 32 ? 32 : qbm >= 128 && M >= 128 ? 128 : 64;
    char qn[48];
    snprintf(qn, sizeof qn, "qmmt_b4_bm%d_altrue", bm);
    e.k(g.pso_fc(qn, {{40, false}, {41, false}, {42, W.stile}, {43, false}, {44, qswz != 0}, {45, true}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, C).args(5, W.K).args(6, W.N).args(7, M).args(8, 0);
    e.groups(S3(W.N / 64, (M + bm - 1) / bm), S3(128));
    return true;
  }
  void wxa16t(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int kg = W.K / 64;
    // group sums for up to max_tokens rows x 1,024 groups, allocated once (a reallocation mid-step would free a
    // buffer an encoded dispatch still reads)
    if (!wxp_xs.buf) { wxp_cap = (size_t)max_tokens * 1024 * 4; wxp_xs = g.alloc(wxp_cap); }
    if (kg > 1024 || M > max_tokens) { fprintf(stderr, "wxa16t: M=%d K=%d over the group-sum scratch\n", M, W.K); exit(1); }
    struct { int M, K; } xa{M, W.K};
    static const int ptm = knob::i(KN::WXA16T_PTM), pnsg = knob::i(KN::WXA16T_PNSG);
    const int rmax = wx_rmax;
    // qmmt reads no group sums: the xsum pass is skipped for it (session 5: 0.8% of an exact prefill step, M5 Pro)
    if (!(M > rmax && ptm == 0)) {
      e.k("wxa16_xsum").buf(0, A).buf(1, wxp_xs).args(2, xa);
      e.threads(S3(kg * 32, M), S3(256));
    }
    if (M > rmax && ptm == 0) {  // qmmt: MLX's qmm arithmetic, tile-major loader (same bits as mlx_qmm_b4 at this bm)
      // QMMT_BM 128 (opt-in, session 5): 128-row tiles (4 x 2 16x16 accumulators per simdgroup) halve the dequantization
      // per MMA; each output element keeps the same K order and op shape (bits as at 64)
      static const int qbm = knob::i(KN::QMMT_BM), qswz = knob::i(KN::QMMT_SWZ);
      const int bm = M <= 32 ? 32 : qbm >= 128 && M >= 128 ? 128 : 64;
      static const int qbn = knob::i(KN::QMMT_BN);
      const int bn = qbn >= 128 && bm >= 64 ? 128 : 64;
      char qn[48];
      snprintf(qn, sizeof qn, bn == 128 ? "qmmt_b4_bm%d_bn128_al%s" : "qmmt_b4_bm%d_al%s", bm, W.N % bn == 0 ? "true" : "false");
      // mode 1 (residual add): in the epilogue (QMMT_ADD, default on; same bits as the scratch + add_inplace pair)
      static const bool qadd = knob::i(KN::QMMT_ADD) != 0;
      const bool fadd = mode == 1 && qadd;
      const BufRef& out = mode == 1 && !fadd ? tmp : C;
      const int ldw = W.ldk;  // a K-slice view (the GPU's share of the Neural Engine FFN split): the full row's groups
      e.k(g.pso_fc(qn, {{40, false}, {41, W.t64}, {42, W.stile}, {43, fadd}, {44, qswz != 0}})).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M).args(8, ldw);
      e.groups(S3((W.N + bn - 1) / bn, (M + bm - 1) / bm), S3(bn == 128 ? 256 : 128));
      if (mode == 1 && !fadd) {
        ActArgs aa{W.N};
        e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
        e.threads(S3(W.N, M), S3(256));
      }
      return;
    }
    if (W.ldk) { fprintf(stderr, "wxa16t: a K-slice view needs qmmt (M=%d <= WXA16T_RMAX)\n", M); exit(1); }
    if (M > rmax && ptm > 16) {
      if (W.t64 || W.stile) { fprintf(stderr, "wxa16t: WXA16T_PTM row tiles read 32-row tiles with MLX scales only\n"); exit(1); }  // prefill-sized steps: larger row tiles (bits differ from the 16-row tile; prefill only)
      const int TM = ptm >= 64 ? 64 : 32, PN = pnsg >= 8 ? 8 : 4, ptg = (W.N / 32 + PN - 1) / PN;
      struct { int M, N, K, gps, split; } pa{M, W.N, W.K, kg, 1};
      char pn[32];
      snprintf(pn, sizeof pn, "w4a16t%d_s%d_m%d", TM, PN, mode);
      e.k(pn).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, wxp_xs).buf(6, C).args(7, pa);
      e.groups(S3((M + TM - 1) / TM, ptg, 1), S3(32 * PN));
      return;
    }
    // Rows >= 3 (verify blocks) may take a restructured variant (WXA16T_V / WXA16T_VNSG): every variant and every NSG
    // computes each output element with the same op shape, group order and epilogue, so the choice may depend on M
    // without changing a row's bits (byte-checked). The split count below uses the NSG-2 tile count, never NSG.
    // 17..WXA16T_RMAX rows: 16-row tiles side by side (grid.x), every row with the same bits as a 1-row step.
    static const int wxv = knob::i(KN::WXA16T_V), vnsg = knob::i(KN::WXA16T_VNSG);
    static const int v64 = knob::i(KN::WXA16T_V64), nsg64 = knob::i(KN::WXA16T_NSG64), rows64 = knob::i(KN::WXA16T_64ROWS);
    // 64-row layout (WXA16T_64 linears): rows >= WXA16T_64ROWS take 16 x 64 x 64 ops (wxa16t_v<.., 64>), fewer rows
    // 16 x 32 x 64 ops on each half of a 64-row block (more simdgroups for the bandwidth-bound 1-row step). Tile-major
    // scales (stile) need wxa16t_v (V without the staged epilogue). Neither choice changes a row's bits.
    // Tile-major scales (wide linears, WXA16T_STILE): two matmuls in flight without the shared activation tile is best
    // there (M5 Pro 16 rows: gate_up 0.462 -> 0.422 ms, gdn.in_proj 0.237 -> 0.213); the narrow (N = 5120) linears keep
    // MLX's scale rows and V 6 / NSG 8 (tile-major scales made down 0.193 -> 0.202 ms at 1 row).
    // M6 (10 cores, already ~1.05x a 1-row pass at 16 rows): V 4 / NSG 8, 103.8 -> 101.2 ms; V 0 103.1
    static const int sv = knob::set(KN::WXA16T_SV) ? knob::i(KN::WXA16T_SV) : g.cores >= 16 ? 0 : 4;
    static const int snsg = knob::set(KN::WXA16T_SNSG) ? knob::i(KN::WXA16T_SNSG) : g.cores >= 16 ? 4 : 8;
    const bool tn64 = W.t64 && M >= rows64, vk = W.stile || W.t64;
    const int v = tn64 ? v64 : M >= 3 ? (vk ? sv & ~1 : wxv) : 0;
    const int NSG = tn64 ? nsg64 : v > 0 && vk ? snsg : v > 0 && vnsg > 0 ? vnsg : wx_tiled >= 8 ? 8 : wx_tiled >= 4 ? 4 : wx_tiled >= 2 ? 2 : 1;
    const int tgs = ((tn64 ? (W.N + 63) / 64 : W.N / 32) + NSG - 1) / NSG;
    const int tgs2 = (W.N / 32 + 1) / 2;  // the split rule's tile count (as at NSG 2), independent of the variant
    int S = 1;  // by shape only
    if (wx_split >= 0) S = wx_split > 1 && kg % wx_split == 0 && W.N <= kSplitMaxN ? wx_split : 1;
    else if (g.cores >= 16 && W.N <= kSplitMaxN) {  // 16+ cores (M5 Pro, 20): split up to 4 while it fills the GPU
      // M5 Pro, decode_test bench at 2k, 1 / 16 rows: the < 3 x cores rule 65.3 / 82.2 ms, S = 4 on every shape 60.1 /
      // 74.8 (qmv4 at 1 row 58.6). By shape and machine only, so a row's bits still do not depend on M.
      for (int c : {4, 2}) if (kg % c == 0 && tgs2 * c <= 64 * g.cores) { S = c; break; }
    } else if (tgs2 < route::lazy_w4a8_split_tiles(g.cores) && W.N <= kSplitMaxN)
      for (int c : {8, 4, 2}) if (kg % c == 0 && tgs2 * c <= 6 * g.cores) { S = c; break; }
    if (S > 1 && S * M > kSplitRows) S = 1;  // (prefill-sized M: no split; changes bits only between M classes > 64)
    struct { int M, N, K, gps, split; } a{M, W.N, W.K, kg / S, S};
    char name[32];
    if (tn64) snprintf(name, sizeof name, "w4a16t64_s%d_m%d_v%d", NSG, S > 1 ? 3 : mode, v);
    else if (v > 0 || vk) snprintf(name, sizeof name, "w4a16t_s%d_m%d_v%d", NSG, S > 1 ? 3 : mode, v);
    else snprintf(name, sizeof name, "w4a16t_s%d_m%d", NSG, S > 1 ? 3 : mode);
    // wxa16t_v declares function constants 41 / 42, so it must be specialised even when both are false
    auto pso = tn64 || v > 0 || vk ? g.pso_fc(name, {{41, W.t64}, {42, W.stile}}) : g.pso(name);
    e.k(pso).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, wxp_xs).buf(6, S > 1 ? splitk : C).args(7, a);
    e.groups(S3((M + 15) / 16, tgs, S), S3(32 * NSG));
    if (S > 1) {
      ReduceArgs ra{M, W.N, S, mode == 1};
      e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
      e.threads(S3(W.N, M), S3(256));
    }
  }
  bool wx_takes(const QLinear& W, int M) const {
    return g.nax && wx_min > 0 && M >= wx_min && M <= wx_max && !W.flipped && !W.ldk && (W.bits == 4 || W.bits == 8) &&
           W.K % 64 == 0 && W.N % 32 == 0 && !a8_ready;
  }
  int wx_splits(const QLinear& W) const {  // by shape only: the same rows get the same bits at every M
    const int kg = W.K / 64, TN = W.bits == 8 && wx_tn == 256 ? 128 : wx_tn, tiles = (W.N + TN - 1) / TN;
    if (wx_split >= 0) return wx_split > 1 && kg % wx_split == 0 && W.N <= kSplitMaxN ? wx_split : 1;
    if (tiles >= route::lazy_w4a8_split_tiles(g.cores) || W.N > kSplitMaxN) return 1;
    for (int c : {8, 4, 2})
      if (kg % c == 0 && tiles * c <= 6 * g.cores) return c;
    return 1;
  }
  void wxa16(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int kg = W.K / 64;
    if (!wx_xs.buf) wx_xs = g.alloc((size_t)16 * 1024 * 4);
    if (kg > 1024) { fprintf(stderr, "wxa16: K=%d over the group-sum scratch\n", W.K); exit(1); }
    struct { int M, K; } xa{M, W.K};
    e.k("wxa16_xsum").buf(0, A).buf(1, wx_xs).args(2, xa);
    e.threads(S3(kg * 32, M), S3(256));
    const int TN = W.bits == 8 && wx_tn == 256 ? 128 : wx_tn;
    const int NSG = TN == 32 ? 1 : TN == 64 ? std::min(wx_nsg, 2) : TN == 256 ? 4 : wx_nsg >= 4 ? 4 : 2;
    const int S = wx_splits(W);
    struct { int M, N, K, gps, split; } a{M, W.N, W.K, kg / S, S};
    char name[40];
    static const int stage = knob::i(KN::WXA16_STAGE);
    if (stage && W.bits == 4) {
      // instances (TN, NSG, KS): (128,4,2|4) (64,2,4|8|16) (64,4,8|16) (32,1,8|16|32); WXA16_TN / _NSG / _STAGE pick
      const int sTN = wx_tn, KS = stage, sNSG = sTN == 32 ? 1 : sTN == 128 ? 4 : wx_nsg >= 4 ? 4 : 2;
      const int sS = wx_splits(W);
      snprintf(name, sizeof name, "w4a16s_%ds%dk%d_m%d", sTN, sNSG, KS, sS > 1 ? 3 : mode);
      struct { int M, N, K, gps, split; } as{M, W.N, W.K, kg / sS, sS};
      e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, wx_xs).buf(6, sS > 1 ? splitk : C).args(7, as);
      e.groups(S3((M + 15) / 16, (W.N + sTN - 1) / sTN, sS), S3(32 * sNSG));
      if (sS > 1) {
        ReduceArgs ra{M, W.N, sS, mode == 1};
        e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
        e.threads(S3(W.N, M), S3(256));
      }
      return;
    }
    snprintf(name, sizeof name, "w%da16_%ds%d_m%d", W.bits, TN, W.bits == 8 && TN == 128 ? 4 : NSG, S > 1 ? 3 : mode);
    e.k(name).buf(0, A).buf(1, W.wq).buf(2, W.s).buf(3, W.b).buf(5, wx_xs).buf(6, S > 1 ? splitk : C).args(7, a);
    e.groups(S3((M + 15) / 16, (W.N + TN - 1) / TN, S), S3(32 * (W.bits == 8 && TN == 128 ? 4 : NSG)));
    if (S > 1) {
      ReduceArgs ra{M, W.N, S, mode == 1};
      e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
      e.threads(S3(W.N, M), S3(256));
    }
  }
  void gemm(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode, bool defer = false) {
    flush_split(e);
    // FN_NATIVE_VERIFY (fn-decode): 3-4 rows (MTP verify blocks) of a native-width linear on qmvs, every row per
    // weight read, instead of MLX's qmm on the widened 8-bit copy (fp32 accumulation, a different order)
    // 2 (default, 22 Nov): qmvsh_r2 (bf16 activations in registers, 2 rows per threadgroup column; each row's bits
    // equal qmvs_r1's, so verify rows get the decode rows' dense outputs); 1: qmvs_r4 (spills, slower)
    static const int nat_ver = knob::i(KN::FN_NATIVE_VERIFY);
    if (nat_ver && W.nsegs && W.bits == 8 && M >= 3 && M <= (nat_ver == 2 ? 8 : 4) && !a8_ready) {
      GemmArgs an{M, W.N, W.K, 0};
      struct { int n; } sa{W.nsegs};
      char nm[24];
      const int R = nat_ver == 2 ? 2 : 4;
      const bool st = nat_ver == 2 && W.st.buf != nil;  // FN_STILE: tile-major scales (qmvsth, the same bits)
      if (W.stn && !st) { fprintf(stderr, "FN_STILE 2 needs FN_NATIVE_VERIFY 2\n"); exit(1); }
      snprintf(nm, sizeof nm, nat_ver == 2 ? (st ? (W.stn ? "qmvsthn_r2_m%d" : "qmvsth_r2_m%d") : "qmvsh_r2_m%d") : "qmvs_r4_m%d", mode);
      e.k(nm).buf(0, A).buf(1, W.nat).buf(2, st ? W.st : W.s).buf(3, st ? W.bt : W.b).buf(4, C).args(5, an).buf(6, W.segs).args(7, sa);
      e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
      return;
    }
    if (W.tiled) { wxa16t(e, A, W, C, M, mode); return; }  // every M: only wxa16t reads the tile-major layout
    if (wx_takes(W, M)) { wxa16(e, A, W, C, M, mode); return; }
    if (wxp_takes(W, M)) { wxa16p(e, A, W, C, M, mode); return; }
    if (!a8_ready && qa8w8_takes(W, M)) { qa8w8(e, A, W, C, M, mode); return; }
    const route::Shape sh = shape(W);
    const route::Kern k = W.no_a8 ? pick_skip(sh, M, a8_ready, route::Kern::QA8) : pick(sh, M, a8_ready);
    if (record) note_shape(sh);
    using route::Kern;
    switch (k) {
      case Kern::AbortKSlice: fprintf(stderr, "K-slice view off the qmm path\n"); exit(1);
      case Kern::AbortA8: fprintf(stderr, "a8_ready with a non-W4A8 GEMM\n"); exit(1);
      case Kern::PF8: pf8(e, A, W, C, M, mode); return;
      case Kern::QA8: qa8(e, A, W, C, M, mode); return;
      case Kern::QmvWide: qmv_wide(e, A, W, C, M, mode); return;
      case Kern::W4A8: w4a8(e, A, W, C, M, mode, defer && defer_split && mode == 1); return;
      default: break;
    }
    GemmArgs a{M, W.N, W.K, !W.flipped ? 0 : W.bits == 4 ? 0x8888 : (int)0x80808080u};
    char name[48];
    switch (k) {
      case Kern::Gemv16: {
        e.k(pso(6, {M <= 1 ? 1 : 2, mode}, [&] {
          snprintf(name, sizeof name, "gemv16_r%d_m%d", M <= 1 ? 1 : 2, mode);
          return named(name);
        })).buf(0, A).buf(1, W.wq).buf(4, C).args(5, a);
        e.groups(S3((M + 1) / 2, (W.N + 7) / 8), S3(64));
        return;
      }
      case Kern::Bf16SplitK: {
        // Split K: a 64x64 output tile grid this small (N=5120: 80 tiles) cannot fill the GPU.
        const int tiles_n = (W.N + 63) / 64, tiles_m = (M + 63) / 64, tiles = tiles_n * tiles_m;
        int S = 1;
        for (int c : {16, 8, 4, 2})
          if (tiles * c <= 2560 && c * M <= kSplitRows && W.K / c >= 256) { S = c; break; }
        int part = (W.K / S + 255) / 256 * 256;
        S = (W.K + part - 1) / part;
        MlxSplitKParams sp{M, W.N, W.K, W.K, W.K, W.N, tiles_n, tiles_m, S, M * W.N, part, 0, part / 256};
        e.k(pso(7, {M % 64 == 0, W.N % 64 == 0}, [&] {
          return fc("mlx_gemm_splitk_bf16_nt_bm64_bn64_bk256", {{200, M % 64 == 0}, {201, W.N % 64 == 0}});
        })).buf(0, A).buf(1, W.wq).buf(2, splitk).args(3, sp);
        e.groups(S3(tiles * S, 1, 1), S3(128));
        ReduceArgs ra{M, W.N, S, mode == 1};
        e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
        e.threads(S3(W.N, M), S3(256));
        return;
      }
      case Kern::MlxGemm16: {
        // MLX NAX bf16 GEMM (transposed weights); mode 1 adds the result into C afterwards.
        const bool big = M >= 512;
        const int BM = big ? 128 : 64, BN = 128, BK = big ? 512 : 256;
        MlxGemmParams gp{M, W.N, W.K, W.K, W.K, W.N, (W.N + BN - 1) / BN, (M + BM - 1) / BM, 0, 0, 0, 0, W.K / BK, 0};
        const BufRef& out = mode == 1 ? tmp : C;
        e.k(pso(8, {big, M % BM == 0, W.N % BN == 0, W.K % BK == 0}, [&] {
          return fc(big ? "mlx_gemm_bf16_nt_bm128_bn128_bk512" : "mlx_gemm_bf16_nt_bm64_bn128_bk256",
                    {{10, false}, {100, false}, {110, false}, {200, M % BM == 0}, {201, W.N % BN == 0}, {202, W.K % BK == 0}});
        })).buf(0, A).buf(1, W.wq).buf(3, out).args(4, gp);
        e.groups(S3(gp.tiles_n, gp.tiles_m, 1), S3(big ? 512 : 256));
        if (mode == 1) {
          ActArgs aa{W.N};
          e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
          e.threads(S3(W.N, M), S3(256));
        }
        return;
      }
      // Narrow output, long K (Flash-Next's hyper-connection down projections: 384 x 10,240) leaves qmv (the route's
      // !narrow need): the GEMV gives N / 8 threadgroups, too few to stream the weights at bandwidth; split-K spreads K.
      case Kern::Qmv: {  // any K % 64 (the GEMVs skip a partial tail block)
        int R = M <= 1 ? qmv_min_rows : qmv_rows;  // qmv_min_rows: the R of one-row steps (1; GLM-5.3 set 2 until v0.7.2)
        // FN_STILE (IDEAS #65): one/two rows read the tile-major scale copy (qmvst / qmv4t / qmv8t, the same bits)
        const bool st = W.st.buf != nil && R <= 2 && (W.bits == 4 || W.bits == 8);
        // FN_NARROW_RW (fn15; its 2-rows-a-simdgroup mode, which changed bits, removed 28 Nov): one-row steps of a narrow output (N <= FN_NARROW_RW_N; Flash-Next's 2,560 x 6,144 out /
        // o projections: 640 simdgroups of 4 rows starve the GPU) on RW rows per simdgroup, the same per-row code
        static const int nrw = knob::i(KN::FN_NARROW_RW), nrw_n = knob::i(KN::FN_NARROW_RW_N);
        // FN_NARROW_RW2 (fn16): the same for two-row steps (R = 2: a 2-row verify block), RW rows per simdgroup
        static const int nrw2 = knob::i(KN::FN_NARROW_RW2), nrw2_n = knob::i(KN::FN_NARROW_RW2_N);
        const int rw1 = nrw == 1 && M == 1 && R == 1 && st && !W.stn && W.N <= nrw_n ? nrw : 0;
        const int rw2 = (nrw2 == 1 || nrw2 == 2) && M == 2 && R == 2 && st && !W.stn && W.N <= nrw2_n ? nrw2 : 0;
        const int rw = rw1 ? rw1 : rw2, rr = rw1 ? 1 : 2;
        if (rw && W.nsegs && W.bits == 8) {
          GemmArgs an{M, W.N, W.K, 0};
          struct { int n; } sa{W.nsegs};
          e.k(pso(13, {rw, mode, rr}, [&] {
            snprintf(name, sizeof name, "qmvst_w%d_r%d_m%d", rw, rr, mode);
            return named(name);
          })).buf(0, A).buf(1, W.nat).buf(2, W.st).buf(3, W.bt).buf(4, C).args(5, an).buf(6, W.segs).args(7, sa);
          e.groups(S3(1, (W.N + 2 * rw - 1) / (2 * rw)), S3(64));
          return;
        }
        if (rw && !W.nsegs && W.bits == 4) {
          e.k(pso(14, {rw, mode, rr}, [&] {
            snprintf(name, sizeof name, "qmv4t_w%d_r%d_m%d", rw, rr, mode);
            return named(name);
          })).buf(0, A).buf(1, W.wq).buf(2, W.st).buf(3, W.bt).buf(4, C).args(5, a);
          e.groups(S3(1, (W.N + 2 * rw - 1) / (2 * rw)), S3(64));
          return;
        }
        if (W.nsegs && W.bits == 8 && R <= 2) {  // FN_NATIVE_DEC: the parts at their native widths (byte-identical)
          GemmArgs an{M, W.N, W.K, 0};
          struct { int n; } sa{W.nsegs};
          e.k(pso(12, {R, mode, st + W.stn}, [&] {
            snprintf(name, sizeof name, W.stn ? "qmvstn_r%d_m%d" : st ? "qmvst_r%d_m%d" : "qmvs_r%d_m%d", R, mode);
            return named(name);
          })).buf(0, A).buf(1, W.nat).buf(2, st ? W.st : W.s).buf(3, st ? W.bt : W.b).buf(4, C).args(5, an).buf(6, W.segs).args(7, sa);
          e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
          return;
        }
        // pso key 1 = st (FN_STILE's tile-major scales, Flash-Next linears only); 2 was GLM-5.3's strict GEMV (until v0.7.2)
        e.k(pso(9, {W.bits, R, mode, st ? 1 : 0}, [&] {
          snprintf(name, sizeof name, st ? "qmv%dt_r%d_m%d" : "qmv%d_r%d_m%d", W.bits, R, mode);
          return named(name);
        })).buf(0, A).buf(1, W.wq).buf(2, st ? W.st : W.s).buf(3, st ? W.bt : W.b).buf(4, C).args(5, a);
        e.groups(S3((M + R - 1) / R, (W.N + 7) / 8), S3(64));
        return;
      }
      case Kern::QmmSplitK: {  // qmm_splitk is built on the NAX tiles
        // Narrow output: split K so the GPU has enough threadgroups, then reduce (and add the residual).
        const int bm = qmm_bm(M), S = qmm_split(sh, M);
        SplitArgs sa{M, W.N, W.K, W.K / S};
        e.k(pso(10, {W.bits, bm, W.flipped}, [&] {
          snprintf(name, sizeof name, "qmm_splitk_b%d_bm%d", W.bits, bm);
          return fc(name, {{40, W.flipped}});
        })).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, splitk).args(5, sa);
        e.groups(S3((W.N + 63) / 64, (M + bm - 1) / bm, S), S3(bm == 16 ? 64 : 128));
        ReduceArgs ra{M, W.N, S, mode == 1};
        e.k("splitk_reduce").buf(0, splitk).buf(1, C).args(2, ra);
        e.threads(S3(W.N, M), S3(256));
        return;
      }
      case Kern::MlxQmm:
      case Kern::MlxQmmSg: mlx_qmm(e, A, W, C, M, mode, g.nax ? qmm_bm(M) : M <= 32 ? 32 : 64); return;  // K-slice views too
      default: fprintf(stderr, "route: %s is not a LinearOps kernel\n", route::cap(k).name); exit(1);
    }
  }

  // The next GEMM's int8 activations are already in a8u/a8x (written by a fused producer: rmsnorm_a8, silu_mul_a8).
  bool a8_ready = false;
  // A split-K residual GEMM whose reduce was deferred into the next rmsnorm (splitk_res_norm): its target buffer,
  // rows and splits. flush_split() runs the plain reduce when something else needs the buffer first.
  struct PendingSplit { BufRef C; int M = 0, N = 0, S = 0; } pending;
  // defer_split (DEFER_SPLIT), fuse_a8 (FUSE_A8), wide_min / wide_max / wide_nv / wide_kl: RoutePolicy.
  void flush_split(Enc& e) {
    if (!pending.S) return;
    ReduceArgs ra{pending.M, pending.N, pending.S, 1};
    e.k("splitk_reduce").buf(0, splitk).buf(1, pending.C).args(2, ra);
    e.threads(S3(pending.N, pending.M), S3(256));
    pending.S = 0;
  }
  bool w4a8_route(const QLinear& W, int M) const { return RoutePolicy::w4a8_route(shape(W), M); }
  bool wide_route(const QLinear& W, int M) const { return RoutePolicy::wide_route(shape(W), M); }

  // INFERD_DEBUG: the shapes this process routed, dumped with the policy at exit (route.h dump()).
  const bool record = knob::present(KN::INFERD_DEBUG);
  std::set<route::Shape> recorded;
  // The last policy and shape list (a copy: the atexit dump may run after this object is gone).
  struct RouteSnap { route::RoutePolicy p; std::vector<route::Shape> shapes; };
  static inline RouteSnap* g_route_last = nullptr;
  void note_shape(const route::Shape& s) {
    if (!recorded.insert(s).second) return;
    dump_recorded();
    static const bool hooked = (atexit([] { if (g_route_last) g_route_last->p.dump(stderr, g_route_last->shapes); }), true);
    (void)hooked;
  }
  void dump_recorded() const {
    if (recorded.empty()) return;
    delete g_route_last;
    g_route_last = new RouteSnap{*this, std::vector<route::Shape>(recorded.begin(), recorded.end())};
  }
  void qmv_wide(Enc& e, const BufRef& A, const QLinear& W, const BufRef& C, int M, int mode) {
    const int tiles = (M + wide_nv - 1) / wide_nv, nv = (M + tiles - 1) / tiles;  // fewest tiles, smallest NV
    const int kl = wide_kl ? wide_kl : M <= 3 ? 16 : 8;
    const BufRef& out = mode == 1 ? tmp : C;
    const int rows_tg = 2 * 32 / kl;
    e.k(pso(11, {W.bits, nv, kl, W.flipped}, [&] {
      char name[48];
      snprintf(name, sizeof name, "mlx_qmv_wide_b%d_nv%d_kl%d", W.bits, nv, kl);
      return fc(name, {{40, W.flipped}});
    })).buf(0, W.wq).buf(1, W.s).buf(2, W.b).buf(3, A).buf(4, out).args(5, W.K).args(6, W.N).args(7, M);
    e.groups(S3(tiles, (W.N + rows_tg - 1) / rows_tg), S3(32, 2));
    if (mode == 1) {
      ActArgs aa{W.N};
      e.k("add_inplace").buf(0, C).buf(1, tmp).args(2, aa);
      e.threads(S3(W.N, M), S3(256));
    }
  }
};
