// GEMM routing as data (refactor P12; PLAN.md P12, 02-ops-kernels.md §2.3). Plain C++: no Metal, so the route
// test (tools/route_test.cc) checks it on the host.
//
// - One parser: every knob the linears read is parsed here (RoutePolicy's members, in their pre-P12 order). The few
//   that were function statics stay lazy (`lazy_*` below): --print-config marks a knob as read only when a run reached
//   it, and these are read at the same point as before so the dumps do not move.
// - The route table: an ordered list of (kernel, row range, needs). The first route whose rows contain M and whose
//   needs the weight meets wins. The ranges resolve from the policy's current values (the server and the models set
//   QA8 / PF8 / W4A8 after construction), so pick() is always the routing in force.
// - Capabilities: per kernel, the weight bits it reads and whether it flips back flipped (W4A8) weights. A route that
//   would hand flipped weights to a kernel that cannot read them aborts (no silent garbage, CLAUDE.md "flipped weights").
// - MX formats (MXFP4 / MXFP8, DeepSeek): their own table, with qmv_fast's K-step rule (K % 512 for MXFP4, % 256 for
//   MXFP8; K 2304 on qmv_fast broke logits) as a needs bit.
// - INFERD_DEBUG: dump() prints the policy, the table and, for each weight shape a run used, the kernel per row range
//   over M = 1..2048 (written at exit by LinearOps).
//
// qmst, lane4 and qmvt4 were deleted with P12: all three were off under every default and preset (QMST=0, LANE=0,
// QMVT_MAX=0, no machine or model rule) and measured slower (docs/EXPERIMENTS.md G4, G25, G29).
#pragma once
#include <climits>
#include <cstdint>
#include <cstdio>
#include <string>
#include <tuple>
#include <vector>
#include "../core/config.h"

namespace route {

// Kernels a linear can be routed to. Abort* are the two routes that refuse (the pre-P12 exits, same messages).
enum class Kern : uint8_t {
  AbortKSlice,  // a K-slice view off the qmm path
  AbortA8,      // a8_ready with a non-W4A8 GEMM
  PF8, QA8, QmvWide, W4A8, Gemv16, Bf16SplitK, MlxGemm16, Qmv, QmmSplitK, MlxQmm, MlxQmmSg,
  MxQmvFast, MxQmv, MxQmmNax,  // MX formats (src/mxq.h)
  kCount
};

// Capability table: the weight bits a kernel reads (mask: 1 = 4-bit, 2 = 8-bit, 4 = bf16, 8 = MX) and whether it
// flips flipped weights back (qmv4/8: GemmArgs.xr; MLX qmm / sg / wide / our split-K: function constant 40; W4A8:
// reads them signed; QA8: xr; PF8: the copy is made with xr).
struct Cap { const char* name; uint8_t bits; bool flip; };
inline const Cap& cap(Kern k) {
  static const Cap c[] = {
      {"abort:kslice", 0xff, true}, {"abort:a8", 0xff, true},
      {"PF8", 3, true}, {"QA8", 1, true}, {"QmvWide", 3, true}, {"W4A8", 3, true}, {"Gemv16", 4, false},
      {"Bf16SplitK", 4, false}, {"MlxGemm16", 4, false}, {"Qmv", 3, true}, {"QmmSplitK", 3, true}, {"MlxQmm", 3, true},
      {"MlxQmmSg", 3, true}, {"MxQmvFast", 8, false}, {"MxQmv", 8, false}, {"MxQmmNax", 8, false}};
  static_assert(sizeof c / sizeof c[0] == (size_t)Kern::kCount);
  return c[(size_t)k];
}

// The weight facts routing reads (QLinear's, or an MX linear's).
struct Shape {
  int N = 0, K = 0, bits = 4;
  int ldk = 0;           // K-slice view (MLX qmm only)
  bool flipped = false;  // W4A8 layout (values XOR-flipped at load)
  bool r8 = false;       // has a PF8 copy
  bool mx = false;       // MXFP4 / MXFP8 (bits 4 / 8)
  bool operator<(const Shape& o) const {
    auto t = [](const Shape& s) { return std::tuple(s.mx, s.bits, s.N, s.K, s.ldk, s.flipped, s.r8); };
    return t(*this) < t(o);
  }
};

// Needs: what a route requires of the weight, the device or the step. Evaluated in bit order.
enum Need : uint32_t {
  LDK = 1u << 0, NOT_LDK = 1u << 1, B4 = 1u << 2, B48 = 1u << 3, B16 = 1u << 4, K64 = 1u << 5, K256 = 1u << 6,
  K512 = 1u << 7, N32 = 1u << 8, FLIPPED = 1u << 9, R8 = 1u << 10, NAX = 1u << 11, NONAX = 1u << 12, A8 = 1u << 13,
  NOT_A8 = 1u << 14, PF8K = 1u << 15,  // K <= the PF8 activation scratch's K
  QA8K = 1u << 16,                     // K <= the QA8 activation scratch's K
  NOT_NARROW = 1u << 17,               // not (N <= QMV_NARROW_N, K >= 4096, 4/8-bit): such outputs leave qmv
  NOT_WIDE = 1u << 18,                 // the qmv_wide route does not take (W, M) (whatever a8_ready is)
  SPLITK = 1u << 19,                   // NAX, < 640 output tiles, and some split S > 1 fits
  MX = 1u << 20, N8 = 1u << 21,
  KMXQ = 1u << 22,                     // K % qmv_fast's K step: (32 / bits) x 2 x 32 = 512 (MXFP4) / 256 (MXFP8)
};
inline std::string need_names(uint32_t n) {
  static const char* nm[] = {"ldk", "!ldk", "b4", "b4|8", "b16", "K%64", "K%256", "K%512", "N%32", "flipped", "r8",
                             "nax", "!nax", "a8", "!a8", "K<=pf8_maxk", "K<=qa8_kmax", "!narrow", "!wide", "splitk",
                             "mx", "N%8", "K%mxstep"};
  std::string s;
  for (int b = 0; b < 23; b++)
    if (n >> b & 1) s += (s.empty() ? "" : " ") + std::string(nm[b]);
  return s.empty() ? "-" : s;
}

// Row ranges, resolved from the policy's current values.
enum class Rows : uint8_t { All, Qmv, PF8, QA8, Wide, W4A8, Gemv16, Bf16SplitK, MxQmv };
struct Route { Kern k; Rows rows; uint32_t needs; };

// Precedence order (first match wins): exactly the pre-P12 chain of LinearOps::gemm.
inline constexpr Route kAffine[] = {
    {Kern::AbortKSlice, Rows::Qmv, LDK},  // K-slice views run on MLX's qmm only (never qmv, bf16 or fused int8 rows)
    {Kern::AbortKSlice, Rows::All, LDK | B16},
    {Kern::AbortKSlice, Rows::All, LDK | A8},
    {Kern::MlxQmm, Rows::All, LDK | NAX},
    {Kern::MlxQmmSg, Rows::All, LDK | NONAX},
    {Kern::PF8, Rows::PF8, R8 | NOT_A8 | PF8K | K512 | NAX},
    {Kern::QA8, Rows::QA8, NAX | B4 | NOT_LDK | K256 | N32 | NOT_A8 | QA8K},
    {Kern::QmvWide, Rows::Wide, NONAX | NOT_LDK | B48 | K64 | NOT_A8},
    {Kern::W4A8, Rows::W4A8, FLIPPED | NOT_WIDE},
    {Kern::AbortA8, Rows::All, A8},
    {Kern::Gemv16, Rows::Gemv16, B16 | K512},
    {Kern::Bf16SplitK, Rows::Bf16SplitK, B16},
    {Kern::MlxGemm16, Rows::All, B16},
    {Kern::Qmv, Rows::Qmv, K64 | NOT_NARROW},
    {Kern::QmmSplitK, Rows::All, SPLITK},
    {Kern::MlxQmm, Rows::All, NAX},
    {Kern::MlxQmmSg, Rows::All, NONAX},
};
// MX linears (src/mxq.h mx_gemm): MLX's own routing, qmv for M <= qmv_rows (fast when N % 8 and the K step divide).
inline constexpr Route kMx[] = {
    {Kern::MxQmvFast, Rows::MxQmv, MX | N8 | KMXQ},
    {Kern::MxQmv, Rows::MxQmv, MX},
    {Kern::MxQmmNax, Rows::All, MX},
};

constexpr int kSplitRows = 1024;  // split-K float partials, S * M <= kSplitRows (LinearOps' scratch)

// Lazily read knobs (function statics before P12, read at first use; see the header).
inline int lazy_narrow_n() { static const int v = knob::i(KN::QMV_NARROW_N); return v; }  // Flash-Next B=1 18.83 -> 17.02 ms
// W4A8 tile knobs (LinearOps::w4a8 and fill_rows; W4A8_SPLIT_TILES' default is per core count).
inline int lazy_w4a8_tm() { static const int v = knob::i(KN::W4A8_TM); return v; }
inline int lazy_w4a8_tn() { static const int v = knob::i(KN::W4A8_TN); return v; }
inline int lazy_w4a8_split_tiles(int cores) {
  static const int v = knob::i(KN::W4A8_SPLIT_TILES, cores >= 60 ? 480 : 3 * cores);
  return v;
}
inline int lazy_w4a8_split_cap() { static const int v = knob::i(KN::W4A8_SPLIT_CAP); return v; }
inline int lazy_w4a8_nsg() { static const int v = knob::i(KN::W4A8_NSG); return v; }
inline int lazy_w4a8_nsgw() { static const int v = knob::i(KN::W4A8_NSGW); return v; }

struct RoutePolicy {
  // Device and step capacity.
  bool nax = true;
  int cores = 80;
  int max_tokens = 0;  // rows a step may carry (OpCtx); the activation scratch is sized for it
  bool no_qa8 = false;  // Flash-Next (qwen4): no QA8 (mixed 4/8-bit; PF8 cost it quality there; not gated)
  RoutePolicy() = default;
  RoutePolicy(bool nax, int cores, int max_tokens, bool no_qa8) : nax(nax), cores(cores), max_tokens(max_tokens), no_qa8(no_qa8) {}

  // ---- the one parser (pre-P12 member order) ----
  // M <= qmv_max: our matvec (weights reused across R rows). Larger M: MLX's NAX matmul (third_party/mlx),
  // which has no residual epilogue, so mode 1 goes through `tmp` plus an add.
  int qmv_max = knob::i(KN::QMV_MAX);
  int qmv_rows = knob::i(KN::QMV_ROWS);
  int qmv_min_rows = 1;  // rows of the GEMV instantiation at M = 1 (set by the model; GLM-5.3 used 2 until v0.7.2)
  // W4A8 (kernels/linear/w4a8.metal): 4-bit weights x int8 activations on the integer tensor path for every GEMM with
  // M > qmv_max. W4A8=0 turns it off (bf16 activations through MLX's qmm, weights left unflipped).
  bool use_w4a8 = knob::on(KN::W4A8);
  int w4a8_max = knob::i(KN::W4A8_MAX);  // M >= this: MLX qmm (flip-aware; faster from ~256 rows)
  int sg_bm = knob::i(KN::SG_BM), sg_bk = knob::i(KN::SG_BK),
      sg_bn = knob::i(KN::SG_BN), sg_w = knob::i(KN::SG_W);  // mlx_qmm_sg tile shape (variants in mlx_qmm_sg.metal)
  // SG_TILES (no neural accelerators; on since 2026-11-15, 0 = the 0.4.2 routing): row tiles in 8-row steps from 6
  // rows (sg_tile), so qmv_wide keeps 1..5 rows and mlx_qmm_sg starts at 6. Measured on an M3 Max only (30
  // cores), so the default is on up to 40 GPU cores: the 0.4.2 thresholds were set on an 80-core M3 Ultra, where one
  // 8-row tile of a narrow output is too few threadgroups to judge from here (SG_TILES=1 tries it there).
  int sg_tiles = knob::i(KN::SG_TILES, cores <= 40);
  int sg_min = knob::i(KN::SG_MIN, sg_tiles ? 6 : 11);  // no neural accelerators: M >= this goes to mlx_qmm_sg
  // (bf16 activations, tile by sg_tile): faster than W4A8 from 12 rows on M3 Ultra and ~13x lower KL on the logits
  // PF8 (kernels/linear/pf8.metal): -1 auto (the server decides by KV room; tools by machine); see LinearOps.
  int pf8_on = knob::i(KN::PF8);
  int pf8_min = knob::i(KN::PF8_MIN);
  int pf8_tile = knob::i(KN::PF8_TILE);  // 0: 128x128 (8 simdgroups), 1: 64x128, 2: 128x64
  // QA8 (kernels/linear/qa8.metal): QA8=0/1 forces; -1 = auto (decided by the server / the tools in qa8_auto).
  int qa8_on = knob::i(KN::QA8);
  int qa8_min = knob::i(KN::QA8_MIN);
  int qa8_tile = knob::i(KN::QA8_TILE);  // index into kQa8Tiles; -1: per machine
  int qa8_rf = knob::i(KN::QA8_RF);         // 1: row tiles fastest (weight tile shared), 0: columns
  // Off by default: splitk_res_norm runs one threadgroup per row, and at 8 rows that is slower than the parallel
  // splitk_reduce it replaces (Studio, 8-row verify step 23.9 -> 24.7 ms) although it saves ~290 dispatches.
  bool defer_split = knob::on(KN::DEFER_SPLIT);
  int fuse_a8 = knob::i(KN::FUSE_A8);  // 0 off, 1 silu_mul_a8, 3 also rmsnorm_a8
  // No neural accelerators (M3/M4): MLX's qmv_wide for small blocks (verify rows), whose int8 matmul2d is emulated.
  // WIDE_MIN..WIDE_MAX rows (WIDE_MAX=0: off), WIDE_NV vectors per threadgroup (MLX caps it at 5), WIDE_KL lanes per row.
  int wide_min = knob::i(KN::WIDE_MIN);  // M3 Ultra decode: qmv4 30.0 ms, qmv_wide 27.2
  // WIDE_MAX: 10 with SG_TILES=0 (M3 Ultra: 8 rows 57 vs 69 ms (W4A8), 12 rows 78 vs 69); 5 with the 8-row tile (M3 Max,
  // ms per 27B step, 3/4/5 rows 59.5/69.7/83.1 against 85-86 for the tile; two wide tiles: 6/7/8 rows 109/136/136).
  int wide_max = knob::i(KN::WIDE_MAX, sg_tiles ? 5 : 10);
  int wide_nv = knob::i(KN::WIDE_NV);
  int wide_kl = knob::i(KN::WIDE_KL);  // 0: 16 lanes up to 3 rows, else 8

  // Scratch the int8 routes were prepared with (LinearOps::pf8_prepare / qa8_prepare).
  int pf8_maxk = 0;
  int qa8_kmax = 0;

  // ---- the table ----
  void range_of(Rows r, int qmv_rows_mx, int& lo, int& hi) const {
    lo = 1, hi = INT_MAX;
    switch (r) {
      case Rows::All: break;
      case Rows::Qmv: hi = qmv_max; break;
      case Rows::PF8: if (pf8_on > 0) lo = pf8_min, hi = max_tokens; else lo = 1, hi = 0; break;
      case Rows::QA8: if (qa8_on > 0 && !no_qa8) lo = qa8_min, hi = max_tokens; else lo = 1, hi = 0; break;
      case Rows::Wide: lo = wide_min, hi = wide_max; break;
      case Rows::W4A8: lo = qmv_max + 1, hi = w4a8_max - 1; break;  // qmv_max < M < w4a8_max
      case Rows::Gemv16: hi = 2; break;
      case Rows::Bf16SplitK: hi = 64; break;
      case Rows::MxQmv: hi = qmv_rows_mx; break;
    }
  }
  // The qmm split-K choice (LinearOps' QmmSplitK dispatch uses the same rule): splits S, 1 = none.
  static int qmm_split(const Shape& W, int M) {
    const int bm = M <= 32 ? 32 : 64, tiles = (W.N + 63) / 64 * ((M + bm - 1) / bm);
    if (tiles >= 640) return 1;
    const int cap = knob::i(KN::QMM_SPLITK_MAX);  // tuning (4 Dec 2026): fewer splits = less partial traffic + reduce
    for (int c : {16, 8, 4, 2})
      if (c <= cap && (W.K / 64) % c == 0 && tiles * c <= 2560 && c * M <= kSplitRows) return c;
    return 1;
  }
  bool wide_ok(const Shape& W, int M) const {  // pre-P12 wide_route (without a8_ready)
    return !nax && M >= wide_min && M <= wide_max && !W.ldk && (W.bits == 4 || W.bits == 8) && W.K % 64 == 0;
  }
  bool meets(uint32_t n, const Shape& W, int M, bool a8) const {
    // QMV_NARROW_N was read whenever the chain reached the qmv test, whatever the shape: read it first.
    const bool narrow = n & NOT_NARROW ? W.N <= lazy_narrow_n() && W.K >= 4096 && (W.bits == 4 || W.bits == 8) : false;
    if (n & LDK && !W.ldk) return false;
    if (n & NOT_LDK && W.ldk) return false;
    if (n & B4 && W.bits != 4) return false;
    if (n & B48 && W.bits != 4 && W.bits != 8) return false;
    if (n & B16 && W.bits != 16) return false;
    if (n & K64 && W.K % 64) return false;
    if (n & K256 && W.K % 256) return false;
    if (n & K512 && W.K % 512) return false;
    if (n & N32 && W.N % 32) return false;
    if (n & FLIPPED && !W.flipped) return false;
    if (n & R8 && !W.r8) return false;
    if (n & NAX && !nax) return false;
    if (n & NONAX && nax) return false;
    if (n & A8 && !a8) return false;
    if (n & NOT_A8 && a8) return false;
    if (n & PF8K && W.K > pf8_maxk) return false;
    if (n & QA8K && W.K > qa8_kmax) return false;
    if (n & NOT_NARROW && narrow) return false;
    if (n & NOT_WIDE && wide_ok(W, M)) return false;
    if (n & SPLITK && !(nax && qmm_split(W, M) > 1)) return false;
    if (n & MX && !W.mx) return false;
    if (n & N8 && W.N % 8) return false;
    if (n & KMXQ && W.K % ((32 / W.bits) * 2 * 32)) return false;
    return true;
  }
  bool takes(const Route& r, const Shape& W, int M, bool a8, int qmv_rows_mx = 0) const {
    int lo, hi;
    range_of(r.rows, qmv_rows_mx, lo, hi);
    const bool ok = meets(r.needs, W, M, a8);  // first: it may read a lazy knob, as the old chain did
    return ok && M >= lo && M <= hi;
  }
  // The route for (W, M): the first entry that takes it. Aborts when a kernel cannot read the weight (capability
  // table) or nothing matches (no silent fallthrough; the affine table always ends in a catch-all).
  // pick without one kernel (QA8_SKIP: a linear kept on bf16 activations takes the next route in the table)
  Kern pick_skip(const Shape& W, int M, bool a8, Kern skip) const {
    for (const Route& r : kAffine)
      if (r.k != skip && takes(r, W, M, a8)) return checked(r.k, W);
    fprintf(stderr, "route: no GEMM route for N=%d K=%d bits=%d at %d rows\n", W.N, W.K, W.bits, M);
    exit(1);
  }
  Kern pick(const Shape& W, int M, bool a8) const {
    for (const Route& r : kAffine)
      if (takes(r, W, M, a8)) return checked(r.k, W);
    fprintf(stderr, "route: no GEMM route for N=%d K=%d bits=%d at %d rows\n", W.N, W.K, W.bits, M);
    exit(1);
  }
  // MX linears: static (the DeepSeek tools construct no policy, so no Qwen knob is read for them).
  static bool mx_meets(uint32_t n, const Shape& W) {
    if (n & ~(uint32_t)(MX | N8 | KMXQ)) { fprintf(stderr, "route: an MX route with a non-MX need\n"); exit(1); }
    if (n & MX && !W.mx) return false;
    if (n & N8 && W.N % 8) return false;
    if (n & KMXQ && W.K % ((32 / W.bits) * 2 * 32)) return false;
    return true;
  }
  static Kern pick_mx(const Shape& W, int M, int qmv_rows_mx) {
    for (const Route& r : kMx)
      if ((r.rows == Rows::MxQmv ? M <= qmv_rows_mx : true) && mx_meets(r.needs, W)) return checked(r.k, W);
    fprintf(stderr, "route: no MX route for N=%d K=%d bits=%d at %d rows\n", W.N, W.K, W.bits, M);
    exit(1);
  }
  static Shape mx_shape(int N, int K, int bits) {
    Shape s;
    s.N = N, s.K = K, s.bits = bits, s.mx = true;
    return s;
  }
  // qmv_fast's conditions (N % 8, the K step) on their own: MLX's gathered qmv (dsv41_model.h) uses the same rule.
  static bool mx_qmv_fast(int N, int K, int bits) { return mx_meets(kMx[0].needs, mx_shape(N, K, bits)); }
  static Kern checked(Kern k, const Shape& W) {
    const Cap& c = cap(k);
    if (W.flipped && !c.flip) {
      fprintf(stderr, "route: %s cannot read flipped (W4A8) weights (N=%d K=%d bits=%d)\n", c.name, W.N, W.K, W.bits);
      exit(1);
    }
    return k;
  }
  // Named routes the models ask about (pre-P12 helpers, same conditions).
  bool w4a8_route(const Shape& W, int M) const { return takes(kAffine[8], W, M, false); }  // ignores a8_ready, as before
  bool qa8_route(const Shape& W, int M, bool a8) const { return takes(kAffine[6], W, M, a8); }
  bool pf8_route(const Shape& W, int M, bool a8) const { return takes(kAffine[5], W, M, a8); }
  bool wide_route(const Shape& W, int M) const { return wide_ok(W, M); }

  // ---- INFERD_DEBUG dump ----
  void dump(FILE* o, const std::vector<Shape>& shapes, int m_max = 2048) const {
    fprintf(o, "route policy: nax=%d cores=%d max_tokens=%d no_qa8=%d qmv_max=%d use_w4a8=%d w4a8_max=%d pf8_on=%d "
               "pf8_min=%d pf8_maxk=%d qa8_on=%d qa8_min=%d qa8_kmax=%d wide_min=%d wide_max=%d narrow_n=%d\n",
            nax, cores, max_tokens, no_qa8, qmv_max, use_w4a8, w4a8_max, pf8_on, pf8_min, pf8_maxk, qa8_on, qa8_min,
            qa8_kmax, wide_min, wide_max, lazy_narrow_n());
    fprintf(o, "route table (first match wins):\n");
    for (const Route& r : kAffine) {
      int lo, hi;
      range_of(r.rows, 0, lo, hi);
      fprintf(o, "  %-12s rows %s  needs %s\n", cap(r.k).name, range_text(lo, hi).c_str(), need_names(r.needs).c_str());
    }
    for (const Shape& s : shapes) fprintf(o, "%s\n", shape_routes(s, m_max).c_str());
  }
  static std::string range_text(int lo, int hi) {
    if (lo > hi) return "none";
    char b[48];
    if (hi == INT_MAX) snprintf(b, sizeof b, "%d..", lo);
    else snprintf(b, sizeof b, "%d..%d", lo, hi);
    return b;
  }
  // "route N=5120 K=17408 bits=4 flipped=1 ldk=0 r8=0 mx=0: 1-2 Qmv, 3-255 W4A8, 256-2048 QA8" (a8_ready off).
  std::string shape_routes(const Shape& s, int m_max) const {
    char b[128];
    snprintf(b, sizeof b, "route N=%d K=%d bits=%d flipped=%d ldk=%d r8=%d mx=%d:", s.N, s.K, s.bits, s.flipped, s.ldk,
             s.r8, s.mx);
    std::string out = b;
    int start = 1;
    Kern cur = Kern::kCount;
    for (int M = 1; M <= m_max + 1; M++) {
      const Kern k = M <= m_max ? (s.mx ? pick_mx(s, M, 8) : pick(s, M, false)) : Kern::kCount;
      if (M == 1) cur = k;
      else if (k != cur) {
        snprintf(b, sizeof b, " %d-%d %s", start, M - 1, cap(cur).name);
        out += b;
        start = M, cur = k;
      }
    }
    return out;
  }
};

}  // namespace route
