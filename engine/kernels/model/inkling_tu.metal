// INK_TU (lane ink-tu, 28 Nov 2026): Inkling 2 Mini's routed experts of row-class steps (decode rows, verify blocks,
// a prompt's last rows) on the tensor units, sorted by expert, with EXACT weights.
//
// The file includes kernels/moe/omg_gather.metal (oMLX's tile geometry, dequantizing tile loader and NAX fragments;
// Apache-2.0, credited in NOTICE) and replaces omg_gather.air in inkling.metallib only, so every omg_* kernel Inkling's
// prefill uses is compiled from the same source with the same flags (core / hy4 metallibs keep omg_gather.air).
//
// ink_tu_gqmm is gather_db's schedule (64-deep K steps, double-buffered weight tiles, per-fragment mma over 16-row
// fragments that skip fragments without rows), non-paired outputs, with two differences that make the weights exact:
//   * NVFP4: w = bf16(e2m1 x bf16(e4m3)) is exact (at most 2 + 4 significant bits); the per-expert global scale
//     amax / (448 x 6) multiplies the f32 tile sum before the one bf16 store (prefill's Nv4Q folds it into every weight
//     before rounding the weight to bf16, an approximation of each weight);
//   * MXFP8: w = bf16(e4m3 x 2^e8m0), exact; no global scale.
// So a (row, expert) output differs from ink_ggv's only in the order of the f32 additions. Each 16-row fragment issues
// the same mma sequence over the same K order whatever the tile's row count, and the plan is fixed by the host (BM, BK
// 64), so a row's bits do not depend on the rows sharing its tile (alone == batched, drafted == plain under INK_TU).
#include "../moe/omg_gather.metal"

namespace ink_tu {
using namespace omlx_gqmm;

inline float e4m3(uint v) {  // exact OCP e4m3 (finite codes), as ink_e4m3 (kernels/model/inkling.metal)
  const uint s = (v & 0x80u) << 24, ex = (v >> 3) & 15u, m = v & 7u;
  if (ex == 0) { const float f = float(m) * 0.001953125f; return s ? -f : f; }  // m * 2^-9
  return as_type<float>(s | ((ex + 120u) << 23) | (m << 20));
}
inline float e8m0(uint v) { return v ? as_type<float>(v << 23) : as_type<float>(0x00400000u); }  // as ink_e8m0
constant float e2m1_lut[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// NVFP4 without the global scale: group scale = e4m3 (exact in bf16), w = bf16(scale x e2m1) (exact).
struct Nv4X {
  using WT = bfloat;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = 16;
  const device uint8_t* scales;
  struct P { float s; };
  METAL_FUNC void advance(const size_t n) thread { scales += n; }
  METAL_FUNC P params(const int g) const thread { return P{e4m3(scales[g])}; }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) { return static_cast<WT>(p.s * e2m1_lut[q & 15u]); }
};
// MXFP8: group scale = 2^e8m0, w = bf16(scale x e4m3) (exact).
struct Mx8X {
  using WT = bfloat;
  STEEL_CONST int kBits = 8;
  STEEL_CONST int kGroup = 32;
  const device uint8_t* scales;
  struct P { float s; };
  METAL_FUNC void advance(const size_t n) thread { scales += n; }
  METAL_FUNC P params(const int g) const thread { return P{e8m0(scales[g])}; }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) { return static_cast<WT>(p.s * e4m3(q & 255u)); }
};

// gather_db (omg_gather.metal) for plain outputs, with the f32 tile sum multiplied by `post` before the store.
template <typename T, typename Q, typename G, bool MAP, int PF = 1>
METAL_FUNC void tu_db(const device T* x, const device uint32_t* rmap, const device uint8_t* w, thread Q& q,
                      const uint4 desc, const int y_col, device T* y, const int N, const int K,
                      threadgroup typename Q::WT* Ws, const uint sgid, const uint lane, const float post, const bool scale) {
  using WT = typename Q::WT;
  static_assert(G::kBK % kSK == 0, "whole 32-deep sub-steps");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);
  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const size_t w_row = size_t(expert) * N + y_col;
  q.advance(w_row * K_g);
  // PF loaders in registers: the packed words of K steps kb + 1 .. kb + PF are in flight while step kb computes (PF 1 =
  // gather_db's one-step prefetch). Same values stored in the same order: same bits at any PF.
  using TL = TileLoader<Q, G, false>;
  TL loader(w + w_row * K_w, K, q, sgid * 32 + lane, 0);
  struct Stage { uint32_t raw[TL::kWords]; typename Q::P p[TL::kNG]; } st[PF];
  auto fetch = [&](const short slot, const int kb) {
    loader.fetch(kb);
    for (short i = 0; i < TL::kWords; i++) st[slot].raw[i] = loader.raw[i];
    for (short g = 0; g < TL::kNG; g++) st[slot].p[g] = loader.p[g];
  };
  auto store = [&](const short slot, threadgroup WT* dst) {
    for (short i = 0; i < TL::kWords; i++) loader.raw[i] = st[slot].raw[i];
    for (short g = 0; g < TL::kNG; g++) loader.p[g] = st[slot].p[g];
    loader.store(dst);
  };
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  const device T* xs = MAP ? x : x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;
  const short2 sc = BaseNAXFrag::get_coord();
  metal::conditional_t<MAP, uint, int> x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      if constexpr (MAP) x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) + uint(sc.x);
      else x_off[i][h] = r * K + sc.x;
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;
  NAXTile<float, kTM, kTN> D;
  D.clear();
  if (loads) {
    fetch(0, 0);
    store(0, Ws);
    for (short i = 0; i < PF; i++) if (1 + i < K_it) fetch(i, 1 + i);  // st[i] = K step 1 + i
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    const threadgroup WT* wb = wsg + (kb & 1) * kTile;
    STEEL_PRAGMA_UNROLL
    for (short kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
      NAXTile<WT, kTN, 2> Btile;
      Btile.template load<WT, BKP, 1>(wb + kk1);
      const int k = kb * G::kBK + kk1;
      STEEL_PRAGMA_UNROLL
      for (short i = 0; i < kTM; i++) {
        if (i < m_frags) {
          NAXTile<T, 1, 2> Atile;
          STEEL_PRAGMA_UNROLL
          for (short h = 0; h < 2; h++) {
            const device T* xp = xs + x_off[i][h] + k;
            const vec<T, 4> a0 = *(const device vec<T, 4>*)(xp);
            const vec<T, 4> a1 = *(const device vec<T, 4>*)(xp + 16);
            STEEL_PRAGMA_UNROLL
            for (short c = 0; c < 4; c++) {
              Atile.frag_at(0, 0)[h * 4 + c] = a0[c];
              Atile.frag_at(0, 1)[h * 4 + c] = a1[c];
            }
          }
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < 2; kk++) {
            STEEL_PRAGMA_UNROLL
            for (short j = 0; j < kTN; j += 2) {
              BaseNAXFrag::mma(D.frag_at(i, j), D.frag_at(i, j + 1), Atile.frag_at(0, kk), metal::bool_constant<false>{},
                               Btile.frag_at(j, kk), Btile.frag_at(j + 1, kk), metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more && loads) {
      store(0, Ws + ((kb + 1) & 1) * kTile);  // st[0] = K step kb + 1; shift the queue (compile-time indices only)
      for (short i = 0; i + 1 < PF; i++) st[i] = st[i + 1];
      if (kb + 1 + PF < K_it) fetch(PF - 1, kb + 1 + PF);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (scale) {
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < NAXTile<float, kTM, kTN>::kNumFrags; i++) D.val_frags[i] *= post;
  }
  device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
  if (rows >= kSM) D.store(yb, N);
  else if (rows > 0) D.store_safe(yb, N, short2(kSN, short(rows)));
}
}  // namespace ink_tu

// y[R, N] = x @ w[expert]^T over omg_tiles' list (x: the sorted rows [R, K], or with MAP the token rows through rmap).
// BITS 4: NVFP4 (scales e4m3 per 16, gscale = the f32 per-expert amax [E]); 8: MXFP8 (scales e8m0 per 32; gscale unused).
// Grid (N / 64, max tiles), threadgroup (32, 2, BM / 32). Requires N % 64 == 0, K % 64 == 0.
template <int BM, int BITS, bool MAP, int BK = 64, int PF = 1>
[[kernel]] void ink_tu_gqmm(const device bfloat16_t* x [[buffer(0)]], const device uint32_t* w [[buffer(1)]],
                            const device uint8_t* scales [[buffer(2)]], const device float* gscale [[buffer(3)]],
                            const device uint32_t* tiles [[buffer(4)]], const device uint32_t* tile_count [[buffer(5)]],
                            constant int2& nk [[buffer(6)]], device bfloat16_t* y [[buffer(7)]],
                            const device uint32_t* rmap [[buffer(8)]], uint3 tgp [[threadgroup_position_in_grid]],
                            uint sgid [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  using T = bfloat16_t;
  using Q = metal::conditional_t<BITS == 4, ink_tu::Nv4X, ink_tu::Mx8X>;
  using G = omlx_gqmm::Geo<BM, BK>;
  using WT = typename Q::WT;
  constexpr int BKP = BK + 16 / sizeof(WT);
  threadgroup WT Ws[2 * omlx_gqmm::kBN * BKP];
  const int N = nk.x, K = nk.y;
  uint4 desc;
  int y_col;
  if (!omlx_gqmm::tile_of<0>(tiles, tile_count[0], tgp, N, desc, y_col)) return;
  Q q{scales};
  // the f32 division ink_ggv uses (gscale[e] / (448 x 6)), kept exact under this file's fast-math flags
  const float post = BITS == 4 ? metal::precise::divide(gscale[desc.y], 448.f * 6.f) : 1.f;
  ink_tu::tu_db<T, Q, G, MAP, PF>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K, Ws, sgid, lane, post, BITS == 4);
}
#define INK_TU_MM(bm, bits, map, mn)                                                                                \
  template [[host_name("ink_tu_gqmm_b" #bits "_bm" #bm mn)]] [[kernel]] void ink_tu_gqmm<bm, bits, map>(              \
      const device bfloat16_t*, const device uint32_t*, const device uint8_t*, const device float*,                    \
      const device uint32_t*, const device uint32_t*, constant int2&, device bfloat16_t*, const device uint32_t*, uint3, \
      uint, uint);
INK_TU_MM(32, 4, false, "") INK_TU_MM(32, 4, true, "_m") INK_TU_MM(32, 8, false, "") INK_TU_MM(32, 8, true, "_m")
INK_TU_MM(64, 4, false, "") INK_TU_MM(64, 4, true, "_m") INK_TU_MM(64, 8, false, "") INK_TU_MM(64, 8, true, "_m")
// 128: four row simdgroups; with few rows per expert the extra simdgroups only share the weight-tile dequantization
INK_TU_MM(128, 4, false, "") INK_TU_MM(128, 4, true, "_m") INK_TU_MM(128, 8, false, "") INK_TU_MM(128, 8, true, "_m")
// BK 96 (INK_TU_BK=96, NVFP4 only; K = 2304 and 1152 are multiples of 96): 24 / 12 K steps instead of 36 / 18. The
// 16-deep fragments still accumulate in ascending K order, so the bits equal BK 64's.
#define INK_TU_MK(bm, bits, map, mn, bk)                                                                            \
  template [[host_name("ink_tu_gqmm_b" #bits "_bm" #bm "_k" #bk mn)]] [[kernel]] void ink_tu_gqmm<bm, bits, map, bk>( \
      const device bfloat16_t*, const device uint32_t*, const device uint8_t*, const device float*,                    \
      const device uint32_t*, const device uint32_t*, constant int2&, device bfloat16_t*, const device uint32_t*, uint3, \
      uint, uint);
INK_TU_MK(32, 4, false, "", 96) INK_TU_MK(32, 4, true, "_m", 96) INK_TU_MK(64, 4, false, "", 96) INK_TU_MK(64, 4, true, "_m", 96)
// INK_TU_PF=4: four K steps of packed weights in flight per loader thread (latency-bound one-row steps)
#define INK_TU_MP(bm, bits, map, mn, bk, pf)                                                                        \
  template [[host_name("ink_tu_gqmm_b" #bits "_bm" #bm "_k" #bk "_p" #pf mn)]] [[kernel]] void                       \
  ink_tu_gqmm<bm, bits, map, bk, pf>(const device bfloat16_t*, const device uint32_t*, const device uint8_t*,          \
      const device float*, const device uint32_t*, const device uint32_t*, constant int2&, device bfloat16_t*,         \
      const device uint32_t*, uint3, uint, uint);
INK_TU_MP(64, 4, false, "", 64, 4) INK_TU_MP(64, 4, true, "_m", 64, 4) INK_TU_MP(64, 8, false, "", 64, 4)
INK_TU_MP(64, 8, true, "_m", 64, 4) INK_TU_MP(32, 4, false, "", 64, 4) INK_TU_MP(32, 4, true, "_m", 64, 4)
INK_TU_MP(32, 8, false, "", 64, 4) INK_TU_MP(32, 8, true, "_m", 64, 4)
// 32-row tile lists (omg_gather.metal instantiates 64 / 96 / 128)
template [[host_name("ink_tu_tiles_32")]] [[kernel]] void omg_tiles<32>(const device int*, const device int*,
    device uint32_t*, device uint32_t*, device uint32_t*, constant int4&, uint, uint3, uint, uint);

// ink_tu_plan: moe_sort + omg_tiles in one dispatch for a row-class part (R <= 1024 pairs, E <= 1024), deterministic:
// sorted position of pair r = offs[expert] + (pairs before r with the same expert), so equal steps give equal lists.
// Writes perm [R] (sorted -> pair), inv [R] (pair -> sorted), tiles (row_start, expert, rows, 0) expert-major in BM-row
// tiles, tile_count[0], rmap [R] (sorted -> token row = pair / K). p = (R, E, BM, K). One threadgroup of 1024 threads.
[[kernel]] void ink_tu_plan(const device int* idx [[buffer(0)]], device int* perm [[buffer(1)]], device int* inv [[buffer(2)]],
                            device uint32_t* tiles [[buffer(3)]], device uint32_t* tile_count [[buffer(4)]],
                            device uint32_t* rmap [[buffer(5)]], constant int4& p [[buffer(6)]],
                            uint lid [[thread_index_in_threadgroup]]) {
  threadgroup int cnt[1024];
  threadgroup int offs[1024];
  threadgroup int toff[1024];
  threadgroup int ids[1024];
  const int R = p.x, E = p.y, BM = p.z, K = p.w;
  for (int e = int(lid); e < E; e += 1024) cnt[e] = 0;
  for (int r = int(lid); r < R; r += 1024) ids[r] = idx[r];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // per-expert counts: thread e counts its own expert (no atomics)
  for (int e = int(lid); e < E; e += 1024) {
    int c = 0;
    for (int r = 0; r < R; r++) c += ids[r] == e;
    cnt[e] = c;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (lid == 0) {
    int s = 0, t = 0;
    for (int e = 0; e < E; e++) { offs[e] = s; toff[e] = t; s += cnt[e]; t += (cnt[e] + BM - 1) / BM; }
    tile_count[0] = uint32_t(t);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int r = int(lid); r < R; r += 1024) {
    const int e = ids[r];
    int before = 0;
    for (int j = 0; j < r; j++) before += ids[j] == e;
    const int q = offs[e] + before;
    perm[q] = r;
    inv[r] = q;
    rmap[q] = uint32_t(r / K);
  }
  for (int e = int(lid); e < E; e += 1024) {
    const int c = cnt[e];
    for (int j = 0; j * BM < c; j++)
      *((device uint4*)tiles + toff[e] + j) = uint4(uint32_t(offs[e] + j * BM), uint32_t(e), uint32_t(min(BM, c - j * BM)), 0u);
  }
}
