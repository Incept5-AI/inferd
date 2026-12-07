// MOE_OGQ for the per-model sorted-MoE paths (lane ogq-all, 26 Nov 2026; IDEAS #109): oMLX 0.8.2's sorted gathered
// qmm (kernels/moe/omg_gather.metal, fn-decode §42) in place of MLX's NAX gathered qmm (mlx_gqmm_b4_bm*), for
// GLM-5.3-Flash (glm5f_eng.h) and Hy4-flash (ops.h MoeOp). Qwen35 (Flash-Next, Qwen3.6-35B-A3B, GLM-5.3) has its own
// copy in models/qwen35/moe_qwen.h (Qwen35::ogq); the plan rule here is the same.
// Affine 4-bit group-64 experts [E, N, K] with unflipped values, K and N multiples of 64, E <= 1024 (moe_sort's limit),
// NAX GPUs only. Same bits as mlx_gqmm (the K loop and the tensor ops are MLX's; fn-decode §42 bytes legs).
// Use: ogq_tiles once per (plan, step) before the GEMMs that read the list (a phase section may hold several GEMMs, never
// the tile kernel they read); topk > 0 also writes rmap (sorted row -> token row = perm / topk), which a `map` GEMM
// reads to take its rows from the token rows in place (no moe_gather copy).
#pragma once
#include <algorithm>
#include <cstdio>
#include "../backend/metal/gpu.h"

struct OgqPlan { int sched, bm, bk, gx, pad, ak; };

// oMLX's _plan (mean rows per expert and K; measured by oMLX on M5 Ultra), as Qwen35::ogq.
inline OgqPlan ogq_plan(int R, int E, int K) {
  const double per = (double)R / std::max(1, E);
  OgqPlan p{0, 0, 64, 32, 0, 1};
  if (per < 36 || (K < 1024 && per < 120)) p.sched = 1, p.bm = 64, p.gx = 0;
  else if (K < 1024) p.sched = 0, p.bm = 96, p.bk = 128;
  else if (per < 48) p.sched = 1, p.bm = 64;
  else if (per < 96) p.sched = 1, p.bm = 96;
  else p.sched = 0, p.bm = 128, p.bk = 128, p.pad = 8192;
  p.ak = p.sched == 1 ? 1 : K % p.bk == 0;
  return p;
}
inline int ogq_max_tiles(int R, int E, int bm) { return (R + bm - 1) / bm + std::min(E, R); }
// Bytes of one tile list for R sorted rows over E experts (any plan: tiles of >= 64 rows).
inline size_t ogq_list_bytes(int R, int E) { return (size_t)(R / 64 + E + 2) * 16; }
inline bool ogq_shape_ok(bool nax, int bits, int N, int K, int E, bool flipped = false) {
  return nax && bits == 4 && !flipped && N % 64 == 0 && K % 64 == 0 && E <= 1024;
}

// Tile list for `bm`-row tiles from moe_sort's offsets / perm (one threadgroup); topk > 0 also writes rmap.
inline void ogq_tiles(Enc& e, const BufRef& offs, const BufRef& perm, const BufRef& tiles, const BufRef& cnt,
                      const BufRef& rmap, int R, int E, int bm, int topk) {
  struct { int R, E, mt, k; } tp{R, E, ogq_max_tiles(R, E, bm), topk};
  char nm[24];
  snprintf(nm, sizeof nm, "omg_tiles_%d", bm);
  e.k(nm).buf(0, offs).buf(1, perm).buf(2, tiles).buf(3, cnt).buf(4, rmap).args(5, tp);
  e.groups(S3(1), S3(1024));
}

// C[R, N] = A @ W[expert]^T over the list (A: the sorted rows [R, K], or with map the token rows read through rmap).
// fp4: MXFP4 experts (omg_gqmm_fp4: wq the packed e2m1 codes, s the e8m0 scales of 32, b unused). nv4: NVFP4 experts
// (omg_gqmm_nv4: s the e4m3 scales of 16, b the f32 per-expert global scales [E]).
inline void ogq_gemm(Enc& e, const OgqPlan& p, const BufRef& A, const BufRef& wq, const BufRef& s, const BufRef& b,
                     const BufRef& tiles, const BufRef& cnt, const BufRef& rmap, const BufRef& C, int R, int E, int N,
                     int K, bool map, bool fp4 = false, bool nv4 = false) {
  char nm[64];
  snprintf(nm, sizeof nm, "omg_gqmm_%s%c%d_k%d_x%d_p%d_a%d_e0%s", nv4 ? "nv4_" : fp4 ? "fp4_" : "", p.sched ? 'd' : 's',
           p.bm, p.bk, p.gx, p.pad, p.ak, map ? "m" : "");
  struct { int N, K; } nk{N, K};
  e.k(nm).buf(0, A).buf(1, wq).buf(2, s).buf(4, tiles).buf(5, cnt).args(6, nk).buf(7, C).buf(8, rmap);
  if (!fp4) e.buf(3, b);
  const int mt = ogq_max_tiles(R, E, p.bm), ncol = N / 64;
  if (p.gx) e.groups(S3(p.gx, (mt + p.gx - 1) / p.gx * ncol), S3(32, 2, p.bm / 32));
  else e.groups(S3(ncol, mt), S3(32, 2, p.bm / 32));
}
