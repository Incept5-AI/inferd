// omg_gather (fn-decode §42, lane fn17; MOE_OGQ): tensor-unit sorted gathered quantized matmul for MoE prefill with
// segmented single-expert tiles, oMLX's tile-on-x grid layout, a fused silu(gate) * up epilogue and in-place token rows.
//
// Adapted from oMLX 0.8.2's `m5_gather_qmm_nax` (omlx/patches/m5_gather_qmm_nax.py: _MM_HEADER and _SCAN_HEADER,
// github.com/jundot/omlx, Copyright 2025 oMLX contributors, Apache License 2.0; licence in third_party/omlx/, credited
// in NOTICE). This file is a modified adaptation (Incept5, 2026), not a verbatim copy.
// What is theirs (namespace omlx_gqmm below, unchanged): the tile geometry, the dequantizing weight-tile loader, the
// seg / db schedules (gather_seg, gather_db), row-mapped activation loads, the gate/up row pairing and tile_of's grid
// layouts, and the tile pre-pass's scan (omlx_gqmm_tile_scan's second half).
// What differs here (inferd's layouts and arithmetic):
//   * store_act is inferd's moe_silu_mul (kernels/moe/moe.metal) op for op: h = bf16(float(bf16(g / (1 + exp(-g)))) * u)
//     on the bf16-rounded gate and up, so MOE_OGQ=2 writes the bytes gqmm + moe_silu_mul write (oMLX applies MLX's
//     compiled Sigmoid / Multiply functors in bf16 instead).
//   * the tile list is cut from moe_sort's expert offsets (omg_tiles) instead of scanning a sorted index array, and the
//     same kernel writes the sorted row -> token row map (perm / topk) for the row-mapped gate/up.
//   * entry points are ordinary Metal template kernels (omg_gqmm) with fixed affine 4-bit group-64 bf16 operands
//     instead of mx.fast.metal_kernel sources; the Fp4Q operand is kept but never instantiated.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/fp4.h"
#include "mlx/backend/metal/kernels/fp8.h"

// ---- oMLX 0.8.2 _MM_HEADER (unchanged) ----

using namespace metal;
using namespace mlx::steel;

namespace omlx_gqmm {

STEEL_CONST int kBN = 64;
STEEL_CONST int kWN = 2;
STEEL_CONST short kSM = 32;
STEEL_CONST short kSN = kBN / kWN;
STEEL_CONST short kSK = 32;
STEEL_CONST short kTM = kSM / 16;
STEEL_CONST short kTN = kSN / 16;
STEEL_CONST short kTK = kSK / 16;

// Tile geometry: BM rows in BM / 32 row simdgroups times kWN column
// simdgroups, K steps BK deep. kLT loader threads dequantize the kBN x BK
// weight tile, each kVPT consecutive values of one weight row: every
// thread when they split the tile evenly, else the largest power of two
// below the thread count (96-row tiles: 128 of 192).
template <int BM, int BK>
struct Geo {
  STEEL_CONST int kBM = BM;
  STEEL_CONST int kBK = BK;
  STEEL_CONST int kWM = BM / kSM;
  STEEL_CONST int kThreads = kWM * kWN * 32;
  STEEL_CONST int kLT = (kThreads & (kThreads - 1)) == 0
      ? kThreads
      : (kThreads > 256 ? 256 : (kThreads > 128 ? 128 : 64));
  STEEL_CONST int kVPT = kBN * BK / kLT;
  STEEL_CONST int kTPR = BK / kVPT;
  static_assert(BM % kSM == 0 && BK % kSK == 0, "tile geometry");
  static_assert(kTPR >= 1 && kTPR * kVPT == BK, "loader split");
};

// Affine: w = scale * q + bias computed in fp32 and rounded once to T, as
// mlx's dequantize() does (scale * q is exact in fp32).
template <typename T, int GS, int BITS>
struct AffineQ {
  using WT = T;
  STEEL_CONST int kBits = BITS;
  STEEL_CONST int kGroup = GS;
  const device T* scales;
  const device T* biases;

  struct P {
    float s;
    float b;
  };

  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
    biases += n;
  }
  METAL_FUNC P params(const int g) const thread {
    return P{float(scales[g]), float(biases[g])};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    return static_cast<WT>(p.s * float(q) + p.b);
  }
};

// FP4: e2m1 values times the group scale, dequantized to bfloat like
// mlx's fp QuantizedBlockLoader (Wtype = bfloat).
// GS 32 is MXFP4 (e8m0 scales), GS 16 is NVFP4 (e4m3 scales).
template <int GS>
struct Fp4Q {
  using WT = bfloat;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = GS;
  const device uint8_t* scales;

  struct P {
    float s;
  };

  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
  }
  METAL_FUNC P params(const int g) const thread {
    uint8_t sb = scales[g];
    if constexpr (GS == 16) {
      return P{float(static_cast<bfloat>(*(thread fp8_e4m3*)(&sb)))};
    } else {
      return P{float(static_cast<bfloat>(*(thread fp8_e8m0*)(&sb)))};
    }
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    uint8_t qb = uint8_t(q);
    return static_cast<WT>(p.s * float(*(thread fp4_e2m1*)(&qb)));
  }
};

// Gate/up pairing (activation epilogue): weight rows [gate; up] of one
// expert, half_n rows each. Row r of a paired kBN x BK weight tile loads
// weight row pair_row(r) past the tile's first gate row: 16-row blocks
// alternate the gate and the up rows of the same 16 output columns, so the
// two 16-column fragments of every simdgroup's 32-column block accumulate
// gate and up of the same output columns in the same lanes.
METAL_FUNC int pair_row(const int r, const int half_n) {
  return ((r >> 4) & 1) * half_n + ((r >> 5) << 4) + (r & 15);
}

// Split gate/up: gate and up are separate [E, half_n, K] operands.
// True when loader thread lid loads an up row (the odd 16-row blocks).
// The caller passes that thread the up operand; its row there is pair_row(r, 0).
template <typename G>
METAL_FUNC bool loads_up(const uint lid) {
  return ((lid / G::kTPR) >> 4) & 1;
}

// Epilogue operands. EPI 2 reads limit, in T.
// EPI 3 reads the float SwiGLU-OAI constants and the tile's expert scales.
template <typename T>
struct ActArgs {
  T limit;
  float alpha;
  float bound;
  float beta;
  float gate_scale;
  float up_scale;
};

// Activation epilogue of a paired simdgroup block (defined with the
// activation kernels only; see _ACT_HEADER).
template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    thread const ActArgs<T>& args);

// Weight-tile loader: loader thread lid owns row lid / kTPR of the
// kBN x BK tile and the kVPT values from column (lid % kTPR) * kVPT, in
// kNG chunks that each lie in one quantization group. fetch() reads the
// packed words and group parameters of one K step, store() dequantizes
// them into threadgroup memory (row stride BKP). The *_tail variants
// cover a K tail of k_valid (a multiple of 32) columns and never touch a
// word or group at or past it. PAIR maps tile rows through pair_row().
template <typename Q, typename G, bool PAIR = false>
struct TileLoader {
  using WT = typename Q::WT;
  using P = typename Q::P;
  STEEL_CONST int kBits = Q::kBits;
  STEEL_CONST int kVPT = G::kVPT;
  STEEL_CONST int kWords = kVPT * kBits / 32;
  STEEL_CONST int kPer = 32 / kBits;
  STEEL_CONST uint32_t kMask = (1u << kBits) - 1u;
  STEEL_CONST int kGV = kVPT < Q::kGroup ? kVPT : Q::kGroup;
  STEEL_CONST int kNG = kVPT / kGV;
  STEEL_CONST int kWPG = kGV * kBits / 32;
  STEEL_CONST int kBKP = G::kBK + 16 / sizeof(WT);
  static_assert(kWords * 32 == kVPT * kBits, "whole words per thread");
  static_assert(kWPG >= 1 && kNG * kWPG == kWords, "group split");

  const device uint32_t* src;
  Q q;
  const short row;
  const short col;
  uint32_t raw[kWords];
  P p[kNG];

  METAL_FUNC TileLoader(
      const device uint8_t* w_tile,
      const int K,
      thread const Q& q_,
      const uint lid,
      const int half_n = 0) thread
      : q(q_),
        row(short(lid / G::kTPR)),
        col(short((lid % G::kTPR) * kVPT)) {
    const size_t w_off = PAIR ? size_t(pair_row(row, half_n)) : size_t(row);
    src = (const device uint32_t*)(w_tile + w_off * (K * kBits / 8) +
                                   col * kBits / 8);
    q.advance(w_off * (K / Q::kGroup));
  }

  METAL_FUNC void fetch(const int kb) thread {
    const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      raw[i] = ptr[i];
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
    }
  }

  METAL_FUNC void fetch_tail(const int kb, const int k_valid) thread {
    const device uint32_t* ptr = src + kb * (G::kBK * kBits / 32);
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      if (col + i * kPer < k_valid) {
        raw[i] = ptr[i];
      }
    }
    STEEL_PRAGMA_UNROLL
    for (short g = 0; g < kNG; g++) {
      if (col + g * kGV < k_valid) {
        p[g] = q.params((kb * G::kBK + col + g * kGV) / Q::kGroup);
      }
    }
  }

  METAL_FUNC void store_words(threadgroup WT* Ws, const int k_valid) const
      thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kWords; i++) {
      if (col + i * kPer < k_valid) {
        vec<WT, kPer> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < kPer; j++) {
          v[j] = Q::dq(p[i / kWPG], (raw[i] >> (kBits * j)) & kMask);
        }
        *(threadgroup vec<WT, kPer>*)(dst + i * kPer) = v;
      }
    }
  }

  METAL_FUNC void store(threadgroup WT* Ws) const thread {
    store_words(Ws, G::kBK);
  }

  METAL_FUNC void zero(threadgroup WT* Ws) const thread {
    threadgroup WT* dst = Ws + row * kBKP + col;
    STEEL_PRAGMA_UNROLL
    for (short i = 0; i < kVPT; i++) {
      dst[i] = WT(0);
    }
  }
};

// One 32-deep sub-step of a simdgroup's 32 x 32 block: full row blocks run
// tile_matmad_nax; partial ones skip the 16-row fragments without rows
// (the tensor ops of the others are the ones tile_matmad_nax issues).
template <typename T, typename WT, int BKP, bool FULL>
METAL_FUNC void sub_step(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xn,
    const threadgroup WT* ws,
    const int K,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;

    volatile int compiler_barrier;

    Atile.load(xn, K);
    Btile.template load<WT, BKP, 1>(ws);

    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});

    (void)compiler_barrier;
  } else {
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        Arow.load_safe(xn + mm * 16 * K, K, short2(kSK, sgp_sm - mm * 16));
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

// Row-mapped activations (MAP): sorted row r of the product is token row
// rmap[r] of x, read in place instead of from a replicated copy. a_off[i][h]
// is this lane's element offset of activation row i * 16 + h * 8 + sc.y of
// its simdgroup block (rmap[row] * K + sc.x; rows past the block point at
// its last row), so lane values are exactly those NAXTile::load reads from
// the copy.
template <typename T, short R>
METAL_FUNC void load_a_map(
    thread NAXTile<T, R, kTK>& A,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const short i0) {
  STEEL_PRAGMA_UNROLL
  for (short r = 0; r < R; r++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const device T* xp = xk + a_off[i0 + r][h];
      STEEL_PRAGMA_UNROLL
      for (short kk = 0; kk < kTK; kk++) {
        const vec<T, 4> v = *(const device vec<T, 4>*)(xp + kk * 16);
        STEEL_PRAGMA_UNROLL
        for (short c = 0; c < 4; c++) {
          A.frag_at(r, kk)[h * 4 + c] = v[c];
        }
      }
    }
  }
}

// sub_step with row-mapped activations (xk: the token rows advanced to this
// sub-step's K offset): the same fragment values (rows past sgp_sm of a
// partial block zero as load_safe makes them) and the same tensor ops in the
// same order.
template <typename T, typename WT, int BKP, bool FULL>
METAL_FUNC void sub_step_map(
    thread NAXTile<float, kTM, kTN>& Dtile,
    const device T* xk,
    const thread uint (&a_off)[kTM][2],
    const threadgroup WT* ws,
    const short sgp_sm) {
  NAXTile<WT, kTN, kTK> Btile;
  if constexpr (FULL) {
    NAXTile<T, kTM, kTK> Atile;

    volatile int compiler_barrier;

    load_a_map<T, kTM>(Atile, xk, a_off, 0);
    Btile.template load<WT, BKP, 1>(ws);

    tile_matmad_nax(
        Dtile,
        Atile,
        metal::bool_constant<false>{},
        Btile,
        metal::bool_constant<true>{});

    (void)compiler_barrier;
  } else {
    const short2 sc = BaseNAXFrag::get_coord();
    Btile.template load<WT, BKP, 1>(ws);
    STEEL_PRAGMA_UNROLL
    for (short mm = 0; mm < kTM; mm++) {
      if (mm * 16 < sgp_sm) {
        NAXTile<T, 1, kTK> Arow;
        load_a_map<T, 1>(Arow, xk, a_off, mm);
        STEEL_PRAGMA_UNROLL
        for (short h = 0; h < 2; h++) {
          if (mm * 16 + h * 8 + sc.y >= sgp_sm) {
            STEEL_PRAGMA_UNROLL
            for (short kk = 0; kk < kTK; kk++) {
              STEEL_PRAGMA_UNROLL
              for (short c = 0; c < 4; c++) {
                Arow.frag_at(0, kk)[h * 4 + c] = T(0);
              }
            }
          }
        }
        STEEL_PRAGMA_UNROLL
        for (short nn = 0; nn < kTN; nn += 2) {
          STEEL_PRAGMA_UNROLL
          for (short kk = 0; kk < kTK; kk++) {
            BaseNAXFrag::mma(
                Dtile.frag_at(mm, nn),
                Dtile.frag_at(mm, nn + 1),
                Arow.frag_at(0, kk),
                metal::bool_constant<false>{},
                Btile.frag_at(nn, kk),
                Btile.frag_at(nn + 1, kk),
                metal::bool_constant<true>{});
          }
        }
      }
    }
  }
}

// Element offsets of this lane's activation rows (see load_a_map) for the
// simdgroup block starting at tile row m0 of a tile of tile_rows rows at
// sorted row row_start.
METAL_FUNC void map_rows(
    thread uint (&a_off)[kTM][2],
    const device uint32_t* rmap,
    const int row_start,
    const int tile_rows,
    const int m0,
    const int K) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(m0 + i * 16 + h * 8 + int(sc.y), tile_rows - 1);
      a_off[i][h] = rmap[row_start + r] * uint(K) + uint(sc.x);
    }
  }
}

// seg: mlx's segmented sorted gather kernel (affine_gather_qmm_rhs_seg_nax /
// fp_gather_qmm_rhs_seg_nax): one single-expert BM x kBN tile per
// threadgroup, the weight tile of each BK-deep K step dequantized into
// threadgroup memory between two barriers. K tail (K % BK, a multiple of
// 32): only its sub-steps run. N tail: weight rows past N are zero, stores
// are bounded.
//
// EPI > 0 (activation epilogue; N = 2 * half_n [gate; up] rows, aligned):
// the tile of fused columns [y_col, y_col + kBN) computes gate and up of
// output columns [y_col / 2, y_col / 2 + kBN / 2) through the paired row
// map and writes act(gate, up) to the [M, half_n] output.
// SPLIT: see loads_up; N is still 2 * half_n.
template <
    typename T,
    typename Q,
    typename G,
    bool ALIGN_N,
    bool ALIGN_K,
    int EPI = 0,
    bool MAP = false,
    bool SPLIT = false>
METAL_FUNC void gather_seg(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs<T> args = ActArgs<T>{}) {
  using WT = typename Q::WT;
  constexpr bool kPair = EPI != 0;
  static_assert(!kPair || ALIGN_N, "paired gate/up tiles are full");
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const short tgp_bn = ALIGN_N ? short(kBN) : short(min(kBN, N - y_col));
  const int k_remain = K - K_it * G::kBK;
  // First weight row of the tile past the expert's rows and the output
  // row stride (paired: the tile's first output column, half_n columns).
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;
  const int ldy = kPair ? half_n : N;

  const size_t w_row = size_t(expert) * (SPLIT ? half_n : N) + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, SPLIT ? 0 : half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);
  const bool row_live = ALIGN_N || loader.row < tgp_bn;

  if constexpr (!MAP) {
    x += size_t(row_start) * K;
  }
  y += size_t(row_start) * ldy + w_col;

  const short tm = kSM * short(sgid / kWN);
  const short tn = kSN * short(sgid % kWN);
  const short sgp_sm = short(min(int(kSM), max(0, rows - int(tm))));
  const short sgp_sn =
      ALIGN_N ? kSN : short(min(int(kSN), max(0, N - (y_col + tn))));
  const bool sg_active = sgp_sm > 0;
  uint a_off[kTM][2];
  if constexpr (MAP) {
    map_rows(a_off, rmap, row_start, rows, int(tm), K);
  }

  NAXTile<float, kTM, kTN> Dtile;
  Dtile.clear();
  // MAP: xn walks K over the token rows; a_off selects each lane's rows.
  const device T* xn = MAP ? x : x + tm * K;
  const threadgroup WT* ws = Ws + tn * BKP;

  dispatch_bool(sgp_sm == kSM, [&](auto kAlignedM) {
    for (int k = 0; k < K_it; k++) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch(k);
          loader.store(Ws);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < G::kBK; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
      xn += G::kBK;
    }

    if (!ALIGN_K) {
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (loads) {
        if (row_live) {
          loader.fetch_tail(K_it, k_remain);
          loader.store_words(Ws, k_remain);
        } else {
          loader.zero(Ws);
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);

      STEEL_PRAGMA_NO_UNROLL
      for (int kk1 = 0; kk1 < k_remain; kk1 += kSK) {
        if (sg_active) {
          if constexpr (MAP) {
            sub_step_map<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, a_off, ws + kk1, sgp_sm);
          } else {
            sub_step<T, WT, BKP, kAlignedM.value>(
                Dtile, xn + kk1, ws + kk1, K, sgp_sm);
          }
        }
      }
    }

    if constexpr (kPair) {
      if (sg_active) {
        store_act<T, EPI>(
            Dtile, y + tm * ldy + tn / 2, ldy, int(sgp_sm), args);
      }
    } else if (kAlignedM.value && sgp_sn == kSN) {
      Dtile.store(y + tm * N + tn, N);
    } else if (sg_active) {
      Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
    }
  });
}

// db: the same tiles and arithmetic with double-buffered 64-deep weight
// tiles: the packed words of step k + 1 are fetched before the tensor ops
// of step k and dequantized into the other buffer after them, so each K
// step has a single barrier. Activation fragments are read straight from
// device memory (rows past the tile are clamped to its last row and never
// stored) and 16-row fragments without rows of the tile are skipped.
// Requires K % 64 == 0 and N % 64 == 0. EPI > 0: the activation epilogue
// of gather_seg, SPLIT as there.
template <
    typename T,
    typename Q,
    typename G,
    int EPI = 0,
    bool MAP = false,
    bool SPLIT = false>
METAL_FUNC void gather_db(
    const device T* x,
    const device uint32_t* rmap,
    const device uint8_t* w,
    thread Q& q,
    const uint4 desc,
    const int y_col,
    device T* y,
    const int N,
    const int K,
    threadgroup typename Q::WT* Ws,
    const uint sgid,
    const uint lane,
    const ActArgs<T> args = ActArgs<T>{}) {
  using WT = typename Q::WT;
  static_assert(G::kBK == 64, "db runs 64-deep K steps");
  constexpr bool kPair = EPI != 0;
  constexpr int BKP = G::kBK + 16 / sizeof(WT);
  constexpr int kTile = kBN * BKP;
  const int row_start = int(desc.x);
  const uint32_t expert = desc.y;
  const int tile_rows = int(desc.z);

  const int K_w = K * Q::kBits / 8;
  const int K_g = K / Q::kGroup;
  const int K_it = K / G::kBK;
  const int half_n = N / 2;
  const int w_col = kPair ? y_col / 2 : y_col;

  const size_t w_row = size_t(expert) * (SPLIT ? half_n : N) + w_col;
  q.advance(w_row * K_g);
  TileLoader<Q, G, kPair> loader(
      w + w_row * K_w, K, q, sgid * 32 + lane, SPLIT ? 0 : half_n);
  const bool loads = G::kLT == G::kThreads || sgid * 32 + lane < uint(G::kLT);

  const int m0 = kSM * int(sgid / kWN);
  const int rows = min(int(kSM), tile_rows - m0);
  // MAP: x holds the token rows; offsets address them through rmap.
  const device T* xs = MAP
      ? x
      : x + size_t(row_start + max(0, min(m0, tile_rows - 1))) * K;

  const short2 sc = BaseNAXFrag::get_coord();
  metal::conditional_t<MAP, uint, int> x_off[kTM][2];
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < kTM; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < 2; h++) {
      const int r = min(int(i * 16 + sc.y + h * 8), max(rows, 1) - 1);
      if constexpr (MAP) {
        x_off[i][h] = rmap[row_start + min(m0 + r, tile_rows - 1)] * uint(K) +
            uint(sc.x);
      } else {
        x_off[i][h] = r * K + sc.x;
      }
    }
  }
  const short m_frags = rows > 0 ? short((rows + 15) / 16) : short(0);
  const threadgroup WT* wsg = Ws + (sgid % kWN) * kSN * BKP;

  NAXTile<float, kTM, kTN> D;
  D.clear();

  if (loads) {
    loader.fetch(0);
    loader.store(Ws);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int kb = 0; kb < K_it; kb++) {
    const bool more = kb + 1 < K_it;
    if (more && loads) {
      loader.fetch(kb + 1);
    }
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
              BaseNAXFrag::mma(
                  D.frag_at(i, j),
                  D.frag_at(i, j + 1),
                  Atile.frag_at(0, kk),
                  metal::bool_constant<false>{},
                  Btile.frag_at(j, kk),
                  Btile.frag_at(j + 1, kk),
                  metal::bool_constant<true>{});
            }
          }
        }
      }
    }
    if (more && loads) {
      loader.store(Ws + ((kb + 1) & 1) * kTile);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }

  if constexpr (kPair) {
    if (rows > 0) {
      store_act<T, EPI>(
          D,
          y + size_t(row_start + m0) * half_n + w_col + (kSN / 2) * (sgid % kWN),
          half_n,
          rows,
          args);
    }
  } else {
    device T* yb = y + size_t(row_start + m0) * N + y_col + kSN * (sgid % kWN);
    if (rows >= kSM) {
      D.store(yb, N);
    } else if (rows > 0) {
      D.store_safe(yb, N, short2(kSN, short(rows)));
    }
  }
}

// The row tile and output column of this threadgroup. GX == 0: grid
// (columns, tiles) as mlx lays it out. GX > 0: tile t on grid x t % GX and
// (t / GX, column) on y, so all threadgroups of a row tile share one x
// coordinate and a tile's columns run GX threadgroups apart.
template <int GX>
METAL_FUNC bool tile_of(
    const device uint32_t* tiles,
    const uint tile_count,
    const uint3 tid,
    const int N,
    thread uint4& desc,
    thread int& y_col) {
  uint t;
  uint c;
  if constexpr (GX > 0) {
    const uint n_cols = uint((N + kBN - 1) / kBN);
    t = (tid.y / n_cols) * GX + tid.x;
    c = tid.y % n_cols;
  } else {
    t = tid.y;
    c = tid.x;
  }
  if (t >= tile_count) {
    return false;
  }
  desc = *((const device uint4*)tiles + t);
  y_col = int(c) * kBN;
  return true;
}

} // namespace omlx_gqmm

// ---- inferd: the gate/up epilogue (moe_silu_mul's arithmetic) ----
namespace omlx_gqmm {
METAL_FUNC bfloat omg_silu_mul(float gacc, float uacc) {
  const float g = float(bfloat(gacc)), u = float(bfloat(uacc));
  return bfloat(float(bfloat(g / (1.f + exp(-g)))) * u);
}
template <typename T, int EPI, typename DTile>
METAL_FUNC void store_act(
    thread const DTile& D,
    device T* y,
    const int ld,
    const int rows,
    thread const ActArgs<T>& args) {
  const short2 sc = BaseNAXFrag::get_coord();
  STEEL_PRAGMA_UNROLL
  for (short i = 0; i < DTile::kTileRows; i++) {
    STEEL_PRAGMA_UNROLL
    for (short h = 0; h < BaseNAXFrag::kElemRows; h++) {
      const int r = i * BaseNAXFrag::kFragRows +
          h * BaseNAXFrag::kElemRowsJump + sc.y;
      if (r < rows) {
        vec<T, BaseNAXFrag::kElemCols> v;
        STEEL_PRAGMA_UNROLL
        for (short j = 0; j < BaseNAXFrag::kElemCols; j++) {
          const short e = h * BaseNAXFrag::kElemCols + j;
          v[j] = static_cast<T>(omg_silu_mul(D.frag_at(i, 0)[e], D.frag_at(i, 1)[e]));
        }
        *(device vec<T, BaseNAXFrag::kElemCols>*)(y + size_t(r) * ld + sc.x) =
            v;
      }
    }
  }
}
} // namespace omlx_gqmm

// ---- tile list from moe_sort's offsets (oMLX's scan, second half), plus the row map ----
// tiles[t] = (row_start, expert, rows, 0), expert-major, each expert's rows cut into BM-row tiles. p = (R, E, max_tiles,
// k): k > 0 also writes rmap[q] = perm[q] / k. One threadgroup of 1024 threads, E <= 1024.
template <int BM>
[[kernel]] void omg_tiles(
    const device int* offs [[buffer(0)]],
    const device int* perm [[buffer(1)]],
    device uint32_t* tiles [[buffer(2)]],
    device uint32_t* tile_count [[buffer(3)]],
    device uint32_t* rmap [[buffer(4)]],
    constant int4& p [[buffer(5)]],
    uint lid [[thread_index_in_threadgroup]],
    uint3 tgs3 [[threads_per_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  threadgroup uint32_t run_start[1024];
  threadgroup uint32_t run_end[1024];
  threadgroup uint32_t simd_tot[32];
  const uint tg_size = tgs3.x;
  const int M = p.x, E = p.y;
  const uint32_t max_tiles = uint32_t(p.z);
  for (int e = int(lid); e < E; e += int(tg_size)) {
    run_start[e] = uint32_t(offs[e]);
    run_end[e] = uint32_t(e + 1 < E ? offs[e + 1] : M);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint n_simd = (tg_size + 31) / 32;
  uint32_t running = 0;
  for (int base = 0; base < E; base += int(tg_size)) {
    const int e = base + int(lid);
    uint32_t start = 0;
    uint32_t cnt = 0;
    if (e < E) {
      start = run_start[e];
      const uint32_t end = run_end[e];
      cnt = end > start ? end - start : 0;
    }
    const uint32_t nt = (cnt + BM - 1) / BM;
    const uint32_t local = simd_prefix_exclusive_sum(nt);
    const uint32_t stot = simd_sum(nt);
    if (lane == 0) {
      simd_tot[sg] = stot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint32_t prefix = 0;
    uint32_t total = 0;
    for (uint s = 0; s < n_simd; s++) {
      const uint32_t v = simd_tot[s];
      prefix += (s < sg) ? v : 0;
      total += v;
    }
    const uint32_t off = running + prefix + local;
    for (uint32_t j = 0; j < nt && off + j < max_tiles; j++) {
      const uint32_t r = start + j * BM;
      *((device uint4*)tiles + off + j) =
          uint4(r, uint32_t(e), min(uint32_t(BM), start + cnt - r), 0);
    }
    running += total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (lid == 0) {
    tile_count[0] = min(running, max_tiles);
  }
  if (p.w > 0)
    for (int r = int(lid); r < M; r += int(tg_size)) rmap[r] = uint32_t(perm[r] / p.w);
}
#define OMG_TILES(bm) template [[host_name("omg_tiles_" #bm)]] [[kernel]] void omg_tiles<bm>( \
    const device int*, const device int*, device uint32_t*, device uint32_t*, device uint32_t*, constant int4&, uint, uint3, uint, uint);
OMG_TILES(64) OMG_TILES(96) OMG_TILES(128)

// ---- the matmul: y[R, N] (EPI 1: [R, N / 2] = silu(gate) * up of the [gate; up] rows) = x @ w[expert]^T ----
// x: the sorted rows [R, K] (MAP: the token rows [T, K], read through rmap). nk = (N, K). Grid: GX == 0 (columns,
// tiles), else (GX, ceil(max_tiles / GX) * columns); threadgroup (32, 2, BM / 32).
template <int BM, int BK, int SCHED, int GX, int PAD, bool ALIGN_K, int EPI, bool MAP, int BITS>
[[kernel]] void omg_gqmm(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device bfloat16_t* scales [[buffer(2)]],
    const device bfloat16_t* biases [[buffer(3)]],
    const device uint32_t* tiles [[buffer(4)]],
    const device uint32_t* tile_count [[buffer(5)]],
    constant int2& nk [[buffer(6)]],
    device bfloat16_t* y [[buffer(7)]],
    const device uint32_t* rmap [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using T = bfloat16_t;
  using Q = omlx_gqmm::AffineQ<T, 64, BITS>;  // 4 (oMLX's) or 8 (MOE_OGQ8: the loader is generic in kBits)
  using G = omlx_gqmm::Geo<BM, BK>;
  using WT = typename Q::WT;
  constexpr int BKP = BK + 16 / sizeof(WT);
  threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(WT)];
  const int N = nk.x, K = nk.y;
  uint4 desc;
  int y_col;
  if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], tgp, N, desc, y_col)) return;
  Q q{scales, biases};
  if constexpr (SCHED == 1) {
    omlx_gqmm::gather_db<T, Q, G, EPI, MAP>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K, Ws, sgid, lane);
  } else {
    omlx_gqmm::gather_seg<T, Q, G, true, ALIGN_K, EPI, MAP>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K,
                                                           Ws, sgid, lane);
  }
}
// name: omg_gqmm_<s|d><BM>_k<BK>_x<GX>_p<PAD>_a<ALIGN_K>_e<EPI><m: MAP>
#define OMG_MMB(sc, s, bm, bk, gx, pad, ak, epi, map, mn, bits, bn) \
  template [[host_name("omg_gqmm_" #sc #bm "_k" #bk "_x" #gx "_p" #pad "_a" #ak "_e" #epi mn bn)]] [[kernel]] void \
  omg_gqmm<bm, bk, s, gx, pad, ak, epi, map, bits>(const device bfloat16_t*, const device uint32_t*, const device bfloat16_t*, \
      const device bfloat16_t*, const device uint32_t*, const device uint32_t*, constant int2&, device bfloat16_t*, \
      const device uint32_t*, uint3, uint, uint);
#define OMG_MM(sc, s, bm, bk, gx, pad, ak, epi, map, mn) OMG_MMB(sc, s, bm, bk, gx, pad, ak, epi, map, mn, 4, "") \
  OMG_MMB(sc, s, bm, bk, gx, pad, ak, epi, map, mn, 8, "_b8")
#define OMG_MM3(sc, s, bm, bk, gx, pad, ak) OMG_MM(sc, s, bm, bk, gx, pad, ak, 0, false, "") \
  OMG_MM(sc, s, bm, bk, gx, pad, ak, 1, false, "") OMG_MM(sc, s, bm, bk, gx, pad, ak, 1, true, "m")
// oMLX's _plan configurations (affine, K % 64 == 0, N % 64 == 0): db 64 (plain / tile-on-x), db 96 (x), seg 96 bk128
// (x), seg 128 bk128 (x, pad 8192); seg tiles with and without a K tail of their 128-deep steps.
OMG_MM3(d, 1, 64, 64, 0, 0, 1) OMG_MM3(d, 1, 64, 64, 32, 0, 1) OMG_MM3(d, 1, 96, 64, 32, 0, 1)
OMG_MM3(s, 0, 96, 128, 32, 0, 1) OMG_MM3(s, 0, 96, 128, 32, 0, 0)
OMG_MM3(s, 0, 128, 128, 32, 8192, 1) OMG_MM3(s, 0, 128, 128, 32, 8192, 0)
// ogq-all (26 Nov): plain outputs from the token rows read in place (EPI 0 + MAP, "_e0m"), for the per-model MoE paths
// whose activation stays a separate kernel (GLM-5.3-Flash's clamped SwiGLU on split gate / up, Hy4's on [gate; up]).
#define OMG_MM0M(sc, s, bm, bk, gx, pad, ak) OMG_MM(sc, s, bm, bk, gx, pad, ak, 0, true, "m")
OMG_MM0M(d, 1, 64, 64, 0, 0, 1) OMG_MM0M(d, 1, 64, 64, 32, 0, 1) OMG_MM0M(d, 1, 96, 64, 32, 0, 1)
OMG_MM0M(s, 0, 96, 128, 32, 0, 1) OMG_MM0M(s, 0, 96, 128, 32, 0, 0)
OMG_MM0M(s, 0, 128, 128, 32, 8192, 1) OMG_MM0M(s, 0, 128, 128, 32, 8192, 0)

// ---- ogq-all (26 Nov): MXFP4 experts (DeepSeek V4.1 Flash), oMLX's Fp4Q<32> operand ----
// Same tiles, schedules and plan as omg_gqmm; the weight tile is dequantized as MLX's fp QuantizedBlockLoader does
// (bf16(float(bf16(e8m0 scale)) * float(e2m1))), so the bits are mx_gqmm's (fp_gather_qmm_rhs_nax). Buffers as omg_gqmm
// with 2 = the uint8 e8m0 scales and no biases. Plain outputs (EPI 0), MAP optional.
template <int BM, int BK, int SCHED, int GX, int PAD, bool ALIGN_K, bool MAP>
[[kernel]] void omg_gqmm_fp4(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    const device uint32_t* tiles [[buffer(4)]],
    const device uint32_t* tile_count [[buffer(5)]],
    constant int2& nk [[buffer(6)]],
    device bfloat16_t* y [[buffer(7)]],
    const device uint32_t* rmap [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using T = bfloat16_t;
  using Q = omlx_gqmm::Fp4Q<32>;
  using G = omlx_gqmm::Geo<BM, BK>;
  using WT = typename Q::WT;
  constexpr int BKP = BK + 16 / sizeof(WT);
  threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(WT)];
  const int N = nk.x, K = nk.y;
  uint4 desc;
  int y_col;
  if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], tgp, N, desc, y_col)) return;
  Q q{scales};
  if constexpr (SCHED == 1) {
    omlx_gqmm::gather_db<T, Q, G, 0, MAP>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K, Ws, sgid, lane);
  } else {
    omlx_gqmm::gather_seg<T, Q, G, true, ALIGN_K, 0, MAP>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K, Ws,
                                                         sgid, lane);
  }
}
#define OMG_FP(sc, s, bm, bk, gx, pad, ak, map, mn) \
  template [[host_name("omg_gqmm_fp4_" #sc #bm "_k" #bk "_x" #gx "_p" #pad "_a" #ak "_e0" mn)]] [[kernel]] void \
  omg_gqmm_fp4<bm, bk, s, gx, pad, ak, map>(const device bfloat16_t*, const device uint32_t*, const device uint8_t*, \
      const device uint32_t*, const device uint32_t*, constant int2&, device bfloat16_t*, const device uint32_t*, uint3, \
      uint, uint);
#define OMG_FP2(sc, s, bm, bk, gx, pad, ak) OMG_FP(sc, s, bm, bk, gx, pad, ak, false, "") OMG_FP(sc, s, bm, bk, gx, pad, ak, true, "m")
OMG_FP2(d, 1, 64, 64, 0, 0, 1) OMG_FP2(d, 1, 64, 64, 32, 0, 1) OMG_FP2(d, 1, 96, 64, 32, 0, 1)
OMG_FP2(s, 0, 96, 128, 32, 0, 1) OMG_FP2(s, 0, 96, 128, 32, 0, 0)
OMG_FP2(s, 0, 128, 128, 32, 8192, 1) OMG_FP2(s, 0, 128, 128, 32, 8192, 0)

// ---- ogq-all (26 Nov): NVFP4 experts with a per-expert global scale (Inkling 2 Mini, MLX's "_hgs" kernels) ----
// MLX's fp QuantizedBlockLoader with has_global_scale: scale = float(bf16(e4m3)) * (global_scale[expert] / (448 x 6)),
// w = bf16(scale * float(e2m1)). Buffers as omg_gqmm_fp4 plus 3 = the f32 global scales [E].
struct Nv4Q {
  using WT = bfloat;
  STEEL_CONST int kBits = 4;
  STEEL_CONST int kGroup = 16;
  const device uint8_t* scales;
  float inv;
  struct P {
    float s;
  };
  METAL_FUNC void advance(const size_t n) thread {
    scales += n;
  }
  METAL_FUNC P params(const int g) const thread {
    uint8_t sb = scales[g];
    return P{float(static_cast<bfloat>(*(thread fp8_e4m3*)(&sb))) * inv};
  }
  METAL_FUNC static WT dq(thread const P& p, const uint32_t q) {
    uint8_t qb = uint8_t(q);
    return static_cast<WT>(p.s * float(*(thread fp4_e2m1*)(&qb)));
  }
};
template <int BM, int BK, int SCHED, int GX, int PAD, bool ALIGN_K, bool MAP>
[[kernel]] void omg_gqmm_nv4(
    const device bfloat16_t* x [[buffer(0)]],
    const device uint32_t* w [[buffer(1)]],
    const device uint8_t* scales [[buffer(2)]],
    const device float* gscale [[buffer(3)]],
    const device uint32_t* tiles [[buffer(4)]],
    const device uint32_t* tile_count [[buffer(5)]],
    constant int2& nk [[buffer(6)]],
    device bfloat16_t* y [[buffer(7)]],
    const device uint32_t* rmap [[buffer(8)]],
    uint3 tgp [[threadgroup_position_in_grid]],
    uint sgid [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
  using T = bfloat16_t;
  using Q = Nv4Q;
  using G = omlx_gqmm::Geo<BM, BK>;
  using WT = typename Q::WT;
  constexpr int BKP = BK + 16 / sizeof(WT);
  threadgroup WT Ws[(SCHED == 1 ? 2 : 1) * omlx_gqmm::kBN * BKP + PAD / sizeof(WT)];
  const int N = nk.x, K = nk.y;
  uint4 desc;
  int y_col;
  if (!omlx_gqmm::tile_of<GX>(tiles, tile_count[0], tgp, N, desc, y_col)) return;
  Q q{scales, gscale[desc.y] / (F8E4M3_MAX * F4E2M1_MAX)};
  if constexpr (SCHED == 1) {
    omlx_gqmm::gather_db<T, Q, G, 0, MAP>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K, Ws, sgid, lane);
  } else {
    omlx_gqmm::gather_seg<T, Q, G, true, ALIGN_K, 0, MAP>(x, rmap, (const device uint8_t*)w, q, desc, y_col, y, N, K, Ws,
                                                         sgid, lane);
  }
}
#define OMG_NV(sc, s, bm, bk, gx, pad, ak, map, mn) \
  template [[host_name("omg_gqmm_nv4_" #sc #bm "_k" #bk "_x" #gx "_p" #pad "_a" #ak "_e0" mn)]] [[kernel]] void \
  omg_gqmm_nv4<bm, bk, s, gx, pad, ak, map>(const device bfloat16_t*, const device uint32_t*, const device uint8_t*, \
      const device float*, const device uint32_t*, const device uint32_t*, constant int2&, device bfloat16_t*, \
      const device uint32_t*, uint3, uint, uint);
#define OMG_NV2(sc, s, bm, bk, gx, pad, ak) OMG_NV(sc, s, bm, bk, gx, pad, ak, false, "") OMG_NV(sc, s, bm, bk, gx, pad, ak, true, "m")
OMG_NV2(d, 1, 64, 64, 0, 0, 1) OMG_NV2(d, 1, 64, 64, 32, 0, 1) OMG_NV2(d, 1, 96, 64, 32, 0, 1)
OMG_NV2(s, 0, 96, 128, 32, 0, 1) OMG_NV2(s, 0, 96, 128, 32, 0, 0)
OMG_NV2(s, 0, 128, 128, 32, 8192, 1) OMG_NV2(s, 0, 128, 128, 32, 8192, 0)
