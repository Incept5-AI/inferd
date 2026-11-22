// MLX's NAX quantized matmul (third_party/mlx, unmodified arithmetic) reading the tile-major 4-bit layout of
// WXA16_TILED (q27-single, 2026-11-21): only the weight loader's addresses change (each 64-row tile's codes for one
// 64-group are two contiguous 1 KB blocks), so every dequantized value, every MMA and every output bit equal
// mlx_qmm_b4_bm<BM> on the MLX layout. Used for prefill-sized steps (M > 16) on tiled weights.
#include "mlx/backend/metal/kernels/utils.h"
#include "mlx/backend/metal/kernels/steel/gemm/gemm.h"
#include "mlx/backend/metal/kernels/steel/gemm/nax.h"
#include "mlx/backend/metal/kernels/steel/gemm/loader.h"
#include "mlx/backend/metal/kernels/quantized_nax.h"
using namespace mlx::steel;
// WXA16T_64: the weights are in 64-row tiles (2 KB group blocks; a 32-row tail tile with 1 KB blocks when N % 64 == 32).
constant bool qmmt_t64 [[function_constant(41)]];
constant bool qmmt_t64_v = is_function_constant_defined(qmmt_t64) && qmmt_t64;
// tile-major scales / biases in the codes' tile order (WXA16T_STILE; always with the 64-row layout)
constant bool qmmt_st [[function_constant(42)]];
constant bool qmmt_st_v = (is_function_constant_defined(qmmt_st) && qmmt_st) || qmmt_t64_v;
// residual epilogue (session 5): y = bf16(float(y) + float(bf16(acc))), the bits of a store into a scratch followed by
// add_inplace (kernels/common/core.metal), without the scratch round trip and the extra dispatch
constant bool qmmt_add [[function_constant(43)]];
constant bool qmmt_add_v = is_function_constant_defined(qmmt_add) && qmmt_add;
// QMMT_SWZ (session 5): dispatch order with the row blocks fastest (threadgroup id -> (id / gy, id % gy)), so the
// threadgroups in flight share one weight column tile instead of one activation row block; each tile's arithmetic and
// bits are unchanged
constant bool qmmt_swz [[function_constant(44)]];
constant bool qmmt_swz_v = is_function_constant_defined(qmmt_swz) && qmmt_swz;
// QMMT_GLU (session 6, Splash's `_g` epilogue): the gate_up linear ([gate; up] rows, N = 2I) writes silu(gate) * up
// straight into the [M, I] activation. A threadgroup takes 32 gate rows (c..c+31, simdgroup column 0) and the matching
// 32 up rows (I+c.., column 1); the gate simdgroup hands its bf16-rounded tile to its up partner through threadgroup
// memory in fragment order, and the up simdgroup applies silu_mul's exact expression (kernels/common/core.metal). Every
// accumulator keeps MLX's K order and op shape, so the bits equal the gate_up store followed by silu_mul. 32-row tiles
// (not t64), N % 64 == 0, BN 64.
constant bool qmmt_glu [[function_constant(45)]];
constant bool qmmt_glu_v = is_function_constant_defined(qmmt_glu) && qmmt_glu;

template <
    typename T,
    short BROWS,
    short BCOLS,
    short dst_ld,
    short reduction_dim,
    short tgp_size,
    short group_size,
    short bits>
struct TiledBlockLoader {
  static_assert(
      BCOLS <= group_size,
      "The group size should be larger than the columns");
  static_assert(
      group_size % BCOLS == 0,
      "The group size should be divisible by the columns");
  static_assert(
      bits == 2 || bits == 3 || bits == 4 || bits == 5 || bits == 6 ||
          bits == 8,
      "Template undefined for bits not in {2, 3, 4, 5, 6, 8}");

  MLX_MTL_CONST short pack_factor = get_pack_factor<bits, 8>();
  MLX_MTL_CONST short bytes_per_pack = get_bytes_per_pack<bits>();
  MLX_MTL_CONST short BCOLS_PACKED = BCOLS / pack_factor;
  MLX_MTL_CONST short n_reads =
      (BCOLS_PACKED * BROWS < tgp_size) ? 1 : (BCOLS_PACKED * BROWS) / tgp_size;
  MLX_MTL_CONST short group_steps = group_size / BCOLS;

  const int src_ld;
  const int tile_stride;
  short group_step_cnt;
  const int group_stride;

  const short thread_idx;
  const short bi;
  const short bj;

  threadgroup T* dst;
  const device uint8_t* src;
  const device T* scales;
  const device T* biases;
  const int s_step;  // scale step per group (t64: the tile's row count)

  // tile-major codes: row n's group-g run of 32 bytes at ((n / 32 * kg + g) * 32 + n % 32) * 32 (q27-single)
  TiledBlockLoader(
      const device uint8_t* src_,
      const device T* scales_,
      const device T* biases_,
      const int src_ld_,
      threadgroup T* dst_,
      ushort simd_group_id [[simdgroup_index_in_threadgroup]],
      ushort simd_lane_id [[thread_index_in_simdgroup]],
      const int y_col,
      const int N_ = 0) thread
      : src_ld(src_ld_),
        tile_stride(qmmt_t64_v && y_col + n_reads * (simd_group_id * 32 + simd_lane_id) / BCOLS_PACKED < (N_ & ~63) ? 2048 : 1024),
        group_step_cnt(0),
        group_stride(BROWS* src_ld / group_size),
        thread_idx(simd_group_id * 32 + simd_lane_id),
        bi(n_reads* thread_idx / BCOLS_PACKED),
        bj((n_reads * thread_idx) % BCOLS_PACKED),
        dst(dst_ + bi * dst_ld + bj * pack_factor),
        src(src_ + row_off(rmap(y_col, bi, N_), src_ld / group_size, N_) + bj * bytes_per_pack),
        scales(scales_ + srow_off(rmap(y_col, bi, N_), src_ld / group_size, N_) - (size_t)y_col * (src_ld / group_size)),
        biases(biases_ + srow_off(rmap(y_col, bi, N_), src_ld / group_size, N_) - (size_t)y_col * (src_ld / group_size)),
        s_step(qmmt_t64_v ? (y_col + bi < (N_ & ~63) ? 64 : 32) : qmmt_st_v ? 32 : 1) {
    static_assert(BCOLS == group_size && group_size == 64 && bits == 4 && reduction_dim == 1, "tile-major: BK = group = 64, 4-bit");
  }
  // weight row of tile row bi (QMMT_GLU: rows 0..31 gate c + bi, rows 32..63 up I + c + bi - 32, with y_col = c)
  static int rmap(int y_col, int bi, int N) {
    if (qmmt_glu_v) return bi < 32 ? y_col + bi : N / 2 + y_col + bi - 32;
    return y_col + bi;
  }
  // element offset of row n's group-0 scale (t64: tile-major scales, [(n / 64 * kg + g) * 64 + n % 64], tail [n64 * kg +
  // g * 32 + n - n64]; else MLX's [n * kg + g])
  static size_t srow_off(int n, int kg, int N) {
    if (qmmt_t64_v) {
      const int n64 = N & ~63;
      if (n < n64) return (size_t)(n / 64) * kg * 64 + n % 64;
      return (size_t)n64 * kg + (n - n64);
    }
    if (qmmt_st_v) return (size_t)(n / 32) * kg * 32 + n % 32;
    return (size_t)n * kg;
  }
  // byte offset of row n's group-0 run
  static size_t row_off(int n, int kg, int N) {
    if (qmmt_t64_v) {
      const int n64 = N & ~63;
      if (n < n64) return (size_t)(n / 64) * kg * 2048 + (n % 64) * 32;
      return (size_t)n64 * kg * 32 + (n - n64) * 32;
    }
    return (size_t)(n / 32) * kg * 1024 + (n % 32) * 32;
  }

  void load_unsafe() const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    T scale = *scales;
    T bias = *biases;
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          src + i * bytes_per_pack, scale, bias, dst + i * pack_factor);
    }
  }

  void load_safe(short2 src_tile_dim) const thread {
    if (BCOLS_PACKED * BROWS < tgp_size && bi >= BROWS) {
      return;
    }

    if (bi >= src_tile_dim.y) {
      for (int i = 0; i < n_reads * pack_factor; i++) {
        dst[i] = T(0);
      }
      return;
    }

    T scale = *scales;
    T bias = *biases;
    for (int i = 0; i < n_reads; i++) {
      dequantize<T, pack_factor, bits>(
          (device uint8_t*)(src + i * bytes_per_pack),
          scale,
          bias,
          dst + i * pack_factor);
    }
  }

  void next() thread {
    src += tile_stride;
    if (reduction_dim == 1) {
      if (group_steps > 1) {
        group_step_cnt++;
        if (group_step_cnt == group_steps) {
          group_step_cnt = 0;
          scales++;
          biases++;
        }
      } else {
        scales += s_step;
        biases += s_step;
      }
    } else {
      scales += group_stride;
      biases += group_stride;
    }
  }
};

template <
    typename T,
    const int group_size,
    const int bits,
    const bool aligned_N,
    const int BM = 64,
    const int BK = 64,
    const int BN = 64,
    const int WM = 2,
    const int WN = 2>
METAL_FUNC void qmmt_nax_tgp_impl(
    const device uint32_t* w,
    const device T* scales,
    const device T* biases,
    const device T* x,
    device T* y,
    threadgroup T* Ws,
    const constant int& K,
    const constant int& N,
    const constant int& M,
    uint3 tid [[threadgroup_position_in_grid]],
    uint lid [[thread_index_in_threadgroup]],
    uint simd_gid [[simdgroup_index_in_threadgroup]],
    uint simd_lid [[thread_index_in_simdgroup]],
    const int ldx = 0,
    const int ldw = 0) {
  // inference engine patch: ldx / ldw = the activation and weight row lengths when they differ from K (a K-slice of
  // a wider matrix, the GPU's share of an FFN split with the Neural Engine); 0 = K.
  const int LDX = ldx > 0 ? ldx : K, LDW = ldw > 0 ? ldw : K;
  static_assert(BK >= SIMD_SIZE, "BK should be larger than SIMD_SIZE");
  static_assert(BK % SIMD_SIZE == 0, "BK should be divisible by SIMD_SIZE");

  (void)lid;

  constexpr int pack_factor = get_pack_factor<bits, 8>();
  constexpr int bytes_per_pack = get_bytes_per_pack<bits>();

  constexpr int BK_padded = (BK + 16 / sizeof(T));

  using loader_w_t = TiledBlockLoader<
      T,
      BN,
      BK,
      BK_padded,
      1,
      WM * WN * SIMD_SIZE,
      group_size,
      bits>;

  // Set the block
  const int K_w = LDW * bytes_per_pack / pack_factor;
  const int K_g = LDW / group_size;
  const int y_row = tid.y * BM;
  const int y_col = qmmt_glu_v ? tid.x * 32 : tid.x * BN;
  const int ldy = qmmt_glu_v ? N / 2 : N;  // QMMT_GLU: the output is the [M, I] activation

  auto wl = (const device uint8_t*)w;

  x += y_row * static_cast<int64_t>(LDX);
  scales += y_col * K_g;
  biases += y_col * K_g;
  y += y_row * static_cast<int64_t>(ldy) + y_col;

  // Make the weight loader
  loader_w_t loader_w(wl, scales, biases, LDW, Ws, simd_gid, simd_lid, y_col, N);

  constexpr short SM = BM / WM;
  constexpr short SN = BN / WN;
  constexpr short SK = 32;

  constexpr short TM = SM / 16;
  constexpr short TN = SN / 16;
  constexpr short TK = SK / 16;

  const short tm = SM * (simd_gid / WN);
  const short tn = SN * (simd_gid % WN);

  constexpr bool transpose_a = false;
  constexpr bool transpose_b = true;

  const short sgp_sm = min(int(SM), M - (y_row + tm));
  const bool is_unaligned_sm = (sgp_sm != SM);

  const short sgp_sn = aligned_N ? SN : min(int(SN), N - (y_col + tn));

  const short tgp_bn = aligned_N ? BN : min(BN, int(N - (y_col)));
  const bool is_unaligned_bn = aligned_N ? false : (tgp_bn != BN);

  using AccumType = float;

  NAXTile<AccumType, TM, TN> Dtile;
  Dtile.clear();

  x += tm * LDX;

  dispatch_bool(!is_unaligned_sm, [&](auto kAlignedM) {
    dispatch_bool(aligned_N || !is_unaligned_bn, [&](auto kAlignedN) {
      for (int k = 0; k < K; k += BK) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if constexpr (kAlignedN.value) {
          loader_w.load_unsafe();
        } else {
          loader_w.load_safe(short2(BK, tgp_bn));
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);

        STEEL_PRAGMA_NO_UNROLL
        for (int kk1 = 0; kk1 < BK; kk1 += SK) {
          NAXTile<T, TM, TK> Atile;
          NAXTile<T, TN, TK> Btile;

          volatile int compiler_barrier;

          if constexpr (kAlignedM.value) {
            Atile.load(x + kk1, LDX);
          } else {
            Atile.load_safe(x + kk1, LDX, short2(SK, sgp_sm));
          }

          Btile.template load<T, BK_padded, 1>(Ws + tn * BK_padded + kk1);

          tile_matmad_nax(
              Dtile,
              Atile,
              metal::bool_constant<transpose_a>{},
              Btile,
              metal::bool_constant<transpose_b>{});

          (void)compiler_barrier;
        }

        x += BK;
        loader_w.next();
      }

      // Store results to device memory
      threadgroup_barrier(mem_flags::mem_threadgroup);
      if (qmmt_glu_v) {
        // gate simdgroup (column 0) -> threadgroup memory (bf16, fragment order) -> its up partner (column 1)
        threadgroup T* G = Ws + (simd_gid / WN) * (Dtile.kNumFrags * Dtile.kElemsPerFrag * 32);
        const bool gate = (simd_gid % WN) == 0;
        if (gate) {
          STEEL_PRAGMA_UNROLL
          for (short f = 0; f < Dtile.kNumFrags; ++f)
            STEEL_PRAGMA_UNROLL
            for (short i = 0; i < Dtile.kElemsPerFrag; ++i)
              G[(f * Dtile.kElemsPerFrag + i) * 32 + simd_lid] = T(Dtile.val_frags[f][i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (gate) return;
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < Dtile.kNumFrags; ++f)
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < Dtile.kElemsPerFrag; ++i) {
            const float g = float(G[(f * Dtile.kElemsPerFrag + i) * 32 + simd_lid]);
            const float u = float(T(Dtile.val_frags[f][i]));
            Dtile.val_frags[f][i] = float(T(float(T(g / (1.f + exp(-g)))) * u));
          }
        if constexpr (kAlignedM.value) Dtile.store(y + tm * ldy, ldy);
        else Dtile.store_safe(y + tm * ldy, ldy, short2(SN, sgp_sm));
        return;
      }
      if (qmmt_add_v) {
        NAXTile<AccumType, TM, TN> Ctile;
        if constexpr (kAlignedM.value && kAlignedN.value) Ctile.load(y + tm * N + tn, N);
        else if (kAlignedM.value && sgp_sn == SN) Ctile.load(y + tm * N + tn, N);
        else { Ctile.clear(); Ctile.load_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm)); }
        STEEL_PRAGMA_UNROLL
        for (short f = 0; f < Dtile.kNumFrags; ++f)
          STEEL_PRAGMA_UNROLL
          for (short i = 0; i < Dtile.kElemsPerFrag; ++i)
            Dtile.val_frags[f][i] = float(T(Dtile.val_frags[f][i])) + Ctile.val_frags[f][i];
      }

      if constexpr (kAlignedM.value && kAlignedN.value) {
        Dtile.store(y + tm * N + tn, N);
      } else if (kAlignedM.value && sgp_sn == SN) {
        Dtile.store(y + tm * N + tn, N);
      } else {
        Dtile.store_safe(y + tm * N + tn, N, short2(sgp_sn, sgp_sm));
      }
    });
  });
}

template <int BM, bool aligned_N, int BN = 64, int WN = 2>
[[kernel]] void qmmt(const device uint32_t* w [[buffer(0)]], const device bfloat16_t* scales [[buffer(1)]],
                     const device bfloat16_t* biases [[buffer(2)]], const device bfloat16_t* x [[buffer(3)]],
                     device bfloat16_t* y [[buffer(4)]], const constant int& K [[buffer(5)]],
                     const constant int& N [[buffer(6)]], const constant int& M [[buffer(7)]],
                     const constant int& LDW [[buffer(8)]],
                     uint3 tid0 [[threadgroup_position_in_grid]], uint3 ntg [[threadgroups_per_grid]],
                     uint lid [[thread_index_in_threadgroup]],
                     uint simd_gid [[simdgroup_index_in_threadgroup]], uint simd_lid [[thread_index_in_simdgroup]]) {
  uint3 tid = tid0;
  if (qmmt_swz_v) { const uint id = tid0.y * ntg.x + tid0.x; tid = uint3(id / ntg.y, id % ntg.y, tid0.z); }
  constexpr int BK = 64, BK_padded = BK + 16 / sizeof(bfloat16_t);
  threadgroup bfloat16_t Ws[BN * BK_padded];
  qmmt_nax_tgp_impl<bfloat16_t, 64, 4, aligned_N, BM, BK, BN, 2, WN>(w, scales, biases, x, y, Ws, K, N, M, tid, lid,
                                                                     simd_gid, simd_lid, 0, LDW);
}
#define QMMT(bm, al) template [[host_name("qmmt_b4_bm" #bm "_al" #al)]] [[kernel]] void qmmt<bm, al>( \
    const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,       \
    device bfloat16_t*, const constant int&, const constant int&, const constant int&, const constant int&, uint3, uint3, uint, uint, uint);
QMMT(32, true) QMMT(32, false) QMMT(64, true) QMMT(64, false) QMMT(128, true) QMMT(128, false)
// QMMT_BN=128 (session 5, opt-in): 128 output columns per threadgroup (8 simdgroups, WN 4): each activation row block is
// read by half as many threadgroups; per-element K order and op shape as at 64 (same bits)
#define QMMTN(bm, al) template [[host_name("qmmt_b4_bm" #bm "_bn128_al" #al)]] [[kernel]] void qmmt<bm, al, 128, 4>( \
    const device uint32_t*, const device bfloat16_t*, const device bfloat16_t*, const device bfloat16_t*,       \
    device bfloat16_t*, const constant int&, const constant int&, const constant int&, const constant int&, uint3, uint3, uint, uint, uint);
QMMTN(64, true) QMMTN(64, false) QMMTN(128, true) QMMTN(128, false)
