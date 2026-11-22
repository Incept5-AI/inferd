// WxA16 (q27-single, 2026-11-21): bf16 activations x the checkpoint's unflipped 4-/8-bit MLX affine weights on the
// neural accelerators' matmul2d, for small row counts (verify blocks, and optionally the decode row itself).
// Exact class: bf16 activations, fp32 accumulation, no weight copy and no int8 rounding. Per 64-group g:
//   y[m, n] = sum_g ( s[n,g] * P[m,n,g] + b[n,g] * X[m,g] ),  P = sum_k x[m,k] q[n,k] (matmul2d, float),
//   X[m,g] = sum_k x[m,k] over the group (wxa16_xsum, a fixed simd_sum order).
// Row-independence: a row's output depends only on that row's activations (the tensor op computes each element from
// one row of A and one column of W; the tile is always TM = 16 rows, padding rows are zero), the group order is fixed
// and the epilogue uses explicit fma; the split count depends on the weight shape only. So a row gets the same bits
// whether it is computed alone (M = 1) or inside a 16-row block, which is what makes verify rows equal plain decode
// when WXA16_MIN = 1 routes the decode row here too.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;
constant constexpr int G = 64;

// X[m, g] = sum of the group's 64 activations. One simdgroup per (row, group), 2 values per lane. grid (K/64*32, M).
struct XsArgs { int M, K; };
kernel void wxa16_xsum(device const bfloat* A [[buffer(0)]], device float* XS [[buffer(1)]], constant XsArgs& p [[buffer(2)]],
                       uint2 gid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int m = gid.y, g = gid.x / 32, kg = p.K / G;
  if (m >= p.M || g >= kg) return;
  const size_t o = (size_t)m * p.K + g * G + lane * 2;
  const float s = simd_sum(float(A[o]) + float(A[o + 1]));
  if (lane == 0) XS[(size_t)m * kg + g] = s;
}

// C[M, N] (op)= A W^T. Tile 16 x TN, NSG simdgroups, grid (ceil(M/16), ceil(N/TN), S); split z takes groups
// [z * gps, (z + 1) * gps) and writes float partials [S, M, N] (MODE 3) for splitk_reduce.
// MODE 0: C = bf16, 1: C += bf16 (residual), 2: C = float, 3: split-K float partial.
struct Wxa16Args { int M, N, K, gps, split; };
template <int TN, int MODE, int BITS, int NSG, int TM = 16>
kernel void wxa16_gemm(device const bfloat* A [[buffer(0)]], device const uint* Wq [[buffer(1)]],
                       device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                       device const float* XS [[buffer(5)]], device void* Cv [[buffer(6)]],
                       constant Wxa16Args& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]]) {
  const int M = p.M, N = p.N, K = p.K, kg = K / G;
  const int n0 = tg.y * TN, m0 = tg.x * TM;
  const int g0 = tg.z * p.gps, g1 = min(kg, g0 + p.gps);
  auto tA = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)A, DT2(K, M));
  using WE = metal::conditional_t<BITS == 4, uint4b_format, uint8_t>;
  auto tW = tensor<device WE, DT2, tensor_inline>((device uchar*)Wq, DT2(K, N));
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using AT = decltype(tA.slice(0, 0));
  using WT = decltype(tW.slice(0, 0));
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[128], mm[128];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    auto ix = acc.get_multidimensional_index(i);
    nn[i] = min(n0 + ix[0], N - 1) * kg;
    mm[i] = min(m0 + ix[1], M - 1) * kg;
  }
  for (int g = g0; g < g1; g++) {
    auto mA = tA.slice(g * G, m0);
    auto mW = tW.slice(g * G, n0);
    op.run(mA, mW, part);
    for (uint16_t i = 0; i < cap; ++i) {
      const float sw = float(S[nn[i] + g]), bw = float(B[nn[i] + g]);
      acc[i] = fma(bw, XS[mm[i] + g], fma(sw, part[i], acc[i]));
    }
  }
  for (uint16_t i = 0; i < cap; ++i) {
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = m0 + ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= M) continue;
    const size_t o = (size_t)m * N + n;
    if (MODE == 3) ((device float*)Cv)[(size_t)tg.z * M * N + o] = acc[i];
    else if (MODE == 2) ((device float*)Cv)[o] = acc[i];
    else if (MODE == 1) ((device bfloat*)Cv)[o] = bfloat(acc[i] + float(((device bfloat*)Cv)[o]));
    else ((device bfloat*)Cv)[o] = bfloat(acc[i]);
  }
}

#define WX(TN, MODE, BITS, NSG)                                                                                      \
  template [[host_name("w" #BITS "a16_" #TN "s" #NSG "_m" #MODE)]] kernel void wxa16_gemm<TN, MODE, BITS, NSG>(     \
      device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3);
#define WX4(TN, BITS, NSG) WX(TN, 0, BITS, NSG) WX(TN, 1, BITS, NSG) WX(TN, 2, BITS, NSG) WX(TN, 3, BITS, NSG)
WX4(32, 4, 1) WX4(64, 4, 1) WX4(64, 4, 2) WX4(128, 4, 4) WX4(128, 4, 2) WX4(256, 4, 4)
WX4(32, 8, 1) WX4(64, 8, 1) WX4(64, 8, 2) WX4(128, 8, 4)

// Prefill tiles (WXA16P_MIN, experiment): TM rows x 128 columns.
#define WXP(TM, NSG, MODE)                                                                                            \
  template [[host_name("w4a16p_" #TM "x128s" #NSG "_m" #MODE)]] kernel void wxa16_gemm<128, MODE, 4, NSG, TM>(        \
      device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3);
WXP(32, 4, 0) WXP(32, 4, 1) WXP(32, 4, 2) WXP(64, 4, 0) WXP(64, 4, 1) WXP(64, 4, 2) WXP(64, 8, 0) WXP(64, 8, 1) WXP(64, 8, 2)

// Staged variant (WXA16_STAGE=1, experiment): the weight tile's raw codes for KS groups are copied into threadgroup
// memory with coalesced 16-byte loads (one column's KS groups are KS*32 contiguous bytes), and the tensor op reads them
// from there. Same arithmetic per element as wxa16_gemm (same group order, same epilogue).
template <int TN, int MODE, int NSG, int KS>
kernel void wxa16s_gemm(device const bfloat* A [[buffer(0)]], device const uint* Wq [[buffer(1)]],
                        device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                        device const float* XS [[buffer(5)]], device void* Cv [[buffer(6)]],
                        constant Wxa16Args& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  constexpr int TM = 16, CB = KS * 32;  // bytes of one column's KS groups
  threadgroup uchar Ws[TN * CB];
  const int M = p.M, N = p.N, K = p.K, kg = K / G;
  const int n0 = tg.y * TN, m0 = tg.x * TM;
  const int g0 = tg.z * p.gps, g1 = min(kg, g0 + p.gps);
  auto tA = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)A, DT2(K, M));
  auto tW = tensor<threadgroup uint4b_format, DT2, tensor_inline>((threadgroup uchar*)Ws, DT2(KS * G, TN));
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using AT = decltype(tA.slice(0, 0));
  using WT = decltype(tW.slice(0, 0));
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[64], mm[64];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    auto ix = acc.get_multidimensional_index(i);
    nn[i] = min(n0 + ix[0], N - 1) * kg;
    mm[i] = min(m0 + ix[1], M - 1) * kg;
  }
  const size_t rowb = (size_t)K / 2;
  device const uchar* wb = (device const uchar*)Wq;
  constexpr int V = TN * CB / 16, T = 32 * NSG;  // 16-byte vectors per stage, threads
  for (int gs = g0; gs < g1; gs += KS) {
    const int ng = min(KS, g1 - gs);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int v = tid; v < V; v += T) {
      const int c = v / (CB / 16), off = (v % (CB / 16)) * 16;
      const int n = min(n0 + c, N - 1);
      uint4 val = uint4(0);
      if (off < ng * 32) val = *(device const uint4*)(wb + (size_t)n * rowb + (size_t)gs * 32 + off);
      *(threadgroup uint4*)(Ws + c * CB + off) = val;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < ng; j++) {
      const int g = gs + j;
      auto mA = tA.slice(g * G, m0);
      auto mW = tW.slice(j * G, 0);
      op.run(mA, mW, part);
      for (uint16_t i = 0; i < cap; ++i) {
        const float sw = float(S[nn[i] + g]), bw = float(B[nn[i] + g]);
        acc[i] = fma(bw, XS[mm[i] + g], fma(sw, part[i], acc[i]));
      }
    }
  }
  for (uint16_t i = 0; i < cap; ++i) {
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = m0 + ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= M) continue;
    const size_t o = (size_t)m * N + n;
    if (MODE == 3) ((device float*)Cv)[(size_t)tg.z * M * N + o] = acc[i];
    else if (MODE == 2) ((device float*)Cv)[o] = acc[i];
    else if (MODE == 1) ((device bfloat*)Cv)[o] = bfloat(acc[i] + float(((device bfloat*)Cv)[o]));
    else ((device bfloat*)Cv)[o] = bfloat(acc[i]);
  }
}
#define WXS(TN, MODE, NSG, KS)                                                                                         \
  template [[host_name("w4a16s_" #TN "s" #NSG "k" #KS "_m" #MODE)]] kernel void wxa16s_gemm<TN, MODE, NSG, KS>(       \
      device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device const float*,   \
      device void*, constant Wxa16Args&, uint3, uint);
#define WXS4(TN, NSG, KS) WXS(TN, 0, NSG, KS) WXS(TN, 1, NSG, KS) WXS(TN, 2, NSG, KS) WXS(TN, 3, NSG, KS)
WXS4(128, 4, 4) WXS4(64, 2, 4) WXS4(64, 4, 8) WXS4(128, 4, 2) WXS4(64, 4, 16) WXS4(64, 2, 16) WXS4(64, 2, 8) WXS4(32, 1, 16) WXS4(32, 1, 32) WXS4(32, 1, 8)

// ---- Tile-major 4-bit layout (WXA16_TILED, prototype) -------------------------------------------------------------
// Rows (output columns n) in tiles of 32; per tile, per 64-group g, one contiguous 1 KB block holding the 32 rows'
// 32-byte code runs for that group: byte offset ((t * kg + g) * 32 + c) * 32 for row t * 32 + c. Values are the
// checkpoint's bytes, moved; a row block that starts at a multiple of 32 rows keeps its MLX byte offset (rows_of).
// tile_repack: dst (the weight buffer) from src (a copy of it in MLX layout). grid: N * K / 32 threads (16 B each).
struct RepackArgs { uint N, K; };
kernel void tile_repack(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                        constant RepackArgs& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint kg = p.K / 64, total = p.N * p.K / 32;  // 16-byte vectors
  if (gid >= total) return;
  const uint part = gid & 1, c = (gid >> 1) & 31, blk = gid >> 6;  // dst order: block, row in tile, half
  const uint t = blk / kg, g = blk % kg, n = t * 32 + c;
  dst[gid] = src[(size_t)n * kg * 2 + g * 2 + part];
}

// wxa16 on the tile-major layout: each simdgroup owns one 32-row tile and streams its contiguous 1 KB group blocks
// straight from device memory into a 16 x 32 x 64 matmul2d (one simdgroup), same epilogue and group order as
// wxa16_gemm<32, MODE, 4, 1> (so the same bits as that instance, by construction of the op shape).
// grid (ceil(M/16), ceil(N/32 / NSG), S), 32 * NSG threads.
template <int MODE, int NSG, int TM = 16>
kernel void wxa16t_gemm(device const bfloat* A [[buffer(0)]], device const uchar* Wq [[buffer(1)]],
                        device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                        device const float* XS [[buffer(5)]], device void* Cv [[buffer(6)]],
                        constant Wxa16Args& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int TN = 32;
  const int M = p.M, N = p.N, K = p.K, kg = K / G;
  const int t = tg.y * NSG + sg;
  if (t * TN >= N) return;
  const int n0 = t * TN, m0 = tg.x * TM;
  const int g0 = tg.z * p.gps, g1 = min(kg, g0 + p.gps);
  auto tA = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)A, DT2(K, M));
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<1>> op;
  device const uchar* wt = Wq + (size_t)t * kg * 1024;
  using AT = decltype(tA.slice(0, 0));
  using WT = tensor<device uint4b_format, DT2, tensor_inline>;
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[64], mm[64];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    auto ix = acc.get_multidimensional_index(i);
    nn[i] = min(n0 + ix[0], N - 1) * kg;
    mm[i] = min(m0 + ix[1], M - 1) * kg;
  }
  for (int g = g0; g < g1; g++) {
    auto mA = tA.slice(g * G, m0);
    WT mW((device uchar*)(wt + (size_t)g * 1024), DT2(G, TN));
    op.run(mA, mW, part);
    for (uint16_t i = 0; i < cap; ++i) {
      const float sw = float(S[nn[i] + g]), bw = float(B[nn[i] + g]);
      acc[i] = fma(bw, XS[mm[i] + g], fma(sw, part[i], acc[i]));
    }
  }
  for (uint16_t i = 0; i < cap; ++i) {
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = m0 + ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= M) continue;
    const size_t o = (size_t)m * N + n;
    if (MODE == 3) ((device float*)Cv)[(size_t)tg.z * M * N + o] = acc[i];
    else if (MODE == 2) ((device float*)Cv)[o] = acc[i];
    else if (MODE == 1) ((device bfloat*)Cv)[o] = bfloat(acc[i] + float(((device bfloat*)Cv)[o]));
    else ((device bfloat*)Cv)[o] = bfloat(acc[i]);
  }
}
#define WXT(MODE, NSG)                                                                                                  \
  template [[host_name("w4a16t_s" #NSG "_m" #MODE)]] kernel void wxa16t_gemm<MODE, NSG>(                               \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3, uint);
WXT(0, 1) WXT(1, 1) WXT(2, 1) WXT(3, 1) WXT(0, 2) WXT(1, 2) WXT(2, 2) WXT(3, 2) WXT(0, 4) WXT(1, 4) WXT(2, 4) WXT(3, 4)
WXT(0, 8) WXT(1, 8) WXT(2, 8) WXT(3, 8)
kernel void copy_u4(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]], constant uint& n [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
  if (gid < n) dst[gid] = src[gid];
}

// Prefill row tiles on the tile-major layout (TM 32 / 64 rows per simdgroup; the weight block is read once per row tile).
#define WXTP(TM, MODE, NSG)                                                                                             \
  template [[host_name("w4a16t" #TM "_s" #NSG "_m" #MODE)]] kernel void wxa16t_gemm<MODE, NSG, TM>(                     \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3, uint);
WXTP(32, 0, 4) WXTP(32, 1, 4) WXTP(32, 2, 4) WXTP(64, 0, 4) WXTP(64, 1, 4) WXTP(64, 2, 4)
WXTP(32, 0, 8) WXTP(32, 1, 8) WXTP(32, 2, 8) WXTP(64, 0, 8) WXTP(64, 1, 8) WXTP(64, 2, 8)
