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
// wxa16t_v (lever 2, 22 Nov): wxa16t_gemm with the same per-element arithmetic (same op shape, group order and
// epilogue fma chain, so the same bits), restructured for 20+ core GPUs where the 16-row step reached only ~0.81 of
// the 1-row bandwidth. V bits:
//   1: the epilogue's per-group scale / bias (32 columns) and group sums (16 rows) are staged once per chunk of GC
//      groups in threadgroup memory instead of 3 device loads per accumulator element per group;
//   2: two groups' matmuls are issued before their two epilogues (independent work for the tensor units);
//   4: the activation tile (16 rows x GC groups) is loaded once per threadgroup into threadgroup memory and shared by
//      the NSG tiles (each simdgroup otherwise re-reads 2 KB of A per 1 KB weight block);
//   8: four groups' matmuls in flight before their epilogues (with 2: GC = 8 groups per chunk).
// grid (ceil(M/16), ceil(N/32 / NSG), S), 32 * NSG threads.
// TN 64 (lever 1, 22 Nov): 16 x 64 x 64 ops on the 64-row tile layout (WXA16T_64: a tensor's rows in 64-row tiles,
// tile T's group-g block of 2 KB at (T * kg + g) * 2048, row r of it at r * 32; when N % 64 == 32 the last 32 rows form
// one 32-row tile at the same place a 64-row tile would start, with 1 KB blocks). The op computes every element with
// the bits of the 16 x 32 x 64 op (micro op64: 0 of 2.4 M outputs differ on M5 Max / M5 Pro / M6, wide-range bf16), so
// TN does not change a row's bits; it only issues half the ops (M5 Pro 16-row gate_up 517 -> 376 us).
// Function constants (pso_fc): 41 = the codes are in 64-row tiles (a TN 32 simdgroup then reads one half of a 64-row
// block: 1 KB at +0 or +1 KB, group stride 2 KB); 42 = scales / biases tile-major in the codes' tile order. Neither
// changes a value or the arithmetic order, only addresses.
constant bool wx_l64_fc [[function_constant(41)]];
constant bool wx_st_fc [[function_constant(42)]];
constant bool wx_l64 = is_function_constant_defined(wx_l64_fc) && wx_l64_fc;
constant bool wx_st = is_function_constant_defined(wx_st_fc) && wx_st_fc;
template <int MODE, int NSG, int V, int TN = 32>
kernel void wxa16t_v(device const bfloat* A [[buffer(0)]], device const uchar* Wq [[buffer(1)]],
                     device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                     device const float* XS [[buffer(5)]], device void* Cv [[buffer(6)]],
                     constant Wxa16Args& p [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr bool STG = V & 1, PAIR = V & 2, TGA = V & 4, QUAD = V & 8;
  static_assert(TN == 32 || !STG, "the staged epilogue is laid out for 32 columns");
  constexpr int TM = 16, GC = QUAD && PAIR ? 8 : 4, AP = GC * G + 8;  // A pitch (bf16), padded
  constexpr int NP = QUAD ? 4 : PAIR ? 2 : 1;
  threadgroup float ep[STG ? NSG : 1][STG ? GC : 1][80];      // [0,32) scale, [32,64) bias, [64,80) group sums
  threadgroup bfloat As[TGA ? TM : 1][TGA ? AP : 1];
  const int M = p.M, N = p.N, K = p.K, kg = K / G;
  const int t = tg.y * NSG + sg;
  const bool act = t * TN < N;
  const int n0 = act ? t * TN : 0, m0 = tg.x * TM;
  const int g0 = tg.z * p.gps, g1 = min(kg, g0 + p.gps);
  auto tA = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)A, DT2(K, M));
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<1>> op;
  const int tr = act ? min(TN, N - n0) : TN;  // rows in this tile (TN 64: the last tile may hold 32)
  // Codes: base and group stride of this simdgroup's rows. Scales (tile-major, wx_st): base and group stride in
  // elements; a group's TN values sit on 1-2 cache lines instead of TN (MLX's [N][kg] rows; the separate scale and
  // bias rows made a 16-row 64-column op ~13% slower, micro op64 e1/e3/e5).
  size_t wb, sb;
  int ws, ss;
  {
    const int n64 = wx_l64 ? N & ~63 : 0;
    if (wx_l64 && n0 < n64) wb = (size_t)(n0 / 64) * kg * 2048 + (n0 % 64) * 32, ws = 2048, sb = (size_t)(n0 / 64) * kg * 64 + n0 % 64, ss = 64;
    else if (wx_l64) wb = (size_t)n64 * kg * 32, ws = 1024, sb = (size_t)n64 * kg, ss = 32;  // the 32-row tail tile
    else wb = (size_t)(n0 / 32) * kg * 1024, ws = 1024, sb = (size_t)(n0 / 32) * kg * 32, ss = 32;
  }
  device const uchar* wt = Wq + wb;
  device const bfloat* St = S + (wx_st ? sb : 0);
  device const bfloat* Bt = B + (wx_st ? sb : 0);
  using AT = metal::conditional_t<TGA, tensor<threadgroup bfloat, DT2, tensor_inline>, decltype(tA.slice(0, 0))>;
  using WT = tensor<device uint4b_format, DT2, tensor_inline>;
  auto pa = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto pb = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto pc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto pd = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[TN == 64 ? 32 : 64], mm[TN == 64 ? 32 : 64];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    auto ix = acc.get_multidimensional_index(i);
    nn[i] = STG ? ix[0] : wx_st ? min(int(ix[0]), tr - 1) : min(n0 + ix[0], N - 1) * kg;  // STG: the column inside the tile
    mm[i] = STG ? ix[1] : min(m0 + ix[1], M - 1) * kg;
  }
  auto amat = [&](int g, int j) {
    if constexpr (TGA) return tensor<threadgroup bfloat, DT2, tensor_inline>(&As[0][j * G], DT2(G, TM), array<int32_t, 2>{1, AP});
    else return tA.slice(g * G, m0);
  };
  auto epi = [&](thread auto& part, int g, int j) {
    for (uint16_t i = 0; i < cap; ++i) {
      float sw, bw, xs;
      if constexpr (STG) {
        sw = ep[sg][j][nn[i]], bw = ep[sg][j][32 + nn[i]], xs = ep[sg][j][64 + mm[i]];
      } else if (wx_st) {
        sw = float(St[g * ss + nn[i]]), bw = float(Bt[g * ss + nn[i]]), xs = XS[mm[i] + g];
      } else {
        sw = float(S[nn[i] + g]), bw = float(B[nn[i] + g]), xs = XS[mm[i] + g];
      }
      acc[i] = fma(bw, xs, fma(sw, part[i], acc[i]));
    }
  };
  const int tid = int(sg) * 32 + int(lane);
  for (int gc = g0; gc < g1; gc += GC) {
    const int ng = min(GC, g1 - gc);
    if constexpr (TGA || STG) {
      if constexpr (TGA) threadgroup_barrier(mem_flags::mem_threadgroup);
      else simdgroup_barrier(mem_flags::mem_threadgroup);
      if constexpr (TGA) {  // 16 rows x ng * 64 bf16, 16-byte vectors
        const int nv = TM * ng * (G / 8);
        for (int v = tid; v < nv; v += NSG * 32) {
          const int r = v / (ng * (G / 8)), c = v % (ng * (G / 8)), m = m0 + r;
          uint4 x = m < M ? *(device const uint4*)(A + (size_t)m * K + gc * G + c * 8) : uint4(0);
          *(threadgroup uint4*)(&As[r][c * 8]) = x;
        }
      }
      if constexpr (STG) {  // (row-major scales only: the host never sets wx_st with V & 1)
        const int nl = min(n0 + int(lane), N - 1) * kg, ml = min(m0 + int(lane % 16), M - 1) * kg;
        for (int j = 0; j < ng; j++) {
          ep[sg][j][lane] = float(S[nl + gc + j]);
          ep[sg][j][32 + lane] = float(B[nl + gc + j]);
          if (lane < 16) ep[sg][j][64 + lane] = XS[ml + gc + j];
        }
      }
      if constexpr (TGA) threadgroup_barrier(mem_flags::mem_threadgroup);
      else simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!act) continue;
    for (int j = 0; j < ng; j += NP) {
      const int g = gc + j, nj = min(NP, ng - j);
      auto run1 = [&](int jj, thread auto& part) {
        auto ma = amat(g + jj, j + jj);
        if (TN == 32 || tr == TN) {  // compile-time extents: a runtime column count made the op slower (M5 Pro)
          WT w((device uchar*)(wt + (size_t)(g + jj) * ws), DT2(G, TN));
          op.run(ma, w, part);
        } else {  // the 32-row tail tile of a 64-row layout
          WT w((device uchar*)(wt + (size_t)(g + jj) * ws), DT2(G, 32));
          op.run(ma, w, part);
        }
      };
      run1(0, pa);
      if (NP > 1 && nj > 1) run1(1, pb);
      if (NP > 2 && nj > 2) run1(2, pc);
      if (NP > 3 && nj > 3) run1(3, pd);
      epi(pa, g, j);
      if (NP > 1 && nj > 1) epi(pb, g + 1, j + 1);
      if (NP > 2 && nj > 2) epi(pc, g + 2, j + 2);
      if (NP > 3 && nj > 3) epi(pd, g + 3, j + 3);
    }
  }
  if (!act) return;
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
#define WXTV(MODE, NSG, V)                                                                                              \
  template [[host_name("w4a16t_s" #NSG "_m" #MODE "_v" #V)]] kernel void wxa16t_v<MODE, NSG, V>(                       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3, uint, uint);
#define WXTV4(NSG, V) WXTV(0, NSG, V) WXTV(1, NSG, V) WXTV(2, NSG, V) WXTV(3, NSG, V)
#define WXTVN(V) WXTV4(1, V) WXTV4(2, V) WXTV4(4, V) WXTV4(8, V)
WXTVN(0) WXTVN(1) WXTVN(2) WXTVN(3) WXTVN(4) WXTVN(5) WXTVN(6) WXTVN(7) WXTVN(8) WXTVN(10) WXTVN(12) WXTVN(14)
#define WXTV64(MODE, NSG, V)                                                                                            \
  template [[host_name("w4a16t64_s" #NSG "_m" #MODE "_v" #V)]] kernel void wxa16t_v<MODE, NSG, V, 64>(                 \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3, uint, uint);
#define WXTV64M(NSG, V) WXTV64(0, NSG, V) WXTV64(1, NSG, V) WXTV64(2, NSG, V) WXTV64(3, NSG, V)
#define WXTV64N(V) WXTV64M(2, V) WXTV64M(4, V) WXTV64M(8, V)
WXTV64N(0) WXTV64N(2) WXTV64N(4) WXTV64N(6)
// tile_repack_s64: scales or biases ([N][kg] bf16) into the same tile order: element (n, g) at ((n / 64) * kg + g) * 64 +
// n % 64, or n64 * kg + g * 32 + (n - n64) in the 32-row tail tile. grid: N * kg threads.
// tile_repack_s32 (l64 = 0): the 32-row order, (n, g) at ((n / 32) * kg + g) * 32 + n % 32.
struct RepackSArgs { uint N, K, l64; };
kernel void tile_repack_s64(device const ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]],
                            constant RepackSArgs& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint kg = p.K / 64, n64 = p.l64 ? p.N & ~63u : 0;
  if (!p.l64) {
    if (gid >= p.N * kg) return;
    const uint blk = gid / 32;
    dst[gid] = src[(size_t)(blk / kg * 32 + gid % 32) * kg + blk % kg];
    return;
  }
  if (gid >= p.N * kg) return;
  uint n, g;
  if (gid < n64 * kg) {
    const uint blk = gid / 64;
    n = blk / kg * 64 + gid % 64, g = blk % kg;
  } else {
    const uint v = gid - n64 * kg;
    n = n64 + v % 32, g = v / 32;
  }
  dst[gid] = src[(size_t)n * kg + g];
}
// tile_repack64: the 64-row tile layout above from a copy in MLX layout. grid: N * K / 32 threads (16 B each).
kernel void tile_repack64(device const uint4* src [[buffer(0)]], device uint4* dst [[buffer(1)]],
                          constant RepackArgs& p [[buffer(2)]], uint gid [[thread_position_in_grid]]) {
  const uint kg = p.K / 64, total = p.N * p.K / 32, n64 = p.N & ~63u;
  if (gid >= total) return;
  const uint part = gid & 1;
  const uint tail0 = n64 * kg * 2;  // first 16-byte vector of the 32-row tail tile
  uint n, g;
  if (gid < tail0) {
    const uint c = (gid >> 1) & 63, blk = gid >> 7, t = blk / kg;
    g = blk % kg, n = t * 64 + c;
  } else {
    const uint v = gid - tail0, c = (v >> 1) & 31;
    g = v >> 6, n = n64 + c;
  }
  dst[gid] = src[(size_t)n * kg * 2 + g * 2 + part];
}

// copy_u4 (the tiled repack copy) lives in kernels/common/core.metal, shared with MID_SNAP (same metallib).

// Prefill row tiles on the tile-major layout (TM 32 / 64 rows per simdgroup; the weight block is read once per row tile).
#define WXTP(TM, MODE, NSG)                                                                                             \
  template [[host_name("w4a16t" #TM "_s" #NSG "_m" #MODE)]] kernel void wxa16t_gemm<MODE, NSG, TM>(                     \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,  \
      device void*, constant Wxa16Args&, uint3, uint);
WXTP(32, 0, 4) WXTP(32, 1, 4) WXTP(32, 2, 4) WXTP(64, 0, 4) WXTP(64, 1, 4) WXTP(64, 2, 4)
WXTP(32, 0, 8) WXTP(32, 1, 8) WXTP(32, 2, 8) WXTP(64, 0, 8) WXTP(64, 1, 8) WXTP(64, 2, 8)
