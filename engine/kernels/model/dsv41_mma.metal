// DeepSeek V4.1 row tiles on the neural accelerators (p20-ds, 22 Nov 2026; IDEAS #7 for DeepSeek): y[z][r][n] =
// x[z][r] . W[z][n] for T <= TM rows through matmul2d, for the drafter's dense linears (step 1) and later the target's
// verify / decode rows (step 2). Built with -std=metal4.1 (metal_fp8_e4m3_format).
//
// ds_mm8: MXFP8 weights (E4M3 codes [N][K], E8M0 scale per 32-group [N][K/32]) x bf16 activations. The tensor op takes
//   half x fp8_e4m3 (bf16 x fp8 is not a supported pair), so each threadgroup stages its activation chunk as half in
//   threadgroup memory. A bf16 value converts to half exactly when it lies in half's normal range (and DeepSeek's
//   fq8-rounded activations, E4M3 x 2^k, always do unless a 32-block's amax is under ~0.007 or over 65504).
//   Per 32-group g: P = A_g W_g^T (16/8 x 32 x 32 op, float), acc = fma(P, 2^e[n, g], acc).
// ds_mm16: bf16 weights x bf16 activations straight from device memory (bf16 x bf16 -> float), K-op 64, no epilogue.
// Both: a threadgroup owns one 32-column tile; its KSG simdgroups split the K groups into KSG contiguous ranges, and
// the partial tiles are summed in threadgroup memory in simdgroup order (a fixed order: the bits depend only on the
// shape, KSG and TM, never on T). grid (N / 32, 1, Z), 32 * KSG threads.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

struct DsMmArgs { int N, K, T, ldx, ldy; long xz, wz, sz, yz; };
inline float dsm_e8m0(uchar b) { return b == 0 ? as_type<float>(0x00400000u) : as_type<float>(uint(b) << 23); }

// TL (tile-major, ds_mm8t): rows in tiles of TN; per tile and 32-group one contiguous block of TN x 32 code bytes,
// row c of tile t, group g at ((t * nG + g) * TN + c) * 32; scales likewise at (t * nG + g) * TN + c (ds_tile_mx8).
template <int TM, int KSG, int KC, int TN, bool TL, typename O>
kernel void ds_mm8(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const bfloat* X [[buffer(2)]],
                   device O* Y [[buffer(3)]], constant DsMmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int G = 32, AP = KC * G + 8;  // A pitch in halves (padded)
  // staged activations, reused for the partial tiles (a destination holds up to 16 floats a lane even at TM 8)
  constexpr int SB = KSG * TM * AP * 2, RB = (KSG - 1) * (TN / 2) * 32 * 4;
  threadgroup uchar smem[SB > RB ? SB : RB];
  typedef half Arow[TM][AP];
  threadgroup Arow* As = (threadgroup Arow*)smem;
  const int N = a.N, K = a.K, T = a.T, nG = K / G, z = tg.z, n0 = tg.x * TN;
  const int gps = (nG + KSG - 1) / KSG, gb = int(sg) * gps, ge = min(nG, gb + gps);
  device const bfloat* xb = X + z * a.xz;
  auto tW = tensor<device metal_fp8_e4m3_format, DT2, tensor_inline>((device uchar*)W + z * a.wz, DT2(K, N));
  device const uchar* wt = W + z * a.wz + (size_t)tg.x * nG * TN * 32;
  device const uchar* sb = S + z * a.sz + (TL ? (size_t)tg.x * nG * TN : 0);
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<1>> op;
  using AT = tensor<threadgroup half, DT2, tensor_inline>;
  using WT = metal::conditional_t<TL, tensor<device metal_fp8_e4m3_format, DT2, tensor_inline>, decltype(tW.slice(0, 0))>;
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[TN / 2];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    const int c = acc.get_multidimensional_index(i)[0];
    nn[i] = TL ? c : min(n0 + c, N - 1) * nG;
  }
  const int tid = int(sg) * 32 + int(lane);
  for (int c = 0; c < gps; c += KC) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // stage: for every simdgroup s, rows 0..TM-1, groups gb_s + c .. + KC - 1 (zero past T / past the range)
    constexpr int V8 = KC * G / 8;  // 8-value vectors a row
    for (int v = tid; v < KSG * TM * V8; v += KSG * 32) {
      const int s = v / (TM * V8), r = (v / V8) % TM, q = v % V8;
      const int g = s * gps + c + q / (G / 8), ge_s = min(nG, s * gps + gps);
      half4 h0 = half4(0), h1 = half4(0);
      if (r < T && g < ge_s) {
        const uint4 xv = *(device const uint4*)(xb + (size_t)r * a.ldx + g * G + (q % (G / 8)) * 8);
        h0 = half4(float4(as_type<float>(xv.x << 16), as_type<float>(xv.x & 0xFFFF0000u), as_type<float>(xv.y << 16), as_type<float>(xv.y & 0xFFFF0000u)));
        h1 = half4(float4(as_type<float>(xv.z << 16), as_type<float>(xv.z & 0xFFFF0000u), as_type<float>(xv.w << 16), as_type<float>(xv.w & 0xFFFF0000u)));
      }
      *(threadgroup half4*)(&As[s][r][q * 8]) = h0;
      *(threadgroup half4*)(&As[s][r][q * 8 + 4]) = h1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < KC; j++) {
      const int g = gb + c + j;
      if (g >= ge) break;
      AT mA(&As[sg][0][j * G], DT2(G, TM), array<int32_t, 2>{1, AP});
      if constexpr (TL) {
        WT mW((device uchar*)(wt + (size_t)g * TN * 32), DT2(G, TN));
        op.run(mA, mW, part);
        for (uint16_t i = 0; i < cap; ++i) acc[i] = fma(part[i], dsm_e8m0(sb[g * TN + nn[i]]), acc[i]);
      } else {
        auto mW = tW.slice(g * G, n0);
        op.run(mA, mW, part);
        for (uint16_t i = 0; i < cap; ++i) acc[i] = fma(part[i], dsm_e8m0(sb[nn[i] + g]), acc[i]);
      }
    }
  }
  // sum the KSG partial tiles in simdgroup order (threadgroup memory reused)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* red = (threadgroup float*)smem;
  if (sg > 0)
    for (uint16_t i = 0; i < cap; ++i) red[((int(sg) - 1) * cap + i) * 32 + lane] = acc[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  for (uint16_t i = 0; i < cap; ++i) {
    float s = acc[i];
    for (int k = 1; k < KSG; k++) s += red[((k - 1) * cap + i) * 32 + lane];
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= T) continue;
    Y[z * a.yz + (size_t)m * a.ldy + n] = O(s);
  }
}
#define DS_MM8(tm, ksg, kc, ot, on)                                                                                    \
  template [[host_name("ds_mm8_m" #tm "_s" #ksg "_k" #kc "_" on)]] kernel void ds_mm8<tm, ksg, kc, 32, false, ot>(      \
      device const uchar*, device const uchar*, device const bfloat*, device ot*, constant DsMmArgs&, uint3, uint, uint); \
  template [[host_name("ds_mm8t32_m" #tm "_s" #ksg "_k" #kc "_" on)]] kernel void ds_mm8<tm, ksg, kc, 32, true, ot>(    \
      device const uchar*, device const uchar*, device const bfloat*, device ot*, constant DsMmArgs&, uint3, uint, uint); \
  template [[host_name("ds_mm8t64_m" #tm "_s" #ksg "_k" #kc "_" on)]] kernel void ds_mm8<tm, ksg, kc, 64, true, ot>(    \
      device const uchar*, device const uchar*, device const bfloat*, device ot*, constant DsMmArgs&, uint3, uint, uint);
#define DS_MM8_K(tm, ksg, ot, on) DS_MM8(tm, ksg, 2, ot, on) DS_MM8(tm, ksg, 4, ot, on)
#define DS_MM8_S(tm, ot, on) DS_MM8_K(tm, 1, ot, on) DS_MM8_K(tm, 2, ot, on) DS_MM8_K(tm, 4, ot, on) DS_MM8(tm, 8, 2, ot, on)
DS_MM8_S(8, bfloat, "b") DS_MM8_S(8, float, "f") DS_MM8_S(16, bfloat, "b") DS_MM8_S(16, float, "f")

// TL (ds_mm16t): bf16 rows in tiles of 32; per tile and 64-group one contiguous 4 KB block, row c of tile t, group g
// at ((t * nG + g) * 32 + c) * 64 elements.
template <int TM, int KSG, bool TL, typename O>
kernel void ds_mm16(device const bfloat* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const bfloat* X [[buffer(2)]],
                    device O* Y [[buffer(3)]], constant DsMmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int TN = 32, G = 64;
  threadgroup float red[KSG > 1 ? KSG - 1 : 1][16 * 32];  // up to 16 floats a lane even at TM 8
  const int N = a.N, K = a.K, T = a.T, nG = K / G, z = tg.z, n0 = tg.x * TN;
  const int gps = (nG + KSG - 1) / KSG, gb = int(sg) * gps, ge = min(nG, gb + gps);
  auto tA = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)X + z * a.xz, DT2(K, T), array<int32_t, 2>{1, a.ldx});
  auto tW = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)W + z * a.wz, DT2(K, N));
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc, execution_simdgroups<1>> op;
  using AT = decltype(tA.slice(0, 0));
  using WT = metal::conditional_t<TL, tensor<device bfloat, DT2, tensor_inline>, decltype(tW.slice(0, 0))>;
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  for (uint16_t i = 0; i < cap; ++i) acc[i] = 0;
  device const bfloat* wt = W + z * a.wz + (size_t)tg.x * nG * TN * G;
  for (int g = gb; g < ge; g++) {
    auto mA = tA.slice(g * G, 0);
    if constexpr (TL) {
      WT mW((device bfloat*)(wt + (size_t)g * TN * G), DT2(G, TN));
      op.run(mA, mW, acc);
    } else {
      auto mW = tW.slice(g * G, n0);
      op.run(mA, mW, acc);
    }
  }
  if (KSG > 1) {
    if (sg > 0)
      for (uint16_t i = 0; i < cap; ++i) red[int(sg) - 1][i * 32 + lane] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
  }
  for (uint16_t i = 0; i < cap; ++i) {
    float s = acc[i];
    for (int k = 1; k < KSG; k++) s += red[k - 1][i * 32 + lane];
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= T) continue;
    Y[z * a.yz + (size_t)m * a.ldy + n] = O(s);
  }
}
#define DS_MM16(tm, ksg, ot, on)                                                                                       \
  template [[host_name("ds_mm16_m" #tm "_s" #ksg "_" on)]] kernel void ds_mm16<tm, ksg, false, ot>(                     \
      device const bfloat*, device const uchar*, device const bfloat*, device ot*, constant DsMmArgs&, uint3, uint, uint); \
  template [[host_name("ds_mm16t_m" #tm "_s" #ksg "_" on)]] kernel void ds_mm16<tm, ksg, true, ot>(                     \
      device const bfloat*, device const uchar*, device const bfloat*, device ot*, constant DsMmArgs&, uint3, uint, uint);
#define DS_MM16_S(tm, ot, on) DS_MM16(tm, 1, ot, on) DS_MM16(tm, 2, ot, on) DS_MM16(tm, 4, ot, on) DS_MM16(tm, 8, ot, on) DS_MM16(tm, 16, ot, on)
DS_MM16_S(8, bfloat, "b") DS_MM16_S(8, float, "f") DS_MM16_S(16, bfloat, "b") DS_MM16_S(16, float, "f")

// ds_mm8h: ds_mm8t (tile-major, TN 32) with the activations already in half in device memory (rows of ldx halves; e.g.
// from ds_fq8h), read by the tensor op directly: no staging, no barrier until the KSG reduction. Same op shape, group
// order and epilogue as ds_mm8t, so the same bits for the same activations.
template <int TM, int KSG, int NP, typename O>
kernel void ds_mm8h(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const half* X [[buffer(2)]],
                    device O* Y [[buffer(3)]], constant DsMmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int TN = 32, G = 32;
  threadgroup float red[KSG > 1 ? KSG - 1 : 1][16 * 32];
  const int K = a.K, T = a.T, nG = K / G, z = tg.z, n0 = tg.x * TN, N = a.N;
  const int gps = (nG + KSG - 1) / KSG, gb = int(sg) * gps, ge = min(nG, gb + gps);
  auto tA = tensor<device half, DT2, tensor_inline>((device half*)X + z * a.xz, DT2(K, T), array<int32_t, 2>{1, a.ldx});
  device const uchar* wt = W + z * a.wz + (size_t)tg.x * nG * TN * 32;
  device const uchar* sb = S + z * a.sz + (size_t)tg.x * nG * TN;
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<1>> op;
  using AT = decltype(tA.slice(0, 0));
  using WT = tensor<device metal_fp8_e4m3_format, DT2, tensor_inline>;
  auto p0 = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto p1 = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto p2 = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto p3 = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[16];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    nn[i] = acc.get_multidimensional_index(i)[0];
  }
  auto run1 = [&](int g, thread auto& part) {
    auto mA = tA.slice(g * G, 0);
    WT mW((device uchar*)(wt + (size_t)g * TN * 32), DT2(G, TN));
    op.run(mA, mW, part);
  };
  auto epi = [&](int g, thread auto& part) {
    for (uint16_t i = 0; i < cap; ++i) acc[i] = fma(part[i], dsm_e8m0(sb[g * TN + nn[i]]), acc[i]);
  };
  int g = gb;
  for (; g + NP <= ge; g += NP) {  // NP ops issued before their epilogues (same epilogue order: same bits for every NP)
    run1(g, p0);
    if (NP > 1) run1(g + 1, p1);
    if (NP > 2) run1(g + 2, p2);
    if (NP > 3) run1(g + 3, p3);
    epi(g, p0);
    if (NP > 1) epi(g + 1, p1);
    if (NP > 2) epi(g + 2, p2);
    if (NP > 3) epi(g + 3, p3);
  }
  for (; g < ge; g++) { run1(g, p0); epi(g, p0); }
  if (KSG > 1) {
    if (sg > 0)
      for (uint16_t i = 0; i < cap; ++i) red[int(sg) - 1][i * 32 + lane] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
  }
  for (uint16_t i = 0; i < cap; ++i) {
    float s = acc[i];
    for (int k = 1; k < KSG; k++) s += red[k - 1][i * 32 + lane];
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= T) continue;
    Y[z * a.yz + (size_t)m * a.ldy + n] = O(s);
  }
}
#define DS_MM8HP(tm, ksg, np, ot, on)                                                                                  \
  template [[host_name("ds_mm8h_m" #tm "_s" #ksg "_p" #np "_" on)]] kernel void ds_mm8h<tm, ksg, np, ot>(                \
      device const uchar*, device const uchar*, device const half*, device ot*, constant DsMmArgs&, uint3, uint, uint);
#define DS_MM8H(tm, ksg, ot, on) DS_MM8HP(tm, ksg, 1, ot, on) DS_MM8HP(tm, ksg, 2, ot, on) DS_MM8HP(tm, ksg, 4, ot, on)
#define DS_MM8H_S(tm, ot, on) DS_MM8H(tm, 1, ot, on) DS_MM8H(tm, 2, ot, on) DS_MM8H(tm, 4, ot, on) DS_MM8H(tm, 8, ot, on) DS_MM8H(tm, 16, ot, on)
DS_MM8H_S(8, bfloat, "b") DS_MM8H_S(8, float, "f") DS_MM8H_S(16, bfloat, "b") DS_MM8H_S(16, float, "f")
// bf16 -> half, n values (tests; the model's mx8 inputs come from ds_fq8h).
kernel void ds_bf2h(device const bfloat* x [[buffer(0)]], device half* y [[buffer(1)]], constant int& n [[buffer(2)]],
                    uint i [[thread_position_in_grid]]) {
  if ((int)i < n) y[i] = half(float(x[i]));
}

// ds_mm8w: ds_mm8h with each simdgroup copying its next KS weight blocks (KS KB) into its own threadgroup region with
// plain 16-byte loads (all issued before use), then running the ops from threadgroup memory. Same op shape, group
// order and epilogue as ds_mm8h: same bits.
template <int TM, int KSG, int KS, typename O>
kernel void ds_mm8w(device const uchar* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const half* X [[buffer(2)]],
                    device O* Y [[buffer(3)]], constant DsMmArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int TN = 32, G = 32, RB = (KSG - 1) * 16 * 32 * 4, WB = KSG * KS * 1024;
  threadgroup uchar smem[RB > WB ? RB : WB];
  const int K = a.K, T = a.T, nG = K / G, z = tg.z, n0 = tg.x * TN, N = a.N;
  const int gps = (nG + KSG - 1) / KSG, gb = int(sg) * gps, ge = min(nG, gb + gps);
  auto tA = tensor<device half, DT2, tensor_inline>((device half*)X + z * a.xz, DT2(K, T), array<int32_t, 2>{1, a.ldx});
  device const uchar* wt = W + z * a.wz + (size_t)tg.x * nG * TN * 32;
  device const uchar* sb = S + z * a.sz + (size_t)tg.x * nG * TN;
  threadgroup uchar* ws = smem + int(sg) * KS * 1024;
  constexpr auto desc = matmul2d_descriptor(TM, TN, G, false, true, false);
  matmul2d<desc, execution_simdgroups<1>> op;
  using AT = decltype(tA.slice(0, 0));
  using WT = tensor<threadgroup metal_fp8_e4m3_format, DT2, tensor_inline>;
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  int nn[16];
  for (uint16_t i = 0; i < cap; ++i) {
    acc[i] = 0;
    nn[i] = acc.get_multidimensional_index(i)[0];
  }
  for (int g0 = gb; g0 < ge; g0 += KS) {
    const int ng = min(KS, ge - g0);
    uint4 v[KS * 2];
    for (int j = 0; j < KS * 2; j++)
      v[j] = j / 2 < ng ? *(device const uint4*)(wt + (size_t)g0 * 1024 + (j * 32 + lane) * 16) : uint4(0);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < KS * 2; j++) *(threadgroup uint4*)(ws + (j * 32 + lane) * 16) = v[j];
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = 0; j < ng; j++) {
      const int g = g0 + j;
      auto mA = tA.slice(g * G, 0);
      WT mW((threadgroup uchar*)(ws + j * 1024), DT2(G, TN));
      op.run(mA, mW, part);
      for (uint16_t i = 0; i < cap; ++i) acc[i] = fma(part[i], dsm_e8m0(sb[g * TN + nn[i]]), acc[i]);
    }
  }
  threadgroup float* red = (threadgroup float*)smem;
  if (KSG > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg > 0)
      for (uint16_t i = 0; i < cap; ++i) red[((int(sg) - 1) * 16 + i) * 32 + lane] = acc[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg != 0) return;
  }
  for (uint16_t i = 0; i < cap; ++i) {
    float s = acc[i];
    for (int k = 1; k < KSG; k++) s += red[((k - 1) * 16 + i) * 32 + lane];
    auto ix = acc.get_multidimensional_index(i);
    const int n = n0 + ix[0], m = ix[1];
    if (!acc.is_valid_element(i) || n >= N || m >= T) continue;
    Y[z * a.yz + (size_t)m * a.ldy + n] = O(s);
  }
}
#define DS_MM8W(tm, ksg, ks, ot, on)                                                                                   \
  template [[host_name("ds_mm8w_m" #tm "_s" #ksg "_k" #ks "_" on)]] kernel void ds_mm8w<tm, ksg, ks, ot>(               \
      device const uchar*, device const uchar*, device const half*, device ot*, constant DsMmArgs&, uint3, uint, uint);
#define DS_MM8W_S(ks, ot, on) DS_MM8W(8, 2, ks, ot, on) DS_MM8W(8, 4, ks, ot, on) DS_MM8W(8, 8, ks, ot, on)
DS_MM8W_S(2, bfloat, "b") DS_MM8W_S(2, float, "f") DS_MM8W_S(4, bfloat, "b") DS_MM8W_S(4, float, "f")
DS_MM8W(8, 16, 2, bfloat, "b") DS_MM8W(8, 16, 2, float, "f")
