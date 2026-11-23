// Decode qmv with compile-time K (refactor P22 per-shape qmv): y[m][n] = bf16(sum_k W[n][k] x[m][k]) for up to MAXB
// input rows, each weight row read once for all rows. 8 bytes a lane a step (kernels/common/qdot.h), RPS output rows a
// simdgroup, NSG simdgroups a threadgroup. Used for GLM-5.3-Flash's stacked KDA in_proj (q|k|v|f_a|g_a|b, 4096 ->
// 24,896: stacking rows leaves each row's sum unchanged) and o_proj (8192 -> 4096).
// Exact class, batch invariant (a row's sum never depends on the other rows). Build with -fno-fast-math
// -ffp-contract=off.
#include "../common/qdot.h"

struct QmvfArgs { int R, N; };
// grid: ceil(N / (RPS * NSG)) threadgroups, NSG * RG * 32 threads. N % RPS == 0. RG row groups: simdgroup sg takes
// columns of group sg / RG and input rows [(sg % RG) * MPS, + MPS); the RG simdgroups of a column group read the same
// weight rows (DRAM once, the others from cache), which spreads the per-row work at B > 2 over more simdgroups. A row's
// arithmetic does not depend on RG, MPS, RPS or NSG.
template <int BITS, int K, int RPS, int NSG, int MPS, int RG, bool FLIP, int PF = 0>  // PF: dot1's read-ahead (qdot.h)
kernel void qmvf(device const bfloat* x [[buffer(0)]], device const uchar* W [[buffer(1)]],
                 device const bfloat* S [[buffer(2)]], device const bfloat* Z [[buffer(3)]], device bfloat* y [[buffer(4)]],
                 constant QmvfArgs& a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int cg = (int)sg / RG, rg = (int)sg % RG;
  const int n0 = ((int)tg * NSG + cg) * RPS;
  if (n0 >= a.N) return;
  constexpr int RBY = K * BITS / 8, KG = K / 64;
  int rows[MPS];
#pragma unroll
  for (int m = 0; m < MPS; m++) rows[m] = rg * MPS + m < a.R ? rg * MPS + m : -1;
  if (rows[0] < 0) return;
  float acc[RPS * MPS];
  dot1<BITS, FLIP, K, RPS, MPS, PF>(x, rows, W + (size_t)n0 * RBY, S + (size_t)n0 * KG, Z + (size_t)n0 * KG, lane, acc);
#pragma unroll
  for (int j = 0; j < RPS; j++)
#pragma unroll
    for (int m = 0; m < MPS; m++) {
      if (rows[m] < 0) continue;
      const float v = simd_sum(acc[j * MPS + m]);
      if (lane == 0) y[(size_t)rows[m] * a.N + n0 + j] = bfloat(v);
    }
}

// qmvf<bits>_k<K>_r<RPS>_n<NSG>_b<MPS>[_g<RG>]: _b = rows per simdgroup (B <= MPS * RG). _b1_g16 / _b2_g8 / _b2_g16:
// 16 and 32 rows (refactor P20, G5_FASTR).
#define QF(BITS, K, RP, NS, B, RG, sfx)                                                                                \
  template [[host_name("qmvf" #BITS "_k" #K "_r" #RP "_n" #NS "_b" #B sfx)]] kernel void qmvf<BITS, K, RP, NS, B, RG, false>( \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,          \
      constant QmvfArgs&, uint, uint, uint);
#define QF_B(BITS, K, RP, NS)                                                                                           \
  QF(BITS, K, RP, NS, 1, 1, "") QF(BITS, K, RP, NS, 2, 1, "") QF(BITS, K, RP, NS, 4, 1, "") QF(BITS, K, RP, NS, 8, 1, "") \
  QF(BITS, K, RP, NS, 1, 2, "_g2") QF(BITS, K, RP, NS, 1, 4, "_g4") QF(BITS, K, RP, NS, 1, 8, "_g8")                    \
  QF(BITS, K, RP, NS, 2, 2, "_g2") QF(BITS, K, RP, NS, 2, 4, "_g4") QF(BITS, K, RP, NS, 4, 2, "_g2")                    \
  QF(BITS, K, RP, NS, 1, 16, "_g16") QF(BITS, K, RP, NS, 2, 8, "_g8") QF(BITS, K, RP, NS, 2, 16, "_g16")
#define QF_K(BITS, K) QF_B(BITS, K, 1, 2) QF_B(BITS, K, 2, 1) QF_B(BITS, K, 2, 2) QF_B(BITS, K, 4, 1) QF_B(BITS, K, 4, 2)
QF_K(4, 4096) QF_K(8, 4096) QF_K(4, 8192) QF_K(8, 8192)
// Read-shape sweep (23 Nov, G5_SHAPE; the 512 GB Studio's cold weight reads): more rows a simdgroup / simdgroups a
// threadgroup at one input row, and the r2_n2 one-row instances with dot1's read-ahead (_f<PF>). Same bits.
#define QF_1(BITS, K, RP, NS) QF(BITS, K, RP, NS, 1, 1, "")
QF_1(4, 4096, 8, 1) QF_1(4, 4096, 8, 2) QF_1(4, 4096, 4, 4) QF_1(4, 4096, 2, 4) QF_1(4, 4096, 1, 4)
QF_1(4, 8192, 8, 1) QF_1(4, 8192, 8, 2) QF_1(4, 8192, 4, 4) QF_1(4, 8192, 2, 4) QF_1(4, 8192, 1, 4)
#define QFP(BITS, K, PFN)                                                                                               \
  template [[host_name("qmvf" #BITS "_k" #K "_r2_n2_b1_f" #PFN)]] kernel void qmvf<BITS, K, 2, 2, 1, 1, false, PFN>(    \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,          \
      constant QmvfArgs&, uint, uint, uint);
#define QFP_K(BITS, K) QFP(BITS, K, 1) QFP(BITS, K, 3) QFP(BITS, K, 7)
QFP_K(4, 4096) QFP_K(4, 8192) QFP_K(4, 1536) QFP_K(4, 12288) QFP_K(4, 16384)
// GLM-5.3-Flash decode linears through Glm5Flash::mm (refactor P19g): q_b / indexer q (K 1536), dense down (12288), MLA
// o_proj (16384); r2_n2 shapes only
QF_B(4, 1536, 2, 2) QF_B(8, 1536, 2, 2) QF_B(4, 12288, 2, 2) QF_B(8, 12288, 2, 2) QF_B(4, 16384, 2, 2) QF_B(8, 16384, 2, 2)

// qmvf_seg: qmvf over stacked sibling projections whose outputs go to separate buffers (refactor P19h; TF's x_proj
// stacking). Output column n < a.n1 -> y0[m][n], < a.n2 -> y1[m][n - n1], < a.n3 -> y2[..], else y3[..] (each [R][width]
// contiguous). Every boundary is a multiple of RPS, so a simdgroup's columns never straddle two outputs. The arithmetic
// is qmvf's: bytes equal the separate qmvf calls on the unstacked rows.
struct QmvfSegArgs { int R, N, n1, n2, n3, pad; };
template <int BITS, int K, int RPS, int NSG, int MPS, int RG>
kernel void qmvf_seg(device const bfloat* x [[buffer(0)]], device const uchar* W [[buffer(1)]],
                     device const bfloat* S [[buffer(2)]], device const bfloat* Z [[buffer(3)]], device bfloat* y0 [[buffer(4)]],
                     constant QmvfSegArgs& a [[buffer(5)]], device bfloat* y1 [[buffer(6)]], device bfloat* y2 [[buffer(7)]],
                     device bfloat* y3 [[buffer(8)]], uint tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int cg = (int)sg / RG, rg = (int)sg % RG;
  const int n0 = ((int)tg * NSG + cg) * RPS;
  if (n0 >= a.N) return;
  constexpr int RBY = K * BITS / 8, KG = K / 64;
  int rows[MPS];
#pragma unroll
  for (int m = 0; m < MPS; m++) rows[m] = rg * MPS + m < a.R ? rg * MPS + m : -1;
  if (rows[0] < 0) return;
  float acc[RPS * MPS];
  dot1<BITS, false, K, RPS, MPS>(x, rows, W + (size_t)n0 * RBY, S + (size_t)n0 * KG, Z + (size_t)n0 * KG, lane, acc);
  device bfloat* yo = n0 < a.n1 ? y0 : n0 < a.n2 ? y1 : n0 < a.n3 ? y2 : y3;
  const int c0 = n0 < a.n1 ? 0 : n0 < a.n2 ? a.n1 : n0 < a.n3 ? a.n2 : a.n3;
  const int wd = (n0 < a.n1 ? a.n1 : n0 < a.n2 ? a.n2 : n0 < a.n3 ? a.n3 : a.N) - c0;
#pragma unroll
  for (int j = 0; j < RPS; j++)
#pragma unroll
    for (int m = 0; m < MPS; m++) {
      if (rows[m] < 0) continue;
      const float v = simd_sum(acc[j * MPS + m]);
      if (lane == 0) yo[(size_t)rows[m] * wd + n0 - c0 + j] = bfloat(v);
    }
}
#define QS(BITS, K, B, RG, sfx)                                                                                         \
  template [[host_name("qmvf_seg" #BITS "_k" #K "_b" #B sfx)]] kernel void qmvf_seg<BITS, K, 2, 2, B, RG>(               \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,            \
      constant QmvfSegArgs&, device bfloat*, device bfloat*, device bfloat*, uint, uint, uint);
#define QS_K(BITS, K) QS(BITS, K, 1, 1, "") QS(BITS, K, 2, 1, "") QS(BITS, K, 2, 2, "_g2") QS(BITS, K, 2, 4, "_g4") \
  QS(BITS, K, 1, 2, "_g2") QS(BITS, K, 1, 4, "_g4") QS(BITS, K, 1, 8, "_g8")                                          \
  QS(BITS, K, 1, 16, "_g16") QS(BITS, K, 2, 8, "_g8") QS(BITS, K, 2, 16, "_g16")  // refactor P20: 16 / 32 rows
QS_K(4, 4096) QS_K(8, 4096) QS_K(4, 1536) QS_K(8, 1536)
