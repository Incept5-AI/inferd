// Decode qmv with compile-time K (refactor P22 per-shape qmv): y[m][n] = bf16(sum_k W[n][k] x[m][k]) for up to MAXB
// input rows, each weight row read once for all rows. 8 bytes a lane a step (kernels/common/qdot.h), RPS output rows a
// simdgroup, NSG simdgroups a threadgroup. Used for GLM-5.3-Flash's stacked KDA in_proj (q|k|v|f_a|g_a|b, 4096 ->
// 24,896: stacking rows leaves each row's sum unchanged) and o_proj (8192 -> 4096).
// Exact class, batch invariant (a row's sum never depends on the other rows). Build with -fno-fast-math
// -ffp-contract=off.
#include "../common/qdot.h"

struct QmvfArgs { int R, N; };
// grid: ceil(N / (RPS * NSG)) threadgroups, NSG * 32 threads. N % RPS == 0.
template <int BITS, int K, int RPS, int NSG, int MAXB, bool FLIP>
kernel void qmvf(device const bfloat* x [[buffer(0)]], device const uchar* W [[buffer(1)]],
                 device const bfloat* S [[buffer(2)]], device const bfloat* Z [[buffer(3)]], device bfloat* y [[buffer(4)]],
                 constant QmvfArgs& a [[buffer(5)]], uint tg [[threadgroup_position_in_grid]],
                 uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int n0 = ((int)tg * NSG + (int)sg) * RPS;
  if (n0 >= a.N) return;
  constexpr int RBY = K * BITS / 8, KG = K / 64;
  int rows[MAXB];
#pragma unroll
  for (int m = 0; m < MAXB; m++) rows[m] = m < a.R ? m : -1;
  float acc[RPS * MAXB];
  dot1<BITS, FLIP, K, RPS, MAXB>(x, rows, W + (size_t)n0 * RBY, S + (size_t)n0 * KG, Z + (size_t)n0 * KG, lane, acc);
#pragma unroll
  for (int j = 0; j < RPS; j++)
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      if (rows[m] < 0) continue;
      const float v = simd_sum(acc[j * MAXB + m]);
      if (lane == 0) y[(size_t)m * a.N + n0 + j] = bfloat(v);
    }
}

#define QF(BITS, K, RP, NS, B)                                                                                       \
  template [[host_name("qmvf" #BITS "_k" #K "_r" #RP "_n" #NS "_b" #B)]] kernel void qmvf<BITS, K, RP, NS, B, false>( \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,          \
      constant QmvfArgs&, uint, uint, uint);
#define QF_B(BITS, K, RP, NS) QF(BITS, K, RP, NS, 1) QF(BITS, K, RP, NS, 2) QF(BITS, K, RP, NS, 4) QF(BITS, K, RP, NS, 8)
#define QF_K(BITS, K) QF_B(BITS, K, 1, 2) QF_B(BITS, K, 2, 1) QF_B(BITS, K, 2, 2) QF_B(BITS, K, 4, 1) QF_B(BITS, K, 4, 2)
QF_K(4, 4096) QF_K(8, 4096) QF_K(4, 8192) QF_K(8, 8192)
