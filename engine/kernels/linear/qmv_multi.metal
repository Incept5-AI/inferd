// qmvm: decode qmv over up to three sibling matrices that read the same input rows (refactor P22 sibling stacking
// without a weight copy): matrix j has Nj output rows, its own weights / scales / biases / output. One launch; the
// threadgroups cover N0 + N1 + N2 rows in order. Every output row is kernels/common/qdot.h's dot1 (8 bytes a lane a step,
// fixed-order fp32), so a row's bits equal qmvf's for the same K and do not depend on the other rows, the batch or
// the grid: exact class, batch invariant. Build with -fno-fast-math -ffp-contract=off.
#include "../common/qdot.h"

struct QmvmArgs { int R, N0, N1, N2; };
// grid: ceil(N0 / P) + ceil(N1 / P) + ceil(N2 / P) threadgroups (P = RPS * NSG), NSG * 32 threads; Nj % RPS == 0.
// TO: the output type (bfloat; float for the "qmvmf" instances: fp32 outputs, e.g. Hy4's indexer with HY_IDX_F32).
template <int BITS, int K, int RPS, int NSG, int MPS, typename TO = bfloat>
kernel void qmvm(device const bfloat* x [[buffer(0)]],
                 device const uchar* W0 [[buffer(1)]], device const bfloat* S0 [[buffer(2)]], device const bfloat* Z0 [[buffer(3)]], device TO* y0 [[buffer(4)]],
                 device const uchar* W1 [[buffer(5)]], device const bfloat* S1 [[buffer(6)]], device const bfloat* Z1 [[buffer(7)]], device TO* y1 [[buffer(8)]],
                 device const uchar* W2 [[buffer(9)]], device const bfloat* S2 [[buffer(10)]], device const bfloat* Z2 [[buffer(11)]], device TO* y2 [[buffer(12)]],
                 constant QmvmArgs& a [[buffer(13)]], uint2 tg2 [[threadgroup_position_in_grid]],
                 uint2 ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                 uint lane [[thread_index_in_simdgroup]]) {
  constexpr int P = RPS * NSG, RBY = K * BITS / 8, KG = K / 64;
  const int t0 = (a.N0 + P - 1) / P, t1 = (a.N1 + P - 1) / P;
  int t = (int)tg2.x, N;
  device const uchar* W; device const bfloat* S; device const bfloat* Z; device TO* y;
  if (t < t0) { W = W0; S = S0; Z = Z0; y = y0; N = a.N0; }
  else if (t < t0 + t1) { t -= t0; W = W1; S = S1; Z = Z1; y = y1; N = a.N1; }
  else { t -= t0 + t1; W = W2; S = S2; Z = Z2; y = y2; N = a.N2; }
  const int n0 = (t * NSG + (int)sg) * RPS;
  if (n0 >= N) return;
  // grid y > 1: threadgroup row y takes row groups y, y + ny, ... (each row's arithmetic is the same either way)
  for (int m0 = (int)tg2.y * MPS; m0 < a.R; m0 += MPS * (int)ntg.y) {
    int rows[MPS];
#pragma unroll
    for (int m = 0; m < MPS; m++) rows[m] = m0 + m < a.R ? m0 + m : -1;
    float acc[RPS * MPS];
    dot1<BITS, false, K, RPS, MPS>(x, rows, W + (size_t)n0 * RBY, S + (size_t)n0 * KG, Z + (size_t)n0 * KG, lane, acc);
#pragma unroll
    for (int j = 0; j < RPS; j++)
#pragma unroll
      for (int m = 0; m < MPS; m++) {
        if (rows[m] < 0) continue;
        const float v = simd_sum(acc[j * MPS + m]);
        if (lane == 0) y[(size_t)rows[m] * N + n0 + j] = TO(v);
      }
  }
}
// qmvm<bits>_k<K>_r<RPS>_n<NSG>_b<MPS>
#define QM(BITS, K, RP, NS, B)                                                                                           \
  template [[host_name("qmvm" #BITS "_k" #K "_r" #RP "_n" #NS "_b" #B)]] kernel void qmvm<BITS, K, RP, NS, B>(           \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,           \
      device const uchar*, device const bfloat*, device const bfloat*, device bfloat*, device const uchar*,            \
      device const bfloat*, device const bfloat*, device bfloat*, constant QmvmArgs&, uint2, uint2, uint, uint);
#define QM_K(BITS, K) QM(BITS, K, 2, 2, 1) QM(BITS, K, 2, 2, 4) QM(BITS, K, 4, 2, 1) QM(BITS, K, 4, 2, 4) \
  QM(BITS, K, 2, 4, 1) QM(BITS, K, 2, 4, 4) QM(BITS, K, 1, 4, 1) QM(BITS, K, 1, 4, 4) QM(BITS, K, 2, 4, 8) QM(BITS, K, 2, 4, 2) QM(BITS, K, 2, 4, 16) \
  QM(BITS, K, 4, 4, 1) QM(BITS, K, 4, 4, 4) QM(BITS, K, 4, 2, 2) QM(BITS, K, 4, 4, 2) QM(BITS, K, 8, 2, 1) QM(BITS, K, 8, 2, 4) QM(BITS, K, 8, 2, 2)
// Hy4-flash's decode K: hidden 3072, q_lora 1024, kv_lora 512 (not used: kv_b is absorbed), latent / shared 1536,
// o_proj 8192 (sparse) / 16384 (SWA), dense MLP 13824; 8-bit for checkpoints that keep some linears at 8 bits.
QM_K(4, 3072) QM_K(4, 1024) QM_K(4, 1536) QM_K(4, 8192) QM_K(4, 16384) QM_K(4, 13824)
QM_K(8, 3072) QM_K(8, 1024) QM_K(8, 1536) QM_K(8, 8192) QM_K(8, 16384) QM_K(8, 13824)
// fp32-output instances: qmvmf<bits>_k<K>_r<RPS>_n<NSG>_b<MPS>
#define QMF(BITS, K, RP, NS, B)                                                                                          \
  template [[host_name("qmvmf" #BITS "_k" #K "_r" #RP "_n" #NS "_b" #B)]] kernel void qmvm<BITS, K, RP, NS, B, float>(   \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device float*,            \
      device const uchar*, device const bfloat*, device const bfloat*, device float*, device const uchar*,             \
      device const bfloat*, device const bfloat*, device float*, constant QmvmArgs&, uint2, uint2, uint, uint);
QMF(4, 3072, 2, 4, 1) QMF(4, 3072, 2, 4, 4) QMF(4, 1024, 2, 4, 1) QMF(4, 1024, 2, 4, 4)
QMF(8, 3072, 2, 4, 1) QMF(8, 3072, 2, 4, 4) QMF(8, 1024, 2, 4, 1) QMF(8, 1024, 2, 4, 4)
