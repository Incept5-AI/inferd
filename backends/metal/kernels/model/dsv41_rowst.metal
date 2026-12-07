// ds_rowst (DS_ROWS_T, opt-in): DeepSeek V4.1's multi-row dense row kernels (2..8 verify rows) on simdgroup_float8x8
// tiles, with the bits of the one-row kernels (ds_rows / ds_rows1 / ds_rowsc in dsv41_dec.metal).
//
// Why the bits are the same: a simdgroup_multiply_accumulate D = A B + C on float 8x8 tiles computes every
// D[i][j] as the fma chain C[i][j] -> fma(A[i][0], B[0][j], .) -> ... -> fma(A[i][7], B[7][j], .), k ascending (M5:
// 12.6 M outputs over three value distributions, 0 differ from the explicit chain; descending, products-first and
// pairwise orders differ in 11-64% of outputs; results/ds-decode-2026-11-21 rr2). ds_rows' per-(row, column) arithmetic
// is exactly such chains:
//   WT 0 (MXFP8): per 32-group g, gs = fma chain over elements 0..31 from 0, then acc = fma(gs, sc_g, acc);
//   WT 1 (bf16) / WT 2 (MXFP8 codes of a bf16 tensor, w = e4m3 * scale): one fma chain over the elements of the
//   lane's 16-element chunks, carried in acc;
// over the groups / chunks li, li + LPC, li + 2 LPC, ... (li = the lane's index in its LPC-lane group), then an xor
// butterfly over the LPC partials. Here one tile is 8 columns x 8 rows: A = the 8 columns' weights (decoded to float
// exactly as ds_rows decodes them), B = the rows' activations (bf16 -> float), the k index = 8 consecutive elements in
// order; a simdgroup owns the partials of LPC / 8 lane indices li, runs their groups in ascending order, and the LPC
// partials meet in threadgroup memory in ds_rows' butterfly order (step o: p[l] = p[l] + p[l + o], o = LPC/2 .. 1).
// Rows past T are zero in B and never stored. Weights are read once for all rows; each weight is decoded once for 8
// rows and each activation converted once for 8 columns (ds_rowsc: per row and per 2 columns).
//
// LPC 32 or 8 only (the host keeps ds_rowsc for LPC 4). grid (N / 8, ceil(T / 8), Z), 256 threads (8 simdgroups).
// Built "$EXACT" (-fno-fast-math -ffp-contract=off) like dsv41_dec.metal.
#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

struct DsRowstArgs { int N, K, T, ldx, ldy; long xz, wz, sz, yz; };  // = DsRowsArgs (dsv41_dec.metal)
inline float dt_bf(ushort u) { return as_type<float>(uint(u) << 16); }
inline float dt_e8m0(uchar b) { return b == 0 ? as_type<float>(0x00400000u) : as_type<float>(uint(b) << 23); }
inline float dt_e4m3h(uint b) { return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7)))); }

// Two E4M3 bytes (low byte = the lower element) -> their values / 256 as float, exactly as dt_e4m3h each.
inline float2 dt_e4m3h2(uint u) {
  const uint v = (u | (u << 8)) & 0x00FF00FFu;  // byte 0 -> bits 0..7, byte 1 -> bits 16..23
  return float2(as_type<half2>(((v & 0x00800080u) << 8) | ((v & 0x007F007Fu) << 7)));
}
template <int WT, int LPC, typename O>
kernel void ds_rowst(device const uint* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const ushort* X [[buffer(2)]],
                     device O* Y [[buffer(3)]], constant DsRowstArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                     uint tid [[thread_index_in_threadgroup]]) {
  constexpr int PPS = LPC / 8;  // partials a simdgroup: li = sg + 8 p
  threadgroup float red[LPC * 64];
  const int n0 = tg.x * 8, r0 = tg.y * 8, z = tg.z;
  const int nr = min(8, a.T - r0);
  // simdgroup_float8x8 element ownership (as MLX steel's MMA fragments): (row fm, cols fn and fn + 1)
  const int qid = lane / 4, fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  // B columns past T read row r0 (any finite or not: column r of D depends only on column r of B, and is never stored)
  device const ushort* x0 = X + z * a.xz + (size_t)(r0 + (fn < nr ? fn : 0)) * a.ldx;
  device const ushort* x1 = X + z * a.xz + (size_t)(r0 + (fn + 1 < nr ? fn + 1 : 0)) * a.ldx;
  simdgroup_float8x8 acc[PPS];
  for (int p = 0; p < PPS; p++) acc[p] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  if (WT == 0) {
    const int nG = a.K / 32, nt = nG / LPC;
    device const uchar* wn = (device const uchar*)(W + z * a.wz) + (size_t)(n0 + fm) * a.K + fn;
    device const uchar* sn = S + z * a.sz + (size_t)(n0 + fm) * nG;
    for (int t = 0; t < nt; t++)
      for (int p = 0; p < PPS; p++) {
        const int g = (int)sg + 8 * p + t * LPC;
        simdgroup_float8x8 gs = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
        for (int j = 0; j < 4; j++) {
          const float2 w = dt_e4m3h2(*(device const ushort*)(wn + g * 32 + 8 * j));
          const int e = g * 32 + 8 * j + fm;
          simdgroup_float8x8 A, B;
          A.thread_elements()[0] = w.x;
          A.thread_elements()[1] = w.y;
          B.thread_elements()[0] = dt_bf(x0[e]);
          B.thread_elements()[1] = dt_bf(x1[e]);
          simdgroup_multiply_accumulate(gs, A, B, gs);
        }
        const float sc = dt_e8m0(sn[g]) * 256.f;
        acc[p].thread_elements()[0] = fma(gs.thread_elements()[0], sc, acc[p].thread_elements()[0]);
        acc[p].thread_elements()[1] = fma(gs.thread_elements()[1], sc, acc[p].thread_elements()[1]);
      }
  } else {
    const int nC = a.K / 16, nt = nC / LPC;
    for (int t = 0; t < nt; t++)
      for (int p = 0; p < PPS; p++) {
        const int g = (int)sg + 8 * p + t * LPC;
        float2 w[2];  // [j]: chunk elements 8 j + fn, 8 j + fn + 1
        if (WT == 1) {
          device const uint* wr = (device const uint*)((device const ushort*)W + z * a.wz + (size_t)(n0 + fm) * a.K + g * 16 + fn);
          for (int j = 0; j < 2; j++) { const uint u = wr[4 * j]; w[j] = float2(dt_bf(ushort(u & 0xFFFFu)), dt_bf(ushort(u >> 16))); }
        } else {
          device const uchar* wr = (device const uchar*)W + z * a.wz + (size_t)(n0 + fm) * a.K + g * 16 + fn;
          const float sc = dt_e8m0(S[z * a.sz + (size_t)(n0 + fm) * (a.K / 32) + (g >> 1)]) * 256.f;
          for (int j = 0; j < 2; j++) {
            const float2 d = dt_e4m3h2(*(device const ushort*)(wr + 8 * j));
            w[j] = float2(d.x * sc, d.y * sc);
          }
        }
        for (int j = 0; j < 2; j++) {
          const int e = g * 16 + 8 * j + fm;
          simdgroup_float8x8 A, B;
          A.thread_elements()[0] = w[j].x;
          A.thread_elements()[1] = w[j].y;
          B.thread_elements()[0] = dt_bf(x0[e]);
          B.thread_elements()[1] = dt_bf(x1[e]);
          simdgroup_multiply_accumulate(acc[p], A, B, acc[p]);
        }
      }
  }
  for (int p = 0; p < PPS; p++) simdgroup_store(acc[p], red + ((int)sg + 8 * p) * 64, 8);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // ds_rows' xor butterfly as lane 0 sees it (step o: p[l] = p[l] + p[l + o] for l < o), four threads an output: thread
  // s = tid % 4 runs the steps o >= 4 on the partials l = s (mod 4) (they never mix with other residues), then two
  // shuffles finish o = 2 and o = 1 with the same operands.
  {
    const int c = tid / 4, s4 = tid % 4;  // c = n * 8 + r
    constexpr int M = LPC / 4;
    float q[M];
    for (int i = 0; i < M; i++) q[i] = red[(s4 + 4 * i) * 64 + c];  // q[i] = p[s4 + 4 i]
    for (int o = M / 2; o > 0; o >>= 1)
      for (int i = 0; i < o; i++) q[i] = q[i] + q[i + o];  // p[l] + p[l + 4 o]
    float v = q[0];                                        // p[s4] after the steps o >= 4
    v = v + simd_shuffle_xor(v, 2);                        // o = 2: p[l] + p[l + 2] for l < 2
    v = v + simd_shuffle_xor(v, 1);                        // o = 1
    const int n = c / 8, r = c % 8;
    if (s4 == 0 && r < nr && n0 + n < a.N) Y[z * a.yz + (size_t)(r0 + r) * a.ldy + n0 + n] = O(v);
  }
}
#define DS_ROWST(wt, wn, lpc, ot, on)                                                                                    \
  template [[host_name("ds_rowst_" wn "_l" #lpc "_" on)]] kernel void ds_rowst<wt, lpc, ot>(                             \
      device const uint*, device const uchar*, device const ushort*, device ot*, constant DsRowstArgs&, uint3, uint, uint, uint);
#define DS_ROWST_L(wt, wn, ot, on) DS_ROWST(wt, wn, 32, ot, on) DS_ROWST(wt, wn, 8, ot, on)
DS_ROWST_L(0, "mx8", bfloat, "b")
DS_ROWST_L(0, "mx8", float, "f")
DS_ROWST_L(1, "bf16", bfloat, "b")
DS_ROWST_L(1, "bf16", float, "f")
DS_ROWST_L(2, "m8b", bfloat, "b")

// DS_ROWS_TCHK=1 (diagnostic): slot[i] = the number of elements of y that differ, byte for byte, from the reference
// rows ref (T rows x N, row strides ldy, z stride yz, element size es). One threadgroup of 256 threads, no atomics.
struct DsRowstCmp { int N, T, ldy, Z, es, slot; long yz; };
kernel void ds_rowst_cmp(device const uchar* y [[buffer(0)]], device const uchar* ref [[buffer(1)]], device int* slots [[buffer(2)]],
                         constant DsRowstCmp& c [[buffer(3)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup int part[256];
  int bad = 0;
  const long tot = (long)c.Z * c.T * c.N;
  for (long i = tid; i < tot; i += 256) {
    const int n = int(i % c.N), r = int((i / c.N) % c.T), zz = int(i / ((long)c.N * c.T));
    const long o = (zz * c.yz + (long)r * c.ldy + n) * c.es;
    for (int b = 0; b < c.es; b++) bad += y[o + b] != ref[o + b] ? 1 : 0;
  }
  part[tid] = bad;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int s = 0;
    for (int i = 0; i < 256; i++) s += part[i];
    slots[c.slot] = s;
  }
}
