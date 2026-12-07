// LatentMqa decode, NAX path: the same split-K structure as lmqa_split (latent_mqa_decode.metal) on the GPU's tensor
// units (matmul2d, Apple10 / M5 and later). For B >= 8, where the fp32 simdgroup path is compute bound. Never built
// into a pipeline on a GPU without neural accelerators (src/ops/lmqa_decode.h routes those to the fp32 path).
//
// One threadgroup per (chunk of C keys, group of HG heads, row); NSG = max(4, HG / 8) simdgroups. Per block of 16 keys staged
// in threadgroup memory (each key row read once per head group):
//   S [HG x 16]  = sum_i Q_i . K^T     matmul2d, bf16 operands, fp32 accumulate. bf16 queries: one part (Q itself).
//                                      f32 queries: QS = 3 bf16 parts hi + mid + lo from lmqa_qsplit, which represent
//                                      the f32 value exactly; every bf16 x bf16 product is exact in fp32
//   online softmax per head (fp32, precise exp); the row sum of P is a fixed-order sum over the 16 keys
//   O [HG x DV] = diag(alpha) O + P_hi . V + P_lo . V   matmul2d, P split into two bf16 halves (hi = bf16(p),
//                                      lo = bf16(p - hi): ~16 mantissa bits of P, PPrec HiLo), fp32 accumulate
// and writes the same unnormalised partials (o[DV], m, l) as lmqa_split, merged by the same lmqa_combine.
//
// Exact class (refactor/02-ops-kernels.md §1.8): nothing the reference keeps wider is rounded except P's last ~8 bits
// (HiLo, classed exact as g5s_mla_mma). No atomics; every reduction has a fixed order; a threadgroup's arithmetic does
// not depend on the batch or the grid, so the output is run-to-run and batch invariant for a fixed C (and, as
// measured, for any HG). Its bits differ from the fp32 path's (different accumulation order inside the tensor op).
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "lmqa_common.h"
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

// f32 queries [R][H][DK] (strides q_rs, q_hs) -> QS bf16 parts [QS][R][H][DK]. q = hi + mid + lo exactly for QS = 3
// (24 significand bits = 3 x 8; each residual is exact in fp32). grid threads (DK, H, R).
template <int QS>
kernel void lmqa_qsplit(device const float* q [[buffer(0)]], device bfloat* out [[buffer(1)]],
                        constant LmqaArgs& a [[buffer(2)]], uint3 i [[thread_position_in_grid]],
                        uint3 n [[threads_per_grid]]) {
  const int DK = int(n.x), h = int(i.y), r = int(i.z);
  float v = q[(size_t)r * a.q_rs + (size_t)h * a.q_hs + i.x];
  const size_t part = (size_t)a.R * a.H * DK, o = ((size_t)r * a.H + h) * DK + i.x;
  for (int k = 0; k < QS; k++) {
    const bfloat b = bfloat(v);
    out[k * part + o] = b;
    v = v - float(b);
  }
}
template [[host_name("lmqa_qsplit2")]] kernel void lmqa_qsplit<2>(device const float*, device bfloat*, constant LmqaArgs&, uint3, uint3);
template [[host_name("lmqa_qsplit3")]] kernel void lmqa_qsplit<3>(device const float*, device bfloat*, constant LmqaArgs&, uint3, uint3);

// Threadgroup = NSG = HG / 4 simdgroups. S: simdgroup sg computes the 16 x 16 tile of head tile sg / 4 over the
// 64-dim pieces j = sg % 4, j + 4 (and 8 when DK = 576) in that order (one-simdgroup matmul2d, its query pieces held
// in registers as left-input cooperative tensors, loaded once); the four partials are summed in a fixed order
// ((q0 + q1) + (q2 + q3)), so S does not depend on HG. (Quarters of 144 dims computed wrong scores, 21 Nov.) Softmax: 8 lanes per head, 2 keys a lane, row sums by a fixed xor butterfly over the 8 lanes (the same bits
// at any HG). P . V: one matmul2d over all NSG simdgroups, 64 fp32 O accumulators a lane.
// (HG 16 with a 4-simdgroup S matmul and device queries: 135 us at GLM-5.3 B = 8; HG 16 on 2 simdgroups computed
// wrong results; HG 32/64 on HG / 8 simdgroups spilled O; 21 Nov, M5 Ultra.) HG 16 or 32 (threadgroup memory).
// grid threadgroups (S, H / HG, R). QS = 1: Q is the caller's bf16 queries (strides q_rs, q_hs); QS > 1: Q is
// lmqa_qsplit's [QS][R][H][DK] (parts loaded into registers per block).
template <int HG, int DK, int DV, int QS, bool PF>
kernel void lmqa_split_nax(device const bfloat* Q [[buffer(0)]], device const bfloat* ca [[buffer(1)]],
                           device const bfloat* cb [[buffer(2)]], device const int* list [[buffer(3)]],
                           device const int* rseq [[buffer(4)]], device const int* rpos [[buffer(5)]],
                           device const int* rcnt [[buffer(6)]], device const int* bta [[buffer(7)]],
                           device const int* btb [[buffer(8)]], device float* po [[buffer(9)]],
                           device float* pml [[buffer(10)]], constant LmqaArgs& a [[buffer(11)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int NSG = HG / 4, NT = NSG * 32, LPR = 8, DP = 64, NP = DK / DP;  // NP pieces: 8 or 9
  static_assert((HG == 16 || HG == 32) && (NP == 8 || NP == 9) && DK % DP == 0 && DV % 32 == 0 && LKB == 2 * LPR, "shape");
  constexpr int KS = DK + 8;            // staged row stride (bf16): +16 bytes against bank conflicts
  constexpr int SP = LKB + 1, PP = LKB + 8;
  threadgroup uint4 ksv[LKB * KS / 8];  // 16 key rows, bf16
  threadgroup float sS[4][HG][SP];      // score partials per DK quarter
  threadgroup bfloat sPh[HG][PP], sPl[HG][PP];
  threadgroup float sAl[HG];
  threadgroup int krow[LMAXC];
  threadgroup int need;                 // some head's max moved this block: rescale O
  threadgroup bfloat* ks = (threadgroup bfloat*)ksv;

  const int sp = tg.x, h0 = tg.y * HG, r = tg.z;
  const int seq = rseq[r], pos = rpos[r], cnt = rcnt[r];
  int lo, nw, nl;
  lmqa_counts(a, pos, cnt, lo, nw, nl);
  const int n = nw + nl, k0 = sp * a.C, k1 = min(n, k0 + a.C);
  device float* ml = pml + ((size_t)r * a.H + h0) * a.S * 2 + sp * 2;
  if (k0 >= n) {  // empty chunk: m = -inf, l = 0 (lmqa_combine skips it)
    if (tid < (uint)HG) { ml[(size_t)tid * a.S * 2] = -INFINITY; ml[(size_t)tid * a.S * 2 + 1] = 0.f; }
    return;
  }
  for (int j = tid; j < k1 - k0; j += NT) krow[j] = lmqa_key(a, r, seq, k0 + j, lo, nw, list, bta, btb);
  LmqaPrefetch<DK, NT> pf;
  if (PF) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pf.fetch(krow, min(LKB, k1 - k0), ca, cb, tid);
  }

  // S tile of this simdgroup: heads ht * 16 .. +16, pieces dq, dq + 4 (, 8).
  const int ht = sg / 4, dq = sg % 4;
  const bool p3 = NP == 9 && dq == 0;  // the ninth piece (rope dims of a 576-wide row) goes to quarter 0
  const int qhs = QS == 1 ? a.q_hs : DK;
  device const bfloat* q0 = QS == 1 ? Q + (size_t)r * a.q_rs + (size_t)(h0 + ht * 16) * a.q_hs
                                    : Q + ((size_t)r * a.H + h0 + ht * 16) * DK;
  const size_t qpart = (size_t)a.R * a.H * DK;
  auto tQa = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q0 + dq * DP, DT2(DP, 16), array<int32_t, 2>{1, qhs});
  auto tQb = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q0 + (dq + 4) * DP, DT2(DP, 16), array<int32_t, 2>{1, qhs});
  auto tQc = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q0 + 8 * DP, DT2(DP, 16), array<int32_t, 2>{1, qhs});
  auto tKa = tensor<threadgroup bfloat, DT2, tensor_inline>(ks + dq * DP, DT2(DP, LKB), array<int32_t, 2>{1, KS});
  auto tKb = tensor<threadgroup bfloat, DT2, tensor_inline>(ks + (dq + 4) * DP, DT2(DP, LKB), array<int32_t, 2>{1, KS});
  auto tKc = tensor<threadgroup bfloat, DT2, tensor_inline>(ks + 8 * DP, DT2(DP, LKB), array<int32_t, 2>{1, KS});
  auto tV = tensor<threadgroup bfloat, DT2, tensor_inline>(ks, DT2(DV, LKB), array<int32_t, 2>{1, KS});
  auto tPh = tensor<threadgroup bfloat, DT2, tensor_inline>(&sPh[0][0], DT2(LKB, HG), array<int32_t, 2>{1, PP});
  auto tPl = tensor<threadgroup bfloat, DT2, tensor_inline>(&sPl[0][0], DT2(LKB, HG), array<int32_t, 2>{1, PP});
  constexpr auto dqk = matmul2d_descriptor(16, LKB, DP, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk, execution_simdgroup> qk;
  constexpr auto dpv = matmul2d_descriptor(HG, DV, LKB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;
  auto cqa = qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cqb = qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  auto cqc = qk.template get_left_input_cooperative_tensor<bfloat, bfloat, float>();
  if (QS == 1) {
    cqa.load(tQa);
    cqb.load(tQb);
    if (p3) cqc.load(tQc);
  }
  auto S = qk.template get_destination_cooperative_tensor<decltype(cqa), decltype(tKa), float>();
  auto O = pv.template get_destination_cooperative_tensor<decltype(tPh), decltype(tV), float>();
  for (uint16_t i = 0; i < O.get_capacity(); ++i) O[i] = 0.f;

  const int srow = tid / LPR, scol = tid % LPR;  // softmax: head srow, keys scol and scol + 8
  float m = -INFINITY, l = 0.f;

  for (int base = k0; base < k1; base += LKB) {
    const int nb = min(LKB, k1 - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // krow ready / previous block consumed
    if (PF) pf.template store<KS>(ksv, tid);
    else lmqa_stage<DK, KS, NT>(ksv, krow + (base - k0), nb, ca, cb, tid);
    if (tid == 0) need = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (PF && base + LKB < k1) pf.fetch(krow + (base + LKB - k0), min(LKB, k1 - base - LKB), ca, cb, tid);
    for (uint16_t i = 0; i < S.get_capacity(); ++i) S[i] = 0.f;
    {
      if (QS == 1) {
        qk.run(cqa, tKa, S);
        qk.run(cqb, tKb, S);
        if (p3) qk.run(cqc, tKc, S);
      } else {  // f32 queries: per piece hi, mid, lo (a fixed order), loaded per block
        for (int p = 0; p < QS; p++) {
          auto ta = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q0 + p * qpart + dq * DP, DT2(DP, 16), array<int32_t, 2>{1, qhs});
          cqa.load(ta);
          qk.run(cqa, tKa, S);
        }
        for (int p = 0; p < QS; p++) {
          auto tb = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q0 + p * qpart + (dq + 4) * DP, DT2(DP, 16), array<int32_t, 2>{1, qhs});
          cqb.load(tb);
          qk.run(cqb, tKb, S);
        }
        if (p3)
          for (int p = 0; p < QS; p++) {
            auto tc = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q0 + p * qpart + 8 * DP, DT2(DP, 16), array<int32_t, 2>{1, qhs});
            cqc.load(tc);
            qk.run(cqc, tKc, S);
          }
      }
    }
    for (uint16_t i = 0; i < S.get_capacity(); ++i)
      if (S.is_valid_element(i)) {
        auto ix = S.get_multidimensional_index(i);  // (key, head in tile)
        sS[dq][ht * 16 + ix[1]][ix[0]] = S[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // online softmax; max is order-free, the sum is a fixed butterfly over 8 lanes
      const int kb = base - k0, c0 = scol, c1 = scol + 8;
      const bool ok0 = c0 < nb && krow[kb + c0] >= 0, ok1 = c1 < nb && krow[kb + c1] >= 0;
      const float s0 = (sS[0][srow][c0] + sS[1][srow][c0]) + (sS[2][srow][c0] + sS[3][srow][c0]);
      const float s1 = (sS[0][srow][c1] + sS[1][srow][c1]) + (sS[2][srow][c1] + sS[3][srow][c1]);
      const float v0 = ok0 ? s0 * a.scale : -INFINITY, v1 = ok1 ? s1 * a.scale : -INFINITY;
      float bm = max(v0, v1);
      for (ushort o = 1; o < LPR; o <<= 1) bm = max(bm, simd_shuffle_xor(bm, o));
      const float mn = max(m, bm);
      const float al = mn == -INFINITY ? 1.f : precise::exp(m - mn);
      const float p0 = ok0 ? precise::exp(v0 - mn) : 0.f, p1 = ok1 ? precise::exp(v1 - mn) : 0.f;
      const bfloat b0 = bfloat(p0), b1 = bfloat(p1);
      sPh[srow][c0] = b0;
      sPl[srow][c0] = bfloat(p0 - float(b0));
      sPh[srow][c1] = b1;
      sPl[srow][c1] = bfloat(p1 - float(b1));
      float ps = p0 + p1;
      for (ushort o = 1; o < LPR; o <<= 1) ps += simd_shuffle_xor(ps, o);
      l = l * al + ps;
      m = mn;
      if (al != 1.f) need = 1;
      if (scol == 0) sAl[srow] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (need)  // x * 1.0 == x, so skipping the rescale when no max moved changes no bits
      for (uint16_t i = 0; i < O.get_capacity(); ++i)
        if (O.is_valid_element(i)) O[i] *= sAl[O.get_multidimensional_index(i)[1]];
    pv.run(tPh, tV, O);
    pv.run(tPl, tV, O);
  }
  for (uint16_t i = 0; i < O.get_capacity(); ++i)
    if (O.is_valid_element(i)) {
      auto ix = O.get_multidimensional_index(i);  // (dim, head)
      po[(((size_t)r * a.H + h0 + ix[1]) * a.S + sp) * DV + ix[0]] = O[i];
    }
  if (scol == 0) { ml[(size_t)srow * a.S * 2] = m; ml[(size_t)srow * a.S * 2 + 1] = l; }
}

#define LMQA_NAX2(hg, dk, qs, pf, pn)                                                                                   \
  template [[host_name("lmqa_split_nax_h" #hg "_d" #dk "_q" #qs pn)]] kernel void lmqa_split_nax<hg, dk, 512, qs, pf>(  \
      device const bfloat*, device const bfloat*, device const bfloat*, device const int*, device const int*,          \
      device const int*, device const int*, device const int*, device const int*, device float*, device float*,       \
      constant LmqaArgs&, uint3, uint, uint);
#define LMQA_NAX1(hg, dk, qs) LMQA_NAX2(hg, dk, qs, false, "") LMQA_NAX2(hg, dk, qs, true, "_p")
#define LMQA_NAX(dk, qs) LMQA_NAX1(16, dk, qs) LMQA_NAX1(32, dk, qs)
LMQA_NAX(512, 1)
LMQA_NAX(576, 1)
LMQA_NAX(512, 2)
LMQA_NAX(576, 2)
LMQA_NAX(512, 3)
LMQA_NAX(576, 3)
