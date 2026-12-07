// Indexer scores of prefill-chunk rows on the neural accelerators (QSA_SCORE_NX; Qwen35::encode_qsa). Own file: it
// needs metal_tensor and MetalPerformancePrimitives.
//
// Same scores as qsa_score (kernels/model/qwen4.metal): sc[y, j] = sum_h relu(q_h . k_j) for j < (pos + 1) / ratio,
// four 128-wide heads. The queries in iq are bf16 values (qsa_prep rounds them) and the pooled keys are bf16, so each
// product is exact in fp32 and only the order of the 128-term sums differs from qsa_score's float4 dot chain: scores
// agree to fp32 rounding, and a top-k selection changes only where two groups' scores are that close.
//
// One threadgroup: TM = 16 rows of one sequence (encode_qsa passes runs of a prefill chunk's rows only, so a tile never
// mixes sequences), their queries staged once as bf16, then key tiles j0 = tg.x * TN, + S * TN, ... (S = grid x): the
// tile's TN = 64 pooled keys are copied to threadgroup memory (16-byte loads through the block table) and each head
// runs one 16 x 64 x 128 matmul2d into fp32; relu and the head sum follow in the order qsa_score uses.
// grid (S, ceil(rows / 16)), 128 threads.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

struct QsaScoreArgs { int Hi, Di, max_blocks, ratio, pool_blk, row0, nsc; };
kernel void qsa_score_nx(device const float* iq [[buffer(0)]], device const bfloat* pooled [[buffer(1)]],
                         device const int* block_table [[buffer(2)]], device const int* pos [[buffer(3)]],
                         device const int* tseq [[buffer(4)]], device const int* rows [[buffer(5)]],
                         device float* sc [[buffer(6)]], constant QsaScoreArgs& p [[buffer(7)]],
                         constant int& nrows [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint2 ng [[threadgroups_per_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int TM = 16, TN = 64, NSG = 4, D = 128, HI = 4, NT = NSG * 32;
  threadgroup bfloat Qs[HI * TM * D];  // [head][row][d]
  threadgroup bfloat Ks[TN * D];       // [group][d]
  const int m0 = tg.y * TM;
  const int sq = tseq[rows[p.row0 + m0]];
  int nbmax = 0;
  for (int m = 0; m < TM && m0 + m < nrows; m++) nbmax = max(nbmax, (pos[rows[p.row0 + m0 + m]] + 1) / p.ratio);
  for (int i = tid; i < HI * TM * D; i += NT) {
    const int h = i / (TM * D), m = (i / D) % TM, d = i % D, y = m0 + m;
    Qs[i] = bfloat(y < nrows ? iq[(size_t)rows[p.row0 + y] * HI * D + h * D + d] : 0.f);  // exact: iq holds bf16 values
  }
  constexpr auto desc = matmul2d_descriptor(TM, TN, D, false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  auto tK = tensor<threadgroup bfloat, DT2, tensor_inline>(Ks, DT2(D, TN));
  auto tQ0 = tensor<threadgroup bfloat, DT2, tensor_inline>(Qs, DT2(D, TM));
  auto c = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
  auto s = op.template get_destination_cooperative_tensor<decltype(tQ0), decltype(tK), float>();
  const int cap = s.get_capacity();
  int nbm[32];  // each element's row: its complete groups (0: padding row or invalid element)
  for (uint16_t i = 0; i < cap; ++i) {
    const int m = m0 + s.get_multidimensional_index(i)[1];
    nbm[i] = s.is_valid_element(i) && m < nrows ? (pos[rows[p.row0 + m]] + 1) / p.ratio : 0;
  }
  const int per = 32 / p.ratio;
  for (int j0 = tg.x * TN; j0 < nbmax; j0 += ng.x * TN) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // the previous tile's matmuls are done with Ks
    for (int i = tid; i < TN * D / 8; i += NT) {
      const int cc = i / (D / 8), d = (i % (D / 8)) * 8, j = j0 + cc;
      uint4 v = uint4(0);
      if (j < nbmax) v = *(device const uint4*)(pooled + (size_t)block_table[sq * p.max_blocks + j / per] * p.pool_blk + (j % per) * D + d);
      *(threadgroup uint4*)(Ks + cc * D + d) = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint16_t i = 0; i < cap; ++i) s[i] = 0;
    for (int h = 0; h < HI; h++) {
      auto tQ = tensor<threadgroup bfloat, DT2, tensor_inline>(Qs + h * TM * D, DT2(D, TM));
      op.run(tQ, tK, c);
      for (uint16_t i = 0; i < cap; ++i) s[i] += max(c[i], 0.f);  // ((relu0 + relu1) + relu2) + relu3, as qsa_score
    }
    for (uint16_t i = 0; i < cap; ++i) {
      auto ix = s.get_multidimensional_index(i);
      const int n = j0 + ix[0];
      if (n < nbm[i]) sc[(size_t)(m0 + ix[1]) * p.nsc + n] = s[i] + 0.f;  // + 0.f: -0 to +0, as qsa_score
    }
  }
}
