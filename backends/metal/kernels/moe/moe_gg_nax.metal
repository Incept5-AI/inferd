// GGUF_NATIVE prefill on the neural accelerators (gap-gguf lane, 13 Dec 2026): gg_gqmm's gathered GEMM over
// expert-sorted rows with the products on matmul2d. Own code; the tensor-op pattern is wxa16.metal's (integer weight
// codes x bf16 activations, fp32 accumulation, scale and bias applied per run in an fp32 epilogue).
// Exact class: no weight is rounded. Per K run of RL values (RL = 32; 16 for Q6_K, whose scales cover 16) with one
// scale a and offset b, the stored value is w = a * code - b, code an integer staged as int8 (every type fits):
//   Q4_K / Q5_K  code = q (0..15 / 0..31), b = dmin * m
//   Q6_K         code = q6 - 32,           b = 0
//   Q8_0         code = q,                 b = 0
//   IQ4_XS       code = kIQ4NL[q],         b = 0
//   NVFP4 (100)  code = 2 x e2m1(q),       b = 0   (runs of 16: one e4m3 block scale each; a = e4m3 x scale_2 / 2)
//   NVFP4 (101)  as 100, rows without the header, scale_2 from the side table S (gguf_dec.h nv_s2)
// Then sum_k w_k x_k = a * P - b * X with P = sum_k code_k x_k (matmul2d, fp32) and X = sum_k x_k (fp32, in k order).
// (13 Dec: a first version staged unsigned codes with a +32 / +128 offset folded into b; on UD-IQ4_XS its P1024 KL
// median was 14% above the fp32 simdgroup route's, the offset's cancellation amplifying the tensor op's rounding.) The decode of the blocks is gguf_dec.h's
// (the same functions as moe_gg.metal), so codes and scales are the file's.
// Tiles: TM (16, 32 or 64) rows of one expert x TN outputs (64, or 128 on 8 simdgroups: GGUF_NAX_TILE), K slices of BK
// (128; 64 for the wide tile) staged in threadgroup memory.
// TM = 64 halves the weight decodes when experts hold many rows (prefill chunks: ~64 rows an expert at 2,048 tokens);
// TM = 16 keeps mid-size steps (many agents' verify blocks: ~2 rows an expert) from computing mostly empty tiles.
// The b term is compiled out for the types whose b is 0 (Q6_K, Q8_0, IQ4_XS).
// grid: threadgroups (N / TN, ceil(R / TM) + min(E, R)), 32 * NSG threads. N % TN == 0, K % BK == 0.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

#include "gguf_dec.h"

struct GgGqmmArgs { int R, N, K, E, rb; };
template <int ET, int TM, int TN = 64, int BK = 128, int NSG = 4, bool GG_NAX_REG = false>
kernel void gg_gqmm_nax(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                        device const float* S [[buffer(2)]], device const int4* tiles [[buffer(4)]], device bfloat* C [[buffer(5)]],
                        constant GgGqmmArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  constexpr int RL = ET == 14 || ET == 100 || ET == 101 ? 16 : 32, NR = BK / RL, NT = 32 * NSG, SEG = BK / 32;  // NT threads; SEG 32-value runs a row
  constexpr bool HB = ET == 12 || ET == 13;  // a nonzero b (dmin * m): Q4_K / Q5_K only
  threadgroup bfloat As[TM * BK];
  threadgroup char Ws[TN * BK];
  threadgroup float Sa[TN * NR], Sb[HB ? TN * NR : 1], Xs[HB ? TM * NR : 1];
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, tid);
  int e, r0, nr;  // this threadgroup's (expert, row tile): gg_tiles' list (TM-row tiles)
  if (!gg_tile(tiles, tg.y, e, r0, nr)) return;
  const int n0 = tg.x * TN;
  auto tA = tensor<threadgroup bfloat, DT2, tensor_inline>(As, DT2(BK, TM));
  auto tW = tensor<threadgroup int8_t, DT2, tensor_inline>((threadgroup int8_t*)Ws, DT2(BK, TN));
  constexpr auto desc = matmul2d_descriptor(TM, TN, RL, false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  using AT = decltype(tA.slice(0, 0));
  using WT = decltype(tW.slice(0, 0));
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  const int cap = acc.get_capacity();
  // GG_NAX_REG (q4opt, 19 Dec; same arithmetic, same bits): the epilogue's index lists as fixed-size arrays over the
  // destination's own capacity (TM x TN / threads) with unrolled loops, so they can live in registers; the 128-entry
  // arrays with runtime-bounded loops (copied from the prefill kernel) put them in stack memory, which q4-kern found
  // in the NX decode kernel (K4).
  constexpr int CAPM = TM * TN / (32 * NSG);
  short nn[GG_NAX_REG ? CAPM : 128], mm[GG_NAX_REG ? CAPM : 128];
  if (GG_NAX_REG && cap != CAPM) return;  // never: matmul2d's destination holds TM x TN over the threadgroup
  for (uint16_t i = 0; i < (GG_NAX_REG ? CAPM : cap); ++i) {
    acc[i] = 0;
    auto ix = acc.get_multidimensional_index(i);
    nn[i] = (short)min((int)ix[0], TN - 1);
    mm[i] = (short)min((int)ix[1], TM - 1);
  }
  for (int k0 = 0; k0 < p.K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // weights: TN rows x BK / 16 runs of 16 -> codes, and each run's (a, b)
    for (int u = tid; u < TN * (BK / 16); u += NT) {
      const int row = u / (BK / 16), kk = (u % (BK / 16)) * 16;
      GG16 d;
      const size_t gr = (size_t)e * p.N + n0 + row;
      gg_dec16<ET>(W + gr * (size_t)p.rb, k0 + kk, d, tq, nv_s2<ET>(S, gr));
      char c[16];  // one 16-byte store (row * BK + kk is a multiple of 16)
#pragma unroll
      for (int i = 0; i < 16; i++) c[i] = (char)(int)d.q[i];
      *(threadgroup uint4*)(Ws + row * BK + kk) = *(thread uint4*)c;
      if (kk % RL == 0) {
        Sa[row * NR + kk / RL] = d.a;
        if (HB) Sb[row * NR + kk / RL] = d.b;
      }
    }
    // activations: TM rows x BK (rows past this tile's count are zero), and (Q4_K / Q5_K) each run's sum in k order
    for (int u = tid; u < TM * SEG; u += NT) {
      const int row = u / SEG, seg = (u % SEG) * 32;
      device const bfloat* ar = A + (size_t)(r0 + min(row, nr - 1)) * p.K + k0 + seg;  // 64-byte aligned (K % BK == 0)
      threadgroup uint4* dst = (threadgroup uint4*)(As + row * BK + seg);
      float sx = 0;
#pragma unroll
      for (int v = 0; v < 4; v++) {  // 4 x 8 values, 16-byte loads and stores
        const uint4 w = row < nr ? ((device const uint4*)ar)[v] : uint4(0);
        dst[v] = w;
        if (HB) {
          thread const bfloat* b8 = (thread const bfloat*)&w;
#pragma unroll
          for (int i = 0; i < 8; i++) sx += float(b8[i]);
        }
      }
      if (HB) Xs[row * NR + seg / RL] = sx;  // RL is 32 for Q4_K / Q5_K
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int r = 0; r < NR; r++) {
      auto mA = tA.slice(r * RL, 0);
      auto mW = tW.slice(r * RL, 0);
      op.run(mA, mW, part);
      if (GG_NAX_REG) {
        if (HB) {
#pragma unroll
          for (int i = 0; i < CAPM; ++i)
            acc[i] = fma(-Sb[nn[i] * NR + r], Xs[mm[i] * NR + r], fma(Sa[nn[i] * NR + r], part[i], acc[i]));
        } else {
#pragma unroll
          for (int i = 0; i < CAPM; ++i) acc[i] = fma(Sa[nn[i] * NR + r], part[i], acc[i]);
        }
      } else if (HB)
        for (uint16_t i = 0; i < cap; ++i)
          acc[i] = fma(-Sb[nn[i] * NR + r], Xs[mm[i] * NR + r], fma(Sa[nn[i] * NR + r], part[i], acc[i]));
      else
        for (uint16_t i = 0; i < cap; ++i) acc[i] = fma(Sa[nn[i] * NR + r], part[i], acc[i]);
    }
  }
  for (uint16_t i = 0; i < cap; ++i) {
    auto ix = acc.get_multidimensional_index(i);
    const int n = ix[0], m = ix[1];
    if (!acc.is_valid_element(i) || m >= nr || n >= TN) continue;
    C[(size_t)(r0 + m) * p.N + n0 + n] = bfloat(acc[i]);
  }
}
#define GG_GQMM_NAX1(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM)]] kernel void gg_gqmm_nax<ET, TM>( \
    device const bfloat*, device const uchar*, device const float*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GGUF_NAX_TILE 1: 128 outputs a tile on 8 simdgroups (K slices of 64 to stay inside threadgroup memory)
#define GG_GQMM_NAXW(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8>(device const bfloat*, device const uchar*, device const float*, device const int4*, device bfloat*, \
    constant GgGqmmArgs&, uint2, uint);
// GGUF_NAX_REG (q4opt): the same kernels with register-resident epilogue indices, host names suffixed _r
#define GG_GQMM_NAX1R(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_r")]] kernel void gg_gqmm_nax<ET, TM, 64, 128, 4, true>( \
    device const bfloat*, device const uchar*, device const float*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
#define GG_GQMM_NAXWR(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128_r")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8, true>(device const bfloat*, device const uchar*, device const float*, device const int4*, device bfloat*, \
    constant GgGqmmArgs&, uint2, uint);
#define GG_GQMM_NAX(ET) GG_GQMM_NAX1(ET, 16) GG_GQMM_NAX1(ET, 32) GG_GQMM_NAX1(ET, 64) GG_GQMM_NAXW(ET, 32) GG_GQMM_NAXW(ET, 64) \
    GG_GQMM_NAX1R(ET, 16) GG_GQMM_NAX1R(ET, 32) GG_GQMM_NAX1R(ET, 64) GG_GQMM_NAXWR(ET, 32) GG_GQMM_NAXWR(ET, 64)
GG_GQMM_NAX(8)
GG_GQMM_NAX(12)
GG_GQMM_NAX(13)
GG_GQMM_NAX(14)
GG_GQMM_NAX(23)
GG_GQMM_NAX(100)
GG_GQMM_NAX(101)
