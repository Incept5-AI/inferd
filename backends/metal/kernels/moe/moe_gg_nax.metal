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

struct GgGqmmArgs { int R, N, K, E, rb, div; };  // div > 0: A holds token rows, sorted row r is token P[r] / div (GG_NOGATHER)
  // A8 (GG_A8, lane pf082m, Approx: `fast` only after D10): the activations staged as int8 with one scale per row per
  // 32-value run (quantised here, from the same bf16 loads: no separate pass), the products int8 x int8 -> int32 on the
  // integer tensor path, and the epilogue applies (weight run scale) x (activation run scale). Q4_K / Q5_K's b term
  // takes the sum of the quantised activations, so the only approximation is the activations' rounding.
  // WH (GG_WH, lane pf082m, experiment: Approx until D10): the weights dequantised while staged, w = a * code - b
  // rounded to half (as Splash's and llama.cpp's staged tiles do), and one multiply-accumulate matmul over the whole
  // K slice: no per-run part and no per-run fp32 epilogue. Changes bits (the weights round to half).
// The body over one tile of TM live rows (pf082m, 21 Dec: split out of the kernel so a 32-row kernel can run a tile
// that holds <= 16 live rows as a 16-row matmul, GG_LIVE; Splash's moe_live_rows). Threadgroup storage is the kernel's,
// sized for its own TM. DIAG (timing only, never selected by default): 1 decodes the weights of the first K slice only,
// 2 skips the matmuls and the epilogue.
template <int ET, int TM, int TN, int BK, int NSG, bool GG_NAX_REG, bool A8, bool WH, bool OLDDEC, int DIAG, bool PF, typename AE, typename WE>
inline void gg_body(device const bfloat* A, device const uchar* W, device const float* S, device const int* P, device bfloat* C,
                    constant GgGqmmArgs& p, uint2 tg, uint tid, int e, int r0, int nr, threadgroup AE* As, threadgroup WE* Ws,
                    threadgroup float* Sa, threadgroup float* Sb, threadgroup float* Xs, threadgroup float* Sx,
                    threadgroup const float* tq, threadgroup const char* tqc) {
  constexpr int RL = ET == 14 || ET == 100 || ET == 101 ? 16 : 32, NR = BK / RL, NT = 32 * NSG, SEG = BK / 32;
  constexpr bool HB = ET == 12 || ET == 13;
  using PE = metal::conditional_t<A8, int32_t, float>;
  constexpr bool DC = !WH && !OLDDEC && ET != 100 && ET != 101;  // int8 codes straight from the blocks (gg_dec16c): same codes
  const int n0 = tg.x * TN;
  auto tA = tensor<threadgroup AE, DT2, tensor_inline>(As, DT2(BK, TM));
  using WT8 = metal::conditional_t<WH, half, int8_t>;
  auto tW = tensor<threadgroup WT8, DT2, tensor_inline>((threadgroup WT8*)Ws, DT2(BK, TN));
  constexpr auto desc = matmul2d_descriptor(TM, TN, RL, false, true, false);
  matmul2d<desc, execution_simdgroups<NSG>> op;
  constexpr auto desc_all = matmul2d_descriptor(TM, TN, BK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<desc_all, execution_simdgroups<NSG>> op_all;
  using AT = decltype(tA.slice(0, 0));
  using WT = decltype(tW.slice(0, 0));
  auto part = op.template get_destination_cooperative_tensor<AT, WT, PE>();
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
  constexpr bool PFK = PF && DC && (ET == 12 || ET == 13 || ET == 23);
  constexpr int IPT = PFK ? (TN * (BK / 16) + NT - 1) / NT : 1;  // weight items a thread (all live: NT divides them)
  GGRaw raw[IPT];
  if (PFK) {
#pragma unroll
    for (int it = 0; it < IPT; it++) {
      const int u = tid + it * NT, row = u / (BK / 16), kk = (u % (BK / 16)) * 16;
      gg_raw_ld<ET>(W + ((size_t)e * p.N + n0 + row) * (size_t)p.rb, kk, raw[it]);
    }
  }
  for (int k0 = 0; k0 < p.K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if constexpr (PFK) {  // this slice's weights from the registers loaded during the previous slice's matmuls
#pragma unroll
      for (int it = 0; it < IPT; it++) {
        const int u = tid + it * NT, row = u / (BK / 16), kk = (u % (BK / 16)) * 16;
        char c[16];
        float da, db;
        gg_dec16r<ET>(raw[it], k0 + kk, c, da, db, tqc);
        *(threadgroup uint4*)((threadgroup char*)Ws + row * BK + kk) = *(thread uint4*)c;
        if (kk % RL == 0) {
          Sa[row * NR + kk / RL] = da;
          if (HB) Sb[row * NR + kk / RL] = db;
        }
      }
    }
    // weights: TN rows x BK / 16 runs of 16 -> codes, and each run's (a, b)
    for (int u = tid; u < (PFK || (DIAG == 1 && k0 > 0) ? 0 : TN * (BK / 16)); u += NT) {
      const int row = u / (BK / 16), kk = (u % (BK / 16)) * 16;
      const size_t gr = (size_t)e * p.N + n0 + row;
      if constexpr (DC) {
        char c[16];
        float da, db;
        gg_dec16c<ET>(W + gr * (size_t)p.rb, k0 + kk, c, da, db, tqc);
        *(threadgroup uint4*)((threadgroup char*)Ws + row * BK + kk) = *(thread uint4*)c;
        if (kk % RL == 0) {
          Sa[row * NR + kk / RL] = da;
          if (HB) Sb[row * NR + kk / RL] = db;
        }
        continue;
      }
      GG16 d;
      gg_dec16<ET>(W + gr * (size_t)p.rb, k0 + kk, d, tq, nv_s2<ET>(S, gr));
      if (WH) {
        half hw[16];
#pragma unroll
        for (int i = 0; i < 16; i++) hw[i] = half(fma(d.a, float(d.q[i]), -d.b));
        threadgroup uint4* dw = (threadgroup uint4*)((threadgroup half*)Ws + row * BK + kk);
        dw[0] = *(thread uint4*)hw;
        dw[1] = *(thread uint4*)(hw + 8);
        continue;
      }
      char c[16];  // one 16-byte store (row * BK + kk is a multiple of 16)
#pragma unroll
      for (int i = 0; i < 16; i++) c[i] = (char)(int)d.q[i];
      *(threadgroup uint4*)((threadgroup char*)Ws + row * BK + kk) = *(thread uint4*)c;
      if (kk % RL == 0) {
        Sa[row * NR + kk / RL] = d.a;
        if (HB) Sb[row * NR + kk / RL] = d.b;
      }
    }
    // activations: TM rows x BK (rows past this tile's count are zero), and (Q4_K / Q5_K) each run's sum in k order
    for (int u = tid; u < TM * SEG; u += NT) {
      const int row = u / SEG, seg = (u % SEG) * 32;
      const int sr = r0 + min(row, nr - 1);
      device const bfloat* ar = A + (size_t)(p.div ? P[sr] / p.div : sr) * p.K + k0 + seg;  // 64-byte aligned (K % BK == 0)
      if (A8) {
        float f[32], am = 0;
#pragma unroll
        for (int v = 0; v < 4; v++) {
          const uint4 w = row < nr ? ((device const uint4*)ar)[v] : uint4(0);
          thread const bfloat* b8 = (thread const bfloat*)&w;
#pragma unroll
          for (int i = 0; i < 8; i++) { f[v * 8 + i] = float(b8[i]); am = max(am, fabs(f[v * 8 + i])); }
        }
        const float inv = am > 0 ? 127.f / am : 0.f;
        char c[32];
        float qs = 0;
#pragma unroll
        for (int i = 0; i < 32; i++) {
          const float q = clamp(rint(f[i] * inv), -127.f, 127.f);
          c[i] = (char)(int)q;
          qs += q;
        }
        threadgroup uint4* d8 = (threadgroup uint4*)((threadgroup char*)As + row * BK + seg);
        d8[0] = *(thread uint4*)c;
        d8[1] = *(thread uint4*)(c + 16);
        Sx[row * SEG + seg / 32] = am / 127.f;
        if (HB) Xs[row * NR + seg / RL] = am / 127.f * qs;
        continue;
      }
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
    if constexpr (PFK) {  // the next slice's raw bytes, in flight while this slice's matmuls run
      if (k0 + BK < p.K) {
#pragma unroll
        for (int it = 0; it < IPT; it++) {
          const int u = tid + it * NT, row = u / (BK / 16), kk = (u % (BK / 16)) * 16;
          gg_raw_ld<ET>(W + ((size_t)e * p.N + n0 + row) * (size_t)p.rb, k0 + BK + kk, raw[it]);
        }
      }
    }
    if constexpr (DIAG == 2) continue;
    if constexpr (WH) {
      op_all.run(tA, tW, acc);
      continue;
    }
    for (int r = 0; r < NR; r++) {
      auto mA = tA.slice(r * RL, 0);
      auto mW = tW.slice(r * RL, 0);
      op.run(mA, mW, part);
      if (A8) {  // GG_NAX_REG layout; the activation run of K run r is r * RL / 32
        constexpr int CAPA = A8 ? TM * TN / (32 * NSG) : 1;
#pragma unroll
        for (int i = 0; i < CAPA; ++i) {
          const float sxa = Sx[mm[i] * SEG + r * RL / 32];
          acc[i] = HB ? fma(-Sb[nn[i] * NR + r], Xs[mm[i] * NR + r], fma(Sa[nn[i] * NR + r] * sxa, float(part[i]), acc[i]))
                      : fma(Sa[nn[i] * NR + r] * sxa, float(part[i]), acc[i]);
        }
      } else if (GG_NAX_REG) {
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
template <int ET, int TM, int TN = 64, int BK = 128, int NSG = 4, bool GG_NAX_REG = false, bool A8 = false, bool WH = false, bool OLDDEC = false, bool LIVE = false, int DIAG = 0, bool PF = false>
kernel void gg_gqmm_nax(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                        device const float* S [[buffer(2)]], device const int* P [[buffer(3)]], device const int4* tiles [[buffer(4)]], device bfloat* C [[buffer(5)]],
                        constant GgGqmmArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
  constexpr int RL = ET == 14 || ET == 100 || ET == 101 ? 16 : 32, NR = BK / RL, SEG = BK / 32;
  constexpr bool HB = ET == 12 || ET == 13;
  using AE = metal::conditional_t<A8, int8_t, bfloat>;
  using WE = metal::conditional_t<WH, half, char>;
  threadgroup AE As[TM * BK];
  threadgroup WE Ws[TN * BK];
  threadgroup float Sa[TN * NR], Sb[HB ? TN * NR : 1], Xs[HB ? TM * NR : 1], Sx[A8 ? TM * SEG : 1];
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, tid);
  constexpr bool DC = !WH && !OLDDEC && ET != 100 && ET != 101;
  threadgroup char tqc[16];
  if (DC) gg_tqc_init<ET>(tqc, tid);
  int e, r0, nr;  // this threadgroup's (expert, row tile): gg_tiles' list (TM-row tiles)
  if (!gg_tile(tiles, tg.y, e, r0, nr)) return;
  if constexpr (LIVE && (TM == 32 || TM == 64 || TM == 128)) {
    if (nr <= 16) {
      gg_body<ET, 16, TN, BK, NSG, GG_NAX_REG, A8, WH, OLDDEC, DIAG, PF>(A, W, S, P, C, p, tg, tid, e, r0, nr, As, Ws, Sa, Sb, Xs, Sx, tq, tqc);
      return;
    }
    if (TM >= 64 && nr <= 32) {  // GG_LIVE64: a 64-row tile reads each weight once for up to 64 rows, multiplying only 32 when it can
      gg_body<ET, 32, TN, BK, NSG, GG_NAX_REG, A8, WH, OLDDEC, DIAG, PF>(A, W, S, P, C, p, tg, tid, e, r0, nr, As, Ws, Sa, Sb, Xs, Sx, tq, tqc);
      return;
    }
    if constexpr (TM == 128) {  // GG_LIVE128 (pf082m): 128-row tiles for 2,048-row steps, the same live-row ladder
      if (nr <= 64) {
        gg_body<ET, 64, TN, BK, NSG, GG_NAX_REG, A8, WH, OLDDEC, DIAG, PF>(A, W, S, P, C, p, tg, tid, e, r0, nr, As, Ws, Sa, Sb, Xs, Sx, tq, tqc);
        return;
      }
    }
  }
  gg_body<ET, TM, TN, BK, NSG, GG_NAX_REG, A8, WH, OLDDEC, DIAG, PF>(A, W, S, P, C, p, tg, tid, e, r0, nr, As, Ws, Sa, Sb, Xs, Sx, tq, tqc);
}
// GG_SG (lane pf082m, 21 Dec, experiment): Splash's staged-tile layout in the exact arithmetic. Each simdgroup owns 32
// output columns and stages only their int8 codes (gg_dec16c) in its own double-buffered stage, so simdgroups meet no
// threadgroup barrier inside the K loop; the activations are read by matmul2d straight from the sorted rows in device
// memory (extent nr rows: rows past the tile's are not read), and Q4_K / Q5_K's per-run activation sums are taken one
// lane a row in k order (the kernel above's order). Per run: part = codes x activations (fp32), acc = fma(-b, X,
// fma(a, part, acc)), as above. Same per-output arithmetic; whether matmul2d's one-simdgroup tile sums each output's
// 32 products in the same order as the shared tile is for the byte legs to show.
template <int ET, int TM, int NSG, int BK = 64>
kernel void gg_gqmm_sg(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                       device const float* S [[buffer(2)]], device const int4* tiles [[buffer(4)]], device bfloat* C [[buffer(5)]],
                       constant GgGqmmArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  constexpr int RL = ET == 14 ? 16 : 32, NR = BK / RL, TC = 32;
  constexpr bool HB = ET == 12 || ET == 13;
  threadgroup char Wst[NSG * 2 * TC * BK];
  threadgroup float Sat[NSG * 2 * TC * NR], Sbt[HB ? NSG * 2 * TC * NR : 1], Xst[HB ? NSG * 2 * TM * NR : 1];
  threadgroup char tqc[16];
  gg_tqc_init<ET>(tqc, tid);
  int e, r0, nr;
  if (!gg_tile(tiles, tg.y, e, r0, nr)) return;
  const int n0 = tg.x * (NSG * TC) + sg * TC;
  auto tAd = tensor((device bfloat*)A + (size_t)r0 * p.K, DT2(p.K, nr), array<int, 2>{1, p.K});
  constexpr auto desc = matmul2d_descriptor(TM, TC, RL, false, true, false);
  matmul2d<desc, execution_simdgroups<1>> op;
  threadgroup char* wst0 = Wst + sg * 2 * TC * BK;
  auto tW0 = tensor<threadgroup int8_t, DT2, tensor_inline>((threadgroup int8_t*)wst0, DT2(BK, TC));
  using AT = decltype(tAd.slice(0, 0));
  using WT = decltype(tW0.slice(0, 0));
  auto part = op.template get_destination_cooperative_tensor<AT, WT, float>();
  auto acc = op.template get_destination_cooperative_tensor<AT, WT, float>();
  constexpr int CAP = TM * TC / 32;
  short nn[CAP], mm[CAP];
  if (acc.get_capacity() != CAP) return;  // never
#pragma unroll
  for (int i = 0; i < CAP; ++i) {
    acc[i] = 0;
    auto ix = acc.get_multidimensional_index(i);
    nn[i] = (short)min((int)ix[0], TC - 1);
    mm[i] = (short)min((int)ix[1], TM - 1);
  }
  int b = 0;
  for (int k0 = 0; k0 < p.K; k0 += BK, b ^= 1) {
    threadgroup char* ws = wst0 + b * TC * BK;
    threadgroup float* sa = Sat + (sg * 2 + b) * TC * NR;
    threadgroup float* sb = Sbt + (HB ? (sg * 2 + b) * TC * NR : 0);
    threadgroup float* xs = Xst + (HB ? (sg * 2 + b) * TM * NR : 0);
    for (int u = lane; u < TC * (BK / 16); u += 32) {
      const int col = u / (BK / 16), kk = (u % (BK / 16)) * 16;
      const size_t gr = (size_t)e * p.N + n0 + col;
      char c[16];
      float da, db;
      gg_dec16c<ET>(W + gr * (size_t)p.rb, k0 + kk, c, da, db, tqc);
      *(threadgroup uint4*)(ws + col * BK + kk) = *(thread uint4*)c;
      if (kk % RL == 0) {
        sa[col * NR + kk / RL] = da;
        if (HB) sb[col * NR + kk / RL] = db;
      }
    }
    if (HB && (int)lane < TM) {  // one lane a row: each 32-value run's sum in k order
      for (int r = 0; r < NR; r++) {
        float sx = 0;
        if ((int)lane < nr) {
          device const uint4* ar = (device const uint4*)(A + (size_t)(r0 + lane) * p.K + k0 + r * 32);
#pragma unroll
          for (int v = 0; v < 4; v++) {
            const uint4 w = ar[v];
            thread const bfloat* b8 = (thread const bfloat*)&w;
#pragma unroll
            for (int i = 0; i < 8; i++) sx += float(b8[i]);
          }
        }
        xs[lane * NR + r] = sx;
      }
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    auto tW = tensor<threadgroup int8_t, DT2, tensor_inline>((threadgroup int8_t*)ws, DT2(BK, TC));
    for (int r = 0; r < NR; r++) {
      auto mA = tAd.slice(k0 + r * RL, 0);
      auto mW = tW.slice(r * RL, 0);
      op.run(mA, mW, part);
#pragma unroll
      for (int i = 0; i < CAP; ++i) {
        if (HB) acc[i] = fma(-sb[nn[i] * NR + r], xs[mm[i] * NR + r], fma(sa[nn[i] * NR + r], part[i], acc[i]));
        else acc[i] = fma(sa[nn[i] * NR + r], part[i], acc[i]);
      }
    }
  }
  for (int i = 0; i < CAP; ++i) {
    auto ix = acc.get_multidimensional_index(i);
    const int n = ix[0], m = ix[1];
    if (!acc.is_valid_element(i) || m >= nr || n >= TC) continue;
    C[(size_t)(r0 + m) * p.N + n0 + n] = bfloat(acc[i]);
  }
}
#define GG_GQMM_SG1(ET, TM) template [[host_name("gg_gqmm_sg_" #ET "_m" #TM)]] kernel void gg_gqmm_sg<ET, TM, 4>( \
    device const bfloat*, device const uchar*, device const float*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint, uint, uint);
#define GG_GQMM_SG(ET) GG_GQMM_SG1(ET, 16) GG_GQMM_SG1(ET, 32)
GG_GQMM_SG(8)
GG_GQMM_SG(12)
GG_GQMM_SG(13)
GG_GQMM_SG(14)
GG_GQMM_SG(23)

#define GG_GQMM_NAX1(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM)]] kernel void gg_gqmm_nax<ET, TM>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GGUF_NAX_TILE 1: 128 outputs a tile on 8 simdgroups (K slices of 64 to stay inside threadgroup memory)
#define GG_GQMM_NAXW(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8>(device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, \
    constant GgGqmmArgs&, uint2, uint);
// GGUF_NAX_REG (q4opt): the same kernels with register-resident epilogue indices, host names suffixed _r
#define GG_GQMM_NAX1R(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_r")]] kernel void gg_gqmm_nax<ET, TM, 64, 128, 4, true>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
#define GG_GQMM_NAXWR(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128_r")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8, true>(device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, \
    constant GgGqmmArgs&, uint2, uint);
// GG_A8 (lane pf082m): int8 activations, register epilogue, host names suffixed _a8
#define GG_GQMM_NAX1A(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_a8")]] kernel void gg_gqmm_nax<ET, TM, 64, 128, 4, true, true>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
#define GG_GQMM_NAXWA(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128_a8")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8, true, true>(device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, \
    device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GG_WH (lane pf082m): half weights staged with their scales, one matmul per K slice, host names suffixed _wh
#define GG_GQMM_NAX1H(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_wh")]] kernel void gg_gqmm_nax<ET, TM, 64, 128, 4, true, false, true>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
#define GG_GQMM_NAXWH(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128_wh")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8, true, false, true>(device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, \
    device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GG_DEC_OLD (lane pf082m, A/B only): the register-epilogue kernels with the old half round-trip decode, suffix _rold
#define GG_GQMM_NAX1O(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_rold")]] kernel void gg_gqmm_nax<ET, TM, 64, 128, 4, true, false, false, true>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
#define GG_GQMM_NAXWO(ET, TM) template [[host_name("gg_gqmm_nax_" #ET "_m" #TM "_n128_rold")]] kernel void \
    gg_gqmm_nax<ET, TM, 128, 64, 8, true, false, false, true>(device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, \
    device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GG_LIVE (lane pf082m): 32-row kernels that run a tile of <= 16 live rows as a 16-row matmul, suffix _rl; GG_DIAG
// (timing only): suffixes _d1 (weights of the first K slice only) and _d2 (no matmuls)
#define GG_GQMM_NAXX(ET, SFX, LV, DG) GG_GQMM_NAXP(ET, SFX, LV, DG, false)
#define GG_GQMM_NAXP(ET, SFX, LV, DG, PFF) template [[host_name("gg_gqmm_nax_" #ET "_m32" SFX)]] kernel void gg_gqmm_nax<ET, 32, 64, 128, 4, true, false, false, false, LV, DG, PFF>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint); \
    template [[host_name("gg_gqmm_nax_" #ET "_m32_n128" SFX)]] kernel void gg_gqmm_nax<ET, 32, 128, 64, 8, true, false, false, false, LV, DG, PFF>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GG_LIVE64 (lane pf082m): 64-row tiles with live-row dispatch (16 / 32 / 64-row matmuls), suffix _m64[_n128]_rl
#define GG_GQMM_NAXL64(ET) template [[host_name("gg_gqmm_nax_" #ET "_m64_rl")]] kernel void gg_gqmm_nax<ET, 64, 64, 128, 4, true, false, false, false, true, 0, false>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint); \
    template [[host_name("gg_gqmm_nax_" #ET "_m64_n128_rl")]] kernel void gg_gqmm_nax<ET, 64, 128, 64, 8, true, false, false, false, true, 0, false>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
// GG_LIVE128 (pf082m): 128 x 128 tiles on 8 simdgroups (BK 64: 27 KiB of threadgroup memory), 32-value-run types only
#define GG_GQMM_NAXL128(ET) template [[host_name("gg_gqmm_nax_" #ET "_m128_n128_rl")]] kernel void gg_gqmm_nax<ET, 128, 128, 64, 8, true, false, false, false, true, 0, false>( \
    device const bfloat*, device const uchar*, device const float*, device const int*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint);
GG_GQMM_NAXL128(12)
GG_GQMM_NAXL128(13)
GG_GQMM_NAXL128(23)
#define GG_GQMM_NAX(ET) GG_GQMM_NAXL64(ET) GG_GQMM_NAXP(ET, "_rp", false, 0, true) GG_GQMM_NAXP(ET, "_rlp", true, 0, true) GG_GQMM_NAXX(ET, "_rl", true, 0) GG_GQMM_NAXX(ET, "_d1", false, 1) GG_GQMM_NAXX(ET, "_d2", false, 2) \
    GG_GQMM_NAX1O(ET, 16) GG_GQMM_NAX1O(ET, 32) GG_GQMM_NAX1O(ET, 64) GG_GQMM_NAXWO(ET, 32) GG_GQMM_NAXWO(ET, 64) \
    GG_GQMM_NAX1H(ET, 16) GG_GQMM_NAX1H(ET, 32) GG_GQMM_NAX1H(ET, 64) GG_GQMM_NAXWH(ET, 32) GG_GQMM_NAXWH(ET, 64) \
    GG_GQMM_NAX1A(ET, 16) GG_GQMM_NAX1A(ET, 32) GG_GQMM_NAX1A(ET, 64) GG_GQMM_NAXWA(ET, 32) GG_GQMM_NAXWA(ET, 64) \
    GG_GQMM_NAX1(ET, 16) GG_GQMM_NAX1(ET, 32) GG_GQMM_NAX1(ET, 64) GG_GQMM_NAXW(ET, 32) GG_GQMM_NAXW(ET, 64) \
    GG_GQMM_NAX1R(ET, 16) GG_GQMM_NAX1R(ET, 32) GG_GQMM_NAX1R(ET, 64) GG_GQMM_NAXWR(ET, 32) GG_GQMM_NAXWR(ET, 64)
GG_GQMM_NAX(8)
GG_GQMM_NAX(12)
GG_GQMM_NAX(13)
GG_GQMM_NAX(14)
GG_GQMM_NAX(23)
GG_GQMM_NAX(100)
GG_GQMM_NAX(101)
