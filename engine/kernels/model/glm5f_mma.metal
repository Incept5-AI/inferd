// GLM-5.3-Flash MLA attention on the tensor units (prefill): one threadgroup per query row runs all 64 heads, so the
// row's keys (the absorbed 512-wide latent, shared by every head: MQA) are read once per row instead of once per
// 8-head group (g5s_mla_mq reads them 8 times; at 16k prefill the MLA layers were 29% of a step, 20 Nov).
// Per block of 16 keys (four 4-token windows, gathered into threadgroup memory):
//   S = Q K^T     64 x 16 x 512 matmul (Q read in place from qlat [H][R][512])
//   softmax       online per head row, 8 threads a row
//   O += P K      64 x 512 x 16 matmul into a cooperative fp32 64 x 512 tile (K is also V: MLA's latent)
// Key set as g5s_mla_mq: dense while pos < 2048, else the indexer's selected windows plus the partial window.
// Written for inferd (no code copied); the hi/lo split of P is the same idea oMLX 0.8.0's sparse_mla_nax documents.
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include "g5_keylist.h"
using namespace metal;
using namespace mpp::tensor_ops;
using DT2 = dextents<int32_t, 2>;

struct G5Seq { int slot, p0, r0, n; };
struct G5Step { int R, NS, C, H, cap, capP; float eps; };

template <int NSG, bool PLO, bool LAZY>
kernel void g5s_mla_mma(device const bfloat* qlat [[buffer(0)]], device const bfloat* cache [[buffer(1)]],
                        device bfloat* out [[buffer(2)]], device const uchar* sel [[buffer(3)]],
                        device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                        device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                        uint r [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr int L = 512, H = 64, KB = 16, KP = L + 8, SP = KB + 4, PP = KB + 8, NT = NSG * 32;
  const int tid = int(sg) * 32 + int(lane);
  const int pos = rp[r];
  threadgroup bfloat Ksh[KB][KP];
  threadgroup float Ssh[H][SP];
  threadgroup bfloat Psh[H][PP], Plo[H][PP];  // P = Psh + Plo (bf16 hi/lo split: P V at ~fp32 precision)
  threadgroup float fac[H], lsum[H];
  threadgroup int need;  // some row's reference max moved this block: rescale O
  threadgroup int wins[576];
  threadgroup int tot[2 * NSG];
  // The row's 4-token windows in ascending order (g5_keylist.h; was an atomic append, nondeterministic order): every
  // complete window while dense, else the selected ones; plus the partial window.
  const int nw = g5_win_list<NT>(wins, 576, sel + (size_t)r * a.capP, pos, pos < 2048, tot, uint(tid), lane, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat* lat = cache + (size_t)sq[rs[r]].slot * a.cap * L;

  // Q: rows = heads (stride R * 512), cols = the 512 latent dims.
  auto tQ = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)qlat + (size_t)r * L, DT2(L, H),
                                                      array<int32_t, 2>{1, a.R * L});
  auto tK = tensor<threadgroup bfloat, DT2, tensor_inline>(&Ksh[0][0], DT2(L, KB), array<int32_t, 2>{1, KP});
  auto tP = tensor<threadgroup bfloat, DT2, tensor_inline>(&Psh[0][0], DT2(KB, H), array<int32_t, 2>{1, PP});
  auto tPl = tensor<threadgroup bfloat, DT2, tensor_inline>(&Plo[0][0], DT2(KB, H), array<int32_t, 2>{1, PP});
  constexpr auto dqk = matmul2d_descriptor(H, KB, L, false, true, false);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dpv = matmul2d_descriptor(H, L, KB, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;
  auto S = qk.template get_destination_cooperative_tensor<decltype(tQ), decltype(tK), float>();
  auto O = pv.template get_destination_cooperative_tensor<decltype(tP), decltype(tK), float>();
  for (uint16_t i = 0; i < O.get_capacity(); ++i) O[i] = 0;

  // softmax lanes: LPR threads per head row, KB / LPR keys each
  constexpr int LPR = NT / H, KPL = KB / LPR;
  static_assert(NT % H == 0 && KB % LPR == 0, "softmax lanes");
  const int srow = tid / LPR, scol = tid % LPR;
  float m = -INFINITY, l = 0.f;
  const float sc2 = a.eps * 1.44269504089f;

  for (int b0 = 0; b0 < nw; b0 += KB / 4) {
    if (tid == 0) need = 0;
    // gather the block's (up to) four windows: 16 keys x 512 dims, 8 bf16 per thread-load
    for (int i = tid; i < KB * L / 8; i += NT) {
      const int k = i / (L / 8), d8 = (i % (L / 8)) * 8, wi = b0 + k / 4;
      const int key = wi < nw ? wins[wi] * 4 + k % 4 : -1;
      if (key >= 0 && key <= pos) {
        const device bfloat* src = lat + (size_t)key * L + d8;
        for (int j = 0; j < 8; j++) Ksh[k][d8 + j] = src[j];
      } else {
        for (int j = 0; j < 8; j++) Ksh[k][d8 + j] = bfloat(0);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    qk.run(tQ, tK, S);
    for (uint16_t i = 0; i < S.get_capacity(); ++i)
      if (S.is_valid_element(i)) {
        auto ix = S.get_multidimensional_index(i);  // (key, head)
        Ssh[ix[1]][ix[0]] = S[i];
      }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      float v[KPL], bm = -INFINITY;
      for (int j = 0; j < KPL; j++) {
        const int k = scol + j * LPR, wi = b0 + k / 4;
        const int key = wi < nw ? wins[wi] * 4 + k % 4 : -1;
        v[j] = (key >= 0 && key <= pos) ? Ssh[srow][k] * sc2 : -INFINITY;
        bm = max(bm, v[j]);
      }
      for (int o = 1; o < LPR; o <<= 1) bm = max(bm, simd_shuffle_xor(bm, o));
      // LAZY (opt-in G5_MMA_LAZY=1, freeze 20 Nov: it moved the 8-layer gate's seq 0 KL 0.00008 -> 0.00034 and was
      // not ranked on the wide set before the freeze): the reference max m moves only when the block's max exceeds it
      // by > 8 (log2 units), so most blocks skip the O rescale; p = exp2(v - m) <= 2^8. Default: the running max.
      const float mn = LAZY ? ((m == -INFINITY || bm > m + 8.f) ? bm : m) : max(m, bm);
      const float c = (mn == -INFINITY || mn == m) ? 1.f : exp2(m - mn);
      if (c != 1.f) need = 1;
      float ps = 0.f;
      for (int j = 0; j < KPL; j++) {
        const float p = v[j] == -INFINITY ? 0.f : exp2(v[j] - mn);
        ps += p;
        const bfloat ph = bfloat(p);
        Psh[srow][scol + j * LPR] = ph;
        Plo[srow][scol + j * LPR] = bfloat(p - float(ph));
      }
      for (int o = 1; o < LPR; o <<= 1) ps += simd_shuffle_xor(ps, o);
      l = l * c + ps;
      m = mn;
      if (scol == 0) fac[srow] = c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!LAZY || need)
      for (uint16_t i = 0; i < O.get_capacity(); ++i)
        if (O.is_valid_element(i)) O[i] *= fac[O.get_multidimensional_index(i)[1]];
    pv.run(tP, tK, O);
    if (PLO) pv.run(tPl, tK, O);
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (scol == 0) lsum[srow] = l;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint16_t i = 0; i < O.get_capacity(); ++i)
    if (O.is_valid_element(i)) {
      auto ix = O.get_multidimensional_index(i);  // (dim, head)
      const float lv = lsum[ix[1]];
      out[((size_t)ix[1] * a.R + r) * L + ix[0]] = bfloat(lv > 0 ? O[i] / lv : 0.f);
    }
}

template [[host_name("g5s_mla_mma8")]] kernel void g5s_mla_mma<8, false, false>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
template [[host_name("g5s_mla_mma8p")]] kernel void g5s_mla_mma<8, true, false>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
template [[host_name("g5s_mla_mma8pl")]] kernel void g5s_mla_mma<8, true, true>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
template [[host_name("g5s_mla_mma16")]] kernel void g5s_mla_mma<16, false, false>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
template [[host_name("g5s_mla_mma16p")]] kernel void g5s_mla_mma<16, true, false>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
template [[host_name("g5s_mla_mma16pl")]] kernel void g5s_mla_mma<16, true, true>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);

// DSA indexer scores on the tensor units: one threadgroup per (4 rows, 32 pools). D = Q P^T with Q the 4 rows' 32
// heads x 128 ([R][4096], i.e. 128 consecutive 128-vectors) and P the 32 pooled keys ([slots][capP][128]): a
// 128 x 32 x 128 matmul; then per (row, pool) the reference's rounding: sum_h bf16(bf16(w_h * eps) * relu(bf16(d)))
// in head order, stored as bf16. Rows of a tile must share a slot (a ragged step's rows of one sequence are
// contiguous); a mixed tile takes the scalar path. Pools past a row's (pos + 1) / 4 are left unwritten (as
// g5s_idx_score). grid (ceil(capP / 32), ceil(R / 4)), 128 threads (4 simdgroups).
// FB = false (g5s_idx_mma_nofb, refactor P19i): tiles that would take the scalar fallback are left to g5s_idx_dec.
template <bool FB>
kernel void g5s_idx_mma(device const bfloat* q [[buffer(0)]], device const bfloat* pool [[buffer(1)]],
                        device const bfloat* w [[buffer(2)]], device float* sc [[buffer(3)]],
                        device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                        device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int RT = 4, PT = 32, M = RT * 32, SPD = PT + 4;
  const int r0 = tg.y * RT, p0 = tg.x * PT;
  threadgroup float Ssh[M][SPD];
  const int nr = min(RT, a.R - r0);
  int lim = 0;
  bool same = true;
  const int s0 = rs[r0];
  for (int i = 0; i < nr; i++) { lim = max(lim, (rp[r0 + i] + 1) / 4); same = same && rs[r0 + i] == s0; }
  lim = min(lim, a.capP);
  if (p0 >= lim) return;
  if (!same || nr < RT || p0 + PT > a.capP) {  // scalar fallback (edges, mixed tiles)
    if (!FB) return;
    for (int j = tid; j < RT * PT; j += 128) {
      const int i = j / PT, p = p0 + j % PT, r = r0 + i;
      if (i >= nr || p >= min((rp[r] + 1) / 4, a.capP)) continue;
      device const bfloat* pk = pool + ((size_t)sq[rs[r]].slot * a.capP + p) * 128;
      device const bfloat* qr = q + (size_t)r * 4096;
      float tot = 0.f;
      for (int h = 0; h < 32; h++) {
        float d = 0.f;
        for (int k = 0; k < 128; k++) d += float(qr[h * 128 + k]) * float(pk[k]);
        const float wv = float(bfloat(float(w[(size_t)r * 32 + h]) * a.eps));
        tot += float(bfloat(wv * max(float(bfloat(d)), 0.f)));
      }
      sc[(size_t)r * a.capP + p] = float(bfloat(tot));
    }
    return;
  }
  auto tQ = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)q + (size_t)r0 * 4096, DT2(128, M),
                                                      array<int32_t, 2>{1, 128});
  auto tP = tensor<device bfloat, DT2, tensor_inline>((device bfloat*)pool + ((size_t)sq[s0].slot * a.capP + p0) * 128,
                                                      DT2(128, PT), array<int32_t, 2>{1, 128});
  constexpr auto dd = matmul2d_descriptor(M, PT, 128, false, true, false);
  matmul2d<dd, execution_simdgroups<4>> mm;
  auto D = mm.template get_destination_cooperative_tensor<decltype(tQ), decltype(tP), float>();
  mm.run(tQ, tP, D);
  for (uint16_t i = 0; i < D.get_capacity(); ++i)
    if (D.is_valid_element(i)) {
      auto ix = D.get_multidimensional_index(i);  // (pool, row-head)
      Ssh[ix[1]][ix[0]] = D[i];
    }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const int i = tid / PT, pj = tid % PT, r = r0 + i, p = p0 + pj;  // 128 threads = 4 rows x 32 pools
    if (p < min((rp[r] + 1) / 4, a.capP)) {
      float tot = 0.f;
      for (int h = 0; h < 32; h++) {
        const float wv = float(bfloat(float(w[(size_t)r * 32 + h]) * a.eps));
        tot += float(bfloat(wv * max(float(bfloat(Ssh[i * 32 + h][pj])), 0.f)));
      }
      sc[(size_t)r * a.capP + p] = float(bfloat(tot));
    }
  }
}
template [[host_name("g5s_idx_mma")]] kernel void g5s_idx_mma<true>(device const bfloat*, device const bfloat*,
    device const bfloat*, device float*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint2, uint);
template [[host_name("g5s_idx_mma_nofb")]] kernel void g5s_idx_mma<false>(device const bfloat*, device const bfloat*,
    device const bfloat*, device float*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint2, uint);

// Decode-sized index scores (refactor P19i, G5_IDX_DEC): exactly the (row, pool) values g5s_idx_mma's scalar fallback
// computes, with its expressions in its order (d over k ascending, then the head sum in head order), so the bits are
// the same; but one threadgroup per (row, 32 x NPL pools) with 1,024 threads = 32 heads (simdgroups) x 32 lanes, each
// lane NPL consecutive pools (one broadcast q load and NPL-wide pool loads per k step), the row's q ([32][128]) and the
// pool tile (transposed, [k][pool], KC k values at a time) staged in threadgroup memory. The fallback ran 32 of 128
// threads, each reading 32 x 128 q values and its pool row from device memory. skip = 1: the tiles g5s_idx_mma handles
// on the tensor units (a full 4-row group of one slot, p0 + 32 <= capP, per 32-pool tile) are left to it
// (g5s_idx_mma_nofb then runs beside this kernel), so every tile has the bits it had.
// grid (ceil(live pools / (32 NPL)), R), 1,024 threads.
template <int NPL>
kernel void g5s_idx_dec(device const bfloat* q [[buffer(0)]], device const bfloat* pool [[buffer(1)]],
                        device const bfloat* w [[buffer(2)]], device float* sc [[buffer(3)]],
                        device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                        device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                        constant int& skip [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int PT = 32 * NPL, KC = NPL >= 4 ? 64 : 128;
  const int r = tg.y, p0 = tg.x * PT;
  const int lim = min((rp[r] + 1) / 4, a.capP);
  if (p0 >= lim) return;
  bool mma_row = false;  // this row's 4-row group takes g5s_idx_mma's tensor-op tiles (those with p + 32 <= capP)
  if (skip) {
    const int g0 = r & ~3, nr = min(4, a.R - g0);
    mma_row = nr == 4;
    for (int i = 1; i < nr; i++) mma_row = mma_row && rs[g0 + i] == rs[g0];
    if (mma_row && p0 + PT <= a.capP) return;
  }
  threadgroup bfloat qs[32 * 128];
  threadgroup float kbuf[32 * PT > KC * PT / 2 ? 32 * PT : KC * PT / 2];  // the pool tile (bf16), then the dot products
  threadgroup bfloat* ks = (threadgroup bfloat*)kbuf;
  device const bfloat* qr = q + (size_t)r * 4096;
  for (int i = tid; i < 32 * 128; i += 1024) qs[i] = qr[i];
  device const bfloat* pk = pool + ((size_t)sq[rs[r]].slot * a.capP + p0) * 128;
  const int h = sg, j0 = lane * NPL;
  float d[NPL];
  for (int n = 0; n < NPL; n++) d[n] = 0.f;
  for (int k0 = 0; k0 < 128; k0 += KC) {
    for (int i = tid; i < PT * KC; i += 1024) {
      const int j = i / KC, k = i % KC;
      ks[k * PT + j] = p0 + j < lim ? pk[(size_t)j * 128 + k0 + k] : bfloat(0.f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < KC; k++) {
      const float qv = float(qs[h * 128 + k0 + k]);
      for (int n = 0; n < NPL; n++) d[n] += qv * float(ks[k * PT + j0 + n]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  threadgroup float* ds = kbuf;  // [32 heads][PT]
  for (int n = 0; n < NPL; n++) ds[h * PT + j0 + n] = d[n];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < PT) {
    const int p = p0 + tid;
    const bool mine = !(mma_row && (p & ~31) + 32 <= a.capP);
    if (p < lim && mine) {
      float tot = 0.f;
      for (int hh = 0; hh < 32; hh++) {
        const float wv = float(bfloat(float(w[(size_t)r * 32 + hh]) * a.eps));
        tot += float(bfloat(wv * max(float(bfloat(ds[hh * PT + tid])), 0.f)));
      }
      sc[(size_t)r * a.capP + p] = float(bfloat(tot));
    }
  }
}
template [[host_name("g5s_idx_dec1")]] kernel void g5s_idx_dec<1>(device const bfloat*, device const bfloat*, device const bfloat*,
    device float*, device const int*, device const int*, device const G5Seq*, constant G5Step&, constant int&, uint2, uint, uint, uint);
template [[host_name("g5s_idx_dec2")]] kernel void g5s_idx_dec<2>(device const bfloat*, device const bfloat*, device const bfloat*,
    device float*, device const int*, device const int*, device const G5Seq*, constant G5Step&, constant int&, uint2, uint, uint, uint);
template [[host_name("g5s_idx_dec4")]] kernel void g5s_idx_dec<4>(device const bfloat*, device const bfloat*, device const bfloat*,
    device float*, device const int*, device const int*, device const G5Seq*, constant G5Step&, constant int&, uint2, uint, uint, uint);
