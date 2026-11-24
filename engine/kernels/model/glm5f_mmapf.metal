// GLM-5.3-Flash MLA prefill attention, g5s_mla_mma with the key gather software-pipelined (G5_MMA_PF, opt-in probe,
// 24 Nov): the next block's 16 keys are loaded into registers while the current block's S / softmax / P V run, so the
// gather's memory latency overlaps the tensor work (one threadgroup of 16 simdgroups a row fills ~30 KB of threadgroup
// memory: one threadgroup a core, nothing else to hide the gather behind). Same values into Ksh, same ops in the same
// order as g5s_mla_mma (kernels/model/glm5f_mma.metal, copied, only the gather moved): identical bits by construction,
// to be checked on the real checkpoint. Name g5s_mla_mma<NSG>p_pf (hi/lo P, running max: the default form only).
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
kernel void g5s_mla_mmapf(device const bfloat* qlat [[buffer(0)]], device const bfloat* cache [[buffer(1)]],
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

  // Software pipeline: block b0 + 4's keys are loaded into registers (NI x 8 bf16 a thread) while block b0 computes,
  // then written to Ksh at the top of the next pass. Ksh receives the same values as g5s_mla_mma's gather (zeros for
  // keys past pos or the list), so every product, sum and rescale is the one g5s_mla_mma computes, in the same order.
  constexpr int NI = (KB * L / 8 + NT - 1) / NT;
  vec<bfloat, 8> kr[NI];
  auto fetch = [&](int bb) {
    for (int it = 0; it < NI; it++) {
      const int i = tid + it * NT;
      kr[it] = vec<bfloat, 8>(bfloat(0));
      if (i < KB * L / 8) {
        const int k = i / (L / 8), d8 = (i % (L / 8)) * 8, wi = bb + k / 4;
        const int key = wi < nw ? wins[wi] * 4 + k % 4 : -1;
        if (key >= 0 && key <= pos) kr[it] = *(device const vec<bfloat, 8>*)(lat + (size_t)key * L + d8);
      }
    }
  };
  fetch(0);
  for (int b0 = 0; b0 < nw; b0 += KB / 4) {
    if (tid == 0) need = 0;
    for (int it = 0; it < NI; it++) {
      const int i = tid + it * NT;
      if (i < KB * L / 8) {
        const int k = i / (L / 8), d8 = (i % (L / 8)) * 8;
        for (int j = 0; j < 8; j++) Ksh[k][d8 + j] = kr[it][j];
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (b0 + KB / 4 < nw) fetch(b0 + KB / 4);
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


template [[host_name("g5s_mla_mma16p_pf")]] kernel void g5s_mla_mmapf<16, true, false>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
template [[host_name("g5s_mla_mma8p_pf")]] kernel void g5s_mla_mmapf<8, true, false>(device const bfloat*, device const bfloat*, device bfloat*,
    device const uchar*, device const int*, device const int*, device const G5Seq*, constant G5Step&, uint, uint, uint);
