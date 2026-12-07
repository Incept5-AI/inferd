// qsa_ix (fn-decode c30, QSA_IX): indexed in-place sparse attention for Flash-Next prefill rows.
//
// A sparse row (past the QSA dense end) attends to its K selected groups of `ratio` tokens plus its incomplete tail.
// The default path builds union tiles of <= 4 rows, copies their K / V (qsa_ugather) and runs masked tile matmuls
// (attn_fn). This kernel reads K and V in place through the block table instead: no union, no copy, no mask.
//
// grid: one 1,024-thread threadgroup per (HPT query heads of one kv head, sparse row); 32 simdgroups x 32 lanes.
//   lane l      holds dimensions [8 l, 8 l + 8) of each head's scaled query (fp32 registers) and of its output.
//   simdgroup g walks units g, g + 32, ... of the row's key list (ascending: the K selected groups of 4 tokens as
//               qsa_select wrote them, then the tail as one more unit), 4 keys at a time: their scores are one
//               float4 simd_sum over the lanes' 8-dim partial dots, followed by one fp32 online softmax step
//               (m, l, o[8] per lane).
//   merge       the 32 states are rescaled to the row's max and summed in a fixed pairwise tree over the simdgroup
//               index (transposed through threadgroup memory, so the tree runs across lanes: tree32).
//
// Output: the existing partial format part[t][q head][split][D + 2] (acc, max, den). The whole row goes to split 0;
// splits [1, p.splits) get only (max = -inf, den = 0), which attn_combine skips without reading acc. With one live
// partial attn_combine's factor is exp(0) = 1, so the row's output is acc / den whatever p.splits is.
//
// Exact class (build with "$EXACT"): bf16 (or int8 x scale) inputs widened exactly to fp32, every multiply-add an
// explicit fma, no atomics, every reduction in a fixed order. A row's bits depend only on its own query, selection
// and keys: not on the step's row count, on p.splits, on HPT or on scheduling (IDEAS #76).
#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct GqaArgs { int T, Hq, Hkv, Dh, max_blocks, splits, chunk, proj_stride; float scale; int qtiles, own_splits, ns, win, gated; };
struct QsaIxArgs { int K, ratio, dense_end; };

// Sum over the 32 lanes of a simdgroup as a fixed pairwise tree ((0 + 1) + (2 + 3)) + ...; every lane ends with the
// same bits (each level adds a commutative pair).
template <typename T>
inline T tree32(T v) {
  v = v + simd_shuffle_xor(v, (ushort)1);
  v = v + simd_shuffle_xor(v, (ushort)2);
  v = v + simd_shuffle_xor(v, (ushort)4);
  v = v + simd_shuffle_xor(v, (ushort)8);
  v = v + simd_shuffle_xor(v, (ushort)16);
  return v;
}

template <int HPT, bool KV8, bool ROW1>
[[kernel, max_total_threads_per_threadgroup(1024)]] void qsa_ix(
    device const bfloat* q [[buffer(0)]], device const void* Kc [[buffer(1)]], device const void* Vc [[buffer(2)]],
    device const int* block_table [[buffer(3)]], device const int* pos [[buffer(4)]],
    device const int* tseq [[buffer(5)]], device float* part [[buffer(6)]], constant GqaArgs& p [[buffer(7)]],
    device const int* rows [[buffer(8)]], device const float* Ks [[buffer(9)]], device const float* Vs [[buffer(10)]],
    device const int* sel [[buffer(11)]], constant QsaIxArgs& qa [[buffer(12)]],
    device const bfloat* proj [[buffer(13)]], device bfloat* outb [[buffer(14)]],
    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int D = 256, BLK = 32, NSG = 32, RATIO = 4;
  threadgroup float tm[HPT][NSG], tl[HPT][NSG];
  threadgroup float tx[4][NSG * 32];
  const int h0 = (int)tg.x * HPT, t = rows[tg.y];
  const int kh = h0 / (p.Hq / p.Hkv);
  const int L = pos[t] + 1, sq = tseq[t];
  const int nb = L / RATIO;  // complete groups before the row's tail (qa.ratio == RATIO: the host checks)
  device const int* sl = sel + (size_t)t * qa.K;
  device const int* bt = block_table + (size_t)sq * p.max_blocks;

  float4 q0[HPT], q1[HPT], o0[HPT], o1[HPT];
  float m[HPT], l[HPT];
  for (int j = 0; j < HPT; j++) {
    device const bfloat4* qp = (device const bfloat4*)(q + ((size_t)t * p.Hq + h0 + j) * D + lane * 8);
    q0[j] = float4(qp[0]) * p.scale;
    q1[j] = float4(qp[1]) * p.scale;
    o0[j] = float4(0);
    o1[j] = float4(0);
    m[j] = -INFINITY;
    l[j] = 0;
  }

  // Units: the K selected groups (4 consecutive tokens each, contiguous in one KV block) and, when the row has an
  // incomplete tail (1..3 tokens past the last complete group), one more unit for it. Simdgroup g takes units g,
  // g + 32, ...; a unit's 4 scores come from one simd_sum, then one online-softmax step for the 4 keys.
  // ROW1 (decode rows): a row inside the dense window attends to every position, as units of 4 consecutive tokens
  // from position 0 (the same code path: its "selection" is groups 0 .. nb - 1).
  const bool dn = ROW1 && L <= qa.dense_end;
  const int ng = dn ? nb : qa.K;
  const int ntail = L - nb * RATIO, nunit = ng + (ntail > 0 ? 1 : 0);
  for (int u = (int)sg; u < nunit; u += NSG) {
    const int tp = u < ng ? (dn ? u : sl[u]) * RATIO : nb * RATIO;
    const int nv = u < ng ? RATIO : ntail;  // valid keys of the unit (the others read key 0 of it with weight 0)
    const size_t si = (size_t)kh * p.ns + (size_t)(bt[tp / BLK] * BLK + tp % BLK);
    const int o1i = nv > 1 ? 1 : 0, o2i = nv > 2 ? 2 : 0, o3i = nv > 3 ? 3 : 0;
    const size_t off = si * D + lane * 8;
    float4 ka[4], kb[4];
    float4 ksc = float4(1.f), vsc = float4(1.f);
    if (KV8) {
      device const char4* kp = (device const char4*)((device const char*)Kc + off);
      ka[0] = float4(kp[0]); kb[0] = float4(kp[1]);
      ka[1] = float4(kp[o1i * (D / 4)]); kb[1] = float4(kp[o1i * (D / 4) + 1]);
      ka[2] = float4(kp[o2i * (D / 4)]); kb[2] = float4(kp[o2i * (D / 4) + 1]);
      ka[3] = float4(kp[o3i * (D / 4)]); kb[3] = float4(kp[o3i * (D / 4) + 1]);
      ksc = float4(Ks[si], Ks[si + o1i], Ks[si + o2i], Ks[si + o3i]);
      vsc = float4(Vs[si], Vs[si + o1i], Vs[si + o2i], Vs[si + o3i]);
    } else {
      device const bfloat4* kp = (device const bfloat4*)((device const bfloat*)Kc + off);
      ka[0] = float4(kp[0]); kb[0] = float4(kp[1]);
      ka[1] = float4(kp[o1i * (D / 4)]); kb[1] = float4(kp[o1i * (D / 4) + 1]);
      ka[2] = float4(kp[o2i * (D / 4)]); kb[2] = float4(kp[o2i * (D / 4) + 1]);
      ka[3] = float4(kp[o3i * (D / 4)]); kb[3] = float4(kp[o3i * (D / 4) + 1]);
    }
    float4 e[HPT];
    for (int j = 0; j < HPT; j++) {
      float4 part;
      for (int i = 0; i < 4; i++) {
        const float4 pr = fma(q1[j], kb[i], q0[j] * ka[i]);
        part[i] = (pr.x + pr.y) + (pr.z + pr.w);
      }
      float4 s = simd_sum(part);
      if (KV8) s = s * ksc;
      if (nv < 2) s.y = -INFINITY;
      if (nv < 3) s.z = -INFINITY;
      if (nv < 4) s.w = -INFINITY;
      // Online softmax for the unit: a new max rescales the state by exp(m - max) first (otherwise that factor is
      // exp(0) = 1 and is skipped: the same bits); the keys weigh exp(s - m), an invalid one exp(-inf) = 0.
      const float mx = max(max(s.x, s.y), max(s.z, s.w));
      if (mx > m[j]) {
        const float c = exp(m[j] - mx);
        l[j] = l[j] * c;
        o0[j] = o0[j] * c;
        o1[j] = o1[j] * c;
        m[j] = mx;
      }
      e[j] = exp(s - m[j]);
      l[j] = l[j] + ((e[j].x + e[j].y) + (e[j].z + e[j].w));
      if (KV8) e[j] = e[j] * vsc;
    }
    for (int i = 0; i < 4; i++) {  // keys in order; V rows read once for the threadgroup's heads
      const int oi = i == 0 ? 0 : i == 1 ? o1i : i == 2 ? o2i : o3i;
      float4 v0, v1;
      if (KV8) {
        device const char4* vp = (device const char4*)((device const char*)Vc + off) + oi * (D / 4);
        v0 = float4(vp[0]); v1 = float4(vp[1]);
      } else {
        device const bfloat4* vp = (device const bfloat4*)((device const bfloat*)Vc + off) + oi * (D / 4);
        v0 = float4(vp[0]); v1 = float4(vp[1]);
      }
      for (int j = 0; j < HPT; j++) {
        o0[j] = fma(float4(e[j][i]), v0, o0[j]);
        o1[j] = fma(float4(e[j][i]), v1, o1[j]);
      }
    }
  }

  // Merge the 32 simdgroup states of each head. Simdgroup 0 always holds a key (K >= 1), so the max is finite; a
  // simdgroup without keys has m = -inf, factor exp(-inf) = 0.
  if (lane == 0)
    for (int j = 0; j < HPT; j++) { tm[j][sg] = m[j]; tl[j][sg] = l[j]; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int stride = D + 2;
  for (int j = 0; j < HPT; j++) {
    const float ms = tm[j][lane];  // simdgroup `lane`'s max
    const float M = simd_max(ms);
    const float den = tree32(tl[j][lane] * exp(ms - M));
    const float f = exp(m[j] - M);
    device float* out = part + (((size_t)t * p.Hq + h0 + j) * p.splits) * stride;
    for (int hf = 0; hf < 2; hf++) {
      const float4 o = (hf ? o1[j] : o0[j]) * f;
      tx[0][lane * NSG + sg] = o.x;
      tx[1][lane * NSG + sg] = o.y;
      tx[2][lane * NSG + sg] = o.z;
      tx[3][lane * NSG + sg] = o.w;
      threadgroup_barrier(mem_flags::mem_threadgroup);
      // this thread now reads simdgroup `lane`'s dimensions 8 sg + 4 half + {0..3}
      const float4 x = tree32(float4(tx[0][sg * NSG + lane], tx[1][sg * NSG + lane], tx[2][sg * NSG + lane],
                                     tx[3][sg * NSG + lane]));
      if (lane == 0 && !ROW1) {
        device float* od = out + 8 * sg + 4 * hf;
        od[0] = x.x; od[1] = x.y; od[2] = x.z; od[3] = x.w;
      }
      if (lane == 0 && ROW1) {  // fused attn_combine: normalise, round to bf16, apply sigmoid(gate), store
        const int d0 = 8 * sg + 4 * hf;
        for (int c = 0; c < 4; c++) {
          const float gate = p.gated ? float(proj[(size_t)t * p.proj_stride + (h0 + j) * 2 * D + D + d0 + c]) : INFINITY;
          const float o = float(bfloat(x[c] / den));
          outb[((size_t)t * p.Hq + h0 + j) * D + d0 + c] = bfloat(o * (1.f / (1.f + exp(-gate))));
        }
      }
      threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!ROW1) {
      if (tid == 0) {
        out[D] = M;
        out[D + 1] = den;
      }
      for (int z = 1 + (int)tid; z < p.splits; z += NSG * 32) {  // the other splits: empty
        out[z * stride + D] = -INFINITY;
        out[z * stride + D + 1] = 0.f;
      }
    }
  }
}

#define QSA_IX(HPT, KV8, ROW1, NAME)                                                                              \
  template [[host_name(NAME)]] kernel void qsa_ix<HPT, KV8, ROW1>(device const bfloat*, device const void*,      \
      device const void*, device const int*, device const int*, device const int*, device float*,                \
      constant GqaArgs&, device const int*, device const float*, device const float*, device const int*,         \
      constant QsaIxArgs&, device const bfloat*, device bfloat*, uint2, uint, uint, uint);
QSA_IX(1, false, false, "qsa_ix_h1") QSA_IX(2, false, false, "qsa_ix_h2") QSA_IX(3, false, false, "qsa_ix_h3")
QSA_IX(4, false, false, "qsa_ix_h4") QSA_IX(1, true, false, "qsa_ix_h1_kv8") QSA_IX(2, true, false, "qsa_ix_h2_kv8")
QSA_IX(3, true, false, "qsa_ix_h3_kv8") QSA_IX(4, true, false, "qsa_ix_h4_kv8")
// attn_row1 (FN_ATTN_ROW1): one-row decode sequences. Dense inside the QSA dense window, the selection past it;
// attn_combine fused (the row's output is stored here: the host marks these rows rflag 1, "output written directly").
QSA_IX(1, false, true, "attn_row1_h1") QSA_IX(2, false, true, "attn_row1_h2") QSA_IX(3, false, true, "attn_row1_h3")
QSA_IX(4, false, true, "attn_row1_h4") QSA_IX(1, true, true, "attn_row1_h1_kv8") QSA_IX(2, true, true, "attn_row1_h2_kv8")
QSA_IX(3, true, true, "attn_row1_h3_kv8") QSA_IX(4, true, true, "attn_row1_h4_kv8")
