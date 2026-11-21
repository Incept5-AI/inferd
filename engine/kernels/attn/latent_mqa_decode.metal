// LatentMqa decode (prototype, branch lmqa, 21 Nov 2026; refactor/02-ops-kernels.md §2.5, P25 decode path).
//
// Multi-query attention over one shared latent row per token: H query heads, one key row of width DK (512, or 512
// latent + 64 rope = 576) per token, values = the first DV (512) columns of the same row. One kernel family for
// GLM-5.3 (glm_attn_mma), GLM-5.3-Flash (g5s_mla_mq), Hy4 (hy_lmqa, sparse + SWA) and DeepSeek V4.1 (ds_attn3).
//
// Key set of row r (the same for every head), in this order:
//   1. window part on cache A: positions lo .. pos, lo = max(0, pos - window + 1) when window > 0, else 0 .. pos when
//      the row has no list (cnt[r] < 0: dense), else none;
//   2. list part on cache B: cnt[r] keys; key j is position grp * list[r][j / grp] + j % grp (grp 1: positions or
//      compressed rows; grp 4: pooled groups, the query's partial group last). A list entry < 0 is a masked key.
// Caches A and B are paged: row of (seq, p) = bt[seq * bs + p / 32] * 32 + p % 32 (an unpaged cache is one table of
// consecutive blocks). They may be the same buffer.
//
// Split-K (flash-decoding): the key list is cut into fixed chunks of C keys (C % 16 == 0, independent of the batch
// and of the grid), one threadgroup per (chunk, group of HG heads, row). A threadgroup stages 16 keys at a time in
// threadgroup memory (each key row read from device once per head group) and runs, on 8 x 8 fp32 simdgroup matrices:
//   S [HG x 16] = Q [HG x DK] . K^T   (two dim halves on two simdgroups, summed in a fixed order: half 0 + half 1)
//   online softmax per head (fp32, precise exp, no fast math)
//   O [HG x DV] = diag(alpha) O + P [HG x 16] . V [16 x DV]   (P stays fp32: PPrec F32)
// and writes an unnormalised partial (o[DV], m, l) per (row, head, chunk). lmqa_combine merges the chunks of a
// (row, head) in chunk order, adds the sink exp(sink - M) to the denominator once, and stores the output.
//
// Exact class: bf16 inputs (and f32 queries) are widened exactly to fp32; scores, P and P.V accumulate in fp32; no
// atomics; every reduction has a fixed order. The output bits depend only on the inputs and C (not on HG, the batch,
// the grid or the run), so results are run-to-run and batch invariant for a fixed C.
#include <metal_stdlib>
using namespace metal;

struct LmqaArgs {
  int R, H;            // rows, query heads
  int S, C;            // chunks in the grid (ceil(max keys / C)), keys per chunk (multiple of 16, <= 256)
  int q_rs, q_hs;      // query element strides: row, head
  int o_rs, o_hs;      // output element strides: row, head (lmqa_combine)
  int window, grp;     // window on cache A (0: dense when no list), list group size
  int list_stride;     // list entries per row
  int bsa, bsb;        // block-table row strides of caches A and B (blocks per sequence)
  float scale;         // score scale
};

constant constexpr int LKB = 16;   // keys per block
constant constexpr int LMAXC = 256;

inline void lmqa_counts(constant LmqaArgs& a, int pos, int cnt, thread int& lo, thread int& nw, thread int& nl) {
  nl = max(cnt, 0);
  lo = 0;
  nw = 0;
  if (a.window > 0) { lo = max(0, pos - a.window + 1); nw = pos - lo + 1; }
  else if (cnt < 0) nw = pos + 1;
}

// Row index of key j as 2 * cache row + (0: A, 1: B); -1 masked.
inline int lmqa_key(constant LmqaArgs& a, int r, int seq, int j, int lo, int nw, device const int* list,
                    device const int* bta, device const int* btb) {
  if (j < nw) {
    const int p = lo + j;
    return 2 * (bta[seq * a.bsa + (p >> 5)] * 32 + (p & 31));
  }
  const int jj = j - nw, e = list[(size_t)r * a.list_stride + jj / a.grp];
  if (e < 0) return -1;
  const int p = e * a.grp + jj % a.grp;
  return 2 * (btb[seq * a.bsb + (p >> 5)] * 32 + (p & 31)) + 1;
}

// MLX steel 8 x 8 fragment layout: lane holds (row fm, columns fn, fn + 1).
inline short2 lmqa_frag(ushort lane) {
  const short qid = lane / 4;
  return short2((qid & 2) * 2 + (lane % 2) * 2, (qid & 4) + ((lane / 2) % 4));
}

// Threadgroup = HG / 2 simdgroups (16 * HG threads). grid threadgroups (S, H / HG, R). QREG: the simdgroup's query
// fragments (DK / 16 x 2 floats a lane) stay in registers instead of being re-read from device memory per key block;
// the same arithmetic, so the same bits.
template <int HG, int DK, int DV, typename QT, bool QREG>
kernel void lmqa_split(device const QT* Q [[buffer(0)]], device const bfloat* ca [[buffer(1)]],
                       device const bfloat* cb [[buffer(2)]], device const int* list [[buffer(3)]],
                       device const int* rseq [[buffer(4)]], device const int* rpos [[buffer(5)]],
                       device const int* rcnt [[buffer(6)]], device const int* bta [[buffer(7)]],
                       device const int* btb [[buffer(8)]], device float* po [[buffer(9)]],
                       device float* pml [[buffer(10)]], constant LmqaArgs& a [[buffer(11)]],
                       uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NT = 16 * HG;           // threads
  constexpr int DH = DK / 2;            // dims per S half
  constexpr int VT = DV / 32;           // O tiles per simdgroup (4 simdgroups per head tile, DV / 4 dims each)
  static_assert(HG % 8 == 0 && DK % 16 == 0 && DV % 32 == 0, "shape");
  constexpr int KS = DK + 8;            // staged row stride (bf16): +16 bytes so the 16 rows fall in different banks
  constexpr int SP = LKB + 1;           // score row stride (floats), padded for the same reason
  threadgroup uint4 ksv[LKB * KS / 8];  // 16 key rows, bf16
  threadgroup float sS[2][HG][SP];      // partial scores per dim half; sS[0] then holds P
  threadgroup float sM[HG], sL[HG], sAl[HG];
  threadgroup int krow[LMAXC];
  threadgroup const bfloat* ks = (threadgroup const bfloat*)ksv;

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
  if (tid < (uint)HG) { sM[tid] = -INFINITY; sL[tid] = 0.f; }

  const short2 fc = lmqa_frag(lane);
  const short fn = fc.x, fm = fc.y;
  // S work item of this simdgroup: tile (ht, kt), dim half hf.
  const int hf = sg & 1, st = sg >> 1, sht = st >> 1, skt = st & 1;
  // O tiles: head tile ob, dims [oq * DV / 4, +DV / 4).
  const int ob = sg / 4, oq = sg % 4;
  simdgroup_matrix<float, 8, 8> O[VT];
  for (int i = 0; i < VT; i++) O[i] = simdgroup_matrix<float, 8, 8>(0);
  device const QT* qh = Q + (size_t)r * a.q_rs + (size_t)(h0 + sht * 8 + fm) * a.q_hs + hf * DH;
  float qreg[QREG ? DH / 8 : 1][2];
  if (QREG)
    for (int i = 0; i < DH / 8; i++) { qreg[i][0] = float(qh[8 * i + fn]); qreg[i][1] = float(qh[8 * i + fn + 1]); }

  for (int base = k0; base < k1; base += LKB) {
    const int nb = min(LKB, k1 - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);  // krow ready / previous block consumed
    for (int e = tid; e < LKB * DK / 8; e += NT) {  // 16-byte loads; masked or missing keys are zero
      const int kk = e / (DK / 8), c8 = e % (DK / 8);
      const int kr = kk < nb ? krow[base - k0 + kk] : -1;
      uint4 v = uint4(0);
      if (kr >= 0) {
        device const bfloat* src = ((kr & 1) ? cb : ca) + (size_t)(kr >> 1) * DK;
        v = ((device const uint4*)src)[c8];
      }
      ksv[kk * (KS / 8) + c8] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // S partial: heads sht*8.., keys skt*8.., dims [hf * DH, +DH)
      simdgroup_matrix<float, 8, 8> acc(0), A, B;
      threadgroup const bfloat* kp0 = ks + (skt * 8 + fn) * KS + hf * DH;
      threadgroup const bfloat* kp1 = kp0 + KS;
      for (int d = 0; d < DH; d += 8) {
        if (QREG) {
          A.thread_elements()[0] = qreg[d / 8][0];
          A.thread_elements()[1] = qreg[d / 8][1];
        } else {
          A.thread_elements()[0] = float(qh[d + fn]);
          A.thread_elements()[1] = float(qh[d + fn + 1]);
        }
        B.thread_elements()[0] = float(kp0[d + fm]);
        B.thread_elements()[1] = float(kp1[d + fm]);
        simdgroup_multiply_accumulate(acc, A, B, acc);
      }
      sS[hf][sht * 8 + fm][skt * 8 + fn] = acc.thread_elements()[0];
      sS[hf][sht * 8 + fm][skt * 8 + fn + 1] = acc.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // online softmax: thread (head tid / 16, key tid % 16); a head's 16 keys are one half of a simdgroup, reduced
       // by an xor butterfly (every lane gets the same bits)
      const int h = tid >> 4, k = tid & 15;
      const bool ok = k < nb && krow[base - k0 + k] >= 0;
      const float s = ok ? (sS[0][h][k] + sS[1][h][k]) * a.scale : -INFINITY;
      float mb = s;
      for (ushort off = 8; off > 0; off >>= 1) mb = max(mb, simd_shuffle_xor(mb, off));
      const float mo = sM[h], mn = max(mo, mb);
      const float al = mn == -INFINITY ? 1.f : precise::exp(mo - mn);
      const float p = ok ? precise::exp(s - mn) : 0.f;
      sS[0][h][k] = p;
      float ps = p;
      for (ushort off = 8; off > 0; off >>= 1) ps += simd_shuffle_xor(ps, off);
      if (k == 0) { sM[h] = mn; sL[h] = sL[h] * al + ps; sAl[h] = al; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // O = diag(al) O + P . V
      const float al = sAl[ob * 8 + fm];
      simdgroup_matrix<float, 8, 8> P0, P1, V;
      threadgroup const float* pr = &sS[0][ob * 8 + fm][0];
      P0.thread_elements()[0] = pr[fn];     P0.thread_elements()[1] = pr[fn + 1];
      P1.thread_elements()[0] = pr[8 + fn]; P1.thread_elements()[1] = pr[8 + fn + 1];
      for (int i = 0; i < VT; i++) {
        const int dd = oq * (DV / 4) + i * 8;
        O[i].thread_elements()[0] *= al;
        O[i].thread_elements()[1] *= al;
        V.thread_elements()[0] = float(ks[fm * KS + dd + fn]);
        V.thread_elements()[1] = float(ks[fm * KS + dd + fn + 1]);
        simdgroup_multiply_accumulate(O[i], P0, V, O[i]);
        V.thread_elements()[0] = float(ks[(8 + fm) * KS + dd + fn]);
        V.thread_elements()[1] = float(ks[(8 + fm) * KS + dd + fn + 1]);
        simdgroup_multiply_accumulate(O[i], P1, V, O[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  {
    const int h = h0 + ob * 8 + fm;
    device float* dst = po + (((size_t)r * a.H + h) * a.S + sp) * DV + oq * (DV / 4);
    for (int i = 0; i < VT; i++) {
      dst[i * 8 + fn] = O[i].thread_elements()[0];
      dst[i * 8 + fn + 1] = O[i].thread_elements()[1];
    }
  }
  if (tid < (uint)HG) { ml[(size_t)tid * a.S * 2] = sM[tid]; ml[(size_t)tid * a.S * 2 + 1] = sL[tid]; }
}

#define LMQA_SPLIT1(hg, dk, qt, qn, qr, rn)                                                                            \
  template [[host_name("lmqa_split_h" #hg "_d" #dk "_" qn rn)]] kernel void lmqa_split<hg, dk, 512, qt, qr>(          \
      device const qt*, device const bfloat*, device const bfloat*, device const int*, device const int*,              \
      device const int*, device const int*, device const int*, device const int*, device float*, device float*,       \
      constant LmqaArgs&, uint3, uint, uint, uint);
#define LMQA_SPLIT(hg, dk, qt, qn) LMQA_SPLIT1(hg, dk, qt, qn, false, "") LMQA_SPLIT1(hg, dk, qt, qn, true, "_r")
#define LMQA_SPLIT_HG(dk, qt, qn) LMQA_SPLIT(8, dk, qt, qn) LMQA_SPLIT(16, dk, qt, qn) LMQA_SPLIT(32, dk, qt, qn) LMQA_SPLIT(64, dk, qt, qn)
LMQA_SPLIT_HG(512, bfloat, "b")
LMQA_SPLIT_HG(576, bfloat, "b")
LMQA_SPLIT_HG(512, float, "f")
LMQA_SPLIT_HG(576, float, "f")

// Merge the chunks of (row r, head h) in chunk order: M = max(sink, m_s), w_s = exp(m_s - M),
// out = sum_s w_s o_s / (exp(sink - M) + sum_s w_s l_s). Empty chunks (m = -inf) are skipped. grid (H, R) x 128.
template <int DV, typename OT, bool SINK>
kernel void lmqa_combine(device const float* po [[buffer(0)]], device const float* pml [[buffer(1)]],
                         device const float* sinks [[buffer(2)]], device OT* out [[buffer(3)]],
                         constant LmqaArgs& a [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  constexpr int NT = 128, PER = DV / NT;
  threadgroup float w[1024];
  threadgroup float wl[1024];
  threadgroup float red[4];
  const int h = tg.x, r = tg.y;
  device const float* ml = pml + ((size_t)r * a.H + h) * a.S * 2;
  float mx = -INFINITY;
  for (int s = tid; s < a.S; s += NT) mx = max(mx, ml[2 * s]);
  mx = simd_max(mx);
  if (tid % 32 == 0) red[tid / 32] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float M = SINK ? sinks[h] : -INFINITY;
  for (int i = 0; i < 4; i++) M = max(M, red[i]);  // max is exact: order-free
  for (int s = tid; s < a.S; s += NT) {
    const float m = ml[2 * s];
    const float ws = m == -INFINITY ? 0.f : precise::exp(m - M);
    w[s] = ws;
    wl[s] = ws * ml[2 * s + 1];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float den = SINK ? precise::exp(sinks[h] - M) : 0.f;
  for (int s = 0; s < a.S; s++) den += wl[s];  // fixed order (every thread the same)

  device const float* o = po + ((size_t)r * a.H + h) * a.S * DV + tid;
  float num[PER];
  for (int i = 0; i < PER; i++) num[i] = 0.f;
  for (int s = 0; s < a.S; s++) {
    const float ws = w[s];
    if (ws == 0.f) continue;
    for (int i = 0; i < PER; i++) num[i] += ws * o[(size_t)s * DV + i * NT];
  }
  device OT* dst = out + (size_t)r * a.o_rs + (size_t)h * a.o_hs + tid;
  for (int i = 0; i < PER; i++) dst[i * NT] = OT(den > 0.f ? num[i] / den : 0.f);
}
#define LMQA_COMB(ot, on, sink)                                                                                         \
  template [[host_name("lmqa_combine_" on "_s" #sink)]] kernel void lmqa_combine<512, ot, bool(sink)>(                       \
      device const float*, device const float*, device const float*, device ot*, constant LmqaArgs&, uint2, uint);
LMQA_COMB(bfloat, "b", 0)
LMQA_COMB(bfloat, "b", 1)
LMQA_COMB(float, "f", 0)
LMQA_COMB(float, "f", 1)

// Harness helper: stream a large buffer so the next measured call starts with a cold system-level cache.
kernel void lmqa_thrash(device const float4* x [[buffer(0)]], device float4* y [[buffer(1)]],
                        uint i [[thread_position_in_grid]]) {
  y[i] = x[i] * 1.0001f;
}
