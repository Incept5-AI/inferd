// DeepSeek V4.1 decode kernels (p20-ds, 21 Nov 2026). Sparse selection on the GPU: the indexer's top-k key list and the candidate
// source's block mask, replacing the host partial_sort (src/dsv41_model.h Dsv41::select) and its mid-step flushes.
//
// Same sets as the host, bit for bit:
//   * top-k: the K largest scores of keys j < nv = min(G, (pos + 1) / ratio), ties to the lower index; keys of blocks the
//     candidate mask drops count as -inf; -inf keys are never emitted. nv <= K: every key 0 .. nv-1 (as the host).
//   * candidate blocks (only when NB = ceil(G / cb) > Kb): block b's value is the max over its keys j < nv; the block
//     holding key nv-1 ranks first; the Kb best blocks (ties to the lower block) with a value > -inf are kept.
// The list is emitted in ascending key order and front-packed (count[r] entries, then -1): the order the host's sort
// produced, so every attention kernel walks the same keys in the same order.
//
// Method: one 1024-thread threadgroup per row. Scores map to order-preserving 32-bit keys (-0 folded into +0, as the
// host's float compare treats them). A 3-pass radix select (11/11/10 bits, threadgroup histograms; counts are exact,
// so the atomics' order does not matter) finds the K-th key tau and how many keys equal to tau are needed; one
// ascending pass then keeps keys > tau and the first `need` keys == tau, with threadgroup prefix sums for the output
// positions. Nothing crosses threadgroups. Built with -fno-fast-math -ffp-contract=off (no float arithmetic beyond max).
#include <metal_stdlib>
using namespace metal;

constant constexpr uint DS_NEGKEY = 0x007FFFFFu;  // the key of -inf

inline uint ds_fkey(float f) {
  if (f == 0.f) f = 0.f;  // -0 == +0 for the host's compare
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Exclusive prefix sum over the 1024 threads (32 simdgroups); total of all threads in `total`. sc: 33 uints.
inline uint ds_tg_scan(uint v, threadgroup uint* sc, uint sg, uint lane, thread uint& total) {
  const uint x = simd_prefix_exclusive_sum(v);
  if (lane == 31) sc[sg] = x + v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    const uint t = sc[lane], e = simd_prefix_exclusive_sum(t);
    sc[lane] = e;
    if (lane == 31) sc[32] = e + t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint r = x + sc[sg];
  total = sc[32];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return r;
}

// The K-th largest key of n (K <= n) and how many keys equal to it belong to the top K.
template <class KS>
inline void ds_radix_select(thread const KS& ks, int n, uint K, threadgroup atomic_uint* hist, threadgroup uint* sc,  // exact-lint: ok integer histogram counts (order-free)
                            uint tid, uint sg, uint lane, thread uint& tau, thread uint& need) {
  uint prefix = 0, pmask = 0, k = K;
  const int shifts[3] = {21, 10, 0}, bits[3] = {11, 11, 10};
  for (int ps = 0; ps < 3; ps++) {
    const uint nb = 1u << bits[ps], sh = shifts[ps];
    for (uint b = tid; b < 2048; b += 1024) atomic_store_explicit(&hist[b], 0u, memory_order_relaxed);  // exact-lint: ok integer histogram counts (order-free)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int j = tid; j < n; j += 1024) {
      const uint key = ks.key(j);
      if ((key & pmask) == prefix) atomic_fetch_add_explicit(&hist[(key >> sh) & (nb - 1)], 1u, memory_order_relaxed);  // exact-lint: ok integer histogram counts (order-free)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint u0 = 2 * tid, u1 = 2 * tid + 1;  // positions in descending digit order
    const uint h0 = u0 < nb ? atomic_load_explicit(&hist[nb - 1 - u0], memory_order_relaxed) : 0u;  // exact-lint: ok integer histogram counts (order-free)
    const uint h1 = u1 < nb ? atomic_load_explicit(&hist[nb - 1 - u1], memory_order_relaxed) : 0u;  // exact-lint: ok integer histogram counts (order-free)
    uint tot;
    const uint ex = ds_tg_scan(h0 + h1, sc, sg, lane, tot);
    if (ex < k && k <= ex + h0 + h1) {
      if (ex + h0 >= k) { sc[40] = nb - 1 - u0; sc[41] = ex; }
      else { sc[40] = nb - 1 - u1; sc[41] = ex + h0; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint d = sc[40], above = sc[41];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    k -= above;
    prefix |= d << sh;
    pmask |= (nb - 1) << sh;
  }
  tau = prefix;
  need = k;
}

struct DsSelArgs {
  int G, K, ratio, pos0;  // keys (compressed rows), keys to pick, compression ratio, first row's position
  int cb, cnb, cstride;   // candidate block size, blocks in the mask, mask row stride (bytes)
  int use_cand;           // apply the candidate mask (top-k) / blocks to keep (candidate kernel: Kb)
};

struct DsScoreKeys {
  device const float* row;
  device const uchar* cm;
  int cb, cnb;
  bool use;
  uint key(int j) const {
    if (use && j / cb < cnb && !cm[j / cb]) return DS_NEGKEY;
    return ds_fkey(row[j]);
  }
};

struct DsBlockKeys {
  device const float* row;
  int nv, cb, last;
  uint real(int b) const {
    float m = -INFINITY;
    const int j1 = min(nv, (b + 1) * cb);
    for (int j = b * cb; j < j1; j++) { const float v = row[j]; m = m < v ? v : m; }
    return ds_fkey(m);
  }
  uint key(int b) const { return b == last ? 0xFFFFFFFFu : real(b); }
};

// Top-K key lists of T rows of one sequence: grid (T), 1024 threads.
kernel void ds_topk_sel(device const float* scores [[buffer(0)]], device const uchar* cmask [[buffer(1)]],
                        device int* list [[buffer(2)]], device int* count [[buffer(3)]], constant DsSelArgs& a [[buffer(4)]],
                        uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2048];  // exact-lint: ok integer histogram counts (order-free)
  threadgroup uint sc[48];
  const int nv = min(a.G, (a.pos0 + int(t) + 1) / a.ratio), K = a.K;
  device int* o = list + (size_t)t * K;
  if (nv <= K) {
    for (int k = tid; k < K; k += 1024) o[k] = k < nv ? k : -1;
    if (tid == 0) count[t] = nv;
    return;
  }
  DsScoreKeys ks{scores + (size_t)t * a.G, cmask + (size_t)t * a.cstride, a.cb, a.cnb, a.use_cand != 0};
  uint tau, need;
  ds_radix_select(ks, nv, (uint)K, hist, sc, tid, sg, lane, tau, need);
  uint base_out = 0, base_eq = 0;
  for (int t0 = 0; t0 < nv; t0 += 1024) {
    const int j = t0 + tid;
    const uint key = j < nv ? ks.key(j) : 0u;
    const bool gt = j < nv && key > tau, eq = j < nv && key == tau;
    uint eqt, ot;
    const uint ex = ds_tg_scan(eq ? 1u : 0u, sc, sg, lane, eqt);
    const bool take = (gt || (eq && base_eq + ex < need)) && key != DS_NEGKEY;
    const uint ox = ds_tg_scan(take ? 1u : 0u, sc, sg, lane, ot);
    if (take) o[base_out + ox] = j;
    base_eq += eqt;
    base_out += ot;
  }
  for (int k = base_out + tid; k < K; k += 1024) o[k] = -1;
  if (tid == 0) count[t] = (int)base_out;
}

// Candidate-block masks of T rows (the candidate source layer), when NB > Kb (a.use_cand = Kb): grid (T), 1024 threads.
// mask row t: NB bytes at cmask + t * cstride.
kernel void ds_cand_blocks(device const float* scores [[buffer(0)]], device uchar* cmask [[buffer(1)]],
                           constant DsSelArgs& a [[buffer(2)]], uint t [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup atomic_uint hist[2048];  // exact-lint: ok integer histogram counts (order-free)
  threadgroup uint sc[48];
  const int nv = min(a.G, (a.pos0 + int(t) + 1) / a.ratio), NB = (a.G + a.cb - 1) / a.cb, Kb = a.use_cand;
  DsBlockKeys ks{scores + (size_t)t * a.G, nv, a.cb, nv > 0 ? (nv - 1) / a.cb : -1};
  device uchar* m = cmask + (size_t)t * a.cstride;
  uint tau, need;
  ds_radix_select(ks, NB, (uint)Kb, hist, sc, tid, sg, lane, tau, need);
  uint base_eq = 0;
  for (int t0 = 0; t0 < NB; t0 += 1024) {
    const int b = t0 + tid;
    const uint key = b < NB ? ks.key(b) : 0u;
    const bool gt = b < NB && key > tau, eq = b < NB && key == tau;
    uint eqt;
    const uint ex = ds_tg_scan(eq ? 1u : 0u, sc, sg, lane, eqt);
    const bool take = gt || (eq && base_eq + ex < need);
    if (b < NB) m[b] = take && ks.real(b) != DS_NEGKEY ? 1 : 0;
    base_eq += eqt;
  }
}

// ---- Greedy picks on the GPU (p20-ds step 2): argmax of each row's logits, ties to the lower id (the host's
// first-max rule). Two launches, nothing handed between threadgroups inside one: ds_argmax_part (grid (P, rows), 256
// threads) leaves each chunk's best (value, id); ds_argmax_fin (grid (rows), 32 threads) takes the best of the P.
// max with the lower-id tie rule is a total order, so the result does not depend on the reduction order.
struct DsArgmaxArgs { int V, ld, P, chunk; };
inline void ds_best(thread float& v, thread int& i, float v2, int i2) {
  if (v2 > v || (v2 == v && i2 < i)) { v = v2; i = i2; }
}
template <typename T>
kernel void ds_argmax_part(device const T* lg [[buffer(0)]], device float* pv [[buffer(1)]], device int* pi [[buffer(2)]],
                           constant DsArgmaxArgs& a [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const int r = tg.y, p = tg.x, j0 = p * a.chunk, j1 = min(a.V, j0 + a.chunk);
  device const T* x = lg + (size_t)r * a.ld;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int j = j0 + tid; j < j1; j += 256) ds_best(bv, bi, float(x[j]), j);
  for (int o = 16; o > 0; o >>= 1) ds_best(bv, bi, simd_shuffle_xor(bv, o), simd_shuffle_xor(bi, o));
  threadgroup float tv[8];
  threadgroup int ti[8];
  if (lane == 0) { tv[sg] = bv; ti[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (int s = 1; s < 8; s++) ds_best(bv, bi, tv[s], ti[s]);
    pv[(size_t)r * a.P + p] = bv;
    pi[(size_t)r * a.P + p] = bi;
  }
}
template [[host_name("ds_argmax_part_f32")]] kernel void ds_argmax_part<float>(device const float*, device float*, device int*,
    constant DsArgmaxArgs&, uint2, uint, uint, uint);
template [[host_name("ds_argmax_part_bf16")]] kernel void ds_argmax_part<bfloat>(device const bfloat*, device float*, device int*,
    constant DsArgmaxArgs&, uint2, uint, uint, uint);
kernel void ds_argmax_fin(device const float* pv [[buffer(0)]], device const int* pi [[buffer(1)]], device int* pick [[buffer(2)]],
                          constant DsArgmaxArgs& a [[buffer(3)]], uint r [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_threadgroup]]) {
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int p = lane; p < a.P; p += 32) ds_best(bv, bi, pv[(size_t)r * a.P + p], pi[(size_t)r * a.P + p]);
  for (int o = 16; o > 0; o >>= 1) ds_best(bv, bi, simd_shuffle_xor(bv, o), simd_shuffle_xor(bi, o));
  if (lane == 0) pick[r] = bi;
}

// ---- DSpark drafts behind the verify (p20-ds, DS_EARLY): right after a verify's picks, on the GPU, the number of
// drafts they accept (the host's rule: tok[1 + j] == picks[j] in order) and the next pass's block inputs (the bonus pick
// as anchor at P + acc + 1, noise after it). The host computes the same count from the same picks and checks res[0].
struct DsEarlyArgs { int k, P, W, noise; };
kernel void ds_early_accept(device const int* tok [[buffer(0)]], device const int* picks [[buffer(1)]],
                            device int* dtok [[buffer(2)]], device int* dpos [[buffer(3)]], device int* dposm1 [[buffer(4)]],
                            device int* anchor [[buffer(5)]], device int* res [[buffer(6)]],
                            constant DsEarlyArgs& a [[buffer(7)]], uint i [[thread_position_in_grid]]) {
  int acc = 0;
  while (acc < a.k && tok[acc + 1] == picks[acc]) acc++;
  const int b = picks[acc], P1 = a.P + acc + 1;
  if ((int)i < a.W) { dtok[i] = i == 0 ? b : a.noise; dpos[i] = P1 + (int)i; dposm1[i] = P1 - 1; }
  if (i == 0) { anchor[0] = b; res[0] = acc; res[1] = b; }
}

// ---- Fused hyper-connection boundary (p20-ds step 2, TF's mixSums -> prenorm shape): two launches replace
// ds_hc_mix + ds_hc_collapse + ds_rmsnorm at every sublayer.
//   ds_mhc_part: grid (S = 4H / 512, rows), 256 threads: the 24 mix dot products and the sum of squares over one
//                512-wide slice of the 4 streams -> part [rows, S, 25] (fp32, fixed order: lane-strided, simd_sum,
//                8 simdgroups summed in order).
//   ds_mhc_pre:  grid (rows), 256 threads: sums the S partials in slice order and finishes the mixes (as ds_hc_mix:
//                pre/post sigmoids, Sinkhorn on comb) -> mix_out; independently collapses the streams with the pre of
//                the PREVIOUS boundary's mixes (mix_prev; layer 0's attention: stream 0) to x (rounded to bf16, as the
//                three-kernel path stores it) and RMS-norms x with w -> y. The norm's reduction is ds_rmsnorm's.
// The collapse and norm are the old kernels' arithmetic; the mixes' summation order is new (fp32, fixed).
struct DsMhcArgs { int H, S, iters; float eps, hc_eps; int first, skip; };  // skip: bench only (1 tail, 2 collapse, 4 partial sums)
kernel void ds_mhc_part(device const bfloat* streams [[buffer(0)]], device const float* fn [[buffer(1)]],
                        device float* part [[buffer(2)]], constant DsMhcArgs& p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int K = 4 * p.H, s = tg.x, t = tg.y;
  device const bfloat* x = streams + (size_t)t * K;
  float acc[24], ss = 0.f;
  for (int j = 0; j < 24; j++) acc[j] = 0.f;
  for (int k = s * 512 + tid; k < min(K, (s + 1) * 512); k += 256) {
    const float v = float(x[k]);
    ss = fma(v, v, ss);
    for (int j = 0; j < 24; j++) acc[j] = fma(v, fn[(size_t)j * K + k], acc[j]);
  }
  threadgroup float sh[8][25];
  ss = simd_sum(ss);
  for (int j = 0; j < 24; j++) acc[j] = simd_sum(acc[j]);
  if (lane == 0) {
    sh[sg][24] = ss;
    for (int j = 0; j < 24; j++) sh[sg][j] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 25) {
    float v = 0.f;
    for (int w = 0; w < 8; w++) v += sh[w][tid];
    part[((size_t)t * p.S + s) * 25 + tid] = v;
  }
}
template <int TPG>
kernel void ds_mhc_pre(device const bfloat* streams [[buffer(0)]], device const float* part [[buffer(1)]],
                       device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                       device float* mix_out [[buffer(4)]], device const float* mix_prev [[buffer(5)]],
                       device const bfloat* w [[buffer(6)]], device bfloat* y [[buffer(7)]], constant DsMhcArgs& p [[buffer(8)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int K = 4 * p.H, H = p.H;
  threadgroup float tot[25];
  threadgroup float nrm[TPG / 32];
  threadgroup float pt[64 * 25];  // the partials, staged (S <= 64): every thread loads a few, then 25 ordered sums
  for (int i = tid; i < p.S * 25; i += TPG) pt[i] = part[(size_t)t * p.S * 25 + i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 25) {
    float v = 0.f;
    if (!(p.skip & 4)) for (int s = 0; s < p.S; s++) v += pt[s * 25 + tid];
    tot[tid] = v;
  }
  // collapse with the previous boundary's pre, then the RMS norm (ds_rmsnorm's order)
  device const bfloat* st = streams + (size_t)t * K;
  device const float* pre = mix_prev + (size_t)t * 24;
  const float p0 = pre[0], p1 = pre[1], p2 = pre[2], p3 = pre[3];
  float ss = 0.f;
  if (!(p.skip & 2))
  for (int h = tid; h < H; h += TPG) {
    const float v = p.first ? float(st[h]) : float(bfloat(p0 * float(st[h]) + p1 * float(st[H + h]) + p2 * float(st[2 * H + h]) +
                                                          p3 * float(st[3 * H + h])));
    ss += v * v;
  }
  ss = simd_sum(ss);
  if (lane == 0) nrm[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float nt = 0.f;
  for (int i = 0; i < TPG / 32; i++) nt += nrm[i];
  const float r = rsqrt(nt / H + p.eps);
  if (!(p.skip & 2))
  for (int h = tid; h < H; h += TPG) {
    const float v = p.first ? float(st[h]) : float(bfloat(p0 * float(st[h]) + p1 * float(st[H + h]) + p2 * float(st[2 * H + h]) +
                                                          p3 * float(st[3 * H + h])));
    y[(size_t)t * H + h] = bfloat(v * r * float(w[h]));
  }
  if (tid >= 32 || (p.skip & 1)) return;
  // the mixes of this boundary (ds_hc_mix's tail), one simdgroup: lane l < 8 the pre / post sigmoids, lane 4i + j < 16
  // the Sinkhorn element (i, j). Every sum reads its four terms by shuffle in ds_hc_mix's order (((a + b) + c) + d).
  const float rr = rsqrt(tot[24] / K + p.eps);
  device float* o = mix_out + (size_t)t * 24;
  if (lane < 8) {
    const float m = tot[lane] * rr * scale[lane < 4 ? 0 : 1] + base[lane];
    o[lane] = lane < 4 ? 1.f / (1.f + exp(-m)) + p.hc_eps : 2.f / (1.f + exp(-m));
  }
  const int ei = (lane & 15) >> 2, ej = lane & 3;
  const float me = tot[8 + (lane & 15)] * rr * scale[2] + base[8 + (lane & 15)];
  auto row4 = [&](float v, int i, thread float& a, thread float& b, thread float& c, thread float& d) {
    a = simd_shuffle(v, ushort(4 * i)); b = simd_shuffle(v, ushort(4 * i + 1));
    c = simd_shuffle(v, ushort(4 * i + 2)); d = simd_shuffle(v, ushort(4 * i + 3));
  };
  auto col4 = [&](float v, int j, thread float& a, thread float& b, thread float& c, thread float& d) {
    a = simd_shuffle(v, ushort(j)); b = simd_shuffle(v, ushort(4 + j));
    c = simd_shuffle(v, ushort(8 + j)); d = simd_shuffle(v, ushort(12 + j));
  };
  float a0, a1, a2, a3;
  row4(me, ei, a0, a1, a2, a3);
  const float mx = max(max(max(a0, a1), a2), a3);
  const float ev = exp(me - mx);
  row4(ev, ei, a0, a1, a2, a3);
  float cv = ev / (((a0 + a1) + a2) + a3) + p.hc_eps;
  col4(cv, ej, a0, a1, a2, a3);
  cv /= (((a0 + a1) + a2) + a3) + p.hc_eps;
  for (int it = 1; it < p.iters; it++) {
    row4(cv, ei, a0, a1, a2, a3);
    cv /= (((a0 + a1) + a2) + a3) + p.hc_eps;
    col4(cv, ej, a0, a1, a2, a3);
    cv /= (((a0 + a1) + a2) + a3) + p.hc_eps;
  }
  if (lane < 16) o[8 + lane] = cv;
}
// TPG 256: the gated order (the norm's sum as ds_rmsnorm's); 1024 (DS_MHC_WIDE, p20-ds 22 Nov): 4x the threads for the
// collapse + norm, which dominated the call on the M5 Ultra (13 of 22 us); the norm's sum is then over 32 simdgroups.
template [[host_name("ds_mhc_pre")]] kernel void ds_mhc_pre<256>(device const bfloat*, device const float*, device const float*,
    device const float*, device float*, device const float*, device const bfloat*, device bfloat*, constant DsMhcArgs&, uint, uint, uint, uint);
template [[host_name("ds_mhc_pre_w")]] kernel void ds_mhc_pre<1024>(device const bfloat*, device const float*, device const float*,
    device const float*, device float*, device const float*, device const bfloat*, device bfloat*, constant DsMhcArgs&, uint, uint, uint, uint);

// Routed combine + shared expert + hyper-connection expand in one launch (ds_moe_combine then ds_hc_expand, the same
// arithmetic: f rounded to bf16 as it was stored). grid (H, rows).
struct DsCombExpArgs { int H, k; };
kernel void ds_comb_expand(device const bfloat* routed [[buffer(0)]], device const int* inv [[buffer(1)]],
                           device const float* wts [[buffer(2)]], device const bfloat* shared [[buffer(3)]],
                           device bfloat* streams [[buffer(4)]], device const float* mixes [[buffer(5)]],
                           constant DsCombExpArgs& p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y;
  if (h >= p.H) return;
  float s = 0.f;
  for (int j = 0; j < p.k; j++) s += wts[t * p.k + j] * float(routed[(size_t)inv[t * p.k + j] * p.H + h]);
  const float fv = float(bfloat(s + float(shared[(size_t)t * p.H + h])));
  device bfloat* st = streams + (size_t)t * 4 * p.H + h;
  device const float* m = mixes + (size_t)t * 24;
  float in[4];
  for (int i = 0; i < 4; i++) in[i] = float(st[i * p.H]);
  for (int j = 0; j < 4; j++) {
    float v = m[4 + j] * fv;
    for (int i = 0; i < 4; i++) v += m[8 + 4 * i + j] * in[i];
    st[j * p.H] = bfloat(v);
  }
}

// ---- Decode row kernels (p20-ds step 3, TF's fp8_rows shape): y[z][r][n] = sum_k x[z][r][k] * W[z][n][k] for up to RT
// rows at once (weights read once for all of them), 32 bytes of weights per lane per iteration.
//   WT 0: MXFP8 (E4M3 codes, 4 per uint32, E8M0 scale per 32): one 32-group per lane-iteration; the group's products
//         are one fp32 fma chain, scaled once (2^(e-127) * 256: the code is decoded as fp16 bits, 2^-8 of its value,
//         exact) and fma'd into the lane's sum.
//   WT 1: bf16 weights, 16 per lane-iteration, one fp32 fma chain per lane.
// LPC lanes share a column (32: K long enough; 8 or 4: short K) and meet in a fixed xor butterfly; a simdgroup covers
// 32 / LPC columns, a threadgroup 8 simdgroups. Every row's bits depend only on (K, LPC): batch invariant in RT and T.
// grid (ceil(N / (8 * 32 / LPC)), ceil(T / RT), Z).
struct DsRowsArgs { int N, K, T, ldx, ldy; long xz, wz, sz, yz; };
inline float ds_bf(ushort u) { return as_type<float>(uint(u) << 16); }
inline float ds_e8m0(uchar b) { return b == 0 ? as_type<float>(0x00400000u) : as_type<float>(uint(b) << 23); }
inline float ds_e4m3h(uint b) {  // E4M3 byte -> its value / 256, exactly (fp16 with the same mantissa)
  return float(as_type<half>(ushort(((b & 0x80u) << 8) | ((b & 0x7Fu) << 7))));
}
template <int WT, int LPC, int RT, typename O>
kernel void ds_rows(device const uint* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const ushort* X [[buffer(2)]],
                    device O* Y [[buffer(3)]], constant DsRowsArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int CPS = 32 / LPC;
  const int li = lane % LPC, n = (tg.x * 8 + sg) * CPS + lane / LPC, r0 = tg.y * RT, z = tg.z;
  const int nr = min(RT, a.T - r0);
  if (n >= a.N) return;  // whole column groups leave together (LPC divides 32)
  float acc[RT];
  for (int r = 0; r < RT; r++) acc[r] = 0.f;
  device const ushort* xb = X + z * a.xz + (size_t)r0 * a.ldx;
  if (WT == 0) {
    const int nG = a.K / 32;
    device const uint4* wr = (device const uint4*)(W + z * a.wz + (size_t)n * (a.K / 4));
    device const uchar* sr = S + z * a.sz + (size_t)n * nG;
    for (int g = li; g < nG; g += LPC) {
      const uint4 c0 = wr[2 * g], c1 = wr[2 * g + 1];
      const float sc = ds_e8m0(sr[g]) * 256.f;
      float wv[32];
      const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      for (int i = 0; i < 8; i++)
        for (int b = 0; b < 4; b++) wv[4 * i + b] = ds_e4m3h((cw[i] >> (8 * b)) & 0xFFu);
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 32);
        float gs = 0.f;
        for (int q = 0; q < 4; q++) {
          const uint4 xv = xr[q];
          const uint xw[4] = {xv.x, xv.y, xv.z, xv.w};
          for (int i = 0; i < 4; i++) {
            gs = fma(wv[8 * q + 2 * i], ds_bf(ushort(xw[i] & 0xFFFFu)), gs);
            gs = fma(wv[8 * q + 2 * i + 1], ds_bf(ushort(xw[i] >> 16)), gs);
          }
        }
        acc[r] = fma(gs, sc, acc[r]);
      }
    }
  } else if (WT == 2) {  // bf16 arithmetic on MXFP8 codes of a bf16 tensor (lossless re-encode): WT 1's bits exactly
    const int nC = a.K / 16;
    device const uint4* wr = (device const uint4*)((device const uchar*)W + z * a.wz + (size_t)n * a.K);
    device const uchar* sr = S + z * a.sz + (size_t)n * (a.K / 32);
    for (int g = li; g < nC; g += LPC) {
      const uint4 c = wr[g];
      const float sc = ds_e8m0(sr[g >> 1]) * 256.f;
      const uint cw[4] = {c.x, c.y, c.z, c.w};
      float wv[16];
      for (int i = 0; i < 4; i++)
        for (int b = 0; b < 4; b++) wv[4 * i + b] = ds_e4m3h((cw[i] >> (8 * b)) & 0xFFu) * sc;
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 16);
        const uint4 x0 = xr[0], x1 = xr[1];
        const uint xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float s = acc[r];
        for (int i = 0; i < 8; i++) {
          s = fma(wv[2 * i], ds_bf(ushort(xw[i] & 0xFFFFu)), s);
          s = fma(wv[2 * i + 1], ds_bf(ushort(xw[i] >> 16)), s);
        }
        acc[r] = s;
      }
    }
  } else {
    const int nC = a.K / 16;
    device const uint4* wr = (device const uint4*)((device const ushort*)W + z * a.wz + (size_t)n * a.K);
    for (int g = li; g < nC; g += LPC) {
      const uint4 c0 = wr[2 * g], c1 = wr[2 * g + 1];
      const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 16);
        const uint4 x0 = xr[0], x1 = xr[1];
        const uint xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float s = acc[r];
        for (int i = 0; i < 8; i++) {
          s = fma(ds_bf(ushort(cw[i] & 0xFFFFu)), ds_bf(ushort(xw[i] & 0xFFFFu)), s);
          s = fma(ds_bf(ushort(cw[i] >> 16)), ds_bf(ushort(xw[i] >> 16)), s);
        }
        acc[r] = s;
      }
    }
  }
  for (int r = 0; r < RT; r++)
    for (int o = LPC / 2; o > 0; o >>= 1) acc[r] += simd_shuffle_xor(acc[r], o);
  if (li == 0)
    for (int r = 0; r < nr; r++) Y[z * a.yz + (size_t)(r0 + r) * a.ldy + n] = O(acc[r]);
}
#define DS_ROWS(wt, wn, lpc, rt, ot, on)                                                                                    \
  template [[host_name("ds_rows_" wn "_l" #lpc "_r" #rt "_" on)]] kernel void ds_rows<wt, lpc, rt, ot>(                     \
      device const uint*, device const uchar*, device const ushort*, device ot*, constant DsRowsArgs&, uint3, uint, uint);
#define DS_ROWS_R(wt, wn, lpc, ot, on) DS_ROWS(wt, wn, lpc, 1, ot, on) DS_ROWS(wt, wn, lpc, 2, ot, on) \
  DS_ROWS(wt, wn, lpc, 4, ot, on) DS_ROWS(wt, wn, lpc, 8, ot, on)
#define DS_ROWS_L(wt, wn, ot, on) DS_ROWS_R(wt, wn, 32, ot, on) DS_ROWS_R(wt, wn, 8, ot, on) DS_ROWS_R(wt, wn, 4, ot, on)
DS_ROWS_L(0, "mx8", bfloat, "b")
DS_ROWS_L(0, "mx8", float, "f")
DS_ROWS_L(1, "bf16", bfloat, "b")
DS_ROWS_L(1, "bf16", float, "f")
DS_ROWS_L(2, "m8b", bfloat, "b")

// ---- DeepSeek's QAT activation rounding (p20-ds step 4; mlx_vlm deepseek_v41/fakequant.py, the official kernel.py
// semantics). One lane per element, one simdgroup per 32-element block (FP8 and FP4-ue8m0); FP4-e4m3 blocks of 16
// are half a simdgroup. n a multiple of 32. out may be in.
//   ds_fq8:  scale 2^ceil(log2(max(amax, 1e-4) / 448)) by IEEE bits; v = clamp(x / scale, +-448) rounded to E4M3
//            (rint on the E4M3 grid, step floored at 2^-9); the fp8 round-trip kernel of fakequant.py, verbatim.
//   ds_fq4 mode 0 (indexer q/k): block 32, scale 2^ceil(log2(max(amax, 6 * 2^-126) / 6)).
//          mode 1 (compressed KV): block 16, scale = E4M3(max(amax, 6 * 2^-9) / 6) (round to nearest even).
//          v = clamp(x / scale, +-6) rounded to E2M1 {0, .5, 1, 1.5, 2, 3, 4, 6} (ties to even), times scale.
struct DsFqArgs2 { int n, mode; };
inline float ds_e4m3_round(float v) {  // |v| <= 448: nearest E4M3 value, ties to even
  const uint vb = as_type<uint>(fabs(v));
  const uint qe = (uint)max(int(vb >> 23) - 3, 118);
  const float step = as_type<float>(qe << 23);
  return rint(v / step) * step;
}
kernel void ds_fq8(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant DsFqArgs2& a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
  if ((int)i >= a.n) return;  // n % 32 == 0: whole simdgroups leave together
  const float value = float(x[i]);
  const float amax = max(simd_max(fabs(value)), 1e-4f);
  const uint bits = as_type<uint>(amax * (1.0f / 448.0f));
  const uint ex = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  const float scale = as_type<float>(ex << 23);
  const float v = clamp(value / scale, -448.0f, 448.0f);
  y[i] = bfloat(ds_e4m3_round(v) * scale);
}
// ds_fq8 that also writes the rounded values as half (yh) for ds_mm8h (kernels/model/dsv41_mma.metal): half(bf16 value),
// exact whenever the block's values lie in half's range. y may be x; yh is separate.
kernel void ds_fq8h(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant DsFqArgs2& a [[buffer(2)]],
                    device half* yh [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= a.n) return;
  const float value = float(x[i]);
  const float amax = max(simd_max(fabs(value)), 1e-4f);
  const uint bits = as_type<uint>(amax * (1.0f / 448.0f));
  const uint ex = (bits >> 23) + ((bits & 0x7fffffu) != 0);
  const float scale = as_type<float>(ex << 23);
  const float v = clamp(value / scale, -448.0f, 448.0f);
  const bfloat r = bfloat(ds_e4m3_round(v) * scale);
  y[i] = r;
  yh[i] = half(float(r));
}
inline float ds_e2m1(float v) {
  const float m = fabs(v);
  const int idx = (m > 0.25f) + (m > 1.25f) + (m > 2.5f) + (m > 5.0f) + (m >= 0.75f) + (m >= 1.75f) + (m >= 3.5f);
  const float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return v > 0.f ? lut[idx] : v < 0.f ? -lut[idx] : 0.f;
}
kernel void ds_fq4(device const bfloat* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant DsFqArgs2& a [[buffer(2)]],
                   uint i [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  if ((int)i >= a.n) return;
  const float value = float(x[i]);
  float m = fabs(value);
  if (a.mode == 1) {  // 16-element blocks: reduce within each half of the simdgroup
    for (int o = 8; o > 0; o >>= 1) m = max(m, simd_shuffle_xor(m, o));
  } else m = simd_max(m);
  float scale;
  if (a.mode == 1) {
    scale = ds_e4m3_round(max(m, 6.0f * 0x1p-9f) / 6.0f);
  } else {
    const uint bits = as_type<uint>(max(m, 6.0f * 0x1p-126f) * (1.0f / 6.0f));
    const int ex = int((bits >> 23) & 0xFFu) - 127 + ((bits & 0x7fffffu) != 0);
    scale = as_type<float>(uint(ex + 127) << 23);
  }
  y[i] = bfloat(ds_e2m1(clamp(value / scale, -6.0f, 6.0f)) * scale);
}
// QAT routed SwiGLU: a[b, i] = FP8-rounding input of the down projection = bf16(bf16(swiglu(g, u)) * w[map[b]]) (the
// reference weights the activation before the bf16 cast); the caller then runs ds_fq8 on a. grid (I, rows).
struct DsSwigluWArgs { int I; float limit; };
kernel void ds_swiglu_w(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]], device bfloat* a [[buffer(2)]],
                        device const float* w [[buffer(3)]], device const int* map [[buffer(4)]],
                        constant DsSwigluWArgs& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, r = gid.y;
  if (i >= p.I) return;
  const size_t o = (size_t)r * p.I + i;
  float g = float(gate[o]), u = float(up[o]);
  if (p.limit > 0.f) { g = min(g, p.limit); u = clamp(u, -p.limit, p.limit); }
  const float act = float(bfloat(g / (1.f + exp(-g)) * u));
  a[o] = bfloat(act * w[map[r]]);
}

struct DsIdxScoreArgs2 { int T, G, heads, Di, ratio, pos0; };
// ---- Indexer scores for decode rows (p20-ds): score[t, j] = sum_h w[t, h] * relu(<iq[t, h, :], ik[j, :]>), -inf for
// j >= (pos0 + t + 1) / ratio. 32 keys per threadgroup of 256: 8 lanes per key, 16 dims each held in registers; the
// row's queries staged once in threadgroup memory (fp32). Per head: a 16-term fma chain per lane, an xor butterfly over
// the key's 8 lanes, relu, then w[h] * that added in head order (fixed fp32 order). heads <= 32, Di == 128.
// grid (ceil(G / 32), T).
kernel void ds_index_dec(device const bfloat* iq [[buffer(0)]], device const bfloat* ik [[buffer(1)]],
                         device const float* w [[buffer(2)]], device float* scores [[buffer(3)]],
                         constant DsIdxScoreArgs2& p [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[32 * 128];
  threadgroup float ws[32];
  const int t = tg.y, H = p.heads;
  for (int i = tid; i < H * 128; i += 256) qs[i] = float(iq[(size_t)t * H * 128 + i]);
  if (tid < (uint)H) ws[tid] = w[(size_t)t * H + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int j = tg.x * 32 + tid / 8, d0 = (tid % 8) * 16;
  const int nv = min(p.G, (p.pos0 + t + 1) / p.ratio);
  float kr[16];
  const bool live = j < nv;
  if (live) {
    device const uint4* kp = (device const uint4*)(ik + (size_t)j * 128 + d0);
    const uint4 a = kp[0], b = kp[1];
    const uint u[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    for (int i = 0; i < 8; i++) {
      kr[2 * i] = as_type<float>(u[i] << 16);
      kr[2 * i + 1] = as_type<float>(u[i] & 0xFFFF0000u);
    }
  } else
    for (int i = 0; i < 16; i++) kr[i] = 0.f;
  float s = 0.f;
  for (int h = 0; h < H; h++) {
    threadgroup const float* q = qs + h * 128 + d0;
    float d = 0.f;
    for (int i = 0; i < 16; i++) d = fma(q[i], kr[i], d);
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    s = fma(max(d, 0.f), ws[h], s);
  }
  if (tid % 8 == 0 && j < p.G) scores[(size_t)t * p.G + j] = live ? s : -INFINITY;
}

// ---- DSpark (p20-ds step 5) ----
// Taps: tap[t, slot, h] = bf16(mean of the 4 streams entering the tapped layer) (fp32 sum / 4). grid (H, rows).
struct DsTapArgs { int H, slot; };
kernel void ds_tap(device const bfloat* st [[buffer(0)]], device bfloat* tap [[buffer(1)]], constant DsTapArgs& p [[buffer(2)]],
                   uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y;
  if (h >= p.H) return;
  device const bfloat* s = st + (size_t)t * 4 * p.H + h;
  const float v = (((float(s[0]) + float(s[p.H])) + float(s[2 * p.H])) + float(s[3 * p.H])) / 4.f;
  tap[((size_t)t * 3 + p.slot) * p.H + h] = bfloat(v);
}
// Markov chain over the drafter's top-64 candidates (TF's form): for i < w, z_c = logits[i, c] + <mhead[c], membed[prev]>
// (bf16 products, fp32 sum in order) for the 64 candidates c of row i; d_i = argmax z (ties to the lower id), prev = d_i
// (prev starts at the anchor). One threadgroup of 64 threads.
struct DsMarkovArgs { int V, w, R, K; };
kernel void ds_markov(device const float* lg [[buffer(0)]], device const int* cand [[buffer(1)]],
                      device const bfloat* mhead [[buffer(2)]], device const bfloat* membed [[buffer(3)]],
                      device const int* anchor [[buffer(4)]], device int* drafts [[buffer(5)]], constant DsMarkovArgs& p [[buffer(6)]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[2];
  threadgroup int bi[2];
  threadgroup int prev_s;
  if (tid == 0) prev_s = anchor[0];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = 0; i < p.w; i++) {
    const int prev = prev_s, c = cand[i * p.K + tid];
    float v = -INFINITY;
    int id = 0x7fffffff;
    if (c >= 0) {
      device const bfloat* a = mhead + (size_t)c * p.R;
      device const bfloat* b = membed + (size_t)prev * p.R;
      float z = 0.f;
      for (int k = 0; k < p.R; k++) z += float(a[k]) * float(b[k]);
      v = lg[(size_t)i * p.V + c] + z;
      id = c;
    }
    for (int o = 16; o > 0; o >>= 1) {
      const float v2 = simd_shuffle_xor(v, o);
      const int i2 = simd_shuffle_xor(id, o);
      if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
    }
    if (tid % 32 == 0) { bv[sg] = v; bi[sg] = id; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float v0 = bv[0]; int i0 = bi[0];
      if (bv[1] > v0 || (bv[1] == v0 && bi[1] < i0)) { v0 = bv[1]; i0 = bi[1]; }
      drafts[i] = i0;
      prev_s = i0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
}

// Markov chain over the WHOLE vocabulary (22 Nov: the checkpoint's rule, oMLX's and TF's since #3405; the top-64 form
// above lost ~40% of prose acceptance, results/ds-decode-2026-11-21 dr1). Row i of the chain, part 1 of 2: grid (P),
// 256 threads. prev = anchor (i = 0) or drafts[i - 1]; for every id c of this threadgroup's chunk,
// z_c = lg[i, c] + <mhead[c], membed[prev]> (one simdgroup per id: 8 bf16 a lane, simd_sum), best (z, id) with ties to
// the lower id -> pv[p], pi[p]; ds_argmax_fin then writes drafts[i]. Drafter only (never the target's output).
// fuse (DS_DSPARK_MKFUSE): row i's partials go to pv/pi + i * P, and for i > 0 every threadgroup first reduces row
// i - 1's P partials itself (the same total order as ds_argmax_fin: larger z, ties to the lower id, so the same pick
// whatever the reduction order) and threadgroup 0 writes drafts[i - 1]: one ds_argmax_fin for the last row only.
struct DsMarkovFullArgs { int V, P, chunk, row, fuse; };
kernel void ds_markov_part(device const float* lg [[buffer(0)]], device const bfloat* mhead [[buffer(1)]],
                           device const bfloat* membed [[buffer(2)]], device const int* anchor [[buffer(3)]],
                           device const int* drafts [[buffer(4)]], device float* pv [[buffer(5)]], device int* pi [[buffer(6)]],
                           constant DsMarkovFullArgs& a [[buffer(7)]], uint p [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  constexpr int R = 256;
  threadgroup float tv[8];
  threadgroup int ti[8];
  int prev;
  if (a.fuse && a.row > 0) {
    device const float* qv = pv + (size_t)(a.row - 1) * a.P;
    device const int* qi = pi + (size_t)(a.row - 1) * a.P;
    float v = -INFINITY;
    int i = 0x7fffffff;
    for (int q = (int)tid; q < a.P; q += 256) ds_best(v, i, qv[q], qi[q]);
    for (int o = 16; o > 0; o >>= 1) ds_best(v, i, simd_shuffle_xor(v, o), simd_shuffle_xor(i, o));
    if (lane == 0) { tv[sg] = v; ti[sg] = i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int s = 0; s < 8; s++) ds_best(v, i, tv[s], ti[s]);
    prev = i;
    if (p == 0 && tid == 0) ((device int*)drafts)[a.row - 1] = i;
    threadgroup_barrier(mem_flags::mem_threadgroup);  // tv/ti are reused below
  } else {
    prev = a.row == 0 ? anchor[0] : drafts[a.row - 1];
  }
  if (a.fuse) { pv += (size_t)a.row * a.P; pi += (size_t)a.row * a.P; }
  float e[8];
  {
    device const bfloat* em = membed + (size_t)prev * R + lane * 8;
    for (int k = 0; k < 8; k++) e[k] = float(em[k]);
  }
  device const float* x = lg + (size_t)a.row * a.V;
  const int j0 = (int)p * a.chunk, j1 = min(a.V, j0 + a.chunk);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int c = j0 + (int)sg; c < j1; c += 8) {
    device const bfloat* h = mhead + (size_t)c * R + lane * 8;
    float d = 0.f;
    for (int k = 0; k < 8; k++) d = fma(float(h[k]), e[k], d);
    d = simd_sum(d);
    ds_best(bv, bi, x[c] + d, c);
  }
  if (lane == 0) { tv[sg] = bv; ti[sg] = bi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    for (int s = 0; s < 8; s++) ds_best(bv, bi, tv[s], ti[s]);
    pv[p] = bv;
    pi[p] = bi;
  }
}

// Router selection in rank form (p20-ds; decodek's route_rank idea): the same picks and weights as ds_router_topk
// (score s = sqrt(softplus(l)), choice value s + bias, ties to the lower expert; weight = s / (sum of the picks' s in
// pick order + 1e-20) * route_scale), but every expert's rank is counted in parallel: expert e is pick rank(e) when
// rank(e) < k. One threadgroup of 128 per row, E <= 1024.
struct DsRouterArgs2 { int E, H, k; float route_scale; };
kernel void ds_router_rank(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                           device int* idx [[buffer(2)]], device float* wts [[buffer(3)]], constant DsRouterArgs2& p [[buffer(4)]],
                           uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float v[1024], sc[1024];
  threadgroup int pick[16];
  device const float* lr = logits + (size_t)t * p.E;
  for (int e = tid; e < p.E; e += 128) {
    const float l = lr[e], s = sqrt(l > 20.f ? l : log(1.f + exp(l)));
    sc[e] = s; v[e] = s + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < p.E; e += 128) {
    const float ve = v[e];
    int rank = 0;
    for (int j = 0; j < p.E && rank < p.k; j++) rank += (v[j] > ve || (v[j] == ve && j < e)) ? 1 : 0;
    if (rank < p.k) pick[rank] = e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float sum = 0.f;
    for (int j = 0; j < p.k; j++) sum += sc[pick[j]];
    for (int j = 0; j < p.k; j++) {
      idx[(size_t)t * p.k + j] = pick[j];
      wts[(size_t)t * p.k + j] = sc[pick[j]] / (sum + 1e-20f) * p.route_scale;
    }
  }
}

// One-row variant of ds_rows (decode at B = 1): NC columns a lane group share each x load (x is 2 bytes a value
// against MXFP8's 1, so ds_rows at one column a lane group moved twice the weights' bytes through L1). Per column the
// arithmetic and its order are ds_rows' exactly (same per-lane chains, same butterfly), so its bits equal ds_rows at
// any RT: one-row decode and multi-row verify agree bit for bit. grid (ceil(N / (8 * (32 / LPC) * NC)), 1, Z).
template <int WT, int LPC, int NC, typename O>
kernel void ds_rows1(device const uint* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const ushort* X [[buffer(2)]],
                     device O* Y [[buffer(3)]], constant DsRowsArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int CPS = 32 / LPC;
  const int li = lane % LPC, n0 = ((tg.x * 8 + sg) * CPS + lane / LPC) * NC, z = tg.z;
  if (n0 >= a.N) return;  // whole lane groups leave together
  float acc[NC];
  for (int c = 0; c < NC; c++) acc[c] = 0.f;
  device const ushort* xb = X + z * a.xz;
  if (WT == 0) {
    const int nG = a.K / 32;
    for (int g = li; g < nG; g += LPC) {
      float xf[32];
      device const uint4* xr = (device const uint4*)(xb + g * 32);
      for (int q = 0; q < 4; q++) {
        const uint4 xv = xr[q];
        const uint xw[4] = {xv.x, xv.y, xv.z, xv.w};
        for (int i = 0; i < 4; i++) { xf[8 * q + 2 * i] = ds_bf(ushort(xw[i] & 0xFFFFu)); xf[8 * q + 2 * i + 1] = ds_bf(ushort(xw[i] >> 16)); }
      }
      for (int c = 0; c < NC; c++) {
        const int n = n0 + c;
        if (n >= a.N) break;
        device const uint4* wr = (device const uint4*)(W + z * a.wz + (size_t)n * (a.K / 4));
        const uint4 c0 = wr[2 * g], c1 = wr[2 * g + 1];
        const float sc = ds_e8m0(S[z * a.sz + (size_t)n * nG + g]) * 256.f;
        const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float gs = 0.f;
        for (int i = 0; i < 8; i++)
          for (int b = 0; b < 4; b++) gs = fma(ds_e4m3h((cw[i] >> (8 * b)) & 0xFFu), xf[4 * i + b], gs);
        acc[c] = fma(gs, sc, acc[c]);
      }
    }
  } else {
    const int nC = a.K / 16;
    for (int g = li; g < nC; g += LPC) {
      device const uint4* xr = (device const uint4*)(xb + g * 16);
      const uint4 x0 = xr[0], x1 = xr[1];
      const uint xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
      for (int c = 0; c < NC; c++) {
        const int n = n0 + c;
        if (n >= a.N) break;
        device const uint4* wr = (device const uint4*)((device const ushort*)W + z * a.wz + (size_t)n * a.K);
        const uint4 c0 = wr[2 * g], c1 = wr[2 * g + 1];
        const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        float s = acc[c];
        for (int i = 0; i < 8; i++) {
          s = fma(ds_bf(ushort(cw[i] & 0xFFFFu)), ds_bf(ushort(xw[i] & 0xFFFFu)), s);
          s = fma(ds_bf(ushort(cw[i] >> 16)), ds_bf(ushort(xw[i] >> 16)), s);
        }
        acc[c] = s;
      }
    }
  }
  for (int c = 0; c < NC; c++)
    for (int o = LPC / 2; o > 0; o >>= 1) acc[c] += simd_shuffle_xor(acc[c], o);
  if (li == 0)
    for (int c = 0; c < NC && n0 + c < a.N; c++) Y[z * a.yz + n0 + c] = O(acc[c]);
}
#define DS_ROWS1(wt, wn, lpc, nc, ot, on)                                                                                  \
  template [[host_name("ds_rows1_" wn "_l" #lpc "_c" #nc "_" on)]] kernel void ds_rows1<wt, lpc, nc, ot>(                  \
      device const uint*, device const uchar*, device const ushort*, device ot*, constant DsRowsArgs&, uint3, uint, uint);
#define DS_ROWS1_L(wt, wn, nc, ot, on) DS_ROWS1(wt, wn, 32, nc, ot, on) DS_ROWS1(wt, wn, 8, nc, ot, on) DS_ROWS1(wt, wn, 4, nc, ot, on)
DS_ROWS1_L(0, "mx8", 2, bfloat, "b") DS_ROWS1_L(0, "mx8", 4, bfloat, "b") DS_ROWS1_L(0, "mx8", 2, float, "f") DS_ROWS1_L(0, "mx8", 4, float, "f")
DS_ROWS1_L(1, "bf16", 2, bfloat, "b") DS_ROWS1_L(1, "bf16", 4, bfloat, "b") DS_ROWS1_L(1, "bf16", 2, float, "f") DS_ROWS1_L(1, "bf16", 4, float, "f")

// Multi-row, multi-column variant of ds_rows (DSpark verify blocks, 2..8 rows): a lane group of LPC lanes owns NC
// columns and RT rows. Per group it decodes the NC columns' weights once (MXFP8 codes as fp16, exact) and, per row,
// loads and converts that row's x chunk once for all NC columns. Per (row, column) the arithmetic and its order are
// ds_rows' exactly (group chain over elements 0..31 / 0..15 in order, acc = fma(gs, sc, acc) over groups li, li + LPC,
// ..., the same xor butterfly), so every row's bits equal a one-row ds_rows / ds_rows1 call: verify rows == decode.
// grid (ceil(N / (8 * (32 / LPC) * NC)), ceil(T / RT), Z).
template <int WT, int LPC, int NC, int RT, typename O>
kernel void ds_rowsc(device const uint* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const ushort* X [[buffer(2)]],
                     device O* Y [[buffer(3)]], constant DsRowsArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int CPS = 32 / LPC;
  const int li = lane % LPC, n0 = ((tg.x * 8 + sg) * CPS + lane / LPC) * NC, r0 = tg.y * RT, z = tg.z;
  const int nr = min(RT, a.T - r0);
  if (n0 >= a.N) return;  // whole lane groups leave together
  const int ncl = min(NC, a.N - n0);
  float acc[RT][NC];
  for (int r = 0; r < RT; r++)
    for (int c = 0; c < NC; c++) acc[r][c] = 0.f;
  device const ushort* xb = X + z * a.xz + (size_t)r0 * a.ldx;
  if (WT == 0) {
    const int nG = a.K / 32;
    device const uint4* wr = (device const uint4*)(W + z * a.wz + (size_t)n0 * (a.K / 4));
    device const uchar* sr = S + z * a.sz + (size_t)n0 * nG;
    const int wstride = a.K / 16;  // uint4s a column
    for (int g = li; g < nG; g += LPC) {
      half wv[NC][32];
      float sc[NC];
      for (int c = 0; c < NC; c++) {
        const int cc = min(c, ncl - 1);  // a short tail group reads a valid column and drops it at the store
        const uint4 c0 = wr[cc * wstride + 2 * g], c1 = wr[cc * wstride + 2 * g + 1];
        sc[c] = ds_e8m0(sr[(size_t)cc * nG + g]) * 256.f;
        const uint cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
        for (int i = 0; i < 8; i++)
          for (int b = 0; b < 4; b++) {
            const uint e = (cw[i] >> (8 * b)) & 0xFFu;
            wv[c][4 * i + b] = as_type<half>(ushort(((e & 0x80u) << 8) | ((e & 0x7Fu) << 7)));
          }
      }
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 32);
        float xf[32];
        for (int q = 0; q < 4; q++) {
          const uint4 xv = xr[q];
          const uint xw[4] = {xv.x, xv.y, xv.z, xv.w};
          for (int i = 0; i < 4; i++) { xf[8 * q + 2 * i] = ds_bf(ushort(xw[i] & 0xFFFFu)); xf[8 * q + 2 * i + 1] = ds_bf(ushort(xw[i] >> 16)); }
        }
        for (int c = 0; c < NC; c++) {
          float gs = 0.f;
          for (int i = 0; i < 32; i++) gs = fma(float(wv[c][i]), xf[i], gs);
          acc[r][c] = fma(gs, sc[c], acc[r][c]);
        }
      }
    }
  } else if (WT == 2) {  // MXFP8 codes of a bf16 tensor, WT 1's arithmetic (see ds_rows)
    const int nC = a.K / 16;
    device const uint4* wr = (device const uint4*)((device const uchar*)W + z * a.wz + (size_t)n0 * a.K);
    device const uchar* sr = S + z * a.sz + (size_t)n0 * (a.K / 32);
    const int wstride = a.K / 16;
    for (int g = li; g < nC; g += LPC) {
      float wv[NC][16];
      for (int c = 0; c < NC; c++) {
        const int cc = min(c, ncl - 1);
        const uint4 cv = wr[cc * wstride + g];
        const float sc = ds_e8m0(sr[(size_t)cc * (a.K / 32) + (g >> 1)]) * 256.f;
        const uint cw[4] = {cv.x, cv.y, cv.z, cv.w};
        for (int i = 0; i < 4; i++)
          for (int b = 0; b < 4; b++) wv[c][4 * i + b] = ds_e4m3h((cw[i] >> (8 * b)) & 0xFFu) * sc;
      }
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 16);
        const uint4 x0 = xr[0], x1 = xr[1];
        const uint xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float xf[16];
        for (int i = 0; i < 8; i++) { xf[2 * i] = ds_bf(ushort(xw[i] & 0xFFFFu)); xf[2 * i + 1] = ds_bf(ushort(xw[i] >> 16)); }
        for (int c = 0; c < NC; c++) {
          float s = acc[r][c];
          for (int i = 0; i < 16; i++) s = fma(wv[c][i], xf[i], s);
          acc[r][c] = s;
        }
      }
    }
  } else {
    const int nC = a.K / 16;
    device const uint4* wr = (device const uint4*)((device const ushort*)W + z * a.wz + (size_t)n0 * a.K);
    const int wstride = a.K / 8;
    for (int g = li; g < nC; g += LPC) {
      uint cw[NC][8];
      for (int c = 0; c < NC; c++) {
        const int cc = min(c, ncl - 1);
        const uint4 c0 = wr[cc * wstride + 2 * g], c1 = wr[cc * wstride + 2 * g + 1];
        cw[c][0] = c0.x; cw[c][1] = c0.y; cw[c][2] = c0.z; cw[c][3] = c0.w;
        cw[c][4] = c1.x; cw[c][5] = c1.y; cw[c][6] = c1.z; cw[c][7] = c1.w;
      }
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 16);
        const uint4 x0 = xr[0], x1 = xr[1];
        const uint xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
        float xf[16];
        for (int i = 0; i < 8; i++) { xf[2 * i] = ds_bf(ushort(xw[i] & 0xFFFFu)); xf[2 * i + 1] = ds_bf(ushort(xw[i] >> 16)); }
        for (int c = 0; c < NC; c++) {
          float s = acc[r][c];
          for (int i = 0; i < 8; i++) {
            s = fma(ds_bf(ushort(cw[c][i] & 0xFFFFu)), xf[2 * i], s);
            s = fma(ds_bf(ushort(cw[c][i] >> 16)), xf[2 * i + 1], s);
          }
          acc[r][c] = s;
        }
      }
    }
  }
  for (int r = 0; r < RT; r++)
    for (int c = 0; c < NC; c++)
      for (int o = LPC / 2; o > 0; o >>= 1) acc[r][c] += simd_shuffle_xor(acc[r][c], o);
  if (li == 0)
    for (int r = 0; r < nr; r++)
      for (int c = 0; c < ncl; c++) Y[z * a.yz + (size_t)(r0 + r) * a.ldy + n0 + c] = O(acc[r][c]);
}
#define DS_ROWSC(wt, wn, lpc, nc, rt, ot, on)                                                                              \
  template [[host_name("ds_rowsc_" wn "_l" #lpc "_c" #nc "_r" #rt "_" on)]] kernel void ds_rowsc<wt, lpc, nc, rt, ot>(      \
      device const uint*, device const uchar*, device const ushort*, device ot*, constant DsRowsArgs&, uint3, uint, uint);
#define DS_ROWSC_R(wt, wn, lpc, nc, ot, on) DS_ROWSC(wt, wn, lpc, nc, 2, ot, on) DS_ROWSC(wt, wn, lpc, nc, 4, ot, on) \
  DS_ROWSC(wt, wn, lpc, nc, 6, ot, on) DS_ROWSC(wt, wn, lpc, nc, 8, ot, on)
#define DS_ROWSC_C(wt, wn, lpc, ot, on) DS_ROWSC_R(wt, wn, lpc, 2, ot, on) DS_ROWSC_R(wt, wn, lpc, 4, ot, on)
#define DS_ROWSC_L(wt, wn, ot, on) DS_ROWSC_C(wt, wn, 32, ot, on) DS_ROWSC_C(wt, wn, 8, ot, on) DS_ROWSC_C(wt, wn, 4, ot, on)
DS_ROWSC_L(0, "mx8", bfloat, "b")
DS_ROWSC_L(0, "mx8", float, "f")
DS_ROWSC_L(1, "bf16", bfloat, "b")
DS_ROWSC_L(1, "bf16", float, "f")
DS_ROWSC_L(2, "m8b", bfloat, "b")

// ds_rowsx (p20-ds, verify row cost; env DS_ROWS_X=1): ds_rowsc's MXFP8 path (wt 0) with the loops turned so each
// weight is decoded to fp32 once per lane group, not once per row: per 32-group, 4 chunks of 8 elements; per chunk the
// NC columns' 8 weights are decoded, then every row loads its 8 x values and extends its NC chains. Each (row, column)
// chain is still gs = fma(w_i, x_i, gs) over i = 0..31 in order, then acc = fma(gs, sc, acc) over the lane's groups in
// order, and the same xor butterfly: the bits equal ds_rows / ds_rows1 / ds_rowsc (float(half(e4m3)) == ds_e4m3h).
// Registers: gs + acc 2 x RT x NC, codes 8 x NC, weights 8 x NC, x 8 (ds_rowsc held 32 halves a column + 32 x floats).
template <int LPC, int NC, int RT, typename O>
kernel void ds_rowsx(device const uint* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const ushort* X [[buffer(2)]],
                     device O* Y [[buffer(3)]], constant DsRowsArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int CPS = 32 / LPC;
  const int li = lane % LPC, n0 = ((tg.x * 8 + sg) * CPS + lane / LPC) * NC, r0 = tg.y * RT, z = tg.z;
  const int nr = min(RT, a.T - r0);
  if (n0 >= a.N) return;
  const int ncl = min(NC, a.N - n0);
  float acc[RT][NC];
  for (int r = 0; r < RT; r++)
    for (int c = 0; c < NC; c++) acc[r][c] = 0.f;
  device const ushort* xb = X + z * a.xz + (size_t)r0 * a.ldx;
  const int nG = a.K / 32;
  device const uint4* wr = (device const uint4*)(W + z * a.wz + (size_t)n0 * (a.K / 4));
  device const uchar* sr = S + z * a.sz + (size_t)n0 * nG;
  const int wstride = a.K / 16;
  for (int g = li; g < nG; g += LPC) {
    uint cw[NC][8];
    float sc[NC];
    for (int c = 0; c < NC; c++) {
      const int cc = min(c, ncl - 1);
      const uint4 c0 = wr[cc * wstride + 2 * g], c1 = wr[cc * wstride + 2 * g + 1];
      sc[c] = ds_e8m0(sr[(size_t)cc * nG + g]) * 256.f;
      cw[c][0] = c0.x; cw[c][1] = c0.y; cw[c][2] = c0.z; cw[c][3] = c0.w;
      cw[c][4] = c1.x; cw[c][5] = c1.y; cw[c][6] = c1.z; cw[c][7] = c1.w;
    }
    float gs[RT][NC];
    for (int r = 0; r < RT; r++)
      for (int c = 0; c < NC; c++) gs[r][c] = 0.f;
    for (int q = 0; q < 4; q++) {  // elements 8q .. 8q+7: code words 2q, 2q+1
      float w[NC][8];
      for (int c = 0; c < NC; c++)
        for (int j = 0; j < 2; j++)
          for (int b = 0; b < 4; b++) w[c][4 * j + b] = ds_e4m3h((cw[c][2 * q + j] >> (8 * b)) & 0xFFu);
      for (int r = 0; r < RT; r++) {
        if (r >= nr) break;
        const uint4 xv = ((device const uint4*)(xb + (size_t)r * a.ldx + g * 32))[q];
        const uint xw[4] = {xv.x, xv.y, xv.z, xv.w};
        float xf[8];
        for (int i = 0; i < 4; i++) { xf[2 * i] = ds_bf(ushort(xw[i] & 0xFFFFu)); xf[2 * i + 1] = ds_bf(ushort(xw[i] >> 16)); }
        for (int c = 0; c < NC; c++)
          for (int i = 0; i < 8; i++) gs[r][c] = fma(w[c][i], xf[i], gs[r][c]);
      }
    }
    for (int r = 0; r < RT; r++)
      for (int c = 0; c < NC; c++) acc[r][c] = fma(gs[r][c], sc[c], acc[r][c]);
  }
  for (int r = 0; r < RT; r++)
    for (int c = 0; c < NC; c++)
      for (int o = LPC / 2; o > 0; o >>= 1) acc[r][c] += simd_shuffle_xor(acc[r][c], o);
  if (li == 0)
    for (int r = 0; r < nr; r++)
      for (int c = 0; c < ncl; c++) Y[z * a.yz + (size_t)(r0 + r) * a.ldy + n0 + c] = O(acc[r][c]);
}
#define DS_ROWSX(lpc, nc, rt, ot, on)                                                                                    \
  template [[host_name("ds_rowsx_mx8_l" #lpc "_c" #nc "_r" #rt "_" on)]] kernel void ds_rowsx<lpc, nc, rt, ot>(          \
      device const uint*, device const uchar*, device const ushort*, device ot*, constant DsRowsArgs&, uint3, uint, uint);
#define DS_ROWSX_R(lpc, nc, ot, on) DS_ROWSX(lpc, nc, 2, ot, on) DS_ROWSX(lpc, nc, 4, ot, on) DS_ROWSX(lpc, nc, 6, ot, on) \
  DS_ROWSX(lpc, nc, 8, ot, on)
#define DS_ROWSX_L(nc, ot, on) DS_ROWSX_R(32, nc, ot, on) DS_ROWSX_R(8, nc, ot, on) DS_ROWSX_R(4, nc, ot, on)
DS_ROWSX_L(2, bfloat, "b") DS_ROWSX_L(4, bfloat, "b") DS_ROWSX_L(2, float, "f") DS_ROWSX_L(4, float, "f")

// ds_rows with U groups' weight loads issued ahead of their arithmetic (more bytes in flight per lane: a LPC 32 column
// of K 5120 is only 5 iterations a lane). The arithmetic and its order are ds_rows' exactly (groups g = li, li + LPC,
// ... in ascending order), so the bits equal ds_rows / ds_rows1 / ds_rowsc. grid as ds_rows.
template <int WT, int LPC, int RT, int U, typename O>
kernel void ds_rowsu(device const uint* W [[buffer(0)]], device const uchar* S [[buffer(1)]], device const ushort* X [[buffer(2)]],
                     device O* Y [[buffer(3)]], constant DsRowsArgs& a [[buffer(4)]], uint3 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int CPS = 32 / LPC;
  const int li = lane % LPC, n = (tg.x * 8 + sg) * CPS + lane / LPC, r0 = tg.y * RT, z = tg.z;
  const int nr = min(RT, a.T - r0);
  if (n >= a.N) return;
  float acc[RT];
  for (int r = 0; r < RT; r++) acc[r] = 0.f;
  device const ushort* xb = X + z * a.xz + (size_t)r0 * a.ldx;
  if (WT == 0) {
    const int nG = a.K / 32;
    device const uint4* wr = (device const uint4*)(W + z * a.wz + (size_t)n * (a.K / 4));
    device const uchar* sr = S + z * a.sz + (size_t)n * nG;
    for (int g0 = li; g0 < nG; g0 += LPC * U) {
      uint4 c0[U], c1[U];
      uchar sb[U];
      for (int u = 0; u < U; u++) {
        const int g = min(g0 + u * LPC, nG - 1);
        c0[u] = wr[2 * g]; c1[u] = wr[2 * g + 1]; sb[u] = sr[g];
      }
      for (int u = 0; u < U; u++) {
        const int g = g0 + u * LPC;
        if (g >= nG) break;
        const float sc = ds_e8m0(sb[u]) * 256.f;
        float wv[32];
        const uint cw[8] = {c0[u].x, c0[u].y, c0[u].z, c0[u].w, c1[u].x, c1[u].y, c1[u].z, c1[u].w};
        for (int i = 0; i < 8; i++)
          for (int b = 0; b < 4; b++) wv[4 * i + b] = ds_e4m3h((cw[i] >> (8 * b)) & 0xFFu);
        for (int r = 0; r < RT; r++) {
          if (r >= nr) break;
          device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 32);
          float gs = 0.f;
          for (int q = 0; q < 4; q++) {
            const uint4 xv = xr[q];
            const uint xw[4] = {xv.x, xv.y, xv.z, xv.w};
            for (int i = 0; i < 4; i++) {
              gs = fma(wv[8 * q + 2 * i], ds_bf(ushort(xw[i] & 0xFFFFu)), gs);
              gs = fma(wv[8 * q + 2 * i + 1], ds_bf(ushort(xw[i] >> 16)), gs);
            }
          }
          acc[r] = fma(gs, sc, acc[r]);
        }
      }
    }
  } else {
    const int nC = a.K / 16;
    device const uint4* wr = (device const uint4*)((device const ushort*)W + z * a.wz + (size_t)n * a.K);
    for (int g0 = li; g0 < nC; g0 += LPC * U) {
      uint4 c0[U], c1[U];
      for (int u = 0; u < U; u++) {
        const int g = min(g0 + u * LPC, nC - 1);
        c0[u] = wr[2 * g]; c1[u] = wr[2 * g + 1];
      }
      for (int u = 0; u < U; u++) {
        const int g = g0 + u * LPC;
        if (g >= nC) break;
        const uint cw[8] = {c0[u].x, c0[u].y, c0[u].z, c0[u].w, c1[u].x, c1[u].y, c1[u].z, c1[u].w};
        for (int r = 0; r < RT; r++) {
          if (r >= nr) break;
          device const uint4* xr = (device const uint4*)(xb + (size_t)r * a.ldx + g * 16);
          const uint4 x0 = xr[0], x1 = xr[1];
          const uint xw[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};
          float s = acc[r];
          for (int i = 0; i < 8; i++) {
            s = fma(ds_bf(ushort(cw[i] & 0xFFFFu)), ds_bf(ushort(xw[i] & 0xFFFFu)), s);
            s = fma(ds_bf(ushort(cw[i] >> 16)), ds_bf(ushort(xw[i] >> 16)), s);
          }
          acc[r] = s;
        }
      }
    }
  }
  for (int r = 0; r < RT; r++)
    for (int o = LPC / 2; o > 0; o >>= 1) acc[r] += simd_shuffle_xor(acc[r], o);
  if (li == 0)
    for (int r = 0; r < nr; r++) Y[z * a.yz + (size_t)(r0 + r) * a.ldy + n] = O(acc[r]);
}
#define DS_ROWSU(wt, wn, lpc, rt, u, ot, on)                                                                               \
  template [[host_name("ds_rowsu" #u "_" wn "_l" #lpc "_r" #rt "_" on)]] kernel void ds_rowsu<wt, lpc, rt, u, ot>(          \
      device const uint*, device const uchar*, device const ushort*, device ot*, constant DsRowsArgs&, uint3, uint, uint);
#define DS_ROWSU_R(wt, wn, lpc, u, ot, on) DS_ROWSU(wt, wn, lpc, 1, u, ot, on) DS_ROWSU(wt, wn, lpc, 2, u, ot, on) \
  DS_ROWSU(wt, wn, lpc, 4, u, ot, on) DS_ROWSU(wt, wn, lpc, 8, u, ot, on)
#define DS_ROWSU_U(wt, wn, lpc, ot, on) DS_ROWSU_R(wt, wn, lpc, 2, ot, on) DS_ROWSU_R(wt, wn, lpc, 4, ot, on)
#define DS_ROWSU_L(wt, wn, ot, on) DS_ROWSU_U(wt, wn, 32, ot, on) DS_ROWSU_U(wt, wn, 8, ot, on) DS_ROWSU_U(wt, wn, 4, ot, on)
DS_ROWSU_L(0, "mx8", bfloat, "b")
DS_ROWSU_L(0, "mx8", float, "f")
DS_ROWSU_L(1, "bf16", bfloat, "b")
DS_ROWSU_L(1, "bf16", float, "f")

// ---- ds_gq1 (p20-ds, 22 Nov, experiment): the routed experts' mxfp4 gather GEMV with each lane owning whole 32-groups
// (one 16-byte weight load and one E8M0 scale a group and row; the group's 32 activations loaded once for the RPS rows),
// every weight load of a lane issued before its arithmetic. Per output (pair, row) the arithmetic is fixed: a group's 32
// products in index order (fma chain), times the scale, fma'd into the lane's sum over its groups g = lane, lane + 32,
// ...; then the xor butterfly. It does not depend on the number of pairs in the call or on their rows, so verify rows
// equal decode rows. Not MLX's bits (MLX splits a group across lanes). grid (N / (RPS * NSG), 1, pairs), (32, NSG).
constant float ds_e2m1_lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
template <int K, int RPS, int NSG>
kernel void ds_gq1(device const uchar* w [[buffer(0)]], device const uchar* scales [[buffer(1)]], device const ushort* x [[buffer(2)]],
                   device const uint* lhs [[buffer(3)]], device const uint* rhs [[buffer(4)]], device bfloat* y [[buffer(5)]],
                   constant int& N [[buffer(6)]], constant int& ldx [[buffer(7)]], uint3 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NG = K / 32, NI = (NG + 31) / 32;
  const int b = tg.z, row0 = (tg.x * NSG + sg) * RPS;
  device const uchar* wb = w + ((size_t)rhs[b] * N + row0) * (K / 2);
  device const uchar* sb = scales + ((size_t)rhs[b] * N + row0) * NG;
  device const ushort* xb = x + (size_t)lhs[b] * ldx;
  uint4 wv[NI][RPS];
  uchar sv[NI][RPS];
  for (int it = 0; it < NI; it++) {
    const int g = min(it * 32 + int(lane), NG - 1);
    for (int r = 0; r < RPS; r++) {
      wv[it][r] = *(device const uint4*)(wb + (size_t)r * (K / 2) + g * 16);
      sv[it][r] = sb[(size_t)r * NG + g];
    }
  }
  float acc[RPS];
  for (int r = 0; r < RPS; r++) acc[r] = 0.f;
  for (int it = 0; it < NI; it++) {
    const int g = it * 32 + int(lane);
    if (g >= NG) break;
    float xf[32];
    device const uint4* xr = (device const uint4*)(xb + g * 32);
    for (int q = 0; q < 4; q++) {
      const uint4 v = xr[q];
      const uint vv[4] = {v.x, v.y, v.z, v.w};
      for (int i = 0; i < 4; i++) { xf[8 * q + 2 * i] = ds_bf(ushort(vv[i] & 0xFFFFu)); xf[8 * q + 2 * i + 1] = ds_bf(ushort(vv[i] >> 16)); }
    }
    for (int r = 0; r < RPS; r++) {
      const uint ww[4] = {wv[it][r].x, wv[it][r].y, wv[it][r].z, wv[it][r].w};
      float d = 0.f;
      for (int i = 0; i < 4; i++)
        for (int n = 0; n < 8; n++) {
          const uint c = (ww[i] >> (4 * n)) & 0xFu;
          const float v = (c & 8u) ? -ds_e2m1_lut[c & 7u] : ds_e2m1_lut[c & 7u];
          d = fma(v, xf[8 * i + n], d);
        }
      acc[r] = fma(d, ds_e8m0(sv[it][r]), acc[r]);
    }
  }
  for (int r = 0; r < RPS; r++) {
    for (int o = 16; o > 0; o >>= 1) acc[r] += simd_shuffle_xor(acc[r], o);
    if (lane == 0) y[(size_t)b * N + row0 + r] = bfloat(acc[r]);
  }
}
#define DS_GQ1(k, rps, nsg) template [[host_name("ds_gq1_k" #k "_r" #rps "_s" #nsg)]] kernel void ds_gq1<k, rps, nsg>( \
    device const uchar*, device const uchar*, device const ushort*, device const uint*, device const uint*, device bfloat*, \
    constant int&, constant int&, uint3, uint, uint);
DS_GQ1(5120, 1, 4) DS_GQ1(5120, 2, 4) DS_GQ1(5120, 4, 2) DS_GQ1(5120, 2, 8) DS_GQ1(5120, 1, 8)
DS_GQ1(2304, 1, 4) DS_GQ1(2304, 2, 4) DS_GQ1(2304, 4, 2) DS_GQ1(2304, 2, 8) DS_GQ1(2304, 1, 8)
