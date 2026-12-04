// Hy4-flash (tencent hy_v4_flash) kernels, correctness first (branch hy4flash, 20 Nov 2026).
// Reference: transformers' modeling_hy_v4_flash.py (flash-hy4/hy4-ref, c2ec8505) run in fp32 by flash-hy4/scripts/ref_hy4.py.
// Every kernel computes in fp32. Activations between quantized linears are bf16 (what MLX's qmm takes, and Tencent's
// bf16 runtime); the residual streams, attention scores/probabilities, router, indexer and pooling stay fp32 (exact by
// default: no approximation is taken here beyond the bf16 linear inputs). Compiled without fast math (build.sh).
// Grouped by the op families of refactor/02-ops-kernels.md: hc (iHC), norm/rope, lmqa (latent MQA), sparse (indexer),
// moe, engram, head.
#include <metal_stdlib>
using namespace metal;
#include "ops/hy4_args.h"

// ---- helpers
// Affine 4-bit, group 64 (MLX layout: K/8 u32 words per row, low nibble first; bf16 scales/biases [N][K/64]).
inline float dq4(device const uint* w, device const bfloat* s, device const bfloat* b, int row, int col, int K) {
  const uint word = w[(size_t)row * (K / 8) + (col >> 3)];
  const float q = float((word >> (4 * (col & 7))) & 15u);
  const size_t gi = (size_t)row * (K / 64) + (col >> 6);
  return float(s[gi]) * q + float(b[gi]);
}
inline float sigm(float x) { return 1.f / (1.f + precise::exp(-x)); }
// Paged cache rows: 32 token rows per block; pooled groups (r = 4): 8 per block.
inline int crow(device const int* btab, int bstride, int s, int p) { return btab[s * bstride + (p >> 5)] * 32 + (p & 31); }
inline int grow(device const int* btab, int bstride, int s, int g) { return btab[s * bstride + (g >> 3)] * 8 + (g & 7); }

// Threadgroup sum of one float over 256 threads (8 simdgroups); every thread gets the total.
inline float tg_sum256(float v, threadgroup float* red, uint tid, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0;
  for (int i = 0; i < 8; i++) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- embed: X[r][i][d] = bf16(dequant(embed[tok[r]]))[d] for the 4 streams (f32 streams).
kernel void hy_embed4(device const int* tok [[buffer(0)]], device const uint* w [[buffer(1)]],
                      device const bfloat* s [[buffer(2)]], device const bfloat* b [[buffer(3)]],
                      device float* X [[buffer(4)]], constant HyEw& a [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, r = gid.y;
  if (d >= a.D || r >= a.R) return;
  const float v = float(bfloat(dq4(w, s, b, tok[r], d, a.D)));
  for (int i = 0; i < 4; i++) X[((size_t)r * 4 + i) * a.D + d] = v;
}

// ---- hc: iHC pre (HYV4FlashHyperConnection.forward / HyperHead.forward). One threadgroup (256) per row.
// mixes[j] = (flat . fn[j]) * rsqrt(mean(flat^2) + eps_norm), flat = the row's 4 streams [4D]; pre_i = sigmoid(mix_i *
// scale[0] + base_i) + eps_hc; M = 8 also gives post_i = mag * sigmoid(mix_{4+i} * scale[1] + base_{4+i}) + eps_hc.
// out[r][d] = sum_i pre_i * x_i[d] (f32).
kernel void hy_hc_pre(device const float* X [[buffer(0)]], device const float* fn [[buffer(1)]],
                      device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device float* out [[buffer(4)]], device float* post [[buffer(5)]], constant HyHc& a [[buffer(6)]],
                      uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 4 * a.D;
  device const float* x = X + (size_t)r * W;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float ss = 0;
  for (int i = tid; i < W; i += 256) {
    const float v = x[i];
    ss += v * v;
    for (int j = 0; j < a.M; j++) acc[j] += v * fn[(size_t)j * W + i];
  }
  threadgroup float red[8][9];
  threadgroup float mix[9];
  ss = simd_sum(ss);
  for (int j = 0; j < 8; j++) acc[j] = simd_sum(acc[j]);
  if (lane == 0) {
    red[sg][8] = ss;
    for (int j = 0; j < 8; j++) red[sg][j] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 9) {
    float t = 0;
    for (int k = 0; k < 8; k++) t += red[k][tid];
    mix[tid] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float rs = precise::rsqrt(mix[8] / W + a.eps_norm);
  float pre[4];
  for (int i = 0; i < 4; i++) pre[i] = sigm((mix[i] * rs) * scale[0] + base[i]) + a.eps_hc;
  if (a.M == 8 && tid < 4) post[r * 4 + tid] = a.mag * sigm((mix[4 + tid] * rs) * scale[1] + base[4 + tid]) + a.eps_hc;
  for (int d = tid; d < a.D; d += 256) {
    float o = 0;
    for (int i = 0; i < 4; i++) o += pre[i] * x[i * a.D + d];
    out[(size_t)r * a.D + d] = o;
  }
}

// iHC post: X[r][i][d] = post[r][i] * branch[r][d] + X[r][i][d] (f32). grid (D, R).
kernel void hy_hc_post(device float* X [[buffer(0)]], device const bfloat* br [[buffer(1)]],
                       device const float* post [[buffer(2)]], constant HyEw& a [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, r = gid.y;
  if (d >= a.D || r >= a.R) return;
  const float b = float(br[(size_t)r * a.D + d]);
  for (int i = 0; i < 4; i++) {
    device float* x = X + ((size_t)r * 4 + i) * a.D + d;
    *x = post[r * 4 + i] * b + *x;
  }
}

// ---- norm: RMSNorm (HYV4FlashRMSNorm in fp32): out = w * (x * rsqrt(mean(x^2) + eps)). One threadgroup (256) per row.
// a.add: x = in + in2 (the MoE's routed + shared sum before combine_output_norm).
template <typename TI, typename TW, typename TO>
kernel void hy_rmsnorm(device const TI* in [[buffer(0)]], device const TW* w [[buffer(1)]], device TO* out [[buffer(2)]],
                       constant HyNorm& a [[buffer(3)]], device const TI* in2 [[buffer(4)]],
                       uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  device const TI* x = in + (size_t)r * a.in_stride;
  device const TI* x2 = in2 + (size_t)r * a.in_stride;
  threadgroup float red[8];
  float ss = 0;
  for (int i = tid; i < a.D; i += 256) {
    const float v = a.add ? float(x[i]) + float(x2[i]) : float(x[i]);
    ss += v * v;
  }
  ss = tg_sum256(ss, red, tid, lane, sg);
  const float rs = precise::rsqrt(ss / a.D + a.eps);
  for (int i = tid; i < a.D; i += 256) {
    const float v = a.add ? float(x[i]) + float(x2[i]) : float(x[i]);
    out[(size_t)r * a.out_stride + i] = TO(float(w[i]) * (v * rs));
  }
}
#define HY_NORM(n, TI, TW, TO) \
  template [[host_name("hy_rmsnorm_" n)]] kernel void hy_rmsnorm<TI, TW, TO>(device const TI*, device const TW*, device TO*, constant HyNorm&, device const TI*, uint, uint, uint, uint);
HY_NORM("fbb", float, bfloat, bfloat)
HY_NORM("bbb", bfloat, bfloat, bfloat)
HY_NORM("fbf", float, bfloat, float)
HY_NORM("bff", bfloat, float, float)
HY_NORM("bbf", bfloat, bfloat, float)

// Interleaved RoPE on pairs (2i, 2i + 1) (apply_rotary_pos_emb: rotate_half over even/odd lanes, cos/sin repeated per
// pair): angle = pos * inv_freq[i] in fp32 (inv_freq from the host, as torch computes it).
inline float2 rope2(float x0, float x1, int pos, float inv) {
  const float ang = float(pos) * inv;
  const float c = precise::cos(ang), s = precise::sin(ang);
  return float2(x0 * c - x1 * s, x1 * c + x0 * s);
}

// ---- lmqa: latent cache write. kva [R][dl + dr] bf16 (kv_a_proj_with_mqa output): row = bf16(kv_a_layernorm(kva[:dl])),
// bf16(rope(kva[dl:])) at the row's position, into cache[crow]. One threadgroup (256) per row.
kernel void hy_kv_write(device const bfloat* kva [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                        device bfloat* cache [[buffer(2)]], device const int* rseq [[buffer(3)]],
                        device const int* rpos [[buffer(4)]], device const int* btab [[buffer(5)]],
                        device const float* inv [[buffer(6)]], constant HyMla& a [[buffer(7)]], constant HyStep& st [[buffer(8)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = a.dl + a.dr, pos = rpos[r];
  device const bfloat* x = kva + (size_t)r * W;
  device bfloat* o = cache + (size_t)crow(btab, st.bstride, rseq[r], pos) * W;
  threadgroup float red[8];
  float ss = 0;
  for (int i = tid; i < a.dl; i += 256) { const float v = float(x[i]); ss += v * v; }
  ss = tg_sum256(ss, red, tid, lane, sg);
  const float rs = precise::rsqrt(ss / a.dl + a.scale);  // a.scale carries the norm eps here
  for (int i = tid; i < a.dl; i += 256) o[i] = bfloat(float(w[i]) * (float(x[i]) * rs));
  if (tid < (uint)a.dr / 2) {
    const int i = tid;
    const float2 v = rope2(float(x[a.dl + 2 * i]), float(x[a.dl + 2 * i + 1]), pos, inv[i]);
    o[a.dl + 2 * i] = bfloat(v.x);
    o[a.dl + 2 * i + 1] = bfloat(v.y);
  }
}

// Absorbed queries: Q[r][h][c] = sum_{d < dn} kv_b[h * (dn + dv) + d][c] * q[r][h][d] (c < dl, f32), and
// Q[r][h][dl + j] = rope(q[r][h][dn + j]). q [R][H][dn + dr] bf16 (q_b_proj), kv_b affine 4-bit [H * (dn + dv)][dl].
// One threadgroup (128) per (h, r).
kernel void hy_q_absorb(device const bfloat* q [[buffer(0)]], device const uint* kw [[buffer(1)]],
                        device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                        device float* Q [[buffer(4)]], device const int* rpos [[buffer(5)]],
                        device const float* inv [[buffer(6)]], constant HyMla& a [[buffer(7)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int h = tg.x, r = tg.y, dq = a.dn + a.dr;
  device const bfloat* qh = q + ((size_t)r * a.H + h) * dq;
  device float* o = Q + ((size_t)r * a.H + h) * (a.dl + a.dr);
  threadgroup float qn[256];
  for (int i = tid; i < a.dn; i += 128) qn[i] = float(qh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv);
  for (int c = tid; c < a.dl; c += 128) {
    float acc = 0;
    for (int d = 0; d < a.dn; d++) acc += dq4(kw, ks, kb, row0 + d, c, a.dl) * qn[d];
    o[c] = acc;
  }
  if (tid < (uint)a.dr / 2) {
    const float2 v = rope2(float(qh[a.dn + 2 * tid]), float(qh[a.dn + 2 * tid + 1]), rpos[r], inv[tid]);
    o[a.dl + 2 * tid] = v.x;
    o[a.dl + 2 * tid + 1] = v.y;
  }
}

// Latent MQA with a learnable sink per head: per (h, r) the row's key set (HyMla.mode), scores = (Q . cache_row) *
// scale in fp32, softmax with the sink logit appended (sink dropped after), out = sum p_j * latent_j (f32, dl wide).
// One threadgroup (256) per (h, r). <= 2048 keys (dense only below 2048 positions; selections of 512 groups of 4).
kernel void hy_lmqa(device const float* Q [[buffer(0)]], device const bfloat* cache [[buffer(1)]],
                    device float* O [[buffer(2)]], device const float* sinks [[buffer(3)]],
                    device const int* rseq [[buffer(4)]], device const int* rpos [[buffer(5)]],
                    device const int* btab [[buffer(6)]], device const int* sel [[buffer(7)]],
                    device const int* selc [[buffer(8)]], constant HyMla& a [[buffer(9)]], constant HyStep& st [[buffer(10)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int h = tg.x, r = tg.y, W = a.dl + a.dr, s = rseq[r], pos = rpos[r];
  threadgroup float q[576];
  threadgroup float sc[4096];  // <= 2048 in normal use; 4096 for HY_FORCE_DENSE checks up to 4k
  threadgroup float red[8];
  device const float* qh = Q + ((size_t)r * a.H + h) * W;
  for (int i = tid; i < W; i += 256) q[i] = qh[i];
  // Key set: n keys, key j at position lo + j (dense / window) or 4 * sel[j / 4] + j % 4 (selection; own group last).
  int lo = 0, n = pos + 1, cnt = -1;
  if (a.mode == 1) { lo = max(0, pos - a.window + 1); n = pos - lo + 1; }
  if (a.mode == 2) {
    cnt = selc[r];
    if (cnt >= 0) n = 4 * (cnt - 1) + (pos - 4 * (pos >> 2) + 1);
  }
  device const int* sl = sel + (size_t)r * a.sel_stride;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = sg; j < n; j += 8) {
    const int p = cnt >= 0 ? 4 * sl[j >> 2] + (j & 3) : lo + j;
    device const bfloat* kr = cache + (size_t)crow(btab, st.bstride, s, p) * W;
    float d = 0;
    for (int i = lane; i < W; i += 32) d += q[i] * float(kr[i]);
    d = simd_sum(d);
    if (lane == 0) sc[j] = d * a.scale;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sink = sinks[h];
  float m = -INFINITY;
  for (int j = tid; j < n; j += 256) m = max(m, sc[j]);
  m = simd_max(m);
  if (lane == 0) red[sg] = m;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  m = sink;
  for (int i = 0; i < 8; i++) m = max(m, red[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float z = 0;
  for (int j = tid; j < n; j += 256) {
    const float e = precise::exp(sc[j] - m);
    sc[j] = e;
    z += e;
  }
  z = tg_sum256(z, red, tid, lane, sg) + precise::exp(sink - m);
  const float iz = 1.f / z;
  device float* o = O + ((size_t)r * a.H + h) * a.dl;
  for (int c = tid; c < a.dl; c += 256) {
    float acc = 0;
    for (int j = 0; j < n; j++) {
      const int p = cnt >= 0 ? 4 * sl[j >> 2] + (j & 3) : lo + j;
      acc += (sc[j] * iz) * float(cache[(size_t)crow(btab, st.bstride, s, p) * W + c]);
    }
    o[c] = acc;
  }
}

// Value un-absorb and the MLA output gate: out[r][h * dv + v] = bf16(sigmoid(gate[r][h * dv + v]) *
// sum_c kv_b[h * (dn + dv) + dn + v][c] * O[r][h][c]). One threadgroup (256) per (h, r): simdgroup per output, lanes
// over c.
kernel void hy_v_gate(device const float* O [[buffer(0)]], device const uint* kw [[buffer(1)]],
                      device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                      device const bfloat* gate [[buffer(4)]], device bfloat* out [[buffer(5)]],
                      constant HyMla& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  const int h = tg.x, r = tg.y;
  threadgroup float o[512];
  device const float* oh = O + ((size_t)r * a.H + h) * a.dl;
  for (int i = tid; i < a.dl; i += 256) o[i] = oh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv) + a.dn;
  for (int v = sg; v < a.dv; v += 8) {
    float acc = 0;
    for (int c = lane; c < a.dl; c += 32) acc += dq4(kw, ks, kb, row0 + v, c, a.dl) * o[c];
    acc = simd_sum(acc);
    if (lane == 0) {
      const size_t i = (size_t)r * a.H * a.dv + h * a.dv + v;
      out[i] = bfloat(acc * sigm(float(gate[i])));
    }
  }
}

// ---- sparse: compressed indexer (HYV4FlashCompressedIndexer).
// Token keys: tk[crow] = token_key_norm(x) (f32, 128). One threadgroup (128) per row.
template <typename TX>
kernel void hy_tk_write(device const TX* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                        device float* tk [[buffer(2)]], device const int* rseq [[buffer(3)]],
                        device const int* rpos [[buffer(4)]], device const int* btab [[buffer(5)]],
                        constant HyIdx& a [[buffer(6)]], constant HyStep& st [[buffer(7)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4];
  const float v = float(x[(size_t)r * a.Dh + tid]);
  float ss = simd_sum(v * v);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = red[0] + red[1] + red[2] + red[3];
  tk[(size_t)crow(btab, st.bstride, rseq[r], rpos[r]) * a.Dh + tid] = float(w[tid]) * (v * precise::rsqrt(ss / a.Dh + a.eps));
}

// Gated pooling of the groups completed this step (pool_groups + key_norm + the group rope at its first token):
// for sequence s, groups g in [sp0 / 4, (sp0 + sn) / 4): v_j = Wv k_j, g_j = Wg k_j + ape[j] (f32), p = softmax_j(g_j)
// per channel, pooled = key_norm(sum_j v_j p_j), trailing a.rope channels roped at position 4g (theta: inv).
// gk[grow] f32. grid (groups, S), threadgroup 128 (one channel each).
kernel void hy_pool(device const float* tk [[buffer(0)]], device const float* Wv [[buffer(1)]],
                    device const float* Wg [[buffer(2)]], device const float* ape [[buffer(3)]],
                    device const float* kn [[buffer(4)]], device float* gk [[buffer(5)]],
                    device const int* sp0 [[buffer(6)]], device const int* sn [[buffer(7)]],
                    device const int* btab [[buffer(8)]], device const float* inv [[buffer(9)]],
                    constant HyIdx& a [[buffer(10)]], constant HyStep& st [[buffer(11)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint c [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int s = tg.y, p0 = sp0[s], g = p0 / 4 + (int)tg.x;
  if (g >= (p0 + sn[s]) / 4) return;
  threadgroup float k[4][128];
  threadgroup float pn[128];
  threadgroup float red[4];
  for (int j = 0; j < 4; j++) k[j][c] = tk[(size_t)crow(btab, st.bstride, s, 4 * g + j) * 128 + c];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float v[4], gt[4];
  for (int j = 0; j < 4; j++) {
    float av = 0, ag = 0;
    for (int i = 0; i < 128; i++) {
      av += Wv[c * 128 + i] * k[j][i];
      ag += Wg[c * 128 + i] * k[j][i];
    }
    v[j] = av;
    gt[j] = ag + ape[j * 128 + c];
  }
  float m = max(max(gt[0], gt[1]), max(gt[2], gt[3]));
  float e[4], z = 0;
  for (int j = 0; j < 4; j++) { e[j] = precise::exp(gt[j] - m); z += e[j]; }
  float pooled = 0;
  for (int j = 0; j < 4; j++) pooled += v[j] * (e[j] / z);
  float ss = simd_sum(pooled * pooled);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = red[0] + red[1] + red[2] + red[3];
  pn[c] = kn[c] * (pooled * precise::rsqrt(ss / 128 + a.eps));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float out = pn[c];
  const int r0 = 128 - a.rope;
  if ((int)c >= r0) {
    const int i = ((int)c - r0) >> 1;
    const float2 rv = rope2(pn[r0 + 2 * i], pn[r0 + 2 * i + 1], 4 * g, inv[i]);
    out = ((c - r0) & 1) ? rv.y : rv.x;
  }
  gk[(size_t)grow(btab, st.bstride, s, g) * 128 + c] = out;
}

// Indexer queries: iqr[r][h][c] = q (f32), trailing a.rope channels roped at the row's position. grid (128, H, R).
template <typename TX>
kernel void hy_iq_rope(device const TX* iq [[buffer(0)]], device float* iqr [[buffer(1)]],
                       device const int* rpos [[buffer(2)]], device const float* inv [[buffer(3)]],
                       constant HyIdx& a [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const int c = gid.x, h = gid.y, r = gid.z;
  device const TX* x = iq + ((size_t)r * a.H + h) * 128;
  const int r0 = 128 - a.rope;
  float out = float(x[c]);
  if (c >= r0) {
    const int i = (c - r0) >> 1;
    const float2 rv = rope2(float(x[r0 + 2 * i]), float(x[r0 + 2 * i + 1]), rpos[r], inv[i]);
    out = ((c - r0) & 1) ? rv.y : rv.x;
  }
  iqr[((size_t)r * a.H + h) * 128 + c] = out;
}

// Group scores for row r over its closed groups g < pos / 4: sc[r][g] = sum_h w_h * relu(q_h . K_g), w_h = iw[r][h] *
// wscale. grid (G_stride, R) threads (one per group).
template <typename TW>
kernel void hy_idx_score(device const float* iqr [[buffer(0)]], device const TW* iw [[buffer(1)]],
                         device const float* gk [[buffer(2)]], device float* sc [[buffer(3)]],
                         device const int* rseq [[buffer(4)]], device const int* rpos [[buffer(5)]],
                         device const int* btab [[buffer(6)]], constant HyIdx& a [[buffer(7)]],
                         constant HyStep& st [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
  const int g = gid.x, r = gid.y;
  if (g >= rpos[r] / 4 || g >= a.G_stride) return;
  device const float* K = gk + (size_t)grow(btab, st.bstride, rseq[r], g) * 128;
  device const float* q = iqr + (size_t)r * a.H * 128;
  float tot = 0;
  for (int h = 0; h < a.H; h++) {
    float d = 0;
    for (int c = 0; c < 128; c++) d += q[h * 128 + c] * K[c];
    tot += (float(iw[(size_t)r * a.H + h]) * a.wscale) * max(d, 0.f);
  }
  sc[(size_t)r * a.G_stride + g] = tot;
}

// Group selection: for a row whose own group G = pos / 4 has more than topk closed groups before it, the topk best
// scores among g < G (ties: lowest index), front-packed ascending into sel[r][0..topk), then G; selc[r] = topk + 1.
// Otherwise selc[r] = -1 (dense: every closed group plus the own group is the whole causal prefix).
// Exact radix select over order-preserving u32 keys. One threadgroup (1024) per row.
inline uint okey(float f) {
  const uint u = as_type<uint>(f);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
inline int tg_sum1024(int v, threadgroup int* red, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int t = 0;
  for (int i = 0; i < 32; i++) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}
// Exclusive prefix over the 1024 threads (thread order).
inline int tg_excl1024(int v, threadgroup int* red, uint lane, uint sg) {
  const int incl = simd_prefix_inclusive_sum(v);
  if (lane == 31) red[sg] = incl;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int base = 0;
  for (uint i = 0; i < sg; i++) base += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return base + incl - v;
}
// kcnt[r]: the row's key count for ops::LatentMqaDecode (grp 4 over sel, own partial group last; -1 = dense).
kernel void hy_idx_top(device const float* sc [[buffer(0)]], device int* sel [[buffer(1)]], device int* selc [[buffer(2)]],
                       device const int* rpos [[buffer(3)]], constant HyIdx& a [[buffer(4)]], device int* kcnt [[buffer(5)]],
                       uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int G = rpos[r] / 4, k = a.topk;
  if (G <= k) {
    if (tid == 0) selc[r] = -1, kcnt[r] = -1;
    return;
  }
  threadgroup int red[32];
  device const float* x = sc + (size_t)r * a.G_stride;
  uint prefix = 0, mask = 0;
  int need = k;
  for (int bit = 31; bit >= 0; bit--) {
    const uint b = 1u << bit;
    int c = 0;
    for (int g = tid; g < G; g += 1024) {
      const uint key = okey(x[g]);
      c += ((key & mask) == prefix && (key & b)) ? 1 : 0;
    }
    c = tg_sum1024(c, red, lane, sg);
    if (c >= need) prefix |= b;
    else need -= c;
    mask |= b;
  }
  // prefix = the k-th largest key; take every key above it and the first `need` equal ones (lowest indices).
  const int ch = (G + 1023) / 1024, g0 = min(G, (int)tid * ch), g1 = min(G, g0 + ch);
  int ngt = 0, neq = 0;
  for (int g = g0; g < g1; g++) {
    const uint key = okey(x[g]);
    ngt += key > prefix;
    neq += key == prefix;
  }
  const int eqb = tg_excl1024(neq, red, lane, sg);
  const int take_eq = clamp(need - eqb, 0, neq);
  int w = tg_excl1024(ngt + take_eq, red, lane, sg);
  device int* o = sel + (size_t)r * a.sel_stride;
  int te = take_eq;
  for (int g = g0; g < g1; g++) {
    const uint key = okey(x[g]);
    if (key > prefix || (key == prefix && te > 0)) {
      if (key == prefix) te--;
      o[w++] = g;
    }
  }
  if (tid == 0) {
    o[k] = G;
    selc[r] = k + 1;
    kcnt[r] = 4 * k + (rpos[r] & 3) + 1;
  }
}

// ---- moe (HYV4FlashTopkRouter + HYV4FlashMoE): router logits in fp32 over a bf16 W [E][D], s = sigmoid, top-K of
// s + bias (ties: lowest index; output in descending order), weights = s / (sum + 1e-20) * scale.
// One threadgroup (256) per row; E <= 512, K <= 32.
kernel void hy_router(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device int* ridx [[buffer(3)]], device float* rw [[buffer(4)]],
                      constant HyMoe& a [[buffer(5)]], uint r [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float xs[4096];
  threadgroup float s[512], ch[512];
  threadgroup float rv[8];
  threadgroup int ri[8];
  threadgroup int pick[32];
  for (int i = tid; i < a.D; i += 256) xs[i] = float(x[(size_t)r * a.D + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = sg; e < a.E; e += 8) {
    device const bfloat* w = W + (size_t)e * a.D;
    float d = 0;
    for (int i = lane; i < a.D; i += 32) d += xs[i] * float(w[i]);
    d = simd_sum(d);
    if (lane == 0) {
      s[e] = sigm(d);
      ch[e] = s[e] + bias[e];
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0; k < a.K; k++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int e = tid; e < a.E; e += 256)
      if (ch[e] > bv || (ch[e] == bv && e < bi)) { bv = ch[e]; bi = e; }
    for (int off = 16; off > 0; off /= 2) {
      const float ov = simd_shuffle_down(bv, off);
      const int oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[sg] = bv; ri[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float v = rv[0];
      int i0 = ri[0];
      for (int j = 1; j < 8; j++)
        if (rv[j] > v || (rv[j] == v && ri[j] < i0)) { v = rv[j]; i0 = ri[j]; }
      pick[k] = i0;
      ch[i0] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    float z = 0;
    for (int k = 0; k < a.K; k++) z += s[pick[k]];
    z += 1e-20f;
    for (int k = 0; k < a.K; k++) {
      ridx[r * a.K + k] = pick[k];
      rw[r * a.K + k] = s[pick[k]] / z * a.scale;
    }
  }
}

// SwiGLU on [n][2I] gate|up rows (a.f > 0: clamp gate <= f, up in [-f, f]; the routed experts), or on separate gate and
// up buffers (stride 0: in2 = up). out bf16 [n][I] = silu(gate) * up. grid (I, n).
kernel void hy_swiglu(device const bfloat* gu [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], constant HyEw& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, r = gid.y;
  if (i >= a.D || r >= a.R) return;
  float g, u;
  if (a.stride) { g = float(gu[(size_t)r * a.stride + i]); u = float(gu[(size_t)r * a.stride + a.D + i]); }
  else { g = float(gu[(size_t)r * a.D + i]); u = float(up[(size_t)r * a.D + i]); }
  if (a.f > 0) { g = min(g, a.f); u = clamp(u, -a.f, a.f); }
  out[(size_t)r * a.D + i] = bfloat(g * sigm(g) * u);
}

// Gather rows: out[i][d] = x[rows[i]][d]. grid (D, n).
kernel void hy_gather(device const bfloat* x [[buffer(0)]], device const int* rows [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], constant HyEw& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  if ((int)gid.x >= a.D || (int)gid.y >= a.n) return;
  out[(size_t)gid.y * a.D + gid.x] = x[(size_t)rows[gid.y] * a.D + gid.x];
}
// Weighted scatter-add of one expert's rows into the f32 accumulator: acc[rows[i]][d] += w[i] * y[i][d]. grid (D, n).
kernel void hy_scatter(device const bfloat* y [[buffer(0)]], device const int* rows [[buffer(1)]],
                       device const float* w [[buffer(2)]], device float* acc [[buffer(3)]], constant HyEw& a [[buffer(4)]],
                       uint2 gid [[thread_position_in_grid]]) {
  if ((int)gid.x >= a.D || (int)gid.y >= a.n) return;
  acc[(size_t)rows[gid.y] * a.D + gid.x] += float(y[(size_t)gid.y * a.D + gid.x]) * w[gid.y];
}
kernel void hy_zero(device float* x [[buffer(0)]], constant HyEw& a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < a.n) x[i] = 0;
}
kernel void hy_f2b(device const float* x [[buffer(0)]], device bfloat* y [[buffer(1)]], constant HyEw& a [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
  if ((int)i < a.n) y[i] = bfloat(x[i]);
}

// ---- engram mixing (HYV4FlashEngramLayer.forward after the lookup). vp = value_proj(e) and kp[s] = key_projs[s](e)
// without bias (bf16, [R][D] each, planes s = 0..3 at kp + s * R * D); vb / kb biases; per row:
// main = gamma * rmsnorm(vp + vb) (no weight, eps); g_s = sigmoid(signed_sqrt((nk_s(kp_s + kb_s) . nq_s(X_s)) / sqrt(D)));
// X_s += g_s * main + scale_s * main, for rows with mask[r] != 0. One threadgroup (256) per row.
kernel void hy_engram_mix(device const bfloat* vp [[buffer(0)]], device const bfloat* vb [[buffer(1)]],
                          device const bfloat* kp [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                          device const bfloat* gamma [[buffer(4)]], device const bfloat* hsc [[buffer(5)]],
                          device const bfloat* nkw [[buffer(6)]], device const bfloat* nqw [[buffer(7)]],
                          device float* X [[buffer(8)]], device const int* mask [[buffer(9)]],
                          constant HyEngram& a [[buffer(10)]], uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  if (!mask[r]) return;
  const int D = a.D;
  threadgroup float red[8];
  threadgroup float gate[4];
  float ss = 0;
  for (int d = tid; d < D; d += 256) { const float v = float(vp[(size_t)r * D + d]) + float(vb[d]); ss += v * v; }
  ss = tg_sum256(ss, red, tid, lane, sg);
  const float rv = precise::rsqrt(ss / D + a.eps);
  for (int s = 0; s < 4; s++) {
    device const bfloat* k = kp + ((size_t)s * a.R + r) * D;
    device const float* x = X + ((size_t)r * 4 + s) * D;
    float kk = 0, qq = 0, kq = 0;
    for (int d = tid; d < D; d += 256) {
      const float kv = float(k[d]) + float(kb[s * D + d]), qv = x[d];
      kk += kv * kv;
      qq += qv * qv;
      kq += (float(nkw[s * D + d]) * kv) * (float(nqw[s * D + d]) * qv);
    }
    kk = tg_sum256(kk, red, tid, lane, sg);
    qq = tg_sum256(qq, red, tid, lane, sg);
    kq = tg_sum256(kq, red, tid, lane, sg);
    if (tid == 0) {
      const float g = kq * precise::rsqrt(kk / D + a.eps) * precise::rsqrt(qq / D + a.eps) * precise::rsqrt(float(D));
      {  // not sign(g) * r: Metal's sign() is wrong on the M6 GPU (qwen4.metal ple_gate, 2026-12-04); same value elsewhere
        const float r = precise::sqrt(max(fabs(g), 1e-6f));
        gate[s] = sigm(g < 0.f ? -r : g > 0.f ? r : 0.f);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int d = tid; d < D; d += 256) {
    const float m = float(gamma[d]) * ((float(vp[(size_t)r * D + d]) + float(vb[d])) * rv);
    for (int s = 0; s < 4; s++) X[((size_t)r * 4 + s) * D + d] += gate[s] * m + float(hsc[s * D + d]) * m;
  }
}

// ---- head: lm_head in fp32 over an f32 input (enable_lm_head_fp32): out[v] = sum_d dequant(W[v][d]) * h[r][d].
// grid (V / 8 threadgroups, R), 256 threads: one simdgroup per output row.
kernel void hy_lmhead(device const float* h [[buffer(0)]], device const uint* w [[buffer(1)]],
                      device const bfloat* s [[buffer(2)]], device const bfloat* b [[buffer(3)]],
                      device float* out [[buffer(4)]], constant HyEw& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int v = tg.x * 8 + sg, r = tg.y;
  if (v >= a.n) return;
  device const float* x = h + (size_t)r * a.D;
  float acc = 0;
  for (int d = lane; d < a.D; d += 32) acc += dq4(w, s, b, v, d, a.D) * x[d];
  acc = simd_sum(acc);
  if (lane == 0) out[(size_t)r * a.n + v] = acc;
}

// ---- decode-shaped parallel variants (same arithmetic as the single-threadgroup kernels above).
// Router logits: grid (E / 8, R), 256 threads: one simdgroup per expert, lanes over D. logits [R][E] f32.
kernel void hy_rlog(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                    device float* logits [[buffer(2)]], constant HyMoe& a [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  const int e = tg.x * 8 + sg, r = tg.y;
  if (e >= a.E) return;
  device const bfloat* w = W + (size_t)e * a.D;
  device const bfloat* xr = x + (size_t)r * a.D;
  float d = 0;
  for (int i = lane; i < a.D; i += 32) d += float(xr[i]) * float(w[i]);
  d = simd_sum(d);
  if (lane == 0) logits[(size_t)r * a.E + e] = d;
}
// Router selection from the logits (as hy_router): one threadgroup (256) per row.
kernel void hy_rsel(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                    device int* ridx [[buffer(2)]], device float* rw [[buffer(3)]], constant HyMoe& a [[buffer(4)]],
                    uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float s[512], ch[512];
  threadgroup float rv[8];
  threadgroup int ri[8];
  threadgroup int pick[32];
  for (int e = tid; e < a.E; e += 256) {
    s[e] = sigm(logits[(size_t)r * a.E + e]);
    ch[e] = s[e] + bias[e];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int k = 0; k < a.K; k++) {
    float bv = -INFINITY;
    int bi = 0x7fffffff;
    for (int e = tid; e < a.E; e += 256)
      if (ch[e] > bv || (ch[e] == bv && e < bi)) { bv = ch[e]; bi = e; }
    for (int off = 16; off > 0; off /= 2) {
      const float ov = simd_shuffle_down(bv, off);
      const int oi = simd_shuffle_down(bi, off);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { rv[sg] = bv; ri[sg] = bi; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      float v = rv[0];
      int i0 = ri[0];
      for (int j = 1; j < 8; j++)
        if (rv[j] > v || (rv[j] == v && ri[j] < i0)) { v = rv[j]; i0 = ri[j]; }
      pick[k] = i0;
      ch[i0] = -INFINITY;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (tid == 0) {
    float z = 0;
    for (int k = 0; k < a.K; k++) z += s[pick[k]];
    z += 1e-20f;
    for (int k = 0; k < a.K; k++) {
      ridx[r * a.K + k] = pick[k];
      rw[r * a.K + k] = s[pick[k]] / z * a.scale;
    }
  }
}
// iHC pre, part 1: grid (16 parts, R), 256 threads: part[r][p][0..M) partial mixes, [8] partial sum of squares over
// the p-th sixteenth of the row's 4D values.
kernel void hy_hcp_part(device const float* X [[buffer(0)]], device const float* fn [[buffer(1)]],
                        device float* part [[buffer(2)]], constant HyHc& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 4 * a.D, p = tg.x, r = tg.y, len = W / 16, i0 = p * len;
  device const float* x = X + (size_t)r * W;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float ss = 0;
  for (int i = i0 + tid; i < i0 + len; i += 256) {
    const float v = x[i];
    ss += v * v;
    for (int j = 0; j < a.M; j++) acc[j] += v * fn[(size_t)j * W + i];
  }
  threadgroup float red[8][9];
  ss = simd_sum(ss);
  for (int j = 0; j < 8; j++) acc[j] = simd_sum(acc[j]);
  if (lane == 0) {
    red[sg][8] = ss;
    for (int j = 0; j < 8; j++) red[sg][j] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 9) {
    float t = 0;
    for (int k = 0; k < 8; k++) t += red[k][tid];
    part[((size_t)r * 16 + p) * 9 + tid] = t;
  }
}
// iHC pre, part 2: one threadgroup (256) per row: sums the parts, then pre / post / collapse as hy_hc_pre.
kernel void hy_hcp_fin(device const float* X [[buffer(0)]], device const float* part [[buffer(1)]],
                       device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                       device float* out [[buffer(4)]], device float* post [[buffer(5)]], constant HyHc& a [[buffer(6)]],
                       uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int W = 4 * a.D;
  threadgroup float mix[9];
  if (tid < 9) {
    float t = 0;
    for (int p = 0; p < 16; p++) t += part[((size_t)r * 16 + p) * 9 + tid];
    mix[tid] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float* x = X + (size_t)r * W;
  const float rs = precise::rsqrt(mix[8] / W + a.eps_norm);
  float pre[4];
  for (int i = 0; i < 4; i++) pre[i] = sigm((mix[i] * rs) * scale[0] + base[i]) + a.eps_hc;
  if (a.M == 8 && tid < 4) post[r * 4 + tid] = a.mag * sigm((mix[4 + tid] * rs) * scale[1] + base[4 + tid]) + a.eps_hc;
  for (int d = tid; d < a.D; d += 256) {
    float o = 0;
    for (int i = 0; i < 4; i++) o += pre[i] * x[i * a.D + d];
    out[(size_t)r * a.D + d] = o;
  }
}
// lm_head, word-wise: one simdgroup per output row, each lane 8 values (one u32 word) at a time.
kernel void hy_lmhead2(device const float* h [[buffer(0)]], device const uint* w [[buffer(1)]],
                       device const bfloat* s [[buffer(2)]], device const bfloat* b [[buffer(3)]],
                       device float* out [[buffer(4)]], constant HyEw& a [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int v = tg.x * 8 + sg, r = tg.y;
  if (v >= a.n) return;
  device const float* x = h + (size_t)r * a.D;
  device const uint* wr = w + (size_t)v * (a.D / 8);
  float acc = 0;
  for (int wi = lane; wi < a.D / 8; wi += 32) {
    const uint word = wr[wi];
    const int g = (wi * 8) >> 6;
    const float sc = float(s[(size_t)v * (a.D / 64) + g]), bi = float(b[(size_t)v * (a.D / 64) + g]);
    for (int j = 0; j < 8; j++) acc += (sc * float((word >> (4 * j)) & 15u) + bi) * x[wi * 8 + j];
  }
  acc = simd_sum(acc);
  if (lane == 0) out[(size_t)r * a.n + v] = acc;
}

// Word-wise absorbed queries (same sums as hy_q_absorb, 8 columns per u32 read): one threadgroup (64) per (h, r);
// thread t owns columns [8t, 8t + 8) of the dl = 512 latent.
kernel void hy_q_absorb2(device const bfloat* q [[buffer(0)]], device const uint* kw [[buffer(1)]],
                         device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                         device float* Q [[buffer(4)]], device const int* rpos [[buffer(5)]],
                         device const float* inv [[buffer(6)]], constant HyMla& a [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int h = tg.x, r = tg.y, dq = a.dn + a.dr, KW = a.dl / 8, KG = a.dl / 64;
  device const bfloat* qh = q + ((size_t)r * a.H + h) * dq;
  device float* o = Q + ((size_t)r * a.H + h) * (a.dl + a.dr);
  threadgroup float qn[256];
  for (int i = tid; i < a.dn; i += 64) qn[i] = float(qh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv), g = (tid * 8) >> 6;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int d = 0; d < a.dn; d++) {
    const size_t row = (size_t)(row0 + d);
    const uint word = kw[row * KW + tid];
    const float sc = float(ks[row * KG + g]), bi = float(kb[row * KG + g]), x = qn[d];
    for (int j = 0; j < 8; j++) acc[j] += (sc * float((word >> (4 * j)) & 15u) + bi) * x;
  }
  for (int j = 0; j < 8; j++) o[tid * 8 + j] = acc[j];
  if (tid < (uint)a.dr / 2) {
    const float2 v = rope2(float(qh[a.dn + 2 * tid]), float(qh[a.dn + 2 * tid + 1]), rpos[r], inv[tid]);
    o[a.dl + 2 * tid] = v.x;
    o[a.dl + 2 * tid + 1] = v.y;
  }
}
// Word-wise value un-absorb + gate (as hy_v_gate): simdgroup per output row v, lanes over the row's 64 words.
kernel void hy_v_gate2(device const float* O [[buffer(0)]], device const uint* kw [[buffer(1)]],
                       device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                       device const bfloat* gate [[buffer(4)]], device bfloat* out [[buffer(5)]],
                       constant HyMla& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const int h = tg.x, r = tg.y, KW = a.dl / 8, KG = a.dl / 64;
  threadgroup float o[512];
  device const float* oh = O + ((size_t)r * a.H + h) * a.dl;
  for (int i = tid; i < a.dl; i += 256) o[i] = oh[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv) + a.dn;
  for (int v = sg; v < a.dv; v += 8) {
    const size_t row = (size_t)(row0 + v);
    float acc = 0;
    for (int wi = lane; wi < KW; wi += 32) {
      const uint word = kw[row * KW + wi];
      const int g = (wi * 8) >> 6;
      const float sc = float(ks[row * KG + g]), bi = float(kb[row * KG + g]);
      for (int j = 0; j < 8; j++) acc += (sc * float((word >> (4 * j)) & 15u) + bi) * o[wi * 8 + j];
    }
    acc = simd_sum(acc);
    if (lane == 0) {
      const size_t i = (size_t)r * a.H * a.dv + h * a.dv + v;
      out[i] = bfloat(acc * sigm(float(gate[i])));
    }
  }
}

// ---- MoE decode path on the GPU, no host sync (adapted from glm5flash's g5m_plan / g5m_gu / g5m_dn / g5m_comb,
// kernels/model/glm5f.metal 56c5f0f): plan the step's unique experts, then gate/up + clamped SwiGLU and down with each unique
// expert's weights read once for all of its picks, then the weighted combine. Picks q = t * K + k.
// plan: [0] nuniq, [1, 1 + U) uexp, [1 + U, 1 + 2U) ucnt, [1 + 2U, ...) upick [U][R]; U = R * K.
kernel void hy_xm_plan(device const int* idx [[buffer(0)]], device int* plan [[buffer(1)]],
                       constant HyMoe& a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup short mark[512];
  for (int i = tid; i < a.E; i += 256) mark[i] = -1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  const int U = a.R * a.K;
  device int* uexp = plan + 1;
  device int* ucnt = plan + 1 + U;
  device int* upick = plan + 1 + 2 * U;
  int c = 0;
  for (int q = 0; q < U; q++) {
    const int e = idx[q];
    int u = mark[e];
    if (u < 0) { u = c++; mark[e] = short(u); uexp[u] = e; ucnt[u] = 0; }
    upick[u * a.R + ucnt[u]++] = q;
  }
  plan[0] = c;
}
// Gate/up (4-bit, stacked [E][2I][L]: gate row n, up row I + n) for unique expert u = tg.y, column n = tg.x * 8 + sg:
// act[q][n] = bf16(silu(g) * u) with g = min(bf16(gate), lim), u = clamp(bf16(up), +-lim). x = lin [R][L] bf16.
kernel void hy_xm_gu(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                     device const uint* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* Z [[buffer(4)]],
                     device bfloat* act [[buffer(5)]], constant HyMoe& a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, n = tg.x * 8 + sg, U = a.R * a.K, K = a.D, I = a.I;
  if (u >= plan[0] || n >= I) return;
  const int e = plan[1 + u], cnt = plan[1 + U + u];
  device const int* picks = plan + 1 + 2 * U + u * a.R;
  const int words = K / 8, groups = K / 64;
  const size_t rg = (size_t)e * 2 * I + n, ru = rg + I;
  float ag[8] = {0, 0, 0, 0, 0, 0, 0, 0}, au[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k0 = lane * 8; k0 < K; k0 += 256) {
    const int gi = k0 / 64;
    const uint wg = W[rg * words + k0 / 8], wu = W[ru * words + k0 / 8];
    const float sgv = float(S[rg * groups + gi]), zg = float(Z[rg * groups + gi]);
    const float suv = float(S[ru * groups + gi]), zu = float(Z[ru * groups + gi]);
    for (int r = 0; r < cnt; r++) {
      device const bfloat* xr = x + (size_t)(picks[r] / a.K) * K + k0;
      float qg = 0, qu = 0;
      for (int i = 0; i < 8; i++) {
        const float xv = float(xr[i]);
        qg += (sgv * float((wg >> (4 * i)) & 15u) + zg) * xv;
        qu += (suv * float((wu >> (4 * i)) & 15u) + zu) * xv;
      }
      ag[r] += qg;
      au[r] += qu;
    }
  }
  for (int r = 0; r < cnt; r++) {
    const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
    if (lane == 0) {
      const float g1 = min(float(bfloat(gv)), a.limit), u1 = clamp(float(bfloat(uv)), -a.limit, a.limit);
      act[(size_t)picks[r] * I + n] = bfloat(g1 * sigm(g1) * u1);
    }
  }
}
// Down (4-bit [E][L][I]) for unique expert u: y[q][n] = bf16(sum_k W[e][n][k] act[q][k]); n < a.n (= L).
kernel void hy_xm_dn(device const bfloat* act [[buffer(0)]], device const int* plan [[buffer(1)]],
                     device const uint* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* Z [[buffer(4)]],
                     device bfloat* y [[buffer(5)]], constant HyMoe& a [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, n = tg.x * 8 + sg, U = a.R * a.K, K = a.I, N = a.n;
  if (u >= plan[0] || n >= N) return;
  const int e = plan[1 + u], cnt = plan[1 + U + u];
  device const int* picks = plan + 1 + 2 * U + u * a.R;
  const int words = K / 8, groups = K / 64;
  const size_t row = (size_t)e * N + n;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int k0 = lane * 8; k0 < K; k0 += 256) {
    const int gi = k0 / 64;
    const uint w = W[row * words + k0 / 8];
    const float s = float(S[row * groups + gi]), z = float(Z[row * groups + gi]);
    for (int r = 0; r < cnt; r++) {
      device const bfloat* xr = act + (size_t)picks[r] * K + k0;
      float q = 0;
      for (int i = 0; i < 8; i++) q += (s * float((w >> (4 * i)) & 15u) + z) * float(xr[i]);
      acc[r] += q;
    }
  }
  for (int r = 0; r < cnt; r++) {
    const float v = simd_sum(acc[r]);
    if (lane == 0) y[(size_t)picks[r] * N + n] = bfloat(v);
  }
}
// accb[t][d] = bf16(sum_k w[t][k] * y[t * K + k][d]) (f32 sum in pick order). grid (L, R).
kernel void hy_xm_comb(device const bfloat* y [[buffer(0)]], device const float* w [[buffer(1)]],
                       device bfloat* out [[buffer(2)]], constant HyMoe& a [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, t = gid.y;
  if (d >= a.n || t >= a.R) return;
  float v = 0;
  for (int k = 0; k < a.K; k++) v += float(y[((size_t)t * a.K + k) * a.n + d]) * w[(size_t)t * a.K + k];
  out[(size_t)t * a.n + d] = bfloat(v);
}

// MQA-shaped latent attention for prefill steps (same key sets and fp32 math as hy_lmqa, online softmax): one
// threadgroup (1024 = 32 simdgroups) per row; simdgroup sg handles heads sg, sg + 32, ... (HPS = H / 32 heads each).
// The softmax state is seeded with the sink (m = sink, l = 1), which equals appending the sink logit and dropping it.
// Each key row (576 bf16) is read once per head-simdgroup straight into registers, serving both the score (all 576)
// and the value (the first 512). Lane l holds elements l + 32 i.
template <int HPS>
kernel void hy_lmqa_mq(device const float* Q [[buffer(0)]], device const bfloat* cache [[buffer(1)]],
                       device float* O [[buffer(2)]], device const float* sinks [[buffer(3)]],
                       device const int* rseq [[buffer(4)]], device const int* rpos [[buffer(5)]],
                       device const int* btab [[buffer(6)]], device const int* sel [[buffer(7)]],
                       device const int* selc [[buffer(8)]], constant HyMla& a [[buffer(9)]], constant HyStep& st [[buffer(10)]],
                       uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 576, s = rseq[r], pos = rpos[r];
  int lo = 0, n = pos + 1, cnt = -1;
  if (a.mode == 1) { lo = max(0, pos - a.window + 1); n = pos - lo + 1; }
  if (a.mode == 2) {
    cnt = selc[r];
    if (cnt >= 0) n = 4 * (cnt - 1) + (pos - 4 * (pos >> 2) + 1);
  }
  device const int* sl = sel + (size_t)r * a.sel_stride;
  float q[HPS][18], o[HPS][16], m[HPS], l[HPS];
  for (int k = 0; k < HPS; k++) {
    const int h = sg + 32 * k;
    device const float* qh = Q + ((size_t)r * a.H + h) * W;
    for (int i = 0; i < 18; i++) q[k][i] = qh[lane + 32 * i];
    for (int i = 0; i < 16; i++) o[k][i] = 0;
    m[k] = sinks[h];
    l[k] = 1.f;
  }
  for (int j = 0; j < n; j++) {
    const int p = cnt >= 0 ? 4 * sl[j >> 2] + (j & 3) : lo + j;
    device const bfloat* kr = cache + (size_t)crow(btab, st.bstride, s, p) * W;
    float kv[18];
    for (int i = 0; i < 18; i++) kv[i] = float(kr[lane + 32 * i]);
    for (int k = 0; k < HPS; k++) {
      float d = 0;
      for (int i = 0; i < 18; i++) d += q[k][i] * kv[i];
      d = simd_sum(d) * a.scale;
      const float mn = max(m[k], d), c = precise::exp(m[k] - mn), e = precise::exp(d - mn);
      l[k] = l[k] * c + e;
      for (int i = 0; i < 16; i++) o[k][i] = o[k][i] * c + e * kv[i];
      m[k] = mn;
    }
  }
  for (int k = 0; k < HPS; k++) {
    const int h = sg + 32 * k;
    device float* oh = O + ((size_t)r * a.H + h) * a.dl;
    const float il = 1.f / l[k];
    for (int i = 0; i < 16; i++) oh[lane + 32 * i] = o[k][i] * il;
  }
}
#define HY_MQ(n) \
  template [[host_name("hy_lmqa_mq" #n)]] kernel void hy_lmqa_mq<n>(device const float*, device const bfloat*, device float*, device const float*, device const int*, device const int*, device const int*, device const int*, device const int*, constant HyMla&, constant HyStep&, uint, uint, uint);
HY_MQ(1)
HY_MQ(2)

// Weighted combine of expert-sorted outputs: out[t][d] = bf16(sum_k w[t][k] * y[inv[t * K + k]][d]) (the f32 sum the
// other MoE paths round once). grid (L, R).
kernel void hy_comb_sorted(device const bfloat* y [[buffer(0)]], device const float* w [[buffer(1)]],
                           device const int* inv [[buffer(2)]], device bfloat* out [[buffer(3)]],
                           constant HyMoe& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, t = gid.y;
  if (d >= a.n || t >= a.R) return;
  float v = 0;
  for (int k = 0; k < a.K; k++) v += float(y[(size_t)inv[(size_t)t * a.K + k] * a.n + d]) * w[(size_t)t * a.K + k];
  out[(size_t)t * a.n + d] = bfloat(v);
}

// Row-blocked absorb / un-absorb for prefill steps: 8 rows per threadgroup, each kv_b word decoded once for all 8
// (same per-row sums as hy_q_absorb2 / hy_v_gate2). grid (H, ceil(R / 8)).
kernel void hy_q_absorb8(device const bfloat* q [[buffer(0)]], device const uint* kw [[buffer(1)]],
                         device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                         device float* Q [[buffer(4)]], device const int* rpos [[buffer(5)]],
                         device const float* inv [[buffer(6)]], constant HyMla& a [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int h = tg.x, r0 = tg.y * 8, nr = min(8, a.R - r0), dq = a.dn + a.dr, KW = a.dl / 8, KG = a.dl / 64;
  threadgroup float qn[8][192];
  for (int i = tid; i < 8 * a.dn; i += 64) {
    const int rr = i / a.dn, d = i % a.dn;
    qn[rr][d] = rr < nr ? float(q[((size_t)(r0 + rr) * a.H + h) * dq + d]) : 0.f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv), g = (tid * 8) >> 6;
  float acc[8][8];
  for (int rr = 0; rr < 8; rr++) for (int j = 0; j < 8; j++) acc[rr][j] = 0;
  for (int d = 0; d < a.dn; d++) {
    const size_t row = (size_t)(row0 + d);
    const uint word = kw[row * KW + tid];
    const float sc = float(ks[row * KG + g]), bi = float(kb[row * KG + g]);
    float w[8];
    for (int j = 0; j < 8; j++) w[j] = sc * float((word >> (4 * j)) & 15u) + bi;
    for (int rr = 0; rr < 8; rr++) {
      const float x = qn[rr][d];
      for (int j = 0; j < 8; j++) acc[rr][j] += w[j] * x;
    }
  }
  for (int rr = 0; rr < nr; rr++) {
    device float* o = Q + ((size_t)(r0 + rr) * a.H + h) * (a.dl + a.dr);
    for (int j = 0; j < 8; j++) o[tid * 8 + j] = acc[rr][j];
    if (tid < (uint)a.dr / 2) {
      device const bfloat* qh = q + ((size_t)(r0 + rr) * a.H + h) * dq;
      const float2 v = rope2(float(qh[a.dn + 2 * tid]), float(qh[a.dn + 2 * tid + 1]), rpos[r0 + rr], inv[tid]);
      o[a.dl + 2 * tid] = v.x;
      o[a.dl + 2 * tid + 1] = v.y;
    }
  }
}
kernel void hy_v_gate8(device const float* O [[buffer(0)]], device const uint* kw [[buffer(1)]],
                       device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                       device const bfloat* gate [[buffer(4)]], device bfloat* out [[buffer(5)]],
                       constant HyMla& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const int h = tg.x, r0 = tg.y * 8, nr = min(8, a.R - r0), KW = a.dl / 8, KG = a.dl / 64;
  threadgroup float o[8][512];
  for (int i = tid; i < 8 * a.dl; i += 256) {
    const int rr = i / a.dl, c = i % a.dl;
    o[rr][c] = rr < nr ? O[((size_t)(r0 + rr) * a.H + h) * a.dl + c] : 0.f;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv) + a.dn;
  for (int v = sg; v < a.dv; v += 8) {
    const size_t row = (size_t)(row0 + v);
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int wi = lane; wi < KW; wi += 32) {
      const uint word = kw[row * KW + wi];
      const int g = (wi * 8) >> 6;
      const float sc = float(ks[row * KG + g]), bi = float(kb[row * KG + g]);
      float w[8];
      for (int j = 0; j < 8; j++) w[j] = sc * float((word >> (4 * j)) & 15u) + bi;
      for (int rr = 0; rr < 8; rr++) {
        float t = 0;
        for (int j = 0; j < 8; j++) t += w[j] * o[rr][wi * 8 + j];
        acc[rr] += t;
      }
    }
    for (int rr = 0; rr < nr; rr++) {
      const float s = simd_sum(acc[rr]);
      if (lane == 0) {
        const size_t i = (size_t)(r0 + rr) * a.H * a.dv + h * a.dv + v;
        out[i] = bfloat(s * sigm(float(gate[i])));
      }
    }
  }
}

// ---- Fused iHC for decode-shaped steps (hy4-decode, 21 Nov): the same arithmetic as the unfused kernels, in fewer launches.
// hy_hcp_part_post: the previous sublayer's hc_post (X[r][i][d] = post[r][i] * br[r][d] + X[r][i][d], written back)
// applied to this threadgroup's slice, then hy_hcp_part's partials over the updated values. Each X element belongs to
// exactly one threadgroup, so the update and its read stay inside one threadgroup. grid (16, R), 256 threads.
kernel void hy_hcp_part_post(device float* X [[buffer(0)]], device const float* fn [[buffer(1)]],
                             device float* part [[buffer(2)]], constant HyHc& a [[buffer(3)]],
                             device const bfloat* br [[buffer(4)]], device const float* postc [[buffer(5)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 4 * a.D, p = tg.x, r = tg.y, len = W / 16, i0 = p * len;
  device float* x = X + (size_t)r * W;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  float ss = 0;
  for (int i = i0 + tid; i < i0 + len; i += 256) {
    const int s = i / a.D, d = i - s * a.D;
    const float b = float(br[(size_t)r * a.D + d]);
    const float v = postc[r * 4 + s] * b + x[i];
    x[i] = v;
    ss += v * v;
    for (int j = 0; j < a.M; j++) acc[j] += v * fn[(size_t)j * W + i];
  }
  threadgroup float red[8][9];
  ss = simd_sum(ss);
  for (int j = 0; j < 8; j++) acc[j] = simd_sum(acc[j]);
  if (lane == 0) {
    red[sg][8] = ss;
    for (int j = 0; j < 8; j++) red[sg][j] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 9) {
    float t = 0;
    for (int k = 0; k < 8; k++) t += red[k][tid];
    part[((size_t)r * 16 + p) * 9 + tid] = t;
  }
}
// hy_hcp_fin_norm: hy_hcp_fin, then the RMSNorm that follows it (hy_rmsnorm "fbb": the same per-thread order of the
// sum of squares, so the same bits) straight to bf16 xn; the f32 collapse is not written. D <= 4096.
kernel void hy_hcp_fin_norm(device const float* X [[buffer(0)]], device const float* part [[buffer(1)]],
                            device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                            device bfloat* out [[buffer(4)]], device float* post [[buffer(5)]], constant HyHc& a [[buffer(6)]],
                            device const bfloat* nw [[buffer(7)]], uint r [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 4 * a.D;
  threadgroup float mix[9];
  threadgroup float red[8];
  if (tid < 9) {
    float t = 0;
    for (int p = 0; p < 16; p++) t += part[((size_t)r * 16 + p) * 9 + tid];
    mix[tid] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float* x = X + (size_t)r * W;
  const float rs = precise::rsqrt(mix[8] / W + a.eps_norm);
  float pre[4];
  for (int i = 0; i < 4; i++) pre[i] = sigm((mix[i] * rs) * scale[0] + base[i]) + a.eps_hc;
  if (a.M == 8 && tid < 4) post[r * 4 + tid] = a.mag * sigm((mix[4 + tid] * rs) * scale[1] + base[4 + tid]) + a.eps_hc;
  float ov[16];
  float ss = 0;
  for (int k = 0, d = tid; d < a.D; d += 256, k++) {
    float o = 0;
    for (int i = 0; i < 4; i++) o += pre[i] * x[i * a.D + d];
    ov[k] = o;
    ss += o * o;
  }
  ss = tg_sum256(ss, red, tid, lane, sg);
  const float rn = precise::rsqrt(ss / a.D + a.pad2);  // pad2: the RMSNorm's eps
  for (int k = 0, d = tid; d < a.D; d += 256, k++) out[(size_t)r * a.D + d] = bfloat(float(nw[d]) * (ov[k] * rn));
}

// hy_q_absorb4: hy_q_absorb2 with the 192-row nope reduction split over 4 groups of 64 threads (48 rows each), the four
// partials added in group order (fixed): 4x the threads per (head, row) for decode-sized steps. Same products; another
// fixed summation order (exact class). grid (H, R), 256 threads. Requires dl == 512 and dn % 4 == 0.
kernel void hy_q_absorb4(device const bfloat* q [[buffer(0)]], device const uint* kw [[buffer(1)]],
                         device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                         device float* Q [[buffer(4)]], device const int* rpos [[buffer(5)]],
                         device const float* inv [[buffer(6)]], constant HyMla& a [[buffer(7)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int h = tg.x, r = tg.y, dq = a.dn + a.dr, KW = a.dl / 8, KG = a.dl / 64;
  const int t = tid & 63, part = tid >> 6, per = a.dn / 4;
  device const bfloat* qh = q + ((size_t)r * a.H + h) * dq;
  device float* o = Q + ((size_t)r * a.H + h) * (a.dl + a.dr);
  threadgroup float qn[256];
  threadgroup float red[3][512];
  for (int i = tid; i < a.dn; i += 256) qn[i] = float(qh[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int row0 = h * (a.dn + a.dv), g = (t * 8) >> 6;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  for (int d = part * per; d < (part + 1) * per; d++) {
    const size_t row = (size_t)(row0 + d);
    const uint word = kw[row * KW + t];
    const float sc = float(ks[row * KG + g]), bi = float(kb[row * KG + g]), x = qn[d];
    for (int j = 0; j < 8; j++) acc[j] += (sc * float((word >> (4 * j)) & 15u) + bi) * x;
  }
  if (part > 0)
    for (int j = 0; j < 8; j++) red[part - 1][t * 8 + j] = acc[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (part == 0) {
    for (int j = 0; j < 8; j++) {
      float v = acc[j];
      v += red[0][t * 8 + j];
      v += red[1][t * 8 + j];
      v += red[2][t * 8 + j];
      o[t * 8 + j] = v;
    }
    if (t < a.dr / 2) {
      const float2 v = rope2(float(qh[a.dn + 2 * t]), float(qh[a.dn + 2 * t + 1]), rpos[r], inv[t]);
      o[a.dl + 2 * t] = v.x;
      o[a.dl + 2 * t + 1] = v.y;
    }
  }
}

// ---- Prefill-sized absorbs as tiled fp32 GEMMs per head (hy4-decode, 22 Nov): the per-(head, row) kernels re-dequantize
// a head's 192 x 512 (q) or 256 x 512 (v) kv_b slab for every row (~0.15 TFLOP/s at 1,024 rows). Here a threadgroup
// takes 32 rows x 32 columns of one head, stages A (f32) and the dequantized weights (s * q + b in fp32, the same
// dequant as hy_dq4 / the old kernels) in threadgroup memory 32 deep, and accumulates on 8 x 8 fp32 simdgroup matrices.
// fp32 throughout (exact class; another fixed summation order). 4 simdgroups, each a 16 x 16 quarter of the tile.
//   QABS (TR = false): Q[r][h][n] = sum_k qn[r][h][k] * W[h * (dn + dv) + k][n],  k < dn (192), n < dl (512); f32 out.
//   VGATE (TR = true): out[r][h * dv + n] = bf16(sum_k O[r][h][k] * W[h * (dn + dv) + dn + n][k] * sigmoid(gate)),
//                      k < dl (512), n < dv (256).
template <bool TR, typename TA>
kernel void hy_absorb_mm(device const TA* A [[buffer(0)]], device const uint* kw [[buffer(1)]],
                         device const bfloat* ks [[buffer(2)]], device const bfloat* kb [[buffer(3)]],
                         device float* Q [[buffer(4)]], device const bfloat* gate [[buffer(5)]],
                         device bfloat* out [[buffer(6)]], constant HyMla& a [[buffer(7)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]]) {
  const int n0 = tg.x * 32, r0 = tg.y * 32, h = tg.z;
  const int K = TR ? a.dl : a.dn, N = TR ? a.dv : a.dl, KW = a.dl / 8, KG = a.dl / 64;
  const int row0 = h * (a.dn + a.dv) + (TR ? a.dn : 0);
  const int a_rs = TR ? a.H * a.dl : a.H * (a.dn + a.dr), a_off = TR ? h * a.dl : h * (a.dn + a.dr);
  threadgroup float As[32][36], Bs[32][36];
  simdgroup_float8x8 acc[2][2];
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0);
  const int sr = (sg >> 1) * 16, sc = (sg & 1) * 16;
  for (int k0 = 0; k0 < K; k0 += 32) {
    for (int e = tid; e < 32 * 32; e += 128) {
      const int i = e >> 5, j = e & 31, r = r0 + i;
      As[i][j] = r < a.R ? float(A[(size_t)r * a_rs + a_off + k0 + j]) : 0.f;
      // B[k][n]: QABS W[row0 + k][n]; VGATE W[row0 + n][k]
      const int wr = TR ? row0 + n0 + j : row0 + k0 + i, wc = TR ? k0 + i : n0 + j;
      const uint word = kw[(size_t)wr * KW + (wc >> 3)];
      const size_t gi = (size_t)wr * KG + (wc >> 6);
      Bs[i][j] = float(ks[gi]) * float((word >> (4 * (wc & 7))) & 15u) + float(kb[gi]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_float8x8 am[2], bm[2];
      for (int i = 0; i < 2; i++) simdgroup_load(am[i], &As[sr + 8 * i][kk], 36);
      for (int j = 0; j < 2; j++) simdgroup_load(bm[j], &Bs[kk][sc + 8 * j], 36);
      for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // epilogue through threadgroup memory (row bounds, gate)
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], &As[sr + 8 * i][sc + 8 * j], 36);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < 32 * 32; e += 128) {
    const int i = e >> 5, j = e & 31, r = r0 + i, n = n0 + j;
    if (r >= a.R || n >= N) continue;
    const float v = As[i][j];
    if (TR) {
      const size_t o = (size_t)r * a.H * a.dv + h * a.dv + n;
      out[o] = bfloat(v * sigm(float(gate[o])));
    } else {
      Q[((size_t)r * a.H + h) * (a.dl + a.dr) + n] = v;
    }
  }
}
template [[host_name("hy_absorb_mm_q")]] kernel void hy_absorb_mm<false, bfloat>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, device const bfloat*, device bfloat*, constant HyMla&, uint3, uint, uint);
template [[host_name("hy_absorb_mm_v")]] kernel void hy_absorb_mm<true, float>(device const float*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, device const bfloat*, device bfloat*, constant HyMla&, uint3, uint, uint);
// The roped part of Q for the GEMM path: Q[r][h][dl + i] = rope(q_pe) as hy_q_absorb2. grid threads (dr / 2, H, R).
kernel void hy_q_rope(device const bfloat* q [[buffer(0)]], device float* Q [[buffer(1)]], device const int* rpos [[buffer(2)]],
                      device const float* inv [[buffer(3)]], constant HyMla& a [[buffer(4)]], uint3 gid [[thread_position_in_grid]]) {
  const int t = gid.x, h = gid.y, r = gid.z;
  if (t >= a.dr / 2 || h >= a.H || r >= a.R) return;
  device const bfloat* qh = q + ((size_t)r * a.H + h) * (a.dn + a.dr);
  device float* o = Q + ((size_t)r * a.H + h) * (a.dl + a.dr);
  const float2 v = rope2(float(qh[a.dn + 2 * t]), float(qh[a.dn + 2 * t + 1]), rpos[r], inv[t]);
  o[a.dl + 2 * t] = v.x;
  o[a.dl + 2 * t + 1] = v.y;
}

// The indexer consumers for bf16 (the default) or fp32 linear outputs (HY_IDX_F32: the query projection, head weights
// and token keys kept in fp32 as the reference keeps them).
template [[host_name("hy_tk_write")]] kernel void hy_tk_write<bfloat>(device const bfloat*, device const bfloat*, device float*,
    device const int*, device const int*, device const int*, constant HyIdx&, constant HyStep&, uint, uint, uint, uint);
template [[host_name("hy_tk_write_f")]] kernel void hy_tk_write<float>(device const float*, device const bfloat*, device float*,
    device const int*, device const int*, device const int*, constant HyIdx&, constant HyStep&, uint, uint, uint, uint);
template [[host_name("hy_iq_rope")]] kernel void hy_iq_rope<bfloat>(device const bfloat*, device float*, device const int*,
    device const float*, constant HyIdx&, uint3);
template [[host_name("hy_iq_rope_f")]] kernel void hy_iq_rope<float>(device const float*, device float*, device const int*,
    device const float*, constant HyIdx&, uint3);
template [[host_name("hy_idx_score")]] kernel void hy_idx_score<bfloat>(device const float*, device const bfloat*, device const float*,
    device float*, device const int*, device const int*, device const int*, constant HyIdx&, constant HyStep&, uint2);
template [[host_name("hy_idx_score_f")]] kernel void hy_idx_score<float>(device const float*, device const float*, device const float*,
    device float*, device const int*, device const int*, device const int*, constant HyIdx&, constant HyStep&, uint2);

// hy_rlog_mm: router logits for prefill-sized steps as a tiled fp32 GEMM, logits[r][e] = sum_k x[r][k] * W[e][k]
// (bf16 x bf16 products, exact in fp32; fp32 accumulation on 8 x 8 simdgroup matrices; another fixed summation order
// than hy_rlog's per-row dot: exact class). 32 rows x 32 experts a threadgroup, 32-deep K steps, 4 simdgroups.
// grid (E / 32, ceil(R / 32)), 128 threads. Requires D % 32 == 0, E % 32 == 0.
kernel void hy_rlog_mm(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                       device float* logits [[buffer(2)]], constant HyMoe& a [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  const int n0 = tg.x * 32, r0 = tg.y * 32;
  threadgroup float As[32][36], Bs[32][36];
  simdgroup_float8x8 acc[2][2];
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) acc[i][j] = simdgroup_float8x8(0);
  const int sr = (sg >> 1) * 16, sc = (sg & 1) * 16;
  for (int k0 = 0; k0 < a.D; k0 += 32) {
    for (int e = tid; e < 32 * 32; e += 128) {
      const int i = e >> 5, j = e & 31, r = r0 + i;
      As[i][j] = r < a.R ? float(x[(size_t)r * a.D + k0 + j]) : 0.f;
      Bs[i][j] = float(W[(size_t)(n0 + j) * a.D + k0 + i]);  // B[k][n] = W[n][k]
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kk = 0; kk < 32; kk += 8) {
      simdgroup_float8x8 am[2], bm[2];
      for (int i = 0; i < 2; i++) simdgroup_load(am[i], &As[sr + 8 * i][kk], 36);
      for (int j = 0; j < 2; j++) simdgroup_load(bm[j], &Bs[kk][sc + 8 * j], 36);
      for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], am[i], bm[j], acc[i][j]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  for (int i = 0; i < 2; i++) for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], &As[sr + 8 * i][sc + 8 * j], 36);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < 32 * 32; e += 128) {
    const int i = e >> 5, j = e & 31, r = r0 + i;
    if (r < a.R) logits[(size_t)r * a.E + n0 + j] = As[i][j];
  }
}
