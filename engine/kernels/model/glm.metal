// GLM-5.3 (glm_moe_dsa): MLA attention on a latent KV, the DSA indexer (top-k key selection), GLM routing.
// Reference: mlx-lm git 56230fa0 models/{glm_moe_dsa,deepseek_v32,dsa,mla}.py. Shapes (config): 64 heads, q head
// 192 nope + 64 rope, kv_lora 512, v head 256, indexer 32 heads x 128 (rope on its first 64 dims), top-k 2048.
// KV planes per layer: kc [slots][576] bf16 = RMSNorm'd latent (512) | roped k_pe (64); full (indexer) layers also
// ic [slots][128] bf16 = LayerNorm'd, roped indexer key. Slot of (sequence, position): block_table * 32 + pos % 32.
// Rope is "traditional" (interleaved pairs 2i, 2i+1), freq_i = theta^(-2i / 64), on 64 dims, in every place.
#include <metal_stdlib>
using namespace metal;

constant constexpr int BLK = 32;
constant constexpr int NH = 64, DN = 192, DR = 64, DL = 512, DK = 576, DV = 256;
constant constexpr int IH = 32, ID = 128, TOPK = 2048;

struct GlmArgs {
  int T, max_blocks, proj_stride, qb_stride;  // rows; block-table width; proj / q_b row lengths
  int lat_off, kpe_off, ik_off, iw_off;       // column offsets in proj: latent, k_pe, indexer key, indexer weights
  int iq_off;                                 // column offset of the indexer queries in the q_b output
  float theta, scale, eps_lat, eps_ik, iw_scale;
  int full;                                   // this layer has an indexer
};

inline size_t slot_of(device const int* bt, int maxb, int seq, int p) {
  return (size_t)bt[seq * maxb + p / BLK] * BLK + p % BLK;
}
inline float2 rope2(float a, float b, int i, int p, float theta) {  // pair i of 32 (dims 2i, 2i+1)
  const float f = pow(theta, -2.f * i / 64.f), ang = float(p) * f, c = cos(ang), s = sin(ang);
  return float2(a * c - b * s, a * s + b * c);
}
inline float bf(float v) { return float(bfloat(v)); }

// One threadgroup (256 threads) per row: latent RMSNorm -> kc[slot][0:512]; k_pe rope -> kc[slot][512:576];
// full layers: indexer key LayerNorm (weight, bias) + rope on 64 dims -> ic[slot]; indexer head weights -> iw[t][32].
kernel void glm_kv_write(device const bfloat* proj [[buffer(0)]],
                         device const bfloat* lat_w [[buffer(1)]],
                         device const bfloat* ikn_w [[buffer(2)]],
                         device const bfloat* ikn_b [[buffer(3)]],
                         device bfloat* kc [[buffer(4)]],
                         device bfloat* ic [[buffer(5)]],
                         device float* iw [[buffer(6)]],
                         device const int* block_table [[buffer(7)]],
                         device const int* pos [[buffer(8)]],
                         device const int* tseq [[buffer(9)]],
                         constant GlmArgs& a [[buffer(10)]],
                         uint t [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float red[256];
  device const bfloat* row = proj + (size_t)t * a.proj_stride;
  const int p = pos[t];
  const size_t s = slot_of(block_table, a.max_blocks, tseq[t], p);
  // latent RMSNorm (512 values, 2 per thread)
  float v0 = row[a.lat_off + tid], v1 = row[a.lat_off + 256 + tid];
  red[tid] = v0 * v0 + v1 * v1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int w = 128; w > 0; w >>= 1) { if ((int)tid < w) red[tid] += red[tid + w]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  const float r = rsqrt(red[0] / DL + a.eps_lat);
  device bfloat* k = kc + s * DK;
  k[tid] = bfloat(v0 * r * float(lat_w[tid]));
  k[256 + tid] = bfloat(v1 * r * float(lat_w[256 + tid]));
  if (tid < 32) {
    const float2 o = rope2(row[a.kpe_off + 2 * tid], row[a.kpe_off + 2 * tid + 1], tid, p, a.theta);
    k[DL + 2 * tid] = bfloat(o.x);
    k[DL + 2 * tid + 1] = bfloat(o.y);
  }
  if (!a.full) return;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // indexer key: LayerNorm over 128 (threads 0..127), rounded to bf16, then rope on dims 0..63
  threadgroup float kv[ID];
  float x = tid < ID ? float(row[a.ik_off + tid]) : 0.f;
  red[tid] = x;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int w = 128; w > 0; w >>= 1) { if ((int)tid < w) red[tid] += red[tid + w]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  const float mean = red[0] / ID;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  red[tid] = tid < ID ? (x - mean) * (x - mean) : 0.f;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int w = 128; w > 0; w >>= 1) { if ((int)tid < w) red[tid] += red[tid + w]; threadgroup_barrier(mem_flags::mem_threadgroup); }
  const float rs = rsqrt(red[0] / ID + a.eps_ik);
  if (tid < ID) kv[tid] = bf((x - mean) * rs * float(ikn_w[tid]) + float(ikn_b[tid]));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device bfloat* ik = ic + s * ID;
  if (tid < 32) {
    const float2 o = rope2(kv[2 * tid], kv[2 * tid + 1], tid, p, a.theta);
    ik[2 * tid] = bfloat(o.x);
    ik[2 * tid + 1] = bfloat(o.y);
  } else if (tid >= 64 && tid < ID) {
    ik[tid] = bfloat(kv[tid]);
  }
  if (tid < IH) iw[t * IH + tid] = bf(float(row[a.iw_off + tid]) * a.iw_scale);
}

// Queries: per (row, head) rope q_pe (in place in qb) and, full layers, the indexer queries' first 64 dims.
// grid threads (32, NH + IH, T).
kernel void glm_q_rope(device bfloat* qb [[buffer(0)]],
                       device const int* pos [[buffer(1)]],
                       constant GlmArgs& a [[buffer(2)]],
                       uint3 gid [[thread_position_in_grid]]) {
  const int i = gid.x, h = gid.y, t = gid.z;
  if (h >= NH && !a.full) return;
  device bfloat* q = h < NH ? qb + (size_t)t * a.qb_stride + h * (DN + DR) + DN
                            : qb + (size_t)t * a.qb_stride + a.iq_off + (h - NH) * ID;
  const float2 o = rope2(q[2 * i], q[2 * i + 1], i, pos[t], a.theta);
  q[2 * i] = bfloat(o.x);
  q[2 * i + 1] = bfloat(o.y);
}

// MLX affine 4-bit, group 64: element k of a row is nibble k % 8 of word k / 8; value = q * scale + bias.
inline float dq4(device const uint* w, device const bfloat* s, device const bfloat* b, int k) {
  const uint q = (w[k >> 3] >> ((k & 7) * 4)) & 15u;
  return float(q) * float(s[k >> 6]) + float(b[k >> 6]);
}

// Absorbed query: qa[t][h][0:512] = embed_q[h] (512 x 192) . q_nope[t][h] (bf16-rounded, as the reference's
// QuantizedMultiLinear output); qa[t][h][512:576] = q_pe (roped). grid threads (576, NH, T).
kernel void glm_absorb(device const bfloat* qb [[buffer(0)]],
                       device const uint* W [[buffer(1)]],
                       device const bfloat* S [[buffer(2)]],
                       device const bfloat* B [[buffer(3)]],
                       device bfloat* qa [[buffer(4)]],
                       constant GlmArgs& a [[buffer(5)]],
                       uint3 gid [[thread_position_in_grid]]) {
  const int c = gid.x, h = gid.y, t = gid.z;
  device const bfloat* q = qb + (size_t)t * a.qb_stride + h * (DN + DR);
  device bfloat* o = qa + ((size_t)t * NH + h) * DK;
  if (c >= DL) { o[c] = q[DN + c - DL]; return; }
  const size_t r = (size_t)h * DL + c;
  device const uint* w = W + r * (DN / 8);
  device const bfloat* s = S + r * (DN / 64);
  device const bfloat* b = B + r * (DN / 64);
  float acc = 0;
  for (int k = 0; k < DN; k++) acc += float(q[k]) * dq4(w, s, b, k);
  o[c] = bfloat(acc);
}

// out[t][h * 256 + j] = unembed_out[h] (256 x 512) . ol[t][h]. grid threads (256, NH, T).
kernel void glm_unembed(device const bfloat* ol [[buffer(0)]],
                        device const uint* W [[buffer(1)]],
                        device const bfloat* S [[buffer(2)]],
                        device const bfloat* B [[buffer(3)]],
                        device bfloat* out [[buffer(4)]],
                        uint3 gid [[thread_position_in_grid]]) {
  const int j = gid.x, h = gid.y, t = gid.z;
  device const bfloat* x = ol + ((size_t)t * NH + h) * DL;
  const size_t r = (size_t)h * DV + j;
  device const uint* w = W + r * (DL / 8);
  device const bfloat* s = S + r * (DL / 64);
  device const bfloat* b = B + r * (DL / 64);
  float acc = 0;
  for (int k = 0; k < DL; k++) acc += float(x[k]) * dq4(w, s, b, k);
  out[(size_t)t * NH * DV + h * DV + j] = bfloat(acc);
}

// MLA attention, split over the keys (flash-decoding): threadgroup (row t, split sp) of 1024 threads (32 simdgroups x 2
// heads) takes keys [sp * chunk, min(n, (sp + 1) * chunk)) of the row's n keys: its visible positions 0..pos (cnt[t] < 0)
// or its cnt[t] selected positions sel[t][*]. Keys are staged 16 at a time in threadgroup memory and shared by all 64
// heads. Lane l holds latent dims [16 l, 16 l + 16) and rope dims [2 l, 2 l + 2) of the query and of the accumulator.
// Writes a partial per (t, sp, head): o[512] (unnormalised), m, l -> part[((t * S + sp) * NH + h) * (DL + 2)].
// glm_attn_comb merges the S partials. 2026-11-20: one threadgroup per row made a decode step 372 ms (79% here).
constant constexpr int KB = 16;
kernel void glm_attn(device const bfloat* qa [[buffer(0)]],
                     device const bfloat* kc [[buffer(1)]],
                     device const int* sel [[buffer(2)]],
                     device const int* cnt [[buffer(3)]],
                     device float* part [[buffer(4)]],
                     device const int* block_table [[buffer(5)]],
                     device const int* pos [[buffer(6)]],
                     device const int* tseq [[buffer(7)]],
                     constant GlmArgs& a [[buffer(8)]],
                     constant int& S [[buffer(9)]],
                     uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ks[KB * DK];
  const int t = tg.x, sp = tg.y;
  const int p = pos[t], sq = tseq[t], c = cnt[t];
  const int n = c < 0 ? p + 1 : c;
  const int chunk = (n + S - 1) / S, k0 = sp * chunk, k1 = min(n, k0 + chunk);
  float q[2][18], o[2][16], m[2], l[2];
  for (int hh = 0; hh < 2; hh++) {
    device const bfloat* qq = qa + ((size_t)t * NH + 2 * sg + hh) * DK;
    for (int i = 0; i < 16; i++) q[hh][i] = qq[16 * lane + i];
    q[hh][16] = qq[DL + 2 * lane];
    q[hh][17] = qq[DL + 2 * lane + 1];
    for (int i = 0; i < 16; i++) o[hh][i] = 0;
    m[hh] = -INFINITY;
    l[hh] = 0;
  }
  for (int base = k0; base < k1; base += KB) {
    const int nb = min(KB, k1 - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < nb * DK; e += 1024) {
      const int kk = e / DK, d = e % DK, i = base + kk;
      const int ps = c < 0 ? i : sel[(size_t)t * TOPK + i];
      ks[kk * DK + d] = kc[slot_of(block_table, a.max_blocks, sq, ps) * DK + d];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int hh = 0; hh < 2; hh++) {
      float sc[KB];
      float mb = -INFINITY;
      for (int kk = 0; kk < nb; kk++) {
        threadgroup const bfloat* kr = ks + kk * DK;
        float pt = 0;
        for (int i = 0; i < 16; i++) pt += q[hh][i] * float(kr[16 * lane + i]);
        pt += q[hh][16] * float(kr[DL + 2 * lane]) + q[hh][17] * float(kr[DL + 2 * lane + 1]);
        sc[kk] = simd_sum(pt) * a.scale;
        mb = max(mb, sc[kk]);
      }
      const float mn = max(m[hh], mb), al = exp(m[hh] - mn);
      l[hh] *= al;
      for (int i = 0; i < 16; i++) o[hh][i] *= al;
      for (int kk = 0; kk < nb; kk++) {
        const float pk = exp(sc[kk] - mn);
        l[hh] += pk;
        threadgroup const bfloat* kr = ks + kk * DK + 16 * lane;
        for (int i = 0; i < 16; i++) o[hh][i] += pk * float(kr[i]);
      }
      m[hh] = mn;
    }
  }
  for (int hh = 0; hh < 2; hh++) {
    device float* dst = part + ((size_t)(t * S + sp) * NH + 2 * sg + hh) * (DL + 2);
    for (int i = 0; i < 16; i++) dst[16 * lane + i] = o[hh][i];
    if (lane == 0) { dst[DL] = m[hh]; dst[DL + 1] = l[hh]; }
  }
}

// The same attention on the matrix units (2026-11-20; GLM_ATTN_MMA=0: glm_attn above). The 64 heads are the M
// dimension: per block of 16 keys, S [64 x 16] = Q [64 x 576] . K^T (16 simdgroups, one 8 x 8 tile each, 72 k-steps),
// the online softmax per head on threads 0..63, then O [64 x 512] = diag(alpha) O + P [64 x 16] . V [16 x 512] (every
// simdgroup 16 tiles of one 8-head group). Fragments are loaded and rescaled through MLX's 8 x 8 simdgroup layout (lane
// holds row fm, columns fn and fn + 1: steel/gemm/mma.h). Writes the same partials as glm_attn (glm_attn_comb merges).
inline short2 frag_coord(ushort lane) {
  const short qid = lane / 4;
  const short fm = (qid & 4) + ((lane / 2) % 4);
  const short fn = (qid & 2) * 2 + (lane % 2) * 2;
  return short2(fn, fm);
}
kernel void glm_attn_mma(device const bfloat* qa [[buffer(0)]],
                         device const bfloat* kc [[buffer(1)]],
                         device const int* sel [[buffer(2)]],
                         device const int* cnt [[buffer(3)]],
                         device float* part [[buffer(4)]],
                         device const int* block_table [[buffer(5)]],
                         device const int* pos [[buffer(6)]],
                         device const int* tseq [[buffer(7)]],
                         constant GlmArgs& a [[buffer(8)]],
                         constant int& S [[buffer(9)]],
                         uint2 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup bfloat ks[KB * DK];
  threadgroup float sS[NH * KB];
  threadgroup float sAl[NH], sM[NH], sL[NH];
  const int t = tg.x, sp = tg.y;
  const int p = pos[t], sq = tseq[t], c = cnt[t];
  const int n = c < 0 ? p + 1 : c;
  const int chunk = (n + S - 1) / S, k0 = sp * chunk, k1 = min(n, k0 + chunk);
  const short2 fc = frag_coord(lane);
  const short fn = fc.x, fm = fc.y;
  const int hb = sg / 4, dt0 = (sg % 4) * 16;  // O: heads hb*8..+8, dim tiles dt0..dt0+15 (8 dims each)
  simdgroup_matrix<float, 8, 8> O[16];
  for (int i = 0; i < 16; i++) O[i] = simdgroup_matrix<float, 8, 8>(0);
  if (tid < (uint)NH) { sM[tid] = -INFINITY; sL[tid] = 0; }
  device const bfloat* qrow = qa + (size_t)t * NH * DK;
  for (int base = k0; base < k1; base += KB) {
    const int nb = min(KB, k1 - base);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < KB * DK; e += 1024) {
      const int kk = e / DK, d = e % DK;
      if (kk < nb) {
        const int i = base + kk, ps = c < 0 ? i : sel[(size_t)t * TOPK + i];
        ks[e] = kc[slot_of(block_table, a.max_blocks, sq, ps) * DK + d];
      } else {
        ks[e] = bfloat(0.f);
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg < 16) {  // S tile (heads ht*8.., keys kt*8..)
      const int ht = sg / 2, kt = sg % 2;
      simdgroup_matrix<float, 8, 8> acc(0), A, B;
      device const bfloat* qh = qrow + (size_t)(ht * 8 + fm) * DK;
      threadgroup const bfloat* k0p = ks + (kt * 8 + fn) * DK;
      threadgroup const bfloat* k1p = ks + (kt * 8 + fn + 1) * DK;
      for (int d = 0; d < DK; d += 8) {
        A.thread_elements()[0] = float(qh[d + fn]);
        A.thread_elements()[1] = float(qh[d + fn + 1]);
        B.thread_elements()[0] = float(k0p[d + fm]);
        B.thread_elements()[1] = float(k1p[d + fm]);
        simdgroup_multiply_accumulate(acc, A, B, acc);
      }
      sS[(ht * 8 + fm) * KB + kt * 8 + fn] = acc.thread_elements()[0];
      sS[(ht * 8 + fm) * KB + kt * 8 + fn + 1] = acc.thread_elements()[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < (uint)NH) {  // online softmax per head
      const int h = tid;
      float mb = -INFINITY;
      for (int k = 0; k < nb; k++) mb = max(mb, sS[h * KB + k] * a.scale);
      const float mn = max(sM[h], mb), al = exp(sM[h] - mn);
      float l = sL[h] * al;
      for (int k = 0; k < KB; k++) {
        const float pk = k < nb ? exp(sS[h * KB + k] * a.scale - mn) : 0.f;
        sS[h * KB + k] = pk;
        l += pk;
      }
      sM[h] = mn; sL[h] = l; sAl[h] = al;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {
      const float al = sAl[hb * 8 + fm];
      simdgroup_matrix<float, 8, 8> P0, P1, V;
      threadgroup const float* pr = sS + (hb * 8 + fm) * KB;
      P0.thread_elements()[0] = pr[fn];     P0.thread_elements()[1] = pr[fn + 1];
      P1.thread_elements()[0] = pr[8 + fn]; P1.thread_elements()[1] = pr[8 + fn + 1];
      for (int i = 0; i < 16; i++) {
        const int dd = (dt0 + i) * 8;
        O[i].thread_elements()[0] *= al;
        O[i].thread_elements()[1] *= al;
        V.thread_elements()[0] = float(ks[fm * DK + dd + fn]);
        V.thread_elements()[1] = float(ks[fm * DK + dd + fn + 1]);
        simdgroup_multiply_accumulate(O[i], P0, V, O[i]);
        V.thread_elements()[0] = float(ks[(8 + fm) * DK + dd + fn]);
        V.thread_elements()[1] = float(ks[(8 + fm) * DK + dd + fn + 1]);
        simdgroup_multiply_accumulate(O[i], P1, V, O[i]);
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device float* dst = part + ((size_t)(t * S + sp) * NH + hb * 8 + fm) * (DL + 2);
  for (int i = 0; i < 16; i++) {
    const int dd = (dt0 + i) * 8;
    dst[dd + fn] = O[i].thread_elements()[0];
    dst[dd + fn + 1] = O[i].thread_elements()[1];
  }
  if (tid < (uint)NH) {
    device float* m = part + ((size_t)(t * S + sp) * NH + tid) * (DL + 2);
    m[DL] = sM[tid];
    m[DL + 1] = sL[tid];
  }
}

// Merge the S partials of (row t, head h): out = sum_s e^(m_s - M) o_s / sum_s e^(m_s - M) l_s, bf16 [t][h][512].
// grid threads (512, NH, T).
kernel void glm_attn_comb(device const float* part [[buffer(0)]],
                          device bfloat* ol [[buffer(1)]],
                          constant int& S [[buffer(2)]],
                          uint3 gid [[thread_position_in_grid]]) {
  const int d = gid.x, h = gid.y, t = gid.z;
  float M = -INFINITY;
  for (int s = 0; s < S; s++) M = max(M, part[((size_t)(t * S + s) * NH + h) * (DL + 2) + DL]);
  float num = 0, den = 0;
  for (int s = 0; s < S; s++) {
    device const float* pp = part + ((size_t)(t * S + s) * NH + h) * (DL + 2);
    const float w = pp[DL] == -INFINITY ? 0.f : exp(pp[DL] - M);
    num += w * pp[d];
    den += w * pp[DL + 1];
  }
  ol[((size_t)t * NH + h) * DL + d] = bfloat(den > 0 ? num / den : 0.f);
}

// Indexer scores for rows r0 .. r0 + R - 1: sc[r][j] = sum_h relu(iq[t][h] . ik[slot j]) * iw[t][h], j = 0..pos.
// Rows with pos + 1 <= TOPK are skipped (dense). grid threadgroups (ceil(max_ctx / 256), R), 256 threads.
kernel void glm_idx_score(device const bfloat* qb [[buffer(0)]],
                          device const bfloat* ic [[buffer(1)]],
                          device const float* iw [[buffer(2)]],
                          device float* sc [[buffer(3)]],
                          device const int* block_table [[buffer(4)]],
                          device const int* pos [[buffer(5)]],
                          device const int* tseq [[buffer(6)]],
                          constant GlmArgs& a [[buffer(7)]],
                          constant int2& rr [[buffer(8)]],      // (r0, sc row stride)
                          uint2 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  const int t = rr.x + tg.y, p = pos[t];
  if (p + 1 <= TOPK) return;
  const int j = tg.x * 256 + tid;
  threadgroup float qs[IH * ID];
  threadgroup float ws[IH];
  for (int e = tid; e < IH * ID; e += 256) qs[e] = qb[(size_t)t * a.qb_stride + a.iq_off + e];
  if (tid < IH) ws[tid] = iw[t * IH + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (j > p) return;
  device const bfloat* k = ic + slot_of(block_table, a.max_blocks, tseq[t], j) * ID;
  float kv[ID];
  for (int d = 0; d < ID; d++) kv[d] = k[d];
  float tot = 0;
  for (int h = 0; h < IH; h++) {
    float d0 = 0;
    for (int d = 0; d < ID; d++) d0 += qs[h * ID + d] * kv[d];
    tot += max(d0, 0.f) * ws[h];
  }
  sc[(size_t)tg.y * rr.y + j] = tot;
}

// Top-TOPK positions of each row's scores (radix select on the order-preserving uint of the float), one threadgroup
// (1024 threads) per row. Rows with pos + 1 <= TOPK: cnt = -1 (attend to every visible key).
// Deterministic (21 Nov 2026): ties at the threshold go to the lowest positions, and sel lists the chosen positions in
// ascending order. Until then both the tie winners and the list order came from atomic counters (PLAN §4 #14), so
// two identical runs differed by max|dlogit| ~1.2.
inline uint ordkey(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
kernel void glm_topk(device const float* sc [[buffer(0)]],
                     device int* sel [[buffer(1)]],
                     device int* cnt [[buffer(2)]],
                     device const int* pos [[buffer(3)]],
                     constant int2& rr [[buffer(4)]],
                     uint r [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]]) {
  const int t = rr.x + r, n = pos[t] + 1;
  if (n <= TOPK) { if (tid == 0) cnt[t] = -1; return; }
  device const float* s = sc + (size_t)r * rr.y;
  threadgroup atomic_uint hist[256];
  threadgroup uint pre[2];  // prefix found so far, how many still needed among keys with that prefix
  if (tid == 0) { pre[0] = 0; pre[1] = TOPK; }
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (tid < 256) atomic_store_explicit(&hist[tid], 0, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint mask = shift == 24 ? 0u : (0xffffffffu << (shift + 8)), pf = pre[0];
    for (int j = tid; j < n; j += 1024) {
      const uint k = ordkey(s[j]);
      if ((k & mask) == pf) atomic_fetch_add_explicit(&hist[(k >> shift) & 255], 1, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
      uint need = pre[1], acc = 0;
      int b = 255;
      for (; b > 0; b--) {
        const uint h = atomic_load_explicit(&hist[b], memory_order_relaxed);
        if (acc + h >= need) break;
        acc += h;
      }
      pre[0] = pf | ((uint)b << shift);
      pre[1] = need - acc;  // still needed among keys equal to the prefix (on the last pass: the threshold value)
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  const uint thr = pre[0], ties = pre[1];
  // Ordered compaction, 1024 positions a pass: a position's output index is (keys above thr before it) + min(ties
  // before it, ties), so the first `ties` equal keys win and sel ascends. One packed prefix (above | equal << 16; a
  // pass has <= 1024 of each) per simdgroup, simdgroup totals double-buffered so each pass needs one barrier.
  threadgroup uint tot[2][32];
  uint gt0 = 0, eq0 = 0;  // keys above / equal to thr in earlier passes
  for (int b = 0, it = 0; b < n; b += 1024, it ^= 1) {
    const int j = b + int(tid);
    const uint k = j < n ? ordkey(s[j]) : 0u;
    const uint gt = j < n && k > thr, eq = j < n && k == thr;
    const uint v = gt | (eq << 16);
    const uint ex = simd_prefix_exclusive_sum(v), st = simd_sum(v);
    if (lane == 0) tot[it][sg] = st;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint before = ex, all = 0;
    for (uint i = 0; i < 32; i++) {
      const uint w = tot[it][i];
      all += w;
      if (i < sg) before += w;
    }
    const uint gtb = gt0 + (before & 0xffffu), eqb = eq0 + (before >> 16);
    if (gt || (eq && eqb < ties)) sel[(size_t)t * TOPK + gtb + min(eqb, ties)] = j;
    gt0 += all & 0xffffu;
    eq0 += all >> 16;
  }
  if (tid == 0) cnt[t] = int(gt0 + min(eq0, ties));
}

// GLM routing (noaux_tc, n_group 1): fp32 logits (config moe_router_dtype float32, as HF; GLM_ROUTER_BF16=1 rounds
// them to bf16 as mlx-lm's bf16 matmul does), s = sigmoid; pick the
// top k of s + bias; weights = s / sum(picked s) * scale; the shared expert ungated (sgate = 1). One simdgroup per row.
#ifndef GLM_ROUTE_DYN
#define GLM_ROUTE_DYN 0  // 1: the runtime-indexed form everywhere (A/B only)
#endif
// One row's routing (moe_route_glm's expressions). PER > 0 (IDEAS #53, from FN): the trip count is a compile-time
// constant and the picked element is cleared by an unrolled compare instead of v[who / 32], so v[] and sv[] stay in
// registers (a runtime index puts them in stack memory). PER = 0: the runtime form. Same comparisons, same arithmetic:
// identical picks and weights.
template <int PER>
inline void glm_route_row(device const float* lg, device const float* bias, device int* idx, device float* wt,
                          device float* sgate, const int E, const int K, const float scale, const int bf16_logits,
                          int t, uint lane) {
  struct { int E, k; float scale; int bf16_logits; } p{E, K, scale, bf16_logits};
  constexpr int MAXV = PER > 0 ? PER : 16;
  float sv[MAXV], v[MAXV];
  const int per = PER > 0 ? PER : (p.E + 31) / 32;
#pragma unroll
  for (int i = 0; i < MAXV; i++) {
    if (i >= per) break;
    const int c = i * 32 + lane;
    const float lv = c < p.E ? (p.bf16_logits ? bf(lg[c]) : lg[c]) : 0.f;
    sv[i] = c < p.E ? 1.f / (1.f + exp(-lv)) : 0.f;
    v[i] = c < p.E ? sv[i] + bias[c] : -INFINITY;
  }
  float tot = 0;
  for (int j = 0; j < p.k; j++) {
    float best = -INFINITY, bs = 0;
    int bi = 1 << 30;
#pragma unroll
    for (int i = 0; i < MAXV; i++) {
      if (i >= per) break;
      if (v[i] > best) { best = v[i]; bi = i * 32 + lane; bs = sv[i]; }
    }
    const float mx = simd_max(best);
    const int who = simd_min(best == mx ? bi : 1 << 30);
    const float s = simd_shuffle(bs, (ushort)(who & 31));
    if (PER > 0) {
      const bool mine = (who & 31) == (int)lane;
#pragma unroll
      for (int i = 0; i < MAXV; i++) v[i] = (mine && i == who / 32) ? -INFINITY : v[i];
    } else if ((who & 31) == (int)lane) {
      v[who / 32] = -INFINITY;
    }
    tot += s;
    if (lane == 0) { idx[t * p.k + j] = who; wt[t * p.k + j] = s; }
  }
  if (lane == 0) {
    for (int j = 0; j < p.k; j++) wt[t * p.k + j] = wt[t * p.k + j] / tot * p.scale;
    sgate[t] = 1.f;
  }
}
struct GlmRouteArgs { int E, k, stride; float scale; int bf16_logits; };
kernel void moe_route_glm(device const float* logits [[buffer(0)]],
                          device int* idx [[buffer(1)]],
                          device float* wt [[buffer(2)]],
                          device float* sgate [[buffer(3)]],
                          device const float* bias [[buffer(4)]],
                          constant GlmRouteArgs& p [[buffer(5)]],
                          uint t [[threadgroup_position_in_grid]],
                          uint lane [[thread_index_in_simdgroup]]) {
  device const float* lg = logits + (size_t)t * p.stride;
  if (p.E == 256 && !GLM_ROUTE_DYN) glm_route_row<8>(lg, bias, idx, wt, sgate, p.E, p.k, p.scale, p.bf16_logits, t, lane);
  else glm_route_row<0>(lg, bias, idx, wt, sgate, p.E, p.k, p.scale, p.bf16_logits, t, lane);
}

// glm53-decode step 2 (GLM_ROUTE_FUSE): the decode-step (T <= 8) router and routing in two launches instead of three,
// with the same bits as moe_router16 -> moe_route_glm -> moe_plan_given.
// glm_router16w: moe_router16's per-row arithmetic unchanged (two simdgroups split K in halves, 4 values a lane, the
// halves summed in the same order), one row per 64-thread threadgroup: 256 threadgroups for GLM's 256 experts instead of
// 64 (moe_router16 at B=1: 19 us for 3 MB, ~165 GB/s).
struct GlmRouterArgs { int N, K, T; };
kernel void glm_router16w(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                          device float* y [[buffer(2)]], constant GlmRouterArgs& p [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2][8];
  const int n = tg, hk = sg & 1, K2 = p.K / 2;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (n < p.N) {
    device const bfloat* w = W + (size_t)n * p.K + hk * K2;
    for (int k = lane * 4; k < K2; k += 128) {
      const float w0 = w[k], w1 = w[k + 1], w2 = w[k + 2], w3 = w[k + 3];
      for (int t = 0; t < p.T; t++) {
        device const bfloat* xr = x + (size_t)t * p.K + hk * K2 + k;
        acc[t] += w0 * float(xr[0]) + w1 * float(xr[1]) + w2 * float(xr[2]) + w3 * float(xr[3]);
      }
    }
  }
  for (int t = 0; t < p.T; t++) {
    const float v = simd_sum(acc[t]);
    if (lane == 0) part[sg][t] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hk == 0 && lane < (uint)p.T && n < p.N) y[(size_t)lane * p.N + n] = part[0][lane] + part[1][lane];
}

// glm_route_plan: moe_route_glm for rows 0..T-1 (simdgroup t routes row t, the same code) then moe_plan_given's plan
// (thread 0, the same loop) in one 256-thread threadgroup; T <= 8.
struct GlmRoutePlanArgs { int E, k, stride; float scale; int bf16_logits; int T, dedup; };
kernel void glm_route_plan(device const float* logits [[buffer(0)]],
                           device int* idx [[buffer(1)]],
                           device float* wt [[buffer(2)]],
                           device float* sgate [[buffer(3)]],
                           device const float* bias [[buffer(4)]],
                           device int* plan [[buffer(5)]],
                           constant GlmRoutePlanArgs& p [[buffer(6)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup short mark[512];
  const int NU = p.T * p.k;
  for (int i = tid; i < p.E; i += 256) mark[i] = -1;
  if ((int)sg < p.T) {
    const int t = sg;
    device const float* lg = logits + (size_t)t * p.stride;
    if (p.E == 256 && !GLM_ROUTE_DYN) glm_route_row<8>(lg, bias, idx, wt, sgate, p.E, p.k, p.scale, p.bf16_logits, t, lane);
    else glm_route_row<0>(lg, bias, idx, wt, sgate, p.E, p.k, p.scale, p.bf16_logits, t, lane);
  }
  device int* upick = plan + 1 + NU;
  for (int i = tid; i < NU * 8; i += 256) upick[i] = -1;
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (tid != 0) return;
  int c = 0;
  for (int q = 0; q < NU; q++) {
    const int e = idx[q];
    int u;
    if (!p.dedup) u = c++;
    else if (mark[e] < 0) { mark[e] = short(c); u = c++; }
    else u = mark[e];
    plan[1 + u] = e;
    upick[u * 8 + q / p.k] = q % p.k;
  }
  plan[0] = c;
}

// glm53-decode step 3 (GLM_DN_PAR): moe_dn2's down projection + combine with every slot in parallel. moe_dn2 gives one
// output h a simdgroup whose four 8-lane groups walk slots j = g, g + 4, g + 8 in turn (3 dependent passes for GLM's
// 8 routed + 1 shared slots; ~470 GB/s at one row). Here one output h has a 96-thread threadgroup: 12 eight-lane groups,
// group j <= k computes slot j's dot with moe_dn2's exact lane partition, order and in-group reduction; then one thread
// forms moe_dn2's sums in its order: acc_g = ((0 + w_g d_g) + w_{g+4} d_{g+4}) + w_{g+8} d_{g+8}, total
// (acc_0 + acc_1) + (acc_2 + acc_3). Same expressions, meant to give the same bits (checked by dumps).
// Routed down: MoeW [E][H][I] 4-bit; shared down: QLinear [H][I] 4-bit (xr). grid: threadgroups (H, T), 96 threads.
inline float glm_dot16_4(device const uchar* w, int k, thread const float* x, int xr) {
  float q = 0;
  const uint2 u = *(device const uint2*)(w + k / 2) ^ uint2(uint(xr & 15) * 0x11111111u);
#pragma unroll
  for (int i = 0; i < 8; i++) q += float((u.x >> (4 * i)) & 15u) * x[i] + float((u.y >> (4 * i)) & 15u) * x[8 + i];
  return q;
}
inline float glm_ld16(device const bfloat* p, thread float* x) {
  float s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) { x[i] = p[i]; s += x[i]; }
  return s;
}
struct GlmDnArgs { int k, I, H, xr, assign; };
kernel void glm_dn_par(device const bfloat* act [[buffer(0)]], device const int* ridx [[buffer(1)]],
                       device const float* rw [[buffer(2)]], device const float* rsg [[buffer(3)]],
                       device const uchar* EW [[buffer(4)]], device const bfloat* ES [[buffer(5)]],
                       device const bfloat* EBi [[buffer(6)]], device const uchar* SW [[buffer(7)]],
                       device const bfloat* SS [[buffer(8)]], device const bfloat* SBi [[buffer(9)]],
                       device bfloat* out [[buffer(10)]], constant GlmDnArgs& p [[buffer(11)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float dj[12];
  const int t = tg.y, I = p.I, H = p.H, R = (p.k + 1) * I, h = tg.x;
  const int G = I / 64, j = tid / 8, sub = lane % 8;
  device const bfloat* ar = act + (size_t)t * R;
  if (j <= p.k) {
    float d = 0;
    device const bfloat* xj = ar + j * I;
    if (j < p.k) {
      const size_t r = (size_t)ridx[t * p.k + j] * H + h;
      device const uchar* w = EW + r * I * 4 / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = glm_ld16(xj + k, xv);
        d += float(ES[r * G + k / 64]) * glm_dot16_4(w, k, xv, 0) + float(EBi[r * G + k / 64]) * sx;
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * 4 / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = glm_ld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * glm_dot16_4(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    if (sub == 0) dj[j] = float(bfloat(d));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float a[4];
  for (int g = 0; g < 4; g++) {
    float acc = 0;
    for (int jj = g; jj <= p.k; jj += 4) acc += (jj < p.k ? rw[t * p.k + jj] : rsg[t]) * dj[jj];
    a[g] = acc;
  }
  const float tot = (a[0] + a[1]) + (a[2] + a[3]);
  device bfloat& o = out[(size_t)t * H + h];
  o = p.assign ? bfloat(tot) : bfloat(float(o) + float(bfloat(tot)));
}

// glm53-decode step 4 (GLM_OPROJ_SK): GLM-5.3's attention output projection (K = 64 x 256 = 16,384, N = 6,144) at M <= 2
// rows as a split-K matvec. qmv4 there runs 768 threadgroups that each walk all 16,384 columns (~109 us per call,
// ~470 GB/s). glm_qmv4_sk: qmv4's per-lane arithmetic (16 values a lane, x pre-scaled by 16^-j, 4 output rows per
// simdgroup) over the K slice tg.z of SK (each slice a multiple of 512 columns); fp32 partials part[z][m][n].
// glm_sk_comb: x[m][n] = bf16(((p_0 + p_1) + ...) + x[m][n]) in slice order (deterministic, batch invariant per row).
// grid: threadgroups (ceil(M / R), ceil(N / 8), SK), 64 threads; comb threads (N, M).
struct GlmSkArgs { int M, N, K, xr, SK; };
template <int R>
kernel void glm_qmv4_sk(device const bfloat* A [[buffer(0)]], device const uint* Wq [[buffer(1)]],
                        device const bfloat* S [[buffer(2)]], device const bfloat* Bz [[buffer(3)]],
                        device float* part [[buffer(4)]], constant GlmSkArgs& p [[buffer(5)]],
                        uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr int ROWS = 4, VPT = 16, BLOCK = 32 * VPT, GQ = 64;
  const int M = p.M, N = p.N, K = p.K;
  const int row0 = tg.y * 8 + sg * ROWS, m0 = tg.x * R;
  if (row0 >= N) return;
  const int KS = K / p.SK, kb = tg.z * KS, ke = kb + KS;
  const int kq = K / 4, kg = K / GQ;
  device const ushort* ws = (device const ushort*)Wq + (size_t)row0 * kq + kb / 4 + lane * 4;
  device const bfloat* sp = S + (size_t)row0 * kg + kb / GQ + lane / 4;
  device const bfloat* bp = Bz + (size_t)row0 * kg + kb / GQ + lane / 4;
  device const bfloat* xp = A + (size_t)m0 * K + kb + lane * VPT;
  float res[R][ROWS];
#pragma unroll
  for (int r = 0; r < R; r++)
#pragma unroll
    for (int j = 0; j < ROWS; j++) res[r][j] = 0;
  for (int k = kb; k < ke; k += BLOCK) {
    float xt[R][VPT], xs[R];
#pragma unroll
    for (int r = 0; r < R; r++) {
      xs[r] = 0;
      bool ok = m0 + r < M;
#pragma unroll
      for (int i = 0; i < VPT; i += 4) {
        float a0 = ok ? float(xp[r * K + i]) : 0.f, a1 = ok ? float(xp[r * K + i + 1]) : 0.f;
        float a2 = ok ? float(xp[r * K + i + 2]) : 0.f, a3 = ok ? float(xp[r * K + i + 3]) : 0.f;
        xs[r] += a0 + a1 + a2 + a3;
        xt[r][i] = a0;
        xt[r][i + 1] = a1 / 16.f;
        xt[r][i + 2] = a2 / 256.f;
        xt[r][i + 3] = a3 / 4096.f;
      }
    }
#pragma unroll
    for (int j = 0; j < ROWS; j++) {
      if (row0 + j >= N) break;
      device const ushort* w = ws + (size_t)j * kq;
      const ushort xr = ushort(p.xr);
      ushort w0 = w[0] ^ xr, w1 = w[1] ^ xr, w2 = w[2] ^ xr, w3 = w[3] ^ xr;
      float s = sp[(size_t)j * kg], b = bp[(size_t)j * kg];
#pragma unroll
      for (int r = 0; r < R; r++) {
        float acc = xt[r][0] * (w0 & 0xf) + xt[r][1] * (w0 & 0xf0) + xt[r][2] * (w0 & 0xf00) + xt[r][3] * (w0 & 0xf000) +
                    xt[r][4] * (w1 & 0xf) + xt[r][5] * (w1 & 0xf0) + xt[r][6] * (w1 & 0xf00) + xt[r][7] * (w1 & 0xf000) +
                    xt[r][8] * (w2 & 0xf) + xt[r][9] * (w2 & 0xf0) + xt[r][10] * (w2 & 0xf00) + xt[r][11] * (w2 & 0xf000) +
                    xt[r][12] * (w3 & 0xf) + xt[r][13] * (w3 & 0xf0) + xt[r][14] * (w3 & 0xf00) + xt[r][15] * (w3 & 0xf000);
        res[r][j] += s * acc + b * xs[r];
      }
    }
    ws += BLOCK / 4;
    sp += BLOCK / GQ;
    bp += BLOCK / GQ;
    xp += BLOCK;
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
#pragma unroll
    for (int j = 0; j < ROWS; j++) {
      float v = simd_sum(res[r][j]);
      int m = m0 + r, n = row0 + j;
      if (lane != 0 || m >= M || n >= N) continue;
      part[((size_t)tg.z * M + m) * N + n] = v;
    }
  }
}
template [[host_name("glm_qmv4_sk_r1")]] kernel void glm_qmv4_sk<1>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, constant GlmSkArgs&, uint3, uint, uint);
template [[host_name("glm_qmv4_sk_r2")]] kernel void glm_qmv4_sk<2>(device const bfloat*, device const uint*,
    device const bfloat*, device const bfloat*, device float*, constant GlmSkArgs&, uint3, uint, uint);
kernel void glm_sk_comb(device const float* part [[buffer(0)]], device bfloat* x [[buffer(1)]],
                        constant GlmSkArgs& p [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int n = gid.x, m = gid.y;
  if (n >= p.N || m >= p.M) return;
  float v = part[(size_t)m * p.N + n];
  for (int z = 1; z < p.SK; z++) v += part[((size_t)z * p.M + m) * p.N + n];
  device bfloat& o = x[(size_t)m * p.N + n];
  o = p.xr >= 0x10000 ? bfloat(v) : bfloat(v + float(o));  // xr bit 16: mode 0 (write, as qmv4 m0); else add (m1)
}

// glm53-decode step 5 (GLM_AU_SG): absorb and unembed for steps of T <= 8 rows with one simdgroup per weight row,
// the weights read once for every row (glm_absorb / glm_unembed: one thread per output walking its whole row,
// ~250 / ~210 GB/s at one row). Per lane: s * sum(q_i x_i) + b * sum(x_i) over its values of one 64-group, then
// simd_sum; fp32 throughout, bf16 output as before (exact class; a different summation order).
// absorb: qa[t][h][c] = sum_{d<192} q_nope[t][h][d] * We[h][c][d] (We row = 24 words: lanes 0..23 one word each),
//         qa[t][h][512 + i] = q_pe (copied by the c >= 512 threads of the old kernel: here lanes of the extra rows).
// grid: threadgroups (512 / 8 + 1, NH), 256 threads (8 simdgroups, one weight row c each; the extra group copies q_pe).
template <int TM>
kernel void glm_absorb_sg(device const bfloat* qb [[buffer(0)]], device const uint* W [[buffer(1)]],
                          device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                          device bfloat* qa [[buffer(4)]], constant GlmArgs& a [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  const int h = tg.y, T = a.T;
  if ((int)tg.x == DL / 8) {  // q_pe copy: 64 values per row
    for (int e = tid; e < T * DR; e += 256) {
      const int t = e / DR, i = e % DR;
      qa[((size_t)t * NH + h) * DK + DL + i] = qb[(size_t)t * a.qb_stride + h * (DN + DR) + DN + i];
    }
    return;
  }
  const int c = tg.x * 8 + sg;
  const size_t r = (size_t)h * DL + c;
  float acc[TM];
  for (int t = 0; t < TM; t++) acc[t] = 0;
  if (lane < DN / 8) {
    const uint w = W[r * (DN / 8) + lane];
    const float s = S[r * (DN / 64) + lane / 8], b = B[r * (DN / 64) + lane / 8];
    for (int t = 0; t < TM; t++) {
      if (t >= T) break;
      device const bfloat* q = qb + (size_t)t * a.qb_stride + h * (DN + DR) + lane * 8;
      float qx = 0, sx = 0;
      for (int i = 0; i < 8; i++) { const float x = q[i]; qx += float((w >> (4 * i)) & 15u) * x; sx += x; }
      acc[t] = s * qx + b * sx;
    }
  }
  for (int t = 0; t < TM; t++) {
    if (t >= T) break;
    const float v = simd_sum(acc[t]);
    if (lane == 0) qa[((size_t)t * NH + h) * DK + c] = bfloat(v);
  }
}
// unembed: out[t][h * 256 + j] = sum_{c<512} ol[t][h][c] * Wu[h][j][c] (row = 64 words: lane l words 2l, 2l + 1, group
// l / 4). grid: threadgroups (256 / 8, NH), 256 threads (one weight row j per simdgroup).
template <int TM>
kernel void glm_unembed_sg(device const bfloat* ol [[buffer(0)]], device const uint* W [[buffer(1)]],
                           device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                           device bfloat* out [[buffer(4)]], constant GlmArgs& a [[buffer(5)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  const int h = tg.y, j = tg.x * 8 + sg, T = a.T;
  const size_t r = (size_t)h * DV + j;
  const uint2 w = *(device const uint2*)(W + r * (DL / 8) + 2 * lane);
  const float s = S[r * (DL / 64) + lane / 4], b = B[r * (DL / 64) + lane / 4];
  float acc[TM];
  for (int t = 0; t < TM; t++) {
    acc[t] = 0;
    if (t >= T) continue;
    device const bfloat* x = ol + ((size_t)t * NH + h) * DL + lane * 16;
    float qx = 0, sx = 0;
    for (int i = 0; i < 8; i++) { const float v = x[i]; qx += float((w.x >> (4 * i)) & 15u) * v; sx += v; }
    for (int i = 0; i < 8; i++) { const float v = x[8 + i]; qx += float((w.y >> (4 * i)) & 15u) * v; sx += v; }
    acc[t] = s * qx + b * sx;
  }
  for (int t = 0; t < TM; t++) {
    if (t >= T) break;
    const float v = simd_sum(acc[t]);
    if (lane == 0) out[(size_t)t * NH * DV + h * DV + j] = bfloat(v);
  }
}
#define GLM_AU(TM) \
  template [[host_name("glm_absorb_sg_t" #TM)]] kernel void glm_absorb_sg<TM>(device const bfloat*, device const uint*, \
      device const bfloat*, device const bfloat*, device bfloat*, constant GlmArgs&, uint2, uint, uint, uint); \
  template [[host_name("glm_unembed_sg_t" #TM)]] kernel void glm_unembed_sg<TM>(device const bfloat*, device const uint*, \
      device const bfloat*, device const bfloat*, device bfloat*, constant GlmArgs&, uint2, uint, uint);
GLM_AU(1)
GLM_AU(2)
GLM_AU(4)
GLM_AU(8)

// glm53-decode step 3b (GLM_DN_PAR=2): the MoE down projection + combine with every weight row read by a whole
// simdgroup in 32-byte lane loads (moe_dn2 / glm_dn_par read each 1 KB row in 64-byte segments: 8 lanes x 8 bytes).
// Threadgroup = one simdgroup per slot (8 routed + shared) x 4 outputs h0..h0+3; lane l holds the 64 activations of
// group l (I = 2,048 = 32 groups of 64) and reads its group's 32 bytes of each row: s * sum(q x) + b * sum(x), then
// simd_sum -> bf16 d (as moe_dn2 rounds it). Combine: tot = sum_j w_j d_j in slot order, out = bf16(o + bf16(tot)).
// Exact class (fp32; a different summation order than moe_dn2). grid: threadgroups (H / 4, T), 32 * (k + 1) threads.
struct GlmDn2Args { int k, I, H, xr; };
kernel void glm_dn_rows(device const bfloat* act [[buffer(0)]], device const int* ridx [[buffer(1)]],
                        device const float* rw [[buffer(2)]], device const float* rsg [[buffer(3)]],
                        device const uchar* EW [[buffer(4)]], device const bfloat* ES [[buffer(5)]],
                        device const bfloat* EBi [[buffer(6)]], device const uchar* SW [[buffer(7)]],
                        device const bfloat* SS [[buffer(8)]], device const bfloat* SBi [[buffer(9)]],
                        device bfloat* out [[buffer(10)]], constant GlmDn2Args& p [[buffer(11)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float dj[4][12];
  const int t = tg.y, I = p.I, H = p.H, h0 = tg.x * 4, j = sg, G = I / 64;
  device const bfloat* xr = act + ((size_t)t * (p.k + 1) + j) * I + lane * 64;
  float xv[64], sx = 0;
#pragma unroll
  for (int i = 0; i < 64; i++) { xv[i] = xr[i]; sx += xv[i]; }
  const bool routed = j < p.k;
  const size_t rb = routed ? (size_t)ridx[t * p.k + j] * H : 0;
  const uint xm = routed ? 0u : uint(p.xr & 15) * 0x11111111u;
  for (int hh = 0; hh < 4; hh++) {
    const int h = h0 + hh;
    const size_t r = routed ? rb + h : (size_t)h;
    device const uchar* W = routed ? EW : SW;
    const float s = routed ? float(ES[r * G + lane]) : float(SS[r * G + lane]);
    const float b = routed ? float(EBi[r * G + lane]) : float(SBi[r * G + lane]);
    device const uint4* wp = (device const uint4*)(W + r * (I / 2) + lane * 32);
    const uint4 u0 = wp[0] ^ uint4(xm), u1 = wp[1] ^ uint4(xm);
    const uint w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    float q = 0;
#pragma unroll
    for (int a = 0; a < 8; a++)
#pragma unroll
      for (int i = 0; i < 8; i++) q += float((w[a] >> (4 * i)) & 15u) * xv[8 * a + i];
    const float d = simd_sum(s * q + b * sx);
    if (lane == 0) dj[hh][j] = float(bfloat(d));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid >= 4) return;
  const int h = h0 + tid;
  float tot = 0;
  for (int jj = 0; jj <= p.k; jj++) tot += (jj < p.k ? rw[t * p.k + jj] : rsg[t]) * dj[tid][jj];
  device bfloat& o = out[(size_t)t * H + h];
  o = bfloat(float(o) + float(bfloat(tot)));
}

// glm53-decode step 3c (GLM_GU_ROWS): moe_gu2's gate/up SwiGLU with 32-byte lane loads: lane l takes groups l, l + 32,
// l + 64 of the K = 6,144 row (64 values, one scale / bias each), so a simdgroup reads 1 KB of a row per step instead
// of 256 B. Plan, slots, shared expert and the output rounding as moe_gu2 (act = bf16(bf16(silu(bf16 g))) * bf16 u)).
// Exact class (fp32; a different summation order). grid: threadgroups (I / 8, T * k + T), 256 threads. TM >= T.
struct GlmGuArgs { int k, I, K, xr, T; };
template <int TM>
kernel void glm_gu_rows(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                        device const uchar* EW [[buffer(2)]], device const bfloat* ES [[buffer(3)]],
                        device const bfloat* EBi [[buffer(4)]], device const uchar* SW [[buffer(5)]],
                        device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                        device bfloat* act [[buffer(8)]], constant GlmGuArgs& p [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, T = p.T, kk = p.k, NU = T * kk, I = p.I, K = p.K, G = K / 64;
  const int n = tg.x * 8 + sg;
  if (n >= I) return;
  int pick[TM];
  bool shared = u >= NU;
  size_t rg, ru;
  device const uchar* W;
  device const bfloat* Sc;
  device const bfloat* Bi;
  uint xm = 0;
  if (shared) {
    const int t = u - NU;
    for (int i = 0; i < TM; i++) pick[i] = i == t ? kk : -1;
    rg = n; ru = n + I; W = SW; Sc = SS; Bi = SBi; xm = uint(p.xr & 15) * 0x11111111u;
  } else {
    if (u >= plan[0]) return;
    const int e = plan[1 + u];
    device const int* upick = plan + 1 + NU + u * 8;
    for (int i = 0; i < TM; i++) pick[i] = i < T ? upick[i] : -1;
    rg = (size_t)e * 2 * I + n; ru = rg + I; W = EW; Sc = ES; Bi = EBi;
  }
  float ag[TM], au[TM];
  for (int t = 0; t < TM; t++) ag[t] = au[t] = 0;
  for (int gq = lane; gq < G; gq += 32) {
    const float sgv = Sc[rg * G + gq], bgv = Bi[rg * G + gq], suv = Sc[ru * G + gq], buv = Bi[ru * G + gq];
    device const uint4* wg = (device const uint4*)(W + rg * (K / 2) + gq * 32);
    device const uint4* wu = (device const uint4*)(W + ru * (K / 2) + gq * 32);
    const uint4 g0 = wg[0] ^ uint4(xm), g1 = wg[1] ^ uint4(xm), u0 = wu[0] ^ uint4(xm), u1 = wu[1] ^ uint4(xm);
    const uint wgw[8] = {g0.x, g0.y, g0.z, g0.w, g1.x, g1.y, g1.z, g1.w};
    const uint wuw[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
    for (int t = 0; t < TM; t++) {
      if (pick[t] < 0) continue;
      device const bfloat* xr = x + (size_t)t * K + gq * 64;
      float dg = 0, du = 0, sx = 0;
#pragma unroll
      for (int a = 0; a < 8; a++)
#pragma unroll
        for (int i = 0; i < 8; i++) {
          const float xv = xr[8 * a + i];
          sx += xv;
          dg += float((wgw[a] >> (4 * i)) & 15u) * xv;
          du += float((wuw[a] >> (4 * i)) & 15u) * xv;
        }
      ag[t] += sgv * dg + bgv * sx;
      au[t] += suv * du + buv * sx;
    }
  }
  for (int t = 0; t < TM; t++) {
    if (pick[t] < 0) continue;
    const float g = float(bfloat(simd_sum(ag[t]))), uu = float(bfloat(simd_sum(au[t])));
    if (lane == 0) act[((size_t)t * (kk + 1) + pick[t]) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
  }
}
template [[host_name("glm_gu_rows_t1")]] kernel void glm_gu_rows<1>(device const bfloat*, device const int*, device const uchar*,
    device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,
    constant GlmGuArgs&, uint2, uint, uint);
template [[host_name("glm_gu_rows_t2")]] kernel void glm_gu_rows<2>(device const bfloat*, device const int*, device const uchar*,
    device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,
    constant GlmGuArgs&, uint2, uint, uint);
template [[host_name("glm_gu_rows_t4")]] kernel void glm_gu_rows<4>(device const bfloat*, device const int*, device const uchar*,
    device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,
    constant GlmGuArgs&, uint2, uint, uint);
template [[host_name("glm_gu_rows_t8")]] kernel void glm_gu_rows<8>(device const bfloat*, device const int*, device const uchar*,
    device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*,
    constant GlmGuArgs&, uint2, uint, uint);

// glm53-decode step 2b (GLM_ROUTE_FUSE=2): the router GEMV split over K: one 256-thread threadgroup per expert row, its
// 8 simdgroups take K / 8 consecutive columns each (4 values a lane per 128-column step), simd_sum, then the 8 partials
// added in simdgroup order (glm_router16w: 2 simdgroups walk K / 2 each, ~20 us per call at one row). fp32 logits; a
// different summation order than moe_router16 (exact class). grid: threadgroups N, 256 threads; T <= 8.
kernel void glm_router_sk(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                          device float* y [[buffer(2)]], constant GlmRouterArgs& p [[buffer(3)]],
                          uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][8];
  const int n = tg, KS = p.K / 8, k0 = sg * KS;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  device const bfloat* w = W + (size_t)n * p.K + k0;
  for (int k = lane * 4; k < KS; k += 128) {
    const float w0 = w[k], w1 = w[k + 1], w2 = w[k + 2], w3 = w[k + 3];
    for (int t = 0; t < p.T; t++) {
      device const bfloat* xr = x + (size_t)t * p.K + k0 + k;
      acc[t] += w0 * float(xr[0]) + w1 * float(xr[1]) + w2 * float(xr[2]) + w3 * float(xr[3]);
    }
  }
  for (int t = 0; t < p.T; t++) {
    const float v = simd_sum(acc[t]);
    if (lane == 0) part[sg][t] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0 && lane < (uint)p.T) {
    float v = part[0][lane];
    for (int i = 1; i < 8; i++) v += part[i][lane];
    y[(size_t)lane * p.N + n] = v;
  }
}
