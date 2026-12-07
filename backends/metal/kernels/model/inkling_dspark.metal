// Inkling 2 Mini's DSpark drafter (mtp.safetensors), branch inkling, 22 Nov 2026. Host: src/models/inkling/dspark.h.
// Reference: oMLX 0.8.2 omlx/patches/inkling2/dspark.py + omlx/speculative/dflash/drafter.py (_draft_batched,
// selection.select_markov). The drafter only proposes: the target verifies every token, so its arithmetic decides the
// acceptance rate, never the output. Weights are the checkpoint's bf16 (not requantized); sums and softmaxes in f32.
// Compiled without fast math (build.sh), like inkling.metal.
#include <metal_stdlib>
using namespace metal;
#include "models/inkling/dspark_args.h"

inline float tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint nsg) {
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0;
  for (uint i = 0; i < nsg; i++) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- context taps -> 4 mixtures: m_i = rms_norm(sum_j alpha[i][j] tap[r][j], w_i) (bf16), i = 0..2 the draft
// layers (mix[i][r]), 3 the Markov head (its ring: mk[slot][pos % cap]). One threadgroup of 256 per row.
kernel void ink_ds_mix(device const bfloat* taps [[buffer(0)]], device const float* alpha [[buffer(1)]],
                       device const bfloat* w0 [[buffer(2)]], device const bfloat* w1 [[buffer(3)]],
                       device const bfloat* w2 [[buffer(4)]], device const bfloat* w3 [[buffer(5)]],
                       device bfloat* mix [[buffer(6)]], constant DsMix& a [[buffer(7)]],
                       device bfloat* mk [[buffer(8)]], device const int* rpos [[buffer(9)]],
                       device const int* rseq [[buffer(10)]], device const int* sslot [[buffer(11)]],
                       uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* t = taps + (size_t)r * 4 * a.D;
  for (int i = 0; i < 4; i++) {
    device const bfloat* w = i == 0 ? w0 : i == 1 ? w1 : i == 2 ? w2 : w3;
    float ss = 0;
    for (int d = tid; d < a.D; d += 256) {
      float m = 0;
      for (int j = 0; j < 4; j++) m = fma(float(t[j * a.D + d]), alpha[i * 4 + j], m);
      ss = fma(m, m, ss);
    }
    const float rs = precise::rsqrt(tg_sum(ss, red, lane, sg, 8) / a.D + a.eps);
    for (int d = tid; d < a.D; d += 256) {
      float m = 0;
      for (int j = 0; j < 4; j++) m = fma(float(t[j * a.D + d]), alpha[i * 4 + j], m);
      const bfloat o = bfloat(float(w[d]) * (m * rs));
      if (i < 3) mix[((size_t)i * a.rows + r) * a.D + d] = o;
      else mk[((size_t)sslot[rseq[r]] * a.cap + rpos[r] % a.cap) * a.D + d] = o;
    }
  }
}

// RoPE (non-traditional: halves), theta^(-2i/Dh), on a head in threadgroup memory x[Dh]; thread d returns its output.
inline float rope_at(threadgroup const float* x, int d, int Dh, int pos, float theta) {
  const int half_ = Dh / 2, i = d % half_;
  const float inv = precise::pow(theta, -(float)(2 * i) / (float)Dh);
  const float ang = (float)pos * inv, c = precise::cos(ang), s = precise::sin(ang);
  const float x1 = x[i], x2 = x[i + half_];
  return d < half_ ? x1 * c - x2 * s : x1 * s + x2 * c;
}

// ---- context K / V into the per-slot rings: k = rope(rms_norm_head(kv[r][h], k_norm_ctx), pos), v = kv[r][Hkv Dh + h].
// grid (Hkv, T, layers), Dh threads. kv rows [T][layers... per layer buffer stride a.kv_layer][2 Hkv Dh].
kernel void ink_ds_ctx_store(device const bfloat* kv [[buffer(0)]], device const bfloat* knorm [[buffer(1)]],
                             device bfloat* RK [[buffer(2)]], device bfloat* RV [[buffer(3)]],
                             device int* tag [[buffer(4)]], device const int* rpos [[buffer(5)]],
                             device const int* rseq [[buffer(6)]], device const int* sslot [[buffer(7)]],
                             constant DsCtx& a [[buffer(8)]], uint3 tg [[threadgroup_position_in_grid]],
                             uint d [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                             uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4], x[256];
  const int h = tg.x, r = tg.y, l = tg.z, pos = rpos[r], slot = sslot[rseq[r]];
  device const bfloat* row = kv + (size_t)l * a.kv_layer + (size_t)r * 2 * a.Hkv * a.Dh;
  const float k = float(row[h * a.Dh + d]);
  const float ss = tg_sum(k * k, red, lane, sg, a.Dh / 32);
  x[d] = float(knorm[l * a.Dh + d]) * (k * precise::rsqrt(ss / a.Dh + a.eps));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float ko = rope_at(x, d, a.Dh, pos, a.theta);
  const size_t o = ((((size_t)slot * a.L + l) * a.Hkv + h) * a.cap + (pos % a.cap)) * a.Dh + d;
  RK[o] = bfloat(ko);
  RV[o] = row[(a.Hkv + h) * a.Dh + d];
  if (l == 0 && h == 0 && d == 0) tag[(size_t)slot * a.cap + (pos % a.cap)] = pos;
}

// ---- block inputs: row 8b: embed_norm(embed[anchor[b]]); rows 8b+1 .. 8b+7: mask_embed. f32 [R][D].
kernel void ink_ds_embed(device const int* anchor [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                         device const bfloat* w [[buffer(2)]], device const bfloat* mask [[buffer(3)]],
                         device float* X [[buffer(4)]], constant DsBlk& a [[buffer(5)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const int b = r / a.W, j = r % a.W;
  device float* x = X + (size_t)r * a.D;
  if (j) {
    for (int d = tid; d < a.D; d += 256) x[d] = float(mask[d]);
    return;
  }
  device const bfloat* e = E + (size_t)anchor[b] * a.D;
  float ss = 0;
  for (int d = tid; d < a.D; d += 256) { const float v = float(e[d]); ss = fma(v, v, ss); }
  const float rs = precise::rsqrt(tg_sum(ss, red, lane, sg, 8) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) x[d] = float(w[d]) * (float(e[d]) * rs);
}

// ---- block q / k: per-head RMS norm (q_norm / k_norm) and RoPE at position pos[b] + j. qkv rows [R][(H + 2 Hkv) Dh]
// bf16. grid (H + Hkv, R), Dh threads: q -> Q f32 [R][H][Dh], k -> BK bf16 [R][Hkv][Dh].
kernel void ink_ds_qk(device const bfloat* qkv [[buffer(0)]], device const bfloat* qn [[buffer(1)]],
                      device const bfloat* kn [[buffer(2)]], device float* Q [[buffer(3)]],
                      device bfloat* BK [[buffer(4)]], device const int* pos [[buffer(5)]],
                      constant DsBlk& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint d [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4], x[256];
  const int h = tg.x, r = tg.y, b = r / a.W, j = r % a.W;
  const int ld = (a.H + 2 * a.Hkv) * a.Dh;
  const float v = float(qkv[(size_t)r * ld + h * a.Dh + d]);
  const float ss = tg_sum(v * v, red, lane, sg, a.Dh / 32);
  const bool isq = h < a.H;
  x[d] = float(isq ? qn[d] : kn[d]) * (v * precise::rsqrt(ss / a.Dh + a.eps));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float o = rope_at(x, d, a.Dh, pos[b] + j, a.theta);
  if (isq) Q[((size_t)r * a.H + h) * a.Dh + d] = o;
  else BK[((size_t)r * a.Hkv + (h - a.H)) * a.Dh + d] = bfloat(o);
}

// ---- block attention: every block row attends the slot's ring rows with tag in [pos - win, pos) and the W block keys
// of its sequence (no causal mask). One threadgroup per (KV head, row), 128 threads, the G = H / Hkv query heads of the
// KV head together. Scores in threadgroup memory (cap + W per head), f32 softmax; out bf16 [R][H][Dh].
kernel void ink_ds_attn(device const float* Q [[buffer(0)]], device const bfloat* BK [[buffer(1)]],
                        device const bfloat* qkv [[buffer(2)]], device const bfloat* RK [[buffer(3)]],
                        device const bfloat* RV [[buffer(4)]], device const int* tag [[buffer(5)]],
                        device const int* pos [[buffer(6)]], device const int* slots [[buffer(7)]],
                        device bfloat* O [[buffer(8)]], constant DsBlk& a [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  constexpr int G = 3, DH = 128, NT = 128;
  threadgroup float q[G][DH], sc[G][1088], red[4], stat[2][G];
  const int kh = tg.x, r = tg.y, b = r / a.W, p = pos[b], slot = slots[b];
  const int nk = a.cap + a.W;
  const int ld = (a.H + 2 * a.Hkv) * a.Dh;
  for (int g = 0; g < G; g++) q[g][tid] = Q[((size_t)r * a.H + kh * G + g) * DH + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat* rk = RK + (((size_t)slot * a.L + a.layer) * a.Hkv + kh) * a.cap * DH;
  device const bfloat* rv = RV + (((size_t)slot * a.L + a.layer) * a.Hkv + kh) * a.cap * DH;
  device const int* tg_ = tag + (size_t)slot * a.cap;
  float mx[G] = {-INFINITY, -INFINITY, -INFINITY};
  for (int k = tid; k < nk; k += NT) {
    bool ok;
    device const bfloat* kr;
    if (k < a.cap) {
      const int t = tg_[k];
      ok = t >= 0 && t < p && t >= p - a.win;
      kr = rk + (size_t)k * DH;
    } else {
      ok = true;
      kr = BK + ((size_t)(b * a.W + (k - a.cap)) * a.Hkv + kh) * DH;
    }
    for (int g = 0; g < G; g++) {
      float s = -INFINITY;
      if (ok) {
        float acc = 0;
        for (int d = 0; d < DH; d += 4) acc += dot(float4(*(device const bfloat4*)(kr + d)), *(threadgroup const float4*)&q[g][d]);
        s = acc * a.scale;
      }
      sc[g][k] = s;
      mx[g] = max(mx[g], s);
    }
  }
  for (int g = 0; g < G; g++) {
    float m = simd_max(mx[g]);
    if (lane == 0) red[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) stat[0][g] = max(max(red[0], red[1]), max(red[2], red[3]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  float z[G] = {0, 0, 0};
  for (int k = tid; k < nk; k += NT)
    for (int g = 0; g < G; g++) {
      const float e = precise::exp(sc[g][k] - stat[0][g]);
      sc[g][k] = e;
      z[g] += e;
    }
  for (int g = 0; g < G; g++) {
    const float t = tg_sum(z[g], red, lane, sg, NT / 32);
    if (tid == 0) stat[1][g] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float acc[G] = {0, 0, 0};
  for (int k = 0; k < nk; k++) {
    float v;
    if (k < a.cap) {
      if (sc[0][k] == 0.f && sc[1][k] == 0.f && sc[2][k] == 0.f) continue;  // masked (exp(-inf)) or underflow
      v = float(rv[(size_t)k * DH + tid]);
    } else {
      v = float(qkv[(size_t)(b * a.W + (k - a.cap)) * ld + (a.H + a.Hkv + kh) * DH + tid]);
    }
    for (int g = 0; g < G; g++) acc[g] = fma(sc[g][k], v, acc[g]);
  }
  for (int g = 0; g < G; g++) O[((size_t)r * a.H + kh * G + g) * DH + tid] = bfloat(acc[g] / stat[1][g]);
}

// ---- h += y (f32 or bf16 y). grid (n).
kernel void ink_ds_add(device float* H [[buffer(0)]], device const float* Y [[buffer(1)]],
                       constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) H[i] += Y[i];
}
kernel void ink_ds_add_b16(device float* H [[buffer(0)]], device const bfloat* Y [[buffer(1)]],
                           constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) H[i] += float(Y[i]);
}

// ---- SwiGLU (SiLU): hh[r][i] = silu(g) * u from gu [R][2I] = [gate | up]. grid (I, R).
kernel void ink_ds_silu(device const bfloat* GU [[buffer(0)]], device bfloat* Hh [[buffer(1)]],
                        constant int& I [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  if ((int)gid.x >= I) return;
  const float g = float(GU[(size_t)gid.y * 2 * I + gid.x]), u = float(GU[(size_t)gid.y * 2 * I + I + gid.x]);
  Hh[(size_t)gid.y * I + gid.x] = bfloat(g / (1.f + precise::exp(-g)) * u);
}

// ---- final norm of the mask rows: row 8b+j (j >= 1) -> out row 7b + j - 1 (bf16, the head's and the Markov head's
// input). One threadgroup of 256 per mask row (grid B * (W - 1)).
kernel void ink_ds_norm_out(device const float* X [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                            device bfloat* Y [[buffer(2)]], constant DsBlk& a [[buffer(3)]],
                            uint o [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const int b = o / (a.W - 1), j = o % (a.W - 1) + 1;
  device const float* x = X + ((size_t)b * a.W + j) * a.D;
  float ss = 0;
  for (int d = tid; d < a.D; d += 256) ss = fma(x[d], x[d], ss);
  const float rs = precise::rsqrt(tg_sum(ss, red, lane, sg, 8) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) Y[(size_t)o * a.D + d] = bfloat(float(w[d]) * (x[d] * rs));
}

// ---- Markov step input: in[b] = [state (rank) | markov_w1[prev[b]] (rank) | dh[b][step] (D) | rows_f[b] (D)] bf16.
// rows_f[b] = the Markov mixture of the sequence's newest committed context row (position pos[b] - 1, from the slot's
// Markov ring). grid (B), 256.
kernel void ink_ds_mk_in(device const bfloat* state [[buffer(0)]], device const bfloat* w1 [[buffer(1)]],
                         device const int* prev [[buffer(2)]], device const bfloat* dh [[buffer(3)]],
                         device const bfloat* mkr [[buffer(4)]], device const int* pos [[buffer(5)]],
                         device const int* slots [[buffer(8)]],
                         device bfloat* IN [[buffer(6)]], constant DsMk& a [[buffer(7)]],
                         uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  device bfloat* o = IN + (size_t)b * (2 * a.rank + 2 * a.D);
  for (int i = tid; i < a.rank; i += 256) {
    o[i] = state[b * a.rank + i];
    o[a.rank + i] = w1[(size_t)prev[b] * a.rank + i];
  }
  device const bfloat* h = dh + ((size_t)b * (a.W - 1) + a.step) * a.D;
  device const bfloat* f = mkr + ((size_t)slots[b] * a.ring + (pos[b] - 1) % a.ring) * a.D;
  for (int d = tid; d < a.D; d += 256) {
    o[2 * a.rank + d] = h[d];
    o[2 * a.rank + a.D + d] = f[d];
  }
}

// ---- Markov GRU-style update (selection.select_markov / Inkling2MarkovHead.apply_step_logits): proj = P[b] + bias
// (f32); gate = bf16(sigmoid(proj[0:r])); state = bf16(bf16(gate state) + bf16(bf16(1 - gate) bf16(tanh(proj[r:2r]))));
// latent = bf16(tanh(proj[2r:3r])). grid (B), rank threads. A new block starts from state 0 (reset by the host).
kernel void ink_ds_mk_gate(device const float* P [[buffer(0)]], device const bfloat* bias [[buffer(1)]],
                           device bfloat* state [[buffer(2)]], device bfloat* latent [[buffer(3)]],
                           constant DsMk& a [[buffer(4)]], uint b [[threadgroup_position_in_grid]],
                           uint i [[thread_index_in_threadgroup]]) {
  device const float* p = P + (size_t)b * 3 * a.rank;
  const float g = float(bfloat(1.f / (1.f + precise::exp(-(p[i] + float(bias[i]))))));
  const float th = float(bfloat(precise::tanh(p[a.rank + i] + float(bias[a.rank + i]))));
  const float kept = float(bfloat(g * float(state[b * a.rank + i])));
  const float blend = float(bfloat(float(bfloat(1.f - g)) * th));
  state[b * a.rank + i] = bfloat(kept + blend);
  latent[b * a.rank + i] = bfloat(precise::tanh(p[2 * a.rank + i] + float(bias[2 * a.rank + i])));
}

// ---- proposal: l = cap tanh((base[b][step] + markov[b] + fold_bias) / cap) over the unpadded vocabulary, argmax
// (ties: the lower id). prev[b] = drafts[b][step] = the pick. grid (B), 1024 threads.
// MAP (INK_DVOCAB): base / mk / fbias hold a.Vu compacted ids in ascending id order, map[v] = the id (so the lowest
// index is still the lowest id on ties); the pick is map[v].
template <typename TB, bool MAP>
kernel void ink_ds_pick(device const TB* base [[buffer(0)]], device const float* mk [[buffer(1)]],
                        device const float* fbias [[buffer(2)]], device int* prev [[buffer(3)]],
                        device int* drafts [[buffer(4)]], constant DsMk& a [[buffer(5)]],
                        device const int* map [[buffer(6)]],
                        uint b [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bv[32];
  threadgroup int bi[32];
  device const TB* x = base + ((size_t)b * (a.W - 1) + a.step) * a.Vu;
  device const float* m = mk + (size_t)b * a.Vu;
  float best = -INFINITY;
  int arg = 0x7fffffff;
  for (int v = tid; v < a.Vu; v += 1024) {
    const float l = precise::tanh((float(x[v]) + m[v] + fbias[v]) / a.cap) * a.cap;
    if (l > best) { best = l; arg = v; }  // v increases: the first max is the lowest id
  }
  for (int off = 16; off; off >>= 1) {
    const float ob = simd_shuffle_down(best, off);
    const int oi = simd_shuffle_down(arg, off);
    if (ob > best || (ob == best && oi < arg)) { best = ob; arg = oi; }
  }
  if (lane == 0) { bv[sg] = best; bi[sg] = arg; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float B = bv[0];
    int I = bi[0];
    for (int i = 1; i < 32; i++)
      if (bv[i] > B || (bv[i] == B && bi[i] < I)) { B = bv[i]; I = bi[i]; }
    if (MAP) I = map[I];
    prev[b] = I;
    drafts[b * (a.W - 1) + a.step] = I;
  }
}
#define INK_DS_PICK(NAME, TB, MAP)                                                                                \
  template [[host_name(NAME)]] kernel void ink_ds_pick<TB, MAP>(device const TB*, device const float*,             \
      device const float*, device int*, device int*, constant DsMk&, device const int*, uint, uint, uint, uint);
INK_DS_PICK("ink_ds_pick", float, false)
INK_DS_PICK("ink_ds_pick_b16", bfloat, false)
INK_DS_PICK("ink_ds_pick_map", float, true)
INK_DS_PICK("ink_ds_pick_b16_map", bfloat, true)
