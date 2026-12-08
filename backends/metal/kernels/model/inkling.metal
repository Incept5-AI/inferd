// Inkling 2 Mini (thinkingmachines, inkling2_loop) kernels, correctness first (branch inkling, 22 Nov 2026).
// Reference: transformers 5.24.0 models/inkling2_loop/modeling_inkling2_loop.py, run in fp32 by gate/refs/ref_inkling.py.
// Every kernel computes in fp32. Activations at the inputs and outputs of the bf16 linears and the quantized experts
// are bf16 (what the NAX GEMMs take, as transformers' bf16 path); the residual stream, block states, attention-residual
// softmaxes, short convolutions, attention scores/probabilities, router and message gates stay fp32.
// Compiled without fast math (build.sh): precise exp/tanh/rsqrt/log, no reassociation.
#include <metal_stdlib>
using namespace metal;
#include "models/inkling/args.h"

inline float sigm(float x) { return 1.f / (1.f + precise::exp(-x)); }

// Threadgroup sum over 256 threads (8 simdgroups); every thread gets the total, summed in a fixed order.
inline float tg_sum256(float v, threadgroup float* red, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0;
  for (int i = 0; i < 8; i++) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// n sums at once (n <= 24): the same arithmetic as n tg_sum256 calls in a row (each value: simd_sum, then red[0..7]
// added in order), with one barrier pair instead of n. red holds 8 n floats.
inline void tg_sum256_n(thread float* v, int n, threadgroup float* red, uint lane, uint sg) {
  for (int j = 0; j < n; j++) {
    const float t = simd_sum(v[j]);
    if (lane == 0) red[j * 8 + sg] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = 0; j < n; j++) {
    float t = 0;
    for (int i = 0; i < 8; i++) t += red[j * 8 + i];
    v[j] = t;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// ---- embed: X[r] = embed_norm(embed[tok[r]]) (f32). One threadgroup of 256 per row.
kernel void ink_embed(device const int* tok [[buffer(0)]], device const bfloat* E [[buffer(1)]],
                      device const bfloat* w [[buffer(2)]], device float* X [[buffer(3)]],
                      constant InkRow& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* e = E + (size_t)tok[r] * a.D;
  float ss = 0;
  for (int d = tid; d < a.D; d += 256) { const float v = float(e[d]); ss = fma(v, v, ss); }
  const float rs = precise::rsqrt(tg_sum256(ss, red, lane, sg) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) X[(size_t)r * a.D + d] = float(w[d]) * (float(e[d]) * rs);
}

// Image rows (inkling-vision, from lane mm-ink): row rows[i] of X takes the bf16 embeds row i instead of the normalised
// token embedding.
kernel void ink_embed_rows(device const int* rows [[buffer(0)]], device const bfloat* src [[buffer(1)]],
                           device float* X [[buffer(2)]], constant InkRow& a [[buffer(3)]],
                           uint i [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  device const bfloat* s = src + (size_t)i * a.D;
  device float* x = X + (size_t)rows[i] * a.D;
  for (int d = tid; d < a.D; d += 256) x[d] = float(s[d]);
}

// ---- block attention residual (Inkling2LoopBlockAttentionResidual / MessageAttentionResidual):
// states = blocks[0 .. nb-1] (stride blk_stride floats) + the partial state P; each is RMS-normalised (no gamma, eps);
// out[q][r] = sum_i softmax_i(Q[q] . n_i / sqrt(D)) n_i for each of the Q queries (out stride out_stride floats).
kernel void ink_attnres(device const float* B [[buffer(0)]], device const float* P [[buffer(1)]],
                        device const float* Qw [[buffer(2)]], device float* O [[buffer(3)]],
                        constant InkRow& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  // The reductions of all states (and then of all queries x states) are batched (tg_sum256_n): the same sums as one
  // tg_sum256 each, so the same bits, with 2 barrier pairs instead of ns + Q ns.
  threadgroup float red[8 * 24];
  const int ns = a.nb + 1;  // <= 6, Q <= 4
  float inv[6];
  for (int i = 0; i < ns; i++) {
    device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : P + (size_t)r * a.D;
    float ss = 0;
    for (int d = tid; d < a.D; d += 256) ss = fma(s[d], s[d], ss);
    inv[i] = ss;
  }
  tg_sum256_n(inv, ns, red, lane, sg);
  for (int i = 0; i < ns; i++) inv[i] = precise::rsqrt(inv[i] / a.D + a.eps);
  const float scale = 1.f / precise::sqrt((float)a.D);
  float sc[24];
  for (int q = 0; q < a.Q; q++) {
    device const float* qv = Qw + (size_t)q * a.D;
    for (int i = 0; i < ns; i++) {
      device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : P + (size_t)r * a.D;
      float dt = 0;
      for (int d = tid; d < a.D; d += 256) dt = fma(qv[d], s[d] * inv[i], dt);
      sc[q * ns + i] = dt;
    }
  }
  tg_sum256_n(sc, a.Q * ns, red, lane, sg);
  for (int q = 0; q < a.Q; q++) {
    thread float* c = sc + q * ns;
    float m = -INFINITY;
    for (int i = 0; i < ns; i++) { c[i] = c[i] * scale; m = max(m, c[i]); }
    float z = 0;
    for (int i = 0; i < ns; i++) { c[i] = precise::exp(c[i] - m); z += c[i]; }
    for (int i = 0; i < ns; i++) c[i] = c[i] / z;
    device float* o = O + (size_t)q * a.out_stride + (size_t)r * a.D;
    for (int d = tid; d < a.D; d += 256) {
      float acc = 0;
      for (int i = 0; i < ns; i++) {
        device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : P + (size_t)r * a.D;
        acc = fma(c[i], s[d] * inv[i], acc);
      }
      o[d] = acc;
    }
  }
}

// ---- RMSNorm with a bf16 weight: f32 in, bf16 out (a linear's input) and optionally f32 out (the router's input).
kernel void ink_rmsnorm(device const float* X [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                        device bfloat* Yb [[buffer(2)]], device float* Yf [[buffer(3)]],
                        constant InkRow& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const float* x = X + (size_t)r * a.D;
  float ss = 0;
  for (int d = tid; d < a.D; d += 256) ss = fma(x[d], x[d], ss);
  const float rs = precise::rsqrt(tg_sum256(ss, red, lane, sg) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) {
    const float y = float(w[d]) * (x[d] * rs);
    Yb[(size_t)r * a.D + d] = bfloat(y);
    if (a.Q) Yf[(size_t)r * a.D + d] = y;
  }
}

// ---- bf16 GEMV / small GEMM: C[m][n] = sum_k A[m][k] W[n][k] (f32 accumulate, fixed order); K % 256 == 0.
// One simdgroup per output n (lanes over K, 8 values each), up to R rows per threadgroup (one weight read per R rows);
// MODE 0 bf16 out, 2 f32 out. Every row's sum is the same expression whatever R and M (R = 4 or 8 give the same bits:
// the verify rows of a drafted step equal one-row decode). grid (ceil(M / R), ceil(N / 8)), 256 threads.
template <int MODE, int R>
kernel void ink_mv16(device const bfloat* A [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                     device void* Cv [[buffer(2)]], constant InkMv& p [[buffer(3)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg.y * 8 + sg, m0 = tg.x * R;
  if (n >= p.N) return;
  device const bfloat* w = W + (size_t)n * p.K;
  float acc[R];
  for (int i = 0; i < R; i++) acc[i] = 0;
  for (int k = lane * 8; k < p.K; k += 256) {
    const float4 w0 = float4(*(device const bfloat4*)(w + k)), w1 = float4(*(device const bfloat4*)(w + k + 4));
    for (int i = 0; i < R; i++) {
      if (m0 + i >= p.M) break;
      device const bfloat* x = A + (size_t)(m0 + i) * p.lda + k;
      const float4 x0 = float4(*(device const bfloat4*)x), x1 = float4(*(device const bfloat4*)(x + 4));
      acc[i] += dot(w0, x0) + dot(w1, x1);
    }
  }
  for (int i = 0; i < R; i++) {
    if (m0 + i >= p.M) break;
    const float v = simd_sum(acc[i]);
    if (lane != 0) continue;
    const size_t o = (size_t)(m0 + i) * p.ldc + n;
    if (MODE == 2) ((device float*)Cv)[o] = v;
    else ((device bfloat*)Cv)[o] = bfloat(v);
  }
}
#define INK_MV16(NAME, MODE, R)                                                                                     \
  template [[host_name(NAME)]] kernel void ink_mv16<MODE, R>(device const bfloat*, device const bfloat*, device void*, \
                                                            constant InkMv&, uint2, uint, uint);
INK_MV16("ink_mv16_m0", 0, 4)
INK_MV16("ink_mv16_m2", 2, 4)
INK_MV16("ink_mv16_r8_m0", 0, 8)
INK_MV16("ink_mv16_r8_m2", 2, 8)
INK_MV16("ink_mv16_r16_m0", 0, 16)  // 9-16 rows in one weight read (P2, 28 Nov: the 16-row verify budget)
INK_MV16("ink_mv16_r16_m2", 2, 16)

// ---- `fast` preset (INK_W8, an approximation): 8-bit copies of the bf16 attention projections / the head, quantized
// at load (symmetric int8, one half scale per 64 weights of a row: w ~ s q). Same shape and per-row expression as
// ink_mv16 (lanes over K, 8 values each; acc += s (w0 . x0 + w1 . x1)), so verify rows still equal one-row decode.
template <int MODE, int R>
kernel void ink_mv8(device const bfloat* A [[buffer(0)]], device const char* W [[buffer(1)]],
                    device void* Cv [[buffer(2)]], constant InkMv& p [[buffer(3)]], device const half* S [[buffer(4)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg.y * 8 + sg, m0 = tg.x * R;
  if (n >= p.N) return;
  device const char* w = W + (size_t)n * p.K;
  device const half* sc = S + (size_t)n * (p.K / 64);
  float acc[R];
  for (int i = 0; i < R; i++) acc[i] = 0;
  for (int k = lane * 8; k < p.K; k += 256) {
    const float4 w0 = float4(*(device const char4*)(w + k)), w1 = float4(*(device const char4*)(w + k + 4));
    const float s = float(sc[k / 64]);
    for (int i = 0; i < R; i++) {
      if (m0 + i >= p.M) break;
      device const bfloat* x = A + (size_t)(m0 + i) * p.lda + k;
      const float4 x0 = float4(*(device const bfloat4*)x), x1 = float4(*(device const bfloat4*)(x + 4));
      acc[i] = fma(s, dot(w0, x0) + dot(w1, x1), acc[i]);
    }
  }
  for (int i = 0; i < R; i++) {
    if (m0 + i >= p.M) break;
    const float v = simd_sum(acc[i]);
    if (lane != 0) continue;
    const size_t o = (size_t)(m0 + i) * p.ldc + n;
    if (MODE == 2) ((device float*)Cv)[o] = v;
    else ((device bfloat*)Cv)[o] = bfloat(v);
  }
}
#define INK_MV8(NAME, MODE, R)                                                                                      \
  template [[host_name(NAME)]] kernel void ink_mv8<MODE, R>(device const bfloat*, device const char*, device void*, \
                                                           constant InkMv&, device const half*, uint2, uint, uint);
INK_MV8("ink_mv8_m0", 0, 4)
INK_MV8("ink_mv8_m2", 2, 4)
INK_MV8("ink_mv8_r8_m0", 0, 8)
INK_MV8("ink_mv8_r8_m2", 2, 8)
INK_MV8("ink_mv8_r16_m0", 0, 16)
INK_MV8("ink_mv8_r16_m2", 2, 16)

// ---- loop message gate (Inkling2LoopMessageGate), part 1: d[r] = Wd . [rms(h), rms(m)] (rank R, f32).
kernel void ink_gate_down(device const float* H [[buffer(0)]], device const float* M [[buffer(1)]],
                          device const bfloat* Wd [[buffer(2)]], device float* Dd [[buffer(3)]],
                          constant InkGate& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  threadgroup float g[2 * 2304];
  device const float* h = H + (size_t)r * a.D;
  device const float* m = M + (size_t)r * a.D;
  float sh = 0, sm = 0;
  for (int d = tid; d < a.D; d += 256) { sh = fma(h[d], h[d], sh); sm = fma(m[d], m[d], sm); }
  const float ih = precise::rsqrt(tg_sum256(sh, red, lane, sg) / a.D + a.eps);
  const float im = precise::rsqrt(tg_sum256(sm, red, lane, sg) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) { g[d] = h[d] * ih; g[a.D + d] = m[d] * im; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int o = sg; o < a.R; o += 8) {
    device const bfloat* w = Wd + (size_t)o * 2 * a.D;
    float acc = 0;
    for (int k = lane; k < 2 * a.D; k += 32) acc = fma(float(w[k]), g[k], acc);
    acc = simd_sum(acc);
    if (lane == 0) Dd[(size_t)r * a.R + o] = acc;
  }
}
// part 2: out = (1 - tanh(Wf d)) h + tanh(Wg d) m. grid (D, T).
kernel void ink_gate_mix(device const float* H [[buffer(0)]], device const float* M [[buffer(1)]],
                         device const float* Dd [[buffer(2)]], device const bfloat* Wf [[buffer(3)]],
                         device const bfloat* Wg [[buffer(4)]], device float* O [[buffer(5)]],
                         constant InkGate& a [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, r = gid.y;
  if (c >= a.D) return;
  device const float* d = Dd + (size_t)r * a.R;
  float f = 0, gn = 0;
  for (int k = 0; k < a.R; k++) {
    f = fma(float(Wf[(size_t)c * a.R + k]), d[k], f);
    gn = fma(float(Wg[(size_t)c * a.R + k]), d[k], gn);
  }
  f = precise::tanh(f);
  gn = precise::tanh(gn);
  const size_t i = (size_t)r * a.D + c;
  O[i] = (1.f - f) * H[i] + gn * M[i];
}

// ---- q and relative states: q[r][h] = l2clip(q * scale) (x tau(pos) in the global layers), the same for the
// relative states with their own scale and threshold. One simdgroup per (row, head): grid (H, T), 32 threads.
inline float logscale(int pos, float alpha, float n_floor) {
  return 1.f + alpha * precise::log(max((float)(pos + 1) / n_floor, 1.f));
}
kernel void ink_qprep(device const bfloat* G [[buffer(0)]], device const bfloat* qs [[buffer(1)]],
                      device const bfloat* rsw [[buffer(2)]], device const int* rpos [[buffer(3)]],
                      device float* Qo [[buffer(4)]], device float* Ro [[buffer(5)]],
                      constant InkQ& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const int h = tg.x, r = tg.y;
  const float tau = a.logscale ? logscale(rpos[r], a.alpha, a.n_floor) : 1.f;
  device const bfloat* q = G + (size_t)r * a.ldq + h * a.Dh;
  float v[4], ss = 0;
  for (int i = 0; i < 4; i++) {
    const int d = lane * 4 + i;
    v[i] = float(q[d]) * float(qs[h * a.Dh + d]);
    ss = fma(v[i], v[i], ss);
  }
  const float nq = precise::sqrt(simd_sum(ss));
  const float fq = min(a.thr_q / (nq + 1e-6f), 1.f);
  for (int i = 0; i < 4; i++) Qo[((size_t)r * a.H + h) * a.Dh + lane * 4 + i] = (v[i] * fq) * tau;
  device const bfloat* rr = G + (size_t)r * a.ldq + a.ldr + h * a.Dr;
  const float x = lane < a.Dr ? float(rr[lane]) * float(rsw[h * a.Dr + lane]) : 0.f;
  const float nr = precise::sqrt(simd_sum(x * x));
  const float fr = min(a.thr_r / (nr + 1e-6f), 1.f);
  if (lane < a.Dr) Ro[((size_t)r * a.H + h) * a.Dr + lane] = (x * fr) * tau;
}

// ---- K/V short convolution + head norm, written to the cache. One threadgroup per (row, KV head), Dh threads.
// static:  y = (sum_j w[c][j] x[t - 3 + j] + x[t]) / sqrt(k + 1)
// dynamic: y = (sum_lag x[t - lag] (sw[lag][c] + dyn[t][h * 4 + lag]) + x[t]) / sqrt(2k + 1)
// keys: L2 clip per head (threshold); values: RMS norm per head without gamma. x before the step comes from the
// conv state st[slot][app][3][C] (oldest first).
inline float conv_x(device const bfloat* L, int ld, device const float* st, int C, int r, int loc, int lag, int c) {
  return lag <= loc ? float(L[(size_t)(r - lag) * ld + c]) : st[(3 - (lag - loc)) * C + c];
}
kernel void ink_kv_conv(device const bfloat* L [[buffer(0)]], device const float* ST [[buffer(1)]],
                        device const float* w [[buffer(2)]], device bfloat* cache [[buffer(3)]],
                        device const int* rseq [[buffer(4)]], device const int* rpos [[buffer(5)]],
                        device const int* rloc [[buffer(6)]], device const int* sslot [[buffer(7)]],
                        constant InkKv& a [[buffer(8)]], uint2 tg [[threadgroup_position_in_grid]],
                        uint c0 [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4];
  const int h = tg.x, r = tg.y, c = h * a.Dh + c0;
  const int slot = sslot[rseq[r]], loc = rloc[r], pos = rpos[r];
  device const float* st = ST + ((size_t)slot * a.napps + a.app) * 3 * a.C;
  float acc = 0;
  if (a.dyn) {
    // w = static taps [4][C]; dynamic taps at L[r][dyn_off + h * 4 + lag]
    for (int lag = 0; lag < 4; lag++) {
      const float tap = w[lag * a.C + c] + float(L[(size_t)r * a.ld + a.dyn_off + h * 4 + lag]);
      acc = fma(conv_x(L, a.ld, st, a.C, r, loc, lag, c), tap, acc);
    }
  } else {
    // w = conv1d taps [C][4]: w[c][j] multiplies x[t - 3 + j]
    for (int j = 0; j < 4; j++) acc = fma(w[c * 4 + j], conv_x(L, a.ld, st, a.C, r, loc, 3 - j, c), acc);
  }
  const float y = (acc + float(L[(size_t)r * a.ld + c])) / a.div;
  float ss = simd_sum(y * y);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  ss = 0;
  for (int i = 0; i < (int)(a.Dh / 32); i++) ss += red[i];
  float o;
  if (a.is_key) o = y * min(a.thr / (precise::sqrt(ss) + 1e-6f), 1.f);
  else o = y * precise::rsqrt(ss / a.Dh + a.eps);
  cache[(((size_t)slot * a.cap + (pos % a.cap)) * a.Hkv + h) * a.Dh + c0] = bfloat(o);
}

// ---- conv state update: the last 3 inputs of each sequence (old state, then this step's rows). grid (C, S).
// A sequence with stape[s] >= 0 (a drafted verify block) leaves its state alone: its rows go to the tape at row
// stape[s] (f32 [napps][4 kinds][trows][tD]) and ink_conv_commit applies the accepted ones after the host decides.
template <typename T>
kernel void ink_conv_state(device const T* L [[buffer(0)]], device float* ST [[buffer(1)]],
                           device const int* srow0 [[buffer(2)]], device const int* sn [[buffer(3)]],
                           device const int* sslot [[buffer(4)]], constant InkState& a [[buffer(5)]],
                           device const int* stape [[buffer(6)]], device float* tape [[buffer(7)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, s = gid.y;
  if (c >= a.C) return;
  const int n = sn[s], r0 = srow0[s];
  if (a.trows && stape[s] >= 0) {
    device float* t = tape + ((size_t)(a.app * 4 + a.kind) * a.trows + stape[s]) * a.tD;
    for (int i = 0; i < n; i++) t[(size_t)i * a.tD + c] = float(L[(size_t)(r0 + i) * a.ld + c]);
    return;
  }
  device float* st = ST + ((size_t)sslot[s] * a.napps + a.app) * 3 * a.C;
  float old[3] = {st[c], st[a.C + c], st[2 * a.C + c]};
  float nw[3];
  for (int i = 0; i < 3; i++) {
    const int k = n - 3 + i;  // index into this step's rows (negative: from the old state)
    nw[i] = k >= 0 ? float(L[(size_t)(r0 + k) * a.ld + c]) : old[3 + k];
  }
  for (int i = 0; i < 3; i++) st[i * a.C + c] = nw[i];
}
template [[host_name("ink_conv_state_b16")]] kernel void ink_conv_state<bfloat>(device const bfloat*, device float*,
    device const int*, device const int*, device const int*, constant InkState&, device const int*, device float*, uint2);
template [[host_name("ink_conv_state_f32")]] kernel void ink_conv_state<float>(device const float*, device float*,
    device const int*, device const int*, device const int*, constant InkState&, device const int*, device float*, uint2);

// ---- drafted verify rollback: state = the last 3 of (state, the first keep[i] tape rows), for every app and conv
// kind (0 k, 1 v: C = kvC; 2 post-attention, 3 post-MLP: C = D). The same values ink_conv_state writes for a step of
// keep rows. grid (D, n, napps * 4); ck[i] = {slot, tape row, keep}.
kernel void ink_conv_commit(device float* SK [[buffer(0)]], device float* SV [[buffer(1)]],
                            device float* SA [[buffer(2)]], device float* SM [[buffer(3)]],
                            device const float* tape [[buffer(4)]], device const int* ck [[buffer(5)]],
                            constant InkState& a [[buffer(6)]], uint3 gid [[thread_position_in_grid]]) {
  const int c = gid.x, i = gid.y, app = gid.z / 4, kind = gid.z % 4;
  const int C = kind < 2 ? a.C : a.ld;  // a.C = kvC, a.ld = D
  if (c >= C) return;
  const int slot = ck[3 * i], t0 = ck[3 * i + 1], n = ck[3 * i + 2];
  device float* ST = kind == 0 ? SK : kind == 1 ? SV : kind == 2 ? SA : SM;
  device float* st = ST + ((size_t)slot * a.napps + app) * 3 * C;
  device const float* t = tape + ((size_t)(app * 4 + kind) * a.trows + t0) * a.tD;
  float old[3] = {st[c], st[C + c], st[2 * C + c]};
  float nw[3];
  for (int j = 0; j < 3; j++) {
    const int k = n - 3 + j;
    nw[j] = k >= 0 ? t[(size_t)k * a.tD + c] : old[3 + k];
  }
  for (int j = 0; j < 3; j++) st[j * C + c] = nw[j];
}

// ---- drafter taps: Y[r][j][d] = bf16(X[r][d]) (the partial block sum entering a target layer visit, or the final
// norm output). grid (D, T).
kernel void ink_tap_f32(device const float* X [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                        constant int2& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, r = gid.y, D = a.x;
  if (d >= D) return;
  Y[((size_t)r * 4 + a.y) * D + d] = bfloat(X[(size_t)r * D + d]);
}
kernel void ink_tap_b16(device const bfloat* X [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                        constant int2& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, r = gid.y, D = a.x;
  if (d >= D) return;
  Y[((size_t)r * 4 + a.y) * D + d] = X[(size_t)r * D + d];
}

// ---- post-attention / post-MLP short convolution on the residual width: c = (conv(x) + x) / sqrt(5);
// out = add ? base + c : c. grid (C, T).
template <typename T>
kernel void ink_post_conv(device const T* X [[buffer(0)]], device const float* ST [[buffer(1)]],
                          device const float* w [[buffer(2)]], device const float* base [[buffer(3)]],
                          device float* O [[buffer(4)]], device const int* rseq [[buffer(5)]],
                          device const int* rloc [[buffer(6)]], device const int* sslot [[buffer(7)]],
                          constant InkConv& a [[buffer(8)]], uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, r = gid.y;
  if (c >= a.C) return;
  const int loc = rloc[r];
  device const float* st = ST + ((size_t)sslot[rseq[r]] * a.napps + a.app) * 3 * a.C;
  float acc = 0;
  for (int j = 0; j < 4; j++) {
    const int lag = 3 - j;
    const float x = lag <= loc ? float(X[(size_t)(r - lag) * a.C + c]) : st[(3 - (lag - loc)) * a.C + c];
    acc = fma(w[c * 4 + j], x, acc);
  }
  const size_t i = (size_t)r * a.C + c;
  const float y = (acc + float(X[i])) / a.div;
  O[i] = a.add ? base[i] + y : y;
}
template [[host_name("ink_post_conv_b16")]] kernel void ink_post_conv<bfloat>(device const bfloat*, device const float*,
    device const float*, device const float*, device float*, device const int*, device const int*, device const int*,
    constant InkConv&, uint2);
template [[host_name("ink_post_conv_f32")]] kernel void ink_post_conv<float>(device const float*, device const float*,
    device const float*, device const float*, device float*, device const int*, device const int*, device const int*,
    constant InkConv&, uint2);

// ---- attention with a hidden-state-conditioned relative bias and per-token sinks (no RoPE).
// One threadgroup per (row, KV head): H / Hkv simdgroups, one per query head; keys in chunks of 32 (one per lane),
// online softmax in f32. score = q . k * scale + bias(dist), bias(dist) = rs . proj[:, dist] for dist < rel_extent
// (0 beyond); window > 0: only dist < window. The sink is one extra logit with a zero value. The output is multiplied
// by sigmoid(gate) and written bf16 (the o projection's input).
kernel void ink_attn(device const float* Q [[buffer(0)]], device const float* RS [[buffer(1)]],
                     device const bfloat* proj [[buffer(2)]], device const bfloat* G [[buffer(3)]],
                     device const bfloat* kc [[buffer(4)]], device const bfloat* vc [[buffer(5)]],
                     device bfloat* O [[buffer(6)]], device const int* rseq [[buffer(7)]],
                     device const int* rpos [[buffer(8)]], device const int* sslot [[buffer(9)]],
                     constant InkAttn& a [[buffer(10)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[3][128];
  threadgroup float btab[3][1024];
  threadgroup float pr[3][32];
  const int kh = tg.x, r = tg.y, h = kh * (a.H / a.Hkv) + sg;
  const int pos = rpos[r], slot = sslot[rseq[r]];
  for (int d = lane; d < a.Dh; d += 32) qs[sg][d] = Q[((size_t)r * a.H + h) * a.Dh + d];
  float rsv[16];
  for (int j = 0; j < a.Dr; j++) rsv[j] = RS[((size_t)r * a.H + h) * a.Dr + j];
  for (int d = lane; d < a.rel_extent; d += 32) {
    float b = 0;
    for (int j = 0; j < a.Dr; j++) b = fma(rsv[j], float(proj[j * a.rel_extent + d]), b);
    btab[sg][d] = b;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float sink = float(G[(size_t)r * a.ldg + a.sink_off + h]);
  float m = sink, l = 1.f;
  float acc[4] = {0, 0, 0, 0};
  const int lo = a.window > 0 ? max(0, pos - a.window + 1) : 0;
  device const bfloat* kb = kc + (size_t)slot * a.cap * a.Hkv * a.Dh + kh * a.Dh;
  device const bfloat* vb = vc + (size_t)slot * a.cap * a.Hkv * a.Dh + kh * a.Dh;
  const size_t rstride = (size_t)a.Hkv * a.Dh;
  for (int k0 = lo; k0 <= pos; k0 += 32) {
    const int kp = k0 + (int)lane;
    float s = -INFINITY;
    if (kp <= pos) {
      device const bfloat* k = kb + (size_t)(kp % a.cap) * rstride;
      float dt = 0;
      for (int d = 0; d < a.Dh; d += 4) dt += dot(float4(*(device const bfloat4*)(k + d)), float4(qs[sg][d], qs[sg][d + 1], qs[sg][d + 2], qs[sg][d + 3]));
      const int dist = pos - kp;
      s = dt * a.scale + (dist < a.rel_extent ? btab[sg][dist] : 0.f);
    }
    const float cm = simd_max(s);
    const float mn = max(m, cm);
    const float corr = precise::exp(m - mn);
    const float p = kp <= pos ? precise::exp(s - mn) : 0.f;
    l = l * corr + simd_sum(p);
    for (int i = 0; i < 4; i++) acc[i] *= corr;
    pr[sg][lane] = p;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int nk = min(32, pos - k0 + 1);
    for (int j = 0; j < nk; j++) {
      const float pj = pr[sg][j];
      device const bfloat* v = vb + (size_t)((k0 + j) % a.cap) * rstride + lane * 4;
      const float4 vv = float4(*(device const bfloat4*)v);
      acc[0] = fma(pj, vv.x, acc[0]); acc[1] = fma(pj, vv.y, acc[1]);
      acc[2] = fma(pj, vv.z, acc[2]); acc[3] = fma(pj, vv.w, acc[3]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    m = mn;
  }
  const float il = 1.f / l;
  for (int i = 0; i < 4; i++) {
    const int d = lane * 4 + i;
    const float g = sigm(float(G[(size_t)r * a.ldg + a.gate_off + h * a.Dh + d]));
    O[((size_t)r * a.H + h) * a.Dh + d] = bfloat((acc[i] * il) * g);
  }
}

// ---- router: sigmoid(x . W) (f32), top-k of score + bias (ties: the lower expert), weights renormalised x scale.
// One threadgroup of 256 per row; E <= 256, K <= 16.
kernel void ink_route(device const float* X [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device int* idx [[buffer(3)]],
                      device float* wt [[buffer(4)]], constant InkRoute& a [[buffer(5)]],
                      uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sc[256];
  device const float* x = X + (size_t)r * a.D;
  for (int e = sg; e < a.E; e += 8) {
    device const bfloat* w = W + (size_t)e * a.D;
    float acc = 0;
    for (int k = lane; k < a.D; k += 32) acc = fma(float(w[k]), x[k], acc);
    acc = simd_sum(acc);
    if (lane == 0) sc[e] = sigm(acc);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  int sel[16];
  float sum = 0;
  for (int j = 0; j < a.K; j++) {
    int best = -1;
    float bv = -INFINITY;
    for (int e = 0; e < a.E; e++) {
      bool used = false;
      for (int i = 0; i < j; i++) used |= sel[i] == e;
      if (used) continue;
      const float v = sc[e] + bias[e];
      if (v > bv) { bv = v; best = e; }
    }
    sel[j] = best;
    sum += sc[best];
  }
  for (int j = 0; j < a.K; j++) {
    idx[r * a.K + j] = sel[j];
    wt[r * a.K + j] = sc[sel[j]] / (sum + 1e-20f) * a.route_scale;
  }
}

// ---- softcapped SwiGLU on interleaved gate/up rows: h = cg tanh(g / cg) sigmoid(g) cu tanh(u / cu). grid (I, R).
kernel void ink_swiglu(device const bfloat* GU [[buffer(0)]], device bfloat* Hh [[buffer(1)]],
                       constant InkAct& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, r = gid.y;
  if (i >= a.I) return;
  const float g = float(GU[(size_t)r * 2 * a.I + 2 * i]), u = float(GU[(size_t)r * 2 * a.I + 2 * i + 1]);
  const float y = (precise::tanh(g / a.cap_g) * a.cap_g) * sigm(g) * (precise::tanh(u / a.cap_u) * a.cap_u);
  Hh[(size_t)r * a.I + i] = bfloat(y);
}

// ---- combine: out[t] = sum_j wt[t][j] y[row(t, j)] in f32 (row = t * K + j, or inv[t * K + j] when sorted).
kernel void ink_combine(device const bfloat* Y [[buffer(0)]], device const float* wt [[buffer(1)]],
                        device const int* inv [[buffer(2)]], device float* O [[buffer(3)]],
                        constant InkComb& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, t = gid.y;
  if (c >= a.D) return;
  float acc = 0;
  for (int j = 0; j < a.K; j++) {
    const int rr = a.sorted ? inv[t * a.K + j] : t * a.K + j;
    acc = fma(wt[t * a.K + j], float(Y[(size_t)rr * a.D + c]), acc);
  }
  O[(size_t)t * a.D + c] = acc;
}

// ---- final logit softcap in place: l = cap tanh(l / cap). grid (n, rows).
kernel void ink_softcap(device float* Lg [[buffer(0)]], constant InkCap& a [[buffer(1)]],
                        uint2 gid [[thread_position_in_grid]]) {
  if ((int)gid.x >= a.n) return;
  device float& v = Lg[(size_t)gid.y * a.ld + gid.x];
  v = precise::tanh(v / a.cap) * a.cap;
}

// ---- greedy pick per logits row (after the softcap): the first index of the row's maximum, as the host's scan
// (lower index on ties; a NaN never wins). One threadgroup of 256 per row: thread t scans t, t + 256, ...; the 256
// candidates are reduced in threadgroup memory by thread 0. out[row] = {index, bits of the maximum}.
kernel void ink_argmax(device const float* Lg [[buffer(0)]], device int* out [[buffer(1)]],
                       constant InkCap& a [[buffer(2)]], uint row [[threadgroup_position_in_grid]],
                       uint t [[thread_index_in_threadgroup]]) {
  threadgroup float bv[256];
  threadgroup int bi[256];
  device const float* x = Lg + (size_t)row * a.ld;
  float v = -INFINITY;
  int k = -1;
  for (int i = t; i < a.n; i += 256) {
    const float y = x[i];
    if (y > v || (k < 0 && y == v)) { v = y; k = i; }
  }
  bv[t] = v;
  bi[t] = k;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (t) return;
  float m = -INFINITY;
  int mi = -1;
  for (int j = 0; j < 256; j++) {
    if (bi[j] < 0) continue;
    if (mi < 0 || bv[j] > m || (bv[j] == m && bi[j] < mi)) { m = bv[j]; mi = bi[j]; }
  }
  out[2 * row] = mi;
  out[2 * row + 1] = as_type<int>(m);
}

// ---- f32 copy (block states). grid (n).
kernel void ink_copy(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]],
                     constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) Y[i] = X[i];
}
kernel void ink_copy_u(device const uint* X [[buffer(0)]], device uint* Y [[buffer(1)]],
                       constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) Y[i] = X[i];
}
// ---- f32 -> bf16 (gathered-expert inputs are bf16 rows). grid (n).
kernel void ink_tobf16(device const float* X [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                       constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) Y[i] = bfloat(X[i]);
}

// ---- f32-input GEMV / small GEMM: C[m][n] = sum_k A[m][k] W[n][k], A f32, W bf16, C f32 (fixed-order f32 sums).
// The router logits (fp32 math, as transformers keeps the router in fp32) and the loop gates' rank-64 down
// projections. K % 256 == 0. grid (ceil(M / 4), ceil(N / 8)), 256 threads; one simdgroup per output n.
kernel void ink_mvf(device const float* A [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                    device float* C [[buffer(2)]], constant InkMv& p [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg.y * 8 + sg, m0 = tg.x * 4;
  if (n >= p.N) return;
  device const bfloat* w = W + (size_t)n * p.K;
  float acc[4] = {0, 0, 0, 0};
  for (int k = lane * 8; k < p.K; k += 256) {
    const float4 w0 = float4(*(device const bfloat4*)(w + k)), w1 = float4(*(device const bfloat4*)(w + k + 4));
    for (int i = 0; i < 4; i++) {
      if (m0 + i >= p.M) break;
      device const float* x = A + (size_t)(m0 + i) * p.lda + k;
      acc[i] += dot(w0, *(device const float4*)x) + dot(w1, *(device const float4*)(x + 4));
    }
  }
  for (int i = 0; i < 4; i++) {
    if (m0 + i >= p.M) break;
    const float v = simd_sum(acc[i]);
    if (lane == 0) C[(size_t)(m0 + i) * p.ldc + n] = v;
  }
}

// ---- router top-k from f32 logits: s = sigmoid(l); top-k of s + bias by rank (ties: the lower expert), weights
// s / sum(s of the chosen) x route_scale (summed in rank order). One threadgroup of E threads per row (E <= 1024).
kernel void ink_topk(device const float* Lg [[buffer(0)]], device const float* bias [[buffer(1)]],
                     device int* idx [[buffer(2)]], device float* wt [[buffer(3)]], constant InkRoute& a [[buffer(4)]],
                     uint r [[threadgroup_position_in_grid]], uint e [[thread_index_in_threadgroup]]) {
  threadgroup float v[1024], sc[1024];
  threadgroup int sel[16];
  const float s = sigm(Lg[(size_t)r * a.E + e]);
  sc[e] = s;
  v[e] = s + bias[e];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int rank = 0;
  const float me = v[e];
  for (int j = 0; j < a.E; j++) rank += (v[j] > me || (v[j] == me && j < (int)e)) ? 1 : 0;
  if (rank < a.K) sel[rank] = e;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (e != 0) return;
  float sum = 0;
  for (int j = 0; j < a.K; j++) sum += sc[sel[j]];
  for (int j = 0; j < a.K; j++) {
    idx[r * a.K + j] = sel[j];
    wt[r * a.K + j] = sc[sel[j]] / (sum + 1e-20f) * a.route_scale;
  }
}

// ---- loop gate input: G[r] = [rms(h), rms(m)] (f32 [T][2D]). One threadgroup of 256 per row.
kernel void ink_gate_cat(device const float* H [[buffer(0)]], device const float* M [[buffer(1)]],
                         device float* G [[buffer(2)]], constant InkGate& a [[buffer(3)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const float* h = H + (size_t)r * a.D;
  device const float* m = M + (size_t)r * a.D;
  float sh = 0, sm = 0;
  for (int d = tid; d < a.D; d += 256) { sh = fma(h[d], h[d], sh); sm = fma(m[d], m[d], sm); }
  const float ih = precise::rsqrt(tg_sum256(sh, red, lane, sg) / a.D + a.eps);
  const float im = precise::rsqrt(tg_sum256(sm, red, lane, sg) / a.D + a.eps);
  device float* g = G + (size_t)r * 2 * a.D;
  for (int d = tid; d < a.D; d += 256) { g[d] = h[d] * ih; g[a.D + d] = m[d] * im; }
}

// ---- split-K attention (flash-decoding): the keys of each (row, query head) in nsplit chunks of `chunk` keys, one
// threadgroup per (KV head, row, split) with H / Hkv simdgroups; partials P[(r * H + h) * nsplit + s] = {m, l, acc[Dh]}
// (l = 0, m = -inf for an empty chunk). bias(dist) = rs . projT[dist] (projT f32 [rel_extent][Dr]).
kernel void ink_attn_split(device const float* Q [[buffer(0)]], device const float* RS [[buffer(1)]],
                           device const float* projT [[buffer(2)]], device const bfloat* kc [[buffer(3)]],
                           device const bfloat* vc [[buffer(4)]], device float* P [[buffer(5)]],
                           device const int* rseq [[buffer(6)]], device const int* rpos [[buffer(7)]],
                           device const int* sslot [[buffer(8)]], constant InkSplit& a [[buffer(9)]],
                           device const int* rlist [[buffer(10)]],
                           uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                           uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float qs[3][128];
  threadgroup float pr[3][32];
  const int kh = tg.x, r = rlist[tg.y], s = tg.z, h = kh * (a.H / a.Hkv) + sg;
  const int pos = rpos[r], slot = sslot[rseq[r]];
  const int lo0 = a.window > 0 ? max(0, pos - a.window + 1) : 0;
  const int k_lo = lo0 + s * a.chunk, k_hi = min(pos, k_lo + a.chunk - 1);
  device float* out = P + ((size_t)(r * a.H + h) * a.nsplit + s) * (a.Dh + 2);
  for (int d = lane; d < a.Dh; d += 32) qs[sg][d] = Q[((size_t)r * a.H + h) * a.Dh + d];
  float rsv[16];
  for (int j = 0; j < a.Dr; j++) rsv[j] = RS[((size_t)r * a.H + h) * a.Dr + j];
  simdgroup_barrier(mem_flags::mem_threadgroup);
  float m = -INFINITY, l = 0.f;
  float acc[4] = {0, 0, 0, 0};
  device const bfloat* kb = kc + (size_t)slot * a.cap * a.Hkv * a.Dh + kh * a.Dh;
  device const bfloat* vb = vc + (size_t)slot * a.cap * a.Hkv * a.Dh + kh * a.Dh;
  const size_t rstride = (size_t)a.Hkv * a.Dh;
  for (int k0 = k_lo; k0 <= k_hi; k0 += 32) {
    const int kp = k0 + (int)lane;
    float sc = -INFINITY;
    if (kp <= k_hi) {
      device const bfloat* k = kb + (size_t)(kp % a.cap) * rstride;
      float dt = 0;
      for (int d = 0; d < a.Dh; d += 4)
        dt += dot(float4(*(device const bfloat4*)(k + d)), float4(qs[sg][d], qs[sg][d + 1], qs[sg][d + 2], qs[sg][d + 3]));
      const int dist = pos - kp;
      float b = 0;
      if (dist < a.rel_extent) {
        device const float* pt = projT + (size_t)dist * a.Dr;
        for (int j = 0; j < a.Dr; j++) b = fma(rsv[j], pt[j], b);
      }
      sc = dt * a.scale + b;
    }
    const float cm = simd_max(sc);
    const float mn = max(m, cm);
    const float corr = m == -INFINITY ? 0.f : precise::exp(m - mn);
    const float p = kp <= k_hi ? precise::exp(sc - mn) : 0.f;
    l = l * corr + simd_sum(p);
    for (int i = 0; i < 4; i++) acc[i] *= corr;
    pr[sg][lane] = p;
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const int nk = min(32, k_hi - k0 + 1);
    for (int j = 0; j < nk; j++) {
      const float pj = pr[sg][j];
      const float4 vv = float4(*(device const bfloat4*)(vb + (size_t)((k0 + j) % a.cap) * rstride + lane * 4));
      acc[0] = fma(pj, vv.x, acc[0]); acc[1] = fma(pj, vv.y, acc[1]);
      acc[2] = fma(pj, vv.z, acc[2]); acc[3] = fma(pj, vv.w, acc[3]);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    m = mn;
  }
  if (lane == 0) { out[0] = m; out[1] = l; }
  for (int i = 0; i < 4; i++) out[2 + lane * 4 + i] = acc[i];
}
// Combine the splits in order with the sink (one extra logit, zero value) and the sigmoid gate; bf16 out.
// grid (H, T), Dh threads.
kernel void ink_attn_combine(device const float* P [[buffer(0)]], device const bfloat* G [[buffer(1)]],
                             device bfloat* O [[buffer(2)]], constant InkComb2& a [[buffer(3)]],
                             device const int* rlist [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]]) {
  const int h = tg.x, r = rlist[tg.y];
  device const float* p = P + (size_t)(r * a.H + h) * a.nsplit * (a.Dh + 2);
  const float sink = float(G[(size_t)r * a.ldg + a.sink_off + h]);
  float m = sink;
  for (int s = 0; s < a.nsplit; s++) m = max(m, p[s * (a.Dh + 2)]);
  float l = precise::exp(sink - m), acc = 0;
  for (int s = 0; s < a.nsplit; s++) {
    device const float* q = p + s * (a.Dh + 2);
    if (q[1] == 0.f) continue;
    const float c = precise::exp(q[0] - m);
    l = fma(q[1], c, l);
    acc = fma(q[2 + d], c, acc);
  }
  const float g = sigm(float(G[(size_t)r * a.ldg + a.gate_off + h * a.Dh + d]));
  O[((size_t)r * a.H + h) * a.Dh + d] = bfloat((acc / l) * g);
}

// ---- tiled prefill attention: one threadgroup per (KV head, block of up to 16 consecutive rows of one sequence);
// 6 simdgroups = 3 query heads x 2 row tiles of 8. K / V tiles of 16 keys are staged once in threadgroup memory (f32)
// for all 48 query vectors; S = Q K^T and O += P V on simdgroup f32 8x8 matrices; online softmax per row (lanes 0-7)
// starting from the sink logit; bias and masks as ink_attn. Output O / l x sigmoid(gate), bf16.
// Q rows past the block (up to row0 + 15) are read but never written: Q must have 16 rows of padding.
kernel void ink_attn_tile(device const float* Q [[buffer(0)]], device const float* RS [[buffer(1)]],
                          device const float* projT [[buffer(2)]], device const bfloat* G [[buffer(3)]],
                          device const bfloat* kc [[buffer(4)]], device const bfloat* vc [[buffer(5)]],
                          device bfloat* O [[buffer(6)]], device const int* rpos [[buffer(7)]],
                          device const int* rseq [[buffer(8)]], device const int* sslot [[buffer(9)]],
                          device const int2* blocks [[buffer(10)]], constant InkTile& a [[buffer(11)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int KT = 16, LD = 132;
  threadgroup float buf[6 * 8 * 128];  // K and V tiles during the loop (2 x 16 x 132), the O tiles at the end
  threadgroup float Ps[6][8][KT];
  threadgroup float Dg[6][64];
  threadgroup float Ls[6][8];
  threadgroup float Pj[32 * 16];  // projT rows for this key tile's distances (dist_lo .. dist_lo + 30)
  threadgroup float* Ks = buf;
  threadgroup float* Vs = buf + KT * LD;
  const int kh = tg.x;
  const int2 bl = blocks[tg.y];
  const int row0 = bl.x, n = bl.y;
  const int hl = sg / 2, rb = (sg % 2) * 8, h = kh * (a.H / a.Hkv) + hl;
  const int slot = sslot[rseq[row0]];
  const int pos0 = rpos[row0], posN = rpos[row0 + n - 1];
  const int k_lo = a.window > 0 ? max(0, pos0 - a.window + 1) : 0, k_hi = posN;
  // softmax layout: lane = 4 x row (0-7 of the tile) + quarter; a quarter holds 4 of the KT = 16 keys. m and l are
  // kept (identically) by the row's 4 lanes.
  const int ri = lane / 4, q0 = (lane % 4) * 4;
  const bool mine = rb + ri < n;
  const int mpos = mine ? rpos[row0 + rb + ri] : 0;
  float rsv[16];
  for (int j = 0; j < 16; j++) rsv[j] = mine && j < a.Dr ? RS[((size_t)(row0 + rb + ri) * a.H + h) * a.Dr + j] : 0.f;
  float m = mine ? float(G[(size_t)(row0 + rb + ri) * a.ldg + a.sink_off + h]) : 0.f, l = 1.f;
  simdgroup_float8x8 Qm[16], Om[16];
  for (int t = 0; t < 16; t++) {
    simdgroup_load(Qm[t], Q + ((size_t)(row0 + rb) * a.H + h) * a.Dh + t * 8, (ulong)a.H * a.Dh);
    Om[t] = simdgroup_float8x8(0);
  }
  device const bfloat* kb = kc + (size_t)slot * a.cap * a.Hkv * a.Dh + kh * a.Dh;
  device const bfloat* vb = vc + (size_t)slot * a.cap * a.Hkv * a.Dh + kh * a.Dh;
  const size_t rstride = (size_t)a.Hkv * a.Dh;
  for (int kt = k_lo; kt <= k_hi; kt += KT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = tid; i < KT * 128; i += 192) {
      const int j = i / 128, d = i % 128, kp = kt + j;
      const bool ok = kp <= k_hi;
      Ks[j * LD + d] = ok ? float(kb[(size_t)(kp % a.cap) * rstride + d]) : 0.f;
      Vs[j * LD + d] = ok ? float(vb[(size_t)(kp % a.cap) * rstride + d]) : 0.f;
    }
    const int dist_lo = pos0 - (kt + KT - 1);  // the smallest distance in this tile (any row of the block)
    for (int i = tid; i < 32 * a.Dr; i += 192) {
      const int dd = dist_lo + i / a.Dr;
      Pj[i] = dd >= 0 && dd < a.rel_extent ? projT[(size_t)dd * a.Dr + i % a.Dr] : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int c = 0; c < KT / 8; c++) {
      simdgroup_float8x8 S = simdgroup_float8x8(0), Kt;
      for (int t = 0; t < 16; t++) {
        simdgroup_load(Kt, Ks + c * 8 * LD + t * 8, LD, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(S, Qm[t], Kt, S);
      }
      simdgroup_store(S, &Ps[sg][0][c * 8], KT);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool rescale;
    {
      float sc[4], mx = -INFINITY;
      for (int jj = 0; jj < 4; jj++) {
        const int kp = kt + q0 + jj, dist = mpos - kp;
        const bool ok = mine && kp <= k_hi && dist >= 0 && (a.window <= 0 || dist < a.window);
        float b = 0;
        if (ok && dist < a.rel_extent) {
          threadgroup const float* pt = Pj + (dist - dist_lo) * a.Dr;
          for (int q = 0; q < a.Dr; q++) b = fma(rsv[q], pt[q], b);
        }
        sc[jj] = ok ? Ps[sg][ri][q0 + jj] * a.scale + b : -INFINITY;
        mx = max(mx, sc[jj]);
      }
      mx = max(mx, simd_shuffle_xor(mx, 1));
      mx = max(mx, simd_shuffle_xor(mx, 2));
      const float mn = max(m, mx), corr = precise::exp(m - mn);
      float ps = 0;
      for (int jj = 0; jj < 4; jj++) {
        const float p = sc[jj] == -INFINITY ? 0.f : precise::exp(sc[jj] - mn);
        Ps[sg][ri][q0 + jj] = p;
        ps += p;
      }
      ps += simd_shuffle_xor(ps, 1);
      ps += simd_shuffle_xor(ps, 2);
      l = l * corr + ps;
      m = mn;
      if (lane % 4 == 0)
        for (int j = 0; j < 8; j++) Dg[sg][ri * 8 + j] = j == ri ? corr : 0.f;
      rescale = !simd_all(corr == 1.f);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 Dm, Pm[2], Vt;
    simdgroup_load(Dm, Dg[sg], 8);
    simdgroup_load(Pm[0], &Ps[sg][0][0], KT);
    simdgroup_load(Pm[1], &Ps[sg][0][8], KT);
    for (int t = 0; t < 16; t++) {
      simdgroup_float8x8 o = Om[t];
      if (rescale) simdgroup_multiply(o, Dm, Om[t]);
      for (int kk = 0; kk < 2; kk++) {
        simdgroup_load(Vt, Vs + kk * 8 * LD + t * 8, LD);
        simdgroup_multiply_accumulate(o, Pm[kk], Vt, o);
      }
      Om[t] = o;
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  threadgroup float* Ot = buf + sg * 8 * 128;
  for (int t = 0; t < 16; t++) simdgroup_store(Om[t], Ot + t * 8, 128);
  if (lane % 4 == 0) Ls[sg][ri] = l;
  simdgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = lane; i < 8 * 128; i += 32) {
    const int rr = i / 128, d = i % 128;
    if (rb + rr >= n) continue;
    const int row = row0 + rb + rr;
    const float g = sigm(float(G[(size_t)row * a.ldg + a.gate_off + h * a.Dh + d]));
    O[((size_t)row * a.H + h) * a.Dh + d] = bfloat((Ot[i] / Ls[sg][rr]) * g);
  }
}

// ---- loop gate mix, tiled: one thread per column, RT rows per threadgroup (the rank-64 weights of a column are read
// once per RT rows). Same f32 fma order as ink_gate_mix (k ascending) for every RT: bit-identical. RT 16 (TW 256) for
// prefill; RT 1 / 4 / 8 with 64-thread threadgroups for decode and verify steps (the 16-row form computed 16 rows of
// fmas for a one-row step on 9 threadgroups). grid (ceil(D / TW), ceil(T / RT)).
template <int RT, int TW>
kernel void ink_gate_mix16(device const float* H [[buffer(0)]], device const float* M [[buffer(1)]],
                           device const float* Dd [[buffer(2)]], device const bfloat* Wf [[buffer(3)]],
                           device const bfloat* Wg [[buffer(4)]], device float* O [[buffer(5)]],
                           constant InkGate& a [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                           uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float ds[RT][64];
  const int r0 = tg.y * RT, nr = min(RT, a.T - r0), c = tg.x * TW + tid;
  for (int i = tid; i < RT * a.R; i += TW) { const int rr = i / a.R, k = i % a.R; ds[rr][k] = rr < nr ? Dd[(size_t)(r0 + rr) * a.R + k] : 0.f; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (c >= a.D) return;
  float f[RT], g[RT];
  for (int rr = 0; rr < RT; rr++) { f[rr] = 0; g[rr] = 0; }
  for (int k = 0; k < a.R; k++) {
    const float wf = float(Wf[(size_t)c * a.R + k]), wg = float(Wg[(size_t)c * a.R + k]);
    for (int rr = 0; rr < RT; rr++) { f[rr] = fma(wf, ds[rr][k], f[rr]); g[rr] = fma(wg, ds[rr][k], g[rr]); }
  }
  for (int rr = 0; rr < nr; rr++) {
    const size_t i = (size_t)(r0 + rr) * a.D + c;
    O[i] = (1.f - precise::tanh(f[rr])) * H[i] + precise::tanh(g[rr]) * M[i];
  }
}
#define INK_GMIX(NAME, RT, TW)                                                                                      \
  template [[host_name(NAME)]] kernel void ink_gate_mix16<RT, TW>(device const float*, device const float*,      \
      device const float*, device const bfloat*, device const bfloat*, device float*, constant InkGate&, uint2, uint);
INK_GMIX("ink_gate_mix16", 16, 256)
INK_GMIX("ink_gate_mix_r1", 1, 64)
INK_GMIX("ink_gate_mix_r4", 4, 64)
INK_GMIX("ink_gate_mix_r8", 8, 64)

// ---- relative-bias table for the tiled attention: B[r][h][dist] = rs[r][h] . projT[dist] (same f32 fma order as the
// split kernel's inline bias). grid (rel_extent, T * H).
kernel void ink_relbias(device const float* RS [[buffer(0)]], device const float* projT [[buffer(1)]],
                        device float* B [[buffer(2)]], constant int2& a [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, rh = gid.y, Dr = a.y;
  if (d >= a.x) return;
  float b = 0;
  for (int j = 0; j < Dr; j++) b = fma(RS[(size_t)rh * Dr + j], projT[(size_t)d * Dr + j], b);
  B[(size_t)rh * a.x + d] = b;
}

// =====================================================================================================================
// NAX prefill attention (IDEAS #30 / #13, 22 Nov): the tiled path on the GPU's tensor units. One threadgroup (8
// simdgroups) per (KV head, block of up to 16 consecutive rows of one sequence): 16 rows x 3 query heads = 48 packed
// rows (packed row = 3 r + head). Modelled on Flash-Next's attn_fn (PHL), with Inkling's cache layout (position rows
// [slot][cap][Hkv][Dh], a ring of cap rows for the sliding layers), relative bias, sinks and output gate.
//   S^T = K Q^T on matmul2d (K the left operand, rows of 32-position pages; Q packed transposed [Dh][48] bf16). QHL:
//     Q is split hi = bf16(q), lo = bf16(q - hi) and S = K hi^T + K lo^T (K is exact bf16 from the cache): the scores
//     carry ~16 mantissa bits of q, like the f32 kernels' f32 q. Without QHL q is rounded to bf16 (R1 does this).
//   scores, bias (rs . projT[dist], f32 fma in j order), masks, online softmax: f32, log2 domain, lazy rescale (2^8).
//   P V with HiLo P: hi = bf16(p), lo = bf16(p - hi), both into the f32 O (fixed order).
// Pages: a 64-key half is one 64-row matmul when its two 32-row pages are physically adjacent, else two; a page that
// lies wholly past the last key is replaced by the first page of the half (its keys are masked: P = 0).
// cap and every page start are multiples of 32, so a page never wraps the ring.
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace mpp::tensor_ops;
using InkDT2 = dextents<int32_t, 2>;

// Pack Q (f32 [T][H][Dh], already scaled / clipped / log-scaled by ink_qprep) for ink_attn_nax. grid (Hkv, blocks),
// 256 threads. Padding rows (r >= n) are zero.
kernel void ink_q_pack(device const float* Q [[buffer(0)]], device bfloat* qp [[buffer(1)]],
                       device const int2* blocks [[buffer(2)]], constant InkNax& a [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int R = 48, GQ = 3;
  const int kh = tg.x, b = tg.y;
  const int2 bl = blocks[b];
  device bfloat* hi = qp + ((size_t)b * a.Hkv + kh) * R * a.Dh;
  for (int i = tid; i < R * a.Dh; i += 256) {
    const int d = i / R, pr = i % R, r = pr / GQ, h = kh * GQ + pr % GQ;
    const float v = r < bl.y ? Q[((size_t)(bl.x + r) * a.H + h) * a.Dh + d] : 0.f;
    const bfloat vh = bfloat(v);
    hi[i] = vh;
    if (a.qlo) hi[a.qlo + i] = bfloat(v - float(vh));
  }
}

template <bool QHL>
kernel void ink_attn_nax(device const bfloat* qp [[buffer(0)]], device const float* RSv [[buffer(1)]],
                         device const float* projT [[buffer(2)]], device const bfloat* G [[buffer(3)]],
                         device const bfloat* kc [[buffer(4)]], device const bfloat* vc [[buffer(5)]],
                         device bfloat* O [[buffer(6)]], device const int* rpos [[buffer(7)]],
                         device const int* rseq [[buffer(8)]], device const int* sslot [[buffer(9)]],
                         device const int2* blocks [[buffer(10)]], constant InkNax& a [[buffer(11)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NSG = 8, R = 48, GQ = 3, D = 128, PG = 32, BK = 64, RS = 56, BKP = BK + 8, NPJ = BK + 16;
  constexpr int LPR = 4, KPL = BK / LPR, DR = 16;
  threadgroup float Ssh[BK][RS];
  threadgroup bfloat Psh[2][R][BKP];  // [0] = hi, [1] = lo
  threadgroup bfloat Pj[NPJ][DR];     // projT rows (exact bf16 values) for this half's distances
  threadgroup float fac[R], lsh[R];
  threadgroup int need_rescale[2];  // per half parity: a reset for the next half cannot race a late read
  const int tid = int(sg) * 32 + int(lane);
  const int kh = tg.x;
  const int2 bl = blocks[tg.y];
  const int row0 = bl.x, n = bl.y;
  const int slot = sslot[rseq[row0]];
  const int pos0 = rpos[row0], posN = rpos[row0 + n - 1];
  const int p1 = posN + 1;
  const int k_lo = a.window > 0 ? max(0, pos0 - a.window + 1) : 0;
  const int ld = a.Hkv * D;
  device const bfloat* kb = kc + (size_t)slot * a.cap * ld + kh * D;
  device const bfloat* vb = vc + (size_t)slot * a.cap * ld + kh * D;

  device const bfloat* qb = qp + ((size_t)tg.y * a.Hkv + kh) * R * D;
  auto tQ = tensor<device bfloat, InkDT2, tensor_inline>((device bfloat*)qb, InkDT2(R, D));
  auto tQl = tensor<device bfloat, InkDT2, tensor_inline>((device bfloat*)qb + a.qlo, InkDT2(R, D));
  constexpr auto dqk = matmul2d_descriptor(PG, R, D, false, false, false);
  matmul2d<dqk, execution_simdgroups<NSG>> qk;
  constexpr auto dqka = matmul2d_descriptor(PG, R, D, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqka, execution_simdgroups<NSG>> qka;
  constexpr auto dqk2 = matmul2d_descriptor(BK, R, D, false, false, false);
  matmul2d<dqk2, execution_simdgroups<NSG>> qk2;
  constexpr auto dqk2a = matmul2d_descriptor(BK, R, D, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dqk2a, execution_simdgroups<NSG>> qk2a;
  constexpr auto dpv = matmul2d_descriptor(R, D, PG, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
  matmul2d<dpv, execution_simdgroups<NSG>> pv;

  auto kpages = [&](int p, int np) {  // np pages from position p (a multiple of 32): rows p % cap ..
    return tensor<device bfloat, InkDT2, tensor_inline>((device bfloat*)kb + (size_t)(p % a.cap) * ld, InkDT2(D, np * PG),
                                                       array<int32_t, 2>{1, ld});
  };
  auto vpage = [&](int p) {
    return tensor<device bfloat, InkDT2, tensor_inline>((device bfloat*)vb + (size_t)(p % a.cap) * ld, InkDT2(D, PG),
                                                       array<int32_t, 2>{1, ld});
  };
  auto ppage = [&](int buf, int half_) {
    return tensor<threadgroup bfloat, InkDT2, tensor_inline>(&Psh[buf][0][half_ * PG], InkDT2(PG, R), array<int32_t, 2>{1, BKP});
  };
  auto sdst = [&](int k0, int nk) {
    return tensor<threadgroup float, InkDT2, tensor_inline>(&Ssh[k0][0], InkDT2(R, nk), array<int32_t, 2>{1, RS});
  };
  using QT = decltype(tQ);
  using KT = decltype(kpages(0, 1));
  using PT = decltype(ppage(0, 0));
  using VT = decltype(vpage(0));
  auto Oc = pv.template get_destination_cooperative_tensor<PT, VT, float>();
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) Oc[i] = 0;
  auto s2 = qk2.template get_destination_cooperative_tensor<KT, QT, float>();
  auto s0 = qk.template get_destination_cooperative_tensor<KT, QT, float>();

  // softmax lanes: LPR = 4 consecutive threads per packed row (192 of 256 threads), keys scol + 4 i of each half.
  const int srow = tid / LPR, scol = tid % LPR;
  const bool sact = srow < R;
  const int rr = srow / GQ, h = kh * GQ + srow % GQ;
  const bool mine = sact && rr < n;
  const int mpos = mine ? rpos[row0 + rr] : 0;
  float rsv[DR];
  for (int j = 0; j < DR; j++) rsv[j] = mine && j < a.Dr ? RSv[((size_t)(row0 + rr) * a.H + h) * a.Dr + j] : 0.f;
  constexpr float LOG2E = 1.44269504088896340736f;
  float m1 = mine ? float(G[(size_t)(row0 + rr) * a.ldg + a.sink_off + h]) * LOG2E : 0.f, l1 = 1.f;

  const int g_lo = k_lo & ~(PG - 1);
  for (int base = g_lo; base < p1; base += BK) {
    // projT rows for distances [dlo, dlo + NPJ): dist = pos - k, pos in [pos0, posN], k in [base, base + 63]
    const int dlo = pos0 - base - (BK - 1);
    const bool any_bias = dlo < a.rel_extent;
    if (any_bias)
      for (int i = tid; i < NPJ * DR; i += 256) {
        const int dd = dlo + i / DR, j = i % DR;
        Pj[i / DR][j] = dd >= 0 && dd < a.rel_extent && j < a.Dr ? bfloat(projT[(size_t)dd * a.Dr + j]) : bfloat(0.f);
      }
    const int pa = base, pb = base + PG < p1 ? base + PG : base;
    if (base + BK <= p1 && (base % a.cap) + BK <= a.cap) {
      auto k2 = kpages(base, 2);
      qk2.run(k2, tQ, s2);
      if constexpr (QHL) qk2a.run(k2, tQl, s2);
      auto d2 = sdst(0, BK);
      s2.store(d2);
    } else {
      auto ka = kpages(pa, 1), kbp = kpages(pb, 1);
      qk.run(ka, tQ, s0);
      if constexpr (QHL) qka.run(ka, tQl, s0);
      auto da = sdst(0, PG), db = sdst(PG, PG);
      s0.store(da);
      qk.run(kbp, tQ, s0);
      if constexpr (QHL) qka.run(kbp, tQl, s0);
      s0.store(db);
    }
    const int par = ((base - g_lo) / BK) & 1;
    if (tid == 0) need_rescale[par] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sact) {
      float v[KPL];
      float bm = -INFINITY;
      for (int i = 0; i < KPL; i++) {
        const int k = scol + i * LPR, kp = base + k, dist = mpos - kp;
        // a replaced second page (pb = base) has kp >= p1 > mpos here: masked by dist >= 0
        const bool vis = mine && kp >= k_lo && dist >= 0 && (a.window <= 0 || dist < a.window);
        float b = 0.f;
        if (vis && dist < a.rel_extent) {
          threadgroup const bfloat* pt = Pj[dist - dlo];
          for (int j = 0; j < DR; j++) b = fma(rsv[j], float(pt[j]), b);
        }
        const float x = (Ssh[k][srow] * a.scale + b) * LOG2E;
        v[i] = vis ? x : -INFINITY;
        bm = max(bm, v[i]);
      }
      for (int o = 1; o < LPR; o <<= 1) bm = max(bm, simd_shuffle_xor(bm, (ushort)o));
      float f = 1.f;
      if (bm > m1 + 8.f) {
        f = exp2(m1 - bm);
        if (scol == 0) need_rescale[par] = 1;
        m1 = bm;
      }
      float sum = 0;
      for (int i = 0; i < KPL; i++) {
        const int k = scol + i * LPR;
        const float e = v[i] == -INFINITY ? 0.f : exp2(v[i] - m1);
        sum += e;
        const bfloat phi = bfloat(e);
        Psh[0][srow][k] = phi;
        Psh[1][srow][k] = bfloat(e - float(phi));
      }
      for (int o = 1; o < LPR; o <<= 1) sum += simd_shuffle_xor(sum, (ushort)o);
      l1 = l1 * f + sum;
      if (scol == 0) fac[srow] = f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (need_rescale[par])
      for (uint16_t i = 0; i < Oc.get_capacity(); ++i)
        if (Oc.is_valid_element(i)) Oc[i] *= fac[Oc.get_multidimensional_index(i)[1]];
    auto va = vpage(pa), vbp = vpage(pb);
    auto ha = ppage(0, 0), la = ppage(1, 0), hb = ppage(0, 1), lb = ppage(1, 1);
    pv.run(ha, va, Oc);
    pv.run(la, va, Oc);
    pv.run(hb, vbp, Oc);
    pv.run(lb, vbp, Oc);
    // no barrier: Ssh / Pj / Psh / fac of the next half are written only after its post-S barrier or are read before
    // this half's post-softmax barrier
  }
  if (sact && scol == 0) lsh[srow] = l1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (uint16_t i = 0; i < Oc.get_capacity(); ++i) {
    if (!Oc.is_valid_element(i)) continue;
    auto ix = Oc.get_multidimensional_index(i);
    const int d = ix[0], pr = ix[1], r = pr / GQ;
    if (r >= n) continue;
    const int row = row0 + r, hh = kh * GQ + pr % GQ;
    const float g = sigm(float(G[(size_t)row * a.ldg + a.gate_off + hh * D + d]));
    O[((size_t)row * a.H + hh) * D + d] = bfloat((Oc[i] / lsh[pr]) * g);
  }
}
template [[host_name("ink_attn_nax")]] kernel void ink_attn_nax<false>(device const bfloat*, device const float*,
    device const float*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    device const int*, device const int*, device const int*, device const int2*, constant InkNax&, uint2, uint, uint);
template [[host_name("ink_attn_nax_qhl")]] kernel void ink_attn_nax<true>(device const bfloat*, device const float*,
    device const float*, device const bfloat*, device const bfloat*, device const bfloat*, device bfloat*,
    device const int*, device const int*, device const int*, device const int2*, constant InkNax&, uint2, uint, uint);

// ---- fused row kernel (IDEAS #26 fusion, 22 Nov): one threadgroup of 256 per row. Bit-identical to ink_post_conv
// (per element), then ink_attnres, then ink_rmsnorm per output: every thread touches the same columns d = tid + 256 k
// in the same order, and the reductions are the same tg_sum256 calls. P is written to device memory and read back by
// the thread that wrote it. Buffers: X (conv input, T), ST conv state, cw taps, base, P, B blocks, Qw queries, O,
// rseq, rloc, sslot, gamma q/k/v, Yb q/k/v (bf16), Yf (f32, output 0 only).
template <typename T>
kernel void ink_rowfuse(device const T* X [[buffer(0)]], device const float* ST [[buffer(1)]],
                        device const float* cw [[buffer(2)]], device const float* base [[buffer(3)]],
                        device float* P [[buffer(4)]], device float* B [[buffer(5)]],
                        device const float* Qw [[buffer(6)]], device float* O [[buffer(7)]],
                        device const int* rseq [[buffer(8)]], device const int* rloc [[buffer(9)]],
                        device const int* sslot [[buffer(10)]], device const bfloat* g0 [[buffer(11)]],
                        device const bfloat* g1 [[buffer(12)]], device const bfloat* g2 [[buffer(13)]],
                        device bfloat* Y0 [[buffer(14)]], device bfloat* Y1 [[buffer(15)]], device bfloat* Y2 [[buffer(16)]],
                        device float* Yf [[buffer(17)]], constant InkFuse& a [[buffer(18)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8 * 18];
  device float* p = P + (size_t)r * a.D;
  if (a.conv) {  // ink_post_conv, column by column
    const int loc = rloc[r];
    device const float* st = ST + ((size_t)sslot[rseq[r]] * a.napps + a.app) * 3 * a.D;
    for (int c = tid; c < a.D; c += 256) {
      float acc = 0;
      for (int j = 0; j < 4; j++) {
        const int lag = 3 - j;
        const float x = lag <= loc ? float(X[(size_t)(r - lag) * a.D + c]) : st[(3 - (lag - loc)) * a.D + c];
        acc = fma(cw[c * 4 + j], x, acc);
      }
      const size_t i = (size_t)r * a.D + c;
      const float y = (acc + float(X[i])) / a.cdiv;
      p[c] = a.add ? base[i] + y : y;
    }
  }
  if (a.copy_off >= 0)
    for (int c = tid; c < a.D; c += 256) B[(size_t)a.copy_off + (size_t)r * a.D + c] = p[c];
  // ink_attnres, then the norms: the reductions batched (tg_sum256_n, the same sums as one tg_sum256 each, so the
  // same bits): 3 barrier pairs instead of ns + Q (ns + 1).
  const int ns = a.nb + 1;  // <= 6, Q <= 3
  float inv[6];
  for (int i = 0; i < ns; i++) {
    device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : p;
    float ss = 0;
    for (int d = tid; d < a.D; d += 256) ss = fma(s[d], s[d], ss);
    inv[i] = ss;
  }
  tg_sum256_n(inv, ns, red, lane, sg);
  for (int i = 0; i < ns; i++) inv[i] = precise::rsqrt(inv[i] / a.D + a.eps);
  const float scale = 1.f / precise::sqrt((float)a.D);
  float sc[18];
  for (int q = 0; q < a.Q; q++) {
    device const float* qv = Qw + (size_t)q * a.D;
    for (int i = 0; i < ns; i++) {
      device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : p;
      float dt = 0;
      for (int d = tid; d < a.D; d += 256) dt = fma(qv[d], s[d] * inv[i], dt);
      sc[q * ns + i] = dt;
    }
  }
  tg_sum256_n(sc, a.Q * ns, red, lane, sg);
  float ov[3][9];  // D <= 2304
  float ssq[3];
  for (int q = 0; q < a.Q; q++) {
    thread float* c = sc + q * ns;
    float m = -INFINITY;
    for (int i = 0; i < ns; i++) { c[i] = c[i] * scale; m = max(m, c[i]); }
    float z = 0;
    for (int i = 0; i < ns; i++) { c[i] = precise::exp(c[i] - m); z += c[i]; }
    for (int i = 0; i < ns; i++) c[i] = c[i] / z;
    float ss = 0;
    for (int d = tid, k = 0; d < a.D; d += 256, k++) {
      float acc = 0;
      for (int i = 0; i < ns; i++) {
        device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : p;
        acc = fma(c[i], s[d] * inv[i], acc);
      }
      ov[q][k] = acc;
      if (a.write_o) O[(size_t)q * a.out_stride + (size_t)r * a.D + d] = acc;
      ss = fma(acc, acc, ss);
    }
    ssq[q] = ss;
  }
  if (a.norm) {  // ink_rmsnorm of output q with gamma q
    tg_sum256_n(ssq, a.Q, red, lane, sg);
    for (int q = 0; q < a.Q; q++) {
      const float rs = precise::rsqrt(ssq[q] / a.D + a.eps);
      device const bfloat* w = q == 0 ? g0 : q == 1 ? g1 : g2;
      device bfloat* Yb = q == 0 ? Y0 : q == 1 ? Y1 : Y2;
      for (int d = tid, k = 0; d < a.D; d += 256, k++) {
        const float y = float(w[d]) * (ov[q][k] * rs);
        Yb[(size_t)r * a.D + d] = bfloat(y);
        if (q == 0 && a.norm_f32) Yf[(size_t)r * a.D + d] = y;
      }
    }
  }
}
#define INK_ROWFUSE(T, NAME)                                                                                        \
  template [[host_name(NAME)]] kernel void ink_rowfuse<T>(device const T*, device const float*, device const float*, \
      device const float*, device float*, device float*, device const float*, device float*, device const int*,       \
      device const int*, device const int*, device const bfloat*, device const bfloat*, device const bfloat*,         \
      device bfloat*, device bfloat*, device bfloat*, device float*, constant InkFuse&, uint, uint, uint, uint);
INK_ROWFUSE(bfloat, "ink_rowfuse_b16") INK_ROWFUSE(float, "ink_rowfuse_f32")

// ---- ink_mv16 with K a compile-time constant and a lane's weight loads issued first (the #27 shape for bf16): the
// lane's NI = K / 256 pairs of bfloat4 go to registers before any arithmetic; then the same per-row expression and
// k order as ink_mv16 (acc += dot(w0, x0) + dot(w1, x1), k ascending, simd_sum), so the outputs are bit-identical.
// NPS outputs per simdgroup (rows n, n + 1, ...), 8 simdgroups. grid (ceil(M / 4), ceil(N / (8 NPS))), 256 threads.
template <int K, int MODE, int NPS>
kernel void ink_mv16k(device const bfloat* A [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                      device void* Cv [[buffer(2)]], constant InkMv& p [[buffer(3)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NI = K / 256;
  const int n0 = (tg.y * 8 + sg) * NPS, m0 = tg.x * 4;
  if (n0 >= p.N) return;
  bfloat4 wv[NPS][NI][2];
#pragma unroll
  for (int j = 0; j < NPS; j++) {
    device const bfloat* w = W + (size_t)min(n0 + j, p.N - 1) * K + lane * 8;
#pragma unroll
    for (int it = 0; it < NI; it++) {
      wv[j][it][0] = *(device const bfloat4*)(w + it * 256);
      wv[j][it][1] = *(device const bfloat4*)(w + it * 256 + 4);
    }
  }
  for (int i = 0; i < 4; i++) {
    if (m0 + i >= p.M) break;
    device const bfloat* x = A + (size_t)(m0 + i) * p.lda + lane * 8;
    float acc[NPS];
    for (int j = 0; j < NPS; j++) acc[j] = 0;
#pragma unroll
    for (int it = 0; it < NI; it++) {
      const float4 x0 = float4(*(device const bfloat4*)(x + it * 256)), x1 = float4(*(device const bfloat4*)(x + it * 256 + 4));
#pragma unroll
      for (int j = 0; j < NPS; j++) acc[j] += dot(float4(wv[j][it][0]), x0) + dot(float4(wv[j][it][1]), x1);
    }
    for (int j = 0; j < NPS; j++) {
      const float v = simd_sum(acc[j]);
      if (lane != 0 || n0 + j >= p.N) continue;
      const size_t o = (size_t)(m0 + i) * p.ldc + n0 + j;
      if (MODE == 2) ((device float*)Cv)[o] = v;
      else ((device bfloat*)Cv)[o] = bfloat(v);
    }
  }
}
#define INK_MV16K(K, MODE, NPS)                                                                                     \
  template [[host_name("ink_mv16k_" #K "_m" #MODE "_n" #NPS)]] kernel void ink_mv16k<K, MODE, NPS>(                  \
      device const bfloat*, device const bfloat*, device void*, constant InkMv&, uint2, uint, uint);
INK_MV16K(2304, 0, 1) INK_MV16K(2304, 0, 2) INK_MV16K(2304, 0, 4) INK_MV16K(3072, 0, 1) INK_MV16K(3072, 0, 2)
INK_MV16K(3072, 0, 4) INK_MV16K(2304, 2, 1) INK_MV16K(2304, 2, 2) INK_MV16K(2304, 2, 4)

// ---- grouped expert GEMV (IDEAS #3/#27, 22 Nov): the routed experts of a step of <= 8 rows, each expert's weights
// read ONCE for every row that selected it. ink_group lists the distinct experts of the step's (row, expert) pairs;
// ink_ggv runs one threadgroup row-block per (distinct expert, output rows) and loops over that expert's pairs.
// The arithmetic of one (pair, output) is fixed, whatever the number of rows or how they share experts:
//   lane li of the LPR lanes on a row owns chunks j = c * LPR + li (c = 0..8) of 16 values; per chunk
//   part = fma chain over the 16 values (x_i * w_i), lane acc = fma(scale_j, part, acc) in chunk order; the LPR lane
//   partials are summed by a fixed xor butterfly; NVFP4 then multiplies by amax / 2688 (MLX's order).
// So a verify row and a multi-agent row compute exactly what a one-row decode computes (drafted == plain, batch
// invariance), and no step reads an expert twice. Exact dequantization (e2m1 x e4m3, e4m3 x e8m0), fp32 throughout.
// K = 2304 (w13) or 1152 (w2): K / 16 = 144 or 72 chunks, 9 per lane, so LPR = 16 or 8.
// grp layout: [0] = groups nu; entry u at 1 + u * 10: expert, count, pairs[8] (ascending). An expert with more than 8
// pairs (steps of > 8 rows) gets a further group per 8 pairs: its weights are read once per group, same bits per pair.
kernel void ink_group(device const int* idx [[buffer(0)]], device int* grp [[buffer(1)]],
                      constant int& R [[buffer(2)]], uint t [[thread_position_in_grid]]) {
  if (t) return;
  short slot[128];
  for (int e = 0; e < 128; e++) slot[e] = -1;
  int nu = 0;
  for (int p = 0; p < R; p++) {
    const int e = idx[p];
    int u = slot[e];
    if (u < 0 || grp[2 + u * 10] == 8) { u = slot[e] = nu++; grp[1 + u * 10] = e; grp[2 + u * 10] = 0; }  // > 8 pairs: a further group
    const int c = grp[2 + u * 10];
    grp[3 + u * 10 + c] = p;
    grp[2 + u * 10] = c + 1;
  }
  grp[0] = nu;
}

inline float ink_e4m3(uint v) {  // exact OCP e4m3 (finite codes)
  const uint s = (v & 0x80u) << 24, ex = (v >> 3) & 15u, m = v & 7u;
  if (ex == 0) { const float f = float(m) * 0.001953125f; return s ? -f : f; }  // m * 2^-9
  return as_type<float>(s | ((ex + 120u) << 23) | (m << 20));
}
inline float ink_e8m0(uint v) { return v ? as_type<float>(v << 23) : as_type<float>(0x00400000u); }
constant float ink_e2m1_lut[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// exact e2m1: magnitude m = 0..7 -> 0, .5, 1, 1.5, 2, 3, 4, 6 (m >= 2: float bits (m << 22) + bits(0.5))
inline float ink_e2m1(uint c) {
  const uint m = c & 7u, s = (c & 8u) << 28;
  return as_type<float>(s | (m >= 2u ? (m << 22) + 0x3F000000u : (m ? 0x3F000000u : 0u)));
}

// grid (N / (SPR * NSG * IT), max distinct), threads (32, NSG). x row of pair p: p / xdiv (stride ldx); y row p (stride N).
// CV = values per chunk (16: 8-byte 4-bit loads; 8: 4-byte loads, MLX's lane shape); 9 chunks per lane, LPR = K / CV / 9.
template <int K, int BITS, int NSG, int IT, int CV, int PM = 8>
[[kernel]] void ink_ggv(const device uint8_t* w [[buffer(0)]], const device uint8_t* scales [[buffer(1)]],
                        const device float* gscale [[buffer(2)]], const device bfloat* x [[buffer(3)]],
                        const device int* grp [[buffer(4)]], device bfloat* y [[buffer(5)]],
                        constant int& N [[buffer(6)]], constant int& ldx [[buffer(7)]], constant int& xdiv [[buffer(8)]],
                        constant int& direct [[buffer(9)]],
                        uint3 tid [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr int NC = 9, LPR = K / CV / NC, SPR = 32 / LPR;  // chunks per lane, lanes per row, rows per simdgroup
  constexpr int WPC = CV * BITS / 32;                       // 32-bit words per chunk
  constexpr int KB = K * BITS / 8, KS = BITS == 4 ? K / 16 : K / 32, GS = BITS == 4 ? 16 : 32;
  // direct (a one-row step: its K experts are distinct): grp is the step's idx, threadgroup u takes pair u
  const int u = tid.y;
  if (!direct && u >= grp[0]) return;
  const int e = direct ? grp[u] : grp[1 + u * 10], cnt = direct ? 1 : grp[2 + u * 10];
  const int li = lane % LPR, sub = lane / LPR;
  const int row0 = tid.x * (SPR * NSG * IT) + sg * (SPR * IT) + sub;
  uint wv[IT][NC][WPC];
  float sv[IT][NC];
#pragma unroll
  for (int it = 0; it < IT; it++) {
    const int row = row0 + it * SPR;
    const device uint* wr = (const device uint*)(w + (size_t)e * N * KB + (size_t)row * KB);
    const device uint8_t* sr = scales + (size_t)e * N * KS + (size_t)row * KS;
#pragma unroll
    for (int c = 0; c < NC; c++) {
      const int j = c * LPR + li;
      if (WPC == 1) wv[it][c][0] = wr[j];
      else if (WPC == 2) { const uint2 q = *(const device uint2*)(wr + j * 2); wv[it][c][0] = q.x; wv[it][c][1 % WPC] = q.y; }
      else { const uint4 q = *(const device uint4*)(wr + j * 4); wv[it][c][0] = q.x; wv[it][c][1 % WPC] = q.y; wv[it][c][2 % WPC] = q.z; wv[it][c][3 % WPC] = q.w; }
      const uint sb = sr[j * CV / GS];
      sv[it][c] = BITS == 4 ? ink_e4m3(sb) : ink_e8m0(sb);
    }
  }
  const float gs = BITS == 4 ? gscale[e] / (448.f * 6.f) : 1.f;
  // chunk-major: each chunk's weights are dequantized once and applied to every pair (up to 8) of this expert;
  // a pair's expression is the same whatever cnt is (the same fma chain per chunk, the same chunk order)
  int pp[PM];
  const device ushort* xr[PM];
#pragma unroll
  for (int q = 0; q < PM; q++) {
    pp[q] = direct ? u : q < cnt ? grp[3 + u * 10 + q] : 0;
    xr[q] = (const device ushort*)x + (size_t)(pp[q] / xdiv) * ldx;
  }
  float acc[PM][IT];
#pragma unroll
  for (int q = 0; q < PM; q++)
#pragma unroll
    for (int it = 0; it < IT; it++) acc[q][it] = 0.f;
#pragma unroll
  for (int c = 0; c < NC; c++) {
    const int j = c * LPR + li;
    float wf[IT][CV];
#pragma unroll
    for (int it = 0; it < IT; it++)
#pragma unroll
      for (int i = 0; i < CV; i++)
        wf[it][i] = BITS == 4 ? ink_e2m1_lut[(wv[it][c][i / 8] >> (4 * (i % 8))) & 15u]
                              : ink_e4m3((wv[it][c][(i / 4) % WPC] >> (8 * (i % 4))) & 255u);
#pragma unroll
    for (int q = 0; q < PM; q++) {
      if (q >= cnt) break;
      float xf[CV];
#pragma unroll
      for (int h = 0; h < CV / 8; h++) {
        const uint4 xa = *(const device uint4*)(xr[q] + j * CV + 8 * h);
        const uint xw[4] = {xa.x, xa.y, xa.z, xa.w};
#pragma unroll
        for (int i = 0; i < 4; i++) { xf[8 * h + 2 * i] = as_type<float>(xw[i] << 16); xf[8 * h + 2 * i + 1] = as_type<float>(xw[i] & 0xffff0000u); }
      }
#pragma unroll
      for (int it = 0; it < IT; it++) {
        float part = 0.f;
#pragma unroll
        for (int i = 0; i < CV; i++) part = fma(xf[i], wf[it][i], part);
        acc[q][it] = fma(sv[it][c], part, acc[q][it]);
      }
    }
  }
#pragma unroll
  for (int q = 0; q < PM; q++) {
    if (q >= cnt) break;
#pragma unroll
    for (int it = 0; it < IT; it++) {
      float v = acc[q][it];
#pragma unroll
      for (int off = LPR / 2; off >= 1; off /= 2) v = v + simd_shuffle_xor(v, (ushort)off);
      if (li == 0) y[(size_t)pp[q] * N + row0 + it * SPR] = bfloat(BITS == 4 ? v * gs : v);
    }
  }
}
#define INK_GGV(k, bits, nsg, it) INK_GGVC(k, bits, nsg, it, 16) INK_GGVC(k, bits, nsg, it, 8)
#define INK_GGVC(k, bits, nsg, it, cv) INK_GGVP(k, bits, nsg, it, cv, 8, ) INK_GGVP(k, bits, nsg, it, cv, 1, _p1) INK_GGVP(k, bits, nsg, it, cv, 2, _p2) INK_GGVP(k, bits, nsg, it, cv, 4, _p4)
#define INK_GGVP(k, bits, nsg, it, cv, pm, sfx)                                                                       \
  template [[host_name("ink_ggv_k" #k "_b" #bits "_s" #nsg "_i" #it "_c" #cv #sfx)]] [[kernel]] void ink_ggv<k, bits, nsg, it, cv, pm>( \
      const device uint8_t*, const device uint8_t*, const device float*, const device bfloat*, const device int*,     \
      device bfloat*, constant int&, constant int&, constant int&, constant int&, uint3, uint, uint);
#define INK_GGV_K(k, bits) INK_GGV(k, bits, 4, 1) INK_GGV(k, bits, 4, 2) INK_GGV(k, bits, 2, 2) INK_GGV(k, bits, 8, 1) INK_GGV(k, bits, 8, 2) INK_GGV(k, bits, 2, 4)
INK_GGV_K(2304, 4) INK_GGV_K(1152, 4) INK_GGV_K(2304, 8) INK_GGV_K(1152, 8)

