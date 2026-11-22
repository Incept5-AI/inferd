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

// ---- block attention residual (Inkling2LoopBlockAttentionResidual / MessageAttentionResidual):
// states = blocks[0 .. nb-1] (stride blk_stride floats) + the partial state P; each is RMS-normalised (no gamma, eps);
// out[q][r] = sum_i softmax_i(Q[q] . n_i / sqrt(D)) n_i for each of the Q queries (out stride out_stride floats).
kernel void ink_attnres(device const float* B [[buffer(0)]], device const float* P [[buffer(1)]],
                        device const float* Qw [[buffer(2)]], device float* O [[buffer(3)]],
                        constant InkRow& a [[buffer(4)]], uint r [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  const int ns = a.nb + 1;  // <= 6
  float inv[6];
  for (int i = 0; i < ns; i++) {
    device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : P + (size_t)r * a.D;
    float ss = 0;
    for (int d = tid; d < a.D; d += 256) ss = fma(s[d], s[d], ss);
    inv[i] = precise::rsqrt(tg_sum256(ss, red, lane, sg) / a.D + a.eps);
  }
  const float scale = 1.f / precise::sqrt((float)a.D);
  for (int q = 0; q < a.Q; q++) {
    device const float* qv = Qw + (size_t)q * a.D;
    float sc[6];
    float m = -INFINITY;
    for (int i = 0; i < ns; i++) {
      device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : P + (size_t)r * a.D;
      float dt = 0;
      for (int d = tid; d < a.D; d += 256) dt = fma(qv[d], s[d] * inv[i], dt);
      sc[i] = tg_sum256(dt, red, lane, sg) * scale;
      m = max(m, sc[i]);
    }
    float z = 0;
    for (int i = 0; i < ns; i++) { sc[i] = precise::exp(sc[i] - m); z += sc[i]; }
    for (int i = 0; i < ns; i++) sc[i] = sc[i] / z;
    device float* o = O + (size_t)q * a.out_stride + (size_t)r * a.D;
    for (int d = tid; d < a.D; d += 256) {
      float acc = 0;
      for (int i = 0; i < ns; i++) {
        device const float* s = i < a.nb ? B + (size_t)i * a.blk_stride + (size_t)r * a.D : P + (size_t)r * a.D;
        acc = fma(sc[i], s[d] * inv[i], acc);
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
// One simdgroup per output n (lanes over K, 8 values each), up to 4 rows per threadgroup; MODE 0 bf16 out, 2 f32 out.
// grid (ceil(M / 4), ceil(N / 8)), 256 threads.
template <int MODE>
kernel void ink_mv16(device const bfloat* A [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                     device void* Cv [[buffer(2)]], constant InkMv& p [[buffer(3)]],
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
      device const bfloat* x = A + (size_t)(m0 + i) * p.lda + k;
      const float4 x0 = float4(*(device const bfloat4*)x), x1 = float4(*(device const bfloat4*)(x + 4));
      acc[i] += dot(w0, x0) + dot(w1, x1);
    }
  }
  for (int i = 0; i < 4; i++) {
    if (m0 + i >= p.M) break;
    const float v = simd_sum(acc[i]);
    if (lane != 0) continue;
    const size_t o = (size_t)(m0 + i) * p.ldc + n;
    if (MODE == 2) ((device float*)Cv)[o] = v;
    else ((device bfloat*)Cv)[o] = bfloat(v);
  }
}
template [[host_name("ink_mv16_m0")]] kernel void ink_mv16<0>(device const bfloat*, device const bfloat*, device void*,
                                                               constant InkMv&, uint2, uint, uint);
template [[host_name("ink_mv16_m2")]] kernel void ink_mv16<2>(device const bfloat*, device const bfloat*, device void*,
                                                               constant InkMv&, uint2, uint, uint);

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
template <typename T>
kernel void ink_conv_state(device const T* L [[buffer(0)]], device float* ST [[buffer(1)]],
                           device const int* srow0 [[buffer(2)]], device const int* sn [[buffer(3)]],
                           device const int* sslot [[buffer(4)]], constant InkState& a [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int c = gid.x, s = gid.y;
  if (c >= a.C) return;
  device float* st = ST + ((size_t)sslot[s] * a.napps + a.app) * 3 * a.C;
  const int n = sn[s], r0 = srow0[s];
  float old[3] = {st[c], st[a.C + c], st[2 * a.C + c]};
  float nw[3];
  for (int i = 0; i < 3; i++) {
    const int k = n - 3 + i;  // index into this step's rows (negative: from the old state)
    nw[i] = k >= 0 ? float(L[(size_t)(r0 + k) * a.ld + c]) : old[3 + k];
  }
  for (int i = 0; i < 3; i++) st[i * a.C + c] = nw[i];
}
template [[host_name("ink_conv_state_b16")]] kernel void ink_conv_state<bfloat>(device const bfloat*, device float*,
    device const int*, device const int*, device const int*, constant InkState&, uint2);
template [[host_name("ink_conv_state_f32")]] kernel void ink_conv_state<float>(device const float*, device float*,
    device const int*, device const int*, device const int*, constant InkState&, uint2);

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

// ---- f32 copy (block states). grid (n).
kernel void ink_copy(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]],
                     constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) Y[i] = X[i];
}
// ---- f32 -> bf16 (gathered-expert inputs are bf16 rows). grid (n).
kernel void ink_tobf16(device const float* X [[buffer(0)]], device bfloat* Y [[buffer(1)]],
                       constant int& n [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < n) Y[i] = bfloat(X[i]);
}
