// GLM-5.3-Flash (glm5_next): first-light kernels (correctness first, one sequence; src/glm5f.h).
// Reference (behaviour only; no code copied): oMLX 0.8.0's vendored mlx-vlm glm5_next (language.py) and mlx-vlm's
// deepseek_v4 hyper_connection.py, used as the numerical reference these kernels are gated against.
// Every kernel computes in fp32 and stores bf16 where the reference stores bf16.
#include <metal_stdlib>
#include "g5_keylist.h"
using namespace metal;

struct G5Args { int T, D, H, n, stride; float eps; };

// x[t][s][d] = e[t][d] for the hc_mult (4) residual streams.
kernel void g5_tile4(device const bfloat* e [[buffer(0)]], device bfloat* x [[buffer(1)]],
                     constant G5Args& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  int d = gid.x, t = gid.y;
  if (d >= a.D || t >= a.T) return;
  bfloat v = e[(size_t)t * a.D + d];
  for (int s = 0; s < 4; s++) x[((size_t)t * 4 + s) * a.D + d] = v;
}

// Hyper-connection pre (deepseek_v4 HyperConnection.__call__ + _hc_split_sinkhorn_ops): one threadgroup (256) per row.
// z = rms_norm(flatten(x_t), eps) (no weight); mixes = z @ fn^T (24 = (2 + 4) * 4); pre / post / comb (Sinkhorn);
// collapsed = sum_i pre_i * x_t[i] (fp32, stored bf16). fn [24][4D] f32, base [24] f32, scale [3] f32.
kernel void g5_hc_pre(device const bfloat* x [[buffer(0)]], device const float* fn [[buffer(1)]],
                      device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device bfloat* collapsed [[buffer(4)]], device float* post [[buffer(5)]],
                      device float* comb [[buffer(6)]], constant G5Args& a [[buffer(7)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 4 * a.D, MIX = 24;
  device const bfloat* xr = x + (size_t)t * W;
  threadgroup float red[8][25];
  threadgroup float tg_pre[4];
  float ss = 0.f;
  for (int i = tid; i < W; i += 256) { float v = float(xr[i]); ss += v * v; }
  ss = simd_sum(ss);
  if (lane == 0) red[sg][24] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s][24];
  const float r = rsqrt(tot / W + a.eps);
  float acc[24];
  for (int j = 0; j < MIX; j++) acc[j] = 0.f;
  for (int i = tid; i < W; i += 256) {
    float z = float(xr[i]) * r;
    for (int j = 0; j < MIX; j++) acc[j] += z * fn[(size_t)j * W + i];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int j = 0; j < MIX; j++) {
    float v = simd_sum(acc[j]);
    if (lane == 0) red[sg][j] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float m[24];
    for (int j = 0; j < MIX; j++) { float v = 0.f; for (int s = 0; s < 8; s++) v += red[s][j]; m[j] = v; }
    const float eps = 1e-6f;  // hc_eps
    for (int i = 0; i < 4; i++) {
      tg_pre[i] = 1.f / (1.f + exp(-(m[i] * scale[0] + base[i]))) + eps;
      post[(size_t)t * 4 + i] = 2.f / (1.f + exp(-(m[4 + i] * scale[1] + base[4 + i])));
    }
    float c[4][4];
    for (int i = 0; i < 4; i++) {
      float mx = -INFINITY;
      for (int j = 0; j < 4; j++) { c[i][j] = m[8 + i * 4 + j] * scale[2] + base[8 + i * 4 + j]; mx = max(mx, c[i][j]); }
      float s = 0.f;
      for (int j = 0; j < 4; j++) { c[i][j] = exp(c[i][j] - mx); s += c[i][j]; }
      for (int j = 0; j < 4; j++) c[i][j] = c[i][j] / s + eps;
    }
    for (int j = 0; j < 4; j++) { float s = 0.f; for (int i = 0; i < 4; i++) s += c[i][j]; for (int i = 0; i < 4; i++) c[i][j] /= s + eps; }
    for (int it = 1; it < a.n; it++) {  // a.n = sinkhorn_iters
      for (int i = 0; i < 4; i++) { float s = 0.f; for (int j = 0; j < 4; j++) s += c[i][j]; for (int j = 0; j < 4; j++) c[i][j] /= s + eps; }
      for (int j = 0; j < 4; j++) { float s = 0.f; for (int i = 0; i < 4; i++) s += c[i][j]; for (int i = 0; i < 4; i++) c[i][j] /= s + eps; }
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) comb[(size_t)t * 16 + i * 4 + j] = c[i][j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int d = tid; d < a.D; d += 256) {
    float v = 0.f;
    for (int i = 0; i < 4; i++) v += tg_pre[i] * float(xr[(size_t)i * a.D + d]);
    collapsed[(size_t)t * a.D + d] = bfloat(v);
  }
}

// Hyper-connection expand: x[t][i][d] = bf16(post_i * r[t][d] + sum_j comb[j][i] * x[t][j][d]) (in place).
kernel void g5_hc_expand(device bfloat* x [[buffer(0)]], device const bfloat* r [[buffer(1)]],
                         device const float* post [[buffer(2)]], device const float* comb [[buffer(3)]],
                         constant G5Args& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  int d = gid.x, t = gid.y;
  if (d >= a.D || t >= a.T) return;
  device bfloat* xr = x + (size_t)t * 4 * a.D;
  float res[4];
  for (int j = 0; j < 4; j++) res[j] = float(xr[(size_t)j * a.D + d]);
  const float rv = float(r[(size_t)t * a.D + d]);
  for (int i = 0; i < 4; i++) {
    float v = post[(size_t)t * 4 + i] * rv;
    for (int j = 0; j < 4; j++) v += comb[(size_t)t * 16 + j * 4 + i] * res[j];
    xr[(size_t)i * a.D + d] = bfloat(v);
  }
}

// RMSNorm as mx.fast.rms_norm: w * bf16(x * rsqrt(mean(x^2) + eps)). Rows of a.D, input row stride a.stride.
kernel void g5_rmsnorm(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                       device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* xr = x + (size_t)t * a.stride;
  float ss = 0.f;
  for (int i = tid; i < a.D; i += 256) { float v = float(xr[i]); ss += v * v; }
  ss = simd_sum(ss);
  if (lane == 0) red[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float r = rsqrt(tot / a.D + a.eps);
  for (int i = tid; i < a.D; i += 256) out[(size_t)t * a.D + i] = bfloat(float(w[i]) * float(bfloat(float(xr[i]) * r)));
}

// The mean of the 4 streams (h.mean(axis=2)).
kernel void g5_mean4(device const bfloat* x [[buffer(0)]], device bfloat* out [[buffer(1)]],
                     constant G5Args& a [[buffer(2)]], uint2 gid [[thread_position_in_grid]]) {
  int d = gid.x, t = gid.y;
  if (d >= a.D || t >= a.T) return;
  float v = 0.f;
  for (int s = 0; s < 4; s++) v += float(x[((size_t)t * 4 + s) * a.D + d]);
  out[(size_t)t * a.D + d] = bfloat(v * 0.25f);
}

// KDA short conv: three planes p (q, k, v) of [T][C] each (C = a.D); weight [3C][4] (bf16, row = channel);
// out = silu(sum_j w[c][j] * in[t - 3 + j][c]) (zero history).
kernel void g5_conv_silu(device const bfloat* in [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                         device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                         uint3 gid [[thread_position_in_grid]]) {
  int c = gid.x, t = gid.y, p = gid.z;
  if (c >= a.D || t >= a.T) return;
  device const bfloat* src = in + (size_t)p * a.T * a.D;
  const int ch = p * a.D + c;
  float v = 0.f;
  for (int j = 0; j < 4; j++) {
    int tt = t - 3 + j;
    if (tt >= 0) v += float(w[ch * 4 + j]) * float(src[(size_t)tt * a.D + c]);
  }
  bfloat vb = bfloat(v);
  float f = float(vb);
  out[(size_t)p * a.T * a.D + (size_t)t * a.D + c] = bfloat(f / (1.f + exp(-f)));
}

// q, k l2norm per head of 128 (q also * 128^-0.5), in place on planes 0 and 1. One simdgroup per (t, h, plane).
kernel void g5_qk_l2(device bfloat* qk [[buffer(0)]], constant G5Args& a [[buffer(1)]],
                     uint3 gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  int h = gid.x, t = gid.y, p = gid.z;
  device bfloat* v = qk + (size_t)p * a.T * a.D + (size_t)t * a.D + h * 128;
  float x[4], ss = 0.f;
  for (int i = 0; i < 4; i++) { x[i] = float(v[lane * 4 + i]); ss += x[i] * x[i]; }
  ss = simd_sum(ss);
  float r = rsqrt(ss + 1e-6f) * (p == 0 ? rsqrt(128.f) : 1.f);
  for (int i = 0; i < 4; i++) v[lane * 4 + i] = bfloat(x[i] * r);
}

// KDA gates: g[t][c] = exp(lb * sigmoid(exp(A_log[h]) * (a[t][c] + dt_bias[c]))) (f32), beta = bf16(sigmoid(b)).
kernel void g5_kda_gates(device const bfloat* fa [[buffer(0)]], device const float* A_log [[buffer(1)]],
                         device const float* dt_bias [[buffer(2)]], device float* g [[buffer(3)]],
                         device const bfloat* b [[buffer(4)]], device float* beta [[buffer(5)]],
                         constant G5Args& a [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  int c = gid.x, t = gid.y;
  if (t >= a.T) return;
  if (c < a.D) {
    int h = c / 128;
    float z = exp(A_log[h]) * (float(fa[(size_t)t * a.D + c]) + dt_bias[c]);
    g[(size_t)t * a.D + c] = exp(a.eps * (1.f / (1.f + exp(-z))));  // a.eps carries the lower bound (-5)
  }
  if (c < a.H) {
    float bv = float(b[(size_t)t * a.H + c]);
    beta[(size_t)t * a.H + c] = float(bfloat(1.f / (1.f + exp(-bv))));
  }
}

// The KDA delta rule over T steps (mlx-vlm gated_delta_step_vec, one sequence, zero initial state):
// grid (32, Dv, H), threadgroup (32, 4). q, k, v: planes [T][H][128] bf16; g [T][H*128] f32; beta [T][H] f32.
kernel void g5_kda(device const bfloat* qkv [[buffer(0)]], device const float* g [[buffer(1)]],
                   device const float* beta [[buffer(2)]], device bfloat* y [[buffer(3)]],
                   device float* state_out [[buffer(4)]], constant G5Args& a [[buffer(5)]],
                   uint3 tpg [[thread_position_in_grid]], uint3 tptg [[thread_position_in_threadgroup]]) {
  const int Dk = 128, n_per_t = 4, hv = tpg.z, dv = tpg.y, dk = tptg.x;
  const size_t plane = (size_t)a.T * a.D;
  device const bfloat* q = qkv + hv * Dk;
  device const bfloat* k = qkv + plane + hv * Dk;
  device const bfloat* v = qkv + 2 * plane + hv * Dk;
  float st[4] = {0.f, 0.f, 0.f, 0.f};
  for (int t = 0; t < a.T; t++) {
    const size_t ro = (size_t)t * a.D;
    float kv = 0.f;
    for (int i = 0; i < n_per_t; i++) {
      int s = n_per_t * dk + i;
      st[i] = st[i] * g[ro + hv * Dk + s];
      kv += st[i] * float(k[ro + s]);
    }
    kv = simd_sum(kv);
    float delta = (float(v[ro + dv]) - kv) * beta[(size_t)t * a.H + hv];
    float out = 0.f;
    for (int i = 0; i < n_per_t; i++) {
      int s = n_per_t * dk + i;
      st[i] = st[i] + float(k[ro + s]) * delta;
      out += st[i] * float(q[ro + s]);
    }
    out = simd_sum(out);
    if (dk == 0) y[ro + hv * Dk + dv] = bfloat(out);
  }
  for (int i = 0; i < n_per_t; i++) state_out[((size_t)hv * Dk + dv) * Dk + n_per_t * dk + i] = st[i];
}

// RMSNormGated (fp32): out = w * (y * rsqrt(mean(y^2) + eps)) * sigmoid(gate), per head of 128. One simdgroup per (t, h).
kernel void g5_onorm(device const bfloat* y [[buffer(0)]], device const bfloat* gate [[buffer(1)]],
                     device const bfloat* w [[buffer(2)]], device bfloat* out [[buffer(3)]],
                     constant G5Args& a [[buffer(4)]], uint2 gid [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  int h = gid.x, t = gid.y;
  const size_t o = (size_t)t * a.D + h * 128;
  float x[4], ss = 0.f;
  for (int i = 0; i < 4; i++) { x[i] = float(y[o + lane * 4 + i]); ss += x[i] * x[i]; }
  ss = simd_sum(ss);
  float r = rsqrt(ss / 128.f + a.eps);
  for (int i = 0; i < 4; i++) {
    int d = lane * 4 + i;
    float gt = float(gate[o + d]);
    out[o + d] = bfloat(float(w[d]) * (x[i] * r) * (1.f / (1.f + exp(-gt))));
  }
}

// Causal MLA (NoPE, absorbed) over each query's allowed keys: all s <= t (dense; sel == nullptr via a.n == 0), or,
// with the DSA selection (a.n = pools per row), the keys of the selected complete windows plus the current partial
// window [floor((t+1)/4)*4, t]. qlat [H][T][512], lat [T][512], out [H][T][512], sel [T][a.n] (uchar).
// One threadgroup (256) per (t, h); the key list (<= 2051: dense only while T <= 2048) in threadgroup memory.
kernel void g5_mla_attn(device const bfloat* qlat [[buffer(0)]], device const bfloat* lat [[buffer(1)]],
                        device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                        device const uchar* sel [[buffer(4)]],
                        uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int t = gid.x, h = gid.y, L = 512;
  threadgroup float sc[2304];  // <= 2051 keys: dense rows only while T <= 2048, DSA rows 512 x 4 + 3
  threadgroup int keys[2304];
  threadgroup float q[512];
  threadgroup float red[8];
  threadgroup int ktot[16];
  device const bfloat* qr = qlat + ((size_t)h * a.T + t) * L;
  for (int i = tid; i < L; i += 256) q[i] = float(qr[i]);
  // ascending key list (g5_keylist.h; was an atomic append, nondeterministic order)
  const int n = g5_key_list<256>(keys, 2304, sel + (size_t)t * a.n, t, a.n == 0, ktot, tid, lane, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -INFINITY;
  for (int i = tid; i < n; i += 256) {
    device const bfloat* kr = lat + (size_t)keys[i] * L;
    float v = 0.f;
    for (int d = 0; d < L; d++) v += q[d] * float(kr[d]);
    v *= a.eps;  // a.eps carries the softmax scale
    sc[i] = v;
    mx = max(mx, v);
  }
  mx = simd_max(mx);
  if (lane == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = red[0];
  for (int s = 1; s < 8; s++) mx = max(mx, red[s]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.f;
  for (int i = tid; i < n; i += 256) { float e = exp(sc[i] - mx); sc[i] = e; sum += e; }
  sum = simd_sum(sum);
  if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float inv = 1.f / tot;
  for (int d = tid; d < L; d += 256) {
    float v = 0.f;
    for (int i = 0; i < n; i++) v += sc[i] * float(lat[(size_t)keys[i] * L + d]);
    out[((size_t)h * a.T + t) * L + d] = bfloat(v * inv);
  }
}

// DSA indexer pieces (Glm5NextIndexer; prefill without a cache).
// LayerNorm over rows of 128 (weight, bias, eps 1e-6), one simdgroup per row.
kernel void g5_layernorm128(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                            device const bfloat* b [[buffer(2)]], device bfloat* out [[buffer(3)]],
                            uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float v[4], s = 0.f;
  for (int i = 0; i < 4; i++) { v[i] = float(x[(size_t)t * 128 + lane * 4 + i]); s += v[i]; }
  const float mean = simd_sum(s) / 128.f;
  float ss = 0.f;
  for (int i = 0; i < 4; i++) { v[i] -= mean; ss += v[i] * v[i]; }
  const float r = rsqrt(simd_sum(ss) / 128.f + 1e-6f);
  for (int i = 0; i < 4; i++) {
    int d = lane * 4 + i;
    out[(size_t)t * 128 + d] = bfloat(v[i] * r * float(w[d]) + float(b[d]));
  }
}
// out[t][j] = bf16(sum_k x[t][k] * W[j][k]) for a raw bf16 W [a.H][a.D]; one simdgroup per (j, t).
kernel void g5_mm_raw(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                      uint2 gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int j = gid.x, t = gid.y;
  float v = 0.f;
  for (int k = lane; k < a.D; k += 32) v += float(x[(size_t)t * a.D + k]) * float(W[(size_t)j * a.D + k]);
  v = simd_sum(v);
  if (lane == 0) out[(size_t)t * a.H + j] = bfloat(v);
}
// g5_mm_raw on the lane-major copy of W (G5_IGATE_LM; Wl[j][b][lane][8] = W[j][lane + 32 * (8 * b + i)]): lane l sums
// x[t][l + 32 * i] * W[j][l + 32 * i] for i = 0, 1, ... in the same order as g5_mm_raw, then the same simd_sum.
kernel void g5_mm_raw_lm(device const bfloat* x [[buffer(0)]], device const bfloat* Wl [[buffer(1)]],
                         device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int j = gid.x, t = gid.y, nb = a.D / 256;
  device const bfloat* xr = x + (size_t)t * a.D + lane;
  device const bfloat4* w = (device const bfloat4*)(Wl + (size_t)j * a.D) + 2 * lane;
  float v = 0.f;
  for (int b = 0; b < nb; b++) {
    const bfloat4 w0 = w[64 * b], w1 = w[64 * b + 1];
    for (int i = 0; i < 4; i++) v += float(xr[(8 * b + i) * 32]) * float(w0[i]);
    for (int i = 0; i < 4; i++) v += float(xr[(8 * b + 4 + i) * 32]) * float(w1[i]);
  }
  v = simd_sum(v);
  if (lane == 0) out[(size_t)t * a.H + j] = bfloat(v);
}
// g5_mm_raw_lm with NJ outputs a simdgroup (G5_IGATE_LM = 2 / 4; the rest of the single-user gap on a Mac Studio M5 Ultra 512 GB): each x value is read
// once for NJ gate rows; every output's lane sum keeps g5_mm_raw_lm's products in the same order, then the same simd_sum.
template <int NJ>
kernel void g5_mm_raw_lmj(device const bfloat* x [[buffer(0)]], device const bfloat* Wl [[buffer(1)]],
                          device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                          uint2 gid [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  const int j0 = gid.x * NJ, t = gid.y, nb = a.D / 256;
  device const bfloat* xr = x + (size_t)t * a.D + lane;
  device const bfloat4* w = (device const bfloat4*)(Wl + (size_t)j0 * a.D) + 2 * lane;
  const size_t js = (size_t)a.D / 4;  // one gate row in bfloat4
  float v[NJ];
  for (int jj = 0; jj < NJ; jj++) v[jj] = 0.f;
  for (int b = 0; b < nb; b++) {
    float xv[8];
    for (int i = 0; i < 8; i++) xv[i] = float(xr[(8 * b + i) * 32]);
    for (int jj = 0; jj < NJ; jj++) {
      const bfloat4 w0 = w[jj * js + 64 * b], w1 = w[jj * js + 64 * b + 1];
      for (int i = 0; i < 4; i++) v[jj] += xv[i] * float(w0[i]);
      for (int i = 0; i < 4; i++) v[jj] += xv[4 + i] * float(w1[i]);
    }
  }
  for (int jj = 0; jj < NJ; jj++) {
    const float s = simd_sum(v[jj]);
    if (lane == 0) out[(size_t)t * a.H + j0 + jj] = bfloat(s);
  }
}
template [[host_name("g5_mm_raw_lm2")]] kernel void g5_mm_raw_lmj<2>(device const bfloat*, device const bfloat*,
    device bfloat*, constant G5Args&, uint2, uint);
template [[host_name("g5_mm_raw_lm4")]] kernel void g5_mm_raw_lmj<4>(device const bfloat*, device const bfloat*,
    device bfloat*, constant G5Args&, uint2, uint);
// Pooled index keys: pool[p][i] = bf16(sum_r softmax_r(g[4p+r][i] + ape[r][i]) * k[4p+r][i]), a.n = pools.
kernel void g5_pool(device const bfloat* k [[buffer(0)]], device const bfloat* g [[buffer(1)]],
                    device const float* ape [[buffer(2)]], device bfloat* pool [[buffer(3)]],
                    constant G5Args& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, p = gid.y;
  if (i >= 128 || p >= a.n) return;
  float l[4], m = -INFINITY;
  for (int r = 0; r < 4; r++) { l[r] = float(bfloat(float(g[(size_t)(4 * p + r) * 128 + i]) + ape[r * 128 + i])); m = max(m, l[r]); }
  float s = 0.f;
  for (int r = 0; r < 4; r++) { l[r] = exp(l[r] - m); s += l[r]; }
  float v = 0.f;
  for (int r = 0; r < 4; r++) v += float(bfloat(l[r] / s)) * float(k[(size_t)(4 * p + r) * 128 + i]);
  pool[(size_t)p * 128 + i] = bfloat(v);
}
// Index scores and the top-512 window selection for query t: candidates p with (p + 1) * 4 - 1 <= t;
// score_p = sum_h bf16(w_h * scale) * relu(bf16(q_h . pool_p)) (32 heads x 128); sel[t][p] = 1 for the 512 best
// (all candidates when there are <= 512). a.n = pools per row (T / 4), a.eps = weight scale. One threadgroup (256)
// per t; scores in threadgroup memory (<= 2048 candidates: T <= 8192).
kernel void g5_idx_select(device const bfloat* q [[buffer(0)]], device const bfloat* pool [[buffer(1)]],
                          device const bfloat* w [[buffer(2)]], device uchar* sel [[buffer(3)]],
                          constant G5Args& a [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sc[2048];
  threadgroup float qv[32 * 128];
  threadgroup float wv[32];
  const int nc = min((int)(t + 1) / 4, 2048);
  for (int i = tid; i < 32 * 128; i += 256) qv[i] = float(q[(size_t)t * 4096 + i]);
  if (tid < 32) wv[tid] = float(bfloat(float(w[(size_t)t * 32 + tid]) * a.eps));
  for (int p = tid; p < a.n; p += 256) sel[(size_t)t * a.n + p] = 0;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = tid; p < nc; p += 256) {
    device const bfloat* pk = pool + (size_t)p * 128;
    float tot = 0.f;
    for (int h = 0; h < 32; h++) {
      float d = 0.f;
      for (int i = 0; i < 128; i++) d += qv[h * 128 + i] * float(pk[i]);
      tot += float(bfloat(wv[h] * max(float(bfloat(d)), 0.f)));
    }
    sc[p] = float(bfloat(tot));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = tid; p < nc; p += 256) {
    int rank = 0;
    if (nc > 512) {
      const float v = sc[p];
      for (int o = 0; o < nc; o++) rank += (sc[o] > v) || (sc[o] == v && o < p);
    }
    if (rank < 512) sel[(size_t)t * a.n + p] = 1;
  }
}

// [H][T][Dh] -> [T][H][Dh] (a.D = Dh).
kernel void g5_heads_to_rows(device const bfloat* in [[buffer(0)]], device bfloat* out [[buffer(1)]],
                             constant G5Args& a [[buffer(2)]], uint3 gid [[thread_position_in_grid]]) {
  int d = gid.x, t = gid.y, h = gid.z;
  if (d >= a.D || t >= a.T) return;
  out[((size_t)t * a.H + h) * a.D + d] = in[((size_t)h * a.T + t) * a.D + d];
}

// Clamped SwiGLU: out = bf16(silu(min(gate, lim)) * clip(up, -lim, lim)), bf16 steps as the eager MLX chain.
kernel void g5_swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
  int n = gid.x, t = gid.y;
  if (n >= a.D || t >= a.T) return;
  const size_t i = (size_t)t * a.D + n;
  float gv = min(float(gate[i]), a.eps), uv = clamp(float(up[i]), -a.eps, a.eps);
  bfloat sg = bfloat(gv / (1.f + exp(-gv)));
  out[i] = bfloat(float(sg) * uv);
}

// MoE router (noaux_tc, n_group 1): logits = x @ W^T (fp32; W [E][D] f32), s = sigmoid, select top-k of s + bias,
// weights = s[sel] / sum * scale. One threadgroup (256) per row. a.n = E, a.H = top_k, a.eps = routed scale.
kernel void g5_router(device const bfloat* x [[buffer(0)]], device const float* W [[buffer(1)]],
                      device const float* bias [[buffer(2)]], device int* idx [[buffer(3)]],
                      device float* wt [[buffer(4)]], constant G5Args& a [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float s[512];
  threadgroup float xv[4096];  // D <= 4096
  for (int i = tid; i < a.D; i += 256) xv[i] = float(x[(size_t)t * a.D + i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = tid; e < a.n; e += 256) {
    device const float* w = W + (size_t)e * a.D;
    float v = 0.f;
    for (int i = 0; i < a.D; i++) v += xv[i] * w[i];
    s[e] = 1.f / (1.f + exp(-v));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int sel[32];
    float tot = 0.f;
    for (int k = 0; k < a.H; k++) {
      int best = -1; float bv = -INFINITY;
      for (int e = 0; e < a.n; e++) {
        bool used = false;
        for (int j = 0; j < k; j++) used |= sel[j] == e;
        float v = s[e] + bias[e];
        if (!used && v > bv) { bv = v; best = e; }
      }
      sel[k] = best;
      tot += s[best];
    }
    for (int k = 0; k < a.H; k++) {
      idx[(size_t)t * a.H + k] = sel[k];
      wt[(size_t)t * a.H + k] = s[sel[k]] / tot * a.eps;
    }
  }
}

// Gather rows: out[i][d] = x[rows[i]][d].
kernel void g5_gather(device const bfloat* x [[buffer(0)]], device const int* rows [[buffer(1)]],
                      device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                      uint2 gid [[thread_position_in_grid]]) {
  int d = gid.x, i = gid.y;
  if (d >= a.D || i >= a.T) return;
  out[(size_t)i * a.D + d] = x[(size_t)rows[i] * a.D + d];
}

// Weighted scatter-add of one expert's rows: acc[rows[i]][d] += w[i] * y[i][d] (fp32 accumulator).
kernel void g5_scatter(device const bfloat* y [[buffer(0)]], device const int* rows [[buffer(1)]],
                       device const float* w [[buffer(2)]], device float* acc [[buffer(3)]],
                       constant G5Args& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  int d = gid.x, i = gid.y;
  if (d >= a.D || i >= a.T) return;
  acc[(size_t)rows[i] * a.D + d] += w[i] * float(y[(size_t)i * a.D + d]);
}

// out = bf16(bf16(acc) + shared) (switch_mlp's weighted sum in the input dtype, then + shared experts).
kernel void g5_moe_out(device const float* acc [[buffer(0)]], device const bfloat* shared [[buffer(1)]],
                       device bfloat* out [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                       uint2 gid [[thread_position_in_grid]]) {
  int d = gid.x, t = gid.y;
  if (d >= a.D || t >= a.T) return;
  const size_t i = (size_t)t * a.D + d;
  out[i] = bfloat(float(bfloat(acc[i])) + float(shared[i]));
}

kernel void g5_zero_f32(device float* x [[buffer(0)]], constant G5Args& a [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < a.n) x[i] = 0.f;
}

// ---- Stepping engine (src/glm5f_eng.h): a ragged step of rows from several sequences, each in its own cache slot.
// Per row r: rs[r] = sequence index in the step, rp[r] = absolute position. Per sequence s: sl = slot, p0 = first
// position this step, r0 = first row, n = rows.
struct G5Seq { int slot, p0, r0, n; };
struct G5Step { int R, NS, C, H, cap, capP; float eps; };

// Short conv over the step's rows with each sequence's 3-position tail: x(pp) = 0 (pp < 0), the step's raw input
// (pp >= p0), else tail[slot][pp - (p0 - 3)][ch]. in: planes [3][R][C]; tail [slots][3][3C]; out planes [3][R][C].
kernel void g5s_conv(device const bfloat* in [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                     device const bfloat* tail [[buffer(2)]], device bfloat* out [[buffer(3)]],
                     device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                     device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                     uint3 gid [[thread_position_in_grid]]) {
  const int c = gid.x, r = gid.y, p = gid.z;
  if (c >= a.C || r >= a.R) return;
  const G5Seq q = sq[rs[r]];
  const int ch = p * a.C + c, pos = rp[r];
  float v = 0.f;
  for (int j = 0; j < 4; j++) {
    const int pp = pos - 3 + j;
    float x = 0.f;
    if (pp >= q.p0) x = float(in[(size_t)p * a.R * a.C + (size_t)(q.r0 + pp - q.p0) * a.C + c]);
    else if (pp >= 0) x = float(tail[((size_t)q.slot * 3 + (pp - (q.p0 - 3))) * 3 * a.C + ch]);
    v += float(w[ch * 4 + j]) * x;
  }
  const float f = float(bfloat(v));
  out[(size_t)p * a.R * a.C + (size_t)r * a.C + c] = bfloat(f / (1.f + exp(-f)));
}
// After the conv: tail <- the raw inputs of the last 3 positions (p0 + n - 3 .. p0 + n - 1). grid (3C, NS).
kernel void g5s_conv_tail(device const bfloat* in [[buffer(0)]], device bfloat* tail [[buffer(1)]],
                          device const G5Seq* sq [[buffer(2)]], constant G5Step& a [[buffer(3)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int ch = gid.x, s = gid.y;
  if (ch >= 3 * a.C || s >= a.NS) return;
  const G5Seq q = sq[s];
  const int p = ch / a.C, c = ch % a.C, end = q.p0 + q.n;
  bfloat nv[3];
  for (int j = 0; j < 3; j++) {
    const int pp = end - 3 + j;
    nv[j] = pp < 0 ? bfloat(0.f) : pp >= q.p0 ? in[(size_t)p * a.R * a.C + (size_t)(q.r0 + pp - q.p0) * a.C + c]
                                              : tail[((size_t)q.slot * 3 + (pp - (q.p0 - 3))) * 3 * a.C + ch];
  }
  for (int j = 0; j < 3; j++) tail[((size_t)q.slot * 3 + j) * 3 * a.C + ch] = nv[j];
}
// KDA recurrence per (sequence, head, dv) over the sequence's rows, state in its slot: st [slots][H][128][128] f32.
kernel void g5s_kda(device const bfloat* qkv [[buffer(0)]], device const float* g [[buffer(1)]],
                    device const float* beta [[buffer(2)]], device bfloat* y [[buffer(3)]],
                    device float* st [[buffer(4)]], device const G5Seq* sq [[buffer(5)]],
                    constant G5Step& a [[buffer(6)]],
                    uint3 tpg [[thread_position_in_grid]], uint3 tptg [[thread_position_in_threadgroup]]) {
  const int Dk = 128, s = tpg.z / a.H, hv = tpg.z % a.H, dv = tpg.y, dk = tptg.x;
  const G5Seq q = sq[s];
  const size_t plane = (size_t)a.R * a.C;
  device float* S = st + (((size_t)q.slot * a.H + hv) * Dk + dv) * Dk + 4 * dk;
  float x[4];
  for (int i = 0; i < 4; i++) x[i] = S[i];
  for (int r = q.r0; r < q.r0 + q.n; r++) {
    const size_t ro = (size_t)r * a.C + hv * Dk;
    float kv = 0.f;
    for (int i = 0; i < 4; i++) { x[i] *= g[ro + 4 * dk + i]; kv += x[i] * float(qkv[plane + ro + 4 * dk + i]); }
    kv = simd_sum(kv);
    const float delta = (float(qkv[2 * plane + ro + dv]) - kv) * beta[(size_t)r * a.H + hv];
    float o = 0.f;
    for (int i = 0; i < 4; i++) { x[i] += float(qkv[plane + ro + 4 * dk + i]) * delta; o += x[i] * float(qkv[ro + 4 * dk + i]); }
    o = simd_sum(o);
    if (dk == 0) y[ro + dv] = bfloat(o);
  }
  for (int i = 0; i < 4; i++) S[i] = x[i];
}
// Write rows of width W into a slot cache [slots][cap][W] at their positions. grid (W, R).
kernel void g5s_cache_put(device const bfloat* x [[buffer(0)]], device bfloat* cache [[buffer(1)]],
                          device const int* rs [[buffer(2)]], device const int* rp [[buffer(3)]],
                          device const G5Seq* sq [[buffer(4)]], constant G5Step& a [[buffer(5)]],
                          constant int& W [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, r = gid.y;
  if (i >= W || r >= a.R) return;
  cache[((size_t)sq[rs[r]].slot * a.cap + rp[r]) * W + i] = x[(size_t)r * W + i];
}
// MLA per-row norms and cache writes of a decode-sized step in one launch (refactor P19k, G5_MLA_NORMS). Part 0: q_a
// RMSNorm -> qan (g5_rmsnorm); part 1: kv_a RMSNorm -> the latent cache row (g5_rmsnorm + g5s_cache_put); part 2: the
// indexer key's LayerNorm(128) -> the index-key cache row (g5_layernorm128 + g5s_cache_put, simdgroup 0); part 3: the
// pool-gate row -> the gate cache row (g5s_cache_put). Each part keeps the replaced kernel's threads and expressions.
// grid (R, 4), 256 threads.
struct G5Mn { int qlora, kv, cap; float eps; };
kernel void g5_mla_norms(device const bfloat* qa [[buffer(0)]], device const bfloat* wqa [[buffer(1)]],
                         device bfloat* qan [[buffer(2)]], device const bfloat* kva [[buffer(3)]],
                         device const bfloat* wkv [[buffer(4)]], device bfloat* lat [[buffer(5)]],
                         device const bfloat* ikr [[buffer(6)]], device const bfloat* ikw [[buffer(7)]],
                         device const bfloat* ikb [[buffer(8)]], device bfloat* ikc [[buffer(9)]],
                         device const bfloat* igs [[buffer(10)]], device bfloat* igc [[buffer(11)]],
                         device const int* rs [[buffer(12)]], device const int* rp [[buffer(13)]],
                         device const G5Seq* sq [[buffer(14)]], constant G5Mn& a [[buffer(15)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int t = tg.x, part = tg.y;
  const size_t crow = (size_t)sq[rs[t]].slot * a.cap + rp[t];
  if (part <= 1) {
    threadgroup float red[8];
    const int D = part == 0 ? a.qlora : a.kv;
    device const bfloat* xr = (part == 0 ? qa : kva) + (size_t)t * D;
    device const bfloat* w = part == 0 ? wqa : wkv;
    device bfloat* out = part == 0 ? qan + (size_t)t * D : lat + crow * D;
    float ss = 0.f;
    for (int i = tid; i < D; i += 256) { float v = float(xr[i]); ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (int s = 0; s < 8; s++) tot += red[s];
    const float r = rsqrt(tot / D + a.eps);
    for (int i = tid; i < D; i += 256) out[i] = bfloat(float(w[i]) * float(bfloat(float(xr[i]) * r)));
  } else if (part == 2) {
    if (sg != 0) return;
    float v[4], s = 0.f;
    for (int i = 0; i < 4; i++) { v[i] = float(ikr[(size_t)t * 128 + lane * 4 + i]); s += v[i]; }
    const float mean = simd_sum(s) / 128.f;
    float ss = 0.f;
    for (int i = 0; i < 4; i++) { v[i] -= mean; ss += v[i] * v[i]; }
    const float r = rsqrt(simd_sum(ss) / 128.f + 1e-6f);
    for (int i = 0; i < 4; i++) {
      int d = lane * 4 + i;
      ikc[crow * 128 + d] = bfloat(v[i] * r * float(ikw[d]) + float(ikb[d]));
    }
  } else if (tid < 128) {
    igc[crow * 128 + tid] = igs[(size_t)t * 128 + tid];
  }
}
// g5_mla_norms with the index gate folded in (G5_IGATE_FUSE=1, needs G5_IGATE_LM's lane-major gate; the rest of the
// single-user gap on a Mac Studio M5 Ultra 512 GB: one launch fewer a MLA layer): grid (R, 19); parts 0..2 as g5_mla_norms, parts 3..18 compute the 128
// gate outputs of the row (8 a threadgroup, one a simdgroup) exactly as g5_mm_raw_lm and write them to the gate cache.
kernel void g5_mla_norms_g(device const bfloat* qa [[buffer(0)]], device const bfloat* wqa [[buffer(1)]],
                         device bfloat* qan [[buffer(2)]], device const bfloat* kva [[buffer(3)]],
                         device const bfloat* wkv [[buffer(4)]], device bfloat* lat [[buffer(5)]],
                         device const bfloat* ikr [[buffer(6)]], device const bfloat* ikw [[buffer(7)]],
                         device const bfloat* ikb [[buffer(8)]], device bfloat* ikc [[buffer(9)]],
                         device const bfloat* x [[buffer(10)]], device bfloat* igc [[buffer(11)]],
                         device const int* rs [[buffer(12)]], device const int* rp [[buffer(13)]],
                         device const G5Seq* sq [[buffer(14)]], constant G5Mn& a [[buffer(15)]],
                           device const bfloat* Wl [[buffer(16)]], constant int& Dm [[buffer(17)]],
                         uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int t = tg.x, part = tg.y;
  const size_t crow = (size_t)sq[rs[t]].slot * a.cap + rp[t];
  if (part <= 1) {
    threadgroup float red[8];
    const int D = part == 0 ? a.qlora : a.kv;
    device const bfloat* xr = (part == 0 ? qa : kva) + (size_t)t * D;
    device const bfloat* w = part == 0 ? wqa : wkv;
    device bfloat* out = part == 0 ? qan + (size_t)t * D : lat + crow * D;
    float ss = 0.f;
    for (int i = tid; i < D; i += 256) { float v = float(xr[i]); ss += v * v; }
    ss = simd_sum(ss);
    if (lane == 0) red[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float tot = 0.f;
    for (int s = 0; s < 8; s++) tot += red[s];
    const float r = rsqrt(tot / D + a.eps);
    for (int i = tid; i < D; i += 256) out[i] = bfloat(float(w[i]) * float(bfloat(float(xr[i]) * r)));
  } else if (part == 2) {
    if (sg != 0) return;
    float v[4], s = 0.f;
    for (int i = 0; i < 4; i++) { v[i] = float(ikr[(size_t)t * 128 + lane * 4 + i]); s += v[i]; }
    const float mean = simd_sum(s) / 128.f;
    float ss = 0.f;
    for (int i = 0; i < 4; i++) { v[i] -= mean; ss += v[i] * v[i]; }
    const float r = rsqrt(simd_sum(ss) / 128.f + 1e-6f);
    for (int i = 0; i < 4; i++) {
      int d = lane * 4 + i;
      ikc[crow * 128 + d] = bfloat(v[i] * r * float(ikw[d]) + float(ikb[d]));
    }
  } else {  // parts 3..18: gate rows j = 8 (part - 3) + sg, g5_mm_raw_lm's lane sums in its order, then the same simd_sum
    const int j = 8 * (part - 3) + (int)sg, nb = Dm / 256;
    device const bfloat* xr = x + (size_t)t * Dm + lane;
    device const bfloat4* w = (device const bfloat4*)(Wl + (size_t)j * Dm) + 2 * lane;
    float v = 0.f;
    for (int b = 0; b < nb; b++) {
      const bfloat4 w0 = w[64 * b], w1 = w[64 * b + 1];
      for (int i = 0; i < 4; i++) v += float(xr[(8 * b + i) * 32]) * float(w0[i]);
      for (int i = 0; i < 4; i++) v += float(xr[(8 * b + 4 + i) * 32]) * float(w1[i]);
    }
    v = simd_sum(v);
    if (lane == 0) igc[crow * 128 + j] = bfloat(v);
  }
}
// Pools for the windows completed this step: p in [floor(p0 / 4), floor((p0 + n) / 4)), from the slot's index-key and
// gate caches ([slots][cap][128]) into pools [slots][capP][128]. grid (128, windows <= R / 4 + 1, NS).
kernel void g5s_pool(device const bfloat* kc [[buffer(0)]], device const bfloat* gc [[buffer(1)]],
                     device const float* ape [[buffer(2)]], device bfloat* pool [[buffer(3)]],
                     device const G5Seq* sq [[buffer(4)]], constant G5Step& a [[buffer(5)]],
                     uint3 gid [[thread_position_in_grid]]) {
  const int i = gid.x, s = gid.z;
  if (i >= 128 || s >= a.NS) return;
  const G5Seq q = sq[s];
  const int p = q.p0 / 4 + (int)gid.y;
  if (p >= (q.p0 + q.n) / 4) return;
  const size_t base = (size_t)q.slot * a.cap;
  float l[4], m = -INFINITY;
  for (int r = 0; r < 4; r++) { l[r] = float(bfloat(float(gc[(base + 4 * p + r) * 128 + i]) + ape[r * 128 + i])); m = max(m, l[r]); }
  float sum = 0.f;
  for (int r = 0; r < 4; r++) { l[r] = exp(l[r] - m); sum += l[r]; }
  float v = 0.f;
  for (int r = 0; r < 4; r++) v += float(bfloat(l[r] / sum)) * float(kc[(base + 4 * p + r) * 128 + i]);
  pool[((size_t)q.slot * a.capP + p) * 128 + i] = bfloat(v);
}
// Index scores per (row, candidate window) into sc [R][capP] (f32): sum_h bf16(w_h * scale) * relu(bf16(q_h . pool)).
// grid (capP, R) threads; candidates p < (pos + 1) / 4. a.eps = weight scale.
kernel void g5s_idx_score(device const bfloat* q [[buffer(0)]], device const bfloat* pool [[buffer(1)]],
                          device const bfloat* w [[buffer(2)]], device float* sc [[buffer(3)]],
                          device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                          device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                          uint2 gid [[thread_position_in_grid]]) {
  const int p = gid.x, r = gid.y;
  if (r >= a.R || p >= (rp[r] + 1) / 4 || p >= a.capP) return;
  device const bfloat* pk = pool + ((size_t)sq[rs[r]].slot * a.capP + p) * 128;
  device const bfloat* qr = q + (size_t)r * 4096;
  float tot = 0.f;
  for (int h = 0; h < 32; h++) {
    float d = 0.f;
    for (int i = 0; i < 128; i++) d += float(qr[h * 128 + i]) * float(pk[i]);
    const float wv = float(bfloat(float(w[(size_t)r * 32 + h]) * a.eps));
    tot += float(bfloat(wv * max(float(bfloat(d)), 0.f)));
  }
  sc[(size_t)r * a.capP + p] = float(bfloat(tot));
}
// Top-512 windows per row from sc: a threshold search (32 halvings of the [min, max] range over the candidates), then
// every score above it, then ties in window order. sel [R][capP] uchar. One threadgroup (256) per row.
kernel void g5s_idx_top(device const float* sc [[buffer(0)]], device uchar* sel [[buffer(1)]],
                        device const int* rp [[buffer(2)]], constant G5Step& a [[buffer(3)]],
                        uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float rf[8], rg[8];
  threadgroup int ri[8];
  const int nc = min((rp[r] + 1) / 4, a.capP);
  device const float* s = sc + (size_t)r * a.capP;
  device uchar* o = sel + (size_t)r * a.capP;
  for (int p = tid; p < a.capP; p += 256) o[p] = p < nc && nc <= 512 ? 1 : 0;
  if (nc <= 512) return;
  float lo = INFINITY, hi = -INFINITY;
  for (int p = tid; p < nc; p += 256) { lo = min(lo, s[p]); hi = max(hi, s[p]); }
  lo = simd_min(lo); hi = simd_max(hi);
  if (lane == 0) { rf[sg] = lo; rg[sg] = hi; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  lo = rf[0]; hi = rg[0];
  for (int i = 1; i < 8; i++) { lo = min(lo, rf[i]); hi = max(hi, rg[i]); }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // invariant: count(> hi) < 512 <= count(>= lo)
  for (int it = 0; it < 40 && hi > lo; it++) {
    const float mid = lo + (hi - lo) * 0.5f;
    if (mid <= lo || mid >= hi) break;
    int c = 0;
    for (int p = tid; p < nc; p += 256) c += s[p] >= mid;
    c = simd_sum(c);
    if (lane == 0) ri[sg] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    int tot = 0;
    for (int i = 0; i < 8; i++) tot += ri[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tot >= 512) lo = mid; else hi = mid;
  }
  // the 512th value is lo when count(>= lo) >= 512 and nothing distinct in (lo, hi): select > lo, then ties == lo.
  int c = 0;
  for (int p = tid; p < nc; p += 256) if (s[p] > lo) { o[p] = 1; c++; }
  c = simd_sum(c);
  if (lane == 0) ri[sg] = c;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    int tot = 0;
    for (int i = 0; i < 8; i++) tot += ri[i];
    for (int p = 0; p < nc && tot < 512; p++) if (s[p] == lo) { o[p] = 1; tot++; }
  }
}
// Causal MLA per (row, head) over the row's slot cache [slots][cap][512]: dense while pos < 2048, else the selected
// windows plus the partial window. qlat [H][R][512] -> out [H][R][512]. One threadgroup (256) per (row, head).
kernel void g5s_mla_attn(device const bfloat* qlat [[buffer(0)]], device const bfloat* cache [[buffer(1)]],
                         device bfloat* out [[buffer(2)]], device const uchar* sel [[buffer(3)]],
                         device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                         device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                         uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int r = gid.x, h = gid.y, L = 512, pos = rp[r];
  threadgroup float sc[2304];
  threadgroup int keys[2304];
  threadgroup float qv[512];
  threadgroup float red[8];
  threadgroup int ktot[16];
  device const bfloat* lat = cache + (size_t)sq[rs[r]].slot * a.cap * L;
  device const bfloat* qr = qlat + ((size_t)h * a.R + r) * L;
  for (int i = tid; i < L; i += 256) qv[i] = float(qr[i]);
  const int n = g5_key_list<256>(keys, 2304, sel + (size_t)r * a.capP, pos, pos < 2048, ktot, tid, lane, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float mx = -INFINITY;
  for (int i = tid; i < n; i += 256) {
    device const bfloat* kr = lat + (size_t)keys[i] * L;
    float v = 0.f;
    for (int d = 0; d < L; d++) v += qv[d] * float(kr[d]);
    v *= a.eps;
    sc[i] = v;
    mx = max(mx, v);
  }
  mx = simd_max(mx);
  if (lane == 0) red[sg] = mx;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  mx = red[0];
  for (int s = 1; s < 8; s++) mx = max(mx, red[s]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float sum = 0.f;
  for (int i = tid; i < n; i += 256) { float e = exp(sc[i] - mx); sc[i] = e; sum += e; }
  sum = simd_sum(sum);
  if (lane == 0) red[sg] = sum;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int s = 0; s < 8; s++) tot += red[s];
  const float inv = 1.f / tot;
  for (int d = tid; d < L; d += 256) {
    float v = 0.f;
    for (int i = 0; i < n; i++) v += sc[i] * float(lat[(size_t)keys[i] * L + d]);
    out[((size_t)h * a.R + r) * L + d] = bfloat(v * inv);
  }
}
// Gather rows: out[i][d] = x[rows[i]][d] for rows of width a.C (generic; G5Step for its sizes). grid (C, n).
kernel void g5s_rows(device const bfloat* x [[buffer(0)]], device const int* rows [[buffer(1)]],
                     device bfloat* out [[buffer(2)]], constant int& W [[buffer(3)]], constant int& n [[buffer(4)]],
                     uint2 gid [[thread_position_in_grid]]) {
  if ((int)gid.x >= W || (int)gid.y >= n) return;
  out[(size_t)gid.y * W + gid.x] = x[(size_t)rows[gid.y] * W + gid.x];
}

// ---- Decode MoE on the GPU (no host sync): plan the step's unique experts, then gate/up + clamped SwiGLU and down
// with each unique expert's weights read once for every pick of it, then the weighted combine (+ shared expert).
// Picks q = t * K + k (token t, slot k). plan (ints): [0] nuniq, [1, 1 + U) uexp, [1 + U, 1 + 2U) ucnt,
// [1 + 2U, ...) upick [U][MR] (pick indices). U = R * K, MR = R (a token picks an expert once).
// a.T = R, a.H = K, a.n = E. One threadgroup (256): thread 0 builds the plan.
kernel void g5m_plan(device const int* idx [[buffer(0)]], device int* plan [[buffer(1)]],
                     constant G5Args& a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup short mark[512];
  for (int i = tid; i < a.n; i += 256) mark[i] = -1;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  const int U = a.T * a.H, MR = a.T;
  device int* uexp = plan + 1;
  device int* ucnt = plan + 1 + U;
  device int* upick = plan + 1 + 2 * U;
  int c = 0;
  for (int q = 0; q < U; q++) {
    const int e = idx[q];
    int u = mark[e];
    if (u < 0) { u = c++; mark[e] = short(u); uexp[u] = e; ucnt[u] = 0; }
    upick[u * MR + ucnt[u]++] = q;
  }
  plan[0] = c;
}
// Gate/up for unique expert u = tg.y, columns n = tg.x * 8 + simdgroup: act[q][n] = clamped SwiGLU for each pick q of
// u (x row q / K). Weights: stacked affine [E][N][K] (group 64). Up to 32 picks per pass (more: repeated passes).
// a.T = R, a.H = K (top-k), a.D = hidden (input K), a.n = I (N), a.eps = swiglu limit.
template <int GB, int UB>
kernel void g5m_gu(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                   device const uint* GW [[buffer(2)]], device const bfloat* GS [[buffer(3)]], device const bfloat* GZ [[buffer(4)]],
                   device const uint* UW [[buffer(5)]], device const bfloat* US [[buffer(6)]], device const bfloat* UZ [[buffer(7)]],
                   device bfloat* act [[buffer(8)]], constant G5Args& a [[buffer(9)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, n = tg.x * 8 + sg, U = a.T * a.H, MR = a.T, K = a.D, N = a.n;
  if (u >= plan[0] || n >= N) return;
  const int e = plan[1 + u], cnt = plan[1 + U + u];
  device const int* picks = plan + 1 + 2 * U + u * MR;
  constexpr int GP = 32 / GB, UP = 32 / UB;
  const int gwords = K / GP, uwords = K / UP, groups = K / 64;
  const size_t grow = (size_t)e * N + n;
  device const uint* gw = GW + grow * gwords;
  device const uint* uw = UW + grow * uwords;
  device const bfloat* gs = GS + grow * groups; device const bfloat* gz = GZ + grow * groups;
  device const bfloat* us = US + grow * groups; device const bfloat* uz = UZ + grow * groups;
  for (int c0 = 0; c0 < cnt; c0 += 32) {
    const int cn = min(32, cnt - c0);
    float ag[32], au[32];
    for (int r = 0; r < 32; r++) { ag[r] = 0.f; au[r] = 0.f; }
    // lanes over 8-value chunks of K: k0 = 8 * (lane + 32 * j)
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
      const int gi = k0 / 64;
      float wg[8], wu[8];
      if (GB == 4) { uint w = gw[k0 / 8]; for (int i = 0; i < 8; i++) wg[i] = float((w >> (4 * i)) & 15); }
      else { uint w0 = gw[k0 / 4], w1 = gw[k0 / 4 + 1]; for (int i = 0; i < 4; i++) { wg[i] = float((w0 >> (8 * i)) & 255); wg[4 + i] = float((w1 >> (8 * i)) & 255); } }
      if (UB == 4) { uint w = uw[k0 / 8]; for (int i = 0; i < 8; i++) wu[i] = float((w >> (4 * i)) & 15); }
      else { uint w0 = uw[k0 / 4], w1 = uw[k0 / 4 + 1]; for (int i = 0; i < 4; i++) { wu[i] = float((w0 >> (8 * i)) & 255); wu[4 + i] = float((w1 >> (8 * i)) & 255); } }
      const float sg_ = float(gs[gi]), zg = float(gz[gi]), su = float(us[gi]), zu = float(uz[gi]);
      for (int r = 0; r < cn; r++) {
        device const bfloat* xr = x + (size_t)(picks[c0 + r] / a.H) * K + k0;
        float qg = 0.f, qu = 0.f, sx = 0.f;
        for (int i = 0; i < 8; i++) { const float xv = float(xr[i]); qg += wg[i] * xv; qu += wu[i] * xv; sx += xv; }
        ag[r] += sg_ * qg + zg * sx;
        au[r] += su * qu + zu * sx;
      }
    }
    for (int r = 0; r < cn; r++) {
      const float gv = simd_sum(ag[r]), uv = simd_sum(au[r]);
      if (lane == 0) {
        const float g1 = min(float(bfloat(gv)), a.eps), u1 = clamp(float(bfloat(uv)), -a.eps, a.eps);
        act[(size_t)picks[c0 + r] * N + n] = bfloat(float(bfloat(g1 / (1.f + exp(-g1)))) * u1);
      }
    }
  }
}
template [[host_name("g5m_gu_4_4")]] kernel void g5m_gu<4, 4>(device const bfloat*, device const int*, device const uint*, device const bfloat*, device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Args&, uint2, uint, uint);
template [[host_name("g5m_gu_8_8")]] kernel void g5m_gu<8, 8>(device const bfloat*, device const int*, device const uint*, device const bfloat*, device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Args&, uint2, uint, uint);
template [[host_name("g5m_gu_4_8")]] kernel void g5m_gu<4, 8>(device const bfloat*, device const int*, device const uint*, device const bfloat*, device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Args&, uint2, uint, uint);
template [[host_name("g5m_gu_8_4")]] kernel void g5m_gu<8, 4>(device const bfloat*, device const int*, device const uint*, device const bfloat*, device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Args&, uint2, uint, uint);
// Down for unique expert u: y[q][n] = sum_k W[e][n][k] * act[q][k] for each pick q. a.D = I (input K), a.n = hidden.
template <int DB>
kernel void g5m_dn(device const bfloat* act [[buffer(0)]], device const int* plan [[buffer(1)]],
                   device const uint* W [[buffer(2)]], device const bfloat* S [[buffer(3)]], device const bfloat* Z [[buffer(4)]],
                   device bfloat* y [[buffer(5)]], constant G5Args& a [[buffer(6)]],
                   uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, n = tg.x * 8 + sg, U = a.T * a.H, MR = a.T, K = a.D, N = a.n;
  if (u >= plan[0] || n >= N) return;
  const int e = plan[1 + u], cnt = plan[1 + U + u];
  device const int* picks = plan + 1 + 2 * U + u * MR;
  constexpr int PER = 32 / DB;
  const int words = K / PER, groups = K / 64;
  const size_t row = (size_t)e * N + n;
  device const uint* w = W + row * words;
  device const bfloat* sc = S + row * groups; device const bfloat* zz = Z + row * groups;
  for (int c0 = 0; c0 < cnt; c0 += 32) {
    const int cn = min(32, cnt - c0);
    float acc[32];
    for (int r = 0; r < 32; r++) acc[r] = 0.f;
    for (int k0 = lane * 8; k0 < K; k0 += 256) {
      const int gi = k0 / 64;
      float wv[8];
      if (DB == 4) { uint ww = w[k0 / 8]; for (int i = 0; i < 8; i++) wv[i] = float((ww >> (4 * i)) & 15); }
      else { uint w0 = w[k0 / 4], w1 = w[k0 / 4 + 1]; for (int i = 0; i < 4; i++) { wv[i] = float((w0 >> (8 * i)) & 255); wv[4 + i] = float((w1 >> (8 * i)) & 255); } }
      const float s = float(sc[gi]), z = float(zz[gi]);
      for (int r = 0; r < cn; r++) {
        device const bfloat* xr = act + (size_t)picks[c0 + r] * K + k0;
        float qx = 0.f, sx = 0.f;
        for (int i = 0; i < 8; i++) { const float xv = float(xr[i]); qx += wv[i] * xv; sx += xv; }
        acc[r] += s * qx + z * sx;
      }
    }
    for (int r = 0; r < cn; r++) {
      const float v = simd_sum(acc[r]);
      if (lane == 0) y[(size_t)picks[c0 + r] * N + n] = bfloat(v);
    }
  }
}
template [[host_name("g5m_dn_4")]] kernel void g5m_dn<4>(device const bfloat*, device const int*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Args&, uint2, uint, uint);
template [[host_name("g5m_dn_8")]] kernel void g5m_dn<8>(device const bfloat*, device const int*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Args&, uint2, uint, uint);
// out[t][d] = bf16(bf16(sum_k w[t][k] * y[t * K + k][d]) + shared[t][d]). a.T = R, a.H = K, a.D = hidden.
kernel void g5m_comb(device const bfloat* y [[buffer(0)]], device const float* w [[buffer(1)]],
                     device const bfloat* shared [[buffer(2)]], device bfloat* out [[buffer(3)]],
                     constant G5Args& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, t = gid.y;
  if (d >= a.D || t >= a.T) return;
  float v = 0.f;
  for (int k = 0; k < a.H; k++) v += w[(size_t)t * a.H + k] * float(y[((size_t)t * a.H + k) * a.D + d]);
  out[(size_t)t * a.D + d] = bfloat(float(bfloat(v)) + float(shared[(size_t)t * a.D + d]));
}

// ---- Decode-oriented parallel versions of the single-threadgroup kernels.
// mHC pre, part 1: grid (16 chunks, R), 256 threads: partial sum of squares and partial mixes over a 1/16 slice of the
// 4D flattened streams: part[r][c][0..23] = sum x * fn_j, part[r][c][24] = sum x^2.
kernel void g5_hcp_part(device const bfloat* x [[buffer(0)]], device const float* fn [[buffer(1)]],
                        device float* part [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int W = 4 * a.D, c = tg.x, r = tg.y, CH = W / 16;
  device const bfloat* xr = x + (size_t)r * W;
  threadgroup float red[8][25];
  float acc[25];
  for (int j = 0; j < 25; j++) acc[j] = 0.f;
  for (int i = c * CH + tid; i < (c + 1) * CH; i += 256) {
    const float v = float(xr[i]);
    acc[24] += v * v;
    for (int j = 0; j < 24; j++) acc[j] += v * fn[(size_t)j * W + i];
  }
  for (int j = 0; j < 25; j++) { float s = simd_sum(acc[j]); if (lane == 0) red[sg][j] = s; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 25) {
    float s = 0.f;
    for (int k = 0; k < 8; k++) s += red[k][tid];
    part[((size_t)r * 16 + c) * 25 + tid] = s;
  }
}
// mHC pre, part 2: one threadgroup (256) per row: mixes = rsqrt(mean(x^2) + eps) * sum of the partials, then
// pre / post / comb (Sinkhorn) and the collapse, exactly as g5_hc_pre.
kernel void g5_hcp_fin(device const bfloat* x [[buffer(0)]], device const float* part [[buffer(1)]],
                       device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                       device bfloat* collapsed [[buffer(4)]], device float* post [[buffer(5)]],
                       device float* comb [[buffer(6)]], constant G5Args& a [[buffer(7)]],
                       uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int W = 4 * a.D;
  threadgroup float tg_pre[4];
  if (tid == 0) {
    float m[25];
    for (int j = 0; j < 25; j++) { float s = 0.f; for (int c = 0; c < 16; c++) s += part[((size_t)t * 16 + c) * 25 + j]; m[j] = s; }
    const float rr = rsqrt(m[24] / W + a.eps);
    for (int j = 0; j < 24; j++) m[j] *= rr;
    const float eps = 1e-6f;
    for (int i = 0; i < 4; i++) {
      tg_pre[i] = 1.f / (1.f + exp(-(m[i] * scale[0] + base[i]))) + eps;
      post[(size_t)t * 4 + i] = 2.f / (1.f + exp(-(m[4 + i] * scale[1] + base[4 + i])));
    }
    float c[4][4];
    for (int i = 0; i < 4; i++) {
      float mx = -INFINITY;
      for (int j = 0; j < 4; j++) { c[i][j] = m[8 + i * 4 + j] * scale[2] + base[8 + i * 4 + j]; mx = max(mx, c[i][j]); }
      float s = 0.f;
      for (int j = 0; j < 4; j++) { c[i][j] = exp(c[i][j] - mx); s += c[i][j]; }
      for (int j = 0; j < 4; j++) c[i][j] = c[i][j] / s + eps;
    }
    for (int j = 0; j < 4; j++) { float s = 0.f; for (int i = 0; i < 4; i++) s += c[i][j]; for (int i = 0; i < 4; i++) c[i][j] /= s + eps; }
    for (int it = 1; it < a.n; it++) {
      for (int i = 0; i < 4; i++) { float s = 0.f; for (int j = 0; j < 4; j++) s += c[i][j]; for (int j = 0; j < 4; j++) c[i][j] /= s + eps; }
      for (int j = 0; j < 4; j++) { float s = 0.f; for (int i = 0; i < 4; i++) s += c[i][j]; for (int i = 0; i < 4; i++) c[i][j] /= s + eps; }
    }
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) comb[(size_t)t * 16 + i * 4 + j] = c[i][j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat* xr = x + (size_t)t * W;
  for (int d = tid; d < a.D; d += 256) {
    float v = 0.f;
    for (int i = 0; i < 4; i++) v += tg_pre[i] * float(xr[(size_t)i * a.D + d]);
    collapsed[(size_t)t * a.D + d] = bfloat(v);
  }
}
// Router logits: grid (E / 8, R), 256 threads: one simdgroup per expert, lanes over D. logits [R][E] f32.
kernel void g5_rlog(device const bfloat* x [[buffer(0)]], device const float* W [[buffer(1)]],
                    device float* logits [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
  const int e = tg.x * 8 + sg, r = tg.y;
  if (e >= a.n) return;
  device const bfloat* xr = x + (size_t)r * a.D;
  device const float* w = W + (size_t)e * a.D;
  float v = 0.f;
  for (int i = lane; i < a.D; i += 32) v += float(xr[i]) * w[i];
  v = simd_sum(v);
  if (lane == 0) logits[(size_t)r * a.n + e] = v;
}
// Router selection from the logits: one simdgroup per row (E <= 512): sigmoid, top-k of s + bias, s[sel] / sum * scale.
kernel void g5_rsel(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                    device int* idx [[buffer(2)]], device float* wt [[buffer(3)]], constant G5Args& a [[buffer(4)]],
                    uint r [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  float s[16], v[16];
  const int per = (a.n + 31) / 32;
  for (int i = 0; i < per; i++) {
    const int e = lane + 32 * i;
    s[i] = e < a.n ? 1.f / (1.f + exp(-logits[(size_t)r * a.n + e])) : 0.f;
    v[i] = e < a.n ? s[i] + bias[e] : -INFINITY;
  }
  float tot = 0.f;
  int sel[32];
  float ss[32];
  for (int k = 0; k < a.H; k++) {
    float bv = -INFINITY; int be = 0x7fffffff, bi = -1;
    for (int i = 0; i < per; i++) if (v[i] > bv) { bv = v[i]; be = lane + 32 * i; bi = i; }
    // simdgroup argmax (ties: the lowest expert index)
    for (int off = 16; off > 0; off /= 2) {
      const float ov = simd_shuffle_xor(bv, off);
      const int oe = simd_shuffle_xor(be, off);
      if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
    }
    if ((be & 31) == (int)lane) { const int i = be / 32; ss[k] = s[i]; v[i] = -INFINITY; }
    ss[k] = simd_shuffle(ss[k], be & 31);
    sel[k] = be;
    tot += ss[k];
  }
  if (lane == 0)
    for (int k = 0; k < a.H; k++) { idx[(size_t)r * a.H + k] = sel[k]; wt[(size_t)r * a.H + k] = ss[k] / tot * a.eps; }
}
// Per-head quantized GEMV (MultiLinear): out[h * osh + r * osr + n] = sum_k W[h][n][k] * x[h * xsh + r * xsr + k],
// W stacked affine [H][N][K] (group 64). grid (N / 8, H, R), 256 threads: one simdgroup per output, lanes over K.
struct G5Mh { int N, K, xsh, xsr, osh, osr; };
template <int BITS>
kernel void g5_mhqmv(device const bfloat* x [[buffer(0)]], device const uint* Wq [[buffer(1)]],
                     device const bfloat* S [[buffer(2)]], device const bfloat* Z [[buffer(3)]],
                     device bfloat* out [[buffer(4)]], constant G5Mh& p [[buffer(5)]],
                     uint3 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg.x * 8 + sg, h = tg.y, r = tg.z;
  if (n >= p.N) return;
  constexpr int PER = 32 / BITS;
  const int words = p.K / PER, groups = p.K / 64;
  const size_t row = (size_t)h * p.N + n;
  device const uint* w = Wq + row * words;
  device const bfloat* sc = S + row * groups;
  device const bfloat* zz = Z + row * groups;
  device const bfloat* xr = x + (size_t)h * p.xsh + (size_t)r * p.xsr;
  float acc = 0.f;
  for (int j = lane; j < words; j += 32) {
    const uint u = w[j];
    const int k0 = j * PER, gi = k0 / 64;
    float qx = 0.f, sx = 0.f;
    for (int i = 0; i < PER; i++) { const float xv = float(xr[k0 + i]); qx += float((u >> (BITS * i)) & ((1u << BITS) - 1)) * xv; sx += xv; }
    acc += float(sc[gi]) * qx + float(zz[gi]) * sx;
  }
  acc = simd_sum(acc);
  if (lane == 0) out[(size_t)h * p.osh + (size_t)r * p.osr + n] = bfloat(acc);
}
template [[host_name("g5_mhqmv4")]] kernel void g5_mhqmv<4>(device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Mh&, uint3, uint, uint);
template [[host_name("g5_mhqmv8")]] kernel void g5_mhqmv<8>(device const bfloat*, device const uint*, device const bfloat*, device const bfloat*, device bfloat*, constant G5Mh&, uint3, uint, uint);

// MQA-shaped MLA attention for the stepping engine: one threadgroup per (row, 8 heads), one simdgroup per head, each
// lane holding 16 of the 512 latent dimensions; one pass over the row's allowed keys (dense while pos < 2048, else the
// selected windows + the partial window, the same list for every head) with an online softmax, so each key row is
// read once per head with no score buffer. qlat / out [H][R][512]; grid (R, H / 8), 256 threads.
kernel void g5s_mla_mq(device const bfloat* qlat [[buffer(0)]], device const bfloat* cache [[buffer(1)]],
                       device bfloat* out [[buffer(2)]], device const uchar* sel [[buffer(3)]],
                       device const int* rs [[buffer(4)]], device const int* rp [[buffer(5)]],
                       device const G5Seq* sq [[buffer(6)]], constant G5Step& a [[buffer(7)]],
                       uint2 gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int r = gid.x, h = gid.y * 8 + sg, L = 512, pos = rp[r];
  threadgroup int keys[2304];
  threadgroup int ktot[16];
  // ascending key list (g5_keylist.h; was an atomic append, nondeterministic order)
  const int n = g5_key_list<256>(keys, 2304, sel + (size_t)r * a.capP, pos, pos < 2048, ktot, tid, lane, sg);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const bfloat* lat = cache + (size_t)sq[rs[r]].slot * a.cap * L + lane * 16;
  device const bfloat* qr = qlat + ((size_t)h * a.R + r) * L + lane * 16;
  float q[16], acc[16];
  for (int j = 0; j < 16; j++) { q[j] = float(qr[j]) * a.eps; acc[j] = 0.f; }
  float m = -INFINITY, l = 0.f;
  // Each head starts its pass at its own fixed point of the list (h / H of the way in) and wraps: the order per head
  // is fixed (deterministic), and the 64 heads of a decode row do not all read the same key row at the same moment
  // (with one ascending list for every head, decode B=1 ran 3.5% slower than with the old atomic lists' scattered
  // orders, 21 Nov).
  const int i0 = n > 0 ? int((long)h * n / a.H) : 0;
  for (int c_ = 0, i = i0; c_ < n; c_++, i = i + 1 == n ? 0 : i + 1) {
    device const bfloat* kr = lat + (size_t)keys[i] * L;
    float kv[16], part = 0.f;
    for (int j = 0; j < 16; j++) { kv[j] = float(kr[j]); part += q[j] * kv[j]; }
    const float s = simd_sum(part);
    const float mn = max(m, s), c = exp(m - mn), p = exp(s - mn);
    l = l * c + p;
    for (int j = 0; j < 16; j++) acc[j] = acc[j] * c + p * kv[j];
    m = mn;
  }
  device bfloat* o = out + ((size_t)h * a.R + r) * L + lane * 16;
  const float inv = 1.f / l;
  for (int j = 0; j < 16; j++) o[j] = bfloat(acc[j] * inv);
}

// Key sets for LatentMqaDecode (src/ops/lmqa_decode.h; G5_LMQA, refactor P19a): per row r the block-table row
// (rseq[r] = the row's slot: the per-slot latent cache [slot][cap][512] is a table of consecutive 32-row blocks) and
// the key set of g5s_mla_mq in the decoder's form: dense rows (pos < 2048) count -1 (keys 0..pos); otherwise the
// ascending allowed windows (g5_win_each: selected complete windows, then the partial one) as a grp-4 list with
// count = 4 * windows - (3 - pos % 4), the same keys in the same ascending order as g5_key_list. One threadgroup of
// 256 per row.
kernel void g5_lmqa_keys(device const uchar* sel [[buffer(0)]], device const int* rs [[buffer(1)]],
                         device const int* rp [[buffer(2)]], device const G5Seq* sq [[buffer(3)]],
                         constant G5Step& a [[buffer(4)]], device int* list [[buffer(5)]], device int* count [[buffer(6)]],
                         device int* rseq [[buffer(7)]], constant int& lstride [[buffer(8)]],
                         uint gid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int r = gid, pos = rp[r];
  threadgroup int tot[16];
  if (tid == 0) rseq[r] = sq[rs[r]].slot;
  if (pos < 2048) {  // uniform per threadgroup
    if (tid == 0) count[r] = -1;
    return;
  }
  device int* lr = list + (size_t)r * lstride;
  const int nw = g5_win_each<256>(sel + (size_t)r * a.capP, pos, false, tot, tid, lane, sg, [&](int i, int w) {
    if (i < lstride) lr[i] = w;
  });
  if (tid == 0) count[r] = min(nw, lstride) * 4 - (3 - pos % 4);
}

// Prefill MoE combine over expert-sorted outputs (moe_sort + MLX's gathered qmm): out[t][d] = bf16(sum_k w[t][k] *
// y[inv[t*K+k]][d]) + shared[t][d], the same rounding as g5m_comb / g5_moe_out. a.T rows, a.D, a.H = top_k.
kernel void g5_comb_sorted(device const bfloat* y [[buffer(0)]], device const float* w [[buffer(1)]],
                           device const int* inv [[buffer(2)]], device const bfloat* shared [[buffer(3)]],
                           device bfloat* out [[buffer(4)]], constant G5Args& a [[buffer(5)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, t = gid.y;
  if (d >= a.D || t >= a.T) return;
  float v = 0.f;
  for (int k = 0; k < a.H; k++) v += w[(size_t)t * a.H + k] * float(y[(size_t)inv[(size_t)t * a.H + k] * a.D + d]);
  out[(size_t)t * a.D + d] = bfloat(float(bfloat(v)) + float(shared[(size_t)t * a.D + d]));
}

// g5s_idx_top with a radix select: the scores are bf16 values (g5s_idx_score / g5s_idx_mma store float(bfloat(.))),
// so their order is that of a 16-bit key (sign-flipped bf16 bits). Two histogram passes (high byte, then the low
// byte within the boundary bin) find the 512th largest key T; then every score above T, then ties == T in window
// order (contiguous per-thread segments + a prefix over threads), the same selection as g5s_idx_top's 40-pass
// bisection. One threadgroup (256) per row.
static inline uint g5_key16(float v) {
  const uint b = as_type<uint>(v == 0.f ? 0.f : v) >> 16;  // -0 == +0, as the float comparisons
  return (b & 0x8000u) ? (~b & 0xffffu) : (b | 0x8000u);
}
kernel void g5s_idx_top2(device const float* sc [[buffer(0)]], device uchar* sel [[buffer(1)]],
                         device const int* rp [[buffer(2)]], constant G5Step& a [[buffer(3)]],
                         uint r [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup atomic_uint hist[256];
  threadgroup uint pre[256];
  threadgroup uint sh[2];
  const int nc = min((rp[r] + 1) / 4, a.capP);
  device const float* s = sc + (size_t)r * a.capP;
  device uchar* o = sel + (size_t)r * a.capP;
  for (int p = tid; p < a.capP; p += 256) o[p] = p < nc && nc <= 512 ? 1 : 0;
  if (nc <= 512) return;
  // pass 1: high byte
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = tid; p < nc; p += 256) atomic_fetch_add_explicit(&hist[g5_key16(s[p]) >> 8], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint above = 0, b = 255;
    for (;; b--) { const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed); if (above + c >= 512 || b == 0) break; above += c; }
    sh[0] = b; sh[1] = above;  // bin holding the 512th key; keys in higher bins
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint b1 = sh[0], above1 = sh[1];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // pass 2: low byte inside bin b1
  atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = tid; p < nc; p += 256) {
    const uint k = g5_key16(s[p]);
    if ((k >> 8) == b1) atomic_fetch_add_explicit(&hist[k & 255u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint above = above1, b = 255;
    for (;; b--) { const uint c = atomic_load_explicit(&hist[b], memory_order_relaxed); if (above + c >= 512 || b == 0) break; above += c; }
    sh[0] = (b1 << 8) | b; sh[1] = above;  // T; keys > T
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint T = sh[0], need = 512 - sh[1];
  // above T: all; ties == T: the first `need` in window order
  const int seg = (nc + 255) / 256, p0 = tid * seg, p1 = min(nc, p0 + seg);
  uint ties = 0;
  for (int p = p0; p < p1; p++) {
    const uint k = g5_key16(s[p]);
    if (k > T) o[p] = 1;
    else if (k == T) ties++;
  }
  pre[tid] = ties;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint before = 0;
  for (uint i = 0; i < tid; i++) before += pre[i];
  if (before < need)
    for (int p = p0; p < p1 && before < need; p++)
      if (g5_key16(s[p]) == T) { o[p] = 1; before++; }
}

// Multi-threadgroup top-512 select emitting LatentMqaDecode's key list directly (refactor P19i, G5_TOPK_ML): the same
// windows as g5s_idx_top2 (the 512 largest 16-bit keys; ties == T in window order) and the same list as g5_lmqa_keys
// (ascending selected windows, then the partial one), in three launches over chunks of 1,024 windows (no mask, no
// rescan, no cross-threadgroup handoff inside a launch): g5_tk_hi histograms the high byte of each chunk, g5_tk_lo
// sums them to the boundary bin b1 and histograms the low byte of that chunk's keys in b1, g5_tk_emit sums both to the
// threshold T and to this chunk's list offset (keys > T and the ties before it, from the histograms of the earlier
// chunks) and writes its windows in order. Counts are integers, so every sum is exact and order-free. Rows with pos <
// 2048 are dense (count -1); rows with <= 512 complete windows take them all. hist [R][nch][256] uint (nch = the
// buffer's chunk stride). grid (live chunks, R), 256 threads, each owning 4 consecutive windows of its chunk.
constant constexpr int kTkCh = 1024;
struct G5Tk { int nch, lstride; };
static inline void g5_tk_bin(threadgroup uint* cnt, threadgroup uint* sh, uint start_above, uint tid) {
  // the bin holding the 512th key from the top, and the keys in higher bins (+ start_above)
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint above = start_above, b = 255;
    for (;; b--) { const uint c = cnt[b]; if (above + c >= 512 || b == 0) break; above += c; }
    sh[0] = b; sh[1] = above;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}
kernel void g5_tk_hi(device const float* sc [[buffer(0)]], device uint* h1 [[buffer(1)]],
                     device const int* rp [[buffer(2)]], constant G5Step& a [[buffer(3)]], constant G5Tk& t [[buffer(4)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int r = tg.y, c = tg.x, pos = rp[r], nc = min((pos + 1) / 4, a.capP);
  if (pos < 2048 || nc <= 512 || c * kTkCh >= nc) return;
  threadgroup atomic_uint h[256];
  atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  device const float* s = sc + (size_t)r * a.capP;
  for (int i = 0; i < 4; i++) {
    const int p = c * kTkCh + i * 256 + tid;
    if (p < nc) atomic_fetch_add_explicit(&h[g5_key16(s[p]) >> 8], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  h1[((size_t)r * t.nch + c) * 256 + tid] = atomic_load_explicit(&h[tid], memory_order_relaxed);
}
kernel void g5_tk_lo(device const float* sc [[buffer(0)]], device const uint* h1 [[buffer(1)]], device uint* h2 [[buffer(2)]],
                     device const int* rp [[buffer(3)]], constant G5Step& a [[buffer(4)]], constant G5Tk& t [[buffer(5)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int r = tg.y, c = tg.x, pos = rp[r], nc = min((pos + 1) / 4, a.capP);
  if (pos < 2048 || nc <= 512 || c * kTkCh >= nc) return;
  const int nch = (nc + kTkCh - 1) / kTkCh;
  threadgroup uint cnt[256], sh[2];
  threadgroup atomic_uint h[256];
  uint v = 0;
  for (int i = 0; i < nch; i++) v += h1[((size_t)r * t.nch + i) * 256 + tid];
  cnt[tid] = v;
  atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
  g5_tk_bin(cnt, sh, 0, tid);
  const uint b1 = sh[0];
  device const float* s = sc + (size_t)r * a.capP;
  for (int i = 0; i < 4; i++) {
    const int p = c * kTkCh + i * 256 + tid;
    if (p < nc) {
      const uint k = g5_key16(s[p]);
      if ((k >> 8) == b1) atomic_fetch_add_explicit(&h[k & 255u], 1u, memory_order_relaxed);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  h2[((size_t)r * t.nch + c) * 256 + tid] = atomic_load_explicit(&h[tid], memory_order_relaxed);
}
kernel void g5_tk_emit(device const float* sc [[buffer(0)]], device const uint* h1 [[buffer(1)]],
                       device const uint* h2 [[buffer(2)]], device const int* rs [[buffer(3)]],
                       device const int* rp [[buffer(4)]], device const G5Seq* sq [[buffer(5)]],
                       constant G5Step& a [[buffer(6)]], constant G5Tk& t [[buffer(7)]], device int* list [[buffer(8)]],
                       device int* count [[buffer(9)]], device int* rseq [[buffer(10)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int r = tg.y, c = tg.x, pos = rp[r];
  if (c == 0 && tid == 0) rseq[r] = sq[rs[r]].slot;
  if (pos < 2048) {
    if (c == 0 && tid == 0) count[r] = -1;
    return;
  }
  const int nc = min((pos + 1) / 4, a.capP), lastw = pos / 4, part = (pos + 1) / 4 <= lastw ? 1 : 0;
  device int* lr = list + (size_t)r * t.lstride;
  const int nsel = min(nc, 512);
  if (c == 0 && tid == 0) {
    if (part && nsel < t.lstride) lr[nsel] = lastw;
    count[r] = min(nsel + part, t.lstride) * 4 - (3 - pos % 4);
  }
  if (c * kTkCh >= nc) return;
  const int w0 = c * kTkCh + 4 * (int)tid;
  if (nc <= 512) {  // every complete window
    for (int i = 0; i < 4; i++) if (w0 + i < nc) lr[w0 + i] = w0 + i;
    return;
  }
  const int nch = (nc + kTkCh - 1) / kTkCh;
  threadgroup uint cnt[256], sh[2];
  threadgroup uint red[3][8];
  uint v = 0;
  for (int i = 0; i < nch; i++) v += h1[((size_t)r * t.nch + i) * 256 + tid];
  cnt[tid] = v;
  g5_tk_bin(cnt, sh, 0, tid);
  const uint b1 = sh[0], above1 = sh[1];
  v = 0;
  for (int i = 0; i < nch; i++) v += h2[((size_t)r * t.nch + i) * 256 + tid];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  cnt[tid] = v;
  g5_tk_bin(cnt, sh, above1, tid);
  const uint lo = sh[0], T = (b1 << 8) | lo, need = 512 - sh[1];
  // this chunk's offset: keys > T and ties == T in the chunks before it
  uint gt = 0, ti = 0;
  for (int i = 0; i < c; i++) {
    const size_t o = ((size_t)r * t.nch + i) * 256 + tid;
    gt += (tid > b1 ? h1[o] : 0u) + (tid > lo ? h2[o] : 0u);
    ti += tid == lo ? h2[o] : 0u;
  }
  // this thread's windows and the counts before it inside the chunk
  device const float* s = sc + (size_t)r * a.capP;
  uint kk[4], mgt = 0, mti = 0;
  for (int i = 0; i < 4; i++) {
    kk[i] = w0 + i < nc ? g5_key16(s[w0 + i]) : 0u;
    const bool ok = w0 + i < nc;
    mgt += ok && kk[i] > T;
    mti += ok && kk[i] == T;
  }
  const uint xg = simd_prefix_exclusive_sum(mgt), xt = simd_prefix_exclusive_sum(mti);
  const uint sgt = simd_sum(gt), sti = simd_sum(ti), smg = simd_sum(mgt), smt = simd_sum(mti);
  if (lane == 0) { red[0][sg] = sgt + 0u; red[1][sg] = smg; red[2][sg] = smt; }
  threadgroup uint red_ti[8];
  if (lane == 0) red_ti[sg] = sti;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint gt_before = 0, ti_before = 0, bg = xg, bt = xt;
  for (int i = 0; i < 8; i++) {
    gt_before += red[0][i];
    ti_before += red_ti[i];
    if (i < (int)sg) { bg += red[1][i]; bt += red[2][i]; }
  }
  // ties allowed in this chunk: need - ties before (as many as fit)
  const uint tie_left = need > ti_before ? need - ti_before : 0u;
  uint idx = gt_before + min(ti_before, need) + bg + min(bt, tie_left);
  uint tseen = bt;
  for (int i = 0; i < 4; i++) {
    if (w0 + i >= nc) break;
    bool take = kk[i] > T;
    if (kk[i] == T) { take = tseen < tie_left; tseen++; }
    if (take) { if ((int)idx < t.lstride) lr[idx] = w0 + i; idx++; }
  }
}

// One-launch top-512 select (G5_TOPK_ONE, opt-in; the single-user gap on a Mac Studio M5 Ultra 512 GB, 23 Nov): the same threshold T, the
// same windows and the same LatentMqaDecode key list as g5_tk_hi / g5_tk_lo / g5_tk_emit, in ONE threadgroup per row
// (1,024 threads): both radix passes histogram in threadgroup memory, then each thread emits a contiguous run of windows
// at its exclusive prefix of (keys > T) + min(ties == T before it, need). Every count is an integer: identical list.
// grid (1, R), 1024 threads.
kernel void g5_tk_one(device const float* sc [[buffer(0)]], device const int* rs [[buffer(1)]],
                      device const int* rp [[buffer(2)]], device const G5Seq* sq [[buffer(3)]],
                      constant G5Step& a [[buffer(4)]], constant G5Tk& t [[buffer(5)]], device int* list [[buffer(6)]],
                      device int* count [[buffer(7)]], device int* rseq [[buffer(8)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const int r = tg.y, pos = rp[r];
  if (tid == 0) rseq[r] = sq[rs[r]].slot;
  if (pos < 2048) {
    if (tid == 0) count[r] = -1;
    return;
  }
  const int nc = min((pos + 1) / 4, a.capP), lastw = pos / 4, part = (pos + 1) / 4 <= lastw ? 1 : 0;
  device int* lr = list + (size_t)r * t.lstride;
  const int nsel = min(nc, 512);
  if (tid == 0) {
    if (part && nsel < t.lstride) lr[nsel] = lastw;
    count[r] = min(nsel + part, t.lstride) * 4 - (3 - pos % 4);
  }
  if (nc <= 512) {  // every complete window
    for (int w = tid; w < nc; w += 1024) lr[w] = w;
    return;
  }
  threadgroup atomic_uint h[256];
  threadgroup uint cnt[256], sh[2];
  threadgroup uint sgt[32], sti[32];
  device const float* s = sc + (size_t)r * a.capP;
  if (tid < 256) atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = tid; p < nc; p += 1024) atomic_fetch_add_explicit(&h[g5_key16(s[p]) >> 8], 1u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256) cnt[tid] = atomic_load_explicit(&h[tid], memory_order_relaxed);
  g5_tk_bin(cnt, sh, 0, tid);
  const uint b1 = sh[0], above1 = sh[1];
  if (tid < 256) atomic_store_explicit(&h[tid], 0u, memory_order_relaxed);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int p = tid; p < nc; p += 1024) {
    const uint k = g5_key16(s[p]);
    if ((k >> 8) == b1) atomic_fetch_add_explicit(&h[k & 255u], 1u, memory_order_relaxed);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid < 256) cnt[tid] = atomic_load_explicit(&h[tid], memory_order_relaxed);
  g5_tk_bin(cnt, sh, above1, tid);
  const uint T = (b1 << 8) | sh[0], need = 512 - sh[1];
  // this thread's run [p0, p1) and the keys > T / ties == T before it
  const int seg = (nc + 1023) / 1024, p0 = min(nc, (int)tid * seg), p1 = min(nc, p0 + seg);
  uint mgt = 0, mti = 0;
  for (int p = p0; p < p1; p++) {
    const uint k = g5_key16(s[p]);
    mgt += k > T;
    mti += k == T;
  }
  const uint xg = simd_prefix_exclusive_sum(mgt), xt = simd_prefix_exclusive_sum(mti);
  const uint tg_ = simd_sum(mgt), tt_ = simd_sum(mti);
  if (lane == 0) { sgt[sg] = tg_; sti[sg] = tt_; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  uint gb = xg, tb = xt;
  for (uint i = 0; i < sg; i++) { gb += sgt[i]; tb += sti[i]; }
  uint idx = gb + min(tb, need), tseen = tb;
  for (int p = p0; p < p1; p++) {
    const uint k = g5_key16(s[p]);
    bool take = k > T;
    if (k == T) { take = tseen < need; tseen++; }
    if (take) { if ((int)idx < t.lstride) lr[idx] = p; idx++; }
  }
}

// Router logits for prefill-sized steps: one threadgroup per 16 rows, one thread per expert (E <= 512 threads), the
// rows' activations staged 256 at a time in threadgroup memory (fp32), each expert's fp32 weights read once per tile
// as float4: logits[r][e] = sum_i x[r][i] * W[e][i] in fp32 (g5_router read every weight row once per token row:
// 15% of a 16k prefill step). Selection: g5_rsel. grid (ceil(R / 16)), threads = E rounded up to 32.
kernel void g5_rlog_t(device const bfloat* x [[buffer(0)]], device const float* W [[buffer(1)]],
                      device float* logits [[buffer(2)]], constant G5Args& a [[buffer(3)]],
                      uint tg [[threadgroup_position_in_grid]], uint e [[thread_index_in_threadgroup]],
                      uint nt [[threads_per_threadgroup]]) {
  constexpr int RT = 16, KC = 256;
  threadgroup float xs[RT][KC];
  const int r0 = tg * RT, nr = min(RT, a.T - r0);
  float acc[RT];
  for (int r = 0; r < RT; r++) acc[r] = 0.f;
  device const float4* w = (device const float4*)(W + (size_t)min((int)e, a.n - 1) * a.D);
  for (int k0 = 0; k0 < a.D; k0 += KC) {
    for (int i = e; i < RT * KC; i += nt) {
      const int r = i / KC, k = i % KC;
      xs[r][k] = r < nr ? float(x[(size_t)(r0 + r) * a.D + k0 + k]) : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int k = 0; k < KC; k += 4) {
      const float4 wv = w[(k0 + k) / 4];
      for (int r = 0; r < RT; r++) acc[r] += xs[r][k] * wv.x + xs[r][k + 1] * wv.y + xs[r][k + 2] * wv.z + xs[r][k + 3] * wv.w;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if ((int)e < a.n)
    for (int r = 0; r < nr; r++) logits[(size_t)(r0 + r) * a.n + e] = acc[r];
}

// g5s_kda with DV value rows per simdgroup: the token's gate, key and query (4 dk each per lane) are loaded once for
// DV state rows instead of once per row (g5s_kda re-read them 128 times per head per token: 14% of a 16k prefill
// step, L2-bound). Per row the arithmetic and its order are g5s_kda's. grid threads (32, Dl / DV, H * NS), threadgroups
// (32, 4, 1).
template <int DV>
kernel void g5s_kda_v(device const bfloat* qkv [[buffer(0)]], device const float* g [[buffer(1)]],
                      device const float* beta [[buffer(2)]], device bfloat* y [[buffer(3)]],
                      device float* st [[buffer(4)]], device const G5Seq* sq [[buffer(5)]],
                      constant G5Step& a [[buffer(6)]],
                      uint3 tpg [[thread_position_in_grid]], uint3 tptg [[thread_position_in_threadgroup]]) {
  const int Dk = 128, s = tpg.z / a.H, hv = tpg.z % a.H, dv0 = tpg.y * DV, dk = tptg.x;
  const G5Seq q = sq[s];
  const size_t plane = (size_t)a.R * a.C;
  device float* S = st + (((size_t)q.slot * a.H + hv) * Dk + dv0) * Dk + 4 * dk;
  float x[DV][4];
  for (int v = 0; v < DV; v++) for (int i = 0; i < 4; i++) x[v][i] = S[v * Dk + i];
  for (int r = q.r0; r < q.r0 + q.n; r++) {
    const size_t ro = (size_t)r * a.C + hv * Dk;
    float gv[4], kv4[4], qv[4];
    for (int i = 0; i < 4; i++) {
      gv[i] = g[ro + 4 * dk + i];
      kv4[i] = float(qkv[plane + ro + 4 * dk + i]);
      qv[i] = float(qkv[ro + 4 * dk + i]);
    }
    const float b = beta[(size_t)r * a.H + hv];
    for (int v = 0; v < DV; v++) {
      float kv = 0.f;
      for (int i = 0; i < 4; i++) { x[v][i] *= gv[i]; kv += x[v][i] * kv4[i]; }
      kv = simd_sum(kv);
      const float delta = (float(qkv[2 * plane + ro + dv0 + v]) - kv) * b;
      float o = 0.f;
      for (int i = 0; i < 4; i++) { x[v][i] += kv4[i] * delta; o += x[v][i] * qv[i]; }
      o = simd_sum(o);
      if (dk == 0) y[ro + dv0 + v] = bfloat(o);
    }
  }
  for (int v = 0; v < DV; v++) for (int i = 0; i < 4; i++) S[v * Dk + i] = x[v][i];
}
template [[host_name("g5s_kda_v4")]] kernel void g5s_kda_v<4>(device const bfloat*, device const float*, device const float*,
    device bfloat*, device float*, device const G5Seq*, constant G5Step&, uint3, uint3);
template [[host_name("g5s_kda_v8")]] kernel void g5s_kda_v<8>(device const bfloat*, device const float*, device const float*,
    device bfloat*, device float*, device const G5Seq*, constant G5Step&, uint3, uint3);
