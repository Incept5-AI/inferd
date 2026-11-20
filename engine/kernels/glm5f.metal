// GLM-5.3-Flash (glm5_next): first-light kernels (correctness first, one sequence; src/glm5f.h).
// Reference: oMLX 0.8.0's vendored mlx-vlm glm5_next (language.py) and mlx-vlm's deepseek_v4 hyper_connection.py.
// Every kernel computes in fp32 and stores bf16 where the reference stores bf16.
#include <metal_stdlib>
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
  threadgroup atomic_int nk;
  if (tid == 0) atomic_store_explicit(&nk, 0, memory_order_relaxed);
  device const bfloat* qr = qlat + ((size_t)h * a.T + t) * L;
  for (int i = tid; i < L; i += 256) q[i] = float(qr[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tail0 = (t + 1) / 4 * 4;
  for (int s = tid; s <= t; s += 256) {
    bool ok = a.n == 0 || s >= tail0 || sel[(size_t)t * a.n + s / 4];
    if (ok) { int i = atomic_fetch_add_explicit(&nk, 1, memory_order_relaxed); if (i < 2304) keys[i] = s; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = min(atomic_load_explicit(&nk, memory_order_relaxed), 2304);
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
  threadgroup atomic_int nk;
  if (tid == 0) atomic_store_explicit(&nk, 0, memory_order_relaxed);
  device const bfloat* lat = cache + (size_t)sq[rs[r]].slot * a.cap * L;
  device const bfloat* qr = qlat + ((size_t)h * a.R + r) * L;
  for (int i = tid; i < L; i += 256) qv[i] = float(qr[i]);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int tail0 = (pos + 1) / 4 * 4;
  const bool dense = pos < 2048;
  for (int s = tid; s <= pos; s += 256) {
    bool ok = dense || s >= tail0 || sel[(size_t)r * a.capP + s / 4];
    if (ok) { int i = atomic_fetch_add_explicit(&nk, 1, memory_order_relaxed); if (i < 2304) keys[i] = s; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int n = min(atomic_load_explicit(&nk, memory_order_relaxed), 2304);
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
