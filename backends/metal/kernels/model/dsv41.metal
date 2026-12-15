// DeepSeek-V4.1 kernels (src/dsv41.h). Hyper-connections: 4 residual streams [T, 4, H] bf16 per token.
#include <metal_stdlib>
using namespace metal;

// Mixes of one sublayer's hyper-connection, per token (one threadgroup of 256 per row t):
//   flat = streams[t] (4H values, fp32), r = rsqrt(mean(flat^2) + eps), m[j] = r * <flat, fn[j]> * scale[sid j] + base[j]
//   pre[s] = sigmoid(m[s]) + hc_eps (s < 4); post[s] = 2 sigmoid(m[4 + s]);
//   comb[i][j] = softmax_j(m[8 + 4i + j]) + hc_eps, then Sinkhorn: columns (sum over i), then (rows, columns) x (iters-1),
//   each x / (sum + hc_eps).
// out [T, 24] fp32: pre[4], post[4], comb[4][4] (row i = source stream, column j = destination stream).
struct HcMixArgs { int H, iters; float eps, hc_eps; };
kernel void ds_hc_mix(device const bfloat* streams [[buffer(0)]], device const float* fn [[buffer(1)]],
                      device const float* base [[buffer(2)]], device const float* scale [[buffer(3)]],
                      device float* out [[buffer(4)]], constant HcMixArgs& p [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int K = 4 * p.H;
  device const bfloat* x = streams + (size_t)t * K;
  float acc[24];
  for (int j = 0; j < 24; j++) acc[j] = 0.f;
  float ss = 0.f;
  for (int k = tid; k < K; k += 256) {
    const float v = float(x[k]);
    ss += v * v;
    for (int j = 0; j < 24; j++) acc[j] += v * fn[(size_t)j * K + k];
  }
  threadgroup float part[8][25];
  ss = simd_sum(ss);
  for (int j = 0; j < 24; j++) acc[j] = simd_sum(acc[j]);
  if (lane == 0) {
    part[sg][24] = ss;
    for (int j = 0; j < 24; j++) part[sg][j] = acc[j];
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  float tot[25];
  for (int j = 0; j < 25; j++) {
    float s = 0.f;
    for (int w = 0; w < 8; w++) s += part[w][j];
    tot[j] = s;
  }
  const float r = rsqrt(tot[24] / K + p.eps);
  float m[24];
  for (int j = 0; j < 24; j++) m[j] = tot[j] * r * scale[j < 4 ? 0 : j < 8 ? 1 : 2] + base[j];
  device float* o = out + (size_t)t * 24;
  for (int s = 0; s < 4; s++) {
    o[s] = 1.f / (1.f + exp(-m[s])) + p.hc_eps;
    o[4 + s] = 2.f / (1.f + exp(-m[4 + s]));
  }
  float c[4][4];
  for (int i = 0; i < 4; i++) {
    float mx = m[8 + 4 * i];
    for (int j = 1; j < 4; j++) mx = max(mx, m[8 + 4 * i + j]);
    float z = 0.f;
    for (int j = 0; j < 4; j++) { c[i][j] = exp(m[8 + 4 * i + j] - mx); z += c[i][j]; }
    for (int j = 0; j < 4; j++) c[i][j] = c[i][j] / z + p.hc_eps;
  }
  for (int j = 0; j < 4; j++) {  // columns first
    const float s = c[0][j] + c[1][j] + c[2][j] + c[3][j] + p.hc_eps;
    for (int i = 0; i < 4; i++) c[i][j] /= s;
  }
  for (int it = 1; it < p.iters; it++) {
    for (int i = 0; i < 4; i++) {
      const float s = c[i][0] + c[i][1] + c[i][2] + c[i][3] + p.hc_eps;
      for (int j = 0; j < 4; j++) c[i][j] /= s;
    }
    for (int j = 0; j < 4; j++) {
      const float s = c[0][j] + c[1][j] + c[2][j] + c[3][j] + p.hc_eps;
      for (int i = 0; i < 4; i++) c[i][j] /= s;
    }
  }
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) o[8 + 4 * i + j] = c[i][j];
}

// ds_hc_mix split in two (06:40): ds_hc_part spreads the 24 dot products of length 4H over K/512 threadgroups per
// row (partials [T, S, 25], the 25th = sum of squares); ds_hc_fin sums them and runs ds_hc_mix's tail, one thread per
// row. ds_hc_mix read the 2 MB fp32 projection with one threadgroup per row (~4 ms of a 50 ms decode step).
struct HcPartArgs { int H, S; };
kernel void ds_hc_part(device const bfloat* streams [[buffer(0)]], device const float* fn [[buffer(1)]],
                       device float* part [[buffer(2)]], constant HcPartArgs& p [[buffer(3)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int K = 4 * p.H, s = tg.x, t = tg.y;
  device const bfloat* x = streams + (size_t)t * K;
  float acc[24], ss = 0.f;
  for (int j = 0; j < 24; j++) acc[j] = 0.f;
  for (int k = s * 512 + tid; k < min(K, (s + 1) * 512); k += 256) {
    const float v = float(x[k]);
    ss += v * v;
    for (int j = 0; j < 24; j++) acc[j] += v * fn[(size_t)j * K + k];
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
struct HcFinArgs { int H, iters; float eps, hc_eps; int S, T; };
kernel void ds_hc_fin(device const float* part [[buffer(0)]], device const float* base [[buffer(1)]],
                      device const float* scale [[buffer(2)]], device float* out [[buffer(3)]], constant HcFinArgs& p [[buffer(4)]],
                      uint t [[thread_position_in_grid]]) {
  if ((int)t >= p.T) return;
  const int K = 4 * p.H;
  float tot[25];
  for (int j = 0; j < 25; j++) {
    float v = 0.f;
    for (int s = 0; s < p.S; s++) v += part[((size_t)t * p.S + s) * 25 + j];
    tot[j] = v;
  }
  const float r = rsqrt(tot[24] / K + p.eps);
  float m[24];
  for (int j = 0; j < 24; j++) m[j] = tot[j] * r * scale[j < 4 ? 0 : j < 8 ? 1 : 2] + base[j];
  device float* o = out + (size_t)t * 24;
  for (int s = 0; s < 4; s++) {
    o[s] = 1.f / (1.f + exp(-m[s])) + p.hc_eps;
    o[4 + s] = 2.f / (1.f + exp(-m[4 + s]));
  }
  float c[4][4];
  for (int i = 0; i < 4; i++) {
    float mx = m[8 + 4 * i];
    for (int j = 1; j < 4; j++) mx = max(mx, m[8 + 4 * i + j]);
    float z = 0.f;
    for (int j = 0; j < 4; j++) { c[i][j] = exp(m[8 + 4 * i + j] - mx); z += c[i][j]; }
    for (int j = 0; j < 4; j++) c[i][j] = c[i][j] / z + p.hc_eps;
  }
  for (int j = 0; j < 4; j++) {
    const float s = c[0][j] + c[1][j] + c[2][j] + c[3][j] + p.hc_eps;
    for (int i = 0; i < 4; i++) c[i][j] /= s;
  }
  for (int it = 1; it < p.iters; it++) {
    for (int i = 0; i < 4; i++) {
      const float s = c[i][0] + c[i][1] + c[i][2] + c[i][3] + p.hc_eps;
      for (int j = 0; j < 4; j++) c[i][j] /= s;
    }
    for (int j = 0; j < 4; j++) {
      const float s = c[0][j] + c[1][j] + c[2][j] + c[3][j] + p.hc_eps;
      for (int i = 0; i < 4; i++) c[i][j] /= s;
    }
  }
  for (int i = 0; i < 4; i++)
    for (int j = 0; j < 4; j++) o[8 + 4 * i + j] = c[i][j];
}

// x[t, h] = sum_s pre[t, s] * streams[t, s, h] (fp32 sum, bf16 out). pre = mixes + mix_off (stride 24), or stream 0
// alone when first (layer 0's attention input). grid (H, T).
struct HcCollapseArgs { int H, first; };
kernel void ds_hc_collapse(device const bfloat* streams [[buffer(0)]], device const float* mixes [[buffer(1)]],
                           device bfloat* x [[buffer(2)]], constant HcCollapseArgs& p [[buffer(3)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y;
  if (h >= p.H) return;
  device const bfloat* s = streams + (size_t)t * 4 * p.H + h;
  if (p.first) { x[(size_t)t * p.H + h] = s[0]; return; }
  device const float* pre = mixes + (size_t)t * 24;
  const float v = pre[0] * float(s[0]) + pre[1] * float(s[p.H]) + pre[2] * float(s[2 * p.H]) + pre[3] * float(s[3 * p.H]);
  x[(size_t)t * p.H + h] = bfloat(v);
}

// streams'[t, j, h] = post[t, j] * f[t, h] + sum_i comb[t, i, j] * streams[t, i, h], in place (each thread owns one
// (t, h) for all four j). grid (H, T).
struct HcExpandArgs { int H; };
kernel void ds_hc_expand(device bfloat* streams [[buffer(0)]], device const float* mixes [[buffer(1)]],
                         device const bfloat* f [[buffer(2)]], constant HcExpandArgs& p [[buffer(3)]],
                         uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y;
  if (h >= p.H) return;
  device bfloat* s = streams + (size_t)t * 4 * p.H + h;
  device const float* m = mixes + (size_t)t * 24;
  const float fv = float(f[(size_t)t * p.H + h]);
  float in[4];
  for (int i = 0; i < 4; i++) in[i] = float(s[i * p.H]);
  for (int j = 0; j < 4; j++) {
    float v = m[4 + j] * fv;
    for (int i = 0; i < 4; i++) v += m[8 + 4 * i + j] * in[i];
    s[j * p.H] = bfloat(v);
  }
}

// ---- first-light kernels: simple and exact rather than fast (the layer loop is checked against the reference first)

// y = x * rsqrt(mean(x^2) + eps) * w (the weight multiplies directly), rows of width D. One threadgroup (256) per row.
struct DsNormArgs { int D; float eps; int in_stride, out_stride; };
kernel void ds_rmsnorm(device const bfloat* x [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* y [[buffer(2)]],
                       constant DsNormArgs& p [[buffer(3)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
  device const bfloat* xr = x + (size_t)t * p.in_stride;
  float ss = 0.f;
  for (int d = tid; d < p.D; d += 256) { const float v = float(xr[d]); ss += v * v; }
  threadgroup float part[8];
  ss = simd_sum(ss);
  if (lane == 0) part[sg] = ss;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float tot = 0.f;
  for (int i = 0; i < 8; i++) tot += part[i];
  const float r = rsqrt(tot / p.D + p.eps);
  for (int d = tid; d < p.D; d += 256) y[(size_t)t * p.out_stride + d] = bfloat(float(xr[d]) * r * float(w[d]));
}

// Interleaved RoPE on the last 64 of each D-wide head row: pairs (2i, 2i+1) of the tail rotate by
// angle = (pos0 + row) * scale / freqs[i] (negated for inverse). x [rows, heads, D] bf16 in place (fp32 math).
struct DsRopeArgs { int heads, D, pos0; float scale; int inverse; };
kernel void ds_rope(device bfloat* x [[buffer(0)]], device const float* freqs [[buffer(1)]], constant DsRopeArgs& p [[buffer(2)]],
                    uint3 gid [[thread_position_in_grid]]) {
  const int i = gid.x, h = gid.y, r = gid.z;
  if (i >= 32 || h >= p.heads) return;
  device bfloat* t = x + ((size_t)r * p.heads + h) * p.D + (p.D - 64) + 2 * i;
  const float ang = float(p.pos0 + r) * p.scale / freqs[i] * (p.inverse ? -1.f : 1.f);
  const float c = cos(ang), s = sin(ang), a = float(t[0]), b = float(t[1]);
  t[0] = bfloat(a * c - b * s);
  t[1] = bfloat(a * s + b * c);
}

// E4M3 rounding (nearest, ties to even; |v| <= 448 here): normal steps 2^(e-3), subnormals 2^-9.
static inline float ds_e4m3(float v) {
  const float a = fabs(v);
  if (a == 0.f) return 0.f;
  int ex;
  frexp(a, ex);  // a = m * 2^ex, m in [0.5, 1)
  const float step = a < 0x1p-6f ? 0x1p-9f : ldexp(1.f, ex - 1 - 3);
  const float q = min(rint(a / step) * step, 448.f);
  return copysign(q, v);
}
// The reference's _round_fp4 (E2M1 grid 0, .5, 1, 1.5, 2, 3, 4, 6 with its own tie rules).
static inline float ds_fp4(float v) {
  const float m = fabs(v);
  int i = (m > 0.25f) + (m > 1.25f) + (m > 2.5f) + (m > 5.f) + (m >= 0.75f) + (m >= 1.75f) + (m >= 3.5f);
  const float lut[8] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
  return v < 0.f ? -lut[i] : v > 0.f ? lut[i] : 0.f;
}
// Fake quantization of rows in place, block by block (one thread per block of B values):
//   mode 0, FP8 (B 32): scale 2^ceil(log2(max(amax, 1e-4) / 448)), e4m3 round of clip(x / scale, +-448);
//   mode 1, FP4 with a power-of-two scale (B 32): scale 2^ceil(log2(max(amax, 6 * 2^-126) / 6));
//   mode 2, FP4 with an e4m3 scale (B 16): scale e4m3(max(amax, 6 * 2^-9) / 6).
struct DsFqArgs { int n_blocks, B, mode; };
kernel void ds_fakequant(device bfloat* x [[buffer(0)]], constant DsFqArgs& p [[buffer(1)]], uint gid [[thread_position_in_grid]]) {
  if ((int)gid >= p.n_blocks) return;
  device bfloat* b = x + (size_t)gid * p.B;
  float amax = 0.f;
  for (int i = 0; i < p.B; i++) amax = max(amax, fabs(float(b[i])));
  if (p.mode == 0) {
    const float sc = exp2(ceil(log2(max(amax, 1e-4f) / 448.f)));
    for (int i = 0; i < p.B; i++) b[i] = bfloat(ds_e4m3(clamp(float(b[i]) / sc, -448.f, 448.f)) * sc);
  } else {
    const float sc = p.mode == 1 ? exp2(ceil(log2(max(amax, 6.f * 0x1p-126f) / 6.f))) : ds_e4m3(max(amax, 6.f * 0x1p-9f) / 6.f);
    for (int i = 0; i < p.B; i++) b[i] = bfloat(ds_fp4(clamp(float(b[i]) / sc, -6.f, 6.f)) * sc);
  }
}

// Compressor, ratio 2: latent[g, d] = sum_r kv[2g + r, d] * softmax_r(gate[2g + r, d]) (fp32), for groups g < G.
struct DsPoolArgs { int G, D; };
kernel void ds_pool2(device const bfloat* kv [[buffer(0)]], device const bfloat* gate [[buffer(1)]], device bfloat* out [[buffer(2)]],
                     constant DsPoolArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, g = gid.y;
  if (d >= p.D || g >= p.G) return;
  const float g0 = float(gate[(size_t)(2 * g) * p.D + d]), g1 = float(gate[(size_t)(2 * g + 1) * p.D + d]);
  const float m = max(g0, g1), e0 = exp(g0 - m), e1 = exp(g1 - m);
  out[(size_t)g * p.D + d] = bfloat((float(kv[(size_t)(2 * g) * p.D + d]) * e0 + float(kv[(size_t)(2 * g + 1) * p.D + d]) * e1) / (e0 + e1));
}

// Attention of one (token t, head h) over its window rows (positions max(0, p - W + 1) .. p of win [T, D]) and the
// visible compressed rows (g < (p + 1) / ratio of comp [G, D]; none when ratio is 0); keys are the values; a per-head sink
// logit joins the softmax. q [T, heads, D], out [T, heads, D]. One threadgroup of 256 (2 dims a thread) per (t, h).
struct DsAttnArgs { int heads, D, W, ratio, pos0; float scale; };
kernel void ds_attn_naive(device const bfloat* q [[buffer(0)]], device const bfloat* win [[buffer(1)]],
                          device const bfloat* comp [[buffer(2)]], device const float* sinks [[buffer(3)]],
                          device bfloat* out [[buffer(4)]], constant DsAttnArgs& p [[buffer(5)]],
                          uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                          uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int h = tg.x, t = tg.y, pos = p.pos0 + t;
  device const bfloat* qr = q + ((size_t)t * p.heads + h) * p.D;
  const float q0 = float(qr[2 * tid]), q1 = float(qr[2 * tid + 1]);
  threadgroup float part[8];
  float mx = sinks[h], den = 1.f, o0 = 0.f, o1 = 0.f;  // the sink: exp(sink - mx) in den, no value
  auto visit = [&](device const bfloat* k) {
    const float k0 = float(k[2 * tid]), k1 = float(k[2 * tid + 1]);
    float d = simd_sum(q0 * k0 + q1 * k1);
    if (lane == 0) part[sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (int i = 0; i < 8; i++) s += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s *= p.scale;
    const float nm = max(mx, s), c = exp(mx - nm), e = exp(s - nm);
    den = den * c + e;
    o0 = o0 * c + e * k0;
    o1 = o1 * c + e * k1;
    mx = nm;
  };
  const int w0 = max(0, pos - p.W + 1);
  for (int j = w0; j <= pos; j++) visit(win + (size_t)(j - p.pos0) * p.D);
  if (p.ratio > 0) {
    const int G = (pos + 1) / p.ratio;
    for (int g = 0; g < G; g++) visit(comp + (size_t)g * p.D);
  }
  device bfloat* o = out + ((size_t)t * p.heads + h) * p.D;
  o[2 * tid] = bfloat(o0 / den);
  o[2 * tid + 1] = bfloat(o1 / den);
}

// Block-diagonal output LoRA (wo_a, bf16 [groups * R, Kg]): y[t, g * R + r] = <W[g * R + r], x[t, g * Kg ..]>.
struct DsGroupArgs { int groups, R, Kg; };
kernel void ds_group_linear(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* y [[buffer(2)]],
                            constant DsGroupArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int n = gid.x, t = gid.y;
  if (n >= p.groups * p.R) return;
  const int g = n / p.R;
  device const bfloat* xr = x + (size_t)t * p.groups * p.Kg + (size_t)g * p.Kg;
  device const bfloat* wr = W + (size_t)n * p.Kg;
  float s = 0.f;
  for (int k = 0; k < p.Kg; k++) s += float(wr[k]) * float(xr[k]);
  y[(size_t)t * p.groups * p.R + n] = bfloat(s);
}

// Router (sqrtsoftplus, noaux_tc): logits = x . W[e] (fp32), score = sqrt(softplus(logit)); the top-k of score + bias[e]
// (ties to the lower expert id) choose the experts; weights = their scores / (sum + 1e-20) * route_scale.
// idx [T, k] int, wts [T, k] float. One threadgroup (256) per token.
struct DsRouterArgs { int E, H, k; float route_scale; };
kernel void ds_router(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device const float* bias [[buffer(2)]],
                      device int* idx [[buffer(3)]], device float* wts [[buffer(4)]], constant DsRouterArgs& p [[buffer(5)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float sc[1024];
  device const bfloat* xr = x + (size_t)t * p.H;
  for (int e = tid; e < p.E; e += 256) {
    device const bfloat* wr = W + (size_t)e * p.H;
    float s = 0.f;
    for (int h = 0; h < p.H; h++) s += float(xr[h]) * float(wr[h]);
    const float sp = s > 20.f ? s : log(1.f + exp(s));
    sc[e] = sqrt(sp);
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid != 0) return;
  int ch[16];
  float sum = 0.f;
  for (int j = 0; j < p.k; j++) {
    int best = -1;
    float bv = -INFINITY;
    for (int e = 0; e < p.E; e++) {
      bool used = false;
      for (int i = 0; i < j; i++) used |= ch[i] == e;
      const float v = sc[e] + bias[e];
      if (!used && v > bv) { bv = v; best = e; }
    }
    ch[j] = best;
    sum += sc[best];
  }
  for (int j = 0; j < p.k; j++) {
    idx[(size_t)t * p.k + j] = ch[j];
    wts[(size_t)t * p.k + j] = sc[ch[j]] / (sum + 1e-20f) * p.route_scale;
  }
}

// Clamped SwiGLU: a[r, i] = silu(min(gate, limit)) * clip(up, -limit, limit) (fp32, bf16 out). gate, up [R, I].
struct DsSwigluArgs { int I; float limit; };
kernel void ds_swiglu(device const bfloat* gate [[buffer(0)]], device const bfloat* up [[buffer(1)]], device bfloat* a [[buffer(2)]],
                      constant DsSwigluArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int i = gid.x, r = gid.y;
  if (i >= p.I) return;
  const size_t o = (size_t)r * p.I + i;
  float g = float(gate[o]), u = float(up[o]);
  if (p.limit > 0.f) { g = min(g, p.limit); u = clamp(u, -p.limit, p.limit); }
  a[o] = bfloat(g / (1.f + exp(-g)) * u);
}

// out[t, h] = sum_j wts[t, j] * routed[inv[t * k + j], h] + shared[t, h] (fp32 sum, bf16 out). grid (H, T).
struct DsCombineArgs { int H, k; };
kernel void ds_moe_combine(device const bfloat* routed [[buffer(0)]], device const int* inv [[buffer(1)]],
                           device const float* wts [[buffer(2)]], device const bfloat* shared [[buffer(3)]],
                           device bfloat* out [[buffer(4)]], constant DsCombineArgs& p [[buffer(5)]], uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y;
  if (h >= p.H) return;
  float s = 0.f;
  for (int j = 0; j < p.k; j++) s += wts[t * p.k + j] * float(routed[(size_t)inv[t * p.k + j] * p.H + h]);
  out[(size_t)t * p.H + h] = bfloat(s + float(shared[(size_t)t * p.H + h]));
}

// logits[t, v] = <x[t], head[v]> (bf16 weights, fp32 out) for the last rows only (first light). grid (V, T).
struct DsHeadArgs { int V, H; };
kernel void ds_head(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device float* out [[buffer(2)]],
                    constant DsHeadArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int v = gid.x, t = gid.y;
  if (v >= p.V) return;
  device const bfloat* xr = x + (size_t)t * p.H;
  device const bfloat* wr = W + (size_t)v * p.H;
  float s = 0.f;
  for (int h = 0; h < p.H; h++) s += float(xr[h]) * float(wr[h]);
  out[(size_t)t * p.V + v] = s;
}

// y [T, N] = x [T, K] . W [N, K]^T, bf16 weights (first light; the compressor's and indexer's bf16 projections).
struct DsLinArgs { int N, K; };
kernel void ds_linear_bf16(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device bfloat* y [[buffer(2)]],
                           constant DsLinArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int n = gid.x, t = gid.y;
  if (n >= p.N) return;
  device const bfloat* xr = x + (size_t)t * p.K;
  device const bfloat* wr = W + (size_t)n * p.K;
  float s = 0.f;
  for (int k = 0; k < p.K; k++) s += float(wr[k]) * float(xr[k]);
  y[(size_t)t * p.N + n] = bfloat(s);
}

// Engram rows (fetched in order, MLX 4-bit affine g32, D = 256): emb[r, d] = q(r, d) * s[r, d / 32] + b[r, d / 32].
struct DsEgDqArgs { int rows, D; };
kernel void ds_engram_dequant(device const uchar* w [[buffer(0)]], device const bfloat* s [[buffer(1)]], device const bfloat* b [[buffer(2)]],
                              device bfloat* emb [[buffer(3)]], constant DsEgDqArgs& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, r = gid.y;
  if (d >= p.D || r >= p.rows) return;
  const uchar byte = w[(size_t)r * (p.D / 2) + d / 2];
  const float q = float(d & 1 ? byte >> 4 : byte & 15);
  const int gi = (size_t)r * (p.D / 32) + d / 32;
  emb[(size_t)r * p.D + d] = bfloat(q * float(s[gi]) + float(b[gi]));
}

// DS_ENGRAM_FP8 (ds-256): the release's FP8 rows, E4M3 values x 2^(e - 127) per 32 (E8M0); exact in bfloat (3 mantissa
// bits; the products stay inside bfloat's exponent range). E4M3: s.eeee.mmm, bias 7, no infinities, 0x7f / 0xff NaN.
kernel void ds_engram_dequant_fp8(device const uchar* w [[buffer(0)]], device const uchar* s [[buffer(1)]],
                                  device bfloat* emb [[buffer(3)]], constant DsEgDqArgs& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = gid.x, r = gid.y;
  if (d >= p.D || r >= p.rows) return;
  const uint b = w[(size_t)r * p.D + d], e = (b >> 3) & 15, m = b & 7;
  float v = (e == 15 && m == 7) ? NAN : e == 0 ? float(m) * 0.001953125f : ldexp(1.f + float(m) * 0.125f, int(e) - 7);
  if (b & 128) v = -v;
  const int sc = int(s[(size_t)r * (p.D / 32) + d / 32]) - 127;
  emb[(size_t)r * p.D + d] = bfloat(ldexp(v, sc));
}

// Engram gate and write: kv [T, (hc + 1) H] = keys of the 4 streams then the shared value. Per (t, stream s):
//   score = <h_s * qw_s * kw_s, key_s> * rsqrt(mean(h_s^2) + eps) * rsqrt(mean(key_s^2) + eps) * H^-0.5,
//   gate = sigmoid(sign(score) * sqrt(max(|score|, 1e-6))), streams[t, s] += gate * value (fp32, bf16 out).
// One threadgroup (256) per (s, t).
struct DsEgGateArgs { int H; float eps; };
kernel void ds_engram_gate(device bfloat* streams [[buffer(0)]], device const bfloat* kv [[buffer(1)]], device const bfloat* qw [[buffer(2)]],
                           device const bfloat* kw [[buffer(3)]], constant DsEgGateArgs& p [[buffer(4)]],
                           uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                           uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int s = tg.x, t = tg.y, H = p.H;
  device bfloat* h = streams + ((size_t)t * 4 + s) * H;
  device const bfloat* key = kv + (size_t)t * 5 * H + (size_t)s * H;
  device const bfloat* val = kv + (size_t)t * 5 * H + (size_t)4 * H;
  float dot = 0.f, hh = 0.f, kk = 0.f;
  for (int i = tid; i < H; i += 256) {
    const float hv = float(h[i]), kv_ = float(key[i]);
    dot += hv * float(qw[(size_t)s * H + i]) * float(kw[(size_t)s * H + i]) * kv_;
    hh += hv * hv;
    kk += kv_ * kv_;
  }
  threadgroup float part[3][8];
  dot = simd_sum(dot); hh = simd_sum(hh); kk = simd_sum(kk);
  if (lane == 0) { part[0][sg] = dot; part[1][sg] = hh; part[2][sg] = kk; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float D = 0.f, Hs = 0.f, Ks = 0.f;
  for (int i = 0; i < 8; i++) { D += part[0][i]; Hs += part[1][i]; Ks += part[2][i]; }
  const float sc = D * rsqrt(Hs / H + p.eps) * rsqrt(Ks / H + p.eps) * rsqrt(float(H));
  const float mag = sqrt(max(fabs(sc), 1e-6f));
  const float gate = 1.f / (1.f + exp(-(sc >= 0.f ? mag : -mag)));
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < H; i += 256) h[i] = bfloat(float(h[i]) + gate * float(val[i]));
}

// Token embedding (bf16 table) into all 4 streams: streams[t, s, :] = E[tok[t], :]. grid (H, T).
struct DsEmbArgs { int H; };
kernel void ds_embed4(device const int* tok [[buffer(0)]], device const bfloat* E [[buffer(1)]], device bfloat* streams [[buffer(2)]],
                      constant DsEmbArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y;
  if (h >= p.H) return;
  const bfloat v = E[(size_t)tok[t] * p.H + h];
  for (int s = 0; s < 4; s++) streams[((size_t)t * 4 + s) * p.H + h] = v;
}

// ---- Indexer (long context, 20 Nov). Scores of every query against every visible compressed row:
//   score[t, j] = sum_h w[t, h] * relu(<iq[t, h, :], ik[j, :]>), -inf for j >= (pos0 + t + 1) / ratio.
// w already carries (index_head_dim * index_heads)^-0.5. One thread per (j, t); fp32 accumulation.
struct DsIdxScoreArgs { int T, G, heads, Di, ratio, pos0; };
kernel void ds_index_score(device const bfloat* iq [[buffer(0)]], device const bfloat* ik [[buffer(1)]],
                           device const float* w [[buffer(2)]], device float* scores [[buffer(3)]],
                           constant DsIdxScoreArgs& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int j = gid.x, t = gid.y;
  if (j >= p.G || t >= p.T) return;
  device float* out = scores + (size_t)t * p.G + j;
  if (j >= (p.pos0 + t + 1) / p.ratio) { *out = -INFINITY; return; }
  device const bfloat* k = ik + (size_t)j * p.Di;
  float s = 0.f;
  for (int h = 0; h < p.heads; h++) {
    device const bfloat* q = iq + ((size_t)t * p.heads + h) * p.Di;
    float d = 0.f;
    for (int i = 0; i < p.Di; i++) d += float(q[i]) * float(k[i]);
    s += max(d, 0.f) * w[(size_t)t * p.heads + h];
  }
  *out = s;
}

// Attention over the window and a selected list of compressed rows (sel [T, K], -1 = none), as ds_attn_naive.
struct DsAttnSelArgs { int heads, D, W, K, pos0; float scale; };
kernel void ds_attn_sel(device const bfloat* q [[buffer(0)]], device const bfloat* win [[buffer(1)]],
                        device const bfloat* comp [[buffer(2)]], device const float* sinks [[buffer(3)]],
                        device bfloat* out [[buffer(4)]], device const int* sel [[buffer(5)]], constant DsAttnSelArgs& p [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int h = tg.x, t = tg.y, pos = p.pos0 + t;
  device const bfloat* qr = q + ((size_t)t * p.heads + h) * p.D;
  const float q0 = float(qr[2 * tid]), q1 = float(qr[2 * tid + 1]);
  threadgroup float part[8];
  float mx = sinks[h], den = 1.f, o0 = 0.f, o1 = 0.f;
  auto visit = [&](device const bfloat* k) {
    const float k0 = float(k[2 * tid]), k1 = float(k[2 * tid + 1]);
    float d = simd_sum(q0 * k0 + q1 * k1);
    if (lane == 0) part[sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (int i = 0; i < 8; i++) s += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s *= p.scale;
    const float nm = max(mx, s), c = exp(mx - nm), e = exp(s - nm);
    den = den * c + e;
    o0 = o0 * c + e * k0;
    o1 = o1 * c + e * k1;
    mx = nm;
  };
  const int w0 = max(0, pos - p.W + 1);
  for (int j = w0; j <= pos; j++) visit(win + (size_t)(j - p.pos0) * p.D);
  device const int* sl = sel + (size_t)t * p.K;
  for (int k = 0; k < p.K; k++) {
    const int g = sl[k];
    if (g >= 0) visit(comp + (size_t)g * p.D);
  }
  device bfloat* o = out + ((size_t)t * p.heads + h) * p.D;
  o[2 * tid] = bfloat(o0 / den);
  o[2 * tid + 1] = bfloat(o1 / den);
}

// Scale a [T, heads] float buffer from a bf16 linear output: w = float(x) * scale.
struct DsScaleArgs { int n; float scale; };
kernel void ds_bf16_to_f32_scaled(device const bfloat* x [[buffer(0)]], device float* y [[buffer(1)]],
                                  constant DsScaleArgs& p [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  if ((int)i < p.n) y[i] = float(x[i]) * p.scale;
}

// ---- Serving (multi-sequence steps, 20 Nov). RoPE with a per-row position (rows of several sequences in one step):
// position of row r = pos[r] * scale; rotates the last 64 dims of each head (interleaved pairs), as ds_rope.
struct DsRopePArgs { int heads, D; float scale; int inverse; };
kernel void ds_rope_p(device bfloat* x [[buffer(0)]], device const float* freqs [[buffer(1)]], device const int* pos [[buffer(2)]],
                      constant DsRopePArgs& p [[buffer(3)]], uint3 gid [[thread_position_in_grid]]) {
  const int i = gid.x, h = gid.y, r = gid.z;
  if (i >= 32 || h >= p.heads) return;
  device bfloat* t = x + ((size_t)r * p.heads + h) * p.D + (p.D - 64) + 2 * i;
  const float ang = float(pos[r]) * p.scale / freqs[i] * (p.inverse ? -1.f : 1.f);
  const float c = cos(ang), s = sin(ang), a = float(t[0]), b = float(t[1]);
  t[0] = bfloat(a * c - b * s);
  t[1] = bfloat(a * s + b * c);
}

// Attention of one sequence's T query rows (positions pos0..pos0+T-1) over its window rows, stored contiguously from
// absolute position wbase (win row j - wbase), and up to K selected compressed rows (sel [T, K], -1 none; K 0 = none).
struct DsAttn2Args { int heads, D, W, K, pos0, wbase; float scale; };
kernel void ds_attn2(device const bfloat* q [[buffer(0)]], device const bfloat* win [[buffer(1)]],
                     device const bfloat* comp [[buffer(2)]], device const float* sinks [[buffer(3)]],
                     device bfloat* out [[buffer(4)]], device const int* sel [[buffer(5)]], constant DsAttn2Args& p [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int h = tg.x, t = tg.y, pos = p.pos0 + t;
  device const bfloat* qr = q + ((size_t)t * p.heads + h) * p.D;
  const float q0 = float(qr[2 * tid]), q1 = float(qr[2 * tid + 1]);
  threadgroup float part[8];
  float mx = sinks[h], den = 1.f, o0 = 0.f, o1 = 0.f;
  auto visit = [&](device const bfloat* k) {
    const float k0 = float(k[2 * tid]), k1 = float(k[2 * tid + 1]);
    float d = simd_sum(q0 * k0 + q1 * k1);
    if (lane == 0) part[sg] = d;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.f;
    for (int i = 0; i < 8; i++) s += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s *= p.scale;
    const float nm = max(mx, s), c = exp(mx - nm), e = exp(s - nm);
    den = den * c + e;
    o0 = o0 * c + e * k0;
    o1 = o1 * c + e * k1;
    mx = nm;
  };
  const int w0 = max(p.wbase, pos - p.W + 1);
  for (int j = w0; j <= pos; j++) visit(win + (size_t)(j - p.wbase) * p.D);
  if (p.K > 0) {
    device const int* sl = sel + (size_t)t * p.K;
    for (int k = 0; k < p.K; k++) {
      const int g = sl[k];
      if (g >= 0) visit(comp + (size_t)g * p.D);
    }
  }
  device bfloat* o = out + ((size_t)t * p.heads + h) * p.D;
  o[2 * tid] = bfloat(o0 / den);
  o[2 * tid + 1] = bfloat(o1 / den);
}

// n 16-bit values from src to dst (offsets already applied by the caller's BufRef::at).
struct DsCopyArgs { int n; };
kernel void ds_copy16(device const ushort* src [[buffer(0)]], device ushort* dst [[buffer(1)]], constant DsCopyArgs& p [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
  if ((int)i < p.n) dst[i] = src[i];
}

// Index scores through a GEMM per head (prefill): acc[t, j] (+)= w[t, h] * relu(s[t, j]) where s = iq_h . ik^T (bf16
// from the MLX GEMM). On the last head, rows j >= (pos0 + t + 1) / ratio become -inf.
struct DsIdxAccArgs { int T, G, heads, h, ratio, pos0; };
kernel void ds_index_accum(device const bfloat* s [[buffer(0)]], device const float* w [[buffer(1)]], device float* acc [[buffer(2)]],
                           constant DsIdxAccArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int j = gid.x, t = gid.y;
  if (j >= p.G || t >= p.T) return;
  const size_t o = (size_t)t * p.G + j;
  float v = (p.h == 0 ? 0.f : acc[o]) + max(float(s[o]), 0.f) * w[(size_t)t * p.heads + p.h];
  if (p.h == p.heads - 1 && j >= (p.pos0 + t + 1) / p.ratio) v = -INFINITY;
  acc[o] = v;
}

// ds_attn3: ds_attn2 with one simdgroup per (head, row) and no threadgroup barriers: each lane holds 16 of the 512
// dims, a key's score is one simd_sum. Threadgroup = 8 simdgroups = 8 heads of one row; grid (heads / 8, T).
kernel void ds_attn3(device const bfloat* q [[buffer(0)]], device const bfloat* win [[buffer(1)]],
                     device const bfloat* comp [[buffer(2)]], device const float* sinks [[buffer(3)]],
                     device bfloat* out [[buffer(4)]], device const int* sel [[buffer(5)]], constant DsAttn2Args& p [[buffer(6)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int h = tg.x * 8 + sg, t = tg.y, pos = p.pos0 + t;
  if (h >= p.heads) return;
  device const bfloat* qr = q + ((size_t)t * p.heads + h) * p.D + lane * 16;
  float qv[16], o[16];
  for (int i = 0; i < 16; i++) { qv[i] = float(qr[i]) * p.scale; o[i] = 0.f; }
  float mx = sinks[h], den = 1.f;
  auto visit = [&](device const bfloat* k) {
    device const bfloat* kr = k + lane * 16;
    float kv[16], d = 0.f;
    for (int i = 0; i < 16; i++) { kv[i] = float(kr[i]); d += qv[i] * kv[i]; }
    const float s = simd_sum(d);
    const float nm = max(mx, s), c = exp(mx - nm), e = exp(s - nm);
    den = den * c + e;
    for (int i = 0; i < 16; i++) o[i] = o[i] * c + e * kv[i];
    mx = nm;
  };
  const int w0 = max(p.wbase, pos - p.W + 1);
  for (int j = w0; j <= pos; j++) visit(win + (size_t)(j - p.wbase) * p.D);
  if (p.K > 0) {
    device const int* sl = sel + (size_t)t * p.K;
    for (int k = 0; k < p.K; k++) {
      const int g = sl[k];
      if (g >= 0) visit(comp + (size_t)g * p.D);
    }
  }
  device bfloat* op = out + ((size_t)t * p.heads + h) * p.D + lane * 16;
  const float inv = 1.f / den;
  for (int i = 0; i < 16; i++) op[i] = bfloat(o[i] * inv);
}

// ds_attn_mma (20 Nov, prefill): attention of one query row over its keys (window rows, then its selected compressed
// rows) for all 64 heads at once on 8x8 simdgroup matrices: MQA with K = V means S = Q[64 x 512] K^T and O = P K.
// Threadgroup = 16 simdgroups (512 threads) per row; simdgroup s owns heads 8 (s & 7) .. +8 and dims 256 (s >> 3) .. +256
// of Q (registers, pre-scaled) and O (registers). Keys come 16 at a time through threadgroup memory; the two dim halves'
// partial scores are summed there and an online softmax (sink as the initial max, den 1) gives P. Needs heads 64, D 512.
// Fragment layout (MLX steel): lane holds (row fm, cols fn, fn + 1) of each 8x8 matrix.
kernel void ds_attn_mma(device const bfloat* q [[buffer(0)]], device const bfloat* win [[buffer(1)]],
                        device const bfloat* comp [[buffer(2)]], device const float* sinks [[buffer(3)]],
                        device bfloat* out [[buffer(4)]], device const int* sel [[buffer(5)]], constant DsAttn2Args& p [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr int D = 512, NHD = 64, KT = 16;
  threadgroup bfloat kt[KT][D];
  threadgroup float sp[2][NHD][KT];  // partial scores per dim half; [0] then holds P
  threadgroup float mxs[NHD], dens[NHD], cf[NHD];
  threadgroup int kval[KT];
  const int t = tg.y, pos = p.pos0 + t;
  const int hb = sg & 7, dh = sg >> 3;
  const short qid = lane / 4, fm = (qid & 4) + ((lane / 2) % 4), fn = (qid & 2) * 2 + (lane % 2) * 2;
  const int w0 = max(p.wbase, pos - p.W + 1), nw = pos - w0 + 1, K = max(p.K, 0), nk = nw + K;
  device const int* sl = sel + (size_t)t * K;
  simdgroup_float8x8 Qf[32], Of[32];
  {
    device const bfloat* qr = q + ((size_t)t * NHD + hb * 8 + fm) * D + dh * 256 + fn;
    for (int kk = 0; kk < 32; kk++) {
      thread auto& e = Qf[kk].thread_elements();
      e[0] = float(qr[kk * 8]) * p.scale; e[1] = float(qr[kk * 8 + 1]) * p.scale;
      Of[kk] = simdgroup_float8x8(0.f);
    }
  }
  if (tid < NHD) { mxs[tid] = sinks[tid]; dens[tid] = 1.f; }
  for (int i0 = 0; i0 < nk; i0 += KT) {
    threadgroup_barrier(mem_flags::mem_threadgroup);  // previous tile fully used
    {  // load 16 keys: thread = (key tid >> 5, 16 dims (tid & 31) * 16)
      const int kr = tid >> 5, d0 = (tid & 31) * 16, i = i0 + kr;
      device const bfloat* src = nullptr;
      if (i < nw) src = win + (size_t)(w0 + i - p.wbase) * D;
      else if (i < nk) { const int g = sl[i - nw]; if (g >= 0) src = comp + (size_t)g * D; }
      threadgroup bfloat* dst = &kt[kr][d0];
      if (src) for (int j = 0; j < 16; j++) dst[j] = src[d0 + j];
      else for (int j = 0; j < 16; j++) dst[j] = bfloat(0.f);
      if ((tid & 31) == 0) kval[kr] = src ? 1 : 0;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int kb = 0; kb < 2; kb++) {  // S partial [8 heads x 8 keys] over this simdgroup's 256 dims
      simdgroup_float8x8 acc = simdgroup_float8x8(0.f);
      for (int kk = 0; kk < 32; kk++) {
        simdgroup_float8x8 kf;  // K^T: row = dim, col = key
        thread auto& e = kf.thread_elements();
        const int d = dh * 256 + kk * 8 + fm;
        e[0] = float(kt[kb * 8 + fn][d]); e[1] = float(kt[kb * 8 + fn + 1][d]);
        simdgroup_multiply_accumulate(acc, Qf[kk], kf, acc);
      }
      thread auto& e = acc.thread_elements();
      sp[dh][hb * 8 + fm][kb * 8 + fn] = e[0];
      sp[dh][hb * 8 + fm][kb * 8 + fn + 1] = e[1];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // softmax: thread = (head tid >> 3, keys 2 (tid & 7), +1); 8 lanes per head
      const int h = tid >> 3, j = (tid & 7) * 2;
      float s0 = sp[0][h][j] + sp[1][h][j], s1 = sp[0][h][j + 1] + sp[1][h][j + 1];
      if (!kval[j]) s0 = -INFINITY;
      if (!kval[j + 1]) s1 = -INFINITY;
      float m = max(s0, s1);
      m = max(m, simd_shuffle_xor(m, 1)); m = max(m, simd_shuffle_xor(m, 2)); m = max(m, simd_shuffle_xor(m, 4));
      const float old = mxs[h], nm = max(old, m), c = exp(old - nm);
      const float e0 = exp(s0 - nm), e1 = exp(s1 - nm);
      float sum = e0 + e1;
      sum += simd_shuffle_xor(sum, 1); sum += simd_shuffle_xor(sum, 2); sum += simd_shuffle_xor(sum, 4);
      sp[0][h][j] = e0; sp[0][h][j + 1] = e1;
      simdgroup_barrier(mem_flags::mem_threadgroup);
      if ((tid & 7) == 0) { mxs[h] = nm; dens[h] = dens[h] * c + sum; cf[h] = c; }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    {  // O = O * c + P V over this simdgroup's 256 dims
      const float c = cf[hb * 8 + fm];
      for (int n = 0; n < 32; n++) { thread auto& e = Of[n].thread_elements(); e[0] *= c; e[1] *= c; }
      for (int kb = 0; kb < 2; kb++) {
        simdgroup_float8x8 pf;  // P: row = head, col = key
        thread auto& pe = pf.thread_elements();
        pe[0] = sp[0][hb * 8 + fm][kb * 8 + fn]; pe[1] = sp[0][hb * 8 + fm][kb * 8 + fn + 1];
        for (int n = 0; n < 32; n++) {
          simdgroup_float8x8 vf;  // V: row = key, col = dim
          thread auto& ve = vf.thread_elements();
          const int d = dh * 256 + n * 8 + fn;
          ve[0] = float(kt[kb * 8 + fm][d]); ve[1] = float(kt[kb * 8 + fm][d + 1]);
          simdgroup_multiply_accumulate(Of[n], pf, vf, Of[n]);
        }
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const float inv = 1.f / dens[hb * 8 + fm];
  device bfloat* o = out + ((size_t)t * NHD + hb * 8 + fm) * D + dh * 256 + fn;
  for (int n = 0; n < 32; n++) {
    thread auto& e = Of[n].thread_elements();
    o[n * 8] = bfloat(e[0] * inv); o[n * 8 + 1] = bfloat(e[1] * inv);
  }
}

// CED compaction: dst[k, w] = src[rows[k], w] in 4-byte words. grid (words, kept rows).
struct DsRowsArgs { int words, rows; };
kernel void ds_rows_gather(device const uint* src [[buffer(0)]], device uint* dst [[buffer(1)]], device const int* rows [[buffer(2)]],
                           constant DsRowsArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  if ((int)gid.x >= p.words || (int)gid.y >= p.rows) return;
  dst[(size_t)gid.y * p.words + gid.x] = src[(size_t)rows[gid.y] * p.words + gid.x];
}

// ---- Decode GEMVs (05:05): y[t, n] = sum_k x[t, lda * t + k] * W[n, k], one simdgroup per (n, t), lanes stride K
// in 4-wide loads (coalesced). Threadgroup = 8 simdgroups = 8 outputs; grid (ceil(N / 8), T). bf16 out (ldy stride)
// or f32 out.
struct DsGemvArgs { int N, K, lda, ldy; };
template <typename O>
kernel void ds_gemv(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]], device O* y [[buffer(2)]],
                    constant DsGemvArgs& p [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg.x * 8 + sg, t = tg.y;
  if (n >= p.N) return;
  device const bfloat4* xr = (device const bfloat4*)(x + (size_t)t * p.lda);
  device const bfloat4* wr = (device const bfloat4*)(W + (size_t)n * p.K);
  float s = 0.f;
  for (int k = lane; k < p.K / 4; k += 32) {
    const float4 a = float4(xr[k]), b = float4(wr[k]);
    s += dot(a, b);
  }
  s = simd_sum(s);
  if (lane == 0) y[(size_t)t * p.ldy + n] = O(s);
}
template [[host_name("ds_gemv_bf16")]] kernel void ds_gemv<bfloat>(device const bfloat*, device const bfloat*, device bfloat*,
    constant DsGemvArgs&, uint2, uint, uint);
template [[host_name("ds_gemv_f32")]] kernel void ds_gemv<float>(device const bfloat*, device const bfloat*, device float*,
    constant DsGemvArgs&, uint2, uint, uint);

// Router selection from f32 logits [R, E] (as ds_router: sqrt(softplus), pick top-k of score + bias, weights = score /
// sum * scale). One simdgroup per row: lanes stride the experts for each pick.
kernel void ds_router_topk(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                           device int* idx [[buffer(2)]], device float* wts [[buffer(3)]], constant DsRouterArgs& p [[buffer(4)]],
                           uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  // (p20-ds, 22 Nov) each lane's scores are computed once (E <= 1024: 32 a lane), not once per pick; the picks are
  // marked in a per-lane bit mask. Same values, same comparisons, same order: the same bits as before.
  device const float* lr = logits + (size_t)t * p.E;
  float vv[32], ss[32];
  const int ne = (p.E - (int)lane + 31) / 32;
  for (int i = 0; i < 32; i++) {
    if (i >= ne) break;
    const int e = (int)lane + 32 * i;
    const float l = lr[e], sc = sqrt(l > 20.f ? l : log(1.f + exp(l)));
    ss[i] = sc; vv[i] = sc + bias[e];
  }
  uint used = 0u;
  int ch[16];
  float chs[16], sum = 0.f;
  for (int j = 0; j < p.k; j++) {
    float bv = -INFINITY, bs = 0.f;
    int best = 0x7fffffff;
    for (int i = 0; i < 32; i++) {
      if (i >= ne) break;
      if (used & (1u << i)) continue;
      const int e = (int)lane + 32 * i;
      const float v = vv[i];
      if (v > bv || (v == bv && e < best)) { bv = v; best = e; bs = ss[i]; }
    }
    for (int o = 16; o > 0; o >>= 1) {  // argmax across lanes, ties to the lowest expert
      const float ov = simd_shuffle_down(bv, o), os = simd_shuffle_down(bs, o);
      const int oe = simd_shuffle_down(best, o);
      if (ov > bv || (ov == bv && oe < best)) { bv = ov; best = oe; bs = os; }
    }
    best = simd_broadcast(best, 0); bs = simd_broadcast(bs, 0);
    if (best % 32 == (int)lane) used |= 1u << (best / 32);
    ch[j] = best; chs[j] = bs; sum += bs;
  }
  if (lane < (uint)p.k) {
    idx[(size_t)t * p.k + lane] = ch[lane];
    wts[(size_t)t * p.k + lane] = chs[lane] / (sum + 1e-20f) * p.route_scale;
  }
}

// mm (image prompts): ds_router_topk with the selection bias chosen per row: bias_vl where img[t] (image-span rows,
// mlx_vlm DeepseekV41MoEGate), else the text bias. Otherwise the same code, so the same picks and weights.
kernel void ds_router_topk_vl(device const float* logits [[buffer(0)]], device const float* bias_t [[buffer(1)]],
                           device int* idx [[buffer(2)]], device float* wts [[buffer(3)]], constant DsRouterArgs& p [[buffer(4)]],
                           device const float* bias_vl [[buffer(5)]], device const int* img [[buffer(6)]],
                           uint t [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
  // (p20-ds, 22 Nov) each lane's scores are computed once (E <= 1024: 32 a lane), not once per pick; the picks are
  // marked in a per-lane bit mask. Same values, same comparisons, same order: the same bits as before.
  device const float* lr = logits + (size_t)t * p.E;
  device const float* bias = img[t] ? bias_vl : bias_t;
  float vv[32], ss[32];
  const int ne = (p.E - (int)lane + 31) / 32;
  for (int i = 0; i < 32; i++) {
    if (i >= ne) break;
    const int e = (int)lane + 32 * i;
    const float l = lr[e], sc = sqrt(l > 20.f ? l : log(1.f + exp(l)));
    ss[i] = sc; vv[i] = sc + bias[e];
  }
  uint used = 0u;
  int ch[16];
  float chs[16], sum = 0.f;
  for (int j = 0; j < p.k; j++) {
    float bv = -INFINITY, bs = 0.f;
    int best = 0x7fffffff;
    for (int i = 0; i < 32; i++) {
      if (i >= ne) break;
      if (used & (1u << i)) continue;
      const int e = (int)lane + 32 * i;
      const float v = vv[i];
      if (v > bv || (v == bv && e < best)) { bv = v; best = e; bs = ss[i]; }
    }
    for (int o = 16; o > 0; o >>= 1) {  // argmax across lanes, ties to the lowest expert
      const float ov = simd_shuffle_down(bv, o), os = simd_shuffle_down(bs, o);
      const int oe = simd_shuffle_down(best, o);
      if (ov > bv || (ov == bv && oe < best)) { bv = ov; best = oe; bs = os; }
    }
    best = simd_broadcast(best, 0); bs = simd_broadcast(bs, 0);
    if (best % 32 == (int)lane) used |= 1u << (best / 32);
    ch[j] = best; chs[j] = bs; sum += bs;
  }
  if (lane < (uint)p.k) {
    idx[(size_t)t * p.k + lane] = ch[lane];
    wts[(size_t)t * p.k + lane] = chs[lane] / (sum + 1e-20f) * p.route_scale;
  }
}

// mm: image-span rows take their embeds row (bf16 [n, H], row j for rows[j]) in all 4 streams. grid (H, n).
kernel void ds_embed_rows(device const int* rows [[buffer(0)]], device const bfloat* emb [[buffer(1)]], device bfloat* streams [[buffer(2)]],
                          constant DsEmbArgs& p [[buffer(3)]], uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, j = gid.y;
  if (h >= p.H) return;
  const bfloat v = emb[(size_t)j * p.H + h];
  for (int s = 0; s < 4; s++) streams[((size_t)rows[j] * 4 + s) * p.H + h] = v;
}

// mm: zero the Engram value row (kv [R, 5, H], slot 4) of image-span rows, so ds_engram_gate adds gate * 0 there.
// grid (H, n).
kernel void ds_eg_zero_val(device const int* rows [[buffer(0)]], device bfloat* kv [[buffer(1)]], constant DsEmbArgs& p [[buffer(2)]],
                           uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, j = gid.y;
  if (h >= p.H) return;
  kv[(size_t)rows[j] * 5 * p.H + (size_t)4 * p.H + h] = bfloat(0.f);
}
