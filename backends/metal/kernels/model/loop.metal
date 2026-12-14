// LOOP (Flash-Next recurrent depth, src/models/qwen4/loop.h): the adapter's arithmetic around the frozen core layers.
// The rounding follows the adapter's own MLX runtime (mlx_sidecar.py in the adapter's repository): its low-rank
// products are bf16 matmuls (bf16 inputs, an fp32 sum, a bf16 result), so every intermediate h and every delta below is
// rounded to bf16 where that runtime's is; the norms, gates and the final combination are fp32, then bf16.
#include <metal_stdlib>
using namespace metal;

// Low-rank down-projection: h[t, r] = bf16(sum_k x[t, k] * A[r, k]) (stored as float). x bf16 [T, xs], A bf16 [R, K].
// One simdgroup per (r, 8 rows); 8 simdgroups (8 r) per threadgroup. grid groups ((R + 7) / 8, (T + 7) / 8).
struct LoraAArgs { int T, K, R, xs; };
kernel void loop_lora_a(device const bfloat* x [[buffer(0)]], device const bfloat* A [[buffer(1)]],
                        device float* h [[buffer(2)]], constant LoraAArgs& p [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const int r = tg.x * 8 + sg, t0 = tg.y * 8;
  if (r >= p.R) return;
  const int nt = min(8, p.T - t0);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  device const bfloat* a = A + (size_t)r * p.K;
  for (int k = lane * 4; k < p.K; k += 128) {
    const float4 av = float4(*(device const packed_bfloat4*)(a + k));
    for (int i = 0; i < 8; i++) {
      if (i >= nt) break;
      const float4 xv = float4(*(device const packed_bfloat4*)(x + (size_t)(t0 + i) * p.xs + k));
      acc[i] += dot(av, xv);
    }
  }
  for (int i = 0; i < nt; i++) {
    const float s = simd_sum(acc[i]);
    if (lane == 0) h[(size_t)(t0 + i) * p.R + r] = float(bfloat(s));
  }
}

// Low-rank up-projection added into a projection's output: for output row n of segment s (rows [row0, row0 + n) of
// y), y[t, row0 + n] = bf16(y + bf16(sum_i h[t, h0 + i] * B[b0 + n, i])), i < 16 (rank 16 LoRAs, B bf16 [rows, 16]).
// f32out: y is float (the router logits; the sum is not rounded). grid (rows of all segments, T): one thread per
// (row, 8 t).
struct LoraBArgs { int T, R, ys, nseg, f32out; int row0[4], n[4], h0[4], b0[4]; };
kernel void loop_lora_b(device const float* h [[buffer(0)]], device const bfloat* B [[buffer(1)]],
                        device bfloat* y [[buffer(2)]], constant LoraBArgs& p [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  int n = gid.x, s = 0;
  while (s < p.nseg && n >= p.n[s]) n -= p.n[s++];
  if (s >= p.nseg) return;
  const int t0 = gid.y * 8, nt = min(8, p.T - t0);
  if (nt <= 0) return;
  float b[16];
  device const bfloat* br = B + (size_t)(p.b0[s] + n) * 16;
  for (int i = 0; i < 16; i++) b[i] = br[i];
  for (int j = 0; j < nt; j++) {
    device const float* hr = h + (size_t)(t0 + j) * p.R + p.h0[s];
    float d = 0;
    for (int i = 0; i < 16; i++) d += hr[i] * b[i];
    const size_t o = (size_t)(t0 + j) * p.ys + p.row0[s] + n;
    if (p.f32out) {
      device float* yf = (device float*)y;
      yf[o] = yf[o] + float(bfloat(d));
    } else {
      y[o] = bfloat(float(y[o]) + float(bfloat(d)));
    }
  }
}

// Per-stream zero-centred RMS norms of the extra pass's inputs. One threadgroup (256) per (stream, row).
//   mode 0 (workspace entry): out[t, s*H + i] = bf16(sp * inv_s * (1 + ws)), out[t, HH + s*H + i] = bf16(an * inv_a *
//     (1 + wa)) (the [norm(s_prev) | norm(anchor)] input of entry_a), stats[t, s] = inv_s, stats[t, 4 + s] =
//     sqrt(mean(an^2) + eps) (the anchor's RMS, for s_hat).
//   mode 1 (mixer): out[t, s*H + i] = bf16(sp * inv_s * (1 + ws)).
struct LoopNormArgs { int H, hc, mode; float eps; };
kernel void loop_norm(device const bfloat* sp [[buffer(0)]], device const bfloat* an [[buffer(1)]],
                      device const float* ws [[buffer(2)]], device const float* wa [[buffer(3)]],
                      device bfloat* out [[buffer(4)]], device float* stats [[buffer(5)]],
                      constant LoopNormArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sgi [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2][8];
  const int s = tg.x, t = tg.y, HH = p.hc * p.H;
  device const bfloat* xs = sp + (size_t)t * HH + s * p.H;
  device const bfloat* xa = an + (size_t)t * HH + s * p.H;
  float ss = 0, sa = 0;
  for (int i = tid; i < p.H; i += 256) {
    const float v = xs[i];
    ss += v * v;
    if (p.mode == 0) { const float w = xa[i]; sa += w * w; }
  }
  ss = simd_sum(ss);
  sa = simd_sum(sa);
  if (lane == 0) part[0][sgi] = ss, part[1][sgi] = sa;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ts = 0, ta = 0;
  for (int i = 0; i < 8; i++) ts += part[0][i], ta += part[1][i];
  const float inv_s = 1.f / sqrt(ts / p.H + p.eps);
  if (p.mode == 0) {
    const float inv_a = 1.f / sqrt(ta / p.H + p.eps);
    device bfloat* o = out + (size_t)t * 2 * HH;
    for (int i = tid; i < p.H; i += 256) {
      const int c = s * p.H + i;
      o[c] = bfloat(float(xs[i]) * inv_s * (1.f + ws[c]));
      o[HH + c] = bfloat(float(xa[i]) * inv_a * (1.f + wa[c]));
    }
    if (tid == 0) stats[t * 8 + s] = inv_s, stats[t * 8 + 4 + s] = sqrt(ta / p.H + p.eps);
  } else {
    device bfloat* o = out + (size_t)t * HH;
    for (int i = tid; i < p.H; i += 256) {
      const int c = s * p.H + i;
      o[c] = bfloat(float(xs[i]) * inv_s * (1.f + ws[c]));
    }
  }
}

// The extra pass's input (mode 0, workspace entry) or a mixer's output (mode 1), from the rank-R product h [T, R]
// (bf16-rounded, from loop_lora_a) and Bt bf16 [HH, R]: delta = bf16(sum_r h[t, r] * Bt[c, r]).
//   mode 0: hx[t, c] = bf16(a + g1[c] * (ns * rms_a - a) + g2[c] * delta), a = anchor, ns = s_prev * inv_s * (1 + ws)
//           (g1 = tanh(g_state), g2 = g_mix, both folded per pass).
//   mode 1: hx[t, c] = bf16(g1[c] * hx + g2[c] * delta) (g1 = 1 + d_kappa, g2 = gamma, folded per pass and layer).
// grid (HH, (T + 7) / 8): one thread per (column, 8 rows).
struct LoopOutArgs { int T, H, hc, R, mode; };
kernel void loop_out(device const float* h [[buffer(0)]], device const bfloat* Bt [[buffer(1)]],
                     device bfloat* hx [[buffer(2)]], device const bfloat* an [[buffer(3)]],
                     device const bfloat* sp [[buffer(4)]], device const float* ws [[buffer(5)]],
                     device const float* stats [[buffer(6)]], device const float* g1 [[buffer(7)]],
                     device const float* g2 [[buffer(8)]], constant LoopOutArgs& p [[buffer(9)]],
                     uint2 gid [[thread_position_in_grid]]) {
  const int HH = p.hc * p.H, c = gid.x, t0 = gid.y * 8, s = c / p.H;
  if (c >= HH) return;
  const int nt = min(8, p.T - t0);
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  device const bfloat* br = Bt + (size_t)c * p.R;
  for (int r = 0; r < p.R; r += 4) {
    const float4 bv = float4(*(device const packed_bfloat4*)(br + r));
    for (int j = 0; j < 8; j++) {
      if (j >= nt) break;
      acc[j] += dot(bv, *(device const float4*)(h + (size_t)(t0 + j) * p.R + r));
    }
  }
  const float a1 = g1[c], a2 = g2[c];
  for (int j = 0; j < nt; j++) {
    const int t = t0 + j;
    const size_t o = (size_t)t * HH + c;
    const float d = float(bfloat(acc[j]));
    if (p.mode == 0) {
      const float a = an[o], ns = float(sp[o]) * stats[t * 8 + s] * (1.f + ws[c]);
      hx[o] = bfloat(a + a1 * (ns * stats[t * 8 + 4 + s] - a) + a2 * d);
    } else {
      hx[o] = bfloat(a1 * float(hx[o]) + a2 * d);
    }
  }
}

// LOOP_STATS: per row, ||cur - prev|| and ||prev|| (fp32) into st[t * 2 + {0, 1}]. One threadgroup (256) per row.
struct LoopDiffArgs { int HH; };
kernel void loop_diff(device const bfloat* cur [[buffer(0)]], device const bfloat* prev [[buffer(1)]],
                      device float* st [[buffer(2)]], constant LoopDiffArgs& p [[buffer(3)]],
                      uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                      uint sgi [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[2][8];
  float dd = 0, pp = 0;
  for (int i = tid; i < p.HH; i += 256) {
    const float a = cur[(size_t)t * p.HH + i], b = prev[(size_t)t * p.HH + i];
    dd += (a - b) * (a - b);
    pp += b * b;
  }
  dd = simd_sum(dd);
  pp = simd_sum(pp);
  if (lane == 0) part[0][sgi] = dd, part[1][sgi] = pp;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    float a = 0, b = 0;
    for (int i = 0; i < 8; i++) a += part[0][i], b += part[1][i];
    st[t * 2] = sqrt(a), st[t * 2 + 1] = sqrt(b);
  }
}
