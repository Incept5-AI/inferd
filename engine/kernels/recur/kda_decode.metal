// GLM-5.3-Flash KDA (gated delta rule, per-channel decay) decode step fused into one kernel per layer (refactor P27
// DeltaRule decode + P22 stacking; TF 1.3.2's kda_rows shape, results/tf-glm5f-decode-2026-11-21 §2, design only).
// The layer becomes three launches: the stacked in_proj qmv (kernels/linear/qmv_fast.metal) -> kda_step -> o_proj.
//
// kda_step: one threadgroup per (head, sequence), NSG simdgroups; the head's 128 x 128 fp32 state stays in registers
// across the sequence's rows (decode: one row; verify rows: several, in order). Per row, the same op order and bf16
// rounding points as glm5f_eng.h's chain (g5s_conv, g5s_conv_tail, g5_qk_l2, f_b/g_b mm, g5_kda_gates, g5s_kda,
// g5_onorm in kernels/model/glm5f.metal):
//   1. f_b / g_b (K = 128, 4-/8-bit) of the row's f_a / g_a -> bf16;
//   2. short conv (4 taps, the slot's 3-position tail for earlier positions) + SiLU on the head's q, k, v channels:
//      f = bf16(sum w x); bf16(f * sigmoid(f));
//   3. q, k L2 norm per head: bf16(x * rsqrt(sum x^2 + 1e-6)) (q also * 128^-0.5);
//      decay g = exp(lower * sigmoid(exp(A_log) * (f_b + dt_bias))) fp32; beta = bf16(sigmoid(b));
//   4. delta rule: S *= g (per channel); kv = S k; S += k (v - kv) beta; y = bf16(S q);
//   5. out = bf16(w * (y * rsqrt(mean y^2 + eps)) * sigmoid(g_b)) -> yn [R][8192] (o_proj's input).
// Afterwards the slot's conv tail = the last 3 raw inputs, and the state is stored.
// P: the stacked projection rows [R][PS], PS = 3C + 128 + 128 + 64 (q | k | v | f_a | g_a | b).
// Exact class: fp32 everywhere, fixed reduction orders, explicit fma; batch invariant (nothing crosses sequences).
// Build with -fno-fast-math -ffp-contract=off.
#include "../common/qdot.h"

struct G5Seq { int slot, p0, r0, n; };
struct KdaArgs { int R, NS, PS, pad; float lower, eps; };

template <int FB, int NSG>
kernel void kda_step(device const bfloat* P [[buffer(0)]], device const bfloat* cw [[buffer(1)]],
                     device bfloat* tail [[buffer(2)]], device const uchar* FW [[buffer(3)]],
                     device const bfloat* FS [[buffer(4)]], device const bfloat* FZ [[buffer(5)]],
                     device const uchar* GW [[buffer(6)]], device const bfloat* GS [[buffer(7)]],
                     device const bfloat* GZ [[buffer(8)]], device const float* A_log [[buffer(9)]],
                     device const float* dt_bias [[buffer(10)]], device const bfloat* onw [[buffer(11)]],
                     device float* st [[buffer(12)]], device const G5Seq* sq [[buffer(13)]], device bfloat* yn [[buffer(14)]],
                     constant KdaArgs& a [[buffer(15)]], uint2 tg [[threadgroup_position_in_grid]],
                     uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  constexpr int H = 64, Dh = 128, C = H * Dh, NT = NSG * 32, DVS = Dh / NSG;
  constexpr int FRB = Dh * FB / 8;  // f_b / g_b row bytes (K = 128)
  const int h = (int)tg.x;
  const G5Seq q = sq[tg.y];
  threadgroup float t_fb[Dh], t_gb[Dh], t_q[Dh], t_k[Dh], t_v[Dh], t_g[Dh], t_y[Dh];
  threadgroup float t_rn;
  device float* S = st + ((size_t)q.slot * H + h) * Dh * Dh;
  float x[DVS][4];
#pragma unroll
  for (int j = 0; j < DVS; j++) {
    const float4 v = *(device const float4*)(S + (size_t)(sg * DVS + j) * Dh + 4 * lane);
    x[j][0] = v.x; x[j][1] = v.y; x[j][2] = v.z; x[j][3] = v.w;
  }
  const float ah = exp(A_log[h]);
  for (int i = 0; i < q.n; i++) {
    const int r = q.r0 + i, pos = q.p0 + i;
    device const bfloat* pr = P + (size_t)r * a.PS;
    // 1. f_b | g_b: output o (0..127 f_b, 128..255 g_b), four lanes of 32 inputs each, added by a fixed butterfly.
    for (int o = (int)tid / 4; o < 2 * Dh; o += NT / 4) {
      const int ql = (int)tid % 4, proj = o / Dh, d = o % Dh, row = h * Dh + d;
      device const bfloat* xp = pr + 3 * C + proj * Dh + ql * 32;
      device const uchar* w = (proj ? GW : FW) + (size_t)row * FRB + ql * (32 * FB / 8);
      const int gi = row * (Dh / 64) + ql / 2;
      const float s = float(proj ? GS[gi] : FS[gi]), b = float(proj ? GZ[gi] : FZ[gi]);
      float dsum = 0.f, xsum = 0.f;
      constexpr int V = QStep<FB>::V;
#pragma unroll
      for (int c = 0; c < 32 / V; c++) {
        float xt[V];
        const float sx = qload<FB>(xp + c * V, xt);
        dsum += qdot<FB, false>(*(device const uint2*)(w + c * 8), xt);
        xsum += sx;
      }
      float v = qpart(s, b, dsum, xsum);
      v += simd_shuffle_xor(v, (ushort)1);
      v += simd_shuffle_xor(v, (ushort)2);
      if (ql == 0) (proj ? t_gb : t_fb)[d] = float(bfloat(v));
    }
    // 2. conv + SiLU on this head's 3 x 128 channels
    for (int t = (int)tid; t < 3 * Dh; t += NT) {
      const int p = t / Dh, d = t % Dh, ch = p * C + h * Dh + d;
      float v = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int pp = pos - 3 + j;
        float xv = 0.f;
        if (pp >= q.p0) xv = float(P[(size_t)(q.r0 + pp - q.p0) * a.PS + ch]);
        else if (pp >= 0) xv = float(tail[((size_t)q.slot * 3 + (pp - (q.p0 - 3))) * 3 * C + ch]);
        v = fma(float(cw[ch * 4 + j]), xv, v);
      }
      const float f = float(bfloat(v));
      (p == 0 ? t_q : p == 1 ? t_k : t_v)[d] = float(bfloat(f / (1.f + exp(-f))));
    }
    const float beta = float(bfloat(sigmoid_f(float(pr[3 * C + 2 * Dh + h]))));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 3. q, k L2 norms (simdgroups 0, 1); decay gates (every thread)
    if (sg < 2) {
      threadgroup float* tq = sg == 0 ? t_q : t_k;
      float xv[4], ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) { xv[k] = tq[4 * lane + k]; ss = fma(xv[k], xv[k], ss); }
      ss = simd_sum(ss);
      const float rr = rsqrt(ss + 1e-6f) * (sg == 0 ? rsqrt(128.f) : 1.f);
#pragma unroll
      for (int k = 0; k < 4; k++) tq[4 * lane + k] = float(bfloat(xv[k] * rr));
    }
    for (int d = (int)tid; d < Dh; d += NT) {
      const float z = ah * (t_fb[d] + dt_bias[h * Dh + d]);
      t_g[d] = exp(a.lower * sigmoid_f(z));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 4. delta rule on this simdgroup's DVS value rows
    float gk[4], kk[4], qq[4];
#pragma unroll
    for (int k = 0; k < 4; k++) { gk[k] = t_g[4 * lane + k]; kk[k] = t_k[4 * lane + k]; qq[k] = t_q[4 * lane + k]; }
#pragma unroll
    for (int j = 0; j < DVS; j++) {
      const int dv = (int)sg * DVS + j;
      float kv = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) { x[j][k] *= gk[k]; kv = fma(x[j][k], kk[k], kv); }
      kv = simd_sum(kv);
      const float delta = (t_v[dv] - kv) * beta;
      float o = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) { x[j][k] = fma(kk[k], delta, x[j][k]); o = fma(x[j][k], qq[k], o); }
      o = simd_sum(o);
      if (lane == 0) t_y[dv] = float(bfloat(o));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // 5. output RMSNorm x sigmoid(g_b)
    if (sg == 0) {
      float ss = 0.f;
#pragma unroll
      for (int k = 0; k < 4; k++) { const float v = t_y[4 * lane + k]; ss = fma(v, v, ss); }
      ss = simd_sum(ss);
      if (lane == 0) t_rn = rsqrt(ss / 128.f + a.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float rn = t_rn;
    for (int d = (int)tid; d < Dh; d += NT)
      yn[(size_t)r * C + h * Dh + d] = bfloat(float(onw[d]) * (t_y[d] * rn) * sigmoid_f(t_gb[d]));
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // conv tail <- the raw inputs of the last 3 positions (each thread rewrites only the channels it read)
  for (int t = (int)tid; t < 3 * Dh; t += NT) {
    const int p = t / Dh, d = t % Dh, ch = p * C + h * Dh + d, end = q.p0 + q.n;
    bfloat nv[3];
    for (int j = 0; j < 3; j++) {
      const int pp = end - 3 + j;
      nv[j] = pp < 0 ? bfloat(0.f) : pp >= q.p0 ? P[(size_t)(q.r0 + pp - q.p0) * a.PS + ch]
                                                : tail[((size_t)q.slot * 3 + (pp - (q.p0 - 3))) * 3 * C + ch];
    }
    for (int j = 0; j < 3; j++) tail[((size_t)q.slot * 3 + j) * 3 * C + ch] = nv[j];
  }
#pragma unroll
  for (int j = 0; j < DVS; j++)
    *(device float4*)(S + (size_t)(sg * DVS + j) * Dh + 4 * lane) = float4(x[j][0], x[j][1], x[j][2], x[j][3]);
}

#define KS(FB, NS)                                                                                                  \
  template [[host_name("kda_step" #FB "_n" #NS)]] kernel void kda_step<FB, NS>(                                    \
      device const bfloat*, device const bfloat*, device bfloat*, device const uchar*, device const bfloat*,        \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,    \
      device const float*, device const bfloat*, device float*, device const G5Seq*, device bfloat*,                \
      constant KdaArgs&, uint2, uint, uint, uint);
KS(4, 8) KS(4, 16) KS(4, 32) KS(8, 8) KS(8, 16) KS(8, 32)
