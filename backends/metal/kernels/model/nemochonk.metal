// Mistral NemoChonk (Mistral 5 Nano, mistralai/NemoChonk-Nano-95B-A7B-Preview) kernels, correctness first (lane
// nemochonk, 17 Dec 2026). References: vLLM PR #75326 (vllm/models/mistral/mistral_large5/nvidia, Mistral's own code)
// and llama.cpp PR #35028 (src/models/nemochonk.cpp). Every kernel computes in fp32; activations at the inputs and
// outputs of the bf16 linears and the MXFP4 experts are bf16; the 3 residual streams, GDP states, convolutions,
// router and attention softmax stay fp32. Compiled without fast math.
#include <metal_stdlib>
using namespace metal;
#include "models/nemochonk/args.h"

inline float sigm(float x) { return 1.f / (1.f + precise::exp(-x)); }
inline float silu(float x) { return x / (1.f + precise::exp(-x)); }
inline float softplus(float x) { return x > 20.f ? x : precise::log(1.f + precise::exp(x)); }

// Threadgroup sum over NSG simdgroups; every thread gets the total, summed in a fixed order.
template <int NSG>
inline float tg_sum(float v, threadgroup float* red, uint lane, uint sg) {
  v = simd_sum(v);
  if (lane == 0) red[sg] = v;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float t = 0;
  for (int i = 0; i < NSG; i++) t += red[i];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  return t;
}

// ---- bf16 GEMV / small GEMM (ink_mv16's arithmetic): C[m][n] = sum_k A[m][k] W[n][k]; K % 256 == 0. One simdgroup
// per output n, up to R rows per threadgroup; MODE 0 bf16 out, 2 f32 out. grid (ceil(M / R), ceil(N / 8)), 256 threads.
template <int MODE, int R>
kernel void nc_mv16(device const bfloat* A [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                    device void* Cv [[buffer(2)]], constant NcMv& p [[buffer(3)]],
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
#define NC_MV16(NAME, MODE, R)                                                                                     \
  template [[host_name(NAME)]] kernel void nc_mv16<MODE, R>(device const bfloat*, device const bfloat*, device void*, \
                                                           constant NcMv&, uint2, uint, uint);
NC_MV16("nc_mv16_m0", 0, 4)
NC_MV16("nc_mv16_m2", 2, 4)
NC_MV16("nc_mv16_r8_m0", 0, 8)
NC_MV16("nc_mv16_r8_m2", 2, 8)
NC_MV16("nc_mv16_r16_m0", 0, 16)  // 9-16 rows, one weight read (a row's sum: the same expression as R = 4 / 8)
NC_MV16("nc_mv16_r32_m0", 0, 32)  // 17-32 rows

// ---- embedding into the 3 streams: S[t][s][d] = E[tok[t]][d]
// image rows (imap[t] >= 0) take their row of imgb (the vision adapter's output) instead of the token embedding
kernel void nc_embed(device const bfloat* E [[buffer(0)]], device const int* tok [[buffer(1)]],
                     device float* S [[buffer(2)]], constant NcEmbed& a [[buffer(3)]], device const int* imap [[buffer(4)]],
                     device const bfloat* imgb [[buffer(5)]], uint2 id [[thread_position_in_grid]]) {
  const int d = id.x, t = id.y;
  if (d >= a.D || t >= a.T) return;
  const float x = imap[t] >= 0 ? float(imgb[(size_t)t * a.D + d]) : float(E[(size_t)tok[t] * a.D + d]);
  for (int s = 0; s < 3; s++) S[((size_t)t * 3 + s) * a.D + d] = x;
}

// ---- wide-residual read + RMS norm: Y[t] = w * rmsnorm(sum_s r_s S[t][s]); grid T groups x 256 threads, D <= 4096
kernel void nc_read(device const float* S [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                    device bfloat* Y [[buffer(2)]], constant NcRead& a [[buffer(3)]],
                    uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  float v[24];  // D <= 6144 (Nano 3072, Flash 5632)
  float ss = 0;
  device const float* s0 = S + (size_t)t * 3 * a.D;
  int n = 0;
  for (int d = tid; d < a.D; d += 256, n++) {
    const float x = a.r0 * s0[d] + a.r1 * s0[a.D + d] + a.r2 * s0[2 * a.D + d];
    v[n] = x;
    ss = fma(x, x, ss);
  }
  const float rs = precise::rsqrt(tg_sum<8>(ss, red, lane, sg) / a.D + a.eps);
  n = 0;
  for (int d = tid; d < a.D; d += 256, n++) Y[(size_t)t * a.D + d] = bfloat(float(w[d]) * (v[n] * rs));
}

// ---- wide-residual write: S[t][s][d] = S ret_s + w_s (U0 + U1)
kernel void nc_write(device float* S [[buffer(0)]], device const bfloat* U0 [[buffer(1)]],
                     device const bfloat* U1 [[buffer(2)]], constant NcWrite& a [[buffer(3)]],
                     uint2 id [[thread_position_in_grid]]) {
  const int d = id.x, t = id.y;
  if (d >= a.D || t >= a.T) return;
  float u = float(U0[(size_t)t * a.D + d]);
  if (a.n_upd > 1) u += float(U1[(size_t)t * a.D + d]);
  device float* s = S + (size_t)t * 3 * a.D + d;
  s[0] = fma(a.w0, u, s[0] * a.k0);
  s[a.D] = fma(a.w1, u, s[a.D] * a.k1);
  s[2 * a.D] = fma(a.w2, u, s[2 * a.D] * a.k2);
}

// ---- GDP causal short conv (kernel 4) + SiLU: out[t][c] = silu(sum_j w[c][j] x(t - 3 + j)); x(<0) from the state
kernel void nc_conv(device const bfloat* X [[buffer(0)]], device const float* st [[buffer(1)]],
                    device const float* w [[buffer(2)]], device float* Y [[buffer(3)]], constant NcConv& a [[buffer(4)]],
                    device const int4* rt [[buffer(5)]], uint2 id [[thread_position_in_grid]]) {
  const int c = id.x, t = id.y;
  if (c >= a.C || t >= a.T) return;
  const int loc = rt[t].z;
  device const float* sts = st + (size_t)rt[t].x * 3 * a.C;
  float acc = 0;
  for (int j = 0; j < 4; j++) {
    const int tl = loc - 3 + j;
    const float x = tl >= 0 ? float(X[(size_t)(t - 3 + j) * a.ld + c]) : sts[(3 + tl) * a.C + c];
    acc = fma(w[c * 4 + j], x, acc);
  }
  Y[(size_t)t * a.C + c] = silu(acc);
}
// the conv state after the step: the last 3 inputs of (state ++ rows)
// grid (C, S): per sequence (sq = {first row, rows, slot})
kernel void nc_conv_state(device const bfloat* X [[buffer(0)]], device float* st [[buffer(1)]],
                          constant NcConv& a [[buffer(2)]], device const int4* sq [[buffer(3)]],
                          uint2 id [[thread_position_in_grid]]) {
  const int c = id.x;
  if (c >= a.C) return;
  const int4 q = sq[id.y];
  device float* sts = st + (size_t)q.z * 3 * a.C;
  float n[3];
  for (int i = 0; i < 3; i++) {
    const int k = q.y + i;  // index into the 3 + n long sequence
    n[i] = k < 3 ? sts[k * a.C + c] : float(X[(size_t)(q.x + k - 3) * a.ld + c]);
  }
  for (int i = 0; i < 3; i++) sts[i * a.C + c] = n[i];
}

// ---- GDP prep: L2-normalised q [T][H][dk] and k [T][H][NH][dk] (x rsqrt(sum x^2 + 1e-6), FLA's l2norm), beta = sigmoid,
// g = -exp(A_log) softplus(decay + dt_bias). CV = conv out [T][C] (q | k | v), P = projection rows (bf16).
// grid (T, H), 128 threads (dk = 128).
kernel void nc_gdp_prep(device const float* CV [[buffer(0)]], device const bfloat* P [[buffer(1)]],
                        device const float* alog [[buffer(2)]], device const float* dtb [[buffer(3)]],
                        device float* Q [[buffer(4)]], device float* Kn [[buffer(5)]], device float* B [[buffer(6)]],
                        device float* G [[buffer(7)]], constant NcGdp& a [[buffer(8)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4];
  const int t = tg.x, h = tg.y, H = a.H, dk = a.dk, NH = a.NH;
  const int C = H * dk + H * NH * dk + H * NH * a.dv;
  device const float* row = CV + (size_t)t * C;
  {
    const float q = row[h * dk + d];
    const float n = tg_sum<4>(q * q, red, lane, sg);
    Q[((size_t)t * H + h) * dk + d] = q * precise::rsqrt(n + 1e-6f) * a.scale;
  }
  for (int j = 0; j < NH; j++) {
    const float k = row[H * dk + (h * NH + j) * dk + d];
    const float n = tg_sum<4>(k * k, red, lane, sg);
    Kn[(((size_t)t * H + h) * NH + j) * dk + d] = k * precise::rsqrt(n + 1e-6f);
  }
  device const bfloat* p = P + (size_t)t * a.ld;
  if ((int)d < NH) B[((size_t)t * H + h) * NH + d] = sigm(float(p[a.boff + h * NH + d]));
  if (d == 0) {
    float g = -precise::exp(alog[h]) * softplus(float(p[a.doff + h]) + dtb[h]);
    if (a.glo < 0) g = clamp(g, a.glo, 0.f);  // decay lower bound (Flash: -20; llama.cpp's ssm_decay_min clamp)
    G[(size_t)t * H + h] = g;
  }
}

// ---- GDP scan: per head, state St[dv][dk] (f32), per token: St *= exp(g); NH delta-rule steps
// St += beta_j (v_j - St k_j) k_j^T; o = St q (q pre-scaled). grid H groups x 256 threads: thread = (row i = tid / 4,
// quarter c = tid % 4 of the 128 key columns). dv = 64, dk = 128 fixed.
kernel void nc_gdp_scan(device const float* CV [[buffer(0)]], device const float* Q [[buffer(1)]],
                        device const float* Kn [[buffer(2)]], device const float* B [[buffer(3)]],
                        device const float* G [[buffer(4)]], device float* state [[buffer(5)]],
                        device float* O [[buffer(6)]], constant NcGdp& a [[buffer(7)]], device const int4* sq [[buffer(8)]],
                        device float* tape [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  const int h = tg.x, i = tid / 4, c = tid % 4, H = a.H, NH = a.NH, dk = 128, dv = 64;
  const int C = H * dk + H * NH * dk + H * NH * dv;
  const int4 q = sq[tg.y];
  const int r0 = q.x;
  device float* st = state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32;
  float S[32];
  for (int j = 0; j < 32; j++) S[j] = st[j];
  for (int t = q.x; t < q.x + q.y; t++) {
    const float decay = precise::exp(G[(size_t)t * H + h]);
    for (int j = 0; j < 32; j++) S[j] *= decay;
    for (int u = 0; u < NH; u++) {
      device const float* k = Kn + (((size_t)t * H + h) * NH + u) * dk + c * 32;
      float kv = 0;
      for (int j = 0; j < 32; j++) kv = fma(S[j], k[j], kv);
      kv += simd_shuffle_xor(kv, 1);
      kv += simd_shuffle_xor(kv, 2);
      const float v = CV[(size_t)t * C + H * dk + H * NH * dk + (h * NH + u) * dv + i];
      const float delta = (v - kv) * B[((size_t)t * H + h) * NH + u];
      for (int j = 0; j < 32; j++) S[j] = fma(delta, k[j], S[j]);
    }
    device const float* q = Q + ((size_t)t * H + h) * dk + c * 32;
    float o = 0;
    for (int j = 0; j < 32; j++) o = fma(S[j], q[j], o);
    o += simd_shuffle_xor(o, 1);
    o += simd_shuffle_xor(o, 2);
    if (c == 0) O[((size_t)t * H + h) * dv + i] = o;
    if (a.tape) {  // every row of the step (its global row index)
      device float* tp = tape + ((((size_t)t * H + h) * dv + i) * dk + c * 32);
      for (int j = 0; j < 32; j++) tp[j] = S[j];
    }
  }
  for (int j = 0; j < 32; j++) st[j] = S[j];
}

// ---- GDP scan, staged (NC_SCAN=1, lane ncopt 19 Dec): nc_gdp_scan's per-row arithmetic unchanged (rows are
// independent), so outputs, states and tapes are bit-identical; the 64 state rows split over RS threadgroups (grid
// (H, S, RS)) and TS tokens' k / q / v / beta / decay staged in threadgroup memory per cooperative load. k / q quarters
// padded to 33 floats.
template <int TS, int RS>
kernel void nc_gdp_scan2(device const float* CV [[buffer(0)]], device const float* Q [[buffer(1)]],
                         device const float* Kn [[buffer(2)]], device const float* B [[buffer(3)]],
                         device const float* G [[buffer(4)]], device float* state [[buffer(5)]],
                         device float* O [[buffer(6)]], constant NcGdp& a [[buffer(7)]], device const int4* sq [[buffer(8)]],
                         device float* tape [[buffer(9)]],
                         uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int R = 64 / RS, NT = 256 / RS, NHM = 4, PQ = 132;
  threadgroup float sk[TS * NHM * PQ], sqv[TS * PQ], sv[TS * NHM * R], sb[TS * NHM], sd[TS];
  const int h = tg.x, il = tid / 4, c = tid % 4, H = a.H, NH = a.NH, dk = 128, dv = 64;
  const int i = tg.z * R + il;
  const int C = H * dk + H * NH * dk + H * NH * dv;
  const int4 q = sq[tg.y];
  device float* st = state + (((size_t)q.z * H + h) * dv + i) * dk + c * 32;
  float S[32];
  for (int j = 0; j < 32; j++) S[j] = st[j];
  for (int t0 = q.x; t0 < q.x + q.y; t0 += TS) {
    const int n = min(TS, q.x + q.y - t0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int e = tid; e < n * NH * dk; e += NT) {
      const int tt = e / (NH * dk), u = (e / dk) % NH, col = e % dk;
      sk[(tt * NHM + u) * PQ + (col >> 5) * 33 + (col & 31)] = Kn[(((size_t)(t0 + tt) * H + h) * NH + u) * dk + col];
    }
    for (int e = tid; e < n * dk; e += NT) {
      const int tt = e / dk, col = e % dk;
      sqv[tt * PQ + (col >> 5) * 33 + (col & 31)] = Q[((size_t)(t0 + tt) * H + h) * dk + col];
    }
    for (int e = tid; e < n * NH * R; e += NT) {
      const int tt = e / (NH * R), u = (e / R) % NH, r = e % R;
      sv[(tt * NHM + u) * R + r] = CV[(size_t)(t0 + tt) * C + H * dk + H * NH * dk + (h * NH + u) * dv + tg.z * R + r];
    }
    for (int e = tid; e < n * NH; e += NT) sb[(e / NH) * NHM + e % NH] = B[((size_t)(t0 + e / NH) * H + h) * NH + e % NH];
    for (int e = tid; e < n; e += NT) sd[e] = precise::exp(G[(size_t)(t0 + e) * H + h]);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int tt = 0; tt < n; tt++) {
      const int t = t0 + tt;
      const float decay = sd[tt];
      for (int j = 0; j < 32; j++) S[j] *= decay;
      for (int u = 0; u < NH; u++) {
        threadgroup const float* k = sk + (tt * NHM + u) * PQ + c * 33;
        float kv = 0;
        for (int j = 0; j < 32; j++) kv = fma(S[j], k[j], kv);
        kv += simd_shuffle_xor(kv, 1);
        kv += simd_shuffle_xor(kv, 2);
        const float v = sv[(tt * NHM + u) * R + il];
        const float delta = (v - kv) * sb[tt * NHM + u];
        for (int j = 0; j < 32; j++) S[j] = fma(delta, k[j], S[j]);
      }
      threadgroup const float* qp = sqv + tt * PQ + c * 33;
      float o = 0;
      for (int j = 0; j < 32; j++) o = fma(S[j], qp[j], o);
      o += simd_shuffle_xor(o, 1);
      o += simd_shuffle_xor(o, 2);
      if (c == 0) O[((size_t)t * H + h) * dv + i] = o;
      if (a.tape) {
        device float* tp = tape + ((((size_t)t * H + h) * dv + i) * dk + c * 32);
        for (int j = 0; j < 32; j++) tp[j] = S[j];
      }
    }
  }
  for (int j = 0; j < 32; j++) st[j] = S[j];
}
#define NC_SCAN2(RS) template [[host_name("nc_gdp_scan2_" #RS)]] kernel void nc_gdp_scan2<8, RS>(device const float*, \
  device const float*, device const float*, device const float*, device const float*, device float*, device float*, \
  constant NcGdp&, device const int4*, device float*, uint3, uint);
NC_SCAN2(1) NC_SCAN2(2) NC_SCAN2(4) NC_SCAN2(8)

// ---- GDP output: y = rmsnorm_per_head(o * silu(z)) * w (Mamba2 gated norm, norm after gate). grid (T, H), 64 threads
kernel void nc_gdp_out(device const float* O [[buffer(0)]], device const bfloat* P [[buffer(1)]],
                       device const bfloat* w [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant NcGdp& a [[buffer(4)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint i [[thread_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[2];
  const int t = tg.x, h = tg.y, dv = a.dv;
  const float z = float(P[(size_t)t * a.ld + a.zoff + h * dv + i]);
  const float y = O[((size_t)t * a.H + h) * dv + i] * silu(z);
  const float rs = precise::rsqrt(tg_sum<2>(y * y, red, lane, sg) / dv + a.eps);
  Y[(size_t)t * a.H * dv + h * dv + i] = bfloat(float(w[h * dv + i]) * (y * rs));
}

// ---- attention: store the step's K / V rows into the layer's cache [pos][Dh] bf16
// Q8 (KV8, `fast`): int8 K / V with one f32 scale per (slot, position) each (absmax / 127; 1 KV head). grid T x Dh (256)
template <int Q8>
kernel void nc_kv_store(device const bfloat* X [[buffer(0)]], device void* kc [[buffer(1)]],
                        device void* vc [[buffer(2)]], constant NcKv& a [[buffer(3)]], device const int4* rt [[buffer(4)]],
                        device float* ks [[buffer(5)]], device float* vs [[buffer(6)]],
                        uint t [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  const size_t row = (size_t)rt[t].x * a.ctx + rt[t].y;
  const bfloat k = X[(size_t)t * a.ld + a.koff + d], v = X[(size_t)t * a.ld + a.voff + d];
  if (!Q8) {
    ((device bfloat*)kc)[row * a.Dh + d] = k;
    ((device bfloat*)vc)[row * a.Dh + d] = v;
    return;
  }
  threadgroup float rk[8], rv[8];
  const float mk = simd_max(fabs(float(k))), mv = simd_max(fabs(float(v)));
  if (lane == 0) { rk[sg] = mk; rv[sg] = mv; }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  float ak = 0, av = 0;
  for (int i = 0; i < 8; i++) { ak = max(ak, rk[i]); av = max(av, rv[i]); }
  const float sk = ak > 0 ? ak / 127.f : 1.f, sv = av > 0 ? av / 127.f : 1.f;
  ((device char*)kc)[row * a.Dh + d] = char(rint(float(k) / sk));
  ((device char*)vc)[row * a.Dh + d] = char(rint(float(v) / sv));
  if (d == 0) { ks[row] = sk; vs[row] = sv; }
}
template [[host_name("nc_kv_store")]] kernel void nc_kv_store<0>(device const bfloat*, device void*, device void*, constant NcKv&, device const int4*, device float*, device float*, uint, uint, uint, uint);
template [[host_name("nc_kv_store_q8")]] kernel void nc_kv_store<1>(device const bfloat*, device void*, device void*, constant NcKv&, device const int4*, device float*, device float*, uint, uint, uint, uint);
// KV element loads (bf16 or int8 x the position's scale)
template <int Q8> inline float kvld(device const void* base, size_t i, device const float* sc, size_t row) {
  if (Q8) return float(((device const char*)base)[i]) * sc[row];
  return float(((device const bfloat*)base)[i]);
}
// dense causal MQA (1 KV head, Dh = 256, NoPE), one sequence. grid (T, H), 256 threads: 8 simdgroups split the keys,
// a lane holds 8 dims; online softmax per simdgroup, combined in order.
template <int Q8>
kernel void nc_attn(device const bfloat* Xq [[buffer(0)]], device const void* kc0 [[buffer(1)]],
                    device const void* vc0 [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant NcAttn& a [[buffer(4)]],
                    device const int4* rt [[buffer(5)]], device const float* ks0 [[buffer(6)]], device const float* vs0 [[buffer(7)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                    uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sm[8], sl[8], sacc[8][256];
  const int t = tg.x, h = tg.y, Dh = 256, d0 = lane * 8;
  const int n = rt[t].y + 1;  // keys 0 .. pos
  const size_t base = (size_t)rt[t].x * a.ctx;  // the slot's first cache row
  float q[8];
  device const bfloat* qp = Xq + (size_t)t * a.ldq + h * Dh + d0;
  for (int j = 0; j < 8; j++) q[j] = float(qp[j]) * a.scale;
  float m = -INFINITY, l = 0, acc[8];
  for (int j = 0; j < 8; j++) acc[j] = 0;
  for (int k = sg; k < n; k += 8) {
    const size_t kr = base + k;
    float s = 0;
    for (int j = 0; j < 8; j++) s = fma(q[j], kvld<Q8>(kc0, kr * Dh + d0 + j, ks0, kr), s);
    s = simd_sum(s);
    const float mn = max(m, s), c = precise::exp(m - mn), p = precise::exp(s - mn);
    l = l * c + p;
    for (int j = 0; j < 8; j++) acc[j] = fma(p, kvld<Q8>(vc0, kr * Dh + d0 + j, vs0, kr), acc[j] * c);
    m = mn;
  }
  if (lane == 0) { sm[sg] = m; sl[sg] = l; }
  for (int j = 0; j < 8; j++) sacc[sg][d0 + j] = acc[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  float M = -INFINITY;
  for (int g = 0; g < 8; g++) M = max(M, sm[g]);
  float L = 0, o[8];
  for (int j = 0; j < 8; j++) o[j] = 0;
  for (int g = 0; g < 8; g++) {
    if (sm[g] == -INFINITY) continue;
    const float c = precise::exp(sm[g] - M);
    L += sl[g] * c;
    for (int j = 0; j < 8; j++) o[j] = fma(c, sacc[g][d0 + j], o[j]);
  }
  for (int j = 0; j < 8; j++) Y[(size_t)t * a.H * Dh + h * Dh + d0 + j] = bfloat(o[j] / L);
}

// ---- tanh-clamped squared ReLU in place on bf16 [n rows][cols] (row stride ld): c = clamp tanh(x / clamp);
// RND: c rounded to bf16 before relu^2 (the routed experts' torch path); else f32 throughout (the Triton kernel of
// the dense FFN and shared expert).
template <int RND>
kernel void nc_relu2(device bfloat* X [[buffer(0)]], constant NcAct& a [[buffer(1)]], uint2 id [[thread_position_in_grid]]) {
  const int c = id.x, r = id.y;
  if (c >= a.cols || r >= a.n) return;
  device bfloat* p = X + (size_t)r * a.ld + c;
  float v = a.clamp * precise::tanh(float(*p) / a.clamp);
  if (RND) v = float(bfloat(v));
  v = max(v, 0.f);
  *p = bfloat(v * v);
}
template [[host_name("nc_relu2_f")]] kernel void nc_relu2<0>(device bfloat*, constant NcAct&, uint2);
template [[host_name("nc_relu2_r")]] kernel void nc_relu2<1>(device bfloat*, constant NcAct&, uint2);

// ---- router: scores = sigmoid(logits); top-K by score + bias (ties: lower index); weights = scores / sum x scale.
// grid T groups x E (512) threads.
kernel void nc_topk(device const float* L [[buffer(0)]], device const float* bias [[buffer(1)]],
                    device int* idx [[buffer(2)]], device float* wt [[buffer(3)]], constant NcRoute& a [[buffer(4)]],
                    uint t [[threadgroup_position_in_grid]], uint e [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float bk[16];
  threadgroup int bi[16];
  threadgroup int sel[16];
  threadgroup float sel_s[16];
  const float lg = L[(size_t)t * a.E + e];
  const float score = sigm(lg);
  float key = a.logit ? lg + bias[e] : score + bias[e];  // selection only; the weights use the unbiased score
  const int nsg = a.E / 32;
  for (int j = 0; j < a.K; j++) {
    // argmax (largest key, then lowest index) over the group
    float k = key;
    int i = (int)e;
    for (int o = 16; o > 0; o >>= 1) {
      const float k2 = simd_shuffle_xor(k, o);
      const int i2 = simd_shuffle_xor(i, o);
      if (k2 > k || (k2 == k && i2 < i)) { k = k2; i = i2; }
    }
    if (lane == 0) { bk[sg] = k; bi[sg] = i; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (e == 0) {
      float bkk = bk[0];
      int bii = bi[0];
      for (int g = 1; g < nsg; g++)
        if (bk[g] > bkk || (bk[g] == bkk && bi[g] < bii)) { bkk = bk[g]; bii = bi[g]; }
      sel[j] = bii;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if ((int)e == sel[j]) { key = -INFINITY; sel_s[j] = score; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (e == 0) {
    float sum = 0;
    for (int j = 0; j < a.K; j++) sum += sel_s[j];
    for (int j = 0; j < a.K; j++) {
      idx[(size_t)t * a.K + j] = sel[j];
      wt[(size_t)t * a.K + j] = sel_s[j] / sum * a.scale;
    }
  }
}

// ---- routed combine: r = bf16(sum_j wt[j] ye[t K + j]); out = w * rmsnorm(r) (latent L = 768). grid T x 256 threads
kernel void nc_moe_comb(device const bfloat* Ye [[buffer(0)]], device const float* wt [[buffer(1)]],
                        device const bfloat* w [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant NcComb& a [[buffer(4)]],
                        device const int* inv [[buffer(5)]], constant int& sorted [[buffer(6)]],
                        uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  float v[8];  // latent <= 2048 (Nano 768, Flash 1536)
  float ss = 0;
  int n = 0;
  for (int d = tid; d < a.L; d += 256, n++) {
    float acc = 0;
    for (int j = 0; j < a.K; j++) {
      const size_t r = sorted ? (size_t)inv[(size_t)t * a.K + j] : (size_t)t * a.K + j;  // sorted: the pair's sorted row
      acc = fma(wt[(size_t)t * a.K + j], float(Ye[r * a.L + d]), acc);
    }
    acc = float(bfloat(acc));
    v[n] = acc;
    ss = fma(acc, acc, ss);
  }
  const float rs = precise::rsqrt(tg_sum<8>(ss, red, lane, sg) / a.L + a.eps);
  n = 0;
  for (int d = tid; d < a.L; d += 256, n++) Y[(size_t)t * a.L + d] = bfloat(float(w[d]) * (v[n] * rs));
}

// ---- DSA lightning indexer (H = 4 heads x 128, NoPE). Used only when a row has more than topk keys.
// LayerNorm (weight + bias) of bf16 rows [T][D] (stride ld) -> bf16 [T][D]; grid T x 256
kernel void nc_layernorm(device const bfloat* X [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                         device const bfloat* b [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant NcLn& a [[buffer(4)]],
                         uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  device const bfloat* x = X + (size_t)t * a.ld;
  float s = 0;
  for (int d = tid; d < a.D; d += 256) s += float(x[d]);
  const float mean = tg_sum<8>(s, red, lane, sg) / a.D;
  float v = 0;
  for (int d = tid; d < a.D; d += 256) { const float c = float(x[d]) - mean; v = fma(c, c, v); }
  const float rs = precise::rsqrt(tg_sum<8>(v, red, lane, sg) / a.D + a.eps);
  for (int d = tid; d < a.D; d += 256) Y[(size_t)t * a.D + d] = bfloat((float(x[d]) - mean) * rs * float(w[d]) + float(b[d]));
}
// indexer keys: LayerNorm(128, weight + bias) of KW[t][0..127] -> ixk[pos0 + t][128] f32; grid T x 128
// Q: 0 f32 keys, 1 bf16, 2 int8 + one f32 scale per (slot, position) (absmax / 127)
template <int Q>
kernel void nc_ix_k(device const bfloat* KW [[buffer(0)]], device const bfloat* w [[buffer(1)]],
                    device const bfloat* b [[buffer(2)]], device void* K [[buffer(3)]], constant NcIx& a [[buffer(4)]],
                    device const int4* rt [[buffer(5)]], device float* KS [[buffer(6)]],
                    uint t [[threadgroup_position_in_grid]], uint d [[thread_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[4];
  const float x = float(KW[(size_t)t * a.ldk + d]);
  const float mean = tg_sum<4>(x, red, lane, sg) / 128.f;
  const float c = x - mean;
  const float rs = precise::rsqrt(tg_sum<4>(c * c, red, lane, sg) / 128.f + 1e-6f);
  const float y = c * rs * float(w[d]) + float(b[d]);
  const size_t row = (size_t)rt[t].x * a.ctx + rt[t].y;
  if (Q == 0) ((device float*)K)[row * 128 + d] = y;
  else if (Q == 1) ((device bfloat*)K)[row * 128 + d] = bfloat(y);
  else {
    threadgroup float rm[4];
    const float m = simd_max(fabs(y));
    if (lane == 0) rm[sg] = m;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float am = max(max(rm[0], rm[1]), max(rm[2], rm[3]));
    const float sc = am > 0 ? am / 127.f : 1.f;
    ((device char*)K)[row * 128 + d] = char(rint(y / sc));
    if (d == 0) KS[row] = sc;
  }
}
// scores[t][s] = sum_h wscale KW[t][128 + h] relu(q_h . k_s), s < pos0 + t + 1; grid (ceil(n_max / 8), T) x 256:
// one simdgroup per key, a lane holds 4 dims of each head
template <int QK>
kernel void nc_ix_score(device const bfloat* Q [[buffer(0)]], device const bfloat* KW [[buffer(1)]],
                        device const void* K [[buffer(2)]], device float* Sc [[buffer(3)]], constant NcIx& a [[buffer(4)]],
                        device const int4* rt [[buffer(5)]], device const float* KS [[buffer(6)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  const int t = tg.y, s = tg.x * 8 + sg, n = rt[t].y + 1;
  if (s >= n) return;
  const size_t kr = (size_t)rt[t].x * a.ctx + s;
  float4 kv;
  if (QK == 0) { device const float* k = (device const float*)K + kr * 128 + lane * 4; kv = float4(k[0], k[1], k[2], k[3]); }
  else if (QK == 1) { device const bfloat* k = (device const bfloat*)K + kr * 128 + lane * 4; kv = float4(float(k[0]), float(k[1]), float(k[2]), float(k[3])); }
  else { device const char* k = (device const char*)K + kr * 128 + lane * 4; kv = float4(float(k[0]), float(k[1]), float(k[2]), float(k[3])) * KS[kr]; }
  float score = 0;
  for (int h = 0; h < a.nh; h++) {
    device const bfloat* q = Q + (size_t)t * a.ldq + h * 128 + lane * 4;
    const float d = simd_sum(dot(float4(float(q[0]), float(q[1]), float(q[2]), float(q[3])), kv));
    score = fma(float(KW[(size_t)t * a.ldk + 128 + h]) * a.wscale, max(d, 0.f), score);
  }
  if (lane == 0) Sc[(size_t)t * a.ctx + s] = score;
}
inline uint ord_key(float f) { const uint u = as_type<uint>(f); return (u & 0x80000000u) ? ~u : (u | 0x80000000u); }
// per row: the topk keys with the largest scores (ties: lower key first), listed in ascending key order; rows with
// n <= topk list every key. grid T x 1024
kernel void nc_ix_topk(device const float* Sc [[buffer(0)]], device int* idx [[buffer(1)]], device int* cnt [[buffer(2)]],
                       constant NcSel& a [[buffer(3)]], device const int4* rt [[buffer(4)]], uint t [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup uint red[32];
  threadgroup uint scan_gt[1024], scan_eq[1024];
  const int n = rt[t].y + 1;
  device int* out = idx + (size_t)t * a.topk;
  if (n <= a.topk) {
    for (int s = tid; s < n; s += 1024) out[s] = s;
    if (tid == 0) cnt[t] = n;
    return;
  }
  device const float* sc = Sc + (size_t)t * a.ctx;
  // the largest threshold th with count(key >= th) >= topk, bit by bit from the top
  uint th = 0;
  for (int bit = 31; bit >= 0; bit--) {
    const uint cand = th | (1u << bit);
    uint c = 0;
    for (int s = tid; s < n; s += 1024) c += ord_key(sc[s]) >= cand;
    c = simd_sum(c);
    if (lane == 0) red[sg] = c;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint tot = 0;
    for (int i = 0; i < 32; i++) tot += red[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tot >= (uint)a.topk) th = cand;
  }
  // contiguous key ranges per thread; selected = key > th, plus the first (topk - #gt) keys == th in key order
  const int chunk = (n + 1023) / 1024, s0 = tid * chunk, s1 = min(n, s0 + chunk);
  uint gt = 0, eq = 0;
  for (int s = s0; s < s1; s++) { const uint k = ord_key(sc[s]); gt += k > th; eq += k == th; }
  scan_gt[tid] = gt; scan_eq[tid] = eq;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (tid == 0) {
    uint g = 0, e = 0;
    for (int i = 0; i < 1024; i++) { const uint a1 = scan_gt[i], b1 = scan_eq[i]; scan_gt[i] = g; scan_eq[i] = e; g += a1; e += b1; }
    red[0] = g;  // total > th
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const uint need_eq = (uint)a.topk - red[0];
  uint g = scan_gt[tid], e = scan_eq[tid];
  // output position of a selected key = (# selected keys before it) = gt before + min(eq before, need_eq)
  for (int s = s0; s < s1; s++) {
    const uint k = ord_key(sc[s]);
    if (k > th) { out[g + min(e, need_eq)] = s; g++; }
    else if (k == th) { if (e < need_eq) out[g + e] = s; e++; }
  }
  if (tid == 0) cnt[t] = a.topk;
}
// sparse MQA over the selected keys (nc_attn's arithmetic over the key list); grid (T, H) x 256
template <int Q8>
kernel void nc_attn_sel(device const bfloat* Xq [[buffer(0)]], device const void* kc0 [[buffer(1)]],
                        device const void* vc0 [[buffer(2)]], device bfloat* Y [[buffer(3)]], constant NcAttn& a [[buffer(4)]],
                        device const int* idx [[buffer(5)]], device const int* cnt [[buffer(6)]], constant int& topk [[buffer(7)]],
                        device const int4* rt [[buffer(8)]], device const float* ks0 [[buffer(9)]], device const float* vs0 [[buffer(10)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]],
                        uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float sm[8], sl[8], sacc[8][256];
  const int t = tg.x, h = tg.y, Dh = 256, d0 = lane * 8;
  const size_t base = (size_t)rt[t].x * a.ctx;  // the slot's first cache row
  const int n = cnt[t];
  device const int* list = idx + (size_t)t * topk;
  float q[8];
  device const bfloat* qp = Xq + (size_t)t * a.ldq + h * Dh + d0;
  for (int j = 0; j < 8; j++) q[j] = float(qp[j]) * a.scale;
  float m = -INFINITY, l = 0, acc[8];
  for (int j = 0; j < 8; j++) acc[j] = 0;
  for (int i = sg; i < n; i += 8) {
    const int k = list[i];
    const size_t kr = base + k;
    float s = 0;
    for (int j = 0; j < 8; j++) s = fma(q[j], kvld<Q8>(kc0, kr * Dh + d0 + j, ks0, kr), s);
    s = simd_sum(s);
    const float mn = max(m, s), c = precise::exp(m - mn), p = precise::exp(s - mn);
    l = l * c + p;
    for (int j = 0; j < 8; j++) acc[j] = fma(p, kvld<Q8>(vc0, kr * Dh + d0 + j, vs0, kr), acc[j] * c);
    m = mn;
  }
  if (lane == 0) { sm[sg] = m; sl[sg] = l; }
  for (int j = 0; j < 8; j++) sacc[sg][d0 + j] = acc[j];
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg != 0) return;
  float M = -INFINITY;
  for (int g = 0; g < 8; g++) M = max(M, sm[g]);
  float L = 0, o[8];
  for (int j = 0; j < 8; j++) o[j] = 0;
  for (int g = 0; g < 8; g++) {
    if (sm[g] == -INFINITY) continue;
    const float c = precise::exp(sm[g] - M);
    L += sl[g] * c;
    for (int j = 0; j < 8; j++) o[j] = fma(c, sacc[g][d0 + j], o[j]);
  }
  for (int j = 0; j < 8; j++) Y[(size_t)t * a.H * Dh + h * Dh + d0 + j] = bfloat(o[j] / L);
}

// rows of a bf16 [T][D] buffer -> contiguous [n][D] (the logits rows); grid (D, n)
kernel void nc_gather_rows(device const bfloat* X [[buffer(0)]], device const int* rows [[buffer(1)]],
                           device bfloat* Y [[buffer(2)]], constant int& D [[buffer(3)]], uint2 id [[thread_position_in_grid]]) {
  if ((int)id.x >= D) return;
  Y[(size_t)id.y * D + id.x] = X[(size_t)rows[id.y] * D + id.x];
}

// ---- speculative verify (single sequence = the step's first): the conv tail after each row i of sequence 0,
// tape_c [i][3][C], from the old state and the step's rows (run before nc_conv_state updates the state). grid (C, n)
// every row t of the step: its sequence's conv tail after it, tp [t][3][C] (rt: slot, position, index in sequence)
kernel void nc_conv_tape(device const bfloat* X [[buffer(0)]], device const float* st [[buffer(1)]],
                         device float* tp [[buffer(2)]], constant NcConv& a [[buffer(3)]], device const int4* rt [[buffer(4)]],
                         uint2 id [[thread_position_in_grid]]) {
  const int c = id.x, t = id.y;
  if (c >= a.C || t >= a.T) return;
  const int i = rt[t].z, r0 = t - i;
  device const float* sts = st + (size_t)rt[t].x * 3 * a.C;
  for (int j = 0; j < 3; j++) {
    const int m = i + 1 + j;  // index into old state (3) ++ the sequence's rows
    tp[((size_t)t * 3 + j) * a.C + c] = m < 3 ? sts[m * a.C + c] : float(X[(size_t)(r0 + m - 3) * a.ld + c]);
  }
}
kernel void nc_copy_f(device const float* X [[buffer(0)]], device float* Y [[buffer(1)]], constant uint& n [[buffer(2)]],
                      uint i [[thread_position_in_grid]]) {
  if (i < n) Y[i] = X[i];
}
// ---- MTP drafter helpers. RMS norm (weight) of rows -> bf16 Y[t * ldy + d]; source: SRC 0 = bf16 X (stride ldx),
// 1 = f32 X (stride ldx), 2 = the embedding row of token tok[t] (bf16 table, stride D). grid T x 256
template <int SRC>
kernel void nc_rms(device const void* Xv [[buffer(0)]], device const bfloat* w [[buffer(1)]], device bfloat* Y [[buffer(2)]],
                   constant NcRms& a [[buffer(3)]], device const int* tok [[buffer(4)]],
                   uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                   uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  float v[24];  // D <= 6144
  float ss = 0;
  int n = 0;
  for (int d = tid; d < a.D; d += 256, n++) {
    float x;
    if (SRC == 0) x = float(((device const bfloat*)Xv)[(size_t)t * a.ldx + d]);
    else if (SRC == 1) x = ((device const float*)Xv)[(size_t)t * a.ldx + d];
    else x = float(((device const bfloat*)Xv)[(size_t)tok[t] * a.D + d]);
    v[n] = x;
    ss = fma(x, x, ss);
  }
  const float rs = precise::rsqrt(tg_sum<8>(ss, red, lane, sg) / a.D + a.eps);
  n = 0;
  for (int d = tid; d < a.D; d += 256, n++) Y[(size_t)t * a.ldy + d] = bfloat(float(w[d]) * (v[n] * rs));
}
template [[host_name("nc_rms_b")]] kernel void nc_rms<0>(device const void*, device const bfloat*, device bfloat*, constant NcRms&, device const int*, uint, uint, uint, uint);
template [[host_name("nc_rms_f")]] kernel void nc_rms<1>(device const void*, device const bfloat*, device bfloat*, constant NcRms&, device const int*, uint, uint, uint, uint);
template [[host_name("nc_rms_e")]] kernel void nc_rms<2>(device const void*, device const bfloat*, device bfloat*, constant NcRms&, device const int*, uint, uint, uint, uint);
// R (f32 [n]) = (add ? R : 0) + U0 + (n_upd > 1 ? U1 : 0)
kernel void nc_resid(device float* R [[buffer(0)]], device const bfloat* U0 [[buffer(1)]], device const bfloat* U1 [[buffer(2)]],
                     constant int4& a [[buffer(3)]], uint i [[thread_position_in_grid]]) {
  if ((int)i >= a.x) return;
  float u = float(U0[i]);
  if (a.z > 1) u += float(U1[i]);
  R[i] = a.y ? R[i] + u : u;
}

template [[host_name("nc_attn")]] kernel void nc_attn<0>(device const bfloat*, device const void*, device const void*, device bfloat*, constant NcAttn&, device const int4*, device const float*, device const float*, uint2, uint, uint);
template [[host_name("nc_attn_q8")]] kernel void nc_attn<1>(device const bfloat*, device const void*, device const void*, device bfloat*, constant NcAttn&, device const int4*, device const float*, device const float*, uint2, uint, uint);
template [[host_name("nc_attn_sel")]] kernel void nc_attn_sel<0>(device const bfloat*, device const void*, device const void*, device bfloat*, constant NcAttn&, device const int*, device const int*, constant int&, device const int4*, device const float*, device const float*, uint2, uint, uint);
template [[host_name("nc_attn_sel_q8")]] kernel void nc_attn_sel<1>(device const bfloat*, device const void*, device const void*, device bfloat*, constant NcAttn&, device const int*, device const int*, constant int&, device const int4*, device const float*, device const float*, uint2, uint, uint);

#define NC_IXK(N, Q) template [[host_name(N)]] kernel void nc_ix_k<Q>(device const bfloat*, device const bfloat*, device const bfloat*, device void*, constant NcIx&, device const int4*, device float*, uint, uint, uint, uint);
NC_IXK("nc_ix_k", 0) NC_IXK("nc_ix_k_b16", 1) NC_IXK("nc_ix_k_q8", 2)
#define NC_IXS(N, Q) template [[host_name(N)]] kernel void nc_ix_score<Q>(device const bfloat*, device const bfloat*, device const void*, device float*, constant NcIx&, device const int4*, device const float*, uint2, uint, uint);
NC_IXS("nc_ix_score", 0) NC_IXS("nc_ix_score_b16", 1) NC_IXS("nc_ix_score_q8", 2)

// ---- fused write + reads (lane nemochonk, exact class): S[s] = S[s] k_s + w_s (U0 + U1), then Y1 = rmsnorm(sum_s a_s
// S[s]) x w1 and (nread 2) Y2 likewise with b / w2. One threadgroup of 256 per row, d = tid + 256 i as nc_read.
kernel void nc_wread(device float* S [[buffer(0)]], device const bfloat* U0 [[buffer(1)]], device const bfloat* U1 [[buffer(2)]],
                     device const bfloat* W1 [[buffer(3)]], device bfloat* Y1 [[buffer(4)]], device const bfloat* W2 [[buffer(5)]],
                     device bfloat* Y2 [[buffer(6)]], constant NcWR& a [[buffer(7)]],
                     uint t [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float red[8];
  float v1[24], v2[24];
  float ss1 = 0, ss2 = 0;
  device float* s0 = S + (size_t)t * 3 * a.D;
  int n = 0;
  for (int d = tid; d < a.D; d += 256, n++) {
    float u = float(U0[(size_t)t * a.D + d]);
    if (a.n_upd > 1) u += float(U1[(size_t)t * a.D + d]);
    s0[d] = fma(a.w0, u, s0[d] * a.k0);
    s0[a.D + d] = fma(a.w1, u, s0[a.D + d] * a.k1);
    s0[2 * a.D + d] = fma(a.w2, u, s0[2 * a.D + d] * a.k2);
    const float x = a.a0 * s0[d] + a.a1 * s0[a.D + d] + a.a2 * s0[2 * a.D + d];
    v1[n] = x;
    ss1 = fma(x, x, ss1);
    if (a.nread > 1) {
      const float y = a.b0 * s0[d] + a.b1 * s0[a.D + d] + a.b2 * s0[2 * a.D + d];
      v2[n] = y;
      ss2 = fma(y, y, ss2);
    }
  }
  const float rs1 = precise::rsqrt(tg_sum<8>(ss1, red, lane, sg) / a.D + a.eps);
  float rs2 = 0;
  if (a.nread > 1) rs2 = precise::rsqrt(tg_sum<8>(ss2, red, lane, sg) / a.D + a.eps);
  n = 0;
  for (int d = tid; d < a.D; d += 256, n++) {
    Y1[(size_t)t * a.D + d] = bfloat(float(W1[d]) * (v1[n] * rs1));
    if (a.nread > 1) Y2[(size_t)t * a.D + d] = bfloat(float(W2[d]) * (v2[n] * rs2));
  }
}
// the ds_xqmv plan of ONE row (its K experts are distinct: K groups of one pair), without ds_xplan_par's
// threadgroup pass; per pair the expert GEMV arithmetic does not depend on the plan. grid 1 x K
kernel void nc_plan1(device const int* idx [[buffer(0)]], device int* plan [[buffer(1)]], constant int& K [[buffer(2)]],
                     uint g [[thread_position_in_grid]]) {
  if ((int)g >= K) return;
  if (g == 0) plan[0] = K;
  plan[1 + 2 * g] = idx[g];
  plan[2 + 2 * g] = 1;
  plan[1 + 2 * K + 8 * g] = g;  // maxg = K, group stride 8 (XMR)
}
// ---- experiment (DVFS): one threadgroup spinning ~n iterations, to keep the GPU busy from a second queue
kernel void nc_spin(device float* x [[buffer(0)]], constant int& n [[buffer(1)]], uint tid [[thread_position_in_grid]]) {
  float a = x[tid];
  for (int i = 0; i < n; i++) a = fma(a, 1.0000001f, 1e-7f);
  x[tid] = a;
}
