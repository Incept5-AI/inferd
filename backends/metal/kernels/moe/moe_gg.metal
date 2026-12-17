// GGUF_NATIVE (gap-gguf lane, 12 Dec 2026; ops decision D5a): the decode-sized MoE launches (moe_gu2 / moe_dn2 in
// moe.metal) with the routed experts read in their stored GGUF blocks instead of MLX affine group 64.
// Block layouts: ggml's (MIT, (c) the ggml authors; see NOTICE), as src/formats/gguf.h decodes them on the host
// (checked float for float against gguf-py by tools/gguf_test.py); these kernels decode the same bytes the same way.
// Per type, 16 consecutive values at column k (k % 16 == 0) of a row are dotted with x[0..16) in fp32:
//   Q8_0   32-value blocks of 34 B: f16 d, int8 q[32]                              w = d * q
//   Q4_K   256-value blocks of 144 B: f16 d, f16 dmin, 12 B of 6-bit (scale, min) for 8 sub-blocks of 32, q4[128]
//                                                                                w = (d * sc) * q - (dmin * m)
//   Q5_K   176 B: Q4_K's header, qh[32] (the fifth bits), q4[128]                 w = (d * sc) * q - (dmin * m)
//   Q6_K   210 B: ql[128], qh[64], int8 scales[16] (sub-blocks of 16), f16 d     w = (d * sc) * (q - 32)
//   IQ4_XS 136 B: f16 d, u16 scales_h, u8 scales_l[4], q4[128] into kIQ4NL       w = (d * (ls - 32)) * kIQ4NL[q]
// So for a run of 16 values sharing one (scale, min): sum_i w_i x_i = A * sum_i q_i x_i - B * sum_i x_i, with A and B
// formed exactly as the host dequantiser forms them. The sums are fp32 in another order than a dequantise-then-dot, so
// the results are the file's numbers to fp32 rounding, not bit-identical to any other engine.
// Host side: Qwen35::encode_moe_gg (src/models/qwen35/moe_qwen.h). Correctness check: build/gguf_gg_test.
#include <metal_stdlib>
using namespace metal;

#include "gguf_dec.h"

template <int ET>
inline float gg_apply16(thread const GG16& d, thread const float* x, float sx) {
  float s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) s += float(d.q[i]) * x[i];
  if (ET == 12 || ET == 13) return d.a * s - d.b * sx;
  return d.a * s;
}
template <int ET>
inline float gg_dot16(device const uchar* row, int k, thread const float* x, float sx, threadgroup const float* tq,
                      device const float* s2 = nullptr) {
  GG16 d;
  gg_dec16<ET>(row, k, d, tq, s2);
  return gg_apply16<ET>(d, x, sx);
}

// The shared expert stays MLX affine (group 64, SB = 4 or 8 bits, xr = flip mask): moe.metal's moe_dot16 / ld16.
template <int BITS>
inline float gg_aff16(device const uchar* w, int k, thread const float* x, int xr) {
  float q = 0;
  if (BITS == 8) {
    const uint4 u = *(device const uint4*)(w + k) ^ uint4(uint(xr) * 0x01010101u);
    const uint v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int j = 0; j < 4; j++)
#pragma unroll
      for (int i = 0; i < 4; i++) q += float((v[j] >> (8 * i)) & 0xffu) * x[4 * j + i];
  } else {
    const uint2 u = *(device const uint2*)(w + k / 2) ^ uint2(uint(xr & 15) * 0x11111111u);
#pragma unroll
    for (int i = 0; i < 8; i++) q += float((u.x >> (4 * i)) & 15u) * x[i] + float((u.y >> (4 * i)) & 15u) * x[8 + i];
  }
  return q;
}
inline float gg_ld16(device const bfloat* p, thread float* x) {
  float s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) { x[i] = p[i]; s += x[i]; }
  return s;
}

// Gate/up SwiGLU of every unique routed expert of the plan (moe_plan) and of the shared expert, as moe_gu2:
// act[(t * (k + 1) + j) * I + n] = bf16(float(bf16(silu(bf16(gate)))) * bf16(up)). Routed gate|up: [E][2I] rows of rb
// bytes (native blocks, type ET); shared: QLinear [2I][K] (SB bits, xr). K % 512 == 0.
// grid: threadgroups (I / 8, T * k + T), 256 threads.
struct MoeGgGuArgs { int k, I, K, xr, T, rb; };
template <int ET, int SB, int TM>
kernel void moe_gg_gu(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                      device const uchar* EW [[buffer(2)]], device const float* S [[buffer(3)]], device const uchar* SW [[buffer(5)]],
                      device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                      device bfloat* act [[buffer(8)]], constant MoeGgGuArgs& p [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, sg * 32 + lane);
  const int u = tg.y, T = p.T, kk = p.k, NU = T * kk, I = p.I, K = p.K, G = K / 64;
  const int n = tg.x * 8 + sg;
  if (n >= I) return;
  if (u >= NU) {  // the shared expert of row t
    const int t = u - NU;
    device const bfloat* xr = x + (size_t)t * K;
    const size_t rg = n, ru = n + I;
    device const uchar* wg = SW + rg * K * SB / 8;
    device const uchar* wu = SW + ru * K * SB / 8;
    float ag = 0, au = 0;
    for (int k = lane * 16; k < K; k += 512) {
      float xv[16];
      const float sx = gg_ld16(xr + k, xv);
      ag += float(SS[rg * G + k / 64]) * gg_aff16<SB>(wg, k, xv, p.xr) + float(SBi[rg * G + k / 64]) * sx;
      au += float(SS[ru * G + k / 64]) * gg_aff16<SB>(wu, k, xv, p.xr) + float(SBi[ru * G + k / 64]) * sx;
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0) {
      const float g = float(bfloat(ag)), uu = float(bfloat(au));
      act[((size_t)t * (kk + 1) + kk) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
    }
    return;
  }
  if (u >= plan[0]) return;
  const int e = plan[1 + u];
  device const int* upick = plan + 1 + NU + u * 8;
  const size_t rg = (size_t)e * 2 * I + n, ru = rg + I;
  device const uchar* wg = EW + rg * (size_t)p.rb;
  device const uchar* wu = EW + ru * (size_t)p.rb;
  device const float* s2g = nv_s2<ET>(S, rg);  // ET 101's table entries (nullptr otherwise)
  device const float* s2u = nv_s2<ET>(S, ru);
  int pick[TM];
#pragma unroll
  for (int t = 0; t < TM; t++) pick[t] = t < T ? upick[t] : -1;
  float ag[TM], au[TM];
#pragma unroll
  for (int t = 0; t < TM; t++) ag[t] = au[t] = 0;
  for (int k = lane * 16; k < K; k += 512) {
    GG16 dg, du;  // the weights decoded once for every row that picked this expert
    gg_dec16<ET>(wg, k, dg, tq, s2g);
    gg_dec16<ET>(wu, k, du, tq, s2u);
#pragma unroll
    for (int t = 0; t < TM; t++) {
      if (pick[t] < 0) continue;
      float xv[16];
      const float sx = gg_ld16(x + (size_t)t * K + k, xv);
      ag[t] += gg_apply16<ET>(dg, xv, sx);
      au[t] += gg_apply16<ET>(du, xv, sx);
    }
  }
#pragma unroll
  for (int t = 0; t < TM; t++) {
    if (pick[t] < 0) continue;
    const float g = float(bfloat(simd_sum(ag[t]))), uu = float(bfloat(simd_sum(au[t])));
    if (lane == 0) act[((size_t)t * (kk + 1) + pick[t]) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
  }
}

// Down + combine, as moe_dn2: out[t, h] = bf16(sum_j w[t, j] * bf16(<down_e(j)[h], act_j>) + sg[t] *
// bf16(<shared_down[h], act_k>)) (assign), or out += that. Routed down: [E][H] rows of rb bytes (native, ET); shared
// down: QLinear [H][I] (SB bits, xr). I % 128 == 0. grid: threadgroups (H / 8, T), 256 threads.
struct MoeGgDnArgs { int k, I, H, xr, assign, rb; };
template <int ET, int SB>
kernel void moe_gg_dn(device const bfloat* act [[buffer(0)]], device const int* ridx [[buffer(1)]],
                      device const float* rw [[buffer(2)]], device const float* rsg [[buffer(3)]],
                      device const uchar* EW [[buffer(4)]], device const float* S [[buffer(5)]], device const uchar* SW [[buffer(7)]],
                      device const bfloat* SS [[buffer(8)]], device const bfloat* SBi [[buffer(9)]],
                      device bfloat* out [[buffer(10)]], constant MoeGgDnArgs& p [[buffer(11)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, sg * 32 + lane);
  const int t = tg.y, I = p.I, H = p.H, R = (p.k + 1) * I;
  const int h = tg.x * 8 + sg;
  if (h >= H) return;
  const int G = I / 64, grp = lane / 8, sub = lane % 8;
  device const bfloat* ar = act + (size_t)t * R;
  float acc = 0;
  for (int j = grp; j <= p.k; j += 4) {
    float d = 0;
    device const bfloat* xj = ar + j * I;
    if (j < p.k) {
      const size_t r = (size_t)ridx[t * p.k + j] * H + h;
      device const uchar* w = EW + r * (size_t)p.rb;
      device const float* s2 = nv_s2<ET>(S, r);
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = gg_ld16(xj + k, xv);
        d += gg_dot16<ET>(w, k, xv, sx, tq, s2);
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * SB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = gg_ld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * gg_aff16<SB>(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    acc += (j < p.k ? rw[t * p.k + j] : rsg[t]) * float(bfloat(d));
  }
  acc += simd_shuffle_xor(acc, 8);
  acc += simd_shuffle_xor(acc, 16);
  if (lane == 0) {
    device bfloat& o = out[(size_t)t * H + h];
    o = p.assign ? bfloat(acc) : bfloat(float(o) + float(bfloat(acc)));
  }
}

// One-row gate/up with RPS outputs per simdgroup (moe_gu2r's shape: the activations loaded once for RPS outputs). Each
// output's code is moe_gg_gu's at TM = 1 (same K order, same gg_dot16), so the bytes are identical. T == 1 only.
// grid: threadgroups (I / (8 * RPS), k + 1), 256 threads.
template <int ET, int SB, int RPS>
kernel void moe_gg_gu2r(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                        device const uchar* EW [[buffer(2)]], device const float* S [[buffer(3)]], device const uchar* SW [[buffer(5)]],
                        device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                        device bfloat* act [[buffer(8)]], constant MoeGgGuArgs& p [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, sg * 32 + lane);
  const int u = tg.y, kk = p.k, NU = kk, I = p.I, K = p.K, G = K / 64;
  const int n0 = (tg.x * 8 + sg) * RPS;
  if (n0 >= I) return;
  const bool shared = u >= NU;
  if (!shared && u >= plan[0]) return;
  const int e = shared ? 0 : plan[1 + u];
  const int j = shared ? kk : plan[1 + NU + u * 8];
  // ET 101: rows n0 .. n0 + RPS - 1 of the gate (up) part share one table entry (I % (8 RPS) == 0)
  device const float* s2g = shared ? nullptr : nv_s2<ET>(S, (size_t)e * 2 * I + n0);
  device const float* s2u = shared ? nullptr : nv_s2<ET>(S, (size_t)e * 2 * I + n0 + I);
  float ag[RPS], au[RPS];
#pragma unroll
  for (int r = 0; r < RPS; r++) ag[r] = au[r] = 0;
  for (int k = lane * 16; k < K; k += 512) {
    float xv[16];
    const float sx = gg_ld16(x + k, xv);
#pragma unroll
    for (int r = 0; r < RPS; r++) {
      if (shared) {
        const size_t rg = n0 + r, ru = rg + I;
        ag[r] += float(SS[rg * G + k / 64]) * gg_aff16<SB>(SW + rg * K * SB / 8, k, xv, p.xr) + float(SBi[rg * G + k / 64]) * sx;
        au[r] += float(SS[ru * G + k / 64]) * gg_aff16<SB>(SW + ru * K * SB / 8, k, xv, p.xr) + float(SBi[ru * G + k / 64]) * sx;
      } else {
        const size_t rg = (size_t)e * 2 * I + n0 + r, ru = rg + I;
        ag[r] += gg_dot16<ET>(EW + rg * (size_t)p.rb, k, xv, sx, tq, s2g);
        au[r] += gg_dot16<ET>(EW + ru * (size_t)p.rb, k, xv, sx, tq, s2u);
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPS; r++) {
    const float g2 = simd_sum(ag[r]), u2 = simd_sum(au[r]);
    if (lane == 0) {
      const float g = float(bfloat(g2)), uu = float(bfloat(u2));
      act[(size_t)j * I + n0 + r] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
    }
  }
}

// Down + combine with each threadgroup covering HB consecutive outputs of every slot (moe_dn2b's shape: expert rows
// read in runs). Every (h, slot) dot is moe_gg_dn's (lanes sub * 16 + 128 i, the same xor reduction, the same bf16
// rounding) and the combine reproduces moe_gg_dn's order, so the bytes are identical to moe_gg_dn. Any T, k + 1 <= 16.
// grid: threadgroups (H / HB, T), 256 threads.
template <int ET, int SB, int HB>
kernel void moe_gg_dnb(device const bfloat* act [[buffer(0)]], device const int* ridx [[buffer(1)]],
                       device const float* rw [[buffer(2)]], device const float* rsg [[buffer(3)]],
                       device const uchar* EW [[buffer(4)]], device const float* S [[buffer(5)]], device const uchar* SW [[buffer(7)]],
                       device const bfloat* SS [[buffer(8)]], device const bfloat* SBi [[buffer(9)]],
                       device bfloat* out [[buffer(10)]], constant MoeGgDnArgs& p [[buffer(11)]],
                       uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, tid);
  threadgroup float dj[HB][17];
  const int t = tg.y, I = p.I, H = p.H, R = (p.k + 1) * I, h0 = tg.x * HB;
  const int G = I / 64, q0 = tid / 8, sub = tid % 8, NP = (p.k + 1) * HB;
  device const bfloat* ar = act + (size_t)t * R;
  for (int q = q0; q < NP; q += 32) {
    const int j = q / HB, hh = q % HB, h = h0 + hh;
    device const bfloat* xj = ar + j * I;
    float d = 0;
    if (j < p.k) {
      const size_t r = (size_t)ridx[t * p.k + j] * H + h;
      device const uchar* w = EW + r * (size_t)p.rb;
      device const float* s2 = nv_s2<ET>(S, r);
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = gg_ld16(xj + k, xv);
        d += gg_dot16<ET>(w, k, xv, sx, tq, s2);
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * SB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = gg_ld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * gg_aff16<SB>(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    if (sub == 0) dj[hh][j] = float(bfloat(d));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int sg = tid / 32, lane = tid % 32, grp = lane / 8;
  for (int hh = sg; hh < HB; hh += 8) {
    float acc = 0;
    for (int j = grp; j <= p.k; j += 4) acc += (j < p.k ? rw[t * p.k + j] : rsg[t]) * dj[hh][j];
    acc += simd_shuffle_xor(acc, 8);
    acc += simd_shuffle_xor(acc, 16);
    if (lane == 0) {
      device bfloat& o = out[(size_t)t * H + h0 + hh];
      o = p.assign ? bfloat(acc) : bfloat(float(o) + float(bfloat(acc)));
    }
  }
}
#define GG_GU2R(ET, SB, RPS) template [[host_name("moe_gg_gu2r_" #ET "_" #SB "_r" #RPS)]] kernel void moe_gg_gu2r<ET, SB, RPS>( \
    device const bfloat*, device const int*, device const uchar*, device const float*, device const uchar*, device const bfloat*,                  \
    device const bfloat*, device bfloat*, constant MoeGgGuArgs&, uint2, uint, uint);
#define GG_DNB(ET, SB, HB) template [[host_name("moe_gg_dnb_" #ET "_" #SB "_h" #HB)]] kernel void moe_gg_dnb<ET, SB, HB>( \
    device const bfloat*, device const int*, device const float*, device const float*, device const uchar*,           \
    device const float*, device const uchar*, device const bfloat*, device const bfloat*, device bfloat*, constant MoeGgDnArgs&, uint2, uint);
#define GG_TUNED(ET) GG_GU2R(ET, 4, 2) GG_GU2R(ET, 8, 2) GG_GU2R(ET, 4, 4) GG_GU2R(ET, 8, 4) \
    GG_DNB(ET, 4, 8) GG_DNB(ET, 8, 8) GG_DNB(ET, 4, 16) GG_DNB(ET, 8, 16)
GG_TUNED(8)
GG_TUNED(12)
GG_TUNED(13)
GG_TUNED(14)
GG_TUNED(23)
GG_TUNED(100)
GG_TUNED(101)

// ---- Mid-size steps (GGUF_NATIVE_ROWS < T <= GGUF_NATIVE_UROWS): every unique routed expert read once ----
// The ROW_INV unique-expert launches (kernels/moe/moe_x.metal: xmoe_planu's CSR plan, xmoe_combu's combine) with the
// routed experts in their stored blocks. Plan: plan[0] = unique count nu; plan[1 + u] = expert of slot u; plan[1 + NM + u]
// = start of slot u's entries (plan[1 + NM + nu] = T * k); entries plan[2 + 2 NM + i] = row << 8 | pick.
// Gate/up: act[(t * (k + 1) + j) * I + n] as moe_gg_gu forms it (each 16-weight run decoded once for all the expert's
// rows, in batches of 8); slot NM = the shared expert of every row. grid: threadgroups (I / 8, NM + 1), 256 threads.
struct MoeGgGuUArgs { int k, I, K, xr, T, NM, rb; };
template <int ET, int SB>
kernel void moe_gg_gu2u(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                        device const uchar* EW [[buffer(2)]], device const float* S [[buffer(3)]], device const uchar* SW [[buffer(5)]],
                        device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                        device bfloat* act [[buffer(8)]], constant MoeGgGuUArgs& p [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, sg * 32 + lane);
  const int u = tg.y, kk = p.k, I = p.I, K = p.K, G = K / 64, NM = p.NM;
  const int n = tg.x * 8 + sg;
  if (n >= I) return;
  const bool shared = u == NM;
  if (!shared && u >= plan[0]) return;
  const int s0 = shared ? 0 : plan[1 + NM + u], cnt = shared ? p.T : plan[1 + NM + u + 1] - s0;
  const size_t rg = (shared ? 0 : (size_t)plan[1 + u] * 2 * I) + n, ru = rg + I;
  device const uchar* wg = shared ? SW + rg * K * SB / 8 : EW + rg * (size_t)p.rb;
  device const uchar* wu = shared ? SW + ru * K * SB / 8 : EW + ru * (size_t)p.rb;
  device const float* s2g = shared ? nullptr : nv_s2<ET>(S, rg);
  device const float* s2u = shared ? nullptr : nv_s2<ET>(S, ru);
  for (int b0 = 0; b0 < cnt; b0 += 8) {
    const int nb = min(8, cnt - b0);
    int row[8], pk[8];
    for (int i = 0; i < 8; i++) {
      const int v = i < nb ? (shared ? ((b0 + i) << 8 | kk) : plan[2 + 2 * NM + s0 + b0 + i]) : 0;
      row[i] = v >> 8;
      pk[i] = v & 255;
    }
    float ag[8], au[8];
    for (int i = 0; i < 8; i++) ag[i] = au[i] = 0;
    for (int k = lane * 16; k < K; k += 512) {
      if (shared) {
        for (int i = 0; i < 8; i++) {
          if (i >= nb) break;
          float xv[16];
          const float sx = gg_ld16(x + (size_t)row[i] * K + k, xv);
          ag[i] += float(SS[rg * G + k / 64]) * gg_aff16<SB>(wg, k, xv, p.xr) + float(SBi[rg * G + k / 64]) * sx;
          au[i] += float(SS[ru * G + k / 64]) * gg_aff16<SB>(wu, k, xv, p.xr) + float(SBi[ru * G + k / 64]) * sx;
        }
      } else {
        GG16 dg, du;  // decoded once for the batch's rows
        gg_dec16<ET>(wg, k, dg, tq, s2g);
        gg_dec16<ET>(wu, k, du, tq, s2u);
        for (int i = 0; i < 8; i++) {
          if (i >= nb) break;
          float xv[16];
          const float sx = gg_ld16(x + (size_t)row[i] * K + k, xv);
          ag[i] += gg_apply16<ET>(dg, xv, sx);
          au[i] += gg_apply16<ET>(du, xv, sx);
        }
      }
    }
    for (int i = 0; i < 8; i++) {
      if (i >= nb) break;
      const float g2 = simd_sum(ag[i]), u2 = simd_sum(au[i]);
      if (lane == 0) {
        const float g = float(bfloat(g2)), uu = float(bfloat(u2));
        act[((size_t)row[i] * (kk + 1) + pk[i]) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
      }
    }
  }
}

// Down: each (entry, output h) dot as moe_gg_dnb forms it (8-lane groups, lanes sub * 16 + 128 i, xor 4 / 2 / 1), stored
// as bf16 in dout[(t * (k + 1) + j) * H + h] for xmoe_combu; slot NM = the shared expert of every row.
// grid: threadgroups (H / HB, NM + 1), 256 threads.
struct MoeGgDnUArgs { int k, I, H, xr, T, NM, rb; };
template <int ET, int SB, int HB>
kernel void moe_gg_dn2u(device const bfloat* act [[buffer(0)]], device const int* plan [[buffer(1)]],
                        device const uchar* EW [[buffer(2)]], device const float* S [[buffer(3)]], device const uchar* SW [[buffer(5)]],
                        device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                        device bfloat* dout [[buffer(8)]], constant MoeGgDnUArgs& p [[buffer(9)]],
                        uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, tid);
  const int u = tg.y, I = p.I, H = p.H, kk = p.k, R = (kk + 1) * I, h0 = tg.x * HB, NM = p.NM;
  const int G = I / 64, q0 = tid / 8, sub = tid % 8;
  const bool shared = u == NM;
  if (!shared && u >= plan[0]) return;
  const int s0 = shared ? 0 : plan[1 + NM + u], cnt = shared ? p.T : plan[1 + NM + u + 1] - s0;
  const int e = shared ? 0 : plan[1 + u], NP = cnt * HB;
  for (int q = q0; q < NP; q += 32) {
    const int i = q / HB, hh = q % HB, h = h0 + hh;
    const int v = shared ? (i << 8 | kk) : plan[2 + 2 * NM + s0 + i];
    const int t = v >> 8, j = v & 255;
    device const bfloat* xj = act + (size_t)t * R + j * I;
    float d = 0;
    if (!shared) {
      device const uchar* w = EW + ((size_t)e * H + h) * (size_t)p.rb;
      device const float* s2 = nv_s2<ET>(S, (size_t)e * H + h);
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = gg_ld16(xj + k, xv);
        d += gg_dot16<ET>(w, k, xv, sx, tq, s2);
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * SB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = gg_ld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * gg_aff16<SB>(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    if (sub == 0) dout[((size_t)t * (kk + 1) + j) * H + h] = bfloat(d);
  }
}
#define GG_GU2U(ET, SB) template [[host_name("moe_gg_gu2u_" #ET "_" #SB)]] kernel void moe_gg_gu2u<ET, SB>( \
    device const bfloat*, device const int*, device const uchar*, device const float*, device const uchar*, device const bfloat*,  \
    device const bfloat*, device bfloat*, constant MoeGgGuUArgs&, uint2, uint, uint);
#define GG_DN2U(ET, SB) template [[host_name("moe_gg_dn2u_" #ET "_" #SB "_h8")]] kernel void moe_gg_dn2u<ET, SB, 8>( \
    device const bfloat*, device const int*, device const uchar*, device const float*, device const uchar*, device const bfloat*,          \
    device const bfloat*, device bfloat*, constant MoeGgDnUArgs&, uint2, uint);
#define GG_UNIQ(ET) GG_GU2U(ET, 4) GG_GU2U(ET, 8) GG_DN2U(ET, 4) GG_DN2U(ET, 8)
GG_UNIQ(8)
GG_UNIQ(12)
GG_UNIQ(13)
GG_UNIQ(14)
GG_UNIQ(23)
GG_UNIQ(100)
GG_UNIQ(101)

// A native GEMV for tests and tools: y[r, n] = sum_k W[n][k] * x[r][k] (float out), W [N] rows of rb bytes (ET).
// grid: threadgroups (ceil(N / 8), R), 256 threads.
struct GgMvArgs { int N, K, rb; };
template <int ET>
kernel void gg_qmv(device const bfloat* x [[buffer(0)]], device const uchar* W [[buffer(1)]], device float* y [[buffer(2)]],
                   constant GgMvArgs& p [[buffer(3)]], device const float* S [[buffer(4)]], uint2 tg [[threadgroup_position_in_grid]],
                   uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, sg * 32 + lane);
  const int n = tg.x * 8 + sg, r = tg.y;
  if (n >= p.N) return;
  device const uchar* w = W + (size_t)n * p.rb;
  device const float* s2 = nv_s2<ET>(S, n);
  device const bfloat* xr = x + (size_t)r * p.K;
  float acc = 0;
  for (int k = lane * 16; k < p.K; k += 512) {
    float xv[16];
    const float sx = gg_ld16(xr + k, xv);
    acc += gg_dot16<ET>(w, k, xv, sx, tq, s2);
  }
  acc = simd_sum(acc);
  if (lane == 0) y[(size_t)r * p.N + n] = acc;
}

#define GG_GU(ET, SB, TM) template [[host_name("moe_gg_gu_" #ET "_" #SB "_t" #TM)]] kernel void moe_gg_gu<ET, SB, TM>( \
    device const bfloat*, device const int*, device const uchar*, device const float*, device const uchar*, device const bfloat*,           \
    device const bfloat*, device bfloat*, constant MoeGgGuArgs&, uint2, uint, uint);
#define GG_DN(ET, SB) template [[host_name("moe_gg_dn_" #ET "_" #SB)]] kernel void moe_gg_dn<ET, SB>(device const bfloat*, \
    device const int*, device const float*, device const float*, device const uchar*, device const float*, device const uchar*, \
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGgDnArgs&, uint2, uint, uint);
#define GG_ALL_SB(ET, SB) GG_GU(ET, SB, 1) GG_GU(ET, SB, 2) GG_GU(ET, SB, 4) GG_GU(ET, SB, 8) GG_DN(ET, SB)
#define GG_TYPE(ET) GG_ALL_SB(ET, 4) GG_ALL_SB(ET, 8) \
    template [[host_name("gg_qmv_" #ET)]] kernel void gg_qmv<ET>(device const bfloat*, device const uchar*, device float*, \
        constant GgMvArgs&, device const float*, uint2, uint, uint);
GG_TYPE(8)
GG_TYPE(12)
GG_TYPE(13)
GG_TYPE(14)
GG_TYPE(23)
GG_TYPE(100)
GG_TYPE(101)

// ---- Steps of many rows (prefill): a gathered GEMM over expert-sorted rows (moe_sort), own code ----
// 16 consecutive weights at column k of a native row, as values: w = A * q - B, formed exactly as gg_dot16 forms them.
template <int ET>
inline void gg_deq16(device const uchar* row, int k, thread float* w, threadgroup const float* tq,
                     device const float* s2 = nullptr) {
  uchar q[16];
  if (ET == 8) {
    device const uchar* b = row + (k >> 5) * 34;
    gg_ld16s(b + 2 + (k & 31), q);
    const float d = gg_half(b);
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = d * float(as_type<char>(q[i]));
  } else if (ET == 12 || ET == 13) {
    constexpr int BB = ET == 12 ? 144 : 176, QS = ET == 12 ? 16 : 48;
    device const uchar* b = row + (k >> 8) * BB;
    const int o = k & 255, j = o >> 5, l0 = o & 31, sh = (j & 1) * 4;
    int sc, m;
    gg_scale_min_k4(b + 4, j, sc, m);
    gg_ld16a(b + QS + (j >> 1) * 32 + l0, q);
    const float dl = gg_half(b) * float(sc), ml = gg_half(b + 2) * float(m);
    if (ET == 12) {
#pragma unroll
      for (int i = 0; i < 16; i++) w[i] = dl * float((q[i] >> sh) & 15) - ml;
    } else {
      uchar h[16];
      gg_ld16a(b + 16 + l0, h);
#pragma unroll
      for (int i = 0; i < 16; i++) w[i] = dl * float(((q[i] >> sh) & 15) | (((h[i] >> j) & 1) << 4)) - ml;
    }
  } else if (ET == 14) {
    device const uchar* b = row + (k >> 8) * 210;
    const int o = k & 255, hf = o >> 7, g = (o & 127) >> 5, l0 = o & 31;
    uchar h[16];
    gg_ld16s(b + hf * 64 + (g & 1) * 32 + l0, q);
    gg_ld16s(b + 128 + hf * 32 + l0, h);
    const int nsh = (g >> 1) * 4, hsh = 2 * g;
    const float dl = gg_half(b + 208) * float(((device const char*)b)[192 + (o >> 4)]);
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = dl * float((int)(((q[i] >> nsh) & 15) | (((h[i] >> hsh) & 3) << 4)) - 32);
  } else if (ET == 100 || ET == 101) {  // NVFP4 (gguf_dec.h): w = a * q, as gg_dec16 forms them
    GG16 d;
    gg_dec16<ET>(row, k, d, tq, s2);
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = d.a * float(d.q[i]);
  } else {
    device const uchar* b = row + (k >> 8) * 136;
    const int o = k & 255, j = o >> 5, hi = (o >> 4) & 1;
    const int shw = b[2] | (b[3] << 8);
    const int ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 15) | (((shw >> (2 * j)) & 3) << 4);
    gg_ld16b(b + 8 + j * 16, q);
    const float dl = gg_half(b) * float(ls - 32);
#pragma unroll
    for (int i = 0; i < 16; i++) w[i] = dl * tq[hi ? q[i] >> 4 : q[i] & 15];
  }
}

// C[q, n] = bf16(sum_k A[q, k] * W[e(q)][n][k]) for rows q sorted by expert (offs[e] = expert e's first row, R rows in
// all). Tiles of 32 rows of one expert x 32 outputs; per 64-column K slice the weights are decoded to fp32 in
// threadgroup memory and the 4 simdgroups (2 x 2) multiply 8 x 8 fp32 fragments. N % 32 == 0, K % 64 == 0.
// grid: threadgroups (N / 32, ceil(R / 32) + min(E, R)), 128 threads (tiles past the last expert's exit).
struct GgGqmmArgs { int R, N, K, E, rb; };
// The tile list for TM-row tiles over expert-sorted rows (moe_sort's offsets): one thread, once per launch.
struct GgTilesArgs { int R, E, TM; };
kernel void gg_tiles(device const int* offs [[buffer(0)]], device int4* tiles [[buffer(1)]],
                     constant GgTilesArgs& p [[buffer(2)]], uint tid [[thread_position_in_grid]]) {
  if (tid != 0) return;
  int n = 0;
  for (int x = 0; x < p.E; x++) {
    const int s = offs[x], cnt = (x + 1 < p.E ? offs[x + 1] : p.R) - s;
    for (int r = 0; r < cnt; r += p.TM) tiles[1 + n++] = int4(x, s + r, min(p.TM, cnt - r), 0);
  }
  tiles[0] = int4(n, 0, 0, 0);
}

template <int ET>
kernel void gg_gqmm(device const bfloat* A [[buffer(0)]], device const uchar* W [[buffer(1)]],
                    device const float* S [[buffer(2)]], device const int4* tiles [[buffer(4)]], device bfloat* C [[buffer(5)]],
                    constant GgGqmmArgs& p [[buffer(6)]], uint2 tg [[threadgroup_position_in_grid]],
                    uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]]) {
  threadgroup float tq[16];
  gg_tq_init<ET>(tq, tid);
  constexpr int BM = 32, BN = 32, BK = 64, LD = BK + 4;
  threadgroup float Xs[BM * LD];
  threadgroup float Ws[BN * LD];
  threadgroup float Cs[BM * BN];
  int e, r0, nr;  // this threadgroup's (expert, row tile): gg_tiles' list (BM-row tiles)
  if (!gg_tile(tiles, tg.y, e, r0, nr)) return;
  const int n0 = tg.x * BN;
  const int lr = tid >> 2, lk = (tid & 3) * 16;  // this thread's tile row and 16-column run in a K slice
  device const uchar* wrow = W + ((size_t)e * p.N + n0 + lr) * (size_t)p.rb;
  device const float* s2 = nv_s2<ET>(S, (size_t)e * p.N + n0 + lr);
  device const bfloat* arow = A + (size_t)(r0 + min(lr, nr - 1)) * p.K;
  const int sm = (sg >> 1) * 16, sn = (sg & 1) * 16;
  simdgroup_float8x8 acc[2][2];
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.f);
  for (int k0 = 0; k0 < p.K; k0 += BK) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float w[16];
    gg_deq16<ET>(wrow, k0 + lk, w, tq, s2);
#pragma unroll
    for (int i = 0; i < 16; i++) {
      Ws[lr * LD + lk + i] = w[i];
      Xs[lr * LD + lk + i] = lr < nr ? float(arow[k0 + lk + i]) : 0.f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
    for (int kk = 0; kk < BK; kk += 8) {
      simdgroup_float8x8 a[2], b[2];
#pragma unroll
      for (int i = 0; i < 2; i++) simdgroup_load(a[i], Xs + (sm + 8 * i) * LD + kk, LD);
#pragma unroll
      for (int j = 0; j < 2; j++) simdgroup_load(b[j], Ws + (sn + 8 * j) * LD + kk, LD, ulong2(0, 0), true);
#pragma unroll
      for (int i = 0; i < 2; i++)
#pragma unroll
        for (int j = 0; j < 2; j++) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
  for (int i = 0; i < 2; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) simdgroup_store(acc[i][j], Cs + (sm + 8 * i) * BN + sn + 8 * j, BN);
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < BM * BN; i += 128) {
    const int r = i / BN, c = i % BN;
    if (r < nr) C[(size_t)(r0 + r) * p.N + n0 + c] = bfloat(Cs[i]);
  }
}
#define GG_GQMM(ET) template [[host_name("gg_gqmm_" #ET)]] kernel void gg_gqmm<ET>(device const bfloat*, device const uchar*, \
    device const float*, device const int4*, device bfloat*, constant GgGqmmArgs&, uint2, uint, uint);
GG_GQMM(8)
GG_GQMM(12)
GG_GQMM(13)
GG_GQMM(14)
GG_GQMM(23)
GG_GQMM(100)
GG_GQMM(101)
