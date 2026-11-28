// Strict-math copies of the Qwen MoE four-launch row kernels (lane exactspec, 28 Nov 2026), for ROW_INV (exact
// preset, MoE targets): the source text of kernels/moe/moe.metal's router16 / router8 / moe_topk / moe_plan / moe_gu2 /
// moe_gu2f / moe_dn2 / moe_dn2b, unchanged except for the x prefix, built with "${EXACT[@]}" (no fast math, no FP
// contraction). Under fast math the one-row (moe_gu2f, router8 t1) and multi-row (moe_gu2 t2..t8, router8 t2..t8)
// instantiations of the same expressions round differently (IDEAS #32 / #68), so a verify row never reproduced its
// decode row. Here every instantiation evaluates each row's expression in source order, so a row's bits do not depend
// on how many rows share the launch. Generated from moe.metal: keep the two in step when the fast kernels change.
#include <metal_stdlib>
using namespace metal;

// ---- Three-launch MoE for decode-sized steps (MOE_V2; Qwen35::encode_moe) ----
// 8 consecutive affine weights (row bytes w, column k, BITS 4 or 8, xr = flip mask) dotted with x[0..8).
template <int BITS, typename XP>
inline float xmoe_dot8(device const uchar* w, int k, XP x, int xr, thread float& sx) {
  float q = 0, s = 0;
  if (BITS == 8) {
    const uint2 u = *(device const uint2*)(w + k) ^ uint2(uint(xr) * 0x01010101u);
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const float a = x[i], b = x[4 + i];
      q += float((u.x >> (8 * i)) & 0xffu) * a + float((u.y >> (8 * i)) & 0xffu) * b;
      s += a + b;
    }
  } else {
    const uint u = *(device const uint*)(w + k / 2) ^ (uint(xr & 15) * 0x11111111u);
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float a = x[i];
      q += float((u >> (4 * i)) & 15u) * a;
      s += a;
    }
  }
  sx = s;
  return q;
}

// 16 consecutive affine weights at column k of row w (bytes; BITS 4 or 8, xr = flip mask) dotted with x[0..16).
template <int BITS>
inline float xmoe_dot16(device const uchar* w, int k, thread const float* x, int xr) {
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
template <typename P>
inline float xld16(P p, thread float* x) {
  float s = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) { x[i] = p[i]; s += x[i]; }
  return s;
}

// Launch 1: router logits from a bf16 matrix W [N, K] (experts + the shared gate row) for T <= 8 rows at once (the
// weights read once): y float [T, N]. Two simdgroups per output row (halves of K). grid: threadgroups ceil(N / 4).
struct RouterArgs { int N, K, T; };
kernel void xmoe_router16(device const bfloat* x [[buffer(0)]], device const bfloat* W [[buffer(1)]],
                         device float* y [[buffer(2)]], constant RouterArgs& p [[buffer(3)]],
                         uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float part[8][8];
  const int n = tg * 4 + sg / 2, hk = sg & 1, K2 = p.K / 2;
  float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  if (n < p.N) {
    device const bfloat* w = W + (size_t)n * p.K + hk * K2;
    for (int k = lane * 4; k < K2; k += 128) {
      const float w0 = w[k], w1 = w[k + 1], w2 = w[k + 2], w3 = w[k + 3];
      for (int t = 0; t < p.T; t++) {
        device const bfloat* xr = x + (size_t)t * p.K + hk * K2 + k;
        acc[t] += w0 * float(xr[0]) + w1 * float(xr[1]) + w2 * float(xr[2]) + w3 * float(xr[3]);
      }
    }
  }
  for (int t = 0; t < p.T; t++) {
    const float v = simd_sum(acc[t]);
    if (lane == 0) part[sg][t] = v;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (hk == 0 && lane < (uint)p.T && n < p.N) y[(size_t)lane * p.N + n] = part[sg][lane] + part[sg + 1][lane];
}

// Softmax over E logits (fp32) and the top-k in descending order, renormalised: one simdgroup (as moe_route).
// E <= 512. Register form (fn-decode 22 Nov): every loop over the lane's 16 slots is unrolled with the runtime bound
// (per) as a predicate and the cleared slot chosen by predicate, so v[] stays in registers (the old runtime trip count
// and v[who / 32] = -1 kept it in stack memory: ~10 us of every call). Same comparisons, order and arithmetic as
// before: identical picks and weights. rounds < k makes only picks 0 .. rounds - 1 (the same as a full run's first
// rounds) and leaves the weights unnormalised.
inline void xmoe_topk(device const float* l, int E, int k, uint lane, thread int* idx, thread float* wt, int rounds = -1) {
  constexpr int MAXV = 16;
  if (rounds < 0) rounds = k;
  float v[MAXV];
  const int per = (E + 31) / 32;
  float mx = -INFINITY;
#pragma unroll
  for (int i = 0; i < MAXV; i++) {
    const int c = i * 32 + lane;
    v[i] = i < per && c < E ? l[c] : -INFINITY;
    if (i < per) mx = max(mx, v[i]);
  }
  mx = simd_max(mx);
  float sum = 0;
#pragma unroll
  for (int i = 0; i < MAXV; i++)
    if (i < per) { v[i] = exp(v[i] - mx); sum += v[i]; }
  sum = simd_sum(sum);
  float tot = 0;
  for (int j = 0; j < rounds; j++) {
    float best = -1;
    int bi = 0;
#pragma unroll
    for (int i = 0; i < MAXV; i++)
      if (i < per && v[i] > best) { best = v[i]; bi = i * 32 + lane; }
    const float m = simd_max(best);
    const int who = simd_min(best == m ? bi : 1 << 30);
    const bool mine = (who & 31) == (int)lane;
#pragma unroll
    for (int i = 0; i < MAXV; i++)
      if (mine && i == who / 32) v[i] = -1;
    idx[j] = who;
    wt[j] = m / sum;
    tot += m / sum;
  }
  if (rounds == k)
    for (int j = 0; j < k; j++) wt[j] /= tot;
}

// Launch 2a (xmoe_plan, one threadgroup): routing of every row (simdgroup t: softmax + top-k of row t from the router
// logits) and the step's unique routed experts in pick order: idx / weights / shared gate per row for launch 3, and
// plan = [nuniq, uexp[T * k], upick[T * k][8]] (upick: row t's pick index j of unique expert u, or -1).
// With dedup = 0 every pick is its own unique slot. T <= 8, k <= 16, E <= 512.
struct MoePlanArgs { int E, k, stride, T, dedup; };
kernel void xmoe_plan(device const float* rlog [[buffer(0)]], device int* ridx [[buffer(1)]],
                     device float* rw [[buffer(2)]], device float* rsg [[buffer(3)]], device int* plan [[buffer(4)]],
                     constant MoePlanArgs& p [[buffer(5)]], uint tid [[thread_index_in_threadgroup]],
                     uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int tidx[8 * 16];
  threadgroup short mark[512];
  const int T = p.T, kk = p.k, NU = T * kk;
  for (int i = tid; i < p.E; i += 256) mark[i] = -1;
  device int* upick = plan + 1 + NU;
  for (int i = tid; i < NU * 8; i += 256) upick[i] = -1;
  if ((int)sg < T) {
    int idx[16];
    float wt[16];
    device const float* l = rlog + (size_t)sg * p.stride;
    xmoe_topk(l, p.E, kk, lane, idx, wt);
    if (lane == 0) {
      for (int j = 0; j < kk; j++) {
        tidx[sg * kk + j] = idx[j];
        ridx[sg * kk + j] = idx[j];
        rw[sg * kk + j] = wt[j];
      }
      rsg[sg] = 1.f / (1.f + exp(-l[p.E]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (tid != 0) return;
  int c = 0;
  for (int q = 0; q < NU; q++) {
    const int e = tidx[q];
    int u;
    if (!p.dedup) u = c++;
    else if (mark[e] < 0) { mark[e] = short(c); u = c++; }
    else u = mark[e];
    plan[1 + u] = e;
    upick[u * 8 + q / kk] = q % kk;
  }
  plan[0] = c;
}


// Launch 2b: the gate/up SwiGLU of every pick, each unique expert's weights read once for every row that picked it.
// Slots (grid y): [0, T * k) the plan's unique experts (threadgroups past the unique count exit), [T * k, T * k + T)
// the shared expert of row y - T * k. Output columns n = tg.x * 8 + simdgroup: act[(t * (k + 1) + j) * I + n] =
// bf16(silu(bf16(gate))) * bf16(up) (as moe_qmv + moe_silu_mul / gemm + silu_mul; j = k: the shared expert).
// Routed gate|up: MoeW [E][2I][K] (EB bits, unflipped); shared: QLinear [2I][K] (SB bits, xr).
// grid: threadgroups (I / 8, T * k + T), 256 threads.
struct MoeGuArgs { int k, I, K, xr, T; };
template <int EB, int SB, int TM>  // TM: rows the per-row arrays hold (T <= TM; compile-time so they stay in registers)
kernel void xmoe_gu2(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                    device const uchar* EW [[buffer(2)]], device const bfloat* ES [[buffer(3)]],
                    device const bfloat* EBi [[buffer(4)]], device const uchar* SW [[buffer(5)]],
                    device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                    device bfloat* act [[buffer(8)]], constant MoeGuArgs& p [[buffer(9)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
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
      const float sx = xld16(xr + k, xv);
      ag += float(SS[rg * G + k / 64]) * xmoe_dot16<SB>(wg, k, xv, p.xr) + float(SBi[rg * G + k / 64]) * sx;
      au += float(SS[ru * G + k / 64]) * xmoe_dot16<SB>(wu, k, xv, p.xr) + float(SBi[ru * G + k / 64]) * sx;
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
  device const uchar* wg = EW + rg * K * EB / 8;
  device const uchar* wu = EW + ru * K * EB / 8;
  if (TM == 1) {  // one row (decode): no per-row bookkeeping
    const int t = 0, j = upick[0];
    device const bfloat* xr = x + (size_t)t * K;
    float ag = 0, au = 0;
    for (int k = lane * 16; k < K; k += 512) {
      float xv[16];
      const float sx = xld16(xr + k, xv);
      ag += float(ES[rg * G + k / 64]) * xmoe_dot16<EB>(wg, k, xv, 0) + float(EBi[rg * G + k / 64]) * sx;
      au += float(ES[ru * G + k / 64]) * xmoe_dot16<EB>(wu, k, xv, 0) + float(EBi[ru * G + k / 64]) * sx;
    }
    ag = simd_sum(ag);
    au = simd_sum(au);
    if (lane == 0) {
      const float g = float(bfloat(ag)), uu = float(bfloat(au));
      act[((size_t)t * (kk + 1) + j) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
    }
    return;
  }
  int pick[TM];
#pragma unroll
  for (int t = 0; t < TM; t++) pick[t] = t < T ? upick[t] : -1;
  float ag[TM], au[TM];
#pragma unroll
  for (int t = 0; t < TM; t++) ag[t] = au[t] = 0;
  for (int k = lane * 16; k < K; k += 512) {
    const float sg_ = ES[rg * G + k / 64], bg_ = EBi[rg * G + k / 64];
    const float su_ = ES[ru * G + k / 64], bu_ = EBi[ru * G + k / 64];
    const uint2 a = *(device const uint2*)(wg + k / 2), b = *(device const uint2*)(wu + k / 2);  // weights once
#pragma unroll
    for (int t = 0; t < TM; t++) {  // every row that picked this expert
      if (pick[t] < 0) continue;
      float xv[16];
      const float sx = xld16(x + (size_t)t * K + k, xv);
      float dg = 0, du = 0;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        dg += float((a.x >> (4 * i)) & 15u) * xv[i] + float((a.y >> (4 * i)) & 15u) * xv[8 + i];
        du += float((b.x >> (4 * i)) & 15u) * xv[i] + float((b.y >> (4 * i)) & 15u) * xv[8 + i];
      }
      ag[t] += sg_ * dg + bg_ * sx;
      au[t] += su_ * du + bu_ * sx;
    }
  }
#pragma unroll
  for (int t = 0; t < TM; t++) {
    if (pick[t] < 0) continue;
    const float g = float(bfloat(simd_sum(ag[t]))), uu = float(bfloat(simd_sum(au[t])));
    if (lane == 0) act[((size_t)t * (kk + 1) + pick[t]) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
  }
}
template [[host_name("xmoe_gu2_4_8_t1")]] kernel void xmoe_gu2<4, 8, 1>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_8_t2")]] kernel void xmoe_gu2<4, 8, 2>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_8_t4")]] kernel void xmoe_gu2<4, 8, 4>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_8_t8")]] kernel void xmoe_gu2<4, 8, 8>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_4_t1")]] kernel void xmoe_gu2<4, 4, 1>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_4_t2")]] kernel void xmoe_gu2<4, 4, 2>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_4_t4")]] kernel void xmoe_gu2<4, 4, 4>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);
template [[host_name("xmoe_gu2_4_4_t8")]] kernel void xmoe_gu2<4, 4, 8>(device const bfloat*,
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuArgs&, uint2, uint, uint);

// Launch 3: out[t, h] = bf16(sum_j w[t, j] * bf16(<down_e(j)[h], act_j>) + sg[t] * bf16(<shared_down[h], act_k>))
// (moe_qmv + moe_combine with assign; x += for !assign). One simdgroup per h; its four 8-lane groups take slots
// j = group, group + 4, ... (j = k: the shared expert), 16 columns per lane per 128-column block (I % 128 == 0).
// Routed down: MoeW [E][H][I] (EB bits); shared down: QLinear [H][I] (SB bits, xr). (One slot after another per
// simdgroup with the activations staged in threadgroup memory was ~2x slower at 4 rows.)
// grid: threadgroups (H / 8, T), 256 threads.
struct MoeDnArgs { int k, I, H, xr, assign; };
template <int EB, int SB>
kernel void xmoe_dn2(device const bfloat* act [[buffer(0)]], device const int* ridx [[buffer(1)]],
                    device const float* rw [[buffer(2)]], device const float* rsg [[buffer(3)]],
                    device const uchar* EW [[buffer(4)]], device const bfloat* ES [[buffer(5)]],
                    device const bfloat* EBi [[buffer(6)]], device const uchar* SW [[buffer(7)]],
                    device const bfloat* SS [[buffer(8)]], device const bfloat* SBi [[buffer(9)]],
                    device bfloat* out [[buffer(10)]], constant MoeDnArgs& p [[buffer(11)]],
                    uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                    uint lane [[thread_index_in_simdgroup]]) {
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
      device const uchar* w = EW + r * I * EB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = xld16(xj + k, xv);
        d += float(ES[r * G + k / 64]) * xmoe_dot16<EB>(w, k, xv, 0) + float(EBi[r * G + k / 64]) * sx;
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * SB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = xld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * xmoe_dot16<SB>(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    acc += (j < p.k ? rw[t * p.k + j] : rsg[t]) * float(bfloat(d));
  }
  // groups' sums (every lane of a group holds the same value)
  acc += simd_shuffle_xor(acc, 8);
  acc += simd_shuffle_xor(acc, 16);
  if (lane == 0) {
    device bfloat& o = out[(size_t)t * H + h];
    o = p.assign ? bfloat(acc) : bfloat(float(o) + float(bfloat(acc)));
  }
}
template [[host_name("xmoe_dn2_4_8")]] kernel void xmoe_dn2<4, 8>(device const bfloat*, device const int*,
    device const float*, device const float*, device const uchar*, device const bfloat*, device const bfloat*,
    device const uchar*, device const bfloat*, device const bfloat*, device bfloat*, constant MoeDnArgs&, uint2, uint,
    uint);
template [[host_name("xmoe_dn2_4_4")]] kernel void xmoe_dn2<4, 4>(device const bfloat*, device const int*,
    device const float*, device const float*, device const uchar*, device const bfloat*, device const bfloat*,
    device const uchar*, device const bfloat*, device const bfloat*, device bfloat*, constant MoeDnArgs&, uint2, uint,
    uint);

// ---- One-row gate/up with the routing folded in (fn-decode, 21 Nov 2026; oMLX's routed decode shape) ----
// moe_gu2r without the plan launch: every simdgroup runs xmoe_topk on the router logits (fp32, the same code as
// xmoe_plan, so the same picks and weights) and takes pick u = tg.y; slot k is the shared expert. Threadgroup (0, 0)
// writes ridx / rw / rsg for the down launch. T == 1 only. grid: (I / (8 * RPS), k + 1), 256 threads.
struct MoeFoldArgs { int k, I, K, xr, T, E, stride; };
template <int EB, int SB, int RPS>
kernel void xmoe_gu2f(device const bfloat* x [[buffer(0)]], device const float* rlog [[buffer(1)]],
                     device const uchar* EW [[buffer(2)]], device const bfloat* ES [[buffer(3)]],
                     device const bfloat* EBi [[buffer(4)]], device const uchar* SW [[buffer(5)]],
                     device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                     device bfloat* act [[buffer(8)]], constant MoeFoldArgs& p [[buffer(9)]],
                     device int* ridx [[buffer(10)]], device float* rw [[buffer(11)]], device float* rsg [[buffer(12)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                     uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, kk = p.k, I = p.I, K = p.K, G = K / 64;
  const int n0 = (tg.x * 8 + sg) * RPS;
  const bool shared = u >= kk;
  threadgroup int te;
  if (sg == 0 && (!shared || tg.x == 0)) {  // one simdgroup per threadgroup routes (xmoe_topk, fp32)
    int idx[16];
    float wt[16];
    // pick u needs only rounds 0 .. u; threadgroup (0, 0) writes every pick and weight for the down launch
    xmoe_topk(rlog, p.E, kk, lane, idx, wt, tg.x == 0 && tg.y == 0 ? kk : shared ? 0 : u + 1);
    if (lane == 0) te = shared ? 0 : idx[u];
    if (tg.x == 0 && tg.y == 0 && lane == 0) {
      for (int j = 0; j < kk; j++) { ridx[j] = idx[j]; rw[j] = wt[j]; }
      rsg[0] = 1.f / (1.f + exp(-rlog[p.E]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  const int e = shared ? 0 : te;
  if (n0 >= I) return;
  device const uchar* W = shared ? SW : EW;
  device const bfloat* Sc = shared ? SS : ES;
  device const bfloat* Bi = shared ? SBi : EBi;
  const size_t base = shared ? 0 : (size_t)e * 2 * I;
  const int j = shared ? kk : u;
  float ag[RPS], au[RPS];
#pragma unroll
  for (int r = 0; r < RPS; r++) ag[r] = au[r] = 0;
  for (int k = lane * 16; k < K; k += 512) {
    float xv[16];
    const float sx = xld16(x + k, xv);
#pragma unroll
    for (int r = 0; r < RPS; r++) {
      const size_t rg = base + n0 + r, ru = rg + I;
      if (shared) {
        ag[r] += float(Sc[rg * G + k / 64]) * xmoe_dot16<SB>(W + rg * K * SB / 8, k, xv, p.xr) + float(Bi[rg * G + k / 64]) * sx;
        au[r] += float(Sc[ru * G + k / 64]) * xmoe_dot16<SB>(W + ru * K * SB / 8, k, xv, p.xr) + float(Bi[ru * G + k / 64]) * sx;
      } else {
        ag[r] += float(Sc[rg * G + k / 64]) * xmoe_dot16<EB>(W + rg * K * EB / 8, k, xv, 0) + float(Bi[rg * G + k / 64]) * sx;
        au[r] += float(Sc[ru * G + k / 64]) * xmoe_dot16<EB>(W + ru * K * EB / 8, k, xv, 0) + float(Bi[ru * G + k / 64]) * sx;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < RPS; r++) {
    const float sg2 = simd_sum(ag[r]), su2 = simd_sum(au[r]);
    if (lane == 0) {
      const float g = float(bfloat(sg2)), uu = float(bfloat(su2));
      act[(size_t)j * I + n0 + r] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
    }
  }
}
#define MGUF(EB, SB, RPS) template [[host_name("xmoe_gu2f_" #EB "_" #SB "_r" #RPS)]] kernel void xmoe_gu2f<EB, SB, RPS>( \
    device const bfloat*, device const float*, device const uchar*, device const bfloat*, device const bfloat*,            \
    device const uchar*, device const bfloat*, device const bfloat*, device bfloat*, constant MoeFoldArgs&, device int*,    \
    device float*, device float*, uint2, uint, uint);
MGUF(4, 8, 1) MGUF(4, 8, 2) MGUF(4, 8, 4) MGUF(4, 4, 1) MGUF(4, 4, 2) MGUF(4, 4, 4)



// Router logits from the 35B-A3B's 8-bit router (MoeW [1][N][K], group 64, unflipped; the shared gate is row N - 1)
// for T <= TM rows, the weights read once: y float [T, N]. One simdgroup per output row, 16 columns per lane per
// 512-column step; each row's sum is formed the same way whatever T (TM only bounds the rows), so verify rows route
// as single-row decode does. grid: threadgroups ceil(N / 8), 256 threads.
template <int TM>
kernel void xmoe_router8(device const bfloat* x [[buffer(0)]], device const uchar* W [[buffer(1)]],
                        device const bfloat* S [[buffer(2)]], device const bfloat* B [[buffer(3)]],
                        device float* y [[buffer(4)]], constant RouterArgs& p [[buffer(5)]],
                        uint tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  const int n = tg * 8 + sg, K = p.K, G = K / 64;
  if (n >= p.N) return;
  device const uchar* w = W + (size_t)n * K;
  float acc[TM];
#pragma unroll
  for (int t = 0; t < TM; t++) acc[t] = 0;
  for (int k = lane * 16; k < K; k += 512) {
    const float s = S[(size_t)n * G + k / 64], b = B[(size_t)n * G + k / 64];
    const uint4 u = *(device const uint4*)(w + k);
    const uint v[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
    for (int t = 0; t < TM; t++) {
      if (t >= p.T) break;
      float xv[16];
      const float sx = xld16(x + (size_t)t * K + k, xv);
      float q = 0;
#pragma unroll
      for (int j = 0; j < 4; j++)
#pragma unroll
        for (int i = 0; i < 4; i++) q += float((v[j] >> (8 * i)) & 0xffu) * xv[4 * j + i];
      acc[t] += s * q + b * sx;
    }
  }
#pragma unroll
  for (int t = 0; t < TM; t++) {
    if (t >= p.T) break;
    const float r = simd_sum(acc[t]);
    if (lane == 0) y[(size_t)t * p.N + n] = r;
  }
}
template [[host_name("xmoe_router8_t1")]] kernel void xmoe_router8<1>(device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device float*, constant RouterArgs&, uint, uint, uint);
template [[host_name("xmoe_router8_t2")]] kernel void xmoe_router8<2>(device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device float*, constant RouterArgs&, uint, uint, uint);
template [[host_name("xmoe_router8_t4")]] kernel void xmoe_router8<4>(device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device float*, constant RouterArgs&, uint, uint, uint);
template [[host_name("xmoe_router8_t8")]] kernel void xmoe_router8<8>(device const bfloat*, device const uchar*,
    device const bfloat*, device const bfloat*, device float*, constant RouterArgs&, uint, uint, uint);




// ---- fn-decode (22 Nov): xmoe_dn2 with each threadgroup covering HB consecutive outputs of every slot (xmoe_dn2b) ----
// xmoe_dn2 gives each simdgroup one output h and all k + 1 slots: a threadgroup reads 11 scattered 8-row pieces.
// Here 8-lane group q of the threadgroup takes (slot j, output h0 + hh) pairs in order q, q + 32, ...: pair = j * HB + hh,
// so the groups read whole runs of HB consecutive rows of each slot's matrix. Every (h, j) dot is xmoe_dn2's (lanes
// sub * 16 + 128 i, the same xor reduction), and the combine reproduces xmoe_dn2's order: a_g = sum over j = g, g + 4,
// g + 8 of w_j * bf16(d_j), tot = (a_0 + a_1) + (a_2 + a_3). Any T (rows are independent), k + 1 <= 16. grid: (H / HB, T), 256 threads.
template <int EB, int SB, int HB>
kernel void xmoe_dn2b(device const bfloat* act [[buffer(0)]], device const int* ridx [[buffer(1)]],
                     device const float* rw [[buffer(2)]], device const float* rsg [[buffer(3)]],
                     device const uchar* EW [[buffer(4)]], device const bfloat* ES [[buffer(5)]],
                     device const bfloat* EBi [[buffer(6)]], device const uchar* SW [[buffer(7)]],
                     device const bfloat* SS [[buffer(8)]], device const bfloat* SBi [[buffer(9)]],
                     device bfloat* out [[buffer(10)]], constant MoeDnArgs& p [[buffer(11)]],
                     uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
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
      device const uchar* w = EW + r * I * EB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = xld16(xj + k, xv);
        d += float(ES[r * G + k / 64]) * xmoe_dot16<EB>(w, k, xv, 0) + float(EBi[r * G + k / 64]) * sx;
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * SB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = xld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * xmoe_dot16<SB>(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    if (sub == 0) dj[hh][j] = float(bfloat(d));
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  // the combine as xmoe_dn2 forms it: lane 8 g + i holds group g's sum for output hh = sg * 4 + i ... one output per
  // 8-lane group (lanes of a group agree), then the same two xor shuffles (no reassociation across a shuffle)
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
#define MDNB(EB, SB, HB) template [[host_name("xmoe_dn2b_" #EB "_" #SB "_h" #HB)]] kernel void xmoe_dn2b<EB, SB, HB>( \
    device const bfloat*, device const int*, device const float*, device const float*, device const uchar*,          \
    device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,     \
    device bfloat*, constant MoeDnArgs&, uint2, uint);
MDNB(4, 8, 8) MDNB(4, 8, 16) MDNB(4, 8, 32) MDNB(4, 4, 8) MDNB(4, 4, 16) MDNB(4, 4, 32)

// ---- ROW_INV unique-expert path for 2..64-row steps (exactspec, 28 Nov 2026) ----
// The chunked four-launch path re-read every routed expert once per 8-row chunk (gate/up) and once per row (down:
// moe_dn2b reads each row's picks alone), 2.4x a 64-row verify step. Here every unique routed expert of the step is read
// once for all the rows that picked it, and each row's sums keep moe_gu2f / moe_dn2b's expressions and order (this file
// is strict), so a row's bits equal its one-row decode (fold + xmoe_dn2b) whatever rows share the step.
// Plan (xmoe_planu), NM = T * k: plan[0] = unique count nu; plan[1 + u] = expert of slot u (pick order);
// plan[1 + NM + u] = start of slot u's entries, plan[1 + NM + nu] = T * k; entries at plan[2 + 2 NM + i] = row << 8 | pick,
// rows ascending within a slot.
struct MoePlanUArgs { int E, k, stride, T, NM; };
kernel void xmoe_planu(device const float* rlog [[buffer(0)]], device int* ridx [[buffer(1)]],
                       device float* rw [[buffer(2)]], device float* rsg [[buffer(3)]], device int* plan [[buffer(4)]],
                       constant MoePlanUArgs& p [[buffer(5)]], uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  threadgroup int tidx[64 * 16];
  threadgroup short mark[512];
  threadgroup int cnt[64 * 16];
  const int T = p.T, kk = p.k, NQ = T * kk, NM = p.NM;
  for (int i = tid; i < p.E; i += 1024) mark[i] = -1;
  for (int t = sg; t < T; t += 32) {  // routing of row t: xmoe_topk exactly as xmoe_plan / xmoe_gu2f
    int idx[16];
    float wt[16];
    device const float* l = rlog + (size_t)t * p.stride;
    xmoe_topk(l, p.E, kk, lane, idx, wt);
    if (lane == 0) {
      for (int j = 0; j < kk; j++) {
        tidx[t * kk + j] = idx[j];
        ridx[t * kk + j] = idx[j];
        rw[t * kk + j] = wt[j];
      }
      rsg[t] = 1.f / (1.f + exp(-l[p.E]));
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
  if (tid != 0) return;
  int nu = 0;
  for (int q = 0; q < NQ; q++) {
    const int e = tidx[q];
    if (mark[e] < 0) { mark[e] = short(nu); plan[1 + nu] = e; cnt[nu] = 0; nu++; }
    cnt[mark[e]]++;
  }
  int s = 0;
  for (int u = 0; u < nu; u++) { plan[1 + NM + u] = s; const int c = cnt[u]; cnt[u] = s; s += c; }
  plan[1 + NM + nu] = s;
  for (int q = 0; q < NQ; q++) plan[2 + 2 * NM + cnt[mark[tidx[q]]]++] = (q / kk) << 8 | (q % kk);
  plan[0] = nu;
}

// Gate/up SwiGLU: slot u < nu = unique routed expert (its entries in batches of 8 rows; the weights stay in cache), slot
// NM = the shared expert for every row. act[(t * (k + 1) + j) * I + n], each value xmoe_gu2f's expression.
// grid: threadgroups (I / 8, NM + 1), 256 threads.
struct MoeGuUArgs { int k, I, K, xr, T, NM; };
template <int EB, int SB>
kernel void xmoe_gu2u(device const bfloat* x [[buffer(0)]], device const int* plan [[buffer(1)]],
                      device const uchar* EW [[buffer(2)]], device const bfloat* ES [[buffer(3)]],
                      device const bfloat* EBi [[buffer(4)]], device const uchar* SW [[buffer(5)]],
                      device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                      device bfloat* act [[buffer(8)]], constant MoeGuUArgs& p [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  const int u = tg.y, kk = p.k, I = p.I, K = p.K, G = K / 64, NM = p.NM;
  const int n = tg.x * 8 + sg;
  if (n >= I) return;
  const bool shared = u == NM;
  if (!shared && u >= plan[0]) return;
  const int s0 = shared ? 0 : plan[1 + NM + u], cnt = shared ? p.T : plan[1 + NM + u + 1] - s0;
  device const uchar* W = shared ? SW : EW;
  device const bfloat* Sc = shared ? SS : ES;
  device const bfloat* Bi = shared ? SBi : EBi;
  const size_t rg = (shared ? 0 : (size_t)plan[1 + u] * 2 * I) + n, ru = rg + I;
  device const uchar* wg = W + rg * K * (shared ? SB : EB) / 8;
  device const uchar* wu = W + ru * K * (shared ? SB : EB) / 8;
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
      for (int i = 0; i < 8; i++) {
        if (i >= nb) break;
        float xv[16];
        const float sx = xld16(x + (size_t)row[i] * K + k, xv);
        if (shared) {
          ag[i] += float(Sc[rg * G + k / 64]) * xmoe_dot16<SB>(wg, k, xv, p.xr) + float(Bi[rg * G + k / 64]) * sx;
          au[i] += float(Sc[ru * G + k / 64]) * xmoe_dot16<SB>(wu, k, xv, p.xr) + float(Bi[ru * G + k / 64]) * sx;
        } else {
          ag[i] += float(Sc[rg * G + k / 64]) * xmoe_dot16<EB>(wg, k, xv, 0) + float(Bi[rg * G + k / 64]) * sx;
          au[i] += float(Sc[ru * G + k / 64]) * xmoe_dot16<EB>(wu, k, xv, 0) + float(Bi[ru * G + k / 64]) * sx;
        }
      }
    }
    for (int i = 0; i < 8; i++) {
      if (i >= nb) break;
      const float sg2 = simd_sum(ag[i]), su2 = simd_sum(au[i]);
      if (lane == 0) {
        const float g = float(bfloat(sg2)), uu = float(bfloat(su2));
        act[((size_t)row[i] * (kk + 1) + pk[i]) * I + n] = bfloat(float(bfloat(g / (1.f + exp(-g)))) * uu);
      }
    }
  }
}
#define MGUU(EB, SB) template [[host_name("xmoe_gu2u_" #EB "_" #SB)]] kernel void xmoe_gu2u<EB, SB>(device const bfloat*, \
    device const int*, device const uchar*, device const bfloat*, device const bfloat*, device const uchar*,                \
    device const bfloat*, device const bfloat*, device bfloat*, constant MoeGuUArgs&, uint2, uint, uint);
MGUU(4, 8) MGUU(4, 4)

// Down: each (entry, output h) dot exactly as xmoe_dn2b forms it (8-lane groups, lanes sub * 16 + 128 i, xor 4 / 2 / 1),
// stored as bf16 in dout[(t * (k + 1) + j) * H + h]; slot NM = the shared expert of every row. grid (H / HB, NM + 1), 256.
struct MoeDnUArgs { int k, I, H, xr, T, NM; };
template <int EB, int SB, int HB>
kernel void xmoe_dn2u(device const bfloat* act [[buffer(0)]], device const int* plan [[buffer(1)]],
                      device const uchar* EW [[buffer(2)]], device const bfloat* ES [[buffer(3)]],
                      device const bfloat* EBi [[buffer(4)]], device const uchar* SW [[buffer(5)]],
                      device const bfloat* SS [[buffer(6)]], device const bfloat* SBi [[buffer(7)]],
                      device bfloat* dout [[buffer(8)]], constant MoeDnUArgs& p [[buffer(9)]],
                      uint2 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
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
      const size_t r = (size_t)e * H + h;
      device const uchar* w = EW + r * I * EB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = xld16(xj + k, xv);
        d += float(ES[r * G + k / 64]) * xmoe_dot16<EB>(w, k, xv, 0) + float(EBi[r * G + k / 64]) * sx;
      }
    } else {
      device const uchar* w = SW + (size_t)h * I * SB / 8;
      for (int k = sub * 16; k < I; k += 128) {
        float xv[16];
        const float sx = xld16(xj + k, xv);
        d += float(SS[(size_t)h * G + k / 64]) * xmoe_dot16<SB>(w, k, xv, p.xr) + float(SBi[(size_t)h * G + k / 64]) * sx;
      }
    }
    d += simd_shuffle_xor(d, 4);
    d += simd_shuffle_xor(d, 2);
    d += simd_shuffle_xor(d, 1);
    if (sub == 0) dout[((size_t)t * (kk + 1) + j) * H + h] = bfloat(d);
  }
}
#define MDNU(EB, SB, HB) template [[host_name("xmoe_dn2u_" #EB "_" #SB "_h" #HB)]] kernel void xmoe_dn2u<EB, SB, HB>( \
    device const bfloat*, device const int*, device const uchar*, device const bfloat*, device const bfloat*,          \
    device const uchar*, device const bfloat*, device const bfloat*, device bfloat*, constant MoeDnUArgs&, uint2, uint);
MDNU(4, 8, 8) MDNU(4, 4, 8)

// Combine: xmoe_dn2b's order for one output: a_g = sum over j = g, g + 4, g + 8 (<= k) of w_j * d_j from 0, then
// (a_0 + a_1) + (a_2 + a_3) (its two xor shuffles), then the residual add or assign. grid threads (H, T).
struct MoeCombUArgs { int k, H, assign; };
kernel void xmoe_combu(device const bfloat* dout [[buffer(0)]], device const float* rw [[buffer(1)]],
                       device const float* rsg [[buffer(2)]], device bfloat* out [[buffer(3)]],
                       constant MoeCombUArgs& p [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int h = gid.x, t = gid.y, kk = p.k, H = p.H;
  if (h >= H) return;
  float a[4];
  for (int g = 0; g < 4; g++) {
    float acc = 0;
    for (int j = g; j <= kk; j += 4)
      acc += (j < kk ? rw[t * kk + j] : rsg[t]) * float(dout[((size_t)t * (kk + 1) + j) * H + h]);
    a[g] = acc;
  }
  const float acc = (a[0] + a[1]) + (a[2] + a[3]);
  device bfloat& o = out[(size_t)t * H + h];
  o = p.assign ? bfloat(acc) : bfloat(float(o) + float(bfloat(acc)));
}
