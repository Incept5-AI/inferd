// MoE decode kernels for 1..8 rows (refactor P23 MoeOp small-M path, 02 §2.4), in TensorFold 1.3.2's shape
// (results/tf-glm5f-decode-2026-11-21 §3; design only, no TF code): three launches per MoE layer.
//   1. m1_logits: router logits for every row (each router row read once for all rows). (ROUTE, a last-threadgroup
//      route + unique-expert plan, was removed 22 Nov: unreliable on the M5 Ultra and slower; see m1_gu.)
//   2. m1_gu: gate/up + SwiGLU of every (row, pick) and of each row's shared expert, in one launch (slot = row x pick,
//      or row x shared). Each threadgroup replays its row's top-k from the logits (TF's pick form, now at every B):
//      no select or plan launch.
//   3. m1_dn: down of every (row, pick) and of the shared expert -> y [R][TOPK][DO] and ysh [R][SDO], bf16.
//   The weighted combine reads y in pick order (fixed): m1_comb_* below, or folded into the next op's prologue
//   (m1_comb_hcx_g5: GLM-5.3-Flash's combine inside the mHC expand that follows the MoE anyway).
// Weight rows: 8 bytes a lane a step (kernels/common/qdot.h), RPS rows a simdgroup, NSG simdgroups a threadgroup,
// compile-time K/N per model (the Cfg structs).
//
// Exact class: fp32 sums in a fixed order, the reference's bf16 rounding points (per model, ACT_*), lowest-index ties in
// the top-k. Bits of a row depend only on that row's inputs: batch invariant. Build with
// -fno-fast-math -ffp-contract=off (precise exp; no contraction outside the explicit fma()s).
#include "../common/qdot.h"

enum : int { SC_SIGMOID = 0, SC_SOFTMAX = 1 };  // sigmoid(l) + bias, renormalised x scale | softmax, renormalised
enum : int { ACT_DIV = 0, ACT_MUL = 1 };          // bf16(bf16(g/(1+e^-g)) * u) (GLM, Qwen) | bf16(g * sig(g) * u) (Hy4)
enum : int { WT_F32 = 0, WT_BF16 = 1, WT_Q8 = 2, WT_F32H = 3 };  // router weight type; WT_F32H: an fp32 router whose
// values are all bf16-exact, stored bf16 (half the bytes) and read in WT_F32's order: the same operands, the same bits (#67)

// Per-model shapes. KI/N: routed expert input/intermediate width; GES: rows per expert in the gate (and up) stack (N:
// separate gate and up stacks; 2N: one [E][2N][KI] stack, up = rows N..2N-1); DO: routed output width. S*: the shared
// expert (input SKI, intermediate SN, output SDO; gate and up separate buffers, or stacked by the caller's offsets).
// LS: logits per row (E, plus the shared-gate row for Qwen).
struct CfgG5P {  // GLM-5.3-Flash, pipenetwork 4-bit
  static constant constexpr int D = 4096, KI = 4096, N = 2048, GES = 2048, DO = 4096, SKI = 4096, SN = 2048, SDO = 4096;
  static constant constexpr int E = 288, TOPK = 8, LS = 288, RB = 4, SB = 4, WT = WT_F32, SCORE = SC_SIGMOID, ACTR = ACT_DIV,
                       ACTS = ACT_DIV;
  static constant constexpr bool HYEPS = false, SHGATE = false, SFLIP = false;
};
struct CfgG5J {  // GLM-5.3-Flash, Jundot oQ4e: 8-bit shared expert (Metal has no derived classes: a full copy)
  static constant constexpr int D = 4096, KI = 4096, N = 2048, GES = 2048, DO = 4096, SKI = 4096, SN = 2048, SDO = 4096;
  static constant constexpr int E = 288, TOPK = 8, LS = 288, RB = 4, SB = 8, WT = WT_F32, SCORE = SC_SIGMOID, ACTR = ACT_DIV,
                       ACTS = ACT_DIV;
  static constant constexpr bool HYEPS = false, SHGATE = false, SFLIP = false;
};
struct CfgHy4 {  // Hy4-flash: routed experts on the 1536-wide latent, shared on the full width
  static constant constexpr int D = 3072, KI = 1536, N = 1536, GES = 3072, DO = 1536, SKI = 3072, SN = 1536, SDO = 3072;
  static constant constexpr int E = 512, TOPK = 16, LS = 512, RB = 4, SB = 4, WT = WT_BF16, SCORE = SC_SIGMOID, ACTR = ACT_MUL,
                       ACTS = ACT_MUL;
  static constant constexpr bool HYEPS = true, SHGATE = false, SFLIP = false;
};
struct CfgQ35 {  // Qwen3.6-35B-A3B: 8-bit router + shared-gate row, 8-bit shared expert (stacked gate|up)
  static constant constexpr int D = 2048, KI = 2048, N = 512, GES = 1024, DO = 2048, SKI = 2048, SN = 512, SDO = 2048;
  static constant constexpr int E = 256, TOPK = 8, LS = 257, RB = 4, SB = 8, WT = WT_Q8, SCORE = SC_SOFTMAX, ACTR = ACT_DIV,
                       ACTS = ACT_DIV;
  static constant constexpr bool HYEPS = false, SHGATE = true, SFLIP = false;
};
struct CfgQ35F {  // as CfgQ35 with the shared expert flipped at load (W8A8 on)
  static constant constexpr int D = 2048, KI = 2048, N = 512, GES = 1024, DO = 2048, SKI = 2048, SN = 512, SDO = 2048;
  static constant constexpr int E = 256, TOPK = 8, LS = 257, RB = 4, SB = 8, WT = WT_Q8, SCORE = SC_SOFTMAX, ACTR = ACT_DIV,
                       ACTS = ACT_DIV;
  static constant constexpr bool HYEPS = false, SHGATE = true, SFLIP = true;
};

constant constexpr int PB = 8;  // plan rows per unique expert (B <= 8)
// plan: [0] unique count; [1, 1 + umax) unique experts (ascending id); [1 + umax + u * PB + r] row r's pick index of
// unique expert u, or -1. umax = min(E, R * TOPK).
struct M1Args { int R, umax; float scale, rlim, slim; int pad; };

template <int ACT> inline bfloat swiglu_act(float gv, float uv, float lim) {
  const float g = min(float(bfloat(gv)), lim), u = clamp(float(bfloat(uv)), -lim, lim);
  if (ACT == ACT_DIV) return bfloat(float(bfloat(g / (1.f + exp(-g)))) * u);
  const float t = g * sigmoid_f(g);
  return bfloat(t * u);
}

// ---- routing of one row (every lane gets the same picks and weights), as g5_rsel / hy_rsel / moe_topk.
template <class C>
inline void route_row(device const float* l, device const float* bias, uint lane, float scale, thread int* pick,
                      thread float* wt, thread float& sgate) {
  constexpr int PER = (C::E + 31) / 32;
  float s[PER], v[PER];
  if (C::SCORE == SC_SIGMOID) {
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int e = (int)lane + 32 * i;
      s[i] = e < C::E ? sigmoid_f(l[e]) : 0.f;
      v[i] = e < C::E ? s[i] + bias[e] : -INFINITY;
    }
    float tot = 0.f;
    #pragma unroll
    for (int k = 0; k < C::TOPK; k++) {
      float bv = -INFINITY;
      int be = 0x7fffffff;
#pragma unroll
      for (int i = 0; i < PER; i++)
        if (v[i] > bv) { bv = v[i]; be = (int)lane + 32 * i; }
      for (int off = 16; off > 0; off /= 2) {  // argmax, ties: the lowest expert index
        const float ov = simd_shuffle_xor(bv, (ushort)off);
        const int oe = simd_shuffle_xor(be, (ushort)off);
        if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
      }
      const int ii = be >> 5;
      float sv = 0.f;
#pragma unroll
      for (int i = 0; i < PER; i++)
        if (i == ii) { sv = s[i]; if ((be & 31) == (int)lane) v[i] = -INFINITY; }
      sv = simd_shuffle(sv, (ushort)(be & 31));
      pick[k] = be;
      wt[k] = sv;
      tot += sv;
    }
    const float z = C::HYEPS ? tot + 1e-20f : tot;
    #pragma unroll
    for (int k = 0; k < C::TOPK; k++) wt[k] = wt[k] / z * scale;
    sgate = 0.f;
  } else {  // softmax over E (fp32), top-k of the probabilities, renormalised (moe_topk)
    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < PER; i++) {
      const int e = (int)lane + 32 * i;
      v[i] = e < C::E ? l[e] : -INFINITY;
      mx = max(mx, v[i]);
    }
    mx = simd_max(mx);
    float sum = 0.f;
#pragma unroll
    for (int i = 0; i < PER; i++) { v[i] = exp(v[i] - mx); sum += v[i]; }
    sum = simd_sum(sum);
    float tot = 0.f;
    #pragma unroll
    for (int k = 0; k < C::TOPK; k++) {
      float best = -1.f;
      int bi = 0;
#pragma unroll
      for (int i = 0; i < PER; i++)
        if (v[i] > best) { best = v[i]; bi = i * 32 + (int)lane; }
      const float m = simd_max(best);
      const int who = simd_min(best == m ? bi : 1 << 30);
#pragma unroll
      for (int i = 0; i < PER; i++)
        if (i == (who >> 5) && (who & 31) == (int)lane) v[i] = -1.f;
      pick[k] = who;
      wt[k] = m / sum;
      tot += wt[k];
    }
    #pragma unroll
    for (int k = 0; k < C::TOPK; k++) wt[k] = wt[k] / tot;
    sgate = C::SHGATE ? sigmoid_f(l[C::E]) : 0.f;
  }
}

// ---- the same routing by a whole threadgroup (NT threads): each thread ranks its experts against all E (ties: the lower
// index first) and writes expert e to slot rank(e) < TOPK. Scores, choice values and the weight sums use the same
// expressions and orders as route_row, so the picks, weights and gate are bit-identical to it; the dependent chain is ~E
// threadgroup-memory compares instead of TOPK rounds of a shuffle butterfly. tv / ts: E floats; tw: TOPK + 1 (the
// last: the shared gate). Every thread must call it (barriers).
template <class C, int NT>
inline void route_rank(device const float* l, device const float* bias, uint tid, uint sg, uint lane, float scale,
                       threadgroup float* tv, threadgroup float* ts, threadgroup int* tp, threadgroup float* tw) {
  constexpr int PER = (C::E + 31) / 32;
  if (C::SCORE == SC_SIGMOID) {
    for (int e = (int)tid; e < C::E; e += NT) { const float sv = sigmoid_f(l[e]); ts[e] = sv; tv[e] = sv + bias[e]; }
  } else {
    if (sg == 0) {
      float mx = -INFINITY;
#pragma unroll
      for (int i = 0; i < PER; i++) { const int e = (int)lane + 32 * i; mx = max(mx, e < C::E ? l[e] : -INFINITY); }
      mx = simd_max(mx);
      if (lane == 0) tw[C::TOPK] = mx;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mx = tw[C::TOPK];
    for (int e = (int)tid; e < C::E; e += NT) { const float v = exp(l[e] - mx); tv[e] = v; ts[e] = v; }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int e = (int)tid; e < C::E; e += NT) {
    const float v = tv[e];
    int rank = 0;
    for (int j = 0; j < C::E; j += 4) {
      const float4 o = *(threadgroup const float4*)(tv + j);
      rank += (o.x > v || (o.x == v && j < e)) + (o.y > v || (o.y == v && j + 1 < e)) +
              (o.z > v || (o.z == v && j + 2 < e)) + (o.w > v || (o.w == v && j + 3 < e));
    }
    if (rank < C::TOPK) tp[rank] = e;
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
  if (sg == 0) {
    float sum = 0.f;
    if (C::SCORE == SC_SOFTMAX) {
#pragma unroll
      for (int i = 0; i < PER; i++) { const int e = (int)lane + 32 * i; sum += e < C::E ? tv[e] : 0.f; }
      sum = simd_sum(sum);
    }
    if (lane == 0) {
      float tot = 0.f;
      if (C::SCORE == SC_SIGMOID) {
#pragma unroll
        for (int k = 0; k < C::TOPK; k++) { tw[k] = ts[tp[k]]; tot += tw[k]; }
        const float z = C::HYEPS ? tot + 1e-20f : tot;
#pragma unroll
        for (int k = 0; k < C::TOPK; k++) tw[k] = tw[k] / z * scale;
      } else {
#pragma unroll
        for (int k = 0; k < C::TOPK; k++) { tw[k] = tv[tp[k]] / sum; tot += tw[k]; }
#pragma unroll
        for (int k = 0; k < C::TOPK; k++) tw[k] = tw[k] / tot;
        tw[C::TOPK] = C::SHGATE ? sigmoid_f(l[C::E]) : 0.f;
      }
    }
  }
  threadgroup_barrier(mem_flags::mem_threadgroup);
}

// Routing launch, rank form: one threadgroup (256) per row -> ridx / rw / rsg.
template <class C>
kernel void m1_route2(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                      device int* ridx [[buffer(2)]], device float* rw [[buffer(3)]], device float* rsg [[buffer(4)]],
                      constant M1Args& a [[buffer(5)]], uint r [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
  threadgroup float tv[C::E], ts[C::E], tw[C::TOPK + 1];
  threadgroup int tp[C::TOPK];
  route_rank<C, 256>(logits + (size_t)r * C::LS, bias, tid, sg, lane, a.scale, tv, ts, tp, tw);
  if ((int)tid < C::TOPK) { ridx[r * C::TOPK + tid] = tp[tid]; rw[r * C::TOPK + tid] = tw[tid]; }
  if (C::SHGATE && tid == 0) rsg[r] = tw[C::TOPK];
}

// ---- launch 1: router logits [R][LS] fp32. (The ROUTE variant, a last-threadgroup route + plan through a device
// atomic counter, was removed 22 Nov: a cross-threadgroup handoff, nondeterministic on the M5 Ultra; exact_lint, C2.)
// 256 threads = 8 simdgroups; SPLIT simdgroups per logit row (K split, partials added in order); grid ceil(LS / (8 /
// SPLIT)). ctr: one int, 0 between calls (the last threadgroup resets it).
template <class C, int WT, int SPLIT, int MAXB>
inline void logit_dot(device const bfloat* x, device const void* W, device const bfloat* WS, device const bfloat* WZ,
                      int n, int part, int R, uint lane, thread float* acc) {
  constexpr int KP = C::D / SPLIT;
  const int k0 = part * KP;
#pragma unroll
  for (int m = 0; m < MAXB; m++) acc[m] = 0.f;
  if (WT == WT_F32 || WT == WT_F32H) {
    device const float* w = (device const float*)W + (size_t)n * C::D + k0 + lane * 4;
    device const bfloat* wh = (device const bfloat*)W + (size_t)n * C::D + k0 + lane * 4;
    for (int i = 0; i < KP; i += 128) {
      const float4 wv = WT == WT_F32H ? float4(*(device const bfloat4*)(wh + i)) : *(device const float4*)(w + i);
#pragma unroll
      for (int m = 0; m < MAXB; m++) {
        if (m >= R) break;
        const bfloat4 xv = *(device const bfloat4*)(x + (size_t)m * C::D + k0 + i + lane * 4);
        float a = acc[m];
        a = fma(wv.x, float(xv.x), a); a = fma(wv.y, float(xv.y), a);
        a = fma(wv.z, float(xv.z), a); a = fma(wv.w, float(xv.w), a);
        acc[m] = a;
      }
    }
  } else if (WT == WT_BF16) {
    device const bfloat* w = (device const bfloat*)W + (size_t)n * C::D + k0 + lane * 8;
    for (int i = 0; i < KP; i += 256) {
      const bfloat4 w0 = *(device const bfloat4*)(w + i), w1 = *(device const bfloat4*)(w + i + 4);
#pragma unroll
      for (int m = 0; m < MAXB; m++) {
        if (m >= R) break;
        device const bfloat* xp = x + (size_t)m * C::D + k0 + i + lane * 8;
        const bfloat4 x0 = *(device const bfloat4*)xp, x1 = *(device const bfloat4*)(xp + 4);
        float a = acc[m];
        a = fma(float(w0.x), float(x0.x), a); a = fma(float(w0.y), float(x0.y), a);
        a = fma(float(w0.z), float(x0.z), a); a = fma(float(w0.w), float(x0.w), a);
        a = fma(float(w1.x), float(x1.x), a); a = fma(float(w1.y), float(x1.y), a);
        a = fma(float(w1.z), float(x1.z), a); a = fma(float(w1.w), float(x1.w), a);
        acc[m] = a;
      }
    }
  } else {  // 8-bit affine, 16 values (one uint4) a lane a step of 512
    constexpr int KG = C::D / 64;
    device const uchar* w = (device const uchar*)W + (size_t)n * C::D + k0 + lane * 16;
    for (int i = 0; i < KP; i += 512) {
      const uint4 u = *(device const uint4*)(w + i);
      const int gi = (k0 + i + (int)lane * 16) / 64;
      const float s = WS[(size_t)n * KG + gi], b = WZ[(size_t)n * KG + gi];
#pragma unroll
      for (int m = 0; m < MAXB; m++) {
        if (m >= R) break;
        float xt[8];
        device const bfloat* xp = x + (size_t)m * C::D + k0 + i + lane * 16;
        const float s0 = qload<8>(xp, xt);
        const float d0 = qdot<8, false>(uint2(u.x, u.y), xt);
        const float s1 = qload<8>(xp + 8, xt);
        const float d1 = qdot<8, false>(uint2(u.z, u.w), xt);
        acc[m] += qpart(s, b, d0 + d1, s0 + s1);
      }
    }
  }
}

template <class C, int SPLIT, int MAXB, int WTO = -1>  // WTO: the router's storage when it differs from C::WT (WT_F32H)
kernel void m1_logits(device const bfloat* x [[buffer(0)]], device const void* W [[buffer(1)]],
                      device const bfloat* WS [[buffer(2)]], device const bfloat* WZ [[buffer(3)]],
                      device float* logits [[buffer(4)]], device const float* bias [[buffer(5)]],
                      device int* plan [[buffer(6)]], device int* ridx [[buffer(7)]], device float* rw [[buffer(8)]],
                      device float* rsg [[buffer(9)]], device int* ctr [[buffer(10)]],  // plan..ctr: unused (bindings kept)
                      constant M1Args& a [[buffer(11)]], uint tg [[threadgroup_position_in_grid]],
                      uint ntg [[threadgroups_per_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int RPT = 8 / SPLIT;
  threadgroup float partial[8][MAXB];
  const int n = (int)tg * RPT + (int)sg / SPLIT, part = (int)sg % SPLIT;
  float acc[MAXB];
  if (n < C::LS) logit_dot<C, WTO < 0 ? C::WT : WTO, SPLIT, MAXB>(x, W, WS, WZ, n, part, a.R, lane, acc);
#pragma unroll
  for (int m = 0; m < MAXB; m++) {
    const float v = simd_sum(n < C::LS ? acc[m] : 0.f);
    if (SPLIT > 1) { if (lane == 0) partial[sg][m] = v; }
    else if (lane == 0 && n < C::LS && m < a.R) logits[(size_t)m * C::LS + n] = v;
  }
  if (SPLIT > 1) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (part == 0 && n < C::LS && (int)lane < MAXB && (int)lane < a.R) {
      float t = partial[sg][lane];
      for (int p = 1; p < SPLIT; p++) t += partial[sg + p][lane];
      logits[(size_t)lane * C::LS + n] = t;
    }
  }
}

// Members of slot z (plan mode): rows[m] / ks[m] (pick index) for m < MAXB; returns the expert (-1: nothing to do).
template <class C, int MAXB>
inline int plan_members(int z, device const int* plan, constant M1Args& a, thread int* rows, thread int* ks) {
#pragma unroll
  for (int m = 0; m < MAXB; m++) { rows[m] = -1; ks[m] = -1; }
  if (z >= plan[0]) return -1;
  const int e = plan[1 + z];
#pragma unroll
  for (int m = 0; m < MAXB; m++) {
    const int k = m < a.R ? plan[1 + a.umax + z * PB + m] : -1;
    if (k >= 0) { rows[m] = m; ks[m] = k; }
  }
  return e;
}

// ---- unique-expert slots (refactor P21, 23 Nov; 16 / 32 rows): m1_plan4 turns the routed picks ridx [R][TOPK] into
// R * TOPK slots of (expert, up to MB member picks): an expert picked by c rows gets ceil(c / MB) consecutive slots, in
// ascending expert order; the rest are empty (expert -1). m1_gu / m1_dn MODE 4 then read each slot's weights ONCE for
// its members, instead of once per pick (pick form: 128 reads for ~104 unique experts at 16 rows, 256 for ~171 at 32).
// plan4: [slot][1 + MB] ints: expert, then member pick indices r * TOPK + k (ascending) or -1. One threadgroup of 512
// threads (E <= 512, R <= 64); everything shared goes through threadgroup memory behind a barrier (no
// cross-threadgroup handoff). A member's sums are its own (dot2 / dot1 accumulate each input row separately, in the
// same order), so every row's bits equal the pick form's.
struct M1PlanArgs { int R, pad; };
template <class C, int MB>
kernel void m1_plan4(device const int* ridx [[buffer(0)]], device int* plan [[buffer(1)]],
                     constant M1PlanArgs& a [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {
  constexpr int NT = 512, MAXR = 64, W = 1 + MB;
  threadgroup int t_ns[NT];
  const int np = a.R * C::TOPK, e = (int)tid;
  int mem[MAXR], c = 0;
  if (e < C::E)
    for (int z = 0; z < np; z++)
      if (ridx[z] == e && c < MAXR) mem[c++] = z;
  t_ns[tid] = (c + MB - 1) / MB;
  threadgroup_barrier(mem_flags::mem_threadgroup);
  int base = 0, total = 0;
  for (int j = 0; j < C::E; j++) { const int n = t_ns[j]; base += j < e ? n : 0; total += n; }
  for (int q = 0; q * MB < c; q++) {
    device int* o = plan + (size_t)(base + q) * W;
    o[0] = e;
#pragma unroll
    for (int m = 0; m < MB; m++) o[1 + m] = q * MB + m < c ? mem[q * MB + m] : -1;
  }
  for (int sl = total + (int)tid; sl < np; sl += NT) plan[(size_t)sl * W] = -1;
}

// ---- launch 2: gate/up SwiGLU. Two slot modes:
// PICK (the default; TF's pick form, every B): slot z < R * TOPK is row z / TOPK's pick z % TOPK; slot R * TOPK + r is
//   row r's shared expert. Simdgroup 0 of each threadgroup replays the row's top-k from the logits (route_row) and
//   shares the expert through threadgroup memory; threadgroup (0, r * TOPK) writes row r's ridx / rw / rsg for launch 3
//   and the combine. One row per slot (MAXB 1): no plan launch, no cross-threadgroup dependency; duplicate experts across
//   rows are read once per pick (in flight together, so mostly from cache).
// plan (MAXB rows, slot = unique expert from m1_logits' route; slot umax = the shared expert for every row). The
//   last-threadgroup route it depends on is NOT reliable on the M5 Ultra (stale logits across dies, 21 Nov): kept only
//   for the record.
// grid (ceil(max(N, SN) / (NSG * RPS)), PICK ? R * (TOPK + 1) : umax + 1), NSG * 32 threads. Routed act [R][TOPK][N];
// shared acts [R][SN]. Weights unflipped except the shared expert when C::SFLIP.
// SH > 1 (PICK modes; refactor P19l): one shared-expert slot runs every row (rows m < R, at most SH) on one pass over
// the shared weights instead of R slots each reading them; dot2 accumulates each row on its own, so the bits are the
// same. grid y = R * TOPK + 1 then.
template <class C, int NSG, int RPS, int MAXB, int MODE, int SH = 1, int PF = 0>  // PF: the routed dot2's read-ahead
kernel void m1_gu(device const bfloat* x [[buffer(0)]], device const bfloat* xs [[buffer(1)]],
                  device const uchar* GW [[buffer(2)]], device const bfloat* GS [[buffer(3)]], device const bfloat* GZ [[buffer(4)]],
                  device const uchar* UW [[buffer(5)]], device const bfloat* US [[buffer(6)]], device const bfloat* UZ [[buffer(7)]],
                  device const uchar* SGW [[buffer(8)]], device const bfloat* SGS [[buffer(9)]], device const bfloat* SGZ [[buffer(10)]],
                  device const uchar* SUW [[buffer(11)]], device const bfloat* SUS [[buffer(12)]], device const bfloat* SUZ [[buffer(13)]],
                  device const float* logits [[buffer(14)]], device const float* bias [[buffer(15)]],
                  device const int* plan [[buffer(16)]], device int* ridx [[buffer(17)]], device float* rw [[buffer(18)]],
                  device float* rsg [[buffer(19)]], device bfloat* act [[buffer(20)]], device bfloat* acts [[buffer(21)]],
                  constant M1Args& a [[buffer(22)]], uint2 tg [[threadgroup_position_in_grid]],
                  uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
  constexpr bool PICK = MODE != 0;
  threadgroup int t_e;
  const int z = (int)tg.y, n0 = ((int)tg.x * NSG + (int)sg) * RPS;
  const int nrouted = PICK ? a.R * C::TOPK : a.umax;
  float ag[RPS * MAXB], au[RPS * MAXB];
  int rows[MAXB], ks[MAXB];
  if (z >= nrouted) {  // shared expert: PICK one row per slot (SH > 1: every row; SH < 0: rows of slot s), plan every row
    if (n0 >= C::SN) return;
    constexpr int SHA = SH < 0 ? -SH : SH;
    constexpr int SM = PICK && SHA > 1 ? SHA : MAXB;
    float sag[RPS * SM], sau[RPS * SM];
    int srows[SM];
    const int sb = (z - nrouted) * SHA;  // SH < 0 (hy4-scale): slot s runs rows s * |SH| .. s * |SH| + |SH| - 1
#pragma unroll
    for (int m = 0; m < SM; m++)
      srows[m] = PICK && SHA == 1 ? (m == 0 ? z - nrouted : -1)
                 : SH < 0 ? (sb + m < a.R ? sb + m : -1) : (m < a.R ? m : -1);
    constexpr int RBY = C::SKI * C::SB / 8, KG = C::SKI / 64;
    dot2<C::SB, C::SFLIP, C::SKI, RPS, SM>(xs, srows, SGW + (size_t)n0 * RBY, SGS + (size_t)n0 * KG, SGZ + (size_t)n0 * KG,
                                            SUW + (size_t)n0 * RBY, SUS + (size_t)n0 * KG, SUZ + (size_t)n0 * KG, lane, sag, sau);
#pragma unroll
    for (int j = 0; j < RPS; j++)
#pragma unroll
      for (int m = 0; m < SM; m++) {
        if (srows[m] < 0) continue;
        const float gv = simd_sum(sag[j * SM + m]), uv = simd_sum(sau[j * SM + m]);
        if (lane == 0) acts[(size_t)srows[m] * C::SN + n0 + j] = swiglu_act<C::ACTS>(gv, uv, a.slim);
      }
    return;
  }
  int e;
  threadgroup float t_v[MODE == 3 ? C::E : 1], t_s[MODE == 3 ? C::E : 1], t_w[C::TOPK + 1];
  threadgroup int t_p[C::TOPK];
  if (MODE == 3) {  // the threadgroup replays its row's routing in rank form
    const int r = z / C::TOPK, k = z % C::TOPK;
    route_rank<C, NSG * 32>(logits + (size_t)r * C::LS, bias, sg * 32 + lane, sg, lane, a.scale, t_v, t_s, t_p, t_w);
    e = t_p[k];
    if (tg.x == 0 && k == 0 && sg == 0 && lane < (uint)C::TOPK) {
      ridx[r * C::TOPK + lane] = t_p[lane];
      rw[r * C::TOPK + lane] = t_w[lane];
      if (C::SHGATE && lane == 0) rsg[r] = t_w[C::TOPK];
    }
#pragma unroll
    for (int m = 0; m < MAXB; m++) { rows[m] = m == 0 ? r : -1; ks[m] = m == 0 ? k : -1; }
  } else if (MODE == 2) {  // routed by m1_route / m1_route2
    e = ridx[z];
#pragma unroll
    for (int m = 0; m < MAXB; m++) { rows[m] = m == 0 ? z / C::TOPK : -1; ks[m] = m == 0 ? z % C::TOPK : -1; }
  } else if (MODE == 4) {  // unique-expert slots (m1_plan4): one weight read for up to MAXB member picks
    device const int* ps = plan + (size_t)z * (1 + MAXB);
    e = ps[0];
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      const int zz = e < 0 ? -1 : ps[1 + m];
      rows[m] = zz < 0 ? -1 : zz / C::TOPK;
      ks[m] = zz < 0 ? -1 : zz % C::TOPK;
    }
  } else if (PICK) {
    const int r = z / C::TOPK, k = z % C::TOPK;
    if (sg == 0) {
      int pick[C::TOPK];
      float wt[C::TOPK], sgate;
      route_row<C>(logits + (size_t)r * C::LS, bias, lane, a.scale, pick, wt, sgate);
      int ek = -1;
      #pragma unroll
      for (int kk = 0; kk < C::TOPK; kk++) if (kk == k) ek = pick[kk];
      if (lane == 0) {
        t_e = ek;
        if (tg.x == 0 && k == 0) {
          #pragma unroll
          for (int kk = 0; kk < C::TOPK; kk++) { ridx[r * C::TOPK + kk] = pick[kk]; rw[r * C::TOPK + kk] = wt[kk]; }
          if (C::SHGATE) rsg[r] = sgate;
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    e = t_e;
#pragma unroll
    for (int m = 0; m < MAXB; m++) { rows[m] = m == 0 ? r : -1; ks[m] = m == 0 ? k : -1; }
  } else {
    e = plan_members<C, MAXB>(z, plan, a, rows, ks);
  }
  if (n0 >= C::N || e < 0) return;
  constexpr int RBY = C::KI * C::RB / 8, KG = C::KI / 64;
  const size_t row = (size_t)e * C::GES + n0;
  dot2<C::RB, false, C::KI, RPS, MAXB, PF>(x, rows, GW + row * RBY, GS + row * KG, GZ + row * KG, UW + row * RBY,
                                       US + row * KG, UZ + row * KG, lane, ag, au);
#pragma unroll
  for (int j = 0; j < RPS; j++)
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      if (rows[m] < 0) continue;
      const float gv = simd_sum(ag[j * MAXB + m]), uv = simd_sum(au[j * MAXB + m]);
      if (lane == 0) act[((size_t)rows[m] * C::TOPK + ks[m]) * C::N + n0 + j] = swiglu_act<C::ACTR>(gv, uv, a.rlim);
    }
}

// ---- the 4-launch variant's routing: one simdgroup per row (top-k, weights, shared gate) -> ridx / rw / rsg; then
// m1_gu MODE 2 and m1_dn read ridx (pick slots, no replay). grid R threadgroups of 32 threads.
template <class C>
kernel void m1_route(device const float* logits [[buffer(0)]], device const float* bias [[buffer(1)]],
                     device int* ridx [[buffer(2)]], device float* rw [[buffer(3)]], device float* rsg [[buffer(4)]],
                     constant M1Args& a [[buffer(5)]], uint r [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
  int pick[C::TOPK];
  float wt[C::TOPK], sgate;
  route_row<C>(logits + (size_t)r * C::LS, bias, lane, a.scale, pick, wt, sgate);
  if (lane < (uint)C::TOPK) {
    #pragma unroll
    for (int k = 0; k < C::TOPK; k++)
      if (k == (int)lane) { ridx[r * C::TOPK + k] = pick[k]; rw[r * C::TOPK + k] = wt[k]; }
  }
  if (C::SHGATE && lane == 0) rsg[r] = sgate;
}

// ---- launch 3: down. Slots as launch 2 (PICK: the expert is ridx[r * TOPK + k], written by launch 2). grid
// (ceil(max(DO, SDO) / (NSG * RPS)), PICK ? R * (TOPK + 1) : umax + 1). y [R][TOPK][DO], ysh [R][SDO] (bf16).
template <class C, int NSG, int RPS, int MAXB, int MODE, int SH = 1, int PF = 0>  // SH, PF: as m1_gu
kernel void m1_dn(device const bfloat* act [[buffer(0)]], device const bfloat* acts [[buffer(1)]],
                  device const uchar* DW [[buffer(2)]], device const bfloat* DS [[buffer(3)]], device const bfloat* DZ [[buffer(4)]],
                  device const uchar* SDW [[buffer(5)]], device const bfloat* SDS [[buffer(6)]], device const bfloat* SDZ [[buffer(7)]],
                  device const int* plan [[buffer(8)]], device const int* ridx [[buffer(9)]],
                  device bfloat* y [[buffer(10)]], device bfloat* ysh [[buffer(11)]], constant M1Args& a [[buffer(12)]],
                  uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
                  uint lane [[thread_index_in_simdgroup]]) {
  constexpr bool PICK = MODE != 0;
  const int z = (int)tg.y, n0 = ((int)tg.x * NSG + (int)sg) * RPS;
  const int nrouted = PICK ? a.R * C::TOPK : a.umax;
  float acc[RPS * MAXB];
  int rows[MAXB], ks[MAXB];
  if (z >= nrouted) {
    if (n0 >= C::SDO) return;
    constexpr int SHA = SH < 0 ? -SH : SH;
    constexpr int SM = PICK && SHA > 1 ? SHA : MAXB;
    float sacc[RPS * SM];
    int srows[SM];
    const int sb = (z - nrouted) * SHA;
#pragma unroll
    for (int m = 0; m < SM; m++)
      srows[m] = PICK && SHA == 1 ? (m == 0 ? z - nrouted : -1)
                 : SH < 0 ? (sb + m < a.R ? sb + m : -1) : (m < a.R ? m : -1);
    constexpr int RBY = C::SN * C::SB / 8, KG = C::SN / 64;
    dot1<C::SB, C::SFLIP, C::SN, RPS, SM>(acts, srows, SDW + (size_t)n0 * RBY, SDS + (size_t)n0 * KG,
                                           SDZ + (size_t)n0 * KG, lane, sacc);
#pragma unroll
    for (int j = 0; j < RPS; j++)
#pragma unroll
      for (int m = 0; m < SM; m++) {
        if (srows[m] < 0) continue;
        const float v = simd_sum(sacc[j * SM + m]);
        if (lane == 0) ysh[(size_t)srows[m] * C::SDO + n0 + j] = bfloat(v);
      }
    return;
  }
  if (n0 >= C::DO) return;
  int e;
  if (MODE == 4) {  // unique-expert slots (m1_plan4)
    device const int* ps = plan + (size_t)z * (1 + MAXB);
    e = ps[0];
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      const int zz = e < 0 ? -1 : ps[1 + m];
      rows[m] = zz < 0 ? -1 : zz / C::TOPK;
      ks[m] = zz < 0 ? -1 : zz % C::TOPK;
    }
  } else if (PICK) {
#pragma unroll
    for (int m = 0; m < MAXB; m++) { rows[m] = m == 0 ? z / C::TOPK : -1; ks[m] = m == 0 ? z % C::TOPK : -1; }
    e = ridx[z];
  } else {
    e = plan_members<C, MAXB>(z, plan, a, rows, ks);
  }
  if (e < 0) return;
  int arow[MAXB];
#pragma unroll
  for (int m = 0; m < MAXB; m++) arow[m] = rows[m] < 0 ? -1 : rows[m] * C::TOPK + ks[m];
  constexpr int RBY = C::N * C::RB / 8, KG = C::N / 64;
  const size_t row = (size_t)e * C::DO + n0;
  dot1<C::RB, false, C::N, RPS, MAXB, PF>(act, arow, DW + row * RBY, DS + row * KG, DZ + row * KG, lane, acc);
#pragma unroll
  for (int j = 0; j < RPS; j++)
#pragma unroll
    for (int m = 0; m < MAXB; m++) {
      if (rows[m] < 0) continue;
      const float v = simd_sum(acc[j * MAXB + m]);
      if (lane == 0) y[(size_t)arow[m] * C::DO + n0 + j] = bfloat(v);
    }
}

// ---- the combine, in pick order (k = 0 .. TOPK-1, fp32 fma), per model. These are the "fold into the next op" pieces:
// m1_comb_val gives one output element; a consumer kernel calls it in its prologue instead of reading a combined row.
template <class C>
inline float m1_comb_val(device const bfloat* y, device const float* rw, int t, int d) {
  float v = 0.f;
  #pragma unroll
  for (int k = 0; k < C::TOPK; k++) v = fma(rw[t * C::TOPK + k], float(y[((size_t)t * C::TOPK + k) * C::DO + d]), v);
  return v;
}
// GLM-5.3-Flash: the combine folded into the mHC expand (g5_hc_expand with r = bf16(bf16(sum) + shared)):
// X[t][i][d] = bf16(post[t][i] * r + sum_j comb[t][j][i] * X[t][j][d]). grid threads (D, R).
struct M1Comb { int R, D; };
kernel void m1_comb_hcx_g5(device bfloat* X [[buffer(0)]], device const bfloat* y [[buffer(1)]],
                           device const bfloat* ysh [[buffer(2)]], device const float* rw [[buffer(3)]],
                           device const float* post [[buffer(4)]], device const float* comb [[buffer(5)]],
                           constant M1Comb& a [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = (int)gid.x, t = (int)gid.y;
  if (d >= a.D || t >= a.R) return;
  const float rv = float(bfloat(float(bfloat(m1_comb_val<CfgG5P>(y, rw, t, d))) + float(ysh[(size_t)t * a.D + d])));
  device bfloat* xr = X + (size_t)t * 4 * a.D;
  float res[4];
  for (int j = 0; j < 4; j++) res[j] = float(xr[(size_t)j * a.D + d]);
  for (int i = 0; i < 4; i++) {
    float v = post[t * 4 + i] * rv;
    for (int j = 0; j < 4; j++) v = fma(comb[t * 16 + j * 4 + i], res[j], v);
    xr[(size_t)i * a.D + d] = bfloat(v);
  }
}
// The same combine alone (out [R][D] = bf16(bf16(sum) + shared)), for checks and for consumers other than the mHC.
kernel void m1_comb_g5(device bfloat* out [[buffer(0)]], device const bfloat* y [[buffer(1)]],
                       device const bfloat* ysh [[buffer(2)]], device const float* rw [[buffer(3)]],
                       constant M1Comb& a [[buffer(4)]], uint2 gid [[thread_position_in_grid]]) {
  const int d = (int)gid.x, t = (int)gid.y;
  if (d >= a.D || t >= a.R) return;
  out[(size_t)t * a.D + d] = bfloat(float(bfloat(m1_comb_val<CfgG5P>(y, rw, t, d))) + float(ysh[(size_t)t * a.D + d]));
}
// Hy4: the routed combine on the latent (accb = bf16(sum), the input of routed_expert_up_proj); the shared expert's
// output joins after that projection, in the combine norm. grid threads (L, R).
kernel void m1_comb_hy4(device bfloat* out [[buffer(0)]], device const bfloat* y [[buffer(1)]],
                        device const float* rw [[buffer(2)]], constant M1Comb& a [[buffer(3)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = (int)gid.x, t = (int)gid.y;
  if (d >= a.D || t >= a.R) return;
  out[(size_t)t * a.D + d] = bfloat(m1_comb_val<CfgHy4>(y, rw, t, d));
}
// Qwen MoE: x[t][d] = bf16(x + bf16(sum_k w_k y_k + sigmoid_gate * shared)) (the residual add of moe_dn2). grid (D, R).
kernel void m1_comb_q35(device bfloat* x [[buffer(0)]], device const bfloat* y [[buffer(1)]],
                        device const bfloat* ysh [[buffer(2)]], device const float* rw [[buffer(3)]],
                        device const float* rsg [[buffer(4)]], constant M1Comb& a [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
  const int d = (int)gid.x, t = (int)gid.y;
  if (d >= a.D || t >= a.R) return;
  const float v = fma(rsg[t], float(ysh[(size_t)t * a.D + d]), m1_comb_val<CfgQ35>(y, rw, t, d));
  device bfloat& o = x[(size_t)t * a.D + d];
  o = bfloat(float(o) + float(bfloat(v)));
}

// Harness helper: a 256 MiB stream that evicts the system-level cache before a cold call.
kernel void m1_thrash(device const float4* x [[buffer(0)]], device float4* y [[buffer(1)]], uint i [[thread_position_in_grid]]) {
  y[i] = x[i] * 1.0001f;
}

// ---- instances: m1_logits_<cfg>_s<SPLIT>_b<MAXB>[_r], m1_gu_<cfg>_n<NSG>_r<RPS>_b<MAXB>[_rep], m1_dn_... the same.
#define M1_LOG(CF, cf, S, B)                                                                                               \
  template [[host_name("m1_logits_" #cf "_s" #S "_b" #B)]] kernel void m1_logits<CF, S, B>(                             \
      device const bfloat*, device const void*, device const bfloat*, device const bfloat*, device float*,              \
      device const float*, device int*, device int*, device float*, device float*, device int*,                         \
      constant M1Args&, uint, uint, uint, uint, uint);
#define M1_LOGS(CF, cf, S) M1_LOG(CF, cf, S, 1) M1_LOG(CF, cf, S, 2) M1_LOG(CF, cf, S, 4) M1_LOG(CF, cf, S, 8)
#define M1_GU(CF, cf, NS, RP, B, REP, sfx)                                                                                 \
  template [[host_name("m1_gu_" #cf "_n" #NS "_r" #RP "_b" #B sfx)]] kernel void m1_gu<CF, NS, RP, B, REP>(             \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);
#define M1_DN(CF, cf, NS, RP, B, REP, sfx)                                                                                 \
  template [[host_name("m1_dn_" #cf "_n" #NS "_r" #RP "_b" #B sfx)]] kernel void m1_dn<CF, NS, RP, B, REP>(             \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const int*, device const int*,            \
      device bfloat*, device bfloat*, constant M1Args&, uint2, uint, uint);
#define M1_SHAPE(CF, cf, NS, RP)                                                                                           \
  M1_GU(CF, cf, NS, RP, 1, 0, "") M1_GU(CF, cf, NS, RP, 2, 0, "") M1_GU(CF, cf, NS, RP, 4, 0, "")             \
  M1_GU(CF, cf, NS, RP, 8, 0, "") M1_GU(CF, cf, NS, RP, 1, 1, "_pk") M1_GU(CF, cf, NS, RP, 1, 2, "_px") M1_GU(CF, cf, NS, RP, 1, 3, "_pr")                                             \
  M1_DN(CF, cf, NS, RP, 1, 0, "") M1_DN(CF, cf, NS, RP, 2, 0, "") M1_DN(CF, cf, NS, RP, 4, 0, "")             \
  M1_DN(CF, cf, NS, RP, 8, 0, "") M1_DN(CF, cf, NS, RP, 1, 1, "_pk")
#define M1_RT(CF, cf)                                                                                                       \
  template [[host_name("m1_route_" #cf)]] kernel void m1_route<CF>(device const float*, device const float*, device int*, \
      device float*, device float*, constant M1Args&, uint, uint);
#define M1_CFG(CF, cf)                                                                                                     \
  M1_RT(CF, cf)                                                                                                            \
  template [[host_name("m1_route2_" #cf)]] kernel void m1_route2<CF>(device const float*, device const float*, device int*, \
      device float*, device float*, constant M1Args&, uint, uint, uint, uint);                                             \
  M1_LOGS(CF, cf, 1) M1_LOGS(CF, cf, 2) M1_LOGS(CF, cf, 4)                                                               \
  M1_SHAPE(CF, cf, 1, 1) M1_SHAPE(CF, cf, 1, 2) M1_SHAPE(CF, cf, 1, 4) M1_SHAPE(CF, cf, 2, 2) M1_SHAPE(CF, cf, 4, 2)    \
  M1_SHAPE(CF, cf, 2, 4) M1_SHAPE(CF, cf, 8, 2) M1_SHAPE(CF, cf, 4, 1) M1_SHAPE(CF, cf, 8, 1)
M1_CFG(CfgG5P, g5p)
M1_CFG(CfgG5J, g5j)
// P19l: GLM-5.3-Flash decode shapes with one shared slot for every row
#define M1_SHR(CF, cf)                                                                                                     \
  template [[host_name("m1_gu_" #cf "_n8_r2_b1_prs")]] kernel void m1_gu<CF, 8, 2, 1, 3, 8>(                             \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);                                                                            \
  template [[host_name("m1_gu_" #cf "_n8_r2_b1_pxs")]] kernel void m1_gu<CF, 8, 2, 1, 2, 8>(                             \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);                                                                            \
  template [[host_name("m1_dn_" #cf "_n1_r2_b1_pks")]] kernel void m1_dn<CF, 1, 2, 1, 1, 8>(                              \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const int*, device const int*,            \
      device bfloat*, device bfloat*, constant M1Args&, uint2, uint, uint);
M1_SHR(CfgG5P, g5p)
M1_SHR(CfgG5J, g5j)
// Read-shape sweep (23 Nov, G5_SHAPE; the 512 GB Studio's cold weight reads; same bits): more shapes, and one-row pick
// instances with the routed dot's read-ahead (_f<PF>; the shared expert's slot keeps PF 0).
#define M1_PF(CF, cf, NS, RP, PFN)                                                                                         \
  template [[host_name("m1_gu_" #cf "_n" #NS "_r" #RP "_b1_pr_f" #PFN)]] kernel void m1_gu<CF, NS, RP, 1, 3, 1, PFN>(   \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);                                                                            \
  template [[host_name("m1_gu_" #cf "_n" #NS "_r" #RP "_b1_px_f" #PFN)]] kernel void m1_gu<CF, NS, RP, 1, 2, 1, PFN>(   \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);                                                                            \
  template [[host_name("m1_dn_" #cf "_n" #NS "_r" #RP "_b1_pk_f" #PFN)]] kernel void m1_dn<CF, NS, RP, 1, 1, 1, PFN>(   \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const int*, device const int*,            \
      device bfloat*, device bfloat*, constant M1Args&, uint2, uint, uint);
#define M1_PFS(CF, cf, NS, RP) M1_PF(CF, cf, NS, RP, 1) M1_PF(CF, cf, NS, RP, 3) M1_PF(CF, cf, NS, RP, 7)
#define M1_SWEEP(CF, cf)                                                                                                   \
  M1_SHAPE(CF, cf, 8, 4) M1_SHAPE(CF, cf, 4, 4) M1_SHAPE(CF, cf, 16, 2) M1_SHAPE(CF, cf, 16, 1) M1_SHAPE(CF, cf, 2, 1)    \
  M1_PFS(CF, cf, 8, 2) M1_PFS(CF, cf, 4, 2) M1_PFS(CF, cf, 8, 4) M1_PFS(CF, cf, 1, 2) M1_PFS(CF, cf, 2, 2) M1_PFS(CF, cf, 1, 4)
M1_SWEEP(CfgG5P, g5p)
M1_SWEEP(CfgG5J, g5j)
// Unique-expert slots (refactor P21): m1_plan4_<cfg>_b<MB>, m1_gu_<cfg>_n8_r2_b<MB>_pu, m1_dn_<cfg>_n<NS>_r2_b<MB>_pu.
#define M1_UQ(CF, cf, MB)                                                                                                  \
  template [[host_name("m1_plan4_" #cf "_b" #MB)]] kernel void m1_plan4<CF, MB>(device const int*, device int*,          \
      constant M1PlanArgs&, uint);                                                                                       \
  template [[host_name("m1_gu_" #cf "_n8_r2_b" #MB "_pu")]] kernel void m1_gu<CF, 8, 2, MB, 4>(                          \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);                                                                            \
  template [[host_name("m1_dn_" #cf "_n1_r2_b" #MB "_pu")]] kernel void m1_dn<CF, 1, 2, MB, 4>(                          \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const int*, device const int*,            \
      device bfloat*, device bfloat*, constant M1Args&, uint2, uint, uint);                                             \
  template [[host_name("m1_dn_" #cf "_n2_r2_b" #MB "_pu")]] kernel void m1_dn<CF, 2, 2, MB, 4>(                          \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const int*, device const int*,            \
      device bfloat*, device bfloat*, constant M1Args&, uint2, uint, uint);
M1_UQ(CfgG5P, g5p, 2) M1_UQ(CfgG5P, g5p, 4) M1_UQ(CfgG5J, g5j, 2) M1_UQ(CfgG5J, g5j, 4)
// #67: GLM-5.3-Flash's fp32 router stored bf16 (every value bf16-exact): m1_logits_<cfg>_s<S>_b<B>h
#define M1_LOGH(CF, cf, S, B)                                                                                              \
  template [[host_name("m1_logits_" #cf "_s" #S "_b" #B "h")]] kernel void m1_logits<CF, S, B, WT_F32H>(                \
      device const bfloat*, device const void*, device const bfloat*, device const bfloat*, device float*,              \
      device const float*, device int*, device int*, device float*, device float*, device int*,                         \
      constant M1Args&, uint, uint, uint, uint, uint);
#define M1_LOGHS(CF, cf) M1_LOGH(CF, cf, 2, 1) M1_LOGH(CF, cf, 2, 2) M1_LOGH(CF, cf, 2, 4) M1_LOGH(CF, cf, 2, 8)      \
  M1_LOGH(CF, cf, 2, 16) M1_LOGH(CF, cf, 2, 32) M1_LOG(CF, cf, 2, 16) M1_LOG(CF, cf, 2, 32)  // P20: 16 / 32 rows
M1_LOGHS(CfgG5P, g5p)
M1_LOGHS(CfgG5J, g5j)
M1_CFG(CfgHy4, hy4)
M1_CFG(CfgQ35, q35)
M1_CFG(CfgQ35F, q35f)
// hy4-scale (22 Nov): mid-M Hy4 decode. Logits 16 rows a launch; shared expert one slot per |SH| rows (SH < 0).
M1_LOG(CfgHy4, hy4, 2, 16)
#define M1_SHM(CF, cf, S)                                                                                                  \
  template [[host_name("m1_gu_" #cf "_n1_r2_b1_pxm" #S)]] kernel void m1_gu<CF, 1, 2, 1, 2, -S>(                         \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*,       \
      device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*, device const float*,       \
      device const float*, device const int*, device int*, device float*, device float*, device bfloat*, device bfloat*, \
      constant M1Args&, uint2, uint, uint);                                                                            \
  template [[host_name("m1_dn_" #cf "_n1_r2_b1_pkm" #S)]] kernel void m1_dn<CF, 1, 2, 1, 1, -S>(                         \
      device const bfloat*, device const bfloat*, device const uchar*, device const bfloat*, device const bfloat*,      \
      device const uchar*, device const bfloat*, device const bfloat*, device const int*, device const int*,            \
      device bfloat*, device bfloat*, constant M1Args&, uint2, uint, uint);
M1_SHM(CfgHy4, hy4, 2) M1_SHM(CfgHy4, hy4, 4) M1_SHM(CfgHy4, hy4, 8) M1_SHM(CfgHy4, hy4, 16)
