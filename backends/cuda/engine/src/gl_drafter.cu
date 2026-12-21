// Meta's DFlash2 assistant for Muse Glimmer 1.5: see gl_drafter.h. Kernels from ink_dflash2.cu (drafter.cu's) with
// Glimmer's dimensions and a block of 16.
#include "gl_drafter.h"
#include "skinny.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <sstream>

#include "gemv.h"
#include "json.h"
#include "safetensors.h"
#include "sampler_dev.cuh"

namespace gdf {
using C = GlDF2;
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }
__device__ __forceinline__ float e4m3_f(uint32_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}
__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

template <int NT>
__device__ __forceinline__ float bsum(float v, float* red) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < NT / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  float r = red[0];
  __syncthreads();
  return r;
}
constexpr int PER = C::D / 256;  // 26

// Y[o] = bf16(x * rsqrt(mean x^2 + eps) * w); rows: all, or X row rows[o]
__global__ void __launch_bounds__(256) k_rms(const bf16* X, const int* rows, const bf16* w, bf16* Y, float eps) {
  __shared__ float red[32];
  const int o = blockIdx.x, r = rows ? rows[o] : o;
  const bf16* xr = X + (size_t)r * C::D;
  float y[PER], ss = 0;
#pragma unroll
  for (int i = 0; i < PER; i++) { y[i] = bf(xr[threadIdx.x + i * 256]); ss += y[i] * y[i]; }
  ss = bsum<256>(ss, red);
  const float inv = rsqrtf(ss / C::D + eps);
#pragma unroll
  for (int i = 0; i < PER; i++)
    Y[(size_t)o * C::D + threadIdx.x + i * 256] = __float2bfloat16(y[i] * inv * bf(w[threadIdx.x + i * 256]));
}
// block rows: token = anchor (row 0 of a block) or MASK, through the target's NVFP4 embedding table (no embed_norm)
__global__ void __launch_bounds__(256) k_embed(const int* anchor, int mask, const uint8_t* q, const uint8_t* s, float a,
                                               bf16* X) {
  const int r = blockIdx.x, b = r / C::BLK, j = r % C::BLK;
  const size_t t = (size_t)(j ? mask : anchor[b]);
  for (int d = threadIdx.x; d < C::D; d += 256) {
    const uint8_t v = q[t * (C::D / 2) + d / 2];
    X[(size_t)r * C::D + d] = __float2bfloat16(c_e2m1[d & 1 ? v >> 4 : v & 15] * e4m3_f(s[t * (C::D / 16) + d / 16]) * a);
  }
}
// taps rows (bf16 [rows][NTAP][D]) -> contiguous [n][NTAP * D] (fc's input)
__global__ void k_gather(const bf16* taps, const int* rows, bf16* out) {
  const int4* s = (const int4*)(taps + (size_t)rows[blockIdx.x] * C::NCTX);
  int4* d = (int4*)(out + (size_t)blockIdx.x * C::NCTX);
  for (int i = threadIdx.x; i < C::NCTX / 8; i += blockDim.x) d[i] = s[i];
}
// dynamic grouped conv over a block (taps 2): out = (b0+d0)*x[r] + (row in block >= 1)*(b1+d1)*x[r-1]; kp row layout
// [side(2)][tap(2)][group(D/16)]; res != null: out = res + conv (out may alias res)
__global__ void k_dyn_conv(const bf16* xin, const bf16* kp, const bf16* base, int side, const bf16* res, bf16* out) {
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C::D) return;
  constexpr int G = C::D / 16;
  const int g = c / 16, pib = r % C::BLK;
  const bf16* d = kp + (size_t)r * C::KP + side * 2 * G;
  const float b0 = bf(base[(size_t)side * 2 * C::D + c]), b1 = bf(base[(size_t)side * 2 * C::D + C::D + c]);
  float acc = (b0 + bf(d[g])) * bf(xin[(size_t)r * C::D + c]);
  if (pib >= 1) acc += (b1 + bf(d[G + g])) * bf(xin[(size_t)(r - 1) * C::D + c]);
  float v = rbf(acc);
  if (res) v = bf(res[(size_t)r * C::D + c]) + v;
  out[(size_t)r * C::D + c] = __float2bfloat16(v);
}
// q/k RMSNorm + neox RoPE; k/v into the ring at pos; q to qout [rows][HQ][DH]
__global__ void __launch_bounds__(128) k_qk(const bf16* in, int ld, int has_q, const bf16* qn, const bf16* kn,
                                            const int* pos, const int* slot, float theta, float eps, bf16* qout, bf16* kr,
                                            bf16* vr) {
  __shared__ float red[32], buf[128];
  const int hh = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  constexpr int Hq = C::HQ, Hkv = C::HKV, D = C::DH;
  const int nq = has_q ? Hq : 0;
  const bf16* row = in + (size_t)r * ld;
  const int p = pos[r], sl = slot[r];
  const size_t rbase = ((size_t)sl * C::RING + (p % C::RING)) * Hkv * D;
  if (hh >= nq + Hkv) {
    const int kh = hh - nq - Hkv;
    vr[rbase + kh * D + d] = row[nq * D + Hkv * D + kh * D + d];
    return;
  }
  const bool isq = hh < nq;
  const bf16* src = isq ? row + hh * D : row + nq * D + (hh - nq) * D;
  const float xv = bf(src[d]);
  const float ss = bsum<128>(xv * xv, red);
  const float y = rbf(xv * rsqrtf(ss / D + eps) * bf((isq ? qn : kn)[d]));
  buf[d] = y;
  __syncthreads();
  const int i = d % 64;
  const float inv_freq = 1.f / powf(theta, (2.f * i) / D);
  float sn, cs;
  sincosf((float)p * inv_freq, &sn, &cs);
  const float rot = d < 64 ? -buf[d + 64] : buf[d - 64];
  const float o = y * cs + rot * sn;
  if (isq) qout[((size_t)r * Hq + hh) * D + d] = __float2bfloat16(o);
  else kr[rbase + (hh - nq) * D + d] = __float2bfloat16(o);
}
// grid (S, HKV kv heads), 4 warps (the kv head's 4 q heads), each warp the BLK block rows; keys
// [max(0, p0 - (window - 1)), p0 + BLK), non-causal inside the block. q staged in bf16 (shared memory budget).
// Split-K (lane glim081s): gridDim.z > 1 splits the key range into chunks of `chunk` keys; each block writes its
// unnormalised partials (acc, m, l) to part[s][qh][r][z][D + 2] and k_attn_comb merges them (8 blocks at B = 1 left
// 40 of the 48 SMs idle).
__global__ void __launch_bounds__(128) k_attn(const bf16* qb, const bf16* kr, const bf16* vr, const int* bslot,
                                              const int* bpos, bf16* out, float* part = nullptr, int chunk = 0) {
  constexpr int Hq = C::HQ, Hkv = C::HKV, D = C::DH, KT = 32, R = C::BLK, KS = D + 2, window = C::WINDOW, ring = C::RING;
  __shared__ bf16 qs[4][R][D];
  __shared__ bf16 ks[KT][KS], vs[KT][D];
  const int s = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int qh = kvh * 4 + warp, slot = bslot[s], p0 = bpos[s];
  for (int i = threadIdx.x; i < 4 * R * D; i += 128) {
    const int w = i / (R * D), r = (i / D) % R, d = i % D;
    qs[w][r][d] = __float2bfloat16(bf(qb[((size_t)(s * R + r) * Hq + kvh * 4 + w) * D + d]) * rsqrtf((float)D));
  }
  int kbeg = max(0, p0 - (window - 1)), kend = p0 + R;
  const int kend0 = kend;
  if (part) {
    kbeg += blockIdx.z * chunk;
    kend = min(kend, kbeg + chunk);
  }
  float m[R], l[R], acc[R][4];
#pragma unroll
  for (int r = 0; r < R; r++) { m[r] = -INFINITY; l[r] = 0.f; acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f; }
  for (int k0 = kbeg; k0 < kend; k0 += KT) {
    __syncthreads();
    for (int i = threadIdx.x; i < KT * D / 8; i += 128) {
      const int j = i / (D / 8), c = i % (D / 8), kp = k0 + j;
      int4 kv4 = make_int4(0, 0, 0, 0), vv4 = make_int4(0, 0, 0, 0);
      if (kp < kend) {
        const size_t base = (((size_t)slot * ring + kp % ring) * Hkv + kvh) * D + c * 8;
        kv4 = *(const int4*)(kr + base);
        vv4 = *(const int4*)(vr + base);
      }
      const bf16* kk = (const bf16*)&kv4;
#pragma unroll
      for (int e = 0; e < 8; e++) ks[j][c * 8 + e] = kk[e];
      *(int4*)&vs[j][c * 8] = vv4;
    }
    __syncthreads();
    const int kp = k0 + lane;
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; r++) sc[r] = 0.f;
    for (int d = 0; d < D; d++) {
      const float kd = bf(ks[lane][d]);
#pragma unroll
      for (int r = 0; r < R; r++) sc[r] += bf(qs[warp][r][d]) * kd;
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int qpos = p0 + r;
      const bool ok = kp < kend && kp < kend0 && kp >= max(0, qpos - (window - 1));
      const float v = ok ? sc[r] : -INFINITY;
      float mx = v;
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
      const float mn = fmaxf(m[r], mx);
      const float use = mn == -INFINITY ? 0.f : mn;
      const float corr = expf(m[r] - use), pv = expf(v - use);
      float ps = pv;
      for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(~0u, ps, o);
      l[r] = l[r] * corr + ps;
      m[r] = mn;
      acc[r][0] *= corr; acc[r][1] *= corr; acc[r][2] *= corr; acc[r][3] *= corr;
      sc[r] = pv;
    }
    for (int j = 0; j < KT; j++) {
      const float v0 = bf(vs[j][lane * 4]), v1 = bf(vs[j][lane * 4 + 1]), v2 = bf(vs[j][lane * 4 + 2]),
                  v3 = bf(vs[j][lane * 4 + 3]);
#pragma unroll
      for (int r = 0; r < R; r++) {
        const float pj = __shfl_sync(~0u, sc[r], j);
        acc[r][0] += pj * v0; acc[r][1] += pj * v1; acc[r][2] += pj * v2; acc[r][3] += pj * v3;
      }
    }
  }
  if (part) {
#pragma unroll
    for (int r = 0; r < R; r++) {
      float* pp = part + ((((size_t)s * Hq + qh) * R + r) * gridDim.z + blockIdx.z) * (D + 2);
      pp[lane * 4] = acc[r][0], pp[lane * 4 + 1] = acc[r][1], pp[lane * 4 + 2] = acc[r][2], pp[lane * 4 + 3] = acc[r][3];
      if (lane == 0) pp[D] = m[r], pp[D + 1] = l[r];
    }
    return;
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    const float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    bf16* o = out + ((size_t)(s * R + r) * Hq + qh) * D + lane * 4;
    o[0] = __float2bfloat16(acc[r][0] * inv);
    o[1] = __float2bfloat16(acc[r][1] * inv);
    o[2] = __float2bfloat16(acc[r][2] * inv);
    o[3] = __float2bfloat16(acc[r][3] * inv);
  }
}
// merge k_attn's split partials: grid (S * HQ * BLK), DH threads
__global__ void __launch_bounds__(C::DH) k_attn_comb(const float* part, int nz, bf16* out) {
  constexpr int D = C::DH, Hq = C::HQ, R = C::BLK;
  const int i = blockIdx.x, d = threadIdx.x, r = i % R, qh = (i / R) % Hq, s = i / (R * Hq);
  const float* pp = part + (size_t)i * nz * (D + 2);
  float M = -INFINITY;
  for (int z = 0; z < nz; z++) M = fmaxf(M, pp[z * (D + 2) + D]);
  float L = 0.f, a = 0.f;
  for (int z = 0; z < nz; z++) {
    const float m = pp[z * (D + 2) + D];
    if (m == -INFINITY) continue;
    const float c = expf(m - M);
    L += pp[z * (D + 2) + D + 1] * c;
    a += pp[z * (D + 2) + d] * c;
  }
  out[((size_t)(s * R + r) * Hq + qh) * D + d] = __float2bfloat16(L > 0.f ? a / L : 0.f);
}
__global__ void k_silu(const bf16* GU, bf16* Hh) {  // gu row = [gate (I) | up (I)]
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C::I) return;
  const float g = bf(GU[(size_t)r * 2 * C::I + c]), u = bf(GU[(size_t)r * 2 * C::I + C::I + c]);
  Hh[(size_t)r * C::I + c] = __float2bfloat16(rbf(g / (1.f + expf(-g))) * u);
}
// top-KC (<= 64) of a bf16 logits row (stride ld, V columns), 1024 threads. Each thread keeps its best 8 (a sorted
// register list), then KC rounds take the block's best head. A row whose true top-KC holds more than 8 values of one
// thread's slice loses the excess; candidates only steer the drafts (the target verifies every token), so that only
// costs acceptance, never correctness. KC = 16 gives the checkpoint's own selector_top_k. (KC > 16: lane glim081s,
// after Mia's TensorFold port, which reads 64 candidates a depth so that a sampled request's top_k 20-64 is covered.)
__global__ void __launch_bounds__(1024) k_topk(const bf16* lg, int ld, int V, int KC, int* cand, float* val) {
  constexpr int L = 8;
  const bf16* row = lg + (size_t)blockIdx.x * ld;
  float tv[L];
  int ti[L];
#pragma unroll
  for (int i = 0; i < L; i++) tv[i] = -INFINITY, ti[i] = 0;
  for (int i = threadIdx.x; i < V; i += 1024) {
    const float v = bf(row[i]);
    if (v > tv[L - 1]) {
      int j = L - 1;
      while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j--; }
      tv[j] = v;
      ti[j] = i;
    }
  }
  __shared__ float wv[32];
  __shared__ int wi[32], wt[32];
  int head = 0;
  for (int k = 0; k < KC; k++) {
    float v = head < L ? tv[head] : -INFINITY;
    int id = head < L ? ti[head] : 0x7fffffff, who = threadIdx.x;
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(~0u, v, o);
      const int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
      if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
    }
    if ((threadIdx.x & 31) == 0) wv[threadIdx.x >> 5] = v, wi[threadIdx.x >> 5] = id, wt[threadIdx.x >> 5] = who;
    __syncthreads();
    if (threadIdx.x < 32) {
      v = wv[threadIdx.x]; id = wi[threadIdx.x]; who = wt[threadIdx.x];
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, v, o);
        const int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
        if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
      }
      if (threadIdx.x == 0) {
        if (id == 0x7fffffff) id = 0, v = -INFINITY;  // fewer than KC finite values: a dead slot
        cand[blockIdx.x * KC + k] = id; val[blockIdx.x * KC + k] = v; wt[0] = who;
      }
    }
    __syncthreads();
    if (threadIdx.x == wt[0]) head++;
    __syncthreads();
  }
}
constexpr int KMAX = 64, RK = 256;
// selector scores of one depth: sc[c] = unary[c] + sum_r ph[r] succ[cand[c]][r], c < KC (all 8 warps)
__device__ __forceinline__ void sel_scores(const int* cd, const float* un, const float* ph, const bf16* succ, int KC,
                                           float* sc) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  for (int c = warp; c < KC; c += 8) {
    const bf16* sv = succ + (size_t)cd[c] * RK;
    float a = 0;
    for (int i = lane; i < RK; i += 32) a += ph[i] * bf(sv[i]);
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
    if (lane == 0) sc[c] = un[c] + a;
  }
}
// One depth's processed values, by warp 0 (lane holds candidates lane and lane + 32): z = the selector score on the
// coupling's scale (GL_CPL_*), kept as the request's sampler keeps tokens (top_k by rank, ties at the edge kept; top_p over
// the kept mass, ties kept), v = (z - zmax) / T + noise for kept candidates, -inf otherwise. Greedy: v = z, all kept.
struct Proc { float v[2]; };
__device__ __forceinline__ Proc sel_proc(const float* sc, int KC, bool smp_on, const DraftSamp& P, const float* noise,
                                         float out_mult, float ccap, float* esh) {
  const int lane = threadIdx.x & 31;
  float z[2], e[2];
  float zm = -INFINITY;
#pragma unroll
  for (int h = 0; h < 2; h++) {
    const int c = lane + 32 * h;
    z[h] = c < KC ? (ccap > 0.f ? ccap * tanhf(out_mult * sc[c] / ccap) : out_mult * sc[c]) : -INFINITY;
    if (!(sc[c] > -INFINITY) || c >= KC) z[h] = -INFINITY;
    zm = fmaxf(zm, z[h]);
  }
  for (int o = 16; o; o >>= 1) zm = fmaxf(zm, __shfl_xor_sync(~0u, zm, o));
  Proc R;
  if (!smp_on) {
    R.v[0] = z[0], R.v[1] = z[1];
    return R;
  }
  const float invT = 1.f / P.temp;
#pragma unroll
  for (int h = 0; h < 2; h++) e[h] = z[h] > -INFINITY ? expf((z[h] - zm) * invT) : 0.f, esh[lane + 32 * h] = e[h];
  __syncwarp();
  bool keep[2];
#pragma unroll
  for (int h = 0; h < 2; h++) {
    int gt = 0;
    for (int c = 0; c < KC; c++) gt += esh[c] > e[h];
    keep[h] = e[h] > 0.f && (P.top_k <= 0 || gt < P.top_k);
  }
  if (P.top_p < 1.f) {
    float tot = 0.f;
#pragma unroll
    for (int h = 0; h < 2; h++) tot += keep[h] ? e[h] : 0.f;
    for (int o = 16; o; o >>= 1) tot += __shfl_xor_sync(~0u, tot, o);
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; h++) esh[64 + lane + 32 * h] = keep[h] ? e[h] : 0.f;
    __syncwarp();
#pragma unroll
    for (int h = 0; h < 2; h++) {
      float above = 0.f;  // kept mass strictly above this candidate
      for (int c = 0; c < KC; c++) above += esh[64 + c] > e[h] ? esh[64 + c] : 0.f;
      keep[h] = keep[h] && above < P.top_p * tot;
    }
  }
#pragma unroll
  for (int h = 0; h < 2; h++) R.v[h] = keep[h] ? (z[h] - zm) * invT + noise[lane + 32 * h] : -INFINITY;
  __syncwarp();
  return R;
}
// greedy / coupled walk of the candidate selector, one block of 256 (= rank) per sequence:
// score[c] = unary[l][c] + sum_r pred[prev][r] * hp[l][r] * succ[cand[l][c]][r]
// Coupled drafts (GL_COUPLED, lane glim081s, 21 Dec 2026): for a sampled request (sp[s].temp > 0) step l picks the
// candidate maximising (z_c - z_max) / T + G(c, P) over the candidates the request's top_k / top_p keep, where z_c is
// the selector score on the coupling's scale and G(c, P) the SAME Philox Gumbel number (stream 0, predicted position
// P = pos + 1 + l) the target's sampler adds to token c when it samples position P. The verify row then samples plainly
// (the scheduler passes no draft to the sampler), so every committed token is the target's own Gumbel-max sample, as in
// plain decode with the same seed; a draft is accepted when the target's sample equals it.
__global__ void __launch_bounds__(256) k_select(const int* cand, const float* unary, const bf16* hp, const bf16* pred,
                                                const bf16* succ, const int* anchor, int steps, int KC, int* draft,
                                                const DraftSamp* sp, float out_mult, float ccap, float nw) {
  __shared__ float ph[RK], sc[KMAX], nz[KMAX], esh[2 * KMAX];
  __shared__ int pick;
  const int s = blockIdx.x, r = threadIdx.x, warp = r >> 5, lane = r & 31;
  const bool smp_on = sp && sp[s].temp >= 1e-5f;
  DraftSamp P;
  if (sp) P = sp[s];
  int prev_tok = anchor[s];
  for (int l = 0; l < steps; l++) {
    const int row = s * steps + l;
    const int* cd = cand + row * KC;
    ph[r] = bf(pred[(size_t)prev_tok * RK + r]) * bf(hp[(size_t)row * RK + r]);
    if (smp_on && r < KC) {
      const uint4 rr = smp::philox(P.k0, P.k1, make_uint4((uint32_t)cd[r], P.pos + 1u + (uint32_t)l, 0u, 0u));
      nz[r] = nw * smp::gumbel(rr.x);
    }
    __syncthreads();
    sel_scores(cd, unary + row * KC, ph, succ, KC, sc);
    __syncthreads();
    if (warp == 0) {
      const Proc R = sel_proc(sc, KC, smp_on, P, nz, out_mult, ccap, esh);
      float bv = R.v[0];
      int bi = lane;
      if (R.v[1] > bv) bv = R.v[1], bi = lane + 32;
      if (!(bv > -INFINITY)) bi = 1 << 20;
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, bv, o);
        const int oi = __shfl_xor_sync(~0u, bi, o);
        if (ov > bv || (ov == bv && oi < bi)) bv = ov, bi = oi;
      }
      if (lane == 0) {
        if (bi >= KC) bi = 0;
        draft[row] = cd[bi];
        pick = cd[bi];
      }
    }
    __syncthreads();
    prev_tok = pick;
    __syncthreads();
  }
}
// Token trees (lane glim081s, 21 Dec 2026): a best-first tree of up to nmax[s] nodes over the block's per-depth top-KC
// candidates, one block of 256 per sequence. Expanding a node (token t at depth l - 1, the root = the anchor) scores the
// candidates of depth l with the selector (unary + pred[t] . hp[l] . succ[c], as k_select) and processes them as
// k_select does (sel_proc: the coupled Gumbel noise of position pos + 1 + l for a sampled request). A child's chance is
// the softmax of those values / tau over the kept candidates, its score the parent's plus log chance; the best
// `children` children of each expanded node enter the frontier, and the frontier's best entry becomes the next node,
// until nmax nodes or depth BLK - 1. Out: per sequence [count][tokens 64][parents 64] (node 0 = the root; parents index
// nodes). The target verifies every node.
constexpr int TMAX = 64, FMAX = 1024;
__global__ void __launch_bounds__(256) k_tree(const int* cand, const float* unary, const bf16* hp, const bf16* pred,
                                              const bf16* succ, const int* anchor, int steps, int KC, const DraftSamp* sp,
                                              float out_mult, float ccap, float nw, const int* nmax, int children,
                                              float tau, float tau_s, int* out) {
  __shared__ float ph[RK], sc[KMAX], gn[15][KMAX], esh[2 * KMAX], f_sc[FMAX], ncum[TMAX];
  __shared__ int f_par[FMAX], f_tok[FMAX], f_dep[FMAX], f_n, cnt, cur, ntok[TMAX], ndep[TMAX], npar[TMAX];
  __shared__ float red_v[8];
  __shared__ int red_i[8];
  const int s = blockIdx.x, r = threadIdx.x, warp = r >> 5, lane = r & 31;
  const bool smp_on = sp && sp[s].temp >= 1e-5f;
  DraftSamp P;
  if (sp) P = sp[s];
  const int N = min(nmax[s], TMAX - 1);
  for (int i = r; i < steps * KMAX; i += 256) {
    const int l = i / KMAX, c = i % KMAX;
    float g = 0.f;
    if (smp_on && c < KC) {
      const uint4 rr = smp::philox(P.k0, P.k1, make_uint4((uint32_t)cand[(s * steps + l) * KC + c], P.pos + 1u + (uint32_t)l, 0u, 0u));
      g = nw * smp::gumbel(rr.x);
    }
    gn[l][c] = g;
  }
  if (r == 0) { f_n = 0; cnt = 1; cur = 0; ntok[0] = anchor[s]; ndep[0] = 0; npar[0] = -1; ncum[0] = 0.f; }
  __syncthreads();
  const float tt = smp_on ? tau_s : tau;
  while (true) {
    const int node = cur, l = ndep[node];  // expand: the node's children sit at depth l + 1 = block row l
    if (l < steps) {
      const int row = s * steps + l;
      const int* cd = cand + row * KC;
      ph[r] = bf(pred[(size_t)ntok[node] * RK + r]) * bf(hp[(size_t)row * RK + r]);
      __syncthreads();
      sel_scores(cd, unary + row * KC, ph, succ, KC, sc);
      __syncthreads();
      if (warp == 0) {
        const Proc R = sel_proc(sc, KC, smp_on, P, gn[l], out_mult, ccap, esh);
        float vm = fmaxf(R.v[0], R.v[1]);
        for (int o = 16; o; o >>= 1) vm = fmaxf(vm, __shfl_xor_sync(~0u, vm, o));
        float se = 0.f;
#pragma unroll
        for (int h = 0; h < 2; h++) se += R.v[h] > -INFINITY ? expf((R.v[h] - vm) / tt) : 0.f;
        for (int o = 16; o; o >>= 1) se += __shfl_xor_sync(~0u, se, o);
        const float lse = logf(se), base = ncum[node];
#pragma unroll
        for (int h = 0; h < 2; h++) esh[lane + 32 * h] = R.v[h];
        __syncwarp();
        const int f0 = f_n;
        int nk = 0;
#pragma unroll
        for (int h = 0; h < 2; h++) {
          const int c = lane + 32 * h;
          if (!(R.v[h] > -INFINITY)) continue;
          int rk = 0;  // rank by value (ties: lower index first)
          for (int c2 = 0; c2 < KC; c2++) rk += esh[c2] > R.v[h] || (esh[c2] == R.v[h] && c2 < c);
          if (rk < children && f0 + rk < FMAX) {
            f_sc[f0 + rk] = base + (R.v[h] - vm) / tt - lse;
            f_par[f0 + rk] = node; f_tok[f0 + rk] = cd[c]; f_dep[f0 + rk] = l + 1;
          }
        }
        int kept = (R.v[0] > -INFINITY) + (R.v[1] > -INFINITY);
        for (int o = 16; o; o >>= 1) kept += __shfl_xor_sync(~0u, kept, o);
        nk = min(min(children, kept), FMAX - f0);
        __syncwarp();
        if (lane == 0) f_n = f0 + max(nk, 0);
      }
      __syncthreads();
    }
    if (cnt > N) break;
    // pop the frontier's best entry (ties: the earliest pushed)
    float bv = -INFINITY;
    int bi = -1;
    for (int i = r; i < f_n; i += 256)
      if (f_sc[i] > bv) bv = f_sc[i], bi = i;
    for (int o = 16; o; o >>= 1) {
      const float ov = __shfl_xor_sync(~0u, bv, o);
      const int oi = __shfl_xor_sync(~0u, bi, o);
      if (oi >= 0 && (bi < 0 || ov > bv || (ov == bv && oi < bi))) bv = ov, bi = oi;
    }
    if (lane == 0) red_v[warp] = bv, red_i[warp] = bi;
    __syncthreads();
    if (r == 0) {
      float b = -INFINITY;
      int ix = -1;
      for (int w2 = 0; w2 < 8; w2++)
        if (red_i[w2] >= 0 && (ix < 0 || red_v[w2] > b || (red_v[w2] == b && red_i[w2] < ix))) b = red_v[w2], ix = red_i[w2];
      if (ix < 0 || b == -INFINITY) cur = -1;
      else {
        const int k = cnt++;
        ntok[k] = f_tok[ix]; ndep[k] = f_dep[ix]; npar[k] = f_par[ix]; ncum[k] = b;
        f_sc[ix] = -INFINITY;
        cur = k;
      }
    }
    __syncthreads();
    if (cur < 0) break;
  }
  if (r == 0) {
    int* o = out + (size_t)s * (1 + 2 * TMAX);
    o[0] = cnt;
    for (int k = 0; k < cnt; k++) o[1 + k] = ntok[k], o[1 + TMAX + k] = npar[k];
  }
}
}  // namespace gdf

// the drafter's bf16 projections (kp, hproj): the skinny split-K kernel up to 64 rows (CUTLASS ran them at ~115 GB/s;
// a drafter-only change: drafts steer, the target verifies). GL_DF2_SKINNY=0: CUTLASS throughout.
static int g_dskinny = -1;
static void dgemm(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, cudaStream_t st) {
  if (g_dskinny < 0) g_dskinny = getenv("GL_DF2_SKINNY") ? atoi(getenv("GL_DF2_SKINNY")) : 1;
  if (g_dskinny && M <= 64 && K % 64 == 0) return gemm_bf16_skinny(x, W, y, M, N, K, st);
  gemm_bf16(x, W, y, M, N, K, st);
}
using namespace gdf;

void GlDF2::load(const std::string& dir, GlModel& target, int max_seqs, int max_ctx_rows, int slots) {
  tgt = &target; st = target.st; max_b = max_seqs; max_ctx = max_ctx_rows; n_slots = slots;
  {
    std::ifstream f(dir + "/config.json");
    if (!f) DIE("glimmer drafter: %s/config.json", dir.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    JVal c = JParse(ss.str()).parse();
    const JVal& dc = c["dflash_config"];
    if (c["hidden_size"].i() != D || c["num_hidden_layers"].i() != NL || c["num_attention_heads"].i() != HQ ||
        c["num_key_value_heads"].i() != HKV || c["head_dim"].i() != DH || c["intermediate_size"].i() != I ||
        dc["block_size"].i() != BLK || dc["conv_kernel_size"].i() != 2 || dc["conv_group_size"].i() != 16 ||
        dc["selector_rank"].i() != RANK || dc["selector_top_k"].i() != TOPK || c["sliding_window"].i() != WINDOW ||
        c["is_causal"].b || dc["target_layer_ids"].a.size() != (size_t)gl::NTAP)
      DIE("glimmer drafter: unexpected config in %s", dir.c_str());
    for (int i = 0; i < gl::NTAP; i++)
      if (dc["target_layer_ids"].a[i].i() != gl::TAP_LAYERS[i]) DIE("glimmer drafter: target_layer_ids differ");
    mask = (int)dc["mask_token_id"].i();
    eps = (float)c["rms_norm_eps"].f(1e-5);
    theta = (float)c["rope_parameters"]["rope_theta"].f(500000.0);
  }
  SafeTensors sf;
  sf.open(dir + "/model.safetensors");
  size_t wbytes = 0;
  auto b16 = [&](const std::string& n, size_t want) -> bf16* {
    const STensor& t = sf.get(n);
    if (t.dtype != "BF16" || (size_t)t.numel() != want) DIE("glimmer drafter: %s: dtype %s, %ld elements (want %zu)", n.c_str(), t.dtype.c_str(), (long)t.numel(), want);
    bf16* p = dalloc<bf16>(t.numel());
    CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));
    wbytes += t.bytes;
    return p;
  };
  auto fp4 = [&](const std::vector<std::string>& names) {
    Fp4W w;
    size_t rows = 0;
    int K = -1;
    float a = 0;
    for (auto& n : names) {
      const STensor& t = sf.get(n + ".weight");
      const STensor& s = sf.get(n + ".weight_scale");
      if (t.dtype != "U8" || s.dtype != "F8_E4M3") DIE("glimmer drafter: %s dtypes", n.c_str());
      if (K < 0) K = (int)t.shape[1] * 2;
      if ((int)t.shape[1] * 2 != K) DIE("glimmer drafter: %s K", n.c_str());
      const STensor& g = sf.get(n + ".weight_scale_2");
      const float gv = *(const float*)g.data;
      if (rows && gv != a) DIE("glimmer drafter: %s weight_scale_2 %g differs from its group's %g", n.c_str(), gv, a);
      a = gv;
      rows += t.shape[0];
    }
    w.N = (int)rows; w.K = K; w.alpha_w = a;
    w.q = dalloc<uint8_t>(rows * K / 2);
    w.sfr = dalloc<uint8_t>(rows * K / 16);
    size_t r = 0;
    for (auto& n : names) {
      const STensor& t = sf.get(n + ".weight");
      const STensor& s = sf.get(n + ".weight_scale");
      CK(cudaMemcpy(w.q + r * K / 2, t.data, t.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(w.sfr + r * K / 16, s.data, s.bytes, cudaMemcpyHostToDevice));
      wbytes += t.bytes + s.bytes;
      r += t.shape[0];
    }
    return w;
  };
  fc = fp4({"fc"});
  if (fc.N != D || fc.K != NCTX) DIE("glimmer drafter: fc shape");
  hidden_norm = b16("hidden_norm.weight", D);
  norm = b16("norm.weight", D);
  hproj = b16("candidate_selector.hidden_projection.weight", (size_t)RANK * D);
  pred_cb = b16("candidate_selector.predecessor_codebook", (size_t)gl::VOC * RANK);
  succ_cb = b16("candidate_selector.successor_codebook", (size_t)gl::VOC * RANK);
  for (int l = 0; l < NL; l++) {
    const std::string p = "layers." + std::to_string(l) + ".", a = p + "self_attn.";
    Lyr& y = L[l];
    y.in_ln = b16(p + "input_layernorm.weight", D);
    y.post_ln = b16(p + "post_attention_layernorm.weight", D);
    y.qn = b16(a + "q_norm.weight", DH);
    y.kn = b16(a + "k_norm.weight", DH);
    y.base_attn = b16(p + "attention_conv.base_kernel", 4 * D);
    y.base_mlp = b16(p + "mlp_conv.base_kernel", 4 * D);
    y.kp_attn = b16(p + "attention_conv.kernel_projection.weight", (size_t)KP * D);
    y.kp_mlp = b16(p + "mlp_conv.kernel_projection.weight", (size_t)KP * D);
    y.qkv = fp4({a + "q_proj", a + "k_proj", a + "v_proj"});
    y.kv = y.qkv;  // the k | v rows of the fused weight
    y.kv.q += (size_t)HQ * DH * D / 2; y.kv.sfr += (size_t)HQ * DH * D / 16; y.kv.N = 2 * HKV * DH;
    y.o = fp4({a + "o_proj"});
    y.gu = fp4({p + "mlp.gate_proj", p + "mlp.up_proj"});
    y.d = fp4({p + "mlp.down_proj"});
    if (y.qkv.N != QKVW || y.o.K != HQ * DH || y.gu.N != 2 * I || y.d.K != I) DIE("glimmer drafter: layer %d shapes", l);
  }
  head = target.head;
  head.alpha_w = target.head.alpha_w / target.out_mult;  // raw logits (the Mac drafter's unary scores)
  if (env_int("GL_TILED", 1)) {  // the head shares the target's tiled copy (keyed by its bytes)
    size_t tb = gl_tile(fc);
    for (auto& y : L) tb += gl_tile(y.kv) + gl_tile(y.qkv) + gl_tile(y.o) + gl_tile(y.gu) + gl_tile(y.d);
    fprintf(stderr, "glimmer drafter: tiled weight copies, %.2f GB\n", tb / 1e9);
  }
  const size_t ring = (size_t)NL * n_slots * RING * HKV * DH;
  RK = dalloc<bf16>(ring); RV = dalloc<bf16>(ring);
  CK(cudaMemset(RK, 0, ring * 2)); CK(cudaMemset(RV, 0, ring * 2));
  const size_t B = max_b, R = B * BLK, M = B * (BLK - 1);
  cin = dalloc<bf16>((size_t)max_ctx * NCTX); ch = dalloc<bf16>((size_t)max_ctx * D); cn = dalloc<bf16>((size_t)max_ctx * D);
  ckv = dalloc<bf16>((size_t)max_ctx * 2 * HKV * DH);
  x = dalloc<bf16>(R * D); h = dalloc<bf16>(R * D); h2 = dalloc<bf16>(R * D); kp = dalloc<bf16>(R * KP);
  qkv = dalloc<bf16>(R * QKVW); qb = dalloc<bf16>(R * HQ * DH); at = dalloc<bf16>(R * HQ * DH);
  ao = dalloc<bf16>(R * D); gu = dalloc<bf16>(R * 2 * I); hh = dalloc<bf16>(R * I);
  hn = dalloc<bf16>(M * D); lg = dalloc<bf16>(M * gl::VOC); hp = dalloc<bf16>(M * RANK);
  d_rows = dalloc<int>(3 * (size_t)max_ctx); d_pos = d_rows + max_ctx; d_slot = d_pos + max_ctx;
  d_tok = dalloc<int>(B); d_bpos = dalloc<int>(R); d_bslot = dalloc<int>(R); d_lrows = dalloc<int>(M);
  attn_nz = std::max(1, std::min(16, env_int("GL_DF2_ATTN_SPLIT", 6)));
  trim = env_int("GL_DF2_TRIM", 1) != 0;
  apart = dalloc<float>((size_t)B * HQ * BLK * attn_nz * (DH + 2));
  d_spos = dalloc<int>(B); d_sslot = dalloc<int>(B); d_samp = dalloc<DraftSamp>(B); d_nmax = dalloc<int>(B); d_tree = dalloc<int>(B * (1 + 2 * TMAX));
  d_cand = dalloc<int>(M * 64); d_unary = dalloc<float>(M * 64); d_draft = dalloc<int>(M);
  CK(cudaMallocHost(&h_stage, sizeof(int) * (2 * R + M + 3 * B)));
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "glimmer drafter: %s, %.2f GB of weights (NVFP4 linears), mask %d, rings %.2f GB for %d slots; device total %.2f GB\n",
          dir.c_str(), wbytes / 1e9, mask, 2.0 * ring * 2 / 1e9, n_slots, DevMem::total() / 1e9);
}

void GlDF2::copy_slot(int src, int dst) {
  const size_t b = (size_t)RING * HKV * DH * 2, per_l = (size_t)n_slots * RING * HKV * DH;
  for (int l = 0; l < NL; l++) {
    CK(cudaMemcpyAsync((char*)(RK + l * per_l) + dst * b, (char*)(RK + l * per_l) + src * b, b, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync((char*)(RV + l * per_l) + dst * b, (char*)(RV + l * per_l) + src * b, b, cudaMemcpyDeviceToDevice, st));
  }
}

void GlDF2::append_context(const int* rows, const int* pos, const int* slot, int n) {
  if (n <= 0) return;
  if (n > max_ctx) DIE("glimmer drafter: %d context rows (max %d)", n, max_ctx);
  CK(cudaMemcpyAsync(d_rows, rows, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_pos, pos, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_slot, slot, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  k_gather<<<n, 256, 0, st>>>(tgt->taps, d_rows, cin);
  gl_exact_fp4(cin, fc, ch, nullptr, n, st);
  k_rms<<<n, 256, 0, st>>>(ch, nullptr, hidden_norm, cn, eps);
  const size_t per_l = (size_t)n_slots * RING * HKV * DH;
  for (int l = 0; l < NL; l++) {
    gl_exact_fp4(cn, L[l].kv, ckv, nullptr, n, st);
    k_qk<<<dim3(2 * HKV, n), DH, 0, st>>>(ckv, 2 * HKV * DH, 0, L[l].qn, L[l].kn, d_pos, d_slot, theta, eps, nullptr,
                                         RK + l * per_l, RV + l * per_l);
  }
  CK(cudaStreamSynchronize(st));  // the host arrays are the caller's
}

void GlDF2::propose(const int* anchor, const int* pos, const int* slot, int B, int* out, const DraftSamp* samp,
                    const int* nmax, int* tout) {
  if (B <= 0) return;
  if (nmax) CK(cudaMemcpyAsync(d_nmax, nmax, sizeof(int) * B, cudaMemcpyHostToDevice, st));
  if (samp) CK(cudaMemcpyAsync(d_samp, samp, sizeof(DraftSamp) * B, cudaMemcpyHostToDevice, st));
  if (B > max_b) DIE("glimmer drafter: %d sequences > %d", B, max_b);
  // a tree of n nodes reaches depth n at most: its head, candidates and selector rows stop there (GL_DF2_TRIM, default
  // 1; drafter-only and the same trees: at 4 sequences x 7 nodes the head reads 28 rows instead of 60)
  int steps = BLK - 1;
  if (tout && nmax && trim) {
    int dm = 1;
    for (int s = 0; s < B; s++) dm = std::max(dm, nmax[s]);
    steps = std::min(steps, dm);
  }
  const int R = B * BLK, M = B * steps;
  int *bp = h_stage, *bs = bp + R, *lr = bs + R, *an = lr + M, *sp = an + B, *ss = sp + B;
  for (int s = 0; s < B; s++) {
    for (int j = 0; j < BLK; j++) {
      bp[s * BLK + j] = pos[s] + j;
      bs[s * BLK + j] = slot[s];
      if (j && j <= steps) lr[s * steps + j - 1] = s * BLK + j;
    }
    an[s] = anchor[s]; sp[s] = pos[s]; ss[s] = slot[s];
  }
  CK(cudaMemcpyAsync(d_bpos, bp, R * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_bslot, bs, R * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_lrows, lr, M * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_tok, an, B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_spos, sp, B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_sslot, ss, B * 4, cudaMemcpyHostToDevice, st));
  k_embed<<<R, 256, 0, st>>>(d_tok, mask, tgt->emb_q, tgt->emb_s, tgt->emb_a, x);
  const size_t per_l = (size_t)n_slots * RING * HKV * DH;
  const dim3 cg(cdiv(D, 256), R);
  for (int l = 0; l < NL; l++) {
    const Lyr& y = L[l];
    bf16 *kr = RK + l * per_l, *vr = RV + l * per_l;
    k_rms<<<R, 256, 0, st>>>(x, nullptr, y.in_ln, h, eps);
    dgemm(h, y.kp_attn, kp, R, KP, D, st);
    k_dyn_conv<<<cg, 256, 0, st>>>(h, kp, y.base_attn, 0, nullptr, h2);
    gl_exact_fp4(h2, y.qkv, qkv, nullptr, R, st);
    k_qk<<<dim3(HQ + 2 * HKV, R), DH, 0, st>>>(qkv, QKVW, 1, y.qn, y.kn, d_bpos, d_bslot, theta, eps, qb, kr, vr);
    if (attn_nz > 1) {  // split-K over the window (the key range is <= WINDOW + BLK - 1 keys)
      const int chunk = (RING + attn_nz - 1) / attn_nz;
      k_attn<<<dim3(B, HKV, attn_nz), 128, 0, st>>>(qb, kr, vr, d_sslot, d_spos, at, apart, (chunk + 31) / 32 * 32);
      k_attn_comb<<<B * HQ * BLK, DH, 0, st>>>(apart, attn_nz, at);
    } else
      k_attn<<<dim3(B, HKV), 128, 0, st>>>(qb, kr, vr, d_sslot, d_spos, at);
    gl_exact_fp4(at, y.o, ao, nullptr, R, st);
    k_dyn_conv<<<cg, 256, 0, st>>>(ao, kp, y.base_attn, 1, x, x);
    k_rms<<<R, 256, 0, st>>>(x, nullptr, y.post_ln, h, eps);
    dgemm(h, y.kp_mlp, kp, R, KP, D, st);
    k_dyn_conv<<<cg, 256, 0, st>>>(h, kp, y.base_mlp, 0, nullptr, h2);
    gl_exact_fp4(h2, y.gu, gu, nullptr, R, st);
    k_silu<<<dim3(cdiv(I, 256), R), 256, 0, st>>>(gu, hh);
    gl_exact_fp4(hh, y.d, ao, nullptr, R, st);
    k_dyn_conv<<<cg, 256, 0, st>>>(ao, kp, y.base_mlp, 1, x, x);
  }
  k_rms<<<M, 256, 0, st>>>(x, d_lrows, norm, hn, eps);
  gl_exact_fp4(hn, head, lg, nullptr, M, st);
  k_topk<<<M, 1024, 0, st>>>(lg, gl::VOC, gl::VOC, kc, d_cand, d_unary);
  dgemm(hn, hproj, hp, M, RANK, D, st);
  if (tout) {
    k_tree<<<B, 256, 0, st>>>(d_cand, d_unary, hp, pred_cb, succ_cb, d_tok, steps, kc, samp ? d_samp : nullptr, cpl_mult,
                              cpl_cap, cpl_noise, d_nmax, tree_children, tree_tau, tree_tau_s, d_tree);
    CK(cudaMemcpyAsync(tout, d_tree, sizeof(int) * B * (1 + 2 * TMAX), cudaMemcpyDeviceToHost, st));
  } else {
    k_select<<<B, 256, 0, st>>>(d_cand, d_unary, hp, pred_cb, succ_cb, d_tok, steps, kc, d_draft, samp ? d_samp : nullptr,
                                cpl_mult, cpl_cap, cpl_noise);
    CK(cudaMemcpyAsync(out, d_draft, (size_t)M * 4, cudaMemcpyDeviceToHost, st));
  }
  CK(cudaStreamSynchronize(st));
}

void Drafter::load(const std::string& dir, GlModel& target, int max_seqs, int max_ctx_rows) {
  max_ctx = max_ctx_rows;
  block = env_int("DRAFT_BLOCK", GlDF2::BLK);
  if (block != GlDF2::BLK) DIE("glimmer drafter: DRAFT_BLOCK must be %d (the assistant's block)", GlDF2::BLK);
  fixed_k = std::max(1, std::min(env_int("DRAFT_K", GlDF2::BLK - 1), GlDF2::BLK - 1));
  max_seqs_draft = env_int("DRAFT_SEQS", 64);
  coupled = env_int("GL_COUPLED", 1) != 0;
  tree_nodes = std::min(GlDF2::TMAXN - 1, env_int("GL_TREE", 31));  // nodes besides the root (0: chains; 31 since r15)
  tree_rows = std::min(env_int("GL_TREE_BUDGET", 32), max_seqs * GlDF2::BLK);  // verify rows a step's trees share (the
                                                                                // server sizes logits for BLK a sequence)
  tree_cap = std::max(2, target.max_tree);
  tree_min = std::max(1, env_int("GL_TREE_MIN", 1));  // was 7: 64 sequences x 8 rows overran GL_TREE_ROWS (256)
  df2.tree_children = std::max(1, env_int("GL_TREE_CHILDREN", 6));
  df2.tree_tau = env_int("GL_TREE_TAU", 100) / 100.f;     // greedy requests (r18: 1.6 made greedy trees bushy)
  df2.tree_tau_s = env_int("GL_TREE_TAU_S", 160) / 100.f;
  // coupled drafts' logit scale: z = GL_CPL_MULT x score (capped by GL_CPL_CAP x tanh when > 0); Gumbel x GL_CPL_NOISE.
  // Any value is lossless (the target samples plainly); only acceptance changes. Defaults: raw selector scores, as
  // Mia's TensorFold port (TF_MG_DF2_OUT_MULT 1, SOFTCAP 0, NOISE 1).
  if (const char* e = getenv("GL_CPL_MULT")) df2.cpl_mult = (float)atof(e);
  df2.kc = std::max(16, std::min(64, env_int("GL_DF2_TOPK", 64)));  // candidates a depth (the checkpoint's 16 .. 64)
  if (const char* e = getenv("GL_CPL_CAP")) df2.cpl_cap = (float)atof(e);
  if (const char* e = getenv("GL_CPL_NOISE")) df2.cpl_noise = (float)atof(e);
  target.enable_spec();
  df2.load(dir, target, max_seqs, max_ctx_rows, target.max_slots + target.n_snap);
  ctl.assign(target.max_slots, SlotCtl());
  fprintf(stderr, "glimmer drafter: block %d, %d drafts a round, none above %d decoding sequences, sampled requests: %s; "
          "trees: %d nodes (budget %d rows a step, min %d), %d children, tau %.2f / sampled %.2f; coupling x%.4f cap %.1f noise %.2f, %d candidates a depth\n",
          block, fixed_k, max_seqs_draft, coupled ? "coupled Gumbel drafts" : "greedy drafts", tree_nodes, tree_rows,
          tree_min, df2.tree_children, df2.tree_tau, df2.tree_tau_s, df2.cpl_mult, df2.cpl_cap, df2.cpl_noise, df2.kc);
}

void Drafter::draft(const int* slot, const int* pos, const int* bonus, int S, int* out) {
  nd.assign(S, 0);
  tcount.clear();
  q_on = false;
  for (int i = 0; i < S; i++) {  // the previous round's verdict, from how far the slot advanced
    SlotCtl& c = ctl[slot[i]];
    const int adv = pos[i] - c.last_pos;
    if (c.last_pos >= 0 && c.last_k > 0 && adv >= 1 && adv <= c.last_k + 1) {
      n_rounds++; n_drafted += c.last_k; n_accepted += adv - 1;
    }
  }
  const int k = S > max_seqs_draft ? 0 : fixed_k;
  std::vector<int> a_anchor, a_pos, a_slot, act;
  for (int i = 0; i < S; i++) {
    ctl[slot[i]].last_pos = pos[i];
    ctl[slot[i]].last_k = k;
    nd[i] = k;
    if (k) { act.push_back(i); a_anchor.push_back(bonus[i]); a_pos.push_back(pos[i]); a_slot.push_back(slot[i]); }
  }
  const int B = (int)act.size();
  if (!B) return;
  std::vector<int> hd((size_t)B * (GlDF2::BLK - 1));
  // coupled drafts for the sampled requests (the scheduler's samp: one entry per decoder, temp 0 = greedy)
  std::vector<DraftSamp> as;
  if (coupled && !samp.empty()) {
    as.resize(B);
    bool any = false;
    for (int j = 0; j < B; j++) as[j] = samp[act[j]], any |= as[j].temp >= 1e-5f;
    if (!any) as.clear();
  }
  if (tree_nodes > 0) {  // token trees: nodes per sequence from the step's verify-row budget
    // the target's tree scratch holds tree_cap rows a step (GlModel::max_tree): never plan past it
    const int per = std::max(1, std::min(std::max(tree_min, std::min(tree_nodes, tree_rows / B - 1)), tree_cap / B - 1));
    std::vector<int> nm(B, per), to((size_t)B * (1 + 2 * TMAX));
    df2.propose(a_anchor.data(), a_pos.data(), a_slot.data(), B, hd.data(), as.empty() ? nullptr : as.data(), nm.data(), to.data());
    tcount.assign(S, 0);
    ttok.assign((size_t)S * TMAX, 0);
    tpar.assign((size_t)S * TMAX, -1);
    for (int j = 0; j < B; j++) {
      const int* o = to.data() + (size_t)j * (1 + 2 * TMAX);
      const int i = act[j], c = std::max(1, std::min(o[0], TMAX));
      tcount[i] = c;
      for (int n = 0; n < c; n++) ttok[(size_t)i * TMAX + n] = o[1 + n], tpar[(size_t)i * TMAX + n] = o[1 + TMAX + n];
      nd[i] = c - 1;
    }
    return;
  }
  df2.propose(a_anchor.data(), a_pos.data(), a_slot.data(), B, hd.data(), as.empty() ? nullptr : as.data());
  for (int j = 0; j < B; j++)
    for (int s = 0; s < k; s++) out[(size_t)act[j] * (block - 1) + s] = hd[(size_t)j * (GlDF2::BLK - 1) + s];
}
