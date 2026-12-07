// Inkling 2 Mini kernels for GB10 (sm_121a). Reference arithmetic: the Metal port (inferd branch `inkling`,
// kernels/model/inkling.metal) and transformers 5.24 inkling2_loop. Every kernel computes in fp32; bf16 appears only at
// the inputs / outputs of the linears and in the K/V cache.
#include "ink_kernels.h"
#include "quant.cuh"
#include "gemm.h"
#include <cuda_fp4.h>

using namespace ink;


namespace {
__device__ __forceinline__ float bf(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  return v;
}
__device__ __forceinline__ float sigm(float x) { return 1.f / (1.f + expf(-x)); }
// K/V row of (sequence, slot, key position): a page-table row per sequence (global apps) or a per-slot ring
__device__ __forceinline__ size_t kvrow(const inkk::KvMap& m, int sq, int slot, int key) {
  if (m.bt) return (size_t)m.bt[(size_t)sq * m.mp + key / KPAGE] * KPAGE + key % KPAGE;
  // sliding: a long chunk's own rows live in the step scratch (after the rings) until k_ring_store
  if (key >= m.thr[sq]) return m.scr0 + (size_t)(m.srow0[sq] + key - m.thr[sq]);
  return (size_t)slot * m.cap + key % m.cap;
}
// fp8 K/V (`fast`, KV8=1): e4m3 with fixed power-of-two scales. Keys are L2-clipped per head (|k| <= 22.63) and values
// RMS-normed per head (|v| <= sqrt(128) = 11.3), so k x 16 and v x 32 stay below e4m3's 448 without a stored scale.
constexpr float KS8 = 16.f, VS8 = 32.f;
__device__ __forceinline__ float e4m3_f(uint32_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}
__device__ __forceinline__ uint8_t f_e4m3(float x) { return (uint8_t)__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3); }
// n block sums at once over 256 threads (each: warp sum, then the 8 warp partials in order); red holds 8 n floats
template <int MAXN>
__device__ __forceinline__ void bsum(float (&v)[MAXN], int n, float* red) {
  const int lane = threadIdx.x & 31, w = threadIdx.x >> 5;
#pragma unroll
  for (int j = 0; j < MAXN; j++)
    if (j < n) {
      float t = warp_sum(v[j]);
      if (lane == 0) red[j * 8 + w] = t;
    }
  __syncthreads();
#pragma unroll
  for (int j = 0; j < MAXN; j++)
    if (j < n) {
      float t = 0;
      for (int i = 0; i < 8; i++) t += red[j * 8 + i];
      v[j] = t;
    }
  __syncthreads();
}
constexpr int PT = D / 256;  // 9 columns per thread
static_assert(D % 256 == 0, "D");

// ---------------------------------------------------------------------------------------------------------- embed
__global__ __launch_bounds__(256) void k_embed(const int* tok, const bf16* E, const bf16* w, float* X) {
  __shared__ float red[8];
  const int r = blockIdx.x, tid = threadIdx.x;
  const int t = tok[r];
  const bf16* e = E + (size_t)(t >= 0 && t < VU ? t : 0) * D;  // ids >= VU: image rows, overwritten (emb_rows)
  float v[PT], ss[1] = {0.f};
#pragma unroll
  for (int k = 0; k < PT; k++) {
    v[k] = bf(e[tid + 256 * k]);
    ss[0] = fmaf(v[k], v[k], ss[0]);
  }
  bsum<1>(ss, 1, red);
  const float rs = rsqrtf(ss[0] / D + EPS);
#pragma unroll
  for (int k = 0; k < PT; k++) X[(size_t)r * D + tid + 256 * k] = bf(w[tid + 256 * k]) * (v[k] * rs);
}

// ---------------------------------------------------------------------------------------------------------- row
__global__ __launch_bounds__(256) void k_row(inkk::RowArgs a, inkk::Step s) {
  __shared__ float red[8 * 24];
  const int r = blockIdx.x, tid = threadIdx.x;
  const size_t ro = (size_t)r * D;
  float p[PT];
  if (a.conv) {
    const int sq = s.rseq[r], loc = r - s.srow0[sq];
    const float* st = a.st + ((size_t)s.sslot[sq] * NAPPS + a.app) * 3 * D;
    const float div = sqrtf(5.f);
#pragma unroll
    for (int k = 0; k < PT; k++) {
      const int d = tid + 256 * k;
      float x[4];
#pragma unroll
      for (int j = 0; j < 4; j++) {
        const int lag = 3 - j;
        if (lag <= loc) {
          const size_t i = (size_t)(r - lag) * D + d;
          x[j] = a.xf32 ? ((const float*)a.X)[i] : bf(((const bf16*)a.X)[i]);
        } else {
          x[j] = st[(3 - (lag - loc)) * D + d];
        }
      }
      if (a.upd) {  // one row per sequence: this thread owns the column's state (k_conv_state's result)
        float* sw = const_cast<float*>(st);
        sw[d] = x[1]; sw[D + d] = x[2]; sw[2 * D + d] = x[3];
      }
      float acc = 0.f;
#pragma unroll
      for (int j = 0; j < 4; j++) acc = fmaf(a.cw[d * 4 + j], x[j], acc);
      const float y = (acc + x[3]) / div;
      p[k] = a.base ? a.base[ro + d] + y : y;
      a.P[ro + d] = p[k];
    }
  } else {
#pragma unroll
    for (int k = 0; k < PT; k++) p[k] = a.P[ro + tid + 256 * k];
  }
  if (a.copy_to) {
#pragma unroll
    for (int k = 0; k < PT; k++) a.copy_to[ro + tid + 256 * k] = p[k];
  }
  float o[4][PT];
  int nout = 1;
  if (a.nq == 0) {
#pragma unroll
    for (int k = 0; k < PT; k++) o[0][k] = p[k];
  } else {
    const int ns = a.nb + 1;
    float sv[5][PT];
#pragma unroll
    for (int i = 0; i < 5; i++)
      if (i < ns) {
#pragma unroll
        for (int k = 0; k < PT; k++)
          sv[i][k] = i < a.nb ? a.blocks[(size_t)i * a.bstride + ro + tid + 256 * k] : p[k];
      }
    float ss[5];
#pragma unroll
    for (int i = 0; i < 5; i++) {
      ss[i] = 0.f;
      if (i < ns)
#pragma unroll
        for (int k = 0; k < PT; k++) ss[i] = fmaf(sv[i][k], sv[i][k], ss[i]);
    }
    bsum<5>(ss, ns, red);
#pragma unroll
    for (int i = 0; i < 5; i++)
      if (i < ns) {
        const float iv = rsqrtf(ss[i] / D + EPS);
#pragma unroll
        for (int k = 0; k < PT; k++) sv[i][k] *= iv;
      }
    float sc[20];
#pragma unroll
    for (int q = 0; q < 4; q++)
#pragma unroll
      for (int i = 0; i < 5; i++) {
        sc[q * 5 + i] = 0.f;
        if (q < a.nq && i < ns) {
          const float* qv = a.Qw + (size_t)q * D;
#pragma unroll
          for (int k = 0; k < PT; k++) sc[q * 5 + i] = fmaf(qv[tid + 256 * k], sv[i][k], sc[q * 5 + i]);
        }
      }
    bsum<20>(sc, 20, red);
    const float scale = rsqrtf((float)D);
#pragma unroll
    for (int q = 0; q < 4; q++)
      if (q < a.nq) {
        float m = -INFINITY, z = 0.f, c[5];
#pragma unroll
        for (int i = 0; i < 5; i++)
          if (i < ns) { c[i] = sc[q * 5 + i] * scale; m = fmaxf(m, c[i]); }
#pragma unroll
        for (int i = 0; i < 5; i++)
          if (i < ns) { c[i] = expf(c[i] - m); z += c[i]; }
#pragma unroll
        for (int k = 0; k < PT; k++) {
          float acc = 0.f;
#pragma unroll
          for (int i = 0; i < 5; i++)
            if (i < ns) acc = fmaf(c[i] / z, sv[i][k], acc);
          o[q][k] = acc;
        }
      }
    nout = a.nq;
  }
  if (a.O) {
#pragma unroll
    for (int q = 0; q < 4; q++)
      if (q < nout)
#pragma unroll
        for (int k = 0; k < PT; k++) a.O[(size_t)q * a.ostride + ro + tid + 256 * k] = o[q][k];
  }
  if (a.nnorm) {
    float ss[3];
#pragma unroll
    for (int q = 0; q < 3; q++) {
      ss[q] = 0.f;
      if (q < a.nnorm)
#pragma unroll
        for (int k = 0; k < PT; k++) ss[q] = fmaf(o[q][k], o[q][k], ss[q]);
    }
    bsum<3>(ss, a.nnorm, red);
#pragma unroll
    for (int q = 0; q < 3; q++)
      if (q < a.nnorm) {
        const float rs = rsqrtf(ss[q] / D + EPS);
#pragma unroll
        for (int k = 0; k < PT; k++) {
          const int d = tid + 256 * k;
          const float y = bf(a.gam[q][d]) * (o[q][k] * rs);
          a.Y[q][ro + d] = __float2bfloat16(y);
          if (q == 0 && a.Yf) a.Yf[ro + d] = y;
        }
      }
  }
}

// ---------------------------------------------------------------------------------------------------------- conv state
// A verify block (sspec[sq] != 0) leaves the state alone and writes its rows' inputs to the slot's tape instead
// (tape [slot][app][TAPE][C]); k_conv_commit folds the accepted rows in at the start of the slot's next step.
__global__ void k_conv_state(const void* X, int xf32, int ld, float* stk, int C, int app, inkk::Step s, const int* sspec,
                             float* tape) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, sq = blockIdx.y;
  if (c >= C) return;
  const int r0 = s.srow0[sq], n = s.srow0[sq + 1] - r0;
  if (tape && sspec[sq]) {
    float* tp = tape + ((size_t)s.sslot[sq] * NAPPS + app) * TAPE * C;
    for (int i = 0; i < min(n, TAPE); i++) {
      const size_t j = (size_t)(r0 + i) * ld + c;
      tp[(size_t)i * C + c] = xf32 ? ((const float*)X)[j] : bf(((const bf16*)X)[j]);
    }
    return;
  }
  float* st = stk + ((size_t)s.sslot[sq] * NAPPS + app) * 3 * C;
  const float old[3] = {st[c], st[C + c], st[2 * C + c]};
  float nw[3];
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int k = n - 3 + i;
    if (k >= 0) {
      const size_t j = (size_t)(r0 + k) * ld + c;
      nw[i] = xf32 ? ((const float*)X)[j] : bf(((const bf16*)X)[j]);
    } else {
      nw[i] = old[3 + k];
    }
  }
#pragma unroll
  for (int i = 0; i < 3; i++) st[i * C + c] = nw[i];
}

// state <- the last 3 of (state, tape rows [0, npend)) for every app of each sequence with npend > 0
__global__ void k_conv_commit(float* stk, const float* tape, int C, const int* sslot, const int* snpend) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, app = blockIdx.y, sq = blockIdx.z, n = snpend[sq];
  if (c >= C || n <= 0) return;
  float* st = stk + ((size_t)sslot[sq] * NAPPS + app) * 3 * C;
  const float* tp = tape + ((size_t)sslot[sq] * NAPPS + app) * TAPE * C;
  const float old[3] = {st[c], st[C + c], st[2 * C + c]};
#pragma unroll
  for (int i = 0; i < 3; i++) {
    const int k = n - 3 + i;
    st[i * C + c] = k >= 0 ? tp[(size_t)k * C + c] : old[3 + k];
  }
}
// drafter taps: taps[r][j][D] (bf16) <- X[r][D]
__global__ void k_tap(const void* X, int xf32, bf16* taps, int j) {
  const int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (d >= D) return;
  const size_t i = (size_t)r * D + d;
  taps[((size_t)r * 4 + j) * D + d] = xf32 ? __float2bfloat16(((const float*)X)[i]) : ((const bf16*)X)[i];
}

// ---------------------------------------------------------------------------------------------------------- gates
// gate input factors: rsb[r] = {rsqrt(mean h^2 + eps), rsqrt(mean m^2 + eps)}
// All gate kernels take a set of up to 3 independent gates (blockIdx.z): a looped layer's q / k / v gates run together.
__global__ __launch_bounds__(256) void k_gate_rs(inkk::GateSet a) {
  const int gi = blockIdx.z;
  const float *Hs = a.Hs[gi], *M = a.M[gi];
  float *dd = a.dd + gi * a.dstride, *ssq = a.ssq + gi * a.sstride, *rsb = ssq + a.roff;
  __shared__ float red[16];
  const int r = blockIdx.x, tid = threadIdx.x;
  float ss[2] = {0.f, 0.f};
#pragma unroll
  for (int k = 0; k < PT; k++) {
    const float h = Hs[(size_t)r * D + tid + 256 * k], m = M[(size_t)r * D + tid + 256 * k];
    ss[0] = fmaf(h, h, ss[0]);
    ss[1] = fmaf(m, m, ss[1]);
  }
  bsum<2>(ss, 2, red);
  if (tid == 0) { rsb[2 * r] = rsqrtf(ss[0] / D + EPS); rsb[2 * r + 1] = rsqrtf(ss[1] / D + EPS); }
}
// d[r][o] = Wd[o] . [h ih, m im] (f32): 4 rows per block (staged in shared memory), one output per warp, 8 per block
__global__ __launch_bounds__(256) void k_gate_down(inkk::GateSet a, int T) {
  const int gi = blockIdx.z;
  const float *Hs = a.Hs[gi], *M = a.M[gi];
  float *dd = a.dd + gi * a.dstride, *ssq = a.ssq + gi * a.sstride, *rsb = ssq + a.roff;
  const bf16* Wd = a.Wd[gi];
  extern __shared__ __align__(16) float gs4[];  // [4][2D]
  const int r0 = blockIdx.x * 4, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nr = min(4, T - r0);
  for (int i = tid; i < 4 * D; i += 256) {
    const int rr = i / D, d = i % D;
    float h = 0.f, m = 0.f;
    if (rr < nr) {
      h = Hs[(size_t)(r0 + rr) * D + d] * rsb[2 * (r0 + rr)];
      m = M[(size_t)(r0 + rr) * D + d] * rsb[2 * (r0 + rr) + 1];
    }
    gs4[rr * 2 * D + d] = h;
    gs4[rr * 2 * D + D + d] = m;
  }
  __syncthreads();
  const int per = RANK / gridDim.y;
  for (int o = blockIdx.y * per + w; o < (blockIdx.y + 1) * per; o += 8) {
    const bf16* wr = Wd + (size_t)o * 2 * D;
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = lane * 8; k < 2 * D; k += 256) {
      const uint4 u = *(const uint4*)(wr + k);
      const bf16* wb = (const bf16*)&u;
      // 2026-11-30: the lane's 8 staged inputs per row as two float4 reads (scalar reads at a lane stride of 8 floats were
      // an 8-way bank conflict); the same operands in the same fma order
      float xv[4][8];
#pragma unroll
      for (int rr = 0; rr < 4; rr++) {
        const float4 a0 = *(const float4*)&gs4[rr * 2 * D + k], a1 = *(const float4*)&gs4[rr * 2 * D + k + 4];
        xv[rr][0] = a0.x; xv[rr][1] = a0.y; xv[rr][2] = a0.z; xv[rr][3] = a0.w;
        xv[rr][4] = a1.x; xv[rr][5] = a1.y; xv[rr][6] = a1.z; xv[rr][7] = a1.w;
      }
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float wv = bf(wb[i]);
#pragma unroll
        for (int rr = 0; rr < 4; rr++) acc[rr] = fmaf(wv, xv[rr][i], acc[rr]);
      }
    }
#pragma unroll
    for (int rr = 0; rr < 4; rr++) {
      const float v = warp_sum(acc[rr]);
      if (lane == 0 && rr < nr) dd[(size_t)(r0 + rr) * RANK + o] = v;
    }
  }
}
// Prefill-sized steps (2026-11-30): k_gate_down register-tiled, bit for bit. A block takes 16 rows x 32 outputs (a warp 16
// rows x 4 outputs) and walks K = 2D in tiles of 256 staged in shared memory (the scaled inputs, exactly gs4's values, and
// the weights). Lane l reads positions 256 j + 8 l + i of tile j, the positions it summed in k_gate_down, in the same order,
// then the same warp_sum: the same bits, with 4x less weight traffic (590 KB of weights per 16 rows, not per 4).
constexpr int GT_R = 16, GT_O = 32, GT_K = 256;
__global__ __launch_bounds__(256) void k_gate_down_t(inkk::GateSet a, int T) {
  const int gi = blockIdx.z;
  const float *Hs = a.Hs[gi], *M = a.M[gi];
  float *dd = a.dd + gi * a.dstride, *ssq = a.ssq + gi * a.sstride, *rsb = ssq + a.roff;
  const bf16* Wd = a.Wd[gi];
  __shared__ __align__(16) float xs[GT_R][GT_K];
  __shared__ __align__(16) bf16 ws[GT_O][GT_K];
  const int r0 = blockIdx.x * GT_R, o0 = blockIdx.y * GT_O, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int nr = min(GT_R, T - r0);
  float acc[GT_R][4];
#pragma unroll
  for (int rr = 0; rr < GT_R; rr++) acc[rr][0] = acc[rr][1] = acc[rr][2] = acc[rr][3] = 0.f;
  for (int k0 = 0; k0 < 2 * D; k0 += GT_K) {
    __syncthreads();
    const bool mh = k0 >= D;  // tiles never straddle h / m: D = 9 x 256
    for (int i = tid; i < GT_R * GT_K; i += 256) {
      const int rr = i / GT_K, d = (k0 % D) + i % GT_K;
      float v = 0.f;
      if (rr < nr) v = mh ? M[(size_t)(r0 + rr) * D + d] * rsb[2 * (r0 + rr) + 1] : Hs[(size_t)(r0 + rr) * D + d] * rsb[2 * (r0 + rr)];
      xs[rr][i % GT_K] = v;
    }
    for (int i = tid; i < GT_O * GT_K / 8; i += 256) {
      const int oo = i / (GT_K / 8), c = (i % (GT_K / 8)) * 8;
      *(uint4*)&ws[oo][c] = *(const uint4*)(Wd + (size_t)(o0 + oo) * 2 * D + k0 + c);
    }
    __syncthreads();
    float wv[4][8];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = *(const uint4*)&ws[w * 4 + q][lane * 8];
      const bf16* wb = (const bf16*)&u;
#pragma unroll
      for (int i = 0; i < 8; i++) wv[q][i] = bf(wb[i]);
    }
#pragma unroll
    for (int rr = 0; rr < GT_R; rr++) {
      const float4 a0 = *(const float4*)&xs[rr][lane * 8], a1 = *(const float4*)&xs[rr][lane * 8 + 4];
      const float xv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[rr][q] = fmaf(wv[q][i], xv[i], acc[rr][q]);
    }
  }
#pragma unroll
  for (int rr = 0; rr < GT_R; rr++)
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float v = warp_sum(acc[rr][q]);
      if (lane == 0 && rr < nr) dd[(size_t)(r0 + rr) * RANK + o0 + w * 4 + q] = v;
    }
}
// out = (1 - tanh(Wf d)) h + tanh(Wg d) m: one thread per column, grid (D / 256, ceil(T / RT)); the per-block sums of
// squares of each row go to ssq[r][blockIdx.x] (summed in order by k_gate_norm: deterministic)
template <int RT>
__global__ __launch_bounds__(256) void k_gate_mix(inkk::GateSet a, int T) {
  const int gi = blockIdx.z;
  const float *Hs = a.Hs[gi], *M = a.M[gi];
  float *dd = a.dd + gi * a.dstride, *ssq = a.ssq + gi * a.sstride, *rsb = ssq + a.roff;
  const bf16 *Wf = a.Wf[gi], *Wg = a.Wg[gi];
  float* O = a.O[gi];
  __shared__ float ds[RT][RANK];
  __shared__ float red[8 * RT];
  const int r0 = blockIdx.y * RT, tid = threadIdx.x, nr = min(RT, T - r0), c = blockIdx.x * 256 + tid;
  for (int i = tid; i < RT * RANK; i += 256) ds[i / RANK][i % RANK] = i / RANK < nr ? dd[(size_t)(r0 + i / RANK) * RANK + i % RANK] : 0.f;
  __syncthreads();
  float f[RT], g[RT], ss[RT];
#pragma unroll
  for (int rr = 0; rr < RT; rr++) f[rr] = g[rr] = ss[rr] = 0.f;
  const uint4* wf = (const uint4*)(Wf + (size_t)c * RANK);
  const uint4* wg = (const uint4*)(Wg + (size_t)c * RANK);
#pragma unroll 2
  for (int q = 0; q < RANK / 8; q++) {
    const uint4 a = wf[q], b = wg[q];
    const bf16* fa = (const bf16*)&a;
    const bf16* gb = (const bf16*)&b;
#pragma unroll
    for (int i = 0; i < 8; i++) {
      const float fw = bf(fa[i]), gw = bf(gb[i]);
#pragma unroll
      for (int rr = 0; rr < RT; rr++) {
        f[rr] = fmaf(fw, ds[rr][q * 8 + i], f[rr]);
        g[rr] = fmaf(gw, ds[rr][q * 8 + i], g[rr]);
      }
    }
  }
#pragma unroll
  for (int rr = 0; rr < RT; rr++)
    if (rr < nr) {
      const size_t i = (size_t)(r0 + rr) * D + c;
      const float out = (1.f - tanhf(f[rr])) * Hs[i] + tanhf(g[rr]) * M[i];
      O[i] = out;
      ss[rr] = out * out;
    }
  bsum<RT>(ss, RT, red);
  if (tid == 0)
#pragma unroll
    for (int rr = 0; rr < RT; rr++)
      if (rr < nr) ssq[(size_t)(r0 + rr) * 16 + blockIdx.x] = ss[rr];
}
// Y = bf16(gam * O * rsqrt(mean(O^2) + eps)) (+ f32 copy); grid (D / 256, T)
__global__ void k_gate_norm(inkk::GateSet a) {
  const int gi = blockIdx.z;
  const float *O = a.O[gi], *ssq = a.ssq + gi * a.sstride;
  const bf16* gam = a.gam[gi];
  bf16* Y = a.Y[gi];
  float* Yf = a.Yf[gi];
  const int c = blockIdx.x * 256 + threadIdx.x, r = blockIdx.y;
  float t = 0.f;
  for (int i = 0; i < D / 256; i++) t += ssq[(size_t)r * 16 + i];
  const float rs = rsqrtf(t / D + EPS);
  const size_t i = (size_t)r * D + c;
  const float y = bf(gam[c]) * (O[i] * rs);
  Y[i] = __float2bfloat16(y);
  if (Yf) Yf[i] = y;
}

// ---- prefill-sized steps (T > 64): the f32 x bf16 products of the gates and the router on tensor cores. The f32 input
// is split hi = bf16(x), lo = bf16(x - hi) (rows [0, T) and [T, 2T) of one bf16 GEMM, fp32 accumulate) and the two
// halves are added: the scheme the prefill attention already uses for q and P.
__global__ void k_hilo(const float* X, int T, int K, bf16* A2) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (size_t)T * K) return;
  const float x = X[i];
  const bf16 h = __float2bfloat16(x);
  A2[i] = h;
  A2[(size_t)T * K + i] = __float2bfloat16(x - bf(h));
}
// gate input [h rms(h), m rms(m)] (k_gate_rs's factors, k_gate_down's input) as hi / lo rows [2T][2D]
__global__ __launch_bounds__(256) void k_gate_cat_hilo(const float* Hs, const float* M, int T, bf16* A2) {
  __shared__ float red[16];
  const int r = blockIdx.x, tid = threadIdx.x;
  float ss[2] = {0.f, 0.f};
#pragma unroll
  for (int k = 0; k < PT; k++) {
    const float h = Hs[(size_t)r * D + tid + 256 * k], m = M[(size_t)r * D + tid + 256 * k];
    ss[0] = fmaf(h, h, ss[0]);
    ss[1] = fmaf(m, m, ss[1]);
  }
  bsum<2>(ss, 2, red);
  const float ih = rsqrtf(ss[0] / D + EPS), im = rsqrtf(ss[1] / D + EPS);
#pragma unroll
  for (int k = 0; k < PT; k++) {
    const int d = tid + 256 * k;
    const float v[2] = {Hs[(size_t)r * D + d] * ih, M[(size_t)r * D + d] * im};
#pragma unroll
    for (int j = 0; j < 2; j++) {
      const bf16 h = __float2bfloat16(v[j]);
      A2[(size_t)r * 2 * D + j * D + d] = h;
      A2[(size_t)(T + r) * 2 * D + j * D + d] = __float2bfloat16(v[j] - bf(h));
    }
  }
}
__global__ void k_add2(const float* O2, int T, int N, float* out) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < (size_t)T * N) out[i] = O2[i] + O2[(size_t)T * N + i];
}
// out = (1 - tanh(f)) h + tanh(g) m with f, g = the hi + lo halves of F2 / G2 [2T][D]; ssq as k_gate_mix
__global__ __launch_bounds__(256) void k_gate_mix2(const float* F2, const float* G2, const float* Hs, const float* M,
                                                  float* O, float* ssq, int T) {
  __shared__ float red[8];
  const int r = blockIdx.y, c = blockIdx.x * 256 + threadIdx.x;
  const size_t i = (size_t)r * D + c, j = (size_t)(T + r) * D + c;
  const float f = F2[i] + F2[j], g = G2[i] + G2[j];
  const float out = (1.f - tanhf(f)) * Hs[i] + tanhf(g) * M[i];
  O[i] = out;
  float ss[1] = {out * out};
  bsum<1>(ss, 1, red);
  if (threadIdx.x == 0) ssq[(size_t)r * 16 + blockIdx.x] = ss[0];
}
// ---- stable counting sort of the pairs by expert for large R: per-chunk histograms, bases, scatter (k_moe_sort's result)
__global__ __launch_bounds__(NE) void k_sort_hist(const int* idx, int R, int* hist) {
  __shared__ int sidx[1024];
  const int e = threadIdx.x, b = blockIdx.x * 1024, n = min(1024, R - b);
  for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
  __syncthreads();
  int c = 0;
  for (int i = 0; i < n; i++) c += sidx[i] == e;
  hist[blockIdx.x * NE + e] = c;
}
__global__ __launch_bounds__(NE) void k_sort_base(int* hist, int nch, int TM, int* offs, int* tiles, int* ntiles) {
  __shared__ int cnt[NE + 1];
  const int e = threadIdx.x;
  int c = 0;
  for (int k = 0; k < nch; k++) c += hist[k * NE + e];
  cnt[e] = c;
  __syncthreads();
  if (e == 0) {
    int acc = 0;
    for (int i = 0; i < NE; i++) { const int t = cnt[i]; cnt[i] = acc; offs[i] = acc; acc += t; }
    cnt[NE] = acc;
    offs[NE] = acc;
  }
  __syncthreads();
  int run = cnt[e];
  for (int k = 0; k < nch; k++) { const int t = hist[k * NE + e]; hist[k * NE + e] = run; run += t; }
  if (e == 0) {
    int nt = 0;
    for (int x = 0; x < NE; x++) {
      const int o = cnt[x], n = cnt[x + 1] - o;
      for (int i = 0; i < n; i += TM) { tiles[3 * nt] = x; tiles[3 * nt + 1] = o + i; tiles[3 * nt + 2] = min(TM, n - i); nt++; }
    }
    *ntiles = nt;
  }
}
__global__ __launch_bounds__(NE) void k_sort_scatter(const int* idx, int R, const int* base, int* perm, int* inv) {
  __shared__ int sidx[1024];
  const int e = threadIdx.x, b = blockIdx.x * 1024, n = min(1024, R - b);
  for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
  __syncthreads();
  int p = base[blockIdx.x * NE + e];
  for (int i = 0; i < n; i++)
    if (sidx[i] == e) { perm[p] = b + i; inv[b + i] = p; p++; }
}

// ---------------------------------------------------------------------------------------------------------- q prep
// q = l2clip(q * scale) (x tau(pos) in the global layers); relative states likewise with their own scale / threshold.
__global__ void k_qprep(const bf16* G, int ldg, const float* qs, const float* rsw, float* Qo, float* Ro, int logscale,
                        inkk::Step s) {
  const int h = blockIdx.x, r = blockIdx.y, lane = threadIdx.x;
  const float tau = logscale ? 1.f + LS_ALPHA * logf(fmaxf((float)(s.rpos[r] + 1) / LS_FLOOR, 1.f)) : 1.f;
  const bf16* q = G + (size_t)r * ldg + h * DH;
  float v[4], ss = 0.f;
#pragma unroll
  for (int i = 0; i < 4; i++) {
    const int d = lane * 4 + i;
    v[i] = bf(q[d]) * qs[h * DH + d];
    ss = fmaf(v[i], v[i], ss);
  }
  const float nq = sqrtf(warp_sum(ss));
  const float fq = fminf(THR_Q / (nq + 1e-6f), 1.f);
#pragma unroll
  for (int i = 0; i < 4; i++) Qo[((size_t)r * H + h) * DH + lane * 4 + i] = (v[i] * fq) * tau;
  const bf16* rr = G + (size_t)r * ldg + REL_OFF + h * DR;
  const float x = lane < DR ? bf(rr[lane]) * rsw[h * DR + lane] : 0.f;
  const float nr = sqrtf(warp_sum(x * x));
  const float fr = fminf(THR_R / (nr + 1e-6f), 1.f);
  if (lane < DR) Ro[((size_t)r * H + h) * DR + lane] = (x * fr) * tau;
}

// ---------------------------------------------------------------------------------------------------------- K/V conv
// static:  y = (sum_j w[c][j] x[t-3+j] + x[t]) / sqrt(5); dynamic: y = (sum_lag x[t-lag] (sw[lag][c] + dyn[t][h*4+lag])
// + x[t]) / sqrt(9). keys: L2 clip per head; values: RMS norm per head without gamma. Written bf16 to the cache.
template <bool F8>
__global__ __launch_bounds__(128) void k_kv_conv(const bf16* L, int ld, int dyn, const float* stk, const float* w,
                                                 uint8_t* cache, inkk::KvMap km, int is_key, int app, inkk::Step s,
                                                 int upd) {
  __shared__ float red[4];
  const int h = blockIdx.x, r = blockIdx.y, c0 = threadIdx.x, c = h * DH + c0;
  const int sq = s.rseq[r], slot = s.sslot[sq], loc = r - s.srow0[sq], pos = s.rpos[r];
  const float* st = stk + ((size_t)slot * NAPPS + app) * 3 * KVC;
  auto xv = [&](int lag) { return lag <= loc ? bf(L[(size_t)(r - lag) * ld + c]) : st[(3 - (lag - loc)) * KVC + c]; };
  float acc = 0.f, div;
  if (dyn) {
#pragma unroll
    for (int lag = 0; lag < 4; lag++) {
      const float tap = w[lag * KVC + c] + bf(L[(size_t)r * ld + KVC + h * 4 + lag]);
      acc = fmaf(xv(lag), tap, acc);
    }
    div = 3.f;  // sqrt(2k + 1)
  } else {
#pragma unroll
    for (int j = 0; j < 4; j++) acc = fmaf(w[c * 4 + j], xv(3 - j), acc);
    div = sqrtf(5.f);
  }
  const float y = (acc + xv(0)) / div;
  if (upd) {  // one row per sequence (loc = 0): the conv state moves on here (k_conv_state's result)
    float* sw = const_cast<float*>(st);
    const float s1 = st[KVC + c], s2 = st[2 * KVC + c];
    sw[c] = s1; sw[KVC + c] = s2; sw[2 * KVC + c] = xv(0);
  }
  float ss = warp_sum(y * y);
  if ((c0 & 31) == 0) red[c0 >> 5] = ss;
  __syncthreads();
  ss = red[0] + red[1] + red[2] + red[3];
  const float o = is_key ? y * fminf(THR_Q / (sqrtf(ss) + 1e-6f), 1.f) : y * rsqrtf(ss / DH + EPS);
  const size_t at = kvrow(km, sq, slot, pos) * KVC + c;
  if (F8) cache[at] = f_e4m3(o * (is_key ? KS8 : VS8));
  else ((bf16*)cache)[at] = __float2bfloat16(o);
}

// ---------------------------------------------------------------------------------------------------------- attention
// score = q . k / sqrt(Dh) + bias(dist), bias = rs . projT[dist] for dist < REL (0 beyond); window > 0: dist < window.
// The sink is one extra logit with a zero value; the output is multiplied by sigmoid(gate) and rounded to bf16.
constexpr int AT_Q = 48, AT_KC = 32, AT_KP = DH + 1;
constexpr size_t AT_SMEM = (size_t)(AT_Q * DH + AT_KC * AT_KP + AT_KC * DH + AT_Q * DR) * 4;
__global__ __launch_bounds__(256) void k_attn_tile(const float* Q, const float* RS, const float* projT, const bf16* G,
                                                  int ldg, const bf16* kc, const bf16* vc, inkk::KvMap km, int window,
                                                  bf16* O, const int* tiles, inkk::Step s) {
  extern __shared__ __align__(16) float sm[];
  float* qs = sm;                       // [48][128]
  float* Ks = qs + AT_Q * DH;           // [32][129]
  float* Vs = Ks + AT_KC * AT_KP;       // [32][128]
  float* rq = Vs + AT_KC * DH;          // [48][16]
  const int kh = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int r0 = tiles[2 * t], n = tiles[2 * t + 1];
  const int sq = s.rseq[r0], slot = s.sslot[sq], p0 = s.rpos[r0];
  for (int i = tid; i < AT_Q * DH; i += 256) {
    const int qi = i / DH, d = i % DH, row = qi / 3, h = kh * 3 + qi % 3;
    qs[i] = row < n ? Q[((size_t)(r0 + row) * H + h) * DH + d] : 0.f;
  }
  for (int i = tid; i < AT_Q * DR; i += 256) {
    const int qi = i / DR, j = i % DR, row = qi / 3, h = kh * 3 + qi % 3;
    rq[i] = row < n ? RS[((size_t)(r0 + row) * H + h) * DR + j] : 0.f;
  }
  float m[6], l[6], acc[6][4];
  bool valid[6];
  int pos[6];
#pragma unroll
  for (int j = 0; j < 6; j++) {
    const int qi = w * 6 + j, row = qi / 3, h = kh * 3 + qi % 3;
    valid[j] = row < n;
    pos[j] = p0 + row;
    m[j] = valid[j] ? bf(G[(size_t)(r0 + row) * ldg + SINK_OFF + h]) : 0.f;
    l[j] = 1.f;
#pragma unroll
    for (int i = 0; i < 4; i++) acc[j][i] = 0.f;
  }
  const float scale = rsqrtf((float)DH);
  const int lo = window > 0 ? max(0, p0 - window + 1) : 0, hi = p0 + n - 1;
  for (int k0 = lo; k0 <= hi; k0 += AT_KC) {
    const int nk = min(AT_KC, hi - k0 + 1);
    __syncthreads();
    for (int i = tid; i < AT_KC * (DH / 8); i += 256) {
      const int j = i / (DH / 8), c8 = (i % (DH / 8)) * 8;
      float kf[8], vf[8];
      if (j < nk) {
        const size_t off = (kvrow(km, sq, slot, k0 + j) * HKV + kh) * DH + c8;
        const uint4 ku = *(const uint4*)(kc + off), vu = *(const uint4*)(vc + off);
        const bf16* kb = (const bf16*)&ku;
        const bf16* vb = (const bf16*)&vu;
#pragma unroll
        for (int e = 0; e < 8; e++) { kf[e] = bf(kb[e]); vf[e] = bf(vb[e]); }
      } else {
#pragma unroll
        for (int e = 0; e < 8; e++) kf[e] = vf[e] = 0.f;
      }
#pragma unroll
      for (int e = 0; e < 8; e++) { Ks[j * AT_KP + c8 + e] = kf[e]; Vs[j * DH + c8 + e] = vf[e]; }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 6; j++) {
      if (!valid[j]) continue;
      const int qi = w * 6 + j, kp = k0 + lane;
      const bool ok = lane < nk && kp <= pos[j] && (window <= 0 || pos[j] - kp < window);
      float sc = -INFINITY;
      if (ok) {
        const float* qv = qs + qi * DH;
        const float* kv = Ks + lane * AT_KP;
        float dt = 0.f;
#pragma unroll 16
        for (int d = 0; d < DH; d++) dt = fmaf(qv[d], kv[d], dt);
        const int dist = pos[j] - kp;
        float b = 0.f;
        if (dist < REL) {
          const float* pj = projT + (size_t)dist * DR;
          const float* rv = rq + qi * DR;
#pragma unroll
          for (int e = 0; e < DR; e++) b = fmaf(rv[e], pj[e], b);
        }
        sc = dt * scale + b;
      }
      const float cm = warp_max(sc);
      if (cm == -INFINITY) continue;
      const float mn = fmaxf(m[j], cm), corr = expf(m[j] - mn);
      const float p = ok ? expf(sc - mn) : 0.f;
      l[j] = l[j] * corr + warp_sum(p);
#pragma unroll
      for (int i = 0; i < 4; i++) acc[j][i] *= corr;
      for (int jj = 0; jj < nk; jj++) {
        const float pj = __shfl_sync(~0u, p, jj);
        const float4 vv = *(const float4*)(Vs + jj * DH + lane * 4);
        acc[j][0] = fmaf(pj, vv.x, acc[j][0]);
        acc[j][1] = fmaf(pj, vv.y, acc[j][1]);
        acc[j][2] = fmaf(pj, vv.z, acc[j][2]);
        acc[j][3] = fmaf(pj, vv.w, acc[j][3]);
      }
      m[j] = mn;
    }
  }
#pragma unroll
  for (int j = 0; j < 6; j++) {
    if (!valid[j]) continue;
    const int qi = w * 6 + j, row = qi / 3, h = kh * 3 + qi % 3, r = r0 + row;
    const float il = 1.f / l[j];
#pragma unroll
    for (int i = 0; i < 4; i++) {
      const int d = lane * 4 + i;
      const float g = sigm(bf(G[(size_t)r * ldg + GATE_OFF + h * DH + d]));
      O[(size_t)r * QC + h * DH + d] = __float2bfloat16((acc[j][i] * il) * g);
    }
  }
}

// split-K: one block of 3 warps (the KV head's query heads) per (KV head, row, split); partials {m, l, acc[Dh]}
template <bool F8>
__global__ __launch_bounds__(96) void k_attn_split(const float* Q, const float* RS, const float* projT,
                                                  const uint8_t* kc, const uint8_t* vc, inkk::KvMap km, int window,
                                                  float* part, const int* srows, int base, int nsplit, inkk::Step s) {
  __shared__ __align__(16) float Ks[AT_KC * AT_KP];
  __shared__ __align__(16) float Vs[AT_KC * DH];
  __shared__ float qs[3][DH];
  const int kh = blockIdx.x, ri = blockIdx.y, sp = blockIdx.z, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int r = srows[ri], h = kh * 3 + w;
  const int pos = s.rpos[r], sq = s.rseq[r], slot = s.sslot[sq];
  const int lo0 = window > 0 ? max(0, pos - window + 1) : 0;
  // the row's own split size (a function of its key count only, so a row's bits do not depend on its neighbours)
  const int chunk = inkk::split_chunk(pos - lo0 + 1, base);
  const int k_lo = lo0 + sp * chunk, k_hi = min(pos, k_lo + chunk - 1);
  for (int d = lane; d < DH; d += 32) qs[w][d] = Q[((size_t)r * H + h) * DH + d];
  float rv[DR];
#pragma unroll
  for (int e = 0; e < DR; e++) rv[e] = RS[((size_t)r * H + h) * DR + e];
  float m = -INFINITY, l = 0.f, acc[4] = {0.f, 0.f, 0.f, 0.f};
  const float scale = F8 ? rsqrtf((float)DH) / KS8 : rsqrtf((float)DH);
  for (int k0 = k_lo; k0 <= k_hi; k0 += AT_KC) {
    const int nk = min(AT_KC, k_hi - k0 + 1);
    __syncthreads();
    if (F8) {
      for (int i = tid; i < AT_KC * (DH / 16); i += 96) {
        const int j = i / (DH / 16), c16 = (i % (DH / 16)) * 16;
        if (j < nk) {
          const size_t off = (kvrow(km, sq, slot, k0 + j) * HKV + kh) * DH + c16;
          const uint4 ku = *(const uint4*)(kc + off), vu = *(const uint4*)(vc + off);
          const uint32_t kw[4] = {ku.x, ku.y, ku.z, ku.w}, vw[4] = {vu.x, vu.y, vu.z, vu.w};
#pragma unroll
          for (int e = 0; e < 16; e++) {
            Ks[j * AT_KP + c16 + e] = e4m3_f((kw[e >> 2] >> (8 * (e & 3))) & 0xff);
            Vs[j * DH + c16 + e] = e4m3_f((vw[e >> 2] >> (8 * (e & 3))) & 0xff);
          }
        }
      }
    } else {
      for (int i = tid; i < AT_KC * (DH / 8); i += 96) {
        const int j = i / (DH / 8), c8 = (i % (DH / 8)) * 8;
        if (j < nk) {
          const size_t off = ((kvrow(km, sq, slot, k0 + j) * HKV + kh) * DH + c8) * 2;
          const uint4 ku = *(const uint4*)(kc + off), vu = *(const uint4*)(vc + off);
          const bf16* kb = (const bf16*)&ku;
          const bf16* vb = (const bf16*)&vu;
#pragma unroll
          for (int e = 0; e < 8; e++) { Ks[j * AT_KP + c8 + e] = bf(kb[e]); Vs[j * DH + c8 + e] = bf(vb[e]); }
        }
      }
    }
    __syncthreads();
    const int kp = k0 + lane;
    float sc = -INFINITY;
    if (lane < nk) {
      const float* kv = Ks + lane * AT_KP;
      float dt = 0.f;
#pragma unroll 16
      for (int d = 0; d < DH; d++) dt = fmaf(qs[w][d], kv[d], dt);
      const int dist = pos - kp;
      float b = 0.f;
      if (dist < REL) {
        const float* pj = projT + (size_t)dist * DR;
#pragma unroll
        for (int e = 0; e < DR; e++) b = fmaf(rv[e], pj[e], b);
      }
      sc = dt * scale + b;
    }
    const float cm = warp_max(sc);
    const float mn = fmaxf(m, cm);
    const float corr = m == -INFINITY ? 0.f : expf(m - mn);
    const float p = lane < nk ? expf(sc - mn) : 0.f;
    l = l * corr + warp_sum(p);
#pragma unroll
    for (int i = 0; i < 4; i++) acc[i] *= corr;
    for (int jj = 0; jj < nk; jj++) {
      const float pj = __shfl_sync(~0u, p, jj);
      const float4 vv = *(const float4*)(Vs + jj * DH + lane * 4);
      acc[0] = fmaf(pj, vv.x, acc[0]);
      acc[1] = fmaf(pj, vv.y, acc[1]);
      acc[2] = fmaf(pj, vv.z, acc[2]);
      acc[3] = fmaf(pj, vv.w, acc[3]);
    }
    m = mn;
  }
  float* out = part + ((size_t)(ri * H + h) * nsplit + sp) * (DH + 2);
  if (lane == 0) { out[0] = m; out[1] = l; }
  const float vsc = F8 ? 1.f / VS8 : 1.f;
#pragma unroll
  for (int i = 0; i < 4; i++) out[2 + lane * 4 + i] = acc[i] * vsc;
}
__global__ __launch_bounds__(128) void k_attn_combine(const float* part, const bf16* G, int ldg, bf16* O,
                                                     const int* srows, int nsplit) {
  const int h = blockIdx.x, ri = blockIdx.y, d = threadIdx.x, r = srows[ri];
  const float* p = part + (size_t)(ri * H + h) * nsplit * (DH + 2);
  const float sink = bf(G[(size_t)r * ldg + SINK_OFF + h]);
  float m = sink;
  for (int sp = 0; sp < nsplit; sp++)
    if (p[sp * (DH + 2) + 1] != 0.f) m = fmaxf(m, p[sp * (DH + 2)]);
  float l = expf(sink - m), acc = 0.f;
  for (int sp = 0; sp < nsplit; sp++) {
    const float* q = p + sp * (DH + 2);
    if (q[1] == 0.f) continue;
    const float c = expf(q[0] - m);
    l = fmaf(q[1], c, l);
    acc = fmaf(q[2 + d], c, acc);
  }
  const float g = sigm(bf(G[(size_t)r * ldg + GATE_OFF + h * DH + d]));
  O[(size_t)r * QC + h * DH + d] = __float2bfloat16((acc / l) * g);
}

// ---------------------------------------------------------------------------------------------------------- router
// logits = x . W (f32 x bf16, f32 sums); 4 rows per block, 16 experts per warp
__global__ __launch_bounds__(256) void k_router(const float* X, const bf16* W, float* out, int T) {
  __shared__ __align__(16) float xs[4][D];
  const int r0 = blockIdx.x * 4, tid = threadIdx.x, lane = tid & 31, w = tid >> 5, nr = min(4, T - r0);
  for (int i = tid; i < 4 * D; i += 256) xs[i / D][i % D] = i / D < nr ? X[(size_t)(r0 + i / D) * D + i % D] : 0.f;
  __syncthreads();
  const int e0 = blockIdx.y * (NE / 8) + w * (NE / 64);
  for (int e = e0; e < e0 + NE / 64; e++) {
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int k = lane * 8; k < D; k += 256) {
      const uint4 u = *(const uint4*)(W + (size_t)e * D + k);
      const bf16* wb = (const bf16*)&u;
#pragma unroll
      for (int i = 0; i < 8; i++) {
        const float wv = bf(wb[i]);
#pragma unroll
        for (int rr = 0; rr < 4; rr++) acc[rr] = fmaf(wv, xs[rr][k + i], acc[rr]);
      }
    }
#pragma unroll
    for (int rr = 0; rr < 4; rr++) {
      const float v = warp_sum(acc[rr]);
      if (lane == 0 && rr < nr) out[(size_t)(r0 + rr) * NE + e] = v;
    }
  }
}
// Prefill-sized steps (2026-11-30): k_router register-tiled as k_gate_down_t (16 rows x 32 experts a block, K tiles of 256,
// lane l summing positions 256 j + 8 l + i in k_router's order, the same warp_sum): the same bits.
__global__ __launch_bounds__(256) void k_router_t(const float* X, const bf16* W, float* out, int T) {
  __shared__ __align__(16) float xs[GT_R][GT_K];
  __shared__ __align__(16) bf16 ws[GT_O][GT_K];
  const int r0 = blockIdx.x * GT_R, e0 = blockIdx.y * GT_O, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int nr = min(GT_R, T - r0);
  float acc[GT_R][4];
#pragma unroll
  for (int rr = 0; rr < GT_R; rr++) acc[rr][0] = acc[rr][1] = acc[rr][2] = acc[rr][3] = 0.f;
  for (int k0 = 0; k0 < D; k0 += GT_K) {
    __syncthreads();
    for (int i = tid; i < GT_R * GT_K; i += 256) {
      const int rr = i / GT_K;
      xs[rr][i % GT_K] = rr < nr ? X[(size_t)(r0 + rr) * D + k0 + i % GT_K] : 0.f;
    }
    for (int i = tid; i < GT_O * GT_K / 8; i += 256) {
      const int oo = i / (GT_K / 8), c = (i % (GT_K / 8)) * 8;
      *(uint4*)&ws[oo][c] = *(const uint4*)(W + (size_t)(e0 + oo) * D + k0 + c);
    }
    __syncthreads();
    float wv[4][8];
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const uint4 u = *(const uint4*)&ws[w * 4 + q][lane * 8];
      const bf16* wb = (const bf16*)&u;
#pragma unroll
      for (int i = 0; i < 8; i++) wv[q][i] = bf(wb[i]);
    }
#pragma unroll
    for (int rr = 0; rr < GT_R; rr++) {
      const float4 a0 = *(const float4*)&xs[rr][lane * 8], a1 = *(const float4*)&xs[rr][lane * 8 + 4];
      const float xv[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};
#pragma unroll
      for (int i = 0; i < 8; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) acc[rr][q] = fmaf(wv[q][i], xv[i], acc[rr][q]);
    }
  }
#pragma unroll
  for (int rr = 0; rr < GT_R; rr++)
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const float v = warp_sum(acc[rr][q]);
      if (lane == 0 && rr < nr) out[(size_t)(r0 + rr) * NE + e0 + w * 4 + q] = v;
    }
}
// s = sigmoid(l); top-k of s + bias (ties: the lower expert); weights s / sum(s chosen) x route_scale
__global__ __launch_bounds__(NE) void k_topk(const float* lg, const float* bias, int* idx, float* wt) {
  __shared__ float v[NE], sc[NE];
  __shared__ int sel[TOPK];
  const int r = blockIdx.x, e = threadIdx.x;
  const float sg = sigm(lg[(size_t)r * NE + e]);
  sc[e] = sg;
  v[e] = sg + bias[e];
  __syncthreads();
  int rank = 0;
  const float me = v[e];
  for (int j = 0; j < NE; j++) rank += (v[j] > me || (v[j] == me && j < e)) ? 1 : 0;
  if (rank < TOPK) sel[rank] = e;
  __syncthreads();
  if (e != 0) return;
  float sum = 0.f;
  for (int j = 0; j < TOPK; j++) sum += sc[sel[j]];
  for (int j = 0; j < TOPK; j++) {
    idx[r * TOPK + j] = sel[j];
    wt[r * TOPK + j] = sc[sel[j]] / (sum + 1e-20f) * ROUTE_SCALE;
  }
}
// one block, thread = expert: stable counting sort of the pairs by expert, then the tile list
__global__ __launch_bounds__(NE) void k_moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv,
                                                int* tiles, int* ntiles) {
  __shared__ int cnt[NE + 1];
  __shared__ int sidx[1024];
  const int e = threadIdx.x;
  int c = 0;
  for (int b = 0; b < R; b += 1024) {
    const int n = min(1024, R - b);
    __syncthreads();
    for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
    __syncthreads();
    for (int i = 0; i < n; i++) c += sidx[i] == e;
  }
  cnt[e] = c;
  __syncthreads();
  if (e == 0) {
    int acc = 0;
    for (int i = 0; i < NE; i++) { const int t = cnt[i]; cnt[i] = acc; offs[i] = acc; acc += t; }
    cnt[NE] = acc;
    offs[NE] = acc;
  }
  __syncthreads();
  int p = cnt[e];
  for (int b = 0; b < R; b += 1024) {
    const int n = min(1024, R - b);
    __syncthreads();
    for (int i = e; i < n; i += NE) sidx[i] = idx[b + i];
    __syncthreads();
    for (int i = 0; i < n; i++)
      if (sidx[i] == e) { perm[p] = b + i; inv[b + i] = p; p++; }
  }
  __syncthreads();
  if (e == 0) {
    int nt = 0;
    for (int x = 0; x < NE; x++) {
      const int o = cnt[x], n = cnt[x + 1] - o;
      for (int i = 0; i < n; i += TM) { tiles[3 * nt] = x; tiles[3 * nt + 1] = o + i; tiles[3 * nt + 2] = min(TM, n - i); nt++; }
    }
    *ntiles = nt;
  }
}

// ---------------------------------------------------------------------------------------------------------- MoE GEMM
// Tensor-core helpers (the same mma / ldmatrix shapes as skinny.cu)
constexpr int ROWB = 128;  // 64 bf16 per smem row
__device__ __forceinline__ uint32_t swz(int row, int chunk) { return row * ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ void ldsm_x4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
__device__ __forceinline__ void ldsm_x2(uint32_t addr, uint32_t& r0, uint32_t& r1) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(addr));
}
__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0,
                                         uint32_t b1) {
  asm volatile(
      "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
      : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(uint32_t dst, const void* src, bool ok) {
  const int sz = ok ? 16 : 0;
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(dst), "l"(src), "r"(sz));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ float e4m3f(uint8_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}
__constant__ float c_e2m1[16] = {0.f, 0.5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -0.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};
// Exact dequantization to bf16 pairs, all in registers (no byte arrays: taking a register's address sends it to local
// memory, which made the first version 8x slower). NVFP4: nibbles of a word, low first; x e4m3 scale (exact in bf16).
__device__ __forceinline__ uint32_t bfpair(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
  return *(uint32_t*)&v;
}
// one NVFP4 byte (2 values, low nibble first) x scale -> bf16 pair, via the hardware e2m1x2 -> half2 conversion
__device__ __forceinline__ uint32_t fp4pair(uint32_t byte, float s) {
  const __half2_raw h = __nv_cvt_fp4x2_to_halfraw2((__nv_fp4x2_storage_t)byte, __NV_E2M1);
  const float2 f = __half22float2(*(const __half2*)&h);
  return bfpair(f.x * s, f.y * s);
}
__device__ __forceinline__ void dq_fp4_32(uint4 u, float s0, float s1, const float* lut, uint32_t (&o)[16]) {
  const uint32_t w[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
  for (int m = 0; m < 16; m++) {
    const uint32_t x = w[m >> 2] >> ((m & 3) * 8);
    const float s = m < 8 ? s0 : s1;
    o[m] = bfpair(lut[x & 15] * s, lut[(x >> 4) & 15] * s);
  }
}
// MXFP8: e4m3 pairs via the hardware fp8x2 -> half2 conversion, x 2^(e - 127)
__device__ __forceinline__ void dq_fp8_32(uint4 u0, uint4 u1, float sf, uint32_t (&o)[16]) {
  const uint32_t w[8] = {u0.x, u0.y, u0.z, u0.w, u1.x, u1.y, u1.z, u1.w};
#pragma unroll
  for (int m = 0; m < 16; m++) {
    const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w[m >> 1] >> ((m & 1) * 16)), __NV_E4M3);
    const float2 f = __half22float2(*(const __half2*)&h);
    o[m] = bfpair(f.x * sf, f.y * sf);
  }
}

constexpr int MG_TN = 64, MG_TK = 64, MG_ST = 3;
template <bool FP4, int NB>
constexpr size_t mg_smem(int K) {
  return (size_t)MG_ST * (8 * NB) * ROWB + (size_t)MG_ST * MG_TN * (FP4 ? 32 : 64) + (size_t)MG_TN * ROWB +
         (size_t)MG_TN * (K / (FP4 ? 16 : 32));
}
// grid (N / 64, maxtiles), 128 threads (4 warps x 16 output features). Weights are the MMA "A" operand (features),
// the tile's tokens the "B" operand (n8 blocks).
template <bool FP4, int NB>
__global__ __launch_bounds__(128) void k_moe_gemm(inkk::MoeGemm a) {
  constexpr int MR = 8 * NB, WB = FP4 ? 32 : 64;
  const int t = blockIdx.y;
  if (t >= *a.ntiles) return;
  extern __shared__ __align__(128) uint8_t smem[];
  const int K = a.K, N = a.N;
  const int nsc = K / (FP4 ? 16 : 32);  // scale bytes per weight row
  uint8_t* xs_p = smem;
  uint8_t* wr_p = xs_p + MG_ST * MR * ROWB;
  uint8_t* wd_p = wr_p + MG_ST * MG_TN * WB;
  uint8_t* sc_p = wd_p + MG_TN * ROWB;
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs_p), wr0 = (uint32_t)__cvta_generic_to_shared(wr_p),
                 wd0 = (uint32_t)__cvta_generic_to_shared(wd_p);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int e = a.tiles[3 * t], row0 = a.tiles[3 * t + 1], n = a.tiles[3 * t + 2];
  const int n0 = blockIdx.x * MG_TN;
  const uint8_t* Wg = a.W + (size_t)e * a.w_stride + (size_t)n0 * (FP4 ? K / 2 : K);
  const uint8_t* Sg = a.S + (size_t)e * a.s_stride + (size_t)n0 * nsc;
  // all of this tile's scales (64 rows x nsc bytes, contiguous) into shared memory
  for (int i = tid; i < MG_TN * nsc / 4; i += 128) ((uint32_t*)sc_p)[i] = ((const uint32_t*)Sg)[i];
  __shared__ float lut[16];  // e2m1 values: 16 distinct banks, so divergent lookups do not conflict
  if (tid < 16) lut[tid] = c_e2m1[tid];
  __shared__ int xrow[MR];  // input row of each tile token (the last real one for padding rows)
  if (tid < MR) {
    const int pos = row0 + min(tid, n - 1);
    xrow[tid] = a.rowmap ? a.rowmap[pos] / a.rowdiv : pos;
  }
  __syncthreads();
  const int nk = K / MG_TK;
  auto stage = [&](int s, int k0) {
    const uint32_t xs = xs0 + s * MR * ROWB, wr = wr0 + s * MG_TN * WB;
#pragma unroll
    for (int c = tid; c < MR * 8; c += 128) {
      const int i = c >> 3, ch = c & 7;
      cp16(xs + swz(i, ch), a.X + (size_t)xrow[i] * a.ldx + k0 + ch * 8, i < n);
    }
    if (FP4) {
      const int row = tid >> 1, part = tid & 1;
      cp16(wr + row * 32 + part * 16, Wg + (size_t)row * (K / 2) + k0 / 2 + part * 16, true);
    } else {
#pragma unroll
      for (int c = tid; c < MG_TN * 4; c += 128) {
        const int row = c >> 2, part = c & 3;
        cp16(wr + row * 64 + part * 16, Wg + (size_t)row * K + k0 + part * 16, true);
      }
    }
  };
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
#pragma unroll
  for (int s = 0; s < MG_ST - 1; s++) {
    if (s < nk) stage(s, s * MG_TK);
    cp_commit();
  }
  for (int it = 0; it < nk; it++) {
    if (it + MG_ST - 1 < nk) stage((it + MG_ST - 1) % MG_ST, (it + MG_ST - 1) * MG_TK);
    cp_commit();
    cp_wait<MG_ST - 1>();
    __syncthreads();
    // dequantize this stage's weights: thread = (row, half of the 64 k)
    {
      const int s = it % MG_ST, row = tid >> 1, half = tid & 1, k0 = it * MG_TK;
      const uint8_t* raw = wr_p + s * MG_TN * WB + row * WB + half * (WB / 2);
      uint32_t v[16];
      if (FP4) {
        const float s0 = e4m3f(sc_p[row * nsc + k0 / 16 + half * 2]), s1 = e4m3f(sc_p[row * nsc + k0 / 16 + half * 2 + 1]);
        dq_fp4_32(*(const uint4*)raw, s0, s1, lut, v);
      } else {
        const int sx = sc_p[row * nsc + k0 / 32 + half];
        const float sf = sx ? __int_as_float(sx << 23) : __int_as_float(0x00400000);  // 2^(s - 127)
        dq_fp8_32(*(const uint4*)raw, *(const uint4*)(raw + 16), sf, v);
      }
#pragma unroll
      for (int c = 0; c < 4; c++) *(uint4*)(wd_p + swz(row, half * 4 + c)) = make_uint4(v[4 * c], v[4 * c + 1], v[4 * c + 2], v[4 * c + 3]);
    }
    __syncthreads();
    const uint32_t xs = xs0 + (it % MG_ST) * MR * ROWB;
#pragma unroll
    for (int kk = 0; kk < MG_TK / 16; kk++) {
      uint32_t a0, a1, a2, a3;
      ldsm_x4(wd0 + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
      for (int b = 0; b < NB; b++) {
        if (b * 8 >= n) break;
        uint32_t b0, b1;
        ldsm_x2(xs + swz(b * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1);
        mma16816(acc[b], a0, a1, a2, a3, b0, b1);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
  const float gsc = FP4 ? a.gs[e] : 1.f;
  const int fa = n0 + warp * 16 + g;
#pragma unroll
  for (int b = 0; b < NB; b++) {
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int f = fa + (j >= 2 ? 8 : 0), tok = b * 8 + 2 * t4 + (j & 1);
      if (tok < n) a.Y[(size_t)(row0 + tok) * N + f] = __float2bfloat16(acc[b][j] * gsc);
    }
  }
}

// ---------------------------------------------------------------------------------------------------------- MMA attention
// Prefill attention on bf16 tensor cores, exact-preset precision (the Metal port's NAX scheme): q (f32) is split
// hi = bf16(q), lo = bf16(q - hi) and S = q_hi K^T + q_lo K^T (K is exact bf16 from the cache); P is split the same way
// for O += P_hi V + P_lo V. Scores, bias, masks, online softmax and O stay f32. One block of 6 warps per (KV head, tile
// of <= 32 consecutive rows of one sequence): warp = (query head of the KV head, 16-row half). K / V chunks of 32 keys,
// double-buffered with cp.async into swizzled 256-byte rows.
constexpr int AM_KC = 32, AM_ROWB = DH * 2;  // keys per chunk, bytes per K/V row
__device__ __forceinline__ uint32_t swz2(int row, int chunk) { return row * AM_ROWB + ((chunk ^ (row & 7)) << 4); }
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  __nv_bfloat162 v = __floats2bfloat162_rn(a, b);  // .x = a (low half)
  return *(uint32_t*)&v;
}
__device__ __forceinline__ void hilo2(float a, float b, uint32_t& hi, uint32_t& lo) {
  const bf16 ah = __float2bfloat16(a), bh = __float2bfloat16(b);
  __nv_bfloat162 h;
  h.x = ah;
  h.y = bh;
  hi = *(uint32_t*)&h;
  lo = pack_bf2(a - __bfloat162float(ah), b - __bfloat162float(bh));
}
__device__ __forceinline__ void ldsm_x4t(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
               : "r"(addr));
}
// V2 (INK_ATTN_V2, 2026-11-29): the same arithmetic per row, bit for bit, at twice the occupancy: the rows' relative-bias
// vectors live in shared memory instead of 32 registers a thread, the kernel is capped at 168 registers (two blocks per
// SM), and a warp whose 16 rows all see every key of a chunk at distance >= REL (global layers, away from the diagonal)
// skips the mask and bias code for that chunk (the slow path computes the same values there: b = 0, every key valid).
// LO = false (INK_ATTN_LO=0 under the `fast` preset, opt-in): q and P rounded to bf16 once, one
// MMA each instead of two, the FlashAttention-2 precision. `fast` only; exact always keeps the low halves.
template <bool F8, bool V2, bool LO = true>
__global__ __launch_bounds__(192, V2 ? 2 : 1) void k_attn_mma(const float* Q, const float* RS, const float* projT,
                                                 const bf16* G, int ldg, const uint8_t* kc, const uint8_t* vc,
                                                 inkk::KvMap km, int window, bf16* O, const int* tiles, inkk::Step s,
                                                 float* part, int nsplit) {
  // nsplit > 0 (verify tiles, `fast` only): blockIdx.z takes one AM_KC-aligned slice of the tile's keys and writes
  // (m, l, o) partials [tile][16 rows][H][nsplit] for k_attn_mma_combine (sink and gate there), so a few short tiles
  // still fill the GPU instead of walking 16k keys serially in 8 x ntiles blocks.
  __shared__ __align__(128) uint8_t kv[F8 ? 1 : 2][2][AM_KC * AM_ROWB];  // [stage][K / V] bf16 rows (F8: converted)
  __shared__ __align__(16) uint8_t raw[F8 ? 2 : 1][2][F8 ? AM_KC * DH : 16];  // F8: [stage][K / V] e4m3 rows as stored
  // the relative-bias rows projT[d] this chunk can use (distances [dbase, dbase + 2 AM_KC)), staged per chunk: read from
  // global by distance, each lane's 16-float gather touched a different 64-byte line (the sliding apps' cost)
  // V2: rows padded to 5 float4 (80 B): a warp reads ~14 distances at once, 64-byte rows put them on 2 bank groups
  constexpr int PJS = V2 ? DR / 4 + 1 : DR / 4;
  __shared__ __align__(16) float4 pjs[2 * AM_KC * PJS];
  constexpr int RSS = DR + 4;  // padded row of rss (floats)
  __shared__ __align__(16) float rss[V2 ? 6 * 16 * RSS : 4];  // V2: [warp][16 rows][DR] the rows' bias vectors
  const int kh = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int g = lane >> 2, t4 = lane & 3, hh = w % 3, half = w / 3, h = kh * 3 + hh;
  const int r0 = tiles[2 * t], n = tiles[2 * t + 1];
  const int sq = s.rseq[r0], slot = s.sslot[sq], p0 = s.rpos[r0];
  // this thread's two rows (g, g + 8 of the warp's 16)
  int lr[2], pos[2];
  bool rv[2];
  float m[2], l[2], rsv[2][V2 ? 1 : DR];
#pragma unroll
  for (int i = 0; i < 2; i++) {
    lr[i] = half * 16 + g + 8 * i;
    rv[i] = lr[i] < n;
    pos[i] = p0 + lr[i];
    const int r = r0 + min(lr[i], n - 1);
    m[i] = nsplit ? -INFINITY : rv[i] ? bf(G[(size_t)r * ldg + SINK_OFF + h]) : 0.f;
    l[i] = nsplit ? 0.f : 1.f;
    if constexpr (V2) {  // the 4 lanes of a row (t4) write 4 floats each
#pragma unroll
      for (int e = 0; e < 4; e++)
        rss[(w * 16 + g + 8 * i) * RSS + 4 * t4 + e] = rv[i] ? RS[((size_t)r * H + h) * DR + 4 * t4 + e] : 0.f;
    } else {
#pragma unroll
      for (int e = 0; e < DR; e++) rsv[i][e] = rv[i] ? RS[((size_t)r * H + h) * DR + e] : 0.f;
    }
  }
  if constexpr (V2) __syncwarp();
  // V2 fast chunks: every row of this warp valid, its first row pw0 at distance >= REL from the chunk's last key
  const int pw0 = p0 + half * 16;
  const bool full16 = half * 16 + 15 < n;
  // Q fragments (hi / lo) for the 8 k16 steps over Dh
  uint32_t qh[8][4], ql[8][4];
#pragma unroll
  for (int j = 0; j < 8; j++) {
#pragma unroll
    for (int q = 0; q < 4; q++) {
      const int i = q & 1, c = j * 16 + 2 * t4 + (q >> 1) * 8;
      float a = 0.f, b = 0.f;
      if (rv[i]) {
        const float* qp = Q + ((size_t)(r0 + lr[i]) * H + h) * DH + c;
        a = qp[0];
        b = qp[1];
      }
      hilo2(a, b, qh[j][q], ql[j][q]);
    }
  }
  float o[16][4];
#pragma unroll
  for (int d = 0; d < 16; d++) o[d][0] = o[d][1] = o[d][2] = o[d][3] = 0.f;
  const float scale = F8 ? rsqrtf((float)DH) / KS8 : rsqrtf((float)DH);
  int lo = window > 0 ? max(0, p0 - window + 1) : 0, hi = p0 + n - 1;
  if (nsplit) {
    const int chunk = ((hi - lo + 1 + nsplit - 1) / nsplit + AM_KC - 1) / AM_KC * AM_KC;
    lo += blockIdx.z * chunk;
    hi = min(hi, lo + chunk - 1);
  }
  const int nch = lo <= hi ? (hi - lo) / AM_KC + 1 : 0;
  const uint32_t kv0 = (uint32_t)__cvta_generic_to_shared(&kv[0][0][0]);
  auto stage = [&](int st_, int k0) {
    if (F8) {  // fp8 cache: the raw rows arrive asynchronously; convert() below makes the bf16 rows the MMAs read
      const uint32_t rw0 = (uint32_t)__cvta_generic_to_shared(&raw[0][0][0]);
      for (int c = tid; c < 2 * AM_KC * 8; c += (int)blockDim.x) {
        const int which = c / (AM_KC * 8), rem = c % (AM_KC * 8), j = rem >> 3, ch = rem & 7;
        const int key = k0 + j;
        const uint8_t* src = (which ? vc : kc) + (kvrow(km, sq, slot, min(key, hi)) * HKV + kh) * DH + ch * 16;
        cp16(rw0 + ((st_ * 2 + which) * AM_KC + j) * DH + ch * 16, src, key <= hi);
      }
      return;
    }
    for (int c = tid; c < 2 * AM_KC * 16; c += (int)blockDim.x) {
      const int which = c / (AM_KC * 16), rem = c % (AM_KC * 16), j = rem >> 4, ch = rem & 15;
      const int key = k0 + j;
      const uint8_t* src = (which ? vc : kc) + ((kvrow(km, sq, slot, min(key, hi)) * HKV + kh) * DH + ch * 8) * 2;
      cp16(kv0 + (st_ * 2 + which) * AM_KC * AM_ROWB + swz2(j, ch), src, key <= hi);
    }
  };
  if (nch) stage(0, lo);
  cp_commit();
  for (int ci = 0; ci < nch; ci++) {
    const int k0 = lo + ci * AM_KC;
    if (ci + 1 < nch) stage((ci + 1) & 1, k0 + AM_KC);
    cp_commit();
    cp_wait<1>();
    __syncthreads();
    if (F8) {
      for (int c = tid; c < 2 * AM_KC * 8; c += (int)blockDim.x) {
        const int which = c / (AM_KC * 8), rem = c % (AM_KC * 8), j = rem >> 3, ch = rem & 7;
        uint4 u = make_uint4(0, 0, 0, 0);
        if (k0 + j <= hi) u = *(const uint4*)(&raw[ci & 1][which][j * DH + ch * 16]);
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
        uint4 o2[2];
        uint32_t* ow = (uint32_t*)o2;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const __half2_raw hh2 = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w4[e >> 1] >> (16 * (e & 1))), __NV_E4M3);
          const float2 f = __half22float2(*(const __half2*)&hh2);
          ow[e] = pack_bf2(f.x, f.y);
        }
        uint8_t* base = &kv[0][which][0];
        *(uint4*)(base + swz2(j, 2 * ch)) = o2[0];
        *(uint4*)(base + swz2(j, 2 * ch + 1)) = o2[1];
      }
      __syncthreads();
    }
    // rows of the block: p0 .. p0 + 31, keys k0 .. k0 + AM_KC - 1: distances [p0 - k0 - AM_KC + 1, p0 - k0 + 31]
    const int dbase = p0 - k0 - (AM_KC - 1);
    const bool anyrel = dbase < REL;
    if (anyrel) {
      for (int c = tid; c < 2 * AM_KC * (DR / 4); c += (int)blockDim.x) {
        const int d = dbase + c / (DR / 4);
        if (d >= 0 && d < REL) pjs[(c / (DR / 4)) * PJS + c % (DR / 4)] = __ldg((const float4*)(projT + (size_t)d * DR) + c % (DR / 4));
      }
      __syncthreads();
    }
    const int sb = F8 ? 0 : (ci & 1);
    const uint32_t ks = kv0 + (sb * 2 + 0) * AM_KC * AM_ROWB, vs = kv0 + (sb * 2 + 1) * AM_KC * AM_ROWB;
    // S = Q K^T: 4 n8 tiles of keys
    float sc[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; nt++) {
      sc[nt][0] = sc[nt][1] = sc[nt][2] = sc[nt][3] = 0.f;
#pragma unroll
      for (int j = 0; j < 8; j++) {
        uint32_t b0, b1;
        ldsm_x2(ks + swz2(nt * 8 + (lane & 7), j * 2 + ((lane >> 3) & 1)), b0, b1);
        mma16816(sc[nt], qh[j][0], qh[j][1], qh[j][2], qh[j][3], b0, b1);
        if constexpr (LO) mma16816(sc[nt], ql[j][0], ql[j][1], ql[j][2], ql[j][3], b0, b1);
      }
    }
    // scale, bias, masks; row max
    float cmax[2] = {-INFINITY, -INFINITY};
    const bool fastc = V2 && full16 && window <= 0 && pw0 - (k0 + AM_KC - 1) >= REL;  // warp-uniform
    if (fastc) {
#pragma unroll
      for (int nt = 0; nt < 4; nt++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int i = q >> 1;
          const float b = 0.f;
          const float v = sc[nt][q] * scale + b;
          sc[nt][q] = v;
          cmax[i] = fmaxf(cmax[i], v);
        }
    } else
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int i = q >> 1, key = k0 + nt * 8 + 2 * t4 + (q & 1), dist = pos[i] - key;
        const bool ok = rv[i] && key <= pos[i] && key <= hi && (window <= 0 || dist < window);
        float v = -INFINITY;
        if (ok) {
          float b = 0.f;
          if (dist < REL) {
            const float4* pj = pjs + (dist - dbase) * PJS;
#pragma unroll
            for (int e4 = 0; e4 < DR / 4; e4++) {
              const float4 pp = pj[e4];
              float r0_, r1_, r2_, r3_;
              if constexpr (V2) {
                const float4 rr = *(const float4*)&rss[(w * 16 + g + 8 * i) * RSS + 4 * e4];
                r0_ = rr.x; r1_ = rr.y; r2_ = rr.z; r3_ = rr.w;
              } else {
                r0_ = rsv[i][4 * e4]; r1_ = rsv[i][4 * e4 + 1]; r2_ = rsv[i][4 * e4 + 2]; r3_ = rsv[i][4 * e4 + 3];
              }
              b = fmaf(r0_, pp.x, b);
              b = fmaf(r1_, pp.y, b);
              b = fmaf(r2_, pp.z, b);
              b = fmaf(r3_, pp.w, b);
            }
          }
          v = sc[nt][q] * scale + b;
        }
        sc[nt][q] = v;
        cmax[i] = fmaxf(cmax[i], v);
      }
    float corr[2];
#pragma unroll
    for (int i = 0; i < 2; i++) {
      cmax[i] = fmaxf(cmax[i], __shfl_xor_sync(~0u, cmax[i], 1));
      cmax[i] = fmaxf(cmax[i], __shfl_xor_sync(~0u, cmax[i], 2));
      const float mn = fmaxf(m[i], cmax[i]);
      corr[i] = mn == -INFINITY ? 1.f : expf(m[i] - mn);
      m[i] = mn;
    }
    float rsum[2] = {0.f, 0.f};
#pragma unroll
    for (int nt = 0; nt < 4; nt++)
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const int i = q >> 1;
        const float p = sc[nt][q] == -INFINITY ? 0.f : expf(sc[nt][q] - m[i]);
        sc[nt][q] = p;
        rsum[i] += p;
      }
#pragma unroll
    for (int i = 0; i < 2; i++) {
      rsum[i] += __shfl_xor_sync(~0u, rsum[i], 1);
      rsum[i] += __shfl_xor_sync(~0u, rsum[i], 2);
      l[i] = l[i] * corr[i] + rsum[i];
    }
#pragma unroll
    for (int d = 0; d < 16; d++) {
      o[d][0] *= corr[0]; o[d][1] *= corr[0];
      o[d][2] *= corr[1]; o[d][3] *= corr[1];
    }
    // O += P V (P hi / lo as the A operand, V via ldmatrix.trans)
#pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      uint32_t ph[4], pl[4];
      hilo2(sc[2 * kk][0], sc[2 * kk][1], ph[0], pl[0]);
      hilo2(sc[2 * kk][2], sc[2 * kk][3], ph[1], pl[1]);
      hilo2(sc[2 * kk + 1][0], sc[2 * kk + 1][1], ph[2], pl[2]);
      hilo2(sc[2 * kk + 1][2], sc[2 * kk + 1][3], ph[3], pl[3]);
#pragma unroll
      for (int dp = 0; dp < 8; dp++) {
        uint32_t b0, b1, b2, b3;
        ldsm_x4t(vs + swz2(kk * 16 + (lane & 15), dp * 2 + (lane >> 4)), b0, b1, b2, b3);
        mma16816(o[2 * dp], ph[0], ph[1], ph[2], ph[3], b0, b1);
        if constexpr (LO) mma16816(o[2 * dp], pl[0], pl[1], pl[2], pl[3], b0, b1);
        mma16816(o[2 * dp + 1], ph[0], ph[1], ph[2], ph[3], b2, b3);
        if constexpr (LO) mma16816(o[2 * dp + 1], pl[0], pl[1], pl[2], pl[3], b2, b3);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
  if (nsplit) {  // partials: (m, l) by the t4 == 0 lane, o unnormalised (V scale folded in)
    const float vsc = F8 ? 1.f / VS8 : 1.f;
#pragma unroll
    for (int i = 0; i < 2; i++) {
      if (!rv[i]) continue;
      float* out = part + (((size_t)(t * 16 + lr[i]) * H + h) * nsplit + blockIdx.z) * (DH + 2);
      if (t4 == 0) { out[0] = m[i]; out[1] = l[i]; }
#pragma unroll
      for (int d = 0; d < 16; d++)
#pragma unroll
        for (int e = 0; e < 2; e++) out[2 + d * 8 + 2 * t4 + e] = o[d][2 * i + e] * vsc;
    }
    return;
  }
#pragma unroll
  for (int i = 0; i < 2; i++) {
    if (!rv[i]) continue;
    const int r = r0 + lr[i];
    const float il = F8 ? 1.f / (l[i] * VS8) : 1.f / l[i];
#pragma unroll
    for (int d = 0; d < 16; d++)
#pragma unroll
      for (int e = 0; e < 2; e++) {
        const int c = d * 8 + 2 * t4 + e;
        const float gt = sigm(bf(G[(size_t)r * ldg + GATE_OFF + h * DH + c]));
        O[(size_t)r * QC + h * DH + c] = __float2bfloat16((o[d][2 * i + e] * il) * gt);
      }
  }
}

// the split verify tiles' partials -> O (sink and gate as k_attn_combine); grid (H, ntiles x 16)
__global__ __launch_bounds__(128) void k_attn_mma_combine(const float* part, const bf16* G, int ldg, bf16* O,
                                                         const int* tiles, int nsplit) {
  const int h = blockIdx.x, t = blockIdx.y >> 4, lr = blockIdx.y & 15, d = threadIdx.x;
  if (lr >= tiles[2 * t + 1]) return;
  const int r = tiles[2 * t] + lr;
  const float* p = part + ((size_t)(t * 16 + lr) * H + h) * nsplit * (DH + 2);
  const float sink = bf(G[(size_t)r * ldg + SINK_OFF + h]);
  float m = sink;
  for (int sp = 0; sp < nsplit; sp++)
    if (p[sp * (DH + 2) + 1] != 0.f) m = fmaxf(m, p[sp * (DH + 2)]);
  float l = expf(sink - m), acc = 0.f;
  for (int sp = 0; sp < nsplit; sp++) {
    const float* q = p + sp * (DH + 2);
    if (q[1] == 0.f) continue;
    const float c = expf(q[0] - m);
    l = fmaf(q[1], c, l);
    acc = fmaf(q[2 + d], c, acc);
  }
  const float g = sigm(bf(G[(size_t)r * ldg + GATE_OFF + h * DH + d]));
  O[(size_t)r * QC + h * DH + d] = __float2bfloat16((acc / l) * g);
}

// Prefill tile: 128 output features x 128 tokens per block, 8 warps along the features (16 each), every warp over all
// 128 tokens (16 n8 blocks). The weights never go through shared memory as bf16: each lane builds its MMA A fragments
// straight from the raw bytes (one k16 step = one NVFP4 scale block: 4 bytes per lane per step), so every dequantized
// fragment feeds 16 MMAs. NVFP4 scales are staged per k-step with the weights (2 stages, ~41 KB: 2 blocks per SM);
// MXFP8 preloads the tile's scales. SWI: the gate/up GEMM's epilogue applies the softcapped SwiGLU (gate = even
// feature, up = odd, partner via shfl; g and u rounded to bf16 first, as the unfused path) and writes hh [R][N / 2].
constexpr int M2_TN = 128, M2_TM = 128, M2_ST = 2;
template <bool FP4>
constexpr size_t m2_smem(int K) {
  return (size_t)M2_ST * M2_TM * ROWB + (size_t)M2_ST * M2_TN * (FP4 ? 32 : 64) +
         (FP4 ? (size_t)M2_ST * M2_TN * 4 : (size_t)M2_TN * (K / 32));
}
template <bool FP4, bool SWI>
__global__ __launch_bounds__(256) void k_moe_gemm2(inkk::MoeGemm a) {
  constexpr int WB = FP4 ? 32 : 64;
  const int t = blockIdx.y;
  if (t >= *a.ntiles) return;
  extern __shared__ __align__(128) uint8_t smem[];
  const int K = a.K, N = a.N;
  const int nsc = K / (FP4 ? 16 : 32);
  uint8_t* xs_p = smem;
  uint8_t* wr_p = xs_p + M2_ST * M2_TM * ROWB;
  uint8_t* sc_p = wr_p + M2_ST * M2_TN * WB;  // FP4: [stage][128 rows][4]; FP8: [128 rows][nsc]
  const uint32_t xs0 = (uint32_t)__cvta_generic_to_shared(xs_p), wr0 = (uint32_t)__cvta_generic_to_shared(wr_p),
                 sc0 = (uint32_t)__cvta_generic_to_shared(sc_p);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  const int e = a.tiles[3 * t], row0 = a.tiles[3 * t + 1], n = a.tiles[3 * t + 2];
  const int n0 = blockIdx.x * M2_TN;
  const uint8_t* Wg = a.W + (size_t)e * a.w_stride + (size_t)n0 * (FP4 ? K / 2 : K);
  const uint8_t* Sg = a.S + (size_t)e * a.s_stride + (size_t)n0 * nsc;
  if (!FP4)
    for (int i = tid; i < M2_TN * nsc / 4; i += 256) ((uint32_t*)sc_p)[i] = ((const uint32_t*)Sg)[i];
  __shared__ float lut[16];
  __shared__ int xrow[M2_TM];
  if (tid < 16) lut[tid] = c_e2m1[tid];
  if (tid < M2_TM) {
    const int pos = row0 + min(tid, n - 1);
    xrow[tid] = a.rowmap ? a.rowmap[pos] / a.rowdiv : pos;
  }
  __syncthreads();
  const int nk = K / MG_TK;
  auto stage = [&](int s, int k0) {
    const uint32_t xs = xs0 + s * M2_TM * ROWB, wr = wr0 + s * M2_TN * WB;
#pragma unroll
    for (int c = tid; c < M2_TM * 8; c += 256) {
      const int i = c >> 3, ch = c & 7;
      cp16(xs + swz(i, ch), a.X + (size_t)xrow[i] * a.ldx + k0 + ch * 8, i < n);
    }
#pragma unroll
    for (int c = tid; c < M2_TN * (WB / 16); c += 256) {
      const int row = c / (WB / 16), part = c % (WB / 16);
      cp16(wr + row * WB + part * 16, Wg + (size_t)row * (FP4 ? K / 2 : K) + (FP4 ? k0 / 2 : k0) + part * 16, true);
    }
    if (FP4 && tid < M2_TN) {
      const uint32_t dst = sc0 + s * M2_TN * 4 + tid * 4;
      const void* src = Sg + (size_t)tid * nsc + k0 / 16;
      asm volatile("cp.async.ca.shared.global [%0], [%1], 4;\n" ::"r"(dst), "l"(src));
    }
  };
  float acc[16][4];
#pragma unroll
  for (int b = 0; b < 16; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
#pragma unroll
  for (int s0 = 0; s0 < M2_ST - 1; s0++) {
    if (s0 < nk) stage(s0, s0 * MG_TK);
    cp_commit();
  }
  const int nbp = (n + 15) / 16;  // live pairs of n8 token blocks
  const int ra = warp * 16 + g, rb = ra + 8;
  for (int it = 0; it < nk; it++) {
    if (it + M2_ST - 1 < nk) stage((it + M2_ST - 1) % M2_ST, (it + M2_ST - 1) * MG_TK);
    cp_commit();
    cp_wait<M2_ST - 1>();
    __syncthreads();
    const int s = it % M2_ST, k0 = it * MG_TK;
    const uint8_t* wr = wr_p + s * M2_TN * WB;
    const uint32_t xs = xs0 + s * M2_TM * ROWB;
#pragma unroll
    for (int kk = 0; kk < MG_TK / 16; kk++) {
      uint32_t af[4];
      if (a.dbg) {
        af[0] = af[1] = af[2] = af[3] = 0x3f803f80u + (uint32_t)kk;
      } else if (FP4) {
        const float sa = e4m3f(sc_p[s * M2_TN * 4 + ra * 4 + kk]), sb = e4m3f(sc_p[s * M2_TN * 4 + rb * 4 + kk]);
        const uint32_t a0 = wr[ra * 32 + kk * 8 + t4], a2 = wr[ra * 32 + kk * 8 + 4 + t4];
        const uint32_t b0 = wr[rb * 32 + kk * 8 + t4], b2 = wr[rb * 32 + kk * 8 + 4 + t4];
        af[0] = fp4pair(a0, sa);
        af[1] = fp4pair(b0, sb);
        af[2] = fp4pair(a2, sa);
        af[3] = fp4pair(b2, sb);
      } else {
        const int xa = sc_p[ra * nsc + k0 / 32 + kk / 2], xb = sc_p[rb * nsc + k0 / 32 + kk / 2];
        const float sa = xa ? __int_as_float(xa << 23) : __int_as_float(0x00400000);
        const float sb = xb ? __int_as_float(xb << 23) : __int_as_float(0x00400000);
        const uint16_t* wa = (const uint16_t*)(wr + ra * 64 + kk * 16);
        const uint16_t* wb = (const uint16_t*)(wr + rb * 64 + kk * 16);
        const uint32_t q0 = wa[t4], q1 = wb[t4], q2 = wa[4 + t4], q3 = wb[4 + t4];
        const uint32_t q[4] = {q0, q1, q2, q3};
#pragma unroll
        for (int j = 0; j < 4; j++) {
          const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)q[j], __NV_E4M3);
          const float2 f = __half22float2(*(const __half2*)&h);
          const float sc = (j & 1) ? sb : sa;
          af[j] = bfpair(f.x * sc, f.y * sc);
        }
      }
#pragma unroll
      for (int p = 0; p < 8; p++) {
        if (p >= nbp) break;
        uint32_t b0, b1, b2, b3;
        ldsm_x4(xs + swz(p * 16 + (lane & 7) + ((lane >> 4) & 1) * 8, kk * 2 + ((lane >> 3) & 1)), b0, b1, b2, b3);
        mma16816(acc[2 * p], af[0], af[1], af[2], af[3], b0, b1);
        mma16816(acc[2 * p + 1], af[0], af[1], af[2], af[3], b2, b3);
      }
    }
    __syncthreads();
  }
  cp_wait<0>();
  const float gsc = FP4 ? a.gs[e] : 1.f;
#pragma unroll
  for (int b = 0; b < 16; b++)
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const int f = n0 + warp * 16 + g + (j >= 2 ? 8 : 0), tok = b * 8 + 2 * t4 + (j & 1);
      const float v = __bfloat162float(__float2bfloat16(acc[b][j] * gsc));
      if (SWI) {
        const float other = __shfl_xor_sync(~0u, v, 4);  // lane with g ^ 1: feature f ^ 1, same tokens
        if ((g & 1) == 0 && tok < n) {
          const float y = (tanhf(v / CAP_G) * CAP_G) * sigm(v) * (tanhf(other / CAP_U) * CAP_U);
          a.Y[(size_t)(row0 + tok) * (N / 2) + f / 2] = __float2bfloat16(y);
        }
      } else if (tok < n) {
        a.Y[(size_t)(row0 + tok) * N + f] = __float2bfloat16(v);
      }
    }
}

// Grouped expert GEMV for decode-sized steps (CUDA cores, no barriers in the K loop): one block of 8 warps per (32
// output rows, tile of <= PM pairs of one expert); a warp owns 4 rows; per step a lane takes one scale block (16 values:
// 8 bytes NVFP4 / 16 bytes MXFP8), sums value x input over it in fp32 and adds part x scale to the accumulator. The
// tile's inputs are staged once in shared memory as f32.
constexpr int GV_RW = 4, GV_ROWS = 8 * GV_RW;
template <bool FP4, int PM>
__global__ __launch_bounds__(256) void k_moe_gemv(inkk::MoeGemm a) {
  const int t = blockIdx.y;
  if (t >= *a.ntiles) return;
  extern __shared__ __align__(16) float xsf[];  // [PM][K]
  __shared__ float lut[16];
  const int K = a.K, N = a.N, tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int e = a.tiles[3 * t], row0 = a.tiles[3 * t + 1], n = a.tiles[3 * t + 2];
  if (tid < 16) lut[tid] = c_e2m1[tid];
  for (int p = 0; p < PM; p++) {
    const int pos = row0 + min(p, n - 1);
    const bf16* x = a.X + (size_t)(a.rowmap ? a.rowmap[pos] / a.rowdiv : pos) * a.ldx;
    for (int k = tid * 8; k < K; k += 256 * 8) {
      const uint4 u = *(const uint4*)(x + k);
      const bf16* b = (const bf16*)&u;
#pragma unroll
      for (int i = 0; i < 8; i++) xsf[p * K + k + i] = p < n ? bf(b[i]) : 0.f;
    }
  }
  __syncthreads();
  const int nb = K / 16;  // scale blocks per row (NVFP4: one scale each; MXFP8: a scale per 2 blocks)
  const int f0 = blockIdx.x * GV_ROWS + w * GV_RW;
  const uint8_t* W = a.W + (size_t)e * a.w_stride;
  const uint8_t* S = a.S + (size_t)e * a.s_stride;
  const int nsc = FP4 ? K / 16 : K / 32;
  float acc[GV_RW][PM];
#pragma unroll
  for (int r = 0; r < GV_RW; r++)
#pragma unroll
    for (int p = 0; p < PM; p++) acc[r][p] = 0.f;
  for (int b = lane; b < nb; b += 32) {
    float sc[GV_RW];
    float wv[GV_RW][16];
#pragma unroll
    for (int r = 0; r < GV_RW; r++) {
      const size_t row = (size_t)(f0 + r);
      if (FP4) {
        const uint2 u = __ldg((const uint2*)(W + row * (K / 2)) + b);
#pragma unroll
        for (int j = 0; j < 16; j++) wv[r][j] = lut[((j < 8 ? u.x : u.y) >> ((j & 7) * 4)) & 15];
        sc[r] = e4m3f(S[row * nsc + b]);
      } else {
        const uint4 u = __ldg((const uint4*)(W + row * K) + b);
        const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int j = 0; j < 16; j += 2) {
          const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ww[j >> 2] >> ((j & 2) * 8)), __NV_E4M3);
          const float2 f = __half22float2(*(const __half2*)&h);
          wv[r][j] = f.x;
          wv[r][j + 1] = f.y;
        }
        const int sx = S[row * nsc + (b >> 1)];
        sc[r] = sx ? __int_as_float(sx << 23) : __int_as_float(0x00400000);
      }
    }
#pragma unroll
    for (int p = 0; p < PM; p++) {
      if (p >= n) break;
      const float4* xp = (const float4*)(xsf + p * K + b * 16);
      float xv[16];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 v = xp[q];
        xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < GV_RW; r++) {
        float part = 0.f;
#pragma unroll
        for (int j = 0; j < 16; j++) part = fmaf(wv[r][j], xv[j], part);
        acc[r][p] = fmaf(part, sc[r], acc[r][p]);
      }
    }
  }
  const float gsc = FP4 ? a.gs[e] : 1.f;
#pragma unroll
  for (int p = 0; p < PM; p++) {
    float v[GV_RW];
#pragma unroll
    for (int r = 0; r < GV_RW; r++) v[r] = bf(__float2bfloat16(warp_sum(acc[r][p]) * gsc));
    if (lane != 0 || p >= n) continue;
    if (a.swi) {  // fused softcapped SwiGLU (rows 2i = gate, 2i + 1 = up; k_swiglu's arithmetic on the bf16 values)
#pragma unroll
      for (int r = 0; r < GV_RW; r += 2) {
        const float g = v[r], u = v[r + 1];
        const float y = (tanhf(g / CAP_G) * CAP_G) * sigm(g) * (tanhf(u / CAP_U) * CAP_U);
        a.Y[(size_t)(row0 + p) * (N / 2) + (f0 + r) / 2] = __float2bfloat16(y);
      }
    } else {
#pragma unroll
      for (int r = 0; r < GV_RW; r++) a.Y[(size_t)(row0 + p) * N + f0 + r] = __float2bfloat16(v[r]);
    }
  }
}

// ---- W8 dense GEMV (`fast`: INK_W8 / INK_HEAD8): weights e4m3 [N][K] with one f32 scale per output row (quantized at
// load from the bf16 values), bf16 activations staged as f32, fp32 accumulate, x scale, one rounding. <= 8 rows (PM).
// One block per 32 output rows (8 warps x 4 rows); a lane takes 16 weights of each of its warp's rows per iteration.
template <int PM>
__global__ __launch_bounds__(256) void k_w8_gemv(const bf16* X, int ldx, const uint8_t* W, const float* S, void* Y,
                                                 int f32out, int ldy, int M, int N, int K) {
  extern __shared__ __align__(16) float xsf[];  // [PM][K]
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  for (int p = 0; p < PM; p++) {
    const bf16* x = X + (size_t)min(p, M - 1) * ldx;
    for (int k = tid * 8; k < K; k += 256 * 8) {
      const uint4 u = *(const uint4*)(x + k);
      const bf16* b = (const bf16*)&u;
#pragma unroll
      for (int i = 0; i < 8; i++) xsf[p * K + k + i] = p < M ? bf(b[i]) : 0.f;
    }
  }
  __syncthreads();
  const int nb = K / 16, f0 = blockIdx.x * GV_ROWS + w * GV_RW;
  float acc[GV_RW][PM];
#pragma unroll
  for (int r = 0; r < GV_RW; r++)
#pragma unroll
    for (int p = 0; p < PM; p++) acc[r][p] = 0.f;
  for (int b = lane; b < nb; b += 32) {
    float wv[GV_RW][16];
#pragma unroll
    for (int r = 0; r < GV_RW; r++) {
      const size_t row = (size_t)min(f0 + r, N - 1);
      const uint4 u = __ldg((const uint4*)(W + row * K) + b);
      const uint32_t ww[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
      for (int j = 0; j < 16; j += 2) {
        const __half2_raw h = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(ww[j >> 2] >> ((j & 2) * 8)), __NV_E4M3);
        const float2 f = __half22float2(*(const __half2*)&h);
        wv[r][j] = f.x;
        wv[r][j + 1] = f.y;
      }
    }
#pragma unroll
    for (int p = 0; p < PM; p++) {
      if (p >= M) break;
      const float4* xp = (const float4*)(xsf + p * K + b * 16);
      float xv[16];
#pragma unroll
      for (int q = 0; q < 4; q++) {
        const float4 v = xp[q];
        xv[4 * q] = v.x; xv[4 * q + 1] = v.y; xv[4 * q + 2] = v.z; xv[4 * q + 3] = v.w;
      }
#pragma unroll
      for (int r = 0; r < GV_RW; r++)
#pragma unroll
        for (int j = 0; j < 16; j++) acc[r][p] = fmaf(wv[r][j], xv[j], acc[r][p]);
    }
  }
#pragma unroll
  for (int r = 0; r < GV_RW; r++) {
    const int f = f0 + r;
    const float sc = f < N ? S[f] : 0.f;
#pragma unroll
    for (int p = 0; p < PM; p++) {
      const float v = warp_sum(acc[r][p]) * sc;
      if (lane == 0 && p < M && f < N) {
        if (f32out) ((float*)Y)[(size_t)p * ldy + f] = v;
        else ((bf16*)Y)[(size_t)p * ldy + f] = __float2bfloat16(v);
      }
    }
  }
}
// load-time quantization: per output row scale = amax / 448, q = e4m3(w / scale) (round to nearest)
__global__ __launch_bounds__(256) void k_w8_quant(const bf16* W, int K, uint8_t* Q, float* S) {
  __shared__ float red[8];
  const size_t row = blockIdx.x;
  const bf16* wr = W + row * K;
  float mx = 0.f;
  for (int k = threadIdx.x; k < K; k += 256) mx = fmaxf(mx, fabsf(bf(wr[k])));
  mx = warp_max(mx);
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
  __syncthreads();
  mx = 0.f;
  for (int i = 0; i < 8; i++) mx = fmaxf(mx, red[i]);
  const float sc = mx > 0.f ? mx / 448.f : 1.f;
  if (threadIdx.x == 0) S[row] = sc;
  for (int k = threadIdx.x; k < K; k += 256) Q[row * K + k] = f_e4m3(bf(wr[k]) / sc);
}

// grid (R, INTER / 256): pair rows on x. Rows on y (as before 2026-11-30) failed to launch, silently, from R = T x TOPK
// = 65,536 (8,192-row chunks under fast): grid.y <= 65,535.
__global__ void k_swiglu(const bf16* GU, bf16* Hh) {
  const int i = blockIdx.y * blockDim.x + threadIdx.x, r = blockIdx.x;
  if (i >= INTER) return;
  const float g = bf(GU[(size_t)r * 2 * INTER + 2 * i]), u = bf(GU[(size_t)r * 2 * INTER + 2 * i + 1]);
  const float y = (tanhf(g / CAP_G) * CAP_G) * sigm(g) * (tanhf(u / CAP_U) * CAP_U);
  Hh[(size_t)r * INTER + i] = __float2bfloat16(y);
}
// 2026-11-30, fast MoE glue. k_swiglu_amax: k_swiglu (same hh bits) + max |hh| of the call in the same pass (max is
// order-independent, so the same value as k_amax over hh). k_swiglu_q: SwiGLU straight into the W4A4 activation of the
// down GEMM (one block per sorted pair row, one thread per 16-block; hh rounded to bf16 first, as k_fast_quant reads it),
// with the fixed global scale of |hh| <= CAP_G x CAP_U instead of the measured amax: hh never goes to memory.
__global__ void k_swiglu_amax(const bf16* GU, bf16* Hh, unsigned* amax) {
  const int i = blockIdx.y * blockDim.x + threadIdx.x, r = blockIdx.x;
  float m = 0.f;
  if (i < INTER) {
    const float g = bf(GU[(size_t)r * 2 * INTER + 2 * i]), u = bf(GU[(size_t)r * 2 * INTER + 2 * i + 1]);
    const bf16 y = __float2bfloat16((tanhf(g / CAP_G) * CAP_G) * sigm(g) * (tanhf(u / CAP_U) * CAP_U));
    Hh[(size_t)r * INTER + i] = y;
    m = fabsf(bf(y));
  }
  m = warp_max(m);
  if ((threadIdx.x & 31) == 0) atomicMax(amax, __float_as_uint(m));
}
__global__ void k_swiglu_q(const bf16* GU, const int* idx, const int* perm, const int* offs, const long long* sfoff,
                           const float* gin, uint8_t* aq, uint8_t* sfa) {
  const int pos = blockIdx.x, t = threadIdx.x;
  const int e = idx[perm[pos]], local = pos - offs[e];
  const uint4* gp = (const uint4*)(GU + (size_t)pos * 2 * INTER + t * 32);
  float v[16];
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const uint4 u4 = gp[q];
    const bf16* b = (const bf16*)&u4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      const float g = bf(b[2 * j]), u = bf(b[2 * j + 1]);
      v[q * 4 + j] = bf(__float2bfloat16((tanhf(g / CAP_G) * CAP_G) * sigm(g) * (tanhf(u / CAP_U) * CAP_U)));
    }
  }
  quant_fp4_block(v, *gin, aq + (size_t)pos * (INTER / 2) + t * 8, sfa + sfoff[e] + sf_off(local, t, cdiv(INTER / 16, 4)));
}
__global__ void k_set_amax(unsigned* amax, float v) { *amax = __float_as_uint(v); }
__global__ void k_combine(const bf16* Y, const float* wt, const int* inv, float* O) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
  if (c >= D) return;
  float acc = 0.f;
#pragma unroll
  for (int j = 0; j < TOPK; j++) acc = fmaf(wt[t * TOPK + j], bf(Y[(size_t)inv[t * TOPK + j] * D + c]), acc);
  O[(size_t)t * D + c] = acc;
}

// ---------------------------------------------------------------------------------------------------------- skinny
// A copy of skinny.cu's kernel (bf16 tensor cores, weights streamed once, split-K partials reduced in order) with an
// f32 output option (the head's logits) and an output row stride.
constexpr int SK_TN = 64, SK_TK = 64, SK_NWS = 4;
#ifndef SK_ST
#define SK_ST 4  // cp.async stages (skinny.cu has 2; 4 measured faster for Inkling decode)
#endif
// W8: W is e4m3 [N][K] with a f32 scale per output row (S8): a stage converts 64 x 64 weights to the bf16 rows the
// MMAs read (exact), and the scale multiplies the fp32 sums.
template <int NB, bool W8 = false>
__global__ void __launch_bounds__(SK_NWS * 32) k_skinny(const bf16* x, const bf16* W, void* y, int f32out, int ldy,
                                                       float* part, int M, int N, int K, int kper, inkk::SkSegs sg,
                                                       const float* S8 = nullptr) {
  constexpr int MR = 8 * NB, ST = NB <= 2 ? SK_ST : 2;  // static smem cap 48 KB
  __shared__ __align__(128) uint8_t smem[ST * (SK_TN + MR) * ROWB];
  const uint32_t s0 = (uint32_t)__cvta_generic_to_shared(smem);
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, g = lane >> 2, t4 = lane & 3;
  int bx = blockIdx.x;
  if (sg.nseg) {  // several GEMVs in one launch (same K and M): this block's segment
    int i = 0;
    while (i + 1 < sg.nseg && bx >= sg.nt0[i + 1]) i++;
    if ((int)blockIdx.y >= sg.ks[i]) return;
    bx -= sg.nt0[i];
    x = sg.x[i]; W = sg.W[i]; y = sg.y[i]; N = sg.N[i]; ldy = sg.N[i]; kper = sg.kper[i];
    part = sg.ks[i] > 1 ? part + sg.poff[i] : nullptr;
  }
  const int n0 = bx * SK_TN, kb = blockIdx.y * kper, ke = min(K, kb + kper);
  // W8: the next stage's e4m3 weights are loaded into registers before the current stage's MMAs and converted into
  // shared memory after them, so the loads overlap the math (a blocking load + convert in stage() did not)
  constexpr int WPT = W8 ? SK_TN * 4 / (SK_NWS * 32) : 1;
  uint4 wpre[WPT];
  auto wload = [&](int k0) {
#pragma unroll
    for (int q = 0; q < WPT; q++) {
      const int i = tid + q * SK_NWS * 32, r = i >> 2, c = i & 3, nn = n0 + r;
      wpre[q] = nn < N ? __ldg((const uint4*)((const uint8_t*)W + (size_t)nn * K + k0 + c * 16)) : make_uint4(0, 0, 0, 0);
    }
  };
  auto wstore = [&](int s) {
    const uint32_t sw = s0 + s * (SK_TN + MR) * ROWB;
#pragma unroll
    for (int q = 0; q < WPT; q++) {
      const int i = tid + q * SK_NWS * 32, r = i >> 2, c = i & 3;
      const uint4 u = wpre[q];
      {
        const uint32_t w4[4] = {u.x, u.y, u.z, u.w};
        uint4 o2[2];
        uint32_t* ow = (uint32_t*)o2;
#pragma unroll
        for (int e = 0; e < 8; e++) {
          const __half2_raw hh = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t)(w4[e >> 1] >> (16 * (e & 1))), __NV_E4M3);
          const float2 f = __half22float2(*(const __half2*)&hh);
          ow[e] = bfpair(f.x, f.y);
        }
        *(uint4*)(smem + (sw - s0) + swz(r, 2 * c)) = o2[0];
        *(uint4*)(smem + (sw - s0) + swz(r, 2 * c + 1)) = o2[1];
      }
    }
  };
  auto stage = [&](int s, int k0) {
    uint32_t sw = s0 + s * (SK_TN + MR) * ROWB, sx = sw + SK_TN * ROWB;
    if (!W8) {
      for (int i = tid; i < SK_TN * 8; i += SK_NWS * 32) {
        int r = i >> 3, c = i & 7, nn = n0 + r;
        cp16(sw + swz(r, c), W + (size_t)min(nn, N - 1) * K + k0 + c * 8, nn < N);
      }
    }
    for (int i = tid; i < MR * 8; i += SK_NWS * 32) {
      int r = i >> 3, c = i & 7;
      cp16(sx + swz(r, c), x + (size_t)min(r, M - 1) * K + k0 + c * 8, r < M);
    }
  };
  float acc[NB][4];
#pragma unroll
  for (int b = 0; b < NB; b++) acc[b][0] = acc[b][1] = acc[b][2] = acc[b][3] = 0.f;
  int nst = (ke - kb) / SK_TK;
#pragma unroll
  for (int s = 0; s < ST - 1; s++) {
    if (s < nst) {
      stage(s, kb + s * SK_TK);
      if (W8) { wload(kb + s * SK_TK); wstore(s); }
    }
    cp_commit();
  }
  for (int it = 0; it < nst; it++) {
    const bool nxt = it + ST - 1 < nst;
    if (nxt) {
      stage((it + ST - 1) % ST, kb + (it + ST - 1) * SK_TK);
      if (W8) wload(kb + (it + ST - 1) * SK_TK);
    }
    cp_commit();
    cp_wait<ST - 1>();
    __syncthreads();
    uint32_t sw = s0 + (it % ST) * (SK_TN + MR) * ROWB, sx = sw + SK_TN * ROWB;
#pragma unroll
    for (int kk = 0; kk < SK_TK / 16; kk++) {
      uint32_t a0, a1, a2, a3;
      ldsm_x4(sw + swz(warp * 16 + (lane & 15), kk * 2 + (lane >> 4)), a0, a1, a2, a3);
#pragma unroll
      for (int b = 0; b < NB; b++) {
        uint32_t b0, b1;
        ldsm_x2(sx + swz(b * 8 + (lane & 7), kk * 2 + ((lane >> 3) & 1)), b0, b1);
        mma16816(acc[b], a0, a1, a2, a3, b0, b1);
      }
    }
    if (W8 && nxt) wstore((it + ST - 1) % ST);  // its buffer was last read in iteration it - 1
    __syncthreads();
  }
  const int fa = n0 + warp * 16 + g, fb = fa + 8;
#pragma unroll
  for (int b = 0; b < NB; b++) {
    int m0 = b * 8 + 2 * t4;
#pragma unroll
    for (int j = 0; j < 4; j++) {
      int f = j < 2 ? fa : fb, m = m0 + (j & 1);
      if (f >= N || m >= M) continue;
      const float v = W8 ? acc[b][j] * S8[f] : acc[b][j];
      if (part) part[((size_t)blockIdx.y * M + m) * N + f] = v;
      else if (f32out) ((float*)y)[(size_t)m * ldy + f] = v;
      else ((bf16*)y)[(size_t)m * ldy + f] = __float2bfloat16(v);
    }
  }
}
__global__ void k_skinny_reduce(const float* part, int ks, int M, int N, void* y, int f32out, int ldy, inkk::SkSegs sg) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (sg.nseg) {
    int j = 0;
    while (j < sg.nseg && i >= (size_t)M * sg.N[j]) { i -= (size_t)M * sg.N[j]; j++; }
    if (j >= sg.nseg || sg.ks[j] <= 1) return;
    part += sg.poff[j]; ks = sg.ks[j]; N = sg.N[j]; ldy = N; y = sg.y[j];
  }
  if (i >= (size_t)M * N) return;
  float s = 0.f;
  for (int k = 0; k < ks; k++) s += part[(size_t)k * M * N + i];
  const size_t m = i / N, f = i % N;
  if (f32out) ((float*)y)[m * ldy + f] = s;
  else ((bf16*)y)[m * ldy + f] = __float2bfloat16(s);
}

// ---------------------------------------------------------------------------------------------------------- misc
__global__ void k_softcap(float* lg, int ld, int n, float cap) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float& v = lg[(size_t)blockIdx.y * ld + i];
  v = tanhf(v / cap) * cap;
}
__global__ __launch_bounds__(1024) void k_argmax(const float* lg, int ld, int n, int* out) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const float* x = lg + (size_t)blockIdx.x * ld;
  float v = -INFINITY;
  int id = 0;
  for (int i = threadIdx.x; i < n; i += 1024)
    if (x[i] > v) { v = x[i]; id = i; }
  for (int o = 16; o; o >>= 1) {
    const float v2 = __shfl_xor_sync(~0u, v, o);
    const int i2 = __shfl_xor_sync(~0u, id, o);
    if (v2 > v || (v2 == v && i2 < id)) { v = v2; id = i2; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = id; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 32; w++)
      if (bv[w] > v || (bv[w] == v && bi[w] < id)) { v = bv[w]; id = bi[w]; }
    out[blockIdx.x] = id;
  }
}
__global__ void k_gather(const bf16* x, const int* rows, int D_, bf16* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= D_) return;
  out[(size_t)blockIdx.y * D_ + i] = x[(size_t)rows[blockIdx.y] * D_ + i];
}
__global__ void k_copyf(const float* x, float* y, size_t n) {
  const size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = x[i];
}

// ---------------------------------------------------------------------------------------------------------- fast
// `fast` preset: NVFP4 W4A4 experts on the CUTLASS grouped GEMM. Weight scales are reordered into the SF atom layout
// at load; activations get a dynamic per-step per-tensor global scale gin = 2688 / amax (amax -> 6 x 448).
__global__ void k_sf_reorder(const uint8_t* src, int N, int K16, int nkt, uint8_t* out) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N * K16) return;
  const int r = i / K16, kb = i % K16;
  out[sf_off(r, kb, nkt)] = src[i];
}
// max |x| (the same value as one scalar pass: max is order-independent). 2026-11-29: 16-byte loads and a grid sized to the
// GPU (was 96 blocks of 2-byte loads, ~20 GB/s); n % 8 == 0 and X 16-byte aligned (activation buffers), tail done scalar.
__global__ void k_amax(const bf16* X, size_t n, unsigned* out) {
  float m = 0.f;
  const size_t n8 = n / 8, stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
    const uint4 u = ((const uint4*)X)[i];
    const bf16* b = (const bf16*)&u;
#pragma unroll
    for (int j = 0; j < 8; j++) m = fmaxf(m, fabsf(bf(b[j])));
  }
  for (size_t i = n8 * 8 + (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) m = fmaxf(m, fabsf(bf(X[i])));
  m = warp_max(m);
  if ((threadIdx.x & 31) == 0) atomicMax(out, __float_as_uint(m));
}
// per expert: cnt, SF offset of its row group, alpha = gs[e] / gin; gin = 2688 / amax
__global__ void k_fast_setup(const int* offs, const float* gs, const unsigned* amax, int nkt, long long* sfoff, int* cnt,
                             float* alpha, float* gin) {
  __shared__ int sa[NE];
  const int e = threadIdx.x;
  const int c = offs[e + 1] - offs[e];
  cnt[e] = c;
  sa[e] = cdiv(c, 128);
  __syncthreads();
  if (e == 0) {
    long long acc = 0;
    for (int i = 0; i < NE; i++) { const int t = sa[i]; sa[i] = (int)acc; acc += t; }
  }
  __syncthreads();
  sfoff[e] = (long long)sa[e] * nkt * 512;
  const float am = fmaxf(__uint_as_float(*amax), 1e-12f), gi = 2688.f / am;
  alpha[e] = gs[e] / gi;
  if (e == 0) *gin = gi;
}
// one block per sorted pair row, one thread per 16-block
__global__ void k_fast_quant(const bf16* X, int ldx, const int* rowmap, int rowdiv, const int* idx, const int* perm,
                             const int* offs, const long long* sfoff, const float* gin, int K, uint8_t* aq, uint8_t* sfa) {
  const int pos = blockIdx.x, t = threadIdx.x;
  const int e = idx[perm[pos]], local = pos - offs[e];
  const bf16* x = X + (size_t)(rowmap ? rowmap[pos] / rowdiv : pos) * ldx + t * 16;
  float v[16];
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = bf(x[i]);
  quant_fp4_block(v, *gin, aq + (size_t)pos * (K / 2) + t * 8, sfa + sfoff[e] + sf_off(local, t, cdiv(K / 16, 4)));
}

float* g_skpart = nullptr;
size_t g_skpart_n = 0;
int g_nsm = 0;
// a long chunk's newest 1,023 rows: step scratch -> the slot's ring (after the attention that read the older rows)
__global__ __launch_bounds__(128) void k_ring_store(uint8_t* cache, inkk::KvMap km, inkk::Step s, int rowb) {
  const int r = blockIdx.x, sq = s.rseq[r], pos = s.rpos[r], thr = km.thr[sq];
  if (pos < thr) return;  // a short sequence: written to the ring directly
  const int n = s.srow0[sq + 1] - s.srow0[sq];
  if (pos < thr + n - (WIN - 1)) return;
  const uint4* a = (const uint4*)(cache + (km.scr0 + (size_t)r) * rowb);
  uint4* b = (uint4*)(cache + ((size_t)s.sslot[sq] * km.cap + pos % km.cap) * rowb);
  for (int i = threadIdx.x; i < rowb / 16; i += 128) b[i] = a[i];
}
// sliding-window K/V rows [lo, lo + n) of one slot, all sliding apps: ring -> ring (possibly of another capacity)
__global__ __launch_bounds__(128) void k_ring_copy(const uint8_t* src, size_t s_app, int s_cap, int s_slot, uint8_t* dst,
                                                  size_t d_app, int d_cap, int d_slot, int lo, int rowb) {
  const int pos = lo + blockIdx.x;
  const uint4* a = (const uint4*)(src + blockIdx.y * s_app + ((size_t)s_slot * s_cap + pos % s_cap) * rowb);
  uint4* b = (uint4*)(dst + blockIdx.y * d_app + ((size_t)d_slot * d_cap + pos % d_cap) * rowb);
  for (int i = threadIdx.x; i < rowb / 16; i += 128) b[i] = a[i];
}
}  // namespace

namespace inkk {
template <bool FP4, int NB>
static void mg_attr() {
  CK(cudaFuncSetAttribute(k_moe_gemm<FP4, NB>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)mg_smem<FP4, NB>(2304)));
}
void init() {
  CK(cudaFuncSetAttribute(k_attn_tile, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)AT_SMEM));
  mg_attr<true, 1>(); mg_attr<true, 2>(); mg_attr<true, 4>(); mg_attr<true, 8>();
  mg_attr<false, 1>(); mg_attr<false, 2>(); mg_attr<false, 4>(); mg_attr<false, 8>();
  CK(cudaDeviceGetAttribute(&g_nsm, cudaDevAttrMultiProcessorCount, 0));
  g_skpart_n = (size_t)8 << 20;  // fixed: CUDA graphs capture the pointer
  g_skpart = dalloc<float>(g_skpart_n);
}
void embed(const int* tok, const bf16* E, const bf16* w, float* X, int T, cudaStream_t st) {
  k_embed<<<T, 256, 0, st>>>(tok, E, w, X);
}
// image rows (2026-11-26): X[rows[k]] = src[k] (bf16 image features; they bypass embed_norm, as in the reference)
__global__ __launch_bounds__(256) void k_emb_rows(const bf16* src, const int* rows, float* X) {
  const int k = blockIdx.x;
  const bf16* s = src + (size_t)k * D;
  float* x = X + (size_t)rows[k] * D;
  for (int i = threadIdx.x; i < D; i += 256) x[i] = bf(s[i]);
}
void emb_rows(const bf16* src, const int* rows, int n, float* X, cudaStream_t st) {
  if (n > 0) k_emb_rows<<<n, 256, 0, st>>>(src, rows, X);
}
void row(const RowArgs& a, const Step& s, int T, cudaStream_t st) { k_row<<<T, 256, 0, st>>>(a, s); }
void conv_state(const void* X, bool xf32, int ld, float* stk, int C, int app, const Step& s, int nseq, const int* sspec,
                float* tape, cudaStream_t st) {
  k_conv_state<<<dim3(cdiv(C, 256), gy(nseq)), 256, 0, st>>>(X, xf32, ld, stk, C, app, s, sspec, tape);
}
void conv_commit(float* stk, const float* tape, int C, const int* sslot, const int* snpend, int nseq, cudaStream_t st) {
  k_conv_commit<<<dim3(cdiv(C, 256), NAPPS, nseq), 256, 0, st>>>(stk, tape, C, sslot, snpend);
}
void tap(const void* X, bool xf32, bf16* taps, int j, int T, cudaStream_t st) {
  k_tap<<<dim3(D / 256, gy(T)), 256, 0, st>>>(X, xf32 ? 1 : 0, taps, j);
}
void gates(GateSet a, int n, int T, cudaStream_t st) {
  static bool attr = false;
  if (!attr) { launch_check("ink attr"); CK(cudaFuncSetAttribute(k_gate_down, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * D * 4)); attr = true; }
  a.dstride = (long)T * RANK;
  a.sstride = (long)T * 18;
  a.roff = (long)T * 16;
  if (a.hl_a && T > 64) {  // prefill-sized: the three products on tensor cores (hi / lo split of the f32 inputs)
    for (int g = 0; g < n; g++) {
      float* dd = a.dd + g * a.dstride;
      k_gate_cat_hilo<<<T, 256, 0, st>>>(a.Hs[g], a.M[g], T, a.hl_a);
      gemm_bf16_f32(a.hl_a, a.Wd[g], a.hl_o, 2 * T, RANK, 2 * D, st);
      k_add2<<<cdiv(T * RANK, 256), 256, 0, st>>>(a.hl_o, T, RANK, dd);
      k_hilo<<<cdiv(T * RANK, 256), 256, 0, st>>>(dd, T, RANK, a.hl_a);
      gemm_bf16_f32(a.hl_a, a.Wf[g], a.hl_o, 2 * T, D, RANK, st);
      gemm_bf16_f32(a.hl_a, a.Wg[g], a.hl_o2, 2 * T, D, RANK, st);
      k_gate_mix2<<<dim3(D / 256, gy(T)), 256, 0, st>>>(a.hl_o, a.hl_o2, a.Hs[g], a.M[g], a.O[g], a.ssq + g * a.sstride, T);
    }
    k_gate_norm<<<dim3(D / 256, gy(T), n), 256, 0, st>>>(a);
    return;
  }
  k_gate_rs<<<dim3(T, 1, n), 256, 0, st>>>(a);
  // INK_GATE_TILE=1 (opt-in, default 0): prefill-sized steps on the register-tiled kernel (same bits)
  static const bool gtile = env_int("INK_GATE_TILE", 0) != 0;
  if (gtile && T > 64) k_gate_down_t<<<dim3(cdiv(T, GT_R), RANK / GT_O, n), 256, 0, st>>>(a, T);
  else k_gate_down<<<dim3(cdiv(T, 4), T <= 64 ? RANK / 8 : 1, n), 256, 8 * D * 4, st>>>(a, T);
  if (T <= 1) k_gate_mix<1><<<dim3(D / 256, gy(T), n), 256, 0, st>>>(a, T);
  else if (T <= 4) k_gate_mix<4><<<dim3(D / 256, 1, n), 256, 0, st>>>(a, T);
  else k_gate_mix<8><<<dim3(D / 256, gy(cdiv(T, 8)), n), 256, 0, st>>>(a, T);
  k_gate_norm<<<dim3(D / 256, gy(T), n), 256, 0, st>>>(a);
}
void qprep(const bf16* G, int ldg, const float* qs, const float* rsw, float* Qo, float* Ro, bool logscale, const Step& s,
           int T, cudaStream_t st) {
  k_qprep<<<dim3(H, gy(T)), 32, 0, st>>>(G, ldg, qs, rsw, Qo, Ro, logscale ? 1 : 0, s);
}
void kv_conv(const bf16* L, int ld, bool dyn, const float* stk, const float* w, uint8_t* cache, const KvMap& km, bool f8,
             bool key, int app, const Step& s, int T, bool upd, cudaStream_t st) {
  const int u = upd ? 1 : 0;
  if (f8) k_kv_conv<true><<<dim3(HKV, gy(T)), DH, 0, st>>>(L, ld, dyn ? 1 : 0, stk, w, cache, km, key ? 1 : 0, app, s, u);
  else k_kv_conv<false><<<dim3(HKV, gy(T)), DH, 0, st>>>(L, ld, dyn ? 1 : 0, stk, w, cache, km, key ? 1 : 0, app, s, u);
}
void attn_tile(const float* Q, const float* RS, const float* projT, const bf16* G, int ldg, const bf16* kc,
               const bf16* vc, const KvMap& km, int window, bf16* O, const int* tiles, int ntiles, const Step& s,
               cudaStream_t st) {
  if (!ntiles) return;
  k_attn_tile<<<dim3(HKV, gy(ntiles)), 256, AT_SMEM, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s);
}
void attn_split(const float* Q, const float* RS, const float* projT, const bf16* G, int ldg, const uint8_t* kc,
                const uint8_t* vc, const KvMap& km, bool f8, int window, bf16* O, float* part, const int* srows,
                int nsrows, int chunk, int nsplit, const Step& s, cudaStream_t st) {
  if (!nsrows) return;
  const dim3 gr(HKV, nsrows, nsplit);
  if (f8) k_attn_split<true><<<gr, 96, 0, st>>>(Q, RS, projT, kc, vc, km, window, part, srows, chunk, nsplit, s);
  else k_attn_split<false><<<gr, 96, 0, st>>>(Q, RS, projT, kc, vc, km, window, part, srows, chunk, nsplit, s);
  k_attn_combine<<<dim3(H, gy(nsrows)), DH, 0, st>>>(part, G, ldg, O, srows, nsplit);
}
void attn_mma(const float* Q, const float* RS, const float* projT, const bf16* G, int ldg, const uint8_t* kc,
              const uint8_t* vc, const KvMap& km, bool f8, int window, bf16* O, const int* tiles, int ntiles,
              const Step& s, bool small, cudaStream_t st, float* part, int nsplit) {
  if (!ntiles) return;
  const int bd = small ? 96 : 192;  // every tile <= 16 rows: the first 16-row half's 3 warps only (two blocks per SM)
  if (nsplit && !small) nsplit = 0;  // partials are laid out for tiles of <= 16 rows
  const dim3 gr(HKV, ntiles, nsplit ? nsplit : 1);
  // INK_ATTN_V2=1 (opt-in, default 0; gated 2026-11-29: logits byte-identical, served greedy byte-identical): the same
  // arithmetic at two blocks per SM (k_attn_mma<.., true>); 0 = the 2026-11-23 kernel
  // INK_ATTN_LO=0 (opt-in, default 1; needs INK_ATTN_V2=1): under the `fast` preset (INK_FAST=1) drop the low halves
  // (gated 2026-11-29: KL inside fast's envelope on the 300 / 1400 / 8k sets). Never dropped outside fast (exact).
  static const bool fast = env_int("INK_FAST", 0) != 0;
  static const bool v2 = env_int("INK_ATTN_V2", 0) != 0, lo = !fast || env_int("INK_ATTN_LO", 1) != 0;
  if (v2 && !lo && f8) k_attn_mma<true, true, false><<<gr, bd, 0, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s, part, nsplit);
  else if (v2 && !lo) k_attn_mma<false, true, false><<<gr, bd, 0, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s, part, nsplit);
  else if (v2 && f8) k_attn_mma<true, true><<<gr, bd, 0, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s, part, nsplit);
  else if (v2) k_attn_mma<false, true><<<gr, bd, 0, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s, part, nsplit);
  else if (f8) k_attn_mma<true, false><<<gr, bd, 0, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s, part, nsplit);
  else k_attn_mma<false, false><<<gr, bd, 0, st>>>(Q, RS, projT, G, ldg, kc, vc, km, window, O, tiles, s, part, nsplit);
  if (nsplit) k_attn_mma_combine<<<dim3(H, gy(ntiles * 16)), DH, 0, st>>>(part, G, ldg, O, tiles, nsplit);
}
void ring_store(uint8_t* cache, const KvMap& km, const Step& s, int T, int rowb, cudaStream_t st) {
  k_ring_store<<<T, 128, 0, st>>>(cache, km, s, rowb);
}
void ring_copy(const uint8_t* src, size_t s_app, int s_cap, int s_slot, uint8_t* dst, size_t d_app, int d_cap, int d_slot,
               int lo, int n, int napps, int rowb, cudaStream_t st) {
  if (n > 0) k_ring_copy<<<dim3(n, napps), 128, 0, st>>>(src, s_app, s_cap, s_slot, dst, d_app, d_cap, d_slot, lo, rowb);
}
void router(const float* X, const bf16* W, float* out, int T, bf16* hl_a, float* hl_o, cudaStream_t st) {
  if (hl_a && T > 64) {  // prefill-sized: tensor cores, hi / lo split of the f32 input
    k_hilo<<<cdiv(T * D, 256), 256, 0, st>>>(X, T, D, hl_a);
    gemm_bf16_f32(hl_a, W, hl_o, 2 * T, NE, D, st);
    k_add2<<<cdiv(T * NE, 256), 256, 0, st>>>(hl_o, T, NE, out);
    return;
  }
  static const bool rtile = env_int("INK_GATE_TILE", 0) != 0;  // opt-in; prefill-sized steps: the tiled kernel (same bits)
  if (rtile && T > 64) k_router_t<<<dim3(cdiv(T, GT_R), NE / GT_O), 256, 0, st>>>(X, W, out, T);
  else k_router<<<dim3(cdiv(T, 4), 8), 256, 0, st>>>(X, W, out, T);
}
void topk(const float* lg, const float* bias, int* idx, float* wt, int T, cudaStream_t st) {
  k_topk<<<T, NE, 0, st>>>(lg, bias, idx, wt);
}
void moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv, int* tiles, int* ntiles, cudaStream_t st) {
  static int* hist = nullptr;
  static int hist_n = 0;
  if (R > 2048) {  // prefill-sized: per-chunk histograms, bases, scatter (the same permutation)
    const int nch = cdiv(R, 1024);
    if (nch > hist_n) { hist_n = std::max(nch, 64); hist = dalloc<int>((size_t)hist_n * NE); }
    k_sort_hist<<<nch, NE, 0, st>>>(idx, R, hist);
    k_sort_base<<<1, NE, 0, st>>>(hist, nch, TM, offs, tiles, ntiles);
    k_sort_scatter<<<nch, NE, 0, st>>>(idx, R, hist, perm, inv);
    return;
  }
  k_moe_sort<<<1, NE, 0, st>>>(idx, R, TM, offs, perm, inv, tiles, ntiles);
}
template <bool FP4, int NB>
static void mg_launch(const MoeGemm& a, int maxtiles, cudaStream_t st) {
  k_moe_gemm<FP4, NB><<<dim3(a.N / MG_TN, gy(maxtiles)), 128, mg_smem<FP4, NB>(a.K), st>>>(a);
}
void moe_gemm(const MoeGemm& a, int NB, int maxtiles, cudaStream_t st) {
  if (a.N % MG_TN || a.K % MG_TK) DIE("moe_gemm N=%d K=%d", a.N, a.K);
  if (a.fp4) {
    switch (NB) {
      case 1: mg_launch<true, 1>(a, maxtiles, st); break;
      case 2: mg_launch<true, 2>(a, maxtiles, st); break;
      case 4: mg_launch<true, 4>(a, maxtiles, st); break;
      default: mg_launch<true, 8>(a, maxtiles, st); break;
    }
  } else {
    switch (NB) {
      case 1: mg_launch<false, 1>(a, maxtiles, st); break;
      case 2: mg_launch<false, 2>(a, maxtiles, st); break;
      case 4: mg_launch<false, 4>(a, maxtiles, st); break;
      default: mg_launch<false, 8>(a, maxtiles, st); break;
    }
  }
}
template <bool FP4, int PM>
static void gv_launch(const MoeGemm& a, int maxtiles, cudaStream_t st) {
  const size_t sm = (size_t)PM * a.K * 4;
  static bool attr = false;
  if (!attr) { launch_check("ink attr"); CK(cudaFuncSetAttribute(k_moe_gemv<FP4, PM>, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 2304 * 4)); attr = true; }
  k_moe_gemv<FP4, PM><<<dim3(a.N / GV_ROWS, gy(maxtiles)), 256, sm, st>>>(a);
}
void moe_gemv(const MoeGemm& a, int PM, int maxtiles, cudaStream_t st) {
  if (a.N % GV_ROWS || a.K % 32) DIE("moe_gemv N=%d K=%d", a.N, a.K);
  if (a.fp4) {
    switch (PM) {
      case 1: gv_launch<true, 1>(a, maxtiles, st); break;
      case 2: gv_launch<true, 2>(a, maxtiles, st); break;
      case 4: gv_launch<true, 4>(a, maxtiles, st); break;
      default: gv_launch<true, 8>(a, maxtiles, st); break;
    }
  } else {
    switch (PM) {
      case 1: gv_launch<false, 1>(a, maxtiles, st); break;
      case 2: gv_launch<false, 2>(a, maxtiles, st); break;
      case 4: gv_launch<false, 4>(a, maxtiles, st); break;
      default: gv_launch<false, 8>(a, maxtiles, st); break;
    }
  }
}
template <bool FP4, bool SWI>
static void m2_launch(const MoeGemm& a, int maxtiles, cudaStream_t st) {
  static bool attr = false;
  if (!attr) { launch_check("ink attr"); CK(cudaFuncSetAttribute(k_moe_gemm2<FP4, SWI>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)m2_smem<FP4>(2304))); attr = true; }
  k_moe_gemm2<FP4, SWI><<<dim3(a.N / M2_TN, gy(maxtiles)), 256, m2_smem<FP4>(a.K), st>>>(a);
}
void moe_gemm2(const MoeGemm& a, bool swi, int maxtiles, cudaStream_t st) {
  if (a.N % M2_TN || a.K % MG_TK) DIE("moe_gemm2 N=%d K=%d", a.N, a.K);
  if (a.fp4) { if (swi) m2_launch<true, true>(a, maxtiles, st); else m2_launch<true, false>(a, maxtiles, st); }
  else { if (swi) m2_launch<false, true>(a, maxtiles, st); else m2_launch<false, false>(a, maxtiles, st); }
}
template <int PM>
static void w8_launch(const bf16* X, int ldx, const uint8_t* W, const float* S, void* Y, bool f32out, int ldy, int M,
                      int N, int K, cudaStream_t st) {
  static bool attr = false;
  if (!attr) { launch_check("ink attr"); CK(cudaFuncSetAttribute(k_w8_gemv<PM>, cudaFuncAttributeMaxDynamicSharedMemorySize, PM * 3072 * 4)); attr = true; }
  k_w8_gemv<PM><<<cdiv(N, GV_ROWS), 256, (size_t)PM * K * 4, st>>>(X, ldx, W, S, Y, f32out ? 1 : 0, ldy, M, N, K);
}
void w8_gemv(const bf16* X, int ldx, const uint8_t* W, const float* S, void* Y, bool f32out, int ldy, int M, int N, int K,
             cudaStream_t st) {
  if (M > W8_MAX || K > 3072 || K % 16) DIE("ink w8_gemv: M=%d K=%d", M, K);
  if (M <= 1) w8_launch<1>(X, ldx, W, S, Y, f32out, ldy, M, N, K, st);
  else if (M <= 2) w8_launch<2>(X, ldx, W, S, Y, f32out, ldy, M, N, K, st);
  else if (M <= 4) w8_launch<4>(X, ldx, W, S, Y, f32out, ldy, M, N, K, st);
  else w8_launch<8>(X, ldx, W, S, Y, f32out, ldy, M, N, K, st);
}
void w8_quant(const bf16* W, int N, int K, uint8_t* Q, float* S, cudaStream_t st) {
  k_w8_quant<<<N, 256, 0, st>>>(W, K, Q, S);
}
void swiglu(const bf16* GU, bf16* Hh, int R, cudaStream_t st) {
  k_swiglu<<<dim3(R, cdiv(INTER, 256)), 256, 0, st>>>(GU, Hh);
}
void swiglu_amax(const bf16* GU, bf16* Hh, int R, unsigned* amax, cudaStream_t st) {
  CK(cudaMemsetAsync(amax, 0, 4, st));
  k_swiglu_amax<<<dim3(R, cdiv(INTER, 256)), 256, 0, st>>>(GU, Hh, amax);
}
void swiglu_q(const bf16* GU, const int* idx, const int* perm, const int* offs, const long long* sfoff, const float* gin,
              int R, uint8_t* aq, uint8_t* sfa, cudaStream_t st) {
  k_swiglu_q<<<R, INTER / 16, 0, st>>>(GU, idx, perm, offs, sfoff, gin, aq, sfa);
}
void fast_setup(const unsigned* amax_or_null, unsigned* amax, float fixed, const int* offs, const float* gs, int K,
                long long* sfoff, int* cnt, float* alpha, float* gin, cudaStream_t st) {
  if (!amax_or_null) k_set_amax<<<1, 1, 0, st>>>(amax, fixed);
  k_fast_setup<<<1, NE, 0, st>>>(offs, gs, amax, cdiv(K / 16, 4), sfoff, cnt, alpha, gin);
}
void combine(const bf16* Y, const float* wt, const int* inv, float* O, int T, cudaStream_t st) {
  k_combine<<<dim3(cdiv(D, 256), gy(T)), 256, 0, st>>>(Y, wt, inv, O);
}
void skinny(const bf16* x, const bf16* W, void* y, bool f32out, int ldy, int M, int N, int K, cudaStream_t st) {
  if (M > 64 || K % SK_TK) DIE("ink skinny: M=%d K=%d", M, K);
  int nt = cdiv(N, SK_TN), kt = K / SK_TK;
  int ks = std::max(1, std::min(kt, cdiv(3 * g_nsm, nt)));
  int kper = cdiv(kt, ks) * SK_TK;
  ks = cdiv(K, kper);
  float* part = nullptr;
  if (ks > 1) {
    size_t need = (size_t)ks * M * N;
    if (need > g_skpart_n) DIE("ink skinny: partial buffer (%zu floats)", need);
    part = g_skpart;
  }
  dim3 grid(nt, ks);
  const int nb = cdiv(M, 8), f = f32out ? 1 : 0;
  switch (nb) {
    case 1: k_skinny<1><<<grid, SK_NWS * 32, 0, st>>>(x, W, y, f, ldy, part, M, N, K, kper, SkSegs()); break;
    case 2: k_skinny<2><<<grid, SK_NWS * 32, 0, st>>>(x, W, y, f, ldy, part, M, N, K, kper, SkSegs()); break;
    case 3: case 4: k_skinny<4><<<grid, SK_NWS * 32, 0, st>>>(x, W, y, f, ldy, part, M, N, K, kper, SkSegs()); break;
    default: k_skinny<8><<<grid, SK_NWS * 32, 0, st>>>(x, W, y, f, ldy, part, M, N, K, kper, SkSegs()); break;
  }
  if (ks > 1) k_skinny_reduce<<<cdiv(M * N, 256), 256, 0, st>>>(part, ks, M, N, y, f, ldy, SkSegs());
}
// W8 weights (e4m3 + a scale per output row) on the tensor-core path, for steps of 9..128 rows
void skinny8(const bf16* x, const uint8_t* W, const float* S, void* y, bool f32out, int ldy, int M, int N, int K,
             cudaStream_t st) {
  if (M > 128 || K % SK_TK) DIE("ink skinny8: M=%d K=%d", M, K);
  int nt = cdiv(N, SK_TN), kt = K / SK_TK;
  int ks = std::max(1, std::min(kt, cdiv(3 * g_nsm, nt)));
  int kper = cdiv(kt, ks) * SK_TK;
  ks = cdiv(K, kper);
  float* part = ks > 1 ? g_skpart : nullptr;
  if (ks > 1 && (size_t)ks * M * N > g_skpart_n) DIE("ink skinny8: partial buffer");
  dim3 grid(nt, ks);
  const int nb = cdiv(M, 8), f = f32out ? 1 : 0;
  const bf16* Wb = (const bf16*)W;
  switch (nb) {
    case 1: k_skinny<1, true><<<grid, SK_NWS * 32, 0, st>>>(x, Wb, y, f, ldy, part, M, N, K, kper, SkSegs(), S); break;
    case 2: k_skinny<2, true><<<grid, SK_NWS * 32, 0, st>>>(x, Wb, y, f, ldy, part, M, N, K, kper, SkSegs(), S); break;
    case 3: case 4: k_skinny<4, true><<<grid, SK_NWS * 32, 0, st>>>(x, Wb, y, f, ldy, part, M, N, K, kper, SkSegs(), S); break;
    case 5: case 6: case 7: case 8:
      k_skinny<8, true><<<grid, SK_NWS * 32, 0, st>>>(x, Wb, y, f, ldy, part, M, N, K, kper, SkSegs(), S); break;
    default: k_skinny<16, true><<<grid, SK_NWS * 32, 0, st>>>(x, Wb, y, f, ldy, part, M, N, K, kper, SkSegs(), S); break;
  }
  if (ks > 1) k_skinny_reduce<<<cdiv(M * N, 256), 256, 0, st>>>(part, ks, M, N, y, f, ldy, SkSegs());
}
// n GEMVs (bf16 out, ldy = N) sharing M and K in one launch; each keeps the K split it would have alone (same bits)
void skinny_n(const bf16* const* x, const bf16* const* W, bf16* const* y, const int* N, int n, int M, int K,
              cudaStream_t st) {
  if (M > 64 || K % SK_TK || n > 3) DIE("ink skinny_n: M=%d K=%d n=%d", M, K, n);
  SkSegs sg;
  sg.nseg = n;
  const int kt = K / SK_TK;
  int nt = 0, ksmax = 1, ntot = 0;
  size_t poff = 0;
  for (int i = 0; i < n; i++) {
    const int nti = cdiv(N[i], SK_TN);
    int ks = std::max(1, std::min(kt, cdiv(3 * g_nsm, nti)));
    const int kper = cdiv(kt, ks) * SK_TK;
    ks = cdiv(K, kper);
    sg.x[i] = x[i]; sg.W[i] = W[i]; sg.y[i] = y[i]; sg.N[i] = N[i]; sg.nt0[i] = nt; sg.kper[i] = kper; sg.ks[i] = ks;
    sg.poff[i] = (long)poff;
    if (ks > 1) poff += (size_t)ks * M * N[i];
    nt += nti; ntot += N[i];
    ksmax = std::max(ksmax, ks);
  }
  if (poff > g_skpart_n) DIE("ink skinny_n: partial buffer");
  dim3 grid(nt, ksmax);
  const int nb = cdiv(M, 8);
  switch (nb) {
    case 1: k_skinny<1><<<grid, SK_NWS * 32, 0, st>>>(nullptr, nullptr, nullptr, 0, 0, g_skpart, M, 0, K, 0, sg); break;
    case 2: k_skinny<2><<<grid, SK_NWS * 32, 0, st>>>(nullptr, nullptr, nullptr, 0, 0, g_skpart, M, 0, K, 0, sg); break;
    case 3: case 4: k_skinny<4><<<grid, SK_NWS * 32, 0, st>>>(nullptr, nullptr, nullptr, 0, 0, g_skpart, M, 0, K, 0, sg); break;
    default: k_skinny<8><<<grid, SK_NWS * 32, 0, st>>>(nullptr, nullptr, nullptr, 0, 0, g_skpart, M, 0, K, 0, sg); break;
  }
  if (poff) k_skinny_reduce<<<cdiv(M * ntot, 256), 256, 0, st>>>(g_skpart, 0, M, 0, nullptr, 0, 0, sg);
}
void sf_reorder(const uint8_t* src, int N, int K, uint8_t* out, cudaStream_t st) {
  k_sf_reorder<<<cdiv(N * (K / 16), 256), 256, 0, st>>>(src, N, K / 16, cdiv(K / 16, 4), out);
}
void fast_prep(const bf16* X, size_t n, unsigned* amax, const int* offs, const float* gs, int K, long long* sfoff,
               int* cnt, float* alpha, float* gin, cudaStream_t st) {
  CK(cudaMemsetAsync(amax, 0, 4, st));
  if ((uintptr_t)X % 16) DIE("fast_prep: activations not 16-byte aligned");
  k_amax<<<std::max(1, std::min(8 * g_nsm, (int)((n / 8 + 1023) / 1024))), 256, 0, st>>>(X, n, amax);
  k_fast_setup<<<1, NE, 0, st>>>(offs, gs, amax, cdiv(K / 16, 4), sfoff, cnt, alpha, gin);
}
void fast_quant(const bf16* X, int ldx, const int* rowmap, int rowdiv, const int* idx, const int* perm, const int* offs,
                const long long* sfoff, const float* gin, int R, int K, uint8_t* aq, uint8_t* sfa, cudaStream_t st) {
  k_fast_quant<<<R, K / 16, 0, st>>>(X, ldx, rowmap, rowdiv, idx, perm, offs, sfoff, gin, K, aq, sfa);
}
void softcap(float* lg, int ld, int n, int rows, float cap, cudaStream_t st) {
  if (rows) k_softcap<<<dim3(cdiv(n, 256), gy(rows)), 256, 0, st>>>(lg, ld, n, cap);
}
void argmax(const float* lg, int ld, int n, int rows, int* out, cudaStream_t st) {
  if (rows) k_argmax<<<rows, 1024, 0, st>>>(lg, ld, n, out);
}
void gather_rows(const bf16* x, const int* rows, int n, int D_, bf16* out, cudaStream_t st) {
  if (n) k_gather<<<dim3(cdiv(D_, 256), gy(n)), 256, 0, st>>>(x, rows, D_, out);
}
void copyf(const float* x, float* y, size_t n, cudaStream_t st) {
  if (n) k_copyf<<<cdiv((int)n, 256), 256, 0, st>>>(x, y, n);
}
}  // namespace inkk
