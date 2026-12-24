// Non-GEMM kernels. v1: correctness first; the attention here is CUDA-core (fast mma path comes later).
#include "kernels.h"
#include "quant.cuh"
#include <cuda_fp16.h>

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }  // round via bf16
__device__ __forceinline__ float silu(float x) { return x / (1.f + __expf(-x)); }

template <int NT>
__device__ __forceinline__ float block_sum(float v, float* red) {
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
template <int NT>
__device__ __forceinline__ float block_max(float v, float* red) {
  for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
  if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = v;
  __syncthreads();
  if (threadIdx.x < 32) {
    v = threadIdx.x < NT / 32 ? red[threadIdx.x] : 0.f;
    for (int o = 16; o; o >>= 1) v = fmaxf(v, __shfl_xor_sync(~0u, v, o));
    if (threadIdx.x == 0) red[0] = v;
  }
  __syncthreads();
  float r = red[0];
  __syncthreads();
  return r;
}

// ------------------------------------------------------------------------------------------------ embed
__global__ void embed_kernel(const int* tok, const bf16* E, bf16* x) {
  int r = blockIdx.x;
  int t = tok[r];
  if (t < 0 || t >= VOCAB) t = 0;  // image rows (ids >= vocab): overwritten from the request's embeddings
  const int4* src = (const int4*)(E + (size_t)t * HID);
  int4* dst = (int4*)(x + (size_t)r * HID);
  for (int i = threadIdx.x; i < HID / 8; i += blockDim.x) dst[i] = src[i];
}
void k_embed(const int* tok, const bf16* E, bf16* x, int M, cudaStream_t st) {
  embed_kernel<<<M, 256, 0, st>>>(tok, E, x);
}

// ------------------------------------------------------------------------------------------------ rmsnorm + quant
// 5120 = 256 threads x 20 values. Output y = bf16(norm(x) * (1+w)).
constexpr int RN_T = 256, RN_V = HID / RN_T;
__device__ __forceinline__ void rmsnorm_row(const bf16* x, const bf16* w, float* y, float* red) {
  float ss = 0;
#pragma unroll
  for (int i = 0; i < RN_V; i++) {
    float v = bf(x[threadIdx.x + i * RN_T]);
    y[i] = v;
    ss += v * v;
  }
  ss = block_sum<RN_T>(ss, red);
  float inv = rsqrtf(ss / HID + 1e-6f);
#pragma unroll
  for (int i = 0; i < RN_V; i++) y[i] = rbf(y[i] * inv * (1.f + bf(w[threadIdx.x + i * RN_T])));
}
__global__ void __launch_bounds__(RN_T) rmsnorm_fp8_kernel(const bf16* x, const bf16* w, bf16* h, fp8* q, float* s) {
  __shared__ float red[32];
  int r = blockIdx.x;
  float y[RN_V];
  rmsnorm_row(x + (size_t)r * HID, w, y, red);
  float amax = 0;
#pragma unroll
  for (int i = 0; i < RN_V; i++) amax = fmaxf(amax, fabsf(y[i]));
  amax = block_max<RN_T>(amax, red);
  float sc = fmaxf(amax, 1e-12f) / 448.f;
  if (threadIdx.x == 0) s[r] = sc;
#pragma unroll
  for (int i = 0; i < RN_V; i++) {
    size_t o = (size_t)r * HID + threadIdx.x + i * RN_T;
    q[o] = fp8(y[i] / sc);
    if (h) h[o] = __float2bfloat16(y[i]);
  }
}
void k_rmsnorm_fp8(const bf16* x, const bf16* w, int M, bf16* h, fp8* q, float* s, cudaStream_t st) {
  rmsnorm_fp8_kernel<<<M, RN_T, 0, st>>>(x, w, h, q, s);
}
// fp4: 320 blocks of 16 per row; 256 threads -> thread t handles 20 values = 1.25 blocks: use 320 threads of 16 instead.
__global__ void __launch_bounds__(320) rmsnorm_fp4_kernel(const bf16* x, const bf16* w, float gin, uint8_t* q, uint8_t* sf) {
  __shared__ float red[32];
  int r = blockIdx.x, t = threadIdx.x;
  const bf16* xr = x + (size_t)r * HID;
  float v[16], ss = 0;
#pragma unroll
  for (int i = 0; i < 16; i++) {
    v[i] = bf(xr[t * 16 + i]);
    ss += v[i] * v[i];
  }
  for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
  if ((t & 31) == 0) red[t >> 5] = ss;
  __syncthreads();
  if (t < 32) {
    ss = t < 10 ? red[t] : 0;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
    if (t == 0) red[0] = ss;
  }
  __syncthreads();
  float inv = rsqrtf(red[0] / HID + 1e-6f);
#pragma unroll
  for (int i = 0; i < 16; i++) v[i] = rbf(v[i] * inv * (1.f + bf(w[t * 16 + i])));
  quant_fp4_block(v, gin, q + (size_t)r * HID / 2 + t * 8, sf + sf_off(r, t, HID / 64));
}
void k_rmsnorm_fp4(const bf16* x, const bf16* w, int M, float gin, uint8_t* q, uint8_t* sf, cudaStream_t st) {
  rmsnorm_fp4_kernel<<<M, 320, 0, st>>>(x, w, gin, q, sf);
}

// generic per-row fp8 quant (K multiple of 8)
__global__ void __launch_bounds__(256) quant_fp8_kernel(const bf16* x, int K, fp8* q, float* s) {
  __shared__ float red[32];
  int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * K;
  float amax = 0;
  for (int i = threadIdx.x; i < K; i += 256) amax = fmaxf(amax, fabsf(bf(xr[i])));
  amax = block_max<256>(amax, red);
  float sc = fmaxf(amax, 1e-12f) / 448.f, inv = 1.f / sc;
  if (threadIdx.x == 0) s[r] = sc;
  for (int i = threadIdx.x; i < K; i += 256) q[(size_t)r * K + i] = fp8(bf(xr[i]) * inv);
}
void k_quant_fp8(const bf16* x, int M, int K, fp8* q, float* s, cudaStream_t st) {
  quant_fp8_kernel<<<M, 256, 0, st>>>(x, K, q, s);
}

// ------------------------------------------------------------------------------------------------ small bf16 GEMV
// out[m, n] = x[m,:] . W[n,:]; one warp per (m, n)
__global__ void gemv_bf16_kernel(const bf16* x, const bf16* W, int M, int N, int K, bf16* out) {
  int warp = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (warp >= M * N) return;
  int m = warp / N, n = warp % N;
  const int4* xr = (const int4*)(x + (size_t)m * K);
  const int4* wr = (const int4*)(W + (size_t)n * K);
  float acc = 0;
  for (int i = lane; i < K / 8; i += 32) {
    int4 a = xr[i], b = wr[i];
    const bf16* pa = (const bf16*)&a;
    const bf16* pb = (const bf16*)&b;
#pragma unroll
    for (int j = 0; j < 8; j++) acc += bf(pa[j]) * bf(pb[j]);
  }
  for (int o = 16; o; o >>= 1) acc += __shfl_xor_sync(~0u, acc, o);
  if (lane == 0) out[(size_t)m * N + n] = __float2bfloat16(acc);
}
void k_gemv_bf16(const bf16* x, const bf16* W, int M, int N, int K, bf16* out, cudaStream_t st) {
  gemv_bf16_kernel<<<cdiv(M * N * 32, 256), 256, 0, st>>>(x, W, M, N, K, out);
}

// ------------------------------------------------------------------------------------------------ GDN conv
// conv_state[slot][3][C] holds the last 3 committed inputs; pconv[slot][MAXP][C] the raw inputs of the last verify
// (its first npend rows are now accepted). Three parallel passes: fold the pending rows into a per-sequence history
// (committing it when this step is a verify), the outputs per (row, channel), then the new state (non-verify steps).
__global__ void conv_hist_kernel(StepDev sd, bf16* cs, const bf16* pconv, bf16* hist) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
  if (c >= GDN_CONV) return;
  int slot = sd.seq_slot[s], spec = sd.seq_spec[s], npend = sd.seq_npend[s];
  bf16* st = cs + (size_t)slot * 3 * GDN_CONV;
  const bf16* pc = pconv + (size_t)slot * MAXP * GDN_CONV;
  bf16 h0 = st[c], h1 = st[GDN_CONV + c], h2 = st[2 * GDN_CONV + c];
  for (int i = 0; i < npend; i++) {
    h0 = h1;
    h1 = h2;
    h2 = pc[(size_t)i * GDN_CONV + c];
  }
  if (spec && npend) st[c] = h0, st[GDN_CONV + c] = h1, st[2 * GDN_CONV + c] = h2;
  bf16* hs = hist + (size_t)s * 3 * GDN_CONV;
  hs[c] = h0, hs[GDN_CONV + c] = h1, hs[2 * GDN_CONV + c] = h2;
}
__global__ void conv_rows_kernel(StepDev sd, const bf16* in, int ld, const bf16* w, const bf16* hist, bf16* pconv,
                                 bf16* out) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
  if (c >= GDN_CONV) return;
  int s = sd.row_seq[r], r0 = sd.seq_row0[s], t = r - r0;
  const bf16* hs = hist + (size_t)s * 3 * GDN_CONV;
  float x[4];
#pragma unroll
  for (int j = 0; j < 4; j++) {
    int tt = t - 3 + j;  // row offset within the sequence; < 0 comes from the history
    x[j] = tt >= 0 ? bf(in[(size_t)(r0 + tt) * ld + c]) : bf(hs[(size_t)(3 + tt) * GDN_CONV + c]);
  }
  float acc = bf(w[c * 4]) * x[0] + bf(w[c * 4 + 1]) * x[1] + bf(w[c * 4 + 2]) * x[2] + bf(w[c * 4 + 3]) * x[3];
  out[(size_t)r * GDN_CONV + c] = __float2bfloat16(silu(rbf(acc)));
  if (sd.seq_spec[s]) pconv[((size_t)sd.seq_slot[s] * MAXP + t) * GDN_CONV + c] = in[(size_t)r * ld + c];
}
__global__ void conv_state_kernel(StepDev sd, const bf16* in, int ld, const bf16* hist, bf16* cs) {
  int c = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y;
  if (c >= GDN_CONV || sd.seq_spec[s]) return;
  int r0 = sd.seq_row0[s], T = sd.seq_row0[s + 1] - r0;
  bf16* st = cs + (size_t)sd.seq_slot[s] * 3 * GDN_CONV;
  const bf16* hs = hist + (size_t)s * 3 * GDN_CONV;
  for (int j = 0; j < 3; j++) {
    int tt = T - 3 + j;
    st[(size_t)j * GDN_CONV + c] = tt >= 0 ? in[(size_t)(r0 + tt) * ld + c] : hs[(size_t)(3 + tt) * GDN_CONV + c];
  }
}
void k_gdn_conv(const StepDev& sd, const bf16* qkvz, int ld, const bf16* convw, bf16* conv_state, bf16* pconv,
                bf16* hist, bf16* out, cudaStream_t st) {
  int nb = cdiv(GDN_CONV, 256);
  conv_hist_kernel<<<dim3(nb, sd.nseq), 256, 0, st>>>(sd, conv_state, pconv, hist);
  conv_rows_kernel<<<dim3(nb, sd.M), 256, 0, st>>>(sd, qkvz, ld, convw, hist, pconv, out);
  conv_state_kernel<<<dim3(nb, sd.nseq), 256, 0, st>>>(sd, qkvz, ld, hist, conv_state);
}

// ------------------------------------------------------------------------------------------------ GDN recurrence
// grid (nseq, 48 v-heads), 128 threads; thread v owns state column S[:, v] (128 fp32 registers).
// State layout per (slot, head): [k=128][v=128] fp32.
template <typename ST>
__device__ __forceinline__ float st_ld(const ST* p) { return (float)*p; }
template <>
__device__ __forceinline__ float st_ld<bf16>(const bf16* p) { return __bfloat162float(*p); }
template <>
__device__ __forceinline__ float st_ld<__half>(const __half* p) { return __half2float(*p); }
template <typename ST>
__device__ __forceinline__ ST st_cv(float v) { return (ST)v; }
template <>
__device__ __forceinline__ bf16 st_cv<bf16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ __half st_cv<__half>(float v) { return __float2half(v); }

template <typename ST>
__global__ void __launch_bounds__(128) gdn_recur_kernel(StepDev sd, const bf16* conv, const bf16* ab, const bf16* z,
                                                        int ldz, const float* negA, const float* dtb, const bf16* nw,
                                                        ST* state, float* pend, bf16* out) {
  int s = blockIdx.x, h = blockIdx.y, v = threadIdx.x, kh = h / (GDN_VH / GDN_KH);
  int slot = sd.seq_slot[s], r0 = sd.seq_row0[s], r1 = sd.seq_row0[s + 1];
  int spec = sd.seq_spec[s], npend = sd.seq_npend[s];
  if (sd.seq_chunked[s]) return;
  ST* S = state + ((size_t)slot * GDN_VH + h) * GDN_DK * GDN_DV;
  float* P = pend + (size_t)slot * MAXP * GDN_VH * PEND_W + (size_t)h * PEND_W;  // row i at + i*GDN_VH*PEND_W
  __shared__ float qs[GDN_DK], ks[GDN_DK], red[32], sc[2];
  float st[GDN_DK];
#pragma unroll
  for (int k = 0; k < GDN_DK; k++) st[k] = st_ld(S + k * GDN_DV + v);
  // fold the accepted rows of the previous verify
  for (int i = 0; i < npend; i++) {
    const float* pr = P + (size_t)i * GDN_VH * PEND_W;
    ks[v] = pr[v];
    if (v < 2) sc[v] = pr[2 * 128 + v];
    float vv = pr[128 + v];
    __syncthreads();
    float decay = sc[0], beta = sc[1], mem = 0;
#pragma unroll
    for (int k = 0; k < GDN_DK; k++) {
      st[k] *= decay;
      mem += st[k] * ks[k];
    }
    float delta = (vv - mem) * beta;
#pragma unroll
    for (int k = 0; k < GDN_DK; k++) st[k] += ks[k] * delta;
    __syncthreads();
  }
  if (spec && npend) {
#pragma unroll
    for (int k = 0; k < GDN_DK; k++) S[k * GDN_DV + v] = st_cv<ST>(st[k]);
  }
  float nA = negA[h], db = dtb[h], wv = bf(nw[v]);
  for (int r = r0; r < r1; r++) {
    const bf16* row = conv + (size_t)r * GDN_CONV;
    float qv = bf(row[kh * GDN_DK + v]);
    float kv = bf(row[GDN_KH * GDN_DK + kh * GDN_DK + v]);
    float vv = bf(row[2 * GDN_KH * GDN_DK + h * GDN_DV + v]);
    float qn = block_sum<128>(qv * qv, red), kn = block_sum<128>(kv * kv, red);
    qs[v] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float)GDN_DK);
    ks[v] = kv * rsqrtf(kn + 1e-6f);
    float a = bf(ab[(size_t)r * AB_LD + GDN_VH + h]);  // ab = [b(48) | a(48)]
    float b = bf(ab[(size_t)r * AB_LD + h]);
    float x = a + db;
    float sp = x > 20.f ? x : log1pf(__expf(x));
    float decay = __expf(nA * sp);
    float beta = 1.f / (1.f + __expf(-b));
    if (spec) {  // keep this row for the fold of the next step
      float* pr = P + (size_t)(r - r0) * GDN_VH * PEND_W;
      pr[v] = ks[v];
      pr[128 + v] = vv;
      if (v == 0) pr[256] = decay, pr[257] = beta;
    }
    __syncthreads();
    float mem = 0;
#pragma unroll
    for (int k = 0; k < GDN_DK; k++) {
      st[k] *= decay;
      mem += st[k] * ks[k];
    }
    float delta = (vv - mem) * beta;
    float o = 0;
#pragma unroll
    for (int k = 0; k < GDN_DK; k++) {
      st[k] += ks[k] * delta;
      o += st[k] * qs[k];
    }
    // gated rmsnorm over the head (128 values): y = bf16(w * bf16(o*rsqrt(mean(o^2)+eps))) * silu(z)
    o = rbf(o);
    float ss = block_sum<128>(o * o, red);
    float y = rbf(o * rsqrtf(ss / GDN_DV + 1e-6f));
    y = rbf(wv * y);
    float zz = bf(z[(size_t)r * ldz + h * GDN_DV + v]);
    out[(size_t)r * GDN_Z + h * GDN_DV + v] = __float2bfloat16(y * gdn_gate(zz));
    __syncthreads();
  }
  if (!spec) {
#pragma unroll
    for (int k = 0; k < GDN_DK; k++) S[k * GDN_DV + v] = st_cv<ST>(st[k]);
  }
}
// GDN_RECUR2=1 (opt-in, 2026-12-05): two threads per state column (each holds 64 of the 128 k values) so twice as many
// blocks fit per SM to hide the state's memory latency. Same math; the k sums are two 64-term halves added (fp32
// order differs from the 128-term chain: not bit-identical, KL-gated per model).
template <typename ST>
__global__ void __launch_bounds__(256) gdn_recur2_kernel(StepDev sd, const bf16* conv, const bf16* ab, const bf16* z,
                                                         int ldz, const float* negA, const float* dtb, const bf16* nw,
                                                         ST* state, float* pend, bf16* out) {
  constexpr int HK = GDN_DK / 2;
  const int s = blockIdx.x, h = blockIdx.y, t = threadIdx.x, v = t >> 1, hf = t & 1, k0 = hf * HK;
  const int kh = h / (GDN_VH / GDN_KH);
  int slot = sd.seq_slot[s], r0 = sd.seq_row0[s], r1 = sd.seq_row0[s + 1];
  int spec = sd.seq_spec[s], npend = sd.seq_npend[s];
  if (sd.seq_chunked[s]) return;
  ST* S = state + ((size_t)slot * GDN_VH + h) * GDN_DK * GDN_DV;
  float* P = pend + (size_t)slot * MAXP * GDN_VH * PEND_W + (size_t)h * PEND_W;
  __shared__ float qs[GDN_DK], ks[GDN_DK], red[32], sc[2];
  float st[HK];
#pragma unroll
  for (int j = 0; j < HK; j++) st[j] = st_ld(S + (k0 + j) * GDN_DV + v);
  for (int i = 0; i < npend; i++) {
    const float* pr = P + (size_t)i * GDN_VH * PEND_W;
    if (t < GDN_DK) ks[t] = pr[t];
    if (t < 2) sc[t] = pr[2 * 128 + t];
    float vv = pr[128 + v];
    __syncthreads();
    float decay = sc[0], beta = sc[1], mem = 0;
#pragma unroll
    for (int j = 0; j < HK; j++) {
      st[j] *= decay;
      mem += st[j] * ks[k0 + j];
    }
    mem += __shfl_xor_sync(~0u, mem, 1);
    float delta = (vv - mem) * beta;
#pragma unroll
    for (int j = 0; j < HK; j++) st[j] += ks[k0 + j] * delta;
    __syncthreads();
  }
  if (spec && npend) {
#pragma unroll
    for (int j = 0; j < HK; j++) S[(k0 + j) * GDN_DV + v] = st_cv<ST>(st[j]);
  }
  float nA = negA[h], db = dtb[h], wv = bf(nw[v]);
  for (int r = r0; r < r1; r++) {
    const bf16* row = conv + (size_t)r * GDN_CONV;
    float qv = t < GDN_DK ? bf(row[kh * GDN_DK + t]) : 0.f;
    float kv = t < GDN_DK ? bf(row[GDN_KH * GDN_DK + kh * GDN_DK + t]) : 0.f;
    float vv = bf(row[2 * GDN_KH * GDN_DK + h * GDN_DV + v]);
    float qn = block_sum<256>(qv * qv, red), kn = block_sum<256>(kv * kv, red);
    if (t < GDN_DK) {
      qs[t] = qv * rsqrtf(qn + 1e-6f) * rsqrtf((float)GDN_DK);
      ks[t] = kv * rsqrtf(kn + 1e-6f);
    }
    float a = bf(ab[(size_t)r * AB_LD + GDN_VH + h]);
    float b = bf(ab[(size_t)r * AB_LD + h]);
    float x = a + db;
    float sp = x > 20.f ? x : log1pf(__expf(x));
    float decay = __expf(nA * sp);
    float beta = 1.f / (1.f + __expf(-b));
    __syncthreads();
    if (spec) {
      float* pr = P + (size_t)(r - r0) * GDN_VH * PEND_W;
      if (t < GDN_DK) pr[t] = ks[t];
      if (!hf) pr[128 + v] = vv;
      if (t == 0) pr[256] = decay, pr[257] = beta;
    }
    float mem = 0;
#pragma unroll
    for (int j = 0; j < HK; j++) {
      st[j] *= decay;
      mem += st[j] * ks[k0 + j];
    }
    mem += __shfl_xor_sync(~0u, mem, 1);
    float delta = (vv - mem) * beta;
    float o = 0;
#pragma unroll
    for (int j = 0; j < HK; j++) {
      st[j] += ks[k0 + j] * delta;
      o += st[j] * qs[k0 + j];
    }
    o += __shfl_xor_sync(~0u, o, 1);
    o = rbf(o);
    float ss = block_sum<256>(hf ? 0.f : o * o, red);
    float y = rbf(o * rsqrtf(ss / GDN_DV + 1e-6f));
    y = rbf(wv * y);
    if (!hf) {
      float zz = bf(z[(size_t)r * ldz + h * GDN_DV + v]);
      out[(size_t)r * GDN_Z + h * GDN_DV + v] = __float2bfloat16(y * gdn_gate(zz));
    }
    __syncthreads();
  }
  if (!spec) {
#pragma unroll
    for (int j = 0; j < HK; j++) S[(k0 + j) * GDN_DV + v] = st_cv<ST>(st[j]);
  }
}
void k_gdn_recur(const StepDev& sd, const bf16* conv_out, const bf16* ab, const bf16* z, int ldz, const float* negA,
                 const float* dt_bias, const bf16* normw, void* state, int state_dtype, float* pend, bf16* out,
                 cudaStream_t st) {
  dim3 g(sd.nseq, GDN_VH);
  static const int r2 = [] { const char* e = getenv("GDN_RECUR2"); return e ? atoi(e) : 0; }();
  if (r2 && state_dtype == 1)
    return gdn_recur2_kernel<bf16><<<g, 256, 0, st>>>(sd, conv_out, ab, z, ldz, negA, dt_bias, normw, (bf16*)state, pend, out);
  if (r2 && state_dtype == 0)
    return gdn_recur2_kernel<float><<<g, 256, 0, st>>>(sd, conv_out, ab, z, ldz, negA, dt_bias, normw, (float*)state, pend, out);
  if (state_dtype == 0)
    gdn_recur_kernel<float><<<g, 128, 0, st>>>(sd, conv_out, ab, z, ldz, negA, dt_bias, normw, (float*)state, pend, out);
  else if (state_dtype == 1)
    gdn_recur_kernel<bf16><<<g, 128, 0, st>>>(sd, conv_out, ab, z, ldz, negA, dt_bias, normw, (bf16*)state, pend, out);
  else
    gdn_recur_kernel<__half><<<g, 128, 0, st>>>(sd, conv_out, ab, z, ldz, negA, dt_bias, normw, (__half*)state, pend,
                                                out);
}

// ------------------------------------------------------------------------------------------------ attention prep
// qkv row layout: [q|gate interleaved per head: 24 x (256 q, 256 gate)] [k 4x256] [v 4x256]. One block per row,
// 256 threads (thread = dim). q_out [M][24][256]; K/V cache per layer [pages][4][PAGE][256].
template <typename KT>
__device__ __forceinline__ KT kv_cv(float v, float inv_scale);
template <>
__device__ __forceinline__ bf16 kv_cv<bf16>(float v, float) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ fp8 kv_cv<fp8>(float v, float inv_scale) { return fp8(v * inv_scale); }

template <typename KT, bool VT = false>  // VT: V pages transposed, [pages][4][256 dims][PAGE] (attn.cu g_attn8)
__global__ void __launch_bounds__(256) attn_prep_kernel(StepDev sd, const bf16* qkv, const bf16* qn, const bf16* kn,
                                                        bf16* q_out, KT* kc, KT* vc, float kinv, float vinv) {
  int r = blockIdx.x, d = threadIdx.x;
  __shared__ float red[32];
  __shared__ float buf[ATT_D];
  int pos = sd.row_pos[r], s = sd.row_seq[r], slot = sd.seq_slot[s];
  int page = sd.block_table[(size_t)slot * sd.max_pages + pos / PAGE], off = pos % PAGE;
  const bf16* row = qkv + (size_t)r * ATT_RW;
  // rope constants for this dim (first 64 dims rotate; pairs (i, i+32))
  float cs = 1.f, sn = 0.f;
  if (d < ATT_ROT) {
    int i = d % (ATT_ROT / 2);
    float inv_freq = 1.f / powf(10000000.f, (2.f * i) / ATT_ROT);
    // interleaved M-RoPE (mrope_section [11, 11, 10]): frequency i takes h if i % 3 == 1 (i < 33), w if i % 3 == 2
    // (i < 30), t otherwise; text rows have t = h = w
    int rp = pos;
    if (sd.row_rope3) rp = sd.row_rope3[(size_t)r * 3 + (i % 3 == 1 && i < 33 ? 1 : i % 3 == 2 && i < 30 ? 2 : 0)];
    float ang = (float)rp * inv_freq;
    cs = rbf(cosf(ang));
    sn = rbf(sinf(ang));
  }
  for (int hh = 0; hh < ATT_QH + ATT_KVH; hh++) {
    bool isq = hh < ATT_QH;
    const bf16* src = isq ? row + hh * 2 * ATT_D : row + ATT_QH * 2 * ATT_D + (hh - ATT_QH) * ATT_D;
    float x = bf(src[d]);
    float ss = block_sum<256>(x * x, red);
    float y = rbf(x * rsqrtf(ss / ATT_D + 1e-6f) * (1.f + bf((isq ? qn : kn)[d])));
    buf[d] = y;
    __syncthreads();
    float o = y;
    if (d < ATT_ROT) {
      float rot = d < ATT_ROT / 2 ? -buf[d + ATT_ROT / 2] : buf[d - ATT_ROT / 2];
      o = rbf(y * cs) + rbf(rot * sn);
    }
    if (isq) q_out[((size_t)r * ATT_QH + hh) * ATT_D + d] = __float2bfloat16(o);
    else kc[(((size_t)page * ATT_KVH + (hh - ATT_QH)) * PAGE + off) * ATT_D + d] = kv_cv<KT>(o, kinv);
    __syncthreads();
  }
  for (int kh = 0; kh < ATT_KVH; kh++)
    vc[VT ? (((size_t)page * ATT_KVH + kh) * ATT_D + d) * PAGE + off : (((size_t)page * ATT_KVH + kh) * PAGE + off) * ATT_D + d] =
        kv_cv<KT>(bf(row[ATT_QH * 2 * ATT_D + ATT_KVH * ATT_D + kh * ATT_D + d]), vinv);
}
extern int g_attn8;  // attn.cu: fp8 KV through attn_fa8_kernel, which reads V transposed
void k_attn_prep(const StepDev& sd, const bf16* qkv, const bf16* qn, const bf16* kn, bf16* q_out, void* kc, void* vc,
                 bool fp8kv, float kscale, float vscale, cudaStream_t st) {
  if (fp8kv && g_attn8)
    attn_prep_kernel<fp8, true><<<sd.M, 256, 0, st>>>(sd, qkv, qn, kn, q_out, (fp8*)kc, (fp8*)vc, 1.f / kscale, 1.f / vscale);
  else if (fp8kv)
    attn_prep_kernel<fp8><<<sd.M, 256, 0, st>>>(sd, qkv, qn, kn, q_out, (fp8*)kc, (fp8*)vc, 1.f / kscale, 1.f / vscale);
  else
    attn_prep_kernel<bf16><<<sd.M, 256, 0, st>>>(sd, qkv, qn, kn, q_out, (bf16*)kc, (bf16*)vc, 1.f, 1.f);
}

// ------------------------------------------------------------------------------------------------ attention (v1)
// grid (M, 24 q heads), one warp; lane holds 8 dims. Online softmax over keys 0..pos. out = attn * sigmoid(gate).
__global__ void __launch_bounds__(32) attn_v1_kernel(StepDev sd, const bf16* q, const bf16* qkv, const bf16* kc,
                                                     const bf16* vc, bf16* out) {
  int r = blockIdx.x, h = blockIdx.y, lane = threadIdx.x, kh = h / (ATT_QH / ATT_KVH);
  int pos = sd.row_pos[r], slot = sd.seq_slot[sd.row_seq[r]];
  const int* bt = sd.block_table + (size_t)slot * sd.max_pages;
  float qv[8], acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
  const bf16* qr = q + ((size_t)r * ATT_QH + h) * ATT_D + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) qv[i] = bf(qr[i]) * (1.f / 16.f);
  float m = -1e30f, l = 0;
  for (int j = 0; j <= pos; j++) {
    size_t base = (((size_t)bt[j / PAGE] * ATT_KVH + kh) * PAGE + j % PAGE) * ATT_D + lane * 8;
    int4 kr = *(const int4*)(kc + base);
    const bf16* kp = (const bf16*)&kr;
    float sc = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) sc += qv[i] * bf(kp[i]);
    for (int o = 16; o; o >>= 1) sc += __shfl_xor_sync(~0u, sc, o);
    float mn = fmaxf(m, sc), corr = __expf(m - mn), p = __expf(sc - mn);
    l = l * corr + p;
    int4 vr = *(const int4*)(vc + base);
    const bf16* vp = (const bf16*)&vr;
#pragma unroll
    for (int i = 0; i < 8; i++) acc[i] = acc[i] * corr + p * bf(vp[i]);
    m = mn;
  }
  const bf16* gate = qkv + (size_t)r * ATT_RW + h * 2 * ATT_D + ATT_D + lane * 8;
#pragma unroll
  for (int i = 0; i < 8; i++) {
    float a = rbf(acc[i] / l);
    float g = bf(gate[i]);
    out[((size_t)r * ATT_QH + h) * ATT_D + lane * 8 + i] = __float2bfloat16(a * (1.f / (1.f + __expf(-g))));
  }
}
void k_attn(const StepDev& sd, const bf16* q, const bf16* qkv_gate, const bf16* kc, const bf16* vc, bf16* out,
            cudaStream_t st) {
  attn_v1_kernel<<<dim3(sd.M, ATT_QH), 32, 0, st>>>(sd, q, qkv_gate, kc, vc, out);
}

// ------------------------------------------------------------------------------------------------ MLP activation
// act = bf16(bf16(silu(g)) * u)
__global__ void __launch_bounds__(256) silu_mul_fp4_kernel(const bf16* g, const bf16* u, int ld, float gin, uint8_t* q,
                                                           uint8_t* sf) {
  int r = blockIdx.x;
  const int nkb = INTER / 16, nkt = cdiv(INTER / 16, 4);
  for (int kb = threadIdx.x; kb < nkb; kb += blockDim.x) {
    float v[16];
#pragma unroll
    for (int i = 0; i < 16; i++) {
      size_t o = (size_t)r * ld + kb * 16 + i;
      v[i] = rbf(rbf(silu(bf(g[o]))) * bf(u[o]));
    }
    quant_fp4_block(v, gin, q + (size_t)r * INTER / 2 + kb * 8, sf + sf_off(r, kb, nkt));
  }
}
void k_silu_mul_fp4(const bf16* g, const bf16* u, int ld, int M, float gin, uint8_t* q, uint8_t* sf, cudaStream_t st) {
  silu_mul_fp4_kernel<<<M, 256, 0, st>>>(g, u, ld, gin, q, sf);
}
__global__ void __launch_bounds__(256) silu_mul_fp8_kernel(const bf16* g, const bf16* u, int ld, fp8* q, float* s) {
  __shared__ float red[32];
  int r = blockIdx.x;
  float amax = 0;
  for (int i = threadIdx.x; i < INTER; i += 256) {
    size_t o = (size_t)r * ld + i;
    amax = fmaxf(amax, fabsf(rbf(rbf(silu(bf(g[o]))) * bf(u[o]))));
  }
  amax = block_max<256>(amax, red);
  float sc = fmaxf(amax, 1e-12f) / 448.f, inv = 1.f / sc;
  if (threadIdx.x == 0) s[r] = sc;
  for (int i = threadIdx.x; i < INTER; i += 256) {
    size_t o = (size_t)r * ld + i;
    q[(size_t)r * INTER + i] = fp8(rbf(rbf(silu(bf(g[o]))) * bf(u[o])) * inv);
  }
}
void k_silu_mul_fp8(const bf16* g, const bf16* u, int ld, int M, fp8* q, float* s, cudaStream_t st) {
  silu_mul_fp8_kernel<<<M, 256, 0, st>>>(g, u, ld, q, s);
}

// ------------------------------------------------------------------------------------------------ misc
__global__ void gather_rows_kernel(const bf16* x, const int* rows, bf16* out) {
  const int4* src = (const int4*)(x + (size_t)rows[blockIdx.x] * HID);
  int4* dst = (int4*)(out + (size_t)blockIdx.x * HID);
  for (int i = threadIdx.x; i < HID / 8; i += blockDim.x) dst[i] = src[i];
}
__global__ void capture_kernel(const bf16* x, bf16* hcap, int ld, int col) {
  const int4* src = (const int4*)(x + (size_t)blockIdx.x * HID);
  int4* dst = (int4*)(hcap + (size_t)blockIdx.x * ld + (size_t)col * HID);
  for (int i = threadIdx.x; i < HID / 8; i += blockDim.x) dst[i] = src[i];
}
void k_capture(const bf16* x, int M, bf16* hcap, int ld, int col, cudaStream_t st) {
  if (M) capture_kernel<<<M, 256, 0, st>>>(x, hcap, ld, col);
}
void k_gather_rows(const bf16* x, const int* rows, int n, bf16* out, cudaStream_t st) {
  gather_rows_kernel<<<n, 256, 0, st>>>(x, rows, out);
}
__global__ void __launch_bounds__(1024) argmax_kernel(const bf16* lg, int* out) {
  const bf16* row = lg + (size_t)blockIdx.x * VOCAB;
  float best = -1e30f;
  int bi = 0;
  for (int i = threadIdx.x; i < VOCAB; i += 1024) {
    float v = bf(row[i]);
    if (v > best) best = v, bi = i;
  }
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(~0u, best, o);
    int oi = __shfl_xor_sync(~0u, bi, o);
    if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
  }
  __shared__ float sv[32];
  __shared__ int si[32];
  if ((threadIdx.x & 31) == 0) sv[threadIdx.x >> 5] = best, si[threadIdx.x >> 5] = bi;
  __syncthreads();
  if (threadIdx.x < 32) {
    best = sv[threadIdx.x];
    bi = si[threadIdx.x];
    for (int o = 16; o; o >>= 1) {
      float ov = __shfl_xor_sync(~0u, best, o);
      int oi = __shfl_xor_sync(~0u, bi, o);
      if (ov > best || (ov == best && oi < bi)) best = ov, bi = oi;
    }
    if (threadIdx.x == 0) out[blockIdx.x] = bi;
  }
}
void k_argmax(const bf16* logits, int n, int* out, cudaStream_t st) { argmax_kernel<<<n, 1024, 0, st>>>(logits, out); }

// exact preset: SwiGLU in bf16, the same value the quantized variants quantize: rbf(rbf(silu(g)) * u)
// Rows stride over grid.y (pf082s, 22 Dec): Qwen4's routed experts call this with M = rows x 8 experts, and at 8,192 rows
// that is 65,536 > the 65,535 grid.y limit: the launch failed unchecked and the expert down-projections read the previous
// layer's activations (pfBB/pfBO6: top-1 61% at 8,192- and 16,384-row steps). Per-element arithmetic unchanged.
__global__ void silu_mul_bf16_kernel(const bf16* g, const bf16* u, int ld, int M, int n, bf16* out) {
  for (int r = blockIdx.y; r < M; r += gridDim.y)
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) {
      const size_t o = (size_t)r * ld + i;
      out[(size_t)r * n + i] = __float2bfloat16(rbf(silu(bf(g[o]))) * bf(u[o]));
    }
}
void k_silu_mul_bf16(const bf16* g, const bf16* u, int ld, int M, int n, bf16* out, cudaStream_t st) {
  if (M <= 0) return;
  silu_mul_bf16_kernel<<<dim3(16, M < 65535 ? M : 65535), 256, 0, st>>>(g, u, ld, M, n, out);
}
