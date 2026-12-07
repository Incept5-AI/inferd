// Chunked gated delta rule for prefill (same algorithm as transformers' torch_chunk_gated_delta_rule / FLA):
//   phase 1, parallel over (chunk of 64 tokens, v-head): UT transform -> U = A^-1 (V*beta), W = A^-1 (K*beta*e^cum),
//            intra-chunk Aqk = (Q K^T) * e^(cum_i - cum_j) (j <= i), Qd = Q e^cum, Kd = K e^(cum_last - cum);
//   phase 2, per (sequence, v-head), sequential over chunks with the 128x128 state in registers:
//            v_new = U - W S;  o = Qd S + Aqk v_new;  S = S e^cum_last + Kd^T v_new.
//   then the gated RMSNorm per (row, head).
#include "gdn_chunk.h"

namespace {
constexpr int C = GDN_CHUNK, DK = GDN_DK, DV = GDN_DV;
constexpr int PAD = DK + 1;
// scratch layout per (chunk item, head): Aqk[C][C], Qd[C][DK], Kd[C][DK], U[C][DV], W[C][DK], dl
constexpr size_t SCR = (size_t)C * C + 4 * (size_t)C * DK + 4;

__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }

// grid (items, 48), 256 threads, dynamic smem: kn[C][PAD], qn[C][PAD], KK[C][C+1], QK[C][C+1], g/beta/cum
__global__ void __launch_bounds__(256) gdn_chunk_prep(const GdnChunkItem* items, const bf16* conv, const bf16* ab,
                                                      const float* negA, const float* dtb, float* scratch) {
  extern __shared__ float sm[];
  float* kn = sm;                  // C x PAD
  float* qn = kn + C * PAD;        // C x PAD
  float* KK = qn + C * PAD;        // C x (C+1)
  float* QK = KK + C * (C + 1);    // C x (C+1)
  float* gc = QK + C * (C + 1);    // cum (C)
  float* bt = gc + C;              // beta (C)
  const GdnChunkItem it = items[blockIdx.x];
  const int h = blockIdx.y, kh = h / (GDN_VH / GDN_KH), tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  float* out = scratch + ((size_t)it.scr * GDN_VH + h) * SCR;
  float *Aqk = out, *Qd = Aqk + C * C, *Kd = Qd + C * DK, *U = Kd + C * DK, *W = U + C * DV, *dl = W + C * DK;
  // 1. load + l2-normalise q, k (8 rows per warp, 4 dims per lane)
  for (int i = warp; i < C; i += 8) {
    float q4[4] = {0, 0, 0, 0}, k4[4] = {0, 0, 0, 0};
    if (i < it.n) {
      const bf16* row = conv + (size_t)(it.row0 + i) * GDN_CONV;
#pragma unroll
      for (int e = 0; e < 4; e++) {
        q4[e] = bf(row[kh * DK + lane * 4 + e]);
        k4[e] = bf(row[GDN_KH * DK + kh * DK + lane * 4 + e]);
      }
    }
    float qs = q4[0] * q4[0] + q4[1] * q4[1] + q4[2] * q4[2] + q4[3] * q4[3];
    float ks = k4[0] * k4[0] + k4[1] * k4[1] + k4[2] * k4[2] + k4[3] * k4[3];
    for (int o = 16; o; o >>= 1) qs += __shfl_xor_sync(~0u, qs, o), ks += __shfl_xor_sync(~0u, ks, o);
    float iq = rsqrtf(qs + 1e-6f) * rsqrtf((float)DK), ik = rsqrtf(ks + 1e-6f);
#pragma unroll
    for (int e = 0; e < 4; e++) {
      qn[i * PAD + lane * 4 + e] = q4[e] * iq;
      kn[i * PAD + lane * 4 + e] = k4[e] * ik;
    }
  }
  // 2. log-decay, beta, inclusive cumsum
  if (tid < C) {
    float g = 0.f, b = 0.f;
    if (tid < it.n) {
      int r = it.row0 + tid;
      float a = bf(ab[(size_t)r * AB_LD + GDN_VH + h]), bb = bf(ab[(size_t)r * AB_LD + h]);
      float x = a + dtb[h];
      g = negA[h] * (x > 20.f ? x : log1pf(__expf(x)));
      b = 1.f / (1.f + __expf(-bb));
    }
    gc[tid] = g;
    bt[tid] = b;
  }
  __syncthreads();
  if (tid < 32) {  // inclusive scan of 64 values with one warp (2 per lane)
    float a0 = gc[2 * tid], a1 = gc[2 * tid + 1];
    float s = a0 + a1;
    for (int o = 1; o < 32; o <<= 1) {
      float v = __shfl_up_sync(~0u, s, o);
      if (tid >= o) s += v;
    }
    float ex = s - (a0 + a1);
    gc[2 * tid] = ex + a0;
    gc[2 * tid + 1] = ex + a0 + a1;
  }
  __syncthreads();
  // 3. KK (j < i) and QK (j <= i): thread -> (i, j0..j0+15)
  for (int w = tid; w < C * (C / 16); w += 256) {
    int i = w / (C / 16), j0 = (w % (C / 16)) * 16;
    if (j0 > i) continue;
    float kk[16], qk[16];
#pragma unroll
    for (int e = 0; e < 16; e++) kk[e] = qk[e] = 0.f;
    for (int d = 0; d < DK; d++) {
      float ki = kn[i * PAD + d], qi = qn[i * PAD + d];
#pragma unroll
      for (int e = 0; e < 16; e++) {
        float kj = kn[(j0 + e) * PAD + d];
        kk[e] += ki * kj;
        qk[e] += qi * kj;
      }
    }
#pragma unroll
    for (int e = 0; e < 16; e++) {
      KK[i * (C + 1) + j0 + e] = kk[e];
      QK[i * (C + 1) + j0 + e] = qk[e];
    }
  }
  __syncthreads();
  // 4. outputs that don't need the solve: Aqk, Qd, Kd, dl
  const float cl = gc[C - 1];
  for (int e = tid; e < C * C; e += 256) {
    int i = e / C, j = e % C;
    Aqk[e] = j <= i ? QK[i * (C + 1) + j] * __expf(gc[i] - gc[j]) : 0.f;
  }
  for (int e = tid; e < C * DK; e += 256) {
    int i = e / DK, d = e % DK;
    Qd[e] = qn[i * PAD + d] * __expf(gc[i]);
    Kd[e] = kn[i * PAD + d] * __expf(cl - gc[i]);
  }
  if (tid == 0) dl[0] = __expf(cl);
  __syncthreads();
  // 5. U: solve (I + L) X = V*beta in place (qn region); L[i][j] = beta_i KK[i][j] e^(cum_i - cum_j), j < i
  //    thread -> column c (128) x parity p (2): partial sums over j of its parity
  float* X = qn;
  float* part = QK;  // reuse: 2 x 128 partials
  const int c = tid & 127, p = tid >> 7;
  for (int i = p; i < C; i += 2) {  // B rows
    if (c < DV) X[i * PAD + c] = i < it.n ? bf(conv[(size_t)(it.row0 + i) * GDN_CONV + 2 * GDN_KH * DK + h * DV + c]) * bt[i] : 0.f;
  }
  __syncthreads();
  for (int pass = 0; pass < 2; pass++) {
    if (pass == 1) {  // W: B = kn * beta * e^cum, in place in kn
      X = kn;
      for (int i = p; i < C; i += 2) X[i * PAD + c] *= bt[i] * __expf(gc[i]);
      __syncthreads();
    }
    for (int i = 1; i < C; i++) {
      float s = 0.f;
      for (int j = p; j < i; j += 2) s += bt[i] * KK[i * (C + 1) + j] * __expf(gc[i] - gc[j]) * X[j * PAD + c];
      part[p * 128 + c] = s;
      __syncthreads();
      if (p == 0) X[i * PAD + c] -= part[c] + part[128 + c];
      __syncthreads();
    }
    float* dst = pass == 0 ? U : W;
    for (int e = tid; e < C * DK; e += 256) dst[e] = X[(e / DK) * PAD + e % DK];
    __syncthreads();
  }
}

// grid (seq items, 48), 256 threads: thread = (column v, row half rh); S column in registers (duplicated per half).
__global__ void __launch_bounds__(256, 1) gdn_chunk_scan(const GdnSeqItem* seqs, StepDev sd, const float* scratch,
                                                          void* state, int state_dtype, bf16* o_raw) {
  extern __shared__ float sm2[];
  float* tile = sm2;              // W, then Qd, then Kd  [C][DK]
  float* vn = sm2 + C * DK;       // v_new [C][DV]
  const GdnSeqItem si = seqs[blockIdx.x];
  const int h = blockIdx.y, tid = threadIdx.x, v = tid & 127, rh = tid >> 7;
  const int slot = sd.seq_slot[si.seq];
  const size_t sbase = ((size_t)slot * GDN_VH + h) * DK * DV;
  float S[DK];
#pragma unroll
  for (int k = 0; k < DK; k++)
    S[k] = state_dtype == 0 ? ((const float*)state)[sbase + k * DV + v]
                            : state_dtype == 1 ? __bfloat162float(((const bf16*)state)[sbase + k * DV + v])
                                               : __half2float(((const __half*)state)[sbase + k * DV + v]);
  for (int ci = 0; ci < si.nchunks; ci++) {
    const float* base = scratch + ((size_t)(si.scr0 + ci) * GDN_VH + h) * SCR;
    const float *Aqk = base, *Qd = Aqk + C * C, *Kd = Qd + C * DK, *U = Kd + C * DK, *W = U + C * DV, *dl = W + C * DK;
    const int row0 = si.row0 + ci * C, n = min(C, si.T - ci * C);
    // v_new = U - W S   (rows of this half)
    for (int e = tid; e < C * DK; e += 256) tile[e] = W[e];
    __syncthreads();
    for (int i = rh * (C / 2); i < (rh + 1) * (C / 2); i++) {
      float a = 0.f;
#pragma unroll
      for (int k = 0; k < DK; k++) a += tile[i * DK + k] * S[k];
      vn[i * DV + v] = U[i * DV + v] - a;
    }
    __syncthreads();
    // o = Qd S + Aqk v_new
    for (int e = tid; e < C * DK; e += 256) tile[e] = Qd[e];
    __syncthreads();
    for (int i = rh * (C / 2); i < (rh + 1) * (C / 2); i++) {
      float a = 0.f;
#pragma unroll
      for (int k = 0; k < DK; k++) a += tile[i * DK + k] * S[k];
      for (int j = 0; j <= i; j++) a += Aqk[i * C + j] * vn[j * DV + v];
      if (i < n) o_raw[((size_t)(row0 + i) * GDN_VH + h) * DV + v] = __float2bfloat16(a);
    }
    __syncthreads();
    // S = S * e^cum_last + Kd^T v_new
    for (int e = tid; e < C * DK; e += 256) tile[e] = Kd[e];
    __syncthreads();
    const float d = dl[0];
#pragma unroll
    for (int k = 0; k < DK; k++) {
      float a = S[k] * d;
      for (int i = 0; i < C; i++) a += tile[i * DK + k] * vn[i * DV + v];
      S[k] = a;
    }
    __syncthreads();
  }
  if (rh == 0) {
#pragma unroll
    for (int k = 0; k < DK; k++) {
      size_t o = sbase + k * DV + v;
      if (state_dtype == 0) ((float*)state)[o] = S[k];
      else if (state_dtype == 1) ((bf16*)state)[o] = __float2bfloat16(S[k]);
      else ((__half*)state)[o] = __float2half(S[k]);
    }
  }
}

// gated RMSNorm per (row, head) for the chunked rows: y = bf16(w * bf16(o * rsqrt(mean o^2))) * silu(z)
__global__ void __launch_bounds__(128) gdn_gnorm(const int* rows, const bf16* o_raw, const bf16* z, int ldz,
                                                 const bf16* nw, bf16* out) {
  __shared__ float red[4];
  int r = rows[blockIdx.x], h = blockIdx.y, v = threadIdx.x;
  float o = bf(o_raw[((size_t)r * GDN_VH + h) * DV + v]);
  float ss = o * o;
  for (int k = 16; k; k >>= 1) ss += __shfl_xor_sync(~0u, ss, k);
  if ((v & 31) == 0) red[v >> 5] = ss;
  __syncthreads();
  ss = red[0] + red[1] + red[2] + red[3];
  float y = rbf(rbf(o * rsqrtf(ss / DV + 1e-6f)) * bf(nw[v]));
  float zz = bf(z[(size_t)r * ldz + h * DV + v]);
  out[(size_t)r * GDN_Z + h * DV + v] = __float2bfloat16(y * gdn_gate(zz));
}

// ---- recurrent prefill path (default): parallel per-row prep, then a per-(seq, head) scan with operands staged in smem
// qkn [rows][2][16][128] fp32 (normalised q (scaled) / k per k-head), db [rows][48][2] (decay, beta)
__global__ void __launch_bounds__(256) gdn_rows_prep(const int* rows, const bf16* conv, const bf16* ab, const float* negA,
                                                     const float* dtb, float* qkn, float* db) {
  int ri = blockIdx.x, r = rows[ri], warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const bf16* row = conv + (size_t)r * GDN_CONV;
  for (int vi = blockIdx.y * 8 + warp; vi < 32; vi += 8 * gridDim.y) {  // vi: 0..15 q heads, 16..31 k heads
    int isk = vi >= 16, kh = vi & 15;
    const bf16* src = row + (isk ? GDN_KH * DK : 0) + kh * DK + lane * 4;
    float x0 = bf(src[0]), x1 = bf(src[1]), x2 = bf(src[2]), x3 = bf(src[3]);
    float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
    for (int o = 16; o; o >>= 1) ss += __shfl_xor_sync(~0u, ss, o);
    float inv = rsqrtf(ss + 1e-6f) * (isk ? 1.f : rsqrtf((float)DK));
    float4 o4 = make_float4(x0 * inv, x1 * inv, x2 * inv, x3 * inv);
    *(float4*)(qkn + (((size_t)ri * 2 + isk) * GDN_KH + kh) * DK + lane * 4) = o4;
  }
  if (blockIdx.y == 0 && threadIdx.x < GDN_VH) {
    int h = threadIdx.x;
    float a = bf(ab[(size_t)r * AB_LD + GDN_VH + h]), b = bf(ab[(size_t)r * AB_LD + h]);
    float x = a + dtb[h];
    float sp = x > 20.f ? x : log1pf(__expf(x));
    db[((size_t)ri * GDN_VH + h) * 2] = __expf(negA[h] * sp);
    db[((size_t)ri * GDN_VH + h) * 2 + 1] = 1.f / (1.f + __expf(-b));
  }
}

template <typename ST>
__global__ void __launch_bounds__(128) gdn_rows_scan(const GdnSeqItem* seqs, StepDev sd, const float* qkn,
                                                     const float* db, const bf16* conv, ST* state, bf16* o_raw) {
  constexpr int TT = 16;
  __shared__ float qs[TT][DK], ks[TT][DK], dbs[TT][2];
  const GdnSeqItem si = seqs[blockIdx.x];
  const int h = blockIdx.y, v = threadIdx.x, kh = h / (GDN_VH / GDN_KH);
  ST* S = state + ((size_t)sd.seq_slot[si.seq] * GDN_VH + h) * DK * DV;
  float st[DK];
#pragma unroll
  for (int k = 0; k < DK; k++) st[k] = (float)S[k * DV + v];
  for (int t0 = 0; t0 < si.T; t0 += TT) {
    int n = min(TT, si.T - t0);
    __syncthreads();
    for (int e = threadIdx.x; e < n * DK; e += 128) {
      int t = e / DK, d = e % DK, ri = si.scr0 + t0 + t;  // scr0 = this sequence's first index in the row list
      qs[t][d] = qkn[(((size_t)ri * 2 + 0) * GDN_KH + kh) * DK + d];
      ks[t][d] = qkn[(((size_t)ri * 2 + 1) * GDN_KH + kh) * DK + d];
    }
    if (threadIdx.x < 2 * n) {
      int t = threadIdx.x >> 1;
      dbs[t][threadIdx.x & 1] = db[((size_t)(si.scr0 + t0 + t) * GDN_VH + h) * 2 + (threadIdx.x & 1)];
    }
    __syncthreads();
    for (int t = 0; t < n; t++) {
      int r = si.row0 + t0 + t;
      float vv = bf(conv[(size_t)r * GDN_CONV + 2 * GDN_KH * DK + h * DV + v]);
      float decay = dbs[t][0], beta = dbs[t][1], mem = 0.f;
#pragma unroll
      for (int k = 0; k < DK; k++) {
        st[k] *= decay;
        mem += st[k] * ks[t][k];
      }
      float delta = (vv - mem) * beta, o = 0.f;
#pragma unroll
      for (int k = 0; k < DK; k++) {
        st[k] += ks[t][k] * delta;
        o += st[k] * qs[t][k];
      }
      o_raw[((size_t)r * GDN_VH + h) * DV + v] = __float2bfloat16(o);
    }
  }
#pragma unroll
  for (int k = 0; k < DK; k++) S[k * DV + v] = (ST)st[k];
}

// Same recurrence, each value column split over 4 lanes (2026-11-26): lane p of a column holds state rows
// k = 32p .. 32p+31; q/k are staged in shared memory as [t][p][36] (4 floats of padding per part, so the 4 parts' 16-B
// loads hit different banks) and read as float4 into registers once per token (k reused by both passes). The two dot
// products over k are reduced with 2 shuffles. grid (seqs, heads, DV / 32). The original scan was bound by scalar
// shared loads (~3 per FMA). Summation order differs from gdn_rows_scan (fp32 rounding only; NLL checked).
template <typename ST, int P, int CPT>  // P lanes per column, CPT columns per thread (CPT 2: k/q shared loads halved)
__global__ void __launch_bounds__(128) gdn_rows_scan4(const GdnSeqItem* seqs, StepDev sd, const float* qkn,
                                                      const float* db, const bf16* conv, ST* state, bf16* o_raw) {
  constexpr int TT = 16, KP = DK / P, PAD = KP + 4, COLS = 128 / P * CPT;  // columns per block
  __shared__ __align__(16) float qs[TT][P][PAD];
  __shared__ __align__(16) float ks[TT][P][PAD];
  __shared__ float dbs[TT][2];
  const GdnSeqItem si = seqs[blockIdx.x];
  const int h = blockIdx.y, part = threadIdx.x & (P - 1), v0 = blockIdx.z * COLS + (threadIdx.x / P) * CPT;
  const int kh = h / (GDN_VH / GDN_KH);
  ST* S = state + ((size_t)sd.seq_slot[si.seq] * GDN_VH + h) * DK * DV;
  float st[CPT][KP];
#pragma unroll
  for (int c = 0; c < CPT; c++)
#pragma unroll
    for (int i = 0; i < KP; i++) st[c][i] = (float)S[(part * KP + i) * DV + v0 + c];
  const bf16* vsrc = conv + 2 * GDN_KH * DK + h * DV + v0;
  for (int t0 = 0; t0 < si.T; t0 += TT) {
    int n = min(TT, si.T - t0);
    __syncthreads();
    for (int e = threadIdx.x; e < n * DK; e += 128) {
      int t = e / DK, d = e % DK, ri = si.scr0 + t0 + t;
      qs[t][d / KP][d % KP] = qkn[(((size_t)ri * 2 + 0) * GDN_KH + kh) * DK + d];
      ks[t][d / KP][d % KP] = qkn[(((size_t)ri * 2 + 1) * GDN_KH + kh) * DK + d];
    }
    if (threadIdx.x < 2 * n) {
      int t = threadIdx.x >> 1;
      dbs[t][threadIdx.x & 1] = db[((size_t)(si.scr0 + t0 + t) * GDN_VH + h) * 2 + (threadIdx.x & 1)];
    }
    __syncthreads();
    float vv[CPT], vn[CPT];
#pragma unroll
    for (int c = 0; c < CPT; c++) vv[c] = bf(vsrc[(size_t)(si.row0 + t0) * GDN_CONV + c]);
    for (int t = 0; t < n; t++) {
      int r = si.row0 + t0 + t;
#pragma unroll
      for (int c = 0; c < CPT; c++) vn[c] = t + 1 < n ? bf(vsrc[(size_t)(r + 1) * GDN_CONV + c]) : 0.f;  // prefetch
      float decay = dbs[t][0], beta = dbs[t][1];
      float kr[KP];
      const float4* k4 = (const float4*)&ks[t][part][0];
#pragma unroll
      for (int j = 0; j < KP / 4; j++) {
        float4 x = k4[j];
        kr[4 * j] = x.x, kr[4 * j + 1] = x.y, kr[4 * j + 2] = x.z, kr[4 * j + 3] = x.w;
      }
      float delta[CPT];
#pragma unroll
      for (int c = 0; c < CPT; c++) {
        float m0 = 0.f, m1 = 0.f;
#pragma unroll
        for (int i = 0; i < KP; i += 2) {
          st[c][i] *= decay;
          st[c][i + 1] *= decay;
          m0 += st[c][i] * kr[i];
          m1 += st[c][i + 1] * kr[i + 1];
        }
        float mem = m0 + m1;
#pragma unroll
        for (int o = 1; o < P; o <<= 1) mem += __shfl_xor_sync(~0u, mem, o);
        delta[c] = (vv[c] - mem) * beta;
      }
      float o0[CPT], o1[CPT];
#pragma unroll
      for (int c = 0; c < CPT; c++) o0[c] = o1[c] = 0.f;
      const float4* q4 = (const float4*)&qs[t][part][0];
#pragma unroll
      for (int j = 0; j < KP / 4; j++) {
        float4 q = q4[j];
#pragma unroll
        for (int c = 0; c < CPT; c++) {
          st[c][4 * j] += kr[4 * j] * delta[c];
          st[c][4 * j + 1] += kr[4 * j + 1] * delta[c];
          st[c][4 * j + 2] += kr[4 * j + 2] * delta[c];
          st[c][4 * j + 3] += kr[4 * j + 3] * delta[c];
          o0[c] += st[c][4 * j] * q.x + st[c][4 * j + 2] * q.z;
          o1[c] += st[c][4 * j + 1] * q.y + st[c][4 * j + 3] * q.w;
        }
      }
#pragma unroll
      for (int c = 0; c < CPT; c++) {
        float o = o0[c] + o1[c];
#pragma unroll
        for (int x = 1; x < P; x <<= 1) o += __shfl_xor_sync(~0u, o, x);
        if (part == 0) o_raw[((size_t)r * GDN_VH + h) * DV + v0 + c] = __float2bfloat16(o);
        vv[c] = vn[c];
      }
    }
  }
#pragma unroll
  for (int c = 0; c < CPT; c++)
#pragma unroll
    for (int i = 0; i < KP; i++) S[(part * KP + i) * DV + v0 + c] = (ST)st[c][i];
}
}  // namespace

size_t gdn_chunk_scratch_floats(int max_items) { return (size_t)max_items * GDN_VH * SCR; }

void GdnChunk::init(int max_rows, int max_seqs_) {
  max_items = max_rows / C + max_seqs_ + 1;
  max_seqs = max_seqs_;
  scratch = dalloc<float>(gdn_chunk_scratch_floats(max_items));
  o_raw = dalloc<bf16>((size_t)max_rows * GDN_VH * DV);
  qkn = dalloc<float>((size_t)max_rows * 2 * GDN_KH * DK);
  db = dalloc<float>((size_t)max_rows * GDN_VH * 2);
  use_chunk = env_int("GDN_WY", 0);  // 1: chunked WY kernels (CUDA-core, slower for now); 0: staged recurrence
  d_items = dalloc<GdnChunkItem>(max_items);
  d_seqs = dalloc<GdnSeqItem>(max_seqs);
  d_rows = dalloc<int>(max_rows);
  for (int i = 0; i < NSTAGE; i++) {
    CK(cudaMallocHost(&h_items[i], sizeof(GdnChunkItem) * max_items));
    CK(cudaMallocHost(&h_seqs[i], sizeof(GdnSeqItem) * max_seqs));
    CK(cudaMallocHost(&h_rows[i], sizeof(int) * max_rows));
    CK(cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming));
  }
  smem = (2 * C * PAD + 2 * C * (C + 1) + 2 * C) * sizeof(float);
  CK(cudaFuncSetAttribute(gdn_chunk_prep, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
  CK(cudaFuncSetAttribute(gdn_chunk_scan, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)((C * DK + C * DV) * sizeof(float))));
}

// seq_rows[s] = rows of sequence s in the step; eligible[s] = use the chunked path for it
void GdnChunk::plan(const std::vector<int>& row0, const std::vector<int>& T, const std::vector<char>& eligible,
                    cudaStream_t st) {
  cur = ring++ % NSTAGE;
  CK(cudaEventSynchronize(ev[cur]));
  n_items = n_seqs = n_rows = 0;
  for (size_t s = 0; s < T.size(); s++) {
    if (!eligible[s]) continue;
    GdnSeqItem& q = h_seqs[cur][n_seqs++];
    q.seq = (int)s;
    q.row0 = row0[s];
    q.T = T[s];
    q.nchunks = cdiv(T[s], C);
    q.scr0 = use_chunk ? n_items : n_rows;
    for (int c = 0; c < q.nchunks; c++) {
      GdnChunkItem& it = h_items[cur][n_items];
      it.row0 = row0[s] + c * C;
      it.n = std::min(C, T[s] - c * C);
      it.scr = n_items++;
    }
    for (int r = 0; r < T[s]; r++) h_rows[cur][n_rows++] = row0[s] + r;
  }
  if (n_items > max_items || n_seqs > max_seqs) DIE("gdn chunk plan overflow");
  if (!n_seqs) return;
  CK(cudaMemcpyAsync(d_items, h_items[cur], sizeof(GdnChunkItem) * n_items, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_seqs, h_seqs[cur], sizeof(GdnSeqItem) * n_seqs, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_rows, h_rows[cur], sizeof(int) * n_rows, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(ev[cur], st));
}

void GdnChunk::run(const StepDev& sd, const bf16* conv_out, const bf16* ab, const bf16* z, int ldz, const float* negA,
                   const float* dtb, const bf16* normw, void* state, int state_dtype, bf16* out, cudaStream_t st) {
  if (!n_seqs) return;
  if (!use_chunk) {
    gdn_rows_prep<<<dim3(n_rows, 2), 256, 0, st>>>(d_rows, conv_out, ab, negA, dtb, qkn, db);
    static const int split = env_int("GDN_SCAN_SPLIT", 42);  // 42 (default): gdn_rows_scan4, 4 lanes x 2 columns; 4: x 1 column; 1: the original scan (2026-11-26)
    if (split == 4 || split == 42) {  // 4: 4 lanes x 1 column per thread; 42: 4 lanes x 2 columns
      const int cpt = split == 42 ? 2 : 1;
      dim3 g(n_seqs, GDN_VH, DV / (32 * cpt));
#define GSCAN(ST_, CPT_) gdn_rows_scan4<ST_, 4, CPT_><<<g, 128, 0, st>>>(d_seqs, sd, qkn, db, conv_out, (ST_*)state, o_raw)
      if (cpt == 1) {
        if (state_dtype == 0) GSCAN(float, 1); else if (state_dtype == 1) GSCAN(bf16, 1); else GSCAN(__half, 1);
      } else {
        if (state_dtype == 0) GSCAN(float, 2); else if (state_dtype == 1) GSCAN(bf16, 2); else GSCAN(__half, 2);
      }
#undef GSCAN
    } else {
      dim3 g(n_seqs, GDN_VH);
      if (state_dtype == 0) gdn_rows_scan<float><<<g, 128, 0, st>>>(d_seqs, sd, qkn, db, conv_out, (float*)state, o_raw);
      else if (state_dtype == 1) gdn_rows_scan<bf16><<<g, 128, 0, st>>>(d_seqs, sd, qkn, db, conv_out, (bf16*)state, o_raw);
      else gdn_rows_scan<__half><<<g, 128, 0, st>>>(d_seqs, sd, qkn, db, conv_out, (__half*)state, o_raw);
    }
    gdn_gnorm<<<dim3(n_rows, GDN_VH), 128, 0, st>>>(d_rows, o_raw, z, ldz, normw, out);
    return;
  }
  gdn_chunk_prep<<<dim3(n_items, GDN_VH), 256, smem, st>>>(d_items, conv_out, ab, negA, dtb, scratch);
  gdn_chunk_scan<<<dim3(n_seqs, GDN_VH), 256, (C * DK + C * DV) * sizeof(float), st>>>(d_seqs, sd, scratch, state, state_dtype, o_raw);
  gdn_gnorm<<<dim3(n_rows, GDN_VH), 128, 0, st>>>(d_rows, o_raw, z, ldz, normw, out);
}
