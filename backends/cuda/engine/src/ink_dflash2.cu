// incoai/Inkling-2-Mini-DFlash2 proposer: see ink_dflash2.h. Kernels ported from drafter.cu (the 27B DFlash2) with
// Inkling's dimensions; linears on the Inkling paths (W8 GEMV / skinny8 / skinny / CUTLASS bf16, as Drafter::lin).
#include "ink_dflash2.h"

#include <algorithm>
#include <cstring>
#include <unistd.h>

#include "gemm.h"
#include "ink_kernels.h"
#include "safetensors.h"
#include "sampler_dev.cuh"

using namespace ink;

namespace df2 {
using C = InkDF2;
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float rbf(float v) { return __bfloat162float(__float2bfloat16(v)); }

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

// Y[o] = bf16(rbf(x * rsqrt(mean x^2 + eps) * w)) over D = 2304 (256 threads x 9); rows: all, or (rows != null) X row
// rows[o]. eps: the draft's 1e-6.
__global__ void __launch_bounds__(256) k_rms(const bf16* X, const int* rows, const bf16* w, bf16* Y) {
  __shared__ float red[32];
  const int o = blockIdx.x, r = rows ? rows[o] : o;
  const bf16* xr = X + (size_t)r * C::D;
  float y[9], ss = 0;
#pragma unroll
  for (int i = 0; i < 9; i++) { y[i] = bf(xr[threadIdx.x + i * 256]); ss += y[i] * y[i]; }
  ss = bsum<256>(ss, red);
  const float inv = rsqrtf(ss / C::D + 1e-6f);
#pragma unroll
  for (int i = 0; i < 9; i++)
    Y[(size_t)o * C::D + threadIdx.x + i * 256] = __float2bfloat16(y[i] * inv * bf(w[threadIdx.x + i * 256]));
}

// block rows: token = anchor (row 0 of a block) or MASK, through the target's embed and embed_norm (Inkling's eps)
__global__ void __launch_bounds__(256) k_embed(const int* anchor, const bf16* E, const bf16* w, bf16* X) {
  __shared__ float red[32];
  const int r = blockIdx.x, b = r / C::BLK, j = r % C::BLK;
  const bf16* e = E + (size_t)(j ? C::MASK : anchor[b]) * C::D;
  float y[9], ss = 0;
#pragma unroll
  for (int i = 0; i < 9; i++) { y[i] = bf(e[threadIdx.x + i * 256]); ss += y[i] * y[i]; }
  ss = bsum<256>(ss, red);
  const float inv = rsqrtf(ss / C::D + EPS);
#pragma unroll
  for (int i = 0; i < 9; i++)
    X[(size_t)r * C::D + threadIdx.x + i * 256] = __float2bfloat16(bf(w[threadIdx.x + i * 256]) * (y[i] * inv));
}

// taps rows (bf16 [rows][4][D]) -> contiguous [n][4D] (fc's input)
__global__ void k_gather(const bf16* taps, const int* rows, bf16* out) {
  const int4* s = (const int4*)(taps + (size_t)rows[blockIdx.x] * 4 * C::D);
  int4* d = (int4*)(out + (size_t)blockIdx.x * 4 * C::D);
  for (int i = threadIdx.x; i < 4 * C::D / 8; i += blockDim.x) d[i] = s[i];
}

// dynamic grouped conv over a block (taps 2): out = (b0+d0)*x[r] + (row in block >= 1)*(b1+d1)*x[r-1]; kp row layout
// [side(2)][tap(2)][group(144)]; res != null: out = res + conv (out may alias res). (drafter.cu's, D = 2304)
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

// q/k RMSNorm + neox RoPE; k/v into the ring at pos; q to qout [rows][32][128] (drafter.cu's dqk_kernel)
__global__ void __launch_bounds__(128) k_qk(const bf16* in, int ld, int has_q, const bf16* qn, const bf16* kn,
                                            const int* pos, const int* slot, float theta, bf16* qout, bf16* kr, bf16* vr) {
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
  const float y = rbf(xv * rsqrtf(ss / D + 1e-6f) * bf((isq ? qn : kn)[d]));
  buf[d] = y;
  __syncthreads();
  const int i = d % 64;
  const float inv_freq = 1.f / powf(theta, (2.f * i) / D);
  const float ang = (float)p * inv_freq;
  const float cs = cosf(ang), sn = sinf(ang);
  const float rot = d < 64 ? -buf[d + 64] : buf[d - 64];
  const float o = y * cs + rot * sn;
  if (isq) qout[((size_t)r * Hq + hh) * D + d] = __float2bfloat16(o);
  else kr[rbase + (hh - nq) * D + d] = __float2bfloat16(o);
}

// drafter.cu's dattn_kernel: grid (S, 8 kv heads), 4 warps (the kv head's 4 q heads), each warp the 8 block rows;
// keys [max(0, p0 - (window - 1)), p0 + 8), non-causal inside the block
__global__ void __launch_bounds__(128) k_attn(const bf16* qb, const bf16* kr, const bf16* vr, const int* bslot,
                                              const int* bpos, bf16* out) {
  constexpr int Hq = C::HQ, Hkv = C::HKV, D = C::DH, KT = 32, R = C::BLK, KS = D + 2, window = C::WINDOW, ring = C::RING;
  __shared__ float qs[4][R][D];
  __shared__ bf16 ks[KT][KS], vs[KT][D];
  const int s = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int qh = kvh * 4 + warp, slot = bslot[s], p0 = bpos[s];
  for (int i = threadIdx.x; i < 4 * R * D; i += 128) {
    const int w = i / (R * D), r = (i / D) % R, d = i % D;
    qs[w][r][d] = bf(qb[((size_t)(s * R + r) * Hq + kvh * 4 + w) * D + d]) * rsqrtf((float)D);
  }
  const int kbeg = max(0, p0 - (window - 1)), kend = p0 + R;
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
      for (int r = 0; r < R; r++) sc[r] += qs[warp][r][d] * kd;
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      const int qpos = p0 + r;
      const bool ok = kp < kend && kp >= max(0, qpos - (window - 1));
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

__global__ void k_silu(const bf16* GU, bf16* Hh) {  // gu row = [gate (I) | up (I)]
  const int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= C::I) return;
  const float g = bf(GU[(size_t)r * 2 * C::I + c]), u = bf(GU[(size_t)r * 2 * C::I + C::I + c]);
  Hh[(size_t)r * C::I + c] = __float2bfloat16(rbf(g / (1.f + expf(-g))) * u);
}

// top-16 of a bf16 logits row (stride ld, the first V columns), 1024 threads (drafter.cu's top16_kernel)
__global__ void __launch_bounds__(1024) k_top16(const bf16* lg, int ld, int V, const int* map, int* cand, float* val) {
  constexpr int K = 16;
  const bf16* row = lg + (size_t)blockIdx.x * ld;
  float tv[K];
  int ti[K];
#pragma unroll
  for (int i = 0; i < K; i++) tv[i] = -INFINITY, ti[i] = 0;
  for (int i = threadIdx.x; i < V; i += 1024) {
    const float v = bf(row[i]);
    if (v > tv[K - 1]) {
      int j = K - 1;
      while (j > 0 && tv[j - 1] < v) { tv[j] = tv[j - 1]; ti[j] = ti[j - 1]; j--; }
      tv[j] = v;
      ti[j] = i;
    }
  }
  __shared__ float wv[32];
  __shared__ int wi[32], wt[32];
  int head = 0;
  for (int k = 0; k < K; k++) {
    float v = head < K ? tv[head] : -INFINITY;
    int id = head < K ? ti[head] : 0x7fffffff, who = threadIdx.x;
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
      if (threadIdx.x == 0) { cand[blockIdx.x * K + k] = map ? map[id] : id; val[blockIdx.x * K + k] = v; wt[0] = who; }
    }
    __syncthreads();
    if (threadIdx.x == wt[0]) head++;
    __syncthreads();
  }
}

// greedy (or SPEC_Q sampled) walk of the candidate selector, one block of 256 (= rank) per sequence
// score[c] = unary[l][c] + sum_r pred[prev][r] * hp[l][r] * succ[cand[l][c]][r]  (drafter.cu's select_kernel; the
// trained softcap is monotone and not applied). q rows at qdst[s] + l (the scheduler's layout).
__global__ void __launch_bounds__(256) k_select(const int* cand, const float* unary, const bf16* hp, const bf16* pred,
                                                const bf16* succ, const int* anchor, int steps, int* draft,
                                                const DraftSamp* sp, const int* qdst, int* qid, float* qp) {
  constexpr int K = 16, RK = 256;
  __shared__ float ph[RK], sc[K];
  const int s = blockIdx.x, r = threadIdx.x, warp = r >> 5, lane = r & 31;
  int prev_tok = anchor[s];
  for (int l = 0; l < steps; l++) {
    const int row = s * steps + l;
    const int* cd = cand + row * K;
    ph[r] = bf(pred[(size_t)prev_tok * RK + r]) * bf(hp[(size_t)row * RK + r]);
    __syncthreads();
    for (int c = warp; c < K; c += 8) {
      const bf16* sv = succ + (size_t)cd[c] * RK;
      float a = 0;
      for (int i = lane; i < RK; i += 32) a += ph[i] * bf(sv[i]);
      for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(~0u, a, o);
      if (lane == 0) sc[c] = unary[row * K + c] + a;
    }
    __syncthreads();
    if (r == 0) {
      int best = 0;
      if (sp && sp[s].temp >= 1e-5f) {
        static_assert(K == SAMPLE_QK, "draft distribution width");
        const size_t qr = (size_t)qdst[s] + l;
        best = smp::q_sample(sc, cd, sp[s], sp[s].pos + 1 + l, qp + qr * K);
        for (int c = 0; c < K; c++) qid[qr * K + c] = cd[c];
      } else {
        for (int c = 1; c < K; c++)
          if (sc[c] > sc[best]) best = c;
      }
      draft[row] = cd[best];
      sc[0] = __int_as_float(best);
    }
    __syncthreads();
    prev_tok = cd[__float_as_int(sc[0])];
    __syncthreads();
  }
}
}  // namespace df2

InkDF2::W8 InkDF2::quant(const bf16* Wt, size_t N, int K) {
  W8 w;
  if (!w8) return w;
  w.q = dalloc<uint8_t>(N * K);
  w.s = dalloc<float>(N);
  for (size_t r0 = 0; r0 < N; r0 += 32768) {
    const int n = (int)std::min<size_t>(32768, N - r0);
    inkk::w8_quant(Wt + r0 * K, n, K, w.q + r0 * K, w.s + r0, st);
  }
  CK(cudaStreamSynchronize(st));
  return w;
}

void InkDF2::lin(const bf16* A, const bf16* Wt, void* Cc, bool f32out, int M, int N, int K, const W8& w) {
  if (w.q && M <= inkk::W8_MAX && K <= 3072) inkk::w8_gemv(A, K, w.q, w.s, Cc, f32out, N, M, N, K, st);
  else if (w.q && M <= 128) inkk::skinny8(A, w.q, w.s, Cc, f32out, N, M, N, K, st);
  else if (M <= 64) inkk::skinny(A, Wt, Cc, f32out, N, M, N, K, st);
  else if (f32out) gemm_bf16_f32(A, Wt, (float*)Cc, M, N, K, st);
  else gemm_bf16(A, Wt, (bf16*)Cc, M, N, K, st);
}

void InkDF2::load(const std::string& dir, InkModel& target, int max_seqs, int max_ctx_rows, int slots) {
  tgt = &target;
  st = target.st;
  max_b = max_seqs;
  max_ctx = max_ctx_rows;
  n_slots = slots;
  w8 = env_int("DRAFT_W8", 1) != 0;
  // DF2_VOCAB (2026-11-30): 49,152 ids of data/ink_dvocab.txt's ranking by default when DF2_VMAP names that file:
  // prose acceptance equal to the full head, code +3%, prose +5%; 0 = the full head
  const char* vmap = getenv("DF2_VMAP");
  vocab = env_int("DF2_VOCAB", vmap && *vmap && access(vmap, R_OK) == 0 ? 49152 : 0);
  SafeTensors sf;
  sf.open(dir + "/model.safetensors");
  size_t wbytes = 0;
  auto b16 = [&](const std::string& n, size_t want) -> bf16* {
    const STensor& t = sf.get(n);
    if (t.dtype != "BF16" || (size_t)t.numel() != want) DIE("df2: %s: dtype %s, %ld elements (want %zu)", n.c_str(), t.dtype.c_str(), (long)t.numel(), want);
    bf16* p = dalloc<bf16>(t.numel());
    CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));  // legacy stream (CLAUDE.md: load on stream 0)
    wbytes += t.bytes;
    return p;
  };
  auto cat = [&](const std::vector<std::string>& ns, size_t want) -> bf16* {
    size_t n = 0;
    for (auto& s : ns) n += sf.get(s).numel();
    if (n != want) DIE("df2: %s...: %zu elements (want %zu)", ns[0].c_str(), n, want);
    bf16* p = dalloc<bf16>(n);
    size_t off = 0;
    for (auto& s : ns) {
      const STensor& t = sf.get(s);
      if (t.dtype != "BF16") DIE("df2: %s dtype", s.c_str());
      CK(cudaMemcpy(p + off, t.data, t.bytes, cudaMemcpyHostToDevice));
      off += t.numel();
      wbytes += t.bytes;
    }
    return p;
  };
  fc = b16("fc.weight", (size_t)D * 4 * D);
  hidden_norm = b16("hidden_norm.weight", D);
  norm = b16("norm.weight", D);
  hproj = b16("candidate_selector.hidden_projection.weight", (size_t)RANK * D);
  pred_cb = b16("candidate_selector.predecessor_codebook", (size_t)201024 * RANK);
  succ_cb = b16("candidate_selector.successor_codebook", (size_t)201024 * RANK);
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
    y.Wqkv = cat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight"}, (size_t)QKVW * D);
    y.Wo = b16(a + "o_proj.weight", (size_t)D * HQ * DH);
    y.Wgu = cat({p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, (size_t)2 * I * D);
    y.Wd = b16(p + "mlp.down_proj.weight", (size_t)D * I);
    y.q_kpa = quant(y.kp_attn, KP, D);
    y.q_kpm = quant(y.kp_mlp, KP, D);
    y.q_qkv = quant(y.Wqkv, QKVW, D);
    if (y.q_qkv.q) { y.q_kv.q = y.q_qkv.q + (size_t)HQ * DH * D; y.q_kv.s = y.q_qkv.s + HQ * DH; }
    y.q_o = quant(y.Wo, D, HQ * DH);
    y.q_gu = quant(y.Wgu, 2 * I, D);
    y.q_d = quant(y.Wd, D, I);
  }
  q_fc = quant(fc, D, 4 * D);
  if (vocab > 0) {  // compacted draft head: the first `vocab` ids of the ranking + the special tail, ascending
    const char* vm = getenv("DF2_VMAP");
    if (!vm || !*vm) DIE("df2: DF2_VOCAB=%d needs DF2_VMAP (data/ink_dvocab.txt)", vocab);
    FILE* f = fopen(vm, "r");
    if (!f) DIE("df2: cannot open DF2_VMAP %s", vm);
    std::vector<int> ids;
    char line[4096];
    while (fgets(line, sizeof line, f) && (int)ids.size() < vocab) {
      if (line[0] == '#') continue;
      for (char* t = strtok(line, " \t\n"); t && (int)ids.size() < vocab; t = strtok(nullptr, " \t\n")) ids.push_back(atoi(t));
    }
    fclose(f);
    for (int t = 199990; t < VU; t++) ids.push_back(t);
    std::sort(ids.begin(), ids.end());
    ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
    ids.erase(std::remove_if(ids.begin(), ids.end(), [](int t) { return t < 0 || t >= VU; }), ids.end());
    Vd = (int)ids.size();
    const int vp = (Vd + 63) / 64 * 64;
    int* rows = dalloc<int>(Vd);
    dmap = dalloc<int>(Vd);
    CK(cudaMemcpy(rows, ids.data(), Vd * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dmap, ids.data(), Vd * 4, cudaMemcpyHostToDevice));
    dhead = dalloc<bf16>((size_t)vp * D);
    CK(cudaMemset(dhead, 0, (size_t)vp * D * 2));
    inkk::gather_rows(target.unembed, rows, Vd, D, dhead, st);
    CK(cudaStreamSynchronize(st));
    q_dhead = quant(dhead, vp, D);
  }
  if (w8) {
    if (target.unembed8) { q_head.q = target.unembed8; q_head.s = target.su8; }
    else q_head = quant(target.unembed, VPAD, D);
  }
  const size_t ring = (size_t)NL * n_slots * RING * HKV * DH;
  RK = dalloc<bf16>(ring);
  RV = dalloc<bf16>(ring);
  CK(cudaMemset(RK, 0, ring * 2));
  CK(cudaMemset(RV, 0, ring * 2));
  const size_t B = max_b, R = B * BLK, M7 = B * (BLK - 1);
  cin = dalloc<bf16>((size_t)max_ctx * 4 * D);
  ch = dalloc<bf16>((size_t)max_ctx * D);
  cn = dalloc<bf16>((size_t)max_ctx * D);
  ckv = dalloc<bf16>((size_t)max_ctx * 2 * HKV * DH);
  x = dalloc<bf16>(R * D); h = dalloc<bf16>(R * D); h2 = dalloc<bf16>(R * D); kp = dalloc<bf16>(R * KP);
  qkv = dalloc<bf16>(R * QKVW); qb = dalloc<bf16>(R * HQ * DH); at = dalloc<bf16>(R * HQ * DH);
  ao = dalloc<bf16>(R * D); gu = dalloc<bf16>(R * 2 * I); hh = dalloc<bf16>(R * I);
  xl = dalloc<bf16>(M7 * D); hn = dalloc<bf16>(M7 * D); lg = dalloc<bf16>(M7 * VPAD); hp = dalloc<bf16>(M7 * RANK);
  d_rows = dalloc<int>(3 * (size_t)max_ctx);
  d_pos = d_rows + max_ctx;
  d_slot = d_pos + max_ctx;
  d_tok = dalloc<int>(B); d_bpos = dalloc<int>(R); d_bslot = dalloc<int>(R); d_lrows = dalloc<int>(M7);
  d_spos = dalloc<int>(B); d_sslot = dalloc<int>(B);
  d_cand = dalloc<int>(M7 * TOPK); d_unary = dalloc<float>(M7 * TOPK); d_draft = dalloc<int>(M7);
  CK(cudaMallocHost(&h_stage, sizeof(int) * (2 * R + M7 + 3 * B)));
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "df2: %s, %.2f GB of weights (%s linears), draft vocab %d ids, rings %.2f GB for %d slots; device total %.2f GB\n",
          dir.c_str(), wbytes / 1e9, w8 ? "W8" : "bf16", Vd ? Vd : VU, ring_bytes() / 1e9, n_slots, DevMem::total() / 1e9);
}

void InkDF2::copy_slot(int src, int dst) {
  const size_t b = (size_t)RING * HKV * DH * 2, per_l = (size_t)n_slots * RING * HKV * DH;
  for (int l = 0; l < NL; l++) {
    CK(cudaMemcpyAsync((char*)(RK + l * per_l) + dst * b, (char*)(RK + l * per_l) + src * b, b, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync((char*)(RV + l * per_l) + dst * b, (char*)(RV + l * per_l) + src * b, b, cudaMemcpyDeviceToDevice, st));
  }
}

void InkDF2::append_context(const int* rows, const int* pos, const int* slot, int n) {
  if (n <= 0) return;
  if (n > max_ctx) DIE("df2: %d context rows (max %d)", n, max_ctx);
  // only the newest WINDOW rows of a sequence can be attended: rows older than that are skipped
  CK(cudaMemcpyAsync(d_rows, rows, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_pos, pos, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_slot, slot, (size_t)n * 4, cudaMemcpyHostToDevice, st));
  df2::k_gather<<<n, 256, 0, st>>>(tgt->taps, d_rows, cin);
  lin(cin, fc, ch, false, n, D, 4 * D, q_fc);
  df2::k_rms<<<n, 256, 0, st>>>(ch, nullptr, hidden_norm, cn);
  const size_t per_l = (size_t)n_slots * RING * HKV * DH;
  for (int l = 0; l < NL; l++) {
    lin(cn, L[l].Wqkv + (size_t)HQ * DH * D, ckv, false, n, 2 * HKV * DH, D, L[l].q_kv);
    df2::k_qk<<<dim3(2 * HKV, gy(n)), DH, 0, st>>>(ckv, 2 * HKV * DH, 0, L[l].qn, L[l].kn, d_pos, d_slot, theta, nullptr,
                                               RK + l * per_l, RV + l * per_l);
  }
  CK(cudaStreamSynchronize(st));  // the host arrays are the caller's
}

void InkDF2::propose(const int* anchor, const int* pos, const int* slot, int B, int* out, const DraftSamp* samp,
                     const int* qdst, int* qid, float* qp) {
  if (B <= 0) return;
  if (B > max_b) DIE("df2: %d sequences > %d", B, max_b);
  const int R = B * BLK, steps = BLK - 1, M7 = B * steps;
  int *bp = h_stage, *bs = bp + R, *lr = bs + R, *an = lr + M7, *sp = an + B, *ss = sp + B;
  for (int s = 0; s < B; s++) {
    for (int j = 0; j < BLK; j++) {
      bp[s * BLK + j] = pos[s] + j;
      bs[s * BLK + j] = slot[s];
      if (j) lr[s * steps + j - 1] = s * BLK + j;
    }
    an[s] = anchor[s]; sp[s] = pos[s]; ss[s] = slot[s];
  }
  CK(cudaMemcpyAsync(d_bpos, bp, R * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_bslot, bs, R * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_lrows, lr, M7 * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_tok, an, B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_spos, sp, B * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_sslot, ss, B * 4, cudaMemcpyHostToDevice, st));
  // DF2_GRAPH (default 1 since 2026-11-30): the pass's kernels as one CUDA graph per (B, sampled) key
  static const bool prof = env_int("DF2_PROF", 0) != 0, graph = env_int("DF2_GRAPH", 1) != 0 && !prof;
  if (graph) {  // the kernels between the staged inputs and the copy-out, captured once per (B, sampled) and replayed
    const int key = B * 2 + (samp ? 1 : 0);
    auto it = graphs.find(key);
    if (it == graphs.end()) {
      cudaGraph_t g;
      CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
      forward_kernels(B, samp, qdst, qid, qp, false);
      CK(cudaStreamEndCapture(st, &g));
      cudaGraphExec_t ex;
      CK(cudaGraphInstantiate(&ex, g, 0));
      CK(cudaGraphDestroy(g));
      it = graphs.emplace(key, ex).first;
    }
    CK(cudaGraphLaunch(it->second, st));
  } else {
    forward_kernels(B, samp, qdst, qid, qp, prof);
  }
  CK(cudaMemcpyAsync(out, d_draft, (size_t)M7 * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
}

void InkDF2::forward_kernels(int B, const DraftSamp* samp, const int* qdst, int* qid, float* qp, bool prof) {
  const int R = B * BLK, steps = BLK - 1, M7 = B * steps;
  // DF2_PROF=1: per-stage GPU time of the draft pass (events between stages; printed every 200 passes)
  static cudaEvent_t ev[8];
  static double acc[7] = {};
  static long npass = 0;
  if (prof && !npass) for (auto& e : ev) CK(cudaEventCreate(&e));
  auto mark = [&](int i) { if (prof) CK(cudaEventRecord(ev[i], st)); };
  mark(0);
  df2::k_embed<<<R, 256, 0, st>>>(d_tok, tgt->embed, tgt->embed_norm, x);
  const size_t per_l = (size_t)n_slots * RING * HKV * DH;
  const dim3 cg(cdiv(D, 256), R);
  for (int l = 0; l < NL; l++) {
    const Lyr& y = L[l];
    bf16 *kr = RK + l * per_l, *vr = RV + l * per_l;
    // attention sub-block
    if (l == 0) mark(1);
    df2::k_rms<<<R, 256, 0, st>>>(x, nullptr, y.in_ln, h);
    lin(h, y.kp_attn, kp, false, R, KP, D, y.q_kpa);
    df2::k_dyn_conv<<<cg, 256, 0, st>>>(h, kp, y.base_attn, 0, nullptr, h2);
    lin(h2, y.Wqkv, qkv, false, R, QKVW, D, y.q_qkv);
    df2::k_qk<<<dim3(HQ + 2 * HKV, gy(R)), DH, 0, st>>>(qkv, QKVW, 1, y.qn, y.kn, d_bpos, d_bslot, theta, qb, kr, vr);
    if (prof) { CK(cudaEventRecord(ev[2], st)); }
    df2::k_attn<<<dim3(B, HKV), 128, 0, st>>>(qb, kr, vr, d_sslot, d_spos, at);
    if (prof) {  // attention alone, accumulated per layer
      CK(cudaEventRecord(ev[3], st)); CK(cudaEventSynchronize(ev[3]));
      float a = 0; CK(cudaEventElapsedTime(&a, ev[2], ev[3])); acc[1] += a;
    }
    lin(at, y.Wo, ao, false, R, D, HQ * DH, y.q_o);
    df2::k_dyn_conv<<<cg, 256, 0, st>>>(ao, kp, y.base_attn, 1, x, x);
    // MLP sub-block
    df2::k_rms<<<R, 256, 0, st>>>(x, nullptr, y.post_ln, h);
    lin(h, y.kp_mlp, kp, false, R, KP, D, y.q_kpm);
    df2::k_dyn_conv<<<cg, 256, 0, st>>>(h, kp, y.base_mlp, 0, nullptr, h2);
    lin(h2, y.Wgu, gu, false, R, 2 * I, D, y.q_gu);
    df2::k_silu<<<dim3(cdiv(I, 256), gy(R)), 256, 0, st>>>(gu, hh);
    lin(hh, y.Wd, ao, false, R, D, I, y.q_d);
    df2::k_dyn_conv<<<cg, 256, 0, st>>>(ao, kp, y.base_mlp, 1, x, x);
  }
  // draft rows -> final norm -> the target's head -> top 16 -> selector
  mark(4);
  df2::k_rms<<<M7, 256, 0, st>>>(x, d_lrows, norm, hn);
  if (Vd) {  // compacted head: candidates are indices into dmap
    const int vp = (Vd + 63) / 64 * 64;
    lin(hn, dhead, lg, false, M7, vp, D, q_dhead);
    mark(5);
    df2::k_top16<<<M7, 1024, 0, st>>>(lg, vp, Vd, dmap, d_cand, d_unary);
  } else {
    lin(hn, tgt->unembed, lg, false, M7, VPAD, D, q_head);
    mark(5);
    df2::k_top16<<<M7, 1024, 0, st>>>(lg, VPAD, VU, nullptr, d_cand, d_unary);
  }
  mark(6);
  lin(hn, hproj, hp, false, M7, RANK, D);
  df2::k_select<<<B, 256, 0, st>>>(d_cand, d_unary, hp, pred_cb, succ_cb, d_tok, steps, d_draft, samp, qdst, qid, qp);
  mark(7);
  if (prof) {
    CK(cudaEventSynchronize(ev[7]));
    float t[4];
    CK(cudaEventElapsedTime(&t[0], ev[1], ev[4]));  // layers (incl. attention, and the sync stalls the timing adds)
    CK(cudaEventElapsedTime(&t[1], ev[4], ev[5]));  // norm + head
    CK(cudaEventElapsedTime(&t[2], ev[5], ev[6]));  // top 16
    CK(cudaEventElapsedTime(&t[3], ev[6], ev[7]));  // hproj + selector
    acc[0] += t[0]; acc[2] += t[1]; acc[3] += t[2]; acc[4] += t[3];
    if (++npass % 200 == 0)
      fprintf(stderr, "df2 prof (%ld passes, B %d last): layers %.3f ms (attention %.3f), head %.3f, top16 %.3f, selector %.3f per pass\n",
              npass, B, acc[0] / npass, acc[1] / npass, acc[2] / npass, acc[3] / npass, acc[4] / npass);
  }
}
