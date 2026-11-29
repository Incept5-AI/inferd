// DFlash2 drafter: see drafter.h.
#include "drafter.h"

#include <cstring>

#include "safetensors.h"
#include "gemv.h"
#include "sampler_dev.cuh"

namespace {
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
template <int NT>
__device__ __forceinline__ float bmax(float v, float* red) {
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

// standard RMSNorm (x * rsqrt * w) over 5120; writes bf16 h and its fp8 per-row quantization. 256 threads x 20.
__global__ void __launch_bounds__(256) rmsnorm_std_kernel(const bf16* x, const bf16* w, bf16* h, fp8* q, float* s) {
  __shared__ float red[32];
  int r = blockIdx.x;
  const bf16* xr = x + (size_t)r * HID;
  float y[20], ss = 0;
#pragma unroll
  for (int i = 0; i < 20; i++) {
    y[i] = bf(xr[threadIdx.x + i * 256]);
    ss += y[i] * y[i];
  }
  ss = bsum<256>(ss, red);
  float inv = rsqrtf(ss / HID + 1e-6f), amax = 0;
#pragma unroll
  for (int i = 0; i < 20; i++) {
    y[i] = rbf(y[i] * inv * bf(w[threadIdx.x + i * 256]));
    amax = fmaxf(amax, fabsf(y[i]));
  }
  amax = bmax<256>(amax, red);
  float sc = fmaxf(amax, 1e-12f) / 448.f;
  if (threadIdx.x == 0 && q) s[r] = sc;
#pragma unroll
  for (int i = 0; i < 20; i++) {
    size_t o = (size_t)r * HID + threadIdx.x + i * 256;
    if (h) h[o] = __float2bfloat16(y[i]);
    if (q) q[o] = fp8(y[i] / sc);
  }
}

// gather hcap rows (row stride ld) -> fp8 per-row quant into a8 (K = ld)
__global__ void __launch_bounds__(256) gather_quant_kernel(const bf16* src, int ld, const int* rows, fp8* q, float* s) {
  __shared__ float red[32];
  const bf16* xr = src + (size_t)rows[blockIdx.x] * ld;
  float amax = 0;
  for (int i = threadIdx.x; i < ld; i += 256) amax = fmaxf(amax, fabsf(bf(xr[i])));
  amax = bmax<256>(amax, red);
  float sc = fmaxf(amax, 1e-12f) / 448.f, inv = 1.f / sc;
  if (threadIdx.x == 0) s[blockIdx.x] = sc;
  for (int i = threadIdx.x; i < ld; i += 256) q[(size_t)blockIdx.x * ld + i] = fp8(bf(xr[i]) * inv);
}

// dynamic grouped conv over a block (taps 2): out = (b0+d0)*x[r] + (pos>=1)*(b1+d1)*x[r-1]; kp row layout
// [side(2)][tap(2)][group(320)]. res != null: out = res + conv (residual add, out may alias res).
__global__ void dyn_conv_kernel(const bf16* xin, const bf16* kp, const bf16* base, int side, int block, const bf16* res,
                                bf16* out) {
  int r = blockIdx.y, c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= HID) return;
  int g = c / 16, pib = r % block;
  const bf16* d = kp + (size_t)r * 1280 + side * 640;
  float b0 = bf(base[(size_t)side * 2 * HID + c]), b1 = bf(base[(size_t)side * 2 * HID + HID + c]);
  float acc = (b0 + bf(d[g])) * bf(xin[(size_t)r * HID + c]);
  if (pib >= 1) acc += (b1 + bf(d[320 + g])) * bf(xin[(size_t)(r - 1) * HID + c]);
  float v = rbf(acc);
  if (res) v = bf(res[(size_t)r * HID + c]) + v;
  out[(size_t)r * HID + c] = __float2bfloat16(v);
}

// q/k RMSNorm (std) + neox RoPE (d=128) ; writes k/v into the ring at pos; q (if qout) to qout [rows][32][128].
// in row layout: [q(32x128) | k(8x128) | v(8x128)] when has_q, else [k | v]. grid (40 or 8 heads... , rows), 128 thr.
__global__ void __launch_bounds__(128) dqk_kernel(const bf16* in, int ld, int has_q, const bf16* qn, const bf16* kn,
                                                  const int* pos, const int* slot, int ring, float theta, bf16* qout,
                                                  bf16* kr, bf16* vr) {
  __shared__ float red[32], buf[128];
  int hh = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int Hq = 32, Hkv = 8, D = 128;
  int nq = has_q ? Hq : 0;
  const bf16* row = in + (size_t)r * ld;
  int p = pos[r], sl = slot[r];
  size_t rbase = ((size_t)sl * ring + (p % ring)) * Hkv * D;
  if (hh >= nq + Hkv) {  // v heads: plain copy
    int kh = hh - nq - Hkv;
    vr[rbase + kh * D + d] = row[nq * D + Hkv * D + kh * D + d];
    return;
  }
  bool isq = hh < nq;
  const bf16* src = isq ? row + hh * D : row + nq * D + (hh - nq) * D;
  float xv = bf(src[d]);
  float ss = bsum<128>(xv * xv, red);
  float y = rbf(xv * rsqrtf(ss / D + 1e-6f) * bf((isq ? qn : kn)[d]));
  buf[d] = y;
  __syncthreads();
  int i = d % 64;
  float inv_freq = 1.f / powf(theta, (2.f * i) / D);
  float ang = (float)p * inv_freq;
  float cs = cosf(ang), sn = sinf(ang);
  float rot = d < 64 ? -buf[d + 64] : buf[d - 64];
  float o = y * cs + rot * sn;
  if (isq) qout[((size_t)r * Hq + hh) * D + d] = __float2bfloat16(o);
  else kr[rbase + (hh - nq) * D + d] = __float2bfloat16(o);
}

// Drafter attention: grid (S, 8 kv heads), 4 warps (the 4 q heads of the group), each warp 8 block rows.
// Keys: positions [max(0, q-(W-1)), p0+block) per row (non-causal inside the block). K/V tiles of 32 in smem.
__global__ void __launch_bounds__(128) dattn_kernel(const bf16* qb, const bf16* kr, const bf16* vr, const int* bslot,
                                                    const int* bpos, int ring, int window, int block, bf16* out) {
  constexpr int Hq = 32, Hkv = 8, D = 128, KT = 32, R = 8, KS = D + 2;
  __shared__ float qs[4][R][D];
  __shared__ bf16 ks[KT][KS], vs[KT][D];
  int s = blockIdx.x, kvh = blockIdx.y, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  int qh = kvh * 4 + warp, slot = bslot[s], p0 = bpos[s];
  for (int i = threadIdx.x; i < 4 * R * D; i += 128) {
    int w = i / (R * D), r = (i / D) % R, d = i % D;
    qs[w][r][d] = bf(qb[((size_t)(s * block + r) * Hq + kvh * 4 + w) * D + d]) * rsqrtf((float)D);
  }
  int kbeg = max(0, p0 - (window - 1)), kend = p0 + block;
  float m[R], l[R], acc[R][4];
#pragma unroll
  for (int r = 0; r < R; r++) {
    m[r] = -INFINITY;
    l[r] = 0.f;
    acc[r][0] = acc[r][1] = acc[r][2] = acc[r][3] = 0.f;
  }
  for (int k0 = kbeg; k0 < kend; k0 += KT) {
    __syncthreads();
    for (int i = threadIdx.x; i < KT * D / 8; i += 128) {
      int j = i / (D / 8), c = i % (D / 8), kp = k0 + j;
      int4 kv4 = make_int4(0, 0, 0, 0), vv4 = make_int4(0, 0, 0, 0);
      if (kp < kend) {
        size_t base = (((size_t)slot * ring + kp % ring) * Hkv + kvh) * D + c * 8;
        kv4 = *(const int4*)(kr + base);
        vv4 = *(const int4*)(vr + base);
      }
      const bf16* kk = (const bf16*)&kv4;
#pragma unroll
      for (int e = 0; e < 8; e++) ks[j][c * 8 + e] = kk[e];
      *(int4*)&vs[j][c * 8] = vv4;
    }
    __syncthreads();
    int kp = k0 + lane;
    float sc[R];
#pragma unroll
    for (int r = 0; r < R; r++) sc[r] = 0.f;
    for (int d = 0; d < D; d++) {
      float kd = bf(ks[lane][d]);
#pragma unroll
      for (int r = 0; r < R; r++) sc[r] += qs[warp][r][d] * kd;
    }
#pragma unroll
    for (int r = 0; r < R; r++) {
      int qpos = p0 + (r < block ? r : 0);
      bool ok = r < block && kp < kend && kp >= max(0, qpos - (window - 1));
      float v = ok ? sc[r] : -INFINITY;
      float mx = v;
      for (int o = 16; o; o >>= 1) mx = fmaxf(mx, __shfl_xor_sync(~0u, mx, o));
      float mn = fmaxf(m[r], mx);
      float use = mn == -INFINITY ? 0.f : mn;
      float corr = expf(m[r] - use), pv = expf(v - use);
      float ps = pv;
      for (int o = 16; o; o >>= 1) ps += __shfl_xor_sync(~0u, ps, o);
      l[r] = l[r] * corr + ps;
      m[r] = mn;
      acc[r][0] *= corr;
      acc[r][1] *= corr;
      acc[r][2] *= corr;
      acc[r][3] *= corr;
      sc[r] = pv;
    }
    for (int j = 0; j < KT; j++) {
      float v0 = bf(vs[j][lane * 4]), v1 = bf(vs[j][lane * 4 + 1]), v2 = bf(vs[j][lane * 4 + 2]),
            v3 = bf(vs[j][lane * 4 + 3]);
#pragma unroll
      for (int r = 0; r < R; r++) {
        float pj = __shfl_sync(~0u, sc[r], j);
        acc[r][0] += pj * v0;
        acc[r][1] += pj * v1;
        acc[r][2] += pj * v2;
        acc[r][3] += pj * v3;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < R; r++) {
    if (r >= block) break;
    float inv = l[r] > 0.f ? 1.f / l[r] : 0.f;
    bf16* o = out + ((size_t)(s * block + r) * Hq + qh) * D + lane * 4;
    o[0] = __float2bfloat16(acc[r][0] * inv);
    o[1] = __float2bfloat16(acc[r][1] * inv);
    o[2] = __float2bfloat16(acc[r][2] * inv);
    o[3] = __float2bfloat16(acc[r][3] * inv);
  }
}

__global__ void embed_block_kernel(const int* tok, const bf16* E, bf16* x) {
  const int4* src = (const int4*)(E + (size_t)tok[blockIdx.x] * HID);
  int4* dst = (int4*)(x + (size_t)blockIdx.x * HID);
  for (int i = threadIdx.x; i < HID / 8; i += blockDim.x) dst[i] = src[i];
}

// top-16 of a logits row (bf16), 1024 threads: per-thread sorted list, then 16 rounds of block argmax.
__global__ void __launch_bounds__(1024) top16_kernel(const bf16* lg, int V, int* cand, float* val) {
  constexpr int K = 16;
  const bf16* row = lg + (size_t)blockIdx.x * V;
  float tv[K];
  int ti[K];
#pragma unroll
  for (int i = 0; i < K; i++) tv[i] = -INFINITY, ti[i] = 0;
  for (int i = threadIdx.x; i < V; i += 1024) {
    float v = bf(row[i]);
    if (v > tv[K - 1]) {
      int j = K - 1;
      while (j > 0 && tv[j - 1] < v) {
        tv[j] = tv[j - 1];
        ti[j] = ti[j - 1];
        j--;
      }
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
      float ov = __shfl_xor_sync(~0u, v, o);
      int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
      if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
    }
    if ((threadIdx.x & 31) == 0) wv[threadIdx.x >> 5] = v, wi[threadIdx.x >> 5] = id, wt[threadIdx.x >> 5] = who;
    __syncthreads();
    if (threadIdx.x < 32) {
      v = wv[threadIdx.x];
      id = wi[threadIdx.x];
      who = wt[threadIdx.x];
      for (int o = 16; o; o >>= 1) {
        float ov = __shfl_xor_sync(~0u, v, o);
        int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
        if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
      }
      if (threadIdx.x == 0) {
        cand[blockIdx.x * K + k] = id;
        val[blockIdx.x * K + k] = v;
        wt[0] = who;
      }
    }
    __syncthreads();
    if (threadIdx.x == wt[0]) head++;
    __syncthreads();
  }
}

// Greedy walk of the candidate selector, one block (256 threads = rank) per sequence.
// score[c] = unary[l][c] + sum_r pred[prev_tok][r] * hp[l][r] * succ[cand[l][c]][r]
// Sampled sequences (sp[s].temp > 0, SPEC_Q): each step samples from the candidates' scores processed with the
// request's temperature / top_k / top_p (smp::q_sample) instead of taking the best, and records q (qid / qp).
__global__ void __launch_bounds__(256) select_kernel(const int* cand, const float* unary, const bf16* hp,
                                                     const bf16* pred, const bf16* succ, const int* bonus, int steps,
                                                     int* draft, const DraftSamp* sp, int* qid, float* qp) {
  constexpr int K = 16, RK = 256;
  __shared__ float ph[RK], sc[K];
  int s = blockIdx.x, r = threadIdx.x, warp = r >> 5, lane = r & 31;
  int prev_tok = bonus[s], prev = 0;
  for (int l = 0; l < steps; l++) {
    int row = s * steps + l;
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
        best = smp::q_sample(sc, cd, sp[s], sp[s].pos + 1 + l, qp + (size_t)row * K);
        for (int c = 0; c < K; c++) qid[(size_t)row * K + c] = cd[c];
      } else {
        for (int c = 1; c < K; c++)
          if (sc[c] > sc[best]) best = c;
      }
      draft[row] = cd[best];
      sc[0] = __int_as_float(best);
    }
    __syncthreads();
    prev = __float_as_int(sc[0]);
    prev_tok = cd[prev];
    __syncthreads();
  }
  (void)prev;
}
}  // namespace

static void quant_weight(const STensor& t, Fp8W& w, cudaStream_t st, size_t row0 = 0, Fp8W* into = nullptr) {
  // bf16 [N, K] -> fp8 per-row (written at row offset row0 of `into` if given)
  int N = (int)t.shape[0], K = (int)t.shape[1];
  bf16* tmp = nullptr;
  CK(cudaMalloc(&tmp, t.bytes));
  CK(cudaMemcpy(tmp, t.data, t.bytes, cudaMemcpyHostToDevice));
  Fp8W& dst = into ? *into : w;
  if (!into) {
    dst.N = N;
    dst.K = K;
    dst.q = dalloc<fp8>((size_t)N * K);
    dst.scale = dalloc<float>(N);
  }
  k_quant_fp8(tmp, N, K, dst.q + row0 * K, dst.scale + row0, st);
  CK(cudaStreamSynchronize(st));
  CK(cudaFree(tmp));
}
static Fp8W quant_cat(SafeTensors& T, const std::vector<std::string>& names, cudaStream_t st) {
  Fp8W w;
  int K = (int)T.get(names[0]).shape[1];
  for (auto& n : names) w.N += (int)T.get(n).shape[0];
  w.K = K;
  w.q = dalloc<fp8>((size_t)w.N * K);
  w.scale = dalloc<float>(w.N);
  size_t row = 0;
  for (auto& n : names) {
    quant_weight(T.get(n), w, st, row, &w);
    row += T.get(n).shape[0];
  }
  return w;
}
static bf16* upbf(SafeTensors& T, const std::string& k) {
  auto& s = T.get(k);
  bf16* d = dalloc<bf16>(s.bytes / 2);
  CK(cudaMemcpy(d, s.data, s.bytes, cudaMemcpyHostToDevice));
  return d;
}

void Drafter::load(const std::string& dir, Model& target, int max_seqs_, int max_ctx_rows) {
  tgt = &target;
  max_seqs = max_seqs_;
  max_ctx = max_ctx_rows;
  target_layers = {5, 19, 33, 47, 61};
  block = env_int("DRAFT_BLOCK", 8);
  SafeTensors T;
  T.open(dir + "/model.safetensors");
  cudaStream_t st = 0;  // legacy stream: ordered with the cudaMemcpy uploads (non-blocking target.st is not)
  fc = quant_cat(T, {"fc.weight"}, st);
  hidden_norm = upbf(T, "hidden_norm.weight");
  norm = upbf(T, "norm.weight");
  hproj = upbf(T, "candidate_selector.hidden_projection.weight");
  pred_cb = upbf(T, "candidate_selector.predecessor_codebook");
  succ_cb = upbf(T, "candidate_selector.successor_codebook");
  for (int i = 0; i < nl; i++) {
    std::string p = "layers." + std::to_string(i) + ".";
    L ly;
    ly.in_norm = upbf(T, p + "input_layernorm.weight");
    ly.post_norm = upbf(T, p + "post_attention_layernorm.weight");
    ly.q_norm = upbf(T, p + "self_attn.q_norm.weight");
    ly.k_norm = upbf(T, p + "self_attn.k_norm.weight");
    ly.base_attn = upbf(T, p + "attention_conv.base_kernel");
    ly.base_mlp = upbf(T, p + "mlp_conv.base_kernel");
    ly.kp_attn = quant_cat(T, {p + "attention_conv.kernel_projection.weight"}, st);
    ly.kp_mlp = quant_cat(T, {p + "mlp_conv.kernel_projection.weight"}, st);
    ly.qkv = quant_cat(T, {p + "self_attn.q_proj.weight", p + "self_attn.k_proj.weight", p + "self_attn.v_proj.weight"}, st);
    ly.kv = ly.qkv;
    ly.kv.q += (size_t)Hq * D * HID;
    ly.kv.scale += Hq * D;
    ly.kv.N = 2 * Hkv * D;
    ly.o = quant_cat(T, {p + "self_attn.o_proj.weight"}, st);
    ly.gate_up = quant_cat(T, {p + "mlp.gate_proj.weight", p + "mlp.up_proj.weight"}, st);
    ly.down = quant_cat(T, {p + "mlp.down_proj.weight"}, st);
    layers.push_back(ly);
    kr.push_back(dalloc<bf16>((size_t)(target.max_slots + target.n_snap) * ring * Hkv * D));
    vr.push_back(dalloc<bf16>((size_t)(target.max_slots + target.n_snap) * ring * Hkv * D));
  }
  int BT = max_seqs * block, R = std::max(max_ctx, BT);
  cx = nullptr;
  h = dalloc<bf16>((size_t)R * HID);
  h2 = dalloc<bf16>((size_t)BT * HID);
  x = dalloc<bf16>((size_t)BT * HID);
  kp = dalloc<bf16>((size_t)BT * 1280);
  qkvb = dalloc<bf16>((size_t)R * (Hq + 2 * Hkv) * D);
  qb = dalloc<bf16>((size_t)BT * Hq * D);
  attn = dalloc<bf16>((size_t)BT * Hq * D);
  ao = dalloc<bf16>((size_t)BT * HID);
  gu = dalloc<bf16>((size_t)BT * 2 * INTER);
  xl = dalloc<bf16>((size_t)BT * HID);
  logits = dalloc<bf16>((size_t)BT * VOCAB);
  draft_vocab = env_int("DRAFT_VOCAB", 98304);  // drafts only (the target verifies all): MTP_VOCAB's rule; 248320 = no cut
  if (draft_vocab > VOCAB || draft_vocab < 1024 || draft_vocab % 512) DIE("DRAFT_VOCAB %d: a multiple of 512, 1024..%d", draft_vocab, VOCAB);
  hp = dalloc<bf16>((size_t)BT * rank);
  a8.q = dalloc<fp8>((size_t)std::max((size_t)R * 5 * HID, (size_t)BT * INTER));
  a8.scale = dalloc<float>(R);
  d_rows = dalloc<int>(R);
  d_pos = dalloc<int>(R);
  d_slot = dalloc<int>(R);
  d_tok = dalloc<int>(BT);
  d_bpos = dalloc<int>(BT);
  d_bslot = dalloc<int>(BT);
  d_lrows = dalloc<int>(BT);
  d_cand = dalloc<int>(BT * topk);
  d_unary = dalloc<float>(BT * topk);
  d_draft = dalloc<int>(BT);
  d_qid = dalloc<int>((size_t)BT * SAMPLE_QK);
  d_qp = dalloc<float>((size_t)BT * SAMPLE_QK);
  d_samp = dalloc<DraftSamp>(max_seqs);
  CK(cudaMallocHost(&h_samp, sizeof(DraftSamp) * max_seqs));
  CK(cudaMallocHost(&h_stage, sizeof(int) * (3 * R + 4 * BT + 4 * max_seqs)));
  CK(cudaEventCreateWithFlags(&stage_ev, cudaEventDisableTiming));
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "drafter loaded (block %d, ring %d); device memory now %.1f GiB\n", block, ring,
          DevMem::total() / double(1 << 30));
}

void Drafter::copy_slot(int src, int dst) {
  size_t b = (size_t)ring * Hkv * D * sizeof(bf16);
  for (int l = 0; l < nl; l++) {
    CK(cudaMemcpyAsync((uint8_t*)kr[l] + dst * b, (uint8_t*)kr[l] + src * b, b, cudaMemcpyDeviceToDevice, tgt->st));
    CK(cudaMemcpyAsync((uint8_t*)vr[l] + dst * b, (uint8_t*)vr[l] + src * b, b, cudaMemcpyDeviceToDevice, tgt->st));
  }
}

void Drafter::append_context(const int* rows, const int* pos, const int* slot, int n) {
  if (!n) return;
  if (n > max_ctx) DIE("drafter context append of %d rows > %d", n, max_ctx);
  cudaStream_t st = tgt->st;
  CK(cudaEventSynchronize(stage_ev));
  memcpy(h_stage, rows, n * 4);
  memcpy(h_stage + n, pos, n * 4);
  memcpy(h_stage + 2 * n, slot, n * 4);
  CK(cudaMemcpyAsync(d_rows, h_stage, n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_pos, h_stage + n, n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_slot, h_stage + 2 * n, n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(stage_ev, st));
  int ld = (int)target_layers.size() * HID;
  gather_quant_kernel<<<n, 256, 0, st>>>(tgt->hcap, ld, d_rows, a8.q, a8.scale);
  lin8(a8, fc, h, nullptr, n, st);
  rmsnorm_std_kernel<<<n, 256, 0, st>>>(h, hidden_norm, nullptr, a8.q, a8.scale);
  for (int l = 0; l < nl; l++) {
    lin8(a8, layers[l].kv, qkvb, nullptr, n, st);
    dqk_kernel<<<dim3(2 * Hkv, n), 128, 0, st>>>(qkvb, 2 * Hkv * D, 0, layers[l].q_norm, layers[l].k_norm, d_pos, d_slot,
                                                 ring, theta, nullptr, kr[l], vr[l]);
  }
}

void Drafter::draft(const int* slot, const int* pos, const int* bonus, int S, int* out) {
  if (!S) return;
  cudaStream_t st = tgt->st;
  int T = S * block, steps = block - 1;
  CK(cudaEventSynchronize(stage_ev));
  int* p = h_stage;
  int *tok = p, *bp = p + T, *bs = p + 2 * T, *lr = p + 3 * T, *bn = p + 4 * T, *sp = p + 4 * T + S,
      *ss = p + 4 * T + 2 * S;
  for (int s = 0; s < S; s++) {
    for (int j = 0; j < block; j++) {
      tok[s * block + j] = j == 0 ? bonus[s] : mask_id;
      bp[s * block + j] = pos[s] + j;
      bs[s * block + j] = slot[s];
      if (j) lr[s * steps + j - 1] = s * block + j;
    }
    bn[s] = bonus[s];
    sp[s] = pos[s];
    ss[s] = slot[s];
  }
  CK(cudaMemcpyAsync(d_tok, tok, T * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_bpos, bp, T * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_bslot, bs, T * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_lrows, lr, S * steps * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(d_rows, bn, S * 4, cudaMemcpyHostToDevice, st));   // bonus tokens
  CK(cudaMemcpyAsync(d_pos, sp, S * 4, cudaMemcpyHostToDevice, st));    // block start positions
  CK(cudaMemcpyAsync(d_slot, ss, S * 4, cudaMemcpyHostToDevice, st));   // slots
  q_on = (int)samp.size() == S;
  if (q_on) {  // h_samp is free: the previous draft() synchronized the stream before returning
    memcpy(h_samp, samp.data(), sizeof(DraftSamp) * S);
    CK(cudaMemcpyAsync(d_samp, h_samp, sizeof(DraftSamp) * S, cudaMemcpyHostToDevice, st));
  }
  CK(cudaEventRecord(stage_ev, st));

  embed_block_kernel<<<T, 256, 0, st>>>(d_tok, tgt->embed, x);
  const int QKVW = (Hq + 2 * Hkv) * D;
  for (int l = 0; l < nl; l++) {
    L& ly = layers[l];
    // attention sub-block
    rmsnorm_std_kernel<<<T, 256, 0, st>>>(x, ly.in_norm, h, a8.q, a8.scale);
    lin8(a8, ly.kp_attn, kp, nullptr, T, st);
    dyn_conv_kernel<<<dim3(HID / 256, T), 256, 0, st>>>(h, kp, ly.base_attn, 0, block, nullptr, h2);
    k_quant_fp8(h2, T, HID, a8.q, a8.scale, st);
    lin8(a8, ly.qkv, qkvb, nullptr, T, st);
    dqk_kernel<<<dim3(Hq + 2 * Hkv, T), 128, 0, st>>>(qkvb, QKVW, 1, ly.q_norm, ly.k_norm, d_bpos, d_bslot, ring, theta,
                                                       qb, kr[l], vr[l]);
    dattn_kernel<<<dim3(S, Hkv), 128, 0, st>>>(qb, kr[l], vr[l], d_slot, d_pos, ring, window, block, attn);
    k_quant_fp8(attn, T, Hq * D, a8.q, a8.scale, st);
    lin8(a8, ly.o, ao, nullptr, T, st);
    dyn_conv_kernel<<<dim3(HID / 256, T), 256, 0, st>>>(ao, kp, ly.base_attn, 1, block, x, x);
    // MLP sub-block
    rmsnorm_std_kernel<<<T, 256, 0, st>>>(x, ly.post_norm, h, a8.q, a8.scale);
    lin8(a8, ly.kp_mlp, kp, nullptr, T, st);
    dyn_conv_kernel<<<dim3(HID / 256, T), 256, 0, st>>>(h, kp, ly.base_mlp, 0, block, nullptr, h2);
    k_quant_fp8(h2, T, HID, a8.q, a8.scale, st);
    lin8(a8, ly.gate_up, gu, nullptr, T, st);
    k_silu_mul_fp8(gu, gu + INTER, 2 * INTER, T, a8.q, a8.scale, st);
    lin8(a8, ly.down, ao, nullptr, T, st);
    dyn_conv_kernel<<<dim3(HID / 256, T), 256, 0, st>>>(ao, kp, ly.base_mlp, 1, block, x, x);
  }
  // draft rows (1..block-1 of each block) -> final norm -> lm_head -> top16 -> selector
  int NR = S * steps;
  k_gather_rows(x, d_lrows, NR, xl, st);
  rmsnorm_std_kernel<<<NR, 256, 0, st>>>(xl, norm, h, a8.q, a8.scale);
  Fp8W lmd = tgt->lm_head;
  lmd.N = draft_vocab;  // DRAFT_VOCAB: drafts score the first N ids only (the target verifies every token)
  lin8(a8, lmd, logits, nullptr, NR, st);
  top16_kernel<<<NR, 1024, 0, st>>>(logits, draft_vocab, d_cand, d_unary);
  k_gemv_bf16(h, hproj, NR, rank, HID, hp, st);
  select_kernel<<<S, 256, 0, st>>>(d_cand, d_unary, hp, pred_cb, succ_cb, d_rows, steps, d_draft,
                                   q_on ? d_samp : nullptr, d_qid, d_qp);
  CK(cudaMemcpyAsync(out, d_draft, NR * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
}
