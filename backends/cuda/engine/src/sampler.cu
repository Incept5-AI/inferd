// Sampler kernels (sampler.h has the contract).
#include "sampler.h"
#include "sampler_dev.cuh"

#include <climits>

namespace smp {

// float -> uint32 preserving order (negatives flipped)
__device__ __forceinline__ uint32_t okey(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}
constexpr int CAND = 2048;  // shared-memory candidates

__device__ __forceinline__ float ldx(const bf16* p) { return __bfloat162float(*p); }
__device__ __forceinline__ float ldx(const float* p) { return *p; }

// 1024-thread block reductions; every thread gets the result.
__device__ float block_sum(float v, float* sh) {
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  __syncthreads();
  if ((threadIdx.x & 31) == 0) sh[threadIdx.x >> 5] = v;
  __syncthreads();
  v = sh[threadIdx.x & 31];
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  return v;
}
// max value, ties to the lower index (k_argmax's rule)
__device__ void block_argmax(float& v, int& i, float* shv, int* shi) {
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(~0u, v, o);
    int oi = __shfl_xor_sync(~0u, i, o);
    if (ov > v || (ov == v && oi < i)) v = ov, i = oi;
  }
  __syncthreads();
  if ((threadIdx.x & 31) == 0) shv[threadIdx.x >> 5] = v, shi[threadIdx.x >> 5] = i;
  __syncthreads();
  v = shv[threadIdx.x & 31], i = shi[threadIdx.x & 31];
  for (int o = 16; o; o >>= 1) {
    float ov = __shfl_xor_sync(~0u, v, o);
    int oi = __shfl_xor_sync(~0u, i, o);
    if (ov > v || (ov == v && oi < i)) v = ov, i = oi;
  }
}

template <typename T>
__global__ void __launch_bounds__(1024) sample_kernel(const T* __restrict__ lg, int ld, const SampleRow* __restrict__ rows,
                                                      const SampleFix* __restrict__ fix, const uint32_t* __restrict__ cnt,
                                                      const uint32_t* __restrict__ bits, int V, int W, int* out,
                                                      const int* __restrict__ qid, const float* __restrict__ qpr) {
  // dynamic: [W] fix mask (tokens with a fix entry), then CAND candidates (logit, token)
  extern __shared__ uint32_t dyn[];
  uint32_t* fmask = dyn;
  float* cx = (float*)(dyn + W);
  int* cidx = (int*)(cx + CAND);
  __shared__ float hist[2048];
  __shared__ float shv[32];
  __shared__ int shi[32];
  __shared__ uint32_t s_prefix;
  __shared__ float s_above, s_target, s_tot;
  __shared__ int s_bin, s_nc, s_cnt;
  const int tid = threadIdx.x;
  const SampleRow R = rows[blockIdx.x];
  const T* row = lg + (size_t)R.lrow * ld;
  const int n = R.vlim > 0 && R.vlim < V ? R.vlim : V;
  const bool pen = R.slot >= 0;
  const uint32_t* c_ = pen ? cnt + (size_t)R.slot * V : nullptr;
  const uint32_t* b_ = pen ? bits + (size_t)R.slot * W : nullptr;
  const SampleFix* F = fix + R.fix0;
  // a sampled draft: its distribution q over SAMPLE_QK candidates
  __shared__ int s_qid[SAMPLE_QK];
  __shared__ float s_qp[SAMPLE_QK];
  const bool hq = R.qrow >= 0 && R.draft >= 0 && qid;
  if (hq && tid < SAMPLE_QK) s_qid[tid] = qid[(size_t)R.qrow * SAMPLE_QK + tid], s_qp[tid] = qpr[(size_t)R.qrow * SAMPLE_QK + tid];
  if (R.nfix) {
    for (int w = tid; w < W; w += 1024) fmask[w] = 0;
    __syncthreads();
    for (int f = tid; f < R.nfix; f += 1024)
      if (F[f].tok >= 0 && F[f].tok < V) atomicOr(&fmask[F[f].tok >> 5], 1u << (F[f].tok & 31));
    __syncthreads();
  }
  // the processed logit of token i: logit_bias and bans, then the penalties (vLLM's order)
  auto proc = [&](int i) -> float {
    float x = ldx(row + i);
    int c = 0;
    bool seen = false;
    if (pen) {
      c = (int)c_[i];
      seen = c > 0 || (R.rep != 1.f && ((b_[i >> 5] >> (i & 31)) & 1u));
    }
    if (R.nfix && ((fmask[i >> 5] >> (i & 31)) & 1u)) {
      int lo = 0, hi = R.nfix - 1;
      while (lo < hi) {
        int mid = (lo + hi) >> 1;
        if (F[mid].tok < i) lo = mid + 1;
        else hi = mid;
      }
      const SampleFix f = F[lo];
      if (f.ban) return -INFINITY;
      x += f.bias;
      c += f.extra;
      seen = seen || f.extra > 0;
    }
    if (pen) {
      if (seen && R.rep != 1.f) x = x > 0.f ? x / R.rep : x * R.rep;
      x -= R.freq * (float)c + (c > 0 ? R.pres : 0.f);
    }
    return x;
  };
  // Element sources: the whole vocabulary (proc per token), or the candidates compacted into shared memory.
  int nc = -1;  // -1: the vocabulary; else candidates cidx/cx[0..nc)
  auto visit = [&](auto&& f) {
    if (nc >= 0)
      for (int c = tid; c < nc; c += 1024) f(cidx[c], cx[c]);
    else
      for (int i = tid; i < n; i += 1024) f(i, proc(i));
  };
  const bool use_k = R.top_k > 0 && R.top_k < n, greedy = R.temp < 1e-5f;
  // pass 1: max (greedy rows end here) + for top_k a count histogram over the logits' order-preserving bits
  if (use_k && !greedy)
    for (int b = tid; b < 2048; b += 1024) hist[b] = 0.f;
  __syncthreads();
  float xmax = -INFINITY;
  int amax = INT_MAX;
  for (int i = tid; i < n; i += 1024) {
    const float x = proc(i);
    if (x > xmax) xmax = x, amax = i;
    if (use_k && !greedy) {  // most tokens share a few bins: one atomic per distinct bin per warp
      const int bin = x > -INFINITY ? (int)(okey(x) >> 21) : -1;
      const unsigned grp = __match_any_sync(__activemask(), bin);
      if (bin >= 0 && (threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&hist[bin], (float)__popc(grp));
    }
  }
  block_argmax(xmax, amax, shv, shi);
  if (greedy || !(xmax > -INFINITY)) {
    if (tid == 0) out[R.lrow] = amax == INT_MAX ? 0 : amax;
    return;
  }
  const float invT = 1.f / R.temp;
  auto prob = [&](float x) { return __expf((x - xmax) * invT); };  // <= 1, the top token is 1
  uint32_t fb = 1u;  // p == 0 never qualifies
  if (R.min_p > 0.f) fb = max(fb, __float_as_uint(R.min_p));
  float tot_all = -1.f;  // top_p's reference mass when the candidates are a top slice by p (else computed in select)
  // Compaction: tokens that can survive top_k (key bin at or above the k-th largest's), or top_p (p bin at or above the
  // boundary bin of the mass), into shared memory when they fit; otherwise the radix select runs over the vocabulary.
  if (use_k) {
    if (tid == 0) {
      float acc = 0.f;
      int b = 2047;
      for (; b > 0; b--) {
        acc += hist[b];
        if (acc >= (float)R.top_k) break;
      }
      s_bin = b, s_nc = (int)acc, s_cnt = 0;
    }
    __syncthreads();
    if (s_nc <= CAND) {
      const uint32_t kb = (uint32_t)s_bin;
      for (int i = tid; i < n; i += 1024) {
        const float x = proc(i);
        if (x > -INFINITY && (okey(x) >> 21) >= kb && __float_as_uint(prob(x)) >= fb) {
          const int c = atomicAdd(&s_cnt, 1);
          if (c < CAND) cx[c] = x, cidx[c] = i;
        }
      }
      __syncthreads();
      nc = min(s_cnt, CAND);
    }
  } else if (R.top_p < 1.f) {
    for (int b = tid; b < 2048; b += 1024) hist[b] = 0.f;  // [0, 1024) mass, [1024, 2048) count
    __syncthreads();
    for (int i = tid; i < n; i += 1024) {
      const float p = prob(proc(i));
      const uint32_t b = __float_as_uint(p);
      const int bin = b < fb ? -1 : (int)(b >> 20);
      const unsigned grp = __match_any_sync(__activemask(), bin);
      if (bin >= 0) atomicAdd(&hist[bin], p);
      if (bin >= 0 && (threadIdx.x & 31) == __ffs(grp) - 1) atomicAdd(&hist[1024 + bin], (float)__popc(grp));
    }
    __syncthreads();
    if (tid == 0) {
      float tot = 0.f;
      for (int b = 0; b < 1024; b++) tot += hist[b];
      const float target = R.top_p * tot;
      float acc = 0.f, cntc = 0.f;
      int b = 1023;
      for (; b > 0; b--) {
        acc += hist[b], cntc += hist[1024 + b];
        if (acc >= target) break;
      }
      s_bin = b, s_nc = (int)cntc, s_cnt = 0, s_tot = tot;
    }
    __syncthreads();
    if (s_nc <= CAND) {
      const uint32_t pb = (uint32_t)s_bin;
      for (int i = tid; i < n; i += 1024) {
        const float x = proc(i);
        const uint32_t b = __float_as_uint(prob(x));
        if (b >= fb && (b >> 20) >= pb) {
          const int c = atomicAdd(&s_cnt, 1);
          if (c < CAND) cx[c] = x, cidx[c] = i;
        }
      }
      __syncthreads();
      nc = min(s_cnt, CAND);
      tot_all = s_tot;
    }
  }
  // Exact threshold: largest t (float bits of p) with metric(p >= t) >= target: count (top_k) or mass (top_p, relative
  // to the mass above fb); three levels of 1024 bins over bits 29..20, 19..10, 9..0 (ties at t are kept)
  auto select = [&](bool mass, float target, uint32_t fb, float tot_given) -> uint32_t {
    uint32_t prefix = 0;
    for (int lvl = 0; lvl < 3; lvl++) {
      const int shift = 20 - 10 * lvl;
      hist[tid] = 0.f;
      __syncthreads();
      visit([&](int, float x) {
        const float p = prob(x);
        const uint32_t b = __float_as_uint(p);
        if (b < fb || (lvl && (b >> (shift + 10)) != prefix)) return;
        atomicAdd(&hist[(b >> shift) & 1023], mass ? p : 1.f);
      });
      __syncthreads();
      if (tid == 0) {
        if (lvl == 0) {
          s_above = 0.f;
          if (mass) {
            float tot = tot_given;
            if (tot < 0.f) {
              tot = 0.f;
              for (int b = 0; b < 1024; b++) tot += hist[b];
            }
            s_target = target * tot;
          } else {
            s_target = target;
          }
        }
        float acc = s_above;
        int chosen = -1, lastnz = -1;
        for (int b = 1023; b >= 0; b--) {
          const float h = hist[b];
          if (h == 0.f) continue;
          lastnz = b;
          if (acc + h >= s_target) {
            chosen = b;
            break;
          }
          acc += h;
        }
        if (chosen < 0) {  // rounding left the target out of reach: keep everything
          chosen = lastnz < 0 ? 0 : lastnz;
          if (lastnz >= 0) acc -= hist[lastnz];
        }
        s_prefix = lvl ? (prefix << 10) | (uint32_t)chosen : (uint32_t)chosen;
        s_above = acc;
      }
      __syncthreads();
      prefix = s_prefix;
      __syncthreads();
    }
    return prefix;
  };
  if (use_k) fb = max(fb, select(false, (float)R.top_k, fb, -1.f));
  if (R.top_p < 1.f) fb = max(fb, select(true, R.top_p, fb, use_k ? -1.f : tot_all));
  // final pass: kept mass, the draft's p, Gumbel-max over the kept tokens other than the draft
  float M = 0.f, pd = 0.f, bs = -INFINITY;
  int bi = INT_MAX;
  visit([&](int i, float x) {
    const float p = prob(x);
    if (__float_as_uint(p) < fb) return;
    M += p;
    if (i == R.draft) {
      pd = p;
      return;
    }
    if (hq) return;  // sampled draft: the residual needs M first (below)
    const uint4 r = philox(R.k0, R.k1, make_uint4((uint32_t)i, R.pos, 0u, 0u));
    const float s = (x - xmax) * invT + gumbel(r.x);
    if (s > bs) bs = s, bi = i;
  });
  M = block_sum(M, shv);
  __syncthreads();
  pd = block_sum(pd, shv);
  float qd = 1.f;  // q(draft): 1 for a deterministic draft
  if (hq) {
    // residual max(p - q, 0) over the kept tokens, in the unnormalized scale of p (p - q M); the draft is excluded
    // (its residual is 0 whenever it can be rejected). Tokens outside q's support keep log p exactly as above.
    qd = 0.f;
    for (int c = 0; c < SAMPLE_QK; c++)
      if (s_qid[c] == R.draft) qd = s_qp[c];
    if (!(qd > 0.f)) qd = 1.f;  // never expected: the draft was sampled from q
    visit([&](int i, float x) {
      const float p = prob(x);
      if (__float_as_uint(p) < fb || i == R.draft) return;
      float lw = (x - xmax) * invT;
#pragma unroll
      for (int c = 0; c < SAMPLE_QK; c++)
        if (s_qid[c] == i) {
          const float w = p - s_qp[c] * M;
          if (!(w > 0.f)) return;
          lw = logf(w);
        }
      const uint4 r = philox(R.k0, R.k1, make_uint4((uint32_t)i, R.pos, 0u, 0u));
      const float s = lw + gumbel(r.x);
      if (s > bs) bs = s, bi = i;
    });
  }
  block_argmax(bs, bi, shv, shi);
  if (tid == 0) {
    int o = bi;
    if (R.draft >= 0 && pd > 0.f) {
      const uint4 r = philox(R.k0, R.k1, make_uint4(0xFFFFFFFFu, R.pos, 1u, 0u));
      if (u01(r.x) * qd * M < pd) o = R.draft;
    }
    if (o == INT_MAX) o = R.draft >= 0 && !hq ? R.draft : (amax == INT_MAX ? 0 : amax);
    out[R.lrow] = o;
  }
}

// Sampler::draft_sample: one 1024-thread block per row; top SAMPLE_QK by per-thread sorted lists + block argmax rounds.
__global__ void __launch_bounds__(1024) draft_kernel(const bf16* __restrict__ lg, int ld, int V,
                                                     const DraftSamp* __restrict__ sp, const int* __restrict__ dst,
                                                     int* am, int* qid, float* qp) {
  constexpr int K = SAMPLE_QK;
  const int row = blockIdx.x, d = dst[row];
  if (d < 0 || !(sp[row].temp >= 1e-5f)) return;
  const bf16* x = lg + (size_t)row * ld;
  float tv[K];
  int ti[K];
#pragma unroll
  for (int i = 0; i < K; i++) tv[i] = -INFINITY, ti[i] = 0x7fffffff;
  for (int i = threadIdx.x; i < V; i += 1024) {
    const float v = __bfloat162float(x[i]);
    if (v > tv[K - 1]) {
      int j = K - 1;
      while (j > 0 && tv[j - 1] < v) tv[j] = tv[j - 1], ti[j] = ti[j - 1], j--;
      tv[j] = v, ti[j] = i;
    }
  }
  __shared__ float wv[32], s_sc[K];
  __shared__ int wi[32], wt[32], s_id[K];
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
      v = wv[threadIdx.x], id = wi[threadIdx.x], who = wt[threadIdx.x];
      for (int o = 16; o; o >>= 1) {
        const float ov = __shfl_xor_sync(~0u, v, o);
        const int oi = __shfl_xor_sync(~0u, id, o), ow = __shfl_xor_sync(~0u, who, o);
        if (ov > v || (ov == v && oi < id)) v = ov, id = oi, who = ow;
      }
      if (threadIdx.x == 0) {
        s_sc[k] = v, s_id[k] = id < V ? id : 0;  // fewer than K finite logits never happens (V >= 1024)
        if (id >= V) s_sc[k] = -INFINITY;
        wt[0] = who;
      }
    }
    __syncthreads();
    if (threadIdx.x == wt[0]) head++;
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const DraftSamp P = sp[row];
    const int c = q_sample(s_sc, s_id, P, P.pos + 1, qp + (size_t)d * K);
    for (int j = 0; j < K; j++) qid[(size_t)d * K + j] = s_id[j];
    am[row] = s_id[c];
  }
}

__global__ void add_counts_kernel(uint32_t* cnt, const int* p, int n, int V) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int slot = p[2 * k], tok = p[2 * k + 1];
  if (tok >= 0 && tok < V) atomicAdd(&cnt[(size_t)slot * V + tok], 1u);
}
__global__ void set_bits_kernel(uint32_t* bits, const int* toks, int n, int V) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int t = toks[k];
  if (t >= 0 && t < V) atomicOr(&bits[t >> 5], 1u << (t & 31));
}

}  // namespace smp

void Sampler::init(int max_slots, int V, cudaStream_t st) {
  max_slots_ = max_slots, V_ = V, W_ = cdiv(V, 32), st_ = st;
}

void Sampler::ensure_state() {
  if (cnt_) return;
  cnt_ = dalloc<uint32_t>((size_t)max_slots_ * V_);
  bits_ = dalloc<uint32_t>((size_t)max_slots_ * W_);
  fprintf(stderr, "sampler: penalty state %.1f MiB (first request with penalties)\n",
          ((size_t)max_slots_ * (V_ + W_) * 4) / 1048576.0);
}

void Sampler::reset_slot(int slot, const int* prompt, int n) {
  ensure_state();
  // counts queued for this slot belong to the request that left it
  size_t w = 0;
  for (size_t k = 0; k + 1 < pend_.size(); k += 2)
    if (pend_[k] != slot) pend_[w++] = pend_[k], pend_[w++] = pend_[k + 1];
  pend_.resize(w);
  CK(cudaMemsetAsync(cnt_ + (size_t)slot * V_, 0, (size_t)V_ * 4, st_));
  CK(cudaMemsetAsync(bits_ + (size_t)slot * W_, 0, (size_t)W_ * 4, st_));
  if (n <= 0) return;
  if (n > cap_prompt_) {
    if (d_prompt_) CK(cudaFree(d_prompt_));
    cap_prompt_ = std::max(n, 2 * cap_prompt_);
    d_prompt_ = dalloc<int>(cap_prompt_);
  }
  // pageable source: the call returns once the data is staged, so `prompt` may change afterwards
  CK(cudaMemcpyAsync(d_prompt_, prompt, (size_t)n * 4, cudaMemcpyHostToDevice, st_));
  smp::set_bits_kernel<<<cdiv(n, 256), 256, 0, st_>>>(bits_ + (size_t)slot * W_, d_prompt_, n, V_);
}

template <typename T>
static void grow_pinned(T*& h, T*& d, int& cap, int n) {
  if (n <= cap) return;
  if (h) {
    CK(cudaFreeHost(h));
    CK(cudaFree(d));
  }
  cap = std::max(n, 2 * cap);
  CK(cudaMallocHost(&h, (size_t)cap * sizeof(T)));
  d = dalloc<T>(cap);
}

void Sampler::run(const void* logits, bool f32, int ld, const std::vector<SampleRow>& rows,
                  const std::vector<SampleFix>& fix, int* d_out, const int* qid, const float* qp) {
  if (!pend_.empty() && cnt_) {
    const int np = (int)pend_.size() / 2;
    grow_pinned(h_pend_, d_pend_, cap_pend_, 2 * np);
    memcpy(h_pend_, pend_.data(), (size_t)2 * np * 4);
    CK(cudaMemcpyAsync(d_pend_, h_pend_, (size_t)2 * np * 4, cudaMemcpyHostToDevice, st_));
    smp::add_counts_kernel<<<cdiv(np, 256), 256, 0, st_>>>(cnt_, d_pend_, np, V_);
  }
  pend_.clear();
  if (rows.empty()) return;
  const int nr = (int)rows.size(), nf = (int)fix.size();
  grow_pinned(h_rows_, d_rows_, cap_rows_, nr);
  memcpy(h_rows_, rows.data(), (size_t)nr * sizeof(SampleRow));
  CK(cudaMemcpyAsync(d_rows_, h_rows_, (size_t)nr * sizeof(SampleRow), cudaMemcpyHostToDevice, st_));
  grow_pinned(h_fix_, d_fix_, cap_fix_, std::max(nf, 1));
  if (nf) {
    memcpy(h_fix_, fix.data(), (size_t)nf * sizeof(SampleFix));
    CK(cudaMemcpyAsync(d_fix_, h_fix_, (size_t)nf * sizeof(SampleFix), cudaMemcpyHostToDevice, st_));
  }
  const size_t smem = (size_t)W_ * 4 + (size_t)smp::CAND * 8;
  static bool attr = false;
  if (!attr) {
    CK(cudaFuncSetAttribute(smp::sample_kernel<float>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    CK(cudaFuncSetAttribute(smp::sample_kernel<bf16>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    attr = true;
  }
  if (f32)
    smp::sample_kernel<float><<<nr, 1024, smem, st_>>>((const float*)logits, ld, d_rows_, d_fix_, cnt_, bits_, V_, W_, d_out, qid, qp);
  else
    smp::sample_kernel<bf16><<<nr, 1024, smem, st_>>>((const bf16*)logits, ld, d_rows_, d_fix_, cnt_, bits_, V_, W_, d_out, qid, qp);
  CK(cudaGetLastError());
}

void Sampler::draft_sample(const bf16* logits, int ld, int V, int M, const DraftSamp* sp, const int* dst, int* am,
                           int* qid, float* qp, cudaStream_t st) {
  if (M <= 0) return;
  smp::draft_kernel<<<M, 1024, 0, st>>>(logits, ld, V, sp, dst, am, qid, qp);
  CK(cudaGetLastError());
}
