// Muse Glimmer 1.5 on GB10: kernels, loading and the step (see gl_model.h; lane glimspark, results/glimspark-2026-12-20).
#include "gl_model.h"

#include <climits>
#include <cstring>
#include <fstream>
#include <memory>
#include <sstream>

#include <cuda_fp8.h>

#include "gemv.h"
#include "json.h"
#include "safetensors.h"

using namespace gl;

namespace {
__device__ __forceinline__ float b2f(bf16 x) { return __bfloat162float(x); }
__device__ __forceinline__ bf16 f2b(float x) { return __float2bfloat16(x); }
__device__ __forceinline__ float e4m3_f(uint32_t b) {
  return __half2float(__half(__nv_cvt_fp8_to_halfraw((__nv_fp8_storage_t)b, __NV_E4M3)));
}
__constant__ float c_e2m1[16] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f, -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f};

// block sum over blockDim.x threads (a multiple of 32, <= 1024), every thread gets the total
__device__ float bsum(float v, float* red) {
#pragma unroll
  for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(~0u, v, o);
  const int w = threadIdx.x >> 5, nw = blockDim.x >> 5;
  __syncthreads();
  if ((threadIdx.x & 31) == 0) red[w] = v;
  __syncthreads();
  float t = 0;
  for (int i = 0; i < nw; i++) t += red[i];  // in order: the same total in every thread
  return t;
}

__device__ __forceinline__ size_t kvrow(const glk::KvMap& m, int sq, int slot, int key) {
  if (m.bt) return (size_t)m.bt[(size_t)sq * m.mp + key / KPAGE] * KPAGE + key % KPAGE;
  if (key >= m.thr[sq]) return m.scr0 + (size_t)(m.srow0[sq] + key - m.thr[sq]);
  return (size_t)slot * m.cap + key % m.cap;
}

// embedding rows: NVFP4 lookup (e2m1 x e4m3 x alpha), then the scaleless RMS norm (embed_norm); image rows take their
// input embedding as given (the front end's projected features: mlx_vlm merges them after embed_norm). X f32 [T][D].
__global__ void __launch_bounds__(256) k_embed(const int* tok, const uint8_t* q, const uint8_t* s, float alpha, float* X,
                                               const bf16* img, const int* imgrow, int nimg) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  for (int i = 0; i < nimg; i++)
    if (imgrow[i] == t) {
      for (int d = threadIdx.x; d < D; d += 256) X[(size_t)t * D + d] = b2f(img[(size_t)i * D + d]);
      return;
    }
  const size_t r = (size_t)tok[t];
  float v[26], ss = 0;  // D / 256 = 26
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    const uint8_t b = q[r * (D / 2) + d / 2];
    v[j] = c_e2m1[d & 1 ? b >> 4 : b & 15] * e4m3_f(s[r * (D / 16) + d / 16]) * alpha;
    ss += v[j] * v[j];
  }
  const float inv = rsqrtf(bsum(ss, red) / D + EPS);
#pragma unroll
  for (int j = 0; j < 26; j++) X[(size_t)t * D + threadIdx.x + j * 256] = v[j] * inv;
}

// Y = bf16(rmsnorm(X) * (1 + w))   (X f32 [T][D])
__global__ void __launch_bounds__(256) k_cnorm(const float* X, const bf16* w, bf16* Y, float eps) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  const float* x = X + (size_t)t * D;
  float v[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { v[j] = x[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + eps);
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    Y[(size_t)t * D + d] = f2b(v[j] * inv * (1.f + b2f(w[d])));
  }
}
// X += rmsnorm(U) (1 + w1) (eps1); then (w2) Y = bf16(rmsnorm(X) (1 + w2)) (eps2)   (U bf16 [T][D])
__global__ void __launch_bounds__(256) k_sandwich(float* X, const bf16* U, const bf16* w1, float eps1, const bf16* w2,
                                                  float eps2, bf16* Y) {
  __shared__ float red[32];
  const int t = blockIdx.x;
  float u[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { u[j] = b2f(U[(size_t)t * D + threadIdx.x + j * 256]); ss += u[j] * u[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + eps1);
  float ss2 = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    const float x = X[(size_t)t * D + d] + u[j] * inv * (1.f + b2f(w1[d]));
    X[(size_t)t * D + d] = x;
    u[j] = x;
    ss2 += x * x;
  }
  if (!w2) return;
  const float inv2 = rsqrtf(bsum(ss2, red) / D + eps2);
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    Y[(size_t)t * D + d] = f2b(u[j] * inv2 * (1.f + b2f(w2[d])));
  }
}
// the final norm (plain weight) of the logit rows: Y[i] = bf16(rmsnorm(X[rows[i]]) * w)
__global__ void __launch_bounds__(256) k_fnorm(const float* X, const int* rows, const bf16* w, bf16* Y) {
  __shared__ float red[32];
  const int i = blockIdx.x;
  const float* x = X + (size_t)rows[i] * D;
  float v[26], ss = 0;
#pragma unroll
  for (int j = 0; j < 26; j++) { v[j] = x[threadIdx.x + j * 256]; ss += v[j] * v[j]; }
  const float inv = rsqrtf(bsum(ss, red) / D + EPS);
#pragma unroll
  for (int j = 0; j < 26; j++) {
    const int d = threadIdx.x + j * 256;
    Y[(size_t)i * D + d] = f2b(v[j] * inv * b2f(w[d]));
  }
}
// drafter taps: bf16 copies of the residual rows (P2)
__global__ void k_tap(const float* X, bf16* taps, int j) {
  const int t = blockIdx.x;
  for (int d = threadIdx.x; d < D; d += blockDim.x) taps[((size_t)t * NTAP + j) * D + d] = f2b(X[(size_t)t * D + d]);
}

// q / k / v of a row: grid (T, H + 2 HKV), 128 threads (one per dim). q: scaleless RMS norm x QK_SCALE, RoPE on sliding
// layers -> Q f32 [T][H][DH]; k: norm, RoPE -> cache (bf16); v -> cache (bf16).
__global__ void __launch_bounds__(128) k_qkv(const bf16* G, const int* rpos, const int* rseq, const int* sslot, float* Q,
                                             uint8_t* kc, uint8_t* vc, glk::KvMap km, int rope) {
  __shared__ float red[32], xs[DH];
  const int t = blockIdx.x, j = blockIdx.y, d = threadIdx.x;
  const int sq = rseq[t], pos = rpos[t];
  const bool isq = j < H, isk = j >= H && j < H + HKV;
  const int col = isq ? j * DH : isk ? QC + (j - H) * DH : QC + KVC + (j - H - HKV) * DH;
  float x = b2f(G[(size_t)t * NQKV + col + d]);
  if (isq || isk) {
    const float inv = rsqrtf(bsum(x * x, red) / DH + EPS);
    x = x * inv;
    if (isq) x *= QK_SCALE;
    if (rope) {
      xs[d] = x;
      __syncthreads();
      const int i = d & 63;
      const float f = 1.f / powf(THETA, (float)(2 * i) / (float)DH);
      float sn, cs;
      sincosf((float)pos * f, &sn, &cs);
      x = d < 64 ? xs[i] * cs - xs[i + 64] * sn : xs[i + 64] * cs + xs[i] * sn;
    }
  }
  if (isq) {
    Q[((size_t)t * H + j) * DH + d] = x;
    return;
  }
  const int kh = isk ? j - H : j - H - HKV;
  const size_t at = (kvrow(km, sq, sslot[sq], pos) * HKV + kh) * DH + d;
  ((bf16*)(isk ? kc : vc))[at] = f2b(x);
}

// Attention of a tile of up to TR rows of one sequence against one KV head: grid (tiles, HKV), TR x 16 heads x 4 lanes.
// Each query vector (row, head) is held by 4 lanes (32 dims each); keys stream through shared memory 32 at a time;
// online softmax in fp32. The output is gated: ob = bf16(attn * sigmoid(gate)). tiles: [first row, rows] pairs.
constexpr int KT = 32, GQ = H / HKV;  // 16
template <int TR>
__global__ void __launch_bounds__(TR * GQ * 4) k_attn(const float* Q, const bf16* G, const uint8_t* kc, const uint8_t* vc,
                                                      glk::KvMap km, int window, const int* tiles, const int* rpos,
                                                      const int* rseq, const int* sslot, bf16* ob) {
  __shared__ __align__(16) bf16 Ks[KT][DH], Vs[KT][DH];
  const int tile = blockIdx.x, kh = blockIdx.y, r0 = tiles[2 * tile], nr = tiles[2 * tile + 1];
  const int tid = threadIdx.x, pr = tid >> 2, sub = tid & 3, ri = pr / GQ, h = kh * GQ + pr % GQ;
  const bool live = ri < nr;
  const int row = r0 + (live ? ri : 0), sq = rseq[r0], slot = sslot[sq];
  const int p = rpos[row], p0 = rpos[r0], pl = rpos[r0 + nr - 1];
  const int lo = window ? max(0, p0 - (window - 1)) : 0, hi = pl;
  const int mylo = window ? max(0, p - (window - 1)) : 0;
  float q[32], acc[32];
  const float sc = rsqrtf((float)DH);
#pragma unroll
  for (int i = 0; i < 32; i++) { q[i] = Q[((size_t)row * H + h) * DH + sub * 32 + i] * sc; acc[i] = 0.f; }
  float m = -INFINITY, l = 0.f;
  const int nthr = TR * GQ * 4;
  for (int k0 = lo; k0 <= hi; k0 += KT) {
    __syncthreads();
    for (int c = tid; c < KT * (DH / 8) * 2; c += nthr) {  // 16-byte chunks of K then V rows
      const int which = c / (KT * DH / 8), cc = c % (KT * DH / 8), kk = cc / (DH / 8), ch = cc % (DH / 8);
      const int key = min(k0 + kk, hi);
      const uint4* src = (const uint4*)((which ? vc : kc) + ((kvrow(km, sq, slot, key) * HKV + kh) * DH + ch * 8) * 2);
      ((uint4*)(which ? &Vs[kk][0] : &Ks[kk][0]))[ch] = *src;
    }
    __syncthreads();
    const int nk = min(KT, hi - k0 + 1);
    for (int kk = 0; kk < nk; kk++) {
      const int key = k0 + kk;
      float s = 0.f;
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 kv = __bfloat1622float2(*(const __nv_bfloat162*)&Ks[kk][sub * 32 + i]);
        s = fmaf(q[i], kv.x, s);
        s = fmaf(q[i + 1], kv.y, s);
      }
      s += __shfl_xor_sync(~0u, s, 1);
      s += __shfl_xor_sync(~0u, s, 2);
      if (!live || key > p || key < mylo) continue;  // the 4 lanes of a query agree
      const float mn = fmaxf(m, s), c = __expf(m - mn), e = __expf(s - mn);
      l = l * c + e;
#pragma unroll
      for (int i = 0; i < 32; i += 2) {
        const float2 vv = __bfloat1622float2(*(const __nv_bfloat162*)&Vs[kk][sub * 32 + i]);
        acc[i] = fmaf(e, vv.x, acc[i] * c);
        acc[i + 1] = fmaf(e, vv.y, acc[i + 1] * c);
      }
      m = mn;
    }
  }
  if (!live) return;
  const float il = 1.f / l;
  const bf16* g = G + (size_t)row * NQKV + QC + 2 * KVC + h * DH + sub * 32;
  bf16* o = ob + (size_t)row * QC + h * DH + sub * 32;
#pragma unroll
  for (int i = 0; i < 32; i++) {
    const float gt = b2f(g[i]);
    o[i] = f2b(acc[i] * il * (1.f / (1.f + __expf(-gt))));
  }
}

// a long chunk's newest WIN - 1 rows: step scratch -> the slot's ring (after the attention that read the older rows)
__global__ void __launch_bounds__(128) k_ring_store(uint8_t* cache, glk::KvMap km, const int* rseq, const int* rpos,
                                                    const int* sslot) {
  const int r = blockIdx.x, sq = rseq[r], pos = rpos[r], thr = km.thr[sq];
  if (pos < thr) return;
  const int n = km.srow0[sq + 1] - km.srow0[sq];
  if (pos < thr + n - (WIN - 1)) return;
  const int rowb = KVC * 2;
  const uint4* a = (const uint4*)(cache + (km.scr0 + (size_t)r) * rowb);
  uint4* b = (uint4*)(cache + ((size_t)sslot[sq] * km.cap + pos % km.cap) * rowb);
  for (int i = threadIdx.x; i < rowb / 16; i += 128) b[i] = a[i];
}
// sliding K/V rows [lo, lo + n) of one slot, all sliding layers: ring -> ring (possibly of another capacity)
__global__ void __launch_bounds__(128) k_ring_copy(const uint8_t* src, size_t s_app, int s_cap, int s_slot, uint8_t* dst,
                                                   size_t d_app, int d_cap, int d_slot, int lo) {
  const int pos = lo + blockIdx.x, rowb = KVC * 2;
  const uint4* a = (const uint4*)(src + blockIdx.y * s_app + ((size_t)s_slot * s_cap + pos % s_cap) * rowb);
  uint4* b = (uint4*)(dst + blockIdx.y * d_app + ((size_t)d_slot * d_cap + pos % d_cap) * rowb);
  for (int i = threadIdx.x; i < rowb / 16; i += 128) b[i] = a[i];
}
// SwiGLU: GU bf16 [T][2I] (gate | up) -> Hh bf16 [T][I]
__global__ void k_swiglu(const bf16* GU, bf16* Hh, int T) {
  const size_t n = (size_t)T * I;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t t = i / I, c = i % I;
    const float g = b2f(GU[t * 2 * I + c]), u = b2f(GU[t * 2 * I + I + c]);
    Hh[i] = f2b(g / (1.f + __expf(-g)) * u);
  }
}
// logits: bf16 head output (x output_multiplier already in alpha) -> softcapped f32 [rows][VPAD]
__global__ void k_cap(const bf16* Lb, float* out, int rows) {
  const size_t n = (size_t)rows * VOC;
  for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
    const size_t r = i / VOC, c = i % VOC;
    out[r * VPAD + c] = CAP * tanhf(b2f(Lb[i]) / CAP);
  }
}
__global__ void __launch_bounds__(1024) k_argmax(const float* L, int* out) {
  __shared__ float bv[32];
  __shared__ int bi[32];
  const float* x = L + (size_t)blockIdx.x * VPAD;
  float v = -INFINITY;
  int a = 0;
  for (int c = threadIdx.x; c < VOC; c += 1024)
    if (x[c] > v) { v = x[c]; a = c; }
#pragma unroll
  for (int o = 16; o; o >>= 1) {
    const float v2 = __shfl_xor_sync(~0u, v, o);
    const int a2 = __shfl_xor_sync(~0u, a, o);
    if (v2 > v || (v2 == v && a2 < a)) { v = v2; a = a2; }
  }
  if ((threadIdx.x & 31) == 0) { bv[threadIdx.x >> 5] = v; bi[threadIdx.x >> 5] = a; }
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < 32; w++)
      if (bv[w] > v || (bv[w] == v && bi[w] < a)) { v = bv[w]; a = bi[w]; }
    out[blockIdx.x] = a;
  }
}

// ------------------------------------------------------------------------------------------------- checkpoint
float bf2f_h(uint16_t b) { uint32_t u = (uint32_t)b << 16; float f; memcpy(&f, &u, 4); return f; }

struct Shards {  // an HF directory of sharded safetensors (model.safetensors.index.json), mmapped shard by shard
  std::string dir;
  std::map<std::string, std::string> where;
  std::map<std::string, std::unique_ptr<SafeTensors>> open;
  explicit Shards(const std::string& d) : dir(d) {
    std::ifstream f(d + "/model.safetensors.index.json");
    if (!f) DIE("%s: no model.safetensors.index.json", d.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    JVal root = JParse(ss.str()).parse();
    for (auto& kv : root["weight_map"].o) where[kv.first] = kv.second.s;
  }
  const STensor& get(const std::string& n) {
    auto it = where.find(n);
    if (it == where.end()) DIE("glimmer: tensor %s missing", n.c_str());
    auto& p = open[it->second];
    if (!p) { p.reset(new SafeTensors); p->open(dir + "/" + it->second); }
    return p->get(n);
  }
  void release(const std::string& n) { auto& t = get(n); open[where[n]]->release(t); }
  float scalar(const std::string& n) {
    const STensor& t = get(n);
    if (t.dtype == "F32") return *(const float*)t.data;
    if (t.dtype == "BF16") return bf2f_h(*(const uint16_t*)t.data);
    DIE("%s: dtype %s", n.c_str(), t.dtype.c_str());
  }
};
}  // namespace

// ------------------------------------------------------------------------------------------------- loading
void GlModel::load(const std::string& dir_, int max_rows_, int max_logits_, int max_slots_, size_t kv_bytes, int n_snap_) {
  max_rows = max_rows_; max_logits = max_logits_; max_slots = max_slots_; n_snap = n_snap_;
  max_ctx = cdiv(env_int("MAX_CTX", 131072), KPAGE) * KPAGE;
  max_chunk = max_rows;
  max_pages = max_ctx / KPAGE;
  n_pages = (int)(kv_bytes / ((size_t)KPAGE * NGLOB * KVC * 2 * 2));
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  init(dir_);
}

void GlModel::load_linear(const std::string& dir_, int max_rows_, int max_logits_, int max_slots_, int max_ctx_,
                          int max_chunk_) {
  max_rows = max_rows_; max_logits = max_logits_; max_slots = max_slots_; n_snap = 0;
  max_ctx = cdiv(max_ctx_, KPAGE) * KPAGE;
  max_chunk = std::min(max_chunk_, max_rows);
  max_pages = max_ctx / KPAGE;
  n_pages = max_slots * max_pages;
  h_block_table.resize((size_t)n_pages);
  for (int i = 0; i < n_pages; i++) h_block_table[i] = i;
  init(dir_);
}

void GlModel::init(const std::string& dir_) {
  dir = dir_;
  max_logits = std::max(1, max_logits);
  ring_cap = (WIN - 1 + RING_DIRECT + 1 + 31) / 32 * 32;  // 2112: longer chunks go through the step scratch
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  gemm_init(64 << 20);
  gemv_init(256 << 20);
  {  // config: the architecture this build implements, checked field by field
    std::ifstream f(dir + "/config.json");
    if (!f) DIE("glimmer: %s/config.json", dir.c_str());
    std::stringstream ss;
    ss << f.rdbuf();
    JVal root = JParse(ss.str()).parse();
    if (root["model_type"].s.rfind("muse_glimmer", 0) != 0) DIE("glimmer: model_type %s", root["model_type"].s.c_str());
    const JVal& c = root.has("text_config") ? root["text_config"] : root;
    if (c["hidden_size"].i() != D || c["num_hidden_layers"].i() != NL || c["num_attention_heads"].i() != H ||
        c["num_key_value_heads"].i() != HKV || c["head_dim"].i() != DH || c["intermediate_size"].i() != I ||
        c["vocab_size"].i() != VOC || c["sliding_window"].i() != WIN || c["tie_word_embeddings"].b ||
        std::fabs(c["qk_scale_factor"].n - QK_SCALE) > 1e-6 || std::fabs(c["final_logit_softcapping"].n - CAP) > 1e-6 ||
        std::fabs(c["rms_norm_eps"].n - EPS) > 1e-12 || std::fabs(c["post_norm_eps"].n - PEPS) > 1e-15)
      DIE("glimmer: unexpected text_config in %s", dir.c_str());
    out_mult = (float)c["output_multiplier"].n;
    for (int l = 0; l < NL; l++) {
      const bool g = c["layer_types"].a[l].s == "full_attention";
      const double th = c["layer_rope_theta"].a[l].n;
      if (g != is_global(l) || (g ? th != 0 : std::fabs(th - THETA) > 1e-3)) DIE("glimmer: layer %d type / rope theta", l);
    }
    const JVal& q = root["quantization_config"];
    if (q["quant_method"].s != "modelopt") DIE("glimmer: quant_method %s (this build reads ModelOpt NVFP4)", q["quant_method"].s.c_str());
  }
  Shards sf(dir);
  // NVFP4 linear(s): rows of the named tensors stacked, one shared weight_scale_2 (the package shares it across the
  // fused [q, k, v, gate] and [gate, up] groups; refused otherwise)
  auto fp4 = [&](const std::vector<std::string>& names, float mult = 1.f) {
    Fp4W w;
    size_t rows = 0;
    int K = -1;
    float a = 0;
    for (auto& n : names) {
      const STensor& t = sf.get(n + ".weight");
      const STensor& s = sf.get(n + ".weight_scale");
      if (t.dtype != "U8" || s.dtype != "F8_E4M3") DIE("%s: dtypes %s / %s", n.c_str(), t.dtype.c_str(), s.dtype.c_str());
      if (K < 0) K = (int)t.shape[1] * 2;
      if ((int)t.shape[1] * 2 != K || s.shape[0] != t.shape[0] || (int)s.shape[1] * 16 != K) DIE("%s: shapes", n.c_str());
      const float g = sf.scalar(n + ".weight_scale_2");
      if (rows && g != a) DIE("%s: weight_scale_2 %g differs from its group's %g", n.c_str(), g, a);
      a = g;
      rows += t.shape[0];
    }
    w.N = (int)rows; w.K = K; w.alpha_w = a * mult;
    w.q = dalloc<uint8_t>(rows * K / 2);
    w.sfr = dalloc<uint8_t>(rows * K / 16);
    size_t r = 0;
    for (auto& n : names) {
      const STensor& t = sf.get(n + ".weight");
      const STensor& s = sf.get(n + ".weight_scale");
      CK(cudaMemcpy(w.q + r * K / 2, t.data, t.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(w.sfr + r * K / 16, s.data, s.bytes, cudaMemcpyHostToDevice));
      weight_bytes += t.bytes + s.bytes;
      r += t.shape[0];
      sf.release(n + ".weight");
      sf.release(n + ".weight_scale");
    }
    return w;
  };
  auto b16 = [&](const std::string& n) {
    const STensor& t = sf.get(n);
    if (t.dtype != "BF16" || t.numel() != D) DIE("%s: dtype %s", n.c_str(), t.dtype.c_str());
    bf16* p = dalloc<bf16>(D);
    CK(cudaMemcpy(p, t.data, t.bytes, cudaMemcpyHostToDevice));
    return p;
  };
  const std::string P = "model.language_model.";
  {
    const STensor& q = sf.get(P + "embed_tokens.weight");
    const STensor& s = sf.get(P + "embed_tokens.weight_scale");
    if (q.dtype != "U8" || q.shape[0] != VOC || q.shape[1] * 2 != D || s.dtype != "F8_E4M3") DIE("embed_tokens");
    emb_q = dalloc<uint8_t>(q.bytes); emb_s = dalloc<uint8_t>(s.bytes);
    CK(cudaMemcpy(emb_q, q.data, q.bytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(emb_s, s.data, s.bytes, cudaMemcpyHostToDevice));
    emb_a = sf.scalar(P + "embed_tokens.weight_scale_2");
    weight_bytes += q.bytes + s.bytes;
  }
  fnorm = b16(P + "norm.weight");
  head = fp4({"lm_head"}, out_mult);
  if (head.N != VOC || head.K != D) DIE("lm_head shape");
  L.resize(NL);
  for (int l = 0; l < NL; l++) {
    GlLayer& y = L[l];
    const std::string p = P + "layers." + std::to_string(l) + ".", a = p + "self_attn.", m = p + "mlp.";
    y.global = is_global(l);
    y.n_in = b16(p + "input_layernorm.weight");
    y.n_pa = b16(p + "post_attention_layernorm.weight");
    y.n_pf = b16(p + "pre_feedforward_layernorm.weight");
    y.n_pff = b16(p + "post_feedforward_layernorm.weight");
    y.qkvg = fp4({a + "q_proj", a + "k_proj", a + "v_proj", a + "gate_proj"});
    y.o = fp4({a + "o_proj"});
    y.gu = fp4({m + "gate_proj", m + "up_proj"});
    y.down = fp4({m + "down_proj"});
    if (y.qkvg.N != NQKV || y.qkvg.K != D || y.o.N != D || y.o.K != QC || y.gu.N != 2 * I || y.gu.K != D ||
        y.down.N != D || y.down.K != I)
      DIE("layer %d shapes", l);
    y.s_in = std::max(sf.scalar(m + "gate_proj.input_scale"), sf.scalar(m + "up_proj.input_scale"));
    y.s_dn = sf.scalar(m + "down_proj.input_scale");
  }
  // caches: per sliding layer the slots' rings, then max_rows rows of step scratch; per global layer the page pool
  kc.assign(NL, nullptr); vc.assign(NL, nullptr); sidx.assign(NL, -1);
  const size_t rowb = (size_t)KVC * 2, ring_app = ((size_t)max_slots * ring_cap + max_rows) * rowb;
  const size_t snap_app = (size_t)n_snap * SNAP_RING * rowb, page_app = (size_t)n_pages * KPAGE * rowb;
  ringk = dalloc<uint8_t>(NSLIDE * ring_app); ringv = dalloc<uint8_t>(NSLIDE * ring_app);
  if (n_snap) { srk = dalloc<uint8_t>(NSLIDE * snap_app); srv = dalloc<uint8_t>(NSLIDE * snap_app); }
  int ns = 0;
  for (int l = 0; l < NL; l++) {
    if (is_global(l)) { kc[l] = dalloc<uint8_t>(page_app); vc[l] = dalloc<uint8_t>(page_app); }
    else { sidx[l] = ns; kc[l] = ringk + ns * ring_app; vc[l] = ringv + ns * ring_app; ns++; }
  }
  slot_len.assign(max_slots + n_snap, 0);
  // scratch
  const size_t T = max_rows;
  X = dalloc<float>(T * D); qf = dalloc<float>(T * QC);
  xn = dalloc<bf16>(T * D); G = dalloc<bf16>(T * NQKV); ob = dalloc<bf16>(T * QC); Y = dalloc<bf16>(T * D);
  GU = dalloc<bf16>(T * 2 * I); Hh = dalloc<bf16>(T * I);
  fin = dalloc<bf16>((size_t)max_logits * D); Lb = dalloc<bf16>((size_t)max_logits * VOC);
  logits = dalloc<float>((size_t)max_logits * VPAD);
  d_argmax = dalloc<int>(max_logits);
  h_argmax.resize(max_logits);
  const size_t tab = 3 * T + 3 * (size_t)max_slots + 2 + 4 * T + max_logits + 64 + (size_t)max_slots * max_pages;
  d_tab = dalloc<int>(tab);
  CK(cudaMallocHost(&h_tab, tab * 4));
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "glimmer: weights %.2f GB; K/V bf16: %d global pages of %d (%.2f GB, %d positions), rings %.2f GB "
          "(%d slots x %d rows), %d snapshot rings %.2f GB; max_ctx %d, chunk %d; device total %.2f GB\n",
          weight_bytes / 1e9, n_pages, KPAGE, 2.0 * NGLOB * page_app / 1e9, n_pages * KPAGE, 2.0 * NSLIDE * ring_app / 1e9,
          max_slots, ring_cap, n_snap, 2.0 * NSLIDE * snap_app / 1e9, max_ctx, max_chunk, DevMem::total() / 1e9);
}

void GlModel::enable_spec() {
  if (spec_on) return;
  spec_on = true;
  taps = dalloc<bf16>((size_t)max_rows * NTAP * D);
}

// ------------------------------------------------------------------------------------------------- slots
void GlModel::copy_slot(int src, int dst) {
  const int Ls = slot_len[src], lo = std::max(0, Ls - (WIN - 1));
  slot_len[dst] = Ls;
  const size_t rowb = (size_t)KVC * 2;
  const size_t ring_app = ((size_t)max_slots * ring_cap + max_rows) * rowb, snap_app = (size_t)n_snap * SNAP_RING * rowb;
  const bool ssnap = src >= max_slots, dsnap = dst >= max_slots;
  if (Ls - lo <= 0) return;
  for (int w = 0; w < 2; w++) {
    const uint8_t* sp = ssnap ? (w ? srv : srk) : (w ? ringv : ringk);
    uint8_t* dp = dsnap ? (w ? srv : srk) : (w ? ringv : ringk);
    k_ring_copy<<<dim3(Ls - lo, NSLIDE), 128, 0, st>>>(sp, ssnap ? snap_app : ring_app, ssnap ? SNAP_RING : ring_cap,
                                                     ssnap ? src - max_slots : src, dp, dsnap ? snap_app : ring_app,
                                                     dsnap ? SNAP_RING : ring_cap, dsnap ? dst - max_slots : dst, lo);
  }
}

void GlModel::copy_page(int src, int dst) {
  const size_t pb = (size_t)KPAGE * KVC * 2;
  for (int l = 0; l < NL; l++) {
    if (sidx[l] >= 0) continue;
    CK(cudaMemcpyAsync(kc[l] + dst * pb, kc[l] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(vc[l] + dst * pb, vc[l] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
  }
}

void GlModel::reset_slot(int s) { slot_len[s] = 0; }  // attention only: nothing to clear (positions are overwritten)

// ------------------------------------------------------------------------------------------------- the step
void GlModel::set_step(const StepHost& h) {
  T = (int)h.tokens.size();
  S = (int)h.seq_slot.size();
  NLR = (int)h.logit_rows.size();
  if (T > max_rows || T == 0) DIE("glimmer: step rows %d (max %d)", T, max_rows);
  if (NLR > max_logits) DIE("glimmer: logit rows %d > %d", NLR, max_logits);
  std::vector<int> t1, t8, thr(S);
  any_long = false;
  for (int s = 0; s < S; s++) {
    const int r0 = h.seq_row0[s], n = h.seq_row0[s + 1] - r0;
    if (n > max_chunk) DIE("glimmer: %d rows of one sequence in a step (max_chunk %d)", n, max_chunk);
    if (h.seq_ctx0[s] + n > max_ctx) DIE("glimmer: context %d > max_ctx %d", h.seq_ctx0[s] + n, max_ctx);
    const bool spec = h.seq_spec[s] != 0;
    slot_len[h.seq_slot[s]] = h.seq_ctx0[s] + (spec ? 0 : n);  // a verify block commits nothing until its verdict
    if (n == 1) { t1.push_back(r0); t1.push_back(1); }
    else for (int i = 0; i < n; i += 8) { t8.push_back(r0 + i); t8.push_back(std::min(8, n - i)); }
    const bool lng = n > RING_DIRECT;
    thr[s] = lng ? h.seq_ctx0[s] : INT_MAX;
    any_long |= lng;
  }
  n_t1 = (int)t1.size() / 2; n_t8 = (int)t8.size() / 2;
  int* p = h_tab;
  auto put = [&](const int* src, int n) { int* at = p; if (n) memcpy(p, src, n * 4); p += n; return (int)(at - h_tab); };
  const int o_tok = put(h.tokens.data(), T), o_rseq = put(h.row_seq.data(), T), o_rpos = put(h.row_pos.data(), T);
  const int o_slot = put(h.seq_slot.data(), S), o_row0 = put(h.seq_row0.data(), S + 1), o_thr = put(thr.data(), S);
  const int o_l = put(h.logit_rows.data(), NLR), o_t1 = put(t1.data(), (int)t1.size()), o_t8 = put(t8.data(), (int)t8.size());
  const int o_bt = (int)(p - h_tab);
  for (int s = 0; s < S; s++) {
    const int np = cdiv(h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s], KPAGE);
    memcpy(p + (size_t)s * max_pages, h_block_table.data() + (size_t)h.seq_slot[s] * max_pages, (size_t)np * 4);
  }
  p += (size_t)S * max_pages;
  CK(cudaMemcpyAsync(d_tab, h_tab, (size_t)(p - h_tab) * 4, cudaMemcpyHostToDevice, st));
  d_tok = d_tab + o_tok; d_rseq = d_tab + o_rseq; d_rpos = d_tab + o_rpos; d_sslot = d_tab + o_slot;
  d_srow0 = d_tab + o_row0; d_thr = d_tab + o_thr; d_lrows = d_tab + o_l; d_tiles1 = d_tab + o_t1; d_tiles8 = d_tab + o_t8;
  d_bt = d_tab + o_bt;
  n_img = 0;
  for (const EmbRun& e : h.emb) n_img += e.n;
  if (n_img) {
    if (!h_img) {
      CK(cudaMallocHost(&h_img, (size_t)max_rows * D * 2));
      CK(cudaMallocHost(&h_imgrow, (size_t)max_rows * 4));
      d_img = dalloc<bf16>((size_t)max_rows * D);
      d_imgrow = dalloc<int>(max_rows);
    }
    int k = 0;
    for (const EmbRun& e : h.emb) {
      if (e.row < 0 || e.row + e.n > T) DIE("glimmer: image run rows %d+%d outside the step (%d rows)", e.row, e.n, T);
      memcpy(h_img + (size_t)k * D, e.src, (size_t)e.n * D * 2);
      for (int i = 0; i < e.n; i++) h_imgrow[k + i] = e.row + i;
      k += e.n;
    }
    CK(cudaMemcpyAsync(d_img, h_img, (size_t)n_img * D * 2, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(d_imgrow, h_imgrow, (size_t)n_img * 4, cudaMemcpyHostToDevice, st));
  }
}

glk::KvMap GlModel::kvmap(bool global) const {
  glk::KvMap km;
  if (global) { km.bt = d_bt; km.mp = max_pages; }
  else { km.cap = ring_cap; km.thr = d_thr; km.srow0 = d_srow0; km.scr0 = (size_t)max_slots * ring_cap; }
  return km;
}

void GlModel::lin(const bf16* A, const Fp4W& w, bf16* C, int M) { exact_fp4(A, w, C, nullptr, M, st); }

void GlModel::layer(int l) {
  const GlLayer& y = L[l];
  const glk::KvMap km = kvmap(y.global);
  if (l == 0) k_cnorm<<<T, 256, 0, st>>>(X, y.n_in, xn, EPS);  // later layers: the previous k_sandwich wrote xn
  lin(xn, y.qkvg, G, T);
  k_qkv<<<dim3(T, H + 2 * HKV), DH, 0, st>>>(G, d_rpos, d_rseq, d_sslot, qf, kc[l], vc[l], km, y.global ? 0 : 1);
  const int window = y.global ? 0 : WIN;
  if (n_t1) k_attn<1><<<dim3(n_t1, HKV), 1 * GQ * 4, 0, st>>>(qf, G, kc[l], vc[l], km, window, d_tiles1, d_rpos, d_rseq, d_sslot, ob);
  if (n_t8) k_attn<8><<<dim3(n_t8, HKV), 8 * GQ * 4, 0, st>>>(qf, G, kc[l], vc[l], km, window, d_tiles8, d_rpos, d_rseq, d_sslot, ob);
  if (!y.global && any_long) {
    k_ring_store<<<T, 128, 0, st>>>(kc[l], km, d_rseq, d_rpos, d_sslot);
    k_ring_store<<<T, 128, 0, st>>>(vc[l], km, d_rseq, d_rpos, d_sslot);
  }
  lin(ob, y.o, Y, T);
  k_sandwich<<<T, 256, 0, st>>>(X, Y, y.n_pa, PEPS, y.n_pf, EPS, xn);
  lin(xn, y.gu, GU, T);
  k_swiglu<<<std::min(4096, cdiv(T * I, 256)), 256, 0, st>>>(GU, Hh, T);
  lin(Hh, y.down, Y, T);
  const GlLayer* nx = l + 1 < NL ? &L[l + 1] : nullptr;
  k_sandwich<<<T, 256, 0, st>>>(X, Y, y.n_pff, PEPS, nx ? nx->n_in : nullptr, EPS, xn);
  if (spec_on)
    for (int j = 0; j < NTAP; j++)
      if (TAP_LAYERS[j] == l) k_tap<<<T, 256, 0, st>>>(X, taps, j);
}

int GlModel::forward(const StepHost& h) {
  set_step(h);
  k_embed<<<T, 256, 0, st>>>(d_tok, emb_q, emb_s, emb_a, X, d_img, d_imgrow, n_img);
  for (int l = 0; l < NL; l++) layer(l);
  if (NLR) {
    k_fnorm<<<NLR, 256, 0, st>>>(X, d_lrows, fnorm, fin);
    lin(fin, head, Lb, NLR);
    k_cap<<<std::min(4096, cdiv(NLR * VOC, 256)), 256, 0, st>>>(Lb, logits, NLR);
    k_argmax<<<NLR, 1024, 0, st>>>(logits, d_argmax);
    CK(cudaMemcpyAsync(h_argmax.data(), d_argmax, NLR * 4, cudaMemcpyDeviceToHost, st));
  }
  CK(cudaStreamSynchronize(st));
  CK(cudaGetLastError());
  return NLR;
}
