// Qwen3.8-Flash-Next (qwen4_exp, nvidia FP4-Local) model: loading and the ragged forward step.
#include "fn_model.h"


#include <dirent.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>

#include <sys/mman.h>
#include <atomic>
#include <thread>
#include <chrono>
#include <cstring>
#include <cerrno>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>

#include "nccl.h"
#include "skinny.h"
#ifdef Q4
#include "gemv.h"
#endif

enum { CTL_STEP = 1, CTL_RESET, CTL_COPY_SLOT, CTL_COPY_PAGE, CTL_QUIT };

static float bf2f(uint16_t b) {
  uint32_t u = (uint32_t)b << 16;
  float f;
  memcpy(&f, &u, 4);
  return f;
}

// FN_DUMP=<prefix> (debug, default off; single-sequence `fn_check check ... prefill` with MTP=0): per target layer,
// appended to <prefix>_<tag>.bin: `mid` hs after the attention/GDN injection and `out` hs after the layer ([M][HCW]
// bf16), `ids` routed experts ([M][TOPK] int32), `rl` router logits ([M][ROUTER_N] bf16). Read by tools/fnlayers.py.
#include <map>
static void fn_dump(const char* tag, const void* d, size_t bytes, cudaStream_t st) {
  static const char* pre = getenv("FN_DUMP");
  if (!pre) return;
  static std::map<std::string, FILE*> fs;
  FILE*& f = fs[tag];
  if (!f && !(f = fopen((std::string(pre) + "_" + tag + ".bin").c_str(), "wb"))) DIE("FN_DUMP: cannot open %s", pre);
  std::vector<char> h(bytes);
  CK(cudaStreamSynchronize(st));
  CK(cudaMemcpy(h.data(), d, bytes, cudaMemcpyDeviceToHost));
  fwrite(h.data(), 1, bytes, f);
  fflush(f);
}

static void gemm_bf(const bf16* x, const bf16* W, bf16* y, int M, int N, int K, cudaStream_t st) {
  static const int skinny_max = env_int("SKINNY_MAX", 128);  // CUTLASS Sm80 costs 3x the skinny kernel at 65-128 rows
  if (M <= skinny_max && M <= 128) gemm_bf16_skinny(x, W, y, M, N, K, st);
  else if (M <= 2 * skinny_max && M <= 256) {  // two launches still beat it (the weights are read twice)
    int a = M / 2;
    gemm_bf16_skinny(x, W, y, a, N, K, st);
    gemm_bf16_skinny(x + (size_t)a * K, W, y + (size_t)a * N, M - a, N, K, st);
  } else gemm_bf16(x, W, y, M, N, K, st);
}

namespace {
// MTP_VMAP: row j of the gathered MXFP8 matrix = row ids[j] of the source (fp8 values + the row's ue8m0 scales in the
// 128-row SF atom layout of sf32_offset_host). grid (N), block 128.
__global__ void vmap_gather_kernel(const fp8* q, const uint8_t* sf, const int* ids, int K, fp8* oq, uint8_t* osf) {
  const int j = blockIdx.x, r = ids[j], nkt = (K / 32 + 3) / 4;
  const uint4* src = (const uint4*)(q + (size_t)r * K);
  uint4* dst = (uint4*)(oq + (size_t)j * K);
  for (int i = threadIdx.x; i < K / 16; i += blockDim.x) dst[i] = src[i];
  auto off = [nkt](int row, int kb) {
    return ((size_t)(row / 128) * nkt + kb / 4) * 512 + (row % 32) * 16 + ((row % 128) / 32) * 4 + (kb % 4);
  };
  for (int kb = threadIdx.x; kb < K / 32; kb += blockDim.x) osf[off(j, kb)] = sf[off(r, kb)];
}
// draft indices -> token ids: am rows [0, n) (all rows), or with dst: only sampled rows (dst >= 0) plus their q ids
__global__ void vmap_ids_kernel(int* am, int n, const int* vmap, const int* dst, const DraftSamp* sp, int* qid) {
  const int row = blockIdx.x;
  if (row >= n) return;
  if (dst) {
    const int d = dst[row];
    if (d < 0 || !(sp[row].temp >= 1e-5f)) return;
    if (threadIdx.x < SAMPLE_QK) qid[(size_t)d * SAMPLE_QK + threadIdx.x] = vmap[qid[(size_t)d * SAMPLE_QK + threadIdx.x]];
  }
  if (threadIdx.x == 0) am[row] = vmap[am[row]];
}
__global__ void deq_fp8rows_kernel(const uint8_t* q, const float* s, int K, bf16* out) {
  const int r = blockIdx.x;
  const float sc = s[r];
  for (int i = threadIdx.x; i < K; i += blockDim.x)
    out[(size_t)r * K + i] = __float2bfloat16(float(*reinterpret_cast<const __nv_fp8_e4m3*>(q + (size_t)r * K + i)) * sc);
}
__global__ void gather_rows_w_kernel(const bf16* x, int ld, const int* rows, bf16* out) {
  const int4* src = (const int4*)(x + (size_t)rows[blockIdx.x] * ld);
  int4* dst = (int4*)(out + (size_t)blockIdx.x * ld);
  for (int i = threadIdx.x; i < ld / 8; i += blockDim.x) dst[i] = src[i];
}

struct Loader {
  SafeTensors& T;
  cudaStream_t st;
  size_t bytes = 0;
  void* up(const STensor& s) {
    void* d = dalloc<uint8_t>(s.bytes);
    CK(cudaMemcpy(d, s.data, s.bytes, cudaMemcpyHostToDevice));
    T.release(s);
    bytes += s.bytes;
    return d;
  }
  const STensor& get(const std::string& k, const char* dt = nullptr) {
    auto& s = T.get(k);
    if (dt && s.dtype != dt) DIE("%s: expected %s, got %s", k.c_str(), dt, s.dtype.c_str());
    return s;
  }
  bf16* bf(const std::string& k) { return (bf16*)up(get(k, "BF16")); }
  float* f32(const std::string& k) {  // F32 or BF16 -> fp32
    auto& s = T.get(k);
    std::vector<float> v(s.numel());
    if (s.dtype == "F32") memcpy(v.data(), s.data, v.size() * 4);
    else if (s.dtype == "BF16")
      for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(((const uint16_t*)s.data)[i]);
    else DIE("%s: dtype %s", k.c_str(), s.dtype.c_str());
    float* d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  }
  float scalar(const std::string& k) {
    auto& s = T.get(k);
    if (s.dtype == "F32") return *(const float*)s.data;
    if (s.dtype == "BF16") return bf2f(*(const uint16_t*)s.data);
    DIE("%s: scalar dtype %s", k.c_str(), s.dtype.c_str());
  }
  // bf16 matrices concatenated along rows, zero-padded to `rows` rows
  bf16* bfcat(const std::vector<std::string>& names, int rows) {
    int K = -1, r = 0;
    for (auto& n : names) {
      auto& s = get(n, "BF16");
      int k = (int)s.numel() / (int)s.shape[0];
      if (K >= 0 && k != K) DIE("bfcat K mismatch %s", n.c_str());
      K = k;
    }
    bf16* d = dalloc<bf16>((size_t)rows * K);
    CK(cudaMemset(d, 0, (size_t)rows * K * 2));
    for (auto& n : names) {
      auto& s = get(n, "BF16");
      CK(cudaMemcpy(d + (size_t)r * K, s.data, s.bytes, cudaMemcpyHostToDevice));
      r += (int)s.shape[0];
      bytes += s.bytes;
      T.release(s);
    }
    if (r > rows) DIE("bfcat overflow");
    return d;
  }
  // MXFP8 linears concatenated along N
  Mx8W mx8(const std::vector<std::string>& names) {
    Mx8W w;
    int K = -1;
    for (auto& n : names) {
      auto& s = get(n + ".weight", "F8_E4M3");
      if (K >= 0 && K != s.shape[1]) DIE("mx8 K mismatch %s", n.c_str());
      K = (int)s.shape[1];
      w.N += (int)s.shape[0];
    }
    w.K = K;
    w.q = dalloc<fp8>((size_t)w.N * K);
    w.sf = dalloc<uint8_t>(sf32_bytes(w.N, K));
    CK(cudaMemset(w.sf, 127, sf32_bytes(w.N, K)));
    uint8_t* tmp = dalloc<uint8_t>((size_t)w.N * (K / 32));
    int row = 0;
    for (auto& n : names) {
      auto& s = get(n + ".weight");
      auto& sc = get(n + ".weight_scale", "U8");
      if (sc.shape[1] != K / 32) DIE("%s: scale shape", n.c_str());
      CK(cudaMemcpy(w.q + (size_t)row * K, s.data, s.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(tmp, sc.data, sc.bytes, cudaMemcpyHostToDevice));
      k_sf32_reorder(tmp, (int)s.shape[0], K, row, w.sf, st);
      CK(cudaStreamSynchronize(st));
      row += (int)s.shape[0];
      bytes += s.bytes + sc.bytes;
      T.release(s);
      T.release(sc);
    }
    CK(cudaFree(tmp));
    return w;
  }
};

// bf16 linears (concatenated along N) quantized to MXFP8 on the GPU (MTP head: its linears are stored in bf16)
Mx8W mx8_from_bf16(Loader& ld, const std::vector<std::string>& names, cudaStream_t st) {
  int K = -1, N = 0;
  for (auto& n : names) {
    auto& s = ld.get(n + ".weight", "BF16");
    K = (int)s.shape[1];
    N += (int)s.shape[0];
  }
  bf16* tmp = ld.bfcat([&] {
    std::vector<std::string> v;
    for (auto& n : names) v.push_back(n + ".weight");
    return v;
  }(), N);
  Mx8W w;
  w.N = N;
  w.K = K;
  w.q = dalloc<fp8>((size_t)N * K);
  w.sf = dalloc<uint8_t>(sf32_bytes(N, K));
  CK(cudaMemset(w.sf, 127, sf32_bytes(N, K)));
  k_quant_mx8(tmp, K, N, K, w.q, w.sf, st);
  CK(cudaStreamSynchronize(st));
  CK(cudaFree(tmp));
  return w;
}
#ifdef Q4
// Q4_DENSE8=1 (fast preset only; not exact): the checkpoint's bf16 dense linears quantized to MXFP8 at load, run as W8A8
// through the Flash-Next MXFP8 path (attention / GDN projections, shared expert). The bf16 copies are freed.
static const int g_q4_d8 = env_int("Q4_DENSE8", 0);
static const int g_q4_gv = env_int("Q4_GEMV", 1);  // Q4_DENSE8: steps of <= GEMV_MAX rows on gemv_fp8_x (bf16 x, per-row FP8 W)
static Mx8W mx8_dev(bf16*& d, int N, int K, Fp8W* f = nullptr) {
  if (f && g_q4_gv) {
    f->N = N, f->K = K;
    f->q = dalloc<fp8>((size_t)N * K);
    f->scale = dalloc<float>(N);
    k_quant_fp8(d, N, K, f->q, f->scale, 0);
  }
  Mx8W w;
  w.N = N, w.K = K;
  w.q = dalloc<fp8>((size_t)N * K);
  w.sf = dalloc<uint8_t>(sf32_bytes(N, K));
  CK(cudaMemset(w.sf, 127, sf32_bytes(N, K)));
  k_quant_mx8(d, K, N, K, w.q, w.sf, 0);  // loads run on stream 0
  CK(cudaStreamSynchronize(0));
  CK(cudaFree(d));
  d = nullptr;
  return w;
}
constexpr int MTP_LM8_DEF = 0;  // exact: drafts through the bf16 lm_head
#else
constexpr int MTP_LM8_DEF = 1;
#endif
static float g_gin13_med = 1.f, g_gin2_med = 1.f;  // medians of the last loaded layer's expert input scales

// MTP experts: NVFP4 weights with plain e4m3 block scales and no calibrated input scale (borrowed from the last layer)
void load_experts_plain(Loader& ld, const std::string& p, FnLayer& l, cudaStream_t st, uint8_t** lin13 = nullptr,
                        uint8_t** lin2 = nullptr, float** pws13 = nullptr, float** pws2 = nullptr) {
  const int E = NEXP, I = MOE_I, H = HID;
  const size_t w13s = (size_t)2 * I * H / 2, w2s = (size_t)H * I / 2;
  const size_t sf13s = sf_bytes(2 * I, H), sf2s = sf_bytes(H, I);
  l.w13 = dalloc<uint8_t>(w13s * E);
  l.w2 = dalloc<uint8_t>(w2s * E);
  l.sf13 = dalloc<uint8_t>(sf13s * E);
  l.sf2 = dalloc<uint8_t>(sf2s * E);
  uint8_t* tmp = dalloc<uint8_t>((size_t)H * (I / 16));
  std::vector<float> gi13(E, g_gin13_med), gi2(E, g_gin2_med), al13(E), al2(E), w13v(E), w2v(E);
  const size_t lin13s = (size_t)2 * I * (H / 16), lin2s = (size_t)H * (I / 16);
  if (lin13) {
    *lin13 = dalloc<uint8_t>(lin13s * E);
    *lin2 = dalloc<uint8_t>(lin2s * E);
  }
  for (int e = 0; e < E; e++) {
    std::string b = p + "mlp.experts." + std::to_string(e) + ".";
    const char* nm[3] = {"gate_proj", "up_proj", "down_proj"};
    float ws[3];
    for (int j = 0; j < 3; j++) {
      auto& w = ld.get(b + nm[j] + ".weight", "U8");
      auto& s = ld.get(b + nm[j] + ".weight_scale");
      uint8_t* wd = j < 2 ? l.w13 + e * w13s + j * (w13s / 2) : l.w2 + e * w2s;
      CK(cudaMemcpy(wd, w.data, w.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(tmp, s.data, s.bytes, cudaMemcpyHostToDevice));
      if (lin13) {  // plain scales for the W4A16 route; gate rows then up rows, as in w13
        if (j < 2 && s.bytes != lin13s / 2) DIE("mtp expert scale size");
        uint8_t* ld_ = j < 2 ? *lin13 + e * lin13s + j * (lin13s / 2) : *lin2 + e * lin2s;
        CK(cudaMemcpy(ld_, s.data, s.bytes, cudaMemcpyHostToDevice));
      }
      int rows = (int)s.shape[0], cols = (int)s.shape[1];
      k_sf_reorder(tmp, rows, cols, j == 1 ? I : 0, j < 2 ? l.sf13 + e * sf13s : l.sf2 + e * sf2s, st);
      CK(cudaStreamSynchronize(st));
      ws[j] = ld.scalar(b + nm[j] + ".weight_scale_2");
      ld.bytes += w.bytes + s.bytes;
    }
    if (ws[0] != ws[1]) DIE("mtp expert %d: gate/up weight_scale_2 differ", e);
    al13[e] = ws[0] / gi13[e];
    al2[e] = ws[2] / gi2[e];
    w13v[e] = ws[0];
    w2v[e] = ws[2];
  }
  CK(cudaFree(tmp));
  auto upf = [](const std::vector<float>& v) {
    float* d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  };
  l.gin13 = upf(gi13);
  l.gin2 = upf(gi2);
  l.alpha13 = upf(al13);
  l.alpha2 = upf(al2);
  if (pws13 && lin13) {
    *pws13 = upf(w13v);
    *pws2 = upf(w2v);
  }
}

// Routed experts of one layer: fp4 weights (gate|up fused per expert, down), CSF scales decoded into the atom layout.
struct ExpertStage {
  uint8_t *h = nullptr, *d = nullptr;
  size_t cap = 0;
  void ensure(size_t n) {
    if (n <= cap) return;
    if (h) CK(cudaFreeHost(h));
    if (d) CK(cudaFree(d));
    cap = n;
    CK(cudaMallocHost(&h, n));
    CK(cudaMalloc(&d, n));
  }
  ~ExpertStage() {
    if (h) cudaFreeHost(h);
    if (d) cudaFree(d);
  }
};

void load_experts(Loader& ld, const std::string& p, FnLayer& l, ExpertStage& stg, cudaStream_t st, int ex0, int ex1) {
  const int E = ex1 - ex0, I = MOE_I, H = HID;
  const size_t w13s = (size_t)2 * I * H / 2, w2s = (size_t)H * I / 2;
  const size_t sf13s = sf_bytes(2 * I, H), sf2s = sf_bytes(H, I);
  l.w13 = dalloc<uint8_t>(w13s * E);
  l.w2 = dalloc<uint8_t>(w2s * E);
  l.sf13 = dalloc<uint8_t>(sf13s * E);
  l.sf2 = dalloc<uint8_t>(sf2s * E);
  // staging: [scale planes of all experts] then exceptions
  const size_t fg = (size_t)(I / 16) * 16 * (1 + H / 16 / 2), fd = (size_t)(H / 16) * 16 * (1 + I / 16 / 2);
  std::vector<float> g13(E), g2(E), a13(E), a2(E);
  struct Ex {
    size_t off;
    int n, rows, cols, row0;
    size_t sfbase;
    bool down;
  };
  std::vector<Ex> exs;
  size_t total = 0;
  // pass 1: sizes
  for (int e = 0; e < E; e++)
    for (int j = 0; j < 3; j++) {
      std::string n = p + "mlp.experts." + std::to_string(ex0 + e) + "." + (j == 0 ? "gate_proj" : j == 1 ? "up_proj" : "down_proj");
      total += (j < 2 ? fg : fd) + ld.T.get(n + ".weight_scale.nvfp4_csf_exceptions").bytes;
    }
  // weights: stage through pinned memory in two halves (w13, w2)
  stg.ensure(std::max({w13s * E, w2s * E, total}));
  for (int e = 0; e < E; e++) {
    std::string b = p + "mlp.experts." + std::to_string(ex0 + e) + ".";
    auto& g = ld.get(b + "gate_proj.weight", "U8");
    auto& u = ld.get(b + "up_proj.weight", "U8");
    if (g.bytes != w13s / 2 || u.bytes != w13s / 2) DIE("expert gate/up size");
    memcpy(stg.h + e * w13s, g.data, g.bytes);
    memcpy(stg.h + e * w13s + w13s / 2, u.data, u.bytes);
    ld.T.release(g);
    ld.T.release(u);
  }
  CK(cudaMemcpy(l.w13, stg.h, w13s * E, cudaMemcpyHostToDevice));
  for (int e = 0; e < E; e++) {
    auto& d = ld.get(p + "mlp.experts." + std::to_string(ex0 + e) + ".down_proj.weight", "U8");
    if (d.bytes != w2s) DIE("expert down size");
    memcpy(stg.h + e * w2s, d.data, d.bytes);
    ld.T.release(d);
  }
  CK(cudaMemcpy(l.w2, stg.h, w2s * E, cudaMemcpyHostToDevice));
  ld.bytes += (w13s + w2s) * E;
  // scales
  size_t off = 0;
  for (int e = 0; e < E; e++)
    for (int j = 0; j < 3; j++) {
      std::string n = p + "mlp.experts." + std::to_string(ex0 + e) + "." + (j == 0 ? "gate_proj" : j == 1 ? "up_proj" : "down_proj");
      auto& fx = ld.get(n + ".weight_scale.nvfp4_csf_fixed", "U8");
      auto& ex = ld.get(n + ".weight_scale.nvfp4_csf_exceptions", "U32");
      size_t want = j < 2 ? fg : fd;
      if (fx.bytes != want) DIE("%s: csf fixed %zu != %zu", n.c_str(), fx.bytes, want);
      memcpy(stg.h + off, fx.data, fx.bytes);
      size_t eo = off + fx.bytes;
      memcpy(stg.h + eo, ex.data, ex.bytes);
      exs.push_back({off, (int)(ex.bytes / 4), j < 2 ? I : H, j < 2 ? H / 16 : I / 16, j == 1 ? I : 0,
                     (j < 2 ? sf13s : sf2s) * e, j == 2});
      off = eo + ex.bytes;
      ld.T.release(fx);
      ld.T.release(ex);
      float ws2 = ld.scalar(n + ".weight_scale_2"), ins = ld.scalar(n + ".input_scale");
      if (j == 0) g13[e] = ws2, a13[e] = ins;
      else if (j == 1) {
        if (ws2 != g13[e]) DIE("expert %d: gate/up weight_scale_2 differ", e);
        a13[e] = std::max(a13[e], ins);
      } else g2[e] = ws2, a2[e] = ins;
    }
  CK(cudaMemcpy(stg.d, stg.h, off, cudaMemcpyHostToDevice));
  for (auto& x : exs) {
    uint8_t* outp = (x.down ? l.sf2 : l.sf13) + x.sfbase;
    size_t fsz = (size_t)(x.rows / 16) * 16 * (1 + x.cols / 2);
    k_csf_decode(stg.d + x.off, (const uint32_t*)(stg.d + x.off + fsz), x.n, x.rows, x.cols, x.row0, outp, st);
  }
  CK(cudaStreamSynchronize(st));
  ld.bytes += (sf13s + sf2s) * E;
  std::vector<float> gi13(NEXP, 1.f), gi2(NEXP, 1.f), al13(NEXP, 0.f), al2(NEXP, 0.f);  // indexed by global expert
  for (int e = 0; e < E; e++) {
    gi13[ex0 + e] = 1.f / a13[e];
    gi2[ex0 + e] = 1.f / a2[e];
    al13[ex0 + e] = g13[e] * a13[e];
    al2[ex0 + e] = g2[e] * a2[e];
  }
  auto upf = [](const std::vector<float>& v) {
    float* d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  };
  l.gin13 = upf(gi13);
  l.gin2 = upf(gi2);
  l.alpha13 = upf(al13);
  l.alpha2 = upf(al2);
  std::vector<float> a(gi13.begin() + ex0, gi13.begin() + ex1), b(gi2.begin() + ex0, gi2.begin() + ex1);
  std::nth_element(a.begin(), a.begin() + a.size() / 2, a.end());
  std::nth_element(b.begin(), b.begin() + b.size() / 2, b.end());
  g_gin13_med = a[a.size() / 2];
  g_gin2_med = b[b.size() / 2];
}

#ifdef Q4NV
// Routed experts of a ModelOpt NVFP4 W4A4 checkpoint (RadixArk/Qwen4-35B-A3B-NVFP4, 2026-12-04): fp4 weights, plain e4m3
// block scales (reordered into the atom layout), weight_scale_2 and static input_scale per linear, as load_experts uses them.
void load_experts_mo(Loader& ld, const std::string& p, FnLayer& l, cudaStream_t st) {
  const int E = NEXP, I = MOE_I, H = HID;
  const size_t w13s = (size_t)2 * I * H / 2, w2s = (size_t)H * I / 2;
  const size_t sf13s = sf_bytes(2 * I, H), sf2s = sf_bytes(H, I);
  l.w13 = dalloc<uint8_t>(w13s * E);
  l.w2 = dalloc<uint8_t>(w2s * E);
  l.sf13 = dalloc<uint8_t>(sf13s * E);
  l.sf2 = dalloc<uint8_t>(sf2s * E);
  uint8_t* tmp = dalloc<uint8_t>((size_t)2 * I * (H / 16));
  std::vector<float> gi13(E), gi2(E), al13(E), al2(E);
  for (int e = 0; e < E; e++) {
    const std::string b = p + "mlp.experts." + std::to_string(e) + ".";
    const char* nm[3] = {"gate_proj", "up_proj", "down_proj"};
    float ws[3], is[3];
    for (int j = 0; j < 3; j++) {
      auto& w = ld.get(b + nm[j] + ".weight", "U8");
      auto& s = ld.get(b + nm[j] + ".weight_scale");
      if (w.bytes != (j < 2 ? w13s / 2 : w2s)) DIE("%s%s: weight size %zu", b.c_str(), nm[j], w.bytes);
      if (s.dtype != "F8_E4M3") DIE("%s%s: weight_scale dtype %s", b.c_str(), nm[j], s.dtype.c_str());
      uint8_t* wd = j < 2 ? l.w13 + e * w13s + j * (w13s / 2) : l.w2 + e * w2s;
      CK(cudaMemcpy(wd, w.data, w.bytes, cudaMemcpyHostToDevice));
      CK(cudaMemcpy(tmp, s.data, s.bytes, cudaMemcpyHostToDevice));
      k_sf_reorder(tmp, (int)s.shape[0], (int)s.shape[1], j == 1 ? I : 0, j < 2 ? l.sf13 + e * sf13s : l.sf2 + e * sf2s, st);
      CK(cudaStreamSynchronize(st));
      ws[j] = ld.scalar(b + nm[j] + ".weight_scale_2");
      is[j] = ld.scalar(b + nm[j] + ".input_scale");
      ld.bytes += w.bytes + s.bytes;
      ld.T.release(w);
      ld.T.release(s);
    }
    if (ws[0] != ws[1]) DIE("expert %d: gate/up weight_scale_2 differ", e);
    const float a13 = std::max(is[0], is[1]);  // gate and up share one activation quantization
    gi13[e] = 1.f / a13, gi2[e] = 1.f / is[2];
    al13[e] = ws[0] * a13, al2[e] = ws[2] * is[2];
  }
  CK(cudaFree(tmp));
  auto upf = [](const std::vector<float>& v) {
    float* d = dalloc<float>(v.size());
    CK(cudaMemcpy(d, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
    return d;
  };
  l.gin13 = upf(gi13);
  l.gin2 = upf(gi2);
  l.alpha13 = upf(al13);
  l.alpha2 = upf(al2);
}
#endif

std::vector<std::string> list_shards(const std::string& dir) {
  std::vector<std::string> out;
  for (std::string d : {dir, dir + "/tensors"}) {
    DIR* dp = opendir(d.c_str());
    if (!dp) continue;
    while (auto* e = readdir(dp)) {
      std::string n = e->d_name;
      if (n.size() > 12 && n.substr(n.size() - 12) == ".safetensors") out.push_back(d + "/" + n);
    }
    closedir(dp);
  }
  std::sort(out.begin(), out.end());
  return out;
}
// Pull the PLE table (24 GiB, 128 shards of fp4 rows + scales) into the page cache with parallel reads, so the
// per-step host gather never faults to disk (a cold table cost ~35 ms per decode cycle in serial page faults).
// Returns the fraction of pages resident afterwards (sampled with mincore).
double ple_warm(const uint8_t* const* w, const uint8_t* const* s, size_t wbytes, size_t sbytes, int n) {
  std::vector<std::pair<const uint8_t*, size_t>> rg;
  for (int i = 0; i < n; i++) rg.push_back({w[i], wbytes}), rg.push_back({s[i], sbytes});
  std::atomic<int> next{0};
  std::atomic<long long> sink{0};
  auto work = [&] {
    long long acc = 0;
    for (int i; (i = next++) < (int)rg.size();) {
      uintptr_t a = (uintptr_t)rg[i].first & ~(uintptr_t)4095;
      size_t l = (uintptr_t)rg[i].first + rg[i].second - a;
      madvise((void*)a, l, MADV_WILLNEED);
      for (size_t o = 0; o < l; o += 4096) acc += ((const volatile uint8_t*)a)[o];
      madvise((void*)a, l, MADV_RANDOM);  // later gathers touch single rows: no readahead
    }
    sink += acc;
  };
  std::vector<std::thread> th;
  for (int t = 0; t < 16; t++) th.emplace_back(work);
  for (auto& t : th) t.join();
  size_t res = 0, tot = 0;
  for (auto& r : rg) {
    uintptr_t a = (uintptr_t)r.first & ~(uintptr_t)4095;
    size_t l = (uintptr_t)r.first + r.second - a, np = (l + 4095) / 4096;
    std::vector<unsigned char> v(np);
    if (mincore((void*)a, l, v.data()) == 0)
      for (auto c : v) res += c & 1;
    tot += np;
  }
  return tot ? (double)res / tot : 0;
}
// Persistent worker pool for host-side gathers: pool_for(n, f) runs f over [0, n) split across the workers.
struct Pool {
  std::vector<std::thread> th;
  std::mutex mu;
  std::condition_variable cv, done;
  std::function<void(size_t, size_t)> fn;
  size_t n = 0, chunk = 0;
  std::atomic<size_t> next{0};
  int gen = 0, busy = 0;
  bool stop = false;
  explicit Pool(int nt) {
    for (int t = 0; t < nt; t++)
      th.emplace_back([this] {
        int seen = 0;
        while (true) {
          {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return stop || gen != seen; });
            if (stop) return;
            seen = gen;
          }
          run();
          std::lock_guard<std::mutex> lk(mu);
          if (--busy == 0) done.notify_all();
        }
      });
  }
  void run() {
    for (size_t a; (a = next.fetch_add(chunk)) < n;) fn(a, std::min(n, a + chunk));
  }
  void parallel(size_t n_, size_t chunk_, const std::function<void(size_t, size_t)>& f) {
    {
      std::lock_guard<std::mutex> lk(mu);
      fn = f;
      n = n_;
      chunk = chunk_;
      next = 0;
      busy = (int)th.size();
      gen++;
    }
    cv.notify_all();
    run();
    std::unique_lock<std::mutex> lk(mu);
    done.wait(lk, [&] { return busy == 0; });
  }
};
void pool_for(size_t n, const std::function<void(size_t, size_t)>& f, size_t serial_max = 16) {
  static int nt = env_int("PLE_THREADS", 16);
  if (n <= serial_max || nt <= 1) return f(0, n);
  static Pool* pool = new Pool(nt - 1);  // + the calling thread; leaked: never joined, exit() ends the workers
  pool->parallel(n, std::max<size_t>(1, std::min<size_t>(16, n / (2 * nt))), f);
}
// One helper thread runs the table work in order (read-ahead touches, then the step's gather), so the GPU can run the
// draft passes and layer 0 meanwhile. It is the only user of the pool. Leaked, like the pool.
struct PleHelper {
  std::mutex mu;
  std::condition_variable cv, idle;
  std::deque<std::function<void()>> q;
  bool busy = false;
  PleHelper() {
    std::thread([this] {
      for (;;) {
        std::function<void()> f;
        {
          std::unique_lock<std::mutex> lk(mu);
          cv.wait(lk, [&] { return !q.empty(); });
          f = std::move(q.front());
          q.pop_front();
          busy = true;
        }
        f();
        std::lock_guard<std::mutex> lk(mu);
        busy = false;
        if (q.empty()) idle.notify_all();
      }
    }).detach();
  }
  void push(std::function<void()> f) {
    std::lock_guard<std::mutex> lk(mu);
    q.push_back(std::move(f));
    cv.notify_one();
  }
  void wait() {
    std::unique_lock<std::mutex> lk(mu);
    idle.wait(lk, [&] { return q.empty() && !busy; });
  }
};
PleHelper& ple_helper() {
  static PleHelper* h = new PleHelper();
  return *h;
}
void drop_cache(const std::vector<std::string>& files) {
  for (auto& f : files) {
    int fd = ::open(f.c_str(), O_RDONLY);
    if (fd >= 0) {
      posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
      ::close(fd);
    }
  }
}
}  // namespace

#ifdef Q4
namespace {
// One layer's MoE of Qwen4-35B-A3B-FP8 (target layers and the MTP layer): e4m3 experts as stored, fp32 block scales.
void load_experts_fp8(Loader& ld, const std::string& p, FnLayer& l) {
  const size_t w13s = (size_t)2 * MOE_I * HID, w2s = (size_t)HID * MOE_I;
  const int s13n = (2 * MOE_I / 128) * (HID / 128), s2n = (HID / 128) * (MOE_I / 128);
  l.w13 = dalloc<uint8_t>(w13s * NEXP);
  l.w2 = dalloc<uint8_t>(w2s * NEXP);
  l.s13 = dalloc<float>((size_t)s13n * NEXP);
  l.s2 = dalloc<float>((size_t)s2n * NEXP);
  std::vector<float> h13((size_t)s13n * NEXP), h2((size_t)s2n * NEXP);
  for (int e = 0; e < NEXP; e++) {
    const std::string b = p + "mlp.experts." + std::to_string(e) + ".";
    const char* nm[3] = {"gate_proj", "up_proj", "down_proj"};
    for (int j = 0; j < 3; j++) {
      auto& w = ld.get(b + nm[j] + ".weight", "F8_E4M3");
      auto& s = ld.get(b + nm[j] + ".weight_scale_inv", "F32");
      const size_t want = j < 2 ? w13s / 2 : w2s;
      const int ns = j < 2 ? s13n / 2 : s2n;
      if (w.bytes != want || s.numel() != ns || s.shape[0] != (j < 2 ? MOE_I / 128 : HID / 128))
        DIE("%s%s: shape (want 128x128 block FP8)", b.c_str(), nm[j]);
      uint8_t* dst = j < 2 ? l.w13 + w13s * e + w13s / 2 * j : l.w2 + w2s * e;
      CK(cudaMemcpy(dst, w.data, w.bytes, cudaMemcpyHostToDevice));
      memcpy(j < 2 ? h13.data() + (size_t)s13n * e + ns * j : h2.data() + (size_t)s2n * e, s.data, s.bytes);
      ld.bytes += w.bytes + s.bytes;
      ld.T.release(w);
      ld.T.release(s);
    }
  }
  CK(cudaMemcpy(l.s13, h13.data(), h13.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(l.s2, h2.data(), h2.size() * 4, cudaMemcpyHostToDevice));
}
#ifdef Q4NV
// MTP experts of RadixArk/Qwen4-35B-A3B-NVFP4: bf16, stacked (experts.gate_up_proj [E][2I][H], experts.down_proj [E][H][I]).
// Quantized here to e4m3 with fp32 128x128 block scales (weight = q * scale), the layout load_experts_fp8 produces, so the
// MTP layer runs on the FP8 expert path. Drafts only: their precision changes acceptance, never the verified output.
void load_experts_bf16_fp8(Loader& ld, const std::string& p, FnLayer& l) {
  const size_t w13s = (size_t)2 * MOE_I * HID, w2s = (size_t)HID * MOE_I;
  const int s13n = (2 * MOE_I / 128) * (HID / 128), s2n = (HID / 128) * (MOE_I / 128);
  auto& gu = ld.get(p + "mlp.experts.gate_up_proj", "BF16");
  auto& dn = ld.get(p + "mlp.experts.down_proj", "BF16");
  if (gu.numel() != w13s * NEXP || dn.numel() != w2s * NEXP) DIE("%s: stacked MTP expert shapes", p.c_str());
  std::vector<uint8_t> q13(w13s * NEXP), q2(w2s * NEXP);
  std::vector<float> h13((size_t)s13n * NEXP), h2((size_t)s2n * NEXP);
  auto quant = [](const uint16_t* src, int R, int C, uint8_t* dst, float* sc) {  // one [R][C] matrix, 128x128 blocks
    for (int br = 0; br < R / 128; br++)
      for (int bc = 0; bc < C / 128; bc++) {
        float amax = 0.f;
        for (int r = br * 128; r < br * 128 + 128; r++)
          for (int c = bc * 128; c < bc * 128 + 128; c++) amax = std::max(amax, fabsf(bf2f(src[(size_t)r * C + c])));
        const float scale = amax > 0.f ? amax / 448.f : 1.f;
        sc[br * (C / 128) + bc] = scale;
        for (int r = br * 128; r < br * 128 + 128; r++)
          for (int c = bc * 128; c < bc * 128 + 128; c++) {
            __nv_fp8_e4m3 v(bf2f(src[(size_t)r * C + c]) / scale);
            dst[(size_t)r * C + c] = *(uint8_t*)&v;
          }
      }
  };
  const uint16_t* g = (const uint16_t*)gu.data;
  const uint16_t* d = (const uint16_t*)dn.data;
  std::vector<std::thread> th;
  for (int t = 0; t < 16; t++)
    th.emplace_back([&, t] {
      for (int e = t; e < NEXP; e += 16) {
        quant(g + w13s * e, 2 * MOE_I, HID, q13.data() + w13s * e, h13.data() + (size_t)s13n * e);
        quant(d + w2s * e, HID, MOE_I, q2.data() + w2s * e, h2.data() + (size_t)s2n * e);
      }
    });
  for (auto& x : th) x.join();
  l.w13 = dalloc<uint8_t>(w13s * NEXP);
  l.w2 = dalloc<uint8_t>(w2s * NEXP);
  l.s13 = dalloc<float>((size_t)s13n * NEXP);
  l.s2 = dalloc<float>((size_t)s2n * NEXP);
  CK(cudaMemcpy(l.w13, q13.data(), q13.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(l.w2, q2.data(), q2.size(), cudaMemcpyHostToDevice));
  CK(cudaMemcpy(l.s13, h13.data(), h13.size() * 4, cudaMemcpyHostToDevice));
  CK(cudaMemcpy(l.s2, h2.data(), h2.size() * 4, cudaMemcpyHostToDevice));
  ld.bytes += gu.bytes + dn.bytes;
  ld.T.release(gu);
  ld.T.release(dn);
}
#endif
// the layer's bf16 linears (target layers and the MTP layer)
void load_dense_q4(Loader& ld, const std::string& p, FnLayer& l) {
  if (l.gdn) {
    const std::string a = p + "linear_attn.";
    l.b_qkvz = ld.bfcat({a + "in_proj_qkv.weight", a + "in_proj_z.weight", a + "in_proj_b.weight", a + "in_proj_a.weight"}, GDN_N);
    l.b_out = ld.bfcat({a + "out_proj.weight"}, HID);
  } else {
    const std::string a = p + "self_attn.";
    l.b_qkv = ld.bfcat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "indexer.index_qk_proj.weight"}, ATT_RW);
    l.b_o = ld.bfcat({a + "o_proj.weight"}, HID);
    l.qn = ld.bf(a + "q_norm.weight");
    l.kn = ld.bf(a + "k_norm.weight");
    l.iqn = ld.bf(a + "indexer.q_layernorm.weight");
    l.ikn = ld.bf(a + "indexer.k_layernorm.weight");
  }
  const std::string m = p + "mlp.";
  l.router = ld.bfcat({m + "gate.weight", m + "shared_expert_gate.weight"}, ROUTER_N);
  l.b_shg = ld.bfcat({m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight"}, 2 * MOE_I);
  l.b_shd = ld.bfcat({m + "shared_expert.down_proj.weight"}, HID);
  if (g_q4_d8) {
    if (l.gdn) {
      l.qkvz = mx8_dev(l.b_qkvz, GDN_N, HID, &l.f_qkvz);
      l.out = mx8_dev(l.b_out, HID, GDN_Z, &l.f_out);
    } else {
      l.qkv = mx8_dev(l.b_qkv, ATT_RW, HID, &l.f_qkv);
      l.o = mx8_dev(l.b_o, HID, ATT_QH * ATT_D, &l.f_o);
    }
    l.sh_gu = mx8_dev(l.b_shg, 2 * MOE_I, HID, &l.f_shg);
    l.sh_dn = mx8_dev(l.b_shd, HID, MOE_I, &l.f_shd);
  }
}
}  // namespace
#endif

void Model::load(const std::string& dir, int max_rows_, int max_logits_, int max_slots_, size_t kv_bytes, int n_snap_) {
  auto t0 = std::chrono::steady_clock::now();
  n_snap = n_snap_;
  max_rows = max_rows_;
  max_logits = max_logits_;
  max_slots = max_slots_;
  // Load on the legacy default stream: the loader mixes cudaMemcpy/cudaMemset (legacy stream) with conversion kernels,
  // and on a non-blocking stream those are unordered (a late memset of the MX scales randomly corrupted the MTP head).
  st = 0;
  ep_init();
  auto files = list_shards(dir);
  if (files.empty()) DIE("no safetensors in %s", dir.c_str());
  for (auto& f : files) T.open(f);
  Loader ld{T, st};
  const std::string P = "model.language_model.";
#ifdef Q4
  // The kernels apply Qwen's zero-centred norms as (1 + w), so the checkpoint must store w, as Qwen's releases do. Some
  // conversions store them folded (1 + w: mlx-lm's qwen4_moe; the Mac loader detects both, cf8dd72, 5 Dec 2026), and read
  // as w every reply is noise. The median of the layers' hc_norm medians decides: ~-0.06 for w, ~0.94 folded.
  {
    std::vector<float> meds;
    for (auto& [k, s] : T.t) {
      if (k.size() < 15 || k.compare(k.size() - 15, 15, ".hc_norm.weight") || k.find(".layers.") == std::string::npos) continue;
      std::vector<float> v(s.numel());
      if (s.dtype == "BF16") for (size_t i = 0; i < v.size(); i++) v[i] = bf2f(((const uint16_t*)s.data)[i]);
      else if (s.dtype == "F32") memcpy(v.data(), s.data, v.size() * 4);
      else continue;
      if (v.empty()) continue;
      std::nth_element(v.begin(), v.begin() + v.size() / 2, v.end());
      meds.push_back(v[v.size() / 2]);
    }
    if (!meds.empty()) {
      std::nth_element(meds.begin(), meds.begin() + meds.size() / 2, meds.end());
      const float m = meds[meds.size() / 2];
      if (m > 0.7f)
        DIE("%s stores the zero-centred norms folded (1 + w; hc_norm median %.3f over %zu layers), e.g. a conversion made "
            "with mlx-lm: inferd on the Spark reads Qwen's layout (w). Use Qwen's checkpoint or a GGUF.", dir.c_str(), m, meds.size());
      if (m >= 0.3f)
        fprintf(stderr, "inferd: warning: hc_norm weights (median %.3f over %zu layers) do not say whether the zero-centred "
                "norms are stored as w (assumed) or 1 + w\n", m, meds.size());
      else
        fprintf(stderr, "inferd: zero-centred norms stored as w (hc_norm median %.3f over %zu layers)\n", m, meds.size());
    }
  }
#endif
  embed = ld.bf(P + "embed_tokens.weight");
  lm_head = ld.bf("lm_head.weight");
  auto load_hc = [&](const std::string& p, bool inject) {
    HcW w;
    std::vector<std::string> dn = {p + "input_mix_weight_down.weight"};
    if (inject) dn.push_back(p + "block_inject_weight.weight");
    w.dn = ld.bfcat(dn, HC_DN);
    w.up = ld.bf(p + "input_mix_weight_up.weight");
    w.norm = ld.f32(p + "hc_norm.weight");
    return w;
  };
  mixer = load_hc(P + "hyper_connection_mixer.", false);
  L.resize(n_layers);
  ExpertStage stg;
  int n_att = 0, n_gdn = 0;
  for (int i = 0; i < n_layers; i++) {
    FnLayer& l = L[i];
    std::string p = P + "layers." + std::to_string(i) + ".";
    l.gdn = (i % 4) != 3;
    l.ahc = load_hc(p + "attn_hyper_connection.", true);
    l.mhc = load_hc(p + "mlp_hyper_connection.", true);
#ifdef Q4
    load_dense_q4(ld, p, l);
#ifdef Q4NV
    load_experts_mo(ld, p, l, st);
#else
    load_experts_fp8(ld, p, l);
#endif
    if (l.gdn) {
      std::string a = p + "linear_attn.";
      l.convw = ld.bf(a + "conv1d.weight");
      auto& as = T.get(a + "A_log");
      std::vector<float> v(as.numel());
      for (size_t j = 0; j < v.size(); j++) v[j] = -expf(bf2f(((const uint16_t*)as.data)[j]));
      l.negA = dalloc<float>(v.size());
      CK(cudaMemcpy(l.negA, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
      l.dtb = ld.f32(a + "dt_bias");
      l.gnorm = ld.bf(a + "norm.weight");
      n_gdn++;
    } else {
      n_att++;
    }
#else
    if (l.gdn) {
      std::string a = p + "linear_attn.";
      l.qkvz = ld.mx8({a + "in_proj_qkv", a + "in_proj_z", a + "in_proj_b", a + "in_proj_a"});
      if (l.qkvz.N != GDN_N) DIE("gdn in_proj width %d", l.qkvz.N);
      l.out = ld.mx8({a + "out_proj"});
      l.convw = ld.bf(a + "conv1d.weight");
      {
        auto& s = T.get(a + "A_log");
        std::vector<float> v(s.numel());
        for (size_t j = 0; j < v.size(); j++) v[j] = -expf(bf2f(((const uint16_t*)s.data)[j]));
        l.negA = dalloc<float>(v.size());
        CK(cudaMemcpy(l.negA, v.data(), v.size() * 4, cudaMemcpyHostToDevice));
      }
      l.dtb = ld.f32(a + "dt_bias");
      l.gnorm = ld.bf(a + "norm.weight");
      n_gdn++;
    } else {
      std::string a = p + "self_attn.";
      l.qkv = ld.mx8({a + "q_proj", a + "k_proj", a + "v_proj", a + "indexer.index_qk_proj"});
      if (l.qkv.N != ATT_RW) DIE("qkv width %d != %d", l.qkv.N, ATT_RW);
      l.o = ld.mx8({a + "o_proj"});
      l.qn = ld.bf(a + "q_norm.weight");
      l.kn = ld.bf(a + "k_norm.weight");
      l.iqn = ld.bf(a + "indexer.q_layernorm.weight");
      l.ikn = ld.bf(a + "indexer.k_layernorm.weight");
      n_att++;
    }
    std::string m = p + "mlp.";
    l.router = ld.bfcat({m + "gate.weight", m + "shared_expert_gate.weight"}, ROUTER_N);
    l.sh_gu = ld.mx8({m + "shared_expert.gate_proj", m + "shared_expert.up_proj"});
    l.sh_dn = ld.mx8({m + "shared_expert.down_proj"});
    load_experts(ld, p, l, stg, st, e0, e1);
#endif
    std::string pl = p + "ple.";
    if (T.has(pl + "key_proj.weight")) {
      l.ple = true;
      l.ple_kv = ld.bfcat({pl + "key_proj.weight", pl + "value_proj.weight"}, HCW + HID);
      l.ple_nk = ld.f32(pl + "norm_key.weight");
      l.ple_nq = ld.f32(pl + "norm_query.weight");
      l.ple_nc = ld.f32(pl + "norm_conv.weight");
      l.ple_conv = ld.bf(pl + "conv1d.weight");
      std::string e = pl + "ple_embedding.";
      auto i64 = [&](const std::string& k, long long* out, int n) {
        auto& s = T.get(k);
        if (s.dtype != "I64" || s.numel() != n) DIE("%s", k.c_str());
        memcpy(out, s.data, n * 8);
      };
      i64(e + "layer_multipliers", ple_mult, 3);
      i64(e + "ngram_heads_vocab_sizes", ple_vs, PLE_H);
      i64(e + "ngram_heads_offsets", ple_off, PLE_H);
#ifdef Q4
      ple_g = ld.scalar(e + "ngram_embedding.weight_scale");
      for (int s = 0; s < PLE_NSHARD; s++) {
        auto& w = T.get(e + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
        if (w.dtype != "F8_E4M3" || w.shape[0] != PLE_SHARD || w.shape[1] != PLE_ROWB) DIE("ple shard %d shape", s);
        ple_w[s] = w.data;
        ple_s[s] = w.data;  // (no per-row scales)
      }
#else
      ple_g = ld.scalar(e + "ngram_embedding.weight_scale_2");
      for (int s = 0; s < PLE_NSHARD; s++) {
        auto& w = T.get(e + "ngram_embedding.shard_" + std::to_string(s) + ".weight");
        auto& sc = T.get(e + "ngram_embedding.shard_" + std::to_string(s) + ".weight_scale");
        if (w.shape[0] != PLE_SHARD || w.shape[1] != 80 || sc.shape[1] != 10) DIE("ple shard %d shape", s);
        ple_w[s] = w.data;
        ple_s[s] = sc.data;
      }
#endif
    }
    if (i % 4 == 3) {
      drop_cache(files);
      fprintf(stderr, "  layer %d loaded (%.1f GB, %.0f s)\n", i, ld.bytes / 1e9,
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
    }
  }
  has_mtp = env_int("MTP", 1) && ep_rank == 0 && T.has("mtp.fc_embedding.weight");
  if (has_mtp) {
    std::string q = "mtp.", p = q + "layers.0.", a = p + "self_attn.", m = p + "mlp.";
    mtp.nemb = ld.bf(q + "pre_fc_norm_embedding.weight");
    mtp.nhid = ld.bf(q + "pre_fc_norm_hidden.weight");
    mtp.fce = ld.bf(q + "fc_embedding.weight");
    mtp.fch = ld.bf(q + "fc_hidden.weight");
    mtp.mixer = load_hc(q + "hyper_connection_mixer.", false);
    FnLayer& l = mtp.l;
    l.ahc = load_hc(p + "attn_hyper_connection.", true);
    l.mhc = load_hc(p + "mlp_hyper_connection.", true);
#ifdef Q4
    l.gdn = false;
    load_dense_q4(ld, p, l);
#ifdef Q4NV
    load_experts_bf16_fp8(ld, p, l);
#else
    load_experts_fp8(ld, p, l);
#endif
#else
    mtp.bf = env_int("MTP_BF16", 0);
    if (mtp.bf) {
      mtp.qkv = ld.bfcat({a + "q_proj.weight", a + "k_proj.weight", a + "v_proj.weight", a + "indexer.index_qk_proj.weight"}, ATT_RW);
      mtp.o = ld.bfcat({a + "o_proj.weight"}, HID);
    } else {
      l.qkv = mx8_from_bf16(ld, {a + "q_proj", a + "k_proj", a + "v_proj", a + "indexer.index_qk_proj"}, st);
      if (l.qkv.N != ATT_RW) DIE("mtp qkv width");
      l.o = mx8_from_bf16(ld, {a + "o_proj"}, st);
    }
    l.qn = ld.bf(a + "q_norm.weight");
    l.kn = ld.bf(a + "k_norm.weight");
    l.iqn = ld.bf(a + "indexer.q_layernorm.weight");
    l.ikn = ld.bf(a + "indexer.k_layernorm.weight");
    l.router = ld.bfcat({m + "gate.weight", m + "shared_expert_gate.weight"}, ROUTER_N);
    if (mtp.bf) {
      mtp.sh_gu = ld.bfcat({m + "shared_expert.gate_proj.weight", m + "shared_expert.up_proj.weight"}, 2 * MOE_I);
      mtp.sh_dn = ld.bfcat({m + "shared_expert.down_proj.weight"}, HID);
    } else {
      l.sh_gu = mx8_from_bf16(ld, {m + "shared_expert.gate_proj", m + "shared_expert.up_proj"}, st);
      l.sh_dn = mx8_from_bf16(ld, {m + "shared_expert.down_proj"}, st);
    }
    load_experts_plain(ld, p, l, st, mtp.bf ? &mtp.sf13 : nullptr, &mtp.sf2, &mtp.ws13, &mtp.ws2);
    if (mtp.bf)
      fprintf(stderr, "  MTP head: checkpoint precision (MTP_BF16=1: bf16 attention + shared expert, W4A16 experts)\n");
#endif
    fprintf(stderr, "  MTP head loaded (expert input global scales %.1f / %.1f)\n", g_gin13_med, g_gin2_med);
  }
  mtp_fold = env_int("MTP_FOLD", 1);
  lm8_all = env_int("LM8", 0) && ep_rank == 0;  // MXFP8 lm_head for the target too (as vLLM's VLLM_MXFP8_LM_HEAD)
  if ((has_mtp && env_int("MTP_LM8", MTP_LM8_DEF)) || lm8_all) {
    lm8.N = VOCAB;
    lm8.K = HID;
    lm8.q = dalloc<fp8>((size_t)VOCAB * HID);
    lm8.sf = dalloc<uint8_t>(sf32_bytes(VOCAB, HID));
    CK(cudaMemset(lm8.sf, 127, sf32_bytes(VOCAB, HID)));
    for (int r0 = 0; r0 < VOCAB; r0 += 32768)  // grid.y <= 65535 rows per launch; chunks align to 128-row SF atoms
      k_quant_mx8(lm_head + (size_t)r0 * HID, HID, std::min(32768, VOCAB - r0), HID, lm8.q + (size_t)r0 * HID,
                  lm8.sf + sf32_offset_host(r0, 0, HID), st);
    CK(cudaGetLastError());
    if (lm8_all) {  // the bf16 copy is no longer read: give its 1.27 GB back (page cache for the PLE table)
      CK(cudaDeviceSynchronize());
      CK(cudaFree(lm_head));
      DevMem::total() -= align_up((size_t)VOCAB * HID * 2, 256);
      lm_head = nullptr;
    }
  }
  lm8d = lm8;
  if (lm8.q) {  // ids are not frequency sorted, but 99.5-99.9% of real tokens lie below 98304
    int v = env_int("MTP_VOCAB", 98304);  // MTP_VOCAB=248320: no cut
    if (v < VOCAB) {
      if (v < 1024 || v % 128) DIE("MTP_VOCAB %d: must be a multiple of 128, >= 1024", v);
      lm8d.N = v;
    }
  }
  // HC8=1: hyper-connection dn / up weights of every layer, the final mixer and the MTP layer in fp8 (per-row scale);
  // HC8=2: the MTP layer's only (drafts only, so the committed tokens do not change). Steps of up to HC8_ROWS (256) rows run
  // the fp8 skinny kernel in 128-row pieces; larger steps (prefill chunks) dequantize into hc_deq (q * scale rounded to bf16)
  // and run the bf16 GEMM, so a prefill chunk rounds the weights a little differently from a decode step.
  if (const int hc8 = env_int("HC8", 0)) {
    std::vector<HcW*> ws;
    // HC8_KEEP=1 (default, 2026-12-05): keep a bf16 copy of the fp8-rounded weights for > 128-row steps instead of
    // dequantising per call (deq_fp8rows was ~4.6 ms per 64-sequence verify cycle); identical bits, +0.7 GB
    const bool hc8_keep = env_int("HC8_KEEP", 1);
    if (hc8 == 1) {
      ws.push_back(&mixer);
      for (auto& l : L) ws.push_back(&l.ahc), ws.push_back(&l.mhc);
    }
    if (has_mtp) ws.push_back(&mtp.mixer), ws.push_back(&mtp.l.ahc), ws.push_back(&mtp.l.mhc);
    size_t freed = 0;
    for (HcW* w : ws) {
      if (!w->dn || !w->up) continue;
      w->dn8 = dalloc<uint8_t>((size_t)HC_DN * HCW), w->dn8s = dalloc<float>(HC_DN);
      w->up8 = dalloc<uint8_t>((size_t)HCW * HC_LR), w->up8s = dalloc<float>(HCW);
      k_quant_fp8(w->dn, HC_DN, HCW, (fp8*)w->dn8, w->dn8s, st);
      k_quant_fp8(w->up, HCW, HC_LR, (fp8*)w->up8, w->up8s, st);
      CK(cudaDeviceSynchronize());
      if (hc8_keep) {  // the fp8 values dequantised once into the bf16 buffers: > 128-row steps read them (same bits)
        deq_fp8rows_kernel<<<HC_DN, 256, 0, st>>>(w->dn8, w->dn8s, HCW, w->dn);
        deq_fp8rows_kernel<<<HCW, 256, 0, st>>>(w->up8, w->up8s, HC_LR, w->up);
        CK(cudaDeviceSynchronize());
        w->deq = true;
        continue;
      }
      CK(cudaFree(w->dn));
      CK(cudaFree(w->up));
      w->dn = w->up = nullptr;
      freed += align_up((size_t)HC_DN * HCW * 2, 256) + align_up((size_t)HCW * HC_LR * 2, 256);
    }
    DevMem::total() -= freed;
    hc_deq = dalloc<bf16>(std::max((size_t)HC_DN * HCW, (size_t)HCW * HC_LR));
    fprintf(stderr, "  HC8=%d: %zu hyper-connection weight pairs in fp8 (%.2f GB bf16 freed)\n", hc8, ws.size(), freed / 1e9);
  }
  if (const char* vf = getenv("MTP_VMAP"); vf && *vf && lm8.q && has_mtp) {
    std::vector<int> ids;
    FILE* f = fopen(vf, "r");
    if (!f) DIE("MTP_VMAP: cannot open %s", vf);
    for (int x; fscanf(f, "%d", &x) == 1;) {
      if (x < 0 || x >= VOCAB) DIE("MTP_VMAP: id %d out of range", x);
      ids.push_back(x);
    }
    fclose(f);
    if (ids.empty() || ids.size() % 128) DIE("MTP_VMAP: %zu ids, need a multiple of 128", ids.size());
    vmap_n = (int)ids.size();
    d_vmap = dalloc<int>(vmap_n);
    CK(cudaMemcpy(d_vmap, ids.data(), vmap_n * 4, cudaMemcpyHostToDevice));
    lm8v.N = vmap_n, lm8v.K = HID;
    lm8v.q = dalloc<fp8>((size_t)vmap_n * HID);
    lm8v.sf = dalloc<uint8_t>(sf32_bytes(vmap_n, HID));
    vmap_gather_kernel<<<vmap_n, 128, 0, st>>>(lm8.q, lm8.sf, d_vmap, HID, lm8v.q, lm8v.sf);
    CK(cudaGetLastError());
    lm8d = lm8v;
    fprintf(stderr, "  MTP draft vocabulary: %d ids from %s\n", vmap_n, vf);
  }
  CK(cudaDeviceSynchronize());
  CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
  drop_cache(files);
  double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  fprintf(stderr, "loaded %.2f GB of weights in %.1f s (%d attention, %d GDN layers); PLE table served from the page cache\n",
          ld.bytes / 1e9, secs, n_att, n_gdn);

  // ---- caches
  kv8 = env_int("KV8", 0);
  int n_kv = n_att + (has_mtp ? 1 : 0);  // the MTP layer has its own paged KV / indexer caches
  mtp_kv16 = has_mtp && kv8 && env_int("MTP_KV16", 1);
  auto esz_i = [&](int i) -> size_t { return kv8 && !(mtp_kv16 && i == n_kv - 1) ? 1 : 2; };
  size_t page_bytes = 0;
  for (int i = 0; i < n_kv; i++) page_bytes += 2 * ATT_KVH * PAGE * ATT_D * esz_i(i) + (PAGE + PAGE / 4) * IDX_D * 2;
  n_pages = (int)(kv_bytes / page_bytes);
  max_pages = cdiv(262144, PAGE);
  for (int i = 0; i < n_kv; i++) {
    kc.push_back(dalloc<uint8_t>((size_t)n_pages * ATT_KVH * PAGE * ATT_D * esz_i(i)));
    vc.push_back(dalloc<uint8_t>((size_t)n_pages * ATT_KVH * PAGE * ATT_D * esz_i(i)));
    idxk.push_back(dalloc<bf16>((size_t)n_pages * PAGE * IDX_D));
    cbk.push_back(dalloc<bf16>((size_t)n_pages * (PAGE / 4) * IDX_D));
  }
  max_ctx = env_int("MAX_CTX", 131072);
  maxb = max_ctx / QSA_RATIO;
  selw = cdiv(maxb, 32);
  {
    const char* e = getenv("STATE");
    std::string sv = e ? e : "fp32";
    state_dtype = sv == "bf16" ? 1 : sv == "fp16" ? 2 : 0;
  }
  int NS = max_slots + n_snap;
  for (int i = 0; i < n_gdn; i++) {
    gstate.push_back(dalloc<uint8_t>((size_t)NS * GDN_VH * GDN_DK * GDN_DV * state_esz()));
    cstate.push_back(dalloc<bf16>((size_t)NS * 3 * GDN_CONV));
    pconv.push_back(dalloc<bf16>((size_t)max_slots * MAXP * GDN_CONV));
    pend.push_back(dalloc<float>((size_t)max_slots * MAXP * GDN_VH * PEND_W));
  }
  ple_cs = dalloc<bf16>((size_t)NS * PLE_HIST * HCW);
  ple_pc = dalloc<bf16>((size_t)max_slots * MAXP * HCW);
  h_ple_tok.assign((size_t)NS * 2, eos);
  h_ple_ptok.assign((size_t)NS * MAXP, eos);
  h_recent.assign((size_t)NS * 2, eos);
  block_table = dalloc<int>((size_t)max_slots * max_pages);
  h_block_table.assign((size_t)max_slots * max_pages, 0);
  CK(cudaMemset(block_table, 0, (size_t)max_slots * max_pages * 4));
  fprintf(stderr, "KV pool (%s): %d pages x %d = %d tokens (%.1f GiB); GDN state %.1f GiB for %d slots\n",
          kv8 ? (mtp_kv16 ? "fp8, MTP layer bf16" : "fp8") : "bf16", n_pages, PAGE, n_pages * PAGE, (double)n_pages * page_bytes / (1 << 30),
          (double)n_gdn * NS * (GDN_VH * GDN_DK * GDN_DV * state_esz() + 3 * GDN_CONV * 2) / (1 << 30), NS);

  // ---- step buffers
  int R = max_rows, Rp = (int)align_up(R, 128), RK = R * TOPK;
  d_tok = dalloc<int>(R);
  d_rowseq = dalloc<int>(R);
  d_rowpos = dalloc<int>(R);
  d_rope3 = dalloc<int>(3 * (size_t)R);
  d_rope3s = dalloc<int>(3 * (size_t)R);
  d_seqslot = dalloc<int>(R);
  d_seqrow0 = dalloc<int>(R + 1);
  d_seqctx0 = dalloc<int>(R);
  d_lrows = dalloc<int>(max_logits);
  d_seqspec = dalloc<int>(R);
  d_seqnpend = dalloc<int>(R);
  d_seqchunk = dalloc<int>(R);
  for (int i = 0; i < NSTAGE; i++) {
    CK(cudaMallocHost(&h_pinned[i], sizeof(int) * (17 * R + 1 + max_logits)));
    CK(cudaMallocHost(&h_bt_pinned[i], sizeof(int) * (size_t)max_slots * max_pages));
    CK(cudaMallocHost(&h_ple_raw[i], (size_t)R * PLE_H * PLE_RAW));
    CK(cudaEventCreateWithFlags(&stage_ev[i], cudaEventDisableTiming));
  }
  d_ple_raw = dalloc<uint8_t>((size_t)R * PLE_H * PLE_RAW);
  hs = dalloc<bf16>((size_t)R * HCW);
  nrm = dalloc<bf16>((size_t)R * HCW);
  upb = dalloc<bf16>((size_t)R * HCW);
  dn = dalloc<bf16>((size_t)R * HC_DN);
  u = dalloc<bf16>((size_t)R * HC_LR);
  mixed = dalloc<bf16>((size_t)R * HID);
  bo = dalloc<bf16>((size_t)R * HID);
  inj = dalloc<float>((size_t)R * HC);
  big = dalloc<bf16>((size_t)R * std::max({GDN_N, ATT_RW, HCW + HID}));
  conv_out = dalloc<bf16>((size_t)R * GDN_CONV);
  abuf = dalloc<bf16>((size_t)R * 2 * GDN_VH);
  chist = dalloc<bf16>((size_t)R * 3 * GDN_CONV);
  mix = dalloc<bf16>((size_t)R * GDN_Z);
  qbuf = dalloc<bf16>((size_t)R * ATT_QH * ATT_D);
  xl = dalloc<bf16>((size_t)max_logits * HCW);
  pemb = dalloc<bf16>((size_t)R * HID);
  pgv = dalloc<bf16>((size_t)R * HCW);
  pgvn = dalloc<bf16>((size_t)R * HCW);
  phist = dalloc<bf16>((size_t)R * PLE_HIST * HCW);
  shs = dalloc<bf16>((size_t)R * HID);
  a8.q = dalloc<fp8>((size_t)Rp * HID);
  a8.sf = dalloc<uint8_t>(sf32_bytes(Rp, HID));
  a8b.q = dalloc<fp8>((size_t)Rp * GDN_Z);
  a8b.sf = dalloc<uint8_t>(sf32_bytes(Rp, GDN_Z));
  m_ids = dalloc<int>(RK);
  m_w = dalloc<float>(RK);
  m_sg = dalloc<float>(R);
  m_cnt = dalloc<int>(NEXP);
  m_offs = dalloc<int>(NEXP + 1);
  m_cur = dalloc<int>(NEXP);
  m_sfo13 = dalloc<long long>(NEXP + 1);
  m_sfo2 = dalloc<long long>(NEXP + 1);
  m_perm = dalloc<int>(RK);
  if (has_mtp && mtp.bf) {  // identity perm: the W4A16 route writes Y in (token, k) order
    std::vector<int> io(RK);
    for (int i = 0; i < RK; i++) io[i] = i;
    mtp.iota = dalloc<int>(RK);
    CK(cudaMemcpy(mtp.iota, io.data(), (size_t)RK * 4, cudaMemcpyHostToDevice));
    mtp.nact = dalloc<int>(1);
    mtp.group = env_int("MW4_GROUP", 0);  // grouped = naive at B<=8 (development notes 2026-11-25)
    if (RK < NEXP) DIE("MTP_BF16: m_rowexp too small for the active-expert list");
  }
  m_rowexp = dalloc<int>(RK);
  int atoms = RK / 128 + NEXP + 1;
  m_aq13 = dalloc<uint8_t>((size_t)RK * HID / 2);
  m_sfa13 = dalloc<uint8_t>((size_t)atoms * cdiv(HID / 16, 4) * 512);
  m_aq2 = dalloc<uint8_t>((size_t)RK * MOE_I / 2);
  m_sfa2 = dalloc<uint8_t>((size_t)atoms * cdiv(MOE_I / 16, 4) * 512);
  m_g1 = dalloc<bf16>((size_t)RK * 2 * MOE_I);
  m_y = dalloc<bf16>((size_t)RK * HID);
  m_s = dalloc<bf16>((size_t)R * HID);
#ifdef Q4
  q_offs = dalloc<int>(NEXP + 1);
  q_perm = dalloc<int>(RK);
  q_inv = dalloc<int>(RK);
  q_tiles = dalloc<int>(3 * (size_t)(RK + NEXP));
  q_ntiles = dalloc<int>(1);
  q_h = dalloc<bf16>((size_t)RK * MOE_I);
#endif
  iqb = dalloc<bf16>((size_t)R * IDX_H * IDX_D);
  qsa_scores = dalloc<float>((size_t)R * maxb);
  qsa_sel = dalloc<uint32_t>((size_t)R * selw);
  qsa_nbr = dalloc<int>(R);
  if (has_mtp) {
    mtp_prev = dalloc<bf16>((size_t)NS * HCW);
    CK(cudaMemset(mtp_prev, 0, (size_t)NS * HCW * 2));
    mtp_hs = dalloc<bf16>((size_t)R * HCW);
    mtp_hid = dalloc<bf16>((size_t)R * HCW);
    for (int** pp : {&md_tok, &md_rowseq, &md_rowpos, &md_seqslot, &md_seqctx0, &md_src, &md_pslot, &md_prow, &md_lrows,
                     &md_am})
      *pp = dalloc<int>(R);
    md_seqrow0 = dalloc<int>(R + 1);
    md_zero = dalloc<int>(R);
    md_p = dalloc<float>(R);
    md_samp = dalloc<DraftSamp>(R);
    md_qdst = dalloc<int>(R);
    md_qid = dalloc<int>((size_t)max_slots * MAXP * SAMPLE_QK);
    md_qp = dalloc<float>((size_t)max_slots * MAXP * SAMPLE_QK);
    CK(cudaMemset(md_zero, 0, R * 4));
    for (int i = 0; i < NSTAGE; i++) {
      CK(cudaMallocHost(&mh_pinned[i], sizeof(int) * (12 * R + 4)));
      CK(cudaEventCreateWithFlags(&mstage_ev[i], cudaEventDisableTiming));
    }
    mattn.init(1 << 15, 1 << 12);
    mattn.sparse_from = QSA_TOPB * QSA_RATIO + QSA_RATIO - 1;
  }
  logits = dalloc<bf16>((size_t)max_logits * VOCAB);
  d_argmax = dalloc<int>(max_logits);
  gemm_init(256 << 20);
#ifdef Q4
  if (g_q4_d8 && g_q4_gv) gemv_init(64 << 20);
#endif
  attn.init(1 << 16, 1 << 13);
  attn.sparse_from = QSA_TOPB * QSA_RATIO + QSA_RATIO - 1;  // 2051
  if (env_int("FN_GRAPH", 0)) attn.pad_to = mattn.pad_to = env_int("FN_GRAPH_PAD", 32);  // stable launch shapes
  gchunk.init(R, std::max(max_slots, 64));
  CK(cudaDeviceGetAttribute(&n_sm, cudaDevAttrMultiProcessorCount, 0));
  fprintf(stderr, "device memory allocated: %.1f GiB\n", DevMem::total() / double(1 << 30));
  tier_init(dir);
  if (ple_w[0] && env_int("PLE_WARM", 1)) {
    auto w0 = std::chrono::steady_clock::now();
    #ifdef Q4
    double r = ple_warm(ple_w, ple_s, (size_t)PLE_SHARD * PLE_ROWB, 0, PLE_NSHARD);
#else
    double r = ple_warm(ple_w, ple_s, (size_t)PLE_SHARD * 80, (size_t)PLE_SHARD * 10, PLE_NSHARD);
#endif
    fprintf(stderr, "PLE table warmed into the page cache in %.1f s (%.1f%% resident)\n",
            std::chrono::duration<double>(std::chrono::steady_clock::now() - w0).count(), 100 * r);
  }
}

void Model::copy_slot(int src, int dst) {
  mtp_flush();
  if (ep > 1 && ep_rank == 0) ctl_send(CTL_COPY_SLOT, {src, dst});
  size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz(), cb = (size_t)3 * GDN_CONV * 2;
  for (auto p : gstate) CK(cudaMemcpyAsync((uint8_t*)p + dst * sb, (uint8_t*)p + src * sb, sb, cudaMemcpyDeviceToDevice, st));
  for (auto p : cstate) CK(cudaMemcpyAsync((uint8_t*)p + dst * cb, (uint8_t*)p + src * cb, cb, cudaMemcpyDeviceToDevice, st));
  size_t pb = (size_t)PLE_HIST * HCW;
  CK(cudaMemcpyAsync(ple_cs + dst * pb, ple_cs + src * pb, pb * 2, cudaMemcpyDeviceToDevice, st));
  if (has_mtp) CK(cudaMemcpyAsync(mtp_prev + (size_t)dst * HCW, mtp_prev + (size_t)src * HCW, HCW * 2, cudaMemcpyDeviceToDevice, st));
  h_ple_tok[dst * 2] = h_ple_tok[src * 2];
  h_ple_tok[dst * 2 + 1] = h_ple_tok[src * 2 + 1];
  h_recent[dst * 2] = h_recent[src * 2];
  h_recent[dst * 2 + 1] = h_recent[src * 2 + 1];
}

void Model::copy_page(int src, int dst) {
  mtp_flush();
  if (ep > 1 && ep_rank == 0) ctl_send(CTL_COPY_PAGE, {src, dst});
  size_t ib = (size_t)PAGE * IDX_D, cb = (size_t)(PAGE / 4) * IDX_D;
  for (size_t i = 0; i < kc.size(); i++) {
    size_t pb = (size_t)ATT_KVH * PAGE * ATT_D * kv_esz_at((int)i);
    CK(cudaMemcpyAsync((uint8_t*)kc[i] + dst * pb, (uint8_t*)kc[i] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync((uint8_t*)vc[i] + dst * pb, (uint8_t*)vc[i] + src * pb, pb, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(idxk[i] + dst * ib, idxk[i] + src * ib, ib * 2, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(cbk[i] + dst * cb, cbk[i] + src * cb, cb * 2, cudaMemcpyDeviceToDevice, st));
  }
}

void Model::reset_slot(int slot) {
  mtp_flush();
  if (ep > 1 && ep_rank == 0) ctl_send(CTL_RESET, {slot});
  size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz();
  for (auto p : gstate) CK(cudaMemsetAsync((uint8_t*)p + (size_t)slot * sb, 0, sb, st));
  for (auto p : cstate) CK(cudaMemsetAsync(p + (size_t)slot * 3 * GDN_CONV, 0, 3 * GDN_CONV * 2, st));
  CK(cudaMemsetAsync(ple_cs + (size_t)slot * PLE_HIST * HCW, 0, (size_t)PLE_HIST * HCW * 2, st));
  h_ple_tok[slot * 2] = h_ple_tok[slot * 2 + 1] = eos;
  h_recent[slot * 2] = h_recent[slot * 2 + 1] = eos;
  if (has_mtp) CK(cudaMemsetAsync(mtp_prev + (size_t)slot * HCW, 0, HCW * 2, st));
}

void Model::ple_row_ids(long long t0, long long t1, long long t2, std::vector<long long>& out) const {
  if (t1 == eos) t2 = eos;
  unsigned long long m2 = (unsigned long long)(t0 * ple_mult[0]) ^ (unsigned long long)(t1 * ple_mult[1]);
  unsigned long long m3 = m2 ^ (unsigned long long)(t2 * ple_mult[2]);
  for (int hd = 0; hd < PLE_H; hd++) {
    unsigned long long mixed = hd < PLE_H / 2 ? m2 : m3;
    out.push_back((long long)(mixed % (unsigned long long)ple_vs[hd]) + ple_off[hd]);
  }
}

void Model::ple_prefetch(int slot, int bonus, const int* d, int n) {
  std::vector<long long> ids;
  ids.reserve((size_t)n * PLE_H);
  for (int it = 0; it < n; it++) {
    long long t1 = it >= 1 ? d[it - 1] : bonus;
    long long t2 = it >= 2 ? d[it - 2] : it == 1 ? bonus : h_recent[(size_t)slot * 2 + 1];
    ple_row_ids(d[it], t1, t2, ids);
  }
  ple_ahead(ids);
}
void Model::ple_ahead(const std::vector<long long>& ids) {
  static const bool on = env_int("PLE_AHEAD", 1);
  // PLE_AHEAD_SERIAL: read-aheads of at most this many rows touch them one by one on the helper thread. A draft pass
  // reads ahead 16 rows (one per head); most miss the page cache, so one by one their NVMe faults queued up behind each
  // other and the verify's gather waited for them (2026-11-24: ~4 ms of GPU idle per cycle at B=1). 0 = always parallel.
  static const size_t serial = env_int("PLE_AHEAD_SERIAL", 0);
  if (!on || ids.empty()) return;
  ple_helper().push([this, ids] {
    NvRange nv("ple_ahead_job");
    pool_for(ids.size(), [&](size_t j0, size_t j1) {
      uint8_t acc = 0;
      for (size_t j = j0; j < j1; j++) {
        int shard = (int)(ids[j] / PLE_SHARD), row = (int)(ids[j] % PLE_SHARD);
#ifdef Q4
        const volatile uint8_t* w = ple_w[shard] + (size_t)row * PLE_ROWB;
        acc += w[0] + w[PLE_ROWB - 1];
#else
        const volatile uint8_t* w = ple_w[shard] + (size_t)row * 80;
        const volatile uint8_t* s = ple_s[shard] + (size_t)row * 10;
        acc += w[0] + w[79] + s[0] + s[9];
#endif
      }
      (void)acc;
    }, serial);
  });
}

// Host: n-gram ids of every row; the raw (fp4 + block scale) table rows they select are gathered on the helper thread
// (forward_local waits for it at the PLE layer, so layer 0 is already running).
void Model::ple_ids(const StepHost& h, uint8_t* raw) {
  NvRange nv_ids("ple_ids_host");
  int ns = (int)h.seq_slot.size();
  ple_jobs.clear();
  for (int s = 0; s < ns; s++) {
    int slot = h.seq_slot[s], r0 = h.seq_row0[s], r1 = h.seq_row0[s + 1];
    int* th = &h_ple_tok[slot * 2];
    for (int i = 0; i < h.seq_npend[s]; i++) th[0] = th[1], th[1] = h_ple_ptok[slot * MAXP + i];
    // image rows (ids >= vocab): the reference's PLE sees the image placeholder id
    auto tk = [&](int r) -> int { int t = h.tokens[r]; return t >= VOCAB ? FN_IMAGE_TOKEN : t; };
    for (int r = r0; r < r1; r++) {
      int i = r - r0;
      long long t0 = tk(r);
      long long t1 = i >= 1 ? tk(r - 1) : th[1];
      long long t2 = i >= 2 ? tk(r - 2) : i == 1 ? th[1] : th[0];
      ple_row_ids(t0, t1, t2, ple_jobs);  // (the shift-2 token does not cross an eos)
    }
    if (h.seq_spec[s]) {
      for (int r = r0; r < r1; r++) h_ple_ptok[slot * MAXP + (r - r0)] = tk(r);
    } else {
      for (int r = std::max(r0, r1 - 2); r < r1; r++) th[0] = th[1], th[1] = tk(r);
    }
  }
  // gather the rows (jobs are in row-major (row, head) order) on a thread pool: rows that are not in the page cache
  // fault to NVMe, and parallel faults overlap
  ple_helper().push([this, raw] {
    NvRange nv("ple_gather_job");
    const long long* ids = ple_jobs.data();
    pool_for(ple_jobs.size(), [&](size_t j0, size_t j1) {
      for (size_t j = j0; j < j1; j++) {
        int shard = (int)(ids[j] / PLE_SHARD), row = (int)(ids[j] % PLE_SHARD);
#ifdef Q4
        memcpy(raw + j * PLE_RAW, ple_w[shard] + (size_t)row * PLE_ROWB, PLE_ROWB);
#else
        uint8_t* o = raw + j * 96;
        memcpy(o, ple_w[shard] + (size_t)row * 80, 80);
        memcpy(o + 80, ple_s[shard] + (size_t)row * 10, 10);
#endif
      }
    });
  });
}

// hyper-connection pre-mix for a sublayer: nrm (from hsb), dn, u, up -> mixed (+ mx8 quant into a8), inj
void Model::hc_pre(const HcW& w, int M, bool inject, bf16* hsb, bool normed) {
  if (!normed) k_hc_norm(hsb, w.norm, M, nrm, st);
  hc_gemm(nrm, w, true, dn, M);
  k_hc_mid(dn, M, u, st);
  hc_gemm(u, w, false, upb, M);
#ifdef Q4
  k_hc_mix(nrm, upb, dn, M, mixed, g_q4_d8 ? a8.q : nullptr, g_q4_d8 ? a8.sf : nullptr, inject ? inj : nullptr, st);
#else
  k_hc_mix(nrm, upb, dn, M, mixed, a8.q, a8.sf, inject ? inj : nullptr, st);
#endif
}

void Model::hc_gemm(const bf16* x, const HcW& w, bool down, bf16* y, int M) {
  const int N = down ? HC_DN : HCW, K = down ? HCW : HC_LR;
  const uint8_t* q = down ? w.dn8 : w.up8;
  if (!q) return gemm_bf(x, down ? w.dn : w.up, y, M, N, K, st);
  const float* sc = down ? w.dn8s : w.up8s;
  // Up to HC8_ROWS rows (default 256, as gemm_bf's own two-launch limit) the fp8 weights go straight to the skinny kernel in
  // pieces of at most 128 rows: its split-K count depends on N and K only, so a row gives the same result at any M, and the
  // weights are not dequantized into hc_deq first (that cost 5 ms of a 113 ms step at 64 agents with 192-row steps).
  // HC8_ROWS=128 sends every step over 128 rows to HC8_KEEP's kept bf16 copy (below), as 0.6.4 does.
  static const int fp8_rows = std::min(env_int("HC8_ROWS", 256), 1024);
  if (M <= 128) return gemm_fp8w_skinny(x, q, sc, y, M, N, K, st);
  if (M <= fp8_rows) {
    const int nch = cdiv(M, 128);
    for (int c = 0, r0 = 0; c < nch; c++) {
      const int n = cdiv(M - r0, nch - c);
      gemm_fp8w_skinny(x + (size_t)r0 * K, q, sc, y + (size_t)r0 * N, n, N, K, st);
      r0 += n;
    }
    return;
  }
  if (w.deq) return gemm_bf(x, down ? w.dn : w.up, y, M, N, K, st);  // HC8_KEEP: the same rounded weights, kept
  deq_fp8rows_kernel<<<N, 256, 0, st>>>(q, sc, K, hc_deq);
  gemm_bf(x, hc_deq, y, M, N, K, st);
}

void Model::attn_block(FnLayer& l, int M, const StepDev& s, Attention& at, int kvi, bool sparse) {
#ifdef Q4
  if (g_q4_d8 && l.f_qkv.q && M <= GEMV_MAX) gemv_fp8_x(mixed, l.f_qkv, big, nullptr, M, st);
  else if (g_q4_d8) gemm_mx8(a8, l.qkv, big, M, st);
  else gemm_bf(mixed, l.b_qkv, big, M, ATT_RW, HID, st);
#else
  gemm_mx8(a8, l.qkv, big, M, st);
#endif
  const bool f8 = kv8_at(kvi);
  k_attn_prep(s, big, l.qn, l.kn, qbuf, kc[kvi], vc[kvi], f8, 1.f, 1.f, st);
  k_idx_prep(s, big, l.iqn, iqb, idxk[kvi], st);
  k_idx_compress(s, idxk[kvi], l.ikn, cbk[kvi], st);
  if (sparse) {
    k_idx_select(s, iqb, cbk[kvi], qsa_scores, maxb, qsa_sel, selw, qsa_nbr, st);
    at.run(s, qbuf, big, kc[kvi], vc[kvi], mix, f8, 1.f, 1.f, st, qsa_sel, qsa_nbr, selw);
  } else {
    at.run(s, qbuf, big, kc[kvi], vc[kvi], mix, f8, 1.f, 1.f, st);
  }
#ifdef Q4
  if (g_q4_d8 && l.f_o.q && M <= GEMV_MAX) gemv_fp8_x(mix, l.f_o, bo, nullptr, M, st);
  else if (g_q4_d8) {
    k_quant_mx8(mix, ATT_QH * ATT_D, M, ATT_QH * ATT_D, a8b.q, a8b.sf, st);
    gemm_mx8(a8b, l.o, bo, M, st);
  } else gemm_bf(mix, l.b_o, bo, M, HID, ATT_QH * ATT_D, st);
#else
  k_quant_mx8(mix, ATT_QH * ATT_D, M, ATT_QH * ATT_D, a8b.q, a8b.sf, st);
  gemm_mx8(a8b, l.o, bo, M, st);
#endif
}

// MTP layer at the checkpoint's precision (MTP_BF16=1): same ops as attn_block / moe with bf16 activations throughout.
void Model::mtp_attn_bf(int M, bool sparse) {
  FnLayer& l = mtp.l;
  const int kvi = (int)kc.size() - 1;
  gemm_bf(mixed, mtp.qkv, big, M, ATT_RW, HID, st);
  const bool f8 = kv8_at(kvi);
  k_attn_prep(msd, big, l.qn, l.kn, qbuf, kc[kvi], vc[kvi], f8, 1.f, 1.f, st);
  k_idx_prep(msd, big, l.iqn, iqb, idxk[kvi], st);
  k_idx_compress(msd, idxk[kvi], l.ikn, cbk[kvi], st);
  if (sparse) {
    k_idx_select(msd, iqb, cbk[kvi], qsa_scores, maxb, qsa_sel, selw, qsa_nbr, st);
    mattn.run(msd, qbuf, big, kc[kvi], vc[kvi], mix, f8, 1.f, 1.f, st, qsa_sel, qsa_nbr, selw);
  } else {
    mattn.run(msd, qbuf, big, kc[kvi], vc[kvi], mix, f8, 1.f, 1.f, st);
  }
  gemm_bf(mix, mtp.o, bo, M, HID, ATT_QH * ATT_D, st);
}
void Model::mtp_moe_bf(int M) {
  FnLayer& l = mtp.l;
  gemm_bf(mixed, l.router, big, M, ROUTER_N, HID, st);
  CK(cudaMemsetAsync(m_cnt, 0, NEXP * 4, st));
  k_moe_route(big, M, m_ids, m_w, m_sg, m_cnt, st);
  if (mtp.group) {
    k_moe_offsets(m_cnt, m_offs, m_sfo13, m_sfo2, m_cur, st);
    k_w4a16_experts_grouped(mixed, M, m_ids, m_offs, m_cur, m_perm, m_rowexp, mtp.nact, l.w13, mtp.sf13, mtp.ws13, l.w2,
                            mtp.sf2, mtp.ws2, m_g1, m_y, st);
  } else {
    k_w4a16_experts(mixed, M, m_ids, l.w13, mtp.sf13, mtp.ws13, l.w2, mtp.sf2, mtp.ws2, m_g1, m_y, st);
  }
  gemm_bf(mixed, mtp.sh_gu, big, M, 2 * MOE_I, HID, st);
  k_silu_mul_bf16(big, big + MOE_I, 2 * MOE_I, M, MOE_I, pemb, st);
  gemm_bf(pemb, mtp.sh_dn, m_s, M, HID, MOE_I, st);
  k_moe_combine(m_y, mtp.iota, m_w, m_s, m_sg, m_ids, 0, NEXP, M, bo, st);
}

void Model::moe(FnLayer& l, int M, int ex0, int ex1, bool reduce) {
  // router (+ shared expert gate in column 512)
  gemm_bf(mixed, l.router, big, M, ROUTER_N, HID, st);
  CK(cudaMemsetAsync(m_cnt, 0, NEXP * 4, st));
  k_moe_route(big, M, m_ids, m_w, m_sg, m_cnt, st);
  if (reduce) {  // target layers only (the MTP pass calls with reduce=false)
    fn_dump("ids", m_ids, (size_t)M * TOPK * 4, st);
    fn_dump("rl", big, (size_t)M * ROUTER_N * 2, st);
  }
#if defined(Q4)
#ifdef Q4NV
  const bool nv = l.sf13 != nullptr;  // NVFP4 target layer (else the FP8-quantized MTP layer)
  if (nv) {
  if (ex0 != 0 || ex1 != NEXP) DIE("Q4NV: expert parallel not supported");
  k_moe_offsets(m_cnt, m_offs, m_sfo13, m_sfo2, m_cur, st);
  k_moe_gather(mixed, m_ids, m_offs, m_cur, l.gin13, M, m_aq13, m_sfa13, m_sfo13, m_perm, m_rowexp, ex0, ex1, st);
  {
    MoeGemmArgs g;
    g.E = NEXP, g.N = 2 * MOE_I, g.K = HID, g.cnt = m_cnt, g.offs = m_offs, g.sfoff = m_sfo13, g.A = m_aq13, g.SFA = m_sfa13;
    g.W = l.w13, g.SFW = l.sf13, g.w_stride = (size_t)2 * MOE_I * HID / 2, g.sfw_stride = sf_bytes(2 * MOE_I, HID);
    g.alpha = l.alpha13, g.D = m_g1;
    gemm_fp4_grouped(g, st);
    k_moe_act(m_g1, m_rowexp, m_offs, l.gin2, M * TOPK, m_aq2, m_sfa2, m_sfo2, ex0, ex1, st);
    g.N = HID, g.K = MOE_I, g.sfoff = m_sfo2, g.A = m_aq2, g.SFA = m_sfa2, g.W = l.w2, g.SFW = l.sf2;
    g.w_stride = (size_t)HID * MOE_I / 2, g.sfw_stride = sf_bytes(HID, MOE_I), g.alpha = l.alpha2, g.D = m_y;
    gemm_fp4_grouped(g, st);
  }
  } else
#endif
  {
    // routed experts (all 256 here: ex0 = 0, ex1 = NEXP): pairs sorted by expert, one grouped GEMM per linear. Tile shape
    // by the step's size: GEMVs for decode-sized steps, 64 x 8NB tiles, 128 x 128 tiles when experts get many rows.
    if (ex0 != 0 || ex1 != NEXP) DIE("Q4: expert parallel not supported");
    const int R = M * TOPK, avg = R / NEXP;
    static const int gv_max = env_int("Q4_GEMV_MAX", 24), big_min = env_int("Q4_MOE_BIG", 32);
    const bool gv = M <= gv_max;
    const int PM = M <= 1 ? 1 : M <= 4 ? 2 : M <= 16 ? 4 : 8;
    const bool bigt = !gv && avg >= big_min;
    const int NB = avg <= 8 ? 1 : avg <= 16 ? 2 : avg <= 32 ? 4 : 8, TM = gv ? PM : bigt ? 128 : 8 * NB;
    const int maxtiles = R / TM + std::min(R, NEXP);
    q4k::moe_sort(m_ids, R, TM, q_offs, q_perm, q_inv, q_tiles, q_ntiles, st);
    auto run = [&](q4k::MoeGemm& a) {
      a.tiles = q_tiles;
      a.ntiles = q_ntiles;
      if (bigt) q4k::moe_gemm2(a, false, maxtiles, st);
      else if (gv) q4k::moe_gemv(a, PM, maxtiles, st);
      else q4k::moe_gemm(a, NB, maxtiles, st);
    };
    static const int dbg_dq = env_int("Q4_DBG_DQ", 0);  // timing only (pf082s): skip the weight dequant; wrong values
    q4k::MoeGemm a;
    a.dbg = dbg_dq;
    a.W = l.w13, a.S = l.s13, a.w_stride = (size_t)2 * MOE_I * HID, a.s_stride = (2 * MOE_I / 128) * (HID / 128);
    a.N = 2 * MOE_I, a.K = HID, a.X = mixed, a.ldx = HID, a.rowmap = q_perm, a.rowdiv = TOPK, a.Y = m_g1;
    // Q4_M2_QSW (pf082s, 22 Dec; default 1, 0 = separate SwiGLU kernel): the 128-tile gate/up GEMM writes the SwiGLU
    // output directly. Same bits (pfCA: logits SAME at chunks 8192 and 1024 on 32k text); 32k lone prefill +3.2%.
    static const int m2_qsw = env_int("Q4_M2_QSW", 1);
    if (m2_qsw && bigt && !a.fp4 && MOE_I % 128 == 0) {
      a.qsw = 1, a.Y = q_h;
      run(a);
    } else {
      run(a);
      k_silu_mul_bf16(m_g1, m_g1 + MOE_I, 2 * MOE_I, R, MOE_I, q_h, st);
    }
    q4k::MoeGemm b;
    b.dbg = dbg_dq;
    b.W = l.w2, b.S = l.s2, b.w_stride = (size_t)HID * MOE_I, b.s_stride = (HID / 128) * (MOE_I / 128);
    b.N = HID, b.K = MOE_I, b.X = q_h, b.ldx = MOE_I, b.rowmap = nullptr, b.rowdiv = 1, b.Y = m_y;
    run(b);
  }
  if (g_q4_d8 && l.f_shg.q && M <= GEMV_MAX) {
    gemv_fp8_x(mixed, l.f_shg, big, nullptr, M, st);
    k_silu_mul_bf16(big, big + MOE_I, 2 * MOE_I, M, MOE_I, shs, st);
    gemv_fp8_x(shs, l.f_shd, m_s, nullptr, M, st);
  } else if (g_q4_d8) {
    gemm_mx8(a8, l.sh_gu, big, M, st);
    k_silu_mul_mx8(big, M, MOE_I, a8b.q, a8b.sf, st);
    gemm_mx8(a8b, l.sh_dn, m_s, M, st);
  } else {
    gemm_bf(mixed, l.b_shg, big, M, 2 * MOE_I, HID, st);
    k_silu_mul_bf16(big, big + MOE_I, 2 * MOE_I, M, MOE_I, shs, st);
    gemm_bf(shs, l.b_shd, m_s, M, HID, MOE_I, st);
  }
#ifdef Q4NV
  k_moe_combine(m_y, nv ? m_perm : q_inv, m_w, m_s, m_sg, m_ids, 0, NEXP, M, bo, st);
#else
  k_moe_combine(m_y, q_inv, m_w, m_s, m_sg, m_ids, 0, NEXP, M, bo, st);
#endif
#else
  k_moe_offsets(m_cnt, m_offs, m_sfo13, m_sfo2, m_cur, st);
  k_moe_gather(mixed, m_ids, m_offs, m_cur, l.gin13, M, m_aq13, m_sfa13, m_sfo13, m_perm, m_rowexp, ex0, ex1, st);
  MoeGemmArgs g;
  g.E = ex1 - ex0;
  g.N = 2 * MOE_I;
  g.K = HID;
  g.cnt = m_cnt + ex0;
  g.offs = m_offs + ex0;
  g.sfoff = m_sfo13 + ex0;
  g.A = m_aq13;
  g.SFA = m_sfa13;
  g.W = l.w13;
  g.SFW = l.sf13;
  g.w_stride = (size_t)2 * MOE_I * HID / 2;
  g.sfw_stride = sf_bytes(2 * MOE_I, HID);
  g.alpha = l.alpha13 + ex0;
  g.D = m_g1;
  gemm_fp4_grouped(g, st);
  k_moe_act(m_g1, m_rowexp, m_offs, l.gin2, M * TOPK, m_aq2, m_sfa2, m_sfo2, ex0, ex1, st);
  g.N = HID;
  g.K = MOE_I;
  g.sfoff = m_sfo2 + ex0;
  g.A = m_aq2;
  g.SFA = m_sfa2;
  g.W = l.w2;
  g.SFW = l.sf2;
  g.w_stride = (size_t)HID * MOE_I / 2;
  g.sfw_stride = sf_bytes(HID, MOE_I);
  g.alpha = l.alpha2 + ex0;
  g.D = m_y;
  gemm_fp4_grouped(g, st);
  // shared expert (MXFP8; rank 0 only): mixed was quantized into a8 by hc_mix
  if (ex0 == 0) {
    gemm_mx8(a8, l.sh_gu, big, M, st);
    k_silu_mul_mx8(big, M, MOE_I, a8b.q, a8b.sf, st);
    gemm_mx8(a8b, l.sh_dn, m_s, M, st);
  }
  k_moe_combine(m_y, m_perm, m_w, ex0 == 0 ? m_s : nullptr, m_sg, m_ids, ex0, ex1, M, bo, st);
#endif
  if (reduce && ep > 1) {
    if (ncclAllReduce(bo, bo, (size_t)M * HID, ncclBfloat16, ncclSum, (ncclComm_t)nccl, st) != ncclSuccess)
      DIE("ncclAllReduce");
  }
}

// ------------------------------------------------------------------------------------------------ expert parallel
static void xfer(int fd, void* p, size_t n, bool snd) {
  uint8_t* b = (uint8_t*)p;
  while (n) {
    ssize_t k = snd ? ::send(fd, b, n, MSG_NOSIGNAL) : ::recv(fd, b, n, MSG_WAITALL);
    if (k <= 0) DIE("ep control channel %s failed", snd ? "send" : "recv");
    b += k;
    n -= (size_t)k;
  }
}
void Model::ep_init() {
  ep = env_int("EP", 1);
  if (ep == 1) return;
  if (ep != 2) DIE("EP must be 1 or 2");
  ep_rank = env_int("EP_RANK", 0);
  e0 = ep_rank * (NEXP / ep);
  e1 = e0 + NEXP / ep;
  const char* addr = getenv("EP_ADDR");
  int port = env_int("EP_PORT", 29555);
  if (!addr) DIE("EP_ADDR (rank 0 fabric address) required");
  ncclUniqueId id;
  int one = 1;
  if (ep_rank == 0) {
    if (ncclGetUniqueId(&id) != ncclSuccess) DIE("ncclGetUniqueId");
    int ls = socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(ls, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    inet_pton(AF_INET, addr, &a.sin_addr);
    if (bind(ls, (sockaddr*)&a, sizeof a) < 0 || listen(ls, 1) < 0) DIE("ep bind %s:%d", addr, port);
    fprintf(stderr, "ep: rank 0 waiting for rank 1 on %s:%d\n", addr, port);
    ctl = accept(ls, nullptr, nullptr);
    ::close(ls);
    if (ctl < 0) DIE("ep accept");
    xfer(ctl, &id, sizeof id, true);
  } else {
    sockaddr_in a{};
    a.sin_family = AF_INET;
    a.sin_port = htons(port);
    inet_pton(AF_INET, addr, &a.sin_addr);
    for (int tries = 0;; tries++) {
      ctl = socket(AF_INET, SOCK_STREAM, 0);
      if (connect(ctl, (sockaddr*)&a, sizeof a) == 0) break;
      ::close(ctl);
      if (tries > 600) DIE("ep connect %s:%d", addr, port);
      usleep(500000);
    }
    xfer(ctl, &id, sizeof id, false);
  }
  setsockopt(ctl, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
  ncclComm_t comm;
  if (ncclCommInitRank(&comm, ep, id, ep_rank) != ncclSuccess) DIE("ncclCommInitRank");
  nccl = comm;
  fprintf(stderr, "ep: rank %d/%d up, experts [%d, %d)\n", ep_rank, ep, e0, e1);
}
void Model::ctl_send(int type, const std::vector<int>& payload) {
  int hdr[2] = {type, (int)payload.size()};
  xfer(ctl, hdr, sizeof hdr, true);
  if (!payload.empty()) xfer(ctl, (void*)payload.data(), payload.size() * 4, true);
}
void Model::follow() {
  if (ep_rank == 0) DIE("follow() is for rank > 0");
  std::vector<int> b;
  StepHost h;
  for (;;) {
    int hdr[2];
    xfer(ctl, hdr, sizeof hdr, false);
    b.resize(hdr[1]);
    if (hdr[1]) xfer(ctl, b.data(), (size_t)hdr[1] * 4, false);
    if (hdr[0] == CTL_QUIT) return;
    if (hdr[0] == CTL_RESET) reset_slot(b[0]);
    else if (hdr[0] == CTL_COPY_SLOT) copy_slot(b[0], b[1]);
    else if (hdr[0] == CTL_COPY_PAGE) copy_page(b[0], b[1]);
    else if (hdr[0] == CTL_STEP) {
      const int* p = b.data();
      int M = *p++, ns = *p++, nl = *p++;
      auto take = [&](std::vector<int>& v, int n) { v.assign(p, p + n); p += n; };
      take(h.tokens, M);
      take(h.row_seq, M);
      take(h.row_pos, M);
      take(h.seq_slot, ns);
      take(h.seq_row0, ns + 1);
      take(h.seq_ctx0, ns);
      take(h.seq_spec, ns);
      take(h.seq_npend, ns);
      take(h.logit_rows, nl);
      for (int s = 0; s < ns; s++) {
        int np = *p++;
        memcpy(&h_block_table[(size_t)h.seq_slot[s] * max_pages], p, (size_t)np * 4);
        p += np;
      }
      forward_local(h);
    }
  }
}

int Model::forward(const StepHost& h) {
  mtp_flush();
  if (ep > 1 && ep_rank == 0) {
    int M = (int)h.tokens.size(), ns = (int)h.seq_slot.size(), nl = (int)h.logit_rows.size();
    std::vector<int> b;
    b.reserve(3 + 3 * M + 6 * ns + nl + 1 + 64 * ns);
    b.push_back(M);
    b.push_back(ns);
    b.push_back(nl);
    for (auto* v : {&h.tokens, &h.row_seq, &h.row_pos, &h.seq_slot, &h.seq_row0, &h.seq_ctx0, &h.seq_spec, &h.seq_npend,
                    &h.logit_rows})
      b.insert(b.end(), v->begin(), v->end());
    for (int s = 0; s < ns; s++) {
      int np = cdiv(h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s], PAGE);
      b.push_back(np);
      const int* row = &h_block_table[(size_t)h.seq_slot[s] * max_pages];
      b.insert(b.end(), row, row + np);
    }
    ctl_send(CTL_STEP, b);
  }
  return forward_local(h);
}

int Model::forward_local(const StepHost& h) {
  NvRange nv_fwd("forward");
  int M = (int)h.tokens.size(), ns = (int)h.seq_slot.size(), nl = (int)h.logit_rows.size();
  if (M > max_rows || nl > max_logits) DIE("step too large: %d rows, %d logits", M, nl);
  int si = stage_i++ % NSTAGE;
  CK(cudaEventSynchronize(stage_ev[si]));
  int* p = h_pinned[si];
  auto put = [&](int* dst, const std::vector<int>& v) {
    memcpy(p, v.data(), v.size() * 4);
    CK(cudaMemcpyAsync(dst, p, v.size() * 4, cudaMemcpyHostToDevice, st));
    p += v.size();
  };
  put(d_tok, h.tokens);
  put(d_rowseq, h.row_seq);
  put(d_rowpos, h.row_pos);
  put(d_seqslot, h.seq_slot);
  put(d_seqrow0, h.seq_row0);
  put(d_seqctx0, h.seq_ctx0);
  put(d_lrows, h.logit_rows);
  put(d_seqspec, h.seq_spec);
  put(d_seqnpend, h.seq_npend);
  // M-RoPE positions (image requests; 2026-11-26): uploaded every step, text rows as (pos, pos, pos), so a CUDA graph
  // captured on a text step stays right for an image request's decode rows (pos + rope_delta)
  if (h.rope3.empty()) {
    h_rope3.resize((size_t)M * 3), h_rope3s.resize((size_t)M * 3);
    for (int r = 0; r < M; r++) {
      const int q = std::max(h.row_pos[r] - 3, 0);
      for (int k = 0; k < 3; k++) h_rope3[(size_t)r * 3 + k] = h.row_pos[r], h_rope3s[(size_t)r * 3 + k] = q;
    }
    put(d_rope3, h_rope3);
    put(d_rope3s, h_rope3s);
  } else {
    put(d_rope3, h.rope3);
    put(d_rope3s, h.rope3s);
  }
  static const int chunk_min = env_int("GDN_CHUNK_MIN", 64);
  {
    std::vector<int> r0(ns), T(ns);
    std::vector<char> el(ns);
    h_seqchunk.assign(ns, 0);
    for (int s = 0; s < ns; s++) {
      r0[s] = h.seq_row0[s];
      T[s] = h.seq_row0[s + 1] - h.seq_row0[s];
      el[s] = chunk_min > 0 && T[s] >= chunk_min && !h.seq_spec[s] && !h.seq_npend[s];
      h_seqchunk[s] = el[s];
    }
    put(d_seqchunk, h_seqchunk);
    gchunk.plan(r0, T, el, st);
  }
  memcpy(h_bt_pinned[si], h_block_table.data(), h_block_table.size() * 4);
  CK(cudaMemcpyAsync(block_table, h_bt_pinned[si], h_block_table.size() * 4, cudaMemcpyHostToDevice, st));
  ple_ids(h, h_ple_raw[si]);
  sd.M = M;
  sd.nseq = ns;
  sd.row_seq = d_rowseq;
  sd.row_pos = d_rowpos;
  sd.seq_slot = d_seqslot;
  sd.seq_row0 = d_seqrow0;
  sd.seq_ctx0 = d_seqctx0;
  sd.block_table = block_table;
  sd.seq_spec = d_seqspec;
  sd.seq_npend = d_seqnpend;
  sd.seq_chunked = d_seqchunk;
  sd.max_pages = max_pages;
  sd.row_rope3 = d_rope3;
  sd.row_rope3s = d_rope3s;
  bool sparse = false;
  for (int s = 0; s < ns; s++) {
    int end = h.seq_ctx0[s] + h.seq_row0[s + 1] - h.seq_row0[s];
    if (end > max_ctx) DIE("context %d > MAX_CTX %d", end, max_ctx);
    if (end > QSA_TOPB * QSA_RATIO + QSA_RATIO - 1) sparse = true;  // some row has > 512 complete blocks
  }
  static const bool force_dense = env_int("QSA_DENSE", 0);
  if (force_dense) sparse = false;
  attn.plan(h, n_sm);
  attn.upload(st);
  CK(cudaEventRecord(stage_ev[si], st));

  last_tokens = h.tokens;
  k_fn_embed(d_tok, embed, hs, M, st);
  // image rows: input embeddings from the request into all HC streams (pageable host memory: ordered on st)
  for (const EmbRun& e : h.emb)
    for (int sidx = 0; sidx < HC; sidx++)
      CK(cudaMemcpy2DAsync(hs + (size_t)e.row * HCW + (size_t)sidx * HID, HCW * 2, e.src, HID * 2, HID * 2, e.n,
                           cudaMemcpyHostToDevice, st));
  // The PLE layers' host gather splits the layer stack into segments; each segment's kernels are issued directly or,
  // with FN_GRAPH=1 on small steps, replayed from a CUDA graph keyed by the step's launch shapes.
  static const int graph_on = env_int("FN_GRAPH", 0), graph_rows = env_int("FN_GRAPH_ROWS", 16);
  const bool use_graph = graph_on && ep == 1 && M <= graph_rows && gchunk.n_seqs == 0;
  int a = 0;
  for (int i = 0; i <= n_layers; i++) {
    const bool ple = i < n_layers && L[i].ple;
    if (i == n_layers || (ple && i > a)) {
      const bool head = i == n_layers;
      auto issue = [&, a, i, head] { fwd_layers(a, i, head, M, nl, sparse); };
      if (use_graph) graph_run({0, M, ns, nl, (int)sparse, attn.n_items, attn.n_comb, a, i, 0}, issue);
      else issue();
      a = i;
    }
    if (ple) {
      {
        NvRange nv("ple_wait");
        ple_helper().wait();
      }
      CK(cudaMemcpyAsync(d_ple_raw, h_ple_raw[si], (size_t)M * PLE_H * PLE_RAW, cudaMemcpyHostToDevice, st));
      CK(cudaEventRecord(stage_ev[si], st));  // this stage's pinned buffers are in use until here
    }
  }
  // FN_HDUMP=<file> (draft-agreement study, 2026-11-28): append every forward's final multi-stream hidden [M][4*2560]
  // bf16 (pre final mixer: the MTP head's input) to the file; with `fn_check check` this is the whole sequence in order
  if (static const char* hd = getenv("FN_HDUMP"); hd && ep_rank == 0) {
    static FILE* f = fopen(hd, "wb");
    if (!f) DIE("FN_HDUMP: cannot open %s", hd);
    std::vector<bf16> h((size_t)M * HCW);
    CK(cudaStreamSynchronize(st));
    CK(cudaMemcpy(h.data(), hs, h.size() * 2, cudaMemcpyDeviceToHost));
    fwrite(h.data(), 2, h.size(), f);
    fflush(f);
  }
  // A launch that the runtime rejected (grid > limits, too much shared memory) leaves its outputs stale and is reported
  // only through the last-error slot: refuse the step instead of returning garbage (pf082s, 22 Dec: the 65,536-row
  // grid.y launch in k_silu_mul_bf16 computed wrong output silently). Host-only; no synchronisation.
  if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
    DIE("forward: a kernel launch failed in a step of %d rows: %s", M, cudaGetErrorString(e));
  return nl;
}

// Kernels of layers [a, b) of the target forward (the PLE layer's table rows are already on the device), plus the
// final mixer + lm_head + argmax when head is set.
void Model::fwd_layers(int a, int b, bool head, int M, int nl, bool sparse) {
  // HC_FUSE=1 (pf082s, 22 Dec; opt-in until gated): an injection followed directly by the next sublayer's norm runs as one
  // kernel (k_hc_inject_norm: same bits, hs read once). Not across a PLE layer (it adds to hs first) or past layer b - 1.
  // default on since 22 Dec (pf082s): same bits (pfAS; pfBY), 32k lone prefill at 8,192-row steps 4,209 -> 4,236 tok/s (pfBX6)
  static const int hc_fuse = env_int("HC_FUSE", 1);
  bool normed = false;  // nrm already holds this layer's attention-side hc_norm
  int ia = 0, ig = 0;
  for (int i = 0; i < a; i++) (L[i].gdn ? ig : ia)++;
  for (int i = a; i < b; i++) {
    FnLayer& l = L[i];
    if (l.ple) {
      k_ple_dequant(d_ple_raw, ple_g, M, pemb, st);
      gemm_bf(pemb, l.ple_kv, big, M, HCW + HID, HID, st);
      k_ple_gate(big, hs, l.ple_nk, l.ple_nq, l.ple_nc, M, pgv, pgvn, st);
      k_ple_conv_add(sd, pgvn, pgv, l.ple_conv, ple_cs, ple_pc, phist, hs, st);
    }
    hc_pre(l.ahc, M, true, hs, normed && !l.ple);
    normed = false;
    if (l.gdn) {
#ifdef Q4
      if (g_q4_d8 && l.f_qkvz.q && M <= GEMV_MAX) gemv_fp8_x(mixed, l.f_qkvz, big, nullptr, M, st);
      else if (g_q4_d8) gemm_mx8(a8, l.qkvz, big, M, st);
      else gemm_bf(mixed, l.b_qkvz, big, M, GDN_N, HID, st);
#else
      gemm_mx8(a8, l.qkvz, big, M, st);  // [M, 16480] = qkv | z | b | a
#endif
      const bf16* abp = big + GDN_CONV + GDN_Z;
      k_gdn_conv(sd, big, GDN_N, l.convw, cstate[ig], pconv[ig], chist, conv_out, st);
      k_gdn_recur(sd, conv_out, abp, big + GDN_CONV, GDN_N, l.negA, l.dtb, l.gnorm, gstate[ig], state_dtype, pend[ig],
                  mix, st);
      gchunk.run(sd, conv_out, abp, big + GDN_CONV, GDN_N, l.negA, l.dtb, l.gnorm, gstate[ig], state_dtype, mix, st);
#ifdef Q4
      if (g_q4_d8 && l.f_out.q && M <= GEMV_MAX) gemv_fp8_x(mix, l.f_out, bo, nullptr, M, st);
      else if (g_q4_d8) {
        k_quant_mx8(mix, GDN_Z, M, GDN_Z, a8b.q, a8b.sf, st);
        gemm_mx8(a8b, l.out, bo, M, st);
      } else gemm_bf(mix, l.b_out, bo, M, HID, GDN_Z, st);
#else
      k_quant_mx8(mix, GDN_Z, M, GDN_Z, a8b.q, a8b.sf, st);
      gemm_mx8(a8b, l.out, bo, M, st);
#endif
      ig++;
    } else {
      attn_block(l, M, sd, attn, ia, sparse);
      ia++;
    }
    if (hc_fuse) k_hc_inject_norm(hs, bo, inj, l.mhc.norm, M, nrm, st);
    else k_hc_inject(hs, bo, inj, M, st);
    fn_dump("mid", hs, (size_t)M * HCW * 2, st);
    hc_pre(l.mhc, M, true, hs, hc_fuse != 0);
    moe(l, M, e0, e1, true);
    if (hc_fuse && i + 1 < b && !L[i + 1].ple) {
      k_hc_inject_norm(hs, bo, inj, L[i + 1].ahc.norm, M, nrm, st);
      normed = true;
    } else {
      k_hc_inject(hs, bo, inj, M, st);
    }
    fn_dump("out", hs, (size_t)M * HCW * 2, st);
  }
  if (head && nl && ep_rank == 0) {
    gather_rows_w_kernel<<<nl, 256, 0, st>>>(hs, HCW, d_lrows, xl);
    // final hyper-connection mixer on the logit rows only (hs/nrm/... scratch reused)
    k_hc_norm(xl, mixer.norm, nl, nrm, st);
    hc_gemm(nrm, mixer, true, dn, nl);
    k_hc_mid(dn, nl, u, st);
    hc_gemm(u, mixer, false, upb, nl);
    if (lm8_all) {
      k_hc_mix(nrm, upb, dn, nl, mixed, a8.q, a8.sf, nullptr, st);
      gemm_mx8(a8, lm8, logits, nl, st);
    } else {
      k_hc_mix(nrm, upb, dn, nl, mixed, nullptr, nullptr, nullptr, st);
      gemm_bf(mixed, lm_head, logits, nl, VOCAB, HID, st);
    }
    k_argmax(logits, nl, d_argmax, st);
  }
}

// CUDA graph cache (FN_GRAPH): the first sighting of a key runs directly (lazy scratch allocations happen outside a
// capture), the second captures and instantiates, later ones replay. Every kernel reads its per-step data from device
// buffers at fixed addresses and its launch shape is in the key, so a replay issues exactly the direct path's kernels.
void Model::graph_run(const GraphKey& k, const std::function<void()>& issue) {
  static const int cap = env_int("FN_GRAPH_CAP", 96);
  if (skinny_scratch_gen() != graph_gen) {  // a scratch buffer some graph captured has moved
    graph_clear();
    graph_gen = skinny_scratch_gen();
  }
  GraphEnt& e = graphs[k];
  e.used = ++graph_tick;
  if (!e.ex) {
    if (++e.seen < 2) return issue();
    NvRange nv("graph_capture");
    cudaGraph_t g;
    CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeRelaxed));
    issue();
    CK(cudaStreamEndCapture(st, &g));
    CK(cudaGraphInstantiate(&e.ex, g, 0));
    CK(cudaGraphDestroy(g));
    graph_captures++;
    int live = 0;
    for (auto& kv : graphs) live += kv.second.ex != nullptr;
    if (live > cap || graphs.size() > 8u * cap) {  // drop the least recently used executable, and never-captured keys
      CK(cudaStreamSynchronize(st));
      GraphEnt* lru = nullptr;
      for (auto& kv : graphs)
        if (kv.second.ex && &kv.second != &e && (!lru || kv.second.used < lru->used)) lru = &kv.second;
      if (live > cap && lru) {
        CK(cudaGraphExecDestroy(lru->ex));
        lru->ex = nullptr;
        lru->seen = 0;
      }
      for (auto it = graphs.begin(); it != graphs.end();)
        it = it->second.ex ? std::next(it) : graphs.erase(it);
    }
  }
  CK(cudaGraphLaunch(e.ex, st));
  graph_replays++;
}
void Model::graph_clear() {
  if (graphs.empty()) return;
  CK(cudaStreamSynchronize(st));
  for (auto& kv : graphs)
    if (kv.second.ex) CK(cudaGraphExecDestroy(kv.second.ex));
  graphs.clear();
}

// ------------------------------------------------------------------------------------------------ MTP
// One pass of the MTP layer over the rows of mh. Hidden inputs: src[j] >= 0 -> final hidden of target row src[j] of
// the last forward, < 0 -> mtp_prev[-1 - src[j]]; empty src -> chain (previous pass's output rows, same order).
// tok_from_am: tokens are the previous pass's drafts (md_am). logits: mixer + lm_head + argmax into md_am.
int Model::mtp_run(const StepHost& mh, const std::vector<int>& src, bool tok_from_am, bool logits) {
  int M = (int)mh.tokens.size(), ns = (int)mh.seq_slot.size();
  if (!M) return 0;
  NvRange nv_pass("mtp_pass");
  int si = mstage_i++ % NSTAGE;
  CK(cudaEventSynchronize(mstage_ev[si]));
  int* p = mh_pinned[si];
  auto put = [&](int* dst, const std::vector<int>& v) {
    memcpy(p, v.data(), v.size() * 4);
    CK(cudaMemcpyAsync(dst, p, v.size() * 4, cudaMemcpyHostToDevice, st));
    p += v.size();
  };
  if (!tok_from_am) put(md_tok, mh.tokens);
  put(md_rowseq, mh.row_seq);
  put(md_rowpos, mh.row_pos);
  put(md_seqslot, mh.seq_slot);
  put(md_seqrow0, mh.seq_row0);
  put(md_seqctx0, mh.seq_ctx0);
  if (!src.empty()) put(md_src, src);
  int nl = logits ? (int)mh.logit_rows.size() : 0;
  bool subset = logits && nl < M;  // folded append + draft pass: logits only on each sequence's last row
  if (subset) put(md_lrows, mh.logit_rows);
  bool sparse = false;
  for (int s = 0; s < ns; s++) {
    int end = mh.seq_ctx0[s] + mh.seq_row0[s + 1] - mh.seq_row0[s];
    if (end > max_ctx) DIE("mtp context %d > MAX_CTX", end);
    if (end > QSA_TOPB * QSA_RATIO + QSA_RATIO - 1) sparse = true;
  }
  mattn.plan(mh, n_sm);
  mattn.upload(st);
  CK(cudaEventRecord(mstage_ev[si], st));
  msd = sd;  // block table / max_pages
  msd.row_rope3 = msd.row_rope3s = nullptr;  // the MTP layer keeps 1-D positions (drafts only)
  msd.M = M;
  msd.nseq = ns;
  msd.row_seq = md_rowseq;
  msd.row_pos = md_rowpos;
  msd.seq_slot = md_seqslot;
  msd.seq_row0 = md_seqrow0;
  msd.seq_ctx0 = md_seqctx0;
  msd.seq_spec = msd.seq_npend = msd.seq_chunked = md_zero;
  msd.block_table = block_table;
  msd.max_pages = max_pages;
  const int M0 = M;
  auto issue = [&, M0, nl, subset, sparse] {
    int M = M0;
    if (tok_from_am) CK(cudaMemcpyAsync(md_tok, md_am, M * 4, cudaMemcpyDeviceToDevice, st));
    // fuse: mtp_hs = fc_hidden(norm(hidden)) per stream + fc_embedding(norm(embed(token)))
    if (!src.empty()) k_gather_hid(md_src, hs, mtp_prev, M, mtp_hid, st);
    else CK(cudaMemcpyAsync(mtp_hid, mtp_hs, (size_t)M * HCW * 2, cudaMemcpyDeviceToDevice, st));
    k_rms_full(mtp_hid, mtp.nhid, M, HCW, nrm, st);
    k_embed(md_tok, embed, pemb, M, st);
    k_rms_full(pemb, mtp.nemb, M, HID, mixed, st);
    gemm_bf(mixed, mtp.fce, bo, M, HID, HID, st);
    gemm_bf(nrm, mtp.fch, upb, M * HC, HID, HID, st);
    k_mtp_combine(upb, bo, M, mtp_hs, st);
    FnLayer& l = mtp.l;
    hc_pre(l.ahc, M, true, mtp_hs);
    if (mtp.bf) mtp_attn_bf(M, sparse);
    else attn_block(l, M, msd, mattn, (int)kc.size() - 1, sparse);
    k_hc_inject(mtp_hs, bo, inj, M, st);
    hc_pre(l.mhc, M, true, mtp_hs);
    if (mtp.bf) mtp_moe_bf(M);
    else moe(l, M, 0, NEXP, false);
    k_hc_inject(mtp_hs, bo, inj, M, st);
    if (logits && subset) {  // keep only the logit rows, in order, as the hidden the next draft pass chains from
      gather_rows_w_kernel<<<nl, 256, 0, st>>>(mtp_hs, HCW, md_lrows, xl);
      CK(cudaMemcpyAsync(mtp_hs, xl, (size_t)nl * HCW * 2, cudaMemcpyDeviceToDevice, st));
      M = nl;
    }
    if (logits) {
      k_hc_norm(mtp_hs, mtp.mixer.norm, M, nrm, st);
      hc_gemm(nrm, mtp.mixer, true, dn, M);
      k_hc_mid(dn, M, u, st);
      hc_gemm(u, mtp.mixer, false, upb, M);
      if (lm8.q) {  // drafts only need the argmax: MXFP8 lm_head halves the 1.27 GB read of each pass
        k_hc_mix(nrm, upb, dn, M, mixed, a8.q, a8.sf, nullptr, st);
        gemm_mx8(a8, lm8d, this->logits, M, st);
        k_argmax_prob(this->logits, M, lm8d.N, md_am, md_p, st);
        if (d_vmap) vmap_ids_kernel<<<M, 32, 0, st>>>(md_am, M, d_vmap, nullptr, nullptr, nullptr);
      } else {
        k_hc_mix(nrm, upb, dn, M, mixed, nullptr, nullptr, nullptr, st);
        gemm_bf(mixed, lm_head, this->logits, M, VOCAB, HID, st);
        k_argmax_prob(this->logits, M, VOCAB, md_am, md_p, st);
      }
    }
  };
  static const int graph_on = env_int("FN_GRAPH", 0), graph_rows = env_int("FN_GRAPH_ROWS", 16);
  if (graph_on && ep == 1 && M <= graph_rows) {
    const int flags = (int)src.empty() | (int)tok_from_am << 1 | (int)logits << 2 | (int)subset << 3;
    graph_run({1, M, ns, nl, (int)sparse, mattn.n_items, mattn.n_comb, flags, 0, 0}, issue);
  } else {
    issue();
  }
  return logits && subset ? nl : M;
}

// Appends are deferred: the next mtp_draft folds them into its first pass (one MTP pass per cycle saved); anything
// that would see stale MTP state first (a target forward, slot/page copies, resets) flushes them on its own.
void Model::mtp_append(const int* rows, const int* pos, const int* slot, int n) {
  if (!has_mtp || !n) return;
  for (int i = 0; i < n; i++) {
    int* r = &h_recent[(size_t)slot[i] * 2];
    r[0] = r[1], r[1] = last_tokens[rows[i]];
  }
  if (!mtp_fold) return mtp_append_now(rows, pos, slot, n);
  pa_rows.insert(pa_rows.end(), rows, rows + n);
  pa_pos.insert(pa_pos.end(), pos, pos + n);
  pa_slot.insert(pa_slot.end(), slot, slot + n);
}
void Model::mtp_flush() {
  if (pa_rows.empty()) return;
  mtp_append_now(pa_rows.data(), pa_pos.data(), pa_slot.data(), (int)pa_rows.size());
  pa_rows.clear(), pa_pos.clear(), pa_slot.clear();
}
void Model::mtp_append_now(const int* rows, const int* pos, const int* slot, int n) {
  StepHost mh;
  std::vector<int> src, pslot, prow, toks;
  for (int i = 0; i < n;) {
    int j = i;
    while (j < n && slot[j] == slot[i]) j++;
    toks.clear();
    int first = -1;
    for (int k = i; k < j; k++) {
      if (pos[k] < 1) continue;
      if (first < 0) first = pos[k] - 1;
      toks.push_back(last_tokens[rows[k]]);
      src.push_back(k > i ? rows[k - 1] : -1 - slot[i]);
    }
    if (!toks.empty()) mh.add(slot[i], first, toks.data(), (int)toks.size(), 0);
    pslot.push_back(slot[i]);
    prow.push_back(rows[j - 1]);
    i = j;
  }
  mtp_run(mh, src, false, false);
  // the last committed row's hidden becomes the slot's MTP input for the next row
  int si = mstage_i++ % NSTAGE;
  CK(cudaEventSynchronize(mstage_ev[si]));
  int* p = mh_pinned[si];
  memcpy(p, pslot.data(), pslot.size() * 4);
  memcpy(p + pslot.size(), prow.data(), prow.size() * 4);
  CK(cudaMemcpyAsync(md_pslot, p, pslot.size() * 4, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(md_prow, p + pslot.size(), prow.size() * 4, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(mstage_ev[si], st));
  k_scatter_prev(md_pslot, md_prow, hs, (int)pslot.size(), mtp_prev, st);
}

void Model::mtp_compact(const std::vector<int>& rows) {
  int n = (int)rows.size(), si = mstage_i++ % NSTAGE;
  CK(cudaEventSynchronize(mstage_ev[si]));
  memcpy(mh_pinned[si], rows.data(), n * 4);
  CK(cudaMemcpyAsync(md_lrows, mh_pinned[si], n * 4, cudaMemcpyHostToDevice, st));
  CK(cudaEventRecord(mstage_ev[si], st));
  gather_rows_w_kernel<<<n, 256, 0, st>>>(mtp_hs, HCW, md_lrows, xl);
  CK(cudaMemcpyAsync(mtp_hs, xl, (size_t)n * HCW * 2, cudaMemcpyDeviceToDevice, st));
}

// After a draft pass (its logits in this->logits, rows in pass order): rows of sampled sequences get a draft sampled
// from the MTP distribution instead of the argmax (md_am overwritten), q recorded for the verify. seqs: sequence of each
// row (null: row j = sequence j); `it`: the drafts' index in the block.
void Model::mtp_qs(int it, const int* seqs, int n, int kstride) {
  if (!mtp_samp || n <= 0) return;
  h_qs.resize(n), h_qdst.resize(n);
  bool any = false;
  for (int j = 0; j < n; j++) {
    const int s = seqs ? seqs[j] : j;
    DraftSamp d = mtp_samp[s];
    h_qdst[j] = -1;
    if (d.temp >= 1e-5f) d.pos += it, h_qdst[j] = s * kstride + it, any = true;
    h_qs[j] = d;
  }
  if (!any) return;
  // pageable sources: the copies return once staged, so the vectors may change afterwards
  CK(cudaMemcpyAsync(md_samp, h_qs.data(), sizeof(DraftSamp) * n, cudaMemcpyHostToDevice, st));
  CK(cudaMemcpyAsync(md_qdst, h_qdst.data(), sizeof(int) * n, cudaMemcpyHostToDevice, st));
  const int V = lm8.q ? lm8d.N : VOCAB;
  Sampler::draft_sample(logits, V, V, n, md_samp, md_qdst, md_am, md_qid, md_qp, st);
  if (d_vmap) vmap_ids_kernel<<<n, 32, 0, st>>>(md_am, n, d_vmap, md_qdst, md_samp, md_qid);
}

void Model::mtp_draft(const int* slot, const int* pos, const int* bonus, int S, int k, int* out, int* nd,
                      const int* stop_d1) {
  NvRange nv_draft("mtp_draft");
  if (!has_mtp) DIE("mtp_draft without MTP");
  // Depth by load (offline, tok/s; 2026-11-05): up to 8 decoders the adaptive chain to 6 wins (B=1 57-59 vs 53 at fixed 3;
  // B=8 228-241 vs 219-229); above that each verify row costs more than it brings, fixed 4 drafts wins (B=16 371 vs 339,
  // B=32 553 vs 522; fixed 3 is 360 / 553, fixed 2 is 524 at B=32).
  static const bool adapt_on = env_int("DRAFT_ADAPT", 1);
#ifdef Q4  // Qwen4-35B-A3B (8 of 256 experts per token): 2 drafts above deep_n decoders. DGX Spark, NVFP4 + MTP, fast preset, 3 drafts
  constexpr int kWideDepth = 2;  // by default: 16k follow-up fleets at 16 / 32 / 64 agents +10 / +9 / +7% tok/s and tok/J, 1-8 agents unchanged
#else
  constexpr int kWideDepth = 4;
#endif
  static const int deep_n = env_int("DRAFT_DEEP_N", 8), wide_depth = env_int("DRAFT_WIDE_DEPTH", kWideDepth);
  static const int wide_n = env_int("DRAFT_WIDE_N", 5);
  const bool adapt = adapt_on && S <= deep_n;
  const int kstride = k;
  if (!adapt && adapt_on) k = std::min(k, wide_depth);
  static const float c_prod = env_int("DRAFT_PROD_PCT", 40) / 100.f, c_floor = env_int("DRAFT_FLOOR_PCT", 50) / 100.f;
  std::vector<int> am((size_t)kstride * S);
  std::vector<float> pr(adapt ? S : 0);
  int it0 = 0;
  {  // the verify's first row is already known: its n-gram rows can fault in while the drafts run
    std::vector<long long> ids;
    ids.reserve((size_t)S * PLE_H);
    for (int s = 0; s < S; s++) ple_row_ids(bonus[s], h_recent[(size_t)slot[s] * 2 + 1], h_recent[(size_t)slot[s] * 2], ids);
    ple_ahead(ids);
  }
  if (!pa_rows.empty() && (int)pa_rows.size() + S <= max_rows) {
    // pass 0 = pending appends + each sequence's first draft row (after its committed rows, hidden = last committed)
    int n = (int)pa_rows.size();
    std::vector<std::pair<int, int>> rng(max_slots + n_snap, {-1, -1});
    for (int i = 0; i < n;) {
      int j = i;
      while (j < n && pa_slot[j] == pa_slot[i]) j++;
      if (rng[pa_slot[i]].first >= 0) DIE("mtp fold: slot %d appended twice", pa_slot[i]);
      rng[pa_slot[i]] = {i, j};
      i = j;
    }
    StepHost mh;
    std::vector<int> src, toks, pslot, prow;
    std::vector<char> done(max_slots + n_snap, 0);
    auto add_seq = [&](int sl, int draft_tok, int draft_pos) {
      toks.clear();
      int first = -1;
      auto [i, j] = rng[sl];
      if (i >= 0) {
        for (int q = i; q < j; q++) {
          if (pa_pos[q] < 1) continue;
          if (first < 0) first = pa_pos[q] - 1;
          toks.push_back(last_tokens[pa_rows[q]]);
          src.push_back(q > i ? pa_rows[q - 1] : -1 - sl);
        }
        pslot.push_back(sl);
        prow.push_back(pa_rows[j - 1]);
      }
      if (draft_pos >= 0) {
        if (first < 0) first = draft_pos;
        else if (first + (int)toks.size() != draft_pos) DIE("mtp fold: slot %d draft at %d after %d", sl, draft_pos, first + (int)toks.size());
        toks.push_back(draft_tok);
        src.push_back(i >= 0 ? pa_rows[j - 1] : -1 - sl);
      }
      if (!toks.empty()) mh.add(sl, first, toks.data(), (int)toks.size(), draft_pos >= 0 ? 1 : 0);
      done[sl] = 1;
    };
    for (int s = 0; s < S; s++) add_seq(slot[s], bonus[s], pos[s] - 1);
    for (int i = 0; i < n; i++)
      if (!done[pa_slot[i]]) add_seq(pa_slot[i], 0, -1);
    mtp_run(mh, src, false, true);
    mtp_qs(0, nullptr, S, kstride);
    CK(cudaMemcpyAsync(am.data(), md_am, S * 4, cudaMemcpyDeviceToHost, st));
    int si = mstage_i++ % NSTAGE;  // committed rows' hidden -> per-slot MTP input (after the pass read the old one)
    CK(cudaEventSynchronize(mstage_ev[si]));
    int* p = mh_pinned[si];
    memcpy(p, pslot.data(), pslot.size() * 4);
    memcpy(p + pslot.size(), prow.data(), prow.size() * 4);
    CK(cudaMemcpyAsync(md_pslot, p, pslot.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaMemcpyAsync(md_prow, p + pslot.size(), prow.size() * 4, cudaMemcpyHostToDevice, st));
    CK(cudaEventRecord(mstage_ev[si], st));
    k_scatter_prev(md_pslot, md_prow, hs, (int)pslot.size(), mtp_prev, st);
    pa_rows.clear(), pa_pos.clear(), pa_slot.clear();
    it0 = 1;
  } else {
    mtp_flush();
  }
  static const bool want_p = env_int("SPEC_PROBS", 0);
  if (want_p) h_dp.assign((size_t)k * S, 0.f);
  if (want_p && it0 == 1 && (!adapt || !nd)) CK(cudaMemcpyAsync(h_dp.data(), md_p, S * 4, cudaMemcpyDeviceToHost, st));
  if (!adapt || !nd) {
    for (int it = it0; it < k; it++) {
      StepHost mh;
      std::vector<int> src;
      for (int s = 0; s < S; s++) {
        int t = it == 0 ? bonus[s] : 0;
        mh.add(slot[s], pos[s] - 1 + it, &t, 1, 1);
        if (it == 0) src.push_back(-1 - slot[s]);
      }
      mtp_run(mh, src, it > 0, true);
      mtp_qs(it, nullptr, S, kstride);
      CK(cudaMemcpyAsync(am.data() + (size_t)it * S, md_am, S * 4, cudaMemcpyDeviceToHost, st));
      if (want_p) CK(cudaMemcpyAsync(h_dp.data() + (size_t)it * S, md_p, S * 4, cudaMemcpyDeviceToHost, st));
    }
    CK(cudaStreamSynchronize(st));
    for (int s = 0; s < S; s++)
      for (int it = 0; it < k; it++) out[(size_t)s * kstride + it] = am[(size_t)it * S + s];
    if (nd)
      for (int s = 0; s < S; s++) nd[s] = k;
    return;
  }
  // Adaptive chain: the host reads each pass's drafts and probabilities and only the live chains go on. Only how many
  // rows get verified changes, so the committed tokens are the target's either way.
  std::vector<int> act(S), next;  // act[j] = sequence of row j of the pass just run
  for (int s = 0; s < S; s++) act[s] = s;
  if (it0 == 0) {  // no fold: the first pass still has to run
    StepHost mh;
    std::vector<int> src;
    for (int s = 0; s < S; s++) {
      mh.add(slot[s], pos[s] - 1, &bonus[s], 1, 1);
      src.push_back(-1 - slot[s]);
    }
    mtp_run(mh, src, false, true);
    mtp_qs(0, nullptr, S, kstride);
    CK(cudaMemcpyAsync(am.data(), md_am, S * 4, cudaMemcpyDeviceToHost, st));
  }
  // (the fold path above queued the copy of md_am; the probabilities were written by the same pass)
  CK(cudaMemcpyAsync(pr.data(), md_p, S * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  std::vector<float> prod(S, 1.f);
  for (int s = 0; s < S; s++) nd[s] = 0;
  const bool product = S <= wide_n;
  // Single-stream depth (2026-11-28): with up to DRAFT_DEEP_CAP_N (1) decoders the chain may run to DRAFT_BLOCK - 1 drafts
  // and stops on DRAFT_SOLO_PCT (default = DRAFT_PROD_PCT); more decoders keep the old depth cap DRAFT_BASE_CAP (6), so a
  // deeper DRAFT_BLOCK changes nothing above one stream. With DRAFT_BLOCK=7 (default) every cap is 6, as before.
  static const int cap_n = env_int("DRAFT_DEEP_CAP_N", 1), base_cap = env_int("DRAFT_BASE_CAP", 6);
  static const float c_solo = env_int("DRAFT_SOLO_PCT", env_int("DRAFT_PROD_PCT", 40)) / 100.f;
  const int kmax = S <= cap_n ? k : std::min(k, base_cap);
  const float c_p = S <= cap_n ? c_solo : c_prod;
  std::vector<long long> ahead;
  for (int it = 0; it < kmax; it++) {
    next.clear();
    ahead.clear();
    std::vector<int> keep;
    for (int j = 0; j < (int)act.size(); j++) {
      int s = act[j];
      float p = pr[j];
      bool propose = true, more = true;
      if (product) {
        prod[s] *= p;
        if (prod[s] < c_p) propose = it == 0, more = false;
      } else if (p < c_floor) {
        propose = it == 0, more = false;
      }
      if (!propose) continue;
      out[(size_t)s * k + it] = am[j];
      nd[s] = it + 1;
      if (it == 0 && stop_d1 && (stop_d1[s] == -2 || stop_d1[s] == am[j])) more = false;  // a copy chain takes over
      {
        const int* c = &out[(size_t)s * k];
        long long t1 = it >= 1 ? c[it - 1] : bonus[s];
        long long t2 = it >= 2 ? c[it - 2] : it == 1 ? bonus[s] : h_recent[(size_t)slot[s] * 2 + 1];
        ple_row_ids(am[j], t1, t2, ahead);
      }
      if (more && it + 1 < kmax) next.push_back(s), keep.push_back(j);
    }
    ple_ahead(ahead);
    if (next.empty()) break;
    if (keep.size() < act.size()) mtp_compact(keep);
    StepHost mh;
    std::vector<int> none;
    for (int s : next) {
      int t = out[(size_t)s * k + it];
      mh.add(slot[s], pos[s] + it, &t, 1, 1);
    }
    mtp_run(mh, none, false, true);
    mtp_qs(it + 1, next.data(), (int)next.size(), kstride);
    CK(cudaMemcpyAsync(am.data(), md_am, next.size() * 4, cudaMemcpyDeviceToHost, st));
    CK(cudaMemcpyAsync(pr.data(), md_p, next.size() * 4, cudaMemcpyDeviceToHost, st));
    {
      NvRange nv("mtp_sync");
      CK(cudaStreamSynchronize(st));
    }
    act = next;
  }
}


// ---------------------------------------------------------------- snapshot tier (host / disk), fn-tier 17 Dec 2026
// DeepSeek's tier (ds_model.cu) for the FN family (Flash-Next, Qwen4). One rank only (refused under EP).
namespace {
struct FnTierHdr {
  char magic[8];
  int32_t L, npages, ntoks, page;
  uint64_t id, sig, page_bytes, slot_bytes, blob_bytes;
};
double fn_now_s() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
uint64_t fnv_bytes(uint64_t h, const void* p, size_t n) {
  const uint8_t* b = (const uint8_t*)p;
  for (size_t i = 0; i < n; i++) h = (h ^ b[i]) * 1099511628211ULL;
  return h;
}
uint64_t fnv_file(uint64_t h, const std::string& path) {
  FILE* f = fopen(path.c_str(), "rb");
  if (!f) return fnv_bytes(h, "-", 1);
  char buf[65536];
  size_t n;
  while ((n = fread(buf, 1, sizeof buf, f)) > 0) h = fnv_bytes(h, buf, n);
  fclose(f);
  return h;
}
}  // namespace

std::string Model::tier_path(uint64_t id) const {
  char b[80];
  snprintf(b, sizeof b, "/%016llx-%016llx.fntier", (unsigned long long)tier_sig, (unsigned long long)id);
  return tier_dir + b;
}

// Walk a slot's state + pages in copy_slot / copy_page's order: mv(device pointer, bytes) for each region; the 16
// bytes of n-gram tokens go through hostmv. Returns the bytes walked (= tier_slot_bytes + pages x tier_page_bytes).
size_t Model::tier_walk(int slot, const std::vector<int>& pages, const std::function<void(void*, size_t)>& mv,
                        const std::function<void(int*)>& hostmv) {
  mtp_flush();
  size_t o = 0;
  auto m2 = [&](void* p, size_t n) { mv(p, n), o += n; };
  const size_t sb = (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz(), cb = (size_t)3 * GDN_CONV * 2, pb = (size_t)PLE_HIST * HCW;
  for (auto p : gstate) m2((uint8_t*)p + (size_t)slot * sb, sb);
  for (auto p : cstate) m2((uint8_t*)p + (size_t)slot * cb, cb);
  m2(ple_cs + (size_t)slot * pb, pb * 2);
  if (has_mtp) m2(mtp_prev + (size_t)slot * HCW, HCW * 2);
  int meta[4] = {h_ple_tok[slot * 2], h_ple_tok[slot * 2 + 1], h_recent[slot * 2], h_recent[slot * 2 + 1]};
  hostmv(meta);
  h_ple_tok[slot * 2] = meta[0], h_ple_tok[slot * 2 + 1] = meta[1], h_recent[slot * 2] = meta[2], h_recent[slot * 2 + 1] = meta[3];
  o += sizeof meta;
  const size_t ib = (size_t)PAGE * IDX_D, kb = (size_t)(PAGE / 4) * IDX_D;
  for (int pg : pages)
    for (size_t i = 0; i < kc.size(); i++) {
      const size_t vb = (size_t)ATT_KVH * PAGE * ATT_D * kv_esz_at((int)i);
      m2((uint8_t*)kc[i] + (size_t)pg * vb, vb);
      m2((uint8_t*)vc[i] + (size_t)pg * vb, vb);
      m2(idxk[i] + (size_t)pg * ib, ib * 2);
      m2(cbk[i] + (size_t)pg * kb, kb * 2);
    }
  if (o != tier_slot_bytes + pages.size() * tier_page_bytes)
    DIE("tier: blob layout %zu != %zu", o, tier_slot_bytes + pages.size() * tier_page_bytes);
  return o;
}

// host-memory copy (HOST_SNAP_GB only: that tier's size is its cap)
void Model::tier_state(int slot, const std::vector<int>& pages, uint8_t* buf, bool save) {
  size_t o = 0;
  tier_walk(slot, pages,
            [&](void* dev, size_t n) {
              if (save) CK(cudaMemcpyAsync(buf + o, dev, n, cudaMemcpyDeviceToHost, st));
              else CK(cudaMemcpyAsync(dev, buf + o, n, cudaMemcpyHostToDevice, st));
              o += n;
            },
            [&](int* meta) {
              CK(cudaStreamSynchronize(st));
              if (save) memcpy(buf + o, meta, 16);
              else memcpy(meta, buf + o, 16);
              o += 16;
            });
  CK(cudaStreamSynchronize(st));
}

void Model::tier_init(const std::string& model_dir) {
  tier_host_cap = (size_t)env_int("HOST_SNAP_GB", 0) << 30;
  tier_disk_cap = (size_t)env_int("DISK_SNAP_GB", 200) << 30;
  tier_min = env_int("TIER_MIN", 4096);
  tier_wt = env_int("TIER_WT", 1);
  tier_dir = getenv("SNAP_DIR") ? getenv("SNAP_DIR") : "";
  tier_pol = tier_ttl::policy_from_env();
  if (!tier_on()) return;
  if (ep > 1) {
    fprintf(stderr, "fn: snapshot tier refused: not supported with EP=%d (SNAP_DIR / HOST_SNAP_GB ignored)\n", ep);
    tier_host_cap = 0, tier_dir.clear();
    return;
  }
  tier_slot_bytes = gstate.size() * (size_t)GDN_VH * GDN_DK * GDN_DV * state_esz() + cstate.size() * (size_t)3 * GDN_CONV * 2 +
                    (size_t)PLE_HIST * HCW * 2 + (has_mtp ? (size_t)HCW * 2 : 0) + 4 * sizeof(int);
  tier_page_bytes = 0;
  for (size_t i = 0; i < kc.size(); i++)
    tier_page_bytes += 2 * (size_t)ATT_KVH * PAGE * ATT_D * kv_esz_at((int)i) + ((size_t)PAGE + PAGE / 4) * IDX_D * 2;
  // signature: the checkpoint (config + index + every shard's size), the geometry, the numerics knobs and the binary
  uint64_t h = 1469598103934665603ULL;
  h = fnv_file(h, model_dir + "/config.json");
  h = fnv_file(h, model_dir + "/model.safetensors.index.json");
  {
    std::vector<std::pair<std::string, long long>> shards;
    if (DIR* d = opendir(model_dir.c_str())) {
      while (dirent* e = readdir(d)) {
        std::string f = e->d_name;
        struct stat sb;
        if (f.size() > 12 && f.compare(f.size() - 12, 12, ".safetensors") == 0 && stat((model_dir + "/" + f).c_str(), &sb) == 0)
          shards.push_back({f, (long long)sb.st_size});
      }
      closedir(d);
    }
    std::sort(shards.begin(), shards.end());
    for (auto& [f, n] : shards) h = fnv_bytes(fnv_bytes(h, f.data(), f.size()), &n, sizeof n);
  }
  const long long geo[] = {(long long)tier_slot_bytes, (long long)tier_page_bytes, (long long)kc.size(), (long long)gstate.size(),
                           (long long)state_esz(), kv8, mtp_kv16, has_mtp, PAGE};
  h = fnv_bytes(h, geo, sizeof geo);
  // knobs that change the numbers a prefill writes (a preset switch must not restore the other preset's KV/state)
  static const char* knobs[] = {"EXACT", "KV8", "KV4", "STATE", "LM8", "HC8", "Q4_DENSE8", "ATTN8", "ATTN16", "ATTN16F", "ATTN_V1",
                                "GDN_WY", "MTP_KV16", "MTP_BF16", "EXACT_TC", "EXACT_TC_VAR", "EXACT_GEMM2", "EXACT_BMMA_MAX", "FP8",
                                "W4A8", "QA8", "DENSE8", "MOE8", "FN_FAST", "PRESET"};
  for (const char* k : knobs) {
    const char* v = getenv(k);
    h = fnv_bytes(fnv_bytes(h, k, strlen(k)), v ? v : "\x01", v ? strlen(v) : 1);
  }
  if (!env_int("TIER_ANY_BUILD", 0)) {  // the engine binary: an upgrade starts an empty tier (re-warm), never mixes builds
    struct stat sb;
    if (stat("/proc/self/exe", &sb) == 0) {
      long long id[2] = {(long long)sb.st_size, (long long)sb.st_mtime};
      h = fnv_bytes(h, id, sizeof id);
    }
  }
  tier_sig = h;
  if (!tier_dir.empty()) tier_io.init(st);
  tier_ttl::ForeignSweep foreign;
  const double t_start = tier_ttl::now();
  if (!tier_dir.empty()) {
    for (size_t i = 1; i <= tier_dir.size(); i++)  // mkdir -p (the parent may not exist yet: every write failed, 17 Dec)
      if (i == tier_dir.size() || tier_dir[i] == '/') mkdir(tier_dir.substr(0, i).c_str(), 0700);
    std::vector<std::pair<double, uint64_t>> order;
    char pre[24];
    snprintf(pre, sizeof pre, "%016llx-", (unsigned long long)tier_sig);
    // SNAP_FOREIGN_DAYS (0.8.3): another signature's files (another build, preset or checkpoint), and .tmp files a
    // stopped writer left, once idle for that long; younger ones stay for a rollback and are counted as left alone
    foreign = tier_ttl::sweep_foreign(tier_dir, tier_pol, t_start,
                                      [&](const std::string& f) { return tier_ttl::fn_foreign(f, tier_sig); });
    if (DIR* d = opendir(tier_dir.c_str())) {
      while (dirent* e = readdir(d)) {
        const std::string f = e->d_name;
        if (f.size() < 7 || f.compare(f.size() - 7, 7, ".fntier")) continue;
        if (f.compare(0, 17, pre)) continue;  // another signature's (counted by the sweep above)
        const std::string path = tier_dir + "/" + f;
        FILE* fp = fopen(path.c_str(), "rb");
        FnTierHdr hd{};
        bool ok = fp && fread(&hd, sizeof hd, 1, fp) == 1 && !memcmp(hd.magic, "FNTIER01", 8) && hd.sig == tier_sig &&
                  hd.page == PAGE && hd.page_bytes == tier_page_bytes && hd.slot_bytes == tier_slot_bytes &&
                  hd.blob_bytes == tier_slot_bytes + (size_t)hd.npages * tier_page_bytes && hd.ntoks == hd.L && hd.L > 0;
        TierEnt en;
        if (ok) {
          en.toks.resize(hd.ntoks);
          ok = fread(en.toks.data(), 4, hd.ntoks, fp) == (size_t)hd.ntoks;
        }
        struct stat sb;
        if (fp) fstat(fileno(fp), &sb), fclose(fp);
        if (!ok) {
          fprintf(stderr, "fn: tier: ignoring %s (layout differs)\n", path.c_str());
          continue;
        }
        en.L = hd.L, en.npages = hd.npages, en.bytes = hd.blob_bytes, en.disk = true;
        const double mt = (double)sb.st_mtim.tv_sec + 1e-9 * sb.st_mtim.tv_nsec;
        en.last = mt;  // its last use (a hit touches the file)
        tier[hd.id] = std::move(en);
        tier_disk_used += hd.blob_bytes;
        order.push_back({mt, hd.id});
      }
      closedir(d);
    }
    std::sort(order.begin(), order.end());
    for (auto& [t, id] : order) tier[id].used = ++tier_clock;
    tier_expire(t_start, "at start");
  }
  fprintf(stderr, "fn: snapshot tier: host %.1f GiB, disk %s (cap %.0f GiB), %zu entries on disk (%.2f GiB), %zu of other "
                  "builds/configs left alone (%.2f GiB), %zu removed (%.2f GiB, idle over SNAP_FOREIGN_DAYS), min %d, "
                  "write-through %d, sig %016llx, %.1f MiB per 1k tokens, staging buffer %zu MiB; %s\n",
          tier_host_cap / 1073741824.0, tier_dir.empty() ? "off" : tier_dir.c_str(), tier_disk_cap / 1073741824.0, tier.size(),
          tier_disk_used / 1073741824.0, foreign.kept, foreign.kept_bytes / 1073741824.0, foreign.removed,
          foreign.removed_bytes / 1073741824.0, tier_min, tier_wt, (unsigned long long)tier_sig,
          tier_page_bytes * (1000.0 / PAGE) / 1048576.0, tier_io.cap >> 20, tier_pol.describe().c_str());
}

void Model::tier_drop(uint64_t id) {
  auto it = tier.find(id);
  if (it == tier.end()) return;
  if (!it->second.host.empty()) tier_host_used -= it->second.bytes;
  if (it->second.disk) tier_disk_used -= it->second.bytes;  // the accounting first, then the file
  const bool disk = it->second.disk;
  tier.erase(it);
  if (disk) unlink(tier_path(id).c_str());
}

void Model::tier_used(uint64_t id, TierEnt& e) {
  e.used = ++tier_clock;
  e.last = tier_ttl::now();
  if (e.disk) tier_ttl::touch(tier_path(id), e.last);
}

size_t Model::tier_expire(double t, const char* when) {
  size_t freed = 0;
  const size_t n = tier_ttl::expire(
      tier, tier_pol, t, [&](uint64_t, const TierEnt& e) { return std::make_pair(tier_pol.pinned_len(e.L), e.last); },
      [](const TierEnt& e) { return e.bytes; }, [&](uint64_t id) { tier_drop(id); }, &freed);
  if (n) {
    tier_expired += (long)n, tier_expired_bytes += freed;
    fprintf(stderr, "fn: tier: %zu entries expired %s (%.2f GiB; %s); %zu left (%.2f GiB on disk)\n", n, when,
            freed / 1073741824.0, tier_pol.describe().c_str(), tier.size(), tier_disk_used / 1073741824.0);
  }
  return n;
}

void Model::tier_tick() {
  if (!tier_on() || tier.empty()) return;
  const double t = tier_ttl::now();
  if (tier_sw.due(tier_pol, t)) tier_expire(t, "(timer)");
}

void Model::tier_trim() {
  auto lru = [&](bool host) {
    auto v = tier.end();
    for (auto it = tier.begin(); it != tier.end(); ++it)
      if ((host ? !it->second.host.empty() : it->second.disk) && (v == tier.end() || it->second.used < v->second.used)) v = it;
    return v;
  };
  auto drop = [&](std::map<uint64_t, TierEnt>::iterator it, bool host_only) {
    if (!it->second.host.empty()) tier_host_used -= it->second.bytes;
    std::vector<uint8_t>().swap(it->second.host);
    if (!host_only || !it->second.disk) tier_drop(it->first);
  };
  for (auto v = lru(true); tier_host_used > tier_host_cap && v != tier.end(); v = lru(true)) drop(v, true);
  for (auto v = lru(false); !tier_dir.empty() && tier_disk_used > tier_disk_cap && v != tier.end(); v = lru(false)) drop(v, false);
}

void Model::tier_put(uint64_t id, int sslot, const std::vector<int>& pages, const std::vector<int>& toks) {
  const int L = (int)toks.size();
  auto it = tier.find(id);
  if (it != tier.end()) {
    tier_used(id, it->second);
    return;
  }
  const double t0 = fn_now_s();
  TierEnt e;
  e.L = L, e.npages = (int)pages.size(), e.bytes = tier_slot_bytes + pages.size() * tier_page_bytes, e.used = ++tier_clock;
  e.last = tier_ttl::now();
  e.toks = toks;
  if (tier_host_cap) {
    e.host.resize(e.bytes);
    tier_state(sslot, pages, e.host.data(), true);
  }
  const double t1 = fn_now_s();
  if (!tier_dir.empty() && tier_io.buf) {
    // streamed: device -> TIER_BUF_MB pinned buffer -> file, flushed and dropped from the page cache chunk by chunk
    const std::string path = tier_path(id), tmp = path + ".tmp";
    FnTierHdr hd{};
    memcpy(hd.magic, "FNTIER01", 8);
    hd.L = L, hd.npages = e.npages, hd.ntoks = L, hd.page = PAGE;
    hd.id = id, hd.sig = tier_sig, hd.page_bytes = tier_page_bytes, hd.slot_bytes = tier_slot_bytes, hd.blob_bytes = e.bytes;
    bool ok = tier_io.open_write(tmp.c_str(), &hd, sizeof hd);
    tier_io.host_out(toks.data(), (size_t)L * 4);
    tier_walk(sslot, pages, [&](void* dev, size_t n) { tier_io.dev_out(dev, n); },
              [&](int* meta) { tier_io.host_out(meta, 16); });
    ok = tier_io.close_write() && ok;
    if (ok && rename(tmp.c_str(), path.c_str()) == 0) e.disk = true, tier_disk_used += e.bytes, tier_ttl::touch(path, e.last);
    else unlink(tmp.c_str()), fprintf(stderr, "fn: tier: could not write %s (%s)\n", path.c_str(), strerror(errno));
  }
  if (!e.host.empty()) tier_host_used += e.bytes;
  if (e.host.empty() && !e.disk) return;
  const size_t bytes = e.bytes;
  tier[id] = std::move(e);
  tier_puts++;
  fprintf(stderr, "fn: tier put %016llx: %d tokens, %d pages, %.0f MiB, host copy %.0f ms, disk %.0f ms (staged through %zu MiB)\n",
          (unsigned long long)id, L, (int)pages.size(), bytes / 1048576.0, 1e3 * (t1 - t0), 1e3 * (fn_now_s() - t1), tier_io.cap >> 20);
  tier_trim();
}

bool Model::tier_get(uint64_t id, int slot, const std::vector<int>& pages) {
  auto it = tier.find(id);
  if (it == tier.end()) return false;
  TierEnt& e = it->second;
  // 0.8.0 (item 30): an entry that cannot be restored (a file deleted or truncated under the running server, a disk
  // error, a page count that does not match) is a cache miss, never a DIE: log it, drop the entry, and return false so
  // the scheduler resets the slot and prefills the prompt normally.
  auto miss = [&](const char* why) {
    fprintf(stderr, "fn: tier get %016llx: %s (%s); entry dropped, the prompt is prefilled instead\n",
            (unsigned long long)id, why, tier_path(id).c_str());
    tier_drop(id);
    tier_misses++;
    return false;
  };
  if ((int)pages.size() != e.npages) return miss("page count does not match the entry");
  const double t0 = fn_now_s();
  bool from_disk = false;
  if (!e.host.empty()) {
    tier_state(slot, pages, e.host.data(), false);
  } else {
    // streamed: file -> TIER_BUF_MB pinned buffer -> device
    errno = 0;
    bool ok = tier_io.open_read(tier_path(id).c_str(), (off_t)sizeof(FnTierHdr) + (off_t)e.L * 4);
    tier_walk(slot, pages, [&](void* dev, size_t n) { tier_io.dev_in(dev, n); }, [&](int* meta) { tier_io.host_in(meta, 16); });
    ok = tier_io.close_read() && ok;
    if (!ok) return miss(errno ? strerror(errno) : "short read");
    from_disk = true;
    tier_disk_gets++;
  }
  tier_used(id, e);
  tier_gets++;
  fprintf(stderr, "fn: tier get %016llx: %d tokens into slot %d from %s, %.0f ms\n", (unsigned long long)id, e.L, slot,
          from_disk ? "disk" : "host", 1e3 * (fn_now_s() - t0));
  return true;
}
