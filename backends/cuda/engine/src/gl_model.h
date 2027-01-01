// Muse Glimmer 1.5 30B (meta-models/Muse-Glimmer-1.5-30B-NVFP4, ModelOpt MIXED_PRECISION) on GB10: the model (lane
// glimspark, 20 Dec 2026). Text path; the vision tower lives in the front end. Spec: mlx_vlm's muse_glimmer (language.py)
// and the Mac engine's Glimmer path (backends/metal/src/models/qwen35, cfg.glimmer).
//
// Architecture: 52 dense layers, D 6656, 32 q / 2 KV heads x 128, [sliding x3, global] x 13. Sliding layers: RoPE (NeoX,
// theta 5e5, all 128 dims), window 2048 keys including the current one. Global layers: NoPE. Per head scaleless RMS
// norm on q and k (eps 1e-5), q x qk_scale_factor 3.87, softmax scale 1/sqrt(128), sigmoid output gate (gate_proj).
// Sandwich norms, centred (x (1 + w)): input (1e-5), post-attention (1e-8), pre-FFN (1e-5), post-FFN (1e-8); SwiGLU 19968;
// embedding -> scaleless RMS norm; final RMSNorm (w); logits x output_multiplier, softcap 20; untied lm_head.
//
// `exact` (the default, P1): the checkpoint's NVFP4 weights read natively (e2m1 x e4m3 block scale, the per-tensor
// weight_scale_2 applied to the fp32 accumulator by exact_fp4), bf16 activations into every linear (W4A16; the package's
// W4A4 MLP recipe is the `fast` candidate, KL-gated), fp32 residual stream, norms, RoPE, softmax; bf16 K/V cache.
// Caches: the 13 global layers keep K/V in pages of KPAGE positions through a per-slot block table (the scheduler
// shares pages between a sequence and its prefix snapshots); the 39 sliding layers a per-slot ring of ring_cap rows
// (index = position % cap; a sequence adding more than RING_DIRECT rows in a step keeps them in the step scratch until
// ring_store, as Inkling does). Snapshot slots hold the last WIN - 1 ring rows plus references to the global pages.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "common.h"
#include "gemm.h"
#include "step.h"

// gl_gemm.cu: exact_fp4 with the same bits, faster activation loads for decode / verify steps (GL_GEMM=0: exact_fp4)
void gl_exact_fp4(const bf16* x, const Fp4W& w, bf16* D, const bf16* C, int M, cudaStream_t st);
size_t gl_tile(const Fp4W& w);  // GL_TILED: a tiled copy for gl_exact_fp4 (returns device bytes added)
namespace gl {
constexpr int D = 6656, NL = 52, H = 32, HKV = 2, DH = 128, I = 19968, VOC = 202048, VPAD = 202048, WIN = 2048;
constexpr int QC = H * DH, KVC = HKV * DH;          // 4096, 256
constexpr int NQKV = QC + 2 * KVC + QC;             // [q | k | v | gate] = 8704
constexpr int KPAGE = 256, NGLOB = 13, NSLIDE = NL - NGLOB, SNAP_RING = 2048, RING_DIRECT = 64;
constexpr float EPS = 1e-5f, PEPS = 1e-8f, QK_SCALE = 3.87f, CAP = 20.f, THETA = 500000.f;
__host__ __device__ inline bool is_global(int l) { return (l + 1) % 4 == 0; }
// the drafter's context taps (Meta's assistant: target_layer_ids), the residual after these layers
constexpr int NTAP = 5;
constexpr int TAP_LAYERS[NTAP] = {1, 13, 25, 37, 49};
}  // namespace gl

namespace glk {
struct Step { const int *rseq, *rpos, *sslot, *srow0; };
// Where a K/V row lives (Inkling's KvMap): bt != null: paged (global layers; this step's page rows [sequence][mp]);
// else a ring of cap rows per slot; a long chunk's own rows in the step scratch (rows scr0 + step row) while it runs.
struct KvMap {
  const int* bt = nullptr;
  int mp = 0, cap = 0;
  const int *thr = nullptr, *srow0 = nullptr;
  size_t scr0 = 0;
  const int* swa_min = nullptr;  // optional per-slot minimum valid SWA key position (0 = standard)
};
}  // namespace glk

struct GlLayer {
  bool global = false;
  bf16 *n_in = nullptr, *n_pa = nullptr, *n_pf = nullptr, *n_pff = nullptr;  // centred norm weights
  Fp4W qkvg, o, gu, down;  // NVFP4 (q packed, sfr row-major e4m3 scales, alpha_w = weight_scale_2)
  float s_in = 0, s_dn = 0;  // the package's static MLP input_scale (gate/up, down): the `fast` W4A4 candidate only
};

class GlModel {
 public:
  int max_rows = 0, max_logits = 0, max_slots = 0, max_ctx = 0, ring_cap = 0, max_chunk = 0;
  int n_pages = 0, max_pages = 0, n_snap = 0;
  std::vector<int> h_block_table;  // host [max_slots][max_pages], filled by the scheduler (or identity)
  std::vector<int> slot_len;       // committed positions per state slot (what a snapshot's ring must hold)
  std::vector<GlLayer> L;
  uint8_t *emb_q = nullptr, *emb_s = nullptr;  // NVFP4 embedding [VOC][D/2], scales [VOC][D/16]
  float emb_a = 1.f;
  bf16* fnorm = nullptr;
  Fp4W head;  // lm_head, alpha_w x output_multiplier
  float out_mult = 1.f;
  std::vector<uint8_t*> kc, vc;  // per layer: global [n_pages][KPAGE][KVC], sliding [max_slots][ring_cap][KVC] + scratch
  uint8_t *ringk = nullptr, *ringv = nullptr, *srk = nullptr, *srv = nullptr;
  std::vector<int> sidx;  // layer -> index among the sliding layers (-1: global)
  float* logits = nullptr;  // [max_logits][VPAD] (softcapped)
  int* d_argmax = nullptr;
  std::vector<int> h_argmax;
  cudaStream_t st = nullptr;
  size_t weight_bytes = 0;
  std::string dir;
  // speculative decoding / drafter context (P2): taps = the residual after gl::TAP_LAYERS, bf16 [max_rows][NTAP][D]
  bool spec_on = false;
  bf16* taps = nullptr;
  void enable_spec();

  // Server (scheduler.h) entry: kv_bytes sizes the global page pool; MAX_CTX (131072) from the environment.
  void load(const std::string& dir, int max_rows, int max_logits, int max_slots, size_t kv_bytes, int n_snap = 0);
  // gl_check entry: every slot owns max_ctx positions of pages (identity block table), no snapshot slots.
  void load_linear(const std::string& dir, int max_rows, int max_logits, int max_slots, int max_ctx, int max_chunk);
  void reset_slot(int slot);
  void set_mongrel_kv_swa_min(int slot, int min_pos);
  void copy_slot(int src, int dst);  // the ring window of the source's committed length (async on st)
  void copy_page(int src, int dst);  // one global K/V page, all global layers
  int forward(const StepHost& h);    // returns logit rows; logits / argmax filled for them (synchronous)
  void commit(const int* rows, int n);  // a verify tree's accepted rows (step rows) into the caches (lane glim081s)
  int max_tree = 0;                     // tree rows a step may carry (GL_TREE_ROWS, 256)

 private:
  void init(const std::string& dir);
  void set_step(const StepHost& h);
  glk::KvMap kvmap(bool global) const;
  void layer(int l);
  void lin(const bf16* A, const Fp4W& w, bf16* C, int M, bool mlp = false, float s_static = 0.f);
  int fp4pf = 0, fp4_min = 64;  // GL_FP4_PREFILL (opt-in W4A4 prefill), GL_FP4_MIN rows
  uint8_t *aq4 = nullptr, *asf4 = nullptr;
  float* d_amax = nullptr;
  // lane pf082s, GL_FP4_PREFILL 5 (every layer linear) / 6 (MLP only): one global scale per row (2688 / row amax, the
  // QAD recipe's per-token scale), quantised by the producing kernel (sandwich, swiglu, attention-output quantiser)
  // straight into aq4 / asf4 with rs[row] = 1 / scale; the GEMM applies rs per row in its epilogue (gl_fp4x.cu)
  float* d_rs = nullptr;
  uint8_t *d_lflag = nullptr, *h_lflag = nullptr;  // 1 on logit rows (their bf16 swiglu output is still written)
  bool fq = false;  // this step: per-row FP4 prefill on (mode >= 5 and enough rows)
  int fp4_keep = 0;        // GL_FP4_KEEP (pf082s): mode 5 attention linears kept exact (1 qkv, 2 o)
  bool lin_keep = false;   // set around one lin() call: run it on the exact path
  bool fp4_mlp_only() const { return fp4pf == 3 || fp4pf == 4 || fp4pf == 6; }
  bf16 *xg = nullptr, *yg = nullptr;  // logit rows gathered for their exact recompute under FP4 prefill
  int* d_tab = nullptr;
  int* h_tab = nullptr;  // pinned
  int* d_swa_min = nullptr;  // [max_slots] minimum valid SWA key position (0 for standard requests)
  std::vector<int> h_swa_min;
  int *d_tok = nullptr, *d_rseq = nullptr, *d_rpos = nullptr, *d_sslot = nullptr, *d_srow0 = nullptr, *d_bt = nullptr,
      *d_thr = nullptr, *d_lrows = nullptr, *d_tiles1 = nullptr, *d_tiles8 = nullptr, *d_tiles16 = nullptr;
  int T = 0, S = 0, NLR = 0, n_t1 = 0, n_t8 = 0, n_t16 = 0;
  bool any_long = false, att_tc = true;
  int tc_tok = 8;  // tokens per tensor-core attention block (GL_TC_TOK; pf082s: default 8, was 16)
  bool tc_slide = true;   // GL_TC_SLIDE (pf082s; default on since 21 Dec)
  int tc_kt = 32;         // GL_TC_KT (pf082s; default 32 since 21 Dec)
  int tc_st = 2;          // GL_TC_ST (pf082s)
  bool tc_minb2 = true;   // GL_TC_MINB=2 (pf082s; default since 21 Dec)
  bool fp4_nlr = true;    // GL_FP4_NLR (pf082s)
  static constexpr int SPLIT_MAX = 64;
  int ns_glob = 1, ns_slide = 1, split_chunk = 256, split_chunk_s = 256;
  float* apart = nullptr;
  // token trees (k_attn_tree): scratch K / V by step row per layer, partials, ancestor masks, tiles and row lists
  static constexpr int TREE_TOK = 16, TSPLIT_MAX = 16;
  std::vector<uint8_t*> tk, tv;
  float* tpart = nullptr;
  unsigned long long *d_anc = nullptr, *h_anc = nullptr;
  int *d_tt = nullptr, *d_tl = nullptr, *d_tix = nullptr, *d_crow = nullptr, *h_crow = nullptr;
  int n_tt = 0, n_tl = 0, nz_tg = 1, ch_tg = 64, nz_ts = 1, ch_ts = 64;
  uint16_t* h_img = nullptr;
  bf16* d_img = nullptr;
  int *h_imgrow = nullptr, *d_imgrow = nullptr;
  int n_img = 0;
  // scratch
  float *X = nullptr, *qf = nullptr;
  bf16 *xn = nullptr, *G = nullptr, *ob = nullptr, *Y = nullptr, *GU = nullptr, *Hh = nullptr, *fin = nullptr, *Lb = nullptr;
};

#ifdef GL  // the server build (gl_inferd): scheduler.h and server.cu drive this model through the common Model API
using Model = GlModel;
constexpr int PAGE = gl::KPAGE;
#endif
