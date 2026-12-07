// Inkling 2 Mini (thinkingmachines/Inkling-2-Mini, model_type inkling2_loop) on GB10: the model (started 2026-11-23).
// Text only. Spec: the Metal port in inferd (branch `inkling`, src/models/inkling/model.h + kernels/model/inkling.metal)
// and transformers 5.24 models/inkling2_loop.
//
// `exact` (the default): the checkpoint's own weights read natively; expert weights dequantized exactly in-kernel
// (e2m1 x e4m3 and e4m3 x 2^k are exact in bf16; the per-expert NVFP4 factor amax / 2688 is applied to the fp32
// accumulator), fp32 accumulation everywhere; fp32 residual stream, block states, attention-residual / attention
// softmaxes, short convolutions, router and loop gates; bf16 only at the linears' inputs and outputs and in the K/V
// cache. No activation quantization (transformers does not apply the checkpoint's QAT recipe either).
//
// Architecture: 24 layers, D 2304, 24 q / 8 KV heads x 128, no RoPE (hidden-state-conditioned relative bias), per-token
// sinks, sigmoid output gate, q/k L2 clip, v RMS norm without gamma, k=4 short convs (dynamic K/V taps in the global
// layers 5/11/17/23), block attention residuals over blocks of 6 layers, layers 6..17 run 3 passes (passes 2-3 restart
// from the pre-loop state with 4 messages per layer from the previous pass; rank-64 gates), MoE 128 x top-8 (sigmoid +
// bias, scale 8), softcapped SwiGLU, experts NVFP4 (layers 0-19) / MXFP8 (20-23), final logit softcap 30.
// Caches: 48 layer applications ("apps", HF's cache order: layers 0..23, then pass 2's loop layers, then pass 3's),
// each with its own K/V and 4 conv states. Global apps (8) keep K/V in pages of KPAGE positions addressed through a
// per-slot block table (the scheduler shares pages between a sequence and its prefix snapshots); sliding apps (40) a
// per-slot ring of ring_cap rows (>= 1023 + the most rows a sequence may add in one step), index = position % cap.
// State slots = max_slots live sequences + n_snap snapshot slots: a snapshot holds the conv states and the last 1,023
// ring rows (a compact ring of SNAP_RING rows), plus references to the global pages.
#pragma once
#include <map>
#include <string>
#include <vector>

#include "common.h"
#include "step.h"

namespace ink {
constexpr int D = 2304, NL = 24, H = 24, HKV = 8, DH = 128, VOC = 201024, VU = 200058, DR = 16, REL = 1024, WIN = 1024;
constexpr int NE = 128, TOPK = 8, INTER = 1152, LOOP0 = 6, LOOP1 = 18, PASSES = 3, RANK = 64, BLK = 6;
constexpr int NLOOP = LOOP1 - LOOP0, NAPPS = NL + (PASSES - 1) * NLOOP;  // 48
constexpr int QC = H * DH, KVC = HKV * DH;                               // 3072, 1024
constexpr int TAPE = 8;  // rows of a verify block (bonus + drafts) whose conv inputs wait for the verdict
constexpr int KPAGE = 256, SNAP_RING = 1024, NGLOB = 8, NSLIDE = NAPPS - NGLOB;  // positions per global K/V page
constexpr int NQ = 2 * QC + H * DR + H;  // Wq rows: q | gate | rel | sink = 6552
constexpr int GATE_OFF = QC, REL_OFF = 2 * QC, SINK_OFF = 2 * QC + H * DR;
constexpr int VPAD = 200064;  // logits row stride (Vu rounded up to 8; unembed has 201,024 rows)
constexpr float EPS = 1e-6f, THR_Q = 22.627416997969522f, THR_R = 8.f, LS_ALPHA = 0.1f, LS_FLOOR = 8192.f;
constexpr float CAP_G = 4.f, CAP_U = 25.f, ROUTE_SCALE = 8.f, FINAL_CAP = 30.f;
inline bool is_global(int l) { return (l + 1) % 6 == 0; }
inline bool is_loop(int l) { return l >= LOOP0 && l < LOOP1; }
// HF's cache layer of layer l in pass p (1-based)
inline int app_of(int l, int p) { return p <= 1 || !is_loop(l) ? l : NL + (p - 2) * NLOOP + (l - LOOP0); }
}  // namespace ink

namespace inkk { struct KvMap; }

struct InkExperts {
  uint8_t* w = nullptr;  // [E][N][K/2] (NVFP4 e2m1, low nibble first) or [E][N][K] (MXFP8 e4m3)
  uint8_t* s = nullptr;  // [E][N][K/16] e4m3 or [E][N][K/32] ue8m0
  float* gs = nullptr;   // [E] NVFP4 amax / 2688 (MXFP8: 1)
  int N = 0, K = 0;
  bool fp4 = true;
  size_t w_stride = 0, s_stride = 0;  // bytes per expert
};
struct InkGate { bf16 *down = nullptr, *forget = nullptr, *gain = nullptr; };  // [64][2D], [D][64], [D][64]
struct InkLayer {
  bool global = false, loop = false;
  float *attn_q = nullptr, *mlp_q = nullptr;  // f32 [1 or 3][D], [D]
  bf16 *norm_q = nullptr, *norm_k = nullptr, *norm_v = nullptr, *post_norm = nullptr;  // sliding: all = attn_norm
  bf16* Wqkv = nullptr;  // rows [NQ q|gate|rel|sink][nk k (+ dyn taps)][nk v (+ dyn taps)], K = D
  int nk = 0;            // 1024 (+32 dynamic taps in the global layers)
  bf16* Wo = nullptr;    // [D][QC]
  uint8_t *Wqkv8 = nullptr, *Wo8 = nullptr;  // INK_W8: e4m3 copies with a scale per output row (steps of <= 8 rows)
  float *sqkv = nullptr, *so = nullptr;
  float *qscale = nullptr, *rscale = nullptr, *projT = nullptr;  // [H][DH], [H][DR], [REL][DR]
  float *kconv = nullptr, *vconv = nullptr;  // sliding [KVC][4] (w[c][j] x[t-3+j]); global static_w [4][KVC] (lag)
  float *aconv = nullptr, *mconv = nullptr;  // [D][4]
  bf16* router = nullptr;                     // [E][D]
  float* rbias = nullptr;                     // [E]
  InkExperts w13, w2;
  InkGate gq, gk, gv, gm;
  // `fast` preset (INK_FAST): NVFP4 W4A4 experts through the CUTLASS grouped GEMM (Flash-Next's path)
  uint8_t *w13_sf = nullptr, *w2_sf = nullptr;  // scales in the CUTLASS SF atom layout, per expert
  size_t w13_sfs = 0, w2_sfs = 0;
};

class InkModel {
 public:
  int max_rows = 0, max_logits = 0, max_slots = 0, max_ctx = 0, ring_cap = 0, max_chunk = 0;
  int n_pages = 0, max_pages = 0, n_snap = 0;  // global K/V pages, block-table row length, snapshot state slots
  std::vector<int> h_block_table;              // host [max_slots][max_pages], filled by the scheduler (or identity)
  std::vector<int> slot_len;                   // committed positions per state slot (what a snapshot's ring must hold)
  bool kv8 = false;                            // KV8=1: e4m3 K/V (k x 16, v x 32); `fast` preset
  size_t kv_esz() const { return kv8 ? 1 : 2; }
  std::vector<InkLayer> L;
  bf16 *embed = nullptr, *embed_norm = nullptr, *final_norm = nullptr, *unembed = nullptr;
  float *final_q = nullptr, *msgq = nullptr;  // msgq f32 [NLOOP][4][D] (q, k, v, mlp)
  // caches
  std::vector<uint8_t*> kc, vc;  // per app: global [n_pages][KPAGE][HKV][DH], sliding [max_slots][ring_cap][HKV][DH]
  uint8_t *ringk = nullptr, *ringv = nullptr;    // the sliding apps' rings, one block ([NSLIDE] x the above)
  uint8_t *srk = nullptr, *srv = nullptr;        // snapshot rings [NSLIDE][n_snap][SNAP_RING][HKV][DH]
  std::vector<int> sidx;                         // app -> index among the sliding apps (-1: global)
  float *st_k = nullptr, *st_v = nullptr, *st_a = nullptr, *st_m = nullptr;  // [slots][NAPPS][3][C]
  // outputs
  float* logits = nullptr;  // [max_logits][VPAD] (softcapped; columns >= VU unused)
  int* d_argmax = nullptr;
  std::vector<int> h_argmax;
  cudaStream_t st = nullptr;
  bool w8 = false, head8 = false;  // INK_W8=1 / INK_HEAD8=1: W8 dense attention linears / head for steps of <= 8 rows
  uint8_t* unembed8 = nullptr;
  float* su8 = nullptr;
  bool fast = false;  // INK_FAST=1: NVFP4 activation quant for the NVFP4 experts (W4A4, CUTLASS grouped)
  double t_attn = 0;  // profiling hooks (unused unless INK_PROF)

  // Server (scheduler.h) entry: kv_bytes sizes the global page pool; MAX_CTX (131072) from the environment. A sequence
  // may add up to max_rows rows in a step (max_chunk): more than RING_DIRECT of them go through the step scratch.
  void load(const std::string& dir, int max_rows, int max_logits, int max_slots, size_t kv_bytes, int n_snap = 0);
  // ink_check entry: every slot owns max_ctx positions of pages (identity block table), no snapshot slots.
  void load_linear(const std::string& dir, int max_rows, int max_logits, int max_slots, int max_ctx, int max_chunk);
  void reset_slot(int slot);
  void copy_slot(int src, int dst);  // conv states + the ring window of the source's committed length (async on st)
  void copy_page(int src, int dst);  // one global K/V page, all 8 global apps
  // Speculative decoding (DSpark): a sequence added with spec = 1 is a verify block [bonus, drafts...] (<= TAPE rows):
  // every row is computed exactly as a one-row decode step is (split-K attention per row, the <= 16-row GEMV paths),
  // its K/V rows are written (a rejected position is rewritten before anything attends it), and its conv inputs go to
  // the slot's tape; the next step's seq_npend rows of it are folded into the conv state first. taps: the residual
  // entering layer visits 5 / 23 / 41 and the final norm output, bf16 [max_rows][4][D], for the drafter's context.
  void enable_spec();
  bool spec_on = false;
  std::string dir;  // the checkpoint directory (the drafter's mtp.safetensors is next to the model)
  bf16* taps = nullptr;
  float *tp_k = nullptr, *tp_v = nullptr, *tp_a = nullptr, *tp_m = nullptr;  // [max_slots][NAPPS][TAPE][C]
  int forward(const StepHost& h);  // returns logit rows; logits / argmax filled for them (synchronous)
  size_t weight_bytes = 0;

 private:
  // step tables (device), one upload per step
  void init(const std::string& dir);
  int* d_tab = nullptr;
  int* h_tab = nullptr;  // pinned
  // image rows of this step (2026-11-26): their input embeddings (StepHost::emb), staged in pinned memory (reused only
  // after forward's final stream sync) and copied to d_img; n_img rows, target rows in d_imgrow
  uint16_t* h_img = nullptr;
  bf16* d_img = nullptr;
  int *h_imgrow = nullptr, *d_imgrow = nullptr;
  int n_img = 0;
  int *d_tok = nullptr, *d_rseq = nullptr, *d_rpos = nullptr, *d_sslot = nullptr, *d_srow0 = nullptr,
      *d_tiles = nullptr, *d_srows = nullptr, *d_lrows = nullptr, *d_bt = nullptr, *d_sspec = nullptr,
      *d_snpend = nullptr, *d_thr = nullptr;
  bool tiles_small = false;  // this step: no attention tile has more than 16 rows (verify blocks)
  bool any_long = false;  // this step has a sequence whose rows wait in the step scratch (ring_store after attention)
  int ns_glob = 1, ns_slide = 1;  // split-K grid depth this step (global / sliding apps)
  int cur_ldq = ink::NQ;
  const bool att_mma = env_int("INK_ATT_MMA", 1) != 0;  // prefill attention on tensor cores (hi/lo exact scheme)
  int T = 0, S = 0, n_tiles = 0, n_srows = 0, split_chunk = 256, n_split = 1, max_tile_end = 0;
  // split verify tiles (set_step): splits per tile for the global / sliding apps (0 = none), partials (VS_TILES = the
  // cap on tiles x splits)
  static constexpr int VS_MAX = 16, VS_TILES = 64;
  // W8 (e4m3) dense linears / head on the tensor-core skinny path up to this many rows (bf16 CUTLASS above it)
  static constexpr int W8SK_MAX = 128;
  int vs_glob = 0, vs_slide = 0;
  bool step_spec = false;  // the step holds verify blocks
  float* vpart = nullptr;
  std::vector<int> h_rpos, h_srow0, h_sn;
  // scratch
  float *blocks = nullptr, *hbuf = nullptr, *resid = nullptr, *pre_h = nullptr, *prev_blk = nullptr, *prev_h = nullptr;
  float *aout = nullptr, *msg = nullptr, *gated = nullptr, *mlp_in = nullptr, *xmf = nullptr, *ymoe = nullptr;
  bf16 *xq = nullptr, *xk = nullptr, *xv = nullptr, *xm = nullptr, *G = nullptr, *Gk = nullptr, *Gv = nullptr;
  float *qf = nullptr, *rs = nullptr, *dd = nullptr, *ssqp = nullptr, *apart = nullptr, *rlog = nullptr, *wt = nullptr;
  bf16* hl_a = nullptr;  // INK_HILO (0; 1 = prefill gates / router on tensor cores, hi/lo split: lower KL, -3% prefill)
  float *hl_o = nullptr, *hl_o2 = nullptr;
  bf16 *ob = nullptr, *op = nullptr, *fin = nullptr, *fin_rows = nullptr;
  int *idx = nullptr, *offs = nullptr, *perm = nullptr, *inv = nullptr, *mtiles = nullptr, *mntiles = nullptr;
  bf16 *gu = nullptr, *hh = nullptr, *ye = nullptr;
  // fast preset scratch
  uint8_t *a4q = nullptr, *a4sf = nullptr;
  long long* a4sfoff = nullptr;
  float* a4alpha = nullptr;
  int* a4cnt = nullptr;
  float* a4gin = nullptr;
  unsigned* a4amax = nullptr;
  size_t TDf() const { return (size_t)max_rows * ink::D; }
  void set_step(const StepHost& h);
  struct Pend { bool on = false; int app = 0; const float* cw = nullptr; };
  Pend pend;
  void layer(int l, int pass);
  void row_kernel(bool conv, const void* X, bool xf32, const float* stk, const float* cw, const float* base, int app,
                  float* P, float* copy_to, int nb, const float* Qw, int nq, float* O, const bf16* const* gam, int nnorm,
                  bf16* const* Y, float* Yf);
  void conv_state(const void* X, bool xf32, int ld, float* stk, int C, int app);
  void settle();
  bool fuse_st = false;  // this step: every sequence one plain row, so the conv states advance inside their consumers
  void lin(const bf16* A, const bf16* W, bf16* C, int M, int N, int K);
  // the same with an optional W8 copy (q rows from row0, scales s + row0)
  void lin8(const bf16* A, const bf16* W, const uint8_t* q, const float* s, int row0, bf16* C, int M, int N, int K);
  void attention(const InkLayer& y, int app);
  inkk::KvMap kvmap(bool global) const;
  void moe(const InkLayer& y);
  void moe_fast(const InkLayer& y);
  void head(const std::vector<int>& lrows);
  void body(const StepHost& h);
  std::map<long, cudaGraphExec_t> graphs;
};

#ifdef INK  // the server build (ink_inferd): scheduler.h and server.cu drive this model through the common Model API
using Model = InkModel;
constexpr int PAGE = ink::KPAGE;
#endif
