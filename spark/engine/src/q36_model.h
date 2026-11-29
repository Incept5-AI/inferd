// Qwen3.6-35B-A3B (qwen3_5_moe; unsloth/Qwen3.6-35B-A3B-NVFP4, compressed-tensors mixed): 40 layers, every 4th full
// gated attention (16 q heads, 2 KV heads, head 256), the rest Gated DeltaNet (16 k / 32 v heads), each with a
// 256-expert top-8 MoE (moe_intermediate 512) plus a sigmoid-gated shared expert (512). Layers 0-31: NVFP4 experts and
// shared expert; layers 32-39: FP8 per channel. Attention / GDN projections and lm_head FP8 per channel. MTP head
// (mtp.*, bf16 in the checkpoint, quantized to FP8 per channel at load): one gated-attention + MoE layer.
// Same public interface as the 27B Model (scheduler / server / check build unchanged with -DQ36). Study log: the development notes.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "attn.h"
#include "common.h"
#include "gdn_chunk.h"
#include "gemm.h"
#include "kernels.h"
#include "q36_kernels.h"
#include "ckpt.h"
#include "step.h"

struct Q36Lin {  // dense linear: fp8 per channel or nvfp4
  bool fp4 = false;
  Fp8W f8;
  Fp4W f4;
};

struct Q36Experts {  // one layer's routed experts, stacked per expert, gate / up rows interleaved (2i gate, 2i + 1 up)
  bool fp4 = false;
  uint8_t *w13 = nullptr, *s13 = nullptr, *w2 = nullptr, *s2 = nullptr;  // fp4: packed + e4m3 row-major scales; fp8: e4m3
  float *rs13 = nullptr, *rs2 = nullptr;                                 // [E][N] per output row scale
  size_t w13_st = 0, s13_st = 0, w2_st = 0, s2_st = 0;                   // bytes per expert
  // `fast` (EXACT=0, NVFP4 layers): weight scales in the SF atom layout, per expert alpha = 1 / (wgs * gin) and gin
  uint8_t *sf13 = nullptr, *sf2 = nullptr;
  size_t sf13_st = 0, sf2_st = 0;
  float *al13 = nullptr, *al2 = nullptr, *gin13 = nullptr, *gin2 = nullptr;
};

struct Q36Layer {
  bool gdn = false;
  bf16 *ln1 = nullptr, *ln2 = nullptr;
  // GDN
  Fp8W qkvz, out;
  bf16* ab = nullptr;     // [64, 2048] = [in_proj_b; in_proj_a]
  bf16* convw = nullptr;  // [8192, 4]
  float *negA = nullptr, *dtb = nullptr;
  bf16* gnorm = nullptr;
  // attention
  Fp8W qkv, o;
  bf16 *qn = nullptr, *kn = nullptr;
  float kscale = 1.f, vscale = 1.f;
  // MoE
  bf16* router = nullptr;  // [RN][HID]: gate (256) | shared_expert_gate (1) | 0
  Q36Lin sg, su, sd;       // shared expert gate, up, down (fp8: sg holds gate|up fused, su unused)
  Q36Experts ex;
};

class Model {
 public:
  int n_layers = q36::NL, max_rows = 0, max_logits = 0, max_slots = 0, n_pages = 0, max_pages = 0;
  std::vector<Q36Layer> L;
  bf16* embed = nullptr;
  bf16* fnorm = nullptr;
  Fp8W lm_head;
  // caches: per attention layer (then the MTP layer) [pages][2][PAGE][256]
  std::vector<void*> kc, vc;
  bool kv8 = false;          // env KV8=1: fp8 KV (checkpoint k_scale / v_scale) for the target's layers
  bool kv8_at(int kvi) const { return kv8 && kvi < n_att; }  // the MTP layer's KV stays bf16 (no scales for it)
  size_t kv_esz_at(int kvi) const { return kv8_at(kvi) ? 1 : 2; }
  std::vector<void*> gstate;  // per GDN layer [slots][32][128][128] (state_dtype)
  int state_dtype = 0;
  size_t state_esz() const { return state_dtype ? 2 : 4; }
  std::vector<bf16*> cstate, pconv;
  std::vector<float*> pend;
  std::vector<int> cap_layers;  // unused (DFlash capture)
  bf16* hcap = nullptr;
  int* block_table = nullptr;
  std::vector<int> h_block_table;
  bf16* logits = nullptr;
  int* d_argmax = nullptr;
  cudaStream_t st = nullptr;
  int n_snap = 0, n_att = 0, n_gdn = 0;

  void load(const std::string& dir, int max_rows, int max_logits, int max_slots, size_t kv_bytes, int n_snap = 0);
  void copy_slot(int src, int dst);
  void copy_page(int src, int dst);
  void enable_capture(const std::vector<int>&) {}
  void reset_slot(int slot);
  int forward(const StepHost& h);

  // MTP head (env MTP=1, default): MTP row at position q - 1 takes (final-norm hidden at q - 1, token at q) and predicts
  // the token at q + 1; its KV is one more attention layer (kc.back()). Drafts chain on the head's own output hidden.
  bool has_mtp = false;
  void mtp_append(const int* rows, const int* pos, const int* slot, int n);  // committed rows of the last forward
  void mtp_flush() {}
  void mtp_draft(const int* slot, const int* pos, const int* bonus, int S, int k, int* out, int* nd = nullptr);
  // CUDA graphs of decode-sized steps (Q36_GRAPH=1, run.sh default): key = the launch shapes of the step
  using GraphKey = std::array<int, 8>;
  struct GraphEnt {
    cudaGraphExec_t ex = nullptr;
    int seen = 0;
    unsigned long long used = 0;
  };
  std::map<GraphKey, GraphEnt> graphs;
  unsigned long long graph_tick = 0;
  long graph_captures = 0, graph_replays = 0;
  void graph_run(const GraphKey& k, const std::function<void()>& issue);

 private:
  Checkpoint T;  // native shards, or HF block FP8 / bf16 / GGUF converted at load (ckpt.h)
  std::vector<std::string> shards;
  // step staging
  int *d_tok = nullptr, *d_rowseq = nullptr, *d_rowpos = nullptr, *d_rope3 = nullptr, *d_seqslot = nullptr,
      *d_seqrow0 = nullptr, *d_seqctx0 = nullptr, *d_lrows = nullptr, *d_seqspec = nullptr, *d_seqnpend = nullptr,
      *d_seqchunk = nullptr;
  static constexpr int NSTAGE = 4;
  int* h_pinned[NSTAGE] = {};
  int* h_bt_pinned[NSTAGE] = {};
  cudaEvent_t stage_ev[NSTAGE] = {};
  int stage_i = 0;
  std::vector<int> h_seqchunk;
  // activations
  bf16 *x = nullptr, *h = nullptr, *big = nullptr, *big2 = nullptr, *conv_out = nullptr, *abuf = nullptr, *chist = nullptr,
       *mix = nullptr, *qbuf = nullptr, *xl = nullptr, *hfin = nullptr;
  Fp8Act a8, a8b;
  Fp4Act a4;
  // MoE scratch
  bf16 *rlog = nullptr, *gu = nullptr, *hh = nullptr, *ye = nullptr, *shx = nullptr;
  int *m_idx = nullptr, *m_offs = nullptr, *m_perm = nullptr, *m_inv = nullptr, *m_tiles = nullptr, *m_ntiles = nullptr,
      *m_cnt = nullptr;
  float *m_wt = nullptr, *m_sg = nullptr;
  long long *m_sfo13 = nullptr, *m_sfo2 = nullptr;
  uint8_t *m_aq = nullptr, *m_sfa = nullptr;
  StepDev sd;
  Attention attn;
  GdnChunk gchunk;
  int n_sm = 48;
  void attn_layer(Q36Layer& l, bf16* xr, int M, const StepDev& s, Attention& at, int kvi);
  void gdn_layer(Q36Layer& l, int M, int ig);
  void moe_layer(Q36Layer& l, bf16* xr, int M);
  void shared_expert(Q36Layer& l, int M, bf16* out);
  // MTP
  struct {
    Q36Layer l;
    Fp8W fc;  // [2048, 4096]: input cat(norm_e(embed(token)), norm_h(hidden))
    bf16 *ne = nullptr, *nh = nullptr, *norm = nullptr;
    Fp8W lm;  // the drafts' lm_head: the first MTP_VOCAB rows of lm_head (default 98304; ids below it carry ~all text)
  } mtp;
  bf16 *mtp_prev = nullptr, *mtp_hin = nullptr, *mtp_cat = nullptr, *mtp_e = nullptr, *mtp_x = nullptr, *mtp_h = nullptr;
  int *md_tok = nullptr, *md_rowseq = nullptr, *md_rowpos = nullptr, *md_seqslot = nullptr, *md_seqrow0 = nullptr,
      *md_seqctx0 = nullptr, *md_zero = nullptr, *md_src = nullptr, *md_pslot = nullptr, *md_prow = nullptr,
      *md_am = nullptr;
  int* mh_pinned[NSTAGE] = {};
  cudaEvent_t mstage_ev[NSTAGE] = {};
  int mstage_i = 0;
  Attention mattn;
  StepDev msd;
  std::vector<int> last_tokens;
  void mtp_run(const StepHost& mh, const std::vector<int>& src, bool tok_from_am, bool want_logits);
  void load_mtp();
};
