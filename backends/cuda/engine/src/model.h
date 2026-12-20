#pragma once
#ifdef FN
#include "fn_model.h"
#elif defined(INK)  // Inkling 2 Mini (ink_inferd)
#include "ink_model.h"
#elif defined(GL)  // Muse Glimmer 1.5 (gl_inferd; lane glimspark)
#include "gl_model.h"
#elif defined(DS)  // DeepSeek V4.1 Flash (ds_inferd; the development notes)
#include "ds_model.h"
#elif defined(Q36)  // Qwen3.6-35B-A3B (q36_inferd; the development notes)
#include "q36_model.h"
#else
#include <string>
#include <vector>

#include "common.h"
#include "gemm.h"
#include "kernels.h"
#include "attn.h"
#include "gdn_chunk.h"
#include "step.h"

struct LinW {  // either fp8 or nvfp4
  bool fp4 = false;
  Fp8W f8;
  Fp4W f4;
};

struct Layer {
  bool gdn = false;
  bf16 *ln1 = nullptr, *ln2 = nullptr;
  // GDN
  Fp8W qkvz, out;
  bf16* ab = nullptr;     // [96, 5120] = [in_proj_b; in_proj_a]
  bf16* convw = nullptr;  // [10240, 4]
  float *negA = nullptr, *dtb = nullptr;
  bf16* gnorm = nullptr;  // [128]
  // attention
  Fp8W qkv, o;
  bf16 *qn = nullptr, *kn = nullptr;
  float kscale = 1.f, vscale = 1.f;  // fp8 KV scales (checkpoint k_scale / v_scale)
  // MLP
  LinW gate, up, down;  // fp8 case: gate holds the fused gate|up weight, up unused
};

class Model {
 public:
  int n_layers = 64, max_rows = 0, max_logits = 0, max_slots = 0, n_pages = 0, max_pages = 0;
  std::vector<Layer> L;
  bf16* embed = nullptr;
  bf16* fnorm = nullptr;
  Fp8W lm_head;
  // caches
  std::vector<void*> kc, vc;           // per attention layer [pages][4][PAGE][256] (bf16 or fp8 e4m3)
  bool kv8 = false;                    // env KV8=1: fp8 KV with the checkpoint's per-layer scales
  size_t kv_esz() const { return kv8 ? 1 : 2; }
  std::vector<void*> gstate;           // per GDN layer [slots][48][128][128] (state_dtype)
  int state_dtype = 0;                 // 0 fp32, 1 bf16, 2 fp16 (env STATE=fp32|bf16|fp16)
  size_t state_esz() const { return state_dtype ? 2 : 4; }
  std::vector<bf16*> cstate;           // per GDN layer [slots][3][10240]
  std::vector<bf16*> pconv;            // per GDN layer [slots][MAXP][10240] raw conv inputs of the last verify
  std::vector<float*> pend;            // per GDN layer [slots][MAXP][48][PEND_W] k, v, decay, beta of the last verify
  // drafter capture: residual stream after these layers, concatenated per row ([max_rows][ncap*HID])
  std::vector<int> cap_layers;         // e.g. 5,19,33,47,61 (empty = off)
  bf16* hcap = nullptr;
  int* block_table = nullptr;          // device [slots][max_pages]
  std::vector<int> h_block_table;      // host mirror
  // outputs
  bf16* logits = nullptr;  // [max_logits, VOCAB]
  int* d_argmax = nullptr;
  cudaStream_t st = nullptr;

  // state slots = max_slots live sequences + n_snap snapshot slots (prefix cache)
  int n_snap = 0;
  void load(const std::string& dir, int max_rows, int max_logits, int max_slots, size_t kv_bytes, int n_snap = 0);
  void copy_slot(int src, int dst);       // GDN + conv state (async on st)
  void copy_page(int src, int dst);       // one KV page, all attention layers
  void enable_capture(const std::vector<int>& layers);
  void reset_slot(int slot);
  // run one step; returns number of logit rows (logits/argmax filled for them)
  int forward(const StepHost& h);

 private:
  // step buffers
  int *d_tok = nullptr, *d_rowseq = nullptr, *d_rowpos = nullptr, *d_rope3 = nullptr, *d_seqslot = nullptr, *d_seqrow0 = nullptr,
      *d_seqctx0 = nullptr, *d_lrows = nullptr, *d_seqspec = nullptr, *d_seqnpend = nullptr;
  static constexpr int NSTAGE = 4;  // ring of pinned staging buffers (host may run ahead of the GPU)
  int* h_pinned[NSTAGE] = {};
  cudaEvent_t stage_ev[NSTAGE] = {};
  int* h_bt_pinned[NSTAGE] = {};
  int stage_i = 0;
  bf16* chist = nullptr;
  bf16 *x = nullptr, *h = nullptr, *big = nullptr, *big2 = nullptr, *conv_out = nullptr, *ab = nullptr, *mix = nullptr,
       *qbuf = nullptr, *xl = nullptr;
  Fp8Act a8, a8b;
  Fp4Act a4, a4b;
  StepDev sd;
  Attention attn;
  GdnChunk gchunk;
  int* d_seqchunk = nullptr;
  std::vector<int> h_seqchunk;
  int n_sm = 48;
};
#endif  // FN
