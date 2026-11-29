// DeepSeek V4.1 Flash (deepseek-ai/DeepSeek-V4.1-Flash-1017) on GB10, from Mia's EXL3 pack: the model (started
// 2026-11-23).
//
// Tensor parallel over `world` ranks (1 or 2; env DS_WORLD, DS_RANK, DS_ADDR, DS_PORT): rank r holds query heads
// [32r, 32r+32) (whole output groups), wq_b columns / wo_a groups / wo_b rows to match, every expert's (routed and
// shared) intermediate columns [1152r, 1152r+1152) and w2 rows to match, and vocabulary half r of the head. Everything
// else is replicated and runs on both ranks from identical inputs. Two fp32 all-reduces of [rows x D] a layer (after
// wo_b, after the FFN), one all-gather of the logits. Rank 0 mirrors each step / cache op to rank 1 (follow()).
//
// State per slot (sequence): the window ring of every layer (128 rows of 512, bf16), for each KV-source layer
// (2, 8, 14, 20) its compressed rows (pool, 512 bf16, RoPE applied) and index keys (128 bf16) up to max_ctx / ratio,
// the ratio-2 sources' pending first token of an incomplete pair (compressor kv and gate, fp32), and on the host the
// last 3 Engram compressed token ids. Positions are absolute; a sequence's chunk is rows [row0, row1) at ctx0.. .
//
// DS_STREAM=1 (ds_check only): layer weights are loaded before each layer and freed after it, so a whole-model check
// runs on one box (world 1). DS_LAYERS=n runs only the first n layers (stream dumps, no logits).
#pragma once
#include <map>
#include <string>
#include <vector>

#include "common.h"
#include "ds_exl3.h"
#include "step.h"

namespace ds {
constexpr int D = 5120, NL = 40, H = 64, HD = 512, RD = 64, QL = 1280, OL = 1024, OG = 8, WIN = 128, NE = 384,
              TOPK = 6, INTER = 2304, IH = 32, ID = 128, ITOPK = 512, CBLK = 2048, CBS = 8, HC = 4, HCI = 20,
              VOC = 129280, NMIX = (2 + HC) * HC, ENG_COLS = 24, ENG_DIM = 256, ENG_K = ENG_COLS * ENG_DIM;
constexpr float EPS = 1e-20f, HC_EPS = 1e-6f, SWIGLU = 10.f, ROUTE_SCALE = 1.5f;
constexpr int NSRC = 4;  // KV-source layers (2, 8, 14, 20)
}  // namespace ds

struct DsLayer {
  int ratio = 0, src = -1, isrc = -1, kvslot = -1;  // kvslot: index of the KV source this layer reads (0..3)
  bool kv_owner = false, idx_owner = false, cand_src = false, use_cand = false, engram = false;
  bool loaded = false;
  bf16 *attn_norm = nullptr, *ffn_norm = nullptr, *q_norm = nullptr, *kv_norm = nullptr;
  float *hc_fn[2] = {}, *hc_scale[2] = {}, *hc_base[2] = {};  // [attn, ffn]: [24][4D], [3], [24]
  X3W wq_a, wq_b, wkv, wo_a, wo_b;  // wo_a: E = local groups
  float* sink = nullptr;            // [local heads]
  X3W c_wkv, c_wgate;               // compressor (kv owners)
  bf16* c_norm = nullptr;
  X3W i_wq_b, i_wk;  // indexer (idx owners; wk only for kv owners)
  bf16* i_knorm = nullptr;
  half* i_wp = nullptr;  // weights_proj [32][D]
  half* gate_w = nullptr;
  float* gate_b = nullptr;
  X3W e_w1, e_w3, e_w2;  // routed experts, E = 384, local intermediate slice
  X3W s_w1, s_w3, s_w2;  // shared expert, local slice
  X3W g_wkv;             // Engram wkv (6144 -> 25600)
  float* g_qk = nullptr;  // Engram q_weight * k_weight [4][D]
  std::vector<void*> allocs;
};

struct DsTensor {  // a tensor in one of the checkpoint's shards
  int fd = -1;
  size_t off = 0, bytes = 0;
  std::string dtype;
  std::vector<int64_t> shape;
};

class DsModel {
 public:
  // configuration
  int world = 1, rank = 0, Hl = ds::H, OGl = ds::OG, Il = ds::INTER, Vl = ds::VOC;
  int max_rows = 0, max_logits = 0, max_slots = 0, max_ctx = 0, run_layers = ds::NL;
  // the scheduler's contract (scheduler.h): state is position-addressed and copied whole by copy_slot, so each live or
  // snapshot slot owns one virtual page (PAGE below) and copy_page has nothing to do
  int n_snap = 0, n_pages = 0, max_pages = 1, max_chunk = 1 << 30;
  std::vector<int> h_block_table, slot_len;
  bool stream = false;
  int ratio[ds::NL] = {}, kv_src_l[ds::NSRC] = {2, 8, 14, 20};
  std::vector<DsLayer> L;
  bf16 *embed = nullptr, *final_norm = nullptr;
  X3W head;
  // state
  bf16* ring = nullptr;                          // [NL][slots][WIN][HD]
  bf16 *pool[ds::NSRC] = {}, *ikey[ds::NSRC] = {};  // [slots][cap][HD] / [slots][cap][ID]
  int cap[ds::NSRC] = {};
  float *pend_kv = nullptr, *pend_sc = nullptr;  // ratio-2 sources (3): [3][slots][HD]
  std::vector<std::vector<int>> eng_hist;        // per slot: compressed ids of the last 3 tokens (pos-1, -2, -3)
  // outputs
  float* logits = nullptr;  // [max_logits][VOC] (rank 0, after the gather)
  int* d_argmax = nullptr;
  std::vector<int> h_argmax;
  cudaStream_t st = nullptr;
  size_t weight_bytes = 0;
  // stream dumps (ds_check): layers whose h is copied out after the layer, into dump_h[layer] ([rows][4][D] f32)
  std::map<int, std::vector<float>> dump_h;
  std::vector<int> dump_layers;

  void load(const std::string& exl3_dir, const std::string& release_dir, const std::string& meta_file, int max_rows,
            int max_logits, int max_slots, int max_ctx, int n_snap = 0);
  int forward(const StepHost& h);  // returns the number of logit rows; logits / d_argmax filled (rank 0)
  void follow();                   // rank > 0: mirror rank 0's steps until it quits
  void quit();                     // rank 0: release rank 1
  void reset_slot(int slot);
  // DS_CONE (exact prefill suffix cone; the development notes, the Mac engine's dsv41 design): layers cone_mid.. read only the
  // midpoint's compressed rows and their own 128-row window, so after a prompt chunk the decoder half needs only the
  // last cone_rows = WIN + (NL - 1 - cone_mid) x (WIN - 1) rows of the midpoint's input. A chunk with seq_pend 0 skips
  // the decoder half (its midpoint input rows go to the slot's tail ring); the next chunk with seq_pend 1 runs the
  // decoder half on its rows plus the tail rows it needs. Rows after the midpoint can exceed the rows in by up to
  // cone_rows per stale sequence: the scheduler asks cone_after() and defers a chunk that does not fit rows_cap.
  int cone_mid = -1, cone_rows = 0, cone_ring = 0, rows_cap = 0, n_tails = 0;
  int cone_after(int slot, int ctx0, int T, int pend) const;  // rows this chunk contributes after the midpoint
  void copy_slot(int src, int dst);  // live or snapshot slots (max_slots + i): ring, pool rows, keys, pending, history
  void copy_page(int, int) {}

 private:
  // checkpoint
  std::map<std::string, DsTensor> ck;
  std::vector<std::pair<int, std::pair<size_t, size_t>>> read_ranges;  // for posix_fadvise(DONTNEED) after a layer
  uint8_t* staging = nullptr;
  size_t staging_bytes = 0;
  const DsTensor& T(const std::string& k) const;
  bool has(const std::string& k) const { return ck.count(k) > 0; }
  void read(const DsTensor& t, size_t off, size_t bytes, void* dst);  // pread (+ range bookkeeping)
  template <typename X>
  X* up_plain(const std::string& k, const char* want_dtype, std::vector<void*>& al, size_t elem_off = 0,
              size_t elems = 0);
  float* up_f32(const std::string& k, std::vector<void*>& al, size_t elem_off = 0, size_t elems = 0);
  enum Split { WHOLE, NCOL, KROW };
  X3W up_x3(const std::string& p, Split sp, int lo, int len, std::vector<void*>& al, int E = 1,
            const std::string& fmt = "");
  void load_layer(int l);
  void free_layer(int l);
  void drop_cache();
  // Engram tables (release FP8): mmapped rows + scales
  struct EngTab { const uint8_t *w = nullptr, *s = nullptr; int64_t rows = 0; };
  EngTab etab[2];
  int eng_layers[2] = {1, 14};
  std::vector<int> tmap;
  int pad_cid = 0;
  int64_t mult[2][4] = {}, prime[2][3][8] = {}, eoff[2][24] = {};
  uint8_t *h_erows = nullptr, *d_erows = nullptr;  // [2][max_rows][24][256 + 8] gathered rows (+ scales), pinned/dev
  void engram_gather(const StepHost& h);
  void engram_upload(int li);  // DS_ENGRAM_POOL: wait for layer li's host rows, then upload them
  // RoPE tables [max_ctx][32] cos | sin (fp32 phases, fp64 trig)
  float *rope_main = nullptr, *rope_comp = nullptr;
  // TP
  void* nccl = nullptr;
  int ctl = -1;
  void tp_init();
  void ctl_send(int type, const std::vector<int>& payload);
  void allreduce(float* x, size_t n);
  int forward_local(const StepHost& h);
  // DS_CONE state: tail rings (layer cone_mid's input: 4 streams bf16 + the pre-mix fp32), lent to a slot while it
  // is stale (its decoder rings lag its position because chunks skipped the decoder half)
  struct ConeSlot { int tail = -1, tail_end = -1, tail_n = 0, stale_start = -1; bool stale = false; };
  std::vector<ConeSlot> cslot;
  std::vector<int> tail_owner;
  bf16* tail_st = nullptr;
  float* tail_mix = nullptr;
  int *d_tab2 = nullptr, *h_tab2 = nullptr;
  bool skip_comp = false;  // the midpoint's compressor already ran on every row of the step
  void cone_release(int slot);
  int cone_compact(const StepHost& h, const std::vector<int>& kc, const std::vector<int>& nt, float* mixF);
  void attn_compress(int l);
  void topk_check(int l, int cld);  // DS_TOPK_CHECK
  // step tables
  int M = 0, S = 0, NLG = 0, max_send = 0;
  int *d_tab = nullptr, *h_tab = nullptr;
  int *d_tok = nullptr, *d_rpos = nullptr, *d_rseq = nullptr, *d_sslot = nullptr, *d_srow0 = nullptr,
      *d_sctx0 = nullptr, *d_lrows = nullptr, *d_send = nullptr;
  int *d_lat2 = nullptr, *d_lat1 = nullptr;  // latent rows: ratio-2 pair-completing rows, ratio-1 = all rows
  int n_lat2 = 0;
  std::vector<int> hrpos, hrseq, hsrow0, hsctx0, hsslot;
  // scratch
  bf16 *hs = nullptr, *x = nullptr, *qa = nullptr, *qr = nullptr, *q = nullptr, *kvw = nullptr, *o = nullptr,
       *oa = nullptr, *qi = nullptr, *lat = nullptr, *ekv = nullptr, *eemb = nullptr, *g = nullptr, *u = nullptr,
       *act = nullptr, *xn = nullptr;
  float *att = nullptr, *ffn = nullptr, *mix = nullptr, *pre_in = nullptr, *ckv = nullptr, *csc = nullptr,
        *iw = nullptr, *isc = nullptr, *rlog = nullptr, *wts = nullptr, *ye = nullptr, *ltmp = nullptr;
  int *topk = nullptr, *sel = nullptr, *cnt = nullptr, *offs = nullptr, *pair_row = nullptr, *pair_e = nullptr,
      *njobs = nullptr;
  uint8_t* cand = nullptr;
  X3Job* jobs = nullptr;
  X3Scratch xs;
  half *xh1 = nullptr, *xh3 = nullptr;
  float* part2 = nullptr;
  size_t part2_elems = 0;
  int max_keys = 0;  // index scores row capacity (max_ctx)
  void set_step(const StepHost& h);
  void attention(int l);
  void moe(int l);
  void lin(const void* xin, bool xf32, int ldx, int rows, const X3W& w, void* out, bool of32, int ldo,
           bool acc = false);
};

#ifdef DS
using Model = DsModel;
constexpr int PAGE = 1 << 30;  // one virtual page per slot (see n_pages)
#endif
