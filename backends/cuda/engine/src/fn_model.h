// Qwen3.8-Flash-Next (nvidia FP4-Local): 48 layers (every 4th QSA attention, the rest Gated DeltaNet), each with a
// 512-expert top-10 MoE, 4 hyper-connection residual streams, and an n-gram PLE layer before layer 1.
// Same public interface as the 27B Model, so the scheduler / server / check tools build unchanged with -DFN.
#pragma once
#include <array>
#include <functional>
#include <map>
#include <string>
#include <vector>

#include "attn.h"
#include "common.h"
#include "fn_kernels.h"
#include "gdn_chunk.h"
#include "gemm.h"
#ifdef Q4
#include "q4_moe.h"
#endif
#include "kernels.h"
#include "sampler.h"
#include "safetensors.h"
#include "step.h"
#include "tier_io.h"
#include "tier_env.h"  // SNAP_TTL_H / SNAP_FOREIGN_DAYS (0.8.3; the rules: backends/metal/src/core/tier_ttl.h)
#include <nvtx3/nvToolsExt.h>

// NVTX range for nsys timelines (no cost without a profiler attached)
struct NvRange {
  explicit NvRange(const char* n) { nvtxRangePushA(n); }
  ~NvRange() { nvtxRangePop(); }
};

struct HcW {
  bf16* dn = nullptr;    // [HC_DN][HCW]: input_mix_weight_down (320) | block_inject_weight (4) | 0 (4)
  bf16* up = nullptr;    // [HCW][HC_LR]
  float* norm = nullptr; // [HCW]
  // HC8 (2026-11-28): fp8 e4m3 copies with one fp32 scale per row; the bf16 dn / up are freed when set
  uint8_t *dn8 = nullptr, *up8 = nullptr;
  float *dn8s = nullptr, *up8s = nullptr;
  bool deq = false;  // HC8_KEEP: dn / up hold the fp8 values dequantised (> 128-row steps read them)
};

struct FnLayer {
  bool gdn = false, ple = false;
  HcW ahc, mhc;
  // GDN
  Mx8W qkvz, ab, out;  // qkvz N = 16384 (qkv | z); ab N = 96 (b | a); out [2560 x 6144]
  bf16* convw = nullptr;
  float *negA = nullptr, *dtb = nullptr;
  bf16* gnorm = nullptr;
  // attention
  Mx8W qkv, o;  // qkv N = ATT_RW (q|gate 12288, k 512, v 512, indexer q 512 + k 128)
  bf16 *qn = nullptr, *kn = nullptr, *iqn = nullptr, *ikn = nullptr;
  // MoE
  bf16* router = nullptr;  // [ROUTER_N][HID]: gate (512) | shared_expert_gate (1) | 0
  Mx8W sh_gu, sh_dn;
  uint8_t *w13 = nullptr, *sf13 = nullptr, *w2 = nullptr, *sf2 = nullptr;
  float *gin13 = nullptr, *gin2 = nullptr, *alpha13 = nullptr, *alpha2 = nullptr;  // [NEXP]
#ifdef Q4
  // Qwen4-35B-A3B-FP8: dense linears are bf16 in the checkpoint; routed experts FP8 with 128x128 block scales
  bf16 *b_qkvz = nullptr, *b_out = nullptr, *b_qkv = nullptr, *b_o = nullptr, *b_shg = nullptr, *b_shd = nullptr;
  float *s13 = nullptr, *s2 = nullptr;  // [E][8][16] gate|up, [E][16][4] down
  Fp8W f_qkvz, f_out, f_qkv, f_o, f_shg, f_shd;  // Q4_DENSE8: per-row FP8 copies for the <= GEMV_MAX-row GEMV (W8A16)
#endif
  // PLE
  bf16* ple_kv = nullptr;  // [HCW + HID][HID]: key_proj | value_proj
  float *ple_nk = nullptr, *ple_nq = nullptr, *ple_nc = nullptr;
  bf16* ple_conv = nullptr;  // [HCW][4]
};

class Model {
 public:
#ifdef Q4
  int n_layers = 40, max_rows = 0, max_logits = 0, max_slots = 0, n_pages = 0, max_pages = 0;
#else
  int n_layers = 48, max_rows = 0, max_logits = 0, max_slots = 0, n_pages = 0, max_pages = 0;
#endif
  std::vector<FnLayer> L;
  bf16* embed = nullptr;
  bf16* lm_head = nullptr;
  bool lm8_all = false;  // env LM8=1: target logits from lm8 too (bf16 lm_head freed)
  Mx8W lm8;  // MXFP8 copy of lm_head for MTP drafts (env MTP_LM8, default 1)
  // MTP_VMAP=<file> (2026-11-28): the drafts' lm_head is a gathered subset of lm8 rows (ids in the file, most frequent
  // first), argmax / sampled draft indices are mapped back to token ids through d_vmap. Draft-only (verify unchanged).
  Mx8W lm8v;
  int* d_vmap = nullptr;
  int vmap_n = 0;
  // SPEC_PROBS=1 (fn_check spec): the fixed-depth draft path also returns each draft's MTP probability, [k][S]
  std::vector<float> h_dp;
  HcW mixer;
  // caches
  std::vector<void*> kc, vc;  // per attention layer [pages][ATT_KVH][PAGE][256]
  bool kv8 = false;
  size_t kv_esz() const { return kv8 ? 1 : 2; }
  // MTP_KV16 (default 1): the MTP layer's own KV stays bf16 under KV8=1 (fp8 KV there cost draft acceptance at 16k)
  bool mtp_kv16 = false;
  bool kv8_at(int kvi) const { return kv8 && !(mtp_kv16 && kvi == (int)kc.size() - 1); }
  size_t kv_esz_at(int kvi) const { return kv8_at(kvi) ? 1 : 2; }
  std::vector<void*> gstate;  // per GDN layer [slots][48][128][128]
  int state_dtype = 0;
  size_t state_esz() const { return state_dtype ? 2 : 4; }
  std::vector<bf16*> cstate, pconv;
  std::vector<float*> pend;
  std::vector<bf16*> idxk, cbk;  // per attention layer: raw indexer keys [pages][PAGE][128], block keys [pages][16][128]
  int max_ctx = 131072, maxb = 0, selw = 0;
  bf16 *ple_cs = nullptr, *ple_pc = nullptr;  // PLE conv state [slots][9][HCW], pending inputs [slots][MAXP][HCW]
  std::vector<int> cap_layers;                // (DFlash capture: unused for this model)
  bf16* hcap = nullptr;
  int* block_table = nullptr;
  std::vector<int> h_block_table;
  bf16* logits = nullptr;
  int* d_argmax = nullptr;
  cudaStream_t st = nullptr;
  int n_snap = 0;

  // expert parallelism across boxes (env EP=2, EP_RANK, EP_ADDR, EP_PORT): rank r holds experts [e0, e1); rank 0 runs
  // the scheduler and mirrors every step / cache op to rank 1, which runs follow(); MoE outputs are summed with NCCL.
  int ep = 1, ep_rank = 0, e0 = 0, e1 = NEXP;
  void follow();
  void load(const std::string& dir, int max_rows, int max_logits, int max_slots, size_t kv_bytes, int n_snap = 0);
  // MTP head (env MTP=1, rank 0): one QSA + MoE layer fed by the target's final hyper hidden and the next token.
  // MTP row for target position q (>= 1) sits at MTP position q-1 with (hidden_{q-1}, token_q).
  bool has_mtp = false;
  void mtp_append(const int* rows, const int* pos, const int* slot, int n);  // rows of the last forward (committed)
  void mtp_flush();  // run deferred appends now
  // Up to k drafts per seq into out[s * k + j]; nd[s] = drafts proposed (null: always k). With DRAFT_ADAPT=1 a chain stops
  // on the draft probabilities (DRAFT_PROD running product up to DRAFT_WIDE_N sequences, DRAFT_FLOOR per draft above).
  // stop_d1 (optional, per sequence): end that sequence's chain after d1 if d1 == stop_d1[s] (-1 never, -2 always; the
  // scheduler verifies a context-copy chain instead, see copydraft.h). Adaptive path only.
  void mtp_draft(const int* slot, const int* pos, const int* bonus, int S, int k, int* out, int* nd = nullptr,
                 const int* stop_d1 = nullptr);
  // Fault in the PLE table rows of a planned verify chain [bonus, d...] (copy drafts; on the helper thread, PLE_AHEAD).
  void ple_prefetch(int slot, int bonus, const int* d, int n);
  void copy_slot(int src, int dst);
  void copy_page(int src, int dst);
  void enable_capture(const std::vector<int>&) {}
  void reset_slot(int slot);
  // Opt-in MongrelKV hydration hook: updates PLE n-gram token history & optional MTP hidden pointer for a slot.
  void set_mongrel_kv_ple_tokens(int slot, int t0, int t1) {
    if (slot >= 0 && (size_t)(slot * 2 + 1) < h_ple_tok.size()) {
      h_ple_tok[slot * 2] = t0;
      h_ple_tok[slot * 2 + 1] = t1;
      h_recent[slot * 2] = t0;
      h_recent[slot * 2 + 1] = t1;
    }
  }
  void* mtp_prev_ptr() const { return mtp_prev; }
  int eos_id() const { return eos; }
  // Snapshot tier (fn-tier, 17 Dec 2026; DeepSeek's DsModel tier ported): a snapshot's state (its pages' K/V + index /
  // block keys of every attention layer incl. the MTP layer, and the slot state copy_slot moves: GDN state, conv state,
  // PLE history, MTP hidden, the n-gram tokens) saved off the GPU, keyed by the scheduler's prefix hash, and restored
  // into a live slot's fresh pages on a hit. Host: HOST_SNAP_GB (LRU). Disk: SNAP_DIR (write-through unless TIER_WT=0,
  // DISK_SNAP_GB LRU, default 200; files survive a restart). TIER_MIN (4096): shorter snapshots are not kept. Off unless
  // SNAP_DIR or HOST_SNAP_GB is set. Entries carry a signature of the checkpoint (config + index + shard sizes), the
  // numerics knobs and the binary: a different model, preset or build never restores them (they are left on disk).
  // Not under EP=2 (refused at start with a log line). Disk I/O streams through tier_io (bounded host memory).
  // 0.8.3 (tier_ttl.h): entries not used for SNAP_TTL_H hours are removed (pinned ones, >= SNAP_PIN_MIN tokens, after
  // SNAP_PIN_TTL_H, default never), at start and every SNAP_SWEEP_S while running; other builds' files idle for
  // SNAP_FOREIGN_DAYS are removed at start. A hit touches the file, so its mtime is the entry's last use.
  struct TierEnt {
    std::vector<int> toks;
    int L = 0, npages = 0;
    long used = 0;
    double last = 0;  // wall-clock last use (tier_ttl::now(); the file's mtime across restarts)
    std::vector<uint8_t> host;
    bool disk = false;
    size_t bytes = 0;
  };
  std::map<uint64_t, TierEnt> tier;
  size_t tier_host_cap = 0, tier_disk_cap = 0, tier_host_used = 0, tier_disk_used = 0, tier_page_bytes = 0, tier_slot_bytes = 0;
  int tier_min = 4096, tier_wt = 1;
  long tier_clock = 0, tier_puts = 0, tier_gets = 0, tier_disk_gets = 0, tier_misses = 0;
  uint64_t tier_sig = 0;
  std::string tier_dir;
  bool tier_on() const { return tier_host_cap > 0 || !tier_dir.empty(); }
  void tier_init(const std::string& model_dir);
  void tier_put(uint64_t id, int sslot, const std::vector<int>& pages, const std::vector<int>& toks);
  bool tier_get(uint64_t id, int slot, const std::vector<int>& pages);
  void tier_trim();
  tier_ttl::Policy tier_pol;
  tier_ttl::Sweeper tier_sw;
  long tier_expired = 0;
  size_t tier_expired_bytes = 0;
  void tier_drop(uint64_t id);                     // the whole entry: host copy and file, with the accounting
  void tier_used(uint64_t id, TierEnt& e);         // a hit: last use now (and the file's mtime)
  size_t tier_expire(double t, const char* when);  // SNAP_TTL_H / SNAP_PIN_TTL_H; returns the number removed
  void tier_tick();                                // the running engine's timer (server loop, between steps)
  std::string tier_path(uint64_t id) const;
  void tier_state(int slot, const std::vector<int>& pages, uint8_t* buf, bool save);
  size_t tier_walk(int slot, const std::vector<int>& pages, const std::function<void(void*, size_t)>& mv,
                   const std::function<void(int*)>& hostmv);
  TierIO tier_io;  // the disk tier's one pinned staging buffer (TIER_BUF_MB)
  int forward(const StepHost& h);

 private:
  SafeTensors T;  // all shards stay mapped: the PLE table is gathered from the page cache on the host
  // PLE host-side state
  const uint8_t* ple_w[PLE_NSHARD] = {};
  const uint8_t* ple_s[PLE_NSHARD] = {};
  float ple_g = 1.f;
  long long ple_mult[3] = {}, ple_vs[PLE_H] = {}, ple_off[PLE_H] = {};
  int eos = 248044;
  std::vector<int> h_ple_tok, h_ple_ptok;  // [slots][2], [slots][MAXP]
  void ple_ids(const StepHost& hs, uint8_t* raw);
  std::vector<long long> ple_jobs;  // table row ids of the step, (row, head) order
  std::vector<int> h_recent;        // [slots][2] last two committed tokens (read-ahead of the draft rows' n-grams)
  void ple_row_ids(long long t0, long long t1, long long t2, std::vector<long long>& out) const;
  void ple_ahead(const std::vector<long long>& ids);  // fault these table rows in on the helper thread
  // step staging
  int *d_tok = nullptr, *d_rowseq = nullptr, *d_rowpos = nullptr, *d_rope3 = nullptr, *d_rope3s = nullptr, *d_seqslot = nullptr, *d_seqrow0 = nullptr,
      *d_seqctx0 = nullptr, *d_lrows = nullptr, *d_seqspec = nullptr, *d_seqnpend = nullptr, *d_seqchunk = nullptr;
  static constexpr int NSTAGE = 4;
  int* h_pinned[NSTAGE] = {};
  int* h_bt_pinned[NSTAGE] = {};
  uint8_t* h_ple_raw[NSTAGE] = {};
  cudaEvent_t stage_ev[NSTAGE] = {};
  int stage_i = 0;
  std::vector<int> h_seqchunk;
  // activations
  bf16 *hs = nullptr, *nrm = nullptr, *upb = nullptr, *dn = nullptr, *u = nullptr, *mixed = nullptr, *bo = nullptr,
       *big = nullptr, *conv_out = nullptr, *abuf = nullptr, *chist = nullptr, *mix = nullptr, *qbuf = nullptr,
       *xl = nullptr, *pemb = nullptr, *pgv = nullptr, *pgvn = nullptr, *phist = nullptr, *shs = nullptr;
  float* inj = nullptr;
  bf16* iqb = nullptr;
  float* qsa_scores = nullptr;
  uint32_t* qsa_sel = nullptr;
  int* qsa_nbr = nullptr;
  uint8_t* d_ple_raw = nullptr;
  Mx8Act a8, a8b;
  // MoE scratch
  int *m_ids = nullptr, *m_cnt = nullptr, *m_offs = nullptr, *m_cur = nullptr, *m_perm = nullptr, *m_rowexp = nullptr;
  float *m_w = nullptr, *m_sg = nullptr;
  long long *m_sfo13 = nullptr, *m_sfo2 = nullptr;
  uint8_t *m_aq13 = nullptr, *m_sfa13 = nullptr, *m_aq2 = nullptr, *m_sfa2 = nullptr;
  bf16 *m_g1 = nullptr, *m_y = nullptr, *m_s = nullptr;
  StepDev sd;
  Attention attn;
  GdnChunk gchunk;
  int n_sm = 48;
  void moe(FnLayer& l, int M, int ex0, int ex1, bool reduce);
#ifdef Q4
  int *q_offs = nullptr, *q_perm = nullptr, *q_inv = nullptr, *q_tiles = nullptr, *q_ntiles = nullptr;
  bf16* q_h = nullptr;
#endif
  void attn_block(FnLayer& l, int M, const StepDev& s, Attention& at, int kvi, bool sparse);
  void hc_pre(const HcW& w, int M, bool inject, bf16* hsb, bool normed = false);  // normed: nrm already holds hc_norm(hsb)
  void hc_gemm(const bf16* x, const HcW& w, bool dn, bf16* y, int M);  // dn: x[M][HCW] -> [M][HC_DN]; else [M][HC_LR] -> [M][HCW]
  bf16* hc_deq = nullptr;  // HC8: bf16 scratch for steps of > 128 rows (dequantized weight, then the bf16 GEMM)
  // MTP
  struct {
    bf16 *nemb = nullptr, *nhid = nullptr, *fce = nullptr, *fch = nullptr;
    FnLayer l;
    HcW mixer;
    // MTP_BF16=1: the checkpoint's own precision for the MTP layer (bf16 attention / shared expert, W4A16 experts)
    bool bf = false;
    bf16 *qkv = nullptr, *o = nullptr, *sh_gu = nullptr, *sh_dn = nullptr;
    uint8_t *sf13 = nullptr, *sf2 = nullptr;  // plain row-major e4m3 block scales [E][N][K/16]
    float *ws13 = nullptr, *ws2 = nullptr;    // weight_scale_2 per expert
    int* iota = nullptr;                      // identity perm for k_moe_combine
    int* nact = nullptr;                      // grouped route: active-expert count
    bool group = false;                       // MW4_GROUP (0): expert-grouped W4A16 kernel
  } mtp;
  void mtp_attn_bf(int M, bool sparse);
  void mtp_moe_bf(int M);
  bf16 *mtp_prev = nullptr, *mtp_hs = nullptr, *mtp_hid = nullptr;
  int *md_tok = nullptr, *md_rowseq = nullptr, *md_rowpos = nullptr, *md_seqslot = nullptr, *md_seqrow0 = nullptr,
      *md_seqctx0 = nullptr, *md_zero = nullptr, *md_src = nullptr, *md_pslot = nullptr, *md_prow = nullptr,
      *md_lrows = nullptr, *md_am = nullptr;
  int* mh_pinned[NSTAGE] = {};
  cudaEvent_t mstage_ev[NSTAGE] = {};
  int mstage_i = 0;
  Attention mattn;
  StepDev msd;
  std::vector<int> h_rope3, h_rope3s;  // text-step M-RoPE positions (pos, pos, pos)
  std::vector<int> last_tokens;
  int mtp_run(const StepHost& mh, const std::vector<int>& src, bool tok_from_am, bool logits);
  bool mtp_fold = true;                       // env MTP_FOLD
  Mx8W lm8d;                                  // draft view of lm8: the first MTP_VOCAB rows (env, default all)
  float* md_p = nullptr;                      // winner probability per draft row
  void mtp_compact(const std::vector<int>& rows);  // keep these rows of mtp_hs, in order, as the next pass's chain
  std::vector<int> pa_rows, pa_pos, pa_slot;  // deferred appends (rows of the last forward)
  void mtp_append_now(const int* rows, const int* pos, const int* slot, int n);
  void* nccl = nullptr;
  int ctl = -1;  // control socket (rank 0 -> rank 1)
  void ep_init();
  void ctl_send(int type, const std::vector<int>& payload);
  int forward_local(const StepHost& h);
  void fwd_layers(int a, int b, bool head, int M, int nl, bool sparse);
 public:
  // Sampled drafts (SPEC_Q, 2026-11-26): set by the drafter around mtp_draft (per sequence; null: all greedy). Rows of
  // sampled sequences draw their draft from the MTP logits (Sampler::draft_sample) and record q in md_qid / md_qp,
  // row s * (drafts per cycle) + j.
  const DraftSamp* mtp_samp = nullptr;
  DraftSamp* md_samp = nullptr;
  int *md_qdst = nullptr, *md_qid = nullptr;
  float* md_qp = nullptr;
  std::vector<DraftSamp> h_qs;
  std::vector<int> h_qdst;
  void mtp_qs(int it, const int* seqs, int n, int kstride);
  // CUDA graphs of small steps (FN_GRAPH=1): key = launch shapes of one kernel segment
  using GraphKey = std::array<int, 10>;
  struct GraphEnt {
    cudaGraphExec_t ex = nullptr;
    int seen = 0;
    unsigned long long used = 0;
  };
  std::map<GraphKey, GraphEnt> graphs;
  unsigned long long graph_tick = 0;
  int graph_gen = -1;
  long graph_captures = 0, graph_replays = 0;
  void graph_run(const GraphKey& k, const std::function<void()>& issue);
  void graph_clear();
};
