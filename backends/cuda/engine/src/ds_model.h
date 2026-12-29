// DeepSeek V4.1 Flash (deepseek-ai/DeepSeek-V4.1-Flash-1017) on GB10, from Mia's EXL3 pack: the model (started
// 2026-11-23).
//
// Tensor parallel over `world` ranks (1 or 2; env DS_WORLD, DS_RANK, DS_ADDR, DS_PORT): rank r holds query heads
// [32r, 32r+32) (whole output groups), wq_b columns / wo_a groups / wo_b rows to match, every expert's (routed and
// shared) intermediate columns [1152r, 1152r+1152) and w2 rows to match, and vocabulary half r of the head. Everything
// else is replicated and runs on both ranks from identical inputs. Two fp32 all-reduces of [rows x D] a layer (after
// wo_b, after the FFN), one all-gather of the logits. Rank 0 mirrors each step / cache op to rank 1 (follow()).
//
// State per slot (sequence): the window ring of every layer (128 rows of 512, bf16), the ratio-2 sources' pending first
// token of an incomplete pair (compressor kv and gate, fp32), and on the host the last 3 Engram compressed token ids.
// For each KV-source layer (2, 8, 14, 20) the compressed rows (pool, 512 bf16, RoPE applied) and index keys (128 bf16)
// live in a shared page pool (30 Nov; was contiguous per slot, sized MAX_CTX): a page holds positions [i PG, (i+1) PG)
// of every source, and the scheduler's block table maps a live slot's positions to pages; snapshots share full pages
// by reference and copy the partial last one (copy_page), as the 27B / Flash-Next / Inkling paths. Pool size: KV_GB
// (server) or, unset, the old capacity (every live + snapshot slot at MAX_CTX). Positions are absolute; a sequence's
// chunk is rows [row0, row1) at ctx0.. .
//
// DS_STREAM=1 (ds_check only): layer weights are loaded before each layer and freed after it, so a whole-model check
// runs on one box (world 1). DS_LAYERS=n runs only the first n layers (stream dumps, no logits).
#pragma once
#include <functional>
#include <initializer_list>
#include <map>
#include <utility>
#include <string>
#include <tuple>
#include <vector>

#include "common.h"
#include "ds_exl3.h"
#include "ds_kernels.h"
#include "step.h"
#include "tier_env.h"  // SNAP_TTL_H / SNAP_FOREIGN_DAYS (0.8.3; the rules: backends/metal/src/core/tier_ttl.h)

namespace ds {
constexpr int D = 5120, NL = 40, H = 64, HD = 512, RD = 64, QL = 1280, OL = 1024, OG = 8, WIN = 128, NE = 384,
              TOPK = 6, INTER = 2304, IH = 32, ID = 128, ITOPK = 512, CBLK = 2048, CBS = 8, HC = 4, HCI = 20,
              VOC = 129280, NMIX = (2 + HC) * HC, ENG_COLS = 24, ENG_DIM = 256, ENG_K = ENG_COLS * ENG_DIM;
constexpr float EPS = 1e-20f, HC_EPS = 1e-6f, SWIGLU = 10.f, ROUTE_SCALE = 1.5f;
constexpr int NSRC = 4;  // KV-source layers (2, 8, 14, 20)
constexpr int PG = 256;  // positions per page of compressed rows + index keys (ratio 2: 128 rows, ratio 1: 256 rows)
// MTP verify blocks (ds_mtp.cu, 30 Nov): window rings hold RING rows (position p at p % RING), so the rejected rows of a
// block of up to VB rows never overwrite a row that a later query still reads (window WIN)
constexpr int RING = WIN + 8, VB = RING - WIN + 1;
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
  float* gate_bvl = nullptr;  // ffn.gate.bias_vl: the selection bias of image-span rows (null: the checkpoint has none)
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
  // the scheduler's contract (scheduler.h): paged compressed rows / index keys (n_pages, max_pages, h_block_table,
  // copy_page); the per-slot state (rings, pending pair rows, Engram history) is copied whole by copy_slot
  int n_snap = 0, n_pages = 0, max_pages = 1, max_chunk = 1 << 30;
  std::vector<int> h_block_table, slot_len;
  struct DsMtp* mtp = nullptr;  // [MTP] the DSpark drafter (ds_mtp.h): DS_MTP=1 on every rank
  bool stream = false;
  int ratio[ds::NL] = {}, kv_src_l[ds::NSRC] = {2, 8, 14, 20};
  std::vector<DsLayer> L;
  bf16 *embed = nullptr, *final_norm = nullptr;
  X3W head;
  // state
  bf16* ring = nullptr;                          // [NL][slots][RING][HD]
  bf16 *pool[ds::NSRC] = {}, *ikey[ds::NSRC] = {};  // [n_pages][rpp][HD] / [n_pages][rpp][ID]
  int rpp[ds::NSRC] = {};                           // rows per page: PG / ratio
  size_t page_bytes = 0;                            // one page of every source (pool + keys)
  // DS_KV8 (opt-in, fast preset only; ds-conc 15 Dec): pool rows as FP8 E4M3 + an fp32 scale a row (DS_KV8_ROW bytes,
  // ds_kernels.h) instead of 512 bf16; index keys stay bf16. 0.62x the page bytes. Bit-changing: the KL gate decides.
  bool kv8 = false;
  size_t prow_b() const { return kv8 ? (size_t)DS_KV8_ROW : (size_t)ds::HD * 2; }  // bytes of one pool row
  uint8_t* poolb(int i) const { return reinterpret_cast<uint8_t*>(pool[i]); }
  const bf16* pool_arg(int i) const {  // the kernels' pool argument: bit 0 set marks an FP8 pool
    return kv8 ? reinterpret_cast<const bf16*>(reinterpret_cast<uintptr_t>(pool[i]) | 1) : pool[i];
  }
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

  // n_pages: > 0 that many pages; 0 (ds_check) one identity-mapped run of max_pages per live slot; -1 (server) KV_GB GiB
  // of pages, or the old capacity ((live + snapshot slots) x max_pages) when KV_GB is unset. Rank 1 takes rank 0's.
  void load(const std::string& exl3_dir, const std::string& release_dir, const std::string& meta_file, int max_rows,
            int max_logits, int max_slots, int max_ctx, int n_snap = 0, int n_pages = 0);
  int forward(const StepHost& h);  // returns the number of logit rows; logits / d_argmax filled (rank 0)
  void follow();                   // rank > 0: mirror rank 0's steps until it quits
  void quit();                     // rank 0: release rank 1
  void set_knobs(const std::string& kv);  // rank 0 (both ranks apply): "A=1 B=2" into the environment, ds_knob_epoch++
  void reset_slot(int slot);
  // DS_CONE (exact prefill suffix cone; the development notes, the Mac engine's dsv41 design): layers cone_mid.. read only the
  // midpoint's compressed rows and their own 128-row window, so after a prompt chunk the decoder half needs only the
  // last cone_rows = WIN + (NL - 1 - cone_mid) x (WIN - 1) rows of the midpoint's input. A chunk with seq_pend 0 skips
  // the decoder half (its midpoint input rows go to the slot's tail ring); the next chunk with seq_pend 1 runs the
  // decoder half on its rows plus the tail rows it needs. Rows after the midpoint can exceed the rows in by up to
  // cone_rows per stale sequence: the scheduler asks cone_after() and defers a chunk that does not fit rows_cap.
  int cone_mid = -1, cone_rows = 0, cone_ring = 0, rows_cap = 0, n_tails = 0;
  int cone_after(int slot, int ctx0, int T, int pend) const;  // rows this chunk contributes after the midpoint
  void copy_slot(int src, int dst);  // live or snapshot slots (max_slots + i): ring, pending pair rows, history
  void copy_page(int src, int dst);  // one page of every source's compressed rows and index keys
  // Snapshot tier (30 Nov, gate C): a snapshot's state (its pages' compressed rows + index keys, and the slot state:
  // rings, pending pair rows, Engram history, length) saved off the GPU, keyed by the scheduler's prefix hash, and
  // restored into a live slot's fresh pages on a hit. Host: HOST_SNAP_GB of host memory (LRU). Disk: DS_SNAP_DIR
  // (write-through, DISK_SNAP_GB LRU; files survive a restart, one per rank). Both ranks keep their own copy; rank 0
  // keeps the token index the scheduler matches against. TIER_MIN (4096): shorter snapshots are not kept.
  // 0.8.3 (tier_ttl.h): entries not used for SNAP_TTL_H hours are removed (pinned ones, >= SNAP_PIN_MIN tokens, after
  // SNAP_PIN_TTL_H, default never): at start on each rank (the agreement below then keeps only what both still hold)
  // and every SNAP_SWEEP_S by rank 0, mirrored like every other drop. This rank's files that fail the layout check, and
  // leftover .tmp files, idle for SNAP_FOREIGN_DAYS are removed at start.
  struct TierEnt {
    std::vector<int> toks;  // rank 0 only
    int L = 0, npages = 0;
    long used = 0;           // logical clock (same order on both ranks)
    double last = 0;         // wall-clock last use (tier_ttl::now(); the file's mtime across restarts)
    std::vector<uint8_t> host;  // empty: not in host memory
    bool disk = false;
    size_t bytes = 0;
  };
  std::map<uint64_t, TierEnt> tier;
  size_t tier_host_cap = 0, tier_disk_cap = 0, tier_host_used = 0, tier_disk_used = 0;
  int tier_min = 4096;
  // DS_TIER_WT (ds-conc, 15 Dec; default 1 = as before): 0 writes a snapshot to the disk tier only when it is evicted, not
  // when it is taken (write-through), so many agents' turns do not each pay a synchronous write. Host-only.
  int tier_wt = env_int("DS_TIER_WT", 1);
  long tier_clock = 0, tier_puts = 0, tier_gets = 0, tier_disk_gets = 0, tier_misses = 0;
  std::string tier_dir;
  bool tier_on() const { return tier_host_cap > 0 || !tier_dir.empty(); }
  // save snapshot slot sslot + its pages (covering [0, L)) under id (no-op if present: touched)
  void tier_put(uint64_t id, int sslot, const std::vector<int>& pages, const std::vector<int>& toks);
  // restore entry id into live slot `slot`, writing its pages into `pages` (cdiv(L, PG) fresh pages); false if absent
  bool tier_get(uint64_t id, int slot, const std::vector<int>& pages);

 private:
  friend struct DsMtp;  // [MTP] the drafter loads through the checkpoint readers and runs on the model's scratch
  // [MTP] verify blocks (ds_mtp.cu): a block [bonus, d1 .. dk] at P (seq_spec) commits nothing; the slot's next step
  // (ctx0 = P + accepted + 1) folds it: the Engram history and the ratio-2 pending pair rows are rebuilt from what the
  // block kept (its tokens, the history before it, its rows' compressor kv / gate). Pool rows and index keys past the
  // committed length are rewritten before any committed row reads them. copy_slot of a slot with an unfolded block
  // copies its state at P (the scheduler's end snapshot is taken there).
  struct SpecBlk { bool on = false; int P = 0, n = 0; std::vector<int> toks, hist0; };
  std::vector<SpecBlk> vblk;
  float *vtape = nullptr, *vpend0 = nullptr;  // [3][max_slots][VB][2][HD], [3][max_slots][2][HD]
  int *d_vtab = nullptr, *h_vtab = nullptr, n_vt = 0;  // this step's blocks: (row0, n, slot) for spec_tape
  void spec_alloc();
  void spec_step(const StepHost& h);  // set_step: fold the slots' earlier blocks, record this step's
  void spec_tape(int ks);             // attn_compress (ratio 2): keep the block rows' compressor kv / gate
  void spec_copy(int src, int dst);   // copy_slot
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
  double eng_t_submit = 0;     // DS_ENG_TIMING
  bool eng_ship() const;      // DS_ENG_SHIP
  // RoPE tables [max_ctx][32] cos | sin (fp32 phases, fp64 trig)
  float *rope_main = nullptr, *rope_comp = nullptr;
  // TP
  void* nccl = nullptr;
  float* tier_flag_d = nullptr;  // TP: one float for the tier-get agreement (item 30)
  int ctl = -1;
  void tp_init();
  void tier_init();
  void tier_trim();
  tier_ttl::Policy tier_pol;
  tier_ttl::Sweeper tier_sw;
  long tier_expired = 0;
  size_t tier_expired_bytes = 0;
  void tier_drop(uint64_t id, bool host_only, bool mirror);  // accounting, then unlink; mirror: rank 0 tells rank 1
  void tier_used(uint64_t id, TierEnt& e);                   // a hit: last use now (and the file's mtime)
  size_t tier_expire(double t, const char* when, bool mirror);
 public:
  void tier_tick();  // rank 0's timer (server loop, between steps)
 private:
  std::string tier_path(uint64_t id) const;
  void tier_state(int slot, const std::vector<int>& pages, uint8_t* buf, bool save);
  // The same walk over a slot's state + pages, one segment at a time: dev(ptr, n) for device memory, hostseg(ptr, n)
  // for the host-side metadata block. tier_state (a whole host blob) and the streamed disk path both use it.
  void tier_walk(int slot, const std::vector<int>& pages, bool save, const std::function<void(void*, size_t)>& dev,
                 const std::function<void(void*, size_t)>& hostseg);
  // TIER_STREAM (default 1, dswarm 17 Dec): disk writes and reads go through one fixed staging buffer of TIER_CHUNK_MB
  // (default 32) with sync_file_range + POSIX_FADV_DONTNEED per chunk, instead of a host vector of the whole snapshot
  // (585 MiB at 190k tokens) plus that much dirty page cache. On a production Spark the whole-blob transient at the end of a 190k
  // pack warm took MemAvailable under the memory guard's 4 GiB floor (17 Dec 02:09Z). Same file format, same bytes.
  int tier_stream = env_int("TIER_STREAM", 1);
  size_t tier_chunk = (size_t)std::max(1, env_int("TIER_CHUNK_MB", 32)) << 20;
  std::vector<uint8_t> tier_stage;  // allocated on first use, tier_chunk bytes, kept
  bool tier_write_stream(const std::string& tmp, const void* hdr, size_t hdr_n, const std::vector<int>& toks, int slot,
                         const std::vector<int>& pages);
  bool tier_read_stream(const std::string& path, int slot, const std::vector<int>& pages);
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
  // DS_CONE_SHRINK: one table region per decoder layer (host pinned + device), so no layer waits for the stream
  int *d_tab3 = nullptr, *h_tab3 = nullptr;
  size_t tab3_ints = 0;
  bool skip_comp = false;  // the midpoint's compressor already ran on every row of the step
 public:
  // DS_GRAPH (30 Nov): decode-only steps replayed from CUDA graphs (both ranks; the NCCL collectives are captured too).
  // Key: rows, sequences, logit rows, odd-position rows (the ratio-2 compressor's row count) and the step's longest
  // sequence rounded up to DS_GRAPH_BUCKET (the index-score grid; kernels stop at each row's own key count).
  struct GraphKey {
    int M, S, NLG, nlat2, send;
    bool operator<(const GraphKey& o) const {
      return std::tie(M, S, NLG, nlat2, send) < std::tie(o.M, o.S, o.NLG, o.nlat2, o.send);
    }
  };
  struct GraphEnt { cudaGraphExec_t ex = nullptr; int seen = 0; long used = 0; };
  std::map<GraphKey, GraphEnt> graphs;
  long graph_tick = 0, graph_captures = 0, graph_replays = 0;
  int graph_send = 0;      // > 0 while issuing a graph step: the bucketed longest sequence (attention's key count)
  bool eng_ready = false;
  float* hc_tmp = nullptr;  // DS_HC_SPLIT scratch [rows][24]
  cudaStream_t st_hc = nullptr;  // DS_HC_SIDE
  cudaEvent_t ev_hc_ready = nullptr, ev_hc_done = nullptr;  // both Engram layers' rows already uploaded (graph steps)
  void graph_run(const GraphKey& k, const std::function<int()>& issue);

 private:
  void cone_release(int slot);
  int cone_compact(const StepHost& h, const std::vector<int>& kc, const std::vector<int>& nt, float* mixF);
  // DS_CONE_SHRINK (dsopt, 19 Dec; the Mac engine's rule): before decoder layer l of a cone step, keep each sequence's
  // last WIN + (NL - 1 - l) x (WIN - 1) rows (the rows whose inputs are exact at l). hlrows: the logit rows after the cone.
  int cone_shrink(int l, float* mixF);
  std::vector<int> hlrows;
  void attn_compress(int l);
  void topk_check(int l, int r0, int nr, int ld);  // DS_TOPK_CHECK, one tile of rows
  // step tables
  int M = 0, S = 0, NLG = 0, max_send = 0;
  int *d_tab = nullptr, *h_tab = nullptr;
  int *d_tok = nullptr, *d_rpos = nullptr, *d_rseq = nullptr, *d_sslot = nullptr, *d_srow0 = nullptr,
      *d_sctx0 = nullptr, *d_lrows = nullptr, *d_send = nullptr, *d_pt = nullptr, *d_spt = nullptr;
  size_t tab_ints = 0;
  DsRows rows() const { return DsRows{d_rpos, d_rseq, d_sslot, d_srow0, d_sctx0, d_send, d_pt, d_spt}; }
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
  uint32_t* cand = nullptr;  // [rows][cand_ld] bits: layer 20's candidate blocks
  int cand_ld = 0;
  size_t isc_elems = 0;      // index score scratch (a tile of rows; DS_ISC_MB)
  X3Job* jobs = nullptr;
  X3Scratch xs;
  half *xh1 = nullptr, *xh3 = nullptr;
  X3Job* jobs13 = nullptr;  // DS_MOE_FUSE13: the step's w1 jobs then its w3 jobs
  // DS_FUSE_SMALL (30 Nov): one launch for the shared expert's w1 / w3 and, at one row, for wo_a's groups
  const int fuse_small = env_int("DS_FUSE_SMALL", 1);
  int* d_iota = nullptr;
  X3Job *dual_jobs = nullptr, *grp_jobs = nullptr;
  bool lin_dual(const bf16* in, int ldx, int rows, const X3W& a, const X3W& b, bf16* oa_, bf16* ob, int ldo);
  bool wo_a_fused(const DsLayer& y);
  // DS_L2PF (1 Dec): weights the main stream reads next are prefetched into L2 from a side stream while it runs
  // latency-bound work (attention core, all-reduce, mHC). A cache hint only: bit-identical.
  const int l2pf = env_int("DS_L2PF", 0);
  cudaStream_t st_pf = nullptr;
  cudaEvent_t ev_pf = nullptr;
  void prefetch(std::initializer_list<std::pair<const void*, size_t>> regions);
  int* njobs13 = nullptr;
  float* part2 = nullptr;
  size_t part2_elems = 0;
  int max_keys = 0;  // longest index-key row (max_ctx)
  // Image input (ds-vision, 8 Dec): prompt ids >= VOC are image-span rows (content keys). Their input row comes from
  // StepHost::emb in all HC streams, the MoE selection uses gate_bvl, the Engram value is zeroed and the n-gram hash
  // treats them as dead sources (mlx_vlm 0.7.8 deepseek_v41). img_step: this step has image rows; h_imgf / d_imgf:
  // per-row flags of the step's row set (slot 0) and of the rows kept after the DS_CONE compaction (slot 1).
  bool img_step = false;
  int img_slot = 0;
  int *h_imgf = nullptr, *d_imgf = nullptr;
  std::vector<int> imgf0;              // slot 0 flags (host)
  std::vector<uint16_t> emb_rx;        // rank > 0: the step's image rows received from rank 0
  std::vector<int> tok_clean;          // image steps: the token ids with image rows mapped to 0 (embedding row)
  void img_flags(int slot_, const std::vector<int>& f);
  void set_step(const StepHost& h);
  void attention(int l);
  void moe(int l);
  void lin(const void* xin, bool xf32, int ldx, int rows, const X3W& w, void* out, bool of32, int ldo,
           bool acc = false);
};

#ifdef DS
using Model = DsModel;
constexpr int PAGE = ds::PG;  // positions per page of compressed rows (see n_pages)
#endif
