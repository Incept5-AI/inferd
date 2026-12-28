// Mistral NemoChonk (Mistral 5 Nano: mistralai/NemoChonk-Nano-95B-A7B-Preview, Mistral consolidated format) on the
// DGX Spark (GB10, CUDA): lane nc-spark, 18 Dec 2026. A port of the Mac lane's model
// (backends/metal/src/models/nemochonk/model.h, lane nemochonk): the same architecture notes apply, the same public
// API (step / draft / enable_spec / commit_rows / save_state / load_state / copy_slot / zero_slot), so nc_server is the
// Mac nc_server.mm with the Metal lines swapped. Correctness first: fp32 kernels ported one to one from
// kernels/model/nemochonk.metal (src/nc_model.cu), CUTLASS bf16 GEMM (gemm_bf16) for steps over 8 rows, a per-pair
// MXFP4 GEMV for the routed experts (the checkpoint's own MXFP4 bytes and E8M0 scales).
//
// Exact path: the checkpoint's bf16 weights (the "FP8" linears are bf16 + 1x32 block scales; the scales are not
// applied), fp32 residual streams, GDP states, convolutions, router, softmax; K / V cache bf16, indexer keys f32.
// Caches: per slot, per GDP layer a conv state [3][16896] f32 and a state [24][64][128] f32; per attention layer K and V
// [max_ctx][256] bf16 (+ indexer keys [max_ctx][128] f32 when max_ctx > 2048). A step is ragged: several sequences,
// each n rows in its own slot.
#pragma once
#include <map>
#include <string>
#include <vector>
#include "common.h"
#include "json.h"
#include "safetensors.h"

namespace nc {

struct Config {
  int D = 3072, L = 72, H = 16, Dh = 256, V = 262144, Fd = 12288;
  int gH = 24, dk = 128, dv = 64, NH = 3, conv = 4;
  int E = 512, K = 10, Fe = 4096, Lat = 768;
  float eps = 1e-5f, clamp = 16.f, rscale = 3.16f, max_forget = 0.1f;
  int topk = 2048;
  std::string pattern;
  struct Block { char mixer, ffn; int mi, fi; };
  std::vector<Block> blocks;
  explicit Config(const JVal& p);
  int convC() const { return gH * dk + gH * NH * dk + gH * NH * dv; }  // 16896
  int gdpN() const { return convC() + gH * dv + gH * NH + gH; }        // 18528
};

struct Model {
  Config cfg;
  int max_tokens, n_slots, max_ctx, max_out, max_seqs;
  cudaStream_t st = nullptr;

  struct Conn { float r[3], w[3], k[3]; };
  // `fast` NC_W8 (KL-gated; the Mac lane's e3a857e, its quantiser verbatim): MXFP8 copies (e4m3 [N][K] + an e8m0 scale per
  // 32 [N][K / 32]) of bf16 linears, used for steps of <= 8 rows. 1: the linears with the checkpoint's own 1x32 qscales
  // (attention, dense FFN, shared experts, indexer wq_b); 2: also the GDP projections and the latent down / up (computed
  // power-of-two scales). The bf16 weights stay for larger steps.
  struct Q8 { uint8_t* w = nullptr; uint8_t* s = nullptr; };
  struct Layer {
    Config::Block b{};
    Conn ac{}, fc{};
    float sr[3] = {0, 0, 0};
    bf16 *anorm = nullptr, *fnorm = nullptr, *snorm = nullptr;
    bf16 *Wp = nullptr, *Wo = nullptr;
    int np = 0, no_k = 0;
    float *convw = nullptr, *alog = nullptr, *dtb = nullptr;
    bf16* onorm = nullptr;
    bf16 *W1 = nullptr, *W2 = nullptr;
    int f1 = 0;
    bf16 *gate = nullptr, *down = nullptr, *up = nullptr, *lnorm = nullptr;
    float* rbias = nullptr;
    uint8_t *e1w = nullptr, *e1s = nullptr, *e2w = nullptr, *e2s = nullptr;
    int gidx = -1, aidx = -1;
    bf16 *ixqn_w = nullptr, *ixqn_b = nullptr, *ixq = nullptr, *ixkw = nullptr, *ixkn_w = nullptr, *ixkn_b = nullptr;
    Q8 qWp, qWo, qW1, qW2, qixq, qdown, qup;
  };
  const int w8 = getenv("NC_W8") ? atoi(getenv("NC_W8")) : 0;
  static constexpr int kIxN = 136;  // indexer [wk (128); weights_proj (4)] padded to 136 rows (CUTLASS N % 8)

  bool has_mtp = false;
  Layer mtp;
  bf16 *mtp_lin = nullptr, *mtp_ne = nullptr, *mtp_nh = nullptr, *mtp_nf = nullptr, *mcat = nullptr, *mh = nullptr, *mhin = nullptr;
  float *mres = nullptr, *dlog = nullptr, *h_dlog = nullptr;
  int tape_rows = 0;
  bool tape_on = false;
  std::vector<float*> tapes, tapec;
  bool dsa = false;
  std::vector<uint8_t*> ixk;  // indexer keys [slot][pos][128]: f32, bf16 (NC_IXQ=1) or int8 (NC_IXQ=2, scale per position)
  std::vector<float*> ixs;
  bf16 *ixln = nullptr, *ixqo = nullptr, *ixkwo = nullptr;
  float* ixsc = nullptr;
  int *ixidx = nullptr, *ixcnt = nullptr;
  std::vector<Layer> Ls;
  bf16 *embed = nullptr, *head = nullptr, *fnorm_w = nullptr;
  float fr[3];
  int nG = 0, nA = 0;
  std::vector<float*> cst, sst;
  std::vector<uint8_t*> kc, vc;  // [slot][pos][256]: bf16, or int8 with NC_KV8 (scales ks / vs per (slot, position))
  std::vector<float*> ks, vs;
  // `fast` cache forms (the Mac lane's fa75ab9, same rounding): NC_KV8=1 int8 K / V, one f32 scale per (slot, position)
  // each (absmax / 127); NC_IXQ=1 bf16 indexer keys, 2 int8 + a scale per position. KL-gated.
  const int kv8 = getenv("NC_KV8") ? atoi(getenv("NC_KV8")) : 0;
  const int ixq = getenv("NC_IXQ") ? atoi(getenv("NC_IXQ")) : 0;
  size_t kv_bytes_per_token() const;
  // scratch
  float *S = nullptr, *CV = nullptr, *Qn = nullptr, *Kn = nullptr, *Bt = nullptr, *G = nullptr, *O = nullptr, *rl = nullptr,
        *wt = nullptr, *logits = nullptr;
  bf16 *xn = nullptr, *sc = nullptr, *fn = nullptr, *P = nullptr, *go = nullptr, *ao = nullptr, *u0 = nullptr, *u1 = nullptr,
       *ffh = nullptr, *lat = nullptr, *eh = nullptr, *ye = nullptr, *lat2 = nullptr, *fin = nullptr, *fout = nullptr,
       *imgb = nullptr;
  int *idx = nullptr, *lhs = nullptr, *iota = nullptr, *toks = nullptr, *rtab = nullptr, *stab = nullptr, *otab = nullptr,
      *imap = nullptr;
  // pinned host staging (a step synchronises before returning, so one set is enough)
  int *h_toks = nullptr, *h_rtab = nullptr, *h_stab = nullptr, *h_otab = nullptr, *h_imap = nullptr;
  bf16* h_imgb = nullptr;
  float* h_logits = nullptr;
  cudaEvent_t ev0 = nullptr, ev1 = nullptr;
  size_t weight_bytes = 0;
  // routed experts grouped by expert for the leading sequences of <= kGroupRows rows (decode / verify), per pair for
  // prefill rows (same bits either way); NC_MOE_PERPAIR=1 turns grouping off
  static constexpr int kGroupRows = 8;
  const bool moe_grouped = !(getenv("NC_MOE_PERPAIR") && atoi(getenv("NC_MOE_PERPAIR")));
  int moe_tg = 0;
  const bool moe_group_all = getenv("NC_MOE_GROUP_ALL") && atoi(getenv("NC_MOE_GROUP_ALL"));  // test: prefill rows too
  // query heads per attention block (k_attn_hg; 1 = k_attn): bit-identical, K / V read once per group
  const int attn_hg = getenv("NC_ATTN_HG") ? atoi(getenv("NC_ATTN_HG")) : 4;
  // bf16 linears of steps of 9..NC_SKINNY_MAX rows (<= 128) on gemm_bf16_skinny (weights streamed once, split-K tensor
  // cores) instead of CUTLASS' 128-row tiles: a reorder; 0 = off
  // DSA indexer scores in 16-row x 64-key tiles (k_ix_score_t; keys read once per 16 rows). OFF by default: its logits
  // differ from k_ix_score's at 8k / 32k (18 Dec byte check), and 32k prefill gained ~3%; NC_IX_TILE=1 opt-in (a reorder)
  const bool ix_tile = !getenv("NC_IX_TILE") || atoi(getenv("NC_IX_TILE"));  // default on since 19 Dec (ncopt: byte-identical, 128k +41%)
  const int skinny_max = std::min(128, getenv("NC_SKINNY_MAX") ? atoi(getenv("NC_SKINNY_MAX")) : 0);
  int* xplan = nullptr;
  int* xtiles = nullptr;
  // prefill rows' experts on the tensor cores (k_xmma: bf16 mma of the exactly dequantised MXFP4 weights, f32 sums in
  // another order than k_xqmv: KL-gated); NC_MOE_MMA=0 keeps the per-pair GEMV; used from NC_MOE_MMA_MIN pairs
  const bool moe_mma = !getenv("NC_MOE_MMA") || atoi(getenv("NC_MOE_MMA"));
  const int moe_mma_min = getenv("NC_MOE_MMA_MIN") ? atoi(getenv("NC_MOE_MMA_MIN")) : 160;
  // batched decode / verify rows' experts on k_xmma once a step carries >= this many pairs (160 = 16 decoders): a reorder
  // (formal D10 with every decode row forced onto it, 18 Dec); one-row decode and verify (10-40 pairs) stay bit-identical.
  // Rows lose batch invariance once >= 16 decode together (D16). 0 = the grouped GEMV for every decode row
  // NC_IX_RADIX (lane ncopt, 19 Dec): the indexer's top-k threshold by an 8-bit radix select (4 passes over a row's
  // scores instead of 32 bisection passes); the same threshold, so the same selected keys
  const bool ix_radix = !getenv("NC_IX_RADIX") || atoi(getenv("NC_IX_RADIX"));
  // NC_XMMA_MT (lane ncopt, 19 Dec): k_xmma tiles of 16 x MT pairs (1, 2 or 4); each row's arithmetic is unchanged
  // (8: lane pf082s, 21 Dec: 128-pair tiles, so a busy expert's weights are read once per chunk up to 128 pairs)
  const int xmma_mt = getenv("NC_XMMA_MT") ? atoi(getenv("NC_XMMA_MT")) : 4;
  const int moe_mma_decode_min = getenv("NC_MOE_MMA_DECODE_MIN") ? atoi(getenv("NC_MOE_MMA_DECODE_MIN")) : 160;

  Model(const std::string& dir, const JVal& params, int max_tokens, int n_slots, int max_ctx, int max_out,
        bool with_mtp = false);

  struct Seq { int slot, pos0, n; const int* tok; int out = 1; const uint16_t* emb = nullptr; const int* eix = nullptr; };
  // a ragged step; logits (f32 [n_out][V], host) for each sequence's last `out` rows, in sequence order. Returns GPU s.
  double step(const std::vector<Seq>& seqs);
  double step(int slot, const int* tok, int pos0, int T, int n_out, const uint16_t* emb = nullptr, const int* eix = nullptr) {
    return step({Seq{slot, pos0, T, tok, n_out, emb, eix}});
  }
  const float* logit_rows() const { return h_logits; }
  void zero_slot(int s);
  // MTP drafter (see the Mac model): H = device bf16 rows [n][D]
  double draft(int slot, const int* tok, const bf16* H, int pos0, int n);
  struct DRow { int slot, pos, tok; };
  double draft(const std::vector<DRow>& rows, const bf16* H, const std::vector<int>& outs);
  const bf16* gather_hidden(const bf16* src, const std::vector<int>& rows);
  const bf16* fin_buf() const { return fin; }
  const bf16* mh_buf() const { return fout; }  // the output hiddens of the last drafter pass's outs, in their order
  int tape_capacity() const { return tape_rows; }
  const float* draft_logits() const { return h_dlog; }
  const bf16* fin_rows(int r0) const { return fin + (size_t)r0 * cfg.D; }
  const bf16* mtp_hidden(int i) const { return fout + (size_t)i * cfg.D; }  // of the last pass's i-th out
  void enable_spec(int rows);
  void set_tape(bool on) { tape_on = on; }
  double commit_rows(int slot, int k);
  size_t state_bytes() const;
  void save_state(int s, std::vector<char>& out) const;
  void load_state(int s, const std::vector<char>& in);
  void copy_slot(int src, int dst, int n_pos);

 private:
  void load_all(const SafeTensors& ts);
  void load_mtp(const SafeTensors& ts);
  void alloc_caches();
  void alloc_scratch();
  void* up(const SafeTensors& ts, const std::vector<std::string>& names, size_t* rows = nullptr, size_t pad_bytes = 0);
  float* upf(const SafeTensors& ts, const std::string& n);
  Conn conn(const SafeTensors& ts, const std::string& p, bool write);
  void lin(const bf16* A, const bf16* W, void* C, int M, int N, int K, bool f32out = false, int ldc = -1, const Q8* q = nullptr);
  Q8 make_q8(const SafeTensors& ts, const std::vector<std::string>& names, int N, int K, bool own_scales);
  void quant_w8(const SafeTensors& ts);
  void read(const float* r, const bf16* w, bf16* Y, int T);
  void write(const Conn& c, const bf16* U0, const bf16* U1, int T);
  void write_read(const Conn& c, const bf16* U0, const bf16* U1, int T, const float* ra, const bf16* wa, bf16* Ya,
                  const float* rb, const bf16* wb, bf16* Yb);  // pf082s NC_WR_FUSE
  void gdp(const Layer& y, int T, int S);
  void attn(const Layer& y, int T, int maxn);
  void moe(const Layer& y, int T);
  void ffn_dense(const Layer& y, int T);
};

}  // namespace nc
