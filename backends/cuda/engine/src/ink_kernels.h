// Inkling 2 Mini kernels (ink_kernels.cu). All math fp32; bf16 only at the linears' inputs / outputs and the KV cache.
#pragma once
#include "common.h"
#include "ink_model.h"

// grid.y (and z) from a row / tile / pair count: a launch with grid.y > 65,535 fails, and the error is easily lost (gemm.h
// launch_check: cudaFuncSetAttribute clears it). Every such Inkling launch goes through gy().
inline unsigned gy(long n) {
  if (n > 65535) DIE("grid.y %ld > 65535 (a row count on the y axis)", n);
  return (unsigned)n;
}
namespace inkk {
// Step tables shared by the per-row kernels: row -> sequence, position; sequence -> slot, first row (nseq + 1 entries).
struct Step {
  const int *rseq, *rpos, *sslot, *srow0;
};
// Where a K/V row lives: bt != null: paged (global apps; bt = this step's page rows, [sequence][mp], pages of
// ink::KPAGE positions); else a ring of cap rows per slot (sliding apps), index = position % cap.
// A sequence adding more than RING_DIRECT rows in a step keeps them in the step scratch (rows scr0 + step row of the
// same array) while the step runs: thr[sq] = its first position (INT_MAX for short sequences), srow0 = first step row.
struct KvMap {
  const int* bt = nullptr;
  int mp = 0, cap = 0;
  const int *thr = nullptr, *srow0 = nullptr;
  size_t scr0 = 0;
};
constexpr int RING_DIRECT = 64;

// The row kernel (one block of 256 per row; the Metal port's ink_rowfuse):
//   [conv]   P = (base ? base : 0) + (conv4(X) + X) / sqrt(5)   (X bf16 or f32 rows [T][D]; state st[slot][app][3][D])
//   [copy]   copy_to = P
//   attnres  outputs o_q = sum_i softmax_i(Q_q . n_i / sqrt(D)) n_i over the RMS-normalised states blocks[0..nb) + P
//            (nq = 0: a single output o = P)
//   [O]      O[q] = o_q (f32, stride ostride floats)
//   [norm]   Y[q] = bf16(gam_q * rmsnorm(o_q)), Yf = the same in f32 for q = 0
struct RowArgs {
  int conv = 0;
  int upd = 0;  // with conv, one row per sequence: also advance the conv state (replaces conv_state)
  const void* X = nullptr;
  int xf32 = 0;
  const float *st = nullptr, *cw = nullptr, *base = nullptr;
  int app = 0;
  float* P = nullptr;
  float* copy_to = nullptr;
  const float* blocks = nullptr;
  int nb = 0;
  long bstride = 0;
  const float* Qw = nullptr;
  int nq = 0;
  float* O = nullptr;
  long ostride = 0;
  const bf16* gam[3] = {nullptr, nullptr, nullptr};
  bf16* Y[3] = {nullptr, nullptr, nullptr};
  int nnorm = 0;
  float* Yf = nullptr;
};
void init();  // smem attributes
void embed(const int* tok, const bf16* E, const bf16* w, float* X, int T, cudaStream_t st);
void emb_rows(const bf16* src, const int* rows, int n, float* X, cudaStream_t st);  // image rows
void row(const RowArgs& a, const Step& s, int T, cudaStream_t st);
// conv state <- the last 3 inputs of each sequence (old state, then this step's rows); X rows with stride ld
// sspec / tape (may be null): sequences flagged in sspec write their rows to tape [slot][app][TAPE][C] instead
void conv_state(const void* X, bool xf32, int ld, float* stk, int C, int app, const Step& s, int nseq, const int* sspec,
                float* tape, cudaStream_t st);
// the accepted rows of each sequence's last verify block (snpend[sq] of them) enter the conv state
void conv_commit(float* stk, const float* tape, int C, const int* sslot, const int* snpend, int nseq, cudaStream_t st);
// drafter taps [T][4][D] bf16 <- X (f32 or bf16 [T][D])
void tap(const void* X, bool xf32, bf16* taps, int j, int T, cudaStream_t st);
// split-K: keys per split for a row with `keys` keys (at most SPLIT_MAX splits)
constexpr int SPLIT_MAX = 64;
__host__ __device__ constexpr inline int split_chunk(int keys, int base) {
  const int c = cdiv(cdiv(keys, SPLIT_MAX), 32) * 32;
  return c > base ? c : base;
}
// loop message gate: out = (1 - tanh(Wf d)) h + tanh(Wg d) m, d = Wd [rms(h), rms(m)]; then Y = bf16(gam * rms(out))
// up to 3 independent gates in the same launches (blockIdx.z): out = (1 - tanh(Wf d)) h + tanh(Wg d) m, d = Wd [rms(h),
// rms(m)]; then Y = bf16(gam * rms(out)) (+ Yf f32). dd [3][T][RANK], ssq [3][T][18] scratch.
struct GateSet {
  const float *Hs[3] = {}, *M[3] = {};
  const bf16 *Wd[3] = {}, *Wf[3] = {}, *Wg[3] = {}, *gam[3] = {};
  float* O[3] = {};
  bf16* Y[3] = {};
  float* Yf[3] = {};
  float *dd = nullptr, *ssq = nullptr;
  long dstride = 0, sstride = 0, roff = 0;
  bf16* hl_a = nullptr;                    // tensor-core path for > 64 rows: [2T][2D] bf16 and two [2T][D] f32 scratch
  float *hl_o = nullptr, *hl_o2 = nullptr;
};
void gates(GateSet a, int n, int T, cudaStream_t st);
void qprep(const bf16* G, int ldg, const float* qs, const float* rsw, float* Qo, float* Ro, bool logscale, const Step& s,
           int T, cudaStream_t st);
// f8: the cache holds e4m3 (k x 16, v x 32) instead of bf16 (the `fast` preset's KV8=1)
void kv_conv(const bf16* L, int ld, bool dyn, const float* stk, const float* w, uint8_t* cache, const KvMap& km, bool f8,
             bool key, int app, const Step& s, int T, bool upd, cudaStream_t st);  // upd: also advance the conv state (one row per sequence)
// attention, tiles of <= 16 consecutive rows of one sequence (tiles[2t] = first row, [2t+1] = rows)
void attn_tile(const float* Q, const float* RS, const float* projT, const bf16* G, int ldg, const bf16* kc,
               const bf16* vc, const KvMap& km, int window, bf16* O, const int* tiles, int ntiles, const Step& s,
               cudaStream_t st);
// tensor-core attention (q and P split hi / lo into two bf16 MMAs each), tiles of <= 32 rows
void attn_mma(const float* Q, const float* RS, const float* projT, const bf16* G, int ldg, const uint8_t* kc,
              const uint8_t* vc, const KvMap& km, bool f8, int window, bf16* O, const int* tiles, int ntiles,
              const Step& s, bool small, cudaStream_t st, float* part = nullptr, int nsplit = 0);
// small: no tile has more than 16 rows. nsplit > 0 (small tiles only): the keys of each tile split over nsplit blocks,
// partials in part [ntiles x 16][H][nsplit][DH + 2], combined with sink and gate (verify tiles under `fast`)
// split-K attention for the rows in srows (decode rows), then the combine with sink and gate
void attn_split(const float* Q, const float* RS, const float* projT, const bf16* G, int ldg, const uint8_t* kc,
                const uint8_t* vc, const KvMap& km, bool f8, int window, bf16* O, float* part, const int* srows,
                int nsrows, int base_chunk, int nsplit, const Step& s, cudaStream_t st);
// rows [lo, lo + n) of the sliding apps' rings: slot s_slot of src ([napps] blocks of s_app bytes, rings of s_cap rows of
// rowb bytes) -> slot d_slot of dst
// after a sliding app's attention: the long chunks' newest 1,023 rows move from the step scratch to their rings
void ring_store(uint8_t* cache, const KvMap& km, const Step& s, int T, int rowb, cudaStream_t st);
void ring_copy(const uint8_t* src, size_t s_app, int s_cap, int s_slot, uint8_t* dst, size_t d_app, int d_cap, int d_slot,
               int lo, int n, int napps, int rowb, cudaStream_t st);
// hl_a / hl_o (may be null): scratch for the tensor-core path of steps with > 64 rows ([2T][2D] bf16, [2T][D] f32)
void router(const float* X, const bf16* W, float* out, int T, bf16* hl_a, float* hl_o, cudaStream_t st);
void topk(const float* lg, const float* bias, int* idx, float* wt, int T, cudaStream_t st);
// pairs (t, j) sorted by expert: offs[E + 1], perm[pos] = pair, inv[pair] = pos; tiles of <= TM pairs of one expert
void moe_sort(const int* idx, int R, int TM, int* offs, int* perm, int* inv, int* tiles, int* ntiles, cudaStream_t st);
struct MoeGemm {
  const uint8_t *W = nullptr, *S = nullptr;
  const float* gs = nullptr;
  size_t w_stride = 0, s_stride = 0;
  int N = 0, K = 0, fp4 = 1;
  const bf16* X = nullptr;
  int ldx = 0;
  const int* rowmap = nullptr;  // input row of sorted pair pos: rowmap[pos] / rowdiv (null: pos)
  int rowdiv = 1;
  bf16* Y = nullptr;  // [R][N] at the sorted positions
  const int *tiles = nullptr, *ntiles = nullptr;
  int swi = 0;  // moe_gemv: fused SwiGLU epilogue (Y = hh [R][N / 2])
  int dbg = 0;  // timing experiments only (INK_DBG_DQ: skip the dequant arithmetic; wrong values)
};
// exact grouped GEMM: weights dequantized exactly to bf16 in shared memory, bf16 tensor cores, fp32 accumulate,
// x per-expert global scale, one rounding to bf16. NB = token blocks of 8 per tile (TM = 8 NB).
void moe_gemm(const MoeGemm& a, int NB, int maxtiles, cudaStream_t st);
// prefill tile GEMM (128 features x 128 tokens); swi: fused SwiGLU epilogue, Y = hh [R][N / 2]
void moe_gemm2(const MoeGemm& a, bool swi, int maxtiles, cudaStream_t st);
// decode-sized grouped GEMV (CUDA cores), tiles of <= PM pairs of one expert (PM = 1, 2, 4, 8)
void moe_gemv(const MoeGemm& a, int PM, int maxtiles, cudaStream_t st);
void swiglu(const bf16* GU, bf16* Hh, int R, cudaStream_t st);
// fast MoE glue (2026-11-30): swiglu + max |hh| in one pass; swiglu straight to the W4A4 down activation (fixed scale)
void swiglu_amax(const bf16* GU, bf16* Hh, int R, unsigned* amax, cudaStream_t st);
void swiglu_q(const bf16* GU, const int* idx, const int* perm, const int* offs, const long long* sfoff, const float* gin,
              int R, uint8_t* aq, uint8_t* sfa, cudaStream_t st);
// k_fast_setup alone: amax_or_null = the amax already computed (in amax), or null = use `fixed` as the amax
void fast_setup(const unsigned* amax_or_null, unsigned* amax, float fixed, const int* offs, const float* gs, int K,
                long long* sfoff, int* cnt, float* alpha, float* gin, cudaStream_t st);
void combine(const bf16* Y, const float* wt, const int* inv, float* O, int T, cudaStream_t st);
// y[M][N] = x[M][K] W[N][K]^T, bf16 in, fp32 accumulate; out bf16 or f32 (ldy); M <= 64
void skinny(const bf16* x, const bf16* W, void* y, bool f32out, int ldy, int M, int N, int K, cudaStream_t st);
struct SkSegs {
  const bf16 *x[3] = {}, *W[3] = {};
  bf16* y[3] = {};
  int N[3] = {}, nt0[3] = {}, kper[3] = {}, ks[3] = {}, nseg = 0;
  long poff[3] = {};
};
// n <= 3 GEMVs with the same M and K in one launch (the q / k / v projections of a global or looped layer)
void skinny_n(const bf16* const* x, const bf16* const* W, bf16* const* y, const int* N, int n, int M, int K,
              cudaStream_t st);
// `fast` W8 dense linears for steps of <= W8_MAX rows: e4m3 weights [N][K] + a f32 scale per output row (w8_quant, at
// load, from the bf16 weights); bf16 activations, fp32 accumulate. Y bf16 or f32, row stride ldy.
constexpr int W8_MAX = 8;
void w8_quant(const bf16* W, int N, int K, uint8_t* Q, float* S, cudaStream_t st);
void w8_gemv(const bf16* X, int ldx, const uint8_t* W, const float* S, void* Y, bool f32out, int ldy, int M, int N, int K,
             cudaStream_t st);
// the same weights for 9..64 rows on the tensor-core skinny path (fp8 -> bf16 while staging)
void skinny8(const bf16* x, const uint8_t* W, const float* S, void* y, bool f32out, int ldy, int M, int N, int K,
             cudaStream_t st);
void softcap(float* lg, int ld, int n, int rows, float cap, cudaStream_t st);
void argmax(const float* lg, int ld, int n, int rows, int* out, cudaStream_t st);
void gather_rows(const bf16* x, const int* rows, int n, int D, bf16* out, cudaStream_t st);
void copyf(const float* x, float* y, size_t n, cudaStream_t st);
// `fast` preset (W4A4 experts on CUTLASS grouped NVFP4): weight SF reorder at load; per step amax -> gin, per-expert
// cnt / SF offsets / alpha; activation rows (sorted pair order) quantized into the per-group SF atom layout.
void sf_reorder(const uint8_t* src, int N, int K, uint8_t* out, cudaStream_t st);
void fast_prep(const bf16* X, size_t n, unsigned* amax, const int* offs, const float* gs, int K, long long* sfoff,
               int* cnt, float* alpha, float* gin, cudaStream_t st);
void fast_quant(const bf16* X, int ldx, const int* rowmap, int rowdiv, const int* idx, const int* perm, const int* offs,
                const long long* sfoff, const float* gin, int R, int K, uint8_t* aq, uint8_t* sfa, cudaStream_t st);
}  // namespace inkk
