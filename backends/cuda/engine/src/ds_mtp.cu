// DeepSeek V4.1 DSpark drafter (ds_mtp.h) and the target's verify-block state (DsModel::spec_*). the development notes, DSpark.
#include "ds_mtp.h"

#include <nccl.h>

#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>

#include "ds_kernels.h"
#include "json.h"

using namespace ds;

namespace {
constexpr int CTL_MTP = 9;  // ds_model.cu's control code for a draft pass
inline unsigned nbk(long n, int t) { return (unsigned)((n + t - 1) / t); }
double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
__device__ __forceinline__ float bf(bf16 v) { return __bfloat162float(v); }
__device__ __forceinline__ bool better(float v, int i, float bv, int bi) { return v > bv || (v == bv && i < bi); }

// ---------------------------------------------------------------- verify blocks (target state)
// pend[ks][slot] = j >= 0 ? the block's row j : the pending row saved at the block's start. tab: (slot, j) pairs.
__global__ void k_spec_fold(float* pend_kv, float* pend_sc, const float* vtape, const float* vpend0, const int* tab,
                            int nst, int ms) {
  const int e = blockIdx.x, ks = blockIdx.y, slot = tab[2 * e], j = tab[2 * e + 1];
  const float* src = j >= 0 ? vtape + (((size_t)ks * ms + slot) * VB + j) * 2 * HD : vpend0 + ((size_t)ks * ms + slot) * 2 * HD;
  for (int d = threadIdx.x; d < HD; d += blockDim.x) {
    pend_kv[((size_t)ks * nst + slot) * HD + d] = src[d];
    pend_sc[((size_t)ks * nst + slot) * HD + d] = src[HD + d];
  }
}
__global__ void k_spec_rec(const float* pend_kv, const float* pend_sc, float* vpend0, const int* slots, int nst, int ms) {
  const int slot = slots[blockIdx.x], ks = blockIdx.y;
  float* dst = vpend0 + ((size_t)ks * ms + slot) * 2 * HD;
  for (int d = threadIdx.x; d < HD; d += blockDim.x) {
    dst[d] = pend_kv[((size_t)ks * nst + slot) * HD + d];
    dst[HD + d] = pend_sc[((size_t)ks * nst + slot) * HD + d];
  }
}
// tab: (row0, n, slot) per block; rows j < n of the block into the slot's tape of source ks
__global__ void k_spec_tape(const float* kv, const float* sc, float* vtape, const int* tab, int ks, int ms) {
  const int b = blockIdx.x, j = blockIdx.y, row0 = tab[3 * b], n = tab[3 * b + 1], slot = tab[3 * b + 2];
  if (j >= n) return;
  float* dst = vtape + (((size_t)ks * ms + slot) * VB + j) * 2 * HD;
  for (int d = threadIdx.x; d < HD; d += blockDim.x) {
    dst[d] = kv[(size_t)(row0 + j) * HD + d];
    dst[HD + d] = sc[(size_t)(row0 + j) * HD + d];
  }
}

// ---------------------------------------------------------------- drafter kernels
// taps[row][k] = bf16(mean of the 4 streams)
__global__ void k_tap(const bf16* hs, int k, bf16* taps) {
  const int row = blockIdx.x;
  const bf16* h = hs + (size_t)row * HC * D;
  for (int d = threadIdx.x; d < D; d += blockDim.x) {
    const float v = ((bf(h[d]) + bf(h[D + d])) + bf(h[2 * D + d])) + bf(h[3 * D + d]);
    taps[((size_t)row * 3 + k) * D + d] = __float2bfloat16_rn(0.25f * v);
  }
}
__global__ void k_gather3(const bf16* taps, const int* rows, bf16* y) {
  const int i = blockIdx.x;
  const uint4* s = reinterpret_cast<const uint4*>(taps + (size_t)rows[i] * 3 * D);
  uint4* d = reinterpret_cast<uint4*>(y + (size_t)i * 3 * D);
  for (int c = threadIdx.x; c < 3 * D / 8; c += blockDim.x) d[c] = s[c];
}
// ring[slot][pos % DR] = kv[i]
__global__ void k_ring_put(const bf16* kv, const int* slot, const int* pos, bf16* ring) {
  const int i = blockIdx.x;
  const uint4* s = reinterpret_cast<const uint4*>(kv + (size_t)i * HD);
  uint4* d = reinterpret_cast<uint4*>(ring + ((size_t)slot[i] * DsMtp::DR + pos[i] % DsMtp::DR) * HD);
  for (int c = threadIdx.x; c < HD / 8; c += blockDim.x) d[c] = s[c];
}
// Block attention: row (seq s = row / W, block row) x local head. Keys: the slot's ring at P-nc .. P-1 (nc = min(CTX, P))
// and all W block rows; softmax with the sink (normaliser only), scale 512^-0.5, fp32; V = K.
__global__ void __launch_bounds__(128) k_mtp_attn(const bf16* q, const bf16* kvb, const bf16* ring, const int* seq,
                                                  const float* sink, int W, int Hl, bf16* o) {
  constexpr int NKM = DsMtp::CTX + DsMtp::WMAX;
  __shared__ float qs[HD];
  __shared__ float sc[NKM];
  __shared__ float red[2];
  const int row = blockIdx.x, hh = blockIdx.y, s = row / W, slot = seq[2 * s], P = seq[2 * s + 1];
  const int nc = min(DsMtp::CTX, P), nk = nc + W;
  const bf16* qr = q + ((size_t)row * Hl + hh) * HD;
  for (int d = threadIdx.x; d < HD; d += 128) qs[d] = bf(qr[d]);
  __syncthreads();
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  auto key = [&](int j) -> const bf16* {
    return j < nc ? ring + ((size_t)slot * DsMtp::DR + (P - nc + j) % DsMtp::DR) * HD : kvb + (size_t)(s * W + j - nc) * HD;
  };
  const float scale = rsqrtf((float)HD);
  for (int j = warp; j < nk; j += 4) {
    const bf16* k = key(j);
    float a = 0.f;
#pragma unroll
    for (int i = 0; i < HD / 32; i++) a = fmaf(qs[i * 32 + lane], bf(k[i * 32 + lane]), a);
#pragma unroll
    for (int m = 16; m; m >>= 1) a += __shfl_xor_sync(0xffffffffu, a, m);
    if (!lane) sc[j] = a * scale;
  }
  __syncthreads();
  if (threadIdx.x == 0) {
    const float sk = sink[hh];
    float mx = sk;
    for (int j = 0; j < nk; j++) mx = fmaxf(mx, sc[j]);
    float den = expf(sk - mx);
    for (int j = 0; j < nk; j++) {
      const float e = expf(sc[j] - mx);
      sc[j] = e;
      den += e;
    }
    red[0] = 1.f / den;
  }
  __syncthreads();
  const float inv = red[0];
  for (int d = threadIdx.x; d < HD; d += 128) {
    float a = 0.f;
    for (int j = 0; j < nk; j++) a = fmaf(sc[j], bf(key(j)[d]), a);
    o[((size_t)row * Hl + hh) * HD + d] = __float2bfloat16_rn(a * inv);
  }
}
// Router (128 experts, top 3): s = sqrt(softplus(logit)); selection by s + bias (ties to the lower id); weights =
// s[sel] / sum * scale; ascending expert order. One warp a row.
__global__ void k_route3(const float* rlog, const float* bias, int* sel, float* wts, int M) {
  constexpr int E = DsMtp::E, K = DsMtp::K, PL = E / 32;
  const int row = (blockIdx.x * blockDim.x + threadIdx.x) >> 5, lane = threadIdx.x & 31;
  if (row >= M) return;
  float sv[PL], key[PL];
#pragma unroll
  for (int j = 0; j < PL; j++) {
    const float x = rlog[(size_t)row * E + lane + 32 * j];
    sv[j] = sqrtf(x > 20.f ? x : log1pf(expf(x)));
    key[j] = sv[j] + bias[lane + 32 * j];
  }
  int ids[K];
  float ws[K];
  for (int k = 0; k < K; k++) {
    float best = -INFINITY;
    int bi = 1 << 30;
#pragma unroll
    for (int j = 0; j < PL; j++)
      if (better(key[j], lane + 32 * j, best, bi)) best = key[j], bi = lane + 32 * j;
#pragma unroll
    for (int m = 16; m; m >>= 1) {
      const float ob = __shfl_xor_sync(0xffffffffu, best, m);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, m);
      if (better(ob, oi, best, bi)) best = ob, bi = oi;
    }
    ids[k] = bi;
    float mine = 0.f;
#pragma unroll
    for (int j = 0; j < PL; j++)
      if (lane + 32 * j == bi) mine = sv[j], key[j] = -INFINITY;
    ws[k] = __shfl_sync(0xffffffffu, mine, bi & 31);
  }
  if (lane == 0) {
    for (int a = 0; a < K; a++)
      for (int b = a + 1; b < K; b++)
        if (ids[b] < ids[a]) {
          int t = ids[a]; ids[a] = ids[b]; ids[b] = t;
          float f = ws[a]; ws[a] = ws[b]; ws[b] = f;
        }
    float sum = 0.f;
    for (int k = 0; k < K; k++) sum += ws[k];
    for (int k = 0; k < K; k++) sel[row * K + k] = ids[k], wts[row * K + k] = ws[k] / (sum + 1e-20f) * ROUTE_SCALE;
  }
}
// Expert grouping (one block of E threads, deterministic): pairs sorted by expert, then pair index.
__global__ void k_group3(const int* sel, const float* wts, int P, int* pair_row, int* pair_e, float* pair_w, int* pos_of,
                         X3Job* jobs, int* njobs) {
  constexpr int E = DsMtp::E;
  __shared__ int cnt[E], off[E];
  const int e = threadIdx.x;
  int c = 0;
  for (int p = 0; p < P; p++) c += sel[p] == e;
  cnt[e] = c;
  __syncthreads();
  if (e == 0) {
    int o = 0, nj = 0;
    for (int i = 0; i < E; i++) {
      off[i] = o;
      if (cnt[i]) jobs[nj++] = X3Job{i, o, cnt[i]};
      o += cnt[i];
    }
    *njobs = nj;
  }
  __syncthreads();
  int k = off[e];
  for (int p = 0; p < P; p++)
    if (sel[p] == e) pair_row[k] = p / DsMtp::K, pair_e[k] = e, pair_w[k] = wts[p], pos_of[p] = k++;
}
__global__ void k_comb3(const float* y, const int* pos_of, float* out, int M, int round) {
  const long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long)M * D) return;
  const int row = (int)(i / D), d = (int)(i % D);
  float a = out[i];
  for (int k = 0; k < DsMtp::K; k++) {
    float v = y[(size_t)pos_of[row * DsMtp::K + k] * D + d];
    if (round) v = __bfloat162float(__float2bfloat16_rn(v));
    a += v;
  }
  out[i] = a;
}
// Markov pick, row i of every sequence: per (seq, chunk) the best of logit + markov.head[c] . markov.embed[prev] over
// this rank's vocabulary half (ids v0 + c), ties to the lower id. prev = anchor (i == 0) or the previous draft.
constexpr int MK_CH = 64, MK_T = 256;
__global__ void __launch_bounds__(MK_T) k_mk_part(const float* lg, int Vl, int v0, int W, int i, const half* mhead,
                                                  const bf16* membed, const int* anchors, const int* drafts,
                                                  float* pv, int* pi) {
  const int s = blockIdx.y, ch = blockIdx.x, warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int prev = i == 0 ? anchors[s] : drafts[s * W + i - 1];
  float e[8];
#pragma unroll
  for (int k = 0; k < 8; k++) e[k] = bf(membed[(size_t)prev * 256 + lane * 8 + k]);
  const float* x = lg + (size_t)(s * W + i) * Vl;
  const int chunk = (Vl + MK_CH - 1) / MK_CH, j0 = ch * chunk, j1 = min(Vl, j0 + chunk);
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int c = j0 + warp; c < j1; c += MK_T / 32) {
    const half* h = mhead + (size_t)c * 256 + lane * 8;
    float d = 0.f;
#pragma unroll
    for (int k = 0; k < 8; k++) d = fmaf(__half2float(h[k]), e[k], d);
#pragma unroll
    for (int m = 16; m; m >>= 1) d += __shfl_xor_sync(0xffffffffu, d, m);
    const float v = x[c] + d;
    if (better(v, v0 + c, bv, bi)) bv = v, bi = v0 + c;
  }
  __shared__ float sv[MK_T / 32];
  __shared__ int si[MK_T / 32];
  if (!lane) sv[warp] = bv, si[warp] = bi;
  __syncthreads();
  if (threadIdx.x == 0) {
    for (int w = 1; w < MK_T / 32; w++)
      if (better(sv[w], si[w], bv, bi)) bv = sv[w], bi = si[w];
    pv[s * MK_CH + ch] = bv, pi[s * MK_CH + ch] = bi;
  }
}
// per sequence: the best of its chunks -> best[rank][s] = (value, id bits)
__global__ void k_mk_fin(const float* pv, const int* pi, float* best, int S, int rank) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= S) return;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int c = 0; c < MK_CH; c++)
    if (better(pv[s * MK_CH + c], pi[s * MK_CH + c], bv, bi)) bv = pv[s * MK_CH + c], bi = pi[s * MK_CH + c];
  best[((size_t)rank * S + s) * 2] = bv;
  best[((size_t)rank * S + s) * 2 + 1] = __int_as_float(bi);
}
__global__ void k_mk_pick(const float* best, int world, int S, int W, int i, int* drafts) {
  const int s = blockIdx.x * blockDim.x + threadIdx.x;
  if (s >= S) return;
  float bv = -INFINITY;
  int bi = 0x7fffffff;
  for (int r = 0; r < world; r++) {
    const float v = best[((size_t)r * S + s) * 2];
    const int id = __float_as_int(best[((size_t)r * S + s) * 2 + 1]);
    if (better(v, id, bv, bi)) bv = v, bi = id;
  }
  drafts[s * W + i] = bi;
}
}  // namespace

// ================================================================ DsModel: verify blocks
void DsModel::spec_alloc() {
  const int nst = max_slots + n_snap;
  vblk.assign(nst, SpecBlk{});
  vtape = dalloc<float>((size_t)3 * max_slots * VB * 2 * HD);
  vpend0 = dalloc<float>((size_t)3 * max_slots * 2 * HD);
  const size_t n = (size_t)6 * (max_slots + 2) + 64;
  d_vtab = dalloc<int>(n);
  CK(cudaMallocHost(&h_vtab, n * 4));
}

void DsModel::spec_step(const StepHost& h) {
  const int nst = max_slots + n_snap;
  std::vector<int> tape, fold, rec;
  for (int s = 0; s < S; s++) {
    const int slot = h.seq_slot[s], ctx0 = h.seq_ctx0[s], r0 = h.seq_row0[s], n = h.seq_row0[s + 1] - r0;
    const int npend = s < (int)h.seq_npend.size() ? h.seq_npend[s] : 0;
    SpecBlk& b = vblk[slot];
    if (b.on) {
      const int L = ctx0;  // the slot's committed length: the block's accepted rows end here
      if (npend && L != b.P + npend) DIE("verify block of slot %d at %d: next step at %d, npend %d", slot, b.P, L, npend);
      if (L != 0 && (L < b.P + 1 || L > b.P + b.n)) {
        // the slot got other state (a restore the hooks missed): drop the block, never fold it into that state
        if (rank == 0) fprintf(stderr, "ds: verify block of slot %d (%d rows at %d) dropped: next step at %d\n", slot, b.n, b.P, L);
      } else if (L != 0) {  // L == 0: the slot starts over (its block was abandoned)
        auto cid = [&](int pos) { return pos >= b.P ? tmap[b.toks[pos - b.P]] : b.hist0[b.P - 1 - pos]; };
        std::vector<int> nh;
        for (int pos = L - 1; pos >= std::max(0, L - 3); pos--) nh.push_back(cid(pos));
        eng_hist[slot] = nh;
        if (L % 2) fold.push_back(slot), fold.push_back(L - 1 - b.P);  // the pair's first row is the block's row L-1-P
      }
      b.on = false;
    } else if (npend) {
      DIE("slot %d: npend %d without a verify block", slot, npend);
    }
    if (s < (int)h.seq_spec.size() && h.seq_spec[s]) {
      if (n > VB) DIE("a verify block of %d rows (at most %d: RING)", n, VB);
      if (slot >= max_slots) DIE("verify block in snapshot slot %d", slot);
      b.on = true, b.P = ctx0, b.n = n;
      b.toks.assign(h.tokens.begin() + r0, h.tokens.begin() + r0 + n);
      b.hist0 = eng_hist[slot];
      slot_len[slot] = ctx0;  // commits nothing until the fold
      rec.push_back(slot);
      tape.push_back(r0), tape.push_back(n), tape.push_back(slot);
    }
  }
  n_vt = (int)tape.size() / 3;
  if (fold.empty() && rec.empty()) return;
  int* p = h_vtab;
  memcpy(p, tape.data(), tape.size() * 4);
  memcpy(p + tape.size(), fold.data(), fold.size() * 4);
  memcpy(p + tape.size() + fold.size(), rec.data(), rec.size() * 4);
  CK(cudaMemcpyAsync(d_vtab, h_vtab, (tape.size() + fold.size() + rec.size()) * 4, cudaMemcpyHostToDevice, st));
  if (!fold.empty())
    k_spec_fold<<<dim3((unsigned)fold.size() / 2, 3), 256, 0, st>>>(pend_kv, pend_sc, vtape, vpend0,
                                                                   d_vtab + tape.size(), nst, max_slots);
  if (!rec.empty())
    k_spec_rec<<<dim3((unsigned)rec.size(), 3), 256, 0, st>>>(pend_kv, pend_sc, vpend0,
                                                             d_vtab + tape.size() + fold.size(), nst, max_slots);
  CK(cudaGetLastError());
}

void DsModel::spec_tape(int ks) {
  if (ks > 2) return;  // ratio-2 sources only (0..2)
  k_spec_tape<<<dim3(n_vt, VB), 256, 0, st>>>(ckv, csc, vtape, d_vtab, ks, max_slots);
}

void DsModel::spec_copy(int src, int dst) {
  vblk[dst].on = false;
  const SpecBlk& b = vblk[src];
  if (!b.on) return;
  const int nst = max_slots + n_snap;
  for (int i = 0; i < 3; i++) {
    const float* s0 = vpend0 + ((size_t)i * max_slots + src) * 2 * HD;
    CK(cudaMemcpyAsync(pend_kv + ((size_t)i * nst + dst) * HD, s0, HD * 4, cudaMemcpyDeviceToDevice, st));
    CK(cudaMemcpyAsync(pend_sc + ((size_t)i * nst + dst) * HD, s0 + HD, HD * 4, cudaMemcpyDeviceToDevice, st));
  }
  eng_hist[dst] = b.hist0;
  slot_len[dst] = b.P;
}

// ================================================================ DsMtp
void DsMtp::load(const std::string& dir) {
  const double t0 = now_s();
  const size_t w0 = m.weight_bytes;
  {
    std::ifstream f(dir + "/config.json");
    std::stringstream ss;
    ss << f.rdbuf();
    JVal cfg = JParse(ss.str()).parse();
    const JVal& c = cfg.has("text_config") ? cfg["text_config"] : cfg;
    W = (int)c["dspark_block_size"].i(5);
    noise = (int)c["dspark_noise_token_id"].i(128799);
    if (c["dspark_markov_rank"].i(256) != 256 || c["dspark_n_routed_experts"].i(E) != E ||
        c["dspark_num_experts_per_tok"].i(K) != K || c["num_nextn_predict_layers"].i(NS) != NS)
      DIE("dspark: config differs from the built drafter (rank 256, %d experts top-%d, %d stages)", E, K, NS);
    if (c.has("dspark_target_layer_ids"))
      for (int k = 0; k < 3; k++)
        if (c["dspark_target_layer_ids"].a[k].i() != TAP0 + k) DIE("dspark: target layers differ from 37-39");
  }
  W = env_int("DS_MTP_W", W);
  if (W < 1 || W > WMAX) DIE("DS_MTP_W %d out of range", W);
  const int world = m.world, rank = m.rank, Hl = m.Hl, Il = m.Il, OGl = m.OGl, Vl = m.Vl;
  auto& al = allocs;
  const DsModel::Split ns = world > 1 ? DsModel::NCOL : DsModel::WHOLE, kr = world > 1 ? DsModel::KROW : DsModel::WHOLE;
  for (int s = 0; s < NS; s++) {
    Stage& y = S[s];
    const std::string P = "mtp." + std::to_string(s) + ".";
    y.attn_norm = m.up_plain<bf16>(P + "attn_norm.weight", "BF16", al);
    y.ffn_norm = m.up_plain<bf16>(P + "ffn_norm.weight", "BF16", al);
    for (int h = 0; h < 2; h++) {
      const std::string sn = h ? "ffn" : "attn";
      y.hc_fn[h] = m.up_f32(P + "hc_" + sn + "_fn", al);
      y.hc_scale[h] = m.up_f32(P + "hc_" + sn + "_scale", al);
      y.hc_base[h] = m.up_f32(P + "hc_" + sn + "_base", al);
    }
    y.q_norm = m.up_plain<bf16>(P + "attn.q_norm.weight", "BF16", al);
    y.kv_norm = m.up_plain<bf16>(P + "attn.kv_norm.weight", "BF16", al);
    y.wq_a = m.up_x3(P + "attn.wq_a", DsModel::WHOLE, 0, 0, al);
    y.wq_b = m.up_x3(P + "attn.wq_b", ns, rank * Hl * HD, Hl * HD, al);
    y.wkv = m.up_x3(P + "attn.wkv", DsModel::WHOLE, 0, 0, al);
    y.wo_a = m.up_x3(P + "attn.wo_a", DsModel::WHOLE, rank * OGl, 0, al, OGl, P + "attn.wo_a.slice.%d");
    y.wo_b = m.up_x3(P + "attn.wo_b", kr, rank * OGl * OL, OGl * OL, al);
    y.sink = m.up_f32(P + "attn.attn_sink", al, (size_t)rank * Hl, Hl);
    y.gate_w = m.up_plain<half>(P + "ffn.gate.weight", "F16", al);
    y.gate_b = m.up_f32(P + "ffn.gate.bias", al);  // F16 in this pack (the target's is F32); bias_vl ignored as there
    y.s_w1 = m.up_x3(P + "ffn.shared_experts.w1", ns, rank * Il, Il, al);
    y.s_w3 = m.up_x3(P + "ffn.shared_experts.w3", ns, rank * Il, Il, al);
    y.s_w2 = m.up_x3(P + "ffn.shared_experts.w2", kr, rank * Il, Il, al);
    y.e_w1 = m.up_x3(P + "ffn.experts", ns, rank * Il, Il, al, E, P + "ffn.experts.%d.w1");
    y.e_w3 = m.up_x3(P + "ffn.experts", ns, rank * Il, Il, al, E, P + "ffn.experts.%d.w3");
    y.e_w2 = m.up_x3(P + "ffn.experts", kr, rank * Il, Il, al, E, P + "ffn.experts.%d.w2");
  }
  main_proj = m.up_x3("mtp.0.main_proj", DsModel::WHOLE, 0, 0, al);
  if (main_proj.K != 3 * D || main_proj.N != D) DIE("dspark: main_proj is %d x %d", main_proj.K, main_proj.N);
  main_norm = m.up_plain<bf16>("mtp.0.main_norm.weight", "BF16", al);
  norm2 = m.up_plain<bf16>("mtp.2.norm.weight", "BF16", al);
  // the 1214 packs name them markov_w1 (= the release's embed, BF16 byte for byte) and markov_w2 (= head, as F16):
  // checked against the 1214 release by range reads, 15 Dec (results/ds1214-2026-12-14 section 10)
  const bool mw = !m.has("mtp.2.markov_head.embed.weight") && m.has("mtp.2.markov_head.markov_w1.weight");
  membed = m.up_plain<bf16>(mw ? "mtp.2.markov_head.markov_w1.weight" : "mtp.2.markov_head.embed.weight", "BF16", al);
  mhead = m.up_plain<half>(mw ? "mtp.2.markov_head.markov_w2.weight" : "mtp.2.markov_head.head.weight", "F16", al,
                           (size_t)rank * Vl * 256, (size_t)Vl * 256);
  // state + scratch
  const int nst = m.max_slots + m.n_snap, R = m.rows_cap;
  dring = dalloc<bf16>((size_t)NS * nst * DR * HD);
  CK(cudaMemset(dring, 0, (size_t)NS * nst * DR * HD * 2));
  taps = dalloc<bf16>((size_t)R * 3 * D);
  n_ing_max = std::min(R, 1024);
  tapg = dalloc<bf16>((size_t)n_ing_max * 3 * D);
  mainx = dalloc<bf16>((size_t)n_ing_max * D);
  kvi = dalloc<bf16>((size_t)n_ing_max * HD);
  const int mr = W * m.max_slots;
  if (mr > R) DIE("dspark: %d block rows > the model's %d rows", mr, R);
  lgt = dalloc<float>((size_t)mr * Vl);
  pbest = dalloc<float>((size_t)m.max_slots * MK_CH * 2);
  gbest = dalloc<float>((size_t)world * m.max_slots * 2);
  psel = dalloc<int>((size_t)mr * K);
  ppos = dalloc<int>((size_t)mr * K);
  d_drafts = dalloc<int>(mr);
  CK(cudaMallocHost(&h_drafts, (size_t)mr * 4));
  tab_ints = (size_t)3 * n_ing_max + 2 * mr + 4 * m.max_slots + 64;
  d_tab = dalloc<int>(tab_ints);
  CK(cudaMallocHost(&h_tab, tab_ints * 4));
  if (const char* dp = getenv("DS_MTP_DUMP"); dp && *dp && rank == 0) {
    dump = fopen(dp, "wb");
    if (!dump) DIE("DS_MTP_DUMP: cannot write %s", dp);
    keep_ing = true;
  }
  CK(cudaDeviceSynchronize());
  fprintf(stderr, "ds: DSpark drafter: 3 stages, block %d, %d experts top-%d, taps 37-39; %.2f GiB weights on rank %d, "
          "rings %.0f MB, %.1f s\n", W, E, K, (m.weight_bytes - w0) / 1073741824.0, rank,
          (double)NS * nst * DR * HD * 2 / 1e6, now_s() - t0);
}

void DsMtp::tap(int k, const bf16* hs, int M) {
  if (M) k_tap<<<M, 256, 0, m.st>>>(hs, k, taps);
}

void DsMtp::copy_slot(int src, int dst) {
  const int nst = m.max_slots + m.n_snap;
  for (int s = 0; s < NS; s++)
    CK(cudaMemcpyAsync(dring + ((size_t)s * nst + dst) * DR * HD, dring + ((size_t)s * nst + src) * DR * HD,
                       (size_t)DR * HD * 2, cudaMemcpyDeviceToDevice, m.st));
}

// Linear in skinny passes of <= 64 rows (no reconstruct scratch needed)
void DsMtp::lin64(const void* x, int ldx, int M, const X3W& w, void* out, bool of32, int ldo) {
  X3Scratch s2 = m.xs;
  s2.wq = nullptr;
  const size_t ob = of32 ? 4 : 2;
  for (int r0 = 0; r0 < M; r0 += 64)
    x3_linear((const bf16*)x + (size_t)r0 * ldx, false, ldx, std::min(64, M - r0), w,
              (char*)out + (size_t)r0 * ldo * ob, of32, ldo, false, s2, m.st);
}

void DsMtp::ingest() {
  const double t0 = now_s();
  const int nst = m.max_slots + m.n_snap;
  std::vector<int> rows, slots, pos;
  for (int r = 0; r < m.M; r++) {
    const int s = m.hrseq[r], send = m.hsctx0[s] + m.hsrow0[s + 1] - m.hsrow0[s];
    if (m.hrpos[r] >= send - CTX) rows.push_back(r), slots.push_back(m.hsslot[s]), pos.push_back(m.hrpos[r]);
  }
  const int N = (int)rows.size();
  for (int o = 0; o < N; o += n_ing_max) {
    const int n = std::min(n_ing_max, N - o);
    if (o) CK(cudaStreamSynchronize(m.st));  // h_tab reuse
    memcpy(h_tab, rows.data() + o, n * 4);
    memcpy(h_tab + n, slots.data() + o, n * 4);
    memcpy(h_tab + 2 * n, pos.data() + o, n * 4);
    CK(cudaMemcpyAsync(d_tab, h_tab, (size_t)3 * n * 4, cudaMemcpyHostToDevice, m.st));
    k_gather3<<<n, 256, 0, m.st>>>(taps, d_tab, tapg);
    if (keep_ing) {
      std::vector<uint16_t> t((size_t)n * 3 * D);
      CK(cudaMemcpyAsync(t.data(), tapg, t.size() * 2, cudaMemcpyDeviceToHost, m.st));
      CK(cudaStreamSynchronize(m.st));
      for (int i = 0; i < n; i++)
        if (slots[o + i] == 0) {
          dump_ing_pos.push_back(pos[o + i]);
          dump_ing_taps.insert(dump_ing_taps.end(), t.begin() + (size_t)i * 3 * D, t.begin() + (size_t)(i + 1) * 3 * D);
        }
    }
    lin64(tapg, 3 * D, n, main_proj, mainx, false, D);
    ds_rmsnorm(mainx, D, mainx, D, main_norm, n, D, m.st);
    for (int s = 0; s < NS; s++) {
      lin64(mainx, D, n, S[s].wkv, kvi, false, HD);
      ds_rmsnorm(kvi, HD, kvi, HD, S[s].kv_norm, n, HD, m.st);
      ds_rope(kvi, n, 1, HD, d_tab + 2 * n, nullptr, 1, m.rope_main, false, m.st);
      k_ring_put<<<n, 64, 0, m.st>>>(kvi, d_tab + n, d_tab + 2 * n, dring + (size_t)s * nst * DR * HD);
    }
  }
  CK(cudaGetLastError());
  if (N && m.rank == 0) t_ingest += now_s() - t0;
}

void DsMtp::draft(const int* slot, const int* pos, const int* anchor, int Sq, int* out) {
  std::vector<int> b{Sq};
  b.insert(b.end(), slot, slot + Sq);
  b.insert(b.end(), pos, pos + Sq);
  b.insert(b.end(), anchor, anchor + Sq);
  const double t0 = now_s();
  if (m.world > 1) m.ctl_send(CTL_MTP, b);
  draft_local(b);
  memcpy(out, h_drafts, (size_t)Sq * W * 4);
  n_pass++;
  t_pass += now_s() - t0;
}

void DsMtp::draft_local(const std::vector<int>& pl) {
  const int Sq = pl[0], Mr = Sq * W, Hl = m.Hl, Il = m.Il, OGl = m.OGl, Vl = m.Vl, nst = m.max_slots + m.n_snap;
  const int* slot = pl.data() + 1;
  const int* pos = slot + Sq;
  const int* anc = pos + Sq;
  if (Sq < 1 || Sq > m.max_slots) DIE("dspark: %d sequences", Sq);
  cudaStream_t st = m.st;
  // tables: tok [Mr], pos [Mr], seq (slot, P) [S], anchors [S]
  int* p = h_tab;
  for (int s = 0; s < Sq; s++)
    for (int i = 0; i < W; i++) p[s * W + i] = i ? noise : anc[s], p[Mr + s * W + i] = pos[s] + i;
  for (int s = 0; s < Sq; s++) p[2 * Mr + 2 * s] = slot[s], p[2 * Mr + 2 * s + 1] = pos[s], p[2 * Mr + 2 * Sq + s] = anc[s];
  CK(cudaMemcpyAsync(d_tab, h_tab, (size_t)(2 * Mr + 3 * Sq) * 4, cudaMemcpyHostToDevice, st));
  const int *d_tok = d_tab, *d_pos = d_tab + Mr, *d_seq = d_tab + 2 * Mr, *d_anc = d_tab + 2 * Mr + 2 * Sq;
  bf16 *hs = m.hs, *x = m.x;
  float *mixA = m.mix, *mixF = m.mix + (size_t)m.rows_cap * NMIX;
  std::vector<float> dstreams;
  auto dump_streams = [&]() {
    if (!dump) return;
    std::vector<bf16> t((size_t)W * HC * D);
    CK(cudaMemcpyAsync(t.data(), hs, t.size() * 2, cudaMemcpyDeviceToHost, st));
    CK(cudaStreamSynchronize(st));
    for (auto v : t) dstreams.push_back(__bfloat162float(v));
  };
  ds_embed(d_tok, m.embed, hs, Mr, st);
  const int P2 = Mr * K;
  for (int si = 0; si < NS; si++) {
    Stage& y = S[si];
    // attention
    ds_hc(hs, Mr, y.hc_fn[0], y.hc_scale[0], y.hc_base[0], si ? mixF : nullptr, y.attn_norm, x, mixA, st);
    m.lin(x, false, D, Mr, y.wq_a, m.qa, false, QL);
    ds_rmsnorm(m.qa, QL, m.qr, QL, y.q_norm, Mr, QL, st);
    m.lin(m.qr, false, QL, Mr, y.wq_b, m.q, false, Hl * HD);
    ds_rope(m.q, Mr, Hl, HD, d_pos, nullptr, 1, m.rope_main, false, st);
    m.lin(x, false, D, Mr, y.wkv, m.kvw, false, HD);
    ds_rmsnorm(m.kvw, HD, m.kvw, HD, y.kv_norm, Mr, HD, st);
    ds_rope(m.kvw, Mr, 1, HD, d_pos, nullptr, 1, m.rope_main, false, st);
    k_mtp_attn<<<dim3(Mr, Hl), 128, 0, st>>>(m.q, m.kvw, dring + (size_t)si * nst * DR * HD, d_seq, y.sink, W, Hl, m.o);
    ds_rope(m.o, Mr, Hl, HD, d_pos, nullptr, 1, m.rope_main, true, st);
    for (int gi = 0; gi < OGl; gi++) {
      X3W v = y.wo_a;
      v.tr += v.tr_stride() * gi;
      v.suh += (size_t)gi * v.K;
      v.svh += (size_t)gi * v.N;
      v.E = 1;
      m.lin(m.o + (size_t)gi * (H / OG) * HD, false, Hl * HD, Mr, v, m.oa + (size_t)gi * OL, false, OGl * OL);
    }
    m.lin(m.oa, false, OGl * OL, Mr, y.wo_b, m.att, true, D);
    m.allreduce(m.att, (size_t)Mr * D);
    ds_expand(hs, m.att, mixA, Mr, st);
    // FFN
    ds_hc(hs, Mr, y.hc_fn[1], y.hc_scale[1], y.hc_base[1], mixA, y.ffn_norm, x, mixF, st);
    ds_gemv_f16(x, D, y.gate_w, m.rlog, Mr, E, D, st);
    float* pw = m.wts + (size_t)m.rows_cap * TOPK;
    k_route3<<<nbk((long)Mr * 32, 256), 256, 0, st>>>(m.rlog, y.gate_b, psel, m.wts, Mr);
    k_group3<<<1, E, 0, st>>>(psel, m.wts, P2, m.pair_row, m.pair_e, pw, ppos, m.jobs, m.njobs);
    m.lin(x, false, D, Mr, y.s_w1, m.g, false, Il);
    m.lin(x, false, D, Mr, y.s_w3, m.u, false, Il);
    ds_swiglu(m.g, m.u, nullptr, m.act, Mr, Il, st);
    m.lin(m.act, false, Il, Mr, y.s_w2, m.ffn, true, D);
    if (m.world == 1) ds_round_bf16(m.ffn, (size_t)Mr * D, st);
    auto grouped = [&](const X3W& w, const void* in, int ldin, half* xh, void* out, bool of32, int ldo) {
      x3_had_in(in, false, ldin, P2, w, xh, st, in == x ? m.pair_row : nullptr, m.pair_e);
      int ks = 1;
      if (P2 <= 96) {
        const int ctas = K * cdiv(w.N / 16, 8);
        ks = std::max(1, std::min(96 / std::max(1, ctas) + 1, std::max(1, w.K / 16 / 8)));
      }
      while ((size_t)ks * P2 * w.N > m.part2_elems && ks > 1) ks--;
      ks = x3_mm(xh, w, m.jobs, m.njobs, std::min(E, P2), std::min(64, Mr), m.part2, (size_t)P2 * w.N, ks, st);
      x3_had_out(m.part2, (size_t)P2 * w.N, ks, P2, w, out, of32, ldo, false, st, nullptr, m.pair_e);
    };
    grouped(y.e_w1, x, D, m.xh1, m.g, false, Il);
    grouped(y.e_w3, x, D, m.xh3, m.u, false, Il);
    ds_swiglu(m.g, m.u, pw, m.act, P2, Il, st);
    grouped(y.e_w2, m.act, Il, m.xh1, m.ye, true, D);
    k_comb3<<<nbk((long)Mr * D, 256), 256, 0, st>>>(m.ye, ppos, m.ffn, Mr, m.world == 1);
    m.allreduce(m.ffn, (size_t)Mr * D);
    ds_expand(hs, m.ffn, mixF, Mr, st);
    if (Sq == 1) dump_streams();
  }
  // head: collapse with the last FFN pre, mtp.2.norm, the target's head (this rank's vocabulary half)
  ds_hc(hs, Mr, nullptr, nullptr, nullptr, mixF, norm2, x, nullptr, st);
  lin64(x, D, Mr, m.head, lgt, true, Vl);
  for (int i = 0; i < W; i++) {
    k_mk_part<<<dim3(MK_CH, Sq), MK_T, 0, st>>>(lgt, Vl, m.rank * Vl, W, i, mhead, membed, d_anc, d_drafts, pbest,
                                                reinterpret_cast<int*>(pbest + (size_t)m.max_slots * MK_CH));
    k_mk_fin<<<nbk(Sq, 64), 64, 0, st>>>(pbest, reinterpret_cast<int*>(pbest + (size_t)m.max_slots * MK_CH), gbest, Sq,
                                         m.rank);
    if (m.world > 1 &&
        ncclAllGather(gbest + (size_t)m.rank * Sq * 2, gbest, (size_t)Sq * 2, ncclFloat32, (ncclComm_t)m.nccl, st) !=
            ncclSuccess)
      DIE("dspark: ncclAllGather");
    k_mk_pick<<<nbk(Sq, 64), 64, 0, st>>>(gbest, m.world, Sq, W, i, d_drafts);
  }
  CK(cudaMemcpyAsync(h_drafts, d_drafts, (size_t)Mr * 4, cudaMemcpyDeviceToHost, st));
  CK(cudaStreamSynchronize(st));
  CK(cudaGetLastError());
  if (dump && Sq == 1) {
    // 'D' record: anchor, P, W, D, Vl, nctx; ctx positions [nctx] + taps bf16 [nctx][3][D]; streams after each stage
    // f32 [3][W][4][D]; head input (normed) bf16 [W][D]; logits f32 [W][Vl] (rank 0's half); drafts [W]
    const int P = pos[0], nc = std::min(CTX, P);
    std::vector<int> cp;
    std::vector<uint16_t> ct;
    for (int q = P - nc; q < P; q++) {  // the latest ingest of each position
      int at = -1;
      for (int i = (int)dump_ing_pos.size() - 1; i >= 0 && at < 0; i--)
        if (dump_ing_pos[i] == q) at = i;
      if (at < 0) continue;
      cp.push_back(q);
      ct.insert(ct.end(), dump_ing_taps.begin() + (size_t)at * 3 * D, dump_ing_taps.begin() + (size_t)(at + 1) * 3 * D);
    }
    const int hd[7] = {'D', anc[0], P, W, D, Vl, (int)cp.size()};
    fwrite(hd, 4, 7, dump);
    fwrite(cp.data(), 4, cp.size(), dump);
    fwrite(ct.data(), 2, ct.size(), dump);
    fwrite(dstreams.data(), 4, dstreams.size(), dump);
    std::vector<bf16> xn((size_t)W * D);
    std::vector<float> lg((size_t)W * Vl);
    CK(cudaMemcpy(xn.data(), x, xn.size() * 2, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(lg.data(), lgt, lg.size() * 4, cudaMemcpyDeviceToHost));
    fwrite(xn.data(), 2, xn.size(), dump);
    fwrite(lg.data(), 4, lg.size(), dump);
    fwrite(h_drafts, 4, W, dump);
    fflush(dump);
  }
}
