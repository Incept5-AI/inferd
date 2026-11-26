// GLM-5.3-Flash stepping engine (2026-11-20, branch glm5flash): every layer resident, per-slot caches, ragged steps of
// rows from several sequences (prefill chunks and decode rows together). Used by tools/glm5f_server.mm.
// Caches per slot: KDA state [64][128][128] f32 + conv tail [3][3C] bf16 per linear layer (34 x 4.1 MiB); per MLA
// layer the 512-wide latents, the indexer's normalised keys and pool-gate scores ([cap][128] each) and the pooled
// windows ([cap/4][128]) (11 x 1.6 KiB per token). Correctness first: MLX qmm for every linear, host MoE grouping.
#pragma once
#include "glm5f.h"
#include "core/config.h"
#include "ops/gather.h"
#include "ops/ogq.h"
#include "ops/lmqa_decode.h"  // LatentMqaDecode (refactor P19a; Backend::latent_mqa once the P16 op factory lands)

struct G5Seq { int slot, p0, r0, n; };
struct G5Step { int R, NS, C, H, cap, capP; float eps; };
struct G5Mn { int qlora, kv, cap; float eps; };
struct G5Mh { int N, K, xsh, xsr, osh, osr; };

struct G5Engine {
  Glm5Flash& m;
  Gpu& g;
  int nslot, cap, capP, Rmax;
  std::vector<Glm5Flash::Layer> Ly;
  std::vector<BufRef> kst, ktail, lat, ikc, igc, pools;
  std::vector<BufRef> snk, snt;  // per-slot snapshot of the recurrent state (KDA state + conv tail): prompt-end resume
  // Decode attention (steps < 64 rows) on LatentMqaDecode, built at load (G5_LMQA=1, the default; refactor P19a). lm_bt: the per-slot latent cache [slot][cap][512] as a block table of consecutive blocks.
  std::unique_ptr<ops::LatentMqaDecode> lmqa;
  BufRef lm_bt;
  static constexpr int kLmqaWins = 520;  // list entries per row: the indexer's 512 windows + the partial one (+ pad)
  struct Work { int slot, pos0; const int* toks; int n; };
  int NL;  // layers resident and run (G5_LAYERS=n: the first n, then the head: debug)
  // MoE layers of steps <= 8 rows on kernels/moe/moe_m1.metal (G5_M1=1, the default; refactor P19b): the kernels are
  // compiled for GLM-5.3-Flash's shapes, "g5p" (4-bit shared expert) or "g5j" (8-bit shared expert); nullptr = other
  // shapes or bits (the g5m_* chain).
  const char* m1cfg = nullptr;
  struct M1Args { int R, umax; float scale, rlim, slim; int pad; };  // kernels/moe/moe_m1.metal
  struct M1Comb { int R, D; };
  struct G5bArgs { int R, D, n; float eps, neps; int pad; };  // kernels/model/g5_mhc.metal (P19e)
  // KDA layers of steps <= 8 rows as qmvf (stacked in_proj) -> kda_step -> qmvf (o_proj) (G5_KDA_FUSE=1, the default;
  // refactor P19c). kin[i]: layer i's q|k|v|f_a|g_a|b rows stacked at load (the six QLinears become views into it, so
  // prefill-sized steps read the same bytes); N = 0 where the shapes or bits do not fit kernels/recur/kda_decode.metal.
  std::vector<QLinear> kin;
  struct QmvfArgs { int R, N; };
  struct KdaArgs { int R, NS, PS, pad; float lower, eps; };
  // Stack sibling linears (same K and bits) row-wise into one buffer; the parts become views into it (P19c / P19h).
  QLinear stack_rows(const std::vector<QLinear*>& p) {
    const int bits = p[0]->bits, K = p[0]->K;
    int N = 0;
    for (auto* q : p) N += q->N;
    const size_t rb = (size_t)K * bits / 8, gb = (size_t)K / 64 * 2;
    QLinear w = *p[0];
    w.N = N, w.wq = m.buf(N * rb), w.s = m.buf(N * gb), w.b = m.buf(N * gb);
    for (size_t i = 0, r0 = 0; i < p.size(); r0 += p[i]->N, i++) {
      memcpy(w.wq.ptr<char>() + r0 * rb, p[i]->wq.ptr<char>(), p[i]->N * rb);
      memcpy(w.s.ptr<char>() + r0 * gb, p[i]->s.ptr<char>(), p[i]->N * gb);
      memcpy(w.b.ptr<char>() + r0 * gb, p[i]->b.ptr<char>(), p[i]->N * gb);
      // The originals are dropped; with RESIDENCY=1 the residency set would keep them allocated until released.
      if (!g5_arena && !p[i]->wq.off && !p[i]->s.off && !p[i]->b.off) { g.release(p[i]->wq.buf); g.release(p[i]->s.buf); g.release(p[i]->b.buf); }
      p[i]->wq = w.wq.at(r0 * rb), p[i]->s = w.s.at(r0 * gb), p[i]->b = w.b.at(r0 * gb);
    }
    return w;
  }
  // MLA sibling stacks for steps <= 8 rows (G5_MLA_STACK=1; refactor P19h, TF's x_proj / qr_proj): xa = runs of equal
  // bits over q_a | kv_a | indexer wk | indexer weights_proj (outputs qa, kva, ikr, iwb), qr = q_b | indexer wq_b (qb,
  // iqb; steps with the indexer only). part[i]: the output slot of the run's i-th piece (0 qa, 1 kva, 2 ikr, 3 iwb |
  // 0 qb, 1 iqb).
  struct Stack { QLinear w; int np = 0, part[4] = {0, 0, 0, 0}, bound[4] = {0, 0, 0, 0}; };
  std::vector<std::vector<Stack>> xa_st;
  std::vector<Stack> qr_st;
  void stack_mla(Glm5Flash::Layer& y) {
    QLinear* xa[4] = {&y.q_a.q, &y.kv_a.q, &y.ik.q, &y.iw.q};
    for (auto* q : xa) if (q->K != 4096 || (q->bits != 4 && q->bits != 8) || q->flipped || q->ldk || q->N % 4) return;
    QLinear* qr[2] = {&y.q_b.q, &y.iq.q};
    for (int i = 0; i < 4;) {
      int j = i;
      while (j < 4 && xa[j]->bits == xa[i]->bits) j++;
      Stack st;
      std::vector<QLinear*> p(xa + i, xa + j);
      for (int k = i, n = 0; k < j; k++) { st.part[st.np] = k; n += xa[k]->N; st.bound[st.np++] = n; }
      st.w = stack_rows(p);
      xa_st.back().push_back(st);
      i = j;
    }
    if (qr[0]->K == 1536 && qr[1]->K == 1536 && qr[0]->bits == qr[1]->bits && (qr[0]->bits == 4 || qr[0]->bits == 8) &&
        !qr[0]->flipped && !qr[1]->flipped && !qr[0]->ldk && !qr[1]->ldk && qr[0]->N % 4 == 0 && qr[1]->N % 4 == 0) {
      Stack st;
      st.np = 2, st.part[0] = 0, st.part[1] = 1, st.bound[0] = qr[0]->N, st.bound[1] = qr[0]->N + qr[1]->N;
      st.w = stack_rows({qr[0], qr[1]});
      qr_st.back() = st;
    }
  }
  struct QmvfSegArgs { int R, N, n1, n2, n3, pad; };
  void enc_seg(Enc& e, const Stack& st, const BufRef& x, const BufRef* outs, int R) {
    const int mb = Glm5Flash::rbucket(R);
    int b, gi;
    Glm5Flash::qf_tile(mb, st.w.N <= 8192, b, gi);
    char nm[48], pre[32];
    snprintf(pre, sizeof pre, "qmvf_seg%d_k%d", st.w.bits, st.w.K);
    Glm5Flash::qf_name(nm, sizeof nm, pre, mb, st.w.N <= 8192);
    const int N = st.w.N;
    const QmvfSegArgs a{R, N, st.np > 1 ? st.bound[0] : N, st.np > 2 ? st.bound[1] : N, st.np > 3 ? st.bound[2] : N, 0};
    const BufRef& o0 = outs[st.part[0]];
    e.k(nm).buf(0, x).buf(1, st.w.wq).buf(2, st.w.s).buf(3, st.w.b).buf(4, o0).args(5, a)
        .buf(6, st.np > 1 ? outs[st.part[1]] : o0).buf(7, st.np > 2 ? outs[st.part[2]] : o0)
        .buf(8, st.np > 3 ? outs[st.part[3]] : o0);
    e.groups(S3((N + 3) / 4), S3(64 * gi));
  }
  bool stack_kda(Glm5Flash::Layer& y) {
    QLinear* p[6] = {&y.q.q, &y.k.q, &y.v.q, &y.fa.q, &y.ga.q, &y.b.q};
    const int C = m.Hl * m.Dl, want[6] = {C, C, C, m.Dl, m.Dl, m.Hl}, bits = p[0]->bits, K = p[0]->K;
    if (m.Hl != 64 || m.Dl != 128 || K != m.D || (bits != 4 && bits != 8)) return false;
    if (y.fb.q.bits != y.gb.q.bits || (y.fb.q.bits != 4 && y.fb.q.bits != 8) || y.fb.q.K != 128 || y.gb.q.K != 128 ||
        y.fb.q.N != C || y.gb.q.N != C || y.o.q.K != C || y.o.q.N != m.D || (y.o.q.bits != 4 && y.o.q.bits != 8))
      return false;
    for (int i = 0; i < 6; i++)
      if (p[i]->bits != bits || p[i]->K != K || p[i]->N != want[i] || p[i]->flipped || p[i]->ldk) return false;
    const QLinear w = stack_rows({p[0], p[1], p[2], p[3], p[4], p[5]});
    kin.back() = w;
    return true;
  }

  G5Engine(Glm5Flash& m, int nslot, int cap, int Rmax) : m(m), g(m.g), nslot(nslot), cap(cap), capP(cap / 4), Rmax(Rmax) {
    const int C = m.Hl * m.Dl;
    NL = knob::raw(KN::G5_LAYERS) ? std::min(atoi(knob::raw(KN::G5_LAYERS)), m.L) : m.L;
    m.qa8_reserve(Rmax, std::max({m.inter, m.Hm * m.dv, m.D, 8192}));  // widest K of a dense projection (QA8 scratch)
    for (int i = 0; i < NL; i++) {
      Ly.push_back(m.load_layer(i));
      kin.push_back({});
      xa_st.push_back({});
      qr_st.push_back({});
      if (m.linear[i] && knob::i(KN::G5_KDA_FUSE)) stack_kda(Ly.back());
      if (!m.linear[i] && knob::i(KN::G5_MLA_STACK)) stack_mla(Ly.back());
      if (m.linear[i]) {
        kst.push_back(m.buf((size_t)nslot * m.Hl * 128 * 128 * 4));
        ktail.push_back(m.buf((size_t)nslot * 3 * 3 * C * 2));
        snk.push_back(m.buf((size_t)nslot * m.Hl * 128 * 128 * 4));
        snt.push_back(m.buf((size_t)nslot * 3 * 3 * C * 2));
        lat.push_back({}); ikc.push_back({}); igc.push_back({}); pools.push_back({});
      } else {
        kst.push_back({}); ktail.push_back({}); snk.push_back({}); snt.push_back({});
        lat.push_back(m.buf((size_t)nslot * cap * 512 * 2));
        ikc.push_back(m.buf((size_t)nslot * cap * 128 * 2));
        igc.push_back(m.buf((size_t)nslot * cap * 128 * 2));
        pools.push_back(m.buf((size_t)nslot * capP * 128 * 2));
      }
    }
    if (knob::i(KN::G5_LMQA) && cap % 32 == 0 && m.Hm % 16 == 0 && m.kvlora == 512) {
      ops::LmqaShape ls;
      ls.H = m.Hm, ls.DK = 512, ls.DV = 512, ls.grp = 4, ls.C = 64, ls.scale = 1.f / std::sqrt((float)m.dqk);
      lmqa = std::make_unique<ops::LatentMqaDecode>(g, ls);  // LmqaPolicy::Invariant: the fp32 path at every B
      lm_bt = m.buf((size_t)nslot * (cap / 32) * 4);
      for (int i = 0; i < nslot * (cap / 32); i++) lm_bt.ptr<int>()[i] = i;  // slot s, block b -> s * cap / 32 + b
    }
    if (knob::i(KN::G5_M1) && m.D == 4096 && m.E == 288 && m.topk == 8 && m.moe_inter == 2048)
      for (const auto& y : Ly) {
        if (!y.moe) continue;
        const bool rt4 = y.sw_gate.q.bits == 4 && y.sw_up.q.bits == 4 && y.sw_down.q.bits == 4 &&
                         y.sw_gate.q.N == 2048 && y.sw_gate.q.K == 4096 && y.sw_down.q.N == 4096 && y.sw_down.q.K == 2048;
        const int sb = y.gate.q.bits;
        const bool sh = y.up.q.bits == sb && y.down.q.bits == sb && (sb == 4 || sb == 8) && y.gate.q.N == 2048 &&
                        y.gate.q.K == 4096 && y.down.q.N == 4096 && y.down.q.K == 2048;
        const char* c = rt4 && sh ? (sb == 4 ? "g5p" : "g5j") : nullptr;
        if (!c || (m1cfg && strcmp(m1cfg, c))) { m1cfg = nullptr; break; }  // one config for every MoE layer
        m1cfg = c;
      }
  }
  // A new sequence in this slot: zero its recurrent state and conv tail (attention caches are overwritten by position).
  void reset_slot(int s) {
    const int C = m.Hl * m.Dl;
    for (int i = 0; i < NL; i++)
      if (m.linear[i]) {
        memset(kst[i].ptr<char>() + (size_t)s * m.Hl * 128 * 128 * 4, 0, (size_t)m.Hl * 128 * 128 * 4);
        memset(ktail[i].ptr<char>() + (size_t)s * 3 * 3 * C * 2, 0, (size_t)3 * 3 * C * 2);
      }
  }

  // Snapshot / restore slot s's recurrent state (after step() returns, so the GPU is done with it). Attention caches
  // need no copy: positions past the snapshot are rewritten as the new prompt is fed.
  void snap(int s, bool save) {
    const int C = m.Hl * m.Dl;
    const size_t ks = (size_t)m.Hl * 128 * 128 * 4, ts = (size_t)3 * 3 * C * 2;
    for (int i = 0; i < NL; i++)
      if (m.linear[i]) {
        char *a = kst[i].ptr<char>() + s * ks, *b = snk[i].ptr<char>() + s * ks;
        char *c = ktail[i].ptr<char>() + s * ts, *d = snt[i].ptr<char>() + s * ts;
        if (save) { memcpy(b, a, ks); memcpy(d, c, ts); } else { memcpy(a, b, ks); memcpy(c, d, ts); }
      }
  }

  // MLX's gathered quantized matmul over expert-sorted rows (kernels/moe/mlx_gather.metal; unflipped weights).
  void gqmm(Enc& e, const BufRef& A, const QW& W, const BufRef& C, int R) {
    if (!g.nax) return gqmm_sg(g, e, A, W.q.wq, W.q.s, W.q.b, moffs_, C, R, W.q.N, W.q.K, W.E, W.q.bits);  // M1-M4
    const int bm = R / W.E >= 16 ? 64 : 16;
    char nm[40];
    snprintf(nm, sizeof nm, "mlx_gqmm_b%d_bm%d", W.q.bits, bm);
    e.k(g.pso_fc(nm, {{40, false}, {200, false}, {201, W.q.N % 64 == 0}, {202, W.q.K % 64 == 0}}))
        .buf(0, A).buf(1, W.q.wq).buf(2, W.q.s).buf(3, W.q.b).buf(4, moffs_).buf(5, C).args(6, R).args(7, W.q.N)
        .args(8, W.q.K).args(9, W.E);
    const int tiles = (R + bm - 1) / bm + std::min(W.E, R);
    e.groups(S3((W.q.N + 63) / 64, tiles), S3(bm == 64 ? 128 : 64));
  }
  // G5_MMA_PF=1 (default since 25 Nov, Perf/Exact, identical bits; 0 = opt out): g5s_mla_mma with the key gather
  // software-pipelined (kernels/model/glm5f_mmapf.metal). glm5f_server prints the resolved value at start-up.
  static int& mma_pf() { static int v = knob::i(KN::G5_MMA_PF); return v; }
  // G5_PF_PHASES (default 3 since 25 Nov, 0 = opt out; Perf/Exact; puts prefill-sized steps on the concurrent encoder itself): at prefill-sized steps, independent GEMMs that share an
  // input run in one phase of the concurrent encoder (no barrier between them), so the narrow ones overlap the wide ones.
  // Scheduling only: same kernels, same inputs, disjoint outputs, same bits. Off with QA8 (its scratch is shared).
  static int& pf_phases() { static int v = knob::i(KN::G5_PF_PHASES); return v; }
  // MOE_OGQ (ogq-all, 26 Nov; default 2 here, identical bits): 1 = the routed experts' gate / up / down on omg_gqmm (src/ops/ogq.h),
  // 2 = also gate / up from the token rows in place (no moe_gather). Same bits as mlx_gqmm.
  static int& ogq_level() { static int v = [] { const int v = knob::i(KN::MOE_OGQ, 2); fprintf(stderr, "inferd: MOE_OGQ=%d (%s): %s routed experts %s\n", v, knob::set(KN::MOE_OGQ) ? "set explicitly" : "default", "GLM-5.3-Flash", v == 2 ? "on omg_gqmm, gate/up from the token rows in place" : v == 1 ? "on omg_gqmm" : "on MLX's gathered qmm (off)"); return v; }(); return v; }
  BufRef moffs_;
  // G5_SKIP=a,b,...: leave out named parts of a step (timing only: the logits are garbage). kda, conv, attn, idx,
  // idxtop, experts, shared, bdpart / bdfin (the fused mHC boundary's launches), mmraw (indexer pool gate), router (m1);
  // dense groups at prefill-sized steps (25 Nov): kdaqkv (KDA q / k / v), kdanar (KDA fa / ga / b / fb / gb), kdao (KDA o),
  // mlaproj (q_a / kv_a / ik / q_b / iq / iw), mlahead (the per-head embed_q / unembed_out loops), mlao (MLA o_proj).
  static std::string& skip() { static std::string sk = knob::raw(KN::G5_SKIP) ? std::string(",") + knob::raw(KN::G5_SKIP) + "," : ""; return sk; }
  static bool on(const char* part) {
    const std::string& sk = skip();
    return sk.empty() || sk.find(std::string(",") + part + ",") == std::string::npos;
  }

  // One step: last-row logits (V floats) for every work item.
  // Scratch reused across steps in call order (fresh per-step Metal allocations were not returned to the system,
  // 20 Nov): a buffer is reallocated only when a step needs more than it holds.
  // Two pools: a pipelined step (pick_out) encodes while the previous one still runs, so consecutive pipelined steps
  // alternate pools (the host writes row tables into its scratch); every other step uses pool 0 and waits.
  std::vector<BufRef> pool[2];
  std::vector<size_t> pool_sz[2];
  size_t pool_i = 0;
  size_t pool_logged = 0;
  int pp = 0;
  unsigned npipe = 0;
  // g5s_idx_dec's pools a lane (1, 2 or 4; same bits). Laptop (M5 Max) per layer: 4 at <= 8k pool-rows (16k B=1:
  // 17.6 us vs 24.5 at 2), else 2 (128k B=1: 65 vs 80 at 4; 16k B=8: 55 vs 69). G5_IDX_NPL overrides.
  int idx_dec_npl(int livP, int R) const {
    static const int env = knob::i(KN::G5_IDX_NPL);
    if (env == 1 || env == 2 || env == 4) return env;
    return (long)livP * R <= 8192 ? 4 : 2;
  }
  BufRef last_X;
  // The live step scratch (both pools): bytes and buffers.
  size_t scratch_live(size_t* nb = nullptr) const {
    size_t live = 0, n = 0;
    for (int q = 0; q < 2; q++) for (size_t z : pool_sz[q]) live += z, n += z > 0;
    if (nb) *nb = n;
    return live;
  }
  BufRef sb(size_t bytes) {
    bytes = std::max<size_t>(bytes, 16);
    if (pool_i == pool[pp].size()) { pool[pp].push_back({}); pool_sz[pp].push_back(0); }
    if (pool_sz[pp][pool_i] < bytes) {
      // The replaced buffer leaves the residency set (RESIDENCY=1 keeps every alloc() until release()): without this, each
      // growth leaked the old buffer, and a served B=8 priming (changing step shapes) grew ~5 GiB in 13 s into the guard
      // floor (sb_now2 H3, 22 Nov 21:10). Safe: step() waited for this pool's last user before the first sb() call.
      if (pool[pp][pool_i].buf) g.release(pool[pp][pool_i].buf);
      pool[pp][pool_i] = BufRef(g.alloc(bytes));
      pool_sz[pp][pool_i] = bytes;
      if (knob::raw(KN::ALLOC_LOG_MIB)) {  // the live step scratch (both pools), to size it at load (23 Nov, 256 GB Studio)
        size_t live = 0, nb = 0;
        for (int q = 0; q < 2; q++) for (size_t z : pool_sz[q]) live += z, nb += z > 0;
        if (live - pool_logged >= (256u << 20)) { fprintf(stderr, "sb: live scratch %.2f GiB in %zu buffers (pool %d slot %zu -> %.1f MiB)\n", live / 1073741824.0, nb, pp, pool_i, bytes / 1048576.0); pool_logged = live; }
      }
    }
    return pool[pp][pool_i++];
  }
  // Pipelined decode (refactor P19d, TF's submission shape): step(W, tok_src, pick_out) encodes the whole step into one
  // command buffer, reads each row's token from tok_src (one row per work item, in order) instead of W's host tokens,
  // writes each item's greedy pick (row_argmax: lowest index on ties, as the host's max_element) to pick_out, commits
  // and returns at once (no logits). The caller commits step n + 1 (tok_src = step n's pick_out) before it waits for
  // step n: wait_prev() waits for the step before the last one committed, wait_last() for the last.
  id<MTLCommandBuffer> inflight = nil, inflight_prev = nil;
  static void wait_cb(id<MTLCommandBuffer> cb) {
    if (!cb) return;
    [cb waitUntilCompleted];
    if (cb.error) { fprintf(stderr, "glm5f: GPU error: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
  }
  void wait_prev() { wait_cb(inflight_prev); inflight_prev = nil; }
  void wait_last() { wait_cb(inflight_prev); wait_cb(inflight); inflight_prev = inflight = nil; }
  std::vector<std::vector<float>> step(const std::vector<Work>& W, const BufRef* tok_src = nullptr,
                                       const BufRef* pick_out = nullptr) {
    pool_i = 0;
    pp = pick_out ? (int)(npipe++ & 1) : 0;
    if (!pick_out) wait_last();
    else wait_prev();  // the step two back used this pool
    id<MTLCommandBuffer> pcb = nil;
    std::unique_ptr<Enc> penc;
    if (pick_out) {
      pcb = [g.queue commandBuffer];
      penc = std::make_unique<Enc>(g, pcb, Glm5Flash::conc_enc());
      m.open_enc = penc.get();
    }
    const int NS = (int)W.size(), C = m.Hl * m.Dl, D = m.D, H = m.Hm, kv = m.kvlora, dq = m.dqk, dvh = m.dv;
    int R = 0;
    for (auto& w : W) R += w.n;
    if (R > Rmax) { fprintf(stderr, "glm5f: step of %d rows > %d\n", R, Rmax); exit(1); }
    BufRef tk = sb(R * 4), rs = sb(R * 4), rp = sb(R * 4), sq = sb(NS * sizeof(G5Seq)), last = sb(NS * 4);
    bool any_long = false;
    int maxwin = 1;
    for (int s = 0, r = 0; s < NS; s++) {
      const Work& w = W[s];
      if (w.pos0 + w.n > cap) { fprintf(stderr, "glm5f: context %d > cap %d\n", w.pos0 + w.n, cap); exit(1); }
      sq.ptr<G5Seq>()[s] = {w.slot, w.pos0, r, w.n};
      for (int i = 0; i < w.n; i++, r++) {
        if (!tok_src) tk.ptr<int>()[r] = w.toks[i];
        rs.ptr<int>()[r] = s;
        rp.ptr<int>()[r] = w.pos0 + i;
        any_long |= w.pos0 + i >= 2048;
      }
      last.ptr<int>()[s] = r - 1;
      maxwin = std::max(maxwin, w.n / 4 + 2);
    }
    const G5Step st{R, NS, C, m.Hl, cap, capP, 0};
    BufRef X = sb((size_t)R * 4 * D * 2);
    last_X = X;  // the final streams [R][4][D] bf16 once the step is done (glm5f_test G5_DUMPX)
    BufRef e0 = sb((size_t)R * D * 2), xc = sb((size_t)R * D * 2),
           xn = sb((size_t)R * D * 2), r_ = sb((size_t)R * D * 2), post = sb((size_t)R * 16), comb = sb((size_t)R * 64);
    BufRef qkv = sb((size_t)3 * R * C * 2), conv = sb((size_t)3 * R * C * 2), fa = sb((size_t)R * m.Dl * 2),
           ga = sb((size_t)R * m.Dl * 2), bb = sb((size_t)R * m.Hl * 2), fb = sb((size_t)R * C * 2),
           gbuf = sb((size_t)R * C * 2), gf = sb((size_t)R * C * 4), beta = sb((size_t)R * m.Hl * 4),
           yk = sb((size_t)R * C * 2), yn = sb((size_t)R * C * 2);
    const int FR = Glm5Flash::fastr();  // P20: the decode fast paths take steps of <= FR rows (8, 16 or 32)
    const bool use_kf = R <= FR;  // P19c, for the layers with kin[li].N
    BufRef kP = sb(use_kf ? (size_t)R * (3 * C + 2 * m.Dl + m.Hl) * 2 : 16);
    BufRef qa = sb((size_t)R * m.qlora * 2), qan = sb((size_t)R * m.qlora * 2), qb = sb((size_t)R * H * dq * 2),
           kva = sb((size_t)R * kv * 2), lr = sb((size_t)R * kv * 2), qlat = sb((size_t)H * R * kv * 2),
           olat = sb((size_t)H * R * kv * 2), oh = sb((size_t)H * R * dvh * 2), orows = sb((size_t)R * H * dvh * 2),
           iqb = sb((size_t)R * 4096 * 2), ikr = sb((size_t)R * 128 * 2), ikn = sb((size_t)R * 128 * 2),
           igs = sb((size_t)R * 128 * 2), iwb = sb((size_t)R * 32 * 2),
           isc = sb(any_long ? (size_t)R * capP * 4 : 16), isel = sb(any_long ? (size_t)R * capP : 16);
    // P19i: live pools (grids sized by the step's largest position, not capP) and the multi-launch select's histograms.
    const int nchP = (capP + 1023) / 1024;
    // LatentMqaDecode (decode-sized steps; fixed sizes so the pool keeps its order): key lists, counts, row slots, the
    // plan (bits do not depend on max_keys: extra chunks add exactly 0) and its partials scratch.
    int maxpos = 0;
    for (auto& w : W) maxpos = std::max(maxpos, w.pos0 + w.n - 1);
    const bool use_lmqa = lmqa && R < 64;
    const ops::LmqaPlan lm_plan = use_lmqa ? lmqa->plan(R, std::min(maxpos + 1, 4 * kLmqaWins)) : ops::LmqaPlan{};
    BufRef lm_list = sb(use_lmqa ? (size_t)R * kLmqaWins * 4 : 16), lm_count = sb((size_t)R * 4), lm_rseq = sb((size_t)R * 4),
           lm_scr = sb(use_lmqa ? lm_plan.scratch_bytes : 16);
    static const bool tk_ml_on = knob::i(KN::G5_TOPK_ML) && !knob::present(KN::G5_OLD_ATTN);
    const bool tk_ml = use_lmqa && tk_ml_on;  // P19i: select + key list in g5_tk_hi / lo / emit
    const int livP = std::max(1, std::min((maxpos + 1) / 4, capP)), livCh = (livP + 1023) / 1024;
    static const bool tk_one = knob::i(KN::G5_TOPK_ONE);  // g5_tk_one: no histogram scratch (the slots keep their order)
    BufRef tk_h1 = sb(tk_ml && any_long && !tk_one ? (size_t)R * nchP * 1024 : 16),
           tk_h2 = sb(tk_ml && any_long && !tk_one ? (size_t)R * nchP * 1024 : 16);
    struct { int nch, lstride; } tkargs{nchP, kLmqaWins};
    const int I = std::max(m.inter, m.moe_inter), E = m.E, K = m.topk, MI = m.moe_inter;
    // Decode-sized steps run the routed experts on the GPU (no host sync, each unique expert's weights read once per
    // step); prefill-sized steps group rows by expert on the host (one GEMM per expert).
    const bool gpu_moe = R <= 64 && !knob::present(KN::G5_HOST_MOE);
    if (pick_out && (!gpu_moe || R != NS)) { fprintf(stderr, "glm5f: a pipelined step needs one row per item, <= 64 rows, GPU MoE\n"); exit(1); }
    static const bool host_sorted_off = knob::present(KN::G5_HOST_MOE);
    const bool sorted_moe = !gpu_moe && !host_sorted_off;  // larger steps: GPU expert sort + gathered qmm
    const bool use_m1 = gpu_moe && m1cfg && R <= FR;  // P19b (G5_SKIP's experts / shared / router do not apply)
    BufRef moffs = sb((size_t)m.E * 4 + 16), mperm = sb((size_t)R * m.topk * 4), minv = sb((size_t)R * m.topk * 4);
    moffs_ = moffs;
    // MOE_OGQ (sorted steps only): the tile lists (gate / up, down), their counts and the sorted row -> token row map
    const bool og_any = sorted_moe && ogq_level() > 0;
    BufRef ot0, ot1, oc, orm;  // (not drawn from the pool when off: the default path's scratch layout is unchanged)
    if (og_any) ot0 = sb(ogq_list_bytes(R * m.topk, m.E)), ot1 = sb(ogq_list_bytes(R * m.topk, m.E)), oc = sb(16),
                orm = sb((size_t)R * m.topk * 4);
    BufRef gt = sb((size_t)R * I * 2), up = sb((size_t)R * I * 2), act = sb((size_t)R * I * 2), sh = sb((size_t)R * D * 2),
           acc = sb((size_t)R * D * 4), ridx = sb((size_t)R * K * 4), rw = sb((size_t)R * K * 4),
           xg = sb((size_t)R * K * D * 2), yg = sb((size_t)R * K * D * 2), rows = sb((size_t)R * K * 4),
           wts = sb((size_t)R * K * 4), gg = sb((size_t)R * K * MI * 2), ug = sb((size_t)R * K * MI * 2),
           ag = sb((size_t)R * K * MI * 2), plan = sb(gpu_moe ? std::max<size_t>(1 + 2 * (size_t)R * K + (size_t)R * K * R, (size_t)R * K * 5) * 4 : 16);  // decode-sized steps only (m1_plan4: R * K slots of 1 + MB ints)
    auto rmsnorm = [&](Enc& e, const BufRef& in, const BufRef& w, const BufRef& out, int n, int Dn) {
      G5Args a{n, Dn, 0, 0, Dn, m.eps};
      e.k("g5_rmsnorm").buf(0, in).buf(1, w).buf(2, out).args(3, a);
      e.groups(S3(n), S3(256));
    };
    const bool small = R <= 64;  // decode-sized: the parallel mHC / router / per-head kernels
    BufRef hpart = sb((size_t)R * (R <= FR ? 128 : 16) * 25 * 4), rlog = sb((size_t)R * m.E * 4);
    auto hc_pre = [&](Enc& e, const BufRef& fn, const BufRef& base, const BufRef& sc) {
      G5Args a{R, D, 0, m.sinkhorn, 0, m.eps};
      static const bool hcp_all = !knob::present(KN::G5_HC_OLD);
      if (small || hcp_all) {  // parallel mHC: 16 partial-sum groups per row (the per-row kernel was 4% of prefill)
        e.k("g5_hcp_part").buf(0, X).buf(1, fn).buf(2, hpart).args(3, a);
        e.groups(S3(16, R), S3(256));
        e.k("g5_hcp_fin").buf(0, X).buf(1, hpart).buf(2, base).buf(3, sc).buf(4, xc).buf(5, post).buf(6, comb).args(7, a);
        e.groups(S3(R), S3(256));
        return;
      }
      e.k("g5_hc_pre").buf(0, X).buf(1, fn).buf(2, base).buf(3, sc).buf(4, xc).buf(5, post).buf(6, comb).args(7, a);
      e.groups(S3(R), S3(256));
    };
    auto hc_expand = [&](Enc& e) {
      G5Args a{R, D, 0, 0, 0, 0};
      e.k("g5_hc_expand").buf(0, X).buf(1, r_).buf(2, post).buf(3, comb).args(4, a);
      e.threads(S3(D, R), S3(256));
    };
    // P19e (G5_HC_FUSE=1, steps <= 8 rows): an mHC boundary is g5b_part (the pending expand of the previous branch, in
    // place: 1 = r_, 2 = the MoE combine of yg / sh / rw; then the mix partials) + g5b_fin (mixes, collapse and the next
    // RMSNorm -> xn): 2 launches instead of expand, hcp_part, hcp_fin and rmsnorm.
    static const bool hc_fuse = knob::i(KN::G5_HC_FUSE);
    const bool use_bd = hc_fuse && R <= FR;
    int pend = 0;
    auto boundary = [&](Enc& e, const BufRef& fn, const BufRef& fnh, const BufRef& base, const BufRef& sc, const BufRef& nw) {
      const G5bArgs ba{R, D, m.sinkhorn, m.eps, m.eps, 0};
      char nm[16];
      const bool f1k = D == 4096;  // P19s: g5b_fin1k (1024 threads, same bytes)
      static const bool bd2_on = knob::i(KN::G5_BD2);
      const bool bd2 = f1k && bd2_on;  // P19t: g5b_part2 on 128 threadgroups + g5b_fin1k2 (same bytes)
      snprintf(nm, sizeof nm, "g5b_part%s%d%s", bd2 ? "2" : "", pend, fnh.buf ? "h" : "");  // P19q: bf16 fn when it is exact (same operands)
      if (on("bdpart")) {
        e.k(nm).buf(0, X).buf(1, fnh.buf ? fnh : fn).buf(2, hpart).buf(3, r_).buf(4, yg).buf(5, sh).buf(6, rw).buf(7, post).buf(8, comb)
            .args(9, ba);
        e.groups(S3(bd2 ? 128 : 16, R), S3(bd2 ? 128 : 256));
      }
      static const int bdsk_on = knob::i(KN::G5_BDSK);
      const int bdsk = !bd2 ? 0 : bdsk_on == 2 && !(e.conc && e.autobar) ? 1 : bdsk_on;  // P19u (PROF_KERNELS: serial -> 1)
      if (on("bdfin")) {
        e.k(bdsk == 1 ? "g5b_fin1k4" : bdsk == 2 ? "g5b_fin1k3" : bd2 ? "g5b_fin1k2" : f1k ? "g5b_fin1k" : "g5b_fin").buf(0, X).buf(1, hpart)
            .buf(2, base).buf(3, sc).buf(4, nw).buf(5, xn).buf(6, post).buf(7, comb).args(8, ba);
        e.groups(S3(R, bdsk == 1 ? 2 : 1), S3(f1k ? 1024 : 256));
      }
      if (bdsk == 2 && on("bdsk")) {  // no barrier after it: it overlaps the next dispatch, whose barrier orders it before
        e.autobar = false;            // the next boundary's expand (the only reader of comb) and before hpart is rewritten
        e.k("g5b_sk2").buf(1, hpart).buf(2, base).buf(3, sc).buf(7, comb).args(8, ba);
        e.groups(S3(R), S3(416));
        e.autobar = true;
      }
      pend = 0;
    };
    auto mlp = [&](Enc& e, const Glm5Flash::Layer& y, const BufRef& in, const BufRef& out, int M) {
      const bool ph = pf_phases() && e.conc && M >= 64 && !m.qa8_cap_rows;
      if (ph) e.phases_begin();
      m.mm(e, in, y.gate.q, gt, M);
      m.mm(e, in, y.up.q, up, M);
      if (ph) e.phases_end();
      G5Args a{M, y.gate.q.N, 0, 0, 0, m.limit};
      e.k("g5_swiglu").buf(0, gt).buf(1, up).buf(2, act).args(3, a);
      e.threads(S3(y.gate.q.N, M), S3(256));
      m.mm(e, act, y.down.q, out, M);
    };
    m.prof_label = "embed";
    m.run([&](Enc& e) {
      EmbedArgs ea{D};
      char nm[16];
      snprintf(nm, sizeof nm, "embed%d", m.embed.q.bits);
      e.k(nm).buf(0, tok_src ? *tok_src : tk).buf(1, m.embed.q.wq).buf(2, m.embed.q.s).buf(3, m.embed.q.b).buf(4, e0).args(5, ea);
      e.threads(S3(D, R), S3(256));
      G5Args a{R, D, 0, 0, 0, 0};
      e.k("g5_tile4").buf(0, e0).buf(1, X).args(2, a);
      e.threads(S3(D, R), S3(256));
    });
    m.pf_conc = pf_phases() && R >= 64 && !m.qa8_cap_rows;  // G5_PF_PHASES: a concurrent encoder for prefill-sized steps only
    m.async_runs = gpu_moe;  // no host reads until the head: commit the layers without waiting
    for (int li = 0; li < NL; li++) {
      const Glm5Flash::Layer& y = Ly[li];
      m.prof_label = y.linear ? (y.moe ? "kda+moe-gate" : "kda+mlp") : "mla+moe-gate";
      m.run([&](Enc& e) {
        if (use_bd) boundary(e, y.ahc_fn, y.ahc_fnh, y.ahc_base, y.ahc_scale, y.in_norm);
        else {
          hc_pre(e, y.ahc_fn, y.ahc_base, y.ahc_scale);
          rmsnorm(e, xc, y.in_norm, xn, R, D);
        }
        if (y.linear && use_kf && kin[li].N) {  // P19c: 3 launches
          const QLinear& w = kin[li];
          char nm[48];
          int tgs, thr;
          // row groups (decodek sweep): in_proj 1 up to 2 rows, then 2 rows a group; o_proj one row a simdgroup
          Glm5Flash::qf_pick(nm, sizeof nm, w.bits, w.K, w.N, R, false, tgs, thr);
          const QmvfArgs qa{R, w.N};
          e.k(nm).buf(0, xn).buf(1, w.wq).buf(2, w.s).buf(3, w.b).buf(4, kP).args(5, qa);
          e.groups(S3(tgs), S3(thr));
          snprintf(nm, sizeof nm, "kda_step%d_n16", y.fb.q.bits);
          const KdaArgs ka{R, NS, w.N, 0, m.lower, m.eps};
          e.k(nm).buf(0, kP).buf(1, y.conv_w).buf(2, ktail[li]).buf(3, y.fb.q.wq).buf(4, y.fb.q.s).buf(5, y.fb.q.b)
              .buf(6, y.gb.q.wq).buf(7, y.gb.q.s).buf(8, y.gb.q.b).buf(9, y.A_log).buf(10, y.dt_bias).buf(11, y.onorm)
              .buf(12, kst[li]).buf(13, sq).buf(14, yn).args(15, ka);
          e.groups(S3(m.Hl, NS), S3(32 * 16));
          Glm5Flash::qf_pick(nm, sizeof nm, y.o.q.bits, C, D, R, true, tgs, thr);
          const QmvfArgs oa{R, D};
          e.k(nm).buf(0, yn).buf(1, y.o.q.wq).buf(2, y.o.q.s).buf(3, y.o.q.b).buf(4, r_).args(5, oa);
          e.groups(S3(tgs), S3(thr));
        } else if (y.linear) {
          const bool ph = pf_phases() && e.conc && R >= 64 && !m.qa8_cap_rows;
          if (ph) e.phases_begin();
          if (on("kdanar")) { m.mm(e, xn, y.fa.q, fa, R); m.mm(e, xn, y.ga.q, ga, R); m.mm(e, xn, y.b.q, bb, R); }
          if (on("kdaqkv")) for (int p = 0; p < 3; p++) m.mm(e, xn, (p == 0 ? y.q : p == 1 ? y.k : y.v).q, qkv.at((size_t)p * R * C * 2), R);
          if (ph) e.phases_end();
          // G5_PF_PHASES=2: phase {conv, fb, gb} (conv reads qkv / ktail; fb / gb read fa / ga), then phase {conv_tail
          // (qkv -> ktail), qk_l2 (conv in place), kda_gates (fb, bb -> gf, beta)}: no shared outputs inside a phase.
          const bool ph2 = ph && pf_phases() >= 2;
          if (ph2) e.phases_begin();
          if (on("conv")) {
            e.k("g5s_conv").buf(0, qkv).buf(1, y.conv_w).buf(2, ktail[li]).buf(3, conv).buf(4, rs).buf(5, rp).buf(6, sq).args(7, st);
            e.threads(S3(C, R, 3), S3(256));
          }
          if (ph2 && on("kdanar")) { m.mm(e, fa, y.fb.q, fb, R); m.mm(e, ga, y.gb.q, gbuf, R); }
          if (ph2) { e.phases_end(); e.phases_begin(); }
          e.k("g5s_conv_tail").buf(0, qkv).buf(1, ktail[li]).buf(2, sq).args(3, st);
          e.threads(S3(3 * C, NS), S3(256));
          G5Args ca{R, C, m.Hl, 0, 0, 0};
          e.k("g5_qk_l2").buf(0, conv).args(1, ca);
          e.groups(S3(m.Hl, R, 2), S3(32));
          if (ph && !ph2) e.phases_begin();
          if (!ph2 && on("kdanar")) { m.mm(e, fa, y.fb.q, fb, R); m.mm(e, ga, y.gb.q, gbuf, R); }
          if (ph && !ph2) e.phases_end();
          G5Args ga_{R, C, m.Hl, 0, 0, m.lower};
          e.k("g5_kda_gates").buf(0, fb).buf(1, y.A_log).buf(2, y.dt_bias).buf(3, gf).buf(4, bb).buf(5, beta).args(6, ga_);
          e.threads(S3(C, R), S3(256));
          if (ph2) e.phases_end();
          // value rows per simdgroup: opt-in (G5_KDA_DV=4|8) at the freeze, its gate not yet run; 1 = g5s_kda
          static const int kdv = knob::i(KN::G5_KDA_DV);
          if (on("kda") && kdv > 1 && R > 1) {
            char nm[16];
            snprintf(nm, sizeof nm, "g5s_kda_v%d", kdv);
            e.k(nm).buf(0, conv).buf(1, gf).buf(2, beta).buf(3, yk).buf(4, kst[li]).buf(5, sq).args(6, st);
            e.threads(S3(32, m.Dl / kdv, m.Hl * NS), S3(32, 4, 1));
          } else if (on("kda")) {
            e.k("g5s_kda").buf(0, conv).buf(1, gf).buf(2, beta).buf(3, yk).buf(4, kst[li]).buf(5, sq).args(6, st);
            e.threads(S3(32, m.Dl, m.Hl * NS), S3(32, 4, 1));
          }
          G5Args na{R, C, m.Hl, 0, 0, m.eps};
          e.k("g5_onorm").buf(0, yk).buf(1, gbuf).buf(2, y.onorm).buf(3, yn).args(4, na);
          e.groups(S3(m.Hl, R), S3(32));
          if (on("kdao")) m.mm(e, yn, y.o.q, r_, R);
        } else {
          const bool xs = R <= FR && !xa_st[li].empty(), qs = R <= FR && any_long && qr_st[li].w.N;  // P19h
          if (xs) {
            const BufRef outs[4] = {qa, kva, ikr, iwb};
            for (const Stack& st : xa_st[li]) enc_seg(e, st, xn, outs, R);
          } else if (on("mlaproj")) m.mm(e, xn, y.q_a.q, qa, R);
          static const bool mla_norms = knob::i(KN::G5_MLA_NORMS);
          int W512 = 512, W128 = 128;
          G5Args gm{R, D, 128, 0, 0, 0};
          if (mla_norms && R <= FR) {  // P19k: the norms and the three cache writes in one launch
            if (!xs) { m.mm(e, xn, y.kv_a.q, kva, R); m.mm(e, xn, y.ik.q, ikr, R); }
            static const bool gfuse = knob::i(KN::G5_IGATE_FUSE) && g5_igate_lm(D) && g5_mm_raw_nj(D) == 1;
            if (on("mmraw") && !gfuse) {
              e.k(g5_mm_raw_k(D)).buf(0, xn).buf(1, y.igate).buf(2, igs).args(3, gm);
              e.groups(S3(128 / g5_mm_raw_nj(D), R), S3(32));
            }
            const G5Mn na{m.qlora, kv, cap, m.eps};
            e.k(gfuse ? "g5_mla_norms_g" : "g5_mla_norms").buf(0, qa).buf(1, y.q_a_norm).buf(2, qan).buf(3, kva)
                .buf(4, y.kv_a_norm).buf(5, lat[li]).buf(6, ikr).buf(7, y.ik_w).buf(8, y.ik_b).buf(9, ikc[li])
                .buf(10, gfuse ? xn : igs).buf(11, igc[li]).buf(12, rs).buf(13, rp).buf(14, sq).args(15, na);
            if (gfuse) e.buf(16, y.igate).args(17, D);
            e.groups(S3(R, gfuse ? 19 : 4), S3(256));
            if (qs) {
              const BufRef outs[2] = {qb, iqb};
              enc_seg(e, qr_st[li], qan, outs, R);
            } else if (on("mlaproj")) m.mm(e, qan, y.q_b.q, qb, R);
          } else {
          rmsnorm(e, qa, y.q_a_norm, qan, R, m.qlora);
          if (qs) {
            const BufRef outs[2] = {qb, iqb};
            enc_seg(e, qr_st[li], qan, outs, R);
          } else if (on("mlaproj")) m.mm(e, qan, y.q_b.q, qb, R);
          if (!xs && on("mlaproj")) m.mm(e, xn, y.kv_a.q, kva, R);
          rmsnorm(e, kva, y.kv_a_norm, lr, R, kv);
          e.k("g5s_cache_put").buf(0, lr).buf(1, lat[li]).buf(2, rs).buf(3, rp).buf(4, sq).args(5, st).args(6, W512);
          e.threads(S3(512, R), S3(256));
          // Indexer keys and pool gates are cached for every row (later steps select over them).
          if (!xs && on("mlaproj")) m.mm(e, xn, y.ik.q, ikr, R);
          e.k("g5_layernorm128").buf(0, ikr).buf(1, y.ik_w).buf(2, y.ik_b).buf(3, ikn);
          e.groups(S3(R), S3(32));
          e.k(g5_mm_raw_k(D)).buf(0, xn).buf(1, y.igate).buf(2, igs).args(3, gm);
          e.groups(S3(128 / g5_mm_raw_nj(D), R), S3(32));
          e.k("g5s_cache_put").buf(0, ikn).buf(1, ikc[li]).buf(2, rs).buf(3, rp).buf(4, sq).args(5, st).args(6, W128);
          e.threads(S3(128, R), S3(128));
          e.k("g5s_cache_put").buf(0, igs).buf(1, igc[li]).buf(2, rs).buf(3, rp).buf(4, sq).args(5, st).args(6, W128);
          e.threads(S3(128, R), S3(128));
          }
          e.k("g5s_pool").buf(0, ikc[li]).buf(1, igc[li]).buf(2, y.iape).buf(3, pools[li]).buf(4, sq).args(5, st);
          e.threads(S3(128, maxwin, NS), S3(128));
          if (any_long) {
            if (!qs && on("mlaproj")) m.mm(e, qan, y.iq.q, iqb, R);
            if (!xs && on("mlaproj")) m.mm(e, xn, y.iw.q, iwb, R);
            G5Step ss = st;
            ss.eps = 1.f / std::sqrt(32.f) / std::sqrt(128.f);
            static const bool idx_mma = !knob::present(KN::G5_IDX_SCALAR);
            static const bool idx_dec = knob::i(KN::G5_IDX_DEC);
            if (on("idx") && idx_mma && idx_dec && R < 64) {  // P19i: fallback tiles on g5s_idx_dec (same bits)
              bool any_mma = false;  // g5s_idx_mma's tensor-op tiles: a full 4-row group of one sequence
              for (int g0 = 0; g0 + 4 <= R && !any_mma; g0 += 4) {
                const int* rsv = rs.ptr<int>();
                any_mma = rsv[g0] == rsv[g0 + 1] && rsv[g0] == rsv[g0 + 2] && rsv[g0] == rsv[g0 + 3];
              }
              if (any_mma) {
                e.k("g5s_idx_mma_nofb").buf(0, iqb).buf(1, pools[li]).buf(2, iwb).buf(3, isc).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss);
                e.groups(S3((livP + 31) / 32, (R + 3) / 4), S3(128));
              }
              const int skip = any_mma ? 1 : 0, npl = idx_dec_npl(livP, R);
              char nm[16];
              snprintf(nm, sizeof nm, "g5s_idx_dec%d", npl);
              e.k(nm).buf(0, iqb).buf(1, pools[li]).buf(2, iwb).buf(3, isc).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss).args(8, skip);
              e.groups(S3((livP + 32 * npl - 1) / (32 * npl), R), S3(1024));
            } else if (on("idx") && idx_mma) {  // tensor-op scores: 4 rows x 32 pools a threadgroup
              e.k("g5s_idx_mma").buf(0, iqb).buf(1, pools[li]).buf(2, iwb).buf(3, isc).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss);
              e.groups(S3((capP + 31) / 32, (R + 3) / 4), S3(128));
            } else if (on("idx")) {
              e.k("g5s_idx_score").buf(0, iqb).buf(1, pools[li]).buf(2, iwb).buf(3, isc).buf(4, rs).buf(5, rp).buf(6, sq).args(7, ss);
              e.threads(S3(capP, R), S3(256));
            }
            if (on("idxtop") && tk_ml && tk_one) {  // select + key list for LatentMqaDecode, one launch
              e.k("g5_tk_one").buf(0, isc).buf(1, rs).buf(2, rp).buf(3, sq).args(4, st).args(5, tkargs).buf(6, lm_list)
                  .buf(7, lm_count).buf(8, lm_rseq);
              e.groups(S3(1, R), S3(1024));
            } else if (on("idxtop") && tk_ml) {
              e.k("g5_tk_hi").buf(0, isc).buf(1, tk_h1).buf(2, rp).args(3, st).args(4, tkargs);
              e.groups(S3(livCh, R), S3(256));
              e.k("g5_tk_lo").buf(0, isc).buf(1, tk_h1).buf(2, tk_h2).buf(3, rp).args(4, st).args(5, tkargs);
              e.groups(S3(livCh, R), S3(256));
            } else if (on("idxtop")) {
              static const bool top2 = !knob::present(KN::G5_TOP_BISECT);
              e.k(top2 ? "g5s_idx_top2" : "g5s_idx_top").buf(0, isc).buf(1, isel).buf(2, rp).args(3, st);
              e.groups(S3(R), S3(256));
            }
          }
          if (small) {  // one per-head GEMV kernel instead of H matmul dispatches
            char nm[16];
            snprintf(nm, sizeof nm, "g5_mhqmv%d", y.eq.q.bits);
            G5Mh mp{kv, dq, dq, H * dq, R * kv, kv};
            e.k(nm).buf(0, qb).buf(1, y.eq.q.wq).buf(2, y.eq.q.s).buf(3, y.eq.q.b).buf(4, qlat).args(5, mp);
            e.groups(S3(kv / 8, H, R), S3(256));
          } else if (on("mlahead")) {
            const bool ph = pf_phases() && e.conc && R >= 64 && !m.qa8_cap_rows;
            if (ph) e.phases_begin();
            for (int h = 0; h < H; h++)
              m.mm(e, qb.at((size_t)h * dq * 2), y.eq.at(h), qlat.at((size_t)h * R * kv * 2), R, H * dq);
            if (ph) e.phases_end();
          }
          G5Step sa = st;
          sa.eps = 1.f / std::sqrt((float)dq);
          static const bool old_attn = knob::present(KN::G5_OLD_ATTN);
          if (old_attn) {
            e.k("g5s_mla_attn").buf(0, qlat).buf(1, lat[li]).buf(2, olat).buf(3, isel).buf(4, rs).buf(5, rp).buf(6, sq).args(7, sa);
            e.groups(S3(R, H), S3(256));
          } else {  // MQA-shaped: one simdgroup per head, online softmax, one pass over the key list
            // Default G5_MMA=16 = g5s_mla_mma (~+15% prefill; user 21 Nov): the 20 Nov choice of g5s_mla_mq rested on one
            // low wide-set draw (0.0044); across 11 runs the two kernels are indistinguishable (P0 README). G5_MMA=0
            // selects g5s_mla_mq.
            static const int mma = knob::i(KN::G5_MMA);
            if (on("attn") && mma && R >= 64) {  // prefill-sized steps: one threadgroup per row, all heads, tensor ops
              char nm[24];
              static const bool plo = !knob::on(KN::G5_MMA_P16);  // P hi/lo split (default)
              static const bool lazy = knob::on(KN::G5_MMA_LAZY);  // opt-in (see the kernel)
              snprintf(nm, sizeof nm, "g5s_mla_mma%d%s%s", mma, plo ? "p" : "", plo && lazy ? "l" : "");
              if (mma_pf() && plo && !lazy && (mma == 16 || mma == 8)) snprintf(nm, sizeof nm, "g5s_mla_mma%dp_pf", mma);
              e.k(nm).buf(0, qlat).buf(1, lat[li]).buf(2, olat).buf(3, isel).buf(4, rs).buf(5, rp).buf(6, sq).args(7, sa);
              e.groups(S3(R), S3(mma * 32));
            } else if (on("attn") && use_lmqa) {  // LatentMqaDecode: the same key set as g5s_mla_mq (g5_lmqa_keys)
              const int ls = kLmqaWins;
              if (tk_ml && tk_one && any_long) {
                // g5_tk_one wrote the list at the select (idxtop)
              } else if (tk_ml) {
                e.k("g5_tk_emit").buf(0, isc).buf(1, tk_h1).buf(2, tk_h2).buf(3, rs).buf(4, rp).buf(5, sq).args(6, st)
                    .args(7, tkargs).buf(8, lm_list).buf(9, lm_count).buf(10, lm_rseq);
                e.groups(S3(any_long ? livCh : 1, R), S3(256));
              } else {
                e.k("g5_lmqa_keys").buf(0, isel).buf(1, rs).buf(2, rp).buf(3, sq).args(4, st).buf(5, lm_list)
                    .buf(6, lm_count).buf(7, lm_rseq).args(8, ls);
                e.groups(S3(R), S3(256));
              }
              ops::LmqaIO io;
              io.q = qlat, io.q_rs = kv, io.q_hs = R * kv;
              io.cache_a = lat[li], io.bt_a = lm_bt, io.bs_a = cap / 32;
              io.cache_b = lat[li], io.bt_b = lm_bt, io.bs_b = cap / 32;  // the list part reads cache B's table
              io.list = lm_list, io.count = lm_count, io.list_stride = ls;
              io.row_seq = lm_rseq, io.row_pos = rp;
              io.out = olat, io.o_rs = kv, io.o_hs = R * kv;
              io.scratch = lm_scr;
              lmqa->encode(e, lm_plan, io);
            } else if (on("attn")) {
              e.k("g5s_mla_mq").buf(0, qlat).buf(1, lat[li]).buf(2, olat).buf(3, isel).buf(4, rs).buf(5, rp).buf(6, sq).args(7, sa);
              e.groups(S3(R, H / 8), S3(256));
            }
          }
          if (small) {
            char nm[16];
            snprintf(nm, sizeof nm, "g5_mhqmv%d", y.uo.q.bits);
            // P19k (G5_MLA_NORMS): write [R][H][dvh] rows directly (no g5_heads_to_rows; same values)
            const bool rows = mla_norms && R <= FR;
            G5Mh mp{dvh, kv, R * kv, kv, rows ? dvh : R * dvh, rows ? H * dvh : dvh};
            e.k(nm).buf(0, olat).buf(1, y.uo.q.wq).buf(2, y.uo.q.s).buf(3, y.uo.q.b).buf(4, rows ? orows : oh).args(5, mp);
            e.groups(S3(dvh / 8, H, R), S3(256));
          } else if (on("mlahead")) {
            const bool ph = pf_phases() && e.conc && R >= 64 && !m.qa8_cap_rows;
            if (ph) e.phases_begin();
            for (int h = 0; h < H; h++)
              m.mm(e, olat.at((size_t)h * R * kv * 2), y.uo.at(h), oh.at((size_t)h * R * dvh * 2), R);
            if (ph) e.phases_end();
          }
          if (!(small && mla_norms && R <= FR)) {
            G5Args ta{R, dvh, H, 0, 0, 0};
            e.k("g5_heads_to_rows").buf(0, oh).buf(1, orows).args(2, ta);
            e.threads(S3(dvh, R, H), S3(256));
          }
          if (on("mlao")) m.mm(e, orows, y.o_mla.q, r_, R);
        }
        if (use_bd) {
          pend = 1;
          boundary(e, y.fhc_fn, y.fhc_fnh, y.fhc_base, y.fhc_scale, y.post_norm);
        } else {
          hc_expand(e);
          hc_pre(e, y.fhc_fn, y.fhc_base, y.fhc_scale);
          rmsnorm(e, xc, y.post_norm, xn, R, D);
        }
        if (!y.moe) {
          mlp(e, y, xn, r_, R);
          if (use_bd) pend = 1;
          else hc_expand(e);
        } else if (use_m1) {  // P19b: 3 launches + the combine folded into the mHC expand
          const int mb = Glm5Flash::rbucket(R);
          const M1Args ma{R, std::min(E, R * K), m.scale_r, m.limit, m.limit, 0};
          char nm[48];
          snprintf(nm, sizeof nm, "m1_logits_%s_s2_b%d%s", m1cfg, mb, y.routerh.buf ? "h" : "");  // plan / ctr / rsg: unused here
          if (on("router")) {
            e.k(nm).buf(0, xn).buf(1, y.routerh.buf ? y.routerh : y.router).buf(2, y.router).buf(3, y.router).buf(4, rlog).buf(5, y.ebias)
                .buf(6, plan).buf(7, ridx).buf(8, rw).buf(9, rw).buf(10, plan).args(11, ma);
            e.groups(S3((E + 3) / 4), S3(256));
          }
          // P19l (same bits): G5_M1_ROUTE, rows > 1 route once in m1_route2 (rank form) instead of every gu threadgroup
          // replaying the row's top-k; G5_M1_SHR, one shared-expert slot computes every row.
          static const bool shr_on = knob::i(KN::G5_M1_SHR), rr_on = knob::i(KN::G5_M1_ROUTE);
          const Glm5Flash::Shape& hp = Glm5Flash::shape();  // G5_SHAPE: read shapes of the pick instances (same bits)
          const bool shr = shr_on && R > 1 && R <= 8, rr = (rr_on && R > 1) || hp.rr;  // the _prs / _pks instances: SH 8
          const int nsl = shr ? R * K + 1 : R * (K + 1);
          if (rr) {
            snprintf(nm, sizeof nm, "m1_route2_%s", m1cfg);
            e.k(nm).buf(0, rlog).buf(1, y.ebias).buf(2, ridx).buf(3, rw).buf(4, rw).args(5, ma);
            e.groups(S3(R), S3(256));
          }
          // P21 (G5_M1_UNIQ = members a slot, 2 or 4; same bits): steps of >= G5_M1_UNIQ_MINR rows read each expert once
          // for the rows that picked it (m1_plan4 slots from ridx) instead of once per pick.
          const int uq_mb = hp.uq, uq_minr = hp.uqr;  // (G5_SHAPE's uq / uqr override the knobs: one-process sweeps)
          const bool uq = (uq_mb == 2 || uq_mb == 4) && rr && !shr && R >= uq_minr && R <= 64 && K == 8;
          if (uq) {
            struct { int R, pad; } pa{R, 0};
            snprintf(nm, sizeof nm, "m1_plan4_%s_b%d", m1cfg, uq_mb);
            e.k(nm).buf(0, ridx).buf(1, plan).args(2, pa);
            e.groups(S3(1), S3(512));
          }
          const int gn = shr || uq ? 8 : R == 1 ? hp.gu1_n : hp.gu_n, gr = shr || uq ? 2 : R == 1 ? hp.gu1_r : hp.gu_r, dn_n = shr ? 1 : uq ? hp.dn_n <= 2 ? hp.dn_n : 1 : hp.dn_n,
                    dn_r = shr || uq ? 2 : hp.dn_r;
          snprintf(nm, sizeof nm, "m1_gu_%s_n%d_r%d_b1_p%s%s", m1cfg, gn, gr, rr ? "x" : "r", shr ? "s" : "");  // slots: R x 8 picks, then the shared expert(s)
          if (uq) snprintf(nm, sizeof nm, "m1_gu_%s_n8_r2_b%d_pu", m1cfg, uq_mb);
          else if (!shr && hp.gup) snprintf(nm + strlen(nm), sizeof nm - strlen(nm), "_f%d", hp.gup);
          e.k(nm).buf(0, xn).buf(1, xn).buf(2, y.sw_gate.q.wq).buf(3, y.sw_gate.q.s).buf(4, y.sw_gate.q.b)
              .buf(5, y.sw_up.q.wq).buf(6, y.sw_up.q.s).buf(7, y.sw_up.q.b).buf(8, y.gate.q.wq).buf(9, y.gate.q.s)
              .buf(10, y.gate.q.b).buf(11, y.up.q.wq).buf(12, y.up.q.s).buf(13, y.up.q.b).buf(14, rlog)
              .buf(15, y.ebias).buf(16, plan).buf(17, ridx).buf(18, rw).buf(19, rw).buf(20, ag).buf(21, act).args(22, ma);
          e.groups(S3((MI + gn * gr - 1) / (gn * gr), nsl), S3(32 * gn));
          snprintf(nm, sizeof nm, "m1_dn_%s_n%d_r%d_b1_pk%s", m1cfg, dn_n, dn_r, shr ? "s" : "");
          if (uq) snprintf(nm, sizeof nm, "m1_dn_%s_n%d_r2_b%d_pu", m1cfg, dn_n, uq_mb);
          else if (!shr && hp.dnp) snprintf(nm + strlen(nm), sizeof nm - strlen(nm), "_f%d", hp.dnp);
          e.k(nm).buf(0, ag).buf(1, act).buf(2, y.sw_down.q.wq).buf(3, y.sw_down.q.s).buf(4, y.sw_down.q.b)
              .buf(5, y.down.q.wq).buf(6, y.down.q.s).buf(7, y.down.q.b).buf(8, plan).buf(9, ridx).buf(10, yg)
              .buf(11, sh).args(12, ma);
          e.groups(S3((D + dn_n * dn_r - 1) / (dn_n * dn_r), nsl), S3(32 * dn_n));
          const M1Comb ca{R, D};
          if (use_bd) pend = 2;  // folded into the next boundary (or the expand before the head)
          else e.k("m1_comb_hcx_g5").buf(0, X).buf(1, yg).buf(2, sh).buf(3, rw).buf(4, post).buf(5, comb).args(6, ca);
          if (!use_bd) e.threads(S3(D, R), S3(256));
        } else {
          G5Args ra{R, D, K, E, 0, m.scale_r};
          if (small && E <= 512 && K <= 32) {
            e.k("g5_rlog").buf(0, xn).buf(1, y.router).buf(2, rlog).args(3, ra);
            e.groups(S3((E + 7) / 8, R), S3(256));
            e.k("g5_rsel").buf(0, rlog).buf(1, y.ebias).buf(2, ridx).buf(3, rw).args(4, ra);
            e.groups(S3(R), S3(32));
          } else if (E <= 512 && K <= 32 && !knob::present(KN::G5_ROUTER_OLD)) {  // prefill: tiled logits GEMM + g5_rsel
            e.k("g5_rlog_t").buf(0, xn).buf(1, y.router).buf(2, rlog).args(3, ra);
            e.groups(S3((R + 15) / 16), S3((E + 31) / 32 * 32));
            e.k("g5_rsel").buf(0, rlog).buf(1, y.ebias).buf(2, ridx).buf(3, rw).args(4, ra);
            e.groups(S3(R), S3(32));
          } else {
            e.k("g5_router").buf(0, xn).buf(1, y.router).buf(2, y.ebias).buf(3, ridx).buf(4, rw).args(5, ra);
            e.groups(S3(R), S3(256));
          }
          // G5_PF_PHASES=3: the shared expert runs inside the routed-experts command buffer, beside the expert GEMMs
          const bool sh3 = sorted_moe && on("experts") && pf_phases() >= 3 && e.conc && R >= 64 && !m.qa8_cap_rows;
          if (on("shared") && !sh3) mlp(e, y, xn, sh, R);
          if (gpu_moe) {
            G5Args pa{R, 0, K, E, 0, 0};
            e.k("g5m_plan").buf(0, ridx).buf(1, plan).args(2, pa);
            e.groups(S3(1), S3(256));
            char nm[32];
            snprintf(nm, sizeof nm, "g5m_gu_%d_%d", y.sw_gate.q.bits, y.sw_up.q.bits);
            G5Args ga{R, D, K, MI, 0, m.limit};
            e.k(nm).buf(0, xn).buf(1, plan).buf(2, y.sw_gate.q.wq).buf(3, y.sw_gate.q.s).buf(4, y.sw_gate.q.b)
                .buf(5, y.sw_up.q.wq).buf(6, y.sw_up.q.s).buf(7, y.sw_up.q.b).buf(8, ag).args(9, ga);
            e.groups(S3(MI / 8, R * K), S3(256));
            snprintf(nm, sizeof nm, "g5m_dn_%d", y.sw_down.q.bits);
            G5Args da{R, MI, K, D, 0, 0};
            e.k(nm).buf(0, ag).buf(1, plan).buf(2, y.sw_down.q.wq).buf(3, y.sw_down.q.s).buf(4, y.sw_down.q.b).buf(5, yg).args(6, da);
            e.groups(S3(D / 8, R * K), S3(256));
            G5Args ca{R, D, K, 0, 0, 0};
            e.k("g5m_comb").buf(0, yg).buf(1, rw).buf(2, sh).buf(3, r_).args(4, ca);
            e.threads(S3(D, R), S3(256));
            hc_expand(e);
          }
        }
      });
      if (!y.moe || gpu_moe) continue;
      m.prof_label = "experts";
      if (sorted_moe) {  // GPU: sort rows by expert, MLX's gathered qmm (each expert's weights once per row tile)
        if (on("experts")) m.run([&](Enc& e) {
          const int RK = R * K;
          struct { int R, E; } sa{RK, E};
          e.k("moe_sort").buf(0, ridx).buf(1, moffs).buf(2, mperm).buf(3, minv).args(4, sa);
          e.groups(S3(1), S3(1024));
          struct { int K, div; } ga{D, K};
          // MOE_OGQ (ogq-all, default 0): oMLX's sorted gathered qmm (src/ops/ogq.h) for the three expert GEMMs; 2 =
          // gate / up read the token rows in place (no moe_gather). Tile lists before any phase section.
          const bool og = og_any && ogq_shape_ok(g.nax, y.sw_gate.q.bits, MI, D, E) &&
                          ogq_shape_ok(g.nax, y.sw_up.q.bits, MI, D, E) && ogq_shape_ok(g.nax, y.sw_down.q.bits, D, MI, E);
          const bool og_map = og && ogq_level() >= 2;
          const OgqPlan pgu = ogq_plan(RK, E, D), pdn = ogq_plan(RK, E, MI);
          if (og) {
            ogq_tiles(e, moffs, mperm, ot0, oc, orm, RK, E, pgu.bm, og_map ? K : 0);
            ogq_tiles(e, moffs, mperm, ot1, oc.at(4), orm, RK, E, pdn.bm, 0);
          }
          if (!og_map) {
          e.k("moe_gather").buf(0, xn).buf(1, mperm).buf(2, xg).args(3, ga);
          e.threads(S3(D, RK), S3(256));
          }
          // G5_PF_PHASES=3 (opt-in probe): the shared expert's gate / up, SwiGLU and down each share a phase with the
          // routed experts' (separate scratch: gt / up / act / sh vs gg / ug / ag / yg); same kernels, same bits.
          const bool sh3 = pf_phases() >= 3 && e.conc && R >= 64 && !m.qa8_cap_rows && on("shared");
          if (sh3) e.phases_begin();
          if (og) {
            const BufRef& a = og_map ? xn : xg;
            ogq_gemm(e, pgu, a, y.sw_gate.q.wq, y.sw_gate.q.s, y.sw_gate.q.b, ot0, oc, orm, gg, RK, E, MI, D, og_map);
            ogq_gemm(e, pgu, a, y.sw_up.q.wq, y.sw_up.q.s, y.sw_up.q.b, ot0, oc, orm, ug, RK, E, MI, D, og_map);
          } else {
          gqmm(e, xg, y.sw_gate, gg, RK);
          gqmm(e, xg, y.sw_up, ug, RK);
          }
          if (sh3) { m.mm(e, xn, y.gate.q, gt, R); m.mm(e, xn, y.up.q, up, R); e.phases_end(); e.phases_begin(); }
          G5Args sw{RK, MI, 0, 0, 0, m.limit};
          e.k("g5_swiglu").buf(0, gg).buf(1, ug).buf(2, ag).args(3, sw);
          e.threads(S3(MI, RK), S3(256));
          if (sh3) {
            G5Args a{R, y.gate.q.N, 0, 0, 0, m.limit};
            e.k("g5_swiglu").buf(0, gt).buf(1, up).buf(2, act).args(3, a);
            e.threads(S3(y.gate.q.N, R), S3(256));
            e.phases_end(); e.phases_begin();
          }
          if (og) ogq_gemm(e, pdn, ag, y.sw_down.q.wq, y.sw_down.q.s, y.sw_down.q.b, ot1, oc.at(4), orm, yg, RK, E, D, MI, false);
          else gqmm(e, ag, y.sw_down, yg, RK);
          if (sh3) { m.mm(e, act, y.down.q, sh, R); e.phases_end(); }
          G5Args ca{R, D, K, 0, 0, 0};
          e.k("g5_comb_sorted").buf(0, yg).buf(1, rw).buf(2, minv).buf(3, sh).buf(4, r_).args(5, ca);
          e.threads(S3(D, R), S3(256));
          hc_expand(e);
        });
        continue;
      }
      std::vector<std::vector<std::pair<int, float>>> by(E);
      for (int t = 0; t < R; t++)
        for (int k = 0; k < K; k++) by[ridx.ptr<int>()[t * K + k]].push_back({t, rw.ptr<float>()[t * K + k]});
      m.run([&](Enc& e) {
        G5Args za{0, 0, 0, R * D, 0, 0};
        e.k("g5_zero_f32").buf(0, acc).args(1, za);
        e.threads(S3(R * D), S3(256));
        size_t off = 0;
        for (int x = 0; x < E; x++) {
          const int n = (int)by[x].size();
          if (!n) continue;
          for (int i = 0; i < n; i++) { rows.ptr<int>()[off + i] = by[x][i].first; wts.ptr<float>()[off + i] = by[x][i].second; }
          BufRef rr = rows.at(off * 4), ww = wts.at(off * 4), xx = xg.at(off * D * 2), yy = yg.at(off * D * 2);
          BufRef g1 = gg.at(off * MI * 2), u1 = ug.at(off * MI * 2), a1 = ag.at(off * MI * 2);
          G5Args ga{n, D, 0, 0, 0, 0};
          e.k("g5_gather").buf(0, xn).buf(1, rr).buf(2, xx).args(3, ga);
          e.threads(S3(D, n), S3(256));
          m.mm(e, xx, y.sw_gate.at(x), g1, n);
          m.mm(e, xx, y.sw_up.at(x), u1, n);
          G5Args sa{n, MI, 0, 0, 0, m.limit};
          e.k("g5_swiglu").buf(0, g1).buf(1, u1).buf(2, a1).args(3, sa);
          e.threads(S3(MI, n), S3(256));
          m.mm(e, a1, y.sw_down.at(x), yy, n);
          e.k("g5_scatter").buf(0, yy).buf(1, rr).buf(2, ww).buf(3, acc).args(4, ga);
          e.threads(S3(D, n), S3(256));
          off += n;
        }
        G5Args oa{R, D, 0, 0, 0, 0};
        e.k("g5_moe_out").buf(0, acc).buf(1, sh).buf(2, r_).args(3, oa);
        e.threads(S3(D, R), S3(256));
        hc_expand(e);
      });
    }
    m.async_runs = false;
    if (pend) m.run([&](Enc& e) {  // the last layer's expand (P19e)
      if (pend == 1) hc_expand(e);
      else {
        const M1Comb ca{R, D};
        e.k("m1_comb_hcx_g5").buf(0, X).buf(1, yg).buf(2, sh).buf(3, rw).buf(4, post).buf(5, comb).args(6, ca);
        e.threads(S3(D, R), S3(256));
      }
    });
    m.prof_label = "head";
    BufRef hm = sb((size_t)R * D * 2), hl = sb((size_t)NS * D * 2), hn = sb((size_t)NS * D * 2), lg = sb((size_t)NS * m.V * 2);
    m.run([&](Enc& e) {
      G5Args a{R, D, 0, 0, 0, 0};
      e.k("g5_mean4").buf(0, X).buf(1, hm).args(2, a);
      e.threads(S3(D, R), S3(256));
      int Dd = D;
      e.k("g5s_rows").buf(0, hm).buf(1, last).buf(2, hl).args(3, Dd).args(4, NS);
      e.threads(S3(D, NS), S3(256));
      rmsnorm(e, hl, m.final_norm, hn, NS, D);
      m.mm(e, hn, m.lm_head.q, lg, NS);
      if (pick_out) {
        const int V = m.V;
        e.k("row_argmax").buf(0, lg).buf(1, *pick_out).args(2, V);
        e.groups(S3(NS), S3(1024));
      }
    });
    if (pick_out) {
      m.open_enc = nullptr;
      penc->end();
      [pcb commit];
      inflight_prev = inflight;
      inflight = pcb;
      return {};
    }
    std::vector<std::vector<float>> out(NS, std::vector<float>(m.V));
    for (int s = 0; s < NS; s++)
      for (int i = 0; i < m.V; i++) {
        uint32_t u = (uint32_t)lg.ptr<uint16_t>()[(size_t)s * m.V + i] << 16;
        memcpy(&out[s][i], &u, 4);
      }
    return out;
  }
};
