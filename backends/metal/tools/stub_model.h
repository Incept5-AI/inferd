// A stub backend and model for host tests of the REAL core Scheduler (src/core/scheduler.h, unmodified): no GPU, no
// weights. Moved out of tools/snapgap_test.cc (srvloop S8) so tools/schedloop_test.mm drives the Scheduler on the same stub.
//
// The model keeps each state slot as the list of tokens folded into it (copy_slot copies it, zero_slot clears it,
// encode_step appends a step's rows and checks that the slot was at the step's first position). Each output row's
// logits are one-hot (bf16 1.0 at `predict(token, position)`, every other logit 0), so a greedy request generates
// predict's tokens and a sampled one draws from the row as the Scheduler's host sampler does. predict may set `err`
// (the test checks m.err). on_batch (optional) runs at the start of every set_batch, i.e. once per model step.
#pragma once
#include <functional>
#include <string>
#include <vector>

#include "core/scheduler.h"

struct StubRec final : ops::StepRecorder {
  std::vector<std::function<void()>> ops;
  void run() { for (auto& f : ops) f(); ops.clear(); }
  void end_pass() override {}
  void flush() override { run(); }
  void wait_flushed() override {}
  void submit() override { run(); }
  void wait() override {}
  std::string error() override { return ""; }
  double gpu_ms() const override { return 0; }
  void report_parts(FILE*) const override {}
};
struct StubBackend final : ops::Backend {
  ops::Formats f;
  const char* name() const override { return "stub"; }
  ops::Buffer alloc(size_t, ops::Usage) override { return {}; }
  void release(ops::Buffer&) override {}
  void upload(const ops::Buffer&, size_t, const void*, size_t) override {}
  ops::MemInfo mem() const override { return {}; }
  const ops::Formats& formats() const override { return f; }
  core::DeviceCaps caps() const override { return {}; }
  std::unique_ptr<ops::StepRecorder> begin_step() override { return std::make_unique<StubRec>(); }
};
struct StubHooks final : StepHooks {
  int split() const override { return 0; }
  void set_split(int) override {}
  void set_no_split(bool) override {}
  int ane_rows(int) const override { return 0; }
};

struct StubModel : Model {
  using Predict = std::function<int(int t, int p, std::string& err)>;
  core::Capacity cap;
  core::CacheLayout L;
  StubHooks hk;
  const int vocab;
  Predict predict;
  std::function<void()> on_batch;
  std::vector<std::vector<int>> state;  // per slot: the tokens folded into it
  core::StepHost h;                     // the planned step (copied at set_batch)
  std::vector<uint16_t> logits;
  std::vector<size_t> hot;  // the logits set to 1.0 last step (cleared instead of zeroing rows x vocab every step)
  std::vector<int> pred, out_base, commit, emit;
  std::string err;
  // MID_SNAP=2 (midsnap lane): the stub writes slot dst after `row` of a sequence's rows, mid-step, as Qwen35 does
  bool mid2 = knob::i(KN::MID_SNAP) < 0 || knob::i(KN::MID_SNAP) >= 2;  // -1 auto may resolve to 2
  std::vector<MidSnap> ms;
  uint64_t n_mid = 0;  // mid-step snapshots written
  // t_cap > 0: the model's step capacity (Qwen35::max_tokens). Like Qwen35, mid_snap_ok refuses a larger T, and a step
  // over the capacity, or a point armed in one (Qwen35::fill_mid_snaps aborts there), is recorded in err.
  int t_cap = 0, t_max = 0;
  bool mid_snap_ok(int T, int rows, int row) const override { return mid2 && row >= 3 && row < rows && (!t_cap || T <= t_cap); }
  void set_mid_snaps(const MidSnap* v, int n) override {
    ms.assign(v, v + n);
    if (t_cap && n > 0 && h.T() > t_cap && err.empty())
      err = "mid-step snapshot armed in a step of " + std::to_string(h.T()) + " rows (capacity " + std::to_string(t_cap) + ")";
  }
  StubModel(int slots, int blocks, int max_seqs, int vocab_, Predict predict_) : vocab(vocab_), predict(std::move(predict_)) {
    cap.max_tokens = 4096, cap.max_seqs = max_seqs, cap.n_slots = slots, cap.n_blocks = blocks, cap.max_blocks = 128;
    state.resize(slots);
    core::CacheSpec kv;
    kv.name = "L0.k", kv.pool = 0, kv.row_elems = 8;
    L.specs.push_back(kv);
    core::CacheSpec st;  // recurrent state: the model is not stateless, so resumes need a snapshot slot
    st.kind = core::CacheKind::SlotRecurrent, st.name = "gdn0.ssm", st.per_slot = 64;
    L.specs.push_back(st);
  }
  core::ModelInfo info() const override { core::ModelInfo i; i.family = "qwen35"; i.vocab = vocab; i.hidden = 16; return i; }
  const core::CacheLayout& layout() const override { return L; }
  void block_regions(int, const core::RegionFn&) override {}
  void slot_regions(int, const core::RegionFn&) override {}
  core::DeviceCaps caps() const override { return {}; }
  core::Capacity capacity() const override { return cap; }
  size_t slot_bytes() const override { return L.slot_bytes(); }
  void alloc_kv(int) override {}
  void copy_slot(ops::StepRecorder& r, int src, int dst) override {
    static_cast<StubRec&>(r).ops.push_back([this, src, dst] { state[dst] = state[src]; });
  }
  void zero_slot(ops::StepRecorder& r, int s) override { static_cast<StubRec&>(r).ops.push_back([this, s] { state[s].clear(); }); }
  void copy_page(ops::StepRecorder&, int, int) override {}
  void enable_spec(const std::vector<int>&, int, int) override {}
  void set_verify(bool) override {}
  core::SpecCaps spec_caps() const override { core::SpecCaps c; c.max_out = 1024; return c; }
  // Plan: one output row per sequence (no drafter), whose argmax is predict's next token.
  int set_batch(const core::StepHost& sh) override {
    if (on_batch) on_batch();
    h = sh;
    t_max = std::max(t_max, h.T());
    if (t_cap && h.T() > t_cap && err.empty()) err = "step of " + std::to_string(h.T()) + " rows > capacity " + std::to_string(t_cap);
    ms.clear();
    const int S = h.S(), n_out = (int)h.logit_rows.size();
    if (logits.size() < (size_t)n_out * vocab) logits.resize((size_t)n_out * vocab, 0);
    for (size_t ix : hot) logits[ix] = 0;
    hot.clear();
    pred.assign(n_out, 0), out_base.assign(S, 0), commit.assign(S, 0), emit.assign((size_t)S * kMaxBlock, 0);
    for (int o = 0; o < n_out; o++) {
      const int r = h.logit_rows[o], t = h.tokens[r], p = h.row_pos[r];
      out_base[h.row_seq[r]] = o;
      const int next = predict(t, p, err);
      pred[o] = next;
      logits[(size_t)o * vocab + next] = 0x3F80;  // bf16 1.0; every other logit 0
      hot.push_back((size_t)o * vocab + next);
    }
    return h.T();
  }
  void set_tree(int, int, const Tree&) override {}
  void encode_step(ops::StepRecorder& r, int, int) override {
    static_cast<StubRec&>(r).ops.push_back([this, hh = h, mss = ms] {
      for (int j = 0; j < hh.S(); j++) {
        auto& st = state[hh.seq_slot[j]];
        if ((int)st.size() != hh.seq_ctx0[j] && err.empty())
          err = "slot " + std::to_string(hh.seq_slot[j]) + " holds " + std::to_string(st.size()) + " tokens, step starts at " +
                std::to_string(hh.seq_ctx0[j]);
        int cut = 0, dst = -1;
        for (auto& x : mss) if (x.seq == j) cut = x.row, dst = x.dst;
        if (dst >= 0) {
          if ((cut < 3 || cut >= hh.n(j) || hh.seq_spec[j]) && err.empty()) err = "mid-step snapshot outside its prefill chunk";
          st.insert(st.end(), hh.toks(j), hh.toks(j) + cut);
          state[dst] = st;
          n_mid++;
          st.insert(st.end(), hh.toks(j) + cut, hh.toks(j) + hh.n(j));
        } else {
          st.insert(st.end(), hh.toks(j), hh.toks(j) + hh.n(j));
        }
      }
    });
  }
  core::StepResult result(int T, int S) const override {
    core::StepResult r;
    r.T = T, r.S = S, r.n_out = (int)pred.size(), r.vocab = vocab;
    r.pred = pred.data(), r.out_base = out_base.data(), r.commit = commit.data();
    r.emit = const_cast<int*>(emit.data()), r.logits = logits.data();
    return r;
  }
  StepHooks& hooks() override { return hk; }
};
