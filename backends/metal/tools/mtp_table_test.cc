// Host test (mtp-audit 2026-11-28): the MTP drafter's block tables are current when it drafts. The REAL core Scheduler
// (src/core/scheduler.h, unmodified) on a stub model and a stub MtpDrafter: no GPU, no weights.
//
// The bug class (inferd-spark FN cuda milestone 2): a drafter that writes/reads paged KV (the MTP layer's pool) ran
// before the step's block table was uploaded, so a draft chain crossing into a block allocated this step went through
// a stale table entry. A byte gate can miss it (timing). This test checks the ordering and coverage structurally, on
// every drafted step, for every drafted sequence:
//   1. set_batch for this step has run before encode_draft, and encode_step has not (the table the drafter's passes
//      copy from is this step's);
//   2. the DraftSeq's block list is the same vector the step uploaded, with the same contents as at upload time
//      (nothing allocated, freed or preempted between upload and draft);
//   3. every position a draft pass writes (pos - 1 .. pos - 1 + npass - 1) and every verify row (pos .. pos + n - 1)
//      lies inside the uploaded table (a position past it would read a stale entry left in the pass's table row:
//      StepDev::fill writes only the sequence's nb entries);
//   4. it counts drafted sequences whose draft chain reaches a block that was NOT in that sequence's table at its
//      previous step (the Spark stale case), so a pass proves the case was exercised.
// Workload: many greedy requests, prompt lengths 1..300 (so the first decode after admission lands at every offset in a
// 32-token block), shared prefixes (prefix-cache resumes), a small KV pool (preemption), random acceptance 1..n.
//   clang++ -std=c++20 -g -O1 -fsanitize=address,undefined -Isrc tools/mtp_table_test.cc -o build/mtp_table_test
//   build/mtp_table_test            (MTP_K=1..7 swept inside; ~seconds)
#include <cstdio>
#include <cstdlib>
#include <map>
#include <random>
#include <string>
#include <vector>

#include "core/scheduler.h"
#include "core/mtp.h"
#include "stub_model.h"

static int fails = 0, total = 0;
#define CHECK(c, ...) do { total++; if (!(c)) { if (fails++ < 20) { printf("FAIL (line %d): ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } } while (0)

constexpr int kVocab = 4096, kStop = kVocab - 1;
// The target's next token: a deterministic function of (token, position).
static int next_tok(int t, int p) { return 1 + (int)(((unsigned)t * 2654435761u + (unsigned)p * 40503u) % (kVocab - 2)); }

struct MtpModel final : StubModel {
  std::mt19937 rng{1234};
  int batches = 0, steps = 0;
  std::vector<std::vector<int>> up_blocks;  // per sequence of the planned step: its block list at upload (set_batch)
  MtpModel(int slots, int blocks, int max_seqs)
      : StubModel(slots, blocks, max_seqs, kVocab, [](int t, int p, std::string&) { return next_tok(t, p); }) {}
  int set_batch(const core::StepHost& sh) override {
    batches++;
    h = sh;
    ms.clear();  // MID_SNAP=2 (the default since 0.5.3): the step's mid-step points arrive after set_batch (set_mid_snaps)
    const int S = h.S(), n_out = (int)h.logit_rows.size();
    up_blocks.assign(S, {});
    for (int j = 0; j < S; j++) if (h.seq_blocks[j]) up_blocks[j] = *h.seq_blocks[j];
    if (logits.size() < (size_t)n_out * vocab) logits.resize((size_t)n_out * vocab, 0);
    for (size_t ix : hot) logits[ix] = 0;
    hot.clear();
    pred.assign(n_out, 0), out_base.assign(S, 0), commit.assign(S, 0), emit.assign((size_t)S * kMaxBlock, 0);
    int o = 0;
    for (int j = 0; j < S; j++) {
      const int r0 = h.seq_row0[j], n = h.n(j), p0 = h.seq_ctx0[j];
      out_base[j] = o;
      if (h.seq_spec[j]) {  // verify: the target's chain from the staged token; accept a random prefix
        const int c = 1 + (int)(rng() % n);
        commit[j] = c;
        int t = h.tokens[r0];
        for (int k = 0; k < c; k++) emit[(size_t)j * kMaxBlock + k] = t = next_tok(t, p0 + k);
        for (int k = 0; k < n; k++) pred[o++] = 0;
      } else {
        const int r = r0 + n - 1, nx = next_tok(h.tokens[r], h.row_pos[r]);
        pred[o] = nx;
        logits[(size_t)o * vocab + nx] = 0x3F80;
        hot.push_back((size_t)o * vocab + nx);
        o++;
      }
    }
    return h.T();
  }
  void encode_step(ops::StepRecorder& r, int, int) override {
    steps++;
    static_cast<StubRec&>(r).ops.push_back([this, hh = h, cm = commit, em = emit, mss = ms] {
      for (int j = 0; j < hh.S(); j++) {
        auto& st = state[hh.seq_slot[j]];
        if ((int)st.size() != hh.seq_ctx0[j] && err.empty())
          err = "slot " + std::to_string(hh.seq_slot[j]) + " holds " + std::to_string(st.size()) + ", step at " +
                std::to_string(hh.seq_ctx0[j]);
        if (hh.seq_spec[j]) {  // staged token + accepted drafts
          st.push_back(hh.toks(j)[0]);
          for (int k = 0; k + 1 < cm[j]; k++) st.push_back(em[(size_t)j * kMaxBlock + k]);
        } else {  // prefill: a mid-step point (MID_SNAP=2) writes slot dst after `cut` rows, as StubModel / Qwen35 do
          int cut = 0, dst = -1;
          for (auto& x : mss) if (x.seq == j) cut = x.row, dst = x.dst;
          if (dst >= 0) {
            if ((cut < 3 || cut >= hh.n(j)) && err.empty()) err = "mid-step snapshot outside its prefill chunk";
            st.insert(st.end(), hh.toks(j), hh.toks(j) + cut);
            state[dst] = st;
            n_mid++;
            st.insert(st.end(), hh.toks(j) + cut, hh.toks(j) + hh.n(j));
          } else {
            st.insert(st.end(), hh.toks(j), hh.toks(j) + hh.n(j));
          }
        }
      }
    });
  }
};

struct StubMtp final : MtpDrafter {
  MtpModel& m;
  std::vector<int> nxt, d1v;
  std::map<int, std::vector<int>> last_tab;  // per slot: its block list at its previous drafted step
  long drafted = 0, fresh_cross = 0, boundary_cross = 0;
  StubMtp(MtpModel& m, int K) : m(m), nxt(m.cap.max_tokens, 0), d1v(m.cap.n_slots, 0) { block = K + 1; fold = false; }
  int* next_rows() override { return nxt.data(); }
  const int* d1() const override { return d1v.data(); }
  void encode_draft(ops::StepRecorder&, const std::vector<DraftSeq>& ds, int npass, bool) override {
    CHECK(m.batches == m.steps + 1, "encode_draft: set_batch %d / encode_step %d (table not this step's)", m.batches, m.steps);
    for (const DraftSeq& d : ds) {
      int j = -1;
      for (int b = 0; b < m.h.S(); b++) if (m.h.seq_slot[b] == d.slot) j = b;
      CHECK(j >= 0, "encode_draft: slot %d not in the step", d.slot);
      if (j < 0) continue;
      drafted++;
      CHECK(m.h.seq_blocks[j] == d.blocks, "slot %d: draft block list is not the uploaded vector", d.slot);
      CHECK(*d.blocks == m.up_blocks[j], "slot %d: block list changed between upload and draft", d.slot);
      CHECK(m.h.seq_ctx0[j] == d.pos && m.h.seq_row0[j] == d.vrow, "slot %d: pos/vrow mismatch", d.slot);
      // Negative control (MTP_TABLE_NEG=1): judge coverage against the slot's table at its PREVIOUS drafted step, i.e.
      // what a drafter that ran before this step's upload would see (the Spark ordering). Must fail.
      static const bool neg = knob::i(KN::MTP_TABLE_NEG) != 0;
      auto pv = last_tab.find(d.slot);
      if (neg && pv == last_tab.end()) { last_tab[d.slot] = m.up_blocks[j]; continue; }
      const int nb = neg ? (int)pv->second.size() : (int)m.up_blocks[j].size(), n = m.h.n(j);
      const int last_draft = d.pos - 1 + npass - 1, last_row = d.pos + n - 1;
      CHECK(last_draft / KV_BLOCK < nb, "slot %d: draft pass at %d past the table (%d blocks)", d.slot, last_draft, nb);
      CHECK(last_row / KV_BLOCK < nb, "slot %d: verify row %d past the table (%d blocks)", d.slot, last_row, nb);
      CHECK(npass <= n - 1, "slot %d: %d draft passes for %d verify rows", d.slot, npass, n);
      if ((d.pos - 1) / KV_BLOCK != last_draft / KV_BLOCK) boundary_cross++;
      auto it = last_tab.find(d.slot);
      const int blk = last_draft / KV_BLOCK;
      if (it != last_tab.end() && blk < nb && blk >= (int)it->second.size()) fresh_cross++;
      last_tab[d.slot] = m.up_blocks[j];
    }
  }
  void ids_fix(ops::StepRecorder&, const std::vector<std::array<int, 2>>&, int, bool) override {}
  void ids_all(ops::StepRecorder&, int, int) override {}
  void report_ids(const std::vector<IdsRows>&) const override {}
  void encode_context(ops::StepRecorder&, int, int, bool, const std::vector<int>&) override {
    CHECK(m.batches == m.steps, "encode_context before encode_step");
  }
};

static void run(int K, int blocks, int max_running, int nreq, uint32_t seed) {
  MtpModel m(/*slots=*/max_running + 8, blocks, max_running);
  m.rng.seed(seed);
  StubBackend be;
  StubMtp dr(m, K);
  Scheduler sc(m, be, max_running, /*step_tokens=*/256, 16, &dr);
  CHECK(sc.mtp == &dr, "scheduler took the MTP drafter");
  std::mt19937 r(seed);
  std::vector<std::vector<int>> prefixes;
  for (int i = 0; i < 6; i++) {
    std::vector<int> p;
    for (int k = 0, n = 32 * (1 + i); k < n; k++) p.push_back(1 + (int)(r() % (kVocab - 2)));
    prefixes.push_back(p);
  }
  long done = 0;
  sc.emit = [&](const Event& e) { if (e.done) done++; };
  int submitted = 0;
  for (int it = 0; it < 2000000 && (submitted < nreq || !sc.idle()); it++) {
    while (submitted < nreq && (int)sc.waiting.size() < 2) {
      Request q;
      q.id = ++submitted;
      if (r() % 2) q.prompt = prefixes[r() % prefixes.size()];
      for (int k = 0, n = 1 + (int)(r() % 300); k < n; k++) q.prompt.push_back(1 + (int)(r() % (kVocab - 2)));
      q.max_tokens = 16 + (int)(r() % 200);
      q.stop_ids = {kStop};
      sc.submit(q);
    }
    sc.step();
    CHECK(m.err.empty(), "model: %s", m.err.c_str());
    if (!m.err.empty()) break;
    for (auto& s : sc.running)
      CHECK(std::equal(s.tokens.begin(), s.tokens.begin() + s.computed, m.state[s.slot].begin(), m.state[s.slot].end()),
            "running sequence's slot does not hold its computed tokens");
  }
  printf("MTP_K=%d blocks=%d running=%d: %ld requests done, %ld drafted sequence-steps, %ld chains cross a block "
         "boundary, %ld reach a block not in the previous step's table, %llu mid-step snapshots\n", K, blocks, max_running,
         done, dr.drafted, dr.boundary_cross, dr.fresh_cross, (unsigned long long)m.n_mid);
  CHECK(done == nreq, "%ld of %d requests finished", done, nreq);
  CHECK(dr.fresh_cross > 0, "the stale case (a chain into a block allocated this step) was never exercised");
}

int main() {
  setenv("COPY_DRAFT", "0", 1);  // copy chains skip the MTP draft; test the MTP path itself
  // MID_SNAP: the default (auto) resolves to 1 with an MTP drafter; MID_SNAP=2 set explicitly is the opt-in, covered too
  for (const char* ms : {"-1", "2"}) {
    setenv("MID_SNAP", ms, 1);
    for (int K = 1; K <= 7; K++) {
      run(K, /*blocks=*/4096, /*max_running=*/8, 300, 100 + K);
      run(K, /*blocks=*/96, /*max_running=*/8, 200, 200 + K);  // tight pool: preemption, eviction
    }
  }
  unsetenv("MID_SNAP");
  printf("%d checks, %d failed\n", total, fails);
  return fails ? 1 : 0;
}
