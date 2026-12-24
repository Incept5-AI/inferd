// Sampler (2026-11-25): vLLM's sampling parameters on the GPU, for every model (27B, Flash-Next, Inkling, DeepSeek).
//
// Runs after Model::forward on the logit rows of requests that are not plain greedy and overwrites their entries of
// d_argmax, so everything downstream (the scheduler's accept loop, the drafters, the end snapshots) is unchanged.
// Per row, in vLLM v1's order: logit_bias and min_tokens (stop ids banned) -> repetition / frequency / presence
// penalties -> temperature (< 1e-5: greedy over the processed logits) -> min_p -> top_k -> top_p -> sample.
//
// Speculative rows stay lossless: a verify row carries the draft token d proposed for it. The drafters are
// deterministic (q = one-hot), so d is accepted with probability p(d) under the row's processed distribution, and on
// rejection the row's token is drawn from p with d removed (the residual max(p - q, 0) renormalized). The row's output
// is d when accepted and never d otherwise, so the scheduler's greedy prefix match (draft == output) is the accept rule.
// Penalties on row j of a verify block count drafts 0..j-1 as generated (as vLLM does for spec tokens).
//
// Sampled drafts (2026-11-26, SPEC_Q): a drafter may sample its draft d from its own processed distribution q (stored
// per drafted row: SAMPLE_QK candidate ids + probabilities, SampleRow.qrow). The verify row then accepts d with
// probability min(1, p(d) / q(d)) and on rejection draws from the residual max(p - q, 0) renormalized (d excluded: it is
// zero there whenever a rejection is possible). That is standard speculative sampling: the committed token follows p
// exactly, and acceptance is sum min(p, q) instead of p(d) for a fixed d. A deterministic draft is the case q = one-hot.
// The output is still d iff accepted, so nothing downstream changes.
//
// Randomness: Philox4x32-10 keyed by the request's seed, counter = (token id, predicted position, stream), so a seeded
// request draws the same numbers at the same position whatever the batch. Selection of the top_k / top_p threshold is
// an exact three-level radix select over the float bits of p (ties at the threshold are kept, as in vLLM).
#pragma once
#include <cstdint>
#include <vector>

#include "common.h"

constexpr int SAMPLE_QK = 16;  // candidates of a sampled draft's distribution q

// A drafted sequence's sampling parameters (temp 0: draft greedily, as before). Draft j of a block predicts position
// pos + 1 + j, where pos is the bonus token's position (Philox counter as the verify row's, stream 2).
// A request seed -> the sampler's Philox key (k0, k1). An explicit "seed" (server.cu: the JSON number's integer value)
// and an unseeded request's generated seed (Scheduler::submit, 0.8.2: random per server process, below 2^53 so the
// logged value sent back as "seed" replays the request) take the same path, so a logged seed reproduces exactly.
inline void seed_key(uint64_t seed, uint32_t& k0, uint32_t& k1) {
  const uint64_t k = seed * 0x9E3779B97F4A7C15ULL + 0x632BE59BD9B4E019ULL;
  k0 = (uint32_t)k | 1u, k1 = (uint32_t)(k >> 32);
}

struct DraftSamp {
  float temp = 0, top_p = 1;
  int top_k = 0;
  uint32_t k0 = 0, k1 = 0, pos = 0;
};

struct SampleRow {
  int lrow = 0;            // logit row (output order of the step)
  int slot = -1;           // penalty state slot, -1: no penalties
  int draft = -1;          // draft token verified at this row, -1: none
  int fix0 = 0, nfix = 0;  // this row's entries in the fix list (sorted by token)
  int top_k = 0, vlim = 0; // top_k 0: off; vlim: tokens >= vlim are never sampled
  int qrow = -1;           // row of the draft-distribution table (run's qid / qp), -1: the draft is deterministic
  float temp = 0, top_p = 1, min_p = 0, rep = 1, pres = 0, freq = 0;
  uint32_t k0 = 0, k1 = 0, pos = 0;  // Philox key (seed) and the predicted position
};

struct SampleFix {  // a token with a per-row adjustment
  int tok = 0;
  float bias = 0;  // logit_bias
  int extra = 0;   // drafts earlier in the block counted as generated (penalties)
  int ban = 0;     // min_tokens: a stop id not allowed yet
};

class Sampler {
 public:
  void init(int max_slots, int V, cudaStream_t st);
  // A request with penalties took this slot: clear its counts, mark its prompt tokens (repetition_penalty).
  void reset_slot(int slot, const int* prompt, int n);
  // Generated tokens of a penalized request (applied on the stream before the next run).
  void add(int slot, int tok) { pend_.push_back(slot), pend_.push_back(tok); }
  // Sample rows; logits [*][ld] (bf16, or fp32 when f32), writes out[row.lrow].
  // Sampled drafts from a drafter's logits rows (Flash-Next MTP head): for each row with dst[row] >= 0 and
  // sp[row].temp > 0, the top SAMPLE_QK logits (of the first V) are processed as the request's sampler would, a draft
  // is drawn (position sp[row].pos + 1) and written to am[row], and q to qid / qp row dst[row]. Device arrays.
  static void draft_sample(const bf16* logits, int ld, int V, int M, const DraftSamp* sp, const int* dst, int* am,
                           int* qid, float* qp, cudaStream_t st);
  // qid / qp: [*][SAMPLE_QK] draft distributions (device), read for rows with qrow >= 0.
  void run(const void* logits, bool f32, int ld, const std::vector<SampleRow>& rows, const std::vector<SampleFix>& fix,
           int* d_out, const int* qid = nullptr, const float* qp = nullptr);

 private:
  int max_slots_ = 0, V_ = 0, W_ = 0;  // W: 32-bit words per prompt bitmask
  cudaStream_t st_ = nullptr;
  uint32_t* cnt_ = nullptr;   // [max_slots][V] generated-token counts
  uint32_t* bits_ = nullptr;  // [max_slots][W] prompt token bitmask
  std::vector<int> pend_;     // (slot, token) pairs not yet applied
  // pinned staging + device copies of the per-step tables (the scheduler synchronizes every step)
  SampleRow* h_rows_ = nullptr; SampleRow* d_rows_ = nullptr; int cap_rows_ = 0;
  SampleFix* h_fix_ = nullptr; SampleFix* d_fix_ = nullptr; int cap_fix_ = 0;
  int* h_pend_ = nullptr; int* d_pend_ = nullptr; int cap_pend_ = 0;
  int* d_prompt_ = nullptr; int cap_prompt_ = 0;
  void ensure_state();
};
