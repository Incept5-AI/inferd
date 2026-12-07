// The ragged step, backend-neutral (refactor P9; PLAN.md §2 "Ragged step"): what the runtime asks a model to compute
// (StepHost) and what it reads back (StepResult). Plain C++: no Metal or backend headers.
//
// StepHost keeps the Spark engine's field names (spark/engine/src/step.h in this repository) and adds what the Metal
// engine needs: a block table per sequence, token trees, speculative sampling parameters, multimodal inputs (M-RoPE
// positions and embedding rows) and a per-row `cacheable` flag. A backend uploads it into its device tables (Metal:
// StepDev, src/step_dev.h).
#pragma once
#include <cstdint>
#include <vector>
#include "consts.h"

namespace core {

// Speculative sampling for a verify block (temp > 0: speculative sampling on the device; 0: greedy).
struct Sampling {
  float temp = 0, top_p = 1;
  int top_k = 0;
  uint32_t seed = 0;
};

// Multimodal prompt inputs of a sequence: M-RoPE positions (t, h, w) for positions < mrope_len, then position +
// rope_delta; a row whose ext_idx[position] >= 0 takes embedding row ext_idx from emb (bf16 [*, hidden]) instead of
// its token's.
struct Media {
  const int* mrope = nullptr;
  int mrope_len = 0, rope_delta = 0;
  const uint16_t* emb = nullptr;
  const int* ext_idx = nullptr;
  int ext_len = 0;
};

// One sequence's work in a step: its state slot, KV block list, the position of its first new token, and the new
// tokens (one for decode, a chunk for prefill, a block for verify). The field order is the pre-P9 Qwen35::SeqWork's, so
// aggregate initialisers in the scheduler and the tools stay as they are.
struct SeqStep {
  int slot;
  const std::vector<int>* blocks;
  int pos0;
  const int* tokens;
  int n;
  bool spec = false;  // verify block: logits for every row, state kept until acceptance is known
  bool tree = false;  // spec rows are a token tree (set_tree), not a chain
  float temp = 0, top_p = 1;
  int top_k = 0;
  uint32_t seed = 0;
  const int* mrope = nullptr;
  int mrope_len = 0, rope_delta = 0;
  const uint16_t* emb = nullptr;
  const int* ext_idx = nullptr;
  int ext_len = 0;
  int feed = -1;  // StepHost::seq_feed
};

struct StepHost {
  // Per row.
  std::vector<int> tokens, row_seq, row_pos;
  std::vector<uint8_t> row_cacheable;  // 0: the row's cache entries must not enter the prefix cache (all 1 today)
  // Per sequence. seq_row0 has S + 1 entries (row ranges [seq_row0[s], seq_row0[s + 1])).
  std::vector<int> seq_slot, seq_row0, seq_ctx0, seq_spec, seq_npend;
  std::vector<uint8_t> seq_tree;
  std::vector<const std::vector<int>*> seq_blocks;
  std::vector<Sampling> seq_samp;
  std::vector<Media> seq_media;
  std::vector<int> logit_rows;  // rows whose logits are wanted, in output order
  // The kCtxBefore tokens before each sequence's first row (Flash-Next's PLE n-grams read tok[-1], tok[-2]): [S][2],
  // oldest first; entries before position 0 are 0 (never read). The producer's token pointer has them readable when
  // ctx0 >= 1, 2 (its sequence history); `tokens` holds only this step's rows (2026-11-21: P9a read tok[-1] / tok[-2]
  // from `tokens` itself, i.e. the previous sequence's row, or before the vector for sequence 0: wrong n-gram
  // contexts and run-to-run nondeterminism on Flash-Next).
  static constexpr int kCtxBefore = 2;
  std::vector<int> seq_before;
  // The pick ring (refactor X1, StepPipeline; Model::enable_picks). A model keeps two entries of greedy picks, one
  // int per output row. pick: the entry (0 / 1) this step writes: the host's greedy rule (the first maximum) for
  // every output row, on the device; -1: none. seq_feed[s] >= 0: the first row of sequence s takes its token from the
  // OTHER entry (the previous step's picks) at that output row, on the device; `tokens` then holds the same token
  // when the host has read it, or a placeholder the backend must not use (lookahead).
  int pick = -1;
  std::vector<int> seq_feed;
  // Lookahead (X1 stage 3; Model::enable_lookahead): a step may be recorded and submitted while the previous one still
  // runs. stage: the host staging set (0 / 1) the backend uploads this step's inputs into; two steps in flight
  // together never share one. blind: the fed rows' entries in `tokens` are placeholders (the host has not read the
  // previous step's picks): everything the backend derives from those tokens must be derived on the device.
  int stage = 0;
  bool blind = false;

  int S() const { return (int)seq_slot.size(); }
  int T() const { return (int)tokens.size(); }
  int n(int s) const { return seq_row0[s + 1] - seq_row0[s]; }
  const int* toks(int s) const { return tokens.data() + seq_row0[s]; }
  const int* before(int s) const { return seq_before.data() + (size_t)s * kCtxBefore; }
  // Sequence s's kCtxBefore preceding tokens then its rows, contiguous: out.data() + kCtxBefore is a token pointer
  // with tok[-1], tok[-2] readable (Flash-Next's NGram::ids; tools/stephost_test.mm checks it against the histories).
  void context(int s, std::vector<int>& out) const {
    out.assign(before(s), before(s) + kCtxBefore);
    out.insert(out.end(), toks(s), toks(s) + n(s));
  }

  void clear() {
    tokens.clear(); row_seq.clear(); row_pos.clear(); row_cacheable.clear();
    seq_slot.clear(); seq_row0.clear(); seq_ctx0.clear(); seq_spec.clear(); seq_npend.clear();
    seq_tree.clear(); seq_blocks.clear(); seq_samp.clear(); seq_media.clear(); logit_rows.clear(); seq_before.clear();
    pick = -1;
    seq_feed.clear();
    stage = 0;
    blind = false;
  }
  // Spark's form: tokens at positions ctx0.., want_logits 0 none, 1 last row, 2 all rows; spec: a verify block;
  // npend: accepted rows of this slot's last verify still to fold (deferred-fold backends; 0 on Metal).
  void add(int slot, int ctx0, const int* toks, int n, int want_logits, int spec = 0, int npend = 0,
           const std::vector<int>* blocks = nullptr) {
    const int s = S();
    if (seq_row0.empty()) seq_row0.push_back(0);
    const int r0 = T();
    for (int i = 0; i < n; i++) {
      tokens.push_back(toks[i]);
      row_seq.push_back(s);
      row_pos.push_back(ctx0 + i);
      row_cacheable.push_back(1);
      if (want_logits == 2 || (want_logits == 1 && i == n - 1)) logit_rows.push_back(r0 + i);
    }
    for (int k = kCtxBefore; k >= 1; k--) seq_before.push_back(ctx0 >= k ? toks[-k] : 0);
    seq_slot.push_back(slot);
    seq_ctx0.push_back(ctx0);
    seq_spec.push_back(spec);
    seq_npend.push_back(npend);
    seq_row0.push_back(T());
    seq_tree.push_back(0);
    seq_blocks.push_back(blocks);
    seq_samp.push_back({});
    seq_media.push_back({});
    seq_feed.push_back(-1);
  }
  // The Metal scheduler's form: a verify block wants logits for every row, anything else for its last row.
  void add(const SeqStep& w) {
    add(w.slot, w.pos0, w.tokens, w.n, w.spec ? 2 : 1, w.spec, 0, w.blocks);
    seq_tree.back() = w.tree;
    seq_samp.back() = {w.temp, w.top_p, w.top_k, w.seed};
    seq_media.back() = {w.mrope, w.mrope_len, w.rope_delta, w.emb, w.ext_idx, w.ext_len};
    seq_feed.back() = w.feed;
  }
  void assign(const std::vector<SeqStep>& w) {
    clear();
    for (const SeqStep& s : w) add(s);
  }
  static StepHost of(const std::vector<SeqStep>& w) {  // the tools' one-off steps
    StepHost h;
    h.assign(w);
    return h;
  }
};

// What a step leaves for the host, per sequence j of the StepHost (views into backend memory, valid until the next
// step). Verify blocks: commit[j] accepted rows, their tokens emit[j * emit_stride ..]; vhost[j] >= 0 names a verify row
// the host must sample from the full logits (top_k off), writing emit. Other sequences: pred[out_base[j]] (argmax of
// their last row) and logits rows from out_base[j].
struct StepResult {
  int T = 0, S = 0, n_out = 0, vocab = 0, emit_stride = kMaxBlock;
  const int* commit = nullptr;
  int* emit = nullptr;
  const int* pred = nullptr;
  const int* vhost = nullptr;
  const int* out_base = nullptr;
  const uint16_t* logits = nullptr;  // bf16 [n_out][vocab]
  const int* tokens = nullptr;       // the step's row tokens [T], verify rows holding the drafts they verified
  const int* path = nullptr;         // token trees: per sequence j the accepted nodes' rows [j * kMaxBlock ..]
  const int* pick = nullptr;         // StepHost::pick >= 0: the greedy pick of every output row [n_out]
  const uint16_t* row_logits(int out) const { return logits + (size_t)out * vocab; }
};

}  // namespace core
