// The runtime's view of an MTP head drafter (refactor P13b; plain C++ since P15): what the scheduler plans and records
// with. The implementation, over the target through spec::LayerRunner and spec::MtpHead, is models/qwen4/mtp.h
// (MtpHeadDrafter); the scheduler includes only this header, so it no longer sees the target's class.
#pragma once
#include <array>
#include <vector>
#include "config.h"
#include "drafter.h"

struct MtpDrafter : spec::Drafter {
  int block = 0;  // verify rows per speculated sequence (staged token + block - 1 drafts): MTP_K + 1
  // Fold (MTP_FOLD, default on): the context pass's row at a sequence's last committed position c - 1 already takes
  // (x_c, target hidden at c - 1), i.e. it IS the next cycle's pass 0 whenever x_c is known on the GPU. The host only
  // uses a fold when the sequence's staged token is the one the GPU assumed (Seq::mtp_fold).
  bool fold = knob::on(KN::MTP_FOLD);
  bool ids_check = knob::on(KN::MTP_IDS_CHECK);
  // Context-copy chains (COPY_DRAFT) verify blocks longer than the MTP block. false: the target's verify rows are only
  // exact up to the MTP block (GLM-5.3: T <= 2 under GLM_ROWS2), so COPY_DRAFT defaults to off unless the user sets it.
  bool copy_ok = true;
  // Above this many decoders a step decodes MTP sequences without drafts (0: no limit). MTP_MAX_DEC, else the drafter's
  // default (GLM-5.3: a 2-row verify costs 1.58x a decode row at 8 sequences, 1.27x at one).
  int max_dec = 0;
  // Above wide_n decoders a cycle verifies at most wide_L rows (wide_n < 0: the scheduler's MTP_WIDE rule, 3 rows).
  int wide_n = -1, wide_L = 3;
  // MTP_CTX_SKIP's auto value: skip the head's context pass in pure decode steps above max_dec (no drafts there).
  bool ctx_skip = false;
  // Host views: [max_tokens] context rows' next tokens (host-filled before the step), and per slot the folded row's
  // argmax (the next cycle's first draft; read after the step).
  virtual int* next_rows() = 0;
  virtual const int* d1() const = 0;

  struct DraftSeq { int slot; const std::vector<int>* blocks; int pos; int staged; int vrow; };
  // Draft npass tokens for each sequence (pos = its committed length c, staged = x_c, vrow = x_c's row in the main
  // batch, whose set_batch has been done) into the target's verify rows vrow + 1 .. vrow + npass.
  virtual void encode_draft(ops::StepRecorder& r, const std::vector<DraftSeq>& ds, int npass, bool folded = false) = 0;
  // The PLE n-gram ids of speculative rows from the drafts; h2[b] = the 2 tokens before main sequence b's first row.
  virtual void ids_fix(ops::StepRecorder& r, const std::vector<std::array<int, 2>>& h2, int maxn, bool any_spec) = 0;
  // MTP_IDS_CHECK: the GPU ids of every row, then (after the step) compared with the host's hash.
  virtual void ids_all(ops::StepRecorder& r, int S, int maxn) = 0;
  struct IdsRows { int r0, p0, n, t2, t1; };
  virtual void report_ids(const std::vector<IdsRows>& seqs) const = 0;
  // After the target step over T rows of S sequences: the head's context pass over every row (and the fold).
  virtual void encode_context(ops::StepRecorder& r, int T, int S, bool any_spec, const std::vector<int>& last_prompt) = 0;

  // spec::Drafter. Its per-slot state is not copied with slot snapshots, as before P13 (the scheduler only took
  // DFlash2's rings); Flash-Next is refused by the SSD tier.
  const char* name() const override { return "MTP"; }
  int max_block() const override { return block; }
  bool autoregressive() const override { return true; }
  const std::vector<int>& capture_layers() const override { static const std::vector<int> none; return none; }
  // Verify outputs for the widest block a sequence may take: context-copy chains (COPY_DRAFT, src/core/copydraft.h)
  // verify up to kMaxBlock rows. Sized for MTP's block, 8 agents on 12-row copy chains (96 output rows) wrote
  // logits past the 64-row buffer and corrupted other sequences' predictions (2026-11-02).
  int verify_block() const override { return knob::on(KN::COPY_DRAFT) ? kMaxBlock : block; }
  MtpDrafter* as_mtp() override { return this; }
};
