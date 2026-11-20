// Speculative decoding, the backend-neutral part (refactor P13; 01-model-runtime.md §3, PLAN.md P13). Plain C++.
//
// - SpecSizing: the one source of verify-row sizing (CLAUDE.md "verify-row sizing"). The server resolves it once and
//   hands the same rows to the drafter (its block scratch) and to Model::enable_spec (logits, GDN tapes); the model
//   checks every planned step against it (check(): abort with the cap in the message, never a silent overrun).
// - DrafterSlots: a drafter's per-slot state as the SSD tier sees it (bytes and regions per slot).
#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include "config.h"
#include "consts.h"

namespace core {

struct SpecSizing {
  int rows = 0;  // verify rows a step may carry; 0: unsized (enable_spec then uses max_seqs x kMaxBlock)

  // The most verify rows the scheduler's block policy (and token trees) can plan in one step for up to max_seqs
  // decoders with a drafter of widest block `block`, counted at the drafter attention's row instance (5/8/12/16).
  // 16 sequences need 128 rows (16 x 8: the tuner may pick 8 for a fleet), not 16 x 16. SPEC_BLOCKS overrides the
  // policy, so then every sequence at the widest block. (Scheduler::spec_rows_cap before P13, moved unchanged.)
  static int cap(int max_seqs, int block) {
    if (knob::raw(KN::SPEC_BLOCKS) && *knob::raw(KN::SPEC_BLOCKS)) return max_seqs * kMaxBlock;
    // Launch knobs that size the verify scratch are range-checked (Codex review 2026-11-03, R03).
    const int wide = (int)knob::strict(KN::SPEC_WIDE_ROWS);
    auto inst = [](int L) { return L <= 5 ? 5 : L <= 8 ? 8 : L <= 12 ? 12 : 16; };
    int cap = 0;
    for (int n = 1; n <= max_seqs; n++) {
      int L = block;
      while (L > 8 && n * L > wide) L = L > 12 ? 12 : 8;
      cap = std::max(cap, n * inst(L));
    }
    const int tn = (int)knob::strict(KN::TREE);
    const int ts = std::min(max_seqs, (int)knob::strict(KN::TREE_SEQS));
    if (tn > 1) cap = std::max(cap, ts * std::max(tn, inst(block)));
    return std::min(cap, max_seqs * kMaxBlock);
  }
  // The server's sizing for a block drafter: SPEC_ROWS overrides (0 = the old sizing, every sequence at block 16 and
  // tapes for every step row), else cap(max_running, the drafter's widest block).
  static SpecSizing for_server(int max_running, int block) {
    SpecSizing s;
    s.rows = knob::raw(KN::SPEC_ROWS) ? (int)knob::strict(KN::SPEC_ROWS, 0, 0, max_running * kMaxBlock)
                                      : cap(max_running, block);
    return s;
  }
  // A step plans `planned` verify rows; the scratch was sized for `rows` (0: unsized, nothing to check).
  static void check(int planned, int rows, const char* where) {
    if (rows > 0 && planned > rows) {
      fprintf(stderr, "%s: %d verify rows planned > %d sized (SpecSizing: raise the cap for this block policy)\n", where,
              planned, rows);
      abort();
    }
  }
};

// A drafter's per-slot state for the SSD tier: one slot's bytes, and its regions in file order f(ptr, bytes).
// Default: none (a drafter whose state lives only in the model's caches).
struct DrafterSlots {
  virtual ~DrafterSlots() = default;
  virtual size_t slot_state_bytes() const { return 0; }
  virtual void slot_regions(int slot, const std::function<void(char*, size_t)>& f) { (void)slot, (void)f; }
};

}  // namespace core
