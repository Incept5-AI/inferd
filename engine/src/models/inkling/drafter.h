// What ink_server needs of an Inkling drafter (lane inkdf2, 29 Nov 2026): the checkpoint's DSpark head (dspark.h,
// INK_DSPARK=1) or Inco AI's DFlash2 draft (dflash.h, INK_DFLASH=<dir>). Both hook the target's step (taps + a context
// update after each step's encode) and keep per-slot context that prefix-cache snapshots carry.
#pragma once
#include <vector>

struct InkDrafter {
  virtual ~InkDrafter() = default;
  // One draft per sequence: anchor a[b] at position p[b] (the committed context rows), cache slot sl[b]; out[b] gets k
  // tokens (k <= 7).
  virtual void draft(const std::vector<int>& a, const std::vector<int>& p, const std::vector<int>& sl, int k,
                     std::vector<std::vector<int>>& out) = 0;
  virtual void save_slot(int s, std::vector<char>& out) const = 0;
  virtual void load_slot(int s, const std::vector<char>& in) = 0;
  virtual void reset_slot(int s) = 0;
  virtual const char* name() const = 0;
};
