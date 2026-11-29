// DeepSeek V4.1 (ds_inferd): no drafter yet (DSpark is the development notes's later step). The scheduler's Drafter interface,
// never constructed: server.cu refuses a draft argument for the DS build.
#pragma once
#include <string>
#include <vector>

#include "ds_model.h"

struct Drafter {
  int block = 1, max_ctx = 1 << 30;
  std::vector<int> nd;
  void load(const std::string&, DsModel&, int, int) { DIE("DeepSeek: speculative decoding is not implemented"); }
  void copy_slot(int, int) {}
  void append_context(const int*, const int*, const int*, int) {}
  void draft(const int*, const int*, const int*, int, int*) {}
};
