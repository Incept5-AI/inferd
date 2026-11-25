// Token files for the test tools: a header "B T", then B x T token ids (whitespace separated).
// IDEAS #103: an unchecked `f >> B >> T` on a bad path left B / T uninitialised and died in std::vector (length_error,
// rc 134) with no message (a driver had passed the output path as the tokens file). These checks print why and return
// false; the caller returns 1. Same form as decode_test check (2016553).
#pragma once
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <vector>

inline bool tok_header(std::ifstream& f, const char* path, int& B, int& T) {
  if (!f) { fprintf(stderr, "cannot read tokens file %s\n", path); return false; }
  B = 0; T = 0;
  if (!(f >> B >> T) || B <= 0 || T <= 0 || (int64_t)B * T > (1 << 28)) {
    fprintf(stderr, "%s: header must be \"B T\" (positive, B * T <= 2^28)\n", path);
    return false;
  }
  return true;
}

inline bool tok_ids(std::ifstream& f, const char* path, std::vector<int>& v) {
  for (auto& x : v)
    if (!(f >> x)) { fprintf(stderr, "%s: fewer token ids than the header \"B T\" says\n", path); return false; }
  return true;
}
