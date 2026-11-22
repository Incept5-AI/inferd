// registry_test: the option-kind rules of the knob registry (src/core/config.h), host-only (refactor C2).
//   1. ActQAT: default 0, no rule (also a static_assert in config.h), and no preset turns it on.
//   2. Approx: the `exact` preset turns every Approx knob off, i.e. it is 0 by default with no rule, or preset_exact
//      sets it to 0, or it only refines a parent Approx knob that exact turns off (kSub below, with the parent named).
//   3. Every preset entry names a registered knob.
// registry_test --print-config: print the knob table as resolved from the environment (no GPU, no model).
// Build: clang++ -std=c++20 -O2 -Isrc tools/registry_test.cc -o build/registry_test (build.sh).
#include <cstdio>
#include <map>
#include <string>
#include "core/config.h"

// Approx knobs that only refine another Approx option and do nothing while it is off (child -> parent).
static const std::map<std::string, std::string> kSub = {
    {"KV4_ROT", "KV4"}, {"FUSE_A8", "W4A8"}, {"ANE_A8", "ANE_UNITS"}, {"ANE_A8D", "ANE_UNITS"},
};

int main(int argc, char** argv) {
  using namespace knob;
  // --print-config: the resolved registry for this process's environment (host-only; gate tests check that an arm's
  // env reaches the engine, refactor C2c).
  if (argc > 1 && std::string(argv[1]) == "--print-config") { print_config(stdout); return 0; }
  int bad = 0, nq = 0, na = 0;
  auto in = [](const std::vector<PresetSet>& p, const std::string& k) -> const char* {
    for (auto& s : p) if (k == s.knob) return s.value;
    return nullptr;
  };
  for (const char* pn : {"exact", "fast", "legacy"})
    for (auto& s : *preset_layer(pn))
      if (find(s.knob) < 0) { printf("FAIL: preset %s sets unregistered %s\n", pn, s.knob); bad++; }
  for (size_t j = 0; j < kN; j++) {
    const Def& d = kDefs[j];
    if (d.opt == Opt::ActQAT) {
      nq++;
      if (d.dflt != 0 || *d.rule) { printf("FAIL: ActQAT %s defaults on (or by a rule)\n", d.name); bad++; }
      for (const char* pn : {"exact", "fast", "legacy"}) {
        const char* v = in(*preset_layer(pn), d.name);
        if (v && atof(v) != 0) { printf("FAIL: preset %s turns ActQAT %s on\n", pn, d.name); bad++; }
      }
    }
    if (d.opt == Opt::Approx) {
      na++;
      const char* v = in(preset_exact(), d.name);
      const bool off = v ? atof(v) == 0 : (d.dflt == 0 && !*d.rule);
      auto sub = kSub.find(d.name);
      const bool parent_off = sub != kSub.end() && in(preset_exact(), sub->second.c_str()) &&
                              atof(in(preset_exact(), sub->second.c_str())) == 0;
      if (!off && !parent_off) { printf("FAIL: Approx %s is not off under `exact`\n", d.name); bad++; }
    }
  }
  printf("registry_test: %zu knobs, %d approx, %d act-qat: %s\n", kN, na, nq, bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
