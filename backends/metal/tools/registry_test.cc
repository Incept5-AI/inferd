// registry_test: the option-kind rules of the knob registry (src/core/config.h), host-only (refactor C2).
//   1. ActQAT: default 0, no rule (also a static_assert in config.h), and no preset turns it on.
//   2. Approx: the `exact` preset turns every Approx knob off, i.e. it is 0 by default with no rule, or preset_exact
//      sets it to 0, or it only refines a parent Approx knob that exact turns off (kSub below, with the parent named).
//   3. Every preset entry names a registered knob.
//   4. (Q1, 28 Nov) `fast` differs from `exact` only in the reviewed knobs (kFastDiff below): a new difference between
//      the two presets is a decision, so it must be added here on purpose (the user: keep exact and fast from
//      diverging). Every preset value lies in its knob's registered range.
// registry_test --knobs: the knob table (class, landing class, models, default, per-preset values), as `--knobs` on a
//   binary prints it. registry_test --markdown: docs/KNOBS.md (tools/knob_lint.py checks that the file is current).
// registry_test --print-config: print the knob table as resolved from the environment (no GPU, no model).
// Build: clang++ -std=c++20 -O2 -Isrc tools/registry_test.cc -o build/registry_test (build.sh).
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include "core/config.h"

// Approx knobs that only refine another Approx option and do nothing while it is off (child -> parent).
// The knobs in which `fast` may differ from `exact` (21 Nov decision: KV8 and ATTN_IQ, the options with no
// measurable cost; Inkling's 8-bit head, INK_W8=2, D10 pass at ~0 cost). Anything else is a test failure.
static const std::set<std::string> kFastDiff = {"KV8", "ATTN_IQ", "INK_W8", "DS_REPLAY",
                                                   "QA8_W8"};  // DS_REPLAY: results/ds-replay-2026-11-28; QA8_W8 (Qwen4-35B-A3B only): pf082m D15 (formal D10 PASS), coordinator 21 Dec

static const std::map<std::string, std::string> kSub = {
    {"KV4_ROT", "KV4"}, {"FUSE_A8", "W4A8"}, {"ANE_A8", "ANE_UNITS"}, {"ANE_A8D", "ANE_UNITS"},
};

int main(int argc, char** argv) {
  using namespace knob;
  // --print-config: the resolved registry for this process's environment (host-only; gate tests check that an arm's
  // env reaches the engine, refactor C2c).
  if (argc > 1 && std::string(argv[1]) == "--print-config") { print_config(stdout); return 0; }
  if (argc > 1 && std::string(argv[1]) == "--knobs") { print_knobs(stdout); return 0; }
  if (argc > 1 && std::string(argv[1]) == "--markdown") { print_markdown(stdout); return 0; }
  int bad = 0, nq = 0, na = 0;
  auto in = [](const std::vector<PresetSet>& p, const std::string& k) -> const char* {
    for (auto& s : p) if (k == s.knob) return s.value;
    return nullptr;
  };
  for (const char* pn : {"exact", "fast", "legacy", "ane"})
    for (auto& s : *preset_layer(pn))
      if (find(s.knob) < 0) { printf("FAIL: preset %s sets unregistered %s\n", pn, s.knob); bad++; }
  int nfd = 0;
  for (size_t j = 0; j < kN; j++) {
    const Def& d = kDefs[j];
    if (preset_value(j, "fast") != preset_value(j, "exact")) {
      nfd++;
      if (!kFastDiff.count(d.name)) {
        printf("FAIL: `fast` differs from `exact` in %s (%s vs %s): not in the reviewed list (kFastDiff)\n", d.name,
               preset_value(j, "fast").c_str(), preset_value(j, "exact").c_str());
        bad++;
      }
    }
    for (const char* pn : {"exact", "fast", "legacy", "ane"})
      for (auto& s : *preset_layer(pn)) {
        if (d.name != std::string(s.knob) || d.parse == Parse::Str) continue;
        const double x = atof(s.value);
        if (x < d.lo || x > d.hi) { printf("FAIL: preset %s sets %s=%s outside its range\n", pn, s.knob, s.value); bad++; }
      }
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
  printf("registry_test: %zu knobs, %d approx, %d act-qat, fast differs from exact in %d (reviewed: %zu): %s\n", kN, na,
         nq, nfd, kFastDiff.size(), bad ? "FAIL" : "ok");
  return bad ? 1 : 0;
}
