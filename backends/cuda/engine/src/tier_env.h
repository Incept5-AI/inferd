// The snapshot tiers' clean-up knobs for the CUDA engine (0.8.3): SNAP_TTL_H, SNAP_PIN_TTL_H, SNAP_FOREIGN_DAYS,
// SNAP_SWEEP_S and SNAP_PIN_MIN, read from the environment into a tier_ttl::Policy (the rules are in the Mac core's
// tier_ttl.h, shared by both backends; the Mac reads the same names through its knob registry).
#pragma once
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include "../../../metal/src/core/tier_ttl.h"

namespace tier_ttl {
inline double env_num(const char* k, double d) {
  const char* v = getenv(k);
  if (!v || !*v) return d;
  char* end = nullptr;
  const double x = strtod(v, &end);
  if (end == v || *end || !std::isfinite(x) || x < 0) {
    fprintf(stderr, "tier: %s=%s is not a number >= 0; using %g\n", k, v, d);
    return d;
  }
  return x;
}
inline Policy policy_from_env() {
  return Policy::make(env_num("SNAP_TTL_H", DEFAULT_TTL_H), env_num("SNAP_PIN_TTL_H", DEFAULT_PIN_TTL_H),
                      env_num("SNAP_FOREIGN_DAYS", DEFAULT_FOREIGN_DAYS), env_num("SNAP_SWEEP_S", DEFAULT_SWEEP_S),
                      (long)env_num("SNAP_PIN_MIN", 0));
}
}  // namespace tier_ttl
