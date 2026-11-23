#!/bin/zsh
# core_check.sh: the backend-neutral core compiles as plain C++ (refactor P15, PLAN.md §1: "core/ ... CI compiles it
# standalone"). Each src/core/*.h on its own, as C++20 with no Objective-C and no Metal/Foundation include path beyond
# the system's, so a Metal type or header leaking into core/ fails here. Run from engine/ (build.sh runs it).
set -e
cd "$(dirname $0)/.."
fail=0
for h in src/core/*.h; do
  # the CUDA backend's KV page (INFERD_KV_BLOCK=64): core must not assume 32
  if ! printf '#include "%s"\nint main() { return 0; }\n' "$PWD/$h" | clang++ -std=c++20 -DINFERD_KV_BLOCK=64 -x c++ -fsyntax-only -Wall -Werror - 2> /tmp/core_check.$$; then
    echo "core_check: $h does not compile at INFERD_KV_BLOCK=64:"; head -5 /tmp/core_check.$$; fail=1
  fi
  if ! printf '#include "%s"\nint main() { return 0; }\n' "$PWD/$h" | clang++ -std=c++20 -x c++ -fsyntax-only -Wall -Werror - 2> /tmp/core_check.$$; then
    echo "core_check: $h does not compile as plain C++:"; head -5 /tmp/core_check.$$; fail=1
  fi
done
rm -f /tmp/core_check.$$
[[ $fail == 0 ]] && echo "core_check: $(ls src/core/*.h | wc -l | tr -d ' ') core headers compile as plain C++"
exit $fail
