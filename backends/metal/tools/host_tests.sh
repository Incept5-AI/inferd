#!/bin/zsh
# Host-only tests from tools/host_tests.txt (refactor R6, 19 Dec 2026). Run from backends/metal.
#   host_tests.sh list  [--without NEED]...          "name args" per test (release_gate.sh steps over it)
#   host_tests.sh build [--without NEED]... [-- FLAGS]  compile every test into build/ (CI; FLAGS e.g. sanitizers)
#   host_tests.sh run   [--without NEED]...          run every test; prints one line each, a failing test's output
#   host_tests.sh check                               every listed test has a source and a compile line in build.sh
# build.sh calls `run` after its own compile lines (they make the shipped binaries, so they stay as they are).
set -u
cd "${0:A:h}/.." || exit 2
LIST=tools/host_tests.txt
cmd=${1:-run}; shift 2>/dev/null
without=() flags=()
while (( $# )); do
  case $1 in
    --without) without+=$2; shift 2 ;;
    --) shift; flags=("$@"); break ;;
    *) echo "host_tests.sh: unknown argument $1" >&2; exit 2 ;;
  esac
done

entries() {  # name kind args needs, comments and blank lines dropped, --without filtered
  local name kind args needs
  while read -r name kind args needs; do
    [[ -z $name || $name == \#* ]] && continue
    [[ -z ${needs:-} ]] && { echo "host_tests.txt: $name has fewer than 4 columns" >&2; return 2; }
    (( ${without[(Ie)$needs]} )) && continue
    print -r -- "$name $kind $args $needs"
  done < $LIST
}

case $cmd in
  list)
    entries | while read -r name kind args needs; do
      [[ $args == - ]] && print -r -- "$name" || print -r -- "$name $args"
    done ;;
  build)
    mkdir -p build
    entries | while read -r name kind args needs; do
      case $kind in
        cc)   clang++ -std=c++20 -O2 -ffp-contract=off $flags -Isrc tools/$name.cc -o build/$name ;;
        objc) clang++ -std=c++20 -O2 $flags -fobjc-arc -framework Foundation -Isrc tools/$name.mm -o build/$name ;;
        mtl)  clang++ -std=c++20 -O2 $flags -fobjc-arc -framework Metal -framework Foundation -framework IOKit \
                -framework IOSurface -Isrc tools/$name.mm -o build/$name ;;
        *)    echo "host_tests.txt: $name: unknown kind $kind" >&2; exit 2 ;;
      esac || { echo "host_tests.sh: build of $name FAILED" >&2; exit 1; }
    done ;;
  run)
    local_fail=0 n=0
    out=$(mktemp -t host_tests) || exit 2
    while read -r name kind args needs; do
      n=$((n + 1))
      a=(); [[ $args != - ]] && a=(${=args})
      if [[ ! -x build/$name ]]; then
        echo "FAILED $name: build/$name missing"; local_fail=$((local_fail + 1)); continue
      fi
      if ./build/$name $a < /dev/null > $out 2>&1; then
        echo "ok     $name"
      else
        echo "FAILED $name (exit $?)"; tail -n 30 $out | sed 's/^/    /'; local_fail=$((local_fail + 1))
      fi
    done < <(entries)
    rm -f $out
    echo "host tests: $((n - local_fail))/$n ok"
    (( local_fail == 0 )) ;;
  check)
    bad=0
    while read -r name kind args needs; do
      src=tools/$name.cc; [[ $kind != cc ]] && src=tools/$name.mm
      [[ -f $src ]] || { echo "host_tests check: $src missing"; bad=1; }
      grep -q -E "(-o build/$name( |\$))|(for t in [^;]*\\b$name\\b)" build.sh || { echo "host_tests check: build.sh does not build $name"; bad=1; }
    done < <(entries)
    (( bad == 0 )) && echo "host_tests check: ok ($(entries | wc -l | tr -d ' ') tests)"
    (( bad == 0 )) ;;
  *) echo "usage: host_tests.sh list|build|run|check [--without NEED] [-- FLAGS]" >&2; exit 2 ;;
esac
