#!/bin/zsh
# gate/tools/build.sh: build the gate's harness tools into build/ from this tree's sources (refactor step P3).
# Run from anywhere after ./build.sh (they use build/core.metallib at run time). Host code only, so a machine
# without the Metal toolchain can build them too (like decode_test's host part).
#   build/qdump       per-position logits of a tail window (gate.py quality)
#   build/inv_dump    bit-identity invariance scenarios (gate.py invariance)
#   build/spec_gtest  speculative-sampling counts for the G-test (gate.py invariance --gtest)
set -e
cd "$(dirname $0)/../.."
mkdir -p build
for t in qdump inv_dump spec_gtest; do
  clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface \
    gate/tools/$t.mm -o build/$t
done
echo "gate tools: build/qdump build/inv_dump build/spec_gtest"
