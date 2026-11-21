#!/bin/zsh
# Build the LatentMqa decode prototype harness (laptop: needs the Metal toolchain). Output: build/lmqa_bench and
# build/lmqa.metallib (the new kernels, fp32 and NAX paths, plus the four models' current decode kernels, compiled as in build.sh).
set -e
cd "${0:A:h}/.."
B=build/lmqa
mkdir -p $B
xcrun metal -std=metal4.0 -O3 -fno-fast-math -ffp-contract=off -c kernels/attn/latent_mqa_decode.metal -o $B/lmqa.air
xcrun metal -std=metal4.0 -O3 -fno-fast-math -ffp-contract=off -c kernels/attn/latent_mqa_nax.metal -o $B/lmqa_nax.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm.metal -o $B/glm.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm5f.metal -o $B/glm5f.air
xcrun metal -std=metal4.0 -O3 -fno-fast-math -I src -c kernels/model/hy4.metal -o $B/hy4.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/dsv41.metal -o $B/dsv41.air
xcrun metallib $B/lmqa.air $B/lmqa_nax.air $B/glm.air $B/glm5f.air $B/hy4.air $B/dsv41.air -o build/lmqa.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit tools/lmqa_bench.mm -o build/lmqa_bench
