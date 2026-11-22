#!/bin/zsh
# Build the decode-kernel prototype harnesses (laptop: needs the Metal toolchain). Output: build/decodek.metallib (the
# new kernels, built exact: -fno-fast-math -ffp-contract=off; plus the current kernels they are compared with, compiled
# as in build.sh), build/moe_m1_bench and build/kda_bench.
set -e
cd "${0:A:h}/.."
B=build/dk
mkdir -p $B
X="-std=metal4.0 -O3 -fno-fast-math -ffp-contract=off -Wno-sometimes-uninitialized"
xcrun metal ${=X} -c kernels/moe/moe_m1.metal -o $B/moe_m1.air
xcrun metal ${=X} -c kernels/linear/qmv_fast.metal -o $B/qmv_fast.air
xcrun metal ${=X} -c kernels/recur/kda_decode.metal -o $B/kda_decode.air
xcrun metal -std=metal4.0 -O3 -c kernels/common/core.metal -o $B/core.air
xcrun metal -std=metal4.0 -O3 -c kernels/model/glm5f.metal -o $B/glm5f.air
xcrun metal -std=metal4.0 -O3 -fno-fast-math -I src -c kernels/model/hy4.metal -o $B/hy4.air
xcrun metal -std=metal4.0 -O3 -c kernels/moe/moe.metal -o $B/moe.air
xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_qmm.metal -o $B/mlx_qmm.air
xcrun metallib $B/moe_m1.air $B/qmv_fast.air $B/kda_decode.air $B/core.air $B/glm5f.air $B/hy4.air $B/moe.air $B/mlx_qmm.air \
  -o build/decodek.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit tools/moe_m1_bench.mm -o build/moe_m1_bench
[[ -f tools/kda_bench.mm ]] && clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit tools/kda_bench.mm -o build/kda_bench
exit 0
