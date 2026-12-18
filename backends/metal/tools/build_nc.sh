#!/bin/zsh
# NemoChonk (lane nemochonk): its own metallib (nemochonk kernels without fast math + MLX's NAX bf16 GEMM + MLX's
# fp-quantized kernels for the MXFP4 experts) and nc_test. Run from backends/metal.
set -e
mkdir -p build
xcrun metal -std=metal4.0 -O3 -fno-fast-math -I src -c kernels/model/nemochonk.metal -o build/nemochonk.air
[[ -f build/mlx_gemm.air ]] || xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_gemm.metal -o build/mlx_gemm.air
[[ -f build/mlx_fpq.air ]] || xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_fpq.metal -o build/mlx_fpq.air
[[ -f build/mlx_fpq_nax.air ]] || xcrun metal -std=metal4.0 -O3 -I third_party/mlx -c kernels/linear/mlx_fpq_nax.metal -o build/mlx_fpq_nax.air
[[ -f build/moe.air ]] || xcrun metal -std=metal4.0 -O3 -c kernels/moe/moe.metal -o build/moe.air
xcrun metallib build/nemochonk.air build/mlx_gemm.air build/mlx_fpq.air build/mlx_fpq_nax.air build/moe.air -o build/nemochonk.metallib
clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/nc_test.mm -o build/nc_test
[[ ! -f tools/nc_server.mm ]] || clang++ -std=c++20 -O2 -fobjc-arc -framework Metal -framework Foundation -framework IOKit -framework IOSurface tools/nc_server.mm -o build/nc_server
echo build_nc ok
