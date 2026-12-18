#!/bin/bash
# Build on the Spark: ./build.sh [target...]   (targets: fp8pc_check (host only) sampler_test gemm_test check inferd fn_check fn_inferd fn_gemm_test ink_check ink_inferd ds_exl3_test ds_check ds_inferd ds_mtp_check q36_check q36_inferd; default: gemm_test check)
set -e
cd "$(dirname "$0")"
export PATH=/usr/local/cuda/bin:$PATH
CUTLASS=${CUTLASS:-$(cd .. && pwd)/third_party/cutlass}
mkdir -p build/obj
NVFLAGS="-O3 -std=c++17 -arch=sm_121a --expt-relaxed-constexpr --expt-extended-lambda -lineinfo \
  -I$CUTLASS/include -I$CUTLASS/tools/util/include -DNDEBUG -Xcompiler=-fno-strict-aliasing \
  -diag-suppress 20012,177,550,186"
obj() {  # obj <src> : compile if newer than object
  local src=$1 o=build/obj/$(basename ${1%.*}).o
  if [ ! -f $o ] || [ $src -nt $o ] || [ -n "$(find src -name '*.h' -newer $o -o -name '*.cuh' -newer $o | head -1)" ]; then
    echo "nvcc $src"; nvcc $NVFLAGS -c $src -o $o
  fi
  echo $o
}
objf() {  # objf <src> : Flash-Next build (-DFN) into build/fnobj
  local src=$1 o=build/fnobj/$(basename ${1%.*}).o
  mkdir -p build/fnobj
  if [ ! -f $o ] || [ $src -nt $o ] || [ -n "$(find src -name '*.h' -newer $o -o -name '*.cuh' -newer $o | head -1)" ]; then
    echo "nvcc -DFN $src"; nvcc $NVFLAGS -DFN -I$NCCL/include -c $src -o $o
  fi
  echo $o
}
NCCL=${NCCL:-$(cd .. && pwd)/third_party/nccl}
FNLINK="-L$NCCL/lib -l:libnccl.so.2 -Xlinker -rpath=$NCCL/lib"
FNSRC="src/skinny.cu src/kernels.cu src/attn.cu src/gdn_chunk.cu src/fn_kernels.cu src/fn_model.cu src/fn_drafter.cu"
targets=${@:-gemm_test check}
vck() {  # host-only load-time conversion (src/formats; plain C++, exact fp rounding: no contraction, no fast-math)
  local o=build/obj/vckpt.o h=$(cat src/formats/* | md5sum | cut -c1-32)  # by content: rsync -a keeps old mtimes
  if [ ! -f $o ] || [ "$(cat $o.md5 2>/dev/null)" != "$h" ]; then
    echo "g++ src/formats/vckpt.cpp" >&2; g++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -c src/formats/vckpt.cpp -o $o && echo $h > $o.md5; fi
  echo $o
}
GEMM="$(obj src/gemm.cu | tail -1) $(obj src/gemv.cu | tail -1)"
for t in $targets; do
  case $t in
    nc_check) NC="$(obj src/nc_model.cu | tail -1) $(obj src/skinny.cu | tail -1)"; T=$(obj tools/nc_check.cu | tail -1); nvcc $NVFLAGS $GEMM $NC $T -o build/nc_check -lcuda ;;  # lane nc-spark: Mistral NemoChonk
    nc_server) NC="$(obj src/nc_model.cu | tail -1) $(obj src/skinny.cu | tail -1)"; g++ -std=c++20 -O2 -I/usr/local/cuda/include -c tools/nc_server.cpp -o build/obj/nc_server.o; nvcc $NVFLAGS $GEMM $NC build/obj/nc_server.o -o build/nc_server -lcuda ;;  # lane nc-spark (srv::serve from backends/metal/src/core)
    emb_inferd) EM=$(obj src/emb_model.cu | tail -1); T=$(obj tools/emb_server.cu | tail -1); nvcc $NVFLAGS $GEMM $EM $T -o build/emb_inferd -lcuda ;;
    emb_check) EM=$(obj src/emb_model.cu | tail -1); T=$(obj tools/emb_check.cu | tail -1); nvcc $NVFLAGS $GEMM $EM $T -o build/emb_check -lcuda ;;
    sampler_test) SM=$(obj src/sampler.cu | tail -1); T=$(obj tools/sampler_test.cu | tail -1); nvcc $NVFLAGS $SM $T -o build/sampler_test ;;
    gemm_test) T=$(obj tools/gemm_test.cu | tail -1); nvcc $NVFLAGS $GEMM $T -o build/gemm_test -lcuda ;;
    exact_test) T=$(obj tools/perf/exact_test.cu | tail -1); nvcc $NVFLAGS $GEMM $T -o build/exact_test -lcuda ;;
    gemv_test) T=$(obj tools/perf/gemv_test.cu | tail -1); nvcc $NVFLAGS $GEMM $T -o build/gemv_test -lcuda ;;
    attn_test) A=$(obj src/attn.cu | tail -1); K=$(obj src/kernels.cu | tail -1); T=$(obj tools/perf/attn_test.cu | tail -1)
           nvcc $NVFLAGS $A $K $T -o build/attn_test -lcuda ;;
    fn_gemm_test) T=$(obj tools/fn_gemm_test.cu | tail -1); SK=$(obj src/skinny.cu | tail -1); nvcc $NVFLAGS $GEMM $SK $T -o build/fn_gemm_test -lcuda ;;
    check) K=$(obj src/kernels.cu | tail -1); M=$(obj src/model.cu | tail -1); A=$(obj src/attn.cu | tail -1); GC=$(obj src/gdn_chunk.cu | tail -1); DR=$(obj src/drafter.cu | tail -1); T=$(obj tools/check.cu | tail -1)
           nvcc $NVFLAGS $GEMM $K $M $A $GC $DR $T $(vck) -o build/check -lcuda -lpthread ;;
    fp8pc_check) g++ -O3 -std=c++17 -ffp-contract=off -fno-fast-math -pthread -Isrc tools/fp8pc_check.cpp $(vck) -o build/fp8pc_check ;;
    inferd) K=$(obj src/kernels.cu | tail -1); M=$(obj src/model.cu | tail -1); A=$(obj src/attn.cu | tail -1); GC=$(obj src/gdn_chunk.cu | tail -1); DR=$(obj src/drafter.cu | tail -1); SM=$(obj src/sampler.cu | tail -1); T=$(obj tools/server.cu | tail -1)
           nvcc $NVFLAGS $GEMM $K $M $A $GC $DR $SM $T $(vck) -o build/inferd -lcuda -lpthread ;;
    q4_*) mkdir -p build/q4obj  # Qwen4-35B-A3B-FP8 (-DFN -DQ4): q4_check q4_inferd
          q4o() { local o=build/q4obj/$(basename ${1%.*}).o
            if [ ! -f $o ] || [ $1 -nt $o ] || [ -n "$(find src -name '*.h' -newer $o -o -name '*.cuh' -newer $o | head -1)" ]; then echo "nvcc -DFN -DQ4 $1" >&2; nvcc $NVFLAGS -DFN -DQ4 -I$NCCL/include -c $1 -o $o; fi
            echo $o; }
          case $t in q4_check) T=tools/check.cu ;; *) T=tools/server.cu ;; esac
          OS=""; for f in $FNSRC src/q4_moe.cu src/sampler.cu $T; do OS="$OS $(q4o $f)"; done
          nvcc $NVFLAGS $GEMM $OS $(vck) -o build/$t -lcuda -lpthread $FNLINK ;;
    q4n_*) mkdir -p build/q4nobj  # Qwen4-35B-A3B NVFP4 W4A4 experts (RadixArk ModelOpt; -DFN -DQ4 -DQ4NV): q4n_check q4n_inferd
          q4no() { local o=build/q4nobj/$(basename ${1%.*}).o
            if [ ! -f $o ] || [ $1 -nt $o ] || [ -n "$(find src -name '*.h' -newer $o -o -name '*.cuh' -newer $o | head -1)" ]; then echo "nvcc -DFN -DQ4 -DQ4NV $1" >&2; nvcc $NVFLAGS -DFN -DQ4 -DQ4NV -I$NCCL/include -c $1 -o $o || exit 1; fi
            echo $o; }
          case $t in q4n_check) T=tools/check.cu ;; *) T=tools/server.cu ;; esac
          OS=""; for f in $FNSRC src/q4_moe.cu src/sampler.cu $T; do OS="$OS $(q4no $f)" || exit 1; done
          nvcc $NVFLAGS $GEMM $OS $(vck) -o build/$t -lcuda -lpthread $FNLINK ;;
    fn_check) OS=""; for f in $FNSRC src/sampler.cu tools/check.cu; do OS="$OS $(objf $f | tail -1)"; done
           nvcc $NVFLAGS $GEMM $OS -o build/fn_check -lcuda $FNLINK ;;
    fn_inferd) OS=""; for f in $FNSRC src/sampler.cu tools/server.cu; do OS="$OS $(objf $f | tail -1)"; done
           nvcc $NVFLAGS $GEMM $OS -o build/fn_inferd -lcuda -lpthread $FNLINK ;;
    ink_inferd) OS=""; mkdir -p build/inkobj  # Inkling 2 Mini server (-DINK; the development notes)
           for f in src/ink_kernels.cu src/ink_model.cu src/ink_drafter.cu src/ink_dflash2.cu src/sampler.cu tools/server.cu; do o=build/inkobj/$(basename ${f%.*}).o
             if [ ! -f $o ] || [ $f -nt $o ] || [ -n "$(find src -name '*.h' -newer $o | head -1)" ]; then echo "nvcc -DINK $f"; nvcc $NVFLAGS -DINK -c $f -o $o; fi
             OS="$OS $o"; done
           nvcc $NVFLAGS $GEMM $OS $(vck) -o build/ink_inferd -lcuda -lpthread ;;
    ink_check) OS=""; for f in src/ink_kernels.cu src/ink_model.cu src/ink_drafter.cu src/ink_dflash2.cu tools/ink_check.cu; do OS="$OS $(obj $f | tail -1)"; done
           nvcc $NVFLAGS $GEMM $OS $(vck) -o build/ink_check -lcuda -lpthread ;;  # Inkling 2 Mini
    q36_*) mkdir -p build/q36obj  # Qwen3.6-35B-A3B (-DQ36; the development notes): q36_check q36_inferd
           # kernels.cu without FMA contraction: the GDN recurrence's fold of a verify's accepted rows then rounds exactly
           # like plain decode's row update (exact: drafted == plain bytes; the development notes)
           q3o() { local o=build/q36obj/$(basename ${1%.*}).o fl=""; [ $1 = src/kernels.cu ] && fl=-fmad=false
             if [ ! -f $o ] || [ $1 -nt $o ] || [ -n "$(find src -name '*.h' -newer $o -o -name '*.cuh' -newer $o | head -1)" ]; then echo "nvcc -DQ36 $fl $1" >&2; nvcc $NVFLAGS -DQ36 $fl -c $1 -o $o; fi
             echo $o; }
           Q36SRC="src/kernels.cu src/attn.cu src/gdn_chunk.cu src/q36_kernels.cu src/q36_model.cu src/q36_drafter.cu"
           case $t in
             q36_check) OS=""; for f in $Q36SRC tools/check.cu; do OS="$OS $(q3o $f)"; done
                        nvcc $NVFLAGS $GEMM $OS $(vck) -o build/q36_check -lcuda -lpthread ;;
             q36_inferd) OS=""; for f in $Q36SRC src/sampler.cu tools/server.cu; do OS="$OS $(q3o $f)"; done
                        nvcc $NVFLAGS $GEMM $OS $(vck) -o build/q36_inferd -lcuda -lpthread ;;
           esac ;;
    ds_*) mkdir -p build/dsobj  # DeepSeek V4.1 Flash (-DDS; the development notes): ds_exl3_test ds_check ds_inferd
           dso() { local o=build/dsobj/$(basename ${1%.*}).o
             if [ ! -f $o ] || [ $1 -nt $o ] || [ -n "$(find src -name '*.h' -newer $o | head -1)" ]; then echo "nvcc -DDS $1" >&2; nvcc $NVFLAGS -DDS -I$NCCL/include -c $1 -o $o; fi
             echo $o; }
           case $t in
             ds_exl3_test) nvcc $NVFLAGS $(dso src/ds_exl3.cu) $(dso tools/ds_exl3_test.cu) -o build/ds_exl3_test -lcuda ;;
             ds_check) OS=""; for f in src/ds_exl3.cu src/ds_kernels.cu src/ds_model.cu src/ds_mtp.cu tools/ds_check.cu; do OS="$OS $(dso $f)"; done
                       nvcc $NVFLAGS $OS -o build/ds_check -lcuda -lpthread $FNLINK ;;
             ds_inferd) OS=""; for f in src/ds_exl3.cu src/ds_kernels.cu src/ds_model.cu src/ds_mtp.cu src/sampler.cu tools/server.cu; do OS="$OS $(dso $f)"; done
                       nvcc $NVFLAGS $OS -o build/ds_inferd -lcuda -lpthread $FNLINK ;;
             ds_mtp_check) OS=""; for f in src/ds_exl3.cu src/ds_kernels.cu src/ds_model.cu src/ds_mtp.cu tools/ds_mtp_check.cu; do OS="$OS $(dso $f)"; done
                       nvcc $NVFLAGS $OS -o build/ds_mtp_check -lcuda -lpthread $FNLINK ;;  # [MTP] DSpark checks
           esac ;;
  esac
done
