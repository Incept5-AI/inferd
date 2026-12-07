#!/bin/bash
# fetch_deps.sh: the build dependencies of the Spark (CUDA) engine, at the versions it is built and tested with.
#   third_party/cutlass  NVIDIA CUTLASS, header-only (BSD-3-Clause), pinned commit
#   third_party/nccl     NCCL 2.30.7 (BSD-3-Clause): include/nccl.h + lib/libnccl.so.2, taken from the vLLM image the
#                        front end runs in (so engine and front end share one NCCL). Needed only by fn_inferd (two-box
#                        expert parallel) and ds_inferd (two-box tensor parallel); the other binaries do not link it.
# Needs git, docker and curl. Re-runnable; existing directories are kept unless FORCE=1.
set -euo pipefail
cd "$(dirname "$0")"
CUTLASS_REPO=https://github.com/NVIDIA/cutlass
CUTLASS_COMMIT=${CUTLASS_COMMIT:-e13f5cd}
NCCL_VERSION=2.30.7
VLLM_IMAGE=${VLLM_IMAGE:-vllm/vllm-openai:v0.32.0}
mkdir -p third_party

if [ "${FORCE:-0}" = 1 ]; then rm -rf third_party/cutlass third_party/nccl; fi

if [ ! -d third_party/cutlass/include ]; then
  git clone --filter=blob:none --no-checkout "$CUTLASS_REPO" third_party/cutlass
  git -C third_party/cutlass checkout -q "$CUTLASS_COMMIT"
fi
echo "cutlass: $(git -C third_party/cutlass rev-parse --short HEAD)"

if [ ! -f third_party/nccl/lib/libnccl.so.2 ]; then
  mkdir -p third_party/nccl/include third_party/nccl/lib
  docker pull -q "$VLLM_IMAGE" >/dev/null
  docker run --rm --user "$(id -u):$(id -g)" -v "$PWD/third_party/nccl:/out" --entrypoint python3 "$VLLM_IMAGE" -c '
import glob, os, shutil, nvidia.nccl as n
d = os.path.dirname(n.__file__) if n.__file__ else list(n.__path__)[0]
shutil.copy(os.path.join(d, "include", "nccl.h"), "/out/include/")
lib = sorted(glob.glob(os.path.join(d, "lib", "libnccl.so*")))[0]
shutil.copy(os.path.realpath(lib), "/out/lib/libnccl.so.2")'
  curl -fsSL "https://raw.githubusercontent.com/NVIDIA/nccl/v${NCCL_VERSION}-1/LICENSE.txt" -o third_party/nccl/LICENSE.txt
fi
v=$(grep -E '^#define NCCL_(MAJOR|MINOR|PATCH) ' third_party/nccl/include/nccl.h | awk '{print $3}' | paste -sd. -)
echo "nccl: $v"
[ "$v" = "$NCCL_VERSION" ] || { echo "expected NCCL $NCCL_VERSION, got $v (set VLLM_IMAGE to the image above)"; exit 1; }
