#!/bin/bash
# package.sh VERSION: the DGX Spark binary release, run on a Spark (GB10, aarch64) from spark/.
#   -> release/inferd-VERSION-spark-cuda13-arm64.tar.gz and its .sha256, unpacking to inferd-VERSION-spark/ with the
#      same relative layout as this tree, so engine/run.sh runs unchanged from the unpacked directory:
#        engine/build/: the servers and gate tools in SERVERS / TOOLS below (the one list: inferd fn_ ink_ q36_ ds_ emb_
#                       q4_ q4n_ inferd, nc_server, gl_inferd; their *_check tools and sampler_test)
#        engine/{run.sh,run_nc.sh,run_gl.sh,stop.sh,run_ep1.sh,run_ds1.sh,run_emb.sh,stop_emb.sh,ds_meta_ensure.sh,ds_defaults.sh,tools/ds_memguard.sh},
#        engine/frontend/, engine/frontend_nc/ (the Mac front end for NemoChonk and Muse Glimmer)
#        data/fn_draft_vocab48k.txt, tools/{ds_meta.py,vision_test.py,conv_fp8pc.py}
#        third_party/nccl/{lib/libnccl.so.2,LICENSE.txt}   (fn_inferd / ds_inferd / *_check link it)
#        LICENSE, NOTICE, README.md, BUILD-INFO
#      No sources (.cu/.cuh/.h), no CUTLASS (header-only, compiled in).
# Needs: ./fetch_deps.sh and ./engine/build.sh <all targets> first (SKIP_BUILD=1 packages the existing build), patchelf (found or installed
# into spark/.venv-pkg below)
# (the build's RUNPATH to NCCL is absolute; it is rewritten to $ORIGIN-relative here).
set -euo pipefail
cd "$(dirname "$0")"   # spark/
die() { echo "package.sh: $*" >&2; exit 1; }
VER=${1:-}; [[ $VER =~ ^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$ ]] || die "usage: ./package.sh VERSION"
[ "$(uname -m)" = aarch64 ] || die "run on a DGX Spark (aarch64)"
SERVERS="inferd fn_inferd ink_inferd q36_inferd ds_inferd emb_inferd q4n_inferd q4_inferd nc_server gl_inferd"
TOOLS="check fn_check ink_check q36_check ds_check emb_check sampler_test q4n_check q4_check nc_check gl_check"
# patchelf: PATCHELF, else on PATH, else ~/.local/bin (pip install --user patchelf: no sudo needed; the PyPI wheel
# carries the binary), else the venv in spark/.venv-pkg (created here with pip install patchelf)
PATCHELF=${PATCHELF:-$(command -v patchelf || true)}
if [ -z "$PATCHELF" ] && [ -x ~/.local/bin/patchelf ]; then PATCHELF=~/.local/bin/patchelf; fi
if [ -z "$PATCHELF" ]; then
  python3 -m venv .venv-pkg && .venv-pkg/bin/pip install -q patchelf && PATCHELF=$PWD/.venv-pkg/bin/patchelf ||
    die "patchelf is missing: pip install --user patchelf (or set PATCHELF=/path/to/patchelf)"
fi
[ -f third_party/nccl/lib/libnccl.so.2 ] || die "third_party/nccl missing: ./fetch_deps.sh"
if [ -z "${SKIP_BUILD:-}" ]; then (cd engine && ./build.sh $SERVERS $TOOLS) || die "build failed"; fi
for b in $SERVERS $TOOLS; do [ -x engine/build/$b ] || die "engine/build/$b missing"; done

NAME=inferd-$VER-spark-cuda13-arm64
OUT=${OUT:-$PWD/release}; mkdir -p "$OUT"; [ ! -e "$OUT/$NAME.tar.gz" ] || die "$OUT/$NAME.tar.gz exists"
STAGE=$(mktemp -d); trap 'rm -rf "$STAGE"' EXIT
D=$STAGE/inferd-$VER-spark
mkdir -p $D/engine/build $D/engine/frontend $D/data $D/tools $D/third_party/nccl/lib
for b in $SERVERS $TOOLS; do
  cp -p engine/build/$b $D/engine/build/
  if readelf -d $D/engine/build/$b | grep libnccl >/dev/null; then  # not grep -q: under pipefail an early grep exit SIGPIPEs readelf
    "$PATCHELF" --set-rpath '$ORIGIN/../../third_party/nccl/lib' $D/engine/build/$b
  fi
done
cp -p engine/run.sh engine/stop.sh engine/run_ep1.sh engine/run_ds1.sh engine/run_emb.sh engine/stop_emb.sh engine/ds_meta_ensure.sh engine/ds_defaults.sh engine/run_nc.sh engine/run_gl.sh $D/engine/
# NemoChonk (MODEL=nc, run_nc.sh): the shared front end, one source with the Mac (serve.py + its modules, profiles/,
# templates/, vision_torch.py, and vision.py as the text vision_torch.py copies its preprocessing from) and tools/nc_hfview.py, as engine/frontend_nc/
F=../metal/frontend; [ -f $F/serve.py ] && [ -f $F/profiles/nemochonk.py ] && [ -f $F/profiles/glimmer.py ] && [ -f $F/vision_torch.py ] || die "$F: the shared front end is missing"
mkdir -p $D/engine/frontend_nc
(cd $F && find . -maxdepth 1 -name '*.py' ! -name 'test_*' ! -name 'live_*' | cpio -pdm --quiet $D/engine/frontend_nc)  # vision.py too (0.8.1): vision_torch.py reads its preprocessing from it as text; importing it fails without MLX, so serve.py falls back to vision_torch
(cd $F && find profiles templates -type f \( -name '*.py' -o -name '*.jinja' \) -not -path '*/__pycache__/*' | cpio -pdm --quiet $D/engine/frontend_nc)
cp -p ../metal/tools/nc_hfview.py $D/engine/frontend_nc/ || die "../metal/tools/nc_hfview.py missing"
# DeepSeek's memory guard (docs/SPARK.md; production runs it beside both ranks): shipped since 0.7.7 (15 Dec, ds1214)
mkdir -p $D/engine/tools && cp -p engine/tools/ds_memguard.sh $D/engine/tools/
(cd engine && find frontend -name '*.py' -not -path '*/__pycache__/*' | cpio -pdm --quiet $D/engine)
cp -p ../metal/frontend/mongrel_kv_bridge.py $D/engine/frontend/ || die "../metal/frontend/mongrel_kv_bridge.py missing"
cp -p data/fn_draft_vocab48k.txt $D/data/
[ -f data/ds_meta.bin ] && cp -p data/ds_meta.bin $D/data/  # DeepSeek's Engram hashing tables (tools/ds_meta.py)
cp -p tools/ds_meta.py tools/vision_test.py tools/conv_fp8pc.py tools/conv_gguf_q4.py tools/conv_hf_bf16_q4.py $D/tools/
cp -p ../metal/frontend/gguf_view.py $D/tools/ || die "../metal/frontend/gguf_view.py missing (Qwen4 GGUF view)"  # shared with the Mac front end
cp -p third_party/nccl/lib/libnccl.so.2 $D/third_party/nccl/lib/
cp -p third_party/nccl/LICENSE.txt $D/third_party/nccl/ 2>/dev/null || die "third_party/nccl/LICENSE.txt missing (fetch_deps.sh)"
cp -p ../../LICENSE ../../NOTICE $D/
cp -p ../../docs/SPARK.md $D/README.md 2>/dev/null || die "docs/SPARK.md missing"
commit=$(git rev-parse HEAD 2>/dev/null || echo unknown)
if git rev-parse --is-inside-work-tree >/dev/null 2>&1; then dirty=$(git status --porcelain --untracked-files=no | wc -l | tr -d ' '); else dirty=n/a; fi  # a source tarball is not a git checkout (pipefail-safe)
{
  echo "version $VER"; echo "commit $commit"; echo "modified_files $dirty"
  echo "cuda $(nvcc --version | sed -n 's/.*release \([0-9.]*\).*/\1/p')"; echo "arch sm_121a"
  echo "driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1)"
  echo "cutlass $(git -C third_party/cutlass rev-parse --short HEAD 2>/dev/null || echo unknown)"
  echo "nccl $(grep -E '^#define NCCL_(MAJOR|MINOR|PATCH) ' third_party/nccl/include/nccl.h | awk '{print $3}' | paste -sd. -)"
  echo "frontend_image vllm/vllm-openai:v0.32.0"
  echo "built_at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  # of the files as shipped: the NCCL-linked servers get their run path rewritten above, so the build tree's copies hash differently
  for b in $SERVERS; do echo "sha256 $b $(sha256sum < $D/engine/build/$b | cut -d' ' -f1)"; done
} > $D/BUILD-INFO

# Self-containment: no sources, NCCL resolves from the tarball, nothing points back at this checkout
# Privacy: no builder paths or names inside any staged binary / library (__FILE__, assert strings)
for b in $(find $D -type f \( -perm -u+x -o -name '*.so*' \) ! -name '*.sh' ! -name '*.py'); do
  hit=$(strings -a "$b" | grep -E "/home/|/Users/|jdavies|\.ts\.net" | head -3 || true)
  [ -z "$hit" ] || die "$b embeds a builder path or name: $hit (build from a neutral directory, e.g. /tmp/inferd-$VER)"
done
# Every data/<file> a run script reads at start is in the tarball (ALLOW_MISSING="data/x ..." for a file the docs say is
# generated at first start)
for f in $(cat $D/engine/run.sh $D/engine/run_ds1.sh $D/engine/run_ep1.sh $D/engine/run_emb.sh | grep -o 'data/[A-Za-z0-9_.-]*' | sort -u); do
  [ -f "$D/$f" ] && continue
  # data/ds_meta.bin: generated at first start by ds_meta_ensure.sh (tools/ds_meta.py in the vLLM image)
  case " data/ds_meta.bin ${ALLOW_MISSING:-} " in *" $f "*) echo "package.sh: note: $f not in the tarball (ALLOW_MISSING)";; *)
    die "$f is missing from the tarball: a run script needs it at start (build it, e.g. python3 tools/ds_meta.py <DS_RELEASE dir> data/ds_meta.bin, or ALLOW_MISSING=$f)";; esac
done
# Every file the staged Python imports or reads by name (the 0.8.0 frontend_nc lacked vision.py, which vision_torch.py
# reads as text), and every literal path the run scripts name: computed by ../../tools/pkg_check.py, not listed
PKG_CHECK=../../tools/pkg_check.py; [ -f $PKG_CHECK ] || die "$PKG_CHECK is missing"
python3 $PKG_CHECK py $D/engine/frontend engine/frontend || die "the staged engine/frontend lacks a file it imports (above)"
python3 $PKG_CHECK py $D/engine/frontend_nc ../metal/frontend || die "the staged engine/frontend_nc lacks a file it imports (above)"
python3 $PKG_CHECK py $D/tools tools || die "the staged tools/ lack a file they import (above)"
pc_allow="--allow data/ds_meta.bin --allow data/q4fe"; for f in ${ALLOW_MISSING:-}; do pc_allow="$pc_allow --allow $f"; done  # q4fe: made at start
python3 $PKG_CHECK paths $D engine/run.sh engine/run_ds1.sh engine/run_ep1.sh engine/run_emb.sh engine/run_nc.sh engine/run_gl.sh engine/stop.sh engine/stop_emb.sh engine/ds_meta_ensure.sh engine/ds_defaults.sh $pc_allow ||
  die "a shipped run script names a file the release lacks (above)"
hit=$(grep -rlE "/Users/|jdavies|\.ts\.net|spark-[0-9a-f]{4}\b|[J]ohns-M" $D/engine/frontend_nc $D/engine/*.sh 2>/dev/null | head -3 || true)
[ -z "$hit" ] || die "a shipped script / front-end file names a builder path or host: $hit"
srcs=$(find $D -name '*.cu' -o -name '*.cuh' -o -name '*.h' -o -name '*.cpp' | head -1)
[ -z "$srcs" ] || die "sources in the staging directory: $srcs"
for b in fn_inferd ds_inferd; do
  r=$(env -i PATH=/usr/bin:/bin ldd $D/engine/build/$b | awk '/libnccl/ {print $3}')
  [[ $r == $D/* ]] || die "$b resolves libnccl to '$r', not the tarball's copy"
done
! grep -rIl "$PWD" $D >/dev/null || die "a staged file names this checkout's path"

(cd $STAGE && tar --owner=0 --group=0 -czf "$OUT/$NAME.tar.gz" inferd-$VER-spark) || die "tar failed"
(cd "$OUT" && sha256sum $NAME.tar.gz > $NAME.tar.gz.sha256)
echo "package.sh: $OUT/$NAME.tar.gz ($(du -h "$OUT/$NAME.tar.gz" | cut -f1))"
