#!/bin/zsh
# package.sh VERSION: build a self-contained release tarball, run from engine/ (or anywhere: it finds engine/).
#   -> release/inferd-VERSION-macosNN-arm64.tar.gz and its .sha256, unpacking to inferd-VERSION/ with everything needed
#      to run without a checkout: build/ (inferd, core.metallib, the release gate's tools), run.sh, install.sh,
#      requirements.txt, frontend/, tools/ (models.zsh, release_gate.sh, ref_logits.py, tie_check.py), README.md, LICENSE, NOTICE and
#      MLX's licence. No kernel sources, no engine sources, no third-party sources.
# NN is the macOS major the kernels were built for, read back from build/core.metallib and build/inferd. build.sh builds
# for the machine's own macOS and must stay that way: a lower Metal target made MLX's NAX matmuls compute WRONG logits
# on macOS 27 (2026-11-03). So this refuses MACOSX_DEPLOYMENT_TARGET, and a build whose target is not this macOS.
# The tarball also names the oldest macOS it may start on (macos_min in BUILD-INFO; install.sh and run.sh refuse an older one): by
# default this Mac's version, because Metal on an older one can refuse the tensor-unit kernels (0.8.2, built on 27.3, on 27.2.1).
# Env: SKIP_BUILD=1 packages the existing build/ (default: ./build.sh first), OUT (default release/ here, gitignored),
#      MACOS_MIN=27.N an older macos_min, once the gates have passed on that version.
emulate -L zsh
setopt no_unset pipe_fail err_exit
cd "${0:A:h}/.." || exit 1  # engine/
die() { print -u2 -r -- "package.sh: $*"; exit 1; }
VER=${1:-}
[[ $VER =~ '^[0-9]+\.[0-9]+\.[0-9]+(-[A-Za-z0-9.]+)?$' ]] || die "usage: tools/package.sh VERSION (e.g. 0.3.0 or 0.3.0-rc1)"
[[ -z ${MACOSX_DEPLOYMENT_TARGET:-} ]] ||
  die "MACOSX_DEPLOYMENT_TARGET=$MACOSX_DEPLOYMENT_TARGET is set: never lower the kernels' target (see build.sh); unset it"
[[ $(uname -m) == arm64 ]] || die "build on Apple Silicon"
host=${$(sw_vers -productVersion)%%.*}
MIN=${MACOS_MIN:-$(sw_vers -productVersion)}
[[ $MIN =~ '^[0-9]+(\.[0-9]+)+$' && ${MIN%%.*} == $host ]] || die "MACOS_MIN=$MIN: give a version of macOS $host, e.g. $host.2"

if [[ -z ${SKIP_BUILD:-} ]]; then
  print "package.sh: ./build.sh"
  ./build.sh || die "build.sh failed"
fi
bins=(inferd ink_server ds_server nc_server load_plan decode_test spec_test spec_sample_test grammar_test json_test spill_test weights_test stephost_test lproc_test snapgap_test route_test gqmm_test mtp_table_test ds_depth_test)  # inferd, ink_server (run.sh: Inkling 2 Mini), nc_server (run.sh: NemoChonk Nano), load_plan (run.sh plan) + what release_gate.sh runs
bins=(${(u)bins} ${(f)"$(zsh tools/host_tests.sh list | cut -d' ' -f1)"})  # + every host test release_gate.sh runs (tools/host_tests.txt, R6)
bins=(${(u)bins})
for b in $bins; do [[ -x build/$b ]] || die "build/$b is missing: run ./build.sh"; done
for l in core inkling nemochonk; do [[ -f build/$l.metallib ]] || die "build/$l.metallib is missing: run ./build.sh"; done

# The target, from the files themselves
mtarget=$(xcrun metal-readobj --file-headers build/core.metallib 2>/dev/null | sed -n 's/^ *PlatformMajor: *//p' | head -1)
btarget=$(vtool -show-build build/inferd 2>/dev/null | sed -n 's/^ *minos *//p' | head -1)
btarget=${btarget%%.*}
[[ $mtarget == <-> && $btarget == <-> ]] || die "cannot read the build's macOS target (metallib '$mtarget', inferd '$btarget')"
[[ $mtarget == $btarget ]] || die "core.metallib targets macOS $mtarget but inferd targets macOS $btarget: rebuild"
[[ $mtarget == $host ]] ||
  die "the build targets macOS $mtarget on a macOS $host machine: build.sh builds for the machine's own macOS; rebuild here"
NN=$mtarget

# Provenance
commit=$(git rev-parse HEAD 2>/dev/null) || commit=unknown
dirty=$(git status --porcelain --untracked-files=no 2>/dev/null | wc -l | tr -d ' ')
(( dirty == 0 )) || print -u2 "package.sh: warning: $dirty tracked file(s) modified since $commit; BUILD-INFO records it"
NAME=inferd-$VER-macos$NN-arm64
OUT=${OUT:-$PWD/release}
mkdir -p -- "$OUT" || die "cannot create $OUT"
[[ ! -e $OUT/$NAME.tar.gz ]] || die "$OUT/$NAME.tar.gz exists; move it away first"

STAGE=$(mktemp -d "${TMPDIR:-/tmp}/inferd-package.XXXXXX") || die "mktemp failed"
trap '[[ -d $STAGE && $STAGE == */inferd-package.* ]] && rm -rf -- "$STAGE"' EXIT
D=$STAGE/inferd-$VER
mkdir -p $D/build $D/frontend $D/tools $D/third_party/mlx
for b in $bins; do cp -p build/$b $D/build/; done
cp -p build/core.metallib build/inkling.metallib build/nemochonk.metallib $D/build/
cp -p run.sh install.sh requirements.txt $D/
cp -p tools/models.zsh tools/release_gate.sh tools/ref_logits.py tools/tie_check.py tools/test_ref_logits.py $D/tools/
cp -p tools/host_tests.sh tools/host_tests.txt $D/tools/  # release_gate.sh runs the host-test list through it (R6)
mkdir -p $D/tools/testdata && cp -p tools/testdata/srvproto_golden.txt tools/testdata/sampler_golden.txt $D/tools/testdata/  # read by srvproto_test / sampler_test
# The gate harness (P3): its Python (the reference adapters live in gate/refs/; tools/ref_logits.py and tie_check.py are
# shims to them) and, when gate/tools/build.sh ran, its three harness binaries. No .mm sources ship.
mkdir -p $D/gate/refs && cp -p gate/*.py gate/README.md $D/gate/ && cp -p gate/refs/*.py gate/refs/*.md $D/gate/refs/
for b in qdump inv_dump spec_gtest ds_gen nvfp4_test nc_test; do [[ -x build/$b ]] && cp -p build/$b $D/build/; done  # nc_test: NemoChonk kernel and prefill checks (pfprof); ds_gen: the dump tool of DeepSeek's ds2047 KL set (the T2 leg); nvfp4_test: NVFP4 checks on a checkpoint
mkdir -p $D/gate/refs/corpus && cp -p gate/refs/corpus/ARCHITECTURE.md gate/refs/corpus/RESULTS.md gate/refs/corpus/EXPERIMENTS.md gate/refs/corpus/serve.py.txt $D/gate/refs/corpus/  # ref_logits.py's long prompts: the frozen corpus (0.8.1)
cp -p frontend/serve.py frontend/mongrel_kv_bridge.py frontend/structured.py frontend/vision.py frontend/vision_feature_cache.py frontend/image_decode.py frontend/gguf_view.py frontend/tokview.py $D/frontend/  # gguf_view: run.sh, a GGUF start (0.5.1)
cp -p frontend/test_hardening.py frontend/test_structured.py frontend/test_tools.py frontend/test_stream.py frontend/test_thinking_budget.py \
  frontend/test_image_decode.py frontend/test_vision.py frontend/test_served_name.py frontend/test_template.py \
  frontend/test_gguf_view.py frontend/test_vision_feature_cache.py frontend/test_vision_source_cache.py \
  frontend/test_glimmer_profile.py $D/frontend/  # run by release_gate.sh
mkdir -p $D/frontend/profiles $D/frontend/templates && cp -p frontend/profiles/*.py $D/frontend/profiles/ && cp -p frontend/templates/*.jinja $D/frontend/templates/
cp -p tools/ds_engram_tables.py $D/tools/  # run.sh: DeepSeek's Engram tables  # serve.py imports profiles (served_name, Inkling)
cp -p tools/qwen4_ple_multipliers.py $D/tools/  # run.sh names it for mlx-community Qwen4 folders (the n-gram multipliers)
cp -p tools/nc_hfview.py $D/tools/  # run.sh: NemoChonk's front-end view (tokenizer from tekken.json, template, vision config)
cp -p ../../LICENSE $D/LICENSE
cp -p third_party/mlx/LICENSE third_party/mlx/README $D/third_party/mlx/
{
  cat ../../NOTICE
  print "\nIn this binary distribution the MLX kernels are compiled into build/core.metallib; MLX's licence is"
  print "third_party/mlx/LICENSE and the vendored version and patches are listed in third_party/mlx/README."
} > $D/NOTICE
{
  print "version $VER"
  print "commit $commit"
  print "modified_files $dirty"
  print "macos_target $NN"
  print "macos_min $MIN"
  print "built_on macOS $(sw_vers -productVersion) ($(sw_vers -buildVersion)), $(xcodebuild -version 2>/dev/null | tr '\n' ' ' | sed 's/ *$//')"
  print "built_at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  print "sha256 inferd $(shasum -a 256 < build/inferd | cut -d' ' -f1)"
  print "sha256 core.metallib $(shasum -a 256 < build/core.metallib | cut -d' ' -f1)"
  print "sha256 nc_server $(shasum -a 256 < build/nc_server | cut -d' ' -f1)"
  print "sha256 nemochonk.metallib $(shasum -a 256 < build/nemochonk.metallib | cut -d' ' -f1)"
} > $D/build/BUILD-INFO
cat > $D/README.md <<EOF
# inferd $VER for macOS $NN (Apple Silicon)

A native inference engine for many AI agents at once, with an OpenAI-compatible API. Built for **macOS $NN only, $MIN or newer**:
on another macOS use the matching download or build from source (https://github.com/Incept5-AI/inferd).

\`\`\`bash
./install.sh --model 27b          # Python 3.12 venv in ~/.venvs/inferd, then Qwen3.8-27B 4-bit + its drafter into ~/models
                                  # (a complete copy in the Hugging Face cache or LM Studio is used instead: ./install.sh --list)
./run.sh start --model 27b        # sized from this Mac's memory; --dry-run prints the command lines; ./run.sh --help
curl localhost:8300/v1/chat/completions -H 'Content-Type: application/json' \\
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Hello"}]}'
./run.sh stop 8300
\`\`\`

Other models: \`--model 27b-8bit\` (64 GB+), \`--model flash-next\` (Mac Studio, 256 GB), \`--model nemochonk\` (Mistral NemoChonk Nano 95B-A7B, 96 GB+), or \`--model /path/to/checkpoint\`
with \`--draft /path/to/drafter\`: Inkling 2 Mini (32 GB+), Qwen3.6-35B-A3B, Qwen3.5 / 3.6 / 3.8 dense, Gemma-4, Muse Glimmer,
and on a Mac Studio DeepSeek V4.1 Flash (the engine server is chosen from the checkpoint). Hugging Face bf16 and GGUF checkpoints load too (\`--quant a8|a4\`; \`./run.sh plan <dir|file.gguf>\` first).
Presets: \`INFERD_PRESET=exact\` (default) or \`fast\` (8-bit KV, about twice the agents per GB); \`legacy\` = 0.4.x.

Optional check of this build on your Mac (a few minutes, no other model running):
\`PY=~/.venvs/inferd/bin/python tools/release_gate.sh ~/models/Qwen3.8-27B-4bit ~/models/Qwen3.8-27B-DFlash2\`
(its logits reference uses mlx-lm if the venv has it, \`~/.venvs/inferd/bin/pip install mlx-lm\`, else mlx-vlm).

\`build/BUILD-INFO\` records the commit, the macOS target and the binaries' hashes. Licence: Apache 2.0 (LICENSE);
third-party notices: NOTICE.
EOF
chmod 755 $D/run.sh $D/install.sh $D/tools/release_gate.sh $D/tools/host_tests.sh

# Self-containment: every file run.sh, install.sh and the gate use is present; no sources slipped in
for f in build/inferd build/ink_server build/ds_server build/nc_server build/load_plan build/core.metallib build/inkling.metallib build/nemochonk.metallib tools/nc_hfview.py frontend/templates/nemochonk.jinja frontend/profiles/nemochonk.py tools/ds_engram_tables.py tools/qwen4_ple_multipliers.py frontend/templates/deepseek-v4.1-flash.jinja frontend/templates/qwen4-35b-a3b.jinja frontend/tokview.py build/BUILD-INFO run.sh install.sh requirements.txt tools/models.zsh \
         tools/release_gate.sh tools/ref_logits.py tools/tie_check.py gate/refs/ref_logits.py gate/refs/tie_check.py gate/refs/lastref.py gate/gate.py gate/refs/corpus/ARCHITECTURE.md gate/refs/corpus/RESULTS.md gate/refs/corpus/EXPERIMENTS.md gate/refs/corpus/serve.py.txt frontend/serve.py frontend/mongrel_kv_bridge.py frontend/structured.py frontend/vision.py frontend/vision_feature_cache.py frontend/image_decode.py frontend/gguf_view.py \
         LICENSE NOTICE README.md third_party/mlx/LICENSE; do
  [[ -f $D/$f ]] || die "staging is missing $f"
done
# ... and every binary, tool and front-end test release_gate.sh names (the gate grew after this list was written once)
for f in ${(u)${(f)"$(grep -o -E 'build/[a-z_0-9]+|tools/[a-z_0-9]+\.py' tools/release_gate.sh)"}} \
         ${(u)${(f)"$(sed -n 's/^for t in \(test_[a-z_ ]*\); do$/\1/p' tools/release_gate.sh | tr ' ' '\n' | sed 's|^|frontend/|; s|$|.py|')"}}; do
  [[ $f == build/core ]] && f=build/core.metallib
  [[ -f $D/$f ]] || die "staging is missing $f (used by release_gate.sh)"
done
for f in ${(f)"$(zsh tools/host_tests.sh list | cut -d' ' -f1)"}; do  # ... and every host test it runs from the list
  [[ -x $D/build/$f ]] || die "staging is missing build/$f (tools/host_tests.txt, run by release_gate.sh)"
done
for f in ${(u)${(f)"$(grep -o -E 'frontend && [^ ]+ [a-z_0-9]+\.py|frontend && [A-Z_]+=[^ ]+ [^ ]+ [a-z_0-9]+\.py' tools/release_gate.sh | grep -o -E '[a-z_0-9]+\.py$')"}}; do
  [[ -f $D/frontend/$f ]] || die "staging is missing frontend/$f (used by release_gate.sh)"
done
# ... and every file the staged Python imports or reads by name, and every literal path run.sh / install.sh / the gate
# name (computed, not listed: the 0.8.0 Spark NemoChonk front end shipped without vision.py; ../../tools/pkg_check.py)
PKG_CHECK=../../tools/pkg_check.py
[[ -f $PKG_CHECK ]] || die "$PKG_CHECK is missing"
python3 $PKG_CHECK py $D/frontend frontend || die "the staged front end lacks a file it imports (above)"
python3 $PKG_CHECK py $D/tools tools || die "the staged tools/ lack a file they import (above)"
python3 $PKG_CHECK py $D/gate gate || die "the staged gate/ lacks a file it imports (above)"
python3 $PKG_CHECK paths $D run.sh install.sh tools/release_gate.sh || die "a shipped script names a file the release lacks (above)"
# Privacy: no builder paths or names inside any staged binary or metallib
for b in $D/build/*(.N); do
  [[ ${b:t} == BUILD-INFO ]] && continue
  hit=$(strings -a "$b" | grep -E "/home/|/Users/|jdavies|\.ts\.net" | head -3 || true)
  [[ -z $hit ]] || die "${b#$STAGE/} embeds a builder path or name: $hit"
done
srcs=($D/**/*.(metal|h|mm|cc|cpp|air)(N))
(( $#srcs == 0 )) || die "sources in the staging directory: ${srcs#$STAGE/}"

(cd $STAGE && COPYFILE_DISABLE=1 tar --uid 0 --gid 0 --uname root --gname wheel -czf "$OUT/$NAME.tar.gz" inferd-$VER) ||
  die "tar failed"
(cd $OUT && shasum -a 256 $NAME.tar.gz > $NAME.tar.gz.sha256)
print "package.sh: $OUT/$NAME.tar.gz ($(du -h $OUT/$NAME.tar.gz | cut -f1), $(tar tzf $OUT/$NAME.tar.gz | grep -vc '/$') files)"
print "package.sh: $OUT/$NAME.tar.gz.sha256: $(cut -d' ' -f1 < $OUT/$NAME.tar.gz.sha256)"
