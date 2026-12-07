# Continuous integration: what runs where

Every push and pull request runs the tier-0 checks (the plan's T0 / S0) that need no GPU. Checks that need Apple's
neural accelerators, a model, or a CUDA GPU run on real machines through the release gate
([CONTRIBUTING.md](../CONTRIBUTING.md#release-gate)), and later on self-hosted runners (below).

## On GitHub-hosted runners

| Workflow / job | Runner | What it checks |
|---|---|---|
| `checks` / `privacy` | `ubuntu-latest` | `tools/privacy_scan.py`: the tree (contents and paths) and every commit the push or pull request adds (added lines, added paths, messages, author and committer emails) |
| `checks` / `spark-host` | `ubuntu-24.04-arm` | The Spark engine's host-only code (`src/formats/`, `tools/fp8pc_check.cpp`) builds with g++ and links; its Python byte-compiles |
| `host-tests` / `host` | `macos-15` | Host tests under ASan + UBSan (`grammar_test`, `json_test`, `spill_test`), the front-end suites, the logits-gate fixtures, `run.sh` with fake processes, the benchmark SSE client |
| `host-tests` / `lint` | `xcode-27` (macOS 27) | `core_check.sh` (`src/core/` compiles as plain C++), `exact_lint.py`, `knob_lint.py` (with `registry_test`: registry rules, presets, `docs/KNOBS.md` current), and the host-only tests of `build.sh` that need no model and no GPU: `registry_test`, `snapgap_test`, `kvelastic_test`, `mtp_table_test`, `route_test`, `lproc_test`, `srvproto_test`, `srvconn_test`, `sampler_test`, `srvloop_test`, `schedloop_test`, `stephost_test` |
| `host-tests` / `metal-build` | `xcode-27` | **Trial, not required:** `./build.sh` after downloading Xcode's Metal toolchain on the runner. See below |

### The privacy and identity scan

`tools/privacy_scan.py --list-rules` prints the rules. In general terms it rejects: the test fleet's host names (Mac
Studio, Mac mini and DGX Spark host names, mDNS `.local` / `.lan` names, ssh-alias paths), user home paths, Tailscale
addresses and tailnet names, addresses at the company's domain other than the public contact address, and API-key and
private-key shapes. Product names stay legal: "Mac mini M6" passes, a host name does not. Name machines by hardware
class instead ("a Mac Studio M5 Ultra 256 GB", "a Mac mini M5 Pro", "a Mac mini M6 32 GB", "a DGX Spark").

Commit identities must be GitHub noreply addresses (`<id>+<login>@users.noreply.github.com`; `noreply@github.com` is
accepted as the committer of a merge made on github.com). An outside contributor who commits with a public address
either rewrites the commits with their noreply address, or a maintainer adds `identity <their address>` to
`tools/privacy_allow.txt` on `main` first (merged unrebased, their commits keep their identity).

`tools/privacy_allow.txt` also lists public strings the rules would flag. It can name paths the tree scan skips
(`skip <glob>`); none is skipped today (the legacy raw-results archive under `results/`, the one skipped path, left the
tree after v0.7.2). Locally: `git config core.hooksPath tools/hooks` runs the same scan before every
push.

## What hosted runners cannot do

- **Metal kernels.** The kernels are Metal 4 and must be built on macOS 27 with Xcode's Metal toolchain (never a lower
  target: [build.sh](../backends/metal/build.sh)). The hosted `xcode-27` image (macOS 27.0, Xcode 27.0 to 27.2) does not
  include the toolchain component; the `metal-build` job downloads it (about 690 MB) and runs `./build.sh`. It is
  marked `continue-on-error` until it has passed; when it does, make it required. Even when it builds, hosted Macs are
  virtual machines without the M5's GPU neural accelerators, so no GPU test runs there.
- **Anything with a GPU or a model:** `decode_test check` against `ref_logits.py`, `spec_test`, `weights_test` (needs
  a Metal device and `core.metallib`), byte-compare legs, KL gates, served-reply checks and benchmarks. These need a
  **self-hosted macOS runner**: an M5-family Mac (or newer) on macOS 27 with Xcode and its Metal toolchain, the gate's
  model weights on local disk, and nothing else loading a model while a job runs. An M1 to M4 Mac additionally covers
  the no-neural-accelerator paths.
- **The CUDA engine.** `backends/cuda/engine/build.sh` compiles for `sm_121a` with CUDA 13, links CUTLASS and NCCL
  (`backends/cuda/fetch_deps.sh`, which needs docker) and its tests need the GPU. A hosted Linux runner has no CUDA toolkit;
  installing CUDA 13 for arm64 Linux on every run is possible in principle for a compile-only check (`nvcc -c` needs
  no GPU), but it is untested here and slow, so it is not in CI. The Spark checks need a **self-hosted arm64 Linux
  runner on a DGX Spark** (GB10, CUDA 13, docker, the gate's weights), with no serving model sharing the GPU while a
  job runs.

## Tiers that are not on GitHub yet

S1 (same-bits byte-compare or KL per touched model) and the nightly regression matrix need the self-hosted runners
above; until then they run by hand with `backends/metal/tools/release_gate.sh` and the gate tools in `backends/metal/gate/`.
