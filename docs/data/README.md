# Benchmark data

The measurements behind [BENCHMARKS.md](../BENCHMARKS.md), as CSV files, one row per run (or per measured cell where
a run reports several). Every row was measured by us on our own machines, on a released inferd build (0.5.1 to 0.8.0)
or a labelled development build of the 0.8.0 line. Nothing here is a competitor's figure; other engines are summarised in a few lines in
[BENCHMARKS.md](../BENCHMARKS.md#7-other-engines-overview).

| Folder | Files | What |
|---|---|---|
| [speed/](speed/) | `agents.csv`, `single_stream.csv`, `long_context.csv`, `capacity.csv` | many agents at once, one stream, needle tests at long context, how many sessions fit |
| [quality/](quality/) | `totals.csv`, `items.csv`, `vision.csv`, `functional.csv` | HLE-lite, the 120-test and the 48-test (each arm's totals, and per-item correctness), image checks, functional checks |
| [fidelity/](fidelity/) | `kl.csv` | KL divergence against a reference, with panel size and estimator |

Each folder has a README that explains its columns and harnesses.

## Rules every file follows

- **Which builds.** `release` is the inferd version that ran: the published tarball, or a build of a source tree
  identical to the tagged one (its `notes` say so). From 0.8.0 the files also carry rows measured on development
  builds of a release line, labelled `0.8.0 line (development build <commit>)`: for example the NemoChonk models,
  which were measured while their support was written and ship in 0.8.0. Such a row says what that build did, not
  necessarily what the release does. Rows marked `preview, still in testing` in `notes` are early figures for a model
  whose support is not finished. Older candidates, branch builds and unshipped work are not here.
- **Machines are named by class** (`Mac mini M5 Pro 64 GB`, `Mac Studio M5 Ultra 512 GB`, `DGX Spark (GB10) 128 GB`,
  `2 x DGX Spark (GB10), TP=2`). Two machines of the same class can differ by a few percent.
- **Checkpoints** are named by their public Hugging Face repository and quantisation where it was recorded, else by
  model and format.
- **Presets.** `exact` is the default; `fast` is the opt-in preset of approximations that pass the KL gate
  ([PRESETS.md](../PRESETS.md)). No `legacy` rows.
- **Copied, not computed.** Values are copied from the run's own result file. Where a row is a mean of several runs,
  `notes` says so and how many.
- **`source_id`** ties each row to its raw result file in our records. The raw files themselves stay private (they
  carry machine names and paths); ask in an issue if you need a run's raw output.
- **Noise.** Apple Silicon runs vary by several percent from run to run; compare cells measured in the same session.
  HLE-lite gaps under about 4 points between two arms are noise.
