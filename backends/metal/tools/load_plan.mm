// load_plan: the dry-run start-up planner (loaders lane, 28 Nov; `run.sh plan` calls it). Reads checkpoint headers
// only (no weight bytes, no model) and prints, for each --quant choice that applies to the checkpoint, the stored
// weight size, the estimated start-up time, whether it fits the machine's Metal budget, and the KV headroom it leaves
// (tokens and 16k agents) under `exact` (bf16 KV) and `fast` (KV8), with run.sh's sizing for the machine class.
//   build/load_plan <model dir> [--machine this|m6|m5pro|studio] [--budget GiB] [--agents N] [--snapshots N]
//                   [--disk GBps] [--quant-rate GiBps]
// Estimates from measured rates (results/loaders-2026-11-28, s4m on a Mac mini M5 Pro): reads at --disk (default 2.5 GB/s:
// cache hits read 27.3 GB in 13.7 s and 14.4 GB in 8.1 s including set-up), conversion at --quant-rate (default 4
// GiB/s of bf16, pipelined; GGUF dequantisation included), scratch 2 GiB. Measured start-ups for the 27B UD-Q4_K_M
// GGUF on the M5 Pro (s5c): a4 6.7 s, a8 6.2 s to a loaded model (was 51.8 / 71.4 s before the pipeline and packing). The server's own `memory:` line is the truth; this is for choosing an option before starting.
#include <cstdio>
#include <string>
#include "../src/registry.h"

int main(int argc, char** argv) {
  knob::init(argc, argv, "load_plan");
  if (argc < 2) { fprintf(stderr, "usage: load_plan <model dir> [--machine this|m6|m5pro|studio] [--budget GiB] [--agents N] [--snapshots N] [--disk GBps] [--quant-rate GiBps]\n"); return 2; }
  std::string dir = argv[1], machine = "this";
  double budget = 0, disk = 2.5, qrate = 0;  // 0: measured per width (below)
  int agents = 0, snaps = -1;
  for (int i = 2; i + 1 < argc; i += 2) {
    std::string a = argv[i], v = argv[i + 1];
    if (a == "--machine") machine = v;
    else if (a == "--budget") budget = knob_num("--budget", v.c_str(), 1, 1 << 20);
    else if (a == "--agents") agents = (int)knob_int("--agents", v.c_str(), 1, 4096);
    else if (a == "--snapshots") snaps = (int)knob_int("--snapshots", v.c_str(), 0, 1 << 16);
    else if (a == "--disk") disk = knob_num("--disk", v.c_str(), 0.01, 1000);
    else if (a == "--quant-rate") qrate = knob_num("--quant-rate", v.c_str(), 0.01, 1000);
    else { fprintf(stderr, "load_plan: unknown option %s\n", a.c_str()); return 2; }
  }
  const double G = 1073741824.0;
  double ram = 0;
  if (!budget) {
    if (machine == "m6") budget = 25.0, ram = 32;
    else if (machine == "m5pro") budget = 51.8, ram = 64;
    else if (machine == "studio") budget = 222.7, ram = 256;
    else {
      @autoreleasepool {
        id<MTLDevice> d = MTLCreateSystemDefaultDevice();
        budget = d.recommendedMaxWorkingSetSize / G;
      }
      uint64_t m = 0; size_t l = sizeof m; sysctlbyname("hw.memsize", &m, &l, nullptr, 0); ram = m / G;
    }
  }
  if (!ram) ram = budget < 30 ? 32 : budget < 60 ? 64 : budget < 120 ? 128 : 256;
  // run.sh sizing(): agents and snapshots per RAM class
  int run_n = ram < 48 ? 16 : ram < 256 ? 16 : 64, run_s = ram < 48 ? 8 : ram < 128 ? 30 : ram < 256 ? 30 : 192;
  if (agents) { run_n = agents; if (snaps < 0) run_s = ram < 48 ? agents : 2 * agents; }
  if (snaps >= 0) run_s = snaps;
  const double margin = budget > 64 ? 0.12 * budget : 1.5;
  double scratch = 2.0;

  setenv("LOAD_QUANT", "0", 1);
  Checkpoint ck(dir);
  const Qwen35Config cfg(ck.config);
  const bool hf = ck.src->kind().find("hf-") != std::string::npos;  // Checkpoint::open renamed it already
  // what the engine loads: everything but the vision tower (the front end's) and, outside Flash-Next, the MTP head
  auto served = [&](const std::string& k) {
    return k.find("vision_tower.") == std::string::npos && k.find("model.visual.") == std::string::npos &&
           (cfg.qwen4 || k.rfind("mtp.", 0) != 0);
  };
  size_t file_bytes = 0, bf16_lin = 0, other = 0, quantised = 0, ngram = 0, mtp = 0;
  int64_t lin_rows_k = 0;  // sum of N * K over bf16 linears (elements)
  for (auto& [k, ti] : ck.t) {
    if (!served(k)) continue;
    file_bytes += ti.nbytes;
    if (k.find("ngram_embedding") != std::string::npos) ngram += ti.nbytes;  // Qwen4's PLE n-gram table (+ scales / biases)
    if (k.rfind("mtp.", 0) == 0) mtp += ti.nbytes;                           // Qwen4's MTP head (loaded only with MTP=1)
    const bool lin = ti.dtype == "BF16" && ti.shape.size() == 2 && k.size() > 7 && k.compare(k.size() - 7, 7, ".weight") == 0 && ti.shape[1] % 64 == 0;
    if (lin) { bf16_lin += ti.nbytes; lin_rows_k += ti.shape[0] * ti.shape[1]; }
    else if (ti.dtype == "U32" || k.find(".scales") != std::string::npos || k.find(".biases") != std::string::npos) quantised += ti.nbytes;
    else other += ti.nbytes;
  }
  // NVIDIA NVFP4 (nvfp4-mac): the routed experts load natively (not in ck.t; GPU memory at their repacked size) and
  // the FP8 n-gram table is always read from the checkpoint per step (never GPU memory, so not in the weights)
  size_t nv_native = 0, ngram_fp8 = 0;
  if (const formats::Qwen4HfSource* nv = ck.nv_native()) {
    for (auto& [c, s] : nv->nv_src) nv_native += (size_t)s.E * s.N * formats::nvfp4::row_bytes(s.K);
    for (auto& [p, f] : nv->ng_fp8) ngram_fp8 += f.shards.size() * (size_t)(f.R * f.W);
    file_bytes += nv_native;
    other += nv_native;
  }
  // GGUF_NATIVE (a Qwen4 GGUF on the 32 GB class: run.sh's default there): the routed experts load in their stored
  // blocks from the GGUF, so they are not in ck.t either (a conversion-cache hit holds only the rest). Before q4opt
  // (19 Dec) they were not counted: the plan on a 32 GB M6 read 13.6 GiB of weights (2.9 without the n-gram table) where
  // the engine allocates ~19, so run.sh's drafter memory guard passed every start and --agents 16 failed with "no room
  // for a KV pool" (cmp-tfsp r2910 / r2971). Their GPU memory is their stored size (src/moe.h native_bytes).
  size_t gg_native = 0;
  if (const formats::GgufQwen4Source* gq = ck.gguf_native()) {
    for (auto& [c, s] : gq->native_src) {
      const size_t b = gq->native_bytes(gq->native_stack({c}));
      gg_native += b;
      if (c.rfind("mtp.", 0) == 0) mtp += b;  // the MTP head's experts: GPU memory only when it drafts
    }
    file_bytes += gg_native;
    other += gg_native;
  }
  const bool gg = ck.src->kind().find("gguf") != std::string::npos;
  // Scratch on that path, from the engine's own memory lines (Mac mini M6 32 GB, UD-IQ4_XS): at PREFILL_STEP 1,024 model + state
  // + scratch 21.8 GiB at 32 slots (r3086) and 20.6 at 2 slots with the MTP head (r3122) = 19.0 of weights (as counted
  // above) + state + ~0.85; at 2,048 rows the same 1-agent start used 1.35 GiB more (r3128, no room left for KV). So
  // 0.85 GiB up to 1,024 rows and 1.35 GiB a 1,024 rows above, capped at 4. Only this path: other checkpoints keep the
  // 2 GiB the guard was set against.
  if (gg_native && cfg.qwen4) {
    const double rows = knob::present(KN::PREFILL_STEP) && knob::i(KN::PREFILL_STEP) > 0 ? knob::i(KN::PREFILL_STEP) : 8192;
    scratch = std::min(4.0, 0.85 + 1.35 * std::max(0.0, rows - 1024) / 1024);
  }
  size_t read_bytes = file_bytes;  // what a cold start reads: a GGUF's own (4-6 bit) bytes, not the bf16 view
  if (gg) { struct stat st; if (stat(dir.c_str(), &st) == 0) read_bytes = (size_t)st.st_size; }
  const std::string fam = family_for(ck.config);
  printf("load_plan: %s\n  %s checkpoint, family %s, %zu tensors, %.1f GiB served (%.1f GiB bf16 linears, %.1f GiB already quantised, %.1f GiB other)\n",
         dir.c_str(), gg ? "GGUF (llama.cpp)" : hf ? "HF-named" : "MLX-named", fam.c_str(), ck.t.size(), file_bytes / G, bf16_lin / G, quantised / G, other / G);
  printf("  machine: %s, Metal budget %.1f GiB, margin %.1f, scratch ~%.1f; run.sh sizing: %d agents, %d snapshots\n",
         machine.c_str(), budget, margin, scratch, run_n, run_s);
  setenv("KV8", "0", 1);
  const core::CacheLayout lx = cfg.cache_layout(false, false);
  const core::CacheLayout lf = cfg.cache_layout(true, false);
  const double slot = lx.slot_bytes() / G;
  struct Row { const char* q; int bits; const char* exact; };
  std::vector<Row> rows = {{gg ? "bf16" : "keep", 0, gg ? "GGUF dequantised to bf16 (one rounding a value; llama.cpp computes in fp32)" : quantised ? "exact (the checkpoint's own format)" : "exact (bf16)"}};
  if (bf16_lin) { rows.push_back({"a8", 8, gg ? "LOSSY: GGUF -> bf16 -> MLX 8-bit" : "LOSSY vs bf16 (MLX 8-bit rule)"}); rows.push_back({"a4", 4, gg ? "LOSSY: GGUF -> bf16 -> MLX 4-bit" : "LOSSY vs bf16 (== mlx-community 4-bit bytes)"}); }
  printf("\n  %-6s %9s %9s %9s %9s %5s %14s %14s  %s\n", "--quant", "weights", "cold(s)", "convert", "cached(s)", "fits", "KV exact tok", "KV fast tok", "exactness");
  std::vector<std::string> notes;
  for (auto& r : rows) {
    const double wb = r.bits ? (other + quantised + (double)lin_rows_k * r.bits / 8 + (double)lin_rows_k / 64 * 4) / G : file_bytes / G;
    // measured 28 Nov (a Mac mini M5 Pro, 27B GGUF -> MLX, results/loaders-2026-11-28 s5c): with the pipelined converter
    // (3 workers) 50.1 GiB of bf16 converted alongside the read in ~6 s of wall; 4 GiB/s keeps a margin for slower Macs
    const double rate = qrate > 0 ? qrate : 4.0;
    const double conv = r.bits ? bf16_lin / G / rate : 0;
    const double start = read_bytes / 1e9 / disk + conv + 3.0;  // + ~3 s of GPU passes and set-up
    // from the conversion cache (written when cold > LOAD_BUDGET_S): the converted bytes, no conversion
    const double budget_s = knob::strictf(KN::LOAD_BUDGET_S);
    const double cached = r.bits && start > budget_s ? wb * G / 1e9 / disk + 3.0 : start;
    // GPU memory of those weights: without the n-gram table when the engine leaves it on the SSD (over RAM / 4, PLE_SSD
    // auto) and without the MTP head (loaded only when it drafts), as run.sh's q4_auto_mem counts them
    const double gpu_w = wb - (ngram > ram * G / 4 ? ngram : 0) / G - (cfg.qwen4 ? mtp : 0) / G;
    const double kv = budget - margin - scratch - gpu_w - (run_n + run_s) * slot;
    const double tx = kv > 0 ? kv * G / lx.block_bytes() * lx.page_tokens : 0, tf = kv > 0 ? kv * G / lf.block_bytes() * lf.page_tokens : 0;
    char ex[32], fa[32];
    snprintf(ex, sizeof ex, "%.0fk (%.0fx16k)", tx / 1000, tx / 16384);
    snprintf(fa, sizeof fa, "%.0fk (%.0fx16k)", tf / 1000, tf / 16384);
    printf("  %-6s %7.1f G %9.0f %9.0f %9.0f %5s %14s %14s  %s\n", r.q, wb, start, conv, cached, kv > 0 ? "yes" : "NO", kv > 0 ? ex : "-", kv > 0 ? fa : "-", r.exact);
    if (cached < start)
      notes.push_back(std::string("--quant ") + r.q + ": the first start converts (~" + std::to_string((int)(start + 0.5)) +
                      " s, over the " + std::to_string((int)budget_s) + " s budget) and writes the conversion cache; later starts ~" +
                      std::to_string((int)(cached + 0.5)) + " s from it (LOAD_CACHE=auto)");
  }
  for (auto& n : notes) printf("  %s\n", n.c_str());
  printf("\n  state per slot %.2f MiB (x %d agents + %d snapshots); KV per 32-token block %.2f MiB exact / %.2f MiB fast (KV8)\n",
         slot * 1024, run_n, run_s, lx.block_bytes() / 1048576.0, lf.block_bytes() / 1048576.0);
  // run.sh's drafter memory guard reads this: the engine leaves the table on the SSD when it is over RAM / 4 (PLE_SSD
  // auto, models/qwen4: 11.9 GiB of Qwen4-35B-A3B's 4-bit table on a 32 GB Mac), so it is not GPU memory there
  if (ngram) printf("  PLE n-gram table %.2f GiB (in the weights above; left on the SSD when over RAM / 4: PLE_SSD)\n", ngram / G);
  if (nv_native) printf("  NVFP4 routed experts %.2f GiB, native (in the weights above)\n", nv_native / G);
  if (gg_native) printf("  GGUF routed experts %.2f GiB in their stored blocks (GGUF_NATIVE; in the weights above)\n", gg_native / G);
  if (ngram_fp8) printf("  PLE n-gram table (FP8, %.2f GiB) read from the checkpoint per step: not GPU memory\n", ngram_fp8 / G);
  if (cfg.qwen4 && mtp) printf("  MTP head %.2f GiB (in the weights above; loaded only when it drafts: MTP=1)\n", mtp / G);
  printf("  start: run.sh start --model %s [--quant <row>] [--preset exact|fast]; a LOSSY row is never a preset default\n", dir.c_str());
  return 0;
}
