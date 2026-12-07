// inv_dump: the gate's bit-identity invariance runs (refactor step P4; 04-quality.md section 2.1 "Invariance suite").
// Harness only: it includes the engine sources of this tree (src/qwen35.h, src/core/spill.h) unmodified, drives them the
// way the scheduler does, and runs from engine/ (cwd must hold build/core.metallib). No engine hook is needed.
//
//   inv_dump <model_dir> <tokens.txt> <out_dir> <seq> <P> <H> <R> [N]
//
// One sequence `seq` of tokens.txt ("B T" then B lines of ids). Every scenario prefills [0, P) in H-row steps and then
// feeds the tail [P, P + N) (N defaults to T - P) in R-row blocks marked spec=true (logits for every row; without
// enable_spec the state advances as for any chunk, as in qdump), writing the tail's raw bf16 logits to
// out_dir/<scenario>.bf16. Each scenario is pure data movement around the same arithmetic, so the gate requires its
// file to be byte-identical to base.bf16 (gate.py invariance):
//   base      slot 0, blocks [0, maxb) in order
//   base2     base again (run-to-run determinism)
//   requeue   preemption requeue / slot reuse: another sequence first fills slot 0 and the same blocks, then the slot
//             is reset (reset_slot, as a requeued sequence gets) and the sequence is recomputed from its tokens
//   layout    scattered KV pages: a random permutation of a 4x pool (no aligned groups), state slot 1
//   snapshot  prefix-cache resume: prefill in slot 0, blit-copy the state to snapshot slot 2 (encode_copy_slot, as the
//             scheduler does), zero slot 0, then restore 2 -> 3 and continue the tail in slot 3 on the same blocks
//   spill     SSD tier: prefill in slot 0, SpillTier::spill the P/32 blocks and the state, overwrite them with another
//             sequence, SpillTier::lookup + load into fresh blocks and slot 1, then the tail there (needs P % 32 == 0)
// INV_SCEN="base,spill" picks scenarios (base always runs first). INV_SPILL_DIR (default out_dir/spill) holds the tier.
#include <chrono>
#include <fstream>
#include <random>
#include <sstream>
#include <sys/stat.h>
#include "../../src/qwen35.h"
#include "../../src/core/spill.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static void wait_step(Qwen35& m, id<MTLCommandBuffer> cb) {
  [cb commit];
  [cb waitUntilCompleted];
  if (cb.error) { fprintf(stderr, "step: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
  for (id<MTLCommandBuffer> e : m.g.early)  // CB_SPLIT: committed earlier on the same queue, so already complete
    if (e.error) { fprintf(stderr, "early buffer: %s\n", e.error.localizedDescription.UTF8String); exit(1); }
  m.g.early.clear();
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "inv_dump");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  setvbuf(stdout, nullptr, _IONBF, 0);
  if (argc < 8) { fprintf(stderr, "usage: inv_dump <model> <tokens.txt> <out_dir> <seq> <P> <H> <R> [N]\n"); return 1; }
  @autoreleasepool {
    Gpu g("build/core.metallib");
    double t0 = now();
    Checkpoint ck(argv[1]);
    std::ifstream f(argv[2]);
    int B, T;
    f >> B >> T;
    std::vector<std::vector<int>> toks(B, std::vector<int>(T));
    for (auto& r : toks) for (auto& v : r) f >> v;
    const std::string out = argv[3];
    mkdir(out.c_str(), 0755);
    const int seq = atoi(argv[4]), P = atoi(argv[5]), H = atoi(argv[6]), R = atoi(argv[7]);
    const int N = argc > 8 ? atoi(argv[8]) : T - P;
    const int other = (seq + 1) % B;
    if (seq >= B || P < 1 || P + N > T || H < 1 || R < 1 || N < 1) { fprintf(stderr, "bad seq/P/H/R/N\n"); return 1; }
    std::string scen = knob::raw(KN::INV_SCEN) ? knob::raw(KN::INV_SCEN) : "base,base2,requeue,layout,snapshot,spill";
    const int maxb = (T + KV_BLOCK - 1) / KV_BLOCK, slots = 4, pool = 4 * maxb;
    Qwen35 m(g, ck, std::max(H, R), R, slots, pool, maxb);  // max_seqs = output rows (qdump: G * R)
    const int V = m.cfg.vocab;
    printf("loaded in %.1f s  vocab %d  seq %d (other %d)  P %d H %d R %d N %d  cb_split %d  kv8 %d  w4a8 %d\n",
           now() - t0, V, seq, other, P, H, R, N, m.cb_split, (int)m.kv8, (int)m.lin.use_w4a8);

    auto step = [&](int slot, std::vector<int>& blocks, const std::vector<int>& tk, int pos, int n, bool spec) {
      core::SeqStep w{slot, &blocks, pos, tk.data() + pos, n};
      w.spec = spec;
      const int rows = m.set_batch(core::StepHost::of({w}));
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      m.encode_step(cb, rows, 1);
      wait_step(m, cb);
    };
    auto prefill = [&](int slot, std::vector<int>& blocks, const std::vector<int>& tk, int from, int to) {
      for (int t = from; t < to; t += H) step(slot, blocks, tk, t, std::min(H, to - t), false);
    };
    auto tail = [&](int slot, std::vector<int>& blocks, const std::string& name) {
      FILE* fo = fopen((out + "/" + name + ".bf16").c_str(), "wb");
      for (int t = P; t < P + N; t += R) {
        const int k = std::min(R, P + N - t);
        step(slot, blocks, toks[seq], t, k, true);
        if (m.io.n_out != k) { fprintf(stderr, "n_out %d != %d\n", m.io.n_out, k); exit(1); }
        fwrite(m.io.logits.ptr<uint16_t>(), 2, (size_t)k * V, fo);
      }
      fclose(fo);
      printf("%-9s done (%.1f s)\n", name.c_str(), now() - t0);
    };
    auto blit = [&](auto fn) {
      id<MTLCommandBuffer> cb = [g.queue commandBuffer];
      id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder];
      fn(b);
      [b endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
    };
    auto want = [&](const char* s) { return ("," + scen + ",").find(std::string(",") + s + ",") != std::string::npos; };
    std::vector<int> A(maxb), S2(maxb), L(maxb);
    for (int j = 0; j < maxb; j++) A[j] = j, S2[j] = maxb + j;
    {
      std::vector<int> perm(pool);
      for (int i = 0; i < pool; i++) perm[i] = i;
      std::mt19937 rng(7);
      std::shuffle(perm.begin(), perm.end(), rng);
      for (int j = 0; j < maxb; j++) L[j] = perm[j];
    }

    m.reset_slot(0);
    prefill(0, A, toks[seq], 0, P);
    tail(0, A, "base");
    if (want("base2")) {
      m.reset_slot(0);
      prefill(0, A, toks[seq], 0, P);
      tail(0, A, "base2");
    }
    if (want("requeue")) {
      m.reset_slot(0);
      prefill(0, A, toks[other], 0, std::min(T, P + N));  // the previous occupant: dirty state and KV
      m.reset_slot(0);
      prefill(0, A, toks[seq], 0, P);
      tail(0, A, "requeue");
    }
    if (want("layout")) {
      m.reset_slot(1);
      prefill(1, L, toks[seq], 0, P);
      tail(1, L, "layout");
    }
    if (want("snapshot")) {
      m.reset_slot(0);
      prefill(0, A, toks[seq], 0, P);
      blit([&](auto b) { m.encode_copy_slot(b, 0, 2); m.encode_zero_slot(b, 0); });
      m.reset_slot(3);
      blit([&](auto b) { m.encode_copy_slot(b, 2, 3); });
      tail(3, A, "snapshot");
    }
    if (want("spill")) {
      if (P % KV_BLOCK) { fprintf(stderr, "spill needs P %% %d == 0\n", KV_BLOCK); return 1; }
      const std::string dir = knob::raw(KN::INV_SPILL_DIR) ? knob::raw(KN::INV_SPILL_DIR) : out + "/spill";
      SpillTier tier(m, nullptr, dir, 64.0, "inv_dump");
      m.reset_slot(0);
      prefill(0, A, toks[seq], 0, P);
      const int depth = P / KV_BLOCK;
      std::vector<int> prompt(toks[seq].begin(), toks[seq].begin() + P), pblocks(A.begin(), A.begin() + depth);
      uint64_t h = SpillTier::kSeed;
      for (int d = 0; d < depth; d++) h = SpillTier::extend(h, prompt.data() + (size_t)d * KV_BLOCK);
      if (!tier.spill(h, prompt, pblocks, 0)) { fprintf(stderr, "spill failed\n"); return 1; }
      m.reset_slot(0);
      prefill(0, A, toks[other], 0, P);  // overwrite the spilled blocks and slot
      uint64_t hl = 0;
      const SpillTier::Entry* e = tier.lookup(toks[seq], 0, depth, &hl);
      if (!e || hl != h) { fprintf(stderr, "spill lookup missed\n"); return 1; }
      m.reset_slot(1);
      std::vector<int> into(S2.begin(), S2.begin() + depth);
      if (!tier.load(*e, into, 1)) { fprintf(stderr, "spill load failed\n"); return 1; }
      printf("spill: wrote %llu bytes, read %llu\n", (unsigned long long)tier.bytes_w, (unsigned long long)tier.bytes_r);
      tail(1, S2, "spill");
    }
    printf("total %.1f s\n", now() - t0);
  }
  return 0;
}
