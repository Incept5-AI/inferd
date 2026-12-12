// decode_test check <model_dir> <tokens.txt> <out.bin> [chunk]
// decode_test budget                                   Metal's GPU working-set budget (GiB), for release_gate.sh
//   tokens.txt: "B T" then B lines of T token ids. All B sequences advance together in ragged steps of up to
//   `chunk` tokens each (1 = pure decode; larger exercises prefill). Writes the final logits, float32 [B, vocab].
// decode_test bench <model_dir> <B list, e.g. 1,8,16,32,64> <context L> [rows]
//   Times decode steps with every sequence at position L-1 (cache contents are irrelevant to speed). With rows > 1
//   each sequence feeds a block of that many rows ending at L-1, as a speculative verify step does.
// decode_test prefill <model_dir> <L> <chunk list, e.g. 512,1024,2048>
//   Times prefilling one sequence of L tokens in chunks.
// decode_test gemm <model_dir> <M list>
//   Times every projection shape of layers 0 (GDN) and 3 (attention).
// decode_test midsnap <model_dir> <tokens.txt> [first point]   (midsnap lane, 28 Nov: MID_SNAP=2's GPU check)
//   B sequences (B >= 2) prefill their T tokens in ONE mixed step, sequence b writing its state at point
//   k_b = first + 32 * b (default T / 2 rounded to a block) into a snapshot slot mid-step (set_mid_snaps). Reference: the same
//   sequences in fresh slots, split at their points (one step of the rows before the points, one of the rest), as without
//   mid-snap. Compares, byte for byte, every per-slot state region of each snapshot slot with the reference after its first
//   step, the merged final states with the reference's final ones, and the last-row logits. Prints SAME / DIFF per item.
#include <chrono>
#include <random>
#include <fstream>
#include <sstream>
#include "../src/qwen35.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static std::vector<int> int_list(const char* s) {
  std::vector<int> v;
  std::stringstream ss(s);
  for (std::string t; std::getline(ss, t, ',');) v.push_back(std::stoi(t));
  return v;
}

#include <mach/mach_time.h>
static double host_s() {  // CACurrentMediaTime's clock (mach_absolute_time in seconds), the base of GPUStartTime
  static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
  return (double)mach_absolute_time() * tb.numer / tb.denom * 1e-9;
}
static double run(Gpu& g, Qwen35& m, int T, int S) {
  id<MTLCommandBuffer> cb = [g.queue commandBuffer];
  const uint64_t d0 = Enc::dispatches;
  const double h0 = host_s();
  m.encode_step(cb, T, S);
  if (knob::raw(KN::COUNT_DISPATCHES)) fprintf(stderr, "dispatches per step: %llu\n", (unsigned long long)(Enc::dispatches - d0));
  const double h1 = host_s();
  [cb commit];
  [cb waitUntilCompleted];
  const double h2 = host_s();
  if (cb.error) { fprintf(stderr, "step: %s\n", cb.error.localizedDescription.UTF8String); exit(1); }
  // STEP_TIMES=1: where a step's wall time goes (host clock; GPUStart/End are on the same CACurrentMediaTime base):
  // encode, commit -> kernel start (driver), kernel start -> GPU start (scheduling / residency), GPU, GPU end -> wake.
  static const bool st = knob::on(KN::STEP_TIMES);
  if (st)
    fprintf(stderr, "step T=%d: encode %.3f ms, commit->kernel %.1f, kernel->gpu %.1f, gpu %.1f, gpu end->wake %.1f, wall %.1f\n", T,
            (h1 - h0) * 1e3, (cb.kernelStartTime - h1) * 1e3, (cb.GPUStartTime - cb.kernelStartTime) * 1e3,
            (cb.GPUEndTime - cb.GPUStartTime) * 1e3, (h2 - cb.GPUEndTime) * 1e3, (h2 - h0) * 1e3);
  return cb.GPUEndTime - cb.GPUStartTime;
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  knob::init(argc, argv, "decode_test");  // --preset, --print-config (printed after the mode ran)
  if (argc < 4 && !(argc == 2 && std::string(argv[1]) == "budget")) { fprintf(stderr, "usage: see header\n"); return 1; }
  std::string mode = argv[1];
  @autoreleasepool {
    Gpu g("build/core.metallib");
    if (mode == "budget") {  // decode_test budget: Metal's GPU working-set budget in GiB (release_gate.sh)
      printf("%.1f\n", g.dev.recommendedMaxWorkingSetSize / 1073741824.0);
      return 0;
    }
    double t0 = now();
    Checkpoint ck(argv[2]);
    if (mode == "check") {
      // An unreadable tokens file left B and T uninitialised and died in std::vector (length_error, rc 134) with no
      // message: IDEAS #103 (a driver passed the output path as the tokens file). Check the header and every id.
      std::ifstream f(argv[3]);
      if (!f) { fprintf(stderr, "check: cannot read tokens file %s\n", argv[3]); return 1; }
      int B = 0, T = 0;
      if (!(f >> B >> T) || B <= 0 || T <= 0 || (int64_t)B * T > (1 << 28)) {
        fprintf(stderr, "check: %s: header must be \"B T\" (positive, B * T <= 2^28)\n", argv[3]);
        return 1;
      }
      std::vector<std::vector<int>> toks(B, std::vector<int>(T));
      for (auto& r : toks) for (auto& v : r) if (!(f >> v)) { fprintf(stderr, "check: %s: fewer than B x T token ids\n", argv[3]); return 1; }
      // chunk "a" or "a,b": first step a tokens, then b per step
      int first = argc > 5 ? atoi(argv[5]) : 1, chunk = first;
      if (argc > 5 && strchr(argv[5], ',')) chunk = atoi(strchr(argv[5], ',') + 1);
      int maxb = (T + KV_BLOCK - 1) / KV_BLOCK;
      Qwen35 m(g, ck, B * std::max(first, chunk), B, B, B * maxb, maxb);
      printf("loaded in %.1f s\n", now() - t0);
      std::vector<int> dump_layers;  // DUMP_LAYERS=0,1,2 DUMP_FILE=x.bin: residuals after those layers, last step's rows
      if (knob::raw(KN::PLE_DUMP)) { m.dbg_ple = true; m.dbg_hx = m.g.alloc((size_t)m.max_tokens * m.cfg.hc * m.cfg.hidden * 2); m.dbg_q = m.g.alloc((size_t)m.max_tokens * m.cfg.hc * m.cfg.hidden * 2); }
      if (knob::raw(KN::DUMP_LAYERS)) { dump_layers = int_list(knob::raw(KN::DUMP_LAYERS)); m.debug_capture(dump_layers); }
      std::vector<std::vector<int>> blocks(B);
      for (int b = 0; b < B; b++) {
        m.reset_slot(b);
        for (int j = 0; j < maxb; j++) blocks[b].push_back(b * maxb + j);
      }
      int last_n = 0;
      double gsum = 0;  // GPU seconds over every step (ogq-all: speed from the same real-text runs as the bytes)
      // LOGITS_ALL=<prefix> (later steps of 1 token): every step's logits (its last row) appended to <prefix>_<b+1>.f32,
      // one file per sequence. A first step of F > 1 tokens (chunk "F,1") writes position F - 1 and then every later
      // position: KL sets with P = F - 1 score the prefill path's state through the decode rows (gap-gguf, 12 Dec).
      std::vector<std::unique_ptr<std::ofstream>> allf;
      if (const char* la = knob::raw(KN::LOGITS_ALL)) {
        if (chunk != 1) { fprintf(stderr, "check: LOGITS_ALL needs steps of 1 token after the first (chunk 1 or \"F,1\")\n"); return 1; }
        for (int b = 0; b < B; b++) allf.push_back(std::make_unique<std::ofstream>(std::string(la) + "_" + std::to_string(b + 1) + ".f32", std::ios::binary));
      }
      for (int t = 0; t < T; t += (t == 0 ? first : chunk)) {
        int n = std::min(t == 0 ? first : chunk, T - t);
        last_n = n;
        std::vector<core::SeqStep> w;
        for (int b = 0; b < B; b++) w.push_back({b, &blocks[b], t, toks[b].data() + t, n});
        gsum += run(g, m, m.set_batch(core::StepHost::of(w)), B);
        if (!allf.empty()) {
          std::vector<float> row(m.cfg.vocab);
          for (int b = 0; b < B; b++) {
            const uint16_t* lp = m.io.logits.ptr<uint16_t>() + (size_t)b * m.cfg.vocab;
            for (int v = 0; v < m.cfg.vocab; v++) { uint32_t u = (uint32_t)lp[v] << 16; memcpy(&row[v], &u, 4); }
            allf[b]->write((const char*)row.data(), row.size() * 4);
          }
        }
      }
      printf("check steps: GPU %.3f s (%d x %d tokens)\n", gsum, B, T);
      std::vector<float> lf((size_t)B * m.cfg.vocab);
      for (size_t i = 0; i < lf.size(); i++) {
        uint32_t u = (uint32_t)m.io.logits.ptr<uint16_t>()[i] << 16;
        memcpy(&lf[i], &u, 4);
      }
      std::ofstream o(argv[4], std::ios::binary);
      o.write((const char*)lf.data(), lf.size() * 4);
      if (!dump_layers.empty() && knob::raw(KN::DUMP_FILE)) {  // bf16 [last step's rows, n_layers * hidden]
        const int rows = B * last_n;
        std::ofstream d(knob::raw(KN::DUMP_FILE), std::ios::binary);
        d.write(m.hcap.ptr<char>(), (size_t)rows * dump_layers.size() * m.cfg.hidden * 2);
        printf("dumped %d rows x %zu layers\n", rows, dump_layers.size());
      }
      if (const char* pd = knob::raw(KN::PLE_DUMP)) {  // debug: the last step's PLE buffers (bf16), rows = B * last_n
        const int rows = B * last_n, H = m.cfg.hidden, HH = m.cfg.hc * H, E = m.ngram.heads * m.ple_table.W;
        auto put = [&](const char* sfx, const BufRef& b, size_t bytes) { std::ofstream d(std::string(pd) + sfx, std::ios::binary); d.write(b.ptr<char>(), bytes); };
        if (!m.ple_table.mapped.empty()) put(".emb", m.ple_host_emb(), (size_t)rows * E * 2);
        else put(".emb", m.ple_emb, (size_t)rows * E * 2);
        put(".kv", m.ple_kvout, (size_t)rows * (HH + H) * 2);
        put(".k", m.ple_k, (size_t)rows * HH * 2);
        put(".gv", m.ple_gv, (size_t)rows * HH * 2);
        if (m.dbg_ple) { put(".hx", m.dbg_hx, (size_t)rows * HH * 2); put(".q", m.dbg_q, (size_t)rows * HH * 2); }
        printf("PLE dump: %d rows, emb %d, kv %d\n", rows, E, HH + H);
      }
      printf("wrote %d x %d logits (chunk %d)\n", B, m.cfg.vocab, chunk);
    } else if (mode == "midsnap") {
      setenv("MID_SNAP", "2", 0);  // ms_tab2 is allocated at construction
      std::ifstream f(argv[3]);
      int B = 0, T = 0;
      if (!f || !(f >> B >> T) || B < 2 || T < 64) { fprintf(stderr, "midsnap: tokens file needs B >= 2, T >= 64\n"); return 1; }
      std::vector<std::vector<int>> toks(B, std::vector<int>(T));
      for (auto& r : toks) for (auto& v : r) if (!(f >> v)) { fprintf(stderr, "midsnap: short tokens file\n"); return 1; }
      const int first = argc > 4 ? atoi(argv[4]) : T / 2 / KV_BLOCK * KV_BLOCK;
      std::vector<int> k(B);
      for (int b = 0; b < B; b++) k[b] = std::min(first + KV_BLOCK * b, (T - 1) / KV_BLOCK * KV_BLOCK);
      const int maxb = (T + KV_BLOCK - 1) / KV_BLOCK;
      // slots: [0, B) merged, [B, 2B) snapshots, [2B, 3B) reference; blocks: merged [0, B maxb), reference [B maxb, 2B maxb)
      Qwen35 m(g, ck, B * T, B, 3 * B, 2 * B * maxb, maxb);
      printf("loaded in %.1f s; B %d T %d points", now() - t0, B, T);
      for (int x : k) printf(" %d", x);
      printf("\n");
      std::vector<std::vector<int>> bm(B), br(B);
      for (int b = 0; b < B; b++) {
        for (int s : {b, B + b, 2 * B + b}) m.reset_slot(s);
        for (int j = 0; j < maxb; j++) bm[b].push_back(b * maxb + j), br[b].push_back((B + b) * maxb + j);
      }
      auto logits = [&] { return std::vector<uint16_t>(m.io.logits.ptr<uint16_t>(), m.io.logits.ptr<uint16_t>() + (size_t)B * m.cfg.vocab); };
      auto slot_bytes = [&](int s) { std::string o; m.slot_regions(s, [&](char* p, size_t n) { o.append(p, n); }); return o; };
      // merged: one step, every sequence its T rows, a point each
      std::vector<core::SeqStep> w;
      for (int b = 0; b < B; b++) w.push_back({b, &bm[b], 0, toks[b].data(), T});
      int TT = m.set_batch(core::StepHost::of(w));
      std::vector<Model::MidSnap> ms;
      for (int b = 0; b < B; b++) {
        if (!m.mid_snap_ok(TT, T, k[b])) { fprintf(stderr, "midsnap: mid_snap_ok refused (T %d, row %d)\n", TT, k[b]); return 1; }
        ms.push_back({b, k[b], B + b});
      }
      m.set_mid_snaps(ms.data(), B);
      run(g, m, TT, B);
      const auto lm = logits();
      // reference: the rows before each point, then the rest (two steps, no mid-step snapshot)
      w.clear();
      for (int b = 0; b < B; b++) w.push_back({2 * B + b, &br[b], 0, toks[b].data(), k[b]});
      run(g, m, m.set_batch(core::StepHost::of(w)), B);
      std::vector<std::string> ref_pt(B);
      for (int b = 0; b < B; b++) ref_pt[b] = slot_bytes(2 * B + b);
      w.clear();
      for (int b = 0; b < B; b++) w.push_back({2 * B + b, &br[b], k[b], toks[b].data() + k[b], T - k[b]});
      run(g, m, m.set_batch(core::StepHost::of(w)), B);
      const auto lr = logits();
      int diff = 0;
      for (int b = 0; b < B; b++) {
        const bool sp = slot_bytes(B + b) == ref_pt[b], sf = slot_bytes(b) == slot_bytes(2 * B + b);
        diff += !sp + !sf;
        printf("seq %d: snapshot at %d %s (%zu bytes); final state %s\n", b, k[b], sp ? "SAME" : "DIFF", ref_pt[b].size(), sf ? "SAME" : "DIFF");
      }
      const bool sl = lm == lr;
      diff += !sl;
      printf("last-row logits %s\nMIDSNAP %s (%d differences)\n", sl ? "SAME" : "DIFF", diff ? "DIFF" : "SAME", diff);
      return diff ? 2 : 0;
    } else if (mode == "bench") {
      std::vector<int> Bs = int_list(argv[3]);
      int L = std::stoi(argv[4]), R = argc > 5 ? atoi(argv[5]) : 1;
      int Bmax = *std::max_element(Bs.begin(), Bs.end());
      int maxb = (L + KV_BLOCK - 1) / KV_BLOCK;
      Qwen35 m(g, ck, Bmax * R, Bmax, Bmax, Bmax * maxb, maxb);
      printf("loaded in %.1f s\n", now() - t0);
      std::vector<std::vector<int>> blocks(Bmax);
      // kCtxBefore readable ints in front: StepHost::add reads tok[-1], tok[-2] when ctx0 >= 2 (Flash-Next's n-gram history);
      // without the pad it read before the vector (intermittent SIGBUS in StepHost::add, 24 Nov HC_RPS=2 and 25 Nov rwn 4)
      std::vector<int> tkb(Bmax * R + core::StepHost::kCtxBefore);
      int* tk = tkb.data() + core::StepHost::kCtxBefore;
      for (int b = 0; b < Bmax; b++) {
        for (int r = 0; r < R; r++) tk[b * R + r] = 1000 + b + r;
        for (int j = 0; j < maxb; j++) blocks[b].push_back(b * maxb + j);
        // BENCH_SHARED=C: every sequence's first C tokens use sequence 0's KV blocks (a shared prefix: cascade).
        if (knob::raw(KN::BENCH_SHARED))
          for (int j = 0; j < atoi(knob::raw(KN::BENCH_SHARED)) / 32 && j < maxb; j++) blocks[b][j] = j;
      }
      // BENCH_SHUFFLE=1: scatter every sequence's blocks across the pool (a fragmented KV pool after long runs).
      if (knob::raw(KN::BENCH_SHUFFLE)) {
        std::vector<int> perm(Bmax * maxb);
        for (int i = 0; i < (int)perm.size(); i++) perm[i] = i;
        std::mt19937 rng(7);
        std::shuffle(perm.begin(), perm.end(), rng);
        for (auto& bl : blocks) for (auto& x : bl) x = perm[x];
      }
      // BENCH_VARIANTS="SKIP=moe;HC_V2=0,MOE_V2=0;..." (timing only): every variant's env settings applied in turn
      // (m.skip and Qwen35::knobs() re-read) and the B list run again, so one load times several configurations.
      std::vector<std::string> variants{""};
      if (const char* bv = knob::raw(KN::BENCH_VARIANTS)) {
        variants.clear();
        std::stringstream vs(bv);
        for (std::string v; std::getline(vs, v, ';');) variants.push_back(v);
      }
      for (auto& var : variants) {
      if (!var.empty() || variants.size() > 1) {
        std::stringstream es(var);
        for (std::string kv; std::getline(es, kv, ',');)
          if (auto eq = kv.find('='); eq != std::string::npos) setenv(kv.substr(0, eq).c_str(), kv.substr(eq + 1).c_str(), 1);
        m.skip = knob::raw(KN::SKIP) ? knob::raw(KN::SKIP) : "";
        m.knobs();
        printf("variant [%s]\n", var.c_str());
      }
      for (int B : Bs) {
        std::vector<core::SeqStep> w;
        for (int b = 0; b < B; b++) w.push_back({b, &blocks[b], L - R, &tk[b * R], R});
        const core::StepHost h = core::StepHost::of(w);
        std::vector<double> gpu, wall;
        for (int i = 0; i < 13; i++) {
          double w0 = now();
          int T = m.set_batch(h);
          double gt = run(g, m, T, B);
          if (i >= 3) { gpu.push_back(gt); wall.push_back(now() - w0); }
        }
        std::sort(gpu.begin(), gpu.end());
        std::sort(wall.begin(), wall.end());
        double s = wall[wall.size() / 2];
        printf("B=%3d L=%6d R=%d  step %7.2f ms (GPU %7.2f)  = %7.1f rows/s total, %6.1f/stream\n", B, L, R, s * 1e3,
               gpu[gpu.size() / 2] * 1e3, B * R / s, R / s);
      }
      }
    } else if (mode == "prefill") {
      int L = std::stoi(argv[3]);
      std::vector<int> chunks = int_list(argv[4]);
      int cmax = *std::max_element(chunks.begin(), chunks.end());
      int maxb = (L + KV_BLOCK - 1) / KV_BLOCK;
      Qwen35 m(g, ck, cmax, 1, 1, maxb, maxb);
      printf("loaded in %.1f s\n", now() - t0);
      std::vector<int> blocks, tk(L);
      for (int j = 0; j < maxb; j++) blocks.push_back(j);
      for (int i = 0; i < L; i++) tk[i] = 1000 + (i * 7919) % 100000;
      for (int c : chunks) {
        m.reset_slot(0);
        double w0 = now(), gpu = 0;
        for (int t = 0; t < L; t += c) {
          int n = std::min(c, L - t);
          gpu += run(g, m, m.set_batch(core::StepHost::of({{0, &blocks, t, tk.data() + t, n}})), 1);
        }
        double s = now() - w0;
        printf("prefill L=%6d chunk %5d: %7.2f s  = %7.0f tok/s (GPU %.2f s)\n", L, c, s, L / s, gpu);
      }
    } else if (mode == "followup") {
      // followup <model> <L> <B list> <chunk list>: one step of B sequences each adding a chunk of n rows after L
      // positions of history (an agent's next turn on a cached context). The KV contents are whatever the pool
      // holds: this times the step, it does not check it.
      int L = std::stoi(argv[3]);
      std::vector<int> Bs = int_list(argv[4]), chunks = int_list(argv[5]);
      int Bmax = *std::max_element(Bs.begin(), Bs.end()), cmax = *std::max_element(chunks.begin(), chunks.end());
      int maxb = (L + cmax + KV_BLOCK - 1) / KV_BLOCK;
      Qwen35 m(g, ck, Bmax * cmax, Bmax, Bmax, Bmax * maxb, maxb);
      printf("loaded in %.1f s\n", now() - t0);
      std::vector<std::vector<int>> blocks(Bmax);
      for (int b = 0; b < Bmax; b++)
        for (int j = 0; j < maxb; j++) blocks[b].push_back(b * maxb + j);
      std::vector<int> tkb(cmax + core::StepHost::kCtxBefore);  // front pad: see bench
      int* tk = tkb.data() + core::StepHost::kCtxBefore;
      for (int i = 0; i < cmax; i++) tk[i] = 1000 + (i * 7919) % 100000;
      for (int B : Bs)
        for (int c : chunks) {
          std::vector<core::SeqStep> w;
          for (int b = 0; b < B; b++) w.push_back({b, &blocks[b], L, tk, c});
          std::vector<double> t;
          for (int i = 0; i < 5; i++) {
            double w0 = now();
            run(g, m, m.set_batch(core::StepHost::of(w)), B);
            t.push_back(now() - w0);
          }
          std::sort(t.begin(), t.end());
          printf("followup L=%6d B=%2d chunk %4d: %8.1f ms per step (median of 5)\n", L, B, c, t[2] * 1e3);
        }
    } else if (mode == "gemmcmp") {
      // gemmcmp <model> <M list>: QA8 vs the default route on each 4-bit shape (first layer's weights), random
      // activations (normal plus a few outlier channels): cosine and max abs error of the bf16 outputs, then timing of
      // both routes over every layer's weights of the shape (mode 0, bf16 out).
      std::vector<int> Ms = int_list(argv[3]);
      int Mmax = *std::max_element(Ms.begin(), Ms.end());
      Qwen35 m(g, ck, Mmax, Mmax, 1, 1, 1);
      if (m.lin.qa8_kmax == 0) { m.lin.qa8_on = 1; m.lin.qa8_prepare(); }
      struct Sh { const char* name; std::vector<QLinear*> ws; };
      std::vector<Sh> shapes = {{"gdn.in_proj", {}}, {"gdn.out_proj", {}}, {"attn.in_proj", {}}, {"attn.o_proj", {}},
                                {"mlp.gate_up", {}}, {"mlp.down", {}}};
      for (auto& l : m.L) {
        shapes[l.linear ? 0 : 2].ws.push_back(&l.in_proj);
        shapes[l.linear ? 1 : 3].ws.push_back(&l.out_proj);
        shapes[4].ws.push_back(&l.gate_up);
        shapes[5].ws.push_back(&l.down);
      }
      int Kmax = 0;
      for (auto& sh : shapes) for (auto* q : sh.ws) Kmax = std::max(Kmax, q->K);
      size_t Nmax = 0;
      for (auto& sh : shapes) for (auto* q : sh.ws) Nmax = std::max<size_t>(Nmax, q->N);
      BufRef A = g.alloc((size_t)Mmax * Kmax * 2), C0 = g.alloc((size_t)Mmax * Nmax * 4), C1 = g.alloc((size_t)Mmax * Nmax * 4);
      {
        uint32_t h = 12345;
        auto rnd = [&]() { h ^= h << 13; h ^= h >> 17; h ^= h << 5; return (h & 0xffffff) / 16777216.0; };
        uint16_t* a = A.ptr<uint16_t>();
        for (size_t i = 0; i < (size_t)Mmax * Kmax; i++) {
          double u1 = std::max(rnd(), 1e-9), u2 = rnd();
          float v = (float)(sqrt(-2 * log(u1)) * cos(6.2831853 * u2));
          if ((i % Kmax) % 997 == 3) v *= 30;  // outlier channels
          uint32_t b; memcpy(&b, &v, 4);
          a[i] = (uint16_t)((b + 0x7fff + ((b >> 16) & 1)) >> 16);
        }
      }
      const int q_on = m.lin.qa8_on;
      auto run1 = [&](const QLinear& W, const BufRef& C, int M, int mode, bool qa8, int reps, const std::vector<QLinear*>* ws) {
        m.lin.qa8_on = qa8 ? 1 : 0;
        int pf = m.lin.pf8_on;
        if (qa8) m.lin.pf8_on = 0;
        id<MTLCommandBuffer> cb = [g.queue commandBuffer];
        Enc e(g, cb);
        for (int r = 0; r < reps; r++) m.gemm(e, A, ws ? *(*ws)[r % ws->size()] : W, C, M, mode);
        e.end();
        [cb commit];
        [cb waitUntilCompleted];
        m.lin.pf8_on = pf;
        return (cb.GPUEndTime - cb.GPUStartTime) / reps;
      };
      for (int M : Ms) {
        double t0s = 0, t1s = 0;
        for (auto& sh : shapes) {
          if (sh.ws.empty()) continue;
          const QLinear& W = *sh.ws[0];
          if (!m.lin.qa8_route(W, M) && !(m.lin.qa8_on = 1, m.lin.qa8_route(W, M))) { printf("M=%4d %-12s N=%6d K=%6d: not routable\n", M, sh.name, W.N, W.K); continue; }
          run1(W, C0, M, 0, false, 1, nullptr);  // bf16 outputs (MLX's qmm has no float epilogue)
          run1(W, C1, M, 0, true, 1, nullptr);
          auto bfv = [](uint16_t u) { uint32_t x = (uint32_t)u << 16; float f; memcpy(&f, &x, 4); return f; };
          const uint16_t *c0 = C0.ptr<uint16_t>(), *c1 = C1.ptr<uint16_t>();
          double dot = 0, n0 = 0, n1 = 0, mx = 0, ref = 0;
          for (size_t i = 0; i < (size_t)M * W.N; i++) {
            const double a0 = bfv(c0[i]), a1 = bfv(c1[i]);
            dot += a0 * a1, n0 += a0 * a0, n1 += a1 * a1;
            mx = std::max(mx, fabs(a0 - a1)), ref = std::max(ref, fabs(a0));
          }
          std::vector<double> ta, tb;
          int reps = std::max<int>(sh.ws.size(), 4);
          for (int i = 0; i < 5; i++) {
            ta.push_back(run1(W, C0, M, 0, false, reps, &sh.ws));
            tb.push_back(run1(W, C1, M, 0, true, reps, &sh.ws));
          }
          std::sort(ta.begin(), ta.end());
          std::sort(tb.begin(), tb.end());
          const double a = ta[2], b = tb[2];
          t0s += a * sh.ws.size(), t1s += b * sh.ws.size();
          printf("M=%4d %-12s N=%6d K=%6d  cos %.6f  maxerr %.3g (max |ref| %.3g)  default %7.3f ms (%5.1f TOPS)  QA8 %7.3f ms (%5.1f TOPS)  x%zu\n",
                 M, sh.name, W.N, W.K, dot / sqrt(n0 * n1 + 1e-30), mx, ref, a * 1e3, 2.0 * M * W.N * W.K / a / 1e12, b * 1e3,
                 2.0 * M * W.N * W.K / b / 1e12, sh.ws.size());
        }
        printf("M=%4d all 4-bit linears: default %.1f ms, QA8 %.1f ms per step (%.2fx)\n", M, t0s * 1e3, t1s * 1e3, t0s / t1s);
      }
      m.lin.qa8_on = q_on;
    } else if (mode == "gemm") {
      std::vector<int> Ms = int_list(argv[3]);
      int Mmax = *std::max_element(Ms.begin(), Ms.end());
      Qwen35 m(g, ck, Mmax, Mmax, 1, 1, 1);
      // Every layer's own weights in turn (as a real step reads them), so nothing is served from cache.
      struct Sh { const char* name; std::vector<QLinear*> ws; };
      std::vector<Sh> shapes = {{"gdn.in_proj", {}}, {"gdn.out_proj", {}}, {"attn.in_proj", {}}, {"attn.o_proj", {}},
                                {"mlp.gate_up", {}}, {"mlp.down", {}}, {"lm_head", {&m.lm_head}}};
      for (auto& l : m.L) {
        shapes[l.linear ? 0 : 2].ws.push_back(&l.in_proj);
        shapes[l.linear ? 1 : 3].ws.push_back(&l.out_proj);
        shapes[4].ws.push_back(&l.gate_up);
        shapes[5].ws.push_back(&l.down);
      }
      BufRef A = g.alloc((size_t)Mmax * 17408 * 2), C = g.alloc((size_t)Mmax * m.cfg.vocab * 2);
      for (int M : Ms) {
        double total = 0, tbytes = 0;
        for (auto& sh : shapes) {
          std::vector<double> t;
          const QLinear& w0 = *sh.ws[0];
          for (int i = 0; i < 6; i++) {
            id<MTLCommandBuffer> cb = [g.queue commandBuffer];
            Enc e(g, cb);
            int reps = std::max<int>(sh.ws.size(), 4);
            for (int r = 0; r < reps; r++) m.gemm(e, A, *sh.ws[r % sh.ws.size()], C, M, 0);
            e.end();
            [cb commit];
            [cb waitUntilCompleted];
            if (i >= 2) t.push_back((cb.GPUEndTime - cb.GPUStartTime) / reps);
          }
          std::sort(t.begin(), t.end());
          double s = t[t.size() / 2];
          double bytes = (double)w0.N * w0.K * w0.bits / 8 * (1 + (w0.bits == 16 ? 0 : 32.0 / w0.bits / 64 * 2));
          int per = sh.ws.size();
          total += s * per;
          tbytes += bytes * per;
          printf("M=%4d %-13s N=%6d K=%6d %7.3f ms %6.0f GB/s %6.1f TFLOPS  x%-2d = %6.2f ms\n", M, sh.name, w0.N,
                 w0.K, s * 1e3, bytes / s / 1e9, 2.0 * M * w0.N * w0.K / s / 1e12, per, s * per * 1e3);
        }
        printf("M=%4d all linear layers: %.1f ms per step (%.1f GB, %.0f GB/s; bandwidth floor %.1f ms)\n", M, total * 1e3,
               tbytes / 1e9, tbytes / total / 1e9, tbytes / 1.14e12 * 1e3);
      }
    }
  }
  if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel name over the whole run, largest first
    std::vector<std::pair<double, std::string>> v;
    double tot = 0;
    for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
    std::sort(v.rbegin(), v.rend());
    for (size_t i = 0; i < v.size() && i < 25; i++) printf("%9.2f ms %5.1f%%  %s\n", v[i].first, 100 * v[i].first / tot, v[i].second.c_str());
  }
  knob::print_if_requested();
  return 0;
}
