// glm5f_test check <model_dir> <tokens.txt> <out.bin>: GLM-5.3-Flash first light (src/glm5f.h). Writes each sequence's
// last-token logits as float32 [B][V], the format of decode_test check, for tools/ref_logits.py compare / compare-bin.
#include <random>
#include <chrono>
#include <fstream>
#include <functional>
#include "tokfile.h"  // checked token-file reads (IDEAS #103)
#include "../src/glm5f_eng.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char** argv) {
  knob::init(argc, argv, "glm5f_test");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  // check: the streaming whole-prompt forward (layer-major). step: the resident stepping engine (src/glm5f_eng.h),
  // every sequence prefilled together in ragged chunks of [chunk] rows each (default 256), caches in slots.
  // decode: stepping engine, prefill every sequence (one chunk of T rows each), then argv[5] greedy decode steps
  // over all B sequences together; prints ms per step (G5_PROF=1: per-section wall times).
  // pfbench: the prefill bar's twin (flash-hy4/scripts/ref_prefill.py): fresh random tokens, a fresh slot, chunked
  // prefill of [chunk] rows per step through the stepping engine (the server's path), one warm-up first.
  //   glm5f_test pfbench <model> <T,T,...> <chunk> [B:T,...]
  // dcbench: decode at a real prefilled context: for each B, B fresh random T-token prompts (chunked prefill, one
  // sequence at a time, [chunk] rows a step), then [steps] greedy decode steps over all B together.
  //   glm5f_test dcbench <model> <B,B,...> <T> <steps> [chunk=4096]
  if (argc >= 6 && std::string(argv[1]) == "dcbench") {
    @autoreleasepool {
      std::vector<int> Bs;
      for (std::string a = argv[3]; !a.empty();) { size_t j = a.find(','); Bs.push_back(atoi(a.substr(0, j).c_str())); a = j == std::string::npos ? "" : a.substr(j + 1); }
      const int T = atoi(argv[4]), steps = atoi(argv[5]), chunk = argc > 6 ? atoi(argv[6]) : 4096;
      int maxB = 1;
      for (int b : Bs) maxB = std::max(maxB, b);
      Gpu g("build/core.metallib");
      Checkpoint ck(argv[2]);
      Glm5Flash m(g, ck);
      G5Engine eng(m, maxB, (T + steps + 255) / 256 * 256, std::max(chunk, maxB));
      printf("engine resident: %d layers, %.1f GiB\n", eng.NL, g.dev.currentAllocatedSize / 1073741824.0);
      std::mt19937 rng(4321);
      for (int B : Bs) {
        std::vector<std::vector<int>> toks(B, std::vector<int>(T));
        for (auto& r : toks) for (auto& v : r) v = 1000 + (int)(rng() % 99000);
        // G5_SKIPS="-;bdpart;-;..." (timing only): repeat prefill + decode per skip set (G5Engine::on; "-" = nothing
        // skipped; the prefill always runs unskipped, so every set decodes from the same state). Unset: one run.
        std::vector<std::string> sets{""};
        if (getenv("G5_SKIPS")) { sets.clear(); std::string a = getenv("G5_SKIPS");
          for (size_t i = 0; i <= a.size();) { size_t j = a.find(';', i); if (j == std::string::npos) j = a.size(); sets.push_back(a.substr(i, j - i)); i = j + 1; } }
        // G5_SHAPES="-;gu=n4_r2;dn=n2_r2,dnp=1;...;best" (23 Nov, read shapes: same bits, so every set must print the same
        // picks): repeat prefill + decode per G5_SHAPE set. "-" = the defaults; "best" = for each family (the set's first
        // key: gu, dn, qf, ...) the fastest set seen so far, joined, when it beat the fastest "-" run.
        const bool shapes = getenv("G5_SHAPES") && !getenv("G5_SKIPS");
        std::map<std::string, std::pair<double, std::string>> fam_best;
        double base_ms = 1e30;
        if (shapes) { sets.clear(); std::string a = getenv("G5_SHAPES");
          for (size_t i = 0; i <= a.size();) { size_t j = a.find(';', i); if (j == std::string::npos) j = a.size(); sets.push_back(a.substr(i, j - i)); i = j + 1; } }
        for (std::string set : sets) {
        if (shapes) {
          if (set == "best") {
            set = "";
            for (auto& [k, v] : fam_best) if (v.first < base_ms) set += (set.empty() ? "" : ",") + v.second;
            if (set.empty()) set = "-";
          }
          Glm5Flash::shape() = Glm5Flash::parse_shape(set == "-" ? "" : set.c_str());
        } else
        if (!set.empty()) G5Engine::skip() = "";
        std::vector<std::vector<float>> last(B);
        const double tp = now();
        for (int b = 0; b < B; b++) {
          eng.reset_slot(b);
          for (int p = 0; p < T; p += chunk) {
            const int n = std::min(chunk, T - p);
            auto lg = eng.step({{b, p, toks[b].data() + p, n}});
            if (p + n == T) last[b] = lg[0];
          }
        }
        const double pf = now() - tp;
        if (!set.empty() && !shapes) G5Engine::skip() = set == "-" ? "" : "," + set + ",";
        std::vector<int> nx(B);
        double td = 0;
        if (Enc::prof) Enc::prof->clear();
        // picks: FNV-1a over every step's input tokens and the last step's picks (pipelined == host loop when equal)
        uint64_t ph = 1469598103934665603ull;
        auto hp = [&](int t) { ph = (ph ^ (uint32_t)t) * 1099511628211ull; };
        for (int b = 0; b < B; b++) {
          const auto& l = last[b];
          nx[b] = (int)(std::max_element(l.begin(), l.end()) - l.begin());
        }
        // G5_PIPE=1 (default): one command buffer a step, GPU argmax into a 2-slot pick ring that feeds the next step,
        // step n + 1 committed before step n's picks are read (refactor P19d). 0: host logits + host argmax.
        static const bool pipe = knob::i(KN::G5_PIPE) && !Enc::prof;
        if (pipe) {
          BufRef ring[2] = {BufRef(g.alloc(B * 4)), BufRef(g.alloc(B * 4))}, first(g.alloc(B * 4));
          auto mk = [&](int s, const int* tk) {
            std::vector<G5Engine::Work> w;
            for (int b = 0; b < B; b++) w.push_back({b, T + s, tk ? tk + b : nullptr, 1});
            return w;
          };
          for (int b = 0; b < B; b++) hp(nx[b]);
          memcpy(first.ptr<int>(), nx.data(), B * 4);
          eng.step(mk(0, nx.data()), &first, &ring[0]);
          eng.wait_last();  // the first decode step compiles pipelines
          const double t1 = now();
          for (int s = 1; s < steps; s++) {
            eng.step(mk(s, nullptr), &ring[(s - 1) & 1], &ring[s & 1]);
            eng.wait_prev();  // step s - 1 done: its picks are this step's inputs
            for (int b = 0; b < B; b++) hp(ring[(s - 1) & 1].ptr<int>()[b]);
          }
          eng.wait_last();
          td = now() - t1;
          for (int b = 0; b < B; b++) hp(ring[(steps - 1) & 1].ptr<int>()[b]);
        } else {
          for (int s = 0; s < steps; s++) {
            std::vector<G5Engine::Work> w;
            if (s > 0)
              for (int b = 0; b < B; b++) {
                const auto& l = last[b];
                nx[b] = (int)(std::max_element(l.begin(), l.end()) - l.begin());
              }
            for (int b = 0; b < B; b++) { w.push_back({b, T + s, &nx[b], 1}); hp(nx[b]); }
            const double t1 = now();
            auto lg = eng.step(w);
            if (s > 0) td += now() - t1;  // the first decode step compiles pipelines
            for (int b = 0; b < B; b++) last[b] = lg[b];
          }
          for (int b = 0; b < B; b++) hp((int)(std::max_element(last[b].begin(), last[b].end()) - last[b].begin()));
        }

        printf("{\"engine\": \"inferd glm5f\", \"B\": %d, \"T\": %d, \"steps\": %d, \"prefill_s\": %.1f, \"ms_per_step\": %.2f, \"tok_s_per_stream\": %.1f, \"tok_s_total\": %.1f, \"pipe\": %d, \"picks\": \"%016llx\"%s%s%s}\n",
               B, T, steps - 1, pf, td / (steps - 1) * 1e3, (steps - 1) / td, B * (steps - 1) / td, (int)pipe,
               (unsigned long long)ph, set.empty() ? "" : shapes ? ", \"shape\": \"" : ", \"skip\": \"", set.c_str(), set.empty() ? "" : "\"");
        fflush(stdout);
        if (shapes) {
          const double ms = td / (steps - 1) * 1e3;
          if (set == "-") base_ms = std::min(base_ms, ms);
          else if (set.find('=') != std::string::npos) {
            const std::string fam = set.substr(0, set.find('='));
            auto it = fam_best.find(fam);
            if (it == fam_best.end() || ms < it->second.first) fam_best[fam] = {ms, set};
          }
        }
        if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel over the decode steps (each dispatch alone), largest first
          std::vector<std::pair<double, std::string>> v;
          double tot = 0;
          for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
          std::sort(v.rbegin(), v.rend());
          fprintf(stderr, "decode kernels B=%d T=%d steps=%d: total GPU %.1f ms\n", B, T, steps, tot);
          for (auto& [ms, k] : v) fprintf(stderr, "  %9.2f ms %5.1f%%  %s\n", ms, 100 * ms / tot, k.c_str());
        }
        }  // skip sets
      }
    }
    return 0;
  }
  // invstep (refactor P20, batch invariance of decode-shaped steps): B sequences from <tokens.txt>, each prefilled ALONE
  // in 256-row chunks up to position PF (the same work whatever the grouping), then teacher-forced decode steps of one
  // row a sequence from PF to T, with the sequences run in groups of g (one group a batch, one row each a step) for
  // every g in <g,g,...>. Per g and sequence: FNV-1a over every decode step's bf16 logits, and the last step's logits
  // (f32 [B][V]) in <out_prefix>-g<g>.bin. Every g must give every sequence the same hash.
  //   glm5f_test invstep <model> <tokens.txt> <out_prefix> <g,g,...> [PF=2048]
  if (argc >= 6 && std::string(argv[1]) == "invstep") {
    @autoreleasepool {
      std::vector<int> Gs;
      for (std::string a = argv[5]; !a.empty();) { size_t j = a.find(','); Gs.push_back(atoi(a.substr(0, j).c_str())); a = j == std::string::npos ? "" : a.substr(j + 1); }
      std::ifstream f(argv[3]);
      int B, T;
      if (!tok_header(f, argv[3], B, T)) return 1;
      std::vector<std::vector<int>> toks(B, std::vector<int>(T));
      for (auto& r : toks) if (!tok_ids(f, argv[3], r)) return 1;
      const int PF = argc > 6 ? atoi(argv[6]) : 2048;
      int maxG = 1;
      for (int gg : Gs) maxG = std::max(maxG, std::min(gg, B));
      Gpu g("build/core.metallib");
      Checkpoint ck(argv[2]);
      Glm5Flash m(g, ck);
      G5Engine eng(m, maxG, (T + 255) / 256 * 256, std::max(256, maxG));
      printf("engine resident: %d layers, %.1f GiB; B=%d T=%d PF=%d\n", eng.NL, g.dev.currentAllocatedSize / 1073741824.0, B, T, PF);
      for (int G : Gs) {
        G = std::min(G, B);
        std::vector<uint64_t> h(B, 1469598103934665603ull);
        std::vector<float> all((size_t)B * m.V);
        const double t0 = now();
        double td = 0;
        int nsteps = 0;
        for (int b0 = 0; b0 < B; b0 += G) {
          const int n = std::min(G, B - b0);
          for (int i = 0; i < n; i++) {  // prefill alone: slot i holds sequence b0 + i
            eng.reset_slot(i);
            for (int p = 0; p < PF; p += 256) eng.step({{i, p, toks[b0 + i].data() + p, std::min(256, PF - p)}});
          }
          for (int t = PF; t < T; t++) {
            std::vector<G5Engine::Work> w;
            for (int i = 0; i < n; i++) w.push_back({i, t, toks[b0 + i].data() + t, 1});
            const double t1 = now();
            auto o = eng.step(w);
            td += now() - t1, nsteps++;
            for (int i = 0; i < n; i++) {
              for (float v : o[i]) { uint32_t u; memcpy(&u, &v, 4); h[b0 + i] = (h[b0 + i] ^ (u >> 16)) * 1099511628211ull; }
              if (t == T - 1) memcpy(all.data() + (size_t)(b0 + i) * m.V, o[i].data(), (size_t)m.V * 4);
            }
          }
        }
        printf("{\"invstep\": %d, \"B\": %d, \"T\": %d, \"PF\": %d, \"s\": %.1f, \"ms_per_step\": %.2f, \"hash\": [", G, B, T, PF,
               now() - t0, td / std::max(1, nsteps) * 1e3);
        for (int b = 0; b < B; b++) printf("%s\"%016llx\"", b ? ", " : "", (unsigned long long)h[b]);
        printf("]}\n");
        fflush(stdout);
        const std::string out = std::string(argv[4]) + "-g" + std::to_string(G) + ".bin";
        std::ofstream o(out, std::ios::binary);
        o.write((const char*)all.data(), all.size() * 4);
      }
    }
    return 0;
  }
  // packstep (GLM-F packing, 23 Nov; DS_CLASS_PACK's ragged test for GLM-F): is a prefill chunk's every row the same
  // when other requests' chunks share its step? Groups of items "ctx:len" ('/' between groups, ',' between items).
  // Item i of a group uses slot i and sequence i % B of <tokens.txt>: prefilled ALONE in 256-row steps to ctx, then
  // its chunk [ctx, ctx + len) is stepped either ALONE (one step an item) or PACKED (one step, items in the given
  // order, each cut exactly as alone), then TAIL teacher-forced one-row steps alone (the state the chunk wrote).
  // Per item: FNV-1a over each chunk row's final streams (last_X [R][4][D] bf16), the chunk's logits, and the tail's
  // logits; the first differing chunk row. Every item must say "same" for a route to be packable.
  //   glm5f_test packstep <model> <tokens.txt> <groups> [tail=4]
  if (argc >= 5 && std::string(argv[1]) == "packstep") {
    @autoreleasepool {
      std::vector<std::vector<std::pair<int, int>>> groups(1);
      for (std::string a = argv[4]; !a.empty();) {
        size_t j = a.find_first_of(",/");
        std::string t = a.substr(0, j);
        size_t c = t.find(':');
        groups.back().push_back({atoi(t.c_str()), atoi(t.c_str() + c + 1)});
        if (j != std::string::npos && a[j] == '/') groups.emplace_back();
        a = j == std::string::npos ? "" : a.substr(j + 1);
      }
      const int TAIL = argc > 5 ? atoi(argv[5]) : 4;
      std::ifstream f(argv[3]);
      int B, T;
      if (!tok_header(f, argv[3], B, T)) return 1;
      std::vector<std::vector<int>> toks(B, std::vector<int>(T));
      for (auto& r : toks) if (!tok_ids(f, argv[3], r)) return 1;
      int maxk = 1, maxrows = 256, maxpos = 0;
      for (auto& G : groups) {
        int s = 0;
        for (auto& [c, n] : G) { s += n; maxpos = std::max(maxpos, c + n + TAIL); }
        maxk = std::max(maxk, (int)G.size()), maxrows = std::max(maxrows, s);
      }
      if (maxpos > T) { fprintf(stderr, "packstep: tokens.txt has %d positions, an item needs %d\n", T, maxpos); return 1; }
      Gpu g("build/core.metallib");
      Checkpoint ck(argv[2]);
      Glm5Flash m(g, ck);
      G5Engine eng(m, maxk, (maxpos + 255) / 256 * 256, maxrows);
      printf("engine resident: %d layers, %.1f GiB; B=%d T=%d groups=%zu tail=%d fastr=%d\n", eng.NL,
             g.dev.currentAllocatedSize / 1073741824.0, B, T, groups.size(), TAIL, Glm5Flash::fastr());
      const size_t rowb = (size_t)4 * m.D * 2;
      auto fnv = [](uint64_t h, const void* p, size_t nb) { auto* b = (const unsigned char*)p; for (size_t q = 0; q < nb; q++) h = (h ^ b[q]) * 1099511628211ull; return h; };
      struct Out { std::vector<uint64_t> rows; uint64_t lg = 0, tail = 0; };
      int differ = 0, items = 0;
      for (size_t gi = 0; gi < groups.size(); gi++) {
        auto& G = groups[gi];
        const int k = (int)G.size();
        std::vector<Out> res[2];
        for (int arm = 0; arm < 2; arm++) {  // 0 alone, 1 packed
          res[arm].assign(k, {});
          for (int i = 0; i < k; i++) {
            const int* tk = toks[i % B].data();
            eng.reset_slot(i);
            for (int p = 0; p < G[i].first; p += 256) eng.step({{i, p, tk + p, std::min(256, G[i].first - p)}});
          }
          auto take = [&](int i, const std::vector<float>& lg, int row0) {
            Out& o = res[arm][i];
            for (int r = 0; r < G[i].second; r++) o.rows.push_back(fnv(1469598103934665603ull, eng.last_X.ptr<char>() + (size_t)(row0 + r) * rowb, rowb));
            o.lg = fnv(1469598103934665603ull, lg.data(), lg.size() * 4);
          };
          if (arm == 0)
            for (int i = 0; i < k; i++) {
              auto o = eng.step({{i, G[i].first, toks[i % B].data() + G[i].first, G[i].second}});
              take(i, o[0], 0);
            }
          else {
            std::vector<G5Engine::Work> W;
            for (int i = 0; i < k; i++) W.push_back({i, G[i].first, toks[i % B].data() + G[i].first, G[i].second});
            auto o = eng.step(W);
            for (int i = 0, r0 = 0; i < k; r0 += G[i].second, i++) take(i, o[i], r0);
          }
          for (int i = 0; i < k; i++) {
            uint64_t h = 1469598103934665603ull;
            for (int t = 0; t < TAIL; t++) {
              const int p = G[i].first + G[i].second + t;
              auto o = eng.step({{i, p, toks[i % B].data() + p, 1}});
              h = fnv(h, o[0].data(), o[0].size() * 4);
            }
            res[arm][i].tail = h;
          }
        }
        printf("group %zu (%d items, %d rows packed):\n", gi, k, [&] { int s = 0; for (auto& x : G) s += x.second; return s; }());
        for (int i = 0, r0 = 0; i < k; r0 += G[i].second, i++) {
          const Out &a = res[0][i], &b = res[1][i];
          int first = -1, nd = 0;
          for (int r = 0; r < G[i].second; r++) if (a.rows[r] != b.rows[r]) { nd++; if (first < 0) first = r; }
          const bool same = nd == 0 && a.lg == b.lg && a.tail == b.tail;
          items++, differ += !same;
          printf("  item %d ctx %d len %d (step rows %d..%d, offset %% 4 = %d): %s; rows differing %d (first %d), logits %s, tail %s\n",
                 i, G[i].first, G[i].second, r0, r0 + G[i].second - 1, r0 % 4, same ? "same" : "DIFFERS", nd, first,
                 a.lg == b.lg ? "same" : "DIFFER", a.tail == b.tail ? "same" : "DIFFER");
        }
        fflush(stdout);
      }
      printf("packstep: %d of %d items differ packed vs alone\n", differ, items);
      return differ ? 2 : 0;
    }
  }
  if (argc >= 5 && std::string(argv[1]) == "pfbench") {
    @autoreleasepool {
      auto list = [](const char* a) { std::vector<std::pair<int, int>> r; std::string s(a);
        for (size_t i = 0; i < s.size();) { size_t j = s.find(',', i); if (j == std::string::npos) j = s.size();
          std::string t = s.substr(i, j - i); size_t c = t.find(':');
          r.push_back(c == std::string::npos ? std::make_pair(1, atoi(t.c_str())) : std::make_pair(atoi(t.c_str()), atoi(t.c_str() + c + 1)));
          i = j + 1; } return r; };
      auto runs = list(argv[3]);
      const int chunk = atoi(argv[4]);
      if (argc > 5) for (auto& x : list(argv[5])) runs.push_back(x);
      int maxB = 1, maxT = 1024;
      for (auto& [b, t] : runs) { maxB = std::max(maxB, b); maxT = std::max(maxT, t); }
      Gpu g("build/core.metallib");
      Checkpoint ck(argv[2]);
      Glm5Flash m(g, ck);
      G5Engine eng(m, maxB, (maxT + 255) / 256 * 256, maxB * chunk);
      printf("engine resident: %d layers, %.1f GiB\n", eng.NL, g.dev.currentAllocatedSize / 1073741824.0);
      if (!g.resident)  // IDEAS #104: glm5f_server runs under RESIDENCY=1; without it pfbench is ~2.2x slower and its shares wrong
        fprintf(stderr, "pfbench: WARNING: RESIDENCY is off; the server runs with RESIDENCY=1 (IDEAS #104): numbers will not match served prefill\n");
      std::mt19937 rng(1234);
      // G5_PF_TOKS=file (tokens.txt format "B T" then rows): real tokens instead of random ones, sequence G5_PF_SEQ (0)
      // for every row b, offset by b * 997 so rows differ; the warm-up keeps random tokens. Random tokens spread the MoE
      // routing evenly over all experts, which real text does not (24 Nov: 654 random vs 1,446 served tok/s at 16k).
      std::vector<int> real;
      if (const char* tf = getenv("G5_PF_TOKS")) {
        std::ifstream f(tf); int nb, nt; f >> nb >> nt;
        const int want = getenv("G5_PF_SEQ") ? atoi(getenv("G5_PF_SEQ")) : 0;
        std::vector<int> row(nt);
        for (int b = 0; b < nb; b++) { for (auto& v : row) f >> v; if (b == want) real = row; }
        fprintf(stderr, "pfbench: real tokens from %s seq %d (%zu)\n", tf, want, real.size());
      }
      bool use_real = false;
      auto one = [&](int B, int T) {
        std::vector<std::vector<int>> toks(B, std::vector<int>(T));
        for (auto& r : toks) for (auto& v : r) v = 1000 + (int)(rng() % 99000);
        if (use_real && !real.empty())
          for (int b = 0; b < B; b++) for (int t = 0; t < T; t++) toks[b][t] = real[((size_t)b * 997 + t) % real.size()];
        for (int b = 0; b < B; b++) eng.reset_slot(b);
        m.prof.clear();
        double t0 = now();
        for (int p = 0; p < T; p += chunk) {
          std::vector<G5Engine::Work> w;
          const int n = std::min(chunk, T - p);
          for (int b = 0; b < B; b++) w.push_back({b, p, toks[b].data() + p, n});
          eng.step(w);
        }
        return now() - t0;
      };
      one(1, 1024);
      use_real = true;
      // G5_SKIPS="-;kda;attn,idx;...": repeat every run per skip set (G5Engine::on; "-" = nothing skipped)
      std::vector<std::string> sets{getenv("G5_SKIP") ? getenv("G5_SKIP") : "-"};
      if (getenv("G5_SKIPS")) { sets.clear(); std::string a = getenv("G5_SKIPS");
        for (size_t i = 0; i <= a.size();) { size_t j = a.find(';', i); if (j == std::string::npos) j = a.size(); sets.push_back(a.substr(i, j - i)); i = j + 1; } }
      for (auto& set : sets) {
        G5Engine::skip() = set == "-" ? "" : "," + set + ",";
        for (auto& [B, T] : runs) {
          if (Enc::prof) Enc::prof->clear();
          const double dt = one(B, T);
          if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel (each dispatch alone), largest first
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
            std::sort(v.rbegin(), v.rend());
            fprintf(stderr, "kernels B=%d T=%d: total GPU %.0f ms\n", B, T, tot);
            for (auto& [ms, k] : v) fprintf(stderr, "  %9.1f ms %5.1f%%  %s\n", ms, 100 * ms / tot, k.c_str());
          }
          printf("{\"engine\": \"inferd glm5f\", \"B\": %d, \"T\": %d, \"chunk\": %d, \"skip\": \"%s\", \"s\": %.2f, \"tok_s\": %.1f}\n", B, T, chunk, set.c_str(), dt, B * T / dt);
          fflush(stdout);
          m.prof_dump("prefill");
        }
      }
    }
    return 0;
  }
  if (argc >= 5 && std::string(argv[1]) == "decode") {
    @autoreleasepool {
      Gpu g("build/core.metallib");
      Checkpoint ck(argv[2]);
      Glm5Flash m(g, ck);
      std::ifstream f(argv[3]);
      int B, T;
      if (!tok_header(f, argv[3], B, T)) return 1;
      std::vector<std::vector<int>> toks(B, std::vector<int>(T));
      for (auto& r : toks) if (!tok_ids(f, argv[3], r)) return 1;
      const int steps = argc > 5 ? atoi(argv[5]) : 32;
      G5Engine eng(m, B, (T + steps + 255) / 256 * 256, B * T + B);
      printf("engine resident: %d layers, %.1f GiB\n", eng.NL, g.dev.currentAllocatedSize / 1073741824.0);
      for (int b = 0; b < B; b++) eng.reset_slot(b);
      std::vector<G5Engine::Work> w;
      for (int b = 0; b < B; b++) w.push_back({b, 0, toks[b].data(), T});
      double t0 = now();
      auto lg = eng.step(w);
      printf("prefill %d x %d: %.2f s (%.0f tok/s)\n", B, T, now() - t0, B * T / (now() - t0));
      m.prof_dump("prefill");
      std::vector<int> nx(B);
      double td = 0;
      for (int s = 0; s < steps; s++) {
        for (int b = 0; b < B; b++) {
          int best = 0;
          for (int i = 1; i < (int)lg[b].size(); i++) if (lg[b][i] > lg[b][best]) best = i;
          nx[b] = best;
        }
        w.clear();
        for (int b = 0; b < B; b++) w.push_back({b, T + s, &nx[b], 1});
        double t1 = now();
        lg = eng.step(w);
        if (s > 0) td += now() - t1;  // the first decode step compiles pipelines
        if (s == 0) m.prof.clear();
      }
      printf("decode: %d steps x %d sequences: %.1f ms per step (%.1f tok/s)\n", steps - 1, B, td / (steps - 1) * 1e3, B * (steps - 1) / td);
      m.prof_dump("decode (all steps)");
    }
    return 0;
  }
  if (argc < 5 || (std::string(argv[1]) != "check" && std::string(argv[1]) != "step")) {
    fprintf(stderr, "usage: glm5f_test check|step <model> <tokens.txt> <out.bin> [chunk]\n");
    return 1;
  }
  const bool stepping = std::string(argv[1]) == "step";
  @autoreleasepool {
    Gpu g("build/core.metallib");
    double t0 = now();
    Checkpoint ck(argv[2]);
    Glm5Flash m(g, ck);
    printf("loaded in %.1f s (%.1f GiB allocated)\n", now() - t0, g.dev.currentAllocatedSize / 1073741824.0);
    std::ifstream f(argv[3]);
    int B, T;
    if (!tok_header(f, argv[3], B, T)) return 1;
    std::vector<std::vector<int>> toks(B, std::vector<int>(T));
    for (auto& r : toks) if (!tok_ids(f, argv[3], r)) return 1;
    std::vector<float> all;
    double t1 = now();
    std::vector<std::vector<float>> lgs;
    if (!stepping) lgs = m.forward_all(toks);  // layer-major: one layer resident at a time
    else {
      const int chunk = argc > 5 ? atoi(argv[5]) : 256;
      G5Engine eng(m, B, (T + 255) / 256 * 256, B * std::max(chunk, getenv("G5_STEP_PF") ? 256 : 0));
      printf("engine resident: %d layers, %.1f GiB allocated\n", eng.NL, g.dev.currentAllocatedSize / 1073741824.0);
      for (int b = 0; b < B; b++) eng.reset_slot(b);
      lgs.resize(B);
      // G5_LASTDEC=1: the last token alone in a decode-sized step (the GPU MoE path), the rest in prefill chunks.
      const int TP = getenv("G5_LASTDEC") ? T - 1 : T;
      // G5_DUMPX=file (G5_DUMPX_FROM=F, default 2048): the final streams of every row at positions F .. T-2 (row t
      // predicts token t + 1), f32 [B][T-1-F][4][D], for the per-position gate (tools/g5_gate_pos.py, refactor P19).
      const char* dx = getenv("G5_DUMPX");
      const int DF = getenv("G5_DUMPX_FROM") ? atoi(getenv("G5_DUMPX_FROM")) : 2048, DN = std::max(0, T - 1 - DF);
      std::vector<float> xd(dx ? (size_t)B * DN * 4 * m.D : 0);
      // G5_STEP_PF=N: positions < N in prefill chunks of 256 rows a sequence, then [chunk] (the gate: prefill, then
      // teacher-forced decode-shaped steps over the scored positions).
      const int SPF = getenv("G5_STEP_PF") ? atoi(getenv("G5_STEP_PF")) : 0;
      for (int t = 0, n = 0; t < TP; t += n) {
        std::vector<G5Engine::Work> w;
        n = t < SPF ? std::min(256, SPF - t) : std::min(chunk, TP - t);
        for (int b = 0; b < B; b++) w.push_back({b, t, toks[b].data() + t, n});
        auto o = eng.step(w);
        if (t + n == T) lgs = o;
        if (dx)
          for (int b = 0; b < B; b++)
            for (int i = 0; i < n; i++) {
              const int p = t + i;
              if (p < DF || p > T - 2) continue;
              const uint16_t* src = eng.last_X.ptr<uint16_t>() + ((size_t)(b * n + i) * 4 * m.D);
              float* dst = xd.data() + ((size_t)b * DN + (p - DF)) * 4 * m.D;
              for (int k = 0; k < 4 * m.D; k++) { uint32_t u = (uint32_t)src[k] << 16; memcpy(dst + k, &u, 4); }
            }
      }
      if (dx) {
        std::ofstream xo(dx, std::ios::binary);
        xo.write((const char*)xd.data(), xd.size() * 4);
        printf("G5_DUMPX: wrote %d x %d x 4 x %d streams (positions %d .. %d)\n", B, DN, m.D, DF, T - 2);
      }
      if (TP < T) {
        std::vector<G5Engine::Work> w;
        for (int b = 0; b < B; b++) w.push_back({b, T - 1, toks[b].data() + T - 1, 1});
        lgs = eng.step(w);
      }
    }
    printf("%d x %d tokens in %.1f s (%.1f GiB allocated at the end)\n", B, T, now() - t1, g.dev.currentAllocatedSize / 1073741824.0);
    for (int b = 0; b < B; b++) {
      auto& lg = lgs[b];
      int best = 0;
      for (int i = 1; i < (int)lg.size(); i++) if (lg[i] > lg[best]) best = i;
      printf("seq %d: top-1 %d (%.3f)\n", b, best, lg[best]);
      all.insert(all.end(), lg.begin(), lg.end());
    }
    std::ofstream o(argv[4], std::ios::binary);
    o.write((const char*)all.data(), all.size() * 4);
    printf("wrote %d x %d logits\n", B, m.V);
  }
  return 0;
}
