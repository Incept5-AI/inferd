// DeepSeek V4.1 check / bench tool.
// usage: ds_check <exl3 dir> <release dir> <ds_meta.bin> <toks file> <out prefix> <mode> [args]
//   prefill            one step with every token of the file's first line (slot 0); logits of the last KEEP (env,
//                      default all) positions -> <prefix>_logits.f32 [KEEP][V]
//   decode <n>         the first T-n tokens as a prefill in CHUNK-row steps (env, default 512), then n one-row steps
//                      fed the file's next tokens (teacher forcing); logits of those n rows -> <prefix>_logits.f32
//   bench <B> <ctx> <steps>   B sequences (the file's tokens, repeated) prefilled to ctx, then timed greedy decode steps
//   snap <n>           paged-state snapshot / restore byte check (needs MAX_SLOTS=2): slot 0 prefills [0, L) (L = SNAP_AT,
//                      default T/2 rounded to odd: mid-page, mid-pair), a snapshot is taken as the scheduler takes one
//                      (full pages shared, the partial page copy_page()d, copy_slot to the snapshot slot), slot 0 runs
//                      [L, T-n) + n decode steps, then slot 1 restores from the snapshot and runs the same; their logits
//                      (prompt end + decode) must be byte-identical. SNAP_TIER=1: slot 1 restores through the
//                      snapshot tier instead (tier_put of the snapshot, tier_get into slot 1's own pages: host memory
//                      with HOST_SNAP_GB, the disk with DS_SNAP_DIR and HOST_SNAP_GB=0)
// env: DS_DUMP=all|l,l,..  stream dumps <prefix>_h<l>.f32 ([rows][4][5120] f32, rows in step order)
//      DS_STREAM=1 (layer streaming, world 1), DS_LAYERS=n, DS_WORLD / DS_RANK / DS_ADDR (rank 1 runs follow())
//      MAX_CTX (default: T + 64), MAX_SLOTS (default B)
#include <chrono>
#include <cstring>
#include <cmath>
#include <fstream>
#include <sstream>

#include "../src/ds_model.h"

static double now_s() {
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
static void write_f32(const std::string& p, const float* d, size_t n) {
  FILE* f = fopen(p.c_str(), "wb");
  if (!f) DIE("open %s", p.c_str());
  fwrite(d, 4, n, f);
  fclose(f);
}

int main(int argc, char** argv) {
  setvbuf(stdout, nullptr, _IOLBF, 0);  // DIE aborts: keep what was printed when piped through tee
  if (argc < 7) DIE("usage: ds_check <exl3 dir> <release dir> <meta> <toks> <out prefix> prefill|decode n|bench B ctx steps");
  std::vector<int> toks;
  {
    std::ifstream f(argv[4]);
    std::string line;
    std::getline(f, line);
    std::stringstream ss(line);
    int t;
    while (ss >> t) toks.push_back(t);
  }
  const int T = (int)toks.size();
  const std::string out = argv[5], mode = argv[6];
  int B = 1, ctx = T, steps = 0, ndec = 0;
  if (mode == "decode" || mode == "ragged" || mode == "snap") ndec = atoi(argv[7]);
  if (mode == "bench") B = atoi(argv[7]), ctx = atoi(argv[8]), steps = atoi(argv[9]);
  const int chunk = env_int("CHUNK", 512);
  int bench_extra = 0;  // DS_BENCH_VARIANTS: the variant loop's positions after the timed decode
  if (const char* vs = getenv("DS_BENCH_VARIANTS"); vs && mode == "bench")
    bench_extra = (1 + (int)std::count(vs, vs + strlen(vs), ';')) * env_int("DS_BENCH_REPS", 2) * (steps + 3) + 3;
  const int max_ctx = env_int("MAX_CTX", std::max(T, ctx + steps + bench_extra) + 64);
  const int keep = mode == "prefill" ? env_int("KEEP", T) : mode == "snap" ? ndec + 1 : ndec;
  // CHECK_CHUNKS=c1,c2,... (lane pf082s, 22 Dec): decode mode's prefill in these step sizes (the last repeats) instead
  // of CHUNK, for the PREFILL_TAIL byte check (steps of the budget + up to 128 rows)
  std::vector<int> csz;
  if (const char* e = getenv("CHECK_CHUNKS"))
    for (const char* q = e; *q;) { csz.push_back(atoi(q)); while (*q && *q != ',') q++; if (*q) q++; }
  int max_rows = mode == "prefill" ? T : std::max(chunk, B);
  for (int c : csz) max_rows = std::max(max_rows, c);
  max_rows = env_int("MAX_ROWS", max_rows);
  DsModel m;
  {
    const char* d = getenv("DS_DUMP");
    if (d && *d) {
      if (!strcmp(d, "all"))
        for (int l = 0; l < ds::NL; l++) m.dump_layers.push_back(l);
      else {
        std::stringstream ss(d);
        std::string tok;
        while (std::getline(ss, tok, ',')) m.dump_layers.push_back(atoi(tok.c_str()));
      }
    }
  }
  const int nslots = env_int("MAX_SLOTS", B);
  if (mode == "snap" && nslots < 2) DIE("snap needs MAX_SLOTS=2");
  // snap: one snapshot slot and a spare run of pages past the live slots' identity runs (for the partial-page copy)
  m.load(argv[1], argv[2], argv[3], max_rows, std::max(keep, B), nslots, max_ctx, mode == "snap" ? 1 : 0,
         mode == "snap" ? (nslots + 1) * cdiv(max_ctx + 1, ds::PG) : 0);
  if (m.rank > 0) {
    m.follow();
    return 0;
  }
  std::map<int, std::vector<float>> dumps;
  auto collect = [&]() {
    for (auto& [l, v] : m.dump_h) dumps[l].insert(dumps[l].end(), v.begin(), v.end());
    m.dump_h.clear();
  };
  std::vector<float> lg;
  auto take_logits = [&](int n) {
    const size_t off = lg.size();
    lg.resize(off + (size_t)n * ds::VOC);
    CK(cudaMemcpy(lg.data() + off, m.logits, (size_t)n * ds::VOC * 4, cudaMemcpyDeviceToHost));
  };
  StepHost h;
  if (mode == "prefill") {
    h.clear();
    h.add(0, 0, toks.data(), T, 0);
    for (int i = T - keep; i < T; i++) h.logit_rows.push_back(i);
    const double t0 = now_s();
    m.forward(h);
    printf("prefill %d tokens: %.2f s\n", T, now_s() - t0);
    collect();
    if (m.run_layers == ds::NL) take_logits(keep);
  } else if (mode == "decode") {
    const int T0 = T - ndec;
    double t0 = now_s();
    for (int c0 = 0, n = 0, si = 0; c0 < T0; c0 += n, si++) {
      n = std::min(csz.empty() ? chunk : csz[std::min(si, (int)csz.size() - 1)], T0 - c0);
      h.clear();
      h.add(0, c0, toks.data() + c0, n, 0, 0, 0, m.cone_mid < 0 || T0 - (c0 + n) < m.cone_rows);  // DS_CONE policy
      m.forward(h);
      collect();
    }
    printf("prefill %d tokens in %d-row chunks: %.2f s\n", T0, chunk, now_s() - t0);
    t0 = now_s();
    for (int i = 0; i < ndec; i++) {
      h.clear();
      h.add(0, T0 + i, toks.data() + T0 + i, 1, 1);
      m.forward(h);
      collect();
      if (m.run_layers == ds::NL) take_logits(1);
    }
    printf("decode %d steps: %.1f ms/step\n", ndec, 1000 * (now_s() - t0) / std::max(1, ndec));
  } else if (mode == "snap") {
    const int T0 = T - ndec, L = env_int("SNAP_AT", (T0 / 2) | 1), pg = ds::PG, mp = m.max_pages;
    if (L <= 0 || L >= T0) DIE("SNAP_AT %d outside (0, %d)", L, T0);
    auto prefill = [&](int slot, int a, int b, bool want) {  // chunks of [a, b), DS_CONE policy towards b
      for (int c0 = a; c0 < b; c0 += chunk) {
        const int n = std::min(chunk, b - c0), last = c0 + n == b;
        h.clear();
        h.add(slot, c0, toks.data() + c0, n, want && last ? 1 : 0, 0, 0, m.cone_mid < 0 || b - (c0 + n) < m.cone_rows);
        m.forward(h);
      }
    };
    auto cont = [&](int slot) {  // [L, T0) then ndec decode steps: logits of the prompt end + every decode row
      std::vector<float> v;
      auto grab = [&] {
        const size_t o = v.size();
        v.resize(o + ds::VOC);
        CK(cudaMemcpy(v.data() + o, m.logits, (size_t)ds::VOC * 4, cudaMemcpyDeviceToHost));
      };
      prefill(slot, L, T0, true);
      grab();
      for (int i = 0; i < ndec; i++) {
        h.clear();
        h.add(slot, T0 + i, toks.data() + T0 + i, 1, 1);
        m.forward(h);
        grab();
      }
      return v;
    };
    m.reset_slot(0), m.reset_slot(1);
    prefill(0, 0, L, false);
    const int full = L / pg, spare = m.max_slots * mp;  // the first page past the live slots' identity runs
    std::vector<int> sp(m.h_block_table.begin(), m.h_block_table.begin() + full);  // the snapshot's pages
    if (L % pg) m.copy_page(m.h_block_table[full], spare), sp.push_back(spare);
    m.copy_slot(0, m.max_slots);
    const double t0 = now_s();
    auto x = cont(0);  // slot 0 keeps writing its own pages from position L on (its partial page included)
    printf("snap: slot 0 prefill %d + continuation %d + %d decode: %.2f s\n", L, T0 - L, ndec, now_s() - t0);
    int* bt1 = &m.h_block_table[(size_t)mp];
    if (env_int("SNAP_TIER", 0)) {  // through the tier: slot 1 keeps its own (identity) pages
      if (!m.tier_on()) DIE("SNAP_TIER needs HOST_SNAP_GB or DS_SNAP_DIR");
      const std::vector<int> pre(toks.begin(), toks.begin() + L);
      const uint64_t id = 0x5eed000000000000ull + (uint64_t)L;
      m.tier_put(id, m.max_slots, sp, pre);
      m.reset_slot(1);
      if (!m.tier_get(id, 1, std::vector<int>(bt1, bt1 + sp.size()))) DIE("tier_get failed");
      printf("snap: restored through the tier (%s)\n", m.tier_host_cap ? "host" : "disk");
    } else {
      for (int i = 0; i < full; i++) bt1[i] = sp[i];  // restore: the snapshot's full pages shared
      if (L % pg) m.copy_page(sp[full], bt1[full]);   // its partial page copied into slot 1's own
      m.copy_slot(m.max_slots, 1);
    }
    auto y = cont(1);
    int same = 0;
    std::string per;
    for (int r = 0; r <= ndec; r++) {
      const bool eq = !memcmp(x.data() + (size_t)r * ds::VOC, y.data() + (size_t)r * ds::VOC, (size_t)ds::VOC * 4);
      same += eq;
      per += eq ? " =" : " X";
    }
    printf("snap at %d (page %d, offset %d): restored vs original %s (%d/%d rows:%s)\n", L, full, L % pg,
           same == ndec + 1 ? "BYTE-IDENTICAL" : "DIFFERS", same, ndec + 1, per.c_str());
    write_f32(out + "_restored_logits.f32", y.data(), y.size());
    lg = x;
  } else if (mode == "ragged") {
    // ragged (the Mac engine's --ragged-big): sequence A (slot 0) = the file's tokens in CHUNK-row chunks with the
    // DS_CONE policy, sequence B (slot 1) = 600 tokens from the file's middle in one chunk. Run each alone, then
    // together with B's chunk in the same step as A's chunk that runs the cone (the first with seq_pend 1), then
    // NDEC decode steps of both. Prints whether each sequence's logits (prompt end + decode) are byte-identical.
    const int nb = 600, nd = ndec > 0 ? ndec : 4, TA = T - nd;
    std::vector<int> tb(toks.begin() + T / 2, toks.begin() + T / 2 + nb + nd);
    auto pendA = [&](int c0, int n) { return m.cone_mid < 0 || TA - (c0 + n) < m.cone_rows ? 1 : 0; };
    auto logits_of = [&](int nl) {
      std::vector<float> v((size_t)nl * ds::VOC);
      CK(cudaMemcpy(v.data(), m.logits, v.size() * 4, cudaMemcpyDeviceToHost));
      return v;
    };
    // returns, per sequence, its logits rows in order (prompt end, then decode)
    auto run = [&](bool useA, bool useB, bool together) {
      std::vector<std::vector<float>> out(2);
      m.reset_slot(0), m.reset_slot(1);
      bool b_done = !useB;
      for (int c0 = 0; useA && c0 < TA; c0 += chunk) {
        const int n = std::min(chunk, TA - c0), pe = pendA(c0, n), last = c0 + n == TA;
        h.clear();
        h.add(0, c0, toks.data() + c0, n, last ? 1 : 0, 0, 0, pe);
        const bool withB = together && !b_done && pe;
        if (withB) h.add(1, 0, tb.data(), nb, 1), b_done = true;
        const int nl = m.forward(h);
        auto lg = logits_of(nl);
        int li = 0;
        if (last) out[0].insert(out[0].end(), lg.begin(), lg.begin() + ds::VOC), li++;
        if (withB) out[1].insert(out[1].end(), lg.begin() + (size_t)li * ds::VOC, lg.begin() + (size_t)(li + 1) * ds::VOC);
      }
      if (!b_done) {
        h.clear();
        h.add(1, 0, tb.data(), nb, 1);
        const int nl = m.forward(h);
        auto lg = logits_of(nl);
        out[1].insert(out[1].end(), lg.begin(), lg.end());
      }
      for (int i = 0; i < nd; i++) {
        h.clear();
        if (useA) h.add(0, TA + i, toks.data() + TA + i, 1, 1);
        if (useB) h.add(1, nb + i, tb.data() + nb + i, 1, 1);
        const int nl = m.forward(h);
        auto lg = logits_of(nl);
        int li = 0;
        if (useA) out[0].insert(out[0].end(), lg.begin(), lg.begin() + ds::VOC), li++;
        if (useB) out[1].insert(out[1].end(), lg.begin() + (size_t)li * ds::VOC, lg.begin() + (size_t)(li + 1) * ds::VOC);
      }
      return out;
    };
    auto a = run(true, false, false), b = run(false, true, false), ab = run(true, true, true);
    printf("ragged: A (%d tokens, chunks of %d) %s alone vs together; B (%d tokens) %s alone vs together\n", TA, chunk,
           a[0] == ab[0] ? "BYTE-IDENTICAL" : "DIFFERS", nb, b[1] == ab[1] ? "BYTE-IDENTICAL" : "DIFFERS");
    for (int q = 0; q < 2; q++) {  // per logit row: prompt end, then decode steps
      const auto& x = q ? b[1] : a[0];
      const auto& y = ab[q];
      printf("  %c rows:", q ? 'B' : 'A');
      for (size_t r = 0; r * ds::VOC < std::min(x.size(), y.size()); r++) {
        double mx = 0;
        for (int v = 0; v < ds::VOC; v++) mx = std::max(mx, (double)std::fabs(x[r * ds::VOC + v] - y[r * ds::VOC + v]));
        printf(" %s", mx == 0 ? "=" : std::to_string(mx).substr(0, 6).c_str());
      }
      printf("\n");
    }
  } else if (mode == "bench") {
    std::vector<int> p(ctx);
    for (int i = 0; i < ctx; i++) p[i] = toks[i % T];
    double t0 = now_s();
    for (int b = 0; b < B; b++)
      for (int c0 = 0; c0 < ctx; c0 += chunk) {
        const int n = std::min(chunk, ctx - c0);
        h.clear();
        h.add(b, c0, p.data() + c0, n, c0 + n == ctx ? 1 : 0, 0, 0, m.cone_mid < 0 || ctx - (c0 + n) < m.cone_rows);
        m.forward(h);
      }
    printf("prefill %d x %d tokens: %.2f s (%.0f tok/s)\n", B, ctx, now_s() - t0, B * ctx / (now_s() - t0));
    std::vector<int> last(B, p[ctx - 1]);
    for (int i = 0; i < steps + 3; i++) {
      if (i == 3) t0 = now_s();
      h.clear();
      for (int b = 0; b < B; b++) h.add(b, ctx + i, &last[b], 1, 1);
      m.forward(h);
      for (int b = 0; b < B; b++) last[b] = m.h_argmax[b];
    }
    const double dt = (now_s() - t0) / steps;
    printf("decode B=%d at %d: %.2f ms/step, %.1f tok/s aggregate (graphs: %ld captured, %ld replays)\n", B, ctx,
           1000 * dt, B / dt, m.graph_captures, m.graph_replays);
    // DS_BENCH_VARIANTS="name|K=V K=V;name|..." (1 Dec): then time each variant in this process (per-call knobs only,
    // via set_knobs on both ranks), DS_BENCH_REPS rounds (2) in order, 3 warm steps each. Name every varied knob in
    // every variant. Attention keys are capped (window + top-k), so the growing position does not change the work.
    if (const char* vs = getenv("DS_BENCH_VARIANTS")) {
      std::vector<std::pair<std::string, std::string>> var;
      for (std::string all = vs; !all.empty();) {
        const size_t sc = all.find(';');
        const std::string v = all.substr(0, sc);
        const size_t bar = v.find('|');
        if (!v.empty()) var.push_back({v.substr(0, bar), bar == std::string::npos ? "" : v.substr(bar + 1)});
        all = sc == std::string::npos ? "" : all.substr(sc + 1);
      }
      int pos = ctx + steps + 3;
      const int reps = env_int("DS_BENCH_REPS", 2);
      for (int rep = 0; rep < reps; rep++)
        for (auto& [name, kv] : var) {
          m.set_knobs(kv);
          double tv = 0;
          for (int i = 0; i < steps + 3; i++, pos++) {
            if (i == 3) tv = now_s();
            h.clear();
            for (int b = 0; b < B; b++) h.add(b, pos, &last[b], 1, 1);
            m.forward(h);
            for (int b = 0; b < B; b++) last[b] = m.h_argmax[b];
          }
          const double d = (now_s() - tv) / steps;
          printf("variant %s (rep %d): decode B=%d at %d: %.2f ms/step, %.1f tok/s aggregate\n", name.c_str(), rep, B,
                 ctx, 1000 * d, B / d);
        }
    }
  } else {
    DIE("unknown mode %s", mode.c_str());
  }
  m.quit();
  if (!lg.empty()) {
    write_f32(out + "_logits.f32", lg.data(), lg.size());
    // quick self-report: teacher-forced top-1 and NLL against the file's next tokens
    const int n = (int)(lg.size() / ds::VOC), first = T - n;
    int agree = 0;
    double nll = 0;
    int cnt = 0;
    for (int i = 0; i < n; i++) {
      const float* r = lg.data() + (size_t)i * ds::VOC;
      int am = 0;
      double mx = r[0];
      for (int v = 1; v < ds::VOC; v++)
        if (r[v] > r[am]) am = v;
      mx = r[am];
      if (first + i + 1 < T) {
        double z = 0;
        for (int v = 0; v < ds::VOC; v++) z += std::exp((double)r[v] - mx);
        nll += std::log(z) + mx - r[toks[first + i + 1]];
        agree += am == toks[first + i + 1];
        cnt++;
      }
    }
    printf("logits: %d rows -> %s_logits.f32; next-token top-1 %d/%d, NLL %.4f\n", n, out.c_str(), agree, cnt,
           cnt ? nll / cnt : 0.0);
  }
  for (auto& [l, v] : dumps) write_f32(out + "_h" + std::to_string(l) + ".f32", v.data(), v.size());
  if (!dumps.empty()) printf("dumped %zu layers' streams\n", dumps.size());
  return 0;
}
