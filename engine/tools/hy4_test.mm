// hy4_test: Hy4-flash correctness tool (branch hy4flash, 20 Nov 2026).
//   hy4_test mult MODEL                     Engram hash multipliers (numpy PCG64 reproduction) per Engram layer
//   hy4_test inv MODEL                      tensor inventory vs config.json: every expected tensor, dtype, shape and
//                                           quantization; unexpected tensors summarised by prefix
//   hy4_test logits MODEL TOKS OUT [CHUNK]  layer-streaming forward (one layer resident), last-row f32 logits per
//                                           sequence (one line of ids per sequence), as flash-hy4/scripts/ref_hy4.py
//   hy4_test engram MODEL TOKS LAYER OUT    host Engram lookups (f32 [T][1536]) of the first sequence at 0-based LAYER
// Env: HY4_LAYERS=n, HY4_DUMP=dir (+ HY4_DUMP_LAST=1), HY_PROF=1.
#include <set>
#include "../src/hy4.h"

static std::vector<std::vector<int>> read_toks(const char* path) {
  std::vector<std::vector<int>> seqs;
  FILE* f = fopen(path, "r");
  if (!f) { perror(path); exit(1); }
  char* line = nullptr;
  size_t cap = 0;
  while (getline(&line, &cap, f) > 0) {
    std::vector<int> s;
    char* p = line;
    while (*p) {
      char* e;
      long v = strtol(p, &e, 10);
      if (e == p) break;
      s.push_back((int)v);
      p = e;
    }
    if (!s.empty()) seqs.push_back(std::move(s));
  }
  free(line);
  fclose(f);
  return seqs;
}

static int inventory(const Checkpoint& ck) {
  const json::Value& cf = ck.config.has("text_config") ? ck.config["text_config"] : ck.config;
  const int D = (int)cf["hidden_size"].n, V = (int)cf["vocab_size"].n, L = (int)cf["num_hidden_layers"].n;
  const int E = (int)cf["n_routed_experts"].n, I = (int)cf["moe_intermediate_size"].n,
            Lt = (int)cf["routed_expert_hidden_size"].n, Is = I * (int)cf["n_shared_experts"].n, Id = (int)cf["intermediate_size"].n;
  const int qlora = (int)cf["q_lora_rank"].n, kvl = (int)cf["kv_lora_rank"].n, dn = (int)cf["qk_nope_head_dim"].n,
            dr = (int)cf["qk_rope_head_dim"].n, dv = (int)cf["v_head_dim"].n;
  const int iH = (int)cf["compressed_indexer_num_attention_heads"].n, iD = (int)cf["compressed_indexer_head_dim"].n;
  const json::Value& qc = ck.config["quantization"];
  std::set<std::string> seen;
  int bad = 0, checked = 0;
  auto fail = [&](const std::string& n, const std::string& w) { fprintf(stderr, "  MISMATCH %s: %s\n", n.c_str(), w.c_str()); bad++; };
  auto shape_s = [](const std::vector<int64_t>& s) {
    std::string r = "[";
    for (size_t i = 0; i < s.size(); i++) r += (i ? ", " : "") + std::to_string(s[i]);
    return r + "]";
  };
  auto f = [&](const std::string& n, const char* dt, std::vector<int64_t> shape) {
    checked++;
    seen.insert(n);
    if (!ck.has(n)) return fail(n, "missing");
    auto& ti = ck.info(n);
    if (ti.dtype != dt) fail(n, "dtype " + ti.dtype + ", expected " + dt);
    if (ti.shape != shape) fail(n, "shape " + shape_s(ti.shape) + ", expected " + shape_s(shape));
  };
  // A quantized linear [E][N][K] (E = 0: rank 2): U32 weight, BF16 scales and biases, from the quantization config.
  auto q = [&](const std::string& p, int64_t N, int64_t K, int64_t En = 0) {
    int bits = (int)qc["bits"].n, gs = (int)qc["group_size"].n;
    if (qc.has(p)) bits = (int)qc[p]["bits"].n, gs = (int)qc[p]["group_size"].n;
    std::vector<int64_t> w{N, K * bits / 32}, s{N, K / gs};
    if (En) w.insert(w.begin(), En), s.insert(s.begin(), En);
    f(p + ".weight", "U32", w);
    f(p + ".scales", "BF16", s);
    f(p + ".biases", "BF16", s);
  };
  q("model.embed_tokens", V, D);
  q("lm_head", V, D);
  f("model.norm.weight", "BF16", {D});
  f("model.hc_head.hc_head_fn", "F32", {4, 4 * D});
  f("model.hc_head.hc_head_base", "F32", {4});
  f("model.hc_head.hc_head_scale", "F32", {1});
  int n_sparse = 0, n_moe = 0, n_engram = 0;
  for (int i = 0; i < L; i++) {
    const std::string p = "model.layers." + std::to_string(i) + ".";
    const bool sp = cf["layer_types"][i].s != "sliding_attention", moe = cf["mlp_layer_types"][i].s == "sparse";
    n_sparse += sp, n_moe += moe;
    const int Hl = sp ? (int)cf["num_attention_heads"].n : (int)cf["swa_num_attention_heads"].n;
    for (const char* hc : {"hc_attn_layer", "hc_mlp_layer"}) {
      f(p + hc + ".hc_pre.hc_fn", "F32", {8, 4 * D});
      f(p + hc + ".hc_pre.hc_base", "F32", {8});
      f(p + hc + ".hc_pre.hc_scale", "F32", {2});
    }
    f(p + "input_layernorm.weight", "BF16", {D});
    f(p + "post_attention_layernorm.weight", "BF16", {D});
    const std::string a = p + "self_attn.";
    q(a + "q_a_proj", qlora, D);
    f(a + "q_a_layernorm.weight", "BF16", {qlora});
    q(a + "q_b_proj", Hl * (dn + dr), qlora);
    q(a + "kv_a_proj_with_mqa", kvl + dr, D);
    f(a + "kv_a_layernorm.weight", "BF16", {kvl});
    q(a + "kv_b_proj", Hl * (dn + dv), kvl);
    q(a + "linear_gate", Hl * dv, D);
    q(a + "o_proj", D, Hl * dv);
    f(a + "post_proj_norm.weight", "BF16", {D});
    f(a + "learnable_sink_param", "F32", {Hl});
    if (sp) {
      const std::string x = a + "compressed_indexer.";
      q(x + "query_projection", iH * iD, qlora);
      q(x + "head_weight_projection", iH, D);
      q(x + "token_key_projection", iD, D);
      f(x + "token_key_norm.weight", "BF16", {iD});
      f(x + "key_value_projection.weight", "F32", {iD, iD});
      f(x + "key_gate_projection.weight", "F32", {iD, iD});
      f(x + "intra_group_ape", "F32", {(int64_t)cf["compressed_indexer_compress_ratio"].n, iD});
      f(x + "key_norm.weight", "F32", {iD});
    }
    const std::string m = p + "mlp.";
    if (moe) {
      f(m + "gate.weight", "BF16", {E, D});
      f(m + "gate.e_score_correction_bias", "F32", {E});
      q(m + "experts.gate_up_proj", 2 * I, Lt, E);
      q(m + "experts.down_proj", Lt, I, E);
      q(m + "routed_expert_down_proj", Lt, D);
      q(m + "routed_expert_up_proj", D, Lt);
      q(m + "shared_experts.gate_proj", Is, D);
      q(m + "shared_experts.up_proj", Is, D);
      q(m + "shared_experts.down_proj", D, Is);
      f(m + "combine_output_norm.weight", "BF16", {D});
    } else {
      q(m + "gate_proj", Id, D);
      q(m + "up_proj", Id, D);
      q(m + "down_proj", D, Id);
      f(m + "post_fc2_norm.weight", "BF16", {D});
    }
    bool eng = false;
    for (auto& v : cf["engram_layer_ids"].a) eng |= (int)v.n == i + 1;
    if (eng) {
      n_engram++;
      const std::string e = p + "engram_layer.";
      const int per = (int)cf["engram_n_head_per_ngram"].n, hd = (int)cf["engram_n_embed_per_ngram"].n / per;
      const int ES = ((int)cf["engram_max_ngram_size"].n - 1) * (int)cf["engram_n_embed_per_ngram"].n;
      int64_t rows = 0;
      int nh = 0;
      for (auto& o : cf["engram_layer_head_vocab_sizes"][std::to_string(i + 1)].a)
        for (auto& pr : o.a) rows += (int64_t)pr.n, nh++;
      f(e + "lookup_table", "I32", ck.has(e + "lookup_table") ? ck.info(e + "lookup_table").shape : std::vector<int64_t>{});
      q(e + "multi_head_embedding.embedding", rows, hd);
      q(e + "value_proj", D, ES);
      f(e + "value_proj.bias", "BF16", {D});
      for (int s = 0; s < 4; s++) {
        const std::string ss = std::to_string(s);
        q(e + "key_projs." + ss, D, ES);
        f(e + "key_projs." + ss + ".bias", "BF16", {D});
        f(e + "norm_key." + ss + ".weight", "BF16", {D});
        f(e + "norm_query." + ss + ".weight", "BF16", {D});
        f(e + "unified_per_hc_scales." + ss, "BF16", {D});
      }
      for (int j = 0; j < nh; j++) f(e + "lookup_per_head_norms." + std::to_string(j) + ".weight", "BF16", {hd});
      f(e + "unified_pre_gamma", "BF16", {D});
    }
  }
  std::map<std::string, std::pair<int, double>> other;
  for (auto& [n, ti] : ck.t)
    if (!seen.count(n)) {
      std::string k = n.substr(0, n.find('.'));
      if (n.rfind("model.dfly_layers.", 0) == 0) k = "model.dfly_layers";
      else if (n.rfind("model.", 0) == 0) k = n.substr(0, n.find('.', 6));
      other[k].first++;
      other[k].second += ti.nbytes / 1073741824.0;
    }
  double tot = 0;
  for (auto& [n, ti] : ck.t) tot += ti.nbytes / 1073741824.0;
  printf("inventory: %d expected tensors checked (%d layers: %d sparse / %d SWA, %d MoE, %d Engram), %d mismatches; "
         "checkpoint %zu tensors, %.1f GiB\n", checked, L, n_sparse, L - n_sparse, n_moe, n_engram, bad, ck.t.size(), tot);
  for (auto& [k, v] : other) printf("  not used by the text model: %s.* (%d tensors, %.2f GiB)\n", k.c_str(), v.first, v.second);
  return bad ? 1 : 0;
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "hy4_test");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  if (argc < 3) { fprintf(stderr, "usage: hy4_test mult|inv|logits|engram MODEL ...\n"); return 1; }
  const std::string cmd = argv[1];
  Checkpoint ck(argv[2]);
  if (cmd == "inv") return inventory(ck);
  if (cmd == "mult") {
    const json::Value& cf = ck.config["text_config"];
    for (auto& v : cf["engram_layer_ids"].a) {
      const int id = (int)v.n;
      auto& ti = ck.info("model.layers." + std::to_string(id - 1) + ".engram_layer.lookup_table");
      std::vector<int32_t> lt(ti.nbytes / 4);
      ck.read_into(ti, lt.data(), ti.nbytes);
      int64_t vmax = 0;
      for (int32_t x : lt) vmax = std::max<int64_t>(vmax, x);
      auto m = ops::engram_multipliers((int)cf["engram_seed"].n, id, vmax + 1, 3);
      printf("layer %d (id %d): vocab %lld, multipliers %lld %lld %lld\n", id - 1, id, (long long)vmax + 1, (long long)m[0],
             (long long)m[1], (long long)m[2]);
    }
    return 0;
  }
  NSString* exe = [[NSBundle mainBundle] executablePath];
  std::string dir = [[exe stringByDeletingLastPathComponent] UTF8String];
  Gpu g(dir + "/hy4.metallib");
  if (cmd == "logits" && argc >= 5) {
    auto seqs = read_toks(argv[3]);
    const int chunk = argc >= 6 ? atoi(argv[5]) : 1024;
    Hy4 m(g, ck);
    auto outs = m.forward_stream(seqs, chunk);
    FILE* f = fopen(argv[4], "wb");
    for (size_t s = 0; s < outs.size(); s++) {
      fwrite(outs[s].data(), 4, outs[s].size(), f);
      std::vector<int> o(outs[s].size());
      for (size_t i = 0; i < o.size(); i++) o[i] = (int)i;
      std::partial_sort(o.begin(), o.begin() + 5, o.end(), [&](int a, int b) { return outs[s][a] > outs[s][b]; });
      printf("seq %zu (%zu tokens): top-5 %d %d %d %d %d\n", s, seqs[s].size(), o[0], o[1], o[2], o[3], o[4]);
    }
    fclose(f);
    return 0;
  }
  // gen MODEL TOKS NTOK OUT [CHUNK]: resident model, each prompt prefilled in chunks into its own blocks, then greedy
  // decode of every sequence together (one row each per step). OUT: generated ids (one line per sequence); OUT.bin:
  // the prompts' last-row logits (to compare with `logits`). Timings on stderr.
  if (cmd == "gen" && argc >= 6) {
    auto seqs = read_toks(argv[3]);
    const int ntok = atoi(argv[4]), chunk = argc >= 7 ? atoi(argv[6]) : 1024, B = (int)seqs.size();
    Hy4 m(g, ck);
    const int nl = getenv("HY4_LAYERS") ? atoi(getenv("HY4_LAYERS")) : m.L;
    m.load_all(nl);
    int maxlen = 0;
    for (auto& s : seqs) maxlen = std::max(maxlen, (int)s.size() + ntok);
    const int nbs = (maxlen + 31) / 32;
    m.reserve(std::max(chunk, B), B, nbs * 32);
    m.alloc_caches(nbs * B);
    std::vector<std::vector<int>> blocks(B, std::vector<int>(nbs));
    for (int s = 0; s < B; s++)
      for (int b = 0; b < nbs; b++) blocks[s][b] = s * nbs + b;
    BufRef X = m.c.scratch((size_t)std::max(chunk, B) * 4 * m.D * 4);
    auto argmax = [](const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); };
    FILE* fb = fopen((std::string(argv[5]) + ".bin").c_str(), "wb");
    double tpf = 0;
    long npf = 0;
    std::vector<std::vector<int>> gen(B);
    for (int s = 0; s < B; s++) {
      const int T = (int)seqs[s].size();
      const double t0 = ops::OpCtx::wall();
      int last = 0;
      for (int p0 = 0; p0 < T; p0 += chunk) {
        const int n = std::min(chunk, T - p0);
        m.step({{s, p0, n, &seqs[s], &blocks[s]}}, X);
        last = n - 1;
      }
      auto lg = m.head(X, last);
      tpf += ops::OpCtx::wall() - t0;
      npf += T;
      fwrite(lg.data(), 4, lg.size(), fb);
      gen[s].push_back(argmax(lg));
      seqs[s].push_back(gen[s].back());
    }
    fclose(fb);
    fprintf(stderr, "prefill: %ld tokens in %.2f s = %.1f tok/s (Engram host lookups %.2f s)\n", npf, tpf, npf / tpf, m.engram_s);
    m.engram_s = 0;
    m.c.prof_dump("prefill");
    m.c.sync();
    m.c.gpu_s = 0;
    const uint64_t d0 = Enc::dispatches;
    const double t0 = ops::OpCtx::wall();
    for (int it = 1; it < ntok; it++) {
      std::vector<ops::SeqWork> w;
      for (int s = 0; s < B; s++) w.push_back({s, (int)seqs[s].size() - 1, 1, &seqs[s], &blocks[s]});
      m.step(w, X);
      for (int s = 0; s < B; s++) {
        gen[s].push_back(argmax(m.head(X, s)));
        seqs[s].push_back(gen[s].back());
      }
    }
    const double dt = ops::OpCtx::wall() - t0;
    fprintf(stderr, "decode: B=%d, %d steps in %.2f s = %.1f ms/step, %.1f tok/s per sequence, %.1f tok/s total\n", B,
            ntok - 1, dt, dt * 1e3 / (ntok - 1), (ntok - 1) / dt, B * (ntok - 1) / dt);
    fprintf(stderr, "decode Engram host lookups: %.2f s; GPU busy %.1f ms/step (HY_GPU_TIME=1); %.0f dispatches/step\n",
            m.engram_s, m.c.gpu_s * 1e3 / (ntok - 1), (double)(Enc::dispatches - d0) / (ntok - 1));
    m.c.prof_dump("decode");
    if (Enc::prof) {  // PROF_KERNELS=1: GPU ms per kernel over prefill + decode (each dispatch alone)
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *Enc::prof) { v.push_back({ms, k}); tot += ms; }
      std::sort(v.rbegin(), v.rend());
      for (auto& [ms, k] : v) if (ms > tot * 0.005) fprintf(stderr, "  %-28s %8.1f ms %5.1f%%\n", k.c_str(), ms, 100 * ms / tot);
    }
    FILE* f = fopen(argv[5], "w");
    for (auto& v : gen) {
      for (int x : v) fprintf(f, "%d ", x);
      fprintf(f, "\n");
    }
    fclose(f);
    return 0;
  }
  // bench MODEL TOKS NTOK CHUNK BLIST [OUT]: resident model; for each B in BLIST (e.g. 1,4): prefill the first B
  // sequences of TOKS (each its own blocks, CHUNK rows a step; sequence 0's prefill is timed alone), then 4 warm decode
  // steps and NTOK timed greedy steps of all B together. One line per B: "bench B=.. ctx=.. prefill .. tok/s ..
  // decode .. ms/step". OUT.B<b>.txt: the generated ids (prompt's argmax first), one line per sequence (byte gates).
  if (cmd == "bench" && argc >= 7) {
    auto seqs0 = read_toks(argv[3]);
    const int ntok = atoi(argv[4]), chunk = atoi(argv[5]), warm = 4;
    // BLIST entries: B (the first B sequences) or 1@k (B=1 on sequence k alone: the batch-invariance check, its tokens
    // must equal row k of a larger B's file); files OUT.B<b>.txt / OUT.B1s<k>.txt.
    std::vector<int> Bs, Bseq;
    for (const char* p = argv[6]; *p;) {
      Bs.push_back(atoi(p));
      const char* at = p;
      while (*at && *at != ',' && *at != '@') at++;
      Bseq.push_back(*at == '@' ? atoi(at + 1) : -1);
      while (*p && *p != ',') p++;
      if (*p) p++;
    }
    int maxB = 0;
    for (int b : Bs) maxB = std::max(maxB, b);
    if ((int)seqs0.size() < maxB) {  // fewer sequences than rows: repeat them (same text, separate caches)
      const size_t n0 = seqs0.size();
      for (int s = (int)n0; s < maxB; s++) seqs0.push_back(seqs0[s % n0]);
    }
    Hy4 m(g, ck);
    m.load_all(m.L);
    int maxlen = 0;
    // room for the main run and, after it, the decode re-runs (HY_BENCH_ARMS / HY_BENCH_SHAPES restart from the main
    // run's end: 2 + ntok more positions; their profiled steps and HY_BENCH_PROF extend further). Before this fix, arms ran past
    // the reserved blocks and wrote other sequences' first blocks (hy4-scale 22 Nov, IDEAS #94).
    const int extra = 2 + ntok + std::max(getenv("HY_BENCH_ARM_PROF") ? atoi(getenv("HY_BENCH_ARM_PROF")) : 0,
                                          getenv("HY_BENCH_PROF") ? atoi(getenv("HY_BENCH_PROF")) : 0) + 8;
    for (int s = 0; s < maxB; s++) maxlen = std::max(maxlen, (int)seqs0[s].size() + ntok + warm + 1 + extra);
    const int nbs = (maxlen + 31) / 32;
    m.reserve(std::max(chunk, maxB), maxB, nbs * 32);
    m.alloc_caches(nbs * maxB);
    std::vector<std::vector<int>> blocks(maxB, std::vector<int>(nbs));
    for (int s = 0; s < maxB; s++)
      for (int b = 0; b < nbs; b++) blocks[s][b] = s * nbs + b;
    BufRef X = m.c.scratch((size_t)std::max(chunk, maxB) * 4 * m.D * 4);
    auto argmax = [](const std::vector<float>& v) { return (int)(std::max_element(v.begin(), v.end()) - v.begin()); };
    auto argmaxp = [](const float* v, int n) { return (int)(std::max_element(v, v + n) - v); };
    {  // warm-up (pipelines, first allocations): one prefill step of 256 rows and 2 decode steps on slot 0, untimed;
       // every timed run below starts again from position 0
      auto w0 = seqs0[0];
      const int n = std::min(256, (int)w0.size() - 1);
      m.step({{0, 0, n, &w0, &blocks[0]}}, X);
      for (int i = 0; i < 2; i++) m.step({{0, n + i, 1, &w0, &blocks[0]}}, X, 1);
      m.c.sync();
    }
    // HY_BENCH_PPROF=1: one prefill step (the first CHUNK rows of sequence 0 from position 0) with every dispatch timed
    // alone first; lines "pprof name ms calls" (isolated GPU ms for the step). The timed runs below start from scratch.
    if (const char* pe = getenv("HY_BENCH_PPROF"); pe && atoi(pe) > 0) {
      auto* pm = new std::map<std::string, double>;
      auto* hm = new std::map<std::string, uint64_t>;
      const int n = std::min(chunk, (int)seqs0[0].size());
      m.step({{0, 0, n, &seqs0[0], &blocks[0]}}, X);  // warm
      m.c.sync();
      Enc::prof = pm, Enc::hist = hm;
      m.step({{0, 0, n, &seqs0[0], &blocks[0]}}, X);
      m.c.sync();
      Enc::prof = nullptr, Enc::hist = nullptr;
      std::vector<std::pair<double, std::string>> v;
      double tot = 0;
      for (auto& [k, ms] : *pm) v.push_back({ms, k}), tot += ms;
      std::sort(v.rbegin(), v.rend());
      for (auto& [ms, k] : v) printf("pprof rows=%d %-34s %8.3f ms %6llu calls\n", n, k.c_str(), ms, (unsigned long long)(*hm)[k]);
      printf("pprof rows=%d total %.2f ms isolated (%.0f tok/s if serial)\n", n, tot, n / tot * 1e3);
      delete pm, delete hm;
    }
    for (size_t bi = 0; bi < Bs.size(); bi++) {
      const int B = Bs[bi], only = Bseq[bi];
      auto seqs = seqs0;
      if (only >= 0) seqs[0] = seqs0[only];
      std::vector<std::vector<int>> gen(B);
      double pf0 = 0, pfe = 0;
      for (int s = 0; s < B; s++) {
        const int T = (int)seqs[s].size();
        m.c.sync();
        m.engram_s = 0;
        const double t0 = ops::OpCtx::wall();
        int last = 0;
        for (int p0 = 0; p0 < T; p0 += chunk) {
          const int n = std::min(chunk, T - p0);
          m.step({{s, p0, n, &seqs[s], &blocks[s]}}, X);
          last = n - 1;
        }
        auto lg = m.head(X, last);
        if (s == 0) pf0 = ops::OpCtx::wall() - t0, pfe = m.engram_s;
        gen[s].push_back(argmax(lg));
        seqs[s].push_back(gen[s].back());
      }
      double t0 = 0;
      const uint64_t d0 = Enc::dispatches;
      for (int it = 0; it < warm + ntok; it++) {
        if (it == warm) m.c.sync(), t0 = ops::OpCtx::wall();
        std::vector<ops::SeqWork> w;
        for (int s = 0; s < B; s++) w.push_back({s, (int)seqs[s].size() - 1, 1, &seqs[s], &blocks[s]});
        m.step(w, X, B);
        for (int s = 0; s < B; s++) {
          gen[s].push_back(argmaxp(m.logits(s), m.V));
          seqs[s].push_back(gen[s].back());
        }
      }
      const double dt = ops::OpCtx::wall() - t0;
      const int T0 = (int)seqs0[0].size();
      printf("bench B=%d ctx=%d prefill %.1f tok/s (%.2f s, Engram host %.2f s) decode %.2f ms/step %.1f tok/s/seq %.1f tok/s total "
             "(%d steps, %.0f dispatches/step incl. warm)\n", B, T0, T0 / pf0, pf0, pfe, dt * 1e3 / ntok, ntok / dt,
             B * ntok / dt, ntok, (double)(Enc::dispatches - d0) / (warm + ntok));
      fflush(stdout);
      // HY_BENCH_SHAPES="r,n;r,n;...": the decode timed again (ntok steps after 2 warm) per qmvm shape; the tokens must
      // equal across shapes (a row's bits do not depend on the shape). Lines "shape B=.. r,n .. ms/step same|DIFF".
      if (const char* sh = getenv("HY_BENCH_SHAPES")) {
        const ops::QmvmCfg keep = ops::qmvm_cfg;
        for (const char* p = sh; *p;) {
          int r = 0, n = 0;
          if (sscanf(p, "%d,%d", &r, &n) != 2) break;
          ops::qmvm_cfg.rps = r, ops::qmvm_cfg.nsg = n;
          auto sq = seqs;
          bool same = true;
          double ts = 0;
          for (int it = 0; it < 2 + ntok; it++) {
            if (it == 2) m.c.sync(), ts = ops::OpCtx::wall();
            std::vector<ops::SeqWork> w;
            for (int s = 0; s < B; s++) w.push_back({s, (int)sq[s].size() - 1, 1, &sq[s], &blocks[s]});
            m.step(w, X, B);
            for (int s = 0; s < B; s++) sq[s].push_back(argmaxp(m.logits(s), m.V));
          }
          const double dts = ops::OpCtx::wall() - ts;
          // tokens of the first run of this B continue from seqs; a shape run continues from the same point, so its first
          // 2 + ntok tokens must equal the main run's tokens after it: compare with a rerun at the original shape instead
          static std::vector<std::vector<int>> ref;
          if (r == keep.rps && n == keep.nsg) ref = sq;
          else if (!ref.empty()) for (int s = 0; s < B; s++) same &= ref[s] == sq[s];
          printf("shape B=%d %d,%d %.2f ms/step %s\n", B, r, n, dts * 1e3 / ntok, ref.empty() ? "(no ref)" : same ? "same" : "DIFF");
          fflush(stdout);
          while (*p && *p != ';') p++;
          if (*p) p++;
        }
        ops::qmvm_cfg = keep;
      }
      // HY_BENCH_ARMS="name:KNOB=v,KNOB=v;name2:..." (hy4-scale): the decode timed again per arm (2 warm + ntok steps from
      // the same point, settings applied in process, defaults restored after each); tokens compared with the first arm's
      // ("same" = every row's tokens equal). Knobs: HY_M1_MAX, HY_M1_SH, HY_RLOG_MM, HY_QMVM_MAX, HY_QMVM_YSPLIT,
      // HY_QMVM_MPS, HY_ABS_MM, HY_PF_MIN. HY_BENCH_ARM_PROF=n: n profiled steps per arm ("aprof" lines).
      if (const char* arms = getenv("HY_BENCH_ARMS")) {
        struct Def { int m1_max, sh, rlog, qmax, qys, qmps, amm, pfmin, rps, nsg, yrps, ynsg; };
        auto* dsp = m.lmqa.dec_sp.get();
        auto* dsw = m.lmqa.dec_sw.get();
        if (m.lmqa.amm_min < 0) m.lmqa.amm_min = knob::i(KN::HY_ABS_MM, 16);
        const Def d0{m.moe_op.m1_max, m.moe_op.sh_rows, m.moe_op.rlog_mm, ops::qmvm_cfg.max, ops::qmvm_cfg.ysplit,
                     ops::qmvm_cfg.mps, m.lmqa.amm_min, dsp ? dsp->route.big_min : 0, ops::qmvm_cfg.rps, ops::qmvm_cfg.nsg, ops::qmvm_cfg.yrps, ops::qmvm_cfg.ynsg};
        int poisonc = 0, poisons = 0;
        const bool pf_seq0 = m.pf_seq;
        int clean = 0, clean0 = getenv("HY_BENCH_ARM_CLEAN") ? atoi(getenv("HY_BENCH_ARM_CLEAN")) : 0;
        auto restore = [&] {
          m.moe_op.m1_max = d0.m1_max, m.moe_op.sh_rows = d0.sh, m.moe_op.rlog_mm = d0.rlog;
          ops::qmvm_cfg.max = d0.qmax, ops::qmvm_cfg.ysplit = d0.qys, ops::qmvm_cfg.mps = d0.qmps;
          ops::qmvm_cfg.rps = d0.rps, ops::qmvm_cfg.nsg = d0.nsg, ops::qmvm_cfg.yrps = d0.yrps, ops::qmvm_cfg.ynsg = d0.ynsg;
          m.pf_seq = pf_seq0;
          m.lmqa.amm_min = d0.amm;
          for (auto* dk : {dsp, dsw}) if (dk) dk->route.big_min = d0.pfmin;
        };
        auto set = [&](const std::string& k, int v) {
          if (k == "HY_M1_MAX") m.moe_op.m1_max = v;
          else if (k == "HY_M1_SH") m.moe_op.sh_rows = v;
          else if (k == "HY_RLOG_MM") m.moe_op.rlog_mm = v;
          else if (k == "HY_QMVM_MAX") ops::qmvm_cfg.max = v;
          else if (k == "HY_QMVM_YSPLIT") ops::qmvm_cfg.ysplit = v;
          else if (k == "HY_QMVM_MPS") ops::qmvm_cfg.mps = v;
          else if (k == "HY_ABS_MM") m.lmqa.amm_min = v;
          else if (k == "HY_PF_MIN") { for (auto* dk : {dsp, dsw}) if (dk) dk->route.big_min = v; }
          else if (k == "CLEAN") clean = v;
          else if (k == "HY_PF_SEQ") m.pf_seq = v;
          else if (k == "POISONC") poisonc = v, clean = v ? 1 : clean;
          else if (k == "POISONS") poisons = v;
          else if (k == "HY_QMVM_RPS") ops::qmvm_cfg.rps = v;
          else if (k == "HY_QMVM_NSG") ops::qmvm_cfg.nsg = v;
          else if (k == "HY_QMVM_YRPS") ops::qmvm_cfg.yrps = v;
          else if (k == "HY_QMVM_YNSG") ops::qmvm_cfg.ynsg = v;
          else { fprintf(stderr, "HY_BENCH_ARMS: unknown knob %s\n", k.c_str()); exit(1); }
        };
        // CLEAN=1 (per arm) / HY_BENCH_ARM_CLEAN=1: before the arm, zero every cache row from the arms' start position on
        // (latents; sparse layers' token keys and the group keys of groups from there), so the arm sees the memory a
        // first run sees (a debug check for reads beyond a row's position).
        // POISONC=1: as CLEAN but the rows are filled with 0xff bytes (NaN in bf16 / f32), so a read of a row beyond a
        // row's position turns its logits NaN. POISONS=1: before every step, every step scratch buffer (all c.scratch
        // allocations but the caches, the rope tables and the zero counts) is filled with 0xff: a read of a value not
        // written earlier in the same step turns NaN. Arms report steps with NaN logits.
        std::set<void*> keep_scr;
        for (auto& lc : m.caches) for (const BufRef* b : {&lc.lat, &lc.tk, &lc.gk}) if (b->buf) keep_scr.insert((__bridge void*)b->buf);
        for (const BufRef* b : {&m.inv_sparse, &m.inv_swa, &m.lmqa.zcnt, &m.moe_op.ctr}) if (b->buf) keep_scr.insert((__bridge void*)b->buf);
        auto poison_scratch = [&] {
          m.c.sync();
          for (auto& [b, n] : m.c.scratch_list)
            if (!keep_scr.count((__bridge void*)b)) memset(b.contents, 0xff, n);
        };
        auto zero_future = [&] {
          m.c.sync();
          for (int s = 0; s < B; s++) {
            const int p0 = (int)seqs[s].size() - 1, p1 = std::min((int)blocks[s].size() * 32, p0 + 64 + 2 + ntok);
            for (int li = 0; li < m.nl_res; li++) {
              auto& lc = m.caches[li];
              for (int p = p0; p < p1; p++) {
                const size_t row = (size_t)blocks[s][p / 32] * 32 + p % 32;
                const int fill = poisonc ? 0xff : 0;
                memset(lc.lat.ptr<char>() + row * 576 * 2, fill, 576 * 2);
                if (lc.tk.buf) memset(lc.tk.ptr<char>() + row * 128 * 4, fill, 128 * 4);
                if (lc.gk.buf && p % 4 == 0) memset(lc.gk.ptr<char>() + (row / 4) * 128 * 4, fill, 128 * 4);
              }
            }
          }
        };
        std::vector<std::vector<int>> ref;
        const int aprof = getenv("HY_BENCH_ARM_PROF") ? atoi(getenv("HY_BENCH_ARM_PROF")) : 0;
        std::string all = arms;
        size_t p = 0;
        while (p < all.size()) {
          size_t q = all.find(';', p);
          if (q == std::string::npos) q = all.size();
          const std::string arm = all.substr(p, q - p);
          p = q + 1;
          const size_t c = arm.find(':');
          const std::string name = arm.substr(0, c);
          restore();
          clean = clean0, poisonc = 0, poisons = 0;
          if (c != std::string::npos)
            for (size_t a = c + 1; a < arm.size();) {
              size_t b = arm.find(',', a);
              if (b == std::string::npos) b = arm.size();
              const std::string kv = arm.substr(a, b - a);
              const size_t eq = kv.find('=');
              if (eq != std::string::npos) set(kv.substr(0, eq), atoi(kv.c_str() + eq + 1));
              a = b + 1;
            }
          if (clean) zero_future();
          auto sq = seqs;
          double ts = 0;
          const uint64_t da = Enc::dispatches;
          int nan_steps = 0, first_nan = -1;
          for (int it = 0; it < 2 + ntok; it++) {
            if (poisons) poison_scratch();
            if (it == 2) m.c.sync(), ts = ops::OpCtx::wall();
            std::vector<ops::SeqWork> w;
            for (int s = 0; s < B; s++) w.push_back({s, (int)sq[s].size() - 1, 1, &sq[s], &blocks[s]});
            m.step(w, X, B);
            bool nan = false;
            for (int s = 0; s < B; s++) {
              const float* lg = m.logits(s);
              if (poisonc || poisons) for (int v = 0; v < m.V; v++) if (lg[v] != lg[v]) { nan = true; break; }
              sq[s].push_back(argmaxp(lg, m.V));
            }
            if (nan) { nan_steps++; if (first_nan < 0) first_nan = it; }
          }
          if (poisonc || poisons) printf("poison B=%d %s: NaN logits in %d of %d steps (first at step %d)\n", B, name.c_str(), nan_steps, 2 + ntok, first_nan);
          const double dts = ops::OpCtx::wall() - ts;
          int ndiff = 0;
          if (ref.empty()) ref = sq;
          else for (int s = 0; s < B; s++) ndiff += ref[s] != sq[s];
          printf("arm B=%d %-12s %.2f ms/step %.1f tok/s total %.0f dispatches/step %s (%s)\n", B, name.c_str(),
                 dts * 1e3 / ntok, B * ntok / dts, (double)(Enc::dispatches - da) / (2 + ntok),
                 ndiff ? ("DIFF rows " + std::to_string(ndiff)).c_str() : "same", arm.c_str());
          fflush(stdout);
          if (argc >= 8) {  // OUT.B<b>.<arm>.txt: this arm's tokens after the prompt (main run's first), one line per row
            FILE* f = fopen((std::string(argv[7]) + ".B" + std::to_string(B) + "." + name + ".txt").c_str(), "w");
            for (int s = 0; s < B; s++) {
              const size_t p0 = (only >= 0 && s == 0 ? seqs0[only] : seqs0[s]).size();
              for (size_t i = p0; i < sq[s].size(); i++) fprintf(f, "%d ", sq[s][i]);
              fprintf(f, "\n");
            }
            fclose(f);
          }
          if (aprof > 0) {
            auto* pm = new std::map<std::string, double>;
            auto* hm = new std::map<std::string, uint64_t>;
            Enc::prof = pm, Enc::hist = hm;
            for (int it = 0; it < aprof; it++) {
              std::vector<ops::SeqWork> w;
              for (int s = 0; s < B; s++) w.push_back({s, (int)sq[s].size() - 1, 1, &sq[s], &blocks[s]});
              m.step(w, X, B);
              for (int s = 0; s < B; s++) sq[s].push_back(argmaxp(m.logits(s), m.V));
            }
            m.c.sync();
            Enc::prof = nullptr, Enc::hist = nullptr;
            std::vector<std::pair<double, std::string>> v;
            double tot = 0;
            for (auto& [k, ms] : *pm) v.push_back({ms / aprof, k}), tot += ms / aprof;
            std::sort(v.rbegin(), v.rend());
            for (auto& [ms, k] : v)
              if (ms >= 0.05) printf("aprof B=%d %s %-34s %8.3f ms/step %6.1f calls/step\n", B, name.c_str(), k.c_str(), ms,
                                     (double)(*hm)[k] / aprof);
            printf("aprof B=%d %s total %.2f ms/step isolated\n", B, name.c_str(), tot);
            fflush(stdout);
            delete pm, delete hm;
          }
        }
        restore();
      }
      // HY_BENCH_PROF=n: n more decode steps with every dispatch timed alone (Enc::prof, isolated GPU ms; overstates
      // the real step), after the timed steps (their bits and times are untouched). Lines "kprof B=.. name ms/step calls/step".
      if (const char* pe = getenv("HY_BENCH_PROF"); pe && atoi(pe) > 0) {
        const int np = atoi(pe);
        auto* pm = new std::map<std::string, double>;
        auto* hm = new std::map<std::string, uint64_t>;
        Enc::prof = pm, Enc::hist = hm;
        for (int it = 0; it < np; it++) {
          std::vector<ops::SeqWork> w;
          for (int s = 0; s < B; s++) w.push_back({s, (int)seqs[s].size() - 1, 1, &seqs[s], &blocks[s]});
          m.step(w, X, B);
          for (int s = 0; s < B; s++) {
            gen[s].push_back(argmaxp(m.logits(s), m.V));
            seqs[s].push_back(gen[s].back());
          }
        }
        m.c.sync();
        Enc::prof = nullptr, Enc::hist = nullptr;
        std::vector<std::pair<double, std::string>> v;
        double tot = 0;
        for (auto& [k, ms] : *pm) v.push_back({ms / np, k}), tot += ms / np;
        std::sort(v.rbegin(), v.rend());
        for (auto& [ms, k] : v)
          printf("kprof B=%d %-34s %8.3f ms/step %6.1f calls/step\n", B, k.c_str(), ms, (double)(*hm)[k] / np);
        printf("kprof B=%d total %.2f ms/step isolated\n", B, tot);
        delete pm, delete hm;
      }
      if (argc >= 8) {
        FILE* f = fopen((std::string(argv[7]) + ".B" + std::to_string(B) + (only >= 0 ? "s" + std::to_string(only) : "") + ".txt").c_str(), "w");
        for (auto& v : gen) {
          for (int x : v) fprintf(f, "%d ", x);
          fprintf(f, "\n");
        }
        fclose(f);
      }
    }
    m.c.prof_dump("bench");
    return 0;
  }
  if (cmd == "engram" && argc >= 6) {
    auto seqs = read_toks(argv[3]);
    Hy4 m(g, ck);
    const int li = atoi(argv[4]);
    if (!m.engram[li]) { fprintf(stderr, "layer %d has no Engram\n", li); return 1; }
    std::vector<float> out(seqs[0].size() * 1536);
    for (size_t p = 0; p < seqs[0].size(); p++) m.engram[li]->lookup(seqs[0].data(), (int)p, &out[p * 1536]);
    FILE* f = fopen(argv[5], "wb");
    fwrite(out.data(), 4, out.size(), f);
    fclose(f);
    return 0;
  }
  fprintf(stderr, "bad command\n");
  return 1;
}
