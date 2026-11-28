// ds_server: DeepSeek-V4.1-Flash behind inferd's engine socket protocol (tools/server.mm's header), so the unmodified
// front end (frontend/serve.py) and benchmarks drive it. 2026-11-20, first serving version: src/dsv41_model.h with
// continuous batching (every running sequence decodes one row per step; prompts are prefilled in chunks beside them,
// up to step_tokens rows a step), greedy or host-sampled tokens (temperature / top_p / top_k / seed), stop ids,
// max_tokens, cancel, the logits processing fields and logprobs of src/core/logits_proc.h. No structured output,
// contexts or images: such requests answer an error. "vocab" is accepted and ignored, other ops answer an error.
// p20-ds (21 Nov): greedy steps take GPU picks (no logits copy); DS_CONE marks a prompt's last chunk (prompt_end);
// DS_DSPARK=K: a greedy request decoding alone runs DSpark rounds (draft, verify up to K drafts, keep the matching
// prefix + the target's token): its output is identical to plain decoding.
// usage: ds_server MODEL_DIR SOCKET TABLES_JSON [max_running=32] [step_tokens=2048] [max_ctx=131072]
#include <poll.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>
#include <deque>
#include <list>
#include <memory>
#include <random>
#include "../src/dsv41_model.h"
#include "../src/core/logits_proc.h"
#include "../src/models/dsv41/dspark.h"

struct Req {
  uint64_t id = 0;
  std::vector<int> prompt, out;
  std::vector<int> stop;
  bool bad = false;  // ended by an invalid pick (non-finite logits): its state is not reused
  int max_tokens = 16, done_pref = 0;
  float temp = 0, top_p = 1;
  int top_k = 0;
  std::mt19937_64 rng;
  std::unique_ptr<DsSeq> seq;
  bool cancelled = false, finished = false;
  int stop_tok = -1, cached = 0;
  uint64_t adm = 0;  // admission order (DS_CLASS: prefilling requests take turns in it)
  uint64_t dround = 0;  // DS_CLASS: the decode round this request last took a step in
  std::unique_ptr<DsSnap> snap;  // the state at this prompt's end (kept with the sequence for the next turn)
  // vLLM's logits processing and logprobs (src/core/logits_proc.h): such a request samples on the host from its logits
  // row on every token (no GPU picks, no DSpark rounds).
  lproc::Params proc;
  lproc::State pst;
  bool plain_greedy() const { return temp <= 0 && !proc.needs_row(); }
};
// Finished sequences kept for prefix reuse (an agent's next turn re-sends the whole conversation): LRU.
struct Cached { std::unique_ptr<DsSeq> seq; std::unique_ptr<DsSnap> snap; uint64_t used = 0; };

static int sample(const float* lg, int V, Req& r) {
  if (r.proc.active())
    return lproc::sample_active(lg, V, r.proc, r.pst, (int)r.out.size(), r.stop.data(), (int)r.stop.size(), r.temp,
                                r.top_p, r.top_k, r.rng);
  if (r.temp <= 0) { int b = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[b]) b = v; return b; }
  std::vector<int> idx(V);
  for (int v = 0; v < V; v++) idx[v] = v;
  const int k = r.top_k > 0 ? std::min(r.top_k, V) : V;
  std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
  std::vector<double> p(k);
  double s = 0;
  for (int i = 0; i < k; i++) { p[i] = std::exp((lg[idx[i]] - lg[idx[0]]) / r.temp); s += p[i]; }
  double cum = 0;
  int n = k;
  for (int i = 0; i < k; i++) { cum += p[i] / s; if (cum >= r.top_p) { n = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < n; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < n; i++) { u -= p[i]; if (u <= 0) return idx[i]; }
  return idx[n - 1];
}

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_server");  // --preset, --print-config (printed once loaded)
  if (argc < 4) { fprintf(stderr, "usage: ds_server MODEL SOCKET TABLES [max_running=32] [step_tokens=2048] [max_ctx=131072]\n"); return 1; }
  knob::print_startup(stderr, "ds_server");  // the preset's differences from exact and every knob the environment sets
  signal(SIGPIPE, SIG_IGN);
  const int max_running = argc > 4 ? atoi(argv[4]) : 32, step_tokens = argc > 5 ? atoi(argv[5]) : 2048;
  const int max_ctx = argc > 6 ? atoi(argv[6]) : 131072;
  const bool no_prefetch = knob::present(KN::DS_NO_PREFETCH);  // Engram prefetch of the next prompt chunk (default on)
  const int seq_cap = knob::i(KN::DS_SEQ_CAP, max_ctx);  // room for later turns
  const int cache_n = knob::i(KN::DS_CACHE_SEQS, 2 * max_running);  // finished sequences kept
  // DS_CLASS (default 1; IDEAS #76): no mixed steps. A step holds either every decode row, or ONE request's prompt chunk
  // (prefilling requests take turns), cut where it is cut when the request is alone: up to step_tokens rows from its
  // own position. The model's kernels route by a step's rows, so in a mixed step a decode row beside a chunk ran the
  // prefill kernels (ds_batch_test --mixed: 24 of 24 steps differ from alone) and a chunk's cut depended on the other
  // requests. With one class a step, every step a request takes part in is a step it would run alone (decode steps of
  // up to DS_ROWS rows are batch invariant: ds_batch_test), so a served reply equals the same request sent alone.
  // DS_DEC_PER_PF decode steps run between two chunk steps while both kinds wait. 0: one mixed step (the old rule).
  const bool cls = knob::i(KN::DS_CLASS) > 0;
  const int dec_per_pf = std::max(1, knob::i(KN::DS_DEC_PER_PF));
  unsigned long long steps_dec = 0, steps_pf = 0, steps_mix = 0;
  // More decoding requests than DS_ROWS: a decode round is several steps of at most DS_ROWS rows (each request one
  // row a round), so every decode step stays on the batch-invariant row kernels whatever the number of requests.
  // Opt-in (env DS_DEC_SPLIT=1) until a served run with more decoders than DS_ROWS has exercised it.
  // DS_CLASS_PACK (config.h, default 1 under DS_CLASS): a chunk step takes further prefilling requests' chunks after
  // the turn's, in turn order, while each is cut exactly as when alone (up to step_tokens rows from its own position),
  // is longer than max(32, DS_GATHER_ROWS) = 64 rows, and the step stays within step_tokens rows. The 64-row floor:
  // alone, a chunk of <= DS_GATHER_ROWS rows runs the routed experts on the gather GEMVs; packed it would run the expert
  // GEMM and get other bits (ds_batch_test --ragged: 33 / 64 rows differ, 65..1000 equal). Wins back the chunk steps of
  // many short follow-up turns (quick64 16 agents 131.8 -> 139.2 tok/s). 0 = one request's chunk a step.
  const bool pack = cls && knob::i(KN::DS_CLASS_PACK) > 0;
  unsigned long long packed_chunks = 0;
  const bool dec_split = knob::i(KN::DS_DEC_SPLIT, 0) > 0;
  const int dec_cap = cls && dec_split && knob::i(KN::DS_ROWS) > 0 ? std::min(knob::i(KN::DS_ROWS), 32) : 1 << 30;
  setenv("RESIDENCY", "1", 0);  // 279 GiB of weights: without a residency set every command buffer re-wires its layer
  @autoreleasepool {
    Gpu g("build/core.metallib");
    Checkpoint ck(argv[1]);
    Dsv41 m(g, ck);
    const double t0 = CFAbsoluteTimeGetCurrent();
    m.load(argv[3], step_tokens + max_running);
    const int dspark_k = knob::i(KN::DS_DSPARK);
    std::unique_ptr<DsDraft> dr;
    if (dspark_k > 0) { dr = std::make_unique<DsDraft>(m); dr->load(); }
    size_t sp_rounds = 0, sp_acc = 0;
    const int sp_mode = knob::i(KN::DS_DSPARK_AUTO);
    const bool sp_auto = sp_mode != 0;
    DsDepth sp_depth(sp_mode, knob::i(KN::DS_DSPARK_AUTO_KMAX));
    unsigned long long sp_last = ~0ull;
    size_t sp_hk[9] = {};
    // DS_EARLY (default 1): drafts behind the verify. A round's verify step encodes the next
    // round's drafter pass right behind its picks (DsDraft::encode_chain); the next round takes those drafts when it is
    // the same request at the position the chain drafted for.
    const bool sp_early = knob::i(KN::DS_EARLY) > 0;
    uint64_t ch_id = 0;
    int ch_pos = -1, ch_d[8];
    size_t sp_chained = 0, sp_early_bad = 0;
    printf("ds_server: deepseek_v41 loaded in %.1f s; max_running %d, step_tokens %d, max_ctx %d\n",
           CFAbsoluteTimeGetCurrent() - t0, max_running, step_tokens, max_ctx);
    fflush(stdout);
    knob::print_if_requested();
    unlink(argv[2]);
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un a{};
    a.sun_family = AF_UNIX;
    strncpy(a.sun_path, argv[2], sizeof a.sun_path - 1);
    if (bind(ls, (sockaddr*)&a, sizeof a) || listen(ls, 1)) { perror("ds_server: socket"); return 1; }
    chmod(argv[2], 0600);
    printf("ds_server: listening on %s\n", argv[2]);
    fflush(stdout);
    std::vector<float> logits;
    while (true) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      std::string inbuf, outbuf;
      std::deque<std::unique_ptr<Req>> waiting;
      std::list<std::unique_ptr<Req>> running;
      std::list<Cached> cache;
      uint64_t tick = 0, adm_seq = 0, last_adm = 0;  // last_adm: the request whose chunk ran last (DS_CLASS)
      int dec_run = 1 << 20;  // decode rounds since the last chunk step (a first chunk never waits)
      uint64_t dround = 1;
      bool round_open = false;  // a decode round's later steps come before any chunk step
      auto retire = [&](Req& r) {  // keep the sequence (and its prompt-end snapshot) for the next turn, LRU-bounded
        if (r.seq && r.snap && cache_n > 0 && !r.bad) {
          cache.push_back(Cached{std::move(r.seq), std::move(r.snap), ++tick});
          while ((int)cache.size() > cache_n) {
            auto lru = std::min_element(cache.begin(), cache.end(), [](const Cached& a, const Cached& b) { return a.used < b.used; });
            m.free_seq(*lru->seq); m.free_snap(*lru->snap); cache.erase(lru);
          }
        } else if (r.seq) { m.free_seq(*r.seq); if (r.snap) m.free_snap(*r.snap); }
      };
      bool open = true;
      auto send = [&](const std::string& s) { outbuf += s; outbuf += "\n"; };
      auto done = [&](Req& r, const std::string& why) {
        char b[256];
        snprintf(b, sizeof b, "{\"id\":%llu,\"done\":\"%s\",\"p\":%zu,\"c\":%zu,\"cached\":%d,\"spec\":0%s}", (unsigned long long)r.id,
                 why.c_str(), r.prompt.size(), r.out.size() + (r.stop_tok >= 0 ? 1 : 0), r.cached,
                 r.stop_tok >= 0 ? (",\"stop_tok\":" + std::to_string(r.stop_tok)).c_str() : "");
        send(b);
      };
      while (open) {
        // One pool an iteration (IDEAS #98): with only main()'s pool, every autoreleased GPU object of a step (command
        // buffers and what they retain, MTLBuffer.contents' owners) lived until exit, so a replaced or freed buffer
        // (sequence caches, snapshots, regrown scratch) was never returned. Allocation lifetime only.
        @autoreleasepool {
        // flush output, read input (block only when idle)
        while (!outbuf.empty()) {
          ssize_t k = write(fd, outbuf.data(), outbuf.size());
          if (k <= 0) { open = false; break; }
          outbuf.erase(0, k);
        }
        if (!open) break;
        pollfd p{fd, POLLIN, 0};
        const bool idle = waiting.empty() && running.empty();
        // Drain everything readable, not one read a step: a large request comes through the 8 KB AF_UNIX buffer in
        // pieces, and one read per engine step stretched it over many steps (first-token time; Inkling lane, 22 Nov).
        // While a line is incomplete, wait up to 5 ms for each next piece (the writer refills as fast as we drain).
        for (int to = idle ? 1000 : 0; poll(&p, 1, to) > 0;) {
          char b[1 << 16];
          ssize_t k = read(fd, b, sizeof b);
          if (k <= 0) { open = false; break; }
          inbuf.append(b, k);
          const bool partial = inbuf.back() != '\n';
          to = partial ? 5 : 0;
          if (idle && !partial) break;
        }
        if (!open) break;
        size_t nl;
        while ((nl = inbuf.find('\n')) != std::string::npos) {
          std::string line = inbuf.substr(0, nl);
          inbuf.erase(0, nl + 1);
          if (line.empty()) continue;
          json::Value v;
          try { v = json::parse(line); } catch (...) { open = false; break; }
          const std::string op = v.has("op") ? v["op"].s : "gen";
          const uint64_t id = v.has("id") ? (uint64_t)v["id"].i64() : 0;
          if (op == "vocab") continue;
          if (op == "cancel") {
            for (auto& r : running) if (r->id == id) r->cancelled = true;
            for (auto& r : waiting) if (r->id == id) r->cancelled = true;
            continue;
          }
          if (op != "gen") {
            char b[160];
            snprintf(b, sizeof b, "{\"id\":%llu,\"done\":\"%s\",\"p\":0,\"c\":0,\"cached\":0}", (unsigned long long)id,
                     op == "stats" ? "ok" : "error: not supported by ds_server");
            send(b);
            continue;
          }
          auto r = std::make_unique<Req>();
          r->id = id;
          for (auto& t : v["tokens"].a) r->prompt.push_back(t.i());
          if (v.has("max_tokens")) r->max_tokens = v["max_tokens"].i();
          if (v.has("temperature")) r->temp = (float)v["temperature"].n;
          if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
          if (v.has("top_k")) r->top_k = v["top_k"].i();
          r->rng.seed(v.has("seed") ? (uint64_t)v["seed"].i64() : std::random_device{}());
          if (v.has("stop")) for (auto& t : v["stop"].a) if (t.type != json::Value::Arr) r->stop.push_back(t.i());
          // Everything the front end may forward is honoured or refused, never dropped (sampling lane, 25 Nov: a
          // json_schema used to be ignored here, so "strict" structured output came back unconstrained).
          if (v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
            done(*r, "error: not supported by ds_server (contexts, structured output, images)");
            continue;
          }
          if (const std::string bad = lproc::parse(v, r->proc, m.V); !bad.empty()) {
            done(*r, "error: bad request: " + bad);
            continue;
          }
          r->pst.init(r->proc, r->prompt, m.V);
          if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens > max_ctx) {
            Req& q = *r;
            done(q, r->prompt.empty() ? "error: empty prompt" : "error: prompt plus max_tokens exceeds max_context");
            continue;
          }
          waiting.push_back(std::move(r));
        }
        // drop cancelled, admit
        for (auto it = running.begin(); it != running.end();) {
          if ((*it)->cancelled) { done(**it, "cancelled"); retire(**it); it = running.erase(it); } else ++it;
        }
        for (auto it = waiting.begin(); it != waiting.end();) {
          if ((*it)->cancelled) { done(**it, "cancelled"); it = waiting.erase(it); } else ++it;
        }
        while (!waiting.empty() && (int)running.size() < max_running) {
          auto r = std::move(waiting.front());
          waiting.pop_front();
          // prefix reuse: the cached sequence whose prompt-end snapshot is the longest prefix of this prompt
          auto best = cache.end();
          for (auto it = cache.begin(); it != cache.end(); ++it) {
            const DsSnap& sn = *it->snap;
            if (sn.pos <= 0 || sn.pos >= (int)r->prompt.size() || it->seq->cap < (int)r->prompt.size() + r->max_tokens + 8) continue;
            if (!std::equal(sn.hist.begin(), sn.hist.begin() + sn.pos, r->prompt.begin())) continue;
            if (best == cache.end() || sn.pos > best->snap->pos) best = it;
          }
          if (best != cache.end()) {
            r->seq = std::move(best->seq);
            m.restore(*r->seq, *best->snap);
            r->done_pref = r->cached = best->snap->pos;
            r->snap = std::move(best->snap);  // reused for this prompt's own end
            cache.erase(best);
          } else {
            r->seq = std::make_unique<DsSeq>();
            m.init_seq(*r->seq, std::max((int)r->prompt.size() + r->max_tokens + 8, std::min(max_ctx, seq_cap)));
            if (dr) dr->init_seq(*r->seq);
          }
          r->adm = ++adm_seq;
          running.push_back(std::move(r));
        }
        if (running.empty()) continue;
        // emit one generated token of r (stop ids and max_tokens end it)
        auto emit = [&](Req& r, int t, const float* row = nullptr) {  // row: t's logits row (logprobs)
          if (t < 0 || t >= m.V) {  // an all-NaN row argmaxes to -1: end this request, never feed the id back (Engram tmap[-1])
            fprintf(stderr, "ds_server: request %llu: invalid token %d after %zu (non-finite logits); ended\n", (unsigned long long)r.id, t, r.out.size());
            r.bad = true; r.finished = true;
            done(r, "error: invalid token (non-finite logits)");
            return;
          }
          r.out.push_back(t);
          const bool stop = std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end();
          if (!stop) {  // a stop id is not a token of the reply: it goes in the done event (as tools/server.mm)
            r.pst.note(r.proc, t);
            char b[96];
            snprintf(b, sizeof b, "{\"id\":%llu,\"t\":[%d]", (unsigned long long)r.id, t);
            std::string ln = b;
            if (r.proc.logprobs >= 0 && row)
              ln += lproc::logprob_json([row](int i) { return row[i]; }, m.V, t, r.proc.logprobs);
            send(ln + "}");
          }
          if (stop || (int)r.out.size() >= r.max_tokens) {
            if (stop) { r.out.pop_back(); r.stop_tok = t; }
            done(r, stop ? "stop" : "length");
            r.finished = true;
          }
        };
        if (dr && running.size() == 1 && waiting.empty()) {  // DSpark round: one greedy request decoding alone
          Req& r = *running.front();
          const int kmax = std::min({dspark_k, dr->W, r.max_tokens - (int)r.out.size() - 1});
          if (r.id != sp_last) { sp_last = r.id; sp_depth.new_request(); }
          const int k = sp_auto && kmax > 0 ? sp_depth.choose(kmax) : kmax;
          if (r.done_pref == (int)r.prompt.size() && r.plain_greedy() && kmax > 0) {
            const double ta = CFAbsoluteTimeGetCurrent();
            DsSeq& s = *r.seq;
            const int anchor = r.out.back(), P = s.pos;
            int d[8], pk[8];
            if (k > 0) {
              if (ch_id == r.id && ch_pos == P) { memcpy(d, ch_d, sizeof d); sp_chained++; } else dr->draft(s, anchor, P, d);
              sp_depth.note(r.out.size(), d, dr->W);
            }
            ch_pos = -1;
            std::vector<Dsv41::Item> vi{{&s, {anchor}, true}};
            for (int j = 0; j < k; j++) vi[0].toks.push_back(d[j]);
            const bool chain = sp_early && k > 0;
            if (chain) { dr->reserve(); m.after_picks = [&](Enc& e) { dr->encode_chain(e, s, P, k); }; }
            m.step(vi, nullptr, pk);
            m.after_picks = nullptr;
            int a = 0;
            while (a < k && d[a] == pk[a]) a++;
            if (chain) {
              const int* er = dr->early_res.ptr<int>();
              if (er[0] == a && er[1] == pk[a]) { ch_id = r.id; ch_pos = P + a + 1; memcpy(ch_d, dr->drafts.ptr<int>(), (size_t)dr->W * 4); }
              else sp_early_bad++;
            }
            m.verify_keep(s, P, a + 1);
            if (!chain) dr->ingest(s, 0, P, a + 1);
            sp_rounds++; sp_acc += a; sp_hk[k]++;
            sp_depth.update(k, a, CFAbsoluteTimeGetCurrent() - ta);
            for (int j = 0; j <= a && !r.finished; j++) emit(r, j < a ? d[j] : pk[a]);
            if (!r.finished) sp_depth.resolve(r.out);
            if (r.finished) {
              printf("ds_server: dspark %zu rounds, %zu drafts accepted (%.2f tokens a round, all requests so far)\n", sp_rounds,
                     sp_acc, sp_rounds ? 1.0 + (double)sp_acc / sp_rounds : 0.0);
              printf("ds_server: dspark depth histogram (all requests so far):");
              for (int j = 0; j <= 8; j++) printf(" %zu", sp_hk[j]);
              if (sp_early) printf("; early: %zu rounds took chained drafts, %zu chains disagreed", sp_chained, sp_early_bad);
              printf("\n");
              fflush(stdout);
              retire(r); running.clear();
            }
            continue;
          }
        }
        // one step: decode rows first, then prefill chunks up to the budget
        std::vector<Dsv41::Item> items;
        std::vector<Req*> who;
        int budget = step_tokens;
        // DS_CLASS: this step's class. 0 = the decode rows, 1 = one request's prompt chunk, 2 = mixed (DS_CLASS=0).
        int n_dec = 0, n_pf = 0;
        for (auto& r : running) (r->done_pref == (int)r->prompt.size() ? n_dec : n_pf)++;
        const int pass = !cls ? 2 : n_pf == 0 || (round_open && n_dec > dec_cap) ? 0 : n_dec == 0 ? 1 : dec_run >= dec_per_pf ? 1 : 0;
        // the prefilling request after the one served last, in admission order (skip: one that ends its prompt now)
        auto pf_turn = [&](uint64_t last, const Req* skip) {
          Req *first = nullptr, *next = nullptr;
          for (auto& r : running) {
            if (r->done_pref == (int)r->prompt.size() || r.get() == skip) continue;
            if (!first || r->adm < first->adm) first = r.get();
            if (r->adm > last && (!next || r->adm < next->adm)) next = r.get();
          }
          return next ? next : first;
        };
        Req* turn = pass == 1 ? pf_turn(last_adm, nullptr) : nullptr;
        if (pass == 0 && n_dec > dec_cap) {  // the next dec_cap requests of this round (admission order)
          int left = 0;
          for (auto& r : running) left += r->done_pref == (int)r->prompt.size() && r->dround < dround;
          if (left == 0) { dround++; left = n_dec; }
          for (auto& r : running)
            if (r->done_pref == (int)r->prompt.size() && r->dround < dround && (int)items.size() < dec_cap) {
              items.push_back({r->seq.get(), {r->out.back()}}); who.push_back(r.get()); r->dround = dround;
            }
          round_open = left > (int)items.size();
        } else if (pass != 1) {
          round_open = false;
          for (auto& r : running)
            if (r->done_pref == (int)r->prompt.size()) { items.push_back({r->seq.get(), {r->out.back()}}); who.push_back(r.get()); budget--; }
        }
        if (pass == 1) budget = step_tokens;
        if (pass != 0)
        for (auto& r : running) {
          if (r->done_pref == (int)r->prompt.size() || budget <= 0) continue;
          if (pass == 1 && r.get() != turn) continue;
          const int k = std::min(budget, (int)r->prompt.size() - r->done_pref);
          items.push_back({r->seq.get(), std::vector<int>(r->prompt.begin() + r->done_pref, r->prompt.begin() + r->done_pref + k), false,
                           r->done_pref + k == (int)r->prompt.size()});
          who.push_back(r.get());
          budget -= k;
        }
        // A step whose rows after the cone would pass the scratch (step rows + one cone) loses its last prompt chunks
        // to the next step, instead of Dsv41::step aborting the server. With this loop's plan it cannot happen (only
        // the request that follows a prompt end in a step can be mid-prompt, so a step holds at most one stale
        // prompt-end chunk: at most 2541 + 2047 rows of 4597); the check is for plans that change.
        while (items.size() > 1 && !m.fits(items) && who.back()->done_pref < (int)who.back()->prompt.size()) {
          fprintf(stderr, "ds_server: step of %zu items would have %d rows after the cone (max %d): request %llu's chunk of %zu rows waits a step\n",
                  items.size(), m.rows_after(items), m.max_rows, (unsigned long long)who.back()->id, items.back().toks.size());
          items.pop_back(); who.pop_back();
        }
        uint64_t turn_last = turn ? turn->adm : 0;  // the last request served by this chunk step
        // A chunk packs only above every row threshold a step routes by: alone, a chunk of <= DS_GATHER_ROWS (64) rows
        // takes the routed experts' gather GEMVs and packed it would take the expert GEMM (pack1 ragl: 33 and 64 rows
        // differ, 128 / 255 / 511 / 1000 equal); the row kernels (DS_ROWS <= 32) sit below that.
        const int pack_min = std::max(32, m.gather_rows);
        if (pass == 1 && pack && turn && items.size() == 1 && (int)items[0].toks.size() > pack_min) {
          int used = (int)items[0].toks.size();
          std::vector<Req*> pf;  // the other prefilling requests, in turn order after `turn`
          for (auto& r : running) if (r->done_pref < (int)r->prompt.size() && r.get() != turn) pf.push_back(r.get());
          std::sort(pf.begin(), pf.end(), [&](Req* a, Req* b) {
            const bool wa = a->adm < turn->adm, wb = b->adm < turn->adm;  // those before `turn` come after the wrap
            return wa != wb ? wb : a->adm < b->adm;
          });
          for (Req* r : pf) {
            const int k = std::min(step_tokens, (int)r->prompt.size() - r->done_pref);  // its cut when alone
            if (k <= pack_min || used + k > step_tokens) break;  // turn order is kept: stop at the first that does not fit
            items.push_back({r->seq.get(), std::vector<int>(r->prompt.begin() + r->done_pref, r->prompt.begin() + r->done_pref + k), false,
                             r->done_pref + k == (int)r->prompt.size()});
            who.push_back(r);
            if (!m.fits(items)) { items.pop_back(); who.pop_back(); break; }
            used += k; turn_last = r->adm; packed_chunks++;
          }
        }
        if (items.empty()) continue;
        logits.resize(items.size() * (size_t)m.V);
        if (!no_prefetch && cls && pass == 1 && items.size() > 1) m.pf_next.clear();  // packed: no prediction
        else if (!no_prefetch && cls) {  // Engram rows of the next step's chunk, when the next step is a chunk step
          // After this step: the chunk's request has moved on (or decodes); a decode step leaves the prompts as they are.
          const bool ends = turn && turn->done_pref + (int)items[0].toks.size() == (int)turn->prompt.size();
          const int nd1 = n_dec + (ends ? 1 : 0), np1 = n_pf - (ends ? 1 : 0);
          const int run1 = pass == 1 ? 0 : round_open ? -1 : dec_run + 1;  // -1: the next step is this round's
          std::vector<Dsv41::EgPrefetch> next;
          if (np1 > 0 && !round_open && (nd1 == 0 || run1 >= dec_per_pf)) {
            Req* nx = pf_turn(pass == 1 ? turn->adm : last_adm, ends ? turn : nullptr);
            if (nx) {
              const int p0 = nx->done_pref + (nx == turn ? (int)items[0].toks.size() : 0);
              const int k = std::min(step_tokens, (int)nx->prompt.size() - p0);
              Dsv41::EgPrefetch q;
              q.s = nx->seq.get(); q.p0 = p0;
              q.toks.assign(nx->prompt.begin() + p0, nx->prompt.begin() + p0 + k);
              for (int p = p0 - 3; p < p0 + k; p++) q.ctx.push_back(p >= 0 ? nx->prompt[p] : 0);
              next.push_back(std::move(q));
            }
          }
          m.pf_next = std::move(next);
        } else if (!no_prefetch) {  // Engram rows of the chunk each prefilling request takes next (the step after this one)
          std::vector<Dsv41::EgPrefetch> next;
          int nb = step_tokens;
          for (auto& r : running) if (r->done_pref == (int)r->prompt.size()) nb--;  // decoding requests' rows
          for (size_t i = 0; i < items.size() && nb > 0; i++) {
            Req& r = *who[i];
            if (r.done_pref >= (int)r.prompt.size()) continue;
            const int p0 = r.done_pref + (int)items[i].toks.size(), left = (int)r.prompt.size() - p0;
            if (left <= 0) { nb--; continue; }  // it decodes next
            const int k = std::min(nb, left);
            Dsv41::EgPrefetch q;
            q.s = r.seq.get(); q.p0 = p0;
            q.toks.assign(r.prompt.begin() + p0, r.prompt.begin() + p0 + k);
            for (int p = p0 - 3; p < p0 + k; p++) q.ctx.push_back(p >= 0 ? r.prompt[p] : 0);
            next.push_back(std::move(q));
            nb -= k;
          }
          m.pf_next = std::move(next);
        }
        bool greedy = true;
        for (Req* q : who) greedy = greedy && q->plain_greedy();
        std::vector<int> picks(items.size());
        if (greedy) m.step(items, nullptr, picks.data());  // GPU argmax, no logits copy
        else m.step(items, logits.data());
        (pass == 0 ? steps_dec : pass == 1 ? steps_pf : steps_mix)++;
        if (pass == 1) { dec_run = 0; last_adm = turn_last; } else if (pass == 0 && !round_open && dec_run < (1 << 20)) dec_run++;
        if (dr)  // DSpark context: the last rows of every prompt chunk (taps rows follow the items' rows at the step's end)
          for (size_t i = 0, r0 = 0; i < items.size(); r0 += m.rows_out[i], i++) {
            Req& q = *who[i];
            if (q.done_pref >= (int)q.prompt.size() || (m.cone_mid > 0 && !items[i].prompt_end)) continue;
            const int n = m.rows_out[i], kk = std::min(n, 128), end = q.done_pref + (int)items[i].toks.size();
            dr->ingest(*q.seq, (int)r0 + n - kk, end - kk, kk);
          }
        for (size_t i = 0; i < items.size(); i++) {
          Req& r = *who[i];
          if (r.done_pref < (int)r.prompt.size()) {
            r.done_pref += (int)items[i].toks.size();
            if (r.done_pref < (int)r.prompt.size()) continue;
            if (!r.snap) r.snap = std::make_unique<DsSnap>();
            m.snapshot(*r.seq, *r.snap);  // the prompt's end: where the next turn of this conversation resumes
          }
          emit(r, greedy ? picks[i] : sample(logits.data() + i * (size_t)m.V, m.V, r),
               greedy ? nullptr : logits.data() + i * (size_t)m.V);
        }
        for (auto it = running.begin(); it != running.end();) {
          if ((*it)->finished) { retire(**it); it = running.erase(it); } else ++it;
        }
        }  // @autoreleasepool
      }
      close(fd);
      printf("ds_server: client disconnected; steps so far: %llu decode, %llu prompt chunk, %llu mixed (DS_CLASS %d, DS_DEC_PER_PF %d; %llu chunks packed beside another)\n",
             steps_dec, steps_pf, steps_mix, (int)cls, dec_per_pf, packed_chunks);
      fflush(stdout);
    }
  }
  return 0;
}
