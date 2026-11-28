// hy4_server: Hy4-flash behind inferd's engine socket protocol (the subset frontend/serve.py uses: "gen" with tokens /
// max_tokens / temperature / top_p / top_k / stop / seed, the logits processing fields and logprobs of
// src/core/logits_proc.h, "cancel", "stats", "vocab"), so serve.py serves it unchanged
// and served numbers come from the same client as the other engines (hy4-decode lane, 21 Nov 2026). First serving
// path, modelled on glm5f_server: every layer resident, Engram tables resident (HY_ENGRAM_RESIDENT=1 is set here unless
// the caller set it), continuous batching of decode rows plus prefill chunks in one ragged step, one slot per running
// request. Prefix reuse (hy4-scale, 22 Nov; HY4_PREFIX_MIN=0 off): a slot remembers the tokens whose KV it holds when its
// request ends, and a new request takes the free slot with the longest common prefix (>= HY4_PREFIX_MIN tokens, 256).
// Default (exact): only rows computed in full prefill chunks of prefill_rows rows starting at a multiple of prefill_rows
// are reused, resuming at such a multiple: the reused rows are bit for bit what a cold prefill computes (same tokens,
// positions, step shape and earlier rows), and the rest is prefilled in the same chunks as cold, so a resumed request
// equals a cold one (served alone; co-batched steps as #76). HY4_PREFIX_FAST=1: also reuse decode-computed rows
// (generated replies), resuming at HY4_PREFIX_ALIGN (32): fewer rows to prefill, other bits than a cold prefill.
//   hy4_server <model_dir> <socket> [max_running=4] [max_ctx=135168] [prefill_rows=2048]
#include <chrono>
#include <deque>
#include <poll.h>
#include <random>
#include <set>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/hy4.h"
#include "../src/core/logits_proc.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Req {
  long long id;
  std::vector<int> prompt, gen, fed;  // fed: every token whose KV is in the slot (prompt, then generated)
  int max_tokens = 256, top_k = 0, slot = -1;
  float temperature = 0.f, top_p = 1.f;
  std::set<int> stop;
  std::mt19937_64 rng{0};
  bool decoding = false, cancelled = false, finished = false;
  int next = -1, cached = 0, xok = 0;  // cached: prompt tokens reused; xok: rows [0, xok) from full aligned prefill chunks
  lproc::Params proc;  // vLLM's logits processing and logprobs (src/core/logits_proc.h; every row is host-sampled here)
  lproc::State pst;
};

static void send_line(int fd, const std::string& s) {
  std::string out = s + "\n";
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, 0);
    if (n < 0) { if (errno == EINTR || errno == EAGAIN) { poll(nullptr, 0, 1); continue; } return; }
    off += (size_t)n;
  }
}

static int sample(const float* lg, int V, Req& r) {
  if (r.proc.active()) {
    const std::vector<int> stop(r.stop.begin(), r.stop.end());
    return lproc::sample_active(lg, V, r.proc, r.pst, (int)r.gen.size(), stop.data(), (int)stop.size(), r.temperature,
                                r.top_p, r.top_k, r.rng);
  }
  // top_k off (or above 1,024): the exact contract over the whole vocabulary (src/core/sampling.h); the code below
  // keeps only the 1,024 best candidates (a silent truncation of "no limit" before 25 Nov, sampling lane).
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return lproc::pick(lg, V, r.temperature, r.top_p, r.top_k, 0, r.rng);
  int best = 0;
  for (int i = 1; i < V; i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c(V);
  for (int i = 0; i < V; i++) c[i] = {lg[i] / r.temperature, i};
  int k = std::min(r.top_k > 0 ? r.top_k : V, 1024);
  std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  double mx = c[0].first, sum = 0;
  std::vector<double> p(k);
  for (int i = 0; i < k; i++) sum += p[i] = std::exp(c[i].first - mx);
  double cum = 0;
  int kk = k;
  for (int i = 0; i < k; i++) { cum += p[i] / sum; if (cum >= r.top_p) { kk = i + 1; break; } }
  double tot = 0;
  for (int i = 0; i < kk; i++) tot += p[i];
  double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
  for (int i = 0; i < kk; i++) { u -= p[i]; if (u <= 0) return c[i].second; }
  return c[kk - 1].second;
}

int main(int argc, char** argv) {
  setenv("HY_ENGRAM_RESIDENT", getenv("HY_ENGRAM_RESIDENT") ? getenv("HY_ENGRAM_RESIDENT") : "1", 1);
  knob::init(argc, argv, "hy4_server");
  if (argc < 3) { fprintf(stderr, "usage: hy4_server <model_dir> <socket> [max_running] [max_ctx] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 4, max_ctx = argc > 4 ? atoi(argv[4]) : 135168;
  const int pf_rows = argc > 5 ? atoi(argv[5]) : 2048;  // 2048: expert tiles fill (16k prefill +3% over 1024)
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    std::string dir = [[exe stringByDeletingLastPathComponent] UTF8String];
    Gpu g(dir + "/hy4.metallib");
    const double t0 = now();
    Checkpoint ck(argv[1]);
    Hy4 m(g, ck);
    m.load_all(m.L);
    const int nbs = (max_ctx + 31) / 32, cap = nbs * 32, maxR = pf_rows + max_running;
    m.reserve(maxR, max_running, cap);
    m.alloc_caches(nbs * max_running);
    std::vector<std::vector<int>> blocks(max_running, std::vector<int>(nbs));
    for (int s = 0; s < max_running; s++)
      for (int b = 0; b < nbs; b++) blocks[s][b] = s * nbs + b;
    BufRef X = m.c.scratch((size_t)maxR * 4 * m.D * 4);
    std::vector<bool> slot_busy(max_running, false);
    std::vector<std::vector<int>> slot_kv(max_running);  // tokens whose KV the slot holds (positions 0 ..), for reuse
    const int pfx_min = getenv("HY4_PREFIX_MIN") ? atoi(getenv("HY4_PREFIX_MIN")) : 256;
    const bool pfx_fast = getenv("HY4_PREFIX_FAST") && atoi(getenv("HY4_PREFIX_FAST"));
    const int pfx_align = pfx_fast ? std::max(1, getenv("HY4_PREFIX_ALIGN") ? atoi(getenv("HY4_PREFIX_ALIGN")) : 32) : pf_rows;
    std::vector<int> slot_xok(max_running, 0);  // exact mode: rows [0, xok) were computed in full aligned prefill chunks
    long long pfx_reqs = 0, pfx_toks = 0, nan_rows = 0;
    std::vector<long long> slot_used(max_running, 0);  // release stamp (0: never used), for least-recently-released choice
    long long use_clock = 0, evicted = 0;              // evicted: requests with nothing to reuse that overwrote a held slot
    const bool log_admit = getenv("HY4_LOG_ADMIT") && atoi(getenv("HY4_LOG_ADMIT"));
    const bool cls = !getenv("HY4_CLASS") || atoi(getenv("HY4_CLASS")) != 0;  // no mixed steps (#76)
    long long steps_dec = 0, steps_pf = 0, steps_mix = 0;
    // HY4_POISON_FREE=1 (debug gate): at admission, a slot's cache rows from the resume point on are filled with 0xff
    // (NaN), so any read of a row the request has not written yet (a stale row of an earlier occupant, or a row beyond a
    // position) makes its logits NaN; rows with NaN logits are counted and logged.
    const bool poison_free = getenv("HY4_POISON_FREE") && atoi(getenv("HY4_POISON_FREE"));
    fprintf(stderr, "hy4_server: loaded in %.0f s; %d slots x %d tokens, prefill chunks of %d rows; %.1f GiB allocated (budget %.1f)\n",
            now() - t0, max_running, cap, pf_rows, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0);
    knob::print_if_requested();
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, argv[2], sizeof addr.sun_path - 1);
    unlink(argv[2]);
    if (bind(ls, (sockaddr*)&addr, sizeof addr) || listen(ls, 4)) { perror("socket"); return 1; }
    fprintf(stderr, "hy4_server: listening on %s\n", argv[2]);
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      std::string inbuf;
      std::deque<Req*> waiting;
      std::vector<Req*> running;
      bool alive = true;
      uint64_t steps = 0;
      long long last_pf = -1;
      while (alive) {
        // One pool per iteration (IDEAS #98): MTLBuffer.contents retain-autoreleases and a step's command buffers retain
        // what they bind, so under main()'s single pool a replaced GPU buffer was never freed.
        @autoreleasepool {
        // Drain everything readable before the next step (macOS AF_UNIX hands over ~8 KB a recv: one recv per step let a
        // long prompt trickle in over many steps while another request was decoding). Block only when idle.
        // While a line is half received, wait up to 20 ms for the rest: the sender refills the 8 KB socket buffer only
        // after it is scheduled again, so a poll of 0 ms right after a recv saw nothing and each ~1.3 s prefill step
        // took in ~8 KB (16 x 16k-token prompts arrived over ~200 steps; late ones were admitted after early ones had
        // finished and took their slots: quick64 16 agents, round 1 cached 0 for 14 of 16).
        pollfd p{fd, POLLIN, 0};
        const bool idle = waiting.empty() && running.empty();
        auto mid = [&] { return !inbuf.empty() && inbuf.back() != '\n' ? 20 : 0; };
        for (int wait = idle ? -1 : mid(); poll(&p, 1, wait) > 0; wait = mid()) {
          char b[1 << 16];
          ssize_t n = recv(fd, b, sizeof b, 0);
          if (n <= 0) { alive = false; break; }
          inbuf.append(b, n);
        }
        if (!alive) break;
        for (size_t nl; (nl = inbuf.find('\n')) != std::string::npos;) {
          std::string line = inbuf.substr(0, nl);
          inbuf.erase(0, nl + 1);
          if (line.empty()) continue;
          json::Value v;
          try { v = json::parse(line); } catch (...) { alive = false; break; }
          const long long id = v["id"].exact ? v["id"].ll : (long long)v["id"].n;
          const std::string op = v.has("op") ? v["op"].s : "gen";
          char head[64];
          snprintf(head, sizeof head, "{\"id\":%lld,", id);
          if (op == "cancel") {
            for (auto* r : running) if (r->id == id) r->cancelled = true;
            for (auto* r : waiting) if (r->id == id) r->cancelled = true;
            continue;
          }
          if (op == "stats") { send_line(fd, std::string(head) + "\"done\":\"ok\",\"stats\":{}}"); continue; }
          if (op == "vocab") continue;
          if (op != "gen" || v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
            send_line(fd, std::string(head) + "\"done\":\"error: not supported by hy4_server\",\"p\":0,\"c\":0,\"cached\":0}");
            continue;
          }
          Req* r = new Req;
          r->id = id;
          for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.n);
          if (v.has("max_tokens")) r->max_tokens = (int)v["max_tokens"].n;
          if (v.has("temperature")) r->temperature = (float)v["temperature"].n;
          if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
          if (v.has("top_k")) r->top_k = (int)v["top_k"].n;
          // seed: exactly (i64: negative and > 2^53 seeds used to collapse through a double); unseeded requests get a
          // per-id seed (lproc::default_seed, the core scheduler's rule) instead of 0, so n > 1 choices and repeated
          // unseeded requests are distinct draws (sampling lane, 25 Nov).
          // IDEAS #114: a seed outside int64 (serve.py's seed + k for n > 1) or a non-integral one used to throw out of the
          // read loop and stop the server; lproc::seed_of reduces any integer modulo 2^64 and refuses the rest.
          uint64_t seed = lproc::default_seed((uint64_t)id);
          if (v.has("seed")) {
            if (const std::string bad = lproc::seed_of(v["seed"], seed); !bad.empty()) {
              send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
              delete r;
              continue;
            }
          }
          r->rng.seed(seed);
          for (auto& t : v["stop"].a) r->stop.insert((int)t.n);
          if (const std::string bad = lproc::parse(v, r->proc, m.V); !bad.empty()) {  // honoured or refused, never dropped
            send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
            delete r;
            continue;
          }
          r->pst.init(r->proc, r->prompt, m.V);
          if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens + 1 > cap) {
            send_line(fd, std::string(head) + "\"done\":\"error: prompt too long for max_context\",\"p\":0,\"c\":0,\"cached\":0}");
            delete r;
            continue;
          }
          waiting.push_back(r);
        }
        if (!alive) break;
        while (!waiting.empty() && (int)running.size() < max_running) {
          Req* r = waiting.front();
          waiting.pop_front();
          if (r->cancelled) { delete r; continue; }
          // The free slot that gives the most reusable rows; between equals (usually: none) the least recently
          // released one, never-used slots first, so a request with nothing to reuse does not evict the newest
          // conversation (the lowest free index used to win, on a few shared template tokens).
          int best = -1, keep = -1;
          for (int s = 0; s < max_running; s++) {
            if (slot_busy[s]) continue;
            const auto& kv = slot_kv[s];
            const size_t n = std::min(kv.size(), r->prompt.size());
            size_t l = 0;
            while (l < n && kv[l] == r->prompt[l]) l++;
            const int eff = pfx_fast ? (int)l : std::min((int)l, slot_xok[s]);  // what this slot can give
            int k = std::min(eff, (int)r->prompt.size() - 1) / pfx_align * pfx_align;
            if (pfx_min <= 0 || k < pfx_min) k = 0;
            if (k > keep || (k == keep && slot_used[s] < slot_used[best])) best = s, keep = k;
          }
          slot_busy[best] = true, r->slot = best;
          if (!keep && !slot_kv[best].empty()) evicted++;
          if (log_admit)
            fprintf(stderr, "hy4_server: admit request %lld (%zu tokens) at step %llu: slot %d (held %zu, exact %d, released %lld), cached %d; %.2f GiB allocated\n",
                    r->id, r->prompt.size(), (unsigned long long)steps, best, slot_kv[best].size(), slot_xok[best], slot_used[best], keep,
                    g.dev.currentAllocatedSize / 1073741824.0);
          r->fed.assign(r->prompt.begin(), r->prompt.begin() + keep);
          r->cached = keep, r->xok = keep;
          slot_kv[best].resize(keep);  // rows from `keep` on are rewritten by this request
          if (poison_free) {
            m.c.sync();
            for (int li = 0; li < m.nl_res; li++) {
              auto& lc = m.caches[li];
              for (int p = keep; p < cap; p++) {
                const size_t row = (size_t)blocks[best][p / 32] * 32 + p % 32;
                memset(lc.lat.ptr<char>() + row * 576 * 2, 0xff, 576 * 2);
                if (lc.tk.buf) memset(lc.tk.ptr<char>() + row * 128 * 4, 0xff, 128 * 4);
                if (lc.gk.buf && p % 4 == 0) memset(lc.gk.ptr<char>() + (row / 4) * 128 * 4, 0xff, 128 * 4);
              }
            }
          }
          if (keep) pfx_reqs++, pfx_toks += keep;
          running.push_back(r);
        }
        if (running.empty()) continue;
        // One ragged step: decode rows first (rows 0 .. nd-1, so their logits come from the batched heads), then
        // prefill chunks up to pf_rows.
        // HY4_CLASS (default 1; IDEAS #76): no mixed steps. A round is one step of every decode row (pass 0), then one
        // step with ONE request's prefill chunk (pass 1; requests take turns), cut where it is cut when the request is
        // alone. Kernels route by a step's rows, so a row's bits no longer depend on who shares the step: a served reply
        // equals the same request sent alone. 0: one mixed step per round (the old rule).
        for (int pass = cls ? 0 : 2; pass < (cls ? 2 : 3); pass++) {
        std::vector<ops::SeqWork> W;
        std::vector<Req*> who;
        if (pass != 1)
        for (auto* r : running)
          if (!r->cancelled && r->decoding) {
            r->fed.push_back(r->next);
            W.push_back({r->slot, (int)r->fed.size() - 1, 1, &r->fed, &blocks[r->slot]});
            who.push_back(r);
          }
        const int nd = (int)W.size();
        int budget = pf_rows;
        std::vector<int> last_row;
        int row = nd;
        Req* turn = nullptr;  // pass 1: the prefilling request after the one served last
        if (pass == 1) {
          Req* first = nullptr;
          for (auto* r : running) {
            if (r->cancelled || r->decoding) continue;
            if (!first || r->id < first->id) first = r;
            if (r->id > last_pf && (!turn || r->id < turn->id)) turn = r;
          }
          if (!turn) turn = first;
          if (turn) last_pf = turn->id;
        }
        if (pass != 0)
        for (auto* r : running) {
          if (r->cancelled || r->decoding) continue;
          if (pass == 1 && r != turn) continue;
          const int pos = (int)r->fed.size();
          int n = std::min((int)r->prompt.size() - pos, budget);
          // exact prefix reuse: a request's piece never crosses a prefill_rows boundary, and a piece that does not fit the
          // step's remaining budget waits for the next step (the first prefill of a step always fits), so every full
          // aligned block is computed as one full chunk and stays reusable when several requests prefill together.
          if (!pfx_fast && pfx_min > 0) {
            const int want = std::min((int)r->prompt.size() - pos, pf_rows - pos % pf_rows);
            if (want > budget) continue;
            n = want;
          }
          if (n <= 0) continue;
          budget -= n;
          if (pos == r->xok && pos % pf_rows == 0 && n == pf_rows) r->xok = pos + n;  // a full aligned chunk
          r->fed.insert(r->fed.end(), r->prompt.begin() + pos, r->prompt.begin() + pos + n);
          W.push_back({r->slot, pos, n, &r->fed, &blocks[r->slot]});
          who.push_back(r);
          last_row.push_back(row + n - 1);
          row += n;
        }
        if (W.empty()) continue;
        m.step(W, X, nd);
        steps++;
        (nd ? (W.size() > (size_t)nd ? steps_mix : steps_dec) : steps_pf)++;
        for (size_t i = 0; i < W.size(); i++) {
          Req* r = who[i];
          if (!r->decoding && r->fed.size() < r->prompt.size()) continue;  // more prompt to go
          std::vector<float> lgv;
          const float* lg;
          if ((int)i < nd) lg = m.logits((int)i);
          else { lgv = m.head(X, last_row[i - nd]); lg = lgv.data(); }
          r->decoding = true;
          if (poison_free) {
            bool nan = false;
            for (int v = 0; v < m.V && !nan; v++) nan = lg[v] != lg[v];
            if (nan) { nan_rows++; fprintf(stderr, "hy4_server: NaN logits (request %lld, position %zu, %lld so far)\n", r->id, r->fed.size() - 1, nan_rows); }
          }
          const int t = sample(lg, m.V, *r);
          char head[64];
          snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
          std::string why;
          if (r->stop.count(t)) why = "stop";
          else {
            r->gen.push_back(t);
            r->pst.note(r->proc, t);
            const std::string lp = r->proc.logprobs < 0 ? std::string()
                : lproc::logprob_json([lg](int x) { return lg[x]; }, m.V, t, r->proc.logprobs);
            send_line(fd, std::string(head) + "\"t\":[" + std::to_string(t) + "]" + lp + "}");
            if ((int)r->gen.size() >= r->max_tokens || (int)r->fed.size() + 2 >= cap) why = "length";
          }
          if (why.empty()) { r->next = t; continue; }
          std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                             ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":0";
          if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
          send_line(fd, done + "}");
          r->finished = true;
          // HY4_SERVER_IDS=dir: the request's prompt ids and generated ids (served text == engine greedy checks)
          if (const char* dd = getenv("HY4_SERVER_IDS")) {
            char fn[512];
            snprintf(fn, sizeof fn, "%s/req%lld.txt", dd, r->id);
            if (FILE* f = fopen(fn, "w")) {
              for (int t : r->prompt) fprintf(f, "%d ", t);
              fprintf(f, "\n");
              for (int t : r->gen) fprintf(f, "%d ", t);
              fprintf(f, "\n");
              fclose(f);
            }
          }
        }
        }  // pass
        for (size_t i = 0; i < running.size();) {
          Req* r = running[i];
          if (!r->cancelled && !r->finished) { i++; continue; }
          if (!r->finished) {
            char head[64];
            snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
            send_line(fd, std::string(head) + "\"done\":\"cancelled\",\"p\":" + std::to_string(r->prompt.size()) + ",\"c\":" +
                              std::to_string(r->gen.size()) + ",\"cached\":0}");
          }
          slot_kv[r->slot] = r->fed;  // every fed token's row was computed (fed only grows right before a step)
          slot_xok[r->slot] = r->xok;
          slot_busy[r->slot] = false;
          slot_used[r->slot] = ++use_clock;
          running.erase(running.begin() + i);
          delete r;
        }
        }  // @autoreleasepool
      }
      for (auto* r : running) { slot_kv[r->slot] = r->fed, slot_xok[r->slot] = r->xok; slot_busy[r->slot] = false; slot_used[r->slot] = ++use_clock; delete r; }
      for (auto* r : waiting) delete r;
      close(fd);
      fprintf(stderr, "hy4_server: client gone after %llu steps (%lld decode, %lld prefill, %lld mixed so far); prefix reuse %lld requests, %lld tokens, %lld held slots overwritten; NaN logit rows %lld; %.2f GiB allocated\n",
              (unsigned long long)steps, steps_dec, steps_pf, steps_mix, pfx_reqs, pfx_toks, evicted, nan_rows,
              g.dev.currentAllocatedSize / 1073741824.0);
    }
  }
  return 0;
}
