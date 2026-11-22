// ink_server: Inkling 2 Mini behind inferd's engine socket protocol (the subset frontend/serve.py uses: "gen" with
// tokens / max_tokens / temperature / top_p / top_k / stop / seed, "cancel", "stats", "vocab"), adapted from
// glm5f_server.mm (branch inkling, 22 Nov 2026): continuous batching of decode rows plus prefill chunks in one ragged
// step, and prefix resume when a prompt extends a free slot's processed tokens (no snapshots yet: the conv states and
// sliding rings are updated in place).
//   ink_server <model_dir> <socket> [max_running=8] [max_ctx=16896] [slots=max_running*3/2] [prefill_rows=1024]
#include <chrono>
#include <deque>
#include <fstream>
#include <functional>
#include <poll.h>
#include <random>
#include <set>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/ops/linear.h"
#include "../src/models/inkling/model.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Req {
  long long id;
  std::vector<int> prompt, gen, fed;  // fed: every token whose KV / state is in the slot
  int max_tokens = 256, top_k = 0, slot = -1, cached = 0;
  float temperature = 0.f, top_p = 1.f;
  std::set<int> stop;
  std::mt19937_64 rng{0};
  bool decoding = false, cancelled = false;
  int next = -1;  // the sampled token to feed next (decode)
};
struct Slot { long long owner = -1; std::vector<int> toks, snap; double used = 0; };  // snap: tokens at the state snapshot (a prompt's end)

static void send_line(int fd, const std::string& s) {
  std::string out = s + "\n";
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, 0);
    if (n < 0) { if (errno == EINTR || errno == EAGAIN) { poll(nullptr, 0, 1); continue; } return; }
    off += (size_t)n;
  }
}

static int sample(const std::vector<float>& lg, Req& r) {
  int best = 0;
  for (int i = 1; i < (int)lg.size(); i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c;
  c.reserve(lg.size());
  for (int i = 0; i < (int)lg.size(); i++) c.push_back({lg[i] / r.temperature, i});
  int k = r.top_k > 0 ? std::min(r.top_k, (int)c.size()) : (int)c.size();
  std::partial_sort(c.begin(), c.begin() + std::min(k, 1024), c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  k = std::min(k, 1024);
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
  knob::init(argc, argv, "ink_server");  // --preset, --print-config (printed once loaded)
  if (argc < 3) { fprintf(stderr, "usage: ink_server <model_dir> <socket> [max_running] [max_ctx] [slots] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 8, max_ctx = argc > 4 ? atoi(argv[4]) : 16896;
  const int nslot = argc > 5 ? atoi(argv[5]) : max_running * 3 / 2, pf_rows = argc > 6 ? atoi(argv[6]) : 1024;  // IDEAS #17: 1024 > 512 on the M6 (each step re-reads the experts)
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    Gpu g(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/inkling.metallib");
    double t0 = now();
    Checkpoint ck(argv[1]);
    const int cap = (max_ctx + 255) / 256 * 256;
    Inkling m(g, ck, pf_rows + max_running, max_running, nslot, cap);
    fprintf(stderr, "ink_server: loaded in %.0f s; %d slots x %d tokens, max_running %d; %.1f GiB allocated (budget %.1f)\n",
            now() - t0, nslot, cap, max_running, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0);
    std::vector<Slot> slots(nslot);
    knob::print_if_requested();
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, argv[2], sizeof addr.sun_path - 1);
    unlink(argv[2]);
    if (bind(ls, (sockaddr*)&addr, sizeof addr) || listen(ls, 4)) { perror("socket"); return 1; }
    fprintf(stderr, "ink_server: listening on %s\n", argv[2]);
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      std::string inbuf;
      std::deque<Req*> waiting;
      std::vector<Req*> running;
      bool alive = true;
      uint64_t steps = 0;
      while (alive) {
        // Read whatever arrived (block only when idle).
        pollfd p{fd, POLLIN, 0};
        const bool idle = waiting.empty() && running.empty();
        if (poll(&p, 1, idle ? -1 : 0) > 0) {
          char b[1 << 16];
          ssize_t n = recv(fd, b, sizeof b, 0);
          if (n <= 0) { alive = false; break; }
          inbuf.append(b, n);
        }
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
          if (op != "gen") { send_line(fd, std::string(head) + "\"done\":\"error: unknown op\",\"p\":0,\"c\":0,\"cached\":0}"); continue; }
          if (v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
            send_line(fd, std::string(head) + "\"done\":\"error: not supported by ink_server yet\",\"p\":0,\"c\":0,\"cached\":0}");
            continue;
          }
          Req* r = new Req;
          r->id = id;
          for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.n);
          if (v.has("max_tokens")) r->max_tokens = (int)v["max_tokens"].n;
          if (v.has("temperature")) r->temperature = (float)v["temperature"].n;
          if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
          if (v.has("top_k")) r->top_k = (int)v["top_k"].n;
          if (v.has("seed")) r->rng.seed((uint64_t)v["seed"].n);
          for (auto& t : v["stop"].a) r->stop.insert((int)t.n);
          if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens > cap) {
            send_line(fd, std::string(head) + "\"done\":\"error: prompt too long for max_context\",\"p\":0,\"c\":0,\"cached\":0}");
            delete r;
            continue;
          }
          waiting.push_back(r);
        }
        if (!alive) break;
        // Admission: the longest cached slot whose tokens the prompt extends; else a free slot (LRU).
        while (!waiting.empty() && (int)running.size() < max_running) {
          Req* r = waiting.front();
          if (r->cancelled) { waiting.pop_front(); delete r; continue; }
          int best = -1, best_len = 0, lru = -1;
          for (int s = 0; s < nslot; s++) {
            if (slots[s].owner != -1) continue;
            const auto& t = slots[s].toks;
            if (!t.empty() && t.size() < r->prompt.size() && (int)t.size() > best_len &&
                std::equal(t.begin(), t.end(), r->prompt.begin())) { best = s; best_len = (int)t.size(); }
            if (lru < 0 || slots[s].used < slots[lru].used) lru = s;
          }
          if (best < 0 && lru < 0) break;
          const int s = best >= 0 ? best : lru;
          slots[s].owner = r->id;
          r->slot = s;
          if (best >= 0) { r->fed = slots[s].toks; r->cached = best_len; }
          else { r->fed.clear(); m.zero_slot(s); slots[s].toks.clear(); }
          waiting.pop_front();
          running.push_back(r);
        }
        if (running.empty()) continue;
        // One step: every decoding request's token, then prefill chunks up to pf_rows.
        struct Work { int slot, pos; const int* toks; int n; };
        std::vector<Work> W;
        std::vector<Req*> who;
        std::vector<int> owned;  // decode tokens need storage that outlives this block
        owned.reserve(running.size());
        for (auto* r : running) {
          if (r->cancelled || !r->decoding) continue;
          owned.push_back(r->next);
        }
        int oi = 0, budget = pf_rows;
        for (auto* r : running) {
          if (r->cancelled) continue;
          if (r->decoding) { W.push_back({r->slot, (int)r->fed.size(), &owned[oi++], 1}); who.push_back(r); continue; }
          const int pos = (int)r->fed.size(), left = (int)r->prompt.size() - pos;
          const int n = std::min(left, budget);
          if (n <= 0) continue;
          budget -= n;
          W.push_back({r->slot, pos, r->prompt.data() + pos, n});
          who.push_back(r);
        }
        std::vector<std::vector<float>> lg(W.size());
        if (!W.empty()) {
          std::vector<int> tok, p0, n, sl, rows;
          for (auto& w : W) {
            for (int j = 0; j < w.n; j++) tok.push_back(w.toks[j]);
            p0.push_back(w.pos); n.push_back(w.n); sl.push_back(w.slot); rows.push_back((int)tok.size() - 1);
          }
          m.set_step(tok, p0, n, sl);
          m.run(rows);
          for (size_t i = 0; i < W.size(); i++)
            lg[i].assign(m.logits.ptr<float>() + i * m.cfg.Vu, m.logits.ptr<float>() + (i + 1) * m.cfg.Vu);
          steps++;
        }
        for (size_t i = 0; i < W.size(); i++) {
          Req* r = who[i];
          for (int j = 0; j < W[i].n; j++) r->fed.push_back(W[i].toks[j]);
          if (!r->decoding && r->fed.size() < r->prompt.size()) continue;  // more prompt to go
          r->decoding = true;
          const int t = sample(lg[i], *r);
          char head[64];
          snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
          std::string why;
          if (r->stop.count(t)) why = "stop";
          else {
            r->gen.push_back(t);
            send_line(fd, std::string(head) + "\"t\":[" + std::to_string(t) + "]}");
            if ((int)r->gen.size() >= r->max_tokens) why = "length";
            else if ((int)r->fed.size() + 1 >= cap) why = "length";
          }
          if (why.empty()) { r->next = t; continue; }
          std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                             ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":0";
          if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
          send_line(fd, done + "}");
          r->cancelled = true;  // finished: released below
          r->next = -2;
        }
        for (size_t i = 0; i < running.size();) {
          Req* r = running[i];
          if (!r->cancelled) { i++; continue; }
          if (r->next != -2) {  // a real cancel: tell the client
            char head[64];
            snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
            send_line(fd, std::string(head) + "\"done\":\"cancelled\",\"p\":" + std::to_string(r->prompt.size()) + ",\"c\":" +
                              std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + "}");
          }
          slots[r->slot].owner = -1;
          slots[r->slot].toks = r->fed;
          slots[r->slot].used = now();
          running.erase(running.begin() + i);
          delete r;
        }
      }
      for (auto* r : running) { slots[r->slot].owner = -1; slots[r->slot].toks.clear(); delete r; }
      for (auto* r : waiting) delete r;
      close(fd);
      fprintf(stderr, "ink_server: client gone after %llu steps\n", (unsigned long long)steps);
    }
  }
  return 0;
}
