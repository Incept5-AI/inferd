// srvloop_test (host-only): srv::serve (src/core/server_loop.h, Phase D slice 2 S5) with a stub srv::Engine (a
// deterministic fake model, no GPU) over a socketpair, as a client sees it: greedy tokens equal an independent replay of
// the fake model; stop ids, max_tokens and the context end end streams; a cancel while running and one while waiting are
// answered; admission waits for a free slot (max_running); stats and unknown ops are answered; a disconnect releases
// every stream (every made stream destroyed, every admitted one released) and, with SIGPIPE at its default, does not
// kill the process (srv::Conn's SO_NOSIGPIPE; before S5 hy4 / ink / glm5f died on a write after a disconnect).
//   build/srvloop_test
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <map>
#include <string>
#include <thread>
#include <vector>
#include "core/json.h"
#include "core/server_loop.h"

namespace {

constexpr int kV = 50;

// The fake model: the logits after `last` at position `pos` (its argmax is the greedy token).
std::vector<float> row_of(int pos, int last) {
  std::vector<float> r(kV);
  for (int v = 0; v < kV; v++) r[v] = (float)((v * 31 + pos * 17 + last * 7) % 97) / 10.f;
  return r;
}
int argmax(const std::vector<float>& r) {
  int b = 0;
  for (int v = 1; v < kV; v++) if (r[v] > r[b]) b = v;
  return b;
}
std::vector<int> replay(std::vector<int> fed, int n) {  // n greedy tokens after the prompt
  std::vector<int> out;
  for (int i = 0; i < n; i++) {
    const int t = argmax(row_of((int)fed.size(), fed.back()));
    out.push_back(t);
    fed.push_back(t);
  }
  return out;
}

struct Req : srv::Stream {
  std::vector<int> fed;
  bool decoding = false;
  int next = -1;
};

struct Counts { int made = 0, destroyed = 0, admitted = 0, released = 0, rounds = 0, gone = 0; };

srv::Engine stub(const srv::Dialect& d, int cap, int max_running, Counts& n) {
  srv::Engine e;
  e.d = &d, e.name = "stub", e.V = kV, e.cap = cap, e.max_running = max_running;
  e.make = [&n] { n.made++; return new Req; };
  e.destroy = [&n](srv::Stream* s) { n.destroyed++; delete static_cast<Req*>(s); };
  e.admit = [&n](srv::Stream& s) { n.admitted++; static_cast<Req&>(s).fed.clear(); };
  e.round = [&n](std::vector<srv::Stream*>& running, const srv::Tok& tok) {
    n.rounds++;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));  // a model step takes time: cancels arrive mid-stream
    for (srv::Stream* s : running) {  // decode rows
      Req& r = static_cast<Req&>(*s);
      if (r.cancelled || !r.decoding) continue;
      r.fed.push_back(r.next);
      const auto row = row_of((int)r.fed.size(), r.fed.back());
      tok(r, -1, row.data(), kV);
    }
    for (srv::Stream* s : running) {  // one whole prompt a round
      Req& r = static_cast<Req&>(*s);
      if (r.cancelled || r.decoding) continue;
      r.fed = r.prompt;
      r.decoding = true;
      const auto row = row_of((int)r.fed.size(), r.fed.back());
      tok(r, -1, row.data(), kV);
      break;
    }
  };
  e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
  e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
  e.release = [&n](srv::Stream&) { n.released++; };
  e.gone = [&n] { n.gone++; };
  return e;
}

// The client side.
struct Client {
  int fd;
  std::string buf;
  std::map<long long, std::vector<int>> toks;
  std::map<long long, json::Value> done;
  std::vector<std::string> other;
  void send(const std::string& s) { std::string l = s + "\n"; (void)!write(fd, l.data(), l.size()); }
  // read events until pred() holds (5 s at most)
  template <class P> bool until(P pred) {
    for (int waited = 0; !pred();) {
      pollfd p{fd, POLLIN, 0};
      if (poll(&p, 1, 100) <= 0) { if ((waited += 100) > 5000) return false; continue; }
      char b[4096];
      ssize_t k = read(fd, b, sizeof b);
      if (k <= 0) return pred();
      buf.append(b, k);
      for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
        const std::string line = buf.substr(0, nl);
        buf.erase(0, nl + 1);
        json::Value v = json::parse(line);
        const long long id = (long long)v["id"].n;
        if (v.has("t")) toks[id].push_back(v["t"].a[0].i());
        else if (v.has("done") && v.has("p")) done[id] = v;
        else other.push_back(line);
      }
    }
    return true;
  }
};

int bad = 0;
void check(bool ok, const char* what) {
  if (!ok) { bad++; fprintf(stderr, "srvloop_test: FAIL: %s\n", what); }
}

}  // namespace

int main() {
  // no signal(SIGPIPE, SIG_IGN): srv::Conn sets SO_NOSIGPIPE, so the disconnect cases below must not kill the process
  int checks = 0;
  for (const srv::Dialect* d : {&srv::kGlm5f, &srv::kHy4, &srv::kInk}) {
    Counts n;
    srv::Engine e = stub(*d, 64, 2, n);
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    std::thread th([&] { srv::serve(e, sv[1], 64u << 20, 30); });
    Client c{sv[0]};
    // 1. greedy, a stop id, the context end
    const std::vector<int> p1 = {1, 2, 3}, g1 = replay(p1, 8);
    std::vector<int> p3(58, 4);
    p3.push_back(5);
    const int max3 = 64 - (int)p3.size() - (d->end_rows > 1 ? d->end_rows - 1 : 0);  // the most this dialect admits
    c.send(R"({"op":"gen","id":1,"tokens":[1,2,3],"max_tokens":8})");
    c.send(R"({"op":"gen","id":2,"tokens":[1,2,3],"max_tokens":8,"stop":[)" + std::to_string(g1[2]) + "]}");
    std::string l3 = R"({"op":"gen","id":3,"max_tokens":)" + std::to_string(max3) + R"(,"tokens":[)";
    for (size_t i = 0; i < p3.size(); i++) l3 += (i ? "," : "") + std::to_string(p3[i]);
    c.send(l3 + "]}");
    check(c.until([&] { return c.done.count(1) && c.done.count(2) && c.done.count(3); }), "batch 1 answered");
    check(c.toks[1] == g1, "id 1: greedy tokens equal the replay");
    check(c.done[1]["done"].s == "length" && c.done[1]["c"].i() == 8, "id 1: length after 8");
    check(c.toks[2] == std::vector<int>(g1.begin(), g1.begin() + 2) && c.done[2]["done"].s == "stop" &&
              c.done[2]["stop_tok"].i() == g1[2], "id 2: stops on its stop id, not sent");
    check(c.toks[3] == replay(p3, max3) && c.done[3]["done"].s == "length", "id 3: reaches max_tokens at the context end");
    // 2. admission beyond max_running, a cancel while waiting, a cancel while running
    c.send(R"({"op":"gen","id":4,"tokens":[7],"max_tokens":60})");
    c.send(R"({"op":"gen","id":5,"tokens":[8],"max_tokens":5})");
    c.send(R"({"op":"gen","id":6,"tokens":[9],"max_tokens":5})");
    c.send(R"({"op":"cancel","id":6})");
    check(c.until([&] { return c.done.count(6) && c.toks[4].size() >= 2; }), "id 6 answered while waiting");
    check(c.done[6]["done"].s == "cancelled" && c.toks[6].empty(), "id 6: cancelled before admission, no tokens");
    c.send(R"({"op":"cancel","id":4})");
    check(c.until([&] { return c.done.count(4) && c.done.count(5); }), "ids 4, 5 answered");
    check(c.done[4]["done"].s == "cancelled" && c.toks[4] == replay({7}, (int)c.toks[4].size()), "id 4: cancelled while running");
    check(c.toks[5] == replay({8}, 5) && c.done[5]["done"].s == "length", "id 5: admitted once a slot freed");
    // 3. control ops
    c.send(R"({"op":"stats","id":20})");
    c.send(R"({"op":"frob","id":21})");
    check(c.until([&] { return c.other.size() >= 1 && c.done.count(21); }), "stats and unknown op answered");
    check(!c.other.empty() && c.other[0].find("\"stats\":{}") != std::string::npos, "stats line");
    check(c.done[21]["done"].s == "error: bad request: unknown op", "unknown op line");
    // 4. disconnect with a request running and one waiting
    c.send(R"({"op":"gen","id":30,"tokens":[1],"max_tokens":60})");
    c.send(R"({"op":"gen","id":31,"tokens":[2],"max_tokens":60})");
    c.send(R"({"op":"gen","id":32,"tokens":[3],"max_tokens":60})");
    check(c.until([&] { return c.toks[30].size() >= 1; }), "id 30 runs");
    close(sv[0]);
    th.join();
    check(n.gone == 1, "gone once");
    check(n.made == n.destroyed, "every made stream destroyed");
    check(n.admitted == n.released, "every admitted stream released");
    checks += 20;
    printf("srvloop_test: %s: %d streams made, %d admitted, %d rounds\n", d->name, n.made, n.admitted, n.rounds);
  }
  if (bad) { fprintf(stderr, "srvloop_test: FAIL %d of %d\n", bad, checks); return 1; }
  printf("srvloop_test: ok (%d checks, three dialects)\n", checks);
  return 0;
}
