// srvloop_test (host-only): srv::serve (src/core/server_loop.h, Phase D slice 2 S5-S6) with a stub srv::Engine (a
// deterministic fake model, no GPU) over a socketpair, as a client sees it: greedy tokens equal an independent replay of
// the fake model; stop ids, max_tokens and the context end end streams; a cancel while running and one while waiting are
// answered; admission waits for a free slot (max_running); stats and unknown ops are answered; a disconnect releases
// every stream (every made stream destroyed, every admitted one released) and, with SIGPIPE at its default, does not
// kill the process (srv::Conn's SO_NOSIGPIPE; before S5 hy4 / ink / glm5f died on a write after a disconnect).
// S6: each dialect's stub also runs the shapes its server gives srv::serve:
//   ink   drafted rounds: several tokens a row as GPU picks (Tok::put), a stop inside a row trims the row's state (the
//         server's jstop rule), the rows stay inside the context (reserve); fewer slots than max_running (admit says no).
//   glm5f a pipelined step in flight across rounds (Engine::busy), its picks taken one round later, drained by a round
//         when the batch changes and by an admission (admit's Tok); a fed-ahead token on a finish.
//   ds    cancel_first (a round never sees a cancelled stream).
//   every dialect: Tok::end (a non-finite row ends a stream with the server's reason), Tok::waiting, arrived; ink / glm5f / ds:
//   Engine::iter (admit / round / release inside it) and Engine::drop (the disconnect's own release).
//   build/srvloop_test
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include "core/json.h"
#include "core/server_loop.h"

namespace {

constexpr int kV = 50;
constexpr int kNan = 42;  // a prompt starting with this token gets a non-finite row at its third token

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
int greedy_after(const std::vector<int>& seq) { return argmax(row_of((int)seq.size(), seq.back())); }
std::vector<int> replay(std::vector<int> fed, int n) {  // n greedy tokens after the prompt
  std::vector<int> out;
  for (int i = 0; i < n; i++) {
    const int t = greedy_after(fed);
    out.push_back(t);
    fed.push_back(t);
  }
  return out;
}

struct Req : srv::Stream {
  std::vector<int> fed;
  bool decoding = false;
  int next = -1, slot = -1;
  std::vector<int> drafts;
  std::vector<int> emitted;  // every token handed to the loop (the stop token included)
  bool nan_row() const { return !prompt.empty() && prompt[0] == kNan; }
};

struct Feat {
  int draft = 0;          // ink: up to this many drafts a row
  bool pipe = false;      // glm5f: pipelined steps
  int slots = 0;          // free slots (0: max_running)
  bool ds = false;        // cancel_first
  bool drop = false;      // Engine::drop (ink / glm5f / ds: the disconnect has its own release)
  bool pool = false;      // Engine::iter
  const char* nan_why = "error: non-finite logits";
};

struct Counts {
  int made = 0, arrived = 0, destroyed = 0, admitted = 0, released = 0, dropped = 0, rounds = 0, gone = 0;
  int fed_bad = 0, cap_bad = 0, cancel_seen = 0, waiting_bad = 0, wait_seen = 0, outside = 0, iters = 0;
  int multi_rows = 0, trims = 0, pipe_steps = 0, admit_drains = 0, round_drains = 0, refusals = 0;
};

struct State {  // the stub server's state across rounds (a real server's locals)
  std::vector<int> slot_busy;
  bool in_iter = false;
  bool pin = false;             // pipe: a step in flight
  int pk = 0;
  std::vector<int> ring[2];
  std::vector<Req*> pw;
};

srv::Engine stub(const srv::Dialect& d, int cap, int max_running, const Feat& f, Counts& n) {
  auto st = std::make_shared<State>();
  st->slot_busy.assign(f.slots ? f.slots : max_running, 0);
  srv::Engine e;
  e.d = &d, e.name = "stub", e.V = kV, e.cap = cap, e.max_running = max_running, e.reserve = f.draft;
  e.cancel_first = f.ds;
  auto inside = [st, f, &n] { if (f.pool && !st->in_iter) n.outside++; };
  if (f.pool) e.iter = [st, &n](const std::function<void()>& body) { st->in_iter = true; n.iters++; body(); st->in_iter = false; };
  e.make = [&n] { n.made++; return new Req; };
  e.destroy = [&n](srv::Stream* s) { n.destroyed++; delete static_cast<Req*>(s); };
  e.arrived = [&n](srv::Stream&) { n.arrived++; };
  e.fed = [](const srv::Stream& s) { return (int)static_cast<const Req&>(s).fed.size(); };
  e.next = [](srv::Stream& s, int t) { static_cast<Req&>(s).next = t; };
  // the pipelined step's picks (ring[k], rows pw); ahead: the next step already feeds each pick (glm5f_server's take)
  auto take = [st](int k, bool ahead, const srv::Tok& tok) {
    for (size_t i = 0; i < st->pw.size(); i++) {
      Req* r = st->pw[i];
      if (!r) continue;
      r->fed.push_back(r->next);
      if (r->cancelled) { if (ahead) st->pw[i] = nullptr; continue; }
      const int t = st->ring[k][i];
      r->emitted.push_back(t);
      if (!tok.put(*r, t, nullptr, 0) && ahead) { r->fed.push_back(t); st->pw[i] = nullptr; }
    }
  };
  auto drain = [st, take](const srv::Tok& tok) {
    if (!st->pin) return false;
    take(st->pk, false, tok);
    st->pw.clear();
    st->pin = false;
    return true;
  };
  e.admit = [st, f, &n, inside, drain](srv::Stream& s, const srv::Tok& tok) {
    inside();
    int slot = -1;
    for (size_t i = 0; i < st->slot_busy.size() && slot < 0; i++) if (!st->slot_busy[i]) slot = (int)i;
    if (slot < 0) { n.refusals++; return false; }
    if (f.pipe && drain(tok)) n.admit_drains++;  // the in-flight step may still write slot state
    st->slot_busy[slot] = 1;
    Req& r = static_cast<Req&>(s);
    r.slot = slot;
    r.fed.clear();
    n.admitted++;
    return true;
  };
  e.round = [st, f, cap, &n, inside, take, drain](std::vector<srv::Stream*>& running, const srv::Tok& tok) {
    inside();
    n.rounds++;
    if ((size_t)(n.made - n.destroyed) != running.size() + tok.waiting) n.waiting_bad++;
    if (tok.waiting) n.wait_seen++;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));  // a model step takes time: cancels arrive mid-stream
    std::vector<Req*> R;
    for (srv::Stream* s : running) {
      R.push_back(static_cast<Req*>(s));
      if (s->cancelled) n.cancel_seen++;
    }
    if (f.pipe) {  // glm5f_server's G5_PIPE shape
      bool ok = !R.empty();
      for (Req* r : R) ok = ok && r->decoding && !r->cancelled && !r->ended && !r->nan_row() && (int)r->fed.size() + 3 < cap;
      bool last = false;
      if (st->pin) for (Req* r : R) last = last || (int)r->gen.size() + 1 >= r->max_tokens;
      if (st->pin && !(ok && !last && st->pw == R)) { if (drain(tok)) n.round_drains++; }
      else if (ok) {
        std::vector<int> out(R.size());
        for (size_t i = 0; i < R.size(); i++) {
          std::vector<int> seq = R[i]->fed;
          seq.push_back(R[i]->next);
          if (st->pin) seq.push_back(st->ring[st->pk][i]);
          out[i] = greedy_after(seq);
        }
        n.pipe_steps++;
        if (!st->pin) { st->ring[0] = out; st->pw = R; st->pk = 0; st->pin = true; }
        else { st->ring[st->pk ^ 1] = out; take(st->pk, true, tok); st->pk ^= 1; }
      }
      if (st->pin) return;
    }
    auto bad_row = [](Req& r) { return r.nan_row() && r.gen.size() == 2; };
    for (Req* rp : R) {  // decode rows (drafted: next + drafts, verified)
      Req& r = *rp;
      if (r.cancelled || r.ended || !r.decoding) continue;  // ended: by a drain before this step
      if (bad_row(r)) { r.fed.push_back(r.next); tok.end(r, f.nan_why); continue; }
      std::vector<int> o{r.next};
      o.insert(o.end(), r.drafts.begin(), r.drafts.end());
      const int k = (int)r.drafts.size();
      if ((int)r.fed.size() + k + 1 > cap) n.cap_bad++;
      if (!k) {
        r.fed.push_back(r.next);
        const auto row = row_of((int)r.fed.size(), r.fed.back());
        const int t = f.draft ? argmax(row) : -1;  // a GPU pick, or sampled by the loop
        r.emitted.push_back(t >= 0 ? t : argmax(row));
        tok(r, t, row.data(), kV);
      } else {
        std::vector<int> emit;
        std::vector<std::vector<float>> rows;
        int a = 0;
        for (int j = 0; j <= k; j++) {
          std::vector<int> seq = r.fed;
          seq.insert(seq.end(), o.begin(), o.begin() + j + 1);
          rows.push_back(row_of((int)seq.size(), seq.back()));
          emit.push_back(argmax(rows.back()));
          if (j < k && o[j + 1] == emit.back()) { a++; continue; }
          break;
        }
        for (int j = 0; j <= a; j++) r.fed.push_back(o[j]);
        if (a) n.multi_rows++;
        int jstop = -1;
        for (int j = 0; j < (int)emit.size(); j++) {
          r.emitted.push_back(emit[j]);
          if (!tok.put(r, emit[j], rows[j].data(), kV)) { jstop = j; break; }
        }
        if (jstop >= 0 && jstop < a) { r.fed.resize(r.fed.size() - (a - jstop)); n.trims++; }
      }
      r.drafts.clear();
      // the drafter: the greedy continuation, missing its second draft at every third position
      if (f.draft && !r.ended && !r.nan_row() && !tok.waiting) {
        std::vector<int> seq = r.fed;
        seq.push_back(r.next);
        for (int j = 0; j < f.draft; j++) {
          int t = greedy_after(seq);
          if (j == 1 && seq.size() % 3 == 0) t = (t + 1) % kV;
          r.drafts.push_back(t);
          seq.push_back(t);
        }
      }
    }
    for (Req* rp : R) {  // one whole prompt a round
      Req& r = *rp;
      if (r.cancelled || r.ended || r.decoding) continue;
      r.fed = r.prompt;
      r.decoding = true;
      const auto row = row_of((int)r.fed.size(), r.fed.back());
      const int t = f.draft || f.pipe ? argmax(row) : -1;
      r.emitted.push_back(t >= 0 ? t : argmax(row));
      tok(r, t, row.data(), kV);
      break;
    }
  };
  auto free_slot = [st](srv::Stream& s) { st->slot_busy[static_cast<Req&>(s).slot] = 0; };
  e.release = [f, &n, inside, free_slot](srv::Stream& s) {
    inside();
    n.released++;
    free_slot(s);
    const Req& r = static_cast<const Req&>(s);
    // the state a drafted reply leaves: every emitted token but the last fed (a stop inside a row trimmed); after an
    // end() every emitted token fed
    if (f.draft && r.ended) {
      std::vector<int> want = r.prompt;
      const bool by_end = r.nan_row();  // ended by Tok::end at its non-finite row
      want.insert(want.end(), r.emitted.begin(), r.emitted.end() - (by_end ? 0 : 1));
      if (r.fed != want) n.fed_bad++;
    }
  };
  if (f.drop) e.drop = [&n, free_slot](srv::Stream& s) { n.dropped++; free_slot(s); };
  e.gone = [st, &n] { n.gone++; st->pin = false; st->pw.clear(); };
  e.busy = [st] { return st->pin; };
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

int bad = 0, checks = 0;
void check(bool ok, const char* what, const char* who) {
  checks++;
  if (!ok) { bad++; fprintf(stderr, "srvloop_test: FAIL (%s): %s\n", who, what); }
}

}  // namespace

int main() {
  // no signal(SIGPIPE, SIG_IGN): srv::Conn sets SO_NOSIGPIPE, so the disconnect cases below must not kill the process
  struct Case { const srv::Dialect* d; Feat f; };
  Feat ink; ink.draft = 3; ink.slots = 1; ink.pool = true; ink.drop = true;
  Feat glm; glm.pipe = true; glm.pool = true; glm.drop = true;
  Feat ds; ds.ds = true; ds.pool = true; ds.drop = true; ds.nan_why = "error: invalid token (non-finite logits)";
  for (const Case& cs : {Case{&srv::kHy4, Feat{}}, Case{&srv::kInk, ink}, Case{&srv::kGlm5f, glm}, Case{&srv::kDs, ds}}) {
    const srv::Dialect* d = cs.d;
    const Feat& f = cs.f;
    const char* w = d->name;
    Counts n;
    srv::Engine e = stub(*d, 64, 2, f, n);
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    std::thread th([&] { srv::serve(e, sv[1], 64u << 20, 30); });
    Client c{sv[0]};
    // 1. greedy, a stop id, the context end, a non-finite row
    const std::vector<int> p1 = {1, 2, 3}, g1 = replay(p1, 8);
    std::vector<int> p3(58, 4);
    p3.push_back(5);
    const int max3 = 64 - (int)p3.size() - (d->end_rows > 1 ? d->end_rows - 1 : 0) - f.draft;  // the most this dialect admits
    c.send(R"({"op":"gen","id":1,"tokens":[1,2,3],"max_tokens":8})");
    c.send(R"({"op":"gen","id":2,"tokens":[1,2,3],"max_tokens":8,"stop":[)" + std::to_string(g1[2]) + "]}");
    std::string l3 = R"({"op":"gen","id":3,"max_tokens":)" + std::to_string(max3) + R"(,"tokens":[)";
    for (size_t i = 0; i < p3.size(); i++) l3 += (i ? "," : "") + std::to_string(p3[i]);
    c.send(l3 + "]}");
    c.send(R"({"op":"gen","id":7,"tokens":[42,1],"max_tokens":8})");
    check(c.until([&] { return c.done.count(1) && c.done.count(2) && c.done.count(3) && c.done.count(7); }), "batch 1 answered", w);
    check(c.toks[1] == g1, "id 1: greedy tokens equal the replay", w);
    check(c.done[1]["done"].s == "length" && c.done[1]["c"].i() == 8, "id 1: length after 8", w);
    check(c.toks[2] == std::vector<int>(g1.begin(), g1.begin() + 2) && c.done[2]["done"].s == "stop" &&
              c.done[2]["stop_tok"].i() == g1[2], "id 2: stops on its stop id, not sent", w);
    check(c.toks[3] == replay(p3, max3) && c.done[3]["done"].s == "length", "id 3: reaches max_tokens at the context end", w);
    check(c.toks[7] == replay({42, 1}, 2) && c.done[7]["done"].s == f.nan_why && c.done[7]["c"].i() == 2,
          "id 7: a non-finite row ends it with the server's reason (Tok::end)", w);
    // 2. admission beyond max_running, a cancel while waiting, a cancel while running
    c.send(R"({"op":"gen","id":4,"tokens":[7],"max_tokens":60})");
    c.send(R"({"op":"gen","id":5,"tokens":[8],"max_tokens":5})");
    c.send(R"({"op":"gen","id":6,"tokens":[9],"max_tokens":5})");
    c.send(R"({"op":"cancel","id":6})");
    check(c.until([&] { return c.done.count(6) && c.toks[4].size() >= 2; }), "id 6 answered while waiting", w);
    check(c.done[6]["done"].s == "cancelled" && c.toks[6].empty(), "id 6: cancelled before admission, no tokens", w);
    c.send(R"({"op":"cancel","id":4})");
    check(c.until([&] { return c.done.count(4) && c.done.count(5); }), "ids 4, 5 answered", w);
    check(c.done[4]["done"].s == "cancelled" && c.toks[4] == replay({7}, (int)c.toks[4].size()), "id 4: cancelled while running", w);
    check(c.toks[5] == replay({8}, 5) && c.done[5]["done"].s == "length", "id 5: admitted once a slot freed", w);
    // 2b. a request arriving while another decodes (glm5f: admission drains the in-flight pipelined step)
    c.send(R"({"op":"gen","id":8,"tokens":[5],"max_tokens":40})");
    check(c.until([&] { return c.toks[8].size() >= 4; }), "id 8 decodes", w);
    c.send(R"({"op":"gen","id":9,"tokens":[6],"max_tokens":3})");
    check(c.until([&] { return c.done.count(8) && c.done.count(9); }), "ids 8, 9 answered", w);
    check(c.toks[8] == replay({5}, 40) && c.toks[9] == replay({6}, 3), "ids 8, 9: greedy tokens equal the replay", w);
    // 3. control ops
    c.send(R"({"op":"stats","id":20})");
    c.send(R"({"op":"frob","id":21})");
    check(c.until([&] { return c.other.size() >= 1 && c.done.count(21); }), "stats and unknown op answered", w);
    check(!c.other.empty() && c.other[0].find("\"stats\":{}") != std::string::npos, "stats line", w);
    check(c.done[21]["done"].s == "error: bad request: unknown op", "unknown op line", w);
    // 4. disconnect with a request running and one waiting
    c.send(R"({"op":"gen","id":30,"tokens":[1],"max_tokens":60})");
    c.send(R"({"op":"gen","id":31,"tokens":[2],"max_tokens":60})");
    c.send(R"({"op":"gen","id":32,"tokens":[3],"max_tokens":60})");
    check(c.until([&] { return c.toks[30].size() >= 1; }), "id 30 runs", w);
    close(sv[0]);
    th.join();
    check(n.gone == 1, "gone once", w);
    check(n.made == n.destroyed, "every made stream destroyed", w);
    check(n.arrived == n.made, "arrived once for every queued request", w);
    check(n.admitted == n.released + n.dropped, "every admitted stream released or dropped", w);
    check(f.drop ? n.dropped >= 1 : n.dropped == 0, "the disconnect drops (Engine::drop) or releases (hy4)", w);
    // the loop's shape for each server
    check(n.waiting_bad == 0 && n.wait_seen > 0, "Tok::waiting = the streams left waiting", w);
    check(f.ds ? n.cancel_seen == 0 : n.cancel_seen > 0, "cancel_first: no round sees a cancelled stream (ds only)", w);
    check(!f.pool || (n.outside == 0 && n.iters > 0), "admit / round / release run inside Engine::iter", w);
    check(!f.draft || (n.multi_rows > 0 && n.trims > 0 && n.fed_bad == 0 && n.cap_bad == 0),
          "drafted rows: several tokens a row, a stop inside a row trims the state, rows inside the context", w);
    check(!f.slots || n.refusals > 0, "admit refuses when no slot is free", w);
    check(!f.pipe || (n.pipe_steps > 0 && n.admit_drains > 0 && n.round_drains > 0), "pipelined steps, drained by admission and by a round", w);
    printf("srvloop_test: %s: %d streams made, %d admitted, %d rounds, %d iterations; %d multi-token rows (%d trimmed), "
           "%d pipelined steps (%d / %d drains in admit / round), %d refusals, %d dropped\n",
           w, n.made, n.admitted, n.rounds, n.iters, n.multi_rows, n.trims, n.pipe_steps, n.admit_drains, n.round_drains,
           n.refusals, n.dropped);
  }
  {  // S7b: the op hook (an engine answers lines itself; the rest go to the loop) and input bounds on a serve() connection
    const char* w = "op hook";
    Counts n;
    srv::Engine e = stub(srv::kHy4, 64, 2, Feat{}, n);
    int seen = 0;
    e.op = [&](srv::In& in, const srv::Tok& tok) {
      seen++;
      if (in.text.find("\"ping\"") == std::string::npos) return false;
      const json::Value v = json::parse(in.text);
      tok.write("{\"id\":" + std::to_string(v["id"].i64()) + ",\"done\":\"pong\",\"p\":0,\"c\":0,\"cached\":0}\n");
      return true;
    };
    e.bounds.max_line = 200;
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    std::thread th([&] { srv::serve(e, sv[1], 64u << 20, 30); });
    Client c{sv[0]};
    c.send(R"({"op":"ping","id":11})");
    c.send(R"({"op":"gen","id":12,"tokens":[1,2,3],"max_tokens":4})");
    c.send(R"({"op":"gen","pad":")" + std::string(300, 'x') + R"(","id":13})");  // over max_line: answered to its tail id
    c.send(R"({"op":"ping","id":14})");
    check(c.until([&] { return c.done.count(11) && c.done.count(12) && c.done.count(13) && c.done.count(14); }), "all answered", w);
    check(c.done[11]["done"].s == "pong" && c.done[14]["done"].s == "pong", "the hook's own lines (Tok::write)", w);
    check(c.toks[12] == replay({1, 2, 3}, 4) && c.done[12]["done"].s == "length", "a line the hook leaves goes to the loop", w);
    check(c.done[13]["done"].s == "error: bad request: request line exceeds INFERD_MAX_LINE_MIB (0 MiB)" && c.toks[13].empty(),
          "an oversized line is answered to its tail id (Bounds::max_line)", w);
    check(seen == 4, "the hook sees every line, a refused one too (server.mm answers its own)", w);
    close(sv[0]);
    th.join();
    check(n.made == n.destroyed && n.gone == 1, "disconnect", w);
    printf("srvloop_test: %s: %d lines through the hook, 2 answered by it, an oversized line refused to its tail id\n", w, seen);
  }
  if (bad) { fprintf(stderr, "srvloop_test: FAIL %d of %d\n", bad, checks); return 1; }
  printf("srvloop_test: ok (%d checks, four dialects + the op hook)\n", checks);
  return 0;
}
