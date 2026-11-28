// One request loop for the per-model servers (Phase D slice 2, step S5; results/server-loop-2026-11-28 section 7).
// srv::serve runs one client connection: it owns everything that is the same in every server (srv::Conn input and
// output, line parsing, control ops, parse_gen, cancels before admission, FIFO admission, sampling, stop / length /
// context end, done and cancel lines, release) and calls a narrow per-model srv::Engine for the rest: admission into
// its cache, the model steps of a round, release. Host-only (no Metal); tools/srvloop_test drives it with a stub model.
#pragma once
#include <deque>
#include <functional>
#include <string>
#include <vector>
#include "srv_proto.h"

namespace srv {

// tok(stream, pick, row, V): the stream's next token, a GPU pick (pick >= 0) or sampled here from its logits row (row,
// V). Returns false when the stream ended with it (the engine feeds that stream nothing more).
using Tok = std::function<bool(Stream&, int pick, const float* row, int V)>;

struct Engine {
  const Dialect* d = nullptr;
  const char* name = "";
  int V = 0, cap = 0, reserve = 0, max_running = 1;
  std::function<Stream*()> make;                                // a new per-model request (its Req derives from Stream)
  std::function<void(Stream*)> destroy;
  std::function<void(Stream&)> admit;                           // a slot is free: put the stream into the cache (cached)
  std::function<void(std::vector<Stream*>&, const Tok&)> round;  // the model steps of one round; tok for each new token
  std::function<int(const Stream&)> fed;                        // tokens in the stream's cache (the context rule)
  std::function<void(Stream&, int)> next;                       // the token the next round feeds
  std::function<void(Stream&)> release;                         // the stream leaves (finished, cancelled or the client gone)
  std::function<int(const Stream&)> spec = [](const Stream&) { return 0; };  // drafts accepted (done line)
  std::function<void(Stream&)> finished = [](Stream&) {};       // after its done line (dumps, statistics)
  std::function<void()> gone = [] {};                           // the client disconnected (after every release)
};

// One client: returns when it disconnects, stops reading its events, or sends a line that does not parse.
inline void serve(Engine& e, int fd, size_t max_out, double stall_s) {
  const Dialect& d = *e.d;
  Conn conn(fd, max_out, stall_s);
  std::deque<Stream*> waiting;
  std::vector<Stream*> running;
  auto sink = [&](const std::string& s) { conn.push(s); };
  const Tok tok = [&](Stream& s, int pick, const float* row, int V) {
    const int t = pick >= 0 ? pick : sample(d, row, V, s);
    const std::string why = take_token(d, s, t, row, V, at_context_end(d, e.fed(s), e.cap, e.reserve), sink);
    if (why.empty()) { e.next(s, t); return true; }
    sink(done_line(d, s, why, e.spec(s)));
    s.ended = true;
    e.finished(s);
    return false;
  };
  for (bool alive = true; alive;) {
    if (!conn.flush(e.name)) break;
    std::deque<std::string> lines;
    if (!conn.take(lines, waiting.empty() && running.empty())) break;
    for (auto& line : lines) {
      if (line.empty()) continue;
      Line l;
      if (!parse_line(d, line, l)) { alive = false; break; }
      if (control(d, l, sink, running, waiting) == Op::done) continue;
      Stream* s = e.make();
      if (!parse_gen(d, l, *s, e.V, e.cap, sink, e.reserve)) { e.destroy(s); continue; }
      waiting.push_back(s);
    }
    if (!alive) break;
    reap_waiting(d, waiting, sink, [&](Stream* s) { e.destroy(s); });
    while (!waiting.empty() && (int)running.size() < e.max_running) {
      Stream* s = waiting.front();
      waiting.pop_front();
      if (s->cancelled) { e.destroy(s); continue; }
      e.admit(*s);
      running.push_back(s);
    }
    if (running.empty()) continue;
    e.round(running, tok);
    for (size_t i = 0; i < running.size();) {
      Stream* s = running[i];
      if (!s->cancelled && !s->ended) { i++; continue; }
      if (!s->ended) sink(cancel_line(d, *s));
      e.release(*s);
      running.erase(running.begin() + i);
      e.destroy(s);
    }
  }
  for (Stream* s : running) { e.release(*s); e.destroy(s); }
  for (Stream* s : waiting) e.destroy(s);
  e.gone();
}

}  // namespace srv
