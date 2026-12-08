// One request loop for the per-model servers (Phase D slice 2, steps S5-S7; results/server-loop-2026-11-28 section 7).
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

// Where a round (and an admission that drains an in-flight step) hands its tokens. Built by srv::serve, one per client.
struct Tok {
  // put(stream, t, row, V): t is the stream's next token as the model chose it (a GPU pick, a verified draft, the
  // model's own sampler; never resampled). row: the logits row t came from (logprobs), or null. Stop / token event /
  // max_tokens / context end; returns false when the stream ended with it (its done line sent: feed it nothing more).
  std::function<bool(Stream&, int t, const float* row, int V)> put;
  // tok(stream, pick, row, V): pick >= 0 is put as it is; otherwise the token is sampled here (srv::sample) from row.
  bool operator()(Stream& s, int pick, const float* row, int V) const { return put(s, pick >= 0 ? pick : draw(s, row, V), row, V); }
  // end(stream, why): the stream ends without a token (why: "error: non-finite logits", ...): its done line is sent.
  std::function<void(Stream&, const std::string&)> end;
  std::function<int(Stream&, const float*, int)> draw;
  // write(lines): event lines the engine built itself, complete with their newlines (S7: server.mm's op answers and its
  // Scheduler's token / done events), queued as they are.
  std::function<void(const std::string&)> write;
  // done(stream, line): the engine ended the stream itself and built its done line (S7: a scheduler's own reasons and
  // extras); the loop sends it, then finished / release as for any ended stream.
  std::function<void(Stream&, const std::string&)> done;
  // requeue(stream): the engine preempted a running stream (its cache state freed: admission by a KV budget, the newest
  // first); after the round it goes back to the head of the waiting line, in running order, and admit sees it again
  // (its reply so far kept in gen). Ignored for a stream that ended.
  std::function<void(Stream&)> requeue;
  size_t waiting = 0;  // requests still waiting for admission when the round began (after this iteration's admissions)
};

struct Engine {
  const Dialect* d = nullptr;
  const char* name = "";
  int V = 0, cap = 0, reserve = 0, max_running = 1;
  int hidden = 0;  // ds-vision: > 0 accepts "embeds" (image-span rows of this width); 0 refuses them as before
  int img_v = 0;   // inkling-vision: the first image key id when it is not V (Inkling: the padded vocabulary)
  Bounds bounds;  // the connection's input bounds (R02: server.mm's since S7, the per-model servers' since S8)
  // op(line, tok): the engine answers a line itself (true): server.mm takes every line into its own request handling
  // (cancel, stats, vocab, ctx_* / session_*, gen into the Scheduler). false, or no hook: the loop parses it (parse_line,
  // control, parse_gen). A line the reader refused (In::reject) that the hook leaves is answered with error_line.
  std::function<bool(In&, const Tok&)> op;
  std::function<Stream*()> make;                                // a new per-model request (its Req derives from Stream)
  std::function<void(Stream*)> destroy;
  std::function<void(Stream&)> arrived = [](Stream&) {};        // a request parsed and queued (traces, arrival time)
  // admit: put the stream into the cache (cached) and return true, or return false when it cannot be placed now (no
  // free slot): it stays first in line and admission stops for this iteration. tok: for tokens an admission produces
  // (glm5f_server drains its in-flight pipelined step before it touches a slot).
  std::function<bool(Stream&, const Tok&)> admit;
  // round: the model steps of one round; tok for each new token. A stream may already have ended when its round begins
  // (an admission drained a step that finished it): it stays in `running` until the round is over, and gets nothing.
  std::function<void(std::vector<Stream*>&, const Tok&)> round;
  std::function<int(const Stream&)> fed;                        // tokens in the stream's cache (the context rule)
  std::function<void(Stream&, int)> next;                       // the token the next round feeds
  std::function<void(Stream&)> release;                         // the stream leaves (finished or cancelled)
  std::function<void(Stream&)> drop;                            // the client went away with the stream running (default: release)
  std::function<int(const Stream&)> spec = [](const Stream&) { return 0; };  // drafts accepted (done line)
  std::function<void(Stream&)> finished = [](Stream&) {};       // after its done line (dumps, statistics)
  std::function<void()> gone = [] {};                           // the client disconnected (after every release)
  // busy: the engine still has work in flight with nothing running or waiting (glm5f_server's pipelined step): the loop
  // does not block for input and still calls round.
  std::function<bool()> busy = [] { return false; };
  // cancel_first: cancelled running streams are answered and released right after the lines are read, before admission
  // (ds_server's order: a cancel frees its place for a request admitted in the same iteration); otherwise after the round.
  bool cancel_first = false;
  // iter(body): runs one loop iteration (the servers wrap it in an autorelease pool: IDEAS #98).
  std::function<void(const std::function<void()>&)> iter = [](const std::function<void()>& body) { body(); };
  // S7, for an engine that keeps its own queue (server.mm: the core Scheduler admits by KV budget, preempts the newest,
  // ends streams itself and writes their events; its requests come in through `op`, so the loop's waiting / running stay
  // empty and `busy` says whether it has work):
  // connected(tok): the client's Tok, once, before its first line (server.mm binds Scheduler::emit to tok.write).
  std::function<void(const Tok&)> connected = [](const Tok&) {};
  // guard(body): runs the part of an iteration after the lines are taken, and the disconnect's release / gone (server.mm:
  // under the scheduler lock its shutdown thread takes to spill every context, once a shutdown in progress has passed).
  std::function<void(const std::function<void()>&)> guard = [](const std::function<void()>& body) { body(); };
  // ADMIT_GATHER_MS (gather_ms > 0): a request that wakes an idle loop waits for the requests right behind it (each
  // within gather_ms of the previous, at most gather_max_ms in all) so they start in one step (Conn::gather).
  double gather_ms = 0, gather_max_ms = 0;
  bool round_idle = false;          // round runs after every wake-up, with nothing running too (server.mm steps the scheduler)
  bool flush_before_round = false;  // events written while lines were handled go out before the round (server.mm's order)
  bool stop_at_eof = false;         // lines that arrive with the end of input are handled, then the client is dropped with
                                    // no further flush or round (server.mm); otherwise one more iteration runs
};

// One client: returns when it disconnects, stops reading its events, or sends a line that does not parse.
inline void serve(Engine& e, int fd, size_t max_out, double stall_s) {
  const Dialect& d = *e.d;
  Bounds b = e.bounds;
  if (!b.prep && !b.classify)  // text mode: a line that would overfill the inbox is a "gen" (refused) as parse_line says
    b.classify = [dp = e.d](const std::string& text, In& m) {
      Line l;
      if (!parse_line(*dp, text, l)) return;  // does not parse: passes (the loop then drops the client, as before)
      m.gen = l.op == "gen";
      m.id = (uint64_t)l.id;
    };
  Conn conn(fd, max_out, stall_s, b);
  std::deque<Stream*> waiting;
  std::vector<Stream*> running;
  auto sink = [&](const std::string& s) { conn.push(s); };
  Tok tok;
  tok.end = [&](Stream& s, const std::string& why) {
    sink(done_line(d, s, why, e.spec(s)));
    s.ended = true;
    e.finished(s);
  };
  tok.put = [&](Stream& s, int t, const float* row, int V) {
    const std::string why = take_token(d, s, t, row, V, at_context_end(d, e.fed(s), e.cap, e.reserve), sink);
    if (why.empty()) { e.next(s, t); return true; }
    tok.end(s, why);
    return false;
  };
  tok.draw = [&](Stream& s, const float* row, int V) { return sample(d, row, V, s); };
  tok.write = [&](const std::string& lines) { conn.out.write(lines); };
  tok.done = [&](Stream& s, const std::string& line) {
    sink(line);
    s.ended = true;
    e.finished(s);
  };
  tok.requeue = [](Stream& s) { if (!s.ended) s.requeued = true; };
  // Preempted streams (Tok::requeue) go back to the head of the waiting line, in running order.
  auto requeue = [&] {
    for (size_t i = running.size(); i-- > 0;) {
      Stream* s = running[i];
      if (!s->requeued) continue;
      s->requeued = false;
      if (s->ended) continue;
      running.erase(running.begin() + i);
      waiting.push_front(s);
    }
  };
  // Releases the cancelled (and, after a round, the finished) running streams, in order; a cancelled one is answered.
  auto release_done = [&] {
    for (size_t i = 0; i < running.size();) {
      Stream* s = running[i];
      if (!s->cancelled && !s->ended) { i++; continue; }
      if (!s->ended) sink(cancel_line(d, *s));
      e.release(*s);
      running.erase(running.begin() + i);
      e.destroy(s);
    }
  };
  bool alive = true;
  e.connected(tok);
  const std::function<void()> body = [&] {
    if (!conn.flush(e.name)) { alive = false; return; }
    std::deque<In> lines;
    bool eof = false;
    const bool idle = waiting.empty() && running.empty() && !e.busy();
    if (!conn.take(lines, idle, &eof)) { alive = false; return; }
    if (idle && e.gather_ms > 0 && !eof && std::any_of(lines.begin(), lines.end(), [](const In& l) { return l.gen; }))
      conn.gather(lines, e.gather_ms, std::max(e.gather_ms, e.gather_max_ms));
    e.guard([&] {
      for (auto& in : lines) {
        if (e.op && e.op(in, tok)) continue;
        if (!in.reject.empty()) {  // refused by the reader (Bounds): its error line, when it has an id
          if (in.reject_id) sink(error_line(d, (long long)in.reject_id, in.reject));
          continue;
        }
        const std::string& line = in.text;
        if (line.empty()) continue;
        Line l;
        if (!parse_line(d, line, l)) { alive = false; return; }
        if (control_h(d, l, sink, e.hidden, running, waiting) == Op::done) continue;
        Stream* s = e.make();
        if (!parse_gen(d, l, *s, e.V, e.cap, sink, e.reserve, e.hidden, e.img_v)) { e.destroy(s); continue; }
        e.arrived(*s);
        waiting.push_back(s);
      }
      if (e.stop_at_eof && eof) { alive = false; return; }
      if (e.cancel_first) release_done();  // nothing has ended outside a round: only cancelled streams go here
      reap_waiting(d, waiting, sink, [&](Stream* s) { e.destroy(s); });
      while (!waiting.empty() && (int)running.size() < e.max_running) {
        Stream* s = waiting.front();
        if (s->cancelled) { waiting.pop_front(); e.destroy(s); continue; }
        if (!e.admit(*s, tok)) break;
        waiting.pop_front();
        running.push_back(s);
      }
      if (running.empty() && !e.busy() && !e.round_idle) return;
      if (e.flush_before_round && !conn.out.flush(conn.fd)) { alive = false; return; }
      tok.waiting = waiting.size();
      e.round(running, tok);
      requeue();
      release_done();
    });
  };
  while (alive) e.iter(body);
  conn.hangup();  // the reader returns; nothing more is written to this client (S7: before the release, as server.mm)
  e.guard([&] {
    for (Stream* s : running) { (e.drop ? e.drop : e.release)(*s); e.destroy(s); }
    for (Stream* s : waiting) e.destroy(s);
    e.gone();
  });
}

}  // namespace srv
