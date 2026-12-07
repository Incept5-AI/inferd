// Host test (srvloop S8): server.mm's request loop on the REAL core Scheduler with a stub model (tools/stub_model.h, the
// one snapgap_test uses), no GPU. The SAME request script, client by client, goes through
//   (old) 249ba8e's server loop: a VERBATIM copy below (namespace legacy: its reader / push_msg / handle_line, the event
//         queue and main's per-client loop; srv::read_lines / srv::flush_out / srv::event_line are byte-identical
//         between 249ba8e and 9790e81), and
//   (new) srv::serve with server.mm's SchedulerEngine: tools/sched_engine.h, the code tools/server.mm runs (not a copy),
// and the event bytes each client receives, the Scheduler's state at every model step (running sequences with
// computed / generated tokens, the waiting line) and the Scheduler's final state must be identical.
//
// Lockstep, so timing cannot move a line between steps: the stub model parks at the start of every step (on_batch) until
// the driver lets it go. Lines are sent either while a step is parked (all of them queued by the reader before the
// step is let go: legacy's inbox / srv::Bounds::tap) or, while the engine is idle, one at a time or with at most one
// request that makes work, last. Covered: admission by KV budget (ADMIT_RESERVE 32, 48 KV blocks: requests wait while
// others run), preemption (the pool runs dry: the newest is re-queued), cancel while running and while waiting, every
// op of the hook (vocab, stats, ctx save / ctx_drop / ctx_offload, session_drop / session_offload, unknown op), refused
// lines (bad fields, an unparseable line with a tail id, an oversized line, an overloaded inbox, json_schema without /
// with a vocabulary, a bad schema), seeded sampling with logprobs, logits processing, max_context, a prefix-cache
// follow-up, and four ends of a client: a clean end of input, a disconnect mid-stream, a request that arrives with the
// end of input, and an unparseable line with no id (the client dropped). Each side runs twice (determinism); two mutant
// SchedulerEngines (stop_at_eof off; a disconnect that keeps the waiting line) must differ. ~3 s, host only.
//   clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -Isrc tools/schedloop_test.mm -o build/schedloop_test
//   (-DSCHEDLOOP_DUMP='"dir"' writes the new side's step trace and client bytes there)
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <unistd.h>
#include <atomic>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <list>
#include <map>
#include <mutex>
#include <thread>

#include "sched_engine.h"
#include "stub_model.h"

static int fails = 0, total = 0;
#define CHECK(c, ...) do { total++; if (!(c)) { fails++; printf("FAIL (line %d): ", __LINE__); printf(__VA_ARGS__); printf("\n"); } } while (0)

// ---- 249ba8e tools/server.mm, verbatim (lines 50-166 and main's per-client loop, lines 460-617) ----
namespace legacy {
using srv::base64_u16;
static std::mutex mu;
static std::mutex sch_mu;  // held by the main thread while it works on the scheduler (the shutdown flush takes it)
static std::atomic<bool> stopping{false};
static std::condition_variable cv;
// A request line, parsed (and, for structured output, its schema compiled) on the reader thread, off the GPU loop.
struct Msg {
  json::Value v;
  std::shared_ptr<const gram::Grammar> grammar;
  std::string grammar_err;
  size_t bytes = 0;     // what it holds against the inbox budget
  std::string reject;   // refused by the reader (oversized line, inbox full): fail request reject_id with this
  uint64_t reject_id = 0;
};
static std::deque<Msg> inbox;
// Bounds on what the reader buffers (Codex review 2026-11-03, R02): one request line (INFERD_MAX_LINE_MIB; default:
// a max_ctx prompt of image rows, so every request the engine could serve fits) and the parsed requests waiting for
// the GPU loop (INFERD_INBOX_MIB; at least one maximal line). A line over its limit is discarded as it streams in and
// its request fails (the front end writes "id" last, so it is read from the line's tail); a "gen" that would overfill
// the inbox fails at once with "error: overloaded". Cancels and control ops always pass. Both are per-request errors.
static size_t max_line = 256u << 20, max_inbox = 512u << 20, inbox_bytes = 0;

// Compiled schemas, keyed by their compact JSON text (agents repeat their schema every turn); LRU, 64 entries.
// Compilation is bounded (gram::kMax*); any error becomes the request's error, never a crash of the engine.
static void compile_schema(Msg& m) {
  static std::mutex cmu;
  static std::list<std::pair<std::string, std::shared_ptr<const gram::Grammar>>> lru;
  try {
    std::string key = gram::dump(m.v["json_schema"]);
    if (key.size() > gram::kMaxSchemaBytes) throw gram::Error("schema is larger than 64 KiB");
    {
      std::lock_guard<std::mutex> l(cmu);
      for (auto it = lru.begin(); it != lru.end(); ++it)
        if (it->first == key) { lru.splice(lru.begin(), lru, it); m.grammar = it->second; return; }
    }
    auto g = std::make_shared<const gram::Grammar>(m.v["json_schema"]);
    std::lock_guard<std::mutex> l(cmu);
    lru.emplace_front(std::move(key), g);
    if (lru.size() > 64) lru.pop_back();
    m.grammar = g;
  } catch (std::exception& e) {  // the event line is JSON built with %s in 256 bytes: plain text, short
    for (const char* p = e.what(); *p && m.grammar_err.size() < 140; p++)
      m.grammar_err += (std::isalnum((unsigned char)*p) || strchr(" .,:;_()+*?[]{}^$|/-", *p)) ? *p : '?';
  }
}
static bool client_gone = false;

using proto::tail_id;  // src/core/protocol.h

static void push_msg(Msg m) {
  {
    std::lock_guard<std::mutex> l(mu);
    if (m.reject.empty() && m.v["op"].s == "gen" && !inbox.empty() && inbox_bytes + m.bytes > max_inbox) {
      Msg r;
      r.reject = "error: overloaded: the engine's request inbox is full (INFERD_INBOX_MIB)";
      try { r.reject_id = (uint64_t)m.v["id"].i64(); } catch (...) {}
      m = std::move(r);
    }
    inbox_bytes += m.bytes;
    inbox.push_back(std::move(m));
  }
  cv.notify_one();
}

using proto::plain;

// A line that does not parse (Codex review 2026-11-04, R05: it used to be logged and dropped, so its request never
// ended) fails its request: the id is recovered from the line's tail, where the front end writes it. A line whose id
// cannot be recovered fails the connection (returns false): every open request then ends, rather than one waiting
// forever.
static bool handle_line(const std::string& line) {
  if (line.empty()) return true;
  try {
    Msg m{json::parse(line)};
    // Parsed requests are larger than their text: every array element is a json::Value.
    m.bytes = line.size();
    for (const char* k : {"tokens", "mrope", "stop", "snap_at"}) m.bytes += m.v[k].a.size() * sizeof(json::Value);
    if (m.v["op"].s == "gen" && m.v.has("json_schema")) compile_schema(m);
    push_msg(std::move(m));
  } catch (std::exception& e) {
    Msg r;
    r.reject = "error: bad request: " + plain(e.what());
    r.reject_id = tail_id(line);
    if (!r.reject_id) {
      fprintf(stderr, "inferd: unparseable request line with no recoverable id (%s): dropping the client\n", e.what());
      return false;
    }
    fprintf(stderr, "bad request id%llu: %s\n", (unsigned long long)r.reject_id, e.what());
    push_msg(std::move(r));
  }
  return true;
}

static void reader(int fd) {  // the shared reader (src/core/srv_proto.h read_lines): R02 bounds, one Msg per line
  srv::read_lines(fd, max_line, handle_line,
                  [](const std::string& tail) {  // an oversized line, discarded as it streamed in
                    Msg r;
                    r.reject = "error: bad request: request line exceeds INFERD_MAX_LINE_MIB (" + std::to_string(max_line >> 20) + " MiB)";
                    r.reject_id = tail_id(tail);
                    fprintf(stderr, "inferd: discarded an oversized request line (id%llu)\n", (unsigned long long)r.reject_id);
                    push_msg(std::move(r));
                  },
                  [] {});
  std::lock_guard<std::mutex> l(mu);
  client_gone = true;
  cv.notify_one();
}

// Event output (R02; src/core/srv_proto.h flush_out): events queue in `out` and go out on the non-blocking socket
// after every step; a client that lets more than INFERD_OUT_MIB (64) queue up, or takes nothing for INFERD_OUT_STALL_S
// (30) while events wait, is dropped: its requests are cancelled as on a disconnect.
static uint64_t out_sent = 0;  // bytes the client has taken (progress for the stall deadline)
static bool flush_out(int fd, std::string& out, size_t& off) { return srv::flush_out(fd, out, off, out_sent); }

// Typed request fields (R03; src/core/srv_proto.h): ".n" read a string or an object as 0 and ".s" a number as "".
using srv::num_field;
using srv::str_field;
using srv::arr_field;

// main's per-client body (249ba8e lines 460-617, verbatim), as a function of the main() locals it used.
static void serve_client(Scheduler& sch, const core::ModelInfo& mi, int fd, size_t max_out, double out_stall) {
      fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);  // writes never block the GPU loop (flush_out)
      {
        std::lock_guard<std::mutex> l(mu);
        client_gone = false;
        inbox.clear();
        inbox_bytes = 0;
      }
      std::thread rd(reader, fd);
      std::string out;
      size_t out_off = 0;
      uint64_t seen_sent = out_sent;
      auto out_progress = std::chrono::steady_clock::now();
      sch.emit = [&](const Event& e) {  // token (+ logprobs in extra) or done event lines (src/core/srv_proto.h)
        srv::event_line(out, e.id, e.done, e.done ? 0 : e.tokens[0], e.reason, e.prompt_tokens, e.completion_tokens,
                        e.cached_tokens, e.extra);
      };
      for (;;) {
        std::deque<Msg> msgs;
        bool gone;
        {
          std::unique_lock<std::mutex> l(mu);
          if (sch.idle() && out.empty()) cv.wait(l, [] { return !inbox.empty() || client_gone; });
          else if (sch.idle()) cv.wait_for(l, std::chrono::milliseconds(20), [] { return !inbox.empty() || client_gone; });
          msgs.swap(inbox);
          inbox_bytes = 0;
          gone = client_gone;
        }
        while (stopping) std::this_thread::sleep_for(std::chrono::seconds(1));  // the shutdown thread owns it now
        std::lock_guard<std::mutex> sl(sch_mu);
        for (auto& msg : msgs) try {  // a malformed field fails its request, never the engine (strict json.h throws)
          if (!msg.reject.empty()) {  // refused by the reader (R02)
            if (msg.reject_id) sch.emit(Event{msg.reject_id, {}, true, msg.reject, 0, 0, 0});
            continue;
          }
          const json::Value& v = msg.v;
          uint64_t id = (uint64_t)v["id"].i64();
          if (v["op"].s == "cancel") { sch.cancel(id); continue; }
          {  // agent contexts and sessions (Scheduler: "Agent contexts and sessions")
            const std::string& op = v["op"].s;
            std::string why, extra;
            if (!op.empty()) sch.drain();  // cache and session operations run with nothing in flight
            if (op == "ctx_drop") why = sch.ctx_drop(str_field(v, "ctx"));
            else if (op == "ctx_offload") why = sch.ctx_offload(str_field(v, "ctx"));
            else if (op == "session_drop") why = sch.session_drop(str_field(v, "session"), false);
            else if (op == "session_offload") why = sch.session_drop(str_field(v, "session"), true);
            else if (op == "stats") why = "ok";
            if (!why.empty()) {
              extra = ",\"stats\":" + sch.stats_json();
              out += srv::op_done(id, why, extra);
              continue;
            }
          }
          if (v["op"].s == "vocab") {  // structured output: the vocabulary as bytes (src/core/grammar.h)
            auto vb = std::make_shared<gram::Vocab>();
            for (auto& h : v["hex"].a) {
              std::string b;
              for (size_t k = 0; k + 1 < h.s.size(); k += 2) b += (char)strtol(h.s.substr(k, 2).c_str(), nullptr, 16);
              vb->bytes.push_back(std::move(b));
            }
            vb->text.assign(vb->bytes.size(), 1);
            for (auto& t : v["special"].a) if (t.i() >= 0 && t.i() < (int)vb->text.size()) vb->text[t.i()] = 0;
            gram::vocab() = vb;
            printf("inferd: vocabulary for structured output: %zu tokens\n", vb->bytes.size());
            if (v.has("tail_ws")) {  // SNAP_TAIL: [[id, class], ...] for whitespace tokens (Scheduler::tail_class)
              sch.tail_class.assign(vb->bytes.size(), 0);
              size_t n = 0;
              for (auto& e : v["tail_ws"].a)
                if (e.type == json::Value::Arr && e.a.size() == 2 && e.a[0].i() >= 0 && e.a[0].i() < (int)vb->bytes.size())
                  sch.tail_class[e.a[0].i()] = (uint8_t)(e.a[1].i() & 7), n++;
              printf("inferd: whitespace classes for %zu tokens (SNAP_TAIL %s)\n", n, sch.snap_tail ? "on" : "off");
            }
            continue;
          }
          if (v.has("op") && v["op"].s != "gen") throw std::runtime_error("unknown op");
          // Typed fields (R03); ranges and token ids are checked by Scheduler::submit (Scheduler::invalid).
          Request r;
          r.id = id;
          if (!v.has("tokens")) throw std::runtime_error("tokens missing");
          for (auto& t : arr_field(v, "tokens")) r.prompt.push_back(t.i());
          if (v.has("max_tokens")) r.max_tokens = v["max_tokens"].i();
          if (v.has("temperature")) r.temperature = (float)num_field(v, "temperature", 0, 1e4);
          if (v.has("top_p")) r.top_p = (float)num_field(v, "top_p", 0, 1);
          if (v.has("top_k")) r.top_k = v["top_k"].i();
          if (v.has("spec_truncate")) r.spec_truncate = v["spec_truncate"].i() != 0;  // opt-in approximation (R03)
          if (v.has("seed")) { r.seed = (uint64_t)v["seed"].i64(); r.has_seed = true; }
          if (v.has("max_context")) r.max_context = v["max_context"].i();
          if (v.has("priority")) r.priority = std::clamp(v["priority"].i(), -10, 10);  // a bounded scale (Codex R06)
          for (auto& t : arr_field(v, "stop")) r.stop_ids.push_back(t.i());
          for (auto& t : arr_field(v, "snap_at")) r.snap_hints.push_back(t.i());
          if (v.has("gen_snap")) r.gen_snap = v["gen_snap"].i() != 0;  // decode snapshots (Scheduler::snap_gen)
          if (v.has("tail_trim")) r.tail_trim = v["tail_trim"].i() != 0;  // the reply re-renders stripped (SNAP_TAIL)
          // OpenAI / vLLM extras (src/core/logits_proc.h: processing on the host sampler, logprobs); shapes here, ranges
          // in Scheduler::invalid (the same lproc::check).
          if (std::string why = lproc::parse(v, r.proc, INT32_MAX); !why.empty()) {
            sch.emit(Event{id, {}, true, "error: bad request: " + why, (int)r.prompt.size(), 0, 0});
            continue;
          }
          if (v.has("ctx")) {  // save a context: compute, snapshot, register (no output)
            r.prefill_only = true;
            r.ctx_name = str_field(v, "ctx");
            r.ctx_pin = v.has("pin") && v["pin"].i() != 0;
            r.ctx_ssd = v.has("ssd") && v["ssd"].i() != 0;
          }
          if (v.has("session")) r.session = str_field(v, "session");
          if (v.has("no_cache")) r.no_cache = v["no_cache"].i() != 0;
          for (auto& t : arr_field(v, "mrope")) r.mrope.push_back(t.i());
          if (v.has("rope_delta")) r.rope_delta = v["rope_delta"].i();
          if (v.has("embeds")) r.embeds = base64_u16(str_field(v, "embeds", SIZE_MAX));
          if (v.has("json_schema")) {  // structured output (src/core/grammar.h); a schema needs the "vocab" op first
            if (!gram::vocab()) {
              sch.emit(Event{id, {}, true, "error: json_schema needs the vocab op first", (int)r.prompt.size(), 0, 0});
              continue;
            }
            if (!msg.grammar) {
              sch.emit(Event{id, {}, true, "error: json_schema: " + msg.grammar_err, (int)r.prompt.size(), 0, 0});
              continue;
            }
            const auto& g = msg.grammar;
            const int think_end = v.has("think_end") ? v["think_end"].i() : -1;
            if (think_end < -1 || think_end >= mi.vocab) throw std::runtime_error("think_end out of range");
            r.grammar = std::make_shared<gram::Matcher>(g, think_end);
            if (!g->loose.empty() && knob::raw(KN::INFERD_DEBUG)) {
              fprintf(stderr, "id%llu json_schema: not enforced:", (unsigned long long)id);
              for (auto& l : g->loose) fprintf(stderr, " [%s]", l.c_str());
              fprintf(stderr, "\n");
            }
          }
          sch.submit(std::move(r));
        } catch (std::exception& ex) {
          uint64_t eid = 0;
          try { eid = (uint64_t)msg.v["id"].i64(); } catch (...) {}
          fprintf(stderr, "bad request id%llu: %s\n", (unsigned long long)eid, ex.what());
          std::string why = "error: bad request: " + plain(ex.what(), 140);  // plain text, as for json_schema errors
          if (eid && msg.v["op"].s != "cancel" && msg.v["op"].s != "vocab") sch.emit(Event{eid, {}, true, why, 0, 0, 0});
        }
        if (!gone && !flush_out(fd, out, out_off)) gone = true;  // events go out around each step, never blocking it (R02)
        if (!gone) {
          @autoreleasepool { sch.step(); }
          if (!flush_out(fd, out, out_off)) gone = true;
          const auto now = std::chrono::steady_clock::now();
          if (out.empty() || out_sent != seen_sent) out_progress = now, seen_sent = out_sent;
          if (!gone && !out.empty() &&
              (out.size() - out_off > max_out || std::chrono::duration<double>(now - out_progress).count() > out_stall)) {
            fprintf(stderr, "inferd: client is not reading its events (%.1f MiB queued): dropping it, its requests cancelled\n",
                    (out.size() - out_off) / 1048576.0);
            gone = true;
          }
        }
        if (gone) {
          shutdown(fd, SHUT_RDWR);  // the reader returns; nothing more is written to this client
          sch.drain();  // nothing in flight while slots and blocks are freed
          while (!sch.running.empty()) sch.finish(sch.running.size() - 1, "cancelled");
          sch.waiting.clear();
          break;
        }
      }
      rd.join();
      close(fd);
}
}  // namespace legacy

// ---- the stub model and the lockstep gate ----
constexpr int V = 512;  // vocabulary: ids 0 and V - 1 are special (vocab op), the model predicts 1 .. V - 2
static int predict(int t, int p, std::string& err) {
  if (t < 0 || t >= V) err = "row token out of range";
  return 1 + (int)(((unsigned)t * 131u + (unsigned)p * 7919u) % (V - 2));
}
// The greedy reply of a prompt (what the stub generates): the stop ids below are taken from it.
static std::vector<int> greedy(const std::vector<int>& prompt, int n) {
  std::vector<int> o;
  std::string e;
  int t = prompt.back(), p = (int)prompt.size() - 1;
  for (int i = 0; i < n; i++) o.push_back(t = predict(t, p++, e));
  return o;
}

struct Gate {
  std::mutex mu;
  long steps = 0, allowed = 0;  // model steps begun; the step numbered `steps` runs once allowed >= steps
  bool open = false;            // free-running (after the client has gone)
  std::string trace;            // the Scheduler at every model step
  Scheduler* sch = nullptr;
  std::condition_variable cv;
  void at_batch() {
    std::unique_lock<std::mutex> l(mu);
    steps++;
    trace += "step " + std::to_string(steps) + ": running";
    for (auto& r : sch->running)
      trace += " " + std::to_string(r.req.id) + ":" + std::to_string(r.computed) + "/" + std::to_string(r.generated);
    trace += " | waiting";
    for (auto& w : sch->waiting) trace += " " + std::to_string(w.req.id);
    trace += " | free blocks " + std::to_string(sch->n_free) + ", preempted " + std::to_string(sch->stat_preempted) + "\n";
    cv.wait(l, [&] { return open || allowed >= steps; });
  }
  bool parked() { std::lock_guard<std::mutex> l(mu); return !open && steps > allowed; }
  void release() { std::lock_guard<std::mutex> l(mu); allowed = steps; cv.notify_all(); }
  void free_run() { std::lock_guard<std::mutex> l(mu); open = true; cv.notify_all(); }
};

// What the driver needs from a side: serve one client; lines its reader queued since mark(); whether it saw the end.
struct Side {
  const char* name;
  std::function<void(int fd, size_t max_line, size_t max_inbox)> serve;
  std::function<void()> begin;  // a new client
  std::function<void()> mark;
  std::function<size_t()> queued;
  std::function<bool()> eof_seen;
};

struct Client {
  int fd;
  std::thread rd;
  std::mutex mu;
  std::string got;
  explicit Client(int fd_) : fd(fd_) {
    rd = std::thread([this] {
      char b[65536];
      for (;;) {
        const ssize_t n = read(fd, b, sizeof b);
        if (n <= 0) break;
        std::lock_guard<std::mutex> l(mu);
        got.append(b, (size_t)n);
      }
    });
  }
  ~Client() { finish(); close(fd); }
  std::string finish() {  // reads to the end of the server's output
    if (rd.joinable()) rd.join();
    return got;
  }
  void send(const std::string& s) {
    for (size_t o = 0; o < s.size();) {
      const ssize_t n = write(fd, s.data() + o, s.size() - o);
      if (n <= 0) return;
      o += (size_t)n;
    }
  }
  bool has(const std::string& needle) { std::lock_guard<std::mutex> l(mu); return got.find(needle) != std::string::npos; }
  std::string text() { std::lock_guard<std::mutex> l(mu); return got; }
};

// Polls a condition the driver owns (1 ms), 20 s at most.
static bool wait_for(const std::function<bool()>& pred, const char* what) {
  for (int i = 0; i < 20000; i++) {
    if (pred()) return true;
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  CHECK(false, "timed out waiting for %s", what);
  return false;
}

// One client connection under the driver.
struct Conn1 {
  Side& side;
  Gate& g;
  int sv[2];
  std::unique_ptr<Client> c;
  std::thread srv;
  std::atomic<bool> served{false};
  Conn1(Side& s, Gate& g_, size_t max_line, size_t max_inbox) : side(s), g(g_) {
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    c = std::make_unique<Client>(sv[1]);
    side.begin();
    side.mark();
    srv = std::thread([this, max_line, max_inbox] { side.serve(sv[0], max_line, max_inbox); served = true; });
  }
  static std::string lines(const std::vector<std::string>& ls) {
    std::string o;
    for (auto& l : ls) o += l + "\n";
    return o;
  }
  static size_t count(const std::vector<std::string>& ls) {
    size_t n = 0;
    for (auto& l : ls) n += !l.empty();
    return n;
  }
  // Engine idle: one line (or several, at most one making work, last); then wait for `until` in the client's bytes, or
  // (until empty) for the step its work parks at.
  void idle(const std::vector<std::string>& ls, const std::string& until = "") {
    side.mark();
    c->send(lines(ls));
    if (until.empty()) wait_for([&] { return g.parked(); }, "the first step of new work");
    else wait_for([&] { return c->has(until); }, until.c_str());
  }
  // A step is parked: send lines, wait until the reader queued every one, so they are all taken after this step.
  void parked(const std::vector<std::string>& ls) {
    CHECK(g.parked(), "%s: lines sent while no step is parked", side.name);
    side.mark();
    c->send(lines(ls));
    const size_t n = count(ls);
    wait_for([&] { return side.queued() >= n; }, "the reader to queue the lines");
  }
  // Let steps run one at a time until `until` is in the client's bytes (or n steps when until is empty); the engine is
  // then parked again, or idle when its work ended.
  void steps(const std::vector<std::string>& until, int n = 1 << 30) {
    auto seen = [&] {
      if (until.empty()) return false;
      for (auto& u : until) if (!c->has(u)) return false;
      return true;
    };
    for (int k = 0; k < n; k++) {
      if (seen()) return;
      if (!g.parked() && !wait_for([&] { return g.parked() || seen(); }, "a step")) return;
      if (seen()) return;
      g.release();
      if (!wait_for([&] { return g.parked() || seen(); }, "the next step or the awaited lines")) return;
    }
  }
  // The client ends its input (with lines, possibly while a step is parked): the side must see the end before the step
  // goes on; then every step runs free and the server returns.
  std::string end(const std::vector<std::string>& ls = {}) {
    side.mark();
    c->send(lines(ls));
    shutdown(sv[1], SHUT_WR);
    const size_t n = count(ls);
    wait_for([&] { return side.queued() >= n && side.eof_seen(); }, "the end of input");
    g.free_run();
    wait_for([&] { return served.load(); }, "the server to return");
    srv.join();
    const std::string got = c->finish();
    c.reset();
    std::lock_guard<std::mutex> l(g.mu);
    g.open = false, g.allowed = g.steps;
    return got;
  }
  // The client sends a line that ends the reading (no recoverable id), as end() otherwise.
  std::string dropped(const std::vector<std::string>& ls) {
    side.mark();
    c->send(lines(ls));
    wait_for([&] { return side.queued() >= count(ls) - 1 && side.eof_seen(); }, "the reader to stop");
    g.free_run();
    wait_for([&] { return served.load(); }, "the server to return");
    srv.join();
    shutdown(sv[1], SHUT_WR);
    const std::string got = c->finish();
    c.reset();
    std::lock_guard<std::mutex> l(g.mu);
    g.open = false, g.allowed = g.steps;
    return got;
  }
};

// ---- the request script ----
static std::string arr(const std::vector<int>& v) {
  std::string o = "[";
  for (size_t i = 0; i < v.size(); i++) o += (i ? "," : "") + std::to_string(v[i]);
  return o + "]";
}
static std::vector<int> prompt(int key, int n) {
  std::vector<int> v;
  for (int i = 0; i < n; i++) v.push_back(1 + (int)(((unsigned)key * 7919u + (unsigned)i * 131u) % (V - 2)));
  return v;
}
// A gen line as the front end writes it: the id last.
static std::string gen(int id, const std::vector<int>& p, int max_tokens, const std::string& extra = "") {
  return "{\"op\":\"gen\",\"tokens\":" + arr(p) + ",\"max_tokens\":" + std::to_string(max_tokens) + extra + ",\"id\":" + std::to_string(id) + "}";
}
static std::string op(const char* o, int id, const std::string& extra = "") {
  return std::string("{\"op\":\"") + o + "\"" + extra + ",\"id\":" + std::to_string(id) + "}";
}
static std::string done(int id) { return "{\"id\":" + std::to_string(id) + ",\"done\""; }
static std::string vocab_line() {  // token bytes for structured output (ids 0 and V - 1 special)
  static const char* pieces[] = {"{", "}", "\"", "a", ":", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", " ", ",", "b", "c", "true", "false", "null", "[", "]"};
  std::string o = "{\"op\":\"vocab\",\"hex\":[";
  for (int i = 0; i < V; i++) {
    std::string hex;
    for (const char* q = pieces[i % 24]; *q; q++) { char b[4]; snprintf(b, sizeof b, "%02x", (unsigned char)*q); hex += b; }
    o += (i ? ",\"" : "\"") + hex + "\"";
  }
  return o + "],\"special\":[0," + std::to_string(V - 1) + "]}";
}

struct Result {
  std::vector<std::string> out;  // the bytes each client received
  std::string trace, state;
  long budget_waits = 0;
};

// One side, one fresh Scheduler on the stub, four clients.
static Scheduler* g_sch = nullptr;  // the run's Scheduler (both sides serve it)
static Result run(Side& side, Gate& g) {
  setenv("ADMIT_RESERVE", "32", 1);
  gram::vocab() = nullptr;
  StubModel m(/*slots=*/12, /*blocks=*/32, /*max_seqs=*/4, V, predict);
  StubBackend be;
  Scheduler sch(m, be, /*max_running=*/4, /*step_tokens=*/64);
  sch.ctx_limit = 4096;
  g.sch = &sch, g.steps = g.allowed = 0, g.open = false, g.trace.clear();
  long budget_waits = 0;
  m.on_batch = [&] {
    if ((int)sch.running.size() < 4 && !sch.waiting.empty()) budget_waits++;  // waiting with a free place: the KV budget
    g.at_batch();
  };
  g_sch = &sch;
  Result R;
  const size_t big = 64u << 20;
  {  // 1: ops, refusals, many requests, cancels, contexts and sessions, a prefix-cache follow-up; a clean end of input
    Conn1 c(side, g, 16u << 10, big);
    const std::vector<int> p10 = prompt(10, 100), g10 = greedy(p10, 40), p12 = prompt(12, 500), g12 = greedy(p12, 200);
    std::vector<int> p40 = p12;  // a follow-up of id 12: its prompt, 100 tokens of its reply, new tokens
    p40.insert(p40.end(), g12.begin(), g12.begin() + 100);
    for (int t : prompt(40, 30)) p40.push_back(t);
    std::string big_line = "{\"op\":\"gen\",\"tokens\":[";
    while (big_line.size() < (20u << 10)) big_line += "1,";
    big_line += "1],\"max_tokens\":4,\"id\":17}";
    const std::string schema = ",\"json_schema\":{\"type\":\"object\",\"properties\":{\"a\":{\"type\":\"integer\"}},\"required\":[\"a\"]}";
    c.idle({gen(5, prompt(5, 20), 8, schema), vocab_line(), op("stats", 1)}, done(1));
    c.idle({gen(10, p10, 40, ",\"stop\":[" + std::to_string(g10[25]) + "],\"gen_snap\":1,\"snap_at\":[64]")});
    c.parked({gen(11, prompt(11, 300), 200), gen(12, p12, 200, ",\"priority\":-1,\"gen_snap\":1"),
              gen(13, prompt(13, 60), 30, ",\"temperature\":0.8,\"top_p\":0.9,\"top_k\":40,\"seed\":7,\"logprobs\":3"),
              gen(14, prompt(14, 400), 100), op("stats", 2), "{\"op\":\"gen\",\"tokens\":[1,2,\"x\"],\"id\":15}",
              "{\"op\":\"gen\",\"tokens\":[1,2,\"id\":16}", big_line, op("frob", 18), op("gen", 19),
              gen(20, prompt(20, 30), 12, schema), gen(21, prompt(21, 40), 16, ",\"presence_penalty\":0.5,\"min_tokens\":3,\"logit_bias\":[[7,2.5]]"),
              gen(22, prompt(22, 50), 8, ",\"max_context\":40"), gen(23, {1, 2, V + 5}, 8), gen(24, prompt(24, 64), 0, ",\"ctx\":\"sys\",\"pin\":1"),
              gen(25, prompt(25, 64), 0, ",\"ctx\":\"sys2\",\"ssd\":1"), gen(26, prompt(26, 10), 4, ",\"json_schema\":{\"type\":\"nope\"}"),
              gen(27, prompt(27, 90), 24, ",\"session\":\"agentA\",\"gen_snap\":1")});
    c.steps({}, 6);
    c.parked({op("cancel", 11), op("cancel", 14), op("cancel", 999)});
    c.steps({}, 4);
    c.parked({op("ctx_offload", 30, ",\"ctx\":\"sys\""), op("session_offload", 31, ",\"session\":\"agentA\""), op("stats", 32)});
    c.steps({done(10), done(12), done(13), done(20), done(21), done(24), done(27)});
    c.idle({gen(40, p40, 24)});
    c.steps({done(40)});
    c.idle({op("ctx_drop", 33, ",\"ctx\":\"sys\""), op("session_drop", 34, ",\"session\":\"agentA\"")}, done(34));
    c.idle({op("stats", 41)}, done(41));
    R.out.push_back(c.end());
  }
  {  // 2: an overloaded inbox, the KV pool running dry (preemption), then a disconnect mid-stream
    Conn1 c(side, g, 16u << 10, 64u << 10);
    c.idle({gen(100, prompt(100, 200), 300)});
    c.parked({gen(101, prompt(101, 200), 300), gen(102, prompt(102, 200), 300), gen(103, prompt(103, 200), 300), gen(104, prompt(104, 20), 300)});
    c.steps({}, 160);
    R.out.push_back(c.end());
  }
  {  // 3: a request that arrives with the end of input
    Conn1 c(side, g, 16u << 10, big);
    c.idle({gen(200, prompt(200, 80), 50)});
    c.steps({}, 2);
    R.out.push_back(c.end({gen(201, prompt(201, 40), 20)}));
  }
  {  // 4: an unparseable line with no recoverable id ends the reading (the client is dropped)
    Conn1 c(side, g, 16u << 10, big);
    c.idle({gen(300, prompt(300, 60), 40)});
    c.steps({}, 1);
    R.out.push_back(c.dropped({op("stats", 301), "{garbage"}));
  }
  R.trace = g.trace;
  R.budget_waits = budget_waits;
  R.state = sch.stats_json() + "\nnodes " + std::to_string(sch.cache.nodes.size()) + " snapshots " + std::to_string(sch.snapshot_count) +
            " running " + std::to_string(sch.running.size()) + " waiting " + std::to_string(sch.waiting.size()) + " model " + m.err + "\n";
  sch.emit = [](const Event&) {};
  m.on_batch = nullptr;
  return R;
}

// ---- the two sides ----
static Side legacy_side() {
  Side s;
  s.name = "249ba8e loop";
  s.serve = [](int fd, size_t max_line, size_t max_inbox) {
    legacy::max_line = max_line, legacy::max_inbox = max_inbox;
    legacy::serve_client(*g_sch, g_sch->mi, fd, 64u << 20, 30.0);
  };
  s.begin = [] { std::lock_guard<std::mutex> l(legacy::mu); legacy::client_gone = false; };  // as serve_client starts
  s.mark = [] {};  // the inbox is empty while a step is parked (taken before it) and while the loop idles
  s.queued = [] { std::lock_guard<std::mutex> l(legacy::mu); return legacy::inbox.size(); };
  s.eof_seen = [] { std::lock_guard<std::mutex> l(legacy::mu); return legacy::client_gone; };
  return s;
}
struct NewSide {
  std::mutex sch_mu;
  std::atomic<bool> stopping{false};
  std::mutex tmu;
  size_t taps = 0, base = 0;
  bool eof = false;
  int mutant = 0;  // 1: stop_at_eof off (one more round after the end of input); 2: the disconnect keeps the waiting line
  Side side() {
    Side s;
    s.name = mutant == 1 ? "mutant: stop_at_eof off" : mutant == 2 ? "mutant: gone keeps waiting" : "S7d SchedulerEngine";
    s.serve = [this](int fd, size_t max_line, size_t max_inbox) {
      srv::Engine eng = sched_srv::engine(*g_sch, V, sch_mu, stopping, max_line, max_inbox);
      eng.bounds.tap = [this](bool at_eof) {
        std::lock_guard<std::mutex> l(tmu);
        if (at_eof) eof = true;
        else taps++;
      };
      if (mutant == 1) eng.stop_at_eof = false;
      if (mutant == 2)
        eng.gone = [] {
          g_sch->drain();
          while (!g_sch->running.empty()) g_sch->finish(g_sch->running.size() - 1, "cancelled");
        };
      sched_srv::serve_client(eng, *g_sch, fd, 64u << 20, 30.0);
    };
    s.begin = [this] { std::lock_guard<std::mutex> l(tmu); eof = false; };
    s.mark = [this] { std::lock_guard<std::mutex> l(tmu); base = taps; };
    s.queued = [this] { std::lock_guard<std::mutex> l(tmu); return taps - base; };
    s.eof_seen = [this] { std::lock_guard<std::mutex> l(tmu); return eof; };
    return s;
  }
};

static bool same(const Result& a, const Result& b, const char* an, const char* bn, bool report = true) {
  bool ok = a.out == b.out && a.trace == b.trace && a.state == b.state;
  if (!ok && report) {
    for (size_t i = 0; i < std::min(a.out.size(), b.out.size()); i++)
      if (a.out[i] != b.out[i]) {
        size_t k = 0;
        while (k < a.out[i].size() && k < b.out[i].size() && a.out[i][k] == b.out[i][k]) k++;
        printf("  client %zu differs at byte %zu (%zu vs %zu bytes):\n    %s: %.160s\n    %s: %.160s\n", i + 1, k, a.out[i].size(),
               b.out[i].size(), an, a.out[i].c_str() + std::min(k, a.out[i].size()), bn, b.out[i].c_str() + std::min(k, b.out[i].size()));
      }
    if (a.trace != b.trace) printf("  step traces differ (%zu vs %zu bytes)\n", a.trace.size(), b.trace.size());
    if (a.state != b.state) printf("  final state differs:\n%s%s", a.state.c_str(), b.state.c_str());
  }
  return ok;
}

int main() {
  signal(SIGPIPE, SIG_IGN);
  for (const char* k : {"ADMIT_RESERVE", "INFERD_DEBUG", "SPILL_DIR", "SNAP_GEN", "SPEC_SAMPLE"}) unsetenv(k);
  Gate g;
  Side old_side = legacy_side();
  NewSide ns;
  Side new_side = ns.side();
  // Both loops log refused lines to stderr ("bad request id15: ..."): quiet while the sides run (the checks print to stdout).
  fflush(stderr);
  const int err_fd = dup(2), null_fd = open("/dev/null", O_WRONLY);
  dup2(null_fd, 2);
  const Result o1 = run(old_side, g), n1 = run(new_side, g), o2 = run(old_side, g), n2 = run(new_side, g);
  CHECK(same(o1, o2, "old", "old again"), "the 249ba8e loop is not deterministic under the lockstep driver");
  CHECK(same(n1, n2, "new", "new again"), "the SchedulerEngine is not deterministic under the lockstep driver");
  CHECK(same(o1, n1, "249ba8e", "S7d"), "S7d's SchedulerEngine differs from 249ba8e's loop");
#ifdef SCHEDLOOP_DUMP
  { FILE* f = fopen(SCHEDLOOP_DUMP "/trace.txt", "w"); fputs(n1.trace.c_str(), f); fclose(f);
    for (size_t i = 0; i < n1.out.size(); i++) { std::string p = std::string(SCHEDLOOP_DUMP) + "/out" + std::to_string(i + 1) + ".txt"; f = fopen(p.c_str(), "w"); fputs(n1.out[i].c_str(), f); fclose(f); } }
#endif
  // The script covers what it claims (on the new side; the old side is equal).
  const std::string& a = n1.out[0];
  size_t lines = 0, tokens = 0;
  for (auto& o : n1.out)
    for (size_t i = 0; (i = o.find('\n', i)) != std::string::npos; i++) lines++;
  for (auto& o : n1.out)
    for (size_t i = 0; (i = o.find("\"t\":[", i)) != std::string::npos; i++) tokens++;
  struct { const char* what; const char* needle; int client; } want[] = {
      {"a stop", "\"done\":\"stop\"", 0}, {"a length", "\"done\":\"length\"", 0}, {"a cancel", "\"done\":\"cancelled\"", 0},
      {"logprobs", "\"lp\":[", 0}, {"stats", "\"stats\":{", 0}, {"a saved context", "\"ctx\":{", 0},
      {"no vocabulary", "json_schema needs the vocab op first", 0}, {"a bad schema", "error: json_schema: ", 0},
      {"an oversized line", "exceeds INFERD_MAX_LINE_MIB", 0}, {"an unknown op", "unknown op", 0},
      {"max_context", "prompt exceeds max_context", 0}, {"a bad field", "{\"id\":15,\"done\":\"error: bad request", 0},
      {"an unparseable line", "{\"id\":16,\"done\":\"error: bad request", 0}, {"an overloaded inbox", "error: overloaded", 1}};
  for (auto& w : want) CHECK(n1.out[w.client].find(w.needle) != std::string::npos, "the script did not produce %s (%s)", w.what, w.needle);
  // vLLM's completion_tokens (S9): every done line's "c" is its id's token events, plus the stop token when one ended it.
  int c_lines = 0, c_stops = 0, c_bad = 0;
  for (auto& o : n1.out) {
    std::map<uint64_t, int> ev;
    for (size_t i = 0, j; (j = o.find('\n', i)) != std::string::npos; i = j + 1) {
      json::Value v;
      try { v = json::parse(o.substr(i, j - i)); } catch (...) { continue; }
      const uint64_t id = (uint64_t)v["id"].n;
      if (v.has("t")) ev[id] += (int)v["t"].a.size();
      if (!v.has("done") || !v.has("c")) continue;
      const int stop = v.has("stop_tok") ? 1 : 0;
      c_lines++, c_stops += stop;
      if ((int)v["c"].n != ev[id] + stop) {
        c_bad++;
        fprintf(stdout, "schedloop_test: id %llu: c=%d after %d token events%s\n", (unsigned long long)id, (int)v["c"].n,
                ev[id], stop ? " and a stop token" : "");
      }
    }
  }
  CHECK(c_bad == 0 && c_stops > 0, "done lines whose c is not token events + stop token: %d of %d (%d stops)", c_bad, c_lines, c_stops);
  const size_t f40 = a.find(done(40));
  CHECK(f40 != std::string::npos && a.find("\"cached\":0", f40) != a.find("\"cached\"", f40), "the follow-up did not resume from the prefix cache");
  CHECK(n1.state.find("\"preempted\":0,") == std::string::npos, "no preemption: %s", n1.state.c_str());
  CHECK(n1.budget_waits > 0, "no request waited for the KV budget with a running place free");
  CHECK(n1.out[1].find(done(100)) == std::string::npos, "client 2 should end mid-stream (id 100 has a done line)");
  CHECK(n1.out[2].find("\"id\":201,") == std::string::npos, "client 3: the request that came with the end of input was answered");
  // Mutants must show: srv::serve running one more round after the end of input (stop_at_eof off), and a disconnect
  // that leaves the Scheduler's waiting line in place.
  std::string caught;
  for (int k : {1, 2}) {
    NewSide mns;
    mns.mutant = k;
    Side mut_side = mns.side();
    const Result mu = run(mut_side, g);
    const bool diff = !same(o1, mu, "", "", false);
    CHECK(diff, "%s went unnoticed", mut_side.name);
    caught += std::string(caught.empty() ? "" : ", ") + mut_side.name + (diff ? " caught" : " MISSED");
  }
  fflush(stderr);
  dup2(err_fd, 2);
  close(null_fd), close(err_fd);
  printf("schedloop: 4 clients, %zu event lines (%zu token events), %ld model steps, preempted %s, %ld budget waits; %s\n", lines,
         tokens, (long)std::count(n1.trace.begin(), n1.trace.end(), '\n'),
         n1.state.substr(n1.state.find("\"preempted\":") + 12, n1.state.find(',', n1.state.find("\"preempted\":")) - n1.state.find("\"preempted\":") - 12).c_str(),
         n1.budget_waits, caught.c_str());
  printf("%s: %d/%d checks passed\n", fails ? "FAILED" : "schedloop_test: ok", total - fails, total);
  return fails ? 1 : 0;
}
