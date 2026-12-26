// The engine socket protocol shared by the servers (tools/server.mm, ds_server, ink_server; hy4_server and
// glm5f_server until v0.7.2): listening, line splitting, request lines (id, op, control ops, the common "gen" fields), token / stop /
// length decisions, and the token, done, cancelled and error event lines. Host-only (no Metal).
//
// Phase D slice 2, step S1 (results/server-loop-2026-11-28): one module, same bytes. Each per-model server reads its
// requests through its own `Dialect`, which reproduces what that server wrote before, quirks included (the README's
// section 1.3 lists them; each is fixed later as its own protocol change). tools/srvproto_test.cc checks every dialect
// against tools/testdata/srvproto_golden.txt, recorded from verbatim copies of the old server code.
// The target (core::ServerLoop over a narrow per-model interface) is described in the same README.
#pragma once
#include "fast_pick.h"
#include <fcntl.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <poll.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <deque>
#include <functional>
#include <memory>
#include <mutex>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include "json.h"
#include "logits_proc.h"
#include "protocol.h"

namespace srv {

// ---- listening and lines ----------------------------------------------------------------------------------------

// A Unix socket listening at `path` (an old socket file is removed first); chmod 0600 when `owner_only`. -1 on failure
// (after perror(tag)).
inline int listen_unix(const char* path, int backlog, bool owner_only, const char* tag = "socket") {
  unlink(path);
  int ls = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, path, sizeof addr.sun_path - 1);
  if (bind(ls, (sockaddr*)&addr, sizeof addr) || listen(ls, backlog)) { perror(tag); return -1; }
  if (owner_only) chmod(path, 0600);
  return ls;
}

// send() flags for event writes. macOS sets SO_NOSIGPIPE on the socket (srv::Conn); Linux has no such option, so a
// write after the client closed raised SIGPIPE and ended the process (the Spark's nc_server, which links this core;
// srvloop_test on Linux, 19 Dec 2026). Linux passes MSG_NOSIGNAL instead; where SO_NOSIGPIPE exists nothing changes.
#if defined(MSG_NOSIGNAL) && !defined(SO_NOSIGPIPE)
constexpr int kSendFlags = MSG_NOSIGNAL;
#else
constexpr int kSendFlags = 0;
#endif

// One event line on a blocking socket (the per-model servers' writer: retries EINTR / EAGAIN; a closed client ends it).
inline void send_line(int fd, const std::string& s) {
  std::string out = s + "\n";
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, kSendFlags);
    if (n < 0) { if (errno == EINTR || errno == EAGAIN) { poll(nullptr, 0, 1); continue; } return; }
    off += (size_t)n;
  }
}

// Every complete line in buf, in order (taken out of buf; empty lines skipped). f(line) returns false to stop.
template <class F>
inline void for_lines(std::string& buf, F f) {
  for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) {
    std::string line = buf.substr(0, nl);
    buf.erase(0, nl + 1);
    if (line.empty()) continue;
    if (!f(line)) break;
  }
}

// The reader every server's input thread runs (S2; tools/server.mm's R02 reader, generalised): reads fd until EOF or
// an error and splits it into lines. A line longer than max_line bytes is discarded as it streams in (its last 64
// bytes kept: on_oversize(tail) answers it, from the id the front end writes last); every other line, empty ones
// included, goes to on_line, which returns false to stop reading (the client is dropped). on_batch() runs after each
// read's bytes are split (servers that hand lines over per read deliver them there). The socket may be non-blocking:
// EAGAIN / EINTR wait in poll.
template <class OnLine, class OnOversize, class OnBatch>
inline void read_lines(int fd, size_t max_line, OnLine&& on_line, OnOversize&& on_oversize, OnBatch&& on_batch) {
  std::string buf, tail;
  bool skipping = false;  // discarding an oversized line; tail keeps its last bytes (the id)
  char tmp[65536];
  for (;;) {
    ssize_t n = read(fd, tmp, sizeof tmp);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      pollfd p{fd, POLLIN, 0};
      poll(&p, 1, -1);
      continue;
    }
    if (n <= 0) return;
    for (size_t i = 0; i < (size_t)n;) {
      const char* nl = (const char*)memchr(tmp + i, '\n', n - i);
      const size_t end = nl ? nl - tmp : (size_t)n;
      if (!skipping && buf.size() + (end - i) > max_line) {
        skipping = true;
        tail = buf.substr(buf.size() > 64 ? buf.size() - 64 : 0);
        std::string().swap(buf);
      }
      if (skipping) {
        tail.append(tmp + i, end - i);
        if (tail.size() > 64) tail.erase(0, tail.size() - 64);
      } else {
        buf.append(tmp + i, end - i);
      }
      i = end;
      if (!nl) break;
      i++;
      if (skipping) {
        on_oversize(tail);
        skipping = false;
        tail.clear();
      } else {
        const bool ok = on_line(buf);
        buf.clear();
        if (!ok) return;
      }
    }
    on_batch();
  }
}

// Event output (R02, tools/server.mm's): the GPU loop never blocks on the client. Events queue in `out` and go out on
// the non-blocking socket (O_NONBLOCK: MSG_DONTWAIT alone still blocked in sendto on macOS AF_UNIX while the reader sat
// in read) around every step. Returns false when the client is gone; `sent` counts the bytes the client has taken.
inline bool flush_out(int fd, std::string& out, size_t& off, uint64_t& sent) {
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, kSendFlags);
    if (n > 0) { off += (size_t)n; sent += (uint64_t)n; continue; }
    if (n < 0 && errno == EINTR) continue;
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) break;
    return false;
  }
  if (off == out.size()) out.clear(), off = 0;
  else if (off > (1u << 20)) out.erase(0, off), off = 0;
  return true;
}

// One client's event queue (S2: the per-model servers take server.mm's output path). push() queues a line (its newline
// added); flush() sends what the socket takes without blocking; stalled() says when to drop the client: more than
// max_bytes (INFERD_OUT_MIB) waiting, or nothing taken for stall_s (INFERD_OUT_STALL_S) while events wait.
struct OutQueue {
  std::string out;
  size_t off = 0;
  uint64_t sent = 0, seen = 0;
  std::chrono::steady_clock::time_point progress = std::chrono::steady_clock::now();
  void push(const std::string& line) { out += line; out += '\n'; }
  void write(const std::string& lines) { out += lines; }  // complete lines, newlines included
  bool pending() const { return !out.empty(); }
  size_t waiting() const { return out.size() - off; }
  bool flush(int fd) { return flush_out(fd, out, off, sent); }
  bool stalled(size_t max_bytes, double stall_s) {
    const auto now = std::chrono::steady_clock::now();
    if (out.empty() || sent != seen) progress = now, seen = sent;
    return !out.empty() && (out.size() - off > max_bytes ||
                            std::chrono::duration<double>(now - progress).count() > stall_s);
  }
};

// One input line as the request loop takes it (S7: server.mm's Msg, generalised). Without a prep hook only `text` is
// set. With one (server.mm), the hook parses the line on the reader thread (`v`, and `pre` for the engine's own work: a
// compiled JSON schema) and says what it costs against the inbox (`bytes`), whether it is a "gen" (`gen`: the only
// kind a full inbox refuses) and its id; a line refused on the reader thread carries `reject`, answered to `reject_id`
// (none when 0).
struct In {
  std::string text;
  json::Value v;
  std::shared_ptr<void> pre;
  size_t bytes = 0;
  bool gen = false;
  uint64_t id = 0;
  std::string reject;
  uint64_t reject_id = 0;
  double t_in = 0;  // steady_clock seconds when the reader queued it (ADMIT_GATHER_MS, INFERD_DEBUG=adm adm-arrive)
};

// Input bounds of a connection (Codex review 2026-11-03, R02; tools/server.mm's, moved here in S7). max_line: a longer
// request line is discarded as it streams in and answered from the id at its tail ("error: bad request: request line
// exceeds INFERD_MAX_LINE_MIB (N MiB)"). max_inbox: a "gen" that would overfill the lines waiting for the loop (and
// is not the only one) is answered "error: overloaded: ..." at once; cancels and control ops always pass. prep: runs
// on the reader thread for every non-empty line (false: the line cannot be answered, stop reading: the client is then
// dropped); lines are handed over one at a time. Without prep (the per-model servers) a read's lines are handed over
// together as text, empty ones included, an oversized line's refusal in its place among them; a line costs its text
// against the inbox, and only a line that would overfill it is classified (gen / id, by `classify`: srv::serve sets the
// dialect's parse_line), so the bound costs nothing until it is reached. The defaults bound nothing. Since S8 every
// server is bounded (the per-model servers by INFERD_MAX_LINE_MIB / INFERD_INBOX_MIB, srv::default_line_mib).
struct Bounds {
  const char* name = "inferd";  // stderr lines
  size_t max_line = SIZE_MAX;
  size_t max_inbox = SIZE_MAX;
  std::function<bool(const std::string&, In&)> prep;
  std::function<void(const std::string&, In&)> classify;  // text mode: set m.gen / m.id of a line that would overfill
  // tap(eof): an observer for host tests (tools/schedloop_test: lockstep with the reader). The reader calls it under the
  // inbox lock after it queued lines (false) and when the input ended (true). No server sets it.
  std::function<void(bool)> tap;
};

// INFERD_MAX_LINE_MIB's default for a server whose longest request is a max_ctx-token prompt (row_bytes per token:
// 64 for token ids; server.mm adds image rows when there is a vision tower): 16 MiB more, 64 .. 4096 MiB.
// INFERD_INBOX_MIB's default is max(512, this).
inline long long default_line_mib(long long max_ctx, double row_bytes = 64) {
  return (long long)std::clamp(max_ctx * row_bytes / (1 << 20) + 16, 64.0, 4096.0);
}

// One client (S2; S7: server.mm's input bounds): the socket made non-blocking, a reader thread (read_lines under
// Bounds) and the event queue. The loop calls flush() before it waits or steps (false: drop the client, its requests
// cancelled) and take() for the lines that arrived: it blocks only while the loop is idle, until a line or the end of
// input (with events still queued it wakes every 20 ms to flush them). take() returns false at the end of input once
// every line is taken (and says in *at_eof whether the input had ended when it took them). hangup() ends the input and
// output (the reader returns); the destructor ends the reader and closes the socket.
struct Conn {
  int fd;
  size_t max_out;
  double stall_s;
  Bounds b;
  OutQueue out;
  std::mutex mu;
  std::condition_variable cv;
  std::deque<In> lines;
  size_t inbox_bytes = 0;
  bool eof = false;
  std::thread reader;
  Conn(int fd_, size_t max_out_, double stall_s_, Bounds b_ = {})
      : fd(fd_), max_out(max_out_), stall_s(stall_s_), b(std::move(b_)) {
    fcntl(fd, F_SETFL, fcntl(fd, F_GETFL) | O_NONBLOCK);  // writes never block the GPU loop
#ifdef SO_NOSIGPIPE
    // A write after the client closed is an error here, never SIGPIPE (S5: hy4 / ink / glm5f never ignored the signal,
    // so a front end that went away while events were being written took the engine process with it).
    const int one = 1;
    setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &one, sizeof one);
#endif
    reader = std::thread([this] {
      std::vector<In> got;
      read_lines(fd, b.max_line,
                 [&](const std::string& l) {
                   if (!b.prep) { In m; m.text = l; got.push_back(std::move(m)); return true; }
                   if (l.empty()) return true;
                   In m;
                   if (!b.prep(l, m)) return false;
                   push(std::move(m));
                   return true;
                 },
                 [&](const std::string& tail) {  // an oversized line, discarded as it streamed in
                   In r;
                   r.reject = "error: bad request: request line exceeds INFERD_MAX_LINE_MIB (" + std::to_string(b.max_line >> 20) + " MiB)";
                   r.reject_id = proto::tail_id(tail);
                   fprintf(stderr, "%s: discarded an oversized request line (id%llu)\n", b.name, (unsigned long long)r.reject_id);
                   if (b.prep) push(std::move(r));
                   else got.push_back(std::move(r));  // text mode: in its place among the read's lines
                 },
                 [&] {
                   if (got.empty()) return;
                   std::lock_guard<std::mutex> lk(mu);
                   for (auto& l : got) queue(std::move(l));
                   got.clear();
                   if (b.tap) b.tap(false);
                   cv.notify_one();
                 });
      std::lock_guard<std::mutex> lk(mu);
      eof = true;
      if (b.tap) b.tap(true);
      cv.notify_one();
    });
  }
  ~Conn() {
    hangup();  // ends the reader's read
    reader.join();
    close(fd);
  }
  void hangup() { shutdown(fd, SHUT_RDWR); }
  // One line into the inbox (server.mm's push_msg), under mu: a "gen" that would overfill it is replaced by its
  // refusal. Text mode: the line costs its text; it is classified only when it would overfill the inbox.
  void queue(In m) {
    if (!b.prep) {
      m.bytes = m.text.size();
      if (m.reject.empty() && !lines.empty() && inbox_bytes + m.bytes > b.max_inbox && b.classify) b.classify(m.text, m);
    }
    if (m.reject.empty() && m.gen && !lines.empty() && inbox_bytes + m.bytes > b.max_inbox) {
      In r;
      r.reject = "error: overloaded: the engine's request inbox is full (INFERD_INBOX_MIB)";
      r.reject_id = m.id;
      m = std::move(r);
    }
    inbox_bytes += m.bytes;
    m.t_in = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
    lines.push_back(std::move(m));
  }
  void push(In m) {
    {
      std::lock_guard<std::mutex> lk(mu);
      queue(std::move(m));
      if (b.tap) b.tap(false);
    }
    cv.notify_one();
  }
  void push(const std::string& line) { out.push(line); }
  bool flush(const char* name) {
    if (!out.flush(fd)) return false;
    if (out.stalled(max_out, stall_s)) {
      fprintf(stderr, "%s: client is not reading its events (%.1f MiB queued): dropping it, its requests cancelled\n", name,
              out.waiting() / 1048576.0);
      return false;
    }
    return true;
  }
  bool take(std::deque<In>& got, bool idle, bool* at_eof = nullptr) {
    std::unique_lock<std::mutex> lk(mu);
    if (idle && !out.pending()) cv.wait(lk, [&] { return !lines.empty() || eof; });
    else if (idle) cv.wait_for(lk, std::chrono::milliseconds(20), [&] { return !lines.empty() || eof; });
    got.clear();
    got.swap(lines);
    inbox_bytes = 0;
    if (at_eof) *at_eof = eof;
    return !(got.empty() && eof);
  }
  // ADMIT_GATHER_MS: after a request woke an idle loop, keep taking the lines that follow while each arrives within
  // gap_ms of the one before (at most max_ms after the first line was queued). Requests sent together reach the engine
  // spread by the front end's per-request rendering; without this the first runs a lone step and the rest wait for it.
  void gather(std::deque<In>& got, double gap_ms, double max_ms) {
    if (got.empty()) return;
    using clk = std::chrono::steady_clock;
    const auto t0 = clk::time_point(std::chrono::duration_cast<clk::duration>(std::chrono::duration<double>(got.front().t_in)));
    const auto end = t0 + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(max_ms));
    std::unique_lock<std::mutex> lk(mu);
    for (;;) {
      auto until = std::min(end, clk::now() + std::chrono::duration_cast<clk::duration>(std::chrono::duration<double, std::milli>(gap_ms)));
      if (!cv.wait_until(lk, until, [&] { return !lines.empty() || eof; })) break;  // quiet for gap_ms, or past max_ms
      if (lines.empty()) break;  // end of input
      for (auto& l : lines) got.push_back(std::move(l));
      lines.clear();
      inbox_bytes = 0;
      if (clk::now() >= end) break;
    }
  }
};

// ---- JSON strings and server.mm's typed fields (Codex review R03) ------------------------------------------------

inline std::string jstr(const std::string& v) {
  std::string o = "\"";
  for (char c : v) {
    if (c == '"' || c == '\\') o += '\\';
    if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; continue; }
    o += c;
  }
  return o + "\"";
}

// ".n" reads a string or an object as 0 and ".s" a number as "": typed accessors throw instead.
inline double num_field(const json::Value& v, const char* k, double lo, double hi) {
  const json::Value& x = v[k];
  if (x.type != json::Value::Num || !std::isfinite(x.n) || x.n < lo || x.n > hi)
    throw std::runtime_error(std::string(k) + " must be a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return x.n;
}
inline const std::string& str_field(const json::Value& v, const char* k, size_t max = 256) {
  const json::Value& x = v[k];
  if (x.type != json::Value::Str || x.s.size() > max)
    throw std::runtime_error(std::string(k) + " must be a string of at most " + std::to_string(max) + " bytes");
  return x.s;
}
inline const std::vector<json::Value>& arr_field(const json::Value& v, const char* k) {
  static const std::vector<json::Value> none;
  if (!v.has(k)) return none;
  if (v[k].type != json::Value::Arr) throw std::runtime_error(std::string(k) + " must be an array");
  return v[k].a;
}

// Image features arrive as base64 little-endian bf16. Strict (Codex review 2026-11-03, R03): anything but the alphabet
// and trailing '=' padding, or an odd byte count, is a bad request (stray bytes used to be skipped and a trailing odd
// byte dropped, so a malformed payload still produced rows).
inline std::vector<uint16_t> base64_u16(const std::string& s) {
  static int8_t lut[256];
  static bool init = false;
  if (!init) {
    memset(lut, -1, sizeof lut);
    const char* a = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    for (int i = 0; i < 64; i++) lut[(uint8_t)a[i]] = (int8_t)i;
    init = true;
  }
  std::vector<uint8_t> out;
  out.reserve(s.size() * 3 / 4);
  uint32_t acc = 0;
  int bits = 0;
  size_t n = s.size();
  while (n && s[n - 1] == '=' && s.size() - n < 2) n--;
  for (size_t i = 0; i < n; i++) {
    const unsigned char c = s[i];
    if (lut[c] < 0) throw std::runtime_error("embeds: not base64");
    acc = (acc << 6) | lut[c];
    bits += 6;
    if (bits >= 8) { bits -= 8; out.push_back((acc >> bits) & 0xff); }
  }
  if (out.size() % 2) throw std::runtime_error("embeds: odd byte count");
  std::vector<uint16_t> r(out.size() / 2);
  if (!r.empty()) memcpy(r.data(), out.data(), r.size() * 2);  // memcpy with a null pointer is UB even at 0 bytes (UBSan, CI)
  return r;
}

// ---- server.mm's event lines (Scheduler events) ------------------------------------------------------------------

// A token event (tokens[0]; extra: ",\"lp\":[...]") or a done event (reason, counts, extra: ",\"spec\":..." ...), with
// its newline, appended to out. Built as a string: whole JSON whatever the reason's length (S3: a 384-byte snprintf
// cut reasons over ~300 bytes together with the counts).
inline void event_line(std::string& out, uint64_t id, bool done, int token, const std::string& reason, int p, int c,
                       int cached, const std::string& extra) {
  out += "{\"id\":" + std::to_string(id);
  if (!done) out += ",\"t\":[" + std::to_string(token) + "]";
  else out += ",\"done\":" + jstr(reason) + ",\"p\":" + std::to_string(p) + ",\"c\":" + std::to_string(c) +
              ",\"cached\":" + std::to_string(cached);
  out += extra;
  out += "}\n";
}
// The answer to a control op (ctx_* / session_* / stats): {"id":N,"done":"why"<extra>}
inline std::string op_done(uint64_t id, const std::string& why, const std::string& extra) {
  return "{\"id\":" + std::to_string(id) + ",\"done\":" + jstr(why) + extra + "}\n";
}

// ---- the per-model servers' request streams ----------------------------------------------------------------------

// How one per-model server reads requests and writes events (S1: today's bytes; README 1.3 for the differences).
struct Dialect {
  const char* name;            // "hy4_server", ... (error texts)
  bool ds = false;             // ds_server: strict integers (json i(), which throws), id 0 when absent, seed from
                               // lproc::fresh_seed() when absent, nested stop arrays skipped, its done line ("spec":0 always,
                               // stop_tok whenever set) and its own error texts
  bool one_unsupported = false;  // (unused since S3: one unknown-op text for every server)
  bool unsupported_yet = false;  // ink / glm5f: "... not supported by <name> yet"
  int end_rows = 0;            // the context rule: a stream ends ("length") once fed + end_rows + reserve >= capacity
                               // (fed: tokens in its cache before the newest; hy4 2, ink / glm5f 1, ds 0 = no rule)
  bool cancel_cached = true;   // the cancelled line carries the stream's cached count (hy4: 0)
  int max_tokens = 256;        // when the request has none (ds: 16)
  bool seed_exact = false;     // sampling ea7e2be: the seed through lproc::seed_of (any integer modulo 2^64; refused when
                               // not an integer), unseeded requests lproc::fresh_seed() (0.8.2): hy4 / ink / glm5f
  bool u64_id = false;         // ids printed unsigned (server.mm: an id is a uint64_t; ds prints them so too)
};
inline const Dialect kInk{"ink_server", false, false, true, 1, true, 256, true};
inline const Dialect kDs{"ds_server", true, false, false, 0, true, 16};
// tools/server.mm (S7): its requests go to the core Scheduler through its srv::Engine op hook (every line), which
// writes the Scheduler's own event lines; the loop uses the dialect only for lines nobody else answers (a line the
// reader refused: error_line, byte-equal to server.mm's event_line; srvproto_test checks it).
inline const Dialect kInferd{"inferd", false, false, false, 0, true, 256, false, true};

// A request's protocol state: the per-model servers' Req structs derive from it.
struct Stream {
  long long id = 0;
  std::vector<int> prompt, gen;  // gen: the reply's token events (a stop id is not one; "c" counts it: completion_tokens)
  int max_tokens = 256, top_k = 0, cached = 0;
  float temperature = 0.f, top_p = 1.f;
  std::vector<int> stop;         // stop ids (sorted and unique, except under ds: arrival order)
  std::mt19937_64 rng{0};
  bool cancelled = false;
  bool ended = false;            // finished (its done line sent; srv::serve, S5)
  bool requeued = false;         // handed back to the waiting line by its engine (preempted: srv::Tok::requeue, S7)
  int stop_tok = -1;             // the stop id that ended the stream
  lproc::Params proc;            // vLLM's logits processing and logprobs (src/core/logits_proc.h)
  lproc::State pst;
  std::vector<uint16_t> embeds;  // ds-vision (kDs with Engine::hidden): bf16 [image rows, hidden], one per prompt id >= V
  int embeds_skip = 0;  // lazy image rows (packimg, 0.7.9): the first embeds_skip image rows are not in `embeds`
  bool is_stop(int t) const { return std::find(stop.begin(), stop.end(), t) != stop.end(); }
};

// A request line: its id and op ("gen" when it has none).
struct Line {
  json::Value v;
  long long id = 0;
  std::string op;
  std::string bad;  // a request refused as a whole (control() answers it)
};
// false: the line does not parse (every per-model server then drops the client). An id that is not an integer is
// answered from the id at the line's tail (proto::tail_id, as server.mm), else the client is dropped (S3: ds threw out
// of the loop and ended the process; the other dialects truncated it through a double).
inline bool parse_line(const Dialect& d, const std::string& text, Line& l) {
  (void)d;
  try { l.v = json::parse(text); } catch (...) { return false; }
  l.op = l.v.has("op") ? l.v["op"].s : "gen";
  try {
    l.id = l.v.has("id") ? (long long)(uint64_t)l.v["id"].i64() : 0;
  } catch (const std::exception& e) {
    l.id = (long long)proto::tail_id(text);
    if (!l.id) return false;
    l.bad = "id: " + proto::plain(e.what());
  }
  return true;
}

inline std::string head(const Dialect& d, long long id) {
  char b[64];
  if (d.ds || d.u64_id) snprintf(b, sizeof b, "{\"id\":%llu,", (unsigned long long)id);
  else snprintf(b, sizeof b, "{\"id\":%lld,", id);
  return b;
}
inline std::string tok_line(const Dialect& d, long long id, int t, const std::string& lp) {
  return head(d, id) + "\"t\":[" + std::to_string(t) + "]" + lp + "}";
}
// A finished stream's done line (why: stop, length, error: ...). spec: drafts accepted (ink), else 0.
// c is every token the stream generated, the stop id that ended it included (S9: vLLM's completion_tokens is
// len(output.token_ids), and an EOS / stop_token_ids token is appended before its stop check and never removed; only
// the text leaves it out. server.mm's Scheduler always counted it; S3 had made ds drop it to match the other three).
// The reason is a JSON string whatever its text or length (S3: ds wrote a 256-byte snprintf, every server the reason
// unescaped). ds keeps its own shape otherwise: "spec":0 and a stop_tok whenever one ended the stream.
inline int completion_tokens(const Stream& r) { return (int)r.gen.size() + (r.stop_tok >= 0 ? 1 : 0); }
inline std::string done_line(const Dialect& d, const Stream& r, const std::string& why, int spec = 0) {
  std::string done = head(d, r.id) + "\"done\":" + jstr(why) + ",\"p\":" + std::to_string(r.prompt.size()) +
                     ",\"c\":" + std::to_string(completion_tokens(r)) + ",\"cached\":" + std::to_string(r.cached) + ",\"spec\":" +
                     std::to_string(d.ds ? 0 : spec);
  if (d.ds ? r.stop_tok >= 0 : why == "stop") done += ",\"stop_tok\":" + std::to_string(r.stop_tok);
  return done + "}";
}
inline std::string cancel_line(const Dialect& d, const Stream& r) {
  if (d.ds) return done_line(d, r, "cancelled");
  return head(d, r.id) + "\"done\":\"cancelled\",\"p\":" + std::to_string(r.prompt.size()) + ",\"c\":" +
         std::to_string(r.gen.size()) + ",\"cached\":" + std::to_string(d.cancel_cached ? r.cached : 0) + "}";
}
// A request refused before it became a stream (r: its parsed part, for ds's line).
inline std::string error_line(const Dialect& d, long long id, const std::string& why, const Stream* r = nullptr) {
  if (d.ds && r) return done_line(d, *r, why);
  return head(d, id) + "\"done\":" + jstr(why) + ",\"p\":0,\"c\":0,\"cached\":0}";
}

// The context rule (S3): true once a stream with `fed` tokens in its cache must end ("length"). reserve: rows the server
// keeps free beyond the dialect's (ink_server with DSpark: its maximum drafts). parse_gen admits exactly the requests
// this rule lets reach max_tokens (before S3 ink_server reserved 7 rows here, drafter or not, but admitted as if it
// reserved none: replies within 7 tokens of the context end stopped early).
inline bool at_context_end(const Dialect& d, int fed, int cap, int reserve = 0) {
  return d.end_rows > 0 && fed + d.end_rows + reserve >= cap;
}

// Marks every stream with this id cancelled, in each container (of pointers or unique_ptrs).
template <class... Cs>
inline void mark_cancel(long long id, Cs&... cs) {
  auto one = [id](auto& c) { for (auto& r : c) if ((long long)r->id == id) r->cancelled = true; };
  (one(cs), ...);
}

// Answers ("cancelled") and removes every cancelled stream still waiting for admission; release(p) frees one (S3:
// hy4 / ink / glm5f deleted them without a done line, so their clients waited for an answer that never came).
template <class C, class Sink, class Release>
inline void reap_waiting(const Dialect& d, C& waiting, Sink&& sink, Release&& release) {
  for (auto it = waiting.begin(); it != waiting.end();) {
    if (!(*it)->cancelled) { ++it; continue; }
    sink(cancel_line(d, **it));
    release(*it);
    it = waiting.erase(it);
  }
}

enum class Op { gen, done };  // gen: parse the request (parse_gen); done: the line is answered (or needs no answer)

// The control ops of a per-model server: cancel (marks the streams in cs), stats, vocab (ignored), unknown ops and,
// except under ds, requests for what the per-model servers do not do (contexts, structured output, images; images are
// let through to parse_gen when the engine takes image rows: control_h with hidden > 0, inkling-vision 8 Dec).
template <class Sink, class... Cs>
inline Op control_h(const Dialect& d, const Line& l, Sink&& sink, int hidden, Cs&... cs) {
  if (!l.bad.empty()) { sink(error_line(d, l.id, "error: bad request: " + l.bad)); return Op::done; }
  if (l.op == "cancel") { mark_cancel(l.id, cs...); return Op::done; }
  if (l.op == "vocab") return Op::done;
  if (l.op == "stats") { sink(head(d, l.id) + "\"done\":\"ok\",\"stats\":{}}"); return Op::done; }  // S3: ds had no key
  if (l.op != "gen") { sink(error_line(d, l.id, "error: bad request: unknown op")); return Op::done; }  // server.mm's text
  if (!d.ds && (l.v.has("ctx") || l.v.has("json_schema") || (l.v.has("embeds") && hidden <= 0))) {
    sink(error_line(d, l.id, std::string("error: not supported by ") + d.name + (d.unsupported_yet ? " yet" : "")));
    return Op::done;
  }
  return Op::gen;
}
template <class Sink, class... Cs>
inline Op control(const Dialect& d, const Line& l, Sink&& sink, Cs&... cs) { return control_h(d, l, sink, 0, cs...); }

// The common "gen" fields of a dialect into r (throws on a field it reads strictly and that does not hold its type).
inline void parse_fields(const Dialect& d, const json::Value& v, Stream& r) {
  // S3: every dialect reads integers and numbers strictly (hy4 / ink / glm5f truncated 1.5 to 1 and read "x" as 0)
  auto ival = [](const json::Value& x, const char* k) {
    try { return x.i(); } catch (const std::exception& e) { throw std::runtime_error(std::string(k) + ": " + e.what()); }
  };
  auto num = [&](const char* k) {
    if (v[k].type != json::Value::Num) throw std::runtime_error(std::string(k) + " must be a number");
    return v[k].n;
  };
  for (auto& t : v["tokens"].a) r.prompt.push_back(ival(t, "tokens"));
  if (v.has("max_tokens")) r.max_tokens = ival(v["max_tokens"], "max_tokens");
  if (v.has("temperature")) r.temperature = (float)num("temperature");
  if (v.has("top_p")) r.top_p = (float)num("top_p");
  if (v.has("top_k")) r.top_k = ival(v["top_k"], "top_k");
  if (d.ds) {
    const bool given = v.has("seed");
    const uint64_t seed = given ? (uint64_t)v["seed"].i64() : lproc::fresh_seed();
    r.rng.seed(seed);
    lproc::log_seed(d.name, (unsigned long long)r.id, seed, given);
  } else if (d.seed_exact) {  // IDEAS #114 (ea7e2be): a seed never stops a server
    uint64_t seed = 0;
    const bool given = v.has("seed");
    if (given) {
      if (const std::string bad = lproc::seed_of(v["seed"], seed); !bad.empty())
        throw std::runtime_error(bad);  // parse_gen answers "error: bad request: <bad>"
    } else {
      seed = lproc::fresh_seed();  // 0.8.2: random per server process (was lproc::default_seed(id))
    }
    r.rng.seed(seed);
    lproc::log_seed(d.name, (unsigned long long)r.id, seed, given);
  } else if (v.has("seed")) {
    r.rng.seed((uint64_t)num("seed"));
  }
  for (auto& t : v["stop"].a) r.stop.push_back(ival(t, "stop"));
  if (!d.ds) {
    std::sort(r.stop.begin(), r.stop.end());
    r.stop.erase(std::unique(r.stop.begin(), r.stop.end()), r.stop.end());
  }
}

// A "gen" line's fields into r: tokens, max_tokens, temperature, top_p, top_k, seed, stop, the logits processing
// fields (V: the vocabulary) and its state; refused (an error line to sink, false) on bad processing fields, an empty
// prompt or one that does not fit `cap` with its max_tokens. A field the dialect reads strictly (ds: integers through
// json i(), which throws) that does not hold its type refuses the request (S3: the throw left the loop and ended the
// process).
template <class Sink>
inline bool parse_gen(const Dialect& d, const Line& l, Stream& r, int V, int cap, Sink&& sink, int reserve = 0, int hidden = 0,
                      int img_v = 0) {
  const json::Value& v = l.v;
  r.id = l.id;
  r.max_tokens = d.max_tokens;
  try {
    parse_fields(d, v, r);
  } catch (const std::exception& e) {
    sink(error_line(d, r.id, "error: bad request: " + proto::plain(e.what())));
    return false;
  }
  if (d.ds && (v.has("ctx") || v.has("json_schema") || (v.has("embeds") && hidden <= 0))) {
    sink(error_line(d, r.id, std::string("error: not supported by ") + d.name + " (contexts, structured output, images)", &r));
    return false;
  }
  // ds-vision (8 Dec): image-span rows. Prompt ids in [B, B + 2^24) are image rows (content keys, frontend/vision.py),
  // each taking the next row of "embeds" (base64 bf16, `hidden` wide); text ids stay in [0, V). B = img_v when set,
  // else V (inkling-vision: Inkling's keys start at its padded vocabulary 201,024, its V is the unpadded 200,058). Only
  // when the engine set Engine::hidden (ds_server, ink_server); without it requests are parsed exactly as before.
  if (hidden > 0) {
    const int64_t B = img_v > 0 ? img_v : V;
    size_t images = 0;
    std::string bad;
    for (int t : r.prompt) {
      if (t >= 0 && t < V) continue;
      if (t < B || (int64_t)t >= B + (1 << 24)) { bad = "token id " + std::to_string(t) + " out of range"; break; }
      images++;
    }
    if (bad.empty() && v.has("embeds")) {
      try { r.embeds = base64_u16(v["embeds"].s); } catch (const std::exception& e) { bad = e.what(); }
    }
    if (bad.empty() && v.has("embeds_skip")) {
      r.embeds_skip = (int)v["embeds_skip"].i();
      if (r.embeds_skip < 0 || (size_t)r.embeds_skip > images) bad = "embeds_skip out of range";
    }
    if (bad.empty() && r.embeds.size() != (images - (size_t)r.embeds_skip) * (size_t)hidden)
      bad = "embeds hold " + std::to_string(r.embeds.size() / hidden) + (r.embeds.size() % hidden ? "+" : "") +
            " rows of hidden size for " + std::to_string(images - (size_t)r.embeds_skip) + " image tokens";
    if (!bad.empty()) {
      sink(error_line(d, r.id, "error: bad request: " + bad, &r));
      return false;
    }
  }
  // IDEAS #97: every sampling field serve.py forwards is honoured or refused, never dropped
  if (const std::string bad = lproc::parse(v, r.proc, V); !bad.empty()) {
    sink(error_line(d, r.id, "error: bad request: " + bad, &r));
    return false;
  }
  r.pst.init(r.proc, r.prompt, V);
  // the last token is sampled with prompt + max_tokens - 1 tokens fed: at_context_end must not hold before it
  if (r.prompt.empty() || (int)r.prompt.size() + r.max_tokens + std::max(d.end_rows - 1, 0) + reserve > cap) {
    sink(error_line(d, r.id, !d.ds ? "error: prompt too long for max_context"
                             : r.prompt.empty() ? "error: empty prompt" : "error: prompt plus max_tokens exceeds max_context", &r));
    return false;
  }
  return true;
}

// The per-model servers' host sampler (S4: one function; it was written four times). A request with logits processing
// or logprobs: lproc::sample_active (the core scheduler's contract). Otherwise greedy is the first index of the maximum;
// sampled requests keep each dialect's arithmetic, so the same seed draws the same tokens as before:
//   hy4 / ink / glm5f: top_k off or > 1024 -> lproc::pick (exact over the vocabulary, c88f480); top_k 1..1024 -> the
//     best min(top_k, 1024) of logits / T, softmax from their max, top_p, one uniform draw;
//   ds: the best top_k (or every id) by logit, weights exp((x - max) / T), top_p, one uniform draw.
// (Making ds take lproc::pick, and the capped path the exact one, changes sampled bits: a later, gated step.)
inline int sample(const Dialect& d, const float* lg, int V, Stream& r) {
  if (r.proc.active())
    return lproc::sample_active(lg, V, r.proc, r.pst, (int)r.gen.size(), r.stop.data(), (int)r.stop.size(), r.temperature,
                                r.top_p, r.top_k, r.rng);
  if (d.ds) {
    if (r.temperature <= 0) { int b = 0; for (int v = 1; v < V; v++) if (lg[v] > lg[b]) b = v; return b; }
    std::vector<int> idx(V);
    for (int v = 0; v < V; v++) idx[v] = v;
    const int k = r.top_k > 0 ? std::min(r.top_k, V) : V;
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(), [&](int a, int b) { return lg[a] > lg[b]; });
    std::vector<double> p(k);
    double s = 0;
    for (int i = 0; i < k; i++) { p[i] = std::exp((lg[idx[i]] - lg[idx[0]]) / r.temperature); s += p[i]; }
    double cum = 0;
    int n = k;
    for (int i = 0; i < k; i++) { cum += p[i] / s; if (cum >= r.top_p) { n = i + 1; break; } }
    double tot = 0;
    for (int i = 0; i < n; i++) tot += p[i];
    double u = std::uniform_real_distribution<double>(0, tot)(r.rng);
    for (int i = 0; i < n; i++) { u -= p[i]; if (u <= 0) return idx[i]; }
    return idx[n - 1];
  }
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return lproc::pick(lg, V, r.temperature, r.top_p, r.top_k, 0, r.rng);
  if (r.temperature <= 0.f) return fpick::argmax_first(lg, V);
  const int k = std::min(std::min(r.top_k, V), 1024);  // top_k is 1..1024 here
  static thread_local std::vector<std::pair<float, int>> c;
  fpick::top_k(lg, V, std::min(k + 1, V), c);  // the k largest and the next one, without sorting the vocabulary
  for (auto& e : c) e.first /= r.temperature;
  bool tie = false;
  for (size_t i = 1; i < c.size(); i++) tie |= !(c[i - 1].first > c[i].first);
  if (tie) {  // equal values among them: the original sort, because seeded replies depend on the order it gives ties
    c.resize(V);
    for (int i = 0; i < V; i++) c[i] = {lg[i] / r.temperature, i};
    std::partial_sort(c.begin(), c.begin() + k, c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  }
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

// A sampled token t of r: a stop id ends the stream ("stop", r.stop_tok); otherwise t joins the reply and goes out as a
// token event (with its logprobs under `row`, the logits row t came from, when the request asks and row is given), and
// max_tokens or cap_hit (the model's context rule, decided by the caller) end it ("length"). Returns "" to go on.
template <class Sink>
inline std::string take_token(const Dialect& d, Stream& r, int t, const float* row, int V, bool cap_hit, Sink&& sink) {
  if (r.is_stop(t)) { r.stop_tok = t; return "stop"; }
  r.gen.push_back(t);
  r.pst.note(r.proc, t);
  const std::string lp = r.proc.logprobs >= 0 && row
      ? lproc::logprob_json([row](int x) { return row[x]; }, V, t, r.proc.logprobs) : std::string();
  sink(tok_line(d, r.id, t, lp));
  if ((int)r.gen.size() >= r.max_tokens || cap_hit) return "length";
  return "";
}

}  // namespace srv
