// srvconn_test (host-only): srv::read_lines and srv::Conn (src/core/srv_proto.h, Phase D slice 2 step S2) against
// verbatim copies of the readers they replaced (tools/server.mm's R02 reader, ink_server's and glm5f_server's reader
// threads, hy4_server's and ds_server's inline poll readers, srvloop 39e0baa), on the same byte streams through a
// socketpair: every line, oversized-line answer and the end of input must come out the same. Then the event queue
// (srv::OutQueue) against a slow reader (every byte in order, no flush blocks), a stalled reader and a size limit. Streams: plain lines, empty lines, a line split over writes, oversized lines (with and without an
// id at their tail) under a small INFERD_MAX_LINE_MIB, a line that does not parse and has no id (server.mm drops the
// client there), a trailing partial line at EOF, 1-byte writes and one large write.
// S7: srv::Conn under server.mm's bounds (srv::Bounds: line size, inbox size, the reader-thread parse) against a
// verbatim copy of server.mm's reader, push_msg and handle_line (249ba8e), on every stream and on inbox streams.
//   build/srvconn_test
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <chrono>
#include <cstdio>
#include <deque>
#include <memory>
#include <mutex>
#include <cstring>
#include <string>
#include <thread>
#include <vector>
#include "core/json.h"
#include "core/protocol.h"
#include "core/srv_proto.h"

namespace {

using Events = std::vector<std::string>;

// ---- legacy readers (verbatim but for the sinks) ----
// tools/server.mm reader() with handle_line's drop rule: a line that does not parse and has no tail id stops reading.
Events legacy_server(int fd, size_t max_line) {
  Events ev;
  auto handle_line = [&](const std::string& line) {
    if (line.empty()) return true;
    try { json::parse(line); ev.push_back("line " + line); } catch (...) {
      if (!proto::tail_id(line)) { ev.push_back("drop"); return false; }
      ev.push_back("bad " + std::to_string(proto::tail_id(line)));
    }
    return true;
  };
  std::string buf, tail;
  bool skipping = false;
  char tmp[65536];
  for (;;) {
    ssize_t n = read(fd, tmp, sizeof tmp);
    if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR)) {
      pollfd p{fd, POLLIN, 0};
      poll(&p, 1, -1);
      continue;
    }
    if (n <= 0) break;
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
        ev.push_back("oversize " + std::to_string(proto::tail_id(tail)));
        skipping = false;
        tail.clear();
      } else {
        const bool ok = handle_line(buf);
        buf.clear();
        if (!ok) goto done;
      }
    }
  }
done:
  ev.push_back("eof");
  return ev;
}
// ink_server's reader thread: every line of a recv, then the consumer's view (empty lines skipped by the loop).
Events legacy_ink(int fd) {
  Events ev;
  std::string buf;
  char b[1 << 16];
  for (;;) {
    ssize_t n = recv(fd, b, sizeof b, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    buf.append(b, n);
    for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) { ev.push_back("line " + buf.substr(0, nl)); buf.erase(0, nl + 1); }
  }
  ev.push_back("eof");
  return ev;
}
// glm5f_server's reader thread (raw bytes) and its loop's split (srv::for_lines: empty lines skipped).
Events legacy_glm(int fd) {
  Events ev;
  std::string shared;
  char b[1 << 16];
  for (;;) {
    const ssize_t n = recv(fd, b, sizeof b, 0);
    if (n < 0 && errno == EINTR) continue;
    if (n <= 0) break;
    shared.append(b, (size_t)n);
  }
  srv::for_lines(shared, [&](const std::string& l) { ev.push_back("line " + l); return true; });
  ev.push_back("eof");
  return ev;
}

// hy4_server's inline reader (srvloop 39e0baa): drain everything readable, 20 ms waits mid-line, then the loop's split
// (srv::for_lines: empty lines skipped). Run until the end of input, as an idle loop would.
Events legacy_hy4(int fd) {
  Events ev;
  std::string inbuf;
  bool alive = true;
  while (alive) {
    pollfd p{fd, POLLIN, 0};
    const bool idle = true;
    auto mid = [&] { return !inbuf.empty() && inbuf.back() != '\n' ? 20 : 0; };
    for (int wait = idle ? -1 : mid(); poll(&p, 1, wait) > 0; wait = mid()) {
      char b[1 << 16];
      ssize_t n = recv(fd, b, sizeof b, 0);
      if (n <= 0) { alive = false; break; }
      inbuf.append(b, n);
    }
    if (!alive) break;
    srv::for_lines(inbuf, [&](const std::string& l) { ev.push_back("line " + l); return true; });
  }
  ev.push_back("eof");
  return ev;
}
// ds_server's inline reader (srvloop 39e0baa): 1 s idle polls, 5 ms waits mid-line, then the split.
Events legacy_ds(int fd) {
  Events ev;
  std::string inbuf;
  bool open = true;
  while (open) {
    pollfd p{fd, POLLIN, 0};
    const bool idle = true;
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
    srv::for_lines(inbuf, [&](const std::string& l) { ev.push_back("line " + l); return true; });
  }
  ev.push_back("eof");
  return ev;
}

// tools/server.mm at 249ba8e (S7 "before"): Msg, push_msg, handle_line and reader(), verbatim but for compile_schema
// (a marker: the schema is compiled when the line is a "gen" with one) and stderr; the GPU loop's take is one swap of
// the inbox once the reader has ended (so every overload decision is made against the same inbox).
namespace legacy_srv {
struct Msg {
  json::Value v;
  bool grammar = false;
  std::string grammar_err;
  size_t bytes = 0;     // what it holds against the inbox budget
  std::string reject;   // refused by the reader (oversized line, inbox full): fail request reject_id with this
  uint64_t reject_id = 0;
};
std::deque<Msg> inbox;
size_t max_line = 256u << 20, max_inbox = 512u << 20, inbox_bytes = 0;
void compile_schema(Msg& m) { m.grammar = true; }
using proto::tail_id;
void push_msg(Msg m) {
  {
    if (m.reject.empty() && m.v["op"].s == "gen" && !inbox.empty() && inbox_bytes + m.bytes > max_inbox) {
      Msg r;
      r.reject = "error: overloaded: the engine's request inbox is full (INFERD_INBOX_MIB)";
      try { r.reject_id = (uint64_t)m.v["id"].i64(); } catch (...) {}
      m = std::move(r);
    }
    inbox_bytes += m.bytes;
    inbox.push_back(std::move(m));
  }
}
using proto::plain;
bool handle_line(const std::string& line) {
  if (line.empty()) return true;
  try {
    Msg m{json::parse(line)};
    m.bytes = line.size();
    for (const char* k : {"tokens", "mrope", "stop", "snap_at"}) m.bytes += m.v[k].a.size() * sizeof(json::Value);
    if (m.v["op"].s == "gen" && m.v.has("json_schema")) compile_schema(m);
    push_msg(std::move(m));
  } catch (std::exception& e) {
    Msg r;
    r.reject = "error: bad request: " + plain(e.what());
    r.reject_id = tail_id(line);
    if (!r.reject_id) return false;
    push_msg(std::move(r));
  }
  return true;
}
void reader(int fd) {
  srv::read_lines(fd, max_line, handle_line,
                  [](const std::string& tail) {
                    Msg r;
                    r.reject = "error: bad request: request line exceeds INFERD_MAX_LINE_MIB (" + std::to_string(max_line >> 20) + " MiB)";
                    r.reject_id = tail_id(tail);
                    push_msg(std::move(r));
                  },
                  [] {});
}
}  // namespace legacy_srv
std::string msg_str(const json::Value& v, bool schema, size_t bytes, const std::string& reject, uint64_t reject_id) {
  if (!reject.empty()) return "reject " + std::to_string(reject_id) + " " + reject;
  std::string id = "?";
  try { id = std::to_string(v["id"].i64()); } catch (...) {}
  return "msg id=" + id + " op=" + v["op"].s + " bytes=" + std::to_string(bytes) + " schema=" + std::to_string(schema);
}
Events legacy_inbox(int fd, size_t max_line, size_t max_inbox) {
  legacy_srv::inbox.clear();
  legacy_srv::inbox_bytes = 0;
  legacy_srv::max_line = max_line;
  legacy_srv::max_inbox = max_inbox;
  legacy_srv::reader(fd);
  Events ev;
  for (auto& m : legacy_srv::inbox) ev.push_back(msg_str(m.v, m.grammar, m.bytes, m.reject, m.reject_id));
  ev.push_back("eof");
  return ev;
}

// ---- the shared reader, used as each server uses it ----
// srv::Conn (S2b: hy4_server, ds_server, ink_server, glm5f_server): take() until the end, empty lines skipped by the loop.
Events new_conn(int fd) {
  Events ev;
  {
    srv::Conn c(dup(fd), 64u << 20, 30);
    std::deque<srv::In> lines;
    while (c.take(lines, true))
      for (auto& l : lines) if (!l.text.empty()) ev.push_back("line " + l.text);
  }
  ev.push_back("eof");
  return ev;
}
Events new_server(int fd, size_t max_line) {
  Events ev;
  auto handle_line = [&](const std::string& line) {
    if (line.empty()) return true;
    try { json::parse(line); ev.push_back("line " + line); } catch (...) {
      if (!proto::tail_id(line)) { ev.push_back("drop"); return false; }
      ev.push_back("bad " + std::to_string(proto::tail_id(line)));
    }
    return true;
  };
  srv::read_lines(fd, max_line, handle_line,
                  [&](const std::string& tail) { ev.push_back("oversize " + std::to_string(proto::tail_id(tail))); }, [] {});
  ev.push_back("eof");
  return ev;
}
Events new_ink(int fd) {
  Events ev, got;
  srv::read_lines(fd, SIZE_MAX, [&](const std::string& l) { got.push_back(l); return true; }, [](const std::string&) {},
                  [&] { for (auto& l : got) ev.push_back("line " + l); got.clear(); });
  ev.push_back("eof");
  return ev;
}
Events new_glm(int fd) {
  Events ev;
  std::string got, shared;
  srv::read_lines(fd, SIZE_MAX, [&](const std::string& l) { got += l; got += '\n'; return true; }, [](const std::string&) {},
                  [&] { shared += got; got.clear(); });
  srv::for_lines(shared, [&](const std::string& l) { ev.push_back("line " + l); return true; });
  ev.push_back("eof");
  return ev;
}

// srv::Conn under server.mm's Bounds (S7): the prep hook is tools/server.mm's prep_line (its compile_schema as the marker
// above); one take once the reader has ended, as legacy_inbox.
bool prep_line(const std::string& line, srv::In& m) {
  if (line.empty()) return true;
  try {
    m.v = json::parse(line);
    m.bytes = line.size();
    for (const char* k : {"tokens", "mrope", "stop", "snap_at"}) m.bytes += m.v[k].a.size() * sizeof(json::Value);
    if (m.v["op"].s == "gen" && m.v.has("json_schema")) m.pre = std::make_shared<int>(1);
    m.gen = m.v["op"].s == "gen";
    try { m.id = (uint64_t)m.v["id"].i64(); } catch (...) {}
  } catch (std::exception& e) {
    srv::In r;
    r.reject = "error: bad request: " + proto::plain(e.what());
    r.reject_id = proto::tail_id(line);
    if (!r.reject_id) return false;
    m = std::move(r);
  }
  return true;
}
Events new_inbox(int fd, size_t max_line, size_t max_inbox) {
  Events ev;
  {
    srv::Bounds b;
    b.name = "srvconn_test";
    b.max_line = max_line;
    b.max_inbox = max_inbox;
    b.prep = prep_line;
    srv::Conn c(dup(fd), 64u << 20, 30, b);
    for (;;) {
      { std::lock_guard<std::mutex> lk(c.mu); if (c.eof) break; }
      std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    std::deque<srv::In> got;
    bool eof = false;
    c.take(got, false, &eof);
    for (auto& m : got) ev.push_back(msg_str(m.v, m.pre != nullptr, m.bytes, m.reject, m.reject_id));
    if (!eof) ev.push_back("no eof");
  }
  ev.push_back("eof");
  return ev;
}

// One stream through a socketpair: the writer sends `chunks` in order (then closes), the reader runs f.
// linger_ms: the writer stays connected that long after its last byte (a client waiting for answers), so every line is
// read before the end of input.
template <class F>
Events through(const std::vector<std::string>& chunks, F f, int linger_ms = 0) {
  int sv[2];
  if (socketpair(AF_UNIX, SOCK_STREAM, 0, sv)) { perror("socketpair"); exit(2); }
  std::thread w([&] {
    for (auto& c : chunks) {
      size_t off = 0;
      while (off < c.size()) {
        ssize_t n = write(sv[1], c.data() + off, c.size() - off);
        if (n <= 0) break;  // the reader stopped (server.mm's drop): stop writing
        off += (size_t)n;
      }
    }
    if (linger_ms) std::this_thread::sleep_for(std::chrono::milliseconds(linger_ms));
    close(sv[1]);
  });
  Events ev = f(sv[0]);
  shutdown(sv[0], SHUT_RDWR);
  w.join();
  close(sv[0]);
  return ev;
}

}  // namespace

int main() {
  const size_t kMax = 200;  // server.mm's INFERD_MAX_LINE_MIB, scaled down
  const std::string big(300, 'x'), huge(200000, 'y');
  std::vector<std::vector<std::string>> streams = {
      {"{\"op\":\"gen\",\"id\":1}\n{\"op\":\"cancel\",\"id\":1}\n"},
      {"{\"id\":2,", "\"tokens\":[1]}\n", "\n\n", "{\"id\":3}\n"},
      {"{\"id\":4,\"pad\":\"" + big + "\",\"id\":5}\n{\"id\":6}\n"},
      {"{\"pad\":\"" + big.substr(0, 150), big.substr(150) + "\"}\n", "{\"id\":7}\n"},
      {"{\"id\":8,\"x\":" + std::string("[1,2\n"), "{\"id\":9}\n"},
      {"{\"id\":10}\nnot json at all\n{\"id\":11}\n"},
      {"{\"id\":12}\n{\"id\":13,\"partial\":"},
      {"{\"pad\":\"" + huge + "\",\"id\":14}\n{\"id\":15}\n"},
  };
  {  // 1-byte writes
    std::vector<std::string> one;
    for (char c : std::string("{\"id\":16}\n\n{\"id\":17,\"p\":\"" + big + "\",\"id\":18}\n{\"id\":19}\n")) one.push_back(std::string(1, c));
    streams.push_back(one);
  }
  int bad = 0, checks = 0;
  for (size_t k = 0; k < streams.size(); k++) {
    for (size_t mx : {kMax, (size_t)SIZE_MAX}) {
      const Events a = through(streams[k], [&](int fd) { return legacy_server(fd, mx); });
      const Events b = through(streams[k], [&](int fd) { return new_server(fd, mx); });
      checks++;
      if (a != b) { bad++; fprintf(stderr, "srvconn_test: stream %zu server.mm (max %zu) differs\n", k, mx); }
    }
    const Events ai = through(streams[k], legacy_ink), bi = through(streams[k], new_ink);
    const Events ag = through(streams[k], legacy_glm), bg = through(streams[k], new_glm);
    // S2b: the four per-model servers read through srv::Conn; each old reader's lines (empty ones skipped by its loop),
    // with the client still connected after its last byte. Known, intended difference at the end of input: hy4's and
    // ds's inline readers dropped lines that came in the same read as the close (alive / open = false before the split);
    // srv::Conn hands them over, then ends (the client has gone, so no answer reaches it either way).
    const Events cn = through(streams[k], new_conn, 50);
    Events ai2;
    for (auto& e : ai) if (e != "line ") ai2.push_back(e);
    for (auto& [name, old] : std::vector<std::pair<const char*, Events>>{
             {"hy4_server", through(streams[k], legacy_hy4, 50)}, {"ds_server", through(streams[k], legacy_ds, 50)},
             {"ink_server", ai2}, {"glm5f_server", ag}}) {
      checks++;
      if (old != cn) { bad++; fprintf(stderr, "srvconn_test: stream %zu %s vs srv::Conn differs\n", k, name); }
    }
    checks += 2;
    if (ai != bi) { bad++; fprintf(stderr, "srvconn_test: stream %zu ink_server differs\n", k); }
    if (ag != bg) { bad++; fprintf(stderr, "srvconn_test: stream %zu glm5f_server differs\n", k); }
  }
  // ---- S7: server.mm's input bounds in srv::Conn (line size, inbox size, oversize and bad lines answered to the tail id,
  // a line with no id dropping the client) vs server.mm's own reader and inbox, on every stream above and on inbox
  // streams: gens over a small inbox (refused "overloaded" once it holds one), cancels / control ops / lines without an op
  // passing a full inbox, schemas, an oversized gen, a bad line with an id, and a line with none (the reading ends).
  {
    auto gen = [](int id, int n, const char* extra = "") {
      std::string l = "{\"op\":\"gen\",\"tokens\":[";
      for (int i = 0; i < n; i++) l += (i ? ",7" : "7");
      return l + "]" + extra + ",\"id\":" + std::to_string(id) + "}\n";
    };
    std::vector<std::vector<std::string>> inbox_streams = {
        {gen(40, 2), gen(41, 2), gen(42, 2), "{\"op\":\"cancel\",\"id\":40}\n", gen(43, 1), "{\"op\":\"stats\",\"id\":44}\n",
         "{\"tokens\":[1,2,3],\"id\":45}\n", gen(46, 1, ",\"json_schema\":{\"type\":\"object\"}"), gen(47, 0)},
        {gen(50, 1), "{\"op\":\"gen\",\"tokens\":[1,,\"id\":51}\n", gen(52, 1), "{\"pad\":\"" + big + "\",\"op\":\"gen\",\"id\":53}\n", gen(54, 1)},
        {gen(60, 1), gen(61, 1), "not json and no id\n", gen(62, 1)},
        {gen(70, 400), gen(71, 1), "{\"op\":\"vocab\",\"hex\":[\"41\"]}\n", gen(72, 1)},
    };
    int nin = 0;
    for (auto& st : inbox_streams) streams.push_back(st);
    for (size_t k = 0; k < streams.size(); k++)
      for (size_t mx : {kMax, (size_t)SIZE_MAX})
        for (size_t inb : {(size_t)400, (size_t)SIZE_MAX}) {
          const Events a = through(streams[k], [&](int fd) { return legacy_inbox(fd, mx, inb); }, 50);
          const Events b = through(streams[k], [&](int fd) { return new_inbox(fd, mx, inb); }, 50);
          checks++, nin++;
          if (a != b) {
            bad++;
            fprintf(stderr, "srvconn_test: stream %zu server.mm inbox (max_line %zu, max_inbox %zu) differs\n", k, mx, inb);
            for (size_t i = 0; i < std::max(a.size(), b.size()); i++)
              fprintf(stderr, "  %-60.60s | %.60s\n", i < a.size() ? a[i].c_str() : "-", i < b.size() ? b[i].c_str() : "-");
          }
        }
    {  // the bounds bite in these streams (the comparison is not vacuous)
      const Events a = through(inbox_streams[0], [&](int fd) { return new_inbox(fd, kMax, 400); }, 50);
      int over = 0, oversize = 0;
      for (auto& e : a) over += e.find("overloaded") != std::string::npos;
      const Events b2 = through(inbox_streams[1], [&](int fd) { return new_inbox(fd, kMax, SIZE_MAX); }, 50);
      for (auto& e : b2) oversize += e.find("exceeds INFERD_MAX_LINE_MIB") != std::string::npos && e.rfind("reject 53 ", 0) == 0;
      const Events c3 = through(inbox_streams[2], [&](int fd) { return new_inbox(fd, SIZE_MAX, SIZE_MAX); }, 50);
      const bool dropped = c3.size() == 3 && c3[2] == "eof";  // 60, 61, then the reading ends (62 never read)
      checks++;
      if (!(over >= 2 && oversize == 1 && dropped)) {
        bad++;
        fprintf(stderr, "srvconn_test: bounds did not bite: %d overloaded, %d oversized, dropped %d\n", over, oversize, dropped);
      }
      printf("srvconn_test: server.mm bounds: %d streams x 4 bounds equal to server.mm's reader + inbox; %d gens refused "
             "overloaded at a 400-byte inbox, oversized gen answered to its tail id, no-id line ends the reading\n", (int)streams.size(), over);
    }
    (void)nin;
  }
  // ---- the event queue (S2b): a slow reader, a stalled reader, a size limit ----
  {  // slow reader: every byte arrives in order and no flush blocks
    int sv[2];
    socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
    fcntl(sv[0], F_SETFL, fcntl(sv[0], F_GETFL) | O_NONBLOCK);
    std::string want, got;
    std::thread rd([&] {
      char b[4096];
      for (;;) {
        ssize_t n = read(sv[1], b, sizeof b);
        if (n <= 0) break;
        got.append(b, n);
        std::this_thread::sleep_for(std::chrono::microseconds(200));  // ~20 MB/s
      }
    });
    srv::OutQueue q;
    double worst = 0;
    for (int i = 0; i < 4000; i++) {
      const std::string line = "{\"id\":" + std::to_string(i) + ",\"t\":[" + std::to_string(i * 7) + "]" + std::string(i % 97, 'p') + "}";
      q.push(line);
      want += line + "\n";
      const auto t0 = std::chrono::steady_clock::now();
      if (!q.flush(sv[0])) { bad++; fprintf(stderr, "srvconn_test: slow reader: flush failed\n"); break; }
      worst = std::max(worst, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
      if (q.stalled(64u << 20, 30)) { bad++; fprintf(stderr, "srvconn_test: slow reader flagged as stalled\n"); break; }
    }
    while (q.pending()) { q.flush(sv[0]); std::this_thread::sleep_for(std::chrono::milliseconds(1)); }
    shutdown(sv[0], SHUT_WR);
    rd.join();
    close(sv[0]); close(sv[1]);
    checks++;
    if (got != want) { bad++; fprintf(stderr, "srvconn_test: slow reader received %zu of %zu bytes or out of order\n", got.size(), want.size()); }
    checks++;
    if (worst > 0.005) { bad++; fprintf(stderr, "srvconn_test: a flush took %.1f ms (must not block)\n", worst * 1e3); }
    printf("srvconn_test: slow reader: %zu bytes in order, longest flush %.3f ms\n", got.size(), worst * 1e3);
  }
  {  // stalled reader: dropped after stall_s; a size limit: dropped once more than max_bytes wait
    for (int mode = 0; mode < 2; mode++) {
      int sv[2];
      socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
      fcntl(sv[0], F_SETFL, fcntl(sv[0], F_GETFL) | O_NONBLOCK);
      srv::OutQueue q;
      const auto t0 = std::chrono::steady_clock::now();
      bool dropped = false;
      double at = 0;
      for (int i = 0; i < 200000 && !dropped; i++) {
        q.push(std::string(1000, 'z'));
        q.flush(sv[0]);
        dropped = mode == 0 ? q.stalled(1u << 30, 0.2) : q.stalled(1u << 20, 1e9);
        at = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        if (mode == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
      }
      checks++;
      const bool ok = dropped && (mode == 0 ? at >= 0.2 && at < 1.0 : q.waiting() > (1u << 20));
      if (!ok) { bad++; fprintf(stderr, "srvconn_test: %s: not dropped as it should be (%.2f s, %zu queued)\n", mode ? "size limit" : "stall", at, q.waiting()); }
      else printf("srvconn_test: %s: dropped after %.2f s, %.1f MiB queued\n", mode ? "size limit" : "stalled reader", at, q.waiting() / 1048576.0);
      close(sv[0]); close(sv[1]);
    }
  }
  if (bad) { fprintf(stderr, "srvconn_test: FAIL %d of %d\n", bad, checks); return 1; }
  printf("srvconn_test: ok (%d checks: readers of all five servers, srv::Conn, the event queue)\n", checks);
  return 0;
}
