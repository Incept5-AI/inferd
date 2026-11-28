// srvconn_test (host-only): srv::read_lines (src/core/srv_proto.h, Phase D slice 2 step S2) against verbatim copies of
// the readers it replaced (tools/server.mm's R02 reader, ink_server's and glm5f_server's reader threads, srvloop
// 39e0baa), on the same byte streams through a socketpair: every line, oversized-line answer and the end of input must
// come out the same. Streams: plain lines, empty lines, a line split over writes, oversized lines (with and without an
// id at their tail) under a small INFERD_MAX_LINE_MIB, a line that does not parse and has no id (server.mm drops the
// client there), a trailing partial line at EOF, 1-byte writes and one large write.
//   build/srvconn_test
#include <sys/socket.h>
#include <poll.h>
#include <unistd.h>
#include <cstdio>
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

// ---- the shared reader, used as each server uses it ----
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

// One stream through a socketpair: the writer sends `chunks` in order (then closes), the reader runs f.
template <class F>
Events through(const std::vector<std::string>& chunks, F f) {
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
    checks += 2;
    if (ai != bi) { bad++; fprintf(stderr, "srvconn_test: stream %zu ink_server differs\n", k); }
    if (ag != bg) { bad++; fprintf(stderr, "srvconn_test: stream %zu glm5f_server differs\n", k); }
  }
  if (bad) { fprintf(stderr, "srvconn_test: FAIL %d of %d\n", bad, checks); return 1; }
  printf("srvconn_test: ok (%d stream x reader checks: server.mm, ink_server, glm5f_server)\n", checks);
  return 0;
}
