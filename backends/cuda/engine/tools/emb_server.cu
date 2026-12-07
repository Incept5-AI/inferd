// emb_inferd: the embedding engine behind a Unix socket (2026-11-26). Newline-delimited JSON, like inferd:
//   in:  {"op":"embed","id":N,"inputs":[[token ids], ...]}        (the front end tokenises: frontend/embed_serve.py)
//   out: {"id":N,"dim":H,"n":k,"tokens":T,"b64":"<k*H little-endian fp32, L2-normalised>"}  or  {"id":N,"error":"..."}
//   in:  {"op":"stats"}  -> {"id":0,"stats":{...}}
// Scheduling (per sequence, not per request): each engine pass takes up to EMB_PASS_ROWS rows (8192, ~0.6 s for the 4B
// q8), filled with the requests that have the least work left first (shortest-remaining-first, with an age bonus so big
// jobs never starve: EMB_AGE_TOK tokens per second waited, default 4096), then with further sequences of the bigger
// jobs. A request is answered as soon as all its sequences are done. So a short query waits at most about one pass
// behind any number of 100-chunk jobs, and concurrent clients share passes. A single sequence longer than a pass gets a
// pass of its own (up to MAX_ROWS = the longest input). EMB_WAIT_US: wait this long for more requests after the first.
// usage: emb_inferd <checkpoint dir> <socket> [bf16|q8|q4]
//   env: MAX_ROWS (32768), MAX_LEN (32768), EMB_PASS_ROWS (8192), EMB_AGE_TOK (4096), EMB_WAIT_US (0)
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>

#include "../src/emb_model.h"
#include "../src/json.h"

static std::mutex g_wmu;
static int g_fd = -1;
static void send_line(const std::string& s) {
  std::lock_guard<std::mutex> lk(g_wmu);
  if (g_fd < 0) return;
  std::string l = s + "\n";
  size_t off = 0;
  while (off < l.size()) {
    ssize_t n = write(g_fd, l.data() + off, l.size() - off);
    if (n <= 0) return;
    off += n;
  }
}

static std::string b64(const void* data, size_t n) {
  static const char* T = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const uint8_t* p = (const uint8_t*)data;
  std::string o;
  o.reserve((n + 2) / 3 * 4);
  size_t i = 0;
  for (; i + 2 < n; i += 3) {
    uint32_t v = (p[i] << 16) | (p[i + 1] << 8) | p[i + 2];
    o += T[v >> 18], o += T[(v >> 12) & 63], o += T[(v >> 6) & 63], o += T[v & 63];
  }
  if (i < n) {
    uint32_t v = p[i] << 16 | (i + 1 < n ? p[i + 1] << 8 : 0);
    o += T[v >> 18], o += T[(v >> 12) & 63];
    o += i + 1 < n ? T[(v >> 6) & 63] : '=';
    o += '=';
  }
  return o;
}

struct Req {
  long id = 0;
  std::vector<std::vector<int>> seqs;
  long tokens = 0, left = 0;  // all / not yet embedded
  size_t next = 0;            // next sequence to schedule
  int done = 0;
  std::vector<float> out;
  std::chrono::steady_clock::time_point t_in;
};

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: emb_inferd <dir> <socket> [bf16|q8|q4]\n");
    return 1;
  }
  signal(SIGPIPE, SIG_IGN);
  const int max_rows = env_int("MAX_ROWS", 32768), max_len = env_int("MAX_LEN", 32768);
  const int pass_rows = std::min(env_int("EMB_PASS_ROWS", 8192), max_rows), age_tok = env_int("EMB_AGE_TOK", 4096);
  const int wait_us = env_int("EMB_WAIT_US", 0);
  EmbModel m;
  m.load(argv[1], argc > 3 ? argv[3] : "bf16", max_rows);
  const int cap = std::min(max_len, max_rows);

  unlink(argv[2]);
  int ls = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, argv[2], sizeof(addr.sun_path) - 1);
  if (bind(ls, (sockaddr*)&addr, sizeof addr) < 0 || listen(ls, 4) < 0) DIE("bind/listen %s", argv[2]);
  chmod(argv[2], 0600);
  fprintf(stderr, "emb_inferd: listening on %s (max_rows %d, max_len %d)\n", argv[2], max_rows, cap);

  std::mutex mu;
  std::condition_variable cv;
  std::deque<Req> q;
  std::thread acceptor([&] {
    while (true) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      {
        std::lock_guard<std::mutex> lk(g_wmu);
        if (g_fd >= 0) close(g_fd);
        g_fd = fd;
      }
      std::string buf;
      static char tmp[1 << 20];
      while (true) {
        ssize_t n = read(fd, tmp, sizeof tmp);
        if (n <= 0) break;
        buf.append(tmp, n);
        size_t nl;
        while ((nl = buf.find('\n')) != std::string::npos) {
          std::string line = buf.substr(0, nl);
          buf.erase(0, nl + 1);
          if (line.empty()) continue;
          try {
            JVal v = JParse(line).parse();
            if (v["op"].s == "embed") {
              Req r;
              r.id = v["id"].i();
              r.t_in = std::chrono::steady_clock::now();
              for (auto& s : v["inputs"].a) {
                std::vector<int> t;
                for (auto& x : s.a) t.push_back((int)x.i());
                if ((int)t.size() > cap) t.resize(cap);  // the front end truncates; this is the engine's own bound
                r.tokens += (long)t.size();
                r.seqs.push_back(std::move(t));
              }
              r.left = r.tokens;
              std::lock_guard<std::mutex> lk(mu);
              q.push_back(std::move(r));
              cv.notify_one();
            } else if (v["op"].s == "stats") {
              send_line("{\"id\":0,\"stats\":{\"dim\":" + std::to_string(m.hidden) + ",\"max_len\":" + std::to_string(cap) +
                        ",\"quant\":\"" + m.quant + "\",\"weights_gb\":" + std::to_string(m.weight_bytes / 1e9) + "}}");
            }
          } catch (std::exception& e) {
            fprintf(stderr, "emb_inferd: bad line: %s\n", e.what());
          }
        }
      }
      std::lock_guard<std::mutex> lk(g_wmu);
      if (g_fd == fd) g_fd = -1;
      close(fd);
    }
  });

  long batches = 0, reqs = 0, toks = 0;
  double busy = 0;
  auto t_log = std::chrono::steady_clock::now();
  std::vector<Req> act;  // requests with sequences left (moved out of the queue)
  while (true) {
    {
      std::unique_lock<std::mutex> lk(mu);
      if (act.empty()) {
        cv.wait(lk, [&] { return !q.empty(); });
        if (wait_us > 0) {
          lk.unlock();
          std::this_thread::sleep_for(std::chrono::microseconds(wait_us));
          lk.lock();
        }
      }
      while (!q.empty()) {
        Req r = std::move(q.front());
        q.pop_front();
        r.out.assign(r.seqs.size() * (size_t)m.hidden, 0.f);
        if (r.seqs.empty()) {  // nothing to embed (the front end rejects this; answer anyway)
          send_line("{\"id\":" + std::to_string(r.id) + ",\"dim\":" + std::to_string(m.hidden) + ",\"n\":0,\"tokens\":0,\"b64\":\"\"}");
          continue;
        }
        act.push_back(std::move(r));
      }
    }
    // order: least work left first, minus an age bonus
    const auto now = std::chrono::steady_clock::now();
    std::vector<size_t> ord(act.size());
    for (size_t i = 0; i < ord.size(); i++) ord[i] = i;
    auto key = [&](size_t i) {
      return (double)act[i].left - age_tok * std::chrono::duration<double>(now - act[i].t_in).count();
    };
    std::stable_sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return key(x) < key(y); });
    // fill one pass with whole sequences, in that order
    std::vector<std::vector<int>> seqs;
    std::vector<std::pair<size_t, size_t>> where;  // (request index in act, sequence index)
    long rows = 0;
    for (size_t oi : ord) {
      Req& r = act[oi];
      while (r.next < r.seqs.size()) {
        const long n = (long)r.seqs[r.next].size();
        if (rows > 0 && rows + n > pass_rows) break;
        seqs.push_back(r.seqs[r.next]);
        where.push_back({oi, r.next});
        rows += n;
        r.next++;
        if (rows >= pass_rows) break;
      }
      if (rows >= pass_rows) break;
    }
    std::vector<float> out;
    auto t0 = std::chrono::steady_clock::now();
    m.embed(seqs, out);
    busy += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    for (size_t k = 0; k < where.size(); k++) {
      Req& r = act[where[k].first];
      std::copy(out.begin() + k * m.hidden, out.begin() + (k + 1) * m.hidden, r.out.begin() + where[k].second * m.hidden);
      r.left -= (long)seqs[k].size();
      r.done++;
    }
    for (size_t i = 0; i < act.size();) {
      Req& r = act[i];
      if (r.done == (int)r.seqs.size()) {
        send_line("{\"id\":" + std::to_string(r.id) + ",\"dim\":" + std::to_string(m.hidden) + ",\"n\":" +
                  std::to_string(r.seqs.size()) + ",\"tokens\":" + std::to_string(r.tokens) + ",\"b64\":\"" +
                  b64(r.out.data(), r.out.size() * 4) + "\"}");
        toks += r.tokens, reqs++;
        act.erase(act.begin() + i);
      } else {
        i++;
      }
    }
    batches++;
    if (std::chrono::duration<double>(std::chrono::steady_clock::now() - t_log).count() > 30) {
      fprintf(stderr, "emb_inferd: %ld passes, %ld requests done, %ld tokens, busy %.1f s, %zu active\n", batches, reqs, toks,
              busy, act.size());
      t_log = std::chrono::steady_clock::now();
    }
  }
}
