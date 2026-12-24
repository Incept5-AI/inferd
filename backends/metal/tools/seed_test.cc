// seed_test (host-only, 0.8.2): the unseeded-request seed rule (user decision, 22 Dec 2026). An unseeded request draws
// lproc::fresh_seed() (one random_device-seeded generator per server process, values below 2^53) and logs it; an explicit
// seed reproduces exactly, and a logged generated seed sent back as "seed" replays the request.
//   1. two fresh processes (fork before the first draw, as two server starts) draw different first seeds;
//   2. 10,000 draws in one process: distinct, all below 2^53 (a JSON double carries them exactly);
//   3. through srv::parse_gen (the per-model servers' reader; nc_server, ink, ds): two requests with the same explicit
//      seed give the same generator stream; two unseeded requests differ; an unseeded request's seed, read back from its
//      log line and sent as "seed", gives its stream again (ink / nc dialect: seed_of; ds: i64).
#include <unistd.h>
#include <sys/wait.h>

#include <cstdio>
#include <cstring>
#include <set>
#include <string>
#include <vector>

#include "core/srv_proto.h"

struct Out {
  std::vector<std::string> lines;
  void operator()(const std::string& s) { lines.push_back(s); }
};

static uint64_t child_first_seed() {
  int fd[2];
  if (pipe(fd)) return 0;
  const pid_t p = fork();
  if (p == 0) {
    const uint64_t s = lproc::fresh_seed();
    (void)!write(fd[1], &s, sizeof s);
    _exit(0);
  }
  uint64_t s = 0;
  (void)!read(fd[0], &s, sizeof s);
  waitpid(p, nullptr, 0);
  close(fd[0]), close(fd[1]);
  return s;
}

// parse one gen line under dialect d; returns the first 4 draws of the request's generator. stderr carries the log line.
static std::vector<uint64_t> stream(const srv::Dialect& d, const std::string& line) {
  srv::Line l;
  srv::Stream r;
  Out sink;
  if (!srv::parse_line(d, line, l) || !srv::parse_gen(d, l, r, 32, 1 << 20, sink)) return {};
  std::vector<uint64_t> v;
  for (int i = 0; i < 4; i++) v.push_back(r.rng());
  return v;
}

int main() {
  int bad = 0, checks = 0;
  auto check = [&](bool ok, const char* what) {
    checks++;
    if (!ok) bad++, fprintf(stderr, "seed_test: FAIL: %s\n", what);
  };
  // 1. two fresh processes (no draw in the parent before the forks)
  const uint64_t a = child_first_seed(), b = child_first_seed();
  check(a != b, "two fresh processes drew the same first seed");
  // 2. one process
  std::set<uint64_t> seen;
  bool small = true;
  for (int i = 0; i < 10000; i++) {
    const uint64_t s = lproc::fresh_seed();
    small = small && s < (1ull << 53);
    seen.insert(s);
  }
  check(seen.size() == 10000, "repeated seeds within one process");
  check(small, "a seed at or above 2^53");
  // 3. through the reader, per dialect; the log line goes to stderr: capture it through a pipe
  for (const srv::Dialect* d : {&srv::kInk, &srv::kDs}) {
    const std::string base = "{\"op\":\"gen\",\"tokens\":[1,2],\"max_tokens\":4,\"temperature\":1";
    check(stream(*d, base + ",\"id\":1,\"seed\":123}") == stream(*d, base + ",\"id\":2,\"seed\":123}"),
          "an explicit seed did not reproduce");
    check(stream(*d, base + ",\"id\":3}") != stream(*d, base + ",\"id\":3}"), "two unseeded requests drew the same stream");
    int fd[2];
    if (pipe(fd)) return 1;
    fflush(stderr);
    const int saved = dup(2);
    dup2(fd[1], 2);
    const std::vector<uint64_t> u = stream(*d, base + ",\"id\":7}");
    fflush(stderr);
    dup2(saved, 2), close(saved), close(fd[1]);
    char buf[512] = {0};
    const ssize_t n = read(fd[0], buf, sizeof buf - 1);
    close(fd[0]);
    unsigned long long id = 0, s = 0;
    char who[64] = {0}, how[32] = {0};
    const bool parsed = n > 0 && sscanf(buf, "%63[^:]: req %llu seed %llu (%31[^)])", who, &id, &s, how) == 4;
    check(parsed && id == 7 && std::string(how) == "generated" && std::string(who) == d->name,
          "no '<server>: req 7 seed S (generated)' log line");
    check(parsed && stream(*d, base + ",\"id\":8,\"seed\":" + std::to_string(s) + "}") == u,
          "the logged seed sent back as \"seed\" did not replay the stream");
  }
  if (bad) {
    fprintf(stderr, "seed_test: FAIL (%d of %d checks)\n", bad, checks);
    return 1;
  }
  printf("seed_test: ok (%d checks: fresh seeds per process, below 2^53, explicit and logged seeds replay)\n", checks);
  return 0;
}
