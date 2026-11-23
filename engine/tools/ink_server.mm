// ink_server: Inkling 2 Mini behind inferd's engine socket protocol (the subset frontend/serve.py uses: "gen" with
// tokens / max_tokens / temperature / top_p / top_k / stop / seed, "cancel", "stats", "vocab"), adapted from
// glm5f_server.mm (branch inkling, 22 Nov 2026): continuous batching of decode rows plus prefill chunks in one ragged
// step, and prefix resume when a prompt extends a free slot's processed tokens (no snapshots yet: the conv states and
// sliding rings are updated in place).
//   ink_server <model_dir> <socket> [max_running=8] [max_ctx=16896] [slots=max_running*3/2] [prefill_rows=1024]
// Prefix resume (22 Nov): a prompt resumes from a free slot whose processed tokens it extends, or from the slot's
// snapshot at its last prompt's end (the conv states saved there; K/V rows are position-indexed), which is what a
// follow-up turn hits when the template re-renders the reply differently from the generated tokens.
// INK_DSPARK=1: drafted decoding with the checkpoint's DSpark drafter (src/models/inkling/dspark.h) for greedy
// requests; cost-priced depth per request (INK_DSPARK_K = max drafts, default 7); a step verifies at most 8 rows
// (INK_SPEC_ROWS), where every verify row is computed as a one-row decode is: drafted output == plain output.
#include <chrono>
#include <condition_variable>
#include <deque>
#include <mutex>
#include <thread>
#include <fstream>
#include <functional>
#include <map>
#include <mach/mach.h>
#include <poll.h>
#include <random>
#include <set>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/core/sampling.h"
#include "../src/ops/linear.h"
#include "../src/models/inkling/model.h"
#include "../src/models/inkling/dspark.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Req {
  long long id;
  std::vector<int> prompt, gen, fed;  // fed: every token whose KV / state is in the slot
  int max_tokens = 256, top_k = 0, slot = -1, cached = 0;
  float temperature = 0.f, top_p = 1.f;
  // vLLM's logits processing (IDEAS #97; the core scheduler's Request / sample_processed contract): applied to the
  // row's logits on the host in vLLM's order: logit_bias, min_tokens (stop ids masked until that many tokens),
  // repetition_penalty (prompt + output tokens), frequency / presence (output tokens), then temperature, min_p, top_k,
  // top_p. A processed request takes the host sampler on every token (no GPU pick, no drafts), greedy included.
  float presence_penalty = 0, frequency_penalty = 0, repetition_penalty = 1, min_p = 0;
  std::vector<std::pair<int, float>> logit_bias;
  int min_tokens = 0;
  std::map<int, int> out_n;   // output tokens and their counts (frequency / presence)
  std::vector<char> seen;     // repetition_penalty: tokens in prompt + output ([vocab])
  std::vector<int> seen_ids;
  bool processed() const {
    return presence_penalty != 0 || frequency_penalty != 0 || repetition_penalty != 1 || min_p > 0 || !logit_bias.empty() || min_tokens > 0;
  }
  bool plain_greedy() const { return temperature <= 0.f && !processed(); }
  void note_seen(int t) { if (t >= 0 && t < (int)seen.size() && !seen[t]) { seen[t] = 1; seen_ids.push_back(t); } }
  void note_out(int t) { if (processed()) { out_n[t]++; note_seen(t); } }
  std::set<int> stop;
  std::mt19937_64 rng{0};
  bool decoding = false, cancelled = false;
  int next = -1;  // the sampled token to feed next (decode)
  int spec = 0;   // drafts accepted
  int rounds = 0, drafted = 0;  // drafted rounds, drafts verified
  double t_verify = 0, t_plain = 0; int n_plain = 0;
  int dh[8] = {}, dtot[8] = {};  // per-depth drafts accepted / reached (oMLX's MTP depth[dN=a/d] log)
  InkDepth dep;
  std::vector<int> drafts;
  std::vector<float> pre_logits;  // an exact repeat of a snapshot's prompt: its last row's logits (no prefill step)
  double t_arrive = 0;
};
// snap: tokens at the state snapshot (a prompt's end), snapst: the conv states there
struct Slot { long long owner = -1; std::vector<int> toks, snap; std::vector<char> snapst, snapdr; std::vector<float> snaplg; double used = 0; };  // snapdr: the drafter's rings

extern "C" { void* objc_autoreleasePoolPush(void); void objc_autoreleasePoolPop(void*); }  // the runtime calls behind @autoreleasepool

static double footprint_gib() {  // the process's physical footprint (what the memory guard and Activity Monitor see)
  task_vm_info_data_t vm;
  mach_msg_type_number_t n = TASK_VM_INFO_COUNT;
  if (task_info(mach_task_self(), TASK_VM_INFO, (task_info_t)&vm, &n) != KERN_SUCCESS) return 0;
  return vm.phys_footprint / 1073741824.0;
}

static void send_line(int fd, const std::string& s) {
  std::string out = s + "\n";
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, 0);
    if (n < 0) { if (errno == EINTR || errno == EAGAIN) { poll(nullptr, 0, 1); continue; } return; }
    off += (size_t)n;
  }
}

// A processed request's token: scheduler.h sample_processed on this server's f32 logits rows.
static int sample_processed(const std::vector<float>& lg, Req& r) {
  const int V = (int)lg.size();
  static thread_local std::vector<float> x;
  x.assign(lg.begin(), lg.end());
  for (auto& [t, b] : r.logit_bias) x[t] += b;
  if ((int)r.gen.size() < r.min_tokens)
    for (int t : r.stop) if (t >= 0 && t < V) x[t] = -INFINITY;
  if (r.repetition_penalty != 1)
    for (int t : r.seen_ids) x[t] = x[t] > 0 ? x[t] / r.repetition_penalty : x[t] * r.repetition_penalty;
  for (auto& [t, n] : r.out_n) x[t] -= r.frequency_penalty * n + r.presence_penalty;
  int best = 0;
  for (int i = 1; i < V; i++) if (x[i] > x[best]) best = i;
  if (r.temperature <= 0 || !std::isfinite(x[best])) return best;
  float lo = x[best] - sampling::kSpan * r.temperature;
  if (r.min_p > 0) lo = std::max(lo, x[best] + r.temperature * std::log(r.min_p));
  static thread_local std::vector<std::pair<float, int>> c;
  c.clear();
  for (int i = 0; i < V; i++) if (x[i] >= lo) c.push_back({x[i], i});
  const int t = sampling::draw(c, r.temperature, r.top_p, r.top_k, r.rng);
  return t < 0 ? best : t;
}

static int sample(const std::vector<float>& lg, Req& r) {
  if (r.processed()) return sample_processed(lg, r);
  int best = 0;
  for (int i = 1; i < (int)lg.size(); i++) if (lg[i] > lg[best]) best = i;
  if (r.temperature <= 0.f) return best;
  std::vector<std::pair<float, int>> c;
  c.reserve(lg.size());
  for (int i = 0; i < (int)lg.size(); i++) c.push_back({lg[i] / r.temperature, i});
  int k = r.top_k > 0 ? std::min(r.top_k, (int)c.size()) : (int)c.size();
  std::partial_sort(c.begin(), c.begin() + std::min(k, 1024), c.end(), [](auto& a, auto& b) { return a.first > b.first; });
  k = std::min(k, 1024);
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

int main(int argc, char** argv) {
  knob::init(argc, argv, "ink_server");  // --preset, --print-config (printed once loaded)
  if (argc < 3) { fprintf(stderr, "usage: ink_server <model_dir> <socket> [max_running] [max_ctx] [slots] [prefill_rows]\n"); return 1; }
  const int max_running = argc > 3 ? atoi(argv[3]) : 8, max_ctx = argc > 4 ? atoi(argv[4]) : 16896;
  const int nslot = argc > 5 ? atoi(argv[5]) : max_running * 3 / 2, pf_rows = argc > 6 ? atoi(argv[6]) : 1024;  // IDEAS #17: 1024 > 512 on the M6 (each step re-reads the experts)
  @autoreleasepool {
    NSString* exe = [[NSBundle mainBundle] executablePath];
    Gpu g(std::string([[exe stringByDeletingLastPathComponent] UTF8String]) + "/inkling.metallib");
    double t0 = now();
    Checkpoint ck(argv[1]);
    const int cap = (max_ctx + 255) / 256 * 256;
    const bool dspark = getenv("INK_DSPARK") && atoi(getenv("INK_DSPARK"));
    const int KM = std::min(7, getenv("INK_DSPARK_K") ? atoi(getenv("INK_DSPARK_K")) : 7);
    const int spec_rows = getenv("INK_SPEC_ROWS") ? atoi(getenv("INK_SPEC_ROWS")) : 8;
    // INK_SPEC_MAXB: no drafts while more than this many requests decode (default 2). On the M6 a verify row costs
    // ~16 ms of expert reads: at 4 agents even one draft each lost (ctxbench N=4 prose 29-31 vs 46 tok/s plain), and the
    // per-request depth controller cannot see it because the step time is shared. A joint controller is the next step.
    // INK_SPEC_JOINT (default 1): one depth decision per step for all decoding requests (InkJoint, IDEAS #50), priced by
    // the measured step time at that many rows; INK_SPEC_MAXB then defaults to no cap. 0: the per-request controller.
    // INK_SPEC_MIXED=1 lets drafts ride in steps that carry a prefill chunk (default: no drafts while a prompt is
    // being prefilled or one waits for a slot; those rows take the GEMM / sorted-MoE paths).
    const bool joint_on = !getenv("INK_SPEC_JOINT") || atoi(getenv("INK_SPEC_JOINT"));
    const bool spec_mixed = getenv("INK_SPEC_MIXED") && atoi(getenv("INK_SPEC_MIXED"));
    const int spec_maxb = getenv("INK_SPEC_MAXB") ? atoi(getenv("INK_SPEC_MAXB")) : joint_on ? 8 : 2;
    InkJoint joint;
    // INK_TRACE=1: one stderr line per step (rows by kind, step and drafter ms) and per request event (arrive, admit,
    // first token), times in ms since the server started: the first-token analysis of drafted multi-agent runs
    static const bool trace = getenv("INK_TRACE") && atoi(getenv("INK_TRACE"));
    // INK_TRACE_EXP=1 (with INK_TRACE): each step line also carries ex=U/M: the distinct (layer application, expert)
    // pairs the step's rows selected, of the M = apps x min(rows x K, E) it could select. Every distinct pair is one
    // expert's weights read from memory, so U is the step's expert traffic (the hypothesis: replies that start alike
    // share experts, and a round's steps slow down as they diverge). Costs one small copy per application.
    static const bool trace_exp = trace && getenv("INK_TRACE_EXP") && atoi(getenv("INK_TRACE_EXP"));
    const double tz = now();
    // INK_RING_REPLY (default 1024): the longest reply after which a follow-up turn still resumes from the snapshot at
    // its prompt's end (the sliding rings must still hold the window before it; 164 KB per row per slot). With a
    // 256-row step the rings held 288 rows, so every follow-up after a 512-token reply re-prefilled its whole context
    // (M6 quick64 8 x 8k: first token 17-35 s from round 2).
    const int ring_reply = getenv("INK_RING_REPLY") ? atoi(getenv("INK_RING_REPLY")) : 1024;
    Inkling m(g, ck, pf_rows + max_running + spec_rows, max_running, nslot, cap, max_running + spec_rows, ring_reply + 16);
    if (trace_exp) m.idx_dump = m.c.scratch((size_t)m.cfg.napps() * (pf_rows + max_running + spec_rows) * m.cfg.K * 4);
    std::unique_ptr<InkDraft> dr;
    if (dspark) {
      dr.reset(new InkDraft(m, max_running));
      dr->load(ck);
      dr->attach();
      m.enable_tape(spec_rows);
      fprintf(stderr, "ink_server: DSpark drafter on (max %d drafts, %d verify rows per step, %s depth, max %d decoding)\n",
              KM, spec_rows, joint_on ? "joint" : "per-request", spec_maxb);
    }
    fprintf(stderr, "ink_server: loaded in %.0f s; %d slots x %d tokens, max_running %d, %d prefill rows a step, rings %d rows; %.1f GiB allocated (budget %.1f)\n",
            now() - t0, nslot, cap, max_running, pf_rows, m.ring_cap, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0);
    std::vector<Slot> slots(nslot);
    knob::print_if_requested();
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, argv[2], sizeof addr.sun_path - 1);
    unlink(argv[2]);
    if (bind(ls, (sockaddr*)&addr, sizeof addr) || listen(ls, 4)) { perror("socket"); return 1; }
    fprintf(stderr, "ink_server: listening on %s\n", argv[2]);
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      // Input lines come from a reader thread (22 Nov): reading at most one recv per step delivered a 9k-token request
      // (~60 KB of JSON) through macOS's 8 KB AF_UNIX buffer over ~8 steps, so 4 agents' turns reached the engine
      // 0.6-1 s apart (decode steps) and quick64's priming prompts 9 s apart (prefill steps): most of the measured
      // first-token time. The main server (tools/server.mm) already reads on its own thread.
      std::mutex in_mu;
      std::condition_variable in_cv;
      std::deque<std::string> in_lines;
      bool in_eof = false;
      std::thread in_thr([&, fd] {
        std::string buf;
        char b[1 << 16];
        for (;;) {
          ssize_t n = recv(fd, b, sizeof b, 0);
          if (n < 0 && errno == EINTR) continue;
          if (n <= 0) break;
          buf.append(b, n);
          std::lock_guard<std::mutex> lk(in_mu);
          bool any = false;
          for (size_t nl; (nl = buf.find('\n')) != std::string::npos;) { in_lines.push_back(buf.substr(0, nl)); buf.erase(0, nl + 1); any = true; }
          if (any) in_cv.notify_one();
        }
        std::lock_guard<std::mutex> lk(in_mu);
        in_eof = true;
        in_cv.notify_one();
      });
      std::deque<Req*> waiting;
      std::vector<Req*> running;
      bool alive = true;
      uint64_t steps = 0;
      double tdraft = 0;  // the last drafter pass (priced into the drafted rounds' time)
      // Server-wide acceptance prior (22 Nov): a new request starts from the pooled per-draft rate and re-probe interval
      // of the requests that finished before it, not from 0.5 and 8. Fresh prose requests at N=4 spent their first
      // rounds learning that drafts do not pay (ctxbench 128-token replies: 26 of 117 steps carried verify rows).
      // INK_SPEC_PRIOR=0: off. Capped at the strength of 16 drafts, and the inherited interval at 32.
      static const bool prior_on = !getenv("INK_SPEC_PRIOR") || atoi(getenv("INK_SPEC_PRIOR"));
      double pr_h = 0, pr_t = 0;
      static const bool gprobe = !getenv("INK_SPEC_GPROBE") || atoi(getenv("INK_SPEC_GPROBE"));
      int g_zero = 0, g_every = 8;
      long long probe_id = -1;
      int pr_every = 8;
      std::map<int, InkCost> costs;  // round time per depth, shared by the requests, per number of decoding requests
                                     // (a B=1 round prices a B=4 round wrongly: ctxbench N=4 prose ran 25.6 vs 45.7 plain)
      // INK_MEMLOG=N: every N steps one stderr line with Metal's allocated size and the process footprint (IDEAS #98).
      static const int memlog = getenv("INK_MEMLOG") ? atoi(getenv("INK_MEMLOG")) : 0;
      // INK_LOOP_POOL (default 1; 0 = the single pool of main, as before 23 Nov): one autorelease pool per loop iteration
      // (IDEAS #98). MTLBuffer.contents is an inner-pointer method, so ARC retain-autoreleases the buffer on every
      // BufRef::ptr call the loop makes (set_step, picks, logits); in main's pool those entries were never drained.
      static const bool loop_pool = !getenv("INK_LOOP_POOL") || atoi(getenv("INK_LOOP_POOL"));
      while (alive) {
        void* loop_ctx = loop_pool ? objc_autoreleasePoolPush() : nullptr;
        struct PoolPop { void* c; ~PoolPop() { if (c) objc_autoreleasePoolPop(c); } } pool_pop{loop_ctx};
        // Take whatever lines arrived (block only when idle).
        const bool idle = waiting.empty() && running.empty();
        std::deque<std::string> lines;
        {
          std::unique_lock<std::mutex> lk(in_mu);
          if (idle) in_cv.wait(lk, [&] { return !in_lines.empty() || in_eof; });
          lines.swap(in_lines);
          if (lines.empty() && in_eof) { alive = false; break; }
        }
        for (auto& line : lines) {
          if (line.empty()) continue;
          json::Value v;
          try { v = json::parse(line); } catch (...) { alive = false; break; }
          const long long id = v["id"].exact ? v["id"].ll : (long long)v["id"].n;
          const std::string op = v.has("op") ? v["op"].s : "gen";
          char head[64];
          snprintf(head, sizeof head, "{\"id\":%lld,", id);
          if (op == "cancel") {
            for (auto* r : running) if (r->id == id) r->cancelled = true;
            for (auto* r : waiting) if (r->id == id) r->cancelled = true;
            continue;
          }
          if (op == "stats") { send_line(fd, std::string(head) + "\"done\":\"ok\",\"stats\":{}}"); continue; }
          if (op == "vocab") continue;
          if (op != "gen") { send_line(fd, std::string(head) + "\"done\":\"error: unknown op\",\"p\":0,\"c\":0,\"cached\":0}"); continue; }
          if (v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
            send_line(fd, std::string(head) + "\"done\":\"error: not supported by ink_server yet\",\"p\":0,\"c\":0,\"cached\":0}");
            continue;
          }
          Req* r = new Req;
          r->id = id;
          for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.n);
          if (v.has("max_tokens")) r->max_tokens = (int)v["max_tokens"].n;
          if (v.has("temperature")) r->temperature = (float)v["temperature"].n;
          if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
          if (v.has("top_k")) r->top_k = (int)v["top_k"].n;
          if (v.has("seed")) r->rng.seed((uint64_t)v["seed"].n);
          for (auto& t : v["stop"].a) r->stop.insert((int)t.n);
          {  // IDEAS #97: every sampling field serve.py forwards is honoured or refused, never dropped
            const int V = m.cfg.Vu;
            auto num = [&](const char* k, float& dst) { if (v.has(k)) dst = (float)v[k].n; };
            num("presence_penalty", r->presence_penalty); num("frequency_penalty", r->frequency_penalty);
            num("repetition_penalty", r->repetition_penalty); num("min_p", r->min_p);
            if (v.has("min_tokens")) r->min_tokens = (int)v["min_tokens"].n;
            if (v.has("logit_bias")) for (auto& e : v["logit_bias"].a) if (e.a.size() == 2) r->logit_bias.push_back({(int)e.a[0].n, (float)e.a[1].n});
            auto fin = [](float x, float lo, float hi) { return std::isfinite(x) && x >= lo && x <= hi; };
            const char* bad = nullptr;
            if (!fin(r->presence_penalty, -2, 2) || !fin(r->frequency_penalty, -2, 2) || !fin(r->repetition_penalty, 1e-3f, 100) ||
                !fin(r->min_p, 0, 1) || r->min_tokens < 0)
              bad = "penalties in [-2, 2], repetition_penalty in (0, 100], min_p in [0, 1], min_tokens >= 0";
            for (auto& [t, b] : r->logit_bias) if (t < 0 || t >= V || !fin(b, -100, 100)) bad = "logit_bias ids in [0, vocab), biases in [-100, 100]";
            if (v.has("logprobs")) bad = "logprobs is not supported by ink_server yet";
            if (bad) {
              send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
              delete r;
              continue;
            }
            if (r->repetition_penalty != 1) { r->seen.assign(V, 0); for (int t : r->prompt) r->note_seen(t); }
          }
          if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens > cap) {
            send_line(fd, std::string(head) + "\"done\":\"error: prompt too long for max_context\",\"p\":0,\"c\":0,\"cached\":0}");
            delete r;
            continue;
          }
          r->t_arrive = now();
          if (trace) fprintf(stderr, "TR %.1f arrive %lld p=%zu\n", (r->t_arrive - tz) * 1e3, id, r->prompt.size());
          waiting.push_back(r);
        }
        if (!alive) break;
        // Admission: the longest cached slot whose tokens the prompt extends; else a free slot (LRU).
        while (!waiting.empty() && (int)running.size() < max_running) {
          Req* r = waiting.front();
          if (r->cancelled) { waiting.pop_front(); delete r; continue; }
          int best = -1, best_len = 0, lru = -1;
          bool best_snap = false, exact = false;
          for (int s = 0; s < nslot; s++) {
            if (slots[s].owner != -1) continue;
            // the same prompt again (ctxbench --prime, a retried request): the snapshot plus its last row's logits
            const auto& sn0 = slots[s].snap;
            if (!exact && sn0.size() == r->prompt.size() && !slots[s].snaplg.empty() && sn0 == r->prompt &&
                (int)slots[s].toks.size() - (int)sn0.size() + 8 < m.ring_cap - m.cfg.window) {
              best = s; best_len = (int)sn0.size(); best_snap = true; exact = true;
            }
            if (exact) continue;
            const auto& t = slots[s].toks;
            if (!t.empty() && t.size() < r->prompt.size() && (int)t.size() > best_len &&
                std::equal(t.begin(), t.end(), r->prompt.begin())) { best = s; best_len = (int)t.size(); best_snap = false; }
            // the snapshot: valid while the sliding rings still hold its last window (tokens fed after it, verify rows
            // included, stay under ring_cap - window)
            const auto& sn = slots[s].snap;
            if (!sn.empty() && sn.size() < r->prompt.size() && (int)sn.size() > best_len &&
                (int)t.size() - (int)sn.size() + 8 < m.ring_cap - m.cfg.window &&
                std::equal(sn.begin(), sn.end(), r->prompt.begin())) { best = s; best_len = (int)sn.size(); best_snap = true; }
            if (lru < 0 || slots[s].used < slots[lru].used) lru = s;
          }
          if (best < 0 && lru < 0) break;
          if (best < 0)  // say when a usable prefix was lost to the ring (a reply longer than INK_RING_REPLY)
            for (int s2 = 0; s2 < nslot; s2++) {
              const auto& sn = slots[s2].snap;
              if (slots[s2].owner == -1 && !sn.empty() && sn.size() < r->prompt.size() && std::equal(sn.begin(), sn.end(), r->prompt.begin())) {
                fprintf(stderr, "ink_server: req %lld re-prefills %zu cached tokens: %zu tokens were written after the snapshot, the rings keep %d (INK_RING_REPLY)\n",
                        r->id, sn.size(), slots[s2].toks.size() - sn.size(), m.ring_cap - m.cfg.window - 8);
                break;
              }
            }
          const int s = best >= 0 ? best : lru;
          slots[s].owner = r->id;
          r->slot = s;
          if (best < 0) m.drop_commits(s);  // a finished request's last verify: its state is replaced
          if (best >= 0 && best_snap) {
            m.drop_commits(s);
            m.load_slot_state(s, slots[s].snapst);
            if (dr) dr->load_slot(s, slots[s].snapdr);
            slots[s].toks = slots[s].snap;
          }
          if (exact) r->pre_logits = slots[s].snaplg;
          if (best >= 0) { r->fed = slots[s].toks; r->cached = best_len; }
          else {
            r->fed.clear(); m.zero_slot(s); slots[s].toks.clear(); slots[s].snap.clear();
            if (dr) dr->reset_slot(s);
          }
          if (trace) fprintf(stderr, "TR %.1f admit %lld slot=%d cached=%d%s\n", (now() - tz) * 1e3, r->id, s, r->cached, exact ? " exact" : "");
          waiting.pop_front();
          running.push_back(r);
        }
        if (running.empty()) continue;
        // One step: every decoding request's token, then prefill chunks up to pf_rows.
        // Row-class sequences first (decode rows, verify blocks, prompt tails of <= 8 rows), then the prefill chunks:
        // the model routes each class as it would in a step of its own (model.h linc), so a decode row computes the same
        // bits whether or not a prompt is being prefilled beside it.
        struct Work { int slot, pos; const int* toks; int n, k, tape; };
        std::vector<Work> W;
        std::vector<Req*> who;
        std::vector<std::vector<int>> owned(running.size());  // decode / verify tokens outlive this block
        int oi = 0, budget = pf_rows, vrows = 0, trow = 0;
        for (auto* r : running) {
          if (r->cancelled || !r->decoding) continue;
          vrows++;
        }
        for (auto* r : running) {
          if (r->cancelled || !r->decoding) continue;
          auto& o = owned[oi++];
          o.assign(1, r->next);
          int k = std::min((int)r->drafts.size(), spec_rows - vrows);  // verify rows beyond the 8-row budget: fewer drafts
          if (k < 0) k = 0;
          vrows += k;
          o.insert(o.end(), r->drafts.begin(), r->drafts.begin() + k);
          int tp = -1;
          if (k) { tp = trow; trow += k + 1; }
          W.push_back({r->slot, (int)r->fed.size(), o.data(), k + 1, k, tp});
          who.push_back(r);
        }
        // Prefill: a request's chunks are min(left, pf_rows) rows whatever else is in the step (INK_PF_PLAN=0: the old
        // rule, a chunk shrinks to the step's leftover rows, so chunk boundaries depended on the other requests).
        static const bool pf_plan = !getenv("INK_PF_PLAN") || atoi(getenv("INK_PF_PLAN")) != 0;
        std::vector<std::pair<Work, Req*>> pf;
        for (auto* r : running) {
          if (r->cancelled || r->decoding) continue;
          const int pos = (int)r->fed.size(), left = (int)r->prompt.size() - pos;
          if (left == 0 && !r->pre_logits.empty()) {  // exact repeat: no rows, the saved logits
            pf.push_back({{r->slot, pos, nullptr, 0, 0, -1}, r});
            continue;
          }
          const int n = pf_plan ? std::min(left, pf_rows) : std::min(left, budget);
          if (n <= 0 || n > budget) continue;
          budget -= n;
          pf.push_back({{r->slot, pos, r->prompt.data() + pos, n, 0, -1}, r});
        }
        std::stable_partition(pf.begin(), pf.end(), [](const std::pair<Work, Req*>& a) { return a.first.n <= 8; });
        for (auto& x : pf) { W.push_back(x.first); who.push_back(x.second); }
        // logits: every verify row of a drafted request, the last row of the others
        // Greedy rows take the GPU's pick (model.h ink_argmax: the first index of the maximum, as sample() scans); the
        // logits are copied to the host only for sampled requests and at a prompt's end (the snapshot keeps them).
        // INK_ARGMAX_CHECK=1 copies every row and aborts if a pick differs from the host scan.
        static const bool pick_check = getenv("INK_ARGMAX_CHECK") && atoi(getenv("INK_ARGMAX_CHECK"));
        std::vector<std::vector<float>> lg(W.size());
        std::vector<std::vector<int>> pk(W.size());
        std::vector<char> bad_pick(W.size(), 0);
        std::vector<int> lrow0(W.size());
        double tstep = 0;
        int step_dec = 0, step_rows = 0;
        bool step_pf = false;
        for (size_t i = 0; i < W.size(); i++) {
          if (who[i]->decoding) { step_dec++; step_rows += W[i].n; } else if (W[i].n) step_pf = true;
        }
        if (!W.empty()) {
          std::vector<int> tok, p0, n, sl, rows, tp;
          for (size_t i = 0; i < W.size(); i++) {
            auto& w = W[i];
            if (!w.n) continue;
            const int r0 = (int)tok.size();
            for (int j = 0; j < w.n; j++) tok.push_back(w.toks[j]);
            p0.push_back(w.pos); n.push_back(w.n); sl.push_back(w.slot); tp.push_back(w.tape);
            lrow0[i] = (int)rows.size();
            if (w.k) for (int j = 0; j <= w.k; j++) rows.push_back(r0 + j);
            else rows.push_back((int)tok.size() - 1);
          }
          const double t0 = now(), gpu0 = m.c.gpu_s;
          double tset = 0;
          if (!tok.empty()) {
            m.set_step(tok, p0, n, sl, &tp);
            tset = now() - t0;
            m.run(rows);
          }
          tstep = now() - t0;
          if (!step_pf && step_dec) joint.step_seen(step_dec, step_rows, tstep);
          if (trace) {
            int pfr = 0, nv = 0;
            for (size_t i = 0; i < W.size(); i++) if (!who[i]->decoding) pfr += W[i].n; else nv += W[i].k;
            // set_ms: set_step's host time inside ms; gpu_ms: the command buffer's GPU time (HY_GPU_TIME=1, else 0)
            char ex[48] = "";
            if (trace_exp && !tok.empty()) {  // idx_dump: [app][rows x K] ids, the application stride = this step's rows x K
              const int T = (int)tok.size(), K = m.cfg.K, E = m.cfg.E, A = m.cfg.napps();
              int uniq = 0;
              std::vector<char> seen(E);
              for (int a = 0; a < A; a++) {
                std::fill(seen.begin(), seen.end(), 0);
                const int* id = m.idx_dump.ptr<int>() + (size_t)a * T * K;
                for (int i = 0; i < T * K; i++) if (id[i] >= 0 && id[i] < E && !seen[id[i]]) { seen[id[i]] = 1; uniq++; }
              }
              snprintf(ex, sizeof ex, " ex=%d/%d", uniq, A * std::min(T * K, E));
            }
            fprintf(stderr, "TR %.1f step dec=%d vrows=%d pf=%d ms=%.1f draft_ms=%.1f set_ms=%.2f gpu_ms=%.1f%s\n", (now() - tz) * 1e3, step_dec, nv, pfr,
                    tstep * 1e3, tdraft * 1e3, tset * 1e3, (m.c.gpu_s - gpu0) * 1e3, ex);
          }
          for (size_t i = 0; i < W.size(); i++) {
            Req* r = who[i];
            if (!W[i].n) { lg[i].swap(r->pre_logits); continue; }
            const bool greedy = r->plain_greedy();
            const bool fin = !r->decoding && r->fed.size() + (size_t)W[i].n == r->prompt.size();  // the prompt's last chunk
            if (!r->decoding && !fin) continue;  // a prompt's inner chunk: no output
            if (greedy)
              for (int j = 0; j <= W[i].k; j++) {
                pk[i].push_back(m.pick(lrow0[i] + j));
                if (!std::isfinite(m.pick_logit(lrow0[i] + j)) || pk[i].back() < 0) bad_pick[i] = 1;
              }
            if (!greedy || fin || pick_check)
              lg[i].assign(m.logits.ptr<float>() + (size_t)lrow0[i] * m.cfg.Vu,
                           m.logits.ptr<float>() + (size_t)(lrow0[i] + W[i].k + 1) * m.cfg.Vu);
            if (pick_check && greedy)
              for (int j = 0; j <= W[i].k; j++) {
                const std::vector<float> row(lg[i].begin() + (size_t)j * m.cfg.Vu, lg[i].begin() + (size_t)(j + 1) * m.cfg.Vu);
                if (sample(row, *r) != pk[i][j]) { fprintf(stderr, "ink_server: GPU pick %d != host %d (req %lld)\n", pk[i][j], sample(row, *r), r->id); abort(); }
              }
          }
          steps++;
          if (memlog && steps % memlog == 0)
            fprintf(stderr, "ink_server: mem steps %llu allocated %.3f GiB footprint %.3f GiB\n", (unsigned long long)steps,
                    g.dev.currentAllocatedSize / 1073741824.0, footprint_gib());
        }
        std::vector<Req*> to_draft;
        for (size_t i = 0; i < W.size(); i++) {
          Req* r = who[i];
          const int Vu = m.cfg.Vu, k = W[i].k;
          const bool was_dec = r->decoding;
          // verify: row j's target token; the drafts are accepted while they equal it (greedy only)
          int a = 0;
          std::vector<int> emit;
          if (k) {
            for (int j = 0; j <= k; j++) {
              int t;
              if (!pk[i].empty()) t = pk[i][j];
              else { const std::vector<float> row(lg[i].begin() + (size_t)j * Vu, lg[i].begin() + (size_t)(j + 1) * Vu); t = sample(row, *r); }
              emit.push_back(t);
              if (j < k && W[i].toks[j + 1] == t) { a++; continue; }
              break;
            }
            m.commit(W[i].slot, W[i].tape, a + 1);
            r->dep.update(k, a, tstep + tdraft);
            if (r->id == probe_id) { g_every = a >= 1 ? 8 : std::min(64, 2 * g_every); probe_id = -1; }
            r->spec += a;
            r->rounds++; r->drafted += k; r->t_verify += tstep + tdraft;
            for (int j = 1; j <= std::min(k, a + 1) && j < 8; j++) { r->dtot[j]++; r->dh[j] += j <= a; }
          }
          for (int j = 0; j < (k ? a + 1 : W[i].n); j++) r->fed.push_back(W[i].toks[j]);
          if (!r->decoding && r->fed.size() < r->prompt.size()) continue;  // more prompt to go
          if (!r->decoding && W[i].n) {  // the prompt's end: snapshot the conv states (+ logits) for follow-up turns
            slots[r->slot].snap = r->fed;
            slots[r->slot].snaplg = lg[i];
            m.save_slot_state(r->slot, slots[r->slot].snapst);
            if (dr) dr->save_slot(r->slot, slots[r->slot].snapdr);
          }
          if (trace && !r->decoding) fprintf(stderr, "TR %.1f first %lld ttft_ms=%.1f\n", (now() - tz) * 1e3, r->id, (now() - r->t_arrive) * 1e3);
          if (!r->decoding && dr && prior_on && pr_t > 0) {
            const double sc = pr_t > 16 ? 16 / pr_t : 1;
            r->dep.ph = pr_h * sc; r->dep.pt = pr_t * sc; r->dep.probe_every = std::min(pr_every, 32);
          }
          r->decoding = true;
          if (!k) {
            emit.push_back(!pk[i].empty() ? pk[i][0] : sample(lg[i], *r));
            if (dr && was_dec && r->plain_greedy()) { r->dep.update(0, 0, tstep); r->t_plain += tstep; r->n_plain++; }
          }
          char head[64];
          snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
          std::string why;
          int t = -1;
          int jstop = -1;
          if (bad_pick[i]) {  // IDEAS #89: a non-finite logits row ends its request; it never becomes a token
            fprintf(stderr, "ink_server: req %lld: non-finite logits, request ended\n", r->id);
            why = "error: non-finite logits"; emit.clear();
          }
          for (int j = 0; j < (int)emit.size(); j++) {
            t = emit[j];
            if (r->stop.count(t)) { why = "stop"; jstop = j; break; }
            r->gen.push_back(t);
            r->note_out(t);
            send_line(fd, std::string(head) + "\"t\":[" + std::to_string(t) + "]}");
            if ((int)r->gen.size() >= r->max_tokens) { why = "length"; jstop = j; break; }
            if ((int)r->fed.size() + 1 + KM >= cap) { why = "length"; jstop = j; break; }
          }
          // A drafted round that ends the request keeps only the rows a plain decode would have fed: next and the
          // drafts before the stopping token (jstop + 1 of a + 1). The slot's tokens then end where the reply does, so
          // the follow-up turn resumes from them; the accepted surplus used to make every such follow-up fall back to
          // the prompt-end snapshot and re-prefill the whole reply (M6 quick64: 5 of 8 follow-ups, +0.6 s each).
          if (k && jstop >= 0 && jstop < a) {
            r->fed.resize(r->fed.size() - (a - jstop));
            m.set_commit_keep(W[i].slot, jstop + 1);
          }
          if (why.empty()) {
            r->next = t;
            r->drafts.clear();
            if (dr && r->plain_greedy()) to_draft.push_back(r);
            continue;
          }
          std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                             ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":" + std::to_string(r->spec);
          if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
          if (dr && (r->rounds || r->n_plain))
            fprintf(stderr, "ink_server: req %lld: %d drafted rounds, %.2f of %.2f drafts accepted (%.1f ms per round incl. draft %.1f), "
                    "%d plain steps (%.1f ms)\n", r->id, r->rounds, r->rounds ? (double)r->spec / r->rounds : 0.,
                    r->rounds ? (double)r->drafted / r->rounds : 0., r->rounds ? r->t_verify / r->rounds * 1e3 : 0., tdraft * 1e3,
                    r->n_plain, r->n_plain ? r->t_plain / r->n_plain * 1e3 : 0.);
          if (dr && r->rounds) {
            std::string ds = "ink_server: req " + std::to_string(r->id) + " depth[";
            for (int j = 1; j < 8 && r->dtot[j]; j++) ds += (j > 1 ? "," : "") + std::string("d") + std::to_string(j) + "=" + std::to_string(r->dh[j]) + "/" + std::to_string(r->dtot[j]);
            fprintf(stderr, "%s]\n", ds.c_str());
          }
          if (dr && prior_on && r->dep.pt > 0) {  // fold this request's pooled acceptance into the server's prior
            pr_h = pr_t > 0 ? 0.5 * pr_h + 0.5 * r->dep.ph : r->dep.ph;
            pr_t = pr_t > 0 ? 0.5 * pr_t + 0.5 * r->dep.pt : r->dep.pt;
            pr_every = r->dep.probe_every;
          }
          send_line(fd, done + "}");
          r->cancelled = true;  // finished: released below
          r->next = -2;
        }
        // drafts for the next step (one drafter pass for every greedy decoding request; depth chosen per request)
        if (!to_draft.empty()) {
          std::vector<int> an, ps, sl;
          int kmax = 0, ndec = 0;
          std::vector<int> kk;
          bool pf_next = !waiting.empty() && (int)running.size() < max_running;
          for (auto* r : running) {
            ndec += !r->cancelled && r->decoding;
            pf_next |= !r->cancelled && !r->decoding;
          }
          if (ndec > spec_maxb || (pf_next && !spec_mixed)) to_draft.clear();
          if (joint_on && !to_draft.empty()) {
            std::vector<const InkDepth*> d;
            for (auto* r : to_draft) d.push_back(&r->dep);
            kk = joint.choose(d, ndec, KM, spec_rows);
            // re-probe at most one request per step: the one longest past its probe interval. With INK_SPEC_GPROBE
            // (default 1) the interval is server-wide: one probe per g_every steps without drafts, doubling (8 .. 64)
            // while probes accept less than one draft. Per request, 4 prose agents probed 4x as often (ctxbench N=4:
            // 18-30 of ~120 steps carried a 2-draft probe, ~34 ms each with the drafter pass).
            bool any = false;
            for (int v : kk) any |= v > 0;
            g_zero = any ? 0 : g_zero + 1;
            int pi = -1, pz = 0;
            for (size_t i = 0; i < to_draft.size(); i++) {
              const int z = to_draft[i]->dep.zero_run - (gprobe ? 0 : to_draft[i]->dep.probe_every);
              if (!kk[i] && z >= 0 && (pi < 0 || z > pz)) { pi = (int)i; pz = z; }
            }
            if (gprobe && (any || g_zero < g_every)) pi = -1;
            if (pi >= 0) { kk[pi] = std::min(KM, 2); probe_id = to_draft[pi]->id; g_zero = 0; }
          }
          // the drafter pass runs for the drafting requests only (the rings are written by every target step)
          std::vector<int> who_d;
          for (size_t i = 0; i < to_draft.size(); i++) {
            Req* r = to_draft[i];
            r->dep.share(&costs[ndec]);
            const int k = joint_on ? kk[i] : r->dep.choose(KM);
            if (!joint_on) kk.push_back(k);
            if (!k) continue;
            kmax = std::max(kmax, k);
            who_d.push_back((int)i);
            an.push_back(r->next); ps.push_back((int)r->fed.size()); sl.push_back(r->slot);
          }
          if (kmax) {
            std::vector<std::vector<int>> out;
            const double t0 = now();
            dr->draft(an, ps, sl, kmax, out);
            tdraft = now() - t0;
            joint.draft_seen((int)who_d.size(), kmax, tdraft);
            if (trace) fprintf(stderr, "TR %.1f draft n=%zu kmax=%d ms=%.1f\n", (now() - tz) * 1e3, who_d.size(), kmax, tdraft * 1e3);
            for (size_t j = 0; j < who_d.size(); j++) to_draft[who_d[j]]->drafts.assign(out[j].begin(), out[j].begin() + kk[who_d[j]]);
          }
        }
        for (size_t i = 0; i < running.size();) {
          Req* r = running[i];
          if (!r->cancelled) { i++; continue; }
          if (r->next != -2) {  // a real cancel: tell the client
            char head[64];
            snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
            send_line(fd, std::string(head) + "\"done\":\"cancelled\",\"p\":" + std::to_string(r->prompt.size()) + ",\"c\":" +
                              std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + "}");
          }
          slots[r->slot].owner = -1;
          slots[r->slot].toks = r->fed;
          slots[r->slot].used = now();
          running.erase(running.begin() + i);
          delete r;
        }
      }
      for (auto* r : running) { slots[r->slot].owner = -1; slots[r->slot].toks.clear(); delete r; }
      for (auto* r : waiting) delete r;
      shutdown(fd, SHUT_RDWR);  // ends the reader's recv
      in_thr.join();
      close(fd);
      fprintf(stderr, "ink_server: client gone after %llu steps; %.3f GiB allocated, footprint %.3f GiB\n", (unsigned long long)steps,
              g.dev.currentAllocatedSize / 1073741824.0, footprint_gib());
    }
  }
  return 0;
}
