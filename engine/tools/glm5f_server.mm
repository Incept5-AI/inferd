// glm5f_server: GLM-5.3-Flash behind inferd's engine socket protocol (tools/server.mm's subset the HTTP front end uses:
// "gen" with tokens / max_tokens / temperature / top_p / top_k / stop / seed, the logits processing fields and
// logprobs of src/core/logits_proc.h, "cancel", "stats", "vocab"), so
// frontend/serve.py serves it unchanged. First serving path (2026-11-20, branch glm5flash): every layer resident
// (src/glm5f_eng.h), continuous batching of decode rows plus prefill chunks in one ragged step, and exact prefix
// resume: a request whose prompt extends a cached slot's processed tokens continues from that slot (agent follow-ups).
//   glm5f_server <model_dir> <socket> [max_running=16] [max_ctx=20480] [slots=max_running*3/2] [prefill_rows=2048]
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <deque>
#include <fstream>
#include <functional>
#include <poll.h>
#include <random>
#include <set>
#include <mach/mach.h>
#include <sys/socket.h>
#include <sys/un.h>
#include "../src/glm5f_eng.h"
#include "../src/core/logits_proc.h"

static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

struct Req {
  long long id;
  std::vector<int> prompt, gen, fed;  // fed: every token whose KV / state is in the slot
  int max_tokens = 256, top_k = 0, slot = -1, cached = 0;
  float temperature = 0.f, top_p = 1.f;
  std::set<int> stop;
  std::mt19937_64 rng{0};
  bool decoding = false, cancelled = false;
  int next = -1;  // the sampled token to feed next (decode)
  uint64_t lh = 1469598103934665603ull;  // INFERD_DEBUG: FNV-1a over every logits row this request sampled from
  int lhn = 0;
  // vLLM's logits processing and logprobs (src/core/logits_proc.h). A request that sets any of them samples on the
  // host from its logits row on every token: never pipelined (G5_PIPE picks are plain greedy only).
  lproc::Params proc;
  lproc::State pst;
  bool plain_greedy() const { return temperature <= 0.f && !proc.needs_row(); }
};
struct Slot { long long owner = -1; std::vector<int> toks, snap; double used = 0; };  // snap: tokens at the state snapshot (a prompt's end)

static void send_line(int fd, const std::string& s) {
  std::string out = s + "\n";
  size_t off = 0;
  while (off < out.size()) {
    ssize_t n = send(fd, out.data() + off, out.size() - off, 0);
    if (n < 0) { if (errno == EINTR || errno == EAGAIN) { poll(nullptr, 0, 1); continue; } return; }
    off += (size_t)n;
  }
}

static int sample(const std::vector<float>& lg, Req& r) {
  if (r.proc.active()) {
    const std::vector<int> stop(r.stop.begin(), r.stop.end());
    return lproc::sample_active(lg.data(), (int)lg.size(), r.proc, r.pst, (int)r.gen.size(), stop.data(),
                                (int)stop.size(), r.temperature, r.top_p, r.top_k, r.rng);
  }
  // top_k off (or above 1,024): the exact contract over the whole vocabulary (src/core/sampling.h). The code below
  // keeps only the 1,024 best candidates, which silently truncated "no limit" before 25 Nov (sampling lane).
  if (r.temperature > 0.f && (r.top_k <= 0 || r.top_k > 1024))
    return lproc::pick(lg.data(), (int)lg.size(), r.temperature, r.top_p, r.top_k, 0, r.rng);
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
  knob::init(argc, argv, "glm5f_server");  // --preset, --print-config (printed once loaded)
  if (argc < 3) { fprintf(stderr, "usage: glm5f_server <model_dir> <socket> [max_running] [max_ctx] [slots] [prefill_rows]\n"); return 1; }
  knob::print_startup(stderr, "glm5f_server");  // the preset's differences from exact and every knob the environment sets
  const int max_running = argc > 3 ? atoi(argv[3]) : 16, max_ctx = argc > 4 ? atoi(argv[4]) : 20480;
  const int nslot = argc > 5 ? atoi(argv[5]) : max_running * 3 / 2, pf_rows = argc > 6 ? atoi(argv[6]) : 2048;
  @autoreleasepool {
    Gpu g("build/core.metallib");
    double t0 = now();
    Checkpoint ck(argv[1]);
    Glm5Flash m(g, ck);
    const int cap = (max_ctx + 255) / 256 * 256;
    G5Engine eng(m, nslot, cap, pf_rows + max_running);
    fprintf(stderr, "glm5f_server: loaded in %.0f s; %d layers resident, %d slots x %d tokens, max_running %d; %.1f GiB allocated (budget %.1f)\n",
            now() - t0, eng.NL, nslot, cap, max_running, g.dev.currentAllocatedSize / 1073741824.0,
            g.dev.recommendedMaxWorkingSetSize / 1073741824.0);
    fprintf(stderr, "glm5f_server: G5_MMA_PF=%d (%s): prefill MLA attention key gather %s\n", G5Engine::mma_pf(),
            knob::set(KN::G5_MMA_PF) ? "set explicitly" : "default", G5Engine::mma_pf() ? "pipelined (glm5f_mmapf)" : "not pipelined");
    fprintf(stderr, "glm5f_server: G5_PF_PHASES=%d (%s): prefill-sized steps %s\n", G5Engine::pf_phases(),
            knob::set(KN::G5_PF_PHASES) ? "set explicitly" : "default",
            G5Engine::pf_phases() >= 3 ? "run independent GEMMs, KDA groups and the shared expert in concurrent phases" :
            G5Engine::pf_phases() == 2 ? "run independent GEMMs and KDA groups in concurrent phases" :
            G5Engine::pf_phases() == 1 ? "run independent GEMMs in concurrent phases" : "serial (off)");
    // G5_PRESIZE=1 (IDEAS #96; 8 users on the 256 GB Studio): size the step scratch now, with the largest steps this
    // configuration can make, so the footprint is final before the first request (with PRETOUCH=1 it is physical too)
    // and a shape that does not fit fails here, not mid-request. Slot 0 takes prompt chunks of prefill_rows until one
    // lies past position 2048 (the long-context paths); that last chunk shares its step with max_running decode rows
    // on other slots (the largest ragged step). Then a lone 63-row chunk (the largest step on the decode-sized paths),
    // then decode-only steps of max_running rows: one on the logits path, two pipelined (both pools). The slots are
    // reset afterwards, as for any new request.
    // G5_FIT_FREE_GIB=N: refuse to serve (exit 3) when the host has less than N GiB free after load and warm-up.
    // G5_ROWCLASS (IDEAS #76, default on): each row class is a step of its own, and a decode step has at most
    // Glm5Flash::fastr() rows (the row-invariant fast paths), so a request's bits never depend on the other requests.
    static const bool rowclass = knob::i(KN::G5_ROWCLASS);
    const int dec_max = rowclass ? Glm5Flash::fastr() : 1 << 30;  // decode rows a step
    if (knob::i(KN::G5_PRESIZE)) {
      const double tw = now();
      int ws = 0;
      @autoreleasepool {
        const int nd = std::min(max_running, nslot - 1);
        std::vector<int> wt(std::max(pf_rows, 4), 1000);
        int p = 0;
        for (;;) {
          const bool last = p >= 2048 || p + 2 * pf_rows + 4 > cap;
          std::vector<G5Engine::Work> W{{0, p, wt.data(), pf_rows}};
          if (last) for (int s = 1; s <= nd; s++) W.push_back({s, 0, wt.data(), 1});
          eng.step(W);
          ws++, p += pf_rows;
          if (last) break;
        }
        // A chunk of fewer than 64 rows takes the decode-sized paths (LatentMqaDecode, the multi-launch top-512 select),
        // whose partials scratch grows with the step's rows (4.1 MiB a row at full key lists): a follow-up turn's or a
        // prompt's tail chunk of 17-63 rows needs more than the decode step sizes (srv1 23 Nov: one 182.2 MiB growth
        // after "listening" = a 44-row chunk). Size it with the largest such chunk, alone, past position 2048.
        if (const int sr = std::min(63, pf_rows); sr > std::min(nd, dec_max) && p + sr + 4 <= cap) {
          std::vector<G5Engine::Work> S{{0, p, wt.data(), sr}};
          eng.step(S);
          ws++, p += sr;
        }
        std::vector<G5Engine::Work> W;
        W.push_back({0, p, wt.data(), 1});
        for (int s = 1; s < std::max(std::min(nd, dec_max), 1); s++) W.push_back({s, 1, wt.data(), 1});
        eng.step(W);
        ws++;
        if (knob::i(KN::G5_PIPE) && !Enc::prof && max_running <= 64) {
          BufRef pa(g.alloc((size_t)max_running * 4 + 16)), pb(g.alloc((size_t)max_running * 4 + 16)), pc(g.alloc((size_t)max_running * 4 + 16));
          for (size_t i = 0; i < W.size(); i++) pa.ptr<int>()[i] = 1000, W[i].pos0++, W[i].toks = nullptr;
          eng.step(W, &pa, &pb);
          for (auto& w : W) w.pos0++;
          eng.step(W, &pb, &pc);
          eng.wait_last();
          ws += 2;
          g.release(pa.buf), g.release(pb.buf), g.release(pc.buf);
        }
        for (int s = 0; s <= nd; s++) eng.reset_slot(s);
      }  // the pool: buffers replaced while the scratch grew are freed here
      size_t nb = 0;
      const size_t live = eng.scratch_live(&nb);
      fprintf(stderr, "glm5f_server: step scratch pre-sized: %.2f GiB in %zu buffers (%d warm-up steps, %.1f s; max_running %d, "
              "prefill_rows %d, %d slots x %d); %.1f GiB allocated\n", live / 1073741824.0, nb, ws, now() - tw, max_running,
              pf_rows, nslot, cap, g.dev.currentAllocatedSize / 1073741824.0);
    }
    if (const int need = knob::i(KN::G5_FIT_FREE_GIB)) {
      vm_statistics64_data_t vs;
      mach_msg_type_number_t cnt = HOST_VM_INFO64_COUNT;
      vm_size_t pg = 16384;
      host_page_size(mach_host_self(), &pg);
      if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &cnt) == KERN_SUCCESS) {
        const double fr = (double)(vs.free_count - vs.speculative_count) * pg / 1073741824.0;
        fprintf(stderr, "glm5f_server: %.1f GiB free after load (G5_FIT_FREE_GIB %d)\n", fr, need);
        if (fr < need) {
          fprintf(stderr, "glm5f_server: DOES NOT FIT: %.1f GiB free < %d after load (max_running %d, %d slots x %d, prefill_rows %d): "
                  "not serving\n", fr, need, max_running, nslot, cap, pf_rows);
          return 3;
        }
      }
    }
    std::vector<Slot> slots(nslot);
    const bool no_snap = knob::present(KN::G5_NO_SNAP);
    // IDEAS #91: the snapshot point. GLM's template renders an earlier assistant turn as <think>{reasoning}</think>{answer}
    // when its text contains </think> (models emit it in thinking-off replies), so the next prompt keeps every token of
    // this one except its final </think>: a prompt-end snapshot never matches again and the agent re-prefilled its whole
    // context. The start of the prompt's last chunk is still a prefix (state copied on the host between steps: no bits
    // change); resuming there re-feeds that chunk (a follow-up's few tokens, a fresh prompt's <= prefill_rows).
    const bool snap_chunk = !no_snap && knob::i(KN::G5_SNAP_CHUNK);
    auto snap_before = [&](int slot, const std::vector<int>& prompt, int pos) {  // before the chunk [pos, end) runs
      if (pos > 0) eng.snap(slot, true);  // pos 0: nothing to keep (an empty snapshot never matches)
      slots[slot].snap.assign(prompt.begin(), prompt.begin() + pos);
    };
    // Pipelined greedy decode (refactor P19j, G5_PIPE, the submission shape of glm5f_test dcbench): while every running
    // request decodes greedily and the batch is unchanged, step n + 1 (its tokens = step n's GPU picks, no logits copy)
    // is committed before step n's picks are read. A request that finishes on step n's pick was fed that pick by step
    // n + 1, so its slot's tokens include it (prefix resume stays exact). Anything else (an admission, a cancel, a
    // sampled request, a finish, a last max_tokens pick, the context end) drains first: wait, take the in-flight step's picks, then the
    // logits path. Bits: the same step kernels, and row_argmax keeps the host's lowest-index tie rule.
    static const bool pipe_on = knob::i(KN::G5_PIPE) && !Enc::prof && max_running <= 64;
    BufRef ring[2] = {BufRef(g.alloc((size_t)max_running * 4 + 16)), BufRef(g.alloc((size_t)max_running * 4 + 16))},
           first(g.alloc((size_t)max_running * 4 + 16));
    knob::print_if_requested();
    int ls = socket(AF_UNIX, SOCK_STREAM, 0);
    sockaddr_un addr{};
    addr.sun_family = AF_UNIX;
    strncpy(addr.sun_path, argv[2], sizeof addr.sun_path - 1);
    unlink(argv[2]);
    if (bind(ls, (sockaddr*)&addr, sizeof addr) || listen(ls, 4)) { perror("socket"); return 1; }
    fprintf(stderr, "glm5f_server: listening on %s\n", argv[2]);
    for (;;) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      std::string inbuf;
      // A reader thread takes everything the client sends as it arrives (22 Nov; tools/server.mm's shape): one recv per
      // engine step through macOS's 8 KB AF_UNIX buffer spread a 60 KB request over ~8 steps and delayed admissions.
      std::mutex in_mu;
      std::condition_variable in_cv;
      std::string in_shared;
      bool in_eof = false;
      std::thread reader([&] {
        char b[1 << 16];
        for (;;) {
          const ssize_t n = recv(fd, b, sizeof b, 0);
          if (n < 0 && errno == EINTR) continue;
          std::lock_guard<std::mutex> lk(in_mu);
          if (n <= 0) { in_eof = true; in_cv.notify_one(); return; }
          in_shared.append(b, (size_t)n);
          if (memchr(b, '\n', (size_t)n)) in_cv.notify_one();
        }
      });
      std::deque<Req*> waiting;
      std::vector<Req*> running;
      bool alive = true;
      uint64_t steps = 0, psteps = 0, packed_steps = 0, packed_chunks = 0;
      std::vector<Req*> pw;  // the in-flight pipelined step's rows (nullptr: finished, its pick is ignored)
      bool pin = false;      // a pipelined step is in flight; its picks go to ring[pk]
      int pk = 0;
      // A sampled token for r: stream it, or finish r (stop / length). Returns true when r finished.
      // row: the logits row t was sampled from (logprobs; null on the pipelined path, which logprobs requests never take).
      auto emit = [&](Req* r, int t, const std::vector<float>* row = nullptr) {
        char head[64];
        snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
        std::string why;
        if (r->stop.count(t)) why = "stop";
        else {
          r->gen.push_back(t);
          r->pst.note(r->proc, t);
          std::string lp;
          if (r->proc.logprobs >= 0 && row) {
            const float* x = row->data();
            lp = lproc::logprob_json([x](int i) { return x[i]; }, (int)row->size(), t, r->proc.logprobs);
          }
          send_line(fd, std::string(head) + "\"t\":[" + std::to_string(t) + "]" + lp + "}");
          if ((int)r->gen.size() >= r->max_tokens) why = "length";
          else if ((int)r->fed.size() + 1 >= cap) why = "length";
        }
        if (why.empty()) { r->next = t; return false; }
        if (knob::present(KN::INFERD_DEBUG))  // alone-vs-together checks: equal hashes = equal logits bytes on the logits path
          fprintf(stderr, "g5srv req %lld: p %zu c %zu cached %d logits_hash %016llx over %d rows\n", r->id, r->prompt.size(),
                  r->gen.size(), r->cached, (unsigned long long)r->lh, r->lhn);
        std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                           ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":0";
        if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
        send_line(fd, done + "}");
        r->cancelled = true;  // finished: released below
        r->next = -2;
        return true;
      };
      // Take the picks of the pipelined step whose rows are pw (in ring[k]). ahead: the next pipelined step (the same
      // rows) is already committed, so it feeds each pick: a request finishing here keeps that token in its slot.
      auto take = [&](int k, bool ahead) {
        for (size_t i = 0; i < pw.size(); i++) {
          Req* r = pw[i];
          if (!r) continue;
          r->fed.push_back(r->next);
          if (r->cancelled) { if (ahead) pw[i] = nullptr; continue; }
          const int t = ring[k].ptr<int>()[i];
          if (emit(r, t) && ahead) { r->fed.push_back(t); pw[i] = nullptr; }
        }
      };
      auto drain = [&]() {
        if (!pin) return;
        eng.wait_last();
        take(pk, false);
        pw.clear();
        pin = false;
      };
      // One autorelease pool per iteration (23 Nov): a step's command buffers are autoreleased and retain every buffer
      // bound to them, so under the one pool around main() a replaced scratch buffer was never freed: the 8-user server
      // on the 256 GB Studio grew by the sum of every scratch buffer ever made (253 allocations, 13.5 GiB).
      while (alive) @autoreleasepool {
        // Take whatever the reader has (block only when idle, until a whole line or the end arrives).
        const bool idle = waiting.empty() && running.empty() && !pin;
        bool eof = false;
        {
          std::unique_lock<std::mutex> lk(in_mu);
          if (idle) in_cv.wait(lk, [&] { return in_eof || in_shared.find('\n') != std::string::npos; });
          inbuf += in_shared;
          in_shared.clear();
          eof = in_eof;
        }
        if (eof && inbuf.find('\n') == std::string::npos) { alive = false; break; }
        for (size_t nl; (nl = inbuf.find('\n')) != std::string::npos;) {
          std::string line = inbuf.substr(0, nl);
          inbuf.erase(0, nl + 1);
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
            send_line(fd, std::string(head) + "\"done\":\"error: not supported by glm5f_server yet\",\"p\":0,\"c\":0,\"cached\":0}");
            continue;
          }
          Req* r = new Req;
          r->id = id;
          for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.n);
          if (v.has("max_tokens")) r->max_tokens = (int)v["max_tokens"].n;
          if (v.has("temperature")) r->temperature = (float)v["temperature"].n;
          if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
          if (v.has("top_k")) r->top_k = (int)v["top_k"].n;
          // seed: exactly (i64: negative and > 2^53 seeds used to collapse through a double); unseeded requests get a
          // per-id seed (lproc::default_seed, the core scheduler's rule) instead of 0, so n > 1 choices and repeated
          // unseeded requests are distinct draws (sampling lane, 25 Nov).
          // IDEAS #114: a seed outside int64 (serve.py's seed + k for n > 1) or a non-integral one used to throw out of the
          // read loop and stop the server; lproc::seed_of reduces any integer modulo 2^64 and refuses the rest.
          uint64_t seed = lproc::default_seed((uint64_t)id);
          if (v.has("seed")) {
            if (const std::string bad = lproc::seed_of(v["seed"], seed); !bad.empty()) {
              send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
              delete r;
              continue;
            }
          }
          r->rng.seed(seed);
          for (auto& t : v["stop"].a) r->stop.insert((int)t.n);
          if (const std::string bad = lproc::parse(v, r->proc, m.V); !bad.empty()) {  // honoured or refused, never dropped
            send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
            delete r;
            continue;
          }
          r->pst.init(r->proc, r->prompt, m.V);
          if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens > cap) {
            send_line(fd, std::string(head) + "\"done\":\"error: prompt too long for max_context\",\"p\":0,\"c\":0,\"cached\":0}");
            delete r;
            continue;
          }
          waiting.push_back(r);
        }
        if (!alive) break;
        // Admission: the longest cached slot whose tokens the prompt extends; else a free slot (LRU).
        while (!waiting.empty() && (int)running.size() < max_running) {
          Req* r = waiting.front();
          if (r->cancelled) { waiting.pop_front(); delete r; continue; }
          int best = -1, best_len = 0, lru = -1, from_snap = 0;
          for (int s = 0; s < nslot; s++) {
            if (slots[s].owner != -1) continue;
            for (int k = 0; k < 2; k++) {  // the live tokens, or the prompt-end snapshot (the chat template re-renders
              const auto& t = k ? slots[s].snap : slots[s].toks;  // the previous reply, so follow-ups diverge there)
              if (!t.empty() && t.size() < r->prompt.size() && (int)t.size() > best_len &&
                  std::equal(t.begin(), t.end(), r->prompt.begin())) { best = s; best_len = (int)t.size(); from_snap = k; }
            }
            if (lru < 0 || slots[s].used < slots[lru].used) lru = s;
          }
          if (best < 0 && lru < 0) break;
          drain();  // the in-flight step may still write slot state
          const int s = best >= 0 ? best : lru;
          slots[s].owner = r->id;
          r->slot = s;
          if (best >= 0 && from_snap) { eng.snap(s, false); r->fed = slots[s].snap; r->cached = best_len; }
          else if (best >= 0) { r->fed = slots[s].toks; r->cached = best_len; }
          else { r->fed.clear(); eng.reset_slot(s); slots[s].toks.clear(); slots[s].snap.clear(); }
          waiting.pop_front();
          running.push_back(r);
        }
        if (running.empty() && !pin) continue;
        if (pipe_on) {
          bool ok = !running.empty() && (int)running.size() <= dec_max;
          for (auto* r : running) ok = ok && r->decoding && !r->cancelled && r->plain_greedy() && (int)r->fed.size() + 3 < cap;
          // A row whose in-flight pick is its last (max_tokens) is not fed ahead: drain instead, so its slot ends where
          // the logits path's does (prefix resume = the same bits as G5_PIPE=0; 22 Nov L2 gate, request 11). A stop
          // token cannot be known ahead: that row's slot keeps the fed-ahead stop token (state and tokens agree).
          bool last = false;
          if (pin) for (auto* r : running) last = last || (int)r->gen.size() + 1 >= r->max_tokens;
          if (pin && !(ok && !last && pw == running)) drain();  // the batch changed (pw holds nullptr for a finished row)
          else if (ok) {
            std::vector<G5Engine::Work> W;
            for (auto* r : running) W.push_back({r->slot, (int)r->fed.size() + (pin ? 1 : 0), nullptr, 1});
            if (!pin) {  // the first pipelined step: the host's tokens
              for (size_t i = 0; i < running.size(); i++) first.ptr<int>()[i] = running[i]->next;
              eng.step(W, &first, &ring[0]);
              pw = running, pk = 0, pin = true;
            } else {
              eng.step(W, &ring[pk], &ring[pk ^ 1]);
              eng.wait_prev();  // the previous step is done: take its picks while this one runs
              take(pk, true);
              pk ^= 1;
            }
            steps++, psteps++;
          }
        }
        if (pin) goto release;
        if (running.empty()) continue;
        {
        // One step: every decoding request's token, then prefill chunks up to pf_rows.
        // G5_ROWCLASS=1 (IDEAS #76; Inkling's and Hy4's fix): each ROW CLASS is a step of its own. The decode rows form one
        // step (the fast paths: a row's bits do not depend on the other rows), and ONE prefilling request (the oldest)
        // feeds one chunk of min(left, pf_rows) rows alone, so a prompt's chunk boundaries and its steps' kernels are
        // the ones it gets when it is the only request: staggered replies equal alone replies. More decoders than
        // G5_FASTR rows take several decode steps (above it a step leaves the row-invariant fast paths). 0: one ragged
        // step whose kernels follow its total rows and whose prefill budget is shared (chunk sizes depend on company).
        static const bool dbg = knob::present(KN::INFERD_DEBUG);
        std::vector<int> owned;  // decode tokens need storage that outlives the steps
        owned.reserve(running.size());
        for (auto* r : running) {
          if (r->cancelled || !r->decoding) continue;
          owned.push_back(r->next);
        }
        auto run = [&](std::vector<G5Engine::Work>& W, std::vector<Req*>& who) {
          if (W.empty()) return;
          const double t0 = dbg ? now() : 0;
          std::vector<std::vector<float>> lg = eng.step(W);
          steps++;
          if (dbg) {  // IDEAS #81: served step sizes (decode rows + each prefill chunk) and their wall time
            std::string ch; int nd = 0;
            for (size_t i = 0; i < W.size(); i++) {
              if (who[i]->decoding) { nd++; continue; }
              ch += (ch.empty() ? "" : ",") + std::to_string(W[i].pos0) + "+" + std::to_string(W[i].n);
            }
            fprintf(stderr, "g5srv step: decode %d, prefill [%s], %.1f ms\n", nd, ch.c_str(), (now() - t0) * 1e3);
          }
          for (size_t i = 0; i < W.size(); i++) {
            Req* r = who[i];
            for (int j = 0; j < W[i].n; j++) r->fed.push_back(W[i].toks[j]);
            if (!r->decoding && r->fed.size() < r->prompt.size()) continue;  // more prompt to go
            if (!r->decoding && !no_snap && !snap_chunk) { eng.snap(r->slot, true); slots[r->slot].snap = r->prompt; }
            r->decoding = true;
            if (dbg) {
              const unsigned char* b = (const unsigned char*)lg[i].data();
              for (size_t q = 0; q < lg[i].size() * sizeof(float); q++) r->lh = (r->lh ^ b[q]) * 1099511628211ull;
              r->lhn++;
            }
            emit(r, sample(lg[i], *r), &lg[i]);
          }
        };
        std::vector<G5Engine::Work> W;
        std::vector<Req*> who;
        int oi = 0, budget = pf_rows;
        if (rowclass) {
          Req* pf = nullptr;  // the oldest request still prefilling (it was not decoding when this iteration began)
          for (auto* r : running) {
            if (r->cancelled) continue;
            if (r->decoding) {
              W.push_back({r->slot, (int)r->fed.size(), &owned[oi++], 1}); who.push_back(r);
              if ((int)W.size() == dec_max) { run(W, who); W.clear(); who.clear(); }  // more decoders than one fast step takes
            } else if (!pf) pf = r;
          }
          run(W, who);
          if (pf) {
            const int pos = (int)pf->fed.size(), n = std::min((int)pf->prompt.size() - pos, pf_rows);
            std::vector<G5Engine::Work> W2{{pf->slot, pos, pf->prompt.data() + pos, n}};
            std::vector<Req*> who2{pf};
            if (snap_chunk && n > 0 && pos + n == (int)pf->prompt.size()) snap_before(pf->slot, pf->prompt, pos);
            // G5_CLASS_PACK=1 (default; 0 = one request's chunk a step): the chunk step also takes other prefilling requests' chunks, in turn order, each
            // cut exactly as when its request is alone (min(left, prefill_rows), its own positions), each > 64 rows, and
            // within prefill_rows. Alone, a chunk of <= 64 rows takes the decode-sized routes (LatentMqaDecode, GPU MoE,
            // the "small" mHC / router, qmm bm32 / qmvf); packed it would take the prefill routes: other bits. Above 64
            // rows a lone chunk already takes the prefill routes, so packing keeps its kernels (glm5f_test packstep).
            // packstep (studio-256, 23 Nov): 35 / 35 chunks of 65..600 rows byte-identical packed vs alone at any
            // step offset, short and long positions mixed; 5 / 5 chunks of 16..64 rows differ.
            static const bool pack = knob::i(KN::G5_CLASS_PACK);
            if (pack && n > 64) {
              int rows = n;
              for (auto* r : running) {
                if (r == pf || r->cancelled || r->decoding) continue;
                const int p2 = (int)r->fed.size(), n2 = std::min((int)r->prompt.size() - p2, pf_rows);
                if (n2 <= 64 || rows + n2 > pf_rows) continue;
                if (snap_chunk && p2 + n2 == (int)r->prompt.size()) snap_before(r->slot, r->prompt, p2);  // as alone (G5_SNAP_CHUNK)
                W2.push_back({r->slot, p2, r->prompt.data() + p2, n2});
                who2.push_back(r);
                rows += n2;
              }
              if (W2.size() > 1) {
                packed_steps++, packed_chunks += W2.size();
                if (dbg) fprintf(stderr, "g5srv pack: %zu chunks, %d rows\n", W2.size(), rows);
              }
            }
            if (n > 0) run(W2, who2);
          }
        } else {
          for (auto* r : running) {
            if (r->cancelled) continue;
            if (r->decoding) { W.push_back({r->slot, (int)r->fed.size(), &owned[oi++], 1}); who.push_back(r); continue; }
            const int pos = (int)r->fed.size(), left = (int)r->prompt.size() - pos;
            const int n = std::min(left, budget);
            if (n <= 0) continue;
            budget -= n;
            if (snap_chunk && pos + n == (int)r->prompt.size()) snap_before(r->slot, r->prompt, pos);  // no step in flight
            W.push_back({r->slot, pos, r->prompt.data() + pos, n});
            who.push_back(r);
          }
          run(W, who);
        }
        }
      release:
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
      if (pin) { eng.wait_last(); pw.clear(); pin = false; }
      for (auto* r : running) { slots[r->slot].owner = -1; slots[r->slot].toks.clear(); delete r; }
      for (auto* r : waiting) delete r;
      shutdown(fd, SHUT_RDWR);  // ends the reader's recv if the client is still connected
      reader.join();
      close(fd);
      fprintf(stderr, "glm5f_server: client gone after %llu steps (%llu pipelined, %llu packed chunk steps of %llu chunks)\n",
              (unsigned long long)steps, (unsigned long long)psteps, (unsigned long long)packed_steps,
              (unsigned long long)packed_chunks);
    }
  }
  return 0;
}
