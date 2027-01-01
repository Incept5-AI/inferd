// inferd (spark): the engine behind a Unix socket, speaking the same newline-delimited JSON protocol as the Studio
// engine (engine/tools/server.mm), so the same OpenAI front end (frontend/serve.py) drives it:
//   in:  {"op":"gen","id":N,"tokens":[...],"max_tokens":N,"temperature":T,"stop":[ids...],...}  {"op":"cancel","id":N}
//        optional sampling fields (sampler.h): top_p top_k min_p repetition_penalty presence_penalty frequency_penalty
//        min_tokens seed logit_bias [[id,bias],...] vocab (tokenizer size: ids at or above it are never sampled)
//   out: {"id":N,"t":[tok,...]} per step with output, then {"id":N,"done":"stop|length|cancelled|error: ...",
//        "p":prompt_tokens,"c":completion_tokens,"cached":K}
// Other ops (ctx_*, session_*, stats, vocab) are answered "ok"/ignored.
// usage: inferd <model_dir> <socket> [draft_dir|-]   env: MAX_SEQS (32), KV_GB (60), STATE, PREFILL_CHUNK, ...
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <unistd.h>

#include <condition_variable>
#include <mutex>
#include <thread>

#if defined(__has_include) && __has_include(<mongrelkv.h>)
#define MONGRELKV_STATIC
#define MONGRELKV_IMPLEMENTATION
#endif
#include "../src/json.h"
#include "../src/scheduler.h"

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

struct Inbox {
  std::mutex mu;
  std::condition_variable cv;
  std::deque<JVal> q;
  bool closed = false;
};

int main(int argc, char** argv) {
  if (argc < 3) {
    fprintf(stderr, "usage: inferd <model_dir> <socket> [draft_dir|-]\n");
    return 1;
  }
  signal(SIGPIPE, SIG_IGN);
  int max_seqs = env_int("MAX_SEQS", 32);
  std::string ddir = argc > 3 ? argv[3] : "-";
#ifdef FN
  int blk = ddir != "-" ? env_int("DRAFT_BLOCK", 7) : 1;
#elif defined(GL)
  int blk = ddir != "-" ? env_int("DRAFT_BLOCK", 16) : 1;  // Meta's DFlash2 assistant: block 16
#else
  int blk = ddir != "-" ? env_int("DRAFT_BLOCK", 8) : 1;
#endif
#ifdef DS  // [MTP] rank 1 runs with '-' but takes rank 0's verify blocks: size rows / logits as rank 0 does (DS_MTP=1)
  if (ddir == "-" && env_int("DS_MTP", 0)) blk = env_int("DRAFT_BLOCK", 8);
#endif
  int max_rows = std::max({env_int("PREFILL_CHUNK", 2048), env_int("PREFILL_SOLO", 0), max_seqs * blk}) + max_seqs * blk;
  Model m;
#ifdef DS  // DeepSeek V4.1 (the development notes): <model_dir> is the EXL3 pack; Engram tables and hash tables from the env
  // [MTP] 'mtp': the checkpoint's DSpark drafter (ds_mtp.h); rank 1 needs DS_MTP=1 in its own environment
  if (ddir != "-" && ddir != "mtp") DIE("DeepSeek speculation: pass 'mtp' (DSpark, the pack's mtp.* blocks) or '-'");
  if (ddir == "mtp") setenv("DS_MTP", "1", 1);
  m.load(argv[1], getenv("DS_RELEASE") ? getenv("DS_RELEASE") : "", getenv("DS_META") ? getenv("DS_META") : "",
         max_rows, std::max(max_seqs * blk + max_seqs, 64), max_seqs, env_int("MAX_CTX", 32768), env_int("SNAPSHOTS", 40),
         -1);  // paged compressed rows: KV_GB GiB of pages (unset: every slot at MAX_CTX)
  if (m.rank > 0) {
    m.follow();
    return 0;
  }
#else
  m.load(argv[1], max_rows, std::max(max_seqs * blk + max_seqs, 64), max_seqs, (size_t)env_int("KV_GB", 52) << 30,
         env_int("SNAPSHOTS", 48));
#endif
#ifdef FN
  if (m.ep_rank > 0) {
    m.follow();
    return 0;
  }
#endif
  Drafter* dr = nullptr;
  if (ddir != "-") {
#ifdef FN
    if (ddir != "mtp") DIE("Flash-Next speculation: pass 'mtp' as the draft argument");
#elif defined(INK)
    if (ddir != "mtp") DIE("Inkling speculation: pass 'mtp' as the draft argument (DSpark, mtp.safetensors)");
#elif defined(GL)
    m.enable_spec();  // the drafter's context taps (P2)
#elif defined(DS)
    // [MTP] the drafter was loaded with the model (DsModel::mtp); Drafter is its scheduler shim (ds_drafter.h)
#else
    m.enable_capture({5, 19, 33, 47, 61});
#endif
    dr = new Drafter();
    dr->load(ddir, m, max_seqs, std::min(max_rows, 4096));
  }
  SchedSink sink;
  sink.tokens = [](long id, const std::vector<int>& t) {
    std::string s = "{\"id\":" + std::to_string(id) + ",\"t\":[";
    for (size_t i = 0; i < t.size(); i++) s += (i ? "," : "") + std::to_string(t[i]);
    send_line(s + "]}");
  };
  sink.done = [](long id, const std::string& why, int p, int c, int cached) {
    send_line("{\"id\":" + std::to_string(id) + ",\"done\":" + jstr(why) + ",\"p\":" + std::to_string(p) +
              ",\"c\":" + std::to_string(c) + ",\"cached\":" + std::to_string(cached) + "}");
  };
  Scheduler sch(m, dr, sink);
#ifdef INFERD_CUDA_HAS_MONGRELKV
  {
    std::string mk_err;
    if (!inferd::cuda_mk::init_policy_from_env(argv[1], inferd::cuda_mk::global_policy(), mk_err)) {
      fprintf(stderr, "inferd: MongrelKV configuration error: %s\n", mk_err.c_str());
      return 1;
    }
    if (inferd::cuda_mk::global_policy().enabled()) {
      fprintf(stderr, "inferd: MongrelKV opt-in CUDA hydration enabled (%zu allowed dir(s))\n",
              inferd::cuda_mk::global_policy().allowed_dirs.size());
    }
  }
#endif

  // socket; image embeds files are read from its directory (the front end's run dir)
  const std::string sock_path = argv[2];
  const std::string run_dir = sock_path.find('/') == std::string::npos ? "." : sock_path.substr(0, sock_path.rfind('/'));
  unlink(argv[2]);
  int ls = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un addr{};
  addr.sun_family = AF_UNIX;
  strncpy(addr.sun_path, argv[2], sizeof(addr.sun_path) - 1);
  if (bind(ls, (sockaddr*)&addr, sizeof addr) < 0 || listen(ls, 4) < 0) DIE("bind/listen %s", argv[2]);
  chmod(argv[2], 0600);
  fprintf(stderr, "inferd: listening on %s (max_seqs %d, spec %s, block %d)\n", argv[2], max_seqs,
          dr ? (ddir == "mtp" ? "MTP" : "DFlash2") : "off", blk);

  Inbox inbox;
  static const bool step_log_arrive = getenv("STEP_LOG") && atoi(getenv("STEP_LOG"));
  std::thread acceptor([&] {
    while (true) {
      int fd = accept(ls, nullptr, nullptr);
      if (fd < 0) continue;
      {
        std::lock_guard<std::mutex> lk(g_wmu);
        if (g_fd >= 0) close(g_fd);
        g_fd = fd;
      }
      fprintf(stderr, "inferd: client connected\n");
      std::string buf;
      char tmp[1 << 16];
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
            if (step_log_arrive && v["op"].s == "gen")  // pf082s STEP_LOG=1: when each request reached the engine (wall)
              fprintf(stderr, "steplog-arrive id %ld wall %.4f bytes %zu\n", (long)v["id"].i(),
                      std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count(), line.size());
            std::lock_guard<std::mutex> lk(inbox.mu);
            inbox.q.push_back(std::move(v));
          } catch (std::exception& e) {
            fprintf(stderr, "inferd: bad line: %s\n", e.what());
          }
          inbox.cv.notify_one();
        }
      }
      fprintf(stderr, "inferd: client disconnected\n");
      {
        std::lock_guard<std::mutex> lk(g_wmu);
        if (g_fd == fd) g_fd = -1;
        close(fd);
      }
      // cancel everything of the departed client
      std::lock_guard<std::mutex> lk(inbox.mu);
      JVal c;
      c.t = JVal::OBJ;
      c.o["op"].t = JVal::STR;
      c.o["op"].s = "cancel_all";
      inbox.q.push_back(c);
      inbox.cv.notify_one();
    }
  });

  auto t_log = Scheduler::now();
  long last_emitted = 0;
  // STATS_IDLE=1 (2026-11-26): one line per burst (when the scheduler goes idle): tokens, verify cycles, accepted tokens
  // per cycle, steps and the sampler's share; for A/B runs where each benchmark cell ends idle.
  const bool stats_idle = env_int("STATS_IDLE", 0);
  long si_emit = 0, si_cyc = 0, si_steps = 0;
  double si_t = Scheduler::now();
  while (true) {
    std::deque<JVal> msgs;
    {
      std::unique_lock<std::mutex> lk(inbox.mu);
      if (sch.idle()) {
#if defined(FN) || defined(DS)
        // snapshot tier (0.8.3): an idle engine still wakes for the expiry timer (SNAP_SWEEP_S), nothing else
        while (!inbox.cv.wait_for(lk, std::chrono::seconds(30), [&] { return !inbox.q.empty(); })) {
          lk.unlock();
          sch.m.tier_tick();
          lk.lock();
        }
#else
        inbox.cv.wait(lk, [&] { return !inbox.q.empty(); });
#endif
        si_t = Scheduler::now();  // STATS_IDLE: a burst starts
      }
      msgs.swap(inbox.q);
    }
    for (auto& v : msgs) {
      const std::string& op = v["op"].s;
      long id = v["id"].i();
      if (op == "gen") {
        auto r = std::make_shared<Req>();
        r->id = id;
        for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.i());
        r->max_tokens = (int)v["max_tokens"].i(256);
        r->temperature = (float)v["temperature"].f(0);
        // sampling (sampler.h): vLLM's fields, neutral when absent
        r->top_p = (float)v["top_p"].f(1);
        r->top_k = (int)v["top_k"].i(0);
        r->min_p = (float)v["min_p"].f(0);
        r->rep = (float)v["repetition_penalty"].f(1);
        r->pres = (float)v["presence_penalty"].f(0);
        r->freq = (float)v["frequency_penalty"].f(0);
        r->min_tokens = (int)v["min_tokens"].i(0);
        r->vlim = (int)v["vocab"].i(0);
        for (auto& e : v["logit_bias"].a)
          if (e.a.size() == 2) r->bias.push_back({(int)e.a[0].i(), (float)e.a[1].f()});
        if (r->top_p <= 0.f || r->top_p > 1.f) r->top_p = 1.f;
        if (r->top_k < 0) r->top_k = 0;
        if (r->rep <= 0.f) r->rep = 1.f;
        if (v.has("seed")) {  // JSON numbers are doubles: the seed is the value's integer part (sampler.h seed_key)
          r->seed = (uint64_t)(int64_t)v["seed"].f(0);
          r->seeded = true;
          seed_key(r->seed, r->seed0, r->seed1);
        }
        for (auto& t : v["stop"].a) r->stop.insert((int)t.i());
        if (v.has("think_budget")) {  // thinking budget {"at":A,"end":E,"force":[ids]} (thinkstop; src/scheduler.h Req)
          auto& b = v["think_budget"];
          r->tb_at = (int)b["at"].i(-1);
          r->tb_end = (int)b["end"].i(-1);
          for (auto& t : b["force"].a) r->tb_force.push_back((int)t.i());
          if (r->tb_at < 0 || r->tb_force.empty() || r->tb_force.size() > 64 || r->tb_force.back() != r->tb_end) {
            sink.done(id, "error: bad request: think_budget must be {\"at\": N >= 0, \"end\": id, \"force\": [1..64 ids ending with end]}", 0, 0, 0);
            continue;
          }
        }
        for (auto& t : v["snap_at"].a) r->snap_at.push_back((int)t.i());
        r->gen_snap = v.has("gen_snap");
        if (v.has("mongrel_kv") && v["mongrel_kv"].i() != 0) {
          r->mongrel_kv = true;
          r->snap_at.clear();
          r->gen_snap = false;
          const long pfx_raw = v["mongrel_kv_prefix_tokens"].i(0);
          r->mongrel_kv_prefix_tokens =
              (pfx_raw < 0 || pfx_raw > std::numeric_limits<int>::max()) ? -1 : (int)pfx_raw;
          if (v.has("mongrel_kv_salt")) r->mongrel_kv_salt = v["mongrel_kv_salt"].s;
          if (v.has("mongrel_kv_sys_sha")) r->mongrel_kv_sys_sha = v["mongrel_kv_sys_sha"].s;
          bool mk_spec_bad = false;
          if (v.has("mongrel_kv_pages")) {
            for (const auto& pv : v["mongrel_kv_pages"].a) {
              CudaMongrelKvPageSpec ps;
              if (pv.has("path")) ps.path = pv["path"].s;
              if (pv.has("manifest_path")) ps.manifest_path = pv["manifest_path"].s;
              if (pv.has("raw_path")) ps.raw_path = pv["raw_path"].s;
              if (pv.has("pos_offset")) {
                const long po = pv["pos_offset"].i(-1);
                if (po < 0 || po > 0xFFFFFFFFL) { mk_spec_bad = true; break; }
                ps.has_pos_offset = true;
                ps.pos_offset = (uint32_t)po;
              }
              if (pv.has("expected_crc32")) {
                const long crc = pv["expected_crc32"].i(-1);
                if (crc < 0 || crc > 0xFFFFFFFFL) { mk_spec_bad = true; break; }
                ps.has_expected_crc32 = true;
                ps.expected_crc32 = (uint32_t)crc;
              }
              if (pv.has("expected_sha256")) ps.expected_sha256 = pv["expected_sha256"].s;
              if (pv.has("expected_system_prompt_sha256")) ps.expected_system_prompt_sha256 = pv["expected_system_prompt_sha256"].s;
              if (pv.has("expected_base_fingerprint")) ps.expected_base_fingerprint = pv["expected_base_fingerprint"].s;
              if (pv.has("expected_model_fingerprint")) ps.expected_model_fingerprint = pv["expected_model_fingerprint"].s;
              if (pv.has("expected_tokenizer_fingerprint")) ps.expected_tokenizer_fingerprint = pv["expected_tokenizer_fingerprint"].s;
              if (pv.has("expected_adapter_fingerprint")) ps.expected_adapter_fingerprint = pv["expected_adapter_fingerprint"].s;
              if (pv.has("expected_prefix_token_sha256")) ps.expected_prefix_token_sha256 = pv["expected_prefix_token_sha256"].s;
              if (pv.has("tenant_id")) ps.tenant_id = pv["tenant_id"].s;
              r->mongrel_kv_pages.push_back(std::move(ps));
            }
          }
          if (mk_spec_bad) r->mongrel_kv_prefix_tokens = -1;
        }
        if (v.has("max_context")) {
          long mc = v["max_context"].i();
          long eff_p = (long)r->prompt.size() + (r->mongrel_kv ? std::max(0L, (long)r->mongrel_kv_prefix_tokens) : 0L);
          if (mc > 0 && eff_p + r->max_tokens > mc) r->max_tokens = std::max(1L, mc - eff_p);
        }
#ifdef GL
        if (v.has("ctx")) {  // Glimmer takes inline embeds (the shared Mac front end sends them; see below)
#else
        if (v.has("ctx") || v.has("embeds")) {
#endif
          sink.done(id, "error: unsupported request (contexts / inline embeds not implemented in inferd-spark)", 0, 0, 0);
          continue;
        }
        // images (2026-11-26): prompt ids >= vocab are image rows; their bf16 input embeddings, in prompt order, are
        // in "embeds_file" (written by the front end into the run directory, removed here); "mrope" [P*3] (t, h, w)
        // and "rope_delta" are the M-RoPE positions (27B)
        {
          std::string err;
          int nimg = 0;
          for (int t : r->prompt) nimg += t >= Scheduler::kVocab;
          const int skip = v.has("embeds_skip") ? (int)v["embeds_skip"].i() : 0;  // lazy image rows (packimg)
          if (skip < 0 || skip > nimg) err = "error: embeds_skip out of range";
          r->embeds_skip = err.empty() ? skip : 0;
          nimg -= r->embeds_skip;  // rows the file holds
          std::string ef = v.has("embeds_file") ? v["embeds_file"].s : "";
          if (err.empty() && nimg == 0 && r->embeds_skip > 0) {  // every row omitted: no file
            r->img_idx.assign(r->prompt.size(), -1);
            for (int i = 0, k = 0; i < (int)r->prompt.size(); i++)
              if (r->prompt[i] >= Scheduler::kVocab) r->img_idx[i] = k++ < r->embeds_skip ? -2 : -1;
#ifdef GL
          } else if (err.empty() && v.has("embeds")) {  // inline rows: base64 bf16 [nimg][hidden] (the Mac front end's frame)
            const std::string& b = v["embeds"].s;
            static int8_t dec[256];
            static bool init = false;
            if (!init) {
              for (int i = 0; i < 256; i++) dec[i] = -1;
              const char* al = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
              for (int i = 0; i < 64; i++) dec[(unsigned char)al[i]] = (int8_t)i;
              init = true;
            }
            const size_t row = (size_t)Scheduler::kHid * 2, want = row * nimg;
            r->img_emb.assign((size_t)nimg * Scheduler::kHid, 0);
            uint8_t* o = (uint8_t*)r->img_emb.data();
            size_t n = 0;
            uint32_t acc = 0;
            int bits = 0;
            for (unsigned char c : b) {
              if (c == '=') break;
              const int d = dec[c];
              if (d < 0) { err = "error: embeds is not base64"; break; }
              acc = (acc << 6) | (uint32_t)d;
              bits += 6;
              if (bits >= 8) {
                bits -= 8;
                if (n >= want) { err = "error: embeds size does not match the image rows"; break; }
                o[n++] = (uint8_t)(acc >> bits);
              }
            }
            if (err.empty() && n != want) err = "error: embeds size does not match the image rows";
            if (err.empty()) {
              r->img_idx.assign(r->prompt.size(), -1);
              for (int i = 0, k = 0; i < (int)r->prompt.size(); i++)
                if (r->prompt[i] >= Scheduler::kVocab) { r->img_idx[i] = k < r->embeds_skip ? -2 : k - r->embeds_skip; k++; }
            }
#endif
          } else if (err.empty() && (nimg || !ef.empty())) {
            const size_t row = (size_t)Scheduler::kHid * 2;
            FILE* f = ef.empty() || ef.find('/') != std::string::npos || !Scheduler::kHid ? nullptr
                      : fopen((run_dir + "/" + ef).c_str(), "rb");
            if (!f) err = "error: image rows without a readable embeds_file";
            else {
              fseek(f, 0, SEEK_END);
              long sz = ftell(f);
              fseek(f, 0, SEEK_SET);
              if (sz != (long)(row * nimg)) err = "error: embeds_file size does not match the image rows";
              else {
                r->img_emb.resize((size_t)nimg * Scheduler::kHid);
                if (fread(r->img_emb.data(), 1, sz, f) != (size_t)sz) err = "error: short read of embeds_file";
              }
              fclose(f);
            }
            if (!ef.empty() && ef.find('/') == std::string::npos) unlink((run_dir + "/" + ef).c_str());
            if (err.empty()) {
              r->img_idx.assign(r->prompt.size(), -1);
              for (int i = 0, k = 0; i < (int)r->prompt.size(); i++)
                if (r->prompt[i] >= Scheduler::kVocab) { r->img_idx[i] = k < r->embeds_skip ? -2 : k - r->embeds_skip; k++; }
            }
          }
          if (err.empty() && v.has("mrope")) {
            for (auto& t : v["mrope"].a) r->mrope.push_back((int)t.i());
            r->rope_delta = (int)v["rope_delta"].i(0);
            if (r->mrope.size() != r->prompt.size() * 3) err = "error: mrope must hold 3 positions per prompt token";
          }
          if (!err.empty()) {
            sink.done(id, err, 0, 0, 0);
            continue;
          }
        }
        sch.submit(r);
      } else if (op == "cancel") {
        sch.cancel(id);
      } else if (op == "cancel_all") {
        for (auto& r : sch.waiting) r->cancelled = true;
        for (auto& r : sch.running) r->cancelled = true;
      } else if (op == "vocab") {
        // structured output vocabulary: not used (no json_schema support yet)
      } else if (!op.empty()) {
        sink.done(id, "ok", 0, 0, 0);
      }
    }
    sch.step();
#if defined(FN) || defined(DS)
    sch.m.tier_tick();  // between steps: cheap unless SNAP_SWEEP_S has passed
#endif
    double t = Scheduler::now();
    if (stats_idle && sch.idle() && sch.emitted != si_emit) {
      const long de = sch.emitted - si_emit, dc = sch.seq_cycles - si_cyc, ds = sch.steps - si_steps;
      fprintf(stderr, "inferd: burst: %ld tokens in %.2f s, %ld seq-cycles (%.3f tok/cycle), %ld steps (%.2f ms/step); "
              "sampled rows %ld, sampler %.3f ms/step\n", de, t - si_t, dc, dc ? (double)de / dc : 0.0, ds,
              ds ? 1000.0 * (t - si_t) / ds : 0.0, sch.s_rows, ds ? sch.s_ms / ds : 0.0);
      si_emit = sch.emitted, si_cyc = sch.seq_cycles, si_steps = sch.steps, sch.s_rows = 0, sch.s_ms = 0;
#if defined(INK) || defined(DS) || defined(GL)
      if (sch.dr) {  // DSpark's verdicts (counted one step late, so a burst's last round lands in the next line)
        static long r0 = 0, d0 = 0, a0 = 0;
        const long r = sch.dr->n_rounds - r0, d = sch.dr->n_drafted - d0, a = sch.dr->n_accepted - a0;
        fprintf(stderr, "inferd: drafts: %ld rounds, %ld drafts (%.2f/round), %ld accepted (%.3f/draft, %.2f/round)\n",
                r, d, r ? (double)d / r : 0.0, a, d ? (double)a / d : 0.0, r ? (double)a / r : 0.0);
        r0 = sch.dr->n_rounds, d0 = sch.dr->n_drafted, a0 = sch.dr->n_accepted;
      }
#endif
    }
    if (t - t_log > 10 && sch.emitted != last_emitted) {
      fprintf(stderr, "inferd: %zu running, %zu waiting, %ld steps, %.1f tok/s over the last %.0f s, %.2f tok/seq-step, "
              "%zu snapshots, %ld hits (%ld tokens), %zu free pages\n",
              sch.running.size(), sch.waiting.size(), sch.steps, (sch.emitted - last_emitted) / (t - t_log), t - t_log,
              sch.seq_cycles ? (double)sch.emitted / sch.seq_cycles : 0.0, sch.snaps.size(), sch.cache_hits,
              sch.cached_tokens, sch.free_pages.size());
      if (sch.hold_wait)
        fprintf(stderr, "inferd: SNAP_HOLD_WAIT: %ld evictions spared a waiting request's resume point, %ld had to take one\n",
                sch.stat_hold_spared, sch.stat_hold_broken);
      if (sch.page_evict)
        fprintf(stderr, "inferd: SNAP_PAGE_EVICT: %ld page evictions freed %ld pages (%ld freed none)\n", sch.stat_pe_evict,
                sch.stat_pe_pages, sch.stat_pe_zero);
      if (sch.p_steps) {
        double k = 1000.0 / sch.p_steps;
        fprintf(stderr, "inferd: per step: %.1f ms = draft %.1f + host %.1f + gpu wait %.1f + other %.1f; %.1f rows (%.1f verify), %.2f verify rows/seq\n",
                sch.p_all * k, sch.p_draft * k, sch.p_host * k, sch.p_wait * k,
                (sch.p_all - sch.p_draft - sch.p_host - sch.p_wait) * k, (double)sch.p_rows / sch.p_steps,
                (double)sch.p_vrows / sch.p_steps, sch.p_cycles ? (double)sch.p_vrows / sch.p_cycles : 0.0);
      }
#ifdef FN
      if (sch.copy.on)
        fprintf(stderr, "inferd: copy drafts: %ld cycles, %.2f tokens per copy cycle (%.1f drafts), %ld planned, %ld dropped at d1; "
                "MTP %.2f tokens / %.2f rows per cycle\n", sch.copy.cycles,
                sch.copy.cycles ? (double)sch.copy.committed / sch.copy.cycles : 0.0,
                sch.copy.cycles ? (double)sch.copy.drafted / sch.copy.cycles : 0.0, sch.copy.planned, sch.copy.rejected_d1,
                sch.copy.pol.mtp_tokens, sch.copy.pol.mtp_rows);
      if (sch.m.graph_captures)
        fprintf(stderr, "inferd: cuda graphs: %ld captured, %ld replays, %zu cached\n", sch.m.graph_captures,
                sch.m.graph_replays, sch.m.graphs.size());
#endif
      sch.p_draft = sch.p_host = sch.p_wait = sch.p_all = 0;
      sch.p_steps = sch.p_rows = sch.p_vrows = sch.p_cycles = 0;
      t_log = t;
      last_emitted = sch.emitted;
    }
  }
  return 0;
}
