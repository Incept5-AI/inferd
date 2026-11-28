// srvproto_test (host-only): the engine socket protocol of the five servers, as JSON lines, for a fixed corpus of
// request lines and scripted tokens, one dialect each (inferd = tools/server.mm, hy4_server, ink_server, glm5f_server,
// ds_server). No model, no GPU.
//
// RECORDING STAGE (Phase D slice 2, S1 "before"): this version drives VERBATIM copies of each server's request
// handling, token / stop / length, done and cancel code (namespace legacy, copied from knobs-prep 1c219ad = sampling ea7e2be + knobs), and writes what
// they emit. Its output is tools/testdata/srvproto_golden.txt. The next commit replaces the copies with
// src/core/srv_proto.h, which every server then calls, and checks it against that file.
//   build/srvproto_test             # compare with tools/testdata/srvproto_golden.txt
//   build/srvproto_test --record F  # write the output to F
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <list>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/json.h"
#include "core/logits_proc.h"

namespace {

struct Out {
  std::vector<std::string> lines;
  void operator()(const std::string& s) { lines.push_back(s); }
};

constexpr int kV = 32;     // vocabulary of the scripted logits rows
constexpr int kCap = 16;   // context capacity (hy4 / ink / glm5f cap, ds max_ctx)
const int kScript[] = {4, 5, 6, 9, 3, 7, 8, 10, 11, 12, 13, 14};

std::vector<float> row_for(long long id, int step) {  // a deterministic logits row
  std::vector<float> r(kV);
  for (int i = 0; i < kV; i++) r[i] = (float)(((i * 7 + step * 3 + (int)(id & 15)) % 11) - 5) * 0.37f;
  return r;
}

std::string ints(const std::vector<int>& v) {
  std::string s = "[";
  for (size_t i = 0; i < v.size(); i++) s += (i ? "," : "") + std::to_string(v[i]);
  return s + "]";
}

std::string accept_line(long long id, const std::vector<int>& prompt, int max_tokens, float temp, float top_p, int top_k,
                        const std::vector<int>& stop, std::mt19937_64* rng, const lproc::Params& p) {
  char b[256];
  snprintf(b, sizeof b, "ACCEPT id=%lld max=%d temp=%.9g top_p=%.9g top_k=%d rng0=", id, max_tokens, temp, top_p, top_k);
  std::string s = b;
  s += rng ? std::to_string((*rng)()) : std::string("random_device");
  snprintf(b, sizeof b, " proc=%d lp=%d pres=%.9g", (int)p.active(), p.logprobs, p.presence);
  return s + b + " prompt=" + ints(prompt) + " stop=" + ints(stop);
}

// ---------------------------------------------------------------------------------------------------------------
// legacy: verbatim copies (2ddc587). Only the socket writes are replaced by `send_line(fd, ...)` -> `out(...)` and the
// model's vocabulary / capacity by kV / kCap.
namespace legacy {

// ---- hy4_server.mm ----
struct HyReq {
  long long id;
  std::vector<int> prompt, gen, fed;
  int max_tokens = 256, top_k = 0, slot = -1;
  float temperature = 0.f, top_p = 1.f;
  std::set<int> stop;
  std::mt19937_64 rng{0};
  bool decoding = false, cancelled = false, finished = false;
  int next = -1, cached = 0, xok = 0;
  lproc::Params proc;
  lproc::State pst;
};
struct Hy4 {
  std::deque<HyReq*> waiting;
  std::vector<HyReq*> running;
  std::vector<HyReq*> all;
  bool line(const std::string& line, Out& out) {
    const int cap = kCap;
    struct { int V = kV; } m;
    auto send_line = [&](int, const std::string& s) { out(s); };
    const int fd = 0;
    json::Value v;
    try { v = json::parse(line); } catch (...) { return false; }
    const long long id = v["id"].exact ? v["id"].ll : (long long)v["id"].n;
    const std::string op = v.has("op") ? v["op"].s : "gen";
    char head[64];
    snprintf(head, sizeof head, "{\"id\":%lld,", id);
    if (op == "cancel") {
      for (auto* r : running) if (r->id == id) r->cancelled = true;
      for (auto* r : waiting) if (r->id == id) r->cancelled = true;
      return true;
    }
    if (op == "stats") { send_line(fd, std::string(head) + "\"done\":\"ok\",\"stats\":{}}"); return true; }
    if (op == "vocab") return true;
    if (op != "gen" || v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
      send_line(fd, std::string(head) + "\"done\":\"error: not supported by hy4_server\",\"p\":0,\"c\":0,\"cached\":0}");
      return true;
    }
    HyReq* r = new HyReq;
    r->id = id;
    for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.n);
    if (v.has("max_tokens")) r->max_tokens = (int)v["max_tokens"].n;
    if (v.has("temperature")) r->temperature = (float)v["temperature"].n;
    if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
    if (v.has("top_k")) r->top_k = (int)v["top_k"].n;
    // IDEAS #114: a seed outside int64 (serve.py's seed + k for n > 1) or a non-integral one used to throw out of the
    // read loop and stop the server; lproc::seed_of reduces any integer modulo 2^64 and refuses the rest.
    uint64_t seed = lproc::default_seed((uint64_t)id);
    if (v.has("seed")) {
      if (const std::string bad = lproc::seed_of(v["seed"], seed); !bad.empty()) {
        send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
        delete r;
        return true;
      }
    }
    r->rng.seed(seed);
    for (auto& t : v["stop"].a) r->stop.insert((int)t.n);
    if (const std::string bad = lproc::parse(v, r->proc, m.V); !bad.empty()) {
      send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
      delete r;
      return true;
    }
    r->pst.init(r->proc, r->prompt, m.V);
    if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens + 1 > cap) {
      send_line(fd, std::string(head) + "\"done\":\"error: prompt too long for max_context\",\"p\":0,\"c\":0,\"cached\":0}");
      delete r;
      return true;
    }
    waiting.push_back(r);
    running.push_back(r);  // test: admitted at once
    all.push_back(r);
    return true;
  }
  void accepted(Out& out) {
    for (auto* r : all) {
      std::vector<int> st(r->stop.begin(), r->stop.end());
      out(accept_line(r->id, r->prompt, r->max_tokens, r->temperature, r->top_p, r->top_k, st, &r->rng, r->proc));
    }
  }
  // the decode loop's token handling (fed = prompt + generated; cap_hit forces the fed + 2 >= cap rule)
  void run(Out& out) {
    auto send_line = [&](int, const std::string& s) { out(s); };
    const int fd = 0;
    for (auto* r : all) {
      if (r->cancelled) {
        char head[64];
        snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
        send_line(fd, std::string(head) + "\"done\":\"cancelled\",\"p\":" + std::to_string(r->prompt.size()) + ",\"c\":" +
                          std::to_string(r->gen.size()) + ",\"cached\":0}");
        continue;
      }
      r->cached = 3;
      bool ended = false;
      for (int step = 0; step < (int)(sizeof kScript / sizeof *kScript); step++) {
        const int t = kScript[step];
        const std::vector<float> lgv = row_for(r->id, step);
        const float* lg = lgv.data();
        const int cap = (r->id % 2 && step == 4) ? 0 : 1 << 20;  // the capacity rule fires
        r->fed.assign(r->prompt.size() + r->gen.size(), 0);
        char head[64];
        snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
        std::string why;
        if (r->stop.count(t)) why = "stop";
        else {
          r->gen.push_back(t);
          r->pst.note(r->proc, t);
          const std::string lp = r->proc.logprobs < 0 ? std::string()
              : lproc::logprob_json([lg](int x) { return lg[x]; }, kV, t, r->proc.logprobs);
          send_line(fd, std::string(head) + "\"t\":[" + std::to_string(t) + "]" + lp + "}");
          if ((int)r->gen.size() >= r->max_tokens || (int)r->fed.size() + 2 >= cap) why = "length";
        }
        if (why.empty()) { r->next = t; continue; }
        std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                           ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":0";
        if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
        send_line(fd, done + "}");
        r->finished = true;
        ended = true;
        break;
      }
      if (!ended) out("NOEND " + std::to_string(r->id));
    }
  }
};

// ---- ink_server.mm (glm5f_server.mm is the same code with its own name: Glm below) ----
struct InkReq {
  long long id;
  std::vector<int> prompt, gen, fed;
  int max_tokens = 256, top_k = 0, slot = -1, cached = 0;
  float temperature = 0.f, top_p = 1.f;
  lproc::Params proc;
  lproc::State pst;
  void note_out(int t) { pst.note(proc, t); }
  std::set<int> stop;
  std::mt19937_64 rng{0};
  bool decoding = false, cancelled = false;
  int next = -1;
  int spec = 0;
};
template <bool kGlm>
struct InkGlm {
  std::deque<InkReq*> waiting;
  std::vector<InkReq*> running;
  std::vector<InkReq*> all;
  bool line(const std::string& line, Out& out) {
    const int cap = kCap;
    auto send_line = [&](int, const std::string& s) { out(s); };
    const int fd = 0;
    json::Value v;
    try { v = json::parse(line); } catch (...) { return false; }
    const long long id = v["id"].exact ? v["id"].ll : (long long)v["id"].n;
    const std::string op = v.has("op") ? v["op"].s : "gen";
    char head[64];
    snprintf(head, sizeof head, "{\"id\":%lld,", id);
    if (op == "cancel") {
      for (auto* r : running) if (r->id == id) r->cancelled = true;
      for (auto* r : waiting) if (r->id == id) r->cancelled = true;
      return true;
    }
    if (op == "stats") { send_line(fd, std::string(head) + "\"done\":\"ok\",\"stats\":{}}"); return true; }
    if (op == "vocab") return true;
    if (op != "gen") { send_line(fd, std::string(head) + "\"done\":\"error: unknown op\",\"p\":0,\"c\":0,\"cached\":0}"); return true; }
    if (v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
      if (kGlm) send_line(fd, std::string(head) + "\"done\":\"error: not supported by glm5f_server yet\",\"p\":0,\"c\":0,\"cached\":0}");
      else send_line(fd, std::string(head) + "\"done\":\"error: not supported by ink_server yet\",\"p\":0,\"c\":0,\"cached\":0}");
      return true;
    }
    InkReq* r = new InkReq;
    r->id = id;
    for (auto& t : v["tokens"].a) r->prompt.push_back((int)t.n);
    if (v.has("max_tokens")) r->max_tokens = (int)v["max_tokens"].n;
    if (v.has("temperature")) r->temperature = (float)v["temperature"].n;
    if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
    if (v.has("top_k")) r->top_k = (int)v["top_k"].n;
    // IDEAS #114: a seed outside int64 (serve.py's seed + k for n > 1) or a non-integral one used to throw out of the
    // read loop and stop the server; lproc::seed_of reduces any integer modulo 2^64 and refuses the rest.
    uint64_t seed = lproc::default_seed((uint64_t)id);
    if (v.has("seed")) {
      if (const std::string bad = lproc::seed_of(v["seed"], seed); !bad.empty()) {
        send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
        delete r;
        return true;
      }
    }
    r->rng.seed(seed);
    for (auto& t : v["stop"].a) r->stop.insert((int)t.n);
    {
      const std::string bad = lproc::parse(v, r->proc, kV);
      if (!bad.empty()) {
        send_line(fd, std::string(head) + "\"done\":\"error: bad request: " + bad + "\",\"p\":0,\"c\":0,\"cached\":0}");
        delete r;
        return true;
      }
      r->pst.init(r->proc, r->prompt, kV);
    }
    if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens > cap) {
      send_line(fd, std::string(head) + "\"done\":\"error: prompt too long for max_context\",\"p\":0,\"c\":0,\"cached\":0}");
      delete r;
      return true;
    }
    waiting.push_back(r);
    running.push_back(r);
    all.push_back(r);
    return true;
  }
  void accepted(Out& out) {
    for (auto* r : all) {
      std::vector<int> st(r->stop.begin(), r->stop.end());
      out(accept_line(r->id, r->prompt, r->max_tokens, r->temperature, r->top_p, r->top_k, st, &r->rng, r->proc));
    }
  }
  void run(Out& out) {
    auto send_line = [&](int, const std::string& s) { out(s); };
    const int fd = 0;
    for (auto* r : all) {
      if (r->cancelled) {  // a real cancel (next != -2)
        char head[64];
        snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
        send_line(fd, std::string(head) + "\"done\":\"cancelled\",\"p\":" + std::to_string(r->prompt.size()) + ",\"c\":" +
                          std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + "}");
        continue;
      }
      r->cached = 3;
      r->spec = kGlm ? 0 : 2;
      bool ended = false;
      for (int step = 0; step < (int)(sizeof kScript / sizeof *kScript) && !ended; step++) {
        const std::vector<float> lgv = row_for(r->id, step);
        const bool cap_hit = r->id % 2 && step == 4;
        if (kGlm) {  // glm5f_server.mm emit (row: logprobs) with cap = fed + 1 >= cap
          const int t = kScript[step];
          const std::vector<float>* row = &lgv;
          const int cap = cap_hit ? 0 : 1 << 20;
          r->fed.assign(r->prompt.size() + r->gen.size(), 0);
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
          if (why.empty()) { r->next = t; continue; }
          std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                             ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":0";
          if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
          send_line(fd, done + "}");
          r->cancelled = true;
          r->next = -2;
          ended = true;
        } else {  // ink_server.mm: emit is one token here (k = 0); bad_pick for id 16; KM = 0, cap = fed + 1 + KM >= cap
          const int KM = 0, Vu = kV;
          const int cap = cap_hit ? 0 : 1 << 20;
          r->fed.assign(r->prompt.size() + r->gen.size(), 0);
          std::vector<int> emit{kScript[step]};
          std::vector<float> lg = lgv;
          const bool bad_pick = r->id == 16;
          char head[64];
          snprintf(head, sizeof head, "{\"id\":%lld,", r->id);
          std::string why;
          int t = -1;
          if (bad_pick) { why = "error: non-finite logits"; emit.clear(); }
          for (int j = 0; j < (int)emit.size(); j++) {
            t = emit[j];
            if (r->stop.count(t)) { why = "stop"; break; }
            r->gen.push_back(t);
            r->note_out(t);
            std::string lp;
            if (r->proc.logprobs >= 0 && lg.size() >= (size_t)(j + 1) * Vu) {
              const float* row = lg.data() + (size_t)j * Vu;
              lp = lproc::logprob_json([row](int x) { return row[x]; }, Vu, t, r->proc.logprobs);
            }
            send_line(fd, std::string(head) + "\"t\":[" + std::to_string(t) + "]" + lp + "}");
            if ((int)r->gen.size() >= r->max_tokens) { why = "length"; break; }
            if ((int)r->fed.size() + 1 + KM >= cap) { why = "length"; break; }
          }
          if (why.empty()) { r->next = t; continue; }
          std::string done = std::string(head) + "\"done\":\"" + why + "\",\"p\":" + std::to_string(r->prompt.size()) +
                             ",\"c\":" + std::to_string(r->gen.size()) + ",\"cached\":" + std::to_string(r->cached) + ",\"spec\":" + std::to_string(r->spec);
          if (why == "stop") done += ",\"stop_tok\":" + std::to_string(t);
          send_line(fd, done + "}");
          r->cancelled = true;
          r->next = -2;
          ended = true;
        }
      }
      if (!ended) out("NOEND " + std::to_string(r->id));
    }
  }
};

// ---- ds_server.mm ----
struct DsReq {
  uint64_t id = 0;
  std::vector<int> prompt, out;
  std::vector<int> stop;
  bool bad = false;
  int max_tokens = 16, done_pref = 0;
  float temp = 0, top_p = 1;
  int top_k = 0;
  std::mt19937_64 rng;
  bool cancelled = false, finished = false;
  int stop_tok = -1, cached = 0;
  bool seeded = false;  // test only: unseeded requests draw from random_device (not reproducible)
  lproc::Params proc;
  lproc::State pst;
};
struct Ds {
  std::deque<std::unique_ptr<DsReq>> waiting;
  std::vector<DsReq*> all;
  std::string outbuf;
  bool line(const std::string& line, Out& out_) {
    const int max_ctx = kCap;
    struct { int V = kV; } m;
    auto send = [&](const std::string& s) { out_(s); };
    auto done = [&](DsReq& r, const std::string& why) {
      char b[256];
      snprintf(b, sizeof b, "{\"id\":%llu,\"done\":\"%s\",\"p\":%zu,\"c\":%zu,\"cached\":%d,\"spec\":0%s}", (unsigned long long)r.id,
               why.c_str(), r.prompt.size(), r.out.size() + (r.stop_tok >= 0 ? 1 : 0), r.cached,
               r.stop_tok >= 0 ? (",\"stop_tok\":" + std::to_string(r.stop_tok)).c_str() : "");
      send(b);
    };
    json::Value v;
    try { v = json::parse(line); } catch (...) { return false; }
    const std::string op = v.has("op") ? v["op"].s : "gen";
    const uint64_t id = v.has("id") ? (uint64_t)v["id"].i64() : 0;
    if (op == "vocab") return true;
    if (op == "cancel") {
      for (auto& r : waiting) if (r->id == id) r->cancelled = true;
      return true;
    }
    if (op != "gen") {
      char b[160];
      snprintf(b, sizeof b, "{\"id\":%llu,\"done\":\"%s\",\"p\":0,\"c\":0,\"cached\":0}", (unsigned long long)id,
               op == "stats" ? "ok" : "error: not supported by ds_server");
      send(b);
      return true;
    }
    auto r = std::make_unique<DsReq>();
    r->id = id;
    for (auto& t : v["tokens"].a) r->prompt.push_back(t.i());
    if (v.has("max_tokens")) r->max_tokens = v["max_tokens"].i();
    if (v.has("temperature")) r->temp = (float)v["temperature"].n;
    if (v.has("top_p")) r->top_p = (float)v["top_p"].n;
    if (v.has("top_k")) r->top_k = v["top_k"].i();
    r->rng.seed(v.has("seed") ? (uint64_t)v["seed"].i64() : std::random_device{}());
    r->seeded = v.has("seed");
    if (v.has("stop")) for (auto& t : v["stop"].a) if (t.type != json::Value::Arr) r->stop.push_back(t.i());
    if (v.has("ctx") || v.has("json_schema") || v.has("embeds")) {
      done(*r, "error: not supported by ds_server (contexts, structured output, images)");
      return true;
    }
    if (const std::string bad = lproc::parse(v, r->proc, m.V); !bad.empty()) {
      done(*r, "error: bad request: " + bad);
      return true;
    }
    r->pst.init(r->proc, r->prompt, m.V);
    if (r->prompt.empty() || (int)r->prompt.size() + r->max_tokens > max_ctx) {
      DsReq& q = *r;
      done(q, r->prompt.empty() ? "error: empty prompt" : "error: prompt plus max_tokens exceeds max_context");
      return true;
    }
    all.push_back(r.get());
    waiting.push_back(std::move(r));
    return true;
  }
  void accepted(Out& out) {
    for (auto* r : all)
      out(accept_line((long long)r->id, r->prompt, r->max_tokens, r->temp, r->top_p, r->top_k, r->stop,
                      r->seeded ? &r->rng : nullptr, r->proc));
  }
  void run(Out& out_) {
    auto send = [&](const std::string& s) { out_(s); };
    auto done = [&](DsReq& r, const std::string& why) {
      char b[256];
      snprintf(b, sizeof b, "{\"id\":%llu,\"done\":\"%s\",\"p\":%zu,\"c\":%zu,\"cached\":%d,\"spec\":0%s}", (unsigned long long)r.id,
               why.c_str(), r.prompt.size(), r.out.size() + (r.stop_tok >= 0 ? 1 : 0), r.cached,
               r.stop_tok >= 0 ? (",\"stop_tok\":" + std::to_string(r.stop_tok)).c_str() : "");
      send(b);
    };
    struct { int V = kV; } m;
    for (auto* rp : all) {
      DsReq& r0 = *rp;
      if (r0.cancelled) { done(r0, "cancelled"); continue; }
      r0.cached = 3;
      auto emit = [&](DsReq& r, int t, const float* row = nullptr) {
        if (t < 0 || t >= m.V) {
          r.bad = true; r.finished = true;
          done(r, "error: invalid token (non-finite logits)");
          return;
        }
        r.out.push_back(t);
        const bool stop = std::find(r.stop.begin(), r.stop.end(), t) != r.stop.end();
        if (!stop) {
          r.pst.note(r.proc, t);
          char b[96];
          snprintf(b, sizeof b, "{\"id\":%llu,\"t\":[%d]", (unsigned long long)r.id, t);
          std::string ln = b;
          if (r.proc.logprobs >= 0 && row)
            ln += lproc::logprob_json([row](int i) { return row[i]; }, m.V, t, r.proc.logprobs);
          send(ln + "}");
        }
        if (stop || (int)r.out.size() >= r.max_tokens) {
          if (stop) { r.out.pop_back(); r.stop_tok = t; }
          done(r, stop ? "stop" : "length");
          r.finished = true;
        }
      };
      for (int step = 0; step < (int)(sizeof kScript / sizeof *kScript) && !r0.finished; step++) {
        const std::vector<float> row = row_for((long long)r0.id, step);
        emit(r0, r0.id == 16 ? -1 : kScript[step], row.data());
      }
      if (!r0.finished) out_("NOEND " + std::to_string(r0.id));
    }
  }
};

// ---- tools/server.mm ----
std::string jstr(const std::string& v) {  // Scheduler::jstr
  std::string o = "\"";
  for (char c : v) {
    if (c == '"' || c == '\\') o += '\\';
    if ((unsigned char)c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; continue; }
    o += c;
  }
  return o + "\"";
}
struct Event {  // scheduler.h's fields the emit lambda reads
  uint64_t id;
  std::vector<int> tokens;
  bool done = false;
  std::string reason;
  int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
  std::string extra;
};
void emit(std::string& out, const Event& e) {
  char b[384];
  if (!e.done && e.extra.empty()) {
    snprintf(b, sizeof b, "{\"id\":%llu,\"t\":[%d]}\n", (unsigned long long)e.id, e.tokens[0]);
  } else if (!e.done) {
    snprintf(b, sizeof b, "{\"id\":%llu,\"t\":[%d]", (unsigned long long)e.id, e.tokens[0]);
    out += b;
    out += e.extra;
    snprintf(b, sizeof b, "}\n");
  } else {
    snprintf(b, sizeof b, "{\"id\":%llu,\"done\":%s,\"p\":%d,\"c\":%d,\"cached\":%d",
             (unsigned long long)e.id, jstr(e.reason).c_str(), e.prompt_tokens, e.completion_tokens, e.cached_tokens);
    out += b;
    out += e.extra;
    snprintf(b, sizeof b, "}\n");
  }
  out += b;
}
std::string op_done(uint64_t id, const std::string& why, const std::string& extra) {  // ctx_* / session_* / stats answers
  return "{\"id\":" + std::to_string(id) + ",\"done\":" + jstr(why) + extra + "}\n";
}
double num_field(const json::Value& v, const char* k, double lo, double hi) {
  const json::Value& x = v[k];
  if (x.type != json::Value::Num || !std::isfinite(x.n) || x.n < lo || x.n > hi)
    throw std::runtime_error(std::string(k) + " must be a number in [" + std::to_string(lo) + ", " + std::to_string(hi) + "]");
  return x.n;
}
const std::string& str_field(const json::Value& v, const char* k, size_t max = 256) {
  const json::Value& x = v[k];
  if (x.type != json::Value::Str || x.s.size() > max)
    throw std::runtime_error(std::string(k) + " must be a string of at most " + std::to_string(max) + " bytes");
  return x.s;
}
const std::vector<json::Value>& arr_field(const json::Value& v, const char* k) {
  static const std::vector<json::Value> none;
  if (!v.has(k)) return none;
  if (v[k].type != json::Value::Arr) throw std::runtime_error(std::string(k) + " must be an array");
  return v[k].a;
}
std::vector<uint16_t> base64_u16(const std::string& s) {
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
  memcpy(r.data(), out.data(), r.size() * 2);
  return r;
}

}  // namespace legacy

// ---------------------------------------------------------------------------------------------------------------
// The corpus: one request line each. Every dialect reads all of them in order (a cancel applies to streams accepted
// before it); a line a server would drop the connection for is recorded as DROP and the next line goes on.
const char* kCorpus[] = {
    R"({"op":"gen","id":1,"tokens":[1,2,3],"max_tokens":3,"stop":[9]})",
    R"({"op":"gen","id":2,"tokens":[1,2],"max_tokens":8,"stop":[9]})",
    R"({"id":3,"tokens":[5],"max_tokens":4,"temperature":0.7,"top_p":0.9,"top_k":40,"seed":123})",
    R"({"id":4,"tokens":[5,6],"max_tokens":4,"seed":-5})",
    R"({"id":5,"tokens":[5],"max_tokens":4,"seed":9007199254740993})",
    R"({"id":6,"tokens":[1.5,2],"max_tokens":2})",
    R"({"id":7,"tokens":["x",2],"max_tokens":2})",
    R"({"op":"stats","id":8})",
    R"({"op":"vocab","hex":["41","42"],"special":[1]})",
    R"({"op":"ctx_drop","id":9,"ctx":"a"})",
    R"({"op":"gen","id":10,"tokens":[1],"json_schema":{"type":"object"}})",
    R"({"op":"gen","id":11,"tokens":[1],"ctx":"agent"})",
    R"({"op":"gen","id":12,"tokens":[1],"embeds":"AAAA"})",
    R"({"id":13,"tokens":[1,2],"max_tokens":3,"presence_penalty":1.5,"logprobs":2})",
    R"({"id":14,"tokens":[1],"logprobs":99})",
    R"({"id":15,"tokens":[],"max_tokens":2})",
    R"({"id":16,"tokens":[3],"max_tokens":3})",
    R"({"id":17,"tokens":[1,2,3,4,5,6,7,8,9,10],"max_tokens":6})",
    R"({"id":18,"tokens":[1,2,3,4,5,6,7,8,9,10],"max_tokens":5})",
    R"({"id":19.0,"tokens":[1],"max_tokens":2})",
    R"({"id":-3,"tokens":[1],"max_tokens":2})",
    R"({"id":20,)",
    "",
    R"({"id":21,"tokens":[1],"max_tokens":6,"stop":[9,9,3,[1,2]]})",
    R"({"id":22,"tokens":[1],"max_tokens":"x"})",
    R"({"id":23,"tokens":[1],"temperature":"hot","max_tokens":2})",
    R"({"id":24,"tokens":[1],"max_tokens":3,"bad_words":[[5]],"logit_bias":[[4,-2.5]]})",
    R"({"id":25,"tokens":[1],"max_tokens":3,"logit_bias":[[4,"a"]]})",
    R"({"id":26,"tokens":[1],"max_tokens":3,"min_tokens":-1})",
    R"({"id":27,"tokens":[1],"max_tokens":3,"presence_penalty":"x"})",
    R"({"op":"cancel","id":2})",
    R"({"op":"cancel","id":99})",
    R"({"op":"frob","id":28})",
    R"({"op":"gen","id":29,"tokens":[7,7,7],"max_tokens":12,"stop":[14],"allowed_token_ids":[3,4,5,6,7,8,9,10,11,12,13,14]})",
    R"({"id":30,"tokens":[1],"max_tokens":3,"logprobs":0})",
    R"({"id":31,"tokens":[1],"max_tokens":3,"top_k":2.5,"top_p":"q"})",
    R"({"id":32,"tokens":[1],"max_tokens":3,"seed":1.5})",
};

template <class Impl>
void drive(const char* name, Impl& impl, Out& out) {
  out(std::string("== ") + name);
  for (const char* line : kCorpus) {
    out(std::string("> ") + line);
    try {
      if (!std::string(line).empty() && !impl.line(line, out)) out("DROP");
    } catch (const std::exception& e) {
      out(std::string("THROW ") + e.what());
    }
  }
  impl.accepted(out);
  impl.run(out);
}

void inferd_dialect(Out& out) {
  out("== inferd");
  using legacy::Event;
  std::vector<Event> evs;
  evs.push_back(Event{1, {7}, false, "", 0, 0, 0, ""});
  evs.push_back(Event{2, {8}, false, "", 0, 0, 0, ",\"lp\":[-1.25,[8,-1.25,3,-2]]"});
  evs.push_back(Event{3, {}, true, "stop", 10, 4, 2, ",\"spec\":1,\"stop_tok\":9"});
  evs.push_back(Event{18446744073709551615ull, {}, true, "length", 1, 1, 0, ""});
  evs.push_back(Event{5, {}, true, "error: bad request: say \"hi\"\\ now\n", 0, 0, 0, ""});
  evs.push_back(Event{6, {}, true, "error: bad request: " + std::string(400, 'x'), 0, 0, 0, ",\"spec\":0"});
  evs.push_back(Event{7, {}, true, "cancelled", 3, 0, 0, std::string(300, 'y')});
  for (auto& e : evs) {
    std::string o;
    legacy::emit(o, e);
    out("EVENT " + o.substr(0, o.size() - 1) + (o.back() == '\n' ? "" : "<no newline>"));
  }
  for (auto [why, extra] : std::vector<std::pair<std::string, std::string>>{{"ok", ",\"stats\":{\"n\":1}"}, {"error: no context \"a\"", ""}}) {
    const std::string o = legacy::op_done(42, why, extra);
    out("OPDONE " + o.substr(0, o.size() - 1));
  }
  const char* fields[] = {R"({"t":0.5,"s":"abc","a":[1,2]})", R"({"t":"x","s":5,"a":3})", R"({"t":1e9,"s":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef!"})", R"({})"};
  for (const char* f : fields) {
    const json::Value v = json::parse(f);
    std::string s = std::string("FIELDS ") + f + " ->";
    try { char b[64]; snprintf(b, sizeof b, " num=%.17g", legacy::num_field(v, "t", 0, 1e4)); s += b; } catch (const std::exception& e) { s += std::string(" num!") + e.what(); }
    try { s += " str=" + legacy::str_field(v, "s"); } catch (const std::exception& e) { s += std::string(" str!") + e.what(); }
    try { s += " arr=" + std::to_string(legacy::arr_field(v, "a").size()); } catch (const std::exception& e) { s += std::string(" arr!") + e.what(); }
    out(s);
  }
  for (const char* b64 : {"AAAA", "AQIDBA==", "AQID", "AQ=", "A!B=", "", "////", "AAECAwQFBgc="}) {
    std::string s = std::string("BASE64 ") + b64 + " ->";
    try { for (uint16_t x : legacy::base64_u16(b64)) s += " " + std::to_string(x); } catch (const std::exception& e) { s += std::string(" !") + e.what(); }
    out(s);
  }
}

}  // namespace

int main(int argc, char** argv) {
  Out out;
  inferd_dialect(out);
  { legacy::Hy4 h; drive("hy4_server", h, out); }
  { legacy::InkGlm<false> i; drive("ink_server", i, out); }
  { legacy::InkGlm<true> g; drive("glm5f_server", g, out); }
  { legacy::Ds d; drive("ds_server", d, out); }
  std::string text;
  for (auto& l : out.lines) text += l + "\n";
  if (argc > 2 && std::string(argv[1]) == "--record") {
    std::ofstream(argv[2], std::ios::binary) << text;
    printf("srvproto_test: recorded %zu lines to %s\n", out.lines.size(), argv[2]);
    return 0;
  }
  std::ifstream f("tools/testdata/srvproto_golden.txt", std::ios::binary);
  std::stringstream ss;
  ss << f.rdbuf();
  if (ss.str() != text) {
    std::ofstream("/tmp/srvproto_out.txt", std::ios::binary) << text;
    fprintf(stderr, "srvproto_test: FAIL: output differs from tools/testdata/srvproto_golden.txt (written to /tmp/srvproto_out.txt)\n");
    return 1;
  }
  printf("srvproto_test: ok (%zu lines, five dialects)\n", out.lines.size());
  return 0;
}
