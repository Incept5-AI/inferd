// srvproto_test (host-only): the engine socket protocol of the servers, as JSON lines, for a fixed corpus of
// request lines and scripted tokens, one dialect each (inferd = tools/server.mm, ink_server, ds_server; the hy4_server
// and glm5f_server sections were removed with their models after v0.7.2). No model, no GPU.
//
// tools/testdata/srvproto_golden.txt was recorded (srvloop 8c4b456, Phase D slice 2 S1 "before") from VERBATIM copies of
// each server's request handling, token / stop / length, done and cancel code as of knobs 2ddc587. This test drives
// src/core/srv_proto.h, which every server calls since S1, the way each server drives it, and must reproduce that file
// byte for byte. An intended protocol change re-records it (--record) and says why in its commit. S8 (srvloop) appended
// the "== bounds" sections: the per-model servers' input bounds end to end through srv::serve (lines 590-741).
//   build/srvproto_test             # compare with tools/testdata/srvproto_golden.txt
//   build/srvproto_test --record F  # write the output to F
#include <algorithm>
#include <cmath>
#include <climits>
#include <cstdio>
#include <cstring>
#include <deque>
#include <fstream>
#include <functional>
#include <list>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
#include "core/json.h"
#include "core/logits_proc.h"
#include "core/srv_proto.h"
#include "core/server_loop.h"  // S8: the per-model servers' input bounds, end to end through srv::serve
#include <sys/socket.h>
#include <unistd.h>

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
// The per-model servers' protocol through src/core/srv_proto.h, driven as each server drives it.
struct Req : srv::Stream {
  bool finished = false, seeded = true;
};
struct Impl {
  const srv::Dialect& d;
  std::vector<std::unique_ptr<Req>> all;
  std::vector<Req*> running;
  std::deque<Req*> waiting;  // ids >= 100 wait for admission (no slot) for the whole run
  bool line(const std::string& text, Out& out) {
    srv::Line l;
    if (!srv::parse_line(d, text, l)) return false;
    if (srv::control(d, l, out, running, waiting) == srv::Op::gen) {
      auto r = std::make_unique<Req>();
      r->seeded = l.v.has("seed");  // 0.8.2: unseeded requests draw lproc::fresh_seed() on every dialect (no fixed rng0)
      if (srv::parse_gen(d, l, *r, kV, kCap, out)) {
        if (r->id >= 100) waiting.push_back(r.get());
        else running.push_back(r.get());
        all.push_back(std::move(r));
      }
    }
    srv::reap_waiting(d, waiting, out, [](Req*) {});  // as each server does after a batch of lines
    return true;
  }
  void accepted(Out& out) {
    for (auto& r : all)
      out(accept_line(r->id, r->prompt, r->max_tokens, r->temperature, r->top_p, r->top_k, r->stop,
                      r->seeded ? &r->rng : nullptr, r->proc));
  }
  void run(Out& out) {
    const bool ink = &d == &srv::kInk;
    for (auto& rp : all) {
      Req& r = *rp;
      if (r.id >= 100) continue;  // never admitted
      if (r.cancelled) { out(srv::cancel_line(d, r)); continue; }
      r.cached = 3;
      for (int step = 0; step < (int)(sizeof kScript / sizeof *kScript) && !r.finished; step++) {
        const std::vector<float> row = row_for(r.id, step);
        const bool cap_hit = !d.ds && r.id % 2 && step == 4;
        std::string why;
        if ((ink || d.ds) && r.id == 16)  // ink's non-finite pick, ds's invalid token: the server's own check
          why = ink ? "error: non-finite logits" : "error: invalid token (non-finite logits)";
        else why = srv::take_token(d, r, kScript[step], row.data(), kV, cap_hit, out);
        if (why.empty()) continue;
        out(srv::done_line(d, r, why, ink ? 2 : 0));
        r.finished = true;
      }
      if (!r.finished) out("NOEND " + std::to_string(r.id));
    }
    // long reasons (S3): done and error lines stay whole JSON whatever the reason's length
    Req big;
    big.id = 77;
    big.prompt = {1, 2};
    out(srv::done_line(d, big, "error: bad request: " + std::string(300, 'q')));
    out(srv::error_line(d, 78, "error: bad request: " + std::string(300, 'q')));
  }
};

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
    R"({"id":33,"tokens":[1,2],"max_tokens":8,"stop":[6]})",  // S9: a stop id ends it in every dialect ("c" counts it)
    R"({"tokens":[1],"max_tokens":2,"id":40.5})",
    R"({"id":100,"tokens":[1,2],"max_tokens":2})",
    R"({"id":101,"tokens":[1],"max_tokens":2})",
    R"({"op":"cancel","id":100})",
    R"({"op":"stats","id":102})",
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
  struct Event {
    uint64_t id;
    std::vector<int> tokens;
    bool done = false;
    std::string reason;
    int prompt_tokens = 0, completion_tokens = 0, cached_tokens = 0;
    std::string extra;
  };
  std::vector<Event> evs;
  evs.push_back(Event{1, {7}, false, "", 0, 0, 0, ""});
  evs.push_back(Event{2, {8}, false, "", 0, 0, 0, ",\"lp\":[-1.25,[8,-1.25,3,-2]]"});
  evs.push_back(Event{3, {}, true, "stop", 10, 4, 2, ",\"spec\":1,\"stop_tok\":9"});
  evs.push_back(Event{18446744073709551615ull, {}, true, "length", 1, 1, 0, ""});
  evs.push_back(Event{5, {}, true, "error: bad request: say \"hi\"\\ now\n", 0, 0, 0, ""});
  evs.push_back(Event{6, {}, true, "error: bad request: " + std::string(400, 'x'), 0, 0, 0, ",\"spec\":0"});
  evs.push_back(Event{7, {}, true, "cancelled", 3, 0, 0, ",\"pad\":\"" + std::string(300, 'y') + "\""});
  for (auto& e : evs) {
    std::string o;
    srv::event_line(o, e.id, e.done, e.tokens.empty() ? 0 : e.tokens[0], e.reason, e.prompt_tokens, e.completion_tokens, e.cached_tokens, e.extra);
    out("EVENT " + o.substr(0, o.size() - 1) + (o.back() == '\n' ? "" : "<no newline>"));
  }
  for (auto [why, extra] : std::vector<std::pair<std::string, std::string>>{{"ok", ",\"stats\":{\"n\":1}"}, {"error: no context \"a\"", ""}}) {
    const std::string o = srv::op_done(42, why, extra);
    out("OPDONE " + o.substr(0, o.size() - 1));
  }
  const char* fields[] = {R"({"t":0.5,"s":"abc","a":[1,2]})", R"({"t":"x","s":5,"a":3})", R"({"t":1e9,"s":"0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef!"})", R"({})"};
  for (const char* f : fields) {
    const json::Value v = json::parse(f);
    std::string s = std::string("FIELDS ") + f + " ->";
    try { char b[64]; snprintf(b, sizeof b, " num=%.17g", srv::num_field(v, "t", 0, 1e4)); s += b; } catch (const std::exception& e) { s += std::string(" num!") + e.what(); }
    try { s += " str=" + srv::str_field(v, "s"); } catch (const std::exception& e) { s += std::string(" str!") + e.what(); }
    try { s += " arr=" + std::to_string(srv::arr_field(v, "a").size()); } catch (const std::exception& e) { s += std::string(" arr!") + e.what(); }
    out(s);
  }
  for (const char* b64 : {"AAAA", "AQIDBA==", "AQID", "AQ=", "A!B=", "", "////", "AAECAwQFBgc="}) {
    std::string s = std::string("BASE64 ") + b64 + " ->";
    try { for (uint16_t x : srv::base64_u16(b64)) s += " " + std::to_string(x); } catch (const std::exception& e) { s += std::string(" !") + e.what(); }
    out(s);
  }
}

// S8: the per-model servers' input bounds (srv::Bounds in srv::serve, text mode). A corpus is written into a socketpair
// before the loop starts (the reader hands it over in one read, so the inbox rule sees every line together) and served
// by srv::serve over an echo engine (every admitted stream gets tokens 3, 4, ... until max_tokens) in each per-model
// dialect, bounded as the servers are since S8 (scaled down: 512-byte lines, a 250-byte inbox) and unbounded (their
// reading before S8). The section lines are what the client receives.
const std::vector<std::string>& bounds_corpus() {
  static std::vector<std::string> c;
  if (!c.empty()) return c;
  std::string big = "[1";
  while (big.size() < 600) big += ",1";
  big += "]";
  c = {R"({"op":"gen","id":1,"tokens":[1,2,3],"max_tokens":3})",
       R"({"op":"gen","tokens":)" + big + R"(,"max_tokens":2,"id":2})",           // oversized, id at its tail
       R"({"op":"gen","id":3,"tokens":)" + big + R"(,"max_tokens":2})",           // oversized, id at its head only
       R"({"op":"stats","id":4})",
       R"({"op":"gen","id":5,"tokens":[1,2,3,4,5,6,7,8],"max_tokens":2})",
       R"({"op":"gen","id":6,"tokens":[1,2,3,4,5,6,7,8],"max_tokens":2})",
       R"({"op":"gen","id":7,"tokens":[1,2,3,4,5,6,7,8],"max_tokens":2})",       // the inbox is full from here
       R"({"op":"cancel","id":6})",                                               // control ops pass a full inbox
       R"({"op":"stats","id":8})",
       R"({"id":9,"tokens":[1,2],"max_tokens":1})",                               // a gen without "op": refused too
       R"({"op":"frob","id":10})",
       ""};
  return c;
}
std::vector<std::string> bounds_run(const srv::Dialect& d, bool bounded) {
  int sv[2];
  socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
  std::string all;
  for (auto& l : bounds_corpus()) all += l + "\n";
  for (size_t o = 0; o < all.size();) {  // < 8 KiB: fits the socket buffer before anyone reads
    const ssize_t n = write(sv[1], all.data() + o, all.size() - o);
    if (n <= 0) break;
    o += (size_t)n;
  }
  shutdown(sv[1], SHUT_WR);
  srv::Engine e;
  e.d = &d, e.name = d.name, e.V = kV, e.cap = 1024, e.max_running = 64;
  if (bounded) e.bounds.max_line = 512, e.bounds.max_inbox = 250, e.bounds.name = d.name;
  e.make = [] { return new srv::Stream; };
  e.destroy = [](srv::Stream* s) { delete s; };
  e.admit = [](srv::Stream&, const srv::Tok&) { return true; };
  e.fed = [](const srv::Stream& s) { return (int)(s.prompt.size() + s.gen.size()); };
  e.next = [](srv::Stream&, int) {};
  e.release = [](srv::Stream&) {};
  e.round = [](std::vector<srv::Stream*>& run, const srv::Tok& tok) {
    for (srv::Stream* s : run)
      for (int t = 3; !s->ended && !s->cancelled && tok.put(*s, t, nullptr, kV); t++) {}
  };
  srv::serve(e, sv[0], 1u << 20, 30.0);
  std::string got;
  char b[4096];
  for (ssize_t n; (n = read(sv[1], b, sizeof b)) > 0;) got.append(b, (size_t)n);
  close(sv[1]);
  std::vector<std::string> lines;
  for (size_t i = 0, j; (j = got.find('\n', i)) != std::string::npos; i = j + 1) lines.push_back(got.substr(i, j - i));
  return lines;
}

}  // namespace

// Invariants over every section's event lines (S3): each line a server writes is one JSON object, and a done line's
// "c" is the number of token events its stream sent, plus one when a stop id ended it ("stop_tok": S9, vLLM's
// completion_tokens counts the EOS / stop token). Returns the number of violations (printed).
int invariants(const std::vector<std::string>& lines) {
  int bad = 0;
  std::map<std::string, std::map<long long, int>> toks;  // section -> id -> token events
  std::string sec;
  for (const std::string& l : lines) {
    if (l.rfind("== ", 0) == 0) { sec = l.substr(3); continue; }
    std::string ev = l.rfind("EVENT ", 0) == 0 ? l.substr(6) : l.rfind("OPDONE ", 0) == 0 ? l.substr(7) : l;
    if (l.rfind("THROW", 0) == 0) {  // an exception out of a server's request handling ends its process
      fprintf(stderr, "srvproto_test: [%s] a request throws (the server would exit): %s\n", sec.c_str(), l.c_str());
      bad++;
      continue;
    }
    if (ev.empty() || ev[0] != '{') continue;
    json::Value v;
    try { v = json::parse(ev); } catch (const std::exception& e) {
      fprintf(stderr, "srvproto_test: [%s] not JSON (%s): %.120s\n", sec.c_str(), e.what(), ev.c_str());
      bad++;
      continue;
    }
    if (l.rfind("EVENT ", 0) == 0 || l.rfind("OPDONE ", 0) == 0) continue;  // synthetic events: JSON only
    // An id outside long long (the golden file's u64-max case) gets one shared key: casting it is undefined (UBSan).
    const double idn = v["id"].n;
    const long long id = idn >= -9.2e18 && idn <= 9.2e18 ? (long long)idn : LLONG_MIN;
    if (v.has("t")) toks[sec][id]++;
    const int stop = v.has("done") && v.has("stop_tok") && v["stop_tok"].n >= 0 ? 1 : 0;
    if (v.has("done") && v.has("c") && (long long)v["c"].n != toks[sec][id] + stop) {
      fprintf(stderr, "srvproto_test: [%s] id %lld: done says c=%lld after %d token events%s\n", sec.c_str(), id,
              (long long)v["c"].n, toks[sec][id], stop ? " and a stop token" : "");
      bad++;
    }
  }
  return bad;
}

int main(int argc, char** argv) {
  Out out;
  inferd_dialect(out);
  { Impl i{srv::kInk}; drive("ink_server", i, out); }
  { Impl d{srv::kDs}; drive("ds_server", d, out); }
  {  // S8: input bounds of the per-model servers. Golden: both runs per dialect. Checked here: the bounded run answers
     // exactly the oversized line with a tail id (2; the one with its id at the head only, 3, goes unanswered) and the
     // gens that overfill the inbox (7 and the op-less 9), and nothing else differs: every other line is the unbounded
     // run's, in order.
    for (const srv::Dialect* d : {&srv::kInk, &srv::kDs}) {
      const auto un = bounds_run(*d, false), bo = bounds_run(*d, true);
      out(std::string("== bounds ") + d->name + " unbounded (before S8)");
      for (auto& l : un) out(l);
      out(std::string("== bounds ") + d->name + " bounded (S8: 512-byte lines, 250-byte inbox)");
      for (auto& l : bo) out(l);
      std::set<long long> refused;
      for (auto& l : bo)
        if (l.find("exceeds INFERD_MAX_LINE_MIB") != std::string::npos || l.find("error: overloaded") != std::string::npos)
          refused.insert((long long)json::parse(l)["id"].n);
      const std::set<long long> want = {2, 7, 9};
      // Lines of the requests the bounds touch: the refused ids and the oversized one with no tail id (3).
      auto touched = [&](const std::string& l) {
        const long long id = (long long)json::parse(l)["id"].n;
        return refused.count(id) || id == 3;
      };
      std::vector<std::string> a, b;
      for (auto& l : un) if (!touched(l)) a.push_back(l);
      for (auto& l : bo) if (!touched(l)) b.push_back(l);
      bool id3 = false;
      for (auto& l : bo) id3 |= json::parse(l)["id"].n == 3;
      if (refused != want || a != b || id3 || a.size() < 6) {
        fprintf(stderr, "srvproto_test: FAIL: %s bounds: refused %zu ids (want 2, 7, 9), %zu / %zu untouched lines %s, id 3 %s\n",
                d->name, refused.size(), a.size(), b.size(), a == b ? "equal" : "DIFFER", id3 ? "answered" : "unanswered");
        return 1;
      }
    }
  }
  {  // S3 fix 5: admission and the context rule agree. For every prompt / max_tokens / reserve / capacity, a request
     // parse_gen admits reaches max_tokens (at_context_end, checked after each token, never ends it earlier) with its rows
     // inside the cache (p + max - 1 + reserve <= cap), and with max_tokens >= 2 one it refuses would have been cut short.
    int bad = 0, n = 0;
    for (const srv::Dialect* d : {&srv::kInk, &srv::kDs})
      for (int reserve : {0, 3, 7})
        for (int cap : {16, 64})
          for (int p = 1; p <= cap; p++)
            for (int mx = 1; mx <= cap; mx++) {
              std::string line = "{\"id\":5,\"seed\":1,\"max_tokens\":" + std::to_string(mx) + ",\"tokens\":[";
              for (int i = 0; i < p; i++) line += (i ? ",1" : "1");
              line += "]}";
              srv::Line l;
              srv::parse_line(*d, line, l);
              Req r;
              Out sink;
              const bool admitted = srv::parse_gen(*d, l, r, kV, cap, sink, reserve);
              int reach = mx;  // tokens the context rule lets it sample: token k is sampled with p + k - 1 fed
              for (int k = 1; k <= mx; k++)
                if (srv::at_context_end(*d, p + k - 1, cap, reserve)) { reach = k; break; }
              const bool cut = reach < mx;
              n++;
              const bool wrong = admitted ? cut || p + mx - 1 + reserve > cap : d->end_rows > 0 && mx >= 2 && !cut;
              if (wrong) {
                if (bad++ < 5) fprintf(stderr, "srvproto_test: %s reserve %d cap %d p %d max %d: admitted %d, reaches %d\n",
                                       d->name, reserve, cap, p, mx, admitted, reach);
              }
            }
    if (bad) { fprintf(stderr, "srvproto_test: FAIL: admission and the context rule disagree in %d of %d cases\n", bad, n); return 1; }
  }
  {  // inkling-vision (8 Dec): image rows under a non-ds dialect. control_h lets "embeds" through only when the engine
     // takes image rows (hidden > 0); parse_gen then wants text ids in [0, V), image keys in [img_v, img_v + 2^24) with
     // one row of `hidden` each, in order. Without hidden the refusal is the one before (golden above).
    const int H = 2, IV = kV + 5;  // the image-key base above V (Inkling: padded 201,024 vs unpadded 200,058)
    const std::string row2 = "AAAAAAAA";  // base64 of 6 bytes = 3 bf16 values: not a whole number of rows
    struct Case { const char* line; bool ok; size_t rows; };
    const std::string k0 = std::to_string(IV), k1 = std::to_string(IV + 7), mid = std::to_string(kV + 1);
    const std::vector<std::pair<std::string, std::pair<bool, size_t>>> cases = {
      {"{\"id\":1,\"tokens\":[1,2,3]}", {true, 0}},                                                  // text only
      {"{\"id\":2,\"tokens\":[1," + k0 + "," + k1 + ",3],\"embeds\":\"AAAAAAAAAAA=\"}", {true, 4}},  // 2 keys x 2
      {"{\"id\":3,\"tokens\":[1," + k0 + ",3],\"embeds\":\"AAAAAAAAAAA=\"}", {false, 0}},           // rows != keys
      {"{\"id\":4,\"tokens\":[1," + mid + ",3]}", {false, 0}},                                         // in [V, img_v)
      {"{\"id\":5,\"tokens\":[1," + k0 + "],\"embeds\":\"" + row2 + "\"}", {false, 0}},           // odd rows
    };
    int bad = 0;
    for (auto& [line, want] : cases) {
      srv::Line l;
      srv::parse_line(srv::kInk, line, l);
      Out sink;
      std::vector<Req*> none;
      const bool gen = srv::control_h(srv::kInk, l, sink, H, none) == srv::Op::gen;
      Req r;
      const bool ok = gen && srv::parse_gen(srv::kInk, l, r, kV, 1 << 20, sink, 0, H, IV);
      if (ok != want.first || (ok && r.embeds.size() != want.second)) {
        if (bad++ < 5) fprintf(stderr, "srvproto_test: ink images: %s -> %s (%zu values)\n", line.c_str(), ok ? "ok" : "refused", r.embeds.size());
      }
      Out s0;
      srv::Line l0;
      srv::parse_line(srv::kInk, line, l0);
      if (line.find("embeds") != std::string::npos && srv::control(srv::kInk, l0, s0, none) != srv::Op::done) bad++;  // hidden 0
    }
    if (bad) { fprintf(stderr, "srvproto_test: FAIL: %d ink image-row case(s) wrong\n", bad); return 1; }
  }
  {  // S3 fix 4: a request cancelled before admission is answered in every per-model dialect
    int answered = 0;
    for (auto& l : out.lines) answered += l.rfind("{\"id\":100,\"done\":\"cancelled\"", 0) == 0;
    if (answered != 2) { fprintf(stderr, "srvproto_test: FAIL: a cancel before admission answered in %d of 2 dialects\n", answered); return 1; }
  }
  {  // S7: server.mm's dialect (kInferd): a line its reader refused, answered by srv::serve with error_line, is the
     // event_line server.mm wrote for it (Scheduler Event{reject_id, {}, true, reject, 0, 0, 0}), for any id and reason
    int bad = 0, n = 0;
    for (uint64_t id : {1ull, 42ull, 9007199254740993ull, 9223372036854775808ull, 18446744073709551615ull})
      for (const std::string why : {std::string("error: overloaded: the engine's request inbox is full (INFERD_INBOX_MIB)"),
                                    std::string("error: bad request: request line exceeds INFERD_MAX_LINE_MIB (64 MiB)"),
                                    std::string("error: bad request: json: \"x\"\\ \n") + std::string(400, 'z')}) {
        std::string ev;
        srv::event_line(ev, id, true, 0, why, 0, 0, 0, "");
        n++;
        if (srv::error_line(srv::kInferd, (long long)id, why) + "\n" != ev) {
          if (bad++ < 3) fprintf(stderr, "srvproto_test: kInferd error_line differs from event_line for id %llu\n", (unsigned long long)id);
        }
      }
    if (bad) { fprintf(stderr, "srvproto_test: FAIL: %d of %d kInferd refusals differ from server.mm's event lines\n", bad, n); return 1; }
  }
  if (const int bad = invariants(out.lines)) {
    fprintf(stderr, "srvproto_test: FAIL: %d invariant violation(s)\n", bad);
    return 1;
  }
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
  printf("srvproto_test: ok (%zu lines, three dialects)\n", out.lines.size());
  return 0;
}
