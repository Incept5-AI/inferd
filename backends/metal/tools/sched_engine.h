// server.mm's request handling and its srv::Engine (srvloop S7d: the core Scheduler as the engine of srv::serve), moved
// here unchanged in S8 so tools/schedloop_test.mm runs the SAME code on the real Scheduler over a stub model (no GPU).
// Objective-C++ (the round's @autoreleasepool): included by tools/server.mm and tools/schedloop_test.mm only.
#pragma once
#include <atomic>
#include <chrono>
#include <list>
#include <mutex>
#include <thread>
#include "../src/core/scheduler.h"
#include "../src/core/protocol.h"
#include "../src/core/server_loop.h"  // srv::Conn, srv::Tok (src/core/srv_proto.h)

namespace sched_srv {

using srv::base64_u16;  // image features (src/core/srv_proto.h)

// A request line is parsed (and, for structured output, its schema compiled) on the reader thread, off the GPU loop:
// srv::Conn's prep hook (prep_line below) fills an srv::In, whose `pre` holds the compiled schema.
struct Schema {
  std::shared_ptr<const gram::Grammar> grammar;
  std::string grammar_err;
};
// Compiled schemas, keyed by their compact JSON text (agents repeat their schema every turn); LRU, 64 entries.
// Compilation is bounded (gram::kMax*); any error becomes the request's error, never a crash of the engine.
inline void compile_schema(const json::Value& v, Schema& m) {
  static std::mutex cmu;
  static std::list<std::pair<std::string, std::shared_ptr<const gram::Grammar>>> lru;
  try {
    std::string key = gram::dump(v["json_schema"]);
    if (key.size() > gram::kMaxSchemaBytes) throw gram::Error("schema is larger than 64 KiB");
    {
      std::lock_guard<std::mutex> l(cmu);
      for (auto it = lru.begin(); it != lru.end(); ++it)
        if (it->first == key) { lru.splice(lru.begin(), lru, it); m.grammar = it->second; return; }
    }
    auto g = std::make_shared<const gram::Grammar>(v["json_schema"]);
    std::lock_guard<std::mutex> l(cmu);
    lru.emplace_front(std::move(key), g);
    if (lru.size() > 64) lru.pop_back();
    m.grammar = g;
  } catch (std::exception& e) {  // the event line is JSON built with %s in 256 bytes: plain text, short
    for (const char* p = e.what(); *p && m.grammar_err.size() < 140; p++)
      m.grammar_err += (std::isalnum((unsigned char)*p) || strchr(" .,:;_()+*?[]{}^$|/-", *p)) ? *p : '?';
  }
}

using proto::tail_id;  // src/core/protocol.h
using proto::plain;

// The reader thread's work on one line (srv::Bounds::prep). A line that does not parse (Codex review 2026-11-04, R05:
// it used to be logged and dropped, so its request never ended) fails its request: the id is recovered from the line's
// tail, where the front end writes it. A line whose id cannot be recovered fails the connection (returns false): every
// open request then ends, rather than one waiting forever.
inline bool prep_line(const std::string& line, srv::In& m) {
  if (line.empty()) return true;
  try {
    m.v = json::parse(line);
    // Parsed requests are larger than their text: every array element is a json::Value.
    m.bytes = line.size();
    for (const char* k : {"tokens", "mrope", "stop", "snap_at"}) m.bytes += m.v[k].a.size() * sizeof(json::Value);
    if (m.v["op"].s == "gen" && m.v.has("json_schema")) {
      auto sc = std::make_shared<Schema>();
      compile_schema(m.v, *sc);
      m.pre = sc;
    }
    m.gen = m.v["op"].s == "gen";  // the inbox bound (srv::Conn::push) refuses only these
    try { m.id = (uint64_t)m.v["id"].i64(); } catch (...) {}
  } catch (std::exception& e) {
    srv::In r;
    r.reject = "error: bad request: " + plain(e.what());
    r.reject_id = tail_id(line);
    if (!r.reject_id) {
      fprintf(stderr, "inferd: unparseable request line with no recoverable id (%s): dropping the client\n", e.what());
      return false;
    }
    fprintf(stderr, "bad request id%llu: %s\n", (unsigned long long)r.reject_id, e.what());
    m = std::move(r);
  }
  return true;
}

// Event output (R02; srv::Conn's queue, src/core/srv_proto.h): events queue and go out on the non-blocking socket
// around every step; a client that lets more than INFERD_OUT_MIB (64) queue up, or takes nothing for
// INFERD_OUT_STALL_S (30) while events wait, is dropped: its requests are cancelled as on a disconnect.

// Typed request fields (R03; src/core/srv_proto.h): ".n" read a string or an object as 0 and ".s" a number as "".
using srv::num_field;
using srv::str_field;
using srv::arr_field;

// The srv::Engine for one Scheduler (tools/server.mm's main builds one and serves every client through it).
// vocab: the model's (think_end range); sch_mu / stopping: the shutdown thread's lock and flag; max_line / max_inbox:
// the R02 bounds (server.mm sizes them from max_ctx and the INFERD_* knobs).
inline srv::Engine engine(Scheduler& sch, int vocab, std::mutex& sch_mu, const std::atomic<bool>& stopping, size_t max_line,
                          size_t max_inbox) {
  // One request line: server.mm's own request handling (S7: the srv::Engine op hook, called for every line). Cancel,
  // stats, vocab, ctx_* / session_* and gen into the Scheduler; answers and errors go out through tok.write and the
  // Scheduler's emit. A malformed field fails its request, never the engine (strict json.h throws).
  auto handle = [&sch, vocab](srv::In& msg, const srv::Tok& tok) -> bool {
    try {
      if (!msg.reject.empty()) {  // refused by the reader (R02)
        if (msg.reject_id) sch.emit(Event{msg.reject_id, {}, true, msg.reject, 0, 0, 0});
        return true;
      }
      const json::Value& v = msg.v;
      uint64_t id = (uint64_t)v["id"].i64();
      if (v["op"].s == "cancel") { sch.cancel(id); return true; }
      {  // agent contexts and sessions (Scheduler: "Agent contexts and sessions")
        const std::string& op = v["op"].s;
        std::string why, extra;
        if (!op.empty()) sch.drain();  // cache and session operations run with nothing in flight
        if (op == "ctx_drop") why = sch.ctx_drop(str_field(v, "ctx"));
        else if (op == "ctx_offload") why = sch.ctx_offload(str_field(v, "ctx"));
        else if (op == "session_drop") why = sch.session_drop(str_field(v, "session"), false);
        else if (op == "session_offload") why = sch.session_drop(str_field(v, "session"), true);
        else if (op == "stats") why = "ok";
        if (!why.empty()) {
          extra = ",\"stats\":" + sch.stats_json();
          tok.write(srv::op_done(id, why, extra));
          return true;
        }
      }
      if (v["op"].s == "vocab") {  // structured output: the vocabulary as bytes (src/core/grammar.h)
        auto vb = std::make_shared<gram::Vocab>();
        for (auto& h : v["hex"].a) {
          std::string b;
          for (size_t k = 0; k + 1 < h.s.size(); k += 2) b += (char)strtol(h.s.substr(k, 2).c_str(), nullptr, 16);
          vb->bytes.push_back(std::move(b));
        }
        vb->text.assign(vb->bytes.size(), 1);
        for (auto& t : v["special"].a) if (t.i() >= 0 && t.i() < (int)vb->text.size()) vb->text[t.i()] = 0;
        gram::vocab() = vb;
        printf("inferd: vocabulary for structured output: %zu tokens\n", vb->bytes.size());
        if (v.has("tail_ws")) {  // SNAP_TAIL: [[id, class], ...] for whitespace tokens (Scheduler::tail_class)
          sch.tail_class.assign(vb->bytes.size(), 0);
          size_t n = 0;
          for (auto& e : v["tail_ws"].a)
            if (e.type == json::Value::Arr && e.a.size() == 2 && e.a[0].i() >= 0 && e.a[0].i() < (int)vb->bytes.size())
              sch.tail_class[e.a[0].i()] = (uint8_t)(e.a[1].i() & 7), n++;
          printf("inferd: whitespace classes for %zu tokens (SNAP_TAIL %s)\n", n, sch.snap_tail ? "on" : "off");
        }
        return true;
      }
      if (v.has("op") && v["op"].s != "gen") throw std::runtime_error("unknown op");
      // Typed fields (R03); ranges and token ids are checked by Scheduler::submit (Scheduler::invalid).
      Request r;
      r.id = id;
      if (!v.has("tokens")) throw std::runtime_error("tokens missing");
      for (auto& t : arr_field(v, "tokens")) r.prompt.push_back(t.i());
      if (v.has("max_tokens")) r.max_tokens = v["max_tokens"].i();
      if (v.has("temperature")) r.temperature = (float)num_field(v, "temperature", 0, 1e4);
      if (v.has("top_p")) r.top_p = (float)num_field(v, "top_p", 0, 1);
      if (v.has("top_k")) r.top_k = v["top_k"].i();
      if (v.has("spec_truncate")) r.spec_truncate = v["spec_truncate"].i() != 0;  // opt-in approximation (R03)
      if (v.has("seed")) { r.seed = (uint64_t)v["seed"].i64(); r.has_seed = true; }
      if (v.has("max_context")) r.max_context = v["max_context"].i();
      if (v.has("priority")) r.priority = std::clamp(v["priority"].i(), -10, 10);  // a bounded scale (Codex R06)
      for (auto& t : arr_field(v, "stop")) r.stop_ids.push_back(t.i());
      for (auto& t : arr_field(v, "snap_at")) r.snap_hints.push_back(t.i());
      if (v.has("gen_snap")) r.gen_snap = v["gen_snap"].i() != 0;  // decode snapshots (Scheduler::snap_gen)
      if (v.has("tail_trim")) r.tail_trim = v["tail_trim"].i() != 0;  // the reply re-renders stripped (SNAP_TAIL)
      // OpenAI / vLLM extras (src/core/logits_proc.h: processing on the host sampler, logprobs); shapes here, ranges
      // in Scheduler::invalid (the same lproc::check).
      if (std::string why = lproc::parse(v, r.proc, INT32_MAX); !why.empty()) {
        sch.emit(Event{id, {}, true, "error: bad request: " + why, (int)r.prompt.size(), 0, 0});
        return true;
      }
      if (v.has("ctx")) {  // save a context: compute, snapshot, register (no output)
        r.prefill_only = true;
        r.ctx_name = str_field(v, "ctx");
        r.ctx_pin = v.has("pin") && v["pin"].i() != 0;
        r.ctx_ssd = v.has("ssd") && v["ssd"].i() != 0;
      }
      if (v.has("session")) r.session = str_field(v, "session");
      if (v.has("no_cache")) r.no_cache = v["no_cache"].i() != 0;
      if (v.has("mongrel_kv") && v["mongrel_kv"].i() != 0) {
        r.mongrel_kv = true;
        r.no_cache = true;
        if (v.has("mongrel_kv_prefix_tokens")) r.mongrel_kv_prefix_tokens = v["mongrel_kv_prefix_tokens"].i();
        if (v.has("mongrel_kv_salt")) r.mongrel_kv_salt = str_field(v, "mongrel_kv_salt");
        if (v.has("mongrel_kv_sys_sha")) r.mongrel_kv_sys_sha = str_field(v, "mongrel_kv_sys_sha");
        for (const auto& pv : arr_field(v, "mongrel_kv_pages")) {
          if (pv.type != json::Value::Obj) throw std::runtime_error("mongrel_kv_pages entries must be objects");
          MongrelKvPageSpec ps;
          ps.path = str_field(pv, "path");
          if (pv.has("manifest_path") && pv["manifest_path"].type == json::Value::Str) ps.manifest_path = pv["manifest_path"].s;
          if (pv.has("raw_path") && pv["raw_path"].type == json::Value::Str) ps.raw_path = pv["raw_path"].s;
          if (pv.has("pos_offset") && pv["pos_offset"].type == json::Value::Num) {
            const int64_t po = pv["pos_offset"].i64();
            if (po < 0 || po > INT64_C(0xFFFFFFFF)) throw std::runtime_error("mongrel_kv_pages.pos_offset out of range");
            ps.has_pos_offset = true;
            ps.pos_offset = static_cast<uint32_t>(po);
          }
          if (pv.has("expected_crc32") && pv["expected_crc32"].type == json::Value::Num) {
            const int64_t crc = pv["expected_crc32"].i64();
            if (crc < 0 || crc > INT64_C(0xFFFFFFFF)) throw std::runtime_error("mongrel_kv_pages.expected_crc32 out of range");
            ps.has_expected_crc32 = true;
            ps.expected_crc32 = static_cast<uint32_t>(crc);
          }
          if (pv.has("expected_sha256") && pv["expected_sha256"].type == json::Value::Str) ps.expected_sha256 = pv["expected_sha256"].s;
          if (pv.has("expected_system_prompt_sha256") && pv["expected_system_prompt_sha256"].type == json::Value::Str)
            ps.expected_system_prompt_sha256 = pv["expected_system_prompt_sha256"].s;
          if (pv.has("expected_base_fingerprint") && pv["expected_base_fingerprint"].type == json::Value::Str)
            ps.expected_base_fingerprint = pv["expected_base_fingerprint"].s;
          if (pv.has("expected_model_fingerprint") && pv["expected_model_fingerprint"].type == json::Value::Str)
            ps.expected_model_fingerprint = pv["expected_model_fingerprint"].s;
          if (pv.has("expected_tokenizer_fingerprint") && pv["expected_tokenizer_fingerprint"].type == json::Value::Str)
            ps.expected_tokenizer_fingerprint = pv["expected_tokenizer_fingerprint"].s;
          if (pv.has("expected_adapter_fingerprint") && pv["expected_adapter_fingerprint"].type == json::Value::Str)
            ps.expected_adapter_fingerprint = pv["expected_adapter_fingerprint"].s;
          if (pv.has("expected_prefix_token_sha256") && pv["expected_prefix_token_sha256"].type == json::Value::Str)
            ps.expected_prefix_token_sha256 = pv["expected_prefix_token_sha256"].s;
          if (pv.has("tenant_id") && pv["tenant_id"].type == json::Value::Str) ps.tenant_id = pv["tenant_id"].s;
          r.mongrel_kv_pages.push_back(std::move(ps));
        }
      }
      for (auto& t : arr_field(v, "mrope")) r.mrope.push_back(t.i());
      if (v.has("rope_delta")) r.rope_delta = v["rope_delta"].i();
      if (v.has("embeds")) r.embeds = base64_u16(str_field(v, "embeds", SIZE_MAX));
      if (v.has("embeds_skip")) r.embeds_skip = (int)v["embeds_skip"].i();
      if (v.has("json_schema")) {  // structured output (src/core/grammar.h); a schema needs the "vocab" op first
        if (!gram::vocab()) {
          sch.emit(Event{id, {}, true, "error: json_schema needs the vocab op first", (int)r.prompt.size(), 0, 0});
          return true;
        }
        const Schema* sc = static_cast<const Schema*>(msg.pre.get());  // compiled on the reader thread (prep_line)
        if (!sc || !sc->grammar) {
          sch.emit(Event{id, {}, true, "error: json_schema: " + (sc ? sc->grammar_err : std::string()), (int)r.prompt.size(), 0, 0});
          return true;
        }
        const auto& g = sc->grammar;
        const int think_end = v.has("think_end") ? v["think_end"].i() : -1;
        if (think_end < -1 || think_end >= vocab) throw std::runtime_error("think_end out of range");
        r.grammar = std::make_shared<gram::Matcher>(g, think_end);
        if (!g->loose.empty() && knob::raw(KN::INFERD_DEBUG)) {
          fprintf(stderr, "id%llu json_schema: not enforced:", (unsigned long long)id);
          for (auto& l : g->loose) fprintf(stderr, " [%s]", l.c_str());
          fprintf(stderr, "\n");
        }
      }
      if (sch.adm_log)  // arrival as the reader queued it (ADMIT_GATHER_MS: the spread of requests sent together)
        fprintf(stderr, "[%.3f s] adm-arrive: id%llu P %zu (taken %.1f ms later)\n", msg.t_in, (unsigned long long)id,
                r.prompt.size(),
                1e3 * (std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count() - msg.t_in));
      sch.submit(std::move(r));
    } catch (std::exception& ex) {
      uint64_t eid = 0;
      try { eid = (uint64_t)msg.v["id"].i64(); } catch (...) {}
      fprintf(stderr, "bad request id%llu: %s\n", (unsigned long long)eid, ex.what());
      std::string why = "error: bad request: " + plain(ex.what(), 140);  // plain text, as for json_schema errors
      if (eid && msg.v["op"].s != "cancel" && msg.v["op"].s != "vocab") sch.emit(Event{eid, {}, true, why, 0, 0, 0});
    }
    return true;
  };
  // The request loop is srv::serve (src/core/server_loop.h, S7d) with the core Scheduler as its srv::Engine (the
  // SchedulerEngine): server.mm's order of operations, unchanged, through the engine's S7 capabilities.
  //   connection   srv::Conn under server.mm's R02 bounds (Bounds: line size, inbox size, prep_line on the reader thread)
  //                and its event queue (flushed before each step, and after it with the stall / size check).
  //   lines        every line goes to `handle` (op): cancel / stats / vocab / ctx_* / session_* / gen into the Scheduler.
  //   streams      the Scheduler keeps its own queue: it admits by KV budget, preempts the newest, ends streams itself
  //                and writes their token / done events (Scheduler::emit -> tok.write, bound in connected). The loop's
  //                waiting / running stay empty; busy = the Scheduler is not idle.
  //   round        one Scheduler step after every wake-up (round_idle), the events of the lines just handled sent first
  //                (flush_before_round); lines that come with the end of input are handled, then no step (stop_at_eof).
  //   lock         guard: everything after the lines are taken runs under sch_mu, once a shutdown in progress (stopping)
  //                is over, as does the disconnect (gone: drain, every running sequence "cancelled", the waiting dropped).
  srv::Engine eng;
  eng.d = &srv::kInferd;
  eng.name = "inferd";
  eng.max_running = 0;  // the loop admits nothing: the Scheduler does
  eng.bounds.name = "inferd";  // R02 (see max_line in tools/server.mm)
  eng.bounds.max_line = max_line;
  eng.bounds.max_inbox = max_inbox;
  eng.bounds.prep = prep_line;
  eng.op = handle;
  eng.connected = [&sch](const srv::Tok& tok) {
    sch.emit = [&tok](const Event& e) {  // token (+ logprobs in extra) or done event lines (src/core/srv_proto.h)
      static std::string line;
      line.clear();
      srv::event_line(line, e.id, e.done, e.done ? 0 : e.tokens[0], e.reason, e.prompt_tokens, e.completion_tokens,
                      e.cached_tokens, e.extra);
      tok.write(line);
    };
  };
  eng.busy = [&sch] { return !sch.idle(); };
  eng.round = [&sch](std::vector<srv::Stream*>&, const srv::Tok&) {
#ifdef __OBJC__
    @autoreleasepool { sch.step(); }
#else
    sch.step();
#endif
  };
  eng.round_idle = true;
  eng.gather_ms = (double)knob::strict(KN::ADMIT_GATHER_MS);  // 0: off (srv::Conn::gather)
  eng.gather_max_ms = (double)knob::strict(KN::ADMIT_GATHER_MAX_MS);
  eng.flush_before_round = true;
  eng.stop_at_eof = true;
  eng.guard = [&sch_mu, &stopping](const std::function<void()>& body) {
    while (stopping) std::this_thread::sleep_for(std::chrono::seconds(1));  // the shutdown thread owns it now
    std::lock_guard<std::mutex> sl(sch_mu);
    body();
  };
  eng.gone = [&sch] {  // the socket is already shut down: nothing more is written to this client
    sch.drain();  // nothing in flight while slots and blocks are freed
    while (!sch.running.empty()) sch.finish(sch.running.size() - 1, "cancelled");
    sch.waiting.clear();
  };
  // Never called (every line is the op hook's; the loop holds no stream), but defined.
  eng.make = [] { return new srv::Stream; };
  eng.destroy = [](srv::Stream* s) { delete s; };
  eng.admit = [](srv::Stream&, const srv::Tok&) { return false; };
  eng.fed = [](const srv::Stream&) { return 0; };
  eng.next = [](srv::Stream&, int) {};
  eng.release = [](srv::Stream&) {};
  return eng;
}

// One client: srv::serve until it disconnects or is dropped (the socket is closed), then the Scheduler's emit is reset
// (the client's queue is gone with it).
inline void serve_client(srv::Engine& eng, Scheduler& sch, int fd, size_t max_out, double out_stall) {
  srv::serve(eng, fd, max_out, out_stall);
  sch.emit = [](const Event&) {};
}

}  // namespace sched_srv
