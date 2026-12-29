// Safetensors header validation in src/weights.h (Codex review 2026-11-02, S07). Each malformed file is indexed in a
// forked child (the loader exits on bad input) under AddressSanitizer/UBSan; the parent checks it was refused cleanly.
// Loader families (Codex review 2026-11-03, R01): checkpoints whose headers are valid and self-consistent but whose
// tensors do not fit what a loader expects (NGram multipliers, standard / mixed-width / bf16-quantized linears, the
// MoE stack, the PLE table, bf16 router rows, config geometry) must be refused before anything is copied. These need
// a Metal device and build/core.metallib (WEIGHTS_TEST_METALLIB), created in the child only.
//   clang++ -std=c++20 -g -O1 -fsanitize=address,undefined -fobjc-arc -framework Metal -framework Foundation \
//     -framework IOKit -framework IOSurface tools/weights_test.mm -o build/weights_test
//   build/weights_test                 # synthetic cases
//   build/weights_test <model dir>...  # index real checkpoints (each must load)
//   build/weights_test --hash <model dir> [out.txt]   # build the model as the server does (small capacity) and write
//       one sha256 per buffer its constructor allocated, in allocation order, then a total over all of them: the
//       same-bits gate for loader refactors (P17). Qwen35 family with build/core.metallib; Inkling 2 Mini with
//       build/inkling.metallib. Knobs and --preset as usual (INFERD_PRESET); compare files from the same knobs.
#include <sys/wait.h>
#include <atomic>
#include <thread>
#include <cstdlib>
#include <string>
#include <CommonCrypto/CommonDigest.h>
#include <chrono>
#include "../src/qwen35.h"
#include "../src/registry.h"
#include "../src/models/inkling/model.h"

// A sanitizer finding must not look like a clean refusal (exit 1).
extern "C" const char* __asan_default_options() { return "exitcode=99"; }
extern "C" const char* __ubsan_default_options() { return "halt_on_error=1:exitcode=98"; }

static std::string tmp_dir() {
  char t[] = "/tmp/weights_test.XXXXXX";
  if (!mkdtemp(t)) { perror("mkdtemp"); exit(2); }
  return t;
}

static void write_case(const std::string& dir, const std::string& header, size_t data_bytes, int64_t hlen_override = -1,
                       bool truncate_header = false) {
  FILE* f = fopen((dir + "/config.json").c_str(), "w");
  fputs("{}", f);
  fclose(f);
  f = fopen((dir + "/model.safetensors").c_str(), "wb");
  uint64_t hlen = hlen_override >= 0 ? (uint64_t)hlen_override : header.size();
  fwrite(&hlen, 8, 1, f);
  fwrite(header.data(), 1, truncate_header ? header.size() / 2 : header.size(), f);
  std::string data(data_bytes, '\x11');
  fwrite(data.data(), 1, data.size(), f);
  fclose(f);
}

// 0: indexed, 1: refused with exit(1), other: crashed/sanitizer (ASan exits with 1 too, so stderr is checked by eye).
static int index_in_child(const std::string& dir) {
  fflush(stdout);
  pid_t pid = fork();
  if (pid == 0) {
    freopen("/dev/null", "w", stderr);
    Checkpoint ck(dir);
    _exit(ck.t.empty() ? 3 : 0);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

// A synthetic checkpoint: tensors with valid headers and data (bytes 0x11), and a config.json.
struct T { std::string name, dtype; std::vector<int64_t> shape; };
static void write_ckpt(const std::string& dir, const std::string& config, const std::vector<T>& ts) {
  std::string h = "{", data;
  for (auto& t : ts) {
    size_t n = Checkpoint::dtype_size(t.dtype);
    std::string sh;
    for (auto d : t.shape) { sh += (sh.empty() ? "" : ",") + std::to_string(d); n *= (size_t)d; }
    h += (h.size() > 1 ? "," : "") + std::string("\"") + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh +
         "],\"data_offsets\":[" + std::to_string(data.size()) + "," + std::to_string(data.size() + n) + "]}";
    data.append(n, '\x11');
  }
  h += "}";
  FILE* f = fopen((dir + "/config.json").c_str(), "w");
  fputs(config.c_str(), f);
  fclose(f);
  f = fopen((dir + "/model.safetensors").c_str(), "wb");
  uint64_t hl = h.size();
  fwrite(&hl, 8, 1, f);
  fwrite(h.data(), 1, h.size(), f);
  fwrite(data.data(), 1, data.size(), f);
  fclose(f);
}

// Run a loader on a checkpoint in a forked child: 0 loaded, 1 refused (exit(1)), else crashed / sanitizer.
static int load_in_child(const std::string& dir, const std::string& what) {
  fflush(stdout);
  pid_t pid = fork();
  if (pid == 0) {
    if (!knob::raw(KN::WEIGHTS_TEST_VERBOSE)) freopen("/dev/null", "w", stderr);
    Checkpoint ck(dir);
    if (what == "config") { Qwen35Config c(ck.config); _exit(0); }
    if (what == "ngram") { auto* ng = new NGram; ng->init(ck.config, ck, "mult", 0); delete ng; _exit(0); }
    if (what == "bf16_rows") { std::vector<uint16_t> rows; append_bf16_rows(ck, "l", rows, 128); _exit(0); }
    const char* lib = knob::raw(KN::WEIGHTS_TEST_METALLIB);
    Gpu g(lib ? lib : "build/core.metallib");
    if (what == "qlinear") load_qlinear(g, ck, {"l"});
    else if (what == "qlinear_any") load_qlinear_any(g, ck, {"l"});
    else if (what == "qlinear_w") load_qlinear_w(g, ck, {"l"});
    else if (what == "bf16_q8") load_qlinear_bf16_q8(g, ck, {"l.weight"});
    else if (what == "moe") load_moe(g, ck, {"e"});
    else if (what == "ple") { PleTable t; t.load(g, ck, "p."); }
    else _exit(4);
    _exit(0);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  return WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
}

static int loader_cases() {
  const std::string q4 = R"({"quantization":{"bits":4,"group_size":64}})", q5 = R"({"quantization":{"bits":5,"group_size":64}})";
  const std::string ng = R"({"ngram_size":3,"heads_per_ngram":1,"eos_token_id":0,"ngram_vocab_size_base":3})";
  auto lin = [](const std::string& wd, std::vector<int64_t> w, const std::string& sd, std::vector<int64_t> sc,
                std::vector<int64_t> bi = {}) {
    return std::vector<T>{{"l.weight", wd, w}, {"l.scales", sd, sc}, {"l.biases", sd, bi.empty() ? sc : bi}};
  };
  auto moe = [](std::vector<int64_t> w, std::vector<int64_t> sc, const std::string& bd = "BF16") {
    return std::vector<T>{{"e.weight", "U32", w}, {"e.scales", "BF16", sc}, {"e.biases", bd, sc}};
  };
  auto ple = [](int bad_shard, std::vector<int64_t> bad_scales, int64_t rows3 = 2) {
    std::vector<T> v;
    for (int i = 0; i < 4; i++) {
      const std::string p = "p." + std::to_string(i);
      const int64_t r = i == 3 ? rows3 : 2;
      v.push_back({p + ".weight", "U32", {r, 8}});
      v.push_back({p + ".scales", "BF16", i == bad_shard ? bad_scales : std::vector<int64_t>{r, 2}});
      v.push_back({p + ".biases", "BF16", i == bad_shard ? bad_scales : std::vector<int64_t>{r, 2}});
    }
    return v;
  };
  const std::string pleq = R"({"quantization":{"bits":4,"group_size":64,"p.0":{"bits":4,"group_size":32},)"
                           R"("p.1":{"bits":4,"group_size":32},"p.2":{"bits":4,"group_size":32},"p.3":{"bits":4,"group_size":32}}})";
  // A small Qwen3.5-style config with one key overridden (or added): "key", "json value".
  auto cfgm = [](const std::vector<std::pair<std::string, std::string>>& over) {
    std::map<std::string, std::string> c = {
        {"hidden_size", "128"}, {"intermediate_size", "256"}, {"num_hidden_layers", "4"}, {"vocab_size", "1000"},
        {"full_attention_interval", "4"}, {"num_attention_heads", "4"}, {"num_key_value_heads", "2"}, {"head_dim", "64"},
        {"rms_norm_eps", "1e-6"}, {"rope_theta", "1000000"}, {"partial_rotary_factor", "0.25"},
        {"linear_num_key_heads", "2"}, {"linear_num_value_heads", "2"}, {"linear_key_head_dim", "128"},
        {"linear_value_head_dim", "64"}, {"linear_conv_kernel_dim", "4"}};
    for (auto& [k, v] : over) c[k] = v;
    std::string o = "{";
    for (auto& [k, v] : c) o += (o.size() > 1 ? "," : "") + std::string("\"") + k + "\":" + v;
    return o + "}";
  };
  auto cfg = [&](const std::string& key = "", const std::string& val = "") {
    return key.empty() ? cfgm({}) : cfgm({{key, val}});
  };
  // MoE geometry (Codex review 2026-11-04, R02): the routing kernels hold at most 512 experts.
  auto moe_cfg = [&](const std::string& experts) {
    return cfgm({{"num_experts", experts}, {"num_experts_per_tok", "2"}, {"moe_intermediate_size", "256"},
                 {"shared_expert_intermediate_size", "256"}});
  };
  struct LC { const char* name; std::string config; std::vector<T> ts; const char* what; int want; };
  std::vector<LC> cases = {
      {"ngram I64[3]", ng, {{"mult", "I64", {3}}}, "ngram", 0},
      {"ngram I64[32] (R01 repro)", ng, {{"mult", "I64", {32}}}, "ngram", 1},
      {"ngram F64[3]", ng, {{"mult", "F64", {3}}}, "ngram", 1},
      {"ngram I64[2] short", ng, {{"mult", "I64", {2}}}, "ngram", 1},
      {"ngram_size 5", R"({"ngram_size":5,"heads_per_ngram":1,"eos_token_id":0})", {{"mult", "I64", {5}}}, "ngram", 1},
      {"ngram heads 0", R"({"ngram_size":3,"heads_per_ngram":0,"eos_token_id":0})", {{"mult", "I64", {3}}}, "ngram", 1},
      {"qlinear 4-bit", "{}", lin("U32", {4, 16}, "BF16", {4, 2}), "qlinear", 0},
      {"qlinear 8-bit", "{}", lin("U32", {4, 32}, "BF16", {4, 2}), "qlinear", 0},
      {"qlinear F32 scales", "{}", lin("U32", {4, 16}, "F32", {4, 2}), "qlinear", 1},
      {"qlinear biases shape", "{}", lin("U32", {4, 16}, "BF16", {4, 2}, {4, 3}), "qlinear", 1},
      {"qlinear rank-3 weight", "{}", lin("U32", {1, 4, 16}, "BF16", {4, 2}), "qlinear", 1},
      {"qlinear 5-bit", "{}", lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear", 1},
      {"qlinear I32 weight", "{}", lin("I32", {4, 16}, "BF16", {4, 2}), "qlinear", 1},
      {"qlinear bf16", "{}", {{"l.weight", "BF16", {4, 128}}}, "qlinear", 0},
      {"qlinear bf16 rank 1", "{}", {{"l.weight", "BF16", {512}}}, "qlinear", 1},
      {"qlinear_any 5-bit", q5, lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear_any", 0},
      {"qlinear_w 5-bit", q5, lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear_w", 0},
      {"qlinear_any 4-bit g32", R"({"quantization":{"bits":4,"group_size":32}})", lin("U32", {4, 16}, "BF16", {4, 4}), "qlinear_any", 0},
      {"qlinear_any scales too wide", q5, lin("U32", {4, 20}, "BF16", {4, 8}), "qlinear_any", 1},
      {"qlinear_any scales rows", q5, lin("U32", {4, 20}, "BF16", {8, 2}), "qlinear_any", 1},
      {"qlinear_any bits 0", R"({"quantization":{"bits":0,"group_size":64}})", lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear_any", 1},
      {"qlinear_any group 0", R"({"quantization":{"bits":5,"group_size":0}})", lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear_any", 1},
      {"qlinear_any group 48", R"({"quantization":{"bits":5,"group_size":48}})", lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear_any", 1},
      {"qlinear_any bits string", R"({"quantization":{"bits":"5","group_size":64}})", lin("U32", {4, 20}, "BF16", {4, 2}), "qlinear_any", 1},
      {"qlinear_any 0 rows", q5, lin("U32", {0, 20}, "BF16", {0, 2}), "qlinear_any", 1},
      {"qlinear_any 3-bit partial row", R"({"quantization":{"bits":3,"group_size":64}})", lin("U32", {4, 1}, "BF16", {4, 1}), "qlinear_any", 1},
      {"qlinear_any F32 biases", q5, std::vector<T>{{"l.weight", "U32", {4, 20}}, {"l.scales", "BF16", {4, 2}}, {"l.biases", "F32", {4, 2}}}, "qlinear_any", 1},
      {"bf16 rows", "{}", {{"l.weight", "BF16", {2, 128}}}, "bf16_rows", 0},
      {"bf16 rows K mismatch", "{}", {{"l.weight", "BF16", {2, 64}}}, "bf16_rows", 1},
      {"bf16 rows quantized", q4, lin("U32", {2, 16}, "BF16", {2, 2}), "bf16_rows", 0},
      {"bf16 rows scales too wide", q4, lin("U32", {2, 16}, "BF16", {2, 4}), "bf16_rows", 1},
      {"bf16_q8", "{}", {{"l.weight", "BF16", {4, 128}}}, "bf16_q8", 0},
      {"bf16_q8 K 100", "{}", {{"l.weight", "BF16", {4, 100}}}, "bf16_q8", 1},
      {"bf16_q8 rank 3", "{}", {{"l.weight", "BF16", {1, 4, 128}}}, "bf16_q8", 1},
      {"moe", "{}", moe({2, 4, 16}, {2, 4, 2}), "moe", 0},
      {"moe 2-D", "{}", moe({4, 16}, {4, 2}), "moe", 0},
      {"moe rank-1 weight", "{}", moe({64}, {4, 2}), "moe", 1},
      {"moe scales K (2-bit)", "{}", moe({2, 4, 16}, {2, 4, 4}), "moe", 1},
      {"moe scales N", "{}", moe({2, 4, 16}, {2, 5, 2}), "moe", 1},
      {"moe scales E", "{}", moe({2, 4, 16}, {3, 4, 2}), "moe", 1},
      {"moe scales rank", "{}", moe({2, 4, 16}, {8, 2}), "moe", 1},
      {"moe F32 biases", "{}", moe({2, 4, 16}, {2, 4, 2}, "F32"), "moe", 1},
      // 2-/3-bit stacks (oQ3e) widen to 4 bits, but only when config.json says that width
      {"moe 3-bit", R"({"quantization":{"bits":3,"group_size":64}})", moe({2, 4, 6}, {2, 4, 1}), "moe", 0},
      {"moe 2-bit", R"({"quantization":{"bits":2,"group_size":64}})", moe({2, 4, 16}, {2, 4, 4}), "moe", 0},
      {"moe 3-bit, config 4-bit", "{}", moe({2, 4, 6}, {2, 4, 1}), "moe", 1},
      {"moe 3-bit partial row", R"({"quantization":{"bits":3,"group_size":64}})", moe({2, 4, 5}, {2, 4, 1}), "moe", 1},
      {"ple", pleq, ple(-1, {}), "ple", 0},
      {"ple shard scales too wide", pleq, ple(2, {2, 4}), "ple", 1},
      {"ple uneven shards", pleq, ple(-1, {}, 3), "ple", 1},
      {"config", cfg(), {{"x", "U8", {1}}}, "config", 0},
      {"config kv heads 0", cfg("num_key_value_heads", "0"), {{"x", "U8", {1}}}, "config", 1},
      {"config heads 3/2", cfg("num_attention_heads", "3"), {{"x", "U8", {1}}}, "config", 1},
      {"config layers 0", cfg("num_hidden_layers", "0"), {{"x", "U8", {1}}}, "config", 1},
      {"config linear heads 0", cfg("linear_num_key_heads", "0"), {{"x", "U8", {1}}}, "config", 1},
      {"config head_dim string", cfg("head_dim", "\"64\""), {{"x", "U8", {1}}}, "config", 1},
      {"config vocab 2^31", cfg("vocab_size", "2147483648"), {{"x", "U8", {1}}}, "config", 1},
      {"config eps 0", cfg("rms_norm_eps", "0"), {{"x", "U8", {1}}}, "config", 1},
      {"config layer_types short", cfg("layer_types", "[\"linear_attention\"]"), {{"x", "U8", {1}}}, "config", 1},
      // R02 (2026-11-04): kernel capacities. moe_513 is the review's probe config (accepted before: exit 0).
      {"config experts 512", moe_cfg("512"), {{"x", "U8", {1}}}, "config", 0},
      {"config experts 513 (R02 repro)", moe_cfg("513"), {{"x", "U8", {1}}}, "config", 1},
      {"config experts 65536", moe_cfg("65536"), {{"x", "U8", {1}}}, "config", 1},
      {"config experts 8", moe_cfg("8"), {{"x", "U8", {1}}}, "config", 0},
      {"config conv kernel 3", cfg("linear_conv_kernel_dim", "3"), {{"x", "U8", {1}}}, "config", 1},
      {"config conv kernel 5", cfg("linear_conv_kernel_dim", "5"), {{"x", "U8", {1}}}, "config", 1},
      {"config linear key dim 64", cfg("linear_key_head_dim", "64"), {{"x", "U8", {1}}}, "config", 1},
      {"config linear key dim 256", cfg("linear_key_head_dim", "256"), {{"x", "U8", {1}}}, "config", 1},
      {"config head_dim 512", cfg("head_dim", "512"), {{"x", "U8", {1}}}, "config", 0},
      {"config head_dim 1024", cfg("head_dim", "1024"), {{"x", "U8", {1}}}, "config", 1},
  };
  int fails = 0;
  for (auto& c : cases) {
    std::string d = tmp_dir();
    const std::string& conf = c.config;
    write_ckpt(d, conf, c.ts);
    int got = load_in_child(d, c.what);
    bool pass = got == c.want;
    fails += !pass;
    printf("%s %-30s exit %d (want %d)\n", pass ? "ok  " : "FAIL", c.name, got, c.want);
    std::string rm = "rm -rf " + d;
    system(rm.c_str());
  }
  printf("weights_test loaders: %zu/%zu passed\n", cases.size() - fails, cases.size());
  return fails;
}

// 2-/3-bit MoE stacks widened to 4 bits at load (oQ3e): every dequantised value must equal the source's. Two parts
// stacked along N (gate + up), random codes, scales and biases; the source is decoded here independently of the loader
// (MLX's little-endian bit stream), the loaded stack from its 4-bit nibbles, and q, scale and bias compared bit for bit
// (so s * q + b is the same value). Also a 4-bit stack loads byte for byte as stored (the old path).
static int moe_widen_cases() {
  int fails = 0;
  for (int sb : {2, 3, 4}) {
    for (int gs : {64, 128}) {
      const int E = 3, N0 = 4, N1 = 8, K = 256, G = K / gs, wk = K * sb / 32;
      std::string d = tmp_dir();
      const std::string conf = R"({"quantization":{"bits":)" + std::to_string(sb) + R"(,"group_size":)" + std::to_string(gs) + "}}";
      write_ckpt(d, conf, {{"a.weight", "U32", {E, N0, wk}}, {"a.scales", "BF16", {E, N0, G}}, {"a.biases", "BF16", {E, N0, G}},
                           {"b.weight", "U32", {E, N1, wk}}, {"b.scales", "BF16", {E, N1, G}}, {"b.biases", "BF16", {E, N1, G}}});
      {  // random payload after the header
        FILE* f = fopen((d + "/model.safetensors").c_str(), "r+b");
        uint64_t hl = 0;
        fread(&hl, 8, 1, f);
        fseek(f, 0, SEEK_END);
        const long end = ftell(f);
        fseek(f, (long)(8 + hl), SEEK_SET);
        uint32_t x = 0x9e3779b9u * (uint32_t)(sb * 131 + gs);
        for (long i = 8 + (long)hl; i < end; i++) { x ^= x << 13, x ^= x >> 17, x ^= x << 5; fputc((int)(x & 0xff), f); }
        fclose(f);
      }
      fflush(stdout);
      pid_t pid = fork();
      if (pid == 0) {
        if (!knob::raw(KN::WEIGHTS_TEST_VERBOSE)) freopen("/dev/null", "w", stderr);
        Checkpoint ck(d);
        const char* lib = knob::raw(KN::WEIGHTS_TEST_METALLIB);
        Gpu g(lib ? lib : "build/core.metallib");
        MoeW m = load_moe(g, ck, {"a", "b"});
        if (m.bits != 4 || m.sbits != sb || m.K != K || m.N != N0 + N1 || m.E != E) _exit(2);
        const uint8_t* W = m.wq.ptr<uint8_t>();
        const uint16_t *S = m.s.ptr<uint16_t>(), *B = m.b.ptr<uint16_t>();
        size_t bad = 0;
        const char* parts[2] = {"a", "b"};
        const int ns[2] = {N0, N1};
        for (int pi = 0, n0 = 0; pi < 2; n0 += ns[pi], pi++) {
          std::vector<uint8_t> w((size_t)E * ns[pi] * wk * 4);
          std::vector<uint16_t> s((size_t)E * ns[pi] * G), b(s.size());
          ck.read_into(ck.info(std::string(parts[pi]) + ".weight"), w.data(), w.size());
          ck.read_into(ck.info(std::string(parts[pi]) + ".scales"), s.data(), s.size() * 2);
          ck.read_into(ck.info(std::string(parts[pi]) + ".biases"), b.data(), b.size() * 2);
          for (int e = 0; e < E; e++)
            for (int n = 0; n < ns[pi]; n++) {
              const size_t sr = (size_t)e * ns[pi] + n, dr = (size_t)e * m.N + n0 + n;
              const uint8_t* src = w.data() + sr * wk * 4;
              for (int k = 0; k < K; k++) {
                uint32_t q = 0;
                for (int t = 0; t < sb; t++) {
                  const size_t bit = (size_t)k * sb + t;
                  q |= ((src[bit >> 3] >> (bit & 7)) & 1u) << t;
                }
                const uint32_t q4 = (W[dr * (K / 2) + k / 2] >> (4 * (k & 1))) & 15u;
                const uint16_t s0 = s[sr * G + k / gs], b0 = b[sr * G + k / gs];
                const uint16_t s1 = S[dr * (K / 64) + k / 64], b1 = B[dr * (K / 64) + k / 64];
                bad += q != q4 || s0 != s1 || b0 != b1;
              }
              if (sb == 4 && memcmp(src, W + dr * (K / 2), K / 2)) bad++;  // the old path: rows as stored
            }
        }
        _exit(bad ? 3 : 0);
      }
      int st = 0;
      waitpid(pid, &st, 0);
      const int got = WIFEXITED(st) ? WEXITSTATUS(st) : 128 + WTERMSIG(st);
      fails += got != 0;
      printf("%s moe widen %d-bit g%-3d -> 4-bit g64 values equal   exit %d (want 0)\n", got ? "FAIL" : "ok  ", sb, gs, got);
      system(("rm -rf " + d).c_str());
    }
  }
  printf("weights_test moe widen: %s\n", fails ? "FAIL" : "ok");
  return fails;
}

// Uncached reads (refactor P1): read_direct through an F_NOCACHE fd must return exactly what pread does, for unaligned
// offsets and lengths, lengths over one 64 MiB bounce chunk, the file's tail, and from several threads at once (the
// bounce buffer is per thread). Also the INFERD_NOCACHE=0 warning rule: above 25% of RAM or 50% of free memory.
static int direct_read_cases() {
  int fails = 0;
  std::string d = tmp_dir(), path = d + "/blob.bin";
  const size_t N = ((size_t)150 << 20) + 12345;  // 150 MiB + an odd tail
  std::vector<uint8_t> ref(N);
  uint64_t x = 0x9e3779b97f4a7c15ull;
  for (size_t i = 0; i < N; i++) { x ^= x << 13; x ^= x >> 7; x ^= x << 17; ref[i] = (uint8_t)x; }
  FILE* f = fopen(path.c_str(), "wb");
  fwrite(ref.data(), 1, N, f);
  fclose(f);
  int fd = open(path.c_str(), O_RDONLY);
  fcntl(fd, F_NOCACHE, 1);
  fcntl(fd, F_RDAHEAD, 0);
  struct R { size_t off, n; };
  const std::vector<R> rs = {{0, 1}, {1, 16383}, {16383, 2}, {12345, (size_t)70 << 20}, {N - 7, 7}, {N - 100000, 100000},
                             {3, N - 3}, {16384, 16384}, {(size_t)64 << 20, (size_t)64 << 20}, {777, 0}};
  for (auto& r : rs) {
    std::vector<uint8_t> out(r.n + 1, 0xee);
    Checkpoint::read_direct(fd, (char*)out.data(), r.n, r.off);
    const bool ok = memcmp(out.data(), ref.data() + r.off, r.n) == 0 && out[r.n] == 0xee;
    fails += !ok;
    printf("%s read_direct off %zu len %zu\n", ok ? "ok  " : "FAIL", r.off, r.n);
  }
  std::vector<std::thread> th;
  std::atomic<int> bad{0};
  for (int t = 0; t < 4; t++)
    th.emplace_back([&, t] {
      for (int k = 0; k < 6; k++) {
        const size_t off = (size_t)(t * 7919 + k * 104729) * 131 % (N / 2), n = ((size_t)(t + 1) << 22) + 977 * k;
        std::vector<uint8_t> out(n);
        Checkpoint::read_direct(fd, (char*)out.data(), n, off);
        if (memcmp(out.data(), ref.data() + off, n) != 0) bad++;
      }
    });
  for (auto& t : th) t.join();
  fails += bad != 0;
  printf("%s read_direct from 4 threads\n", bad == 0 ? "ok  " : "FAIL");
  close(fd);
  const uint64_t G = 1ull << 30;
  struct U { uint64_t total, ram, avail; bool want; };
  const std::vector<U> us = {{15 * G, 64 * G, 40 * G, false}, {17 * G, 64 * G, 40 * G, true}, {15 * G, 64 * G, 20 * G, true},
                             {99 * G, 512 * G, 400 * G, false}, {99 * G, 512 * G, 150 * G, true}, {15 * G, 64 * G, 0, false},
                             {390 * G, 512 * G, 480 * G, true}};
  for (auto& u : us) {
    const bool got = Checkpoint::cache_risky(u.total, u.ram, u.avail);
    fails += got != u.want;
    printf("%s cache_risky(%llu GiB, ram %llu, free %llu) = %d\n", got == u.want ? "ok  " : "FAIL", u.total / G, u.ram / G,
           u.avail / G, got);
  }
  printf("free memory now: %.1f GiB\n", Checkpoint::free_bytes() / 1073741824.0);
  system(("rm -rf " + d).c_str());
  return fails;
}

// Name maps and the content id (P17): an HF-named checkpoint indexes under the canonical (MLX) names; a dropped
// prefix is left out; two source names that map to one canonical name are refused; the id is stable across opens and
// changes with any header byte.
static int name_map_cases() {
  int fails = 0;
  auto check = [&](bool ok, const char* what) { fails += !ok; printf("%s %s\n", ok ? "ok  " : "FAIL", what); };
  formats::NameMap m = formats::NameMap::hf_qwen35();
  check(m.canonical("model.language_model.layers.3.self_attn.q_proj.weight") == "language_model.model.layers.3.self_attn.q_proj.weight", "hf name: layer tensor");
  check(m.canonical("lm_head.weight") == "language_model.lm_head.weight", "hf name: head");
  check(m.canonical("mtp.fc.weight") == "mtp.fc.weight", "hf name: mtp unchanged");
  check(formats::NameMap::mlx().canonical("model.language_model.x") == "model.language_model.x", "mlx map is the identity");
  std::string d = tmp_dir();
  write_ckpt(d, "{}", {{"model.language_model.norm.weight", "BF16", {8}}, {"lm_head.weight", "BF16", {4, 8}},
                       {"model.visual.patch.weight", "BF16", {2}}});
  std::string id1;
  {
    formats::NameMap md = m;
    md.drop = {"model.visual."};
    Checkpoint ck(d, md);
    check(ck.has("language_model.model.norm.weight") && ck.has("language_model.lm_head.weight") && ck.t.size() == 2,
          "hf checkpoint indexes under canonical names, vision dropped");
    std::vector<uint16_t> v(8, 0);
    ck.read_into(ck.info("language_model.model.norm.weight"), v.data(), 16);
    check(v[0] == 0x1111 && v[7] == 0x1111, "renamed tensor reads its bytes");
    id1 = ck.src->id();
    Checkpoint ck2(d, md);
    check(id1 == ck2.src->id() && id1.size() == 64, "content id stable");
    Checkpoint ck3(d);
    check(ck3.src->id() == id1, "content id independent of the name map");
  }
  write_ckpt(d, "{}", {{"model.language_model.norm.weight", "BF16", {8}}, {"lm_head.weight", "BF16", {4, 9}}});
  {
    Checkpoint ck(d, m);
    check(ck.src->id() != id1, "content id changes with the header");
  }
  // collision: the canonical name exists in the source and a rule maps another tensor onto it
  write_ckpt(d, "{}", {{"lm_head.weight", "BF16", {2}}, {"language_model.lm_head.weight", "BF16", {2}}});
  fflush(stdout);
  pid_t pid = fork();
  if (pid == 0) { freopen("/dev/null", "w", stderr); Checkpoint ck(d, m); _exit(0); }
  int st = 0;
  waitpid(pid, &st, 0);
  check(WIFEXITED(st) && WEXITSTATUS(st) == 1, "two source names on one canonical name refused");
  system(("rm -rf " + d).c_str());
  printf("weights_test names: %s\n", fails ? "FAIL" : "ok");
  return fails;
}

// LOAD_QUANT + the conversion cache (loaders slice 3): a bf16 Qwen-family checkpoint opened with LOAD_QUANT=4 presents
// U32 codes + bf16 scales / biases; with LOAD_CACHE=1 the first open writes an entry, the second reads it (a hit), and
// both give identical bytes; a non-Qwen model_type is refused.
static int quant_cache_cases() {
  int fails = 0;
  auto check = [&](bool ok, const char* what) { fails += !ok; printf("%s %s\n", ok ? "ok  " : "FAIL", what); };
  std::string d = tmp_dir(), cdir = tmp_dir();
  // bf16 data: write_ckpt fills 0x11 bytes; a constant matrix is a valid (degenerate) quantisation input
  write_ckpt(d, R"({"model_type":"qwen3_5"})", {{"language_model.model.layers.0.mlp.down_proj.weight", "BF16", {8, 128}},
                                              {"language_model.model.norm.weight", "BF16", {128}}});
  setenv("LOAD_QUANT", "4", 1);
  setenv("LOAD_CACHE", "1", 1);
  setenv("LOAD_CACHE_DIR", cdir.c_str(), 1);
  const std::string p = "language_model.model.layers.0.mlp.down_proj";
  std::vector<uint8_t> a(8 * 64), b(8 * 64);
  std::vector<uint16_t> as(16), bs(16);
  {
    Checkpoint ck(d);
    check(ck.info(p + ".weight").dtype == "U32" && ck.info(p + ".weight").shape == std::vector<int64_t>({8, 16}) &&
          ck.info(p + ".scales").shape == std::vector<int64_t>({8, 2}) && ck.config["quantization"]["bits"].i() == 4,
          "LOAD_QUANT=4: U32 [8, 16] codes, [8, 2] scales, config quantization");
    ck.read_into(ck.info(p + ".weight"), a.data(), a.size());
    ck.read_into(ck.info(p + ".scales"), as.data(), as.size() * 2);
    std::vector<uint16_t> tmp(16);
    ck.read_into(ck.info(p + ".biases"), tmp.data(), tmp.size() * 2);
    std::vector<uint16_t> nrm(128);
    ck.read_into(ck.info("language_model.model.norm.weight"), nrm.data(), 256);
    ck.finish_load();
    check(ck.summary().find("cache written") != std::string::npos, "first open writes the cache");
  }
  {
    Checkpoint ck(d);
    check(ck.summary().find("cache hit") != std::string::npos, "second open is a cache hit");
    ck.read_into(ck.info(p + ".weight"), b.data(), b.size());
    ck.read_into(ck.info(p + ".scales"), bs.data(), bs.size() * 2);
    check(a == b && as == bs, "cache hit bytes == converted bytes");
  }
  write_ckpt(d, R"({"model_type":"inkling2_loop"})", {{"w.weight", "BF16", {8, 128}}});
  fflush(stdout);
  pid_t pid = fork();
  if (pid == 0) { freopen("/dev/null", "w", stderr); Checkpoint ck(d); _exit(0); }
  int st = 0;
  waitpid(pid, &st, 0);
  check(WIFEXITED(st) && WEXITSTATUS(st) == 1, "LOAD_QUANT refused for a non-Qwen model_type");
  unsetenv("LOAD_QUANT");
  unsetenv("LOAD_CACHE");
  unsetenv("LOAD_CACHE_DIR");
  system(("rm -rf " + d + " " + cdir).c_str());
  printf("weights_test quant/cache: %s\n", fails ? "FAIL" : "ok");
  return fails;
}

// --hash: see the header. Weights are filled on the CPU or by command buffers the constructor waits for (the W4A8
// flip, tile-major repacks), so the contents are final when it returns.
static int hash_model(const std::string& dir, const char* out_path, const char* argv0) {
  std::string root = argv0;
  root = root.find('/') == std::string::npos ? "." : root.substr(0, root.rfind('/'));
  std::vector<id<MTLBuffer>> bufs;
  std::string family;
  double t0 = 0;
  @autoreleasepool {
    const bool gguf = dir.size() > 5 && dir.compare(dir.size() - 5, 5, ".gguf") == 0;  // a GGUF file: the Qwen35 family
    const json::Value cfg = gguf ? json::Value() : json::parse(Checkpoint::slurp(dir + "/config.json"));
    const bool ink = !gguf && cfg.has("model_type") && cfg["model_type"].type == json::Value::Str &&
                     cfg["model_type"].s.find("inkling") != std::string::npos;
    Gpu g(root + (ink ? "/inkling.metallib" : "/core.metallib"));
    g.track = &bufs;
    auto t = std::chrono::steady_clock::now();
    Checkpoint ck(dir);
    std::unique_ptr<Model> qm;
    std::unique_ptr<Inkling> im;
    if (ink) {
      family = "inkling";
      im = std::make_unique<Inkling>(g, ck, 256, 1, 2, 2048, 1, 256);
    } else {
      family = family_for(ck.config);
      qm = make_model(g, ck, {256, 1, 2, 4, 64});
    }
    t0 = std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
    g.track = nullptr;
    FILE* f = out_path ? fopen(out_path, "w") : stdout;
    if (!f) { perror(out_path); return 2; }
    CC_SHA256_CTX all;
    CC_SHA256_Init(&all);
    size_t total = 0;
    for (size_t i = 0; i < bufs.size(); i++) {
      unsigned char h[CC_SHA256_DIGEST_LENGTH];
      const char* p = (const char*)bufs[i].contents;
      const size_t n = bufs[i].length;
      CC_SHA256_CTX c;
      CC_SHA256_Init(&c);
      for (size_t o = 0; o < n; o += (size_t)1 << 30) CC_SHA256_Update(&c, p + o, (CC_LONG)std::min(n - o, (size_t)1 << 30));
      CC_SHA256_Final(h, &c);
      CC_SHA256_Update(&all, h, sizeof h);
      fprintf(f, "%zu %zu ", i, n);
      for (unsigned char b : h) fprintf(f, "%02x", b);
      fprintf(f, "\n");
      total += n;
    }
    unsigned char h[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(h, &all);
    fprintf(f, "total %zu buffers %.3f GiB ", bufs.size(), total / 1073741824.0);
    for (unsigned char b : h) fprintf(f, "%02x", b);
    fprintf(f, "\n");
    if (f != stdout) fclose(f);
    fprintf(stderr, "weights_test --hash %s (%s): %zu buffers, %.2f GiB, loaded in %.1f s; total ", dir.c_str(), family.c_str(),
            bufs.size(), total / 1073741824.0, t0);
    for (unsigned char b : h) fprintf(stderr, "%02x", b);
    fprintf(stderr, "\n");
    bufs.clear();
  }
  return 0;
}

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--hash") {
    int one = 1;
    knob::init(one, argv, "weights_test");
    return hash_model(argv[2], argc > 3 ? argv[3] : nullptr, argv[0]);
  }
  if (argc > 1) {
    int bad = 0;
    for (int i = 1; i < argc; i++) {
      Checkpoint ck(argv[i]);
      size_t bytes = 0;
      for (auto& [k, v] : ck.t) bytes += v.nbytes;
      printf("ok %s: %zu tensors, %.2f GiB\n", argv[i], ck.t.size(), bytes / 1073741824.0);
    }
    return bad;
  }
  struct Case { const char* name; std::string header; size_t data; int64_t hlen; bool trunc; int want; };
  const std::string ok = R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}})";
  std::vector<Case> cases = {
      {"valid", ok, 12, -1, false, 0},
      {"valid with metadata", R"({"__metadata__":{"format":"mlx"},"w":{"dtype":"U32","shape":[4,2],"data_offsets":[0,32]}})", 32, -1, false, 0},
      {"header length past EOF", ok, 12, 1 << 20, false, 1},
      {"header length 2^64-1", ok, 12, -2 & 0x7fffffffffffffffll, false, 1},
      {"header length 0", ok, 12, 0, false, 1},
      {"truncated header", ok, 0, -1, true, 1},
      {"header not JSON", "{\"w\":", 12, -1, false, 1},
      {"header not an object", "[1,2]", 12, -1, false, 1},
      {"offsets past data", R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,12]}})", 8, -1, false, 1},
      {"offsets reversed", R"({"w":{"dtype":"BF16","shape":[0],"data_offsets":[8,4]}})", 12, -1, false, 1},
      {"offset 2^64-1", R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[18446744073709551615,12]}})", 12, -1, false, 1},
      {"negative offset", R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[-4,8]}})", 12, -1, false, 1},
      {"shape/range mismatch", R"({"w":{"dtype":"BF16","shape":[2,4],"data_offsets":[0,12]}})", 12, -1, false, 1},
      {"dtype size mismatch", R"({"w":{"dtype":"F32","shape":[2,3],"data_offsets":[0,12]}})", 12, -1, false, 1},
      {"shape product overflow", R"({"w":{"dtype":"BF16","shape":[4294967296,4294967296,4],"data_offsets":[0,0]}})", 12, -1, false, 1},
      {"negative dim", R"({"w":{"dtype":"BF16","shape":[-2,-3],"data_offsets":[0,12]}})", 12, -1, false, 1},
      {"fractional dim", R"({"w":{"dtype":"BF16","shape":[1.5,4],"data_offsets":[0,12]}})", 12, -1, false, 1},
      {"unknown dtype", R"({"w":{"dtype":"Q7","shape":[2,3],"data_offsets":[0,12]}})", 12, -1, false, 1},
      {"missing offsets", R"({"w":{"dtype":"BF16","shape":[2,3]}})", 12, -1, false, 1},
      {"three offsets", R"({"w":{"dtype":"BF16","shape":[2,3],"data_offsets":[0,6,12]}})", 12, -1, false, 1},
      {"tensor not an object", R"({"w":[1]})", 12, -1, false, 1},
  };
  int fails = 0;
  for (auto& c : cases) {
    std::string d = tmp_dir();
    write_case(d, c.header, c.data, c.hlen, c.trunc);
    int got = index_in_child(d);
    bool pass = got == c.want;
    fails += !pass;
    printf("%s %-24s exit %d (want %d)\n", pass ? "ok  " : "FAIL", c.name, got, c.want);
    std::string rm = "rm -rf " + d;
    system(rm.c_str());
  }
  printf("weights_test: %zu/%zu passed\n", cases.size() - fails, cases.size());
  fails += loader_cases();
  fails += moe_widen_cases();
  fails += direct_read_cases();
  fails += name_map_cases();
  fails += quant_cache_cases();
  return fails != 0;
}
