// Adversarial tests for the FV51MAC1 reader (src/formats/fv51.h), host-only: no GPU, no weights (lane pr50,
// 26 Dec 2026). Builds a small valid FV51MAC1 file (2 layers: a local one and a global loop layer with EoRA and the
// dynamic convs; 2 experts; a 128-token vocabulary over all four head and embedding tiers), then:
//   valid     the file is accepted, and the dims, tiers and tables read back as written;
//   targeted  one malformation per check fv51::Pack makes (header length, JSON, config pins and ranges, table
//             offsets / sizes / duplicates, every index table, the experts' bit widths and offsets): each must be
//             REFUSED (exit status 1);
//   truncate  the valid file cut at every byte of its first 64, then at evenly spaced points: refused, never a crash;
//   random    seeded byte mutations of the 16-byte prefix and the header (even cases) or of the index tables (odd):
//             accepted or refused, never a crash.
// Each case runs in a forked child, since the reader exits on a bad file; a child killed by a signal (or by
// ASan / UBSan: build with -fsanitize=address,undefined) fails the test. Cases are APFS clones of one base file
// (clonefile), so the 33 MB file is written once.
//   build/fv51_test [-v] [random-cases (default 400)] [seed (default 51)]
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>
#if defined(__APPLE__)
#include <sys/clonefile.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <map>
#include <string>
#include <vector>
#include "formats/fv51.h"

namespace {
constexpr size_t kHdrCap = 64 << 10;  // the header is padded with spaces to this many bytes: data offsets stay put
constexpr int D = 2304, I = 1152, QC = 3072, KVC = 1024, H = 24, DR = 16, REL = 8, E = 2, RANK = 4, L = 2, VU = 128;
constexpr int N4 = 32, N3 = 32, NT = 32, N0 = 32, TAIL_R = 7, RG = 4, RD = 5;  // expert bit widths: gu 4, dn 5

struct Ent {
  std::string name, dtype;
  std::vector<int64_t> shape;
  uint64_t off = 0, nb = 0;
  std::string raw_off, raw_nb;  // non-empty: written verbatim instead of the numbers
};
struct Model {
  std::map<std::string, std::string> cfg;  // config key -> JSON text
  std::string loop = R"({"core_start": 1, "core_end": 2, "num_passes": 2, "gate_rank": 4})";
  std::string local_ids = "[0]";
  std::string attn_bits = R"({"L00.k": 5, "L01.v": 5})";
  std::string head_meta = R"({"n4": 32, "n3": 32, "nt": 32, "n0": 32})";
  std::string embed_meta = R"({"tail_r": 7})";
  std::string extra;  // appended inside the top-level object
  std::vector<Ent> ents;
  Ent* find(const std::string& n) {
    for (auto& e : ents)
      if (e.name == n) return &e;
    fprintf(stderr, "fv51_test: no entry %s\n", n.c_str());
    exit(2);
  }
};

std::string header_text(const Model& m) {
  std::string s = "{\"config\": {";
  bool first = true;
  for (auto& [k, v] : m.cfg) {
    if (v.empty()) continue;  // removed key
    s += (first ? "" : ", ") + ("\"" + k + "\": " + v);
    first = false;
  }
  if (!m.loop.empty()) s += ", \"loop_config\": " + m.loop;
  if (!m.local_ids.empty()) s += ", \"local_layer_ids\": " + m.local_ids;
  s += "}, \"entries\": [";
  for (size_t i = 0; i < m.ents.size(); i++) {
    const Ent& e = m.ents[i];
    s += i ? ", " : "";
    s += "{\"name\": \"" + e.name + "\", \"dtype\": \"" + e.dtype + "\", \"shape\": [";
    for (size_t j = 0; j < e.shape.size(); j++) s += (j ? ", " : "") + std::to_string(e.shape[j]);
    s += "], \"offset\": " + (e.raw_off.empty() ? std::to_string(e.off) : e.raw_off);
    s += ", \"nbytes\": " + (e.raw_nb.empty() ? std::to_string(e.nb) : e.raw_nb) + "}";
  }
  s += "]";
  if (!m.attn_bits.empty()) s += ", \"attn_bits\": " + m.attn_bits;
  if (!m.head_meta.empty()) s += ", \"head_meta\": " + m.head_meta;
  if (!m.embed_meta.empty()) s += ", \"embed_meta\": " + m.embed_meta;
  s += m.extra + "}";
  return s;
}

// The valid model: every tensor the loader reads, at its exact size, data from offset 16 + kHdrCap (64-aligned).
Model base_model() {
  Model m;
  m.cfg = {{"hidden_size", "2304"}, {"num_hidden_layers", "2"}, {"num_attention_heads", "24"},
           {"num_key_value_heads", "8"}, {"head_dim", "128"}, {"vocab_size", "128"}, {"unpadded_vocab_size", "128"},
           {"d_rel", "16"}, {"rel_extent", "8"}, {"sliding_window_size", "8"}, {"n_routed_experts", "2"},
           {"num_experts_per_tok", "1"}, {"intermediate_size", "1152"}, {"sconv_kernel_size", "4"},
           {"n_layers_per_attn_res_block", "1"}};
  auto add = [&](const std::string& n, size_t nb, const char* dt = "|u1", std::vector<int64_t> sh = {}) {
    if (sh.empty()) sh = {(int64_t)nb};
    m.ents.push_back({n, dt, sh, 0, nb, "", ""});
  };
  const size_t rotQ = 81 * 4;
  add("vocab_lut_i8", 4096, "|i1");
  add("exp_cb128k", 16384 * 4 * 2, "<f2");
  add("router_bias", (size_t)L * E * 4, "<f4");
  add("head.t0_w", (size_t)N0 * D * 2, "<f2");
  add("head.t1_pay", (size_t)N4 * D / 2);
  add("head.t1_sc", (size_t)N4 * (D / 128) * 2, "<f2");
  add("head.t2_pay", (size_t)N3 * D * 3 / 8);
  add("head.t2_sc", (size_t)N3 * (D / 128) * 2, "<f2");
  add("head.t3_pay", (size_t)NT / 32 * 4 * 9 * 512);
  add("head.t3_al", (size_t)NT * 2, "<f2");
  add("head.Q", rotQ, "<f4");
  add("head.sg", (size_t)D * 4, "<f4");
  add("head.inv_perm", (size_t)VU * 4, "<u4");
  add("embed.tier_of_tok", VU);
  add("embed.row_of_tok", (size_t)VU * 4, "<u4");
  add("embed.t0_w", (size_t)32 * D * 4, "<f4");
  add("embed.q4_q", (size_t)32 * D / 2);
  add("embed.q4_sc", (size_t)32 * (D / 128) * 2, "<f2");
  add("embed.q3_q", (size_t)32 * D * 3 / 8);
  add("embed.q3_sc", (size_t)32 * (D / 128) * 2, "<f2");
  add("embed.tail_p", (size_t)32 * 4 * 18 * TAIL_R);
  add("embed.tail_al", (size_t)32 * 2, "<f2");
  add("embed.Q", rotQ, "<f4");
  add("embed.sg", (size_t)D * 4, "<f4");
  add("side.embed_tokens.embed_norm.weight", (size_t)D * 2, "<f2");
  add("side.norm.weight", (size_t)D * 4, "<f4");  // an f32 norm: fv_b16 converts either
  add("side.final_input.query", (size_t)D * 4, "<f4");
  add("side.message_input.query", (size_t)1 * 4 * D * 4, "<f4");
  for (int l = 0; l < L; l++) {
    const std::string Lx = fv51::Pack::layer_tag(l), sp = "side.layers." + std::to_string(l) + ".";
    const bool global = l == 1, loop = l == 1;
    if (l > 0) add(sp + "attention_input.query", (size_t)(global ? 3 : 1) * D * 4, "<f4");
    add(sp + "mlp_input.query", (size_t)D * 4, "<f4");
    if (global)
      for (const char* n : {"q_input_layernorm.weight", "k_input_layernorm.weight", "v_input_layernorm.weight"}) add(sp + n, (size_t)D * 2, "<f2");
    else
      add(sp + "input_layernorm.weight", (size_t)D * 2, "<f2");
    add(sp + "post_attention_layernorm.weight", (size_t)D * 2, "<f2");
    add(Lx + ".Q.attn_in", rotQ, "<f4"); add(Lx + ".sg.attn_in", (size_t)D * 4, "<f4");
    add(Lx + ".Q.o_in", 9 * 4, "<f4"); add(Lx + ".sg.o_in", (size_t)QC * 4, "<f4");
    add(Lx + ".Q.gu", rotQ, "<f4"); add(Lx + ".sg.gu", (size_t)D * 4, "<f4");
    add(Lx + ".Q.dn", rotQ, "<f4"); add(Lx + ".sg.dn", (size_t)I * 4, "<f4");
    auto nf4 = [&](const std::string& n, size_t N, size_t K) { add(n + ".pay", N * K / 2); add(n + ".sc", N * (K / 128) * 2, "<f2"); };
    auto nf5 = [&](const std::string& n, size_t N, size_t K) { add(n + ".pay", N * K * 5 / 8); add(n + ".sc", N * (K / 64) * 2, "<f2"); };
    nf4(Lx + ".attn.q", QC, D);
    nf4(Lx + ".attn.og", QC, D);
    nf4(Lx + ".attn.rel", H * DR, D);
    nf4(Lx + ".attn.o", D, QC);
    if (l == 0) { nf5(Lx + ".attn.k", KVC, D); nf4(Lx + ".attn.v", KVC, D); }
    else { nf4(Lx + ".attn.k", KVC, D); nf5(Lx + ".attn.v", KVC, D); }
    if (loop) {
      add(Lx + ".attn.q.eora_A", (size_t)QC * 32 * 2, "<f2", {QC, 32});
      add(Lx + ".attn.q.eora_B", (size_t)32 * D * 2, "<f2", {32, D});
      add(Lx + ".attn.o.eora_A", (size_t)D * 32 * 2, "<f2", {D, 32});
      add(Lx + ".attn.o.eora_B", (size_t)32 * QC * 2, "<f2", {32, QC});
    }
    add(sp + "self_attn.sink_proj.weight", (size_t)H * D * 2, "<f2", {H, D});
    if (global) {
      add(sp + "self_attn.k_proj.sconv.weight_proj.weight", (size_t)32 * D * 2, "<f2", {32, D});
      add(sp + "self_attn.v_proj.sconv.weight_proj.weight", (size_t)32 * D * 2, "<f2", {32, D});
      add(sp + "self_attn.k_proj.sconv.static_weight", (size_t)4 * KVC * 4, "<f4");
      add(sp + "self_attn.v_proj.sconv.static_weight", (size_t)4 * KVC * 4, "<f4");
    } else {
      add(sp + "self_attn.k_proj.sconv.conv1d.weight", (size_t)KVC * 4 * 4, "<f4");
      add(sp + "self_attn.v_proj.sconv.conv1d.weight", (size_t)KVC * 4 * 4, "<f4");
    }
    add(sp + "self_attn.q_proj.norm.scale", (size_t)QC * 2, "<f2");
    add(sp + "self_attn.relative_position_bias.norm.scale", (size_t)H * DR * 2, "<f2");
    add(sp + "self_attn.relative_position_bias.proj", (size_t)DR * REL * 4, "<f4");
    add(sp + "post_attention_convolution.conv1d.weight", (size_t)D * 4 * 4, "<f4");
    add(sp + "post_mlp_convolution.conv1d.weight", (size_t)D * 4 * 4, "<f4");
    add(sp + "mlp.gate.weight", (size_t)E * D * 2, "<f2");
    add(Lx + ".moe.meta", (size_t)E * 16, "<u4");
    add(Lx + ".moe.gu_pay", (size_t)E * fv51::Pack::trellis_bytes(2 * I, D, RG));
    add(Lx + ".moe.dn_pay", (size_t)E * fv51::Pack::trellis_bytes(D, I, RD));
    add(Lx + ".moe.gu_al", (size_t)E * 2 * I * 2, "<f2");
    add(Lx + ".moe.dn_al", (size_t)E * D * 2, "<f2");
    if (loop)
      for (const char* g : {"q_message_gate", "k_message_gate", "v_message_gate", "mlp_message_gate"}) {
        add(sp + g + ".down_proj.weight", (size_t)RANK * 2 * D * 2, "<f2");
        add(sp + g + ".forget_gate_proj.weight", (size_t)D * RANK * 2, "<f2");
        add(sp + g + ".message_gate_proj.weight", (size_t)D * RANK * 2, "<f2");
      }
  }
  uint64_t off = 16 + kHdrCap;
  for (auto& e : m.ents) { off = (off + 63) / 64 * 64; e.off = off; off += e.nb; }
  return m;  // the last entry ends the file: any cut truncates a tensor
}
uint64_t file_end(const Model& m) {
  uint64_t end = 0;
  for (auto& e : m.ents) end = std::max(end, e.off + e.nb);
  return end;
}

std::string tmpdir, base_path;
bool verbose = false;
Model M0;

void put_u32(std::vector<uint8_t>& b, size_t at, uint32_t v) { memcpy(&b[at], &v, 4); }

// The base file: prefix, padded header, data (pseudo-random bytes; the index tables and the expert table valid).
void write_base() {
  const std::string h = header_text(M0);
  if (h.size() > kHdrCap) { fprintf(stderr, "fv51_test: header %zu > cap\n", h.size()); exit(2); }
  std::vector<uint8_t> b(file_end(M0), 0);
  memcpy(b.data(), "FV51MAC1", 8);
  const uint64_t hl = kHdrCap;
  memcpy(&b[8], &hl, 8);
  memset(&b[16], ' ', kHdrCap);
  memcpy(&b[16], h.data(), h.size());
  uint32_t x = 0x9E3779B9u;
  for (size_t i = 16 + kHdrCap; i < b.size(); i++) { x ^= x << 13; x ^= x >> 17; x ^= x << 5; b[i] = (uint8_t)x; }
  auto at = [&](const char* n) { return (size_t)M0.find(n)->off; };
  for (int t = 0; t < VU; t++) {
    b[at("embed.tier_of_tok") + t] = (uint8_t)(t % 4);
    put_u32(b, at("embed.row_of_tok") + 4 * t, (uint32_t)(t / 4));
    put_u32(b, at("head.inv_perm") + 4 * t, (uint32_t)(VU - 1 - t));
  }
  for (int l = 0; l < L; l++) {
    const size_t mo = at((fv51::Pack::layer_tag(l) + ".moe.meta").c_str());
    for (int e = 0; e < E; e++) {
      put_u32(b, mo + 16 * e + 0, RG);
      put_u32(b, mo + 16 * e + 4, RD);
      put_u32(b, mo + 16 * e + 8, (uint32_t)(e * fv51::Pack::trellis_bytes(2 * I, D, RG)));
      put_u32(b, mo + 16 * e + 12, (uint32_t)(e * fv51::Pack::trellis_bytes(D, I, RD)));
    }
  }
  base_path = tmpdir + "/base.weights";
  FILE* f = fopen(base_path.c_str(), "wb");
  if (!f || fwrite(b.data(), 1, b.size(), f) != b.size()) { perror(base_path.c_str()); exit(2); }
  fclose(f);
}

// A copy of the base file (an APFS clone where possible).
std::string clone(const std::string& name) {
  const std::string p = tmpdir + "/" + name + ".weights";
  unlink(p.c_str());
#if defined(__APPLE__)
  if (clonefile(base_path.c_str(), p.c_str(), 0) == 0) return p;
#endif
  FILE* in = fopen(base_path.c_str(), "rb");
  FILE* out = fopen(p.c_str(), "wb");
  if (!in || !out) { perror(p.c_str()); exit(2); }
  std::vector<char> buf(1 << 20);
  size_t n;
  while ((n = fread(buf.data(), 1, buf.size(), in)) > 0) fwrite(buf.data(), 1, n, out);
  fclose(in);
  fclose(out);
  return p;
}
void pwrite_at(const std::string& p, uint64_t at, const void* d, size_t n) {
  const int fd = open(p.c_str(), O_WRONLY);
  if (fd < 0 || pwrite(fd, d, n, (off_t)at) != (ssize_t)n) { perror(p.c_str()); exit(2); }
  close(fd);
}
// Write model m's header into file p (padded to the cap; hdr_len = the cap unless overridden).
void put_header(const std::string& p, const Model& m, uint64_t hdr_len = kHdrCap) {
  const std::string h = header_text(m);
  if (h.size() > kHdrCap) { fprintf(stderr, "fv51_test: header %zu > cap\n", h.size()); exit(2); }
  std::vector<uint8_t> b(16 + kHdrCap, ' ');
  memcpy(b.data(), "FV51MAC1", 8);
  memcpy(&b[8], &hdr_len, 8);
  memcpy(&b[16], h.data(), h.size());
  pwrite_at(p, 0, b.data(), b.size());
}

// Parse and read back what the loader reads.
void exercise(const std::string& path) {
  fv51::Pack pk(path);
  volatile size_t sum = 0;
  for (auto& [n, e] : pk.entries)
    if (e.nbytes) sum += pk.bytes(n, e.nbytes)[0] + pk.bytes(n, e.nbytes)[e.nbytes - 1];
  (void)sum;
}
// 0: child exited 0; 1: exited 1 (refused); -1: anything else (crash, signal, other status)
int run_child(const std::function<void()>& fn) {
  fflush(stdout);
  fflush(stderr);
  const pid_t pid = fork();
  if (pid == 0) {
    if (!verbose) freopen("/dev/null", "w", stderr);
    fn();
    _exit(0);
  }
  int st = 0;
  waitpid(pid, &st, 0);
  if (WIFEXITED(st) && (WEXITSTATUS(st) == 0 || WEXITSTATUS(st) == 1)) return WEXITSTATUS(st);
  return -1;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 1 && std::string(argv[1]) == "-v") { verbose = true; argc--; argv++; }
  const int ncases = argc > 1 ? atoi(argv[1]) : 400;
  const uint32_t seed = argc > 2 ? (uint32_t)atoi(argv[2]) : 51;
  char tpl[] = "/tmp/fv51_test_XXXXXX";
  if (!mkdtemp(tpl)) { perror("mkdtemp"); return 2; }
  tmpdir = tpl;
  int fails = 0, n_ok = 0;
  M0 = base_model();
  write_base();

  // valid: accepted, and what it read is what was written
  if (run_child([&] { exercise(base_path); }) != 0) { printf("FAIL valid file not accepted\n"); fails++; }
  else {
    fv51::Pack pk(base_path);
    const fv51::Dims& d = pk.dims;
    bool ok = d.D == D && d.L == L && d.E == E && d.K == 1 && d.Vu == VU && d.rank == RANK && d.core_start == 1 &&
              d.core_end == 2 && d.global.size() == 2 && !d.global[0] && d.global[1];
    ok = ok && pk.head_n4 == N4 && pk.head_n3 == N3 && pk.head_nt == NT && pk.head_n0 == N0 && pk.embed_tail_r == TAIL_R;
    ok = ok && pk.attn_bits.at("L00.k") == 5 && pk.attn_bits.at("L01.v") == 5 && pk.cb_vocab.size() == 65536 * 4;
    const auto inv = pk.vec<uint32_t>("head.inv_perm", VU);
    const auto row = pk.vec<uint32_t>("embed.row_of_tok", VU);
    for (int t = 0; t < VU; t++) ok = ok && inv[t] == (uint32_t)(VU - 1 - t) && row[t] == (uint32_t)(t / 4);
    if (!ok) { printf("FAIL valid file read back wrong\n"); fails++; }
  }

  // targeted malformations: each must be refused
  struct Case {
    const char* what;
    std::function<void(Model&)> edit;                      // header model edits
    std::function<void(const std::string&)> poke = nullptr;  // byte edits after the header is written
    uint64_t hdr_len = kHdrCap;
  };
  auto cfgset = [](const char* k, const char* v) { return [=](Model& m) { m.cfg[k] = v; }; };
  auto ent = [](const char* n, std::function<void(Ent&)> f) { return [=](Model& m) { f(*m.find(n)); }; };
  auto u32 = [](const char* tensor, size_t index, uint32_t v) {
    return [=](const std::string& p) { pwrite_at(p, M0.find(tensor)->off + 4 * index, &v, 4); };
  };
  auto u8 = [](const char* tensor, size_t index, uint8_t v) {
    return [=](const std::string& p) { pwrite_at(p, M0.find(tensor)->off + index, &v, 1); };
  };
  auto none = [](Model&) {};
  const uint64_t fend = file_end(M0);
  std::vector<Case> cases = {
      // prefix and header
      {"bad magic", none, [](const std::string& p) { pwrite_at(p, 0, "FV51MAC2", 8); }},
      {"header length past the end", none, nullptr, fend},
      {"header length 2^64 - 1 (16 + length wraps)", none, nullptr, ~0ull},
      {"header length 2^64 - 8", none, nullptr, ~0ull - 7},
      {"header length 0", none, nullptr, 0},
      {"header cut inside the JSON", none, nullptr, 100},
      {"header not JSON", none, [](const std::string& p) { pwrite_at(p, 16, "{config", 7); }},
      {"header invalid UTF-8", none, [](const std::string& p) { const uint8_t c[2] = {0xC0, 0xAF}; pwrite_at(p, 16 + 12, c, 2); }},
      {"header a JSON array", none, [](const std::string& p) { const std::string t = "[1]"; std::string sp(kHdrCap, ' '); memcpy(&sp[0], t.data(), 3); pwrite_at(p, 16, sp.data(), sp.size()); }},
      {"header nesting 300 deep", [](Model& m) { m.extra = ", \"x\": " + std::string(300, '[') + std::string(300, ']'); }},
      {"no config (key renamed)", none, [](const std::string& p) { pwrite_at(p, 16, "{\"cfgxxx\"", 9); }},
      // config
      {"hidden_size 4096", cfgset("hidden_size", "4096")},
      {"hidden_size 2304.5", cfgset("hidden_size", "2304.5")},
      {"hidden_size \"2304\"", cfgset("hidden_size", "\"2304\"")},
      {"hidden_size 1e300", cfgset("hidden_size", "1e300")},
      {"intermediate_size 9216", cfgset("intermediate_size", "9216")},
      {"num_attention_heads 32", cfgset("num_attention_heads", "32")},
      {"head_dim 64", cfgset("head_dim", "64")},
      {"num_key_value_heads 4", cfgset("num_key_value_heads", "4")},
      {"d_rel 32", cfgset("d_rel", "32")},
      {"sconv_kernel_size 8", cfgset("sconv_kernel_size", "8")},
      {"num_hidden_layers 0", cfgset("num_hidden_layers", "0")},
      {"num_hidden_layers 1000000", cfgset("num_hidden_layers", "1000000")},
      {"num_hidden_layers 3 (router_bias short, layer 2 missing)", cfgset("num_hidden_layers", "3")},
      {"n_routed_experts 0", cfgset("n_routed_experts", "0")},
      {"n_routed_experts 100000", cfgset("n_routed_experts", "100000")},
      {"n_routed_experts 3 (router_bias and meta short)", cfgset("n_routed_experts", "3")},
      {"num_experts_per_tok 3 > experts", cfgset("num_experts_per_tok", "3")},
      {"vocab_size < unpadded", cfgset("vocab_size", "64")},
      {"unpadded_vocab_size 2^31 - 1", cfgset("unpadded_vocab_size", "2147483647")},
      {"unpadded_vocab_size 160 (tiers sum to 128)", [](Model& m) { m.cfg["unpadded_vocab_size"] = "160"; m.cfg["vocab_size"] = "160"; }},
      {"rel_extent 9 (proj too short)", cfgset("rel_extent", "9")},
      {"rel_extent -1", cfgset("rel_extent", "-1")},
      {"block 0", cfgset("n_layers_per_attn_res_block", "0")},
      {"loop core_end 5 > layers", [](Model& m) { m.loop = R"({"core_start": 1, "core_end": 5})"; }},
      {"loop core_start 2 > core_end 1", [](Model& m) { m.loop = R"({"core_start": 2, "core_end": 1})"; }},
      {"loop num_passes 0", [](Model& m) { m.loop = R"({"core_start": 1, "core_end": 2, "num_passes": 0})"; }},
      {"loop gate_rank 8 (gates too short)", [](Model& m) { m.loop = R"({"core_start": 1, "core_end": 2, "gate_rank": 8})"; }},
      {"loop_config not an object", [](Model& m) { m.loop = "[1, 2]"; }},
      {"local_layer_ids [2]", [](Model& m) { m.local_ids = "[2]"; }},
      {"local_layer_ids [-1]", [](Model& m) { m.local_ids = "[-1]"; }},
      {"local_layer_ids [4294967296]", [](Model& m) { m.local_ids = "[4294967296]"; }},
      {"local_layer_ids [0.5]", [](Model& m) { m.local_ids = "[0.5]"; }},
      {"local_layer_ids a number", [](Model& m) { m.local_ids = "0"; }},
      {"layer 1 local (its local tensors missing)", [](Model& m) { m.local_ids = "[0, 1]"; }},
      // table
      {"entries not an array", [](Model& m) { m.ents.clear(); m.extra = ", \"entries\": 5"; }},
      {"entries missing", [](Model& m) { m.ents.clear(); }},
      {"offset past the end", ent("head.Q", [=](Ent& e) { e.off = fend + 64; })},
      {"offset + nbytes past the end", ent("head.Q", [=](Ent& e) { e.off = fend - 8; })},
      {"nbytes 2^64 - 1", ent("head.Q", [](Ent& e) { e.raw_nb = "18446744073709551615"; })},
      {"nbytes 2^64 (overflows u64)", ent("head.Q", [](Ent& e) { e.raw_nb = "18446744073709551616"; })},
      {"offset 2^63 - 1", ent("head.Q", [](Ent& e) { e.raw_off = "9223372036854775807"; })},
      {"offset negative", ent("head.Q", [](Ent& e) { e.raw_off = "-64"; })},
      {"offset fractional", ent("head.Q", [](Ent& e) { e.raw_off = "65600.5"; })},
      {"offset a string", ent("head.Q", [](Ent& e) { e.raw_off = "\"65600\""; })},
      {"offset inside the header", ent("head.Q", [](Ent& e) { e.off = 16; })},
      {"nbytes missing", ent("head.Q", [](Ent& e) { e.raw_nb = "null"; })},
      {"shape with a negative dim", ent("head.Q", [](Ent& e) { e.shape = {-1}; })},
      {"shape with 9 dims", ent("head.Q", [](Ent& e) { e.shape = {1, 1, 1, 1, 1, 1, 1, 1, 1}; })},
      {"name empty", ent("head.Q", [](Ent& e) { e.name = ""; })},
      {"duplicate entry", [](Model& m) { m.ents.push_back(*m.find("head.Q")); }},
      {"missing tensor head.sg", ent("head.sg", [](Ent& e) { e.name = "head.sgX"; })},
      {"missing tensor L01.moe.dn_al", ent("L01.moe.dn_al", [](Ent& e) { e.name = "L01.moe.dn_alX"; })},
      {"missing gate tensor", ent("side.layers.1.v_message_gate.forget_gate_proj.weight", [](Ent& e) { e.name += "X"; })},
      {"eora_A without eora_B", ent("L01.attn.o.eora_B", [](Ent& e) { e.name += "X"; })},
      // sizes: one byte short of what is read
      {"vocab_lut_i8 short", ent("vocab_lut_i8", [](Ent& e) { e.nb--; })},
      {"exp_cb128k short", ent("exp_cb128k", [](Ent& e) { e.nb--; })},
      {"router_bias short", ent("router_bias", [](Ent& e) { e.nb--; })},
      {"head.t0_w short", ent("head.t0_w", [](Ent& e) { e.nb--; })},
      {"head.t1_pay short", ent("head.t1_pay", [](Ent& e) { e.nb--; })},
      {"head.t2_sc short", ent("head.t2_sc", [](Ent& e) { e.nb--; })},
      {"head.t3_pay short", ent("head.t3_pay", [](Ent& e) { e.nb--; })},
      {"head.inv_perm short", ent("head.inv_perm", [](Ent& e) { e.nb--; })},
      {"embed.row_of_tok short", ent("embed.row_of_tok", [](Ent& e) { e.nb--; })},
      {"embed.sg short", ent("embed.sg", [](Ent& e) { e.nb--; })},
      {"embed.q3_q short (row 31 cut)", ent("embed.q3_q", [](Ent& e) { e.nb--; })},
      {"embed.tail_al short (row 31 cut)", ent("embed.tail_al", [](Ent& e) { e.nb--; })},
      {"message_input.query short", ent("side.message_input.query", [](Ent& e) { e.nb--; })},
      {"global attention_input.query 1 x D", ent("side.layers.1.attention_input.query", [](Ent& e) { e.nb = D * 4; })},
      {"L00.attn.q.pay short", ent("L00.attn.q.pay", [](Ent& e) { e.nb--; })},
      {"L00.attn.k.pay 4-bit size for 5 bits", ent("L00.attn.k.pay", [](Ent& e) { e.nb = (size_t)KVC * D / 2; })},
      {"L01.attn.v.sc short", ent("L01.attn.v.sc", [](Ent& e) { e.nb--; })},
      {"L01.attn.o.eora_A short", ent("L01.attn.o.eora_A", [](Ent& e) { e.nb--; })},
      {"L01.sg.o_in short", ent("L01.sg.o_in", [](Ent& e) { e.nb--; })},
      {"sink_proj short", ent("side.layers.0.self_attn.sink_proj.weight", [](Ent& e) { e.nb--; })},
      {"norm short", ent("side.norm.weight", [](Ent& e) { e.nb--; })},
      {"relative proj short", ent("side.layers.0.self_attn.relative_position_bias.proj", [](Ent& e) { e.nb--; })},
      {"relative proj f16 (read as f32)", ent("side.layers.0.self_attn.relative_position_bias.proj", [](Ent& e) { e.nb /= 2; e.dtype = "<f2"; })},
      {"static_weight short", ent("side.layers.1.self_attn.v_proj.sconv.static_weight", [](Ent& e) { e.nb--; })},
      {"weight_proj 33 rows", ent("side.layers.1.self_attn.k_proj.sconv.weight_proj.weight", [](Ent& e) { e.shape = {33, D}; })},
      {"weight_proj 0 rows", ent("side.layers.1.self_attn.k_proj.sconv.weight_proj.weight", [](Ent& e) { e.shape = {0, D}; })},
      {"weight_proj no shape", ent("side.layers.1.self_attn.k_proj.sconv.weight_proj.weight", [](Ent& e) { e.shape.clear(); })},
      {"mlp.gate.weight short", ent("side.layers.1.mlp.gate.weight", [](Ent& e) { e.nb--; })},
      {"moe.meta short", ent("L00.moe.meta", [](Ent& e) { e.nb--; })},
      {"moe.gu_al short", ent("L01.moe.gu_al", [](Ent& e) { e.nb--; })},
      {"moe.gu_pay short (last expert cut)", ent("L00.moe.gu_pay", [](Ent& e) { e.nb--; })},
      {"moe.dn_pay short", ent("L01.moe.dn_pay", [](Ent& e) { e.nb--; })},
      {"gate down_proj short", ent("side.layers.1.q_message_gate.down_proj.weight", [](Ent& e) { e.nb--; })},
      // header metadata
      {"attn_bits 6", [](Model& m) { m.attn_bits = R"({"L00.k": 6})"; }},
      {"attn_bits 5 on a 4-bit tensor", [](Model& m) { m.attn_bits = R"({"L00.k": 5, "L00.v": 5, "L01.v": 5})"; }},
      {"attn_bits a string", [](Model& m) { m.attn_bits = R"({"L00.k": "5"})"; }},
      {"attn_bits an array", [](Model& m) { m.attn_bits = "[5]"; }},
      {"head_meta missing", [](Model& m) { m.head_meta.clear(); }},
      {"head_meta n4 missing", [](Model& m) { m.head_meta = R"({"n3": 32, "nt": 32, "n0": 64})"; }},
      {"head tiers sum 160", [](Model& m) { m.head_meta = R"({"n4": 32, "n3": 32, "nt": 32, "n0": 64})"; }},
      {"head n4 not a multiple of 32", [](Model& m) { m.head_meta = R"({"n4": 31, "n3": 32, "nt": 32, "n0": 33})"; }},
      {"head n0 negative", [](Model& m) { m.head_meta = R"({"n4": 64, "n3": 32, "nt": 64, "n0": -32})"; }},
      {"head n4 2^31 - 32", [](Model& m) { m.head_meta = R"({"n4": 2147483616, "n3": 0, "nt": 0, "n0": 0})"; }},
      {"tail_r 0", [](Model& m) { m.embed_meta = R"({"tail_r": 0})"; }},
      {"tail_r 3", [](Model& m) { m.embed_meta = R"({"tail_r": 3})"; }},
      {"tail_r 9", [](Model& m) { m.embed_meta = R"({"tail_r": 9})"; }},
      {"tail_r 8 (tail_p too short)", [](Model& m) { m.embed_meta = R"({"tail_r": 8})"; }},
      // table contents
      {"inv_perm value = vocab", none, u32("head.inv_perm", 5, VU)},
      {"inv_perm value 2^32 - 1", none, u32("head.inv_perm", 0, 0xFFFFFFFFu)},
      {"inv_perm duplicate", none, u32("head.inv_perm", 0, VU - 2)},
      {"tier 4", none, u8("embed.tier_of_tok", 7, 4)},
      {"tier 255", none, u8("embed.tier_of_tok", 0, 255)},
      {"row 32 (tables hold 32)", none, u32("embed.row_of_tok", 9, 32)},
      {"row 2^32 - 1", none, u32("embed.row_of_tok", 127, 0xFFFFFFFFu)},
      {"expert gu bits 3", none, u32("L00.moe.meta", 0, 3)},
      {"expert dn bits 9", none, u32("L01.moe.meta", 4 + 1, 9)},
      {"expert gu bits 0", none, u32("L01.moe.meta", 4, 0)},
      {"expert gu offset past its tensor", none, u32("L00.moe.meta", 4 + 2, 0xFFFFFFF0u)},
      {"expert dn offset overlaps the end", none, u32("L01.moe.meta", 4 + 3, (uint32_t)(fv51::Pack::trellis_bytes(D, I, RD) + 64))},
      {"expert gu bits 8 (payload too long)", none, u32("L01.moe.meta", 4, 8)},
  };
  int ci = 0;
  for (auto& c : cases) {
    Model m = M0;
    c.edit(m);
    const std::string p = clone("case" + std::to_string(ci++));
    put_header(p, m, c.hdr_len);
    if (c.poke) c.poke(p);
    if (verbose) fprintf(stderr, "[%s] ", c.what);
    const int r = run_child([&] { exercise(p); });
    if (r != 1) { printf("FAIL targeted '%s': %s\n", c.what, r == 0 ? "accepted" : "crashed"); fails++; }
    else n_ok++;
    unlink(p.c_str());
  }
  printf("targeted: %d of %zu refused\n", n_ok, cases.size());

  // truncation: every byte of the first 64, then 240 evenly spaced cuts; each refused
  {
    std::vector<uint64_t> cuts;
    for (uint64_t n = 0; n < 64; n++) cuts.push_back(n);
    for (int k = 1; k <= 240; k++) cuts.push_back(64 + (fend - 65) * k / 240);
    int bad = 0;
    for (uint64_t n : cuts) {
      const std::string p = clone("cut");
      if (truncate(p.c_str(), (off_t)n) != 0) { perror("truncate"); return 2; }
      const int r = run_child([&] { exercise(p); });
      if (r != 1) { printf("FAIL truncate at %llu: %s\n", (unsigned long long)n, r == 0 ? "accepted" : "crashed"); bad++; }
    }
    fails += bad;
    printf("truncate: %zu cuts, %d failures\n", cuts.size(), bad);
  }

  // random: seeded byte mutations (1..8 bytes each) of the prefix and header, or of the index tables; accepted or
  // refused, never a crash
  {
    const size_t hl = 16 + header_text(M0).size();
    uint32_t x = seed * 2654435761u + 1;
    auto rnd = [&] { x ^= x << 13; x ^= x >> 17; x ^= x << 5; return x; };
    int crashes = 0, acc = 0;
    const char* spice = "0123456789-.e\"[]{},: \\";
    const char* table_names[5] = {"embed.tier_of_tok", "embed.row_of_tok", "head.inv_perm", "L00.moe.meta", "L01.moe.meta"};
    for (int k = 0; k < ncases; k++) {
      const std::string p = clone("rnd");
      const int nm = 1 + rnd() % 8;
      const bool tables = k % 2 == 1;  // odd cases: the index tables (tiers, rows, permutation, expert table)
      for (int j = 0; j < nm; j++) {
        uint64_t at;
        if (tables) {
          const Ent& t = *M0.find(table_names[rnd() % 5]);
          at = t.off + rnd() % t.nb;
        } else {
          at = rnd() % hl;
        }
        const uint8_t v = (rnd() & 1) ? (uint8_t)rnd() : (uint8_t)spice[rnd() % 22];
        pwrite_at(p, at, &v, 1);
      }
      const int r = run_child([&] { exercise(p); });
      if (r < 0) { printf("FAIL random case %d (seed %u): crashed\n", k, seed); crashes++; }
      if (r == 0) acc++;
    }
    fails += crashes;
    printf("random: %d cases, %d accepted, %d refused, %d crashes\n", ncases, acc, ncases - acc - crashes, crashes);
  }

  for (const char* n : {"cut", "rnd"}) unlink((tmpdir + "/" + n + ".weights").c_str());  // the loops' last copies, 68 MB a run
  unlink(base_path.c_str());
  rmdir(tmpdir.c_str());
  if (fails) { printf("fv51_test: %d FAILED\n", fails); return 1; }
  printf("fv51_test: ok\n");
  return 0;
}
