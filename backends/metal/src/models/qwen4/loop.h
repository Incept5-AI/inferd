// LOOP: a recurrent-depth (looped) adapter for Qwen3.8-Flash-Next, read from its MLX sidecar
// (format mlx_serve_looped_qwen4_exp_v1: loop_adapter_mlx.safetensors + loop_adapter_mlx.json, pre-folded for one
// number of passes T). Types and the loader; the encode side is in loop_enc.h (Qwen35 members), the kernels in
// kernels/model/loop.metal.
//
// The forward (the adapter's own MLX runtime, mlx_sidecar.py, as its README documents it):
//   anchor = the 4 hyper-connection streams after the prelude [0, c0); pass 0 = the core [c0, c1) as stock -> s_0.
//   pass p = 1 .. T-1, on its own caches (virtual layers, Qwen35Config::nl()):
//     h = anchor + tanh(g_state) * (s_hat - anchor) + g_mix * entry_b(entry_a([norm_s(s_prev) | norm_a(anchor)]))
//         (per-stream norms with (1 + w), s_hat = norm_s(s_prev) * rms(anchor stream); gates folded for (p, T))
//     before each core layer l: h = (1 + d_kappa) * h + gamma * mix_b(mix_a(norm_l(s_prev)))  (mixer_source core_exit)
//     the frozen layer with rank-16 LoRAs on its projections (GDN qkv / z / b / a / out, attention q / k / v / o, the
//     MoE router, the shared expert's gate / up / down), B folded for (p, T)
//     s_prev = h at the pass's end
//   the coda [c1, layers) once, with LoRAs (no pass index) on its first coda_lora_layers layers when T > 1.
// Every tensor in the file must be used (except dflash_bridges.*, which belong to a drafter we do not run): an unknown
// or missing tensor stops the load.
#pragma once
#include <fstream>
#include <memory>
#include <set>
#include <sstream>
#include "../../formats/source.h"

// One LoRA site: the rank-16 LoRAs that share an input, added into one projection's output rows.
struct LoopLora {
  BufRef A;  // bf16 [R][K]: each LoRA's a (transposed from the sidecar's a_t [K, 16]), stacked
  BufRef B;  // bf16 [rows][16]: each LoRA's b_eff (transposed from b_eff_t [16, N]), stacked in output order
  int K = 0, R = 0, nseg = 0, rows = 0;
  int row0[4] = {}, n[4] = {}, h0[4] = {}, b0[4] = {};  // per LoRA: its output rows [row0, row0 + n), h columns, B rows
};
struct LoopLayer { LoopLora in, out, gu, dn, router; };

struct LoopAdapter {
  int T = 1, c0 = 0, c1 = 0, ncoda = 0, HH = 0;
  BufRef norm_s, norm_a;  // f32 [HH]
  BufRef entry_a, entry_b;  // bf16 [128][2 HH], [HH][128]
  int entry_r = 0;
  std::vector<BufRef> gs, gm;  // per extra pass (p - 1): f32 [HH] (tanh(g_state), g_mix)
  std::vector<BufRef> mnorm, ma, mb;  // per core layer j: f32 [HH], bf16 [128][HH], bf16 [HH][128]; buf nil = no mixer
  int mix_r = 0;
  std::vector<std::vector<BufRef>> opdk, gam;  // [p - 1][j]: f32 [HH]
  std::vector<std::vector<LoopLayer>> core;   // [p - 1][j]
  std::vector<LoopLayer> coda;                // [i]: layer c1 + i
  size_t bytes = 0;
  std::string id;  // the sidecar file's name, size and header sha256 (SafetensorsSource::id): the start-up line
};

// Geometry the loader checks the sidecar against (from the loaded model; Qwen35 fills it).
struct LoopGeom {
  int H, hc, layers, conv_dim, z_rows, ab_rows, q_rows, kv_rows, attn_out_k, gdn_out_k, experts, router_n, inter;
  std::vector<bool> linear;  // per real layer
};

inline std::unique_ptr<LoopAdapter> load_loop(Gpu& g, const std::string& dir, int T, int c0, int c1, const LoopGeom& geo) {
  auto bad = [&](const std::string& w) {
    fprintf(stderr, "LOOP: %s/loop_adapter_mlx.safetensors: %s\n", dir.c_str(), w.c_str());
    exit(1);
  };
  formats::SafetensorsSource src(formats::SafetensorsSource::OneFile{}, dir + "/loop_adapter_mlx.safetensors");
  std::ifstream jf(dir + "/loop_adapter_mlx.json");
  std::stringstream js;
  js << jf.rdbuf();
  const json::Value meta = json::parse(js.str());
  auto ad = std::make_unique<LoopAdapter>();
  ad->T = T, ad->c0 = c0, ad->c1 = c1, ad->HH = geo.hc * geo.H;
  ad->ncoda = meta.has("coda_lora_layers") ? meta["coda_lora_layers"].i() : 0;
  if (ad->ncoda < 0 || c1 + ad->ncoda > geo.layers) bad("coda_lora_layers out of range");
  std::set<std::string> used;
  const int HH = ad->HH;
  auto info = [&](const std::string& n, const char* dt, std::vector<int64_t> shape) -> const TensorInfo& {
    auto it = src.t.find(n);
    if (it == src.t.end()) bad("missing tensor " + n);
    if (it->second.dtype != dt) bad(n + " is " + it->second.dtype + ", expected " + dt);
    if (it->second.shape != shape) {
      std::string s;
      for (auto d : it->second.shape) s += std::to_string(d) + " ";
      bad(n + " has shape [ " + s + "]");
    }
    used.insert(n);
    return it->second;
  };
  // f32 [4, H] vector -> buffer
  auto f32v = [&](const std::string& n) {
    const TensorInfo& ti = info(n, "F32", {geo.hc, geo.H});
    BufRef b = g.alloc(ti.nbytes);
    src.read(ti, b.ptr<char>());
    ad->bytes += ti.nbytes;
    return b;
  };
  // bf16 [d0, d1] (a_t [K, R] or b_t [R, N]) -> its transpose [d1][d0] on the host
  auto bf16t_host = [&](const std::string& n, int64_t d0, int64_t d1) {
    const TensorInfo& ti = info(n, "BF16", {d0, d1});
    std::vector<uint16_t> v((size_t)d0 * d1), o((size_t)d0 * d1);
    src.read(ti, v.data());
    for (int64_t i = 0; i < d0; i++)
      for (int64_t j = 0; j < d1; j++) o[(size_t)j * d0 + i] = v[(size_t)i * d1 + j];
    return o;
  };
  auto bf16t = [&](const std::string& n, int64_t d0, int64_t d1) {
    std::vector<uint16_t> o = bf16t_host(n, d0, d1);
    BufRef b = g.alloc(o.size() * 2);
    memcpy(b.ptr<char>(), o.data(), o.size() * 2);
    ad->bytes += o.size() * 2;
    return b;
  };
  const int r16 = 16;
  // A site from LoRAs (sub-key, output rows) in output order, all reading a K-wide input. Missing sub-keys: none
  // present is an empty site; some present is an error (a partial adapter we would silently half-apply).
  auto site = [&](const std::string& pre, const std::vector<std::pair<std::string, int>>& subs, int K) {
    LoopLora s;
    int have = 0, row = 0;
    for (auto& [k, n] : subs) have += src.t.count(pre + k + ".a_t") > 0;
    if (have == 0) return s;
    if (have != (int)subs.size()) bad("a partial LoRA set under " + pre);
    s.K = K, s.R = r16 * (int)subs.size(), s.nseg = (int)subs.size();
    if (s.nseg > 4) bad("more than 4 LoRAs at one site");
    for (auto& [k, n] : subs) s.rows += n;
    s.A = g.alloc((size_t)s.R * K * 2);
    s.B = g.alloc((size_t)s.rows * r16 * 2);
    int bro = 0;
    for (int i = 0; i < s.nseg; i++) {
      const std::string& k = subs[i].first;
      const int n = subs[i].second;
      const std::vector<uint16_t> a = bf16t_host(pre + k + ".a_t", K, r16);      // -> [16][K]
      const std::vector<uint16_t> b = bf16t_host(pre + k + ".b_eff_t", r16, n);  // -> [n][16]
      memcpy(s.A.ptr<char>() + (size_t)i * r16 * K * 2, a.data(), a.size() * 2);
      memcpy(s.B.ptr<char>() + (size_t)bro * r16 * 2, b.data(), b.size() * 2);
      ad->bytes += (a.size() + b.size()) * 2;
      s.row0[i] = row, s.n[i] = n, s.h0[i] = i * r16, s.b0[i] = bro;
      row += n, bro += n;
    }
    return s;
  };
  auto layer_sites = [&](const std::string& pre, int l) {
    LoopLayer y;
    if (geo.linear[l]) {
      y.in = site(pre + "linear_attn.", {{"in_proj_qkv", geo.conv_dim}, {"in_proj_z", geo.z_rows}, {"in_proj_b", geo.ab_rows},
                                          {"in_proj_a", geo.ab_rows}}, geo.H);  // inferd's in_proj rows: [qkv | z | b | a]
      y.out = site(pre + "linear_attn.", {{"out_proj", geo.H}}, geo.gdn_out_k);
    } else {
      y.in = site(pre + "self_attn.", {{"q_proj", geo.q_rows}, {"k_proj", geo.kv_rows}, {"v_proj", geo.kv_rows}}, geo.H);
      y.out = site(pre + "self_attn.", {{"o_proj", geo.H}}, geo.attn_out_k);
    }
    y.router = site(pre + "mlp.gate.", {{"lora_proj", geo.experts}}, geo.H);
    y.gu = site(pre + "mlp.shared_expert.", {{"gate_proj", geo.inter}, {"up_proj", geo.inter}}, geo.H);
    y.dn = site(pre + "mlp.shared_expert.", {{"down_proj", geo.H}}, geo.inter);
    return y;
  };
  // workspace entry
  ad->norm_s = f32v("workspace_entry.norm_s.weight");
  ad->norm_a = f32v("workspace_entry.norm_a.weight");
  {
    auto it = src.t.find("workspace_entry.entry_a_t");
    if (it == src.t.end() || it->second.shape.size() != 2) bad("missing workspace_entry.entry_a_t");
    ad->entry_r = (int)it->second.shape[1];
    if (ad->entry_r % 4 || ad->entry_r > 128) bad("entry rank " + std::to_string(ad->entry_r));
    ad->entry_a = bf16t("workspace_entry.entry_a_t", 2 * HH, ad->entry_r);
    ad->entry_b = bf16t("workspace_entry.entry_b_t", ad->entry_r, HH);
  }
  // mixers (shared across passes)
  const int nc = c1 - c0;
  ad->mnorm.resize(nc), ad->ma.resize(nc), ad->mb.resize(nc);
  for (int j = 0; j < nc; j++) {
    const std::string m = "mixer." + std::to_string(c0 + j) + ".";
    if (!src.t.count(m + "mix_a_t")) continue;
    const int r = (int)src.t.at(m + "mix_a_t").shape.at(1);
    if (ad->mix_r && r != ad->mix_r) bad("mixer ranks differ");
    if (r % 4 || r > 128) bad("mixer rank " + std::to_string(r));
    ad->mix_r = r;
    ad->mnorm[j] = f32v(m + "norm.weight");
    ad->ma[j] = bf16t(m + "mix_a_t", HH, r);
    ad->mb[j] = bf16t(m + "mix_b_t", r, HH);
  }
  ad->opdk.resize(T - 1), ad->gam.resize(T - 1), ad->core.resize(T - 1);
  for (int p = 1; p < T; p++) {
    const std::string pp = "pass." + std::to_string(p) + ".";
    ad->gs.push_back(f32v(pp + "workspace_entry.gs_tanh"));
    ad->gm.push_back(f32v(pp + "workspace_entry.gm"));
    ad->opdk[p - 1].resize(nc), ad->gam[p - 1].resize(nc);
    for (int j = 0; j < nc; j++) {
      const std::string m = pp + "mixer." + std::to_string(c0 + j) + ".";
      if (ad->mb[j].buf == nil) {
        if (src.t.count(m + "gamma")) bad(m + "gamma without the mixer's weights");
        continue;
      }
      ad->opdk[p - 1][j] = f32v(m + "one_plus_dkappa");
      ad->gam[p - 1][j] = f32v(m + "gamma");
    }
    for (int j = 0; j < nc; j++) ad->core[p - 1].push_back(layer_sites(pp + "layers." + std::to_string(c0 + j) + ".", c0 + j));
  }
  for (int i = 0; i < ad->ncoda; i++)
    ad->coda.push_back(layer_sites("coda.layers." + std::to_string(c1 + i) + ".", c1 + i));
  for (auto& [n, ti] : src.t)
    if (!used.count(n) && n.rfind("dflash_bridges.", 0) != 0) bad("unused tensor " + n + " (not a layout this loader knows)");
  ad->id = src.id();
  return ad;
}
