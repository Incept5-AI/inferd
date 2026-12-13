// LOOP (models/qwen4/loop.h): the encode side, Qwen35 member definitions. Included by qwen35.h after the struct.
#pragma once

// A LoRA site's delta into y (rows [row0, row0 + n) of each segment, row stride ys). x: the site's input, row stride K.
inline void Qwen35::loop_lora(Enc& e, const LoopLora& s, const BufRef& xin, const BufRef& y, int ys, int T, bool f32out) {
  if (!s.R) return;
  lin.flush_split(e);  // y may still have split-K partials pending
  struct { int T, K, R, xs; } aa{T, s.K, s.R, s.K};
  e.k("loop_lora_a").buf(0, xin).buf(1, s.A).buf(2, loop_h).args(3, aa);
  e.groups(S3((s.R + 7) / 8, (T + 7) / 8), S3(256));
  struct { int T, R, ys, nseg, f32out; int row0[4], n[4], h0[4], b0[4]; } ba{};
  ba.T = T, ba.R = s.R, ba.ys = ys, ba.nseg = s.nseg, ba.f32out = f32out;
  for (int i = 0; i < 4; i++) ba.row0[i] = s.row0[i], ba.n[i] = s.n[i], ba.h0[i] = s.h0[i], ba.b0[i] = s.b0[i];
  e.k("loop_lora_b").buf(0, loop_h).buf(1, s.B).buf(2, y).args(3, ba);
  e.threads(S3(s.rows, (T + 7) / 8), S3(64));
}

// The streams as they stand (any deferred MoE injection completed) copied into dst [T, hc * H].
inline void Qwen35::loop_mark(Enc& e, int T, const BufRef& dst) {
  lin.flush_split(e);
  flush_inject(e);
  const uint32_t nv = (uint32_t)((size_t)T * cfg.hc * cfg.hidden * 2 / 16);
  e.k("copy_u4").buf(0, hx).buf(1, dst).args(2, nv);
  e.threads(S3(nv), S3(256));
}

// Extra pass p's input into hx: the workspace entry over (anchor, s_prev).
inline void Qwen35::loop_entry(Enc& e, int T, int p) {
  const LoopAdapter& a = *loop;
  struct { int H, hc, mode; float eps; } na{cfg.hidden, cfg.hc, 0, 1e-6f};
  e.k("loop_norm").buf(0, loop_sprev).buf(1, loop_anchor).buf(2, a.norm_s).buf(3, a.norm_a).buf(4, loop_cat)
      .buf(5, loop_stats).args(6, na);
  e.groups(S3(cfg.hc, T), S3(256));
  struct { int T, K, R, xs; } aa{T, 2 * a.HH, a.entry_r, 2 * a.HH};
  e.k("loop_lora_a").buf(0, loop_cat).buf(1, a.entry_a).buf(2, loop_h).args(3, aa);
  e.groups(S3((a.entry_r + 7) / 8, (T + 7) / 8), S3(256));
  struct { int T, H, hc, R, mode; } oa{T, cfg.hidden, cfg.hc, a.entry_r, 0};
  e.k("loop_out").buf(0, loop_h).buf(1, a.entry_b).buf(2, hx).buf(3, loop_anchor).buf(4, loop_sprev).buf(5, a.norm_s)
      .buf(6, loop_stats).buf(7, a.gs[p - 1]).buf(8, a.gm[p - 1]).args(9, oa);
  e.threads(S3(a.HH, (T + 7) / 8), S3(256));
}

// Core layer j's cross-pass mixer on pass p: hx = (1 + d_kappa) hx + gamma * mix_b(mix_a(norm_j(s_prev))).
inline void Qwen35::loop_mixer(Enc& e, int T, int p, int j) {
  const LoopAdapter& a = *loop;
  lin.flush_split(e);
  flush_inject(e);
  if (a.mb[j].buf == nil) return;
  struct { int H, hc, mode; float eps; } na{cfg.hidden, cfg.hc, 1, 1e-6f};
  e.k("loop_norm").buf(0, loop_sprev).buf(1, loop_sprev).buf(2, a.mnorm[j]).buf(3, a.mnorm[j]).buf(4, loop_cat)
      .buf(5, loop_stats).args(6, na);
  e.groups(S3(cfg.hc, T), S3(256));
  struct { int T, K, R, xs; } aa{T, a.HH, a.mix_r, a.HH};
  e.k("loop_lora_a").buf(0, loop_cat).buf(1, a.ma[j]).buf(2, loop_h).args(3, aa);
  e.groups(S3((a.mix_r + 7) / 8, (T + 7) / 8), S3(256));
  struct { int T, H, hc, R, mode; } oa{T, cfg.hidden, cfg.hc, a.mix_r, 1};
  e.k("loop_out").buf(0, loop_h).buf(1, a.mb[j]).buf(2, hx).buf(3, hx).buf(4, loop_sprev).buf(5, a.mnorm[j])
      .buf(6, loop_stats).buf(7, a.opdk[p - 1][j]).buf(8, a.gam[p - 1][j]).args(9, oa);
  e.threads(S3(a.HH, (T + 7) / 8), S3(256));
}

// The layers of one step with LOOP on: prelude, core pass 0, the extra passes on their virtual layers, the coda.
// run(ly, li) encodes one layer (encode_step's loop body: the command-buffer split and encode_layer).
template <class Run>
inline void Qwen35::loop_layers(Enc& e, int T, Run&& run) {
  const LoopAdapter& a = *loop;
  const int nc = a.c1 - a.c0;
  for (int l = 0; l < a.c0; l++) run(L[l], l);
  loop_mark(e, T, loop_anchor);
  for (int l = a.c0; l < a.c1; l++) run(L[l], l);
  for (int p = 1; p < a.T; p++) {
    loop_mark(e, T, loop_sprev);
    loop_entry(e, T, p);
    for (int j = 0; j < nc; j++) {
      Layer& v = LV[(size_t)(p - 1) * nc + j];
      const int idx = v.idx;
      v = L[a.c0 + j];  // the real layer's weights as they are now (flips, tiles and scale copies included)
      v.idx = idx;      // its own KV pool / GDN state
      loop_mixer(e, T, p, j);
      lora_cur = &a.core[p - 1][j];
      run(v, -1);  // -1: no capture, no ANE split, the MoE injection not deferred (the next mixer reads the streams)
      lora_cur = nullptr;
    }
    if (loop_dstat.buf) {  // LOOP_STATS: ||s_p - s_{p-1}|| and ||s_{p-1}|| per row
      lin.flush_split(e);
      flush_inject(e);
      struct { int HH; } da{a.HH};
      e.k("loop_diff").buf(0, hx).buf(1, loop_sprev).buf(2, loop_dstat.at((size_t)(p - 1) * max_tokens * 8)).args(3, da);
      e.groups(S3(T), S3(256));
    }
  }
  for (int l = a.c1; l < (int)L.size(); l++) {
    lora_cur = l - a.c1 < a.ncoda ? &a.coda[l - a.c1] : nullptr;
    run(L[l], l);
    lora_cur = nullptr;
  }
}

// Construction: reserve the virtual layers' cache indices (called after the real layers are loaded, before the MTP
// head takes the next attention pool) and load the sidecar.
inline void Qwen35::loop_init(int& ng, int& na) {
  if (cfg.loop_T <= 1) return;
  for (int v = cfg.layers; v < cfg.nl(); v++) {
    Layer ly = L[cfg.loop_src(v)];
    ly.idx = ly.linear ? ng++ : na++;
    LV.push_back(ly);
  }
  LoopGeom geo;
  geo.H = cfg.hidden, geo.hc = cfg.hc, geo.layers = cfg.layers;
  geo.conv_dim = cfg.conv_dim(), geo.z_rows = cfg.lhv * cfg.ldv, geo.ab_rows = cfg.lhv;
  geo.q_rows = cfg.hq * cfg.dh * 2, geo.kv_rows = cfg.hkv * cfg.dh, geo.attn_out_k = cfg.hq * cfg.dh;
  geo.gdn_out_k = cfg.lhv * cfg.ldv, geo.experts = cfg.experts, geo.inter = cfg.inter;
  for (auto& ly : L) geo.linear.push_back(ly.linear);
  for (int l = 0; l < cfg.layers; l++) {  // what the LoRA sites add into: these projections, unfused, in this order
    const Layer& ly = L[l];
    if (!ly.linear && !ly.gated) { fprintf(stderr, "LOOP: ungated attention\n"); exit(1); }
    if (ly.linear && ly.in_proj.N != cfg.gdn_proj()) { fprintf(stderr, "LOOP: GDN in_proj rows %d\n", ly.in_proj.N); exit(1); }
    if (ly.router.N != cfg.experts + 1 || ly.gate_up.N != 2 * cfg.inter) { fprintf(stderr, "LOOP: MoE shapes\n"); exit(1); }
  }
  loop = load_loop(g, cfg.loop_dir, cfg.loop_T, cfg.loop_c0, cfg.loop_c1, geo);
  fprintf(stderr, "LOOP: %s: T = %d, core [%d, %d) + %d coda LoRA layers, %d virtual layers, %.1f MiB (%s)\n",
          cfg.loop_dir.c_str(), loop->T, loop->c0, loop->c1, loop->ncoda, (int)LV.size(), loop->bytes / 1048576.0,
          loop->id.c_str());
}

inline void Qwen35::loop_alloc(int B) {
  if (!loop) return;
  const size_t HH = (size_t)cfg.hc * cfg.hidden;
  loop_anchor = g.alloc((size_t)B * HH * 2);
  loop_sprev = g.alloc((size_t)B * HH * 2);
  loop_cat = g.alloc((size_t)B * 2 * HH * 2);
  loop_h = g.alloc((size_t)B * 128 * 4);
  loop_stats = g.alloc((size_t)B * 8 * 4);
  if (knob::on(KN::LOOP_STATS)) loop_dstat = g.alloc((size_t)(loop->T - 1) * B * 8 * 4);
}
