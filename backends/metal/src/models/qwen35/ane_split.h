// The Neural Engine FFN split during prefill (ANE_UNITS; src/ane.h).
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline int Qwen35::ane_units_default() const {
  const int r = ane_units_rule();
  knob::note(KN::ANE_UNITS, r, !knob::set(KN::ANE_UNITS));
  return r;
}

inline int Qwen35::ane_units_rule() const {
  // An opt-in since 21 Nov: unset or 0 = off, N = N units, -1 = the machine rule below (the old default).
  const char* v = knob::raw(KN::ANE_UNITS);
  if (!v || atoi(v) >= 0) return v ? atoi(v) : 0;
  if (atoi(v) == -2) {
    // -2 = the `ane` preset's rule (session 6), measured on the 27B only (inter = 34 x 512): M6-class NAX GPUs
    // (<= 12 cores, an ANE ~2x the M5 Pro's) take 32 units (D10 pass; served 16k prefill +25%). Elsewhere off: on the
    // M5 Pro 32 units lose 28% served, and the counts that gain there (12, 16) fail D10 (12: mean D UB +0.0091 >
    // KL(R1); 16: median-ratio UB 1.41 > 1.25).
    const int u = g.nax && cfg.inter == 34 * 512 && g.cores <= 12 ? 32 : 0;
    fprintf(stderr, "inferd: ane preset: %d Neural Engine units on this %d-core GPU%s\n", u, g.cores,
            u ? "" : " (off: the split passes D10 and gains only on the 27B on M6-class GPUs)");
    return u;
  }
  const std::string name = g.dev.name.UTF8String;
  const bool m3max30 = name.find("Apple M3 Max") != std::string::npos && g.cores == 30;
  const bool roomy = g.dev.recommendedMaxWorkingSetSize > (64ull << 30);
  // M4 / M4 Pro (<= 20 GPU cores): 26 units, as in 0.4.0-0.4.1; off in 0.4.2-0.4.3 until the split-step tree fix (0.4.3)
  const bool m4 = name.find("Apple M4") != std::string::npos && name.find("Max") == std::string::npos && g.cores <= 20;
  if (!g.nax && m4) return 26;
  return !g.nax && m3max30 && roomy && cfg.inter == 34 * 512 ? 20 : 0;
}

inline void Qwen35::commit_early(id<MTLCommandBuffer> __strong& cb) {
  [cb commit];
  g.early.push_back(cb);
  cb = [g.queue commandBuffer];
}

inline void Qwen35::ane_requant(Enc& e, Layer& ly, int set) {
  const int H = cfg.hidden, I = cfg.inter, Cg = ane->Cg, C = ane->C, seg = AneFfn::SEG;
  AneFfn::WSet& w = ane->ws[set];
  struct AW { int K, n0, c0, cn, flip, scst, ost, q0, qn, tl, st; };
  const int fl = ly.gate_up.flipped ? 8 : 0;
  for (int up = 0; up < 2; up++) {
    AneSurf& sc = up ? w.su : w.sg;
    auto& o = up ? w.wu : w.wg;
    if (ane->a8) {
      AW a{H, up * I + Cg, 0, H, fl, sc.stride / 2, o[0].stride, 0, 0, ly.gate_up.tiled, ly.gate_up.stile};
      e.k("ane_req_rot").buf(0, ly.gate_up.wq).buf(1, ly.gate_up.s).buf(2, ly.gate_up.b).buf(3, sc.buf).args(4, a)
          .buf(5, o[0].buf).buf(6, o[1].buf);
      e.groups(S3(C), S3(256));
      continue;
    }
    AW a{H, up * I + Cg, 0, H, fl, sc.stride / 2, 0, 0, 0, ly.gate_up.tiled, ly.gate_up.stile};
    e.k("ane_rowscale").buf(0, ly.gate_up.wq).buf(1, ly.gate_up.s).buf(2, ly.gate_up.b).buf(3, sc.buf).args(4, a);
    e.groups(S3(C), S3(256));
    for (size_t k = 0; k < o.size(); k++) {
      AW q{H, up * I + Cg, 0, H, fl, sc.stride / 2, o[k].stride, (int)k * seg, seg, ly.gate_up.tiled, ly.gate_up.stile};
      e.k("ane_quant").buf(0, ly.gate_up.wq).buf(1, ly.gate_up.s).buf(2, ly.gate_up.b).buf(3, sc.buf).buf(5, o[k].buf).args(4, q);
      e.threads(S3(seg / 8, C), S3(256));
    }
  }
  const int fd = ly.down.flipped ? 8 : 0;
  if (ane->a8d) {  // rotated per 512-block like the program's intermediate
    AW a{I, 0, Cg, C, fd, w.sd.stride / 2, w.wd[0].stride, 0, 0, ly.down.tiled, ly.down.stile};
    e.k("ane_req_rot_cols").buf(0, ly.down.wq).buf(1, ly.down.s).buf(2, ly.down.b).buf(3, w.sd.buf).args(4, a);
    for (int i = 0; i < 7; i++) e.buf(5 + i, w.wd[std::min<size_t>(i, w.wd.size() - 1)].buf);
    e.groups(S3(H), S3(256));
    return;
  }
  AW a{I, 0, Cg, C, fd, w.sd.stride / 2, 0, 0, 0, ly.down.tiled, ly.down.stile};
  e.k("ane_rowscale").buf(0, ly.down.wq).buf(1, ly.down.s).buf(2, ly.down.b).buf(3, w.sd.buf).args(4, a);
  e.groups(S3(H), S3(256));
  for (size_t i = 0, q0 = 0; i < w.wd.size(); q0 += ane->dw[i], i++) {
    AW q{I, 0, Cg, C, fd, w.sd.stride / 2, w.wd[i].stride, (int)q0, ane->dw[i], ly.down.tiled, ly.down.stile};
    e.k("ane_quant").buf(0, ly.down.wq).buf(1, ly.down.s).buf(2, ly.down.b).buf(3, w.sd.buf).buf(5, w.wd[i].buf).args(4, q);
    e.threads(S3(ane->dw[i] / 8, H), S3(256));
  }
}

inline void Qwen35::ffn_split(Enc& e, id<MTLCommandBuffer> __strong& cb, int li, int T, int R) {
  Layer& ly = L[li];
  const int H = cfg.hidden, I = cfg.inter, Cg = ane->Cg, seg = AneFfn::SEG, set = li & 1;
  lin.flush_split(e);
  rmsnorm(e, x, ly.post_norm, xn, T, H, H, H);
  for (size_t k = 0; k < ane->xs.size(); k++) {
    struct { int T, H, k0, st; } pa{T, H, (int)k * seg, ane->xs[k].stride / (ane->a8 ? 1 : 2)};
    if (ane->a8) {
      e.k("ane_pack_x8").buf(0, xn).buf(1, ane->xs[k].buf).buf(2, ane->tx[k].buf).args(3, pa);
      e.groups(S3(R), S3(256));
    } else {
      e.k("ane_pack_x").buf(0, xn).buf(1, ane->xs[k].buf).args(2, pa);
      e.threads(S3(R, seg), S3(256));
    }
  }
  if (ane_ready != li) ane_requant(e, ly, set);
  using clk = std::chrono::steady_clock;
  const auto t0 = clk::now();
  e.end();
  [cb commit];
  [cb waitUntilCompleted];
  const auto t1 = clk::now();
  std::thread th([this, R, set] { ane->eval(R, set); });
  cb = [g.queue commandBuffer];
  e.restart(cb);
  const BufRef gb = proj, ub = proj.at((size_t)T * Cg * 2);
  gemm(e, xn, rows_of(ly.gate_up, 0, Cg), gb, T, 0);
  gemm(e, xn, rows_of(ly.gate_up, I, Cg), ub, T, 0);
  struct { int C; } sa{Cg};
  e.k("silu_mul2").buf(0, gb).buf(1, ub).buf(2, act).args(3, sa);
  e.threads(S3(Cg, T), S3(256));
  gemm(e, act, kslice_of(ly.down, 0, Cg), x, T, 1);
  if (li + 1 < (int)L.size()) { ane_requant(e, L[li + 1], set ^ 1); ane_ready = li + 1; }
  e.end();
  [cb commit];
  [cb waitUntilCompleted];
  const auto t2 = clk::now();
  th.join();
  const auto t3 = clk::now();
  if (knob::raw(KN::ANE_DEBUG) && li < 3) {  // the ANE's output: NaNs, magnitude, the per-token scale row
    const _Float16* yp = ane->y.buf.ptr<_Float16>();
    const int st = ane->y.stride / 2, rows = H + (ane->a8d ? 1 : 0);
    int nan = 0; float mx = 0;
    for (int h = 0; h < H; h++) for (int t = 0; t < T; t++) { float v = yp[(size_t)h * st + t]; if (v != v) nan++; else mx = std::max(mx, fabsf(v)); }
    fprintf(stderr, "ane debug layer %d: %d NaN of %d, max |y| %.4g", li, nan, H * T, mx);
    if (rows > H) fprintf(stderr, ", scale row t0..2: %.4g %.4g %.4g", (float)yp[(size_t)H * st], (float)yp[(size_t)H * st + 1], (float)yp[(size_t)H * st + 2]);
    const _Float16* sd = ane->ws[set].sd.buf.ptr<_Float16>();
    fprintf(stderr, ", sd0 %.4g, wd0[0..3] %d %d %d\n", (float)sd[0], ane->ws[set].wd[0].buf.ptr<int8_t>()[0],
            ane->ws[set].wd[0].buf.ptr<int8_t>()[1], ane->ws[set].wd[0].buf.ptr<int8_t>()[2]);
  }
  if (ane_prof) {  // per layer: GPU up to the hand-off (mixer, norm, pack), GPU share, wait for the ANE after it
    auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
    prof_pre += ms(t0, t1); prof_gpu += ms(t1, t2); prof_wait += ms(t2, t3); prof_layers++;
    if (li + 1 == (int)L.size()) {
      fprintf(stderr, "ane: T=%d R=%d per layer: before %.2f ms, GPU share %.2f, then ANE wait %.2f; ANE eval %.2f ms\n", T, R,
              prof_pre / prof_layers, prof_gpu / prof_layers, prof_wait / prof_layers, ane->ms_total / std::max(1L, ane->evals));
      prof_pre = prof_gpu = prof_wait = 0; prof_layers = 0; ane->ms_total = 0; ane->evals = 0;
    }
  }
  cb = [g.queue commandBuffer];
  e.restart(cb);
  struct { int H, st; } ja{H, ane->y.stride / 2};
  e.k(ane->a8d ? "ane_join_s" : "ane_join").buf(0, x).buf(1, ane->y.buf).args(2, ja);
  e.threads(S3(H, T), S3(256));
  for (size_t c = 0; c < cap_layers.size(); c++)
    if (cap_layers[c] == li) {
      CapArgs ca{H, (int)cap_layers.size() * H, (int)c * H};
      e.k("capture_cols").buf(0, x).buf(1, hcap).args(2, ca);
      e.threads(S3(H, T), S3(256));
    }
}
