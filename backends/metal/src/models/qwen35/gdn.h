// Gated DeltaNet layers: conv, recurrence, verify tapes and output norm.
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline void Qwen35::encode_gdn(Enc& e, Layer& ly, int T, int S, const GdnArgs& ga) {
  // In a verify step each GDN layer keeps its own copies (the tape) so acceptance can replay them.
  // Steps with more rows than the tapes hold use the scratch and copy the verify rows (rows < spec_end) after.
  const bool direct = verify && T <= tape_rows && !(tape_force && tape_xs.buf), tcopy = verify && !direct;
  const BufRef& co = direct ? tape_c[ly.idx] : conv_out;
  const BufRef& gb = direct ? tape_g[ly.idx] : gbuf;
  const BufRef& bb = direct ? tape_b[ly.idx] : betabuf;
  const BufRef& tx = direct ? tape_x[ly.idx] : tcopy ? tape_xs : conv_out;
  // Flash-Next prefill (FN_GDN_PF, rows per step from which; 0 off): the conv one thread per (channel, row) and
  // the recurrence with FN_GDN_R value rows per simdgroup (kernels/model/qwen4.metal; bit-identical outputs).
  // GDN_TREE_NOPF (q27-single 26 Nov): GDN_PF_ALL made a 16-node tree step (T = 16 >= FN_GDN_PF) run the prefill-path
  // chain kernels over its tree rows as well; their outputs were all overwritten by the tree kernels below.
  static const bool tree_nopf = knob::on(KN::GDN_TREE_NOPF);
  const bool fpf = (cfg.qwen4 || gdn_pf_all) && fn_gdn_pf > 0 && T >= fn_gdn_pf && cfg.ldk == 128 && cfg.ldv % (4 * fn_gdn_r) == 0 &&
                   !(tree_nopf && tree_only);
  // Token trees (TREE; never with Flash-Next): tree sequences have their own kernels below, the chain kernels see
  // them as empty (seq_len_g) and are not dispatched at all when every sequence is a tree (an empty dispatch still
  // costs a few us: ~400 of them were 1 ms of a tree cycle).
  const BufRef& sl = n_tree ? io.seq_len_g : io.seq_len;
  // GDN_FUSE2 (fn-decode): one row per sequence, no verify / tree / prefill path: conv + prep and step + out-norm as
  // two launches (gdn_cp1, gdn_so1) instead of four, same math.
  static const bool fuse2 = knob::i(KN::GDN_FUSE2) != 0;
  if (fuse2 && cfg.qwen4 && !verify && !n_tree && !tree_only && !fpf && T == S && cfg.ldk == 128 && cfg.ldv == 128 &&
      cfg.conv_dim() % 128 == 0) {
    e.k("gdn_cp1").buf(0, proj).buf(1, conv_state[ly.idx]).buf(2, ly.conv_w).buf(3, conv_out).buf(4, io.slot).args(5, ga)
        .buf(6, ly.A_log).buf(7, ly.dt_bias).buf(8, gbuf).buf(9, betabuf);
    e.groups(S3(cfg.conv_dim() / 128 + 1, S), S3(128));
    e.k(state_bf16 ? "gdn_so1_s16" : "gdn_so1").buf(0, conv_out).buf(1, gbuf).buf(2, betabuf).buf(3, ssm_state[ly.idx])
        .buf(4, io.slot).args(5, ga).buf(6, proj).buf(7, ly.gdn_norm).buf(8, act);
    e.groups(S3(cfg.lhv, S), S3(1024));
    return;
  }
  const bool ms = ms_dst >= 0;  // mid-step snapshot armed (encode_step checked it: S == 1, this path, fp32 state)
  const int ms_k = fpf ? ms_n : 0;  // MID_SNAP=2: armed sequences (fill_mid_snaps checked them; mid_snap_ok: this path)
  if (ms_n > 0 && !fpf) { fprintf(stderr, "mid-step snapshot: step of %d rows is off the GDN prefill path\n", T); abort(); }
  if (fpf) {
    e.k("gdn_conv_pf").buf(0, proj).buf(1, conv_state[ly.idx]).buf(2, ly.conv_w).buf(3, co).buf(4, io.slot)
        .args(5, ga).buf(6, io.seq_start).buf(7, io.tseq).buf(8, tx);
    e.threads(S3(cfg.conv_dim(), T), S3(256));
    if (ms) {  // the conv state at the mid-step snapshot point, straight into its slot (ms_tab[0], rows ms_tab[1] >= 3)
      e.k("gdn_conv_pf_state").buf(0, proj).buf(1, conv_state[ly.idx]).buf(4, ms_tab).args(5, ga).buf(6, io.seq_start)
          .buf(7, ms_tab.at(4)).buf(9, io.spec);
      e.threads(S3(cfg.conv_dim(), 1), S3(256));
    }
    if (ms_k) {  // MID_SNAP=2: each armed sequence's conv state at its point, into its snapshot slot (rows >= 3)
      e.k("gdn_conv_pf_state").buf(0, proj).buf(1, conv_state[ly.idx]).buf(4, ms2_at(2)).args(5, ga).buf(6, ms2_at(3))
          .buf(7, ms2_at(4)).buf(9, ms2_at(5));
      e.threads(S3(cfg.conv_dim(), ms_k), S3(256));
    }
    e.k("gdn_conv_pf_state").buf(0, proj).buf(1, conv_state[ly.idx]).buf(4, io.slot).args(5, ga).buf(6, io.seq_start)
        .buf(7, io.seq_len).buf(9, io.spec);
    e.threads(S3(cfg.conv_dim(), S), S3(256));
  } else if (!tree_only) {
    e.k("gdn_conv").buf(0, proj).buf(1, conv_state[ly.idx]).buf(2, ly.conv_w).buf(3, co).buf(4, io.slot)
        .args(5, ga).buf(6, io.seq_start).buf(7, sl).buf(8, tx).buf(9, io.spec);
    e.threads(S3(cfg.conv_dim(), S), S3(256));
  }
  if (n_tree && !(tree_skip & 2)) {
    e.k("gdn_conv_tree").buf(0, proj).buf(1, conv_state[ly.idx]).buf(2, ly.conv_w).buf(3, co).buf(4, io.slot)
        .args(5, ga).buf(6, io.seq_start).buf(7, io.seq_len).buf(8, tx).buf(9, io.tseqs).buf(10, io.tpar).buf(11, io.tdep);
    e.threads(S3(cfg.conv_dim(), n_tree), S3(256));
  }
  e.k("gdn_prep").buf(0, co).buf(1, proj).buf(2, ly.A_log).buf(3, ly.dt_bias).buf(4, gb).buf(5, bb).args(6, ga);
  e.groups(S3(2 * cfg.lhk + 1, T), S3(cfg.ldk));
  if (fpf && fn_gdn_r > 1) {
    char sn[24];
    snprintf(sn, sizeof sn, "gdn_step_r%d%s", fn_gdn_r, state_bf16 ? "_s16" : "");
    // FN_GDN_PIPE (kernels/model/gdn_pipe.metal): 1 every step on this path, 2 steps of >= FN_GDN_PIPE_MIN rows. One
    // choice per step, so the parts of a step split at a snapshot point take the same kernel.
    const bool pipe = (fn_gdn_pipe == 1 || (fn_gdn_pipe == 2 && T >= fn_gdn_pipe_min)) && !state_bf16 && cfg.ldv % 16 == 0;
    auto run_on = [&](const BufRef& slot, const BufRef& start, const BufRef& len, const BufRef& spec, int ns) {
      if (pipe) {
        e.k("gdn_pipe").buf(0, co).buf(1, gb).buf(2, bb).buf(3, ssm_state[ly.idx]).buf(4, ybuf).buf(5, slot)
            .args(6, ga).buf(7, start).buf(8, len).buf(9, spec);
        e.groups(S3(cfg.ldv / 16, cfg.lhv, ns), S3(128));
        return;
      }
      e.k(sn).buf(0, co).buf(1, gb).buf(2, bb).buf(3, ssm_state[ly.idx]).buf(4, ybuf).buf(5, slot)
          .args(6, ga).buf(7, start).buf(8, len).buf(9, spec);
      e.threads(S3(32, cfg.ldv / fn_gdn_r, ns * cfg.lhv), S3(32, 4, 1));
    };
    auto run = [&](const BufRef& start, const BufRef& len) { run_on(io.slot, start, len, io.spec, S); };
    if (ms_k) {  // MID_SNAP=2: every sequence up to its point (or end), the armed states copied, the armed rest from them
      run(io.seq_start, ms2_at(6));
      const size_t ps = (size_t)cfg.lhv * cfg.ldv * cfg.ldk * state_elem();
      const uint nv = (uint)(ps / 16);
      for (int k = 0; k < ms_k; k++) {
        const int src = io.slot.ptr<int>()[ms2[k].seq];
        e.k("copy_u4").buf(0, ssm_state[ly.idx].at((size_t)src * ps)).buf(1, ssm_state[ly.idx].at((size_t)ms2[k].dst * ps)).args(2, nv);
        e.threads(S3(nv), S3(256));
      }
      run_on(ms2_at(7), ms2_at(8), ms2_at(9), ms2_at(5), ms_k);
    } else if (ms) {  // mid-step snapshot: the rows before the point, a copy of the fp32 state, then the rest from it
      run(io.seq_start, ms_tab.at(4));
      const size_t ps = (size_t)cfg.lhv * cfg.ldv * cfg.ldk * state_elem();
      const uint nv = (uint)(ps / 16);
      e.k("copy_u4").buf(0, ssm_state[ly.idx].at((size_t)ms_src * ps)).buf(1, ssm_state[ly.idx].at((size_t)ms_dst * ps)).args(2, nv);
      e.threads(S3(nv), S3(256));
      run(ms_tab.at(8), ms_tab.at(12));
    } else {
      run(io.seq_start, io.seq_len);
    }
  } else if (!tree_only) {
    e.k(sk("gdn_step")).buf(0, co).buf(1, gb).buf(2, bb).buf(3, ssm_state[ly.idx]).buf(4, ybuf).buf(5, io.slot)
        .args(6, ga).buf(7, io.seq_start).buf(8, sl).buf(9, io.spec);
    e.threads(S3(32, cfg.ldv, S * cfg.lhv), S3(32, 4, 1));
  }
  if (n_tree && !(tree_skip & 4)) {
    e.k(sk("gdn_step_tree")).buf(0, co).buf(1, gb).buf(2, bb).buf(3, ssm_state[ly.idx]).buf(4, ybuf).buf(5, io.slot)
        .args(6, ga).buf(7, io.seq_start).buf(8, io.seq_len).buf(9, io.tseqs).buf(10, io.tpar).buf(11, io.tdep).buf(12, io.tanc);
    e.threads(S3(32, cfg.ldv, n_tree * cfg.lhv), S3(32, 4, 1));
  }
  if (tcopy && io.spec_end > 0) {
    struct { int n, conv_dim, hv; } ta{io.spec_end, cfg.conv_dim(), cfg.lhv};
    e.k("tape_save").buf(0, tx).buf(1, co).buf(2, gb).buf(3, bb).buf(4, tape_x[ly.idx]).buf(5, tape_c[ly.idx])
        .buf(6, tape_g[ly.idx]).buf(7, tape_b[ly.idx]).args(8, ta);
    e.threads(S3(cfg.conv_dim(), io.spec_end), S3(256));
  }
  e.k("gdn_out_norm").buf(0, ybuf).buf(1, proj).buf(2, ly.gdn_norm).buf(3, act).args(4, ga);
  e.groups(S3(cfg.lhv, T), S3(cfg.ldv));
}
