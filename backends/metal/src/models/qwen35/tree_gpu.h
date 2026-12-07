// Token-tree verification (TREE): the step's tree tables and the accepted-path commit.
// Member definitions of Qwen35 (src/qwen35.h declares them; refactor P11c: moved out unchanged). Included by
// qwen35.h after the struct, not on its own.
#pragma once

inline void Qwen35::tree_batch(const core::StepHost& h, int T) {
  n_tree = 0;
  for (int b = 0; b < h.S(); b++) n_tree += h.seq_tree[b];
  tree_only = n_tree && n_tree == h.S();
  if (!n_tree) return;
  if (!tpi.buf) tpi = g.alloc((size_t)max_tokens * 4);
  memcpy(io.apos.ptr<int>(), io.pos.ptr<int>(), (size_t)T * 4);
  std::fill(io.trow.ptr<int>(), io.trow.ptr<int>() + T, -1);
  int k = 0;
  for (int b = 0; b < h.S(); b++) {
    io.seq_len_g.ptr<int>()[b] = h.seq_tree[b] ? 0 : h.n(b);
    io.spec_g.ptr<int>()[b] = h.seq_tree[b] ? 0 : h.seq_spec[b];
    if (!h.seq_tree[b]) continue;
    io.tseqs.ptr<int>()[k++] = b;
    const int t0 = io.seq_start.ptr<int>()[b], ob = io.out_base.ptr<int>()[b];
    for (int i = 0; i < h.n(b); i++) {
      io.apos.ptr<int>()[t0 + i] = h.seq_ctx0[b] - 1;
      io.trow.ptr<int>()[t0 + i] = i;
      io.tpar.ptr<int>()[t0 + i] = i - 1;
      io.tdep.ptr<int>()[t0 + i] = i;
      io.tanc.ptr<uint32_t>()[t0 + i] = (2u << i) - 1;
      tpi.ptr<int>()[t0 + i] = ob + i;
    }
  }
}

inline void Qwen35::set_tree(int b, int pos0, const Tree& t) {
  const int t0 = io.seq_start.ptr<int>()[b], rows = io.seq_len.ptr<int>()[b];
  for (int i = t.n; i < rows; i++) {  // padding (a tree smaller than its rows): a duplicate of the root's first child,
    io.tok.ptr<int>()[t0 + i] = t.n > 1 ? t.tok[1] : t.tok[0];  // which tree_accept never picks over the original
    for (int c = 0; c < 3; c++) io.rpos.ptr<int>()[(t0 + i) * 3 + c] = pos0 + 1;
    io.tpar.ptr<int>()[t0 + i] = 0;
    io.tdep.ptr<int>()[t0 + i] = 1 | 0x200;
    io.tanc.ptr<uint32_t>()[t0 + i] = 1u | (1u << i);
  }
  for (int i = 0; i < t.n; i++) {
    if (i) io.tok.ptr<int>()[t0 + i] = t.tok[i];
    for (int c = 0; c < 3; c++) io.rpos.ptr<int>()[(t0 + i) * 3 + c] = pos0 + t.depth[i];
    io.tpar.ptr<int>()[t0 + i] = t.par[i];
    // depth | 0x100 when the node has 2+ children | 0x200 when its parent is not the previous row (the GDN kernels
    // rebuild the parent's conv window and state there)
    int kids = 0;
    for (int j = i + 1; j < t.n; j++) kids += t.par[j] == i;
    io.tdep.ptr<int>()[t0 + i] = t.depth[i] | (kids >= 2 ? 0x100 : 0) | (i > 0 && t.par[i] != i - 1 ? 0x200 : 0);
    io.tanc.ptr<uint32_t>()[t0 + i] = t.anc[i];
  }
}

inline void Qwen35::encode_tree_commit(Enc& e) {
  ReplayArgs ra{cfg.conv_dim(), cfg.lhk, cfg.lhv, cfg.ldk, cfg.ldv};
  struct { int Dh, ns, max_blocks; } ca{0, kv_ns(), max_blocks};
  for (auto& ly : L) {
    if (ly.linear && (tree_skip & 8)) continue;
    if (!ly.linear && (tree_skip & 16)) continue;
    if (ly.linear) {
      // SNAP_CAPTURE: the _snap variants also store the state after rs_tab's k path rows (same arithmetic)
      e.k(rs_any ? "gdn_conv_replay_tree_snap" : "gdn_conv_replay_tree").buf(0, tape_x[ly.idx]).buf(1, conv_state[ly.idx]).buf(2, io.slot).buf(3, io.seq_start)
          .buf(4, io.commit).buf(5, io.tseqs).args(6, ra).buf(7, io.tpath);
      if (rs_any) e.buf(8, rs_tab);
      e.threads(S3(cfg.conv_dim(), n_tree), S3(256));
      e.k(sk(rs_any ? "gdn_replay_tree_snap" : "gdn_replay_tree")).buf(0, tape_c[ly.idx]).buf(1, tape_g[ly.idx]).buf(2, tape_b[ly.idx])
          .buf(3, ssm_state[ly.idx]).buf(4, io.slot).buf(5, io.seq_start).buf(6, io.commit).buf(7, io.tseqs).args(8, ra)
          .buf(9, io.tpath);
      if (rs_any) e.buf(10, rs_tab);
      e.threads(S3(32, cfg.ldv, n_tree * cfg.lhv), S3(32, 4, 1));
    } else {
      ca.Dh = ly.dh;
      e.k(kv4 ? "kv_compact_kv4" : kv8 ? "kv_compact_kv8" : "kv_compact").buf(0, kc[ly.idx]).buf(1, vc[ly.idx]).buf(2, ks[ly.idx])
          .buf(3, vs[ly.idx]).buf(4, io.block_table).buf(5, io.pos).buf(6, io.seq_start).buf(7, io.commit).buf(8, io.tpath)
          .buf(9, io.tseqs).args(10, ca);
      e.threads(S3(ly.dh, ly.hkv, n_tree), S3(std::min(ly.dh, 256)));
    }
  }
}
