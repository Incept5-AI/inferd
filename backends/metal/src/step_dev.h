// The Metal backend's device tables for one ragged step (refactor P9; PLAN.md §2: StepDev, the backend side of
// core::StepHost). This is the generic part of what Qwen35::set_batch and enable_spec did: per-row and per-sequence
// inputs, the output-row map, the speculative verify outputs and the token-tree inputs. What a model plans on top
// (attention modes, flash runs, cascades, QSA rows, PLE ids, GDN tapes) stays in the model.
//
// Qwen35 owns one as `io` (P10b) and its encode code names the buffers as io's members (io.tok, io.seq_start, ...;
// P11a); the backend seam (P15) moves it out of the model.
#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include "core/config.h"
#include "core/step.h"
#include "backend/metal/gpu.h"

constexpr int kVTopShards = 64;  // verify rows' sharded top-16 (speculative sampling)

struct StepDev {
  static constexpr int kBtPoison = -1;  // block-table padding: a page no pool has (kernels index it as an unsigned slot)
  std::unordered_map<int*, int> row_hw;  // block-table row -> entries valid since its last fill (the rest is kBtPoison)
  // Per-token inputs: tok, pos, tseq (index of the token's sequence in this step).
  // Per-sequence inputs: slot, block_table row, seq_start/seq_len (its token rows), out_row (row for logits).
  BufRef tok, pos, tseq, slot, block_table, seq_start, seq_len, out_row;
  // Speculative decoding (enable_spec): per-sequence spec flag and first logits row, per-row argmax, accept results.
  BufRef spec, out_base, pred, commit, emit;
  BufRef samp, vcand, vun, vcpart, vvpart;  // speculative sampling: per-sequence params, verify rows' top-K
  // Verify rows' candidate count for speculative sampling (Codex review 2026-11-04, R03; SPEC_TOPK 16 or 64, default
  // 64): top_k up to vtop_k is drawn exactly on the GPU. 64 needs every top-K shard to hold at most 4,096 logits.
  int vtop_k = 64;
  BufRef vzpart, vhost;  // top_k off: per-shard softmax partials; per sequence, the verify row the host must sample (-1)
  bool any_sample = false, any_sample_full = false;
  // This step's candidate count: 16 when every sampled sequence has top_k 1..16 (the cheaper kernels: ~5% at 16k x 8
  // agents on the Studio, 2026-11-04), else vtop_k.
  bool samp_wide = false;
  // Per-row rope positions [T, 3] and multimodal embedding overrides (ext flags, xin rows).
  BufRef rpos, ext, xin;
  bool any_ext = false;
  BufRef logits;  // bf16 [max_out][vocab]
  // Token trees (TREE): per row the attention position, node index, parent, depth and ancestor mask; the tree
  // sequences, their accepted paths and partials; chain-only seq_len / spec copies (see Qwen35::tree_batch).
  BufRef apos, trow, tpar, tdep, tanc, tseqs, tpath, tpart, seq_len_g, spec_g;
  int n_out = 0, max_out = 0;
  int spec_end = 0;  // end of the step's last speculative row

  // Upload a StepHost into the tables. Returns the number of token rows T. hidden: embedding width (xin rows);
  // max_blocks: block-table row width.
  int fill(const core::StepHost& h, int hidden, int max_blocks) {
    const int S = h.S();
    n_out = 0;
    any_ext = false;
    any_sample = false;
    any_sample_full = false;
    samp_wide = false;
    size_t k = 0;  // next logit row
    for (int b = 0; b < S; b++) {
      const int r0 = h.seq_row0[b], n = h.n(b), p0 = h.seq_ctx0[b];
      const std::vector<int>* bl = h.seq_blocks[b];
      const size_t nb = bl ? bl->size() : 0;
      slot.ptr<int>()[b] = h.seq_slot[b];
      seq_start.ptr<int>()[b] = r0;
      seq_len.ptr<int>()[b] = n;
      if ((int)nb > max_blocks) {  // a row of the table holds max_blocks ids (Codex review R02)
        fprintf(stderr, "set_batch: %zu blocks > table width %d\n", nb, max_blocks);
        abort();
      }
      for (size_t j = 0; j < nb; j++) block_table.ptr<int>()[b * max_blocks + j] = (*bl)[j];
      // mtpguard: entries past this step's blocks hold kBtPoison, never an earlier step's ids, so a kernel (or a drafter)
      // that reads past the sequence's blocks reads an invalid page instead of aliasing another sequence's block.
      // Only the tail since the row's last fill is rewritten (a first-seen row: its whole tail).
      {
        int* row = block_table.ptr<int>() + (size_t)b * max_blocks;
        auto it = row_hw.try_emplace(row, max_blocks).first;
        for (int j = (int)nb; j < it->second; j++) row[j] = kBtPoison;
        it->second = (int)nb;
      }
      const core::Media& md = h.seq_media[b];
      for (int t = r0; t < r0 + n; t++) {
        const int p = h.row_pos[t];
        tok.ptr<int>()[t] = h.tokens[t];
        pos.ptr<int>()[t] = p;
        for (int c = 0; c < 3; c++) rpos.ptr<int>()[t * 3 + c] = p < md.mrope_len ? md.mrope[p * 3 + c] : p + md.rope_delta;
        const int xi = p < md.ext_len ? md.ext_idx[p] : -1;
        ext.ptr<int>()[t] = xi >= 0;
        if (xi >= 0) {
          tok.ptr<int>()[t] = 0;  // the token id is a content key >= vocab; the embedding comes from xin
          memcpy(xin.ptr<uint16_t>() + (size_t)t * hidden, md.emb + (size_t)xi * hidden, hidden * 2);
          any_ext = true;
        }
        tseq.ptr<int>()[t] = b;
      }
      const bool sp_ = h.seq_spec[b] != 0;
      spec.ptr<int>()[b] = h.seq_spec[b];
      {
        const core::Sampling& q = h.seq_samp[b];
        struct { float t, p; int k; uint32_t seed; } sp{sp_ ? q.temp : 0.f, q.top_p, q.top_k, q.seed};
        memcpy(samp.ptr<char>() + b * 16, &sp, 16);
        any_sample |= sp_ && q.temp > 0;
        any_sample_full |= sp_ && q.temp > 0 && q.top_k <= 0;
        samp_wide |= sp_ && q.temp > 0 && !(q.top_k >= 1 && q.top_k <= 16);
      }
      out_base.ptr<int>()[b] = (int)k;
      for (; k < h.logit_rows.size() && h.logit_rows[k] < r0 + n; k++) out_row.ptr<int>()[k] = h.logit_rows[k];
    }
    n_out = (int)k;
    spec_end = 0;
    for (int b = 0; b < S; b++)
      if (h.seq_spec[b]) spec_end = h.seq_row0[b] + h.n(b);
    return h.T();
  }

  // The verify outputs for max_out rows (logits, argmax, sharded top-K candidates). Order and sizes as
  // Qwen35::enable_spec allocated them.
  void alloc_verify(Gpu& g, int vocab) {
    logits = g.alloc((size_t)max_out * vocab * 2);
    pred = g.alloc(max_out * 4);
    {
      const char* e = knob::raw(KN::SPEC_TOPK);
      vtop_k = e && atoi(e) == 16 ? 16 : 64;
      if (vtop_k == 64 && (vocab + kVTopShards - 1) / kVTopShards > 4096) {
        fprintf(stderr, "inferd: vocabulary %d too wide for 64 exact speculative candidates; using 16\n", vocab);
        vtop_k = 16;
      }
    }
    vcand = g.alloc((size_t)max_out * vtop_k * 4);
    vun = g.alloc((size_t)max_out * vtop_k * 4);
    vcpart = g.alloc((size_t)max_out * kVTopShards * vtop_k * 4);
    vvpart = g.alloc((size_t)max_out * kVTopShards * vtop_k * 4);
    vzpart = g.alloc((size_t)max_out * kVTopShards * 8);
  }
  // Token-tree inputs (tpart_bytes: the model's per-row partials).
  void alloc_trees(Gpu& g, int max_tokens, int max_seqs, size_t tpart_bytes) {
    for (BufRef* r : {&apos, &trow, &tpar, &tdep, &tanc}) *r = g.alloc((size_t)max_tokens * 4);
    for (BufRef* r : {&tseqs, &seq_len_g, &spec_g}) *r = g.alloc((size_t)max_seqs * 4);
    tpath = g.alloc((size_t)max_seqs * kMaxBlock * 4);
    tpart = g.alloc(tpart_bytes);
  }

  core::StepResult result(int T, int S, int vocab) const {
    core::StepResult r;
    r.T = T, r.S = S, r.n_out = n_out, r.vocab = vocab;
    r.commit = commit.buf ? commit.ptr<int>() : nullptr;
    r.emit = emit.buf ? emit.ptr<int>() : nullptr;
    r.pred = pred.buf ? pred.ptr<int>() : nullptr;
    r.vhost = vhost.buf ? vhost.ptr<int>() : nullptr;
    r.out_base = out_base.buf ? out_base.ptr<int>() : nullptr;
    r.logits = logits.buf ? logits.ptr<uint16_t>() : nullptr;
    r.tokens = tok.buf ? tok.ptr<int>() : nullptr;
    r.path = tpath.buf ? tpath.ptr<int>() : nullptr;
    return r;
  }
};
