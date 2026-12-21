#pragma once
#include <cstdint>
#include <vector>

// Image input (2026-11-26): rows [row, row+n) take their input embedding (bf16 [n][hidden], contiguous host memory
// owned by the request) from src instead of the embedding table. Their token ids are content-keyed ids >= vocab.
struct EmbRun {
  int row = 0, n = 0;
  const uint16_t* src = nullptr;
};

// Host-side description of one engine step.
struct StepHost {
  std::vector<int> tokens, row_seq, row_pos;
  std::vector<EmbRun> emb;  // image rows (see EmbRun), empty without images
  std::vector<int> rope3;   // empty, or [M][3] (t, h, w) M-RoPE positions (rows of image requests; row_pos otherwise)
  std::vector<int> rope3s;  // Flash-Next, with rope3: [M][3] positions of row_pos - 3 (the QSA block start)
  std::vector<int> seq_slot, seq_row0, seq_ctx0, seq_spec, seq_npend;
  std::vector<int> seq_pend;  // DeepSeek DS_CONE: 1 = the model state must be complete after this chunk (prompt end,
                              // a snapshot point, decode rows); 0 = the chunk may skip the decoder half
  std::vector<int> logit_rows;  // rows whose logits are wanted (in output order)
#ifdef GL
  // Muse Glimmer token trees (lane glim081s): seq_tree[s] = 1 when sequence s's rows are a verify tree (root = its first
  // row, the committed bonus token); row_anc[row] = the rows of that sequence the row attends to inside the tree
  // (bit j = row seq_row0[s] + j: its ancestors and itself). Tree rows' positions are ctx0 + depth (set by the caller).
  std::vector<int> seq_tree;
  std::vector<unsigned long long> row_anc;
#endif
  void clear() {
    tokens.clear(); row_seq.clear(); row_pos.clear(); emb.clear(); rope3.clear(); rope3s.clear();
    seq_slot.clear(); seq_row0.clear(); seq_ctx0.clear(); seq_spec.clear(); seq_npend.clear(); seq_pend.clear();
    logit_rows.clear();
#ifdef GL
    seq_tree.clear(); row_anc.clear();
#endif
  }
  // append a sequence chunk: tokens at positions ctx0.. ; want_logits: 0 none, 1 last row, 2 all rows
  // spec: these rows are a verify block (state left pending); npend: accepted rows of this slot's last verify to fold
  void add(int slot, int ctx0, const int* toks, int n, int want_logits, int spec = 0, int npend = 0, int pend = 1) {
    int s = (int)seq_slot.size();
    if (seq_row0.empty()) seq_row0.push_back(0);
    int r0 = (int)tokens.size();
    for (int i = 0; i < n; i++) {
      tokens.push_back(toks[i]);
      row_seq.push_back(s);
      row_pos.push_back(ctx0 + i);
      if (want_logits == 2 || (want_logits == 1 && i == n - 1)) logit_rows.push_back(r0 + i);
    }
    seq_slot.push_back(slot);
    seq_ctx0.push_back(ctx0);
    seq_spec.push_back(spec);
    seq_npend.push_back(npend);
    seq_pend.push_back(pend);
    seq_row0.push_back((int)tokens.size());
  }
};

