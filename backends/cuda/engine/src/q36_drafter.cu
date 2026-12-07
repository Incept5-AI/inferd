// Qwen3.6-35B-A3B drafter: the checkpoint's MTP head, run inside the target Model (Model::mtp_*). block = 1 + drafts;
// DRAFT_BLOCK (default 4: three drafts per cycle, vLLM's num_speculative_tokens for this model on the cluster).
#include "drafter.h"

void Drafter::load(const std::string&, Model& target, int max_seqs_, int max_ctx_rows) {
  if (!target.has_mtp) DIE("Qwen3.6: MTP head not loaded (MTP=0 or no mtp.* tensors)");
  tgt = &target;
  block = env_int("DRAFT_BLOCK", 4);
  if (block < 2 || block > MAXP) DIE("DRAFT_BLOCK %d out of range", block);
  max_seqs = max_seqs_;
  max_ctx = std::min(max_ctx_rows, target.max_rows);
  fprintf(stderr, "drafter: MTP head, %d drafts per cycle\n", block - 1);
}
void Drafter::copy_slot(int, int) {}  // the MTP state (last hidden per slot) is copied by Model::copy_slot
void Drafter::append_context(const int* rows, const int* pos, const int* slot, int n) {
  tgt->mtp_append(rows, pos, slot, n);
}
void Drafter::draft(const int* slot, const int* pos, const int* bonus, int S, int* out) {
  nd.resize(S);
  q_on = false;  // deterministic drafts (the sampler verifies them as point proposals)
  d_qid = nullptr, d_qp = nullptr;
  tgt->mtp_draft(slot, pos, bonus, S, block - 1, out, nd.data());
  static const int junk = env_int("Q36_DRAFT_JUNK", 0);  // debug: replace the drafts by token 0 (verify path, no accepts)
  if (junk)
    for (int i = 0; i < S * (block - 1); i++) out[i] = 0;
}
