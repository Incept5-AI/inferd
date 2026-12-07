// Flash-Next drafter: the checkpoint's MTP head, run inside the target Model (see Model::mtp_*). block = 1 + drafts.
#include "drafter.h"

void Drafter::load(const std::string&, Model& target, int max_seqs_, int max_ctx_rows) {
  if (!target.has_mtp) DIE("Flash-Next: MTP head not loaded (MTP=0 or EP rank > 0)");
  tgt = &target;
  block = env_int("DRAFT_BLOCK", 7);
  if (block < 2 || block > MAXP) DIE("DRAFT_BLOCK %d out of range", block);
  max_seqs = max_seqs_;
  max_ctx = std::min(max_ctx_rows, target.max_rows);
  fprintf(stderr, "drafter: MTP head, %d drafts per cycle\n", block - 1);
}
void Drafter::copy_slot(int, int) {}  // MTP state (last hidden per slot) is copied by Model::copy_slot
void Drafter::append_context(const int* rows, const int* pos, const int* slot, int n) {
  tgt->mtp_append(rows, pos, slot, n);
}
void Drafter::draft(const int* slot, const int* pos, const int* bonus, int S, int* out) {
  nd.resize(S);
  q_on = (int)samp.size() == S;  // SPEC_Q: sampled drafts for the sequences with temp > 0 (Model::mtp_qs)
  tgt->mtp_samp = q_on ? samp.data() : nullptr;
  d_qid = tgt->md_qid, d_qp = tgt->md_qp;
  tgt->mtp_draft(slot, pos, bonus, S, block - 1, out, nd.data(), (int)stop_d1.size() == S ? stop_d1.data() : nullptr);
  tgt->mtp_samp = nullptr;
}
