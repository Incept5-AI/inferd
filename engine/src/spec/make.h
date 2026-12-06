// The drafter for a loaded model (refactor P13; was inline in tools/server.mm): Flash-Next's own MTP head when the
// model has one (MTP=1 or DRAFT=mtp), else the DFlash2 checkpoint named by DRAFT. Sizes the model's verify scratch
// (Model::enable_spec) before the KV pool is sized, so auto sizing counts it, with the one verify-row sizing
// (core::SpecSizing). Prints what it built, as the server did.
#pragma once
#include <memory>
#include "../core/spec.h"
#include "../models/qwen4/mtp.h"
#include "../models/qwen35/glm_mtp.h"
#include "dflash2.h"
#include "drafter.h"

namespace spec {

inline std::unique_ptr<Drafter> make_drafter(Gpu& g, Model& m, int max_running) {
  const double gib = 1ull << 30;
  // The MTP head (spec::MtpHead) is loaded by the target and runs through its spec::LayerRunner (P13b).
  if (Qwen35* q = m.as<Qwen35>(); q && q->mtp_head && !m.block_drafts_ok()) {
    // Qwen4 with the PLE table on SSD (PLE_SSD, the default where the table is over a quarter of RAM, e.g. 32 GB M6s): the
    // host gathers each step's PLE rows from the ids it hashed, and the drafts reach the verify rows on the GPU, so those
    // rows saw the embeddings of placeholder n-grams. ids_fix corrects the ids but not the host-gathered rows: served
    // replies took tokens up to 5.5 logits below plain decoding's (q4-single mtpssd / mtpctl, 6 Dec 2026, M6 and M5 Pro;
    // the same Mac with the table in memory: near-ties only). Until the rows are gathered from corrected ids, no drafter.
    fprintf(stderr, "inferd: MTP drafts cannot be verified losslessly with the PLE table on SSD (PLE_SSD); speculation off\n");
    return nullptr;
  }
  if (Qwen35* q = m.as<Qwen35>(); q && q->mtp_head) {
    auto mtp = std::make_unique<MtpHeadDrafter>(g, *q);
    printf("inferd: MTP head drafter (block %d: %d drafts per cycle)\n", mtp->block, mtp->block - 1);
    m.enable_spec(mtp->capture_layers(), mtp->verify_block());
    return mtp;
  }
  if (Qwen35* q = m.as<Qwen35>(); q && q->glm_mtp_head) {  // GLM-5.3's MTP layer (GLM_MTP=<dir>, glm53-decode)
    auto mtp = std::make_unique<GlmMtpDrafter>(g, *q);
    printf("inferd: GLM MTP drafter (block %d: %d drafts per cycle; layer quantized at load in %.1f s)\n", mtp->block,
           mtp->block - 1, q->glm_mtp_head->load_s);
    m.enable_spec(mtp->capture_layers(), mtp->verify_block());
    return mtp;
  }
  if (knob::raw(KN::DRAFT) && std::string(knob::raw(KN::DRAFT)) == "mtp") {
    fprintf(stderr, "inferd: DRAFT=mtp but this model has no MTP head; speculation off\n");
    return nullptr;
  }
  if (!(knob::raw(KN::DRAFT) && *knob::raw(KN::DRAFT))) return nullptr;
  if (!m.block_drafts_ok()) {  // Qwen4 with the PLE table on SSD: drafted rows' embeddings come from the host's ids
    fprintf(stderr, "inferd: DFlash2 drafts cannot be verified losslessly with the PLE table on SSD (PLE_SSD); speculation off\n");
    return nullptr;
  }
  static Checkpoint dck(knob::raw(KN::DRAFT), formats::NameMap::mlx(), 0);  // never LOAD_QUANT: see Checkpoint
  // Verify rows the block policy can plan in a step: sizes the drafter's block scratch, the logits and the GDN
  // tapes (SPEC_ROWS overrides; 0 = the old sizing, every sequence at block 16 and tapes for every step row).
  const core::SpecSizing sz = core::SpecSizing::for_server(max_running, DFlash2::env_block(DFlash2::block_default(m.info())));
  auto d = std::make_unique<DFlash2>(g, m, dck, sz);
  printf("inferd: DFlash2 drafter loaded (block %d)\n", d->block);
  // The verify scratch (logits for every block row, hidden captures, GDN tapes) before the KV pool is sized, so
  // auto sizing counts it (Codex review F03; it was allocated later by the Scheduler, on top of the budget).
  const size_t before_spec = g.dev.currentAllocatedSize;
  m.enable_spec(d->capture_layers(), d->max_block(), sz.rows);
  printf("inferd: drafter memory: %.2f GiB own (context rings %.2f for %d slots%s), %.2f GiB verify scratch (GDN tapes "
         "%.2f for %d rows; %d output rows)\n", d->mem_total / gib, d->mem_rings / gib, m.capacity().n_slots,
         d->ring8 ? ", 8-bit" : "",
         (g.dev.currentAllocatedSize - before_spec) / gib, m.spec_caps().tape_bytes / gib, m.spec_caps().tape_rows,
         m.spec_caps().max_out);
  return d;
}

}  // namespace spec
