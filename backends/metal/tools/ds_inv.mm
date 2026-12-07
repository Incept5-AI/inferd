// ds_inv MODEL_DIR: DeepSeek-V4.1 stage-1 check. Parses the config (layer maps, Engram, MoE) and prints every tensor
// family of the checkpoint with its dtype, shape and quantization mode, so the loader's coverage can be audited.
#include "../src/backend/metal/gpu.h"
#include "../src/dsv41.h"

int main(int argc, char** argv) {
  knob::init(argc, argv, "ds_inv");  // the preset layer (exact by default; --preset fast | legacy), like decode_test
  if (argc < 2) { fprintf(stderr, "usage: ds_inv MODEL_DIR\n"); return 1; }
  Checkpoint ck(argv[1]);
  if (!Dsv41Config::is(ck.config)) { fprintf(stderr, "not a deepseek_v41 checkpoint\n"); return 1; }
  Dsv41Config c;
  c.parse(ck.config);
  Dsv41Quant q;
  q.parse(ck.config);
  printf("deepseek_v41: %d layers, hidden %d, %d heads x %d (rope %d), q_lora %d, o_lora %d x %d groups\n", c.layers,
         c.hidden, c.heads, c.head_dim, c.rope_dim, c.q_lora, c.o_lora, c.o_groups);
  printf("  MoE %d experts top-%d (+%d shared), inter %d, routed scale %.2f, swiglu limit %.1f\n", c.experts, c.topk,
         c.shared, c.moe_inter, c.routed_scale, c.swiglu_limit);
  printf("  window %d, indexer %d x %d top-%d, candidates from layer %d (%d blocks of %d), hc %d (%d iters)\n", c.window,
         c.idx_heads, c.idx_dim, c.idx_topk, c.cand_src, c.cand_topk_blocks, c.cand_block, c.hc, c.hc_iters);
  printf("  layer: ratio kv_src idx_src\n");
  for (int l = 0; l < c.layers; l++) printf("    %2d: %d %3d %3d\n", l, c.ratio[l], c.kv_src[l], c.idx_src[l]);
  printf("  engram layers:");
  for (size_t i = 0; i < c.engram_layers.size(); i++) printf(" %d (%lld rows)", c.engram_layers[i], (long long)c.engram_rows[i]);
  printf(", ngram %d, %d heads x %d\n", c.engram_ngram, c.engram_heads, c.engram_dim);
  printf("  %zu quantized modules in the config, %zu tensors in the files\n\n", q.mods.size(), ck.t.size());
  Dsv41Inventory inv;
  inv.build(ck);
  inv.print(ck, q);
  return 0;
}
