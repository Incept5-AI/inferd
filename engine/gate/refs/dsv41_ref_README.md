# dsv41_ref.py: DeepSeek-V4.1-Flash reference logits and per-layer streams

A reference that streams the checkpoint the engine loads (`/Volumes/SanDisk/dsv41-reap272-oQ4e`: oQ4e, MXFP8 dense
and MXFP4 experts, REAP 384 -> 272 experts, no Engram tables) one layer at a time, so the 256 GiB Studio never holds
more than one layer (about 5 GiB) plus activations. The layer math is imported, not rewritten:

- `--impl vlm` (default): `mlx_vlm.models.deepseek_v41` (mlx-vlm PR 2569), with the activation fake-quant switchable.
- `--impl omlx`: `omlx.patches.deepseek_v41` (oMLX 0.7.4, the tool that wrote the oQ checkpoints). It always
  fake-quantizes, so compare it with `--impl vlm --fakequant on`.

Both import in `studio:~/.venvs/omlx074`. The script adds only the weight streaming, the per-chunk cross-layer handoff
(shared compressed KV, index keys, top-k, candidate blocks), the Engram table client, and the dumps.

## Files on the Studio

| | |
|---|---|
| `~/inference/dsv41-ref/dsv41_ref.py` | this script (copy of `engine/tools/dsv41_ref.py`) |
| `/Volumes/SanDisk/dsv41-ref/meta/` | `config.json`, `tokenizer*.json`, `upstream-index.json` (the HF index, used to know which tensors a layer needs while shards are still arriving), `engram-small.safetensors` (the 8 small Engram tensors of layers 1 and 14: `wkv.{weight,scales}`, `q_weight`, `k_weight`, byte copies from HF), `engram_token_map.json` (cache, built on first use) |
| `/Volumes/SanDisk/dsv41-ref/out/` | outputs |

`--meta` supplies whatever the model directory lacks (its `config.json`, tokenizer and index are written only when the
download finishes). The small Engram tensors can equally be taken from mini-m6-2 once its download is complete:
`ssh studio 'scp m6-mini2-tb:ple/dsv41-engram/<shard> /Volumes/SanDisk/dsv41-ref/engram-src/'` and pass that file
with `--engram-small` (any safetensors file holding those 8 names works).

## Running (always through the Studio lock, as a script file)

```zsh
#!/bin/zsh
source ~/inference/studio_lock.sh; studio_lock_acquire
cd ~/inference/dsv41-ref; PY=~/.venvs/omlx074/bin/python
M=/Volumes/SanDisk/dsv41-reap272-oQ4e; META=/Volumes/SanDisk/dsv41-ref/meta; O=/Volumes/SanDisk/dsv41-ref/out
$PY dsv41_ref.py --model $M --meta $META --tokens $O/tok.txt --out $O/ref.npz \
    --engram 10.0.13.2:7321,10.0.13.2:7334 --dump-layers --dump-topk
studio_lock_release
```

- Tokens file: `B T` on the first line, then B lines of T ids. `--prompt "text"` tokenizes instead (B = 1, BOS
  prepended unless `--no-bos`) and prints the decoded top-8 next tokens.
- `--engram H:P,H:P`: one table server per Engram layer, in config order (layer 1, layer 14), i.e.
  `ple_serverd DIR PORT --mmap --tensor language_model.layers.1.engram.embed` (and `.14.`) on mini-m6-2
  (10.0.13.2 over Thunderbolt from the Studio). The n-gram hashing runs in Python (both ports' hashers; they agree).
  `--engram-off` skips Engram (structure tests only: the residual stream then differs from layer 1 on).
- `--fakequant on|off` (vlm only, default on): on = the official QAT semantics (FP8 inputs to every MXFP linear, FP8
  window KV and attention output, FP4 compressed KV and indexer q/k). off = plain bf16 activations.
- `--chunk N`: prefill in chunks of N inside each layer (tests chunk boundaries, the ratio-2 pending row, and bounds
  memory at 2k-8k).
- `--layers N`: stop after layer N-1. `--start-layer S --input X.npz [--input-layer K]`: start at S from the streams
  saved in X (`h_K`, `pre_K`, default K = S-1). S must be 0, 1 or a KV-source layer (2, 8, 14, 20); feeding another
  layer's output (e.g. `h_1` into layer 14) makes a standalone unit test of a compressed layer.
- `--wait`: poll until the needed shards exist (holds the Studio lock while waiting: avoid).
- `--check-avail`: which layers are fully present. `--compare A.npz B.npz`: per key cosine (worst row and overall),
  max |diff|, relative L2; logits top-1 / top-5 agreement; top-k selected-set Jaccard.

Output npz: `tokens`; `logits` [B, 1, V] (or [B, T, V] with `--all-logits`) when every layer ran; with
`--dump-layers`: `embed` [B, T, 5120], `h_L` [B, T, 4, 5120] (the 4 streams after layer L), `pre_L` [B, T, 4] (the
pre-mix layer L hands on: layer L+1's attention input is `sum_s pre_L[s] * h_L[s]`, then `attn_norm`), `engram_L`
(streams after Engram, before layer L's HC, for L = 1, 14); with `--dump-topk`: `topk_L` [B, T, K] for the index-source
layers (2, 8, 14, 20, 24, 28, 32, 36; compressed row indices, -1 = none). Streams are bf16 values stored as f32.
Size: 80 KiB per token per layer with `--dump-layers` (T = 512, 40 layers: 1.6 GiB).

## Engram table servers (mini-m6-2)

The coordinator's servers (`ple_serverd ~/ple/dsv41-engram PORT --mmap --tensor ...`, page cache): layer 1 on
**10.0.13.2:7321**, layer 14 on **10.0.13.2:7334**, so `--engram 10.0.13.2:7321,10.0.13.2:7334`. Their rows were
checked against a server whose rows had been compared byte for byte with the HF checkpoint (weight, scales, biases;
ids 0, 7, 12345678, 200000000 and the last row): identical. `meta/engram-small.safetensors` (fetched from HF) has the
same bytes as `engram-00004-of-00008.safetensors` on mini-m6-2 (md5 of all four layer-1 tensors).

## What to expect when comparing

- With fake-quant on, the reference is noisy by construction: FP8 rounding of every linear input turns bf16-level
  differences (accumulation order) into ~3% relative differences of a sublayer output. Measured on layer 0: a 2e-3
  relative perturbation of the attention input moves the attention output to cos 0.9996 (rel 2.8e-2); with fake-quant
  off the same perturbation gives cos 0.99999. So for the engine, compare against `--fakequant off` unless it
  reproduces the official FP8/FP4 activation rounding bit for bit.
- vlm vs omlx (both fake-quant on) on the same input: FFN bit-identical, HC mixes ~1e-4 relative, attention at the noise
  floor above (after adding the FP8 rounding of `o` before `wo_a`, which the official 1017 code has and mlx-vlm omits;
  this script adds it to the vlm path when fake-quant is on).
