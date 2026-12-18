# Model revisions

`install.sh --model <name>` and `run.sh start --model <name>` know four named models and, since 0.7.1, one drafter-only name (`backends/metal/tools/models.zsh`).
Since 0.5.1, `install.sh` downloads each name at the revision below and a named start prefers that snapshot in the
Hugging Face cache (`INFERD_UNPINNED=1` takes the repository's current `main`). In 0.5.0 a download took the current
`main`, so a later upload by the publisher changed what you got. The revisions are what each name resolved to on
**29 November 2026** ([CHANGELOG.md](../CHANGELOG.md)).

| Name | Repository | Revision (`main` on 29 Nov 2026) | Last change |
|---|---|---|---|
| `27b` | [mlx-community/Qwen3.8-27B-4bit](https://huggingface.co/mlx-community/Qwen3.8-27B-4bit) | `b935172e4bb5dcd0543774a34748fb92422e3027` | 11 Nov 2026: tokenizer pre-tokenizer fix |
| `27b-8bit` | [mlx-community/Qwen3.8-27B-8bit](https://huggingface.co/mlx-community/Qwen3.8-27B-8bit) | `1159008f24a3f97d7afd366fcfee9a79f3bd2b94` | 15 Nov 2026: image processor class |
| `flash-next` | [Jundot/Qwen3.8-Flash-Next-oQ4e-mtp](https://huggingface.co/Jundot/Qwen3.8-Flash-Next-oQ4e-mtp) | `b1fed839da5132038abb0e09ebf626064b7f8e21` | 19 Nov 2026: re-quantized with oMLX 0.8.0's refined oQe rounding |
| drafter for `27b`, `27b-8bit` | [incoai/Qwen3.8-27B-DFlash2](https://huggingface.co/incoai/Qwen3.8-27B-DFlash2) | `015e795645c74b1a0eeef3b570031fb62e769bc5` | 17 Sep 2026: model card only |
| `inkling` (0.5.2) | [thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` | `main` on 29 Nov 2026 (every Inkling result since 22 Nov used this revision) |
| drafter for `inkling` (0.5.2) | [incoai/Inkling-2-Mini-DFlash2](https://huggingface.co/incoai/Inkling-2-Mini-DFlash2) | `4f9088ea66c21f2b99ed657d1941c306b03e84d2` | `main` on 29 Nov 2026 (Apache-2.0) |
| `nemochonk` (0.8.0) | [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `9cd610c3f4de49ebdaed5ca745acee74757713d6` | the revision every NemoChonk result used (17 Dec 2026); its MTP head drafts, no separate drafter |
| `nemochonk-flash` (0.8.1) | [mistralai/NemoChonk-Flash-422B-A24B-Preview](https://huggingface.co/mistralai/NemoChonk-Flash-422B-A24B-Preview) | `418b84aa0a1f4c912fe220f544f515a44b259389` | the revision every NemoChonk-Flash result used (18 Dec 2026); 13 shards, 241 GB; its MTP head drafts |
| `q4-dflash` (0.7.1), a drafter only: `--draft q4-dflash` beside a Qwen4-35B-A3B folder or GGUF | [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) | `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7` | `main` on 5 Dec 2026 (Apache-2.0; one BF16 `model.safetensors`, 790 MB, sha256 `50dd263e…`) |
| `q4-dflash-inco`, a drafter only: `--draft q4-dflash-inco` beside a Qwen4-35B-A3B folder or GGUF (run.sh's per-machine table picks it where it was fastest) | [incoai/Qwen4-35B-A3B-DFlash2](https://huggingface.co/incoai/Qwen4-35B-A3B-DFlash2) | `c5a9152602aa9af9165e518f1df3aa09688217fe` | `main` on 8 Dec 2026 (Apache-2.0; a fine-tune of RadixArk's on long contexts, the same layout; one BF16 `model.safetensors`, 790 MB, sha256 `9b707b7f…`) |

Equivalent builds that a named start accepts when it finds them on disk (it never downloads them; `--exact` refuses
them):

| For | Repository | Revision (`main` on 29 Nov 2026) |
|---|---|---|
| drafter | [z-lab/Qwen3.8-27B-DFlash2](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2) (byte-identical weights to the incoai drafter) | `50307d4c4cde6860d4eee73e2547cd786fe8e8a4` |
| `27b` | [lmstudio-community/Qwen3.8-27B-MLX-4bit](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-4bit) | `6067b15cf581666a4aecf6af3afaba4bb5efc20c` |
| `27b-8bit` | [lmstudio-community/Qwen3.8-27B-MLX-8bit](https://huggingface.co/lmstudio-community/Qwen3.8-27B-MLX-8bit) | `241ebb5f1d60b122fd653da658836a55feb9e2b0` |
| `27b`, `27b-8bit` | `Qwen/Qwen3.8-27B-MLX-4bit`, `Qwen/Qwen3.8-27B-MLX-8bit` | not publicly listed on 29 Nov 2026 |

Notes:

- The 27B 4-bit's weights have not changed since its September revision `10c35caa`; the 11 November revision changed
  only `tokenizer.json`. The 8-bit's weights have not changed since its August upload; its two later revisions changed
  `tokenizer.json` and `processor_config.json`.
- Every candidate, downloaded or found, must also match the model's `config.json` facts (architecture, layers, hidden
  size, quantization bits and group size) before it is used, so a different quantization never stands in for a name.

## Download a pinned revision by hand (0.5.0)

```bash
hf download mlx-community/Qwen3.8-27B-4bit --revision b935172e4bb5dcd0543774a34748fb92422e3027 \
  --local-dir ~/models/Qwen3.8-27B-4bit
hf download incoai/Qwen3.8-27B-DFlash2 --revision 015e795645c74b1a0eeef3b570031fb62e769bc5 \
  --local-dir ~/models/Qwen3.8-27B-DFlash2
./run.sh start --model 27b      # finds them in ~/models: no download
```

To check what you have, compare the revision in the Hugging Face cache (`refs/main` and the `snapshots/<revision>`
folder name under `~/.cache/huggingface/hub/models--<org>--<name>/`) or the file hashes on the repository's page.
