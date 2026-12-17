# Fidelity data

KL divergence of inferd's next-token distribution against a reference, for released builds. See
[../README.md](../README.md) for the rules every file follows. Lower is better; values compare only within one panel
(the same `panel`, `reference` and `estimator`).

## kl.csv: one row per measurement

| Column | Meaning |
|---|---|
| `row_id`, `source_id` | the row's id; `source_id` ties it to its raw result file |
| `release`, `date`, `platform`, `machine_class`, `model`, `checkpoint`, `preset` | as in the speed data |
| `path_or_cache_form` | which engine path produced the logits (whole-prompt prefill, chunked prefill, 1-row decode steps, N-row speculative verify steps) and the KV cache form (bf16 or 8-bit) |
| `reference` | what the logits are compared with, e.g. `Qwen4-35B-A3B bf16 in mlx-lm` (the unquantised model in another engine) or an fp32 oracle on the same weights |
| `estimator` | `full-vocabulary KL`, or `top-64 KL plus one tail bucket` (the reference's top 64 tokens plus the rest as one bucket: a lower bound on the full KL) |
| `positions` | how many scored token positions the mean is over |
| `panel` | the token set |
| `kl_mean`, `kl_median`, `kl_p99` | KL over the positions |
| `top1_agree_pct` | positions where inferd's top token equals the reference's |
| `nll_delta` | change in the true token's negative log-likelihood against the reference, where measured |
| `notes` | anything that qualifies the row |

Against a bf16 reference, most of a 4-bit checkpoint's KL is the quantisation of the checkpoint itself, whatever
engine runs it; the spread between paths of one checkpoint shows what the engine adds.
