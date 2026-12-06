# run.sh (Mac)

```bash
./install.sh --model 27b                   # venv in ~/.venvs/inferd + the model and its drafter into ~/models
./run.sh start --model 27b                 # sized from this Mac's memory
./run.sh start --model /path/to/checkpoint [--draft /path/to/drafter|none]
./run.sh start --model /path/to/model.gguf [--quant a8|a4] [--tokenizer /path/to/hf-folder]
./run.sh status 8300 | ./run.sh stop 8300 | ./run.sh clean 8300
./run.sh plan <model dir|file.gguf> [--machine this|m6|m5pro|studio] [--agents N]
./run.sh models                            # where each model name resolves
```

| Option | Meaning |
|---|---|
| `--model NAME\|DIR` | `27b`, `27b-8bit`, `flash-next`, or any checkpoint directory (the engine server is chosen from the checkpoint: Inkling, DeepSeek V4.1, GLM-5.3-Flash and Hy4-flash have their own). Or a llama.cpp GGUF file (`qwen35` architecture, text only; recognised by its contents, so an Ollama blob works too; [LOADING.md](LOADING.md#serving-a-gguf-file-on-a-mac)) |
| `--tokenizer DIR` | a GGUF start only: take the tokenizer, chat template and stop tokens from this Hugging Face folder instead of the GGUF |
| `--draft DIR\|NAME\|none` | drafter: for the 27B found with the named start; `q4-dflash` is RadixArk's DFlash2 drafter for Qwen4-35B-A3B (0.7.1). Without `--draft`, a Qwen4-35B-A3B start picks its drafter by agent count (below) |
| `--port N` | HTTP port (8300) |
| `--agents N` | concurrent agents to size for; also sets snapshot slots unless `--snapshots` is given |
| `--context N`, `--agent-context N` | longest context; the per-agent context used for sizing (16384) |
| `--kv GiB`, `--snapshots N` | explicit KV pool and state-snapshot slots |
| `--spill DIR\|off` | SSD tier (on by default below 256 GB) |
| `--kv-min GiB`, `--kv-max GiB`, `--kv-shared GiB` | elastic KV (opt-in, 0.5.6; any of them turns `ELASTIC_KV` on): the KV this engine always keeps (planned as `--kv`), its largest lease, and the KV budget all engines on this Mac share. See [SERVING.md](SERVING.md#elastic-kv-several-models-on-one-mac) |
| `--quant keep\|a8\|a4` | quantise a bf16 / HF / GGUF checkpoint at load (lossy; [LOADING.md](LOADING.md)) |
| `--exact` | accept only the exact repo id for a named model, not an equivalent build |
| `--over-budget` | start even if the plan exceeds the GPU memory budget |
| `--dry-run` | print the engine and front-end command lines; start nothing |

Environment: `INFERD_PRESET=exact|fast` ([PRESETS.md](PRESETS.md)), `VISION` (default 1; `VISION=0` for text only), `INFERD_API_KEY` (bearer token) or
`INFERD_API_KEYS_FILE` (scoped keys; one of them required when `INFERD_HOST` is not loopback; SECURITY.md), `INFERD_MODELS` (default `~/models`), `INFERD_LOGS`. `./run.sh --help`
has the complete list; `engine/docs/KNOBS.md` lists every engine setting.

**Qwen4-35B-A3B: the drafter by agent count (0.7.1).** With no `--draft`, no `DRAFT` and no `MTP` set, a start with
`--agents` above `DRAFT_AUTO_AGENTS` (default 4) drafts with RadixArk's DFlash2 drafter (`q4-dflash`, blocks of 8)
instead of the checkpoint's MTP head, which drafts only while at most 4 sequences decode. It applies only when the
drafter is already on the Mac at its pinned revision (`./install.sh --model q4-dflash`; `run.sh` never downloads it)
and when run.sh's memory estimate leaves KV for every agent's context with the drafter loaded (`--agents` x
(`--agent-context` + 2,560) tokens); otherwise the start keeps the MTP default and says why. One line at start names
the drafter and the reason, for example `run.sh: drafter: q4-dflash (auto: --agents 64 > DRAFT_AUTO_AGENTS=4; MTP
drafts only at <=4 decoders)`. `DRAFT_AUTO_AGENTS=0` turns the selection off (0.7.0's behaviour); `--draft q4-dflash`,
`--draft none`, `MTP=0` and `MTP=1` always win. On a 64 GB Mac with 16k agent contexts the memory guard keeps the head
from about 32 agents up; `--agent-context 8192` (the agents' real size) lets DFlash2 run there.

**Stop with `./run.sh stop PORT`**: it signals exactly the processes it started (graceful, then forced after
`STOP_WAIT` seconds) and leaves anything else on the port alone.
