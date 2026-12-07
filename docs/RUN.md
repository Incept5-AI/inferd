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
| `--model NAME\|DIR` | `27b`, `27b-8bit`, `flash-next`, or any checkpoint directory (the engine server is chosen from the checkpoint: Inkling and DeepSeek V4.1 have their own; GLM-5.3, GLM-5.3-Flash, Hy4-flash and the small Qwen3.5 builds are refused since their removal after 0.7.2). Or a llama.cpp GGUF file (`qwen35` architecture, text only; recognised by its contents, so an Ollama blob works too; [LOADING.md](LOADING.md#serving-a-gguf-file-on-a-mac)) |
| `--tokenizer DIR` | a GGUF start only: take the tokenizer, chat template and stop tokens from this Hugging Face folder instead of the GGUF |
| `--draft DIR\|NAME\|none` | drafter: for the 27B found with the named start; `q4-dflash` is RadixArk's DFlash2 drafter for Qwen4-35B-A3B (0.7.1). See [Choosing a drafter for Qwen4](#choosing-a-drafter-for-qwen4) |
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
has the complete list; `backends/metal/docs/KNOBS.md` lists every engine setting.

## Choosing a drafter for Qwen4

Qwen4-35B-A3B on the Mac has two drafters, and which one pays depends on how many agents decode at once:

| Agents decoding at once | Best choice | Measured (quick64 8k, UD-IQ4_XS exact unless noted) |
|---|---|---|
| 1-4 | the checkpoint's MTP head (the default) | one agent: Mac Studio M5 Ultra 333-364 tok/s with the head against 273 with DFlash2 |
| about 5-128 | RadixArk's DFlash2 (`--draft q4-dflash`) | Mac Studio: +49% at 64 agents (2,360 / 2,273 against 1,558 / 1,550 tok/s), +29% at 128 (2,675 / 2,591 against 2,041 / 2,032); Mac mini M5 Pro 8 / 32 agents 354 / 579 against 206 / 386 |
| 384 | no drafter | Mac Studio, 384 agents x 4k, fast: DFlash2 2,902 tok/s against 3,288 without (-12%), first-token medians 4.9-9.1 s against 3.3-3.7 s |

The crossover between the last two rows lies somewhere between 128 and 384 agents and has not been measured yet, so
the automatic choice below stops at 128 by default (the largest count measured to gain); raise `DRAFT_AUTO_MAX_AGENTS`
if your own fleet measures a gain above it. The MTP head stops drafting by itself above 4 decoding agents (`MTP_MAX_DEC`), so the default is the first row and,
above 4, plain decoding as in 0.7.0. DFlash2 is an opt-in: `./install.sh --model q4-dflash` downloads it (790 MB) and
`--draft q4-dflash` uses it at any agent count. Memory matters too: on a 64 GB Mac with 64 agents of 16k, where KV
binds, DFlash2 lost 13%.

**Letting run.sh choose (opt-in, 0.7.1).** `DRAFT_AUTO_AGENTS=N` (default 0 = off) makes a Qwen4-35B-A3B start with
no `--draft`, no `DRAFT` and no `MTP` set use DFlash2 when `N < --agents <= DRAFT_AUTO_MAX_AGENTS` (default 128; 0 = no
upper bound), and the MTP default otherwise; `DRAFT_AUTO_AGENTS=4` follows the table. It applies only when the drafter
is already on the Mac at its pinned revision (`run.sh` never downloads it) and when run.sh's memory estimate leaves KV
for every agent's context with the drafter loaded (`--agents` x (`--agent-context` + 2,560) tokens). One line at start
names the drafter and the reason, for example `run.sh: drafter: q4-dflash (auto: --agents 64 > DRAFT_AUTO_AGENTS=4;
MTP drafts only at <=4 decoders)` or `run.sh: drafter: the checkpoint's MTP head (auto: --agents 384 >
DRAFT_AUTO_MAX_AGENTS=128; DFlash2 costs more than it saves when this many decode at once)`. `--draft q4-dflash`,
`--draft none`, `MTP=0` and `MTP=1` always win.

The choice is made once per server, at start, from `--agents` (the slots it is sized for), not from how many agents are
decoding at the moment: a server sized for 64 agents that is serving 2 still drafts with DFlash2. A rule that picks the
drafter per step from the live load is planned.

**Stop with `./run.sh stop PORT`**: it signals exactly the processes it started (graceful, then forced after
`STOP_WAIT` seconds) and leaves anything else on the port alone.
