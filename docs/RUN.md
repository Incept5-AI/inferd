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
| `--draft DIR\|NAME\|none` | drafter: for the 27B found with the named start; `q4-dflash` is RadixArk's DFlash2 drafter for Qwen4-35B-A3B (0.7.1), `q4-dflash-inco` Inco AI's. Without it, Qwen4-35B-A3B takes the fastest one measured for this Mac: see [Choosing a drafter for Qwen4](#choosing-a-drafter-for-qwen4) |
| `--print-config` | load the model as this start would, print every knob as the engine resolved it (with the drafter choice and why), and exit |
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

Environment (or the [config file](#the-config-file)): `INFERD_PRESET=exact|fast` ([PRESETS.md](PRESETS.md)), `VISION` (default 1; `VISION=0` for text only), `INFERD_API_KEY` (bearer token) or
`INFERD_API_KEYS_FILE` (scoped keys; one of them required when `INFERD_HOST` is not loopback; SECURITY.md), `INFERD_MODELS` (default `~/models`), `INFERD_LOGS`. `./run.sh --help`
has the complete list; `backends/metal/docs/KNOBS.md` lists every engine setting.

## Choosing a drafter for Qwen4

Qwen4-35B-A3B on the Mac can draft with three drafters: the checkpoint's own MTP head (`mtp`), RadixArk's DFlash2
drafter (`q4-dflash`) and Inco AI's fine-tune of it on long contexts (`q4-dflash-inco`). Which one is fastest depends on
the Mac and on how many agents decode at once, so a start with no `--draft` takes the one measured fastest for its
class of Mac and its `--agents` (the table `Q4_DRAFT_TABLE` in `run.sh`):

| Mac (class) | 1 agent | 2-4 agents | 5-128 agents |
|---|---|---|---|
| Mac Studio M5 Ultra (`ultra`) | MTP head | Inco DFlash2 | Inco DFlash2 |
| M5 / M6 Pro or Max, 48 GB or more (`pro`) | MTP head | RadixArk DFlash2 | RadixArk DFlash2 |
| 32 GB with GPU neural accelerators, e.g. Mac mini M6 (`32gb`) | MTP head | Inco DFlash2 | Inco DFlash2 |
| M1-M4, no GPU neural accelerators (`no-nax`) | Inco DFlash2 | MTP head | Inco DFlash2 |

Measured with quick64 (8k contexts, 4k on the 32 GB Mac; 3 rounds, every answer checked), `exact`, Unsloth UD-IQ4_XS,
two interleaved runs a cell, on a Mac Studio M5 Ultra, Mac mini M5 Pro, Mac mini M6 and Mac mini M4 Pro (tok/s, mean
of the two runs):

| Mac | agents | MTP head | RadixArk DFlash2 | Inco DFlash2 | none |
|---|---|---|---|---|---|
| Mac Studio M5 Ultra | 1 | **347** | 272 | 275 | 138 |
| | 4 | 632 | 733 | **731** | 355 |
| | 16 | 691 | 1,458 | **1,483** | 726 |
| | 64 | 1,423 | 2,350 | **2,370** | 1,499 |
| Mac mini M5 Pro | 1 | **156** | 129 | 127 | 67 |
| | 4 | 259 | **280** | 278 | 148 |
| | 16 | 298 | **493** | 492 | 303 |
| | 64 (KV binds) | 90 | 127 | 128 | **138** |
| Mac mini M6, 32 GB | 1 | **107** | 83 | 88 | 45 |
| | 2 | 77 | 120 | **134** | 70 |
| | 4 | does not start (no KV left) | 172 | **168** | 95 |
| Mac mini M4 Pro | 1 | 107 | 100 | **104** | 59 |
| | 4 | **169** | 151 | 154 | 125 |
| | 16 | 159 | 246 | **247** | 166 |

Bold is the table's choice (at 64 agents on the M5 Pro, the memory guard's: see below). The two DFlash2 drafters are
within noise of each other everywhere (3%), so each class takes the one ahead over all its cells; on the M1-M4 GPU one
agent is a tie with the MTP head, settled by fresh-text decode. What the numbers say:

- **One agent, the MTP head**, except on the M1-M4 GPUs where it ties with DFlash2. This depends on the text: quick64's
  agent rewrites code it wrote a turn before, and the MTP head drafts that kind of copy far better (Mac Studio rounds 2
  and 3: 350 / 491 tok/s against 294 / 291). On fresh text DFlash2 is ahead: single-user code decode (ctxbench, 4k / 16k)
  240 / 225 tok/s against 201 / 194 on the Mac Studio, 110 / 104 against 93 / 91 on the M5 Pro, 73 / 73 against 61 / 57
  on the M6; on prose the three are level. If your one agent mostly writes new text, `DRAFT_CHOICE=q4-dflash` is faster.
- **From 2 agents, DFlash2.** The MTP head drafts three tokens a cycle for up to 2 decoding sequences, one for 3-4 and
  none above 4 (`MTP_MAX_DEC`), and from 16 agents it runs below no drafter at all. The exception is the M1-M4 GPU at
  2-4 agents, where the MTP head's single-token drafts are cheaper to verify.
- **32 GB Macs:** the MTP head takes about 1 GiB more than a DFlash2 drafter, so at 2 agents its KV no longer holds both
  contexts (77 tok/s, against 134 with Inco's) and at 4 agents an `exact` start has no KV left at all.
- **Where KV binds, no drafter.** A drafter's memory comes out of KV: on the 64 GB M5 Pro at 64 agents x 8k (`exact`)
  every agent waits its turn and no drafter is fastest (138 tok/s, against 128 / 127 with DFlash2 and 90 with the MTP
  head). The memory guard below covers this.
- **Above 128 agents, no drafter** (Mac Studio, 384 agents x 4k, `fast`: DFlash2 2,902 tok/s against 3,288 without).

**How the start chooses.** In order:

1. `--draft NAME|DIR|none` on the command line.
2. `DRAFT=<dir>` or `MTP=0|1` in the environment or the config file.
3. `DRAFT_CHOICE=mtp|q4-dflash|q4-dflash-inco|none` in the environment, then in the config file (`auto`, the default,
   means the table).
4. The table, for this Mac's class and `--agents` (without `--agents`, the agents the start is sized for: 64 on a Mac
   Studio, 16 on smaller Macs). A drafter that is not on the Mac at its pinned revision is skipped, never downloaded
   (`./install.sh --model q4-dflash` / `--model q4-dflash-inco` fetch them, 790 MB each), and so is a DFlash2 drafter
   whose memory would leave KV short of every agent's context (`--agents` x (`--agent-context` + 2,560) tokens, an
   agent counted at no more than `--context`); the start then takes the next drafter measured for that row. (Checked on
   the M6 at 16k contexts: at 2 agents the guard passes and DFlash2 runs 117 tok/s against 70 without; at 4 it refuses,
   and DFlash2 would have run 36 against 40. At 4k contexts DFlash2 runs about twice as fast as none at 4 agents, so
   give agents with short contexts a matching `--agent-context` or `--context`.)

`DRAFT_AUTO_AGENTS` > 0 still selects 0.7.1's rule (RadixArk's DFlash2 above that many agents, the MTP head below)
instead of the table.

One line at start says what was chosen and why, for example
`run.sh: drafter: q4-dflash-inco /Users/you/models/incoai-Qwen4-35B-A3B-DFlash2 (table: Apple M5 Ultra (ultra), 64 agents)`
or `run.sh: drafter: none (table: Apple M5 Pro (pro), 64 agents); skipped: q4-dflash: memory guard: KV would be ~8.6 GiB
with it (~10.2 without), below the 64 agents' contexts (~27.8 GiB at 18944 tokens each: --agent-context 16384 + 2,560 turns); ...`. `--dry-run` prints the same under `drafter`,
and the engine gets it as `DRAFT_REASON` (with `DRAFT_CHOICE`), so `./run.sh start ... --print-config` lists both.

The choice is made once per server, at start, from `--agents`, not from how many agents are decoding at the moment: a
server sized for 64 agents that is serving 2 still drafts with DFlash2.

**Drafted output on Qwen4 is numerically equivalent to plain decoding, not byte-identical.** Every drafted token is
verified on the target, but Qwen4's verify rows are not row-invariant (a token scored in an 8-row verify step can round
differently from the same token in a 1-row step), so a drafted reply can leave the plain one where the top two tokens
are within that rounding: a near-tie (rank 0 against rank 1, gaps of 0 to 1.0 logits, inside the 1-row against 8-row
noise; no verify or accept bug behind it). So changing the drafter, which this table does by Mac and agent count, can
change a reply at such a point; it changes no other numerics. To keep a server's replies fixed, pin the drafter
(`--draft`, `DRAFT_CHOICE`, or `--draft none` for plain decoding).

### The config file

`run.sh start` reads `~/.config/inferd/config` (or the file `INFERD_CONFIG` names): one knob a line, `NAME=value`, any
name `./build/inferd --knobs` lists. `#` starts a comment; a value may be quoted; a leading `~/` is your home directory;
nothing is evaluated. The environment wins over the file, and the command line over both. A name that is not a knob, or
a line that is not `NAME=value`, stops the start. For example:

```
# ~/.config/inferd/config
DRAFT_CHOICE=q4-dflash      # this Mac's agents write new code: RadixArk's DFlash2 at every agent count
INFERD_PRESET=fast
```

**Stop with `./run.sh stop PORT`**: it signals exactly the processes it started (graceful, then forced after
`STOP_WAIT` seconds) and leaves anything else on the port alone.
