# Serving many agents

inferd is built for many concurrent conversations against one model: agent fleets, coding agents, tool loops, where
each turn re-sends a long shared context and adds a little to it. These features are on by default.

## Continuous batching and chunked prefill

Every engine step is one ragged batch: decoding sequences (with their speculative verify blocks) and slices of new
prompts run together. A long prompt is cut into chunks so it never stalls the agents that are already decoding, and a
per-step prefill budget keeps first-token latency for newcomers bounded while decoders keep their pace.

## Admission by memory, with preemption

A request is admitted when the KV pool can hold its context plus a reserve for what it will generate. When the pool
runs dry mid-flight, the newest sequence is preempted and re-queued (its context is kept in the prefix cache, so it
resumes cheaply) instead of failing a request. Queued requests wait; nothing is dropped.

## Prefix cache with recurrent-state snapshots

Agents share most of their context: the system prompt, tool definitions, the conversation so far. inferd keeps a
prefix trie over the KV cache in 32-token blocks, so a follow-up turn only prefills what is new. The hybrid models
(Gated DeltaNet + attention, e.g. Qwen3.8) also carry a recurrent state per sequence; inferd snapshots it at the end of
the system prompt, where a prompt branches off a cached one, and at the end of each turn, so a cache hit resumes the
recurrent layers too. The `usage.prompt_tokens_details.cached_tokens` field of every response says how much was reused. Agents forked from
one conversation share a single copy of its cache (Qwen-family models: the 27B, Flash-Next, the 35B-A3B; not Inkling 2
Mini in this release, see [LIMITS.md](LIMITS.md)).

### Opt-in: faster follow-up turns (two settings, off by default)

When many agents send their next turn at the same moment, the first request to arrive can start a step alone while the
others wait behind it, and a prompt's end snapshot is only taken when the prompt runs alone.

- `ADMIT_GATHER_MS=<ms>`: when a request wakes an idle engine, keep admitting requests that arrive within this gap of
  the previous one (at most 100 ms in all), so a burst of turns starts together. A lone request waits at most one gap.
- `MID_SNAP=2`: take the prompt-end state snapshot inside any step that runs past it (mixed steps, MTP drafting, bf16
  state), not only for a prompt running alone, so more follow-up turns resume from a snapshot.

Measured on a Mac mini M6: mean follow-up first-token time 8-24% lower, with no cost to aggregate or single-user
throughput. Both are opt-in in this release (environment variables at start); the default behaviour is unchanged.

## SSD tier

When memory runs out, evicted cache entries (KV blocks and state snapshots) go to an SSD directory and come back on
the next prefix match, checksummed. On a Mac with less than 256 GB, `run.sh start` turns it on by default
(`~/Library/Caches/inferd/spill-<port>`; `--spill <dir>|off`); the tier survives restarts on purpose, so agents come
back to warm contexts. `run.sh clean PORT` deletes it.

## Elastic KV: several models on one Mac

Opt-in since 0.5.6 (`ELASTIC_KV=1`; issue #24). Without it, each engine's KV pool is fixed at start and planned
against the whole GPU budget, so two resident models need an explicit `--kv` on both, and memory one model leaves
unused cannot help the other. With it, the pool is a fixed virtual block space whose memory is mapped in extents of
512 blocks (16,384 tokens) as the engine needs it, inside one KV budget that every elastic engine on the Mac shares
through a ledger file (`~/.inferd/kv-budget.json`, or `KV_LEDGER`):

- An engine grows from the shared budget before it evicts its own cache (about 1 ms a GiB), and asks the others when
  the budget is spent.
- An engine asked for room gives back entirely free extents first, then cold ones: extents untouched for
  `ELASTIC_COLD_S` (30 s) whose blocks are all cached prefixes. Those prefixes are evicted, to the SSD tier when it is
  on, so a later turn restores them from disk instead of recomputing. Blocks of running sequences, pinned contexts and
  waiting requests' resume points are never taken, and no engine goes below its minimum.
- An idle engine still gives back: a broker thread answers for it.

```bash
./run.sh start --model flash-next --port 8300 --kv-min 2 --kv-shared 8
./run.sh start --model 27b        --port 8301 --kv-min 2 --kv-shared 8
curl -s localhost:8301/v1/memory      # this engine's lease, its last grow / reclaim events, every engine's holdings
```

A starting engine registers the memory its weights will take before it loads them, so the others stop growing into
that room, and it waits up to `ELASTIC_START_WAIT_S` (60 s) for them to give back its minimum. A lower
`ELASTIC_COLD_S` makes the first reclaim sooner, at the cost of the donor's cached prefixes. Elastic KV covers the
Qwen3.8 / 3.5 / 3.6 engine; the DeepSeek and Inkling servers keep fixed pools beside it. Gauges and counters
are on `/metrics` ([API-COMPAT.md](API-COMPAT.md#metrics-get-metrics)).

## Saved contexts

`/v1/contexts` saves and pins a context (a long document, a code base, an agent's instructions) once, then launches any
number of agents from it, each with its own `max_context`, `effort` and `priority`. See [CONTEXTS.md](CONTEXTS.md).

## Speculative decoding (drafting)

Drafts are always verified by the model, and sampled requests use speculative sampling, which keeps the model's
distribution. Under `exact`, Inkling 2 Mini gives byte-identical replies with and without drafting; the other models match plain
decoding except at near-tie positions, and Qwen4-35B-A3B's drafted replies can differ from plain ones
([PRESETS.md](PRESETS.md)).

- **DFlash2** (Qwen3.8-27B): a separate small drafter that attends to the target's hidden states and proposes a
  block of tokens per cycle; the block size adapts to the load.
- **MTP heads** (Flash-Next, Qwen4-35B-A3B, Qwen3.6-35B on Spark): the checkpoint's own multi-token-prediction layer.
- **DSpark** (Inkling 2 Mini): the checkpoint's own drafter weights.
- **Context-copy drafts**: when the reply is quoting its context (code edits, tool output, documents), drafts are
  copied from the context, which is where agent turns gain the most. Requests at temperature 0 get them by default;
  `COPY_SAMPLED=1` (opt-in) proposes them for sampled requests too. The sampling rule is the same; probabilities
  move by rounding, as between other verify block lengths ([EXPERIMENTS](EXPERIMENTS.md), "Context-copy chains for
  sampled requests").
- **Token trees** (27B, one stream): 16 candidates verified at once for single-user latency.

Drafting pays most at low concurrency; at high concurrency the engine narrows or drops drafts automatically when the
GPU is already full.

## Structured output and tools

`response_format` with `json_schema` (`strict: true` uses constrained decoding for the documented schema subset, then
validates), `json_object`, tool calls in the model's own format, `stop` strings. See [API-COMPAT.md](API-COMPAT.md).
