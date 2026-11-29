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

## Saved contexts

`/v1/contexts` saves and pins a context (a long document, a code base, an agent's instructions) once, then launches any
number of agents from it, each with its own `max_context`, `effort` and `priority`. See [CONTEXTS.md](CONTEXTS.md).

## Speculative decoding (drafting)

Drafts are always verified by the model, and sampled requests use speculative sampling, which keeps the model's
distribution. Under `exact`, Inkling 2 Mini gives byte-identical replies with and without drafting; the other models match plain
decoding except at near-tie positions ([PRESETS.md](PRESETS.md)).

- **DFlash2** (Qwen3.8-27B): a separate small drafter that attends to the target's hidden states and proposes a
  block of tokens per cycle; the block size adapts to the load.
- **MTP heads** (Flash-Next, GLM-5.3, Qwen3.6-35B on Spark): the checkpoint's own multi-token-prediction layer.
- **DSpark** (Inkling 2 Mini): the checkpoint's own drafter weights.
- **Context-copy drafts**: when the reply is quoting its context (code edits, tool output, documents), drafts are
  copied from the context, which is where agent turns gain the most.
- **Token trees** (27B, one stream): 16 candidates verified at once for single-user latency.

Drafting pays most at low concurrency; at high concurrency the engine narrows or drops drafts automatically when the
GPU is already full.

## Structured output and tools

`response_format` with `json_schema` (`strict: true` uses constrained decoding for the documented schema subset, then
validates), `json_object`, tool calls in the model's own format, `stop` strings. See [API-COMPAT.md](API-COMPAT.md).
