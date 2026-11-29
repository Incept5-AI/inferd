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
recurrent layers too. The `usage.prompt_tokens_details.cached_tokens` field of every response says how much was reused.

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
distribution. Under `exact`, the 27B and Inkling 2 Mini give byte-identical replies with and without drafting; other
models can differ at near-tie positions ([PRESETS.md](PRESETS.md)).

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
