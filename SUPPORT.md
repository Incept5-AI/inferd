# Support and deprecation policy

inferd is experimental, pre-1.0 open-source software (Apache-2.0), maintained by Incept5. There is no paid support
or service-level agreement. Questions and bug reports go to
[GitHub issues](https://github.com/Incept5-AI/inferd/issues); vulnerabilities go to the private channel in
[SECURITY.md](SECURITY.md).

## Which versions get fixes

| Release line | Status |
|---|---|
| **0.5.x** (latest: 0.5.4, 30 Nov 2026) | Supported: bug and security fixes ship as 0.5.y patch releases |
| 0.4.x (last: 0.4.5, 21 Nov 2026) | No further fixes; upgrade to 0.5.x |
| 0.3.x, 0.2.x | No further fixes |

Only the latest minor release line is supported. When a new minor release ships, the previous line stops receiving
fixes, and the upgrade notes for it are in [CHANGELOG.md](CHANGELOG.md) under **Breaking**. Patch releases fix bugs
and may add opt-in features. They change a default only to stop wrong or broken output (as 0.4.2 and 0.4.4 did for the
Neural Engine split, and 0.4.5 on M1-M4 GPUs), or where every reply stays byte-identical and only speed or memory change
(as 0.5.2 did for Inkling's drafter), and the changelog says so, with how to opt out.

## Platforms

| Platform | Status |
|---|---|
| Apple Silicon Mac on **macOS 27** | Supported. Prebuilt downloads are for macOS 27 only, and `run.sh` refuses a build made for another macOS major |
| Apple Silicon Mac on **macOS 26** | **Beta, build from source.** The last prebuilt macOS 26 download was 0.4.1; 0.4.0's macOS 26 build passed the full release gate on two testers' Macs. Since 0.4.2 there is no macOS 26 download, and no 0.5.x release is tested on macOS 26 (why: below) |
| NVIDIA DGX Spark (GB10, CUDA 13) | Supported from 0.5.0 (docs/SPARK.md) |
| GPUs: M5 / M6 (with neural accelerators) | Main target |
| GPUs: M3 / M4 | Supported on their own kernel path, lightly tested |
| GPUs: M1 / M2 | Untested |

**Why macOS 26 is frozen.** The GPU kernels are built and checked with macOS 27's Metal toolchain. In our tests a
build made for a macOS 26 target computed wrong logits when run on macOS 27 (MLX's neural-accelerator matrix kernels,
on prompt chunks of 256 rows or more), so one binary cannot serve both and each build runs only on the macOS it was made
for. A source build on a macOS 26 Mac compiles for that system and should work, but the M5 / M6 neural-accelerator
paths have never been checked there: treat speed and results on macOS 26 as unverified, and please report what you see.

## How deprecations are announced

- Anything removed or changed incompatibly (an API field, an endpoint, a default, a `run.sh` option, a platform) is
  listed under **Breaking** in [CHANGELOG.md](CHANGELOG.md) and in the GitHub release notes of the release that makes
  the change, with the setting that restores the old behaviour where one exists (for example `INFERD_PRESET=legacy`
  in 0.5.0).
- Where we can, a deprecated option keeps working for at least one minor release and logs a warning first.
- The HTTP API contract is [docs/openapi.yaml](docs/openapi.yaml); OpenAI- and vLLM-compatible fields follow those
  projects, and inferd's own extensions (`/v1/contexts`, `/v1/sessions`, `/v1/cache`, the `inferd` request block) are
  versioned with the release.

## Rate limits and overload

inferd has **no per-client request-rate limit** (no requests per minute, no token quota): it serves one trusted user,
and what it bounds is the work in progress. Every budget below is checked **before** any work is done. Overload
answers **HTTP 503** with error code `server_overloaded` and a **`Retry-After`** header; a request that is too large
answers 413 or 400 and should not be retried unchanged. Defaults (environment variables of the front end, except
where noted; `python3 frontend/serve.py --help` lists them all):

| Limit | Default | Over it |
|---|---|---|
| Requests in progress, streams included (`INFERD_MAX_INFLIGHT`) | **256** | 503 + `Retry-After` |
| Request bodies in progress together (`INFERD_MAX_INFLIGHT_MB`) | **1,024 MB** | 503 + `Retry-After` |
| Concurrent tokenize / template / image jobs (`INFERD_MAX_PREPROCESS`), and the longest wait for one (`INFERD_PREPROCESS_WAIT`) | **16** jobs, **60 s** | 503 + `Retry-After` |
| Requests queued in the engine's inbox, in bytes (`INFERD_INBOX_MIB`, read by the engine) | **512 MiB** | 503 + `Retry-After` (since 0.5.3; was 500); streamed: an error event with code `server_overloaded` |
| Engine process gone | | 503 + `Retry-After` (`/health` answers 503 too) |
| **`Retry-After` value** (`INFERD_RETRY_AFTER`) | **2 s** | |
| Saved contexts (`INFERD_MAX_CONTEXTS`) | **256** | 400 `context_limit` (delete one first) |
| Saved contexts' text and token ids together (`INFERD_MAX_CONTEXT_MB`) | **1,024 MB** | 413 `context_memory_limit` |
| Pinned contexts in the engine (`PIN_MAX_SLOTS`, `PIN_MAX_FRAC`) | half the snapshot slots beyond `max_running` (at least 1); half the KV pool | 400 |
| Session ids kept (`INFERD_MAX_SESSIONS`) | **4,096** | never refused: the least recently used idle session is dropped |
| One request body (`INFERD_MAX_BODY_MB`) | **100 MB** | 413 |
| Messages / text / prompt tokens per request (`INFERD_MAX_MESSAGES`, `INFERD_MAX_PROMPT_CHARS`, `INFERD_MAX_PROMPT_TOKENS`) | **10,000** / **8,000,000** characters / **1,048,576** tokens | 413 |
| `max_tokens` (`INFERD_MAX_OUTPUT_TOKENS`) | **262,144** | 400 |
| Choices per request (`INFERD_MAX_N`) | **16** | 400 |
| Unread engine events per request, for a client that stops reading (`INFERD_EVENT_QUEUE`) | **8,192** | request cancelled |
| No engine event for (`INFERD_EVENT_TIMEOUT`) | **1,800 s** | 504, request cancelled |

`/health` is not counted against the in-flight budget, so it answers under load. Running hundreds of agents needs
some of these raised together (docs/MACHINES.md, "Running hundreds of agents (256+)").

**Inside those budgets, requests are queued, not refused.** The engine admits a request when its KV cache has room
for the prompt plus `ADMIT_RESERVE` (512) generated tokens; the rest wait in its queue. When the KV pool
runs dry mid-generation, the engine preempts a running sequence (lowest `priority` first, then the newest) and
re-queues it; it resumes from the prefix cache. `run.sh start` sizes how many agents run at once for your Mac
(`--agents`, `--kv`, `run.sh plan`); docs/SERVING.md has the details.

What a client should do:

- **503**: wait `Retry-After` seconds and retry, with exponential backoff and jitter if it repeats.
- **504**: the engine went silent and the request was cancelled; retrying is safe.
- **409** `context_busy`: the context was being replaced while the request launched; retry after `Retry-After`.
- **400 / 413 / 422**: the request itself is wrong or too large; do not retry it unchanged.
- To stay out of queues, cap concurrency near the agent count `run.sh start` reports, and give long-lived agents a
  `session` and a higher `priority` (docs/CONTEXTS.md).

## Safe retries and idempotency

inferd has no idempotency keys, and it does not need them for generation: **a completion has no side effect** besides
warming the prefix cache. A retried request is a new request (`X-Request-Id` is echoed back, never used to
deduplicate). What each endpoint does when it is repeated:

| Endpoint | Safe to retry? | What a repeat does |
|---|---|---|
| `POST /v1/chat/completions`, `POST /v1/completions` | **Yes** | Generates again. The prompt usually comes back from the prefix cache, so a retry costs little prefill. At temperature > 0 the text differs unless you pass `seed`. With `"session"`, the session's latest turn is the newest attempt's. Tool calls in the reply are proposals for your client; inferd runs nothing |
| `GET` endpoints, `/tokenize`, `/detokenize`, `/health`, `/ping`, `/version`, `/metrics` | **Yes** | Read only |
| `POST /v1/contexts` **with a `name`** | **Yes** | Creates or **replaces** the context of that name. Saving the same content again computes nothing (it is already cached) |
| `POST /v1/contexts` without a `name` | **No** | Each call creates a new `ctx-<hex>` context. Give contexts a name if your client retries |
| `DELETE /v1/contexts/{id}` | **Yes** | A second delete answers 404 `context_not_found`: treat it as done |
| `DELETE /v1/sessions/{id}` | **Yes** | Always 200 with `deleted: true`, also when there was nothing to drop |
| `POST /v1/contexts/{id}/offload`, `POST /v1/sessions/{id}/offload` | **Yes** | Offloading something already on SSD changes nothing; 400 `offload_failed` says why it could not (for example no SSD tier) |

What happens around a failure:

- **A client that disconnects** (or times out and closes the connection) cancels its request in the engine, so a
  retry does not run beside an abandoned copy.
- **503 from a full budget or the engine's inbox** is answered before the request reaches the model: nothing ran.
- **503 because the engine went away**: in-flight requests end with an error, and every request (and `/health`)
  answers 503 until the server is started again (`run.sh start`); retry then. A restart begins with an empty prefix
  cache, so save your contexts again.
- **504** (`INFERD_EVENT_TIMEOUT`): the request was cancelled in the engine before the answer, so a retry is the only
  copy.
- **A stream that ends with an error event** has already delivered part of a reply: discard it and retry the whole
  request (there is no resume from a token offset).
- With `INFERD_IMAGE_URLS=1`, a retry fetches its image URLs again.
