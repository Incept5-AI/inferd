# Security policy

## Supported versions

inferd is experimental, pre-1.0 software. Security fixes go to the **latest minor release** and to `main`:

| Version | Security fixes |
|---|---|
| 0.5.x (latest: 0.5.6) | yes |
| 0.4.x and older | no: upgrade to 0.5.x |

A fix ships as a patch release (0.5.y) with a GitHub release note and a [CHANGELOG.md](CHANGELOG.md) entry under
**Security**. The full support and deprecation policy is in [SUPPORT.md](SUPPORT.md).

## Reporting a vulnerability

Please do not open a public issue for a vulnerability.

- **Preferred:** GitHub's private vulnerability reporting for this repository:
  [Security → Report a vulnerability](https://github.com/Incept5-AI/inferd/security/advisories/new).
- **Or by email:** info@incept5.com, with "inferd security" in the subject.

Include the inferd version (`GET /version` or `build/BUILD-INFO`) or commit, the machine and OS version (macOS, or DGX
OS on a Spark), the model, and a reproduction.

What to expect:

- an acknowledgement within five working days;
- an assessment (accepted or not, and why) within 14 days of the acknowledgement;
- for an accepted report, a fix in a patch release, a published GitHub security advisory (with a CVE where one
  applies), and credit in the advisory unless you ask not to be named.

We ask for 90 days, or until a fix is released if that is sooner, before public disclosure. Security findings from
our own reviews are fixed in public and listed in the changelog (for example 0.3.0's review findings R01-R08,
`docs/CHANGES-review-2026-11-04.md`).

## Scope

In scope: the engine (`backends/metal/`, `backends/cuda/`), the HTTP front end (`backends/metal/frontend/`), `install.sh`, `run.sh` and the
release tarballs. Out of scope: the models themselves (their outputs, jailbreaks, prompt injection against a model),
third-party code we vendor (report it upstream; tell us too if inferd is affected), and attacks that need the trust
model below to be broken first (for example, a local process that already has access to the port when no key is set).
How to deploy agents so that prompt injection does less harm is under
[Prompt injection in agent and tool use](#prompt-injection-in-agent-and-tool-use).

## Trust model

inferd is built for a **trusted local user** on a single machine:

- The HTTP front end binds to loopback (127.0.0.1) by default. It has no multi-tenant isolation: any local process that
  can reach the port, or the engine's Unix socket, can create, read and delete contexts and sessions.
- API keys are sent as `Authorization: Bearer <key>`; with any key configured, every endpoint, `/health` included,
  needs one. Binding to another interface (`--host`) requires at least one key of 16+ characters. See
  [Credentials](#credentials) for scoped keys, revocation and the audit log. Keys authenticate and limit what a
  caller may do; they do not isolate agents from each other (one server is one tenant). Do not expose
  the server to untrusted networks; put it behind your own authenticating proxy if others must reach it.
- The engine's Unix socket and pid files live in an owner-only directory (mode 700, `INFERD_RUN_DIR`).
- The prefix cache is shared by every request (one trusted user), so `cache_salt` is refused; a request with
  `"cache": "drop"` leaves nothing in it.
- Model checkpoints are treated as untrusted input and validated as they load. Load only checkpoints you have reason
  to trust, and report any checkpoint that crashes the loader.
- Image URLs and local image files are disabled by default. Enabling them (`INFERD_IMAGE_URLS=1`,
  `INFERD_IMAGE_FILES=1`) lets requests make the server fetch URLs, including internal hosts, or read files. Do this
  only for trusted clients.
- Inline images are decoded only as PNG, JPEG, WebP or GIF (Pillow 13.0.0), in a child process killed after
  `INFERD_IMAGE_DECODE_TIMEOUT` seconds (10); any other format is refused before a decoder runs, whatever media type
  the data URI claims.
- Request chat templates are refused unless the server runs with `INFERD_TRUST_REQUEST_CHAT_TEMPLATE=1`.
- Request size, concurrency and queue limits are enforced before any work (`python3 frontend/serve.py --help`; over
  budget answers 503 with `Retry-After`, see [SUPPORT.md](SUPPORT.md#rate-limits-and-overload)).
- The Neural Engine prefill split uses private Apple APIs and may stop working with an OS update. Since 0.5.0 it is
  off unless `ANE_UNITS` is set (or the `legacy` / experimental `ane` preset is chosen). If the Neural Engine cannot run
  a function the server exits with a message that names `ANE_UNITS=0`.

What inferd stores on disk, and how to delete it, is in [PRIVACY.md](PRIVACY.md).

## Credentials

- **`INFERD_API_KEY`**: one full-access key (key id `default`). Changing it needs a restart.
- **`INFERD_API_KEYS_FILE`** (0.5.4): scoped keys, one per line, `<id> <scopes> <secret>`; lines starting with `#`
  are comments. The file must belong to the server's user and not be readable by group or others (`chmod 600`), each
  secret has 16+ printable characters, and ids and secrets are unique. Both settings can be used together.

  ```
  # id        scopes         secret
  agent-1     read           3b1f...e9 (16+ characters)
  prometheus  metrics        9c4a...07
  ops         admin          d2e8...51
  ```

| Scope | Allows |
|---|---|
| any valid key | `/health`, `/ping`, `/version` |
| `read` | `POST /v1/chat/completions`, `/v1/completions`, `/tokenize`, `/detokenize`; `GET /v1/models` |
| `metrics` | `GET /metrics`, `GET /v1/memory` (0.5.6) |
| `admin` | everything: also `/v1/contexts` (create, list, read, offload, delete), `/v1/sessions` (list, offload, delete), `/v1/cache`, `/v1/requests`, and any other path |

  A `read` key can still launch agents from a saved context and name a `session` in its requests (that is how agents
  run), but it cannot create, list, offload or delete contexts or sessions, or read the cache statistics. A missing
  scope answers **403** `insufficient_scope`; a missing or unknown key **401** `invalid_api_key`.
- **Rotation and revocation without a restart.** The server checks the keys file at most once a second (on requests)
  and reloads it when it changes; `kill -HUP <front-end pid>` reloads it at once. To revoke a key, delete its line;
  to rotate, add the new key, move clients to it, then delete the old line. A file that stops parsing (or loses its
  permissions) revokes every key in it until it is fixed, and the server log says why; `INFERD_API_KEY` is never
  affected. At start, a keys file that does not parse stops the server.
- **Audit log.** With a keys file the front end logs one JSON line per request to its log (`serve-<port>.log`): time,
  key id (`null` when no valid key was given), method, path, status, duration, client address and `X-Request-Id`.
  It never logs a secret or a request body. `INFERD_AUDIT_LOG=<file>` writes the lines to a file of their own (mode
  600), `INFERD_AUDIT_LOG=1` turns them on with only `INFERD_API_KEY`, and `INFERD_AUDIT_LOG=0` turns them off.

## Prompt injection in agent and tool use

inferd serves a model; it does not run tools. A tool call comes back as a `tool_calls` entry (or a streamed argument
delta) for **your** client to run or refuse, and inferd never executes it, fetches anything it names, or acts on it.
The model cannot tell instructions you wrote from instructions hidden in the text it reads, so any text that reaches
it can steer what it proposes next. inferd has no filter for this, and no model-side defence is complete.

**Where untrusted content enters a request:**

- `user` messages that carry text from outside your system (a customer, an e-mail, an issue body).
- `tool` messages: tool results are the main path, because they hold whatever the tool read, such as a web page, a
  file in a repository, a search result or another agent's output.
- Saved contexts (`POST /v1/contexts`, `documents` / `messages`): a document saved once is in front of **every** agent
  launched from that context, so one poisoned document reaches them all.
- Images. Inline (`data:`) images are always accepted, and text inside an image is read by the model like any other
  text. Image URLs and local image paths are refused unless the server runs with `INFERD_IMAGE_URLS=1` or
  `INFERD_IMAGE_FILES=1`. With those on, a URL or path that an injected instruction gets your agent to send makes the
  **server** fetch that URL (internal hosts included) or read that file.
- Earlier turns of a `session` and the prefix cache hold only text you already sent; they add no new source, but a
  poisoned turn stays in an agent's history until you drop it (`DELETE /v1/sessions/{id}`).

**What inferd enforces, and what it does not:**

- Request chat templates are refused unless `INFERD_TRUST_REQUEST_CHAT_TEMPLATE=1`, so a request cannot change how
  roles are rendered.
- Strict structured output (`response_format` json_schema with `strict`) constrains the **shape** of a reply, never
  its content: a valid JSON object can still carry an injected instruction or a harmful value.
- Tool-call arguments are parsed, but they are **not** validated against the tool's declared JSON schema. A call
  cut off by `max_tokens` is never returned as an executable call (it carries `inferd.incomplete_tool_call` instead).
- One server is one tenant. Names are not ownership: every `admin` key can list, replace or delete any saved context
  or session, and a `read` key can launch from any context and name any session ([Credentials](#credentials)).

**Recommendations:**

1. Treat every `tool_calls` entry as an untrusted proposal. Validate the arguments against the schema you declared and
   against your own rules (allowed paths, hosts, amounts) before running anything.
2. Give each tool the least privilege it needs, and require a human confirmation for destructive or external actions
   (deleting, paying, sending messages, pushing code).
3. Keep secrets out of prompts, saved contexts and tool results. Anything the model can read it can be led to repeat.
4. Mark where untrusted text starts and ends inside `tool` and `user` messages, and say in the system prompt that
   instructions inside that text are data. This lowers the success rate of injection; it does not prevent it.
5. Leave `INFERD_IMAGE_URLS` and `INFERD_IMAGE_FILES` off when requests carry content your agents did not write. If
   you need images from the web, fetch them in your client, check them, and send them inline.
6. Build saved contexts only from documents you trust, and drop an agent's `session` once it has read something you
   no longer want in its history. Use `"inferd": {"cache": "drop"}` for one-off agents that handle untrusted input.
7. Give agents `read` keys and keep `admin` for the code that manages contexts and sessions, so an agent led astray
   cannot delete or replace them. Run one server per trust level when agents of different trust levels share a Mac:
   keys cannot keep their sessions and contexts apart.
