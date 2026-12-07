# Privacy and data handling

inferd is software you run on your own machine. This page says exactly what it sends over the network, what it
writes to disk, and how to delete it. (The website's own privacy policy is at
[inferd.incept5.ai/privacy.html](https://inferd.incept5.ai/privacy.html).)

## No telemetry

inferd has **no telemetry, analytics, crash reporting or update checks**. The engine and the HTTP front end never
contact Incept5 or anyone else on their own. Your prompts, replies, contexts and statistics stay on the machine that
runs the server.

## Network access, all of it

| When | What connects where | How to avoid it |
|---|---|---|
| `install.sh` | `pip` (or `uv pip`) installs the front end's Python packages from PyPI (`backends/metal/requirements.txt`, pinned versions) | Install them yourself into the venv first; `install.sh` skips a venv whose packages already match |
| `install.sh --model <name>` | `hf download` fetches the model from Hugging Face, **only** when no complete copy is found in `~/models`, the Hugging Face cache or LM Studio | Put the model there first, or start with `run.sh start --model <dir>` |
| DGX Spark | `docker pull` of the front end's image (`vllm/vllm-openai`), which you run yourself (docs/SPARK.md); the front end then runs with `HF_HUB_OFFLINE=1` | Pull the image once; nothing else is fetched |
| A request with an `http(s)` image URL | the server fetches that URL, **only** with `INFERD_IMAGE_URLS=1` (off by default) | Leave it off and send images inline as `data:` URLs |
| Serving | the HTTP front end listens on 127.0.0.1 by default and answers only the clients you point at it | Keep the default; `--host` elsewhere requires an API key |

`run.sh` itself only talks to the local server (its health check on loopback). Building from source needs Xcode and
its Metal toolchain from Apple; `build.sh` does not download anything.

## What is stored, and where

| Data | Where (defaults) | Contents | How to delete |
|---|---|---|---|
| Logs | `~/inference/logs/inferd-<port>.log` and `serve-<port>.log` (`INFERD_LOGS`) | Start-up configuration, memory sizing, warnings, errors and run counters. They are not meant to hold prompt or reply text: there is no request log (the front end's access log is off), but an error message can quote a short piece of a malformed request | Delete the files; each `run.sh start` truncates its port's two logs |
| SSD tier (KV cache on disk) | `~/Library/Caches/inferd/spill-<port>/inferd-spill` (`SPILL_DIR`, `--spill <dir>|off`) | Attention KV blocks and recurrent-state snapshots computed from your prompts and replies, and with `SPILL_PERSIST=1` the token ids of each cached prefix. Not encrypted beyond your disk's own encryption | `./run.sh clean [port]` (refuses while that server runs), or delete the directory with the server stopped. Without `SPILL_PERSIST=1` the engine empties the tier when it starts and when it exits; a crash or forced kill can leave files until the next start |
| In-memory prefix cache, saved contexts and sessions | GPU / process memory only | KV blocks, snapshots, the messages and token ids of saved contexts | `DELETE /v1/contexts/{id}`, `DELETE /v1/sessions/{id}`, a request with `"cache": "drop"`, or stopping the server (`./run.sh stop`) |
| Conversion cache | `~/Library/Caches/inferd` (`INFERD_CACHE`) | Weights converted at load (`--quant`), and for DeepSeek its lookup tables and a template view. Derived from model files only, never from requests | Delete the directory |
| Runtime directory | `$TMPDIR/inferd-<uid>` (`INFERD_RUN_DIR`, owner-only, mode 700) | The engine's Unix socket, pid files and which log / SSD-tier directory the last start used | `run.sh stop` removes the socket and pid files; the directory is safe to delete when stopped |
| Models | `~/models` (`INFERD_MODELS`), or where you already keep them | The checkpoints you chose | Delete them yourself; inferd never deletes a model |
| Python environment | `~/.venvs/inferd` (`INFERD_VENV`) | The front end's packages | Delete the directory |

To remove everything inferd wrote: `./run.sh stop`, then delete `~/inference/logs`, `~/Library/Caches/inferd`, the
venv and the unpacked release (plus any `SPILL_DIR`, `INFERD_LOGS` or `INFERD_CACHE` you set yourself).

## Retention

inferd keeps nothing longer than you tell it to:

- Saved contexts last until they are deleted, their `ttl` expires, or the front end restarts (their names live in the
  front end's memory).
- At most `INFERD_MAX_SESSIONS` (4,096) session ids are kept; the least recently used idle ones are dropped first, and
  `INFERD_SESSION_TTL` drops idle sessions after that many seconds (0, the default, never).
- The SSD tier is bounded by `SPILL_GIB` and evicts its oldest entries first.
- Logs grow until the next `run.sh start` on that port truncates them.

## Shared machines

Anyone who can reach the server's port (or the engine's socket) can read and delete every context and session, and
the prefix cache is shared by every request. inferd is built for one trusted user; see [SECURITY.md](SECURITY.md) for
the trust model.
