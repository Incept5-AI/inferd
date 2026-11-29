# Security policy

## Supported versions

inferd is experimental, pre-1.0 software. Security fixes go to the **latest minor release** and to `main`:

| Version | Security fixes |
|---|---|
| 0.5.x (latest: 0.5.0) | yes |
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

In scope: the engine (`engine/`, `spark/`), the HTTP front end (`engine/frontend/`), `install.sh`, `run.sh` and the
release tarballs. Out of scope: the models themselves (their outputs, jailbreaks, prompt injection against a model),
third-party code we vendor (report it upstream; tell us too if inferd is affected), and attacks that need the trust
model below to be broken first (for example, a local process that already has access to the port when no key is set).

## Trust model

inferd is built for a **trusted local user** on a single machine:

- The HTTP front end binds to loopback (127.0.0.1) by default. It has no multi-tenant isolation: any local process that
  can reach the port, or the engine's Unix socket, can create, read and delete contexts and sessions.
- One API key (`INFERD_API_KEY`, sent as `Authorization: Bearer <key>`) protects every endpoint, `/health` included,
  when it is set. Binding to another interface (`--host`) requires a key of 16+ characters. One key is one tenant: it
  authenticates, it does not isolate agents from each other, and there are no scoped or read-only keys. Do not expose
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
  budget answers 503 with `Retry-After`, see [SUPPORT.md](SUPPORT.md#overload-and-retries)).
- The Neural Engine prefill split uses private Apple APIs and may stop working with an OS update. Since 0.5.0 it is
  off unless `ANE_UNITS` is set (or the `legacy` / experimental `ane` preset is chosen). If the Neural Engine cannot run
  a function the server exits with a message that names `ANE_UNITS=0`.

What inferd stores on disk, and how to delete it, is in [PRIVACY.md](PRIVACY.md).
