# tools/fleet: the test machines' unattended-job plumbing, versioned (refactor step P3)

| file | what | where it runs |
|---|---|---|
| `runner.sh` | the job queue: runs `~/inference/queue/pending/*.sh` oldest first, one at a time, after no model process runs; logs to `logs/<job>.log`, moves jobs to `done/` or `failed/`. Now writes `heartbeat` | each mini, `nohup zsh ~/inference/queue/runner.sh &` |
| `check_runner.sh [HOST]` | alive / stale check from the heartbeat (exit 0 alive) | anywhere |
| `lib.sh` | job helpers (`inferd_up`, `inferd_down`, `follow`, `fleet`, `say`, ...); host paths from `~/inference/queue/host.env` | sourced by jobs |
| `../guard.sh` | memory watchdog for model-loading processes (`GUARD_MIN_FREE_GIB`; 60 is for the 512 GB Studio, use ~3-6 on a 64 GB mini) | wraps any model process; `gate.py --guard` uses it |

Install on a mini: copy `runner.sh` and `lib.sh` to `~/inference/queue/` (keep its `host.env`), stop the old runner
between jobs (`touch ~/inference/queue/STOP`), start the new one. The runners on the minis were NOT replaced on
2026-11-20 (a running runner was left alone); the heartbeat arrives with the next restart.

Not here yet: `studio_lock.sh` exists only on the Studios (`~/inference/studio_lock.sh`); it was not copied because
the Studios are out of bounds while P0 runs there. Version it at the next Studio window.
