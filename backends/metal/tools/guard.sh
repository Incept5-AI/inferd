#!/bin/zsh
# guard.sh LOG CMD...: run a model-loading command under a memory watchdog (2026-11-20, after a Mac Studio M5 Ultra 512 GB wedged
# twice loading GLM-5.3 4-bit, 390 GiB: the loader's reads were cached, so memory went at ~14 GiB/s and the VM froze).
#   before: drop the file cache (sudo purge; GUARD_SUDO_PW from the environment, else skipped with a warning)
#   during: every 0.5 s log free / speculative / inactive / file-backed / compressor pages and the command's RSS to LOG;
#           SIGKILL the command when FREE pages (not free + inactive + speculative) fall below GUARD_MIN_FREE_GIB
#           (default 60): the job dies, not the machine.
# Exit status: the command's, or 99 if the guard killed it. The last line of LOG summarises the load's memory cost.
LOG=$1; shift
if [[ -n ${GUARD_SUDO_PW:-} ]]; then printf '%s\n' "$GUARD_SUDO_PW" | sudo -S -p '' purge; else print -r -- "guard: no GUARD_SUDO_PW, file cache not purged" >> $LOG; fi
snap() { vm_stat | awk -F: '
  $1 == "Pages free" {f=$2} $1 == "Pages speculative" {s=$2} $1 == "Pages inactive" {i=$2}
  $1 == "File-backed pages" {fb=$2} $1 == "Pages occupied by compressor" {c=$2}
  END { gsub(/[ .]/,"",f); gsub(/[ .]/,"",s); gsub(/[ .]/,"",i); gsub(/[ .]/,"",fb); gsub(/[ .]/,"",c); print f, s, i, fb, c }'; }
read f0 s0 i0 fb0 c0 <<< "$(snap)"
"$@" &
P=$!
MIN=$(( ${GUARD_MIN_FREE_GIB:-60} * 65536 ))  # 16 KiB pages: 65536 per GiB
killed=0 rmax=0
while kill -0 $P 2>/dev/null; do
  read f s i fb c <<< "$(snap)"
  rss=$(ps -o rss= -p $P 2>/dev/null | tr -d ' '); rss=$(( ${rss:-0} / 1048576 ))
  (( rss > rmax )) && rmax=$rss
  print -r -- "$(date +%T.%N | cut -c1-12) free=$(( f / 65536 )) spec=$(( s / 65536 )) inactive=$(( i / 65536 )) filebacked=$(( fb / 65536 )) compressor=$(( c / 65536 )) rss=$rss GiB" >> $LOG
  if (( f < MIN )); then
    print -r -- "$(date +%T) GUARD: free $(( f / 65536 )) GiB < ${GUARD_MIN_FREE_GIB:-60} GiB: SIGKILL $P" >> $LOG
    kill -9 $P
    killed=1
    break
  fi
  sleep 0.5
done
wait $P
rc=$?
read f s i fb c <<< "$(snap)"
print -r -- "guard summary: max RSS $rmax GiB; free fell $(( (f0 - f) / 65536 )) GiB; file-backed +$(( (fb - fb0) / 65536 )) GiB; speculative +$(( (s - s0) / 65536 )) GiB (measured at exit; RSS while running)" >> $LOG
(( killed )) && exit 99
exit $rc
