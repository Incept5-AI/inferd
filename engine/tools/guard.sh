#!/bin/zsh
# guard.sh LOG CMD...: run a model-loading command under a memory watchdog (2026-11-20, after studio-m5u-512 wedged
# loading GLM-5.3 4-bit (390 GiB) on top of ~315 GiB of cached checkpoint pages: "no checkins from watchdogd").
#   before: drop the file cache (sudo purge; GUARD_SUDO_PW from the environment, else skipped with a warning)
#   during: every 2 s log free / inactive / speculative / file-backed / compressor pages and the command's RSS to LOG;
#           if free + inactive + speculative < GUARD_MIN_GIB (default 20) the command gets SIGKILL: the job dies,
#           not the machine.
# Exit status: the command's, or 99 if the guard killed it.
LOG=$1; shift
if [[ -n ${GUARD_SUDO_PW:-} ]]; then printf '%s\n' "$GUARD_SUDO_PW" | sudo -S -p '' purge; else print -r -- "guard: no GUARD_SUDO_PW, file cache not purged" >> $LOG; fi
pg() { vm_stat | awk -F: -v k="$1" '$1 == k { gsub(/[ .]/, "", $2); print $2 }'; }
"$@" &
P=$!
MIN=$(( ${GUARD_MIN_GIB:-20} * 65536 ))  # 16 KiB pages: 65536 per GiB
killed=0
while kill -0 $P 2>/dev/null; do
  f=$(pg "Pages free"); i=$(pg "Pages inactive"); s=$(pg "Pages speculative")
  fb=$(pg "File-backed pages"); c=$(pg "Pages occupied by compressor")
  av=$(( f + i + s ))
  rss=$(ps -o rss= -p $P 2>/dev/null | tr -d ' ')
  print -r -- "$(date +%T) avail=$(( av / 65536 )) free=$(( f / 65536 )) inactive=$(( i / 65536 )) filebacked=$(( fb / 65536 )) compressor=$(( c / 65536 )) rss=$(( ${rss:-0} / 1048576 )) GiB" >> $LOG
  if (( av < MIN )); then
    print -r -- "$(date +%T) GUARD: available $(( av / 65536 )) GiB < ${GUARD_MIN_GIB:-20} GiB: SIGKILL $P" >> $LOG
    kill -9 $P
    killed=1
    break
  fi
  sleep 2
done
wait $P
rc=$?
(( killed )) && exit 99
exit $rc
