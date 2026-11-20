#!/bin/zsh
# studio_lock.sh: the one way to load a model on the Studio (2 Nov 2026; two overlapping Flash-Next loads panicked it).
#   source ~/inference/studio_lock.sh
#   studio_lock_acquire   # waits for: no other model process, >= 60% free memory (twice, 60 s apart), then takes the lock
#   ... load and run your model ...
#   studio_lock_release   # only releases a lock this shell owns
# The lock is a directory with an owner file (pid of the acquiring shell). A lock whose owner pid is dead is reclaimed.
STUDIO_LOCK=/tmp/studio-gpu.lock
_studio_busy() {
  [ -n "$(ps aux | grep -E '[b]uild/(inferd|decode_test|kv_check|spec_test|qsa_bench)|[t]ensorfold-native serve|[l]lama-(server|bench|cli)|[S]plash|[o]mlx(\.cli)? serve|[m]lx_(lm|vlm)\.server|build/(ds_|g5|glm)')" ] && return 0
  # any process with > 32 GiB resident counts as a model process, whatever its name (20 Nov: an oMLX server started as omlx.cli was invisible)
  [ -n "$(ps -axo rss=,pid= | awk '$1 > 33554432 {print $2}')" ] && return 0
  [ $(memory_pressure | tail -1 | grep -o '[0-9]*%' | tr -d %) -lt 60 ]
}
studio_lock_acquire() {
  while true; do
    if [ -d $STUDIO_LOCK ]; then  # reclaim a lock whose owner is gone
      local o=$(cat $STUDIO_LOCK/owner 2>/dev/null)
      if [ -n "$o" ] && ! kill -0 $o 2>/dev/null; then rm -f $STUDIO_LOCK/owner; rmdir $STUDIO_LOCK 2>/dev/null; fi
    fi
    if ! _studio_busy && sleep 60 && ! _studio_busy && mkdir $STUDIO_LOCK 2>/dev/null; then
      echo $$ > $STUDIO_LOCK/owner
      if _studio_busy; then rm -f $STUDIO_LOCK/owner; rmdir $STUDIO_LOCK; sleep 30; continue; fi  # lost a race: back off
      # zsh runs an EXIT trap set inside a function when the FUNCTION returns (it released the lock at once until
      # 2 Nov 19:40), so under zsh the release runs from the zshexit hook; bash's EXIT trap is shell-wide.
      if [ -n "$ZSH_VERSION" ]; then autoload -Uz add-zsh-hook; add-zsh-hook zshexit studio_lock_release
      else trap studio_lock_release EXIT; fi
      trap 'studio_lock_release; exit 1' INT TERM HUP
      echo "[$(date +%H:%M:%S)] studio lock taken by $$ ($0)" >> ~/inference/results/studio-lock.log
      return 0
    fi
    sleep 30
  done
}
studio_lock_release() {
  [ "$(cat $STUDIO_LOCK/owner 2>/dev/null)" = "$$" ] || return 0
  rm -f $STUDIO_LOCK/owner; rmdir $STUDIO_LOCK 2>/dev/null
  echo "[$(date +%H:%M:%S)] studio lock released by $$" >> ~/inference/results/studio-lock.log
}
