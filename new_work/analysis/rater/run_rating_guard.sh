#!/usr/bin/env bash
# Outside memory guard for run_rating.sh (its own tmux window, not a child of the run): every 2 s,
# if MemAvailable < 40 GB, kill the program's llama-server (pid file of the run, else any process
# of the program's llama.cpp build) and the rater, and leave a flag. Exits when the run has exited.
LOGDIR=$HOME/<worktree>/logs
LOG=$LOGDIR/rating_guard.log
MIN_KB=$((40 * 1024 * 1024))
BIN=.local/llama.cpp/build/bin/llama-server
echo "$(date '+%Y-%m-%dT%H:%M:%S%z') guard start (MemAvailable floor $MIN_KB kB)" >> "$LOG"
rm -f "$LOGDIR/rating.exited"
while [ ! -f "$LOGDIR/rating.exited" ]; do
  m=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if [ "$m" -lt "$MIN_KB" ]; then
    echo "$(date '+%Y-%m-%dT%H:%M:%S%z') GUARD MemAvailable $m kB < 40 GB: killing llama-server and rater" | tee -a "$LOG" "$LOGDIR/rating.log"
    touch "$LOGDIR/rating_watchdog.tripped"
    pkill -f "ailabor.analysis.rater rate"
    pkill -f "$BIN"
    sleep 5
    pkill -9 -f "$BIN"
    pkill -9 -f "ailabor.analysis.rater rate"
  fi
  sleep 2
done
echo "$(date '+%Y-%m-%dT%H:%M:%S%z') guard end (run exited)" >> "$LOG"
