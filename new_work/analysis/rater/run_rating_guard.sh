#!/usr/bin/env bash
# Outside memory guard for run_rating.sh (its own tmux window, not a child of the run): every 2 s,
# if MemAvailable < 40 GB, kill the program's llama-server (pid file of the run, else any process
# of the program's llama.cpp build) and the rater, and leave a flag. Exits when the run has exited.
LOGDIR=$HOME/ai-labor-wt-p2results/logs
LOG=$LOGDIR/p2_rating_guard.log
MIN_KB=$((40 * 1024 * 1024))
BIN=$HOME/ai-labor-program/.local/llama.cpp/build/bin/llama-server
echo "$(date '+%Y-%m-%dT%H:%M:%S%z') guard start (MemAvailable floor $MIN_KB kB)" >> "$LOG"
rm -f "$LOGDIR/p2_rating.exited"
while [ ! -f "$LOGDIR/p2_rating.exited" ]; do
  m=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
  if [ "$m" -lt "$MIN_KB" ]; then
    echo "$(date '+%Y-%m-%dT%H:%M:%S%z') GUARD MemAvailable $m kB < 40 GB: killing llama-server and rater" | tee -a "$LOG" "$LOGDIR/p2_rating.log"
    touch "$LOGDIR/p2_rating_watchdog.tripped"
    pkill -f "ailabor.analysis.p2_rater rate"
    pkill -f "$BIN"
    sleep 5
    pkill -9 -f "$BIN"
    pkill -9 -f "ailabor.analysis.p2_rater rate"
  fi
  sleep 2
done
echo "$(date '+%Y-%m-%dT%H:%M:%S%z') guard end (run exited)" >> "$LOG"
