#!/usr/bin/env bash
# Paper 2 rater validation on the Spark GPU (preregistration 4.4; docs/decisions.md 2026-11-07/08).
#
#   run_validation.sh timing     50-item timing/parse test of each model in turn (gate numbers)
#   run_validation.sh validate   timing gate, then full validation of each model in turn:
#                                Qwen3.5-122B-A10B, then gpt-oss-120b
#
# One model at a time: memory check, llama-server (the program's own build, flags from pins.json),
# rater, server stopped. Allowed cores only (taskset 0,1,5-9,15-19). A watchdog kills the server
# if MemAvailable falls below 40 GB and the run stops. Resumable: validate skips items already in
# data/interim/p2/rater/validation_<model>.parquet, and a finished model is skipped by its marker.
# Gate (author rules 2026-11-07/08): a model whose timing test projects more than its limit
# (Qwen 10 h, gpt-oss 24 h) or fails to
# parse more than 2% of calls is not validated; the script stops and nothing is changed.
# Rocky: rocky-llm is stopped for the run and, in validate mode, restarted at the end whatever the
# outcome (author: "restore it afterwards"); rocky-wiki and rocky-web are left as they are.
set -u
MODE=${1:-validate}
WT=$HOME/ai-labor-wt-p2freeze
PY=$HOME/ai-labor-program/.venv/bin/python
CORES=0,1,5-9,15-19
LOGDIR=$WT/logs
LOG=$LOGDIR/p2_rater_${MODE}.log
PORT=8090
MIN_KB=$((40 * 1024 * 1024))         # 40 GB
KV_MARGIN_KB=$((14 * 1024 * 1024))   # KV cache + compute buffers expected on top of the weights
declare -A MAX_HOURS=([Qwen3.5-122B-A10B]=10 [gpt-oss-120b]=24)   # author 2026-11-08: gpt-oss 24 h
MAX_FAIL=0.02
CONFIRM='Author, 2026-11-07: "the GPU is free. You can temporarily disable Rocky while running the paper 2 work, but restore it afterwards"'
MODELS=(${2:-Qwen3.5-122B-A10B gpt-oss-120b})   # optional 2nd argument: one model only
export PYTHONPATH=$WT/src
cd "$WT" || exit 1
mkdir -p "$LOGDIR"
STOPFLAG=$LOGDIR/p2_rater_watchdog.tripped
rm -f "$STOPFLAG"

log() { echo "$(date '+%Y-%m-%dT%H:%M:%S%z') $*" | tee -a "$LOG"; }
memkb() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
rater() { taskset -c $CORES "$PY" -m ailabor.analysis.p2_rater "$@"; }

SERVER_PID=""
WD_PID=""

stop_server() {
  [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null
  WD_PID=""
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID"
    for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
}

restore_rocky() {   # rocky-wiki and rocky-web are left as the author set them
  log "restoring Rocky: systemctl --user start rocky-llm"
  systemctl --user start rocky-llm
  log "rocky-llm $(systemctl --user is-active rocky-llm), rocky-wiki $(systemctl --user is-active rocky-wiki), rocky-web $(systemctl --user is-active rocky-web)"
}

on_exit() {
  stop_server
  [ "$MODE" = validate ] && restore_rocky
}
trap on_exit EXIT
trap 'log "interrupted"; exit 130' INT TERM

watchdog() {
  while kill -0 "$1" 2>/dev/null; do
    m=$(memkb)
    if [ "$m" -lt "$MIN_KB" ]; then
      echo "$(date '+%Y-%m-%dT%H:%M:%S%z') WATCHDOG MemAvailable ${m} kB < 40 GB: killing llama-server $1" | tee -a "$LOG"
      touch "$STOPFLAG"
      kill "$1"; sleep 5; kill -9 "$1" 2>/dev/null
      exit 0
    fi
    sleep 2
  done
}

serve() {   # $1 = model
  local m=$1 bytes need avail cmd
  bytes=$("$PY" -c "import json,sys; print(json.load(open('papers/p2_new_work/analysis/rater/pins.json'))['models'][sys.argv[1]]['bytes'])" "$m")
  need=$((MIN_KB + bytes / 1024 + KV_MARGIN_KB))
  avail=$(memkb)
  log "$m: MemAvailable ${avail} kB before load; weights $((bytes / 1024)) kB; need ${need} kB to stay >= 40 GB after load"
  if [ "$avail" -lt "$need" ]; then
    log "STOP: not enough free memory to load $m under the 40 GB rule"
    return 1
  fi
  cmd=$(rater serve-cmd --model "$m" --port $PORT)
  log "$m: $cmd"
  # shellcheck disable=SC2086
  taskset -c $CORES $cmd > "$LOGDIR/p2_rater_server_${m}.log" 2>&1 &
  SERVER_PID=$!
  watchdog "$SERVER_PID" &
  WD_PID=$!
  for _ in $(seq 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
      log "$m: server ready (pid $SERVER_PID); MemAvailable $(memkb) kB"
      [ "$(memkb)" -lt "$MIN_KB" ] && { log "STOP: MemAvailable < 40 GB after load"; return 1; }
      return 0
    fi
    kill -0 "$SERVER_PID" 2>/dev/null || { log "STOP: llama-server exited during load (see p2_rater_server_${m}.log)"; return 1; }
    sleep 2
  done
  log "STOP: $m not ready after 30 min"
  return 1
}

gate() {    # $1 = model; reads data/interim/p2/rater/timing_<model>.json
  "$PY" - "$1" "${MAX_HOURS[$1]}" "$MAX_FAIL" <<'EOF'
import json, sys
m, hmax, fmax = sys.argv[1], float(sys.argv[2]), float(sys.argv[3])
t = json.load(open(f"data/interim/p2/rater/timing_{m}.json"))
ok = t["projected_hours"] <= hmax and t["parse_fail_share"] <= fmax
print(("PASS" if ok else "FAIL"), json.dumps(t))
sys.exit(0 if ok else 1)
EOF
}

timing_one() {   # $1 = model (server running)
  log "$1: timing test (50 items)"
  rater timing --model "$1" --gpu-confirmed "$CONFIRM" >> "$LOG" 2>&1 || { log "STOP: timing run failed for $1"; return 1; }
  log "$1: gate $(gate "$1")"
}

log "=== p2 rater $MODE start; cores $CORES; MemAvailable $(memkb) kB"
if [ "$(systemctl --user is-active rocky-llm)" = active ]; then
  log "stopping rocky-llm for the run (author: 'You can temporarily disable Rocky')"
  systemctl --user stop rocky-llm
  sleep 5
fi
log "rocky-llm $(systemctl --user is-active rocky-llm), rocky-wiki $(systemctl --user is-active rocky-wiki), rocky-web $(systemctl --user is-active rocky-web); MemAvailable $(memkb) kB"

for m in "${MODELS[@]}"; do
  done_marker=$LOGDIR/p2_rater_validated_${m}.done
  if [ "$MODE" = validate ] && [ -f "$done_marker" ]; then
    log "$m: already validated ($done_marker), skipped"
    continue
  fi
  serve "$m" || exit 1
  if [ "$MODE" = timing ] || [ ! -f "data/interim/p2/rater/timing_${m}.json" ]; then
    timing_one "$m" || { stop_server; exit 1; }
  fi
  if ! gate "$m" > /dev/null; then
    log "STOPPED: $m fails the gate (> ${MAX_HOURS[$m]} h projected or > 2% unparsed); settings unchanged, author decision needed"
    stop_server
    [ "$MODE" = validate ] && exit 2
    continue
  fi
  if [ "$MODE" = validate ]; then
    log "$m: validation start (9,689 items x 3 prompts + 200-item determinism rerun)"
    if rater validate --model "$m" --gpu-confirmed "$CONFIRM" >> "$LOG" 2>&1; then
      touch "$done_marker"
      log "$m: validation end"
    else
      log "STOP: validate failed for $m (resumable: rerun this script)"
      [ -f "$STOPFLAG" ] && log "watchdog had tripped"
      exit 1
    fi
  fi
  stop_server
  [ -f "$STOPFLAG" ] && { log "STOP: watchdog tripped"; exit 1; }
  log "$m: server stopped; MemAvailable $(memkb) kB"
done

if [ "$MODE" = validate ]; then
  log "DONE: both models validated (agreement not computed by this script)"
else
  log "timing finished"
fi
