#!/usr/bin/env bash
# Paper 2 post-freeze rating run on the Spark GPU (preregistration 4.4, 4.5; docs/decisions.md,
# 2026-11-09 "Freeze and post-tag steps", step 6). After the tag prereg-p2-v1 and
# `p2_run --stage items`; only after the author confirmed the GPU is free.
#
#   run_rating.sh            the whole run, resumable (rerun the same command after a stop)
#
# Steps, each with a marker in logs/ so a rerun skips what is done:
#   1. download the pinned GGUF files (pins.json: repo, revision, files) into the shared Hugging
#      Face cache; HF_TOKEN from the program's .env if set (never printed); no other headers
#   2. `p2_rater verify` (sha256 of every pinned file); any mismatch stops the run
#   3. stop rocky-llm (author approval 2026-11-09); rocky-wiki and rocky-web are left running
#   4. per model, one at a time: memory check, llama-server (the program's build, flags from
#      pins.json), `p2_rater rate` per set, server stopped
#        primary Qwen3.5-122B-A10B: h2 exposure, h2 why_human (S4), noninc, r6, s3 (exposure)
#        check   gpt-oss-120b:      h2 exposure (robustness 8)
#      `rate` checkpoints every 500 items (resumes from its _raw.parquet) and saves its seeded
#      determinism rerun (default 200 items) beside the output (*_raw_determinism.parquet)
#   5. after every set of both models is done: delete the three weight files' cache entries
#      (repo directories + the shared blobs they point to), logged in docs/uninstall.md
#   6. restart rocky-llm (always, also after a stop) and check that it answers on 8081
# Allowed cores only (taskset 0,1,5-9,15-19). Memory: an in-script watchdog kills llama-server if
# MemAvailable < 40 GB; the outside guard (run_rating_guard.sh, its own tmux window) does the same
# and also kills the rater. No result is computed here.
set -u
WT=$HOME/ai-labor-wt-p2results
PY=$HOME/ai-labor-program/.venv/bin/python
HF=$HOME/ai-labor-program/.venv/bin/hf
ENVFILE=$HOME/ai-labor-program/.env
CORES=0,1,5-9,15-19
LOGDIR=$WT/logs
LOG=$LOGDIR/p2_rating.log
MARK=$LOGDIR/p2_rating_markers
PORT=8090
ROCKY_PORT=8081
MIN_KB=$((40 * 1024 * 1024))         # 40 GB
KV_MARGIN_KB=$((14 * 1024 * 1024))   # KV cache + compute buffers expected on top of the weights
CONFIRM='Author, 2026-11-09 ~16:30 PT: the GPU is free; stopping Rocky'"'"'s LLM for the post-freeze rating run approved (preregistration 4.4, Q8)'
PRIMARY=Qwen3.5-122B-A10B
CHECK=gpt-oss-120b
MODELS=($PRIMARY $CHECK)
declare -A JOBS=([$PRIMARY]="h2:exposure h2:why_human noninc:exposure r6:exposure s3:exposure"
                 [$CHECK]="h2:exposure")
export PYTHONPATH=$WT/src
cd "$WT" || exit 1
mkdir -p "$LOGDIR" "$MARK"
STOPFLAG=$LOGDIR/p2_rating_watchdog.tripped
rm -f "$STOPFLAG"

log() { echo "$(date '+%Y-%m-%dT%H:%M:%S%z') $*" | tee -a "$LOG"; }
memkb() { awk '/^MemAvailable:/ {print $2}' /proc/meminfo; }
rater() { taskset -c $CORES "$PY" -m ailabor.analysis.p2_rater "$@"; }
pin() { "$PY" -c "import json,sys; m=json.load(open('papers/p2_new_work/analysis/rater/pins.json'))['models'][sys.argv[1]]; print(eval(sys.argv[2]))" "$1" "$2"; }
snap() { echo "$HOME/.cache/huggingface/hub/models--$(pin "$1" "m['repo']" | sed 's#/#--#')/snapshots/$(pin "$1" "m['revision']")"; }

SERVER_PID=""
WD_PID=""
ROCKY_STOPPED=0

stop_server() {
  [ -n "$WD_PID" ] && kill "$WD_PID" 2>/dev/null
  WD_PID=""
  if [ -n "$SERVER_PID" ] && kill -0 "$SERVER_PID" 2>/dev/null; then
    kill "$SERVER_PID"
    for _ in $(seq 60); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 1; done
    kill -9 "$SERVER_PID" 2>/dev/null
  fi
  SERVER_PID=""
  rm -f "$LOGDIR/p2_rating_server.pid"
}

rocky_answers() {
  curl -s -m 120 "http://127.0.0.1:$ROCKY_PORT/v1/chat/completions" -H 'Content-Type: application/json' \
    -d '{"messages":[{"role":"user","content":"Say hello in five words."}],"max_tokens":24}' \
    | "$PY" -c "import json,sys; print(json.load(sys.stdin)['choices'][0]['message']['content'].strip()[:80])" 2>/dev/null
}

restore_rocky() {   # rocky-wiki and rocky-web are left as they are
  [ "$ROCKY_STOPPED" = 1 ] || [ "$(systemctl --user is-active rocky-llm)" != active ] || return 0
  log "restoring Rocky: systemctl --user start rocky-llm"
  systemctl --user start rocky-llm
  local ans=""
  for _ in $(seq 60); do
    curl -sf -m 5 "http://127.0.0.1:$ROCKY_PORT/health" > /dev/null && { ans=$(rocky_answers); [ -n "$ans" ] && break; }
    sleep 5
  done
  if [ -n "$ans" ]; then
    log "rocky-llm answers on $ROCKY_PORT: \"$ans\""
  else
    log "WARNING: rocky-llm does not answer on $ROCKY_PORT after 5 min (check: systemctl --user status rocky-llm)"
  fi
  log "rocky-llm $(systemctl --user is-active rocky-llm), rocky-wiki $(systemctl --user is-active rocky-wiki), rocky-web $(systemctl --user is-active rocky-web)"
}

on_exit() {
  stop_server
  restore_rocky
  log "=== p2 rating script exit"
  touch "$LOGDIR/p2_rating.exited"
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

download() {   # $1 = model
  local m=$1 repo rev inc
  repo=$(pin "$m" "m['repo']"); rev=$(pin "$m" "m['revision']")
  inc=$(pin "$m" "' '.join(m['files'])")
  log "$m: download $repo@$rev: $inc ($(pin "$m" "m['bytes']") bytes)"
  (
    set -a; [ -f "$ENVFILE" ] && . "$ENVFILE" > /dev/null 2>&1; set +a
    [ -n "${HF_TOKEN:-}" ] && echo "HF_TOKEN from .env: set" || echo "HF_TOKEN: not set (anonymous)"
    # shellcheck disable=SC2086
    taskset -c $CORES "$HF" download "$repo" $inc --revision "$rev"
  ) >> "$LOGDIR/p2_rating_download_${m}.log" 2>&1
}

verify() {   # $1 = model
  local out
  out=$(rater verify "$1" "$(snap "$1")")
  echo "$out" >> "$LOG"
  echo "$out" | "$PY" -c "import json,sys; r=json.load(sys.stdin); sys.exit(0 if r['ok']==len(json.load(open('papers/p2_new_work/analysis/rater/pins.json'))['models'][r['model']]['files']) and not r['bad_or_missing'] else 1)"
}

serve() {   # $1 = model
  local m=$1 bytes need avail cmd
  bytes=$(pin "$m" "m['bytes']")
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
  taskset -c $CORES $cmd > "$LOGDIR/p2_rating_server_${m}.log" 2>&1 &
  SERVER_PID=$!
  echo "$SERVER_PID" > "$LOGDIR/p2_rating_server.pid"
  watchdog "$SERVER_PID" &
  WD_PID=$!
  for _ in $(seq 900); do
    if curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; then
      log "$m: server ready (pid $SERVER_PID); MemAvailable $(memkb) kB"
      [ "$(memkb)" -lt "$MIN_KB" ] && { log "STOP: MemAvailable < 40 GB after load"; return 1; }
      return 0
    fi
    kill -0 "$SERVER_PID" 2>/dev/null || { log "STOP: llama-server exited during load (see p2_rating_server_${m}.log)"; return 1; }
    sleep 2
  done
  log "STOP: $m not ready after 30 min"
  return 1
}

delete_weights() {   # the pinned files' repo directories and the shared blobs they resolve to
  "$PY" - "${MODELS[@]}" <<'EOF' | tee -a "$LOG"
import json, os, shutil, sys
from pathlib import Path
hub = Path.home() / ".cache" / "huggingface" / "hub"
pins = json.load(open("papers/p2_new_work/analysis/rater/pins.json"))["models"]
for m in sys.argv[1:]:
    p = pins[m]
    name = "models--" + p["repo"].replace("/", "--")
    repo = hub / name
    snap = repo / "snapshots" / p["revision"]
    blobs, freed = [], 0
    for f in p["files"]:
        t = (snap / f).resolve()
        if t.exists() and t != snap / f:
            blobs.append(t)
    for t in blobs:
        refs = Path(str(t) + ".refs")
        other = refs.exists() and any(name not in l for l in refs.read_text().split() if l.strip())
        if other:
            print(f"{m}: kept shared blob {t} (its .refs names another repo)")
            continue
        freed += t.stat().st_size
        for x in (t, Path(str(t) + ".lock"), refs):
            if x.exists():
                x.unlink()
    rsz = sum(x.stat().st_size for x in repo.rglob("*") if x.is_file() and not x.is_symlink()) if repo.exists() else 0
    shutil.rmtree(repo, ignore_errors=True)
    shutil.rmtree(hub / ".locks" / name, ignore_errors=True)
    print(f"{m}: deleted {repo} ({rsz} bytes) and {len(blobs)} blob(s), {freed} bytes")
EOF
}

log "=== p2 post-freeze rating start; cores $CORES; MemAvailable $(memkb) kB; confirmation: $CONFIRM"
PYTHONPATH=$WT/src "$PY" -c "from ailabor.analysis import p2_run; p2_run.check_frozen(); print('check_frozen ok')" >> "$LOG" 2>&1 \
  || { log "STOP: p2_run.check_frozen() fails"; exit 1; }

for m in "${MODELS[@]}"; do   # 1-2: download and verify both models before Rocky is stopped
  if [ ! -f "$MARK/verified_$m" ]; then
    [ -f "$MARK/downloaded_$m" ] || { download "$m" || { log "STOP: download failed for $m (see p2_rating_download_${m}.log)"; exit 1; }; touch "$MARK/downloaded_$m"; log "$m: download done"; }
    log "$m: verify sha256 against pins.json"
    if verify "$m"; then touch "$MARK/verified_$m"; log "$m: verified"; else
      rm -f "$MARK/downloaded_$m"; log "STOP: $m does not match pins.json"; exit 1; fi
  fi
done

if [ "$(systemctl --user is-active rocky-llm)" = active ]; then
  log "stopping rocky-llm for the run (author approval 2026-11-09)"
  systemctl --user stop rocky-llm
  ROCKY_STOPPED=1
  sleep 5
fi
log "rocky-llm $(systemctl --user is-active rocky-llm), rocky-wiki $(systemctl --user is-active rocky-wiki), rocky-web $(systemctl --user is-active rocky-web); MemAvailable $(memkb) kB"

for m in "${MODELS[@]}"; do
  todo=""
  for j in ${JOBS[$m]}; do [ -f "$MARK/rated_${m}_${j/:/_}" ] || todo="$todo $j"; done
  [ -z "$todo" ] && { log "$m: every set rated, skipped"; continue; }
  serve "$m" || exit 1
  for j in $todo; do
    set_=${j%%:*}; kind=${j##*:}
    log "$m: rate --set $set_ --kind $kind start ($("$PY" -c "import pandas as pd,sys; print(len(pd.read_parquet(sys.argv[1])))" data/interim/p2/${set_}_items_blind.parquet) items)"
    if rater rate --model "$m" --set "$set_" --kind "$kind" --gpu-confirmed "$CONFIRM" >> "$LOG" 2>&1; then
      touch "$MARK/rated_${m}_${set_}_${kind}"
      log "$m: rate --set $set_ --kind $kind end"
    else
      log "STOP: rate failed for $m $set_ $kind (resumable: rerun this script)"
      [ -f "$STOPFLAG" ] && log "watchdog had tripped"
      exit 1
    fi
    [ -f "$STOPFLAG" ] && { log "STOP: watchdog tripped"; exit 1; }
  done
  stop_server
  log "$m: server stopped; MemAvailable $(memkb) kB"
done

log "all sets rated by both models; deleting the rater weights"
delete_weights
{
  echo "- $(date '+%Y-%m-%d %H:%M %Z'), Paper 2 post-freeze rating run (\`run_rating.sh\`): the two pinned GGUF"
  echo "  snapshots downloaded again at the start of the run into the shared Hugging Face cache and **removed** at its"
  echo "  end by the script (repo directories + the shared blobs they resolved to; details in logs/p2_rating.log):"
  echo "  \`models--unsloth--Qwen3.5-122B-A10B-GGUF\` (60,229,510,656 bytes) and \`models--ggml-org--gpt-oss-120b-GGUF\`"
  echo "  (63,387,346,208 bytes). Can be downloaded again at the revisions in pins.json."
} >> docs/uninstall.md
touch "$MARK/weights_deleted"
log "DONE: all prescribed sets rated (no result computed by this script)"
