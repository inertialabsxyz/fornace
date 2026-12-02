#!/usr/bin/env bash
# Runs the timed cases. Each run is one process, so that /usr/bin/time -l
# gives the peak memory of that run only.
#
# Usage: ./run.sh ROWS COLS N ZK WEIGHTS [RUNS] [EXTRA_FLAG]
#   ZK is "on" (Hyrax) or "off" (plain GKR). WEIGHTS is "public" or "committed".
# Appends one CSV line for each run to runs.csv.
set -euo pipefail
cd "$(dirname "$0")"

ROWS=$1 COLS=$2 N=$3 ZK=$4 WEIGHTS=$5 RUNS=${6:-3} EXTRA=${7:-}
BIN=./target/release/remainder-matmul
OUT=runs.csv
LIMIT_KB=$((18 * 1024 * 1024))
HEADER="rows,cols,padded_rows,padded_cols,n,padded_n,zk,weights,scales,prove_ms,verify_ms,proof_bytes,public_input_bytes,weight_commit_ms,peak_rss_bytes_inproc,peak_rss_bytes_time_l,load1_before,remainder_commit,started_utc"
REMAINDER_COMMIT=5687fe7f3a077c75c374422ef79f22e3860de9c1

[ -f "$OUT" ] || echo "$HEADER" > "$OUT"

wait_for_quiet() {
  local waited=0
  while pgrep -fl "fornace-prove|agreement" >&2; do
    if [ $waited -ge 1800 ]; then
      echo "other process still runs after 30 minutes; stop" >&2
      exit 1
    fi
    echo "other process runs; wait 60 s" >&2
    sleep 60
    waited=$((waited + 60))
  done
}

for i in $(seq 1 "$RUNS"); do
  wait_for_quiet
  LOAD=$(uptime | sed -E 's/.*load averages?: *([0-9.]+).*/\1/')
  echo "uptime: $(uptime)" >&2
  START=$(date -u +%Y-%m-%dT%H:%M:%SZ)
  TMP=$(mktemp)
  /usr/bin/time -l "$BIN" --rows "$ROWS" --cols "$COLS" --n "$N" --zk "$ZK" \
    --weights "$WEIGHTS" --runs 1 $EXTRA >"$TMP.out" 2>"$TMP.err" &
  PID=$!
  # Stop the run if its resident memory grows past 18 GB.
  while kill -0 $PID 2>/dev/null; do
    CHILD=$(pgrep -P $PID || true)
    if [ -n "$CHILD" ]; then
      RSS=$(ps -o rss= -p "$CHILD" 2>/dev/null | tr -d ' ' || echo 0)
      if [ -n "$RSS" ] && [ "$RSS" -gt "$LIMIT_KB" ]; then
        echo "RSS ${RSS} KB > 18 GB; kill" >&2
        kill "$CHILD"
      fi
    fi
    sleep 1
  done
  wait $PID || { echo "run failed" >&2; cat "$TMP.err" >&2; exit 1; }
  LINE=$(grep -E '^[0-9]+,' "$TMP.out")
  PEAK=$(grep "maximum resident set size" "$TMP.err" | awk '{print $1}')
  echo "$LINE,$PEAK,$LOAD,$REMAINDER_COMMIT,$START" | tee -a "$OUT"
  rm -f "$TMP" "$TMP.out" "$TMP.err"
done
