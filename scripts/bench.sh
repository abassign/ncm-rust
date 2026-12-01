#!/usr/bin/env bash
# Comparable benchmark for NCM (same image, same workloads, on any machine).
#
#   bash scripts/bench.sh                 # via the container (recommended)
#   BINARY=./target/release/ncm bash scripts/bench.sh   # local binary
#   THREADS=8 bash scripts/bench.sh       # limit rayon threads
#
# Prints machine info + a table you can paste into the README or an email.
set -euo pipefail
cd "$(dirname "$0")/.."

THREADS=${THREADS:-}
BINARY=${BINARY:-}
REPS=${REPS:-3}

cpu_model=$(lscpu 2>/dev/null | sed -n 's/^Model name: *//p' | head -1)
cpu_model=${cpu_model:-$(uname -m)}
cores=$(nproc 2>/dev/null || echo "?")
ram=$(awk '/MemTotal/ {printf "%.0f", $2/1024/1024}' /proc/meminfo 2>/dev/null || echo "?")
echo "machine : ${cpu_model}  (${cores} threads, ${ram} GiB RAM)"
echo "date    : $(date -Iseconds)"
echo "engine  : ${BINARY:-container ncm:local}$([ -n "$THREADS" ] && echo ", ${THREADS} rayon threads")"
echo

run() { # run <cmd...> -> prints elapsed seconds of the best of $REPS runs
  local best=""
  for _ in $(seq "$REPS"); do
    local t0 t1 dt
    t0=$(date +%s.%N)
    "$@" >/dev/null 2>&1
    t1=$(date +%s.%N)
    dt=$(awk -v a="$t0" -v b="$t1" 'BEGIN{printf "%.2f", b-a}')
    if [ -z "$best" ] || awk -v a="$dt" -v b="$best" 'BEGIN{exit !(a < b)}'; then best=$dt; fi
  done
  echo "$best"
}

ncm() {
  if [ -n "$BINARY" ]; then
    if [ -n "$THREADS" ]; then RAYON_NUM_THREADS=$THREADS "$BINARY" "$@"; else "$BINARY" "$@"; fi
  else
    if [ -n "$THREADS" ]; then THREADS=$THREADS ./run.sh "$@"; else ./run.sh "$@"; fi
  fi
}

printf "%-38s %10s %12s\n" "workload" "time" "per item"
printf "%-38s %10s %12s\n" "--------------------------------------" "----------" "------------"

t=$(run ncm generate -n 1 --seed 7)
printf "%-38s %9ss %11s\n" "tinystories, 1 sample (cold load)" "$t" "-"

t=$(run ncm generate -n 4 --batch-size 4 --seed 7)
printf "%-38s %9ss %11ss\n" "tinystories, 4 samples (batch 4)" "$t" "$(awk -v t="$t" 'BEGIN{printf "%.2f", t/4}')"

t=$(run ncm generate -n 8 --batch-size 8 --seed 7)
printf "%-38s %9ss %11ss\n" "tinystories, 8 samples (batch 8)" "$t" "$(awk -v t="$t" 'BEGIN{printf "%.2f", t/8}')"

t=$(run ncm solve --config configs/generation/sudoku-medium.yaml --limit 64 --batch-size 64)
printf "%-38s %9ss %11ss\n" "sudoku-medium, 64 puzzles (batch 64)" "$t" "$(awk -v t="$t" 'BEGIN{printf "%.3f", t/64}')"

t=$(run ncm solve --config configs/generation/sudoku-hard.yaml --limit 64 --batch-size 64)
printf "%-38s %9ss %11ss\n" "sudoku-hard, 64 puzzles (batch 64)" "$t" "$(awk -v t="$t" 'BEGIN{printf "%.3f", t/64}')"

echo
echo "reference (i9-11900K, 16 threads, fp32): 2.5 / 4.2 / 6.6 s  |  0.20 / 0.20 s per puzzle"
