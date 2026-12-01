#!/usr/bin/env bash
# Wrapper around the NCM container.
#
#   ./run.sh --build                 # build the image (podman or docker)
#   ./run.sh generate -n 3 --seed 1
#   ./run.sh generate --config configs/generation/tinystories.yaml --trajectory
#   ./run.sh encode --text "Hello world"
#   ./run.sh reconstruct --text "Once upon a time"
#   ./run.sh inspect artifacts/tinystories/generator.pt --filter lm_heads
#
# Set ENGINE=docker to force docker, THREADS=<n> to limit CPU threads.
set -euo pipefail
cd "$(dirname "$0")"

IMG="${IMG:-ncm:local}"
if [[ -n "${ENGINE:-}" ]]; then
  ENGINE_BIN="$ENGINE"
elif command -v podman >/dev/null 2>&1; then
  ENGINE_BIN=podman
else
  ENGINE_BIN=docker
fi

if [[ "${1:-}" == "--build" ]]; then
  shift
  "$ENGINE_BIN" build -t "$IMG" -f Dockerfile .
  [[ $# -eq 0 ]] && exit 0
fi

TTY_FLAGS=(-i)
[[ -t 1 ]] && TTY_FLAGS=(-it)

# Two thread pools (OpenBLAS + rayon): give each half of the cores unless the
# caller sets THREADS explicitly.
CORES=$(nproc 2>/dev/null || echo 2)
HALF=$(( CORES / 2 )); [ "$HALF" -lt 1 ] && HALF=1
THREADS=${THREADS:-$HALF}
THREAD_ENVS=(-e OPENBLAS_NUM_THREADS="$THREADS" -e RAYON_NUM_THREADS="$THREADS")

# `serve` listens inside the container: publish the port and default the bind
# address to all interfaces (override with --addr or PORT=...).
ARGS=("$@")
PUBLISH=()
if [[ "${ARGS[0]:-}" == "serve" ]]; then
  PORT="${PORT:-8081}"
  HAS_ADDR=0
  for a in "${ARGS[@]}"; do
    [[ "$a" == "--addr" || "$a" == --addr=* ]] && HAS_ADDR=1
  done
  if [[ "$HAS_ADDR" -eq 0 ]]; then
    ARGS+=("--addr" "0.0.0.0:$PORT")
  fi
  PUBLISH=(-p "$PORT:$PORT")
  echo "web UI + API: http://localhost:$PORT" >&2
fi

mkdir -p outputs
exec "$ENGINE_BIN" run --rm "${TTY_FLAGS[@]}" "${PUBLISH[@]}" "${THREAD_ENVS[@]}" \
  -v "$PWD/configs:/app/configs:ro" \
  -v "$PWD/artifacts:/app/artifacts:ro" \
  -v "$PWD/outputs:/app/outputs" \
  -w /app "$IMG" "${ARGS[@]}"
