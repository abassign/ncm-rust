#!/usr/bin/env bash
# Numeric parity check: run the upstream PyTorch reference (CPU) and the Rust
# port with greedy decoding, then compare every intermediate tensor.
#
#   bash tests/parity.sh              # both shipped checkpoints
#   bash tests/parity.sh tinystories  # only the unconditional text model
#   bash tests/parity.sh sudoku       # only the conditional Sudoku model
set -euo pipefail
cd "$(dirname "$0")/.."

ENGINE=${ENGINE:-$(command -v podman || command -v docker)}
REF_IMG=${REF_IMG:-ncm-ref}
SUDOKU_PROMPT="9216.7.85|76....2..|5.39.27..|.523.....|......6..|8367.....|2...84.36|6.81..4..|.4..9...7"

"$ENGINE" build -t "$REF_IMG" -f tools/Dockerfile.ref tools/

run_rust() {
  "$ENGINE" run --rm --userns=keep-id -v "$PWD":/work:z -w /work \
    -v ncm-cargo-registry:/usr/local/cargo/registry rust:1-slim-bookworm \
    cargo run --release -- "$@"
}

which=${1:-all}
if [[ "$which" == "all" || "$which" == "tinystories" ]]; then
  echo "== tinystories (unconditional)"
  rm -rf tools/_ref tools/_rust
  "$ENGINE" run --rm --userns=keep-id -v "$PWD":/work:z -w /work "$REF_IMG" \
    python tools/reference.py tools/_ref
  run_rust generate --temperature 0 --dump tools/_rust >/dev/null
  python3 tools/compare.py tools/_ref tools/_rust
fi
if [[ "$which" == "all" || "$which" == "sudoku" ]]; then
  echo "== sudoku-medium (conditional)"
  rm -rf tools/_ref_sudoku tools/_rust_sudoku
  "$ENGINE" run --rm --userns=keep-id -v "$PWD":/work:z -w /work "$REF_IMG" \
    python tools/reference.py tools/_ref_sudoku \
      --config artifacts/sudoku/medium/config.yaml --prompt "$SUDOKU_PROMPT"
  run_rust generate --config configs/generation/sudoku-medium.yaml \
    --prompt "$SUDOKU_PROMPT" --no-soft-decisions --dump tools/_rust_sudoku >/dev/null
  python3 tools/compare.py tools/_ref_sudoku tools/_rust_sudoku

  echo "== sudoku-medium (soft decisions, soft_temperature 4.0)"
  rm -rf tools/_ref_soft tools/_rust_soft
  "$ENGINE" run --rm --userns=keep-id -v "$PWD":/work:z -w /work "$REF_IMG" \
    python tools/reference.py tools/_ref_soft \
      --config artifacts/sudoku/medium/config.yaml --prompt "$SUDOKU_PROMPT" --soft-temperature 4.0
  run_rust generate --config configs/generation/sudoku-medium.yaml \
    --prompt "$SUDOKU_PROMPT" --soft-decisions --soft-temperature 4 \
    --dump tools/_rust_soft >/dev/null
  python3 tools/compare.py tools/_ref_soft tools/_rust_soft
fi
